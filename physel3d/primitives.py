from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from scipy.special import beta


def quat_normalize(q):
    q = np.asarray(q, dtype=float)
    norm = np.linalg.norm(q)
    if norm < 1e-15:
        raise ValueError("zero quaternion")
    return q / norm


def quat_to_rotmat(q):
    w, x, y, z = quat_normalize(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def rotmat_to_quat(rotation):
    r = np.asarray(rotation, dtype=float)
    trace = np.trace(r)
    if trace > 0:
        s = np.sqrt(trace + 1) * 2
        q = np.array([0.25 * s, (r[2, 1] - r[1, 2]) / s,
                      (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s])
    else:
        index = int(np.argmax(np.diag(r)))
        if index == 0:
            s = np.sqrt(1 + r[0, 0] - r[1, 1] - r[2, 2]) * 2
            q = np.array([(r[2, 1] - r[1, 2]) / s, 0.25 * s,
                          (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s])
        elif index == 1:
            s = np.sqrt(1 - r[0, 0] + r[1, 1] - r[2, 2]) * 2
            q = np.array([(r[0, 2] - r[2, 0]) / s, (r[0, 1] + r[1, 0]) / s,
                          0.25 * s, (r[1, 2] + r[2, 1]) / s])
        else:
            s = np.sqrt(1 - r[0, 0] - r[1, 1] + r[2, 2]) * 2
            q = np.array([(r[1, 0] - r[0, 1]) / s, (r[0, 2] + r[2, 0]) / s,
                          (r[1, 2] + r[2, 1]) / s, 0.25 * s])
    return quat_normalize(q)


def world_to_local(points, pos, quat):
    return (np.asarray(points) - np.asarray(pos)) @ quat_to_rotmat(quat)


def local_to_world(points, pos, quat):
    return np.asarray(points) @ quat_to_rotmat(quat).T + np.asarray(pos)


@dataclass
class GaussianParam:
    mean: float
    std: float

    def __post_init__(self):
        self.mean = float(self.mean)
        self.std = float(self.std)
        if self.std < 0:
            raise ValueError("std must be nonnegative")

    def relative_uncertainty(self):
        return self.std / max(abs(self.mean), 1e-9)

    def lower_bound(self, k=2.0):
        return self.mean - k * self.std

    def upper_bound(self, k=2.0):
        return self.mean + k * self.std

    def to_list(self):
        return [self.mean, self.std]

    @classmethod
    def from_value(cls, value):
        return cls(float(value[0]), float(value[1]))


@dataclass
class MaterialBelief:
    mass_kg: GaussianParam = field(default_factory=lambda: GaussianParam(1.0, 0.0))
    friction: GaussianParam = field(default_factory=lambda: GaussianParam(0.5, 0.0))
    stiffness_npm: GaussianParam = field(default_factory=lambda: GaussianParam(1000.0, 0.0))
    damping_ratio: GaussianParam = field(default_factory=lambda: GaussianParam(0.1, 0.0))
    yield_force_n: GaussianParam = field(default_factory=lambda: GaussianParam(100.0, 0.0))

    def to_dict(self):
        names = ("mass_kg", "friction", "stiffness_npm", "damping_ratio", "yield_force_n")
        return {name: getattr(self, name).to_list() for name in names}

    @classmethod
    def from_dict(cls, data):
        names = ("mass_kg", "friction", "stiffness_npm", "damping_ratio", "yield_force_n")
        return cls(**{name: GaussianParam.from_value(data[name]) for name in names if name in data})

    def max_relative_uncertainty(self):
        names = ("mass_kg", "friction", "stiffness_npm", "damping_ratio", "yield_force_n")
        return max(getattr(self, name).relative_uncertainty() for name in names)


@dataclass
class ComplianceMode:
    axis: str | tuple[float, float, float]
    gain_mpn: GaussianParam

    def to_dict(self):
        axis = list(self.axis) if isinstance(self.axis, tuple) else self.axis
        return {"axis": axis, "gain_mpn": self.gain_mpn.to_list()}

    @classmethod
    def from_dict(cls, data):
        axis = tuple(data["axis"]) if isinstance(data["axis"], list) else data["axis"]
        return cls(axis, GaussianParam.from_value(data["gain_mpn"]))


class ComplianceTensor:
    """Construct a symmetric positive-semidefinite local response matrix."""

    def __init__(self, regime="rigid", belief=None, joint_axis=None,
                 compliance_modes=None, joint_type="revolute"):
        belief = belief or MaterialBelief()
        self.R = np.zeros((6, 6), dtype=float)
        mass = max(belief.mass_kg.mean, 1e-12)
        stiffness = max(belief.stiffness_npm.mean, 1e-12)
        if regime == "rigid":
            self.R[:3, :3] = np.eye(3) / mass
            self.R[3:, 3:] = np.eye(3) / mass
        elif regime == "articulated":
            axis = np.asarray(joint_axis if joint_axis is not None else [1, 0, 0], dtype=float)
            axis /= max(np.linalg.norm(axis), 1e-12)
            block = np.outer(axis, axis) / mass
            if joint_type == "prismatic":
                self.R[:3, :3] = block
            else:
                self.R[3:, 3:] = block
        elif regime not in {"fixed", "rigid"}:
            self.R = np.eye(6) / stiffness
        for mode in compliance_modes or []:
            if mode.axis == "radial":
                self.R[:3, :3] += mode.gain_mpn.mean * np.diag([1.0, 1.0, 0.0])
            else:
                axis = np.asarray([0, 0, 1] if mode.axis == "axial" else mode.axis, dtype=float)
                axis /= max(np.linalg.norm(axis), 1e-12)
                self.R[:3, :3] += max(mode.gain_mpn.mean, 0.0) * np.outer(axis, axis)
        self.R = (self.R + self.R.T) / 2.0

    def predict_impulse_response(self, wrench_6d):
        return self.R @ np.asarray(wrench_6d, dtype=float)


def _reshape_vector(value, size):
    return np.asarray(value, dtype=float).reshape(size)


@dataclass
class Physel:
    pid: str
    pos: np.ndarray
    quat: np.ndarray
    size: np.ndarray
    eps: np.ndarray
    shell: float = 0.0
    lin_vel: np.ndarray = field(default_factory=lambda: np.zeros(3))
    ang_vel: np.ndarray = field(default_factory=lambda: np.zeros(3))
    belief: MaterialBelief = field(default_factory=MaterialBelief)
    compliance_modes: list[ComplianceMode] = field(default_factory=list)
    sign: int = 1
    level: int = 0
    parent_pid: str | None = None

    def __post_init__(self):
        self.pos = _reshape_vector(self.pos, 3)
        self.quat = quat_normalize(self.quat)
        self.size = _reshape_vector(self.size, 3)
        self.eps = np.clip(_reshape_vector(self.eps, 2), 0.1, 2.0)
        self.shell = float(self.shell)
        self.lin_vel = _reshape_vector(self.lin_vel, 3)
        self.ang_vel = _reshape_vector(self.ang_vel, 3)
        self.sign = int(self.sign)
        self.level = int(self.level)
        if self.sign not in (-1, 1):
            raise ValueError(f"sign must be +1 or -1, got {self.sign}")
        if self.level < 0:
            raise ValueError(f"level must be nonnegative, got {self.level}")
        if self.parent_pid is not None and self.parent_pid == self.pid:
            raise ValueError(f"physel {self.pid} cannot be its own parent")
        if np.any(self.size <= 0):
            raise ValueError("size must be positive")

    def _sdf_local(self, points):
        points = np.asarray(points, dtype=float)
        scalar = points.ndim == 1
        x = points.reshape(-1, 3)
        ax, ay, az = self.size
        e1, e2 = self.eps
        radius = np.linalg.norm(x, axis=1)
        absolute = np.abs(x)
        p = 2.0 / e2
        q = 2.0 / e1
        u = (absolute[:, 0] / ax) ** p + (absolute[:, 1] / ay) ** p
        u_safe = np.where(u > 1e-30, u, 1.0)
        A = np.where(u > 1e-30, u_safe ** (e2 / e1), 0.0)
        z_ratio = absolute[:, 2] / az
        z_safe = np.where(z_ratio > 1e-30, z_ratio, 1.0)
        F = A + np.where(z_ratio > 1e-30, z_safe ** q, 0.0)
        F_safe = np.where(F > 1e-30, F, 1.0)
        C = np.where(F > 1e-30, F_safe ** (-e1 / 2.0), 0.0)
        d_solid = radius * (1.0 - C)
        origin = radius < 1e-12
        du = np.zeros_like(x)
        x0_safe = np.where(absolute[:, 0] > 1e-30, absolute[:, 0], 1.0)
        x1_safe = np.where(absolute[:, 1] > 1e-30, absolute[:, 1], 1.0)
        du[:, 0] = np.where(
            absolute[:, 0] > 1e-30,
            p * np.sign(x[:, 0]) * (x0_safe ** (p - 1.0)) / (ax ** p),
            0.0,
        )
        du[:, 1] = np.where(
            absolute[:, 1] > 1e-30,
            p * np.sign(x[:, 1]) * (x1_safe ** (p - 1.0)) / (ay ** p),
            0.0,
        )
        dF = np.zeros_like(x)
        u_factor = np.where(u > 1e-30, u_safe ** (e2 / e1 - 1.0), 0.0)
        dF[:, :2] = (e2 / e1) * u_factor[:, None] * du[:, :2]
        z_factor = np.where(z_ratio > 1e-30, z_safe ** (q - 1.0), 0.0)
        dF[:, 2] = q * np.sign(x[:, 2]) * z_factor / az
        f_factor = np.where(F > 1e-30, F_safe ** (-e1 / 2.0 - 1.0), 0.0)
        r_safe = np.maximum(radius[:, None], 1e-12)
        grad = (1.0 - C)[:, None] * x / r_safe + (radius * e1 / 2.0 * f_factor)[:, None] * dF
        d_solid[origin] = -np.min(self.size)
        grad[origin] = np.array([1.0, 0.0, 0.0])
        if self.shell > 0.0:
            inside = d_solid < 0.0
            grad[inside] *= -1.0
            distance = np.abs(d_solid) - self.shell / 2.0
        else:
            distance = d_solid
        normal = grad / np.maximum(np.linalg.norm(grad, axis=1, keepdims=True), 1e-12)
        if scalar:
            return distance[0], grad[0], normal[0]
        return distance, grad, normal

    def euclidean_sdf_and_normal(self, points):
        """First-order Taubin-normalized orthogonal Euclidean SDF and outward normal."""
        local = world_to_local(points, self.pos, self.quat)
        distance, gradient, _ = self._sdf_local(local)
        rotation = quat_to_rotmat(self.quat)
        world_gradient = np.asarray(gradient) @ rotation.T
        grad_norm = np.maximum(np.linalg.norm(world_gradient, axis=-1), 1e-12)
        normal = world_gradient / np.expand_dims(grad_norm, axis=-1)
        euclid_d = np.asarray(distance) / grad_norm
        if np.ndim(distance) == 0:
            return float(euclid_d), normal
        return euclid_d, normal

    def sdf_and_normal(self, points):
        local = world_to_local(points, self.pos, self.quat)
        distance, gradient, _ = self._sdf_local(local)
        rotation = quat_to_rotmat(self.quat)
        world_gradient = np.asarray(gradient) @ rotation.T
        normal = world_gradient / np.maximum(np.linalg.norm(world_gradient, axis=-1, keepdims=True), 1e-12)
        return distance, normal

    def sdf(self, points):
        return self.sdf_and_normal(points)[0]

    def bounding_radius(self):
        return float(np.linalg.norm(self.size) + self.shell / 2.0)

    def sample_surface(self, n_points=256, seed=0):
        rng = np.random.default_rng(seed)
        uv = rng.random((n_points, 2))
        longitude = 2 * np.pi * uv[:, 0]
        latitude = np.pi * (uv[:, 1] - 0.5)
        e1, e2 = self.eps
        cp, sp = np.cos(latitude), np.sin(latitude)
        ct, st = np.cos(longitude), np.sin(longitude)

        def signed_power(value, exponent):
            return np.sign(value) * np.abs(value) ** exponent

        local = np.column_stack((
            self.size[0] * signed_power(cp, e1) * signed_power(ct, e2),
            self.size[1] * signed_power(cp, e1) * signed_power(st, e2),
            self.size[2] * signed_power(sp, e1),
        ))
        points = local_to_world(local, self.pos, self.quat)
        _, normals = self.sdf_and_normal(points)
        return points, normals

    def sample_surface_points(self, n_points=256, seed=0):
        return self.sample_surface(n_points, seed)[0]

    def volume_estimate(self):
        e1, e2 = self.eps
        ax, ay, az = self.size
        return float(2.0 * ax * ay * az * e1 * e2
                     * beta(e1 / 2.0 + 1.0, e1)
                     * beta(e2 / 2.0, e2 / 2.0))

    def to_dict(self):
        data = {
            "pid": self.pid,
            "shape": {"type": "superquadric", "size": self.size.tolist(),
                      "eps": self.eps.tolist(), "shell": self.shell},
            "pose": {"pos": self.pos.tolist(), "quat": self.quat.tolist()},
            "vel": {"lin": self.lin_vel.tolist(), "ang": self.ang_vel.tolist()},
            "belief": self.belief.to_dict(),
            "compliance_modes": [mode.to_dict() for mode in self.compliance_modes],
        }
        if self.sign != 1:
            data["sign"] = self.sign
        if self.level != 0:
            data["level"] = self.level
        if self.parent_pid is not None:
            data["parent_pid"] = self.parent_pid
        return data

    @classmethod
    def from_dict(cls, data):
        shape = data.get("shape", {})
        pose = data.get("pose", {})
        velocity = data.get("vel", {})
        return cls(data["pid"], pose.get("pos", [0, 0, 0]), pose.get("quat", [1, 0, 0, 0]),
                   shape.get("size", [1, 1, 1]), shape.get("eps", [1, 1]), shape.get("shell", 0),
                   velocity.get("lin", [0, 0, 0]), velocity.get("ang", [0, 0, 0]),
                   MaterialBelief.from_dict(data.get("belief", {})),
                   [ComplianceMode.from_dict(item) for item in data.get("compliance_modes", [])],
                   sign=int(data.get("sign", 1)),
                   level=int(data.get("level", 0)),
                   parent_pid=data.get("parent_pid"))


@dataclass
class PhyselBody:
    id: str
    regime: Literal["fixed", "rigid", "articulated", "elastoplastic", "granular", "fluid"]
    physels: list[Physel]
    smooth_min_k: float = 40.0
    container_id: str | None = None
    fill_ratio_belief: GaussianParam | None = None
    viscosity_pas: GaussianParam | None = None
    skin_ref: dict | None = None

    def __post_init__(self):
        pids = {p.pid for p in self.physels}
        for p in self.physels:
            if p.parent_pid is not None and p.parent_pid not in pids:
                raise ValueError(f"unknown parent_pid {p.parent_pid!r} in body {self.id!r}")

    def _smin_group(self, group: list[Physel], points):
        distances, gradients = [], []
        for physel in group:
            local = world_to_local(points, physel.pos, physel.quat)
            distance, gradient, _ = physel._sdf_local(local)
            gradients.append(np.asarray(gradient) @ quat_to_rotmat(physel.quat).T)
            distances.append(np.asarray(distance))
        D = np.stack(distances)
        G = np.stack(gradients)
        d_min = np.min(D, axis=0)
        raw = np.exp(np.clip(-self.smooth_min_k * (D - d_min), -745, 0))
        denom = np.sum(raw, axis=0)
        weights = raw / np.maximum(denom, 1e-300)[None, ...]
        distance = d_min - np.log(np.maximum(denom, 1e-300)) / self.smooth_min_k
        gradient = np.sum(weights[..., None] * G, axis=0)
        return distance, gradient

    def sdf_and_normal(self, points, max_level: int | None = None):
        active = self.physels if max_level is None else [p for p in self.physels if p.level <= max_level]
        pos_group = [p for p in active if p.sign >= 0]
        neg_group = [p for p in active if p.sign < 0]
        if not pos_group:
            pts = np.asarray(points, dtype=float)
            scalar = pts.ndim == 1
            n = 1 if scalar else len(pts)
            d_inf = np.full(n, np.inf)
            n_def = np.tile(np.array([0.0, 0.0, 1.0]), (n, 1))
            return (float(d_inf[0]), n_def[0]) if scalar else (d_inf, n_def)

        d_plus, g_plus = self._smin_group(pos_group, points)
        if not neg_group:
            normal = g_plus / np.maximum(np.linalg.norm(g_plus, axis=-1, keepdims=True), 1e-12)
            return d_plus, normal

        d_minus, g_minus = self._smin_group(neg_group, points)
        neg_d_minus = -d_minus
        # C1 quadratic smooth-max CSG difference (max bias h/4 = 0.5mm at exact seam, zero bias beyond h)
        h = min(0.002, 0.1 / max(self.smooth_min_k, 1.0))
        diff = d_plus - neg_d_minus
        t = np.maximum(h - np.abs(diff), 0.0)
        distance = np.maximum(d_plus, neg_d_minus) + (t * t) / (4.0 * h)
        u = t / (2.0 * h)
        a_wins = diff >= 0.0
        w_p = np.where(a_wins, 1.0 - u, u)
        w_m = 1.0 - w_p
        gradient = np.expand_dims(w_p, -1) * g_plus - np.expand_dims(w_m, -1) * g_minus
        gnorm = np.linalg.norm(gradient, axis=-1, keepdims=True)
        # Deterministic fallback if competing positive/negative gradients cancel near a seam
        g_plus_norm = g_plus / np.maximum(np.linalg.norm(g_plus, axis=-1, keepdims=True), 1e-12)
        normal = np.where(gnorm > 1e-8, gradient / np.maximum(gnorm, 1e-12), g_plus_norm)
        return distance, normal

    def sdf(self, points, max_level: int | None = None):
        return self.sdf_and_normal(points, max_level=max_level)[0]

    def bounding_sphere(self):
        solids = [p for p in self.physels if p.sign >= 0] or self.physels
        if not solids:
            return np.zeros(3), 0.0
        center = np.mean([p.pos for p in solids], axis=0)
        radius = max(np.linalg.norm(p.pos - center) + p.bounding_radius() for p in solids)
        return center, float(radius)

    def net_volume_estimate(self) -> float:
        pos_v = sum(p.volume_estimate() for p in self.physels if p.sign >= 0)
        neg_v = sum(p.volume_estimate() for p in self.physels if p.sign < 0)
        return float(max(1e-12, pos_v - neg_v))

    def total_mass_belief(self):
        solids = [p for p in self.physels if p.sign >= 0]
        mean = sum(p.belief.mass_kg.mean for p in solids)
        std = np.sqrt(sum(p.belief.mass_kg.std**2 for p in solids))
        return GaussianParam(mean, std)

    def com_world(self):
        solids = [p for p in self.physels if p.sign >= 0]
        masses = np.array([p.belief.mass_kg.mean for p in solids])
        if not len(masses) or float(np.sum(masses)) <= 1e-15:
            return np.mean([p.pos for p in solids], axis=0) if solids else np.zeros(3)
        return np.average(np.array([p.pos for p in solids]), axis=0, weights=masses)

    def to_dict(self):
        data = {"id": self.id, "regime": self.regime, "smooth_min_k": self.smooth_min_k,
                "physels": [p.to_dict() for p in self.physels]}
        if self.container_id is not None:
            data["container_id"] = self.container_id
        if self.fill_ratio_belief is not None:
            data["fill_ratio_belief"] = self.fill_ratio_belief.to_list()
        if self.viscosity_pas is not None:
            data["viscosity_pas"] = self.viscosity_pas.to_list()
        if self.skin_ref is not None:
            data["skin_ref"] = self.skin_ref
        return data

    @classmethod
    def from_dict(cls, data):
        raw = data.get("physels")
        if raw is None and data.get("proxy_physel") is not None:
            raw = [data["proxy_physel"]]
        return cls(data["id"], data["regime"], [Physel.from_dict(item) for item in (raw or [])],
                   data.get("smooth_min_k", 40.0), data.get("container_id"),
                   GaussianParam.from_value(data["fill_ratio_belief"]) if data.get("fill_ratio_belief") else None,
                   GaussianParam.from_value(data["viscosity_pas"]) if data.get("viscosity_pas") else None,
                   data.get("skin_ref"))
