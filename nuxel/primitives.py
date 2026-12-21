from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Literal

import numpy as np
from scipy.special import beta

from .native import eval_body_sdf_normal_c


@lru_cache(maxsize=4096)
def _sq_volume_factor(e1: float, e2: float) -> float:
    return float(2.0 * e1 * e2 * beta(e1 / 2.0 + 1.0, e1) * beta(e2 / 2.0, e2 / 2.0))


@lru_cache(maxsize=1024)
def _sq_taper_kz(e1: float) -> float:
    a1 = max(float(e1), 1e-4)
    return 0.6 * float(beta(a1, 1.5 * a1) / beta(a1, 0.5 * a1))


def quat_normalize(q):
    w = float(q[0])
    x = float(q[1])
    y = float(q[2])
    z = float(q[3])
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if norm < 1e-15:
        raise ValueError("zero quaternion")
    inv = 1.0 / norm
    return np.array((w * inv, x * inv, y * inv, z * inv), dtype=float)


def quat_to_rotmat(q):
    w = float(q[0])
    x = float(q[1])
    y = float(q[2])
    z = float(q[3])
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if norm < 1e-15:
        raise ValueError("zero quaternion")
    inv = 1.0 / norm
    w *= inv
    x *= inv
    y *= inv
    z *= inv
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array((
        (1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)),
        (2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)),
        (2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)),
    ), dtype=float)


def rotmat_to_quat(rotation):
    r00, r01, r02 = float(rotation[0, 0]), float(rotation[0, 1]), float(rotation[0, 2])
    r10, r11, r12 = float(rotation[1, 0]), float(rotation[1, 1]), float(rotation[1, 2])
    r20, r21, r22 = float(rotation[2, 0]), float(rotation[2, 1]), float(rotation[2, 2])
    trace = r00 + r11 + r22
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        inv_s = 1.0 / s
        q = (0.25 * s, (r21 - r12) * inv_s, (r02 - r20) * inv_s, (r10 - r01) * inv_s)
    elif r00 >= r11 and r00 >= r22:
        s = math.sqrt(1.0 + r00 - r11 - r22) * 2.0
        inv_s = 1.0 / s
        q = ((r21 - r12) * inv_s, 0.25 * s, (r01 + r10) * inv_s, (r02 + r20) * inv_s)
    elif r11 >= r22:
        s = math.sqrt(1.0 - r00 + r11 - r22) * 2.0
        inv_s = 1.0 / s
        q = ((r02 - r20) * inv_s, (r01 + r10) * inv_s, 0.25 * s, (r12 + r21) * inv_s)
    else:
        s = math.sqrt(1.0 - r00 - r11 + r22) * 2.0
        inv_s = 1.0 / s
        q = ((r10 - r01) * inv_s, (r02 + r20) * inv_s, (r12 + r21) * inv_s, 0.25 * s)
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

    def clone(self) -> "GaussianParam":
        obj = object.__new__(GaussianParam)
        obj.mean = self.mean
        obj.std = self.std
        return obj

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
    restitution: GaussianParam = field(default_factory=lambda: GaussianParam(0.1, 0.0))

    def clone(self) -> "MaterialBelief":
        obj = object.__new__(MaterialBelief)
        obj.mass_kg = self.mass_kg.clone()
        obj.friction = self.friction.clone()
        obj.stiffness_npm = self.stiffness_npm.clone()
        obj.damping_ratio = self.damping_ratio.clone()
        obj.yield_force_n = self.yield_force_n.clone()
        obj.restitution = self.restitution.clone()
        return obj

    def has_nondefault_restitution(self) -> bool:
        return abs(self.restitution.mean - 0.1) > 1e-9 or self.restitution.std > 1e-9

    def to_dict(self):
        names = ("mass_kg", "friction", "stiffness_npm", "damping_ratio", "yield_force_n")
        out = {name: getattr(self, name).to_list() for name in names}
        if self.has_nondefault_restitution():
            out["restitution"] = self.restitution.to_list()
        return out

    @classmethod
    def from_dict(cls, data):
        names = ("mass_kg", "friction", "stiffness_npm", "damping_ratio", "yield_force_n", "restitution")
        return cls(**{name: GaussianParam.from_value(data[name]) for name in names if name in data})

    def max_relative_uncertainty(self):
        names = ("mass_kg", "friction", "stiffness_npm", "damping_ratio", "yield_force_n", "restitution")
        return max(getattr(self, name).relative_uncertainty() for name in names)


@dataclass
class ComplianceMode:
    axis: str | tuple[float, float, float]
    gain_mpn: GaussianParam

    def clone(self) -> "ComplianceMode":
        obj = object.__new__(ComplianceMode)
        obj.axis = tuple(self.axis) if isinstance(self.axis, tuple) else self.axis
        obj.gain_mpn = self.gain_mpn.clone()
        return obj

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
class Nuxel:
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
    taper: np.ndarray = field(default_factory=lambda: np.zeros(2))
    bend: np.ndarray = field(default_factory=lambda: np.zeros(2))
    tentative: bool = False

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
        self.taper = np.clip(_reshape_vector(self.taper, 2), -0.95, 0.95)
        bend_vec = _reshape_vector(self.bend, 2)
        bend_k = float(bend_vec[0])
        bend_a = float(((bend_vec[1] + math.pi) % (2.0 * math.pi)) - math.pi) if abs(bend_k) > 1e-9 else 0.0
        self.bend = np.array([bend_k, bend_a], dtype=float)
        if self.sign not in (-1, 1):
            raise ValueError(f"sign must be +1 or -1, got {self.sign}")
        if self.level < 0:
            raise ValueError(f"level must be nonnegative, got {self.level}")
        if self.parent_pid is not None and self.parent_pid == self.pid:
            raise ValueError(f"nuxel {self.pid} cannot be its own parent")
        if np.any(self.size <= 0):
            raise ValueError("size must be positive")
        self._validate_barr_params()

    def _validate_barr_params(self) -> None:
        """Enforce Barr (1984) strict invertibility / non-folding domain (J_bend = 1 - k*u > 0 and |k|*a_z < pi)."""
        bend_k = float(self.bend[0])
        bend_a = float(self.bend[1])
        kx, ky = float(self.taper[0]), float(self.taper[1])
        if abs(kx) > 0.95 or abs(ky) > 0.95:
            raise ValueError(f"Barr taper must satisfy |kx|, |ky| <= 0.95, got ({kx}, {ky})")
        if abs(bend_k) > 1e-9:
            ax, ay, az = float(self.size[0]), float(self.size[1]), float(self.size[2])
            u_max = abs(math.cos(bend_a)) * ax * (1.0 + abs(kx)) + abs(math.sin(bend_a)) * ay * (1.0 + abs(ky))
            if abs(bend_k) * u_max >= 0.95:
                raise ValueError(
                    f"Barr bend folds cross-section: |k|*u_max={abs(bend_k)*u_max:.3f} >= 0.95 "
                    f"(bend_k={bend_k}, u_max={u_max:.4f}m)"
                )
            if abs(bend_k) * az >= math.pi - 0.05:
                raise ValueError(
                    f"Barr bend wraps beyond pi radians: |k|*a_z={abs(bend_k)*az:.3f} >= {math.pi - 0.05:.3f}"
                )

    def clone(self) -> "Nuxel":
        obj = object.__new__(Nuxel)
        obj.pid = self.pid
        obj.pos = self.pos.copy()
        obj.quat = self.quat.copy()
        obj.size = self.size.copy()
        obj.eps = self.eps.copy()
        obj.shell = self.shell
        obj.lin_vel = self.lin_vel.copy()
        obj.ang_vel = self.ang_vel.copy()
        obj.belief = self.belief.clone()
        obj.compliance_modes = [m.clone() for m in self.compliance_modes] if self.compliance_modes else []
        obj.sign = self.sign
        obj.level = self.level
        obj.parent_pid = self.parent_pid
        obj.taper = self.taper.copy()
        obj.bend = self.bend.copy()
        obj.tentative = self.tentative
        return obj

    def is_deformed(self) -> bool:
        return bool(
            abs(float(self.taper[0])) > 1e-6
            or abs(float(self.taper[1])) > 1e-6
            or abs(float(self.bend[0])) > 1e-6
        )

    def deform_forward_local(self, points_local: np.ndarray) -> np.ndarray:
        """Apply exact Barr (1984) taper-then-bend deformation in local coordinates."""
        pts = np.asarray(points_local, dtype=float)
        scalar = pts.ndim == 1
        p = pts.reshape(-1, 3).copy()
        if not self.is_deformed():
            return p[0] if scalar else p
        kx, ky = float(self.taper[0]), float(self.taper[1])
        if abs(kx) > 1e-9 or abs(ky) > 1e-9:
            az = max(float(self.size[2]), 1e-9)
            z_norm = np.clip(p[:, 2] / az, -1.0, 1.0)
            p[:, 0] *= np.maximum(0.05, 1.0 + kx * z_norm)
            p[:, 1] *= np.maximum(0.05, 1.0 + ky * z_norm)
        kb, alpha = float(self.bend[0]), float(self.bend[1])
        if abs(kb) > 1e-9:
            ca, sa = math.cos(alpha), math.sin(alpha)
            u = ca * p[:, 0] + sa * p[:, 1]
            v = -sa * p[:, 0] + ca * p[:, 1]
            R = 1.0 / kb
            theta = kb * p[:, 2]
            r_eff = R - u
            u_new = R - r_eff * np.cos(theta)
            z_new = r_eff * np.sin(theta)
            p[:, 0] = ca * u_new - sa * v
            p[:, 1] = sa * u_new + ca * v
            p[:, 2] = z_new
        return p[0] if scalar else p

    def deform_inverse_local(self, points_local: np.ndarray) -> np.ndarray:
        """Exact analytical inverse Barr (1984) warp: deformed local -> undeformed superquadric space."""
        pts = np.asarray(points_local, dtype=float)
        scalar = pts.ndim == 1
        p = pts.reshape(-1, 3).copy()
        if not self.is_deformed():
            return p[0] if scalar else p
        kb, alpha = float(self.bend[0]), float(self.bend[1])
        if abs(kb) > 1e-9:
            ca, sa = math.cos(alpha), math.sin(alpha)
            u_new = ca * p[:, 0] + sa * p[:, 1]
            v = -sa * p[:, 0] + ca * p[:, 1]
            R = 1.0 / kb
            sgn = 1.0 if kb > 0.0 else -1.0
            du = sgn * (R - u_new)
            phi = np.arctan2(p[:, 2], du)
            z1 = phi / abs(kb)
            r_abs = np.hypot(du, p[:, 2])
            u1 = R - sgn * r_abs
            p[:, 0] = ca * u1 - sa * v
            p[:, 1] = sa * u1 + ca * v
            p[:, 2] = z1
        kx, ky = float(self.taper[0]), float(self.taper[1])
        if abs(kx) > 1e-9 or abs(ky) > 1e-9:
            az = max(float(self.size[2]), 1e-9)
            z_norm = np.clip(p[:, 2] / az, -1.0, 1.0)
            p[:, 0] /= np.maximum(0.05, 1.0 + kx * z_norm)
            p[:, 1] /= np.maximum(0.05, 1.0 + ky * z_norm)
        return p[0] if scalar else p

    def _sdf_undeformed_local(self, points):
        """Homogeneous log-domain radial superquadric SDF in undeformed local coordinates."""
        points = np.asarray(points, dtype=float)
        scalar = points.ndim == 1
        x = points.reshape(-1, 3)
        ax, ay, az = float(self.size[0]), float(self.size[1]), float(self.size[2])
        e1, e2 = float(self.eps[0]), float(self.eps[1])
        r = np.linalg.norm(x, axis=1)
        origin = r < 1e-12
        r_safe = np.where(origin, 1.0, r)
        u = x / r_safe[:, None]
        u[origin] = np.array([1.0, 0.0, 0.0])

        abs_u = np.abs(u)
        ux_s = abs_u[:, 0] / ax
        uy_s = abs_u[:, 1] / ay
        uz_s = abs_u[:, 2] / az
        p = 2.0 / e2
        q = 2.0 / e1

        # Stabilized log-domain directional surface radius rho(u) = F(u)^(-e1 / 2)
        m_xy = np.maximum(ux_s, uy_s)
        has_xy = m_xy > 1e-30
        m_xy_safe = np.where(has_xy, m_xy, 1.0)
        rx = np.where(has_xy, ux_s / m_xy_safe, 0.0)
        ry = np.where(has_xy, uy_s / m_xy_safe, 0.0)
        rx_p = rx ** p
        ry_p = ry ** p
        d_xy = np.where(has_xy, rx_p + ry_p, 1.0)
        log_A = np.where(has_xy, (e2 / e1) * (p * np.log(m_xy_safe) + np.log(d_xy)), -1e30)

        has_z = uz_s > 1e-30
        uz_safe = np.where(has_z, uz_s, 1.0)
        log_B = np.where(has_z, q * np.log(uz_safe), -1e30)

        log_F = np.logaddexp(log_A, log_B)
        rho = np.exp(-0.5 * e1 * log_F)
        d_solid = r - rho

        # Exact analytical gradient of d_solid = r - rho(x / r) with zero cancellation
        w_A = np.exp(np.clip(log_A - log_F, -745.0, 0.0))
        drho_du = np.zeros_like(u)
        # p >= 1 so rx**(p-1) is smooth and finite even at u_x == 0
        rx_pm1 = np.where(rx > 0.0, rx ** (p - 1.0), 1.0 if abs(p - 1.0) < 1e-12 else 0.0)
        ry_pm1 = np.where(ry > 0.0, ry ** (p - 1.0), 1.0 if abs(p - 1.0) < 1e-12 else 0.0)
        drho_du[:, 0] = np.where(
            has_xy,
            -rho * w_A * np.sign(u[:, 0]) * rx_pm1 / (ax * m_xy_safe * d_xy),
            0.0,
        )
        drho_du[:, 1] = np.where(
            has_xy,
            -rho * w_A * np.sign(u[:, 1]) * ry_pm1 / (ay * m_xy_safe * d_xy),
            0.0,
        )
        # w_B / |u_z| = exp((q-1)*log(uz_s) - log(az) - log_F), finite even as u_z -> 0
        log_z_coeff = np.where(has_z, (q - 1.0) * np.log(uz_safe) - np.log(az) - log_F, -1e30)
        z_coeff = np.where(has_z, np.exp(np.clip(log_z_coeff, -745.0, 50.0)), 0.0)
        drho_du[:, 2] = -rho * np.sign(u[:, 2]) * z_coeff

        # Tangential projection g_perp = drho_du - (u . drho_du) u eliminates radial cancellation
        radial_dot = np.sum(u * drho_du, axis=1, keepdims=True)
        g_perp = drho_du - radial_dot * u
        grad = u - g_perp / r_safe[:, None]

        d_solid[origin] = -min(ax, ay, az)
        grad[origin] = np.array([1.0, 0.0, 0.0])
        if self.shell > 0.0:
            inside = d_solid < 0.0
            grad[inside] *= -1.0
            distance = np.abs(d_solid) - self.shell / 2.0
        else:
            distance = d_solid
        normal = grad / np.maximum(np.linalg.norm(grad, axis=1, keepdims=True), 1e-12)
        if scalar:
            return float(distance[0]), grad[0], normal[0]
        return distance, grad, normal

    def _deform_inverse_and_jacobian(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Exact analytical inverse Barr warp p0=T^{-1}(x) and its 3x3 Jacobian dp0/dx (shape N,3,3)."""
        n = len(pts)
        p = pts.copy()
        J_bend = np.broadcast_to(np.eye(3, dtype=float), (n, 3, 3)).copy()
        kb, alpha = float(self.bend[0]), float(self.bend[1])
        if abs(kb) > 1e-9:
            ca, sa = math.cos(alpha), math.sin(alpha)
            u_new = ca * p[:, 0] + sa * p[:, 1]
            v = -sa * p[:, 0] + ca * p[:, 1]
            z_new = p[:, 2].copy()
            R = 1.0 / kb
            sgn = 1.0 if kb > 0.0 else -1.0
            du = sgn * (R - u_new)
            r_abs = np.maximum(np.hypot(du, z_new), 1e-9)
            r2 = r_abs * r_abs
            phi = np.arctan2(z_new, du)
            z1 = phi / abs(kb)
            u1 = R - sgn * r_abs
            p[:, 0] = ca * u1 - sa * v
            p[:, 1] = sa * u1 + ca * v
            p[:, 2] = z1
            # Exact Jacobian in (u_new, v, z_new) frame:
            # du1/du_new = du / r_abs, du1/dz_new = -sgn * z_new / r_abs
            # dz1/du_new = sgn * z_new / (|kb| * r2), dz1/dz_new = du / (|kb| * r2)
            # Wait: check du = sgn*(R - u_new) => d(du)/du_new = -sgn.
            # d(r_abs)/du_new = (du / r_abs) * (-sgn) => du1/du_new = -sgn * (-sgn * du / r_abs) = +du / r_abs!
            # d(phi)/du_new = (-z_new / r2) * (-sgn) = +sgn * z_new / r2 => dz1/du_new = sgn * z_new / (|kb| * r2)!
            # d(phi)/dz_new = du / r2 => dz1/dz_new = du / (|kb| * r2)!
            R_a = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]], dtype=float)
            J_uv = np.zeros((n, 3, 3), dtype=float)
            J_uv[:, 0, 0] = du / r_abs
            J_uv[:, 0, 2] = -sgn * z_new / r_abs
            J_uv[:, 1, 1] = 1.0
            J_uv[:, 2, 0] = sgn * z_new / (abs(kb) * r2)
            J_uv[:, 2, 2] = du / (abs(kb) * r2)
            # J_bend = R_a @ J_uv @ R_a.T
            J_bend = np.einsum("ij,njk,lk->nil", R_a, J_uv, R_a)

        J_taper = np.broadcast_to(np.eye(3, dtype=float), (n, 3, 3)).copy()
        kx, ky = float(self.taper[0]), float(self.taper[1])
        if abs(kx) > 1e-9 or abs(ky) > 1e-9:
            az = max(float(self.size[2]), 1e-9)
            z1_raw = p[:, 2]
            in_z = (z1_raw >= -az) & (z1_raw <= az)
            z_norm = np.clip(z1_raw / az, -1.0, 1.0)
            sx_raw = 1.0 + kx * z_norm
            sy_raw = 1.0 + ky * z_norm
            sx = np.maximum(0.05, sx_raw)
            sy = np.maximum(0.05, sy_raw)
            x1, y1 = p[:, 0].copy(), p[:, 1].copy()
            p[:, 0] = x1 / sx
            p[:, 1] = y1 / sy
            J_taper[:, 0, 0] = 1.0 / sx
            J_taper[:, 1, 1] = 1.0 / sy
            dsx_dz = np.where(in_z & (sx_raw > 0.05), kx / az, 0.0)
            dsy_dz = np.where(in_z & (sy_raw > 0.05), ky / az, 0.0)
            J_taper[:, 0, 2] = -x1 * dsx_dz / (sx * sx)
            J_taper[:, 1, 2] = -y1 * dsy_dz / (sy * sy)

        J_total = np.einsum("nij,njk->nik", J_taper, J_bend)
        return p, J_total

    def _sdf_local(self, points):
        """Analytical superquadric SDF with zero-overhead fast path and exact chain-rule Barr gradient."""
        if not self.is_deformed():
            return self._sdf_undeformed_local(points)
        pts = np.asarray(points, dtype=float)
        scalar = pts.ndim == 1
        x = pts.reshape(-1, 3)
        p0, J_inv = self._deform_inverse_and_jacobian(x)
        d0, g0, _ = self._sdf_undeformed_local(p0)
        # Exact analytical chain-rule gradient: grad_x d = J_{T^-1}^T @ grad_{p0} d0 (zero center cancellation!)
        grad = np.einsum("nji,nj->ni", J_inv, g0)
        gnorm = np.linalg.norm(grad, axis=1, keepdims=True)
        # Guard any exact singular point with deterministic unit normal (never divide by 1e-12!)
        degenerate = gnorm[:, 0] < 1e-8
        if np.any(degenerate):
            grad[degenerate] = np.array([1.0, 0.0, 0.0], dtype=float)
            gnorm = np.linalg.norm(grad, axis=1, keepdims=True)
        normal = grad / np.maximum(gnorm, 1e-12)
        if scalar:
            return float(d0[0]), grad[0], normal[0]
        return d0, grad, normal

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
        pts = np.asarray(points, dtype=float)
        if pts.ndim >= 2 and pts.shape[0] >= 16:
            c_res = eval_body_sdf_normal_c([self], [], pts, 40.0, quat_to_rotmat)
            if c_res is not None:
                return c_res
        local = world_to_local(pts, self.pos, self.quat)
        distance, gradient, _ = self._sdf_local(local)
        rotation = quat_to_rotmat(self.quat)
        world_gradient = np.asarray(gradient) @ rotation.T
        normal = world_gradient / np.maximum(np.linalg.norm(world_gradient, axis=-1, keepdims=True), 1e-12)
        return distance, normal

    def sdf(self, points):
        return self.sdf_and_normal(points)[0]

    def bounding_radius(self):
        ax, ay, az = float(self.size[0]), float(self.size[1]), float(self.size[2])
        if not self.is_deformed():
            return float(np.linalg.norm(self.size) + self.shell / 2.0)
        kx, ky = abs(float(self.taper[0])), abs(float(self.taper[1]))
        kb = abs(float(self.bend[0]))
        base_r = float(np.linalg.norm([ax * (1.0 + kx), ay * (1.0 + ky), az]))
        bend_factor = 1.0 + 0.35 * min(kb * az, 2.0)
        return float(base_r * bend_factor + self.shell / 2.0)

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
        if self.is_deformed():
            local = self.deform_forward_local(local)
        points = local_to_world(local, self.pos, self.quat)
        _, normals = self.sdf_and_normal(points)
        return points, normals

    def sample_surface_points(self, n_points=256, seed=0):
        return self.sample_surface(n_points, seed)[0]

    def deformed_moments_local(self, grid_n: int = 12) -> tuple[float, np.ndarray, np.ndarray]:
        """Deterministic quadrature (volume, local_centroid, unit_density_inertia_about_centroid) for deformed nuxels."""
        if not self.is_deformed():
            v = self.volume_estimate()
            return v, np.zeros(3, dtype=float), np.zeros((3, 3), dtype=float)
        ax, ay, az = float(self.size[0]), float(self.size[1]), float(self.size[2])
        lin = np.linspace(-1.0 + 1.0 / grid_n, 1.0 - 1.0 / grid_n, grid_n)
        gx, gy, gz = np.meshgrid(lin * ax, lin * ay, lin * az, indexing="ij")
        p0 = np.column_stack((gx.ravel(), gy.ravel(), gz.ravel()))
        d0, _, _ = self._sdf_undeformed_local(p0)
        inside = d0 <= 0.0
        if not np.any(inside):
            return self.volume_estimate(), np.zeros(3, dtype=float), np.zeros((3, 3), dtype=float)
        p0_in = p0[inside]
        # Exact Jacobian determinant of forward Barr taper+bend at each undeformed cell!
        kx, ky = float(self.taper[0]), float(self.taper[1])
        z_norm = np.clip(p0_in[:, 2] / max(az, 1e-9), -1.0, 1.0)
        sx = np.maximum(0.05, 1.0 + kx * z_norm)
        sy = np.maximum(0.05, 1.0 + ky * z_norm)
        det_j = sx * sy
        kb, alpha = float(self.bend[0]), float(self.bend[1])
        if abs(kb) > 1e-9:
            u1 = math.cos(alpha) * (p0_in[:, 0] * sx) + math.sin(alpha) * (p0_in[:, 1] * sy)
            det_j = det_j * np.maximum(0.01, 1.0 - kb * u1)
        cell_v0 = (2.0 * ax / grid_n) * (2.0 * ay / grid_n) * (2.0 * az / grid_n)
        w = cell_v0 * det_j
        vol = float(np.sum(w))
        p_def = self.deform_forward_local(p0_in)
        centroid = np.average(p_def, axis=0, weights=w)
        rel = p_def - centroid
        r2 = np.sum(rel * rel, axis=1)
        I_unit = float(np.sum(w * r2)) * np.eye(3) - (rel.T * w) @ rel
        return vol, centroid, I_unit

    def centroid_world(self) -> np.ndarray:
        """World geometric centroid (accounts for Barr taper/bend centroid shift when deformed)."""
        if not self.is_deformed():
            return np.asarray(self.pos, dtype=float)
        _, c_loc, _ = self.deformed_moments_local(grid_n=10)
        return np.asarray(local_to_world(c_loc, self.pos, self.quat), dtype=float)

    def volume_estimate(self):
        e1, e2 = float(self.eps[0]), float(self.eps[1])
        ax, ay, az = float(self.size[0]), float(self.size[1]), float(self.size[2])
        v0 = ax * ay * az * _sq_volume_factor(e1, e2)
        kx, ky = float(self.taper[0]), float(self.taper[1])
        if abs(kx * ky) > 1e-9:
            v0 *= max(0.05, 1.0 + kx * ky * _sq_taper_kz(e1))
        return float(v0)

    def to_dict(self):
        shape_d = {
            "type": "superquadric", "size": self.size.tolist(),
            "eps": self.eps.tolist(), "shell": self.shell,
        }
        if abs(float(self.taper[0])) > 1e-9 or abs(float(self.taper[1])) > 1e-9:
            shape_d["taper"] = self.taper.tolist()
        if abs(float(self.bend[0])) > 1e-9:
            shape_d["bend"] = self.bend.tolist()
        data = {
            "pid": self.pid,
            "shape": shape_d,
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
        if self.tentative:
            data["tentative"] = True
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
                   parent_pid=data.get("parent_pid"),
                   taper=shape.get("taper", [0.0, 0.0]),
                   bend=shape.get("bend", [0.0, 0.0]),
                   tentative=bool(data.get("tentative", False)))


@dataclass
class NuxelBody:
    id: str
    regime: Literal["fixed", "rigid", "articulated", "elastoplastic", "granular", "fluid"]
    nuxels: list[Nuxel]
    smooth_min_k: float = 40.0
    container_id: str | None = None
    fill_ratio_belief: GaussianParam | None = None
    viscosity_pas: GaussianParam | None = None
    skin_ref: dict | None = None

    def __post_init__(self):
        pids = {p.pid for p in self.nuxels}
        for p in self.nuxels:
            if p.parent_pid is not None and p.parent_pid not in pids:
                raise ValueError(f"unknown parent_pid {p.parent_pid!r} in body {self.id!r}")

    def clone(self) -> "NuxelBody":
        obj = object.__new__(NuxelBody)
        obj.id = self.id
        obj.regime = self.regime
        obj.nuxels = [p.clone() for p in self.nuxels]
        obj.smooth_min_k = self.smooth_min_k
        obj.container_id = self.container_id
        obj.fill_ratio_belief = self.fill_ratio_belief.clone() if self.fill_ratio_belief is not None else None
        obj.viscosity_pas = self.viscosity_pas.clone() if self.viscosity_pas is not None else None
        obj.skin_ref = dict(self.skin_ref) if self.skin_ref is not None else None
        return obj

    def _smin_group(self, group: list[Nuxel], points):
        distances, gradients = [], []
        for nuxel in group:
            local = world_to_local(points, nuxel.pos, nuxel.quat)
            distance, gradient, _ = nuxel._sdf_local(local)
            gradients.append(np.asarray(gradient) @ quat_to_rotmat(nuxel.quat).T)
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
        active = self.nuxels if max_level is None else [p for p in self.nuxels if p.level <= max_level]
        pos_group = [p for p in active if p.sign >= 0]
        neg_group = [p for p in active if p.sign < 0]
        if not pos_group:
            pts = np.asarray(points, dtype=float)
            scalar = pts.ndim == 1
            n = 1 if scalar else len(pts)
            d_inf = np.full(n, np.inf)
            n_def = np.tile(np.array([0.0, 0.0, 1.0]), (n, 1))
            return (float(d_inf[0]), n_def[0]) if scalar else (d_inf, n_def)

        pts_arr = np.asarray(points, dtype=float)
        if pts_arr.ndim >= 2 and pts_arr.shape[0] >= 16:
            c_res = eval_body_sdf_normal_c(pos_group, neg_group, pts_arr, self.smooth_min_k, quat_to_rotmat)
            if c_res is not None:
                return c_res

        d_plus, g_plus = self._smin_group(pos_group, pts_arr)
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
        solids = [p for p in self.nuxels if p.sign >= 0] or self.nuxels
        if not solids:
            return np.zeros(3), 0.0
        center = np.mean([p.pos for p in solids], axis=0)
        radius = max(np.linalg.norm(p.pos - center) + p.bounding_radius() for p in solids)
        return center, float(radius)

    def net_volume_estimate(self) -> float:
        pos_v = sum(p.volume_estimate() for p in self.nuxels if p.sign >= 0)
        neg_v = sum(p.volume_estimate() for p in self.nuxels if p.sign < 0)
        return float(max(1e-12, pos_v - neg_v))

    def total_mass_belief(self):
        solids = [p for p in self.nuxels if p.sign >= 0]
        mean = sum(p.belief.mass_kg.mean for p in solids)
        std = np.sqrt(sum(p.belief.mass_kg.std**2 for p in solids))
        return GaussianParam(mean, std)

    def com_world(self):
        solids = [p for p in self.nuxels if p.sign >= 0]
        n = len(solids)
        if n == 0:
            return np.zeros(3)
        if n == 1:
            return solids[0].centroid_world()
        m_sum = 0.0
        cx = cy = cz = 0.0
        for p in solids:
            m = p.belief.mass_kg.mean
            c = p.centroid_world()
            m_sum += m
            cx += m * float(c[0])
            cy += m * float(c[1])
            cz += m * float(c[2])
        if m_sum <= 1e-15:
            inv = 1.0 / n
            sx = sy = sz = 0.0
            for p in solids:
                c = p.centroid_world()
                sx += float(c[0])
                sy += float(c[1])
                sz += float(c[2])
            return np.array((sx * inv, sy * inv, sz * inv), dtype=float)
        inv = 1.0 / m_sum
        return np.array((cx * inv, cy * inv, cz * inv), dtype=float)

    def is_hollow(self) -> bool:
        return any(p.sign < 0 for p in self.nuxels)

    def geom_center_world(self) -> np.ndarray:
        solids = [p for p in self.nuxels if p.sign >= 0]
        if not solids:
            return np.zeros(3)
        vols = np.array([max(p.volume_estimate(), 1e-12) for p in solids], dtype=float)
        return np.average(np.array([p.centroid_world() for p in solids]), axis=0, weights=vols)

    def com_offset_from_geom_center(self) -> np.ndarray:
        """Signed 3D CoM offset (m) relative to geometric volume centroid (Class III inertial eccentricity)."""
        return np.asarray(self.com_world(), dtype=float) - self.geom_center_world()

    def to_dict(self):
        data = {"id": self.id, "regime": self.regime, "smooth_min_k": self.smooth_min_k,
                "nuxels": [p.to_dict() for p in self.nuxels]}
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
        raw = data.get("nuxels")
        if raw is None:
            raw = data.get("physels")
        if raw is None and data.get("proxy_nuxel") is not None:
            raw = [data["proxy_nuxel"]]
        elif raw is None and data.get("proxy_physel") is not None:
            raw = [data["proxy_physel"]]
        return cls(data["id"], data["regime"], [Nuxel.from_dict(item) for item in (raw or [])],
                   data.get("smooth_min_k", 40.0), data.get("container_id"),
                   GaussianParam.from_value(data["fill_ratio_belief"]) if data.get("fill_ratio_belief") else None,
                   GaussianParam.from_value(data["viscosity_pas"]) if data.get("viscosity_pas") else None,
                   data.get("skin_ref"))
