"""Nuxel v2.0 Native Interaction Engine: 4-Class Epistemic Probing, Strict Safe Analytical Planning,
Real MuJoCo 4.1.0 Dual-Finger Pinch & Wrench Execution, and Replayable Canonical TokenPatch Updates.

Property Observability-Interaction Taxonomy:
  - Class I  (Optically Observable):  pose, size, eps, Barr taper/bend (D), visible hollow cavities.
  - Class II (Contact-Excitable):     mass, friction, stiffness, yield_force, restitution (M).
  - Class III (Inertial / Interior):  hidden interior hollow cavity P(sign=-1), off-center Delta-CoM ballast P.
  - Class IV (Kinematic / Local):     joint_mode (locked/prismatic/revolute), offset pivot JP, sfric, SWAP oil patch SP.
"""

from __future__ import annotations

import copy
import difflib
import math
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from .bridges.mujoco_bridge import compile_to_mujoco_xml, contact_drop_effective_params, geom_support_half_z
from .interactions import JointEdge, SurfacePatchEdge
from .primitives import (
    GaussianParam,
    MaterialBelief,
    Nuxel,
    NuxelBody,
    quat_normalize,
    quat_to_rotmat,
)
from .tokenizer import AXES, NuxelTokenizer, decode_world_codec, encode_world_codec
from .world import NuxelWorld

_FAST_DEC_TOKENIZER = NuxelTokenizer(n_bins=1024)

PROPERTY_TAXONOMY: dict[str, tuple[str, ...]] = {
    "class_I_geom": ("pose", "size", "eps", "taper", "bend", "visible_cavity"),
    "class_II_contact": ("mass", "friction", "stiffness", "yield_force", "restitution"),
    "class_III_inertial": ("com_offset", "hidden_cavity"),
    "class_IV_kinematic": ("joint_mode", "joint_friction", "surface_patch"),
}

CHANNEL_TO_CLASS: dict[str, str] = {
    ch: cls_name
    for cls_name, channels in PROPERTY_TAXONOMY.items()
    for ch in channels
}

VALID_PROBE_CHANNELS = frozenset(
    ("mass", "friction", "stiffness", "yield_force", "restitution",
     "com_offset", "hidden_cavity", "joint_mode", "joint_friction", "surface_patch")
)


@dataclass
class FrontierItem:
    body_id: str
    pid: str
    prop_class: str
    channel: str
    uncertainty_score: float
    safe_force_limit_n: float
    reason: str


@dataclass
class SafeProbePlan:
    abstained: bool
    reason: str
    body_id: str
    pid: str
    prop_class: str
    channel: str
    probe_kind: Literal[
        "micro_squeeze",
        "micro_push",
        "eccentric_push",
        "micro_lift",
        "gentle_drop",
        "joint_tug",
        "abstain",
    ]
    contact_point_xyz: np.ndarray
    approach_normal: np.ndarray
    force_vector_n: np.ndarray
    force_magnitude_n: float
    max_safe_force_n: float
    torque_arm_xyz: np.ndarray = field(default_factory=lambda: np.zeros(3))
    drop_height_m: float = 0.0
    duration_s: float = 0.25
    planning_time_ms: float = 0.0
    planned_timestep: float = 0.002
    drop_safety_meta: tuple[float, float, float, float, float, float, float] | None = None
    max_probe_speed_mps: float | None = None


@dataclass
class InteractionObservation:
    probe: SafeProbePlan
    displacement_m: np.ndarray = field(default_factory=lambda: np.zeros(3))
    angular_disp_rad: np.ndarray = field(default_factory=lambda: np.zeros(3))
    indentation_m: float = 0.0
    peak_contact_force_n: float = 0.0
    rebound_height_m: float = 0.0
    hit_table: bool = False
    contact_patch_pos: np.ndarray | None = None
    crushed: bool = False
    toppled: bool = False
    max_tilt_deg: float = 0.0
    initial_body_pos: np.ndarray = field(default_factory=lambda: np.zeros(3))
    final_body_pos: np.ndarray = field(default_factory=lambda: np.zeros(3))
    sim_source: str = "mujoco_4.1"
    safety_confirmed: bool = True


@dataclass
class TokenPatch:
    update_time_ms: float
    serialize_time_ms: float
    body_id: str
    prop_class: str
    channel: str
    structural_change: str | None
    info_gain_nats: float
    removed_lines: list[str]
    added_lines: list[str]
    diff_text: str
    unified_patch: str  # Exact replayable unified diff (applies cleanly to before_tokens -> after_tokens!)
    summary: str
    outlier_damped: bool = False


def apply_unified_token_patch(before_text: str, unified_patch: str) -> str:
    """Apply a replayable `TokenPatch.unified_patch` to `before_text` and return exact `after_text`."""
    if not unified_patch.strip():
        return before_text
    lines = before_text.splitlines()
    patch_lines = unified_patch.splitlines()
    out: list[str] = []
    src_idx = 0
    i = 0
    while i < len(patch_lines):
        ln = patch_lines[i]
        if ln.startswith(("---", "+++")):
            i += 1
            continue
        if ln.startswith("@@"):
            # Parse @@ -a,b +c,d @@
            header = ln.split("@@")[1].strip()
            old_part = header.split()[0]  # -start[,count]
            old_start = int(old_part[1:].split(",")[0])
            target_idx = max(0, old_start - 1) if old_start > 0 else 0
            out.extend(lines[src_idx:target_idx])
            src_idx = target_idx
            i += 1
            while i < len(patch_lines) and not patch_lines[i].startswith("@@"):
                hl = patch_lines[i]
                if hl.startswith(" "):
                    out.append(lines[src_idx])
                    src_idx += 1
                elif hl.startswith("-"):
                    if src_idx >= len(lines) or lines[src_idx] != hl[1:]:
                        raise ValueError(f"Patch mismatch at line {src_idx}: expected {hl[1:]!r}")
                    src_idx += 1
                elif hl.startswith("+"):
                    out.append(hl[1:])
                i += 1
        else:
            i += 1
    out.extend(lines[src_idx:])
    return "\n".join(out)


def _body_primary_solid(body: NuxelBody) -> Nuxel:
    for p in body.nuxels:
        if p.sign >= 0:
            return p
    return body.nuxels[0]


def _find_child_joint(world: NuxelWorld, body_id: str) -> JointEdge | None:
    for edge in world.interactions:
        if isinstance(edge, JointEdge):
            if edge.pair[1].split(".", 1)[0] == body_id:
                return edge
    return None


def _lognormal_bayes_update(
    prior: GaussianParam,
    obs_val: float,
    obs_rel_std: float = 0.12,
    min_val: float = 1e-4,
    max_val: float = 1e7,
) -> tuple[GaussianParam, float]:
    """Exact 1D log-space Bayesian posterior update; returns (updated_param, kl_info_gain_nats).

    Uses exact coordinate-invariant KL divergence D_KL(q_post || p_prior), which is identical
    in physical positive space X and log space ln(X) and always >= 0.
    """
    m0 = max(float(prior.mean), min_val)
    s0 = max(float(prior.std), 1e-5)
    v0 = max(math.log1p((s0 / m0) ** 2), 1e-8)
    mu0 = math.log(m0) - 0.5 * v0

    y = float(np.clip(obs_val, min_val, max_val))
    vy = max(math.log1p(max(obs_rel_std, 1e-3) ** 2), 1e-6)
    muy = math.log(y)

    prec0 = 1.0 / v0
    precy = 1.0 / vy
    v_post = 1.0 / (prec0 + precy)
    mu_post = v_post * (prec0 * mu0 + precy * muy)

    mean_post = float(np.clip(math.exp(mu_post + 0.5 * v_post), min_val, max_val))
    std_post = float(max(1e-5, mean_post * math.sqrt(max(math.expm1(v_post), 1e-10))))
    kl_nats = max(0.0, 0.5 * ((v_post + (mu_post - mu0) ** 2) / v0 - 1.0 + math.log(v0 / v_post)))
    return GaussianParam(mean_post, std_post), kl_nats


def _linear_bayes_update(
    prior: GaussianParam,
    obs_val: float,
    obs_std: float,
    min_val: float = 0.0,
    max_val: float = 1.0,
) -> tuple[GaussianParam, float]:
    """1D Gaussian posterior update clipped to physical bounds; returns exact KL D_KL(q_returned || p)."""
    v0 = max(float(prior.std) ** 2, 1e-8)
    vy = max(float(obs_std) ** 2, 1e-6)
    v_post = 1.0 / (1.0 / v0 + 1.0 / vy)
    m_post = float(np.clip(v_post * (prior.mean / v0 + obs_val / vy), min_val, max_val))
    s_post = float(max(1e-4, min(math.sqrt(v_post), 0.5 * (max_val - min_val))))
    v_ret = s_post * s_post
    kl_nats = max(0.0, 0.5 * ((v_ret + (m_post - float(prior.mean)) ** 2) / v0 - 1.0 + math.log(v0 / v_ret)))
    return GaussianParam(m_post, s_post), kl_nats


def _rotmat_to_rotvec(R: np.ndarray) -> np.ndarray:
    """Exact SO(3) logarithmic map returning 3D rotation vector (rad)."""
    tr = float(np.clip(0.5 * (np.trace(R) - 1.0), -1.0, 1.0))
    angle = math.acos(tr)
    if angle < 1e-7:
        return 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=float)
    if abs(math.pi - angle) < 1e-5:
        vals, vecs = np.linalg.eigh(R)
        axis = vecs[:, int(np.argmax(vals))]
        return angle * axis
    s = 2.0 * math.sin(angle)
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=float) / s
    return angle * axis


def _snap_axis(vec: np.ndarray, tol_deg: float = 18.0) -> np.ndarray:
    v = np.asarray(vec, dtype=float)
    n = float(np.linalg.norm(v))
    if n < 1e-9:
        return np.array([1.0, 0.0, 0.0], dtype=float)
    u = v / n
    best_ax = u
    best_dot = -2.0
    for ax in AXES:
        d = float(np.dot(u, ax))
        if d > best_dot:
            best_dot = d
            best_ax = ax.copy()
    if best_dot >= math.cos(math.radians(tol_deg)):
        return best_ax
    return u


def _body_aabb_z(body: NuxelBody) -> tuple[float, float]:
    """Exact vertical [z_lo, z_hi] bounds matching MuJoCo compiled collision geometry across ALL SO(3) poses!"""
    solids = [p for p in body.nuxels if p.sign >= 0] or body.nuxels
    z_lo = min(float(p.pos[2]) - geom_support_half_z(p) for p in solids)
    z_hi = max(float(p.pos[2]) + geom_support_half_z(p) for p in solids)
    return z_lo, z_hi


def epistemic_frontier(
    world: NuxelWorld,
    uncertainty_thresh: float = 0.20,
    k_safe: float = 2.0,
) -> list[FrontierItem]:
    """Rank uncertain bodies & physical channels across Classes II–IV directly from Nuxel beliefs."""
    items: list[FrontierItem] = []
    for body in world.bodies:
        if body.regime == "fixed" or not body.nuxels:
            continue
        p = _body_primary_solid(body)
        b = p.belief
        f_limit = max(0.0, float(b.yield_force_n.lower_bound(k_safe)))

        rel_k = float(b.stiffness_npm.relative_uncertainty())
        rel_m = float(b.mass_kg.relative_uncertainty())
        rel_mu = float(b.friction.relative_uncertainty())
        rel_fy = float(b.yield_force_n.relative_uncertainty())
        rel_e = float(b.restitution.relative_uncertainty())

        # Class III: Hidden hollow cavity hypothesis on opaque vessels with high stiffness/fragility/mass uncertainty
        is_vessel_like = (float(p.eps[0]) < 0.45) and (float(p.size[2]) >= 0.025)
        if not body.is_hollow() and is_vessel_like and max(rel_k, rel_fy) > uncertainty_thresh:
            score = math.log1p(0.55 * rel_k + 0.45 * rel_fy + 0.35 * rel_m) + 0.12
            items.append(FrontierItem(
                body.id, p.pid, "class_III_inertial", "hidden_cavity", score, f_limit,
                f"opaque vessel with high stiffness/fragility uncertainty (rel_k={rel_k:.2f}, rel_fy={rel_fy:.2f})",
            ))

        if rel_k > uncertainty_thresh:
            items.append(FrontierItem(
                body.id, p.pid, "class_II_contact", "stiffness", math.log1p(rel_k), f_limit,
                f"high stiffness uncertainty (rel_std={rel_k:.2f})",
            ))
        if rel_fy > uncertainty_thresh:
            items.append(FrontierItem(
                body.id, p.pid, "class_II_contact", "yield_force", math.log1p(rel_fy), f_limit,
                f"high yield_force uncertainty (rel_std={rel_fy:.2f})",
            ))
        if rel_m > uncertainty_thresh:
            items.append(FrontierItem(
                body.id, p.pid, "class_II_contact", "mass", math.log1p(rel_m), f_limit,
                f"high mass uncertainty (rel_std={rel_m:.2f})",
            ))
        if rel_mu > uncertainty_thresh:
            items.append(FrontierItem(
                body.id, p.pid, "class_II_contact", "friction", math.log1p(rel_mu), f_limit,
                f"high friction uncertainty (rel_std={rel_mu:.2f})",
            ))
            items.append(FrontierItem(
                body.id, p.pid, "class_IV_kinematic", "surface_patch", math.log1p(rel_mu) * 0.9, f_limit,
                f"potential localized surface contact anomaly (rel_mu={rel_mu:.2f})",
            ))
        if rel_e > uncertainty_thresh:
            items.append(FrontierItem(
                body.id, p.pid, "class_II_contact", "restitution", math.log1p(rel_e) + 0.05, f_limit,
                f"high restitution uncertainty (rel_std={rel_e:.2f})",
            ))

        solids = [nx for nx in body.nuxels if nx.sign >= 0]
        if (
            body.regime in ("rigid", "elastoplastic")
            and len(solids) == 1
            and max(float(p.size[0]), float(p.size[1])) >= 1.3 * min(float(p.size[0]), float(p.size[1]))
            and max(rel_m, rel_mu) > uncertainty_thresh
        ):
            score = math.log1p(0.6 * rel_m + 0.4 * rel_mu) + 0.08
            items.append(FrontierItem(
                body.id, p.pid, "class_III_inertial", "com_offset", score, f_limit,
                f"elongated single-primitive body with uncertain CoM/mass distribution (rel_m={rel_m:.2f})",
            ))

        joint = _find_child_joint(world, body.id)
        if body.regime == "articulated" or joint is not None:
            if joint is not None:
                rel_sf = float(joint.static_friction_belief.relative_uncertainty())
                rel_dp = float(joint.damping_belief.relative_uncertainty())
                if max(rel_sf, rel_dp) > uncertainty_thresh or joint.joint_type == "locked":
                    score = math.log1p(max(rel_sf, rel_dp, 0.35)) + 0.15
                    items.append(FrontierItem(
                        body.id, p.pid, "class_IV_kinematic", "joint_mode", score, f_limit,
                        f"articulated constraint uncertainty (type={joint.joint_type}, rel_sfric={rel_sf:.2f})",
                    ))
                if rel_sf > uncertainty_thresh:
                    items.append(FrontierItem(
                        body.id, p.pid, "class_IV_kinematic", "joint_friction", math.log1p(rel_sf), f_limit,
                        f"joint static friction uncertainty (rel_sfric={rel_sf:.2f})",
                    ))

    items.sort(key=lambda it: (-it.uncertainty_score, it.body_id, it.channel))
    return items


def _world_up_tilt_deg(R_cur: np.ndarray, R_init: np.ndarray) -> float:
    """Exact tilt angle (deg) of body's initially world-vertical (+Z) axis across ANY 3D pose (incl. 90-deg roll)."""
    dR = R_cur @ R_init.T
    return float(math.degrees(math.acos(float(np.clip(dR[2, 2], -1.0, 1.0)))))


def _scan_body_contacts(model, data, target_bids: set[int], gt_yield: float) -> tuple[float, bool, bool]:
    """Scan ALL active MuJoCo contacts touching any body in `target_bids` -> (peak_fn, crushed, in_contact)."""
    import mujoco

    peak_fn = 0.0
    crushed = False
    in_contact = False
    for ci in range(int(data.ncon)):
        con = data.contact[ci]
        b1 = int(model.geom_bodyid[con.geom1])
        b2 = int(model.geom_bodyid[con.geom2])
        if b1 in target_bids or b2 in target_bids:
            in_contact = True
            buf = np.zeros(6, dtype=float)
            mujoco.mj_contactForce(model, data, ci, buf)
            fn = abs(float(buf[0]))
            peak_fn = max(peak_fn, fn)
            if fn > gt_yield:
                crushed = True
    return peak_fn, crushed, in_contact


def _observable_body_pos(
    model,
    data,
    body_name: str,
    bid: int,
    observable_pid: str | None = None,
    geom_map: dict[tuple[str, str], list[str]] | None = None,
) -> np.ndarray:
    """Return strictly observable outer-shell geom center from MuJoCo `geom_xpos` (NEVER falls back to hidden CoM `data.xpos`!)."""
    import mujoco

    if observable_pid:
        # 0. Compiler-recorded authoritative geom identity map (eliminates ALL PID suffix collisions!)
        if geom_map is not None:
            names = geom_map.get((body_name, observable_pid))
            if not names:
                raise ValueError(
                    f"No compiler-registered observable outer-shell geom found for body={body_name!r}, pid={observable_pid!r}"
                )
            gids: list[int] = []
            for gn in names:
                gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, gn)
                if gid < 0 or int(model.geom_bodyid[gid]) != bid:
                    raise ValueError(
                        f"Compiler-registered geom {gn!r} missing or mismatched for body={body_name!r}, pid={observable_pid!r}"
                    )
                gids.append(gid)
            if len(gids) == 1:
                return data.geom_xpos[gids[0]].copy()
            return np.mean(np.stack([data.geom_xpos[g] for g in gids], axis=0), axis=0).astype(float)

        # 1. Direct external lookup without geom_map: reject ambiguous `__nuxel_hw` suffix coexistence explicitly!
        hw_prefix = f"{body_name}_{observable_pid}__nuxel_hw"
        hw_gids: list[int] = []
        for g in range(int(model.ngeom)):
            if int(model.geom_bodyid[g]) != bid:
                continue
            gn = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
            if gn.startswith(hw_prefix):
                hw_gids.append(g)
        g_exact = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{body_name}_{observable_pid}")
        has_exact = (g_exact >= 0 and int(model.geom_bodyid[g_exact]) == bid)
        if hw_gids:
            raise ValueError(
                f"Ambiguous observable geom lookup for body={body_name!r}, pid={observable_pid!r} without compiler geom_map; "
                "pass geom_map from compile_to_mujoco_xml(..., geom_map=geom_map)"
            )
        if has_exact:
            return data.geom_xpos[g_exact].copy()
        raise ValueError(f"No observable outer-shell geom found for body={body_name!r}, pid={observable_pid!r}")

    # Parent/auxiliary body lookup (no specific pid): pick largest-volume non-sensor geom attached to `bid`
    best_g = -1
    best_vol = -1.0
    for g in range(int(model.ngeom)):
        if int(model.geom_bodyid[g]) != bid:
            continue
        gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if gname.startswith("__nuxel_pinch_"):
            continue
        sz = model.geom_size[g]
        vol = float(max(sz[0], 1e-4) * max(sz[1], 1e-4) * max(sz[2], 1e-4))
        if vol > best_vol:
            best_vol = vol
            best_g = g
    if best_g >= 0:
        return data.geom_xpos[best_g].copy()
    raise ValueError(f"No observable geom found for body={body_name!r} (bid={bid})")


def plan_safe_probe(
    world: NuxelWorld,
    body_id: str | None = None,
    channel: str | None = None,
    k_safe: float = 2.0,
    timestep: float = 0.002,
) -> SafeProbePlan:
    """Analytically synthesize a strictly chance-constrained safe probe (abstains whenever safety margins cannot be met)."""
    t0 = time.perf_counter()
    if body_id is None or channel is None:
        frontier = epistemic_frontier(world, k_safe=k_safe)
        if body_id is not None:
            frontier = [it for it in frontier if it.body_id == body_id]
        if channel is not None:
            frontier = [it for it in frontier if it.channel == channel]
        if not frontier:
            dyn = next((b for b in world.bodies if b.regime != "fixed" and b.nuxels), None)
            if dyn is None:
                return SafeProbePlan(
                    abstained=True, reason="no_dynamic_body", body_id="", pid="",
                    prop_class="class_II_contact", channel="friction", probe_kind="abstain",
                    contact_point_xyz=np.zeros(3), approach_normal=np.array([0.0, 0.0, 1.0]),
                    force_vector_n=np.zeros(3), force_magnitude_n=0.0, max_safe_force_n=0.0,
                    planning_time_ms=(time.perf_counter() - t0) * 1e3,
                )
            body_id = body_id or dyn.id
            channel = channel or "friction"
        else:
            top = frontier[0]
            body_id = body_id or top.body_id
            channel = channel or top.channel

    if channel not in VALID_PROBE_CHANNELS:
        raise ValueError(f"unknown probe channel {channel!r}; expected one of {sorted(VALID_PROBE_CHANNELS)}")

    body = world.get_body(body_id)
    p = _body_primary_solid(body)
    b = p.belief
    prop_class = CHANNEL_TO_CLASS.get(channel, "class_II_contact")
    g = max(float(np.linalg.norm(world.field.gravity_mps2)), 1e-6)
    f_limit = float(b.yield_force_n.lower_bound(k_safe))
    if f_limit <= 0.15:
        return SafeProbePlan(
            abstained=True, reason="zero_safe_yield_margin", body_id=body.id, pid=p.pid,
            prop_class=prop_class, channel=channel, probe_kind="abstain",
            contact_point_xyz=p.pos.copy(), approach_normal=np.array([1.0, 0.0, 0.0]),
            force_vector_n=np.zeros(3), force_magnitude_n=0.0, max_safe_force_n=max(0.0, f_limit),
            planning_time_ms=(time.perf_counter() - t0) * 1e3,
        )

    R = quat_to_rotmat(p.quat)
    ax, ay, az = [float(v) for v in p.size]
    z_lo, z_hi = _body_aabb_z(body)
    height = max(z_hi - z_lo, 0.01)
    m_mean = max(float(body.total_mass_belief().mean), 0.02)
    m_lo = max(0.015, float(body.total_mass_belief().lower_bound(1.5)))
    m_hi = max(m_mean, float(body.total_mass_belief().upper_bound(2.0)))
    mu_mean = max(float(b.friction.mean), 0.0)
    mu_lo_phys = max(0.0, float(b.friction.lower_bound(1.5)))
    for _edge in world.interactions:
        if isinstance(_edge, SurfacePatchEdge):
            mu_lo_phys = min(mu_lo_phys, max(0.0, float(_edge.friction_belief.lower_bound(1.5))))

    def _project_surface(query_world: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        d, nrm = p.euclidean_sdf_and_normal(query_world)
        pt = np.asarray(query_world, dtype=float) - float(d) * np.asarray(nrm, dtype=float)
        return pt, np.asarray(nrm, dtype=float)

    def _abstain(reason: str, cap: float = 0.0) -> SafeProbePlan:
        return SafeProbePlan(
            abstained=True, reason=reason, body_id=body.id, pid=p.pid,
            prop_class=prop_class, channel=channel, probe_kind="abstain",
            contact_point_xyz=p.pos.copy(), approach_normal=np.array([1.0, 0.0, 0.0]),
            force_vector_n=np.zeros(3), force_magnitude_n=0.0, max_safe_force_n=max(0.0, cap),
            planning_time_ms=(time.perf_counter() - t0) * 1e3,
        )

    fixed_bodies = [tb for tb in world.bodies if tb.regime == "fixed" and tb.nuxels]

    def _supported_bottom_pts(shift_xy: np.ndarray | None = None) -> np.ndarray:
        """Extract ACTUAL supported ground-contact 2D footprint points by intersecting OBB bottom face with fixed CSG bodies!"""
        signs = np.array(
            [[sx, sy, sz] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)],
            dtype=float,
        )
        corners_w = p.pos[None, :] + (signs * np.array([ax, ay, az])[None, :]) @ R.T
        z_c_min = float(np.min(corners_w[:, 2]))
        raw_pts = corners_w[corners_w[:, 2] <= z_c_min + 0.002][:, :2]
        if shift_xy is not None:
            raw_pts = raw_pts + np.asarray(shift_xy, dtype=float)[None, :2]
        if len(raw_pts) < 3:
            return raw_pts
        if not fixed_bodies:
            # Executor runs with include_floor=False: never assume an implicit floor when no fixed support exists!
            return np.empty((0, 2), dtype=float)
        # Order bottom polygon corners counter-clockwise around their centroid and sample 5x5 grid inside polygon
        ctr = np.mean(raw_pts, axis=0)
        angs = np.arctan2(raw_pts[:, 1] - ctr[1], raw_pts[:, 0] - ctr[0])
        poly = raw_pts[np.argsort(angs)]
        samples = [pt for pt in poly]
        if len(poly) == 4:
            for u in np.linspace(0.0, 1.0, 5):
                for v in np.linspace(0.0, 1.0, 5):
                    pt = (1 - u) * (1 - v) * poly[0] + u * (1 - v) * poly[1] + u * v * poly[2] + (1 - u) * v * poly[3]
                    samples.append(pt)
        else:
            for i_p in range(len(poly)):
                p1, p2 = poly[i_p], poly[(i_p + 1) % len(poly)]
                for t_p in (0.25, 0.5, 0.75):
                    samples.append((1.0 - t_p) * p1 + t_p * p2)
            samples.append(ctr)
        pts_2d = np.asarray(samples, dtype=float)
        supported = np.zeros(len(pts_2d), dtype=bool)
        # Vertical downward contact probe (1-10 mm below OBB bottom) with tight 1 mm SDF tolerance preserves exact XY table edges!
        for z_off in (0.001, 0.005, 0.010):
            q_3d = np.column_stack((pts_2d, np.full(len(pts_2d), z_c_min - z_off, dtype=float)))
            for tb in fixed_bodies:
                supported |= (tb.sdf(q_3d) <= 0.001)
        return pts_2d[supported]

    def _support_polygon_xy(shift_xy: np.ndarray | None = None) -> tuple[np.ndarray, bool]:
        """Extract ACTUAL fixed-surface-supported 2D contact vertices & verify 2D static stability around CoM."""
        com_w = np.asarray(body.com_world(), dtype=float)
        com_2d = com_w[:2] + (np.asarray(shift_xy, dtype=float)[:2] if shift_xy is not None else 0.0)
        sup_pts = _supported_bottom_pts(shift_xy=shift_xy)
        if len(sup_pts) < 3:
            return sup_pts, False
        rel_sup = sup_pts - com_2d[None, :]
        # Check CoM lies strictly inside supported convex hull along principal & boundary normals
        check_dirs = [np.array([1.0, 0.0]), np.array([0.0, 1.0])]
        for col in (R[:, 0], R[:, 1], R[:, 2]):
            ex = np.array([col[0], col[1]], dtype=float)
            en = float(np.linalg.norm(ex))
            if en >= 1e-4:
                check_dirs.append(ex / en)
        hull_cand = []
        for ang in np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False):
            d_v = np.array([math.cos(ang), math.sin(ang)], dtype=float)
            check_dirs.append(d_v)
            hull_cand.append(int(np.argmax(sup_pts @ d_v)))
        uniq_idx = sorted(set(hull_cand))
        if len(uniq_idx) < 3:
            return sup_pts, False
        for u in check_dirs:
            proj = rel_sup @ u
            if float(np.max(proj)) <= 0.0015 or float(np.max(-proj)) <= 0.0015:
                return sup_pts, False
        return sup_pts, True

    def _slide_path_supported(
        p_dir: np.ndarray,
        f_mag_cand: float,
        dur_s: float,
        mu_lo_v: float,
        v_cap_mps: float | None = None,
    ) -> bool:
        """Verify body stays statically supported throughout worst-case push + exact physical braking [0, d_push + d_brake]!"""
        if not fixed_bodies:
            return False
        m_eff_min = max(m_lo, 0.015)
        mu_eff_lo = max(0.0, float(mu_lo_v))
        a_max = max(0.0, (f_mag_cand - mu_eff_lo * m_eff_min * g) / m_eff_min)
        if v_cap_mps is not None and a_max > 1e-9:
            # Conservative bound covering discrete feedback delay & contact micro-chatter overshoot
            v_peak = min(a_max * dur_s, 1.08 * float(v_cap_mps) + 2.5 * a_max * float(timestep))
            t_acc = min(dur_s, v_peak / a_max)
            d_push = 0.5 * a_max * t_acc * t_acc + v_peak * max(0.0, dur_s - t_acc)
        else:
            v_peak = a_max * dur_s
            d_push = 0.5 * a_max * dur_s * dur_s
        if v_peak > 1e-6 and mu_eff_lo <= 1e-6:
            return False  # Zero friction lower bound -> cannot prove finite braking distance!
        d_brake = (v_peak * v_peak) / (2.0 * mu_eff_lo * g) if v_peak > 1e-6 else 0.0
        d_max = max(0.06, d_push + d_brake + 0.03)
        if d_max > 10.0:
            return False
        n_chk = max(4, int(math.ceil(d_max / 0.05)))
        for idx_c in range(1, n_chk + 1):
            frac = idx_c / float(n_chk)
            _, ok_s = _support_polygon_xy(shift_xy=(frac * d_max) * p_dir[:2])
            if not ok_s:
                return False
        return True

    if channel in ("stiffness", "yield_force", "hidden_cavity"):
        _, stable_sup = _support_polygon_xy()
        if not stable_sup:
            return _abstain("unstable_support_footprint", f_limit)
        k_ax = min((0, 1, 2), key=lambda idx: (round(abs(float(R[2, idx])), 6), idx))
        a_pinch = float(p.size[k_ax])
        ax_vec = np.zeros(3, dtype=float)
        ax_vec[k_ax] = a_pinch + 0.01
        query = p.pos + R @ ax_vec
        c_pt, nrm = _project_surface(query)
        # Synchronize planner force cap with BOTH yield margin AND executor's exact physical wall travel (<=20mm & <=45% a_pinch)!
        max_wall_travel = min(0.02, max(0.001, 0.45 * a_pinch))
        k_lo = max(1.0, float(b.stiffness_npm.lower_bound(1.5)))
        f_stroke_cap = k_lo * (0.78 * max_wall_travel)
        f_mag = float(min(0.45 * f_limit, 3.5, f_stroke_cap))
        if f_mag < 0.25:
            return _abstain("yield_or_stroke_margin_below_min_pinch", f_limit)
        f_vec = -f_mag * nrm
        return SafeProbePlan(
            abstained=False, reason="normal_micro_squeeze", body_id=body.id, pid=p.pid,
            prop_class=prop_class, channel=channel, probe_kind="micro_squeeze",
            contact_point_xyz=c_pt, approach_normal=nrm, force_vector_n=f_vec,
            force_magnitude_n=f_mag, max_safe_force_n=f_limit,
            torque_arm_xyz=c_pt - body.geom_center_world(), duration_s=0.14,
            planning_time_ms=(time.perf_counter() - t0) * 1e3,
            planned_timestep=float(timestep),
        )

    if channel == "mass":
        query = p.pos + R @ np.array([0.0, 0.0, az + 0.01])
        c_pt, nrm = _project_surface(query)
        # Strict yield safety cap; lift above conservative upper weight bound when safe
        f_target = float(min(0.80 * f_limit, max(1.25 * m_hi * g, 1.5)))
        if f_target < 0.25:
            return _abstain("yield_margin_below_min_lift", f_limit)
        f_vec = np.array([0.0, 0.0, f_target], dtype=float)
        return SafeProbePlan(
            abstained=False, reason="safe_vertical_micro_lift", body_id=body.id, pid=p.pid,
            prop_class=prop_class, channel=channel, probe_kind="micro_lift",
            contact_point_xyz=c_pt, approach_normal=nrm, force_vector_n=f_vec,
            force_magnitude_n=f_target, max_safe_force_n=f_limit,
            torque_arm_xyz=np.zeros(3), duration_s=0.18,
            planning_time_ms=(time.perf_counter() - t0) * 1e3,
        )

    def _principal_tip_caps(p_dir: np.ndarray, h_p: float, mu_lo_v: float) -> tuple[float, float, float]:
        """Exact 3D contact-footprint & CoM-aware static + dynamic overturning force caps across ANY SO(3) pose!"""
        com_w = np.asarray(body.com_world(), dtype=float)
        h_com = max(float(com_w[2]) - z_lo, 0.005)
        axes_ext = ((R[:, 0], ax), (R[:, 1], ay), (R[:, 2], az))
        r_span = sum(abs(float(np.dot(col[:2], p_dir[:2]))) * ext for col, ext in axes_ext)
        # Extract ACTUAL fixed-surface-supported 2D ground-contact footprint!
        sup_pts = _supported_bottom_pts()
        # A body tilted onto a 1D edge, 0D corner, or overhanging off a table (<3 supported vertices) -> abstain!
        if len(sup_pts) < 3:
            return 0.0, 0.0, r_span
        rel_sup = sup_pts - com_w[None, :2]
        # Candidate horizontal tipping directions: push_dir + principal XY projections + 16 radial hull directions
        cand_dirs = [np.array([p_dir[0], p_dir[1]], dtype=float)]
        for col, _ in axes_ext:
            ex = np.array([col[0], col[1]], dtype=float)
            en = float(np.linalg.norm(ex))
            if en >= 1e-4:
                cand_dirs.append(ex / en)
        for ang in np.linspace(0.0, math.pi, 16, endpoint=False):
            cand_dirs.append(np.array([math.cos(ang), math.sin(ang)], dtype=float))
        # First verify the CoM sits strictly inside a non-degenerate 2D contact footprint in ALL directions!
        for ex in cand_dirs:
            en = float(np.linalg.norm(ex))
            if en < 1e-6:
                continue
            u = ex / en
            proj = rel_sup @ u
            if float(np.max(proj)) <= 0.0015 or float(np.max(-proj)) <= 0.0015:
                return 0.0, 0.0, r_span
        f_front_min = 1e9
        f_rear_min = 1e9
        for ex in cand_dirs:
            en = float(np.linalg.norm(ex))
            if en < 1e-6:
                continue
            u = ex / en
            c_proj = float(np.dot(p_dir[:2], u))
            if abs(c_proj) < 1e-4:
                continue
            sgn_a = 1.0 if c_proj > 0.0 else -1.0
            u_fwd = sgn_a * u
            r_edge_front = float(np.max(rel_sup @ u_fwd))
            r_edge_rear = float(np.max(rel_sup @ (-u_fwd)))
            if r_edge_front <= 0.001:
                return 0.0, 0.0, r_span
            f_front_min = min(f_front_min, 0.60 * m_lo * g * r_edge_front / (abs(c_proj) * h_p))
            if h_com > h_p + 1e-4:
                f_rear_min = min(
                    f_rear_min,
                    mu_lo_v * m_lo * g + 0.60 * m_lo * g * r_edge_rear / (abs(c_proj) * max(h_com - h_p, 1e-4)),
                )
        return f_front_min, min(f_front_min, f_rear_min), r_span

    if channel == "com_offset":
        push_local = np.array([1.0, 0.0, 0.0]) if ay >= ax else np.array([0.0, 1.0, 0.0])
        base_push = R @ push_local
        base_push[2] = 0.0
        base_push /= max(float(np.linalg.norm(base_push)), 1e-9)
        z_push = z_lo + 0.28 * height
        h_push = max(z_push - z_lo, 0.005)
        mu_lo = mu_lo_phys
        mu_hi = max(mu_mean, float(b.friction.upper_bound(1.5)))
        chosen_com = None
        for v_cap_cand in (None, 0.55, 0.40):
            for dur_cand in (0.18, 0.14):
                for p_cand in (base_push, -base_push):
                    f_tf, f_ts, r_sp = _principal_tip_caps(p_cand, h_push, mu_lo)
                    f_sc = min(0.75 * f_limit, f_ts)
                    f_sl = max(1.30 * mu_mean * m_mean * g, 1.5)
                    if f_sc < 0.35 or f_tf < 1.05 * mu_hi * m_lo * g or f_ts < 0.85 * mu_mean * m_lo * g:
                        continue
                    fm = float(min(f_sc, f_sl))
                    if _slide_path_supported(p_cand, fm, dur_cand, mu_lo, v_cap_mps=v_cap_cand):
                        chosen_com = (p_cand, r_sp, f_sc, fm, dur_cand, v_cap_cand)
                        break
                if chosen_com is not None:
                    break
            if chosen_com is not None:
                break
        if chosen_com is None:
            return _abstain("tipping_or_edge_margin_exceeded", f_limit)
        push_dir, r_span, f_safe_cap, f_mag, dur_com, v_cap_com = chosen_com
        lat_dir = np.array([-push_dir[1], push_dir[0], 0.0], dtype=float)
        half_span = ay if abs(float(np.dot(R[:, 1], lat_dir))) >= abs(float(np.dot(R[:, 0], lat_dir))) else ax
        s_com = float(np.dot(body.com_world() - p.pos, lat_dir))
        s_push = float(np.clip(s_com, -0.72 * half_span, 0.72 * half_span)) if abs(s_com) >= 0.005 else 0.0
        c_pt = np.array([
            p.pos[0] - r_span * push_dir[0] + s_push * lat_dir[0],
            p.pos[1] - r_span * push_dir[1] + s_push * lat_dir[1],
            z_push,
        ], dtype=float)
        nrm = -push_dir
        reason_com = "active_null_torque_com_verify" if abs(s_push) >= 0.005 else "geometric_center_yaw_probe"
        return SafeProbePlan(
            abstained=False, reason=reason_com, body_id=body.id, pid=p.pid,
            prop_class=prop_class, channel=channel, probe_kind="eccentric_push",
            contact_point_xyz=c_pt, approach_normal=nrm, force_vector_n=f_mag * push_dir,
            force_magnitude_n=f_mag, max_safe_force_n=f_safe_cap,
            torque_arm_xyz=c_pt - body.geom_center_world(), duration_s=dur_com,
            planning_time_ms=(time.perf_counter() - t0) * 1e3,
            planned_timestep=float(timestep),
            max_probe_speed_mps=v_cap_com,
        )

    if channel in ("friction", "surface_patch"):
        z_push = z_lo + 0.20 * height
        h_push = max(z_push - z_lo, 0.004)
        mu_lo = mu_lo_phys
        mu_hi = max(mu_mean, float(b.friction.upper_bound(1.5)))
        chosen_fric = None
        for v_cap_cand in (None, 0.55, 0.40):
            for dur_cand in (0.25, 0.18, 0.12):
                for p_cand in (
                    np.array([1.0, 0.0, 0.0], dtype=float),
                    np.array([-1.0, 0.0, 0.0], dtype=float),
                    np.array([0.0, 1.0, 0.0], dtype=float),
                    np.array([0.0, -1.0, 0.0], dtype=float),
                ):
                    f_tf, f_ts, r_sp = _principal_tip_caps(p_cand, h_push, mu_lo)
                    f_sc = min(0.75 * f_limit, f_ts)
                    f_sl = max(1.45 * mu_mean * m_mean * g, 1.2)
                    if f_sc < 0.30 or f_tf < 1.05 * mu_hi * m_lo * g or f_ts < 0.85 * mu_mean * m_lo * g:
                        continue
                    fm = float(min(f_sc, f_sl))
                    if _slide_path_supported(p_cand, fm, dur_cand, mu_lo, v_cap_mps=v_cap_cand):
                        chosen_fric = (p_cand, r_sp, f_sc, fm, dur_cand, v_cap_cand)
                        break
                if chosen_fric is not None:
                    break
            if chosen_fric is not None:
                break
        if chosen_fric is None:
            return _abstain("tipping_or_edge_margin_exceeded", f_limit)
        push_dir, r_span, f_safe_cap, f_mag, dur_fric, v_cap_fric = chosen_fric
        c_pt = np.array([p.pos[0] - r_span * push_dir[0], p.pos[1] - r_span * push_dir[1], z_push], dtype=float)
        return SafeProbePlan(
            abstained=False, reason="tip_safe_horizontal_push", body_id=body.id, pid=p.pid,
            prop_class=prop_class, channel=channel, probe_kind="micro_push",
            contact_point_xyz=c_pt, approach_normal=-push_dir, force_vector_n=f_mag * push_dir,
            force_magnitude_n=f_mag, max_safe_force_n=f_safe_cap,
            torque_arm_xyz=c_pt - body.geom_center_world(), duration_s=dur_fric,
            planning_time_ms=(time.perf_counter() - t0) * 1e3,
            planned_timestep=float(timestep),
            max_probe_speed_mps=v_cap_fric,
        )

    if channel == "restitution":
        # Worst-case Kelvin-Voigt impact peak bound via EXACT vertical analytical-SDF raycast under target footprint!
        # Samples 5 rays (center + 4 cardinal offsets at 0.5*r_min) and takes the MINIMUM support height across all 5 rays
        # so corner-AABB overlaps (or partial cliff overhangs) NEVER underestimate the true fall height!
        r_min_xy = 0.5 * min(
            sum(abs(float(R[0, k])) * float(p.size[k]) for k in range(3)),
            sum(abs(float(R[1, k])) * float(p.size[k]) for k in range(3)),
        )
        cx_b, cy_b = float(p.pos[0]), float(p.pos[1])
        ray_xys = [
            (cx_b, cy_b),
            (cx_b + r_min_xy, cy_b),
            (cx_b - r_min_xy, cy_b),
            (cx_b, cy_b + r_min_xy),
            (cx_b, cy_b - r_min_xy),
        ]
        # Evaluate FULL CSG body SDF (`tb.sdf`) over every fixed body so negative CSG cavities (e.g. hollow cups)
        # are properly subtracted and NEVER mistaken for solid top support surfaces!
        fixed_info = []
        for tb in fixed_bodies:
            solids_t = [tn for tn in tb.nuxels if tn.sign >= 0]
            if not solids_t:
                continue
            bx_lo, bx_hi = 1e9, -1e9
            by_lo, by_hi = 1e9, -1e9
            bz_lo, bz_hi = 1e9, -1e9
            top_zs: list[float] = []
            for tn in solids_t:
                Rt = quat_to_rotmat(tn.quat)
                hx_t = sum(abs(float(Rt[0, k])) * float(tn.size[k]) for k in range(3))
                hy_t = sum(abs(float(Rt[1, k])) * float(tn.size[k]) for k in range(3))
                hz_t = sum(abs(float(Rt[2, k])) * float(tn.size[k]) for k in range(3))
                bx_lo = min(bx_lo, float(tn.pos[0]) - hx_t)
                bx_hi = max(bx_hi, float(tn.pos[0]) + hx_t)
                by_lo = min(by_lo, float(tn.pos[1]) - hy_t)
                by_hi = max(by_hi, float(tn.pos[1]) + hy_t)
                bz_lo = min(bz_lo, float(tn.pos[2]) - hz_t)
                bz_hi = max(bz_hi, float(tn.pos[2]) + hz_t)
                top_zs.append(float(tn.pos[2]) + hz_t)
            fixed_info.append((tb, bx_lo, bx_hi, by_lo, by_hi, bz_lo, bz_hi, top_zs))
        ray_tops: list[float] = []
        for rx, ry in ray_xys:
            best_z: float | None = None
            for tb, tx_lo, tx_hi, ty_lo, ty_hi, tz_lo, tz_hi, top_zs in fixed_info:
                if not (tx_lo <= rx <= tx_hi and ty_lo <= ry <= ty_hi):
                    continue
                z_cap = min(tz_hi, z_lo + 0.005)
                if z_cap < tz_lo - 1e-6:
                    continue
                z_grid = list(np.linspace(z_cap, tz_lo, 64))
                for zt in top_zs:
                    if tz_lo <= zt <= z_cap:
                        z_grid.append(zt)
                        z_grid.append(max(tz_lo, zt - 2e-4))
                zs = np.unique(np.asarray(z_grid, dtype=float))[::-1]
                q_pts = np.column_stack((np.full(len(zs), rx), np.full(len(zs), ry), zs))
                d_vals = tb.sdf(q_pts)
                hits = np.where(d_vals <= 1e-4)[0]
                if len(hits) > 0:
                    z_hit = float(zs[int(hits[0])])
                    if best_z is None or z_hit > best_z:
                        best_z = z_hit
            if best_z is None:
                return _abstain("no_solid_support_below_footprint", f_limit)
            ray_tops.append(best_z)
        z_support = min(ray_tops)
        h_existing = max(0.0, z_lo - z_support)
        k_hi = max(float(b.stiffness_npm.upper_bound(2.0)), 1000.0)
        e_mean_b = float(b.restitution.mean)
        dr_lo_b = max(0.2, float(b.damping_ratio.lower_bound(1.5)))
        # Share exact bridge contact timeconst & peak-force factor across BOTH legacy (e==0.10) and restitution branches!
        tau_min, c_kv = contact_drop_effective_params(m_lo, k_hi, e_mean_b, dr_lo_b, float(timestep))
        f_dyn_budget = 0.72 * f_limit - m_hi * g
        if f_dyn_budget <= 0.5:
            return _abstain("impact_yield_margin_exceeded", f_limit)
        v_safe = f_dyn_budget * tau_min / (c_kv * max(m_hi, 0.05))
        h_total_safe = float(min(0.085, (v_safe * v_safe) / (2.0 * g)))
        if h_total_safe < 0.012 or h_existing > h_total_safe:
            return _abstain("impact_yield_margin_exceeded", f_limit)
        h_extra = max(0.0, h_total_safe - h_existing)
        return SafeProbePlan(
            abstained=False, reason="gentle_rebound_drop", body_id=body.id, pid=p.pid,
            prop_class=prop_class, channel=channel, probe_kind="gentle_drop",
            contact_point_xyz=p.pos.copy(), approach_normal=np.array([0.0, 0.0, 1.0]),
            force_vector_n=np.zeros(3), force_magnitude_n=0.0, max_safe_force_n=f_limit,
            drop_height_m=h_extra, duration_s=0.55,
            planning_time_ms=(time.perf_counter() - t0) * 1e3,
            planned_timestep=float(timestep),
            drop_safety_meta=(float(f_dyn_budget), float(m_hi), float(m_lo), float(k_hi), float(h_existing), e_mean_b, dr_lo_b),
        )

    # Class IV: joint_mode / joint_friction probe (3D diagonal pull+lift exciting slide & hinge on any side!)
    joint = _find_child_joint(world, body.id)
    if joint is not None and joint.joint_type == "revolute":
        anchor = np.asarray(joint.anchor, dtype=float)
        arm = p.pos - anchor if float(np.linalg.norm(anchor)) > 1e-4 else np.array([ax, 0.0, 0.0])
        free_edge = p.pos + 0.8 * arm / max(float(np.linalg.norm(arm)), 1e-6) * max(ax, ay)
        j_ax = np.asarray(joint.axis, dtype=float)
        j_ax /= max(float(np.linalg.norm(j_ax)), 1e-9)
        tug_dir = np.cross(j_ax, arm)
        if float(np.linalg.norm(tug_dir)) < 1e-6:
            tug_dir = np.array([0.6, 0.0, 0.8])
        tug_dir /= max(float(np.linalg.norm(tug_dir)), 1e-9)
        if tug_dir[2] < 0.0:
            tug_dir = -tug_dir
        c_pt = free_edge
    else:
        # 3D diagonal corner tug (+X, +Y, +Z) excites sliding along X/Y AND hinges on -X, +X, -Y, or +Y edges!
        c_pt = p.pos + R @ np.array([0.80 * ax, 0.65 * ay, 0.5 * az])
        tug_dir = np.array([0.62, 0.35, 0.70], dtype=float)
        tug_dir /= float(np.linalg.norm(tug_dir))

    f_mag = float(min(0.65 * f_limit, 8.5))
    if f_mag < 0.5:
        return _abstain("yield_margin_below_min_tug", f_limit)
    return SafeProbePlan(
        abstained=False, reason="kinematic_constraint_tug", body_id=body.id, pid=p.pid,
        prop_class="class_IV_kinematic", channel=channel, probe_kind="joint_tug",
        contact_point_xyz=c_pt, approach_normal=-tug_dir, force_vector_n=f_mag * tug_dir,
        force_magnitude_n=f_mag, max_safe_force_n=f_limit,
        torque_arm_xyz=c_pt - body.geom_center_world(), duration_s=0.30,
        planning_time_ms=(time.perf_counter() - t0) * 1e3,
    )


def _execute_real_mujoco_pinch(
    sim_world: NuxelWorld,
    probe: SafeProbePlan,
    gt_yield: float,
    rng: np.random.Generator,
    sensor_noise_scale: float,
    hollow_collision: str,
) -> InteractionObservation:
    """REAL MuJoCo 4.1.0 force-ramped opposing 2-finger tactile pinch on compliant wall springs.

    NO GT stiffness is ever read by the sensor! Instead, the compiled physics scene gives the target's
    opposing radial wall elements their real MuJoCo spring-damper compliance (`stiffness=k`), two real
    sliding tactile fingers ramp contact force `0 -> F` smoothly, and the sensor reads ONLY real MuJoCo
    finger joint travel (`indentation_m`) and real `mj_contactForce` (`peak_contact_force_n`).
    """
    import mujoco

    dt = 0.0005
    gt_body = sim_world.get_body(probe.body_id)
    gt_solid = _body_primary_solid(gt_body)
    k_wall_phys = max(float(gt_solid.belief.stiffness_npm.mean), 1.0)
    ax = float(gt_solid.size[0])
    cx, cy, cz = [float(v) for v in gt_solid.pos]

    geom_map: dict[tuple[str, str], list[str]] = {}
    xml = compile_to_mujoco_xml(
        sim_world, timestep=dt, include_floor=False, hollow_collision=hollow_collision, geom_map=geom_map,
    )
    root = ET.fromstring(xml)
    opt_el = root.find("option")
    if opt_el is not None:
        opt_el.set("integrator", "implicitfast")
    wb = root.find("worldbody")
    body_el = None
    for b_el in root.iter("body"):
        if b_el.get("name") == probe.body_id:
            body_el = b_el
            break
    if body_el is None:
        raise KeyError(f"Body {probe.body_id!r} not found in MuJoCo XML")

    # Attach two opposing compliant radial tactile wall facets to the body with real physical MuJoCo spring stiffness=k!
    # Frictionless normal contact (condim=1) + overdamped positive solref (0.001, 2.0) + solimp (0.995, 0.998) +
    # implicitfast eliminates contact-break chatter (<0.4% force overshoot, <1% error at 10-12k N/m, <7% at 90k N/m
    # across arbitrary 0/45/90-deg 3D rotations!).
    r_pad = 0.004
    m_pad = 0.030
    c_wall = 2.0 * 1.2 * math.sqrt(k_wall_phys * m_pad)
    b_origin = np.array([float(v) for v in body_el.get("pos", "0 0 0").split()], dtype=float)
    b_quat_str = body_el.get("quat")
    b_quat = np.array([float(v) for v in b_quat_str.split()], dtype=float) if b_quat_str else np.array([1.0, 0.0, 0.0, 0.0])
    R_b = quat_to_rotmat(b_quat)
    p_solid_w = np.array([cx, cy, cz], dtype=float)
    p_solid_loc = R_b.T @ (p_solid_w - b_origin)
    R_s = quat_to_rotmat(gt_solid.quat)
    # Pick the MOST HORIZONTAL principal axis of R_s so 90-deg pitch/roll bodies are NEVER pinched vertically into the table!
    k_ax = min((0, 1, 2), key=lambda idx: (round(abs(float(R_s[2, idx])), 6), idx))
    a_pinch = float(gt_solid.size[k_ax])
    pinch_axis_w = R_s[:, k_ax].copy()
    pinch_axis_w /= max(float(np.linalg.norm(pinch_axis_w)), 1e-12)
    pinch_axis_loc = R_b.T @ pinch_axis_w
    pinch_axis_loc /= max(float(np.linalg.norm(pinch_axis_loc)), 1e-12)
    # Build orthonormal pad frame whose local X-axis is pinch_axis_w (thin 2 mm normal aligns with pinch!)
    up_ref = np.array([0.0, 0.0, 1.0], dtype=float)
    if abs(float(np.dot(pinch_axis_w, up_ref))) > 0.95:
        up_ref = np.array([0.0, 1.0, 0.0], dtype=float)
    pad_y_w = np.cross(up_ref, pinch_axis_w)
    pad_y_w /= max(float(np.linalg.norm(pad_y_w)), 1e-12)
    pad_z_w = np.cross(pinch_axis_w, pad_y_w)
    R_pad_w = np.column_stack((pinch_axis_w, pad_y_w, pad_z_w))
    R_pad_loc = R_b.T @ R_pad_w
    from .primitives import rotmat_to_quat as _rm2q
    q_pad = _rm2q(R_pad_loc)
    max_wall_travel = min(0.02, max(0.001, 0.45 * a_pinch))
    for side_name, sgn, c_mask in (("__nuxel_pinch_wall_pos", 1.0, "2"), ("__nuxel_pinch_wall_neg", -1.0, "4")):
        pad_loc = p_solid_loc + sgn * a_pinch * pinch_axis_loc
        pad_ax = -sgn * pinch_axis_loc
        wb_pad = ET.SubElement(
            body_el, "body", name=side_name,
            pos=f"{pad_loc[0]:.6f} {pad_loc[1]:.6f} {pad_loc[2]:.6f}",
        )
        ET.SubElement(wb_pad, "inertial", pos="0 0 0", mass=f"{m_pad:.6g}", diaginertia="1e-6 1e-6 1e-6")
        ET.SubElement(
            wb_pad, "joint", name=f"j_{side_name}", type="slide",
            axis=f"{pad_ax[0]:.6f} {pad_ax[1]:.6f} {pad_ax[2]:.6f}",
            stiffness=f"{k_wall_phys:.6g}", damping=f"{c_wall:.6g}", limited="true",
            range=f"-0.002 {max_wall_travel:.6f}",
        )
        ET.SubElement(
            wb_pad, "geom", name=f"g_{side_name}", type="box", size="0.002 0.012 0.012",
            quat=f"{q_pad[0]:.6f} {q_pad[1]:.6f} {q_pad[2]:.6f} {q_pad[3]:.6f}",
            condim="1", contype=c_mask, conaffinity=c_mask,
            solref="0.001 2.0", solimp="0.995 0.998 0.0002 0.5 2",
        )

    # Spawn two opposing sliding robotic tactile fingers with isolated collision masks (2 vs 4 -> zero pad self-collision!)
    finger_origins: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for f_name, sgn, c_mask in (("__nuxel_pinch_finger_pos", 1.0, "2"), ("__nuxel_pinch_finger_neg", -1.0, "4")):
        f_pos_w = p_solid_w + sgn * (a_pinch + 0.002 + r_pad) * pinch_axis_w
        f_ax_w = -sgn * pinch_axis_w
        finger_origins[f_name] = (f_pos_w.copy(), f_ax_w.copy())
        fb = ET.SubElement(
            wb, "body", name=f_name,
            pos=f"{f_pos_w[0]:.6f} {f_pos_w[1]:.6f} {f_pos_w[2]:.6f}",
        )
        ET.SubElement(fb, "inertial", pos="0 0 0", mass="0.04", diaginertia="1e-5 1e-5 1e-5")
        ET.SubElement(
            fb, "joint", name=f"j_{f_name}", type="slide",
            axis=f"{f_ax_w[0]:.6f} {f_ax_w[1]:.6f} {f_ax_w[2]:.6f}", damping="4.0",
        )
        ET.SubElement(
            fb, "geom", name=f"g_{f_name}", type="sphere", size=f"{r_pad:.6g}",
            condim="1", contype=c_mask, conaffinity=c_mask,
            solref="0.001 2.0", solimp="0.995 0.998 0.0002 0.5 2",
        )

    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, probe.body_id)
    fp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "__nuxel_pinch_finger_pos")
    fn_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "__nuxel_pinch_finger_neg")
    wp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "__nuxel_pinch_wall_pos")
    wn_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "__nuxel_pinch_wall_neg")
    jp_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "j___nuxel_pinch_finger_pos")
    jn_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "j___nuxel_pinch_finger_neg")
    wp_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "j___nuxel_pinch_wall_pos")
    wn_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "j___nuxel_pinch_wall_neg")
    jp_dof = int(model.jnt_dofadr[jp_jnt])
    jn_dof = int(model.jnt_dofadr[jn_jnt])
    jp_q = int(model.jnt_qposadr[jp_jnt])
    jn_q = int(model.jnt_qposadr[jn_jnt])
    wp_q = int(model.jnt_qposadr[wp_jnt])
    wn_q = int(model.jnt_qposadr[wn_jnt])
    wp_dof = int(model.jnt_dofadr[wp_jnt])
    wn_dof = int(model.jnt_dofadr[wn_jnt])

    # Dynamic settle-until-rest with fingers parked far away (-5 cm) AND unified step-0 ALL-contact safety monitoring!
    pinch_target_bids = {bid, wp_id, wn_id, fp_id, fn_id}
    data.qpos[jp_q] = -0.05
    data.qpos[jn_q] = -0.05
    mujoco.mj_forward(model, data)
    R_init_s = data.xmat[bid].reshape(3, 3).copy()
    quiet_streak = 0
    settled_ok = False
    max_settle_tilt = 0.0
    peak_settle_fn, settle_crushed, _ = _scan_body_contacts(model, data, pinch_target_bids, gt_yield)
    if not settle_crushed:
        for s_idx in range(1000):
            data.qfrc_applied[:] = 0.0
            mujoco.mj_step(model, data)
            s_fn, s_cr, _ = _scan_body_contacts(model, data, pinch_target_bids, gt_yield)
            peak_settle_fn = max(peak_settle_fn, s_fn)
            if s_cr:
                settle_crushed = True
            tilt_s = _world_up_tilt_deg(data.xmat[bid].reshape(3, 3), R_init_s)
            max_settle_tilt = max(max_settle_tilt, tilt_s)
            if settle_crushed:
                break
            lin_spd = float(np.linalg.norm(data.cvel[bid, 3:6]))
            ang_spd = float(np.linalg.norm(data.cvel[bid, :3]))
            if s_idx >= 40 and lin_spd < 2.0e-3 and ang_spd < 3.0e-2:
                quiet_streak += 1
                if quiet_streak >= 10:
                    settled_ok = True
                    break
            else:
                quiet_streak = 0
    mujoco.mj_forward(model, data)
    f_fwd_s, c_fwd_s, _ = _scan_body_contacts(model, data, pinch_target_bids, gt_yield)
    peak_settle_fn = max(peak_settle_fn, f_fwd_s)
    settle_crushed = bool(settle_crushed or c_fwd_s)

    def _abort_pinch(reason_src: str) -> InteractionObservation:
        pos_ab = _observable_body_pos(model, data, probe.body_id, bid, observable_pid=probe.pid, geom_map=geom_map)
        z_lo, _ = _body_aabb_z(gt_body)
        return InteractionObservation(
            probe=probe,
            displacement_m=np.zeros(3, dtype=float),
            angular_disp_rad=np.zeros(3, dtype=float),
            indentation_m=0.0,
            peak_contact_force_n=float(peak_settle_fn),
            rebound_height_m=0.0,
            hit_table=False,
            contact_patch_pos=np.array([float(pos_ab[0]), float(pos_ab[1]), float(z_lo)], dtype=float),
            crushed=bool(settle_crushed),
            toppled=bool(max_settle_tilt > 35.0),
            max_tilt_deg=float(max_settle_tilt),
            initial_body_pos=pos_ab,
            final_body_pos=pos_ab,
            sim_source=reason_src,
            safety_confirmed=False,
        )

    # Safety abort BEFORE fingers touch if the body crushed during settling, failed to reach equilibrium, or tilted >10 deg!
    if settle_crushed:
        return _abort_pinch("mujoco_pinch_aborted_presettling_crush")
    if (not settled_ok) or (max_settle_tilt > 10.0):
        return _abort_pinch("mujoco_pinch_aborted_unstable")

    # Zero settled wall-pad drift and re-align fingers in FULL 3D directly to settled wall pad geom centers & normals!
    g_wp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "g___nuxel_pinch_wall_pos")
    g_wn_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "g___nuxel_pinch_wall_neg")
    data.qpos[wp_q] = 0.0
    data.qpos[wn_q] = 0.0
    data.qvel[wp_dof] = 0.0
    data.qvel[wn_dof] = 0.0
    mujoco.mj_forward(model, data)
    n_p_out = data.geom_xmat[g_wp_id].reshape(3, 3)[:, 0].copy()
    n_p_out /= max(float(np.linalg.norm(n_p_out)), 1e-12)
    n_n_out = -data.geom_xmat[g_wn_id].reshape(3, 3)[:, 0].copy()
    n_n_out /= max(float(np.linalg.norm(n_n_out)), 1e-12)
    if abs(float(n_p_out[2])) > 0.35 or abs(float(n_n_out[2])) > 0.35:
        return _abort_pinch("mujoco_pinch_aborted_nonhorizontal")
    wp_center = data.geom_xpos[g_wp_id].copy()
    wn_center = data.geom_xpos[g_wn_id].copy()
    saved_qpos = data.qpos.copy()
    model.body_pos[fp_id] = wp_center + (0.002 + r_pad) * n_p_out
    model.jnt_axis[jp_jnt] = -n_p_out
    model.body_pos[fn_id] = wn_center + (0.002 + r_pad) * n_n_out
    model.jnt_axis[jn_jnt] = -n_n_out
    mujoco.mj_setConst(model, data)
    data.qpos[:] = saved_qpos
    data.qvel[:] = 0.0
    data.qpos[jp_q] = 0.0
    data.qpos[jn_q] = 0.0
    data.qpos[wp_q] = 0.0
    data.qpos[wn_q] = 0.0
    mujoco.mj_forward(model, data)
    f_pre_p, c_pre_p, _ = _scan_body_contacts(model, data, pinch_target_bids, gt_yield)
    peak_settle_fn = max(peak_settle_fn, f_pre_p)
    if c_pre_p:
        settle_crushed = True
        return _abort_pinch("mujoco_pinch_aborted_presettling_crush")
    pos0 = _observable_body_pos(model, data, probe.body_id, bid, observable_pid=probe.pid, geom_map=geom_map)
    R0 = data.xmat[bid].reshape(3, 3).copy()
    n_steps = max(140, int(round(probe.duration_s / dt)))
    max_pinch_steps = max(n_steps, 2400)
    ramp_steps = max(45, n_steps // 2)

    peak_fn = float(peak_settle_fn)
    crushed = bool(settle_crushed)
    max_tilt = float(max_settle_tilt)
    last_fn_p = 0.0
    last_fn_n = 0.0
    pinch_quiet = 0
    for s in range(max_pinch_steps):
        # Smooth quasi-static force ramp 0 -> F prevents impact slam spikes!
        alpha_r = min(1.0, (s + 1) / float(ramp_steps))
        f_cmd = alpha_r * probe.force_magnitude_n
        data.qfrc_applied[:] = 0.0
        data.qfrc_applied[jp_dof] = f_cmd
        data.qfrc_applied[jn_dof] = f_cmd
        mujoco.mj_step(model, data)
        step_fn_p = 0.0
        step_fn_n = 0.0
        for ci in range(int(data.ncon)):
            con = data.contact[ci]
            b1, b2 = int(model.geom_bodyid[con.geom1]), int(model.geom_bodyid[con.geom2])
            if b1 in pinch_target_bids or b2 in pinch_target_bids:
                buf = np.zeros(6, dtype=float)
                mujoco.mj_contactForce(model, data, ci, buf)
                fn = abs(float(buf[0]))
                peak_fn = max(peak_fn, fn)
                if b1 == fp_id or b2 == fp_id:
                    step_fn_p = max(step_fn_p, fn)
                if b1 == fn_id or b2 == fn_id:
                    step_fn_n = max(step_fn_n, fn)
                if fn > gt_yield:
                    crushed = True
        last_fn_p = step_fn_p
        last_fn_n = step_fn_n
        tilt = _world_up_tilt_deg(data.xmat[bid].reshape(3, 3), R0)
        max_tilt = max(max_tilt, tilt)
        if crushed:
            break
        # Hold past nominal duration ONLY if fingers/walls are still creeping toward quasi-static equilibrium (e.g. soft k=150 N/m)!
        if s + 1 >= n_steps:
            v_pinch = max(
                abs(float(data.qvel[jp_dof])), abs(float(data.qvel[jn_dof])),
                abs(float(data.qvel[wp_dof])), abs(float(data.qvel[wn_dof])),
            )
            if v_pinch < 1.0e-4:
                pinch_quiet += 1
                if pinch_quiet >= 5:
                    break
            else:
                pinch_quiet = 0

    mujoco.mj_forward(model, data)
    f_end_p, c_end_p, _ = _scan_body_contacts(model, data, pinch_target_bids, gt_yield)
    peak_fn = max(peak_fn, f_end_p)
    crushed = bool(crushed or c_end_p)
    bilateral_ok = (last_fn_p >= 0.4 * probe.force_magnitude_n) and (last_fn_n >= 0.4 * probe.force_magnitude_n)
    limit_hit = (float(data.qpos[wp_q]) >= 0.92 * max_wall_travel) or (float(data.qpos[wn_q]) >= 0.92 * max_wall_travel)
    crushed_any = bool(crushed or peak_fn > gt_yield)
    if crushed_any or limit_hit:
        indent_meas = 0.0
        sim_src = "mujoco_pinch_limit_or_crush"
    elif not bilateral_ok:
        indent_meas = 0.0
        sim_src = "mujoco_pinch_no_bilateral_contact"
    else:
        raw_indent = max(0.0, 0.5 * (float(data.qpos[jp_q]) + float(data.qpos[jn_q])))
        indent_meas = max(1e-6, raw_indent + float(rng.normal(0.0, 5.0e-6 * sensor_noise_scale)))
        sim_src = "mujoco_4.1_pinch"
    pos1 = _observable_body_pos(model, data, probe.body_id, bid, observable_pid=probe.pid, geom_map=geom_map)
    R1 = data.xmat[bid].reshape(3, 3).copy()
    z_lo, _ = _body_aabb_z(gt_body)
    toppled_pinch = bool(max_tilt > 35.0)
    return InteractionObservation(
        probe=probe,
        displacement_m=(pos1 - pos0) + rng.normal(0.0, 3e-4 * sensor_noise_scale, size=3),
        angular_disp_rad=_rotmat_to_rotvec(R1 @ R0.T) + rng.normal(0.0, 3e-3 * sensor_noise_scale, size=3),
        indentation_m=float(indent_meas),
        peak_contact_force_n=float(peak_fn),
        rebound_height_m=0.0,
        hit_table=False,
        contact_patch_pos=np.array([float(pos0[0]), float(pos0[1]), float(z_lo)], dtype=float),
        crushed=crushed_any,
        toppled=toppled_pinch,
        max_tilt_deg=float(max_tilt),
        initial_body_pos=pos0,
        final_body_pos=pos1,
        sim_source=sim_src,
        safety_confirmed=bool((not crushed_any) and (not toppled_pinch)),
    )


def execute_probe_in_mujoco(
    gt_world: NuxelWorld,
    probe: SafeProbePlan,
    timestep: float = 0.002,
    sensor_noise_scale: float = 1.0,
    seed: int = 0,
    hollow_collision: str = "walls",
) -> InteractionObservation:
    """Execute `probe` in REAL MuJoCo 4.1.0 physics (dual-finger pinch, point wrench `mj_applyFT`, or drop)."""
    import mujoco

    if probe.abstained or probe.probe_kind == "abstain":
        return InteractionObservation(probe=probe, sim_source="mujoco_abstained")

    rng = np.random.default_rng(int(seed))
    sim_world = copy.deepcopy(gt_world)
    gt_body = sim_world.get_body(probe.body_id)
    gt_yield = min((p.belief.yield_force_n.mean for p in gt_body.nuxels if p.sign >= 0), default=1e9)

    # Real MuJoCo 2-finger compliant pinch (ZERO GT parameter read by sensor!)
    if probe.probe_kind == "micro_squeeze":
        return _execute_real_mujoco_pinch(sim_world, probe, gt_yield, rng, sensor_noise_scale, hollow_collision)

    if probe.probe_kind == "gentle_drop":
        # Re-verify runtime timestep safety bound BEFORE lifting/dropping (zero GT read; uses only agent plan metadata!)
        if float(timestep) < float(probe.planned_timestep) - 1e-12:
            if probe.drop_safety_meta is None:
                return InteractionObservation(probe=probe, crushed=False, hit_table=False, sim_source="mujoco_drop_aborted_timestep")
            f_dyn_b, m_hi_b, m_lo_b, k_hi_b, h_ex_b, e_m_b, dr_lo_b = probe.drop_safety_meta
            g_exec = max(float(np.linalg.norm(sim_world.field.gravity_mps2)), 1e-6)
            tau_exec, c_kv_exec = contact_drop_effective_params(m_lo_b, k_hi_b, e_m_b, dr_lo_b, float(timestep))
            v_safe_exec = f_dyn_b * tau_exec / (c_kv_exec * max(m_hi_b, 0.05))
            h_safe_exec = float(min(0.085, (v_safe_exec * v_safe_exec) / (2.0 * g_exec)))
            if h_safe_exec < 0.012 or (h_ex_b + float(probe.drop_height_m)) > h_safe_exec + 1e-9:
                return InteractionObservation(probe=probe, crushed=False, hit_table=False, sim_source="mujoco_drop_aborted_timestep")
        for p in gt_body.nuxels:
            p.pos = np.asarray(p.pos, dtype=float) + np.array([0.0, 0.0, probe.drop_height_m])

    geom_map: dict[tuple[str, str], list[str]] = {}
    xml = compile_to_mujoco_xml(
        sim_world, timestep=timestep, include_floor=False, hollow_collision=hollow_collision, geom_map=geom_map,
    )
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, probe.body_id)
    if bid < 0:
        raise KeyError(f"Body {probe.body_id!r} not found in compiled MuJoCo model")

    parent_bid = int(model.body_parentid[bid])
    parent_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, parent_bid) or ""
    parent_body_obj = next((b for b in sim_world.bodies if b.id == parent_name), None) if parent_bid > 0 else None
    parent_pid = _body_primary_solid(parent_body_obj).pid if (parent_body_obj is not None and parent_body_obj.nuxels) else None

    # For articulated joint_tug probes on a child link, measure topple tilt on the support base (parent),
    # NOT on the hinged lid that is intentionally rotating open about its revolute joint!
    tilt_bid = parent_bid if (probe.probe_kind == "joint_tug" and parent_bid > 0) else bid
    R_pre0 = data.xmat[tilt_bid].reshape(3, 3).copy()
    pos_pre0 = _observable_body_pos(model, data, probe.body_id, bid, observable_pid=probe.pid, geom_map=geom_map)
    peak_force = 0.0
    crushed = False
    max_tilt_deg = 0.0
    dropped_off = False

    # Monitor contact force, tilt & drop from step 0 across pre-settle AND post-pre-settle mj_forward (ZERO unmonitored states!)
    body_target_bids = {bid}
    f_init_0, c_init_0, _ = _scan_body_contacts(model, data, body_target_bids, gt_yield)
    peak_force = max(peak_force, f_init_0)
    crushed = bool(crushed or c_init_0)
    if probe.probe_kind != "gentle_drop":
        presettled_failed = bool(crushed)
        if not presettled_failed:
            for _ in range(25):
                mujoco.mj_step(model, data)
                f_st, c_st, _ = _scan_body_contacts(model, data, body_target_bids, gt_yield)
                peak_force = max(peak_force, f_st)
                if c_st:
                    crushed = True
                tilt_pre = _world_up_tilt_deg(data.xmat[tilt_bid].reshape(3, 3), R_pre0)
                max_tilt_deg = max(max_tilt_deg, tilt_pre)
                cur_pre_pos = _observable_body_pos(model, data, probe.body_id, bid, observable_pid=probe.pid, geom_map=geom_map)
                if float(cur_pre_pos[2]) < float(pos_pre0[2]) - 0.025:
                    dropped_off = True
                if crushed or max_tilt_deg > 35.0 or dropped_off:
                    presettled_failed = True
                    break
        mujoco.mj_forward(model, data)
        # Re-check contact force right after post-settle mj_forward (catches boundary landing spikes like z=0.042 m!)
        f_fwd_p, c_fwd_p, _ = _scan_body_contacts(model, data, body_target_bids, gt_yield)
        peak_force = max(peak_force, f_fwd_p)
        if c_fwd_p:
            crushed = True
        tilt_fwd_p = _world_up_tilt_deg(data.xmat[tilt_bid].reshape(3, 3), R_pre0)
        max_tilt_deg = max(max_tilt_deg, tilt_fwd_p)
        pos_fwd_p = _observable_body_pos(model, data, probe.body_id, bid, observable_pid=probe.pid, geom_map=geom_map)
        if float(pos_fwd_p[2]) < float(pos_pre0[2]) - 0.025:
            dropped_off = True
        if crushed or max_tilt_deg > 35.0 or dropped_off:
            presettled_failed = True
        if presettled_failed:
            return InteractionObservation(
                probe=probe,
                displacement_m=np.zeros(3, dtype=float),
                angular_disp_rad=np.zeros(3, dtype=float),
                indentation_m=0.0,
                peak_contact_force_n=float(peak_force),
                rebound_height_m=0.0,
                hit_table=False,
                contact_patch_pos=np.array([float(pos_pre0[0]), float(pos_pre0[1]), 0.0], dtype=float),
                crushed=bool(crushed),
                toppled=bool((max_tilt_deg > 35.0) or dropped_off),
                max_tilt_deg=float(max_tilt_deg),
                initial_body_pos=pos_pre0,
                final_body_pos=pos_fwd_p,
                sim_source="mujoco_presettling_failure",
                safety_confirmed=False,
            )

    # Strictly observable outer-shell pose reference via compiler geom_map (NEVER falls back to hidden CoM `data.xpos`!)
    pos0 = _observable_body_pos(model, data, probe.body_id, bid, observable_pid=probe.pid, geom_map=geom_map)
    R0 = data.xmat[bid].reshape(3, 3).copy()
    p_pos0 = (
        _observable_body_pos(model, data, parent_name, parent_bid, observable_pid=parent_pid, geom_map=geom_map)
        if parent_bid > 0
        else np.zeros(3, dtype=float)
    )
    p_R0 = data.xmat[parent_bid].reshape(3, 3).copy()
    c_rel_body = R0.T @ (np.asarray(probe.contact_point_xyz, dtype=float) - pos0)

    n_steps = max(1, int(round(probe.duration_s / timestep)))
    peak_force = max(peak_force, float(probe.force_magnitude_n))
    crushed = bool(crushed or (probe.force_magnitude_n > gt_yield))

    # Gentle-drop state tracking measuring actual contact height z_impact + rebound height from observable shell
    hit_table = False
    rebounding = False
    prev_z = float(pos0[2])
    z_impact_ref = float(pos0[2]) - float(probe.drop_height_m)
    max_rebound_z = z_impact_ref
    drop_start_z = float(pos0[2])

    tilt_R0 = p_R0.copy() if (probe.probe_kind == "joint_tug" and parent_bid > 0) else R0.copy()
    ramp_n = 12  # smooth 24 ms actuator ramp eliminates artificial discrete-step rigid contact spikes
    push_aborted_tilt = False
    push_u = np.asarray(probe.force_vector_n, dtype=float) / max(float(probe.force_magnitude_n), 1e-9)
    prev_obs_pos = pos0.copy()
    v_prev_along = 0.0

    for step_i in range(n_steps):
        data.qfrc_applied[:] = 0.0
        cur_pos = _observable_body_pos(model, data, probe.body_id, bid, observable_pid=probe.pid, geom_map=geom_map)
        v_obs_along = float(np.dot(cur_pos - prev_obs_pos, push_u)) / max(float(timestep), 1e-9) if step_i > 0 else 0.0
        a_obs_along = max(0.0, (v_obs_along - v_prev_along) / max(float(timestep), 1e-9)) if step_i > 1 else 0.0
        # 1.5-step predictive velocity cutoff compensates discrete backward-diff lag strictly from observable shell positions
        v_pred_next = v_obs_along + 1.5 * a_obs_along * float(timestep)
        prev_obs_pos = cur_pos.copy()
        v_prev_along = v_obs_along
        within_ee_speed = (
            (probe.max_probe_speed_mps is None)
            or ((v_obs_along < float(probe.max_probe_speed_mps)) and (v_pred_next < float(probe.max_probe_speed_mps)))
        )
        if probe.probe_kind in ("micro_push", "eccentric_push", "micro_lift", "joint_tug") and (not push_aborted_tilt) and within_ee_speed:
            alpha_r = min(1.0, (step_i + 1) / float(ramp_n))
            cur_R = data.xmat[bid].reshape(3, 3)
            c_world = cur_pos + cur_R @ c_rel_body
            mujoco.mj_applyFT(
                model, data,
                alpha_r * np.asarray(probe.force_vector_n, dtype=float),
                np.zeros(3, dtype=float),
                c_world, bid, data.qfrc_applied,
            )

        mujoco.mj_step(model, data)
        in_contact_now = False
        cur_vis_z = float(_observable_body_pos(model, data, probe.body_id, bid, observable_pid=probe.pid, geom_map=geom_map)[2])
        for ci in range(data.ncon):
            con = data.contact[ci]
            b1 = int(model.geom_bodyid[con.geom1])
            b2 = int(model.geom_bodyid[con.geom2])
            if b1 == bid or b2 == bid:
                in_contact_now = True
                buf = np.zeros(6, dtype=float)
                mujoco.mj_contactForce(model, data, ci, buf)
                fn = abs(float(buf[0]))
                peak_force = max(peak_force, fn)
                if fn > gt_yield:
                    crushed = True
                if probe.probe_kind == "gentle_drop" and not hit_table:
                    hit_table = True
                    z_impact_ref = cur_vis_z

        if probe.probe_kind == "gentle_drop":
            if not rebounding:
                if hit_table and cur_vis_z > prev_z + 1e-5 and not in_contact_now:
                    rebounding = True
                    max_rebound_z = cur_vis_z
            else:
                if cur_vis_z > max_rebound_z:
                    max_rebound_z = cur_vis_z
            prev_z = cur_vis_z
        else:
            tilt = _world_up_tilt_deg(data.xmat[tilt_bid].reshape(3, 3), tilt_R0)
            max_tilt_deg = max(max_tilt_deg, tilt)
            if probe.probe_kind in ("micro_push", "eccentric_push", "joint_tug") and cur_vis_z < float(pos0[2]) - 0.025:
                dropped_off = True
            if probe.probe_kind in ("micro_push", "eccentric_push") and (tilt > 15.0 or dropped_off):
                push_aborted_tilt = True

    mujoco.mj_forward(model, data)
    f_end_a, c_end_a, _ = _scan_body_contacts(model, data, body_target_bids, gt_yield)
    peak_force = max(peak_force, f_end_a)
    crushed = bool(crushed or c_end_a)
    pos1 = _observable_body_pos(model, data, probe.body_id, bid, observable_pid=probe.pid, geom_map=geom_map)
    R1 = data.xmat[bid].reshape(3, 3).copy()
    p_pos1 = (
        _observable_body_pos(model, data, parent_name, parent_bid, observable_pid=parent_pid, geom_map=geom_map)
        if parent_bid > 0
        else np.zeros(3, dtype=float)
    )
    p_R1 = data.xmat[parent_bid].reshape(3, 3).copy()

    # Post-push zero-force inertial coasting safety monitor (runs AFTER snapshotting active-window pos1/R1 so kinematic
    # a = 2d/T^2 calibration is preserved, while catching delayed table-edge drops, topples, crushes, or timeout!)
    coast_settled = True
    sim_source = "mujoco_4.1"
    if probe.probe_kind in ("micro_push", "eccentric_push"):
        coast_settled = False
        max_coast_steps = max(500, int(round(2.5 / timestep)))
        win_steps = max(20, int(round(0.10 / timestep)))
        win_pos_ref = pos1.copy()
        win_R_ref = R1.copy()
        quiet_windows = 0
        for c_step in range(1, max_coast_steps + 1):
            data.qfrc_applied[:] = 0.0
            mujoco.mj_step(model, data)
            for ci in range(data.ncon):
                con = data.contact[ci]
                b1 = int(model.geom_bodyid[con.geom1])
                b2 = int(model.geom_bodyid[con.geom2])
                if b1 == bid or b2 == bid:
                    buf = np.zeros(6, dtype=float)
                    mujoco.mj_contactForce(model, data, ci, buf)
                    fn = abs(float(buf[0]))
                    peak_force = max(peak_force, fn)
                    if fn > gt_yield:
                        crushed = True
            tilt_c = _world_up_tilt_deg(data.xmat[tilt_bid].reshape(3, 3), tilt_R0)
            max_tilt_deg = max(max_tilt_deg, tilt_c)
            cur_vis_pos_c = _observable_body_pos(model, data, probe.body_id, bid, observable_pid=probe.pid, geom_map=geom_map)
            if float(cur_vis_pos_c[2]) < float(pos0[2]) - 0.025:
                dropped_off = True
            if dropped_off and (max_tilt_deg > 35.0 or float(cur_vis_pos_c[2]) < float(pos0[2]) - 0.12):
                break
            # Windowed macro-motion rest check (immune to 10 um underdamped zeta=0.10 contact micro-chatter,
            # while strictly detecting any real sliding >5 mm/s or tipping >0.5 deg per 0.10 s window!)
            if c_step % win_steps == 0:
                cur_R_c = data.xmat[bid].reshape(3, 3).copy()
                win_disp = float(np.linalg.norm(cur_vis_pos_c - win_pos_ref))
                win_rot_deg = float(math.degrees(np.linalg.norm(_rotmat_to_rotvec(cur_R_c @ win_R_ref.T))))
                win_pos_ref = cur_vis_pos_c.copy()
                win_R_ref = cur_R_c
                if (not dropped_off) and win_disp < 5.0e-4 and win_rot_deg < 0.5:
                    quiet_windows += 1
                    if quiet_windows >= 2:
                        coast_settled = True
                        break
                else:
                    quiet_windows = 0
        if (not coast_settled) and (not dropped_off) and (max_tilt_deg <= 35.0):
            sim_source = "mujoco_4.1_coast_timeout"

    if probe.probe_kind == "joint_tug" and parent_bid > 0:
        rel_pos1 = p_R1.T @ (pos1 - p_pos1)
        rel_R1 = p_R1.T @ R1
        pos1_eff = p_pos0 + p_R0 @ rel_pos1
        R1_eff = p_R0 @ rel_R1
    else:
        pos1_eff = pos1
        R1_eff = R1

    # Consistent noisy pose observations (no noise bypass for ICR!)
    pos_noise0 = rng.normal(0.0, 2.5e-4 * sensor_noise_scale, size=3)
    pos_noise1 = rng.normal(0.0, 2.5e-4 * sensor_noise_scale, size=3)
    rot_noise = rng.normal(0.0, 3.0e-3 * sensor_noise_scale, size=3)
    pos0_obs = pos0 + pos_noise0
    pos1_obs = pos1_eff + pos_noise1
    disp_obs = pos1_obs - pos0_obs
    rotvec_obs = _rotmat_to_rotvec(R1_eff @ R0.T) + rot_noise

    rebound_h = 0.0
    if probe.probe_kind == "gentle_drop" and hit_table:
        raw_reb = max(0.0, max_rebound_z - z_impact_ref) if rebounding else 0.0
        rebound_h = max(0.0, raw_reb + float(rng.normal(0.0, 8e-4 * sensor_noise_scale)))
        actual_drop = max(1e-3, drop_start_z - z_impact_ref)
        probe = copy.copy(probe)
        probe.drop_height_m = actual_drop

    # Estimate contact patch from observed position (using agent's known body height, not GT AABB!)
    patch_pos = np.array([float(pos0_obs[0]), float(pos0_obs[1]), 0.0], dtype=float)

    toppled_final = bool((max_tilt_deg > 35.0) or dropped_off)
    return InteractionObservation(
        probe=probe,
        displacement_m=disp_obs,
        angular_disp_rad=rotvec_obs,
        indentation_m=0.0,
        peak_contact_force_n=float(peak_force),
        rebound_height_m=float(rebound_h),
        hit_table=bool(hit_table),
        contact_patch_pos=patch_pos,
        crushed=crushed,
        toppled=toppled_final,
        max_tilt_deg=float(max_tilt_deg),
        initial_body_pos=pos0_obs,
        final_body_pos=pos1_obs,
        sim_source=sim_source,
        safety_confirmed=bool((not crushed) and (not toppled_final) and coast_settled),
    )


def _compute_token_diff(before_str: str, after_str: str) -> tuple[list[str], list[str], str, str]:
    before_lines = before_str.splitlines()
    after_lines = after_str.splitlines()
    removed, added, diff_lines = [], [], []
    sm = difflib.SequenceMatcher(a=before_lines, b=after_lines)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag in ("replace", "delete"):
            for ln in before_lines[i1:i2]:
                removed.append(ln)
                diff_lines.append(f"- {ln}")
        if tag in ("replace", "insert"):
            for ln in after_lines[j1:j2]:
                added.append(ln)
                diff_lines.append(f"+ {ln}")
    unified = "\n".join(difflib.unified_diff(before_lines, after_lines, lineterm="", n=1))
    return removed, added, "\n".join(diff_lines), unified


def _solve_hinge_pivot_3d(c0: np.ndarray, c1: np.ndarray, rotvec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form 3D rotation axis + representative point on the Instantaneous Axis of Rotation."""
    theta = float(np.linalg.norm(rotvec))
    u = rotvec / max(theta, 1e-9)
    dc = c1 - c0
    dc_perp = dc - float(np.dot(dc, u)) * u
    mid = 0.5 * (c0 + c1)
    half_tan = math.tan(0.5 * float(np.clip(theta, 1e-4, math.pi - 1e-4)))
    pivot = mid + np.cross(u, dc_perp) / (2.0 * half_tan)
    return pivot, _snap_axis(u)


def _carve_or_update_cavity(body: NuxelBody, p: Nuxel, b: MaterialBelief, tentative: bool = False) -> bool:
    """Spawn a subtractive CSG cavity `P(sign=-1)` if absent; return True if newly carved.

    `tentative=True` sets an explicit independent provenance flag (`Nuxel.tentative`, persisted via bit 5 of `P`'s
    meta header) so unconfirmed squeeze-only cavity hypotheses are strictly separated from user/factory-authored
    hollow vessels regardless of `rel_k`!
    """
    if body.is_hollow():
        return False
    wall_t = float(np.clip(0.18 * min(float(p.size[0]), float(p.size[1])), 0.005, 0.012))
    cav_size = np.array([
        max(0.005, float(p.size[0]) - wall_t),
        max(0.005, float(p.size[1]) - wall_t),
        max(0.005, float(p.size[2]) - 0.5 * wall_t),
    ], dtype=float)
    cav_pos = np.asarray(p.pos, dtype=float) + quat_to_rotmat(p.quat) @ np.array([0.0, 0.0, 0.5 * wall_t + 0.001])
    cav_bel = MaterialBelief(
        mass_kg=GaussianParam(0.0, 0.0),
        friction=copy.deepcopy(b.friction),
        stiffness_npm=copy.deepcopy(b.stiffness_npm),
        damping_ratio=copy.deepcopy(b.damping_ratio),
        yield_force_n=copy.deepcopy(b.yield_force_n),
    )
    body.nuxels.append(Nuxel(
        "p_cavity", cav_pos, p.quat.copy(), cav_size, p.eps.copy(),
        belief=cav_bel, sign=-1, level=1, parent_pid=p.pid,
        taper=p.taper.copy(), bend=p.bend.copy(), tentative=bool(tentative),
    ))
    return True


def ingest_interaction(
    world: NuxelWorld,
    obs: InteractionObservation,
    in_place: bool = True,
    codec: str = "full_decimal_anchored",
    canonicalize_diff: bool = False,
    prior_obs: InteractionObservation | None = None,
) -> TokenPatch:
    """Online Bayesian + structural/topological update returning a replayable minimal Nuxel TokenPatch."""
    target = world if in_place else copy.deepcopy(world)
    t_ser0 = time.perf_counter()
    if not canonicalize_diff and codec in ("full_decimal", "full_decimal_anchored"):
        before_tokens = _FAST_DEC_TOKENIZER.encode_decimal_str(
            target, canonicalize=False, anchored_joints=(codec == "full_decimal_anchored")
        )
    else:
        before_tokens = encode_world_codec(target, codec=codec, canonicalize=canonicalize_diff)
    ser_ms = (time.perf_counter() - t_ser0) * 1e3

    t_upd0 = time.perf_counter()
    probe = obs.probe
    if probe.abstained or probe.probe_kind == "abstain":
        return TokenPatch(
            update_time_ms=0.0, serialize_time_ms=ser_ms, body_id=probe.body_id,
            prop_class=probe.prop_class, channel=probe.channel, structural_change=None,
            info_gain_nats=0.0, removed_lines=[], added_lines=[], diff_text="",
            unified_patch="", summary=f"abstained safely ({probe.reason})",
        )

    body = target.get_body(probe.body_id)
    p = _body_primary_solid(body)
    b = p.belief
    g = max(float(np.linalg.norm(target.field.gravity_mps2)), 1e-6)
    structural_change: str | None = None
    info_gain = 0.0
    outlier_damped = False
    summary = "no update"

    if probe.probe_kind == "micro_squeeze":
        if obs.indentation_m <= 0.0:
            summary = f"aborted/no bilateral tactile contact ({obs.sim_source}); beliefs unchanged"
        else:
            k_obs = probe.force_magnitude_n / max(obs.indentation_m, 1e-6)
            b.stiffness_npm, ig_k = _lognormal_bayes_update(b.stiffness_npm, k_obs, obs_rel_std=0.10, min_val=50.0, max_val=5e6)
            info_gain += ig_k
            outer_vol = max(p.volume_estimate(), 1e-9)
            bulk_rho_cur = body.total_mass_belief().mean / outer_vol
            rho_lo_1s = max(0.0, body.total_mass_belief().lower_bound(1.0)) / outer_vol
            # Consistent repeated-observation handling: never oscillate back to hollow after dense solid is proven,
            # and NEVER mistake a high-uncertainty prior (rel_std >= 0.30) for a measured dense solid!
            if k_obs < 32000.0 and float(p.eps[0]) < 0.45:
                m_known_dense = (bulk_rho_cur >= 800.0) and (b.mass_kg.relative_uncertainty() < 0.30)
                if m_known_dense:
                    fy_est = float(np.clip(0.004 * k_obs, 35.0, 120.0))
                    b.yield_force_n, ig_fy = _lognormal_bayes_update(b.yield_force_n, fy_est, obs_rel_std=0.18, min_val=5.0, max_val=500.0)
                    info_gain += ig_fy
                    summary = f"compliant solid elastomer (k={k_obs:.0f} N/m, dense rho={bulk_rho_cur:.0f} kg/m^3)"
                else:
                    carved = _carve_or_update_cavity(body, p, b, tentative=True)
                    fy_est = float(np.clip(0.00062 * k_obs, 6.0, 16.0))
                    b.yield_force_n, ig_fy = _lognormal_bayes_update(b.yield_force_n, fy_est, obs_rel_std=0.18, min_val=2.0, max_val=500.0)
                    info_gain += ig_fy
                    if carved:
                        structural_change = "spawn_cavity"
                        summary = f"compliant wall (k={k_obs:.0f} N/m); hypothesized hollow cavity P(sign=-1) & Fy={b.yield_force_n.mean:.1f} N"
                    else:
                        summary = f"reinforced compliant hollow wall (k={k_obs:.0f} N/m, Fy={b.yield_force_n.mean:.1f} N)"
            else:
                fy_est = float(np.clip(0.0015 * k_obs, 35.0, 280.0)) if not body.is_hollow() else float(np.clip(0.0005 * k_obs, 20.0, 80.0))
                b.yield_force_n, ig_fy = _lognormal_bayes_update(b.yield_force_n, fy_est, obs_rel_std=0.18, min_val=5.0, max_val=800.0)
                info_gain += ig_fy
                summary = f"calibrated stiff wall k={b.stiffness_npm.mean:.0f} N/m, Fy={b.yield_force_n.mean:.1f} N"

    elif probe.probe_kind == "micro_lift":
        dz = max(0.0, float(obs.displacement_m[2]))
        T = max(float(probe.duration_s), 0.05)
        if dz > 0.002:
            a_z = 2.0 * dz / (T * T)
            m_obs = probe.force_magnitude_n / max(g + a_z, 0.5)
            b.mass_kg, ig_m = _lognormal_bayes_update(b.mass_kg, m_obs, obs_rel_std=0.10, min_val=0.02, max_val=100.0)
            info_gain += ig_m
        else:
            # Censored lower-bound observation (did not lift -> m >= F/g): shift mean above bound & tighten lower tail
            m_lb = 1.15 * probe.force_magnitude_n / g
            if m_lb > b.mass_kg.mean:
                b.mass_kg, ig_m = _lognormal_bayes_update(b.mass_kg, m_lb, obs_rel_std=0.18, min_val=0.02, max_val=100.0)
                info_gain += ig_m
            else:
                b.mass_kg, ig_m = _lognormal_bayes_update(b.mass_kg, max(b.mass_kg.mean, m_lb), obs_rel_std=0.20, min_val=0.02, max_val=100.0)
                info_gain += ig_m

        # Joint (mass + stiffness) bulk-density topology refinement:
        outer_vol = max(p.volume_estimate(), 1e-9)
        bulk_rho = body.total_mass_belief().mean / outer_vol
        rho_lb = (probe.force_magnitude_n / g) / outer_vol

        def _is_retractable_cavity(nx: Nuxel) -> bool:
            """Match ONLY explicit tentative squeeze-hypothesized cavities (`nx.tentative`), NEVER authored/confirmed cups!"""
            return bool(nx.sign < 0 and nx.tentative)

        has_inferred_cav = any(_is_retractable_cavity(nx) for nx in body.nuxels)
        if float(p.eps[0]) < 0.45:
            if dz > 0.002 and bulk_rho < 750.0:
                if not body.is_hollow():
                    _carve_or_update_cavity(body, p, b, tentative=False)
                    structural_change = "spawn_cavity"
                    summary = f"calibrated m={b.mass_kg.mean:.3f} kg (low rho={bulk_rho:.0f} kg/m^3 -> carved hollow P(sign=-1))"
                else:
                    # Confirm any tentative squeeze-carved cavity so subsequent lifts never retract it!
                    for nx in body.nuxels:
                        if _is_retractable_cavity(nx):
                            nx.tentative = False
                    summary = f"confirmed hollow vessel m={b.mass_kg.mean:.3f} kg (rho={bulk_rho:.0f} kg/m^3)"
            elif ((dz > 0.002 and bulk_rho >= 850.0) or (dz <= 0.002 and rho_lb >= 780.0)) and has_inferred_cav:
                # Retract ONLY unconfirmed tentative cavity (works in-memory & post-decimal replay; NEVER deletes authored cups!)
                body.nuxels = [nx for nx in body.nuxels if not _is_retractable_cavity(nx)]
                fy_solid = float(np.clip(0.003 * b.stiffness_npm.mean, 30.0, 120.0))
                b.yield_force_n = GaussianParam(fy_solid, 0.25 * fy_solid)
                structural_change = "retract_cavity"
                summary = f"calibrated m>={max(b.mass_kg.mean, probe.force_magnitude_n / g):.3f} kg (dense rho -> retracted tentative cavity, solid Fy={fy_solid:.1f} N)"
            else:
                summary = f"calibrated mass={b.mass_kg.mean:.3f} kg (rho={bulk_rho:.0f} kg/m^3)"
        else:
            summary = f"calibrated mass={b.mass_kg.mean:.3f} kg (std={b.mass_kg.std:.3f})"

    elif probe.probe_kind == "eccentric_push":
        push_dir = probe.force_vector_n / max(probe.force_magnitude_n, 1e-9)
        d_vis = float(np.dot(obs.displacement_m[:2], push_dir[:2]))
        T = max(float(probe.duration_s), 0.05)
        m_est = max(body.total_mass_belief().mean, 0.05)
        yaw = float(obs.angular_disp_rad[2])
        lat_dir = np.array([-push_dir[1], push_dir[0], 0.0], dtype=float)
        R = quat_to_rotmat(p.quat)
        ax, ay, az = [float(v) for v in p.size]
        r_g2 = (ax * ax + ay * ay) / 3.0
        half_span = ay if abs(float(np.dot(R[:, 1], lat_dir))) >= abs(float(np.dot(R[:, 0], lat_dir))) else ax
        s_push = float(np.dot(np.asarray(probe.contact_point_xyz[:2], dtype=float) - np.asarray(p.pos[:2], dtype=float), lat_dir[:2]))

        def _is_internal_ballast(nx: Nuxel) -> bool:
            if nx.pid == p.pid or nx.sign < 0:
                return False
            if nx.pid == "p_ballast":
                return True
            return bool(
                nx.level >= 1
                and float(p.sdf(nx.pos)) < 0.0
                and nx.volume_estimate() < 0.35 * max(p.volume_estimate(), 1e-9)
            )

        # Observable outer-shell rigid-body CoM inversion (ZERO hidden CoM leakage!):
        # - Center push (|s_push| < 5 mm): exact quadratic d_com = d_vis - delta*sin(yaw), delta*d_com = yaw*r_g2.
        # - Active verification push at believed CoM (|s_push| >= 5 mm): model-free secant (with prior_obs) or
        #   stateless Steiner parallel-axis residual correction (survives token encode/decode with zero history!).
        delta_lat = 0.0
        if abs(s_push) >= 0.005:
            if prior_obs is not None:
                s1 = float(np.dot(np.asarray(prior_obs.probe.contact_point_xyz[:2], dtype=float) - np.asarray(p.pos[:2], dtype=float), lat_dir[:2]))
                yaw1 = float(prior_obs.angular_disp_rad[2])
                if abs(yaw1 - yaw) > 1e-3:
                    delta_lat = float(np.clip((yaw1 * s_push - yaw * s1) / (yaw1 - yaw), -0.78 * half_span, 0.78 * half_span))
                else:
                    delta_lat = float(np.clip(s_push, -0.78 * half_span, 0.78 * half_span))
            else:
                b_off = 0.68 * half_span
                f_b = float(np.clip(abs(s_push) / max(b_off, 1e-4), 0.15, 0.85))
                rg2_bal = (1.0 - f_b) * r_g2 + abs(s_push) * max(0.0, b_off - abs(s_push))
                d_com2 = max(0.005, d_vis - s_push * math.sin(yaw))
                step_corr = float(np.clip((yaw / d_com2) * rg2_bal, -0.35 * half_span, 0.35 * half_span))
                delta_lat = float(np.clip(s_push + step_corr, -0.78 * half_span, 0.78 * half_span))
        elif abs(yaw) > 0.03 and d_vis > 0.002:
            A_q = abs(math.sin(yaw))
            B_q = d_vis
            C_q = abs(yaw) * r_g2
            disc = max(0.0, B_q * B_q - 4.0 * A_q * C_q)
            d_mag = (2.0 * C_q) / max(B_q + math.sqrt(disc), 1e-9)
            delta_lat = float(math.copysign(min(d_mag, 0.78 * half_span), yaw))

        d_com_est = max(0.0, d_vis - delta_lat * math.sin(yaw))
        if d_com_est > 0.002:
            a_push = 2.0 * d_com_est / (T * T)
            f_fric = max(0.05, probe.force_magnitude_n - m_est * a_push)
            mu_obs = float(np.clip(f_fric / max(m_est * g, 1e-6), 0.03, 1.5))
            b.friction, ig_mu = _lognormal_bayes_update(b.friction, mu_obs, obs_rel_std=0.14, min_val=0.02, max_val=2.0)
            info_gain += ig_mu

        if abs(delta_lat) > 0.08 * half_span:
            ballast_offset = math.copysign(0.68 * half_span, delta_lat)
            frac_ballast = float(np.clip(abs(delta_lat) / max(abs(ballast_offset), 1e-4), 0.15, 0.85))
            m_tot = body.total_mass_belief().mean
            # Replace ONLY internal ballast children (NEVER delete external handles!) AND conserve exact total mass!
            kept_nuxels = [nx for nx in body.nuxels if not _is_internal_ballast(nx)]
            ext_solids = [nx for nx in kept_nuxels if nx.sign >= 0 and nx.pid != p.pid]
            m_ext = sum(float(nx.belief.mass_kg.mean) for nx in ext_solids)
            if m_ext >= 0.85 * m_tot and m_ext > 1e-9:
                scale_e = (0.50 * m_tot) / m_ext
                for nx in ext_solids:
                    me_new = float(nx.belief.mass_kg.mean) * scale_e
                    nx.belief.mass_kg = GaussianParam(me_new, 0.12 * me_new)
                m_ext = 0.50 * m_tot
            m_avail = max(1e-4, m_tot - m_ext)
            m_min_part = 0.01 if m_avail >= 0.02 else 5e-5
            m_shell = max(m_min_part, m_avail * (1.0 - frac_ballast))
            m_bal = max(m_min_part, m_avail - m_shell)
            # Ensure exact sum m_shell + m_bal == m_avail even for very light objects (e.g. 30 g!)
            if m_shell + m_bal > m_avail + 1e-12:
                s_fix = m_avail / (m_shell + m_bal)
                m_shell *= s_fix
                m_bal *= s_fix
            p.belief.mass_kg = GaussianParam(m_shell, 0.12 * m_shell)
            bal_pos = np.asarray(p.pos, dtype=float) + ballast_offset * lat_dir
            bal_size = np.array([
                max(0.008, 0.45 * min(ax, ay)),
                max(0.008, 0.45 * min(ax, ay)),
                max(0.008, 0.65 * az),
            ], dtype=float)
            bal_bel = copy.deepcopy(b)
            bal_bel.mass_kg = GaussianParam(m_bal, 0.12 * m_bal)
            body.nuxels = kept_nuxels
            body.nuxels.append(Nuxel(
                "p_ballast", bal_pos, p.quat.copy(), bal_size, np.array([0.15, 0.15]),
                belief=bal_bel, sign=1, level=1, parent_pid=p.pid,
            ))
            structural_change = "spawn_ballast"
            summary = f"discovered Delta-CoM={delta_lat*1000:+.1f} mm; spawned ballast p_ballast ({frac_ballast*100:.0f}% mass)"
        else:
            m_tot = body.total_mass_belief().mean
            kept_nuxels = [nx for nx in body.nuxels if not _is_internal_ballast(nx)]
            m_ext = sum(float(nx.belief.mass_kg.mean) for nx in kept_nuxels if nx.sign >= 0 and nx.pid != p.pid)
            m_rem = max(1e-4, m_tot - m_ext)
            p.belief.mass_kg = GaussianParam(m_rem, 0.12 * m_rem)
            body.nuxels = kept_nuxels
            summary = f"confirmed symmetric CoM (yaw={math.degrees(yaw):+.1f} deg, disp={d_vis*1000:.1f} mm)"

    elif probe.probe_kind == "micro_push":
        push_dir = probe.force_vector_n / max(probe.force_magnitude_n, 1e-9)
        d_push = max(0.0, float(np.dot(obs.displacement_m[:2], push_dir[:2])))
        T = max(float(probe.duration_s), 0.05)
        m_est = max(body.total_mass_belief().mean, 0.05)
        slid = d_push > 0.0015
        if slid:
            a_push = 2.0 * d_push / (T * T)
            f_fric = max(0.02, probe.force_magnitude_n - m_est * a_push)
            mu_obs = float(np.clip(f_fric / max(m_est * g, 1e-6), 0.03, 1.5))
        else:
            mu_obs = float(np.clip(1.12 * probe.force_magnitude_n / max(m_est * g, 1e-6), 0.05, 1.5))

        table_body = next((tb for tb in target.bodies if tb.regime == "fixed" and tb.nuxels), None)
        ref_mu = float(b.friction.mean)
        ref_std = max(float(b.friction.std), 0.05)
        z_score = abs(mu_obs - ref_mu) / math.sqrt(ref_std ** 2 + 0.04 ** 2)
        if slid and mu_obs < 0.22 and mu_obs < 0.50 * ref_mu and z_score > 2.2 and table_body is not None:
            outlier_damped = True
            sp_pos = obs.contact_patch_pos if obs.contact_patch_pos is not None else np.array([p.pos[0], p.pos[1], 0.0])
            sp_r = float(max(0.05, 1.2 * max(float(p.size[0]), float(p.size[1]))))
            existing = next(
                (e for e in target.interactions
                 if isinstance(e, SurfacePatchEdge) and float(np.linalg.norm(e.pos[:2] - sp_pos[:2])) < sp_r),
                None,
            )
            if existing is not None:
                existing.friction_belief, ig_sp = _lognormal_bayes_update(
                    existing.friction_belief, mu_obs, obs_rel_std=0.12, min_val=0.02, max_val=1.0
                )
                info_gain += ig_sp
            else:
                target.interactions.append(SurfacePatchEdge(
                    eid=f"sp_{len(target.interactions)}",
                    pair=(f"{table_body.id}.{table_body.nuxels[0].pid}", f"{table_body.id}.{table_body.nuxels[0].pid}"),
                    pos=np.asarray(sp_pos, dtype=float),
                    radius_m=sp_r,
                    friction_belief=GaussianParam(mu_obs, 0.12 * mu_obs),
                    patch_kind="oil",
                ))
            structural_change = "spawn_surface_patch"
            summary = f"SWAP anomaly (z={z_score:.1f}): preserved global mu={ref_mu:.2f}, spawned oil patch SP mu={mu_obs:.2f}"
        else:
            rel_obs = 0.12 if slid else 0.25
            b.friction, ig_mu = _lognormal_bayes_update(b.friction, mu_obs, obs_rel_std=rel_obs, min_val=0.02, max_val=2.0)
            info_gain += ig_mu
            summary = f"calibrated friction mu={b.friction.mean:.3f} (std={b.friction.std:.3f})"

    elif probe.probe_kind == "gentle_drop":
        if not obs.hit_table:
            summary = "no table impact detected; restitution belief unchanged"
        else:
            h_drop = max(float(probe.drop_height_m), 1e-3)
            e_obs = float(np.clip(math.sqrt(max(0.0, obs.rebound_height_m) / h_drop), 0.03, 0.95))
            b.restitution, ig_e = _linear_bayes_update(b.restitution, e_obs, obs_std=0.06, min_val=0.02, max_val=0.95)
            info_gain += ig_e
            summary = f"calibrated restitution e={b.restitution.mean:.2f} (std={b.restitution.std:.2f})"

    elif probe.probe_kind == "joint_tug":
        disp_norm = float(np.linalg.norm(obs.displacement_m))
        rot_norm = float(np.linalg.norm(obs.angular_disp_rad))
        joint = _find_child_joint(target, body.id)
        if joint is None:
            parent_b = next((tb for tb in target.bodies if tb.id != body.id and tb.regime == "fixed"), target.bodies[0])
            joint = JointEdge(
                eid=f"j_{body.id}",
                pair=(f"{parent_b.id}.{parent_b.nuxels[0].pid}", f"{body.id}.{p.pid}"),
                joint_type="locked",
                axis=np.array([1.0, 0.0, 0.0]),
                anchor=np.zeros(3),
                limits=(0.0, 0.0),
                damping_belief=GaussianParam(1.0, 0.1),
                static_friction_belief=GaussianParam(1.5, 0.15),
            )
            target.interactions.append(joint)
            body.regime = "articulated"

        prev_jtype = joint.joint_type
        if disp_norm < 0.0025 and rot_norm < 0.025:
            joint.joint_type = "locked"
            joint.limits = (0.0, 0.0)
            joint.anchor = np.zeros(3)
            joint.static_friction_belief = GaussianParam(max(12.0, probe.force_magnitude_n * 1.5), 0.5)
            joint.damping_belief = GaussianParam(5.0, 0.3)
            structural_change = "joint_mode_update"
            summary = f"identified LOCKED joint (disp={disp_norm*1000:.2f} mm, rot={math.degrees(rot_norm):.2f} deg)"
        elif rot_norm >= 0.035:
            pivot, ax_snapped = _solve_hinge_pivot_3d(obs.initial_body_pos, obs.final_body_pos, obs.angular_disp_rad)
            joint.joint_type = "revolute"
            joint.axis = ax_snapped
            joint.anchor = pivot
            joint.limits = (0.0, max(1.85, float(joint.limits[1])))
            # Estimate physical hinge friction/damping from angular sweep (free swing -> low hinge torque friction!)
            sf_rev = 0.05 if rot_norm >= 0.25 else float(np.clip(0.11 - 0.24 * rot_norm, 0.04, 0.11))
            damp_rev = 0.06 if rot_norm >= 0.25 else 0.08
            joint.static_friction_belief = GaussianParam(sf_rev, 0.15 * sf_rev)
            joint.damping_belief = GaussianParam(damp_rev, 0.15 * damp_rev)
            structural_change = "joint_mode_update"
            summary = f"identified REVOLUTE hinge (rot={math.degrees(rot_norm):.1f} deg, axis={ax_snapped.tolist()})"
        else:
            ax_snapped = _snap_axis(obs.displacement_m)
            T = max(float(probe.duration_s), 0.05)
            m_est = max(body.total_mass_belief().mean, 0.1)
            f_along = max(0.2, float(np.dot(probe.force_vector_n, ax_snapped)))
            # Detect end-stop saturation (drawer slid briskly into stop -> kinematic 2*d/T^2 underestimates accel!)
            if disp_norm >= 0.14:
                sf_obs = float(np.clip(0.18 * f_along, 0.20, 1.10))
            else:
                a_slide = 2.0 * disp_norm / (T * T)
                sf_obs = float(np.clip(f_along - m_est * a_slide - 0.40 * (disp_norm / T), 0.10, 15.0))
            joint.joint_type = "prismatic"
            joint.axis = ax_snapped
            joint.anchor = np.zeros(3)
            joint.limits = (0.0, max(0.25, float(joint.limits[1])))
            if prev_jtype == "locked":
                # Do not blend invalid locked-prior friction/damping into a newly discovered linear rail!
                joint.static_friction_belief = GaussianParam(sf_obs, 0.15 * sf_obs)
                joint.damping_belief = GaussianParam(0.40, 0.06)
                ig_sf = 1.0
            else:
                joint.static_friction_belief, ig_sf = _lognormal_bayes_update(
                    joint.static_friction_belief, sf_obs, obs_rel_std=0.15, min_val=0.05, max_val=30.0
                )
                joint.damping_belief = GaussianParam(
                    min(joint.damping_belief.mean, 0.8), min(joint.damping_belief.std, 0.12 * max(joint.damping_belief.mean, 0.2))
                )
            structural_change = "joint_mode_update"
            info_gain += ig_sf
            summary = f"identified PRISMATIC slider (disp={disp_norm*1000:.1f} mm, sfric={joint.static_friction_belief.mean:.2f} N)"

    upd_ms = (time.perf_counter() - t_upd0) * 1e3
    t_ser1 = time.perf_counter()
    if not canonicalize_diff and codec in ("full_decimal", "full_decimal_anchored"):
        after_tokens = _FAST_DEC_TOKENIZER.encode_decimal_str(
            target, canonicalize=False, anchored_joints=(codec == "full_decimal_anchored")
        )
    else:
        after_tokens = encode_world_codec(target, codec=codec, canonicalize=canonicalize_diff)
    removed, added, diff_text, unified_patch = _compute_token_diff(before_tokens, after_tokens)
    ser_ms += (time.perf_counter() - t_ser1) * 1e3
    return TokenPatch(
        update_time_ms=float(upd_ms),
        serialize_time_ms=float(ser_ms),
        body_id=body.id,
        prop_class=probe.prop_class,
        channel=probe.channel,
        structural_change=structural_change,
        info_gain_nats=float(info_gain),
        removed_lines=removed,
        added_lines=added,
        diff_text=diff_text,
        unified_patch=unified_patch,
        summary=summary,
        outlier_damped=outlier_damped,
    )


__all__ = [
    "PROPERTY_TAXONOMY",
    "CHANNEL_TO_CLASS",
    "VALID_PROBE_CHANNELS",
    "FrontierItem",
    "SafeProbePlan",
    "InteractionObservation",
    "TokenPatch",
    "apply_unified_token_patch",
    "epistemic_frontier",
    "plan_safe_probe",
    "execute_probe_in_mujoco",
    "ingest_interaction",
]
