"""MuJoCo XML compilation and optional rollout verification."""

from __future__ import annotations

import copy
import math
import os
import xml.etree.ElementTree as ET

import numpy as np
from scipy.special import beta as _beta

from ..interactions import JointEdge, SurfacePatchEdge
from ..primitives import local_to_world, quat_normalize, quat_to_rotmat, rotmat_to_quat
from ..world import NuxelWorld


def _fmt(values) -> str:
    return " ".join(f"{float(value):.9g}" for value in np.asarray(values).reshape(-1))


def _quat_conjugate(quat):
    value = np.asarray(quat, dtype=float)
    return np.array([value[0], -value[1], -value[2], -value[3]])


def _quat_multiply(left, right):
    w1, x1, y1, z1 = np.asarray(left, dtype=float)
    w2, x2, y2, z2 = np.asarray(right, dtype=float)
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def _regime_rgba(regime: str) -> str:
    return {
        "fixed": "0.35 0.38 0.44 1",
        "rigid": "0.20 0.45 0.72 1",
        "elastoplastic": "0.85 0.32 0.24 1",
        "articulated": "0.88 0.58 0.14 1",
        "granular": "0.68 0.58 0.42 1",
        "fluid": "0.15 0.72 0.88 0.55",
    }.get(regime, "0.55 0.55 0.55 1")


def _geom_type(nuxel):
    e1, e2 = nuxel.eps
    ax, ay, az = nuxel.size
    if e1 < 0.4 and e2 < 0.4:
        return "box", [ax, ay, az]
    if e1 < 0.4 and e2 >= 0.7:
        return "cylinder", [0.5 * (ax + ay), az]
    return "ellipsoid", [ax, ay, az]


def geom_support_half_z(nuxel) -> float:
    """Exact vertical half-extent of the compiled MuJoCo collision primitive along world +/-Z (SO(3)-exact!)."""
    R = quat_to_rotmat(nuxel.quat)
    kind, dims = _geom_type(nuxel)
    if nuxel.is_deformed() or kind == "box":
        ax, ay, az = [float(v) for v in nuxel.size]
        return float(abs(R[2, 0]) * ax + abs(R[2, 1]) * ay + abs(R[2, 2]) * az)
    if kind == "cylinder":
        r, h = float(dims[0]), float(dims[1])
        r22 = float(np.clip(abs(R[2, 2]), 0.0, 1.0))
        return float(r22 * h + math.sqrt(max(0.0, 1.0 - r22 * r22)) * r)
    # ellipsoid (incl. sphere: exact rotation-invariant radius r!)
    ax, ay, az = [float(v) for v in dims]
    return float(math.sqrt((R[2, 0] * ax) ** 2 + (R[2, 1] * ay) ** 2 + (R[2, 2] * az) ** 2))


def contact_drop_effective_params(
    m_lo: float, k_hi: float, e_mean: float, dr_lo: float, timestep: float
) -> tuple[float, float]:
    """Return conservative (tau_eff_s, c_kv) matching `_geom_solref_and_solimp` for BOTH legacy and restitution paths."""
    eff_m = max(float(m_lo), 0.05)
    stiff = max(float(k_hi), 1000.0)
    dt = max(float(timestep), 1e-5)
    if abs(float(e_mean) - 0.1) < 1e-6:
        dr = float(np.clip(dr_lo, 0.2, 2.0))
        min_tc = (3.0 * dt) / min(dr, 1.0)
        tc = float(np.clip(1.0 / math.sqrt(stiff / eff_m), min_tc, max(0.05, min_tc)))
        tau_eff = 0.85 * tc * min(dr, 1.0)
        c_kv = 4.2 * max(1.0, dr)
        return float(tau_eff), float(c_kv)
    tau_eff = float(np.clip(1.0 / math.sqrt(stiff / eff_m), 3.0 * dt, 0.010))
    return tau_eff, 3.8


def _body_joint(world, body):
    """Return the unique JointEdge where `body` is strictly the child endpoint (DAG parent -> child)."""
    matches = [
        interaction
        for interaction in world.interactions
        if isinstance(interaction, JointEdge) and interaction.pair[1].split(".", 1)[0] == body.id
    ]
    if len(matches) > 1:
        raise ValueError(
            f"body {body.id!r} has multiple parent JointEdges ({[m.eid for m in matches]}); "
            f"kinematic tree requires at most one parent joint per child body"
        )
    return matches[0] if matches else None


def _geom_solref_and_solimp(body, nuxel, timestep: float) -> tuple[str, str | None]:
    """Compute MuJoCo contact solref/solimp driven strictly by physical means (never epistemic std)."""
    stiffness = max(nuxel.belief.stiffness_npm.mean, 1.0)
    e_mean = float(nuxel.belief.restitution.mean)
    if abs(e_mean - 0.1) < 1e-6:
        # Legacy positive-solref contact model with MuJoCo-stable natural timeconst floor (tc * min(dr,1) >= 3*dt)
        eff_mass = max(nuxel.belief.mass_kg.mean, 0.05)
        damping = float(np.clip(nuxel.belief.damping_ratio.mean, 0.2, 2.0))
        mu_n = max(0.0, float(nuxel.belief.friction.mean))
        if mu_n < 0.02:
            # Smooth overdamped normal contact keeps zero/ultra-low-friction settling & pinching rock-stable
            damping = max(damping, 1.2)
            min_tc = max(0.015, (4.0 * timestep) / min(damping, 1.0))
        else:
            min_tc = (3.0 * timestep) / min(damping, 1.0)
        timeconst = float(np.clip(1.0 / np.sqrt(stiffness / eff_mass), min_tc, max(0.05, min_tc)))
        return f"{timeconst:.6g} {damping:.6g}", None
    e = float(np.clip(e_mean, 0.0, 0.95))
    if e <= 0.08:
        zeta = 1.6
    else:
        log_term = -math.log(e) / math.pi
        zeta = float(np.clip(log_term / math.sqrt(1.0 + log_term * log_term), 0.015, 1.6))
    eff_mass = max(body.total_mass_belief().mean, nuxel.belief.mass_kg.mean, 0.05)
    tau_n = float(np.clip(1.0 / np.sqrt(stiffness / eff_mass), 3.0 * timestep, 0.010))
    k_eff = 1.0 / (tau_n * tau_n)
    b_eff = 2.0 * zeta / tau_n
    return f"{-k_eff:.6g} {-b_eff:.6g}", "0.99 0.99 0.001 0.5 2"


def _rotmat_z(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


def _rotmat_y(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=float)


def _barr_segment_rotmat(nuxel, zm: float) -> np.ndarray:
    """Exact Barr parallel-transported local cross-section frame (preserves X/Y axes without 90 deg swap!)."""
    kb, alpha = float(nuxel.bend[0]), float(nuxel.bend[1])
    if abs(kb) < 1e-6:
        return np.eye(3, dtype=float)
    theta = kb * float(zm)
    return _rotmat_z(alpha) @ _rotmat_y(theta) @ _rotmat_z(-alpha)


def _find_concentric_open_cavity(body, solid):
    """Return subtractive cavity nuxel carving a strictly aligned, concentric open-top vessel in `solid`, or None."""
    R_s = quat_to_rotmat(solid.quat)
    ax, ay, az = [float(v) for v in solid.size]
    for p in body.nuxels:
        if p.sign >= 0:
            continue
        if p.parent_pid is not None and p.parent_pid != solid.pid:
            continue
        R_c = quat_to_rotmat(p.quat)
        # Verify cavity Z-axis aligns with outer vessel Z-axis (never mis-open rotated side holes!)
        if abs(float(np.dot(R_s[:, 2], R_c[:, 2]))) < 0.98:
            continue
        rel = R_s.T @ (np.asarray(p.pos, dtype=float) - np.asarray(solid.pos, dtype=float))
        cx, cy, cz = [float(v) for v in p.size]
        # Strictly concentric horizontally, genuinely penetrates interior, and breaks through the top (+Z) with solid bottom
        if math.hypot(rel[0], rel[1]) <= 0.08 * min(ax, ay):
            if cx < ax - 1e-4 and cy < ay - 1e-4:
                cav_z_min = rel[2] - cz
                cav_z_max = rel[2] + cz
                if cav_z_max >= az - 1e-4 and (-az + 1e-4) < cav_z_min < (az - 0.005):
                    return p, rel, cav_z_min
    return None


def _emit_geom(node, name: str, kind: str, pos, quat, size, rgba: str, friction: str,
               solref: str, solimp: str | None, dynamic: bool, condim: str | None = None) -> None:
    attrs = {
        "name": name,
        "type": kind,
        "pos": _fmt(pos),
        "quat": _fmt(quat),
        "size": _fmt(size),
        "rgba": rgba,
        "friction": friction,
        "solref": solref,
    }
    if condim is not None:
        attrs["condim"] = condim
    if solimp is not None:
        attrs["solimp"] = solimp
    if dynamic:
        attrs["priority"] = "1"
    ET.SubElement(node, "geom", **attrs)


def _emit_nuxel_geoms(
    node,
    body,
    nuxel,
    origin: np.ndarray,
    frame_quat: np.ndarray,
    R_body: np.ndarray,
    dynamic: bool,
    timestep: float,
    hollow_collision: str = "walls",
    geom_map: dict[tuple[str, str], list[str]] | None = None,
    alloc_geom_name=None,
) -> None:
    """Emit analytic MuJoCo geom(s) for one solid nuxel: standard, true-hollow thin walls, or Barr-deformed."""
    rgba = _regime_rgba(body.regime)
    mu_val = max(0.0, float(nuxel.belief.friction.mean))
    if mu_val <= 1e-4:
        # Pure normal contact prevents MuJoCo singular elliptic friction-cone instability at zero friction!
        condim_n: str | None = "1"
        friction = "1e-6 1e-6 1e-6"
    else:
        condim_n = None
        friction = f"{mu_val:.9g} {min(0.005, 0.05 * mu_val):.9g} {min(0.0001, 0.01 * mu_val):.9g}"
    solref, solimp = _geom_solref_and_solimp(body, nuxel, timestep)
    R_n = quat_to_rotmat(nuxel.quat)
    p_n = np.asarray(nuxel.pos, dtype=float)
    alloc_fn = alloc_geom_name if alloc_geom_name is not None else (lambda base, primary=False: base)

    def _to_body_pose(local_p: np.ndarray, local_R: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        w_pos = p_n + R_n @ local_p
        w_q = quat_normalize(rotmat_to_quat(R_n @ local_R))
        if dynamic:
            b_pos = R_body.T @ (w_pos - origin)
            b_q = quat_normalize(_quat_multiply(_quat_conjugate(frame_quat), w_q))
            return b_pos, b_q
        return w_pos, w_q

    # 1. True open-cavity hollow vessel -> 1 analytic bottom slab + N thin analytic wall slabs
    if hollow_collision == "walls" and abs(float(nuxel.bend[0])) < 1e-4:
        cav_hit = _find_concentric_open_cavity(body, nuxel)
        if cav_hit is not None:
            cav, _rel, cav_z_min = cav_hit
            ax, ay, az = [float(v) for v in nuxel.size]
            kx, ky = float(nuxel.taper[0]), float(nuxel.taper[1])
            hz_bot = max(0.0015, 0.5 * (cav_z_min + az))
            z_bot = -az + hz_bot
            zn_bot = float(np.clip(z_bot / max(az, 1e-9), -1.0, 1.0))
            rx_bot = max(0.002, ax * max(0.05, 1.0 + kx * zn_bot))
            ry_bot = max(0.002, ay * max(0.05, 1.0 + ky * zn_bot))
            is_circ = float(nuxel.eps[1]) >= 0.7
            b_pos, b_q = _to_body_pose(np.array([0.0, 0.0, z_bot]), np.eye(3))
            g_bot = alloc_fn(f"{body.id}_{nuxel.pid}", True)
            if is_circ:
                _emit_geom(node, g_bot, "cylinder", b_pos, b_q,
                           [0.5 * (rx_bot + ry_bot), hz_bot], rgba, friction, solref, solimp, dynamic, condim=condim_n)
            else:
                _emit_geom(node, g_bot, "box", b_pos, b_q,
                           [rx_bot, ry_bot, hz_bot], rgba, friction, solref, solimp, dynamic, condim=condim_n)

            hz_wall = max(0.002, 0.5 * (az - cav_z_min))
            z_wall = cav_z_min + hz_wall
            zn_w = float(np.clip(z_wall / max(az, 1e-9), -1.0, 1.0))
            zn_cav = float(np.clip((z_wall - float(_rel[2])) / max(float(cav.size[2]), 1e-9), -1.0, 1.0))
            rx_out = max(0.003, ax * max(0.05, 1.0 + kx * zn_w))
            ry_out = max(0.003, ay * max(0.05, 1.0 + ky * zn_w))
            rx_in = min(rx_out - 0.002, float(cav.size[0]) * max(0.05, 1.0 + float(cav.taper[0]) * zn_cav))
            ry_in = min(ry_out - 0.002, float(cav.size[1]) * max(0.05, 1.0 + float(cav.taper[1]) * zn_cav))
            wall_names: list[str] = []
            if is_circ:
                n_walls = 8
                r_out = 0.5 * (rx_out + ry_out)
                r_in = max(0.002, 0.5 * (rx_in + ry_in))
                t_half = max(0.0015, 0.5 * (r_out - r_in))
                r_mid = r_in + t_half
                w_half = max(t_half, r_out * math.tan(math.pi / n_walls) * 1.02)
                dr_dz = 0.5 * (kx * ax + ky * ay) / max(az, 1e-9)
                tilt = math.atan(dr_dz) if abs(dr_dz) > 1e-4 else 0.0
                hz_slab = hz_wall / max(math.cos(tilt), 0.5)
                for k in range(n_walls):
                    phi = 2.0 * math.pi * k / n_walls
                    loc_p = np.array([r_mid * math.cos(phi), r_mid * math.sin(phi), z_wall], dtype=float)
                    loc_R = _rotmat_z(phi) @ _rotmat_y(tilt)
                    wp, wq = _to_body_pose(loc_p, loc_R)
                    wname = alloc_fn(f"{body.id}_{nuxel.pid}__nuxel_hw{k}", False)
                    wall_names.append(wname)
                    _emit_geom(node, wname, "box", wp, wq,
                               [t_half, w_half, hz_slab], rgba, friction, solref, solimp, dynamic, condim=condim_n)
            else:
                tx = max(0.0015, 0.5 * (rx_out - rx_in))
                ty = max(0.0015, 0.5 * (ry_out - ry_in))
                wall_specs = [
                    (np.array([rx_in + tx, 0.0, z_wall]), [tx, ry_out, hz_wall]),
                    (np.array([-(rx_in + tx), 0.0, z_wall]), [tx, ry_out, hz_wall]),
                    (np.array([0.0, ry_in + ty, z_wall]), [rx_out, ty, hz_wall]),
                    (np.array([0.0, -(ry_in + ty), z_wall]), [rx_out, ty, hz_wall]),
                ]
                for k, (loc_p, sz) in enumerate(wall_specs):
                    wp, wq = _to_body_pose(loc_p, np.eye(3))
                    wname = alloc_fn(f"{body.id}_{nuxel.pid}__nuxel_hw{k}", False)
                    wall_names.append(wname)
                    _emit_geom(node, wname, "box", wp, wq,
                               sz, rgba, friction, solref, solimp, dynamic, condim=condim_n)
            if geom_map is not None:
                geom_map[(body.id, nuxel.pid)] = wall_names
            return

    # 2. Barr-deformed solid (tapered cone/funnel or bent C-handle/hook) -> 5-segment analytic spine
    if nuxel.is_deformed():
        ax, ay, az = [float(v) for v in nuxel.size]
        kx, ky = float(nuxel.taper[0]), float(nuxel.taper[1])
        is_circ = float(nuxel.eps[1]) >= 0.7
        n_seg = 5
        z_edges = np.linspace(-az, az, n_seg + 1)
        seg_names: list[str] = []
        for k in range(n_seg):
            z0, z1 = float(z_edges[k]), float(z_edges[k + 1])
            zm = 0.5 * (z0 + z1)
            p_lo = nuxel.deform_forward_local(np.array([0.0, 0.0, z0]))
            p_hi = nuxel.deform_forward_local(np.array([0.0, 0.0, z1]))
            loc_p = 0.5 * (p_lo + p_hi)
            seg_vec = p_hi - p_lo
            seg_half = max(0.0015, 0.5 * float(np.linalg.norm(seg_vec)))
            loc_R = _barr_segment_rotmat(nuxel, zm)
            zn = float(np.clip(zm / max(az, 1e-9), -1.0, 1.0))
            rx_k = max(0.0015, ax * max(0.05, 1.0 + kx * zn))
            ry_k = max(0.0015, ay * max(0.05, 1.0 + ky * zn))
            wp, wq = _to_body_pose(loc_p, loc_R)
            gname = alloc_fn(f"{body.id}_{nuxel.pid}", True) if k == 0 else alloc_fn(f"{body.id}_{nuxel.pid}_s{k}", False)
            seg_names.append(gname)
            if is_circ:
                _emit_geom(node, gname, "cylinder", wp, wq, [0.5 * (rx_k + ry_k), seg_half],
                           rgba, friction, solref, solimp, dynamic, condim=condim_n)
            else:
                _emit_geom(node, gname, "box", wp, wq, [rx_k, ry_k, seg_half],
                           rgba, friction, solref, solimp, dynamic, condim=condim_n)
        if geom_map is not None:
            geom_map[(body.id, nuxel.pid)] = seg_names
        return

    # 3. Standard undeformed analytic primitive (100% identical to v1.0)
    kind, size = _geom_type(nuxel)
    if dynamic:
        geom_pos = R_body.T @ (p_n - origin)
        geom_quat = quat_normalize(_quat_multiply(_quat_conjugate(frame_quat), nuxel.quat))
    else:
        geom_pos = nuxel.pos
        geom_quat = nuxel.quat
    g_prim = alloc_fn(f"{body.id}_{nuxel.pid}", True)
    _emit_geom(node, g_prim, kind, geom_pos, geom_quat, size,
               rgba, friction, solref, solimp, dynamic, condim=condim_n)
    if geom_map is not None:
        geom_map[(body.id, nuxel.pid)] = [g_prim]


def _body_frame_quat(body) -> np.ndarray:
    """Canonical body reference frame quaternion (first solid nuxel, fallback to first nuxel)."""
    solids = [p for p in body.nuxels if p.sign >= 0]
    ref = solids[0] if solids else body.nuxels[0]
    return quat_normalize(np.asarray(ref.quat, dtype=float))


def _carved_cavity_stats(solids, cav, grid_n: int = 10) -> tuple[float, np.ndarray, np.ndarray]:
    """Return (volume, centroid, inertia_about_centroid) of cav strictly intersected with solids."""
    ax, ay, az = np.asarray(cav.size, dtype=float)
    lin = np.linspace(-1.0 + 1.0 / grid_n, 1.0 - 1.0 / grid_n, grid_n)
    gx, gy, gz = np.meshgrid(lin * ax, lin * ay, lin * az, indexing="ij")
    p0_loc = np.column_stack((gx.ravel(), gy.ravel(), gz.ravel()))
    d0, _, _ = cav._sdf_undeformed_local(p0_loc)
    in_cav = d0 <= 0.0
    if not np.any(in_cav):
        return 0.0, np.asarray(cav.pos, dtype=float), np.zeros((3, 3), dtype=float)
    p0_in = p0_loc[in_cav]
    kx, ky = float(cav.taper[0]), float(cav.taper[1])
    z_norm = np.clip(p0_in[:, 2] / max(az, 1e-9), -1.0, 1.0)
    sx = np.maximum(0.05, 1.0 + kx * z_norm)
    sy = np.maximum(0.05, 1.0 + ky * z_norm)
    det_j = sx * sy
    if cav.is_deformed():
        pts_loc = cav.deform_forward_local(p0_in)
        kb, alpha = float(cav.bend[0]), float(cav.bend[1])
        if abs(kb) > 1e-9:
            u1 = math.cos(alpha) * (p0_in[:, 0] * sx) + math.sin(alpha) * (p0_in[:, 1] * sy)
            det_j = det_j * np.maximum(0.01, 1.0 - kb * u1)
    else:
        pts_loc = p0_in
    pts_world = local_to_world(pts_loc, cav.pos, cav.quat)
    solid_d = np.min(np.stack([s.sdf(pts_world) for s in solids], axis=0), axis=0)
    mask = solid_d <= 0.0
    pts_in = pts_world[mask]
    if len(pts_in) == 0:
        return 0.0, np.asarray(cav.pos, dtype=float), np.zeros((3, 3), dtype=float)
    cell_vol = (2.0 * ax / grid_n) * (2.0 * ay / grid_n) * (2.0 * az / grid_n)
    w = cell_vol * det_j[mask]
    vol = float(np.sum(w))
    centroid = np.average(pts_in, axis=0, weights=w)
    rel = pts_in - centroid
    r2 = np.sum(rel * rel, axis=1)
    I_unit = float(np.sum(w * r2)) * np.eye(3) - (rel.T * w) @ rel
    return vol, centroid, I_unit


def _net_com_world(body):
    """Heterogeneous-mass net center of mass accounting for Barr deformations and CSG cavities."""
    solids = [p for p in body.nuxels if p.sign >= 0]
    cavs = [p for p in body.nuxels if p.sign < 0]
    if not solids or not cavs:
        return np.asarray(body.com_world(), dtype=float)
    raw_masses = [max(float(p.belief.mass_kg.mean), 0.0) for p in solids]
    sum_m = sum(raw_masses)
    if sum_m <= 1e-9:
        raw_masses = [max(p.volume_estimate(), 1e-9) for p in solids]
        sum_m = sum(raw_masses)
    weighted = np.zeros(3, dtype=float)
    tot_m_eff = 0.0
    for p, m_i in zip(solids, raw_masses):
        v_p = max(p.volume_estimate(), 1e-12)
        c_p = np.asarray(p.centroid_world(), dtype=float)
        p_cavs = [c for c in cavs if c.parent_pid in (None, p.pid)]
        neg_v = 0.0
        neg_vc = np.zeros(3, dtype=float)
        for cav in p_cavs:
            cv, cc, _ = _carved_cavity_stats([p], cav)
            neg_v += cv
            neg_vc = neg_vc + cv * cc
        net_v = v_p - neg_v
        if net_v > 0.05 * v_p:
            c_net = (v_p * c_p - neg_vc) / net_v
        else:
            c_net = c_p
        weighted = weighted + m_i * c_net
        tot_m_eff += m_i
    return weighted / max(tot_m_eff, 1e-12)


def _superquadric_second_moment_factors(e1: float, e2: float) -> tuple[float, float]:
    """Exact Barr/Dirichlet dimensionless second-moment factors (k_xy, k_z) for superquadrics.

    Limits:
      - Box (e1->0, e2->0): k_xy = 1/3, k_z = 1/3
      - Cylinder (e1->0, e2=1): k_xy = 1/4 (=> I_z = 0.5 m r^2), k_z = 1/3
      - Ellipsoid (e1=1, e2=1): k_xy = 1/5, k_z = 1/5
    """
    a1 = max(float(e1), 1e-4)
    a2 = max(float(e2), 1e-4)
    k_xy = (
        0.6
        * float(_beta(1.5 * a2, 0.5 * a2) / _beta(0.5 * a2, 0.5 * a2))
        * float(_beta(2.0 * a1, 0.5 * a1) / _beta(a1, 0.5 * a1))
    )
    k_z = 0.6 * float(_beta(a1, 1.5 * a1) / _beta(a1, 0.5 * a1))
    return k_xy, k_z


def _inertia(body, mass) -> tuple[list[float], np.ndarray]:
    """Exact principal inertia (diaginertia, inertial_quat) respecting per-nuxel heterogeneous mass & CSG cavities."""
    solids = [p for p in body.nuxels if p.sign >= 0]
    if not solids:
        return [max(1e-6, mass * 1e-3)] * 3, np.array([1.0, 0.0, 0.0, 0.0])
    com = _net_com_world(body)
    cavs = [p for p in body.nuxels if p.sign < 0]
    pos_vol = sum(p.volume_estimate() for p in solids)
    raw_masses = [max(float(p.belief.mass_kg.mean), 0.0) for p in solids]
    sum_raw = sum(raw_masses)
    if sum_raw > 1e-9:
        scale_m = max(float(mass), 1e-9) / sum_raw
        solid_masses = [m * scale_m for m in raw_masses]
    else:
        density_fb = max(float(mass), 1e-9) / max(pos_vol, 1e-12)
        solid_masses = [density_fb * p.volume_estimate() for p in solids]

    I_total = np.zeros((3, 3), dtype=float)
    for p, m_i in zip(solids, solid_masses):
        v_p = max(p.volume_estimate(), 1e-12)
        p_cavs = [c for c in cavs if c.parent_pid in (None, p.pid)] if cavs else []
        p_cav_stats = [_carved_cavity_stats([p], c) for c in p_cavs] if p_cavs else []
        neg_v = sum(item[0] for item in p_cav_stats)
        net_v = max(v_p - neg_v, 0.05 * v_p, 1e-12)
        rho_i = m_i / net_v if p_cav_stats else (m_i / v_p)
        m_full_i = rho_i * v_p

        R = quat_to_rotmat(p.quat)
        if p.is_deformed():
            v_def, c_loc, I_u = p.deformed_moments_local(grid_n=10)
            I_loc = (m_full_i / max(v_def, 1e-12)) * I_u
            r = local_to_world(c_loc, p.pos, p.quat) - com
        else:
            ax, ay, az = np.asarray(p.size, dtype=float)
            k_xy, k_z = _superquadric_second_moment_factors(p.eps[0], p.eps[1])
            I_loc = np.diag([
                m_full_i * (k_xy * ay * ay + k_z * az * az),
                m_full_i * (k_xy * ax * ax + k_z * az * az),
                m_full_i * (k_xy * (ax * ax + ay * ay)),
            ])
            r = np.asarray(p.pos, dtype=float) - com
        I_total += R @ I_loc @ R.T + m_full_i * (float(np.dot(r, r)) * np.eye(3) - np.outer(r, r))

        for cv, cc, I_unit in p_cav_stats:
            if cv <= 0.0:
                continue
            m_c = rho_i * cv
            rc = cc - com
            I_total -= rho_i * I_unit + m_c * (float(np.dot(rc, rc)) * np.eye(3) - np.outer(rc, rc))

    frame_rot = quat_to_rotmat(_body_frame_quat(body))
    I_body = frame_rot.T @ I_total @ frame_rot
    I_body = 0.5 * (I_body + I_body.T)
    eigvals, eigvecs = np.linalg.eigh(I_body)
    if np.linalg.det(eigvecs) < 0.0:
        eigvecs[:, 2] *= -1.0
    inertial_quat = quat_normalize(rotmat_to_quat(eigvecs))
    floor = max(1e-6, float(mass) * 1e-5)
    ix, iy, iz = [float(max(v, floor)) for v in eigvals]
    # Enforce exact rigid-body triangle inequality (I_a + I_b >= I_c) required by MuJoCo
    total_i = ix + iy + iz
    max_i = max(ix, iy, iz)
    if 2.0 * max_i > total_i:
        bump = 0.55 * (2.0 * max_i - total_i) + 1e-8
        if ix == max_i:
            iy += bump
            iz += bump
        elif iy == max_i:
            ix += bump
            iz += bump
        else:
            ix += bump
            iy += bump
    return [ix, iy, iz], inertial_quat


def compile_to_mujoco_xml(
    world: NuxelWorld,
    timestep: float = 0.002,
    include_floor: bool = False,
    hollow_collision: str = "walls",
    geom_map: dict[tuple[str, str], list[str]] | None = None,
) -> str:
    """Compile a NuxIR world into a self-contained MuJoCo XML string.

    v2.0 upgrades (100% backward compatible):
      - `hollow_collision="walls"` (default): compiles open-top CSG hollow vessels as 1 bottom slab +
        4/8 thin analytic wall slabs so marbles/objects can genuinely drop inside and rim grasps work.
      - Supports Barr-deformed (`taper`/`bend`) primitives via compact analytic spine segments.
      - Supports multi-hop nested dynamic parent-child articulated chains, offset hinge pivots, `locked` joints,
        per-nuxel restitution `e` contact bounce, and localized `SurfacePatchEdge` (`SWAP`) friction patches.
    """
    root = ET.Element("mujoco", model="nuxel")
    ET.SubElement(root, "compiler", balanceinertia="true", angle="radian")
    ET.SubElement(root, "option", gravity=_fmt(world.field.gravity_mps2),
                  timestep=f"{float(timestep):.9g}", integrator="implicitfast", cone="elliptic")
    asset = ET.SubElement(root, "asset")
    ET.SubElement(asset, "texture", name="sky", type="skybox", builtin="gradient",
                  rgb1="0.35 0.55 0.80", rgb2="0.05 0.08 0.15", width="512", height="512")
    ET.SubElement(asset, "texture", name="checker", type="2d", builtin="checker",
                  rgb1="0.15 0.15 0.15", rgb2="0.25 0.25 0.25", width="512", height="512")
    ET.SubElement(asset, "material", name="floor_mat", texture="checker", texrepeat="8 8",
                  reflectance="0.1")
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", offwidth="640", offheight="480")
    worldbody = ET.SubElement(root, "worldbody")
    ET.SubElement(worldbody, "light", pos="0.5 -1.0 2.5", dir="-0.2 0.4 -1")
    ET.SubElement(worldbody, "camera", name="main_cam", pos="0.75 -0.75 0.55",
                  xyaxes="0.707 0.707 0 -0.35 0.35 0.87")
    if include_floor:
        ET.SubElement(worldbody, "geom", name="floor", type="plane", pos="0 0 0",
                      size="10 10 0.1", material="floor_mat", friction="0.8 0.005 0.0001")

    fluid_mass = {}
    for body in world.bodies:
        if body.regime == "fluid" and body.container_id:
            fluid_mass[body.container_id] = fluid_mass.get(body.container_id, 0.0) + body.total_mass_belief().mean

    active_bodies = [
        b for b in world.bodies
        if not (b.regime == "fluid" and b.container_id) and b.nuxels
    ]
    body_by_id = {b.id: b for b in active_bodies}
    # Validate ALL JointEdges across ALL bodies: enforce tree parent uniqueness & strict DAG (no cycles!)
    all_parent_map: dict[str, str] = {}
    for edge in world.interactions:
        if not isinstance(edge, JointEdge):
            continue
        pa_id = edge.pair[0].split(".", 1)[0]
        pb_id = edge.pair[1].split(".", 1)[0]
        if pa_id == pb_id:
            raise ValueError(f"JointEdge {edge.eid!r} cannot connect body {pa_id!r} to itself")
        if pb_id in all_parent_map:
            raise ValueError(f"body {pb_id!r} has multiple parent JointEdges; kinematic tree requires <=1 parent")
        all_parent_map[pb_id] = pa_id
    for node_id in all_parent_map:
        seen = {node_id}
        cur = all_parent_map[node_id]
        while cur in all_parent_map:
            if cur in seen:
                raise ValueError(f"cyclic JointEdge kinematic graph involving bodies: {sorted(seen)}")
            seen.add(cur)
            cur = all_parent_map[cur]

    body_joints: dict[str, JointEdge | None] = {
        b.id: (_body_joint(world, b) if b.regime == "articulated" else None)
        for b in active_bodies
    }
    # Determine kinematic parent for dynamic articulated bodies so multi-hop chains nest properly
    dyn_parent: dict[str, str | None] = {}
    for b in active_bodies:
        j = body_joints[b.id]
        if b.regime != "fixed" and j is not None:
            pa_id = j.pair[0].split(".", 1)[0]
            pb_id = j.pair[1].split(".", 1)[0]
            other_id = pa_id if pb_id == b.id else pb_id
            if other_id in body_by_id and body_by_id[other_id].regime != "fixed":
                dyn_parent[b.id] = other_id
            else:
                dyn_parent[b.id] = None
        else:
            dyn_parent[b.id] = None

    # Topological order so dynamic parent XML nodes are emitted before their nested child bodies
    ordered: list = []
    emitted: set[str] = set()
    remaining = list(active_bodies)
    while remaining:
        progressed = False
        nxt_rem = []
        for b in remaining:
            pid = dyn_parent.get(b.id)
            if pid is None or pid in emitted:
                ordered.append(b)
                emitted.add(b.id)
                progressed = True
            else:
                nxt_rem.append(b)
        if not progressed:
            cycle_ids = [b.id for b in nxt_rem]
            raise ValueError(f"cyclic JointEdge kinematic graph involving bodies: {cycle_ids}")
        remaining = nxt_rem

    xml_nodes: dict[str, ET.Element] = {}
    body_origins: dict[str, np.ndarray] = {}
    body_quats: dict[str, np.ndarray] = {}
    reserved_primary_names = {
        f"{b.id}_{nx.pid}" for b in ordered for nx in b.nuxels if nx.sign >= 0
    }
    used_geom_names: set[str] = set()

    def _alloc_geom_name(base: str, primary: bool = False) -> str:
        if primary:
            cand = base
        else:
            cand = base if (base not in reserved_primary_names and base not in used_geom_names) else f"{base}__u0"
        if cand in used_geom_names or ((not primary) and cand in reserved_primary_names):
            idx = 0
            while True:
                cand = f"{base}__u{idx}"
                if cand not in used_geom_names and (primary or cand not in reserved_primary_names):
                    break
                idx += 1
        used_geom_names.add(cand)
        return cand

    for body in ordered:
        seen_pids: set[str] = set()
        for nx in body.nuxels:
            if nx.pid in seen_pids:
                raise ValueError(f"Duplicate nuxel pid {nx.pid!r} inside body {body.id!r}")
            seen_pids.add(nx.pid)
        origin = _net_com_world(body)
        dynamic = body.regime != "fixed"
        joint = body_joints[body.id]
        if dynamic:
            frame_quat = _body_frame_quat(body)
            R_body = quat_to_rotmat(frame_quat)
            pid = dyn_parent.get(body.id)
            if pid is not None and pid in xml_nodes:
                parent_node = xml_nodes[pid]
                p_orig = body_origins[pid]
                p_quat = body_quats[pid]
                R_p = quat_to_rotmat(p_quat)
                rel_pos = R_p.T @ (origin - p_orig)
                rel_quat = quat_normalize(_quat_multiply(_quat_conjugate(p_quat), frame_quat))
                node = ET.SubElement(parent_node, "body", name=body.id, pos=_fmt(rel_pos), quat=_fmt(rel_quat))
            else:
                node = ET.SubElement(worldbody, "body", name=body.id, pos=_fmt(origin), quat=_fmt(frame_quat))
            mass = body.total_mass_belief().mean + fluid_mass.get(body.id, 0.0)
            diag_inertia, inertial_quat = _inertia(body, mass)
            ET.SubElement(node, "inertial", pos="0 0 0", quat=_fmt(inertial_quat), mass=f"{mass:.9g}",
                          diaginertia=_fmt(diag_inertia))
            if joint is not None:
                if joint.joint_type == "locked":
                    # True 0-DoF welded child body (no <joint>/<freejoint>): exact 0.000 m drift under any force!
                    pass
                else:
                    axis_world = np.asarray(joint.axis, dtype=float)
                    axis_norm = float(np.linalg.norm(axis_world))
                    axis_world = axis_world / axis_norm if axis_norm > 1e-12 else np.array([1.0, 0.0, 0.0])
                    axis_local = R_body.T @ axis_world
                    jtype = "slide" if joint.joint_type == "prismatic" else "hinge"
                    j_attrs = {
                        "name": joint.eid,
                        "type": jtype,
                        "axis": _fmt(axis_local),
                        "limited": "true",
                        "range": _fmt(joint.limits),
                        "damping": f"{joint.damping_belief.mean:.9g}",
                        "frictionloss": f"{joint.static_friction_belief.mean:.9g}",
                    }
                    if jtype == "hinge" and float(np.linalg.norm(joint.anchor)) > 1e-9:
                        j_attrs["pos"] = _fmt(R_body.T @ (np.asarray(joint.anchor, dtype=float) - origin))
                    ET.SubElement(node, "joint", **j_attrs)
            else:
                ET.SubElement(node, "freejoint", name=f"fj_{body.id}")
        else:
            node = worldbody
            frame_quat = np.array([1.0, 0.0, 0.0, 0.0])
            R_body = np.eye(3, dtype=float)
        xml_nodes[body.id] = node
        body_origins[body.id] = origin
        body_quats[body.id] = frame_quat
        for nuxel in body.nuxels:
            if nuxel.sign < 0:
                # Subtractive CSG cavities carve inertial void & thin walls above; never emit solid cavity geoms
                continue
            _emit_nuxel_geoms(
                node, body, nuxel, origin, frame_quat, R_body, dynamic, timestep,
                hollow_collision=hollow_collision,
                geom_map=geom_map,
                alloc_geom_name=_alloc_geom_name,
            )

    # Emit localized SurfacePatchEdge (Class IV SWAP oil/ice/grip patches) as high-priority contact pads
    for idx_sp, edge in enumerate(world.interactions):
        if not isinstance(edge, SurfacePatchEdge):
            continue
        host_id = edge.pair[0].split(".", 1)[0]
        host_body = body_by_id.get(host_id)
        host_node = xml_nodes.get(host_id, worldbody)
        pad_h = 0.0004
        w_pos = np.asarray(edge.pos, dtype=float) + np.array([0.0, 0.0, pad_h])
        if host_body is not None and host_body.regime != "fixed":
            R_h = quat_to_rotmat(body_quats[host_id])
            loc_p = R_h.T @ (w_pos - body_origins[host_id])
            loc_q = _quat_conjugate(body_quats[host_id])
        else:
            loc_p = w_pos
            loc_q = np.array([1.0, 0.0, 0.0, 0.0])
        mu_sp_val = max(0.0, float(edge.friction_belief.mean))
        rgba_sp = "0.10 0.14 0.22 0.65" if mu_sp_val < 0.25 else "0.75 0.55 0.15 0.55"
        sp_attrs = {
            "name": f"sp_{idx_sp}_{edge.eid}",
            "type": "cylinder",
            "pos": _fmt(loc_p),
            "quat": _fmt(loc_q),
            "size": f"{edge.radius_m:.6g} {pad_h:.6g}",
            "rgba": rgba_sp,
            "solref": f"{max(0.015, 4.0 * float(timestep)):.6g} 1.2",
            "priority": "2",
        }
        if mu_sp_val <= 1e-4:
            # Pure normal contact prevents MuJoCo singular elliptic friction-cone explosion at zero friction!
            sp_attrs["condim"] = "1"
            sp_attrs["friction"] = "1e-6 1e-6 1e-6"
        else:
            # Scale torsional & rolling friction proportionally so MuJoCo's elliptic cone stays well-conditioned!
            sp_attrs["friction"] = (
                f"{mu_sp_val:.9g} {min(0.002, 0.05 * mu_sp_val):.9g} {min(0.0001, 0.01 * mu_sp_val):.9g}"
            )
        ET.SubElement(host_node, "geom", **sp_attrs)
    return ET.tostring(root, encoding="unicode")


class MuJoCoVerifier:
    """Run a real MuJoCo rollout when the optional dependency is available."""

    def verify_rollout(
        self,
        world: NuxelWorld,
        applied_forces: dict[str, np.ndarray] | None = None,
        duration_s: float = 0.5,
        timestep: float = 0.002,
        render_path: str | None = None,
        width: int = 320,
        height: int = 240,
        include_floor: bool = False,
    ) -> dict:
        try:
            import mujoco
        except ImportError as exc:
            raise ImportError("MuJoCo verification requires the optional 'mujoco' package") from exc
        xml = compile_to_mujoco_xml(world, timestep, include_floor)
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        forces = applied_forces or {}
        names = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i): i
                 for i in range(model.nbody)}
        unknown_bodies = [bid for bid in forces if bid not in names]
        if unknown_bodies:
            raise KeyError(f"applied_forces references unknown MuJoCo body IDs: {unknown_bodies}")

        # Initialize body linear/angular velocities from Nuxel states
        for body in world.bodies:
            if body.regime == "fixed" or body.id not in names or not body.nuxels:
                continue
            bid = names[body.id]
            jnum = int(model.body_jntnum[bid])
            if jnum <= 0:
                continue
            solids = [p for p in body.nuxels if p.sign >= 0]
            ref_p = solids[0] if solids else body.nuxels[0]
            jadr = int(model.body_jntadr[bid])
            dofadr = int(model.jnt_dofadr[jadr])
            jtype = int(model.jnt_type[jadr])
            if jtype == mujoco.mjtJoint.mjJNT_FREE:
                data.qvel[dofadr:dofadr + 3] = np.asarray(ref_p.lin_vel, dtype=float)
                R_body = quat_to_rotmat(_body_frame_quat(body))
                data.qvel[dofadr + 3:dofadr + 6] = R_body.T @ np.asarray(ref_p.ang_vel, dtype=float)
            elif jtype == mujoco.mjtJoint.mjJNT_SLIDE:
                R_body = quat_to_rotmat(_body_frame_quat(body))
                ax_world = R_body @ np.asarray(model.jnt_axis[jadr], dtype=float)
                data.qvel[dofadr] = float(np.dot(ref_p.lin_vel, ax_world))
            elif jtype == mujoco.mjtJoint.mjJNT_HINGE:
                R_body = quat_to_rotmat(_body_frame_quat(body))
                ax_world = R_body @ np.asarray(model.jnt_axis[jadr], dtype=float)
                data.qvel[dofadr] = float(np.dot(ref_p.ang_vel, ax_world))
        mujoco.mj_forward(model, data)
        initial_poses = {
            body.id: {"pos": data.xpos[names[body.id]].tolist(), "quat": data.xquat[names[body.id]].tolist()}
            for body in world.bodies
            if body.id in names
        }

        max_force = 0.0
        max_penetration = 0.0
        crush_events, tipping_events = [], []
        crush_details: list[dict] = []
        all_finite = True
        initial_z = {
            body.id: quat_to_rotmat(_body_frame_quat(body))[:, 2]
            for body in world.bodies
            if body.regime != "fixed" and body.nuxels
        }
        thresholds = {
            body.id: min((p.belief.yield_force_n.mean for p in body.nuxels if p.sign >= 0), default=np.inf)
            for body in world.bodies
        }
        for step_idx in range(max(1, int(round(duration_s / timestep)))):
            for body_id, force in forces.items():
                value = np.asarray(force, dtype=float).reshape(-1)
                data.xfrc_applied[names[body_id], :min(6, value.size)] = value[:6]
                f_app = float(np.linalg.norm(value[:3]))
                if f_app > thresholds.get(body_id, np.inf):
                    if body_id not in crush_events:
                        crush_events.append(body_id)
                        crush_details.append({
                            "body_id": body_id, "step": int(step_idx), "time_s": round(float(step_idx * timestep), 5),
                            "source": "applied_force", "force_n": round(f_app, 6),
                            "yield_threshold_n": round(float(thresholds[body_id]), 6),
                        })
            mujoco.mj_step(model, data)
            if not (np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel))):
                all_finite = False
                break
            for index in range(data.ncon):
                contact = data.contact[index]
                buf = np.zeros(6, dtype=float)
                mujoco.mj_contactForce(model, data, index, buf)
                fn = abs(float(buf[0]))
                max_force = max(max_force, fn)
                max_penetration = max(max_penetration, max(0.0, -float(contact.dist)))
                for geom_id in (contact.geom1, contact.geom2):
                    body_id = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY,
                                                 model.geom_bodyid[geom_id])
                    if body_id in thresholds and fn > thresholds[body_id] and body_id not in crush_events:
                        crush_events.append(body_id)
                        crush_details.append({
                            "body_id": body_id, "step": int(step_idx), "time_s": round(float((step_idx + 1) * timestep), 5),
                            "source": "contact_force", "force_n": round(float(fn), 6),
                            "yield_threshold_n": round(float(thresholds[body_id]), 6),
                        })
            for body_id in initial_z:
                bid = names.get(body_id)
                if bid is None:
                    continue
                axis = np.asarray(data.xmat[bid], dtype=float).reshape(3, 3)[:, 2]
                angle = np.arccos(np.clip(np.dot(axis, initial_z[body_id]), -1.0, 1.0))
                if angle > np.deg2rad(45.0) and body_id not in tipping_events:
                    tipping_events.append(body_id)
        # Recompute derived kinematics (xpos/xquat/cvel) at the final integrated qpos/qvel
        if all_finite:
            mujoco.mj_forward(model, data)
        rendered = None
        if render_path is not None:
            try:
                from PIL import Image
                renderer = mujoco.Renderer(model, height=height, width=width)
                renderer.update_scene(data, camera="main_cam")
                Image.fromarray(np.asarray(renderer.render(), dtype=np.uint8)).save(render_path)
                renderer.close()
                rendered = render_path
            except Exception as exc:
                raise RuntimeError(f"MuJoCo rendering failed: {exc}") from exc
        final_poses = {}
        max_final_speed = 0.0
        max_final_ang_speed = 0.0
        min_body_z = np.inf
        for body in world.bodies:
            if body.id in names:
                bid = names[body.id]
                ang_s = 0.0
                lin_s = 0.0
                if body.regime != "fixed":
                    min_body_z = min(min_body_z, float(data.xpos[bid][2]))
                    ang_v = np.asarray(data.cvel[bid, :3], dtype=float)
                    lin_v = np.asarray(data.cvel[bid, 3:6], dtype=float)
                    ang_s = float(np.linalg.norm(ang_v))
                    lin_s = float(np.linalg.norm(lin_v))
                    max_final_ang_speed = max(max_final_ang_speed, ang_s)
                    max_final_speed = max(max_final_speed, lin_s)
                final_poses[body.id] = {
                    "pos": data.xpos[bid].tolist(),
                    "quat": data.xquat[bid].tolist(),
                    "lin_speed": lin_s,
                    "ang_speed": ang_s,
                }
        violations = []
        if not all_finite:
            violations.append("non_finite_state")
        if max_penetration > 0.015:
            violations.append("penetration")
        passed = not crush_events and not tipping_events and not violations
        rest_stable = bool(passed and max_final_speed < 0.15 and max_final_ang_speed < 0.5 and (min_body_z > -0.25 if np.isfinite(min_body_z) else True))
        diagnostics = ("rollout passed" if passed else
                       f"crush={crush_events}, tipping={tipping_events}, penetration={max_penetration:.6g}, violations={violations}")
        return {"passed": passed, "rest_stable": rest_stable, "all_finite": all_finite,
                "max_contact_force_n": max_force,
                "max_penetration_m": max_penetration, "max_final_speed_mps": max_final_speed,
                "max_final_ang_speed_radps": max_final_ang_speed,
                "min_body_z_m": float(min_body_z) if np.isfinite(min_body_z) else 0.0,
                "initial_poses": initial_poses,
                "final_poses": final_poses,
                "crush_events": crush_events, "crush_details": crush_details, "tipping_events": tipping_events,
                "penetration_violations": violations, "diagnostics_text": diagnostics,
                "render_path": rendered, "xml": xml}


def sync_back_to_world(world: NuxelWorld, final_poses: dict) -> NuxelWorld:
    """Return a deep copy with MuJoCo body poses rigidly applied to all nuxels (preserving relative rotations)."""
    updated = copy.deepcopy(world)
    for body in updated.bodies:
        pose = final_poses.get(body.id)
        if pose is None or not body.nuxels:
            continue
        old_origin = _net_com_world(body)
        new_pos = np.asarray(pose["pos"], dtype=float)
        old_frame = _body_frame_quat(body)
        new_frame = quat_normalize(np.asarray(pose.get("quat", old_frame), dtype=float))
        R_old = quat_to_rotmat(old_frame)
        R_new = quat_to_rotmat(new_frame)
        q_delta = quat_normalize(_quat_multiply(new_frame, _quat_conjugate(old_frame)))
        for nuxel in body.nuxels:
            local_offset = R_old.T @ (np.asarray(nuxel.pos, dtype=float) - old_origin)
            nuxel.pos = R_new @ local_offset + new_pos
            nuxel.quat = quat_normalize(_quat_multiply(q_delta, nuxel.quat))
    return updated
