"""Residual-Gated Adaptive Multi-Part Real2Nuxel Fitter (`Real2Nuxel_MultiPart`, Nuxel v2.5).

Extends the fast C99 IRLS Levenberg-Marquardt fitter (`nuxel.fast_fit`) to automatically
decompose complex non-convex, branching, and handle-bearing objects (power drills, hammers,
skillets, pitchers, mugs, spray bottles, clamps, spatulas, toy airplanes) into compact
multi-primitive CSG `NuxelBody` representations (K = 1..max_positive_parts positive parts
+ optional parent-scoped subtractive cavities) — while preserving bit-identical geometry
(0 extra primitives, 0 extra uncompressed/binary bytes, ~2 ms residual-gate check) on simple
single-body solid objects and handleless hollow vessels via a scale-normalized residual gate with
millimeter noise floor and a strictly causal bidirectional MDL selection criterion.

Zero modification to frozen v2.2/v2.3/v2.4 core modules.
"""

from __future__ import annotations

import ctypes
import functools
import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes

from .canonical import canonicalize_body
from .fast_fit import (
    _discover_and_fit_open_cavity_c99,
    _fit_single_sq_c99,
    fit_real_pointcloud_to_nuxel_fast,
    get_fit_native_lib,
)
from .primitives import (
    MaterialBelief,
    Nuxel,
    NuxelBody,
    quat_normalize,
    quat_to_rotmat,
    rotmat_to_quat,
)
from .real_fit import (
    RealFitConfig,
    RealFitResult,
    _assign_body_belief,
    _robust_pca_core,
    sample_body_surface,
    sample_camera_free_space,
    sor_and_island_filter,
)


@dataclass
class MultiPartFitConfig:
    """Configuration for residual-gated adaptive multi-part C99 Nuxel reconstruction."""
    max_positive_parts: int = 4
    min_part_points: int = 12
    em_iters: int = 3
    mdl_part_penalty_m: float = 0.00050     # Parsimony cost per additional positive primitive (0.50 mm)
    min_score_gain_m: float = 0.00045       # Minimum causal MDL improvement to accept multi-part split
    free_space_weight: float = 1.65         # Penalty weight for primitives intruding into empty camera rays
    protrusion_min_pts: int = 8             # Minimum residual cluster size for protrusion trigger
    protrusion_min_span_m: float = 0.016    # Minimum spatial extent of residual protrusion cluster
    multipart_smooth_min_k: float = 450.0   # Sharp C1 mechanical union (~1.5 mm max seam fillet vs 15 mm at k=45)
    seed: int = 0


def _sq_radial_scale_from_dirs(u: np.ndarray, e1: float, e2: float) -> np.ndarray:
    """Exact log-domain superquadric radial scale `r = F(u)^(-e1/2)` preserving mathematical zeros.

    Avoids `np.maximum(xy_term, 1e-12)` distortion at axes/poles under mixed exponents (e.g., `eps=[1, 0.1]`).
    """
    au = np.abs(np.asarray(u, dtype=np.float64))
    p2 = 2.0 / e2
    p1 = 2.0 / e1
    m_xy = np.maximum(au[:, 0], au[:, 1])
    has_xy = m_xy > 0.0
    m_xy_s = np.where(has_xy, m_xy, 1.0)
    rx = np.where(has_xy, au[:, 0] / m_xy_s, 0.0)
    ry = np.where(has_xy, au[:, 1] / m_xy_s, 0.0)
    d_xy = np.where(has_xy, np.power(rx, p2) + np.power(ry, p2), 1.0)
    log_a = np.where(has_xy, (e2 / e1) * (p2 * np.log(m_xy_s) + np.log(d_xy)), -np.inf)

    has_z = au[:, 2] > 0.0
    uz_s = np.where(has_z, au[:, 2], 1.0)
    log_b = np.where(has_z, p1 * np.log(uz_s), -np.inf)

    log_f = np.logaddexp(log_a, log_b)
    return np.exp(-0.5 * e1 * log_f)


def _validate_shell_barr_invertibility(p: Nuxel) -> None:
    """Enforce finite shell thickness and Barr (1984) strict invertibility on the true outer shell envelope (`size + shell/2`)."""
    sh_raw = float(p.shell)
    if not math.isfinite(sh_raw) or sh_raw < 0.0:
        raise ValueError(f"Invalid primitive shell thickness for {p.pid!r}: {p.shell!r}")
    h_sh = 0.5 * sh_raw
    if h_sh <= 0.0:
        return
    kb = float(p.bend[0])
    if abs(kb) <= 1e-9:
        return
    ba = float(p.bend[1])
    kx, ky = float(p.taper[0]), float(p.taper[1])
    ax_e = float(p.size[0]) + h_sh
    ay_e = float(p.size[1]) + h_sh
    az_e = float(p.size[2]) + h_sh
    u_max_e = abs(math.cos(ba)) * ax_e * (1.0 + abs(kx)) + abs(math.sin(ba)) * ay_e * (1.0 + abs(ky))
    if abs(kb) * u_max_e >= 0.95:
        raise ValueError(
            f"Bent shell primitive {p.pid!r} exceeds Barr invertibility domain after +shell/2 offset: "
            f"|k|*u_max_shell={abs(kb) * u_max_e:.3f} >= 0.95 (bend_k={kb}, shell={p.shell})"
        )
    if abs(kb) * az_e >= math.pi - 0.05:
        raise ValueError(
            f"Bent shell primitive {p.pid!r} wraps beyond pi radians after +shell/2 offset: "
            f"|k|*a_z_shell={abs(kb) * az_e:.3f} >= {math.pi - 0.05:.3f}"
        )


def _sample_single_sq_surface_fast(p: Nuxel, n: int, rng: np.random.Generator) -> np.ndarray:
    """Fast approximate cube-face radial sampler on `p`'s zero-level-set surface (for internal MDL scoring).

    - Strictly validates that every semi-axis is finite and strictly positive, and validates Barr bend
      invertibility on the true outer shell extent (`size + shell/2`) when `p.shell > 0`.
    - Uses exact log-domain radial scaling (zero mixed-exponent pole bias).
    - Note: uses approximate cube-face radial weights (fast for MDL scoring); use `sample_body_surface_v25`
      for exact 3D-triangle-area-weighted sampling on non-spherical shells and CSG bodies.
    """
    a, b, c = float(p.size[0]), float(p.size[1]), float(p.size[2])
    if not (math.isfinite(a) and math.isfinite(b) and math.isfinite(c)) or a <= 0.0 or b <= 0.0 or c <= 0.0:
        raise ValueError(f"Invalid primitive size for {p.pid!r}: {p.size}")
    _validate_shell_barr_invertibility(p)
    if n <= 0:
        return np.zeros((0, 3), dtype=np.float64)
    s_max = max(a, b, c)
    e1 = float(np.clip(p.eps[0], 0.08, 2.0))
    e2 = float(np.clip(p.eps[1], 0.08, 2.0))

    # Scale-free dimensionless face-area weights (valid down to arbitrary micro-scales, zero 1e-12 floor distortion)
    an, bn, cn = a / s_max, b / s_max, c / s_max
    areas = np.array([bn * cn, bn * cn, an * cn, an * cn, an * bn, an * bn], dtype=np.float64)
    area_sum = float(np.sum(areas))
    if not math.isfinite(area_sum) or area_sum <= 0.0:
        probs = np.full(6, 1.0 / 6.0, dtype=np.float64)
    else:
        probs = areas / area_sum
        probs = probs / float(np.sum(probs))
    face_ids = rng.choice(6, size=n, p=probs)
    u = rng.uniform(-1.0, 1.0, size=(n, 3))
    u[face_ids == 0, 0] = 1.0
    u[face_ids == 1, 0] = -1.0
    u[face_ids == 2, 1] = 1.0
    u[face_ids == 3, 1] = -1.0
    u[face_ids == 4, 2] = 1.0
    u[face_ids == 5, 2] = -1.0

    r = _sq_radial_scale_from_dirs(u, e1, e2)
    pts_loc = np.column_stack([(a * r) * u[:, 0], (b * r) * u[:, 1], (c * r) * u[:, 2]])
    if float(p.shell) > 0.0:
        h_sh = 0.5 * float(p.shell)
        rm = np.linalg.norm(pts_loc, axis=1)
        r_out = rm + h_sh
        r_in = np.maximum(rm - h_sh, 0.0)
        has_in = rm > h_sh
        w_out = np.where(has_in, (r_out * r_out) / np.maximum(r_out * r_out + r_in * r_in, 1e-300), 1.0)
        pick_out = rng.random(n) < w_out
        r_tgt = np.where(pick_out, r_out, r_in)
        pts_loc = pts_loc * (r_tgt / np.maximum(rm, 1e-300))[:, None]
    if p.is_deformed():
        pts_loc = p.deform_forward_local(pts_loc)
    R = quat_to_rotmat(p.quat)
    return pts_loc @ R.T + p.pos[None, :]


def _prim_canonical_sort_key(p: Nuxel) -> tuple:
    """Geometry-only deterministic canonical key for bit-exact permutation-invariant primitive ordering."""
    return (
        int(p.sign),
        int(p.level),
        tuple(float(v) for v in p.pos),
        tuple(float(v) for v in p.quat),
        tuple(float(v) for v in p.size),
        tuple(float(v) for v in p.eps),
        tuple(float(v) for v in p.taper),
        tuple(float(v) for v in p.bend),
        float(p.shell),
        str(p.pid),
    )


LIVE_SDF_TOL = 1e-9


def _eval_sq_on_cube_uv(
    p: Nuxel,
    faces: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    shell_side: int = 0,
) -> np.ndarray:
    """Evaluate exact curved world-frame surface points on `p` (with shell side ±1 & Barr taper/bend) from (face, u, v)."""
    a, b, c = float(p.size[0]), float(p.size[1]), float(p.size[2])
    if not (math.isfinite(a) and math.isfinite(b) and math.isfinite(c)) or a <= 0.0 or b <= 0.0 or c <= 0.0:
        raise ValueError(f"Invalid primitive size for {p.pid!r}: {p.size}")
    _validate_shell_barr_invertibility(p)
    e1 = float(np.clip(p.eps[0], 0.08, 2.0))
    e2 = float(np.clip(p.eps[1], 0.08, 2.0))
    R = quat_to_rotmat(p.quat)
    n = len(faces)
    if n == 0:
        return np.zeros((0, 3), dtype=np.float64)
    ones = np.ones(n, dtype=np.float64)
    uf = np.empty((n, 3), dtype=np.float64)
    for f_idx, (c0, c1, c2) in enumerate([
        (ones, u, v),
        (-ones, u, v),
        (u, ones, v),
        (u, -ones, v),
        (u, v, ones),
        (u, v, -ones),
    ]):
        m = faces == f_idx
        if np.any(m):
            uf[m, 0] = c0[m]
            uf[m, 1] = c1[m]
            uf[m, 2] = c2[m]
    if shell_side != 0 and float(p.shell) > 0.0:
        # Unit-direction cube-sphere parameterization `w = uf / ||uf||` eliminates extreme aspect-ratio
        # equator compression (e.g. 40:1 needles with radial shell offset) while preserving exact `|r - rho(w)| = h`!
        w_dir = uf / np.maximum(np.linalg.norm(uf, axis=1, keepdims=True), 1e-300)
        u_scaled = np.column_stack([w_dir[:, 0] / a, w_dir[:, 1] / b, w_dir[:, 2] / c])
        rho = _sq_radial_scale_from_dirs(u_scaled, e1, e2)
        h_sh = 0.5 * float(p.shell)
        r_tgt = (rho + h_sh) if shell_side > 0 else (rho - h_sh)
        valid_r = np.isfinite(r_tgt) & (r_tgt > 0.0)
        pts_loc = np.where(valid_r[:, None], np.where(valid_r, r_tgt, 0.0)[:, None] * w_dir, np.nan)
    else:
        r = _sq_radial_scale_from_dirs(uf, e1, e2)
        pts_loc = np.column_stack([(a * r) * uf[:, 0], (b * r) * uf[:, 1], (c * r) * uf[:, 2]])
    if p.is_deformed():
        valid_d = np.all(np.isfinite(pts_loc), axis=1)
        if np.all(valid_d):
            pts_loc = p.deform_forward_local(pts_loc)
        elif np.any(valid_d):
            out_d = np.full_like(pts_loc, np.nan)
            out_d[valid_d] = p.deform_forward_local(pts_loc[valid_d])
            pts_loc = out_d
    return pts_loc @ R.T + p.pos[None, :]


def _eval_parametric_uv_patches(
    p: Nuxel,
    face_ids: np.ndarray,
    u0: np.ndarray,
    u1: np.ndarray,
    v0_c: np.ndarray,
    v1_c: np.ndarray,
    n_sub: int,
    shell_side: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate exact superquadric + shell + Barr-deformed triangles over cube-face (u, v) quads.

    Returns `(v0, v1, v2, ctr_exact, uv_tris)` where:
      - `ctr_exact` is evaluated directly on the curved surface at each triangle's (u, v) barycenter (ZERO chord sag!);
      - `uv_tris` is `(M, 7)` float64 `[face, u0, v0, u1, v1, u2, v2]` for exact curved interior sampling.
    """
    lin = np.linspace(0.0, 1.0, n_sub + 1, dtype=np.float64)
    su, sv = np.meshgrid(lin, lin, indexing="ij")
    su_f = su.ravel()[None, :]
    sv_f = sv.ravel()[None, :]

    ii, jj = np.meshgrid(np.arange(n_sub), np.arange(n_sub), indexing="ij")
    stride = n_sub + 1
    i00 = (ii * stride + jj).ravel()
    i10 = ((ii + 1) * stride + jj).ravel()
    i11 = ((ii + 1) * stride + (jj + 1)).ravel()
    i01 = (ii * stride + (jj + 1)).ravel()
    t0 = np.concatenate([i00, i00])
    t1 = np.concatenate([i10, i11])
    t2 = np.concatenate([i11, i01])

    u_grid = u0[:, None] + (u1 - u0)[:, None] * su_f
    v_grid = v0_c[:, None] + (v1_c - v0_c)[:, None] * sv_f
    n_q, n_v = u_grid.shape
    f_vert = np.repeat(face_ids.astype(np.int32), n_v)
    pts_w = _eval_sq_on_cube_uv(
        p, f_vert, u_grid.ravel(), v_grid.ravel(), shell_side=shell_side
    ).reshape(n_q, n_v, 3)

    v0 = pts_w[:, t0, :].reshape(-1, 3)
    v1 = pts_w[:, t1, :].reshape(-1, 3)
    v2 = pts_w[:, t2, :].reshape(-1, 3)

    n_tri_per_q = len(t0)
    tri_f = np.repeat(face_ids.astype(np.int32), n_tri_per_q)
    tu0 = u_grid[:, t0].ravel()
    tv0 = v_grid[:, t0].ravel()
    tu1 = u_grid[:, t1].ravel()
    tv1 = v_grid[:, t1].ravel()
    tu2 = u_grid[:, t2].ravel()
    tv2 = v_grid[:, t2].ravel()
    ctr_exact = _eval_sq_on_cube_uv(
        p,
        tri_f,
        (tu0 + tu1 + tu2) / 3.0,
        (tv0 + tv1 + tv2) / 3.0,
        shell_side=shell_side,
    )
    uv_tris = np.column_stack([tri_f.astype(np.float64), tu0, tv0, tu1, tv1, tu2, tv2])

    return v0, v1, v2, ctr_exact, uv_tris


def _eval_shell_uv_jacobian(
    p: Nuxel,
    faces: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    shell_side: int,
) -> np.ndarray:
    """Compute exact analytical 3D parametric surface area Jacobian `||dP/du x dP/dv||_2` on shell side `shell_side`.

    Uses the exact stabilized log-domain chain rule through unit-direction cube-sphere mapping,
    superquadric radial scale `rho(w / size)`, shell offset `±shell/2`, and Barr (1984) taper/bend —
    zero finite-difference step bias even at `v = 1e-12` on sharp ridges (`eps = [2.0, 1.0]`, `10,000:1` pancakes).
    """
    n = len(faces)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    a, b, c = float(p.size[0]), float(p.size[1]), float(p.size[2])
    if not (math.isfinite(a) and math.isfinite(b) and math.isfinite(c)) or a <= 0.0 or b <= 0.0 or c <= 0.0:
        raise ValueError(f"Invalid primitive size for {p.pid!r}: {p.size}")
    _validate_shell_barr_invertibility(p)
    e1 = float(np.clip(p.eps[0], 0.08, 2.0))
    e2 = float(np.clip(p.eps[1], 0.08, 2.0))
    p1 = 2.0 / e1
    p2 = 2.0 / e2

    u = np.asarray(u, dtype=np.float64).reshape(-1)
    v = np.asarray(v, dtype=np.float64).reshape(-1)
    faces_i = np.asarray(faces, dtype=np.int32).reshape(-1)
    ones = np.ones(n, dtype=np.float64)
    uf = np.empty((n, 3), dtype=np.float64)
    duf_du = np.zeros((n, 3), dtype=np.float64)
    duf_dv = np.zeros((n, 3), dtype=np.float64)
    face_defs = [
        (ones, u, v, (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        (-ones, u, v, (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        (u, ones, v, (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        (u, -ones, v, (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        (u, v, ones, (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
        (u, v, -ones, (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
    ]
    for f_idx, (c0, c1, c2, bu, bv) in enumerate(face_defs):
        m = faces_i == f_idx
        if np.any(m):
            uf[m, 0] = c0[m]
            uf[m, 1] = c1[m]
            uf[m, 2] = c2[m]
            duf_du[m] = bu
            duf_dv[m] = bv

    # 1. Unit direction w = uf / ||uf|| and its exact tangent derivatives dw/du, dw/dv
    norm_uf = np.maximum(np.linalg.norm(uf, axis=1), 1e-300)
    w_dir = uf / norm_uf[:, None]
    dot_wu = np.sum(w_dir * duf_du, axis=1)
    dot_wv = np.sum(w_dir * duf_dv, axis=1)
    dw_du = (duf_du - dot_wu[:, None] * w_dir) / norm_uf[:, None]
    dw_dv = (duf_dv - dot_wv[:, None] * w_dir) / norm_uf[:, None]

    # 2. Scaled direction q = w / (a, b, c) and exact log-domain gradient d(log rho)/dq
    inv_sz = np.array([1.0 / a, 1.0 / b, 1.0 / c], dtype=np.float64)
    q = w_dir * inv_sz[None, :]
    dq_du = dw_du * inv_sz[None, :]
    dq_dv = dw_dv * inv_sz[None, :]

    aq = np.abs(q)
    sq_sign = np.where(q >= 0.0, 1.0, -1.0)
    m_xy = np.maximum(aq[:, 0], aq[:, 1])
    has_xy = m_xy > 0.0
    m_xy_s = np.where(has_xy, m_xy, 1.0)
    rx = np.where(has_xy, aq[:, 0] / m_xy_s, 0.0)
    ry = np.where(has_xy, aq[:, 1] / m_xy_s, 0.0)
    d_xy = np.where(has_xy, np.power(rx, p2) + np.power(ry, p2), 1.0)
    log_a = np.where(has_xy, p1 * np.log(m_xy_s) + (e2 / e1) * np.log(d_xy), -np.inf)

    has_z = aq[:, 2] > 0.0
    qz_s = np.where(has_z, aq[:, 2], 1.0)
    log_b = np.where(has_z, p1 * np.log(qz_s), -np.inf)

    log_f = np.logaddexp(log_a, log_b)
    rho = np.exp(-0.5 * e1 * log_f)

    # Exact stabilized partials:
    #   d(log rho)/dq_x = -sign(q_x) * (W_A / m_xy) * (r_x^(p2 - 1) / d_xy)
    #   d(log rho)/dq_y = -sign(q_y) * (W_A / m_xy) * (r_y^(p2 - 1) / d_xy)
    #   d(log rho)/dq_z = -sign(q_z) * (|q_z|^(p1 - 1) / F)
    # Since e1, e2 in [0.08, 2.0], p1 - 1 >= 0 and p2 - 1 >= 0 everywhere (finite one-sided limit at sharp ridges!).
    if abs(p1 - 1.0) <= 1e-15:
        wa_over_m = np.where(has_xy, np.exp((e2 / e1) * np.log(d_xy) - log_f), 0.0)
        wb_over_z = np.exp(-log_f)
    else:
        wa_over_m = np.where(has_xy, np.exp((p1 - 1.0) * np.log(m_xy_s) + (e2 / e1) * np.log(d_xy) - log_f), 0.0)
        wb_over_z = np.where(has_z, np.exp((p1 - 1.0) * np.log(qz_s) - log_f), 0.0)

    if abs(p2 - 1.0) <= 1e-15:
        rx_pm1 = np.where(has_xy, 1.0, 0.0)
        ry_pm1 = np.where(has_xy, 1.0, 0.0)
    else:
        rx_pm1 = np.where(rx > 0.0, np.power(rx, p2 - 1.0), 0.0)
        ry_pm1 = np.where(ry > 0.0, np.power(ry, p2 - 1.0), 0.0)

    h_sh = 0.5 * float(p.shell)
    r_tgt = (rho + h_sh) if shell_side > 0 else (rho - h_sh)
    valid_r_base = np.isfinite(r_tgt) & (r_tgt > 0.0)
    r_safe = np.where(valid_r_base, r_tgt, 0.0)

    dlogrho_dq = np.empty((n, 3), dtype=np.float64)
    apex_non_unique = np.zeros(n, dtype=bool)
    if abs(p1 - 1.0) <= 1e-15:
        inv_f = np.exp(-log_f)
        # At the Z-axis apex (x0 = y0 = 0), Barr bend Jacobian is an exact SO(3) orthogonal rotation
        # (u_b = 0 -> scale_z = 1 - kb*0 = 1), which preserves `||dp_du x dp_dv||_2` for ANY bend!
        # Barr taper Jacobian at x0 = y0 = 0 is `diag(sx(z0), sy(z0), 1)`:
        #   - For octahedron (`p2 == 1`): all 4 quadrants share identical `||cross||_2` for ANY `(a, b, taper, bend)`.
        #   - For circular cone (`p2 == 2`): area limit is unique iff `a * sx(z0) == b * sy(z0)` at the apex `z0`.
        if abs(p2 - 1.0) <= 1e-15:
            dlogrho_dq[:, 0] = -sq_sign[:, 0] * np.where(has_xy, wa_over_m * (rx_pm1 / d_xy), inv_f)
            dlogrho_dq[:, 1] = -sq_sign[:, 1] * np.where(has_xy, wa_over_m * (ry_pm1 / d_xy), inv_f)
        elif abs(p2 - 2.0) <= 1e-15:
            kx_ap, ky_ap = float(p.taper[0]), float(p.taper[1])
            apply_taper_ap = p.is_deformed() and (abs(kx_ap) > 1e-9 or abs(ky_ap) > 1e-9)
            z_norm_ap = np.clip((r_safe * w_dir[:, 2]) / max(c, 1e-9), -1.0, 1.0)
            sx_ap = np.maximum(0.05, 1.0 + kx_ap * z_norm_ap) if apply_taper_ap else np.ones(n, dtype=np.float64)
            sy_ap = np.maximum(0.05, 1.0 + ky_ap * z_norm_ap) if apply_taper_ap else np.ones(n, dtype=np.float64)
            eff_a = a * sx_ap
            eff_b = b * sy_ap
            iso_ap = np.abs(eff_a - eff_b) <= 1e-12 * np.maximum(eff_a, eff_b)
            dlogrho_dq[:, 0] = -sq_sign[:, 0] * np.where(has_xy, wa_over_m * (rx_pm1 / d_xy), np.where(iso_ap, inv_f, 0.0))
            dlogrho_dq[:, 1] = -sq_sign[:, 1] * np.where(has_xy, wa_over_m * (ry_pm1 / d_xy), 0.0)
            apex_non_unique = (~has_xy) & (~iso_ap)
        else:
            # Non-axisymmetric / direction-dependent cone apex: no unique limit at exact `q_x == q_y == 0`
            dlogrho_dq[:, 0] = -sq_sign[:, 0] * wa_over_m * (rx_pm1 / d_xy)
            dlogrho_dq[:, 1] = -sq_sign[:, 1] * wa_over_m * (ry_pm1 / d_xy)
            apex_non_unique = ~has_xy
    else:
        dlogrho_dq[:, 0] = -sq_sign[:, 0] * wa_over_m * (rx_pm1 / d_xy)
        dlogrho_dq[:, 1] = -sq_sign[:, 1] * wa_over_m * (ry_pm1 / d_xy)
    dlogrho_dq[:, 2] = -sq_sign[:, 2] * wb_over_z

    drho_du = rho * np.sum(dlogrho_dq * dq_du, axis=1)
    drho_dv = rho * np.sum(dlogrho_dq * dq_dv, axis=1)

    valid_r = valid_r_base & (~apex_non_unique)

    pts = r_safe[:, None] * w_dir
    dp_du = drho_du[:, None] * w_dir + r_safe[:, None] * dw_du
    dp_dv = drho_dv[:, None] * w_dir + r_safe[:, None] * dw_dv

    # 3. Exact analytical Barr (1984) taper-then-bend pushforward on tangent vectors (dp_du, dp_dv)
    if p.is_deformed():
        kx, ky = float(p.taper[0]), float(p.taper[1])
        if abs(kx) > 1e-9 or abs(ky) > 1e-9:
            az = max(c, 1e-9)
            z0 = pts[:, 2]
            z_raw = z0 / az
            z_norm = np.clip(z_raw, -1.0, 1.0)
            in_z = (z_raw > -1.0) & (z_raw < 1.0)
            raw_sx = 1.0 + kx * z_norm
            raw_sy = 1.0 + ky * z_norm
            sx = np.maximum(0.05, raw_sx)
            sy = np.maximum(0.05, raw_sy)
            dsx_dz = np.where(in_z & (raw_sx > 0.05), kx / az, 0.0)
            dsy_dz = np.where(in_z & (raw_sy > 0.05), ky / az, 0.0)
            x0, y0 = pts[:, 0].copy(), pts[:, 1].copy()
            pts[:, 0] = sx * x0
            pts[:, 1] = sy * y0
            dp_du[:, 0] = sx * dp_du[:, 0] + (dsx_dz * x0) * dp_du[:, 2]
            dp_du[:, 1] = sy * dp_du[:, 1] + (dsy_dz * y0) * dp_du[:, 2]
            dp_dv[:, 0] = sx * dp_dv[:, 0] + (dsx_dz * x0) * dp_dv[:, 2]
            dp_dv[:, 1] = sy * dp_dv[:, 1] + (dsy_dz * y0) * dp_dv[:, 2]
        kb, alpha = float(p.bend[0]), float(p.bend[1])
        if abs(kb) > 1e-9:
            ca, sa = math.cos(alpha), math.sin(alpha)
            u_b = ca * pts[:, 0] + sa * pts[:, 1]
            theta = kb * pts[:, 2]
            ct, st = np.cos(theta), np.sin(theta)
            scale_z = 1.0 - kb * u_b
            for dp in (dp_du, dp_dv):
                du_b = ca * dp[:, 0] + sa * dp[:, 1]
                dv_b = -sa * dp[:, 0] + ca * dp[:, 1]
                dz_b = dp[:, 2]
                du_new = du_b * ct + (scale_z * st) * dz_b
                dz_new = -du_b * st + (scale_z * ct) * dz_b
                dp[:, 0] = ca * du_new - sa * dv_b
                dp[:, 1] = sa * du_new + ca * dv_b
                dp[:, 2] = dz_new

    jac = np.linalg.norm(np.cross(dp_du, dp_dv), axis=1)
    return np.where(valid_r, jac, np.nan)


def _init_shell_tri_jacobian_envelope(
    p: Nuxel,
    uv_tris: np.ndarray,
    sh_side: int,
    rng: np.random.Generator,
    safety_mult: float = 1.65,
) -> np.ndarray:
    """Compute a tight, conservative per-triangle Jacobian envelope over 10 simplex nodes + 4 random interior probes."""
    n_t = len(uv_tris)
    if n_t == 0:
        return np.zeros(0, dtype=np.float64)
    f_ok = uv_tris[:, 0].astype(np.int32)
    j_max = np.zeros(n_t, dtype=np.float64)
    # 10-point interior simplex lattice (centroid, 3 near-corners, 3 near-edge-midpoints, 3 mid-medians)
    for bw0, bw1, bw2 in (
        (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
        (0.98, 0.01, 0.01),
        (0.01, 0.98, 0.01),
        (0.01, 0.01, 0.98),
        (0.495, 0.495, 0.01),
        (0.495, 0.01, 0.495),
        (0.01, 0.495, 0.495),
        (0.66, 0.17, 0.17),
        (0.17, 0.66, 0.17),
        (0.17, 0.17, 0.66),
    ):
        u_q = bw0 * uv_tris[:, 1] + bw1 * uv_tris[:, 3] + bw2 * uv_tris[:, 5]
        v_q = bw0 * uv_tris[:, 2] + bw1 * uv_tris[:, 4] + bw2 * uv_tris[:, 6]
        j_q = _eval_shell_uv_jacobian(p, f_ok, u_q, v_q, sh_side)
        j_max = np.maximum(j_max, np.where(np.isfinite(j_q), j_q, 0.0))
    # 4 vectorized interior random probes catch sharp internal boundary-layer peaks before pass 0
    for _ in range(4):
        r1 = np.sqrt(rng.uniform(0.0, 1.0, size=n_t))
        r2 = rng.uniform(0.0, 1.0, size=n_t)
        w0 = 1.0 - r1
        w1 = r1 * (1.0 - r2)
        w2 = r1 * r2
        u_q = w0 * uv_tris[:, 1] + w1 * uv_tris[:, 3] + w2 * uv_tris[:, 5]
        v_q = w0 * uv_tris[:, 2] + w1 * uv_tris[:, 4] + w2 * uv_tris[:, 6]
        j_q = _eval_shell_uv_jacobian(p, f_ok, u_q, v_q, sh_side)
        j_max = np.maximum(j_max, np.where(np.isfinite(j_q), j_q, 0.0))
    return safety_mult * j_max


def _subdivide_uv_tris_4way(uv_tris: np.ndarray) -> np.ndarray:
    """Exact area-preserving 4-way mid-edge subdivision of `(K, 7)` cube-UV triangles `[face, u0,v0, u1,v1, u2,v2]`."""
    f = uv_tris[:, 0]
    u0, v0 = uv_tris[:, 1], uv_tris[:, 2]
    u1, v1 = uv_tris[:, 3], uv_tris[:, 4]
    u2, v2 = uv_tris[:, 5], uv_tris[:, 6]
    u01, v01 = 0.5 * (u0 + u1), 0.5 * (v0 + v1)
    u12, v12 = 0.5 * (u1 + u2), 0.5 * (v1 + v2)
    u20, v20 = 0.5 * (u2 + u0), 0.5 * (v2 + v0)
    return np.vstack([
        np.column_stack([f, u0, v0, u01, v01, u20, v20]),
        np.column_stack([f, u01, v01, u1, v1, u12, v12]),
        np.column_stack([f, u20, v20, u12, v12, u2, v2]),
        np.column_stack([f, u01, v01, u12, v12, u20, v20]),
    ])


def _build_adaptive_shell_quads(p: Nuxel, sh_side: int, max_quads: int = 24000) -> np.ndarray:
    """Build an exact non-overlapping `(face, u0, u1, v0, v1)` quad-tree on shell side `sh_side` (`+1` or `-1`).

    Adaptively refines quads (`4x4`, up to 6 levels) wherever:
      1. inner-shell pinch-off (`rho == shell/2`) straddles a quad (`sh_side < 0`);
      2. curved 2x2 area differs from coarse quad area by > 0.25%;
      3. curved quad center sags from bilinear corner average by > 0.8% of diagonal; or
      4. intra-quad exact analytical Jacobian varies by > 1.30x across its 3x3 interior nodes.
    Paired with exact per-triangle Jacobian accept-reject sampling (`_eval_shell_uv_jacobian`), this delivers
    mathematically unbiased surface-area sampling even on extreme 10,000:1 pancakes, sharp ridges, and needles.
    """
    _validate_shell_barr_invertibility(p)
    lin_pts = list(np.linspace(-1.0, 1.0, 29, dtype=np.float64))
    # Pre-seed exact aspect-ratio boundary-layer transitions (`~ s_min / s_max`) without 12-decimal rounding loss
    # so even extreme 400:1–100,000:1 pancakes and needles resolve the `drho/dt` curvature peak directly on Round 0!
    sz_p = np.asarray(p.size, dtype=np.float64)
    ar_inv = float(np.min(sz_p)) / max(float(np.max(sz_p)), 1e-30)
    if ar_inv < 0.25:
        for mult_ar in (0.0625, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0):
            v_ar = mult_ar * ar_inv
            if 1e-12 < v_ar < 0.99:
                lin_pts.append(v_ar)
                lin_pts.append(-v_ar)
    lin_sorted = np.sort(np.asarray(lin_pts, dtype=np.float64))
    keep_kn = np.concatenate([[True], np.diff(lin_sorted) > 1e-14])
    lin_arr = lin_sorted[keep_kn]
    n_seg = len(lin_arr) - 1
    ii_s, jj_s = np.meshgrid(np.arange(n_seg), np.arange(n_seg), indexing="ij")
    qu0_f, qu1_f = lin_arr[ii_s.ravel()], lin_arr[ii_s.ravel() + 1]
    qv0_f, qv1_f = lin_arr[jj_s.ravel()], lin_arr[jj_s.ravel() + 1]
    aq = np.vstack([
        np.column_stack([np.full(len(qu0_f), f_i, dtype=np.float64), qu0_f, qu1_f, qv0_f, qv1_f])
        for f_i in range(6)
    ])
    su3, sv3 = np.meshgrid(np.array([0.0, 0.5, 1.0]), np.array([0.0, 0.5, 1.0]), indexing="ij")
    su3_f = su3.ravel()[None, :]
    sv3_f = sv3.ravel()[None, :]
    # Slightly inset 3x3 probe for exact analytical Jacobian variation (stays strictly inside each smooth octant)
    su3i, sv3i = np.meshgrid(np.array([0.02, 0.5, 0.98]), np.array([0.02, 0.5, 0.98]), indexing="ij")
    su3i_f = su3i.ravel()[None, :]
    sv3i_f = sv3i.ravel()[None, :]
    # 3x3 vertex indices (indexing="ij"): (0,0)=0, (0,1)=1, (0,2)=2, (1,0)=3, (1,1)=4, (1,2)=5, (2,0)=6, (2,1)=7, (2,2)=8
    for _round in range(6):
        n_q = len(aq)
        if n_q == 0:
            break
        u_g = aq[:, 1:2] + (aq[:, 2:3] - aq[:, 1:2]) * su3_f
        v_g = aq[:, 3:4] + (aq[:, 4:5] - aq[:, 3:4]) * sv3_f
        f_v = np.repeat(aq[:, 0].astype(np.int32), 9)
        pw = _eval_sq_on_cube_uv(p, f_v, u_g.ravel(), v_g.ravel(), shell_side=sh_side).reshape(n_q, 9, 3)
        fin_v = np.all(np.isfinite(pw), axis=2)  # (n_q, 9)
        all_fin = np.all(fin_v, axis=1)
        any_fin = np.any(fin_v, axis=1)
        straddle = any_fin & (~all_fin)

        refine = straddle.copy()
        err_score = np.where(straddle, 1e9, 0.0)
        if np.any(all_fin):
            idx_a = np.flatnonzero(all_fin)
            pf = pw[idx_a]
            p00, p01, p02 = pf[:, 0], pf[:, 1], pf[:, 2]
            p10, p11, p12 = pf[:, 3], pf[:, 4], pf[:, 5]
            p20, p21, p22 = pf[:, 6], pf[:, 7], pf[:, 8]

            def _q_area(a0: np.ndarray, a1: np.ndarray, a2: np.ndarray, a3: np.ndarray) -> np.ndarray:
                return 0.5 * (
                    np.linalg.norm(np.cross(a1 - a0, a2 - a0), axis=1)
                    + np.linalg.norm(np.cross(a2 - a0, a3 - a0), axis=1)
                )

            a_coarse = _q_area(p00, p20, p22, p02)
            sq00 = _q_area(p00, p10, p11, p01)
            sq10 = _q_area(p10, p20, p21, p11)
            sq11 = _q_area(p11, p21, p22, p12)
            sq01 = _q_area(p01, p11, p12, p02)
            a_fine = sq00 + sq10 + sq11 + sq01
            tot_a = float(np.sum(a_fine))
            sig = a_fine > (1e-9 * tot_a)

            rel_a = np.abs(a_fine - a_coarse) / np.maximum(a_fine, 1e-18)
            diag = np.maximum(np.linalg.norm(p22 - p00, axis=1), np.linalg.norm(p20 - p02, axis=1))
            sag = np.linalg.norm(p11 - 0.25 * (p00 + p20 + p22 + p02), axis=1) / np.maximum(diag, 1e-18)
            sq_stack = np.stack([sq00, sq10, sq11, sq01], axis=0)
            jac_ratio = np.max(sq_stack, axis=0) / np.maximum(np.min(sq_stack, axis=0), 1e-18)

            # Exact analytical Jacobian variation across 3x3 inset quad nodes
            aq_a = aq[idx_a]
            u_ji = aq_a[:, 1:2] + (aq_a[:, 2:3] - aq_a[:, 1:2]) * su3i_f
            v_ji = aq_a[:, 3:4] + (aq_a[:, 4:5] - aq_a[:, 3:4]) * sv3i_f
            f_ji = np.repeat(aq_a[:, 0].astype(np.int32), 9)
            j_grid = _eval_shell_uv_jacobian(p, f_ji, u_ji.ravel(), v_ji.ravel(), sh_side).reshape(len(idx_a), 9)
            j_fin = np.all(np.isfinite(j_grid), axis=1)
            j_exact_ratio = np.where(
                j_fin,
                np.max(np.where(np.isfinite(j_grid), j_grid, 0.0), axis=1)
                / np.maximum(np.min(np.where(np.isfinite(j_grid), j_grid, np.inf), axis=1), 1e-30),
                10.0,
            )

            need_r = sig & ((rel_a > 0.0025) | (sag > 0.008) | (jac_ratio > 1.25) | (j_exact_ratio > 1.35))
            refine[idx_a] |= need_r
            err_score[idx_a] = np.where(
                need_r,
                a_fine * (rel_a / 0.0025 + sag / 0.008 + np.maximum(jac_ratio - 1.0, 0.0) + np.maximum(j_exact_ratio - 1.0, 0.0)),
                0.0,
            )

        if not np.any(refine):
            break
        n_ref = int(np.sum(refine))
        avail_new = min(1200, (max_quads - n_q) // 15)
        if avail_new <= 0:
            break
        if n_ref > avail_new:
            top_r = np.argpartition(err_score, -avail_new)[-avail_new:]
            refine = np.zeros(n_q, dtype=bool)
            refine[top_r] = True
            refine &= (err_score > 0.0)
            if not np.any(refine):
                break
        ref_q = aq[refine]
        keep_q = aq[~refine]
        du_c = (ref_q[:, 2] - ref_q[:, 1]) / 4.0
        dv_c = (ref_q[:, 4] - ref_q[:, 3]) / 4.0
        kids = [
            np.column_stack([
                ref_q[:, 0],
                ref_q[:, 1] + iu * du_c,
                ref_q[:, 1] + (iu + 1) * du_c,
                ref_q[:, 3] + iv * dv_c,
                ref_q[:, 3] + (iv + 1) * dv_c,
            ])
            for iu in range(4) for iv in range(4)
        ]
        aq = np.vstack([keep_q] + kids) if len(keep_q) > 0 else np.vstack(kids)
    return aq


def _primitive_world_aabb(p: Nuxel, margin: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Compute tight sampled-lattice shell- & deformation-aware (rotation + Barr taper & bend) world-frame AABB."""
    _validate_shell_barr_invertibility(p)
    R = quat_to_rotmat(p.quat)
    h_sh = 0.5 * max(float(p.shell), 0.0)
    eff_sz = np.asarray(p.size, dtype=np.float64) + h_sh
    if not p.is_deformed():
        ext_w = np.abs(R) @ eff_sz + float(margin)
        return p.pos - ext_w, p.pos + ext_w
    # Sample 5x5x17 undeformed bounding-box lattice (dense along Z bending axis) + Barr forward deformation
    g_xy = np.linspace(-1.0, 1.0, 5, dtype=np.float64)
    g_z = np.linspace(-1.0, 1.0, 17, dtype=np.float64)
    ux, uy, uz = np.meshgrid(g_xy, g_xy, g_z, indexing="ij")
    pts_loc = np.column_stack([
        ux.ravel() * float(eff_sz[0]),
        uy.ravel() * float(eff_sz[1]),
        uz.ravel() * float(eff_sz[2]),
    ])
    pts_def = p.deform_forward_local(pts_loc)
    pts_w = pts_def @ R.T + p.pos[None, :]
    return pts_w.min(axis=0) - float(margin), pts_w.max(axis=0) + float(margin)


def _has_local_negative_material(
    eval_fn: Any,
    pts: np.ndarray,
    mat_dir: np.ndarray,
    w_opp: np.ndarray,
    d0: np.ndarray | None = None,
) -> np.ndarray:
    """Adaptive material-side zero-crossing verification that never skips across thin shells.

    Uses both direct surface evaluation `d0`, local-thickness-adaptive fractions
    `{0.20, 0.38, 0.50, 0.62, 0.80} * w_opp` computed from signed distance to the opposing
    boundary, and scale-independent fixed probes `{2 um, 15 um, 60 um, 250 um, 1.0 mm}`
    against `LIVE_SDF_TOL` (1 nm).
    """
    n = len(pts)
    if n == 0:
        return np.zeros(0, dtype=bool)
    alive = (d0 < -LIVE_SDF_TOL) if d0 is not None else np.zeros(n, dtype=bool)
    rem_idx = np.flatnonzero(~alive)
    if len(rem_idx) == 0:
        return alive
    p_r = pts[rem_idx]
    m_r = mat_dir[rem_idx]
    w_r = np.asarray(w_opp[rem_idx], dtype=np.float64)
    w_valid = np.isfinite(w_r) & (w_r > 1e-10)
    w_full = np.where(w_valid, np.maximum(w_r, 1e-9), 5e-4)
    w_c = np.minimum(w_full, 0.008)

    probes = [
        p_r + (frac * w_c)[:, None] * m_r
        for frac in (0.20, 0.38, 0.50, 0.62, 0.80)
    ] + [
        p_r + (frac * w_full)[:, None] * m_r
        for frac in (0.50, 0.80, 0.92, 0.98)
    ] + [
        p_r + depth * m_r
        for depth in (1.0e-7, 2.0e-6, 1.5e-5, 6.0e-5, 2.5e-4, 1.0e-3)
    ]
    d0_pos = np.zeros(len(rem_idx), dtype=np.float64)
    if d0 is not None:
        d0_r = np.asarray(d0[rem_idx], dtype=np.float64)
        d0_pos = np.where(np.isfinite(d0_r) & (d0_r > 0.0), d0_r, 0.0)
        rem_span = np.maximum(w_full - d0_pos, 0.0)
        for frac_s in (0.25, 0.50, 0.75):
            t_s = np.clip(d0_pos + frac_s * rem_span, 1e-9, w_full)
            probes.append(p_r + t_s[:, None] * m_r)
    d_stack = eval_fn(np.vstack(probes)).reshape(len(probes), len(rem_idx))
    min_d = np.min(d_stack, axis=0)
    hit_init = np.isfinite(min_d) & (min_d < -LIVE_SDF_TOL)
    alive[rem_idx] = hit_init

    # Adaptive 1D golden-section minimization over `[0, w_full]` ONLY for points pushed strictly positive
    # (`d0 > 1e-9`, e.g., extreme low-k multi-cavity smooth-min expansion up to 99.999% of wall thickness!).
    # Unshifted/buried points (`d0 <= 1e-9`) are already resolved by the initial thin-wall & fixed probes in O(1).
    still_loc = np.flatnonzero((~hit_init) & w_valid & (d0_pos > 1e-9))
    if len(still_loc) > 0:
        phi_inv = 0.6180339887498949
        phi_c = 1.0 - phi_inv
        a_t = np.zeros(len(still_loc), dtype=np.float64)
        b_t = w_full[still_loc].copy()
        p_gs = p_r[still_loc]
        m_gs = m_r[still_loc]
        x1 = a_t + phi_c * (b_t - a_t)
        x2 = a_t + phi_inv * (b_t - a_t)
        f1 = np.asarray(eval_fn(p_gs + x1[:, None] * m_gs), dtype=np.float64).reshape(-1)
        f2 = np.asarray(eval_fn(p_gs + x2[:, None] * m_gs), dtype=np.float64).reshape(-1)
        found_gs = (np.isfinite(f1) & (f1 < -LIVE_SDF_TOL)) | (np.isfinite(f2) & (f2 < -LIVE_SDF_TOL))
        for _ in range(20):
            act = ~found_gs
            if not np.any(act):
                break
            act_i = np.flatnonzero(act)
            go_left = np.where(np.isfinite(f1[act_i]), f1[act_i], np.inf) <= np.where(np.isfinite(f2[act_i]), f2[act_i], np.inf)
            b_new = np.where(go_left, x2[act_i], b_t[act_i])
            a_new = np.where(go_left, a_t[act_i], x1[act_i])
            x2_new = np.where(go_left, x1[act_i], a_new + phi_inv * (b_new - a_new))
            x1_new = np.where(go_left, a_new + phi_c * (b_new - a_new), x2[act_i])
            t_eval = np.where(go_left, x1_new, x2_new)
            f_eval = np.asarray(eval_fn(p_gs[act_i] + t_eval[:, None] * m_gs[act_i]), dtype=np.float64).reshape(-1)
            f2_new = np.where(go_left, f1[act_i], f_eval)
            f1_new = np.where(go_left, f_eval, f2[act_i])
            a_t[act_i], b_t[act_i] = a_new, b_new
            x1[act_i], x2[act_i] = x1_new, x2_new
            f1[act_i], f2[act_i] = f1_new, f2_new
            hit_step = np.isfinite(f_eval) & (f_eval < -LIVE_SDF_TOL)
            if np.any(hit_step):
                found_gs[act_i[hit_step]] = True
        if np.any(found_gs):
            alive[rem_idx[still_loc[found_gs]]] = True
    return alive


def _validate_body_smooth_k(body: NuxelBody) -> float:
    """Validate that `body.smooth_min_k` is finite and strictly positive (never silently coercing <= 0)."""
    k_raw = float(body.smooth_min_k)
    if not math.isfinite(k_raw) or k_raw <= 0.0:
        raise ValueError(f"NuxelBody {body.id!r} smooth_min_k must be finite and > 0, got {body.smooth_min_k!r}")
    return k_raw


def _segment_has_cavity_barrier(
    p_a: np.ndarray,
    p_b: np.ndarray,
    eval_fn: Any,
    owned_cavs: list[Nuxel] | None = None,
) -> bool:
    """Return True iff the straight segment `(p_a, p_b)` exits material (`eval_fn > 0`) due to a separating cavity.

    Endpoint-order symmetric (`barrier(a, b) == barrier(b, a)`) and rotation-invariant:
      1. Canonicalizes `(p_a, p_b)` order first.
      2. When `owned_cavs` is provided (always true for internal Nuxel callers), evaluates a 65+ pt grid plus:
         - exact analytical `t_proj` (world closest point to `c.pos`) and `t_ell` (normalized-ellipsoid closest point);
         - exact bracketed `brentq` root-finding (`xtol=1e-14`) on every sign-crossing of `q_inv(t) = 0` in `c`'s
           undeformed local space (resolves arbitrarily thin deformed/bent slots down to machine precision!);
         - for shell cavities (`c.shell > 0`), exact analytical quadratic ray-ellipsoid roots (when undeformed
           ellipsoid) AND bracketed `brentq` roots of `d_solid(p(t)) = 0` to hit the exact shell mid-surface!
         - batched 5-round 17-point C99 zoom on all local minima/extrema and boundary intervals (zero cap).
      3. When `owned_cavs is None` (black-box fallback without cavity metadata), evaluates 513+ symmetric samples,
         2-level empirical-slope near-zero bisection, and batched 17-point zoom on all local maxima & boundaries.
         Note: without cavity metadata, finite black-box sampling cannot information-theoretically guarantee
         detecting sub-grid needles whose entire positive support lies strictly between samples in a negative plateau;
         pass `owned_cavs` whenever cavity primitives are available.
    """
    pa = np.asarray(p_a, dtype=np.float64).reshape(3)
    pb = np.asarray(p_b, dtype=np.float64).reshape(3)
    pa = np.where(pa == 0.0, 0.0, pa)
    pb = np.where(pb == 0.0, 0.0, pb)
    if (float(pb[0]), float(pb[1]), float(pb[2])) < (float(pa[0]), float(pa[1]), float(pa[2])):
        pa, pb = pb, pa
    ab = pb - pa
    ab2 = float(np.dot(ab, ab))
    if ab2 <= 1e-30:
        return False
    seg_len = math.sqrt(ab2)

    if owned_cavs:
        ts_u = np.linspace(0.0, 1.0, 65, dtype=np.float64)
        ep_cluster = (0.001, 0.003, 0.007, 0.993, 0.997, 0.999)
    else:
        ts_u = np.linspace(0.0, 1.0, 513, dtype=np.float64)
        ep_cluster = (0.0002, 0.0006, 0.0012, 0.9988, 0.9994, 0.9998)

    t_list: list[float] = list(ts_u[1:-1]) + list(ep_cluster)
    cav_sign_brackets: dict[int, list[tuple[float, float]]] = {}
    active_non_ell_cavs: list[int] = []
    if owned_cavs:
        def _solve_quad_unit(A_q: float, B_q: float, C_q: float) -> list[float]:
            """Numerically stable Citardauq roots of `A*t^2 + B*t + C = 0` strictly inside `(1e-12, 1 - 1e-12)`."""
            out_r: list[float] = []
            scale_q = max(abs(A_q), abs(B_q), abs(C_q), 1.0)
            if abs(A_q) <= 1e-20 * scale_q:
                if abs(B_q) > 1e-30 * scale_q:
                    r0 = -C_q / B_q
                    if math.isfinite(r0) and 1e-12 < r0 < 1.0 - 1e-12:
                        out_r.append(float(r0))
                return out_r
            disc_q = B_q * B_q - 4.0 * A_q * C_q
            if not math.isfinite(disc_q) or disc_q < -1e-24 * scale_q * scale_q:
                return out_r
            sq_q = math.sqrt(max(disc_q, 0.0))
            q_num = -0.5 * (B_q + math.copysign(sq_q, B_q if B_q != 0.0 else 1.0))
            cands_q = [q_num / A_q, C_q / q_num] if abs(q_num) > 1e-30 else [-B_q / (2.0 * A_q)]
            for r_q in cands_q:
                if math.isfinite(r_q) and 1e-12 < r_q < 1.0 - 1e-12:
                    out_r.append(float(r_q))
            return out_r

        def _exact_deform_plane_and_extrema_ts(c_p: Nuxel, a_l: np.ndarray, b_l: np.ndarray) -> list[float]:
            """Closed-form roots & stationary points of `q_inv_ax(t)` for Barr-bent/tapered/undeformed cavities.

            Because Barr inverse taper only divides `(x, y)` by strictly positive `(sx, sy >= 0.05)`, the zeros
            of `q_inv_x(t)` and `q_inv_y(t)` are IDENTICAL to the zeros of post-inverse-bend `(p_x1(t), p_y1(t))`,
            which satisfy exact quadratic equations in `t`! Including their exact stationary points splits every
            bent-slot double crossing into strictly monotone opposite-signed brackets for `brentq`.
            """
            d_l = b_l - a_l
            ts_ex: list[float] = []
            kb_c = float(c_p.bend[0])
            if abs(kb_c) <= 1e-9:
                for ax_i in range(3):
                    if abs(float(d_l[ax_i])) > 1e-30:
                        t_ax = -float(a_l[ax_i]) / float(d_l[ax_i])
                        if 1e-12 < t_ax < 1.0 - 1e-12:
                            ts_ex.append(float(t_ax))
                return ts_ex
            alpha_c = float(c_p.bend[1])
            ca_c, sa_c = math.cos(alpha_c), math.sin(alpha_c)
            R_c = 1.0 / kb_c
            sgn_c = 1.0 if kb_c > 0.0 else -1.0
            u0_c = ca_c * float(a_l[0]) + sa_c * float(a_l[1])
            u1_c = ca_c * float(d_l[0]) + sa_c * float(d_l[1])
            v0_c = -sa_c * float(a_l[0]) + ca_c * float(a_l[1])
            v1_c = -sa_c * float(d_l[0]) + ca_c * float(d_l[1])
            z0_c, z1_c = float(a_l[2]), float(d_l[2])
            du0_c = sgn_c * (R_c - u0_c)
            du1_c = -sgn_c * u1_c
            # Exact z1(t) = 0 crossing
            if abs(z1_c) > 1e-30:
                tz0 = -z0_c / z1_c
                if 1e-12 < tz0 < 1.0 - 1e-12:
                    ts_ex.append(float(tz0))
            # Exact unique stationary point of r_abs(t) (and u1(t))
            q2_r = du1_c * du1_c + z1_c * z1_c
            q1_r = du0_c * du1_c + z0_c * z1_c
            q0_r = du0_c * du0_c + z0_c * z0_c
            if q2_r > 1e-30:
                t_rmin = -q1_r / q2_r
                if 1e-12 < t_rmin < 1.0 - 1e-12:
                    ts_ex.append(float(t_rmin))
            # Exact closed-form zeros AND stationary points of p_x1(t) and p_y1(t)
            for coeff_c, L0_c, L1_c in (
                (ca_c, ca_c * R_c - sa_c * v0_c, -sa_c * v1_c),
                (sa_c, sa_c * R_c + ca_c * v0_c, ca_c * v1_c),
            ):
                c2_c = coeff_c * coeff_c
                # Zeros: c2 * (q2*t^2 + 2*q1*t + q0) = (L0 + L1*t)^2
                ts_ex.extend(_solve_quad_unit(
                    c2_c * q2_r - L1_c * L1_c,
                    2.0 * (c2_c * q1_r - L0_c * L1_c),
                    c2_c * q0_r - L0_c * L0_c,
                ))
                # Stationary points: c2 * (q2*t + q1)^2 = L1^2 * (q2*t^2 + 2*q1*t + q0)
                if abs(L1_c) > 1e-30 and c2_c > 1e-30:
                    L1_sq = L1_c * L1_c
                    ts_ex.extend(_solve_quad_unit(
                        c2_c * q2_r * q2_r - L1_sq * q2_r,
                        2.0 * (c2_c * q2_r * q1_r - L1_sq * q1_r),
                        c2_c * q1_r * q1_r - L1_sq * q0_r,
                    ))
            return ts_ex

        pts_u = (1.0 - ts_u[:, None]) * pa[None, :] + ts_u[:, None] * pb[None, :]
        u17_sh = np.linspace(0.0, 1.0, 17, dtype=np.float64)
        for ci, c in enumerate(owned_cavs):
            # 1a. Exact world closest-point parameter to cavity center (100% rotation-invariant!)
            t_proj = float(np.clip(np.dot(c.pos - pa, ab) / ab2, 0.0, 1.0))
            if 1e-12 < t_proj < 1.0 - 1e-12:
                t_list.append(t_proj)
            # 1b. Exact normalized-ellipsoid closest-point parameter (exact for ellipsoids & undeformed thin slots!)
            Rc = quat_to_rotmat(c.quat)
            sz_c = np.maximum(np.asarray(c.size, dtype=np.float64), 1e-30)
            a_loc = (pa - c.pos) @ Rc
            b_loc = (pb - c.pos) @ Rc
            a_n = a_loc / sz_c
            b_n = b_loc / sz_c
            d_n = b_n - a_n
            dn2 = float(np.dot(d_n, d_n))
            t_ell = -1.0
            if dn2 > 1e-30:
                t_ell = float(np.clip(-np.dot(a_n, d_n) / dn2, 0.0, 1.0))
                if 1e-12 < t_ell < 1.0 - 1e-12:
                    t_list.append(t_ell)
            ts_plane_ex = _exact_deform_plane_and_extrema_ts(c, a_loc, b_loc)
            t_list.extend(ts_plane_ex)
            is_shell = float(c.shell) > 0.0
            is_ell_shape = (
                (not c.is_deformed())
                and abs(float(c.eps[0]) - 1.0) <= 1e-9
                and abs(float(c.eps[1]) - 1.0) <= 1e-9
            )
            # Shell cavities attain their minimum `c.sdf = -shell/2` on `d_solid == 0` (NOT at center `t_proj`).
            # Minimize the smooth underlying `d_solid(p(t))` first (splitting ANY double-crossing inside a single
            # grid interval into two guaranteed opposite-signed brackets!) AND solve every `d_solid == 0` root to 1e-14!
            if is_shell:
                sh_seed = list(ts_u) + list(ts_plane_ex)
                if 1e-12 < t_proj < 1.0 - 1e-12:
                    sh_seed.append(t_proj)
                if 1e-12 < t_ell < 1.0 - 1e-12:
                    sh_seed.append(t_ell)
                if (not c.is_deformed()) and dn2 > 1e-30:
                    bq = 2.0 * float(np.dot(a_n, d_n))
                    cq = float(np.dot(a_n, a_n)) - 1.0
                    for t_sh in _solve_quad_unit(dn2, bq, cq):
                        t_list.append(t_sh)
                        sh_seed.append(t_sh)
                c_solid = c.clone()
                c_solid.shell = 0.0
                ts_sh_s = np.asarray(sorted(set(sh_seed)), dtype=np.float64)
                pts_sh_s = (1.0 - ts_sh_s[:, None]) * pa[None, :] + ts_sh_s[:, None] * pb[None, :]
                ds_s = np.asarray(c_solid.sdf(pts_sh_s), dtype=np.float64).reshape(-1)
                # 5-round vectorized 17-pt zoom minimizing smooth `d_solid` (finds even sub-micron double crossings
                # AND external outer-shell grazing minima!)
                sh_min_ivs: list[tuple[float, float]] = []
                for j_s in range(1, len(ds_s) - 1):
                    if math.isfinite(float(ds_s[j_s])) and ds_s[j_s] <= ds_s[j_s - 1] and ds_s[j_s] <= ds_s[j_s + 1]:
                        sh_min_ivs.append((float(ts_sh_s[j_s - 1]), float(ts_sh_s[j_s + 1])))
                ii_gmin = int(np.argmin(np.where(np.isfinite(ds_s), ds_s, np.inf)))
                sh_min_ivs.append((float(ts_sh_s[max(ii_gmin - 1, 0)]), float(ts_sh_s[min(ii_gmin + 1, len(ts_sh_s) - 1)])))
                sh_min_ivs.append((float(ts_sh_s[0]), float(ts_sh_s[min(2, len(ts_sh_s) - 1)])))
                sh_min_ivs.append((float(ts_sh_s[max(0, len(ts_sh_s) - 3)]), float(ts_sh_s[-1])))
                sh_extra: list[float] = []
                uniq_sh_min: list[tuple[float, float]] = []
                seen_shm: set[tuple[int, int]] = set()
                for lo_s, hi_s in sh_min_ivs:
                    if hi_s - lo_s <= 1e-13:
                        continue
                    k_shm = (round(lo_s * 1e9), round(hi_s * 1e9))
                    if k_shm not in seen_shm:
                        seen_shm.add(k_shm)
                        uniq_sh_min.append((lo_s, hi_s))
                if uniq_sh_min:
                    lo_a = np.asarray([iv[0] for iv in uniq_sh_min], dtype=np.float64)
                    hi_a = np.asarray([iv[1] for iv in uniq_sh_min], dtype=np.float64)
                    for _ in range(7):
                        tg = lo_a[:, None] + (hi_a - lo_a)[:, None] * u17_sh[None, :]
                        pg = ((1.0 - tg[:, :, None]) * pa[None, None, :] + tg[:, :, None] * pb[None, None, :]).reshape(-1, 3)
                        dg = np.asarray(c_solid.sdf(pg), dtype=np.float64).reshape(len(lo_a), 17)
                        bj = np.argmin(np.where(np.isfinite(dg), dg, np.inf), axis=1)
                        lo_a = tg[np.arange(len(lo_a)), np.maximum(bj - 1, 0)]
                        hi_a = tg[np.arange(len(lo_a)), np.minimum(bj + 1, 16)]
                        if float(np.max(hi_a - lo_a)) <= 1e-13:
                            break
                    for t_m in 0.5 * (lo_a + hi_a):
                        if 1e-12 < float(t_m) < 1.0 - 1e-12:
                            sh_extra.append(float(t_m))
                            t_list.append(float(t_m))
                # Also zoom inner local maxima of `d_solid < 0` (catches internal inner-shell grazing!)
                if bool(np.any(np.isfinite(ds_s) & (ds_s < 0.0))):
                    sh_max_ivs: list[tuple[float, float]] = []
                    for j_s in range(1, len(ds_s) - 1):
                        if math.isfinite(float(ds_s[j_s])) and ds_s[j_s] < 0.0 and ds_s[j_s] >= ds_s[j_s - 1] and ds_s[j_s] >= ds_s[j_s + 1]:
                            sh_max_ivs.append((float(ts_sh_s[j_s - 1]), float(ts_sh_s[j_s + 1])))
                    if sh_max_ivs:
                        lo_m = np.asarray([iv[0] for iv in sh_max_ivs], dtype=np.float64)
                        hi_m = np.asarray([iv[1] for iv in sh_max_ivs], dtype=np.float64)
                        for _ in range(7):
                            tg = lo_m[:, None] + (hi_m - lo_m)[:, None] * u17_sh[None, :]
                            pg = ((1.0 - tg[:, :, None]) * pa[None, None, :] + tg[:, :, None] * pb[None, None, :]).reshape(-1, 3)
                            dg = np.asarray(c_solid.sdf(pg), dtype=np.float64).reshape(len(lo_m), 17)
                            bj = np.argmax(np.where(np.isfinite(dg), dg, -np.inf), axis=1)
                            lo_m = tg[np.arange(len(lo_m)), np.maximum(bj - 1, 0)]
                            hi_m = tg[np.arange(len(lo_m)), np.minimum(bj + 1, 16)]
                            if float(np.max(hi_m - lo_m)) <= 1e-13:
                                break
                        for t_mx in 0.5 * (lo_m + hi_m):
                            if 1e-12 < float(t_mx) < 1.0 - 1e-12:
                                sh_extra.append(float(t_mx))
                                t_list.append(float(t_mx))
                ts_sh_all = np.asarray(sorted(set(list(ts_sh_s) + sh_extra)), dtype=np.float64)
                pts_sh_all = (1.0 - ts_sh_all[:, None]) * pa[None, :] + ts_sh_all[:, None] * pb[None, :]
                ds_u = np.asarray(c_solid.sdf(pts_sh_all), dtype=np.float64).reshape(-1)
                s_prod_sh = ds_u[:-1] * ds_u[1:]
                for cj in np.flatnonzero(np.isfinite(s_prod_sh) & (s_prod_sh <= 0.0)):
                    t0 = float(ts_sh_all[int(cj)])
                    t1 = float(ts_sh_all[int(cj) + 1])
                    try:
                        tr = float(
                            brentq(
                                lambda tv, _cs=c_solid: float(_cs.sdf(((1.0 - tv) * pa + tv * pb).reshape(1, 3))[0]),
                                t0,
                                t1,
                                xtol=1e-14,
                                rtol=1e-14,
                                maxiter=60,
                            )
                        )
                        if 1e-12 < tr < 1.0 - 1e-12:
                            t_list.append(tr)
                    except (ValueError, RuntimeError):
                        pass

            is_exact_ell = is_ell_shape and (not is_shell)
            if not is_exact_ell:
                is_convex_undef = (not c.is_deformed()) and (not is_shell) and float(c.eps[0]) <= 1.0 and float(c.eps[1]) <= 1.0
                if is_convex_undef:
                    pad_box = sz_c + 2.0 * seg_len
                    seg_lo_l = np.minimum(a_loc, b_loc)
                    seg_hi_l = np.maximum(a_loc, b_loc)
                    if bool(np.any(seg_hi_l < -pad_box) or np.any(seg_lo_l > pad_box)):
                        continue
                active_non_ell_cavs.append(ci)
                # 1c-pre. Exact bracketed root-finding (`brentq`, xtol=1e-14) on sign-crossings of undeformed
                # local coordinates `q_inv(t) = 0` using `ts_cav` partitioned at all exact analytical extrema!
                ts_cav = np.asarray(sorted(set(list(ts_u) + ts_plane_ex)), dtype=np.float64) if ts_plane_ex else ts_u
                pts_cav = (1.0 - ts_cav[:, None]) * pa[None, :] + ts_cav[:, None] * pb[None, :] if ts_plane_ex else pts_u
                q_loc = (pts_cav - c.pos[None, :]) @ Rc
                q_inv = c.deform_inverse_local(q_loc) if c.is_deformed() else q_loc
                brs: list[tuple[float, float]] = []
                for ax in range(3):
                    vals = q_inv[:, ax]
                    s_prod = vals[:-1] * vals[1:]
                    cross_idx = np.flatnonzero(np.isfinite(s_prod) & (s_prod <= 0.0))
                    for cj in cross_idx:
                        v0 = float(vals[int(cj)])
                        v1 = float(vals[int(cj) + 1])
                        t0 = float(ts_cav[int(cj)])
                        t1 = float(ts_cav[int(cj) + 1])
                        brs.append((t0, t1))
                        if c.is_deformed():
                            try:
                                def _q_ax(tv: float, _c=c, _Rc=Rc, _ax=ax) -> float:
                                    ql = (((1.0 - tv) * pa + tv * pb) - _c.pos) @ _Rc
                                    return float(_c.deform_inverse_local(ql)[_ax])
                                tr = float(brentq(_q_ax, t0, t1, xtol=1e-14, rtol=1e-14, maxiter=60))
                                if 1e-12 < tr < 1.0 - 1e-12:
                                    t_list.append(tr)
                            except (ValueError, RuntimeError):
                                denom = v1 - v0
                                if abs(denom) > 1e-30:
                                    tc = t0 + (t1 - t0) * (-v0 / denom)
                                    if 1e-12 < tc < 1.0 - 1e-12:
                                        t_list.append(tc)
                        else:
                            denom = v1 - v0
                            if abs(denom) > 1e-30:
                                tc = t0 + (t1 - t0) * (-v0 / denom)
                                if 1e-12 < tc < 1.0 - 1e-12:
                                    t_list.append(tc)
                if brs:
                    cav_sign_brackets[ci] = brs

    ts_int = np.asarray(sorted(set(t for t in t_list if 1e-12 < t < 1.0 - 1e-12)), dtype=np.float64)
    ts_full = np.concatenate([[0.0], ts_int, [1.0]])
    seg_full = (1.0 - ts_full[:, None]) * pa[None, :] + ts_full[:, None] * pb[None, :]
    d_full = np.asarray(eval_fn(seg_full), dtype=np.float64).reshape(-1)
    d_int = d_full[1:-1]
    if len(d_int) > 0 and bool(np.any(np.isfinite(d_int) & (d_int > 0.0))):
        return True

    # 1c. Per-cavity batched vectorized 17-point zoom minimization of `c.sdf(p(t))` for active non-ellipsoidal/deformed/shell cavities
    if owned_cavs and active_non_ell_cavs:
        u17 = np.linspace(0.0, 1.0, 17, dtype=np.float64)
        for ci in active_non_ell_cavs:
            c = owned_cavs[ci]
            dc = np.asarray(c.sdf(seg_full), dtype=np.float64).reshape(-1)
            is_convex_undef = (not c.is_deformed()) and float(c.shell) <= 0.0 and float(c.eps[0]) <= 1.0 and float(c.eps[1]) <= 1.0
            intervals_c: list[tuple[float, float]] = list(cav_sign_brackets.get(ci, []))
            if is_convex_undef:
                ii = int(np.argmin(np.where(np.isfinite(dc), dc, np.inf)))
                intervals_c.append((float(ts_full[max(ii - 1, 0)]), float(ts_full[min(ii + 1, len(ts_full) - 1)])))
            else:
                for idx_i in range(1, len(dc) - 1):
                    if math.isfinite(float(dc[idx_i])) and dc[idx_i] <= dc[idx_i - 1] and dc[idx_i] <= dc[idx_i + 1]:
                        intervals_c.append((float(ts_full[idx_i - 1]), float(ts_full[idx_i + 1])))
                intervals_c.append((float(ts_full[0]), float(ts_full[min(2, len(ts_full) - 1)])))
                intervals_c.append((float(ts_full[max(0, len(ts_full) - 3)]), float(ts_full[-1])))
                for ti in np.argsort(np.where(np.isfinite(dc), dc, np.inf))[:2]:
                    ii = int(ti)
                    intervals_c.append((float(ts_full[max(ii - 1, 0)]), float(ts_full[min(ii + 1, len(ts_full) - 1)])))
            uniq_ivs: list[tuple[float, float]] = []
            seen_c: set[tuple[int, int]] = set()
            for lo_t, hi_t in intervals_c:
                if hi_t - lo_t <= 1e-12:
                    continue
                key_iv = (round(lo_t * 1e9), round(hi_t * 1e9))
                if key_iv not in seen_c:
                    seen_c.add(key_iv)
                    uniq_ivs.append((lo_t, hi_t))
            if uniq_ivs:
                lo_arr = np.asarray([iv[0] for iv in uniq_ivs], dtype=np.float64)
                hi_arr = np.asarray([iv[1] for iv in uniq_ivs], dtype=np.float64)
                for _ in range(5):
                    t_grid = lo_arr[:, None] + (hi_arr - lo_arr)[:, None] * u17[None, :]
                    pts_g = ((1.0 - t_grid[:, :, None]) * pa[None, None, :] + t_grid[:, :, None] * pb[None, None, :]).reshape(-1, 3)
                    dc_g = np.asarray(c.sdf(pts_g), dtype=np.float64).reshape(len(lo_arr), 17)
                    dc_safe = np.where(np.isfinite(dc_g), dc_g, np.inf)
                    best_j = np.argmin(dc_safe, axis=1)
                    best_t = t_grid[np.arange(len(lo_arr)), best_j]
                    in_t = (best_t > 1e-12) & (best_t < 1.0 - 1e-12)
                    if np.any(in_t):
                        bt_pts = (1.0 - best_t[in_t, None]) * pa[None, :] + best_t[in_t, None] * pb[None, :]
                        d_chk = np.asarray(eval_fn(bt_pts), dtype=np.float64).reshape(-1)
                        if bool(np.any(np.isfinite(d_chk) & (d_chk > 0.0))):
                            return True
                    j_lo = np.maximum(best_j - 1, 0)
                    j_hi = np.minimum(best_j + 1, 16)
                    lo_arr = t_grid[np.arange(len(lo_arr)), j_lo]
                    hi_arr = t_grid[np.arange(len(lo_arr)), j_hi]
                    if float(np.max(hi_arr - lo_arr)) <= 1e-10:
                        break

    # 2a. When `owned_cavs is None`, run 2-level vectorized empirical-slope near-zero bisection
    if not owned_cavs and len(ts_full) >= 3:
        cur_ts = ts_full
        cur_d = d_full
        for _ in range(2):
            dt_iv = np.diff(cur_ts)
            h_iv = np.maximum(seg_len * dt_iv, 1e-30)
            slopes = np.abs(np.diff(cur_d)) / h_iv
            fin_s = slopes[np.isfinite(slopes)]
            lip_est = max(2.5, 4.0 * float(np.max(fin_s))) if len(fin_s) > 0 else 2.5
            lip_est = min(lip_est, 200.0)
            f_max_iv = np.maximum(cur_d[:-1], cur_d[1:])
            plausible = np.isfinite(f_max_iv) & ((f_max_iv + lip_est * 0.5 * seg_len * dt_iv) > 0.0) & (dt_iv > 1e-10)
            if not np.any(plausible):
                break
            mids = 0.5 * (cur_ts[:-1][plausible] + cur_ts[1:][plausible])
            mid_pts = (1.0 - mids[:, None]) * pa[None, :] + mids[:, None] * pb[None, :]
            d_mids = np.asarray(eval_fn(mid_pts), dtype=np.float64).reshape(-1)
            if bool(np.any(np.isfinite(d_mids) & (d_mids > 0.0))):
                return True
            comb_t = np.concatenate([cur_ts, mids])
            comb_d = np.concatenate([cur_d, d_mids])
            ord_c = np.argsort(comb_t)
            cur_ts = comb_t[ord_c]
            cur_d = comb_d[ord_c]
        ts_full = cur_ts
        d_full = cur_d
        d_int = d_full[1:-1]

    # 2b. Batched vectorized 17-point zoom maximization on ALL interior local maxima + boundary intervals (ZERO cap!)
    if len(d_int) >= 1:
        local_max_idx: list[int] = []
        for idx_f in range(1, len(d_full) - 1):
            if math.isfinite(float(d_full[idx_f])) and d_full[idx_f] >= d_full[idx_f - 1] and d_full[idx_f] >= d_full[idx_f + 1]:
                local_max_idx.append(idx_f)

        max_dt = float(np.max(np.diff(ts_full))) if len(ts_full) >= 2 else 1.0
        finite_d = d_full[np.isfinite(d_full)]
        near_zero = (len(finite_d) > 0) and (float(np.max(finite_d)) + 2.5 * 0.5 * seg_len * max_dt > 0.0)
        if (not owned_cavs) or active_non_ell_cavs or local_max_idx or near_zero:
            cand_ivs: list[tuple[float, float]] = []
            for idx_f in local_max_idx:
                cand_ivs.append((float(ts_full[idx_f - 1]), float(ts_full[idx_f + 1])))
            cand_ivs.append((float(ts_full[0]), float(ts_full[min(2, len(ts_full) - 1)])))
            cand_ivs.append((float(ts_full[max(0, len(ts_full) - 3)]), float(ts_full[-1])))
            for ti in np.argsort(np.where(np.isfinite(d_int), d_int, -np.inf))[::-1][:2]:
                idx_f = int(ti) + 1
                cand_ivs.append((float(ts_full[idx_f - 1]), float(ts_full[idx_f + 1])))
            uniq_ivs2: list[tuple[float, float]] = []
            seen_iv: set[tuple[int, int]] = set()
            for lo_t, hi_t in cand_ivs:
                if hi_t - lo_t <= 1e-12:
                    continue
                key_iv = (round(lo_t * 1e9), round(hi_t * 1e9))
                if key_iv not in seen_iv:
                    seen_iv.add(key_iv)
                    uniq_ivs2.append((lo_t, hi_t))
            if uniq_ivs2:
                u17 = np.linspace(0.0, 1.0, 17, dtype=np.float64)
                lo_arr = np.asarray([iv[0] for iv in uniq_ivs2], dtype=np.float64)
                hi_arr = np.asarray([iv[1] for iv in uniq_ivs2], dtype=np.float64)
                for _ in range(5):
                    t_grid = lo_arr[:, None] + (hi_arr - lo_arr)[:, None] * u17[None, :]
                    pts_g = ((1.0 - t_grid[:, :, None]) * pa[None, None, :] + t_grid[:, :, None] * pb[None, None, :]).reshape(-1, 3)
                    df_g = np.asarray(eval_fn(pts_g), dtype=np.float64).reshape(len(lo_arr), 17)
                    valid_int = (t_grid > 1e-12) & (t_grid < 1.0 - 1e-12) & np.isfinite(df_g)
                    if bool(np.any(valid_int & (df_g > 0.0))):
                        return True
                    df_safe = np.where(valid_int, df_g, -np.inf)
                    best_j = np.argmax(df_safe, axis=1)
                    j_lo = np.maximum(best_j - 1, 0)
                    j_hi = np.minimum(best_j + 1, 16)
                    lo_arr = t_grid[np.arange(len(lo_arr)), j_lo]
                    hi_arr = t_grid[np.arange(len(lo_arr)), j_hi]
                    if float(np.max(hi_arr - lo_arr)) <= 1e-10:
                        break
    return False


def _cluster_witness_points(
    pts: np.ndarray,
    d_vals: np.ndarray,
    min_sep: float,
    max_w: int = 16,
    eval_fn: Any = None,
    char_scale: float | None = None,
    owned_cavs: list[Nuxel] | None = None,
    *,
    smooth_k: float | None = None,
    solid_prim: Nuxel | None = None,
) -> tuple[tuple[float, float, float], ...]:
    """Select canonically ordered, cavity-aware negative-SDF witness points.

    - Canonical collision-free sort (scale-normalized rounded key + exact raw float tie-breakers, `-0.0`
      canonicalized to `+0.0`) guarantees bit-exact permutation invariance even below `1e-11`.
    - Strictly `O(M)` worst-case coincident-point dedup (exact tuple set + 3D spatial grid hash at cell size
      `r_coinc`, never materializing `O(M^2)` pairs).
    - When `eval_fn is not None`, builds material-connected components via k-NN Kruskal Union-Find + transitive
      diverse-bridge Stage B component merging. Fast safe-edge certification is enabled ONLY when `smooth_k`
      and `solid_prim` are explicitly provided AND every cavity satisfies exact smooth-union (`ln(M)/k` +
      `smax` margin) and aspect-ratio/taper-Jacobian slope bounds; otherwise every Kruskal union is verified
      directly by `_segment_has_cavity_barrier`.
    - Stage 1 guarantees >= 1 seed witness per discovered component (using canonical FPS when `n_comp > max_w`);
      Stage 2 skips already-chosen indices and fills up to `max_w` with spatially separated (`>= min_sep`) points.
    """
    min_sep_f = float(min_sep)
    if not math.isfinite(min_sep_f) or min_sep_f < 0.0:
        raise ValueError(f"min_sep must be finite and >= 0, got {min_sep!r}")
    neg = np.isfinite(d_vals) & (d_vals < -LIVE_SDF_TOL)
    if not np.any(neg) or max_w <= 0:
        return ()
    p_raw = np.asarray(pts[neg], dtype=np.float64).reshape(-1, 3)
    p_raw = np.where(p_raw == 0.0, 0.0, p_raw)
    d_raw = np.asarray(d_vals[neg], dtype=np.float64).reshape(-1)
    r2_sep = min_sep_f * min_sep_f
    scale_ref = max(float(char_scale) if char_scale is not None else (min_sep_f / 0.15 if min_sep_f > 0.0 else 1.0), 1e-30)

    # Collision-free scale-invariant canonical ordering (exact raw floats break ANY rounding tie!)
    order = sorted(
        range(len(p_raw)),
        key=lambda i: (
            round(float(d_raw[i]) / scale_ref, 10),
            round(float(p_raw[i, 0]) / scale_ref, 10),
            round(float(p_raw[i, 1]) / scale_ref, 10),
            round(float(p_raw[i, 2]) / scale_ref, 10),
            float(d_raw[i]),
            float(p_raw[i, 0]),
            float(p_raw[i, 1]),
            float(p_raw[i, 2]),
        ),
    )

    # Strictly O(M) worst-case coincident deduplication (`<= 1e-12 * scale_ref`) BEFORE BOTH branches so even
    # `eval_fn=None` with `min_sep=0` never emits duplicate witness coordinates!
    P_ord = p_raw[order]
    D_ord = d_raw[order]
    r_coinc = 1e-12 * scale_ref
    seen_exact: set[tuple[float, float, float]] = set()
    ex_idx: list[int] = []
    for i in range(len(P_ord)):
        k_pt = (float(P_ord[i, 0]), float(P_ord[i, 1]), float(P_ord[i, 2]))
        if k_pt not in seen_exact:
            seen_exact.add(k_pt)
            ex_idx.append(i)
    P_ex = P_ord[ex_idx]
    D_ex = D_ord[ex_idx]
    if len(P_ex) > 1 and r_coinc > 0.0:
        r2_c = r_coinc * r_coinc
        p_ref = P_ex[0]
        grid_cells: dict[tuple[int, int, int], list[int]] = {}
        kept_i: list[int] = []
        for i in range(len(P_ex)):
            pt = P_ex[i]
            cx = math.floor(float(pt[0] - p_ref[0]) / r_coinc)
            cy = math.floor(float(pt[1] - p_ref[1]) / r_coinc)
            cz = math.floor(float(pt[2] - p_ref[2]) / r_coinc)
            dup = False
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        bucket = grid_cells.get((cx + dx, cy + dy, cz + dz))
                        if bucket:
                            for prev_i in bucket:
                                d0 = float(pt[0] - P_ex[prev_i, 0])
                                d1 = float(pt[1] - P_ex[prev_i, 1])
                                d2 = float(pt[2] - P_ex[prev_i, 2])
                                if d0 * d0 + d1 * d1 + d2 * d2 <= r2_c:
                                    dup = True
                                    break
                        if dup:
                            break
                    if dup:
                        break
                if dup:
                    break
            if not dup:
                kept_i.append(i)
                grid_cells.setdefault((cx, cy, cz), []).append(i)
        P = P_ex[kept_i]
        D_pts = D_ex[kept_i]
    else:
        P = P_ex
        D_pts = D_ex
    M = len(P)
    if M == 1:
        return ((float(P[0, 0]), float(P[0, 1]), float(P[0, 2])),)

    if eval_fn is None:
        chosen_simple: list[np.ndarray] = []
        for idx in range(M):
            cand = P[idx]
            if all(float(np.sum((cand - w) ** 2)) >= r2_sep for w in chosen_simple):
                chosen_simple.append(cand)
                if len(chosen_simple) >= max_w:
                    break
        chosen_simple.sort(key=lambda w: (float(w[0]), float(w[1]), float(w[2])))
        return tuple((float(w[0]), float(w[1]), float(w[2])) for w in chosen_simple)

    # Union-Find over canonical vertices `0..M-1`
    parent = list(range(M))

    def _uf_find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _uf_union(a: int, b: int) -> bool:
        ra, rb = _uf_find(a), _uf_find(b)
        if ra == rb:
            return False
        if ra < rb:
            parent[rb] = ra
        else:
            parent[ra] = rb
        return True

    def _fast_screen_edges(pa_arr: np.ndarray, pb_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        ab_arr = pb_arr - pa_arr
        ab2_s = np.maximum(np.sum(ab_arr * ab_arr, axis=1), 1e-30)
        t_cols_loc: list[np.ndarray] = [
            np.full(len(pa_arr), tf, dtype=np.float64)
            for tf in np.linspace(0.0, 1.0, 19, dtype=np.float64)[1:-1]
        ]
        if owned_cavs:
            for c in owned_cavs:
                t_cols_loc.append(np.clip(np.sum((c.pos[None, :] - pa_arr) * ab_arr, axis=1) / ab2_s, 0.0, 1.0))
                Rc = quat_to_rotmat(c.quat)
                sz_c = np.maximum(np.asarray(c.size, dtype=np.float64), 1e-30)
                an = ((pa_arr - c.pos[None, :]) @ Rc) / sz_c[None, :]
                bn = ((pb_arr - c.pos[None, :]) @ Rc) / sz_c[None, :]
                dn = bn - an
                dn2 = np.maximum(np.sum(dn * dn, axis=1), 1e-30)
                t_cols_loc.append(np.clip(-np.sum(an * dn, axis=1) / dn2, 0.0, 1.0))
        t_mat_loc = np.column_stack(t_cols_loc)
        p_pts = ((1.0 - t_mat_loc[:, :, None]) * pa_arr[:, None, :] + t_mat_loc[:, :, None] * pb_arr[:, None, :]).reshape(-1, 3)
        d_pr = np.asarray(eval_fn(p_pts), dtype=np.float64).reshape(len(pa_arr), t_mat_loc.shape[1])
        blocked = np.any(np.isfinite(d_pr) & (d_pr > 0.0), axis=1)
        return blocked, d_pr, p_pts, t_mat_loc

    # Stage A: Build k-NN candidate edges (canonical Kruskal order: shortest edges first!)
    k_nn = min(M, 8)
    tree = cKDTree(P)
    _, nn_idx = tree.query(P, k=k_nn)
    if k_nn == 1:
        nn_idx = nn_idx[:, None]
    edge_set: set[tuple[int, int]] = set()
    for i in range(M):
        for j_val in nn_idx[i]:
            j = int(j_val)
            if j == i or j < 0 or j >= M:
                continue
            u, v = (i, j) if i < j else (j, i)
            edge_set.add((u, v))
    edges_arr = np.asarray(sorted(edge_set), dtype=np.int64)
    if len(edges_arr) > 0:
        pa_e = P[edges_arr[:, 0]]
        pb_e = P[edges_arr[:, 1]]
        ab_e = pb_e - pa_e
        ab2_e = np.sum(ab_e * ab_e, axis=1)
        e_order = sorted(range(len(edges_arr)), key=lambda ei: (float(ab2_e[ei]), int(edges_arr[ei, 0]), int(edges_arr[ei, 1])))
        edges_arr = edges_arr[e_order]
        pa_e = pa_e[e_order]
        pb_e = pb_e[e_order]
        ab2_safe = np.maximum(ab2_e[e_order], 1e-30)

        fast_blocked, d_probe, _, _ = _fast_screen_edges(pa_e, pb_e)

        # Rigorous Mean-Value-Theorem safe-edge certification: ONLY active when BOTH `smooth_k` AND `solid_prim`
        # are explicitly provided and all primitives are non-bent (`bend == 0`, `shell == 0`, `|taper| <= 0.5`,
        # `0.05 <= eps <= 2.0`). From `Nuxel._sdf_undeformed_local`:
        #   |drho/du_i| = rho^2 * w^(1-e1/2) * rx^(p-1) * d_xy^(e2/2-1) / a_i <= rho^2 / a_i (for all e1,e2 in (0,2]),
        # and rho(u) <= ||size||_2 everywhere, so:
        #   - On every cavity exterior (`d_c >= 0` => `r >= rho`), `||grad_undef d_c||_2 <= 1 + ||size_c||_2 * ||1/size_c||_2`.
        #   - On the solid interior (`r_undef >= r_min_def / (1 + tap_s)`),
        #     `||grad_undef d_s||_2 <= 1 + (||size_s||_2^2 / r_min_undef) * ||1/size_s||_2`.
        # Multiplying by exact Frobenius upper bound `||J_taper||_F` yields a proven global Lipschitz bound
        # `L_eval >= max(||grad d_s||, max_i ||grad d_ci||) >= ||grad eval_fn||` on `{eval_fn <= 0}`, so
        # `max_d_all + L_eval * h_half < 0` mathematically precludes any zero crossing on `[0, 1]`!
        safe_certified = np.zeros(len(edges_arr), dtype=bool)
        if (
            owned_cavs
            and smooth_k is not None
            and math.isfinite(float(smooth_k))
            and float(smooth_k) > 0.0
            and solid_prim is not None
            and abs(float(solid_prim.bend[0])) <= 1e-9
            and abs(float(solid_prim.taper[0])) <= 0.5
            and abs(float(solid_prim.taper[1])) <= 0.5
            and 0.05 <= float(solid_prim.eps[0]) <= 2.0
            and 0.05 <= float(solid_prim.eps[1]) <= 2.0
            and float(solid_prim.shell) <= 0.0
            and float(np.min(solid_prim.size)) >= 1e-9
            and all(
                abs(float(c.bend[0])) <= 1e-9
                and abs(float(c.taper[0])) <= 0.5
                and abs(float(c.taper[1])) <= 0.5
                and 0.05 <= float(c.eps[0]) <= 2.0
                and 0.05 <= float(c.eps[1]) <= 2.0
                and float(c.shell) <= 0.0
                and float(np.min(c.size)) >= 1e-9
                for c in owned_cavs
            )
        ):
            seg_len_e = np.sqrt(ab2_safe)
            h_half_e = seg_len_e / 36.0  # exact half-interval for 17 uniform interior probes + 2 endpoints (dt = 1/18)
            d_end_max = np.maximum(D_pts[edges_arr[:, 0]], D_pts[edges_arr[:, 1]])
            max_d_u17 = np.max(np.where(np.isfinite(d_probe[:, :17]), d_probe[:, :17], np.inf), axis=1)
            max_d_all = np.maximum(d_end_max, max_d_u17)

            def _taper_jac_bound(prim: Nuxel) -> np.ndarray:
                tap_p = max(abs(float(prim.taper[0])), abs(float(prim.taper[1])))
                if tap_p <= 1e-9:
                    return np.ones(len(edges_arr), dtype=np.float64)
                sx_min = max(0.05, 1.0 - tap_p)
                az_p = max(float(prim.size[2]), 1e-30)
                r_edge_max = np.maximum(
                    np.linalg.norm(pa_e - prim.pos[None, :], axis=1),
                    np.linalg.norm(pb_e - prim.pos[None, :], axis=1),
                )
                shear = r_edge_max * tap_p / (az_p * sx_min * sx_min)
                return np.sqrt(1.0 + 2.0 / (sx_min * sx_min) + 2.0 * shear * shear)

            # Solid exact Lipschitz bound using exact segment minimum distance `r_min_undef_s`
            s_sz_v = np.maximum(np.asarray(solid_prim.size, dtype=np.float64), 1e-30)
            s_min_v = float(np.min(s_sz_v))
            rho_max_s = float(np.linalg.norm(s_sz_v))
            inv_sz_s = float(np.linalg.norm(1.0 / s_sz_v))
            tap_s = max(abs(float(solid_prim.taper[0])), abs(float(solid_prim.taper[1])))
            ab_ord = pb_e - pa_e
            t_cls_s = np.clip(np.sum((solid_prim.pos[None, :] - pa_e) * ab_ord, axis=1) / ab2_safe, 0.0, 1.0)
            cls_s = pa_e + t_cls_s[:, None] * ab_ord
            r_min_undef_s = np.linalg.norm(cls_s - solid_prim.pos[None, :], axis=1) / (1.0 + tap_s)
            min_r_s_ok = r_min_undef_s >= max(1e-9, 1e-6 * s_min_v)
            r_safe_s = np.maximum(r_min_undef_s, 1e-30)
            lip_eval_e = 1.02 * (1.0 + (rho_max_s * rho_max_s / r_safe_s) * inv_sz_s) * _taper_jac_bound(solid_prim)

            for c in owned_cavs:
                c_sz_v = np.maximum(np.asarray(c.size, dtype=np.float64), 1e-30)
                rho_max_c = float(np.linalg.norm(c_sz_v))
                inv_sz_c = float(np.linalg.norm(1.0 / c_sz_v))
                # On `{eval_fn <= 0}`, `d_c >= 0` (`r_undef >= rho`), so `||grad_undef d_c|| <= 1 + rho_max_c * inv_sz_c`!
                lip_c_e = 1.02 * (1.0 + rho_max_c * inv_sz_c) * _taper_jac_bound(c)
                lip_eval_e = np.maximum(lip_eval_e, lip_c_e)

            safe_certified = (~fast_blocked) & min_r_s_ok & ((max_d_all + lip_eval_e * h_half_e) < 0.0)

        # Kruskal merges: certified edges merge in O(1); all others verified by exact `_segment_has_cavity_barrier`!
        for ei in np.flatnonzero(~fast_blocked):
            idx_e = int(ei)
            u = int(edges_arr[idx_e, 0])
            v = int(edges_arr[idx_e, 1])
            if _uf_find(u) == _uf_find(v):
                continue
            if safe_certified[idx_e] or not _segment_has_cavity_barrier(P[u], P[v], eval_fn, owned_cavs):
                _uf_union(u, v)

    # Stage B: Diverse-bridge transitive component merge pass (handles occluded closest pairs cleanly!)
    while True:
        comp_map: dict[int, list[int]] = {}
        for i in range(M):
            comp_map.setdefault(_uf_find(i), []).append(i)
        roots = sorted(comp_map.keys())
        n_comp = len(roots)
        if n_comp <= 1:
            break
        tier1_pairs: set[tuple[int, int]] | None = None
        if n_comp <= 48:
            pair_list = [(a, b) for a in range(n_comp) for b in range(a + 1, n_comp)]
        else:
            rep_pts = np.vstack([P[comp_map[r][0]] for r in roots])
            rep_tree = cKDTree(rep_pts)
            _, r_nn = rep_tree.query(rep_pts, k=min(n_comp, 16))
            pair_set: set[tuple[int, int]] = set()
            for a in range(n_comp):
                for b_val in r_nn[a]:
                    b = int(b_val)
                    if b != a:
                        pair_set.add((a, b) if a < b else (b, a))
            tier1_pairs = pair_set
            pair_list = sorted(pair_set)

        comp_trees = [cKDTree(P[comp_map[r]]) for r in roots]

        def _diverse_verts(idxs: list[int], max_n: int = 16) -> list[int]:
            if len(idxs) <= max_n:
                return idxs
            sub_p = P[idxs]
            picks_list: list[int] = [0]
            seen_p: set[int] = {0}
            for ax_d in range(3):
                for ex_i in (int(np.argmin(sub_p[:, ax_d])), int(np.argmax(sub_p[:, ax_d]))):
                    if ex_i not in seen_p and len(picks_list) < max_n:
                        seen_p.add(ex_i)
                        picks_list.append(ex_i)
            # Canonical farthest-point sampling (FPS) fills remaining slots uniformly across arbitrary rotated shapes
            min_d2 = np.min(
                np.stack([np.sum((sub_p - sub_p[pi]) ** 2, axis=1) for pi in picks_list], axis=0),
                axis=0,
            )
            while len(picks_list) < max_n:
                min_d2[picks_list] = -1.0
                nxt = int(np.argmax(min_d2))
                if min_d2[nxt] <= 0.0 or nxt in seen_p:
                    break
                seen_p.add(nxt)
                picks_list.append(nxt)
                d2_new = np.sum((sub_p - sub_p[nxt]) ** 2, axis=1)
                min_d2 = np.minimum(min_d2, d2_new)
            return [idxs[k_i] for k_i in sorted(picks_list)[:max_n]]

        bridge_edges: set[tuple[int, int]] = set()
        for a, b in pair_list:
            idxs_a = comp_map[roots[a]]
            idxs_b = comp_map[roots[b]]
            if len(idxs_a) * len(idxs_b) <= 256:
                for u_i in idxs_a:
                    for v_i in idxs_b:
                        bridge_edges.add((u_i, v_i) if u_i < v_i else (v_i, u_i))
            else:
                # Tier 1: Full 16x16 extremal/FPS cross-pairs + ALL vertex-to-nearest-neighbor bridges (O(|C_a|+|C_b|))!
                sel_a_x = _diverse_verts(idxs_a, 16)
                sel_b_x = _diverse_verts(idxs_b, 16)
                for u_i in sel_a_x:
                    for v_i in sel_b_x:
                        bridge_edges.add((u_i, v_i) if u_i < v_i else (v_i, u_i))
                _, nn_b = comp_trees[b].query(P[idxs_a], k=1)
                for u_i, nb_i in zip(idxs_a, nn_b):
                    v_i = idxs_b[int(nb_i)]
                    bridge_edges.add((u_i, v_i) if u_i < v_i else (v_i, u_i))
                _, nn_a = comp_trees[a].query(P[idxs_b], k=1)
                for v_i, na_i in zip(idxs_b, nn_a):
                    u_i = idxs_a[int(na_i)]
                    bridge_edges.add((u_i, v_i) if u_i < v_i else (v_i, u_i))

        def _try_bridge_batch(cand_edges: list[tuple[int, int]]) -> bool:
            if not cand_edges:
                return False
            arr = np.asarray(cand_edges, dtype=np.int64)
            pa_c = P[arr[:, 0]]
            pb_c = P[arr[:, 1]]
            d2_c = np.sum((pb_c - pa_c) ** 2, axis=1)
            ord_c = sorted(range(len(arr)), key=lambda bi: (float(d2_c[bi]), int(arr[bi, 0]), int(arr[bi, 1])))
            arr = arr[ord_c]
            pa_c = pa_c[ord_c]
            pb_c = pb_c[ord_c]
            did_merge = False
            # Chunked vectorized fast screen (stops early per pair once connected!)
            for ch_s in range(0, len(arr), 512):
                ch_e = min(ch_s + 512, len(arr))
                sub_arr = arr[ch_s:ch_e]
                alive_e = np.array([_uf_find(int(u)) != _uf_find(int(v)) for u, v in sub_arr], dtype=bool)
                if not np.any(alive_e):
                    continue
                sub_arr = sub_arr[alive_e]
                blk, _, _, _ = _fast_screen_edges(P[sub_arr[:, 0]], P[sub_arr[:, 1]])
                for bi in np.flatnonzero(~blk):
                    u_best = int(sub_arr[int(bi), 0])
                    v_best = int(sub_arr[int(bi), 1])
                    if _uf_find(u_best) == _uf_find(v_best):
                        continue
                    if not _segment_has_cavity_barrier(P[u_best], P[v_best], eval_fn, owned_cavs):
                        _uf_union(u_best, v_best)
                        did_merge = True
            return did_merge

        merged_any = _try_bridge_batch(sorted(bridge_edges))
        if not merged_any:
            # Tier 2 mathematically complete, strict O(1)-memory streaming fallback across EVERY unmerged pair
            # `(C_a, C_b)` (no O(C^2) pair list materialization; NEVER skips unchecked small pairs when n_comp > 48!).
            buf_u: list[int] = []
            buf_v: list[int] = []

            def _flush_small_buf() -> bool:
                if not buf_u:
                    return False
                uu_b = np.asarray(buf_u, dtype=np.int64)
                vv_b = np.asarray(buf_v, dtype=np.int64)
                buf_u.clear()
                buf_v.clear()
                alive_b = np.array([_uf_find(int(u_x)) != _uf_find(int(v_x)) for u_x, v_x in zip(uu_b, vv_b)], dtype=bool)
                if not np.any(alive_b):
                    return False
                uu_b = uu_b[alive_b]
                vv_b = vv_b[alive_b]
                blk_b, _, _, _ = _fast_screen_edges(P[uu_b], P[vv_b])
                did_m = False
                for bi in np.flatnonzero(~blk_b):
                    u_best = int(uu_b[int(bi)])
                    v_best = int(vv_b[int(bi)])
                    if _uf_find(u_best) == _uf_find(v_best):
                        continue
                    if not _segment_has_cavity_barrier(P[u_best], P[v_best], eval_fn, owned_cavs):
                        _uf_union(u_best, v_best)
                        did_m = True
                return did_m

            for a in range(n_comp):
                ra_c = roots[a]
                idxs_a = comp_map[ra_c]
                len_a = len(idxs_a)
                for b in range(a + 1, n_comp):
                    rb_c = roots[b]
                    if _uf_find(ra_c) == _uf_find(rb_c):
                        continue
                    idxs_b = comp_map[rb_c]
                    prod_ab = len_a * len(idxs_b)
                    # Skip ONLY small pairs that were exhaustively checked in Tier 1!
                    if prod_ab <= 256 and (tier1_pairs is None or (a, b) in tier1_pairs):
                        continue
                    if prod_ab <= 256:
                        for u_i in idxs_a:
                            for v_i in idxs_b:
                                buf_u.append(u_i)
                                buf_v.append(v_i)
                                if len(buf_u) >= 1024:
                                    if _flush_small_buf():
                                        merged_any = True
                        continue
                    # Flush small buffer before large-pair block screen
                    if buf_u and _flush_small_buf():
                        merged_any = True
                        if _uf_find(ra_c) == _uf_find(rb_c):
                            continue
                    # Stream in 32 x 32 (= 1,024) vectorized blocks directly from Python slices (strict O(1) memory!)
                    pair_merged = False
                    for ia0 in range(0, len_a, 32):
                        if pair_merged:
                            break
                        sub_a = np.asarray(idxs_a[ia0:ia0 + 32], dtype=np.int64)
                        for ib0 in range(0, len(idxs_b), 32):
                            sub_b = np.asarray(idxs_b[ib0:ib0 + 32], dtype=np.int64)
                            uu = np.repeat(sub_a, len(sub_b))
                            vv = np.tile(sub_b, len(sub_a))
                            blk, _, _, _ = _fast_screen_edges(P[uu], P[vv])
                            for bi in np.flatnonzero(~blk):
                                u_best = int(uu[int(bi)])
                                v_best = int(vv[int(bi)])
                                if not _segment_has_cavity_barrier(P[u_best], P[v_best], eval_fn, owned_cavs):
                                    _uf_union(u_best, v_best)
                                    merged_any = True
                                    pair_merged = True
                                    break
                            if pair_merged:
                                break
            if buf_u and _flush_small_buf():
                merged_any = True
        if not merged_any:
            break

    # Final canonical components: each component's canonical seed is its minimum index (deepest SDF, canonical tie-break)
    final_map: dict[int, list[int]] = {}
    for i in range(M):
        final_map.setdefault(_uf_find(i), []).append(i)
    comp_seeds = [min(idxs) for idxs in final_map.values()]
    comp_seeds.sort()

    # Stage 1: Component-first coverage (EVERY discovered component gets >= 1 witness before Stage 2 NMS!)
    chosen: list[np.ndarray] = []
    chosen_idx: set[int] = set()
    if len(comp_seeds) <= max_w:
        for s_idx in comp_seeds:
            chosen.append(P[s_idx])
            chosen_idx.add(s_idx)
    else:
        # Farthest-point selection across component seeds (spreads witnesses across all 3D regions, canonical tie-break!)
        seed_pts = P[comp_seeds]
        selected_c = [0]
        min_d2 = np.sum((seed_pts - seed_pts[0][None, :]) ** 2, axis=1)
        min_d2[0] = -1.0
        for _ in range(max_w - 1):
            nxt = int(np.argmax(min_d2))
            selected_c.append(nxt)
            d2_new = np.sum((seed_pts - seed_pts[nxt][None, :]) ** 2, axis=1)
            min_d2 = np.minimum(min_d2, d2_new)
            min_d2[nxt] = -1.0
        for ci in selected_c:
            chosen.append(seed_pts[ci])
            chosen_idx.add(comp_seeds[ci])

    # Stage 2: Fill remaining capacity up to `max_w` with canonically ordered spatially separated (`>= min_sep`) points
    if len(chosen) < max_w:
        for idx in range(M):
            if len(chosen) >= max_w:
                break
            if idx in chosen_idx:
                continue
            cand = P[idx]
            if all(float(np.sum((cand - w) ** 2)) >= r2_sep for w in chosen):
                chosen.append(cand)
                chosen_idx.add(idx)

    # Canonical coordinate sort so witness list order is strictly independent of search order
    chosen.sort(key=lambda w: (float(w[0]), float(w[1]), float(w[2])))
    return tuple((float(w[0]), float(w[1]), float(w[2])) for w in chosen)


def _find_live_material_witnesses(s: Nuxel, cavs: list[Nuxel], k: float) -> tuple[tuple[float, float, float], ...]:
    """Return spatially separated 3D witnesses `(x, y, z)` where `_eval_part_sdf_v25 < -LIVE_SDF_TOL`, or `()` if empty."""
    owned = sorted(
        [c for c in cavs if c.parent_pid is None or c.parent_pid == s.pid],
        key=_prim_canonical_sort_key,
    )
    k_eff = float(k)
    if not math.isfinite(k_eff) or k_eff <= 0.0:
        raise ValueError(f"smooth_min_k must be finite and > 0, got {k!r}")
    if not owned:
        # Fast center shortcut ONLY when `s` is non-shell AND `s.pos` genuinely lies strictly inside material (`< -LIVE_SDF_TOL`)!
        d_ctr = float(np.asarray(s.sdf(np.asarray(s.pos, dtype=np.float64).reshape(1, 3)), dtype=np.float64).reshape(-1)[0])
        if float(s.shell) <= 0.0 and math.isfinite(d_ctr) and d_ctr < -LIVE_SDF_TOL:
            return ((float(s.pos[0]), float(s.pos[1]), float(s.pos[2])),)
        # For shell primitives (`s.shell > 0`) or strongly bent solids where `s.pos` lies outside material,
        # sample canonical mid-surface directions (where `d_solid == 0 => s.sdf == -shell/2 < 0`).
        R0 = quat_to_rotmat(s.quat)
        inv_s3 = 1.0 / math.sqrt(3.0)
        u14 = np.array([
            [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0], [0.0, 0.0, -1.0],
            [inv_s3, inv_s3, inv_s3], [inv_s3, inv_s3, -inv_s3],
            [inv_s3, -inv_s3, inv_s3], [inv_s3, -inv_s3, -inv_s3],
            [-inv_s3, inv_s3, inv_s3], [-inv_s3, inv_s3, -inv_s3],
            [-inv_s3, -inv_s3, inv_s3], [-inv_s3, -inv_s3, -inv_s3],
        ], dtype=np.float64)
        e1_0 = float(np.clip(s.eps[0], 0.08, 2.0))
        e2_0 = float(np.clip(s.eps[1], 0.08, 2.0))
        r_mid = _sq_radial_scale_from_dirs(u14, e1_0, e2_0)
        p_loc0 = np.column_stack([
            (float(s.size[0]) * r_mid) * u14[:, 0],
            (float(s.size[1]) * r_mid) * u14[:, 1],
            (float(s.size[2]) * r_mid) * u14[:, 2],
        ])
        if s.is_deformed():
            p_loc0 = s.deform_forward_local(p_loc0)
        p_w0 = p_loc0 @ R0.T + s.pos[None, :]
        d_w0 = np.asarray(s.sdf(p_w0), dtype=np.float64).reshape(-1)
        min_sz0 = max(float(np.min(s.size)), 1e-7)
        return _cluster_witness_points(p_w0, d_w0, min_sep=max(1e-7, 0.15 * min_sz0), max_w=24, eval_fn=None, char_scale=min_sz0)
    min_sz = max(float(np.min(s.size)), 1e-7)
    max_sz = max(float(np.max(s.size)), 1e-7)
    min_sep = max(1e-7, 0.15 * min_sz)
    cand_pts: list[np.ndarray] = []
    cand_d: list[np.ndarray] = []

    def _part_eval(q: np.ndarray) -> np.ndarray:
        return _eval_part_sdf_v25(s, owned, q, k_eff)

    def _project_dirs_to_prim_surface(prim: Nuxel, dirs_world: np.ndarray) -> np.ndarray:
        Rp = quat_to_rotmat(prim.quat)
        u_loc = dirs_world @ Rp
        un = np.linalg.norm(u_loc, axis=1, keepdims=True)
        u_loc = u_loc / np.maximum(un, 1e-12)
        e1p = float(np.clip(prim.eps[0], 0.08, 2.0))
        e2p = float(np.clip(prim.eps[1], 0.08, 2.0))
        r_ex = _sq_radial_scale_from_dirs(u_loc, e1p, e2p)
        p_loc = np.column_stack([
            (float(prim.size[0]) * r_ex) * u_loc[:, 0],
            (float(prim.size[1]) * r_ex) * u_loc[:, 1],
            (float(prim.size[2]) * r_ex) * u_loc[:, 2],
        ])
        if prim.is_deformed():
            p_loc = prim.deform_forward_local(p_loc)
        return p_loc @ Rp.T + prim.pos[None, :]

    # Tier 1: interior 5x5x5 lattice + center
    g = np.linspace(-0.85, 0.85, 5, dtype=np.float64)
    ux, uy, uz = np.meshgrid(g, g, g, indexing="ij")
    pts_loc = np.column_stack([
        ux.ravel() * float(s.size[0]),
        uy.ravel() * float(s.size[1]),
        uz.ravel() * float(s.size[2]),
    ])
    if s.is_deformed():
        pts_loc = s.deform_forward_local(pts_loc)
    R = quat_to_rotmat(s.quat)
    pts_w = np.vstack([pts_loc @ R.T + s.pos[None, :], s.pos[None, :]])
    d1 = _part_eval(pts_w)
    cand_pts.append(pts_w)
    cand_d.append(d1)

    # Tier 2: scale-free thickness-adaptive & logarithmic inward surface probes across 256 deterministic cube-projected
    # surface samples + world/solid/cavity principal axes
    rng_p = np.random.default_rng(0)
    surf_s = _sample_single_sq_surface_fast(s, 256, rng_p)
    inv_s3 = 1.0 / math.sqrt(3.0)
    unit_14 = np.array([
        [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0], [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0], [0.0, 0.0, -1.0],
        [inv_s3, inv_s3, inv_s3], [inv_s3, inv_s3, -inv_s3],
        [inv_s3, -inv_s3, inv_s3], [inv_s3, -inv_s3, -inv_s3],
        [-inv_s3, inv_s3, inv_s3], [-inv_s3, inv_s3, -inv_s3],
        [-inv_s3, -inv_s3, inv_s3], [-inv_s3, -inv_s3, -inv_s3],
    ], dtype=np.float64)
    dirs_extra: list[np.ndarray] = [unit_14, unit_14 @ R.T]
    for c in owned:
        Rc = quat_to_rotmat(c.quat)
        dirs_extra.append(unit_14 @ Rc.T)
        dv = s.pos - c.pos
        dn = float(np.linalg.norm(dv))
        if dn > 1e-9:
            u_dv = (dv / dn).reshape(1, 3)
            dirs_extra.append(np.vstack([u_dv, -u_dv]))
    if len(owned) >= 2:
        for ci_1 in range(len(owned)):
            for ci_2 in range(ci_1 + 1, len(owned)):
                v1 = owned[ci_1].pos - s.pos
                v2 = owned[ci_2].pos - s.pos
                cr = np.cross(v1, v2)
                cn = float(np.linalg.norm(cr))
                if cn > 1e-9:
                    u_cr = (cr / cn).reshape(1, 3)
                    dirs_extra.append(np.vstack([u_cr, -u_cr]))
                sm = s.pos - 0.5 * (owned[ci_1].pos + owned[ci_2].pos)
                sn = float(np.linalg.norm(sm))
                if sn > 1e-9:
                    u_sm = (sm / sn).reshape(1, 3)
                    dirs_extra.append(np.vstack([u_sm, -u_sm]))
    surf_s = np.vstack([surf_s, _project_dirs_to_prim_surface(s, np.vstack(dirs_extra))])

    eps_n = min(1e-6, 1e-4 * min_sz)
    grad_s = np.zeros_like(surf_s)
    for ax in range(3):
        qh, ql = surf_s.copy(), surf_s.copy()
        qh[:, ax] += eps_n
        ql[:, ax] -= eps_n
        grad_s[:, ax] = (s.sdf(qh) - s.sdf(ql)) / (2.0 * eps_n)
    gn = np.linalg.norm(grad_s, axis=1)
    ok_g = gn > 1e-9
    if np.any(ok_g):
        n_in = -(grad_s[ok_g] / gn[ok_g, None])
        base_s = surf_s[ok_g]
        w_s = np.min(np.stack([np.asarray(c.sdf(base_s), dtype=np.float64).reshape(-1) for c in owned], axis=0), axis=0)
        w_sc = np.where(np.isfinite(w_s) & (w_s > 1e-10), np.clip(w_s, 1e-9, 0.25 * max_sz), 0.015 * min_sz)
        depths_s = tuple(f * min_sz for f in (5.0e-5, 4.0e-4, 1.5e-3, 6.0e-3, 2.5e-2))
        n_bs = len(base_s)
        probes_ad = np.vstack([base_s + (frac * w_sc)[:, None] * n_in for frac in (0.25, 0.50, 0.75)])
        d_ad = _part_eval(probes_ad).reshape(3, n_bs)
        best_ad = np.argmin(np.where(np.isfinite(d_ad), d_ad, np.inf), axis=0)
        p_ad_best = probes_ad.reshape(3, n_bs, 3)[best_ad, np.arange(n_bs)]
        d_ad_best = d_ad[best_ad, np.arange(n_bs)]

        probes_fx = np.vstack([base_s + depth * n_in for depth in depths_s])
        d_fx = _part_eval(probes_fx).reshape(len(depths_s), n_bs)
        best_fx = np.argmin(np.where(np.isfinite(d_fx), d_fx, np.inf), axis=0)
        p_fx_best = probes_fx.reshape(len(depths_s), n_bs, 3)[best_fx, np.arange(n_bs)]
        d_fx_best = d_fx[best_fx, np.arange(n_bs)]
        cand_pts.extend([p_ad_best, p_fx_best])
        cand_d.extend([d_ad_best, d_fx_best])

    # Tier 3: ALWAYS run outward probes from each owned cavity wall (including cavity's rotated principal axes!)
    for c in owned:
        Rc = quat_to_rotmat(c.quat)
        c_dirs = [unit_14 @ Rc.T, unit_14 @ R.T]
        dv = s.pos - c.pos
        dn = float(np.linalg.norm(dv))
        if dn > 1e-9:
            u_dv = (dv / dn).reshape(1, 3)
            c_dirs.append(np.vstack([u_dv, -u_dv]))
        surf_c = np.vstack([
            _sample_single_sq_surface_fast(c, 64, rng_p),
            _project_dirs_to_prim_surface(c, np.vstack(c_dirs)),
        ])
        eps_nc = min(1e-6, 1e-4 * max(float(np.min(c.size)), 1e-7))
        grad_c = np.zeros_like(surf_c)
        for ax in range(3):
            qh, ql = surf_c.copy(), surf_c.copy()
            qh[:, ax] += eps_nc
            ql[:, ax] -= eps_nc
            grad_c[:, ax] = (c.sdf(qh) - c.sdf(ql)) / (2.0 * eps_nc)
        gnc = np.linalg.norm(grad_c, axis=1)
        ok_c = gnc > 1e-9
        if np.any(ok_c):
            n_out = grad_c[ok_c] / gnc[ok_c, None]
            base_c = surf_c[ok_c]
            w_c = -np.asarray(s.sdf(base_c), dtype=np.float64).reshape(-1)
            w_cc = np.where(np.isfinite(w_c) & (w_c > 1e-10), np.clip(w_c, 1e-9, 0.25 * max_sz), 0.015 * min_sz)
            depths_c = tuple(f * min_sz for f in (5.0e-5, 5.0e-4, 2.5e-3, 1.2e-2, 4.0e-2))
            n_bc = len(base_c)
            p_c0 = base_c + (0.50 * w_cc)[:, None] * n_out
            d_c0 = _part_eval(p_c0)
            probes_cfx = np.vstack([base_c + depth * n_out for depth in depths_c])
            d_cfx = _part_eval(probes_cfx).reshape(len(depths_c), n_bc)
            best_cfx = np.argmin(np.where(np.isfinite(d_cfx), d_cfx, np.inf), axis=0)
            p_cfx_best = probes_cfx.reshape(len(depths_c), n_bc, 3)[best_cfx, np.arange(n_bc)]
            d_cfx_best = d_cfx[best_cfx, np.arange(n_bc)]
            cand_pts.extend([p_c0, p_cfx_best])
            cand_d.extend([d_c0, d_cfx_best])

    all_p = np.vstack(cand_pts)
    all_d = np.concatenate(cand_d)
    wits = _cluster_witness_points(all_p, all_d, min_sep=min_sep, max_w=24, eval_fn=_part_eval, char_scale=min_sz, owned_cavs=owned, smooth_k=k_eff, solid_prim=s)

    # Tier 3.5: Antipodal / center-symmetry AND cavity principal-plane mirror probes (plus curved-surface
    # inward projection & cross-cavity face nudges so offset slot-split caps are ALWAYS discovered!)
    mirror_seeds_extra: list[np.ndarray] = []
    if wits:
        mirror_list: list[np.ndarray] = []
        for w_t in wits:
            wv = np.asarray(w_t, dtype=np.float64)
            mirror_list.append(2.0 * s.pos - wv)
            for c in owned:
                mirror_list.append(2.0 * c.pos - wv)
                Rc = quat_to_rotmat(c.quat)
                w_loc_c = (wv - c.pos) @ Rc
                for ax_m in range(3):
                    w_ref = w_loc_c.copy()
                    w_ref[ax_m] = -w_ref[ax_m]
                    mirror_list.append(w_ref @ Rc.T + c.pos)
                    # Also step just across cavity wall on the opposite side of `c`'s thin axis (handles offset slots!)
                    sgn_side = -1.0 if float(w_loc_c[ax_m]) >= 0.0 else 1.0
                    for off_frac in (1.05, 1.5, 3.0):
                        w_step = w_loc_c.copy()
                        w_step[ax_m] = sgn_side * (float(c.size[ax_m]) * off_frac + 1e-4 * min_sz)
                        mirror_list.append(w_step @ Rc.T + c.pos)
        m_raw = np.vstack(mirror_list)
        # Project mirror directions onto `s`'s curved surface and probe inward so curved-wall mirrors never poke outside!
        m_dirs = m_raw - s.pos[None, :]
        m_norms = np.linalg.norm(m_dirs, axis=1)
        ok_md = m_norms > 1e-12
        if np.any(ok_md):
            surf_m = _project_dirs_to_prim_surface(s, m_dirs[ok_md] / m_norms[ok_md, None])
            grad_m = np.zeros_like(surf_m)
            for ax in range(3):
                qh, ql = surf_m.copy(), surf_m.copy()
                qh[:, ax] += eps_n
                ql[:, ax] -= eps_n
                grad_m[:, ax] = (s.sdf(qh) - s.sdf(ql)) / (2.0 * eps_n)
            gnm = np.linalg.norm(grad_m, axis=1)
            ok_gm = gnm > 1e-9
            if np.any(ok_gm):
                nm_in = -(grad_m[ok_gm] / gnm[ok_gm, None])
                bm = surf_m[ok_gm]
                wm = np.min(np.stack([np.asarray(c.sdf(bm), dtype=np.float64).reshape(-1) for c in owned], axis=0), axis=0)
                wmc = np.where(np.isfinite(wm) & (wm > 1e-10), np.clip(wm, 1e-9, 0.25 * max_sz), 0.015 * min_sz)
                m_proj_all = np.vstack([bm + (fr * wmc)[:, None] * nm_in for fr in (0.25, 0.50, 0.75)])
                d_mp = _part_eval(m_proj_all).reshape(3, len(bm))
                best_mp = np.argmin(np.where(np.isfinite(d_mp), d_mp, np.inf), axis=0)
                m_proj = m_proj_all.reshape(3, len(bm), 3)[best_mp, np.arange(len(bm))]
                d_mp_best = d_mp[best_mp, np.arange(len(bm))]
                d_mraw = _part_eval(m_raw)
                m_arr = np.vstack([m_raw, m_proj])
                d_m = np.concatenate([d_mraw, d_mp_best])
            else:
                m_arr = m_raw
                d_m = _part_eval(m_arr)
        else:
            m_arr = m_raw
            d_m = _part_eval(m_arr)
        cand_pts.append(m_arr)
        cand_d.append(d_m)
        # Keep cavity-separated near-zero mirror points as priority Tier 4 seeds!
        for mi in np.argsort(d_m)[:16]:
            if float(d_m[int(mi)]) < 0.15 * max_sz:
                mirror_seeds_extra.append(m_arr[int(mi)])
        all_p = np.vstack(cand_pts)
        all_d = np.concatenate(cand_d)
        if np.any(np.isfinite(d_m) & (d_m < -LIVE_SDF_TOL)):
            wits = _cluster_witness_points(all_p, all_d, min_sep=min_sep, max_w=24, eval_fn=_part_eval, char_scale=min_sz, owned_cavs=owned, smooth_k=k_eff, solid_prim=s)

    # Tier 4: Uncovered-region multi-start Nelder-Mead (deterministic tie-broken order + cavity-connectivity aware!)
    # Excludes seeds close to existing witnesses ONLY if NOT separated by a cavity barrier!
    if len(wits) < 16:
        order_low = np.lexsort((
            np.round(all_p[:, 2], 9),
            np.round(all_p[:, 1], 9),
            np.round(all_p[:, 0], 9),
            np.round(all_d, 11),
        ))
        starts: list[np.ndarray] = []
        r2_wit = (0.75 * min_sep) ** 2
        r2_start = (0.5 * min_sep) ** 2
        d_cap = 0.10 * max_sz if wits else float("inf")
        w_existing = [np.asarray(w_t, dtype=np.float64) for w_t in wits]

        def _seed_is_covered(p_cand: np.ndarray) -> bool:
            if not w_existing:
                return False
            d2_ex = [float(np.sum((p_cand - prev) ** 2)) for prev in w_existing]
            near_w = int(np.argmin(d2_ex))
            if d2_ex[near_w] >= r2_wit:
                return False
            # If separated from its nearest witness by a genuine cavity barrier, it is NOT covered!
            return not _segment_has_cavity_barrier(p_cand, w_existing[near_w], _part_eval, owned)

        # First consider cavity-separated mirror candidates (e.g. offset slot-split lobes!)
        for mp_s in mirror_seeds_extra:
            if len(starts) >= 4:
                break
            if not _seed_is_covered(mp_s):
                if all(float(np.sum((mp_s - prev) ** 2)) >= (0.1 * min_sep) ** 2 for prev in starts):
                    starts.append(mp_s)

        for idx in order_low:
            if len(starts) >= 10:
                break
            di = float(all_d[int(idx)])
            if di > d_cap:
                break
            if di < -LIVE_SDF_TOL:
                continue
            p0_s = all_p[int(idx)]
            if _seed_is_covered(p0_s):
                continue
            if all(float(np.sum((p0_s - prev) ** 2)) >= r2_start or _segment_has_cavity_barrier(p0_s, prev, _part_eval, owned) for prev in starts):
                starts.append(p0_s)

        if starts:
            def _obj3d(xyz: np.ndarray) -> float:
                return float(_part_eval(np.asarray(xyz, dtype=np.float64).reshape(1, 3))[0])

            opt_pts: list[np.ndarray] = []
            opt_d: list[float] = []
            for p0_s in starts:
                res_opt = minimize(
                    _obj3d,
                    p0_s,
                    method="Nelder-Mead",
                    options={"xatol": min(1e-7, 1e-4 * min_sz), "fatol": 1e-11, "maxiter": 140},
                )
                if float(res_opt.fun) < -LIVE_SDF_TOL:
                    opt_pts.append(np.asarray(res_opt.x, dtype=np.float64).reshape(3))
                    opt_d.append(float(res_opt.fun))
            if opt_pts:
                cand_pts.append(np.vstack(opt_pts))
                cand_d.append(np.asarray(opt_d, dtype=np.float64))
                all_p = np.vstack(cand_pts)
                all_d = np.concatenate(cand_d)
                wits = _cluster_witness_points(all_p, all_d, min_sep=min_sep, max_w=24, eval_fn=_part_eval, char_scale=min_sz, owned_cavs=owned, smooth_k=k_eff, solid_prim=s)

    return wits


def _primitive_has_live_material(s: Nuxel, cavs: list[Nuxel], k: float) -> bool:
    """Return True iff positive primitive `s` retains strictly negative interior volume (`< -LIVE_SDF_TOL`)."""
    return len(_find_live_material_witnesses(s, cavs, k)) > 0


def _primitive_min_z_world(p: Nuxel) -> float:
    """Compute conservative shell-, taper-, & bend-aware minimum world Z of primitive `p`."""
    _validate_shell_barr_invertibility(p)
    h_sh = 0.5 * max(float(p.shell), 0.0)
    a, b, c = float(p.size[0]) + h_sh, float(p.size[1]) + h_sh, float(p.size[2]) + h_sh
    kx, ky = float(p.taper[0]), float(p.taper[1])
    R = quat_to_rotmat(p.quat)
    # All 8 tapered+shell bounding-box corners (conservative bound on convex superquadric with eps <= 1.15)
    corners = []
    for sz_s in (-1.0, 1.0):
        sx_eff = a * max(1.0 + kx * sz_s, 0.08)
        sy_eff = b * max(1.0 + ky * sz_s, 0.08)
        for sx_s in (-1.0, 1.0):
            for sy_s in (-1.0, 1.0):
                corners.append((sx_s * sx_eff, sy_s * sy_eff, sz_s * c))
    c_arr = np.asarray(corners, dtype=np.float64)
    z_min = float(np.min(c_arr @ R[2, :] + float(p.pos[2])))
    if abs(float(p.bend[0])) > 1e-9:
        z_min = min(z_min, float(_primitive_world_aabb(p, margin=0.0)[0][2]))
    # Exact deterministic world -Z pole on outer surface (guarantees hitting exact bottom of spheres/shells!)
    u_down = (-R[2, :]).reshape(1, 3)
    e1 = float(np.clip(p.eps[0], 0.08, 2.0))
    e2 = float(np.clip(p.eps[1], 0.08, 2.0))
    r_d = float(_sq_radial_scale_from_dirs(u_down, e1, e2)[0])
    p_pole = np.array([[float(p.size[0]) * r_d * u_down[0, 0], float(p.size[1]) * r_d * u_down[0, 1], float(p.size[2]) * r_d * u_down[0, 2]]], dtype=np.float64)
    if h_sh > 0.0:
        rm_p = float(np.linalg.norm(p_pole[0]))
        if rm_p > 1e-300:
            p_pole *= (rm_p + h_sh) / rm_p
    if p.is_deformed():
        p_pole = p.deform_forward_local(p_pole)
    z_pole = float((p_pole @ R.T + p.pos[None, :])[0, 2])
    # Also check deterministic radial-projected surface samples
    surf_chk = _sample_single_sq_surface_fast(p, 160, np.random.default_rng(0))
    return float(min(z_min, z_pole, float(np.min(surf_chk[:, 2]))))


def _enforce_table_non_penetration(
    p: Nuxel,
    table_z: float,
    pts_fit: np.ndarray,
    min_sz: float,
    tol_m: float = 0.0001,
) -> Nuxel:
    """Enforce taper-aware non-penetration (`min_z_world >= table_z - tol_m`) on a fitted primitive."""
    tz = float(table_z)
    z_min_cur = _primitive_min_z_world(p)
    if z_min_cur >= tz - tol_m:
        return p
    # First try trimming only the underground extent along the axis most aligned with world-Z
    R_orth = quat_to_rotmat(p.quat)
    dom_ax = int(np.argmax(np.abs(R_orth[2, :])))
    dom_c = max(abs(float(R_orth[2, dom_ax])), 0.25)
    excess = tz - z_min_cur
    z_top_keep = max(float(p.pos[2]) + (float(p.pos[2]) - z_min_cur), float(np.percentile(pts_fit[:, 2], 98)))
    new_sz = p.size.copy()
    new_pos = p.pos.copy()
    # Shrink dominant Z-aligned half-axis by half the excess and shift center up by half the excess
    shrink = min(0.5 * excess / dom_c, max(float(new_sz[dom_ax]) - min_sz, 0.0))
    if shrink > 0.0:
        new_sz[dom_ax] = max(min_sz, float(new_sz[dom_ax]) - shrink)
        new_pos[2] = min(float(new_pos[2]) + 0.5 * excess, z_top_keep - 0.5 * (z_top_keep - tz))
    p_adj = p.clone()
    p_adj.size = new_sz
    p_adj.pos = new_pos
    # Final exact vertical shift guarantee against any remaining taper/rotation corner overhang
    z_after = _primitive_min_z_world(p_adj)
    if z_after < tz:
        p_adj.pos[2] += (tz - z_after) + 1e-6
    return p_adj


def _eval_part_sdf_v25(s: Nuxel, cavs: list[Nuxel], pts: np.ndarray, k: float) -> np.ndarray:
    """Evaluate a single positive primitive `s` carved ONLY by its owned cavities (canonicalized reduction order)."""
    h = min(0.002, 0.1 / k)
    d_s = np.asarray(s.sdf(pts), dtype=np.float64).reshape(-1)
    owned_cavs = sorted(
        [c for c in cavs if c.parent_pid is None or c.parent_pid == s.pid],
        key=_prim_canonical_sort_key,
    )
    if owned_cavs:
        if len(owned_cavs) == 1:
            d_c = np.asarray(owned_cavs[0].sdf(pts), dtype=np.float64).reshape(-1)
        else:
            stack_c = np.stack([np.asarray(c.sdf(pts), dtype=np.float64).reshape(-1) for c in owned_cavs], axis=0)
            c_min = np.min(stack_c, axis=0)
            d_c = c_min - np.log(np.sum(np.exp(-k * (stack_c - c_min[None, :])), axis=0)) / k
        neg_d_c = -d_c
        diff = d_s - neg_d_c
        t = np.maximum(h - np.abs(diff), 0.0)
        d_s = np.maximum(d_s, neg_d_c) + (t * t) / (4.0 * h)
    return d_s


@functools.lru_cache(maxsize=256)
def _cached_live_solid_witnesses(geom_key: tuple) -> tuple[tuple[tuple[float, float, float], ...], ...]:
    """LRU-cached multi-region interior witnesses keyed on exact immutable primitive geometry + smooth_min_k."""
    k_val = float(geom_key[0])
    recs = geom_key[1]
    prims = [
        Nuxel(
            pid=r[0],
            pos=np.asarray(r[1], dtype=np.float64),
            quat=np.asarray(r[2], dtype=np.float64),
            size=np.asarray(r[3], dtype=np.float64),
            eps=np.asarray(r[4], dtype=np.float64),
            taper=np.asarray(r[5], dtype=np.float64),
            bend=np.asarray(r[6], dtype=np.float64),
            shell=float(r[7]),
            sign=int(r[8]),
            level=int(r[9]),
            parent_pid=r[10],
        )
        for r in recs
    ]
    solids = [p for p in prims if p.sign > 0]
    cavs = [p for p in prims if p.sign < 0]
    return tuple(_find_live_material_witnesses(s, cavs, k_val) for s in solids)


def _live_solids_with_witnesses(
    solids: list[Nuxel], cavs: list[Nuxel], k: float
) -> tuple[list[Nuxel], dict[str, np.ndarray]]:
    """Return canonically ordered live positive solids plus their `(M_i, 3)` array of separated interior witnesses."""
    solids_ord = sorted(solids, key=_prim_canonical_sort_key)
    if not cavs and all(
        float(s.shell) <= 0.0
        and float(np.asarray(s.sdf(np.asarray(s.pos, dtype=np.float64).reshape(1, 3)), dtype=np.float64).reshape(-1)[0]) < -LIVE_SDF_TOL
        for s in solids_ord
    ):
        return solids_ord, {s.pid: np.asarray(s.pos, dtype=np.float64).reshape(1, 3) for s in solids_ord}
    cavs_ord = sorted(cavs, key=_prim_canonical_sort_key)
    key_recs = tuple(
        (
            str(p.pid),
            tuple(float(v) for v in p.pos),
            tuple(float(v) for v in p.quat),
            tuple(float(v) for v in p.size),
            tuple(float(v) for v in p.eps),
            tuple(float(v) for v in p.taper),
            tuple(float(v) for v in p.bend),
            float(p.shell),
            int(p.sign),
            int(p.level),
            p.parent_pid,
        )
        for p in (solids_ord + cavs_ord)
    )
    wits = _cached_live_solid_witnesses((float(k), key_recs))
    live_out: list[Nuxel] = []
    wit_map: dict[str, np.ndarray] = {}
    for s, w_tup in zip(solids_ord, wits):
        if len(w_tup) > 0:
            live_out.append(s)
            wit_map[s.pid] = np.asarray(w_tup, dtype=np.float64).reshape(-1, 3)
    return live_out, wit_map


def _live_solids_ordered(solids: list[Nuxel], cavs: list[Nuxel], k: float) -> list[Nuxel]:
    """Return canonically ordered live positive solids (filtering out completely carved-away parts cleanly)."""
    live_out, _ = _live_solids_with_witnesses(solids, cavs, k)
    return live_out


def eval_body_sdf_v25(body: NuxelBody, points: np.ndarray) -> np.ndarray:
    """Bit-exact permutation-invariant parent-scoped CSG signed distance evaluator consistent across all v2.5 paths.

    Each subtractive cavity (`sign < 0`) carves ONLY its owning `parent_pid` solid (or all solids if
    `parent_pid is None`). Positive parts are ordered canonically before log-sum-exp smooth union
    (`body.smooth_min_k`) so reduction order is strictly bit-identical under arbitrary primitive permutations.
    Completely carved-away dead parts are excluded from smooth-union blending (falling back to strict hard-min
    when ALL positive parts are empty, preventing smooth-min from fabricating negative ghost surfaces!).
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    k = _validate_body_smooth_k(body)
    for p_sh in body.nuxels:
        sh_v = float(p_sh.shell)
        if not math.isfinite(sh_v) or sh_v < 0.0:
            raise ValueError(f"Invalid primitive shell thickness for {p_sh.pid!r}: {p_sh.shell!r}")
    solids_all = sorted([p for p in body.nuxels if p.sign > 0], key=_prim_canonical_sort_key)
    cavs = sorted([p for p in body.nuxels if p.sign < 0], key=_prim_canonical_sort_key)
    if not solids_all:
        return np.full(len(pts), 1e6, dtype=np.float64)

    if cavs and len(solids_all) >= 2:
        live_solids = _live_solids_ordered(solids_all, cavs, k)
        if not live_solids:
            # All positive parts were verified empty (>= -LIVE_SDF_TOL): return hard min (zero ghost smooth-min!)
            part_dead = [_eval_part_sdf_v25(s, cavs, pts, k) for s in solids_all]
            return np.min(np.stack(part_dead, axis=0), axis=0)
        solids_eval = live_solids
    else:
        solids_eval = solids_all

    part_d = [_eval_part_sdf_v25(s, cavs, pts, k) for s in solids_eval]
    if len(part_d) == 1:
        return part_d[0]
    stack_p = np.stack(part_d, axis=0)
    d_min = np.min(stack_p, axis=0)
    return d_min - np.log(np.sum(np.exp(-k * (stack_p - d_min[None, :])), axis=0)) / k


def _enforce_combined_body_table_non_penetration(body: NuxelBody, table_z: float) -> None:
    """Lift primitives vertically so individual parts AND smooth-union SDFs clear `z = table_z`.

    Uses a 2-stage procedure: (1) individual taper-aware vertical clamping (preserving parent-cavity
    alignment), followed by (2) multi-scale plane sampling (global grid + per-primitive local fine grids
    + pairwise connecting segments) refined by continuous 2D Nelder-Mead minimization on
    `min(eval_body_sdf_v25, body.sdf)` over `z = table_z`, with an analytic `ln(M)/k` safety fallback
    if any residual penetration remains after iterative continuous refinement.
    """
    tz = float(table_z)
    pos_list = [p for p in body.nuxels if p.sign > 0]
    if not pos_list:
        return
    for p_v in body.nuxels:
        _validate_shell_barr_invertibility(p_v)

    def _shift_z(prims_to_shift: list[Nuxel], dz_val: float) -> None:
        # Snapshot positions BEFORE mutating and assign fresh arrays so shared caller NumPy buffers are
        # NEVER double-translated or mutated in place!
        snaps = [np.array(p_i.pos, dtype=np.float64, copy=True) for p_i in prims_to_shift]
        for p_i, new_pos in zip(prims_to_shift, snaps):
            new_pos[2] += dz_val
            p_i.pos = new_pos

    # Step 1: Individual or rigid-body vertical non-penetration (NEVER double-translates global cavities or aliased arrays!)
    has_global_cav = any(c.sign < 0 and c.parent_pid is None for c in body.nuxels)
    if has_global_cav:
        min_z_all = min(_primitive_min_z_world(p) for p in pos_list)
        if min_z_all < tz:
            _shift_z(list(body.nuxels), (tz - min_z_all) + 1e-6)
    else:
        for p in pos_list:
            zp = _primitive_min_z_world(p)
            if zp < tz:
                dz = (tz - zp) + 1e-6
                grp = [p] + [c for c in body.nuxels if c.sign < 0 and c.parent_pid == p.pid]
                _shift_z(grp, dz)
    if len(pos_list) <= 1 and (not pos_list[0].is_deformed()) and float(pos_list[0].shell) <= 0.0:
        return

    # Step 2: Multi-scale plane search + continuous 2D Nelder-Mead minimization on z = table_z
    def _eval_min_sdf_plane(pts_xy_z: np.ndarray) -> np.ndarray:
        return np.minimum(eval_body_sdf_v25(body, pts_xy_z), body.sdf(pts_xy_z))

    def _obj_xy(xy: np.ndarray) -> float:
        q = np.array([[float(xy[0]), float(xy[1]), tz]], dtype=np.float64)
        return float(min(eval_body_sdf_v25(body, q)[0], body.sdf(q)[0]))

    for _ in range(6):
        cands: list[np.ndarray] = []
        xs_lo = min(float(p.pos[0] - (np.linalg.norm(p.size) + 0.5 * max(float(p.shell), 0.0)) * 1.35) for p in pos_list)
        xs_hi = max(float(p.pos[0] + (np.linalg.norm(p.size) + 0.5 * max(float(p.shell), 0.0)) * 1.35) for p in pos_list)
        ys_lo = min(float(p.pos[1] - (np.linalg.norm(p.size) + 0.5 * max(float(p.shell), 0.0)) * 1.35) for p in pos_list)
        ys_hi = max(float(p.pos[1] + (np.linalg.norm(p.size) + 0.5 * max(float(p.shell), 0.0)) * 1.35) for p in pos_list)
        xx, yy = np.meshgrid(np.linspace(xs_lo, xs_hi, 40), np.linspace(ys_lo, ys_hi, 40))
        cands.append(np.column_stack([xx.ravel(), yy.ravel(), np.full(xx.size, tz, dtype=np.float64)]))
        # Per-primitive local fine grid catches asymmetric small-primitive junctions!
        for p in pos_list:
            r_loc = max((float(np.linalg.norm(p.size)) + 0.5 * max(float(p.shell), 0.0)) * 1.4, 0.015)
            lx, ly = np.meshgrid(
                np.linspace(float(p.pos[0]) - r_loc, float(p.pos[0]) + r_loc, 15),
                np.linspace(float(p.pos[1]) - r_loc, float(p.pos[1]) + r_loc, 15),
            )
            cands.append(np.column_stack([lx.ravel(), ly.ravel(), np.full(lx.size, tz, dtype=np.float64)]))
        # Dense pairwise center-to-center segments hit narrow asymmetric smooth-min fillets directly
        ts = np.linspace(0.0, 1.0, 33, dtype=np.float64)[:, None]
        for i in range(len(pos_list)):
            for j in range(i + 1, len(pos_list)):
                seg = (1.0 - ts) * pos_list[i].pos[:2][None, :] + ts * pos_list[j].pos[:2][None, :]
                cands.append(np.column_stack([seg, np.full(len(seg), tz, dtype=np.float64)]))

        plane_pts = np.vstack(cands)
        d_vals = _eval_min_sdf_plane(plane_pts)
        top_idx = np.argsort(d_vals)[:8]
        d_min = float(d_vals[top_idx[0]])
        for idx0 in top_idx:
            res = minimize(
                _obj_xy,
                plane_pts[idx0, :2],
                method="Nelder-Mead",
                options={"xatol": 1e-6, "fatol": 1e-8, "maxiter": 120},
            )
            if float(res.fun) < d_min:
                d_min = float(res.fun)
        if d_min >= 1e-6:
            return
        dz_all = (-d_min) + 5e-5
        _shift_z(list(body.nuxels), dz_all)

    # Conservative analytic smooth-min bound fallback (ln(M)/k) if iterative continuous search still found < 0
    k_eff = max(float(body.smooth_min_k), 1.0)
    dz_bound = math.log(len(pos_list)) / k_eff + 5e-5
    _shift_z(list(body.nuxels), dz_bound)


def _sample_body_surface_fast(body: NuxelBody, n_samples: int = 512, seed: int = 0) -> np.ndarray:
    """Fast (~0.25 ms) parent-scoped parametric CSG surface sampler guaranteed to deliver exact `n_samples` valid points.

    Uses iterative filtered top-up resampling (up to 4 passes) against parent-scoped carved SDFs and
    `eval_body_sdf_v25 >= -0.004`. If low-`k` smooth-min expansion or heavy overlap prevents direct
    primitive sampling from filling `n_samples` valid surface points, delegates strictly to the exact
    `eval_body_sdf_v25 == 0` isosurface extractor `sample_body_surface_v25` (NEVER bypassing CSG to raw `solids[0]`).
    """
    if n_samples <= 0:
        return np.zeros((0, 3), dtype=np.float64)
    for p_sh in body.nuxels:
        _validate_shell_barr_invertibility(p_sh)
    rng = np.random.default_rng(seed)
    solids_all = sorted([p for p in body.nuxels if p.sign > 0], key=_prim_canonical_sort_key)
    cavs = sorted([p for p in body.nuxels if p.sign < 0], key=_prim_canonical_sort_key)
    if not solids_all:
        raise ValueError(f"NuxelBody {body.id!r} has no positive primitives")
    k_eff = _validate_body_smooth_k(body)
    solids = _live_solids_ordered(solids_all, cavs, k_eff) if cavs else solids_all
    if not solids:
        raise ValueError(f"NuxelBody {body.id!r} has no live positive material after cavity subtraction")

    # Delegate directly to exact `eval_body_sdf_v25 == 0` isosurface extraction whenever:
    #   (a) low-k wide smooth-union fillets (ln(2)/k > 6% of min primitive size) can bulge outside close solids, OR
    #   (b) ANY pair of separated solids forms an analytical free-space smooth-union bridge at ANY scale & ANY k:
    #       uses scale-free `free_tol` & `bridge_neg_tol` bound to `pair_bulge` and local geometry size, ordered
    #       cheap-to-expensive (center bisection -> 5^3 exact bridge box -> lazy surface/witness/Nelder-Mead on
    #       non-deeply-overlapping pairs so overlapping YCB fits remain fast while separated bridges have 0 blind spots!).
    if len(solids) >= 2:
        pair_bulge = math.log(2.0) / k_eff
        aabbs = [_primitive_world_aabb(s, margin=0.0) for s in solids]
        surf_br_cache: list[np.ndarray | None] = [None] * len(solids)
        wit_br_cache: dict[str, np.ndarray] | None = None
        needs_exact_blend = False
        stencil_dt = np.array([-0.02, -0.005, -0.001, 0.0, 0.001, 0.005, 0.02], dtype=np.float64)

        def _bisect_segment(
            si_o: Nuxel,
            sj_o: Nuxel,
            p_a: np.ndarray,
            p_b: np.ndarray,
            free_t: float,
            neg_t: float,
            seed_pts_acc: list[np.ndarray],
            seed_m_acc: list[np.ndarray],
        ) -> tuple[bool, float]:
            """Bisect `f_i == f_j` along `(p_a, p_b)`; returns `(bridge_hit, min_joint_overlap)`.

            `min_joint_overlap` is `min_p max(f_i(p), f_j(p))` — strictly negative ONLY when BOTH solids
            simultaneously contain the SAME point `p` (never fooled by single-solid stencil endpoints!).
            """
            ep = np.vstack([p_a, p_b])
            min_joint_ov = float("inf")
            pair_modes = [
                (
                    lambda q: _eval_part_sdf_v25(si_o, cavs, q, k_eff),
                    lambda q: _eval_part_sdf_v25(sj_o, cavs, q, k_eff),
                )
            ]
            if cavs:
                pair_modes.append(
                    (
                        lambda q: np.asarray(si_o.sdf(q), dtype=np.float64).reshape(-1),
                        lambda q: np.asarray(sj_o.sdf(q), dtype=np.float64).reshape(-1),
                    )
                )
            for fn_i, fn_j in pair_modes:
                fi_ep = fn_i(ep)
                fj_ep = fn_j(ep)
                if float(fi_ep[0] - fj_ep[0]) < 0.0 and float(fi_ep[1] - fj_ep[1]) > 0.0:
                    t_lo, t_hi = 0.0, 1.0
                    for _ in range(24):
                        t_m = 0.5 * (t_lo + t_hi)
                        pm = ((1.0 - t_m) * p_a + t_m * p_b).reshape(1, 3)
                        if float(fn_i(pm)[0] - fn_j(pm)[0]) < 0.0:
                            t_lo = t_m
                        else:
                            t_hi = t_m
                    t_mid = 0.5 * (t_lo + t_hi)
                    ts_chk = np.clip(t_mid + stencil_dt, 1e-6, 1.0 - 1e-6)[:, None]
                    seg_pts = (1.0 - ts_chk) * p_a[None, :] + ts_chk * p_b[None, :]
                    d_comb_seg = eval_body_sdf_v25(body, seg_pts)
                    fi_seg = _eval_part_sdf_v25(si_o, cavs, seg_pts, k_eff)
                    fj_seg = _eval_part_sdf_v25(sj_o, cavs, seg_pts, k_eff)
                    m_pair = np.maximum(fi_seg, fj_seg)
                    min_joint_ov = min(min_joint_ov, float(np.min(m_pair)))
                    d_part_min = np.min(
                        np.stack([_eval_part_sdf_v25(s_o, cavs, seg_pts, k_eff) for s_o in solids], axis=0),
                        axis=0,
                    )
                    if bool(np.any((d_comb_seg < -neg_t) & (d_part_min > free_t))):
                        return True, min_joint_ov
                    # Record exact bisector point `t_mid` + stencil points scored by `M(x) = max(f_i, f_j)`!
                    ok_m = np.isfinite(m_pair) & (d_part_min > free_t)
                    if np.any(ok_m):
                        seed_pts_acc.append(seg_pts[ok_m])
                        seed_m_acc.append(m_pair[ok_m])
            return False, min_joint_ov

        for i_s in range(len(solids)):
            lo_i, hi_i = aabbs[i_s]
            for j_s in range(i_s + 1, len(solids)):
                lo_j, hi_j = aabbs[j_s]
                gap_ij = float(np.linalg.norm(np.maximum(0.0, np.maximum(lo_i - hi_j, lo_j - hi_i))))
                if gap_ij > 4.0 * pair_bulge:
                    continue
                si_obj, sj_obj = solids[i_s], solids[j_s]
                min_pair_sz = max(min(float(np.min(si_obj.size)), float(np.min(sj_obj.size))), 1e-12)
                if pair_bulge > 0.06 * min_pair_sz:
                    needs_exact_blend = True
                    break
                free_tol = max(1e-12, min(1e-6, 1.0e-3 * pair_bulge, 1.0e-5 * min_pair_sz))
                bridge_neg_tol = max(1e-12, min(LIVE_SDF_TOL, 1.0e-4 * pair_bulge))
                seed_pts_cand: list[np.ndarray] = []
                seed_m_cand: list[np.ndarray] = []

                # Step B: Fast exact center-to-center bisection (catches equal/unequal/oblique/scaled spheres immediately!)
                hit_c, joint_ov_c = _bisect_segment(
                    si_obj, sj_obj, si_obj.pos, sj_obj.pos, free_tol, bridge_neg_tol, seed_pts_cand, seed_m_cand
                )
                if hit_c:
                    needs_exact_blend = True
                    break

                # Step C: Exact 3D bridge-box 5^3 grid (intersection on overlapping axes, exact gap on disjoint axes!)
                p1_box = np.maximum(lo_i, lo_j)
                p2_box = np.minimum(hi_i, hi_j)
                b_lo = np.minimum(p1_box, p2_box)
                b_hi = np.maximum(p1_box, p2_box)
                gx_b = np.linspace(b_lo[0], b_hi[0], 5, dtype=np.float64)
                gy_b = np.linspace(b_lo[1], b_hi[1], 5, dtype=np.float64)
                gz_b = np.linspace(b_lo[2], b_hi[2], 5, dtype=np.float64)
                bx, by, bz = np.meshgrid(gx_b, gy_b, gz_b, indexing="ij")
                box_pts = np.column_stack([bx.ravel(), by.ravel(), bz.ravel()])
                d_comb_box = eval_body_sdf_v25(body, box_pts)
                fi_box = _eval_part_sdf_v25(si_obj, cavs, box_pts, k_eff)
                fj_box = _eval_part_sdf_v25(sj_obj, cavs, box_pts, k_eff)
                m_box = np.maximum(fi_box, fj_box)
                joint_ov_box = float(np.min(m_box))
                d_part_box = np.min(
                    np.stack([_eval_part_sdf_v25(s_o, cavs, box_pts, k_eff) for s_o in solids], axis=0),
                    axis=0,
                )
                if bool(np.any((d_comb_box < -bridge_neg_tol) & (d_part_box > free_tol))):
                    needs_exact_blend = True
                    break
                fm_box = np.isfinite(m_box) & (d_part_box > free_tol)
                if np.any(fm_box):
                    seed_pts_cand.append(box_pts[fm_box])
                    seed_m_cand.append(m_box[fm_box])

                # Step D: Skip expensive lazy surface + multi-start closest-gap optimization ONLY when BOTH solids
                # truly overlap at the SAME point (`max(f_i(p), f_j(p)) < -0.5 * pair_bulge` on center or bridge box!)
                if gap_ij == 0.0 and min(joint_ov_c, joint_ov_box) < -0.5 * pair_bulge:
                    continue

                if wit_br_cache is None:
                    _, wit_br_cache = _live_solids_with_witnesses(solids, cavs, k_eff) if cavs else (solids, {})
                for idx_lazy in (i_s, j_s):
                    if surf_br_cache[idx_lazy] is None:
                        surf_br_cache[idx_lazy] = _sample_single_sq_surface_fast(
                            solids[idx_lazy], 128, np.random.default_rng(idx_lazy)
                        )
                segs_extra: list[tuple[np.ndarray, np.ndarray]] = []
                wi_arr = wit_br_cache.get(si_obj.pid, np.zeros((0, 3), dtype=np.float64))
                wj_arr = wit_br_cache.get(sj_obj.pid, np.zeros((0, 3), dtype=np.float64))
                if len(wi_arr) > 0 and len(wj_arr) > 0:
                    d2_w = np.sum((wi_arr[:, None, :] - wj_arr[None, :, :]) ** 2, axis=2)
                    fm_w = int(np.argmin(d2_w))
                    segs_extra.append((wi_arr[fm_w // len(wj_arr)], wj_arr[fm_w % len(wj_arr)]))
                si_surf, sj_surf = surf_br_cache[i_s], surf_br_cache[j_s]
                if si_surf is not None and sj_surf is not None and len(si_surf) > 0 and len(sj_surf) > 0:
                    d2_mat = np.sum((si_surf[:, None, :] - sj_surf[None, :, :]) ** 2, axis=2)
                    k_top = min(3, d2_mat.size)
                    flat_top = np.argpartition(d2_mat.ravel(), k_top - 1)[:k_top]
                    for fm_s in flat_top:
                        segs_extra.append((si_surf[int(fm_s) // len(sj_surf)], sj_surf[int(fm_s) % len(sj_surf)]))
                for p_a, p_b in segs_extra:
                    hit_e, _ = _bisect_segment(
                        si_obj, sj_obj, p_a, p_b, free_tol, bridge_neg_tol, seed_pts_cand, seed_m_cand
                    )
                    if hit_e:
                        needs_exact_blend = True
                        break
                if needs_exact_blend:
                    break

                # Multi-start continuous closest-gap minimization of `M(x) = max(f_i(x), f_j(x))`:
                # For separated solids, `M(x)` achieves its global minimum right on the equal-SDF bisector at the
                # narrowest free-space gap (never trapped on an ordinary single-solid face!), regardless of 3D rotation!
                if seed_pts_cand:
                    sp_all = np.vstack(seed_pts_cand)
                    sm_all = np.concatenate(seed_m_cand)
                    ord_m = np.argsort(sm_all)
                    opt_starts: list[np.ndarray] = []
                    r2_ms = (0.15 * min_pair_sz) ** 2
                    for oi in ord_m:
                        if float(sm_all[int(oi)]) > 6.0 * pair_bulge and len(opt_starts) >= 1:
                            break
                        cand_s = sp_all[int(oi)]
                        if all(float(np.sum((cand_s - prev) ** 2)) >= r2_ms for prev in opt_starts):
                            opt_starts.append(cand_s)
                            if len(opt_starts) >= 4:
                                break
                    if opt_starts:
                        def _closest_gap_obj(xyz: np.ndarray) -> float:
                            q = np.asarray(xyz, dtype=np.float64).reshape(1, 3)
                            fi_q = float(_eval_part_sdf_v25(si_obj, cavs, q, k_eff)[0])
                            fj_q = float(_eval_part_sdf_v25(sj_obj, cavs, q, k_eff)[0])
                            return max(fi_q, fj_q)

                        for p0_m in opt_starts:
                            res_br = minimize(
                                _closest_gap_obj,
                                p0_m,
                                method="Nelder-Mead",
                                options={"xatol": max(1e-11, min(1e-6, 1e-3 * pair_bulge)), "fatol": max(1e-12, 1e-4 * bridge_neg_tol), "maxiter": 90},
                            )
                            q_opt = np.asarray(res_br.x, dtype=np.float64).reshape(1, 3)
                            dc_opt = float(eval_body_sdf_v25(body, q_opt)[0])
                            dp_opt = min(float(_eval_part_sdf_v25(s_o, cavs, q_opt, k_eff)[0]) for s_o in solids)
                            if dc_opt < -bridge_neg_tol and dp_opt > free_tol:
                                needs_exact_blend = True
                                break
                        if needs_exact_blend:
                            break
            if needs_exact_blend:
                break
        if needs_exact_blend:
            return sample_body_surface_v25(
                body, n_points=n_samples, seed=int(rng.integers(0, 2**31 - 1)), _min_per_part=1
            )

    live_pids = {s.pid for s in solids}
    pid_to_idx = {s.pid: si for si, s in enumerate(solids)}
    cavs_live = [c for c in cavs if c.parent_pid is None or c.parent_pid in live_pids]
    if len(cavs_live) >= 2 or (len(solids) >= 2 and any(c.parent_pid is None for c in cavs_live)):
        # Multi-cavity smooth-min interactions (mixed owned+global, coinciding duplicates, nested groups)
        # AND multi-solid global-cavity smooth-min shrinkage require exact zero-level projection & unique ownership.
        return sample_body_surface_v25(
            body, n_points=n_samples, seed=int(rng.integers(0, 2**31 - 1)), _min_per_part=1
        )

    all_prims = solids + cavs_live
    # Scale-free dimensionless primitive surface-area weights (preserves exact area ratios across arbitrary scales!)
    s_common = max(max(float(np.max(p.size)), 0.0) for p in all_prims)
    if not math.isfinite(s_common) or s_common <= 0.0:
        raise ValueError(f"NuxelBody {body.id!r} has non-positive primitive dimensions")
    areas = np.array(
        [
            2.0 * (
                (float(p.size[0]) / s_common) * (float(p.size[1]) / s_common)
                + (float(p.size[1]) / s_common) * (float(p.size[2]) / s_common)
                + (float(p.size[2]) / s_common) * (float(p.size[0]) / s_common)
            )
            for p in all_prims
        ],
        dtype=np.float64,
    )
    area_sum = float(np.sum(areas))
    if not math.isfinite(area_sum) or area_sum <= 0.0:
        area_fracs = np.full(len(all_prims), 1.0 / len(all_prims), dtype=np.float64)
    else:
        area_fracs = areas / area_sum
    # Strictly scale-homogeneous smooth-union & exposure tolerances (scale linearly with s_common & 1/k_eff!)
    smooth_shift = math.log(max(len(solids), 2)) / k_eff
    tol_other_solid = 1e-6 * s_common  # strict non-burial check: points inside another solid q (`d_q < 0`) are buried!
    tol_comb = min(0.10 * s_common, max(2e-6 * s_common, 2.65 * smooth_shift))

    kept: list[np.ndarray] = []
    kept_owners: list[np.ndarray] = []
    n_collected = 0
    solid_hits: dict[str, int] = {s.pid: 0 for s in solids}
    draw_mult = 1.65
    for _pass in range(4):
        need = max(n_samples - n_collected, 0)
        if need == 0:
            break
        total_draw = int(max(need * draw_mult, 256))
        counts = np.maximum(np.round(total_draw * area_fracs).astype(int), 24)
        pass_added = 0
        for idx_p, p in enumerate(all_prims):
            pts_p = _sample_single_sq_surface_fast(p, int(counts[idx_p]), rng)
            if len(pts_p) == 0:
                continue
            mask = np.ones(len(pts_p), dtype=bool)
            if p.sign > 0:
                # Other positive parts must be checked strictly (`>= -tol_other_solid`) against their combined
                # smooth-union SDF so primitives buried inside another solid OR inside an inter-part smooth-union
                # bulge NEVER leak internal samples into MDL scoring!
                other_s = [q for q in solids if q.pid != p.pid]
                if other_s:
                    if len(other_s) == 1:
                        d_oth = _eval_part_sdf_v25(other_s[0], cavs, pts_p, k_eff)
                    else:
                        st_o = np.stack([_eval_part_sdf_v25(q, cavs, pts_p, k_eff) for q in other_s], axis=0)
                        dm_o = np.min(st_o, axis=0)
                        d_oth = dm_o - np.log(np.sum(np.exp(-k_eff * (st_o - dm_o[None, :])), axis=0)) / k_eff
                    mask &= (d_oth >= -tol_other_solid)
                owned_c_p = [c for c in cavs if c.parent_pid is None or c.parent_pid == p.pid]
                if owned_c_p:
                    if len(owned_c_p) == 1:
                        d_cav_p = np.asarray(owned_c_p[0].sdf(pts_p), dtype=np.float64).reshape(-1)
                    else:
                        st_cp = np.stack([np.asarray(c.sdf(pts_p), dtype=np.float64).reshape(-1) for c in owned_c_p], axis=0)
                        dm_cp = np.min(st_cp, axis=0)
                        d_cav_p = dm_cp - np.log(np.sum(np.exp(-k_eff * (st_cp - dm_cp[None, :])), axis=0)) / k_eff
                    mask &= (d_cav_p >= -tol_other_solid)
            else:
                other_cavs_all = [c for c in cavs if c.pid != p.pid]
                if p.parent_pid is None:
                    # Global cavity: must lie inside solid material that has NOT ALREADY been carved away
                    # by other applicable cavities (smooth-union of solids carved by `cavs \ {p}`)!
                    if len(solids) == 1:
                        d_uncarved = _eval_part_sdf_v25(solids[0], other_cavs_all, pts_p, k_eff)
                    else:
                        st_a = np.stack([_eval_part_sdf_v25(s, other_cavs_all, pts_p, k_eff) for s in solids], axis=0)
                        dm_a = np.min(st_a, axis=0)
                        d_uncarved = dm_a - np.log(np.sum(np.exp(-k_eff * (st_a - dm_a[None, :])), axis=0)) / k_eff
                    mask &= (d_uncarved <= tol_other_solid)
                else:
                    parent = next((s for s in solids if s.pid == p.parent_pid), None)
                    if parent is None:
                        mask[:] = False
                    else:
                        # Reject nested/buried cavity points already carved out of `parent` by ANY other applicable cavity!
                        d_par_uncarved = _eval_part_sdf_v25(parent, other_cavs_all, pts_p, k_eff)
                        mask &= (d_par_uncarved <= tol_other_solid)
                        # Reject cavity wall points buried inside the combined smooth-union of OTHER positive solids!
                        other_q = [q for q in solids if q.pid != parent.pid]
                        if other_q:
                            if len(other_q) == 1:
                                d_oth_c = _eval_part_sdf_v25(other_q[0], cavs, pts_p, k_eff)
                            else:
                                st_oc = np.stack([_eval_part_sdf_v25(q, cavs, pts_p, k_eff) for q in other_q], axis=0)
                                dm_oc = np.min(st_oc, axis=0)
                                d_oth_c = dm_oc - np.log(np.sum(np.exp(-k_eff * (st_oc - dm_oc[None, :])), axis=0)) / k_eff
                            mask &= (d_oth_c >= -tol_other_solid)
            if np.any(mask):
                pts_cand = pts_p[mask]
                # Final strict two-sided consistency filter against combined parent-scoped SDF
                d_comb = eval_body_sdf_v25(body, pts_cand)
                keep_c = np.isfinite(d_comb) & (np.abs(d_comb) <= tol_comb)
                pts_cand = pts_cand[keep_c]
                d_kept = d_comb[keep_c]
                if len(pts_cand) > 0 and cavs_live:
                    # Adaptive material-side verification (never skips thin walls down to sub-0.1 mm!)
                    feat_p = min(float(np.min(p.size)), 0.5 * float(p.shell)) if float(p.shell) > 0.0 else float(np.min(p.size))
                    eps_n = min(1e-6, 1e-2 * max(feat_p, 1e-12))
                    grad_p = np.zeros_like(pts_cand)
                    for ax in range(3):
                        q_hi = pts_cand.copy()
                        q_lo = pts_cand.copy()
                        q_hi[:, ax] += eps_n
                        q_lo[:, ax] -= eps_n
                        grad_p[:, ax] = (p.sdf(q_hi) - p.sdf(q_lo)) / (2.0 * eps_n)
                    gn = np.linalg.norm(grad_p, axis=1)
                    valid_g = gn > 1e-9
                    if np.any(valid_g):
                        pts_g = pts_cand[valid_g]
                        d_g = d_kept[valid_g]
                        n_out = grad_p[valid_g] / gn[valid_g, None]
                        mat_dir = -n_out if p.sign > 0 else n_out
                        if p.sign > 0:
                            owned_p = [c for c in cavs if c.parent_pid is None or c.parent_pid == p.pid]
                            if owned_p:
                                w_opp = np.min(np.stack([np.asarray(c.sdf(pts_g), dtype=np.float64).reshape(-1) for c in owned_p], axis=0), axis=0)
                            else:
                                w_opp = np.full(len(pts_g), min(0.005, 0.125 * s_common), dtype=np.float64)
                        else:
                            if p.parent_pid is None:
                                w_opp = -np.min(np.stack([np.asarray(s.sdf(pts_g), dtype=np.float64).reshape(-1) for s in solids], axis=0), axis=0)
                            else:
                                parent = next((s for s in solids if s.pid == p.parent_pid), solids[0])
                                w_opp = -np.asarray(parent.sdf(pts_g), dtype=np.float64).reshape(-1)
                        alive_m = _has_local_negative_material(
                            lambda q_pts: eval_body_sdf_v25(body, q_pts),
                            pts_g,
                            mat_dir,
                            w_opp,
                            d0=d_g,
                        )
                        pts_cand = pts_g[alive_m]
                    else:
                        pts_cand = pts_cand[:0]
                if len(pts_cand) > 0:
                    kept.append(pts_cand)
                    pass_added += len(pts_cand)
                    if p.sign > 0:
                        si_p = pid_to_idx[p.pid]
                        solid_hits[p.pid] += len(pts_cand)
                        kept_owners.append(np.full(len(pts_cand), si_p, dtype=np.int32))
                    elif p.parent_pid is not None and p.parent_pid in pid_to_idx:
                        si_p = pid_to_idx[p.parent_pid]
                        solid_hits[p.parent_pid] += len(pts_cand)
                        kept_owners.append(np.full(len(pts_cand), si_p, dtype=np.int32))
                    else:
                        d_own = np.stack([_eval_part_sdf_v25(s, cavs, pts_cand, k_eff) for s in solids], axis=0)
                        own_i = np.argmin(d_own, axis=0).astype(np.int32)
                        kept_owners.append(own_i)
                        for si, s_obj in enumerate(solids):
                            solid_hits[s_obj.pid] += int(np.sum(own_i == si))
        n_collected += pass_added
        if pass_added == 0:
            break
        draw_mult = min(draw_mult * 2.2, 12.0)

    # Check if any live solid received 0 fast samples even though it has exposed surface!
    missing_exposed_live = False
    if n_collected >= n_samples and len(solids) >= 2:
        for s_chk in solids:
            if solid_hits.get(s_chk.pid, 0) > 0:
                continue
            rng_chk = np.random.default_rng(0)
            s_pts = _sample_single_sq_surface_fast(s_chk, 48, rng_chk)
            owned_chk = [c for c in cavs if c.parent_pid is None or c.parent_pid == s_chk.pid]
            if owned_chk:
                R_c = quat_to_rotmat(s_chk.quat)
                dirs_c = []
                for c_o in owned_chk:
                    dv = s_chk.pos - c_o.pos
                    dn = float(np.linalg.norm(dv))
                    if dn > 1e-9:
                        dirs_c.append(dv / dn)
                if dirs_c:
                    u_c = np.vstack(dirs_c) @ R_c
                    e1_c = float(np.clip(s_chk.eps[0], 0.08, 2.0))
                    e2_c = float(np.clip(s_chk.eps[1], 0.08, 2.0))
                    r_c = _sq_radial_scale_from_dirs(u_c, e1_c, e2_c)
                    ex_c = np.column_stack([(float(s_chk.size[0]) * r_c) * u_c[:, 0], (float(s_chk.size[1]) * r_c) * u_c[:, 1], (float(s_chk.size[2]) * r_c) * u_c[:, 2]])
                    if s_chk.is_deformed():
                        ex_c = s_chk.deform_forward_local(ex_c)
                    s_pts = np.vstack([s_pts, ex_c @ R_c.T + s_chk.pos[None, :]])
            oth_chk = [q for q in solids if q.pid != s_chk.pid]
            if len(oth_chk) == 1:
                d_others = _eval_part_sdf_v25(oth_chk[0], cavs, s_pts, k_eff)
            else:
                st_chk = np.stack([_eval_part_sdf_v25(q, cavs, s_pts, k_eff) for q in oth_chk], axis=0)
                dm_chk = np.min(st_chk, axis=0)
                d_others = dm_chk - np.log(np.sum(np.exp(-k_eff * (st_chk - dm_chk[None, :])), axis=0)) / k_eff
            exposed_m = d_others > (1e-6 * s_common)
            if owned_chk:
                d_cav_own = np.min(np.stack([np.asarray(c_o.sdf(s_pts), dtype=np.float64).reshape(-1) for c_o in owned_chk], axis=0), axis=0)
                exposed_m &= (d_cav_own >= -(1e-6 * s_common))
            if bool(np.any(exposed_m)):
                missing_exposed_live = True
                break

    if n_collected < n_samples or missing_exposed_live:
        # Delegate strictly to exact `eval_body_sdf_v25 == 0` isosurface extraction with guaranteed exposed-part coverage!
        return sample_body_surface_v25(
            body, n_points=n_samples, seed=int(rng.integers(0, 2**31 - 1)), _min_per_part=1
        )

    pts_all = np.vstack(kept)
    owners_all = np.concatenate(kept_owners)
    if len(pts_all) > n_samples:
        # Stratified reservation: preserve at least 1 point from every present live solid before uniform downsampling!
        reserved: list[int] = []
        present_parts = [si for si in range(len(solids)) if solid_hits.get(solids[si].pid, 0) > 0]
        if 1 < len(present_parts) <= n_samples:
            for si in present_parts:
                idx_si = np.flatnonzero(owners_all == si)
                if len(idx_si) > 0:
                    reserved.append(int(idx_si[int(rng.integers(0, len(idx_si)))]))
        if reserved:
            res_mask = np.zeros(len(pts_all), dtype=bool)
            res_mask[reserved] = True
            rem_pool = np.flatnonzero(~res_mask)
            n_rem = n_samples - len(reserved)
            sel_rem = rng.choice(rem_pool, size=n_rem, replace=False) if n_rem > 0 else np.zeros(0, dtype=np.int64)
            sel = np.concatenate([np.asarray(reserved, dtype=np.int64), sel_rem])
        else:
            sel = rng.choice(len(pts_all), size=n_samples, replace=False)
        pts_all = pts_all[sel]
    return pts_all


def _frozen_surface_is_complete(
    body: NuxelBody,
    s: Nuxel,
    cavs: list[Nuxel],
    w_arr: np.ndarray,
    frozen_pts: np.ndarray,
) -> bool:
    """Verify whether frozen `sample_body_surface` completely covers a carved single-solid zero-level set.

    Preserves 13/13 `simple_13` bit-identical zero regression while detecting:
      (1) missing disconnected caps/lobes,
      (2) truncated cap skirts/perimeters (via 16-direction tangential curved-surface march from every witness
          followed by exact 16-step bracketed bisection onto `eval_body_sdf_v25 == 0`), and
      (3) missing opposite walls on thin shells (via local SDF gradient normal alignment against nearest frozen points).
    """
    if len(frozen_pts) < 4 or len(w_arr) == 0:
        return False
    owned = sorted(
        [c for c in cavs if c.parent_pid is None or c.parent_pid == s.pid],
        key=_prim_canonical_sort_key,
    )
    if not owned:
        return True
    ftree = cKDTree(frozen_pts)
    d_nn, _ = ftree.query(frozen_pts, k=min(2, len(frozen_pts)))
    nn95 = float(np.percentile(d_nn[:, -1], 95))
    min_sz = max(float(np.min(s.size)), 1e-7)
    max_sz = max(float(np.max(s.size)), 1e-7)
    max_gap = max(5.0 * nn95, 1.0e-3 * min_sz)

    # Project ray directions radially onto `s`'s curved surface, probe inward, and keep live interior points
    R_s = quat_to_rotmat(s.quat)
    e1 = float(np.clip(s.eps[0], 0.08, 2.0))
    e2 = float(np.clip(s.eps[1], 0.08, 2.0))
    eps_n = min(1e-6, 1e-4 * min_sz)

    def _sdf_grad(prim_or_body, pts_q: np.ndarray, is_body: bool = False) -> np.ndarray:
        g_out = np.zeros_like(pts_q)
        for ax in range(3):
            qh, ql = pts_q.copy(), pts_q.copy()
            qh[:, ax] += eps_n
            ql[:, ax] -= eps_n
            if is_body:
                g_out[:, ax] = (eval_body_sdf_v25(prim_or_body, qh) - eval_body_sdf_v25(prim_or_body, ql)) / (2.0 * eps_n)
            else:
                g_out[:, ax] = (prim_or_body.sdf(qh) - prim_or_body.sdf(ql)) / (2.0 * eps_n)
        gn = np.linalg.norm(g_out, axis=1, keepdims=True)
        return g_out / np.maximum(gn, 1e-12)

    live_interior: list[np.ndarray] = [w_arr.copy()]
    live_dirs: list[np.ndarray] = [_sdf_grad(s, w_arr, is_body=False)]

    # Tangential curved-surface sweep around ALL discovered witnesses across 16 azimuths × 16 log-spaced radii
    phis = np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False, dtype=np.float64)
    radii = np.geomspace(max(1.0e-6, 0.005 * min_sz), 1.8 * max_sz, 16, dtype=np.float64)
    w_check = w_arr
    w_normals = _sdf_grad(s, w_check, is_body=False)
    depths_t = tuple(f * min_sz for f in (1.2e-4, 1.0e-3, 5.0e-3))
    for wi, w in enumerate(w_check):
        n0 = w_normals[wi]
        ref_ax = np.zeros(3, dtype=np.float64)
        ref_ax[int(np.argmin(np.abs(n0)))] = 1.0
        t1 = np.cross(n0, ref_ax)
        t1 /= max(float(np.linalg.norm(t1)), 1e-12)
        t2 = np.cross(n0, t1)
        t_vecs = np.cos(phis)[:, None] * t1[None, :] + np.sin(phis)[:, None] * t2[None, :]  # (16, 3)
        base_rel = w - s.pos
        raw_dirs = base_rel[None, None, :] + radii[None, :, None] * t_vecs[:, None, :]
        raw_flat = raw_dirs.reshape(-1, 3)
        u_loc = raw_flat @ R_s
        u_loc = u_loc / np.maximum(np.linalg.norm(u_loc, axis=1, keepdims=True), 1e-12)
        r_ex = _sq_radial_scale_from_dirs(u_loc, e1, e2)
        p_loc = np.column_stack([
            (float(s.size[0]) * r_ex) * u_loc[:, 0],
            (float(s.size[1]) * r_ex) * u_loc[:, 1],
            (float(s.size[2]) * r_ex) * u_loc[:, 2],
        ])
        if s.is_deformed():
            p_loc = s.deform_forward_local(p_loc)
        surf_t = p_loc @ R_s.T + s.pos[None, :]
        n_surf = _sdf_grad(s, surf_t, is_body=False)
        w_c = np.min(np.stack([np.asarray(c.sdf(surf_t), dtype=np.float64).reshape(-1) for c in owned], axis=0), axis=0)
        w_sc = np.where(np.isfinite(w_c) & (w_c > 1e-10), np.clip(w_c, 1e-9, 0.25 * max_sz), 0.015 * min_sz)
        probes = np.vstack(
            [surf_t - (frac * w_sc)[:, None] * n_surf for frac in (0.25, 0.50, 0.75)]
            + [surf_t - depth * n_surf for depth in depths_t]
        )
        n_rep = np.tile(n_surf, (6, 1))
        phi_idx = np.tile(np.repeat(np.arange(16), len(radii)), 6)
        d_pr = eval_body_sdf_v25(body, probes)
        neg_m = np.isfinite(d_pr) & (d_pr < -LIVE_SDF_TOL)
        if np.any(neg_m):
            p_neg = probes[neg_m]
            n_neg = n_rep[neg_m]
            ph_neg = phi_idx[neg_m]
            # Per-azimuth: always keep the furthest tangential point from `w` (captures exact cap perimeter/skirt!)
            # plus the midpoint point along that azimuth
            d2_w = np.sum((p_neg - w[None, :]) ** 2, axis=1)
            sel_idx: list[int] = []
            for a_i in range(16):
                a_mask = np.where(ph_neg == a_i)[0]
                if len(a_mask) == 0:
                    continue
                far_i = int(a_mask[int(np.argmax(d2_w[a_mask]))])
                sel_idx.append(far_i)
                if len(a_mask) >= 3:
                    mid_i = int(a_mask[int(np.argsort(d2_w[a_mask])[len(a_mask) // 2])])
                    if mid_i != far_i:
                        sel_idx.append(mid_i)
            if sel_idx:
                live_interior.append(p_neg[sel_idx])
                live_dirs.append(n_neg[sel_idx])

    p_int = np.vstack(live_interior)
    d_dir = np.vstack(live_dirs)

    # Exact 16-step vectorized bracketed bisection from each live interior point along BOTH +n_s (outer) and -n_s (inner)
    step_sched = tuple(f * min_sz for f in (5.0e-4, 2.5e-3, 1.2e-2, 6.0e-2, 0.25, 1.0, 3.5))
    zero_tol = max(1e-7, 2.5e-3 * min_sz)
    zero_pts_list: list[np.ndarray] = []
    for sign_dir in (1.0, -1.0):
        ray_dir = sign_dir * d_dir
        p_lo = p_int.copy()
        p_hi = p_int.copy()
        bracketed = np.zeros(len(p_int), dtype=bool)
        for st in step_sched:
            rem = ~bracketed
            if not np.any(rem):
                break
            cand = p_int[rem] + st * ray_dir[rem]
            dc = eval_body_sdf_v25(body, cand)
            hit = np.isfinite(dc) & (dc > 0.0)
            rem_idx = np.where(rem)[0]
            if np.any(hit):
                p_hi[rem_idx[hit]] = cand[hit]
                bracketed[rem_idx[hit]] = True
        if np.any(bracketed):
            lo_b = p_lo[bracketed]
            hi_b = p_hi[bracketed]
            for _ in range(16):
                mid_b = 0.5 * (lo_b + hi_b)
                dm = eval_body_sdf_v25(body, mid_b)
                neg_b = dm < 0.0
                lo_b = np.where(neg_b[:, None], mid_b, lo_b)
                hi_b = np.where(neg_b[:, None], hi_b, mid_b)
            pz = 0.5 * (lo_b + hi_b)
            dz = np.abs(eval_body_sdf_v25(body, pz))
            ok_z = np.isfinite(dz) & (dz < zero_tol)
            if np.any(ok_z):
                zero_pts_list.append(pz[ok_z])

    if not zero_pts_list:
        return True
    p_zero = np.vstack(zero_pts_list)

    # Check 1: Spatial completeness against scale-free `max(5.0 * nn95, 1e-3 * min_sz)`
    k_chk = min(16, len(frozen_pts))
    d_near, idx_near = ftree.query(p_zero, k=k_chk)
    if k_chk == 1:
        d_near = d_near[:, None]
        idx_near = idx_near[:, None]
    if bool(np.any(d_near[:, 0] > max_gap)):
        return False

    # Check 2: Opposite-wall normal check (catches missing inner/outer wall on arbitrarily thin closed shells,
    # where ~50% of `p_zero` face strictly opposite all `k_chk` nearest frozen points, without false-triggering
    # on an isolated 1/1584 Monte Carlo gap across a 4 mm thick cup wall!)
    close_m = d_near[:, 0] < max(5.0 * nn95, 0.08 * min_sz)
    if np.any(close_m):
        pz_c = p_zero[close_m]
        idx_c = idx_near[close_m]
        n_z = _sdf_grad(body, pz_c, is_body=True)
        uniq_f, inv_f = np.unique(idx_c.ravel(), return_inverse=True)
        n_f_uniq = _sdf_grad(body, frozen_pts[uniq_f], is_body=True)
        n_f_nbr = n_f_uniq[inv_f].reshape(len(pz_c), k_chk, 3)
        dots = np.sum(n_z[:, None, :] * n_f_nbr, axis=2)
        if float(np.mean(np.max(dots, axis=1) < -0.35)) > 0.05:
            return False

    return True


def _project_points_monotonic_to_zero(
    body: NuxelBody,
    p_init: np.ndarray,
    *,
    eps_fd: float,
    max_step: float,
    conv_tol: float,
    max_iters: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Project points onto `eval_body_sdf_v25 == 0` via safeguarded monotonic Newton + 16-step sign-flip bisection."""
    pts_cur = p_init.copy()
    f_cur = eval_body_sdf_v25(body, pts_cur)
    for _ in range(max_iters):
        need = np.isfinite(f_cur) & (np.abs(f_cur) > conv_tol)
        if not np.any(need):
            break
        idx_n = np.flatnonzero(need)
        p_sub = pts_cur[idx_n]
        f_sub = f_cur[idx_n]
        grad = np.zeros_like(p_sub)
        for ax in range(3):
            p_hi = p_sub.copy()
            p_lo = p_sub.copy()
            p_hi[:, ax] += eps_fd
            p_lo[:, ax] -= eps_fd
            grad[:, ax] = (eval_body_sdf_v25(body, p_hi) - eval_body_sdf_v25(body, p_lo)) / (2.0 * eps_fd)
        gn2 = np.sum(grad * grad, axis=1)
        ok_g = np.isfinite(gn2) & (gn2 > 1e-12)
        if not np.any(ok_g):
            break
        idx_g = idx_n[ok_g]
        p_g = p_sub[ok_g]
        f_g = f_sub[ok_g]
        step = (f_g / gn2[ok_g])[:, None] * grad[ok_g]
        sn = np.linalg.norm(step, axis=1)
        too_big = sn > max_step
        if np.any(too_big):
            step[too_big] *= (max_step / sn[too_big])[:, None]
        best_p = p_g.copy()
        best_f = f_g.copy()
        improved = np.zeros(len(idx_g), dtype=bool)
        for alpha in (1.0, 0.5, 0.25, 0.125, 0.05, 0.02):
            rem = ~improved
            if not np.any(rem):
                break
            p_rem = p_g[rem]
            f_rem = f_g[rem]
            cand_p = p_rem - (alpha * step[rem])
            cand_f = eval_body_sdf_v25(body, cand_p)
            rem_idx = np.flatnonzero(rem)
            flipped = np.isfinite(cand_f) & ((f_rem * cand_f) < 0.0)
            if np.any(flipped):
                lo_p = np.where((f_rem[flipped] < 0.0)[:, None], p_rem[flipped], cand_p[flipped])
                hi_p = np.where((f_rem[flipped] < 0.0)[:, None], cand_p[flipped], p_rem[flipped])
                for _ in range(16):
                    mid_p = 0.5 * (lo_p + hi_p)
                    fm_b = eval_body_sdf_v25(body, mid_p)
                    neg_b = fm_b < 0.0
                    lo_p = np.where(neg_b[:, None], mid_p, lo_p)
                    hi_p = np.where(neg_b[:, None], hi_p, mid_p)
                pz_b = 0.5 * (lo_p + hi_p)
                fz_b = eval_body_sdf_v25(body, pz_b)
                acc_f = rem_idx[flipped]
                best_p[acc_f] = pz_b
                best_f[acc_f] = fz_b
                improved[acc_f] = True
            better = (~flipped) & np.isfinite(cand_f) & (np.abs(cand_f) < np.abs(best_f[rem]))
            if np.any(better):
                b_loc = np.flatnonzero(better)
                p_b0 = p_rem[b_loc]
                f_b0 = f_rem[b_loc]
                p_b1 = cand_p[b_loc]
                f_b1 = cand_f[b_loc]
                p_bm = 0.5 * (p_b0 + p_b1)
                f_bm = eval_body_sdf_v25(body, p_bm)
                # Guard against jumping straight across an arbitrarily thin positive air gap or thin shell wall:
                # if the midpoint flipped sign, bisect `[p_b0, p_bm]` to lock onto the NEAREST zero crossing;
                # if `f_bm` moved AWAY from `0` relative to `f_b1` (crossed a ridge/valley peak), reject this `alpha`!
                mid_flip = np.isfinite(f_bm) & ((f_b0 * f_bm) < 0.0)
                if np.any(mid_flip):
                    lo_m = np.where((f_b0[mid_flip] < 0.0)[:, None], p_b0[mid_flip], p_bm[mid_flip])
                    hi_m = np.where((f_b0[mid_flip] < 0.0)[:, None], p_bm[mid_flip], p_b0[mid_flip])
                    for _ in range(16):
                        mm_p = 0.5 * (lo_m + hi_m)
                        fmm = eval_body_sdf_v25(body, mm_p)
                        neg_m = fmm < 0.0
                        lo_m = np.where(neg_m[:, None], mm_p, lo_m)
                        hi_m = np.where(neg_m[:, None], hi_m, mm_p)
                    pz_m = 0.5 * (lo_m + hi_m)
                    fz_m = eval_body_sdf_v25(body, pz_m)
                    acc_mf = rem_idx[b_loc[mid_flip]]
                    best_p[acc_mf] = pz_m
                    best_f[acc_mf] = fz_m
                    improved[acc_mf] = True
                mono_ok = (~mid_flip) & np.isfinite(f_bm) & np.where(
                    f_b0 < 0.0,
                    f_bm <= f_b1 + 1e-12,
                    f_bm >= f_b1 - 1e-12,
                )
                if np.any(mono_ok):
                    acc = rem_idx[b_loc[mono_ok]]
                    best_p[acc] = p_b1[mono_ok]
                    best_f[acc] = f_b1[mono_ok]
                    improved[acc] = True
        pts_cur[idx_g] = best_p
        f_cur[idx_g] = best_f
    return pts_cur, f_cur


def sample_body_surface_v25(
    body: NuxelBody,
    n_points: int = 2000,
    seed: int = 0,
    *,
    _min_per_part: int = 0,
) -> np.ndarray:
    """Area-weighted zero-level-set surface sampler strictly consistent with parent-scoped `eval_body_sdf_v25`.

    - For single-solid bodies (`n_pos <= 1`, including all `simple_13` and `Real2Nuxel_Single` objects),
      `eval_body_sdf_v25` is mathematically identical to frozen `NuxelBody.sdf`, so this delegates directly
      to frozen `sample_body_surface` (preserving bit-identical zero-regression parity on `13/13` `simple_13`
      where all points already meet the unified residual contract), enforcing the exact same scale-free
      residual contract (`<= min(5e-6, max(1e-8, 2e-4 * min_body_dim))`) on violating points and falling through
      to v2.5 adaptive recovery if frozen grid sampling reports empty, fails `_frozen_surface_is_complete`, or
      cannot converge within the unified residual contract.
    - For multi-part bodies (`n_pos >= 2`) or recovered single-solid bodies, extracts the
      `eval_body_sdf_v25 == 0` isosurface via:
      (i) global `60³` Marching Cubes with boundary-sign auto-expansion;
      (ii) witness-guided curved `(face, u, v)` parametric boundary meshing (up to 3 adaptive 4×4 zoom levels,
      ZERO flat-triangle chord sag!) with normal-aligned local replacement that preserves smooth-union blend necks
      and side-preserving 20-step 1D bracketed bisection on thin carved walls; and
      (iii) ownership-checked local `44³` Marching Cubes refinement for slender uncarved live primitives.
    """
    solids = sorted([p for p in body.nuxels if p.sign > 0], key=_prim_canonical_sort_key)
    cavs = sorted([p for p in body.nuxels if p.sign < 0], key=_prim_canonical_sort_key)
    if not solids:
        raise ValueError(f"NuxelBody {body.id!r} has no positive primitives")
    k_eff = _validate_body_smooth_k(body)
    for p_chk in body.nuxels:
        _validate_shell_barr_invertibility(p_chk)
    if len(solids) <= 1 and not cavs and float(solids[0].shell) > 0.0:
        # Exact unbiased surface-area sampling for single shell primitive via adaptive dual-surface quad-tree
        # + per-triangle exact analytical parametric surface-Jacobian (`||dP/du x dP/dv||_2`) accept-reject sampling
        # with strict ZERO-violation guarantee (subdivides & restarts on any envelope exceedance; NEVER silently clips!).
        s0 = solids[0]
        min_dim_sh = max(float(np.min(s0.size)), 1e-12)
        res_tol_sh = min(5e-6, max(1e-8, 2.0e-4 * min_dim_sh))
        rng_sh = np.random.default_rng(seed)
        sh_chunks: list[list] = []  # mutable [uv_arr, a_uv_arr, j_env_arr, sh_side]
        for sh_side in (+1, -1):
            aq_s = _build_adaptive_shell_quads(s0, sh_side, max_quads=24000)
            sv0, sv1, sv2, sctr, suv = _eval_parametric_uv_patches(
                s0, aq_s[:, 0].astype(np.int32), aq_s[:, 1], aq_s[:, 2], aq_s[:, 3], aq_s[:, 4],
                n_sub=1, shell_side=sh_side,
            )
            fin_tri = (
                np.all(np.isfinite(sv0), axis=1)
                & np.all(np.isfinite(sv1), axis=1)
                & np.all(np.isfinite(sv2), axis=1)
                & np.all(np.isfinite(sctr), axis=1)
            )
            if np.any(fin_tri):
                idx_f = np.flatnonzero(fin_tri)
                d_ctr_s = np.asarray(s0.sdf(sctr[idx_f]), dtype=np.float64).reshape(-1)
                ok_s = np.isfinite(d_ctr_s) & (np.abs(d_ctr_s) <= res_tol_sh)
                if np.any(ok_s):
                    sel_s = idx_f[ok_s]
                    uv_ok = suv[sel_s]
                    a_uv = 0.5 * np.abs(
                        (uv_ok[:, 3] - uv_ok[:, 1]) * (uv_ok[:, 6] - uv_ok[:, 2])
                        - (uv_ok[:, 5] - uv_ok[:, 1]) * (uv_ok[:, 4] - uv_ok[:, 2])
                    )
                    j_env = _init_shell_tri_jacobian_envelope(s0, uv_ok, sh_side, rng_sh, safety_mult=1.65)
                    valid_j = (a_uv > 1e-18) & (j_env > 1e-18)
                    if np.any(valid_j):
                        sh_chunks.append([uv_ok[valid_j].copy(), a_uv[valid_j].copy(), j_env[valid_j].copy(), sh_side])
        if not sh_chunks:
            raise ValueError(f"NuxelBody {body.id!r} shell primitive produced no valid zero-level-set triangles")
        # Exact unbiased per-triangle accept-reject sampling (`p_acc(T, u, v) = (A_uv*J_env/Z)*(1/A_uv)*(J/J_env) = J/Z`):
        # if ANY sample exceeds its triangle envelope `J_env[T]`, subdivide the offending triangle 4-way in `(u, v)`
        # with raised conservative child envelopes and restart cleanly — NEVER silently clip `J / J_env`!
        acc_sh: list[np.ndarray] = []
        n_acc_sh = 0
        env_clean = False
        for _env_try in range(64):
            a_uv_all = np.concatenate([ch[1] for ch in sh_chunks])
            j_env_all = np.concatenate([ch[2] for ch in sh_chunks])
            s_ch_ids = np.concatenate([np.full(len(ch[0]), i_c, dtype=np.int32) for i_c, ch in enumerate(sh_chunks)])
            s_ch_offs = np.cumsum([0] + [len(ch[0]) for ch in sh_chunks[:-1]])
            env_areas = a_uv_all * j_env_all
            s_tot = float(np.sum(env_areas))
            if not math.isfinite(s_tot) or s_tot <= 1e-18:
                raise ValueError(f"NuxelBody {body.id!r} shell primitive produced zero-area surface")
            s_probs = env_areas / s_tot
            acc_sh = []
            n_acc_sh = 0
            env_violated = False
            for mult_s in (1.8, 2.8, 4.5, 7.0):
                need_s = max(n_points - n_acc_sh, 0)
                if need_s == 0:
                    break
                n_draw_s = int(max(math.ceil(need_s * mult_s), 128))
                f_sel_s = rng_sh.choice(len(a_uv_all), size=n_draw_s, p=s_probs)
                r1_s = np.sqrt(rng_sh.uniform(0.0, 1.0, size=n_draw_s))
                r2_s = rng_sh.uniform(0.0, 1.0, size=n_draw_s)
                p_draw = np.empty((n_draw_s, 3), dtype=np.float64)
                j_draw = np.zeros(n_draw_s, dtype=np.float64)
                cs_sel = s_ch_ids[f_sel_s]
                for i_c, ch in enumerate(sh_chunks):
                    mc = cs_sel == i_c
                    if not np.any(mc):
                        continue
                    lp = np.flatnonzero(mc)
                    w0 = 1.0 - r1_s[lp]
                    w1 = r1_s[lp] * (1.0 - r2_s[lp])
                    w2 = r1_s[lp] * r2_s[lp]
                    uv_sub = ch[0][f_sel_s[lp] - int(s_ch_offs[i_c])]
                    f_sub = uv_sub[:, 0].astype(np.int32)
                    u_s = w0 * uv_sub[:, 1] + w1 * uv_sub[:, 3] + w2 * uv_sub[:, 5]
                    v_s = w0 * uv_sub[:, 2] + w1 * uv_sub[:, 4] + w2 * uv_sub[:, 6]
                    p_draw[lp] = _eval_sq_on_cube_uv(s0, f_sub, u_s, v_s, shell_side=ch[3])
                    j_draw[lp] = _eval_shell_uv_jacobian(s0, f_sub, u_s, v_s, ch[3])
                # Strict envelope dominance check: `j_draw <= j_env_all[f_sel_s]` MUST hold for 100% of candidates!
                fin_pj = np.all(np.isfinite(p_draw), axis=1) & np.isfinite(j_draw) & (j_draw > 0.0)
                if np.any(fin_pj):
                    over_m = fin_pj & (j_draw > j_env_all[f_sel_s] * (1.0 + 1e-12))
                    if np.any(over_m):
                        # Group violations per chunk: subdivide offending triangles 4-way & raise envelopes strictly!
                        ov_idx = np.flatnonzero(over_m)
                        for i_c, ch in enumerate(sh_chunks):
                            ov_c = ov_idx[cs_sel[ov_idx] == i_c]
                            if len(ov_c) == 0:
                                continue
                            loc_ov = f_sel_s[ov_c] - int(s_ch_offs[i_c])
                            max_j_by_t: dict[int, float] = {}
                            for lt_i, oj_i in zip(loc_ov, ov_c):
                                lt_k = int(lt_i)
                                jv_k = float(j_draw[int(oj_i)])
                                if jv_k > max_j_by_t.get(lt_k, 0.0):
                                    max_j_by_t[lt_k] = jv_k
                            bad_t = np.asarray(sorted(max_j_by_t.keys()), dtype=np.int64)
                            keep_m = np.ones(len(ch[0]), dtype=bool)
                            keep_m[bad_t] = False
                            if len(ch[0]) + 3 * len(bad_t) <= 200000:
                                sub_uv = _subdivide_uv_tris_4way(ch[0][bad_t])
                                sub_a = 0.5 * np.abs(
                                    (sub_uv[:, 3] - sub_uv[:, 1]) * (sub_uv[:, 6] - sub_uv[:, 2])
                                    - (sub_uv[:, 5] - sub_uv[:, 1]) * (sub_uv[:, 4] - sub_uv[:, 2])
                                )
                                sub_j = _init_shell_tri_jacobian_envelope(s0, sub_uv, ch[3], rng_sh, safety_mult=1.85)
                                parent_floor = np.tile(np.array([2.5 * max_j_by_t[int(bt)] for bt in bad_t], dtype=np.float64), 4)
                                sub_j = np.maximum(sub_j, parent_floor)
                                ch[0] = np.vstack([ch[0][keep_m], sub_uv]) if np.any(keep_m) else sub_uv
                                ch[1] = np.concatenate([ch[1][keep_m], sub_a]) if np.any(keep_m) else sub_a
                                ch[2] = np.concatenate([ch[2][keep_m], sub_j]) if np.any(keep_m) else sub_j
                            else:
                                for bt_k, jv_k in max_j_by_t.items():
                                    ch[2][bt_k] = max(ch[2][bt_k], 3.0 * jv_k)
                        env_violated = True
                        break
                ok_p = np.zeros(n_draw_s, dtype=bool)
                if np.any(fin_pj):
                    acc_prob = j_draw[fin_pj] / np.maximum(j_env_all[f_sel_s[fin_pj]], 1e-300)
                    keep_ar = rng_sh.random(int(np.sum(fin_pj))) <= acc_prob
                    idx_ar = np.flatnonzero(fin_pj)[keep_ar]
                    if len(idx_ar) > 0:
                        fp_v = np.asarray(s0.sdf(p_draw[idx_ar]), dtype=np.float64).reshape(-1)
                        ok_p[idx_ar] = np.isfinite(fp_v) & (np.abs(fp_v) <= res_tol_sh)
                if np.any(ok_p):
                    acc_sh.append(p_draw[ok_p])
                    n_acc_sh += int(np.sum(ok_p))
            if not env_violated:
                env_clean = True
                break
        if not env_clean:
            raise RuntimeError(
                f"NuxelBody {body.id!r} shell Jacobian envelope failed to dominate after 64 adaptive subdivisions"
            )
        if n_acc_sh < n_points:
            raise ValueError(
                f"NuxelBody {body.id!r} shell primitive failed strict zero-level-set convergence contract "
                f"({n_acc_sh}/{n_points} points within {res_tol_sh * 1000.0:.4f} mm)"
            )
        pts_sh_out = np.vstack(acc_sh)
        if len(pts_sh_out) > n_points:
            pts_sh_out = pts_sh_out[rng_sh.choice(len(pts_sh_out), size=n_points, replace=False)]
        return pts_sh_out
    if len(solids) <= 1 and not any(float(p.shell) > 0.0 for p in body.nuxels):
        # Pass a canonically ordered NuxelBody view into the frozen single-solid sampler so multi-cavity
        # bodies (`[s, c1, c2]` vs `[s, c2, c1]`) are 100% bit-exact permutation-invariant while keeping
        # frozen `nuxel/real_fit.py` untouched and preserving 13/13 bit-identical `simple_13` zero-regression!
        canon_body = NuxelBody(
            id=body.id,
            regime=body.regime,
            nuxels=list(solids) + list(cavs),
            smooth_min_k=body.smooth_min_k,
            container_id=body.container_id,
            fill_ratio_belief=body.fill_ratio_belief,
            viscosity_pas=body.viscosity_pas,
            skin_ref=body.skin_ref,
        )
        frozen_pts = None
        try:
            frozen_pts = sample_body_surface(canon_body, n_points=n_points, seed=seed)
        except ValueError as exc:
            msg_l = str(exc).lower()
            if not cavs or ("empty" not in msg_l and "iso-surface" not in msg_l and "isosurface" not in msg_l):
                raise
            live_chk, _ = _live_solids_with_witnesses(solids, cavs, k_eff)
            if not live_chk:
                raise
        if frozen_pts is not None:
            can_use_frozen = True
            if cavs:
                live_chk, wit_chk = _live_solids_with_witnesses(solids, cavs, k_eff)
                if live_chk and not _frozen_surface_is_complete(canon_body, live_chk[0], cavs, wit_chk[live_chk[0].pid], frozen_pts):
                    can_use_frozen = False
            if can_use_frozen:
                min_dim_s = max(float(np.min(solids[0].size)), 1e-12)
                max_dim_s = max(float(np.max(solids[0].size)), 1e-12)
                res_tol_s = min(5e-6, max(1e-8, 2.0e-4 * min_dim_s))
                f_fr = eval_body_sdf_v25(canon_body, frozen_pts)
                bad_fr = (~np.isfinite(f_fr)) | (np.abs(f_fr) > res_tol_s)
                if not np.any(bad_fr):
                    return frozen_pts
                p_fix, f_fix = _project_points_monotonic_to_zero(
                    canon_body,
                    frozen_pts[bad_fr],
                    eps_fd=min(5e-6, 1e-4 * min_dim_s),
                    max_step=max(0.25 * max_dim_s, 1e-9),
                    conv_tol=min(1e-6, 0.1 * res_tol_s),
                    max_iters=32,
                )
                if bool(np.all(np.isfinite(f_fix)) and np.all(np.abs(f_fix) <= res_tol_s)):
                    frozen_out = frozen_pts.copy()
                    frozen_out[bad_fr] = p_fix
                    return frozen_out

    live_solids, witness_map = _live_solids_with_witnesses(solids, cavs, k_eff)
    if not live_solids:
        raise ValueError(f"NuxelBody {body.id!r} has no live positive material after cavity subtraction")

    # Sampled-lattice deformation-aware per-axis AABB + ln(M)/k smooth-min margin (strictly scale-aware!)
    smooth_margin = math.log(max(len(solids), 2)) / k_eff
    lo = np.full(3, np.inf, dtype=np.float64)
    hi = np.full(3, -np.inf, dtype=np.float64)
    part_aabbs: list[tuple[np.ndarray, np.ndarray]] = []
    for s in live_solids:
        s_scale = max(float(np.max(s.size)), 1e-6)
        s_lo, s_hi = _primitive_world_aabb(s, margin=min(0.004, 0.10 * s_scale) + smooth_margin)
        part_aabbs.append((s_lo, s_hi))
        lo = np.minimum(lo, s_lo)
        hi = np.maximum(hi, s_hi)
    span = np.maximum(hi - lo, 1e-9)
    pad = 0.06 * span + min(0.0015, 0.04 * float(np.max(span)))
    lo -= pad
    hi += pad

    # Atomic global Marching Cubes grid evaluation with boundary-sign auto-expansion (vol & lo_used ALWAYS match!).
    # Upgrade global resolution to 88^3 whenever a multi-solid body contains shell primitives so smooth-union-inflated
    # multi-shell blends (`NEW-R20-P2-5`, `NEW-R21-P2-3`) extract exact manifold zero-level-set areas directly!
    has_multi_shell = (len(live_solids) >= 2) and any(float(s.shell) > 0.0 for s in live_solids)
    res = 88 if has_multi_shell else 60
    vol = None
    lo_used = lo.copy()
    dx = dy = dz = 0.001
    global_clipped = True
    for exp_i in range(8):
        lo_try = lo.copy()
        hi_try = hi.copy()
        gx = np.linspace(lo_try[0], hi_try[0], res)
        gy = np.linspace(lo_try[1], hi_try[1], res)
        gz = np.linspace(lo_try[2], hi_try[2], res)
        dx_try, dy_try, dz_try = float(gx[1] - gx[0]), float(gy[1] - gy[0]), float(gz[1] - gz[0])
        xx, yy, zz = np.meshgrid(gx, gy, gz, indexing="ij")
        grid_pts = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])
        vol_try = eval_body_sdf_v25(body, grid_pts).reshape((res, res, res))
        vol = vol_try
        lo_used = lo_try
        dx, dy, dz = dx_try, dy_try, dz_try

        clipped = False
        cur_span = np.maximum(hi_try - lo_try, 0.01)
        grow = 0.35 * (1.25 ** min(exp_i, 4))
        if float(np.min(vol_try[0, :, :])) < 0.0:
            lo[0] = lo_try[0] - grow * cur_span[0]; clipped = True
        if float(np.min(vol_try[-1, :, :])) < 0.0:
            hi[0] = hi_try[0] + grow * cur_span[0]; clipped = True
        if float(np.min(vol_try[:, 0, :])) < 0.0:
            lo[1] = lo_try[1] - grow * cur_span[1]; clipped = True
        if float(np.min(vol_try[:, -1, :])) < 0.0:
            hi[1] = hi_try[1] + grow * cur_span[1]; clipped = True
        if float(np.min(vol_try[:, :, 0])) < 0.0:
            lo[2] = lo_try[2] - grow * cur_span[2]; clipped = True
        if float(np.min(vol_try[:, :, -1])) < 0.0:
            hi[2] = hi_try[2] + grow * cur_span[2]; clipped = True
        global_clipped = clipped
        if not clipped:
            break

    if global_clipped or vol is None:
        raise ValueError(f"NuxelBody {body.id!r} exceeded global isosurface grid auto-expansion budget")

    # Extract global 60^3 Marching Cubes first so parametric boundary meshing ONLY replaces
    # covered local walls and NEVER deletes smooth-union blend bridges!
    max_step_glob = max(dx, dy, dz)

    def _tri_owners(centroids: np.ndarray) -> np.ndarray:
        if len(live_solids) == 1:
            return np.zeros(len(centroids), dtype=np.int32)
        d_parts = np.stack([_eval_part_sdf_v25(s, cavs, centroids, k_eff) for s in live_solids], axis=0)
        return np.argmin(d_parts, axis=0)

    min_cell = min(dx, dy, dz)
    max_cell_diag = math.sqrt(dx * dx + dy * dy + dz * dz)
    vg0 = vg1 = vg2 = np.zeros((0, 3), dtype=np.float64)
    g_ctrs = np.zeros((0, 3), dtype=np.float64)
    g_owners = np.zeros(0, dtype=np.int32)
    g_normals_raw: np.ndarray | None = None
    if float(np.min(vol)) < 0.0 and float(np.max(vol)) > 0.0:
        verts_g, faces_g, normals_g, _ = marching_cubes(vol, level=0.0, spacing=(dx, dy, dz))
        verts_g = verts_g + lo_used[None, :]
        vg0, vg1, vg2 = verts_g[faces_g[:, 0]], verts_g[faces_g[:, 1]], verts_g[faces_g[:, 2]]
        g_ctrs = (vg0 + vg1 + vg2) / 3.0
        g_owners = _tri_owners(g_ctrs)
        g_normals_raw = normals_g[faces_g[:, 0]] + normals_g[faces_g[:, 1]] + normals_g[faces_g[:, 2]]

    # Detect grid-free curved parametric boundary meshing targets:
    #   (1) every shell or carved live solid, PLUS
    #   (2) in multi-solid bodies, any uncarved solid under-resolved by global MC (< 128 owned tris) OR
    #       having an exposed owned surface region missing a SIGNED same-orientation global MC triangle
    #       adjacent to a real positive air gap (so opposite outer walls of thin plates NEVER mask missing inner faces!).
    base_carved = {
        i for i, s in enumerate(live_solids)
        if float(s.shell) > 0.0 or any(c.parent_pid is None or c.parent_pid == s.pid for c in cavs)
    }
    if len(live_solids) >= 2:
        extra_param: set[int] = set()
        g_normals: np.ndarray | None = None
        mc_gap_tol = 1.35 * max_cell_diag + 1.6 * smooth_margin
        for i_s in range(len(live_solids)):
            if i_s in base_carved:
                continue
            own_i_mask = (g_owners == i_s) if len(g_owners) > 0 else np.zeros(0, dtype=bool)
            if int(np.sum(own_i_mask)) < 128:
                extra_param.add(i_s)
                continue
            # Fast O(0.2 ms) coverage probe: verify every exposed owned surface sample of `live_solids[i_s]`
            # has a nearby SIGNED same-orientation global MC triangle owned by `i_s`.
            s_pr = _sample_single_sq_surface_fast(live_solids[i_s], 160, np.random.default_rng(i_s + 101))
            if len(s_pr) == 0:
                continue
            d_pr = eval_body_sdf_v25(body, s_pr)
            tol_pr = max(0.004, 1.6 * smooth_margin)
            exp_pr = np.isfinite(d_pr) & (np.abs(d_pr) <= tol_pr) & (_tri_owners(s_pr) == i_s)
            if not np.any(exp_pr):
                continue
            p_exp = s_pr[exp_pr]
            _, n_pr_raw = live_solids[i_s].sdf_and_normal(p_exp)
            n_pr_n = np.linalg.norm(n_pr_raw, axis=1)
            ok_npr = np.isfinite(n_pr_n) & (n_pr_n > 1e-9)
            if not np.any(ok_npr):
                continue
            p_exp = p_exp[ok_npr]
            n_exp = n_pr_raw[ok_npr] / n_pr_n[ok_npr, None]
            if g_normals is None:
                gn_raw = g_normals_raw if g_normals_raw is not None else np.cross(vg1 - vg0, vg2 - vg0)
                gn_len = np.linalg.norm(gn_raw, axis=1)
                g_normals = np.where((gn_len > 1e-18)[:, None], gn_raw / np.maximum(gn_len, 1e-30)[:, None], 0.0)
                # Orient `g_normals` strictly outward (+grad(eval_body_sdf_v25)) independent of MC winding!
                n_gn = len(g_ctrs)
                if n_gn > 0:
                    samp_idx = np.linspace(0, n_gn - 1, min(24, n_gn), dtype=np.int64)
                    eps_ori = min(1e-5, 0.05 * min_cell)
                    d_ori_p = eval_body_sdf_v25(body, g_ctrs[samp_idx] + eps_ori * g_normals[samp_idx])
                    d_ori_m = eval_body_sdf_v25(body, g_ctrs[samp_idx] - eps_ori * g_normals[samp_idx])
                    diff_ori = d_ori_p - d_ori_m
                    fin_ori = np.isfinite(diff_ori) & (np.abs(diff_ori) > 1e-12)
                    if np.any(fin_ori) and float(np.median(diff_ori[fin_ori])) < 0.0:
                        g_normals = -g_normals
            g_c_i = g_ctrs[own_i_mask]
            g_n_i = g_normals[own_i_mask]
            k_pr = min(8, len(g_c_i))
            d_mc_i, idx_mc_i = cKDTree(g_c_i).query(p_exp, k=k_pr)
            if k_pr == 1:
                d_mc_i = d_mc_i[:, None]
                idx_mc_i = idx_mc_i[:, None]
            # Strict SIGNED normal dot product (opposite outer wall has dot ~ -1, NEVER masks missing inner face!)
            dots_mc = np.einsum("ij,ikj->ik", n_exp, g_n_i[idx_mc_i])
            covered_pr = np.any((d_mc_i <= mc_gap_tol) & (dots_mc > 0.35), axis=1)
            if not np.all(covered_pr):
                # Confirm the uncovered probe actually sits next to a real positive air gap (not buried inside a bridge!)
                p_unc = p_exp[~covered_pr]
                n_unc = n_exp[~covered_pr]
                has_air = np.zeros(len(p_unc), dtype=bool)
                for step_a in (
                    1e-7, 1e-6, 1e-5, 5e-5, 1e-4, 5e-4,
                    0.25 * smooth_margin, 0.5 * smooth_margin, 0.75 * smooth_margin,
                    smooth_margin, 1.25 * smooth_margin, 1.5 * smooth_margin, 2.0 * smooth_margin,
                ):
                    if np.all(has_air):
                        break
                    da_u = eval_body_sdf_v25(body, p_unc + step_a * n_unc)
                    has_air |= np.isfinite(da_u) & (da_u > LIVE_SDF_TOL)
                if not np.any(has_air):
                    # 16-step golden-section maximization over `[0, max(2.5*smooth_margin, 0.004)]` catches
                    # arbitrarily narrow open air gaps at ANY location along the outward normal!
                    phi_inv_a = 0.6180339887498949
                    phi_c_a = 1.0 - phi_inv_a
                    a_a = np.zeros(len(p_unc), dtype=np.float64)
                    b_a = np.full(len(p_unc), max(2.5 * smooth_margin, 0.004), dtype=np.float64)
                    x1_a = a_a + phi_c_a * (b_a - a_a)
                    x2_a = a_a + phi_inv_a * (b_a - a_a)
                    f1_a = eval_body_sdf_v25(body, p_unc + x1_a[:, None] * n_unc)
                    f2_a = eval_body_sdf_v25(body, p_unc + x2_a[:, None] * n_unc)
                    has_air |= (np.isfinite(f1_a) & (f1_a > LIVE_SDF_TOL)) | (np.isfinite(f2_a) & (f2_a > LIVE_SDF_TOL))
                    for _ in range(16):
                        if np.any(has_air):
                            break
                        go_l = np.where(np.isfinite(f1_a), f1_a, -np.inf) >= np.where(np.isfinite(f2_a), f2_a, -np.inf)
                        b_new_a = np.where(go_l, x2_a, b_a)
                        a_new_a = np.where(go_l, a_a, x1_a)
                        x2_new_a = np.where(go_l, x1_a, a_new_a + phi_inv_a * (b_new_a - a_new_a))
                        x1_new_a = np.where(go_l, a_new_a + phi_c_a * (b_new_a - a_new_a), x2_a)
                        t_ev_a = np.where(go_l, x1_new_a, x2_new_a)
                        f_ev_a = eval_body_sdf_v25(body, p_unc + t_ev_a[:, None] * n_unc)
                        f2_a = np.where(go_l, f1_a, f_ev_a)
                        f1_a = np.where(go_l, f_ev_a, f2_a)
                        a_a, b_a, x1_a, x2_a = a_new_a, b_new_a, x1_new_a, x2_new_a
                        has_air |= np.isfinite(f_ev_a) & (f_ev_a > LIVE_SDF_TOL)
                if np.any(has_air):
                    extra_param.add(i_s)
        carved_ids = sorted(base_carved | extra_param)
    else:
        carved_ids = sorted(base_carved)
    fine_ids = [
        i for i, s in enumerate(live_solids)
        if (i not in carved_ids) and float(np.min(s.size)) < 2.5 * max_step_glob
    ]

    keep_g = np.ones(len(vg0), dtype=bool)
    # Each entry in `mesh_chunks` is (v0, v1, v2, owner_ids, param_info) where `param_info` is either None (MC)
    # or (prim_b, shell_side, s_c, owned_c, uv_tris, j_env_or_none) for exact curved (face, u, v) sampling!
    extra_chunks: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[Nuxel, int, Nuxel, list[Nuxel], np.ndarray, np.ndarray | None] | None]] = []

    def _filter_param_tris_for_prim(
        prim_b: Nuxel,
        s_c: Nuxel,
        owned_c: list[Nuxel],
        ci_idx: int,
        bv0: np.ndarray,
        bv1: np.ndarray,
        bv2: np.ndarray,
        ctrs_exact: np.ndarray,
        uv_tris: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        fin_mask = (
            np.all(np.isfinite(bv0), axis=1)
            & np.all(np.isfinite(bv1), axis=1)
            & np.all(np.isfinite(bv2), axis=1)
            & np.all(np.isfinite(ctrs_exact), axis=1)
        )
        if not np.any(fin_mask):
            z = np.zeros((0, 3), dtype=np.float64)
            return z, z, z, z, z, np.zeros((0, 7), dtype=np.float64), np.zeros(0, dtype=np.int64)
        idx_fin = np.flatnonzero(fin_mask)
        c_fin = ctrs_exact[idx_fin]
        d_cb = eval_body_sdf_v25(body, c_fin)
        tol_cb = min(0.004, max(1e-6, 0.25 * float(np.max(s_c.size)) + 0.5 * float(s_c.shell)))
        if len(live_solids) >= 2:
            # Allow multi-solid shells, solids, AND shrinking global cavities across the full smooth-union margin
            # (`1.6 * ln(M)/k`); post-projection owner + same-side outward-normal + non-folding checks eliminate 100% of buried sheets!
            tol_cb = max(tol_cb, 1.6 * smooth_margin)
        if prim_b.sign < 0 and len(owned_c) >= 2:
            tol_cb = max(tol_cb, 1.6 * math.log(len(owned_c)) / k_eff)
        keep_b = np.isfinite(d_cb) & (np.abs(d_cb) <= tol_cb) & (_tri_owners(c_fin) == ci_idx)
        if not np.any(keep_b):
            z = np.zeros((0, 3), dtype=np.float64)
            return z, z, z, z, z, np.zeros((0, 7), dtype=np.float64), np.zeros(0, dtype=np.int64)
        c_ok = c_fin[keep_b]
        d_ok = d_cb[keep_b]
        idx_ok = idx_fin[keep_b]
        feat_min = min(float(np.min(prim_b.size)), 0.5 * float(prim_b.shell)) if float(prim_b.shell) > 0.0 else float(np.min(prim_b.size))
        eps_bn = min(1e-6, 1e-2 * max(feat_min, 1e-12))
        gb = np.zeros_like(c_ok)
        for ax in range(3):
            qh, ql = c_ok.copy(), c_ok.copy()
            qh[:, ax] += eps_bn
            ql[:, ax] -= eps_bn
            gb[:, ax] = (prim_b.sdf(qh) - prim_b.sdf(ql)) / (2.0 * eps_bn)
        gbn = np.linalg.norm(gb, axis=1)
        valid_bn = gbn > 1e-9
        if not np.any(valid_bn):
            z = np.zeros((0, 3), dtype=np.float64)
            return z, z, z, z, z, np.zeros((0, 7), dtype=np.float64), np.zeros(0, dtype=np.int64)
        idx_v = idx_ok[valid_bn]
        c_v = c_ok[valid_bn]
        d_v = d_ok[valid_bn]
        n_out_prim = gb[valid_bn] / gbn[valid_bn, None]
        mat_d = -n_out_prim if prim_b.sign > 0 else n_out_prim
        surf_n_out = -mat_d  # outward normal of material surface (matches +grad(eval_body_sdf_v25))
        if prim_b.sign > 0:
            w_parts: list[np.ndarray] = [
                np.asarray(c.sdf(c_v), dtype=np.float64).reshape(-1) for c in owned_c
            ]
            if float(s_c.shell) > 0.0:
                w_parts.append(np.full(len(c_v), float(s_c.shell), dtype=np.float64))
            w_opp = np.min(np.stack(w_parts, axis=0), axis=0) if w_parts else np.full(len(c_v), float(np.min(s_c.size)), dtype=np.float64)
        else:
            w_opp = -np.asarray(s_c.sdf(c_v), dtype=np.float64).reshape(-1)
            if float(prim_b.shell) > 0.0:
                w_opp = np.minimum(w_opp, float(prim_b.shell))
        live_m = _has_local_negative_material(
            lambda q_pts: eval_body_sdf_v25(body, q_pts),
            c_v,
            mat_d,
            w_opp,
            d0=d_v,
        )
        if not np.any(live_m):
            z = np.zeros((0, 3), dtype=np.float64)
            return z, z, z, z, z, np.zeros((0, 7), dtype=np.float64), np.zeros(0, dtype=np.int64)
        sel_b = idx_v[live_m]
        return bv0[sel_b], bv1[sel_b], bv2[sel_b], ctrs_exact[sel_b], surf_n_out[live_m], uv_tris[sel_b], sel_b

    # Grid-free curved parametric boundary meshing with non-overlapping multi-witness adaptive quad-tree zoom
    # and unified local replacement (handles thin carved walls AND dual-surface shells cleanly while preserving
    # smooth-union blend necks and eliminating buried smooth-union double-projection!).
    rng_env_pre = np.random.default_rng(seed ^ 0x5A17C0DE)
    all_param_ctrs_list: list[np.ndarray] = []
    all_param_nout_list: list[np.ndarray] = []

    def _eval_body_unit_normal(q_pts: np.ndarray, eps_n_b: float) -> tuple[np.ndarray, np.ndarray]:
        gb_v = np.zeros_like(q_pts)
        for ax_g in range(3):
            qh_g, ql_g = q_pts.copy(), q_pts.copy()
            qh_g[:, ax_g] += eps_n_b
            ql_g[:, ax_g] -= eps_n_b
            gb_v[:, ax_g] = (eval_body_sdf_v25(body, qh_g) - eval_body_sdf_v25(body, ql_g)) / (2.0 * eps_n_b)
        gn_v = np.linalg.norm(gb_v, axis=1)
        ok_gn = np.isfinite(gn_v) & (gn_v > 1e-9)
        n_v = np.where(ok_gn[:, None], gb_v / np.maximum(gn_v, 1e-30)[:, None], 0.0)
        return n_v, ok_gn

    def _verify_and_snap_zero_crossing(
        pts_in: np.ndarray,
        f_in: np.ndarray,
        n_in: np.ndarray | None,
        eps_n_z: float,
        t_cap_base: float,
        shell_cap: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Verify strict two-sided zero crossing (`+` along `+n`, `-` along `-n`) with adaptive golden-section + bisection snap."""
        n_pts = len(pts_in)
        if n_pts == 0:
            return pts_in.copy(), f_in.copy(), np.zeros(0, dtype=bool)
        pts_o = pts_in.copy()
        f_o = f_in.copy()
        if n_in is None:
            nz, ok_nz = _eval_body_unit_normal(pts_o, eps_n_z)
        else:
            nz = n_in
            ok_nz = np.all(np.isfinite(nz), axis=1) & (np.linalg.norm(nz, axis=1) > 0.5)

        t_lim = float(t_cap_base)
        if shell_cap > 0.0:
            t_lim = min(t_lim, max(1e-9, 0.45 * shell_cap))
        t_lim = max(t_lim, 1e-9)

        # Scale- and coordinate-homogeneous IEEE-754 float64 rounding guard: rejects ULP-level `±1e-18 m` noise
        # on strictly closed tangent ridges while preserving genuine sub-nanometer open gaps (`+0.2 nm = 2e-10 m`)!
        sdf_scale_ref = max(
            max(float(np.max(np.abs(s.pos))) + float(np.max(s.size)) + float(s.shell) for s in live_solids),
            1.0 / k_eff,
            1e-30,
        )
        sdf_sign_tol = 256.0 * float(np.finfo(np.float64).eps) * sdf_scale_ref

        abs_f = np.where(np.isfinite(f_o), np.abs(f_o), np.inf)
        t_fast = np.clip(np.maximum(2.0 * abs_f, 1e-8), 1e-9, t_lim)
        has_pos = np.isfinite(f_o) & (f_o > sdf_sign_tol)
        has_neg = np.isfinite(f_o) & (f_o < -sdf_sign_tol)

        need_p = ok_nz & np.isfinite(f_o) & (~has_pos)
        if np.any(need_p):
            idx_p = np.flatnonzero(need_p)
            dp1 = eval_body_sdf_v25(body, pts_o[idx_p] + t_fast[idx_p, None] * nz[idx_p])
            hit_p1 = np.isfinite(dp1) & (dp1 > sdf_sign_tol)
            has_pos[idx_p[hit_p1]] = True
            rem_p = idx_p[~hit_p1]
            if len(rem_p) > 0:
                t_srch_p = np.maximum(
                    np.maximum(20.0 * abs_f[rem_p], 3.0 * np.sqrt(2.0 * np.maximum(abs_f[rem_p], 1e-8) / k_eff)),
                    t_lim,
                )
                if shell_cap > 0.0:
                    t_srch_p = np.minimum(t_srch_p, max(1e-9, 0.45 * shell_cap))
                phi_inv = 0.6180339887498949
                phi_c = 1.0 - phi_inv
                a_t = np.zeros(len(rem_p), dtype=np.float64)
                b_t = t_srch_p.copy()
                p_gs = pts_o[rem_p]
                n_gs = nz[rem_p]
                x1 = a_t + phi_c * (b_t - a_t)
                x2 = a_t + phi_inv * (b_t - a_t)
                f1 = eval_body_sdf_v25(body, p_gs + x1[:, None] * n_gs)
                f2 = eval_body_sdf_v25(body, p_gs + x2[:, None] * n_gs)
                t_hit = np.full(len(rem_p), np.nan, dtype=np.float64)
                h1 = np.isfinite(f1) & (f1 > sdf_sign_tol)
                h2 = (~h1) & np.isfinite(f2) & (f2 > sdf_sign_tol)
                t_hit = np.where(h1, x1, np.where(h2, x2, t_hit))
                found = np.isfinite(t_hit)
                for _ in range(28):
                    act = ~found
                    if not np.any(act):
                        break
                    ai = np.flatnonzero(act)
                    gl = np.where(np.isfinite(f1[ai]), f1[ai], -np.inf) >= np.where(np.isfinite(f2[ai]), f2[ai], -np.inf)
                    bn = np.where(gl, x2[ai], b_t[ai])
                    an = np.where(gl, a_t[ai], x1[ai])
                    x2n = np.where(gl, x1[ai], an + phi_inv * (bn - an))
                    x1n = np.where(gl, an + phi_c * (bn - an), x2[ai])
                    tev = np.where(gl, x1n, x2n)
                    fev = eval_body_sdf_v25(body, p_gs[ai] + tev[:, None] * n_gs[ai])
                    f2[ai] = np.where(gl, f1[ai], fev)
                    f1[ai] = np.where(gl, fev, f2[ai])
                    a_t[ai], b_t[ai], x1[ai], x2[ai] = an, bn, x1n, x2n
                    hs = np.isfinite(fev) & (fev > sdf_sign_tol)
                    if np.any(hs):
                        t_hit[ai[hs]] = tev[hs]
                        found[ai[hs]] = True
                if np.any(found):
                    fl = np.flatnonzero(found)
                    fi_g = rem_p[fl]
                    lo_b = np.zeros(len(fl), dtype=np.float64)
                    hi_b = t_hit[fl].copy()
                    pb_g = p_gs[fl]
                    nb_g = n_gs[fl]
                    for _ in range(24):
                        mt = 0.5 * (lo_b + hi_b)
                        fm = eval_body_sdf_v25(body, pb_g + mt[:, None] * nb_g)
                        neg_m = fm < 0.0
                        lo_b = np.where(neg_m, mt, lo_b)
                        hi_b = np.where(neg_m, hi_b, mt)
                    ts = 0.5 * (lo_b + hi_b)
                    ps = pb_g + ts[:, None] * nb_g
                    fs = eval_body_sdf_v25(body, ps)
                    pts_o[fi_g] = ps
                    f_o[fi_g] = fs
                    has_pos[fi_g] = True
                    # Only mark `has_neg` automatically when the starting endpoint was genuinely negative (`< -sdf_sign_tol`)!
                    has_neg[fi_g] |= (f_in[fi_g] < -sdf_sign_tol)

        need_n = ok_nz & np.isfinite(f_o) & (~has_neg)
        if np.any(need_n):
            idx_n = np.flatnonzero(need_n)
            dn1 = eval_body_sdf_v25(body, pts_o[idx_n] - t_fast[idx_n, None] * nz[idx_n])
            hit_n1 = np.isfinite(dn1) & (dn1 < -sdf_sign_tol)
            has_neg[idx_n[hit_n1]] = True
            rem_n = idx_n[~hit_n1]
            if len(rem_n) > 0:
                t_srch_n = np.maximum(
                    np.maximum(20.0 * abs_f[rem_n], 3.0 * np.sqrt(2.0 * np.maximum(abs_f[rem_n], 1e-8) / k_eff)),
                    t_lim,
                )
                if shell_cap > 0.0:
                    t_srch_n = np.minimum(t_srch_n, max(1e-9, 0.45 * shell_cap))
                phi_inv = 0.6180339887498949
                phi_c = 1.0 - phi_inv
                a_t = np.zeros(len(rem_n), dtype=np.float64)
                b_t = t_srch_n.copy()
                p_gs = pts_o[rem_n]
                n_gs = nz[rem_n]
                x1 = a_t + phi_c * (b_t - a_t)
                x2 = a_t + phi_inv * (b_t - a_t)
                f1 = eval_body_sdf_v25(body, p_gs - x1[:, None] * n_gs)
                f2 = eval_body_sdf_v25(body, p_gs - x2[:, None] * n_gs)
                t_hit = np.full(len(rem_n), np.nan, dtype=np.float64)
                h1 = np.isfinite(f1) & (f1 < -sdf_sign_tol)
                h2 = (~h1) & np.isfinite(f2) & (f2 < -sdf_sign_tol)
                t_hit = np.where(h1, x1, np.where(h2, x2, t_hit))
                found = np.isfinite(t_hit)
                for _ in range(28):
                    act = ~found
                    if not np.any(act):
                        break
                    ai = np.flatnonzero(act)
                    gl = np.where(np.isfinite(f1[ai]), f1[ai], np.inf) <= np.where(np.isfinite(f2[ai]), f2[ai], np.inf)
                    bn = np.where(gl, x2[ai], b_t[ai])
                    an = np.where(gl, a_t[ai], x1[ai])
                    x2n = np.where(gl, x1[ai], an + phi_inv * (bn - an))
                    x1n = np.where(gl, an + phi_c * (bn - an), x2[ai])
                    tev = np.where(gl, x1n, x2n)
                    fev = eval_body_sdf_v25(body, p_gs[ai] - tev[:, None] * n_gs[ai])
                    f2[ai] = np.where(gl, f1[ai], fev)
                    f1[ai] = np.where(gl, fev, f2[ai])
                    a_t[ai], b_t[ai], x1[ai], x2[ai] = an, bn, x1n, x2n
                    hs = np.isfinite(fev) & (fev < -sdf_sign_tol)
                    if np.any(hs):
                        t_hit[ai[hs]] = tev[hs]
                        found[ai[hs]] = True
                if np.any(found):
                    fl = np.flatnonzero(found)
                    fi_g = rem_n[fl]
                    lo_b = np.zeros(len(fl), dtype=np.float64)
                    hi_b = t_hit[fl].copy()
                    pb_g = p_gs[fl]
                    nb_g = n_gs[fl]
                    for _ in range(24):
                        mt = 0.5 * (lo_b + hi_b)
                        fm = eval_body_sdf_v25(body, pb_g - mt[:, None] * nb_g)
                        pos_m = fm > 0.0
                        lo_b = np.where(pos_m, mt, lo_b)
                        hi_b = np.where(pos_m, hi_b, mt)
                    ts = 0.5 * (lo_b + hi_b)
                    ps = pb_g - ts[:, None] * nb_g
                    fs = eval_body_sdf_v25(body, ps)
                    pts_o[fi_g] = ps
                    f_o[fi_g] = fs
                    has_neg[fi_g] = True
                    has_pos[fi_g] |= (f_in[fi_g] > sdf_sign_tol)

        return pts_o, f_o, ok_nz & has_pos & has_neg

    for ci in carved_ids:
        s_c = live_solids[ci]
        owned_c = sorted(
            [c for c in cavs if c.parent_pid is None or c.parent_pid == s_c.pid],
            key=_prim_canonical_sort_key,
        )
        cav_pid_to_idx = {c.pid: idx_c for idx_c, c in enumerate(owned_c)}

        def _cav_owners(q_pts: np.ndarray) -> np.ndarray:
            if len(owned_c) <= 1:
                return np.zeros(len(q_pts), dtype=np.int32)
            d_cs = np.stack([np.asarray(c_o.sdf(q_pts), dtype=np.float64).reshape(-1) for c_o in owned_c], axis=0)
            return np.argmin(d_cs, axis=0).astype(np.int32)

        w_arr_ci = witness_map.get(s_c.pid, np.zeros((0, 3), dtype=np.float64))
        surf_specs: list[tuple[Nuxel, int]] = []
        for pb_i in [s_c] + owned_c:
            if float(pb_i.shell) > 0.0:
                surf_specs.append((pb_i, +1))
                surf_specs.append((pb_i, -1))
            else:
                surf_specs.append((pb_i, 0))
        min_body_dim_pre = max(min(float(np.min(s.size)) for s in live_solids), 1e-12)
        min_feat_pre = max(
            min(
                min(float(np.min(s.size)), 0.5 * float(s.shell)) if float(s.shell) > 0.0 else float(np.min(s.size))
                for s in live_solids
            ),
            1e-12,
        )
        res_tol_pre = min(5e-6, max(1e-8, 2.0e-4 * min_body_dim_pre))
        conv_tol_pre = min(1e-11, 1e-5 * res_tol_pre)
        eps_fd_pre = max(1e-10, min(1e-7, 0.10 * min_cell, 1e-4 * min_body_dim_pre, 0.05 * min_feat_pre, 0.002 / k_eff))
        cav_smooth_margin = math.log(max(len(owned_c), 2)) / k_eff if len(owned_c) >= 2 else 0.0
        max_step_pre = max(0.5 * max_cell_diag, 2.0 * smooth_margin, 2.0 * cav_smooth_margin, 1e-9)
        for prim_b, sh_side in surf_specs:
            if sh_side != 0:
                active_quads = _build_adaptive_shell_quads(prim_b, sh_side)
            else:
                # Start with an exact non-overlapping partition of the 6 cube faces (`28x28` coarse quads per face)
                lin28 = np.linspace(-1.0, 1.0, 29, dtype=np.float64)
                ii28, jj28 = np.meshgrid(np.arange(28), np.arange(28), indexing="ij")
                qu0_f, qu1_f = lin28[ii28.ravel()], lin28[ii28.ravel() + 1]
                qv0_f, qv1_f = lin28[jj28.ravel()], lin28[jj28.ravel() + 1]
                active_quads = np.vstack([
                    np.column_stack([np.full(len(qu0_f), f_i, dtype=np.float64), qu0_f, qu1_f, qv0_f, qv1_f])
                    for f_i in range(6)
                ])
            cur_v0, cur_v1, cur_v2, cur_ctrs, cur_uv = _eval_parametric_uv_patches(
                prim_b,
                active_quads[:, 0].astype(np.int32),
                active_quads[:, 1],
                active_quads[:, 2],
                active_quads[:, 3],
                active_quads[:, 4],
                n_sub=1,
                shell_side=sh_side,
            )
            fv0, fv1, fv2, fctrs, fn_out, fuv, sel_idx = _filter_param_tris_for_prim(
                prim_b, s_c, owned_c, ci, cur_v0, cur_v1, cur_v2, cur_ctrs, cur_uv
            )
            # Non-overlapping multi-witness quad-tree zoom (up to 3 levels: 28 -> 112 -> 448 -> 1792 per face!).
            # Every separated witness region receives its own dedicated refinement budget; refined quads REPLACE
            # their parent coarse quads so the active quad partition has ZERO overlap and exact area conservation!
            for _zoom in range(3):
                if len(active_quads) == 0:
                    break
                # Identify which witnesses still need finer resolution (< 48 live tris within local neighborhood)
                uncov_wits: list[np.ndarray] = []
                if len(w_arr_ci) > 0:
                    for w_pt in w_arr_ci:
                        if len(fctrs) == 0:
                            uncov_wits.append(w_pt)
                        else:
                            d_wf = np.linalg.norm(fctrs - w_pt[None, :], axis=1)
                            # Estimate local feature scale from witness distance to nearest cavity/solid boundary
                            rad_chk = max(1e-6, 0.20 * max(float(np.min(s_c.size)), 0.5 * float(s_c.shell)))
                            if int(np.sum(d_wf <= rad_chk)) < 48:
                                uncov_wits.append(w_pt)
                if not uncov_wits and len(fv0) >= 250:
                    break
                # Each quad produces 2 triangles in `cur_ctrs` (indices 2*q and 2*q+1)
                q_mid_p = 0.5 * (cur_ctrs[0::2] + cur_ctrs[1::2])
                q_mid_ok = np.all(np.isfinite(q_mid_p), axis=1)
                refine_mask = np.zeros(len(active_quads), dtype=bool)
                if uncov_wits and np.any(q_mid_ok):
                    per_wit_budget = max(16, min(64, 240 // max(len(uncov_wits), 1)))
                    for w_pt in uncov_wits:
                        dw = np.where(q_mid_ok, np.linalg.norm(np.where(q_mid_ok[:, None], q_mid_p, 0.0) - w_pt[None, :], axis=1), np.inf)
                        k_w = min(per_wit_budget, int(np.sum(q_mid_ok)))
                        if k_w > 0:
                            top_w = np.argpartition(dw, k_w - 1)[:k_w]
                            refine_mask[top_w] = True
                elif len(fv0) < 250 and len(sel_idx) > 0:
                    refine_mask[sel_idx // 2] = True
                if not np.any(refine_mask):
                    break
                # Partition active_quads -> kept_coarse_quads U 4x4_children(refined_quads) (EXACT zero overlap!)
                ref_q = active_quads[refine_mask]
                keep_q = active_quads[~refine_mask]
                du_c = (ref_q[:, 2] - ref_q[:, 1]) / 4.0
                dv_c = (ref_q[:, 4] - ref_q[:, 3]) / 4.0
                children: list[np.ndarray] = []
                for iu in range(4):
                    for iv in range(4):
                        children.append(np.column_stack([
                            ref_q[:, 0],
                            ref_q[:, 1] + iu * du_c,
                            ref_q[:, 1] + (iu + 1) * du_c,
                            ref_q[:, 3] + iv * dv_c,
                            ref_q[:, 3] + (iv + 1) * dv_c,
                        ]))
                active_quads = np.vstack([keep_q] + children) if len(keep_q) > 0 else np.vstack(children)
                cur_v0, cur_v1, cur_v2, cur_ctrs, cur_uv = _eval_parametric_uv_patches(
                    prim_b,
                    active_quads[:, 0].astype(np.int32),
                    active_quads[:, 1],
                    active_quads[:, 2],
                    active_quads[:, 3],
                    active_quads[:, 4],
                    n_sub=1,
                    shell_side=sh_side,
                )
                fv0, fv1, fv2, fctrs, fn_out, fuv, sel_idx = _filter_param_tris_for_prim(
                    prim_b, s_c, owned_c, ci, cur_v0, cur_v1, cur_v2, cur_ctrs, cur_uv
                )
            # For multi-solid shells, refine quads straddling the smooth-union owner/bifurcation seam (3 levels)
            # so transitions between 4-sheet separated shells and 2-sheet merged walls have sharp area accuracy!
            if has_multi_shell and sh_side != 0 and len(active_quads) > 0 and len(fv0) > 0:
                for _b_ref in range(3):
                    if len(active_quads) > 20000:
                        break
                    # Evaluate body SDF & owner at 4 corners of each quad's 2 triangles (`cur_v0..2` / `cur_ctrs`)
                    q_ok = np.all(np.isfinite(cur_v0[0::2]), axis=1) & np.all(np.isfinite(cur_v2[0::2]), axis=1)
                    if not np.any(q_ok):
                        break
                    # Check smooth-union transition (`d_cb` crossing from `~0` to `< -conv_tol_pre` or owner flip across corners)
                    c_all_q = np.vstack([cur_v0[0::2], cur_v1[0::2], cur_v2[0::2], cur_v2[1::2]])
                    fin_q = np.all(np.isfinite(c_all_q), axis=1)
                    d_q_all = np.full(len(c_all_q), np.nan, dtype=np.float64)
                    own_q_all = np.full(len(c_all_q), -1, dtype=np.int32)
                    if np.any(fin_q):
                        d_q_all[fin_q] = eval_body_sdf_v25(body, c_all_q[fin_q])
                        own_q_all[fin_q] = _tri_owners(c_all_q[fin_q])
                    nq_cur = len(active_quads)
                    dq4 = d_q_all.reshape(4, nq_cur)
                    oq4 = own_q_all.reshape(4, nq_cur)
                    fin4 = np.all(np.isfinite(dq4), axis=0)
                    has_ci = np.any(oq4 == ci, axis=0)
                    own_split = fin4 & has_ci & (np.min(oq4, axis=0) != np.max(oq4, axis=0))
                    near_blend = fin4 & has_ci & (np.min(dq4, axis=0) < -1e-5) & (np.max(dq4, axis=0) > -2.0 * smooth_margin) & (
                        (np.max(dq4, axis=0) - np.min(dq4, axis=0)) > 0.12 * max(float(s_c.shell), 1e-5)
                    )
                    ref_b = own_split | near_blend
                    if not np.any(ref_b):
                        break
                    if int(np.sum(ref_b)) > 600:
                        score_b = np.where(own_split, 1e6, 0.0) + np.where(near_blend, np.max(dq4, axis=0) - np.min(dq4, axis=0), 0.0)
                        top_b = np.argpartition(score_b, -600)[-600:]
                        ref_b = np.zeros(nq_cur, dtype=bool)
                        ref_b[top_b] = True
                        ref_b &= (score_b > 0.0)
                    ref_q = active_quads[ref_b]
                    keep_q = active_quads[~ref_b]
                    du_c = (ref_q[:, 2] - ref_q[:, 1]) / 2.0
                    dv_c = (ref_q[:, 4] - ref_q[:, 3]) / 2.0
                    kids_b = [
                        np.column_stack([
                            ref_q[:, 0],
                            ref_q[:, 1] + iu * du_c,
                            ref_q[:, 1] + (iu + 1) * du_c,
                            ref_q[:, 3] + iv * dv_c,
                            ref_q[:, 3] + (iv + 1) * dv_c,
                        ])
                        for iu in range(2) for iv in range(2)
                    ]
                    active_quads = np.vstack([keep_q] + kids_b) if len(keep_q) > 0 else np.vstack(kids_b)
                    cur_v0, cur_v1, cur_v2, cur_ctrs, cur_uv = _eval_parametric_uv_patches(
                        prim_b,
                        active_quads[:, 0].astype(np.int32),
                        active_quads[:, 1],
                        active_quads[:, 2],
                        active_quads[:, 3],
                        active_quads[:, 4],
                        n_sub=1,
                        shell_side=sh_side,
                    )
                    fv0, fv1, fv2, fctrs, fn_out, fuv, sel_idx = _filter_param_tris_for_prim(
                        prim_b, s_c, owned_c, ci, cur_v0, cur_v1, cur_v2, cur_ctrs, cur_uv
                    )
            if len(fv0) > 0:
                # Split per triangle into:
                #   (A) unshifted exact parametric triangles (`all 3 vertices |f| <= conv_tol_pre`), sampled via
                #       exact analytical Jacobian accept-reject (`sh_side != 0`) or exact curved `(u, v)`;
                #   (B) smooth-union shifted triangles (`any vertex f < -conv_tol_pre`), projected onto `eval_body_sdf_v25 == 0`
                #       and filtered by 4 strict post-projection invariants (convergence, same-side normal alignment,
                #       non-folding displacement, and exact post-projection owner partition `owner == ci`)!
                n_t_b = len(fv0)
                v_stack = np.vstack([fv0, fv1, fv2])
                v_uniq, inv_v = np.unique(v_stack, axis=0, return_inverse=True)
                f_v_u = eval_body_sdf_v25(body, v_uniq)
                # Solid smooth-union inflates outward (`f_v_u < -conv_tol_pre`), AND polynomial smooth-max
                # (`+h/4`) can shrink all 3 vertices of a thin carved positive wall inward (`f_v_u > +conv_tol_pre`);
                # cavities can BOTH expand under multi-cavity smooth-min (`f_v_u > +conv_tol_pre`)
                # AND shrink under multi-solid smooth-min (`f_v_u < -conv_tol_pre`)!
                iv0, iv1, iv2 = inv_v[:n_t_b], inv_v[n_t_b:2 * n_t_b], inv_v[2 * n_t_b:]
                need_proj_u = np.isfinite(f_v_u) & (
                    (f_v_u < -conv_tol_pre) if prim_b.sign > 0 else (np.abs(f_v_u) > conv_tol_pre)
                )
                tri_shifted = need_proj_u[iv0] | need_proj_u[iv1] | need_proj_u[iv2]
                if prim_b.sign > 0 and owned_c:
                    tri_shrunk_pos = (
                        np.isfinite(f_v_u[iv0]) & np.isfinite(f_v_u[iv1]) & np.isfinite(f_v_u[iv2])
                        & (f_v_u[iv0] > conv_tol_pre) & (f_v_u[iv1] > conv_tol_pre) & (f_v_u[iv2] > conv_tol_pre)
                    )
                    if np.any(tri_shrunk_pos):
                        tri_shifted |= tri_shrunk_pos
                        need_proj_u = need_proj_u.copy()
                        need_proj_u[iv0[tri_shrunk_pos]] = True
                        need_proj_u[iv1[tri_shrunk_pos]] = True
                        need_proj_u[iv2[tri_shrunk_pos]] = True
                tri_unshifted = ~tri_shifted
                cav_idx_cur = cav_pid_to_idx.get(prim_b.pid, 0) if prim_b.sign < 0 else -1

                # (A) Unshifted triangles: verify outward normal matches combined body normal (+ unique cavity ownership!)
                if np.any(tri_unshifted):
                    u_idx = np.flatnonzero(tri_unshifted)
                    uc_pts = fctrs[u_idx]
                    n_body_u, ok_nu = _eval_body_unit_normal(uc_pts, eps_fd_pre)
                    keep_u = ok_nu & (np.sum(n_body_u * fn_out[u_idx], axis=1) > 0.15)
                    if prim_b.sign < 0 and len(owned_c) >= 2:
                        keep_u &= (_cav_owners(uc_pts) == cav_idx_cur)
                    if np.any(keep_u):
                        sel_u = u_idx[keep_u]
                        uv_u = fuv[sel_u]
                        j_env_u = (
                            _init_shell_tri_jacobian_envelope(prim_b, uv_u, sh_side, rng_env_pre, safety_mult=1.65)
                            if sh_side != 0 else None
                        )
                        extra_chunks.append((
                            fv0[sel_u], fv1[sel_u], fv2[sel_u],
                            np.full(len(sel_u), ci, dtype=np.int32),
                            (prim_b, sh_side, s_c, owned_c, uv_u, j_env_u),
                        ))
                        all_param_ctrs_list.append(fctrs[sel_u])
                        all_param_nout_list.append(n_body_u[keep_u])

                # (B) Smooth-union shifted triangles: project vertices & enforce all non-folding / unique-owner invariants!
                if np.any(tri_shifted):
                    v_proj = v_uniq.copy()
                    f_proj_v = f_v_u.copy()
                    idx_np = np.flatnonzero(need_proj_u)
                    vp_new, fp_new = _project_points_monotonic_to_zero(
                        body,
                        v_uniq[idx_np],
                        eps_fd=eps_fd_pre,
                        max_step=max_step_pre,
                        conv_tol=conv_tol_pre,
                        max_iters=32,
                    )
                    ok_vp = np.all(np.isfinite(vp_new), axis=1) & np.isfinite(fp_new) & (np.abs(fp_new) <= res_tol_pre)
                    if np.any(ok_vp):
                        v_proj[idx_np[ok_vp]] = vp_new[ok_vp]
                        f_proj_v[idx_np[ok_vp]] = fp_new[ok_vp]
                    v_ok_u = (~need_proj_u) | (np.isfinite(f_proj_v) & (np.abs(f_proj_v) <= res_tol_pre))
                    s_idx = np.flatnonzero(tri_shifted)
                    tri_conv = v_ok_u[iv0[s_idx]] & v_ok_u[iv1[s_idx]] & v_ok_u[iv2[s_idx]]
                    if np.any(tri_conv):
                        sc_idx = s_idx[tri_conv]
                        pv0 = v_proj[iv0[sc_idx]]
                        pv1 = v_proj[iv1[sc_idx]]
                        pv2 = v_proj[iv2[sc_idx]]
                        rv0, rv1, rv2 = fv0[sc_idx], fv1[sc_idx], fv2[sc_idx]
                        disp0, disp1, disp2 = pv0 - rv0, pv1 - rv1, pv2 - rv2
                        rn_s = fn_out[sc_idx]
                        # Exact zero-sag curved centroid (`fctrs + mean vertex displacement`) so ultra-thin
                        # shells (`5–20 um`) NEVER sag across the shell midplane onto the wrong side!
                        pc_init = fctrs[sc_idx] + (disp0 + disp1 + disp2) / 3.0
                        # Invariant 1: per-vertex sign-consistent non-folding displacement along the SDF zero-crossing
                        # direction (`rn_s = +grad(body_sdf)`: `f_raw < 0` moves along `+rn_s`, `f_raw > 0` moves along `-rn_s` —
                        # holds universally for solid inflation, cavity expansion, AND multi-solid cavity shrinkage!).
                        f_raw0 = f_v_u[iv0[sc_idx]]
                        f_raw1 = f_v_u[iv1[sc_idx]]
                        f_raw2 = f_v_u[iv2[sc_idx]]
                        s_dir0 = np.where(f_raw0 > conv_tol_pre, -1.0, 1.0)
                        s_dir1 = np.where(f_raw1 > conv_tol_pre, -1.0, 1.0)
                        s_dir2 = np.where(f_raw2 > conv_tol_pre, -1.0, 1.0)
                        d_fold_tol = max(2e-5, 0.05 * float(s_c.shell)) if float(s_c.shell) > 0.0 else 5e-5
                        nf0 = (s_dir0 * np.sum(disp0 * rn_s, axis=1)) >= -d_fold_tol
                        nf1 = (s_dir1 * np.sum(disp1 * rn_s, axis=1)) >= -d_fold_tol
                        nf2 = (s_dir2 * np.sum(disp2 * rn_s, axis=1)) >= -d_fold_tol
                        # Edge stretch guard against jumping across topological seams
                        raw_e = np.maximum(
                            np.linalg.norm(rv1 - rv0, axis=1),
                            np.maximum(np.linalg.norm(rv2 - rv1, axis=1), np.linalg.norm(rv0 - rv2, axis=1)),
                        )
                        proj_e = np.maximum(
                            np.linalg.norm(pv1 - pv0, axis=1),
                            np.maximum(np.linalg.norm(pv2 - pv1, axis=1), np.linalg.norm(pv0 - pv2, axis=1)),
                        )
                        no_jump = proj_e <= (6.0 * raw_e + 2.0 * max(smooth_margin, cav_smooth_margin) + 1e-4)
                        pre_keep = nf0 & nf1 & nf2 & no_jump
                        if np.any(pre_keep):
                            pk = np.flatnonzero(pre_keep)
                            pc_k, f_pc_k = _project_points_monotonic_to_zero(
                                body,
                                pc_init[pk],
                                eps_fd=eps_fd_pre,
                                max_step=max_step_pre,
                                conv_tol=conv_tol_pre,
                                max_iters=24,
                            )
                            # Invariant 2 & 3: post-projection solid + cavity unique ownership + zero-level convergence + same-side normals!
                            own_pc_ok = (_tri_owners(pc_k) == ci)
                            if prim_b.sign < 0 and len(owned_c) >= 2:
                                own_pc_ok &= (_cav_owners(pc_k) == cav_idx_cur)
                            rn_k = rn_s[pk]
                            n_pc_k, ok_npc = _eval_body_unit_normal(pc_k, eps_fd_pre)
                            n_v0_k, ok_nv0 = _eval_body_unit_normal(pv0[pk], eps_fd_pre)
                            n_v1_k, ok_nv1 = _eval_body_unit_normal(pv1[pk], eps_fd_pre)
                            n_v2_k, ok_nv2 = _eval_body_unit_normal(pv2[pk], eps_fd_pre)
                            ok_sh_tri = (
                                own_pc_ok
                                & np.all(np.isfinite(pc_k), axis=1)
                                & np.isfinite(f_pc_k)
                                & (np.abs(f_pc_k) <= res_tol_pre)
                                & ok_npc & ok_nv0 & ok_nv1 & ok_nv2
                                & (np.sum(n_pc_k * rn_k, axis=1) > 0.15)
                                & (np.sum(n_v0_k * rn_k, axis=1) > 0.05)
                                & (np.sum(n_v1_k * rn_k, axis=1) > 0.05)
                                & (np.sum(n_v2_k * rn_k, axis=1) > 0.05)
                            )
                            # Invariant 4: Strict adaptive two-sided true zero-crossing verification & snap!
                            # Rejects submerged closed-gap ridges (`f_max < 0`) AND grazing positive ghosts while
                            # snapping arbitrarily narrow genuine open gaps (`+2 nm` / `0.45 um` at `k=80000` or `k=200`)!
                            if np.any(ok_sh_tri):
                                zc_idx = np.flatnonzero(ok_sh_tri)
                                pc_z, f_z, ok_z = _verify_and_snap_zero_crossing(
                                    pc_k[zc_idx],
                                    f_pc_k[zc_idx],
                                    n_pc_k[zc_idx],
                                    eps_fd_pre,
                                    max(4.0 * res_tol_pre, 2e-5),
                                    shell_cap=float(s_c.shell),
                                )
                                pc_k[zc_idx] = pc_z
                                f_pc_k[zc_idx] = f_z
                                ok_sh_tri[zc_idx] = ok_z & np.isfinite(f_z) & (np.abs(f_z) <= res_tol_pre)
                            if np.any(ok_sh_tri):
                                ok_k = pk[ok_sh_tri]
                                # Emit projected triangles with sag-free curved-displacement descriptor so area uses
                                # exact post-projection 3D triangle area AND sampling starts on the exact curved sheet!
                                extra_chunks.append((
                                    pv0[ok_k], pv1[ok_k], pv2[ok_k],
                                    np.full(len(ok_k), ci, dtype=np.int32),
                                    ("shifted_disp", prim_b, sh_side, fuv[sc_idx[ok_k]], disp0[ok_k], disp1[ok_k], disp2[ok_k]),
                                ))
                                all_param_ctrs_list.append(pc_k[ok_sh_tri])
                                all_param_nout_list.append(n_pc_k[ok_sh_tri])

    # Unified projected-zero-level-set normal-aware global MC replacement across ALL carved/shell primitives:
    # project MC centroids onto `eval_body_sdf_v25 == 0` BEFORE evaluating normals & coverage so coarse MC grid
    # offsets near ultra-thin (`5 um`) shells NEVER flip normals or leave duplicate MC triangles on covered sheets!
    if all_param_ctrs_list and len(g_ctrs) > 0:
        all_p_ctrs = np.vstack(all_param_ctrs_list)
        all_p_nout = np.vstack(all_param_nout_list)
        g_carved_idx = np.flatnonzero(keep_g & np.isin(g_owners, carved_ids))
        if len(g_carved_idx) > 0:
            g_sub = g_ctrs[g_carved_idx]
            min_b_mc = max(min(float(np.min(s.size)) for s in live_solids), 1e-12)
            res_tol_mc = min(5e-6, max(1e-8, 2.0e-4 * min_b_mc))
            eps_mc_n = min(5e-6, 0.10 * min_cell, 1e-4 * min_b_mc)
            g_sub_p, f_g_p = _project_points_monotonic_to_zero(
                body,
                g_sub,
                eps_fd=eps_mc_n,
                max_step=max(0.5 * max_cell_diag, 2.0 * smooth_margin, 1e-9),
                conv_tol=min(1e-6, 0.1 * res_tol_mc),
                max_iters=24,
            )
            conv_g = np.all(np.isfinite(g_sub_p), axis=1) & np.isfinite(f_g_p) & (np.abs(f_g_p) <= res_tol_mc)
            drop_local = ~conv_g
            if np.any(conv_g):
                gp_ok = g_sub_p[conv_g]
                p_tree = cKDTree(all_p_ctrs)
                k_nn = min(16, len(all_p_ctrs))
                d_to_p, nn_p = p_tree.query(gp_ok, k=k_nn)
                if k_nn == 1:
                    d_to_p = d_to_p[:, None]
                    nn_p = nn_p[:, None]
                n_g_sub, ok_ng = _eval_body_unit_normal(gp_ok, eps_mc_n)
                dots_k = np.einsum("ij,ikj->ik", n_g_sub, all_p_nout[nn_p])
                cov_g = ok_ng & np.any((d_to_p <= 1.15 * max_cell_diag) & (dots_k > 0.25), axis=1)
                drop_local[conv_g] = cov_g
            keep_g[g_carved_idx[drop_local]] = False

    # Extract local high-res 44^3 Marching Cubes for slender uncarved primitives
    res_loc = 44
    fine_replaced: list[int] = []
    for fi in fine_ids:
        l_lo, l_hi = part_aabbs[fi][0].copy(), part_aabbs[fi][1].copy()
        l_span0 = np.maximum(l_hi - l_lo, 0.004)
        l_lo = l_lo - 0.08 * l_span0
        l_hi = l_hi + 0.08 * l_span0
        l_vol_fin = None
        l_lo_used = l_lo.copy()
        ldx = ldy = ldz = 0.001
        loc_clipped = True
        for exp_l in range(6):
            lo_t, hi_t = l_lo.copy(), l_hi.copy()
            lx = np.linspace(lo_t[0], hi_t[0], res_loc)
            ly = np.linspace(lo_t[1], hi_t[1], res_loc)
            lz = np.linspace(lo_t[2], hi_t[2], res_loc)
            ldx_t, ldy_t, ldz_t = float(lx[1] - lx[0]), float(ly[1] - ly[0]), float(lz[1] - lz[0])
            lxx, lyy, lzz = np.meshgrid(lx, ly, lz, indexing="ij")
            l_pts = np.column_stack([lxx.ravel(), lyy.ravel(), lzz.ravel()])
            l_vol_t = eval_body_sdf_v25(body, l_pts).reshape((res_loc, res_loc, res_loc))
            l_vol_fin = l_vol_t
            l_lo_used = lo_t
            ldx, ldy, ldz = ldx_t, ldy_t, ldz_t

            # Check ONLY boundary nodes owned by `fi` (other primitives crossing `fi`'s local box are expected!)
            cur_lspan = np.maximum(hi_t - lo_t, 0.008)
            grow_l = 0.35 * (1.25 ** min(exp_l, 3))
            c_l = False
            face_checks = [
                (0, True, l_vol_t[0, :, :], np.column_stack([np.full(res_loc * res_loc, lo_t[0]), lyy[0, :, :].ravel(), lzz[0, :, :].ravel()])),
                (0, False, l_vol_t[-1, :, :], np.column_stack([np.full(res_loc * res_loc, hi_t[0]), lyy[-1, :, :].ravel(), lzz[-1, :, :].ravel()])),
                (1, True, l_vol_t[:, 0, :], np.column_stack([lxx[:, 0, :].ravel(), np.full(res_loc * res_loc, lo_t[1]), lzz[:, 0, :].ravel()])),
                (1, False, l_vol_t[:, -1, :], np.column_stack([lxx[:, -1, :].ravel(), np.full(res_loc * res_loc, hi_t[1]), lzz[:, -1, :].ravel()])),
                (2, True, l_vol_t[:, :, 0], np.column_stack([lxx[:, :, 0].ravel(), lyy[:, :, 0].ravel(), np.full(res_loc * res_loc, lo_t[2])])),
                (2, False, l_vol_t[:, :, -1], np.column_stack([lxx[:, :, -1].ravel(), lyy[:, :, -1].ravel(), np.full(res_loc * res_loc, hi_t[2])])),
            ]
            for ax_f, is_lo, f_vals, f_pts in face_checks:
                neg_m = f_vals.ravel() < 0.0
                if np.any(neg_m):
                    if np.any(_tri_owners(f_pts[neg_m]) == fi):
                        if is_lo:
                            l_lo[ax_f] = lo_t[ax_f] - grow_l * cur_lspan[ax_f]
                        else:
                            l_hi[ax_f] = hi_t[ax_f] + grow_l * cur_lspan[ax_f]
                        c_l = True
            loc_clipped = c_l
            if not c_l:
                break

        if (not loc_clipped) and (l_vol_fin is not None) and float(np.min(l_vol_fin)) < 0.0 and float(np.max(l_vol_fin)) > 0.0:
            vl, fl, _, _ = marching_cubes(l_vol_fin, level=0.0, spacing=(ldx, ldy, ldz))
            vl = vl + l_lo_used[None, :]
            vl0, vl1, vl2 = vl[fl[:, 0]], vl[fl[:, 1]], vl[fl[:, 2]]
            owners_l = _tri_owners((vl0 + vl1 + vl2) / 3.0)
            keep_l = (owners_l == fi)
            if np.any(keep_l):
                extra_chunks.append((vl0[keep_l], vl1[keep_l], vl2[keep_l], np.full(int(np.sum(keep_l)), fi, dtype=np.int32), None))
                fine_replaced.append(fi)
                min_cell = min(min_cell, ldx, ldy, ldz)

    if fine_replaced and len(vg0) > 0:
        keep_g &= ~np.isin(g_owners, fine_replaced)

    mesh_chunks: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[Nuxel, int, Nuxel, list[Nuxel], np.ndarray, np.ndarray | None] | None]] = []
    if len(vg0) > 0 and np.any(keep_g):
        mesh_chunks.append((vg0[keep_g], vg1[keep_g], vg2[keep_g], g_owners[keep_g], None))
    for ch in extra_chunks:
        if len(ch[0]) > 0:
            mesh_chunks.append(ch)

    if not mesh_chunks:
        raise ValueError(f"NuxelBody {body.id!r} has no valid eval_body_sdf_v25 == 0 isosurface")

    def _is_jac_param(p_info_x: object) -> bool:
        return isinstance(p_info_x, tuple) and len(p_info_x) == 6 and p_info_x[5] is not None

    def _rebuild_mesh_arrays() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        v0_r = np.vstack([ch[0] for ch in mesh_chunks])
        v1_r = np.vstack([ch[1] for ch in mesh_chunks])
        v2_r = np.vstack([ch[2] for ch in mesh_chunks])
        own_r = np.concatenate([ch[3] for ch in mesh_chunks])
        cids_r = np.concatenate([np.full(len(ch[0]), ci_ch, dtype=np.int32) for ci_ch, ch in enumerate(mesh_chunks)])
        coffs_r = np.cumsum([0] + [len(ch[0]) for ch in mesh_chunks[:-1]])
        ap_r: list[np.ndarray] = []
        for ch in mesh_chunks:
            p_info_a = ch[4]
            if _is_jac_param(p_info_a):
                uv_a = p_info_a[4]
                a_uv_a = 0.5 * np.abs(
                    (uv_a[:, 3] - uv_a[:, 1]) * (uv_a[:, 6] - uv_a[:, 2])
                    - (uv_a[:, 5] - uv_a[:, 1]) * (uv_a[:, 4] - uv_a[:, 2])
                )
                ap_r.append(a_uv_a * p_info_a[5])
            else:
                ap_r.append(0.5 * np.linalg.norm(np.cross(ch[1] - ch[0], ch[2] - ch[0]), axis=1))
        ar_r = np.concatenate(ap_r)
        tot_r = float(np.sum(ar_r))
        if not math.isfinite(tot_r) or tot_r <= 1e-18:
            raise ValueError(f"NuxelBody {body.id!r} produced degenerate zero-area isosurface")
        return v0_r, v1_r, v2_r, own_r, cids_r, coffs_r, ar_r, ar_r / tot_r

    v0, v1, v2, tri_owner_all, chunk_ids, chunk_offsets, areas, probs = _rebuild_mesh_arrays()
    rng = np.random.default_rng(seed)
    min_body_dim = max(min(float(np.min(s.size)) for s in live_solids), 1e-12)
    min_feat_dim = max(
        min(
            min(float(np.min(s.size)), 0.5 * float(s.shell)) if float(s.shell) > 0.0 else float(np.min(s.size))
            for s in live_solids
        ),
        1e-12,
    )
    eps_fd = max(1e-10, min(1e-7, 0.10 * min_cell, 1e-4 * min_body_dim, 0.05 * min_feat_dim, 0.002 / k_eff))
    max_step = max(0.5 * max_cell_diag, 2.0 * smooth_margin, 1e-9)
    res_tol = min(5e-6, max(1e-8, 2.0e-4 * min_body_dim))  # strict scale-free <= 0.005 mm residual contract
    conv_tol = min(1e-11, 1e-5 * res_tol)

    def _project_monotonic(p_init: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return _project_points_monotonic_to_zero(
            body, p_init, eps_fd=eps_fd, max_step=max_step, conv_tol=conv_tol, max_iters=32
        )

    def _project_param_side_preserving(
        prim_b: Nuxel,
        s_c: Nuxel,
        owned_c: list[Nuxel],
        p_exact: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Side-preserving projection for exact curved parametric points (NEVER crosses thin-wall midline!)."""
        p_out = p_exact.copy()
        f_out = eval_body_sdf_v25(body, p_exact)
        pos_m = np.isfinite(f_out) & (f_out > conv_tol)
        neg_m = np.isfinite(f_out) & (f_out < -conv_tol)

        if np.any(pos_m):
            idx_p = np.flatnonzero(pos_m)
            pp = p_exact[idx_p]
            feat_min_p = min(float(np.min(prim_b.size)), 0.5 * float(prim_b.shell)) if float(prim_b.shell) > 0.0 else float(np.min(prim_b.size))
            eps_gn = min(1e-6, 1e-2 * max(feat_min_p, 1e-12))
            gp = np.zeros_like(pp)
            for ax in range(3):
                qh, ql = pp.copy(), pp.copy()
                qh[:, ax] += eps_gn
                ql[:, ax] -= eps_gn
                gp[:, ax] = (prim_b.sdf(qh) - prim_b.sdf(ql)) / (2.0 * eps_gn)
            gpn = np.linalg.norm(gp, axis=1)
            ok_g = gpn > 1e-9
            f_pos_res = np.full(len(idx_p), np.inf, dtype=np.float64)
            p_pos_res = pp.copy()
            if np.any(ok_g):
                sub_ok = np.flatnonzero(ok_g)
                p_g = pp[sub_ok]
                n_out_p = gp[sub_ok] / gpn[sub_ok, None]
                mat_d = -n_out_p if prim_b.sign > 0 else n_out_p
                if prim_b.sign > 0:
                    w_parts_p: list[np.ndarray] = [
                        np.asarray(c.sdf(p_g), dtype=np.float64).reshape(-1) for c in owned_c
                    ]
                    if float(s_c.shell) > 0.0:
                        w_parts_p.append(np.full(len(p_g), float(s_c.shell), dtype=np.float64))
                    w_opp = np.min(np.stack(w_parts_p, axis=0), axis=0) if w_parts_p else np.full(len(p_g), float(np.min(s_c.size)), dtype=np.float64)
                else:
                    w_opp = -np.asarray(s_c.sdf(p_g), dtype=np.float64).reshape(-1)
                    if float(prim_b.shell) > 0.0:
                        w_opp = np.minimum(w_opp, float(prim_b.shell))
                w_full_p = np.where(np.isfinite(w_opp) & (w_opp > 1e-10), np.maximum(w_opp, 1e-9), 5e-4)
                w_c = np.minimum(w_full_p, 0.008)
                f_pg = np.maximum(f_out[idx_p[sub_ok]], 0.0)
                t_sh_p = np.clip(0.5 * (f_pg + w_full_p), 1e-9, w_full_p)[:, None]
                # Build sorted depth candidates per point so we ALWAYS bracket the NEAREST (same-side) zero crossing!
                fracs = np.asarray([0.05, 0.15, 0.28, 0.40, 0.50, 0.62, 0.78], dtype=np.float64)
                fracs_full = np.asarray([0.50, 0.80, 0.92, 0.98], dtype=np.float64)
                fixed = np.asarray([1.0e-7, 2.0e-6, 1.5e-5, 6.0e-5, 2.5e-4, 1.0e-3], dtype=np.float64)
                t_cand = np.hstack([
                    w_c[:, None] * fracs[None, :],
                    w_full_p[:, None] * fracs_full[None, :],
                    t_sh_p,
                    np.broadcast_to(fixed[None, :], (len(p_g), len(fixed))),
                ])
                t_cand = np.sort(t_cand, axis=1)  # (N_ok, 13) ascending per point!
                n_k = t_cand.shape[1]
                q_all = (p_g[:, None, :] + t_cand[:, :, None] * mat_d[:, None, :]).reshape(-1, 3)
                d_all = eval_body_sdf_v25(body, q_all).reshape(len(p_g), n_k)
                neg_hit = np.isfinite(d_all) & (d_all < -LIVE_SDF_TOL)
                has_neg = np.any(neg_hit, axis=1)
                hi_t_all = np.zeros(len(p_g), dtype=np.float64)
                lo_t_all = np.zeros(len(p_g), dtype=np.float64)
                if np.any(has_neg):
                    hb0 = np.flatnonzero(has_neg)
                    first_k = np.argmax(neg_hit[hb0], axis=1)
                    hi_t_all[hb0] = t_cand[hb0, first_k]
                    lo_t_all[hb0] = np.where(first_k > 0, t_cand[hb0, np.maximum(first_k - 1, 0)], 0.0)
                # Adaptive 24-step golden-section fallback for any remaining point whose thin surviving film fell
                # between discrete candidates (e.g., extreme near-extinction low-k smooth-max wall `k=36.49`)!
                miss_p = np.flatnonzero((~has_neg) & np.isfinite(w_opp) & (w_opp > 1e-10))
                if len(miss_p) > 0:
                    phi_inv_p = 0.6180339887498949
                    phi_c_p = 1.0 - phi_inv_p
                    a_p = np.zeros(len(miss_p), dtype=np.float64)
                    b_p = w_full_p[miss_p].copy()
                    pg_m = p_g[miss_p]
                    md_m = mat_d[miss_p]
                    x1_p = a_p + phi_c_p * (b_p - a_p)
                    x2_p = a_p + phi_inv_p * (b_p - a_p)
                    f1_p = eval_body_sdf_v25(body, pg_m + x1_p[:, None] * md_m)
                    f2_p = eval_body_sdf_v25(body, pg_m + x2_p[:, None] * md_m)
                    t_found_p = np.full(len(miss_p), np.nan, dtype=np.float64)
                    h1_p = np.isfinite(f1_p) & (f1_p < -LIVE_SDF_TOL)
                    h2_p = (~h1_p) & np.isfinite(f2_p) & (f2_p < -LIVE_SDF_TOL)
                    t_found_p = np.where(h1_p, x1_p, np.where(h2_p, x2_p, t_found_p))
                    found_p = np.isfinite(t_found_p)
                    for _ in range(24):
                        act_p = ~found_p
                        if not np.any(act_p):
                            break
                        ai = np.flatnonzero(act_p)
                        gl = np.where(np.isfinite(f1_p[ai]), f1_p[ai], np.inf) <= np.where(np.isfinite(f2_p[ai]), f2_p[ai], np.inf)
                        bn = np.where(gl, x2_p[ai], b_p[ai])
                        an = np.where(gl, a_p[ai], x1_p[ai])
                        x2n = np.where(gl, x1_p[ai], an + phi_inv_p * (bn - an))
                        x1n = np.where(gl, an + phi_c_p * (bn - an), x2_p[ai])
                        tev = np.where(gl, x1n, x2n)
                        fev = eval_body_sdf_v25(body, pg_m[ai] + tev[:, None] * md_m[ai])
                        f2_p[ai] = np.where(gl, f1_p[ai], fev)
                        f1_p[ai] = np.where(gl, fev, f2_p[ai])
                        a_p[ai], b_p[ai], x1_p[ai], x2_p[ai] = an, bn, x1n, x2n
                        hs = np.isfinite(fev) & (fev < -LIVE_SDF_TOL)
                        if np.any(hs):
                            t_found_p[ai[hs]] = tev[hs]
                            found_p[ai[hs]] = True
                    if np.any(found_p):
                        fp_loc = np.flatnonzero(found_p)
                        fp_idx = miss_p[fp_loc]
                        t_hi_g = t_found_p[fp_loc]
                        # Bracket from largest positive candidate strictly below `t_hi_g` (or 0.0)
                        tc_sub = t_cand[fp_idx]
                        below = tc_sub < t_hi_g[:, None]
                        t_lo_g = np.where(np.any(below, axis=1), np.max(np.where(below, tc_sub, 0.0), axis=1), 0.0)
                        hi_t_all[fp_idx] = t_hi_g
                        lo_t_all[fp_idx] = t_lo_g
                        has_neg[fp_idx] = True
                if np.any(has_neg):
                    hb_idx = np.flatnonzero(has_neg)
                    hi_t = hi_t_all[hb_idx]
                    lo_t = lo_t_all[hb_idx]
                    p_b = p_g[hb_idx]
                    m_b = mat_d[hb_idx]
                    # 24 vectorized iterations of 1D bisection -> exact same-side zero-surface (< 1e-10 m)!
                    for _ in range(24):
                        mid_t = 0.5 * (lo_t + hi_t)
                        f_mid = eval_body_sdf_v25(body, p_b + mid_t[:, None] * m_b)
                        go_hi = f_mid > 0.0
                        lo_t = np.where(go_hi, mid_t, lo_t)
                        hi_t = np.where(go_hi, hi_t, mid_t)
                    t_star = 0.5 * (lo_t + hi_t)
                    p_star = p_b + t_star[:, None] * m_b
                    f_star = eval_body_sdf_v25(body, p_star)
                    p_pos_res[sub_ok[hb_idx]] = p_star
                    f_pos_res[sub_ok[hb_idx]] = f_star
            p_out[idx_p] = p_pos_res
            f_out[idx_p] = f_pos_res

        if np.any(neg_m):
            idx_n = np.flatnonzero(neg_m)
            pn, fn = _project_monotonic(p_exact[idx_n])
            p_out[idx_n] = pn
            f_out[idx_n] = fn
        return p_out, f_out

    def _sample_from_indices(
        f_sel: np.ndarray,
        r1: np.ndarray,
        r2: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        # Strictly initialize to NaN / +inf (NEVER np.empty!) so aborted chunks can NEVER leak garbage coordinates!
        p_proj = np.full((len(f_sel), 3), np.nan, dtype=np.float64)
        f_proj = np.full(len(f_sel), np.inf, dtype=np.float64)
        ch_sel = chunk_ids[f_sel]
        env_raised = False
        for ci_ch, ch in enumerate(mesh_chunks):
            m_ch = ch_sel == ci_ch
            if not np.any(m_ch):
                continue
            loc_pos = np.flatnonzero(m_ch)
            g_idx = f_sel[loc_pos]
            w0 = 1.0 - r1[loc_pos]
            w1 = r1[loc_pos] * (1.0 - r2[loc_pos])
            w2 = r1[loc_pos] * r2[loc_pos]
            p_info = ch[4]
            if p_info is None:
                p_raw = w0[:, None] * v0[g_idx] + w1[:, None] * v1[g_idx] + w2[:, None] * v2[g_idx]
                pp, fp = _project_monotonic(p_raw)
            elif isinstance(p_info, tuple) and len(p_info) == 7 and p_info[0] == "shifted_disp":
                _, prim_b, sh_side, uv_tris, d0_ch, d1_ch, d2_ch = p_info
                loc_t = g_idx - int(chunk_offsets[ci_ch])
                uv_s = uv_tris[loc_t]
                f_sub_s = uv_s[:, 0].astype(np.int32)
                u_s = w0 * uv_s[:, 1] + w1 * uv_s[:, 3] + w2 * uv_s[:, 5]
                v_s = w0 * uv_s[:, 2] + w1 * uv_s[:, 4] + w2 * uv_s[:, 6]
                p_curv = _eval_sq_on_cube_uv(prim_b, f_sub_s, u_s, v_s, shell_side=sh_side)
                disp_s = w0[:, None] * d0_ch[loc_t] + w1[:, None] * d1_ch[loc_t] + w2[:, None] * d2_ch[loc_t]
                p_init_s = p_curv + disp_s
                fin_s = np.all(np.isfinite(p_init_s), axis=1)
                if np.all(fin_s):
                    pp, fp = _project_monotonic(p_init_s)
                else:
                    pp = np.full_like(p_init_s, np.nan)
                    fp = np.full(len(p_init_s), np.inf, dtype=np.float64)
                    if np.any(fin_s):
                        pp_ok, fp_ok = _project_monotonic(p_init_s[fin_s])
                        pp[fin_s] = pp_ok
                        fp[fin_s] = fp_ok
            else:
                prim_b, sh_side, s_c, owned_c, uv_tris, j_env_ch = p_info
                loc_t = g_idx - int(chunk_offsets[ci_ch])
                uv_s = uv_tris[loc_t]
                f_sub_s = uv_s[:, 0].astype(np.int32)
                u_s = w0 * uv_s[:, 1] + w1 * uv_s[:, 3] + w2 * uv_s[:, 5]
                v_s = w0 * uv_s[:, 2] + w1 * uv_s[:, 4] + w2 * uv_s[:, 6]
                p_exact = _eval_sq_on_cube_uv(prim_b, f_sub_s, u_s, v_s, shell_side=sh_side)
                fin_e = np.all(np.isfinite(p_exact), axis=1)
                if j_env_ch is not None and np.any(fin_e):
                    j_s_ch = _eval_shell_uv_jacobian(prim_b, f_sub_s[fin_e], u_s[fin_e], v_s[fin_e], sh_side)
                    fin_e_idx = np.flatnonzero(fin_e)
                    lt_fin = loc_t[fin_e]
                    j_ok = np.isfinite(j_s_ch) & (j_s_ch > 0.0)
                    if np.any(j_ok):
                        ov_m = j_ok & (j_s_ch > j_env_ch[lt_fin] * (1.0 + 1e-12))
                        if np.any(ov_m):
                            # Strictly subdivide offending triangles 4-way & raise envelopes (NEVER silently clip!)
                            max_j_ch: dict[int, float] = {}
                            for ov_i in np.flatnonzero(ov_m):
                                ti_loc = int(lt_fin[int(ov_i)])
                                jv_i = float(j_s_ch[int(ov_i)])
                                if jv_i > max_j_ch.get(ti_loc, 0.0):
                                    max_j_ch[ti_loc] = jv_i
                            bad_t_ch = np.asarray(sorted(max_j_ch.keys()), dtype=np.int64)
                            if len(uv_tris) + 3 * len(bad_t_ch) <= 200000:
                                keep_m_ch = np.ones(len(uv_tris), dtype=bool)
                                keep_m_ch[bad_t_ch] = False
                                sub_uv_ch = _subdivide_uv_tris_4way(uv_tris[bad_t_ch])
                                sub_j_ch = _init_shell_tri_jacobian_envelope(prim_b, sub_uv_ch, sh_side, rng, safety_mult=1.85)
                                p_floor_ch = np.tile(np.array([2.5 * max_j_ch[int(bt)] for bt in bad_t_ch], dtype=np.float64), 4)
                                sub_j_ch = np.maximum(sub_j_ch, p_floor_ch)
                                # Reconstruct dummy 3D vertices for subdivided UV tris (area uses a_uv * j_env_ch)
                                sv0_c = _eval_sq_on_cube_uv(prim_b, sub_uv_ch[:, 0].astype(np.int32), sub_uv_ch[:, 1], sub_uv_ch[:, 2], shell_side=sh_side)
                                sv1_c = _eval_sq_on_cube_uv(prim_b, sub_uv_ch[:, 0].astype(np.int32), sub_uv_ch[:, 3], sub_uv_ch[:, 4], shell_side=sh_side)
                                sv2_c = _eval_sq_on_cube_uv(prim_b, sub_uv_ch[:, 0].astype(np.int32), sub_uv_ch[:, 5], sub_uv_ch[:, 6], shell_side=sh_side)
                                own_val = int(ch[3][0])
                                new_v0 = np.vstack([ch[0][keep_m_ch], sv0_c]) if np.any(keep_m_ch) else sv0_c
                                new_v1 = np.vstack([ch[1][keep_m_ch], sv1_c]) if np.any(keep_m_ch) else sv1_c
                                new_v2 = np.vstack([ch[2][keep_m_ch], sv2_c]) if np.any(keep_m_ch) else sv2_c
                                new_own = np.full(len(new_v0), own_val, dtype=np.int32)
                                new_uv = np.vstack([uv_tris[keep_m_ch], sub_uv_ch]) if np.any(keep_m_ch) else sub_uv_ch
                                new_j = np.concatenate([j_env_ch[keep_m_ch], sub_j_ch]) if np.any(keep_m_ch) else sub_j_ch
                                mesh_chunks[ci_ch] = (new_v0, new_v1, new_v2, new_own, (prim_b, sh_side, s_c, owned_c, new_uv, new_j))
                            else:
                                for bt_k, jv_k in max_j_ch.items():
                                    j_env_ch[bt_k] = max(j_env_ch[bt_k], 3.0 * jv_k)
                            env_raised = True
                            continue
                    acc_p_ch = np.where(j_ok, j_s_ch / np.maximum(j_env_ch[lt_fin], 1e-300), 0.0)
                    keep_ar_ch = rng.random(len(acc_p_ch)) <= acc_p_ch
                    fin_e[fin_e_idx[~keep_ar_ch]] = False
                if np.all(fin_e):
                    pp, fp = _project_param_side_preserving(prim_b, s_c, owned_c, p_exact)
                else:
                    pp = p_exact.copy()
                    fp = np.full(len(p_exact), np.inf, dtype=np.float64)
                    if np.any(fin_e):
                        pp_ok, fp_ok = _project_param_side_preserving(prim_b, s_c, owned_c, p_exact[fin_e])
                        pp[fin_e] = pp_ok
                        fp[fin_e] = fp_ok
            p_proj[loc_pos] = pp
            f_proj[loc_pos] = fp
        # Enforce strict two-sided true zero-crossing verification on EVERY final multi-solid sample point
        # so boundary-straddling triangles NEVER leak submerged closed-gap interior points (e.g., `-62.9 nm`)!
        if (not env_raised) and len(live_solids) >= 2:
            cand_fin = np.all(np.isfinite(p_proj), axis=1) & np.isfinite(f_proj) & (np.abs(f_proj) <= res_tol)
            if np.any(cand_fin):
                cf_idx = np.flatnonzero(cand_fin)
                sh_min_f = min((float(s.shell) for s in live_solids if float(s.shell) > 0.0), default=0.0)
                p_zc, f_zc, ok_zc = _verify_and_snap_zero_crossing(
                    p_proj[cf_idx],
                    f_proj[cf_idx],
                    None,
                    eps_fd,
                    max(4.0 * res_tol, 2e-5),
                    shell_cap=sh_min_f,
                )
                p_proj[cf_idx] = p_zc
                f_proj[cf_idx] = np.where(ok_zc, f_zc, np.inf)
        return p_proj, f_proj, env_raised

    has_jac_chunks = any(_is_jac_param(ch[4]) for ch in mesh_chunks)
    accepted: list[np.ndarray] = []
    accepted_owners: list[np.ndarray] = []
    n_acc = 0
    env_clean_mb = False
    for _env_try in range(64 if has_jac_chunks else 1):
        if _env_try > 0:
            v0, v1, v2, tri_owner_all, chunk_ids, chunk_offsets, areas, probs = _rebuild_mesh_arrays()
        accepted = []
        accepted_owners = []
        n_acc = 0
        env_viol = False
        for mult in (1.5, 2.5, 4.0, 6.5):
            need = max(n_points - n_acc, 0)
            if need == 0:
                break
            n_draw = int(max(math.ceil(need * mult), 128))
            f_sel = rng.choice(len(v0), size=n_draw, p=probs)
            r1 = np.sqrt(rng.uniform(0.0, 1.0, size=n_draw))
            r2 = rng.uniform(0.0, 1.0, size=n_draw)
            p_proj, f_proj, raised_now = _sample_from_indices(f_sel, r1, r2)
            if raised_now:
                env_viol = True
                break
            ok_p = np.all(np.isfinite(p_proj), axis=1) & np.isfinite(f_proj) & (np.abs(f_proj) <= res_tol)
            if np.any(ok_p):
                accepted.append(p_proj[ok_p])
                accepted_owners.append(tri_owner_all[f_sel[ok_p]])
                n_acc += int(np.sum(ok_p))
        if not env_viol:
            env_clean_mb = True
            break

    if has_jac_chunks and not env_clean_mb:
        raise RuntimeError(
            f"NuxelBody {body.id!r} multi-part shell Jacobian envelope failed to dominate after 64 adaptive subdivisions"
        )

    if n_acc < n_points:
        raise ValueError(
            f"NuxelBody {body.id!r} failed strict zero-level-set convergence contract "
            f"({n_acc}/{n_points} points within {res_tol * 1000.0:.1f} mm)"
        )
    pts_out = np.vstack(accepted)
    own_out = np.concatenate(accepted_owners)
    if len(pts_out) > n_points:
        sel = rng.choice(len(pts_out), size=n_points, replace=False)
        pts_out = pts_out[sel]
        own_out = own_out[sel]

    # Optional minimum per-part coverage guarantee ONLY when requested by `_sample_body_surface_fast` fallback!
    # Strictly honors Jacobian envelope-raise rebuild-and-restart contract (NEVER ignores `env_raised`!).
    if _min_per_part > 0 and len(live_solids) >= 2 and n_points >= len(live_solids):
        for si in range(len(live_solids)):
            if int(np.sum(own_out == si)) >= _min_per_part:
                continue
            p_good_acc: list[np.ndarray] = []
            top_clean = False
            for _top_try in range(64 if has_jac_chunks else 1):
                if _top_try > 0:
                    v0, v1, v2, tri_owner_all, chunk_ids, chunk_offsets, areas, probs = _rebuild_mesh_arrays()
                si_tris = np.flatnonzero(tri_owner_all == si)
                if len(si_tris) == 0:
                    top_clean = True
                    break
                si_areas = areas[si_tris]
                sa_sum = float(np.sum(si_areas))
                if not math.isfinite(sa_sum) or sa_sum <= 1e-18:
                    top_clean = True
                    break
                si_probs = si_areas / sa_sum
                p_good_acc = []
                n_got = 0
                top_viol = False
                for mult_t in (8, 24, 64):
                    need_t = max(_min_per_part - n_got, 0)
                    if need_t == 0:
                        break
                    n_try = max(16, need_t * mult_t)
                    f_try = rng.choice(si_tris, size=n_try, p=si_probs)
                    r1_t = np.sqrt(rng.uniform(0.0, 1.0, size=n_try))
                    r2_t = rng.uniform(0.0, 1.0, size=n_try)
                    pt_t, ft_t, raised_t = _sample_from_indices(f_try, r1_t, r2_t)
                    if raised_t:
                        top_viol = True
                        break
                    ok_t = np.all(np.isfinite(pt_t), axis=1) & np.isfinite(ft_t) & (np.abs(ft_t) <= res_tol)
                    if np.any(ok_t):
                        p_good_acc.append(pt_t[ok_t])
                        n_got += int(np.sum(ok_t))
                if not top_viol:
                    top_clean = True
                    break
            if has_jac_chunks and not top_clean:
                raise RuntimeError(
                    f"NuxelBody {body.id!r} per-part top-up Jacobian envelope failed to dominate after 64 subdivisions"
                )
            if p_good_acc:
                p_good = np.vstack(p_good_acc)[:_min_per_part]
                counts_cur = np.bincount(own_out, minlength=len(live_solids))
                donor = int(np.argmax(counts_cur))
                donor_idx = np.flatnonzero(own_out == donor)
                if len(donor_idx) > len(p_good):
                    repl = rng.choice(donor_idx, size=len(p_good), replace=False)
                    pts_out[repl] = p_good
                    own_out[repl] = si

    # Final unconditional zero-level-set contract check across every returned point
    f_final_chk = eval_body_sdf_v25(body, pts_out)
    if not (
        np.all(np.isfinite(pts_out))
        and np.all(np.isfinite(f_final_chk))
        and np.all(np.abs(f_final_chk) <= res_tol)
    ):
        max_bad = float(np.nanmax(np.abs(f_final_chk))) if len(f_final_chk) > 0 else float("nan")
        raise ValueError(
            f"NuxelBody {body.id!r} failed final zero-level-set verification "
            f"(max |SDF|={max_bad:.3e} m > tol={res_tol:.3e} m)"
        )
    return pts_out


def _fit_part_sq_c99_fast(
    lib,
    pts_sub: np.ndarray,
    cfg: RealFitConfig,
    *,
    table_z: float | None = None,
    upright_bias: bool = False,
    max_pts: int = 180,
    iters_s1: int = 10,
    iters_s2: int = 10,
    iters_taper: int = 8,
    seed: int = 0,
    pid: str = "p0",
    level: int = 0,
    parent_pid: str | None = None,
) -> Nuxel | None:
    """Fast unconstrained-3D C99 IRLS LM fit for one sub-part point cluster (~6-12 ms/part)."""
    if len(pts_sub) < 8:
        return None
    if len(pts_sub) > max_pts:
        rng = np.random.default_rng(seed)
        pts_fit = np.ascontiguousarray(pts_sub[rng.choice(len(pts_sub), size=max_pts, replace=False)], dtype=np.float64)
    else:
        pts_fit = np.ascontiguousarray(pts_sub, dtype=np.float64)

    center, vecs, ext = _robust_pca_core(pts_fit, trim_frac=0.95, table_z=table_z)
    diag = max(float(np.linalg.norm(2.0 * ext)), 0.018)
    min_sz = max(0.003, 0.015 * diag)
    max_ext_data = float(np.max(ext))
    max_sz = max(min(1.45 * max_ext_data, 1.10 * diag), min_sz * 2.0)
    log_lo, log_hi = math.log(min_sz), math.log(max_sz)

    # Ground with C99 gap-pull ONLY if the part genuinely rests on the table (<=18 mm);
    # elevated handles keep free Z while post-LM clamp strictly enforces non-penetration below table_z!
    eff_table_z = table_z
    if eff_table_z is not None:
        z_lo_pts = float(np.percentile(pts_fit[:, 2], 5))
        if z_lo_pts > float(eff_table_z) + 0.018:
            eff_table_z = None

    hyps = [((0, 1, 2), (-2.0, -2.0)), ((0, 1, 2), (-2.0, 0.0)), ((2, 0, 1), (-2.0, 0.0))]
    B = len(hyps)
    init_pos = np.repeat(center[None, :], B, axis=0).astype(np.float64)
    init_R = np.zeros((B, 9), dtype=np.float64)
    init_lsz = np.zeros((B, 3), dtype=np.float64)
    init_eps = np.zeros((B, 2), dtype=np.float64)
    for k, (perm, e_p) in enumerate(hyps):
        R_p = vecs[:, list(perm)].copy()
        if np.linalg.det(R_p) < 0:
            R_p[:, 0] *= -1.0
        sz_p = np.clip(ext[list(perm)], min_sz, max_sz)
        init_R[k] = R_p.reshape(9)
        init_lsz[k] = np.log(sz_p)
        init_eps[k] = e_p

    out19 = np.zeros(19, dtype=np.float64)
    c_dp = ctypes.POINTER(ctypes.c_double)
    best_obj = float(lib.fit_sq_multistart_lm_c(
        pts_fit.ctypes.data_as(c_dp),
        int(len(pts_fit)),
        int(B),
        init_pos.ctypes.data_as(c_dp),
        init_R.ctypes.data_as(c_dp),
        init_lsz.ctypes.data_as(c_dp),
        init_eps.ctypes.data_as(c_dp),
        1 if eff_table_z is not None else 0,
        float(eff_table_z or 0.0),
        float(diag),
        float(log_lo),
        float(log_hi),
        1 if cfg.allow_taper else 0,
        float(cfg.min_taper_gain),
        0,
        1 if upright_bias else 0,
        float(cfg.lambda_volume),
        float(cfg.lambda_table if eff_table_z is not None else 0.0),
        int(iters_s1),
        int(iters_s2),
        int(iters_taper),
        out19.ctypes.data_as(c_dp),
    ))
    if not math.isfinite(best_obj) or not np.all(np.isfinite(out19)):
        return None
    pos_f = out19[0:3].copy()
    R_f = out19[3:12].reshape(3, 3)
    u_r, _, vt_r = np.linalg.svd(R_f)
    R_orth = u_r @ vt_r
    if np.linalg.det(R_orth) < 0:
        u_r[:, -1] *= -1.0
        R_orth = u_r @ vt_r
    q_f = quat_normalize(rotmat_to_quat(R_orth))
    sz_f = np.clip(out19[12:15].copy(), min_sz, max_sz)
    eps_f = np.clip(out19[15:17].copy(), 0.12, 1.15)
    tap_f = np.clip(out19[17:19].copy(), -0.50, 0.50)

    p_out = Nuxel(
        pid=pid,
        pos=pos_f,
        quat=q_f,
        size=sz_f,
        eps=eps_f,
        taper=tap_f,
        sign=1,
        level=level,
        parent_pid=parent_pid,
    )
    if table_z is not None:
        p_out = _enforce_table_non_penetration(p_out, table_z, pts_fit, min_sz)
    return p_out


def _extract_residual_clusters(
    pts_sor: np.ndarray,
    d_ext: np.ndarray,
    d_thr: float,
    link_radius: float,
    min_pts: int,
    min_span_m: float,
) -> list[np.ndarray]:
    """Extract spatially connected macroscopic exterior residual point clusters via cKDTree."""
    idx_res = np.flatnonzero(d_ext > d_thr)
    if len(idx_res) < min_pts:
        return []
    pts_res = pts_sor[idx_res]
    tree = cKDTree(pts_res)
    adj = tree.sparse_distance_matrix(tree, max_distance=link_radius, output_type="coo_matrix")
    n_comp, labels = connected_components(adj, directed=False)
    clusters: list[tuple[float, np.ndarray]] = []
    for cid in range(n_comp):
        loc = np.flatnonzero(labels == cid)
        if len(loc) < min_pts:
            continue
        g_idx = idx_res[loc]
        c_pts = pts_sor[g_idx]
        span = float(np.linalg.norm(c_pts.max(axis=0) - c_pts.min(axis=0)))
        if span < min_span_m:
            continue
        score = float(len(g_idx) * np.mean(d_ext[g_idx]))
        clusters.append((score, g_idx))
    clusters.sort(key=lambda item: item[0], reverse=True)
    return [g_idx for _, g_idx in clusters]


def _farthest_point_kmeans(pts: np.ndarray, k: int, n_iters: int = 12) -> np.ndarray:
    """Deterministic farthest-point-seeded K-means in 3D (naturally separates branches/arms/handles)."""
    n = len(pts)
    if k <= 1 or n <= k:
        return np.zeros(n, dtype=np.int32)
    c0 = np.mean(pts, axis=0)
    seeds = [int(np.argmax(np.sum((pts - c0[None, :]) ** 2, axis=1)))]
    min_d2 = np.sum((pts - pts[seeds[0]][None, :]) ** 2, axis=1)
    for _ in range(1, k):
        nxt = int(np.argmax(min_d2))
        seeds.append(nxt)
        d2_new = np.sum((pts - pts[nxt][None, :]) ** 2, axis=1)
        min_d2 = np.minimum(min_d2, d2_new)
    centers = pts[seeds].copy()
    labels = np.zeros(n, dtype=np.int32)
    for _ in range(n_iters):
        d2 = np.sum((pts[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        new_labels = np.argmin(d2, axis=1).astype(np.int32)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for j in range(k):
            mask = labels == j
            if np.any(mask):
                centers[j] = np.mean(pts[mask], axis=0)
    return labels


def _causal_mdl_score(
    body: NuxelBody,
    pts_sor: np.ndarray,
    tree_sor: cKDTree,
    free_np: np.ndarray | None,
    table_z: float | None,
    mp_cfg: MultiPartFitConfig,
    seed: int = 0,
) -> tuple[float, dict[str, float]]:
    """Strictly causal bidirectional scan-Chamfer + tail protrusion + free-space + MDL parsimony score."""
    d_s2m = np.abs(eval_body_sdf_v25(body, pts_sor))
    mean_s2m = float(np.mean(d_s2m))
    p95_s2m = float(np.percentile(d_s2m, 95))
    p98_s2m = float(np.percentile(d_s2m, 98))

    surf = _sample_body_surface_fast(body, n_samples=512, seed=seed)
    if len(surf) == 0:
        return 1e6, {"mean_s2m": 1.0, "mean_m2s": 1.0, "p98_s2m": 1.0, "free_viol": 1.0}
    if table_z is not None:
        vis_surf = surf[surf[:, 2] >= float(table_z) + 0.008]
        if len(vis_surf) < 32:
            vis_surf = surf
    else:
        vis_surf = surf
    d_m2s, _ = tree_sor.query(vis_surf, k=1)
    mean_m2s = float(np.mean(d_m2s))

    free_viol = 0.0
    if free_np is not None and len(free_np) > 0:
        d_free = eval_body_sdf_v25(body, free_np)
        free_viol = float(np.mean(np.maximum(-d_free, 0.0)))

    table_viol = 0.0
    if table_z is not None:
        tz = float(table_z)
        min_z = min(_primitive_min_z_world(p) for p in body.nuxels if p.sign > 0)
        if min_z < tz - 0.0005:
            table_viol = (tz - 0.0005) - min_z

    n_pos = sum(1 for p in body.nuxels if p.sign > 0)
    score = (
        0.52 * mean_s2m
        + 0.48 * mean_m2s
        + 0.08 * p95_s2m
        + 0.14 * p98_s2m
        + mp_cfg.free_space_weight * free_viol
        + 2.0 * table_viol
        + mp_cfg.mdl_part_penalty_m * max(n_pos - 1, 0)
    )
    return float(score), {
        "mean_s2m": mean_s2m,
        "mean_m2s": mean_m2s,
        "p95_s2m": p95_s2m,
        "p98_s2m": p98_s2m,
        "free_viol": free_viol,
        "table_viol": table_viol,
        "n_pos": float(n_pos),
    }


def _refine_em_lm_parts(
    lib,
    init_parts: list[Nuxel],
    pts_sor: np.ndarray,
    cfg: RealFitConfig,
    mp_cfg: MultiPartFitConfig,
    *,
    table_z: float | None,
    seed: int,
) -> list[Nuxel]:
    """Run fast C99 EM-LM alternating hard SDF point assignment + per-part C99 LM refitting."""
    parts = [p.clone() for p in init_parts[: mp_cfg.max_positive_parts]]
    for it in range(mp_cfg.em_iters):
        if len(parts) < 2:
            break
        dists = np.stack([np.abs(p.sdf(pts_sor)) for p in parts], axis=0)
        assign = np.argmin(dists, axis=0)
        new_parts: list[Nuxel] = []
        for j, p_old in enumerate(parts):
            idx_j = np.flatnonzero(assign == j)
            if len(idx_j) < mp_cfg.min_part_points:
                continue
            sub_pts = pts_sor[idx_j]
            p_fit = _fit_part_sq_c99_fast(
                lib,
                sub_pts,
                cfg,
                table_z=table_z,
                upright_bias=False,
                seed=seed + 31 * it + j,
                pid=f"p{len(new_parts)}",
                level=0,
            )
            if p_fit is not None:
                new_parts.append(p_fit)
            else:
                p_keep = p_old.clone()
                p_keep.pid = f"p{len(new_parts)}"
                new_parts.append(p_keep)
        if len(new_parts) < 2:
            break
        parts = new_parts[: mp_cfg.max_positive_parts]

    parts.sort(key=lambda p: float(p.volume_estimate()), reverse=True)
    for idx_p, p in enumerate(parts):
        p.pid = f"p{idx_p}"
        p.level = 0 if idx_p == 0 else 1
        p.parent_pid = None if idx_p == 0 else "p0"
    return parts


def _try_upgrade_primary_with_cavity(
    lib,
    parts: list[Nuxel],
    pts_sor: np.ndarray,
    free_np: np.ndarray | None,
    table_z: float | None,
    cfg: RealFitConfig,
) -> tuple[list[Nuxel], bool]:
    """After isolating handle/attachments, check if the clean primary body `p0` has an open hollow cavity!"""
    if not parts or not cfg.detect_cavity:
        return parts, False
    p0 = parts[0]
    R0 = quat_to_rotmat(p0.quat)
    if abs(float(R0[2, 2])) < 0.82:
        return parts, False
    dists = np.stack([np.abs(p.sdf(pts_sor)) for p in parts], axis=0)
    assign = np.argmin(dists, axis=0)
    pts_p0 = pts_sor[assign == 0]
    if len(pts_p0) < 64:
        return parts, False
    p0_clean = _fit_single_sq_c99(lib, pts_p0, table_z, cfg, upright_bias=True)
    cav_pair = _discover_and_fit_open_cavity_c99(lib, p0_clean, pts_p0, free_np, table_z, cfg)
    if cav_pair is None:
        return parts, False
    n_out, n_cav = cav_pair
    if table_z is not None:
        z_before = _primitive_min_z_world(n_out)
        if z_before < float(table_z):
            dz = (float(table_z) - z_before) + 1e-6
            n_out.pos[2] += dz
            n_cav.pos[2] += dz
    n_out.pid = "p0"
    n_out.level = 0
    n_out.parent_pid = None
    n_cav.pid = "p0_cav"
    n_cav.level = 1
    n_cav.parent_pid = "p0"
    out_list = [n_out, n_cav]
    for k, p_extra in enumerate(parts[1:], start=1):
        pe = p_extra.clone()
        pe.pid = f"p{k}"
        pe.level = 1
        pe.parent_pid = "p0"
        out_list.append(pe)
    return out_list, True


def _fit_residual_attachments(
    lib,
    base_body: NuxelBody,
    pts_sor: np.ndarray,
    d_ext: np.ndarray,
    d_thr: float,
    diag: float,
    cfg: RealFitConfig,
    mp_cfg: MultiPartFitConfig,
    *,
    table_z: float | None,
    seed: int,
) -> NuxelBody | None:
    """Keep primary body (+ any existing cavity) intact and attach C99-fitted handle/protrusion child primitives.

    Strictly enforces `n_positive_parts <= mp_cfg.max_positive_parts` on every attachment & 2-segment split!
    """
    link_r = min(0.022, max(0.014, 0.060 * diag))
    clusters = _extract_residual_clusters(
        pts_sor, d_ext, d_thr, link_radius=link_r,
        min_pts=mp_cfg.protrusion_min_pts, min_span_m=mp_cfg.protrusion_min_span_m,
    )
    if not clusters:
        return None
    nuxels = [p.clone() for p in base_body.nuxels]
    next_id = sum(1 for p in nuxels if p.sign > 0)
    if next_id >= mp_cfg.max_positive_parts:
        return None
    added = 0
    tree_all = cKDTree(pts_sor)
    for c_idx in clusters:
        remaining = mp_cfg.max_positive_parts - next_id
        if remaining <= 0:
            break
        c_pts = pts_sor[c_idx]
        nbr_lists = tree_all.query_ball_point(c_pts, r=0.012)
        nbr_set = np.unique(np.concatenate([np.asarray(nl, dtype=np.int64) for nl in nbr_lists]))
        att_idx = nbr_set[d_ext[nbr_set] > 0.0015]
        fit_pts = pts_sor[att_idx] if len(att_idx) >= len(c_pts) else c_pts
        p_att = _fit_part_sq_c99_fast(
            lib,
            fit_pts,
            cfg,
            table_z=table_z,
            upright_bias=False,
            seed=seed + 97 + added,
            pid=f"p{next_id}",
            level=1,
            parent_pid="p0",
        )
        if p_att is None:
            continue
        # Only try a 2-segment split when remaining positive budget >= 2!
        d_att = np.abs(p_att.sdf(fit_pts))
        if (
            remaining >= 2
            and float(np.percentile(d_att, 90)) > 0.0085
            and len(fit_pts) >= 2 * mp_cfg.min_part_points
        ):
            lbl2 = _farthest_point_kmeans(fit_pts, 2, n_iters=10)
            seg_parts: list[Nuxel] = []
            for sj in range(2):
                s_pts = fit_pts[lbl2 == sj]
                if len(s_pts) >= 8:
                    ps = _fit_part_sq_c99_fast(
                        lib, s_pts, cfg, table_z=table_z, upright_bias=False,
                        seed=seed + 131 + sj, pid=f"p{next_id + len(seg_parts)}", level=1, parent_pid="p0",
                    )
                    if ps is not None:
                        seg_parts.append(ps)
            if len(seg_parts) == 2:
                d_seg = np.minimum(np.abs(seg_parts[0].sdf(fit_pts)), np.abs(seg_parts[1].sdf(fit_pts)))
                if float(np.mean(d_seg)) < 0.72 * float(np.mean(d_att)) - 0.0012:
                    nuxels.extend(seg_parts)
                    next_id += 2
                    added += 2
                    continue
        nuxels.append(p_att)
        next_id += 1
        added += 1

    if added == 0:
        return None
    return NuxelBody(base_body.id, base_body.regime, nuxels, smooth_min_k=mp_cfg.multipart_smooth_min_k)


def _greedy_peel_candidates(
    lib,
    base_parts: list[Nuxel],
    pts_sor: np.ndarray,
    d_thr: float,
    diag: float,
    cfg: RealFitConfig,
    mp_cfg: MultiPartFitConfig,
    *,
    table_z: float | None,
    seed: int,
) -> list[list[Nuxel]]:
    """Iteratively peel worst remaining residual cluster from K=1 -> 2 -> 3 -> max_positive_parts + EM-LM!"""
    results: list[list[Nuxel]] = []
    curr = [p.clone() for p in base_parts]
    link_r = min(0.022, max(0.014, 0.060 * diag))
    while len(curr) < mp_cfg.max_positive_parts:
        d_union = np.min(np.stack([p.sdf(pts_sor) for p in curr], axis=0), axis=0)
        cls = _extract_residual_clusters(
            pts_sor, d_union, d_thr, link_radius=link_r,
            min_pts=mp_cfg.protrusion_min_pts, min_span_m=mp_cfg.protrusion_min_span_m,
        )
        if not cls:
            break
        c_new = cls[0]
        if float(np.max(d_union[c_new])) < max(0.011, 0.050 * diag):
            break
        p_new = _fit_part_sq_c99_fast(
            lib,
            pts_sor[c_new],
            cfg,
            table_z=table_z,
            upright_bias=False,
            seed=seed + 41 * len(curr),
            pid=f"p{len(curr)}",
            level=1,
            parent_pid="p0",
        )
        if p_new is None:
            break
        if len(curr) == 1:
            mask_c = np.zeros(len(pts_sor), dtype=bool)
            mask_c[c_new] = True
            pts_main = pts_sor[~mask_c]
            if len(pts_main) >= mp_cfg.min_part_points:
                p_main = _fit_part_sq_c99_fast(
                    lib, pts_main, cfg, table_z=table_z, upright_bias=False, seed=seed + 17, pid="p0",
                )
                if p_main is not None:
                    curr = [p_main]
        ref = _refine_em_lm_parts(
            lib, curr + [p_new], pts_sor, cfg, mp_cfg, table_z=table_z, seed=seed + 79 * len(curr),
        )
        if len(ref) <= len(curr):
            break
        curr = ref
        results.append(curr)
    return results


def _wrap_base_with_wall_time(base_res: RealFitResult, t0: float) -> RealFitResult:
    """Return `base_res` geometry untouched while reporting true end-to-end wall-clock `fit_time_s`."""
    return RealFitResult(
        body=base_res.body,
        fit_time_s=time.perf_counter() - t0,
        n_input_points=base_res.n_input_points,
        n_inlier_points=base_res.n_inlier_points,
        has_cavity=base_res.has_cavity,
        n_primitives=base_res.n_primitives,
        inlier_rmse_m=base_res.inlier_rmse_m,
        inlier_median_m=base_res.inlier_median_m,
        free_space_violation_rate=base_res.free_space_violation_rate,
        backend=base_res.backend,
    )


def fit_real_pointcloud_to_nuxel_multipart(
    points_world: np.ndarray,
    *,
    camera_origins: np.ndarray | None = None,
    table_z: float | None = None,
    body_id: str = "real_obj",
    initial_belief: MaterialBelief | None = None,
    config: RealFitConfig | None = None,
    mp_config: MultiPartFitConfig | None = None,
) -> RealFitResult:
    """Residual-gated adaptive multi-part C99 Real2Nuxel reconstruction.

    Preserves bit-identical primitives (0 extra primitives, 0 extra bytes, ~2 ms gate check) on
    simple single-body objects and handleless hollow vessels, while automatically decomposing
    handle-bearing vessels and L/T/cross-shaped multi-part objects into 2..max_positive_parts
    clean parametric primitives (+ optional parent-scoped subtractive cavity).
    """
    t0 = time.perf_counter()
    cfg = config or RealFitConfig()
    mp_cfg = mp_config or MultiPartFitConfig(seed=cfg.seed)
    if int(mp_cfg.max_positive_parts) < 1:
        raise ValueError(f"MultiPartFitConfig.max_positive_parts must be >= 1, got {mp_cfg.max_positive_parts}")

    # Stage 0: Fast single-body / hollow CSG baseline (~50-140 ms; raises RuntimeError if C99 lib missing)
    base_res = fit_real_pointcloud_to_nuxel_fast(
        points_world,
        camera_origins=camera_origins,
        table_z=table_z,
        body_id=body_id,
        initial_belief=initial_belief,
        config=cfg,
    )
    if mp_cfg.max_positive_parts == 1 or cfg.mode == "raw_l2":
        return _wrap_base_with_wall_time(base_res, t0)

    pts_np = np.asarray(points_world, dtype=np.float64)
    cams_np = None if camera_origins is None else np.asarray(camera_origins, dtype=np.float64)
    pts_sor, cams_sor, _ = sor_and_island_filter(
        pts_np,
        cams_np,
        table_z=table_z,
        denoise_sor=cfg.denoise_sor,
        sor_k=cfg.sor_k,
        sor_sigma=cfg.sor_sigma,
        remove_islands=cfg.remove_islands,
    )
    if len(pts_sor) < 2 * mp_cfg.min_part_points:
        return _wrap_base_with_wall_time(base_res, t0)

    d0 = base_res.body.sdf(pts_sor)
    diag = max(float(np.linalg.norm(pts_sor.max(axis=0) - pts_sor.min(axis=0))), 0.04)
    d_thr = max(0.006, 0.042 * diag)
    p95_0 = float(np.percentile(np.abs(d0), 95))
    ext_frac = float(np.mean(d0 > d_thr))

    # Gate 1: Scale-normalized residual gate with millimeter noise floor
    branch_trigger = (p95_0 > max(0.011, 0.055 * diag)) and (ext_frac >= 0.070)
    protrusion_clusters = _extract_residual_clusters(
        pts_sor, d0, d_thr, link_radius=min(0.022, max(0.014, 0.060 * diag)),
        min_pts=mp_cfg.protrusion_min_pts, min_span_m=mp_cfg.protrusion_min_span_m,
    )
    protrusion_trigger = any(
        float(np.max(d0[c_idx])) >= max(0.015, 0.068 * diag) for c_idx in protrusion_clusters
    )
    if not (branch_trigger or protrusion_trigger):
        return _wrap_base_with_wall_time(base_res, t0)

    lib = get_fit_native_lib()
    if lib is None:
        raise RuntimeError("Native C99 library libnuxel_fit_fast unavailable during multi-part fit")

    tree_sor = cKDTree(pts_sor)
    free_np = None
    if cams_sor is not None and len(cams_sor) == len(pts_sor):
        free_np = sample_camera_free_space(pts_sor, cams_sor, n_samples=256, seed=cfg.seed + 19)

    base_score, _ = _causal_mdl_score(base_res.body, pts_sor, tree_sor, free_np, table_z, mp_cfg, seed=cfg.seed)
    candidates: list[tuple[float, NuxelBody, bool]] = [(base_score, base_res.body, base_res.has_cavity)]

    def _eval_and_register(parts_list: list[Nuxel], has_cav_already: bool, tag_seed: int) -> None:
        if sum(1 for p in parts_list if p.sign > 0) > mp_cfg.max_positive_parts:
            return
        k_mp = mp_cfg.multipart_smooth_min_k
        if has_cav_already:
            cand = NuxelBody(body_id, "rigid", parts_list, smooth_min_k=k_mp)
            sc, _ = _causal_mdl_score(cand, pts_sor, tree_sor, free_np, table_z, mp_cfg, seed=tag_seed)
            candidates.append((sc, cand, True))
        else:
            cand_solid = NuxelBody(body_id, "rigid", parts_list, smooth_min_k=k_mp)
            sc_s, _ = _causal_mdl_score(cand_solid, pts_sor, tree_sor, free_np, table_z, mp_cfg, seed=tag_seed)
            candidates.append((sc_s, cand_solid, False))
            upg_nuxels, has_c = _try_upgrade_primary_with_cavity(lib, parts_list, pts_sor, free_np, table_z, cfg)
            if has_c:
                cand_cav = NuxelBody(body_id, "rigid", upg_nuxels, smooth_min_k=k_mp)
                sc_c, _ = _causal_mdl_score(cand_cav, pts_sor, tree_sor, free_np, table_z, mp_cfg, seed=tag_seed + 1000)
                candidates.append((sc_c, cand_cav, True))
                if sum(1 for p in upg_nuxels if p.sign > 0) < mp_cfg.max_positive_parts:
                    d_upg = eval_body_sdf_v25(cand_cav, pts_sor)
                    att2 = _fit_residual_attachments(
                        lib, cand_cav, pts_sor, d_upg, d_thr, diag, cfg, mp_cfg,
                        table_z=table_z, seed=tag_seed + 1500,
                    )
                    if att2 is not None:
                        sc_c2, _ = _causal_mdl_score(att2, pts_sor, tree_sor, free_np, table_z, mp_cfg, seed=tag_seed + 1600)
                        candidates.append((sc_c2, att2, True))

    # Candidate Family A: Residual Attachment (preserves existing hollow vessel + cavity and attaches protrusions)
    if protrusion_trigger:
        att_body = _fit_residual_attachments(
            lib, base_res.body, pts_sor, d0, d_thr, diag, cfg, mp_cfg,
            table_z=table_z, seed=mp_cfg.seed + 10,
        )
        if att_body is not None:
            _eval_and_register(list(att_body.nuxels), base_res.has_cavity, cfg.seed + 1)

    # Candidate Family B: Iterative Residual Peeling + Deterministic K-Means + Free-Space Vertical Split
    if (branch_trigger or protrusion_trigger) and (not base_res.has_cavity):
        p0_solids = [p for p in base_res.body.nuxels if p.sign > 0]
        for idx_g, peel_parts in enumerate(
            _greedy_peel_candidates(lib, p0_solids, pts_sor, d_thr, diag, cfg, mp_cfg, table_z=table_z, seed=mp_cfg.seed + 20)
        ):
            _eval_and_register(peel_parts, False, cfg.seed + 20 + idx_g)

        if branch_trigger:
            max_k = min(mp_cfg.max_positive_parts, max(2, len(pts_sor) // (mp_cfg.min_part_points * 2)))
            for k_parts in range(2, max_k + 1):
                labels = _farthest_point_kmeans(pts_sor, k_parts, n_iters=12)
                init_parts: list[Nuxel] = []
                for j in range(k_parts):
                    sub_j = pts_sor[labels == j]
                    if len(sub_j) < mp_cfg.min_part_points:
                        continue
                    pj = _fit_part_sq_c99_fast(
                        lib, sub_j, cfg, table_z=table_z, upright_bias=False,
                        seed=mp_cfg.seed + 50 * k_parts + j, pid=f"p{len(init_parts)}",
                    )
                    if pj is not None:
                        init_parts.append(pj)
                if len(init_parts) < 2:
                    continue
                ref_parts = _refine_em_lm_parts(
                    lib, init_parts, pts_sor, cfg, mp_cfg, table_z=table_z, seed=mp_cfg.seed + 300 * k_parts,
                )
                if len(ref_parts) >= 2:
                    _eval_and_register(ref_parts, False, cfg.seed + 50 + k_parts)

        # B3: Free-space-guided vertical-feature split when base primitive intrudes into upper camera sightlines
        if free_np is not None and len(free_np) > 0 and mp_cfg.max_positive_parts >= 3:
            d_free_base = base_res.body.sdf(free_np)
            z_med = float(np.median(pts_sor[:, 2]))
            free_hit = free_np[(d_free_base < -0.005) & (free_np[:, 2] >= z_med)]
            if len(free_hit) >= 5:
                z_cut = float(np.percentile(free_hit[:, 2], 55))
                top_idx = np.flatnonzero(pts_sor[:, 2] >= z_cut)
                if len(top_idx) >= mp_cfg.protrusion_min_pts and (len(pts_sor) - len(top_idx)) >= 2 * mp_cfg.min_part_points:
                    top_tree = cKDTree(pts_sor[top_idx])
                    t_adj = top_tree.sparse_distance_matrix(top_tree, max_distance=0.025, output_type="coo_matrix")
                    n_tc, t_lbl = connected_components(t_adj, directed=False)
                    top_comps = [top_idx[t_lbl == ci] for ci in range(n_tc) if int(np.sum(t_lbl == ci)) >= mp_cfg.protrusion_min_pts]
                    top_comps.sort(key=len, reverse=True)
                    top_parts: list[Nuxel] = []
                    used_top = np.zeros(len(pts_sor), dtype=bool)
                    for tc_i, tc_idx in enumerate(top_comps[:2]):
                        pt_f = _fit_part_sq_c99_fast(
                            lib, pts_sor[tc_idx], cfg, table_z=table_z, upright_bias=False,
                            seed=mp_cfg.seed + 701 + tc_i, pid=f"pt{tc_i}",
                        )
                        if pt_f is not None:
                            top_parts.append(pt_f)
                            used_top[tc_idx] = True
                    low_pts = pts_sor[~used_top]
                    if top_parts and len(low_pts) >= 2 * mp_cfg.min_part_points:
                        max_low = min(2, mp_cfg.max_positive_parts - len(top_parts))
                        for k_low in range(1, max_low + 1):
                            lbl_l = _farthest_point_kmeans(low_pts, k_low, n_iters=10) if k_low > 1 else np.zeros(len(low_pts), dtype=np.int32)
                            low_parts: list[Nuxel] = []
                            for jl in range(k_low):
                                sl = low_pts[lbl_l == jl]
                                if len(sl) >= mp_cfg.min_part_points:
                                    pl = _fit_part_sq_c99_fast(
                                        lib, sl, cfg, table_z=table_z, upright_bias=False,
                                        seed=mp_cfg.seed + 710 + 10 * k_low + jl, pid=f"p{len(low_parts)}",
                                    )
                                    if pl is not None:
                                        low_parts.append(pl)
                            if low_parts:
                                cand_raw = low_parts + [tp.clone() for tp in top_parts]
                                cand_raw.sort(key=lambda p: float(p.volume_estimate()), reverse=True)
                                for idx_r, pr in enumerate(cand_raw):
                                    pr.pid = f"p{idx_r}"
                                    pr.level = 0 if idx_r == 0 else 1
                                    pr.parent_pid = None if idx_r == 0 else "p0"
                                _eval_and_register(cand_raw, False, cfg.seed + 770 + k_low)
                                ref_fs = _refine_em_lm_parts(
                                    lib, cand_raw, pts_sor, cfg, mp_cfg,
                                    table_z=table_z, seed=mp_cfg.seed + 750 + k_low,
                                )
                                if len(ref_fs) >= 2:
                                    _eval_and_register(ref_fs, False, cfg.seed + 780 + k_low)

    # Gate 2: Strict causal MDL selection — keep baseline unless multi-part beats baseline by >= min_score_gain_m!
    best_sc, best_body, best_has_cav = min(candidates, key=lambda item: item[0])
    if best_body is base_res.body or (base_score - best_sc) < mp_cfg.min_score_gain_m:
        return _wrap_base_with_wall_time(base_res, t0)

    assigned_nuxels = _assign_body_belief(list(best_body.nuxels), initial_belief)
    best_body = NuxelBody(best_body.id, best_body.regime, assigned_nuxels, smooth_min_k=best_body.smooth_min_k)
    if not best_has_cav:
        best_body, _ = canonicalize_body(best_body)
    # Final post-canonicalization strict individual + combined-SDF tabletop non-penetration guarantee
    if table_z is not None:
        _enforce_combined_body_table_non_penetration(best_body, table_z)

    n_pos_final = sum(1 for p in best_body.nuxels if p.sign > 0)
    if n_pos_final > mp_cfg.max_positive_parts:
        raise RuntimeError(f"Positive primitive budget exceeded: {n_pos_final} > {mp_cfg.max_positive_parts}")

    d_final = np.abs(eval_body_sdf_v25(best_body, pts_sor))
    inlier_rmse = float(math.sqrt(float(np.mean(d_final ** 2))))
    inlier_med = float(np.median(d_final))
    free_viol_rate = 0.0
    if free_np is not None and len(free_np) > 0:
        free_viol_rate = float(np.mean(eval_body_sdf_v25(best_body, free_np) < -0.002))
    dt_total = time.perf_counter() - t0
    return RealFitResult(
        body=best_body,
        fit_time_s=dt_total,
        n_input_points=int(len(pts_np)),
        n_inlier_points=int(len(pts_sor)),
        has_cavity=bool(best_has_cav),
        n_primitives=int(len(best_body.nuxels)),
        inlier_rmse_m=inlier_rmse,
        inlier_median_m=inlier_med,
        free_space_violation_rate=free_viol_rate,
        backend="c99-lm-multipart",
    )


def extract_graspable_subparts(
    body: NuxelBody,
    *,
    max_grip_width_m: float = 0.070,
    min_grip_width_m: float = 0.006,
    table_z: float = 0.0,
) -> list[dict[str, Any]]:
    """Analytically rank narrow graspable sub-primitives directly from Nuxel parameters.

    For each positive primitive `p` in `body`, computes its exact 3 principal axes in world frame,
    identifies which axis has grasp width `2 * size[axis]` within `[min_grip_width_m, max_grip_width_m]`,
    checks pre-grasp open-jaw & palm clearance against other positive primitives, and returns ranked
    grasp candidates `(grasp_pos, close_dir_xy, grip_width_m, pregrasp_width_m, min_body_clearance_m, pid)`.
    """
    solids_all = [p for p in body.nuxels if p.sign > 0]
    cavs = [p for p in body.nuxels if p.sign < 0]
    k_eff = max(float(body.smooth_min_k), 1.0)
    solids = [p for p in solids_all if _primitive_has_live_material(p, cavs, k_eff)]
    if not solids:
        return []
    p_main = max(solids, key=lambda p: float(p.volume_estimate()))
    others_all = solids

    cands: list[dict[str, Any]] = []
    for p in solids:
        R = quat_to_rotmat(p.quat)
        sz = np.asarray(p.size, dtype=np.float64)
        order = np.argsort(sz)
        long_ax = int(order[2])
        long_dir = R[:, long_ax]
        for close_ax in (int(order[0]), int(order[1])):
            width = float(2.0 * sz[close_ax])
            if not (min_grip_width_m <= width <= max_grip_width_m):
                continue
            close_dir = R[:, close_ax].copy()
            horiz_norm = float(math.hypot(close_dir[0], close_dir[1]))
            if horiz_norm < 0.35:
                continue
            close_xy = np.array([close_dir[0], close_dir[1], 0.0], dtype=np.float64) / horiz_norm
            half_open = min(0.039, 0.5 * width + 0.014)
            for frac in (0.0, 0.35, -0.35):
                g_pos = p.pos + frac * float(sz[long_ax]) * long_dir
                if float(g_pos[2]) < table_z + 0.005:
                    continue
                # Verify live solid material actually exists inside the grasped cross-section (rejects carved-out parts!)
                probe = np.vstack([
                    g_pos + off * width * close_xy
                    for off in (-0.35, -0.15, 0.0, 0.15, 0.35)
                ])
                if float(np.min(eval_body_sdf_v25(body, probe))) >= -1e-4:
                    continue
                other_prims = [q for q in others_all if q.pid != p.pid]
                if other_prims:
                    pad_pts = np.vstack([
                        g_pos + half_open * close_xy,
                        g_pos - half_open * close_xy,
                        g_pos + half_open * close_xy + np.array([0.0, 0.0, 0.028]),
                        g_pos - half_open * close_xy + np.array([0.0, 0.0, 0.028]),
                        g_pos + np.array([0.0, 0.0, 0.042]),
                    ])
                    min_clr = min(float(np.min(q.sdf(pad_pts))) for q in other_prims)
                else:
                    min_clr = 0.05
                is_secondary = 1.0 if (len(solids) > 1 and p.pid != p_main.pid) else 0.0
                width_pref = -abs(width - 0.026) * 8.0
                clr_score = min(min_clr, 0.028) * 75.0 - (6.0 if min_clr < 0.002 else 0.0)
                z_score = min(max(float(g_pos[2]) - table_z, 0.0), 0.12) * 3.0
                com_xy = np.mean([q.pos[:2] for q in solids], axis=0)
                torque_pen = float(np.linalg.norm(g_pos[:2] - com_xy)) * 4.5
                score = 2.4 * is_secondary + clr_score + width_pref + z_score - torque_pen
                cands.append({
                    "pid": p.pid,
                    "grasp_pos": g_pos.copy(),
                    "close_dir_xy": close_xy[:2].copy(),
                    "grip_width_m": width,
                    "pregrasp_width_m": float(2.0 * half_open),
                    "min_body_clearance_m": float(min_clr),
                    "is_secondary_part": bool(is_secondary > 0.5),
                    "score": float(score),
                })

    cands.sort(key=lambda item: item["score"], reverse=True)
    return cands
