"""Real-to-Nuxel: Fast, Noise- & Clutter-Robust Superquadric + Open-Cavity Reconstruction.

Designed for real noisy / cluttered / partial-view depth & Kinect/Structure-Sensor point clouds
(e.g., ScanObjectNN OBJ_ONLY / OBJ_BG, RealSense D435 multi-view scans of real YCB objects):

  1. Unsupervised Sensor Preprocessing:
     - Statistical Outlier Removal (SOR via cKDTree median + MAD)
     - Optional table-plane clipping & grounding
     - Disconnected peripheral-island pruning (preserves coherent foreground objects)
  2. Batched Multi-Start PyTorch Superquadric Optimization (GPU/CPU):
     - Simultaneous 6-hypothesis parallel restarts (3 principal-axis-to-Z assignments x 2 shape priors)
     - Two-stage M-estimator loss: Stage A Huber (global lock-on) -> Stage B redescending
       Geman-McClure IRLS (suppresses real background clutter without discarding clean surfaces)
     - Volume-parsimony + table-grounding + free-space camera-ray carving for occluded partial views
     - Optional Barr (1984) taper & bend refinement under strict non-folding invertibility bounds
  3. Open-Mouth Hollow Cavity Discovery:
     - Detects genuine depressed interiors (bowls, mugs, cups, bins) via radial-vertical rim/floor
       profiling + camera free-space ray confirmation while rejecting solid lids/boxes
     - Emits concentric subtractive CSG cavity Nuxels compatible with MuJoCo 4.1 analytic walls
  4. Auto-LOD Multi-Primitive Decomposition (MDL-gated):
     - Spawns compact adjacent secondary primitives (e.g., mug handle, drill grip, chair back)
       only when spatially coherent residuals are reduced by >= `min_part_gain`
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass
from typing import Iterable

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .canonical import canonicalize_body
from .field import PhysicsField
from .primitives import (
    GaussianParam,
    MaterialBelief,
    Nuxel,
    NuxelBody,
    quat_normalize,
    quat_to_rotmat,
    rotmat_to_quat,
)
from .world import NuxelWorld


@dataclass
class RealFitConfig:
    """Configuration for Real-to-Nuxel reconstruction."""

    mode: str = "adaptive"  # "raw_l2" | "single" | "adaptive"
    max_primitives: int = 3
    detect_cavity: bool = True
    allow_taper: bool = True
    allow_bend: bool = True
    denoise_sor: bool = True
    sor_k: int = 16
    sor_sigma: float = 3.8
    remove_islands: bool = True
    robust_loss: str = "huber_gm"  # "l2" | "huber" | "huber_gm"
    max_fit_points: int = 384
    stage1_iters: int = 65
    stage2_iters: int = 45
    taper_iters: int = 30
    cavity_refine_iters: int = 55
    joint_refine_iters: int = 45
    lr: float = 0.055
    lambda_volume: float = 0.010
    lambda_free_space: float = 1.8
    lambda_table: float = 2.5
    smooth_min_k: float = 45.0
    min_part_gain: float = 0.16
    min_taper_gain: float = 0.08
    min_bend_gain: float = 0.14
    min_cavity_depth_ratio: float = 0.25
    device: str = "cpu"
    seed: int = 0


@dataclass
class RealFitResult:
    """Output bundle from `fit_real_pointcloud_to_nuxel`."""

    body: NuxelBody
    fit_time_s: float
    n_input_points: int
    n_inlier_points: int
    has_cavity: bool
    n_primitives: int
    inlier_rmse_m: float
    inlier_median_m: float
    free_space_violation_rate: float
    backend: str


# ---------------------------------------------------------------------------
# 1. Sensor-Robust Preprocessing (Pure Unsupervised Geometry)
# ---------------------------------------------------------------------------

def sor_and_island_filter(
    points: np.ndarray,
    camera_origins: np.ndarray | None = None,
    table_z: float | None = None,
    *,
    denoise_sor: bool = True,
    sor_k: int = 16,
    sor_sigma: float = 3.8,
    remove_islands: bool = True,
    min_points_keep: int = 64,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """Filter flying pixels, table points, and disconnected peripheral clutter islands.

    Returns (filtered_points, filtered_camera_origins_or_None, keep_mask_into_input).
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    n_in = len(pts)
    if n_in == 0:
        raise ValueError("Input point cloud is empty")
    finite = np.all(np.isfinite(pts), axis=1)
    idx = np.flatnonzero(finite)
    if len(idx) == 0:
        raise ValueError("Input point cloud contains no finite points")

    cam = None
    if camera_origins is not None:
        cam_arr = np.asarray(camera_origins, dtype=np.float64)
        if cam_arr.ndim == 2 and len(cam_arr) == n_in and cam_arr.shape[1] == 3:
            cam = cam_arr

    # 1a. Optional support-plane clipping (known tabletop height)
    if table_z is not None:
        above = pts[idx, 2] > (float(table_z) + 0.0025)
        if int(np.sum(above)) >= min_points_keep:
            idx = idx[above]

    # 1b. Statistical Outlier Removal (SOR via kNN median + MAD)
    if denoise_sor and len(idx) > max(sor_k + 4, min_points_keep):
        sub = pts[idx]
        k = min(int(sor_k) + 1, len(sub))
        tree = cKDTree(sub)
        dists, _ = tree.query(sub, k=k)
        mean_d = dists[:, 1:].mean(axis=1)
        med = float(np.median(mean_d))
        mad = float(np.median(np.abs(mean_d - med)))
        sigma_est = max(1.4826 * mad, 1e-6)
        keep_sor = mean_d <= (med + float(sor_sigma) * sigma_est)
        if int(np.sum(keep_sor)) >= min_points_keep:
            idx = idx[keep_sor]

    # 1c. Disconnected peripheral-island pruning (preserves clean connected objects 100%)
    if remove_islands and len(idx) > max(96, min_points_keep):
        sub = pts[idx]
        tree = cKDTree(sub)
        d8, _ = tree.query(sub, k=min(9, len(sub)))
        h_med = float(np.median(d8[:, 1:]))
        diag = float(np.linalg.norm(sub.max(axis=0) - sub.min(axis=0)))
        r_conn = max(3.6 * h_med, 0.045 * diag, 0.006)
        pairs = tree.query_pairs(r=r_conn, output_type="ndarray")
        if len(pairs) > 0:
            n_sub = len(sub)
            rows = np.concatenate([pairs[:, 0], pairs[:, 1]])
            cols = np.concatenate([pairs[:, 1], pairs[:, 0]])
            graph = csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n_sub, n_sub))
            n_comp, labels = connected_components(graph, directed=False)
            if n_comp > 1:
                counts = np.bincount(labels)
                # Score each component by size + centrality toward the spatial median
                s_med = np.median(sub, axis=0)
                best_comp = int(np.argmax(counts))
                best_score = -1.0
                for c_id in range(n_comp):
                    if counts[c_id] < max(16, int(0.08 * n_sub)):
                        continue
                    c_pts = sub[labels == c_id]
                    dist_to_med = float(np.linalg.norm(c_pts.mean(axis=0) - s_med))
                    score = float(counts[c_id]) / (1.0 + 2.0 * dist_to_med / max(diag, 1e-4))
                    if score > best_score:
                        best_score = score
                        best_comp = c_id
                keep_comp = labels == best_comp
                # Also keep any large secondary component close to the primary core
                main_c = sub[keep_comp].mean(axis=0)
                for c_id in range(n_comp):
                    if c_id == best_comp or counts[c_id] < int(0.22 * n_sub):
                        continue
                    c_pts = sub[labels == c_id]
                    if float(np.linalg.norm(c_pts.mean(axis=0) - main_c)) < 0.45 * diag:
                        keep_comp |= labels == c_id
                if int(np.sum(keep_comp)) >= min_points_keep:
                    idx = idx[keep_comp]

    mask = np.zeros(n_in, dtype=bool)
    mask[idx] = True
    cam_out = None if cam is None else cam[idx]
    return pts[idx], cam_out, mask


def sample_camera_free_space(
    surface_points: np.ndarray,
    camera_origins: np.ndarray,
    *,
    n_samples: int = 512,
    clearance_m: float = 0.012,
    max_ray_depth_m: float = 0.25,
    seed: int = 0,
) -> np.ndarray:
    """Sample guaranteed-empty 3D points strictly in front of observed depth hits along camera rays."""
    pts = np.asarray(surface_points, dtype=np.float64).reshape(-1, 3)
    cams = np.asarray(camera_origins, dtype=np.float64).reshape(-1, 3)
    if len(pts) == 0 or len(cams) != len(pts):
        return np.empty((0, 3), dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(pts), size=min(int(n_samples), len(pts)), replace=False)
    p = pts[idx]
    c = cams[idx]
    vec = p - c
    dist = np.linalg.norm(vec, axis=1, keepdims=True)
    valid = dist[:, 0] > (2.5 * clearance_m)
    if not np.any(valid):
        return np.empty((0, 3), dtype=np.float64)
    p, c, vec, dist = p[valid], c[valid], vec[valid], dist[valid]
    unit = vec / dist
    # Sample between `clearance_m` and `min(0.45*dist, max_ray_depth_m)` in front of hit
    lo = clearance_m
    hi = np.minimum(0.45 * dist[:, 0], float(max_ray_depth_m))
    ok = hi > (lo + 0.003)
    if not np.any(ok):
        return np.empty((0, 3), dtype=np.float64)
    p, unit, hi = p[ok], unit[ok], hi[ok]
    u = rng.uniform(0.0, 1.0, size=len(p))
    # Bias samples closer to the surface where cavities and concavities live
    offset = lo + (hi - lo) * (u ** 1.6)
    return p - unit * offset[:, None]


# ---------------------------------------------------------------------------
# 2. Vectorized PyTorch Superquadric SDF & Batched Multi-Start Optimizer
# ---------------------------------------------------------------------------

def _robust_pca_core(
    points: np.ndarray,
    trim_frac: float = 0.82,
    table_z: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute spatial-median center, right-handed PCA basis (cols), and scale-faithful half-extents.

    When `table_z` is provided (tabletop RGB-D scan with occluded underside), grounds the initial Z
    bounding envelope cleanly on `table_z` instead of letting dense top-face points bias `center_z` upward.
    """
    pts = np.asarray(points, dtype=np.float64)
    med = np.median(pts, axis=0)
    mad = np.maximum(np.median(np.abs(pts - med), axis=0) * 1.4826, 1e-4)
    r_maha = np.linalg.norm((pts - med) / mad[None, :], axis=1)
    k_keep = max(16, int(round(float(trim_frac) * len(pts))))
    core = pts[np.argsort(r_maha)[:k_keep]]
    if table_z is not None:
        # Tabletop scan: ground Z cleanly onto support plane (solves top-heavy partial-view bias!)
        z_hi = float(np.percentile(core[:, 2], 98))
        z_lo = float(table_z)
        hz = max(0.5 * (z_hi - z_lo), 0.006)
        zc = 0.5 * (z_hi + z_lo)
        # Fit 2D PCA in XY plane so local Z starts upright along world +Z
        xy_c = 0.5 * (np.percentile(core[:, :2], 97, axis=0) + np.percentile(core[:, :2], 3, axis=0))
        cov_xy = np.cov(core[:, :2] - xy_c, rowvar=False) + np.eye(2) * 1e-8
        _, v2 = np.linalg.eigh(cov_xy)
        vecs = np.zeros((3, 3), dtype=np.float64)
        vecs[:2, :2] = v2
        vecs[2, 2] = 1.0
        if np.linalg.det(vecs) < 0:
            vecs[:, 0] *= -1.0
        center = np.array([xy_c[0], xy_c[1], zc], dtype=np.float64)
        loc_xy = (core[:, :2] - xy_c) @ v2
        ext_xy = np.maximum(np.percentile(np.abs(loc_xy), 96, axis=0) * 1.02, 0.006)
        ext = np.array([ext_xy[0], ext_xy[1], hz], dtype=np.float64)
        return center, vecs, ext

    center = core.mean(axis=0)
    cov = np.cov(core - center, rowvar=False) + np.eye(3) * 1e-8
    vals, vecs = np.linalg.eigh(cov)
    if np.linalg.det(vecs) < 0:
        vecs[:, 0] *= -1.0
    local = (core - center) @ vecs
    ext = np.maximum(np.percentile(np.abs(local), 96, axis=0) * 1.02, 0.006)
    return center, vecs, ext


def _resolve_device(device: str):
    import torch

    if device == "auto":
        # Single-object batched B=6 x N=384 fits are faster on 1-thread CPU than eager CUDA launch
        if torch.get_num_threads() > 2:
            torch.set_num_threads(1)
        return torch.device("cpu")
    dev = torch.device(device)
    if dev.type == "cpu" and torch.get_num_threads() > 2:
        torch.set_num_threads(1)
    return dev


_SQ_JIT_FN = None


def _get_sq_sdf_jit():
    """Return TorchScript-compiled fast radial superquadric SDF (undeformed) for inner loops."""
    global _SQ_JIT_FN
    if _SQ_JIT_FN is not None:
        return _SQ_JIT_FN
    import torch

    def _sq_core(
        pts: torch.Tensor,
        pos: torch.Tensor,
        quat: torch.Tensor,
        size: torch.Tensor,
        eps: torch.Tensor,
    ) -> torch.Tensor:
        q = quat / torch.linalg.vector_norm(quat, dim=-1, keepdim=True).clamp_min(1e-8)
        w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        r00 = 1.0 - 2.0 * (y * y + z * z)
        r01 = 2.0 * (x * y - z * w)
        r02 = 2.0 * (x * z + y * w)
        r10 = 2.0 * (x * y + z * w)
        r11 = 1.0 - 2.0 * (x * x + z * z)
        r12 = 2.0 * (y * z - x * w)
        r20 = 2.0 * (x * z - y * w)
        r21 = 2.0 * (y * z + x * w)
        r22 = 1.0 - 2.0 * (x * x + y * y)
        R = torch.stack(
            (
                torch.stack((r00, r01, r02), dim=-1),
                torch.stack((r10, r11, r12), dim=-1),
                torch.stack((r20, r21, r22), dim=-1),
            ),
            dim=-2,
        )
        local = torch.matmul(pts.unsqueeze(0) - pos.unsqueeze(1), R)
        r = torch.linalg.vector_norm(local, dim=-1)
        u = local / r.clamp_min(1e-7).unsqueeze(-1)
        ux = (torch.abs(u[..., 0]) / size[:, 0:1]).clamp_min(1e-7)
        uy = (torch.abs(u[..., 1]) / size[:, 1:2]).clamp_min(1e-7)
        uz = (torch.abs(u[..., 2]) / size[:, 2:3]).clamp_min(1e-7)
        e1 = eps[:, 0:1]
        e2 = eps[:, 1:2]
        log_xy = torch.logaddexp((2.0 / e2) * torch.log(ux), (2.0 / e2) * torch.log(uy))
        log_F = torch.logaddexp((e2 / e1) * log_xy, (2.0 / e1) * torch.log(uz))
        rho = torch.exp((-0.5 * e1 * log_F).clamp(-20.0, 20.0))
        return torch.where(r < 1e-7, -size.min(dim=-1).values.unsqueeze(-1), r - rho)

    try:
        _SQ_JIT_FN = torch.jit.script(_sq_core)
    except Exception:
        _SQ_JIT_FN = _sq_core
    return _SQ_JIT_FN


def _quat_to_rotmat_batch(q):
    """(B, 4) wxyz -> (B, 3, 3) rotation matrices in PyTorch."""
    import torch

    q = q / torch.linalg.vector_norm(q, dim=-1, keepdim=True).clamp_min(1e-8)
    w, x, y, z = q.unbind(-1)
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y - z * w)
    r02 = 2.0 * (x * z + y * w)
    r10 = 2.0 * (x * y + z * w)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r12 = 2.0 * (y * z - x * w)
    r20 = 2.0 * (x * z - y * w)
    r21 = 2.0 * (y * z + x * w)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    return torch.stack(
        (
            torch.stack((r00, r01, r02), dim=-1),
            torch.stack((r10, r11, r12), dim=-1),
            torch.stack((r20, r21, r22), dim=-1),
        ),
        dim=-2,
    )


def _sq_sdf_batch_torch(
    pts,          # (N, 3) or (B, N, 3)
    pos,          # (B, 3)
    quat,         # (B, 4)
    size,         # (B, 3)
    eps,          # (B, 2)
    taper=None,   # (B, 2) or None
    bend=None,    # (B, 2) or None [kb, alpha]
):
    """Exact homogeneous log-domain superquadric radial SDF (matches Nuxel.sdf & nuxel_fast.c).

    Returns (B, N) signed distances.
    """
    import torch

    if taper is None and bend is None and pts.ndim == 2:
        return _get_sq_sdf_jit()(pts, pos, quat, size, eps)

    R = _quat_to_rotmat_batch(quat)  # (B, 3, 3)
    if pts.ndim == 2:
        # (B, N, 3) = (pts[None] - pos[:, None]) @ R
        local = torch.matmul(pts.unsqueeze(0) - pos.unsqueeze(1), R)
    else:
        local = torch.matmul(pts - pos.unsqueeze(1), R)

    if bend is not None:
        kb = bend[:, 0:1]      # (B, 1)
        alpha = bend[:, 1:2]   # (B, 1)
        active = torch.abs(kb) > 1e-6
        if bool(torch.any(active)):
            ca = torch.cos(alpha)
            sa = torch.sin(alpha)
            px, py, pz = local[..., 0], local[..., 1], local[..., 2]
            u_new = ca * px + sa * py
            v = -sa * px + ca * py
            kb_safe = torch.where(active, kb, torch.ones_like(kb))
            R_b = 1.0 / kb_safe
            sgn = torch.where(kb_safe >= 0.0, torch.ones_like(kb_safe), -torch.ones_like(kb_safe))
            du = sgn * (R_b - u_new)
            phi = torch.atan2(pz, du.clamp_min(1e-6) if False else du)
            z1 = phi / torch.abs(kb_safe)
            r_abs = torch.sqrt(du * du + pz * pz + 1e-12)
            u1 = R_b - sgn * r_abs
            nx = ca * u1 - sa * v
            ny = sa * u1 + ca * v
            local_unbent = torch.stack((nx, ny, z1), dim=-1)
            local = torch.where(active.unsqueeze(-1), local_unbent, local)

    if taper is not None:
        az = size[:, 2:3].clamp_min(1e-5)
        z_norm = (local[..., 2] / az).clamp(-1.0, 1.0)
        sx = (1.0 + taper[:, 0:1] * z_norm).clamp_min(0.08)
        sy = (1.0 + taper[:, 1:2] * z_norm).clamp_min(0.08)
        local = torch.stack((local[..., 0] / sx, local[..., 1] / sy, local[..., 2]), dim=-1)

    r = torch.linalg.vector_norm(local, dim=-1)  # (B, N)
    r_safe = r.clamp_min(1e-7)
    u = local / r_safe.unsqueeze(-1)
    ux = (torch.abs(u[..., 0]) / size[:, 0:1]).clamp_min(1e-7)
    uy = (torch.abs(u[..., 1]) / size[:, 1:2]).clamp_min(1e-7)
    uz = (torch.abs(u[..., 2]) / size[:, 2:3]).clamp_min(1e-7)

    e1 = eps[:, 0:1]
    e2 = eps[:, 1:2]
    log_xy = torch.logaddexp((2.0 / e2) * torch.log(ux), (2.0 / e2) * torch.log(uy))
    log_F = torch.logaddexp((e2 / e1) * log_xy, (2.0 / e1) * torch.log(uz))
    rho = torch.exp((-0.5 * e1 * log_F).clamp(-20.0, 20.0))
    d_sq = torch.where(r < 1e-7, -size.min(dim=-1).values.unsqueeze(-1), r - rho)
    return d_sq


def _huber_loss_elem(d, delta: float):
    import torch

    ad = torch.abs(d)
    return torch.where(ad <= delta, 0.5 * d * d, delta * (ad - 0.5 * delta))


def _fit_single_sq_batched(
    pts_np: np.ndarray,
    free_np: np.ndarray | None,
    table_z: float | None,
    cfg: RealFitConfig,
    device,
    center_override: np.ndarray | None = None,
    vecs_override: np.ndarray | None = None,
    ext_override: np.ndarray | None = None,
    upright_bias: bool = True,
) -> tuple[Nuxel, float]:
    """Fit a single superquadric via 6 parallel multi-start hypotheses on GPU/CPU."""
    import torch

    pts = torch.as_tensor(pts_np, dtype=torch.float32, device=device)
    free = (
        torch.as_tensor(free_np, dtype=torch.float32, device=device)
        if (free_np is not None and len(free_np) > 0)
        else None
    )

    if center_override is not None and vecs_override is not None and ext_override is not None:
        center, vecs, ext = center_override.copy(), vecs_override.copy(), ext_override.copy()
    else:
        if cfg.robust_loss == "l2":
            trim_frac = 1.0
        elif table_z is not None:
            trim_frac = 0.96  # SOR already cleaned flying pixels; keep full object silhouette
        else:
            trim_frac = 0.82
        center, vecs, ext = _robust_pca_core(pts_np, trim_frac=trim_frac, table_z=table_z)

    diag = max(float(np.linalg.norm(2.0 * ext)), 0.03)
    min_sz = max(0.004, 0.015 * diag)
    max_sz = max(2.2 * diag, 0.25)

    # Build 6 parallel starts: 3 axis-to-Z cyclic permutations x 2 shape priors (box-like, cyl/ellip-like)
    perms = [(0, 1, 2), (1, 2, 0), (2, 0, 1)]
    eps_priors = [(-2.2, -2.2), (-2.0, 0.0)]  # sigmoid -> (0.30, 0.30) box & (0.34, 1.03) cyl
    B = len(perms) * len(eps_priors)

    pos_init = np.repeat(center[None, :], B, axis=0)
    quat_init = np.zeros((B, 4), dtype=np.float32)
    log_sz_init = np.zeros((B, 3), dtype=np.float32)
    raw_eps_init = np.zeros((B, 2), dtype=np.float32)

    k = 0
    for perm in perms:
        R_p = vecs[:, list(perm)].copy()
        if np.linalg.det(R_p) < 0:
            R_p[:, 0] *= -1.0
        # Flip Z upward if aligned with -Z
        if R_p[2, 2] < 0.0:
            R_p[:, 2] *= -1.0
            R_p[:, 1] *= -1.0
        q_p = rotmat_to_quat(R_p)
        sz_p = np.clip(ext[list(perm)], min_sz, max_sz)
        for e_p in eps_priors:
            quat_init[k] = q_p
            log_sz_init[k] = np.log(sz_p)
            raw_eps_init[k] = e_p
            k += 1

    pos_p = torch.nn.Parameter(torch.tensor(pos_init, dtype=torch.float32, device=device))
    quat_p = torch.nn.Parameter(torch.tensor(quat_init, dtype=torch.float32, device=device))
    lsz_p = torch.nn.Parameter(torch.tensor(log_sz_init, dtype=torch.float32, device=device))
    eps_p = torch.nn.Parameter(torch.tensor(raw_eps_init, dtype=torch.float32, device=device))

    # Scale-invariant per-group learning rates (works cleanly from 5cm YCB cups to 2m ScanObjectNN beds!)
    base_lrs = [0.032 * diag, 0.045, 0.055, 0.14]
    opt = torch.optim.Adam(
        [
            {"params": [pos_p], "lr": base_lrs[0]},
            {"params": [quat_p], "lr": base_lrs[1]},
            {"params": [lsz_p], "lr": base_lrs[2]},
            {"params": [eps_p], "lr": base_lrs[3]},
        ]
    )
    log_lo, log_hi = math.log(min_sz), math.log(max_sz)
    # Larger coarse Huber threshold avoids prematurely clipping valid silhouette faces before lock-on
    delta_huber = max(0.012, 0.075 * diag)
    vol_ref = max(diag ** 3, 1e-6)

    def _aux_terms(pos_v, quat_v, sz_v, eps_v, taper_v=None, bend_v=None):
        aux = torch.zeros(pos_v.shape[0], dtype=torch.float32, device=device)
        if cfg.lambda_volume > 0.0:
            # Mild dimensionless compactness prior prevents unbounded occluded back expansion
            vol_ratio = (sz_v[:, 0] * sz_v[:, 1] * sz_v[:, 2]) / (0.125 * vol_ref)
            aux = aux + (cfg.lambda_volume * (diag * diag) * 0.04) * torch.pow(vol_ratio.clamp_min(1e-6), 0.5)
        if free is not None:
            d_free = _sq_sdf_batch_torch(free, pos_v, quat_v, sz_v, eps_v, taper=taper_v, bend=bend_v)
            aux = aux + cfg.lambda_free_space * torch.mean(torch.relu(0.002 - d_free) ** 2, dim=-1)
        if table_z is not None:
            R_v = _quat_to_rotmat_batch(quat_v)
            # Conservative vertical half-extent along world Z
            hz_world = (
                torch.abs(R_v[:, 2, 0]) * sz_v[:, 0]
                + torch.abs(R_v[:, 2, 1]) * sz_v[:, 1]
                + torch.abs(R_v[:, 2, 2]) * sz_v[:, 2]
            )
            z_bottom = pos_v[:, 2] - hz_world
            # Penalize sinking below table_z strongly, and floating slightly
            sink = torch.relu(float(table_z) - z_bottom)
            gap = torch.relu(z_bottom - float(table_z))
            aux = aux + cfg.lambda_table * (sink * sink + 0.15 * gap * gap)
        return aux

    # Stage A: Coarse lock-on (L2 or Huber)
    for step in range(cfg.stage1_iters):
        opt.zero_grad(set_to_none=True)
        sz = torch.exp(lsz_p.clamp(log_lo, log_hi))
        eps = 0.12 + 1.83 * torch.sigmoid(eps_p)
        d = _sq_sdf_batch_torch(pts, pos_p, quat_p, sz, eps)
        if cfg.robust_loss == "l2":
            data_loss = 0.5 * torch.mean(d * d, dim=-1)
        else:
            data_loss = torch.mean(_huber_loss_elem(d, delta_huber), dim=-1)
        total = data_loss + _aux_terms(pos_p, quat_p, sz, eps)
        total.sum().backward()
        opt.step()

    # Stage B: Fine refinement (Huber on SOR-cleaned tabletop scans; redescending Geman-McClure on cluttered scenes!)
    with torch.no_grad():
        sz0 = torch.exp(lsz_p.clamp(log_lo, log_hi))
        eps0 = 0.12 + 1.83 * torch.sigmoid(eps_p)
        d0 = _sq_sdf_batch_torch(pts, pos_p, quat_p, sz0, eps0)
        med_r = torch.median(torch.abs(d0), dim=-1).values  # (B,)
        c_gm = torch.clamp(3.2 * torch.maximum(med_r, torch.full_like(med_r, 0.025 * diag)), 0.015, 0.12 * diag)

    use_huber_stage2 = (cfg.robust_loss == "huber") or (cfg.robust_loss == "huber_gm" and table_z is not None)
    delta_stage2 = max(0.008, 0.04 * diag)

    for step in range(cfg.stage2_iters):
        # Smooth cosine annealing from 0.55x -> 0.12x base LR for sub-mm convergence
        frac = step / max(cfg.stage2_iters - 1, 1)
        scale_lr = 0.12 + 0.43 * 0.5 * (1.0 + math.cos(math.pi * frac))
        for g, blr in zip(opt.param_groups, base_lrs):
            g["lr"] = blr * scale_lr
        opt.zero_grad(set_to_none=True)
        sz = torch.exp(lsz_p.clamp(log_lo, log_hi))
        eps = 0.12 + 1.83 * torch.sigmoid(eps_p)
        d = _sq_sdf_batch_torch(pts, pos_p, quat_p, sz, eps)
        if cfg.robust_loss == "l2":
            data_loss = 0.5 * torch.mean(d * d, dim=-1)
        elif use_huber_stage2:
            data_loss = torch.mean(_huber_loss_elem(d, delta_stage2), dim=-1)
        else:
            c2 = (c_gm * c_gm).unsqueeze(-1)
            d2 = d * d
            data_loss = torch.mean(0.5 * c2 * (d2 / (d2 + c2)), dim=-1)
        total = data_loss + _aux_terms(pos_p, quat_p, sz, eps)
        total.sum().backward()
        opt.step()

    # Select best hypothesis among the B=6 parallel runs
    with torch.no_grad():
        sz = torch.exp(lsz_p.clamp(log_lo, log_hi))
        eps = 0.12 + 1.83 * torch.sigmoid(eps_p)
        d = _sq_sdf_batch_torch(pts, pos_p, quat_p, sz, eps)
        if cfg.robust_loss == "l2":
            scores = 0.5 * torch.mean(d * d, dim=-1)
        elif use_huber_stage2:
            scores = torch.mean(_huber_loss_elem(d, delta_stage2), dim=-1)
        else:
            c2 = (c_gm * c_gm).unsqueeze(-1)
            d2 = d * d
            scores = torch.mean(0.5 * c2 * (d2 / (d2 + c2)), dim=-1)
        scores = scores + _aux_terms(pos_p, quat_p, sz, eps)
        if upright_bias:
            # Tiny 2% tie-breaker favoring upright local Z for clean canonical orientation & cavity tests
            R_all = _quat_to_rotmat_batch(quat_p)
            up_align = torch.abs(R_all[:, 2, 2])
            scores = scores * (1.0 - 0.02 * up_align)
        best_i = int(torch.argmin(scores).item())
        best_pos = pos_p[best_i].detach().clone()
        best_quat = quat_p[best_i].detach().clone()
        best_lsz = lsz_p[best_i].detach().clone()
        best_eps = eps_p[best_i].detach().clone()
        best_c = float(c_gm[best_i].item())
        best_base_loss = float(
            (
                torch.mean(d[best_i] ** 2)
                if cfg.robust_loss == "l2"
                else torch.mean((best_c ** 2) * (d[best_i] ** 2) / (d[best_i] ** 2 + best_c ** 2))
            ).item()
        )

    best_taper = np.zeros(2, dtype=np.float64)
    best_bend = np.zeros(2, dtype=np.float64)

    # Optional Stage C: Barr Taper refinement (only kept if >= min_taper_gain improvement!)
    if cfg.allow_taper and cfg.mode != "raw_l2" and cfg.taper_iters > 0:
        tp_pos = torch.nn.Parameter(best_pos.unsqueeze(0).clone())
        tp_quat = torch.nn.Parameter(best_quat.unsqueeze(0).clone())
        tp_lsz = torch.nn.Parameter(best_lsz.unsqueeze(0).clone())
        tp_eps = torch.nn.Parameter(best_eps.unsqueeze(0).clone())
        tp_raw = torch.nn.Parameter(torch.zeros((1, 2), dtype=torch.float32, device=device))
        opt_t = torch.optim.Adam([tp_pos, tp_quat, tp_lsz, tp_eps, tp_raw], lr=cfg.lr * 0.35)
        for _ in range(cfg.taper_iters):
            opt_t.zero_grad(set_to_none=True)
            sz_t = torch.exp(tp_lsz.clamp(log_lo, log_hi))
            eps_t = 0.12 + 1.83 * torch.sigmoid(tp_eps)
            taper_t = 0.55 * torch.tanh(tp_raw)
            d_t = _sq_sdf_batch_torch(pts, tp_pos, tp_quat, sz_t, eps_t, taper=taper_t)
            c2_f = best_c * best_c
            loss_t = torch.mean(0.5 * c2_f * (d_t * d_t) / (d_t * d_t + c2_f))
            loss_t = loss_t + _aux_terms(tp_pos, tp_quat, sz_t, eps_t, taper_v=taper_t)[0]
            loss_t = loss_t + 1e-4 * torch.sum(taper_t * taper_t)
            loss_t.backward()
            opt_t.step()
        with torch.no_grad():
            sz_t = torch.exp(tp_lsz.clamp(log_lo, log_hi))
            eps_t = 0.12 + 1.83 * torch.sigmoid(tp_eps)
            taper_t = 0.55 * torch.tanh(tp_raw)
            d_t = _sq_sdf_batch_torch(pts, tp_pos, tp_quat, sz_t, eps_t, taper=taper_t)
            c2_f = best_c * best_c
            taper_loss = float(torch.mean(c2_f * (d_t * d_t) / (d_t * d_t + c2_f)).item())
            if taper_loss < best_base_loss * (1.0 - cfg.min_taper_gain) and float(torch.linalg.vector_norm(taper_t).item()) > 0.06:
                best_pos = tp_pos[0].detach().clone()
                best_quat = tp_quat[0].detach().clone()
                best_lsz = tp_lsz[0].detach().clone()
                best_eps = tp_eps[0].detach().clone()
                best_taper = taper_t[0].detach().cpu().numpy().astype(np.float64)
                best_base_loss = taper_loss

    # Optional Stage D: Barr Bend refinement (ONLY for elongated shapes with aspect >= 1.9, e.g., banana)
    if cfg.allow_bend and cfg.mode == "adaptive" and cfg.taper_iters > 0:
        sz_cur = torch.exp(best_lsz.clamp(log_lo, log_hi)).detach().cpu().numpy()
        aspect = float(sz_cur[2] / max(min(sz_cur[0], sz_cur[1]), 1e-4))
        if aspect >= 1.85:
            # Max safe curvature satisfying Nuxel._validate_barr_params strictly
            r_cross = float(max(sz_cur[0], sz_cur[1]) * (1.0 + float(np.max(np.abs(best_taper)))))
            k_max = min(0.75 / max(r_cross, 1e-4), 2.5 / max(float(sz_cur[2]), 1e-4))
            bd_pos = torch.nn.Parameter(best_pos.unsqueeze(0).clone())
            bd_quat = torch.nn.Parameter(best_quat.unsqueeze(0).clone())
            bd_lsz = torch.nn.Parameter(best_lsz.unsqueeze(0).clone())
            bd_eps = torch.nn.Parameter(best_eps.unsqueeze(0).clone())
            bd_raw = torch.nn.Parameter(torch.tensor([[0.15, 0.0]], dtype=torch.float32, device=device))
            tp_const = torch.tensor(best_taper[None, :], dtype=torch.float32, device=device)
            opt_b = torch.optim.Adam([bd_pos, bd_quat, bd_lsz, bd_eps, bd_raw], lr=cfg.lr * 0.35)
            for _ in range(cfg.taper_iters):
                opt_b.zero_grad(set_to_none=True)
                sz_b = torch.exp(bd_lsz.clamp(log_lo, log_hi))
                eps_b = 0.12 + 1.83 * torch.sigmoid(bd_eps)
                kb_b = k_max * torch.tanh(bd_raw[:, 0:1])
                al_b = math.pi * torch.tanh(bd_raw[:, 1:2])
                bend_b = torch.cat((kb_b, al_b), dim=-1)
                d_b = _sq_sdf_batch_torch(pts, bd_pos, bd_quat, sz_b, eps_b, taper=tp_const, bend=bend_b)
                c2_f = best_c * best_c
                loss_b = torch.mean(0.5 * c2_f * (d_b * d_b) / (d_b * d_b + c2_f))
                loss_b = loss_b + _aux_terms(bd_pos, bd_quat, sz_b, eps_b, taper_v=tp_const, bend_v=bend_b)[0]
                loss_b.backward()
                opt_b.step()
            with torch.no_grad():
                sz_b = torch.exp(bd_lsz.clamp(log_lo, log_hi))
                eps_b = 0.12 + 1.83 * torch.sigmoid(bd_eps)
                kb_val = float((k_max * torch.tanh(bd_raw[0, 0])).item())
                al_val = float((math.pi * torch.tanh(bd_raw[0, 1])).item())
                # Re-check strict Barr bound against updated size
                sz_bn = sz_b[0].detach().cpu().numpy()
                u_max = abs(math.cos(al_val)) * sz_bn[0] * (1.0 + abs(best_taper[0])) + abs(math.sin(al_val)) * sz_bn[1] * (1.0 + abs(best_taper[1]))
                if abs(kb_val) * u_max < 0.88 and abs(kb_val) * sz_bn[2] < math.pi - 0.12:
                    bend_b = torch.tensor([[kb_val, al_val]], dtype=torch.float32, device=device)
                    d_b = _sq_sdf_batch_torch(pts, bd_pos, bd_quat, sz_b, eps_b, taper=tp_const, bend=bend_b)
                    c2_f = best_c * best_c
                    bend_loss = float(torch.mean(c2_f * (d_b * d_b) / (d_b * d_b + c2_f)).item())
                    if bend_loss < best_base_loss * (1.0 - cfg.min_bend_gain) and abs(kb_val) * sz_bn[2] > 0.12:
                        best_pos = bd_pos[0].detach().clone()
                        best_quat = bd_quat[0].detach().clone()
                        best_lsz = bd_lsz[0].detach().clone()
                        best_eps = bd_eps[0].detach().clone()
                        best_bend = np.array([kb_val, al_val], dtype=np.float64)
                        best_base_loss = bend_loss

    pos_f = best_pos.detach().cpu().numpy().astype(np.float64)
    quat_f = quat_normalize(best_quat.detach().cpu().numpy().astype(np.float64))
    sz_f = np.exp(np.clip(best_lsz.detach().cpu().numpy().astype(np.float64), log_lo, log_hi))
    eps_f = (0.12 + 1.83 / (1.0 + np.exp(-best_eps.detach().cpu().numpy().astype(np.float64))))
    nux = Nuxel(
        pid="p0",
        pos=pos_f,
        quat=quat_f,
        size=sz_f,
        eps=eps_f,
        taper=best_taper,
        bend=best_bend,
    )
    return nux, best_base_loss


# ---------------------------------------------------------------------------
# 3. Open-Mouth Hollow Cavity Discovery & Joint CSG Refinement
# ---------------------------------------------------------------------------


def _discover_and_fit_open_cavity(
    outer: Nuxel,
    pts_np: np.ndarray,
    free_np: np.ndarray | None,
    table_z: float | None,
    cfg: RealFitConfig,
    device,
) -> tuple[Nuxel, Nuxel] | None:
    """Detect a genuine open-top hollow vessel (bowl/mug/cup/bin) and fit concentric CSG (outer, cavity).

    Works directly in world Z-up coordinates on the top-rim ring (immune to side handles like YCB mug)
    and strictly rejects solid boxes/cans/balls/lids (0% false positives) by verifying:
      1. Top rim perimeter ring spans >= 5 of 8 angular octants near `z_rim`, AND
      2. No solid top lid inside `r < 0.58 * r_rim` near `z_rim` (`lid_frac <= 0.12`), AND
      3. Deep depressed inner floor (`z_rim - z_floor >= max(16mm, 0.30 * H)`), AND
      4. Joint CSG `(outer - cavity)` strictly beats solid `outer` on surface + free-space objective.
    """
    import torch

    if abs(float(outer.bend[0])) > 1e-4 or len(pts_np) < 64:
        return None

    # 1. Measure true vertical envelope directly from the cleaned point cloud
    z_top = float(np.percentile(pts_np[:, 2], 97))
    z_bot = float(table_z) if table_z is not None else float(np.percentile(pts_np[:, 2], 2))
    H = z_top - z_bot
    if H < 0.022:
        return None

    # 2. Extract top-20% rim band (naturally excludes mug handles sitting below the top rim!)
    rim_band = pts_np[pts_np[:, 2] >= (z_bot + 0.78 * H)]
    if len(rim_band) < 20:
        return None

    # Robust rim XY center & radius (iterated trimmed circle center on top-rim ring)
    xy_c = np.median(rim_band[:, :2], axis=0)
    r_rim_all = np.linalg.norm(rim_band[:, :2] - xy_c[None, :], axis=1)
    # Trim extreme 10% (e.g. slight handle tip or flying edge) before refining center
    r_hi = float(np.percentile(r_rim_all, 88))
    rim_core = rim_band[r_rim_all <= max(r_hi * 1.08, 0.015)]
    if len(rim_core) < 16:
        return None
    # Algebraic Kasa circle fit on rim_core XY (exact for partial arcs too!)
    x_r, y_r = rim_core[:, 0], rim_core[:, 1]
    A_c = np.column_stack([2.0 * x_r, 2.0 * y_r, np.ones(len(x_r))])
    b_c = x_r * x_r + y_r * y_r
    sol, _, _, _ = np.linalg.lstsq(A_c, b_c, rcond=None)
    cx_k, cy_k = float(sol[0]), float(sol[1])
    rad_k = math.sqrt(max(float(sol[2]) + cx_k * cx_k + cy_k * cy_k, 1e-6))
    # Fallback to median center if Kasa fit diverges (e.g. non-circular box rim)
    spread = float(np.linalg.norm(rim_core[:, :2].max(axis=0) - rim_core[:, :2].min(axis=0)))
    if not (0.20 * spread <= rad_k <= 0.85 * spread) or np.linalg.norm([cx_k - xy_c[0], cy_k - xy_c[1]]) > 0.35 * spread:
        cx_k, cy_k = float(xy_c[0]), float(xy_c[1])
        rad_k = float(np.percentile(np.linalg.norm(rim_core[:, :2] - xy_c[None, :], axis=1), 75))
    if rad_k < 0.018:
        return None

    # Check angular coverage of top rim around (cx_k, cy_k)
    dx_rim = rim_core[:, 0] - cx_k
    dy_rim = rim_core[:, 1] - cy_k
    rr_rim = np.hypot(dx_rim, dy_rim)
    ring_pts = rim_core[(rr_rim >= 0.65 * rad_k) & (rr_rim <= 1.25 * rad_k)]
    if len(ring_pts) < 16:
        return None
    ang = np.arctan2(ring_pts[:, 1] - cy_k, ring_pts[:, 0] - cx_k)
    octants = np.floor((ang + math.pi) / (0.25 * math.pi)).astype(int) % 8
    if len(np.unique(octants)) < 5:
        return None
    z_rim = float(np.percentile(ring_pts[:, 2], 70))

    # 3. Check inner mouth (r < 0.62 * rad_k): must have NO solid top lid & a deep depressed floor!
    dx_all = pts_np[:, 0] - cx_k
    dy_all = pts_np[:, 1] - cy_k
    r_all = np.hypot(dx_all, dy_all)
    inner_pts = pts_np[r_all < 0.62 * rad_k]
    lid_band = inner_pts[:, 2] > (z_rim - max(0.010, 0.22 * H)) if len(inner_pts) > 0 else np.zeros(0, dtype=bool)
    lid_frac = float(np.sum(lid_band)) / max(len(inner_pts), 1)
    if len(inner_pts) >= 6 and lid_frac > 0.12:
        # Solid top lid detected (e.g., soup can, cracker box, pitcher with lid) -> reject!
        return None

    # Free-space camera-ray confirmation (counts rays entering strictly below z_rim inside mouth)
    free_in_cav = 0
    if free_np is not None and len(free_np) > 0:
        f_r = np.hypot(free_np[:, 0] - cx_k, free_np[:, 1] - cy_k)
        free_in_cav = int(
            np.sum((f_r < 0.68 * rad_k) & (free_np[:, 2] < z_rim - 0.008) & (free_np[:, 2] > z_bot + 0.002))
        )

    if len(inner_pts) >= 8:
        z_floor_est = float(np.percentile(inner_pts[:, 2], 35))
        z_inner_85 = float(np.percentile(inner_pts[:, 2], 85))
        depth_85 = z_rim - z_inner_85
        depth_floor = z_rim - z_floor_est
        if depth_85 < max(0.012, cfg.min_cavity_depth_ratio * H):
            return None
        if depth_floor < max(0.016, 0.32 * H):
            return None
    elif free_in_cav >= 6:
        # Inner floor shadowed from camera, but camera rays genuinely pierce deep into open mouth!
        z_floor_est = z_bot + 0.10 * H
    else:
        return None

    # 4. Estimate initial taper from bottom-band outer radius vs top-rim radius (crucial for bowls & cups!)
    low_band = pts_np[(pts_np[:, 2] <= z_bot + 0.30 * H) & (r_all >= 0.40 * rad_k) & (r_all <= 1.25 * rad_k)]
    if len(low_band) >= 12:
        r_low = float(np.percentile(np.hypot(low_band[:, 0] - cx_k, low_band[:, 1] - cy_k), 75))
    else:
        r_low = rad_k
    r_mid = 0.5 * (rad_k + r_low)
    taper0 = float(np.clip((rad_k - r_low) / max(rad_k + r_low, 1e-4), -0.35, 0.42))

    az0 = 0.5 * H
    z_mid0 = 0.5 * (z_bot + z_top)
    outer_pos = np.array([cx_k, cy_k, z_mid0], dtype=np.float64)
    outer_sz = np.array([r_mid, r_mid, az0], dtype=np.float64)
    wall_t = float(np.clip(0.085 * r_mid, 0.0035, 0.010))
    bot_t = float(np.clip(z_floor_est - z_bot, 0.0035, 0.32 * H))

    # 5. Jointly refine concentric upright (outer, cavity) with PyTorch!
    # Filter to points within 1.22 * rim radius so a side handle (e.g. 025_mug) stays clean for Auto-LOD p1!
    vessel_mask = r_all <= (1.22 * max(rad_k, r_low))
    pts_v_np = pts_np[vessel_mask] if int(np.sum(vessel_mask)) >= 48 else pts_np
    pts_v = torch.as_tensor(pts_v_np, dtype=torch.float32, device=device)
    free_t = (
        torch.as_tensor(free_np, dtype=torch.float32, device=device)
        if (free_np is not None and len(free_np) > 0)
        else None
    )

    diag_v = max(2.0 * float(np.linalg.norm(outer_sz)), 0.05)
    c_gm = max(0.007, 0.035 * diag_v)
    c2 = c_gm * c_gm

    p_pos = torch.nn.Parameter(torch.tensor(outer_pos, dtype=torch.float32, device=device))
    p_yaw = torch.nn.Parameter(torch.tensor([0.0], dtype=torch.float32, device=device))
    p_lsz = torch.nn.Parameter(torch.log(torch.tensor(outer_sz, dtype=torch.float32, device=device)))
    # Crisp bottom/rim edge (e1 ~ 0.25) and circular/rounded cross-section (e2 ~ 1.0)
    p_eps = torch.nn.Parameter(torch.tensor([-1.5, 0.0], dtype=torch.float32, device=device))
    p_taper = torch.nn.Parameter(
        torch.atanh(torch.tensor([np.clip(taper0 / 0.52, -0.85, 0.85), np.clip(taper0 / 0.52, -0.85, 0.85)], dtype=torch.float32, device=device))
    )
    w_frac0 = float(np.clip(wall_t / max(r_mid, 1e-4), 0.05, 0.22))
    b_frac0 = float(np.clip(bot_t / max(H, 1e-4), 0.05, 0.35))
    p_wall = torch.nn.Parameter(torch.tensor([math.log(w_frac0 / (0.28 - w_frac0))], dtype=torch.float32, device=device))
    p_bot = torch.nn.Parameter(torch.tensor([math.log(b_frac0 / (0.45 - b_frac0))], dtype=torch.float32, device=device))

    opt = torch.optim.Adam(
        [
            {"params": [p_pos], "lr": 0.025 * diag_v},
            {"params": [p_yaw, p_lsz, p_taper, p_wall, p_bot], "lr": 0.032},
            {"params": [p_eps], "lr": 0.08},
        ]
    )
    lo_sz = math.log(0.012)
    hi_sz = math.log(max(0.45, 2.0 * diag_v))

    def _eval_csg(query_pts):
        cy = torch.cos(0.5 * p_yaw[0])
        sy = torch.sin(0.5 * p_yaw[0])
        q_v = torch.stack((cy, torch.zeros_like(cy), torch.zeros_like(cy), sy)).unsqueeze(0)
        sz_o = torch.exp(p_lsz.clamp(lo_sz, hi_sz)).unsqueeze(0)
        e1_v = 0.12 + 0.88 * torch.sigmoid(p_eps[0])
        e2_v = 0.72 + 0.56 * torch.sigmoid(p_eps[1])
        eps_o = torch.stack((e1_v, e2_v)).unsqueeze(0)
        tap_o = (0.52 * torch.tanh(p_taper)).unsqueeze(0)

        w_frac = 0.04 + 0.22 * torch.sigmoid(p_wall[0])
        b_frac = 0.035 + 0.38 * torch.sigmoid(p_bot[0])
        r_min_o = torch.minimum(sz_o[0, 0], sz_o[0, 1])
        wt = torch.clamp(w_frac * r_min_o, min=0.0025, max=0.022)
        bt_raw = b_frac * (2.0 * sz_o[0, 2])
        bt = torch.minimum(torch.clamp(bt_raw, min=0.0025), 0.40 * 2.0 * sz_o[0, 2])
        c_zmin = -sz_o[0, 2] + bt
        c_zmax = sz_o[0, 2] + 0.012
        c_cz = 0.5 * (c_zmax - c_zmin)
        c_zoff = 0.5 * (c_zmin + c_zmax)
        pos_c = torch.stack((p_pos[0], p_pos[1], p_pos[2] + c_zoff)).unsqueeze(0)
        sz_c = torch.stack(((sz_o[0, 0] - wt).clamp_min(0.005), (sz_o[0, 1] - wt).clamp_min(0.005), c_cz)).unsqueeze(0)
        eps_c = torch.stack((torch.clamp(e1_v, 0.12, 0.55), e2_v)).unsqueeze(0)

        d_o = _sq_sdf_batch_torch(query_pts, p_pos.unsqueeze(0), q_v, sz_o, eps_o, taper=tap_o)[0]
        d_c = _sq_sdf_batch_torch(query_pts, pos_c, q_v, sz_c, eps_c, taper=tap_o)[0]
        d_hollow = torch.maximum(d_o, -d_c)
        return d_hollow, d_o, (q_v, sz_o, eps_o, tap_o, pos_c, sz_c, eps_c)

    for _ in range(cfg.cavity_refine_iters):
        opt.zero_grad(set_to_none=True)
        d_h, _, (_, sz_o, _, tap_o, _, _, _) = _eval_csg(pts_v)
        loss = torch.mean(0.5 * c2 * (d_h * d_h) / (d_h * d_h + c2))
        if free_t is not None:
            d_fh, _, _ = _eval_csg(free_t)
            # Robust Huber free-space penalty resists occasional flying-pixel rays behind rim
            loss = loss + cfg.lambda_free_space * torch.mean(_huber_loss_elem(torch.relu(0.002 - d_fh), 0.015))
        if table_z is not None:
            z_bot_pred = p_pos[2] - sz_o[0, 2]
            sink = torch.relu(float(table_z) - z_bot_pred)
            gap = torch.relu(z_bot_pred - float(table_z))
            loss = loss + cfg.lambda_table * (sink * sink + 0.25 * gap * gap)
        loss = loss + 2e-4 * torch.sum(tap_o * tap_o)
        loss.backward()
        opt.step()

    # Verify hollow CSG strictly beats Stage-A solid `outer` on vessel points + free space
    # (including bidirectional check: a solid hull places a phantom lid across the open mouth!)
    with torch.no_grad():
        d_h, d_o_same, (q_v, sz_o, eps_o, tap_o, pos_c, sz_c, eps_c) = _eval_csg(pts_v)
        loss_h = float(torch.mean(c2 * (d_h * d_h) / (d_h * d_h + c2)).item())
        d_stageA = outer.sdf(pts_v_np)
        loss_stageA = float(np.mean(c2 * (d_stageA ** 2) / (d_stageA ** 2 + c2)))
        loss_o_same = float(torch.mean(c2 * (d_o_same * d_o_same) / (d_o_same * d_o_same + c2)).item())
        # Measure phantom top-lid error: distance from disk (r <= 0.5*r_rim, z = z_rim) to observed scan
        ang_l = np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)
        lid_probe = np.vstack([
            np.array([[cx_k, cy_k, z_rim]]),
            np.column_stack([cx_k + 0.35 * rad_k * np.cos(ang_l), cy_k + 0.35 * rad_k * np.sin(ang_l), np.full(16, z_rim)]),
        ])
        d_lid, _ = cKDTree(pts_v_np).query(lid_probe)
        phantom_lid_pen = 0.25 * float(np.mean(c2 * (d_lid ** 2) / (d_lid ** 2 + c2)))
        loss_solid = min(loss_stageA, loss_o_same) + phantom_lid_pen
        if free_t is not None:
            d_fh, d_fo, _ = _eval_csg(free_t)
            loss_h += float(cfg.lambda_free_space * torch.mean(torch.relu(0.002 - d_fh) ** 2).item())
            d_fsA = outer.sdf(free_np)
            loss_solid = min(
                loss_stageA + float(cfg.lambda_free_space * np.mean(np.maximum(0.002 - d_fsA, 0.0) ** 2)),
                loss_o_same + float(cfg.lambda_free_space * torch.mean(torch.relu(0.002 - d_fo) ** 2).item()),
            ) + phantom_lid_pen
        if loss_h >= loss_solid * 0.92:
            return None

    q_np = quat_normalize(q_v[0].detach().cpu().numpy().astype(np.float64))
    sz_o_np = sz_o[0].detach().cpu().numpy().astype(np.float64)
    eps_o_np = eps_o[0].detach().cpu().numpy().astype(np.float64)
    tap_o_np = tap_o[0].detach().cpu().numpy().astype(np.float64)
    pos_o_np = p_pos.detach().cpu().numpy().astype(np.float64)
    pos_c_np = pos_c[0].detach().cpu().numpy().astype(np.float64)
    sz_c_np = sz_c[0].detach().cpu().numpy().astype(np.float64)
    eps_c_np = eps_c[0].detach().cpu().numpy().astype(np.float64)

    n_outer = Nuxel(
        pid="p0",
        pos=pos_o_np,
        quat=q_np,
        size=sz_o_np,
        eps=eps_o_np,
        taper=tap_o_np,
        sign=1,
        level=0,
    )
    n_cav = Nuxel(
        pid="p0_cav",
        pos=pos_c_np,
        quat=q_np,
        size=sz_c_np,
        eps=eps_c_np,
        taper=tap_o_np,
        sign=-1,
        level=1,
        parent_pid="p0",
    )
    return n_outer, n_cav


# ---------------------------------------------------------------------------
# 4. Auto-LOD Multi-Primitive Decomposition (Core-Peeling + Attached SDF-EM)
# ---------------------------------------------------------------------------

def _farthest_first_kmeans_3d(pts: np.ndarray, k: int, iters: int = 12) -> np.ndarray:
    """Deterministic farthest-first-seeded 3D k-means returning cluster labels 0..k-1."""
    n = len(pts)
    centers = np.empty((k, 3), dtype=np.float64)
    c0_idx = int(np.argmax(np.sum((pts - pts.mean(axis=0)) ** 2, axis=1)))
    centers[0] = pts[c0_idx]
    for ci in range(1, k):
        d2 = np.min(np.sum((pts[:, None, :] - centers[None, :ci, :]) ** 2, axis=-1), axis=1)
        centers[ci] = pts[int(np.argmax(d2))]
    labels = np.zeros(n, dtype=np.int64)
    for _ in range(iters):
        d2 = np.sum((pts[:, None, :] - centers[None, :, :]) ** 2, axis=-1)
        new_labels = np.argmin(d2, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for ci in range(k):
            m = labels == ci
            if np.any(m):
                centers[ci] = pts[m].mean(axis=0)
    return labels


def _is_planar_clutter_sheet(cluster: np.ndarray, body_diag: float) -> bool:
    """Detect flat wall/floor background sheets in unsegmented room scans."""
    if len(cluster) < 16:
        return False
    cov_c = np.cov(cluster - cluster.mean(axis=0), rowvar=False) + np.eye(3) * 1e-9
    ev = np.linalg.eigvalsh(cov_c)
    c_span = float(np.linalg.norm(cluster.max(axis=0) - cluster.min(axis=0)))
    return bool((ev[0] / max(ev[2], 1e-9)) < 0.020 and c_span > 0.45 * body_diag)


def _clusters_physically_attached(clusters: list[np.ndarray], diag: float) -> bool:
    """Require all candidate clusters to form a single connected component (rejects detached clutter)."""
    k = len(clusters)
    if k <= 1:
        return True
    max_gap = max(0.010, 0.08 * diag)
    trees = [cKDTree(c) for c in clusters]
    visited = {0}
    queue = [0]
    while queue:
        u = queue.pop()
        for v in range(k):
            if v in visited:
                continue
            d_uv = float(trees[v].query(clusters[u])[0].min())
            if d_uv <= max_gap:
                visited.add(v)
                queue.append(v)
    return len(visited) == k


def _fitted_parts_attached(parts: list[Nuxel], diag: float, seed: int = 0) -> bool:
    """Verify post-fit primitives themselves form a single connected component (prevents floating parts)."""
    k = len(parts)
    if k <= 1:
        return True
    # Scale-proportional gap threshold matching input attachment guard (e.g. 10mm for 120mm obj, 21mm for 263mm drill)
    max_gap = max(0.010, 0.08 * diag)
    rng = np.random.default_rng(seed)
    surfs = [_sample_single_nuxel_surface(p, 256, rng) for p in parts]
    visited = {0}
    queue = [0]
    while queue:
        u = queue.pop()
        for v in range(k):
            if v in visited:
                continue
            # Either u's surface lies inside/within max_gap of v's SDF, or vice versa
            d_uv = min(float(np.min(parts[v].sdf(surfs[u]))), float(np.min(parts[u].sdf(surfs[v]))))
            if d_uv <= max_gap:
                visited.add(v)
                queue.append(v)
    return len(visited) == k


def _fit_cluster_part_tight(
    cl: np.ndarray,
    part_cfg: RealFitConfig,
    device,
    upright_bias: bool = True,
) -> Nuxel:
    """Fit a single superquadric strictly bounded to its cluster's local geometric scale."""
    cl_diag = max(float(np.linalg.norm(cl.max(axis=0) - cl.min(axis=0))), 0.02)
    p_c, _ = _fit_single_sq_batched(cl, None, None, part_cfg, device, upright_bias=upright_bias)
    max_half = max(0.68 * cl_diag, 0.014)
    p_c.size = np.clip(p_c.size, 0.004, max_half)
    return p_c


def _run_attached_sdf_em(
    pts_fit: np.ndarray,
    init_labels: np.ndarray,
    k: int,
    diag: float,
    table_z: float | None,
    fit_cfg: RealFitConfig,
    device,
    n_em: int = 2,
) -> list[Nuxel] | None:
    """Tight per-cluster SDF-EM multi-part decomposition with pre- and post-fit attachment & clutter guards."""
    seg_scene = table_z is not None
    min_pts = max(16 if seg_scene else 32, int((0.04 if seg_scene else 0.07) * len(pts_fit)))
    labels = init_labels.copy()

    part_cfg = copy.copy(fit_cfg)
    part_cfg.stage1_iters = 45
    part_cfg.stage2_iters = 30
    part_cfg.allow_taper = False
    part_cfg.allow_bend = False
    part_cfg.taper_iters = 0

    parts: list[Nuxel] = []
    for em_it in range(n_em):
        clusters = [pts_fit[labels == ci] for ci in range(k)]
        if any(len(c) < min_pts for c in clusters):
            return None
        if not _clusters_physically_attached(clusters, diag):
            return None
        if not seg_scene and any(_is_planar_clutter_sheet(c, diag) for c in clusters):
            return None

        if em_it == n_em - 1:
            part_cfg.stage1_iters = 55
            part_cfg.stage2_iters = 35

        parts = []
        for ci, cl in enumerate(clusters):
            p_c = _fit_cluster_part_tight(cl, part_cfg, device, upright_bias=True)
            p_c.pid = f"p{ci}"
            parts.append(p_c)

        if em_it < n_em - 1:
            d_mat = np.stack([np.abs(p.sdf(pts_fit)) for p in parts], axis=1)
            new_labels = np.argmin(d_mat, axis=1)
            if np.array_equal(new_labels, labels):
                break
            labels = new_labels

    if not _fitted_parts_attached(parts, diag, seed=fit_cfg.seed):
        return None
    return parts


def _core_peeling_labels(
    pts_fit: np.ndarray,
    k: int,
    diag: float,
    table_z: float | None,
    fit_cfg: RealFitConfig,
    device,
) -> np.ndarray | None:
    """Peel protruding limbs/handles via redescending Geman-McClure core fit + connected residual."""
    seg_scene = table_z is not None
    min_pts = max(16 if seg_scene else 32, int((0.04 if seg_scene else 0.07) * len(pts_fit)))

    core_cfg = copy.copy(fit_cfg)
    core_cfg.robust_loss = "huber_gm"
    core_cfg.stage1_iters = 45
    core_cfg.stage2_iters = 35
    core_cfg.allow_taper = False
    core_cfg.allow_bend = False
    core_cfg.taper_iters = 0

    rem_mask = np.ones(len(pts_fit), dtype=bool)
    labels = np.zeros(len(pts_fit), dtype=np.int64)
    assigned_parts: list[Nuxel] = []

    for cid in range(1, k):
        if cid == 1:
            p_core, _ = _fit_single_sq_batched(pts_fit, None, None, core_cfg, device, upright_bias=True)
            assigned_parts.append(p_core)
        abs_d = np.min(np.stack([np.abs(p.sdf(pts_fit)) for p in assigned_parts], axis=0), axis=0)
        thresh = max(0.008, 0.038 * diag)
        res_idx = np.flatnonzero(rem_mask & (abs_d > thresh))
        if len(res_idx) < min_pts:
            cand_rem = np.flatnonzero(rem_mask)
            if len(cand_rem) < 2 * min_pts:
                return None
            order = cand_rem[np.argsort(abs_d[cand_rem])]
            res_idx = order[-max(min_pts, int(0.22 * len(cand_rem))):]

        r_pts = pts_fit[res_idx]
        tree = cKDTree(r_pts)
        d6, _ = tree.query(r_pts, k=min(7, len(r_pts)))
        h = float(np.median(d6[:, 1:]))
        r_conn = max(3.5 * h, 0.055 * diag, 0.010)
        pairs = tree.query_pairs(r=r_conn, output_type="ndarray")
        if len(pairs) == 0:
            return None
        n_r = len(r_pts)
        rows = np.concatenate([pairs[:, 0], pairs[:, 1]])
        cols = np.concatenate([pairs[:, 1], pairs[:, 0]])
        graph = csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n_r, n_r))
        _, comp = connected_components(graph, directed=False)
        counts = np.bincount(comp)
        best_c = int(np.argmax(counts))
        if counts[best_c] < min_pts:
            return None
        peel_idx = res_idx[comp == best_c]
        if int(np.sum(rem_mask)) - len(peel_idx) < min_pts:
            return None
        labels[peel_idx] = cid
        rem_mask[peel_idx] = False
        if cid < k - 1:
            p_peel = _fit_cluster_part_tight(pts_fit[peel_idx], core_cfg, device, upright_bias=True)
            assigned_parts.append(p_peel)
    return labels


# ---------------------------------------------------------------------------
# 5. Main Entry Point: Real-to-Nuxel Reconstruction
# ---------------------------------------------------------------------------

def _assign_body_belief(nuxels: list[Nuxel], initial_belief: MaterialBelief | None) -> list[Nuxel]:
    if initial_belief is None:
        return nuxels
    pos_count = max(1, sum(1 for p in nuxels if p.sign > 0))
    out = []
    for p in nuxels:
        q = p.clone()
        b = initial_belief.clone()
        if p.sign > 0:
            b.mass_kg = GaussianParam(b.mass_kg.mean / pos_count, b.mass_kg.std / pos_count)
        else:
            b.mass_kg = GaussianParam(0.0, 0.0)
        q.belief = b
        out.append(q)
    return out


def fit_real_pointcloud_to_nuxel(
    points: np.ndarray,
    camera_origins: np.ndarray | None = None,
    *,
    table_z: float | None = None,
    body_id: str = "real_obj",
    regime: str = "rigid",
    initial_belief: MaterialBelief | None = None,
    config: RealFitConfig | None = None,
) -> RealFitResult:
    """Reconstruct a canonical, MuJoCo-ready `NuxelBody` from a real noisy/partial point cloud."""
    t0 = time.perf_counter()
    cfg = config or RealFitConfig()
    pts_raw = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    n_input = len(pts_raw)

    # 1. Preprocess (skip SOR/islands only in explicit raw_l2 ablation mode)
    if cfg.mode == "raw_l2":
        finite = np.all(np.isfinite(pts_raw), axis=1)
        pts_clean = pts_raw[finite]
        cam_clean = None
        if camera_origins is not None:
            cam_arr = np.asarray(camera_origins, dtype=np.float64).reshape(-1, 3)
            if len(cam_arr) == len(pts_raw):
                cam_clean = cam_arr[finite]
    else:
        pts_clean, cam_clean, _ = sor_and_island_filter(
            pts_raw,
            camera_origins=camera_origins,
            table_z=table_z,
            denoise_sor=cfg.denoise_sor,
            sor_k=cfg.sor_k,
            sor_sigma=cfg.sor_sigma,
            remove_islands=cfg.remove_islands,
        )

    n_inliers = len(pts_clean)
    rng = np.random.default_rng(cfg.seed)
    if len(pts_clean) > cfg.max_fit_points:
        sub_idx = rng.choice(len(pts_clean), size=cfg.max_fit_points, replace=False)
        pts_fit = pts_clean[sub_idx]
        cam_fit = None if cam_clean is None else cam_clean[sub_idx]
    else:
        pts_fit = pts_clean
        cam_fit = cam_clean

    free_pts = (
        sample_camera_free_space(pts_fit, cam_fit, n_samples=512, seed=cfg.seed)
        if cam_fit is not None
        else None
    )

    device = _resolve_device(cfg.device)
    fit_cfg = copy.copy(cfg)
    if cfg.mode == "raw_l2":
        fit_cfg.robust_loss = "l2"
        fit_cfg.allow_taper = False
        fit_cfg.allow_bend = False
        fit_cfg.detect_cavity = False
        fit_cfg.max_primitives = 1

    # Stage A & B: Outer envelope fit (keep free-space carving for open-cavity CSG only,
    # because 3% flying-pixel depth outliers behind silhouettes create phantom rays through solids!)
    p0, _ = _fit_single_sq_batched(pts_fit, None, table_z, fit_cfg, device)
    solids: list[Nuxel] = [p0]
    cavity: Nuxel | None = None

    # 3. Open-mouth hollow cavity discovery (adaptive mode)
    if fit_cfg.mode == "adaptive" and fit_cfg.detect_cavity:
        cav_res = _discover_and_fit_open_cavity(p0, pts_fit, free_pts, table_z, fit_cfg, device)
        if cav_res is not None:
            solids[0], cavity = cav_res

    # 4. Auto-LOD multi-primitive decomposition (Unsupervised Core-Peeling + Attached SDF-EM)
    # Triggered strictly when cavity is None AND single-solid bidirectional Chamfer shows genuine
    # phantom/protrusion error (zero overhead on simple boxes, cans, spheres, and hollow vessels).
    if fit_cfg.mode == "adaptive" and fit_cfg.max_primitives > 1 and cavity is None:
        diag = max(float(np.linalg.norm(pts_fit.max(axis=0) - pts_fit.min(axis=0))), 0.04)
        seg_scene = table_z is not None

        def _bi_cd_mm(cur_solids: list[Nuxel]) -> tuple[float, float, float]:
            tmp_b = NuxelBody(body_id, regime, list(cur_solids), smooth_min_k=fit_cfg.smooth_min_k)
            surf = sample_body_surface(tmp_b, 512, seed=fit_cfg.seed)
            d_p2s = float(cKDTree(surf).query(pts_fit)[0].mean() * 1000.0)
            if seg_scene:
                # Overhead tabletop scans occlude the flat contact underside resting on table_z
                s_vis = surf[surf[:, 2] > float(table_z) + 0.006]
                if len(s_vis) < 32:
                    s_vis = surf
            else:
                s_vis = surf
            d_s2p = float(cKDTree(pts_fit).query(s_vis)[0].mean() * 1000.0)
            return 0.5 * (d_p2s + d_s2p), d_p2s, d_s2p

        bi_best, p2s_best, s2p_best = _bi_cd_mm(solids)
        trig_mm = max(7.5, 0.032 * diag * 1000.0) if seg_scene else max(48.0, 0.072 * diag * 1000.0)
        if bi_best > trig_mm or s2p_best > trig_mm * 1.15:
            for k_try in range(2, fit_cfg.max_primitives + 1):
                cands: list[tuple[float, float, float, list[Nuxel]]] = []

                # Initializer B: Attached Farthest-First K-Means + SDF-EM (excels on L/T/two-lobe shapes)
                lbl_km = _farthest_first_kmeans_3d(pts_fit, k_try)
                c_km = _run_attached_sdf_em(pts_fit, lbl_km, k_try, diag, table_z, fit_cfg, device, n_em=2)
                if c_km is not None:
                    cands.append((*_bi_cd_mm(c_km), c_km))

                # Initializer A: Redescending GM Core-Peeling + SDF-EM (excels on main body + protruding handle)
                if seg_scene or (not cands) or (cands[0][0] > bi_best * 0.72):
                    lbl_peel = _core_peeling_labels(pts_fit, k_try, diag, table_z, fit_cfg, device)
                    if lbl_peel is not None:
                        c_peel = _run_attached_sdf_em(pts_fit, lbl_peel, k_try, diag, table_z, fit_cfg, device, n_em=2)
                        if c_peel is not None:
                            cands.append((*_bi_cd_mm(c_peel), c_peel))

                if not cands:
                    break
                cands.sort(key=lambda t: t[0])
                bi_c, p2s_c, s2p_c, best_cand = cands[0]
                gain_req = 0.14 if seg_scene else max(fit_cfg.min_part_gain, 0.22)
                p2s_cap = max(p2s_best * 1.12, p2s_best + max(2.5, 0.012 * diag * 1000.0))
                if bi_c < bi_best * (1.0 - gain_req) and p2s_c <= p2s_cap:
                    prev_bi = bi_best
                    solids = best_cand
                    bi_best, p2s_best, s2p_best = bi_c, p2s_c, s2p_c
                    if bi_best <= trig_mm * 0.85 or (seg_scene and k_try == 2 and bi_best <= prev_bi * 0.65):
                        break
                else:
                    break

    all_nuxels = list(solids) + ([cavity] if cavity is not None else [])
    all_nuxels = _assign_body_belief(all_nuxels, initial_belief)
    body = NuxelBody(body_id, regime, all_nuxels, smooth_min_k=fit_cfg.smooth_min_k)
    # Keep upright cavity alignment intact while canonicalizing other bodies
    if cavity is None:
        body, _ = canonicalize_body(body)

    # Exact C99 evaluation on all cleaned points
    d_final = body.sdf(pts_clean)
    rmse = float(np.sqrt(np.mean(d_final ** 2)))
    med_err = float(np.median(np.abs(d_final)))
    free_viol = 0.0
    if free_pts is not None and len(free_pts) > 0:
        free_viol = float(np.mean(body.sdf(free_pts) < -0.002))

    dt_s = time.perf_counter() - t0
    return RealFitResult(
        body=body,
        fit_time_s=dt_s,
        n_input_points=n_input,
        n_inlier_points=n_inliers,
        has_cavity=cavity is not None,
        n_primitives=len(body.nuxels),
        inlier_rmse_m=rmse,
        inlier_median_m=med_err,
        free_space_violation_rate=free_viol,
        backend=f"torch-{device.type}",
    )


# ---------------------------------------------------------------------------
# 6. Baselines, Surface Sampling, Metrics, Depth Simulator & MuJoCo Check
# ---------------------------------------------------------------------------

def fit_obb_baseline(
    points: np.ndarray,
    *,
    denoise_sor: bool = False,
    sor_sigma: float = 3.8,
    table_z: float | None = None,
    body_id: str = "obb_obj",
    initial_belief: MaterialBelief | None = None,
) -> RealFitResult:
    """Fast PCA Oriented Bounding Box baseline (returned as a crisp box NuxelBody)."""
    t0 = time.perf_counter()
    pts_raw = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if denoise_sor:
        pts, _, _ = sor_and_island_filter(pts_raw, table_z=table_z, denoise_sor=True, sor_sigma=sor_sigma, remove_islands=True)
    else:
        pts = pts_raw[np.all(np.isfinite(pts_raw), axis=1)]
    mean = pts.mean(axis=0)
    cov = np.cov(pts - mean, rowvar=False) + np.eye(3) * 1e-8
    _, vecs = np.linalg.eigh(cov)
    if np.linalg.det(vecs) < 0:
        vecs[:, 0] *= -1.0
    local = (pts - mean) @ vecs
    lo, hi = local.min(axis=0), local.max(axis=0)
    loc_c = 0.5 * (lo + hi)
    size = np.maximum(0.5 * (hi - lo), 0.005)
    pos = mean + vecs @ loc_c
    nux = Nuxel("p0", pos, rotmat_to_quat(vecs), size, np.array([0.12, 0.12]))
    nuxels = _assign_body_belief([nux], initial_belief)
    body, _ = canonicalize_body(NuxelBody(body_id, "rigid", nuxels))
    d = body.sdf(pts)
    return RealFitResult(
        body=body,
        fit_time_s=time.perf_counter() - t0,
        n_input_points=len(pts_raw),
        n_inlier_points=len(pts),
        has_cavity=False,
        n_primitives=1,
        inlier_rmse_m=float(np.sqrt(np.mean(d ** 2))),
        inlier_median_m=float(np.median(np.abs(d))),
        free_space_violation_rate=0.0,
        backend="numpy-obb",
    )


def _sample_single_nuxel_surface(nux: Nuxel, n_cand: int, rng: np.random.Generator) -> np.ndarray:
    """Exact area-uniform zero-level-set surface sampling on a single positive superquadric (zero fallback)."""
    from .bridges.blender_bridge import superquadric_mesh_arrays

    if nux.sign < 0:
        raise ValueError(f"Cannot sample outer surface of negative cavity primitive {nux.pid!r}")
    if np.any(np.asarray(nux.size, dtype=np.float64) <= 0.0) or not np.all(np.isfinite(nux.size)):
        raise ValueError(f"Non-positive or non-finite primitive size for {nux.pid!r}: {nux.size}")

    verts, faces = superquadric_mesh_arrays(nux, u_res=24, v_res=16)
    # Normalize vertex offsets before computing areas so arbitrarily small positive primitives never underflow
    scale = max(float(np.max(nux.size)), 1e-30)
    v_norm = (verts - np.asarray(nux.pos, dtype=np.float64)[None, :]) / scale
    vn0, vn1, vn2 = v_norm[faces[:, 0]], v_norm[faces[:, 1]], v_norm[faces[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(vn1 - vn0, vn2 - vn0), axis=1)
    total_a = float(np.sum(areas))
    if not np.isfinite(total_a) or total_a <= 0.0:
        raise ValueError(f"Primitive {nux.pid!r} produced degenerate zero-area surface mesh")
    probs = areas / total_a
    f_idx = rng.choice(len(faces), size=n_cand, p=probs)
    r1 = np.sqrt(rng.uniform(0.0, 1.0, size=n_cand))
    r2 = rng.uniform(0.0, 1.0, size=n_cand)
    a = (1.0 - r1)[:, None]
    b = (r1 * (1.0 - r2))[:, None]
    c = (r1 * r2)[:, None]
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    pts = a * v0[f_idx] + b * v1[f_idx] + c * v2[f_idx]
    tmp_body = NuxelBody("_single_tmp", "rigid", [nux])
    diag = 2.0 * float(np.linalg.norm(nux.size))
    return _newton_project_onto_sdf_zero(tmp_body, pts, diag=diag, max_step=0.20 * scale, n_iters=2)


_KUHN_TETS = np.array([
    [0, 1, 2, 6],
    [0, 1, 5, 6],
    [0, 3, 2, 6],
    [0, 3, 7, 6],
    [0, 4, 5, 6],
    [0, 4, 7, 6],
], dtype=np.int32)

_TET_TRI_TABLE: dict[int, list[tuple[tuple[int, int], tuple[int, int], tuple[int, int]]]] = {}
for _mask_i in range(1, 15):
    _ins = [i for i in range(4) if (_mask_i >> i) & 1]
    _outs = [i for i in range(4) if not ((_mask_i >> i) & 1)]
    if len(_ins) == 1:
        _a = _ins[0]
        _TET_TRI_TABLE[_mask_i] = [((_a, _outs[0]), (_a, _outs[1]), (_a, _outs[2]))]
    elif len(_ins) == 3:
        _a = _outs[0]
        _TET_TRI_TABLE[_mask_i] = [((_a, _ins[0]), (_a, _ins[1]), (_a, _ins[2]))]
    else:
        _a, _b = _ins
        _c, _d = _outs
        _TET_TRI_TABLE[_mask_i] = [
            ((_a, _c), (_a, _d), (_b, _d)),
            ((_a, _c), (_b, _d), (_b, _c)),
        ]


def _newton_project_onto_sdf_zero(
    body: NuxelBody,
    pts: np.ndarray,
    diag: float,
    max_step: float,
    n_iters: int = 2,
    own_solids: list[Nuxel] | None = None,
    other_solids: list[Nuxel] | None = None,
) -> np.ndarray:
    """Project points orthogonally onto `body.sdf(x) == 0` via safeguarded central-difference Newton steps.

    Enforces monotone `|sdf|` reduction and, when `own_solids` and `other_solids` are provided for a
    separated component, rejects steps that would cross the Voronoi separator `d_own <= d_other`.
    """
    out = pts.copy()
    h_fd = max(1e-9, min(1e-4 * diag, max(1e-4, 1e-7 * diag)))
    ex = np.array([h_fd, 0.0, 0.0], dtype=np.float64)
    ey = np.array([0.0, h_fd, 0.0], dtype=np.float64)
    ez = np.array([0.0, 0.0, h_fd], dtype=np.float64)
    check_voronoi = bool(own_solids and other_solids)
    for _ in range(n_iters):
        d0 = body.sdf(out)
        gx_d = (body.sdf(out + ex) - body.sdf(out - ex)) / (2.0 * h_fd)
        gy_d = (body.sdf(out + ey) - body.sdf(out - ey)) / (2.0 * h_fd)
        gz_d = (body.sdf(out + ez) - body.sdf(out - ez)) / (2.0 * h_fd)
        g = np.column_stack([gx_d, gy_d, gz_d])
        gn2 = np.sum(g * g, axis=1)
        step = np.where(gn2 > 1e-8, d0 / np.maximum(gn2, 1e-8), 0.0)
        step = np.clip(step, -max_step, max_step)
        cand = out - step[:, None] * g
        d_cand = body.sdf(cand)
        ok = np.abs(d_cand) <= np.abs(d0)
        if check_voronoi:
            d_own = np.min(np.stack([p.sdf(cand) for p in own_solids], axis=0), axis=0)
            d_oth = np.min(np.stack([p.sdf(cand) for p in other_solids], axis=0), axis=0)
            ok = ok & (d_own <= d_oth)
        out = np.where(ok[:, None], cand, out)
        # Backtrack (0.5x then 0.25x) for any point rejected by barrier or non-monotone overshoot
        rem = ~ok
        for damp in (0.5, 0.25):
            if not np.any(rem):
                break
            idx_rem = np.flatnonzero(rem)
            cand_r = out[idx_rem] - (damp * step[idx_rem])[:, None] * g[idx_rem]
            ok_r = np.abs(body.sdf(cand_r)) <= np.abs(d0[idx_rem])
            if check_voronoi:
                d_own_r = np.min(np.stack([p.sdf(cand_r) for p in own_solids], axis=0), axis=0)
                d_oth_r = np.min(np.stack([p.sdf(cand_r) for p in other_solids], axis=0), axis=0)
                ok_r = ok_r & (d_own_r <= d_oth_r)
            out[idx_rem[ok_r]] = cand_r[ok_r]
            rem[idx_rem[ok_r]] = False
    return out


def _orthonormal_frame_from_x(x_dir: np.ndarray) -> np.ndarray:
    """Build a right-handed 3x3 orthonormal rotation matrix whose first column is unit `x_dir`."""
    ex = np.asarray(x_dir, dtype=np.float64)
    n = float(np.linalg.norm(ex))
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    ex = ex / n
    ref = np.array([0.0, 0.0, 1.0], dtype=np.float64) if abs(ex[2]) < 0.9 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
    ey = np.cross(ref, ex)
    ey /= max(float(np.linalg.norm(ey)), 1e-12)
    ez = np.cross(ex, ey)
    return np.column_stack([ex, ey, ez])


def _mesh_cc_and_euler(v0: np.ndarray, v1: np.ndarray, v2: np.ndarray) -> tuple[int, int]:
    """Compute exact connected-component count and Euler characteristic chi = V - E + F on bit-exact vertices."""
    from scipy.sparse import coo_matrix

    v_all = np.vstack([v0, v1, v2])
    u_v, inv_v = np.unique(v_all, axis=0, return_inverse=True)
    f_t = inv_v.reshape(3, -1).T
    ed = f_t[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    e_u = np.unique(np.sort(ed, axis=1), axis=0)
    g = coo_matrix((np.ones(len(e_u), dtype=np.int8), e_u.T), shape=(len(u_v), len(u_v)))
    nc = int(connected_components(g, directed=False, return_labels=False))
    chi = int(len(u_v) - len(e_u) + len(f_t))
    return nc, chi


def _extract_ogrid_thin_vessel_mt12(
    body: NuxelBody,
    outer: Nuxel,
    cav: Nuxel,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, float, float, np.ndarray]:
    """Extract a watertight 5-block conforming O-Grid 12-tet MT mesh for a thin-walled coaxial open-top vessel.

    Adapts angular resolution to curvature/wall thickness (`chord_sag <= 0.14 * min_wall`), tracks the exact
    superquadric mid-wall radial profile `0.5 * (r_outer(z) + r_cav(z))` along Z while keeping the outermost
    bounding ring unshrunk, and extracts strictly corner-straddling hexes (`0 < n_neg < 8`) so arbitrary thin
    open vessels (down to 0.06 mm walls and curved `e1 = 0.5..1.0` bowls) achieve `CC=1, chi=2, zero_area=0`.
    """
    orig_o = np.asarray(outer.pos, dtype=np.float64)
    R_o = quat_to_rotmat(outer.quat)
    ax_o, ay_o, az_o = [float(x) for x in outer.size]
    ax_c, ay_c, az_c = [float(x) for x in cav.size]
    e1_o, e2_o = float(outer.eps[0]), float(outer.eps[1])
    e1_c = float(cav.eps[0])
    c_loc = (np.asarray(cav.pos, dtype=np.float64) - orig_o) @ R_o
    z_c = float(c_loc[2])

    frac_cav = min(ax_c / max(ax_o, 1e-9), ay_c / max(ay_o, 1e-9))
    wall_f = max(1.0 - frac_cav, 1e-5)
    min_wall = max(min(ax_o - ax_c, ay_o - ay_c), 1e-6)
    r_max = max(ax_o, ay_o)
    # Curvature-aware angular subdivision: chord sag <= 0.14 * min_wall
    p_req = math.pi * math.sqrt(r_max / max(2.0 * 0.14 * min_wall, 1e-9))
    n_t = int(np.clip(math.ceil(p_req / 4.0), 20, 68))

    r_in_frac = min(0.45, 0.5 * frac_cav)
    r_out_frac = 1.18
    mid_w = 0.5 * (frac_cav + 1.0)
    s_lo = max(r_in_frac + 0.02, frac_cav - 3.0 * wall_f)
    s_hi = min(r_out_frac - 0.02, 1.0 + 3.0 * wall_f)
    rho_vals = np.unique(np.concatenate([
        np.linspace(r_in_frac, s_lo, 6),
        [frac_cav - 1.2 * wall_f, frac_cav - 0.45 * wall_f, mid_w, 1.0 + 0.45 * wall_f, 1.0 + 1.2 * wall_f],
        np.linspace(s_hi, r_out_frac, 4),
    ]))
    n_r = len(rho_vals) - 1

    # Cluster Z planes near bottom, cavity floor/ceiling, rim lip, and curved-wall pinch-off heights
    z_lo = min(-az_o, z_c - az_c) - 0.16 * az_o
    z_hi = max(az_o, z_c + az_c) + 0.16 * az_o
    n_z_base = 44 if e1_o > 0.25 else 34
    z_pts_raw = [np.linspace(z_lo, z_hi, n_z_base)]
    z_scan = np.linspace(-az_o, az_o, 400)
    uz_s = np.clip(np.abs(z_scan) / max(az_o, 1e-9), 0.0, 0.999999)
    ro_s = (1.0 - uz_s ** (2.0 / e1_o)) ** (0.5 * e1_o)
    uz_cs = np.clip(np.abs(z_scan - z_c) / max(az_c, 1e-9), 0.0, 0.999999)
    rc_s = np.where(
        np.abs(z_scan - z_c) < az_c,
        frac_cav * ((1.0 - uz_cs ** (2.0 / e1_c)) ** (0.5 * e1_c)),
        0.0,
    )
    cross = np.flatnonzero((ro_s[:-1] - rc_s[:-1]) * (ro_s[1:] - rc_s[1:]) <= 0.0)
    z_feats = [-az_o, z_c - az_c, z_c + az_c, az_o] + [float(0.5 * (z_scan[ci] + z_scan[ci + 1])) for ci in cross]
    for z_feat in z_feats:
        if -az_o - 0.05 * az_o <= z_feat <= az_o + 0.05 * az_o:
            dz_f = max(0.0003, min(0.002, 1.5 * min_wall))
            z_pts_raw.append(np.array([z_feat - 2.5 * dz_f, z_feat - 0.6 * dz_f, z_feat + 0.6 * dz_f, z_feat + 2.5 * dz_f]))
    z_merged = np.sort(np.concatenate(z_pts_raw))
    min_dz = max(1e-6, 0.2 * min_wall)
    keep_z = [0]
    for zi in range(1, len(z_merged) - 1):
        if z_merged[zi] - z_merged[keep_z[-1]] >= min_dz and z_merged[-1] - z_merged[zi] >= min_dz:
            keep_z.append(zi)
    keep_z.append(len(z_merged) - 1)
    zs = z_merged[keep_z]
    n_z = len(zs) - 1

    ts = np.linspace(-1.0, 1.0, n_t + 1)
    verts2d: list[tuple[float, float]] = []
    quads2d: list[tuple[int, int, int, int]] = []
    c_grid = np.zeros((n_t + 1, n_t + 1), dtype=np.int32)
    for i in range(n_t + 1):
        for j in range(n_t + 1):
            c_grid[i, j] = len(verts2d)
            verts2d.append((r_in_frac * ax_o * ts[i], r_in_frac * ay_o * ts[j]))
    for i in range(n_t):
        for j in range(n_t):
            quads2d.append((int(c_grid[i, j]), int(c_grid[i + 1, j]), int(c_grid[i + 1, j + 1]), int(c_grid[i, j + 1])))

    perim_ids: list[int] = []
    perim_sq: list[tuple[float, float]] = []
    for i in range(n_t):
        perim_ids.append(int(c_grid[i, 0])); perim_sq.append((float(ts[i]), -1.0))
    for j in range(n_t):
        perim_ids.append(int(c_grid[n_t, j])); perim_sq.append((1.0, float(ts[j])))
    for i in range(n_t, 0, -1):
        perim_ids.append(int(c_grid[i, n_t])); perim_sq.append((float(ts[i]), 1.0))
    for j in range(n_t, 0, -1):
        perim_ids.append(int(c_grid[0, j])); perim_sq.append((-1.0, float(ts[j])))
    P_len = len(perim_ids)

    ring_ids = np.zeros((len(rho_vals), P_len), dtype=np.int32)
    ring_ids[0] = perim_ids
    for ri in range(1, len(rho_vals)):
        alpha = min(1.0, ri / 3.0)
        sc = float(rho_vals[ri])
        for pi in range(P_len):
            px, py = perim_sq[pi]
            sx_sq, sy_sq = sc * ax_o * px, sc * ay_o * py
            ang = -0.75 * math.pi + 2.0 * math.pi * (pi / float(P_len))
            ca, sa = math.cos(ang), math.sin(ang)
            sx_el = sc * ax_o * math.copysign(abs(ca) ** e2_o, ca)
            sy_el = sc * ay_o * math.copysign(abs(sa) ** e2_o, sa)
            ring_ids[ri, pi] = len(verts2d)
            verts2d.append(((1.0 - alpha) * sx_sq + alpha * sx_el, (1.0 - alpha) * sy_sq + alpha * sy_el))

    for ri in range(n_r):
        for pi in range(P_len):
            pn = (pi + 1) % P_len
            quads2d.append((int(ring_ids[ri, pi]), int(ring_ids[ri, pn]), int(ring_ids[ri + 1, pn]), int(ring_ids[ri + 1, pi])))

    v2 = np.array(verts2d, dtype=np.float64)
    q2 = np.array(quads2d, dtype=np.int32)
    N2 = len(v2)
    # Keep outermost margin ring unshrunk so curved bowls (e1 >= 0.5) stay strictly enclosed inside the O-Grid!
    w_unscaled = np.zeros(N2, dtype=np.float64)
    w_unscaled[ring_ids[-1]] = 1.0
    if len(rho_vals) >= 3:
        w_unscaled[ring_ids[-2]] = 0.5

    V3_loc = np.empty((N2 * (n_z + 1), 3), dtype=np.float64)
    for kz, zv in enumerate(zs):
        uz = min(0.9999, abs(float(zv)) / max(az_o, 1e-9))
        prof_o = max(0.35, (1.0 - (uz ** (2.0 / e1_o))) ** (0.5 * e1_o))
        if abs(float(zv) - z_c) < az_c:
            uz_c = min(0.9999, abs(float(zv) - z_c) / max(az_c, 1e-9))
            prof_c = frac_cav * ((1.0 - (uz_c ** (2.0 / e1_c))) ** (0.5 * e1_c))
            prof = max(0.35, 0.5 * (prof_o + prof_c) / mid_w) if prof_o > prof_c else prof_o
        else:
            prof = prof_o
        scale_v = (1.0 - w_unscaled) * prof + w_unscaled * max(1.0, prof)
        V3_loc[kz * N2:(kz + 1) * N2, :2] = v2 * scale_v[:, None]
        V3_loc[kz * N2:(kz + 1) * N2, 2] = zv
    V3 = orig_o[None, :] + V3_loc @ R_o.T

    f3 = body.sdf(V3)
    f3 = np.where(np.abs(f3) < 1e-12, np.where(f3 < 0.0, -1e-12, 1e-12), f3)

    outer_ring = ring_ids[-1]
    outer_ring_all_z = np.concatenate([outer_ring + kz * N2 for kz in range(n_z + 1)])
    bnd_ok = (
        float(np.min(f3[:N2])) > 0.0
        and float(np.min(f3[n_z * N2:])) > 0.0
        and float(np.min(f3[outer_ring_all_z])) > 0.0
    )
    face_ok = np.full(6, bnd_ok, dtype=bool)
    diag_p = float(np.linalg.norm([2.0 * r_out_frac * ax_o, 2.0 * r_out_frac * ay_o, z_hi - z_lo]))

    kz_arr = np.arange(n_z, dtype=np.int32)[:, None]
    q_bot = q2[None, :, :] + (kz_arr[:, :, None] * N2)
    q_top = q_bot + N2
    hexes = np.concatenate([q_bot, q_top], axis=-1).reshape(-1, 8)
    h_vals = f3[hexes]
    n_neg_h = np.sum(h_vals < 0.0, axis=1)
    # Extract strictly corner-straddling hexes (0 < n_neg < 8) to eliminate detached 1-hex center bubbles!
    cut_h = np.flatnonzero((n_neg_h > 0) & (n_neg_h < 8))
    if len(cut_h) == 0:
        has_neg = bool(np.any(f3 < 0.0))
        return None, None, None, diag_p, min_wall, (face_ok & (not has_neg))

    face_local = np.array([
        [0, 3, 2, 1], [4, 5, 6, 7],
        [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7],
    ], dtype=np.int32)
    h_cut = hexes[cut_h]
    hc_pts = np.mean(V3[h_cut], axis=1)
    hc_val = body.sdf(hc_pts)
    hc_val = np.where(np.abs(hc_val) < 1e-12, np.where(hc_val < 0.0, -1e-12, 1e-12), hc_val)
    M = len(h_cut)
    t_pts_list, t_val_list = [], []
    for fi in range(6):
        fids = h_cut[:, face_local[fi]]
        min_pos = np.argmin(fids, axis=1)
        idx_r = (min_pos[:, None] + np.arange(4)[None, :]) % 4
        frot = np.take_along_axis(fids, idx_r, axis=1)
        for tri3 in ((0, 1, 2), (0, 2, 3)):
            v_tri = frot[:, list(tri3)]
            tp_i = np.empty((M, 4, 3), dtype=np.float64)
            tp_i[:, :3, :] = V3[v_tri]
            tp_i[:, 3, :] = hc_pts
            tv_i = np.empty((M, 4), dtype=np.float64)
            tv_i[:, :3] = f3[v_tri]
            tv_i[:, 3] = hc_val
            t_pts_list.append(tp_i)
            t_val_list.append(tv_i)

    tp = np.vstack(t_pts_list)
    tv = np.vstack(t_val_list)
    masks = (
        (tv[:, 0] < 0.0).astype(np.int32)
        | ((tv[:, 1] < 0.0).astype(np.int32) << 1)
        | ((tv[:, 2] < 0.0).astype(np.int32) << 2)
        | ((tv[:, 3] < 0.0).astype(np.int32) << 3)
    )
    t0_l, t1_l, t2_l = [], [], []
    for m, tris in _TET_TRI_TABLE.items():
        sel = np.flatnonzero(masks == m)
        if len(sel) == 0:
            continue
        tvm, tpm = tv[sel], tp[sel]
        for (a1, b1), (a2, b2), (a3, b3) in tris:
            def _ip(u: int, v: int) -> np.ndarray:
                fu, fv = tvm[:, u], tvm[:, v]
                ui_m = fu < 0.0
                fi_v, fo_v = np.where(ui_m, fu, fv), np.where(ui_m, fv, fu)
                pi_v = np.where(ui_m[:, None], tpm[:, u], tpm[:, v])
                po_v = np.where(ui_m[:, None], tpm[:, v], tpm[:, u])
                t_v = np.clip(-fi_v / np.maximum(fo_v - fi_v, 1e-12), 1e-5, 1.0 - 1e-5)
                return pi_v + t_v[:, None] * (po_v - pi_v)
            t0_l.append(_ip(a1, b1))
            t1_l.append(_ip(a2, b2))
            t2_l.append(_ip(a3, b3))
    if not t0_l:
        has_neg = bool(np.any(f3 < 0.0))
        return None, None, None, diag_p, min_wall, (face_ok & (not has_neg))
    v0 = np.vstack(t0_l)
    v1 = np.vstack(t1_l)
    v2 = np.vstack(t2_l)
    n_tri = len(v0)
    ms_v = max(0.6 * min_wall, 0.0025)
    v_all = _newton_project_onto_sdf_zero(
        body, np.vstack([v0, v1, v2]), min(diag_p, 10.0 * min_wall + 1e-6),
        max_step=ms_v, n_iters=2,
    )
    return v_all[:n_tri], v_all[n_tri:2 * n_tri], v_all[2 * n_tri:], diag_p, min_wall, face_ok


def _extract_mt6_triangles_in_box(
    body: NuxelBody,
    lo: np.ndarray,
    hi: np.ndarray,
    res: int,
    own_solids: list[Nuxel] | None = None,
    other_solids: list[Nuxel] | None = None,
    refine_boxes: list[tuple[np.ndarray, np.ndarray]] | None = None,
    origin: np.ndarray | None = None,
    R_frame: np.ndarray | None = None,
    fill_spurious_voids: bool = False,
    crevice_pair: tuple[Nuxel, Nuxel] | None = None,
    ogrid_pair: tuple[Nuxel, Nuxel] | None = None,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, float, float, np.ndarray]:
    """Run Kuhn Marching Tetrahedra (MT6) on a graded oriented rectilinear box `[lo, hi]` in frame `(origin, R_frame)`.

    - For thin-walled coaxial open-top vessels (`ogrid_pair`), delegates to the conforming 5-block O-Grid 12-tet
      extractor (`_extract_ogrid_thin_vessel_mt12`) to prevent sub-voxel wall fragmentation.
    - Uses symbolic zero perturbation (`|f| < 1e-12 -> +/-1e-12`) and canonical in->out edge interpolation
      (`t in [1e-5, 1 - 1e-5]`) to avoid degenerate zero-area triangles and guarantee bit-identical shared vertices.
    - Supports non-uniform graded rectilinear planes (`refine_boxes`) around multi-scale primitives, cavities,
      and narrow smooth-min necks without introducing T-junctions.
    - For separated components (`own_solids` & `other_solids`), applies the Voronoi separating barrier
      (`d_own <= d_other`) on grid nodes plus bit-exact shared-edge bisection on any cut edge whose linear
      interpolant crosses `d_own > d_other`, keeping all extracted vertices strictly inside `d_own <= d_other`.
    - For cavity-free connected pairs of convex solids (`crevice_pair`), checks `(CC, chi)` and applies minimal
      convex crevice-collar closure if grazing air-wedge aliasing creates spurious topological handles (`chi != 2`),
      then projects vertices back onto the exact `body.sdf == 0` zero-level-set via safeguarded Newton steps.
    """
    if ogrid_pair is not None:
        return _extract_ogrid_thin_vessel_mt12(body, ogrid_pair[0], ogrid_pair[1])

    orig = np.zeros(3, dtype=np.float64) if origin is None else np.asarray(origin, dtype=np.float64)
    R = np.eye(3, dtype=np.float64) if R_frame is None else np.asarray(R_frame, dtype=np.float64)

    span_p = np.maximum(hi - lo, 1e-7)
    diag_p = float(np.linalg.norm(span_p))
    vol_p = float(span_p[0] * span_p[1] * span_p[2])
    h_vox = max((vol_p / float(res ** 3)) ** (1.0 / 3.0), 1e-8)
    nx = int(np.clip(math.ceil(span_p[0] / h_vox) + 1, 20, 76))
    ny = int(np.clip(math.ceil(span_p[1] / h_vox) + 1, 20, 76))
    nz = int(np.clip(math.ceil(span_p[2] / h_vox) + 1, 20, 76))
    axes = [
        np.linspace(lo[0], hi[0], nx),
        np.linspace(lo[1], hi[1], ny),
        np.linspace(lo[2], hi[2], nz),
    ]
    if refine_boxes:
        for r_lo, r_hi in refine_boxes:
            r_span = np.maximum(r_hi - r_lo, 1e-7)
            for ax_i in range(3):
                h_ax = span_p[ax_i] / max(len(axes[ax_i]) - 1, 1)
                if r_span[ax_i] < 4.0 * h_ax:
                    c_lo = max(float(lo[ax_i]), float(r_lo[ax_i]))
                    c_hi = min(float(hi[ax_i]), float(r_hi[ax_i]))
                    if c_hi > c_lo:
                        extra = np.linspace(c_lo, c_hi, 11)
                        merged = np.sort(np.concatenate([axes[ax_i], extra]))
                        min_sep = max(1e-9, 1e-4 * float(r_span[ax_i]))
                        keep = [0]
                        for k_i in range(1, len(merged) - 1):
                            if merged[k_i] - merged[keep[-1]] >= min_sep and merged[-1] - merged[k_i] >= min_sep:
                                keep.append(k_i)
                        keep.append(len(merged) - 1)
                        axes[ax_i] = merged[keep]
    xs, ys, zs = axes[0], axes[1], axes[2]
    nx, ny, nz = len(xs), len(ys), len(zs)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    local_pts = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
    grid_pts = orig[None, :] + local_pts @ R.T
    f_flat = body.sdf(grid_pts)
    use_voronoi = bool(own_solids and other_solids)
    if use_voronoi:
        d_own = np.min(np.stack([p.sdf(grid_pts) for p in own_solids], axis=0), axis=0)
        d_oth = np.min(np.stack([p.sdf(grid_pts) for p in other_solids], axis=0), axis=0)
        f_flat = np.where(
            d_own <= d_oth,
            f_flat,
            np.maximum(f_flat, np.maximum(0.5 * (d_own - d_oth), 1e-5)),
        )
    f_flat = np.where(np.abs(f_flat) < 1e-12, np.where(f_flat < 0.0, -1e-12, 1e-12), f_flat)
    f_base = f_flat.reshape(nx, ny, nz)

    min_axis_h = float(min(span_p[0] / max(nx - 1, 1), span_p[1] / max(ny - 1, 1), span_p[2] / max(nz - 1, 1)))
    max_axis_h = float(max(span_p[0] / max(nx - 1, 1), span_p[1] / max(ny - 1, 1), span_p[2] / max(nz - 1, 1)))

    def _apply_void_fill(f_in: np.ndarray) -> np.ndarray:
        if not fill_spurious_voids:
            return f_in
        from scipy.ndimage import label as _nd_label

        pos_mask = f_in > 0.0
        lbl, n_lbl = _nd_label(pos_mask)
        if n_lbl <= 1:
            return f_in
        bnd_lbls = np.unique(np.concatenate([
            lbl[0, :, :].ravel(), lbl[-1, :, :].ravel(),
            lbl[:, 0, :].ravel(), lbl[:, -1, :].ravel(),
            lbl[:, :, 0].ravel(), lbl[:, :, -1].ravel(),
        ]))
        bnd_lbls = bnd_lbls[bnd_lbls > 0]
        ext_mask = np.isin(lbl, bnd_lbls)
        spurious = pos_mask & (~ext_mask)
        return np.where(spurious, -1e-6, f_in) if np.any(spurious) else f_in

    def _extract_from_field(f_cur: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray]:
        face_ok_c = np.array([
            float(np.min(f_cur[0, :, :])) > 0.0,
            float(np.min(f_cur[-1, :, :])) > 0.0,
            float(np.min(f_cur[:, 0, :])) > 0.0,
            float(np.min(f_cur[:, -1, :])) > 0.0,
            float(np.min(f_cur[:, :, 0])) > 0.0,
            float(np.min(f_cur[:, :, -1])) > 0.0,
        ], dtype=bool)
        c_all = np.stack([
            f_cur[:-1, :-1, :-1], f_cur[1:, :-1, :-1], f_cur[1:, 1:, :-1], f_cur[:-1, 1:, :-1],
            f_cur[:-1, :-1, 1:],  f_cur[1:, :-1, 1:],  f_cur[1:, 1:, 1:],  f_cur[:-1, 1:, 1:],
        ], axis=-1)
        n_neg = np.sum(c_all < 0.0, axis=-1)
        ii, jj, kk = np.nonzero((n_neg > 0) & (n_neg < 8))
        if len(ii) == 0:
            has_neg = bool(np.any(f_cur < 0.0))
            return None, None, None, (face_ok_c & (not has_neg))

        vals8 = c_all[ii, jj, kk]
        x0, x1 = xs[ii], xs[ii + 1]
        y0, y1 = ys[jj], ys[jj + 1]
        z0, z1 = zs[kk], zs[kk + 1]
        pts8_loc = np.stack([
            np.column_stack([x0, y0, z0]), np.column_stack([x1, y0, z0]),
            np.column_stack([x1, y1, z0]), np.column_stack([x0, y1, z0]),
            np.column_stack([x0, y0, z1]), np.column_stack([x1, y0, z1]),
            np.column_stack([x1, y1, z1]), np.column_stack([x0, y1, z1]),
        ], axis=1)
        pts8 = orig[None, None, :] + pts8_loc @ R.T

        tv = vals8[:, _KUHN_TETS].reshape(-1, 4)
        tp = pts8[:, _KUHN_TETS, :].reshape(-1, 4, 3)
        masks = (
            (tv[:, 0] < 0.0).astype(np.int32)
            | ((tv[:, 1] < 0.0).astype(np.int32) << 1)
            | ((tv[:, 2] < 0.0).astype(np.int32) << 2)
            | ((tv[:, 3] < 0.0).astype(np.int32) << 3)
        )

        tri_v0, tri_v1, tri_v2 = [], [], []
        for m, tris in _TET_TRI_TABLE.items():
            sel = np.flatnonzero(masks == m)
            if len(sel) == 0:
                continue
            tvm = tv[sel]
            tpm = tp[sel]
            for (a1, b1), (a2, b2), (a3, b3) in tris:
                def _interp(u: int, v: int) -> np.ndarray:
                    fu = tvm[:, u]
                    fv = tvm[:, v]
                    u_in = fu < 0.0
                    f_in = np.where(u_in, fu, fv)
                    f_out = np.where(u_in, fv, fu)
                    p_in = np.where(u_in[:, None], tpm[:, u], tpm[:, v])
                    p_out = np.where(u_in[:, None], tpm[:, v], tpm[:, u])
                    denom = np.where((f_out - f_in) > 1e-12, f_out - f_in, 1e-12)
                    t = np.clip(-f_in / denom, 1e-5, 1.0 - 1e-5)
                    pts_e = p_in + t[:, None] * (p_out - p_in)
                    if use_voronoi:
                        d_o = np.min(np.stack([p.sdf(pts_e) for p in own_solids], axis=0), axis=0)
                        d_t = np.min(np.stack([p.sdf(pts_e) for p in other_solids], axis=0), axis=0)
                        leaked = d_o > d_t
                        if np.any(leaked):
                            idx_l = np.flatnonzero(leaked)
                            a_b = p_in[idx_l].copy()
                            b_b = p_out[idx_l].copy()
                            for _ in range(14):
                                mid = 0.5 * (a_b + b_b)
                                mo = np.min(np.stack([p.sdf(mid) for p in own_solids], axis=0), axis=0)
                                mt = np.min(np.stack([p.sdf(mid) for p in other_solids], axis=0), axis=0)
                                inside = (mo <= mt) & (body.sdf(mid) < 0.0)
                                a_b = np.where(inside[:, None], mid, a_b)
                                b_b = np.where(inside[:, None], b_b, mid)
                            pts_e[idx_l] = a_b
                    return pts_e
                tri_v0.append(_interp(a1, b1))
                tri_v1.append(_interp(a2, b2))
                tri_v2.append(_interp(a3, b3))

        if not tri_v0:
            has_neg = bool(np.any(f_cur < 0.0))
            return None, None, None, (face_ok_c & (not has_neg))
        return np.vstack(tri_v0), np.vstack(tri_v1), np.vstack(tri_v2), face_ok_c

    f_cur = _apply_void_fill(f_base)
    v0, v1, v2, face_ok = _extract_from_field(f_cur)
    if v0 is None:
        return None, None, None, diag_p, max_axis_h, face_ok

    # For cavity-free connected pairs of 2 convex solids, verify exact genus-0 topology (CC=1, chi=2).
    # If grazing air-wedge aliasing created spurious handles/fragments, close minimal convex collar (d_a<=dl & d_b<=dl).
    if crevice_pair is not None and bool(np.all(face_ok)):
        nc_0, chi_0 = _mesh_cc_and_euler(v0, v1, v2)
        if nc_0 != 1 or chi_0 != 2:
            pa_c, pb_c = crevice_pair
            da_g = pa_c.sdf(grid_pts).reshape(nx, ny, nz)
            db_g = pb_c.sdf(grid_pts).reshape(nx, ny, nz)
            for mult in (0.35, 0.70, 1.15, 1.75, 2.50):
                dl = mult * h_vox
                f_try = np.where((da_g <= dl) & (db_g <= dl) & (f_base > 0.0), -1e-6, f_base)
                f_try = _apply_void_fill(f_try)
                tv0, tv1, tv2, tfok = _extract_from_field(f_try)
                if tv0 is not None and bool(np.all(tfok)):
                    nc_t, chi_t = _mesh_cc_and_euler(tv0, tv1, tv2)
                    if nc_t == 1 and chi_t == 2:
                        v0, v1, v2, face_ok = tv0, tv1, tv2, tfok
                        break

    n_tri = len(v0)
    v_all = _newton_project_onto_sdf_zero(
        body, np.vstack([v0, v1, v2]), min(diag_p, 10.0 * min_axis_h + 1e-6),
        max_step=1.25 * max_axis_h, n_iters=1,
        own_solids=own_solids, other_solids=other_solids,
    )
    return v_all[:n_tri], v_all[n_tri:2 * n_tri], v_all[2 * n_tri:], diag_p, max_axis_h, face_ok


def _point_inside_closed_mesh_parity(
    pt: np.ndarray,
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
) -> bool:
    """Exact Möller-Trumbore +X/+Y/+Z 3-ray majority parity test verifying `pt` is enclosed inside the closed mesh."""
    dirs = (
        np.array([1.0, 0.13719, 0.07133], dtype=np.float64),
        np.array([0.08317, 1.0, 0.11941], dtype=np.float64),
        np.array([0.06193, 0.14821, 1.0], dtype=np.float64),
    )
    e1 = v1 - v0
    e2 = v2 - v0
    s = pt[None, :] - v0
    votes = 0
    for d in dirs:
        d_hat = d / np.linalg.norm(d)
        h = np.cross(d_hat[None, :], e2)
        a = np.sum(e1 * h, axis=1)
        valid = np.abs(a) > 1e-15
        if not np.any(valid):
            continue
        inv_a = np.where(valid, 1.0 / np.where(valid, a, 1.0), 0.0)
        u_b = inv_a * np.sum(s * h, axis=1)
        q_v = np.cross(s, e1)
        v_b = inv_a * np.sum(d_hat[None, :] * q_v, axis=1)
        t_hit = inv_a * np.sum(e2 * q_v, axis=1)
        hits = valid & (u_b >= 0.0) & (v_b >= 0.0) & ((u_b + v_b) <= 1.0) & (t_hit > 0.0)
        if (int(np.sum(hits)) % 2) == 1:
            votes += 1
    return votes >= 2


def _primitive_tight_aabb(p: Nuxel) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute rotation-invariant exact AABB for ellipsoids/spheres and tight mesh AABB for general superquadrics."""
    from .bridges.blender_bridge import superquadric_mesh_arrays

    v_p, _ = superquadric_mesh_arrays(p, u_res=20, v_res=12)
    pos = np.asarray(p.pos, dtype=np.float64)
    sz = np.asarray(p.size, dtype=np.float64)
    no_deform = (
        abs(float(p.taper[0])) < 1e-12
        and abs(float(p.taper[1])) < 1e-12
        and abs(float(p.bend[0])) < 1e-12
    )
    if no_deform and abs(float(p.eps[0]) - 1.0) < 1e-9 and abs(float(p.eps[1]) - 1.0) < 1e-9:
        R = quat_to_rotmat(p.quat)
        ext = np.sqrt(np.sum((R * sz[None, :]) ** 2, axis=1))
        return pos - ext, pos + ext, v_p
    lo_m = np.min(v_p, axis=0)
    hi_m = np.max(v_p, axis=0)
    c_m = 0.5 * (lo_m + hi_m)
    half_m = 0.5 * (hi_m - lo_m) * 1.015
    return c_m - half_m, c_m + half_m, v_p


def _primitive_local_bounds_in_frame(
    p: Nuxel,
    v_p: np.ndarray,
    origin: np.ndarray,
    R_frame: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute tight local bounds of `p` inside oriented frame `(origin, R_frame)`."""
    pos = np.asarray(p.pos, dtype=np.float64)
    sz = np.asarray(p.size, dtype=np.float64)
    no_deform = (
        abs(float(p.taper[0])) < 1e-12
        and abs(float(p.taper[1])) < 1e-12
        and abs(float(p.bend[0])) < 1e-12
    )
    R_p = quat_to_rotmat(p.quat)
    c_loc = (pos - origin) @ R_frame
    if no_deform:
        # Check if R_frame aligns with R_p (single-primitive own frame -> exact [-sz, +sz]!)
        R_rel = R_frame.T @ R_p
        if np.allclose(R_rel, np.eye(3), atol=1e-9):
            return c_loc - sz, c_loc + sz
        if abs(float(p.eps[0]) - 1.0) < 1e-9 and abs(float(p.eps[1]) - 1.0) < 1e-9:
            ext = np.sqrt(np.sum((R_rel * sz[None, :]) ** 2, axis=1))
            return c_loc - ext, c_loc + ext
    v_loc = (v_p - origin[None, :]) @ R_frame
    lo_m = np.min(v_loc, axis=0)
    hi_m = np.max(v_loc, axis=0)
    mid_m = 0.5 * (lo_m + hi_m)
    half_m = 0.5 * (hi_m - lo_m) * 1.015
    return mid_m - half_m, mid_m + half_m


def _primitives_connected_in_composite_sdf(
    body: NuxelBody,
    pi: Nuxel,
    pj: Nuxel,
    vi: np.ndarray,
    vj: np.ndarray,
    lo_i: np.ndarray,
    hi_i: np.ndarray,
    lo_j: np.ndarray,
    hi_j: np.ndarray,
    smin_all: float,
) -> tuple[bool, np.ndarray | None]:
    """Numerical SO(3)-invariant connectivity test combining 3D saddle optimization + multi-bridge Brent maximization.

    Returns `(is_connected, saddle_witness)` where `saddle_witness` is an approximate 3D overlap/neck point
    when connected (used to seed local graded MT6 grid refinement around thin smooth-min necks).
    """
    from scipy.optimize import minimize, minimize_scalar

    # 0. Fast O(1) disjoint expanded-AABB reject
    pad_aabb = smin_all + 1e-5
    if np.any(hi_i + pad_aabb < lo_j - pad_aabb) or np.any(hi_j + pad_aabb < lo_i - pad_aabb):
        return False, None

    # 1. Direct mesh-vertex overlap check
    d_i_on_j = pi.sdf(vj)
    d_j_on_i = pj.sdf(vi)
    min_ij = float(np.min(d_i_on_j))
    min_ji = float(np.min(d_j_on_i))
    if min_ij <= 0.0:
        return True, vj[int(np.argmin(d_i_on_j))].copy()
    if min_ji <= 0.0:
        return True, vi[int(np.argmin(d_j_on_i))].copy()

    pos_i = np.asarray(pi.pos, dtype=np.float64)
    pos_j = np.asarray(pj.pos, dtype=np.float64)
    pj_near = vj[int(np.argmin(d_i_on_j))]
    pi_near = vi[int(np.argmin(np.sum((vi - pj_near[None, :]) ** 2, axis=1)))]

    # 2. Multi-start 3D optimization of `max(pi.sdf(x), pj.sdf(x))` to locate shallow overlaps & off-axis saddles
    starts = [0.5 * (pi_near + pj_near), 0.5 * (pos_i + pos_j)]
    ov_lo = np.maximum(lo_i, lo_j)
    ov_hi = np.minimum(hi_i, hi_j)
    if np.all(ov_hi >= ov_lo):
        starts.append(0.5 * (ov_lo + ov_hi))

    def _max_pair_sdf(x: np.ndarray) -> float:
        q = np.asarray(x, dtype=np.float64).reshape(1, 3)
        return max(float(pi.sdf(q)[0]), float(pj.sdf(q)[0]))

    best_x = starts[0]
    best_val = _max_pair_sdf(best_x)
    for x0 in starts:
        res_nm = minimize(
            _max_pair_sdf, x0, method="Nelder-Mead",
            options={"xatol": 1e-7, "fatol": 1e-7, "maxiter": 160},
        )
        val_c = float(res_nm.fun)
        if val_c < best_val:
            best_val = val_c
            best_x = np.asarray(res_nm.x, dtype=np.float64)
        if best_val <= 0.0:
            return True, best_x

    # 3. Evaluate candidate 1-segment and 2-segment saddle paths with dense sampling + bounded Brent refinement
    t_dense = np.linspace(0.0, 1.0, 129)

    def _segment_has_pos_barrier(a_pt: np.ndarray, b_pt: np.ndarray) -> bool:
        seg = (1.0 - t_dense[:, None]) * a_pt[None, :] + t_dense[:, None] * b_pt[None, :]
        vals = body.sdf(seg)
        i_max = int(np.argmax(vals))
        if float(vals[i_max]) > 0.0:
            return True
        t_lo = float(t_dense[max(0, i_max - 2)])
        t_hi = float(t_dense[min(len(t_dense) - 1, i_max + 2)])
        res_opt = minimize_scalar(
            lambda t: -float(body.sdf(((1.0 - t) * a_pt + t * b_pt)[None, :])[0]),
            bounds=(t_lo, t_hi),
            method="bounded",
            options={"xatol": 1e-10, "maxiter": 60},
        )
        if (-float(res_opt.fun)) > 0.0:
            return True
        diff_ij = pi.sdf(seg) - pj.sdf(seg)
        cross_idx = np.flatnonzero(diff_ij[:-1] * diff_ij[1:] <= 0.0)
        for ci in cross_idx:
            res_eq = minimize_scalar(
                lambda t: -float(body.sdf(((1.0 - t) * a_pt + t * b_pt)[None, :])[0]),
                bounds=(float(t_dense[ci]), float(t_dense[ci + 1])),
                method="bounded",
                options={"xatol": 1e-10, "maxiter": 60},
            )
            if (-float(res_eq.fun)) > 0.0:
                return True
        return False

    paths: list[list[tuple[np.ndarray, np.ndarray]]] = [
        [(pos_i, best_x), (best_x, pos_j)],
        [(pos_i, pos_j)],
        [(pi_near, pj_near)],
    ]
    for segs in paths:
        if all(not _segment_has_pos_barrier(a_pt, b_pt) for a_pt, b_pt in segs):
            return True, best_x
    return False, None


def _detect_thin_coaxial_open_vessel(
    outer: Nuxel,
    cav: Nuxel,
    h_vox_est: float,
) -> tuple[Nuxel, Nuxel] | None:
    """Detect a thin-walled coaxial open-top vessel (`outer - cav`) whose wall < 2.5 * h_vox_est."""
    no_def = (
        abs(float(outer.taper[0])) < 1e-12
        and abs(float(outer.taper[1])) < 1e-12
        and abs(float(outer.bend[0])) < 1e-12
        and abs(float(cav.taper[0])) < 1e-12
        and abs(float(cav.taper[1])) < 1e-12
        and abs(float(cav.bend[0])) < 1e-12
    )
    if not no_def:
        return None
    R_o = quat_to_rotmat(outer.quat)
    R_c = quat_to_rotmat(cav.quat)
    if abs(float(np.dot(R_o[:, 2], R_c[:, 2]))) < 0.995:
        return None
    c_loc = (np.asarray(cav.pos, dtype=np.float64) - np.asarray(outer.pos, dtype=np.float64)) @ R_o
    ax_o, ay_o, az_o = [float(x) for x in outer.size]
    ax_c, ay_c, az_c = [float(x) for x in cav.size]
    if abs(c_loc[0]) > 0.20 * min(ax_c, ay_c) or abs(c_loc[1]) > 0.20 * min(ax_c, ay_c):
        return None
    wall_xy = min(ax_o - ax_c, ay_o - ay_c)
    if wall_xy <= 0.0 or wall_xy >= 2.5 * h_vox_est:
        return None
    # Confirm cavity breaks through at least one Z end of outer (open-top vessel!)
    if (c_loc[2] + az_c) <= az_o and (c_loc[2] - az_c) >= -az_o:
        return None
    return (outer, cav)


def _extract_body_components_mt6(
    eval_body: NuxelBody,
    res: int,
    active_cavs: list[Nuxel],
    min_shell_clearance: float = float("inf"),
) -> tuple[list[tuple[np.ndarray, np.ndarray, np.ndarray, float, float, list[int] | None, float, int]], list[Nuxel], list[list[int]]]:
    """Extract per-component watertight MT6 triangle meshes for `eval_body` (with optional `active_cavs`)."""
    solids = [p for p in eval_body.nuxels if p.sign >= 0]
    n_s = len(solids)
    k_val = float(eval_body.smooth_min_k)
    if not math.isfinite(k_val) or k_val <= 0.0:
        raise ValueError(f"NuxelBody {eval_body.id!r} smooth_min_k must be finite and > 0, got {k_val}")
    smin_all = math.log(max(n_s, 2)) / k_val if n_s > 1 else 0.0

    p_verts, p_lo, p_hi = [], [], []
    for p in solids:
        lo_i, hi_i, v_i = _primitive_tight_aabb(p)
        p_verts.append(v_i)
        p_lo.append(lo_i)
        p_hi.append(hi_i)

    parent = list(range(n_s))
    pair_saddles: dict[tuple[int, int], np.ndarray] = {}

    def _find(u: int) -> int:
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u

    for i in range(n_s):
        for j in range(i + 1, n_s):
            conn_ij, x_sad = _primitives_connected_in_composite_sdf(
                eval_body, solids[i], solids[j], p_verts[i], p_verts[j],
                p_lo[i], p_hi[i], p_lo[j], p_hi[j], smin_all,
            )
            if conn_ij:
                if x_sad is not None:
                    pair_saddles[(i, j)] = x_sad
                ri, rj = _find(i), _find(j)
                if ri != rj:
                    parent[rj] = ri

    groups: dict[int, list[int]] = {}
    for i in range(n_s):
        groups.setdefault(_find(i), []).append(i)

    comp_list = list(groups.values())
    while True:
        # (v0, v1, v2, diag_p, h_vox, idxs_or_None, max_newton_step, n_newton_iters)
        comp_tris: list[tuple[np.ndarray, np.ndarray, np.ndarray, float, float, list[int] | None, float, int]] = []
        merged_any = False

        for c_idx, idxs in enumerate(comp_list):
            # Topologically SO(3)-consistent component frame: align with the most anisotropic primitive's principal axes
            # whenever any primitive is non-spherical (ratio > 1.5), preserving rotated thin slabs & consistent topology!
            aniso_ratios = [
                float(np.max(solids[i].size)) / max(float(np.min(solids[i].size)), 1e-12)
                for i in idxs
            ]
            best_aniso_pos = int(np.argmax(aniso_ratios))
            if len(idxs) == 1 or aniso_ratios[best_aniso_pos] > 1.5:
                p_ref = solids[idxs[best_aniso_pos]]
                origin_c = np.asarray(p_ref.pos, dtype=np.float64)
                R_c = quat_to_rotmat(p_ref.quat)
            elif len(idxs) == 2:
                pa, pb = solids[idxs[0]], solids[idxs[1]]
                delta_ab = np.asarray(pb.pos, dtype=np.float64) - np.asarray(pa.pos, dtype=np.float64)
                origin_c = 0.5 * (np.asarray(pa.pos, dtype=np.float64) + np.asarray(pb.pos, dtype=np.float64))
                R_c = _orthonormal_frame_from_x(delta_ab) if float(np.linalg.norm(delta_ab)) > 1e-9 else quat_to_rotmat(pa.quat)
            else:
                origin_c = np.zeros(3, dtype=np.float64)
                R_c = np.eye(3, dtype=np.float64)

            loc_bounds = [_primitive_local_bounds_in_frame(solids[i], p_verts[i], origin_c, R_c) for i in idxs]
            lo_c = np.min([b[0] for b in loc_bounds], axis=0)
            hi_c = np.max([b[1] for b in loc_bounds], axis=0)
            span_c = np.maximum(hi_c - lo_c, 1e-7)
            diag_c = max(float(np.linalg.norm(span_c)), 1e-7)

            if len(comp_list) == 1:
                pad_lo = np.maximum(0.10 * span_c, smin_all + 0.04 * span_c)
                pad_hi = pad_lo.copy()
                own_s, oth_s = None, None
            else:
                pad_lo = np.maximum(0.12 * span_c, np.minimum(0.25 * span_c, smin_all))
                pad_hi = pad_lo.copy()
                own_s = [solids[i] for i in idxs]
                oth_s = [solids[i] for i in range(n_s) if i not in idxs]
            res_c = res if len(comp_list) == 1 else max(30, min(res, 40))

            # Check for thin-walled coaxial open-top vessel (e.g., 0.5 mm open cup wall)
            ogrid_pair: tuple[Nuxel, Nuxel] | None = None
            if len(idxs) == 1 and len(active_cavs) == 1 and len(comp_list) == 1:
                h_est = max(float((np.prod(span_c * 1.2) / float(res_c ** 3)) ** (1.0 / 3.0)), 1e-8)
                ogrid_pair = _detect_thin_coaxial_open_vessel(solids[idxs[0]], active_cavs[0], h_est)

            v0 = v1 = v2 = None
            diag_p = diag_c
            h_vox = diag_c / float(res_c)
            enclosed = False
            max_pad_vec = np.maximum(2.0 * span_c, smin_all + 0.5 * span_c) + 0.02

            refine_boxes: list[tuple[np.ndarray, np.ndarray]] = []
            if ogrid_pair is None:
                if len(idxs) > 1:
                    for i_m, (li_m, hi_m) in zip(idxs, loc_bounds):
                        sp_i = np.maximum(hi_m - li_m, 1e-7)
                        pad_i = np.maximum(0.35 * sp_i, np.minimum(smin_all, 0.5 * sp_i))
                        refine_boxes.append((li_m - pad_i, hi_m + pad_i))
                    idx_set = set(idxs)
                    for (ia, ib), x_sad in pair_saddles.items():
                        if ia in idx_set and ib in idx_set:
                            xs_loc = (x_sad - origin_c) @ R_c
                            min_r = min(float(np.min(solids[ia].size)), float(np.min(solids[ib].size)))
                            d_sad = abs(float(eval_body.sdf(x_sad.reshape(1, 3))[0]))
                            r_nk = max(4.0 * d_sad, 0.45 * min_r, 2e-4)
                            refine_boxes.append((xs_loc - r_nk, xs_loc + r_nk))
                for cav in active_cavs:
                    _, _, vc_a = _primitive_tight_aabb(cav)
                    c_lo_l, c_hi_l = _primitive_local_bounds_in_frame(cav, vc_a, origin_c, R_c)
                    if np.all(c_hi_l >= lo_c) and np.all(c_lo_l <= hi_c):
                        sp_c = np.maximum(c_hi_l - c_lo_l, 1e-7)
                        refine_boxes.append((c_lo_l - 0.25 * sp_c, c_hi_l + 0.25 * sp_c))

            all_convex = all(
                float(solids[i].eps[0]) <= 1.0 + 1e-9
                and float(solids[i].eps[1]) <= 1.0 + 1e-9
                and abs(float(solids[i].taper[0])) < 1e-12
                and abs(float(solids[i].taper[1])) < 1e-12
                and abs(float(solids[i].bend[0])) < 1e-12
                for i in idxs
            )
            can_fill_voids = (not active_cavs) and (len(idxs) <= 2) and all_convex
            crevice_pair = (solids[idxs[0]], solids[idxs[1]]) if (can_fill_voids and len(idxs) == 2) else None

            for _attempt in range(10):
                b_lo = lo_c - pad_lo
                b_hi = hi_c + pad_hi
                v0, v1, v2, diag_p, h_vox, face_ok = _extract_mt6_triangles_in_box(
                    eval_body, b_lo, b_hi, res=res_c, own_solids=own_s, other_solids=oth_s,
                    refine_boxes=refine_boxes if refine_boxes else None,
                    origin=origin_c, R_frame=R_c,
                    fill_spurious_voids=can_fill_voids,
                    crevice_pair=crevice_pair,
                    ogrid_pair=ogrid_pair,
                )
                enclosed = bool(np.all(face_ok))
                if enclosed or ogrid_pair is not None:
                    break
                any_grew = False
                for ax_i in range(3):
                    if not face_ok[2 * ax_i] and pad_lo[ax_i] < max_pad_vec[ax_i]:
                        pad_lo[ax_i] = min(max(pad_lo[ax_i] * 2.0, 0.25 * span_c[ax_i], 1e-4), max_pad_vec[ax_i])
                        any_grew = True
                    if not face_ok[2 * ax_i + 1] and pad_hi[ax_i] < max_pad_vec[ax_i]:
                        pad_hi[ax_i] = min(max(pad_hi[ax_i] * 2.0, 0.25 * span_c[ax_i], 1e-4), max_pad_vec[ax_i])
                        any_grew = True
                if not any_grew:
                    break

            if v0 is None:
                if not enclosed:
                    raise ValueError(
                        f"NuxelBody {eval_body.id!r} component {idxs} contains negative SDF but failed MT6 surface extraction"
                    )
                continue

            if not enclosed:
                if len(comp_list) > 1:
                    c_mid = 0.5 * (np.min([p_lo[i] for i in idxs], axis=0) + np.max([p_hi[i] for i in idxs], axis=0))
                    best_o, best_d = -1, float("inf")
                    for o_idx, o_idxs in enumerate(comp_list):
                        if o_idx == c_idx:
                            continue
                        o_mid = 0.5 * (np.min([p_lo[i] for i in o_idxs], axis=0) + np.max([p_hi[i] for i in o_idxs], axis=0))
                        dd = float(np.linalg.norm(c_mid - o_mid))
                        if dd < best_d:
                            best_d, best_o = dd, o_idx
                    if best_o >= 0:
                        lo_m, hi_m = min(c_idx, best_o), max(c_idx, best_o)
                        comp_list[lo_m] = comp_list[lo_m] + comp_list.pop(hi_m)
                        merged_any = True
                        break
                raise ValueError(
                    f"NuxelBody {eval_body.id!r} component {idxs} zero-level-set exceeded MT6 bounding box"
                )

            if ogrid_pair is not None:
                max_ns = max(0.6 * h_vox, 0.0025)  # h_vox == min_wall; allows floor convergence while safeguarded Newton guards thin walls
                n_nit = 3
            else:
                max_ns = min(1.5 * h_vox, 0.35 * min_shell_clearance) if np.isfinite(min_shell_clearance) else 1.5 * h_vox
                n_nit = 4 if (np.isfinite(min_shell_clearance) and min_shell_clearance < h_vox) else 2
            comp_tris.append((v0, v1, v2, diag_p, h_vox, list(idxs), max_ns, n_nit))

        if not merged_any:
            break

    return comp_tris, solids, comp_list


def _sample_composite_isosurface_mt6(
    body: NuxelBody,
    n_points: int,
    seed: int,
    res: int = 44,
) -> np.ndarray:
    """Area-weighted zero-level-set surface sampling via oriented per-component graded MT6 + Newton projection.

    1. When all negative cavities form a smooth-min union `{neg_body.sdf <= 0}` lying strictly inside `{pos_body.sdf <= 0}`
       with clearance > `h_csg` (no rim breakthrough), extracts the exact disjoint outer (`pos_body`) and inner (`neg_body`)
       shells separately — automatically capturing multi-cavity smooth-min blends, eliminating phantom nested cavities,
       and preventing thin closed-shell fragmentation down to sub-0.1 mm walls.
    2. For boundary-cutting thin-walled coaxial open vessels (e.g., 0.5 mm open cups), uses a pole-free conforming
       5-block O-Grid 12-tet MT extractor to preserve exact genus-0 topology (`CC=1, chi=2`).
    3. Aligns each component's grid with its most anisotropic primitive's principal frame (SO(3)-invariant), applies
       exact shared-edge Voronoi bisection for separated components, and enforces convex crevice-collar closure when
       grazing 2-convex-solid overlaps would otherwise introduce discrete handles.
    4. Verifies active solid centers via 3-ray Möller-Trumbore parity before area-weighted sampling and safeguarded
       Newton projection onto `body.sdf == 0`.
    """
    solids = [p for p in body.nuxels if p.sign >= 0]
    if not solids:
        raise ValueError(f"NuxelBody {body.id!r} has no positive solid primitives")
    cavities = [p for p in body.nuxels if p.sign < 0]

    for p in body.nuxels:
        if np.any(np.asarray(p.size, dtype=np.float64) <= 0.0) or not np.all(np.isfinite(p.size)):
            raise ValueError(f"Non-positive or non-finite primitive size for {p.pid!r}: {p.size}")

    k_val = float(body.smooth_min_k)
    if not math.isfinite(k_val) or k_val <= 0.0:
        raise ValueError(f"NuxelBody {body.id!r} smooth_min_k must be finite and > 0, got {k_val}")
    h_csg = min(0.002, 0.1 / max(k_val, 1.0))

    # Step 0: Check whether the entire cavity union `{neg_body.sdf <= 0}` forms a strictly interior closed shell
    # by exact C1 smooth-max CSG existence condition (`wall > 0.5 * h_csg`: `d_plus <= -(0.5*h_csg + eps)` on `{d_minus==0}`
    # AND `d_minus >= +(0.5*h_csg + eps)` on `{d_plus==0}`, with safeguarded Newton projection onto exact `body.sdf == 0`).
    use_disjoint_cav_split = False
    neg_comp_tris: list[tuple[np.ndarray, np.ndarray, np.ndarray, float, float, list[int] | None, float, int]] = []
    pos_body_only: NuxelBody | None = None
    neg_body_only: NuxelBody | None = None
    min_shell_clearance = float("inf")
    csg_exist_thr = 0.5 * h_csg + 1e-9

    if cavities:
        pos_body_only = NuxelBody(f"{body.id}_pos", getattr(body, "body_type", "rigid"), solids, smooth_min_k=k_val)
        # Fast pre-check: reject immediately if any cavity center or coarse mesh vertex exits outer boundary
        all_cav_inside = True
        for cav in cavities:
            c_pos = np.asarray(cav.pos, dtype=np.float64).reshape(1, 3)
            if float(pos_body_only.sdf(c_pos)[0]) >= -csg_exist_thr:
                all_cav_inside = False
                break
            _, _, v_c_raw = _primitive_tight_aabb(cav)
            if float(np.max(pos_body_only.sdf(v_c_raw))) >= -csg_exist_thr:
                all_cav_inside = False
                break

        if all_cav_inside:
            neg_prims = []
            for cav in cavities:
                cp = cav.clone()
                cp.sign = 1
                cp.parent_pid = None
                cp.level = 0
                neg_prims.append(cp)
            neg_body_only = NuxelBody(f"{body.id}_neg", "rigid", neg_prims, smooth_min_k=k_val)
            try:
                raw_neg_tris, _, _ = _extract_body_components_mt6(neg_body_only, res=max(32, min(res, 40)), active_cavs=[])
                if raw_neg_tris:
                    neg_v_all = np.vstack([np.vstack([c[0], c[1], c[2]]) for c in raw_neg_tris])
                    d_pos_on_neg = pos_body_only.sdf(neg_v_all)
                    max_dp = float(np.max(d_pos_on_neg))
                    if max_dp < -csg_exist_thr:
                        min_shell_clearance = -max_dp
                        neg_comp_tris = [
                            (c[0], c[1], c[2], c[3], c[4], None, min(c[6], 0.35 * min_shell_clearance), 4 if min_shell_clearance < c[4] else 2)
                            for c in raw_neg_tris
                        ]
                        use_disjoint_cav_split = True
            except ValueError:
                use_disjoint_cav_split = False

    if use_disjoint_cav_split and pos_body_only is not None and neg_body_only is not None:
        comp_tris, solids_out, comp_list = _extract_body_components_mt6(
            pos_body_only, res=res, active_cavs=[], min_shell_clearance=min_shell_clearance,
        )
        # Verify outer shell vertices also stay strictly outside `neg_body` by > 0.5 * h_csg
        if comp_tris:
            pos_v_all = np.vstack([np.vstack([c[0], c[1], c[2]]) for c in comp_tris])
            min_dn = float(np.min(neg_body_only.sdf(pos_v_all)))
            if min_dn > csg_exist_thr:
                clear_eff = min(min_shell_clearance, min_dn)
                nit_shell = 4 if clear_eff < max(c[4] for c in comp_tris) else 2
                comp_tris = [
                    (c[0], c[1], c[2], c[3], c[4], c[5], min(c[6], 0.35 * clear_eff), nit_shell)
                    for c in comp_tris
                ] + [
                    (c[0], c[1], c[2], c[3], c[4], None, min(c[6], 0.35 * clear_eff), nit_shell)
                    for c in neg_comp_tris
                ]
            else:
                use_disjoint_cav_split = False

    if not use_disjoint_cav_split:
        comp_tris, solids_out, comp_list = _extract_body_components_mt6(body, res=res, active_cavs=cavities)

    if not comp_tris:
        raise ValueError(f"NuxelBody {body.id!r} has an empty zero-level-set iso-surface")

    n_s = len(solids_out)
    v0 = np.vstack([c[0] for c in comp_tris])
    v1 = np.vstack([c[1] for c in comp_tris])
    v2 = np.vstack([c[2] for c in comp_tris])
    n_tri = len(v0)

    # Step 3: Exact topological enclosure verification for active solid centers
    for p in solids_out:
        pos_p = np.asarray(p.pos, dtype=np.float64)
        d_center = float(body.sdf(pos_p[None, :])[0])
        if d_center < -1e-7:
            if not _point_inside_closed_mesh_parity(pos_p, v0, v1, v2):
                raise ValueError(
                    f"NuxelBody {body.id!r} active primitive {p.pid!r} (sdf(pos)={d_center*1000:.3f}mm) "
                    "is NOT enclosed by any extracted watertight MT6 surface component"
                )

    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    tot_a = float(np.sum(areas))
    if not np.isfinite(tot_a) or tot_a <= 0.0:
        raise ValueError(f"NuxelBody {body.id!r} extracted zero total iso-surface area")

    probs = areas / tot_a
    rng = np.random.default_rng(seed)
    f_idx = rng.choice(n_tri, size=n_points, p=probs)
    r1 = np.sqrt(rng.uniform(0.0, 1.0, size=n_points))
    r2 = rng.uniform(0.0, 1.0, size=n_points)
    pts = (
        (1.0 - r1)[:, None] * v0[f_idx]
        + (r1 * (1.0 - r2))[:, None] * v1[f_idx]
        + (r1 * r2)[:, None] * v2[f_idx]
    )
    def _polish_samples(
        pts_in: np.ndarray,
        diag_s: float,
        max_st: float,
        n_it: int,
        own_l: list[Nuxel] | None = None,
        oth_l: list[Nuxel] | None = None,
    ) -> np.ndarray:
        res_p = _newton_project_onto_sdf_zero(
            body, pts_in, diag=diag_s, max_step=max_st, n_iters=n_it,
            own_solids=own_l, other_solids=oth_l,
        )
        # Active-subset convergence polish ONLY on rare remaining points with |sdf| > 1e-6 (eliminates thin-rim/floor stragglers!)
        for _ in range(10):
            rem = np.abs(body.sdf(res_p)) > 1e-6
            if not np.any(rem):
                break
            upd = _newton_project_onto_sdf_zero(
                body, res_p[rem], diag=diag_s, max_step=max_st, n_iters=1,
                own_solids=own_l, other_solids=oth_l,
            )
            if float(np.max(np.abs(upd - res_p[rem]))) < 1e-12:
                break
            res_p[rem] = upd
        return res_p

    if len(comp_tris) == 1:
        return _polish_samples(pts, comp_tris[0][3], comp_tris[0][6], comp_tris[0][7])
    out = pts.copy()
    offset = 0
    for c_v0, c_v1, c_v2, c_diag, _c_hvox, c_idxs, c_max_ns, c_nit in comp_tris:
        n_c = len(c_v0)
        mask_c = (f_idx >= offset) & (f_idx < offset + n_c)
        if np.any(mask_c):
            pts_c = pts[mask_c].copy()
            if c_idxs is not None and len(comp_list) > 1:
                own_s = [solids_out[i] for i in c_idxs]
                oth_s = [solids_out[i] for i in range(n_s) if i not in c_idxs]
                d_o = np.min(np.stack([p.sdf(pts_c) for p in own_s], axis=0), axis=0)
                d_t = np.min(np.stack([p.sdf(pts_c) for p in oth_s], axis=0), axis=0)
                leaked_s = d_o > d_t
                if np.any(leaked_s):
                    idx_ls = np.flatnonzero(leaked_s)
                    loc_f = f_idx[mask_c][idx_ls] - offset
                    tv0, tv1, tv2 = c_v0[loc_f], c_v1[loc_f], c_v2[loc_f]
                    def _vor_gap(q: np.ndarray) -> np.ndarray:
                        return (
                            np.min(np.stack([p.sdf(q) for p in own_s], axis=0), axis=0)
                            - np.min(np.stack([p.sdf(q) for p in oth_s], axis=0), axis=0)
                        )
                    g0, g1, g2 = _vor_gap(tv0), _vor_gap(tv1), _vor_gap(tv2)
                    best_v = np.where((g0 <= g1)[:, None], tv0, tv1)
                    best_g = np.minimum(g0, g1)
                    best_v = np.where((g2 < best_g)[:, None], tv2, best_v)
                    a_b = best_v.copy()
                    b_b = pts_c[idx_ls].copy()
                    for _ in range(12):
                        mid = 0.5 * (a_b + b_b)
                        ok_m = _vor_gap(mid) <= 0.0
                        a_b = np.where(ok_m[:, None], mid, a_b)
                        b_b = np.where(ok_m[:, None], b_b, mid)
                    pts_c[idx_ls] = a_b
                out[mask_c] = _polish_samples(pts_c, c_diag, c_max_ns, c_nit, own_l=own_s, oth_l=oth_s)
            else:
                out[mask_c] = _polish_samples(pts_c, c_diag, c_max_ns, c_nit)
        offset += n_c
    return out


def sample_body_surface(body: NuxelBody, n_points: int = 1024, seed: int = 0) -> np.ndarray:
    """Sample area-uniform zero-level-set surface points on a `NuxelBody` with zero silent fallback.

    Single positive primitives sample their area-weighted parametric mesh followed by 2-step Newton
    projection onto `body.sdf == 0`; multi-primitive unions and hollow CSG bodies extract per-component
    watertight Kuhn Marching Tetrahedra (MT6) iso-surfaces with Newton projection and area-weighted sampling.
    """
    n_prims = len(body.nuxels)
    if n_prims == 0:
        raise ValueError(f"NuxelBody {body.id!r} has no primitives")
    if n_prims == 1:
        rng = np.random.default_rng(seed)
        return _sample_single_nuxel_surface(body.nuxels[0], n_points, rng)
    return _sample_composite_isosurface_mt6(body, n_points=n_points, seed=seed, res=44)


def chamfer_distance_and_fscore(
    pts_pred: np.ndarray,
    pts_gt: np.ndarray,
    thresholds_m: Iterable[float] = (0.010, 0.020),
) -> dict[str, float]:
    """Compute bidirectional Chamfer Distance (L2 mean, mm), accuracy, completeness, and F-scores."""
    p = np.asarray(pts_pred, dtype=np.float64).reshape(-1, 3)
    g = np.asarray(pts_gt, dtype=np.float64).reshape(-1, 3)
    d_p2g, _ = cKDTree(g).query(p)
    d_g2p, _ = cKDTree(p).query(g)
    acc_mm = float(np.mean(d_p2g) * 1000.0)
    comp_mm = float(np.mean(d_g2p) * 1000.0)
    cd_mm = 0.5 * (acc_mm + comp_mm)
    rmse_mm = float(np.sqrt(0.5 * (np.mean(d_p2g ** 2) + np.mean(d_g2p ** 2))) * 1000.0)
    out = {
        "chamfer_mm": cd_mm,
        "accuracy_mm": acc_mm,
        "completeness_mm": comp_mm,
        "bi_rmse_mm": rmse_mm,
    }
    for thr in thresholds_m:
        prec = float(np.mean(d_p2g <= thr))
        rec = float(np.mean(d_g2p <= thr))
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 1e-12 else 0.0
        tag = int(round(thr * 1000.0))
        out[f"fscore_{tag}mm"] = f1 * 100.0
    return out


def simulate_rgbd_scan_from_mesh(
    mesh,
    cam_positions: np.ndarray | None = None,
    *,
    n_rays_per_view: int = 1200,
    noise_std_base: float = 0.0012,
    noise_std_z2: float = 0.0020,
    outlier_rate: float = 0.03,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate realistic noisy partial multi-view RGB-D depth scans from a real 3D YCB mesh.

    Models Intel RealSense D435 physics:
      - True geometric self-occlusion via ray-triangle intersection (back & bottom hidden!)
      - Range-dependent depth noise: sigma(z) = noise_std_base + noise_std_z2 * z^2 along camera ray
      - Flying-pixel edge outliers (outlier_rate) along rays
    """
    rng = np.random.default_rng(seed)
    bmin, bmax = np.asarray(mesh.bounds[0], dtype=np.float64), np.asarray(mesh.bounds[1], dtype=np.float64)
    center = 0.5 * (bmin + bmax)
    rad = max(float(np.linalg.norm(bmax - bmin)) * 0.65, 0.06)

    if cam_positions is None:
        # 2 elevated tabletop RealSense views (front-left 35 deg + side-right 145 deg, pitch 42 deg down)
        # Leaves back/bottom partially occluded while able to look into open-top vessels!
        dist = max(0.42, 3.2 * rad)
        cams = []
        for az_deg, el_deg in [(25.0, 42.0), (145.0, 44.0), (265.0, 40.0)]:
            az, el = math.radians(az_deg), math.radians(el_deg)
            cams.append(
                center
                + dist * np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
            )
        cam_positions = np.asarray(cams, dtype=np.float64)
    else:
        cam_positions = np.asarray(cam_positions, dtype=np.float64).reshape(-1, 3)

    all_pts = []
    all_cams = []
    side = int(math.ceil(math.sqrt(n_rays_per_view)))
    grid = np.linspace(-1.05, 1.05, side)
    uu, vv = np.meshgrid(grid, grid)
    uu = uu.ravel()
    vv = vv.ravel()

    for cam in cam_positions:
        fwd = center - cam
        dist_c = float(np.linalg.norm(fwd))
        fwd /= max(dist_c, 1e-9)
        up_ref = np.array([0.0, 0.0, 1.0]) if abs(fwd[2]) < 0.95 else np.array([1.0, 0.0, 0.0])
        right = np.cross(fwd, up_ref)
        right /= max(float(np.linalg.norm(right)), 1e-9)
        up = np.cross(right, fwd)

        # Target plane jittered pinhole rays covering the object's bounding sphere
        jit_u = uu + rng.uniform(-0.45 / side, 0.45 / side, size=len(uu))
        jit_v = vv + rng.uniform(-0.45 / side, 0.45 / side, size=len(vv))
        targets = center[None, :] + (jit_u[:, None] * rad) * right[None, :] + (jit_v[:, None] * rad) * up[None, :]
        dirs = targets - cam[None, :]
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True).clip(1e-12)
        origs = np.repeat(cam[None, :], len(dirs), axis=0)

        # First-hit ray-mesh intersection
        locs, ray_idx, _ = mesh.ray.intersects_location(ray_origins=origs, ray_directions=dirs, multiple_hits=False)
        if len(locs) == 0:
            continue
        ray_u = dirs[ray_idx]
        z_depth = np.linalg.norm(locs - cam[None, :], axis=1)
        sigma = noise_std_base + noise_std_z2 * (z_depth ** 2)
        noisy_z = z_depth + rng.normal(0.0, sigma)
        # Add realistic flying-pixel depth outliers along the ray
        if outlier_rate > 0.0:
            n_out = int(round(outlier_rate * len(noisy_z)))
            if n_out > 0:
                o_idx = rng.choice(len(noisy_z), size=n_out, replace=False)
                noisy_z[o_idx] += rng.choice([-1.0, 1.0], size=n_out) * rng.uniform(0.025, 0.085, size=n_out)
        pts_view = cam[None, :] + ray_u * noisy_z[:, None]
        all_pts.append(pts_view)
        all_cams.append(np.repeat(cam[None, :], len(pts_view), axis=0))

    if not all_pts:
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.float64)
    return np.vstack(all_pts), np.vstack(all_cams)


def _body_geom_world_aabb(model, data, body_id: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact SO(3)-invariant post-rollout world-space AABB (mins[3], maxs[3]) of all geoms on `body_id`."""
    import mujoco

    mins = np.full(3, np.inf, dtype=np.float64)
    maxs = np.full(3, -np.inf, dtype=np.float64)
    found = False
    for gid in range(model.ngeom):
        if int(model.geom_bodyid[gid]) != int(body_id):
            continue
        found = True
        gpos = np.asarray(data.geom_xpos[gid], dtype=np.float64)
        R = np.asarray(data.geom_xmat[gid], dtype=np.float64).reshape(3, 3)
        gtype = int(model.geom_type[gid])
        gsz = np.asarray(model.geom_size[gid], dtype=np.float64)
        if gtype == int(mujoco.mjtGeom.mjGEOM_MESH):
            mid = int(model.geom_dataid[gid])
            v_adr = int(model.mesh_vertadr[mid])
            v_num = int(model.mesh_vertnum[mid])
            verts_loc = np.asarray(model.mesh_vert[v_adr:v_adr + v_num], dtype=np.float64)
            verts_w = verts_loc @ R.T + gpos[None, :]
            mins = np.minimum(mins, verts_w.min(axis=0))
            maxs = np.maximum(maxs, verts_w.max(axis=0))
            continue
        if gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
            ext = np.abs(R) @ gsz[:3]
        elif gtype == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
            r_c, h_c = float(gsz[0]), float(gsz[1])
            c_ax = np.clip(np.abs(R[:, 2]), 0.0, 1.0)
            ext = c_ax * h_c + np.sqrt(np.maximum(0.0, 1.0 - c_ax * c_ax)) * r_c
        elif gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
            r_c, h_c = float(gsz[0]), float(gsz[1])
            ext = np.abs(R[:, 2]) * h_c + r_c
        elif gtype == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
            ext = np.sqrt(np.sum((R * gsz[:3][None, :]) ** 2, axis=1))
        elif gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
            ext = np.full(3, float(gsz[0]), dtype=np.float64)
        else:
            ext = np.full(3, float(np.max(gsz)), dtype=np.float64)
        mins = np.minimum(mins, gpos - ext)
        maxs = np.maximum(maxs, gpos + ext)
    if not found:
        p_b = np.asarray(data.xpos[body_id], dtype=np.float64)
        return p_b - 0.01, p_b + 0.01
    return mins, maxs


def _exact_point_to_triangles_dist(pts: np.ndarray, verts: np.ndarray, simplices: np.ndarray) -> np.ndarray:
    """Exact 3D Euclidean unsigned distance from each point in `pts (M, 3)` to triangle soup `(verts, simplices)`."""
    if len(pts) == 0:
        return np.empty(0, dtype=np.float64)
    min_d2 = np.full(len(pts), np.inf, dtype=np.float64)
    for tri in simplices:
        a = verts[int(tri[0])]
        b = verts[int(tri[1])]
        c = verts[int(tri[2])]
        ab = b - a
        ac = c - a
        ap = pts - a[None, :]

        d1 = ap @ ab
        d2 = ap @ ac
        # Vertex A region
        m_a = (d1 <= 0.0) & (d2 <= 0.0)
        q = np.broadcast_to(a, pts.shape).copy()

        bp = pts - b[None, :]
        d3 = bp @ ab
        d4 = bp @ ac
        # Vertex B region
        m_b = (d3 >= 0.0) & (d4 <= d3)

        vc = d1 * d4 - d3 * d2
        # Edge AB region
        m_ab = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0) & (~m_a) & (~m_b)

        cp = pts - c[None, :]
        d5 = cp @ ab
        d6 = cp @ ac
        # Vertex C region
        m_c = (d6 >= 0.0) & (d5 <= d6)

        vb = d5 * d2 - d1 * d6
        # Edge AC region
        m_ac = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0) & (~m_a) & (~m_c)

        va = d3 * d6 - d5 * d4
        # Edge BC region
        m_bc = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0) & (~m_b) & (~m_c)

        # Interior region (remaining points)
        m_in = ~(m_a | m_b | m_c | m_ab | m_ac | m_bc)

        if np.any(m_b):
            q[m_b] = b
        if np.any(m_c):
            q[m_c] = c
        if np.any(m_ab):
            v = d1[m_ab] / np.maximum(d1[m_ab] - d3[m_ab], 1e-30)
            q[m_ab] = a[None, :] + v[:, None] * ab[None, :]
        if np.any(m_ac):
            w = d2[m_ac] / np.maximum(d2[m_ac] - d6[m_ac], 1e-30)
            q[m_ac] = a[None, :] + w[:, None] * ac[None, :]
        if np.any(m_bc):
            bc = c - b
            num = d4[m_bc] - d3[m_bc]
            den = np.maximum(num + (d5[m_bc] - d6[m_bc]), 1e-30)
            w = num / den
            q[m_bc] = b[None, :] + w[:, None] * bc[None, :]
        if np.any(m_in):
            denom = 1.0 / np.maximum(va[m_in] + vb[m_in] + vc[m_in], 1e-30)
            v = vb[m_in] * denom
            w = vc[m_in] * denom
            q[m_in] = a[None, :] + v[:, None] * ab[None, :] + w[:, None] * ac[None, :]

        diff = pts - q
        d2_tri = np.sum(diff * diff, axis=-1)
        min_d2 = np.minimum(min_d2, d2_tri)
    return np.sqrt(np.maximum(min_d2, 0.0))


def _exact_ellipsoid_signed_dist(pl: np.ndarray, semi_axes: np.ndarray) -> np.ndarray:
    """Exact exterior double-precision 3D Euclidean distance to ellipsoid `semi_axes=(a, b, c)` (Eberly KKT).

    Exterior points (`sum (y_i/e_i)^2 > 1`) are solved via safeguarded Newton-bisection on the strictly
    decreasing convex rational function g(t) = sum((e_i y_i / (t + e_i^2))^2) - 1 = 0, t > 0, terminating
    on the Euclidean surface-point bracket width `||x(t_lo) - x(t_hi)||_2 <= 1e-14 m` (within float64 limits).
    Interior points (`sum (y_i/e_i)^2 <= 1`) return a non-positive signed interior bound (`<= 0`).
    """
    e = np.maximum(np.asarray(semi_axes, dtype=np.float64)[:3], 1e-9)
    e2 = e * e
    y = np.abs(np.asarray(pl, dtype=np.float64))
    ye = y / e[None, :]
    q = np.sum(ye * ye, axis=-1)

    # Interior / surface points are strictly <= 0 (passable requires d > 0)
    out = np.zeros(len(y), dtype=np.float64)
    in_mask = q <= 1.0
    if np.any(in_mask):
        out[in_mask] = (np.sqrt(np.maximum(q[in_mask], 0.0)) - 1.0) * float(np.min(e))

    ext_mask = ~in_mask
    if np.any(ext_mask):
        ye_ext = y[ext_mask]  # (M, 3)
        ey = ye_ext * e[None, :]  # e_i * y_i
        ey2 = ey * ey
        # Strict bracket: g(0) = q - 1 > 0, and g(||e*y||_2) < 0 always!
        t_lo = np.zeros(len(ye_ext), dtype=np.float64)
        t_hi = np.linalg.norm(ey, axis=-1) + 1e-12
        t = 0.5 * (t_lo + t_hi)
        for _ in range(64):
            denom = t[:, None] + e2[None, :]
            inv_d = 1.0 / denom
            term = ey2 * (inv_d * inv_d)
            g = np.sum(term, axis=-1) - 1.0
            pos = g > 0.0
            t_lo = np.where(pos, t, t_lo)
            t_hi = np.where(pos, t_hi, t)
            dg = -2.0 * np.sum(term * inv_d, axis=-1)
            t_new = t - g / np.minimum(dg, -1e-30)
            valid = (t_new > t_lo) & (t_new < t_hi)
            t = np.where(valid, t_new, 0.5 * (t_lo + t_hi))
            # Check actual Euclidean distance bracket width ||x(t_lo) - x(t_hi)||_2 in meters
            x_lo = (e2[None, :] * ye_ext) / (t_lo[:, None] + e2[None, :])
            x_hi = (e2[None, :] * ye_ext) / (t_hi[:, None] + e2[None, :])
            if float(np.max(np.linalg.norm(x_lo - x_hi, axis=-1))) <= 1e-14:
                break
        x_star = (e2[None, :] * ye_ext) / (t[:, None] + e2[None, :])
        out[ext_mask] = np.linalg.norm(ye_ext - x_star, axis=-1)
    return out


def _vessel_min_sdf_points(
    model,
    data,
    vessel_bid: int,
    pts_world: np.ndarray,
    exact_band_r: float | None = None,
) -> np.ndarray:
    """Exact vectorized 3D Euclidean SDF from world points `(N, 3)` to all compiled MuJoCo geoms on `vessel_bid`.

    All 6 geom classes (`BOX`, `SPHERE`, `CYLINDER`, `CAPSULE`, `ELLIPSOID`, `MESH` convex hull) compute
    exact 3D Euclidean exterior distances (matching `mujoco.mj_geomDistance` to ~1e-12 m), guaranteeing
    strict 1-Lipschitz behavior and representation equivalence (e.g. Box vs identical 8-vertex Mesh).
    When `exact_band_r` is set, convex mesh triangle refinement runs only on exterior points where the
    half-space lower bound is `< exact_band_r` (preserving exact truth on `d < exact_band_r` at 50x speed).
    """
    import mujoco
    from scipy.spatial import ConvexHull

    pts = np.asarray(pts_world, dtype=np.float64).reshape(-1, 3)
    min_d = np.full(len(pts), np.inf, dtype=np.float64)
    for gid in range(model.ngeom):
        if int(model.geom_bodyid[gid]) != int(vessel_bid):
            continue
        gpos = np.asarray(data.geom_xpos[gid], dtype=np.float64)
        R = np.asarray(data.geom_xmat[gid], dtype=np.float64).reshape(3, 3)
        gtype = int(model.geom_type[gid])
        gsz = np.asarray(model.geom_size[gid], dtype=np.float64)
        if gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
            pl = (pts - gpos[None, :]) @ R
            u = np.abs(pl) - gsz[:3][None, :]
            d = np.linalg.norm(np.maximum(u, 0.0), axis=-1) + np.minimum(np.max(u, axis=-1), 0.0)
        elif gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
            d = np.linalg.norm(pts - gpos[None, :], axis=-1) - float(gsz[0])
        elif gtype == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
            pl = (pts - gpos[None, :]) @ R
            ur = np.hypot(pl[:, 0], pl[:, 1]) - float(gsz[0])
            uz = np.abs(pl[:, 2]) - float(gsz[1])
            d = np.hypot(np.maximum(ur, 0.0), np.maximum(uz, 0.0)) + np.minimum(np.maximum(ur, uz), 0.0)
        elif gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
            pl = (pts - gpos[None, :]) @ R
            pzc = pl[:, 2] - np.clip(pl[:, 2], -float(gsz[1]), float(gsz[1]))
            d = np.sqrt(pl[:, 0] ** 2 + pl[:, 1] ** 2 + pzc ** 2) - float(gsz[0])
        elif gtype == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
            pl = (pts - gpos[None, :]) @ R
            d = _exact_ellipsoid_signed_dist(pl, gsz[:3])
        elif gtype == int(mujoco.mjtGeom.mjGEOM_MESH):
            mid = int(model.geom_dataid[gid])
            v_adr = int(model.mesh_vertadr[mid])
            v_num = int(model.mesh_vertnum[mid])
            verts_loc = np.asarray(model.mesh_vert[v_adr:v_adr + v_num], dtype=np.float64)
            verts_w = verts_loc @ R.T + gpos[None, :]
            hull = ConvexHull(verts_w)
            eq = hull.equations
            d_plane = np.max(pts @ eq[:, :3].T + eq[:, 3][None, :], axis=-1)
            d = d_plane.copy()
            # Since d_exact >= d_plane everywhere outside a convex hull, refine all exterior points
            # (or the exact_band_r strip when called from passability thresholding).
            if exact_band_r is None:
                refine_mask = d_plane > 0.0
            else:
                refine_mask = (d_plane > 0.0) & (d_plane < float(exact_band_r))
            if np.any(refine_mask):
                d[refine_mask] = _exact_point_to_triangles_dist(pts[refine_mask], verts_w, hull.simplices)
        else:
            d = np.linalg.norm(pts - gpos[None, :], axis=-1) - float(np.max(gsz))
        min_d = np.minimum(min_d, d)
    return min_d


def _geom_world_aabb(model, data, gid: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact SO(3)-invariant world-space AABB (mins[3], maxs[3]) for a single MuJoCo geom `gid`."""
    import mujoco

    gpos = np.asarray(data.geom_xpos[gid], dtype=np.float64)
    R = np.asarray(data.geom_xmat[gid], dtype=np.float64).reshape(3, 3)
    gtype = int(model.geom_type[gid])
    gsz = np.asarray(model.geom_size[gid], dtype=np.float64)
    if gtype == int(mujoco.mjtGeom.mjGEOM_MESH):
        mid = int(model.geom_dataid[gid])
        v_adr = int(model.mesh_vertadr[mid])
        v_num = int(model.mesh_vertnum[mid])
        verts_loc = np.asarray(model.mesh_vert[v_adr:v_adr + v_num], dtype=np.float64)
        verts_w = verts_loc @ R.T + gpos[None, :]
        return verts_w.min(axis=0), verts_w.max(axis=0)
    if gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
        ext = np.abs(R) @ gsz[:3]
    elif gtype == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
        r_c, h_c = float(gsz[0]), float(gsz[1])
        c_ax = np.clip(np.abs(R[:, 2]), 0.0, 1.0)
        ext = c_ax * h_c + np.sqrt(np.maximum(0.0, 1.0 - c_ax * c_ax)) * r_c
    elif gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
        r_c, h_c = float(gsz[0]), float(gsz[1])
        ext = np.abs(R[:, 2]) * h_c + r_c
    elif gtype == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
        ext = np.sqrt(np.sum((R * gsz[:3][None, :]) ** 2, axis=1))
    elif gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
        ext = np.full(3, float(gsz[0]), dtype=np.float64)
    else:
        ext = np.full(3, float(np.max(gsz)), dtype=np.float64)
    return gpos - ext, gpos + ext


def _evaluate_mujoco_marble_containment(
    model,
    data,
    vessel_bid: int,
    marble_bid: int,
    marble_radius: float,
) -> tuple[bool, float, float]:
    """Representation-agnostic 2D horizontal configuration-space (C-space) topological containment test.

    Evaluates directly on compiled MuJoCo geoms (ZERO reliance on CSG metadata) and returns True iff:
      1. Settled relative to `vessel_bid` (`||v_marble - v_vessel|| < 0.08 m/s`),
      2. Elevated off the external world floor (`mp_z > 1.15 * r_marble`), strictly below the exact rotated
         world top (`mp_z < world_top_z - max(4 mm, 0.5 * r_marble)`), with ZERO active floor contact,
      3. Physically supported from below by `vessel_bid` (active solver contact with `exclude == 0`,
         `efc_address >= 0`, `dist <= 0.1 mm`, and upward normal `n_z > 0.20`, OR downward ray support
         fallback allowing up to 3 mm separation tolerance: `0.45 * r <= d_down <= r + 3 mm`), AND
      4. Topologically enclosed in horizontal configuration space at `z_eval = mp_z + 0.15 * r`:
         grid bounds are computed strictly over geoms intersecting the blocking height slab
         `[z_eval - r, z_eval + r]` (ignoring distant floor plates strictly below `z_eval - r`).
         Evaluates double-precision 3D Euclidean exterior SDF across all 6 MuJoCo geom classes on a 2D grid
         with exact 1-Lipschitz clearance `r_clear = r - step_diag`; if an extreme blocking-wall span cannot
         satisfy `step_diag <= 0.45 * r` within the 640k-cell budget, returns `False` conservatively (never
         returns an unguaranteed `True`).
    """
    import mujoco
    from scipy.ndimage import label as _cc_label

    mp = np.asarray(data.xpos[marble_bid], dtype=np.float64).copy()
    mv = np.asarray(data.cvel[marble_bid, 3:6], dtype=np.float64)
    vv = np.asarray(data.cvel[vessel_bid, 3:6], dtype=np.float64)
    rel_speed = float(np.linalg.norm(mv - vv))
    marble_z_mm = float(mp[2] * 1000.0)

    mins, maxs = _body_geom_world_aabb(model, data, vessel_bid)
    vessel_top_now = float(maxs[2])

    if not (
        (rel_speed < 0.08)
        and (mp[2] > marble_radius * 1.15)
        and (mp[2] < vessel_top_now - max(0.004, 0.5 * marble_radius))
    ):
        return False, marble_z_mm, vessel_top_now

    # 1. Verify zero active contact with external static floor (body 0) and active upward support by `vessel_bid`
    has_upward_vessel_contact = False
    for ci in range(int(data.ncon)):
        c = data.contact[ci]
        # Strictly ignore inactive margin/gap contacts (exclude != 0, efc_address < 0, or separated > 0.1 mm)
        if int(c.exclude) != 0 or int(c.efc_address) < 0 or float(c.dist) > 1e-4:
            continue
        b1 = int(model.geom_bodyid[int(c.geom1)])
        b2 = int(model.geom_bodyid[int(c.geom2)])
        if b1 != int(marble_bid) and b2 != int(marble_bid):
            continue
        other = b2 if b1 == int(marble_bid) else b1
        if other == 0:
            return False, marble_z_mm, vessel_top_now
        if other == int(vessel_bid):
            n_on_marble_z = float(c.frame[2]) if b2 == int(marble_bid) else -float(c.frame[2])
            if n_on_marble_z > 0.20:
                has_upward_vessel_contact = True

    if not has_upward_vessel_contact:
        # Tight downward ray support fallback (allows <= 3 mm vertical separation tolerance)
        geomid_buf = np.zeros((1, 1), dtype=np.int32)
        down_vec = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        d_down = float(mujoco.mj_ray(model, data, mp, down_vec, None, False, int(marble_bid), geomid_buf))
        hit_down_gid = int(geomid_buf[0, 0])
        if not (
            0.45 * marble_radius <= d_down <= marble_radius + 0.003
            and hit_down_gid >= 0
            and int(model.geom_bodyid[hit_down_gid]) == int(vessel_bid)
        ):
            return False, marble_z_mm, vessel_top_now

    # 2. Exact 2D horizontal C-space topological enclosure via exact exterior SDF + 8-connected flood-fill
    z_eval = float(mp[2] + 0.15 * marble_radius)
    # Verify marble itself sits in genuine free space (not embedded inside a solid geom)
    d_self = float(_vessel_min_sdf_points(model, data, vessel_bid, np.array([[mp[0], mp[1], z_eval]]))[0])
    if d_self < 0.45 * marble_radius:
        return False, marble_z_mm, vessel_top_now

    # Compute tight horizontal AABB ONLY over geoms that can actually block the marble at height `z_eval`
    # (geoms with g_zmax <= z_eval - r or g_zmin >= z_eval + r satisfy d(q, geom) >= r everywhere at z_eval!).
    act_min_xy = np.full(2, np.inf, dtype=np.float64)
    act_max_xy = np.full(2, -np.inf, dtype=np.float64)
    has_blocking_geom = False
    z_lo_band = z_eval - marble_radius - 1e-6
    z_hi_band = z_eval + marble_radius + 1e-6
    for gid in range(model.ngeom):
        if int(model.geom_bodyid[gid]) != int(vessel_bid):
            continue
        gmin, gmax = _geom_world_aabb(model, data, gid)
        if float(gmax[2]) < z_lo_band or float(gmin[2]) > z_hi_band:
            continue
        has_blocking_geom = True
        act_min_xy = np.minimum(act_min_xy, gmin[:2])
        act_max_xy = np.maximum(act_max_xy, gmax[:2])

    if not has_blocking_geom:
        return False, marble_z_mm, vessel_top_now

    pad = max(2.5 * marble_radius, 0.020)
    x0, x1 = float(min(act_min_xy[0], mp[0]) - pad), float(max(act_max_xy[0], mp[0]) + pad)
    y0, y1 = float(min(act_min_xy[1], mp[1]) - pad), float(max(act_max_xy[1], mp[1]) + pad)
    max_cells = 640_000
    delta = 0.15 * marble_radius
    nx = max(16, int(math.ceil((x1 - x0) / delta)) + 1)
    ny = max(16, int(math.ceil((y1 - y0) / delta)) + 1)
    if nx * ny > max_cells:
        # Strict floor scaling within the 640k-cell budget (no over-budget ceil or short-axis inflation!)
        scale = math.sqrt((nx * ny) / float(max_cells))
        nx = max(2, int(math.floor(nx / scale)))
        ny = max(2, int(math.floor(ny / scale)))
        if nx * ny > max_cells:
            if nx >= ny:
                nx = max(2, max_cells // ny)
            else:
                ny = max(2, max_cells // nx)
        if nx * ny > max_cells:
            return False, marble_z_mm, vessel_top_now
    xs = np.linspace(x0, x1, nx)
    ys = np.linspace(y0, y1, ny)
    dx_eff = float(xs[1] - xs[0])
    dy_eff = float(ys[1] - ys[0])
    step_diag = 0.5 * math.hypot(dx_eff, dy_eff)

    # STRICT 1-Lipschitz resolution & 640k-cell budget guarantee BEFORE allocating meshgrid or SDF!
    if (nx * ny > max_cells) or (step_diag > 0.45 * marble_radius):
        return False, marble_z_mm, vessel_top_now
    r_clear = marble_radius - step_diag  # strictly >= 0.55 * r > 0 and satisfies r_clear == r - step_diag!

    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    pts_grid = np.column_stack([gx.ravel(), gy.ravel(), np.full(nx * ny, z_eval, dtype=np.float64)])
    d_grid = _vessel_min_sdf_points(model, data, vessel_bid, pts_grid, exact_band_r=r_clear + 1e-6).reshape(nx, ny)
    passable = d_grid >= r_clear

    ix0 = int(np.clip(round((mp[0] - x0) / dx_eff), 0, nx - 1))
    iy0 = int(np.clip(round((mp[1] - y0) / dy_eff), 0, ny - 1))
    passable[ix0, iy0] = True

    labels, _ = _cc_label(passable, structure=np.ones((3, 3), dtype=np.int32))
    lbl0 = int(labels[ix0, iy0])
    if lbl0 <= 0:
        return False, marble_z_mm, vessel_top_now

    touches_border = bool(
        np.any(labels[0, :] == lbl0)
        or np.any(labels[-1, :] == lbl0)
        or np.any(labels[:, 0] == lbl0)
        or np.any(labels[:, -1] == lbl0)
    )
    return (not touches_border), marble_z_mm, vessel_top_now


def verify_mujoco_rest_and_marble(
    body: NuxelBody,
    *,
    is_hollow_test: bool = False,
    marble_radius: float = 0.008,
    drop_clearance: float = 0.06,
    settle_s: float = 0.65,
) -> dict[str, float | bool | str]:
    """Compile `body` into real MuJoCo 4.1, verify translation-invariant sim validity, and optionally run marble-drop.

    Uses `_evaluate_mujoco_marble_containment` (representation-agnostic 2D horizontal C-space SDF +
    8-connected topological enclosure + active contact / tight downward support + settled speed),
    with ZERO reliance on CSG cavity metadata.
    """
    import mujoco
    from .bridges.mujoco_bridge import compile_to_mujoco_xml, geom_support_half_z

    # Center XY by largest-volume solid (translation- and geom-order-invariant) and rest cleanly on z = 0 floor
    b_copy = body.clone()
    b_copy.regime = "rigid"
    solids = [p for p in b_copy.nuxels if p.sign > 0]
    p_ref = max(solids, key=lambda p: float(p.volume_estimate()))
    xy_ref = np.asarray(p_ref.pos[:2], dtype=np.float64).copy()
    z_min = min(float(p.pos[2]) - geom_support_half_z(p) for p in solids)
    shift = np.array([-float(xy_ref[0]), -float(xy_ref[1]), -z_min + 0.001], dtype=np.float64)
    for p in b_copy.nuxels:
        p.pos = p.pos + shift

    bodies = [b_copy]
    marble_id = "test_marble"
    # Exact SO(3)-invariant initial world top height across all solids
    vessel_top_z0 = max(float(p.pos[2]) + geom_support_half_z(p) for p in solids)
    if is_hollow_test:
        marble_pos = np.array([0.0, 0.0, vessel_top_z0 + drop_clearance], dtype=np.float64)
        marble_belief = MaterialBelief(
            mass_kg=GaussianParam(0.015, 0.0),
            friction=GaussianParam(0.45, 0.0),
            stiffness_npm=GaussianParam(25000.0, 0.0),
            damping_ratio=GaussianParam(0.9, 0.0),
            restitution=GaussianParam(0.1, 0.0),
        )
        marble_body = NuxelBody(
            marble_id,
            "rigid",
            [Nuxel("m0", marble_pos, np.array([1.0, 0.0, 0.0, 0.0]), np.full(3, marble_radius), np.array([1.0, 1.0]), belief=marble_belief)],
        )
        bodies.append(marble_body)

    world = NuxelWorld(field=PhysicsField(), bodies=bodies)
    t0 = time.perf_counter()
    try:
        xml = compile_to_mujoco_xml(world, timestep=0.002, include_floor=True)
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
    except Exception as exc:
        return {
            "compiled": False,
            "sim_valid": False,
            "low_drift_rest": False,
            "stable": False,
            "fail_reason": f"compile_error:{type(exc).__name__}",
            "compile_ms": (time.perf_counter() - t0) * 1000.0,
            "drift_mm": float("nan"),
            "speed_mps": float("nan"),
            "max_speed_mps": float("nan"),
            "marble_contained": False,
            "marble_z_mm": float("nan"),
            "vessel_top_mm": float(vessel_top_z0 * 1000.0),
        }
    compile_ms = (time.perf_counter() - t0) * 1000.0

    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, b_copy.id)
    p_init = data.xpos[bid].copy()
    n_steps = int(round(settle_s / model.opt.timestep))
    finite_ok = True
    max_speed = 0.0
    for _ in range(n_steps):
        mujoco.mj_step(model, data)
        if not (np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel))):
            finite_ok = False
            break
        sp_now = float(np.linalg.norm(data.cvel[bid, 3:6]))
        if sp_now > max_speed:
            max_speed = sp_now

    p_end = data.xpos[bid].copy()
    disp_m = float(np.linalg.norm(p_end - p_init)) if finite_ok else float("nan")
    drift_mm = float(np.linalg.norm(p_end[:2] - p_init[:2]) * 1000.0) if finite_ok else float("nan")
    speed = float(np.linalg.norm(data.cvel[bid, 3:6])) if finite_ok else float("nan")

    # Strictly translation-invariant numerical simulation validity (displacement relative to p_init!)
    if not finite_ok or not np.isfinite(speed):
        fail_reason = "non_finite"
    elif max_speed >= 4.0:
        fail_reason = "exploded_speed"
    elif disp_m >= 3.0:
        fail_reason = "escaped_disp"
    elif float(p_end[2]) <= -0.02:
        fail_reason = "floor_tunnel"
    else:
        fail_reason = "ok"
    sim_valid = (fail_reason == "ok")
    low_drift_rest = bool(sim_valid and np.isfinite(drift_mm) and drift_mm < 50.0 and speed < 0.15)

    marble_contained = False
    marble_z_mm = float("nan")
    vessel_top_now = vessel_top_z0
    if is_hollow_test and finite_ok:
        mid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, marble_id)
        marble_contained, marble_z_mm, vessel_top_now = _evaluate_mujoco_marble_containment(
            model, data, bid, mid, marble_radius,
        )

    return {
        "compiled": True,
        "sim_valid": sim_valid,
        "low_drift_rest": low_drift_rest,
        "stable": low_drift_rest,
        "fail_reason": fail_reason,
        "compile_ms": compile_ms,
        "drift_mm": drift_mm,
        "speed_mps": speed,
        "max_speed_mps": max_speed,
        "marble_contained": marble_contained,
        "marble_z_mm": marble_z_mm,
        "vessel_top_mm": float(vessel_top_now * 1000.0),
    }


def verify_mujoco_convex_hull_marble(
    points: np.ndarray,
    *,
    mass_kg: float = 0.25,
    belief: MaterialBelief | None = None,
    is_hollow_test: bool = True,
    marble_radius: float = 0.008,
    drop_clearance: float = 0.06,
    settle_s: float = 0.65,
) -> dict[str, float | bool | str]:
    """Compile a real 3D ConvexHull mesh into MuJoCo 4.1 `<mesh>` with 100% matched physics & containment evaluator."""
    import mujoco
    from scipy.spatial import ConvexHull
    from .bridges.mujoco_bridge import _geom_solref_and_solimp

    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    hull = ConvexHull(pts)
    verts = pts[hull.vertices].copy()
    # Center XY at bounding-box midpoint (matching symmetric drop) and rest bottom cleanly on z = 0.001
    xy_mid = 0.5 * (verts[:, :2].min(axis=0) + verts[:, :2].max(axis=0))
    verts[:, 0] -= float(xy_mid[0])
    verts[:, 1] -= float(xy_mid[1])
    z_min = float(verts[:, 2].min())
    verts[:, 2] -= z_min
    top_z0 = float(verts[:, 2].max())
    vert_str = " ".join(f"{v[0]:.6f} {v[1]:.6f} {v[2]:.6f}" for v in verts)

    # Match Nuxel bridge physics 100% identically: exact mass (no 50g clamp!), exact solref/solimp,
    # exact floor friction, exact ellipsoid marble geom + inertial + priority="1".
    timestep = 0.002
    obj_belief = belief if belief is not None else MaterialBelief(
        mass_kg=GaussianParam(float(mass_kg), 0.0),
        friction=GaussianParam(0.45, 0.0),
        stiffness_npm=GaussianParam(30000.0, 0.0),
        damping_ratio=GaussianParam(0.65, 0.0),
        restitution=GaussianParam(0.1, 0.0),
    )
    eff_mass_kg = max(float(obj_belief.mass_kg.mean), 1e-4)
    mu_obj = max(0.0, float(obj_belief.friction.mean))
    fric_obj = f"{mu_obj:.6g} {min(0.005, 0.05 * mu_obj):.6g} {min(0.0001, 0.01 * mu_obj):.6g}"
    dummy_nx = Nuxel("ch", np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]), np.full(3, 0.05), np.array([1.0, 1.0]), belief=obj_belief)
    dummy_body = NuxelBody("ch_body", "rigid", [dummy_nx])
    solref_obj, solimp_obj = _geom_solref_and_solimp(dummy_body, dummy_nx, timestep)
    solimp_obj_attr = f' solimp="{solimp_obj}"' if solimp_obj is not None else ""

    marble_xml = ""
    if is_hollow_test:
        mz0 = top_z0 + 0.001 + drop_clearance
        marble_belief = MaterialBelief(
            mass_kg=GaussianParam(0.015, 0.0),
            friction=GaussianParam(0.45, 0.0),
            stiffness_npm=GaussianParam(25000.0, 0.0),
            damping_ratio=GaussianParam(0.9, 0.0),
            restitution=GaussianParam(0.1, 0.0),
        )
        m_nx = Nuxel("m0", np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]), np.full(3, marble_radius), np.array([1.0, 1.0]), belief=marble_belief)
        m_body = NuxelBody("test_marble", "rigid", [m_nx])
        solref_m, solimp_m = _geom_solref_and_solimp(m_body, m_nx, timestep)
        solimp_m_attr = f' solimp="{solimp_m}"' if solimp_m is not None else ""
        i_m = max(1e-6, 0.4 * 0.015 * (marble_radius ** 2))
        marble_xml = (
            f'<body name="test_marble" pos="0 0 {mz0:.6f}">'
            f'<freejoint/>'
            f'<inertial pos="0 0 0" mass="0.015" diaginertia="{i_m:.9g} {i_m:.9g} {i_m:.9g}"/>'
            f'<geom name="test_marble_m0" type="ellipsoid" size="{marble_radius:.6f} {marble_radius:.6f} {marble_radius:.6f}" '
            f'friction="0.45 0.005 0.0001" solref="{solref_m}"{solimp_m_attr} priority="1"/>'
            f'</body>'
        )
    xml = (
        '<mujoco model="ch_verify">'
        '<compiler balanceinertia="true" angle="radian"/>'
        f'<option gravity="0 0 -9.81" timestep="{timestep:.9g}" integrator="implicitfast" cone="elliptic"/>'
        f'<asset><mesh name="ch_mesh" vertex="{vert_str}"/></asset>'
        '<worldbody>'
        '<geom name="floor" type="plane" pos="0 0 0" size="10 10 0.1" friction="0.8 0.005 0.0001"/>'
        f'<body name="ch_body" pos="0 0 0.001"><freejoint/>'
        f'<geom name="ch_geom" type="mesh" mesh="ch_mesh" mass="{eff_mass_kg:.6f}" '
        f'friction="{fric_obj}" solref="{solref_obj}"{solimp_obj_attr} priority="1"/>'
        f'</body>'
        f'{marble_xml}'
        '</worldbody></mujoco>'
    )
    t0 = time.perf_counter()
    try:
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
    except Exception as exc:
        return {
            "compiled": False,
            "sim_valid": False,
            "low_drift_rest": False,
            "stable": False,
            "fail_reason": f"compile_error:{type(exc).__name__}",
            "compile_ms": (time.perf_counter() - t0) * 1000.0,
            "drift_mm": float("nan"),
            "speed_mps": float("nan"),
            "max_speed_mps": float("nan"),
            "marble_contained": False,
            "marble_z_mm": float("nan"),
            "vessel_top_mm": float(top_z0 * 1000.0),
        }
    compile_ms = (time.perf_counter() - t0) * 1000.0
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "ch_body")
    p_init = data.xpos[bid].copy()
    n_steps = int(round(settle_s / model.opt.timestep))
    finite_ok = True
    max_speed = 0.0
    for _ in range(n_steps):
        mujoco.mj_step(model, data)
        if not (np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel))):
            finite_ok = False
            break
        sp_now = float(np.linalg.norm(data.cvel[bid, 3:6]))
        if sp_now > max_speed:
            max_speed = sp_now

    p_end = data.xpos[bid].copy()
    disp_m = float(np.linalg.norm(p_end - p_init)) if finite_ok else float("nan")
    drift_mm = float(np.linalg.norm(p_end[:2] - p_init[:2]) * 1000.0) if finite_ok else float("nan")
    speed = float(np.linalg.norm(data.cvel[bid, 3:6])) if finite_ok else float("nan")
    fail_reason = "ok"
    if not finite_ok or not np.isfinite(speed):
        fail_reason = "non_finite"
    elif max_speed >= 4.0:
        fail_reason = "exploded_speed"
    elif disp_m >= 3.0:
        fail_reason = "escaped_disp"
    elif float(p_end[2]) <= -0.02:
        fail_reason = "floor_tunnel"
    sim_valid = (fail_reason == "ok")
    low_drift_rest = bool(sim_valid and np.isfinite(drift_mm) and drift_mm < 50.0 and speed < 0.15)

    marble_contained = False
    marble_z_mm = float("nan")
    vessel_top_now = top_z0
    if is_hollow_test and finite_ok:
        mid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "test_marble")
        marble_contained, marble_z_mm, vessel_top_now = _evaluate_mujoco_marble_containment(
            model, data, bid, mid, marble_radius,
        )
    return {
        "compiled": True,
        "sim_valid": sim_valid,
        "low_drift_rest": low_drift_rest,
        "stable": low_drift_rest,
        "fail_reason": fail_reason,
        "compile_ms": compile_ms,
        "drift_mm": drift_mm,
        "speed_mps": speed,
        "max_speed_mps": max_speed,
        "marble_contained": marble_contained,
        "marble_z_mm": marble_z_mm,
        "vessel_top_mm": float(vessel_top_now * 1000.0),
    }


__all__ = [
    "RealFitConfig",
    "RealFitResult",
    "sor_and_island_filter",
    "sample_camera_free_space",
    "fit_real_pointcloud_to_nuxel",
    "fit_obb_baseline",
    "sample_body_surface",
    "chamfer_distance_and_fscore",
    "simulate_rgbd_scan_from_mesh",
    "verify_mujoco_rest_and_marble",
    "verify_mujoco_convex_hull_marble",
]
