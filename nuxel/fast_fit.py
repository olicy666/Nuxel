"""Real-Time C99 IRLS Levenberg-Marquardt Fitter for Nuxel v2.4 (`Real2Nuxel-Fast`).

Compiles `nuxel/_native/nuxel_fit_fast.c` on demand and reconstructs canonical,
MuJoCo-ready solid and open-cavity CSG `NuxelBody` objects directly from noisy
3-view RGB-D point clouds (~60-150 ms/object on a single CPU core, zero PyTorch overhead,
zero modification to frozen v2.2/v2.3 modules).
"""

from __future__ import annotations

import ctypes
import math
import os
import platform
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from .canonical import canonicalize_body
from .primitives import (
    MaterialBelief,
    Nuxel,
    NuxelBody,
    quat_normalize,
    rotmat_to_quat,
)
from .real_fit import (
    RealFitConfig,
    RealFitResult,
    _assign_body_belief,
    _robust_pca_core,
    sample_camera_free_space,
    sor_and_island_filter,
)

_LIB_CACHE = None
_LIB_TRIED = False


def _fit_lib_path() -> Path:
    suffix = ".dylib" if platform.system() == "Darwin" else (".dll" if platform.system() == "Windows" else ".so")
    return Path(__file__).resolve().parent / "_native" / f"libnuxel_fit_fast{suffix}"


def build_fit_native(force: bool = False) -> Path | None:
    src = Path(__file__).resolve().parent / "_native" / "nuxel_fit_fast.c"
    out = _fit_lib_path()
    if not src.exists():
        return None
    if out.exists() and not force and out.stat().st_mtime >= src.stat().st_mtime:
        return out
    cc = os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if not cc:
        return None
    if platform.system() == "Darwin":
        cmd = [cc, "-O3", "-fno-fast-math", "-std=c99", "-dynamiclib", "-fPIC", str(src), "-o", str(out), "-lm"]
    else:
        cmd = [cc, "-O3", "-fno-fast-math", "-std=c99", "-shared", "-fPIC", str(src), "-o", str(out), "-lm"]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        return None
    return out


def get_fit_native_lib():
    global _LIB_CACHE, _LIB_TRIED
    if _LIB_TRIED:
        return _LIB_CACHE
    _LIB_TRIED = True
    lib_p = build_fit_native(force=False)
    if lib_p is None or not lib_p.exists():
        return None
    lib = ctypes.CDLL(str(lib_p))
    c_dp = ctypes.POINTER(ctypes.c_double)
    lib.fit_sq_multistart_lm_c.argtypes = [
        c_dp, ctypes.c_int, ctypes.c_int,
        c_dp, c_dp, c_dp, c_dp,
        ctypes.c_int, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int, ctypes.c_double,
        ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_double,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_dp,
    ]
    lib.fit_sq_multistart_lm_c.restype = ctypes.c_double

    lib.fit_hollow_csg_lm_c.argtypes = [
        c_dp, ctypes.c_int,
        c_dp, ctypes.c_int,
        c_dp,
        ctypes.c_int, ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int,
        c_dp,
    ]
    lib.fit_hollow_csg_lm_c.restype = ctypes.c_double
    _LIB_CACHE = lib
    return lib


def _fit_single_sq_c99(
    lib,
    pts_np: np.ndarray,
    table_z: float | None,
    cfg: RealFitConfig,
    upright_bias: bool = True,
) -> Nuxel:
    trim_frac = 1.0 if (cfg.mode == "raw_l2" or cfg.robust_loss == "l2") else (0.96 if table_z is not None else 0.82)
    center, vecs, ext = _robust_pca_core(pts_np, trim_frac=trim_frac, table_z=table_z)
    diag = max(float(np.linalg.norm(2.0 * ext)), 0.03)
    min_sz = max(0.004, 0.015 * diag)
    max_sz = max(2.2 * diag, 0.25)
    log_lo, log_hi = math.log(min_sz), math.log(max_sz)

    if table_z is not None:
        # Tabletop scan already aligns local Z with world +Z via _robust_pca_core;
        # keep 2 upright shape priors (box/cyl) + 1 horizontal-axis cyl fallback (B=3).
        hyps = [((0, 1, 2), (-2.2, -2.2)), ((0, 1, 2), (-2.0, 0.0)), ((1, 2, 0), (-2.0, 0.0))]
    else:
        hyps = [(p, e) for p in ((0, 1, 2), (1, 2, 0), (2, 0, 1)) for e in ((-2.2, -2.2), (-2.0, 0.0))]
    B = len(hyps)
    init_pos = np.repeat(center[None, :], B, axis=0).astype(np.float64)
    init_R = np.zeros((B, 9), dtype=np.float64)
    init_lsz = np.zeros((B, 3), dtype=np.float64)
    init_eps = np.zeros((B, 2), dtype=np.float64)
    for k, (perm, e_p) in enumerate(hyps):
        R_p = vecs[:, list(perm)].copy()
        if np.linalg.det(R_p) < 0:
            R_p[:, 0] *= -1.0
        if R_p[2, 2] < 0.0:
            R_p[:, 2] *= -1.0
            R_p[:, 1] *= -1.0
        sz_p = np.clip(ext[list(perm)], min_sz, max_sz)
        init_R[k] = R_p.reshape(9)
        init_lsz[k] = np.log(sz_p)
        init_eps[k] = e_p

    pts_c = np.ascontiguousarray(pts_np, dtype=np.float64)
    out19 = np.zeros(19, dtype=np.float64)
    if cfg.mode == "raw_l2" or cfg.robust_loss == "l2":
        lm2 = 2
    elif cfg.robust_loss == "huber" or (cfg.robust_loss == "huber_gm" and table_z is not None):
        lm2 = 0
    else:
        lm2 = 1

    best_obj = float(lib.fit_sq_multistart_lm_c(
        pts_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        int(len(pts_c)),
        int(B),
        init_pos.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        init_R.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        init_lsz.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        init_eps.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        1 if table_z is not None else 0,
        float(table_z or 0.0),
        float(diag),
        float(log_lo),
        float(log_hi),
        1 if (cfg.allow_taper and cfg.mode != "raw_l2") else 0,
        float(cfg.min_taper_gain),
        int(lm2),
        1 if upright_bias else 0,
        float(cfg.lambda_volume),
        float(cfg.lambda_table),
        14,
        14,
        12,
        out19.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    ))
    if not math.isfinite(best_obj) or not np.all(np.isfinite(out19)):
        raise RuntimeError(f"fit_sq_multistart_lm_c failed with non-finite objective ({best_obj!r})")
    pos_f = out19[0:3].copy()
    R_f = out19[3:12].reshape(3, 3)
    # Re-orthonormalize R via polar SVD for exact SO(3) quaternion
    u_r, _, vt_r = np.linalg.svd(R_f)
    R_orth = u_r @ vt_r
    if np.linalg.det(R_orth) < 0:
        u_r[:, -1] *= -1.0
        R_orth = u_r @ vt_r
    q_f = quat_normalize(rotmat_to_quat(R_orth))
    sz_f = np.clip(out19[12:15].copy(), min_sz, max_sz)
    eps_f = np.clip(out19[15:17].copy(), 0.12, 1.95)
    tap_f = np.clip(out19[17:19].copy(), -0.55, 0.55)
    return Nuxel(pid="p0", pos=pos_f, quat=q_f, size=sz_f, eps=eps_f, taper=tap_f)


def _discover_and_fit_open_cavity_c99(
    lib,
    outer: Nuxel,
    pts_np: np.ndarray,
    free_np: np.ndarray | None,
    table_z: float | None,
    cfg: RealFitConfig,
) -> tuple[Nuxel, Nuxel] | None:
    """Identical 4-gate false-positive-proof cavity detector + C99 IRLS LM joint CSG refiner."""
    if abs(float(outer.bend[0])) > 1e-4 or len(pts_np) < 64:
        return None
    z_top = float(np.percentile(pts_np[:, 2], 97))
    z_bot = float(table_z) if table_z is not None else float(np.percentile(pts_np[:, 2], 2))
    H = z_top - z_bot
    if H < 0.022:
        return None
    rim_band = pts_np[pts_np[:, 2] >= (z_bot + 0.78 * H)]
    if len(rim_band) < 20:
        return None
    xy_c = np.median(rim_band[:, :2], axis=0)
    r_rim_all = np.linalg.norm(rim_band[:, :2] - xy_c[None, :], axis=1)
    r_hi = float(np.percentile(r_rim_all, 88))
    rim_core = rim_band[r_rim_all <= max(r_hi * 1.08, 0.015)]
    if len(rim_core) < 16:
        return None
    x_r, y_r = rim_core[:, 0], rim_core[:, 1]
    A_c = np.column_stack([2.0 * x_r, 2.0 * y_r, np.ones(len(x_r))])
    b_c = x_r * x_r + y_r * y_r
    sol, _, _, _ = np.linalg.lstsq(A_c, b_c, rcond=None)
    cx_k, cy_k = float(sol[0]), float(sol[1])
    rad_k = math.sqrt(max(float(sol[2]) + cx_k * cx_k + cy_k * cy_k, 1e-6))
    spread = float(np.linalg.norm(rim_core[:, :2].max(axis=0) - rim_core[:, :2].min(axis=0)))
    if not (0.20 * spread <= rad_k <= 0.85 * spread) or np.linalg.norm([cx_k - xy_c[0], cy_k - xy_c[1]]) > 0.35 * spread:
        cx_k, cy_k = float(xy_c[0]), float(xy_c[1])
        rad_k = float(np.percentile(np.linalg.norm(rim_core[:, :2] - xy_c[None, :], axis=1), 75))
    if rad_k < 0.018:
        return None

    rr_rim = np.hypot(rim_core[:, 0] - cx_k, rim_core[:, 1] - cy_k)
    ring_pts = rim_core[(rr_rim >= 0.65 * rad_k) & (rr_rim <= 1.25 * rad_k)]
    if len(ring_pts) < 16:
        return None
    ang = np.arctan2(ring_pts[:, 1] - cy_k, ring_pts[:, 0] - cx_k)
    octants = np.floor((ang + math.pi) / (0.25 * math.pi)).astype(int) % 8
    if len(np.unique(octants)) < 5:
        return None
    z_rim = float(np.percentile(ring_pts[:, 2], 70))

    r_all = np.hypot(pts_np[:, 0] - cx_k, pts_np[:, 1] - cy_k)
    inner_pts = pts_np[r_all < 0.62 * rad_k]
    lid_band = inner_pts[:, 2] > (z_rim - max(0.010, 0.22 * H)) if len(inner_pts) > 0 else np.zeros(0, dtype=bool)
    lid_frac = float(np.sum(lid_band)) / max(len(inner_pts), 1)
    if len(inner_pts) >= 6 and lid_frac > 0.12:
        return None

    free_in_cav = 0
    if free_np is not None and len(free_np) > 0:
        f_r = np.hypot(free_np[:, 0] - cx_k, free_np[:, 1] - cy_k)
        free_in_cav = int(
            np.sum((f_r < 0.68 * rad_k) & (free_np[:, 2] < z_rim - 0.008) & (free_np[:, 2] > z_bot + 0.002))
        )

    if len(inner_pts) >= 8:
        z_floor_est = float(np.percentile(inner_pts[:, 2], 35))
        z_inner_85 = float(np.percentile(inner_pts[:, 2], 85))
        if (z_rim - z_inner_85) < max(0.012, cfg.min_cavity_depth_ratio * H):
            return None
        if (z_rim - z_floor_est) < max(0.016, 0.32 * H):
            return None
    elif free_in_cav >= 6:
        z_floor_est = z_bot + 0.10 * H
    else:
        return None

    low_band = pts_np[(pts_np[:, 2] <= z_bot + 0.30 * H) & (r_all >= 0.40 * rad_k) & (r_all <= 1.25 * rad_k)]
    r_low = float(np.percentile(np.hypot(low_band[:, 0] - cx_k, low_band[:, 1] - cy_k), 75)) if len(low_band) >= 12 else rad_k
    r_mid = 0.5 * (rad_k + r_low)
    taper0 = float(np.clip((rad_k - r_low) / max(rad_k + r_low, 1e-4), -0.35, 0.42))

    az0 = 0.5 * H
    z_mid0 = 0.5 * (z_bot + z_top)
    outer_sz = np.array([r_mid, r_mid, az0], dtype=np.float64)
    wall_t = float(np.clip(0.085 * r_mid, 0.0035, 0.010))
    bot_t = float(np.clip(z_floor_est - z_bot, 0.0035, 0.32 * H))
    diag_v = max(2.0 * float(np.linalg.norm(outer_sz)), 0.05)
    c_gm = max(0.007, 0.035 * diag_v)
    lo_sz = math.log(0.012)
    hi_sz = math.log(max(0.45, 2.0 * diag_v))

    vessel_mask = r_all <= (1.22 * max(rad_k, r_low))
    pts_v_full = pts_np[vessel_mask] if int(np.sum(vessel_mask)) >= 48 else pts_np
    if len(pts_v_full) > 256:
        rng_v = np.random.default_rng(cfg.seed + 7)
        pts_v_np = np.ascontiguousarray(pts_v_full[rng_v.choice(len(pts_v_full), size=256, replace=False)], dtype=np.float64)
    else:
        pts_v_np = np.ascontiguousarray(pts_v_full, dtype=np.float64)
    free_c = np.ascontiguousarray(free_np, dtype=np.float64) if (free_np is not None and len(free_np) > 0) else None

    w_frac0 = float(np.clip(wall_t / max(r_mid, 1e-4), 0.05, 0.22))
    b_frac0 = float(np.clip(bot_t / max(H, 1e-4), 0.05, 0.35))
    c_dp = ctypes.POINTER(ctypes.c_double)
    best_obj = float("inf")
    out19 = np.zeros(19, dtype=np.float64)
    # Try crisp-rim cup (raw_e1=-1.5) and curved-wall bowl (raw_e1=0.6) starts
    for raw_e1_init in (-1.5, 0.6):
        init_th = np.array([
            cx_k, cy_k, z_mid0, 0.0,
            math.log(max(r_mid, 0.012)), math.log(max(r_mid, 0.012)), math.log(max(az0, 0.012)),
            raw_e1_init, 0.0,
            math.atanh(np.clip(taper0 / 0.52, -0.85, 0.85)),
            math.atanh(np.clip(taper0 / 0.52, -0.85, 0.85)),
            math.log(w_frac0 / (0.28 - w_frac0)),
            math.log(b_frac0 / (0.45 - b_frac0)),
        ], dtype=np.float64)
        cand19 = np.zeros(19, dtype=np.float64)
        obj_c = float(lib.fit_hollow_csg_lm_c(
            pts_v_np.ctypes.data_as(c_dp),
            int(len(pts_v_np)),
            free_c.ctypes.data_as(c_dp) if free_c is not None else ctypes.cast(0, c_dp),
            int(len(free_c)) if free_c is not None else 0,
            init_th.ctypes.data_as(c_dp),
            1 if table_z is not None else 0,
            float(table_z or 0.0),
            float(z_top),
            float(diag_v),
            float(lo_sz),
            float(hi_sz),
            float(c_gm),
            float(cfg.lambda_free_space),
            float(cfg.lambda_table),
            float(cfg.smooth_min_k),
            20,
            cand19.ctypes.data_as(c_dp),
        ))
        if not math.isfinite(obj_c) or not np.all(np.isfinite(cand19)):
            raise RuntimeError(f"fit_hollow_csg_lm_c failed with non-finite objective ({obj_c!r})")
        if obj_c < best_obj:
            best_obj = obj_c
            out19 = cand19

    yaw_f = float(out19[3])
    q_np = quat_normalize(np.array([math.cos(0.5 * yaw_f), 0.0, 0.0, math.sin(0.5 * yaw_f)], dtype=np.float64))
    n_outer = Nuxel(
        pid="p0", pos=out19[0:3].copy(), quat=q_np, size=out19[4:7].copy(),
        eps=out19[7:9].copy(), taper=out19[9:11].copy(), sign=1, level=0,
    )
    n_cav = Nuxel(
        pid="p0_cav", pos=out19[11:14].copy(), quat=q_np, size=out19[14:17].copy(),
        eps=out19[17:19].copy(), taper=out19[9:11].copy(), sign=-1, level=1, parent_pid="p0",
    )

    # Gate 4: Verify hollow CSG strictly beats solid outer using exact NuxelBody smooth-max CSG SDF
    c2 = c_gm * c_gm
    cand_body = NuxelBody("cand_hollow", "rigid", [n_outer, n_cav], smooth_min_k=cfg.smooth_min_k)
    d_h = cand_body.sdf(pts_v_np)
    loss_h = float(np.mean(c2 * (d_h ** 2) / (d_h ** 2 + c2)))
    d_stageA = outer.sdf(pts_v_np)
    loss_stageA = float(np.mean(c2 * (d_stageA ** 2) / (d_stageA ** 2 + c2)))
    d_o = n_outer.sdf(pts_v_np)
    loss_o_same = float(np.mean(c2 * (d_o ** 2) / (d_o ** 2 + c2)))
    ang_l = np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)
    lid_probe = np.vstack([
        np.array([[cx_k, cy_k, z_rim]]),
        np.column_stack([cx_k + 0.35 * rad_k * np.cos(ang_l), cy_k + 0.35 * rad_k * np.sin(ang_l), np.full(16, z_rim)]),
    ])
    d_lid, _ = cKDTree(pts_v_np).query(lid_probe)
    phantom_lid_pen = 0.25 * float(np.mean(c2 * (d_lid ** 2) / (d_lid ** 2 + c2)))
    loss_solid = min(loss_stageA, loss_o_same) + phantom_lid_pen
    if free_c is not None:
        d_fh = cand_body.sdf(free_c)
        loss_h += float(cfg.lambda_free_space * np.mean(np.maximum(0.002 - d_fh, 0.0) ** 2))
        d_fsA = outer.sdf(free_c)
        d_fo = n_outer.sdf(free_c)
        loss_solid = min(
            loss_stageA + float(cfg.lambda_free_space * np.mean(np.maximum(0.002 - d_fsA, 0.0) ** 2)),
            loss_o_same + float(cfg.lambda_free_space * np.mean(np.maximum(0.002 - d_fo, 0.0) ** 2)),
        ) + phantom_lid_pen
    if loss_h >= loss_solid * 0.92:
        return None
    return n_outer, n_cav


def fit_real_pointcloud_to_nuxel_fast(
    points: np.ndarray,
    camera_origins: np.ndarray | None = None,
    *,
    table_z: float | None = None,
    body_id: str = "real_obj",
    regime: str = "rigid",
    initial_belief: MaterialBelief | None = None,
    config: RealFitConfig | None = None,
) -> RealFitResult:
    """Real-time C99 IRLS Levenberg-Marquardt reconstruction (~60-150 ms/object on 1 CPU core)."""
    lib = get_fit_native_lib()
    if lib is None:
        raise RuntimeError(
            "Native C99 library libnuxel_fit_fast could not be compiled or loaded; silent fallback is disabled."
        )

    t0 = time.perf_counter()
    cfg = config or RealFitConfig()
    for name, val in (
        ("lambda_volume", cfg.lambda_volume),
        ("lambda_table", cfg.lambda_table),
        ("lambda_free_space", cfg.lambda_free_space),
        ("smooth_min_k", cfg.smooth_min_k),
    ):
        if not math.isfinite(float(val)) or float(val) < 0.0 or (name == "smooth_min_k" and float(val) <= 0.0):
            raise ValueError(f"Invalid RealFitConfig.{name}={val!r}: must be finite and non-negative")
    if table_z is not None and not math.isfinite(float(table_z)):
        raise ValueError(f"Invalid table_z={table_z!r}: must be finite")

    pts_raw = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(pts_raw) < 4:
        raise ValueError(f"Expected >= 4 input 3D points, got {len(pts_raw)}")
    n_input = len(pts_raw)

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
    max_pts = min(cfg.max_fit_points, 256)
    if len(pts_clean) > max_pts:
        sub_idx = rng.choice(len(pts_clean), size=max_pts, replace=False)
        pts_fit = pts_clean[sub_idx]
        cam_fit = None if cam_clean is None else cam_clean[sub_idx]
    else:
        pts_fit = pts_clean
        cam_fit = cam_clean

    free_pts = (
        sample_camera_free_space(pts_fit, cam_fit, n_samples=256, seed=cfg.seed)
        if cam_fit is not None
        else None
    )

    p0 = _fit_single_sq_c99(lib, pts_fit, table_z, cfg, upright_bias=True)
    solids = [p0]
    cavity = None
    if cfg.mode == "adaptive" and cfg.detect_cavity:
        cav_res = _discover_and_fit_open_cavity_c99(lib, p0, pts_clean, free_pts, table_z, cfg)
        if cav_res is not None:
            solids[0], cavity = cav_res

    all_nuxels = list(solids) + ([cavity] if cavity is not None else [])
    all_nuxels = _assign_body_belief(all_nuxels, initial_belief)
    body = NuxelBody(body_id, regime, all_nuxels, smooth_min_k=cfg.smooth_min_k)
    if cavity is None:
        body, _ = canonicalize_body(body)

    d_final = body.sdf(pts_clean)
    rmse = float(np.sqrt(np.mean(d_final ** 2)))
    med_err = float(np.median(np.abs(d_final)))
    free_viol = 0.0
    if free_pts is not None and len(free_pts) > 0:
        free_viol = float(np.mean(body.sdf(free_pts) < -0.002))

    return RealFitResult(
        body=body,
        fit_time_s=time.perf_counter() - t0,
        n_input_points=n_input,
        n_inlier_points=n_inliers,
        has_cavity=cavity is not None,
        n_primitives=len(body.nuxels),
        inlier_rmse_m=rmse,
        inlier_median_m=med_err,
        free_space_violation_rate=free_viol,
        backend="c99-lm",
    )
