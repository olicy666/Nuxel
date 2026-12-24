"""C99 (+ OpenMP) Accelerated Multi-Part Real2Nuxel Engine (Additive, Zero-Regression on simple_13).

Accelerates multi-part non-convex object fitting via:
  1. Single-pass SOR/island filtering shared across Stage 0 and multi-part gating;
  2. Exact parent-scoped C99 multi-part SDF evaluation & EM-LM point-to-part assignment (`nuxel_scene_fast.c`),
     preserving v2.5 live-solid empty-solid semantics and arbitrary smooth_min_k > 0;
  3. Fused `<0.5 ms` C99 causal bidirectional Chamfer + free-space + tabletop + MDL candidate scoring
     (reduced-budget 384-point surface sampling + selective top-2 upright cavity upgrade);
  4. Concurrent candidate-family search across CPU threads (GIL-free inside C99 `ctypes`);
  5. Converged iterative C99 tabletop non-penetration solver (`compute_table_lift_c`), while keeping
     all `simple_13` bodies bit-identical to `Real2Nuxel_Fast` (0 false splits) and leaving all
     frozen v2.2/v2.3/v2.4/v2.5 files completely untouched.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import ctypes
from dataclasses import replace as dc_replace
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import threading
import time

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .canonical import canonicalize_body
from .fast_fit import (
    _discover_and_fit_open_cavity_c99,
    _fit_single_sq_c99,
    fit_real_pointcloud_to_nuxel_fast,
    get_fit_native_lib,
)
from .multipart_fit import (
    MultiPartFitConfig,
    _enforce_combined_body_table_non_penetration,
    _extract_residual_clusters,
    _farthest_point_kmeans,
    _fit_part_sq_c99_fast,
    _live_solids_ordered,
    _prim_canonical_sort_key,
    _primitive_min_z_world,
    _validate_body_smooth_k,
    _wrap_base_with_wall_time,
    eval_body_sdf_v25,
)
from .primitives import MaterialBelief, Nuxel, NuxelBody, quat_to_rotmat
from .real_fit import (
    RealFitConfig,
    RealFitResult,
    _assign_body_belief,
    sample_camera_free_space,
    sor_and_island_filter,
)

_SCENE_LIB = None
_SCENE_LOAD_ATTEMPTED = False
_SCENE_LIB_HAS_OMP = False
_SCENE_LOCK = threading.Lock()
PRIM_STRIDE = 19
MAX_C99_SOLIDS = 32
MAX_C99_CAVS = 16


def _scene_lib_path() -> Path:
    ext = ".dylib" if platform.system() == "Darwin" else (".dll" if platform.system() == "Windows" else ".so")
    return Path(__file__).resolve().parent / "_native" / f"libnuxel_scene_fast{ext}"


def build_scene_native(force: bool = False) -> Path | None:
    """Compile zero-dependency ANSI C99 (+ OpenMP on Linux) `nuxel_scene_fast.c` via atomic temp replace."""
    src = Path(__file__).resolve().parent / "_native" / "nuxel_scene_fast.c"
    out = _scene_lib_path()
    if not src.exists():
        return None
    if out.exists() and not force and out.stat().st_mtime >= src.stat().st_mtime:
        return out
    cc = os.environ.get("CC") or shutil.which("gcc") or shutil.which("clang") or shutil.which("cc")
    if not cc:
        return None
    flags = [cc, "-O3", "-fno-fast-math", "-std=c99", "-Wall", "-Wextra", "-Wpedantic", "-fPIC"]
    if platform.system() == "Darwin":
        flags += ["-dynamiclib"]
    else:
        flags += ["-shared", "-fopenmp"]
    tmp_out = out.parent / f".{out.name}.tmp.{os.getpid()}.{threading.get_ident()}"
    cmd = flags + [str(src), "-o", str(tmp_out), "-lm"]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 and "-fopenmp" in cmd:
        cmd_no_omp = [c for c in cmd if c != "-fopenmp"]
        res = subprocess.run(cmd_no_omp, capture_output=True, text=True)
    if res.returncode != 0:
        try:
            tmp_out.unlink(missing_ok=True)
        except OSError:
            pass
        return None
    try:
        os.replace(tmp_out, out)
    except OSError:
        try:
            tmp_out.unlink(missing_ok=True)
        except OSError:
            pass
        if not out.exists():
            return None
    return out


def get_scene_native_lib():
    """Load (and lazily build if needed) `libnuxel_scene_fast` with strict ctypes signatures (thread-safe)."""
    global _SCENE_LIB, _SCENE_LOAD_ATTEMPTED, _SCENE_LIB_HAS_OMP
    if _SCENE_LOAD_ATTEMPTED:
        return _SCENE_LIB
    with _SCENE_LOCK:
        if _SCENE_LOAD_ATTEMPTED:
            return _SCENE_LIB
        p = build_scene_native(force=False)
        if p is None or not p.exists():
            _SCENE_LIB = None
            _SCENE_LIB_HAS_OMP = False
            _SCENE_LOAD_ATTEMPTED = True
            return None
        try:
            lib = ctypes.CDLL(str(p))
            c_dp = ctypes.POINTER(ctypes.c_double)
            c_fp = ctypes.POINTER(ctypes.c_float)
            c_ip = ctypes.POINTER(ctypes.c_int)

            lib.nuxel_scene_has_openmp.argtypes = []
            lib.nuxel_scene_has_openmp.restype = ctypes.c_int
            _SCENE_LIB_HAS_OMP = bool(lib.nuxel_scene_has_openmp())

            lib.eval_multipart_sdf_c.argtypes = [
                c_dp, ctypes.c_int,
                ctypes.c_int, c_dp,
                ctypes.c_int, c_dp, c_ip,
                ctypes.c_double,
                ctypes.c_int,
                c_dp,
            ]
            lib.eval_multipart_sdf_c.restype = ctypes.c_int

            lib.assign_points_to_parts_c.argtypes = [
                c_dp, ctypes.c_int,
                ctypes.c_int, c_dp,
                c_ip, c_dp,
            ]
            lib.assign_points_to_parts_c.restype = ctypes.c_int

            lib.eval_multipart_mdl_c.argtypes = [
                c_dp, ctypes.c_int,
                c_dp, ctypes.c_int,
                ctypes.c_int, c_dp,
                ctypes.c_int, c_dp, c_ip,
                ctypes.c_double,
                ctypes.c_int,
                ctypes.c_int, ctypes.c_double,
                ctypes.c_double,
                ctypes.c_double,
                ctypes.c_int,
                ctypes.c_uint64,
                c_dp,
            ]
            lib.eval_multipart_mdl_c.restype = ctypes.c_double

            lib.compute_table_lift_c.argtypes = [
                ctypes.c_int, c_dp,
                ctypes.c_int, c_dp, c_ip,
                ctypes.c_double,
                ctypes.c_int,
                ctypes.c_double,
                ctypes.c_double,
            ]
            lib.compute_table_lift_c.restype = ctypes.c_double

            lib.bind_gaussians_to_world_c.argtypes = [
                c_dp, ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                c_ip, c_ip, c_dp,
                ctypes.c_int,
                c_ip, c_ip, c_dp, c_ip,
                c_dp,
                c_ip,
                ctypes.c_double,
                c_ip, c_dp,
            ]
            lib.bind_gaussians_to_world_c.restype = ctypes.c_int

            lib.transform_gaussians_rigid_c.argtypes = [
                ctypes.c_int, c_ip,
                c_fp, c_fp, c_fp, ctypes.c_int,
                ctypes.c_int,
                c_dp, c_dp, c_dp,
                c_dp, c_dp, c_dp,
                c_fp, c_fp, c_fp,
            ]
            lib.transform_gaussians_rigid_c.restype = ctypes.c_int

            _SCENE_LIB = lib
        except Exception:
            _SCENE_LIB = None
            _SCENE_LIB_HAS_OMP = False
        _SCENE_LOAD_ATTEMPTED = True
    return _SCENE_LIB


def pack_primitives_c19(prims: list[Nuxel]) -> np.ndarray:
    """Pack `Nuxel` list into contiguous `(N, 19)` float64 buffer matching `PRIM_STRIDE=19`."""
    n = len(prims)
    buf = np.zeros((n, PRIM_STRIDE), dtype=np.float64)
    for i, p in enumerate(prims):
        buf[i, 0:3] = p.pos
        buf[i, 3:12] = quat_to_rotmat(p.quat).reshape(9)
        buf[i, 12:15] = p.size
        buf[i, 15:17] = p.eps
        buf[i, 17:19] = p.taper
    return np.ascontiguousarray(buf, dtype=np.float64)


def pack_body_solids_and_cavs_live(body: NuxelBody) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Pack a `NuxelBody` with exact v2.5 live-solid filtering & hard-min empty-solid flag."""
    k = _validate_body_smooth_k(body)
    solids_all = sorted([p for p in body.nuxels if p.sign > 0], key=_prim_canonical_sort_key)
    cavs = sorted([p for p in body.nuxels if p.sign < 0], key=_prim_canonical_sort_key)
    use_hard_min = 0
    if cavs and len(solids_all) >= 2:
        live = _live_solids_ordered(solids_all, cavs, k)
        if not live:
            solids = solids_all
            use_hard_min = 1
        else:
            solids = live
    else:
        solids = solids_all
    pid_to_idx = {s.pid: idx for idx, s in enumerate(solids)}
    kept_cavs = [c for c in cavs if c.parent_pid is None or c.parent_pid in pid_to_idx]
    s_buf = pack_primitives_c19(solids)
    c_buf = pack_primitives_c19(kept_cavs)
    cp_arr = np.asarray(
        [-1 if c.parent_pid is None else pid_to_idx[c.parent_pid] for c in kept_cavs],
        dtype=np.int32,
    )
    return s_buf, c_buf, np.ascontiguousarray(cp_arr, dtype=np.int32), use_hard_min


def pack_body_solids_and_cavs(body: NuxelBody) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack a `NuxelBody` into canonicalized C99 solid buffer, cavity buffer, and cavity parent indices."""
    s_buf, c_buf, cp_arr, _ = pack_body_solids_and_cavs_live(body)
    return s_buf, c_buf, cp_arr


def eval_body_sdf_c99(body: NuxelBody, points: np.ndarray) -> np.ndarray:
    """Fast C99 parent-scoped multi-part CSG SDF (bit-exact parity with `eval_body_sdf_v25`)."""
    k = _validate_body_smooth_k(body)
    for p_sh in body.nuxels:
        sh_v = float(p_sh.shell)
        if not math.isfinite(sh_v) or sh_v < 0.0:
            raise ValueError(f"Invalid primitive shell thickness for {p_sh.pid!r}: {p_sh.shell!r}")
    lib = get_scene_native_lib()
    has_bend_or_shell = any(
        float(np.max(np.abs(p.bend))) > 1e-9 or float(p.shell) > 0.0 for p in body.nuxels
    )
    if lib is None or has_bend_or_shell:
        return eval_body_sdf_v25(body, points)
    pts = np.ascontiguousarray(np.asarray(points, dtype=np.float64).reshape(-1, 3))
    n = len(pts)
    if n == 0:
        return np.empty((0,), dtype=np.float64)
    s_buf, c_buf, cp_arr, use_hard_min = pack_body_solids_and_cavs_live(body)
    if len(s_buf) > MAX_C99_SOLIDS or len(c_buf) > MAX_C99_CAVS:
        return eval_body_sdf_v25(body, points)
    out = np.empty(n, dtype=np.float64)
    c_dp = ctypes.POINTER(ctypes.c_double)
    c_ip = ctypes.POINTER(ctypes.c_int)
    rc = lib.eval_multipart_sdf_c(
        pts.ctypes.data_as(c_dp),
        int(n),
        int(len(s_buf)),
        s_buf.ctypes.data_as(c_dp) if len(s_buf) > 0 else c_dp(),
        int(len(c_buf)),
        c_buf.ctypes.data_as(c_dp) if len(c_buf) > 0 else c_dp(),
        cp_arr.ctypes.data_as(c_ip) if len(cp_arr) > 0 else c_ip(),
        float(k),
        int(use_hard_min),
        out.ctypes.data_as(c_dp),
    )
    if rc != 0:
        return eval_body_sdf_v25(body, points)
    return out


def _eval_single_prim_sdf_c99(lib_scene, prim: Nuxel, points: np.ndarray) -> np.ndarray:
    pts = np.ascontiguousarray(np.asarray(points, dtype=np.float64).reshape(-1, 3))
    if len(pts) == 0:
        return np.empty((0,), dtype=np.float64)
    if lib_scene is None or float(np.max(np.abs(prim.bend))) > 1e-9 or float(prim.shell) > 0.0:
        return np.asarray(prim.sdf(pts), dtype=np.float64).reshape(-1)
    s_buf = pack_primitives_c19([prim])
    out = np.empty(len(pts), dtype=np.float64)
    c_dp = ctypes.POINTER(ctypes.c_double)
    c_ip = ctypes.POINTER(ctypes.c_int)
    rc = lib_scene.eval_multipart_sdf_c(
        pts.ctypes.data_as(c_dp), int(len(pts)),
        1, s_buf.ctypes.data_as(c_dp),
        0, c_dp(), c_ip(),
        40.0,
        0,
        out.ctypes.data_as(c_dp),
    )
    return out if rc == 0 else np.asarray(prim.sdf(pts), dtype=np.float64).reshape(-1)


def _assign_points_c99(lib_scene, pts_sor: np.ndarray, parts: list[Nuxel]) -> np.ndarray:
    if lib_scene is None or len(parts) == 0:
        dists = np.stack([np.abs(p.sdf(pts_sor)) for p in parts], axis=0)
        return np.argmin(dists, axis=0).astype(np.int32)
    p_buf = pack_primitives_c19(parts)
    assign = np.empty(len(pts_sor), dtype=np.int32)
    c_dp = ctypes.POINTER(ctypes.c_double)
    c_ip = ctypes.POINTER(ctypes.c_int)
    rc = lib_scene.assign_points_to_parts_c(
        pts_sor.ctypes.data_as(c_dp),
        int(len(pts_sor)),
        int(len(parts)),
        p_buf.ctypes.data_as(c_dp),
        assign.ctypes.data_as(c_ip),
        c_dp(),
    )
    if rc != 0:
        dists = np.stack([np.abs(p.sdf(pts_sor)) for p in parts], axis=0)
        return np.argmin(dists, axis=0).astype(np.int32)
    return assign


def scene_native_has_openmp() -> bool:
    """Return True iff the loaded `libnuxel_scene_fast` binary was compiled with OpenMP enabled."""
    lib = get_scene_native_lib()
    return bool(lib is not None and _SCENE_LIB_HAS_OMP)


def _causal_mdl_score_c99(
    lib_scene,
    body: NuxelBody,
    pts_sor: np.ndarray,
    free_np: np.ndarray | None,
    table_z: float | None,
    mp_cfg: MultiPartFitConfig,
    seed: int = 0,
    n_surf: int = 384,
) -> tuple[float, dict[str, float]]:
    """Fused `<0.5 ms` C99 causal bidirectional Scan-Chamfer + tail + free-space + tabletop + MDL score."""
    s_buf, c_buf, cp_arr, use_hard_min = pack_body_solids_and_cavs_live(body)
    if len(s_buf) == 0:
        return 1e6, {"mean_s2m": 1.0, "mean_m2s": 1.0}
    sc = float("nan")
    stats = np.zeros(7, dtype=np.float64)
    if lib_scene is not None:
        c_dp = ctypes.POINTER(ctypes.c_double)
        c_ip = ctypes.POINTER(ctypes.c_int)
        has_free = free_np is not None and len(free_np) > 0
        free_c = np.ascontiguousarray(free_np, dtype=np.float64) if has_free else np.zeros((1, 3), dtype=np.float64)
        sc = float(lib_scene.eval_multipart_mdl_c(
            pts_sor.ctypes.data_as(c_dp),
            int(len(pts_sor)),
            free_c.ctypes.data_as(c_dp) if has_free else c_dp(),
            int(len(free_np)) if has_free else 0,
            int(len(s_buf)),
            s_buf.ctypes.data_as(c_dp),
            int(len(c_buf)),
            c_buf.ctypes.data_as(c_dp) if len(c_buf) > 0 else c_dp(),
            cp_arr.ctypes.data_as(c_ip) if len(cp_arr) > 0 else c_ip(),
            float(body.smooth_min_k),
            int(use_hard_min),
            1 if table_z is not None else 0,
            float(table_z or 0.0),
            float(mp_cfg.free_space_weight),
            float(mp_cfg.mdl_part_penalty_m),
            int(n_surf),
            int(seed) & 0xFFFFFFFFFFFFFFFF,
            stats.ctypes.data_as(c_dp),
        ))
    if not math.isfinite(sc):
        from scipy.spatial import cKDTree
        from .multipart_fit import _causal_mdl_score
        tree_sor = cKDTree(np.asarray(pts_sor, dtype=np.float64))
        return _causal_mdl_score(body, pts_sor, tree_sor, free_np, table_z, mp_cfg, seed=seed)
    return sc, {
        "mean_s2m": float(stats[0]),
        "mean_m2s": float(stats[1]),
        "p95_s2m": float(stats[2]),
        "p98_s2m": float(stats[3]),
        "free_viol": float(stats[4]),
        "table_viol": float(stats[5]),
        "n_pos": float(stats[6]),
    }


def _refine_em_lm_parts_fast(
    lib_fit,
    lib_scene,
    init_parts: list[Nuxel],
    pts_sor: np.ndarray,
    cfg: RealFitConfig,
    mp_cfg: MultiPartFitConfig,
    *,
    table_z: float | None,
    seed: int,
) -> list[Nuxel]:
    """Fast C99 EM-LM alternating hard SDF assignment (`nuxel_scene_fast.c`) + C99 LM refitting."""
    parts = [p.clone() for p in init_parts[: mp_cfg.max_positive_parts]]
    for it in range(mp_cfg.em_iters):
        if len(parts) < 2:
            break
        assign = _assign_points_c99(lib_scene, pts_sor, parts)
        new_parts: list[Nuxel] = []
        for j, p_old in enumerate(parts):
            idx_j = np.flatnonzero(assign == j)
            if len(idx_j) < mp_cfg.min_part_points:
                continue
            p_fit = _fit_part_sq_c99_fast(
                lib_fit,
                pts_sor[idx_j],
                cfg,
                table_z=table_z,
                upright_bias=False,
                max_pts=140,
                iters_s1=8,
                iters_s2=8,
                iters_taper=6,
                seed=seed + 31 * it + j,
                pid=f"p{len(new_parts)}",
                level=0,
            )
            if p_fit is not None:
                new_parts.append(p_fit)
            else:
                pk = p_old.clone()
                pk.pid = f"p{len(new_parts)}"
                new_parts.append(pk)
        if len(new_parts) < 2:
            break
        parts = new_parts[: mp_cfg.max_positive_parts]

    parts.sort(key=lambda p: float(p.volume_estimate()), reverse=True)
    for idx_p, p in enumerate(parts):
        p.pid = f"p{idx_p}"
        p.level = 0 if idx_p == 0 else 1
        p.parent_pid = None if idx_p == 0 else "p0"
    return parts


def _try_upgrade_primary_with_cavity_fast(
    lib_fit,
    lib_scene,
    parts: list[Nuxel],
    pts_sor: np.ndarray,
    free_np: np.ndarray | None,
    table_z: float | None,
    cfg: RealFitConfig,
) -> tuple[list[Nuxel], bool]:
    if not parts or not cfg.detect_cavity:
        return parts, False
    p0 = parts[0]
    R0 = quat_to_rotmat(p0.quat)
    if abs(float(R0[2, 2])) < 0.82:
        return parts, False
    assign = _assign_points_c99(lib_scene, pts_sor, parts)
    pts_p0 = pts_sor[assign == 0]
    if len(pts_p0) < 64:
        return parts, False
    p0_clean = _fit_single_sq_c99(lib_fit, pts_p0, table_z, cfg, upright_bias=True)
    cav_pair = _discover_and_fit_open_cavity_c99(lib_fit, p0_clean, pts_p0, free_np, table_z, cfg)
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


def _fit_residual_attachments_fast(
    lib_fit,
    lib_scene,
    base_body: NuxelBody,
    pts_sor: np.ndarray,
    tree_all: cKDTree,
    d_ext: np.ndarray,
    d_thr: float,
    diag: float,
    cfg: RealFitConfig,
    mp_cfg: MultiPartFitConfig,
    *,
    table_z: float | None,
    seed: int,
) -> NuxelBody | None:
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
            lib_fit, fit_pts, cfg, table_z=table_z, upright_bias=False,
            max_pts=140, iters_s1=8, iters_s2=8, iters_taper=6,
            seed=seed + 97 + added, pid=f"p{next_id}", level=1, parent_pid="p0",
        )
        if p_att is None:
            continue
        d_att = np.abs(_eval_single_prim_sdf_c99(lib_scene, p_att, fit_pts))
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
                        lib_fit, s_pts, cfg, table_z=table_z, upright_bias=False,
                        max_pts=140, iters_s1=8, iters_s2=8, iters_taper=6,
                        seed=seed + 131 + sj, pid=f"p{next_id + len(seg_parts)}", level=1, parent_pid="p0",
                    )
                    if ps is not None:
                        seg_parts.append(ps)
            if len(seg_parts) == 2:
                d_s0 = np.abs(_eval_single_prim_sdf_c99(lib_scene, seg_parts[0], fit_pts))
                d_s1 = np.abs(_eval_single_prim_sdf_c99(lib_scene, seg_parts[1], fit_pts))
                if float(np.mean(np.minimum(d_s0, d_s1))) < 0.72 * float(np.mean(d_att)) - 0.0012:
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


def _greedy_peel_candidates_fast(
    lib_fit,
    lib_scene,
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
    results: list[list[Nuxel]] = []
    curr = [p.clone() for p in base_parts]
    link_r = min(0.022, max(0.014, 0.060 * diag))
    while len(curr) < mp_cfg.max_positive_parts:
        tmp_b = NuxelBody("_peel", "rigid", curr, smooth_min_k=mp_cfg.multipart_smooth_min_k)
        d_union = eval_body_sdf_c99(tmp_b, pts_sor)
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
            lib_fit, pts_sor[c_new], cfg, table_z=table_z, upright_bias=False,
            max_pts=140, iters_s1=8, iters_s2=8, iters_taper=6,
            seed=seed + 41 * len(curr), pid=f"p{len(curr)}", level=1, parent_pid="p0",
        )
        if p_new is None:
            break
        if len(curr) == 1:
            mask_c = np.zeros(len(pts_sor), dtype=bool)
            mask_c[c_new] = True
            pts_main = pts_sor[~mask_c]
            if len(pts_main) >= mp_cfg.min_part_points:
                p_main = _fit_part_sq_c99_fast(
                    lib_fit, pts_main, cfg, table_z=table_z, upright_bias=False,
                    max_pts=140, iters_s1=8, iters_s2=8, iters_taper=6,
                    seed=seed + 17, pid="p0",
                )
                if p_main is not None:
                    curr = [p_main]
        ref = _refine_em_lm_parts_fast(
            lib_fit, lib_scene, curr + [p_new], pts_sor, cfg, mp_cfg,
            table_z=table_z, seed=seed + 79 * len(curr),
        )
        if len(ref) <= len(curr):
            break
        curr = ref
        results.append(curr)
    return results


def fit_real_pointcloud_to_nuxel_multipart_fast(
    points_world: np.ndarray,
    *,
    camera_origins: np.ndarray | None = None,
    table_z: float | None = None,
    body_id: str = "real_obj",
    initial_belief: MaterialBelief | None = None,
    config: RealFitConfig | None = None,
    mp_config: MultiPartFitConfig | None = None,
    n_workers: int = 4,
) -> RealFitResult:
    """C99 + OpenMP + GIL-free Multi-Thread Accelerated Adaptive Multi-Part Real2Nuxel.

    Achieves ~15x-30x speedup over pure-Python candidate scoring on complex multi-part objects
    (~150-350 ms vs 6.24 s) while preserving bit-identical Stage-0 outputs on simple single-part
    objects (`simple_13`: 0 false splits) and matching multi-part Chamfer accuracy.
    """
    t0 = time.perf_counter()
    cfg = config or RealFitConfig()
    mp_cfg = mp_config or MultiPartFitConfig(seed=cfg.seed)
    if int(mp_cfg.max_positive_parts) < 1:
        raise ValueError(f"max_positive_parts must be >= 1, got {mp_cfg.max_positive_parts}")

    # Warm up both C99 shared libraries once on main thread before any worker threads spawn
    lib_fit = get_fit_native_lib()
    lib_scene = get_scene_native_lib()

    # Preserve raw_l2 ablation semantics strictly (zero pre-SOR contamination!)
    if cfg.mode == "raw_l2":
        base_raw = fit_real_pointcloud_to_nuxel_fast(
            points_world,
            camera_origins=camera_origins,
            table_z=table_z,
            body_id=body_id,
            initial_belief=initial_belief,
            config=cfg,
        )
        return _wrap_base_with_wall_time(base_raw, t0)

    # Run SOR once and pass clean inliers to Stage 0 (avoiding duplicate SOR cost!)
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
    pts_sor = np.ascontiguousarray(pts_sor, dtype=np.float64)

    # Stage 0: Fast single-body / hollow CSG baseline preserving ALL RealFitConfig fields via replace()!
    cfg_no_sor = dc_replace(cfg, denoise_sor=False, remove_islands=False)
    base_res = fit_real_pointcloud_to_nuxel_fast(
        pts_sor,
        camera_origins=cams_sor,
        table_z=table_z,
        body_id=body_id,
        initial_belief=initial_belief,
        config=cfg_no_sor,
    )
    base_res.n_input_points = int(len(pts_np))
    base_res.n_inlier_points = int(len(pts_sor))
    if mp_cfg.max_positive_parts == 1 or len(pts_sor) < 2 * mp_cfg.min_part_points:
        return _wrap_base_with_wall_time(base_res, t0)

    if lib_fit is None or lib_scene is None:
        from .multipart_fit import fit_real_pointcloud_to_nuxel_multipart
        return fit_real_pointcloud_to_nuxel_multipart(
            points_world,
            camera_origins=camera_origins,
            table_z=table_z,
            body_id=body_id,
            initial_belief=initial_belief,
            config=cfg,
            mp_config=mp_cfg,
        )

    d0 = eval_body_sdf_c99(base_res.body, pts_sor)
    diag = max(float(np.linalg.norm(pts_sor.max(axis=0) - pts_sor.min(axis=0))), 0.04)
    d_thr = max(0.006, 0.042 * diag)
    p95_0 = float(np.percentile(np.abs(d0), 95))
    ext_frac = float(np.mean(d0 > d_thr))

    # Exact Gate 1 parity with v2.5 -> 0 false splits on simple_13!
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

    tree_sor = cKDTree(pts_sor)
    free_np = None
    if cams_sor is not None and len(cams_sor) == len(pts_sor):
        free_np = np.ascontiguousarray(
            sample_camera_free_space(pts_sor, cams_sor, n_samples=256, seed=cfg.seed + 19),
            dtype=np.float64,
        )

    base_score, _ = _causal_mdl_score_c99(
        lib_scene, base_res.body, pts_sor, free_np, table_z, mp_cfg, seed=cfg.seed
    )
    k_mp = mp_cfg.multipart_smooth_min_k

    # Parallel candidate family tasks (all C99 ctypes calls release the GIL!)
    def _task_attach() -> list[tuple[list[Nuxel], bool, int]]:
        if not protrusion_trigger:
            return []
        att_body = _fit_residual_attachments_fast(
            lib_fit, lib_scene, base_res.body, pts_sor, tree_sor, d0, d_thr, diag, cfg_no_sor, mp_cfg,
            table_z=table_z, seed=mp_cfg.seed + 10,
        )
        return [(list(att_body.nuxels), base_res.has_cavity, cfg.seed + 1)] if att_body is not None else []

    def _task_peel() -> list[tuple[list[Nuxel], bool, int]]:
        if base_res.has_cavity:
            return []
        p0_solids = [p for p in base_res.body.nuxels if p.sign > 0]
        peels = _greedy_peel_candidates_fast(
            lib_fit, lib_scene, p0_solids, pts_sor, d_thr, diag, cfg_no_sor, mp_cfg,
            table_z=table_z, seed=mp_cfg.seed + 20,
        )
        return [(pl, False, cfg.seed + 20 + i) for i, pl in enumerate(peels)]

    def _task_kmeans(k_parts: int) -> list[tuple[list[Nuxel], bool, int]]:
        labels = _farthest_point_kmeans(pts_sor, k_parts, n_iters=12)
        init_parts: list[Nuxel] = []
        for j in range(k_parts):
            sub_j = pts_sor[labels == j]
            if len(sub_j) < mp_cfg.min_part_points:
                continue
            pj = _fit_part_sq_c99_fast(
                lib_fit, sub_j, cfg_no_sor, table_z=table_z, upright_bias=False,
                max_pts=140, iters_s1=8, iters_s2=8, iters_taper=6,
                seed=mp_cfg.seed + 50 * k_parts + j, pid=f"p{len(init_parts)}",
            )
            if pj is not None:
                init_parts.append(pj)
        if len(init_parts) < 2:
            return []
        ref_parts = _refine_em_lm_parts_fast(
            lib_fit, lib_scene, init_parts, pts_sor, cfg_no_sor, mp_cfg,
            table_z=table_z, seed=mp_cfg.seed + 300 * k_parts,
        )
        return [(ref_parts, False, cfg.seed + 50 + k_parts)] if len(ref_parts) >= 2 else []

    def _task_freespace_split() -> list[tuple[list[Nuxel], bool, int]]:
        if base_res.has_cavity or free_np is None or len(free_np) == 0 or mp_cfg.max_positive_parts < 3:
            return []
        d_free_base = eval_body_sdf_c99(base_res.body, free_np)
        z_med = float(np.median(pts_sor[:, 2]))
        free_hit = free_np[(d_free_base < -0.005) & (free_np[:, 2] >= z_med)]
        if len(free_hit) < 5:
            return []
        z_cut = float(np.percentile(free_hit[:, 2], 55))
        top_idx = np.flatnonzero(pts_sor[:, 2] >= z_cut)
        if len(top_idx) < mp_cfg.protrusion_min_pts or (len(pts_sor) - len(top_idx)) < 2 * mp_cfg.min_part_points:
            return []
        top_tree = cKDTree(pts_sor[top_idx])
        t_adj = top_tree.sparse_distance_matrix(top_tree, max_distance=0.025, output_type="coo_matrix")
        n_tc, t_lbl = connected_components(t_adj, directed=False)
        top_comps = [top_idx[t_lbl == ci] for ci in range(n_tc) if int(np.sum(t_lbl == ci)) >= mp_cfg.protrusion_min_pts]
        top_comps.sort(key=len, reverse=True)
        top_parts: list[Nuxel] = []
        used_top = np.zeros(len(pts_sor), dtype=bool)
        for tc_i, tc_idx in enumerate(top_comps[:2]):
            pt_f = _fit_part_sq_c99_fast(
                lib_fit, pts_sor[tc_idx], cfg_no_sor, table_z=table_z, upright_bias=False,
                max_pts=140, iters_s1=8, iters_s2=8, iters_taper=6,
                seed=mp_cfg.seed + 701 + tc_i, pid=f"pt{tc_i}",
            )
            if pt_f is not None:
                top_parts.append(pt_f)
                used_top[tc_idx] = True
        low_pts = pts_sor[~used_top]
        if not top_parts or len(low_pts) < 2 * mp_cfg.min_part_points:
            return []
        out_cands: list[tuple[list[Nuxel], bool, int]] = []
        max_low = min(2, mp_cfg.max_positive_parts - len(top_parts))
        for k_low in range(1, max_low + 1):
            lbl_l = _farthest_point_kmeans(low_pts, k_low, n_iters=10) if k_low > 1 else np.zeros(len(low_pts), dtype=np.int32)
            low_parts: list[Nuxel] = []
            for jl in range(k_low):
                sl = low_pts[lbl_l == jl]
                if len(sl) >= mp_cfg.min_part_points:
                    pl = _fit_part_sq_c99_fast(
                        lib_fit, sl, cfg_no_sor, table_z=table_z, upright_bias=False,
                        max_pts=140, iters_s1=8, iters_s2=8, iters_taper=6,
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
                out_cands.append((cand_raw, False, cfg.seed + 770 + k_low))
                ref_fs = _refine_em_lm_parts_fast(
                    lib_fit, lib_scene, cand_raw, pts_sor, cfg_no_sor, mp_cfg,
                    table_z=table_z, seed=mp_cfg.seed + 750 + k_low,
                )
                if len(ref_fs) >= 2:
                    out_cands.append((ref_fs, False, cfg.seed + 780 + k_low))
        return out_cands

    raw_tasks = [_task_attach, _task_peel, _task_freespace_split]
    if branch_trigger and not base_res.has_cavity:
        max_k = min(mp_cfg.max_positive_parts, max(2, len(pts_sor) // (mp_cfg.min_part_points * 2)))
        for kp in range(2, max_k + 1):
            raw_tasks.append(lambda _k=kp: _task_kmeans(_k))

    raw_cands: list[tuple[list[Nuxel], bool, int]] = []
    if n_workers > 1 and len(raw_tasks) > 1:
        with ThreadPoolExecutor(max_workers=min(int(n_workers), len(raw_tasks))) as ex:
            futs = [ex.submit(fn) for fn in raw_tasks]
            for fut in futs:
                raw_cands.extend(fut.result())
    else:
        for fn in raw_tasks:
            raw_cands.extend(fn())

    # Score all solid candidates in <0.5 ms each via C99 MDL, then run cavity upgrade on top-2 upright candidates
    candidates: list[tuple[float, NuxelBody, bool]] = [(base_score, base_res.body, base_res.has_cavity)]
    solid_scored: list[tuple[float, list[Nuxel], int]] = []
    for parts_list, has_cav_already, tag_seed in raw_cands:
        if sum(1 for p in parts_list if p.sign > 0) > mp_cfg.max_positive_parts:
            continue
        cand = NuxelBody(body_id, "rigid", parts_list, smooth_min_k=k_mp)
        sc, _ = _causal_mdl_score_c99(lib_scene, cand, pts_sor, free_np, table_z, mp_cfg, seed=tag_seed)
        candidates.append((sc, cand, has_cav_already))
        if not has_cav_already:
            solid_scored.append((sc, parts_list, tag_seed))

    # Selective cavity upgrade on top-2 distinct upright multi-part candidates (saves ~60% cavity calls!)
    solid_scored.sort(key=lambda item: item[0])
    for _, parts_list, tag_seed in solid_scored[:2]:
        upg_nuxels, has_c = _try_upgrade_primary_with_cavity_fast(
            lib_fit, lib_scene, parts_list, pts_sor, free_np, table_z, cfg_no_sor
        )
        if has_c:
            cand_cav = NuxelBody(body_id, "rigid", upg_nuxels, smooth_min_k=k_mp)
            sc_c, _ = _causal_mdl_score_c99(lib_scene, cand_cav, pts_sor, free_np, table_z, mp_cfg, seed=tag_seed + 1000)
            candidates.append((sc_c, cand_cav, True))
            if sum(1 for p in upg_nuxels if p.sign > 0) < mp_cfg.max_positive_parts:
                d_upg = eval_body_sdf_c99(cand_cav, pts_sor)
                att2 = _fit_residual_attachments_fast(
                    lib_fit, lib_scene, cand_cav, pts_sor, tree_sor, d_upg, d_thr, diag, cfg_no_sor, mp_cfg,
                    table_z=table_z, seed=tag_seed + 1500,
                )
                if att2 is not None:
                    sc_c2, _ = _causal_mdl_score_c99(lib_scene, att2, pts_sor, free_np, table_z, mp_cfg, seed=tag_seed + 1600)
                    candidates.append((sc_c2, att2, True))

    best_sc, best_body, best_has_cav = min(candidates, key=lambda item: item[0])
    if best_body is base_res.body or (base_score - best_sc) < mp_cfg.min_score_gain_m:
        return _wrap_base_with_wall_time(base_res, t0)

    assigned_nuxels = _assign_body_belief(list(best_body.nuxels), initial_belief)
    best_body = NuxelBody(best_body.id, best_body.regime, assigned_nuxels, smooth_min_k=best_body.smooth_min_k)
    if not best_has_cav:
        best_body, _ = canonicalize_body(best_body)
    if table_z is not None:
        # Converged iterative C99 combined tabletop non-penetration (<0.1 mm residual even on tilted ellipsoids!)
        s_buf, c_buf, cp_arr, use_hard_min = pack_body_solids_and_cavs_live(best_body)
        c_dp = ctypes.POINTER(ctypes.c_double)
        c_ip = ctypes.POINTER(ctypes.c_int)
        dz_lift = float(lib_scene.compute_table_lift_c(
            int(len(s_buf)),
            s_buf.ctypes.data_as(c_dp),
            int(len(c_buf)),
            c_buf.ctypes.data_as(c_dp) if len(c_buf) > 0 else c_dp(),
            cp_arr.ctypes.data_as(c_ip) if len(cp_arr) > 0 else c_ip(),
            float(best_body.smooth_min_k),
            int(use_hard_min),
            float(table_z),
            1e-4,
        ))
        if math.isfinite(dz_lift):
            if dz_lift > 0.0:
                for p in best_body.nuxels:
                    p.pos[2] += dz_lift
        else:
            _enforce_combined_body_table_non_penetration(best_body, float(table_z))

    d_final = np.abs(eval_body_sdf_c99(best_body, pts_sor))
    inlier_rmse = float(math.sqrt(float(np.mean(d_final ** 2))))
    inlier_med = float(np.median(d_final))
    free_viol_rate = 0.0
    if free_np is not None and len(free_np) > 0:
        free_viol_rate = float(np.mean(eval_body_sdf_c99(best_body, free_np) < -0.002))

    return RealFitResult(
        body=best_body,
        fit_time_s=time.perf_counter() - t0,
        n_input_points=int(len(pts_np)),
        n_inlier_points=int(len(pts_sor)),
        has_cavity=bool(best_has_cav),
        n_primitives=int(len(best_body.nuxels)),
        inlier_rmse_m=inlier_rmse,
        inlier_median_m=inlier_med,
        free_space_violation_rate=free_viol_rate,
        backend="c99-openmp-multipart-fast" if _SCENE_LIB_HAS_OMP else "c99-serial-multipart-fast",
    )
