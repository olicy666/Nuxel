"""Scene-Level Multi-Object Cluttered Tabletop Real2Nuxel Engine.

Reconstructs an entire multi-object tabletop point cloud (from noisy multi-view RGB-D depth
scans or 3D Gaussian Splatting `.ply` centers) into a single compact, canonical, MuJoCo-simulatable
`NuxelWorld` on CPU:
  1. Deterministic horizontal tabletop RANSAC plane estimation (`estimate_table_plane_ransac`);
  2. Multi-object instance segmentation via guided instance masks (`fg_instance_ids`) OR
     unsupervised 3D radius-graph connected components for spatially separated objects
     (physically touching objects require instance masks);
  3. Parallel C99 (+ OpenMP) adaptive multi-part `Real2Nuxel` fitting across all foreground bodies
     (`fit_real_pointcloud_to_nuxel_multipart_fast`);
  4. Inter-object static non-penetration projection using exact C99 multi-part SDFs with explicit
     initial/remaining/resolved overlap telemetry (`resolve_scene_interpenetrations_detailed`);
  5. Canonical tabletop `NuxelWorld` assembly with fixed table support + all multi-part/hollow
     dynamic bodies ready for `compile_to_mujoco_xml()`.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace as dc_replace
import math
import time
from typing import Any

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .fast_fit import get_fit_native_lib
from .field import PhysicsField
from .multipart_fast import eval_body_sdf_c99, fit_real_pointcloud_to_nuxel_multipart_fast, get_scene_native_lib, scene_native_has_openmp
from .multipart_fit import MultiPartFitConfig
from .primitives import GaussianParam, MaterialBelief, Nuxel, NuxelBody, quat_to_rotmat
from .real_fit import RealFitConfig, RealFitResult
from .world import NuxelWorld


@dataclass
class TablePlaneEstimate:
    """Horizontal tabletop support plane estimated by deterministic RANSAC."""

    table_z: float
    normal: np.ndarray
    xy_min: np.ndarray
    xy_max: np.ndarray
    inlier_mask: np.ndarray
    inlier_count: int


@dataclass
class SceneFitConfig:
    """Configuration for cluttered multi-object tabletop Real2Nuxel reconstruction."""

    table_z_known: float | None = None
    table_z_tol_m: float = 0.008
    ransac_iters: int = 120
    fg_min_height_m: float = 0.006
    cluster_radius_m: float = 0.022
    min_instance_points: int = 36
    max_objects: int = 16
    resolve_overlaps: bool = True
    overlap_margin_m: float = 0.0015
    overlap_iters: int = 8
    n_scene_workers: int = 6
    n_part_workers: int = 2
    default_mass_kg: float = 0.25
    seed: int = 0
    real_fit_config: RealFitConfig = field(default_factory=lambda: RealFitConfig(sor_sigma=3.8))
    mp_config: MultiPartFitConfig = field(default_factory=MultiPartFitConfig)


@dataclass
class SceneFitResult:
    """Complete output of cluttered multi-object tabletop Real2Nuxel reconstruction."""

    world: NuxelWorld
    table_plane: TablePlaneEstimate
    object_results: list[RealFitResult]
    object_point_counts: list[int]
    fit_time_s: float
    plane_time_s: float
    segment_time_s: float
    objects_fit_time_s: float
    deoverlap_time_s: float
    n_input_points: int
    n_foreground_points: int
    n_objects: int
    interpenetration_resolved_mm: float
    interpenetration_initial_mm: float = 0.0
    interpenetration_remaining_mm: float = 0.0
    interpenetration_unresolved_pairs: int = 0
    interpenetration_converged: bool = True
    backend: str = "unknown"


def _is_background_label(raw_id: Any) -> bool:
    if raw_id is None:
        return True
    if isinstance(raw_id, (bool, np.bool_)):
        return not bool(raw_id)
    if isinstance(raw_id, (int, float, np.integer, np.floating)):
        v = float(raw_id)
        return (not math.isfinite(v)) or v <= 0.0
    s = str(raw_id).strip()
    return (not s) or s in ("table", "background", "0", "0.0", "-1")


def estimate_table_plane_ransac(
    points: np.ndarray,
    *,
    table_z_known: float | None = None,
    z_tol_m: float = 0.008,
    n_iters: int = 120,
    seed: int = 0,
) -> TablePlaneEstimate:
    """Estimate horizontal tabletop plane `z = table_z` from a 3D scene point cloud."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    finite_mask = np.all(np.isfinite(pts), axis=1)
    pts_fin = pts[finite_mask]
    if len(pts_fin) == 0:
        return TablePlaneEstimate(
            table_z=float(table_z_known or 0.0),
            normal=np.array([0.0, 0.0, 1.0], dtype=np.float64),
            xy_min=np.array([-0.4, -0.4], dtype=np.float64),
            xy_max=np.array([0.4, 0.4], dtype=np.float64),
            inlier_mask=np.zeros((len(pts),), dtype=bool),
            inlier_count=0,
        )

    if table_z_known is not None:
        tz = float(table_z_known)
        inliers = finite_mask & (np.abs(pts[:, 2] - tz) <= z_tol_m)
        ref = pts[inliers] if int(np.sum(inliers)) >= 16 else pts_fin
        xy_min = ref[:, :2].min(axis=0)
        xy_max = ref[:, :2].max(axis=0)
        return TablePlaneEstimate(
            table_z=tz,
            normal=np.array([0.0, 0.0, 1.0], dtype=np.float64),
            xy_min=xy_min,
            xy_max=xy_max,
            inlier_mask=inliers,
            inlier_count=int(np.sum(inliers)),
        )

    z_all = pts_fin[:, 2]
    z_cut = float(np.percentile(z_all, 45))
    low_idx = np.flatnonzero(z_all <= z_cut + 0.02)
    if len(low_idx) < 8:
        low_idx = np.arange(len(pts_fin))
    rng = np.random.default_rng(seed)
    n_cand = min(int(n_iters), len(low_idx))
    cand_z = z_all[rng.choice(low_idx, size=n_cand, replace=False)]

    hist_counts, hist_edges = np.histogram(z_all[low_idx], bins=min(48, max(8, len(low_idx) // 16)))
    top_bins = np.argsort(hist_counts)[::-1][:4]
    bin_centers = 0.5 * (hist_edges[top_bins] + hist_edges[top_bins + 1])
    cand_all = np.concatenate([cand_z, bin_centers])

    best_z = float(np.percentile(z_all, 5))
    best_cnt = -1
    for zc in cand_all:
        cnt = int(np.sum(np.abs(z_all - zc) <= z_tol_m))
        if cnt > best_cnt:
            best_cnt = cnt
            best_z = float(zc)

    inliers_fin = np.abs(z_all - best_z) <= z_tol_m
    if int(np.sum(inliers_fin)) >= 16:
        best_z = float(np.median(z_all[inliers_fin]))
    inliers = finite_mask & (np.abs(pts[:, 2] - best_z) <= z_tol_m)
    ref = pts[inliers] if int(np.sum(inliers)) >= 16 else pts_fin
    return TablePlaneEstimate(
        table_z=best_z,
        normal=np.array([0.0, 0.0, 1.0], dtype=np.float64),
        xy_min=ref[:, :2].min(axis=0),
        xy_max=ref[:, :2].max(axis=0),
        inlier_mask=inliers,
        inlier_count=int(np.sum(inliers)),
    )


def segment_cluttered_instances(
    fg_points: np.ndarray,
    *,
    fg_instance_ids: np.ndarray | None = None,
    cluster_radius_m: float = 0.022,
    min_points: int = 36,
    max_objects: int = 16,
) -> list[tuple[str, np.ndarray]]:
    """Segment foreground tabletop points into individual object point index arrays.

    Returns a canonically sorted list of `(label_key, index_array)` pairs.
    When `fg_instance_ids` is provided (e.g. from RGB-D segmentation / SAM2 / dataset masks),
    uses those exact labels cleanly (`id > 0`). Otherwise performs deterministic 3D radius-graph
    connected-component clustering.
    """
    pts = np.asarray(fg_points, dtype=np.float64).reshape(-1, 3)
    if len(pts) < min_points:
        return []

    groups: list[tuple[str, np.ndarray]] = []
    if fg_instance_ids is not None:
        ids = np.asarray(fg_instance_ids).reshape(-1)
        if len(ids) != len(pts):
            raise ValueError(f"fg_instance_ids length {len(ids)} != fg_points length {len(pts)}")
        for raw_id in sorted(set(ids.tolist()), key=lambda x: str(x)):
            if _is_background_label(raw_id):
                continue
            idx = np.flatnonzero(ids == raw_id)
            if len(idx) >= min_points:
                label = str(raw_id) if isinstance(raw_id, str) else f"obj_{int(round(float(raw_id))):02d}"
                groups.append((label, idx))
    else:
        tree = cKDTree(pts)
        adj = tree.sparse_distance_matrix(tree, max_distance=float(cluster_radius_m), output_type="coo_matrix")
        n_comp, labels = connected_components(adj, directed=False)
        raw_clusters: list[tuple[tuple[float, float, float], np.ndarray]] = []
        for cid in range(n_comp):
            idx = np.flatnonzero(labels == cid)
            if len(idx) < min_points:
                continue
            c_xyz = pts[idx].mean(axis=0)
            raw_clusters.append(((float(c_xyz[0]), float(c_xyz[1]), float(c_xyz[2])), idx))
        # Sort by point count descending up to max_objects, then canonically by (x, y)
        raw_clusters.sort(key=lambda item: len(item[1]), reverse=True)
        raw_clusters = raw_clusters[:max_objects]
        raw_clusters.sort(key=lambda item: (round(item[0][0], 3), round(item[0][1], 3)))
        for k, (_, idx) in enumerate(raw_clusters):
            groups.append((f"obj_{k:02d}", idx))

    if len(groups) > max_objects:
        groups.sort(key=lambda item: len(item[1]), reverse=True)
        groups = groups[:max_objects]
    return groups


def resolve_scene_interpenetrations_detailed(
    bodies: list[NuxelBody],
    *,
    margin_m: float = 0.0015,
    max_iters: int = 16,
) -> dict[str, Any]:
    """Resolve pairwise horizontal interpenetration between reconstructed dynamic bodies via C99 SDFs.

    Returns exact telemetry dict: `initial_overlap_mm`, `remaining_overlap_mm`, `resolved_mm`,
    `unresolved_pairs`, and `converged`.
    """
    if len(bodies) < 2:
        return {
            "initial_overlap_mm": 0.0,
            "remaining_overlap_mm": 0.0,
            "resolved_mm": 0.0,
            "unresolved_pairs": 0,
            "converged": True,
        }

    def _body_surface_probe_pts(body: NuxelBody) -> np.ndarray:
        pts_list = []
        for p in body.nuxels:
            if p.sign <= 0:
                continue
            pts_list.append(p.sample_surface_points(192, seed=7))
            pts_list.append(np.asarray(p.pos, dtype=np.float64).reshape(1, 3))
        return np.concatenate(pts_list, axis=0) if pts_list else np.zeros((0, 3), dtype=np.float64)

    def _pair_directed_probes(body_a: NuxelBody, body_b: NuxelBody, ca: np.ndarray, cb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Generate exact inter-body 3D, horizontal XY, and primitive-local-axis radial surface probes.

        Includes projections orthogonal to every solid & cavity primitive's local symmetry axis (`R_p[:, 2]`)
        evaluated at the opposing primitive's axial height, guaranteeing exact contact-line probes even for
        arbitrarily tilted hollow vessels and shallow sub-millimeter off-axis wall penetrations.
        """
        d_vec = cb - ca
        d_norm = float(np.linalg.norm(d_vec))
        dirs_u: list[np.ndarray] = [np.array([1.0, 0.0, 0.0], dtype=np.float64) if d_norm < 1e-9 else (d_vec / d_norm)]

        def _add_dir(u_raw: np.ndarray) -> None:
            un = float(np.linalg.norm(u_raw))
            if un <= 1e-9:
                return
            u = u_raw / un
            for prev in dirs_u:
                if abs(float(np.dot(prev, u))) > 0.9995:
                    return
            dirs_u.append(u)

        _add_dir(np.array([d_vec[0], d_vec[1], 0.0], dtype=np.float64))

        pa_extra: list[np.ndarray] = []
        pb_extra: list[np.ndarray] = []

        def _add_local_radial_probes(src_body: NuxelBody, dst_body: NuxelBody, out_src: list[np.ndarray]) -> None:
            dst_solids = [q for q in dst_body.nuxels if q.sign > 0]
            if not dst_solids:
                return
            for p in src_body.nuxels:
                R_p = quat_to_rotmat(np.asarray(p.quat, dtype=np.float64))
                c_p = np.asarray(p.pos, dtype=np.float64)
                r_hi = float(np.linalg.norm(p.size)) * 1.5
                ax = R_p[:, 2]
                for q in dst_solids:
                    dv = np.asarray(q.pos, dtype=np.float64) - c_p
                    proj = float(np.dot(dv, ax))
                    v_rad = dv - proj * ax
                    vn = float(np.linalg.norm(v_rad))
                    if vn <= 1e-9:
                        continue
                    u_rad = v_rad / vn
                    _add_dir(u_rad)
                    # Shoot radial probe at q's exact axial height along p's local Z-axis (catches tilted cavity walls!)
                    c_proj = c_p + proj * ax
                    if float(p.sdf(c_proj)) <= 0.0:
                        lo, hi = 0.0, r_hi
                        for _ in range(18):
                            mid = 0.5 * (lo + hi)
                            if float(p.sdf(c_proj + mid * u_rad)) <= 0.0:
                                lo = mid
                            else:
                                hi = mid
                        out_src.append(c_proj + lo * u_rad)

        _add_local_radial_probes(body_a, body_b, pa_extra)
        _add_local_radial_probes(body_b, body_a, pb_extra)

        for u in dirs_u:
            for p in body_a.nuxels:
                if p.sign <= 0:
                    continue
                c = np.asarray(p.pos, dtype=np.float64)
                r_hi = float(np.linalg.norm(p.size)) * 1.5
                for sgn in (1.0, -1.0):
                    lo, hi = 0.0, r_hi
                    for _ in range(18):
                        mid = 0.5 * (lo + hi)
                        if float(p.sdf(c + sgn * mid * u)) <= 0.0:
                            lo = mid
                        else:
                            hi = mid
                    pa_extra.append(c + sgn * lo * u)
            for p in body_b.nuxels:
                if p.sign <= 0:
                    continue
                c = np.asarray(p.pos, dtype=np.float64)
                r_hi = float(np.linalg.norm(p.size)) * 1.5
                for sgn in (1.0, -1.0):
                    lo, hi = 0.0, r_hi
                    for _ in range(18):
                        mid = 0.5 * (lo + hi)
                        if float(p.sdf(c + sgn * mid * u)) <= 0.0:
                            lo = mid
                        else:
                            hi = mid
                    pb_extra.append(c + sgn * lo * u)
        pa_arr = np.asarray(pa_extra, dtype=np.float64) if pa_extra else np.zeros((0, 3), dtype=np.float64)
        pb_arr = np.asarray(pb_extra, dtype=np.float64) if pb_extra else np.zeros((0, 3), dtype=np.float64)
        return pa_arr, pb_arr

    def _sdf_grad_3d(body: NuxelBody, x: np.ndarray, eps: float = 1e-4) -> np.ndarray:
        probes = np.array([
            [x[0] + eps, x[1], x[2]],
            [x[0] - eps, x[1], x[2]],
            [x[0], x[1] + eps, x[2]],
            [x[0], x[1] - eps, x[2]],
            [x[0], x[1], x[2] + eps],
            [x[0], x[1], x[2] - eps],
        ], dtype=np.float64)
        vals = eval_body_sdf_c99(body, probes)
        return np.array([
            (vals[0] - vals[1]) / (2.0 * eps),
            (vals[2] - vals[3]) / (2.0 * eps),
            (vals[4] - vals[5]) / (2.0 * eps),
        ], dtype=np.float64)

    def _sdf_grad_xy(body: NuxelBody, x: np.ndarray, eps: float = 1e-4) -> np.ndarray:
        g3 = _sdf_grad_3d(body, x, eps=eps)
        return g3[:2]

    def _tr_minimax_step(di: float, dj: float, gi: np.ndarray, gj: np.ndarray, radius: float) -> tuple[np.ndarray, float]:
        """Exact closed-form trust-region step minimizing max(di + gi.s, dj + gj.s) s.t. ||s|| <= radius."""
        ni = float(np.linalg.norm(gi))
        nj = float(np.linalg.norm(gj))
        if ni > 1e-9:
            si = -(radius / ni) * gi
            fi_si = di + float(np.dot(gi, si))
            fj_si = dj + float(np.dot(gj, si))
            if fj_si <= fi_si + 1e-12:
                return si, fi_si
        if nj > 1e-9:
            sj = -(radius / nj) * gj
            fi_sj = di + float(np.dot(gi, sj))
            fj_sj = dj + float(np.dot(gj, sj))
            if fi_sj <= fj_sj + 1e-12:
                return sj, fj_sj
        # Active-ridge step: (gi - gj).s = -(di - dj), then descend along ridge tangent
        w = gi - gj
        wn2 = float(np.dot(w, w))
        if wn2 <= 1e-14:
            g_avg = 0.5 * (gi + gj)
            gna = float(np.linalg.norm(g_avg))
            if gna <= 1e-9:
                return np.zeros(3, dtype=np.float64), max(di, dj)
            s = -(radius / gna) * g_avg
            return s, max(di + float(np.dot(gi, s)), dj + float(np.dot(gj, s)))
        s_perp = -((di - dj) / wn2) * w
        sp_norm = float(np.linalg.norm(s_perp))
        if sp_norm >= radius:
            s = (radius / sp_norm) * s_perp
            return s, max(di + float(np.dot(gi, s)), dj + float(np.dot(gj, s)))
        g_tan = gi - (float(np.dot(gi, w)) / wn2) * w
        gt_norm = float(np.linalg.norm(g_tan))
        if gt_norm > 1e-9:
            rem = math.sqrt(max(radius * radius - sp_norm * sp_norm, 0.0))
            s = s_perp - (rem / gt_norm) * g_tan
        else:
            s = s_perp
        return s, max(di + float(np.dot(gi, s)), dj + float(np.dot(gj, s)))

    def _refine_local_contact_witness(bi: NuxelBody, bj: NuxelBody, seeds: np.ndarray) -> tuple[float, float, np.ndarray | None]:
        """Minimize f(x) = max(sdf_i(x), sdf_j(x)) via exact closed-form trust-region minimax from closest probes.

        Guarantees zero false positives for disjoint bodies (min f(x) >= gap/2 > 0), eliminates ridge
        zig-zagging on arbitrarily tilted curved surfaces, and tracks `best_pen_pt` separately from
        `best_sym_pt` so the returned contact witness matches `best_pen = -(di + dj)` identically.
        """
        if len(seeds) == 0:
            return 0.0, 0.0, None
        best_sym = 0.0
        best_sym_pt: np.ndarray | None = None
        best_pen = 0.0
        best_pen_pt: np.ndarray | None = None
        for x0 in seeds:
            x = x0.copy()
            di = float(eval_body_sdf_c99(bi, x[None, :])[0])
            dj = float(eval_body_sdf_c99(bj, x[None, :])[0])
            f_cur = max(di, dj)
            radius = 0.004
            gi = _sdf_grad_3d(bi, x)
            gj = _sdf_grad_3d(bj, x)
            for _ in range(22):
                if radius < 5e-7:
                    break
                s, f_lin = _tr_minimax_step(di, dj, gi, gj, radius)
                if f_lin >= f_cur - 1e-11:
                    break
                xn = x + s
                din = float(eval_body_sdf_c99(bi, xn[None, :])[0])
                djn = float(eval_body_sdf_c99(bj, xn[None, :])[0])
                fn = max(din, djn)
                if fn < f_cur - 1e-10:
                    x, di, dj, f_cur = xn, din, djn, fn
                    gi = _sdf_grad_3d(bi, x)
                    gj = _sdf_grad_3d(bj, x)
                    radius = min(radius * 1.4, 0.015)
                else:
                    # x unchanged -> reuse (gi, gj) with smaller trust-region radius
                    radius *= 0.45
            if f_cur < 0.0:
                sym = -f_cur
                pen_est = -(di + dj)
                if sym > best_sym:
                    best_sym = sym
                    best_sym_pt = x.copy()
                if pen_est > best_pen:
                    best_pen = pen_est
                    best_pen_pt = x.copy()
        return best_pen, best_sym, (best_pen_pt if best_pen_pt is not None else best_sym_pt)

    def _pair_penetration_and_dir_xy(bi: NuxelBody, bj: NuxelBody, ci: np.ndarray, cj: np.ndarray) -> tuple[float, float, np.ndarray]:
        """Exact triangle-inequality-safe CSG overlap depth, monotone symmetric lens depth, and local contact normal."""
        pts_i = _body_surface_probe_pts(bi)
        pts_j = _body_surface_probe_pts(bj)
        ex_i, ex_j = _pair_directed_probes(bi, bj, ci, cj)
        if len(ex_i) > 0:
            pts_i = np.vstack([pts_i, ex_i]) if len(pts_i) > 0 else ex_i
        if len(ex_j) > 0:
            pts_j = np.vstack([pts_j, ex_j]) if len(pts_j) > 0 else ex_j

        best_pen = 0.0
        best_sym = 0.0
        best_pt: np.ndarray | None = None
        best_src = ""

        # Triangle-inequality bound: for any disjoint pair with gap g > 0, sdf_i(x) + sdf_j(x) >= g,
        # so -sdf_j(x) - max(sdf_i(x), 0) <= -g < 0 -> zero false overlap possible!
        if len(pts_i) > 0:
            di_i = eval_body_sdf_c99(bi, pts_i)
            keep_i = di_i <= 1e-6
            if np.any(keep_i):
                pi_k = pts_i[keep_i]
                di_k = di_i[keep_i]
                dj_k = eval_body_sdf_c99(bj, pi_k)
                pens_i = -dj_k - np.maximum(di_k, 0.0)
                sym_i = float(np.max(np.maximum(np.minimum(-di_k, -dj_k), 0.0)))
                if sym_i > best_sym:
                    best_sym = sym_i
                idx_m = int(np.argmax(pens_i))
                if float(pens_i[idx_m]) > best_pen:
                    best_pen = float(pens_i[idx_m])
                    best_pt = pi_k[idx_m]
                    best_src = "i_in_j"

        if len(pts_j) > 0:
            dj_j = eval_body_sdf_c99(bj, pts_j)
            keep_j = dj_j <= 1e-6
            if np.any(keep_j):
                pj_k = pts_j[keep_j]
                dj_k = dj_j[keep_j]
                di_k = eval_body_sdf_c99(bi, pj_k)
                pens_j = -di_k - np.maximum(dj_k, 0.0)
                sym_j = float(np.max(np.maximum(np.minimum(-di_k, -dj_k), 0.0)))
                if sym_j > best_sym:
                    best_sym = sym_j
                idx_m = int(np.argmax(pens_j))
                if float(pens_j[idx_m]) > best_pen:
                    best_pen = float(pens_j[idx_m])
                    best_pt = pj_k[idx_m]
                    best_src = "j_in_i"

        ts = np.linspace(0.0, 1.0, 9)[:, None]
        seg = ci[None, :] * (1.0 - ts) + cj[None, :] * ts
        di_seg = eval_body_sdf_c99(bi, seg)
        dj_seg = eval_body_sdf_c99(bj, seg)
        both_in = np.minimum(-di_seg, -dj_seg)
        idx_s = int(np.argmax(both_in))
        sym_s = float(max(both_in[idx_s], 0.0))
        if sym_s > best_sym:
            best_sym = sym_s
        if sym_s > best_pen:
            best_pen = sym_s
            best_pt = seg[idx_s]
            best_src = "seg"

        # Continuous local contact extremum search from top-6 closest probes (P1-R5-01: catches arbitrary-angle shallow caps!)
        all_cand_list = []
        if len(pts_i) > 0:
            all_cand_list.append(pts_i)
        if len(pts_j) > 0:
            all_cand_list.append(pts_j)
        all_cand_list.append(seg)
        all_cands = np.vstack(all_cand_list)
        f_all = np.maximum(eval_body_sdf_c99(bi, all_cands), eval_body_sdf_c99(bj, all_cands))
        # Only launch local refinement when bodies are within 12 mm of contact;
        # deduplicate seeds (>= 4 mm apart) so smooth single contacts do not waste 6 identical solves.
        if float(np.min(f_all)) < 0.012:
            near_idx = np.flatnonzero(f_all < 0.012)
            order_near = near_idx[np.argsort(f_all[near_idx])]
            chosen_seeds: list[np.ndarray] = []
            for idx_c in order_near:
                pt_c = all_cands[idx_c]
                if all(float(np.linalg.norm(pt_c - prev_s)) >= 0.004 for prev_s in chosen_seeds):
                    chosen_seeds.append(pt_c)
                    if len(chosen_seeds) >= 4:
                        break
            pen_loc, sym_loc, pt_loc = _refine_local_contact_witness(bi, bj, np.asarray(chosen_seeds, dtype=np.float64))
            if sym_loc > best_sym:
                best_sym = sym_loc
            if pen_loc > best_pen and pt_loc is not None:
                best_pen = pen_loc
                best_pt = pt_loc
                best_src = "seg"

        delta_xy = cj[:2] - ci[:2]
        norm_delta = float(np.linalg.norm(delta_xy))
        fallback_dir = np.array([1.0, 0.0], dtype=np.float64) if norm_delta < 1e-6 else (delta_xy / norm_delta)
        if best_pen <= 0.0 or best_pt is None:
            return 0.0, 0.0, fallback_dir

        if best_src == "j_in_i":
            g_xy = _sdf_grad_xy(bi, best_pt)
        elif best_src == "i_in_j":
            g_xy = -_sdf_grad_xy(bj, best_pt)
        else:
            g_xy = _sdf_grad_xy(bi, best_pt) - _sdf_grad_xy(bj, best_pt)
        gn = float(np.linalg.norm(g_xy))
        dir_xy = (g_xy / gn) if gn > 1e-5 else fallback_dir
        return best_pen, best_sym, dir_xy

    def _body_center_and_radius(body: NuxelBody) -> tuple[np.ndarray, float]:
        solids = [p for p in body.nuxels if p.sign > 0]
        if not solids:
            return np.zeros(3), 0.0
        centers = np.stack([p.pos for p in solids], axis=0)
        c = centers.mean(axis=0)
        r = max(float(np.linalg.norm(p.pos - c) + np.linalg.norm(p.size) * 1.45) for p in solids)
        return c, r

    def _measure_all_overlaps() -> tuple[float, int]:
        max_pen_m = 0.0
        n_bad = 0
        for i in range(len(bodies)):
            ci, ri = _body_center_and_radius(bodies[i])
            for j in range(i + 1, len(bodies)):
                cj, rj = _body_center_and_radius(bodies[j])
                if float(np.linalg.norm(ci - cj)) > (ri + rj + margin_m):
                    continue
                pen, _, _ = _pair_penetration_and_dir_xy(bodies[i], bodies[j], ci, cj)
                if pen > max_pen_m:
                    max_pen_m = pen
                if pen > 1e-4:
                    n_bad += 1
        return max_pen_m * 1000.0, n_bad

    initial_mm, _ = _measure_all_overlaps()
    for _ in range(int(max_iters)):
        any_moved = False
        for i in range(len(bodies)):
            for j in range(i + 1, len(bodies)):
                ci, ri = _body_center_and_radius(bodies[i])
                cj, rj = _body_center_and_radius(bodies[j])
                if float(np.linalg.norm(ci - cj)) > (ri + rj + margin_m):
                    continue
                pen, sym_now, dir_grad = _pair_penetration_and_dir_xy(bodies[i], bodies[j], ci, cj)
                need = pen + margin_m
                if pen <= 1e-5:
                    continue
                score_now = sym_now + 0.1 * pen
                delta_xy = cj[:2] - ci[:2]
                norm_d = float(np.linalg.norm(delta_xy))
                dir_ctr = np.array([1.0, 0.0], dtype=np.float64) if norm_d < 1e-6 else (delta_xy / norm_d)
                step_mag = 0.52 * min(need, 0.025)
                cand_dirs = [dir_grad, dir_ctr, -dir_ctr]
                best_dir = dir_ctr
                best_score = 1e30
                for d_cand in cand_dirs:
                    sh = step_mag * d_cand
                    for p in bodies[i].nuxels:
                        p.pos[0] -= sh[0]
                        p.pos[1] -= sh[1]
                    for p in bodies[j].nuxels:
                        p.pos[0] += sh[0]
                        p.pos[1] += sh[1]
                    ci_t, _ = _body_center_and_radius(bodies[i])
                    cj_t, _ = _body_center_and_radius(bodies[j])
                    pen_after, sym_after, _ = _pair_penetration_and_dir_xy(bodies[i], bodies[j], ci_t, cj_t)
                    for p in bodies[i].nuxels:
                        p.pos[0] += sh[0]
                        p.pos[1] += sh[1]
                    for p in bodies[j].nuxels:
                        p.pos[0] -= sh[0]
                        p.pos[1] -= sh[1]
                    sc_after = sym_after + 0.1 * pen_after
                    if sc_after < best_score - 1e-9:
                        best_score = sc_after
                        best_dir = d_cand
                if best_score >= score_now - 1e-7:
                    continue
                shift = step_mag * best_dir
                for p in bodies[i].nuxels:
                    p.pos[0] -= shift[0]
                    p.pos[1] -= shift[1]
                for p in bodies[j].nuxels:
                    p.pos[0] += shift[0]
                    p.pos[1] += shift[1]
                any_moved = True
        if not any_moved:
            break

    remaining_mm, unresolved_pairs = _measure_all_overlaps()
    return {
        "initial_overlap_mm": float(initial_mm),
        "remaining_overlap_mm": float(remaining_mm),
        "resolved_mm": float(max(0.0, initial_mm - remaining_mm)),
        "unresolved_pairs": int(unresolved_pairs),
        "converged": bool(unresolved_pairs == 0),
    }


def resolve_scene_interpenetrations(
    bodies: list[NuxelBody],
    *,
    margin_m: float = 0.0015,
    max_iters: int = 16,
) -> float:
    """Resolve pairwise horizontal interpenetration; returns actually eliminated overlap (mm)."""
    return float(resolve_scene_interpenetrations_detailed(bodies, margin_m=margin_m, max_iters=max_iters)["resolved_mm"])


def fit_cluttered_scene_to_nuxel(
    points_world: np.ndarray,
    *,
    camera_origins: np.ndarray | None = None,
    instance_ids: np.ndarray | None = None,
    body_id_map: dict[Any, str] | None = None,
    config: SceneFitConfig | None = None,
) -> SceneFitResult:
    """Reconstruct a cluttered multi-object tabletop point cloud into a single canonical `NuxelWorld`.

    Args:
        points_world: `(N, 3)` float64 world-frame 3D points (meters).
        camera_origins: Optional `(N, 3)` sensor origins corresponding to each point (enables
            causal free-space hollow cavity discovery & protrusion checks).
        instance_ids: Optional `(N,)` array of per-point object IDs (`0` / `"table"` / `"background"`
            ignored). If `None`, automatically segments foreground clusters via 3D connected components.
        body_id_map: Optional mapping from raw instance ID to semantic body ID.
        config: Optional `SceneFitConfig`.
    """
    t_total0 = time.perf_counter()
    cfg = config or SceneFitConfig()
    pts = np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
    cams = None if camera_origins is None else np.asarray(camera_origins, dtype=np.float64).reshape(-1, 3)

    # 1. Tabletop plane estimation
    t_p0 = time.perf_counter()
    plane = estimate_table_plane_ransac(
        pts,
        table_z_known=cfg.table_z_known,
        z_tol_m=cfg.table_z_tol_m,
        n_iters=cfg.ransac_iters,
        seed=cfg.seed,
    )
    t_plane = time.perf_counter() - t_p0

    # 2. Foreground extraction & instance segmentation
    t_s0 = time.perf_counter()
    if instance_ids is not None:
        raw_ids = np.asarray(instance_ids).reshape(-1)
        keep = np.array([not _is_background_label(rid) for rid in raw_ids], dtype=bool)
        fg_mask = keep & np.all(np.isfinite(pts), axis=1) & (pts[:, 2] >= plane.table_z - 0.005)
        fg_pts = pts[fg_mask]
        fg_cams = None if cams is None else cams[fg_mask]
        fg_ids = raw_ids[fg_mask]
    else:
        fg_mask = np.all(np.isfinite(pts), axis=1) & (pts[:, 2] > plane.table_z + cfg.fg_min_height_m)
        fg_pts = pts[fg_mask]
        fg_cams = None if cams is None else cams[fg_mask]
        fg_ids = None

    groups = segment_cluttered_instances(
        fg_pts,
        fg_instance_ids=fg_ids,
        cluster_radius_m=cfg.cluster_radius_m,
        min_points=cfg.min_instance_points,
        max_objects=cfg.max_objects,
    )
    t_seg = time.perf_counter() - t_s0

    # 3. Parallel C99 + OpenMP adaptive multi-part reconstruction across all objects in the scene!
    # Warm up both C99 shared libraries once on the main thread before spawning worker threads
    get_fit_native_lib()
    get_scene_native_lib()
    t_fit0 = time.perf_counter()
    causal_belief = MaterialBelief(
        mass_kg=GaussianParam(cfg.default_mass_kg, 0.1 * cfg.default_mass_kg),
        friction=GaussianParam(0.45, 0.08),
        stiffness_npm=GaussianParam(30000.0, 3000.0),
        damping_ratio=GaussianParam(0.65, 0.05),
        yield_force_n=GaussianParam(60.0, 6.0),
    )

    def _fit_one_obj(task_idx: int, label: str, idx_arr: np.ndarray) -> tuple[int, RealFitResult, int]:
        obj_pts = fg_pts[idx_arr]
        obj_cams = None if fg_cams is None else fg_cams[idx_arr]
        bid = label
        if body_id_map:
            if label in body_id_map:
                bid = body_id_map[label]
            elif label.startswith("obj_") and label[4:].isdigit() and int(label[4:]) in body_id_map:
                bid = body_id_map[int(label[4:])]
        rcfg = dc_replace(cfg.real_fit_config, seed=cfg.seed + 97 * task_idx)
        mcfg = dc_replace(cfg.mp_config, seed=cfg.seed + 97 * task_idx)
        # Preserve mid-air height for elevated/floating objects clearly >60 mm above the tabletop
        obj_table_z = None if float(np.min(obj_pts[:, 2])) > float(plane.table_z) + 0.06 else plane.table_z
        res = fit_real_pointcloud_to_nuxel_multipart_fast(
            obj_pts,
            camera_origins=obj_cams,
            table_z=obj_table_z,
            body_id=bid,
            initial_belief=causal_belief,
            config=rcfg,
            mp_config=mcfg,
            n_workers=cfg.n_part_workers,
        )
        return task_idx, res, int(len(idx_arr))

    fitted: list[tuple[int, RealFitResult, int]] = []
    if len(groups) > 1 and cfg.n_scene_workers > 1:
        with ThreadPoolExecutor(max_workers=min(int(cfg.n_scene_workers), len(groups))) as ex:
            futs = [ex.submit(_fit_one_obj, i, lbl, idx) for i, (lbl, idx) in enumerate(groups)]
            for fut in futs:
                fitted.append(fut.result())
    else:
        for i, (lbl, idx) in enumerate(groups):
            fitted.append(_fit_one_obj(i, lbl, idx))
    fitted.sort(key=lambda item: item[0])
    obj_results = [item[1] for item in fitted]
    obj_counts = [item[2] for item in fitted]
    t_objects_fit = time.perf_counter() - t_fit0

    # 4. Pairwise inter-object non-penetration resolution
    t_de0 = time.perf_counter()
    dyn_bodies = [r.body for r in obj_results]
    deov_info = {
        "initial_overlap_mm": 0.0,
        "remaining_overlap_mm": 0.0,
        "resolved_mm": 0.0,
        "unresolved_pairs": 0,
        "converged": True,
    }
    if cfg.resolve_overlaps and len(dyn_bodies) >= 2:
        deov_info = resolve_scene_interpenetrations_detailed(
            dyn_bodies, margin_m=cfg.overlap_margin_m, max_iters=cfg.overlap_iters
        )
    t_deoverlap = time.perf_counter() - t_de0

    # 5. Assemble unified tabletop NuxelWorld
    xy_ctr = 0.5 * (plane.xy_min + plane.xy_max)
    xy_half = np.maximum(0.5 * (plane.xy_max - plane.xy_min) + 0.08, np.array([0.42, 0.34]))
    table_half_z = 0.020
    table_prim = Nuxel(
        pid="table_p0",
        pos=np.array([float(xy_ctr[0]), float(xy_ctr[1]), float(plane.table_z - table_half_z)], dtype=np.float64),
        quat=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        size=np.array([float(xy_half[0]), float(xy_half[1]), table_half_z], dtype=np.float64),
        eps=np.array([0.10, 0.10], dtype=np.float64),
        sign=1,
        level=0,
        belief=MaterialBelief(
            mass_kg=GaussianParam(40.0, 0.5),
            friction=GaussianParam(0.60, 0.05),
            stiffness_npm=GaussianParam(50000.0, 2000.0),
            damping_ratio=GaussianParam(0.70, 0.05),
            yield_force_n=GaussianParam(2000.0, 50.0),
        ),
    )
    table_body = NuxelBody("table", "fixed", [table_prim])
    world = NuxelWorld(
        bodies=[table_body] + dyn_bodies,
        interactions=[],
        field=PhysicsField(),
    )

    backend_name = (
        "c99-openmp-scene-multipart"
        if scene_native_has_openmp()
        else ("c99-scene-multipart" if get_scene_native_lib() is not None else "python-scene-multipart")
    )

    return SceneFitResult(
        world=world,
        table_plane=plane,
        object_results=obj_results,
        object_point_counts=obj_counts,
        fit_time_s=time.perf_counter() - t_total0,
        plane_time_s=t_plane,
        segment_time_s=t_seg,
        objects_fit_time_s=t_objects_fit,
        deoverlap_time_s=t_deoverlap,
        n_input_points=int(len(pts)),
        n_foreground_points=int(len(fg_pts)),
        n_objects=len(dyn_bodies),
        interpenetration_resolved_mm=float(deov_info["resolved_mm"]),
        interpenetration_initial_mm=float(deov_info["initial_overlap_mm"]),
        interpenetration_remaining_mm=float(deov_info["remaining_overlap_mm"]),
        interpenetration_unresolved_pairs=int(deov_info["unresolved_pairs"]),
        interpenetration_converged=bool(deov_info["converged"]),
        backend=backend_name,
    )
