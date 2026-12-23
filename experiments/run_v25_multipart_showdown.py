"""Run Nuxel v2.5 Multi-Part Real2Nuxel Showdown: Suite M-A (24 Real YCB) + Suite M-B (90 Grasp-and-Lift Episodes).

Suite M-A (24 Real Laser-Scanned YCB Objects x 7 Competing 3D Representations):
  - 13 simple v2.4 objects (7 handleless hollow + 6 solid controls) -> proves 13/13 bit-identical zero regression
  - 11 complex multi-part objects (mug, pitcher, skillet, drill, hammer, spatula, bleach, windex, clamp, airplane, wrench)
  - 7 competing representations under 100% unified end-to-end timing, lossless wire serialization (including
    `smooth_min_k` for Nuxel v2.5), object-agnostic causal mass prior (`CAUSAL_PRIOR_MASS_KG = 0.25 kg`),
    surface sampling, and MuJoCo 4.1 physics protocols.

Suite M-B (Zero-Circularity 80 mm Parallel-Jaw Stable Grasp & Lift on Real YCB CoACD GT):
  - 6 wide multi-part real YCB objects x N_per_obj paired episodes (default 15 -> 90 paired episodes)
  - Ground truth = real 4–24-hull CoACD STLs (96 STLs total) in MuJoCo 4.1 with Franka-spec 80.0 mm
    max-opening parallel-jaw gripper (stiff mechanical stop limits + full-trajectory `max_jaw_gap_mm <= 80.5 mm`).
  - Complete 10-method planner cross-ablation (eliminating planner confounding!):
      1. OBB_Analytical              (OBB_SOR + analytical narrowest axis)
      2. OBB_SurfaceThin             (OBB_SOR + shared SurfaceThin planner)
      3. ConvexHull_SurfaceThin      (ConvexHull_SOR + shared SurfaceThin planner)
      4. Single_Analytical           (Real2Nuxel_Single + analytical narrowest axis)
      5. Single_SurfaceThin          (Real2Nuxel_Single + shared SurfaceThin planner)
      6. Voxel_Closed_SurfaceThin    (Voxel_Closed + shared SurfaceThin planner)
      7. Mesh_CoACD_SurfaceThin      (Mesh_CoACD + shared SurfaceThin planner)
      8. Nuxel_MultiPart_SurfaceThin (Real2Nuxel_MultiPart + shared SurfaceThin planner)
      9. Nuxel_MultiPart_TwinSelect  (Real2Nuxel_MultiPart + offline top-4 twin-verified selection,
                                      with guaranteed identical fallback to Nuxel_MultiPart_SurfaceThin)
     10. GT_Oracle_Reference         (noiseless true YCB mesh empirical reference + shared SurfaceThin)
  - Strict physical lift verification: opposing L+R active finger contacts (>0.2 N opposing normal force),
    ZERO table contacts, true mesh lowest vertex >= 35 mm above table, COM lift >= 65 mm, settled speed
    <= 0.15 m/s, AND full-trajectory `max_jaw_gap_mm <= 80.5 mm`.
  - Exact two-sided McNemar (`binomtest`) and exact integer-DP two-sided Wilcoxon signed-rank tests.

Usage:
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python experiments/run_v25_multipart_showdown.py --n-per-obj 15 --workers 22
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.metadata
import io
import json
import math
import os
import platform
import struct
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from scipy.spatial import ConvexHull
from scipy.stats import binomtest, rankdata

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments._provenance import collect_provenance
from nuxel import GaussianParam, MaterialBelief
from nuxel.fast_fit import build_fit_native, fit_real_pointcloud_to_nuxel_fast
from nuxel.multipart_bench import (
    CAUSAL_PRIOR_MASS_KG,
    MULTIPART_11_OBJS,
    MULTIPART_DEFAULT_MASS_KG,
    MULTIPART_GT_OBJS,
    SIMPLE_13_OBJS,
    HandleGraspEpisodeSpec,
    build_mesh_coacd_rep_v25,
    build_voxel_closed_rep_v25,
    eval_grasp_on_gt_coacd,
    extract_nuxel_hybrid_grasp_pool,
    extract_obb_or_single_nuxel_grasp,
    extract_thin_grasp_from_surface,
    generate_suite_mb_specs,
    sample_mesh_parts_surface_v25,
    sample_voxel_surface_v25,
    select_twin_verified_grasp,
    serialize_mesh_v25_wire,
    serialize_nuxel_v25_wire,
)
from nuxel.multipart_fit import (
    _sample_body_surface_fast,
    extract_graspable_subparts,
    fit_real_pointcloud_to_nuxel_multipart,
    sample_body_surface_v25,
)
from nuxel.physai_bench import (
    HOLLOW_YCB_OBJS,
    SOLID_YCB_OBJS,
    estimate_cavity_center_from_voxel_or_mesh,
    eval_nuxel_body_in_mujoco,
    eval_parts_in_mujoco,
    sample_nuxel_mujoco_collision_surface,
)
from nuxel.primitives import NuxelBody
from nuxel.real_fit import (
    RealFitConfig,
    chamfer_distance_and_fscore,
    fit_obb_baseline,
    fit_real_pointcloud_to_nuxel,
    sample_body_surface,
    simulate_rgbd_scan_from_mesh,
    sor_and_island_filter,
)

YCB_ROOT = Path("/media/hznu-303/sde/xfy/physbelief_franka/assets/ycb_habitat/meshes")
OUT_DIR = ROOT / "results_v25_multipart"
GT_CACHE = OUT_DIR / "gt_coacd_cache"

SOLID_MASS_MAP: dict[str, float] = {row[0]: float(row[2]) for row in SOLID_YCB_OBJS}

V25_SOURCE_FILES: tuple[str, ...] = (
    "nuxel/multipart_fit.py",
    "nuxel/multipart_bench.py",
    "experiments/build_v25_multipart_gt_cache.py",
    "experiments/run_v25_multipart_showdown.py",
    "experiments/render_v25_multipart_figures.py",
    "tests/test_v25_multipart.py",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_v25_gt_cache() -> dict[str, Any]:
    """Verify every v2.5 multi-part GT CoACD STL AND every source GLB matches SHA-256 in manifest.json."""
    man_p = GT_CACHE / "manifest.json"
    if not man_p.exists():
        raise FileNotFoundError(f"Missing v2.5 GT CoACD manifest: {man_p}")
    man = json.loads(man_p.read_text())
    verified_stls = 0
    verified_glbs = 0
    for obj in MULTIPART_GT_OBJS:
        entry = man[obj]
        glb_p = YCB_ROOT / entry["source_glb_rel"]
        if not glb_p.exists():
            raise FileNotFoundError(f"Missing source GLB for {obj}: {glb_p}")
        got_glb = _sha256_file(glb_p)
        if got_glb != entry["source_glb_sha256"]:
            raise RuntimeError(f"Source GLB SHA-256 mismatch for {obj}: got {got_glb}, expected {entry['source_glb_sha256']}")
        verified_glbs += 1

        obj_dir = GT_CACHE / obj
        h_map = entry.get("hull_sha256", {})
        if len(h_map) != len(entry["hull_files"]):
            raise RuntimeError(f"GT manifest missing per-STL SHA-256 digests for {obj}")
        for fn in entry["hull_files"]:
            fp = obj_dir / fn
            if not fp.exists():
                raise FileNotFoundError(f"Missing GT CoACD hull STL: {fp}")
            dig = _sha256_file(fp)
            if dig != h_map[fn]:
                raise RuntimeError(f"GT STL SHA-256 mismatch for {fp}")
            verified_stls += 1
    return {
        "manifest_sha256": _sha256_file(man_p),
        "verified_stl_count": verified_stls,
        "verified_source_glb_count": verified_glbs,
    }


def _verify_frozen_history() -> dict[str, Any]:
    """Read-only SHA-256 verification of pre-fixed v2.2/v2.3 AND v2.4 frozen baseline manifests."""
    man_v22 = ROOT / "results_v24_physai" / "v24_frozen_history_manifest.json"
    man_v24 = OUT_DIR / "v25_frozen_v24_manifest.json"
    for mp in (man_v22, man_v24):
        if not mp.exists():
            raise FileNotFoundError(f"Missing pre-run fixed frozen manifest: {mp}")

    def _check_manifest(mp: Path) -> tuple[int, dict[str, Any]]:
        data = json.loads(mp.read_text())
        files_map = data.get("files", {})
        if not files_map:
            raise RuntimeError(f"Empty frozen manifest: {mp}")
        cnt = 0
        for rel, expected in files_map.items():
            p = ROOT / rel
            if not p.exists():
                raise FileNotFoundError(f"Frozen tracked file missing: {p}")
            got_sha = _sha256_file(p)
            got_sz = int(p.stat().st_size)
            if got_sha != expected["sha256"] or got_sz != int(expected["bytes"]):
                raise RuntimeError(f"Frozen file mutated ({rel}): got {got_sha} ({got_sz}B), expected {expected}")
            cnt += 1
        return cnt, files_map

    v22_cnt, _ = _check_manifest(man_v22)
    v24_cnt, v24_map = _check_manifest(man_v24)
    return {
        "v22_v23_manifest_path": str(man_v22.relative_to(ROOT)),
        "v22_v23_manifest_sha256": _sha256_file(man_v22),
        "v22_v23_verified_count": v22_cnt,
        "v24_manifest_path": str(man_v24.relative_to(ROOT)),
        "v24_manifest_sha256": _sha256_file(man_v24),
        "v24_verified_count": v24_cnt,
        "v24_frozen_files": v24_map,
    }


def _collect_v25_source_provenance() -> dict[str, dict[str, Any]]:
    """Record exact SHA-256 & byte sizes of all v2.5 modules, scripts, and tests."""
    out: dict[str, dict[str, Any]] = {}
    for rel in V25_SOURCE_FILES:
        p = ROOT / rel
        out[rel] = {"sha256": _sha256_file(p), "bytes": int(p.stat().st_size)}
    return out


def _body_canonical_geom_sha256(body: NuxelBody) -> str:
    """Compute exact IEEE-754 byte-level SHA-256 digest of a NuxelBody's geometry & CSG parameters.

    Distinguishes even `+0.0` vs `-0.0` via raw little-endian IEEE-754 double serialization!
    """
    h = hashlib.sha256()
    h.update(struct.pack("<dI", float(body.smooth_min_k), len(body.nuxels)))
    for p in body.nuxels:
        pid_b = str(p.pid).encode("utf-8")
        par_b = ("" if p.parent_pid is None else str(p.parent_pid)).encode("utf-8")
        h.update(struct.pack("<I", len(pid_b)))
        h.update(pid_b)
        h.update(struct.pack("<bbI", int(p.sign), int(p.level), len(par_b)))
        h.update(par_b)
        h.update(struct.pack(
            "<17d",
            float(p.pos[0]), float(p.pos[1]), float(p.pos[2]),
            float(p.quat[0]), float(p.quat[1]), float(p.quat[2]), float(p.quat[3]),
            float(p.size[0]), float(p.size[1]), float(p.size[2]),
            float(p.eps[0]), float(p.eps[1]),
            float(p.taper[0]), float(p.taper[1]),
            float(p.bend[0]), float(p.bend[1]),
            float(p.shell),
        ))
    return h.hexdigest()


def _bodies_bit_identical(a: NuxelBody, b: NuxelBody) -> bool:
    """Strict IEEE-754 byte-level bit-identical check across smooth_min_k and EVERY primitive geometry/CSG parameter."""
    return _body_canonical_geom_sha256(a) == _body_canonical_geom_sha256(b)


def _load_ycb_mesh_aligned(obj_name: str, mode: str = "suite_ma") -> tuple[trimesh.Trimesh, np.ndarray]:
    """Load real laser-scanned YCB mesh, grounded at z=0."""
    glb = YCB_ROOT / obj_name / "google_16k" / "textured.glb"
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        mesh = trimesh.load(str(glb), force="mesh")
    v = np.asarray(mesh.vertices, dtype=np.float64)
    z_min, z_max = float(v[:, 2].min()), float(v[:, 2].max())
    if mode == "suite_ma" and (obj_name in HOLLOW_YCB_OBJS):
        H = z_max - z_min
        rim_v = v[v[:, 2] >= z_min + 0.80 * H]
        xy_med = np.median(rim_v[:, :2], axis=0)
        r_est = np.linalg.norm(rim_v[:, :2] - xy_med[None, :], axis=1)
        rim_core = rim_v[r_est <= np.percentile(r_est, 88) * 1.06]
        cx = 0.5 * (float(rim_core[:, 0].min()) + float(rim_core[:, 0].max()))
        cy = 0.5 * (float(rim_core[:, 1].min()) + float(rim_core[:, 1].max()))
    else:
        cx = 0.5 * (float(v[:, 0].min()) + float(v[:, 0].max()))
        cy = 0.5 * (float(v[:, 1].min()) + float(v[:, 1].max()))
    mesh.apply_translation([-cx, -cy, -z_min])
    return mesh, np.array([0.0, 0.0], dtype=np.float64)


def _pack_suite_ma_entry(
    *,
    cd: dict[str, float],
    fit_ms: float,
    wire: dict[str, Any],
    mj: dict[str, Any],
    n_primitives: int,
    has_cavity: bool,
    narrow_section_detected: bool,
    best_grasp_width_mm: float | None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "chamfer_mm": float(cd["chamfer_mm"]),
        "f5mm": float(cd["fscore_5mm"]),
        "f10mm": float(cd["fscore_10mm"]),
        "fit_ms": float(fit_ms),
        "export_ms": float(mj["export_ms"]),
        "compile_ms": float(mj["compile_ms"]),
        "wire_utf8_bytes": int(wire["wire_utf8_bytes"]),
        "wire_zlib_bytes": int(wire["wire_zlib_bytes"]),
        "raw_bin_bytes": int(wire["raw_bin_bytes"]),
        "n_primitives": int(n_primitives),
        "n_geoms": int(mj["n_geoms"]),
        "sim_fps": float(mj["fps"]),
        "has_cavity": bool(has_cavity),
        "marble_contained": bool(mj["marble_contained"]),
        "marble_active_contact_count": int(mj["marble_active_contact_count"]),
        "marble_active_upward_contact_count": int(mj["marble_active_upward_contact_count"]),
        "marble_touches_floor": bool(mj["marble_touches_floor"]),
        "narrow_graspable_section_detected": bool(narrow_section_detected),
        "best_grasp_width_mm": None if best_grasp_width_mm is None else float(best_grasp_width_mm),
    }
    if extra:
        out.update(extra)
    return out


def _eval_suite_ma_object(args: tuple[int, str, str]) -> dict[str, Any]:
    """Evaluate all 7 competing representations on one real YCB object for Suite M-A."""
    idx, obj_name, group = args
    mass_kg = SOLID_MASS_MAP.get(obj_name, MULTIPART_DEFAULT_MASS_KG.get(obj_name, 0.14))
    mesh, _ = _load_ycb_mesh_aligned(obj_name, mode="suite_ma")
    gt_pts, _ = trimesh.sample.sample_surface(mesh, 2000, seed=100 + idx)
    gt_pts = np.asarray(gt_pts, dtype=np.float64)
    gt_bytes = int(len(mesh.vertices) * 12 + len(mesh.faces) * 12)

    pts_scan, cams_scan = simulate_rgbd_scan_from_mesh(mesh, seed=2026 + idx)
    t_sor0 = time.perf_counter()
    pts_sor, _, _ = sor_and_island_filter(pts_scan, cams_scan, table_z=0.0, sor_sigma=3.8)
    t_sor_ms = (time.perf_counter() - t_sor0) * 1000.0

    # Uniform causal prior belief across all causal wire stats
    belief = MaterialBelief(
        mass_kg=GaussianParam(CAUSAL_PRIOR_MASS_KG, 0.1 * CAUSAL_PRIOR_MASS_KG),
        friction=GaussianParam(0.45, 0.08),
        stiffness_npm=GaussianParam(30000.0, 3000.0),
        damping_ratio=GaussianParam(0.65, 0.05),
        yield_force_n=GaussianParam(60.0, 6.0),
    )

    row: dict[str, Any] = {
        "obj": obj_name,
        "group": group,
        "mass_kg": float(mass_kg),
        "gt_mesh_bytes": gt_bytes,
        "gt_mesh_faces": int(len(mesh.faces)),
        "methods": {},
    }

    # 1. OBB_SOR (unified outer wall-clock timing INCLUDING wire serialization!)
    t0 = time.perf_counter()
    r_obb = fit_obb_baseline(pts_scan, denoise_sor=True, sor_sigma=3.8, table_z=0.0, body_id=f"obb_{obj_name}", initial_belief=belief)
    obb_wire = serialize_nuxel_v25_wire(r_obb.body, CAUSAL_PRIOR_MASS_KG)
    t_obb_ms = (time.perf_counter() - t0) * 1000.0
    cd_obb = chamfer_distance_and_fscore(sample_body_surface(r_obb.body, 2000, seed=idx), gt_pts, (0.005, 0.010))
    mj_obb = eval_nuxel_body_in_mujoco(r_obb.body, mass_kg=mass_kg)
    c_obb = extract_graspable_subparts(r_obb.body, max_grip_width_m=0.070, table_z=0.0)
    row["methods"]["OBB_SOR"] = _pack_suite_ma_entry(
        cd=cd_obb, fit_ms=t_obb_ms, wire=obb_wire,
        mj=mj_obb, n_primitives=1, has_cavity=False,
        narrow_section_detected=bool(c_obb), best_grasp_width_mm=c_obb[0]["grip_width_m"] * 1000.0 if c_obb else None,
    )

    # 2. ConvexHull_SOR (unified outer timing: SOR + hull + bit-exact float64 wire serialization; NO surface sampling!)
    t0 = time.perf_counter()
    pts_s_ch, _, _ = sor_and_island_filter(pts_scan, table_z=0.0, sor_sigma=3.8)
    ch = ConvexHull(pts_s_ch)
    ch_tm_raw = trimesh.Trimesh(vertices=pts_s_ch, faces=ch.simplices, process=False)
    ch_tm_raw.fix_normals()
    ch_faces_fixed = np.asarray(ch_tm_raw.faces, dtype=np.int32)
    uniq_idx, inv_idx = np.unique(ch_faces_fixed.ravel(), return_inverse=True)
    ch_verts_compact = np.ascontiguousarray(pts_s_ch[uniq_idx], dtype=np.float64)
    ch_faces_compact = np.ascontiguousarray(inv_idx.reshape(-1, 3), dtype=np.int32)
    ch_tm = trimesh.Trimesh(vertices=ch_verts_compact, faces=ch_faces_compact, process=False)
    ch_wire = serialize_mesh_v25_wire([(ch_verts_compact, ch_faces_compact)], mass_kg=CAUSAL_PRIOR_MASS_KG)
    t_ch_ms = (time.perf_counter() - t0) * 1000.0
    ch_surf, _ = trimesh.sample.sample_surface(ch_tm, 2000, seed=idx)
    ch_surf_np = np.asarray(ch_surf, dtype=np.float64)
    cd_ch = chamfer_distance_and_fscore(ch_surf_np, gt_pts, (0.005, 0.010))
    ch_bbox_c = 0.5 * (pts_s_ch.min(axis=0)[:2] + pts_s_ch.max(axis=0)[:2])
    mj_ch = eval_parts_in_mujoco([(ch_verts_compact, ch_faces_compact)], mass_kg=mass_kg, drop_xy=tuple(ch_bbox_c))
    g_ch = extract_thin_grasp_from_surface(ch_surf_np, min_grip_width_m=0.012, table_z=0.0, seed=idx)
    row["methods"]["ConvexHull_SOR"] = _pack_suite_ma_entry(
        cd=cd_ch, fit_ms=t_ch_ms, wire=ch_wire, mj=mj_ch, n_primitives=1, has_cavity=False,
        narrow_section_detected=bool(g_ch["found_thin"]), best_grasp_width_mm=g_ch["grip_width_m"] * 1000.0 if g_ch["found_thin"] else None,
    )

    # 3. Raw_L2_SQ (unified outer wall-clock timing INCLUDING wire serialization!)
    t0 = time.perf_counter()
    r_l2 = fit_real_pointcloud_to_nuxel(
        pts_scan, camera_origins=None, table_z=0.0, body_id=f"l2_{obj_name}",
        initial_belief=belief, config=RealFitConfig(mode="raw_l2", robust_loss="l2", device="cpu", seed=idx),
    )
    l2_wire = serialize_nuxel_v25_wire(r_l2.body, CAUSAL_PRIOR_MASS_KG)
    t_l2_ms = (time.perf_counter() - t0) * 1000.0
    cd_l2 = chamfer_distance_and_fscore(sample_body_surface(r_l2.body, 2000, seed=idx), gt_pts, (0.005, 0.010))
    mj_l2 = eval_nuxel_body_in_mujoco(r_l2.body, mass_kg=mass_kg)
    c_l2 = extract_graspable_subparts(r_l2.body, max_grip_width_m=0.070, table_z=0.0)
    row["methods"]["Raw_L2_SQ"] = _pack_suite_ma_entry(
        cd=cd_l2, fit_ms=t_l2_ms, wire=l2_wire,
        mj=mj_l2, n_primitives=r_l2.n_primitives, has_cavity=False,
        narrow_section_detected=bool(c_l2), best_grasp_width_mm=c_l2[0]["grip_width_m"] * 1000.0 if c_l2 else None,
    )

    # 4. Voxel_Closed (unified outer timing: SOR + voxel build + bit-exact float64 wire; surface sampling OUTSIDE fit_ms!)
    t0 = time.perf_counter()
    vox = build_voxel_closed_rep_v25(pts_sor, vox=0.006, table_z=0.0, mass_kg=CAUSAL_PRIOR_MASS_KG)
    t_vox_ms = t_sor_ms + (time.perf_counter() - t0) * 1000.0
    vox_surf = sample_voxel_surface_v25(vox, n_samples=2000, seed=idx)
    cd_vox = chamfer_distance_and_fscore(vox_surf, gt_pts, (0.005, 0.010))
    vox_c, _ = estimate_cavity_center_from_voxel_or_mesh(vox_surf, 0.0, float(vox_surf[:, 2].max()))
    mj_vox = eval_parts_in_mujoco(vox["parts"], mass_kg=mass_kg, drop_xy=tuple(vox_c))
    g_vox = extract_thin_grasp_from_surface(vox_surf, min_grip_width_m=0.012, table_z=0.0, seed=idx)
    row["methods"]["Voxel_Closed"] = _pack_suite_ma_entry(
        cd=cd_vox, fit_ms=t_vox_ms, wire=vox, mj=mj_vox,
        n_primitives=len(vox["parts"]), has_cavity=bool(mj_vox["marble_contained"]),
        narrow_section_detected=bool(g_vox["found_thin"]), best_grasp_width_mm=g_vox["grip_width_m"] * 1000.0 if g_vox["found_thin"] else None,
    )

    # 5. Mesh_CoACD (unified outer timing: SOR + MC + CoACD + bit-exact float64 wire; surface sampling OUTSIDE fit_ms!)
    t0 = time.perf_counter()
    coacd_rep = build_mesh_coacd_rep_v25(pts_sor, vox=0.005, table_z=0.0, mass_kg=CAUSAL_PRIOR_MASS_KG, omp_threads=2)
    t_mc_ms = t_sor_ms + (time.perf_counter() - t0) * 1000.0
    mc_surf = sample_mesh_parts_surface_v25(coacd_rep["parts"], n_samples=2000, seed=idx)
    pre_surf_mc, _ = trimesh.sample.sample_surface(coacd_rep["mesh"], 2000, seed=idx)
    cd_mc = chamfer_distance_and_fscore(mc_surf, gt_pts, (0.005, 0.010))
    cd_mc_pre = chamfer_distance_and_fscore(np.asarray(pre_surf_mc, dtype=np.float64), gt_pts, (0.005, 0.010))
    mc_c, _ = estimate_cavity_center_from_voxel_or_mesh(mc_surf, 0.0, float(mc_surf[:, 2].max()))
    mj_mc = eval_parts_in_mujoco(coacd_rep["parts"], mass_kg=mass_kg, drop_xy=tuple(mc_c))
    g_mc = extract_thin_grasp_from_surface(mc_surf, min_grip_width_m=0.012, table_z=0.0, seed=idx)
    row["methods"]["Mesh_CoACD"] = _pack_suite_ma_entry(
        cd=cd_mc, fit_ms=t_mc_ms, wire=coacd_rep, mj=mj_mc,
        n_primitives=len(coacd_rep["parts"]), has_cavity=bool(mj_mc["marble_contained"]),
        narrow_section_detected=bool(g_mc["found_thin"]), best_grasp_width_mm=g_mc["grip_width_m"] * 1000.0 if g_mc["found_thin"] else None,
        extra={"pre_coacd_chamfer_mm": float(cd_mc_pre["chamfer_mm"])},
    )

    # 6. Real2Nuxel_Single (unified outer inclusive timing INCLUDING wire serialization!)
    cfg = RealFitConfig(mode="adaptive", seed=idx)
    t0 = time.perf_counter()
    r_single = fit_real_pointcloud_to_nuxel_fast(
        pts_scan, camera_origins=cams_scan, table_z=0.0, body_id=f"nux_s_{obj_name}",
        initial_belief=belief, config=cfg,
    )
    s_wire = serialize_nuxel_v25_wire(r_single.body, CAUSAL_PRIOR_MASS_KG)
    t_single_ms = (time.perf_counter() - t0) * 1000.0
    s_geom_sha = _body_canonical_geom_sha256(r_single.body)
    cd_s = chamfer_distance_and_fscore(sample_body_surface(r_single.body, 2000, seed=idx), gt_pts, (0.005, 0.010))
    cd_s_mj = chamfer_distance_and_fscore(sample_nuxel_mujoco_collision_surface(r_single.body, 2000, seed=idx), gt_pts, (0.005, 0.010))
    mj_s = eval_nuxel_body_in_mujoco(r_single.body, mass_kg=mass_kg)
    c_s = extract_graspable_subparts(r_single.body, max_grip_width_m=0.070, table_z=0.0)
    row["methods"]["Real2Nuxel_Single"] = _pack_suite_ma_entry(
        cd=cd_s, fit_ms=t_single_ms, wire=s_wire,
        mj=mj_s, n_primitives=r_single.n_primitives, has_cavity=r_single.has_cavity,
        narrow_section_detected=bool(c_s), best_grasp_width_mm=c_s[0]["grip_width_m"] * 1000.0 if c_s else None,
        extra={"mujoco_collision_chamfer_mm": float(cd_s_mj["chamfer_mm"]), "geom_canonical_sha256": s_geom_sha},
    )

    # 7. Real2Nuxel_MultiPart (unified outer inclusive timing INCLUDING wire serialization!)
    t0 = time.perf_counter()
    r_mp = fit_real_pointcloud_to_nuxel_multipart(
        pts_scan, camera_origins=cams_scan, table_z=0.0, body_id=f"nux_m_{obj_name}",
        initial_belief=belief, config=cfg,
    )
    mp_wire = serialize_nuxel_v25_wire(r_mp.body, CAUSAL_PRIOR_MASS_KG)
    t_mp_ms = (time.perf_counter() - t0) * 1000.0
    mp_geom_sha = _body_canonical_geom_sha256(r_mp.body)
    cd_m = chamfer_distance_and_fscore(sample_body_surface_v25(r_mp.body, 2000, seed=idx), gt_pts, (0.005, 0.010))
    cd_m_mj = chamfer_distance_and_fscore(sample_nuxel_mujoco_collision_surface(r_mp.body, 2000, seed=idx), gt_pts, (0.005, 0.010))
    mj_m = eval_nuxel_body_in_mujoco(r_mp.body, mass_kg=mass_kg)
    c_m = extract_graspable_subparts(r_mp.body, max_grip_width_m=0.070, table_z=0.0)
    unchanged_bit_identical = (s_geom_sha == mp_geom_sha)
    row["methods"]["Real2Nuxel_MultiPart"] = _pack_suite_ma_entry(
        cd=cd_m, fit_ms=t_mp_ms, wire=mp_wire,
        mj=mj_m, n_primitives=r_mp.n_primitives, has_cavity=r_mp.has_cavity,
        narrow_section_detected=bool(c_m), best_grasp_width_mm=c_m[0]["grip_width_m"] * 1000.0 if c_m else None,
        extra={
            "mujoco_collision_chamfer_mm": float(cd_m_mj["chamfer_mm"]),
            "geom_canonical_sha256": mp_geom_sha,
            "unchanged_vs_single": bool(unchanged_bit_identical),
            "n_positive_parts": int(sum(1 for p in r_mp.body.nuxels if p.sign > 0)),
        },
    )
    return row


def _run_suite_mb_episode(spec: HandleGraspEpisodeSpec) -> dict[str, Any]:
    """Run all 10 paired pipelines (full planner cross-ablation) on one real YCB CoACD GT episode."""
    obj = spec.obj_name
    mesh, _ = _load_ycb_mesh_aligned(obj, mode="suite_mb")
    local_verts = np.asarray(mesh.vertices, dtype=np.float64).copy()

    c, s = math.cos(spec.yaw_true), math.sin(spec.yaw_true)
    T = np.eye(4, dtype=np.float64)
    T[0, 0] = c
    T[0, 1] = -s
    T[1, 0] = s
    T[1, 1] = c
    T[0, 3] = spec.xy_true[0]
    T[1, 3] = spec.xy_true[1]
    mesh_w = mesh.copy()
    mesh_w.apply_transform(T)

    # Fresh noisy 3-view RGB-D scan + static hand-eye calibration bias (identical causal input for ALL causal methods!)
    pts_scan, cams_scan = simulate_rgbd_scan_from_mesh(mesh_w, seed=spec.seed)
    pts_obs = pts_scan.copy()
    pts_obs[:, 0] += spec.cam_bias_xy[0]
    pts_obs[:, 1] += spec.cam_bias_xy[1]
    cams_obs = cams_scan.copy()
    cams_obs[:, 0] += spec.cam_bias_xy[0]
    cams_obs[:, 1] += spec.cam_bias_xy[1]

    t_sor0 = time.perf_counter()
    pts_sor, _, _ = sor_and_island_filter(pts_obs, cams_obs, table_z=0.0, sor_sigma=3.8)
    t_sor_ms = (time.perf_counter() - t_sor0) * 1000.0
    cfg = RealFitConfig(mode="adaptive", seed=spec.seed)

    def _eval_and_pack(
        g: dict[str, Any],
        *,
        fit_ms: float,
        plan_ms: float,
        wire: dict[str, Any],
        n_primitives: int,
        twin_verified: bool | None = None,
        twin_chosen_idx: int | None = None,
    ) -> dict[str, Any]:
        pre_w = g.get("pregrasp_width_m", min(0.078, float(g["grip_width_m"]) + 0.028))
        res = eval_grasp_on_gt_coacd(
            GT_CACHE, obj, spec, g["grasp_pos"], g["close_dir_xy"], pre_w, obj_local_verts=local_verts,
        )
        out: dict[str, Any] = {
            "lifted_success": bool(res["lifted_success"]),
            "left_finger_contacts": int(res["left_finger_contacts"]),
            "right_finger_contacts": int(res["right_finger_contacts"]),
            "left_force_n": float(res["left_force_n"]),
            "right_force_n": float(res["right_force_n"]),
            "left_opposing_force_n": float(res["left_opposing_force_n"]),
            "right_opposing_force_n": float(res["right_opposing_force_n"]),
            "left_contact_pos_mm": res["left_contact_pos_mm"],
            "right_contact_pos_mm": res["right_contact_pos_mm"],
            "table_contacts": int(res["table_contacts"]),
            "com_lift_mm": float(res["com_lift_mm"]),
            "obj_min_z_mm": float(res["obj_min_z_mm"]),
            "obj_speed_mps": float(res["obj_speed_mps"]),
            "jaw_gap_mm": float(res["jaw_gap_mm"]),
            "max_jaw_gap_mm": float(res["max_jaw_gap_mm"]),
            "max_fl_mm": float(res["max_fl_mm"]),
            "max_fr_mm": float(res["max_fr_mm"]),
            "grasp_pos_mm": res["grasp_pos_mm"],
            "close_dir_xy": res["close_dir_xy"],
            "pregrasp_width_mm": float(res["pregrasp_width_mm"]),
            "grip_width_mm": float(g["grip_width_m"] * 1000.0),
            "fit_ms": float(fit_ms),
            "plan_ms": float(plan_ms),
            "total_ms": float(fit_ms + plan_ms),
            "wire_utf8_bytes": int(wire["wire_utf8_bytes"]),
            "wire_zlib_bytes": int(wire["wire_zlib_bytes"]),
            "raw_bin_bytes": int(wire["raw_bin_bytes"]),
            "n_primitives": int(n_primitives),
        }
        if twin_verified is not None:
            out["twin_verified"] = bool(twin_verified)
        if twin_chosen_idx is not None:
            out["twin_chosen_idx"] = int(twin_chosen_idx)
        return out

    methods: dict[str, Any] = {}

    # 1 & 2. OBB_Analytical + OBB_SurfaceThin (unified outer fit_ms INCLUDING wire serialization!)
    t0 = time.perf_counter()
    r_obb = fit_obb_baseline(pts_obs, denoise_sor=True, sor_sigma=3.8, table_z=0.0, body_id=f"obb_{spec.ep_id}")
    obb_wire = serialize_nuxel_v25_wire(r_obb.body, CAUSAL_PRIOR_MASS_KG)
    t_obb_fit_ms = (time.perf_counter() - t0) * 1000.0

    tp0 = time.perf_counter()
    g_obb_ana = extract_obb_or_single_nuxel_grasp(r_obb.body, table_z=0.0)
    methods["OBB_Analytical"] = _eval_and_pack(
        g_obb_ana, fit_ms=t_obb_fit_ms, plan_ms=(time.perf_counter() - tp0) * 1000.0,
        wire=obb_wire, n_primitives=1,
    )

    tp0 = time.perf_counter()
    obb_surf = _sample_body_surface_fast(r_obb.body, n_samples=1600, seed=spec.seed)
    assert len(obb_surf) == 1600
    g_obb_surf = extract_thin_grasp_from_surface(obb_surf, min_grip_width_m=0.012, table_z=0.0, seed=spec.seed)
    methods["OBB_SurfaceThin"] = _eval_and_pack(
        g_obb_surf, fit_ms=t_obb_fit_ms, plan_ms=(time.perf_counter() - tp0) * 1000.0,
        wire=obb_wire, n_primitives=1,
    )

    # 3. ConvexHull_SurfaceThin (unified outer fit_ms: SOR + hull + bit-exact float64 wire; sampling in plan_ms!)
    tc0 = time.perf_counter()
    pts_s_ch, _, _ = sor_and_island_filter(pts_obs, table_z=0.0, sor_sigma=3.8)
    ch = ConvexHull(pts_s_ch)
    ch_tm_raw = trimesh.Trimesh(vertices=pts_s_ch, faces=ch.simplices, process=False)
    ch_tm_raw.fix_normals()
    ch_faces_fixed = np.asarray(ch_tm_raw.faces, dtype=np.int32)
    uniq_idx, inv_idx = np.unique(ch_faces_fixed.ravel(), return_inverse=True)
    ch_verts_compact = np.ascontiguousarray(pts_s_ch[uniq_idx], dtype=np.float64)
    ch_faces_compact = np.ascontiguousarray(inv_idx.reshape(-1, 3), dtype=np.int32)
    ch_tm = trimesh.Trimesh(vertices=ch_verts_compact, faces=ch_faces_compact, process=False)
    ch_wire = serialize_mesh_v25_wire([(ch_verts_compact, ch_faces_compact)], mass_kg=CAUSAL_PRIOR_MASS_KG)
    t_ch_fit_ms = (time.perf_counter() - tc0) * 1000.0
    tp0 = time.perf_counter()
    ch_surf, _ = trimesh.sample.sample_surface(ch_tm, 1600, seed=spec.seed)
    assert len(ch_surf) == 1600
    g_ch = extract_thin_grasp_from_surface(np.asarray(ch_surf, dtype=np.float64), min_grip_width_m=0.012, table_z=0.0, seed=spec.seed)
    methods["ConvexHull_SurfaceThin"] = _eval_and_pack(
        g_ch, fit_ms=t_ch_fit_ms, plan_ms=(time.perf_counter() - tp0) * 1000.0, wire=ch_wire, n_primitives=1,
    )

    # 4 & 5. Single_Analytical + Single_SurfaceThin (unified outer fit_ms INCLUDING wire serialization!)
    t0 = time.perf_counter()
    r_single = fit_real_pointcloud_to_nuxel_fast(
        pts_obs, camera_origins=cams_obs, table_z=0.0, body_id=f"s_{spec.ep_id}", config=cfg,
    )
    s_wire = serialize_nuxel_v25_wire(r_single.body, CAUSAL_PRIOR_MASS_KG)
    t_s_fit_ms = (time.perf_counter() - t0) * 1000.0

    tp0 = time.perf_counter()
    g_s_ana = extract_obb_or_single_nuxel_grasp(r_single.body, table_z=0.0)
    methods["Single_Analytical"] = _eval_and_pack(
        g_s_ana, fit_ms=t_s_fit_ms, plan_ms=(time.perf_counter() - tp0) * 1000.0,
        wire=s_wire, n_primitives=r_single.n_primitives,
    )

    tp0 = time.perf_counter()
    g_s_surf, _ = extract_nuxel_hybrid_grasp_pool(r_single.body, table_z=0.0, min_grip_width_m=0.012, seed=spec.seed)
    methods["Single_SurfaceThin"] = _eval_and_pack(
        g_s_surf, fit_ms=t_s_fit_ms, plan_ms=(time.perf_counter() - tp0) * 1000.0,
        wire=s_wire, n_primitives=r_single.n_primitives,
    )

    # 6. Voxel_Closed_SurfaceThin (fit_ms = SOR + voxel build + bit-exact wire; surface sampling INSIDE plan_ms!)
    t0 = time.perf_counter()
    vox = build_voxel_closed_rep_v25(pts_sor, vox=0.006, table_z=0.0, mass_kg=CAUSAL_PRIOR_MASS_KG)
    t_vox_fit_ms = t_sor_ms + (time.perf_counter() - t0) * 1000.0
    tp0 = time.perf_counter()
    vox_surf_mb = sample_voxel_surface_v25(vox, n_samples=1600, seed=spec.seed)
    assert len(vox_surf_mb) == 1600
    g_vox = extract_thin_grasp_from_surface(vox_surf_mb, min_grip_width_m=0.012, table_z=0.0, seed=spec.seed)
    methods["Voxel_Closed_SurfaceThin"] = _eval_and_pack(
        g_vox, fit_ms=t_vox_fit_ms, plan_ms=(time.perf_counter() - tp0) * 1000.0,
        wire=vox, n_primitives=len(vox["parts"]),
    )

    # 7. Mesh_CoACD_SurfaceThin (fit_ms = SOR + MC + CoACD + bit-exact wire; surface sampling INSIDE plan_ms!)
    t0 = time.perf_counter()
    coacd_rep = build_mesh_coacd_rep_v25(pts_sor, vox=0.005, table_z=0.0, mass_kg=CAUSAL_PRIOR_MASS_KG, omp_threads=2)
    t_mc_fit_ms = t_sor_ms + (time.perf_counter() - t0) * 1000.0
    tp0 = time.perf_counter()
    mc_surf_mb = sample_mesh_parts_surface_v25(coacd_rep["parts"], n_samples=1600, seed=spec.seed)
    assert len(mc_surf_mb) == 1600
    g_mc = extract_thin_grasp_from_surface(mc_surf_mb, min_grip_width_m=0.012, table_z=0.0, seed=spec.seed)
    methods["Mesh_CoACD_SurfaceThin"] = _eval_and_pack(
        g_mc, fit_ms=t_mc_fit_ms, plan_ms=(time.perf_counter() - tp0) * 1000.0,
        wire=coacd_rep, n_primitives=len(coacd_rep["parts"]),
    )

    # 8 & 9. Nuxel_MultiPart_SurfaceThin & Nuxel_MultiPart_TwinSelect (unified outer fit_ms & outer plan_ms!)
    t0 = time.perf_counter()
    r_mp = fit_real_pointcloud_to_nuxel_multipart(
        pts_obs, camera_origins=cams_obs, table_z=0.0, body_id=f"mp_{spec.ep_id}", config=cfg,
    )
    mp_wire = serialize_nuxel_v25_wire(r_mp.body, CAUSAL_PRIOR_MASS_KG)
    t_mp_fit_ms = (time.perf_counter() - t0) * 1000.0

    tp0 = time.perf_counter()
    g_mp_surf, pool_mp = extract_nuxel_hybrid_grasp_pool(r_mp.body, table_z=0.0, min_grip_width_m=0.012, seed=spec.seed)
    t_plan_surf_ms = (time.perf_counter() - tp0) * 1000.0
    methods["Nuxel_MultiPart_SurfaceThin"] = _eval_and_pack(
        g_mp_surf, fit_ms=t_mp_fit_ms, plan_ms=t_plan_surf_ms,
        wire=mp_wire, n_primitives=r_mp.n_primitives,
    )

    ttw0 = time.perf_counter()
    g_mp_tw, _, tw_ok, tw_idx = select_twin_verified_grasp(
        r_mp.body, pool_mp, max_eval=4, mass_est=CAUSAL_PRIOR_MASS_KG,
    )
    t_tw_outer_ms = (time.perf_counter() - ttw0) * 1000.0
    methods["Nuxel_MultiPart_TwinSelect"] = _eval_and_pack(
        g_mp_tw, fit_ms=t_mp_fit_ms, plan_ms=t_plan_surf_ms + t_tw_outer_ms,
        wire=mp_wire, n_primitives=r_mp.n_primitives, twin_verified=tw_ok, twin_chosen_idx=tw_idx,
    )

    # 10. GT_Oracle_Reference (bit-exact float64 wire serialization measured outside plan_ms; 1600-pt sampling inside plan_ms!)
    gt_wire = serialize_mesh_v25_wire([(np.asarray(mesh.vertices), np.asarray(mesh.faces))], mass_kg=CAUSAL_PRIOR_MASS_KG)
    tp0 = time.perf_counter()
    gt_pts_w, _ = trimesh.sample.sample_surface(mesh_w, 1600, seed=spec.seed)
    assert len(gt_pts_w) == 1600
    g_gt = extract_thin_grasp_from_surface(np.asarray(gt_pts_w, dtype=np.float64), min_grip_width_m=0.012, table_z=0.0, seed=spec.seed)
    methods["GT_Oracle_Reference"] = _eval_and_pack(
        g_gt, fit_ms=0.0, plan_ms=(time.perf_counter() - tp0) * 1000.0, wire=gt_wire, n_primitives=1,
    )

    return {
        "ep_id": int(spec.ep_id),
        "obj": obj,
        "episode_spec": {
            "seed": int(spec.seed),
            "yaw_true_rad": float(spec.yaw_true),
            "xy_true_m": [float(spec.xy_true[0]), float(spec.xy_true[1])],
            "cam_bias_xy_m": [float(spec.cam_bias_xy[0]), float(spec.cam_bias_xy[1])],
            "mass_true_kg": float(spec.mass_true),
            "mu_true": float(spec.mu_true),
        },
        "methods": methods,
    }


def _mcnemar_exact(a: list[bool], b: list[bool]) -> dict[str, Any]:
    """Exact two-sided McNemar test on paired binary outcomes."""
    n10 = sum(1 for x, y in zip(a, b) if x and not y)
    n01 = sum(1 for x, y in zip(a, b) if (not x) and y)
    n_disc = n10 + n01
    p_val = 1.0 if n_disc == 0 else float(binomtest(min(n10, n01), n_disc, 0.5, alternative="two-sided").pvalue)
    return {"a_only": int(n10), "b_only": int(n01), "p_value": p_val}


def _wilcoxon_exact_dp(a: list[float], b: list[float]) -> float:
    """Truly exact two-sided Wilcoxon signed-rank p-value via exact integer dynamic programming.

    Handles both untied and tied nonzero differences cleanly without normal asymptotic approximation:
    scales mid-ranks by 2 (always exact integers), computes the exact signed-rank sum probability
    distribution over all 2^n sign assignments using arbitrary-precision Python integers, and returns
    `min(1.0, 2 * P(W <= min(W+, W-)))`.
    """
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    nz = diff[np.abs(diff) > 1e-12]
    n = int(len(nz))
    if n == 0:
        return 1.0
    ranks2 = np.rint(2.0 * rankdata(np.abs(nz), method="average")).astype(np.int64)
    w_pos2 = int(np.sum(ranks2[nz > 0.0]))
    tot2 = int(np.sum(ranks2))
    w_min2 = min(w_pos2, tot2 - w_pos2)

    # Exact arbitrary-precision integer DP up to w_min2: dp[s] = count of subsets summing to s
    dp = [0] * (w_min2 + 1)
    dp[0] = 1
    cur_max = 0
    for r in ranks2.tolist():
        hi = min(w_min2, cur_max + r)
        for s in range(hi, r - 1, -1):
            dp[s] += dp[s - r]
        cur_max = hi
    tail_count = sum(dp)
    denom = 1 << n
    p_two = min(1.0, (2.0 * tail_count) / float(denom))
    return float(p_two)


def _summarize_suite_ma(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute exact aggregates for simple_13, multipart_11, and all_24."""
    methods = list(rows[0]["methods"].keys())
    out: dict[str, Any] = {}
    for split_name, subset in (
        ("simple_13", [r for r in rows if r["group"] == "simple_13"]),
        ("multipart_11", [r for r in rows if r["group"] == "multipart_11"]),
        ("all_24", rows),
    ):
        split_summary: dict[str, Any] = {}
        for m in methods:
            vals = [r["methods"][m] for r in subset]
            entry: dict[str, Any] = {
                "n_objects": len(vals),
                "chamfer_mm_mean": float(np.mean([v["chamfer_mm"] for v in vals])),
                "chamfer_mm_median": float(np.median([v["chamfer_mm"] for v in vals])),
                "f5mm_mean": float(np.mean([v["f5mm"] for v in vals])),
                "f10mm_mean": float(np.mean([v["f10mm"] for v in vals])),
                "fit_ms_mean": float(np.mean([v["fit_ms"] for v in vals])),
                "export_ms_mean": float(np.mean([v["export_ms"] for v in vals])),
                "compile_ms_mean": float(np.mean([v["compile_ms"] for v in vals])),
                "wire_utf8_bytes_mean": float(np.mean([v["wire_utf8_bytes"] for v in vals])),
                "wire_zlib_bytes_mean": float(np.mean([v["wire_zlib_bytes"] for v in vals])),
                "raw_bin_bytes_mean": float(np.mean([v["raw_bin_bytes"] for v in vals])),
                "n_primitives_mean": float(np.mean([v["n_primitives"] for v in vals])),
                "n_geoms_mean": float(np.mean([v["n_geoms"] for v in vals])),
                "sim_fps_mean": float(np.mean([v["sim_fps"] for v in vals])),
                "marble_contained_count": int(sum(1 for v in vals if v["marble_contained"])),
                "narrow_graspable_section_count": int(sum(1 for v in vals if v["narrow_graspable_section_detected"])),
            }
            if "mujoco_collision_chamfer_mm" in vals[0]:
                entry["mujoco_collision_chamfer_mm_mean"] = float(np.mean([v["mujoco_collision_chamfer_mm"] for v in vals]))
            if "pre_coacd_chamfer_mm" in vals[0]:
                entry["pre_coacd_chamfer_mm_mean"] = float(np.mean([v["pre_coacd_chamfer_mm"] for v in vals]))
            if "unchanged_vs_single" in vals[0]:
                entry["unchanged_vs_single_count"] = int(sum(1 for v in vals if v["unchanged_vs_single"]))
            split_summary[m] = entry
        out[split_name] = split_summary
    return out


def _summarize_suite_mb(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute exact aggregates, exact McNemar/DP-Wilcoxon p-values, and TwinSelect verifier confusion matrix."""
    methods = list(episodes[0]["methods"].keys())
    summary: dict[str, Any] = {}
    for m in methods:
        vals = [ep["methods"][m] for ep in episodes]
        per_obj: dict[str, dict[str, Any]] = {}
        for obj in MULTIPART_GT_OBJS:
            ov = [ep["methods"][m] for ep in episodes if ep["obj"] == obj]
            per_obj[obj] = {
                "n": len(ov),
                "lifted_count": int(sum(1 for v in ov if v["lifted_success"])),
                "lifted_rate": float(np.mean([1.0 if v["lifted_success"] else 0.0 for v in ov])),
                "com_lift_mm_mean": float(np.mean([v["com_lift_mm"] for v in ov])),
            }
        summary[m] = {
            "n_episodes": len(vals),
            "lifted_count": int(sum(1 for v in vals if v["lifted_success"])),
            "lifted_rate": float(np.mean([1.0 if v["lifted_success"] else 0.0 for v in vals])),
            "com_lift_mm_mean": float(np.mean([v["com_lift_mm"] for v in vals])),
            "obj_min_z_mm_mean": float(np.mean([v["obj_min_z_mm"] for v in vals])),
            "max_jaw_gap_mm_peak": float(max(v["max_jaw_gap_mm"] for v in vals)),
            "fit_ms_mean": float(np.mean([v["fit_ms"] for v in vals])),
            "plan_ms_mean": float(np.mean([v["plan_ms"] for v in vals])),
            "total_ms_mean": float(np.mean([v["total_ms"] for v in vals])),
            "wire_utf8_bytes_mean": float(np.mean([v["wire_utf8_bytes"] for v in vals])),
            "wire_zlib_bytes_mean": float(np.mean([v["wire_zlib_bytes"] for v in vals])),
            "raw_bin_bytes_mean": float(np.mean([v["raw_bin_bytes"] for v in vals])),
            "n_primitives_mean": float(np.mean([v["n_primitives"] for v in vals])),
            "per_object": per_obj,
        }

    # Exact verifier confusion matrix & candidate-switch net accounting for TwinSelect
    tp = fp = fn = tn = sw_tot = sw_help = sw_hurt = 0
    for ep in episodes:
        d_ok = bool(ep["methods"]["Nuxel_MultiPart_SurfaceThin"]["lifted_success"])
        t_rec = ep["methods"]["Nuxel_MultiPart_TwinSelect"]
        t_ok = bool(t_rec["lifted_success"])
        t_ver = bool(t_rec["twin_verified"])
        t_idx = int(t_rec["twin_chosen_idx"])
        if t_ver and t_ok:
            tp += 1
        elif t_ver and not t_ok:
            fp += 1
        elif (not t_ver) and t_ok:
            fn += 1
        else:
            tn += 1
        if t_idx > 0:
            sw_tot += 1
            if t_ok and not d_ok:
                sw_help += 1
            elif d_ok and not t_ok:
                sw_hurt += 1

    twin_verifier_stats = {
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "switched_count": int(sw_tot),
        "switched_helped": int(sw_help),
        "switched_hurt": int(sw_hurt),
        "net_switch_gain": int(sw_help - sw_hurt),
    }

    paired_tests: dict[str, Any] = {}
    for hero in ("Nuxel_MultiPart_SurfaceThin", "Nuxel_MultiPart_TwinSelect"):
        h_ok = [bool(ep["methods"][hero]["lifted_success"]) for ep in episodes]
        h_ms = [float(ep["methods"][hero]["total_ms"]) for ep in episodes]
        h_lift = [float(ep["methods"][hero]["com_lift_mm"]) for ep in episodes]
        paired_tests[hero] = {}
        for other in methods:
            if other == hero:
                continue
            o_ok = [bool(ep["methods"][other]["lifted_success"]) for ep in episodes]
            o_ms = [float(ep["methods"][other]["total_ms"]) for ep in episodes]
            o_lift = [float(ep["methods"][other]["com_lift_mm"]) for ep in episodes]
            paired_tests[hero][other] = {
                "mcnemar_lifted": _mcnemar_exact(h_ok, o_ok),
                "wilcoxon_lift_mm_exact_p": _wilcoxon_exact_dp(h_lift, o_lift),
                "wilcoxon_total_ms_exact_p": _wilcoxon_exact_dp(h_ms, o_ms),
            }

    return {
        "methods": summary,
        "twin_verifier_stats": twin_verifier_stats,
        "wilcoxon_zero_diff_tol": 1e-12,
        "paired_tests": paired_tests,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-per-obj", type=int, default=15)
    parser.add_argument("--workers", type=int, default=22)
    args = parser.parse_args()

    t_all0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    build_fit_native(force=False)

    print("[v2.5] Verifying multi-part GT CoACD cache, source GLBs & pre-fixed frozen manifests...")
    gt_integrity = _verify_v25_gt_cache()
    frozen_integrity = _verify_frozen_history()
    v25_src_prov = _collect_v25_source_provenance()
    print(
        f"  GT CoACD verified: {gt_integrity['verified_stl_count']} STLs + {gt_integrity['verified_source_glb_count']} GLBs | "
        f"Frozen v2.2/v2.3: {frozen_integrity['v22_v23_verified_count']} | Frozen v2.4: {frozen_integrity['v24_verified_count']}"
    )

    # Suite M-A: 24 real YCB objects
    ma_tasks = (
        [(i, o, "simple_13") for i, o in enumerate(SIMPLE_13_OBJS)]
        + [(len(SIMPLE_13_OBJS) + i, o, "multipart_11") for i, o in enumerate(MULTIPART_11_OBJS)]
    )
    print(f"[v2.5] Running Suite M-A ({len(ma_tasks)} real YCB objects x 7 reps, workers={args.workers})...")
    t_ma0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        ma_rows = list(pool.map(_eval_suite_ma_object, ma_tasks))
    ma_summary = _summarize_suite_ma(ma_rows)
    dt_ma = time.perf_counter() - t_ma0
    print(f"[v2.5] Suite M-A finished in {dt_ma:.1f}s:")
    for split in ("simple_13", "multipart_11", "all_24"):
        s_s = ma_summary[split]["Real2Nuxel_Single"]
        s_m = ma_summary[split]["Real2Nuxel_MultiPart"]
        s_c = ma_summary[split]["Mesh_CoACD"]
        print(
            f"  {split:12s} | Single={s_s['chamfer_mm_mean']:.2f}mm -> MultiPart={s_m['chamfer_mm_mean']:.2f}mm "
            f"(MJ={s_m['mujoco_collision_chamfer_mm_mean']:.2f}mm, {s_m['fit_ms_mean']:.0f}ms, {s_m['wire_utf8_bytes_mean']:.0f}B, "
            f"bit_id={s_m['unchanged_vs_single_count']}/{s_m['n_objects']}) | "
            f"CoACD={s_c['chamfer_mm_mean']:.2f}mm ({s_c['fit_ms_mean']/1000:.1f}s, {s_c['wire_utf8_bytes_mean']/1024:.1f}KiB)"
        )

    # Suite M-B: 6 multi-part GT objects x N_per_obj paired 80 mm parallel-jaw grasp-and-lift episodes
    specs = generate_suite_mb_specs(n_per_obj=args.n_per_obj, base_seed=20265)
    print(f"[v2.5] Running Suite M-B ({len(specs)} paired real-YCB CoACD 80 mm grasp-and-lift episodes x 10 methods, workers={args.workers})...")
    t_mb0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        mb_episodes = list(pool.map(_run_suite_mb_episode, specs))
    mb_summary = _summarize_suite_mb(mb_episodes)
    dt_mb = time.perf_counter() - t_mb0
    print(f"[v2.5] Suite M-B finished in {dt_mb:.1f}s:")
    for m_name, ms in mb_summary["methods"].items():
        print(
            f"  {m_name:28s} | Lifted={ms['lifted_count']:2d}/{ms['n_episodes']} ({ms['lifted_rate']*100:5.1f}%) | "
            f"lift={ms['com_lift_mm_mean']:5.1f}mm max_jaw={ms['max_jaw_gap_mm_peak']:5.1f}mm | "
            f"fit={ms['fit_ms_mean']:7.1f}ms plan={ms['plan_ms_mean']:5.1f}ms | UTF8={ms['wire_utf8_bytes_mean']:8.1f}B"
        )
    print(f"  TwinSelect Verifier Stats: {mb_summary['twin_verifier_stats']}")

    def _pkg_ver(name: str) -> str:
        try:
            return importlib.metadata.version(name)
        except Exception:
            return "unknown"

    payload = {
        "benchmark": "Nuxel-v2.5-MultiPart-Showdown",
        "suite_mb_task_definition": "80mm-parallel-jaw-stable-grasp-and-lift-on-wide-multipart-real-YCB-CoACD-GT",
        "causal_prior_mass_kg": float(CAUSAL_PRIOR_MASS_KG),
        "elapsed_total_s": float(time.perf_counter() - t_all0),
        "elapsed_suite_ma_s": float(dt_ma),
        "elapsed_suite_mb_s": float(dt_mb),
        "provenance": collect_provenance(ROOT),
        "v25_source_provenance": v25_src_prov,
        "runtime_env": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "workers": int(args.workers),
            "packages": {p: _pkg_ver(p) for p in ("numpy", "scipy", "mujoco", "trimesh", "coacd", "torch", "scikit-image")},
        },
        "gt_cache_integrity": gt_integrity,
        "frozen_history_integrity": frozen_integrity,
        "suite_ma": {
            "n_objects": len(ma_rows),
            "simple_13_objs": list(SIMPLE_13_OBJS),
            "multipart_11_objs": list(MULTIPART_11_OBJS),
            "summary": ma_summary,
            "objects": ma_rows,
        },
        "suite_mb": {
            "n_per_obj": int(args.n_per_obj),
            "n_episodes": len(mb_episodes),
            "gt_objs": list(MULTIPART_GT_OBJS),
            "summary": mb_summary,
            "episodes": mb_episodes,
        },
    }

    out_json = OUT_DIR / "v25_multipart_showdown_results.json"
    out_json.write_text(json.dumps(payload, indent=2))
    print(f"[v2.5] Saved full verified showdown results -> {out_json} ({out_json.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
