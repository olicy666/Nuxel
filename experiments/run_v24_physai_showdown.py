"""Run Nuxel v2.4 Physical AI Showdown (`Nuxel-PhysAI-Bench`): Suite A + Suite B.

Suite A (Multi-Axis 3D Representation Trade-Off on Simulated Noisy 3-View YCB Depth Scans):
  - 14 real laser-scanned YCB objects (8 hollow vessels + 6 solid controls)
  - 6 competing representations under 100% unified physics, wire-size, and timing protocols:
      OBB_SOR, ConvexHull_SOR, Raw_L2_SQ (PyTorch L2), Voxel_Closed, Mesh_CoACD, Real2Nuxel_Fast (C99 LM)
  - Unified 500-step (1.0s) vessel + 8mm marble MuJoCo 4.1 protocol across ALL 6 reps
    (identical drop clearance 50mm, 0.45 friction, box-scaled inertia, separate export_ms vs compile_ms,
     full raw contact & height evidence for every containment test).
  - Unified wire serialization across ALL 6 reps: actual UTF-8 wire bytes, zlib compressed bytes,
    and raw binary float32/int32 bytes (no formula approximations or unmeasured token guesses).
  - Inclusive fit timing: matching SOR denoising time included in fit_ms for all SOR-based methods.

Suite B (Zero-Circularity Closed-Loop Physical AI Benchmark on Real YCB CoACD GT):
  - 8 real YCB hollow vessels x N_per_obj paired episodes (default 20 -> 160 paired episodes)
  - Ground truth is REAL laser-scanned YCB CoACD meshes in MuJoCo 4.1 (zero Nuxels in GT!)
  - ALL 6 representations are reconstructed LIVE on EVERY episode's fresh noisy 3-view scan AND
    verified LIVE in their own MuJoCo 4.1 marble-drop simulation (zero static Suite A gate!).
  - 12 paired pipelines including EQUAL-BUDGET `Voxel_Closed_JointID` and `Mesh_CoACD_JointID`
    (identical 2-axis touch-off + Phase B micro-slide physics ID + Phase C safe push-glide budget).

Usage:
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python experiments/run_v24_physai_showdown.py --n-per-obj 20 --workers 22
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
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from scipy.spatial import ConvexHull

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments._provenance import collect_provenance
from nuxel import GaussianParam, MaterialBelief
from nuxel.fast_fit import build_fit_native, fit_real_pointcloud_to_nuxel_fast
from nuxel.physai_bench import (
    EE_HALF_Z,
    HOLLOW_YCB_OBJS,
    SOLID_YCB_OBJS,
    PerceivedVesselModel,
    PhysAIEpisodeSpec,
    RealYCBCavityGlideEnv,
    build_mesh_coacd_rep,
    build_voxel_closed_rep,
    estimate_cavity_center_from_voxel_or_mesh,
    eval_nuxel_body_in_mujoco,
    eval_parts_in_mujoco,
    nuxel_directional_support_radius,
    run_episode_controller,
    sample_nuxel_mujoco_collision_surface,
    serialize_mesh_wire_stats,
    serialize_nuxel_wire_stats,
    surface_directional_support_radius,
)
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
OUT_DIR = ROOT / "results_v24_physai"
GT_CACHE = OUT_DIR / "gt_coacd_cache"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_gt_cache_integrity() -> dict[str, Any]:
    """Verify every GT CoACD STL on disk matches its 64-char SHA-256 recorded in manifest.json."""
    man_p = GT_CACHE / "manifest.json"
    if not man_p.exists():
        raise FileNotFoundError(f"Missing GT CoACD manifest: {man_p}")
    man = json.loads(man_p.read_text())
    verified = 0
    for obj in HOLLOW_YCB_OBJS:
        entry = man[obj]
        obj_dir = GT_CACHE / obj
        h_map = entry.get("hull_sha256", {})
        if len(h_map) != len(entry["hull_files"]):
            raise RuntimeError(f"GT manifest missing per-STL SHA-256 digests for {obj}; re-run build_v24_gt_coacd_cache.py")
        for fn in entry["hull_files"]:
            fp = obj_dir / fn
            if not fp.exists():
                raise FileNotFoundError(f"Missing GT CoACD hull STL: {fp}")
            dig = _sha256_file(fp)
            if dig != h_map[fn]:
                raise RuntimeError(f"GT STL SHA-256 mismatch for {fp}: got {dig}, expected {h_map[fn]}")
            verified += 1
    return {"manifest_sha256": _sha256_file(man_p), "verified_stl_count": verified}


def _verify_frozen_history_manifest() -> tuple[Path, int]:
    """Read-only SHA-256 verification of frozen v2.2/v2.3 assets against existing baseline manifest (NEVER overwrites)."""
    man_p = OUT_DIR / "v24_frozen_history_manifest.json"
    if not man_p.exists():
        raise FileNotFoundError(
            f"Missing baseline frozen history manifest: {man_p}. "
            "Refusing to silently regenerate baseline snapshot during benchmark run."
        )
    data = json.loads(man_p.read_text())
    files_map = data.get("files", {})
    if not files_map:
        raise RuntimeError(f"Frozen history manifest has empty 'files' map: {man_p}")
    verified = 0
    for rel, expected in files_map.items():
        p = ROOT / rel
        if not p.exists():
            raise FileNotFoundError(f"Frozen tracked file missing: {p}")
        got_sha = _sha256_file(p)
        got_sz = int(p.stat().st_size)
        if got_sha != expected["sha256"] or got_sz != int(expected["bytes"]):
            raise RuntimeError(
                f"Frozen v2.2/v2.3 file mutated ({rel}): got sha={got_sha} ({got_sz}B), "
                f"expected sha={expected['sha256']} ({expected['bytes']}B)"
            )
        verified += 1
    return man_p, verified


def _load_ycb_mesh_centered(obj_name: str, is_hollow: bool) -> tuple[trimesh.Trimesh, np.ndarray]:
    """Load real laser-scanned YCB mesh, grounded at z=0 and XY-centered on true rim center (hollow) or bbox (solid)."""
    glb = YCB_ROOT / obj_name / "google_16k" / "textured.glb"
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        mesh = trimesh.load(str(glb), force="mesh")
    v = np.asarray(mesh.vertices, dtype=np.float64)
    z_min, z_max = float(v[:, 2].min()), float(v[:, 2].max())
    if is_hollow:
        H = z_max - z_min
        rim_v = v[v[:, 2] >= z_min + 0.80 * H]
        xy_med = np.median(rim_v[:, :2], axis=0)
        r_est = np.linalg.norm(rim_v[:, :2] - xy_med[None, :], axis=1)
        rim_core = rim_v[r_est <= np.percentile(r_est, 88) * 1.06]
        xr, yr = rim_core[:, 0], rim_core[:, 1]
        sol, _, _, _ = np.linalg.lstsq(np.column_stack([2 * xr, 2 * yr, np.ones(len(xr))]), xr * xr + yr * yr, rcond=None)
        cx, cy = float(sol[0]), float(sol[1])
    else:
        cx = float(0.5 * (v[:, 0].min() + v[:, 0].max()))
        cy = float(0.5 * (v[:, 1].min() + v[:, 1].max()))
    mesh.apply_translation([-cx, -cy, -z_min])
    return mesh, np.array([0.0, 0.0], dtype=np.float64)


def _pick_clean_touch_sides(pts_sor: np.ndarray, center_xy: np.ndarray, z_push: float) -> tuple[float, float]:
    """Causally pick cleanest X (-1 or +1) and Y (+1 or -1) touch sides away from handle protrusions."""
    band = pts_sor[np.abs(pts_sor[:, 2] - z_push) <= 0.018]
    if len(band) < 12:
        return -1.0, 1.0
    dx = band[:, 0] - float(center_xy[0])
    dy = band[:, 1] - float(center_xy[1])
    ang = np.arctan2(dy, dx)
    rr = np.hypot(dx, dy)

    def _sector_r90(ang_c: float) -> float:
        diff = np.abs((ang - ang_c + math.pi) % (2.0 * math.pi) - math.pi)
        sel = rr[diff <= math.radians(32.0)]
        return float(np.percentile(sel, 90)) if len(sel) >= 3 else float(np.median(rr))

    r_neg_x, r_pos_x = _sector_r90(math.pi), _sector_r90(0.0)
    r_pos_y, r_neg_y = _sector_r90(0.5 * math.pi), _sector_r90(-0.5 * math.pi)
    sx = -1.0 if (r_neg_x <= r_pos_x + 0.004) else 1.0
    sy = 1.0 if (r_pos_y <= r_neg_y + 0.004) else -1.0
    return sx, sy


def _pack_suite_a_entry(
    *,
    cd: dict[str, float],
    center_err_mm: float,
    fit_ms: float,
    wire: dict[str, int],
    mj: dict[str, Any],
    has_cavity: bool,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    out = {
        "chamfer_mm": float(cd["chamfer_mm"]),
        "f5mm": float(cd["fscore_5mm"]),
        "f10mm": float(cd["fscore_10mm"]),
        "center_err_mm": float(center_err_mm),
        "fit_ms": float(fit_ms),
        "export_ms": float(mj["export_ms"]),
        "compile_ms": float(mj["compile_ms"]),
        "bytes": int(wire["wire_utf8_bytes"]),
        "wire_utf8_bytes": int(wire["wire_utf8_bytes"]),
        "wire_zlib_bytes": int(wire["wire_zlib_bytes"]),
        "raw_bin_bytes": int(wire["raw_bin_bytes"]),
        "n_geoms": int(mj["n_geoms"]),
        "sim_fps": float(mj["fps"]),
        "has_cavity": bool(has_cavity),
        "marble_contained": bool(mj["marble_contained"]),
        "marble_z_mm": float(mj["marble_z_mm"]),
        "vessel_top_mm": float(mj["vessel_top_mm"]),
        "marble_r_mm": float(mj["marble_r_mm"]),
        "marble_touches_floor": bool(mj["marble_touches_floor"]),
        "marble_touches_vessel": bool(mj["marble_touches_vessel"]),
        "marble_active_contact_count": int(mj["marble_active_contact_count"]),
        "marble_active_upward_contact_count": int(mj["marble_active_upward_contact_count"]),
        "marble_rel_speed_mps": float(mj["marble_rel_speed_mps"]),
        "vessel_tilt_deg": float(mj["vessel_tilt_deg"]),
        "outcome_tag": str(mj["outcome_tag"]),
    }
    if extra:
        out.update(extra)
    return out


def _worker_suite_a(task: tuple[int, str, str, float]) -> dict[str, Any]:
    """Evaluate all 6 competing 3D representations on 1 real laser-scanned YCB object under unified protocols."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    idx, obj_name, cat, mass_kg = task
    is_hollow = (cat == "hollow")
    mesh, true_c_xy = _load_ycb_mesh_centered(obj_name, is_hollow=is_hollow)
    gt_pts, _ = trimesh.sample.sample_surface(mesh, 2000, seed=100 + idx)
    gt_pts = np.asarray(gt_pts, dtype=np.float64)
    gt_bytes = int(len(mesh.vertices) * 12 + len(mesh.faces) * 12)

    pts_scan, cams_scan = simulate_rgbd_scan_from_mesh(mesh, seed=2026 + idx)
    t_sor0 = time.perf_counter()
    pts_sor, _, _ = sor_and_island_filter(pts_scan, cams_scan, table_z=0.0, sor_sigma=3.8)
    t_sor_ms = (time.perf_counter() - t_sor0) * 1000.0

    belief = MaterialBelief(
        mass_kg=GaussianParam(float(mass_kg), 0.1 * float(mass_kg)),
        friction=GaussianParam(0.45, 0.08),
        stiffness_npm=GaussianParam(30000.0, 3000.0),
        damping_ratio=GaussianParam(0.65, 0.05),
        yield_force_n=GaussianParam(60.0, 6.0),
    )

    row: dict[str, Any] = {
        "obj": obj_name,
        "category": cat,
        "mass_kg": mass_kg,
        "gt_mesh_bytes": gt_bytes,
        "gt_mesh_faces": int(len(mesh.faces)),
        "methods": {},
    }

    # 1. OBB_SOR (includes SOR time inside fit_obb_baseline)
    r_obb = fit_obb_baseline(pts_scan, denoise_sor=True, sor_sigma=3.8, table_z=0.0, body_id=f"obb_{obj_name}", initial_belief=belief)
    cd_obb = chamfer_distance_and_fscore(sample_body_surface(r_obb.body, 2000, seed=idx), gt_pts, (0.005, 0.010))
    mj_obb = eval_nuxel_body_in_mujoco(r_obb.body, mass_kg=mass_kg)
    obb_c_err = float(np.linalg.norm(r_obb.body.nuxels[0].pos[:2] - true_c_xy) * 1000.0)
    row["methods"]["OBB_SOR"] = _pack_suite_a_entry(
        cd=cd_obb, center_err_mm=obb_c_err, fit_ms=r_obb.fit_time_s * 1000.0,
        wire=serialize_nuxel_wire_stats(r_obb.body), mj=mj_obb, has_cavity=False,
    )

    # 2. ConvexHull_SOR (includes SOR time inside timed block)
    t0 = time.perf_counter()
    pts_s_ch, _, _ = sor_and_island_filter(pts_scan, table_z=0.0, sor_sigma=3.8)
    ch = ConvexHull(pts_s_ch)
    ch_tm = trimesh.Trimesh(vertices=pts_s_ch, faces=ch.simplices, process=False)
    ch_tm.fix_normals()
    t_ch_ms = (time.perf_counter() - t0) * 1000.0
    ch_surf, _ = trimesh.sample.sample_surface(ch_tm, 2000, seed=idx)
    cd_ch = chamfer_distance_and_fscore(np.asarray(ch_surf, dtype=np.float64), gt_pts, (0.005, 0.010))
    # Compact hull vertices to only hull-surface vertices for fair wire serialization
    uniq_idx, inv_idx = np.unique(ch.simplices.ravel(), return_inverse=True)
    ch_verts_compact = pts_s_ch[uniq_idx]
    ch_faces_compact = inv_idx.reshape(-1, 3)
    ch_wire = serialize_mesh_wire_stats([(ch_verts_compact, ch_faces_compact)], mass_kg)
    ch_bbox_c = 0.5 * (pts_s_ch.min(axis=0)[:2] + pts_s_ch.max(axis=0)[:2])
    mj_ch = eval_parts_in_mujoco([(ch_verts_compact, ch_faces_compact)], mass_kg=mass_kg, drop_xy=tuple(ch_bbox_c))
    row["methods"]["ConvexHull_SOR"] = _pack_suite_a_entry(
        cd=cd_ch, center_err_mm=float(np.linalg.norm(ch_bbox_c - true_c_xy) * 1000.0),
        fit_ms=t_ch_ms, wire=ch_wire, mj=mj_ch, has_cavity=False,
    )

    # 3. Raw_L2_SQ (classical single solid Superquadric via PyTorch L2 — identical backend in Suite A, B & fig35)
    r_l2 = fit_real_pointcloud_to_nuxel(
        pts_scan, camera_origins=None, table_z=0.0, body_id=f"l2_{obj_name}",
        initial_belief=belief, config=RealFitConfig(mode="raw_l2", robust_loss="l2", device="cpu", seed=idx),
    )
    cd_l2 = chamfer_distance_and_fscore(sample_body_surface(r_l2.body, 2000, seed=idx), gt_pts, (0.005, 0.010))
    mj_l2 = eval_nuxel_body_in_mujoco(r_l2.body, mass_kg=mass_kg)
    row["methods"]["Raw_L2_SQ"] = _pack_suite_a_entry(
        cd=cd_l2, center_err_mm=float(np.linalg.norm(r_l2.body.nuxels[0].pos[:2] - true_c_xy) * 1000.0),
        fit_ms=r_l2.fit_time_s * 1000.0, wire=serialize_nuxel_wire_stats(r_l2.body), mj=mj_l2, has_cavity=False,
    )

    # 4. Voxel_Closed (6 mm morphological-closed voxel boxes + matching SOR time included!)
    vox_rep = build_voxel_closed_rep(pts_sor, vox=0.006, table_z=0.0, mass_kg=mass_kg)
    cd_vox = chamfer_distance_and_fscore(vox_rep["surface_pts"], gt_pts, (0.005, 0.010))
    vox_c, _ = estimate_cavity_center_from_voxel_or_mesh(vox_rep["surface_pts"], 0.0, float(vox_rep["surface_pts"][:, 2].max()))
    mj_vox = eval_parts_in_mujoco(vox_rep["parts"], mass_kg=mass_kg, drop_xy=tuple(vox_c))
    row["methods"]["Voxel_Closed"] = _pack_suite_a_entry(
        cd=cd_vox, center_err_mm=float(np.linalg.norm(vox_c - true_c_xy) * 1000.0),
        fit_ms=t_sor_ms + vox_rep["fit_ms"], wire=vox_rep, mj=mj_vox, has_cavity=bool(mj_vox["marble_contained"]),
    )

    # 5. Mesh_CoACD (5.0 mm Marching Cubes + floor closing + official 4-core CoACD + matching SOR time included!)
    # Primary Chamfer is evaluated on 2,000 uniform surface points of the FINAL CoACD collision hulls (unified with all reps);
    # pre-CoACD Marching Cubes surface Chamfer is logged separately as `pre_coacd_chamfer_mm` for transparency.
    mc_rep = build_mesh_coacd_rep(pts_sor, vox=0.005, table_z=0.0, mass_kg=mass_kg, omp_threads=4)
    cd_mc = chamfer_distance_and_fscore(mc_rep["surface_pts"], gt_pts, (0.005, 0.010))
    cd_mc_pre = chamfer_distance_and_fscore(mc_rep["pre_coacd_surface_pts"], gt_pts, (0.005, 0.010))
    mc_c, _ = estimate_cavity_center_from_voxel_or_mesh(mc_rep["surface_pts"], 0.0, float(mc_rep["surface_pts"][:, 2].max()))
    mj_mc = eval_parts_in_mujoco(mc_rep["parts"], mass_kg=mass_kg, drop_xy=tuple(mc_c))
    row["methods"]["Mesh_CoACD"] = _pack_suite_a_entry(
        cd=cd_mc, center_err_mm=float(np.linalg.norm(mc_c - true_c_xy) * 1000.0),
        fit_ms=t_sor_ms + mc_rep["fit_ms"], wire=mc_rep, mj=mj_mc, has_cavity=bool(mj_mc["marble_contained"]),
        extra={"pre_coacd_chamfer_mm": float(cd_mc_pre["chamfer_mm"])},
    )

    # 6. Real2Nuxel_Fast (C99 IRLS LM Superquadric + Smooth-Max Hollow CSG; includes SOR time internally!)
    r_nux = fit_real_pointcloud_to_nuxel_fast(
        pts_scan, camera_origins=cams_scan, table_z=0.0, body_id=f"nux_{obj_name}",
        initial_belief=belief, config=RealFitConfig(mode="adaptive", detect_cavity=True, seed=idx),
    )
    cd_nux = chamfer_distance_and_fscore(sample_body_surface(r_nux.body, 2000, seed=idx), gt_pts, (0.005, 0.010))
    cd_nux_coll = chamfer_distance_and_fscore(sample_nuxel_mujoco_collision_surface(r_nux.body, 2000, seed=idx), gt_pts, (0.005, 0.010))
    mj_nux = eval_nuxel_body_in_mujoco(r_nux.body, mass_kg=mass_kg)
    p_cav_or_out = next((p for p in r_nux.body.nuxels if p.sign < 0), r_nux.body.nuxels[0])
    row["methods"]["Real2Nuxel_Fast"] = _pack_suite_a_entry(
        cd=cd_nux, center_err_mm=float(np.linalg.norm(p_cav_or_out.pos[:2] - true_c_xy) * 1000.0),
        fit_ms=r_nux.fit_time_s * 1000.0, wire=serialize_nuxel_wire_stats(r_nux.body), mj=mj_nux,
        has_cavity=bool(r_nux.has_cavity),
        extra={"mujoco_collision_chamfer_mm": float(cd_nux_coll["chamfer_mm"])},
    )
    return row


def extract_perceived_models_for_episode(
    obj_name: str,
    spec: PhysAIEpisodeSpec,
    *,
    coacd_omp_threads: int = 2,
    only_reps: set[str] | None = None,
) -> dict[str, PerceivedVesselModel]:
    """Generate fresh simulated noisy 3-view RealSense D435 scan at episode's true pose + hand-eye bias,
    then LIVE-reconstruct AND LIVE-verify every representation in its own MuJoCo 4.1 marble-drop sim!
    (Zero static Suite A inheritance!)"""
    mesh, _ = _load_ycb_mesh_centered(obj_name, is_hollow=True)
    R_z = trimesh.transformations.rotation_matrix(spec.yaw_true, [0, 0, 1])
    mesh.apply_transform(R_z)
    mesh.apply_translation([0.0, spec.y0_true, 0.0])

    pts_true_frame, cams_true_frame = simulate_rgbd_scan_from_mesh(mesh, seed=10000 + spec.seed)
    bias3 = np.array([spec.cam_bias_xy[0], spec.cam_bias_xy[1], 0.0], dtype=np.float64)
    pts_scan = pts_true_frame + bias3[None, :]
    cams_scan = cams_true_frame + bias3[None, :]
    t_sor0 = time.perf_counter()
    pts_sor, _, _ = sor_and_island_filter(pts_scan, cams_scan, table_z=0.0, sor_sigma=3.8)
    t_sor_ms = (time.perf_counter() - t_sor0) * 1000.0

    z_top_s = float(np.percentile(pts_sor[:, 2], 97))
    z_push_s = float(np.clip(0.28 * z_top_s, EE_HALF_Z + 0.004, 0.028))
    z_lo_s, z_hi_s = z_push_s - EE_HALF_Z, z_push_s + EE_HALF_Z
    bbox_c_vis = 0.5 * (pts_sor.min(axis=0)[:2] + pts_sor.max(axis=0)[:2])
    r_bbox = 0.25 * float((pts_sor[:, 0].max() - pts_sor[:, 0].min()) + (pts_sor[:, 1].max() - pts_sor[:, 1].min()))

    models: dict[str, PerceivedVesselModel] = {}
    want = (lambda nm: (only_reps is None) or (nm in only_reps))

    # 1. OBB_SOR (live fit + live MuJoCo marble-drop verification)
    if want("OBB_SOR"):
        r_obb = fit_obb_baseline(pts_scan, denoise_sor=True, sor_sigma=3.8, table_z=0.0)
        p_obb = r_obb.body.nuxels[0]
        mj_obb = eval_nuxel_body_in_mujoco(r_obb.body, mass_kg=0.14)
        sx_o, sy_o = _pick_clean_touch_sides(pts_sor, p_obb.pos[:2], z_push_s)
        r_tx_o = nuxel_directional_support_radius(p_obb, np.array([sx_o, 0.0]), z_lo_s, z_hi_s)
        r_ty_o = nuxel_directional_support_radius(p_obb, np.array([0.0, sy_o]), z_lo_s, z_hi_s)
        w_obb = serialize_nuxel_wire_stats(r_obb.body)
        models["OBB_SOR"] = PerceivedVesselModel(
            rep_name="OBB_SOR",
            cavity_center_vis_xy=p_obb.pos[:2].copy(),
            r_outer_push=float(0.5 * (r_tx_o + r_ty_o)),
            r_touch_x=r_tx_o, r_touch_y=r_ty_o,
            z_push=z_push_s, height_m=float(2.0 * p_obb.size[2]),
            internal_sim_cavity_ok=bool(mj_obb["marble_contained"]),
            internal_outcome_tag=str(mj_obb["outcome_tag"]),
            internal_marble_z_mm=float(mj_obb["marble_z_mm"]),
            clean_x_side=sx_o, clean_y_side=sy_o,
            fit_ms=r_obb.fit_time_s * 1000.0,
            bytes_size=int(w_obb["wire_utf8_bytes"]),
            raw_bin_bytes=int(w_obb["raw_bin_bytes"]),
            internal_marble_active_contact_count=int(mj_obb["marble_active_contact_count"]),
            internal_marble_active_upward_contact_count=int(mj_obb["marble_active_upward_contact_count"]),
        )

    # 2. ConvexHull_SOR (live hull + live MuJoCo marble-drop verification)
    if want("ConvexHull_SOR"):
        t0 = time.perf_counter()
        pts_s_ch, _, _ = sor_and_island_filter(pts_scan, table_z=0.0, sor_sigma=3.8)
        ch = ConvexHull(pts_s_ch)
        t_ch_ms = (time.perf_counter() - t0) * 1000.0
        uniq_idx, inv_idx = np.unique(ch.simplices.ravel(), return_inverse=True)
        ch_v = pts_s_ch[uniq_idx]
        ch_f = inv_idx.reshape(-1, 3)
        mj_ch = eval_parts_in_mujoco([(ch_v, ch_f)], mass_kg=0.14, drop_xy=tuple(bbox_c_vis))
        sx_ch, sy_ch = _pick_clean_touch_sides(pts_sor, bbox_c_vis, z_push_s)
        r_tx_ch = surface_directional_support_radius(pts_s_ch, bbox_c_vis, np.array([sx_ch, 0.0]), z_lo_s, z_hi_s, r_bbox)
        r_ty_ch = surface_directional_support_radius(pts_s_ch, bbox_c_vis, np.array([0.0, sy_ch]), z_lo_s, z_hi_s, r_bbox)
        w_ch = serialize_mesh_wire_stats([(ch_v, ch_f)], 0.14)
        models["ConvexHull_SOR"] = PerceivedVesselModel(
            rep_name="ConvexHull_SOR",
            cavity_center_vis_xy=bbox_c_vis.copy(),
            r_outer_push=float(max(0.015, 0.5 * (r_tx_ch + r_ty_ch))),
            r_touch_x=r_tx_ch, r_touch_y=r_ty_ch,
            z_push=z_push_s, height_m=z_top_s,
            internal_sim_cavity_ok=bool(mj_ch["marble_contained"]),
            internal_outcome_tag=str(mj_ch["outcome_tag"]),
            internal_marble_z_mm=float(mj_ch["marble_z_mm"]),
            clean_x_side=sx_ch, clean_y_side=sy_ch,
            fit_ms=t_ch_ms,
            bytes_size=int(w_ch["wire_utf8_bytes"]),
            raw_bin_bytes=int(w_ch["raw_bin_bytes"]),
            internal_marble_active_contact_count=int(mj_ch["marble_active_contact_count"]),
            internal_marble_active_upward_contact_count=int(mj_ch["marble_active_upward_contact_count"]),
        )

    # 3. Raw_L2_SQ (EXACT same PyTorch L2 classical SQ as Suite A + live MuJoCo verification)
    if want("Raw_L2_SQ"):
        r_l2 = fit_real_pointcloud_to_nuxel(
            pts_scan, camera_origins=None, table_z=0.0,
            config=RealFitConfig(mode="raw_l2", robust_loss="l2", device="cpu", seed=spec.ep_id),
        )
        p_l2 = r_l2.body.nuxels[0]
        mj_l2 = eval_nuxel_body_in_mujoco(r_l2.body, mass_kg=0.14)
        sx_l2, sy_l2 = _pick_clean_touch_sides(pts_sor, p_l2.pos[:2], z_push_s)
        r_tx_l2 = nuxel_directional_support_radius(p_l2, np.array([sx_l2, 0.0]), z_lo_s, z_hi_s)
        r_ty_l2 = nuxel_directional_support_radius(p_l2, np.array([0.0, sy_l2]), z_lo_s, z_hi_s)
        w_l2 = serialize_nuxel_wire_stats(r_l2.body)
        models["Raw_L2_SQ"] = PerceivedVesselModel(
            rep_name="Raw_L2_SQ",
            cavity_center_vis_xy=p_l2.pos[:2].copy(),
            r_outer_push=float(0.5 * (r_tx_l2 + r_ty_l2)),
            r_touch_x=r_tx_l2, r_touch_y=r_ty_l2,
            z_push=z_push_s, height_m=float(2.0 * p_l2.size[2]),
            internal_sim_cavity_ok=bool(mj_l2["marble_contained"]),
            internal_outcome_tag=str(mj_l2["outcome_tag"]),
            internal_marble_z_mm=float(mj_l2["marble_z_mm"]),
            clean_x_side=sx_l2, clean_y_side=sy_l2,
            fit_ms=r_l2.fit_time_s * 1000.0,
            bytes_size=int(w_l2["wire_utf8_bytes"]),
            raw_bin_bytes=int(w_l2["raw_bin_bytes"]),
            internal_marble_active_contact_count=int(mj_l2["marble_active_contact_count"]),
            internal_marble_active_upward_contact_count=int(mj_l2["marble_active_upward_contact_count"]),
        )

    # 4. Voxel_Closed (100% LIVE per-episode build + LIVE per-episode MuJoCo marble-drop verification!)
    if want("Voxel_Closed"):
        vox_rep = build_voxel_closed_rep(pts_sor, vox=0.006, table_z=0.0, mass_kg=0.14)
        vox_c, vox_r_rim = estimate_cavity_center_from_voxel_or_mesh(
            vox_rep["surface_pts"], 0.0, float(vox_rep["surface_pts"][:, 2].max()),
        )
        mj_vox = eval_parts_in_mujoco(vox_rep["parts"], mass_kg=0.14, drop_xy=tuple(vox_c))
        sx_v, sy_v = _pick_clean_touch_sides(vox_rep["surface_pts"], vox_c, z_push_s)
        r_tx_v = surface_directional_support_radius(vox_rep["surface_pts"], vox_c, np.array([sx_v, 0.0]), z_lo_s, z_hi_s, vox_r_rim)
        r_ty_v = surface_directional_support_radius(vox_rep["surface_pts"], vox_c, np.array([0.0, sy_v]), z_lo_s, z_hi_s, vox_r_rim)
        r_push_v = surface_directional_support_radius(vox_rep["surface_pts"], vox_c, np.array([-1.0, 0.0]), z_lo_s, z_hi_s, vox_r_rim)
        models["Voxel_Closed"] = PerceivedVesselModel(
            rep_name="Voxel_Closed",
            cavity_center_vis_xy=vox_c.copy(),
            r_outer_push=max(0.015, r_push_v),
            r_touch_x=r_tx_v, r_touch_y=r_ty_v,
            z_push=z_push_s, height_m=z_top_s,
            internal_sim_cavity_ok=bool(mj_vox["marble_contained"]),
            internal_outcome_tag=str(mj_vox["outcome_tag"]),
            internal_marble_z_mm=float(mj_vox["marble_z_mm"]),
            clean_x_side=sx_v, clean_y_side=sy_v,
            fit_ms=t_sor_ms + vox_rep["fit_ms"],
            bytes_size=int(vox_rep["wire_utf8_bytes"]),
            raw_bin_bytes=int(vox_rep["raw_bin_bytes"]),
            internal_marble_active_contact_count=int(mj_vox["marble_active_contact_count"]),
            internal_marble_active_upward_contact_count=int(mj_vox["marble_active_upward_contact_count"]),
        )

    # 5. Mesh_CoACD (100% LIVE per-episode Marching Cubes + CoACD + LIVE MuJoCo marble-drop verification!)
    if want("Mesh_CoACD"):
        mc_rep = build_mesh_coacd_rep(pts_sor, vox=0.005, table_z=0.0, mass_kg=0.14, omp_threads=coacd_omp_threads)
        mc_c, mc_r_rim = estimate_cavity_center_from_voxel_or_mesh(
            mc_rep["surface_pts"], 0.0, float(mc_rep["surface_pts"][:, 2].max()),
        )
        mj_mc = eval_parts_in_mujoco(mc_rep["parts"], mass_kg=0.14, drop_xy=tuple(mc_c))
        sx_m, sy_m = _pick_clean_touch_sides(mc_rep["surface_pts"], mc_c, z_push_s)
        r_tx_m = surface_directional_support_radius(mc_rep["surface_pts"], mc_c, np.array([sx_m, 0.0]), z_lo_s, z_hi_s, mc_r_rim)
        r_ty_m = surface_directional_support_radius(mc_rep["surface_pts"], mc_c, np.array([0.0, sy_m]), z_lo_s, z_hi_s, mc_r_rim)
        r_push_m = surface_directional_support_radius(mc_rep["surface_pts"], mc_c, np.array([-1.0, 0.0]), z_lo_s, z_hi_s, mc_r_rim)
        models["Mesh_CoACD"] = PerceivedVesselModel(
            rep_name="Mesh_CoACD",
            cavity_center_vis_xy=mc_c.copy(),
            r_outer_push=max(0.015, r_push_m),
            r_touch_x=r_tx_m, r_touch_y=r_ty_m,
            z_push=z_push_s, height_m=z_top_s,
            internal_sim_cavity_ok=bool(mj_mc["marble_contained"]),
            internal_outcome_tag=str(mj_mc["outcome_tag"]),
            internal_marble_z_mm=float(mj_mc["marble_z_mm"]),
            clean_x_side=sx_m, clean_y_side=sy_m,
            fit_ms=t_sor_ms + mc_rep["fit_ms"],
            bytes_size=int(mc_rep["wire_utf8_bytes"]),
            raw_bin_bytes=int(mc_rep["raw_bin_bytes"]),
            internal_marble_active_contact_count=int(mj_mc["marble_active_contact_count"]),
            internal_marble_active_upward_contact_count=int(mj_mc["marble_active_upward_contact_count"]),
        )

    # 6. Real2Nuxel_Fast (100% LIVE C99 LM fit + LIVE MuJoCo marble-drop verification!)
    if want("Real2Nuxel_Fast"):
        r_nux = fit_real_pointcloud_to_nuxel_fast(
            pts_scan, camera_origins=cams_scan, table_z=0.0,
            config=RealFitConfig(mode="adaptive", detect_cavity=True, seed=spec.ep_id),
        )
        p_out = next(p for p in r_nux.body.nuxels if p.sign > 0)
        p_cav = next((p for p in r_nux.body.nuxels if p.sign < 0), p_out)
        h_nux = float(2.0 * p_out.size[2])
        z_push_nux = float(np.clip(0.28 * h_nux, EE_HALF_Z + 0.004, 0.028))
        z_lo_n, z_hi_n = z_push_nux - EE_HALF_Z, z_push_nux + EE_HALF_Z
        sx_n, sy_n = _pick_clean_touch_sides(pts_sor, p_cav.pos[:2], z_push_nux)
        r_tx_n = nuxel_directional_support_radius(p_out, np.array([sx_n, 0.0]), z_lo_n, z_hi_n)
        r_ty_n = nuxel_directional_support_radius(p_out, np.array([0.0, sy_n]), z_lo_n, z_hi_n)
        r_push_n = nuxel_directional_support_radius(p_out, np.array([-1.0, 0.0]), z_lo_n, z_hi_n)
        mj_nux = eval_nuxel_body_in_mujoco(r_nux.body, mass_kg=0.14)
        w_nux = serialize_nuxel_wire_stats(r_nux.body)
        models["Real2Nuxel_Fast"] = PerceivedVesselModel(
            rep_name="Real2Nuxel_Fast",
            cavity_center_vis_xy=p_cav.pos[:2].copy(),
            r_outer_push=r_push_n,
            r_touch_x=r_tx_n, r_touch_y=r_ty_n,
            z_push=z_push_nux, height_m=h_nux,
            internal_sim_cavity_ok=bool(r_nux.has_cavity and mj_nux["marble_contained"]),
            internal_outcome_tag=str(mj_nux["outcome_tag"]),
            internal_marble_z_mm=float(mj_nux["marble_z_mm"]),
            clean_x_side=sx_n, clean_y_side=sy_n,
            fit_ms=r_nux.fit_time_s * 1000.0,
            bytes_size=int(w_nux["wire_utf8_bytes"]),
            raw_bin_bytes=int(w_nux["raw_bin_bytes"]),
            internal_marble_active_contact_count=int(mj_nux["marble_active_contact_count"]),
            internal_marble_active_upward_contact_count=int(mj_nux["marble_active_upward_contact_count"]),
        )

    return models


# 12 paired pipelines — including EQUAL-BUDGET JointID for Voxel_Closed AND Mesh_CoACD!
PIPELINES = [
    ("OBB_SOR_Prior", "OBB_SOR", "prior_only"),
    ("ConvexHull_Prior", "ConvexHull_SOR", "prior_only"),
    ("Raw_SQ_Prior", "Raw_L2_SQ", "prior_only"),
    ("Voxel_Closed_Prior", "Voxel_Closed", "prior_only"),
    ("Voxel_Closed_JointID", "Voxel_Closed", "joint_id"),
    ("Mesh_CoACD_Prior", "Mesh_CoACD", "prior_only"),
    ("Mesh_CoACD_GlidePhysID", "Mesh_CoACD", "phys_only"),
    ("Mesh_CoACD_JointID", "Mesh_CoACD", "joint_id"),
    ("Nuxel_PriorOnly", "Real2Nuxel_Fast", "prior_only"),
    ("Nuxel_PhysOnly_ID", "Real2Nuxel_Fast", "phys_only"),
    ("Nuxel_Full_JointID_MPC", "Real2Nuxel_Fast", "joint_id"),
    ("GT_Oracle_UpperBound", "Real2Nuxel_Fast", "oracle"),
]


def build_episode_specs(n_per_obj: int) -> list[PhysAIEpisodeSpec]:
    rng = np.random.default_rng(202604)
    specs: list[PhysAIEpisodeSpec] = []
    ep_id = 0
    for obj in HOLLOW_YCB_OBJS:
        for _ in range(n_per_obj):
            f_pm = float(rng.uniform(5.2, 8.2))
            f_ps = 0.15 * f_pm
            f_yt = float(np.clip(rng.normal(f_pm, f_ps), 3.4, 10.8))
            specs.append(
                PhysAIEpisodeSpec(
                    ep_id=ep_id,
                    obj_name=obj,
                    seed=3000 + ep_id,
                    yaw_true=float(rng.uniform(-math.pi, math.pi)),
                    y0_true=float(rng.uniform(-0.022, 0.022)),
                    goal_xy=np.array([float(rng.uniform(0.200, 0.250)), float(rng.uniform(-0.022, 0.022))], dtype=np.float64),
                    cam_bias_xy=np.array([float(rng.uniform(-0.013, 0.013)), float(rng.uniform(-0.013, 0.013))], dtype=np.float64),
                    mu_true=float(rng.uniform(0.14, 0.56)),
                    mass_true=float(rng.uniform(0.06, 0.26)),
                    f_prior_mean=f_pm,
                    f_prior_std=f_ps,
                    f_yield_true=f_yt,
                )
            )
            ep_id += 1
    return specs


def _worker_suite_b_episode(args: tuple[PhysAIEpisodeSpec, str, int]) -> dict[str, Any]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    spec, cache_dir_str, coacd_threads = args
    cache_dir = Path(cache_dir_str)
    perc_models = extract_perceived_models_for_episode(spec.obj_name, spec, coacd_omp_threads=coacd_threads)

    ep_out = {
        "ep_id": int(spec.ep_id),
        "obj": spec.obj_name,
        "seed": int(spec.seed),
        "y0_true": float(spec.y0_true),
        "yaw_true_rad": float(spec.yaw_true),
        "yaw_true_deg": math.degrees(spec.yaw_true),
        "cam_bias_xy": spec.cam_bias_xy.tolist(),
        "cam_bias_mm": float(np.linalg.norm(spec.cam_bias_xy) * 1000.0),
        "goal_xy": spec.goal_xy.tolist(),
        "mu_true": float(spec.mu_true),
        "mass_true": float(spec.mass_true),
        "f_prior_mean": float(spec.f_prior_mean),
        "f_prior_std": float(spec.f_prior_std),
        "f_yield_true": float(spec.f_yield_true),
        "pipelines": {},
    }
    env = RealYCBCavityGlideEnv(cache_dir, spec.obj_name, spec)
    for pipe_name, rep_key, ctrl_mode in PIPELINES:
        env.reset()
        res = run_episode_controller(env, perc_models[rep_key], mode=ctrl_mode)
        ep_out["pipelines"][pipe_name] = res
    return ep_out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-per-obj", type=int, default=20, help="Paired episodes per hollow YCB vessel (8 vessels x 20 = 160)")
    parser.add_argument("--workers", type=int, default=22)
    parser.add_argument("--coacd-threads", type=int, default=2, help="OpenMP threads per live CoACD worker in Suite B")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    build_fit_native(force=False)
    gt_check = _verify_gt_cache_integrity()
    hist_manifest_p, hist_verified_n = _verify_frozen_history_manifest()
    print(
        f"Verified GT CoACD cache: {gt_check['verified_stl_count']} STL SHA-256 digests OK | "
        f"Frozen history manifest: {hist_verified_n} files verified untouched (read-only)",
        flush=True,
    )
    t_all0 = time.perf_counter()

    # ------------------------------------------------------------------
    # Suite A: Unified Multi-Axis Representation Benchmark (14 YCB x 6 reps)
    # ------------------------------------------------------------------
    print("=== Running Suite A: Multi-Axis Representation Trade-Off (14 real YCB objects x 6 reps, unified protocol) ===", flush=True)
    suite_a_tasks = []
    hollow_masses = {
        "024_bowl": 0.147, "025_mug": 0.118, "065-a_cups": 0.013, "065-d_cups": 0.026,
        "065-e_cups": 0.031, "065-g_cups": 0.043, "065-h_cups": 0.052, "065-j_cups": 0.068,
    }
    for i, obj in enumerate(HOLLOW_YCB_OBJS):
        suite_a_tasks.append((i, obj, "hollow", hollow_masses[obj]))
    for j, (obj, cat, mkg) in enumerate(SOLID_YCB_OBJS):
        suite_a_tasks.append((len(HOLLOW_YCB_OBJS) + j, obj, cat, mkg))

    with ProcessPoolExecutor(max_workers=min(args.workers, len(suite_a_tasks))) as ex:
        suite_a_rows = list(ex.map(_worker_suite_a, suite_a_tasks))

    rep_names = ["OBB_SOR", "ConvexHull_SOR", "Raw_L2_SQ", "Voxel_Closed", "Mesh_CoACD", "Real2Nuxel_Fast"]
    suite_a_summary = {}
    for rn in rep_names:
        all_m = [r["methods"][rn] for r in suite_a_rows]
        hol_m = [r["methods"][rn] for r in suite_a_rows if r["category"] == "hollow"]
        sol_m = [r["methods"][rn] for r in suite_a_rows if r["category"] != "hollow"]
        suite_a_summary[rn] = {
            "chamfer_all_mm": float(np.mean([m["chamfer_mm"] for m in all_m])),
            "chamfer_hollow_mm": float(np.mean([m["chamfer_mm"] for m in hol_m])),
            "f5mm_all": float(np.mean([m["f5mm"] for m in all_m])),
            "f10mm_all": float(np.mean([m["f10mm"] for m in all_m])),
            "f10mm_hollow": float(np.mean([m["f10mm"] for m in hol_m])),
            "center_err_hollow_mm": float(np.mean([m["center_err_mm"] for m in hol_m])),
            "mug_center_err_mm": float(next(r["methods"][rn]["center_err_mm"] for r in suite_a_rows if r["obj"] == "025_mug")),
            "fit_ms_mean": float(np.mean([m["fit_ms"] for m in all_m])),
            "export_ms_mean": float(np.mean([m["export_ms"] for m in all_m])),
            "compile_ms_mean": float(np.mean([m["compile_ms"] for m in all_m])),
            "bytes_mean": float(np.mean([m["wire_utf8_bytes"] for m in all_m])),
            "wire_utf8_bytes_mean": float(np.mean([m["wire_utf8_bytes"] for m in all_m])),
            "wire_zlib_bytes_mean": float(np.mean([m["wire_zlib_bytes"] for m in all_m])),
            "raw_bin_bytes_mean": float(np.mean([m["raw_bin_bytes"] for m in all_m])),
            "bytes_hollow_mean": float(np.mean([m["wire_utf8_bytes"] for m in hol_m])),
            "n_geoms_mean": float(np.mean([m["n_geoms"] for m in all_m])),
            "sim_fps_mean": float(np.mean([m["sim_fps"] for m in all_m])),
            "sim_fps_hollow_mean": float(np.mean([m["sim_fps"] for m in hol_m])),
            "hollow_marble_count": f"{sum(int(m['marble_contained']) for m in hol_m)}/{len(hol_m)}",
            "hollow_marble_pct": float(100.0 * np.mean([int(m["marble_contained"]) for m in hol_m])),
            "solid_fp_count": f"{sum(int(m['marble_contained']) for m in sol_m)}/{len(sol_m)}",
            "solid_fp_pct": float(100.0 * np.mean([int(m["marble_contained"]) for m in sol_m])),
        }
        if rn == "Mesh_CoACD":
            suite_a_summary[rn]["pre_coacd_chamfer_all_mm"] = float(np.mean([m["pre_coacd_chamfer_mm"] for m in all_m]))
            suite_a_summary[rn]["pre_coacd_chamfer_hollow_mm"] = float(np.mean([m["pre_coacd_chamfer_mm"] for m in hol_m]))
        elif rn == "Real2Nuxel_Fast":
            suite_a_summary[rn]["mujoco_collision_chamfer_all_mm"] = float(np.mean([m["mujoco_collision_chamfer_mm"] for m in all_m]))
            suite_a_summary[rn]["mujoco_collision_chamfer_hollow_mm"] = float(np.mean([m["mujoco_collision_chamfer_mm"] for m in hol_m]))
        s = suite_a_summary[rn]
        print(
            f"  {rn:<16} | CD={s['chamfer_all_mm']:5.2f}mm (H:{s['chamfer_hollow_mm']:4.2f}) | "
            f"Fit={s['fit_ms_mean']:7.1f}ms | UTF8={s['wire_utf8_bytes_mean']:8.0f}B (zlib:{s['wire_zlib_bytes_mean']:6.0f}B) | "
            f"FPS={s['sim_fps_mean']:7.0f} | Hollow={s['hollow_marble_count']} | SolidFP={s['solid_fp_count']} | MugC={s['mug_center_err_mm']:4.1f}mm",
            flush=True,
        )

    # ------------------------------------------------------------------
    # Suite B: Live Per-Episode Zero-Circularity Closed-Loop Benchmark
    # ------------------------------------------------------------------
    specs = build_episode_specs(args.n_per_obj)
    print(
        f"\n=== Running Suite B: Live Per-Episode Real YCB CoACD Closed-Loop Physical AI "
        f"({len(HOLLOW_YCB_OBJS)} vessels x {args.n_per_obj} = {len(specs)} paired episodes x {len(PIPELINES)} pipelines) ===",
        flush=True,
    )
    ep_tasks = [(sp, str(GT_CACHE), args.coacd_threads) for sp in specs]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        episodes = list(ex.map(_worker_suite_b_episode, ep_tasks))

    suite_b_summary = {}
    for pipe_name, rep_key, ctrl_mode in PIPELINES:
        rows_p = [ep["pipelines"][pipe_name] for ep in episodes]
        n_tot = len(rows_p)
        n_exec = sum(int(r["exec_success"]) for r in rows_p)
        n_simv = sum(int(r["sim_verified_success"]) for r in rows_p)
        n_int_ok = sum(int(r["internal_sim_cavity_ok"]) for r in rows_p)
        n_prec10 = sum(int(r["exec_success"] and r["final_center_err_mm"] <= 10.0) for r in rows_p)
        n_simv_prec10 = sum(int(r["sim_verified_success"] and r["final_center_err_mm"] <= 10.0) for r in rows_p)
        n_crush = sum(int(r["crushed"]) for r in rows_p)
        n_tip = sum(int(r["tipped"]) for r in rows_p)
        n_catch = sum(int(r["marble_contained"]) for r in rows_p)
        per_obj_exec = {}
        per_obj_simver = {}
        for obj in HOLLOW_YCB_OBJS:
            sub = [ep["pipelines"][pipe_name] for ep in episodes if ep["obj"] == obj]
            per_obj_exec[obj] = float(100.0 * np.mean([int(r["exec_success"]) for r in sub]))
            per_obj_simver[obj] = float(100.0 * np.mean([int(r["sim_verified_success"]) for r in sub]))
        suite_b_summary[pipe_name] = {
            "rep": rep_key,
            "ctrl": ctrl_mode,
            "n_episodes": n_tot,
            "internal_cavity_pass_count": n_int_ok,
            "internal_cavity_pass_pct": float(100.0 * n_int_ok / n_tot),
            "exec_success_count": n_exec,
            "exec_success_pct": float(100.0 * n_exec / n_tot),
            "sim_verified_count": n_simv,
            "sim_verified_pct": float(100.0 * n_simv / n_tot),
            "precision_10mm_count": n_prec10,
            "precision_10mm_pct": float(100.0 * n_prec10 / n_tot),
            "simver_precision_10mm_count": n_simv_prec10,
            "simver_precision_10mm_pct": float(100.0 * n_simv_prec10 / n_tot),
            "marble_catch_pct": float(100.0 * n_catch / n_tot),
            "crush_pct": float(100.0 * n_crush / n_tot),
            "tip_pct": float(100.0 * n_tip / n_tot),
            "max_ee_x_mm": float(max(r["max_ee_x_mm"] for r in rows_p)),
            "mean_center_err_mm": float(np.mean([r["final_center_err_mm"] for r in rows_p])),
            "median_center_err_mm": float(np.median([r["final_center_err_mm"] for r in rows_p])),
            "mu_mae": float(np.mean([r["mu_err"] for r in rows_p])),
            "bias_err_init_mm": float(np.mean([r["bias_err_init_mm"] for r in rows_p])),
            "bias_err_final_mm": float(np.mean([r["bias_err_final_mm"] for r in rows_p])),
            "mean_rep_fit_ms": float(np.mean([r["rep_fit_ms"] for r in rows_p])),
            "mean_rep_wire_utf8_bytes": float(np.mean([r["rep_wire_utf8_bytes"] for r in rows_p])),
            "mean_rep_raw_bin_bytes": float(np.mean([r["rep_raw_bin_bytes"] for r in rows_p])),
            "mean_plan_id_ms": float(np.mean([r["plan_id_ms"] for r in rows_p])),
            "per_obj_exec_pct": per_obj_exec,
            "per_obj_simver_pct": per_obj_simver,
        }
        sb = suite_b_summary[pipe_name]
        print(
            f"  {pipe_name:<24} | IntCav={sb['internal_cavity_pass_pct']:5.1f}% | SimVer={sb['sim_verified_pct']:5.1f}% | "
            f"Exec={sb['exec_success_pct']:5.1f}% | Prec10={sb['precision_10mm_pct']:5.1f}% | Err={sb['mean_center_err_mm']:4.1f}mm | "
            f"MaxX={sb['max_ee_x_mm']:5.1f}mm | Crush={sb['crush_pct']:4.1f}% | Tip={sb['tip_pct']:4.1f}% | "
            f"Bias:{sb['bias_err_init_mm']:4.1f}->{sb['bias_err_final_mm']:4.1f}mm",
            flush=True,
        )

    # Paired head-to-head McNemar-ready counts vs Nuxel_Full_JointID_MPC
    paired = {}
    base_name = "Nuxel_Full_JointID_MPC"
    for pipe_name, _, _ in PIPELINES:
        if pipe_name == base_name:
            continue
        bw = a_only = b_only = bf = 0
        sv_a = sv_b = pr_a = pr_b = sp_a = sp_b = 0
        err_diffs = []
        for ep in episodes:
            ra = ep["pipelines"][base_name]
            rb = ep["pipelines"][pipe_name]
            a = bool(ra["exec_success"])
            b = bool(rb["exec_success"])
            if a and b: bw += 1
            elif a and not b: a_only += 1
            elif not a and b: b_only += 1
            else: bf += 1
            sa_ok, sb_ok = bool(ra["sim_verified_success"]), bool(rb["sim_verified_success"])
            if sa_ok and not sb_ok: sv_a += 1
            elif sb_ok and not sa_ok: sv_b += 1
            pa_ok = bool(a and ra["final_center_err_mm"] <= 10.0)
            pb_ok = bool(b and rb["final_center_err_mm"] <= 10.0)
            if pa_ok and not pb_ok: pr_a += 1
            elif pb_ok and not pa_ok: pr_b += 1
            spa_ok = bool(sa_ok and ra["final_center_err_mm"] <= 10.0)
            spb_ok = bool(sb_ok and rb["final_center_err_mm"] <= 10.0)
            if spa_ok and not spb_ok: sp_a += 1
            elif spb_ok and not spa_ok: sp_b += 1
            err_diffs.append(float(rb["final_center_err_mm"] - ra["final_center_err_mm"]))
        paired[f"{base_name}_vs_{pipe_name}"] = {
            "both_win": bw, "nuxel_only": a_only, "other_only": b_only, "both_fail": bf,
            "net_gain_episodes": a_only - b_only,
            "delta_exec_pp": round(suite_b_summary[base_name]["exec_success_pct"] - suite_b_summary[pipe_name]["exec_success_pct"], 2),
            "simver_nuxel_only": sv_a, "simver_other_only": sv_b,
            "delta_simver_pp": round(suite_b_summary[base_name]["sim_verified_pct"] - suite_b_summary[pipe_name]["sim_verified_pct"], 2),
            "prec10_nuxel_only": pr_a, "prec10_other_only": pr_b,
            "delta_prec10_pp": round(suite_b_summary[base_name]["precision_10mm_pct"] - suite_b_summary[pipe_name]["precision_10mm_pct"], 2),
            "simver_prec10_nuxel_only": sp_a, "simver_prec10_other_only": sp_b,
            "delta_simver_prec10_pp": round(suite_b_summary[base_name]["simver_precision_10mm_pct"] - suite_b_summary[pipe_name]["simver_precision_10mm_pct"], 2),
            "mean_err_reduction_mm": round(float(np.mean(err_diffs)), 2),
        }

    extra_tracked = {
        "nuxel/_native/nuxel_fit_fast.c": ROOT / "nuxel/_native/nuxel_fit_fast.c",
        "nuxel/fast_fit.py": ROOT / "nuxel/fast_fit.py",
        "nuxel/physai_bench.py": ROOT / "nuxel/physai_bench.py",
        "experiments/build_v24_gt_coacd_cache.py": ROOT / "experiments/build_v24_gt_coacd_cache.py",
        "gt_coacd_manifest": GT_CACHE / "manifest.json",
        "frozen_history_manifest": hist_manifest_p,
    }
    pkg_versions = {}
    for pkg in ("mujoco", "numpy", "scipy", "trimesh", "coacd", "torch", "scikit-image"):
        try:
            pkg_versions[pkg] = importlib.metadata.version(pkg)
        except Exception:
            pkg_versions[pkg] = "unavailable"
    prov = collect_provenance(ROOT, script_path=Path(__file__), extra_files=extra_tracked)
    prov["benchmark"] = "Nuxel-PhysAI-Bench v2.4 (Live Per-Episode Equal-Budget Zero-Circularity Real YCB CoACD GT)"
    prov["gt_stl_verified_count"] = gt_check["verified_stl_count"]
    prov["frozen_history_verified_count"] = hist_verified_n
    prov["reused_suite_a"] = False
    prov["platform"] = platform.platform()
    prov["machine"] = platform.machine()
    prov["python_version"] = platform.python_version()
    prov["package_versions"] = pkg_versions
    prov["cross_arch_replay_note"] = (
        "Bit-for-bit trajectory replay holds on identical OS/CPU/libm/MuJoCo builds; "
        "cross-architecture replay (e.g. Linux x86_64 vs macOS arm64) may exhibit ~1-5 mm "
        "contact-bifurcation sensitivity on ~1-2% of episodes. Full episode_spec fields are "
        "stored per episode for exact same-platform verification."
    )
    prov["wall_time_s"] = round(time.perf_counter() - t_all0, 2)
    out_payload = {
        "provenance": prov,
        "suite_a": {
            "surface_sampling_protocol": {
                "metric_name": "2000-point representation-surface Chamfer",
                "OBB_SOR": "2000 uniform pts on finite-exponent OBB superquadric SDF zero-isosurface (eps=[0.12, 0.12], via sample_body_surface)",
                "ConvexHull_SOR": "2000 uniform pts on compact ConvexHull triangle surface",
                "Raw_L2_SQ": "2000 uniform pts on analytic single-SQ SDF zero-isosurface",
                "Voxel_Closed": "2000 uniform pts on 6-connected exterior-air-exposed outer voxel boundary faces (excluding shared internal faces and sealed interior cavities)",
                "Mesh_CoACD": "2000 uniform pts on concatenated final CoACD collision hull surfaces (pre-CoACD Marching Cubes surface Chamfer logged separately as pre_coacd_chamfer_mm)",
                "Real2Nuxel_Fast": "2000 uniform pts on analytic CSG SDF zero-isosurface (compiled MuJoCo collision proxy Chamfer logged separately as mujoco_collision_chamfer_mm)",
            },
            "summary": suite_a_summary,
            "rows": suite_a_rows,
        },
        "suite_b": {"summary": suite_b_summary, "paired_vs_nuxel_full": paired, "episodes": episodes},
    }
    out_file = OUT_DIR / "v24_physai_showdown_results.json"
    out_file.write_text(json.dumps(out_payload, indent=2))
    print(f"\nSaved full v2.4 results to {out_file} ({out_file.stat().st_size/1024:.1f} KB) in {time.perf_counter()-t_all0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
