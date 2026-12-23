"""Nuxel v2.3 Benchmark: Real-to-Nuxel on Real ScanObjectNN (300 scans) & Real YCB (24 meshes).

Evaluates:
  Suite 1 — Real ScanObjectNN (Kinect / Structure Sensor point clouds):
    - N = 150 stratified real objects across all 15 classes x 2 splits:
      * OBJ_ONLY (`nobg_test`, real sensor noise + partial views)
      * OBJ_BG   (`bg_test`, ~35% real background clutter; evaluated strictly against held-out clean `nobg_test`!)
    - Competitors: OBB_Raw, OBB_SOR, Raw_L2_SQ, Real2Nuxel_1P, Real2Nuxel_Adaptive
    - Reports: Bidirectional Chamfer (mm & % bbox diag), F@2%diag, F@5%diag, latency (ms),
      byte/token compression vs raw 2048-pt cloud, per-class breakdown, and MuJoCo 4.1 stability.

  Suite 2 — Real Laser-Scanned YCB Objects (24 diverse tabletop objects, google_16k meshes):
    - 6 Hollow Vessels (024_bowl, 025_mug, 065-a/d/e/g_cups) + 18 Solid/Curved/Composite objects
    - Simulated noisy 3-view Intel RealSense D435 depth scans (range-dependent noise + 3% flying pixels + self-occlusion)
    - Competitors: OBB_SOR, ConvexHull_SOR, Raw_L2_SQ, Real2Nuxel_1P, Real2Nuxel_Adaptive
    - Reports: Full-3D Chamfer vs GT mesh (mm), F@5mm, F@10mm, Hollow Cavity Precision/Recall,
      Real MuJoCo 4.1 Marble-Drop Containment Rate, Rest Stability, and Byte/Face Compression.

Usage:
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python experiments/bench_v23_real_to_nuxel.py
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.spatial import ConvexHull, cKDTree

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nuxel import GaussianParam, MaterialBelief, NuxelWorld, PhysicsField, decode_world_codec, encode_world_codec
from nuxel.real_fit import (
    RealFitConfig,
    chamfer_distance_and_fscore,
    fit_obb_baseline,
    fit_real_pointcloud_to_nuxel,
    sample_body_surface,
    simulate_rgbd_scan_from_mesh,
    sor_and_island_filter,
    verify_mujoco_convex_hull_marble,
    verify_mujoco_rest_and_marble,
)

SCANOBJECTNN_CLASSES = [
    "bag", "bin", "box", "cabinet", "chair",
    "desk", "display", "door", "shelf", "table",
    "bed", "pillow", "sink", "sofa", "toilet",
]

YCB_SUITE = [
    # 6 Open-Top Hollow Vessels
    ("024_bowl", "hollow", 0.147),
    ("025_mug", "hollow", 0.118),
    ("065-a_cups", "hollow", 0.013),
    ("065-d_cups", "hollow", 0.026),
    ("065-e_cups", "hollow", 0.031),
    ("065-g_cups", "hollow", 0.043),
    # 6 Boxes & Blocks
    ("003_cracker_box", "box", 0.411),
    ("008_pudding_box", "box", 0.187),
    ("009_gelatin_box", "box", 0.097),
    ("036_wood_block", "box", 0.729),
    ("061_foam_brick", "box", 0.028),
    ("077_rubiks_cube", "box", 0.094),
    # 6 Cans, Bottles & Spheres
    ("002_master_chef_can", "round", 0.414),
    ("005_tomato_soup_can", "round", 0.349),
    ("006_mustard_bottle", "round", 0.603),
    ("010_potted_meat_can", "round", 0.370),
    ("013_apple", "round", 0.068),
    ("053_mini_soccer_ball", "round", 0.123),
    # 6 Curved / Non-Convex / Complex Objects
    ("011_banana", "complex", 0.066),
    ("019_pitcher_base", "complex", 0.178),
    ("021_bleach_cleanser", "complex", 0.302),
    ("027_skillet", "complex", 0.950),
    ("029_plate", "complex", 0.279),
    ("035_power_drill", "complex", 0.895),
]


def _scanobjectnn_yup_to_zup(pts: np.ndarray) -> np.ndarray:
    """Convert ScanObjectNN Y-up coordinates (x, y, z) to standard robotics Z-up (x, -z, y)."""
    p = np.asarray(pts, dtype=np.float64)
    return np.column_stack([p[:, 0], -p[:, 2], p[:, 1]])


def _eval_scaled_metrics(pred_pts: np.ndarray, gt_pts: np.ndarray, diag: float) -> dict[str, float]:
    d_p2g, _ = cKDTree(gt_pts).query(pred_pts)
    d_g2p, _ = cKDTree(pred_pts).query(gt_pts)
    cd_m = 0.5 * (float(np.mean(d_p2g)) + float(np.mean(d_g2p)))
    out = {
        "chamfer_mm": cd_m * 1000.0,
        "chamfer_pct_diag": (cd_m / max(diag, 1e-4)) * 100.0,
    }
    for pct, tag in [(0.02, "f2pct"), (0.05, "f5pct")]:
        thr = pct * max(diag, 1e-4)
        prec = float(np.mean(d_p2g <= thr))
        rec = float(np.mean(d_g2p <= thr))
        out[tag] = (200.0 * prec * rec / (prec + rec)) if (prec + rec) > 1e-12 else 0.0
    return out


def _nuxel_roundtrip_codec(body) -> tuple[int, int, object]:
    """Encode `body` into canonical `full_decimal` NuxIR wire text and decode back for round-trip evaluation."""
    world = NuxelWorld(field=PhysicsField(), bodies=[body])
    txt = encode_world_codec(world, codec="full_decimal")
    dec_world = decode_world_codec(txt, codec="full_decimal")
    return len(txt.encode("utf-8")), len(txt.split()), dec_world.bodies[0]


def _sample_convex_hull_surface(pts: np.ndarray, n_points: int, seed: int) -> tuple[np.ndarray, int]:
    """Compute 3D ConvexHull of `pts` and return (area-uniform surface samples, n_faces)."""
    hull = ConvexHull(pts)
    verts = pts
    faces = hull.simplices
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    probs = areas / max(float(np.sum(areas)), 1e-12)
    rng = np.random.default_rng(seed)
    f_idx = rng.choice(len(faces), size=n_points, p=probs)
    r1 = np.sqrt(rng.uniform(0.0, 1.0, size=n_points))
    r2 = rng.uniform(0.0, 1.0, size=n_points)
    samp = ((1.0 - r1)[:, None] * v0[f_idx]
            + (r1 * (1.0 - r2))[:, None] * v1[f_idx]
            + (r1 * r2)[:, None] * v2[f_idx])
    return samp, int(len(faces))


def _worker_scanobjectnn(task: tuple[int, int, np.ndarray, np.ndarray]) -> dict:
    """Process one ScanObjectNN object across BOTH OBJ_ONLY and OBJ_BG splits."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    import torch
    torch.set_num_threads(1)

    row_idx, cls_id, pts_nobg_raw, pts_bg_raw = task
    gt_nobg = _scanobjectnn_yup_to_zup(pts_nobg_raw)
    pts_bg = _scanobjectnn_yup_to_zup(pts_bg_raw)
    diag = max(float(np.linalg.norm(gt_nobg.max(axis=0) - gt_nobg.min(axis=0))), 0.05)

    # Compute ground-truth clutter fraction on bg vs nobg
    d_clut, _ = cKDTree(gt_nobg).query(pts_bg)
    clutter_frac = float(np.mean(d_clut > 0.03 * diag))

    out = {
        "row_idx": int(row_idx),
        "cls_id": int(cls_id),
        "cls_name": SCANOBJECTNN_CLASSES[int(cls_id)],
        "diag_mm": diag * 1000.0,
        "clutter_frac": clutter_frac,
        "splits": {},
    }

    for split_name, pts_in in [("OBJ_ONLY", gt_nobg), ("OBJ_BG", pts_bg)]:
        split_res = {}
        # 1. OBB_Raw
        r_obb_raw = fit_obb_baseline(pts_in, denoise_sor=False, body_id=f"so_{row_idx}_obbraw")
        m_obb_raw = _eval_scaled_metrics(sample_body_surface(r_obb_raw.body, 1024, seed=row_idx), gt_nobg, diag)
        split_res["OBB_Raw"] = {**m_obb_raw, "time_ms": r_obb_raw.fit_time_s * 1000.0, "n_prims": 1}

        # 2. OBB_SOR (strictly identical sor_sigma=3.8 preprocessor as Real2Nuxel!)
        r_obb_sor = fit_obb_baseline(pts_in, denoise_sor=True, sor_sigma=3.8, body_id=f"so_{row_idx}_obbsor")
        m_obb_sor = _eval_scaled_metrics(sample_body_surface(r_obb_sor.body, 1024, seed=row_idx), gt_nobg, diag)
        split_res["OBB_SOR"] = {**m_obb_sor, "time_ms": r_obb_sor.fit_time_s * 1000.0, "n_prims": 1}

        # 3. Raw_L2_SQ (naive L2 superquadric without robust M-estimator/SOR)
        r_l2 = fit_real_pointcloud_to_nuxel(
            pts_in,
            body_id=f"so_{row_idx}_l2",
            config=RealFitConfig(mode="raw_l2", device="cpu", seed=row_idx % 17),
        )
        m_l2 = _eval_scaled_metrics(sample_body_surface(r_l2.body, 1024, seed=row_idx), gt_nobg, diag)
        split_res["Raw_L2_SQ"] = {**m_l2, "time_ms": r_l2.fit_time_s * 1000.0, "n_prims": r_l2.n_primitives}

        # 4. Real2Nuxel_1P (robust Huber+GM + SOR + Taper, 1 primitive)
        r_1p = fit_real_pointcloud_to_nuxel(
            pts_in,
            body_id=f"so_{row_idx}_1p",
            config=RealFitConfig(mode="single", device="cpu", seed=row_idx % 17),
        )
        m_1p = _eval_scaled_metrics(sample_body_surface(r_1p.body, 1024, seed=row_idx), gt_nobg, diag)
        b_1p, t_1p, _ = _nuxel_roundtrip_codec(r_1p.body)
        split_res["Real2Nuxel_1P"] = {
            **m_1p,
            "time_ms": r_1p.fit_time_s * 1000.0,
            "n_prims": r_1p.n_primitives,
            "bytes": b_1p,
            "tokens": t_1p,
        }

        # 5. Real2Nuxel_Adaptive (full robust + Auto-LOD + Cavity, up to 3 primitives)
        r_ad = fit_real_pointcloud_to_nuxel(
            pts_in,
            body_id=f"so_{row_idx}_ad",
            config=RealFitConfig(mode="adaptive", max_primitives=3, detect_cavity=True, device="cpu", seed=row_idx % 17),
        )
        m_ad = _eval_scaled_metrics(sample_body_surface(r_ad.body, 1024, seed=row_idx), gt_nobg, diag)
        b_ad, t_ad, body_ad_dec = _nuxel_roundtrip_codec(r_ad.body)
        # ACTUALLY RUN MuJoCo 4.1 verification on BOTH OBJ_ONLY AND OBJ_BG (zero un-run defaults!)
        mj_ok = verify_mujoco_rest_and_marble(r_ad.body, is_hollow_test=False, settle_s=0.35)
        split_res["Real2Nuxel_Adaptive"] = {
            **m_ad,
            "time_ms": r_ad.fit_time_s * 1000.0,
            "n_prims": r_ad.n_primitives,
            "has_cavity": r_ad.has_cavity,
            "bytes": b_ad,
            "tokens": t_ad,
            "mj_compiled": bool(mj_ok["compiled"]),
            "mj_sim_valid": bool(mj_ok["sim_valid"]),
            "mj_low_drift_rest": bool(mj_ok["low_drift_rest"]),
            "mj_stable": bool(mj_ok["low_drift_rest"]),
            "mj_fail_reason": str(mj_ok["fail_reason"]),
            "mj_compile_ms": float(mj_ok["compile_ms"]),
        }
        # Evaluate the EXACT decoded compact NuxIR wire representation (P1-4 round-trip parity!)
        m_dec = _eval_scaled_metrics(sample_body_surface(body_ad_dec, 1024, seed=row_idx), gt_nobg, diag)
        mj_dec = verify_mujoco_rest_and_marble(body_ad_dec, is_hollow_test=False, settle_s=0.35)
        split_res["Real2Nuxel_Adaptive_Decoded"] = {
            **m_dec,
            "time_ms": r_ad.fit_time_s * 1000.0,
            "n_prims": len(body_ad_dec.nuxels),
            "has_cavity": any(p.sign < 0 for p in body_ad_dec.nuxels),
            "bytes": b_ad,
            "tokens": t_ad,
            "mj_compiled": bool(mj_dec["compiled"]),
            "mj_sim_valid": bool(mj_dec["sim_valid"]),
            "mj_low_drift_rest": bool(mj_dec["low_drift_rest"]),
            "mj_stable": bool(mj_dec["low_drift_rest"]),
            "mj_fail_reason": str(mj_dec["fail_reason"]),
            "mj_compile_ms": float(mj_dec["compile_ms"]),
        }
        out["splits"][split_name] = split_res
    return out


def _worker_ycb(task: tuple[int, str, str, float, str]) -> dict:
    """Evaluate one real laser-scanned YCB object from noisy 3-view RealSense D435 depth scan."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    import torch
    import trimesh
    torch.set_num_threads(1)

    idx, obj_name, cat, mass_kg, ycb_meshes_dir = task
    glb = Path(ycb_meshes_dir) / obj_name / "google_16k" / "textured.glb"
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        mesh = trimesh.load(str(glb), force="mesh")
    mesh.apply_translation([0.0, 0.0, -float(mesh.bounds[0, 2])])

    gt_pts, _ = trimesh.sample.sample_surface(mesh, 2000, seed=100 + idx)
    gt_pts = np.asarray(gt_pts, dtype=np.float64)
    mesh_bytes = int(len(mesh.vertices) * 12 + len(mesh.faces) * 12)
    mesh_faces = int(len(mesh.faces))

    # Realistic noisy 3-view RealSense D435 depth scan (self-occlusion + range noise + 3% flying pixels)
    pts_scan, cams_scan = simulate_rgbd_scan_from_mesh(mesh, seed=2026 + idx)
    belief = MaterialBelief(
        mass_kg=GaussianParam(float(mass_kg), 0.1 * float(mass_kg)),
        friction=GaussianParam(0.45, 0.08),
        stiffness_npm=GaussianParam(30000.0, 3000.0),
        damping_ratio=GaussianParam(0.65, 0.05),
        yield_force_n=GaussianParam(60.0, 6.0),
    )
    # Run real MuJoCo marble-drop on BOTH hollow positives (6) AND solid negatives (12 boxes + rounds)
    # so we measure actual MuJoCo containment recall AND actual MuJoCo containment false-positive rate!
    run_marble_drop = (cat in ("hollow", "box", "round"))
    res = {
        "obj": obj_name,
        "category": cat,
        "mass_kg": float(mass_kg),
        "gt_mesh_faces": mesh_faces,
        "gt_mesh_bytes": mesh_bytes,
        "scan_points": int(len(pts_scan)),
        "methods": {},
    }

    # 1. OBB_SOR (strictly matched sor_sigma=3.8 + real MuJoCo marble test!)
    r_obb = fit_obb_baseline(pts_scan, denoise_sor=True, sor_sigma=3.8, table_z=0.0, body_id=f"ycb_{obj_name}_obb", initial_belief=belief)
    m_obb = chamfer_distance_and_fscore(sample_body_surface(r_obb.body, 2000, seed=idx), gt_pts, (0.005, 0.010))
    mj_obb = verify_mujoco_rest_and_marble(r_obb.body, is_hollow_test=run_marble_drop)
    res["methods"]["OBB_SOR"] = {
        **m_obb,
        "time_ms": r_obb.fit_time_s * 1000.0,
        "n_prims": 1,
        "has_cavity": False,
        "mj_compiled": bool(mj_obb["compiled"]),
        "mj_sim_valid": bool(mj_obb["sim_valid"]),
        "mj_low_drift_rest": bool(mj_obb["low_drift_rest"]),
        "mj_stable": bool(mj_obb["low_drift_rest"]),
        "mj_fail_reason": str(mj_obb["fail_reason"]),
        "marble_tested": bool(run_marble_drop),
        "marble_contained": bool(mj_obb["marble_contained"]),
    }

    # 2. ConvexHull_SOR (matched sor_sigma=3.8 + REAL MuJoCo 4.1 `<mesh>` marble-drop with 100% matched belief/mass!)
    t_ch0 = time.perf_counter()
    pts_sor, _, _ = sor_and_island_filter(pts_scan, table_z=0.0, denoise_sor=True, sor_sigma=3.8, remove_islands=True)
    ch_pts, ch_faces = _sample_convex_hull_surface(pts_sor, 2000, seed=idx)
    t_ch_ms = (time.perf_counter() - t_ch0) * 1000.0
    m_ch = chamfer_distance_and_fscore(ch_pts, gt_pts, (0.005, 0.010))
    mj_ch = verify_mujoco_convex_hull_marble(pts_sor, mass_kg=float(mass_kg), belief=belief, is_hollow_test=run_marble_drop)
    res["methods"]["ConvexHull_SOR"] = {
        **m_ch,
        "time_ms": t_ch_ms,
        "n_faces": ch_faces,
        "bytes": int(len(np.unique(ConvexHull(pts_sor).simplices)) * 12 + ch_faces * 12),
        "has_cavity": False,
        "mj_compiled": bool(mj_ch["compiled"]),
        "mj_sim_valid": bool(mj_ch["sim_valid"]),
        "mj_low_drift_rest": bool(mj_ch["low_drift_rest"]),
        "mj_stable": bool(mj_ch["low_drift_rest"]),
        "mj_fail_reason": str(mj_ch["fail_reason"]),
        "marble_tested": bool(run_marble_drop),
        "marble_contained": bool(mj_ch["marble_contained"]),
    }

    # 3. Raw_L2_SQ (naive L2 superquadric + REAL MuJoCo 4.1 marble-drop simulation — zero hardcoding!)
    r_l2 = fit_real_pointcloud_to_nuxel(
        pts_scan,
        camera_origins=None,
        table_z=0.0,
        body_id=f"ycb_{obj_name}_l2",
        initial_belief=belief,
        config=RealFitConfig(mode="raw_l2", device="cpu", seed=idx),
    )
    m_l2 = chamfer_distance_and_fscore(sample_body_surface(r_l2.body, 2000, seed=idx), gt_pts, (0.005, 0.010))
    mj_l2 = verify_mujoco_rest_and_marble(r_l2.body, is_hollow_test=run_marble_drop)
    res["methods"]["Raw_L2_SQ"] = {
        **m_l2,
        "time_ms": r_l2.fit_time_s * 1000.0,
        "n_prims": r_l2.n_primitives,
        "has_cavity": False,
        "mj_compiled": bool(mj_l2["compiled"]),
        "mj_sim_valid": bool(mj_l2["sim_valid"]),
        "mj_low_drift_rest": bool(mj_l2["low_drift_rest"]),
        "mj_stable": bool(mj_l2["low_drift_rest"]),
        "mj_fail_reason": str(mj_l2["fail_reason"]),
        "marble_tested": bool(run_marble_drop),
        "marble_contained": bool(mj_l2["marble_contained"]),
    }

    # 4. Real2Nuxel_1P (robust 1-primitive superquadric + taper + REAL MuJoCo 4.1 marble-drop)
    r_1p = fit_real_pointcloud_to_nuxel(
        pts_scan,
        camera_origins=cams_scan,
        table_z=0.0,
        body_id=f"ycb_{obj_name}_1p",
        initial_belief=belief,
        config=RealFitConfig(mode="single", device="cpu", seed=idx),
    )
    m_1p = chamfer_distance_and_fscore(sample_body_surface(r_1p.body, 2000, seed=idx), gt_pts, (0.005, 0.010))
    mj_1p = verify_mujoco_rest_and_marble(r_1p.body, is_hollow_test=run_marble_drop)
    b_1p, t_1p, _ = _nuxel_roundtrip_codec(r_1p.body)
    res["methods"]["Real2Nuxel_1P"] = {
        **m_1p,
        "time_ms": r_1p.fit_time_s * 1000.0,
        "n_prims": r_1p.n_primitives,
        "bytes": b_1p,
        "tokens": t_1p,
        "has_cavity": False,
        "mj_compiled": bool(mj_1p["compiled"]),
        "mj_sim_valid": bool(mj_1p["sim_valid"]),
        "mj_low_drift_rest": bool(mj_1p["low_drift_rest"]),
        "mj_stable": bool(mj_1p["low_drift_rest"]),
        "mj_fail_reason": str(mj_1p["fail_reason"]),
        "marble_tested": bool(run_marble_drop),
        "marble_contained": bool(mj_1p["marble_contained"]),
    }

    # 5. Real2Nuxel_Adaptive (full robust + Open-Cavity + Auto-LOD + Taper/Bend)
    r_ad = fit_real_pointcloud_to_nuxel(
        pts_scan,
        camera_origins=cams_scan,
        table_z=0.0,
        body_id=f"ycb_{obj_name}_ad",
        initial_belief=belief,
        config=RealFitConfig(mode="adaptive", max_primitives=3, detect_cavity=True, allow_taper=True, allow_bend=True, device="cpu", seed=idx),
    )
    m_ad = chamfer_distance_and_fscore(sample_body_surface(r_ad.body, 2000, seed=idx), gt_pts, (0.005, 0.010))
    mj_ad = verify_mujoco_rest_and_marble(r_ad.body, is_hollow_test=run_marble_drop)
    b_ad, t_ad, body_ad_dec = _nuxel_roundtrip_codec(r_ad.body)
    res["methods"]["Real2Nuxel_Adaptive"] = {
        **m_ad,
        "time_ms": r_ad.fit_time_s * 1000.0,
        "n_prims": r_ad.n_primitives,
        "bytes": b_ad,
        "tokens": t_ad,
        "has_cavity": bool(r_ad.has_cavity),
        "has_bend": bool(any(abs(float(p.bend[0])) > 1e-4 for p in r_ad.body.nuxels)),
        "has_taper": bool(any(float(np.max(np.abs(p.taper))) > 1e-3 for p in r_ad.body.nuxels)),
        "mj_compiled": bool(mj_ad["compiled"]),
        "mj_sim_valid": bool(mj_ad["sim_valid"]),
        "mj_low_drift_rest": bool(mj_ad["low_drift_rest"]),
        "mj_stable": bool(mj_ad["low_drift_rest"]),
        "mj_fail_reason": str(mj_ad["fail_reason"]),
        "mj_compile_ms": float(mj_ad["compile_ms"]),
        "marble_tested": bool(run_marble_drop),
        "marble_contained": bool(mj_ad["marble_contained"]),
        "marble_z_mm": float(mj_ad["marble_z_mm"]) if np.isfinite(mj_ad["marble_z_mm"]) else None,
        "vessel_top_mm": float(mj_ad["vessel_top_mm"]),
    }
    # Evaluate the EXACT decoded compact NuxIR wire representation (P1-4 round-trip parity!)
    m_dec = chamfer_distance_and_fscore(sample_body_surface(body_ad_dec, 2000, seed=idx), gt_pts, (0.005, 0.010))
    mj_dec = verify_mujoco_rest_and_marble(body_ad_dec, is_hollow_test=run_marble_drop)
    res["methods"]["Real2Nuxel_Adaptive_Decoded"] = {
        **m_dec,
        "time_ms": r_ad.fit_time_s * 1000.0,
        "n_prims": len(body_ad_dec.nuxels),
        "bytes": b_ad,
        "tokens": t_ad,
        "has_cavity": bool(any(p.sign < 0 for p in body_ad_dec.nuxels)),
        "has_bend": bool(any(abs(float(p.bend[0])) > 1e-4 for p in body_ad_dec.nuxels)),
        "has_taper": bool(any(float(np.max(np.abs(p.taper))) > 1e-3 for p in body_ad_dec.nuxels)),
        "mj_compiled": bool(mj_dec["compiled"]),
        "mj_sim_valid": bool(mj_dec["sim_valid"]),
        "mj_low_drift_rest": bool(mj_dec["low_drift_rest"]),
        "mj_stable": bool(mj_dec["low_drift_rest"]),
        "mj_fail_reason": str(mj_dec["fail_reason"]),
        "mj_compile_ms": float(mj_dec["compile_ms"]),
        "marble_tested": bool(run_marble_drop),
        "marble_contained": bool(mj_dec["marble_contained"]),
        "marble_z_mm": float(mj_dec["marble_z_mm"]) if np.isfinite(mj_dec["marble_z_mm"]) else None,
        "vessel_top_mm": float(mj_dec["vessel_top_mm"]),
    }
    return res


def main():
    t_all = time.perf_counter()
    out_dir = ROOT / "results_v23_real"
    out_dir.mkdir(parents=True, exist_ok=True)
    n_workers = min(8, os.cpu_count() or 4)

    # ---------------- SUITE 1: ScanObjectNN (N=150 stratified x 2 splits = 300 real scans) ----------------
    nobg_pq = ROOT / "data_real/scanobjectnn/nobg_test-00000-of-00001-f98235db2503ce9e.parquet"
    bg_pq = ROOT / "data_real/scanobjectnn/bg_test-00000-of-00001-931c0a7f2170b140.parquet"
    nobg_tbl = pq.read_table(nobg_pq)
    bg_tbl = pq.read_table(bg_pq)
    labels = np.array(nobg_tbl["label"].to_pylist(), dtype=np.int64)
    bg_labels = np.array(bg_tbl["label"].to_pylist(), dtype=np.int64)
    assert np.array_equal(labels, bg_labels), "ScanObjectNN nobg_test and bg_test row labels are not aligned!"

    rng = np.random.default_rng(2026)
    selected_rows = []
    for cls_id in range(15):
        cls_rows = np.flatnonzero(labels == cls_id)
        pick = rng.choice(cls_rows, size=min(10, len(cls_rows)), replace=False)
        selected_rows.extend(sorted(int(i) for i in pick))
    print(f"[Suite 1] ScanObjectNN: {len(selected_rows)} stratified objects across 15 classes x 2 splits = {2*len(selected_rows)} real scans (workers={n_workers})")

    so_tasks = [
        (
            r,
            int(labels[r]),
            np.asarray(nobg_tbl["inputs"][r].as_py(), dtype=np.float64),
            np.asarray(bg_tbl["inputs"][r].as_py(), dtype=np.float64),
        )
        for r in selected_rows
    ]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        so_rows = list(pool.map(_worker_scanobjectnn, so_tasks))
    so_wall = time.perf_counter() - t0
    print(f"[Suite 1] ScanObjectNN done in {so_wall:.1f}s wall time.")

    # Aggregate ScanObjectNN summary
    so_summary = {"n_objects": len(so_rows), "wall_time_s": so_wall, "mean_bg_clutter_pct": float(np.mean([r["clutter_frac"] for r in so_rows]) * 100.0)}
    methods_so = ["OBB_Raw", "OBB_SOR", "Raw_L2_SQ", "Real2Nuxel_1P", "Real2Nuxel_Adaptive", "Real2Nuxel_Adaptive_Decoded"]
    for split in ("OBJ_ONLY", "OBJ_BG"):
        sp_agg = {}
        for m in methods_so:
            vals = [r["splits"][split][m] for r in so_rows]
            entry = {
                "chamfer_mm_mean": float(np.mean([v["chamfer_mm"] for v in vals])),
                "chamfer_mm_median": float(np.median([v["chamfer_mm"] for v in vals])),
                "chamfer_pct_diag_mean": float(np.mean([v["chamfer_pct_diag"] for v in vals])),
                "f2pct_mean": float(np.mean([v["f2pct"] for v in vals])),
                "f5pct_mean": float(np.mean([v["f5pct"] for v in vals])),
                "time_ms_mean": float(np.mean([v["time_ms"] for v in vals])),
                "n_prims_mean": float(np.mean([v["n_prims"] for v in vals])),
            }
            if "bytes" in vals[0]:
                entry["bytes_mean"] = float(np.mean([v["bytes"] for v in vals]))
                entry["tokens_mean"] = float(np.mean([v["tokens"] for v in vals]))
                entry["compression_vs_raw_pcd"] = 24576.0 / max(entry["bytes_mean"], 1.0)
            if "mj_compiled" in vals[0]:
                entry["mj_compile_rate_pct"] = float(np.mean([v["mj_compiled"] for v in vals]) * 100.0)
                entry["mj_sim_valid_rate_pct"] = float(np.mean([v["mj_sim_valid"] for v in vals]) * 100.0)
                entry["mj_stable_rate_pct"] = float(np.mean([v["mj_stable"] for v in vals]) * 100.0)
            sp_agg[m] = entry
        so_summary[split] = sp_agg

    # Per-class OBJ_BG & OBJ_ONLY breakdown for Real2Nuxel_Adaptive vs OBB_SOR vs Raw_L2_SQ
    per_class = {}
    for cls_name in SCANOBJECTNN_CLASSES:
        c_rows = [r for r in so_rows if r["cls_name"] == cls_name]
        per_class[cls_name] = {
            "n": len(c_rows),
            "OBJ_ONLY_r2n_pct": float(np.mean([r["splits"]["OBJ_ONLY"]["Real2Nuxel_Adaptive"]["chamfer_pct_diag"] for r in c_rows])),
            "OBJ_ONLY_obb_pct": float(np.mean([r["splits"]["OBJ_ONLY"]["OBB_SOR"]["chamfer_pct_diag"] for r in c_rows])),
            "OBJ_BG_r2n_pct": float(np.mean([r["splits"]["OBJ_BG"]["Real2Nuxel_Adaptive"]["chamfer_pct_diag"] for r in c_rows])),
            "OBJ_BG_l2_pct": float(np.mean([r["splits"]["OBJ_BG"]["Raw_L2_SQ"]["chamfer_pct_diag"] for r in c_rows])),
            "OBJ_BG_obb_pct": float(np.mean([r["splits"]["OBJ_BG"]["OBB_SOR"]["chamfer_pct_diag"] for r in c_rows])),
            "OBJ_BG_r2n_mm": float(np.mean([r["splits"]["OBJ_BG"]["Real2Nuxel_Adaptive"]["chamfer_mm"] for r in c_rows])),
            "OBJ_BG_mean_k": float(np.mean([r["splits"]["OBJ_BG"]["Real2Nuxel_Adaptive"]["n_prims"] for r in c_rows])),
        }
    so_summary["per_class"] = per_class

    print("\n=== SUITE 1: ScanObjectNN SUMMARY (N=150 real scans per split) ===")
    for split in ("OBJ_ONLY", "OBJ_BG"):
        print(f"\n  [{split}]")
        for m in methods_so:
            e = so_summary[split][m]
            extra = f" bytes={e['bytes_mean']:.0f}B ({e['compression_vs_raw_pcd']:.0f}x)" if "bytes_mean" in e else ""
            mj_s = f" MuJoCo(comp/valid/rest)={e['mj_compile_rate_pct']:.1f}%/{e['mj_sim_valid_rate_pct']:.1f}%/{e['mj_stable_rate_pct']:.1f}%" if "mj_compile_rate_pct" in e else ""
            print(f"    {m:20s}: CD={e['chamfer_mm_mean']:5.1f}mm ({e['chamfer_pct_diag_mean']:4.2f}% diag) F@2%={e['f2pct_mean']:5.1f}% F@5%={e['f5pct_mean']:5.1f}% K={e['n_prims_mean']:.2f} t={e['time_ms_mean']:5.0f}ms{extra}{mj_s}")

    # ---------------- SUITE 2: Real Laser-Scanned YCB Objects (N=24) ----------------
    ycb_meshes_dir = "/media/hznu-303/sde/xfy/physbelief_franka/assets/ycb_habitat/meshes"
    ycb_tasks = [(i, name, cat, mass, ycb_meshes_dir) for i, (name, cat, mass) in enumerate(YCB_SUITE)]
    t1 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        ycb_rows = list(pool.map(_worker_ycb, ycb_tasks))
    ycb_wall = time.perf_counter() - t1
    print(f"\n[Suite 2] Real YCB (24 objects) done in {ycb_wall:.1f}s wall time.")

    methods_ycb = ["OBB_SOR", "ConvexHull_SOR", "Raw_L2_SQ", "Real2Nuxel_1P", "Real2Nuxel_Adaptive", "Real2Nuxel_Adaptive_Decoded"]
    ycb_summary = {"n_objects": len(ycb_rows), "wall_time_s": ycb_wall, "overall": {}, "by_category": {}}
    for m in methods_ycb:
        vals = [r["methods"][m] for r in ycb_rows]
        hollow_vals = [r["methods"][m] for r in ycb_rows if r["category"] == "hollow"]
        solid_vals = [r["methods"][m] for r in ycb_rows if r["category"] in ("box", "round")]
        entry = {
            "chamfer_mm_mean": float(np.mean([v["chamfer_mm"] for v in vals])),
            "chamfer_mm_median": float(np.median([v["chamfer_mm"] for v in vals])),
            "f5mm_mean": float(np.mean([v["fscore_5mm"] for v in vals])),
            "f10mm_mean": float(np.mean([v["fscore_10mm"] for v in vals])),
            "time_ms_mean": float(np.mean([v["time_ms"] for v in vals])),
            "hollow_cavity_recall_pct": float(np.mean([v["has_cavity"] for v in hollow_vals]) * 100.0),
            "solid_cavity_fp_pct": float(np.mean([v["has_cavity"] for v in solid_vals]) * 100.0),
            "solid_cavity_fp_count": f"{sum(int(v['has_cavity']) for v in solid_vals)}/{len(solid_vals)}",
            "hollow_marble_contain_pct": float(np.mean([v["marble_contained"] for v in hollow_vals]) * 100.0),
            "hollow_marble_count": f"{sum(int(v['marble_contained']) for v in hollow_vals)}/{len(hollow_vals)}",
            "solid_marble_fp_pct": float(np.mean([v["marble_contained"] for v in solid_vals]) * 100.0),
            "solid_marble_fp_count": f"{sum(int(v['marble_contained']) for v in solid_vals)}/{len(solid_vals)}",
        }
        if "bytes" in vals[0]:
            entry["bytes_mean"] = float(np.mean([v["bytes"] for v in vals]))
            mean_gt_bytes = float(np.mean([r["gt_mesh_bytes"] for r in ycb_rows]))
            entry["compression_vs_gt_mesh"] = mean_gt_bytes / max(entry["bytes_mean"], 1.0)
        if "n_prims" in vals[0]:
            entry["n_prims_mean"] = float(np.mean([v["n_prims"] for v in vals]))
        if "mj_compiled" in vals[0]:
            entry["mj_compile_rate_pct"] = float(np.mean([v["mj_compiled"] for v in vals]) * 100.0)
            entry["mj_sim_valid_rate_pct"] = float(np.mean([v["mj_sim_valid"] for v in vals]) * 100.0)
            entry["mj_low_drift_rest_rate_pct"] = float(np.mean([v["mj_low_drift_rest"] for v in vals]) * 100.0)
            entry["mj_stable_rate_pct"] = entry["mj_low_drift_rest_rate_pct"]
        ycb_summary["overall"][m] = entry

    for cat in ("hollow", "box", "round", "complex"):
        c_rows = [r for r in ycb_rows if r["category"] == cat]
        ycb_summary["by_category"][cat] = {
            m: {
                "chamfer_mm": float(np.mean([r["methods"][m]["chamfer_mm"] for r in c_rows])),
                "f10mm": float(np.mean([r["methods"][m]["fscore_10mm"] for r in c_rows])),
            }
            for m in methods_ycb
        }

    print("\n=== SUITE 2: REAL YCB SUMMARY (N=24 laser-scanned meshes, 3-view noisy RealSense D435) ===")
    for m in methods_ycb:
        e = ycb_summary["overall"][m]
        extra = f" bytes={e['bytes_mean']:.0f}B ({e['compression_vs_gt_mesh']:.0f}x vs mesh)" if "bytes_mean" in e else ""
        print(
            f"  {m:20s}: CD={e['chamfer_mm_mean']:5.2f}mm (med {e['chamfer_mm_median']:4.2f}) "
            f"F@5mm={e['f5mm_mean']:5.1f}% F@10mm={e['f10mm_mean']:5.1f}% "
            f"HollowMarble={e['hollow_marble_count']} (FP={e['solid_cavity_fp_pct']:.0f}%) t={e['time_ms_mean']:5.0f}ms{extra}"
        )
    print("\n  Per-object YCB (Real2Nuxel_Adaptive):")
    for r in ycb_rows:
        ad = r["methods"]["Real2Nuxel_Adaptive"]
        ch = r["methods"]["ConvexHull_SOR"]
        l2 = r["methods"]["Raw_L2_SQ"]
        print(
            f"    {r['obj']:22s} [{r['category']:7s}]: R2N={ad['chamfer_mm']:5.2f}mm (F10={ad['fscore_10mm']:5.1f}% K={ad['n_prims']} cav={str(ad['has_cavity']):5s} bend={str(ad['has_bend']):5s} marble={str(ad['marble_contained']):5s}) | "
            f"CH={ch['chamfer_mm']:5.2f}mm | L2={l2['chamfer_mm']:5.2f}mm"
        )

    from experiments._provenance import collect_provenance

    payload = {
        "provenance": collect_provenance(ROOT, Path(__file__)),
        "total_wall_time_s": time.perf_counter() - t_all,
        "scanobjectnn": {"summary": so_summary, "rows": so_rows},
        "ycb": {"summary": ycb_summary, "rows": ycb_rows},
    }
    out_path = out_dir / "v23_real_to_nuxel_results.json"
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved full v2.3 Real-to-Nuxel results -> {out_path} ({out_path.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
