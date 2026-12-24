"""Run Direction-1B Instance-Guided Cluttered Multi-Object Real-YCB Tabletop Showdown (Zero-Circularity).

Evaluates 12 cluttered 6-object real laser-scanned YCB tabletop scenes (72 cluttered objects total) under
multi-view Z-buffer occlusion with realistic RealSense D435 depth noise (1.1 mm Gaussian + 1.2% outliers)
using provided instance masks, across 4 competing scene representations under strictly matched 6-thread
per-scene budgets (inclusive of wire serialization):
  1. Scene_OBB           (per-object OBB_SOR, 6 workers)
  2. Scene_Voxel_Closed  (per-object 6 mm closed voxel boxes, 6 workers)
  3. Scene_Mesh_CoACD    (per-object 5 mm MC + official CoACD, 6 workers x omp_threads=1)
  4. Scene_Nuxel_Fast    (fit_cluttered_scene_to_nuxel: C99 multi-part Real2Nuxel, 6 workers x 1 part worker)

Metrics across 12 cluttered 6-object scenes (72 real cluttered YCB objects total):
  - Whole-scene reconstruction Chamfer (mm), F@5mm, F@10mm vs true placed YCB meshes
  - Matched-budget whole-scene wall-clock fit time (s), inclusive of wire serialization
  - Whole-scene lossless wire UTF-8 & zlib byte footprint
  - Whole-scene MuJoCo 4.1.0 multi-object 500-step FPS & unified COM (`d.xipos`) static settling drift + tilt
  - FULL 6-OBJECT CLUTTERED hollow-vessel marble containment (N=24 hollow vessels dropped inside the full
    6-object reconstructed MuJoCo scene with strict active upward contact & zero floor contact!)
  - Cluttered 80 mm parallel-jaw target grasp-and-lift (N=36 paired episodes on EXTERNAL multi-object
    CoACD GT: must stably lift target >= 65 mm with opposing finger contacts, max jaw gap <= 80.5 mm,
    AND keep ALL 5 neighboring objects undisturbed < 35 mm across the ENTIRE trajectory max_{t,j}!)
  - Episode-level exact two-sided McNemar & DP-Wilcoxon tests + scene-level exact 2^12 sign-flip p-values.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import contextlib
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any

# Prevent OpenMP oversubscription across worker processes & threads
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import mujoco
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import binomtest, rankdata
import trimesh

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments._provenance import collect_provenance
from nuxel.bridges.mujoco_bridge import compile_to_mujoco_xml
from nuxel.field import PhysicsField
from nuxel.multipart_bench import (
    CAUSAL_PRIOR_MASS_KG,
    build_mesh_coacd_rep_v25,
    build_voxel_closed_rep_v25,
    extract_nuxel_hybrid_grasp_pool,
    extract_thin_grasp_from_surface,
    sample_mesh_parts_surface_v25,
    sample_voxel_surface_v25,
    serialize_nuxel_v25_wire,
)
from nuxel.multipart_fast import eval_body_sdf_c99
from nuxel.multipart_fit import sample_body_surface_v25
from nuxel.physai_bench import MARBLE_RADIUS
from nuxel.primitives import GaussianParam, MaterialBelief, Nuxel, NuxelBody
from nuxel.real_fit import RealFitConfig, fit_obb_baseline, sor_and_island_filter
from nuxel.scene_fit import SceneFitConfig, fit_cluttered_scene_to_nuxel
from nuxel.world import NuxelWorld

YCB_ROOT = Path("/media/hznu-303/sde/xfy/physbelief_franka/assets/ycb_habitat/meshes")
OUT_DIR = ROOT / "results_v26_scene_3dgs"
GT_SCENE_CACHE = OUT_DIR / "gt_scene_coacd_cache"

V26_SOURCE_FILES = [
    "nuxel/_native/nuxel_scene_fast.c",
    "nuxel/multipart_fast.py",
    "nuxel/scene_fit.py",
    "experiments/run_v26_scene_showdown.py",
]

# 12 real laser-scanned YCB objects spanning hollow vessels, multi-part tools, and rigid everyday items
SCENE_YCB_CATALOG: dict[str, dict[str, Any]] = {
    "025_mug": {"cat": "hollow_handle", "mass_kg": 0.118},
    "024_bowl": {"cat": "hollow", "mass_kg": 0.147},
    "065-d_cups": {"cat": "hollow", "mass_kg": 0.045},
    "065-g_cups": {"cat": "hollow", "mass_kg": 0.055},
    "035_power_drill": {"cat": "multipart", "mass_kg": 0.360},
    "048_hammer": {"cat": "multipart", "mass_kg": 0.320},
    "033_spatula": {"cat": "multipart", "mass_kg": 0.085},
    "051_large_clamp": {"cat": "multipart", "mass_kg": 0.125},
    "003_cracker_box": {"cat": "rigid", "mass_kg": 0.411},
    "005_tomato_soup_can": {"cat": "rigid", "mass_kg": 0.349},
    "008_pudding_box": {"cat": "rigid", "mass_kg": 0.187},
    "077_rubiks_cube": {"cat": "rigid", "mass_kg": 0.094},
}

HOLLOW_SCENE_SET = {"025_mug", "024_bowl", "065-d_cups", "065-g_cups"}
MULTIPART_TARGET_SET = {"035_power_drill", "048_hammer", "033_spatula", "051_large_clamp", "025_mug"}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _find_table_geoms(m: mujoco.MjModel) -> set[int]:
    """Locate ALL tabletop/floor collision geoms robustly across both Nuxel (`table_p0`/`table_t0`) and XML (`table`/`floor`)."""
    table_gids: set[int] = set()
    for bname in ("table", "floor"):
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, bname)
        if bid >= 0:
            for gid in range(m.ngeom):
                if int(m.geom_bodyid[gid]) == bid:
                    table_gids.add(gid)
    for gid in range(m.ngeom):
        gname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        if gname in ("table", "floor") or gname.startswith("table_") or gname.startswith("floor_"):
            table_gids.add(gid)
    assert len(table_gids) > 0, "Failed to locate tabletop/floor collision geom(s) in MuJoCo model"
    return table_gids


def _load_ycb_centered(obj_name: str) -> tuple[trimesh.Trimesh, dict[str, Any]]:
    glb = YCB_ROOT / obj_name / "google_16k" / "textured.glb"
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        mesh = trimesh.load(str(glb), force="mesh")
    v = np.asarray(mesh.vertices, dtype=np.float64)
    z_min, z_max = float(v[:, 2].min()), float(v[:, 2].max())
    if obj_name in HOLLOW_SCENE_SET:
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
    vc = np.asarray(mesh.vertices, dtype=np.float64)
    ext = vc.max(axis=0) - vc.min(axis=0)
    return mesh, {
        "extents_m": ext.tolist(),
        "height_m": float(ext[2]),
        "com_aabb_m": (0.5 * (vc.min(axis=0) + vc.max(axis=0))).tolist(),
        "radius_xy_m": float(np.max(np.linalg.norm(vc[:, :2], axis=1))),
        "source_glb_sha256": _sha256_file(glb),
    }


def _build_one_gt_coacd(obj_name: str) -> tuple[str, dict[str, Any]]:
    import coacd

    os.environ["OMP_NUM_THREADS"] = "4"
    coacd.set_log_level("error")
    obj_dir = GT_SCENE_CACHE / obj_name
    obj_dir.mkdir(parents=True, exist_ok=True)
    mesh, meta = _load_ycb_centered(obj_name)
    parts = coacd.run_coacd(
        coacd.Mesh(np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int32)),
        threshold=0.04,
        max_convex_hull=24,
        preprocess_resolution=32,
        mcts_iterations=80,
    )
    for old in obj_dir.glob("hull_*.stl"):
        old.unlink()
    hfiles = []
    for i, (hv, hf) in enumerate(parts):
        fn = f"hull_{i:02d}.stl"
        trimesh.Trimesh(vertices=hv, faces=hf, process=False).export(str(obj_dir / fn))
        hfiles.append(fn)
    hsha = {fn: _sha256_file(obj_dir / fn) for fn in hfiles}
    return obj_name, {
        **meta,
        "mass_kg": float(SCENE_YCB_CATALOG[obj_name]["mass_kg"]),
        "cat": SCENE_YCB_CATALOG[obj_name]["cat"],
        "n_hulls": len(hfiles),
        "hull_files": hfiles,
        "hull_sha256": hsha,
    }


def ensure_gt_scene_cache() -> dict[str, dict[str, Any]]:
    """Verify BOTH source YCB GLB SHA-256s AND cached CoACD hull STL SHA-256s before reusing GT cache."""
    GT_SCENE_CACHE.mkdir(parents=True, exist_ok=True)
    man_p = GT_SCENE_CACHE / "manifest.json"
    if man_p.exists():
        man = json.loads(man_p.read_text())
        if all(k in man for k in SCENE_YCB_CATALOG):
            ok = True
            for obj, entry in man.items():
                glb = YCB_ROOT / obj / "google_16k" / "textured.glb"
                if not glb.exists() or _sha256_file(glb) != entry.get("source_glb_sha256"):
                    ok = False
                    break
                for fn, exp_sha in entry["hull_sha256"].items():
                    fp = GT_SCENE_CACHE / obj / fn
                    if not fp.exists() or _sha256_file(fp) != exp_sha:
                        ok = False
                        break
                if not ok:
                    break
            if ok:
                return man
    print("Building verified 12-object YCB CoACD GT cache from scratch...", flush=True)
    with ProcessPoolExecutor(max_workers=6) as ex:
        res = list(ex.map(_build_one_gt_coacd, list(SCENE_YCB_CATALOG.keys())))
    man = {k: v for k, v in res}
    man_p.write_text(json.dumps(man, indent=2))
    print(f"Built verified GT cache: {len(man)} objects, {sum(v['n_hulls'] for v in man.values())} STLs", flush=True)
    return man


def _transform_mesh_z_rot_xy(mesh: trimesh.Trimesh, xy: tuple[float, float], yaw_rad: float) -> trimesh.Trimesh:
    m = mesh.copy()
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
    T[0, 3], T[1, 3] = float(xy[0]), float(xy[1])
    m.apply_transform(T)
    return m


def generate_cluttered_scene_specs(gt_man: dict[str, dict[str, Any]], n_scenes: int = 12) -> list[dict[str, Any]]:
    """Generate 12 deterministic tight cluttered 6-object real-YCB tabletop layouts (zero static overlap)."""
    rng = np.random.default_rng(2600)
    hollows = ["025_mug", "024_bowl", "065-d_cups", "065-g_cups"]
    multiparts = ["035_power_drill", "048_hammer", "033_spatula", "051_large_clamp"]
    rigids = ["003_cracker_box", "005_tomato_soup_can", "008_pudding_box", "077_rubiks_cube"]

    specs = []
    base_slots = [
        (-0.22, -0.10), (0.00, -0.12), (0.22, -0.09),
        (-0.21, 0.13), (0.02, 0.14), (0.23, 0.12),
    ]
    for si in range(n_scenes):
        h_pick = [hollows[si % len(hollows)], hollows[(si + 1) % len(hollows)]]
        if "025_mug" not in h_pick and si % 2 == 0:
            h_pick[0] = "025_mug"
        m_pick = [multiparts[si % len(multiparts)], multiparts[(si + 2) % len(multiparts)]]
        r_pick = [rigids[si % len(rigids)], rigids[(si + 1) % len(rigids)]]
        chosen = h_pick + m_pick + r_pick
        perm = rng.permutation(6)

        placements = []
        placed_xyr: list[tuple[float, float, float]] = []
        for idx_c, obj_name in enumerate(chosen):
            sx, sy = base_slots[int(perm[idx_c])]
            rad = float(gt_man[obj_name]["radius_xy_m"])
            yaw = float(rng.uniform(-math.pi, math.pi))
            best_xy = (sx, sy)
            for _ in range(80):
                jx = sx + float(rng.uniform(-0.045, 0.045))
                jy = sy + float(rng.uniform(-0.035, 0.035))
                if all(math.hypot(jx - px, jy - py) >= (rad + pr + 0.026) for px, py, pr in placed_xyr):
                    best_xy = (jx, jy)
                    break
            while any(math.hypot(best_xy[0] - px, best_xy[1] - py) < (rad + pr + 0.020) for px, py, pr in placed_xyr):
                ang = math.atan2(best_xy[1], best_xy[0]) if math.hypot(*best_xy) > 1e-4 else float(idx_c)
                best_xy = (best_xy[0] + 0.015 * math.cos(ang), best_xy[1] + 0.015 * math.sin(ang))
            placed_xyr.append((best_xy[0], best_xy[1], rad))
            placements.append({
                "slot_id": f"b{idx_c}_{obj_name}",
                "obj_name": obj_name,
                "cat": SCENE_YCB_CATALOG[obj_name]["cat"],
                "mass_kg": float(SCENE_YCB_CATALOG[obj_name]["mass_kg"]),
                "xy": [round(best_xy[0], 5), round(best_xy[1], 5)],
                "yaw_rad": round(yaw, 5),
            })
        specs.append({"scene_id": f"clutter_{si:02d}", "seed": 2600 + si, "objects": placements})
    return specs


def simulate_cluttered_tabletop_rgbd(
    meshes_placed: list[tuple[str, trimesh.Trimesh]],
    *,
    seed: int = 0,
    n_views: int = 4,
    res_w: int = 112,
    res_h: int = 84,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulate 4 calibrated noisy RealSense D435 depth views onto the combined cluttered tabletop + 6 objects.

    Uses per-pixel minimum-depth Z-buffer visibility projection over dense surface samples (table + all 6 YCB
    meshes simultaneously) with 1.1 mm Gaussian depth noise and 1.2% realistic outliers, returning per-point
    ground-truth instance labels for the controlled instance-guided scene reconstruction benchmark.
    """
    rng = np.random.default_rng(seed)
    table_mesh = trimesh.creation.box(extents=[0.96, 0.72, 0.02])
    table_mesh.apply_translation([0.0, 0.0, -0.01])

    pts_chunks, lbl_chunks = [], []
    pt_t, _ = trimesh.sample.sample_surface(table_mesh, 26000, seed=seed * 17 + 1)
    pts_chunks.append(np.asarray(pt_t, dtype=np.float64))
    lbl_chunks.append(np.full(len(pt_t), "table", dtype=object))
    for oi, (bid, m) in enumerate(meshes_placed):
        po, _ = trimesh.sample.sample_surface(m, 22000, seed=seed * 17 + 10 + oi)
        pts_chunks.append(np.asarray(po, dtype=np.float64))
        lbl_chunks.append(np.full(len(po), bid, dtype=object))
    cand_pts = np.concatenate(pts_chunks, axis=0)
    cand_lbl = np.concatenate(lbl_chunks, axis=0)

    cam_ring_r = 0.68
    cam_z = 0.44
    target = np.array([0.0, 0.0, 0.04], dtype=np.float64)
    fov_y = math.radians(48.0)
    fy = 0.5 * res_h / math.tan(0.5 * fov_y)
    fx = fy
    cx, cy = res_w * 0.5, res_h * 0.5

    pts_all, cams_all, lbl_all = [], [], []
    for vi in range(n_views):
        az = math.radians(25.0 + vi * (360.0 / n_views))
        eye = np.array([cam_ring_r * math.cos(az), cam_ring_r * math.sin(az), cam_z], dtype=np.float64)
        z_ax = target - eye
        z_ax /= np.linalg.norm(z_ax)
        x_ax = np.cross(z_ax, np.array([0.0, 0.0, 1.0]))
        x_ax /= np.linalg.norm(x_ax)
        y_ax = np.cross(z_ax, x_ax)
        R_w2c = np.stack([x_ax, y_ax, z_ax], axis=0)

        p_cam = (cand_pts - eye[None, :]) @ R_w2c.T
        z_d = p_cam[:, 2]
        in_front = z_d > 0.08
        u = fx * p_cam[:, 0] / np.maximum(z_d, 1e-6) + cx
        v = fy * p_cam[:, 1] / np.maximum(z_d, 1e-6) + cy
        vis = in_front & (u >= 0.0) & (u < res_w) & (v >= 0.0) & (v < res_h)
        idx_v = np.flatnonzero(vis)
        if len(idx_v) == 0:
            continue
        pix = v[idx_v].astype(np.int32) * res_w + u[idx_v].astype(np.int32)
        order = np.lexsort((z_d[idx_v], pix))
        pix_s = pix[order]
        first = np.empty(len(pix_s), dtype=bool)
        first[0] = True
        first[1:] = pix_s[1:] != pix_s[:-1]
        kept = idx_v[order[first]]

        locs = cand_pts[kept]
        r_vec = locs - eye[None, :]
        r_dist = np.linalg.norm(r_vec, axis=1, keepdims=True)
        r_unit = r_vec / np.maximum(r_dist, 1e-9)
        noise = rng.normal(0.0, 0.0011, size=(len(locs), 1))
        out_mask = rng.random(len(locs)) < 0.012
        noise[out_mask] += rng.uniform(-0.025, 0.025, size=(int(np.sum(out_mask)), 1))
        noisy_locs = locs + noise * r_unit

        pts_all.append(noisy_locs)
        cams_all.append(np.broadcast_to(eye[None, :], noisy_locs.shape).copy())
        lbl_all.append(cand_lbl[kept])

    return (
        np.concatenate(pts_all, axis=0),
        np.concatenate(cams_all, axis=0),
        np.concatenate(lbl_all, axis=0),
    )


def _cd_f5_f10(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float, float]:
    d_p2g, _ = cKDTree(gt).query(pred, k=1)
    d_g2p, _ = cKDTree(pred).query(gt, k=1)
    cd = 0.5 * (float(np.mean(d_p2g)) + float(np.mean(d_g2p))) * 1000.0
    def _f(thr: float) -> float:
        p = float(np.mean(d_p2g <= thr))
        r = float(np.mean(d_g2p <= thr))
        return 0.0 if (p + r) == 0 else (2.0 * p * r / (p + r)) * 100.0
    return cd, _f(0.005), _f(0.010)


def _exact_wilcoxon_p(diffs: np.ndarray, tol: float = 1e-12) -> float:
    nz = diffs[np.abs(diffs) > tol]
    n = len(nz)
    if n == 0:
        return 1.0
    ranks = rankdata(np.abs(nz))
    r2 = np.rint(ranks * 2.0).astype(int)
    w_pos = int(np.sum(r2[nz > 0]))
    total = int(np.sum(r2))
    w_obs = min(w_pos, total - w_pos)
    dp = {0: 1}
    for rv in r2.tolist():
        ndp: dict[int, int] = {}
        for k, cnt in dp.items():
            ndp[k] = ndp.get(k, 0) + cnt
            ndp[k + rv] = ndp.get(k + rv, 0) + cnt
        dp = ndp
    tail = sum(cnt for k, cnt in dp.items() if k <= w_obs)
    return float(min(1.0, 2.0 * tail / (2 ** n)))


def _exact_scene_signflip_p(scene_diffs: np.ndarray) -> float:
    """Exact two-sided enumeration over all 2^M sign flips of scene-level paired totals."""
    diffs = np.asarray(scene_diffs, dtype=np.float64)
    m = len(diffs)
    if m == 0:
        return 1.0
    obs = abs(float(np.sum(diffs)))
    if obs <= 1e-12:
        return 1.0
    ge = 0
    for mask in range(1 << m):
        s = 0.0
        for i in range(m):
            s += diffs[i] if ((mask >> i) & 1) else -diffs[i]
        if abs(s) >= obs - 1e-12:
            ge += 1
    return float(ge / (1 << m))


def _build_parts_scene_xml(
    scene_objs: list[tuple[str, Any]],
    tmp_dir: Path,
    *,
    marble_spec: tuple[float, float, float, float] | None = None,
) -> str:
    """Build COM-centered multi-object MuJoCo 4.1.0 XML for Mesh_CoACD or Voxel_Closed scenes."""
    tmp_dir.mkdir(parents=True, exist_ok=True)
    assets_xml, bodies_xml = [], []
    mesh_counter = 0
    for bid, parts in scene_objs:
        if not parts:
            continue
        is_mesh = bool(
            len(parts[0]) == 2
            and isinstance(parts[0][0], np.ndarray)
            and parts[0][0].ndim == 2
        )
        pts_b = []
        valid_parts = []
        if is_mesh:
            for v, f in parts:
                va = np.asarray(v, dtype=np.float64)
                fa = np.asarray(f, dtype=np.int32)
                if len(va) >= 4 and len(fa) >= 4:
                    pts_b.append(va)
                    valid_parts.append((va, fa))
        else:
            for pos, sz in parts:
                p_arr = np.asarray(pos, dtype=np.float64)
                s_arr = np.asarray(sz, dtype=np.float64)
                pts_b.append(np.vstack([p_arr - s_arr, p_arr + s_arr]))
                valid_parts.append((p_arr, s_arr))
        if not pts_b:
            continue
        all_v = np.vstack(pts_b)
        com = 0.5 * (all_v.min(axis=0) + all_v.max(axis=0))
        ext = np.maximum(all_v.max(axis=0) - all_v.min(axis=0), 0.02)
        ix = max(1e-5, CAUSAL_PRIOR_MASS_KG * (ext[1] ** 2 + ext[2] ** 2) / 12.0)
        iy = max(1e-5, CAUSAL_PRIOR_MASS_KG * (ext[0] ** 2 + ext[2] ** 2) / 12.0)
        iz = max(1e-5, CAUSAL_PRIOR_MASS_KG * (ext[0] ** 2 + ext[1] ** 2) / 12.0)

        geoms_xml = []
        if is_mesh:
            for va, fa in valid_parts:
                stl_p = tmp_dir / f"{bid}_{mesh_counter:03d}.stl"
                trimesh.Trimesh(vertices=va - com[None, :], faces=fa, process=False).export(str(stl_p))
                mname = f"m_{mesh_counter:03d}"
                assets_xml.append(f'<mesh name="{mname}" file="{stl_p.resolve()}"/>')
                geoms_xml.append(
                    f'<geom type="mesh" mesh="{mname}" friction="0.45 0.005 0.0001" '
                    f'solref="0.004 1.0" solimp="0.95 0.99 0.001"/>'
                )
                mesh_counter += 1
        else:
            for p_arr, s_arr in valid_parts:
                pl = p_arr - com
                geoms_xml.append(
                    f'<geom type="box" pos="{pl[0]:.6f} {pl[1]:.6f} {pl[2]:.6f}" '
                    f'size="{s_arr[0]:.6f} {s_arr[1]:.6f} {s_arr[2]:.6f}" friction="0.45 0.005 0.0001" '
                    f'solref="0.004 1.0" solimp="0.95 0.99 0.001"/>'
                )
        bodies_xml.append(
            f'<body name="{bid}" pos="{com[0]:.6f} {com[1]:.6f} {com[2]:.6f}"><freejoint/>'
            f'<inertial pos="0 0 0" quat="1 0 0 0" mass="{CAUSAL_PRIOR_MASS_KG:.4f}" '
            f'diaginertia="{ix:.6f} {iy:.6f} {iz:.6f}"/>'
            f'{"".join(geoms_xml)}</body>'
        )
    if marble_spec is not None:
        mx, my, mz, mr = marble_spec
        m_inert = 0.4 * 0.015 * (mr ** 2)
        bodies_xml.append(
            f'<body name="marble" pos="{mx:.6f} {my:.6f} {mz:.6f}"><freejoint/>'
            f'<inertial pos="0 0 0" quat="1 0 0 0" mass="0.015" diaginertia="{m_inert:.8e} {m_inert:.8e} {m_inert:.8e}"/>'
            f'<geom name="marble_g" type="sphere" size="{mr:.6f}" mass="0.015" friction="0.45 0.005 0.0001" '
            f'solref="0.004 1.0" solimp="0.95 0.99 0.001"/></body>'
        )
    return f"""<mujoco model="clutter_scene">
  <compiler balanceinertia="true" angle="radian"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic"/>
  <asset>{"".join(assets_xml)}</asset>
  <worldbody>
    <geom name="table" type="plane" size="2 2 0.1" friction="0.45 0.005 0.0001" solref="0.004 1.0" solimp="0.95 0.99 0.001"/>
    {"".join(bodies_xml)}
  </worldbody>
</mujoco>"""


def _eval_cluttered_marble_catch_in_full_scene(
    rep_kind: str,
    scene_rep: Any,
    target_slot_id: str,
    drop_xy: np.ndarray,
    vessel_height_m: float,
    tmp_dir: Path,
) -> dict[str, Any]:
    """Evaluate 8 mm marble containment INSIDE THE FULL 6-OBJECT CLUTTERED MUJOCO SCENE!

    Compiles ALL 6 reconstructed cluttered objects together into ONE MuJoCo 4.1.0 world, drops an 8 mm
    rigid marble 50 mm above the target hollow vessel inside that 6-object world for 500 steps (1.0 s),
    and enforces strict active upward contact with the target vessel, zero tabletop contact, bounded XY
    containment inside the vessel, and low relative speed.
    """
    mx, my = float(drop_xy[0]), float(drop_xy[1])
    mz = float(vessel_height_m) + 0.055
    mr = float(MARBLE_RADIUS)
    if rep_kind == "nuxel":
        w_copy = scene_rep.clone()
        mb = MaterialBelief(
            mass_kg=GaussianParam(0.015, 0.0),
            friction=GaussianParam(0.45, 0.0),
            stiffness_npm=GaussianParam(25000.0, 0.0),
            damping_ratio=GaussianParam(0.9, 0.0),
            restitution=GaussianParam(0.0, 0.0),
        )
        m_body = NuxelBody(
            "marble",
            "rigid",
            [Nuxel("m0", np.array([mx, my, mz], dtype=np.float64), np.array([1.0, 0.0, 0.0, 0.0]), np.full(3, mr), np.array([1.0, 1.0]), belief=mb)],
        )
        w_copy.bodies.append(m_body)
        xml = compile_to_mujoco_xml(w_copy, timestep=0.002)
    else:
        xml = _build_parts_scene_xml(scene_rep, tmp_dir, marble_spec=(mx, my, mz, mr))

    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    v_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, target_slot_id)
    m_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "marble")
    table_gids = _find_table_geoms(m)
    v_com0 = d.xipos[v_bid].copy()

    for _ in range(500):
        mujoco.mj_step(m, d)
    mujoco.mj_forward(m, d)

    if not np.all(np.isfinite(d.qpos)):
        return {"caught": False, "outcome_tag": "DIVERGED", "touches_floor": False, "upward_contacts": 0, "marble_z_mm": 0.0}

    touches_floor = False
    upward_contacts = 0
    vessel_contacts = 0
    cf = np.zeros(6, dtype=np.float64)
    for ci in range(d.ncon):
        con = d.contact[ci]
        g1, g2 = int(con.geom1), int(con.geom2)
        b1, b2 = int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])
        if (b1 == m_bid and g2 in table_gids) or (b2 == m_bid and g1 in table_gids):
            touches_floor = True
        if (b1 == m_bid and b2 == v_bid) or (b2 == m_bid and b1 == v_bid):
            mujoco.mj_contactForce(m, d, ci, cf)
            if float(cf[0]) > 0.01:
                vessel_contacts += 1
                n_w = np.asarray(con.frame[:3], dtype=np.float64)
                nz_on_m = n_w[2] if b2 == m_bid else -n_w[2]
                if nz_on_m > 0.25:
                    upward_contacts += 1

    m_pos = d.xipos[m_bid].copy()
    v_pos = d.xipos[v_bid].copy()
    xy_dist = float(np.linalg.norm(m_pos[:2] - v_pos[:2]))
    z_mm = float(m_pos[2] * 1000.0)

    # Dense 360-ray (1 deg spacing) horizontal hollow-cavity enclosure check (P0-R2-01 + P0-R3-01):
    # Any open horizontal corridor wide enough for a 16 mm marble (r=8 mm) out to dist<=0.11 m
    # subtends >= 2*arcsin(8/110) = 8.34 deg -> at least 8 missed rays at 1 deg step at EVERY angle!
    # Requiring 360/360 hits (max_open_gap_rays == 0) mathematically eliminates open-channel false positives.
    n_rays = 360
    geom_hit = np.zeros(1, dtype=np.int32)
    ray_hits = np.zeros(n_rays, dtype=bool)
    for k_ray in range(n_rays):
        ang = k_ray * (2.0 * math.pi / n_rays)
        r_dir = np.array([math.cos(ang), math.sin(ang), 0.0], dtype=np.float64)
        dist = float(mujoco.mj_ray(m, d, m_pos, r_dir, None, 1, m_bid, geom_hit))
        if 0.0 < dist <= 0.11 and int(geom_hit[0]) >= 0 and int(m.geom_bodyid[int(geom_hit[0])]) == v_bid:
            ray_hits[k_ray] = True
    enclosure_rays_hit = int(np.sum(ray_hits))
    max_open_gap_rays = 0
    if not np.all(ray_hits):
        doubled = np.concatenate([~ray_hits, ~ray_hits])
        cur_run = 0
        for missed in doubled:
            if missed:
                cur_run += 1
                if cur_run > max_open_gap_rays:
                    max_open_gap_rays = cur_run
            else:
                cur_run = 0
        max_open_gap_rays = min(max_open_gap_rays, n_rays)

    # Compute target vessel's actual live rim top Z from its MuJoCo geoms (local geom_aabb -> world Z)
    v_top_z = -1e9
    for gid in range(m.ngeom):
        if int(m.geom_bodyid[gid]) != v_bid:
            continue
        aabb = m.geom_aabb[gid]  # (cx, cy, cz, hx, hy, hz) in geom frame
        R_g = d.geom_xmat[gid].reshape(3, 3)
        p_g = d.geom_xpos[gid]
        ctr_z = float(p_g[2] + R_g[2, 0] * aabb[0] + R_g[2, 1] * aabb[1] + R_g[2, 2] * aabb[2])
        ext_z = float(abs(R_g[2, 0]) * aabb[3] + abs(R_g[2, 1]) * aabb[4] + abs(R_g[2, 2]) * aabb[5])
        if ctr_z + ext_z > v_top_z:
            v_top_z = ctr_z + ext_z
    if v_top_z < -1e8:
        v_top_z = float(vessel_height_m)
    top_cap_m = min(float(vessel_height_m) + 0.005, v_top_z - 0.004)

    v_vel = np.zeros(6, dtype=np.float64)
    m_vel = np.zeros(6, dtype=np.float64)
    mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, v_bid, v_vel, 0)
    mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, m_bid, m_vel, 0)
    rel_spd = float(np.linalg.norm(m_vel[3:6] - v_vel[3:6]))

    in_interior_z = (m_pos[2] > mr + 0.002) and (m_pos[2] < top_cap_m)
    in_xy = xy_dist < 0.085
    enclosed = (enclosure_rays_hit == n_rays) and (max_open_gap_rays == 0)
    caught = bool((not touches_floor) and (upward_contacts > 0) and in_interior_z and in_xy and enclosed and (rel_spd < 0.25))
    if caught:
        tag = "CAUGHT"
    elif touches_floor:
        tag = "FLOOR_CONTACT"
    elif m_pos[2] >= top_cap_m:
        tag = "TOP_REST"
    elif (upward_contacts > 0) and (not enclosed):
        tag = "OPEN_LEDGE_NOT_HOLLOW"
    elif not in_xy:
        tag = "BOUNCED_OUT"
    else:
        tag = "NO_UPWARD_SUPPORT"
    return {
        "caught": caught,
        "outcome_tag": tag,
        "touches_floor": touches_floor,
        "upward_contacts": int(upward_contacts),
        "vessel_contacts": int(vessel_contacts),
        "enclosure_rays_hit": int(enclosure_rays_hit),
        "enclosure_rays_total": int(n_rays),
        "max_open_gap_rays": int(max_open_gap_rays),
        "vessel_rim_top_z_mm": float(v_top_z * 1000.0),
        "marble_z_mm": z_mm,
        "xy_to_vessel_mm": xy_dist * 1000.0,
        "rel_speed_mps": rel_spd,
        "vessel_shift_mm": float(np.linalg.norm(v_pos - v_com0) * 1000.0),
    }


def _compute_max_gravity_tilt_deg(up0: np.ndarray, up1: np.ndarray) -> float:
    """Yaw-invariant gravity-axis tilt angle (deg) from initial and final body local-Z vectors."""
    up_dots = np.clip(np.sum(np.asarray(up0, dtype=np.float64) * np.asarray(up1, dtype=np.float64), axis=1), -1.0, 1.0)
    return float(np.max(np.degrees(np.arccos(up_dots))))


def _harmonize_obb_body_belief(body: NuxelBody) -> NuxelBody:
    """Harmonize OBB mass & friction with CAUSAL_PRIOR_MASS_KG & wire schema (P1-R2-04)."""
    n_pos_obb = max(sum(1 for p in body.nuxels if p.sign > 0), 1)
    for p in body.nuxels:
        p.belief.friction = GaussianParam(0.45, 0.08)
        if p.sign > 0:
            p.belief.mass_kg = GaussianParam(float(CAUSAL_PRIOR_MASS_KG) / n_pos_obb, 0.025)
    return body


def _eval_cluttered_scene_mujoco_fps_and_drift(
    rep_kind: str,
    scene_objs: list[tuple[str, Any]],
    tmp_dir: Path,
) -> tuple[float, float, float, int]:
    """Compile ALL 6 reconstructed cluttered objects into ONE MuJoCo 4.1.0 scene; measure 500-step FPS,
    unified COM (`d.xipos`) static settling drift (mm), and true gravity-axis tilt (deg, yaw-invariant)."""
    if rep_kind == "nuxel":
        world = scene_objs[0][1]
        xml = compile_to_mujoco_xml(world)
        dyn_names = [b.id for b in world.bodies if b.regime != "fixed"]
    else:
        xml = _build_parts_scene_xml(scene_objs, tmp_dir)
        dyn_names = [bid for bid, _ in scene_objs]

    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    dyn_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, bn) for bn in dyn_names]
    com0 = np.stack([d.xipos[i].copy() for i in dyn_ids], axis=0)
    up0 = np.stack([d.xmat[i].reshape(3, 3)[:, 2].copy() for i in dyn_ids], axis=0)
    t0 = time.perf_counter()
    for _ in range(500):
        mujoco.mj_step(m, d)
    dt = time.perf_counter() - t0
    mujoco.mj_forward(m, d)
    if not np.all(np.isfinite(d.qpos)):
        return float(500.0 / max(dt, 1e-9)), 999.0, 180.0, int(m.ngeom)
    com1 = np.stack([d.xipos[i].copy() for i in dyn_ids], axis=0)
    up1 = np.stack([d.xmat[i].reshape(3, 3)[:, 2].copy() for i in dyn_ids], axis=0)
    max_com_drift_mm = float(np.max(np.linalg.norm(com1 - com0, axis=1)) * 1000.0)
    max_tilt_deg = _compute_max_gravity_tilt_deg(up0, up1)
    return float(500.0 / max(dt, 1e-9)), max_com_drift_mm, max_tilt_deg, int(m.ngeom)


def _eval_cluttered_grasp_on_gt_scene(
    scene_spec: dict[str, Any],
    target_slot_id: str,
    grasp: dict[str, Any],
    gt_man: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Execute 80 mm parallel-jaw grasp on EXTERNAL multi-object real-YCB CoACD GT scene!

    Success requires BOTH:
      1. Target stably lifted >= 65 mm with opposing L+R finger contacts (>0.2 N), 0 table contacts,
         settled speed <= 0.15 m/s, full-trajectory max_jaw_gap <= 80.5 mm; AND
      2. Full-trajectory clutter safety: ALL 5 neighboring objects stay undisturbed across EVERY step
         of the episode: max_{t,j} ||x_j(t) - x_j(0)|| < 35 mm!
    """
    assets_xml, bodies_xml = [], []
    mesh_idx = 0
    for obj_spec in scene_spec["objects"]:
        sid = obj_spec["slot_id"]
        oname = obj_spec["obj_name"]
        xy = obj_spec["xy"]
        yaw = float(obj_spec["yaw_rad"])
        ent = gt_man[oname]
        mass_kg = float(obj_spec["mass_kg"])
        ext = np.maximum(np.asarray(ent["extents_m"], dtype=np.float64), 0.02)
        com = np.asarray(ent["com_aabb_m"], dtype=np.float64)
        ix = max(1e-5, mass_kg * (ext[1] ** 2 + ext[2] ** 2) / 12.0)
        iy = max(1e-5, mass_kg * (ext[0] ** 2 + ext[2] ** 2) / 12.0)
        iz = max(1e-5, mass_kg * (ext[0] ** 2 + ext[1] ** 2) / 12.0)
        geoms = []
        for fn in ent["hull_files"]:
            fp = (GT_SCENE_CACHE / oname / fn).resolve()
            mn = f"gt_{mesh_idx:03d}"
            assets_xml.append(f'<mesh name="{mn}" file="{fp}"/>')
            geoms.append(
                f'<geom name="{sid}_g{mesh_idx}" type="mesh" mesh="{mn}" '
                f'friction="0.75 0.005 0.0001" solref="0.004 1.0" solimp="0.95 0.99 0.001"/>'
            )
            mesh_idx += 1
        qw, qz = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
        bodies_xml.append(
            f'<body name="{sid}" pos="{xy[0]:.6f} {xy[1]:.6f} 0.001" quat="{qw:.6f} 0 0 {qz:.6f}">'
            f'<freejoint name="{sid}_fj"/>'
            f'<inertial pos="{com[0]:.6f} {com[1]:.6f} {com[2]:.6f}" quat="1 0 0 0" mass="{mass_kg:.6f}" '
            f'diaginertia="{ix:.6f} {iy:.6f} {iz:.6f}"/>'
            f'{"".join(geoms)}</body>'
        )

    gx, gy, gz = [float(v) for v in grasp["grasp_pos"]]
    axis_xy = np.asarray(grasp["close_dir_xy"], dtype=np.float64).ravel()[:2]
    n_xy = float(np.linalg.norm(axis_xy))
    yaw_g = math.atan2(axis_xy[1], axis_xy[0]) if n_xy > 1e-6 else 0.0
    gw, gqz = math.cos(0.5 * yaw_g), math.sin(0.5 * yaw_g)

    z_start = max(gz + 0.16, 0.24)
    z_grasp = max(gz, 0.016)
    z_lift = z_grasp + 0.115
    xml = f"""<mujoco model="clutter_grasp_gt">
  <compiler balanceinertia="true" angle="radian"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic"/>
  <asset>{"".join(assets_xml)}</asset>
  <worldbody>
    <geom name="table" type="plane" size="2 2 0.1" friction="0.65 0.005 0.0001" solref="0.004 1.0" solimp="0.95 0.99 0.001"/>
    {"".join(bodies_xml)}
    <body name="palm" pos="{gx:.6f} {gy:.6f} {z_start:.6f}" quat="{gw:.6f} 0 0 {gqz:.6f}">
      <joint name="palm_z" type="slide" axis="0 0 1" damping="12.0"/>
      <geom name="palm_bar" type="box" pos="0 0 0.055" size="0.048 0.012 0.010" mass="0.30" friction="0.7 0.005 0.0001"/>
      <body name="f_left" pos="-0.046 0 0">
        <joint name="jl" type="slide" axis="1 0 0" limited="true" range="0.0 0.040" solreflimit="0.002 1.0" damping="3.0"/>
        <geom name="pad_l" type="box" pos="0 0 0" size="0.006 0.012 0.022" mass="0.05" friction="1.15 0.01 0.001" solref="0.004 1.0" solimp="0.95 0.99 0.001"/>
      </body>
      <body name="f_right" pos="0.046 0 0">
        <joint name="jr" type="slide" axis="-1 0 0" limited="true" range="0.0 0.040" solreflimit="0.002 1.0" damping="3.0"/>
        <geom name="pad_r" type="box" pos="0 0 0" size="0.006 0.012 0.022" mass="0.05" friction="1.15 0.01 0.001" solref="0.004 1.0" solimp="0.95 0.99 0.001"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="act_z" joint="palm_z" kp="850" kv="55" forcerange="-80 80"/>
    <position name="act_l" joint="jl" kp="450" kv="22" forcerange="-22 22"/>
    <position name="act_r" joint="jr" kp="450" kv="22" forcerange="-22 22"/>
  </actuator>
</mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    d.ctrl[:] = [0.0, 0.0, 0.0]
    for _ in range(60):
        mujoco.mj_step(m, d)
    mujoco.mj_forward(m, d)

    t_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, target_slot_id)
    nbr_bids = [
        mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, o["slot_id"])
        for o in scene_spec["objects"]
        if o["slot_id"] != target_slot_id
    ]
    t_z0 = float(d.xipos[t_bid, 2])
    nbr_pos0 = np.stack([d.xipos[nb].copy() for nb in nbr_bids], axis=0)

    g_pad_l = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "pad_l")
    g_pad_r = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "pad_r")
    table_gids = _find_table_geoms(m)
    gid_to_body = m.geom_bodyid
    b_fl = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "f_left")
    b_fr = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "f_right")

    max_gap_mm = 0.0
    max_nbr_disp_traj_mm = 0.0

    def _track_step() -> None:
        nonlocal max_gap_mm, max_nbr_disp_traj_mm
        dist_ctr = float(np.linalg.norm(d.xpos[b_fr] - d.xpos[b_fl]))
        gap_mm = (dist_ctr - 0.012) * 1000.0
        if gap_mm > max_gap_mm:
            max_gap_mm = gap_mm
        for j, nb in enumerate(nbr_bids):
            disp = float(np.linalg.norm(d.xipos[nb] - nbr_pos0[j]) * 1000.0)
            if disp > max_nbr_disp_traj_mm:
                max_nbr_disp_traj_mm = disp

    # 2. Descend smoothly to grasp height (160 steps)
    dz_down = z_grasp - z_start
    for s in range(160):
        frac = (s + 1) / 160.0
        d.ctrl[:] = [dz_down * frac, 0.0, 0.0]
        mujoco.mj_step(m, d)
        _track_step()

    # 3. Close parallel jaws (180 steps)
    for s in range(180):
        frac = min(1.0, (s + 1) / 120.0)
        d.ctrl[:] = [dz_down, 0.040 * frac, 0.040 * frac]
        mujoco.mj_step(m, d)
        _track_step()

    # 4. Lift smoothly + hold settle (240 + 120 steps)
    dz_up = z_lift - z_start
    for s in range(240):
        frac = (s + 1) / 240.0
        d.ctrl[:] = [dz_down + (dz_up - dz_down) * frac, 0.040, 0.040]
        mujoco.mj_step(m, d)
        _track_step()
    for _ in range(120):
        d.ctrl[:] = [dz_up, 0.040, 0.040]
        mujoco.mj_step(m, d)
        _track_step()

    mujoco.mj_forward(m, d)
    _track_step()
    lift_mm = float((d.xipos[t_bid, 2] - t_z0) * 1000.0)
    t_vel = np.zeros(6, dtype=np.float64)
    mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, t_bid, t_vel, 0)
    t_spd = float(np.linalg.norm(t_vel[3:6]))
    nbr_pos1 = np.stack([d.xipos[nb].copy() for nb in nbr_bids], axis=0)
    max_nbr_disp_end_mm = float(np.max(np.linalg.norm(nbr_pos1 - nbr_pos0, axis=1)) * 1000.0)

    f_l, f_r, n_tab = 0.0, 0.0, 0
    cf = np.zeros(6, dtype=np.float64)
    for ci in range(d.ncon):
        con = d.contact[ci]
        g1, g2 = int(con.geom1), int(con.geom2)
        b1, b2 = int(gid_to_body[g1]), int(gid_to_body[g2])
        if (b1 == t_bid and g2 in table_gids) or (b2 == t_bid and g1 in table_gids):
            n_tab += 1
        if (b1 == t_bid and g2 == g_pad_l) or (b2 == t_bid and g1 == g_pad_l):
            mujoco.mj_contactForce(m, d, ci, cf)
            f_l += max(0.0, float(cf[0]))
        if (b1 == t_bid and g2 == g_pad_r) or (b2 == t_bid and g1 == g_pad_r):
            mujoco.mj_contactForce(m, d, ci, cf)
            f_r += max(0.0, float(cf[0]))

    lifted_only = bool(
        np.all(np.isfinite(d.qpos))
        and lift_mm >= 65.0
        and t_spd <= 0.15
        and f_l > 0.2
        and f_r > 0.2
        and n_tab == 0
        and max_gap_mm <= 80.5
    )
    clutter_safe_lift = bool(lifted_only and max_nbr_disp_traj_mm < 35.0)
    return {
        "lifted_only": lifted_only,
        "clutter_safe_lift": clutter_safe_lift,
        "lift_mm": lift_mm,
        "max_nbr_disp_mm": max_nbr_disp_traj_mm,
        "max_nbr_disp_traj_mm": max_nbr_disp_traj_mm,
        "max_nbr_disp_end_mm": max_nbr_disp_end_mm,
        "max_jaw_gap_mm": max_gap_mm,
        "target_speed_mps": t_spd,
    }


def _select_clutter_aware_twin_grasp(
    world,
    target_body: NuxelBody,
    cand_pool: list[dict[str, Any]],
) -> tuple[dict[str, Any], float]:
    """Score top-4 diverse grasp proposals inside the reconstructed 6-object cluttered Nuxel twin,
    tracking FULL-TRAJECTORY max neighbor displacement across every MuJoCo step."""
    t0 = time.perf_counter()
    if not cand_pool:
        return {"grasp_pos": np.array([0.0, 0.0, 0.04]), "close_dir_xy": np.array([1.0, 0.0]), "grip_width_m": 0.05}, 0.0
    nbr_bodies = [b for b in world.bodies if b.regime != "fixed" and b.id != target_body.id]

    def _neighbor_clearance_mm(grasp: dict[str, Any]) -> float:
        if not nbr_bodies:
            return 100.0
        c = np.asarray(grasp["grasp_pos"], dtype=np.float64)
        ax_xy = np.asarray(grasp["close_dir_xy"], dtype=np.float64).ravel()[:2]
        n = float(np.linalg.norm(ax_xy))
        u = np.array([ax_xy[0] / n, ax_xy[1] / n, 0.0]) if n > 1e-6 else np.array([1.0, 0.0, 0.0])
        probes = []
        for sgn in (-1.0, 1.0):
            for dz in (-0.015, 0.0, 0.020, 0.050):
                probes.append(c + sgn * 0.048 * u + np.array([0.0, 0.0, dz]))
        pts_p = np.stack(probes, axis=0)
        min_d = min(float(np.min(eval_body_sdf_c99(nb, pts_p))) for nb in nbr_bodies)
        return min_d * 1000.0

    scored = []
    for ci, g in enumerate(cand_pool[:6]):
        clr_mm = _neighbor_clearance_mm(g)
        scored.append((clr_mm, ci, g))
    scored.sort(key=lambda item: (0 if item[0] >= 4.0 else 1, -min(item[0], 25.0), item[1]))

    xml_base = compile_to_mujoco_xml(world)
    best_g = scored[0][2]
    best_key = (-1, -1e9)
    for clr_mm, ci, g in scored[:4]:
        gx, gy, gz = [float(v) for v in g["grasp_pos"]]
        ax_xy = np.asarray(g["close_dir_xy"], dtype=np.float64).ravel()[:2]
        yaw_g = math.atan2(ax_xy[1], ax_xy[0]) if float(np.linalg.norm(ax_xy)) > 1e-6 else 0.0
        gw, gqz = math.cos(0.5 * yaw_g), math.sin(0.5 * yaw_g)
        z_start = max(gz + 0.14, 0.22)
        z_grasp = max(gz, 0.016)
        z_lift = z_grasp + 0.105
        gripper_snippet = f"""
    <body name="palm" pos="{gx:.6f} {gy:.6f} {z_start:.6f}" quat="{gw:.6f} 0 0 {gqz:.6f}">
      <joint name="palm_z" type="slide" axis="0 0 1" damping="12.0"/>
      <geom name="palm_bar" type="box" pos="0 0 0.055" size="0.048 0.012 0.010" mass="0.30"/>
      <body name="f_left" pos="-0.046 0 0">
        <joint name="jl" type="slide" axis="1 0 0" limited="true" range="0.0 0.040" damping="3.0"/>
        <geom name="pad_l" type="box" pos="0 0 0" size="0.006 0.012 0.022" mass="0.05" friction="1.15 0.01 0.001"/>
      </body>
      <body name="f_right" pos="0.046 0 0">
        <joint name="jr" type="slide" axis="-1 0 0" limited="true" range="0.0 0.040" damping="3.0"/>
        <geom name="pad_r" type="box" pos="0 0 0" size="0.006 0.012 0.022" mass="0.05" friction="1.15 0.01 0.001"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="act_z" joint="palm_z" kp="850" kv="55" forcerange="-80 80"/>
    <position name="act_l" joint="jl" kp="450" kv="22" forcerange="-22 22"/>
    <position name="act_r" joint="jr" kp="450" kv="22" forcerange="-22 22"/>
  </actuator>"""
        xml_twin = xml_base.replace("</worldbody>", gripper_snippet)
        try:
            mt = mujoco.MjModel.from_xml_string(xml_twin)
            dt_mj = mujoco.MjData(mt)
            for _ in range(30):
                mujoco.mj_step(mt, dt_mj)
            mujoco.mj_forward(mt, dt_mj)
            t_id = mujoco.mj_name2id(mt, mujoco.mjtObj.mjOBJ_BODY, target_body.id)
            n_ids = [mujoco.mj_name2id(mt, mujoco.mjtObj.mjOBJ_BODY, nb.id) for nb in nbr_bodies]
            z0 = float(dt_mj.xipos[t_id, 2])
            np0 = np.stack([dt_mj.xipos[ni].copy() for ni in n_ids], axis=0) if n_ids else np.zeros((0, 3))
            nbr_disp_traj = 0.0

            def _upd_nbr():
                nonlocal nbr_disp_traj
                for j, ni in enumerate(n_ids):
                    d_mm = float(np.linalg.norm(dt_mj.xipos[ni] - np0[j]) * 1000.0)
                    if d_mm > nbr_disp_traj:
                        nbr_disp_traj = d_mm

            dz_d = z_grasp - z_start
            dz_u = z_lift - z_start
            for s in range(100):
                dt_mj.ctrl[:] = [dz_d * (s + 1) / 100.0, 0.0, 0.0]
                mujoco.mj_step(mt, dt_mj)
                _upd_nbr()
            for s in range(120):
                frac = min(1.0, (s + 1) / 90.0)
                dt_mj.ctrl[:] = [dz_d, 0.040 * frac, 0.040 * frac]
                mujoco.mj_step(mt, dt_mj)
                _upd_nbr()
            for s in range(160):
                dt_mj.ctrl[:] = [dz_d + (dz_u - dz_d) * (s + 1) / 160.0, 0.040, 0.040]
                mujoco.mj_step(mt, dt_mj)
                _upd_nbr()
            mujoco.mj_forward(mt, dt_mj)
            _upd_nbr()
            lift = float((dt_mj.xipos[t_id, 2] - z0) * 1000.0)
            ok_twin = 1 if (lift >= 55.0 and nbr_disp_traj < 30.0) else 0
            key = (ok_twin, lift - 1.5 * max(nbr_disp_traj - 10.0, 0.0) + 0.3 * min(clr_mm, 20.0))
            if key > best_key:
                best_key = key
                best_g = g
            if ok_twin == 1 and lift >= 75.0 and nbr_disp_traj < 15.0:
                break
        except Exception:
            continue
    return best_g, time.perf_counter() - t0


def run_one_cluttered_scene(scene_spec: dict[str, Any], gt_man: dict[str, dict[str, Any]]) -> dict[str, Any]:
    os.environ["OMP_NUM_THREADS"] = "1"
    sid = scene_spec["scene_id"]
    seed = int(scene_spec["seed"])
    tmp_dir = OUT_DIR / "tmp_scene_stls" / sid
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load & place all 6 real laser-scanned YCB meshes
    meshes_placed: list[tuple[str, trimesh.Trimesh]] = []
    gt_pts_map: dict[str, np.ndarray] = {}
    gt_meta_map: dict[str, dict[str, Any]] = {}
    for idx_o, o in enumerate(scene_spec["objects"]):
        m_base, meta = _load_ycb_centered(o["obj_name"])
        m_w = _transform_mesh_z_rot_xy(m_base, tuple(o["xy"]), float(o["yaw_rad"]))
        meshes_placed.append((o["slot_id"], m_w))
        gpts, _ = trimesh.sample.sample_surface(m_w, 1600, seed=seed * 31 + idx_o)
        gt_pts_map[o["slot_id"]] = np.asarray(gpts, dtype=np.float64)
        gt_meta_map[o["slot_id"]] = {**meta, **o}

    # 2. Simulate 4-view cluttered noisy RealSense D435 scan WITH true inter-object occlusion!
    pts_scene, cams_scene, lbl_scene = simulate_cluttered_tabletop_rgbd(meshes_placed, seed=seed)

    # 3A. Scene_Nuxel_Fast — strictly matched 6-thread budget (6 object workers x 1 part worker) + inclusive wire serialization!
    sc_cfg = SceneFitConfig(
        table_z_known=None,
        n_scene_workers=6,
        n_part_workers=1,
        seed=seed,
        real_fit_config=RealFitConfig(sor_sigma=3.8, seed=seed),
    )
    t_n0 = time.perf_counter()
    nux_res = fit_cluttered_scene_to_nuxel(
        pts_scene, camera_origins=cams_scene, instance_ids=lbl_scene, config=sc_cfg
    )
    nux_bodies_map = {b.id: b for b in nux_res.world.bodies if b.regime != "fixed"}
    nux_wires = [serialize_nuxel_v25_wire(b) for b in nux_bodies_map.values()]
    nux_fit_s_incl_wire = time.perf_counter() - t_n0
    nux_utf8_total = sum(w["wire_utf8_bytes"] for w in nux_wires)
    nux_zlib_total = sum(w["wire_zlib_bytes"] for w in nux_wires)

    # 3B/C/D. Competing scene baselines under EXACT SAME 6-thread budget (6 workers x 1 thread each) & inclusive wire timing!
    def _build_baseline_scene(kind: str) -> tuple[dict[str, Any], float, int, int]:
        t0 = time.perf_counter()
        def _fit_one(o: dict[str, Any]) -> tuple[str, Any, int, int]:
            slot_id = o["slot_id"]
            mask = lbl_scene == slot_id
            op = pts_scene[mask]
            oc = cams_scene[mask]
            pts_sor, _, _ = sor_and_island_filter(op, oc, table_z=0.0, sor_sigma=3.8)
            if kind == "obb":
                obb = fit_obb_baseline(pts_sor, table_z=0.0, body_id=slot_id)
                _harmonize_obb_body_belief(obb.body)
                w = serialize_nuxel_v25_wire(obb.body)
                return slot_id, {"body": obb.body}, w["wire_utf8_bytes"], w["wire_zlib_bytes"]
            if kind == "voxel":
                vrep = build_voxel_closed_rep_v25(pts_sor, vox=0.006, table_z=0.0)
                return slot_id, vrep, int(vrep["wire_utf8_bytes"]), int(vrep["wire_zlib_bytes"])
            mrep = build_mesh_coacd_rep_v25(pts_sor, vox=0.005, table_z=0.0, omp_threads=1)
            return slot_id, mrep, int(mrep["wire_utf8_bytes"]), int(mrep["wire_zlib_bytes"])

        out_map = {}
        u_tot, z_tot = 0, 0
        with ThreadPoolExecutor(max_workers=6) as ex:
            for slot_id, rep, ub, zb in ex.map(_fit_one, scene_spec["objects"]):
                out_map[slot_id] = rep
                u_tot += ub
                z_tot += zb
        return out_map, time.perf_counter() - t0, u_tot, z_tot

    obb_map, obb_fit_s, obb_utf8, obb_zlib = _build_baseline_scene("obb")
    vox_map, vox_fit_s, vox_utf8, vox_zlib = _build_baseline_scene("voxel")
    coacd_map, coacd_fit_s, coacd_utf8, coacd_zlib = _build_baseline_scene("coacd")

    table_body_obb = NuxelBody(
        "table",
        "fixed",
        [Nuxel("t0", np.array([0.0, 0.0, -0.02]), np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.65, 0.55, 0.02]), np.array([0.1, 0.1]))],
    )
    obb_world = NuxelWorld(
        field=PhysicsField(),
        bodies=[table_body_obb] + [obb_map[o["slot_id"]]["body"] for o in scene_spec["objects"]],
        interactions=[],
    )
    vox_scene_parts = [(o["slot_id"], vox_map[o["slot_id"]]["parts"]) for o in scene_spec["objects"]]
    coa_scene_parts = [(o["slot_id"], coacd_map[o["slot_id"]]["parts"]) for o in scene_spec["objects"]]

    # 4. Compute scene-wide Chamfer, F5, F10 + FULL 6-OBJECT CLUTTERED hollow catches!
    rep_stats: dict[str, dict[str, Any]] = {
        k: {"cds": [], "f5s": [], "f10s": [], "hollow_catches": 0, "hollow_total": 0, "hollow_outcomes": []}
        for k in ("Scene_OBB", "Scene_Voxel_Closed", "Scene_Mesh_CoACD", "Scene_Nuxel_Fast")
    }
    surf_cache: dict[tuple[str, str], np.ndarray] = {}

    for idx_o, o in enumerate(scene_spec["objects"]):
        slot_id = o["slot_id"]
        gt_p = gt_pts_map[slot_id]
        is_hollow = o["obj_name"] in HOLLOW_SCENE_SET
        drop_xy = np.asarray(o["xy"], dtype=np.float64)
        h_m = float(gt_meta_map[slot_id]["height_m"])

        s_obb = sample_body_surface_v25(obb_map[slot_id]["body"], n_points=1600, seed=seed + idx_o)
        surf_cache[("Scene_OBB", slot_id)] = s_obb
        cd, f5, f10 = _cd_f5_f10(s_obb, gt_p)
        rep_stats["Scene_OBB"]["cds"].append(cd)
        rep_stats["Scene_OBB"]["f5s"].append(f5)
        rep_stats["Scene_OBB"]["f10s"].append(f10)

        s_vox = sample_voxel_surface_v25(vox_map[slot_id], n_samples=1600, seed=seed + idx_o)
        surf_cache[("Scene_Voxel_Closed", slot_id)] = s_vox
        cd, f5, f10 = _cd_f5_f10(s_vox, gt_p)
        rep_stats["Scene_Voxel_Closed"]["cds"].append(cd)
        rep_stats["Scene_Voxel_Closed"]["f5s"].append(f5)
        rep_stats["Scene_Voxel_Closed"]["f10s"].append(f10)

        s_coa = sample_mesh_parts_surface_v25(coacd_map[slot_id]["parts"], n_samples=1600, seed=seed + idx_o)
        surf_cache[("Scene_Mesh_CoACD", slot_id)] = s_coa
        cd, f5, f10 = _cd_f5_f10(s_coa, gt_p)
        rep_stats["Scene_Mesh_CoACD"]["cds"].append(cd)
        rep_stats["Scene_Mesh_CoACD"]["f5s"].append(f5)
        rep_stats["Scene_Mesh_CoACD"]["f10s"].append(f10)

        nb = nux_bodies_map[slot_id]
        s_nux = sample_body_surface_v25(nb, n_points=1600, seed=seed + idx_o)
        surf_cache[("Scene_Nuxel_Fast", slot_id)] = s_nux
        cd, f5, f10 = _cd_f5_f10(s_nux, gt_p)
        rep_stats["Scene_Nuxel_Fast"]["cds"].append(cd)
        rep_stats["Scene_Nuxel_Fast"]["f5s"].append(f5)
        rep_stats["Scene_Nuxel_Fast"]["f10s"].append(f10)

        if is_hollow:
            for rk, rkind, srep, sdir in [
                ("Scene_OBB", "nuxel", obb_world, tmp_dir / f"cav_obb_{idx_o}"),
                ("Scene_Voxel_Closed", "parts", vox_scene_parts, tmp_dir / f"cav_vox_{idx_o}"),
                ("Scene_Mesh_CoACD", "parts", coa_scene_parts, tmp_dir / f"cav_coa_{idx_o}"),
                ("Scene_Nuxel_Fast", "nuxel", nux_res.world, tmp_dir / f"cav_nux_{idx_o}"),
            ]:
                ev_c = _eval_cluttered_marble_catch_in_full_scene(rkind, srep, slot_id, drop_xy, h_m, sdir)
                rep_stats[rk]["hollow_total"] += 1
                if ev_c["caught"]:
                    rep_stats[rk]["hollow_catches"] += 1
                rep_stats[rk]["hollow_outcomes"].append({"slot_id": slot_id, "obj_name": o["obj_name"], **ev_c})

    # 5. Full 6-object cluttered MuJoCo 4.1.0 FPS & unified COM settling drift + tilt
    fps_obb, drift_obb, tilt_obb, ng_obb = _eval_cluttered_scene_mujoco_fps_and_drift("nuxel", [("world", obb_world)], tmp_dir)
    fps_vox, drift_vox, tilt_vox, ng_vox = _eval_cluttered_scene_mujoco_fps_and_drift("parts", vox_scene_parts, tmp_dir / "vox")
    fps_coa, drift_coa, tilt_coa, ng_coa = _eval_cluttered_scene_mujoco_fps_and_drift("parts", coa_scene_parts, tmp_dir / "coacd")
    fps_nux, drift_nux, tilt_nux, ng_nux = _eval_cluttered_scene_mujoco_fps_and_drift("nuxel", [("world", nux_res.world)], tmp_dir)

    # 6. Cluttered Multi-Object 80 mm Grasp-and-Lift (3 targets per scene = 36 paired episodes!)
    target_objs = [o for o in scene_spec["objects"] if o["obj_name"] in MULTIPART_TARGET_SET]
    if len(target_objs) < 3:
        target_objs += [o for o in scene_spec["objects"] if o not in target_objs]
    target_objs = target_objs[:3]

    grasp_episodes = []
    for t_idx, to in enumerate(target_objs):
        tsid = to["slot_id"]
        ep_row: dict[str, Any] = {"scene_id": sid, "target_slot_id": tsid, "target_obj": to["obj_name"], "methods": {}}

        for mname, rk in [
            ("Scene_OBB_SurfaceThin", "Scene_OBB"),
            ("Scene_Voxel_SurfaceThin", "Scene_Voxel_Closed"),
            ("Scene_CoACD_SurfaceThin", "Scene_Mesh_CoACD"),
            ("Scene_Nuxel_SurfaceThin", "Scene_Nuxel_Fast"),
        ]:
            tp0 = time.perf_counter()
            g = extract_thin_grasp_from_surface(surf_cache[(rk, tsid)], table_z=0.0, max_grip_width_m=0.070)
            plan_s = time.perf_counter() - tp0
            ev = _eval_cluttered_grasp_on_gt_scene(scene_spec, tsid, g, gt_man)
            ep_row["methods"][mname] = {**ev, "plan_s": plan_s}

        nb = nux_bodies_map[tsid]
        tp0 = time.perf_counter()
        _, pool = extract_nuxel_hybrid_grasp_pool(nb, table_z=0.0, seed=seed + t_idx)
        g_twin, _ = _select_clutter_aware_twin_grasp(nux_res.world, nb, pool)
        plan_twin_s = time.perf_counter() - tp0
        ev_twin = _eval_cluttered_grasp_on_gt_scene(scene_spec, tsid, g_twin, gt_man)
        ep_row["methods"]["Scene_Nuxel_TwinSelect"] = {**ev_twin, "plan_s": plan_twin_s}

        grasp_episodes.append(ep_row)

    print(
        f"  [{sid}] Nuxel: cd={np.mean(rep_stats['Scene_Nuxel_Fast']['cds']):.2f}mm "
        f"fit={nux_fit_s_incl_wire:.2f}s {nux_utf8_total/1024:.2f}KiB {fps_nux/1000:.1f}kFPS "
        f"com_drift={drift_nux:.2f}mm cav6={rep_stats['Scene_Nuxel_Fast']['hollow_catches']}/{rep_stats['Scene_Nuxel_Fast']['hollow_total']} | "
        f"CoACD: cd={np.mean(rep_stats['Scene_Mesh_CoACD']['cds']):.2f}mm "
        f"fit={coacd_fit_s:.1f}s {coacd_utf8/1024:.1f}KiB {fps_coa/1000:.1f}kFPS "
        f"com_drift={drift_coa:.2f}mm cav6={rep_stats['Scene_Mesh_CoACD']['hollow_catches']}/{rep_stats['Scene_Mesh_CoACD']['hollow_total']}",
        flush=True,
    )

    return {
        "scene_id": sid,
        "table_z_err_mm": abs(nux_res.table_plane.table_z) * 1000.0,
        "n_input_points": int(len(pts_scene)),
        "deoverlap": {
            "initial_mm": float(nux_res.interpenetration_initial_mm),
            "remaining_mm": float(nux_res.interpenetration_remaining_mm),
            "resolved_mm": float(nux_res.interpenetration_resolved_mm),
            "unresolved_pairs": int(nux_res.interpenetration_unresolved_pairs),
            "converged": bool(nux_res.interpenetration_converged),
        },
        "methods": {
            "Scene_OBB": {
                "chamfer_mm": float(np.mean(rep_stats["Scene_OBB"]["cds"])),
                "f5mm": float(np.mean(rep_stats["Scene_OBB"]["f5s"])),
                "f10mm": float(np.mean(rep_stats["Scene_OBB"]["f10s"])),
                "fit_s": float(obb_fit_s),
                "wire_utf8_bytes": int(obb_utf8),
                "wire_zlib_bytes": int(obb_zlib),
                "sim_fps": float(fps_obb),
                "max_com_drift_mm": float(drift_obb),
                "max_tilt_deg": float(tilt_obb),
                "n_geoms": int(ng_obb),
                "hollow_catches": int(rep_stats["Scene_OBB"]["hollow_catches"]),
                "hollow_total": int(rep_stats["Scene_OBB"]["hollow_total"]),
                "hollow_outcomes": rep_stats["Scene_OBB"]["hollow_outcomes"],
            },
            "Scene_Voxel_Closed": {
                "chamfer_mm": float(np.mean(rep_stats["Scene_Voxel_Closed"]["cds"])),
                "f5mm": float(np.mean(rep_stats["Scene_Voxel_Closed"]["f5s"])),
                "f10mm": float(np.mean(rep_stats["Scene_Voxel_Closed"]["f10s"])),
                "fit_s": float(vox_fit_s),
                "wire_utf8_bytes": int(vox_utf8),
                "wire_zlib_bytes": int(vox_zlib),
                "sim_fps": float(fps_vox),
                "max_com_drift_mm": float(drift_vox),
                "max_tilt_deg": float(tilt_vox),
                "n_geoms": int(ng_vox),
                "hollow_catches": int(rep_stats["Scene_Voxel_Closed"]["hollow_catches"]),
                "hollow_total": int(rep_stats["Scene_Voxel_Closed"]["hollow_total"]),
                "hollow_outcomes": rep_stats["Scene_Voxel_Closed"]["hollow_outcomes"],
            },
            "Scene_Mesh_CoACD": {
                "chamfer_mm": float(np.mean(rep_stats["Scene_Mesh_CoACD"]["cds"])),
                "f5mm": float(np.mean(rep_stats["Scene_Mesh_CoACD"]["f5s"])),
                "f10mm": float(np.mean(rep_stats["Scene_Mesh_CoACD"]["f10s"])),
                "fit_s": float(coacd_fit_s),
                "wire_utf8_bytes": int(coacd_utf8),
                "wire_zlib_bytes": int(coacd_zlib),
                "sim_fps": float(fps_coa),
                "max_com_drift_mm": float(drift_coa),
                "max_tilt_deg": float(tilt_coa),
                "n_geoms": int(ng_coa),
                "hollow_catches": int(rep_stats["Scene_Mesh_CoACD"]["hollow_catches"]),
                "hollow_total": int(rep_stats["Scene_Mesh_CoACD"]["hollow_total"]),
                "hollow_outcomes": rep_stats["Scene_Mesh_CoACD"]["hollow_outcomes"],
            },
            "Scene_Nuxel_Fast": {
                "chamfer_mm": float(np.mean(rep_stats["Scene_Nuxel_Fast"]["cds"])),
                "f5mm": float(np.mean(rep_stats["Scene_Nuxel_Fast"]["f5s"])),
                "f10mm": float(np.mean(rep_stats["Scene_Nuxel_Fast"]["f10s"])),
                "fit_s": float(nux_fit_s_incl_wire),
                "wire_utf8_bytes": int(nux_utf8_total),
                "wire_zlib_bytes": int(nux_zlib_total),
                "sim_fps": float(fps_nux),
                "max_com_drift_mm": float(drift_nux),
                "max_tilt_deg": float(tilt_nux),
                "n_geoms": int(ng_nux),
                "hollow_catches": int(rep_stats["Scene_Nuxel_Fast"]["hollow_catches"]),
                "hollow_total": int(rep_stats["Scene_Nuxel_Fast"]["hollow_total"]),
                "hollow_outcomes": rep_stats["Scene_Nuxel_Fast"]["hollow_outcomes"],
                "n_primitives_total": int(sum(len(b.nuxels) for b in nux_bodies_map.values())),
            },
        },
        "grasp_episodes": grasp_episodes,
    }


def _run_scene_worker(args: tuple[dict[str, Any], dict[str, dict[str, Any]], str]) -> tuple[dict[str, Any], bool]:
    sp, gt_man, run_sig = args
    cache_dir = OUT_DIR / "tmp_scene_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cp = cache_dir / f"{sp['scene_id']}_{run_sig[:12]}.json"
    if cp.exists():
        return json.loads(cp.read_text()), True
    row = run_one_cluttered_scene(sp, gt_man)
    cp.write_text(json.dumps(row))
    return row, False


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prov = collect_provenance(ROOT, script_path=Path(__file__))
    v26_src_sha = {rel: _sha256_file(ROOT / rel) for rel in V26_SOURCE_FILES}
    gt_man = ensure_gt_scene_cache()
    specs = generate_cluttered_scene_specs(gt_man, n_scenes=12)

    # Bind scene cache strictly to source SHA-256 + full GT manifest (source GLB + hull STL hashes)
    gt_manifest_audit = {
        k: {
            "source_glb_sha256": v["source_glb_sha256"],
            "n_hulls": int(v["n_hulls"]),
            "hull_manifest_sha256": hashlib.sha256(json.dumps(v["hull_sha256"], sort_keys=True).encode()).hexdigest(),
        }
        for k, v in sorted(gt_man.items())
    }
    sig_h = hashlib.sha256()
    sig_h.update(json.dumps(v26_src_sha, sort_keys=True).encode())
    sig_h.update(json.dumps(gt_manifest_audit, sort_keys=True).encode())
    run_sig = sig_h.hexdigest()

    # Run 4 scenes concurrently x 6 worker threads = 24 threads on 48 cores (zero CPU oversubscription!)
    print(f"Running Instance-Guided Cluttered Real-YCB Showdown ({len(specs)} scenes x 6 objects = 72 cluttered objects, 4 scenes x 6 threads)...", flush=True)
    with ProcessPoolExecutor(max_workers=4) as ex:
        results_and_hits = list(ex.map(_run_scene_worker, [(sp, gt_man, run_sig) for sp in specs]))
    scene_rows = [r for r, _ in results_and_hits]
    scene_cache_hits = sum(1 for _, hit in results_and_hits if hit)

    scene_summary: dict[str, Any] = {}
    for mk in ("Scene_OBB", "Scene_Voxel_Closed", "Scene_Mesh_CoACD", "Scene_Nuxel_Fast"):
        vals = [r["methods"][mk] for r in scene_rows]
        hc = sum(v["hollow_catches"] for v in vals)
        ht = sum(v["hollow_total"] for v in vals)
        drifts = [v["max_com_drift_mm"] for v in vals]
        tilts = [v["max_tilt_deg"] for v in vals]
        scene_summary[mk] = {
            "n_scenes": len(vals),
            "chamfer_mm_mean": float(np.mean([v["chamfer_mm"] for v in vals])),
            "f5mm_mean": float(np.mean([v["f5mm"] for v in vals])),
            "f10mm_mean": float(np.mean([v["f10mm"] for v in vals])),
            "fit_s_mean": float(np.mean([v["fit_s"] for v in vals])),
            "wire_utf8_bytes_mean": float(np.mean([v["wire_utf8_bytes"] for v in vals])),
            "wire_zlib_bytes_mean": float(np.mean([v["wire_zlib_bytes"] for v in vals])),
            "sim_fps_mean": float(np.mean([v["sim_fps"] for v in vals])),
            "mean_scene_max_com_drift_mm": float(np.mean(drifts)),
            "global_max_com_drift_mm": float(np.max(drifts)),
            "mean_scene_max_tilt_deg": float(np.mean(tilts)),
            "global_max_tilt_deg": float(np.max(tilts)),
            "n_geoms_mean": float(np.mean([v["n_geoms"] for v in vals])),
            "hollow_catches": int(hc),
            "hollow_total": int(ht),
            "hollow_catch_pct": float(100.0 * hc / max(ht, 1)),
        }

    all_eps = [ep for r in scene_rows for ep in r["grasp_episodes"]]
    grasp_methods = [
        "Scene_OBB_SurfaceThin",
        "Scene_Voxel_SurfaceThin",
        "Scene_CoACD_SurfaceThin",
        "Scene_Nuxel_SurfaceThin",
        "Scene_Nuxel_TwinSelect",
    ]
    grasp_summary: dict[str, Any] = {}
    for gm in grasp_methods:
        rows_m = [ep["methods"][gm] for ep in all_eps]
        n_ok = sum(1 for x in rows_m if x["clutter_safe_lift"])
        n_lift = sum(1 for x in rows_m if x["lifted_only"])
        n_rej = sum(1 for x in rows_m if x["lifted_only"] and not x["clutter_safe_lift"])
        grasp_summary[gm] = {
            "n_episodes": len(rows_m),
            "clutter_safe_lift_count": int(n_ok),
            "clutter_safe_lift_pct": float(100.0 * n_ok / max(len(rows_m), 1)),
            "lifted_only_count": int(n_lift),
            "lifted_only_pct": float(100.0 * n_lift / max(len(rows_m), 1)),
            "lifted_rejected_by_neighbor_gate": int(n_rej),
            "lift_mm_mean": float(np.mean([x["lift_mm"] for x in rows_m])),
            "max_nbr_disp_traj_mm_mean": float(np.mean([x["max_nbr_disp_traj_mm"] for x in rows_m])),
            "max_nbr_disp_traj_mm_global_max": float(np.max([x["max_nbr_disp_traj_mm"] for x in rows_m])),
            "max_nbr_disp_end_mm_mean": float(np.mean([x["max_nbr_disp_end_mm"] for x in rows_m])),
            "plan_s_mean": float(np.mean([x["plan_s"] for x in rows_m])),
        }

    # Exact episode-level AND scene-level (2^12 sign-flip) paired tests vs Scene_Nuxel_TwinSelect
    paired_tests: dict[str, Any] = {}
    ref_ok = np.array([1 if ep["methods"]["Scene_Nuxel_TwinSelect"]["clutter_safe_lift"] else 0 for ep in all_eps])
    ref_lift = np.array([ep["methods"]["Scene_Nuxel_TwinSelect"]["lift_mm"] for ep in all_eps], dtype=np.float64)
    ref_sc_totals = np.array([
        sum(1 for ep in r["grasp_episodes"] if ep["methods"]["Scene_Nuxel_TwinSelect"]["clutter_safe_lift"])
        for r in scene_rows
    ], dtype=np.float64)

    for gm in grasp_methods[:-1]:
        b_ok = np.array([1 if ep["methods"][gm]["clutter_safe_lift"] else 0 for ep in all_eps])
        b_lift = np.array([ep["methods"][gm]["lift_mm"] for ep in all_eps], dtype=np.float64)
        b_sc_totals = np.array([
            sum(1 for ep in r["grasp_episodes"] if ep["methods"][gm]["clutter_safe_lift"])
            for r in scene_rows
        ], dtype=np.float64)
        a_only = int(np.sum((ref_ok == 1) & (b_ok == 0)))
        b_only = int(np.sum((ref_ok == 0) & (b_ok == 1)))
        p_mc = float(binomtest(min(a_only, b_only), a_only + b_only, 0.5).pvalue) if (a_only + b_only) > 0 else 1.0
        paired_tests[f"TwinSelect_vs_{gm}"] = {
            "a_only": a_only,
            "b_only": b_only,
            "mcnemar_exact_p": p_mc,
            "lift_wilcoxon_exact_p": _exact_wilcoxon_p(ref_lift - b_lift),
            "scene_level_signflip_exact_p": _exact_scene_signflip_p(ref_sc_totals - b_sc_totals),
            "scene_diff_vector": (ref_sc_totals - b_sc_totals).astype(int).tolist(),
        }

    payload = {
        "provenance": prov,
        "v26_source_sha256": v26_src_sha,
        "gt_manifest_audit": gt_manifest_audit,
        "scene_cache_hits": int(scene_cache_hits),
        "protocol": {
            "instance_segmentation": "gt_instance_masks_provided",
            "depth_observation": "4_view_zbuffer_projection_on_dense_surface_samples_1.1mm_noise_1.2pct_outliers",
            "thread_budget_per_scene": "6_threads_matched_across_all_4_methods_inclusive_of_wire_serialization",
            "concurrent_scenes": 4,
            "hollow_containment_scope": "full_6_object_cluttered_mujoco_scene_with_360ray_1deg_watertight_enclosure_360_of_360",
            "neighbor_safety_metric": "full_trajectory_max_over_all_steps_and_5_neighbors_lt_35mm",
            "settling_drift_metric": "unified_world_com_xipos_displacement_mm_and_yaw_invariant_gravity_axis_tilt_deg",
        },
        "meta": {
            "n_scenes": len(specs),
            "objects_per_scene": 6,
            "total_cluttered_objects": len(specs) * 6,
            "n_grasp_episodes": len(all_eps),
            "wall_time_s": float(time.perf_counter() - t0),
            "mujoco_version": mujoco.__version__,
        },
        "scene_summary": scene_summary,
        "grasp_summary": grasp_summary,
        "paired_tests": paired_tests,
        "scenes": scene_rows,
    }
    out_p = OUT_DIR / "v26_scene_showdown_results.json"
    out_p.write_text(json.dumps(payload, indent=2))
    assert out_p.exists() and out_p.stat().st_size > 1000

    shutil.rmtree(OUT_DIR / "tmp_scene_stls", ignore_errors=True)
    shutil.rmtree(OUT_DIR / "tmp_scene_cache", ignore_errors=True)

    print("\n=== CLUTTERED 6-OBJECT TABLETOP SUMMARY (MATCHED 6-THREAD BUDGET) ===", flush=True)
    for mk, sv in scene_summary.items():
        print(
            f"  {mk:<20} | cd={sv['chamfer_mm_mean']:.2f}mm | f5={sv['f5mm_mean']:.1f}% | "
            f"fit={sv['fit_s_mean']:.2f}s | utf8={sv['wire_utf8_bytes_mean']/1024:.2f}KiB | "
            f"fps={sv['sim_fps_mean']/1000:.1f}k | com_drift={sv['mean_scene_max_com_drift_mm']:.2f}mm (max {sv['global_max_com_drift_mm']:.2f}) | "
            f"cav6={sv['hollow_catches']}/{sv['hollow_total']} ({sv['hollow_catch_pct']:.1f}%)",
            flush=True,
        )
    print("\n=== CLUTTERED 80mm GRASP-LIFT SUMMARY (N=36, FULL-TRAJECTORY NEIGHBOR GATE) ===", flush=True)
    for gm, gv in grasp_summary.items():
        print(
            f"  {gm:<26} | safe_lift={gv['clutter_safe_lift_count']:2d}/{gv['n_episodes']} ({gv['clutter_safe_lift_pct']:5.1f}%) | "
            f"lifted={gv['lifted_only_count']:2d} (rej_nbr={gv['lifted_rejected_by_neighbor_gate']}) | "
            f"lift={gv['lift_mm_mean']:4.1f}mm | traj_nbr={gv['max_nbr_disp_traj_mm_mean']:4.1f}mm (max {gv['max_nbr_disp_traj_mm_global_max']:4.1f}mm) | "
            f"plan={gv['plan_s_mean']:.3f}s",
            flush=True,
        )
    print("\nPaired tests:", json.dumps(paired_tests, indent=2), flush=True)
    print(f"Saved -> {out_p} in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
