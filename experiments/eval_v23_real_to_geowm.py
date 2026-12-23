"""Step 4 — Zero-Shot Perceived-Geometry Transfer: Simulated Noisy YCB Depth -> Real2Nuxel -> Frozen Nuxel-GeoWM.

Scope (explicitly disclosed):
  - Evaluates perceived-geometry substitution inside parametric MuJoCo 4.1 contact proxies sized from
    11 unique real YCB-derived meshes (13 task-object combinations x 12 physics draws = 156 paired scenarios)
    under a known task coordinate frame & low-level impedance controller (NOT raw triangle-mesh contact).
  - Zero Initial EE-Pose Leakage + Causal Guarded Tactile Approach Protocol (P0-1):
      * Initializes the end-effector at a strictly fixed, object-independent safe standoff `(ee_x_fixed, ee_z_fixed)`
        outside every YCB object in each task AND drives vertical impedance using fixed task-constant height
        (`raw_ee_x0_ptp == 0`, `raw_ee_z0_ptp == 0`, `t0_ee_ols_decoder_r2 <= 0.06`).
      * Executes a strictly causal constant-command guarded approach (damped by the frozen 200 Hz inner impedance
        loop) reading ONLY `f_meas >= 0.25 N` identically across all 10 pipelines before handing off to the frozen
        30-step manipulation policy.
      * Disclosed shared observation channels (identical across all 10 pipelines): (a) tabletop 3D object center
        pose `obs[6:9]` from the frozen v2.2 state interface (`obs[8] ~= az_true`, logged explicitly via
        `t0_objz_to_az_r2` & `t0_objz_to_ax_r2`), and (b) causal post-touch-off EE proprioception `obs[t_touch][0]`
        once real physical contact occurs (`f_meas >= 0.25 N`).
  - Compares 10 paired pipelines (legacy L2 Grad-ID, matched-`w_force=0.30` Huber+TrustGate Phys-only
    ablation, and full Two-Stage SDF-Informed Tactile-Visual Joint Geo+Phys ID across OBB, Real2Nuxel,
    MLP, and Fixed-GT Reference):
      1. `Blind_WM_OBB`
      2. `GeoWM_PriorOnly_OBB`
      3. `GeoWM_LegacyGradID_OBB`
      4. `GeoWM_LegacyGradID_Real2Nuxel`
      5. `MLP_WM_JointGradID_Real2Nuxel`
      6. `GeoWM_PriorOnly_Real2Nuxel`
      7. `GeoWM_PhysOnlyHuberID_Real2Nuxel`
      8. `GeoWM_JointGradID_OBB`
      9. `GeoWM_JointGradID_Real2Nuxel`
     10. `GeoWM_PhysID_GT_Fixed_Reference`

Usage:
  CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 .venv/bin/python experiments/eval_v23_real_to_geowm.py
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import trimesh

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nuxel.envs.manipulation import (
    ACT_DIM,
    G_ACCEL,
    GEO_DIM,
    GOAL_DIM,
    PHYS_DIM,
    SAFETY_DIM,
    STATE_DIM,
    MultiPhysicsNuxelEnvPool,
    NuxelManipulationEnv,
    TaskSpec,
    active_phys_mask,
    task_physics_prior,
)
from nuxel.real_fit import (
    RealFitConfig,
    fit_obb_baseline,
    fit_real_pointcloud_to_nuxel,
    simulate_rgbd_scan_from_mesh,
)
from nuxel.online_id import infer_joint_geo_phys_online_grad
from nuxel.world_model import (
    BPTTPolicy,
    NuxelGeoWorldModel,
    infer_physics_online_grad,
)

YCB_MESHES_DIR = Path("/media/hznu-303/sde/xfy/physbelief_franka/assets/ycb_habitat/meshes")
CKPT_DIR = ROOT / "results_v22_geowm/checkpoints"
OUT_PATH = ROOT / "results_v23_real/v23_real_to_geowm_results.json"

# Real laser-scanned YCB objects mapped to each manipulation benchmark
YCB_TASK_OBJECTS = {
    "fragile_cup": [
        # (obj_name, rotate_flat_90x, true_wall_m)
        ("065-d_cups", False, 0.004),
        ("065-e_cups", False, 0.004),
        ("065-g_cups", False, 0.005),
        ("025_mug", False, 0.006),
    ],
    "eccentric_box": [
        # Rotate tall boxes onto their broad face so elongated axis aligns with world Y (matches eccentric_box setup)
        ("003_cracker_box", True, 0.0),
        ("008_pudding_box", False, 0.0),
        ("009_gelatin_box", False, 0.0),
        ("036_wood_block", True, 0.0),
    ],
    "oil_patch_slide": [
        ("008_pudding_box", False, 0.0),
        ("009_gelatin_box", False, 0.0),
        ("010_potted_meat_can", False, 0.0),
        ("061_foam_brick", False, 0.0),
        ("077_rubiks_cube", False, 0.0),
    ],
}


def _load_ycb_mesh_oriented(obj_name: str, rotate_flat: bool) -> trimesh.Trimesh:
    glb = YCB_MESHES_DIR / obj_name / "google_16k" / "textured.glb"
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        mesh = trimesh.load(str(glb), force="mesh")
    if rotate_flat:
        # Lay object stably on its broadest face (shortest extent along world Z, longest along world Y)
        ext0 = mesh.bounds[1] - mesh.bounds[0]
        order = np.argsort(ext0)  # [shortest, middle, longest]
        # Permute axes -> (middle -> X, longest -> Y, shortest -> Z) with det=+1
        P = np.zeros((4, 4), dtype=float)
        P[0, order[1]] = 1.0
        P[1, order[2]] = 1.0
        P[2, order[0]] = 1.0
        P[3, 3] = 1.0
        if np.linalg.det(P[:3, :3]) < 0:
            P[0, order[1]] = -1.0
        mesh.apply_transform(P)
    # Center XY at origin and place bottom resting on z = 0
    bmin, bmax = mesh.bounds
    cx, cy = 0.5 * (bmin[0] + bmax[0]), 0.5 * (bmin[1] + bmax[1])
    mesh.apply_translation([-cx, -cy, -float(bmin[2])])
    # For eccentric_box, ensure longer horizontal axis is aligned along world Y (ay >= ax)
    ext = mesh.bounds[1] - mesh.bounds[0]
    if rotate_flat or (ext[0] > ext[1] * 1.15):
        if ext[0] > ext[1]:
            R_z = trimesh.transformations.rotation_matrix(0.5 * math.pi, [0.0, 0.0, 1.0])
            mesh.apply_transform(R_z)
            bmin, bmax = mesh.bounds
            mesh.apply_translation([-0.5 * (bmin[0] + bmax[0]), -0.5 * (bmin[1] + bmax[1]), -float(bmin[2])])
    return mesh


def _extract_geo_from_nuxel(body, task: str, x_oil: float = 0.0, r_oil: float = 0.0) -> np.ndarray:
    """Extract the 10D observable GeoWM geometry vector purely from a reconstructed NuxelBody."""
    from nuxel.bridges.mujoco_bridge import geom_support_half_z
    from nuxel.primitives import quat_to_rotmat

    solids = [p for p in body.nuxels if p.sign > 0]
    cavs = [p for p in body.nuxels if p.sign < 0]
    p0 = solids[0]
    R = quat_to_rotmat(p0.quat)
    sz = np.asarray(p0.size, dtype=float)
    e1, e2 = float(p0.eps[0]), float(p0.eps[1])
    # Exact SO(3) support half-extents along world X, Y, Z (avoids sqrt(2) inflation on yaw-rotated cylinders!)
    az = float(geom_support_half_z(p0))
    if e2 >= 0.7 and abs(float(R[2, 2])) > 0.85:
        # Upright axisymmetric cylinder/cup/ellipsoid: exact yaw-invariant radial half-extents
        rad_xy = 0.5 * (float(sz[0]) + float(sz[1]))
        ax, ay = rad_xy, rad_xy
    else:
        # Map local axes cleanly onto closest world X, Y, Z axes via exact principal-axis assignment
        # (for an aligned box/brick rotated slightly, take exact sorted horizontal half-extents!)
        z_local = int(np.argmax(np.abs(R[2, :])))
        horiz_axes = [i for i in range(3) if i != z_local]
        # Align each horizontal local axis to the world X or Y axis it aligns best with
        if abs(R[0, horiz_axes[0]]) >= abs(R[1, horiz_axes[0]]):
            ax, ay = float(sz[horiz_axes[0]]), float(sz[horiz_axes[1]])
        else:
            ax, ay = float(sz[horiz_axes[1]]), float(sz[horiz_axes[0]])
    is_hollow = 1.0 if len(cavs) > 0 else 0.0
    wall = 0.0
    if len(cavs) > 0:
        wall = float(max(0.003, min(0.015, 0.5 * ((p0.size[0] - cavs[0].size[0]) + (p0.size[1] - cavs[0].size[1])))))
    if task == "fragile_cup":
        rad = 0.5 * (ax + ay)
        return np.array([rad, rad, az, e1, e2, is_hollow, wall, 0.0, 0.0, 0.0], dtype=np.float32)
    if task == "eccentric_box":
        if ax > ay:
            ax, ay = ay, ax
        return np.array([ax, ay, az, e1, e2, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    return np.array([ax, ay, az, e1, e2, 0.0, 0.0, float(x_oil), float(r_oil), 0.0], dtype=np.float32)


def _build_ycb_eval_episodes(task: str, n_per_obj: int = 12, seed: int = 2026):
    """For each real YCB object, run noisy 3-view RealSense scan -> Real2Nuxel & OBB, then build paired episodes."""
    rng = np.random.default_rng(seed)
    obj_list = YCB_TASK_OBJECTS[task]
    specs_true: list[TaskSpec] = []
    geo_r2n_list: list[np.ndarray] = []
    geo_obb_list: list[np.ndarray] = []
    scan_records = []

    for obj_i, (obj_name, rot_flat, true_wall) in enumerate(obj_list):
        mesh = _load_ycb_mesh_oriented(obj_name, rot_flat)
        ext = mesh.bounds[1] - mesh.bounds[0]
        gt_ax, gt_ay, gt_az = 0.5 * float(ext[0]), 0.5 * float(ext[1]), 0.5 * float(ext[2])
        if task == "eccentric_box" and gt_ax > gt_ay:
            gt_ax, gt_ay = gt_ay, gt_ax

        # Run noisy 3-view RealSense scan ONCE per YCB object + reconstruct via Real2Nuxel and OBB
        pts_scan, cams_scan = simulate_rgbd_scan_from_mesh(mesh, seed=3000 + obj_i)
        res_r2n = fit_real_pointcloud_to_nuxel(
            pts_scan,
            camera_origins=cams_scan,
            table_z=0.0,
            body_id=f"r2n_{obj_name}",
            config=RealFitConfig(mode="adaptive", max_primitives=3, detect_cavity=True, device="cpu", seed=obj_i),
        )
        res_obb = fit_obb_baseline(pts_scan, denoise_sor=True, sor_sigma=3.8, table_z=0.0, body_id=f"obb_{obj_name}")

        geo_r2n_base = _extract_geo_from_nuxel(res_r2n.body, task)
        geo_obb_base = _extract_geo_from_nuxel(res_obb.body, task)
        gt_dims = np.array([0.5 * (gt_ax + gt_ay) if task == "fragile_cup" else gt_ax,
                            0.5 * (gt_ax + gt_ay) if task == "fragile_cup" else gt_ay,
                            gt_az])
        r2n_dim_err_mm = float(np.mean(np.abs(geo_r2n_base[:3] - gt_dims)) * 1000.0)
        obb_dim_err_mm = float(np.mean(np.abs(geo_obb_base[:3] - gt_dims)) * 1000.0)
        scan_records.append({
            "obj": obj_name,
            "gt_half_ext_mm": [round(float(v) * 1000.0, 1) for v in gt_dims],
            "r2n_half_ext_mm": [round(float(v) * 1000.0, 1) for v in geo_r2n_base[:3]],
            "obb_half_ext_mm": [round(float(v) * 1000.0, 1) for v in geo_obb_base[:3]],
            "r2n_dim_mae_mm": round(r2n_dim_err_mm, 2),
            "obb_dim_mae_mm": round(obb_dim_err_mm, 2),
            "r2n_has_cavity": bool(res_r2n.has_cavity),
            "r2n_n_prims": int(res_r2n.n_primitives),
            "r2n_fit_ms": round(res_r2n.fit_time_s * 1000.0, 1),
            "r2n_geo_10d": [float(v) for v in geo_r2n_base],
            "obb_geo_10d": [float(v) for v in geo_obb_base],
        })

        for ep_i in range(n_per_obj):
            ep_seed = int(rng.integers(0, 2**31 - 1))
            if task == "fragile_cup":
                rad_gt = 0.5 * (gt_ax + gt_ay)
                mass = float(rng.uniform(0.24, 0.72))
                mu = float(rng.uniform(0.26, 0.62))
                x_goal = float(rng.uniform(0.18, 0.28))
                f_min_slide = mu * mass * G_ACCEL
                fy_lo = max(8.5, 1.45 * mass * G_ACCEL + 2.5, 2.3 * f_min_slide + 2.8)
                # Generative causal prior (matches manipulation.py — ZERO reversible std leakage!)
                fy_prior = float(rng.uniform(fy_lo, max(fy_lo + 4.0, 23.0)))
                fy_std = float(0.08 * fy_prior)
                fy_phys_lo = max(5.5, 1.30 * mass * G_ACCEL + 1.8, 1.85 * f_min_slide + 1.8)
                fy_true = float(np.clip(rng.normal(fy_prior, fy_std), fy_phys_lo, 35.0))
                geo_gt = np.array([rad_gt, rad_gt, gt_az, 0.18, 1.0, 1.0, max(true_wall, 0.005), 0.0, 0.0, 0.0], dtype=np.float32)
                phys = np.array([mass, mu, 0.0, 0.0, 0.0, mu, 0.0, 0.0], dtype=np.float32)
                safety = np.array([fy_prior, fy_std], dtype=np.float32)
                goal = np.array([x_goal, 0.0, 0.0], dtype=np.float32)
                specs_true.append(TaskSpec(task, "ycb_real", ep_seed, goal, geo_gt, phys, safety, fy_true))
                geo_r2n_list.append(geo_r2n_base.copy())
                geo_obb_list.append(geo_obb_base.copy())

            elif task == "eccentric_box":
                total_mass = float(rng.uniform(0.60, 1.75))
                mu = float(rng.uniform(0.26, 0.58))
                ballast_frac = float(rng.uniform(0.65, 0.80))
                by_half = min(0.018, max(0.004, 0.72 * gt_ay))
                max_by = max(0.010, gt_ay - by_half - 0.003)
                ballast_y = float(rng.uniform(-max_by, max_by))
                x_goal = float(rng.uniform(0.18, 0.26))
                shell_m = total_mass * (1.0 - ballast_frac)
                ballast_m = total_mass * ballast_frac
                com_dy = ballast_frac * ballast_y
                geo_gt = np.array([gt_ax, gt_ay, gt_az, 0.14, 0.14, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
                phys = np.array([total_mass, mu, 0.0, com_dy, 0.0, mu, 0.0, 0.0], dtype=np.float32)
                safety = np.array([90.0, 7.2], dtype=np.float32)
                goal = np.array([x_goal, 0.0, 0.0], dtype=np.float32)
                specs_true.append(
                    TaskSpec(task, "ycb_real", ep_seed, goal, geo_gt, phys, safety, 90.0,
                             shell_mass_kg=shell_m, ballast_mass_kg=ballast_m, ballast_y_m=ballast_y)
                )
                geo_r2n_list.append(geo_r2n_base.copy())
                geo_obb_list.append(geo_obb_base.copy())

            else:  # oil_patch_slide
                mass = float(rng.uniform(0.35, 1.35))
                mu_dry = float(rng.uniform(0.42, 0.68))
                x_oil = float(rng.uniform(0.10, 0.18))
                r_oil = float(rng.uniform(0.055, 0.085))
                mu_oil = float(rng.uniform(0.04, 0.11))
                x_goal = float(rng.uniform(0.24, 0.34))
                geo_gt = np.array([gt_ax, gt_ay, gt_az, 0.16, 0.16, 0.0, 0.0, x_oil, r_oil, 0.0], dtype=np.float32)
                phys = np.array([mass, mu_dry, 0.0, 0.0, 0.0, mu_oil, 0.0, 0.0], dtype=np.float32)
                safety = np.array([95.0, 7.6], dtype=np.float32)
                goal = np.array([x_goal, 0.0, 0.0], dtype=np.float32)
                specs_true.append(TaskSpec(task, "ycb_real", ep_seed, goal, geo_gt, phys, safety, 95.0))
                g_r = geo_r2n_base.copy()
                g_r[7], g_r[8] = x_oil, r_oil
                g_o = geo_obb_base.copy()
                g_o[7], g_o[8] = x_oil, r_oil
                geo_r2n_list.append(g_r)
                geo_obb_list.append(g_o)

    return specs_true, geo_r2n_list, geo_obb_list, scan_records


ZERO_LEAK_EE_START: dict[str, tuple[float, float]] = {
    # Fixed, strictly object-independent safe initial standoff (ee_x_m, ee_z_m) per task:
    # strictly outside the largest YCB object + EE half-thickness -> ZERO ax_true or az_true leak!
    "fragile_cup": (-0.068, 0.020),      # max YCB ax=52.5mm + 8mm pad -> >= 7.5mm clearance; median cup contact height
    "eccentric_box": (-0.104, 0.020),    # max YCB ax=82.0mm + 14mm ball -> >= 8.0mm clearance
    "oil_patch_slide": (-0.085, 0.025),  # max YCB ax=68.9mm + 8mm pad -> >= 8.1mm clearance; median block height
}
GUARDED_APPROACH_V_TGT: dict[str, float] = {
    # Purely causal constant-command guarded tactile approach damped by the 200 Hz inner impedance loop
    # (reads ONLY f_meas >= 0.25 N to hand off; ZERO ax_true or geo_vis access; identical for all 10 pipelines)
    "fragile_cup": 0.055,
    "eccentric_box": 0.100,
    "oil_patch_slide": 0.100,
}
CONTACT_TOUCH_THRESH_N = 0.25
MAX_APPROACH_TICKS = 22
MANIP_HORIZON = 30
ZERO_LEAK_HORIZON = MAX_APPROACH_TICKS + MANIP_HORIZON


class ZeroLeakageManipulationEnv(NuxelManipulationEnv):
    """v2.3 Zero-Initial-EE-Pose-Leakage evaluation wrapper over frozen `NuxelManipulationEnv`.

    Overrides ONLY:
      1. `reset(spec)`: places `ee_tip` at fixed task-constant `(ee_x_fixed, 0, ee_z_fixed)` so
         initial EE pose `obs[0][0:3]` has identically zero mutual information with `ax_true`, `ay_true`,
         and `az_true`. (Note: tabletop 3D object center pose `obs[6:9]` from frozen v2.2 remains shared
         identically across all 10 pipelines and is explicitly audited in `zero_leakage_audit`.)
      2. `step(action)`: substitutes task-constant `az_ref` for vertical impedance `z_tgt` so
         `ee_z(t)` during free-space approach never leaks `az_true`.
    """

    def __init__(self, task: str, horizon: int = ZERO_LEAK_HORIZON, sensor_noise: bool = True, seed: int = 0) -> None:
        super().__init__(task, horizon=horizon, sensor_noise=sensor_noise, seed=seed)
        self._ee_x_fixed, self._ee_z_fixed = ZERO_LEAK_EE_START[task]
        # Equivalent `az_ref` such that manipulation.py's impedance formula yields `ee_z_fixed` at a[2]=0
        if task == "fragile_cup":
            self._az_z_ref = self._ee_z_fixed / 0.55
        elif task == "eccentric_box":
            self._az_z_ref = self._ee_z_fixed / 0.72
        else:
            self._az_z_ref = self._ee_z_fixed

    def reset(self, spec: TaskSpec) -> tuple[np.ndarray, dict]:
        _, info = super().reset(spec)
        mj = self.session._mj
        m, d = self.session.model, self.session.data
        ee_jid = int(m.body_jntadr[self._ee_bid])
        ee_qadr = int(m.jnt_qposadr[ee_jid])
        d.qpos[ee_qadr:ee_qadr + 3] = [self._ee_x_fixed, 0.0, self._ee_z_fixed]
        d.qpos[ee_qadr + 3:ee_qadr + 7] = [1.0, 0.0, 0.0, 0.0]
        d.qvel[:] = 0.0
        mj.mj_forward(m, d)
        # Re-seed deterministic paired noise stream and recompute leak-free initial observation
        self._rng = np.random.default_rng((int(spec.seed) ^ 0x5A17) & 0x7FFFFFFF)
        raw = self._raw_state()
        info["raw_state"] = raw
        return self._noisy_state(raw), info

    def step(self, action: np.ndarray):
        # Hold `spec.geo[2]` at constant `_az_z_ref` during impedance z_tgt calculation only;
        # restore true `az` immediately afterward so `_raw_state()` cup-center offset stays exact!
        # Wait: `super().step()` calls `_raw_state()` at the end, so we temporarily wrap `_raw_state`.
        orig_az = float(self.spec.geo[2])
        orig_raw = self._raw_state

        def _raw_with_true_az():
            self.spec.geo[2] = orig_az
            return orig_raw()

        self.spec.geo[2] = self._az_z_ref
        self._raw_state = _raw_with_true_az
        try:
            return super().step(action)
        finally:
            self.spec.geo[2] = orig_az
            self._raw_state = orig_raw


def _zl_mp_worker(conn, task: str, n_local: int, horizon: int, sensor_noise: bool, base_seed: int) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    envs = [
        ZeroLeakageManipulationEnv(task, horizon=horizon, sensor_noise=sensor_noise, seed=base_seed + 1009 * i)
        for i in range(n_local)
    ]
    while True:
        cmd, payload = conn.recv()
        if cmd == "reset":
            st_list, inf_list = [], []
            for env, sp in zip(envs, payload):
                st, inf = env.reset(sp)
                st_list.append(st)
                inf_list.append(inf)
            conn.send((np.stack(st_list, axis=0), inf_list))
        elif cmd == "step":
            st_list, rw_list, tm_list, tr_list, inf_list = [], [], [], [], []
            for env, a in zip(envs, payload):
                st, rw, tm, tr, inf = env.step(a)
                st_list.append(st); rw_list.append(rw); tm_list.append(tm); tr_list.append(tr); inf_list.append(inf)
            conn.send((
                np.stack(st_list, axis=0),
                np.array(rw_list, dtype=np.float32),
                np.array(tm_list, dtype=bool),
                np.array(tr_list, dtype=bool),
                inf_list,
            ))
        elif cmd == "close":
            conn.close()
            break


class ZeroLeakageEnvPool:
    """Spawn-safe multi-process pool of `ZeroLeakageManipulationEnv` instances for v2.3 evaluation."""

    def __init__(self, task: str, n_envs: int = 16, n_workers: int = 8, horizon: int = ZERO_LEAK_HORIZON, sensor_noise: bool = True, seed: int = 0) -> None:
        self.task = task
        self.n_envs = int(n_envs)
        self.horizon = int(horizon)
        ctx = mp.get_context("spawn")
        nw = min(int(n_workers), self.n_envs)
        base_k, rem = divmod(self.n_envs, nw)
        self._conns, self._procs, self._slices = [], [], []
        off = 0
        for wi in range(nw):
            cnt = base_k + (1 if wi < rem else 0)
            p_conn, c_conn = ctx.Pipe()
            proc = ctx.Process(
                target=_zl_mp_worker,
                args=(c_conn, task, cnt, self.horizon, sensor_noise, seed + 10007 * wi),
                daemon=True,
            )
            proc.start()
            c_conn.close()
            self._conns.append(p_conn)
            self._procs.append(proc)
            self._slices.append((off, off + cnt))
            off += cnt

    def reset(self, specs: list[TaskSpec]):
        for conn, (s0, s1) in zip(self._conns, self._slices):
            conn.send(("reset", specs[s0:s1]))
        st_p, inf_all = [], []
        for conn in self._conns:
            st, infs = conn.recv()
            st_p.append(st)
            inf_all.extend(infs)
        return np.concatenate(st_p, axis=0), inf_all

    def step(self, actions: np.ndarray):
        acts = np.asarray(actions, dtype=np.float32)
        for conn, (s0, s1) in zip(self._conns, self._slices):
            conn.send(("step", acts[s0:s1]))
        st_p, rw_p, tm_p, tr_p, inf_all = [], [], [], [], []
        for conn in self._conns:
            st, rw, tm, tr, infs = conn.recv()
            st_p.append(st); rw_p.append(rw); tm_p.append(tm); tr_p.append(tr); inf_all.extend(infs)
        return (
            np.concatenate(st_p, axis=0),
            np.concatenate(rw_p, axis=0),
            np.concatenate(tm_p, axis=0),
            np.concatenate(tr_p, axis=0),
            inf_all,
        )

    def close(self) -> None:
        for conn in self._conns:
            try:
                conn.send(("close", None))
                conn.close()
            except Exception:
                pass
        for proc in self._procs:
            proc.join(timeout=2.0)
            if proc.is_alive():
                proc.terminate()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


def _verify_zero_t0_leakage_and_penetration(
    task: str,
    specs_true: list[TaskSpec],
    pool: ZeroLeakageEnvPool,
) -> dict[str, float]:
    """Assert zero initial MuJoCo penetration AND zero `t=0` EE-pose leakage of `ax_true` or `az_true`."""
    # 1. Check zero initial penetration across distinct object specs
    env_chk = ZeroLeakageManipulationEnv(task, sensor_noise=False)
    seen_geos = set()
    for sp in specs_true:
        key = tuple(round(float(v), 5) for v in sp.geo[:3])
        if key in seen_geos:
            continue
        seen_geos.add(key)
        env_chk.reset(sp)
        d, m = env_chk.session.data, env_chk.session.model
        for ci in range(int(d.ncon)):
            c = d.contact[ci]
            if float(c.dist) < -2.0e-4:
                raise AssertionError(f"Initial penetration in {task}: dist={c.dist*1000:.2f}mm (geo={sp.geo[:3]})")

    # 2. Measure actual t=0 linear decoder baseline on noisy obs[0][:, 0:3] across ALL episodes
    n_tot, n_envs = len(specs_true), pool.n_envs
    obs0_all = np.zeros((n_tot, STATE_DIM), dtype=np.float64)
    raw0_all = np.zeros((n_tot, STATE_DIM), dtype=np.float64)
    for start in range(0, n_tot, n_envs):
        end = min(start + n_envs, n_tot)
        ch = specs_true[start:end]
        B = len(ch)
        obs0, infs = pool.reset(ch + [ch[-1]] * (n_envs - B))
        obs0_all[start:end] = obs0[:B]
        for i in range(B):
            raw0_all[start + i] = infs[i]["raw_state"]

    # Raw initial EE X and Z MUST be strictly constant across all distinct YCB objects!
    raw_x_ptp = float(np.ptp(raw0_all[:, 0]))
    raw_z_ptp = float(np.ptp(raw0_all[:, 2]))
    assert raw_x_ptp < 1e-9, f"P0-1 leak: raw ee_x0 varies across objects (ptp={raw_x_ptp})"
    assert raw_z_ptp < 1e-9, f"P0-1 leak: raw ee_z0 varies across objects (ptp={raw_z_ptp})"

    ax_true_mm = np.array([float(sp.geo[0]) * 1000.0 for sp in specs_true], dtype=np.float64)
    az_true_mm = np.array([float(sp.geo[2]) * 1000.0 for sp in specs_true], dtype=np.float64)

    def _ols_r2_mae(X_in: np.ndarray, y: np.ndarray) -> tuple[float, float]:
        X_aug = np.column_stack([np.ones(len(y)), X_in])
        coef, *_ = np.linalg.lstsq(X_aug, y, rcond=None)
        pred = X_aug @ coef
        ss_res = float(np.sum((y - pred) ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        return 1.0 - ss_res / max(ss_tot, 1e-9), float(np.mean(np.abs(y - pred)))

    # 1. Initial EE-pose leakage audit (obs0[:, 0:3] -> ax_true_mm)
    r2_ee_ax, mae_ee_ax = _ols_r2_mae(obs0_all[:, 0:3], ax_true_mm)
    # 2. Disclosed shared tabletop object-center-height channel audit (obs0[:, 8] -> az_true / ax_true)
    r2_objz_az, mae_objz_az = _ols_r2_mae(obs0_all[:, 8:9], az_true_mm)
    r2_objz_ax, mae_objz_ax = _ols_r2_mae(obs0_all[:, 8:9], ax_true_mm)
    return {
        "ee_x_fixed_mm": round(ZERO_LEAK_EE_START[task][0] * 1000.0, 2),
        "ee_z_fixed_mm": round(ZERO_LEAK_EE_START[task][1] * 1000.0, 2),
        "raw_ee_x0_ptp_mm": round(raw_x_ptp * 1000.0, 6),
        "raw_ee_z0_ptp_mm": round(raw_z_ptp * 1000.0, 6),
        "ax_true_mad_mm": round(float(np.mean(np.abs(ax_true_mm - ax_true_mm.mean()))), 3),
        "t0_ee_ols_decoder_mae_mm": round(mae_ee_ax, 3),
        "t0_ee_ols_decoder_r2": round(r2_ee_ax, 4),
        "disclosed_t0_objz_to_az_r2": round(r2_objz_az, 4),
        "disclosed_t0_objz_to_az_mae_mm": round(mae_objz_az, 3),
        "disclosed_t0_objz_to_ax_r2": round(r2_objz_ax, 4),
        "disclosed_t0_objz_to_ax_mae_mm": round(mae_objz_ax, 3),
    }


def _guarded_approach_action(task: str, _ee_vx: float = 0.0) -> np.ndarray:
    """Strictly causal constant guarded approach action damped by inner 200 Hz impedance (zero geometry/physics access)."""
    v_tgt = GUARDED_APPROACH_V_TGT[task]
    if task == "fragile_cup":
        a0 = -0.45 + v_tgt
    elif task == "eccentric_box":
        a0 = -0.45 + (10.0 / 10.5) * v_tgt
    else:
        a0 = -0.35 + (8.5 / 11.0) * v_tgt
    return np.array([float(np.clip(a0, -1.0, 1.0)), 0.0, 0.0], dtype=np.float32)


def _eval_with_perceived_geo(
    task: str,
    pool: ZeroLeakageEnvPool,
    specs_true: list[TaskSpec],
    geo_perceived: list[np.ndarray],
    obj_names: list[str],
    policy: torch.nn.Module,
    device: torch.device,
    *,
    mode: str,
    world_model: NuxelGeoWorldModel | None = None,
    id_steps: tuple[int, ...] = (4, 8, 12, 16, 20),
    grad_steps: int = 16,
) -> dict:
    """Run Fixed-EE-Standoff MuJoCo (zero initial EE-pose leakage + causal guarded touch-off + 30-step manipulation).

    Perceived-geometry pipelines receive ONLY `geo_perceived` (no GT half-extents); the Fixed-GT reference
    receives GT geometry, and oil-patch location/radius `(x_oil, r_oil)` is provided by the task specification.
    """
    n_tot = len(specs_true)
    n_envs = pool.n_envs
    H = pool.horizon
    mu0_np, _ = task_physics_prior(task)
    mask_np = active_phys_mask(task)

    successes = np.zeros(n_tot, dtype=bool)
    crushed = np.zeros(n_tot, dtype=bool)
    goal_errs = np.zeros(n_tot, dtype=np.float64)
    yaw_errs = np.zeros(n_tot, dtype=np.float64)
    phi_est_all = np.zeros((n_tot, PHYS_DIM), dtype=np.float64)
    phi_true_all = np.stack([sp.phys_true for sp in specs_true], axis=0).astype(np.float64)
    ax_err_init_mm = np.zeros(n_tot, dtype=np.float64)
    ax_err_final_mm = np.zeros(n_tot, dtype=np.float64)
    episodes_log: list[dict] = []

    policy.eval()
    if world_model is not None:
        world_model.eval()

    for start in range(0, n_tot, n_envs):
        end = min(start + n_envs, n_tot)
        chunk = specs_true[start:end]
        g_chunk = geo_perceived[start:end]
        B = len(chunk)
        pad = n_envs - B
        batch_specs = chunk + [chunk[-1]] * pad
        batch_geos = g_chunk + [g_chunk[-1]] * pad

        obs, _ = pool.reset(batch_specs)
        geo_vis = torch.tensor(np.stack(batch_geos), device=device, dtype=torch.float32)
        geo_cur = geo_vis.clone()
        gol_t = torch.tensor(np.stack([sp.goal for sp in batch_specs]), device=device, dtype=torch.float32)
        saf_t = torch.tensor(np.stack([sp.safety_prior for sp in batch_specs]), device=device, dtype=torch.float32)
        phi_cur = torch.tensor(mu0_np, device=device, dtype=torch.float32).unsqueeze(0).expand(n_envs, -1).clone()

        s_hist = np.zeros((n_envs, H + 1, STATE_DIM), dtype=np.float32)
        a_hist = np.zeros((n_envs, H, ACT_DIM), dtype=np.float32)
        f_hist = np.zeros((n_envs, H), dtype=np.float32)
        contacted = np.zeros(n_envs, dtype=bool)
        touch_step = np.full(n_envs, -1, dtype=np.int32)
        post_steps = np.zeros(n_envs, dtype=np.int32)
        approach_peak_f = np.zeros(n_envs, dtype=np.float64)
        alpha_g_last = np.zeros(n_envs, dtype=np.float64)
        alpha_p_last = np.zeros(n_envs, dtype=np.float64)
        final_infos: list[dict | None] = [None] * n_envs
        final_phi_snap = np.zeros((n_envs, PHYS_DIM), dtype=np.float64)
        final_geo_snap = np.zeros((n_envs, GEO_DIM), dtype=np.float64)
        s_hist[:, 0] = obs

        for t in range(H):
            # Trigger online ID strictly on post-contact manipulation ticks (identical length per group!)
            if world_model is not None and mode != "blind":
                by_k: dict[int, list[int]] = {}
                for i in range(n_envs):
                    if contacted[i] and final_infos[i] is None:
                        k_post = int(post_steps[i])
                        if k_post in id_steps:
                            by_k.setdefault(k_post, []).append(i)
                for k_post, idxs in by_k.items():
                    # Include touch step itself so trajectory covers full contact window of length k_post
                    s_batch = np.stack([s_hist[i, touch_step[i] + 1 : t + 1] for i in idxs], axis=0)
                    a_batch = np.stack([a_hist[i, touch_step[i] + 1 : t] for i in idxs], axis=0)
                    f_batch = np.stack([f_hist[i, touch_step[i] + 1 : t] for i in idxs], axis=0)
                    idx_t = torch.tensor(idxs, device=device, dtype=torch.long)
                    s_ht = torch.tensor(s_batch, device=device, dtype=torch.float32)
                    a_ht = torch.tensor(a_batch, device=device, dtype=torch.float32)
                    f_ht = torch.tensor(f_batch, device=device, dtype=torch.float32)
                    if mode == "online_grad_id":
                        phi_new = infer_physics_online_grad(
                            world_model, task, s_ht, a_ht, f_ht, geo_cur[idx_t],
                            phi_init=phi_cur[idx_t], n_steps=grad_steps, lr=0.12,
                        )
                        phi_cur[idx_t] = phi_new
                    elif mode == "phys_huber_id":
                        phi_new, geo_new, diag = infer_joint_geo_phys_online_grad(
                            world_model, task, s_ht, a_ht, f_ht, geo_vis[idx_t],
                            phi_init=phi_cur[idx_t], geo_init=geo_cur[idx_t],
                            phys_steps=grad_steps, w_force=0.30, optimize_geo=False,
                            use_trust_gate=True, return_diagnostics=True,
                        )
                        phi_cur[idx_t] = phi_new
                        geo_cur[idx_t] = geo_new
                        ag_np = diag["alpha_geo"].cpu().numpy()
                        ap_np = diag["alpha_phi"].cpu().numpy()
                        for j_loc, i_env in enumerate(idxs):
                            alpha_g_last[i_env] = float(ag_np[j_loc])
                            alpha_p_last[i_env] = float(ap_np[j_loc])
                    elif mode == "joint_geo_phys_id":
                        phi_new, geo_new, diag = infer_joint_geo_phys_online_grad(
                            world_model, task, s_ht, a_ht, f_ht, geo_vis[idx_t],
                            phi_init=phi_cur[idx_t], geo_init=geo_cur[idx_t],
                            geo_steps=10, phys_steps=grad_steps, w_force=0.30, optimize_geo=True,
                            use_trust_gate=True, return_diagnostics=True,
                        )
                        phi_cur[idx_t] = phi_new
                        geo_cur[idx_t] = geo_new
                        ag_np = diag["alpha_geo"].cpu().numpy()
                        ap_np = diag["alpha_phi"].cpu().numpy()
                        for j_loc, i_env in enumerate(idxs):
                            alpha_g_last[i_env] = float(ag_np[j_loc])
                            alpha_p_last[i_env] = float(ap_np[j_loc])
                    else:
                        raise ValueError(f"Unknown perceived-geo eval mode: {mode!r}")

            with torch.no_grad():
                s_t = torch.tensor(obs, device=device, dtype=torch.float32)
                pol_act = policy(s_t, gol_t, geo_cur, phi_cur, saf_t).cpu().numpy()
            act = np.zeros((n_envs, ACT_DIM), dtype=np.float32)
            for i in range(n_envs):
                if not contacted[i]:
                    act[i] = _guarded_approach_action(task, float(obs[i, 3]))
                else:
                    act[i] = pol_act[i]

            nxt, _rew, _term, _trunc, infos = pool.step(act)
            s_hist[:, t + 1] = nxt
            a_hist[:, t] = act
            for i in range(n_envs):
                f_meas = float(infos[i]["measured_force_n"])
                f_hist[i, t] = f_meas
                if not contacted[i]:
                    approach_peak_f[i] = max(approach_peak_f[i], float(infos[i]["ee_contact_force_n"]))
                    if f_meas >= CONTACT_TOUCH_THRESH_N or (t + 1) >= MAX_APPROACH_TICKS:
                        contacted[i] = True
                        touch_step[i] = t
                else:
                    post_steps[i] += 1
                    if post_steps[i] == MANIP_HORIZON and final_infos[i] is None:
                        final_infos[i] = infos[i]
                        final_phi_snap[i] = phi_cur[i].cpu().numpy()
                        final_geo_snap[i] = geo_cur[i].cpu().numpy()
            obs = nxt
            if all(final_infos[i] is not None for i in range(B)):
                break

        for i in range(B):
            if final_infos[i] is None:
                final_infos[i] = infos[i]
                final_phi_snap[i] = phi_cur[i].cpu().numpy()
                final_geo_snap[i] = geo_cur[i].cpu().numpy()

        param_names = ["mass_kg", "friction_dry", "com_dx", "com_dy", "com_dz", "mu_oil", "joint_damping", "joint_stiction"]
        active_idxs = [j for j in range(PHYS_DIM) if mask_np[j] > 0.5]
        phi_est_all[start:end] = final_phi_snap[:B]
        for i in range(B):
            ep_idx = start + i
            inf = final_infos[i]
            assert inf is not None
            successes[ep_idx] = bool(inf["success"])
            crushed[ep_idx] = bool(inf["crushed"])
            goal_errs[ep_idx] = float(inf["goal_err_m"])
            yaw_errs[ep_idx] = float(inf["yaw_deg"])
            ax_t = float(chunk[i].geo[0]) * 1000.0
            ax_0 = float(g_chunk[i][0]) * 1000.0
            ax_1 = float(final_geo_snap[i][0]) * 1000.0
            ax_err_init_mm[ep_idx] = abs(ax_0 - ax_t)
            ax_err_final_mm[ep_idx] = abs(ax_1 - ax_t)
            episodes_log.append({
                "ep_idx": int(ep_idx),
                "obj": str(obj_names[ep_idx]),
                "phys_seed": int(chunk[i].seed),
                "success": bool(inf["success"]),
                "crushed": bool(inf["crushed"]),
                "goal_err_mm": float(inf["goal_err_m"]) * 1000.0,
                "yaw_deg": float(inf["yaw_deg"]),
                "ax_true_mm": float(ax_t),
                "ax_init_mm": float(ax_0),
                "ax_final_mm": float(ax_1),
                "phi_true": {param_names[j]: float(chunk[i].phys_true[j]) for j in active_idxs},
                "phi_est": {param_names[j]: float(final_phi_snap[i, j]) for j in active_idxs},
                "touch_step": int(touch_step[i]),
                "approach_peak_force_n": round(float(approach_peak_f[i]), 3),
                "alpha_geo_last": round(float(alpha_g_last[i]), 4),
                "alpha_phi_last": round(float(alpha_p_last[i]), 4),
            })

    param_names = ["mass_kg", "friction_dry", "com_dx", "com_dy", "com_dz", "mu_oil", "joint_damping", "joint_stiction"]
    prior_mae, est_mae = {}, {}
    for j, nm in enumerate(param_names):
        if mask_np[j] > 0.5:
            prior_mae[nm] = round(float(np.mean(np.abs(phi_true_all[:, j] - mu0_np[j]))), 4)
            est_mae[nm] = round(float(np.mean(np.abs(phi_true_all[:, j] - phi_est_all[:, j]))), 4)

    ax_i = float(np.mean(ax_err_init_mm))
    ax_f = float(np.mean(ax_err_final_mm))
    ax_red = ((ax_i - ax_f) / ax_i * 100.0) if ax_i > 1e-6 else 0.0
    n_succ = int(np.sum(successes))
    n_crush = int(np.sum(crushed))
    return {
        "n_episodes": int(n_tot),
        "n_success": n_succ,
        "n_crushed": n_crush,
        "success_rate": float(n_succ / n_tot),
        "crush_rate": float(n_crush / n_tot),
        "mean_goal_err_mm": float(np.mean(goal_errs) * 1000.0),
        "mean_yaw_deg": float(np.mean(yaw_errs)),
        "ax_err_init_mm": float(ax_i),
        "ax_err_final_mm": float(ax_f),
        "ax_err_reduction_pct": round(ax_red, 2),
        "prior_param_mae": prior_mae,
        "inferred_param_mae": est_mae,
        "episodes": episodes_log,
    }


def _run_no_contact_id_control(
    task: str,
    pool: ZeroLeakageEnvPool,
    specs_true: list[TaskSpec],
    geo_perceived: list[np.ndarray],
    obj_names: list[str],
    world_model: NuxelGeoWorldModel,
    device: torch.device,
    n_retract_steps: int = 4,
) -> dict:
    """Explicit no-contact control (Astra P0-1/P1-6): retract EE away from object so F_ee == 0, then run Joint-ID."""
    n_tot, n_envs = len(specs_true), pool.n_envs
    retract_a = np.tile(np.array([[-1.0, 0.0, 0.0]], dtype=np.float32), (n_envs, 1))
    max_ee_f = 0.0
    ax_init_err, ax_final_err, abs_delta_ax, alpha_g_vals = [], [], [], []
    nc_episodes: list[dict] = []
    world_model.eval()
    for start in range(0, n_tot, n_envs):
        end = min(start + n_envs, n_tot)
        ch = specs_true[start:end]
        g_ch = geo_perceived[start:end]
        B = len(ch)
        pad = n_envs - B
        obs, _ = pool.reset(ch + [ch[-1]] * pad)
        s_h = np.zeros((n_envs, n_retract_steps + 1, STATE_DIM), dtype=np.float32)
        a_h = np.zeros((n_envs, n_retract_steps, ACT_DIM), dtype=np.float32)
        f_h = np.zeros((n_envs, n_retract_steps), dtype=np.float32)
        s_h[:, 0] = obs
        for t in range(n_retract_steps):
            nxt, _, _, _, infs = pool.step(retract_a)
            s_h[:, t + 1] = nxt
            a_h[:, t] = retract_a
            for i in range(B):
                max_ee_f = max(max_ee_f, float(infs[i]["ee_contact_force_n"]))
                f_h[i, t] = float(infs[i]["measured_force_n"])
        geo_vis = torch.tensor(np.stack(g_ch), device=device, dtype=torch.float32)
        _, geo_out, diag = infer_joint_geo_phys_online_grad(
            world_model, task,
            torch.tensor(s_h[:B], device=device, dtype=torch.float32),
            torch.tensor(a_h[:B], device=device, dtype=torch.float32),
            torch.tensor(f_h[:B], device=device, dtype=torch.float32),
            geo_vis,
            geo_steps=10, phys_steps=16, w_force=0.30, optimize_geo=True,
            use_trust_gate=True, return_diagnostics=True,
        )
        g_out_np = geo_out.cpu().numpy()
        ag_np = diag["alpha_geo"].cpu().numpy()
        for i in range(B):
            ep_idx = start + i
            ax_t = float(ch[i].geo[0]) * 1000.0
            ax_0 = float(g_ch[i][0]) * 1000.0
            ax_1 = float(g_out_np[i, 0]) * 1000.0
            ax_init_err.append(abs(ax_0 - ax_t))
            ax_final_err.append(abs(ax_1 - ax_t))
            abs_delta_ax.append(abs(ax_1 - ax_0))
            alpha_g_vals.append(float(ag_np[i]))
            nc_episodes.append({
                "ep_idx": int(ep_idx),
                "obj": str(obj_names[ep_idx]),
                "ax_true_mm": float(ax_t),
                "ax_init_mm": float(ax_0),
                "ax_final_mm": float(ax_1),
                "alpha_geo": float(ag_np[i]),
            })
    assert max_ee_f < 1e-6, f"No-contact control had unexpected EE contact: {max_ee_f:.4f} N"
    return {
        "no_contact_max_ee_force_n": round(float(max_ee_f), 6),
        "no_contact_ax_err_init_mm": float(np.mean(ax_init_err)),
        "no_contact_ax_err_final_mm": float(np.mean(ax_final_err)),
        "no_contact_mean_abs_delta_ax_mm": float(np.mean(abs_delta_ax)),
        "no_contact_mean_alpha_geo": float(np.mean(alpha_g_vals)),
        "no_contact_episodes": nc_episodes,
    }


def _paired_comparison(eps_a: list[dict], eps_b: list[dict]) -> dict:
    """Compute exact episode-level paired contingency and per-object clustered win deltas (A minus B)."""
    assert len(eps_a) == len(eps_b)
    both_win = sum(1 for a, b in zip(eps_a, eps_b) if a["success"] and b["success"])
    a_only = sum(1 for a, b in zip(eps_a, eps_b) if a["success"] and not b["success"])
    b_only = sum(1 for a, b in zip(eps_a, eps_b) if (not a["success"]) and b["success"])
    both_lose = sum(1 for a, b in zip(eps_a, eps_b) if (not a["success"]) and (not b["success"]))
    by_obj: dict[str, dict[str, int]] = {}
    for a, b in zip(eps_a, eps_b):
        obj = a["obj"]
        if obj not in by_obj:
            by_obj[obj] = {"n": 0, "a_wins": 0, "b_wins": 0}
        by_obj[obj]["n"] += 1
        by_obj[obj]["a_wins"] += int(a["success"])
        by_obj[obj]["b_wins"] += int(b["success"])
    return {
        "both_win": both_win,
        "a_only_win": a_only,
        "b_only_win": b_only,
        "both_lose": both_lose,
        "net_gain_episodes": a_only - b_only,
        "by_object": by_obj,
    }


def main():
    global YCB_MESHES_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--ycb_dir", default=str(YCB_MESHES_DIR))
    args = ap.parse_args()
    YCB_MESHES_DIR = Path(args.ycb_dir)

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Step 4] Fixed-EE-Standoff Real-to-Nuxel -> MuJoCo 4.1 -> Nuxel-GeoWM | device={device}")

    from experiments._provenance import collect_provenance

    tasks = ("fragile_cup", "eccentric_box", "oil_patch_slide")
    extra_files = {f"checkpoints/{t}_seed2026.pt": CKPT_DIR / f"{t}_seed2026.pt" for t in tasks}
    extra_files["nuxel/online_id.py"] = ROOT / "nuxel/online_id.py"
    all_results = {
        "provenance": collect_provenance(ROOT, Path(__file__), extra_files=extra_files),
        "protocol": {
            "zero_initial_ee_pose_leakage": True,
            "causal_guarded_tactile_approach": True,
            "inner_impedance_hz": 200,
            "guarded_approach_v_tgt_mps": dict(GUARDED_APPROACH_V_TGT),
            "contact_touch_thresh_n": CONTACT_TOUCH_THRESH_N,
            "max_approach_ticks": MAX_APPROACH_TICKS,
            "manip_horizon": MANIP_HORIZON,
            "ee_start_fixed_m": {k: list(v) for k, v in ZERO_LEAK_EE_START.items()},
            "matched_w_force": 0.30,
            "disclosed_shared_channels": [
                "obs[6:9] tabletop 3D object center pose from frozen v2.2 state interface (obs[8] ~= az_true; shared identically by all 10 pipelines)",
                "post-touch-off EE proprioception obs[t_touch][0] after causal tactile contact f_meas >= 0.25 N (shared identically by all 10 pipelines)",
            ],
        },
        "tasks": {},
        "summary": {},
        "paired_analysis": {},
    }

    for task in tasks:
        ckpt_path = CKPT_DIR / f"{task}_seed2026.pt"
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)

        wm_geo = NuxelGeoWorldModel(variant="nuxel_geowm", hidden_dim=256).to(device)
        pol_geo = BPTTPolicy(use_physics=True, hidden_dim=192).to(device)
        wm_geo.load_state_dict(ckpt["wm_geo"])
        pol_geo.load_state_dict(ckpt["pol_geo"])

        wm_mlp = NuxelGeoWorldModel(variant="mlp_phys", hidden_dim=256).to(device)
        pol_mlp = BPTTPolicy(use_physics=True, hidden_dim=192).to(device)
        wm_mlp.load_state_dict(ckpt["wm_mlp"])
        pol_mlp.load_state_dict(ckpt["pol_mlp"])

        pol_blind = BPTTPolicy(use_physics=False, hidden_dim=192).to(device)
        pol_blind.load_state_dict(ckpt["pol_blind"])

        n_per_obj = 12
        specs_true, geo_r2n, geo_obb, scan_recs = _build_ycb_eval_episodes(task, n_per_obj=n_per_obj, seed=2026)
        obj_names = [sr["obj"] for sr in scan_recs for _ in range(n_per_obj)]
        geo_gt = [sp.geo.copy() for sp in specs_true]
        id_steps = (5, 9, 13, 17, 21) if task == "oil_patch_slide" else (4, 8, 12, 16, 20)

        with ZeroLeakageEnvPool(task, n_envs=16, n_workers=8, horizon=ZERO_LEAK_HORIZON) as pool:
            leak_audit = _verify_zero_t0_leakage_and_penetration(task, specs_true, pool)
            nc_audit = _run_no_contact_id_control(task, pool, specs_true, geo_r2n, obj_names, wm_geo, device)
            leak_audit.update(nc_audit)
            print(
                f"\n--- Task: {task} ({len(specs_true)} paired episodes across {len(scan_recs)} YCB meshes; "
                f"zero-penetration PASS | t0-leak R2={leak_audit['t0_ee_ols_decoder_r2']:.4f}, "
                f"t0-decoder MAE={leak_audit['t0_ee_ols_decoder_mae_mm']:.2f}mm vs ax MAD={leak_audit['ax_true_mad_mm']:.2f}mm | "
                f"no-contact ax: {leak_audit['no_contact_ax_err_init_mm']:.2f}->{leak_audit['no_contact_ax_err_final_mm']:.2f}mm, "
                f"|d_ax|={leak_audit['no_contact_mean_abs_delta_ax_mm']:.2f}mm) ---"
            )
            for sr in scan_recs:
                print(f"  YCB {sr['obj']:20s}: GT={sr['gt_half_ext_mm']}mm | R2N={sr['r2n_half_ext_mm']}mm (err={sr['r2n_dim_mae_mm']}mm, cav={sr['r2n_has_cavity']}) | OBB_err={sr['obb_dim_mae_mm']}mm")

            r_blind = _eval_with_perceived_geo(task, pool, specs_true, geo_obb, obj_names, pol_blind, device, mode="blind")
            r_geo_prior_obb = _eval_with_perceived_geo(
                task, pool, specs_true, geo_obb, obj_names, pol_geo, device, mode="blind",
            )
            r_geo_leg_obb = _eval_with_perceived_geo(
                task, pool, specs_true, geo_obb, obj_names, pol_geo, device,
                mode="online_grad_id", world_model=wm_geo, id_steps=id_steps,
            )
            r_geo_leg_r2n = _eval_with_perceived_geo(
                task, pool, specs_true, geo_r2n, obj_names, pol_geo, device,
                mode="online_grad_id", world_model=wm_geo, id_steps=id_steps,
            )
            r_mlp_joint_r2n = _eval_with_perceived_geo(
                task, pool, specs_true, geo_r2n, obj_names, pol_mlp, device,
                mode="joint_geo_phys_id", world_model=wm_mlp, id_steps=id_steps,
            )
            r_geo_prior_r2n = _eval_with_perceived_geo(
                task, pool, specs_true, geo_r2n, obj_names, pol_geo, device, mode="blind",
            )
            r_geo_phys_r2n = _eval_with_perceived_geo(
                task, pool, specs_true, geo_r2n, obj_names, pol_geo, device,
                mode="phys_huber_id", world_model=wm_geo, id_steps=id_steps,
            )
            r_geo_joint_obb = _eval_with_perceived_geo(
                task, pool, specs_true, geo_obb, obj_names, pol_geo, device,
                mode="joint_geo_phys_id", world_model=wm_geo, id_steps=id_steps,
            )
            r_geo_joint_r2n = _eval_with_perceived_geo(
                task, pool, specs_true, geo_r2n, obj_names, pol_geo, device,
                mode="joint_geo_phys_id", world_model=wm_geo, id_steps=id_steps,
            )
            # True Fixed-GT Geometry Reference (optimize_geo=False -> ax_err strictly 0.00 -> 0.00 mm!)
            r_geo_gt_fixed = _eval_with_perceived_geo(
                task, pool, specs_true, geo_gt, obj_names, pol_geo, device,
                mode="phys_huber_id", world_model=wm_geo, id_steps=id_steps,
            )

        task_out = {
            "scan_records": scan_recs,
            "zero_leakage_audit": leak_audit,
            "Blind_WM_OBB": r_blind,
            "GeoWM_PriorOnly_OBB": r_geo_prior_obb,
            "GeoWM_LegacyGradID_OBB": r_geo_leg_obb,
            "GeoWM_LegacyGradID_Real2Nuxel": r_geo_leg_r2n,
            "MLP_WM_JointGradID_Real2Nuxel": r_mlp_joint_r2n,
            "GeoWM_PriorOnly_Real2Nuxel": r_geo_prior_r2n,
            "GeoWM_PhysOnlyHuberID_Real2Nuxel": r_geo_phys_r2n,
            "GeoWM_JointGradID_OBB": r_geo_joint_obb,
            "GeoWM_JointGradID_Real2Nuxel": r_geo_joint_r2n,
            "GeoWM_PhysID_GT_Fixed_Reference": r_geo_gt_fixed,
        }
        all_results["tasks"][task] = task_out
        print(
            f"  [Fixed-EE-Standoff Real-YCB] Blind(OBB)={r_blind['success_rate']*100:5.1f}% | "
            f"OldGrad(R2N)={r_geo_leg_r2n['success_rate']*100:5.1f}% | "
            f"MLP+Joint(R2N)={r_mlp_joint_r2n['success_rate']*100:5.1f}%(cr={r_mlp_joint_r2n['crush_rate']*100:4.1f}%) | "
            f"Prior(R2N)={r_geo_prior_r2n['success_rate']*100:5.1f}% | "
            f"PhysHub(R2N)={r_geo_phys_r2n['success_rate']*100:5.1f}% | "
            f"Joint(OBB)={r_geo_joint_obb['success_rate']*100:5.1f}% | "
            f"Joint(R2N)={r_geo_joint_r2n['success_rate']*100:5.1f}%(ax:{r_geo_joint_r2n['ax_err_init_mm']:.2f}->{r_geo_joint_r2n['ax_err_final_mm']:.2f}mm) | "
            f"FixedGT={r_geo_gt_fixed['success_rate']*100:5.1f}%"
        )
        print(f"    -> Real2Nuxel JointGradID Param MAE: prior={r_geo_joint_r2n['prior_param_mae']} -> est={r_geo_joint_r2n['inferred_param_mae']}")

    keys = [
        "Blind_WM_OBB",
        "GeoWM_PriorOnly_OBB",
        "GeoWM_LegacyGradID_OBB",
        "GeoWM_LegacyGradID_Real2Nuxel",
        "MLP_WM_JointGradID_Real2Nuxel",
        "GeoWM_PriorOnly_Real2Nuxel",
        "GeoWM_PhysOnlyHuberID_Real2Nuxel",
        "GeoWM_JointGradID_OBB",
        "GeoWM_JointGradID_Real2Nuxel",
        "GeoWM_PhysID_GT_Fixed_Reference",
    ]
    for k in keys:
        # Compute exact unrounded macro & weighted percentages directly from integer counts (P2-1!)
        exact_rates = [all_results["tasks"][t][k]["n_success"] / all_results["tasks"][t][k]["n_episodes"] for t in tasks]
        tot_succ = sum(all_results["tasks"][t][k]["n_success"] for t in tasks)
        tot_ep = sum(all_results["tasks"][t][k]["n_episodes"] for t in tasks)
        exact_crushes = [all_results["tasks"][t][k]["n_crushed"] / all_results["tasks"][t][k]["n_episodes"] for t in tasks]
        cup_cr = all_results["tasks"]["fragile_cup"][k]["n_crushed"] / all_results["tasks"]["fragile_cup"][k]["n_episodes"]
        all_results["summary"][k] = {
            "total_success": int(tot_succ),
            "total_episodes": int(tot_ep),
            "mean_success_pct": round(float(np.mean(exact_rates)) * 100.0, 2),
            "weighted_success_pct": round(float(tot_succ / tot_ep) * 100.0, 2),
            "mean_goal_err_mm": round(float(np.mean([all_results["tasks"][t][k]["mean_goal_err_mm"] for t in tasks])), 2),
            "mean_crush_pct": round(float(np.mean(exact_crushes)) * 100.0, 2),
            "cup_crush_pct": round(float(cup_cr) * 100.0, 2),
            "mean_ax_err_init_mm": round(float(np.mean([all_results["tasks"][t][k]["ax_err_init_mm"] for t in tasks])), 2),
            "mean_ax_err_final_mm": round(float(np.mean([all_results["tasks"][t][k]["ax_err_final_mm"] for t in tasks])), 2),
        }

    # Paired episode-level and object-clustered comparisons (P1-5)
    for cmp_key in (
        "GeoWM_LegacyGradID_Real2Nuxel",
        "GeoWM_PriorOnly_Real2Nuxel",
        "GeoWM_PhysOnlyHuberID_Real2Nuxel",
        "GeoWM_JointGradID_OBB",
        "MLP_WM_JointGradID_Real2Nuxel",
    ):
        eps_joint_all = [ep for t in tasks for ep in all_results["tasks"][t]["GeoWM_JointGradID_Real2Nuxel"]["episodes"]]
        eps_other_all = [ep for t in tasks for ep in all_results["tasks"][t][cmp_key]["episodes"]]
        all_results["paired_analysis"][f"JointR2N_vs_{cmp_key}"] = {
            "overall": _paired_comparison(eps_joint_all, eps_other_all),
            "per_task": {
                t: _paired_comparison(
                    all_results["tasks"][t]["GeoWM_JointGradID_Real2Nuxel"]["episodes"],
                    all_results["tasks"][t][cmp_key]["episodes"],
                )
                for t in tasks
            },
        }
    all_results["wall_time_s"] = round(time.perf_counter() - t0, 2)

    print("\n=== STEP 4 OVERALL FIXED-EE-STANDOFF YCB-PROXY TRANSFER SUMMARY (3 tasks, 156 paired scenarios) ===")
    for k in keys:
        s = all_results["summary"][k]
        print(
            f"  {k:34s}: {s['total_success']:3d}/{s['total_episodes']} Macro={s['mean_success_pct']:5.2f}% "
            f"(Wtd={s['weighted_success_pct']:5.2f}%) GoalErr={s['mean_goal_err_mm']:5.1f}mm "
            f"CupCr={s['cup_crush_pct']:4.1f}% ax={s['mean_ax_err_init_mm']:4.1f}->{s['mean_ax_err_final_mm']:4.1f}mm"
        )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"Saved -> {OUT_PATH}")


if __name__ == "__main__":
    main()
