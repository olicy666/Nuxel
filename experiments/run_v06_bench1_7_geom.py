"""Physel-3D v0.6 Tier A (Part 2): Large-scale Bench 1-v2 (N=100, incl. 20 non-superquadric
out-of-family meshes + fair signed IO baselines + Auto-LOD unknown-K primary) & Bench 7-v2 (N=100,
50 solid incl. 15 envelope-matched cylinders/bowls + 50 hollow, unified 10-camera conservative
ray-marching sensor + CPU Ray-Carved TSDF non-convex baseline) — Pure CPU (zero GPU)."""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import copy
import json
import math
import os
import time
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
from scipy.spatial import cKDTree

from physel3d.baselines.representations import (
    BlenderCodeRep,
    MeshRep,
    StaticURDFRep,
    VoxelRep,
)
from physel3d.factory import make_hollow_vessel
from physel3d.fitting import FitConfig, fit_physel_body, fit_physel_body_adaptive
from physel3d.primitives import GaussianParam, MaterialBelief, Physel, PhyselBody, quat_normalize, quat_to_rotmat
from physel3d.v06_stats import paired_bootstrap_ci, runtime_metadata, stable_seed, wilson_ci95
from physel3d.world import PhyselWorld


# ==============================================================================
# Shared Fair Geometry Baselines (Closing P0-1, P0-2, P0-16, P1-1)
# ==============================================================================

def _quat_from_axis_angle(axis, deg: float) -> np.ndarray:
    ax = np.asarray(axis, dtype=float)
    ax = ax / max(np.linalg.norm(ax), 1e-12)
    half = 0.5 * math.radians(deg)
    return quat_normalize([math.cos(half), *(ax * math.sin(half))])


class OrientedPointCloudRep:
    """PointCloud with local oriented signed-distance projection (or unoriented N/A IO)."""

    def __init__(self, points: np.ndarray, normals: np.ndarray | None = None, k_neighbors: int = 12):
        self.points = np.asarray(points, dtype=float)
        self.normals = None if normals is None else (
            np.asarray(normals, dtype=float) / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        )
        self.k_neighbors = k_neighbors
        self._tree = cKDTree(self.points)
        self.supports_io = self.normals is not None

    def euclid_dist_and_normal(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pts = np.asarray(pts, dtype=float)
        dists, idxs = self._tree.query(pts, k=1)
        if self.normals is not None:
            norms = self.normals[idxs]
        else:
            norms = np.empty_like(pts)
            k = min(max(3, self.k_neighbors), len(self.points))
            _, nbrs = self._tree.query(pts, k=k)
            for i in range(len(pts)):
                c = self.points[nbrs[i]] - np.mean(self.points[nbrs[i]], axis=0)
                _, _, vh = np.linalg.svd(c, full_matrices=False)
                n = vh[-1]
                norms[i] = n / max(np.linalg.norm(n), 1e-12)
        return np.asarray(dists, dtype=float), norms

    def predict_inside(self, pts: np.ndarray) -> np.ndarray | None:
        if self.normals is None:
            return None
        pts = np.asarray(pts, dtype=float)
        _, idxs = self._tree.query(pts, k=1)
        diff = pts - self.points[idxs]
        return np.sum(diff * self.normals[idxs], axis=1) < 0.0

    def primitive_count(self) -> int:
        return int(len(self.points))

    def byte_size(self) -> int:
        base = int(self.points.astype(np.float32).nbytes)
        return base * (2 if self.normals is not None else 1)


class SurfaceInitGaussianProxyRep:
    """Surface-initialized Gaussian Splat Proxy with calibrated density isosurface + true Euclidean queries."""

    def __init__(
        self,
        surface_points: np.ndarray,
        surface_normals: np.ndarray,
        n_gaussians: int = 1200,
        seed: int = 0,
        density_tau: float = 0.25,
        oriented_io: bool = False,
    ):
        pts = np.asarray(surface_points, dtype=float)
        nrm = np.asarray(surface_normals, dtype=float)
        nrm = nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
        rng = np.random.default_rng(seed)
        count = int(n_gaussians)
        idxs = rng.choice(len(pts), count, replace=len(pts) < count)
        self.positions = pts[idxs].copy()
        self.normals = nrm[idxs].copy()
        self.distinct_support_points = int(len(np.unique(idxs)))
        # Tangent-aligned isotropic scale calibrated to surface spacing
        self.scale_iso = 0.0065 if count >= 1000 else 0.011
        self.density_tau = float(density_tau)
        self.oriented_io = bool(oriented_io)
        self.supports_io = True
        self._tree = cKDTree(self.positions)

    def euclid_dist_and_normal(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pts = np.asarray(pts, dtype=float)
        dists, idxs = self._tree.query(pts, k=1)
        return np.asarray(dists, dtype=float), self.normals[idxs]

    def density(self, pts: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts, dtype=float)
        k = min(24, len(self.positions))
        dists, _ = self._tree.query(pts, k=k)
        if k == 1:
            dists = dists[:, None]
        # Sum of isotropic Gaussian kernels normalized by splat count
        return np.sum(np.exp(-0.5 * (dists / self.scale_iso) ** 2), axis=1) / max(len(self.positions) / 1200.0, 0.25)

    def predict_inside(self, pts: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts, dtype=float)
        if self.oriented_io:
            _, idxs = self._tree.query(pts, k=1)
            return np.sum((pts - self.positions[idxs]) * self.normals[idxs], axis=1) < 0.0
        return self.density(pts) >= self.density_tau

    def primitive_count(self) -> int:
        return int(len(self.positions))

    def byte_size(self) -> int:
        return int(len(self.positions) * 14 * 4)


class SignedRepAdapter:
    """Uniform evaluation wrapper for PhyselBody (exact KKT closest-point Euclidean distance!), MeshRep, VoxelRep."""

    def __init__(self, rep: Any, is_body: bool = False):
        self.rep = rep
        self.is_body = is_body
        self.supports_io = True
        self._surf_pts = None
        self._surf_tree = None
        self._part_clouds: list[tuple[np.ndarray, cKDTree]] = []
        if is_body:
            # Build dense zero-level surface point cloud projected onto |body.sdf| < 1e-5 via true directional Newton (closes P0-R2-1!)
            raw_parts = []
            per_p = max(2048, 4096 // max(1, len(rep.physels)))
            for i, p in enumerate(rep.physels):
                if p.sign >= 0:
                    pts_i = p.sample_surface(per_p, seed=901 + 37 * i)[0]
                    pts_i = self._project_to_zero_level(pts_i, n_iters=6)
                    v_i = pts_i[np.abs(rep.sdf(pts_i)) < 1e-4]
                    if len(v_i) >= 32:
                        self._part_clouds.append((v_i, cKDTree(v_i)))
                        raw_parts.append(v_i)
                    else:
                        raw_parts.append(pts_i)
            surf = np.vstack(raw_parts) if raw_parts else np.zeros((1, 3), dtype=float)
            self._surf_pts = surf
            self._surf_tree = cKDTree(surf)

    def _project_to_zero_level(self, x: np.ndarray, n_iters: int = 5) -> np.ndarray:
        """True directional-derivative Newton projection onto {x : body.sdf(x) == 0}.

        Using the exact directional derivative g_dir = (f(x + h*n) - f(x)) / h guarantees
        quadratic convergence even when ||grad f|| != 1 on highly anisotropic superquadrics.
        """
        out = x.copy()
        h = 1e-5
        for _ in range(n_iters):
            df, nf = self.rep.sdf_and_normal(out)
            nf = nf / np.maximum(np.linalg.norm(nf, axis=1, keepdims=True), 1e-12)
            active = np.abs(df) > 1e-11
            if not np.any(active):
                break
            xa = out[active]
            na = nf[active]
            dfa = df[active]
            df_plus = self.rep.sdf(xa + h * na)
            g_dir = (df_plus - dfa) / h
            # Fall back cleanly to unit slope only where directional derivative is degenerate
            g_safe = np.where(np.abs(g_dir) > 0.15, g_dir, np.where(g_dir >= 0.0, 1.0, -1.0))
            step = np.clip(dfa / g_safe, -0.06, 0.06)
            out[active] = xa - step[:, None] * na
        return out

    def _refine_kkt_from_seed(self, pts: np.ndarray, x_init: np.ndarray, n_iters: int = 20) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized damped Riemannian tangent-plane SQP minimizing 0.5*||x - q||^2 s.t. f(x)=0."""
        x = self._project_to_zero_level(x_init, n_iters=5)
        f_ok0 = np.abs(self.rep.sdf(x)) < 5e-5
        best_d = np.where(f_ok0, np.linalg.norm(pts - x, axis=1), np.inf)
        for _ in range(n_iters):
            _, nx = self.rep.sdf_and_normal(x)
            nx = nx / np.maximum(np.linalg.norm(nx, axis=1, keepdims=True), 1e-12)
            r = pts - x
            # Tangent-plane component of (q - x): vanishes identically at exact KKT closest point!
            t_vec = r - np.sum(r * nx, axis=1, keepdims=True) * nx
            t_norm = np.linalg.norm(t_vec, axis=1)
            need = (t_norm >= 1e-6) & np.isfinite(best_d)
            if not np.any(need):
                break
            improved_any = False
            for alpha in (1.0, 0.5, 0.25, 0.1, 0.03, 0.01):
                if not np.any(need):
                    break
                idxs = np.where(need)[0]
                x_try = self._project_to_zero_level(x[idxs] + alpha * t_vec[idxs], n_iters=4)
                f_ok = np.abs(self.rep.sdf(x_try)) < 2e-5
                d_try = np.linalg.norm(pts[idxs] - x_try, axis=1)
                accept = f_ok & (d_try < best_d[idxs] - 1e-9)
                if np.any(accept):
                    acc_i = idxs[accept]
                    x[acc_i] = x_try[accept]
                    best_d[acc_i] = d_try[accept]
                    need[acc_i] = False
                    improved_any = True
            if not improved_any:
                break
        return best_d, x

    def euclid_dist_and_normal(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pts = np.asarray(pts, dtype=float)
        if len(pts) == 0:
            return np.zeros((0,), dtype=float), np.zeros((0, 3), dtype=float)
        d, n = self.rep.sdf_and_normal(pts)
        n = np.asarray(n, dtype=float)
        n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        if not self.is_body:
            return np.abs(np.asarray(d, dtype=float)), n

        # Exact KKT closest-point Euclidean distance to zero-level surface {x : body.sdf(x) == 0} (closes P0-R2-1!):
        # Multi-seed initialization (global tree + direct Newton footpoint + per-lobe seeds for composites) -> KKT SQP!
        d_tree, idx_tree = self._surf_tree.query(pts, k=1)
        best_d = np.asarray(d_tree, dtype=float).copy()
        seeds = [self._surf_pts[idx_tree], self._project_to_zero_level(pts, n_iters=6)]
        if len(self._part_clouds) > 1:
            for p_arr, p_tree in self._part_clouds:
                _, p_idx = p_tree.query(pts, k=1)
                seeds.append(p_arr[p_idx])

        for x_seed in seeds:
            d_cand, _ = self._refine_kkt_from_seed(pts, x_seed, n_iters=20)
            best_d = np.minimum(best_d, d_cand)

        return best_d, n

    def raw_radial_sdf_abs(self, pts: np.ndarray) -> np.ndarray:
        return np.abs(np.asarray(self.rep.sdf(pts), dtype=float))

    def predict_inside(self, pts: np.ndarray) -> np.ndarray:
        return np.asarray(self.rep.sdf(pts), dtype=float) < 0.0

    def primitive_count(self) -> int:
        if self.is_body:
            return len(self.rep.physels)
        return int(self.rep.primitive_count())

    def byte_size(self) -> int:
        if self.is_body:
            return int(PhyselWorld(bodies=[self.rep]).byte_size())
        return int(self.rep.byte_size())


def _eval_fair_geom(rep: Any, gt_inside_fn, scene: dict) -> dict:
    """Shared Euclidean distance, signed + unsigned normal angle, fair IO (or N/A), and 5mm Euclidean false contact."""
    surf = scene["eval_surface_points"]
    snrm = scene["eval_surface_normals"]
    q_in = scene["eval_interior_points"]
    q_ex = scene["eval_exterior_points"]
    free = scene["eval_free_space_points"]

    dists, pnrm = rep.euclid_dist_and_normal(surf)
    cos = np.clip(np.sum(pnrm * snrm, axis=1), -1.0, 1.0)
    signed_deg = float(np.mean(np.degrees(np.arccos(cos))))
    unsigned_deg = float(np.mean(np.degrees(np.arccos(np.abs(cos)))))
    rmse_mm = float(1000.0 * np.sqrt(np.mean(dists ** 2)))

    free_dists, _ = rep.euclid_dist_and_normal(free)
    false_contact_pct = float(100.0 * np.mean(free_dists < 0.005))

    q_io = np.vstack([q_in, q_ex])
    exp_in = np.asarray(gt_inside_fn(q_io), dtype=bool)
    pred_in = rep.predict_inside(q_io)
    io_pct = None if pred_in is None else float(100.0 * np.mean(np.asarray(pred_in, dtype=bool) == exp_in))

    out = {
        "primitive_count": int(rep.primitive_count()),
        "byte_size": int(rep.byte_size()),
        "inside_outside_acc_pct": io_pct,
        "surface_rmse_mm": rmse_mm,
        "signed_normal_err_deg": signed_deg,
        "unsigned_normal_err_deg": unsigned_deg,
        "false_contact_5mm_pct": false_contact_pct,
    }
    if hasattr(rep, "distinct_support_points"):
        out["distinct_support_points"] = int(rep.distinct_support_points)
    if getattr(rep, "is_body", False):
        raw_d = rep.raw_radial_sdf_abs(surf)
        out["implicit_radial_sdf_rmse_mm"] = float(1000.0 * np.sqrt(np.mean(raw_d ** 2)))
    return out


# ==============================================================================
# Non-Superquadric Out-Of-Family Watertight Mesh Generator (P0-2)
# ==============================================================================

class TrimeshGTBody:
    """Watertight non-superquadric ground-truth body (frustums & chamfered hexagonal prisms)."""

    def __init__(self, mesh, name: str):
        self.mesh = mesh
        self.id = name
        assert bool(mesh.is_watertight), f"Mesh {name} must be watertight!"
        self._rep = MeshRep(mesh)

    def sdf(self, pts: np.ndarray) -> np.ndarray:
        return self._rep.sdf(pts)

    def sdf_and_normal(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self._rep.sdf_and_normal(pts)

    def bounding_sphere(self) -> tuple[np.ndarray, float]:
        center = np.asarray(self.mesh.bounding_box.centroid, dtype=float)
        rad = float(np.max(np.linalg.norm(np.asarray(self.mesh.vertices) - center, axis=1)))
        return center, rad

    def sample_surface(self, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
        import trimesh
        rng = np.random.default_rng(seed)
        # Deterministic sample via trimesh with local seed
        pts, face_idx = trimesh.sample.sample_surface(self.mesh, n, seed=int(rng.integers(0, 2**31 - 1)))
        norms = np.asarray(self.mesh.face_normals[face_idx], dtype=float)
        return np.asarray(pts, dtype=float), norms


def _make_non_superquadric_mesh(rng: np.random.Generator, idx: int):
    import trimesh

    if idx % 2 == 0:
        # Tapered truncated square pyramid (frustum) — flat faces + trapezoidal taper, impossible for 1 superquadric!
        rb = float(rng.uniform(0.065, 0.115))
        rt = rb * float(rng.uniform(0.35, 0.58))
        h = float(rng.uniform(0.09, 0.16))
        verts = np.array([
            [-rb, -rb, 0.0], [rb, -rb, 0.0], [rb, rb, 0.0], [-rb, rb, 0.0],
            [-rt, -rt, h], [rt, -rt, h], [rt, rt, h], [-rt, rt, h],
        ], dtype=float)
        mesh = trimesh.PointCloud(verts).convex_hull
    else:
        # Tapered hexagonal prism (6-sided polygonal symmetry, non-superquadric!)
        rb = float(rng.uniform(0.055, 0.095))
        rt = rb * float(rng.uniform(0.55, 0.80))
        h = float(rng.uniform(0.08, 0.15))
        angs = np.linspace(0, 2 * math.pi, 6, endpoint=False)
        bot = np.column_stack([rb * np.cos(angs), rb * np.sin(angs), np.zeros(6)])
        top = np.column_stack([rt * np.cos(angs), rt * np.sin(angs), np.full(6, h)])
        mesh = trimesh.PointCloud(np.vstack([bot, top])).convex_hull

    q = _quat_from_axis_angle(rng.normal(size=3), float(rng.uniform(8, 35)))
    R = quat_to_rotmat(q)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.array([0.0, 0.0, 0.08]) - np.asarray(mesh.bounding_box.centroid)
    mesh.apply_transform(T)
    mesh.fix_normals()
    return mesh


def _sample_body_splits(gt_obj: Any, seed: int, is_trimesh: bool = False) -> dict:
    def _one_split(s: int) -> dict:
        rng = np.random.default_rng(s + 31)
        if is_trimesh:
            surf, norms = gt_obj.sample_surface(240, seed=s)
        else:
            per_p = max(64, 280 // max(1, len(gt_obj.physels)))
            raw = np.vstack([p.sample_surface(per_p, seed=s + 17 * i)[0] for i, p in enumerate(gt_obj.physels)])
            d_r, _ = gt_obj.sdf_and_normal(raw)
            keep = np.abs(d_r) < 0.012
            surf = raw[keep] if int(np.sum(keep)) >= 64 else raw
            # Newton-project composite GT surface samples tightly onto |gt_obj.sdf| < 0.5 mm (closes P0-E!)
            if len(gt_obj.physels) > 1:
                for _ in range(6):
                    dp, np_g = gt_obj.sdf_and_normal(surf)
                    np_g = np_g / np.maximum(np.linalg.norm(np_g, axis=1, keepdims=True), 1e-12)
                    surf = surf - np.clip(dp, -0.02, 0.02)[:, None] * np_g
                tight = np.abs(gt_obj.sdf(surf)) < 0.0005
                if int(np.sum(tight)) >= 64:
                    surf = surf[tight]
            if len(surf) > 240:
                idx_sub = rng.choice(len(surf), 240, replace=False)
                surf = surf[idx_sub]
            _, norms = gt_obj.sdf_and_normal(surf)

        center, radius = gt_obj.bounding_sphere()
        interior, exterior, free = [], [], []
        att = 0
        while (len(interior) < 160 or len(exterior) < 160 or len(free) < 192) and att < 8000:
            att += 1
            cand = center + rng.uniform(-2.2, 2.2, size=(64, 3)) * radius
            d = gt_obj.sdf(cand)
            if len(interior) < 160:
                interior.extend(cand[d < -0.004])
            if len(exterior) < 160:
                exterior.extend(cand[d > 0.015])
            if len(free) < 192:
                free.extend(cand[d > 0.025])
        if len(interior) < 160:
            jitter = center + rng.normal(scale=0.12 * radius, size=(300, 3))
            interior.extend(jitter[gt_obj.sdf(jitter) < -1e-4])
        return {
            "surface_points": np.asarray(surf, dtype=float),
            "surface_normals": np.asarray(norms, dtype=float),
            "interior_points": np.asarray(interior[:160], dtype=float),
            "exterior_points": np.asarray(exterior[:160], dtype=float),
            "free_space_points": np.asarray(free[:192], dtype=float),
        }

    tr = _one_split(seed)
    ev = _one_split(seed + 10007)
    out = dict(tr)
    for k, v in ev.items():
        out[f"eval_{k}"] = v
    return out


# ==============================================================================
# BENCH 1-v2 Worker & Runner (N=100)
# ==============================================================================

def _calibrate_gaussian_tau(seed: int = 60099) -> float:
    """Calibrate Gaussian density isosurface threshold tau once on 10 disjoint validation scenes."""
    rng = np.random.default_rng(seed)
    val_dens, val_gt = [], []
    for i in range(10):
        ax, ay, az = rng.uniform(0.05, 0.13, size=3)
        b = PhyselBody("v", "rigid", [Physel("p0", [0, 0, az], [1, 0, 0, 0], [ax, ay, az], [0.22, 0.22])])
        obs = _sample_body_splits(b, seed=60099 + i)
        gp = SurfaceInitGaussianProxyRep(obs["surface_points"], obs["surface_normals"], n_gaussians=1200, seed=i)
        q = np.vstack([obs["eval_interior_points"], obs["eval_exterior_points"]])
        val_dens.append(gp.density(q))
        val_gt.append(b.sdf(q) < 0.0)
    all_d = np.concatenate(val_dens)
    all_g = np.concatenate(val_gt)
    best_tau, best_acc = 0.25, -1.0
    for tau in np.linspace(0.02, 2.5, 80):
        acc = float(np.mean((all_d >= tau) == all_g))
        if acc > best_acc:
            best_acc, best_tau = acc, float(tau)
    return best_tau


def _run_one_b1_scene(payload: dict) -> dict:
    s_idx = payload["idx"]
    fam = payload["family"]
    gt_obj = payload["gt_obj"]
    is_tm = payload["is_trimesh"]
    obs = payload["obs"]
    tau = payload["gaussian_tau"]
    n_iters = payload["n_iters"]
    n_fit_gt = payload["n_fit_gt"]

    pts = obs["surface_points"]
    nrm = obs["surface_normals"]
    free = obs["free_space_points"]
    gt_in_fn = lambda q: gt_obj.sdf(q) < 0.0

    # Clean representations (identical observations!)
    reps = {
        "PointCloud (Unoriented)": OrientedPointCloudRep(pts, normals=None),
        "PointCloud (Oriented Normals)": OrientedPointCloudRep(pts, normals=nrm),
        "Voxel (1.5cm)": SignedRepAdapter(VoxelRep.from_surface(pts, voxel_size=0.015)),
        "Mesh (ConvexHull)": SignedRepAdapter(MeshRep.from_surface(pts)),
        "Gaussian Splat Proxy (300, Density IO)": SurfaceInitGaussianProxyRep(pts, nrm, n_gaussians=300, seed=s_idx, density_tau=tau, oriented_io=False),
        "Gaussian Splat Proxy (1200, Density IO)": SurfaceInitGaussianProxyRep(pts, nrm, n_gaussians=1200, seed=s_idx, density_tau=tau, oriented_io=False),
        "Gaussian Splat Proxy (1200, Oriented IO)": SurfaceInitGaussianProxyRep(pts, nrm, n_gaussians=1200, seed=s_idx, density_tau=tau, oriented_io=True),
    }

    # PRIMARY EQUAL-BUDGET Physel-3D: Auto-LOD Surface-Only (IDENTICAL 240 pts+normals input as all baselines, NO free_space_points! P0-E)
    fit_auto_eq = fit_physel_body_adaptive(
        pts,
        body_id=f"seq_{s_idx}",
        regime="rigid",
        surface_normals=nrm,
        free_space_points=None,
        max_physels=3,
        rmse_tol=0.0045,
        n_iters=n_iters,
        backend="numpy",
        allow_cavities=False,
        canonicalize=True,
        seed=s_idx,
    )
    reps["Physel-3D (Auto-LOD, Equal-Budget Surface-Only)"] = SignedRepAdapter(fit_auto_eq.body, is_body=True)

    # SECONDARY Physel-3D (+FreeSpace Rays): explicitly labeled extra free-space ray budget
    fit_auto = fit_physel_body_adaptive(
        pts,
        body_id=f"s_{s_idx}",
        regime="rigid",
        surface_normals=nrm,
        free_space_points=free,
        max_physels=3,
        rmse_tol=0.0045,
        n_iters=n_iters,
        backend="numpy",
        allow_cavities=False,
        canonicalize=True,
        seed=s_idx,
    )
    reps["Physel-3D (Auto-LOD, +FreeSpace Rays)"] = SignedRepAdapter(fit_auto.body, is_body=True)

    # SECONDARY Diagnostic: GT-K Oracle fit (surface-only equal budget)
    fit_gt = fit_physel_body(
        pts,
        surface_normals=nrm,
        free_space_points=None,
        config=FitConfig(n_physels=n_fit_gt, n_iters=n_iters, seed=s_idx),
        backend="numpy",
    )
    reps["Physel-3D (GT-K Surface-Only Secondary)"] = SignedRepAdapter(fit_gt.body, is_body=True)

    clean_metrics = {name: _eval_fair_geom(rep, gt_in_fn, obs) for name, rep in reps.items()}

    # Shared nominal +3% added off-surface outlier stress test (e.g., 7/247 = 2.83% of final points; P2-4!)
    rng_c = np.random.default_rng(stable_seed("b1_corr", s_idx))
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    span = np.maximum(hi - lo, 0.05)
    n_out = max(1, int(round(0.03 * len(pts))))
    cand = rng_c.uniform(lo - 0.6 * span, hi + 0.6 * span, size=(n_out * 16, 3))
    off = cand[gt_obj.sdf(cand) > 0.03][:n_out]
    if len(off) < n_out:
        off = cand[:n_out]
    out_n = rng_c.normal(size=(len(off), 3))
    out_n /= np.maximum(np.linalg.norm(out_n, axis=1, keepdims=True), 1e-12)
    c_pts = np.vstack([pts, off])
    c_nrm = np.vstack([nrm, out_n])

    gs_corr = SurfaceInitGaussianProxyRep(c_pts, c_nrm, n_gaussians=1200, seed=s_idx, density_tau=tau, oriented_io=True)
    pc_corr = OrientedPointCloudRep(c_pts, normals=c_nrm)
    fit_corr_eq = fit_physel_body_adaptive(
        c_pts,
        body_id=f"sceq_{s_idx}",
        regime="rigid",
        surface_normals=c_nrm,
        free_space_points=None,
        max_physels=3,
        rmse_tol=0.0045,
        n_iters=n_iters,
        backend="numpy",
        allow_cavities=False,
        canonicalize=True,
        seed=s_idx,
    )
    fit_corr_fs = fit_physel_body_adaptive(
        c_pts,
        body_id=f"sc_{s_idx}",
        regime="rigid",
        surface_normals=c_nrm,
        free_space_points=free,
        max_physels=3,
        rmse_tol=0.0045,
        n_iters=n_iters,
        backend="numpy",
        allow_cavities=False,
        canonicalize=True,
        seed=s_idx,
    )
    corr_metrics = {
        "PointCloud (Oriented, Nominal +3% Added Outliers)": _eval_fair_geom(pc_corr, gt_in_fn, obs),
        "Gaussian Splat Proxy (1200 Oriented, Nominal +3% Added Outliers)": _eval_fair_geom(gs_corr, gt_in_fn, obs),
        "Physel-3D (Auto-LOD Surface-Only, Nominal +3% Added Outliers)": _eval_fair_geom(SignedRepAdapter(fit_corr_eq.body, is_body=True), gt_in_fn, obs),
        "Physel-3D (Auto-LOD +FreeSpace, Nominal +3% Added Outliers)": _eval_fair_geom(SignedRepAdapter(fit_corr_fs.body, is_body=True), gt_in_fn, obs),
    }

    gt_surf_max_res_mm = float(1000.0 * np.max(np.abs(gt_obj.sdf(obs["eval_surface_points"])))) if not is_tm else 0.0
    return {
        "scene_id": f"{fam}_{s_idx:03d}",
        "family": fam,
        "gt_eval_surface_max_sdf_res_mm": gt_surf_max_res_mm,
        "added_outliers_n": int(len(off)),
        "clean_surface_n": int(len(pts)),
        "realized_outlier_fraction_of_total_pct": float(100.0 * len(off) / len(c_pts)),
        "auto_lod_eq_physels": len(fit_auto_eq.body.physels),
        "auto_lod_fs_physels": len(fit_auto.body.physels),
        "fit_time_s": float(fit_auto_eq.fit_time_s),
        "clean": clean_metrics,
        "nominal_3pct_added_outliers": corr_metrics,
    }


def run_bench1_v06(out_dir: Path, n_iters: int = 120, n_workers: int = 12) -> dict:
    rng = np.random.default_rng(60100)
    tau = _calibrate_gaussian_tau(60099)
    payloads = []
    compact_worlds = []
    idx = 0

    # 1. 20 rotated rounded boxes
    for _ in range(20):
        sz = rng.uniform(0.045, 0.145, size=3)
        e = float(rng.uniform(0.15, 0.35))
        q = _quat_from_axis_angle(rng.normal(size=3), float(rng.uniform(10, 75)))
        b = PhyselBody("obj", "rigid", [Physel("p0", [0, 0, float(sz[2]) + 0.02], q, sz, [e, e])])
        payloads.append({"idx": idx, "family": "rotated_rounded_box", "gt_obj": b, "is_trimesh": False,
                         "obs": _sample_body_splits(b, 60100 + idx), "gaussian_tau": tau, "n_iters": n_iters, "n_fit_gt": 1})
        idx += 1

    # 2. 20 rotated cylinders
    for _ in range(20):
        r = float(rng.uniform(0.038, 0.085))
        h = float(rng.uniform(0.045, 0.115))
        e1 = float(rng.uniform(0.15, 0.30))
        q = _quat_from_axis_angle([float(rng.normal()), float(rng.normal()), 0.2], float(rng.uniform(5, 32)))
        b = PhyselBody("obj", "rigid", [Physel("p0", [0, 0, h + 0.02], q, [r, r, h], [e1, 1.0])])
        payloads.append({"idx": idx, "family": "rotated_cylinder", "gt_obj": b, "is_trimesh": False,
                         "obs": _sample_body_splits(b, 60100 + idx), "gaussian_tau": tau, "n_iters": n_iters, "n_fit_gt": 1})
        idx += 1

    # 3. 20 two-part unions (L-brackets & T-blocks)
    for k in range(20):
        yaw = _quat_from_axis_angle([0, 0, 1], float(rng.uniform(-45, 45)))
        if k % 2 == 0:
            b = PhyselBody("obj", "rigid", [
                Physel("p0", [-0.065, 0.0, 0.105], [1, 0, 0, 0], [float(rng.uniform(0.038, 0.052)), 0.05, float(rng.uniform(0.09, 0.12))], [0.2, 0.2]),
                Physel("p1", [0.035, 0.0, 0.038], [1, 0, 0, 0], [float(rng.uniform(0.085, 0.115)), 0.05, 0.038], [0.2, 0.2]),
            ], smooth_min_k=50.0)
        else:
            b = PhyselBody("obj", "rigid", [
                Physel("p0", [0.0, 0.0, 0.115], yaw, [float(rng.uniform(0.095, 0.125)), 0.045, 0.034], [0.2, 0.2]),
                Physel("p1", [0.0, 0.0, 0.050], yaw, [0.038, 0.045, float(rng.uniform(0.06, 0.075))], [0.2, 0.2]),
            ], smooth_min_k=50.0)
        payloads.append({"idx": idx, "family": "two_part_union", "gt_obj": b, "is_trimesh": False,
                         "obs": _sample_body_splits(b, 60100 + idx), "gaussian_tau": tau, "n_iters": n_iters, "n_fit_gt": 2})
        idx += 1

    # 4. 20 multi-body tabletop scenes (also used for multi-body full-scene compactness!)
    for k in range(20):
        tbl = PhyselBody("table", "fixed", [Physel("p0", [0, 0, -0.05], [1, 0, 0, 0], [0.75, 0.6, 0.05], [0.12, 0.12])])
        r_c = float(rng.uniform(0.042, 0.065))
        h_c = float(rng.uniform(0.05, 0.08))
        cup = PhyselBody("cup", "elastoplastic", [Physel("p0", [float(rng.uniform(0.12, 0.28)), float(rng.uniform(-0.15, 0.15)), h_c],
                                                         [1, 0, 0, 0], [r_c, r_c, h_c], [0.2, 1.0])])
        bx = PhyselBody("box", "rigid", [Physel("p0", [float(rng.uniform(-0.28, -0.12)), float(rng.uniform(-0.15, 0.15)), 0.055],
                                                [1, 0, 0, 0], [0.065, 0.065, 0.055], [0.2, 0.2])])
        w = PhyselWorld(bodies=[tbl, cup, bx])
        compact_worlds.append(w)
        payloads.append({"idx": idx, "family": "multi_body_tabletop", "gt_obj": cup, "is_trimesh": False,
                         "obs": _sample_body_splits(cup, 60100 + idx), "gaussian_tau": tau, "n_iters": n_iters, "n_fit_gt": 1})
        idx += 1

    # 5. 20 out-of-family non-superquadric watertight meshes (frustums & tapered hexagonal prisms!)
    for k in range(20):
        mesh = _make_non_superquadric_mesh(rng, k)
        tm_gt = TrimeshGTBody(mesh, f"nonsq_{k:02d}")
        payloads.append({"idx": idx, "family": "non_superquadric_oof", "gt_obj": tm_gt, "is_trimesh": True,
                         "obs": _sample_body_splits(tm_gt, 60100 + idx, is_trimesh=True), "gaussian_tau": tau, "n_iters": n_iters, "n_fit_gt": 2})
        idx += 1

    with cf.ProcessPoolExecutor(max_workers=min(n_workers, os.cpu_count() or 4)) as ex:
        scene_rows = list(ex.map(_run_one_b1_scene, payloads))

    # Multi-body full-scene compactness across all 20 tabletop worlds
    compact_rows = []
    for wi, w in enumerate(compact_worlds):
        pts_all = np.vstack([b.physels[0].sample_surface(240, seed=500 + wi * 7 + j)[0] for j, b in enumerate(w.bodies)])
        compact_rows.append({
            "PointCloud_bytes": int(pts_all.astype(np.float32).nbytes),
            "Gaussian3600_bytes": int(3600 * 14 * 4),
            "StaticURDF_bytes": int(StaticURDFRep.from_world(w).byte_size()),
            "BlenderCode_bytes": int(BlenderCodeRep.from_world(w).byte_size()),
            "Physel3D_bytes": int(w.byte_size()),
            "Physel3D_primitives": int(w.primitive_count()),
        })

    # Aggregate clean & corrupted + family breakdowns
    clean_names = list(scene_rows[0]["clean"].keys())
    clean_agg = {}
    for name in clean_names:
        io_vals = [r["clean"][name]["inside_outside_acc_pct"] for r in scene_rows if r["clean"][name]["inside_outside_acc_pct"] is not None]
        entry = {
            "inside_outside_acc_pct": None if not io_vals else float(np.mean(io_vals)),
            "inside_outside_sd_pct": None if not io_vals else float(np.std(io_vals)),
            "surface_rmse_mm": float(np.mean([r["clean"][name]["surface_rmse_mm"] for r in scene_rows])),
            "surface_rmse_sd_mm": float(np.std([r["clean"][name]["surface_rmse_mm"] for r in scene_rows])),
            "signed_normal_err_deg": float(np.mean([r["clean"][name]["signed_normal_err_deg"] for r in scene_rows])),
            "unsigned_normal_err_deg": float(np.mean([r["clean"][name]["unsigned_normal_err_deg"] for r in scene_rows])),
            "false_contact_5mm_pct": float(np.mean([r["clean"][name]["false_contact_5mm_pct"] for r in scene_rows])),
            "mean_primitive_count": float(np.mean([r["clean"][name]["primitive_count"] for r in scene_rows])),
            "mean_byte_size": float(np.mean([r["clean"][name]["byte_size"] for r in scene_rows])),
        }
        if "distinct_support_points" in scene_rows[0]["clean"][name]:
            entry["mean_distinct_support_points"] = float(np.mean([r["clean"][name]["distinct_support_points"] for r in scene_rows]))
        if "implicit_radial_sdf_rmse_mm" in scene_rows[0]["clean"][name]:
            entry["implicit_radial_sdf_rmse_mm"] = float(np.mean([r["clean"][name]["implicit_radial_sdf_rmse_mm"] for r in scene_rows]))
        clean_agg[name] = entry

    # Explicit Out-of-Family non-superquadric slice summary!
    oof_rows = [r for r in scene_rows if r["family"] == "non_superquadric_oof"]
    oof_agg = {
        name: {
            "inside_outside_acc_pct": None if oof_rows[0]["clean"][name]["inside_outside_acc_pct"] is None else float(np.mean([r["clean"][name]["inside_outside_acc_pct"] for r in oof_rows])),
            "surface_rmse_mm": float(np.mean([r["clean"][name]["surface_rmse_mm"] for r in oof_rows])),
            "unsigned_normal_err_deg": float(np.mean([r["clean"][name]["unsigned_normal_err_deg"] for r in oof_rows])),
        }
        for name in clean_names
    }

    corr_names = list(scene_rows[0]["nominal_3pct_added_outliers"].keys())
    corr_agg = {
        name: {
            "inside_outside_acc_pct": float(np.mean([r["nominal_3pct_added_outliers"][name]["inside_outside_acc_pct"] for r in scene_rows])),
            "surface_rmse_mm": float(np.mean([r["nominal_3pct_added_outliers"][name]["surface_rmse_mm"] for r in scene_rows])),
            "unsigned_normal_err_deg": float(np.mean([r["nominal_3pct_added_outliers"][name]["unsigned_normal_err_deg"] for r in scene_rows])),
            "false_contact_5mm_pct": float(np.mean([r["nominal_3pct_added_outliers"][name]["false_contact_5mm_pct"] for r in scene_rows])),
        }
        for name in corr_names
    }

    fams = [r["family"] for r in scene_rows]
    p3 = "Physel-3D (Auto-LOD, Equal-Budget Surface-Only)"
    cis = {
        "PhyselAutoEq_minus_GSDensity1200_IO_pp": paired_bootstrap_ci(
            [r["clean"][p3]["inside_outside_acc_pct"] for r in scene_rows],
            [r["clean"]["Gaussian Splat Proxy (1200, Density IO)"]["inside_outside_acc_pct"] for r in scene_rows],
            strata=fams, seed=stable_seed("b1_ci1"),
        ),
        "PhyselAutoEq_minus_GSOriented1200_IO_pp": paired_bootstrap_ci(
            [r["clean"][p3]["inside_outside_acc_pct"] for r in scene_rows],
            [r["clean"]["Gaussian Splat Proxy (1200, Oriented IO)"]["inside_outside_acc_pct"] for r in scene_rows],
            strata=fams, seed=stable_seed("b1_ci2"),
        ),
        "PhyselAutoEq_minus_PCOriented_RMSE_mm": paired_bootstrap_ci(
            [r["clean"][p3]["surface_rmse_mm"] for r in scene_rows],
            [r["clean"]["PointCloud (Oriented Normals)"]["surface_rmse_mm"] for r in scene_rows],
            strata=fams, seed=stable_seed("b1_ci3"),
        ),
        "PhyselAutoEq_minus_GS1200_Outlier_FalseContact_pp": paired_bootstrap_ci(
            [r["nominal_3pct_added_outliers"]["Physel-3D (Auto-LOD Surface-Only, Nominal +3% Added Outliers)"]["false_contact_5mm_pct"] for r in scene_rows],
            [r["nominal_3pct_added_outliers"]["Gaussian Splat Proxy (1200 Oriented, Nominal +3% Added Outliers)"]["false_contact_5mm_pct"] for r in scene_rows],
            strata=fams, seed=stable_seed("b1_ci4"),
        ),
        "PhyselAutoEq_minus_MeshHull_IO_pp": paired_bootstrap_ci(
            [r["clean"][p3]["inside_outside_acc_pct"] for r in scene_rows],
            [r["clean"]["Mesh (ConvexHull)"]["inside_outside_acc_pct"] for r in scene_rows],
            strata=fams, seed=stable_seed("b1_ci5"),
        ),
    }

    res = {
        "benchmark": "bench1_v06_1_geometry_n100",
        "protocol_version": "v0.6.1",
        "distance_metric": "exact_kkt_closest_point_euclidean_zero_level_surface_distance_with_separate_implicit_radial_sdf",
        "euclid_distance_solver": "multi_seed_directional_newton_riemannian_tangent_sqp_kkt",
        "freespace_condition_note": "Auxiliary condition using additional simulated GT-distance-screened free-space points; primary equal-input-budget comparison is Surface-Only.",
        "max_gt_eval_surface_sdf_res_mm": float(max(r["gt_eval_surface_max_sdf_res_mm"] for r in scene_rows)),
        "mean_realized_outlier_fraction_of_total_pct": float(np.mean([r["realized_outlier_fraction_of_total_pct"] for r in scene_rows])),
        "runtime_env": runtime_metadata(require_mujoco_410=False),
        "n_scenes": len(scene_rows),
        "gaussian_density_tau_calibrated_disjoint": tau,
        "clean_aggregate_n100": clean_agg,
        "out_of_family_non_superquadric_n20": oof_agg,
        "nominal_3pct_added_outliers_aggregate_n100": corr_agg,
        "full_scene_compactness_mean_n20": {k: float(np.mean([r[k] for r in compact_rows])) for k in compact_rows[0]},
        "paired_bootstrap_ci95": cis,
        "scenes": scene_rows,
    }
    (out_dir / "bench1_v06_n100.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


# ==============================================================================
# BENCH 7-v2: N=100 (50 Solid incl. 15 Envelope-Matched + 50 Hollow)
# Unified 10-Camera Conservative Ray Marching Sensor + CPU Ray-Carved TSDF
# ==============================================================================

def _unified_multiview_raycast(gt_body: PhyselBody, seed: int, dt: float = 0.0015) -> dict:
    """STRICTLY GT-BLIND 10-camera conservative uniform ray-marching depth sensor (closes P0-16 & R2-P0-3).

    Uses identical 10 cameras (6 oblique 38 deg + 4 overhead 78 deg), uniform 1.5mm marching step
    (< 0.2 * min_wall_8mm) + 14-step bisection to 1e-5m. ZERO knowledge of whether gt_body is hollow!
    """
    center, radius = gt_body.bounding_sphere()
    rng = np.random.default_rng(seed)

    cam_dirs = []
    # 6 elevated oblique cameras (38 deg)
    for k in range(6):
        az = math.radians(60.0 * k + 15.0)
        el = math.radians(38.0)
        cam_dirs.append(np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)]))
    # 4 high-overhead cameras (78 deg) looking cleanly down into any top opening (or bouncing off solid lids!)
    for k in range(4):
        az = math.radians(90.0 * k + 45.0)
        el = math.radians(78.0)
        cam_dirs.append(np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)]))

    cam_dist = max(0.32, 3.2 * radius)
    t_max = cam_dist + 1.8 * radius
    t_grid = np.arange(cam_dist - 1.6 * radius, t_max, dt)
    n_steps = len(t_grid)

    ray_origins, ray_dirs = [], []
    # Cast a deterministic 7x7 pinhole ray bundle per camera targeting the bounding sphere (490 rays total)
    u_lin = np.linspace(-1.05 * radius, 1.05 * radius, 7)
    for d_cam in cam_dirs:
        origin = center + cam_dist * d_cam
        z_ax = -d_cam / np.linalg.norm(d_cam)
        up = np.array([0.0, 0.0, 1.0]) if abs(z_ax[2]) < 0.95 else np.array([1.0, 0.0, 0.0])
        x_ax = np.cross(up, z_ax)
        x_ax /= np.linalg.norm(x_ax)
        y_ax = np.cross(z_ax, x_ax)
        for uu in u_lin:
            for vv in u_lin:
                tgt = center + uu * x_ax + vv * y_ax
                rdir = tgt - origin
                rdir /= np.linalg.norm(rdir)
                ray_origins.append(origin)
                ray_dirs.append(rdir)

    ray_origins = np.asarray(ray_origins, dtype=float)  # (R, 3)
    ray_dirs = np.asarray(ray_dirs, dtype=float)        # (R, 3)
    n_rays = len(ray_origins)

    # Vectorized conservative marching across all rays: (R, S, 3)
    pts_all = ray_origins[:, None, :] + ray_dirs[:, None, :] * t_grid[None, :, None]
    d_all = gt_body.sdf(pts_all.reshape(-1, 3)).reshape(n_rays, n_steps)

    hit_mask = np.any(d_all <= 0.0, axis=1)
    first_idx = np.argmax(d_all <= 0.0, axis=1)

    surf_pts = []
    free_pts = []
    ray_records = []  # for CPU Ray-Carved TSDF baseline!

    for ri in range(n_rays):
        o = ray_origins[ri]
        rd = ray_dirs[ri]
        if hit_mask[ri]:
            hi_i = int(first_idx[ri])
            lo_t = float(t_grid[max(0, hi_i - 1)])
            hi_t = float(t_grid[hi_i])
            # 14-iteration bisection to ~1e-5 m
            for _ in range(14):
                mid_t = 0.5 * (lo_t + hi_t)
                if float(gt_body.sdf(o + mid_t * rd)) <= 0.0:
                    hi_t = mid_t
                else:
                    lo_t = mid_t
            t_hit = hi_t
            p_hit = o + t_hit * rd
            surf_pts.append(p_hit)
            ray_records.append((o, rd, t_hit, True))
            # Free-space samples strictly along ray before first hit (100% blind to GT!)
            t_clear = t_hit - 0.008
            if t_clear > t_grid[0] + 0.01:
                for frac in (0.35, 0.72, 0.92):
                    tf = t_grid[0] + frac * (t_clear - t_grid[0])
                    free_pts.append(o + tf * rd)
        else:
            ray_records.append((o, rd, t_max, False))
            # Miss ray passes completely through empty space near center
            t_mid = cam_dist + float(rng.uniform(-0.8 * radius, 0.8 * radius))
            free_pts.append(o + t_mid * rd)

    surf_arr = np.asarray(surf_pts, dtype=float)
    _, surf_norms = gt_body.sdf_and_normal(surf_arr)
    free_arr = np.asarray(free_pts, dtype=float)
    # Deterministic subsample of free_space points to fixed budget (280 points, biased closest to object center)
    dist_c = np.linalg.norm(free_arr - center[None, :], axis=1)
    keep_free = np.argsort(dist_c)[:280]
    free_arr = free_arr[keep_free]

    # Disjoint held-out evaluation split (different RNG stream!)
    rng_ev = np.random.default_rng(seed + 20023)
    # Independent held-out surface points via dense random ray casts
    ev_dirs = rng_ev.normal(size=(240, 3))
    ev_dirs /= np.linalg.norm(ev_dirs, axis=1, keepdims=True)
    ev_o = center + cam_dist * ev_dirs
    ev_rd = -ev_dirs
    ev_pts_grid = ev_o[:, None, :] + ev_rd[:, None, :] * t_grid[None, :, None]
    ev_d = gt_body.sdf(ev_pts_grid.reshape(-1, 3)).reshape(240, n_steps)
    ev_surf = []
    for ri in range(240):
        if np.any(ev_d[ri] <= 0.0):
            hi_i = int(np.argmax(ev_d[ri] <= 0.0))
            lo_t, hi_t = float(t_grid[max(0, hi_i - 1)]), float(t_grid[hi_i])
            for _ in range(12):
                m = 0.5 * (lo_t + hi_t)
                if float(gt_body.sdf(ev_o[ri] + m * ev_rd[ri])) <= 0.0:
                    hi_t = m
                else:
                    lo_t = m
            ev_surf.append(ev_o[ri] + hi_t * ev_rd[ri])

    # Held-out interior / exterior / cavity / wall queries
    solid0 = next((p for p in gt_body.physels if p.sign >= 0), gt_body.physels[0])
    cav = next((p for p in gt_body.physels if p.sign < 0), None)
    interior, exterior, eval_cav, eval_wall = [], [], [], []
    att = 0
    while (len(interior) < 160 or len(exterior) < 160 or (cav is not None and (len(eval_cav) < 120 or len(eval_wall) < 120))) and att < 8000:
        att += 1
        cand = center + rng_ev.uniform(-1.8, 1.8, size=(64, 3)) * radius
        d = gt_body.sdf(cand)
        if len(interior) < 160:
            interior.extend(cand[d < -0.002])
        if len(exterior) < 160:
            exterior.extend(cand[d > 0.008])
        if cav is not None:
            in_outer = solid0.sdf(cand) < -0.002
            if len(eval_cav) < 120:
                eval_cav.extend(cand[in_outer & (d > 0.003)])
            if len(eval_wall) < 120:
                eval_wall.extend(cand[in_outer & (d < -0.001)])

    return {
        "surface_points": surf_arr,
        "surface_normals": np.asarray(surf_norms, dtype=float),
        "free_space_points": free_arr,
        "ray_records": ray_records,
        "center": center,
        "radius": radius,
        "eval_surface_points": np.asarray(ev_surf[:160], dtype=float),
        "eval_interior_points": np.asarray(interior[:160], dtype=float),
        "eval_exterior_points": np.asarray(exterior[:160], dtype=float),
        "eval_cavity_points": np.asarray(eval_cav[:120], dtype=float) if eval_cav else np.zeros((0, 3)),
        "eval_wall_points": np.asarray(eval_wall[:120], dtype=float) if eval_wall else np.zeros((0, 3)),
    }


class RayCarvedTSDFRep:
    """CPU non-convex multi-view ray-carved volumetric TSDF baseline built from IDENTICAL depth rays (P0-16)."""

    def __init__(self, ray_records: list, center: np.ndarray, radius: float, voxel_size: float = 0.006, trunc: float = 0.015):
        half = radius * 1.25
        self.origin = center - half
        self.voxel_size = float(voxel_size)
        n = int(math.ceil(2.0 * half / self.voxel_size)) + 1
        self.shape = (n, n, n)
        lin = self.origin[:, None] + np.arange(n)[None, :] * self.voxel_size
        gx, gy, gz = np.meshgrid(lin[0], lin[1], lin[2], indexing="ij")
        vpts = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])  # (V, 3)

        tsdf_sum = np.zeros(len(vpts), dtype=np.float32)
        weight_sum = np.zeros(len(vpts), dtype=np.float32)
        carved_free = np.zeros(len(vpts), dtype=bool)
        beam_r2 = (1.35 * self.voxel_size) ** 2

        for o, rd, t_hit, did_hit in ray_records:
            rel = vpts - o[None, :]
            proj = rel @ rd
            valid = proj > 0.0
            perp2 = np.sum(rel * rel, axis=1) - proj * proj
            near_ray = valid & (perp2 <= beam_r2)
            if not np.any(near_ray):
                continue
            if not did_hit:
                carved_free[near_ray] = True
            else:
                sdf_r = t_hit - proj[near_ray]  # >0 in front of hit (empty), <0 behind hit (inside)
                in_trunc = np.abs(sdf_r) <= trunc
                idx_r = np.where(near_ray)[0]
                # Definitely empty well in front of hit
                carved_free[idx_r[sdf_r > trunc]] = True
                idx_t = idx_r[in_trunc]
                if len(idx_t) > 0:
                    tsdf_sum[idx_t] += np.clip(sdf_r[in_trunc], -trunc, trunc)
                    weight_sum[idx_t] += 1.0

        # Unobserved interior defaults to slightly negative (-trunc/2); carved-free defaults to +trunc
        sdf_flat = np.full(len(vpts), -0.5 * trunc, dtype=np.float32)
        sdf_flat[carved_free] = trunc
        obs_m = weight_sum > 0
        sdf_flat[obs_m] = tsdf_sum[obs_m] / weight_sum[obs_m]
        self.grid = sdf_flat.reshape(self.shape)

    def sdf(self, pts: np.ndarray) -> np.ndarray:
        from scipy.ndimage import map_coordinates
        pts = np.asarray(pts, dtype=float)
        coords = ((pts - self.origin) / self.voxel_size).T
        return np.asarray(map_coordinates(self.grid, coords, order=1, mode="nearest"), dtype=float)


def _independent_reference_ray_check(
    gt_body: PhyselBody,
    ray_records: list,
    center: np.ndarray,
    radius: float,
    dt_ref: float = 0.00025,
) -> dict:
    """Independent per-ray-ID first-hit verifier (0.25mm fine grid + 18-step bisection, separate from _unified_multiview_raycast)."""
    cam_dist = max(0.32, 3.2 * radius)
    t_grid = np.arange(cam_dist - 1.6 * radius, cam_dist + 1.8 * radius, dt_ref)
    n_rays = len(ray_records)
    origins = np.asarray([r[0] for r in ray_records], dtype=float)
    dirs = np.asarray([r[1] for r in ray_records], dtype=float)

    agree = both_hit = missed_coarse = false_hit_coarse = 0
    depth_diffs_mm = []
    # Process rays in compact chunks to bound peak RAM on fine 0.25mm grid
    chunk = 70
    for s0 in range(0, n_rays, chunk):
        s1 = min(n_rays, s0 + chunk)
        pts = origins[s0:s1, None, :] + dirs[s0:s1, None, :] * t_grid[None, :, None]
        d_vals = gt_body.sdf(pts.reshape(-1, 3)).reshape(s1 - s0, len(t_grid))
        hit_m = np.any(d_vals <= 0.0, axis=1)
        first_i = np.argmax(d_vals <= 0.0, axis=1)
        for li in range(s1 - s0):
            ri = s0 + li
            o, rd, t_coarse, h_coarse = ray_records[ri]
            h_fine = bool(hit_m[li])
            if h_fine:
                hi_i = int(first_i[li])
                lo_t = float(t_grid[max(0, hi_i - 1)])
                hi_t = float(t_grid[hi_i])
                for _ in range(18):
                    mid_t = 0.5 * (lo_t + hi_t)
                    if float(gt_body.sdf(o + mid_t * rd)) <= 0.0:
                        hi_t = mid_t
                    else:
                        lo_t = mid_t
                t_fine = hi_t
            else:
                t_fine = float(t_grid[-1])

            if h_coarse == h_fine:
                agree += 1
                if h_coarse and h_fine:
                    both_hit += 1
                    depth_diffs_mm.append(1000.0 * abs(float(t_coarse) - float(t_fine)))
            elif h_fine and not h_coarse:
                missed_coarse += 1
            else:
                false_hit_coarse += 1

    dd = np.asarray(depth_diffs_mm, dtype=float)
    return {
        "n_rays": int(n_rays),
        "ref_step_mm": float(dt_ref * 1000.0),
        "hit_miss_agreement_pct": float(100.0 * agree / max(n_rays, 1)),
        "both_hit_n": int(both_hit),
        "missed_by_coarse_n": int(missed_coarse),
        "false_hit_by_coarse_n": int(false_hit_coarse),
        "depth_diff_p50_mm": float(np.percentile(dd, 50)) if len(dd) else 0.0,
        "depth_diff_p99_mm": float(np.percentile(dd, 99)) if len(dd) else 0.0,
        "depth_diff_max_mm": float(np.max(dd)) if len(dd) else 0.0,
    }


def _run_one_b7_shape(payload: dict) -> dict:
    idx = payload["idx"]
    cat = payload["category"]
    gt_body = payload["gt_body"]
    gt_has_cav = payload["gt_has_cavity"]
    n_iters = payload["n_iters"]

    obs = _unified_multiview_raycast(gt_body, seed=60700 + idx)

    # Independent per-ray-ID first-hit verification against ultra-fine 0.25mm reference (closes P0-D & R2-P0-3!)
    # Run across stratified 30 shapes: 10 cups (0..9) + 10 bowls (25..34) + 10 envelope-matched solids (85..94) = 14,700 rays!
    ray_verify = None
    if payload.get("run_per_ray_verify", False):
        ray_verify = _independent_reference_ray_check(
            gt_body, obs["ray_records"], obs["center"], obs["radius"], dt_ref=0.00025
        )

    res = fit_physel_body_adaptive(
        obs["surface_points"],
        body_id=f"b7_{idx:03d}",
        regime=gt_body.regime,
        surface_normals=obs["surface_normals"],
        free_space_points=obs["free_space_points"],
        max_physels=3,
        rmse_tol=0.005,
        n_iters=n_iters,
        backend="numpy",
        allow_cavities=True,
        canonicalize=True,
        seed=idx,
    )

    q_io = np.vstack([obs["eval_interior_points"], obs["eval_exterior_points"]])
    gt_in = gt_body.sdf(q_io) < 0.0

    # Held-out surface RMSE (disjoint points, never fitting residuals!)
    ev_surf = obs["eval_surface_points"]
    p3_rmse_mm = float(1000.0 * np.sqrt(np.mean(res.body.sdf(ev_surf) ** 2)))
    p3_io_pct = float(100.0 * np.mean((res.body.sdf(q_io) < 0.0) == gt_in))

    hull = MeshRep.from_surface(obs["surface_points"])
    hull_io_pct = float(100.0 * np.mean((hull.sdf(q_io) < 0.0) == gt_in))

    tsdf = RayCarvedTSDFRep(obs["ray_records"], obs["center"], obs["radius"], voxel_size=0.006)
    tsdf_io_pct = float(100.0 * np.mean((tsdf.sdf(q_io) < 0.0) == gt_in))

    p3_cav_recall = p3_wall_spec = hull_cav_recall = tsdf_cav_recall = tsdf_wall_spec = gt_rim_sdf_mm = None
    if gt_has_cav and len(obs["eval_cavity_points"]) > 0:
        cav_pts = obs["eval_cavity_points"]
        wall_pts = obs["eval_wall_points"]
        p3_cav_recall = float(100.0 * np.mean(res.body.sdf(cav_pts) > 0.0))
        p3_wall_spec = float(100.0 * np.mean(res.body.sdf(wall_pts) < 0.0))
        hull_cav_recall = float(100.0 * np.mean(hull.sdf(cav_pts) > 0.0))
        tsdf_cav_recall = float(100.0 * np.mean(tsdf.sdf(cav_pts) > 0.0))
        tsdf_wall_spec = float(100.0 * np.mean(tsdf.sdf(wall_pts) < 0.0))
        # Query rim openness strictly at GT rim center (never predicted coordinates, closes P0-16!)
        gt_out = next(p for p in gt_body.physels if p.sign >= 0)
        gt_rim_pt = np.array([gt_out.pos[0], gt_out.pos[1], gt_out.pos[2] + gt_out.size[2]], dtype=float)
        gt_rim_sdf_mm = float(1000.0 * res.body.sdf(gt_rim_pt))

    return {
        "shape_id": f"{cat}_{idx:03d}",
        "category": cat,
        "gt_has_cavity": bool(gt_has_cav),
        "discovered_cavity": bool(any(p.sign < 0 for p in res.body.physels)),
        "discovered_physels": int(len(res.body.physels)),
        "physel_heldout_rmse_mm": p3_rmse_mm,
        "physel_io_acc_pct": p3_io_pct,
        "hull_io_acc_pct": hull_io_pct,
        "tsdf_io_acc_pct": tsdf_io_pct,
        "physel_cavity_recall_pct": p3_cav_recall,
        "physel_wall_specificity_pct": p3_wall_spec,
        "hull_cavity_recall_pct": hull_cav_recall,
        "tsdf_cavity_recall_pct": tsdf_cav_recall,
        "tsdf_wall_specificity_pct": tsdf_wall_spec,
        "gt_rim_open_sdf_mm": gt_rim_sdf_mm,
        "matched_hollow_shape_id": payload.get("matched_hollow_shape_id"),
        "per_ray_verify_0p25mm": ray_verify,
        "fit_time_s": float(res.fit_time_s),
    }


def run_bench7_v06(out_dir: Path, n_iters: int = 140, n_workers: int = 12) -> dict:
    rng = np.random.default_rng(60700)
    payloads = []
    idx = 0

    # 50 Hollow CSG Vessels (25 cups + 25 bowls)
    for k in range(50):
        is_bowl = k >= 25
        r = float(rng.uniform(0.054, 0.078)) if is_bowl else float(rng.uniform(0.044, 0.066))
        h = float(rng.uniform(0.042, 0.062)) if is_bowl else float(rng.uniform(0.052, 0.080))
        wall = float(rng.uniform(0.009, 0.015))
        v = make_hollow_vessel(
            f"v_{k}", "elastoplastic" if not is_bowl else "rigid",
            (0.0, 0.0), r, h, wall,
            MaterialBelief(mass_kg=GaussianParam(0.3, 0.03), yield_force_n=GaussianParam(10.0, 1.0)),
            is_bowl=is_bowl,
        )
        payloads.append({"idx": idx, "category": "hollow_bowl" if is_bowl else "hollow_cup", "gt_body": v, "gt_has_cavity": True, "n_iters": n_iters})
        idx += 1

    # 50 Solid Negative Controls: 15 boxes + 10 L + 10 T + 8 ENVELOPE-MATCHED solid cylinders + 7 ENVELOPE-MATCHED solid bowls!
    for k in range(15):
        sz = rng.uniform(0.05, 0.13, size=3)
        q = _quat_from_axis_angle(rng.normal(size=3), float(rng.uniform(5, 40)))
        b = PhyselBody(f"sb_{k}", "rigid", [Physel("p0", [0, 0, float(sz[2])], q, sz, [0.22, 0.22])])
        payloads.append({"idx": idx, "category": "solid_box", "gt_body": b, "gt_has_cavity": False, "n_iters": n_iters})
        idx += 1
    for k in range(10):
        b = PhyselBody(f"sl_{k}", "rigid", [
            Physel("p0", [-0.065, 0, 0.105], [1, 0, 0, 0], [0.045, 0.052, float(rng.uniform(0.095, 0.115))], [0.2, 0.2]),
            Physel("p1", [0.035, 0, 0.038], [1, 0, 0, 0], [float(rng.uniform(0.09, 0.115)), 0.052, 0.038], [0.2, 0.2]),
        ])
        payloads.append({"idx": idx, "category": "solid_l_bracket", "gt_body": b, "gt_has_cavity": False, "n_iters": n_iters})
        idx += 1
    for k in range(10):
        b = PhyselBody(f"st_{k}", "rigid", [
            Physel("p0", [0, 0, 0.115], [1, 0, 0, 0], [float(rng.uniform(0.10, 0.125)), 0.045, 0.034], [0.2, 0.2]),
            Physel("p1", [0, 0, 0.050], [1, 0, 0, 0], [0.038, 0.045, float(rng.uniform(0.062, 0.075))], [0.2, 0.2]),
        ])
        payloads.append({"idx": idx, "category": "solid_t_block", "gt_body": b, "gt_has_cavity": False, "n_iters": n_iters})
        idx += 1
    # 8 TRUE ENVELOPE-MATCHED solid cups: cloned directly from payloads[0..7] with ONLY negative physels deleted! (closes P0-D!)
    for k in range(8):
        h_body = payloads[k]["gt_body"]
        pos_physels = [copy.deepcopy(p) for p in h_body.physels if p.sign >= 0]
        assert len(pos_physels) == 1
        b = PhyselBody(f"scyl_matched_{k}", "rigid", pos_physels)
        h_out = next(p for p in h_body.physels if p.sign >= 0)
        assert np.allclose(b.physels[0].eps, h_out.eps) and np.allclose(b.physels[0].size, h_out.size)
        assert np.allclose(b.physels[0].pos, h_out.pos) and np.allclose(b.physels[0].quat, h_out.quat)
        payloads.append({
            "idx": idx, "category": "solid_cup_envelope", "gt_body": b, "gt_has_cavity": False,
            "matched_hollow_shape_id": f"hollow_cup_{k:03d}", "n_iters": n_iters,
        })
        idx += 1
    # 7 TRUE ENVELOPE-MATCHED solid bowls: cloned directly from payloads[25..31] with ONLY negative physels deleted! (closes P0-D!)
    for k in range(7):
        h_body = payloads[25 + k]["gt_body"]
        pos_physels = [copy.deepcopy(p) for p in h_body.physels if p.sign >= 0]
        assert len(pos_physels) == 1
        b = PhyselBody(f"sbowl_matched_{k}", "rigid", pos_physels)
        h_out = next(p for p in h_body.physels if p.sign >= 0)
        assert np.allclose(b.physels[0].eps, h_out.eps) and np.allclose(b.physels[0].size, h_out.size)
        assert np.allclose(b.physels[0].pos, h_out.pos) and np.allclose(b.physels[0].quat, h_out.quat)
        payloads.append({
            "idx": idx, "category": "solid_bowl_envelope", "gt_body": b, "gt_has_cavity": False,
            "matched_hollow_shape_id": f"hollow_bowl_{25 + k:03d}", "n_iters": n_iters,
        })
        idx += 1

    # Flag stratified 30 shapes (10 cups + 10 bowls + 10 matched solids = 14,700 rays) for per-ray-ID 0.25mm verification!
    verify_idxs = set(range(0, 10)) | set(range(25, 35)) | set(range(85, 95))
    for pl in payloads:
        pl["run_per_ray_verify"] = pl["idx"] in verify_idxs

    with cf.ProcessPoolExecutor(max_workers=min(n_workers, os.cpu_count() or 4)) as ex:
        rows = list(ex.map(_run_one_b7_shape, payloads))

    hol = [r for r in rows if r["gt_has_cavity"]]
    sol = [r for r in rows if not r["gt_has_cavity"]]
    env_sol = [r for r in sol if r["category"] in ("solid_cup_envelope", "solid_bowl_envelope")]

    tp = sum(1 for r in hol if r["discovered_cavity"])
    fp = sum(1 for r in sol if r["discovered_cavity"])
    fp_env = sum(1 for r in env_sol if r["discovered_cavity"])
    fn = len(hol) - tp
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)

    agg = {
        "n_total": len(rows),
        "n_hollow": len(hol),
        "n_solid": len(sol),
        "n_solid_envelope_matched": len(env_sol),
        "cavity_discovery_tp": tp,
        "cavity_discovery_tpr_pct": float(100.0 * tp / len(hol)),
        "cavity_discovery_tpr_wilson95": list(wilson_ci95(tp, len(hol))),
        "cavity_discovery_fp": fp,
        "cavity_discovery_fpr_pct": float(100.0 * fp / len(sol)),
        "cavity_discovery_fpr_wilson95": list(wilson_ci95(fp, len(sol))),
        "envelope_matched_solid_fp": fp_env,
        "cavity_discovery_precision": float(prec),
        "cavity_discovery_recall": float(rec),
        "cavity_discovery_f1": float(f1),
        "physel_heldout_rmse_mm": float(np.mean([r["physel_heldout_rmse_mm"] for r in rows])),
        "physel_io_acc_pct": float(np.mean([r["physel_io_acc_pct"] for r in rows])),
        "hull_io_acc_pct": float(np.mean([r["hull_io_acc_pct"] for r in rows])),
        "tsdf_io_acc_pct": float(np.mean([r["tsdf_io_acc_pct"] for r in rows])),
        "hollow_physel_cavity_recall_pct": float(np.mean([r["physel_cavity_recall_pct"] for r in hol])),
        "hollow_physel_wall_specificity_pct": float(np.mean([r["physel_wall_specificity_pct"] for r in hol])),
        "hollow_hull_cavity_recall_pct": float(np.mean([r["hull_cavity_recall_pct"] for r in hol])),
        "hollow_tsdf_cavity_recall_pct": float(np.mean([r["tsdf_cavity_recall_pct"] for r in hol])),
        "hollow_tsdf_wall_specificity_pct": float(np.mean([r["tsdf_wall_specificity_pct"] for r in hol])),
        "hollow_gt_rim_open_pct": float(100.0 * np.mean([r["gt_rim_open_sdf_mm"] > 0.0 for r in hol])),
        "hollow_gt_rim_mean_sdf_mm": float(np.mean([r["gt_rim_open_sdf_mm"] for r in hol])),
    }

    # Cluster by shared outer envelope (15 matched hollow/solid pairs + 35 unpaired hollow + 35 unpaired solid = 85 geometric sources!)
    matched_h_ids = {r["matched_hollow_shape_id"] for r in rows if r.get("matched_hollow_shape_id")}
    env_clusters = [r.get("matched_hollow_shape_id") or r["shape_id"] for r in rows]
    env_strata = [
        "paired_envelope" if (r.get("matched_hollow_shape_id") or r["shape_id"] in matched_h_ids)
        else ("unpaired_hollow" if r["gt_has_cavity"] else "unpaired_solid")
        for r in rows
    ]
    cis = {
        "Physel_minus_ConvexHull_hollow_cavity_recall_pp": paired_bootstrap_ci(
            [r["physel_cavity_recall_pct"] for r in hol],
            [r["hull_cavity_recall_pct"] for r in hol],
            strata=[r["category"] for r in hol],
            seed=stable_seed("b7_ci1"),
        ),
        "Physel_minus_RayTSDF_hollow_cavity_recall_pp": paired_bootstrap_ci(
            [r["physel_cavity_recall_pct"] for r in hol],
            [r["tsdf_cavity_recall_pct"] for r in hol],
            strata=[r["category"] for r in hol],
            seed=stable_seed("b7_ci2"),
        ),
        "Physel_minus_RayTSDF_hollow_wall_specificity_pp": paired_bootstrap_ci(
            [r["physel_wall_specificity_pct"] for r in hol],
            [r["tsdf_wall_specificity_pct"] for r in hol],
            strata=[r["category"] for r in hol],
            seed=stable_seed("b7_ci4"),
        ),
        "Physel_minus_RayTSDF_IO_all100_pp": paired_bootstrap_ci(
            [r["physel_io_acc_pct"] for r in rows],
            [r["tsdf_io_acc_pct"] for r in rows],
            clusters=env_clusters,
            strata=env_strata,
            seed=stable_seed("b7_ci3"),
        ),
    }

    rv_rows = [r["per_ray_verify_0p25mm"] for r in rows if r.get("per_ray_verify_0p25mm") is not None]
    per_ray_audit = {
        "n_verified_shapes": len(rv_rows),
        "total_matched_rays": int(sum(x["n_rays"] for x in rv_rows)),
        "total_both_hit_rays": int(sum(x["both_hit_n"] for x in rv_rows)),
        "mean_hit_miss_agreement_pct": float(np.mean([x["hit_miss_agreement_pct"] for x in rv_rows])),
        "min_hit_miss_agreement_pct": float(np.min([x["hit_miss_agreement_pct"] for x in rv_rows])),
        "total_missed_by_coarse": int(sum(x["missed_by_coarse_n"] for x in rv_rows)),
        "total_false_hit_by_coarse": int(sum(x["false_hit_by_coarse_n"] for x in rv_rows)),
        "worst_shape_level_p50_depth_diff_mm": float(np.max([x["depth_diff_p50_mm"] for x in rv_rows])),
        "worst_shape_level_p99_depth_diff_mm": float(np.max([x["depth_diff_p99_mm"] for x in rv_rows])),
        "worst_max_depth_diff_mm": float(np.max([x["depth_diff_max_mm"] for x in rv_rows])),
    }

    res = {
        "benchmark": "bench7_v06_1_autolod_cavity_n100",
        "protocol_version": "v0.6.1",
        "observation_model": "unified_10cam_1.5mm_depth_rays_plus_gt_sdf_surface_normals_zero_gt_branching",
        "envelope_matched_controls_exact_clone_verified": True,
        "per_ray_id_0p25mm_verification_n30": per_ray_audit,
        "scope_note": "Evaluates CSG geometric cavity discovery and SDF fidelity using multi-view depth rays + simulated GT SDF normals (not depth-only); MuJoCo collision uses outer envelopes with cavity-carved inertia.",
        "runtime_env": runtime_metadata(require_mujoco_410=False),
        "aggregate": agg,
        "paired_bootstrap_ci95": cis,
        "shapes": rows,
    }
    (out_dir / "bench7_v06_n100.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="results_v06_core")
    parser.add_argument("--n-workers", type=int, default=12)
    parser.add_argument("--bench7-only", action="store_true")
    args = parser.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if not args.bench7_only:
        t0 = time.perf_counter()
        print("[1/2] Running Bench 1-v2 (N=100, incl. 20 out-of-family non-superquadrics)...")
        b1 = run_bench1_v06(out, n_iters=120, n_workers=args.n_workers)
        print(f"  Bench 1-v2 done in {time.perf_counter()-t0:.1f}s")
        for k, v in b1["clean_aggregate_n100"].items():
            print(f"    {k}: IO={v['inside_outside_acc_pct']}, RMSE={v['surface_rmse_mm']:.2f}mm, uNorm={v['unsigned_normal_err_deg']:.2f}deg, FC5mm={v['false_contact_5mm_pct']:.2f}%")

    t1 = time.perf_counter()
    print("[2/2] Running Bench 7-v2 (N=100, unified 10-cam ray sensor + Ray-Carved TSDF)...")
    b7 = run_bench7_v06(out, n_iters=140, n_workers=args.n_workers)
    print(f"  Bench 7-v2 done in {time.perf_counter()-t1:.1f}s | TPR={b7['aggregate']['cavity_discovery_tpr_pct']:.1f}%, FPR={b7['aggregate']['cavity_discovery_fpr_pct']:.1f}% (env_fp={b7['aggregate']['envelope_matched_solid_fp']}/15), CavRec Physel={b7['aggregate']['hollow_physel_cavity_recall_pct']:.1f}% vs TSDF={b7['aggregate']['hollow_tsdf_cavity_recall_pct']:.1f}% vs Hull={b7['aggregate']['hollow_hull_cavity_recall_pct']:.1f}%")


if __name__ == "__main__":
    main()
