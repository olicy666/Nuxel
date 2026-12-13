"""Benchmark 1: geometry fidelity and representation compactness."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np

from physel3d.baselines.representations import (
    BlenderCodeRep,
    Gaussian3DRep,
    MeshRep,
    PointCloudRep,
    StaticURDFRep,
    VoxelRep,
    evaluate_geometry_representation,
)
from physel3d.baselines.scenes import make_bench1_geometry_scenes
from physel3d.fitting import FitConfig, fit_physel_body
from physel3d.world import PhyselWorld


class _FittedRepresentation:
    def __init__(self, body):
        self.body = body
        self.world = PhyselWorld(bodies=[body])

    def sdf(self, points):
        return self.body.sdf(points)

    def sdf_and_normal(self, points):
        return self.body.sdf_and_normal(points)

    def primitive_count(self):
        return len(self.body.physels)

    def byte_size(self):
        return self.world.byte_size()

    def estimated_tokens(self):
        return int(self.world.token_estimate()["estimated_tokens"])


class _FullWorldPhyselRep:
    def __init__(self, world: PhyselWorld):
        self.world = world

    def primitive_count(self):
        return int(self.world.primitive_count())

    def byte_size(self):
        return int(self.world.byte_size())

    def estimated_tokens(self):
        return int(self.world.token_estimate()["estimated_tokens"])


def _metrics(rep, scene):
    """Evaluate strictly on held-out eval_* observation split (disjoint from fitting train split)."""
    return evaluate_geometry_representation(
        rep,
        scene["gt_body"],
        surface_points=scene["eval_surface_points"],
        surface_normals=scene["eval_surface_normals"],
        interior_points=scene["eval_interior_points"],
        exterior_points=scene["eval_exterior_points"],
        free_space_points=scene["eval_free_space_points"],
    )


def _full_scene_compactness(desk_world: PhyselWorld, backend: str, n_iters: int) -> dict:
    """Apples-to-apples compactness across ALL 5 bodies of multi_body_desk."""
    import trimesh

    all_pts, all_norms, body_meshes, fitted_bodies = [], [], [], []
    for idx, body in enumerate(desk_world.bodies):
        pts, norms = body.physels[0].sample_surface(240, seed=100 + idx)
        all_pts.append(pts)
        all_norms.append(norms)
        body_meshes.append(trimesh.PointCloud(pts).convex_hull)
        fit = fit_physel_body(
            pts,
            body_id=body.id,
            regime=body.regime,
            surface_normals=norms,
            config=FitConfig(n_physels=len(body.physels), n_iters=int(n_iters)),
            backend=backend,
            initial_belief=copy.deepcopy(body.physels[0].belief),
        )
        fitted_body = fit.body
        fitted_body.container_id = body.container_id
        fitted_body.fill_ratio_belief = copy.deepcopy(body.fill_ratio_belief)
        fitted_bodies.append(fitted_body)

    scene_pts = np.vstack(all_pts)
    scene_norms = np.vstack(all_norms)
    scene_free = scene_pts + scene_norms * 0.04
    combined_mesh = trimesh.util.concatenate(body_meshes)
    fitted_world = PhyselWorld(
        field=copy.deepcopy(desk_world.field),
        bodies=fitted_bodies,
        interactions=copy.deepcopy(desk_world.interactions),
    )

    desk_reps = {
        "PointCloud": PointCloudRep.from_surface(scene_pts, normals=None),
        "Voxel (1.5cm)": VoxelRep.from_surface(scene_pts, voxel_size=0.015),
        "Mesh (Per-Body Hulls)": MeshRep.from_surface(scene_pts, gt_mesh=combined_mesh),
        "3DGS (6000 splats)": Gaussian3DRep.from_observations(
            scene_pts, scene_norms, n_gaussians=1200 * len(desk_world.bodies), floater_ratio=0.0
        ),
        "Static URDF": StaticURDFRep.from_world(desk_world),
        "Blender Code": BlenderCodeRep.from_world(desk_world),
        "Physel-3D (Fitted World)": _FullWorldPhyselRep(fitted_world),
    }
    return {
        name: {
            "primitive_count": int(rep.primitive_count()),
            "byte_size": int(rep.byte_size()),
            "estimated_tokens": int(rep.estimated_tokens()),
        }
        for name, rep in desk_reps.items()
    }


def run(out_dir="results", backend="auto", n_iters=160):
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    scenes = make_bench1_geometry_scenes()
    scene_results = []
    corrupted_results = []
    for s_idx, scene in enumerate(scenes):
        points = scene["surface_points"]
        normals = scene["surface_normals"]
        free = scene["free_space_points"]
        # Clean held-out comparison (zero circular floater injection)
        reps = {
            "PointCloud": PointCloudRep.from_surface(points, normals=None),
            "Voxel (1.5cm)": VoxelRep.from_surface(points, voxel_size=0.015),
            "Mesh (ConvexHull)": MeshRep.from_surface(points),
            "3DGS (Clean, 1200 splats)": Gaussian3DRep.from_observations(
                points, normals, n_gaussians=1200, floater_ratio=0.0, seed=s_idx
            ),
        }
        fit = fit_physel_body(
            points,
            surface_normals=normals,
            free_space_points=free,
            config=FitConfig(n_physels=scene["n_fit_physels"], n_iters=int(n_iters)),
            backend=backend,
        )
        reps["Physel-3D (Fitted)"] = _FittedRepresentation(fit.body)
        scene_results.append({
            "scene_id": scene["name"],
            "metrics": {name: _metrics(rep, scene) for name, rep in reps.items()},
            "fit": {
                "backend": fit.backend,
                "fit_time_s": fit.fit_time_s,
                "surface_rmse": fit.surface_rmse,
                "normal_error_deg": fit.normal_error_deg,
                "free_space_violation_rate": fit.free_space_violation_rate,
            },
        })

        # Shared input-corruption stress test: BOTH 3DGS and Physel-3D receive identical 3% off-surface outliers
        rng = np.random.default_rng(7000 + s_idx)
        lo, hi = points.min(axis=0), points.max(axis=0)
        span = np.maximum(hi - lo, 0.05)
        n_outliers = max(8, int(round(0.03 * len(points))))
        cand = rng.uniform(lo - 0.6 * span, hi + 0.6 * span, size=(n_outliers * 8, 3))
        d_gt = scene["gt_body"].sdf(cand)
        outliers = cand[d_gt > 0.03][:n_outliers]
        if len(outliers) < n_outliers:
            outliers = cand[:n_outliers]
        outlier_normals = rng.normal(size=(len(outliers), 3))
        outlier_normals /= np.maximum(np.linalg.norm(outlier_normals, axis=1, keepdims=True), 1e-12)

        corrupted_pts = np.vstack((points, outliers))
        corrupted_norms = np.vstack((normals, outlier_normals))
        # Equal-corruption protocol: BOTH 3DGS and Physel-3D receive the EXACT same corrupted point set & ratio
        gs_corr = Gaussian3DRep.from_observations(
            corrupted_pts, corrupted_norms, n_gaussians=1200, floater_ratio=0.0, seed=s_idx,
        )
        fit_corr = fit_physel_body(
            corrupted_pts,
            surface_normals=corrupted_norms,
            free_space_points=free,
            config=FitConfig(n_physels=scene["n_fit_physels"], n_iters=int(n_iters)),
            backend=backend,
        )
        corrupted_results.append({
            "scene_id": scene["name"],
            "n_outliers": int(len(outliers)),
            "metrics": {
                "3DGS (3% Shared Outliers)": _metrics(gs_corr, scene),
                "Physel-3D (3% Shared Outliers)": _metrics(_FittedRepresentation(fit_corr.body), scene),
            },
        })

    desk = next(item for item in scenes if item["name"] == "multi_body_desk")
    compactness = _full_scene_compactness(desk["world"], backend=backend, n_iters=int(n_iters))

    names = list(scene_results[0]["metrics"].keys())
    aggregate = {
        name: {
            key: float(np.mean([item["metrics"][name][key] for item in scene_results]))
            for key in scene_results[0]["metrics"][name]
        }
        for name in names
    }
    corr_names = list(corrupted_results[0]["metrics"].keys())
    corrupted_aggregate = {
        name: {
            key: float(np.mean([item["metrics"][name][key] for item in corrupted_results]))
            for key in corrupted_results[0]["metrics"][name]
        }
        for name in corr_names
    }
    result = {
        "benchmark": "bench1_geometry",
        "protocol": "held_out_eval_split_plus_shared_corruption_stress",
        "backend": backend,
        "n_iters": int(n_iters),
        "scenes": scene_results,
        "aggregate_mean": aggregate,
        "shared_corruption_stress": {
            "scenes": corrupted_results,
            "aggregate_mean": corrupted_aggregate,
        },
        "full_scene_compactness": compactness,
    }
    (out_path / "bench1_geometry.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--backend", default="auto", choices=("auto", "numpy", "torch"))
    parser.add_argument("--n-iters", type=int, default=160)
    args = parser.parse_args()
    run(args.out_dir, args.backend, args.n_iters)


if __name__ == "__main__":
    main()
