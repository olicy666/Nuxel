"""Benchmark 7: Adaptive Auto-LOD & CSG cavity reconstruction + RLVR MuJoCo corpus factory."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from physel3d.baselines.representations import MeshRep
from physel3d.bridges.blender_bridge import render_with_bpy
from physel3d.factory import generate_verified_corpus, make_hollow_vessel
from physel3d.fitting import fit_physel_body_adaptive
from physel3d.primitives import GaussianParam, MaterialBelief, Physel, PhyselBody
from physel3d.world import PhyselWorld


def _sample_csg_body(body: PhyselBody, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed + 19)
    raw = np.vstack([p.sample_surface(220, seed=seed + 13 * i)[0] for i, p in enumerate(body.physels)])
    d_raw, n_raw = body.sdf_and_normal(raw)
    surf_mask = np.abs(d_raw) < 0.008
    surf_pts = raw[surf_mask]
    surf_norms = n_raw[surf_mask]

    center, radius = body.bounding_sphere()
    interior, exterior, free, cavity_pts = [], [], [], []
    cav = next((p for p in body.physels if p.sign < 0), None)
    attempts = 0
    while (len(interior) < 160 or len(exterior) < 160 or len(free) < 160) and attempts < 6000:
        attempts += 1
        cand = center + rng.uniform(-2.0, 2.0, size=(64, 3)) * radius
        d = body.sdf(cand)
        if len(interior) < 160:
            interior.extend(cand[d < -0.002])
        if len(exterior) < 160:
            exterior.extend(cand[d > 0.008])
        if len(free) < 160:
            free.extend(cand[d > 0.025])
        if cav is not None and len(cavity_pts) < 120:
            dc = cav.sdf(cand)
            cavity_pts.extend(cand[(dc < -0.004) & (d > 0.003)])

    return {
        "surface_points": np.asarray(surf_pts, dtype=float),
        "surface_normals": np.asarray(surf_norms, dtype=float),
        "interior_points": np.asarray(interior[:160], dtype=float),
        "exterior_points": np.asarray(exterior[:160], dtype=float),
        "free_space_points": np.asarray(free[:160], dtype=float),
        "cavity_points": np.asarray(cavity_pts[:120], dtype=float) if cavity_pts else np.zeros((0, 3)),
    }


def _auto_lod_shapes() -> list[tuple[str, PhyselBody]]:
    box = PhyselBody("rounded_box", "rigid", [Physel("p0", [0, 0, 0.08], [1, 0, 0, 0], [0.12, 0.09, 0.07], [0.22, 0.22])])
    l_br = PhyselBody("l_bracket", "rigid", [
        Physel("p0", [-0.07, 0.0, 0.11], [1, 0, 0, 0], [0.045, 0.055, 0.11], [0.2, 0.2]),
        Physel("p1", [0.04, 0.0, 0.04], [1, 0, 0, 0], [0.11, 0.055, 0.04], [0.2, 0.2]),
    ])
    t_blk = PhyselBody("t_block", "rigid", [
        Physel("p0", [0.0, 0.0, 0.12], [1, 0, 0, 0], [0.12, 0.045, 0.035], [0.2, 0.2]),
        Physel("p1", [0.0, 0.0, 0.05], [1, 0, 0, 0], [0.04, 0.045, 0.07], [0.2, 0.2]),
    ])
    cup = make_hollow_vessel(
        "hollow_cup", "elastoplastic", (0.0, 0.0), 0.052, 0.062, 0.011,
        MaterialBelief(mass_kg=GaussianParam(0.26, 0.03), yield_force_n=GaussianParam(6.0, 0.8)),
        is_bowl=False,
    )
    bowl = make_hollow_vessel(
        "hollow_bowl", "rigid", (0.0, 0.0), 0.072, 0.046, 0.012,
        MaterialBelief(mass_kg=GaussianParam(0.36, 0.03), yield_force_n=GaussianParam(14.0, 1.2)),
        is_bowl=True,
    )
    return [("rounded_box", box), ("l_bracket", l_br), ("t_block", t_blk), ("hollow_cup", cup), ("hollow_bowl", bowl)]


def run(
    out_dir: str = "results_v02",
    backend: str = "auto",
    n_iters: int = 180,
    n_train: int = 1200,
    n_test: int = 48,
) -> dict:
    out_path = Path(out_dir)
    render_dir = out_path / "renders_v02"
    render_dir.mkdir(parents=True, exist_ok=True)

    # Part A: Adaptive Auto-LOD + CSG cavity discovery
    shape_rows = []
    for idx, (name, gt_body) in enumerate(_auto_lod_shapes()):
        obs = _sample_csg_body(gt_body, seed=10 + idx)
        res = fit_physel_body_adaptive(
            obs["surface_points"],
            body_id=name,
            regime=gt_body.regime,
            surface_normals=obs["surface_normals"],
            free_space_points=obs["free_space_points"],
            max_physels=3,
            rmse_tol=0.005,
            n_iters=int(n_iters),
            backend=backend,
            allow_cavities=True,
            canonicalize=True,
            seed=idx,
        )
        q_io = np.vstack([obs["interior_points"], obs["exterior_points"]])
        gt_in = gt_body.sdf(q_io) < 0.0
        pr_in = res.body.sdf(q_io) < 0.0
        io_acc = float(100.0 * np.mean(gt_in == pr_in))

        cav_acc = None
        hull_cav_acc = None
        if len(obs["cavity_points"]) > 0:
            cav_acc = float(100.0 * np.mean(res.body.sdf(obs["cavity_points"]) > 0.0))
            hull = MeshRep.from_surface(obs["surface_points"])
            hull_cav_acc = float(100.0 * np.mean(hull.sdf(obs["cavity_points"]) > 0.0))

        blender_info = None
        if name in ("hollow_cup", "hollow_bowl"):
            try:
                table = PhyselBody("table", "fixed", [Physel("p0", [0, 0, -0.05], [1, 0, 0, 0], [0.4, 0.4, 0.05], [0.12, 0.12])])
                w_ren = PhyselWorld(bodies=[table, res.body])
                blender_info = render_with_bpy(
                    w_ren,
                    str(render_dir / f"blender_csg_{name}.png"),
                    str(render_dir / f"blender_csg_{name}.blend"),
                    samples=24,
                    resolution=(480, 360),
                )
            except (ImportError, RuntimeError) as exc:
                blender_info = {"status": "unavailable", "error": str(exc)}

        shape_rows.append({
            "shape_id": name,
            "gt_physels": len(gt_body.physels),
            "gt_has_cavity": any(p.sign < 0 for p in gt_body.physels),
            "discovered_physels": len(res.body.physels),
            "discovered_cavity": any(p.sign < 0 for p in res.body.physels),
            "inside_outside_acc_pct": io_acc,
            "cavity_interior_acc_pct": cav_acc,
            "mesh_convex_hull_cavity_acc_pct": hull_cav_acc,
            "surface_rmse_mm": float(1000.0 * res.surface_rmse),
            "normal_error_deg": float(res.normal_error_deg),
            "free_space_violation_pct": float(100.0 * res.free_space_violation_rate),
            "fit_time_s": float(res.fit_time_s),
            "backend": res.backend,
            "blender_csg": blender_info,
        })

    # Part B: RLVR MuJoCo-verified corpus generation & strict disjoint split export
    train_records, train_stats = generate_verified_corpus(
        int(n_train), split="train", seed=2026, n_bins=256, verify_with_mujoco=True, n_workers=8
    )
    train_hashes = {r["hash"] for r in train_records}
    test_records, test_stats = generate_verified_corpus(
        int(n_test), split="test", seed=90001, n_bins=256, verify_with_mujoco=True, exclude_hashes=train_hashes, n_workers=8
    )
    test_hashes = {r["hash"] for r in test_records}
    overlap = len(train_hashes & test_hashes)

    with open(out_path / "corpus_train.jsonl", "w", encoding="utf-8") as f:
        for r in train_records:
            f.write(json.dumps(r) + "\n")
    with open(out_path / "corpus_test.jsonl", "w", encoding="utf-8") as f:
        for r in test_records:
            f.write(json.dumps(r) + "\n")

    cav_rows = [r for r in shape_rows if r["cavity_interior_acc_pct"] is not None]
    aggregate = {
        "mean_inside_outside_acc_pct": float(np.mean([r["inside_outside_acc_pct"] for r in shape_rows])),
        "mean_surface_rmse_mm": float(np.mean([r["surface_rmse_mm"] for r in shape_rows])),
        "mean_normal_error_deg": float(np.mean([r["normal_error_deg"] for r in shape_rows])),
        "mean_cavity_interior_acc_pct": float(np.mean([r["cavity_interior_acc_pct"] for r in cav_rows])) if cav_rows else None,
        "mean_mesh_hull_cavity_acc_pct": float(np.mean([r["mesh_convex_hull_cavity_acc_pct"] for r in cav_rows])) if cav_rows else None,
        "cavity_discovery_rate_pct": float(100.0 * np.mean([r["discovered_cavity"] == r["gt_has_cavity"] for r in shape_rows])),
        "factory_train_stats": train_stats,
        "factory_test_stats": test_stats,
        "train_test_canonical_hash_overlap": overlap,
    }
    result = {"benchmark": "bench7_autolod_and_factory", "shapes": shape_rows, "aggregate": aggregate}
    (out_path / "bench7_autolod_factory.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="results_v02")
    parser.add_argument("--backend", default="auto")
    parser.add_argument("--n-iters", type=int, default=180)
    parser.add_argument("--n-train", type=int, default=1200)
    parser.add_argument("--n-test", type=int, default=48)
    args = parser.parse_args()
    run(args.out_dir, args.backend, args.n_iters, args.n_train, args.n_test)


if __name__ == "__main__":
    main()
