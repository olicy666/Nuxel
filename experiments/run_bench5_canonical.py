"""Benchmark 5: Deterministic canonicalization uniqueness, symmetry invariance, and cycle safety."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from physel3d.baselines.scenes import make_bench1_geometry_scenes
from physel3d.canonical import canonicalize_world
from physel3d.factory import make_hollow_vessel, randomize_world_symmetries
from physel3d.field import PhysicsField
from physel3d.interactions import JointEdge
from physel3d.primitives import GaussianParam, MaterialBelief, Physel, PhyselBody, quat_normalize
from physel3d.tokenizer import PhyselTokenizer
from physel3d.world import PhyselWorld


def _test_worlds() -> list[tuple[str, PhyselWorld]]:
    b1 = {s["name"]: s["world"] for s in make_bench1_geometry_scenes()}
    table = PhyselBody("table", "fixed", [Physel("top", [0, 0, -0.05], [1, 0, 0, 0], [0.7, 0.6, 0.05], [0.12, 0.12])])
    hollow_cup = make_hollow_vessel(
        "cup", "elastoplastic", (0.18, 0.05), 0.048, 0.06, 0.01,
        MaterialBelief(mass_kg=GaussianParam(0.26, 0.05), yield_force_n=GaussianParam(5.5, 0.8)),
    )
    hollow_bowl = make_hollow_vessel(
        "bowl", "rigid", (-0.16, -0.08), 0.072, 0.045, 0.012,
        MaterialBelief(mass_kg=GaussianParam(0.38, 0.04), yield_force_n=GaussianParam(15.0, 1.5)),
        is_bowl=True,
    )
    stacked_1 = PhyselBody("base", "rigid", [Physel("p0", [0.0, 0.0, 0.041], [1, 0, 0, 0], [0.08, 0.07, 0.04], [0.2, 0.2])])
    stacked_2 = PhyselBody("top", "rigid", [Physel("p0", [0.0, 0.0, 0.112], quat_normalize([0.92, 0, 0, 0.38]),
                                                   [0.05, 0.04, 0.03], [0.2, 0.2])])
    drw = PhyselBody("drawer", "articulated", [Physel("d", [0.0, -0.28, 0.09], [1, 0, 0, 0], [0.12, 0.09, 0.045], [0.15, 0.15])])
    combo = PhyselWorld(
        field=PhysicsField.moon(),
        bodies=[table, hollow_cup, hollow_bowl, drw],
        interactions=[JointEdge(
            eid="j0", pair=("table.top", "drawer.d"), joint_type="prismatic",
            axis=np.array([1.0, 0.0, 0.0]), anchor=np.zeros(3), limits=(0.0, 0.30),
            damping_belief=GaussianParam(2.2, 0.2), static_friction_belief=GaussianParam(2.0, 0.2),
        )],
    )
    # True bidirectional cyclic dependency pair (exercising Tarjan SCC condensation)
    cyc_a = PhyselBody("cyc_a", "rigid", [Physel("p0", [0.0, 0.0, 0.05], [1, 0, 0, 0], [0.06, 0.06, 0.05], [0.2, 0.2])])
    cyc_b = PhyselBody("cyc_b", "rigid", [Physel("p0", [0.14, 0.0, 0.052], [1, 0, 0, 0], [0.06, 0.05, 0.05], [0.2, 0.2])])
    cyc_world = PhyselWorld(
        bodies=[cyc_a, cyc_b],
        interactions=[
            JointEdge("j_ab", ("cyc_a.p0", "cyc_b.p0"), "prismatic", np.array([1.0, 0.0, 0.0]),
                      np.zeros(3), (0.0, 0.1), GaussianParam(1.0, 0.1), GaussianParam(1.0, 0.1)),
            JointEdge("j_ba", ("cyc_b.p0", "cyc_a.p0"), "prismatic", np.array([-1.0, 0.0, 0.0]),
                      np.zeros(3), (0.0, 0.1), GaussianParam(1.0, 0.1), GaussianParam(1.0, 0.1)),
        ],
    )
    return [
        ("rounded_box", b1["rounded_box"]),
        ("l_bracket", b1["l_bracket"]),
        ("hollow_cup_bowl_moon", combo),
        ("stacked_blocks", PhyselWorld(bodies=[table, stacked_1, stacked_2])),
        ("multi_body_desk", b1["multi_body_desk"]),
        ("cyclic_overlap_scc", cyc_world),
    ]


def run(out_dir: str = "results_v02", n_trials: int = 40) -> dict:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    tok = PhyselTokenizer(n_bins=256)
    rng = np.random.default_rng(2026)
    probe_pts = rng.uniform(-0.4, 0.4, size=(160, 3))

    scene_rows = []
    for name, world in _test_worlds():
        ref_canon = canonicalize_world(world, rename_bodies=True, rename_physels=True)
        ref_str = tok.encode_to_str(ref_canon, canonicalize=False)
        # Verify canonicalized world matches ORIGINAL uncanonicalized world geometry (union SDF over all bodies)
        orig_union_sdf = np.min(np.stack([b.sdf(probe_pts) for b in world.bodies], axis=0), axis=0)
        ref_union_sdf = np.min(np.stack([b.sdf(probe_pts) for b in ref_canon.bodies], axis=0), axis=0)
        max_sdf_err = float(np.max(np.abs(orig_union_sdf - ref_union_sdf)))
        raw_strs = set()
        canon_strs = set()
        raw_matches = 0
        canon_matches = 0
        t_start = time.perf_counter()

        for _ in range(int(n_trials)):
            perturbed = randomize_world_symmetries(world, rng)
            raw_s = tok.encode_to_str(perturbed, canonicalize=False)
            raw_strs.add(raw_s)
            if raw_s == ref_str:
                raw_matches += 1

            c_world = canonicalize_world(perturbed, rename_bodies=True, rename_physels=True)
            c_s = tok.encode_to_str(c_world, canonicalize=False)
            canon_strs.add(c_s)
            if c_s == ref_str:
                canon_matches += 1
            for b_ref, b_c in zip(ref_canon.bodies, c_world.bodies):
                err = float(np.max(np.abs(b_ref.sdf(probe_pts) - b_c.sdf(probe_pts))))
                max_sdf_err = max(max_sdf_err, err)

        elapsed_ms = 1000.0 * (time.perf_counter() - t_start) / max(int(n_trials), 1)
        scene_rows.append({
            "scene_id": name,
            "n_trials": int(n_trials),
            "uncanon_unique_forms": len(raw_strs),
            "canon_unique_forms": len(canon_strs),
            "uncanon_match_pct": float(100.0 * raw_matches / n_trials),
            "canon_match_pct": float(100.0 * canon_matches / n_trials),
            "max_sdf_invariance_err_m": float(max_sdf_err),
            "ms_per_world": float(elapsed_ms),
        })

    aggregate = {
        "total_trials": int(n_trials * len(scene_rows)),
        "uncanon_mean_unique_forms": float(np.mean([r["uncanon_unique_forms"] for r in scene_rows])),
        "canon_mean_unique_forms": float(np.mean([r["canon_unique_forms"] for r in scene_rows])),
        "uncanon_match_pct": float(np.mean([r["uncanon_match_pct"] for r in scene_rows])),
        "canon_match_pct": float(np.mean([r["canon_match_pct"] for r in scene_rows])),
        "worst_sdf_invariance_err_m": float(max(r["max_sdf_invariance_err_m"] for r in scene_rows)),
        "mean_ms_per_world": float(np.mean([r["ms_per_world"] for r in scene_rows])),
    }
    result = {"benchmark": "bench5_canonicalization", "scenes": scene_rows, "aggregate": aggregate}
    (out_path / "bench5_canonical.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="results_v02")
    parser.add_argument("--n-trials", type=int, default=40)
    args = parser.parse_args()
    run(args.out_dir, args.n_trials)


if __name__ == "__main__":
    main()
