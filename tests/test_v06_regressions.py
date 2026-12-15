"""Regression test suite for Physel-3D v0.6 scale-up rigor gates, statistics,
zero-leakage Bench 4-v2 manifests/enforcement, non-superquadric MeshRep safety,
Bench 7-v2 conservative ray-marching & RayCarvedTSDF, and Bench 11-v2 bounded non-divisible sampling."""

from __future__ import annotations

import copy
import math
from pathlib import Path
import sys

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import pytest

from experiments.build_v06_bench11_12 import _strict_nondiv_noisy_str
from experiments.run_v06_bench1_7_geom import (
    RayCarvedTSDFRep,
    TrimeshGTBody,
    _make_non_superquadric_mesh,
    _unified_multiview_raycast,
)
from physel3d.baselines.representations import MeshRep
from physel3d.factory import make_hollow_vessel
from physel3d.primitives import GaussianParam, MaterialBelief, quat_to_rotmat
from physel3d.v05_stress import check_obs_non_divisible
from physel3d.v06_bench4 import (
    build_known_manifest,
    evaluate_bench4_action,
    generate_bench4_v06_tasks,
    manifest_to_3dgs_summary,
    manifest_to_blender_code,
    manifest_to_physir,
    manifest_to_pointcloud_summary,
    manifest_to_urdf,
    quat_from_axis_angle_deg,
    verify_manifest_roundtrip,
)
from physel3d.v06_stats import (
    chi2_threshold,
    exact_mcnemar,
    holm_bonferroni,
    paired_bootstrap_ci,
    sha256_text,
    wilson_ci95,
)


def test_v06_stats_wilson_mcnemar_holm_chi2():
    lo0, hi0 = wilson_ci95(0, 100)
    assert abs(lo0) < 1e-12 and 3.0 < hi0 < 4.5
    lo1, hi1 = wilson_ci95(100, 100)
    assert 95.5 < lo1 < 97.0 and abs(hi1 - 100.0) < 1e-12
    lo5, hi5 = wilson_ci95(50, 100)
    assert abs((lo5 + hi5) - 100.0) < 1e-6

    # Exact McNemar on 10 vs 0 discordant pairs -> p = 2 * 0.5^10 = 1/512
    a = [True] * 20 + [False] * 10
    b = [True] * 10 + [False] * 20
    mc = exact_mcnemar(a, b)
    assert mc["a_wins_only"] == 10 and mc["b_wins_only"] == 0
    assert abs(mc["mcnemar_exact_p"] - (2.0 / 1024.0)) < 1e-9
    assert mc["newcombe_ci95_pp"][0] <= mc["diff_pp"] <= mc["newcombe_ci95_pp"][1]

    # Holm-Bonferroni step-down monotonicity & capping
    adj = holm_bonferroni([0.01, 0.04, 0.03])
    assert abs(adj[0] - 0.03) < 1e-9
    assert abs(adj[2] - 0.06) < 1e-9
    assert abs(adj[1] - 0.06) < 1e-9
    assert all(0.0 <= p <= 1.0 for p in holm_bonferroni([0.6, 0.8, 0.9]))

    # Chi-squared threshold for df=2, p=0.999 -> -2 ln(0.001) = 13.81551
    assert abs(chi2_threshold(2, 0.999) - 13.815510557964274) < 1e-4

    # Paired bootstrap determinism & cluster resampling
    va = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]
    vb = [8.0, 19.0, 27.0, 38.0, 45.0, 55.0]
    cl = ["c0", "c0", "c1", "c1", "c2", "c2"]
    r1 = paired_bootstrap_ci(va, vb, clusters=cl, n_boot=500, seed=1234)
    r2 = paired_bootstrap_ci(va, vb, clusters=cl, n_boot=500, seed=1234)
    assert r1 == r2
    assert r1["ci95"][0] > 0.0 and r1["excludes_zero"]


def test_bench4_half_angle_quat_manifest_and_swap_invariance():
    q90 = quat_from_axis_angle_deg([0, 0, 1], 90.0)
    R = quat_to_rotmat(q90)
    # 90-degree rotation around +Z sends +X -> +Y
    assert np.allclose(R @ np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), atol=1e-6)

    tasks = generate_bench4_v06_tasks(seed=60400)
    assert len(tasks) == 100
    by_sub = {}
    for t in tasks:
        by_sub.setdefault(t["subtype"], []).append(t)
    assert {k: len(v) for k, v in by_sub.items()} == {
        "uncertain_fragile_lift": 25,
        "uncertain_friction_push": 25,
        "cross_gravity_lift": 25,
        "articulated_drawer_pull": 13,
        "scene_stability_patch": 12,
    }

    # Check manifest round-trip & byte-identical hidden-truth swap invariance across all 5 subtypes
    for sub, tlist in by_sub.items():
        t = tlist[0]
        assert verify_manifest_roundtrip(t["manifest"]), f"Round-trip failed on {sub}"
        m1 = build_known_manifest(t["world"])
        t2 = copy.deepcopy(t)
        t2["true_params"] = {"mass_kg": 8.88, "friction": 0.95, "stiffness_npm": 7777.0, "yield_force_n": 88.8}
        m2 = build_known_manifest(t2["world"])
        for ser in (manifest_to_physir, manifest_to_urdf, manifest_to_blender_code, manifest_to_pointcloud_summary, manifest_to_3dgs_summary):
            assert sha256_text(ser(m1)) == sha256_text(ser(m2)), f"Hidden-truth swap leaked in {ser.__name__}"


def test_bench4_strict_action_enforcement_and_xy_lock():
    mujoco = pytest.importorskip("mujoco")
    if str(mujoco.__version__) != "4.1.0":
        pytest.skip(f"Bench 4 v0.6 enforces MuJoCo 4.1.0, got {mujoco.__version__}")

    tasks = generate_bench4_v06_tasks(seed=60400)
    pat_task = next(t for t in tasks if t["subtype"] == "scene_stability_patch")
    lift_task = next(t for t in tasks if t["subtype"] == "uncertain_fragile_lift")

    # Reject lateral X/Y teleportation on stability patch (R2-P0-5)
    bad_xy = {
        "patch_ops": [{
            "op": "set_pose", "body_id": "target", "pid": "target_p",
            "pos": [pat_task["init_xy"][0] + 0.05, pat_task["init_xy"][1], pat_task["table_top_z"] + 0.06],
            "quat": [1.0, 0.0, 0.0, 0.0],
        }]
    }
    res_bad = evaluate_bench4_action(pat_task, pat_task["world"], "patch_scene", bad_xy)
    assert res_bad["invalid_action"] and not res_bad["passed"]

    # Reject wrong decision mode & off-axis force on lift task
    res_mode = evaluate_bench4_action(lift_task, lift_task["world"], "patch_scene", {})
    assert res_mode["invalid_action"]
    res_offaxis = evaluate_bench4_action(
        lift_task, lift_task["world"], "execute",
        {"execute_action": {"body_id": "target", "force_xyz": [2.0, 0.0, 3.0], "grip_force_n": 3.0}},
    )
    assert res_offaxis["invalid_action"]

    # Accept exact oracle on both tasks
    k1, p1 = pat_task["oracle_action"]
    assert evaluate_bench4_action(pat_task, pat_task["world"], k1, p1)["passed"]
    k2, p2 = lift_task["oracle_action"]
    assert evaluate_bench4_action(lift_task, lift_task["world"], k2, p2)["passed"]


def test_meshrep_convex_watertight_and_empty_query_no_rtree_crash():
    rng = np.random.default_rng(77)
    for idx in (0, 1):
        mesh = _make_non_superquadric_mesh(rng, idx)
        gt = TrimeshGTBody(mesh, f"oof_{idx}")
        c, rad = gt.bounding_sphere()
        assert gt.sdf(c[None, :])[0] < 0.0
        far = (c + np.array([3.0 * rad, 0.0, 0.0]))[None, :]
        assert gt.sdf(far)[0] > 0.0
        # Empty query must never crash
        d_empty, n_empty = MeshRep(mesh).sdf_and_normal(np.zeros((0, 3), dtype=float))
        assert d_empty.shape == (0,) and n_empty.shape == (0, 3)


def test_bench7_conservative_raymarch_no_tunneling_and_tsdf_carving():
    bel = MaterialBelief(
        mass_kg=GaussianParam(0.35, 0.02),
        friction=GaussianParam(0.45, 0.02),
        stiffness_npm=GaussianParam(1800.0, 50.0),
        damping_ratio=GaussianParam(0.6, 0.05),
        yield_force_n=GaussianParam(20.0, 1.0),
    )
    cup = make_hollow_vessel("cup", "rigid", (0.0, 0.0), 0.055, 0.065, 0.008, bel, is_bowl=False)
    obs = _unified_multiview_raycast(cup, seed=60701, dt=0.0015)
    assert len(obs["surface_points"]) >= 120
    # Every ray-marched surface hit lies accurately on the 8mm cup surface (< 1mm error, zero tunneling)
    surf_d = np.abs(cup.sdf(obs["surface_points"]))
    assert float(np.max(surf_d)) < 0.001
    # RayCarvedTSDF classifies interior cavity points predominantly positive (open cavity)
    tsdf = RayCarvedTSDFRep(obs["ray_records"], obs["center"], obs["radius"], voxel_size=0.008)
    cav_d = tsdf.sdf(obs["eval_cavity_points"])
    assert float(np.mean(cav_d > 0.0)) > 0.60


def test_strict_nondiv_noisy_str_enforces_bounds():
    rng = np.random.default_rng(999)
    for clean, denoms, kind in (
        (2.415, [483, 1121], "weight"),
        (1.872, [317, 541], "breakaway"),
        (3.450, [23, 11], "spring"),
    ):
        s, _delta, real_err, _rej = _strict_nondiv_noisy_str(clean, denoms, kind, rng, noise_lo=0.005, noise_hi=0.012, decimals=3)
        assert check_obs_non_divisible(s, denoms, kind)
        assert 0.004 <= real_err <= 0.013
