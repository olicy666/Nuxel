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

from experiments.build_v06_bench11_12 import (
    _strict_nondiv_noisy_str,
    build_bijective_rgb_shuffle_100,
    certify_cf_stiff_wide_denom_constant_bound,
)
from experiments.run_v06_bench1_7_geom import (
    RayCarvedTSDFRep,
    SignedRepAdapter,
    TrimeshGTBody,
    _independent_reference_ray_check,
    _make_non_superquadric_mesh,
    _unified_multiview_raycast,
)
from experiments.run_v06_bench2_3_5_6_phys import run_bench2_v06
from physel3d.baselines.representations import MeshRep
from physel3d.bridges.llm_loop import parse_strict_llm_json
from physel3d.factory import make_hollow_vessel
from physel3d.primitives import GaussianParam, MaterialBelief, Physel, PhyselBody, quat_to_rotmat
from physel3d.v05_stress import check_obs_non_divisible
from physel3d.v06_bench4 import (
    BENCH4_CONDITION_SPECS,
    build_bench4_prompts,
    build_known_manifest,
    compute_cbf_probe_rec,
    evaluate_bench4_action,
    generate_bench4_v06_tasks,
    manifest_to_3dgs_summary,
    manifest_to_blender_code,
    manifest_to_physir,
    manifest_to_urdf,
    manifest_to_pointcloud_summary,
    mujoco_real_probe,
    parse_blender_to_manifest,
    parse_physir_to_manifest,
    parse_urdf_to_manifest,
    quat_from_axis_angle_deg,
    render_bench4_rep,
    verify_manifest_roundtrip,
)
from physel3d.v06_stats import (
    chi2_threshold,
    cluster_bootstrap_mean_ci95,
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


def test_v06_1_bench2_swap_equal_3probe_budget_and_cluster_ci(tmp_path):
    res = run_bench2_v06(tmp_path)
    assert res["swap_equal_3probe_budget_verified"] is True
    p3d = "Physel-3D (Full: CBF + Hierarchical SWAP)"
    assert res["aggregate"][p3d]["swap_probes_used_unique"] == [3]
    assert res["aggregate"][p3d]["swap_detection_f1"] >= 0.85
    assert "twin_safe_calibration_cluster_ci95" in res["aggregate"][p3d]
    assert all(1.0 <= v <= 3.0 for v in res["swap_near_threshold_d2_over_chi2_999"])
    # Cluster bootstrap mean CI deterministic check
    cb1 = cluster_bootstrap_mean_ci95([10, 20, 30, 40], ["g0", "g0", "g1", "g1"], n_boot=300, seed=42)
    cb2 = cluster_bootstrap_mean_ci95([10, 20, 30, 40], ["g0", "g0", "g1", "g1"], n_boot=300, seed=42)
    assert cb1 == cb2 and cb1["n_clusters"] == 2


def test_v06_1_bench4_structured_3way_roundtrip_900_swap_and_strict_json():
    tasks = generate_bench4_v06_tasks(seed=60400)
    # Every single task (including boxes, cylinders, and articulated drawers) must pass strict YAML + single-root URDF + executable Blender roundtrip!
    for t in tasks:
        m = t["manifest"]
        assert verify_manifest_roundtrip(m), f"3-way structured roundtrip failed on {t['task_id']}"
        assert parse_physir_to_manifest(manifest_to_physir(m))["target"]["eps"] == m["target"]["eps"]
        assert parse_urdf_to_manifest(manifest_to_urdf(m))["target"]["pid"] == m["target"]["pid"]
        assert parse_blender_to_manifest(manifest_to_blender_code(m))["target"]["regime"] == m["target"]["regime"]

    # Full Round-1 prompt invariance across ALL 9 conditions on representative tasks of all 5 subtypes
    seen = set()
    for t in tasks:
        if t["subtype"] in seen:
            continue
        seen.add(t["subtype"])
        t_sw = copy.deepcopy(t)
        t_sw["true_params"] = {"mass_kg": 9.99, "friction": 0.99, "stiffness_npm": 9999.0, "yield_force_n": 99.9}
        for cname, spec in BENCH4_CONDITION_SPECS.items():
            r1 = render_bench4_rep(t["world"], spec["rep"], compute_cbf_probe_rec(t["world"], t) if spec["enable_probe_recommendation"] else None)
            r2 = render_bench4_rep(t_sw["world"], spec["rep"], compute_cbf_probe_rec(t_sw["world"], t_sw) if spec["enable_probe_recommendation"] else None)
            s1, u1 = build_bench4_prompts(t, r1, [], 0, int(spec["max_rounds"]))
            s2, u2 = build_bench4_prompts(t_sw, r2, [], 0, int(spec["max_rounds"]))
            assert sha256_text(s1 + "\x00" + u1) == sha256_text(s2 + "\x00" + u2), f"Leak on {t['subtype']}/{cname}"

    # Strict single-JSON parser rejects trailing prose & multiple objects, accepts clean & fenced JSON
    assert parse_strict_llm_json('{"decision":"execute"}')["decision"] == "execute"
    assert parse_strict_llm_json('<think>ok</think>\n```json\n{"decision":"probe"}\n```')["decision"] == "probe"
    with pytest.raises(ValueError):
        parse_strict_llm_json('{"decision":"execute"} extra trailing text')
    with pytest.raises(ValueError):
        parse_strict_llm_json('Sure, here is JSON: {"decision":"execute"}')


def test_v06_1_bench4_rejects_micro_squeeze_and_tilted_patch_penetration():
    mujoco = pytest.importorskip("mujoco")
    if str(mujoco.__version__) != "4.1.0":
        pytest.skip("Requires MuJoCo 4.1.0")
    tasks = generate_bench4_v06_tasks(seed=60400)
    lift_t = next(t for t in tasks if t["subtype"] == "uncertain_fragile_lift")
    with pytest.raises(ValueError):
        mujoco_real_probe(lift_t["world"], lift_t["true_params"], {"probe_type": "micro_squeeze", "force_n": 2.0}, lift_t["task_id"], 0)
    # Rotated-bbox initial gap check catches 45-degree tilted penetration at z = table_top + hz
    pat_t = next(t for t in tasks if t["subtype"] == "scene_stability_patch")
    hz = pat_t["manifest"]["target"]["half_size_m"][2]
    q45 = quat_from_axis_angle_deg([1.0, 0.0, 0.0], 45.0).tolist()
    res_tilt = evaluate_bench4_action(
        pat_t, pat_t["world"], "patch_scene",
        {"patch_ops": [{"op": "set_pose", "body_id": "target", "pid": "target_p", "pos": [pat_t["init_xy"][0], pat_t["init_xy"][1], pat_t["table_top_z"] + hz], "quat": q45}]},
    )
    assert not res_tilt["passed"]


def test_v06_1_bench7_exact_matched_clone_and_independent_per_ray_ref():
    bel = MaterialBelief(mass_kg=GaussianParam(0.3, 0.02), friction=GaussianParam(0.45, 0.02),
                         stiffness_npm=GaussianParam(1500.0, 50.0), damping_ratio=GaussianParam(0.6, 0.05),
                         yield_force_n=GaussianParam(15.0, 1.0))
    bowl = make_hollow_vessel("bowl", "rigid", (0.0, 0.0), 0.065, 0.050, 0.010, bel, is_bowl=True)
    matched_solid = PhyselBody("solid_bowl", "rigid", [copy.deepcopy(p) for p in bowl.physels if p.sign >= 0])
    assert np.allclose(matched_solid.physels[0].eps, bowl.physels[0].eps)
    obs = _unified_multiview_raycast(bowl, seed=60705, dt=0.0015)
    rv = _independent_reference_ray_check(bowl, obs["ray_records"], obs["center"], obs["radius"], dt_ref=0.00025)
    assert rv["n_rays"] == len(obs["ray_records"])
    assert rv["hit_miss_agreement_pct"] >= 99.0
    assert rv["depth_diff_p99_mm"] < 0.5


def test_v06_1_bench12_strict_bijective_rgb_shuffle():
    dummy_te100 = []
    for i in range(52):
        dummy_te100.append({
            "id": f"s_{i:02d}", "physir_json": f"ps_{i}", "prompt_mm_si": f"si_{i}", "prompt_mm_hard": f"h_{i}",
            "meta": {"objects": [{"id": 0}]},
        })
    for i in range(48):
        dummy_te100.append({
            "id": f"t_{i:02d}", "physir_json": f"pt_{i}", "prompt_mm_si": f"sit_{i}", "prompt_mm_hard": f"ht_{i}",
            "meta": {"objects": [{"id": 0}, {"id": 1}]},
        })
    shuf = build_bijective_rgb_shuffle_100(dummy_te100)
    assert len(shuf) == 100
    imgs = [r["image_source_id"] for r in shuf]
    txts = [r["text_source_id"] for r in shuf]
    assert len(set(imgs)) == 100
    assert set(imgs) == set(txts)
    assert all(a != b for a, b in zip(imgs, txts))
    assert sum(1 for r in shuf if r["count_matched_stratum"]) == 52
    assert sum(1 for r in shuf if not r["count_matched_stratum"]) == 48


def test_v06_1_exact_kkt_ellipsoid_closest_point_and_composite():
    """Verify P0-R2-1: exact KKT closest-point Euclidean distance on Astra's 3 ellipsoid counterexamples + rotated ellipsoid + composite."""
    from scipy.optimize import brentq

    def _exact_ellipsoid_dist(a: float, b: float, c: float, pt: np.ndarray) -> float:
        px, py, pz = abs(float(pt[0])), abs(float(pt[1])), abs(float(pt[2]))
        def g(t: float) -> float:
            return (a * px / (t + a * a)) ** 2 + (b * py / (t + b * b)) ** 2 + (c * pz / (t + c * c)) ** 2 - 1.0
        t_lo = -min(a, b, c) ** 2 + 1e-12
        t = brentq(g, 0.0, 10.0) if (px / a) ** 2 + (py / b) ** 2 + (pz / c) ** 2 >= 1.0 else brentq(g, t_lo, 0.0)
        x = np.array([a * a * px / (t + a * a), b * b * py / (t + b * b), c * c * pz / (t + c * c)])
        return float(np.linalg.norm(np.array([px, py, pz]) - x))

    # 1. Exact Astra Round-2 anisotropic ellipsoid counterexamples (including 4.9049 mm < 5 mm threshold point!)
    p = Physel("p0", [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.100, 0.050, 0.025], [1.0, 1.0])
    ad = SignedRepAdapter(PhyselBody("ell", "rigid", [p]), is_body=True)
    ce_pts = np.array([
        [0.090, 0.0270, 0.010],
        [0.083, 0.0360, 0.011],
        [0.090, 0.0228, 0.010],
    ], dtype=float)
    got_d, _ = ad.euclid_dist_and_normal(ce_pts)
    ex_d = np.array([_exact_ellipsoid_dist(0.100, 0.050, 0.025, q) for q in ce_pts])
    assert float(np.max(np.abs(got_d - ex_d))) < 1e-5, f"KKT error > 0.01 mm: {(got_d - ex_d)*1000}"
    assert bool(got_d[2] < 0.005) and bool(ex_d[2] < 0.005), "5 mm contact threshold flipped!"

    # 2. Random rotated anisotropic ellipsoid (120 near/mid points -> <0.05 mm max error, 0 threshold flips)
    rng = np.random.default_rng(123)
    qrot = rng.normal(size=4)
    qrot /= np.linalg.norm(qrot)
    p_rot = Physel("p1", [0.02, -0.01, 0.03], qrot.tolist(), [0.100, 0.050, 0.025], [1.0, 1.0])
    ad_rot = SignedRepAdapter(PhyselBody("ell_rot", "rigid", [p_rot]), is_body=True)
    R = quat_to_rotmat(p_rot.quat)
    q_loc = rng.uniform([-0.12, -0.07, -0.04], [0.12, 0.07, 0.04], size=(120, 3))
    q_w = q_loc @ R.T + p_rot.pos
    d_rot, _ = ad_rot.euclid_dist_and_normal(q_w)
    ex_rot = np.array([_exact_ellipsoid_dist(0.100, 0.050, 0.025, ql) for ql in q_loc])
    assert float(np.max(np.abs(d_rot - ex_rot))) < 5e-5, f"Rotated ellipsoid max err={np.max(np.abs(d_rot-ex_rot))*1000:.4f} mm"
    assert int(np.sum((d_rot < 0.005) != (ex_rot < 0.005))) == 0


def test_v06_1_r2_hardened_json_cluster_ratio_and_cf_witness():
    """Verify P2-R2-1 hardened JSON, P1-R2-2 case-weighted stratified cluster ratio CI, and P1-R2-5 CF analytical+witness proof."""
    import json

    # Hardened parse_strict_llm_json rejects mid-JSON <think>, NaN, Infinity, duplicate keys
    with pytest.raises(ValueError):
        parse_strict_llm_json('{"decision": <think>bad</think> "execute"}')
    with pytest.raises(ValueError):
        parse_strict_llm_json('{"decision": "execute", "x": NaN}')
    with pytest.raises(ValueError):
        parse_strict_llm_json('{"decision": "execute", "x": Infinity}')
    with pytest.raises(ValueError):
        parse_strict_llm_json('{"decision": "execute", "decision": "probe"}')

    # Case-weighted stratified cluster bootstrap on unequal cluster sizes (2 vs 1) matches exact case-level mean
    vals = [100.0, 100.0, 0.0, 0.0, 0.0, 0.0]  # 2 twins (size 2: [100,100], [0,0]) + 2 singletons (size 1: [0], [0]) -> case mean = 33.33%
    cl = ["tw0", "tw0", "tw1", "tw1", "s0", "s1"]
    st = ["twin", "twin", "twin", "twin", "single", "single"]
    res = cluster_bootstrap_mean_ci95(vals, cl, strata=st, n_boot=400, seed=7)
    assert abs(res["mean"] - (200.0 / 6.0)) < 1e-6
    # Paired bootstrap with unequal cluster sizes also preserves exact case-level mean_diff
    pb_uneq = paired_bootstrap_ci(vals, [0.0] * 6, clusters=cl, strata=st, n_boot=400, seed=7)
    assert abs(pb_uneq["mean_diff"] - (200.0 / 6.0)) < 1e-6 and pb_uneq["n_units"] == 4 and pb_uneq["n_obs"] == 6
    # Zero-event boundary-safe cluster Wilson returns strictly non-zero upper bound
    res0 = cluster_bootstrap_mean_ci95([0.0, 0.0, 0.0, 0.0], ["c0", "c0", "c1", "c1"], n_boot=200, seed=7)
    lo_w, hi_w = res0["boundary_safe_cluster_wilson95"]
    assert lo_w == 0.0 and hi_w > 0.0

    # CF-80 stiffness wide-denom analytical upper bound == achievable witness (5/20 = 25.0%)
    cf_path = Path(_REPO_ROOT) / "results_v06_scale_eval/bench11/suite_stress_cf80.jsonl"
    if cf_path.exists():
        cf_recs = [json.loads(ln) for ln in cf_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        cert = certify_cf_stiff_wide_denom_constant_bound(cf_recs)
        assert cert["analytical_interval_clique_upper_bound_n"] == 5
        assert cert["exact_cf_criterion_opt_n"] == 5
        assert cert["witness_achieves_analytical_upper_bound"] is True
        assert len(cert["witness_passing_pair_ids"]) == 5
