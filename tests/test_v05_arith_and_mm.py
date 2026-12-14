"""Unit & Phase 0 Gate tests for Physel-3D v0.5 (Bench 11 Noisy Arithmetic & Bench 12 Multimodal RGB -> Physel-3D)."""

from __future__ import annotations

import numpy as np
import pytest

from experiments.eval_bench11 import (
    _build_cf40_num_only_oracle,
    evaluate_bench11_cf40,
    type_safe_clustered_paired_diff_ci,
)
from experiments.eval_bench12 import (
    evaluate_visual_cf24,
    hollow_f1_clustered_paired_diff_ci,
)
from physel3d.v05_multimodal import (
    audit_mm_camera_projections,
    audit_mm_prompt_zero_geom_leak,
    build_mm_grounding_interventions,
    compute_hollow_constant_baselines,
    generate_v05_mm_corpus,
    generate_v05_visual_cf24,
)
from physel3d.v05_stress import (
    build_v05_stress_suites,
    check_obs_non_divisible,
    generate_v05_stress_cf40,
    is_probe_strictly_elastic,
    run_v05_bench11_shortcut_attacks,
)


def test_v05_bench11_non_divisible_elastic_and_wide_stiff_cf40():
    # Astra P0-1 exact counterexample: 2.968 / 0.002 = 1484 (exact integer!) -> MUST fail non-divisibility check!
    assert check_obs_non_divisible("2.968", [20], "spring") is False
    assert check_obs_non_divisible("2.967", [20], "spring") is True
    # Weight exact divisibility check: 1.5232? In 3-dec, 1.540 / 4.40 = 0.35 exact -> (10*1540) % 440 == 0 -> False!
    assert check_obs_non_divisible("1.540", [440], "weight") is False
    assert check_obs_non_divisible("1.541", [440], "weight") is True

    cf40, st = generate_v05_stress_cf40(seed=202654, verify_with_mujoco=False)
    assert len(cf40) == 80 and st["n_pairs"] == 40

    # Verify Gate 01 (strict <0.90*F_yield), Gate 02 (post-serialization integer non-divisibility), and shared noisy numerators
    pairs = {}
    for r in cf40:
        pairs.setdefault(r["cf_pair_id"], {})[r["cf_arm"]] = r
        g_int = int(round(abs(float(r["meta"]["gravity_z"])) * 100))
        o = r["meta"]["objects"][0]
        obs = r["obs_measurements"][0]
        assert is_probe_strictly_elastic(o["stiffness"], o["yield_f"], o["probe_normal_n"], o["probe_dx_mm"]) == (True, True)
        assert check_obs_non_divisible(obs["w_str"], [g_int], "weight") is True
        assert check_obs_non_divisible(obs["fb_str"], [int(round(obs["probe_normal_n"] * 100))], "breakaway") is True
        assert check_obs_non_divisible(obs["fc_str"], [int(round(obs["probe_dx_mm"] * 10))], "spring") is True

    assert len(pairs) == 40
    for pid, arms in pairs.items():
        ct = arms["LOW"]["cf_type"]
        ol, oh = arms["LOW"]["obs_measurements"][0], arms["HIGH"]["obs_measurements"][0]
        if ct == "cf_grav_noisy_denom":
            assert ol["w_str"] == oh["w_str"]
        elif ct == "cf_fric_noisy_denom":
            assert ol["fb_str"] == oh["fb_str"]
        elif ct == "cf_stiff_wide_denom":
            assert ol["fc_str"] == oh["fc_str"]

    # Gate 03: Best_Constant_Per_Dx_Oracle <= 25% on all 16 wide-stiffness denominator pairs!
    dummy_suites = {k: cf40[:4] for k in ("clean4_elastic", "round2", "noisy15", "unseen_irreg_dx")}
    attacks = run_v05_bench11_shortcut_attacks(dummy_suites, cf40, cf40[:4])
    assert attacks["best_constant_per_dx_stiff_cf16"]["provable_upper_bound_pct"] <= 25.0
    assert attacks["best_constant_per_dx_stiff_cf16"]["greedy_per_dx_pass_pct"] <= 25.0

    # Gate 05: Noisy_Quotient_Oracle == 100.0%, CF_Numerator_Only_Oracle == 0.0% on Denom-32!
    o_preds = [{"id": r["id"], "archetype": r["archetype"], "prediction": r["obs_oracle_full_decimal"]} for r in cf40]
    ev_o = evaluate_bench11_cf40(o_preds, cf40, codec="full_decimal")
    assert ev_o["overall_cf_pass_pct"] == 100.0 and ev_o["denom_32_pass_pct"] == 100.0

    n_preds = _build_cf40_num_only_oracle(cf40)
    ev_n = evaluate_bench11_cf40(n_preds, cf40, codec="full_decimal")
    assert ev_n["denom_32_pass_pct"] == 0.0


def test_v05_bench12_decorrelated_zero_leak_vcf24_and_zero_clipping_cameras():
    tr, _ = generate_v05_mm_corpus(24, split="train", seed=202661, verify_with_mujoco=False)
    te, _ = generate_v05_mm_corpus(12, split="test", seed=202669, verify_with_mujoco=False, exclude_hashes={r["world_hash"] for r in tr})
    vcf = generate_v05_visual_cf24(seed=202664, verify_with_mujoco=False)
    assert len(vcf) == 48  # 24 pairs

    # Gate 07: 0 geometry leaks & byte-identical text SHA256 on ALL 24 Visual CF pairs!
    for r in tr + te + vcf:
        assert audit_mm_prompt_zero_geom_leak(r["prompt_mm_si"]) == []
        assert audit_mm_prompt_zero_geom_leak(r["prompt_mm_hard"]) == []

    pairs = {}
    for r in vcf:
        pairs.setdefault(r["cf_pair_id"], {})[r["cf_arm"]] = r
    for pid, arms in pairs.items():
        assert arms["A"]["prompt_mm_si"] == arms["B"]["prompt_mm_si"]
        assert arms["A"]["prompt_mm_hard"] == arms["B"]["prompt_mm_hard"]
        assert arms["A"]["world_hash"] != arms["B"]["world_hash"]

    # Ground-truth Visual CF-24 passes 100.0% while blind identical prediction passes 0.0%!
    gt_vcf_preds = [{"id": r["id"], "archetype": r["archetype"], "prediction": r["targets"]["full_decimal"]} for r in vcf]
    assert evaluate_visual_cf24(gt_vcf_preds, vcf, codec="full_decimal")["overall_vcf_pass_pct"] == 100.0

    blind_preds = []
    for pid, arms in pairs.items():
        pred_a = arms["A"]["targets"]["full_decimal"]
        blind_preds.append({"id": arms["A"]["id"], "archetype": "", "prediction": pred_a})
        blind_preds.append({"id": arms["B"]["id"], "archetype": "", "prediction": pred_a})
    assert evaluate_visual_cf24(blind_preds, vcf, codec="full_decimal")["overall_vcf_pass_pct"] == 0.0

    # Gate 08: Zero camera clipping across ALL generated worlds & >= 3.0 px wall resolution!
    cam_audit = audit_mm_camera_projections(tr + te + vcf)
    assert cam_audit["view1_table_clipped_worlds"] == 0, f"View 1 table clipped: {cam_audit}"
    assert cam_audit["view1_dyn_clipped_worlds"] == 0, f"View 1 dyn clipped: {cam_audit}"
    assert cam_audit["view2_dyn_clipped_worlds"] == 0, f"View 2 dyn clipped: {cam_audit}"
    assert cam_audit["view2_min_wall_px"] >= 3.0, f"Wall too thin in View 2: {cam_audit}"

    # Gate 09: Wall-region SDF strongly separates hollow from solid/empty (avoiding 90% background inflation!)
    hb = compute_hollow_constant_baselines(te)
    assert hb["n_hollow_objects"] > 0
    assert hb["solid_nocavity_wall_region_sdf_pct"] < 80.0
    assert hb["empty_space_wall_region_sdf_pct"] < 80.0

    # Grounding interventions build cleanly
    gnd = build_mm_grounding_interventions(te, seed=202668)
    assert len(gnd["rgb_shuffle"]) == len(te) and len(gnd["binding_swap"]) > 0


def test_v05_gate11_type_safe_bootstrap_binary_float_median_f1_and_seed_guard():
    # Continuous float MAE bootstrap MUST preserve actual float differences (never bool() -> 100!)
    rows_a = {sd: [{"id": f"w{i}", "err": 2.0 + 0.1 * i, "ok": True, "hollow_tp": 1, "hollow_fp": 0, "hollow_fn": 0} for i in range(12)] for sd in (42, 123, 2026)}
    rows_b = {sd: [{"id": f"w{i}", "err": 12.0 + 0.1 * i, "ok": False, "hollow_tp": 0, "hollow_fp": 1, "hollow_fn": 1} for i in range(12)] for sd in (42, 123, 2026)}

    d_float = type_safe_clustered_paired_diff_ci(rows_a, rows_b, metric_key="err", metric_kind="float", n_boot=500)
    assert abs(d_float["diff"] - (-10.0)) < 1e-6 and d_float["ci95_excludes_zero"] is True

    d_med = type_safe_clustered_paired_diff_ci(rows_a, rows_b, metric_key="err", metric_kind="median", n_boot=500)
    assert abs(d_med["diff"] - (-10.0)) < 1e-6 and d_med["ci95_excludes_zero"] is True

    d_bin = type_safe_clustered_paired_diff_ci(rows_a, rows_b, metric_key="ok", metric_kind="binary", n_boot=500)
    assert abs(d_bin["diff"] - 100.0) < 1e-6 and d_bin["ci95_excludes_zero"] is True

    d_f1 = hollow_f1_clustered_paired_diff_ci(rows_a, rows_b, n_boot=500)
    assert abs(d_f1["diff"] - 100.0) < 1e-6 and d_f1["ci95_excludes_zero"] is True

    # Strict seed guard rejects missing/wrong seeds and duplicate IDs!
    with pytest.raises(ValueError):
        type_safe_clustered_paired_diff_ci({42: rows_a[42], 123: rows_a[123]}, {42: rows_b[42], 123: rows_b[123]}, "err", "float")
    bad_dup = {sd: rows_a[sd] + [rows_a[sd][0]] for sd in (42, 123, 2026)}
    with pytest.raises(ValueError):
        type_safe_clustered_paired_diff_ci(bad_dup, rows_b, "err", "float")
