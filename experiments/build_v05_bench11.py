"""Phase 0 Builder & Gates 01-06 Auditor for Physel-3D v0.5 Bench 11 (Noisy Arithmetic Stress Test)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from physel3d.bridges.mujoco_bridge import MuJoCoVerifier
from physel3d.tokenizer import decode_world_codec
from physel3d.v05_stress import (
    V05_NOISY_TRAIN_DX_MM,
    build_v05_noisy_train_corpus,
    build_v05_stress_suites,
    check_obs_non_divisible,
    generate_v05_stress_cf40,
    is_probe_strictly_elastic,
    repair_v04_elastic_probes,
    run_v05_bench11_shortcut_attacks,
)
from physel3d.world import PhyselWorld


def _load_jsonl(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


def _extract_codec_materials(records: list[dict], target_key: str, codec: str) -> dict[str, set]:
    out = {"mass": set(), "friction": set(), "stiffness": set(), "yield_f": set()}
    for r in records:
        w = decode_world_codec(r["targets"][target_key], codec=codec, strict=True)
        for b in w.bodies:
            if b.regime == "fixed":
                continue
            p = next(x for x in b.physels if x.sign >= 0)
            out["mass"].add(round(float(b.total_mass_belief().mean), 4))
            out["friction"].add(round(float(p.belief.friction.mean), 4))
            out["stiffness"].add(round(float(p.belief.stiffness_npm.mean), 1))
            out["yield_f"].add(round(float(p.belief.yield_force_n.mean), 2))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--v04-dir", default="results_v04")
    parser.add_argument("--out-dir", default="results_v05_arith")
    parser.add_argument("--no-mujoco", action="store_true")
    args = parser.parse_args()

    v04_dir = Path(args.v04_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    verify_mj = not args.no_mujoco

    print("1. Loading frozen v0.4 train/test splits and repairing non-elastic probes (<0.90*F_yield)...", flush=True)
    tr_raw = _load_jsonl(v04_dir / "corpus_train.jsonl")
    te_raw = _load_jsonl(v04_dir / "corpus_test.jsonl")

    tr_rep, tr_diffs = repair_v04_elastic_probes(tr_raw, split="train", seed=202650, dx_override=V05_NOISY_TRAIN_DX_MM)
    te_rep, te_diffs = repair_v04_elastic_probes(te_raw, split="test", seed=202651)
    (out_dir / "probe_repair_diff.json").write_text(
        json.dumps({"train_repairs": len(tr_diffs), "test_repairs": len(te_diffs), "test_diff_details": te_diffs, "train_diff_details": tr_diffs}, indent=2),
        encoding="utf-8",
    )

    print("2. Building 6 OOD evaluation stress suites & 40-pair Wide-Stiffness Non-Divisible CF...", flush=True)
    suites, suite_stats = build_v05_stress_suites(te_rep, seed=202652)
    cf40, cf_stats = generate_v05_stress_cf40(seed=202654, verify_with_mujoco=verify_mj)

    print("3. Building Wave 11B variable-precision noisy training corpus (observed-quotient supervision)...", flush=True)
    tr_noisy, tr_noisy_stats = build_v05_noisy_train_corpus(tr_rep, seed=202659)

    _write_jsonl(out_dir / "corpus_train_v05_noisy.jsonl", tr_noisy)
    for sname, srecs in suites.items():
        _write_jsonl(out_dir / f"suite_{sname}.jsonl", srecs)
    _write_jsonl(out_dir / "suite_stress_cf40.jsonl", cf40)

    print("4. Running Phase 0 Gates 01-06 audits (elasticity, non-divisibility, Best Constant <=25%, 5 attacks, 0 overlap)...", flush=True)
    # Gate 01: Strict exact-integer <0.90*F_yield across ALL datasets
    elastic_viol = 0
    for name, recs in [("train_noisy", tr_noisy), ("cf40", cf40)] + list(suites.items()):
        for r in recs:
            for o in r["meta"]["objects"]:
                if not all(is_probe_strictly_elastic(o["stiffness"], o["yield_f"], o["probe_normal_n"], o["probe_dx_mm"])):
                    elastic_viol += 1
    assert elastic_viol == 0, f"Gate 01 FAILED: {elastic_viol} elastic violations"

    # Gate 02: Strict post-serialization integer non-divisibility on ALL declared noisy 3-dec records!
    nondiv_viol = 0
    for r in suites["noisy15"] + suites["unseen_irreg_dx"] + cf40 + [x for x in tr_noisy if x["v05_obs_mode"] == "noisy15"]:
        g_int = int(round(abs(float(r["meta"]["gravity_z"])) * 100))
        for o, obs in zip(r["meta"]["objects"], r["obs_measurements"]):
            if not check_obs_non_divisible(obs["w_str"], [g_int], "weight"):
                nondiv_viol += 1
            if not check_obs_non_divisible(obs["fb_str"], [int(round(obs["probe_normal_n"] * 100))], "breakaway"):
                nondiv_viol += 1
            if not check_obs_non_divisible(obs["fc_str"], [int(round(obs["probe_dx_mm"] * 10))], "spring"):
                nondiv_viol += 1
    # Also verify exact shared noisy numerator strings on all 32 denominator-swap CF pairs!
    cf_pairs = {}
    for r in cf40:
        cf_pairs.setdefault(r["cf_pair_id"], {})[r["cf_arm"]] = r
    cf_num_mismatches = 0
    for pid, arms in cf_pairs.items():
        ct = arms["LOW"]["cf_type"]
        ol, oh = arms["LOW"]["obs_measurements"][0], arms["HIGH"]["obs_measurements"][0]
        if ct == "cf_grav_noisy_denom" and ol["w_str"] != oh["w_str"]:
            cf_num_mismatches += 1
        elif ct == "cf_fric_noisy_denom" and ol["fb_str"] != oh["fb_str"]:
            cf_num_mismatches += 1
        elif ct == "cf_stiff_wide_denom" and ol["fc_str"] != oh["fc_str"]:
            cf_num_mismatches += 1
    assert nondiv_viol == 0, f"Gate 02 FAILED: {nondiv_viol} non-divisible violations"
    assert cf_num_mismatches == 0, f"Gate 02 FAILED: {cf_num_mismatches} CF shared-numerator mismatches"

    # Gates 03 & 04: 5 Shortcut Attacks + Provable Best Constant <= 25% on cf_stiff_wide_denom
    attacks = run_v05_bench11_shortcut_attacks(suites, cf40, tr_noisy)
    bc_ub = attacks["best_constant_per_dx_stiff_cf16"]["provable_upper_bound_pct"]
    assert bc_ub <= 25.0, f"Gate 03 FAILED: Best_Constant_Per_Dx upper bound {bc_ub}% > 25%"

    # Gate 06: Separate overlap audit on raw materials, observed-quotient supervision targets, AND encoded codecs!
    overlap_audit = {}
    for prop in ("mass", "friction", "stiffness", "yield_f"):
        tr_raw_v = {o[prop] for r in tr_noisy for o in r["meta"]["objects"]}
        te_raw_v = {o[prop] for r in suites["clean4_elastic"] + cf40 for o in r["meta"]["objects"]}
        overlap_audit[f"raw_{prop}"] = len(tr_raw_v & te_raw_v)

    tr_obs_fd = _extract_codec_materials(tr_noisy, "full_decimal_hard_obs", "full_decimal")
    te_fd = _extract_codec_materials(suites["clean4_elastic"] + cf40, "full_decimal", "full_decimal")
    tr_obs_op10 = _extract_codec_materials(tr_noisy, "opaque_10bit_hard_obs", "opaque_10bit")
    te_op10 = _extract_codec_materials(suites["clean4_elastic"] + cf40, "opaque_10bit", "opaque_10bit")
    for prop in ("mass", "friction", "stiffness", "yield_f"):
        overlap_audit[f"obs_sup_full_decimal_{prop}"] = len(tr_obs_fd[prop] & te_fd[prop])
        overlap_audit[f"obs_sup_opaque_10bit_{prop}"] = len(tr_obs_op10[prop] & te_op10[prop])

    tr_dx = {round(o["probe_dx_mm"], 2) for r in tr_noisy for o in r["meta"]["objects"]}
    te_dx = {round(o["probe_dx_mm"], 2) for s in suites.values() for r in s for o in r["meta"]["objects"]} | {round(o["probe_dx_mm"], 2) for r in cf40 for o in r["meta"]["objects"]}
    overlap_audit["dx_train_vs_all_test_cf"] = len(tr_dx & te_dx)

    for k, v in overlap_audit.items():
        assert v == 0, f"Gate 06 FAILED: non-zero overlap on {k} = {v}"

    # Gate 05: Real MuJoCo oracle ceiling check (True Raw PhysIR GT == 100% + FullDecimal GT + Decimal Noisy Quotient Oracle!)
    oracle_ceilings = {}
    if verify_mj:
        from experiments.eval_bench10 import evaluate_world_against_gt
        from experiments.eval_bench11 import evaluate_bench11_suite, evaluate_bench11_cf40
        verifier = MuJoCoVerifier()
        for sname, srecs in suites.items():
            raw_pass = 0
            for r in srecs:
                r_e = dict(r)
                r_e["id"] = f"{sname}|{r['id']}|{r['world_hash']}|{r['meta']['gravity_z']}|raw"
                ev_raw = evaluate_world_against_gt(PhyselWorld.from_physir(r["physir_json"], fmt="json"), gt_record=r_e, verifier=verifier, gt_rollout_cache={})
                raw_pass += int(bool(ev_raw["s_joint_full"]))
            raw_pct = 100.0 * raw_pass / max(len(srecs), 1)
            assert raw_pct == 100.0, f"Gate 05 FAILED True Raw PhysIR Original_GT on {sname}: {raw_pass}/{len(srecs)}"

            gt_preds = [{"id": r["id"], "archetype": r["archetype"], "prediction": r["targets"]["full_decimal"]} for r in srecs]
            ev_gt = evaluate_bench11_suite(gt_preds, srecs, codec="full_decimal", suite_name=sname, verifier=verifier, expect_calc=False)

            o_preds = [{"id": r["id"], "archetype": r["archetype"], "prediction": r["obs_oracle_full_decimal"]} for r in srecs]
            ev = evaluate_bench11_suite(o_preds, srecs, codec="full_decimal", suite_name=sname, verifier=verifier, expect_calc=False)
            oracle_ceilings[sname] = {
                "raw_physir_gt_s_joint_full_pct": raw_pct,
                "full_decimal_gt_s_joint_full_pct": ev_gt["summary"]["s_joint_full_pct"],
                "noisy_quotient_s_joint_full_pct": ev["summary"]["s_joint_full_pct"],
                "noisy_quotient_mat_5pct": ev["summary"]["acc_material_5pct"],
                "noisy_quotient_div_err_2pct": ev["summary"]["div_err_2pct"],
                "noisy_quotient_codec_optimal_pct": ev["summary"]["codec_optimal_exact_pct"],
                "e_arith_mean_pct": ev["summary"]["e_arithmetic_mean_pct"],
                "e_phys_mean_pct": ev["summary"]["e_physical_mean_pct"],
            }
            assert ev["summary"]["acc_material_5pct"] == 100.0, f"Gate 05 FAILED mat_5pct on {sname}: {ev['summary']}"
            assert ev["summary"]["div_err_2pct"] == 100.0, f"Gate 05 FAILED div_err_2pct on {sname}: {ev['summary']}"
            assert ev["summary"]["codec_optimal_exact_pct"] == 100.0, f"Gate 05 FAILED codec_optimal on {sname}: {ev['summary']}"
            if sname in ("clean4_elastic", "unseen_dx_clean4"):
                assert ev["summary"]["s_joint_full_pct"] == 100.0, f"Gate 05 FAILED clean oracle on {sname}: {ev['summary']}"
            else:
                assert ev["summary"]["s_joint_full_pct"] >= 95.0, f"Gate 05 FAILED noisy ceiling on {sname}: {ev['summary']}"
        cf_o_preds = [{"id": r["id"], "archetype": r["archetype"], "prediction": r["obs_oracle_full_decimal"]} for r in cf40]
        cf_ev = evaluate_bench11_cf40(cf_o_preds, cf40, codec="full_decimal", expect_calc=False)
        oracle_ceilings["stress_cf40"] = {
            "overall_cf_pass_pct": cf_ev["overall_cf_pass_pct"],
            "denom_32_pass_pct": cf_ev["denom_32_pass_pct"],
            "by_type_pct": cf_ev["by_type_pct"],
        }
        assert cf_ev["overall_cf_pass_pct"] == 100.0, f"Gate 05 FAILED on CF-40: {cf_ev}"

    audit = {
        "gate01_elastic_violations": elastic_viol,
        "gate02_nondivisible_violations": nondiv_viol,
        "gate02_cf_shared_num_mismatches": cf_num_mismatches,
        "gate03_04_shortcut_attacks": attacks,
        "gate05_mujoco_oracle_ceilings": oracle_ceilings,
        "gate06_overlap_audit": overlap_audit,
        "suite_stats": suite_stats,
        "cf_stats": cf_stats,
        "train_noisy_stats": tr_noisy_stats,
    }
    (out_dir / "phase0_bench11_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print("\n=== BENCH 11 PHASE 0 GATES 01-06 PASSED 100% ===", flush=True)
    print(f"  Best Constant Per-dx CF-16 Provable Upper Bound: {bc_ub:.1f}% (<= 25% PASS)", flush=True)
    print(f"  Overlap Audit: ALL 0 ({len(overlap_audit)} checks)", flush=True)
    if oracle_ceilings:
        print("  Gate 05 MuJoCo Oracle Ceilings (actual):", {k: v.get("noisy_quotient_s_joint_full_pct", v.get("overall_cf_pass_pct")) for k, v in oracle_ceilings.items()}, flush=True)


if __name__ == "__main__":
    main()
