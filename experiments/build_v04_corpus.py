"""Phase 0 (v0.4 / Bench 10): Freeze continuous OOD corpus (1200 train + 48 unseen OOD test + 48 independent CF pairs),
verify 0 overlap on materials/gravities/probe-loads, 0 idempotence failures on full_decimal/compact_json,
exact numerator invariance across all 24 denominator-varying CF pairs, and 100.0% Original_GT MuJoCo pass.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from experiments.eval_bench10 import evaluate_all_codec_gt_references_v04
from physel3d.bridges.mujoco_bridge import MuJoCoVerifier
from physel3d.factory import (
    audit_prompt_leakage,
    generate_v04_counterfactual_pairs,
    generate_v04_corpus,
)
from physel3d.tokenizer import SUPPORTED_CODECS, decode_world_codec, encode_world_codec


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _extract_encoded_material_tokens(records: list[dict], codec: str) -> dict[str, set[str]]:
    sets = {"mass": set(), "friction": set(), "stiffness": set(), "yield_f": set()}
    for r in records:
        text = r["targets"][codec]
        if codec == "compact_json":
            obj = json.loads(text)
            for b in obj["b"]:
                if b["r"] == "fixed":
                    continue
                for p in b["p"]:
                    if ((int(p[0]) >> 2) & 1) == 0:
                        sets["mass"].add(str(p[13]))
                    sets["friction"].add(str(p[14]))
                    sets["stiffness"].add(str(p[15]))
                    sets["yield_f"].add(str(p[16]))
        else:
            cur_reg = ""
            for ln in text.splitlines():
                cols = ln.split()
                if not cols:
                    continue
                if cols[0] == "B":
                    cur_reg = cols[1]
                elif cols[0] == "P" and cur_reg != "fixed":
                    if ((int(cols[1]) >> 2) & 1) == 0:
                        sets["mass"].add(cols[14])
                    sets["friction"].add(cols[15])
                    sets["stiffness"].add(cols[16])
                    sets["yield_f"].add(cols[17])
    return sets


def run_phase0_v04_audit(
    train_records: list[dict],
    test_records: list[dict],
    cf_records: list[dict],
    verify_mujoco: bool = True,
) -> dict:
    all_records = train_records + test_records + cf_records

    # 1. String idempotence across all 5 codecs
    idemp_nocanon = {c: 0 for c in SUPPORTED_CODECS}
    idemp_canon = {c: 0 for c in SUPPORTED_CODECS}
    for r in all_records:
        for c in SUPPORTED_CODECS:
            s1 = r["targets"][c]
            w_dec = decode_world_codec(s1, codec=c, strict=True)
            if encode_world_codec(w_dec, codec=c, canonicalize=False) != s1:
                idemp_nocanon[c] += 1
            if encode_world_codec(w_dec, codec=c, canonicalize=True, canon_mode="closest_identity") != s1:
                idemp_canon[c] += 1

    # 2. Zero overlap on hashes, gravities, normal loads, spring dx, raw & encoded materials
    tr_h = {r["world_hash"] for r in train_records}
    te_h = {r["world_hash"] for r in test_records}
    cf_h = {r["world_hash"] for r in cf_records}

    tr_g = {round(abs(r["meta"]["gravity_z"]), 2) for r in train_records}
    te_g = {round(abs(r["meta"]["gravity_z"]), 2) for r in test_records}
    cf_g = {round(abs(r["meta"]["gravity_z"]), 2) for r in cf_records}

    tr_n = {round(o["probe_normal_n"], 2) for r in train_records for o in r["meta"]["objects"]}
    te_n = {round(o["probe_normal_n"], 2) for r in test_records for o in r["meta"]["objects"]}
    cf_n = {round(o["probe_normal_n"], 2) for r in cf_records for o in r["meta"]["objects"]}

    tr_dx = {round(o["probe_dx_mm"], 2) for r in train_records for o in r["meta"]["objects"]}
    te_dx = {round(o["probe_dx_mm"], 2) for r in test_records for o in r["meta"]["objects"]}
    cf_dx = {round(o["probe_dx_mm"], 2) for r in cf_records for o in r["meta"]["objects"]}

    raw_overlap = {}
    for prop in ("mass", "friction", "stiffness", "yield_f"):
        tr_v = {o[prop] for r in train_records for o in r["meta"]["objects"]}
        te_v = {o[prop] for r in test_records for o in r["meta"]["objects"]}
        cf_v = {o[prop] for r in cf_records for o in r["meta"]["objects"]}
        raw_overlap[prop] = {"test_overlap": len(tr_v & te_v), "cf_overlap": len(tr_v & cf_v)}

    codec_overlap = {}
    for c in SUPPORTED_CODECS:
        tr_s = _extract_encoded_material_tokens(train_records, c)
        te_s = _extract_encoded_material_tokens(test_records, c)
        cf_s = _extract_encoded_material_tokens(cf_records, c)
        codec_overlap[c] = {
            prop: {"test_overlap": len(tr_s[prop] & te_s[prop]), "cf_overlap": len(tr_s[prop] & cf_s[prop])}
            for prop in ("mass", "friction", "stiffness", "yield_f")
        }

    # 3. Leakage audit
    same_field_leaks_all = sum(
        audit_prompt_leakage(r["prompt_derived_hard"], r["meta"])["same_field_leaked_count"]
        + audit_prompt_leakage(r["prompt_derived_easy"], r["meta"])["same_field_leaked_count"]
        for r in all_records
    )
    eval_cross_hard = sum(audit_prompt_leakage(r["prompt_derived_hard"], r["meta"])["leaked_count"] for r in test_records + cf_records)
    train_cross_hard = sum(audit_prompt_leakage(r["prompt_derived_hard"], r["meta"])["leaked_count"] for r in train_records)
    canon_word_leaks = sum(
        1 for r in all_records for pk in ("prompt_si", "prompt_derived_easy", "prompt_derived_hard")
        if "canonical" in r[pk].lower()
    )

    # 4. Exact fixed-numerator string invariance across ALL 24 denominator-varying CF pairs!
    cf_pairs: dict[str, dict[str, dict]] = {}
    for r in cf_records:
        cf_pairs.setdefault(r["cf_pair_id"], {})[r["cf_arm"]] = r
    denom_mismatches = {"cf_gravity_denom": 0, "cf_friction_denom": 0, "cf_stiffness_denom": 0}
    for pid, arms in cf_pairs.items():
        ct = arms["A"]["cf_type"]
        pa, pb = arms["A"]["prompt_derived_hard"], arms["B"]["prompt_derived_hard"]
        if ct == "cf_gravity_denom":
            ma, mb = re.search(r"weight=(\d+\.\d+)N", pa), re.search(r"weight=(\d+\.\d+)N", pb)
            if not (ma and mb and ma.group(1) == mb.group(1)):
                denom_mismatches[ct] += 1
        elif ct == "cf_friction_denom":
            ma, mb = re.search(r"breakaway_at_[0-9.]+N=(\d+\.\d+)N", pa), re.search(r"breakaway_at_[0-9.]+N=(\d+\.\d+)N", pb)
            if not (ma and mb and ma.group(1) == mb.group(1)):
                denom_mismatches[ct] += 1
        elif ct == "cf_stiffness_denom":
            ma, mb = re.search(r"spring_at_[0-9.]+mm=(\d+\.\d+)N", pa), re.search(r"spring_at_[0-9.]+mm=(\d+\.\d+)N", pb)
            if not (ma and mb and ma.group(1) == mb.group(1)):
                denom_mismatches[ct] += 1

    gt_refs = evaluate_all_codec_gt_references_v04(test_records, cf_records, verifier=MuJoCoVerifier()) if verify_mujoco else None

    return {
        "n_train": len(train_records),
        "n_test": len(test_records),
        "n_cf_pairs": len(cf_records) // 2,
        "idempotence_failures_nocanon": idemp_nocanon,
        "idempotence_failures_canon": idemp_canon,
        "hash_overlap_test": len(tr_h & te_h),
        "hash_overlap_cf": len(tr_h & cf_h),
        "gravity_overlap_test": len(tr_g & te_g),
        "gravity_overlap_cf": len(tr_g & cf_g),
        "normal_load_overlap_test": len(tr_n & te_n),
        "normal_load_overlap_cf": len(tr_n & cf_n),
        "spring_dx_overlap_test": len(tr_dx & te_dx),
        "spring_dx_overlap_cf": len(tr_dx & cf_dx),
        "raw_material_overlap": raw_overlap,
        "codec_material_overlap": codec_overlap,
        "same_field_leaks_all": same_field_leaks_all,
        "eval_hard_crossfield_collisions": eval_cross_hard,
        "train_hard_crossfield_collisions": train_cross_hard,
        "canonical_word_leaks": canon_word_leaks,
        "cf_fixed_numerator_mismatches": denom_mismatches,
        "codec_gt_references": gt_refs,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="results_v04")
    parser.add_argument("--n-train", type=int, default=1200)
    parser.add_argument("--n-test", type=int, default=48)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--no-mujoco", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    verify_mj = not args.no_mujoco

    print(f"Generating frozen v0.4 OOD train corpus (N={args.n_train}, seed=202641)...", flush=True)
    train_rec, st_tr = generate_v04_corpus(args.n_train, split="train", seed=202641, verify_with_mujoco=verify_mj, n_workers=args.workers)
    tr_hashes = {r["world_hash"] for r in train_rec}

    print(f"Generating fresh v0.4 OOD test corpus (N={args.n_test}, seed=202649)...", flush=True)
    test_rec, st_te = generate_v04_corpus(args.n_test, split="test", seed=202649, verify_with_mujoco=verify_mj, exclude_hashes=tr_hashes, n_workers=args.workers)

    print("Generating 48 independent 1-factor counterfactual pairs (seed=202644)...", flush=True)
    cf_rec = generate_v04_counterfactual_pairs(seed=202644, verify_with_mujoco=verify_mj)

    _write_jsonl(out_dir / "corpus_train.jsonl", train_rec)
    _write_jsonl(out_dir / "corpus_test.jsonl", test_rec)
    _write_jsonl(out_dir / "corpus_counterfactuals.jsonl", cf_rec)

    print("Running Phase 0 v0.4 invariants, OOD disjointness, CF fixed-numerator & MuJoCo GT audit...", flush=True)
    audit = run_phase0_v04_audit(train_rec, test_rec, cf_rec, verify_mujoco=verify_mj)
    audit["train_stats"] = st_tr
    audit["test_stats"] = st_te
    (out_dir / "phase0_v04_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    assert all(v == 0 for v in audit["idempotence_failures_nocanon"].values()), f"nocanon idemp fail: {audit['idempotence_failures_nocanon']}"
    for c_dec in ("full_decimal", "compact_json"):
        assert audit["idempotence_failures_canon"][c_dec] == 0, f"canon idemp fail on {c_dec}: {audit['idempotence_failures_canon']}"
    assert audit["hash_overlap_test"] == 0 and audit["hash_overlap_cf"] == 0
    assert audit["gravity_overlap_test"] == 0 and audit["gravity_overlap_cf"] == 0
    assert audit["normal_load_overlap_test"] == 0 and audit["normal_load_overlap_cf"] == 0
    assert audit["spring_dx_overlap_test"] == 0 and audit["spring_dx_overlap_cf"] == 0
    for prop, d in audit["raw_material_overlap"].items():
        assert d["test_overlap"] == 0 and d["cf_overlap"] == 0, f"Raw overlap {prop}: {d}"
    for c, props in audit["codec_material_overlap"].items():
        for prop, d in props.items():
            assert d["test_overlap"] == 0 and d["cf_overlap"] == 0, f"Codec {c} overlap {prop}: {d}"
    assert audit["same_field_leaks_all"] == 0
    assert audit["canonical_word_leaks"] == 0
    assert all(v == 0 for v in audit["cf_fixed_numerator_mismatches"].values()), f"CF denom mismatch: {audit['cf_fixed_numerator_mismatches']}"
    if audit["codec_gt_references"]:
        orig = audit["codec_gt_references"]["test_refs"]["Original_GT"]
        fd = audit["codec_gt_references"]["test_refs"]["FullDecimal_GT"]
        assert orig["s_joint_full_pct"] == 100.0, f"Original_GT failed: {orig}"
        assert fd["s_joint_full_pct"] == 100.0, f"FullDecimal_GT failed: {fd}"
        assert audit["codec_gt_references"]["cf_refs"]["FullDecimal_GT"]["overall_cf_pass_pct"] == 100.0

    print("\n=== PHASE 0 v0.4 AUDIT PASSED 100% ===", flush=True)
    print(f"  Rejection stats (train): {st_tr['mujoco_rejected']} rejected / {st_tr['attempts']} attempts | by_band={st_tr['rejected_by_gravity_band']}", flush=True)
    if audit["codec_gt_references"]:
        for k, v in audit["codec_gt_references"]["test_refs"].items():
            cf_v = audit["codec_gt_references"]["cf_refs"].get(k, {}).get("overall_cf_pass_pct")
            cf_s = "-" if cf_v is None else f"{cf_v:.1f}%"
            print(f"  {k:20s}: S_joint_full={v['s_joint_full_pct']:5.1f}% | S_joint_dyn={v['s_joint_dyn_pct']:5.1f}% | CF-48={cf_s}", flush=True)


if __name__ == "__main__":
    main()
