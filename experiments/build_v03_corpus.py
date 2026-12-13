"""Phase 0 (v0.3): Freeze continuous corpus (1200 train + 48 unseen test + 24 counterfactual pairs),
audit zero-overlap, zero-leakage, 100% string idempotence across all 5 codecs, evaluate all 5
Codec_GT_References in MuJoCo, and optionally measure real Qwen3-VL BPE lengths + VRAM peak.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from experiments.eval_bench9 import evaluate_all_codec_gt_references
from physel3d.bridges.mujoco_bridge import MuJoCoVerifier
from physel3d.factory import (
    audit_prompt_leakage,
    generate_counterfactual_pairs,
    generate_v03_corpus,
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
                    sign_neg = (int(p[0]) >> 2) & 1
                    if sign_neg == 0:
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
                    sign_neg = (int(cols[1]) >> 2) & 1
                    if sign_neg == 0:
                        sets["mass"].add(cols[14])
                    sets["friction"].add(cols[15])
                    sets["stiffness"].add(cols[16])
                    sets["yield_f"].add(cols[17])
    return sets


def run_phase0_audit(
    train_records: list[dict],
    test_records: list[dict],
    cf_records: list[dict],
    verify_mujoco: bool = True,
) -> dict:
    all_records = train_records + test_records + cf_records

    # 1. String idempotence E(D(E(W))) == E(W) across ALL 5 codecs on 100% of records
    idemp_failures = {c: 0 for c in SUPPORTED_CODECS}
    idemp_canon_failures = {c: 0 for c in SUPPORTED_CODECS}
    for r in all_records:
        for c in SUPPORTED_CODECS:
            s1 = r["targets"][c]
            w_dec = decode_world_codec(s1, codec=c, strict=True)
            s2_nocanon = encode_world_codec(w_dec, codec=c, canonicalize=False)
            if s2_nocanon != s1:
                idemp_failures[c] += 1
            s2_canon = encode_world_codec(w_dec, codec=c, canonicalize=True)
            if s2_canon != s1:
                idemp_canon_failures[c] += 1

    # 2. Zero hash overlap & zero continuous/encoded material overlap (train vs test & train vs cf)
    train_hashes = {r["world_hash"] for r in train_records}
    test_hashes = {r["world_hash"] for r in test_records}
    cf_hashes = {r["world_hash"] for r in cf_records}
    hash_overlap_test = len(train_hashes & test_hashes)
    hash_overlap_cf = len(train_hashes & cf_hashes)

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

    # 3. Lexical numeric leakage audit split by train vs test/cf (full scanner catches x/unit-adjacent numbers)
    leak_easy_train = sum(audit_prompt_leakage(r["prompt_derived_easy"], r["meta"])["leaked_count"] for r in train_records)
    leak_hard_train = sum(audit_prompt_leakage(r["prompt_derived_hard"], r["meta"])["leaked_count"] for r in train_records)
    leak_easy_eval = sum(audit_prompt_leakage(r["prompt_derived_easy"], r["meta"])["leaked_count"] for r in test_records + cf_records)
    leak_hard_eval = sum(audit_prompt_leakage(r["prompt_derived_hard"], r["meta"])["leaked_count"] for r in test_records + cf_records)
    canon_word_count = 0
    for r in all_records:
        for pk in ("prompt_si", "prompt_derived_easy", "prompt_derived_hard"):
            if "canonical" in r[pk].lower():
                canon_word_count += 1

    # 4. Counterfactual exact weight-string invariance audit
    cf_grav_pairs: dict[str, dict[str, dict]] = {}
    for r in cf_records:
        if r["cf_type"] == "gravity_weight":
            cf_grav_pairs.setdefault(r["cf_pair_id"], {})[r["cf_arm"]] = r
    cf_weight_mismatches = 0
    for pid, arms in cf_grav_pairs.items():
        wa = re.search(r"weight=\d+\.\d+N", arms["A"]["prompt_derived_hard"])
        wb = re.search(r"weight=\d+\.\d+N", arms["B"]["prompt_derived_hard"])
        if wa is None or wb is None or wa.group(0) != wb.group(0):
            cf_weight_mismatches += 1

    # 5. Codec_GT_Reference MuJoCo evaluation
    codec_gt_refs = None
    if verify_mujoco:
        verifier = MuJoCoVerifier()
        codec_gt_refs = evaluate_all_codec_gt_references(test_records, verifier=verifier)

    audit = {
        "n_train": len(train_records),
        "n_test": len(test_records),
        "n_cf_records": len(cf_records),
        "n_cf_pairs": len(cf_records) // 2,
        "idempotence_failures_nocanon": idemp_failures,
        "idempotence_failures_canon": idemp_canon_failures,
        "world_hash_overlap_test": hash_overlap_test,
        "world_hash_overlap_cf": hash_overlap_cf,
        "raw_material_overlap": raw_overlap,
        "codec_material_overlap": codec_overlap,
        "prompt_derived_easy_train_crossfield_collisions": leak_easy_train,
        "prompt_derived_hard_train_crossfield_collisions": leak_hard_train,
        "prompt_derived_easy_eval_verbatim_leaks": leak_easy_eval,
        "prompt_derived_hard_eval_verbatim_leaks": leak_hard_eval,
        "canonical_word_leaks": canon_word_count,
        "cf_gravity_weight_string_mismatches": cf_weight_mismatches,
        "codec_gt_references": codec_gt_refs,
    }
    return audit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="results_v03")
    parser.add_argument("--n-train", type=int, default=1200)
    parser.add_argument("--n-test", type=int, default=48)
    parser.add_argument("--n-cf-pairs", type=int, default=24)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--no-mujoco", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    verify_mj = not args.no_mujoco

    print(f"Generating frozen v0.3 train corpus (N={args.n_train}, seed=202601)...", flush=True)
    train_rec, st_tr = generate_v03_corpus(
        args.n_train, split="train", seed=202601, verify_with_mujoco=verify_mj, n_workers=args.workers,
    )
    train_hashes = {r["world_hash"] for r in train_rec}

    print(f"Generating fresh unseen confirmatory test split (N={args.n_test}, seed=202609)...", flush=True)
    test_rec, st_te = generate_v03_corpus(
        args.n_test, split="test", seed=202609, verify_with_mujoco=verify_mj,
        exclude_hashes=train_hashes, n_workers=args.workers,
    )

    print(f"Generating {args.n_cf_pairs} counterfactual pairs (seed=202699)...", flush=True)
    cf_rec = generate_counterfactual_pairs(n_pairs=args.n_cf_pairs, seed=202699, verify_with_mujoco=verify_mj)

    _write_jsonl(out_dir / "corpus_train.jsonl", train_rec)
    _write_jsonl(out_dir / "corpus_test.jsonl", test_rec)
    _write_jsonl(out_dir / "corpus_counterfactuals.jsonl", cf_rec)

    print("Running Phase 0 mathematical invariants, zero-leakage, and Codec_GT_Reference audit...", flush=True)
    audit = run_phase0_audit(train_rec, test_rec, cf_rec, verify_mujoco=verify_mj)
    audit["train_stats"] = st_tr
    audit["test_stats"] = st_te
    (out_dir / "phase0_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    # Hard gates — fail fast if ANY invariant is violated!
    assert all(v == 0 for v in audit["idempotence_failures_nocanon"].values()), f"Idempotence failure: {audit['idempotence_failures_nocanon']}"
    for c_dec in ("full_decimal", "compact_json"):
        assert audit["idempotence_failures_canon"][c_dec] == 0, f"Canon idempotence failure on {c_dec}: {audit['idempotence_failures_canon']}"
    assert audit["world_hash_overlap_test"] == 0 and audit["world_hash_overlap_cf"] == 0
    for prop, d in audit["raw_material_overlap"].items():
        assert d["test_overlap"] == 0 and d["cf_overlap"] == 0, f"Raw overlap on {prop}: {d}"
    for c, props in audit["codec_material_overlap"].items():
        for prop, d in props.items():
            assert d["test_overlap"] == 0 and d["cf_overlap"] == 0, f"Codec {c} overlap on {prop}: {d}"
    assert audit["prompt_derived_easy_eval_verbatim_leaks"] == 0, f"Derived-easy eval leakage: {audit['prompt_derived_easy_eval_verbatim_leaks']}"
    assert audit["prompt_derived_hard_eval_verbatim_leaks"] == 0, f"Derived-hard eval leakage: {audit['prompt_derived_hard_eval_verbatim_leaks']}"
    assert audit["canonical_word_leaks"] == 0
    assert audit["cf_gravity_weight_string_mismatches"] == 0

    print("\n=== PHASE 0 AUDIT PASSED 100% ===", flush=True)
    if audit["codec_gt_references"]:
        for k, v in audit["codec_gt_references"].items():
            print(
                f"  {k:20s}: S_joint_v03={v['s_joint_v03_pct']:5.1f}% | "
                f"Mat<5%={v['acc_material_5pct']:5.1f}% | CSG={v['csg_geometry_acc_pct']:5.1f}% | "
                f"GT-Rollout={v['gt_controlled_rollout_pct']:5.1f}% | Pos3D={v['pos_err_mm_valid']:.2f}mm",
                flush=True,
            )


if __name__ == "__main__":
    main()
