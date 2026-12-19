#!/usr/bin/env python3
"""Parallel Linux MuJoCo 4.1.0 evaluator for v1.0 Milestone 1 GPU runs:
  1. `v10_4B_mo_anchored_N4000` (K=1,2,4,6,8 + zero-shot K=10 with `full_decimal_anchored`)
  2. `v10_4B_mm_grounded_v1` (MM-Hard-100, MM-SI-100, Vis-CF-60, RGB-Shuffle-100, Binding-Swap-48)

Uses the exact same audited `nuxel.v07_eval` and `_eval_suite_parallel` functions as v0.7 for 100% apples-to-apples parity.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from experiments.eval_v07_scaling import _eval_suite_parallel, _load_jsonl
from nuxel.v07_eval import evaluate_grounding_v07, evaluate_vcf_v07, summarize_suite_rows_v07


def eval_mo_anchored(v07_root: Path, m1_root: Path, n_workers: int = 24) -> dict[str, Any]:
    pred_path = m1_root / "preds" / "v10_4B_mo_anchored_N4000.json"
    if not pred_path.exists():
        raise FileNotFoundError(f"Missing predictions: {pred_path}")
    pred_blob = json.loads(pred_path.read_text(encoding="utf-8"))
    suites = pred_blob["suites"]

    mo_recs = _load_jsonl(v07_root / "data" / "mo_test_500.jsonl")
    k10_path = m1_root / "data" / "mo_test_k10_50.jsonl"
    k10_recs = _load_jsonl(k10_path) if k10_path.exists() else []

    out: dict[str, Any] = {"run_id": "v10_4B_mo_anchored_N4000", "codec": "full_decimal_anchored", "suites": {}}
    for sname, recs in (
        ("mo_test_500_si", mo_recs),
        ("mo_test_500_hard", mo_recs),
        ("mo_test_k10_50_si", k10_recs),
    ):
        if sname not in suites:
            continue
        rows = _eval_suite_parallel(
            suites[sname], recs, "full_decimal_anchored", sname, is_mm=False, n_workers=n_workers, mj_ver="4.1.0"
        )
        by_k: dict[str, Any] = {}
        ks_present = sorted({int(r["k_bodies"]) for r in rows})
        for k in ks_present:
            kr = [r for r in rows if int(r["k_bodies"]) == k]
            ks = summarize_suite_rows_v07(kr, is_mm=False)
            j_diag: dict[str, int] = {}
            for rw in kr:
                jd = str(rw.get("joint_edge_diag", "unknown"))
                j_diag[jd] = j_diag.get(jd, 0) + 1
            ks["joint_edge_diag_counts"] = j_diag
            ks["joint_edge_ok_pct"] = round(100.0 * float(np.mean([bool(rw["joint_edge_ok"]) for rw in kr])), 2)
            ks["full_scene_geom_ok_pct"] = round(100.0 * float(np.mean([bool(rw["full_scene_geom_ok"]) for rw in kr])), 2)
            by_k[str(k)] = ks

        # Also compute exact v0.7 mixed prompt_mode score (si on prompt_si rows, hard on prompt_derived_hard rows)
        out["suites"][sname] = {
            "summary_all": summarize_suite_rows_v07(rows, is_mm=False),
            "by_k": by_k,
            "truncations": pred_blob.get("truncations", {}).get(sname, 0),
        }

    # Matched v0.7 mixed-prompt suite score (each world evaluated with its native `prompt_mode`)
    if "mo_test_500_si" in suites and "mo_test_500_hard" in suites:
        by_id_si = {p["id"]: p for p in suites["mo_test_500_si"]}
        by_id_hd = {p["id"]: p for p in suites["mo_test_500_hard"]}
        mixed_preds = [
            by_id_si[r["id"]] if r.get("prompt_mode") == "prompt_si" else by_id_hd[r["id"]]
            for r in mo_recs
        ]
        m_rows = _eval_suite_parallel(
            mixed_preds, mo_recs, "full_decimal_anchored", "mo_test_500_mixed", is_mm=False, n_workers=n_workers, mj_ver="4.1.0"
        )
        m_by_k = {}
        for k in (1, 2, 4, 6, 8):
            kr = [r for r in m_rows if int(r["k_bodies"]) == k]
            ks = summarize_suite_rows_v07(kr, is_mm=False)
            j_diag: dict[str, int] = {}
            for rw in kr:
                jd = str(rw.get("joint_edge_diag", "unknown"))
                j_diag[jd] = j_diag.get(jd, 0) + 1
            ks["joint_edge_diag_counts"] = j_diag
            ks["joint_edge_ok_pct"] = round(100.0 * float(np.mean([bool(rw["joint_edge_ok"]) for rw in kr])), 2)
            ks["full_scene_geom_ok_pct"] = round(100.0 * float(np.mean([bool(rw["full_scene_geom_ok"]) for rw in kr])), 2)
            m_by_k[str(k)] = ks
        k68 = [r for r in m_rows if int(r["k_bodies"]) in (6, 8)]
        # Paired McNemar against v0.7 w1a_4B_mo_canon_N4000 if available
        paired_vs_v07: dict[str, Any] = {}
        v07_mo_path = v07_root / "eval" / "w1a_4B_mo_canon_N4000.eval.json"
        if v07_mo_path.exists():
            from scipy.stats import binomtest
            v07_rows = {
                r["id"]: bool(r["s_joint_full"])
                for r in json.loads(v07_mo_path.read_text(encoding="utf-8"))["suites"]["mo_test_500"]["rows"]
            }
            for tag, subset in (("all_500", m_rows), ("k8_100", [r for r in m_rows if int(r["k_bodies"]) == 8])):
                b10 = sum(1 for r in subset if bool(r["s_joint_full"]) and not v07_rows.get(r["id"], False))
                b01 = sum(1 for r in subset if (not bool(r["s_joint_full"])) and v07_rows.get(r["id"], False))
                p_mc = float(binomtest(min(b10, b01), b10 + b01, 0.5).pvalue) if (b10 + b01) > 0 else 1.0
                paired_vs_v07[tag] = {"v10_only_wins": b10, "v07_only_wins": b01, "mcnemar_exact_p": p_mc}
        out["suites"]["mo_test_500_v07_matched"] = {
            "summary_all": summarize_suite_rows_v07(m_rows, is_mm=False),
            "summary_k6_k8_equal": summarize_suite_rows_v07(k68, is_mm=False),
            "by_k": m_by_k,
            "paired_mcnemar_vs_v07": paired_vs_v07,
        }

    eval_path = m1_root / "eval_v10_4B_mo_anchored_N4000.json"
    eval_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("[EVAL MO ANCHORED DONE]", json.dumps(out["suites"].get("mo_test_500_v07_matched", {}), indent=2))
    if "mo_test_k10_50_si" in out["suites"]:
        print("[EVAL K=10 ZERO-SHOT]", json.dumps(out["suites"]["mo_test_k10_50_si"]["by_k"], indent=2))
    return out


def eval_mm_grounded(m1_root: Path, n_workers: int = 24) -> dict[str, Any]:
    pred_path = m1_root / "preds" / "v10_4B_mm_grounded_v1.json"
    if not pred_path.exists():
        raise FileNotFoundError(f"Missing predictions: {pred_path}")
    pred_blob = json.loads(pred_path.read_text(encoding="utf-8"))
    suites = pred_blob["suites"]

    mm_te = _load_jsonl(Path("results_v06_scale_eval/bench12/mm_test_100.jsonl"))
    vcf60 = _load_jsonl(Path("results_v06_scale_eval/bench12/mm_visual_cf60.jsonl"))
    shuf100 = _load_jsonl(Path("results_v06_1_scale_eval/bench12/mm_gnd_rgb_shuffle_100_bijective.jsonl"))
    cperm48 = _load_jsonl(Path("results_v06_1_scale_eval/bench12/mm_gnd_color_perm_48_fixed_hashes.jsonl"))
    bswap48 = _load_jsonl(Path("results_v06_scale_eval/bench12/mm_gnd_binding_swap_48.jsonl"))

    out: dict[str, Any] = {"run_id": "v10_4B_mm_grounded_v1", "codec": "full_decimal", "suites": {}}
    for sname in ("mm_test_100_hard", "mm_test_100_si"):
        if sname in suites:
            rows = _eval_suite_parallel(
                suites[sname], mm_te, "full_decimal", sname, is_mm=True, n_workers=n_workers, mj_ver="4.1.0"
            )
            out["suites"][sname] = summarize_suite_rows_v07(rows, is_mm=True)
    if "vis_cf60" in suites:
        out["suites"]["vis_cf60"] = evaluate_vcf_v07(suites["vis_cf60"], vcf60, codec="full_decimal")
    if "gnd_rgb_shuffle_100_bijective" in suites and "gnd_binding_swap_48" in suites:
        # Evaluate RGB-Shuffle and Binding-Swap grounding directly (color_perm not re-inferred -> pass empty dummy handled below)
        gnd = evaluate_grounding_v07(
            orig_si_preds=suites["mm_test_100_si"],
            shuf_preds=suites["gnd_rgb_shuffle_100_bijective"],
            cperm_preds=suites.get("gnd_color_perm_48_fixed", []),
            bswap_preds=suites["gnd_binding_swap_48"],
            shuf_recs=shuf100,
            cperm_recs=cperm48 if "gnd_color_perm_48_fixed" in suites else [],
            bswap_recs=bswap48,
            codec="full_decimal",
        )
        out["suites"]["grounding"] = gnd

    eval_path = m1_root / "eval_v10_4B_mm_grounded_v1.json"
    eval_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("[EVAL MM GROUNDED DONE]", json.dumps(out, indent=2))
    return out


def main() -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    ap = argparse.ArgumentParser(description="Evaluate v1.0 Milestone 1 GPU predictions with Linux MuJoCo 4.1.0")
    ap.add_argument("--v07-root", type=Path, default=Path("results_v07_scaling"))
    ap.add_argument("--m1-root", type=Path, default=Path("results_v10_release/milestone1"))
    ap.add_argument("--n-workers", type=int, default=24)
    args = ap.parse_args()

    t0 = time.perf_counter()
    if (args.m1_root / "preds" / "v10_4B_mo_anchored_N4000.json").exists():
        eval_mo_anchored(args.v07_root, args.m1_root, n_workers=args.n_workers)
    if (args.m1_root / "preds" / "v10_4B_mm_grounded_v1.json").exists():
        eval_mm_grounded(args.m1_root, n_workers=args.n_workers)
    print(f"[Milestone 1 Eval] Total elapsed: {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
