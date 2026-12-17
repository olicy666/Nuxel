"""Nuxel v0.7 Pure-CPU Parallel MuJoCo 4.1.0 Evaluator, Confirmatory H1-H6 Statistics & Scaling-Law Analyzer.

Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`, `OMP_NUM_THREADS=1`, `<= 24` workers, MuJoCo 4.1.0).
Atomically caches per-checkpoint evaluations under `results_v07_scaling/eval/<run_id>.eval.json`, so running after
Wave 1A immediately proves H1-H6, and re-running after Wave 1B incrementally evaluates only newly finished checkpoints.
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from nuxel.bridges.mujoco_bridge import MuJoCoVerifier
from nuxel.v06_stats import paired_bootstrap_ci, runtime_metadata, sha256_file
from nuxel.v07_eval import (
    ERROR_CAPS_V07,
    compute_confirmatory_h1_h6,
    compute_local_loglog_increments,
    compute_meff_bootstrap,
    compute_single_curve_crossing_bootstrap,
    evaluate_cf80_v07,
    evaluate_grounding_v07,
    evaluate_mm_world_v07,
    evaluate_vcf_v07,
    evaluate_world_v07,
    fit_power_law_2param,
    summarize_continuous_v07,
    summarize_suite_rows_v07,
)

# Bump whenever evaluator logic, thresholds, or summary schema changes (P1-6)!
EVAL_SCHEMA_VERSION = "v07_eval_20261217_r2"


FROZEN_TEXT_SUITES = {
    "clean4_elastic_100": Path("results_v06_scale_eval/bench11/suite_clean4_elastic_100.jsonl"),
    "noisy15_100": Path("results_v06_scale_eval/bench11/suite_noisy15_100.jsonl"),
    "unseen_irreg_dx_100": Path("results_v06_scale_eval/bench11/suite_unseen_irreg_dx_100.jsonl"),
    "stress_cf80": Path("results_v06_scale_eval/bench11/suite_stress_cf80.jsonl"),
}

FROZEN_MM_SUITES = {
    "mm_test_100": Path("results_v06_scale_eval/bench12/mm_test_100.jsonl"),
    "vis_cf60": Path("results_v06_scale_eval/bench12/mm_visual_cf60.jsonl"),
    "gnd_rgb_shuffle_100_bijective": Path("results_v06_1_scale_eval/bench12/mm_gnd_rgb_shuffle_100_bijective.jsonl"),
    "gnd_color_perm_48_fixed": Path("results_v06_1_scale_eval/bench12/mm_gnd_color_perm_48_fixed_hashes.jsonl"),
    "gnd_binding_swap_48": Path("results_v06_scale_eval/bench12/mm_gnd_binding_swap_48.jsonl"),
}


def _load_jsonl(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def _eval_chunk_worker(task: tuple) -> list[dict[str, Any]]:
    """Evaluate a chunk of (pred_text, gt_record) pairs in a dedicated single-thread MuJoCo 4.1.0 worker."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    items, codec, suite_name, is_mm, mj_ver = task
    verifier = MuJoCoVerifier()
    cache: dict = {}
    out = []
    for pred_txt, rec in items:
        if is_mm:
            ev = evaluate_mm_world_v07(pred_txt, rec, codec=codec, suite_name=suite_name, verifier=verifier, gt_rollout_cache=cache, mj_ver=mj_ver)
        else:
            ev = evaluate_world_v07(pred_txt, rec, codec=codec, suite_name=suite_name, verifier=verifier, gt_rollout_cache=cache, mj_ver=mj_ver)
        out.append(ev)
    return out


def _eval_suite_parallel(
    preds: list[dict],
    records: list[dict],
    codec: str,
    suite_name: str,
    is_mm: bool,
    n_workers: int,
    mj_ver: str = "4.1.0",
) -> list[dict[str, Any]]:
    pmap = {p["id"]: p["prediction"] for p in preds}
    pairs = [(pmap.get(r["id"], ""), r) for r in records]
    chunk = max(4, (len(pairs) + n_workers - 1) // max(n_workers, 1))
    tasks = [(pairs[i:i + chunk], codec, suite_name, is_mm, mj_ver) for i in range(0, len(pairs), chunk)]
    if n_workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=min(int(n_workers), len(tasks))) as pool:
            chunks = list(pool.map(_eval_chunk_worker, tasks))
        rows = [r for ch in chunks for r in ch]
    else:
        rows = [r for t in tasks for r in _eval_chunk_worker(t)]
    # Preserve exact canonical record ordering
    by_id = {r["id"]: r for r in rows}
    return [by_id[rec["id"]] for rec in records]


def evaluate_one_run(
    done_meta: dict,
    out_root: Path,
    ref_suites: dict[str, list[dict]],
    n_workers: int = 24,
    mj_ver: str = "4.1.0",
    force: bool = False,
) -> dict[str, Any]:
    run_id = done_meta["run_id"]
    eval_dir = out_root / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    eval_path = eval_dir / f"{run_id}.eval.json"

    preds_file = Path(done_meta["preds_path"])
    actual_preds_sha = sha256_file(preds_file)
    if done_meta.get("preds_sha256"):
        assert actual_preds_sha == done_meta["preds_sha256"], (
            f"Prediction file SHA-256 mismatch for {run_id}: {actual_preds_sha} != {done_meta['preds_sha256']}"
        )

    if (not force) and eval_path.exists():
        cached = json.loads(eval_path.read_text(encoding="utf-8"))
        if (
            cached.get("eval_schema_version") == EVAL_SCHEMA_VERSION
            and cached.get("preds_sha256") == actual_preds_sha
            and cached.get("mujoco_version") == mj_ver
        ):
            print(f"  [Reuse eval] {run_id}", flush=True)
            return cached

    t0 = time.perf_counter()
    preds_doc = json.loads(preds_file.read_text(encoding="utf-8"))
    axis = done_meta["axis"]
    codec = done_meta["codec"]
    suites_pred = preds_doc["suites"]
    eval_out: dict[str, Any] = {
        "eval_schema_version": EVAL_SCHEMA_VERSION,
        "mujoco_version": mj_ver,
        "run_id": run_id,
        "wave": done_meta["wave"],
        "axis": axis,
        "model_size": done_meta["model_size"],
        "codec": codec,
        "n_train": done_meta["n_train"],
        "vit_last4": done_meta["vit_last4"],
        "preds_sha256": actual_preds_sha,
        "compute": done_meta["compute"],
        "val_ood_nll": done_meta["val_ood_nll"],
        "truncation_by_suite": done_meta["truncation_by_suite"],
        "suites": {},
    }

    if axis == "text":
        for sname in ("clean4_elastic_100", "noisy15_100", "unseen_irreg_dx_100"):
            rows = _eval_suite_parallel(suites_pred[sname], ref_suites[sname], codec, sname, is_mm=False, n_workers=n_workers, mj_ver=mj_ver)
            summ = summarize_suite_rows_v07(rows, is_mm=False)
            entry: dict[str, Any] = {"summary": summ, "rows": rows}
            if sname == "unseen_irreg_dx_100":
                # 99-world valid-GT sensitivity excluding immutable frozen test_0067 (P0-12)
                rows_99 = [r for r in rows if r["id"] != "test_0067"]
                entry["summary_99_valid_gt"] = summarize_suite_rows_v07(rows_99, is_mm=False)
            eval_out["suites"][sname] = entry
        cf_res = evaluate_cf80_v07(suites_pred["stress_cf80"], ref_suites["stress_cf80"], codec=codec)
        eval_out["suites"]["stress_cf80"] = cf_res

    elif axis == "mm":
        for sname in ("mm_hard_100", "mm_si_100"):
            rows = _eval_suite_parallel(suites_pred[sname], ref_suites["mm_test_100"], codec, sname, is_mm=True, n_workers=n_workers, mj_ver=mj_ver)
            eval_out["suites"][sname] = {"summary": summarize_suite_rows_v07(rows, is_mm=True), "rows": rows}
        eval_out["suites"]["vis_cf60"] = evaluate_vcf_v07(suites_pred["vis_cf60"], ref_suites["vis_cf60"], codec=codec)
        eval_out["suites"]["vis_cf_wall_insupport_20"] = evaluate_vcf_v07(
            suites_pred["vis_cf_wall_insupport_20"], ref_suites["vis_cf_wall_insupport_20"], codec=codec
        )
        if "gnd_rgb_shuffle_100_bijective" in suites_pred:
            eval_out["suites"]["grounding"] = evaluate_grounding_v07(
                orig_si_preds=suites_pred["mm_si_100"],
                shuf_preds=suites_pred["gnd_rgb_shuffle_100_bijective"],
                cperm_preds=suites_pred["gnd_color_perm_48_fixed"],
                bswap_preds=suites_pred["gnd_binding_swap_48"],
                shuf_recs=ref_suites["gnd_rgb_shuffle_100_bijective"],
                cperm_recs=ref_suites["gnd_color_perm_48_fixed"],
                bswap_recs=ref_suites["gnd_binding_swap_48"],
                codec=codec,
            )

    else:  # Axis 4 Multi-Object (K in {1, 2, 4, 6, 8})
        mo_recs = ref_suites["mo_test_500"]
        rows = _eval_suite_parallel(suites_pred["mo_test_500"], mo_recs, codec, "mo_test_500", is_mm=False, n_workers=n_workers, mj_ver=mj_ver)
        rec_pmode = {r["id"]: r["prompt_mode"] for r in mo_recs}
        for rw in rows:
            rw["prompt_mode"] = rec_pmode[rw["id"]]
        by_k: dict[str, Any] = {}
        p_obj_1 = None
        for k in (1, 2, 4, 6, 8):
            kr = [r for r in rows if int(r["k_bodies"]) == k]
            ks = summarize_suite_rows_v07(kr, is_mm=False)
            ks["si_s_joint_full_pct"] = round(100.0 * float(np.mean([r["s_joint_full"] for r in kr if r["prompt_mode"] == "prompt_si"])), 2)
            ks["hard_s_joint_full_pct"] = round(100.0 * float(np.mean([r["s_joint_full"] for r in kr if r["prompt_mode"] == "prompt_derived_hard"])), 2)
            if k == 1:
                p_obj_1 = float(ks["p_obj_pct"]) / 100.0
            ks["indep_error_baseline_p1_pow_k_pct"] = round(100.0 * (p_obj_1 ** k), 2) if p_obj_1 is not None else None
            # JointEdge failure breakdown per K (P1-4 / K=8 diagnostic!)
            j_diag_counts: dict[str, int] = {}
            for rw in kr:
                jd = str(rw.get("joint_edge_diag", "unknown"))
                j_diag_counts[jd] = j_diag_counts.get(jd, 0) + 1
            ks["joint_edge_diag_counts"] = j_diag_counts
            ks["joint_edge_ok_pct"] = round(100.0 * float(np.mean([bool(rw["joint_edge_ok"]) for rw in kr])), 2)
            ks["full_scene_geom_ok_pct"] = round(100.0 * float(np.mean([bool(rw["full_scene_geom_ok"]) for rw in kr])), 2)
            by_k[str(k)] = ks
        k68_rows = [r for r in rows if int(r["k_bodies"]) in (6, 8)]
        eval_out["suites"]["mo_test_500"] = {
            "summary_all": summarize_suite_rows_v07(rows, is_mm=False),
            "summary_k6_k8_equal": summarize_suite_rows_v07(k68_rows, is_mm=False),
            "by_k": by_k,
            "rows": rows,
        }

    eval_out["eval_elapsed_s"] = round(time.perf_counter() - t0, 2)
    tmp = eval_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(eval_out), encoding="utf-8")
    tmp.replace(eval_path)
    print(f"  [Evaluated] {run_id} in {eval_out['eval_elapsed_s']:.1f}s", flush=True)
    return eval_out


def build_confirmatory_and_scaling_analyses(evals: dict[str, dict], out_root: Path) -> dict[str, Any]:
    eval_dir = out_root / "eval"

    # ------------------------------------------------------------------
    # 1. Pre-Registered Confirmatory H1-H6 (Holm-Bonferroni FWER alpha=0.05)
    # ------------------------------------------------------------------
    h_specs = [
        ("H1", "4B Canon(10.8k) vs 4B NonCanon(10.8k) | Noisy15 S_joint_full",
         "w1a_4B_text_full_decimal_N10800", "w1a_4B_text_noncanon_N10800", "noisy15_100", "s_joint_full", None),
        ("H2", "4B FullDecimal(10.8k) vs 4B Opaque10(10.8k) | UnseenIrregDx S_joint_full",
         "w1a_4B_text_full_decimal_N10800", "w1a_4B_text_opaque10_N10800", "unseen_irreg_dx_100", "s_joint_full", None),
        ("H3", "4B Canon(30k) vs 4B Canon(1.2k) | Noisy15 Codec-Optimal Exact",
         "w1a_4B_text_full_decimal_N30000", "w1a_4B_text_full_decimal_N1200", "noisy15_100", "codec_optimal_exact", None),
        ("H4", "8B Canon(10.8k) vs 2B Canon(10.8k) | Noisy15 Codec-Optimal Exact",
         "w1a_8B_text_full_decimal_N10800", "w1a_2B_text_full_decimal_N10800", "noisy15_100", "codec_optimal_exact", None),
        ("H5", "4B MM(9.6k) vs 4B MM(1.2k) | MM-Hard-100 S_joint_full_vis",
         "w1a_4B_mm_full_decimal_N9600", "w1a_4B_mm_full_decimal_N1200", "mm_hard_100", "s_joint_full_vis", None),
        ("H6", "4B MO_Canon(4k) vs 4B MO_NonCanon(4k) | K in {6,8} S_joint_full",
         "w1a_4B_mo_canon_N4000", "w1a_4B_mo_noncanon_N4000", "mo_test_500", "s_joint_full", (6, 8)),
    ]

    confirmatory = None
    if all((a in evals and b in evals) for _, _, a, b, _, _, _ in h_specs):
        comps = []
        for hid, lbl, ra, rb, suite, metric, k_filt in h_specs:
            rows_a = evals[ra]["suites"][suite]["rows"]
            rows_b = evals[rb]["suites"][suite]["rows"]
            if k_filt is not None:
                rows_a = [r for r in rows_a if int(r["k_bodies"]) in k_filt]
                rows_b = [r for r in rows_b if int(r["k_bodies"]) in k_filt]
                strata = [f"K{r['k_bodies']}" for r in rows_a]
            else:
                strata = None
            comps.append({
                "id": hid, "label": lbl,
                "a_flags": [bool(r[metric]) for r in rows_a],
                "b_flags": [bool(r[metric]) for r in rows_b],
                "strata": strata,
            })
        confirmatory = compute_confirmatory_h1_h6(comps, alpha=0.05, n_boot=10000, seed=202607)
        # Also include H2 99-world valid-GT sensitivity (excluding frozen test_0067, P0-12)
        # Note: exploratory sensitivity ONLY (not a 7th confirmatory hypothesis; raw p reported separately!).
        r2a = [r for r in evals["w1a_4B_text_full_decimal_N10800"]["suites"]["unseen_irreg_dx_100"]["rows"] if r["id"] != "test_0067"]
        r2b = [r for r in evals["w1a_4B_text_opaque10_N10800"]["suites"]["unseen_irreg_dx_100"]["rows"] if r["id"] != "test_0067"]
        h2_99 = compute_confirmatory_h1_h6([{
            "id": "H2_99_sensitivity", "label": "Exploratory H2 sensitivity excluding frozen test_0067 (99 raw-GT valid worlds)",
            "a_flags": [bool(r["s_joint_full"]) for r in r2a],
            "b_flags": [bool(r["s_joint_full"]) for r in r2b],
        }], alpha=0.05, n_boot=10000, seed=202699)["hypotheses"][0]
        h2_99.pop("confirmed_fwer_05", None)
        h2_99.pop("holm_adj_p", None)
        confirmatory["h2_sensitivity_99_valid_gt"] = h2_99
        ora_diag_p = out_root / "phase0" / "unseen_irreg_dx_oracle_diagnostics.json"
        if ora_diag_p.exists():
            ora_diag = json.loads(ora_diag_p.read_text(encoding="utf-8"))
            bad_dec_ids = set(ora_diag.get("full_decimal_gt_failed_ids", []))
            r2a_dec = [r for r in evals["w1a_4B_text_full_decimal_N10800"]["suites"]["unseen_irreg_dx_100"]["rows"] if r["id"] not in bad_dec_ids]
            r2b_dec = [r for r in evals["w1a_4B_text_opaque10_N10800"]["suites"]["unseen_irreg_dx_100"]["rows"] if r["id"] not in bad_dec_ids]
            h2_dec = compute_confirmatory_h1_h6([{
                "id": f"H2_{len(r2a_dec)}_v07_decimal_oracle_sensitivity",
                "label": f"Exploratory H2 sensitivity excluding {sorted(bad_dec_ids)} (v0.7 FullDecimal-Oracle passing worlds)",
                "a_flags": [bool(r["s_joint_full"]) for r in r2a_dec],
                "b_flags": [bool(r["s_joint_full"]) for r in r2b_dec],
            }], alpha=0.05, n_boot=10000, seed=202697)["hypotheses"][0]
            h2_dec.pop("confirmed_fwer_05", None)
            h2_dec.pop("holm_adj_p", None)
            confirmatory["h2_sensitivity_v07_decimal_oracle"] = h2_dec
        (eval_dir / "confirmatory_h1_h6.json").write_text(json.dumps(confirmatory, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # 2. Descriptive 2-Param Power-Law Fits (4-Point Curves Only, G07)
    # ------------------------------------------------------------------
    power_laws: dict[str, Any] = {}

    def _try_4pt_text(name: str, ids_ns: list[tuple[str, int]]):
        if not all(rid in evals for rid, _ in ids_ns):
            return
        ns = [n for _, n in ids_ns]
        power_laws[name] = {
            "noisy15_err_1_minus_sjoint": fit_power_law_2param(
                ns, [[0.0 if r["s_joint_full"] else 1.0 for r in evals[rid]["suites"]["noisy15_100"]["rows"]] for rid, _ in ids_ns]
            ),
            "noisy15_err_1_minus_exact": fit_power_law_2param(
                ns, [[0.0 if r["codec_optimal_exact"] else 1.0 for r in evals[rid]["suites"]["noisy15_100"]["rows"]] for rid, _ in ids_ns]
            ),
            "noisy15_e_arith_capped_pct": fit_power_law_2param(
                ns, [[float(r["e_arithmetic_capped_pct"]) for r in evals[rid]["suites"]["noisy15_100"]["rows"]] for rid, _ in ids_ns]
            ),
            "val_ood_nll_world_macro": fit_power_law_2param(
                ns, [evals[rid]["val_ood_nll"]["per_world_nll"] for rid, _ in ids_ns]
            ),
        }

    _try_4pt_text("4B_text_full_decimal", [
        ("w1a_4B_text_full_decimal_N1200", 1200),
        ("w1a_4B_text_full_decimal_N3600", 3600),
        ("w1a_4B_text_full_decimal_N10800", 10800),
        ("w1a_4B_text_full_decimal_N30000", 30000),
    ])
    _try_4pt_text("2B_text_full_decimal", [
        ("w1b_2B_text_full_decimal_N1200", 1200),
        ("w1b_2B_text_full_decimal_N3600", 3600),
        ("w1a_2B_text_full_decimal_N10800", 10800),
        ("w1b_2B_text_full_decimal_N30000", 30000),
    ])

    mm_4pt = [
        ("w1a_4B_mm_full_decimal_N1200", 1200),
        ("w1b_4B_mm_full_decimal_N2400", 2400),
        ("w1b_4B_mm_full_decimal_N4800", 4800),
        ("w1a_4B_mm_full_decimal_N9600", 9600),
    ]
    if all(rid in evals for rid, _ in mm_4pt):
        ns = [n for _, n in mm_4pt]
        power_laws["4B_mm_full_decimal"] = {
            "mm_hard_err_1_minus_sjoint_vis": fit_power_law_2param(
                ns, [[0.0 if r["s_joint_full_vis"] else 1.0 for r in evals[rid]["suites"]["mm_hard_100"]["rows"]] for rid, _ in mm_4pt]
            ),
            "mm_hard_pos_capped_mm": fit_power_law_2param(
                ns, [[float(r["vis_pos_err_capped_mm"]) for r in evals[rid]["suites"]["mm_hard_100"]["rows"]] for rid, _ in mm_4pt]
            ),
            "mm_hard_ext_capped_mm": fit_power_law_2param(
                ns, [[float(r["vis_ext_err_capped_mm"]) for r in evals[rid]["suites"]["mm_hard_100"]["rows"]] for rid, _ in mm_4pt]
            ),
            "val_mm_ood_nll_world_macro": fit_power_law_2param(
                ns, [evals[rid]["val_ood_nll"]["per_world_nll"] for rid, _ in mm_4pt]
            ),
        }

    # ------------------------------------------------------------------
    # 3. Pre-Registered M_eff(y) 4-Category Censoring Table (R2-P1-4)
    # ------------------------------------------------------------------
    meff_table: dict[str, Any] = {}
    curves_text = {
        "4B_Canon": [("w1a_4B_text_full_decimal_N1200", 1200), ("w1a_4B_text_full_decimal_N3600", 3600), ("w1a_4B_text_full_decimal_N10800", 10800), ("w1a_4B_text_full_decimal_N30000", 30000)],
        "4B_NonCanon": [("w1b_4B_text_noncanon_N1200", 1200), ("w1b_4B_text_noncanon_N3600", 3600), ("w1a_4B_text_noncanon_N10800", 10800)],
        "4B_CompactJSON": [("w1b_4B_text_compact_json_N1200", 1200), ("w1b_4B_text_compact_json_N3600", 3600), ("w1b_4B_text_compact_json_N10800", 10800)],
        "4B_Opaque10": [("w1b_4B_text_opaque10_N1200", 1200), ("w1b_4B_text_opaque10_N3600", 3600), ("w1a_4B_text_opaque10_N10800", 10800)],
        "2B_Canon": [("w1b_2B_text_full_decimal_N1200", 1200), ("w1b_2B_text_full_decimal_N3600", 3600), ("w1a_2B_text_full_decimal_N10800", 10800), ("w1b_2B_text_full_decimal_N30000", 30000)],
        "8B_Canon": [("w1b_8B_text_full_decimal_N1200", 1200), ("w1b_8B_text_full_decimal_N3600", 3600), ("w1a_8B_text_full_decimal_N10800", 10800)],
    }

    def _curve_mat(spec_list, suite, metric, scale=1.0):
        ns = [n for _, n in spec_list]
        mat = [[float(r[metric]) * scale for r in evals[rid]["suites"][suite]["rows"]] for rid, _ in spec_list]
        return ns, mat

    for pair_lbl, ca_name, cb_name in (
        ("4B_Canon_vs_4B_NonCanon", "4B_Canon", "4B_NonCanon"),
        ("4B_Canon_vs_4B_CompactJSON", "4B_Canon", "4B_CompactJSON"),
        ("4B_Canon_vs_4B_Opaque10", "4B_Canon", "4B_Opaque10"),
        ("8B_Canon_vs_2B_Canon", "8B_Canon", "2B_Canon"),
        ("4B_Canon_vs_2B_Canon", "4B_Canon", "2B_Canon"),
    ):
        ca_s, cb_s = curves_text[ca_name], curves_text[cb_name]
        if not (all(r in evals for r, _ in ca_s) and all(r in evals for r, _ in cb_s)):
            continue
        meff_table[pair_lbl] = {}
        for m_lbl, suite, field, scale, higher, targets in (
            ("Noisy15_S_joint_full", "noisy15_100", "s_joint_full", 100.0, True, (80.0, 90.0)),
            ("Noisy15_CodecOpt_Exact", "noisy15_100", "codec_optimal_exact", 100.0, True, (50.0, 70.0)),
            ("Noisy15_E_arith_capped", "noisy15_100", "e_arithmetic_capped_pct", 1.0, False, (1.0, 0.5)),
        ):
            na, ma = _curve_mat(ca_s, suite, field, scale)
            nb, mb = _curve_mat(cb_s, suite, field, scale)
            for ty in targets:
                meff_table[pair_lbl][f"{m_lbl}@{ty}"] = compute_meff_bootstrap(
                    na, ma, nb, mb, target_y=ty, higher_is_better=higher, n_boot=10000
                )

    # Single-curve MM PosMAE target crossings (12 mm & 9 mm) for 4B_mm_full_decimal (P0-1)
    mm_crossings: dict[str, Any] = {}
    if all(rid in evals for rid, _ in mm_4pt):
        ns_mm = [n for _, n in mm_4pt]
        mat_pos = [[float(r["vis_pos_err_capped_mm"]) for r in evals[rid]["suites"]["mm_hard_100"]["rows"]] for rid, _ in mm_4pt]
        for tgt_mm in (12.0, 9.0):
            mm_crossings[f"4B_MM_Hard_PosMAE_capped@{tgt_mm}mm"] = compute_single_curve_crossing_bootstrap(
                ns_mm, mat_pos, target_y=tgt_mm, higher_is_better=False, n_boot=10000
            )

    # Local log-log increments for 3-point curves (NonCanon, CompactJSON, Opaque10, 8B_text, P1-5)
    local_increments_3pt: dict[str, Any] = {}
    for cname in ("4B_NonCanon", "4B_CompactJSON", "4B_Opaque10", "8B_Canon"):
        cspec = curves_text[cname]
        if all(r in evals for r, _ in cspec):
            ns3 = [n for _, n in cspec]
            local_increments_3pt[cname] = {
                "noisy15_err_1_minus_sjoint": compute_local_loglog_increments(
                    ns3, [[0.0 if r["s_joint_full"] else 1.0 for r in evals[rid]["suites"]["noisy15_100"]["rows"]] for rid, _ in cspec]
                ),
                "noisy15_err_1_minus_exact": compute_local_loglog_increments(
                    ns3, [[0.0 if r["codec_optimal_exact"] else 1.0 for r in evals[rid]["suites"]["noisy15_100"]["rows"]] for rid, _ in cspec]
                ),
                "noisy15_e_arith_capped_pct": compute_local_loglog_increments(
                    ns3, [[float(r["e_arithmetic_capped_pct"]) for r in evals[rid]["suites"]["noisy15_100"]["rows"]] for rid, _ in cspec]
                ),
                "val_ood_nll_world_macro": compute_local_loglog_increments(
                    ns3, [evals[rid]["val_ood_nll"]["per_world_nll"] for rid, _ in cspec]
                ),
            }

    # ------------------------------------------------------------------
    # 4. Survivor-Bias-Free Paired Continuous Diagnostics (ALL H1..H5 + ViT-Last4, P1-5)
    # ------------------------------------------------------------------
    paired_cont: dict[str, Any] = {}
    for tag, ra_id, rb_id, suite in (
        ("H1_4B_Canon_vs_NonCanon_10800_noisy15", "w1a_4B_text_full_decimal_N10800", "w1a_4B_text_noncanon_N10800", "noisy15_100"),
        ("H2_4B_Decimal_vs_Opaque10_10800_unseen", "w1a_4B_text_full_decimal_N10800", "w1a_4B_text_opaque10_N10800", "unseen_irreg_dx_100"),
        ("H3_4B_Canon_30k_vs_1.2k_noisy15", "w1a_4B_text_full_decimal_N30000", "w1a_4B_text_full_decimal_N1200", "noisy15_100"),
        ("H4_8B_vs_2B_Canon_10800_noisy15", "w1a_8B_text_full_decimal_N10800", "w1a_2B_text_full_decimal_N10800", "noisy15_100"),
    ):
        if ra_id in evals and rb_id in evals:
            ra = evals[ra_id]["suites"][suite]["rows"]
            rb = evals[rb_id]["suites"][suite]["rows"]
            paired_cont[tag] = {
                "e_arithmetic_pct": summarize_continuous_v07(ra, "e_arithmetic_pct", ERROR_CAPS_V07["e_arithmetic_pct"], rows_b=rb),
                "e_arith_capped_diff": paired_bootstrap_ci([float(r["e_arithmetic_capped_pct"]) for r in ra], [float(r["e_arithmetic_capped_pct"]) for r in rb], scale=1.0),
            }

    for tag, ra_id, rb_id in (
        ("H5_4B_MM_9600_vs_1200_mm_hard", "w1a_4B_mm_full_decimal_N9600", "w1a_4B_mm_full_decimal_N1200"),
        ("ViTLast4_vs_FrozenViT_4800_mm_hard", "w1b_4B_mm_vitlast4_N4800", "w1b_4B_mm_full_decimal_N4800"),
    ):
        if ra_id in evals and rb_id in evals:
            ra = evals[ra_id]["suites"]["mm_hard_100"]["rows"]
            rb = evals[rb_id]["suites"]["mm_hard_100"]["rows"]
            paired_cont[tag] = {
                "vis_pos_mm": summarize_continuous_v07(ra, "vis_pos_err_mm", ERROR_CAPS_V07["vis_pos_err_mm"], rows_b=rb),
                "vis_ext_mm": summarize_continuous_v07(ra, "vis_ext_err_mm", ERROR_CAPS_V07["vis_ext_err_mm"], rows_b=rb),
                "wall_mm": summarize_continuous_v07(
                    ra, "wall_err_mm", ERROR_CAPS_V07["wall_err_mm"], rows_b=rb,
                    eligible_mask=[r["has_hollow"] for r in ra], capped_key="wall_err_capped_mm",
                ),
                "s_joint_full_vis_diff_pp": paired_bootstrap_ci([float(r["s_joint_full_vis"]) for r in ra], [float(r["s_joint_full_vis"]) for r in rb], scale=100.0),
                "s_joint_full_strict_diff_pp": paired_bootstrap_ci([float(r["s_joint_full"]) for r in ra], [float(r["s_joint_full"]) for r in rb], scale=100.0),
            }

    scaling_doc = {
        "eval_schema_version": EVAL_SCHEMA_VERSION,
        "power_law_2param_fits": power_laws,
        "local_loglog_increments_3pt": local_increments_3pt,
        "meff_censoring_table": meff_table,
        "mm_single_curve_crossings": mm_crossings,
        "paired_continuous_diagnostics": paired_cont,
    }
    (eval_dir / "scaling_laws_v07.json").write_text(json.dumps(scaling_doc, indent=2), encoding="utf-8")
    return {"confirmatory_h1_h6": confirmatory, "scaling_laws": scaling_doc}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", type=Path, default=Path("results_v07_scaling"))
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--force", action="store_true", help="Ignore cached .eval.json files and recompute from raw predictions.")
    args = ap.parse_args()

    env = runtime_metadata(require_mujoco_410=True)
    mj_ver = str(env["mujoco_version"])
    print(f"=== [v0.7 CPU MuJoCo {mj_ver} Evaluator] workers={args.workers} ===", flush=True)

    ref_suites: dict[str, list[dict]] = {}
    for k, p in list(FROZEN_TEXT_SUITES.items()) + list(FROZEN_MM_SUITES.items()):
        ref_suites[k] = _load_jsonl(p)
    ref_suites["vis_cf_wall_insupport_20"] = _load_jsonl(args.out_root / "data" / "vis_cf_wall_insupport_20.jsonl")
    ref_suites["mo_test_500"] = _load_jsonl(args.out_root / "data" / "mo_test_500.jsonl")

    done_paths = sorted((args.out_root / "runs").glob("*.done.json"))
    print(f"Found {len(done_paths)} completed checkpoint(s) to evaluate.", flush=True)

    evals: dict[str, dict] = {}
    compact_summaries: dict[str, dict] = {}
    for dp in done_paths:
        dm = json.loads(dp.read_text(encoding="utf-8"))
        ev = evaluate_one_run(dm, args.out_root, ref_suites, n_workers=min(int(args.workers), 24), mj_ver=mj_ver, force=bool(args.force))
        evals[dm["run_id"]] = ev
        # Compact summary without heavy per-world rows for quick inspection & plotting
        cs = {k: v for k, v in ev.items() if k != "suites"}
        cs["suites"] = {}
        for sk, sv in ev["suites"].items():
            if isinstance(sv, dict):
                cs["suites"][sk] = {kk: vv for kk, vv in sv.items() if kk not in ("rows", "details")}
            else:
                cs["suites"][sk] = sv
        compact_summaries[dm["run_id"]] = cs

    analyses = build_confirmatory_and_scaling_analyses(evals, args.out_root)
    master = {
        "env": env,
        "n_evaluated": len(evals),
        "checkpoints": compact_summaries,
        **analyses,
    }
    (args.out_root / "eval" / "eval_summary_v07.json").write_text(json.dumps(master, indent=2), encoding="utf-8")
    print(f"=== [DONE] Wrote results_v07_scaling/eval/eval_summary_v07.json ({len(evals)} checkpoints) ===", flush=True)


if __name__ == "__main__":
    main()
