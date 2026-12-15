"""Standalone Inference-Only GPU Runner & MuJoCo 4.1.0 Evaluator for Physel-3D v0.6 Bench 11-v2
(N=100 OOD worlds x 3 decisive suites + Stress-CF80-WideNoisy across 3 saved seeds = 5,520 predictions).
ZERO training code; strictly read-only adapter loading with pre/post SHA-256 verification and single-GPU monitoring."""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiments.eval_bench11 import (
    evaluate_bench11_cf40,
    evaluate_bench11_suite,
)
from experiments.run_bench10_train import _generate_predictions, _load_jsonl
from experiments.run_v06_bench4_gpu import GPUMonitor
from physel3d.bridges.mujoco_bridge import MuJoCoVerifier
from physel3d.v06_stats import paired_bootstrap_ci, runtime_metadata, sha256_file, stable_seed


SEEDS = (42, 123, 2026)
DEFAULT_MODEL_PATH = "/media/hznu-303/sde/xfy/.cache/huggingface/hub/models--Qwen--Qwen3-VL-4B-Instruct/snapshots/ebb281ec70b05090aa6165b016eac8ec08e71b17"

# 12 Saved Adapters: 3 same-version v0.5 Wave 11B conditions + 1 historical v0.4 zero-shot baseline
ADAPTER_SPECS = (
    # (cond_name, adapter_root, codec, use_calc, provenance_tag)
    ("FullDecimal_Direct_v05Noisy", "results_v05_arith/adapters", "full_decimal", False, "v05_noisy_supervised"),
    ("FullDecimal_Calc_v05Noisy", "results_v05_arith/adapters", "full_decimal", True, "v05_noisy_supervised"),
    ("Opaque10_Direct_v05Noisy", "results_v05_arith/adapters", "opaque_10bit", False, "v05_noisy_supervised"),
    ("CompactJSON_Direct_v04ZeroShot", "results_v04/adapters", "compact_json", False, "v04_historical_zeroshot"),
)


def _adapter_dir(root: str, cond: str, seed: int) -> Path:
    base = cond.replace("_v04ZeroShot", "")
    return Path(root) / f"{base}_seed{seed}"


def _adapter_weight_sha256(adir: Path) -> str:
    sf = adir / "adapter_model.safetensors"
    if sf.exists():
        return sha256_file(sf)
    bn = adir / "adapter_model.bin"
    return sha256_file(bn)


def run_inference(out_dir: Path, model_id: str = DEFAULT_MODEL_PATH, batch_size: int = 24) -> dict:
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    suites = {
        "clean4_elastic_100": _load_jsonl(out_dir / "suite_clean4_elastic_100.jsonl"),
        "noisy15_100": _load_jsonl(out_dir / "suite_noisy15_100.jsonl"),
        "unseen_irreg_dx_100": _load_jsonl(out_dir / "suite_unseen_irreg_dx_100.jsonl"),
        "stress_cf80": _load_jsonl(out_dir / "suite_stress_cf80.jsonl"),
    }

    mon = GPUMonitor(out_dir / "logs" / "gpu_monitor_bench11_v06.log", interval_s=15.0)
    mon.start()
    adapter_hashes_pre: dict[str, str] = {}
    adapter_hashes_post: dict[str, str] = {}
    all_preds: dict[str, dict[str, dict[str, list[dict]]]] = {}
    total_trunc = 0

    try:
        processor = AutoProcessor.from_pretrained(model_id, local_files_only=True)
        tokenizer = processor.tokenizer
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id

        for cond_name, aroot, codec, use_calc, _prov in ADAPTER_SPECS:
            all_preds[cond_name] = {}
            max_toks = 768 if use_calc else 640
            for seed in SEEDS:
                adir = _adapter_dir(aroot, cond_name, seed)
                assert adir.exists(), f"Missing saved adapter: {adir}"
                h_pre = _adapter_weight_sha256(adir)
                adapter_hashes_pre[f"{cond_name}_s{seed}"] = h_pre

                shard_path = out_dir / f"preds_{cond_name}_seed{seed}.json"
                if shard_path.exists():
                    print(f"[Reuse existing shard] {shard_path.name}", flush=True)
                    shard = json.loads(shard_path.read_text(encoding="utf-8"))
                    all_preds[cond_name][str(seed)] = shard["suites"]
                    total_trunc += int(shard.get("truncated_total", 0))
                    adapter_hashes_post[f"{cond_name}_s{seed}"] = _adapter_weight_sha256(adir)
                    continue

                t0 = time.perf_counter()
                print(f">>> Inference-only loading {adir} (read-only eval)...", flush=True)
                base_m = Qwen3VLForConditionalGeneration.from_pretrained(
                    model_id, torch_dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True
                )
                model = PeftModel.from_pretrained(base_m, str(adir), is_trainable=False)
                model.eval()
                seed_suites = {}
                seed_trunc = 0
                with torch.inference_mode():
                    for sname, srecs in suites.items():
                        gen = _generate_predictions(
                            model, tokenizer, srecs, codec=codec, prompt_key="prompt_derived_hard",
                            use_calc=use_calc, device="cuda:0", batch_size=batch_size, max_new_tokens=max_toks,
                        )
                        seed_suites[sname] = gen["predictions"]
                        seed_trunc += int(gen["truncation_count"])
                total_trunc += seed_trunc
                del model, base_m
                gc.collect()
                torch.cuda.empty_cache()

                h_post = _adapter_weight_sha256(adir)
                assert h_pre == h_post, f"Adapter hash mutated on {adir}!"
                adapter_hashes_post[f"{cond_name}_s{seed}"] = h_post
                shard_data = {
                    "condition": cond_name, "seed": seed, "adapter_dir": str(adir),
                    "adapter_sha256": h_pre, "truncated_total": seed_trunc,
                    "elapsed_s": round(time.perf_counter() - t0, 1),
                    "suites": seed_suites,
                }
                shard_path.write_text(json.dumps(shard_data), encoding="utf-8")
                all_preds[cond_name][str(seed)] = seed_suites
                print(f"    Done {cond_name} s{seed} in {shard_data['elapsed_s']}s | trunc={seed_trunc}", flush=True)
    finally:
        mon.stop()

    out_meta = {
        "adapter_hashes_pre": adapter_hashes_pre,
        "adapter_hashes_post": adapter_hashes_post,
        "total_truncated": total_trunc,
    }
    (out_dir / "infer_meta_bench11_v06.json").write_text(json.dumps(out_meta, indent=2), encoding="utf-8")
    return {"all_preds": all_preds, **out_meta}


def _load_existing_shards(out_dir: Path) -> dict:
    all_preds: dict[str, dict[str, dict[str, list[dict]]]] = {}
    meta_p = out_dir / "infer_meta_bench11_v06.json"
    meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
    h_pre, h_post = dict(meta.get("adapter_hashes_pre", {})), dict(meta.get("adapter_hashes_post", {}))
    tot_trunc = 0
    for cond_name, aroot, _codec, _use_calc, _prov in ADAPTER_SPECS:
        all_preds[cond_name] = {}
        for seed in SEEDS:
            sh = json.loads((out_dir / f"preds_{cond_name}_seed{seed}.json").read_text(encoding="utf-8"))
            all_preds[cond_name][str(seed)] = sh["suites"]
            tot_trunc += int(sh.get("truncated_total", 0))
            adir = _adapter_dir(aroot, cond_name, seed)
            h_pre.setdefault(f"{cond_name}_s{seed}", sh.get("adapter_sha256", _adapter_weight_sha256(adir)))
            h_post.setdefault(f"{cond_name}_s{seed}", _adapter_weight_sha256(adir))
    return {"all_preds": all_preds, "adapter_hashes_pre": h_pre, "adapter_hashes_post": h_post, "total_truncated": tot_trunc}


def evaluate_all(out_dir: Path, inf_info: dict) -> dict:
    env = runtime_metadata(require_mujoco_410=True)
    verifier = MuJoCoVerifier()
    suites = {
        "clean4_elastic_100": _load_jsonl(out_dir / "suite_clean4_elastic_100.jsonl"),
        "noisy15_100": _load_jsonl(out_dir / "suite_noisy15_100.jsonl"),
        "unseen_irreg_dx_100": _load_jsonl(out_dir / "suite_unseen_irreg_dx_100.jsonl"),
    }
    cf80 = _load_jsonl(out_dir / "suite_stress_cf80.jsonl")
    all_preds = inf_info["all_preds"]

    # Oracle ceilings on N=100 suites (Raw PhysIR GT + Decimal TiesEven Quotient Oracle)
    oracle_ceilings = {}
    from experiments.eval_bench10 import evaluate_world_against_gt
    from physel3d.world import PhyselWorld

    for sname, srecs in suites.items():
        raw_ok = 0
        for r in srecs:
            re_r = dict(r)
            re_r["id"] = f"{sname}|{r['id']}|{r['world_hash']}|raw"
            ev_raw = evaluate_world_against_gt(PhyselWorld.from_physir(r["physir_json"], fmt="json"), gt_record=re_r, verifier=verifier, gt_rollout_cache={})
            raw_ok += int(bool(ev_raw["s_joint_full"]))
        o_preds = [{"id": r["id"], "archetype": r["archetype"], "prediction": r["obs_oracle_full_decimal"]} for r in srecs]
        ev_o = evaluate_bench11_suite(o_preds, srecs, codec="full_decimal", suite_name=sname, verifier=verifier, expect_calc=False)
        oracle_ceilings[sname] = {
            "raw_physir_gt_pass_n": raw_ok,
            "raw_physir_gt_pct": float(100.0 * raw_ok / len(srecs)),
            "decimal_quotient_oracle_s_joint_full_pct": ev_o["summary"]["s_joint_full_pct"],
            "decimal_quotient_oracle_codec_opt_pct": ev_o["summary"]["codec_optimal_exact_pct"],
            "decimal_quotient_oracle_mat5_pct": ev_o["summary"]["acc_material_5pct"],
        }

    # Evaluate every condition x seed
    per_cond_suite: dict[str, dict[str, dict[str, Any]]] = {}
    per_cond_cf: dict[str, dict[str, Any]] = {}
    gt_cache: dict = {}

    for cond_name, _aroot, codec, use_calc, prov in ADAPTER_SPECS:
        per_cond_suite[cond_name] = {}
        for sname, srecs in suites.items():
            seed_evals = []
            for seed in SEEDS:
                preds = all_preds[cond_name][str(seed)][sname]
                ev = evaluate_bench11_suite(
                    preds, srecs, codec=codec, suite_name=f"v06_{sname}", verifier=verifier,
                    gt_rollout_cache=gt_cache, expect_calc=use_calc,
                )
                seed_evals.append({"seed": seed, "summary": ev["summary"], "rows": ev["rows"]})
            # Compute valid-only AND unconditional E_arith (setting parse-failed worlds to 100% penalty for unconditional bound, P1-12!)
            e_arith_valid_vals = []
            e_arith_uncond_vals = []
            valid_n = 0
            total_n = 0
            for se in seed_evals:
                for pw in se["rows"]:
                    total_n += 1
                    if pw.get("grammar_valid") and pw.get("e_arithmetic_pct") is not None:
                        e_arith_valid_vals.append(float(pw["e_arithmetic_pct"]))
                        e_arith_uncond_vals.append(float(pw["e_arithmetic_pct"]))
                        valid_n += 1
                    else:
                        e_arith_uncond_vals.append(100.0)
            s_fulls = [se["summary"]["s_joint_full_pct"] for se in seed_evals]
            per_cond_suite[cond_name][sname] = {
                "provenance": prov,
                "s_joint_full_mean": float(np.mean(s_fulls)),
                "s_joint_full_std": float(np.std(s_fulls)),
                "per_seed_s_joint_full": s_fulls,
                "valid_n": valid_n,
                "total_n": total_n,
                "e_arith_valid_mean_pct": float(np.mean(e_arith_valid_vals)) if e_arith_valid_vals else None,
                "e_arith_uncond_100pen_mean_pct": float(np.mean(e_arith_uncond_vals)),
                "e_quant_all_mean_pct": float(np.mean([se["summary"]["e_quant_all_mean_pct"] for se in seed_evals])),
                "calc_audit_pooled": (
                    {
                        "eq_exact_3": sum(int((se["summary"].get("calc_audit") or {}).get("eq_exact_3", 0)) for se in seed_evals),
                        "eq_tol1ulp_3": sum(int((se["summary"].get("calc_audit") or {}).get("eq_tol1ulp_3", 0)) for se in seed_evals),
                        "eq_total": sum(int((se["summary"].get("calc_audit") or {}).get("eq_total", 0)) for se in seed_evals),
                        "op_exact": sum(int((se["summary"].get("calc_audit") or {}).get("op_exact", 0)) for se in seed_evals),
                        "op_total": sum(int((se["summary"].get("calc_audit") or {}).get("op_total", 0)) for se in seed_evals),
                        "write_consistent": sum(int((se["summary"].get("calc_audit") or {}).get("write_consistent", 0)) for se in seed_evals),
                        "write_total": sum(int((se["summary"].get("calc_audit") or {}).get("write_total", 0)) for se in seed_evals),
                    }
                    if use_calc else None
                ),
                "_seed_per_world": {str(se["seed"]): se["rows"] for se in seed_evals},
            }

        # Evaluate CF-80 across 3 seeds
        cf_seed_evals = []
        for seed in SEEDS:
            preds = all_preds[cond_name][str(seed)]["stress_cf80"]
            ev_cf = evaluate_bench11_cf40(preds, cf80, codec=codec, expect_calc=use_calc)
            cf_seed_evals.append({"seed": seed, "eval": ev_cf})
        overalls = [x["eval"]["overall_cf_pass_pct"] for x in cf_seed_evals]
        by_t = {}
        for ct in ("cf_grav_noisy_denom", "cf_fric_noisy_denom", "cf_stiff_wide_denom", "cf_stiff_wide_num"):
            by_t[ct] = float(np.mean([x["eval"]["by_type_pct"][ct] for x in cf_seed_evals]))
        per_cond_cf[cond_name] = {
            "provenance": prov,
            "overall_cf80_mean": float(np.mean(overalls)),
            "overall_cf80_std": float(np.std(overalls)),
            "per_seed_overall": overalls,
            "by_type_mean": by_t,
            "_seed_details": {str(x["seed"]): x["eval"]["details"] for x in cf_seed_evals},
        }

    # Base-world & CF-pair clustered paired-difference 95% CIs (conditional on 3 fixed training seeds!)
    def _suite_ci(ca: str, cb: str, sname: str, tag: str) -> dict:
        va, vb, cl = [], [], []
        for seed in SEEDS:
            pa = per_cond_suite[ca][sname]["_seed_per_world"][str(seed)]
            pb = per_cond_suite[cb][sname]["_seed_per_world"][str(seed)]
            for ra, rb in zip(pa, pb):
                assert ra["id"] == rb["id"]
                va.append(100.0 * float(ra["s_joint_full"]))
                vb.append(100.0 * float(rb["s_joint_full"]))
                cl.append(ra["id"])
        return paired_bootstrap_ci(va, vb, clusters=cl, seed=stable_seed(tag))

    def _cf_ci(ca: str, cb: str, tag: str) -> dict:
        va, vb, cl = [], [], []
        for seed in SEEDS:
            da = per_cond_cf[ca]["_seed_details"][str(seed)]
            db = per_cond_cf[cb]["_seed_details"][str(seed)]
            for ra, rb in zip(da, db):
                assert ra["pair_id"] == rb["pair_id"]
                va.append(100.0 * float(ra["passed"]))
                vb.append(100.0 * float(rb["passed"]))
                cl.append(ra["pair_id"])
        return paired_bootstrap_ci(va, vb, clusters=cl, seed=stable_seed(tag))

    cis = {
        "v05_FullDecDir_minus_v05_Opaque10_Noisy15_100": _suite_ci("FullDecimal_Direct_v05Noisy", "Opaque10_Direct_v05Noisy", "noisy15_100", "b11v6_c1"),
        "v05_FullDecDir_minus_v05_Opaque10_UnseenIrreg_100": _suite_ci("FullDecimal_Direct_v05Noisy", "Opaque10_Direct_v05Noisy", "unseen_irreg_dx_100", "b11v6_c2"),
        "v05_FullDecCalc_minus_v05_FullDecDir_Noisy15_100": _suite_ci("FullDecimal_Calc_v05Noisy", "FullDecimal_Direct_v05Noisy", "noisy15_100", "b11v6_c3"),
        "v05_FullDecCalc_minus_v05_FullDecDir_UnseenIrreg_100": _suite_ci("FullDecimal_Calc_v05Noisy", "FullDecimal_Direct_v05Noisy", "unseen_irreg_dx_100", "b11v6_c4"),
        "v05_FullDecDir_minus_v05_Opaque10_CF80": _cf_ci("FullDecimal_Direct_v05Noisy", "Opaque10_Direct_v05Noisy", "b11v6_c5"),
        "v05_FullDecCalc_minus_v05_FullDecDir_CF80": _cf_ci("FullDecimal_Calc_v05Noisy", "FullDecimal_Direct_v05Noisy", "b11v6_c6"),
    }

    # Compact per-world persistence (strip large raw strings while keeping every numeric per-world verdict)
    clean_suite_out = {}
    for c, sdict in per_cond_suite.items():
        clean_suite_out[c] = {}
        for sn, info in sdict.items():
            clean_suite_out[c][sn] = {k: v for k, v in info.items() if k != "_seed_per_world"}
            clean_suite_out[c][sn]["per_world_compact"] = {
                sd: [{"id": r["id"], "s_joint_full": bool(r["s_joint_full"]), "grammar_valid": bool(r["grammar_valid"]), "e_arith": r.get("e_arithmetic_pct")} for r in rows]
                for sd, rows in info["_seed_per_world"].items()
            }
    clean_cf_out = {c: {k: v for k, v in info.items() if k != "_seed_details"} for c, info in per_cond_cf.items()}

    out_json = {
        "benchmark": "bench11_v06_n100_cf80_zero_retrain",
        "runtime_env": env,
        "total_predictions": 12 * (300 + 160),
        "total_truncated": inf_info["total_truncated"],
        "adapter_hashes_pre": inf_info["adapter_hashes_pre"],
        "adapter_hashes_post": inf_info["adapter_hashes_post"],
        "oracle_ceilings": oracle_ceilings,
        "suite_summary": clean_suite_out,
        "cf80_summary": clean_cf_out,
        "clustered_paired_ci95": cis,
    }
    (out_dir / "bench11_v06_results.json").write_text(json.dumps(out_json, indent=2), encoding="utf-8")

    # Summary markdown
    md = [
        "# Physel-3D v0.6 — Bench 11-v2 (N=100 OOD Worlds + CF-80, 3-Seed Zero-Retrain Scale-Up)",
        f"- **Runtime**: MuJoCo `{env['mujoco_version']}` on `{env['platform']}` | Total predictions: `5,520`, Truncated: `{inf_info['total_truncated']}`.",
        "",
        "| Condition | Provenance | Clean4-100 (%) | Noisy1.5%-100 (%) | UnseenIrregDx-100 (%) | Noisy E_arith Valid (N) | Direct E_quant_all | CF-80 (%) | Wide-Stiff-Denom (20) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cond_name, _, _, _, prov in ADAPTER_SPECS:
        c_s = clean_suite_out[cond_name]
        c_f = clean_cf_out[cond_name]
        n15 = c_s["noisy15_100"]
        ea_s = f"{n15['e_arith_valid_mean_pct']:.2f}% ({n15['valid_n']}/{n15['total_n']})" if n15["e_arith_valid_mean_pct"] is not None else "N/A"
        md.append(
            f"| {cond_name} | {prov} | {c_s['clean4_elastic_100']['s_joint_full_mean']:.1f} ± {c_s['clean4_elastic_100']['s_joint_full_std']:.1f} | "
            f"**{n15['s_joint_full_mean']:.1f} ± {n15['s_joint_full_std']:.1f}** | "
            f"**{c_s['unseen_irreg_dx_100']['s_joint_full_mean']:.1f} ± {c_s['unseen_irreg_dx_100']['s_joint_full_std']:.1f}** | "
            f"{ea_s} | {n15['e_quant_all_mean_pct']:.3f}% | "
            f"**{c_f['overall_cf80_mean']:.1f} ± {c_f['overall_cf80_std']:.1f}** | {c_f['by_type_mean']['cf_stiff_wide_denom']:.1f}% |"
        )
    (out_dir / "summary_bench11_v06.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md), flush=True)
    return out_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="results_v06_scale_eval/bench11")
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--infer-only", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    if args.eval_only:
        inf_info = _load_existing_shards(out_dir)
        evaluate_all(out_dir, inf_info)
    else:
        inf_info = run_inference(out_dir, model_id=args.model_path, batch_size=args.batch_size)
        if not args.infer_only:
            evaluate_all(out_dir, inf_info)


if __name__ == "__main__":
    main()
