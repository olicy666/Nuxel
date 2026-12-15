"""Standalone Inference-Only GPU Runner & MuJoCo 4.1.0 Evaluator for Nuxel v0.6 Bench 11-v2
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
from scipy.stats import binomtest

from experiments.build_v06_bench11_12 import certify_cf_stiff_wide_denom_constant_bound
from experiments.eval_bench11 import (
    evaluate_bench11_cf40,
    evaluate_bench11_suite,
)
from experiments.run_bench10_train import _generate_predictions, _load_jsonl
from experiments.run_v06_bench4_gpu import GPUMonitor
from nuxel.bridges.mujoco_bridge import MuJoCoVerifier
from nuxel.v06_stats import paired_bootstrap_ci, runtime_metadata, sha256_file, sha256_text, stable_seed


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
    import torch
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


def _load_existing_shards(shards_dir: Path) -> dict:
    all_preds: dict[str, dict[str, dict[str, list[dict]]]] = {}
    meta_p = shards_dir / "infer_meta_bench11_v06.json"
    meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
    h_pre, h_post = dict(meta.get("adapter_hashes_pre", {})), dict(meta.get("adapter_hashes_post", {}))
    shard_hashes: dict[str, str] = {}
    tot_trunc = 0
    dynamic_total_preds = 0
    for cond_name, aroot, _codec, _use_calc, _prov in ADAPTER_SPECS:
        all_preds[cond_name] = {}
        for seed in SEEDS:
            sp = shards_dir / f"preds_{cond_name}_seed{seed}.json"
            shard_hashes[sp.name] = sha256_file(sp)
            sh = json.loads(sp.read_text(encoding="utf-8"))
            all_preds[cond_name][str(seed)] = sh["suites"]
            tot_trunc += int(sh.get("truncated_total", 0))
            dynamic_total_preds += sum(len(v) for v in sh["suites"].values())
            adir = _adapter_dir(aroot, cond_name, seed)
            if adir.exists():
                h_pre.setdefault(f"{cond_name}_s{seed}", sh.get("adapter_sha256", _adapter_weight_sha256(adir)))
                h_post[f"{cond_name}_s{seed}"] = _adapter_weight_sha256(adir)
            else:
                h_pre.setdefault(f"{cond_name}_s{seed}", sh.get("adapter_sha256", "missing_local"))
                h_post.setdefault(f"{cond_name}_s{seed}", sh.get("adapter_sha256", "missing_local"))
    return {
        "all_preds": all_preds,
        "adapter_hashes_pre": h_pre,
        "adapter_hashes_post": h_post,
        "shard_hashes": shard_hashes,
        "total_truncated": tot_trunc,
        "dynamic_total_predictions": int(dynamic_total_preds),
    }


def _expanded_bench11_overlap_audit(suites: dict[str, list[dict]], cf80: list[dict]) -> dict[str, Any]:
    """Expanded automated layered overlap audit across ALL suites & ALL fields vs v0.4/v0.5 train + ALL 7 historical v0.5 test suites (closes P1-R2-7!)."""
    tr_v04 = _load_jsonl(Path("results_v04/corpus_train.jsonl"))
    tr_v05 = _load_jsonl(Path("results_v05_arith/corpus_train_v05_noisy.jsonl"))
    old_v05_paths = sorted(Path("results_v05_arith").glob("suite_*.jsonl"))
    te_v05_old = [r for p in old_v05_paths for r in _load_jsonl(p)]

    all_new_recs = list(cf80)
    for srecs in suites.values():
        all_new_recs.extend(srecs)

    tr_all = tr_v04 + tr_v05
    tr_wh = {r["world_hash"] for r in tr_all}
    tr_pj = {sha256_text((r.get("nuxir_json") or r["physir_json"])) for r in tr_all}
    old_wh = {r["world_hash"] for r in te_v05_old}
    old_pj = {sha256_text((r.get("nuxir_json") or r["physir_json"])) for r in te_v05_old}

    new_wh = {r["world_hash"] for r in all_new_recs}
    new_pj = {sha256_text((r.get("nuxir_json") or r["physir_json"])) for r in all_new_recs}
    overlap = {
        "world_hash_vs_v04_v05_train": len(new_wh & tr_wh),
        "nuxir_sha256_vs_v04_v05_train": len(new_pj & tr_pj),
        "world_hash_vs_all7_v05_old_suites": len(new_wh & old_wh),
        "nuxir_sha256_vs_all7_v05_old_suites": len(new_pj & old_pj),
        "gravity_vs_v04_v05_train": len(
            {round(abs(float(r["meta"]["gravity_z"])), 2) for r in all_new_recs}
            & {round(abs(float(r["meta"]["gravity_z"])), 2) for r in tr_all}
        ),
        "dx_mm_vs_v04_v05_train": len(
            {round(float(o["probe_dx_mm"]), 2) for r in all_new_recs for o in r["meta"]["objects"]}
            & {round(float(o["probe_dx_mm"]), 2) for r in tr_all for o in r["meta"]["objects"]}
        ),
        "probe_normal_n_vs_v04_v05_train": len(
            {round(float(o["probe_normal_n"]), 2) for r in all_new_recs for o in r["meta"]["objects"]}
            & {round(float(o["probe_normal_n"]), 2) for r in tr_all for o in r["meta"]["objects"]}
        ),
    }
    for prop in ("mass", "friction", "stiffness", "yield_f"):
        overlap[f"raw_{prop}_vs_v04_v05_train"] = len(
            {o[prop] for r in all_new_recs for o in r["meta"]["objects"]}
            & {o[prop] for r in tr_all for o in r["meta"]["objects"]}
        )
    # Also compute exact realized serialization noise on Noisy1.5%-100 & UnseenIrregDx-100 (P1-8!)
    realized_noise = {}
    for sname in ("noisy15_100", "unseen_irreg_dx_100"):
        max_pct = 0.0
        for r in suites[sname]:
            g = abs(float(r["meta"]["gravity_z"]))
            for o, obs in zip(r["meta"]["objects"], r["obs_measurements"]):
                for clean, s_val in (
                    (o["mass"] * g, float(obs["w_str"])),
                    (o["friction"] * float(obs["probe_normal_n"]), float(obs["fb_str"])),
                    (o["stiffness"] * float(obs["probe_dx_mm"]) / 1000.0, float(obs["fc_str"])),
                ):
                    max_pct = max(max_pct, 100.0 * abs(s_val - clean) / max(abs(clean), 1e-12))
        realized_noise[sname] = round(max_pct, 6)

    return {
        "suites_covered": sorted(list(suites.keys()) + ["stress_cf80"]),
        "historical_v05_suites_checked": [p.name for p in old_v05_paths],
        "overlap_counts": overlap,
        "all_zero": all(v == 0 for v in overlap.values()),
        "realized_max_serialization_noise_pct": realized_noise,
    }


def evaluate_all(out_dir: Path, inf_info: dict, data_dir: Path | None = None) -> dict:
    src_dir = data_dir or out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    env = runtime_metadata(require_mujoco_410=True)
    verifier = MuJoCoVerifier()
    suite_files = {
        "clean4_elastic_100": src_dir / "suite_clean4_elastic_100.jsonl",
        "noisy15_100": src_dir / "suite_noisy15_100.jsonl",
        "unseen_irreg_dx_100": src_dir / "suite_unseen_irreg_dx_100.jsonl",
    }
    cf_file = src_dir / "suite_stress_cf80.jsonl"
    suites = {k: _load_jsonl(p) for k, p in suite_files.items()}
    cf80 = _load_jsonl(cf_file)
    all_preds = inf_info["all_preds"]

    # Dynamic prediction count assertion (P2-6!)
    dynamic_total_preds = sum(
        len(pred_list)
        for seed_map in all_preds.values()
        for suite_map in seed_map.values()
        for pred_list in suite_map.values()
    )
    assert dynamic_total_preds == 5520, f"Expected 5,520 Bench 11 predictions, counted {dynamic_total_preds}"

    # P1-7: Exact critical-endpoint certification of cf_stiff_wide_denom constant-per-dx bound
    cf_stiff_cert = certify_cf_stiff_wide_denom_constant_bound(cf80)
    assert cf_stiff_cert["exact_cf_criterion_opt_pct"] <= 25.0

    # P1-8: Expanded layered overlap & realized noise audit
    expanded_overlap = _expanded_bench11_overlap_audit(suites, cf80)
    assert expanded_overlap["all_zero"], f"Expanded Bench 11 overlap non-zero: {expanded_overlap['overlap_counts']}"

    # P0-G: Oracle REFERENCES (never called mathematical upper bounds!) with FULL per-failure diagnostics + overlap!
    oracle_references = {}
    raw_gt_valid_ids_by_suite: dict[str, set[str]] = {}
    from experiments.eval_bench10 import evaluate_world_against_gt
    from nuxel.world import NuxelWorld

    for sname, srecs in suites.items():
        raw_ok = 0
        raw_failures = []
        valid_ids = set()
        for r in srecs:
            re_r = dict(r)
            re_r["id"] = f"{sname}|{r['id']}|{r['world_hash']}|raw"
            w_gt = NuxelWorld.from_nuxir((r.get("nuxir_json") or r["physir_json"]), fmt="json")
            ev_raw = evaluate_world_against_gt(w_gt, gt_record=re_r, verifier=verifier, gt_rollout_cache={})
            if ev_raw["s_joint_full"]:
                raw_ok += 1
                valid_ids.add(r["id"])
            else:
                mj_diag = verifier.verify_rollout(w_gt, duration_s=0.30)
                raw_failures.append({
                    "world_id": r["id"],
                    "archetype": r["archetype"],
                    "gravity_z": r["meta"]["gravity_z"],
                    "full_scene_geom_ok": bool(ev_raw.get("full_scene_geom_ok")),
                    "acc_material_5pct": bool(ev_raw.get("acc_material_5pct")),
                    "mujoco_stable": bool(ev_raw.get("mujoco_stable")),
                    "s_joint_dyn": bool(ev_raw.get("s_joint_dyn")),
                    "s_joint_full": bool(ev_raw.get("s_joint_full")),
                    "mujoco_passed": bool(mj_diag["passed"]),
                    "mujoco_rest_stable": bool(mj_diag.get("rest_stable")),
                    "mujoco_max_contact_force_n": float(mj_diag.get("max_contact_force_n", 0.0)),
                    "mujoco_crush_events": list(mj_diag.get("crush_events", [])),
                    "mujoco_crush_details": list(mj_diag.get("crush_details", [])),
                    "mujoco_max_final_speed_mps": float(mj_diag.get("max_final_speed_mps", 0.0)),
                    "mujoco_max_final_ang_speed_radps": float(mj_diag.get("max_final_ang_speed_radps", 0.0)),
                    "mujoco_max_penetration_m": float(mj_diag.get("max_penetration_m", 0.0)),
                    "mujoco_diagnostics": mj_diag.get("diagnostics_text"),
                    "eval_detail": {k: v for k, v in ev_raw.items() if isinstance(v, (bool, int, float, str, type(None)))},
                })
        raw_gt_valid_ids_by_suite[sname] = valid_ids

        o_preds = [{"id": r["id"], "archetype": r["archetype"], "prediction": r["obs_oracle_full_decimal"]} for r in srecs]
        ev_o = evaluate_bench11_suite(o_preds, srecs, codec="full_decimal", suite_name=sname, verifier=verifier, expect_calc=False)
        rec_lookup = {r["id"]: r for r in srecs}
        oracle_failures = [
            {
                "world_id": row["id"],
                "archetype": row.get("archetype") or rec_lookup[row["id"]]["archetype"],
                "grammar_valid": bool(row.get("grammar_valid")),
                "gravity_ok": bool(row.get("gravity_ok")),
                "table_geom_ok": bool(row.get("table_geom_ok")),
                "csg_geometry_ok": bool(row.get("csg_geometry_ok")),
                "full_scene_geom_ok": bool(row.get("full_scene_geom_ok")),
                "acc_material_5pct": bool(row.get("acc_material_5pct")),
                "mujoco_stable": bool(row.get("mujoco_stable")),
                "gt_controlled_rollout_ok": bool(row.get("gt_controlled_rollout_ok")),
                "s_joint_dyn": bool(row.get("s_joint_dyn")),
                "s_joint_full": bool(row.get("s_joint_full")),
                "mujoco_diag": row.get("mujoco_diag"),
                "pos_err_mm": row.get("pos_err_mm"),
                "size_err_mm": row.get("size_err_mm"),
                "table_world_ext_err_mm": row.get("table_world_ext_err_mm"),
                "mass_rel_err_pct": row.get("mass_rel_err_pct"),
                "friction_rel_err_pct": row.get("friction_rel_err_pct"),
                "stiffness_rel_err_pct": row.get("stiffness_rel_err_pct"),
                "yield_rel_err_pct": row.get("yield_rel_err_pct"),
                "e_arithmetic_pct": row.get("e_arithmetic_pct"),
                "e_quant_all_pct": row.get("e_quant_all_pct"),
                "eval_detail": {k: v for k, v in row.items() if isinstance(v, (bool, int, float, str, type(None)))},
            }
            for row in ev_o["rows"] if not row["s_joint_full"]
        ]
        raw_fail_ids = {f["world_id"] for f in raw_failures}
        orc_fail_ids = {f["world_id"] for f in oracle_failures}
        oracle_references[sname] = {
            "raw_nuxir_gt_pass_n": raw_ok,
            "raw_nuxir_gt_pct": float(100.0 * raw_ok / len(srecs)),
            "raw_gt_failures": raw_failures,
            "decimal_quotient_oracle_s_joint_full_pct": ev_o["summary"]["s_joint_full_pct"],
            "decimal_quotient_oracle_codec_opt_pct": ev_o["summary"]["codec_optimal_exact_pct"],
            "decimal_quotient_oracle_mat5_pct": ev_o["summary"]["acc_material_5pct"],
            "decimal_quotient_oracle_failures": oracle_failures,
            "raw_gt_and_oracle_failure_overlap_ids": sorted(raw_fail_ids & orc_fail_ids),
            "note": "Decimal Quotient Oracle is a fixed deterministic reference baseline, not a mathematical upper bound over all valid model outputs.",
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

    # P0-G: Sensitivity analysis on Raw-GT-valid subset (e.g., 99/100 on UnseenIrregDx-100, reusing existing raw preds!)
    raw_gt_valid_sensitivity: dict[str, dict[str, Any]] = {}
    for sname in suites:
        v_ids = raw_gt_valid_ids_by_suite[sname]
        if len(v_ids) < len(suites[sname]):
            raw_gt_valid_sensitivity[sname] = {"n_valid_worlds": len(v_ids), "conditions": {}}
            for cond_name, _, _, _, _ in ADAPTER_SPECS:
                per_sd = []
                for sd in SEEDS:
                    rows_sd = [r for r in per_cond_suite[cond_name][sname]["_seed_per_world"][str(sd)] if r["id"] in v_ids]
                    per_sd.append(float(100.0 * np.mean([bool(r["s_joint_full"]) for r in rows_sd])))
                raw_gt_valid_sensitivity[sname]["conditions"][cond_name] = {
                    "s_joint_full_mean": float(np.mean(per_sd)),
                    "s_joint_full_std": float(np.std(per_sd)),
                    "per_seed": per_sd,
                }

    # P1-7: Exploratory world-level exact sign test for Calc vs Direct on UnseenIrregDx & Noisy1.5%
    calc_vs_dir_sign_tests = {}
    for sname in ("noisy15_100", "unseen_irreg_dx_100"):
        w_diffs = []
        ids_order = [r["id"] for r in suites[sname]]
        for wid in ids_order:
            dc = np.mean([
                float(next(r for r in per_cond_suite["FullDecimal_Calc_v05Noisy"][sname]["_seed_per_world"][str(sd)] if r["id"] == wid)["s_joint_full"])
                - float(next(r for r in per_cond_suite["FullDecimal_Direct_v05Noisy"][sname]["_seed_per_world"][str(sd)] if r["id"] == wid)["s_joint_full"])
                for sd in SEEDS
            ])
            w_diffs.append(float(dc))
        n_pos = sum(1 for d in w_diffs if d > 1e-12)
        n_neg = sum(1 for d in w_diffs if d < -1e-12)
        n_nz = n_pos + n_neg
        p_sign = 1.0 if n_nz == 0 else float(binomtest(min(n_pos, n_neg), n_nz, 0.5, alternative="two-sided").pvalue)
        calc_vs_dir_sign_tests[sname] = {
            "n_worlds": len(w_diffs),
            "n_calc_better_worlds": n_pos,
            "n_direct_better_worlds": n_neg,
            "n_tied_worlds": len(w_diffs) - n_nz,
            "two_sided_exact_sign_p": p_sign,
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
        "benchmark": "bench11_v06_1_n100_cf80_zero_retrain",
        "protocol_version": "v0.6.1",
        "runtime_env": env,
        "provenance": {
            "source_shards_dir": str(src_dir),
            "dataset_sha256": {k: sha256_file(p) for k, p in list(suite_files.items()) + [("stress_cf80", cf_file)]},
            "shard_sha256": inf_info.get("shard_hashes", {}),
            "code_sha256": sha256_file(Path("experiments/run_v06_bench11_eval_gpu.py")),
        },
        "total_predictions": int(dynamic_total_preds),
        "total_truncated": inf_info["total_truncated"],
        "adapter_hashes_pre": inf_info["adapter_hashes_pre"],
        "adapter_hashes_post": inf_info["adapter_hashes_post"],
        "cf_stiff_wide_denom_constant_bound_cert": cf_stiff_cert,
        "expanded_layered_overlap_audit": expanded_overlap,
        "oracle_references": oracle_references,
        "raw_gt_valid_subset_sensitivity": raw_gt_valid_sensitivity,
        "calc_vs_direct_world_sign_tests": calc_vs_dir_sign_tests,
        "suite_summary": clean_suite_out,
        "cf80_summary": clean_cf_out,
        "clustered_paired_ci95": cis,
    }
    (out_dir / "bench11_v06_1_results.json").write_text(json.dumps(out_json, indent=2), encoding="utf-8")

    # Summary markdown
    md = [
        "# Nuxel v0.6.1 — Bench 11-v2 (N=100 OOD Worlds + CF-80, 3-Seed Zero-Retrain Audited)",
        f"- **Runtime**: MuJoCo `{env['mujoco_version']}` on `{env['platform']}` | Total predictions (dynamic count): `{dynamic_total_preds:,}`, Truncated: `{inf_info['total_truncated']}`.",
        f"- **Realized Max Serialization Noise**: Noisy1.5%-100=`{expanded_overlap['realized_max_serialization_noise_pct']['noisy15_100']:.4f}%`, UnseenIrregDx-100=`{expanded_overlap['realized_max_serialization_noise_pct']['unseen_irreg_dx_100']:.4f}%`.",
        f"- **CF Stiff-Wide-Denom Exact Constant-per-dx Bound (20 pairs)**: `{cf_stiff_cert['exact_cf_criterion_opt_n']}/{cf_stiff_cert['n_pairs']} = {cf_stiff_cert['exact_cf_criterion_opt_pct']:.1f}%`.",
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
    (out_dir / "summary_bench11_v06_1.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md), flush=True)
    return out_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="results_v06_1_scale_eval/bench11")
    parser.add_argument("--shards-dir", default="", help="Optional existing shard/data directory to reuse without GPU re-inference")
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--infer-only", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    shards_dir = Path(args.shards_dir) if args.shards_dir else out_dir
    if args.eval_only:
        inf_info = _load_existing_shards(shards_dir)
        evaluate_all(out_dir, inf_info, data_dir=shards_dir)
    else:
        inf_info = run_inference(out_dir, model_id=args.model_path, batch_size=args.batch_size)
        if not args.infer_only:
            evaluate_all(out_dir, inf_info, data_dir=out_dir)


if __name__ == "__main__":
    main()
