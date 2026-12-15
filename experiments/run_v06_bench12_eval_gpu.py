"""Standalone Inference-Only GPU Runner & MuJoCo 4.1.0 Evaluator for Physel-3D v0.6 Bench 12-v2
(N=100 Stratified OOD Worlds + Balanced 10/10 Vis-CF-60 + Option B Grounding = 4,188 predictions).
ZERO training code; strictly read-only adapter loading with pre/post SHA-256 verification and single-GPU monitoring."""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

from experiments.eval_bench11 import type_safe_clustered_paired_diff_ci
from experiments.eval_bench12 import (
    evaluate_mm_world_row,
    hollow_f1_clustered_paired_diff_ci,
    summarize_mm_rows,
)
from experiments.run_bench12_mm import MM_CONDITIONS, _generate_mm_predictions, _load_jsonl
from experiments.run_v06_bench4_gpu import GPUMonitor
from physel3d.bridges.mujoco_bridge import MuJoCoVerifier
from physel3d.tokenizer import decode_world_codec
from physel3d.v05_multimodal import extract_hollow_wall_m
from physel3d.v06_stats import paired_bootstrap_ci, runtime_metadata, sha256_file, stable_seed
from physel3d.world import PhyselWorld


SEEDS = (42, 123, 2026)
DEFAULT_MODEL_PATH = "/media/hznu-303/sde/xfy/.cache/huggingface/hub/models--Qwen--Qwen3-VL-4B-Instruct/snapshots/ebb281ec70b05090aa6165b016eac8ec08e71b17"


def _adapter_sha(adir: Path) -> str:
    sf = adir / "adapter_model.safetensors"
    return sha256_file(sf if sf.exists() else (adir / "adapter_model.bin"))


def run_inference(out_dir: Path, model_id: str = DEFAULT_MODEL_PATH, batch_size: int = 8) -> dict:
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    te100 = _load_jsonl(out_dir / "mm_test_100.jsonl")
    vcf60 = _load_jsonl(out_dir / "mm_visual_cf60.jsonl")
    gnd_shuf = _load_jsonl(out_dir / "mm_gnd_rgb_shuffle_100.jsonl")
    gnd_cperm = _load_jsonl(out_dir / "mm_gnd_color_perm_48.jsonl")
    gnd_bswap = _load_jsonl(out_dir / "mm_gnd_binding_swap_48.jsonl")

    mon = GPUMonitor(out_dir / "logs" / "gpu_monitor_bench12_v06.log", interval_s=15.0)
    mon.start()
    h_pre_map, h_post_map = {}, {}
    all_preds: dict[str, dict[str, dict[str, list[dict]]]] = {}
    total_trunc = 0

    try:
        processor = AutoProcessor.from_pretrained(model_id, local_files_only=True)
        processor.tokenizer.padding_side = "left"
        if processor.tokenizer.pad_token_id is None:
            processor.tokenizer.pad_token_id = processor.tokenizer.eos_token_id

        for cond_name, (codec, view_mode, eval_gnd) in MM_CONDITIONS.items():
            all_preds[cond_name] = {}
            for seed in SEEDS:
                adir = Path("results_v05_mm/adapters") / f"{cond_name}_seed{seed}"
                assert adir.exists(), f"Missing saved MM adapter: {adir}"
                hp = _adapter_sha(adir)
                h_pre_map[f"{cond_name}_s{seed}"] = hp

                shard_p = out_dir / f"preds_{cond_name}_seed{seed}.json"
                if shard_p.exists():
                    print(f"[Reuse shard] {shard_p.name}", flush=True)
                    sh = json.loads(shard_p.read_text(encoding="utf-8"))
                    all_preds[cond_name][str(seed)] = sh["suites"]
                    total_trunc += int(sh.get("truncated_total", 0))
                    h_post_map[f"{cond_name}_s{seed}"] = _adapter_sha(adir)
                    continue

                t0 = time.perf_counter()
                print(f">>> Inference-only MM loading {adir} (view={view_mode})...", flush=True)
                base_m = Qwen3VLForConditionalGeneration.from_pretrained(
                    model_id, torch_dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True
                )
                model = PeftModel.from_pretrained(base_m, str(adir), is_trainable=False)
                model.eval()
                suites_out = {}
                s_trunc = 0
                with torch.inference_mode():
                    # Primary OOD MM-Hard-100 & Balanced Vis-CF-60 for ALL 5 conditions
                    for sname, recs, pkey in (
                        ("mm_hard_100", te100, "prompt_mm_hard"),
                        ("vis_cf60", vcf60, "prompt_mm_si"),
                    ):
                        gen = _generate_mm_predictions(
                            model, processor, recs, codec=codec, prompt_key=pkey, view_mode=view_mode,
                            device="cuda:0", max_new_tokens=640, batch_size=batch_size,
                        )
                        suites_out[sname] = gen["predictions"]
                        s_trunc += int(gen["truncation_count"])

                    # Option B (P0-14): MM_FullDecimal also evaluates MM-SI-100 + 3 enlarged grounding interventions!
                    if eval_gnd:
                        for sname, recs, pkey in (
                            ("mm_si_100", te100, "prompt_mm_si"),
                            ("gnd_rgb_shuffle_100", gnd_shuf, "prompt_mm_si"),
                            ("gnd_color_perm_48", gnd_cperm, "prompt_mm_si"),
                            ("gnd_binding_swap_48", gnd_bswap, "prompt_mm_si"),
                        ):
                            gen = _generate_mm_predictions(
                                model, processor, recs, codec=codec, prompt_key=pkey, view_mode=view_mode,
                                device="cuda:0", max_new_tokens=640, batch_size=batch_size,
                            )
                            suites_out[sname] = gen["predictions"]
                            s_trunc += int(gen["truncation_count"])

                total_trunc += s_trunc
                del model, base_m
                gc.collect()
                torch.cuda.empty_cache()

                h_after = _adapter_sha(adir)
                assert hp == h_after, f"Adapter mutated: {adir}"
                h_post_map[f"{cond_name}_s{seed}"] = h_after
                sh_data = {
                    "condition": cond_name, "seed": seed, "adapter_dir": str(adir),
                    "adapter_sha256": hp, "truncated_total": s_trunc,
                    "elapsed_s": round(time.perf_counter() - t0, 1),
                    "suites": suites_out,
                }
                shard_p.write_text(json.dumps(sh_data), encoding="utf-8")
                all_preds[cond_name][str(seed)] = suites_out
                print(f"    Done {cond_name} s{seed} in {sh_data['elapsed_s']}s | trunc={s_trunc}", flush=True)
    finally:
        mon.stop()

    out_meta = {"h_pre": h_pre_map, "h_post": h_post_map, "total_truncated": total_trunc}
    (out_dir / "infer_meta_bench12_v06.json").write_text(json.dumps(out_meta, indent=2), encoding="utf-8")
    return {"all_preds": all_preds, **out_meta}


def _load_existing_shards(out_dir: Path) -> dict:
    all_preds: dict[str, dict[str, dict[str, list[dict]]]] = {}
    meta_p = out_dir / "infer_meta_bench12_v06.json"
    meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
    h_pre, h_post = dict(meta.get("h_pre", {})), dict(meta.get("h_post", {}))
    tot_trunc = 0
    for cond_name in MM_CONDITIONS:
        all_preds[cond_name] = {}
        for seed in SEEDS:
            sh = json.loads((out_dir / f"preds_{cond_name}_seed{seed}.json").read_text(encoding="utf-8"))
            all_preds[cond_name][str(seed)] = sh["suites"]
            tot_trunc += int(sh.get("truncated_total", 0))
            adir = Path("results_v05_mm/adapters") / f"{cond_name}_seed{seed}"
            h_pre.setdefault(f"{cond_name}_s{seed}", sh.get("adapter_sha256", _adapter_sha(adir)))
            h_post.setdefault(f"{cond_name}_s{seed}", _adapter_sha(adir))
    return {"all_preds": all_preds, "h_pre": h_pre, "h_post": h_post, "total_truncated": tot_trunc}


def _eval_mm_suite_v06(
    preds: list[dict],
    records: list[dict],
    codec: str,
    verifier: MuJoCoVerifier,
    gt_cache: dict,
    mj_ver: str,
) -> dict[str, Any]:
    rec_map = {r["id"]: r for r in records}
    rows = [
        evaluate_mm_world_row(p["prediction"], rec_map[p["id"]], codec, verifier, gt_cache, mj_ver)
        for p in preds
    ]
    return {"summary": summarize_mm_rows(rows), "rows": rows}


def _eval_balanced_vcf60(preds: list[dict], vcf_recs: list[dict], codec: str) -> dict:
    """Role-based evaluator for Balanced 10/10 Vis-CF-60 with BOTH strict abs+diff & legacy wall criteria (P0-15)."""
    pmap = {p["id"]: p["prediction"] for p in preds}
    pairs: dict[str, dict[str, dict]] = {}
    for r in vcf_recs:
        pairs.setdefault(r["cf_pair_id"], {})[r["cf_role"]] = r

    by_type = {t: [] for t in ("vis_cf_hollow_vs_solid", "vis_cf_stacked_vs_side", "vis_cf_thin_vs_thick_wall")}
    wall_legacy_passes = []
    details = []

    for pid, rdict in sorted(pairs.items()):
        any_r = next(iter(rdict.values()))
        ct = any_r["cf_type"]
        passed = False
        legacy_ok = None
        if ct == "vis_cf_hollow_vs_solid":
            r_hol, r_sol = rdict["hollow"], rdict["solid"]
            try:
                wh = decode_world_codec(pmap[r_hol["id"]], codec=codec, strict=True)
                ws = decode_world_codec(pmap[r_sol["id"]], codec=codec, strict=True)
                dh = [b for b in wh.bodies if b.regime != "fixed"]
                ds = [b for b in ws.bodies if b.regime != "fixed"]
                if len(dh) == 1 and len(ds) == 1:
                    hol_has = any(p.sign < 0 for p in dh[0].physels)
                    sol_has = any(p.sign < 0 for p in ds[0].physels)
                    ph = next((p for p in dh[0].physels if p.sign >= 0), dh[0].physels[0])
                    ps = next((p for p in ds[0].physels if p.sign >= 0), ds[0].physels[0])
                    passed = bool(hol_has and (not sol_has) and float(np.linalg.norm(ph.pos - ps.pos)) < 0.025)
            except Exception:
                passed = False
        elif ct == "vis_cf_stacked_vs_side":
            r_st, r_sd = rdict["stacked"], rdict["side"]
            try:
                wst = decode_world_codec(pmap[r_st["id"]], codec=codec, strict=True)
                wsd = decode_world_codec(pmap[r_sd["id"]], codec=codec, strict=True)
                dst = [b for b in wst.bodies if b.regime != "fixed"]
                dsd = [b for b in wsd.bodies if b.regime != "fixed"]
                if len(dst) == 2 and len(dsd) == 2:
                    pa0, pa1 = dst[0].com_world(), dst[1].com_world()
                    pb0, pb1 = dsd[0].com_world(), dsd[1].com_world()
                    a_xy, a_dz = float(np.linalg.norm(pa0[:2] - pa1[:2])), abs(float(pa0[2] - pa1[2]))
                    b_xy, b_dz = float(np.linalg.norm(pb0[:2] - pb1[:2])), abs(float(pb0[2] - pb1[2]))
                    passed = bool(a_xy < 0.035 and a_dz > 0.040 and b_xy > 0.120 and b_dz < 0.035)
            except Exception:
                passed = False
        else:
            r_th, r_tk = rdict["thin"], rdict["thick"]
            gt_th_mm = float(r_th["meta"]["objects"][0]["wall"]) * 1000.0
            gt_tk_mm = float(r_tk["meta"]["objects"][0]["wall"]) * 1000.0
            try:
                wth = decode_world_codec(pmap[r_th["id"]], codec=codec, strict=True)
                wtk = decode_world_codec(pmap[r_tk["id"]], codec=codec, strict=True)
                dth = [b for b in wth.bodies if b.regime != "fixed"]
                dtk = [b for b in wtk.bodies if b.regime != "fixed"]
                if len(dth) == 1 and len(dtk) == 1:
                    m_th = extract_hollow_wall_m(dth[0])
                    m_tk = extract_hollow_wall_m(dtk[0])
                    if m_th is not None and m_tk is not None:
                        p_th_mm, p_tk_mm = 1000.0 * m_th, 1000.0 * m_tk
                        dw_pr, dw_gt = p_tk_mm - p_th_mm, gt_tk_mm - gt_th_mm
                        # Legacy difference-only metric (eval_bench12.py criterion: dw_pr > 0 and |dw_pr - dw_gt| < 3mm)
                        legacy_ok = bool(dw_pr > 0.0 and abs(dw_pr - dw_gt) < 3.0)
                        # Strict P0-15 absolute + difference wall metric (<3mm on both arms AND diff!)
                        passed = bool(
                            dw_pr > 0.0
                            and abs(p_th_mm - gt_th_mm) < 3.0
                            and abs(p_tk_mm - gt_tk_mm) < 3.0
                            and abs(dw_pr - dw_gt) < 3.0
                        )
                    else:
                        legacy_ok = False
                        passed = False
                else:
                    legacy_ok = False
                    passed = False
            except Exception:
                legacy_ok = False
                passed = False
            wall_legacy_passes.append(bool(legacy_ok))
        by_type[ct].append(bool(passed))
        details.append({"pair_id": pid, "cf_type": ct, "passed": bool(passed), "wall_legacy_passed": legacy_ok})

    all_p = [d["passed"] for d in details]
    return {
        "n_pairs": len(all_p),
        "overall_strict_pct": float(100.0 * np.mean(all_p)),
        "by_type_strict_pct": {k: float(100.0 * np.mean(v)) for k, v in by_type.items()},
        "wall_legacy_diff_only_pct": float(100.0 * np.mean(wall_legacy_passes)) if wall_legacy_passes else 0.0,
        "details": details,
    }


def _eval_v06_grounding_interventions(
    orig_si_preds: list[dict],
    shuf_preds: list[dict],
    cperm_preds: list[dict],
    bswap_preds: list[dict],
    shuf_recs: list[dict],
    cperm_recs: list[dict],
    bswap_recs: list[dict],
    codec: str,
) -> dict[str, Any]:
    """Self-contained v0.6 grounding evaluator matching exact build_v06_bench11_12.py keys + count strata + no-swap baseline."""
    out: dict[str, Any] = {}
    orig_pmap = {p["id"]: p["prediction"] for p in orig_si_preds}

    # 1. RGB-Shuffle-100 (overall + matched-count vs mismatched-count strata!)
    shuf_pmap = {p["id"]: p["prediction"] for p in shuf_preds}
    closer_all = count_match = strict_25 = valid_n = 0
    m_ok = m_tot = mm_ok = mm_tot = 0
    for r in shuf_recs:
        is_m = bool(r["count_matched_stratum"])
        if is_m:
            m_tot += 1
        else:
            mm_tot += 1
        try:
            pw = decode_world_codec(shuf_pmap[r["id"]], codec=codec, strict=True)
        except Exception:
            continue
        w_img = PhyselWorld.from_physir(r["image_gt_physir"], fmt="json")
        w_txt = PhyselWorld.from_physir(r["text_gt_physir"], fmt="json")
        p_dyn = [b for b in pw.bodies if b.regime != "fixed"]
        i_dyn = [b for b in w_img.bodies if b.regime != "fixed"]
        t_dyn = [b for b in w_txt.bodies if b.regime != "fixed"]
        if not p_dyn:
            continue
        valid_n += 1
        p_c = np.mean([b.com_world() for b in p_dyn], axis=0)
        i_c = np.mean([b.com_world() for b in i_dyn], axis=0)
        t_c = np.mean([b.com_world() for b in t_dyn], axis=0)
        if float(np.linalg.norm(p_c - i_c)) < float(np.linalg.norm(p_c - t_c)):
            closer_all += 1
            if is_m:
                m_ok += 1
            else:
                mm_ok += 1
        if len(p_dyn) == len(i_dyn):
            count_match += 1
            cost = np.array([[np.linalg.norm(a.com_world() - b.com_world()) for b in i_dyn] for a in p_dyn])
            ri, ci = linear_sum_assignment(cost)
            if all(cost[i, j] < 0.025 for i, j in zip(ri, ci)):
                strict_25 += 1
    tot_s = max(len(shuf_recs), 1)
    out.update({
        "rgb_shuffle_valid_n": int(valid_n),
        "rgb_shuffle_total_n": int(len(shuf_recs)),
        "rgb_shuffle_valid_tracks_image_pct": round(100.0 * closer_all / max(valid_n, 1), 2),
        "rgb_shuffle_unconditional_tracks_image_pct": round(100.0 * closer_all / tot_s, 2),
        "rgb_shuffle_count_match_pct": round(100.0 * count_match / tot_s, 2),
        "rgb_shuffle_strict_25mm_pct": round(100.0 * strict_25 / tot_s, 2),
        "rgb_shuffle_matched_count_tracks_pct": round(100.0 * m_ok / max(m_tot, 1), 2),
        "rgb_shuffle_mismatched_count_tracks_pct": round(100.0 * mm_ok / max(mm_tot, 1), 2),
    })

    # 2. Color-Perm-48 (geometry invariance when object colors are permuted while keeping physics tags synced)
    cperm_pmap = {p["id"]: p["prediction"] for p in cperm_preds}
    pos_diffs, hollow_same, exact_same = [], 0, 0
    for r in cperm_recs:
        oid = r["source_id"]
        if cperm_pmap[r["id"]].strip() == orig_pmap[oid].strip():
            exact_same += 1
        try:
            wp = decode_world_codec(cperm_pmap[r["id"]], codec=codec, strict=True)
            wo = decode_world_codec(orig_pmap[oid], codec=codec, strict=True)
        except Exception:
            continue
        dp = [b for b in wp.bodies if b.regime != "fixed"]
        do = [b for b in wo.bodies if b.regime != "fixed"]
        if len(dp) != len(do):
            continue
        cost = np.array([[np.linalg.norm(a.com_world() - b.com_world()) for b in do] for a in dp])
        ri, ci = linear_sum_assignment(cost)
        pos_diffs.append(float(np.mean([cost[i, j] for i, j in zip(ri, ci)]) * 1000.0))
        if all(any(p.sign < 0 for p in dp[i].physels) == any(p.sign < 0 for p in do[j].physels) for i, j in zip(ri, ci)):
            hollow_same += 1
    out.update({
        "color_perm_pos_drift_mm": round(float(np.mean(pos_diffs)), 2) if pos_diffs else None,
        "color_perm_hollow_invariant_pct": round(100.0 * hollow_same / max(len(cperm_recs), 1), 2),
        "color_perm_exact_str_same_n": int(exact_same),
        "color_perm_total_n": int(len(cperm_recs)),
    })

    # 3. Binding-Swap-48 + Explicit No-Swap Baseline (P0-15)
    def _score_bswap(pred_lookup: dict[str, str]) -> tuple[int, int]:
        ok_n = strict_n = 0
        for r in bswap_recs:
            try:
                pw = decode_world_codec(pred_lookup[r["id"]], codec=codec, strict=True)
            except Exception:
                continue
            gt_w = PhyselWorld.from_physir(r["swapped_gt_physir"], fmt="json")
            pd = [b for b in pw.bodies if b.regime != "fixed"]
            gd = [b for b in gt_w.bodies if b.regime != "fixed"]
            if len(pd) != 2 or len(gd) != 2:
                continue
            cost = np.array([[np.linalg.norm(a.com_world() - b.com_world()) for b in pd] for a in gd])
            ri, ci = linear_sum_assignment(cost)
            ok = ok_strict = True
            for i, j in zip(ri, ci):
                if cost[i, j] > 0.030:
                    ok = ok_strict = False
                gp0 = next(p for p in gd[i].physels if p.sign >= 0)
                pp0 = next(p for p in pd[j].physels if p.sign >= 0)
                gm, pm = float(gd[i].total_mass_belief().mean), float(pd[j].total_mass_belief().mean)
                if abs(pm - gm) / max(gm, 1e-6) > 0.08:
                    ok = False
                if pd[j].regime != gd[i].regime:
                    ok_strict = False
                for pv, gv in (
                    (pm, gm),
                    (float(pp0.belief.friction.mean), float(gp0.belief.friction.mean)),
                    (float(pp0.belief.stiffness_npm.mean), float(gp0.belief.stiffness_npm.mean)),
                    (float(pp0.belief.yield_force_n.mean), float(gp0.belief.yield_force_n.mean)),
                ):
                    if abs(pv - gv) / max(gv, 1e-6) >= 0.05:
                        ok_strict = False
            ok_n += int(ok)
            strict_n += int(ok_strict)
        return ok_n, strict_n

    bswap_pmap = {p["id"]: p["prediction"] for p in bswap_preds}
    sw_ok, sw_strict = _score_bswap(bswap_pmap)
    noswap_lookup = {r["id"]: orig_pmap[r["source_id"]] for r in bswap_recs}
    ns_ok, ns_strict = _score_bswap(noswap_lookup)
    tot_b = max(len(bswap_recs), 1)
    out.update({
        "binding_swap_ok_n": int(sw_ok),
        "binding_swap_strict_all4_n": int(sw_strict),
        "binding_swap_total_n": int(len(bswap_recs)),
        "binding_swap_correct_pct": round(100.0 * sw_ok / tot_b, 2),
        "binding_swap_strict_all4_pct": round(100.0 * sw_strict / tot_b, 2),
        "binding_swap_noswap_baseline_correct_pct": round(100.0 * ns_ok / tot_b, 2),
        "binding_swap_noswap_baseline_strict_all4_pct": round(100.0 * ns_strict / tot_b, 2),
    })
    return out


def evaluate_all(out_dir: Path, inf_info: dict) -> dict:
    env = runtime_metadata(require_mujoco_410=True)
    mj_ver = env["mujoco_version"]
    verifier = MuJoCoVerifier()
    te100 = _load_jsonl(out_dir / "mm_test_100.jsonl")
    vcf60 = _load_jsonl(out_dir / "mm_visual_cf60.jsonl")
    gnd_shuf = _load_jsonl(out_dir / "mm_gnd_rgb_shuffle_100.jsonl")
    gnd_cperm = _load_jsonl(out_dir / "mm_gnd_color_perm_48.jsonl")
    gnd_bswap = _load_jsonl(out_dir / "mm_gnd_binding_swap_48.jsonl")
    all_preds = inf_info["all_preds"]

    fams_all = sorted({r["archetype"] for r in te100})

    def _family_macro(rows: list[dict], key: str) -> float:
        by_f: dict[str, list[float]] = {}
        for row in rows:
            by_f.setdefault(row["archetype"], []).append(float(row[key]))
        return float(100.0 * np.mean([np.mean(by_f[f]) for f in fams_all if f in by_f]))

    cond_hard: dict[str, Any] = {}
    cond_vcf: dict[str, Any] = {}
    mm_si_full = {}
    gnd_seeds = []
    gt_cache: dict = {}

    for cond_name, (codec, _vm, eval_gnd) in MM_CONDITIONS.items():
        seed_evs = []
        vcf_evs = []
        for seed in SEEDS:
            ev = _eval_mm_suite_v06(
                all_preds[cond_name][str(seed)]["mm_hard_100"], te100, codec, verifier, gt_cache, mj_ver
            )
            seed_evs.append({"seed": seed, "summary": ev["summary"], "rows": ev["rows"]})
            vcf_evs.append({"seed": seed, "eval": _eval_balanced_vcf60(all_preds[cond_name][str(seed)]["vis_cf60"], vcf60, codec=codec)})

            if eval_gnd:
                ev_si = _eval_mm_suite_v06(
                    all_preds[cond_name][str(seed)]["mm_si_100"], te100, codec, verifier, gt_cache, mj_ver
                )
                mm_si_full[str(seed)] = ev_si["summary"]
                gnd_e = _eval_v06_grounding_interventions(
                    orig_si_preds=all_preds[cond_name][str(seed)]["mm_si_100"],
                    shuf_preds=all_preds[cond_name][str(seed)]["gnd_rgb_shuffle_100"],
                    cperm_preds=all_preds[cond_name][str(seed)]["gnd_color_perm_48"],
                    bswap_preds=all_preds[cond_name][str(seed)]["gnd_binding_swap_48"],
                    shuf_recs=gnd_shuf, cperm_recs=gnd_cperm, bswap_recs=gnd_bswap, codec=codec,
                )
                gnd_seeds.append({"seed": seed, **gnd_e})

        s_dyn = [x["summary"]["s_joint_dyn_vis_pct"] for x in seed_evs]
        s_full = [x["summary"]["s_joint_full_vis_pct"] for x in seed_evs]
        s_strict = [x["summary"]["s_joint_full_strict_pct"] for x in seed_evs]
        s_macro_full = [_family_macro(x["rows"], "s_joint_full_vis") for x in seed_evs]
        pos_vals = [x["summary"]["pos_mae_mm"] for x in seed_evs if x["summary"]["pos_mae_mm"] is not None]
        ext_vals = [x["summary"]["ext_mae_mm"] for x in seed_evs if x["summary"]["ext_mae_mm"] is not None]
        cond_hard[cond_name] = {
            "invalid_parse_pct": float(np.mean([x["summary"]["invalid_parse_pct"] for x in seed_evs])),
            "unmatched_object_pct": float(np.mean([x["summary"]["unmatched_object_pct"] for x in seed_evs])),
            "pos_mae_mm": float(np.mean(pos_vals)) if pos_vals else None,
            "ext_mae_mm": float(np.mean(ext_vals)) if ext_vals else None,
            "hollow_f1_mean_seed_pct": float(np.mean([x["summary"]["hollow_f1_pct"] for x in seed_evs])),
            "mat5_pct": float(np.mean([x["summary"]["acc_material_5pct"] for x in seed_evs])),
            "mujoco_stable_pct": float(np.mean([x["summary"]["mujoco_stable_pct"] for x in seed_evs])),
            "s_joint_dyn_vis_mean": float(np.mean(s_dyn)),
            "s_joint_dyn_vis_std": float(np.std(s_dyn)),
            "s_joint_full_vis_mean": float(np.mean(s_full)),
            "s_joint_full_vis_std": float(np.std(s_full)),
            "s_joint_full_vis_family_macro_mean": float(np.mean(s_macro_full)),
            "s_joint_full_strict_mean": float(np.mean(s_strict)),
            "s_joint_full_strict_std": float(np.std(s_strict)),
            "per_seed_s_joint_full_vis": s_full,
            "_seed_rows": {x["seed"]: x["rows"] for x in seed_evs},
        }
        vo = [x["eval"]["overall_strict_pct"] for x in vcf_evs]
        cond_vcf[cond_name] = {
            "overall_strict_mean": float(np.mean(vo)),
            "overall_strict_std": float(np.std(vo)),
            "by_type_strict_mean": {
                ct: float(np.mean([x["eval"]["by_type_strict_pct"][ct] for x in vcf_evs]))
                for ct in ("vis_cf_hollow_vs_solid", "vis_cf_stacked_vs_side", "vis_cf_thin_vs_thick_wall")
            },
            "wall_legacy_diff_only_mean": float(np.mean([x["eval"]["wall_legacy_diff_only_pct"] for x in vcf_evs])),
            "_seed_details": {str(x["seed"]): x["eval"]["details"] for x in vcf_evs},
        }

    # Clustered paired-diff 95% CIs (conditional on fixed training seeds {42,123,2026}, world / CF-pair unit!)
    def _vcf_ci(ca: str, cb: str, tag: str) -> dict:
        va, vb, cl = [], [], []
        for seed in SEEDS:
            da = cond_vcf[ca]["_seed_details"][str(seed)]
            db = cond_vcf[cb]["_seed_details"][str(seed)]
            for ra, rb in zip(da, db):
                assert ra["pair_id"] == rb["pair_id"]
                va.append(100.0 * float(ra["passed"]))
                vb.append(100.0 * float(rb["passed"]))
                cl.append(ra["pair_id"])
        return paired_bootstrap_ci(va, vb, clusters=cl, seed=stable_seed(tag))

    cis = {
        "MM_FullDecimal_minus_Blind_Hard100_full_vis_pp": type_safe_clustered_paired_diff_ci(
            cond_hard["MM_FullDecimal"]["_seed_rows"], cond_hard["MM_Blind_TextOnly"]["_seed_rows"],
            "s_joint_full_vis", metric_kind="binary", seed=stable_seed("b12v6_c1"),
        ),
        "MM_FullDecimal_minus_Opaque10_Hard100_full_vis_pp": type_safe_clustered_paired_diff_ci(
            cond_hard["MM_FullDecimal"]["_seed_rows"], cond_hard["MM_Opaque10"]["_seed_rows"],
            "s_joint_full_vis", metric_kind="binary", seed=stable_seed("b12v6_c2"),
        ),
        "MM_FullDecimal_minus_SingleView_Hard100_full_vis_pp": type_safe_clustered_paired_diff_ci(
            cond_hard["MM_FullDecimal"]["_seed_rows"], cond_hard["MM_FullDecimal_SingleView"]["_seed_rows"],
            "s_joint_full_vis", metric_kind="binary", seed=stable_seed("b12v6_c3"),
        ),
        "MM_FullDecimal_minus_CompactJSON_Hard100_full_vis_pp": type_safe_clustered_paired_diff_ci(
            cond_hard["MM_FullDecimal"]["_seed_rows"], cond_hard["MM_CompactJSON"]["_seed_rows"],
            "s_joint_full_vis", metric_kind="binary", seed=stable_seed("b12v6_c4"),
        ),
        "MM_FullDecimal_minus_Blind_Hard100_pos_err_mm": type_safe_clustered_paired_diff_ci(
            cond_hard["MM_FullDecimal"]["_seed_rows"], cond_hard["MM_Blind_TextOnly"]["_seed_rows"],
            "vis_pos_err_mm", metric_kind="float", seed=stable_seed("b12v6_c5"),
        ),
        "MM_FullDecimal_minus_SingleView_Hard100_pos_err_mm": type_safe_clustered_paired_diff_ci(
            cond_hard["MM_FullDecimal"]["_seed_rows"], cond_hard["MM_FullDecimal_SingleView"]["_seed_rows"],
            "vis_pos_err_mm", metric_kind="float", seed=stable_seed("b12v6_c6"),
        ),
        "MM_FullDecimal_minus_Blind_Hard100_hollow_f1_pooled": hollow_f1_clustered_paired_diff_ci(
            cond_hard["MM_FullDecimal"]["_seed_rows"], cond_hard["MM_Blind_TextOnly"]["_seed_rows"],
            seed=stable_seed("b12v6_f1_1"),
        ),
        "MM_FullDecimal_minus_SingleView_Hard100_hollow_f1_pooled": hollow_f1_clustered_paired_diff_ci(
            cond_hard["MM_FullDecimal"]["_seed_rows"], cond_hard["MM_FullDecimal_SingleView"]["_seed_rows"],
            seed=stable_seed("b12v6_f1_2"),
        ),
        "MM_FullDecimal_minus_Blind_VisCF60_pp": _vcf_ci("MM_FullDecimal", "MM_Blind_TextOnly", "b12v6_c7"),
        "MM_FullDecimal_minus_SingleView_VisCF60_pp": _vcf_ci("MM_FullDecimal", "MM_FullDecimal_SingleView", "b12v6_c8"),
    }

    gnd_agg = {}
    if gnd_seeds:
        for k in gnd_seeds[0]:
            if k == "seed":
                continue
            vals = [g[k] for g in gnd_seeds if isinstance(g[k], (int, float))]
            if vals:
                gnd_agg[k] = float(np.mean(vals))

    clean_hard = {}
    for c, info in cond_hard.items():
        clean_hard[c] = {k: v for k, v in info.items() if k != "_seed_rows"}
        clean_hard[c]["per_world_compact"] = {
            str(sd): [
                {
                    "id": r["id"], "archetype": r["archetype"],
                    "s_joint_full_vis": bool(r["s_joint_full_vis"]),
                    "s_joint_full_strict": bool(r["s_joint_full"]),
                    "vis_pos_err_mm": r["vis_pos_err_mm"],
                }
                for r in rows
            ]
            for sd, rows in info["_seed_rows"].items()
        }
    clean_vcf = {c: {k: v for k, v in info.items() if k != "_seed_details"} for c, info in cond_vcf.items()}

    out_json = {
        "benchmark": "bench12_v06_n100_viscf60_optionB_zero_retrain",
        "runtime_env": env,
        "total_predictions": 4188,
        "total_truncated": inf_info["total_truncated"],
        "adapter_hashes_pre": inf_info["h_pre"],
        "adapter_hashes_post": inf_info["h_post"],
        "mm_hard_100_summary": clean_hard,
        "mm_si_100_full_decimal": mm_si_full,
        "vis_cf60_summary": clean_vcf,
        "grounding_enlarged_3seed_mean": gnd_agg,
        "grounding_per_seed": gnd_seeds,
        "clustered_paired_ci95": cis,
    }
    (out_dir / "bench12_v06_results.json").write_text(json.dumps(out_json, indent=2), encoding="utf-8")

    md = [
        "# Physel-3D v0.6 — Bench 12-v2 (N=100 Stratified MM-Hard + Balanced Vis-CF-60 + Option B Grounding)",
        f"- **Runtime**: MuJoCo `{env['mujoco_version']}` on `{env['platform']}` | Total predictions: `4,188`, Truncated: `{inf_info['total_truncated']}`.",
        "",
        "| Condition | Pos MAE (mm) | Ext MAE (mm) | Hollow F1 (%) | Mat<5% (%) | S_joint_dyn_vis (%) | S_joint_full_vis (%) | Family-Macro full_vis (%) | S_joint_full_strict (%) | Vis-CF-60 (%) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cname in MM_CONDITIONS:
        h = clean_hard[cname]
        v = clean_vcf[cname]
        pm = f"{h['pos_mae_mm']:.1f}" if h["pos_mae_mm"] is not None else "NA"
        em = f"{h['ext_mae_mm']:.1f}" if h["ext_mae_mm"] is not None else "NA"
        md.append(
            f"| {cname} | {pm} | {em} | {h['hollow_f1_mean_seed_pct']:.1f} | {h['mat5_pct']:.1f} | "
            f"**{h['s_joint_dyn_vis_mean']:.1f} ± {h['s_joint_dyn_vis_std']:.1f}** | "
            f"**{h['s_joint_full_vis_mean']:.1f} ± {h['s_joint_full_vis_std']:.1f}** | "
            f"{h['s_joint_full_vis_family_macro_mean']:.1f} | "
            f"{h['s_joint_full_strict_mean']:.1f} ± {h['s_joint_full_strict_std']:.1f} | "
            f"**{v['overall_strict_mean']:.1f} ± {v['overall_strict_std']:.1f}** |"
        )
    md.append("")
    md.append(f"- **Enlarged Grounding (MM_FullDecimal, 3-Seed Mean)**: `{json.dumps({k: round(v, 2) for k, v in gnd_agg.items()})}`")
    (out_dir / "summary_bench12_v06.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md), flush=True)
    return out_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="results_v06_scale_eval/bench12")
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--batch-size", type=int, default=8)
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
