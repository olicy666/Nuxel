#!/usr/bin/env python3
"""Bench-V2-VLM: Nuxel v2.0 Single-GPU VLM Scaling (N=600, 1200, 2400) & True E2E Active-Probing Closed-Loop.

Two strict execution modes:
  1. `--mode train --gpu <ID>` (GPU env `/home/xfy/conda/miniconda3/bin/python`, 1 free RTX 4090):
     Trains 3 scaling checkpoints (`N=600`, `N=1,200`, `N=2,400`) on `Qwen3-VL-4B-Instruct` (bfloat16,
     identical LoRA hyperparams to v0.7/v1.0.2, 50/50 mixed `v20_full` + `v20_c0` supervision per world),
     logs `UUIDScopedGPUMonitor` + `adapter_sha256` + `write_gpu_release_proof`, computes OOD Val NLL,
     and runs batched FA2 greedy inference on ALL 120 held-out OOD test worlds in BOTH:
       - Mode 1 (`v20_full`): full v2.0 grammar scaling evaluation (D, M, SP, J+JP, cavities)
       - Mode 2 (`v20_c0_neutral`): vision-only C0 initialization from neutral RGB views (0 hidden physics!)
  2. `--mode eval` (CPU-only `.venv` with Linux MuJoCo 4.1.0):
     - Eval 1: Full v2.0 scaling metrics across N=600 -> 1,200 -> 2,400 (PosMAE, ExtMAE, Barr Taper MAE,
       Barr Bend MAE, Hollow F1, JP Revolute+Prismatic Joint Type & Pivot MAE, SP Center & Radius MAE,
       M Restitution MAE, Material <5%, 1-round idempotence, and real MuJoCo 4.1.0 stability).
     - Eval 2: True End-to-End Closed-Loop on the REAL N=2,400 VLM Mode-2 vision-only outputs (N=120):
       Compares `VLM-Only Open-Loop` vs `VLM + Nuxel v2.0 CBF Active Probing + Replayable TokenPatch`
       in real Linux MuJoCo 4.1.0 (probe safety, before/after parameter MAE, downstream physical manipulation
       success, exact paired McNemar p-value & bootstrap 95% CI, median TokenPatch bytes).
"""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

from nuxel import (
    JointEdge,
    NuxelWorld,
    SurfacePatchEdge,
    apply_unified_token_patch,
    canonicalize_world,
    compile_to_mujoco_xml,
    decode_world_codec,
    encode_world_codec,
    execute_probe_in_mujoco,
    ingest_interaction,
    plan_safe_probe,
)
from nuxel.v06_stats import sha256_file, stable_seed
from nuxel.v20_vlm_corpus import V20_ARCHETYPES, V20_SYSTEM_PROMPT


def assert_gpu_strictly_free(gpu_id: int, max_used_mib: int = 500, max_util_pct: int = 10) -> str:
    out = subprocess.check_output(
        ["nvidia-smi", "-i", str(gpu_id), "--query-gpu=uuid,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    uuid, mem_s, util_s = [x.strip() for x in out.split(",")]
    procs = subprocess.check_output(
        ["nvidia-smi", "-i", str(gpu_id), "--query-compute-apps=pid,used_memory", "--format=csv,noheader"],
        text=True,
    ).strip()
    if int(mem_s) >= max_used_mib or int(util_s) >= max_util_pct or procs:
        raise RuntimeError(
            f"REFUSING GPU {gpu_id} ({uuid}): occupied ({mem_s} MiB, util={util_s}%, procs={procs!r})."
        )
    return uuid


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _require_images_map(rec: dict[str, Any], img_key: str) -> dict[str, str]:
    """Strict image resolver with ZERO silent fallback (P0-06): neutral A3 MUST use distinct cue-free PNGs."""
    if img_key not in rec:
        raise KeyError(f"Missing required image key {img_key!r} on record {rec.get('id')}")
    im_map = rec[img_key]
    if img_key == "images_c0_neutral" and rec.get("archetype") == "A3_articulated_chest":
        if im_map == rec.get("images"):
            raise RuntimeError(f"A3 neutral image key points to cued images on {rec.get('id')}!")
    for view_k in ("oblique_full", "topdown_zoom"):
        p = Path(im_map[view_k])
        if not p.exists() or p.stat().st_size <= 1000:
            raise FileNotFoundError(f"Missing/corrupt render {p} for {rec.get('id')} ({img_key})")
    return im_map


def _collate_v20_batch(processor, recs: list[dict], sys_p: str, device: str = "cuda:0"):
    """Collate dual-view RGB + prompt + target with strict right-padding & assistant-only loss masking (P1)."""
    import torch
    from PIL import Image

    tok = processor.tokenizer
    old_side = tok.padding_side
    tok.padding_side = "right"
    try:
        prompt_texts: list[str] = []
        full_texts: list[str] = []
        img_batches: list[list[Any]] = []
        for r in recs:
            im_map = r["images_use"]
            imgs = [Image.open(im_map["oblique_full"]).convert("RGB"), Image.open(im_map["topdown_zoom"]).convert("RGB")]
            img_batches.append(imgs)
            msgs_p = [
                {"role": "system", "content": [{"type": "text", "text": sys_p}]},
                {"role": "user", "content": [{"type": "image"}, {"type": "image"}, {"type": "text", "text": r["prompt_use"]}]},
            ]
            msgs_f = msgs_p + [{"role": "assistant", "content": [{"type": "text", "text": r["target_use"]}]}]
            prompt_texts.append(processor.apply_chat_template(msgs_p, tokenize=False, add_generation_prompt=True))
            full_texts.append(processor.apply_chat_template(msgs_f, tokenize=False, add_generation_prompt=False))

        enc_p = processor(text=prompt_texts, images=img_batches, padding=True, return_tensors="pt")
        enc_f = processor(text=full_texts, images=img_batches, padding=True, return_tensors="pt")
        labels = enc_f["input_ids"].clone()
        attn_f = enc_f["attention_mask"]
        for i in range(len(recs)):
            p_len = int((enc_p["attention_mask"][i] == 1).sum().item())
            if not torch.equal(enc_f["input_ids"][i, :p_len], enc_p["input_ids"][i, :p_len]):
                raise RuntimeError(f"Assistant prefix mismatch during right-padded collation on {recs[i].get('id')}")
            labels[i, :p_len] = -100
            labels[i, attn_f[i] == 0] = -100
        enc_f["labels"] = labels
        batch = {k: v.to(device) if hasattr(v, "to") else v for k, v in enc_f.items()}
        n_sup = int((labels[:, 1:] != -100).sum().item())
        if n_sup <= 0:
            raise RuntimeError("Zero supervised assistant tokens in collated batch!")
        return batch, n_sup
    finally:
        tok.padding_side = old_side


def _generate_v20_batched(
    model, processor, recs: list[dict], sys_p: str, prompt_key: str, img_key: str,
    max_new_tokens: int = 768, batch_size: int = 8,
) -> dict[str, Any]:
    import torch
    from PIL import Image

    tok = processor.tokenizer
    old_side = tok.padding_side
    tok.padding_side = "left"
    preds: list[dict[str, Any]] = []
    truncs = 0
    try:
        model.eval()
        for start in range(0, len(recs), batch_size):
            chunk = recs[start:start + batch_size]
            texts, img_batches = [], []
            for r in chunk:
                im_map = _require_images_map(r, img_key)
                img_batches.append([
                    Image.open(im_map["oblique_full"]).convert("RGB"),
                    Image.open(im_map["topdown_zoom"]).convert("RGB"),
                ])
                msgs = [
                    {"role": "system", "content": [{"type": "text", "text": sys_p}]},
                    {"role": "user", "content": [{"type": "image"}, {"type": "image"}, {"type": "text", "text": r[prompt_key]}]},
                ]
                texts.append(processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
            inp = processor(text=texts, images=img_batches, padding=True, return_tensors="pt")
            inp = {k: v.to("cuda:0") if hasattr(v, "to") else v for k, v in inp.items()}
            in_len = int(inp["input_ids"].shape[1])
            with torch.inference_mode():
                out = model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True)
            for i, r in enumerate(chunk):
                gen_ids = out[i, in_len:]
                txt = tok.decode(gen_ids, skip_special_tokens=True).strip()
                n_gen = int((gen_ids != tok.pad_token_id).sum().item()) if tok.pad_token_id is not None else int(len(gen_ids))
                is_trunc = (n_gen >= max_new_tokens) and ("</W>" not in txt)
                if is_trunc:
                    truncs += 1
                preds.append({"id": r["id"], "archetype": r["archetype"], "prediction": txt, "gen_tokens": n_gen, "truncated": is_trunc})
    finally:
        tok.padding_side = old_side
    return {"predictions": preds, "truncation_count": truncs}


def _compute_val_nll_v20(model, processor, val_recs: list[dict], sys_p: str) -> dict[str, float]:
    """Compute BOTH exact token-micro NLL and true per-world macro NLL (batch_size=1 per world, P1)."""
    import torch
    from experiments.run_v07_scaling import _sup_only_loss_sum

    model.eval()
    tot_nll, tot_toks = 0.0, 0
    world_nlls: list[float] = []
    with torch.inference_mode():
        for r in val_recs:
            rc = dict(r)
            rc["images_use"] = _require_images_map(r, "images")
            rc["prompt_use"] = r["prompt_v20_full"]
            rc["target_use"] = r["targets"]["v20_full"]
            b, _ = _collate_v20_batch(processor, [rc], sys_p, device="cuda:0")
            ls, cnt = _sup_only_loss_sum(model, b)
            tot_nll += float(ls.item())
            tot_toks += int(cnt)
            world_nlls.append(float(ls.item()) / max(int(cnt), 1))
    return {
        "token_micro_nll": round(tot_nll / max(tot_toks, 1), 5),
        "world_macro_nll": round(float(np.mean(world_nlls)), 5) if world_nlls else 0.0,
    }


def run_gpu_train_scaling(gpu_id: int, out_root: Path, scales: list[int]) -> dict[str, Any]:
    uuid = assert_gpu_strictly_free(gpu_id)
    os.environ["NUXEL_GPU_UUID"] = uuid
    os.environ["CUDA_VISIBLE_DEVICES"] = uuid
    import bitsandbytes as bnb
    import torch
    from experiments.run_v07_scaling import (
        UUIDScopedGPUMonitor,
        _lr_multiplier,
        _seed_all,
        _sup_only_loss_sum,
        assert_single_gpu_uuid,
        attach_and_audit_lora,
        load_base_and_processor,
        write_gpu_release_proof,
    )

    assert_single_gpu_uuid(uuid)
    data_dir = out_root / "data"
    for sub in ("adapters", "preds", "runs", "logs"):
        (out_root / sub).mkdir(parents=True, exist_ok=True)

    tr_path = data_dir / "v20_train_2400.jsonl"
    va_path = data_dir / "v20_val_80.jsonl"
    te_path = data_dir / "v20_test_120.jsonl"
    tr_all = _load_jsonl(tr_path)
    va_all = _load_jsonl(va_path)
    te_all = _load_jsonl(te_path)
    provenance_sig = {
        "train_sha256": sha256_file(tr_path),
        "val_sha256": sha256_file(va_path),
        "test_sha256": sha256_file(te_path),
        "system_prompt_sha256": hashlib.sha256(V20_SYSTEM_PROMPT.encode("utf-8")).hexdigest(),
        "script_sha256": sha256_file(Path(__file__)),
    }

    mon = UUIDScopedGPUMonitor(out_root / "logs" / "gpu_monitor_v20_vlm_scaling.log", uuid)
    mon.start()
    summary: dict[str, Any] = {
        "gpu_id": gpu_id,
        "gpu_uuid": uuid,
        "provenance": provenance_sig,
        "system_prompt_sha256": provenance_sig["system_prompt_sha256"],
        "scales": {},
    }
    try:
        for n_scale in scales:
            run_id = f"v20_4B_mm_anchored_N{n_scale}"
            done_path = out_root / "runs" / f"{run_id}.done.json"
            if done_path.exists():
                cached = json.loads(done_path.read_text(encoding="utf-8"))
                if cached.get("provenance") == provenance_sig and (out_root / "preds" / f"{run_id}.json").exists():
                    print(f"[SKIP COMPLETED — PROVENANCE VERIFIED] {run_id}", flush=True)
                    summary["scales"][str(n_scale)] = cached
                    continue
                raise RuntimeError(
                    f"Existing {done_path} provenance mismatch with current corpus/script! "
                    "Use a fresh --out-root or remove stale runs/."
                )

            print(f"\n[V20-VLM] === Training {run_id} (exact 50/50 full + C0 neutral vision-only supervision) ===", flush=True)
            _seed_all(42)
            sub_tr = tr_all[:n_scale]
            if len(sub_tr) != n_scale:
                raise RuntimeError(f"Expected {n_scale} train examples, found {len(sub_tr)}")
            rng = np.random.default_rng(stable_seed("v20_train_order", n_scale, 42))
            train_items = []
            for idx, r in enumerate(sub_tr):
                rc = dict(r)
                if ((idx // len(V20_ARCHETYPES)) % 2) == 0:
                    rc["images_use"] = _require_images_map(r, "images")
                    rc["prompt_use"] = r["prompt_v20_full"]
                    rc["target_use"] = r["targets"]["v20_full"]
                else:
                    rc["images_use"] = _require_images_map(r, "images_c0_neutral")
                    rc["prompt_use"] = r["prompt_v20_c0"]
                    rc["target_use"] = r["targets"]["v20_c0"]
                train_items.append(rc)
            perm = rng.permutation(len(train_items))
            train_items = [train_items[int(i)] for i in perm]

            base, processor = load_base_and_processor("4B")
            model, lora_audit = attach_and_audit_lora(base, vit_last4=False, lora_dropout=0.05)
            trainable = [p for p in model.parameters() if p.requires_grad]
            opt = bnb.optim.AdamW8bit(trainable, lr=2.0e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)

            # Include final partial batch (fixes P0-14: N=600 trains on ALL 600 examples, NEVER drops last 8!)
            step_chunks = [train_items[s:s + 16] for s in range(0, len(train_items), 16)]
            total_steps = len(step_chunks)
            warmup = max(2, int(0.08 * total_steps))
            model.train()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            loss_hist: list[float] = []
            tot_sup = 0
            n_seen = 0

            for step, chunk in enumerate(step_chunks):
                lr_cur = 2.0e-4 * _lr_multiplier(step, total_steps, warmup)
                for pg in opt.param_groups:
                    pg["lr"] = lr_cur
                opt.zero_grad(set_to_none=True)
                mbs = [
                    _collate_v20_batch(processor, chunk[k:k + 2], V20_SYSTEM_PROMPT, device="cuda:0")
                    for k in range(0, len(chunk), 2)
                ]
                n_seen += len(chunk)
                s_step = sum(ns for _, ns in mbs)
                tot_sup += s_step
                s_loss = 0.0
                for b, _ in mbs:
                    ls, _ = _sup_only_loss_sum(model, b)
                    (ls / float(max(s_step, 1))).backward()
                    s_loss += float((ls / float(max(s_step, 1))).item())
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                loss_hist.append(s_loss)
                if (step + 1) % 25 == 0 or step == total_steps - 1:
                    print(f"  [{run_id}] step {step+1}/{total_steps} (seen={n_seen}/{n_scale}) | loss={s_loss:.4f} | {(time.perf_counter()-t0)/60:.1f}m", flush=True)
            if n_seen != n_scale:
                raise RuntimeError(f"Training sample count mismatch: seen {n_seen} vs expected {n_scale}")

            torch.cuda.synchronize()
            train_min = (time.perf_counter() - t0) / 60.0
            peak_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)

            ad_dir = out_root / "adapters" / run_id
            ad_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(ad_dir))
            sf = ad_dir / "adapter_model.safetensors"
            ad_sha = sha256_file(sf if sf.exists() else ad_dir / "adapter_model.bin")
            del opt, trainable
            gc.collect()
            torch.cuda.empty_cache()

            val_nll = _compute_val_nll_v20(model, processor, va_all, V20_SYSTEM_PROMPT)
            print(f"  [{run_id}] val_ood_nll={val_nll}", flush=True)

            ti0 = time.perf_counter()
            gen_full = _generate_v20_batched(model, processor, te_all, V20_SYSTEM_PROMPT, "prompt_v20_full", "images", max_new_tokens=768, batch_size=8)
            gen_c0 = _generate_v20_batched(model, processor, te_all, V20_SYSTEM_PROMPT, "prompt_v20_c0", "images_c0_neutral", max_new_tokens=768, batch_size=8)
            infer_s = time.perf_counter() - ti0
            print(
                f"  [{run_id}] infer done in {infer_s:.1f}s | trunc_full={gen_full['truncation_count']} | trunc_c0={gen_c0['truncation_count']}",
                flush=True,
            )

            pred_path = out_root / "preds" / f"{run_id}.json"
            pred_path.write_text(
                json.dumps({"run_id": run_id, "n_train": n_scale, "provenance": provenance_sig, "v20_full": gen_full, "v20_c0_neutral": gen_c0}, indent=2),
                encoding="utf-8",
            )
            run_info = {
                "run_id": run_id,
                "n_train": n_scale,
                "n_train_actual_seen": n_seen,
                "gpu_uuid": uuid,
                "provenance": provenance_sig,
                "train_min": round(train_min, 2),
                "peak_vram_gib": round(peak_gib, 2),
                "supervised_tokens": int(tot_sup),
                "final_loss": round(float(loss_hist[-1]), 5) if loss_hist else None,
                "val_ood_nll": val_nll,
                "adapter_dir": str(ad_dir),
                "adapter_sha256": ad_sha,
                "lora_trainable_params": lora_audit.get("trainable_params"),
                "trunc_full": int(gen_full["truncation_count"]),
                "trunc_c0": int(gen_c0["truncation_count"]),
                "infer_elapsed_s": round(infer_s, 1),
            }
            done_path.write_text(json.dumps(run_info, indent=2), encoding="utf-8")
            summary["scales"][str(n_scale)] = run_info
            del model, base, processor
            gc.collect()
            torch.cuda.empty_cache()
    finally:
        mon.stop()
        write_gpu_release_proof(out_root / "logs" / "gpu_release_v20_vlm.log", uuid)

    (out_root / "v20_vlm_train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


# ==============================================================================
# CPU-ONLY LINUX MUJOCO 4.1.0 EVALUATION (Mode 1 Scaling + Mode 2 E2E Closed-Loop)
# ==============================================================================

def _find_non_table_bodies(w: NuxelWorld) -> list[Any]:
    return [b for b in w.bodies if not (b.regime == "fixed" and b.nuxels and float(b.nuxels[0].pos[2]) < 0.0)]


def _align_preds_by_id(te_recs: list[dict], preds: list[dict]) -> list[tuple[dict, dict]]:
    """Strictly align predictions to test records by ID (detects duplicates, missing IDs, length mismatch — P1)."""
    by_id: dict[str, dict] = {}
    for p in preds:
        pid = str(p.get("id", ""))
        if not pid or pid in by_id:
            raise ValueError(f"Missing or duplicate prediction id: {pid!r}")
        by_id[pid] = p
    if len(by_id) != len(te_recs):
        raise ValueError(f"Prediction count mismatch: {len(by_id)} vs {len(te_recs)}")
    aligned: list[tuple[dict, dict]] = []
    for r in te_recs:
        rid = str(r["id"])
        if rid not in by_id:
            raise ValueError(f"Missing prediction for test record {rid!r}")
        aligned.append((r, by_id[rid]))
    return aligned


def _eval_mode1_one_scale(te_recs: list[dict], preds: list[dict], verifier) -> dict[str, Any]:
    from scipy.optimize import linear_sum_assignment

    aligned = _align_preds_by_id(te_recs, preds)
    n = len(aligned)
    valid_cnt = idem_cnt = mj_ok_cnt = mat5_cnt = body_count_match_cnt = 0
    pos_errs, ext_errs, taper_errs, bend_errs = [], [], [], []
    e_errs, sp_pos_errs, sp_r_errs, sp_mu_errs = [], [], [], []
    j_type_hits = j_total = 0
    j_pivot_errs: list[float] = []
    j_rev_lim_errs: list[float] = []
    j_prism_lim_errs: list[float] = []
    sp_total = sp_hits = 0
    sp_fp_global = sp_fp_a4_only = sp_fp_matched_stiff = 0
    h_tp = h_fp = h_fn = 0
    j_conf = {"rev_gt": 0, "prism_gt": 0, "rev_pred_on_rev": 0, "prism_pred_on_rev": 0, "rev_pred_on_prism": 0, "prism_pred_on_prism": 0, "missing_or_other": 0}
    by_arch: dict[str, dict[str, Any]] = {}

    for rec, pitem in aligned:
        arch = rec["archetype"]
        ast = by_arch.setdefault(arch, {"n": 0, "valid": 0, "body_match": 0, "mj_ok": 0, "pos_errs": [], "ext_errs": []})
        ast["n"] += 1
        w_gt = decode_world_codec(rec["targets"]["v20_full"], codec="full_decimal_anchored", strict=True)
        gt_bs = _find_non_table_bodies(w_gt)
        gt_sps = [e for e in w_gt.interactions if isinstance(e, SurfacePatchEdge)]
        gt_js = [e for e in w_gt.interactions if isinstance(e, JointEdge)]
        gt_hollow_cnt = sum(1 for gb in gt_bs if any(p.sign < 0 for p in gb.nuxels))

        # Always account for GT SP / Joint denominators even when prediction is invalid (fixes P1-01 survivor bias!)
        if gt_sps:
            sp_total += 1
        if gt_js:
            j_total += 1
            if gt_js[0].joint_type == "revolute":
                j_conf["rev_gt"] += 1
            elif gt_js[0].joint_type == "prismatic":
                j_conf["prism_gt"] += 1

        txt = str(pitem["prediction"]).strip()
        try:
            w_pr = decode_world_codec(txt, codec="full_decimal_anchored", strict=True)
            valid_cnt += 1
            ast["valid"] += 1
        except Exception:
            h_fn += gt_hollow_cnt
            continue

        try:
            if encode_world_codec(w_pr, codec="full_decimal_anchored", canonicalize=True) == txt:
                idem_cnt += 1
        except Exception:
            pass

        # Strict MuJoCo stability check (P0-12: requires BOTH passed AND rest_stable, catching free-fall/penetration!)
        try:
            res = verifier.verify_rollout(w_pr, duration_s=0.30, timestep=0.002, include_floor=False)
            if bool(res.get("passed")) and bool(res.get("rest_stable")):
                mj_ok_cnt += 1
                ast["mj_ok"] += 1
        except Exception:
            pass

        pr_bs = _find_non_table_bodies(w_pr)
        if len(gt_bs) == len(pr_bs) and gt_bs:
            body_count_match_cnt += 1
            ast["body_match"] += 1
            cost = np.array([[float(np.linalg.norm(a.nuxels[0].pos - b.nuxels[0].pos)) for b in pr_bs] for a in gt_bs])
            ri, ci = linear_sum_assignment(cost)
            all_mat5 = True
            scene_pos, scene_ext = [], []
            for ig, ip in zip(ri, ci):
                gb, pb = gt_bs[int(ig)], pr_bs[int(ip)]
                gp0, pp0 = gb.nuxels[0], pb.nuxels[0]
                pe = float(np.linalg.norm(gp0.pos - pp0.pos)) * 1000.0
                ee = float(np.max(np.abs(gp0.size - pp0.size))) * 1000.0
                scene_pos.append(pe)
                scene_ext.append(ee)
                g_h = any(p.sign < 0 for p in gb.nuxels)
                p_h = any(p.sign < 0 for p in pb.nuxels)
                if g_h and p_h:
                    h_tp += 1
                elif (not g_h) and p_h:
                    h_fp += 1
                elif g_h and (not p_h):
                    h_fn += 1
                if abs(float(gp0.taper[0])) > 1e-6:
                    taper_errs.append(abs(float(pp0.taper[0]) - float(gp0.taper[0])))
                if len(gb.nuxels) > 1 and abs(float(gb.nuxels[1].bend[0])) > 1e-6:
                    if len(pb.nuxels) > 1:
                        bend_errs.append(abs(float(pb.nuxels[1].bend[0]) - float(gb.nuxels[1].bend[0])))
                    else:
                        bend_errs.append(abs(float(gb.nuxels[1].bend[0])))
                if gb.regime != "fixed":
                    e_errs.append(abs(float(pp0.belief.restitution.mean) - float(gp0.belief.restitution.mean)))
                    gm_tot = float(gb.total_mass_belief().mean)
                    pm_tot = float(pb.total_mass_belief().mean)
                    if abs(pm_tot - gm_tot) / max(gm_tot, 1e-6) >= 0.05:
                        all_mat5 = False
                    if abs(float(pp0.belief.friction.mean) - float(gp0.belief.friction.mean)) / max(float(gp0.belief.friction.mean), 1e-6) >= 0.05:
                        all_mat5 = False
                    if abs(float(pp0.belief.stiffness_npm.mean) - float(gp0.belief.stiffness_npm.mean)) / max(float(gp0.belief.stiffness_npm.mean), 1e-6) >= 0.05:
                        all_mat5 = False
                    if abs(float(pp0.belief.yield_force_n.mean) - float(gp0.belief.yield_force_n.mean)) / max(float(gp0.belief.yield_force_n.mean), 1e-6) >= 0.05:
                        all_mat5 = False
            pos_errs.append(float(np.mean(scene_pos)))
            ext_errs.append(float(np.mean(scene_ext)))
            ast["pos_errs"].append(float(np.mean(scene_pos)))
            ast["ext_errs"].append(float(np.mean(scene_ext)))
            if all_mat5:
                mat5_cnt += 1
        else:
            # Unmatched body count counts honestly against Hollow F1 (fixes P1-01!)
            h_fn += gt_hollow_cnt
            h_fp += sum(1 for pb in pr_bs if any(p.sign < 0 for p in pb.nuxels))

        # SP oil patch recall, false-positive rates (A4-only, A4+A1_stiff matched-text, and global), & conditional MAE (P0-03!)
        pr_sps = [e for e in w_pr.interactions if isinstance(e, SurfacePatchEdge)]
        is_matched_stiff = (arch == "A4_oil_patch_bounce") or (
            arch == "A1_tapered_hollow_vessel" and not bool(rec["meta"]["objects"][0].get("fragile"))
        )
        if gt_sps:
            gsp = gt_sps[0]
            if pr_sps:
                sp_hits += 1
                psp = pr_sps[0]
                sp_pos_errs.append(float(np.linalg.norm(psp.pos[:2] - gsp.pos[:2])) * 1000.0)
                sp_r_errs.append(abs(float(psp.radius_m) - float(gsp.radius_m)) * 1000.0)
                sp_mu_errs.append(abs(float(psp.friction_belief.mean) - float(gsp.friction_belief.mean)))
        elif pr_sps:
            sp_fp_global += 1
            if arch == "A4_oil_patch_bounce":
                sp_fp_a4_only += 1
            if is_matched_stiff:
                sp_fp_matched_stiff += 1

        # J + JP articulated joint accuracy
        if gt_js:
            gj = gt_js[0]
            pr_js = [e for e in w_pr.interactions if isinstance(e, JointEdge)]
            p_jtype = pr_js[0].joint_type if pr_js else None
            if gj.joint_type == "revolute" and p_jtype == "revolute":
                j_conf["rev_pred_on_rev"] += 1
            elif gj.joint_type == "revolute" and p_jtype == "prismatic":
                j_conf["prism_pred_on_rev"] += 1
            elif gj.joint_type == "prismatic" and p_jtype == "revolute":
                j_conf["rev_pred_on_prism"] += 1
            elif gj.joint_type == "prismatic" and p_jtype == "prismatic":
                j_conf["prism_pred_on_prism"] += 1
            else:
                j_conf["missing_or_other"] += 1
            if pr_js and pr_js[0].joint_type == gj.joint_type:
                j_type_hits += 1
                pj = pr_js[0]
                if gj.joint_type == "revolute":
                    j_rev_lim_errs.append(abs(float(pj.limits[1]) - float(gj.limits[1])))
                    j_pivot_errs.append(float(np.linalg.norm(pj.anchor - gj.anchor)) * 1000.0)
                elif gj.joint_type == "prismatic":
                    j_prism_lim_errs.append(abs(float(pj.limits[1]) - float(gj.limits[1])))

    denom_h = 2 * h_tp + h_fp + h_fn
    denom_sp_global = 2 * sp_hits + sp_fp_global + (sp_total - sp_hits)
    denom_sp_a4 = 2 * sp_hits + sp_fp_a4_only + (sp_total - sp_hits)
    denom_sp_stiff = 2 * sp_hits + sp_fp_matched_stiff + (sp_total - sp_hits)
    arch_out = {
        k: {
            "n": v["n"],
            "grammar_valid_pct": round(100.0 * v["valid"] / max(v["n"], 1), 1),
            "body_count_match_pct": round(100.0 * v["body_match"] / max(v["n"], 1), 1),
            "mujoco_stable_pct": round(100.0 * v["mj_ok"] / max(v["n"], 1), 1),
            "pos_mae_mm": round(float(np.mean(v["pos_errs"])), 2) if v["pos_errs"] else None,
            "ext_mae_mm": round(float(np.mean(v["ext_errs"])), 2) if v["ext_errs"] else None,
        }
        for k, v in sorted(by_arch.items())
    }
    return {
        "n_test": n,
        "grammar_valid_pct": round(100.0 * valid_cnt / max(n, 1), 1),
        "invalid_count": n - valid_cnt,
        "body_count_match_pct": round(100.0 * body_count_match_cnt / max(n, 1), 1),
        "idempotent_pct": round(100.0 * idem_cnt / max(n, 1), 1),
        "mujoco_stable_pct": round(100.0 * mj_ok_cnt / max(n, 1), 1),
        "mat_5pct_acc": round(100.0 * mat5_cnt / max(n, 1), 1),
        "pos_mae_mm": round(float(np.mean(pos_errs)), 2) if pos_errs else None,
        "pos_med_mm": round(float(np.median(pos_errs)), 2) if pos_errs else None,
        "pos_coverage_n": len(pos_errs),
        "ext_mae_mm": round(float(np.mean(ext_errs)), 2) if ext_errs else None,
        "barr_taper_mae": round(float(np.mean(taper_errs)), 4) if taper_errs else None,
        "barr_bend_mae": round(float(np.mean(bend_errs)), 3) if bend_errs else None,
        "hollow_f1_pct": round(100.0 * (2 * h_tp) / denom_h, 1) if denom_h > 0 else None,
        "joint_type_acc_pct": round(100.0 * j_type_hits / max(j_total, 1), 1) if j_total else None,
        "joint_confusion": j_conf,
        "joint_rev_pivot_mae_mm": round(float(np.mean(j_pivot_errs)), 2) if j_pivot_errs else None,
        "joint_rev_limit_mae_rad": round(float(np.mean(j_rev_lim_errs)), 3) if j_rev_lim_errs else None,
        "joint_prism_limit_mae_m": round(float(np.mean(j_prism_lim_errs)), 4) if j_prism_lim_errs else None,
        "sp_recall_pct": round(100.0 * sp_hits / max(sp_total, 1), 1) if sp_total else None,
        "sp_f1_a4_only_pct": round(100.0 * (2 * sp_hits) / denom_sp_a4, 1) if denom_sp_a4 > 0 else None,
        "sp_f1_matched_stiff_pct": round(100.0 * (2 * sp_hits) / denom_sp_stiff, 1) if denom_sp_stiff > 0 else None,
        "sp_f1_global_pct": round(100.0 * (2 * sp_hits) / denom_sp_global, 1) if denom_sp_global > 0 else None,
        "sp_f1_pct": round(100.0 * (2 * sp_hits) / denom_sp_global, 1) if denom_sp_global > 0 else None,
        "sp_false_positives_a4_only": sp_fp_a4_only,
        "sp_false_positives_matched_stiff": sp_fp_matched_stiff,
        "sp_false_positives_global": sp_fp_global,
        "sp_false_positives": sp_fp_global,
        "sp_center_mae_mm_cond": round(float(np.mean(sp_pos_errs)), 2) if sp_pos_errs else None,
        "sp_radius_mae_mm_cond": round(float(np.mean(sp_r_errs)), 2) if sp_r_errs else None,
        "sp_mu_mae_cond": round(float(np.mean(sp_mu_errs)), 4) if sp_mu_errs else None,
        "restitution_e_mae": round(float(np.mean(e_errs)), 4) if e_errs else None,
        "by_archetype": arch_out,
    }


def _infer_target_and_channels_from_belief(w_bel: NuxelWorld) -> tuple[str | None, list[str]]:
    """Select target body & active-probing channels 100% from predicted belief world `w_bel` (ZERO GT archetype lookup, P0-11!)."""
    j_edges = [e for e in w_bel.interactions if isinstance(e, JointEdge)]
    art_bs = [b for b in w_bel.bodies if b.regime == "articulated"]
    if j_edges or art_bs:
        if art_bs:
            return art_bs[0].id, ["joint_mode"]
        child_id = j_edges[0].pair[1].split(".", 1)[0]
        if any(b.id == child_id for b in w_bel.bodies):
            return child_id, ["joint_mode"]
    dyn = [b for b in w_bel.bodies if b.regime != "fixed"]
    if not dyn:
        return None, []
    if any(isinstance(e, SurfacePatchEdge) for e in w_bel.interactions):
        return dyn[0].id, ["mass", "restitution", "surface_patch"]
    for b in dyn:
        if sum(1 for p in b.nuxels if p.sign >= 0) >= 2:
            return b.id, ["com_offset"]
    # High relative restitution uncertainty (e.g., clean-table A4 puck with e_c0=0.15+/-0.12 -> rel_e=0.80)
    b0 = dyn[0]
    p0 = b0.nuxels[0]
    rel_e0 = float(p0.belief.restitution.std) / max(float(p0.belief.restitution.mean), 1e-4)
    if rel_e0 >= 0.60:
        return b0.id, ["mass", "restitution"]
    return b0.id, ["stiffness"]


def _locate_physical_gt_body(w_gt: NuxelWorld, bel_b) -> tuple[Any | None, float]:
    """Map robot's physical target pose (believed geometric center) to the actual GT body at that 3D location."""
    bel_c = np.asarray(bel_b.geom_center_world(), dtype=float)
    cands = [b for b in w_gt.bodies if b.regime != "fixed"]
    if not cands:
        return None, 999.0
    best_b, best_d = None, 999.0
    for gb in cands:
        d = float(np.linalg.norm(np.asarray(gb.geom_center_world(), dtype=float) - bel_c))
        if d < best_d:
            best_b, best_d = gb, d
    return best_b, best_d


def _run_downstream_manip_in_gt_mujoco(w_gt: NuxelWorld, w_bel: NuxelWorld, arch: str, target_bel_id: str) -> dict[str, Any]:
    """Execute MuJoCo 4.1.0 downstream manipulation across all 4 archetypes via belief-based planning from `w_bel`
    with explicit simulator-assisted execution boundaries: nearest-GT-body target association (`<=80 mm` reachability),
    GT 3D surface SDF reachability check and live simulator pose/velocity feedback during A2 lift, and GT pinch
    geometry inside `nuxel/interact.py`'s A1 probe executor.
    """
    import mujoco

    bel_b = next((b for b in w_bel.bodies if b.id == target_bel_id), None)
    if bel_b is None:
        return {"ok": False, "reason": "missing_bel_body"}
    gt_b, reach_dist_m = _locate_physical_gt_body(w_gt, bel_b)
    if gt_b is None or reach_dist_m > 0.08:
        return {"ok": False, "reason": "unreachable_target", "reach_dist_m": round(reach_dist_m, 4)}
    target_gt_id = gt_b.id

    g_mag = float(np.linalg.norm(w_gt.field.gravity_mps2))
    gt_yield = float(gt_b.nuxels[0].belief.yield_force_n.mean)
    bel_yield = float(bel_b.nuxels[0].belief.yield_force_n.mean)
    bel_stiff = float(bel_b.nuxels[0].belief.stiffness_npm.mean)
    bel_mu = float(bel_b.nuxels[0].belief.friction.mean)
    bel_mass = float(bel_b.total_mass_belief().mean)
    gt_mu = float(gt_b.nuxels[0].belief.friction.mean)

    if arch == "A1_tapered_hollow_vessel":
        # 100% REAL MuJoCo 4.1.0 TWO-JAW CONTACT GRIPPER (P0-07):
        # Two physical sliding parallel-jaw finger bodies close onto believed vessel walls with `f_clamp`
        # and lift purely through real MuJoCo Coulomb contact friction (ZERO artificial force on vessel!).
        # Crush is measured directly from real `mj_contactForce` summed per jaw; slip is real physical drop!
        f_lift_req = (bel_mass * g_mag) / max(2.0 * bel_mu, 0.12) * 0.90
        f_imp = 0.00065 * bel_stiff  # Continuous 0.65mm nominal parallel-jaw impedance preload
        f_clamp = float(np.clip(f_imp, f_lift_req, max(f_lift_req, 0.95 * bel_yield)))

        bel_p0 = bel_b.nuxels[0]
        bx, by = float(bel_p0.pos[0]), float(bel_p0.pos[1])
        # Grasp at believed CoM height (clamped >= 32 mm so 22 mm half-z pads clear z=0 tabletop!)
        bz = max(float(bel_b.com_world()[2]), 0.032)
        br = float(bel_p0.size[0])
        bel_tap = float(bel_p0.taper[0])
        # Full flare clearance for BOTH +taper and -taper so 0/30 GT scenes penetrate at step 0 (P0-07)!
        gap = br * (1.0 + abs(bel_tap)) + 0.020

        xml = compile_to_mujoco_xml(w_gt, timestep=0.002, include_floor=False)
        jaw_xml = f"""
    <body name="jaw_l" pos="{bx - gap:.5f} {by:.5f} {bz:.5f}">
      <joint name="jl_x" type="slide" axis="1 0 0" damping="18.0"/>
      <joint name="jl_z" type="slide" axis="0 0 1" damping="12.0"/>
      <inertial pos="0 0 0" mass="0.08" diaginertia="1e-4 1e-4 1e-4"/>
      <geom name="jaw_l_pad" type="box" size="0.008 0.030 0.022" friction="0.90 0.01 0.001" condim="3" priority="1" solref="0.006 2.5"/>
    </body>
    <body name="jaw_r" pos="{bx + gap:.5f} {by:.5f} {bz:.5f}">
      <joint name="jr_x" type="slide" axis="-1 0 0" damping="18.0"/>
      <joint name="jr_z" type="slide" axis="0 0 1" damping="12.0"/>
      <inertial pos="0 0 0" mass="0.08" diaginertia="1e-4 1e-4 1e-4"/>
      <geom name="jaw_r_pad" type="box" size="0.008 0.030 0.022" friction="0.90 0.01 0.001" condim="3" priority="1" solref="0.006 2.5"/>
    </body>
</worldbody>"""
        model = mujoco.MjModel.from_xml_string(xml.replace("</worldbody>", jaw_xml))
        data = mujoco.MjData(model)
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, target_gt_id)
        jl_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "jaw_l")
        jr_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "jaw_r")
        jlx = int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "jl_x")])
        jlz = int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "jl_z")])
        jrx = int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "jr_x")])
        jrz = int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "jr_z")])
        qjlz = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "jl_z")])
        qjrz = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "jr_z")])
        mujoco.mj_forward(model, data)
        # Strict step-0 jaw penetration check: reject misplaced VLM jaw spawns colliding with GT geometry (P0-07!)
        init_jaw_pen_m = 0.0
        for ci in range(data.ncon):
            con = data.contact[ci]
            b1, b2 = int(model.geom_bodyid[con.geom1]), int(model.geom_bodyid[con.geom2])
            if (b1 in (jl_bid, jr_bid) and b2 not in (jl_bid, jr_bid)) or (b2 in (jl_bid, jr_bid) and b1 not in (jl_bid, jr_bid)):
                init_jaw_pen_m = max(init_jaw_pen_m, max(0.0, -float(con.dist)))
        if init_jaw_pen_m > 1e-3:
            return {
                "ok": False, "reason": "initial_jaw_penetration",
                "initial_jaw_penetration_mm": round(init_jaw_pen_m * 1000.0, 2),
                "crushed": False, "slipped": False,
            }
        R0 = np.asarray(data.xmat[bid], dtype=float).reshape(3, 3).copy()
        z0 = float(data.xpos[bid][2])
        peak_jaw_f = 0.0
        max_tilt = 0.0
        for step_i in range(460):
            ramp = min(1.0, (step_i + 1) / 140.0)
            z_ref = 0.0 if step_i < 200 else 0.110 * min(1.0, (step_i - 200) / 160.0)
            data.qfrc_applied[:] = 0.0
            data.qfrc_applied[jlx] = ramp * f_clamp
            data.qfrc_applied[jrx] = ramp * f_clamp
            data.qfrc_applied[jlz] = 0.08 * g_mag + 600.0 * (z_ref - float(data.qpos[qjlz])) - 25.0 * float(data.qvel[jlz])
            data.qfrc_applied[jrz] = 0.08 * g_mag + 600.0 * (z_ref - float(data.qpos[qjrz])) - 25.0 * float(data.qvel[jrz])
            mujoco.mj_step(model, data)
            fl = fr = 0.0
            for ci in range(data.ncon):
                con = data.contact[ci]
                b1, b2 = int(model.geom_bodyid[con.geom1]), int(model.geom_bodyid[con.geom2])
                if (b1 == bid and b2 == jl_bid) or (b2 == bid and b1 == jl_bid):
                    buf = np.zeros(6)
                    mujoco.mj_contactForce(model, data, ci, buf)
                    fl += abs(float(buf[0]))
                elif (b1 == bid and b2 == jr_bid) or (b2 == bid and b1 == jr_bid):
                    buf = np.zeros(6)
                    mujoco.mj_contactForce(model, data, ci, buf)
                    fr += abs(float(buf[0]))
            peak_jaw_f = max(peak_jaw_f, fl, fr)
            Rc = np.asarray(data.xmat[bid], dtype=float).reshape(3, 3)
            tilt = float(np.rad2deg(np.arccos(np.clip(float(np.dot(Rc[:, 2], R0[:, 2])), -1.0, 1.0))))
            max_tilt = max(max_tilt, tilt)
        dz = float(data.xpos[bid][2]) - z0
        crushed = bool(peak_jaw_f > gt_yield)
        slipped = bool(dz <= 0.03)
        ok = (not crushed) and (not slipped) and (max_tilt < 25.0)
        return {
            "ok": ok, "crushed": crushed, "slipped": slipped,
            "peak_mj_jaw_f_n": round(peak_jaw_f, 2),
            "dz_m": round(dz, 4), "max_tilt_deg": round(max_tilt, 2),
            "f_clamp": round(f_clamp, 2), "bel_stiff": round(bel_stiff, 0),
        }

    if arch == "A2_bent_handle_eccentric":
        # Real MuJoCo 4.1.0 balanced eccentric CoM lift with realistic finite-torque wrist (±0.20 N*m):
        # Grasp point and lift mass derive from `w_bel` (`bel_com`, `bel_z_top`, `bel_mass`), combined with
        # GT 3D surface SDF reachability gating and live MuJoCo pose/velocity feedback during lift.
        bel_com = np.asarray(bel_b.com_world(), dtype=float)
        bel_p0 = bel_b.nuxels[0]
        bel_z_top = float(bel_p0.pos[2]) + float(bel_p0.size[2])
        grasp_w0 = np.array([float(bel_com[0]), float(bel_com[1]), bel_z_top], dtype=float)
        # True 3D SDF reachability check at the ACTUAL 3D grasp point `grasp_w0` (rejects Z-floating OR buried grasps!)
        sdf_3d = float(gt_b.sdf(grasp_w0))
        if abs(sdf_3d) > 0.018:
            return {"ok": False, "reason": "grasp_outside_3d_surface", "sdf_3d_m": round(sdf_3d, 4)}

        xml = compile_to_mujoco_xml(w_gt, timestep=0.002, include_floor=False)
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, target_gt_id)
        for _ in range(15):
            mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)
        R0 = np.asarray(data.xmat[bid], dtype=float).reshape(3, 3).copy()
        z0 = float(data.xpos[bid][2])
        grasp_rel = R0.T @ (grasp_w0 - data.xpos[bid])
        max_tilt = 0.0
        for step_i in range(120):
            data.qfrc_applied[:] = 0.0
            Rc = np.asarray(data.xmat[bid], dtype=float).reshape(3, 3)
            gc = data.xpos[bid] + Rc @ grasp_rel
            z_cur = float(data.xpos[bid][2])
            vz_cur = float(data.cvel[bid, 5])
            z_tgt = z0 + 0.065 * min(1.0, (step_i + 1) / 80.0)
            f_cmd = float(np.clip(bel_mass * (g_mag + 2.0) + 120.0 * (z_tgt - z_cur) - 18.0 * vz_cur, 0.0, max(35.0, 3.5 * bel_mass * g_mag)))
            tilt_vec = np.cross(Rc[:, 2], np.array([0.0, 0.0, 1.0]))
            tau_g = np.clip(1.8 * tilt_vec - 0.12 * data.cvel[bid, :3], -0.20, 0.20)
            mujoco.mj_applyFT(model, data, np.array([0.0, 0.0, f_cmd]), tau_g, gc, bid, data.qfrc_applied)
            mujoco.mj_step(model, data)
            tilt = float(np.rad2deg(np.arccos(np.clip(float(np.dot(Rc[:, 2], R0[:, 2])), -1.0, 1.0))))
            max_tilt = max(max_tilt, tilt)
        dz = float(data.xpos[bid][2]) - z0
        ok = (dz > 0.03) and (max_tilt < 14.0)
        return {"ok": ok, "dz_m": round(dz, 4), "max_tilt_deg": round(max_tilt, 2)}

    if arch == "A3_articulated_chest":
        # Real MuJoCo 4.1.0 articulated chest opening:
        # Fair open-loop default (when joint unknown/locked) applies standard upward front-edge lid lift (succeeds on hinges!),
        # and success is purely physical (lid opened + base stayed stable — ZERO `j_type_bel == gt_joint` gate, P0-09!)
        bel_js = [e for e in w_bel.interactions if isinstance(e, JointEdge) and e.pair[1].split(".", 1)[0] == target_bel_id]
        gt_js = [e for e in w_gt.interactions if isinstance(e, JointEdge) and e.pair[1].split(".", 1)[0] == target_gt_id]
        if not gt_js:
            return {"ok": False, "reason": "missing_gt_joint"}
        j_type_bel = bel_js[0].joint_type if bel_js else "unknown"
        xml = compile_to_mujoco_xml(w_gt, timestep=0.002, include_floor=False)
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, target_gt_id)
        p_bid = int(model.body_parentid[bid])
        jadr = int(model.body_jntadr[bid])
        qadr = int(model.jnt_qposadr[jadr])
        q0 = float(data.qpos[qadr])
        p_R0 = np.asarray(data.xmat[p_bid], dtype=float).reshape(3, 3).copy() if p_bid > 0 else np.eye(3)
        p_z0 = float(data.xpos[p_bid][2]) if p_bid > 0 else 0.0
        p0 = bel_b.nuxels[0]

        if j_type_bel == "prismatic":
            ax_b = np.asarray(bel_js[0].axis, dtype=float)
            ax_n = float(np.linalg.norm(ax_b))
            ax_u = ax_b / ax_n if ax_n > 1e-6 else np.array([1.0, 0.0, 0.0])
            f_vec = max(bel_mass * g_mag * 1.2, 1.5 + 0.35 * g_mag) * ax_u
            arm_world = np.zeros(3)
        else:
            # Known revolute OR fair unknown-joint open-loop default: pull upward at front +X lid edge!
            f_vec = np.array([0.0, 0.0, max(bel_mass * g_mag * 1.5, 8.0)], dtype=float)
            arm_world = np.array([float(p0.size[0]) * 0.85, 0.0, 0.0])

        base_max_tilt = 0.0
        base_max_dz = 0.0
        for _ in range(200):
            data.xfrc_applied[bid, :3] = f_vec
            data.xfrc_applied[bid, 3:] = np.cross(arm_world, f_vec)
            mujoco.mj_step(model, data)
            if p_bid > 0:
                p_Rc = np.asarray(data.xmat[p_bid], dtype=float).reshape(3, 3)
                bt = float(np.rad2deg(np.arccos(np.clip(float(np.dot(p_Rc[:, 2], p_R0[:, 2])), -1.0, 1.0))))
                base_max_tilt = max(base_max_tilt, bt)
                base_max_dz = max(base_max_dz, abs(float(data.xpos[p_bid][2]) - p_z0))
        dq = abs(float(data.qpos[qadr]) - q0)
        opened = (dq > 0.35) if gt_js[0].joint_type == "revolute" else (dq > 0.04)
        base_stable = (base_max_tilt < 15.0) and (base_max_dz < 0.025)
        ok = bool(opened and base_stable)
        return {
            "ok": ok, "dq": round(dq, 4), "opened": opened, "base_stable": base_stable,
            "base_max_tilt_deg": round(base_max_tilt, 2),
            "bel_joint": j_type_bel, "gt_joint": gt_js[0].joint_type,
        }

    # A4_oil_patch_bounce: 100% REAL MuJoCo 4.1.0 physical rollouts (P0-10 — ZERO parameter-threshold shortcuts!):
    # 1) Belief-MPC Aerial Two-Jaw Bounce Catch: robot mentally simulates drop in its OWN belief world `w_bel`
    #    to predict (z_apex_bel, t_apex_bel), then snaps two physical MuJoCo gripper jaws shut in hidden `w_gt`
    #    and lifts the puck! Succeeds across ALL restitutions e in [0.0, 0.8] when belief matches GT, fails when wrong!
    # 2) If GT has a real oil slick SP, runs real MuJoCo settled containment slide across believed patch;
    #    if GT has a clean dry table (has_sp=False), checks zero hallucinated SP edges!
    gt_sps = [e for e in w_gt.interactions if isinstance(e, SurfacePatchEdge)]
    bel_sps = [e for e in w_bel.interactions if isinstance(e, SurfacePatchEdge)]

    # Task 4a: Belief-MPC Two-Jaw Aerial Bounce Catch in real MuJoCo 4.1.0!
    h_drop = 0.250
    t_fall = math.sqrt(2.0 * h_drop / max(g_mag, 1e-6))
    bel_p0 = bel_b.nuxels[0]
    bel_sx, bel_sz = float(bel_p0.size[0]), float(bel_p0.size[2])

    # Mental simulation purely in `w_bel` (ZERO GT!) to predict bounce apex (z_catch, t_apex)
    w_bel_drop = copy.deepcopy(w_bel)
    w_bel_drop.interactions = [e for e in w_bel_drop.interactions if not isinstance(e, SurfacePatchEdge)]
    b_bm = next(b for b in w_bel_drop.bodies if b.id == target_bel_id)
    b_bm.nuxels[0].pos = np.array([0.0, 0.0, bel_sz + h_drop], dtype=float)
    try:
        m_bm = mujoco.MjModel.from_xml_string(compile_to_mujoco_xml(w_bel_drop, timestep=0.002, include_floor=False))
    except Exception as exc:
        return {"ok": False, "reason": f"belief_mujoco_compile_error:{type(exc).__name__}", "error": str(exc)[:180]}
    d_bm = mujoco.MjData(m_bm)
    bid_bm = mujoco.mj_name2id(m_bm, mujoco.mjtObj.mjOBJ_BODY, target_bel_id)
    hit_bm, z_catch, t_apex = False, bel_sz, t_fall
    for st in range(int(round((t_fall * 2.5) / 0.002))):
        mujoco.mj_step(m_bm, d_bm)
        zb = float(d_bm.xpos[bid_bm][2])
        if (not hit_bm) and d_bm.ncon > 0:
            hit_bm = True
            z_catch = zb
            t_apex = st * 0.002
        elif hit_bm and zb > z_catch:
            z_catch = zb
            t_apex = st * 0.002

    # Execute physical two-jaw aerial catch in hidden GT world `w_gt`!
    w_gt_drop = copy.deepcopy(w_gt)
    w_gt_drop.interactions = [e for e in w_gt_drop.interactions if not isinstance(e, SurfacePatchEdge)]
    b_gd = next(b for b in w_gt_drop.bodies if b.id == target_gt_id)
    gt_sz_p = float(b_gd.nuxels[0].size[2])
    b_gd.nuxels[0].pos = np.array([0.0, 0.0, gt_sz_p + h_drop], dtype=float)
    xml_c = compile_to_mujoco_xml(w_gt_drop, timestep=0.002, include_floor=False)
    gap_open = bel_sx + 0.028
    jaw_xml_c = f"""
    <body name="cj_l" pos="{-gap_open:.4f} 0 {z_catch:.4f}">
      <joint name="cjl_x" type="slide" axis="1 0 0" limited="true" range="0 {gap_open - 0.014:.4f}" damping="14.0"/>
      <joint name="cjl_z" type="slide" axis="0 0 1" damping="12.0"/>
      <inertial pos="0 0 0" mass="0.06" diaginertia="1e-4 1e-4 1e-4"/>
      <geom name="cjl_pad" type="box" size="0.008 0.030 0.014" friction="1.2 0.01 0.001" condim="3" priority="1" solref="0.006 2.5"/>
    </body>
    <body name="cj_r" pos="{gap_open:.4f} 0 {z_catch:.4f}">
      <joint name="cjr_x" type="slide" axis="-1 0 0" limited="true" range="0 {gap_open - 0.014:.4f}" damping="14.0"/>
      <joint name="cjr_z" type="slide" axis="0 0 1" damping="12.0"/>
      <inertial pos="0 0 0" mass="0.06" diaginertia="1e-4 1e-4 1e-4"/>
      <geom name="cjr_pad" type="box" size="0.008 0.030 0.014" friction="1.2 0.01 0.001" condim="3" priority="1" solref="0.006 2.5"/>
    </body>
</worldbody>"""
    m_d = mujoco.MjModel.from_xml_string(xml_c.replace("</worldbody>", jaw_xml_c))
    d_d = mujoco.MjData(m_d)
    bid_d = mujoco.mj_name2id(m_d, mujoco.mjtObj.mjOBJ_BODY, target_gt_id)
    jl_c = mujoco.mj_name2id(m_d, mujoco.mjtObj.mjOBJ_BODY, "cj_l")
    jr_c = mujoco.mj_name2id(m_d, mujoco.mjtObj.mjOBJ_BODY, "cj_r")
    jlx_c = int(m_d.jnt_dofadr[mujoco.mj_name2id(m_d, mujoco.mjtObj.mjOBJ_JOINT, "cjl_x")])
    jlz_c = int(m_d.jnt_dofadr[mujoco.mj_name2id(m_d, mujoco.mjtObj.mjOBJ_JOINT, "cjl_z")])
    jrx_c = int(m_d.jnt_dofadr[mujoco.mj_name2id(m_d, mujoco.mjtObj.mjOBJ_JOINT, "cjr_x")])
    jrz_c = int(m_d.jnt_dofadr[mujoco.mj_name2id(m_d, mujoco.mjtObj.mjOBJ_JOINT, "cjr_z")])
    qjlx_c = int(m_d.jnt_qposadr[mujoco.mj_name2id(m_d, mujoco.mjtObj.mjOBJ_JOINT, "cjl_x")])
    qjrx_c = int(m_d.jnt_qposadr[mujoco.mj_name2id(m_d, mujoco.mjtObj.mjOBJ_JOINT, "cjr_x")])
    qjlz_c = int(m_d.jnt_qposadr[mujoco.mj_name2id(m_d, mujoco.mjtObj.mjOBJ_JOINT, "cjl_z")])
    qjrz_c = int(m_d.jnt_qposadr[mujoco.mj_name2id(m_d, mujoco.mjtObj.mjOBJ_JOINT, "cjr_z")])
    mujoco.mj_forward(m_d, d_d)
    init_cj_pen_m = 0.0
    for ci in range(d_d.ncon):
        con = d_d.contact[ci]
        b1, b2 = int(m_d.geom_bodyid[con.geom1]), int(m_d.geom_bodyid[con.geom2])
        if (b1 in (jl_c, jr_c) and b2 not in (jl_c, jr_c)) or (b2 in (jl_c, jr_c) and b1 not in (jl_c, jr_c)):
            init_cj_pen_m = max(init_cj_pen_m, max(0.0, -float(con.dist)))
    if init_cj_pen_m > 1e-3:
        return {
            "ok": False, "reason": "initial_catch_jaw_penetration",
            "initial_jaw_penetration_mm": round(init_cj_pen_m * 1000.0, 2),
            "aerial_catch_ok": False,
        }
    close_start = max(t_fall + 0.004, t_apex - 0.022)
    lift_start = close_start + 0.080
    t_end_c = lift_start + 0.220
    for st in range(int(round(t_end_c / 0.002))):
        t_now = st * 0.002
        d_d.qfrc_applied[:] = 0.0
        if t_now < close_start:
            d_d.qfrc_applied[jlx_c] = -400.0 * float(d_d.qpos[qjlx_c]) - 15.0 * float(d_d.qvel[jlx_c])
            d_d.qfrc_applied[jrx_c] = -400.0 * float(d_d.qpos[qjrx_c]) - 15.0 * float(d_d.qvel[jrx_c])
            z_ref = 0.0
        else:
            d_d.qfrc_applied[jlx_c] = 30.0
            d_d.qfrc_applied[jrx_c] = 30.0
            z_ref = 0.0 if t_now < lift_start else 0.055 * min(1.0, (t_now - lift_start) / 0.14)
        d_d.qfrc_applied[jlz_c] = 0.06 * g_mag + 600.0 * (z_ref - float(d_d.qpos[qjlz_c])) - 22.0 * float(d_d.qvel[jlz_c])
        d_d.qfrc_applied[jrz_c] = 0.06 * g_mag + 600.0 * (z_ref - float(d_d.qpos[qjrz_c])) - 22.0 * float(d_d.qvel[jrz_c])
        mujoco.mj_step(m_d, d_d)
    jaw_sep = float(d_d.xpos[jr_c][0] - d_d.xpos[jl_c][0]) - 0.016
    has_l = has_r = False
    for ci in range(d_d.ncon):
        con = d_d.contact[ci]
        b1, b2 = int(m_d.geom_bodyid[con.geom1]), int(m_d.geom_bodyid[con.geom2])
        if (b1 == bid_d and b2 == jl_c) or (b2 == bid_d and b1 == jl_c):
            has_l = True
        if (b1 == bid_d and b2 == jr_c) or (b2 == bid_d and b1 == jr_c):
            has_r = True
    z_end_c = float(d_d.xpos[bid_d][2])
    bounce_ok = bool(has_l and has_r and (jaw_sep > 0.055) and (z_end_c > gt_sz_p + 0.035))

    # Task 4b: If GT has a real oil slick SP, run real MuJoCo settled containment slide; else verify zero SP hallucination!
    if not gt_sps:
        slide_ok = bool(len(bel_sps) == 0)
        return {
            "ok": bool(bounce_ok and slide_ok),
            "aerial_catch_ok": bounce_ok,
            "catch_z_end_mm": round(z_end_c * 1000.0, 1),
            "catch_jaw_sep_mm": round(jaw_sep * 1000.0, 1),
            "has_gt_sp": False,
            "slide_ok": slide_ok,
        }

    if not bel_sps:
        return {"ok": False, "aerial_catch_ok": bounce_ok, "has_gt_sp": True, "reason": "no_believed_sp"}
    bel_sp = bel_sps[0]
    bel_sp_mu = float(bel_sp.friction_belief.mean)
    d_target = 0.045
    t_push = 0.12
    mu_b = max(bel_sp_mu, 0.03)
    qa = (t_push * t_push) / max(2.0 * mu_b * g_mag, 1e-6)
    qb = 0.5 * t_push * t_push
    a_net_plan = (-qb + math.sqrt(qb * qb + 4.0 * qa * d_target)) / max(2.0 * qa, 1e-9)
    f_slide = float(bel_mass * (a_net_plan + mu_b * g_mag))
    sp_xy = np.asarray(bel_sp.pos[:2], dtype=float)
    push_dir = np.array([-1.0 if sp_xy[0] >= 0.0 else 1.0, 0.0, 0.0], dtype=float)
    w_sl = copy.deepcopy(w_gt)
    b_sl = next(b for b in w_sl.bodies if b.id == target_gt_id)
    b_sl.nuxels[0].pos[0], b_sl.nuxels[0].pos[1] = float(sp_xy[0]), float(sp_xy[1])
    xml_s = compile_to_mujoco_xml(w_sl, timestep=0.002, include_floor=False)
    m_s = mujoco.MjModel.from_xml_string(xml_s)
    d_s = mujoco.MjData(m_s)
    bid_s = mujoco.mj_name2id(m_s, mujoco.mjtObj.mjOBJ_BODY, target_gt_id)
    for _ in range(15):
        mujoco.mj_step(m_s, d_s)
    p0_sl = d_s.xpos[bid_s].copy()
    gt_sp_xy = np.asarray(gt_sps[0].pos[:2], dtype=float)
    gt_sp_r = float(gt_sps[0].radius_m)
    gt_p0_sl = gt_b.nuxels[0]
    gt_footprint_r = max(float(gt_p0_sl.size[0]), float(gt_p0_sl.size[1]))
    sp_geom_ids = {
        gi for gi in range(m_s.ngeom)
        if (mujoco.mj_id2name(m_s, mujoco.mjtObj.mjOBJ_GEOM, gi) or "").startswith("sp_")
    }
    n_push_steps = int(round(t_push / 0.002))
    dropped_off = False
    sp_contact_steps = 0
    max_coast = int(round((1.4 if g_mag < 3.0 else 0.9) / 0.002))
    for st in range(n_push_steps + max_coast):
        d_s.qfrc_applied[:] = 0.0
        if st < n_push_steps:
            d_s.xfrc_applied[bid_s, :3] = f_slide * push_dir
        else:
            d_s.xfrc_applied[bid_s, :3] = 0.0
        mujoco.mj_step(m_s, d_s)
        for ci in range(d_s.ncon):
            con = d_s.contact[ci]
            g1, g2 = int(con.geom1), int(con.geom2)
            b1, b2 = int(m_s.geom_bodyid[g1]), int(m_s.geom_bodyid[g2])
            if (b1 == bid_s and g2 in sp_geom_ids) or (b2 == bid_s and g1 in sp_geom_ids):
                sp_contact_steps += 1
                break
        if float(d_s.xpos[bid_s][2]) < float(p0_sl[2]) - 0.025:
            dropped_off = True
            break
        if st >= n_push_steps + 25 and float(np.linalg.norm(d_s.cvel[bid_s, 3:5])) < 0.015:
            break
    d_gt_stop = float(np.dot(d_s.xpos[bid_s][:2] - p0_sl[:2], push_dir[:2]))
    v_end_sl = float(np.linalg.norm(d_s.cvel[bid_s, 3:5]))
    settled_sl = bool((not dropped_off) and (v_end_sl < 0.02))
    # Evaluator-only real GT patch contact & footprint containment verification (fixes P0-10A dry-table cheat!)
    start_in_gt_sp = bool(float(np.linalg.norm(p0_sl[:2] - gt_sp_xy)) <= gt_sp_r)
    end_center_dist = float(np.linalg.norm(d_s.xpos[bid_s][:2] - gt_sp_xy))
    end_footprint_in_gt_sp = bool((end_center_dist + gt_footprint_r) <= (gt_sp_r + 0.005))
    slide_ok = bool(
        settled_sl
        and start_in_gt_sp
        and (sp_contact_steps >= 5)
        and end_footprint_in_gt_sp
        and (0.015 <= d_gt_stop <= 0.140)
    )
    return {
        "ok": bool(bounce_ok and slide_ok),
        "aerial_catch_ok": bounce_ok,
        "catch_z_end_mm": round(z_end_c * 1000.0, 1),
        "catch_jaw_sep_mm": round(jaw_sep * 1000.0, 1),
        "has_gt_sp": True,
        "slide_ok": slide_ok,
        "slide_settled": settled_sl,
        "slide_v_end_mps": round(v_end_sl, 4),
        "d_gt_stop_mm": round(d_gt_stop * 1000.0, 1),
        "sp_contact_steps": sp_contact_steps,
        "start_in_gt_sp": start_in_gt_sp,
        "end_footprint_in_gt_sp": end_footprint_in_gt_sp,
        "end_sp_dist_mm": round(end_center_dist * 1000.0, 1),
        "dropped_off": dropped_off,
        "bel_sp_mu": round(bel_sp_mu, 3),
    }


def _extract_key_param_errors(w_gt: NuxelWorld, w_bel: NuxelWorld, arch: str, target_bel_id: str) -> dict[str, float | None]:
    """Compute physical belief errors before/after active probing for transparent scientific reporting (P1)."""
    bel_b = next((b for b in w_bel.bodies if b.id == target_bel_id), None)
    if bel_b is None:
        return {}
    gt_b, dist = _locate_physical_gt_body(w_gt, bel_b)
    if gt_b is None or dist > 0.08:
        return {}
    if arch == "A1_tapered_hollow_vessel":
        gk = float(gt_b.nuxels[0].belief.stiffness_npm.mean)
        bk = float(bel_b.nuxels[0].belief.stiffness_npm.mean)
        return {"stiffness_rel_err": round(abs(bk - gk) / max(gk, 1.0), 4)}
    if arch == "A2_bent_handle_eccentric":
        return {"com_err_mm": round(float(np.linalg.norm(bel_b.com_world()[:2] - gt_b.com_world()[:2])) * 1000.0, 2)}
    if arch == "A3_articulated_chest":
        gjs = [e for e in w_gt.interactions if isinstance(e, JointEdge)]
        bjs = [e for e in w_bel.interactions if isinstance(e, JointEdge)]
        hit = 1.0 if (gjs and bjs and gjs[0].joint_type == bjs[0].joint_type) else 0.0
        return {"joint_type_ok": hit}
    ge = float(gt_b.nuxels[0].belief.restitution.mean)
    be = float(bel_b.nuxels[0].belief.restitution.mean)
    gsps = [e for e in w_gt.interactions if isinstance(e, SurfacePatchEdge)]
    bsps = [e for e in w_bel.interactions if isinstance(e, SurfacePatchEdge)]
    sp_mu_err = (
        abs(float(bsps[0].friction_belief.mean) - float(gsps[0].friction_belief.mean))
        if (gsps and bsps) else None
    )
    return {
        "restitution_e_err": round(abs(be - ge), 4),
        "sp_mu_err": round(sp_mu_err, 4) if sp_mu_err is not None else None,
    }


def _safe_downstream_manip(w_gt: NuxelWorld, w_bel: NuxelWorld, arch: str, target_bel_id: str) -> dict[str, Any]:
    """Per-sample exception-safe wrapper around MuJoCo manipulation rollout (fixes P1-04 crash risk!)."""
    try:
        return _run_downstream_manip_in_gt_mujoco(w_gt, w_bel, arch, target_bel_id)
    except Exception as exc:
        return {"ok": False, "reason": f"mujoco_exception:{type(exc).__name__}", "error": str(exc)[:180]}


def _compute_a4_train_empirical_mean(tr_recs: list[dict], n_scale: int) -> dict[str, Any]:
    """Compute exact A4 empirical training means over `tr_recs[:n_scale]` (all A4 for restitution, has_sp=True for sp_mu)."""
    sub = tr_recs[:n_scale]
    e_vals: list[float] = []
    sp_mu_vals: list[float] = []
    for rec in sub:
        if rec.get("archetype") != "A4_oil_patch_bounce":
            continue
        objs = rec.get("meta", {}).get("objects", [])
        if objs and "restitution" in objs[0]:
            e_vals.append(float(objs[0]["restitution"]))
        if rec.get("meta", {}).get("has_sp") and rec.get("meta", {}).get("sp") is not None:
            sp_mu_vals.append(float(rec["meta"]["sp"]["mu"]))
    if not e_vals or not sp_mu_vals:
        raise RuntimeError(f"Insufficient A4 training samples in first {n_scale} records (e={len(e_vals)}, sp={len(sp_mu_vals)})")
    return {
        "n_train_scale": int(n_scale),
        "n_a4_total": len(e_vals),
        "n_a4_with_sp": len(sp_mu_vals),
        "restitution_mean": round(float(np.mean(e_vals)), 6),
        "sp_mu_cond_mean": round(float(np.mean(sp_mu_vals)), 6),
    }


def _eval_mode2_closed_loop(
    te_recs: list[dict],
    preds_c0: list[dict],
    train_empirical_meta: dict[str, Any],
    expected_n_scale: int | None = None,
) -> dict[str, Any]:
    """End-to-End Closed-Loop Evaluation on REAL VLM Vision-Only C0 Outputs (Linux MuJoCo 4.1.0).

    Scope note: VLM C0 initialization and probe channel selection receive zero GT pose input;
    probe execution uses nearest-GT-body target association (`<=80 mm` reachability gate) with
    simulator-assisted execution on A1 pinch geometry and A2 downstream state feedback.
    """
    from scipy.stats import binomtest

    if not isinstance(train_empirical_meta, dict):
        raise ValueError("train_empirical_meta is required (no silent hardcoded fallback)")
    req_emp_keys = ("n_train_scale", "n_a4_total", "n_a4_with_sp", "restitution_mean", "sp_mu_cond_mean")
    missing_emp = [k for k in req_emp_keys if k not in train_empirical_meta or train_empirical_meta[k] is None]
    if missing_emp:
        raise ValueError(f"train_empirical_meta missing required keys: {missing_emp}")
    if expected_n_scale is not None and int(train_empirical_meta["n_train_scale"]) != int(expected_n_scale):
        raise ValueError(
            f"train_empirical_meta scale mismatch: got {train_empirical_meta['n_train_scale']} vs expected {expected_n_scale}"
        )

    aligned = _align_preds_by_id(te_recs, preds_c0)
    rows: list[dict[str, Any]] = []
    patch_bytes_list: list[int] = []
    single_patch_bytes_list: list[int] = []
    # Six fixed-prior baselines on A4 (C0 midpoint, scale-matched training-split empirical mean, and 4 bimodal corner presets)
    emp_e = float(train_empirical_meta["restitution_mean"])
    emp_mu = float(train_empirical_meta["sp_mu_cond_mean"])
    a4_fixed_priors = {
        "c0_midpoint_e032_mu034": (0.32, 0.34),
        "train_empirical_mean_scale_matched": (emp_e, emp_mu),
        "dead_slick_e010_mu008": (0.10, 0.08),
        "dead_matte_e010_mu053": (0.10, 0.53),
        "bouncy_slick_e055_mu008": (0.55, 0.08),
        "bouncy_matte_e055_mu053": (0.55, 0.53),
    }
    a4_fixed_hits: dict[str, int] = {k: 0 for k in a4_fixed_priors}
    a4_total_n = 0

    for idx, (rec, pitem) in enumerate(aligned):
        arch = rec["archetype"]
        if arch == "A4_oil_patch_bounce":
            a4_total_n += 1
        w_gt = decode_world_codec(rec["targets"]["v20_full"], codec="full_decimal_anchored", strict=True)
        txt_c0 = str(pitem["prediction"]).strip()
        try:
            w_raw = decode_world_codec(txt_c0, codec="full_decimal_anchored", strict=True)
            init_tok = encode_world_codec(w_raw, codec="full_decimal_anchored", canonicalize=True)
            w_init = decode_world_codec(init_tok, codec="full_decimal_anchored", strict=True)
            vlm_valid = True
        except Exception:
            rows.append({
                "id": rec["id"], "archetype": arch, "vlm_valid": False,
                "probe_safe": False, "no_physical_accident": False,
                "n_probes_planned": 0, "n_probes_attempted": 0, "n_probes_executed": 0, "n_probes_executed_safe": 0,
                "n_probes_abstained": 0, "n_probe_exceptions": 0,
                "open_loop_ok": False, "closed_loop_ok": False, "patch_bytes": 0,
            })
            continue

        # Infer target body & channels 100% from VLM's predicted belief world `w_init` (ZERO GT lookup!)
        pr_bid, channels = _infer_target_and_channels_from_belief(w_init)
        if pr_bid is None:
            rows.append({
                "id": rec["id"], "archetype": arch, "vlm_valid": True,
                "probe_safe": False, "no_physical_accident": False,
                "n_probes_planned": 0, "n_probes_attempted": 0, "n_probes_executed": 0, "n_probes_executed_safe": 0,
                "n_probes_abstained": 0, "n_probe_exceptions": 0,
                "open_loop_ok": False, "closed_loop_ok": False, "patch_bytes": 0,
            })
            continue

        # 1) Arm A: VLM-Only Open-Loop (starts from exact `w_init`, identical to Arm B!)
        w_open = copy.deepcopy(w_init)
        init_b = next((b for b in w_init.bodies if b.id == pr_bid), None)
        _, init_reach_d = _locate_physical_gt_body(w_gt, init_b) if init_b is not None else (None, None)
        c0_pos_err_mm = round(float(init_reach_d) * 1000.0, 4) if init_reach_d is not None and math.isfinite(init_reach_d) else None
        err_before = _extract_key_param_errors(w_gt, w_open, arch, pr_bid)
        res_open = _safe_downstream_manip(w_gt, w_open, arch, pr_bid)

        # Fixed-prior baselines on A4 (identical VLM C0 visual geometry, zero active probing, P0-10B!)
        if arch == "A4_oil_patch_bounce":
            for fk, (fe, fmu) in a4_fixed_priors.items():
                w_fp = copy.deepcopy(w_init)
                fb = next((b for b in w_fp.bodies if b.id == pr_bid), None)
                if fb is not None:
                    fb.nuxels[0].belief.restitution.mean = fe
                    for e_sp in w_fp.interactions:
                        if isinstance(e_sp, SurfacePatchEdge):
                            e_sp.friction_belief.mean = fmu
                    if _safe_downstream_manip(w_gt, w_fp, arch, pr_bid).get("ok"):
                        a4_fixed_hits[fk] += 1

        # 2) Arm B: VLM + Nuxel v2.0 CBF Active Probing + Replayable TokenPatch!
        w_patched = copy.deepcopy(w_init)
        cur_tok = init_tok
        before_sha = hashlib.sha256(cur_tok.encode("utf-8")).hexdigest()[:16]
        all_safe = True
        n_planned = n_attempted = n_executed = n_executed_safe = n_abstained = n_exceptions = 0
        tot_patch_b = 0
        replay_patches: list[str] = []

        for ch in channels:
            n_planned += 1
            try:
                cur_bel_b = next((b for b in w_patched.bodies if b.id == pr_bid), None)
                if cur_bel_b is None:
                    n_exceptions += 1
                    all_safe = False
                    break
                gt_match, reach_d = _locate_physical_gt_body(w_gt, cur_bel_b)
                if gt_match is None or reach_d > 0.08:
                    n_abstained += 1
                    continue
                gt_bid_phys = gt_match.id

                if ch == "surface_patch":
                    bel_sps = [e for e in w_patched.interactions if isinstance(e, SurfacePatchEdge)]
                    if not bel_sps:
                        n_abstained += 1
                        continue
                    sp_xy = bel_sps[0].pos[:2].copy()
                    w_sp_bel = copy.deepcopy(w_patched)
                    w_sp_gt = copy.deepcopy(w_gt)
                    b_pb = next(b for b in w_sp_bel.bodies if b.id == pr_bid)
                    b_pg = next(b for b in w_sp_gt.bodies if b.id == gt_bid_phys)
                    b_pb.nuxels[0].pos[0], b_pb.nuxels[0].pos[1] = float(sp_xy[0]), float(sp_xy[1])
                    b_pg.nuxels[0].pos[0], b_pg.nuxels[0].pos[1] = float(sp_xy[0]), float(sp_xy[1])
                    plan = plan_safe_probe(w_sp_bel, body_id=pr_bid, channel="surface_patch", k_safe=2.0, timestep=0.002)
                    if plan.abstained:
                        n_abstained += 1
                        continue
                    n_attempted += 1
                    plan_gt = copy.deepcopy(plan)
                    plan_gt.body_id = gt_bid_phys
                    obs = execute_probe_in_mujoco(w_sp_gt, plan_gt, timestep=0.002, sensor_noise_scale=1.0, seed=idx + 300)
                    n_executed += 1
                else:
                    plan = plan_safe_probe(w_patched, body_id=pr_bid, channel=ch, k_safe=2.0, timestep=0.002)
                    if plan.abstained:
                        n_abstained += 1
                        continue
                    n_attempted += 1
                    plan_gt = copy.deepcopy(plan)
                    plan_gt.body_id = gt_bid_phys
                    obs = execute_probe_in_mujoco(w_gt, plan_gt, timestep=0.002, sensor_noise_scale=1.0, seed=idx + 100)
                    n_executed += 1

                if obs.crushed or obs.toppled or not obs.safety_confirmed:
                    all_safe = False
                else:
                    n_executed_safe += 1
                obs_for_vlm = copy.deepcopy(obs)
                obs_for_vlm.probe = plan
                # Atomic TokenPatch commit on clone first so w_patched & cur_tok NEVER diverge on patch replay error (P1-04!)
                w_cand = copy.deepcopy(w_patched)
                patch = ingest_interaction(
                    w_cand, obs_for_vlm, in_place=True, codec="full_decimal_anchored", canonicalize_diff=True,
                )
                if patch.unified_patch:
                    patched_tok = apply_unified_token_patch(cur_tok, patch.unified_patch)
                    w_replayed = decode_world_codec(patched_tok, codec="full_decimal_anchored", strict=True)
                    w_patched = w_replayed
                    cur_tok = patched_tok
                    pb_len = len(patch.unified_patch.encode("utf-8"))
                    tot_patch_b += pb_len
                    single_patch_bytes_list.append(pb_len)
                    replay_patches.append(patch.unified_patch)
                    pr_bid_new, _ = _infer_target_and_channels_from_belief(w_patched)
                    if pr_bid_new is not None:
                        pr_bid = pr_bid_new
            except Exception:
                n_exceptions += 1
                all_safe = False

        after_sha = hashlib.sha256(cur_tok.encode("utf-8")).hexdigest()[:16]
        err_after = _extract_key_param_errors(w_gt, w_patched, arch, pr_bid)
        res_closed = _safe_downstream_manip(w_gt, w_patched, arch, pr_bid)
        patch_bytes_list.append(tot_patch_b)
        # Require at least one executed probe for `probe_safe` (all-abstain is NEVER counted as executed-safe, P1-05!)
        exec_and_safe = bool((n_executed > 0) and all_safe and (n_exceptions == 0))
        rows.append({
            "id": rec["id"],
            "archetype": arch,
            "vlm_valid": vlm_valid,
            "probe_safe": exec_and_safe,
            "no_physical_accident": bool(all_safe and (n_exceptions == 0)),
            "n_probes_planned": n_planned,
            "n_probes_attempted": n_attempted,
            "n_probes_executed": n_executed,
            "n_probes_executed_safe": n_executed_safe,
            "n_probes_abstained": n_abstained,
            "n_probe_exceptions": n_exceptions,
            "open_loop_ok": bool(res_open["ok"]),
            "closed_loop_ok": bool(res_closed["ok"]) and exec_and_safe,
            "manip_only_ok": bool(res_closed["ok"]),
            "c0_pos_err_mm": c0_pos_err_mm,
            "patch_bytes": int(tot_patch_b),
            "before_sha16": before_sha,
            "after_sha16": after_sha,
            "err_before": err_before,
            "err_after": err_after,
            "replay_patches": replay_patches,
            "open_detail": res_open,
            "closed_detail": res_closed,
        })

    n = len(rows)
    op = [r["open_loop_ok"] for r in rows]
    cl = [r["closed_loop_ok"] for r in rows]
    b10 = sum(1 for c, o in zip(cl, op) if c and not o)
    b01 = sum(1 for c, o in zip(cl, op) if (not c) and o)
    p_mc = float(binomtest(min(b10, b01), b10 + b01, 0.5).pvalue) if (b10 + b01) > 0 else 1.0

    # Archetype-stratified paired bootstrap 95% CI on closed - open delta (P1)
    rng = np.random.default_rng(2026)
    arch_indices = {a: [i for i, r in enumerate(rows) if r["archetype"] == a] for a in V20_ARCHETYPES}
    diffs = np.array([float(c) - float(o) for c, o in zip(cl, op)], dtype=float)
    boots: list[float] = []
    for _ in range(5000):
        samp: list[int] = []
        for a in V20_ARCHETYPES:
            idxs = arch_indices[a]
            if idxs:
                samp.extend(int(idxs[int(k)]) for k in rng.integers(0, len(idxs), size=len(idxs)))
        boots.append(float(np.mean(diffs[samp])) * 100.0 if samp else 0.0)
    ci95 = [round(float(np.percentile(boots, 2.5)), 2), round(float(np.percentile(boots, 97.5)), 2)]

    tot_pl = sum(r["n_probes_planned"] for r in rows)
    tot_att = sum(r["n_probes_attempted"] for r in rows)
    tot_ex = sum(r["n_probes_executed"] for r in rows)
    tot_ex_safe = sum(r["n_probes_executed_safe"] for r in rows)
    tot_ex_unsafe = tot_ex - tot_ex_safe
    tot_ab = sum(r["n_probes_abstained"] for r in rows)
    tot_exc = sum(r["n_probe_exceptions"] for r in rows)
    worlds_valid = sum(1 for r in rows if r["vlm_valid"])
    worlds_exec_any = sum(1 for r in rows if r["n_probes_executed"] > 0)
    worlds_valid_zero_exec = sum(1 for r in rows if r["vlm_valid"] and r["n_probes_executed"] == 0)

    by_arch = {}
    for arch in V20_ARCHETYPES:
        ar = [r for r in rows if r["archetype"] == arch]
        eb_keys = sorted({k for r in ar for k in r.get("err_before", {})})
        param_delta = {}
        for ek in eb_keys:
            vb = [r["err_before"][ek] for r in ar if r.get("err_before", {}).get(ek) is not None]
            va = [r["err_after"][ek] for r in ar if r.get("err_after", {}).get(ek) is not None]
            param_delta[ek] = {
                "before_mean": round(float(np.mean(vb)), 4) if vb else None,
                "after_mean": round(float(np.mean(va)), 4) if va else None,
            }
        a_ex = sum(r["n_probes_executed"] for r in ar)
        a_ex_s = sum(r["n_probes_executed_safe"] for r in ar)
        a_open_n = sum(1 for r in ar if r["open_loop_ok"])
        a_closed_n = sum(1 for r in ar if r["closed_loop_ok"])
        a_manip_n = sum(1 for r in ar if r.get("manip_only_ok", False))
        a_safe_w_n = sum(1 for r in ar if r["probe_safe"])
        by_arch[arch] = {
            "n": len(ar),
            "vlm_valid_n": sum(1 for r in ar if r["vlm_valid"]),
            "vlm_valid_pct": round(100.0 * sum(r["vlm_valid"] for r in ar) / max(len(ar), 1), 1),
            "world_executed_any_probe_n": sum(1 for r in ar if r["n_probes_executed"] > 0),
            "world_executed_any_probe_pct": round(100.0 * sum(r["n_probes_executed"] > 0 for r in ar) / max(len(ar), 1), 1),
            "probes_executed": a_ex,
            "probes_executed_safe": a_ex_s,
            "probes_executed_unsafe": a_ex - a_ex_s,
            "executed_probe_safety_pct": round(100.0 * a_ex_s / max(a_ex, 1), 1) if a_ex else None,
            "probe_safe_worlds_n": a_safe_w_n,
            "probe_safe_pct": round(100.0 * a_safe_w_n / max(len(ar), 1), 1),
            "open_loop_ok_n": a_open_n,
            "open_loop_pct": round(100.0 * a_open_n / max(len(ar), 1), 1),
            "closed_loop_ok_n": a_closed_n,
            "closed_loop_pct": round(100.0 * a_closed_n / max(len(ar), 1), 1),
            "manip_only_ok_n": a_manip_n,
            "manip_only_pct": round(100.0 * a_manip_n / max(len(ar), 1), 1),
            "param_before_after": param_delta,
        }

    a4_rows = [r for r in rows if r["archetype"] == "A4_oil_patch_bounce"]
    a4_c0_valid = [r["c0_pos_err_mm"] for r in a4_rows if r.get("c0_pos_err_mm") is not None]
    a4_c0_exec = [r["c0_pos_err_mm"] for r in a4_rows if r["n_probes_executed"] > 0 and r.get("c0_pos_err_mm") is not None]
    a4_c0_safe = [r["c0_pos_err_mm"] for r in a4_rows if r["probe_safe"] and r.get("c0_pos_err_mm") is not None]
    a4_c0_unsafe = [r["c0_pos_err_mm"] for r in a4_rows if (r["n_probes_executed"] > 0 and not r["probe_safe"]) and r.get("c0_pos_err_mm") is not None]
    open_ok_n = sum(1 for x in op if x)
    closed_ok_n = sum(1 for x in cl if x)
    manip_ok_n = sum(1 for r in rows if r.get("manip_only_ok", False))
    probe_safe_w_n = sum(1 for r in rows if r["probe_safe"])

    return {
        "n_test": n,
        "vlm_c0_valid_pct": round(100.0 * worlds_valid / max(n, 1), 1),
        "world_executed_any_probe_pct": round(100.0 * worlds_exec_any / max(n, 1), 1),
        "executed_probe_safety_pct": round(100.0 * tot_ex_safe / max(tot_ex, 1), 1) if tot_ex else None,
        "world_probe_safe_all_n": probe_safe_w_n,
        "world_probe_safe_all_pct": round(100.0 * probe_safe_w_n / max(n, 1), 1),
        "probe_safety_pct": round(100.0 * probe_safe_w_n / max(n, 1), 1),
        "probe_telemetry": {
            "planned": tot_pl,
            "attempted": tot_att,
            "executed": tot_ex,
            "executed_safe": tot_ex_safe,
            "executed_unsafe": tot_ex_unsafe,
            "abstained": tot_ab,
            "exceptions": tot_exc,
            "worlds_valid": worlds_valid,
            "worlds_executed_any_probe": worlds_exec_any,
            "worlds_valid_zero_executed": worlds_valid_zero_exec,
            "executed_pct": round(100.0 * tot_ex / max(tot_pl, 1), 1),
            "executed_safe_pct": round(100.0 * tot_ex_safe / max(tot_ex, 1), 1) if tot_ex else None,
            "abstained_pct": round(100.0 * tot_ab / max(tot_pl, 1), 1),
            "exception_pct": round(100.0 * tot_exc / max(tot_pl, 1), 1),
        },
        "vlm_open_loop_manip_n": open_ok_n,
        "vlm_open_loop_manip_pct": round(100.0 * open_ok_n / max(n, 1), 1),
        "vlm_closed_loop_manip_n": closed_ok_n,
        "vlm_closed_loop_manip_pct": round(100.0 * closed_ok_n / max(n, 1), 1),
        "vlm_manip_only_n": manip_ok_n,
        "vlm_manip_only_pct": round(100.0 * manip_ok_n / max(n, 1), 1),
        "vlm_closed_minus_open_exact_pp": round(100.0 * (closed_ok_n - open_ok_n) / max(n, 1), 2),
        "a4_empirical_mean_meta": train_empirical_meta,
        "a4_fixed_prior_baselines_pct": {
            fk: round(100.0 * hits / max(a4_total_n, 1), 1) for fk, hits in a4_fixed_hits.items()
        },
        "a4_c0_pos_mae_mm": {
            "valid_n": len(a4_c0_valid),
            "valid_mean": round(float(np.mean(a4_c0_valid)), 2) if a4_c0_valid else None,
            "executed_n": len(a4_c0_exec),
            "executed_mean": round(float(np.mean(a4_c0_exec)), 2) if a4_c0_exec else None,
            "safe_n": len(a4_c0_safe),
            "safe_mean": round(float(np.mean(a4_c0_safe)), 2) if a4_c0_safe else None,
            "unsafe_n": len(a4_c0_unsafe),
            "unsafe_mean": round(float(np.mean(a4_c0_unsafe)), 2) if a4_c0_unsafe else None,
        },
        "paired_mcnemar_closed_vs_open": {"closed_only": b10, "open_only": b01, "p_exact": p_mc, "stratified_delta_ci95_pct": ci95},
        "median_patch_bytes": float(np.median(patch_bytes_list)) if patch_bytes_list else 0.0,
        "median_patch_bytes_n_worlds": len(patch_bytes_list),
        "single_patch_median_bytes": float(np.median(single_patch_bytes_list)) if single_patch_bytes_list else 0.0,
        "single_patch_count": len(single_patch_bytes_list),
        "by_archetype": by_arch,
        "rows": rows,
    }


def run_cpu_eval_all(out_root: Path, scales: list[int]) -> dict[str, Any]:
    from nuxel.bridges.mujoco_bridge import MuJoCoVerifier

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    tr_path = out_root / "data" / "v20_train_2400.jsonl"
    tr_sha = sha256_file(tr_path)
    tr_recs = _load_jsonl(tr_path)
    te_path = out_root / "data" / "v20_test_120.jsonl"
    te_sha = sha256_file(te_path)
    te_recs = _load_jsonl(te_path)
    verifier = MuJoCoVerifier()

    tr_sum_path = out_root / "v20_vlm_train_summary.json"
    tr_script_sha = None
    if tr_sum_path.exists():
        tr_script_sha = json.loads(tr_sum_path.read_text(encoding="utf-8")).get("provenance", {}).get("script_sha256")

    report: dict[str, Any] = {
        "test_sha256": te_sha,
        "train_sha256": tr_sha,
        "eval_script_sha256": sha256_file(Path(__file__)),
        "train_summary_script_sha256": tr_script_sha,
        "scales_mode1": {},
        "closed_loop_mode2": {},
    }
    for n_scale in scales:
        pred_path = out_root / "preds" / f"v20_4B_mm_anchored_N{n_scale}.json"
        if not pred_path.exists():
            raise FileNotFoundError(f"Missing expected predictions file: {pred_path} (no silent skip, P1!)")
        blob = json.loads(pred_path.read_text(encoding="utf-8"))
        # Verify prediction provenance matches BOTH current test and train JSONLs (P1-03!)
        pred_te_sha = blob.get("provenance", {}).get("test_sha256")
        if pred_te_sha != te_sha:
            raise RuntimeError(f"Prediction provenance test_sha256 mismatch in {pred_path}: {pred_te_sha} vs {te_sha}")
        pred_tr_sha = blob.get("provenance", {}).get("train_sha256")
        if pred_tr_sha != tr_sha:
            raise RuntimeError(f"Prediction provenance train_sha256 mismatch in {pred_path}: {pred_tr_sha} vs {tr_sha}")
        m1 = _eval_mode1_one_scale(te_recs, blob["v20_full"]["predictions"], verifier)
        report["scales_mode1"][str(n_scale)] = m1
        print(f"[EVAL Mode 1 | N={n_scale}]", json.dumps({k: v for k, v in m1.items() if k != "by_archetype"}, indent=2), flush=True)

        emp_meta = _compute_a4_train_empirical_mean(tr_recs, n_scale)
        m2 = _eval_mode2_closed_loop(
            te_recs,
            blob["v20_c0_neutral"]["predictions"],
            train_empirical_meta=emp_meta,
            expected_n_scale=n_scale,
        )
        report["closed_loop_mode2"][str(n_scale)] = {k: v for k, v in m2.items() if k != "rows"}
        (out_root / f"closed_loop_rows_N{n_scale}.json").write_text(json.dumps(m2["rows"], indent=2), encoding="utf-8")
        print(f"[EVAL Mode 2 Closed-Loop | N={n_scale}]", json.dumps(report["closed_loop_mode2"][str(n_scale)], indent=2), flush=True)

    out_path = out_root / "v20_vlm_scaling_eval.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[V20 EVAL DONE] Saved -> {out_path}", flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Bench-V2-VLM: Nuxel v2.0 Single-GPU VLM Scaling & Closed-Loop Probing")
    ap.add_argument("--mode", choices=("train", "eval"), required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--out-root", type=Path, default=Path("results_v20_gpu/v20_vlm_scaling"))
    ap.add_argument("--scales", type=int, nargs="+", default=[600, 1200, 2400])
    args = ap.parse_args()

    if args.mode == "train":
        run_gpu_train_scaling(args.gpu, args.out_root, args.scales)
    else:
        run_cpu_eval_all(args.out_root, args.scales)


if __name__ == "__main__":
    main()
