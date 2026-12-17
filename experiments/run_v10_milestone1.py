"""Nuxel v1.0 Milestone 1 Surgical Upgrades:
1) `v10_4B_mo_anchored_N4000`: Re-train 4B Multi-Object (K=1..6, N=4,000) with v1.0 `full_decimal_anchored`
   inline spatial-anchor joints and test zero-shot extrapolation on frozen K=1,2,4,6,8 + fresh K=10.
2) `v10_4B_mm_grounded_v1`: Gentle anti-prior consolidation on top of v0.7 `4B MM N=9,600` (2.58 mm PosMAE)
   mixing 85% clean dual-view + 15% cross-paired RGB-distractor examples to restore RGB-Shuffle >= 97%
   without degrading millimeter positioning.
3) `v10_8B_mm_lr5e5_N4800` (optional `--with-8b-check`): Single-point 8B MM LR diagnostic (peak_lr=5e-5).

STRICT GPU SAFETY: Refuses to start unless a verified-free single RTX 4090 (<500 MiB used, no external compute
apps) is explicitly pinned via `NUXEL_GPU_UUID` or auto-selected via `--auto-free-gpu`.
"""

from __future__ import annotations

import os
import subprocess
import sys


def _pick_verified_free_gpu() -> str:
    req = os.environ.get("NUXEL_GPU_UUID", "").strip()
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,memory.used,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=10,
    ).strip()
    apps_out = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader,nounits"],
        text=True,
        timeout=10,
    ).strip()
    busy_uuids = {ln.split(",")[0].strip() for ln in apps_out.splitlines() if ln.strip()}
    free_list: list[tuple[int, str, int, int]] = []
    for ln in out.splitlines():
        if not ln.strip():
            continue
        idx_s, uuid, mem_s, _tot_s, util_s = [x.strip() for x in ln.split(",")]
        mem_mib, util = int(mem_s), int(util_s)
        is_free = (mem_mib < 500) and (util < 10) and (uuid not in busy_uuids)
        if req and uuid == req:
            if not is_free:
                raise RuntimeError(
                    f"Requested NUXEL_GPU_UUID={req} is NOT free (mem={mem_mib} MiB, util={util}%, busy={uuid in busy_uuids}). Aborting."
                )
            return uuid
        if is_free:
            free_list.append((int(idx_s), uuid, mem_mib, util))
    if req:
        raise RuntimeError(f"Requested NUXEL_GPU_UUID={req} not found in nvidia-smi.")
    if not free_list:
        raise RuntimeError(
            "NO completely free RTX 4090 GPU available right now (<500 MiB & 0 compute apps). Refusing to interfere."
        )
    # Prefer highest-index free GPU (e.g. GPU 3 or GPU 1)
    free_list.sort(key=lambda t: t[0], reverse=True)
    return free_list[0][1]


if "--dry-check-only" not in sys.argv:
    _CHOSEN_UUID = _pick_verified_free_gpu()
    os.environ["NUXEL_GPU_UUID"] = _CHOSEN_UUID
    os.environ["CUDA_VISIBLE_DEVICES"] = _CHOSEN_UUID
else:
    os.environ.setdefault("NUXEL_GPU_UUID", "GPU-00000000-0000-0000-0000-000000000000")

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from nuxel import NuxelWorld, encode_world_codec
from nuxel.v06_stats import sha256_file, stable_seed
from nuxel.v07_scaling import generate_v07_multiobj_corpus, get_v07_system_prompt


def _load_jsonl(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def _write_jsonl(path: Path, recs: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _add_anchored_target(rec: dict) -> dict:
    out = dict(rec)
    targets = dict(rec.get("targets", {}))
    if "full_decimal_anchored" not in targets:
        w = NuxelWorld.from_nuxir(rec["nuxir_json"], fmt="json")
        targets["full_decimal_anchored"] = encode_world_codec(
            w, "full_decimal_anchored", canonicalize=True, canon_mode="closest_identity"
        )
    out["targets"] = targets
    return out


def _make_rgb_distractor_record(img_rec: dict, text_rec: dict) -> dict:
    """Exact cross-modal grounding augmentation: combine `img_rec` RGB images + 3D geometry/poses/cavities
    with `text_rec` text prompt + non-visual gravity/material beliefs (matching object count).
    Teaches the VLM cleanly that 3D geometry comes 100% from RGB pixels while non-visual physics come from text.
    """
    import copy
    w_img = NuxelWorld.from_nuxir(img_rec["nuxir_json"], fmt="json")
    w_txt = NuxelWorld.from_nuxir(text_rec["nuxir_json"], fmt="json")
    dyn_img = [b for b in w_img.bodies if b.regime != "fixed"]
    dyn_txt = [b for b in w_txt.bodies if b.regime != "fixed"]
    if len(dyn_img) != len(dyn_txt):
        return img_rec
    w_hyb = copy.deepcopy(w_img)
    w_hyb.field = copy.deepcopy(w_txt.field)
    hyb_dyn = [b for b in w_hyb.bodies if b.regime != "fixed"]
    for b_h, b_t in zip(hyb_dyn, dyn_txt):
        b_h.regime = b_t.regime
        ref_t = next((p for p in b_t.nuxels if p.sign >= 0), b_t.nuxels[0])
        for p_h in b_h.nuxels:
            if p_h.sign >= 0:
                p_h.belief = copy.deepcopy(ref_t.belief)
            else:
                p_h.belief.friction = copy.deepcopy(ref_t.belief.friction)
                p_h.belief.stiffness_npm = copy.deepcopy(ref_t.belief.stiffness_npm)
                p_h.belief.yield_force_n = copy.deepcopy(ref_t.belief.yield_force_n)
    out = dict(img_rec)
    out["prompt"] = text_rec["prompt"]
    out["targets"] = dict(img_rec.get("targets", {}))
    out["targets"]["full_decimal"] = encode_world_codec(
        w_hyb, "full_decimal", canonicalize=True, canon_mode="closest_identity"
    )
    return out


def run_mo_anchored(v07_root: Path, out_root: Path) -> dict[str, Any]:
    import bitsandbytes as bnb
    import torch
    from experiments.run_v07_scaling import (
        GPU1_UUID,
        UUIDScopedGPUMonitor,
        _lr_multiplier,
        _seed_all,
        _sup_only_loss_sum,
        assert_single_gpu_uuid,
        attach_and_audit_lora,
        collate_text_batch,
        compute_val_ood_nll,
        encode_text_example,
        generate_text_batched_fa2,
        load_base_and_processor,
    )

    run_id = "v10_4B_mo_anchored_N4000"
    done_path = out_root / "runs" / f"{run_id}.done.json"
    if done_path.exists():
        print(f"[SKIP COMPLETED] {run_id}", flush=True)
        return json.loads(done_path.read_text(encoding="utf-8"))

    assert_single_gpu_uuid(GPU1_UUID)
    _seed_all(42)
    data_dir = v07_root / "data"
    out_root.mkdir(parents=True, exist_ok=True)
    for sub in ("runs", "preds", "adapters", "logs", "data"):
        (out_root / sub).mkdir(parents=True, exist_ok=True)

    # Ensure K=10 extreme zero-shot test suite exists (50 MuJoCo-verified worlds)
    k10_path = out_root / "data" / "mo_test_k10_50.jsonl"
    if not k10_path.exists():
        print("[v1.0] Generating 50 MuJoCo-verified K=10 zero-shot multi-object stress worlds...", flush=True)
        tr_shas = {r["canonical_nuxir_sha256"] for r in _load_jsonl(data_dir / "mo_train_4000.jsonl")}
        k10_recs, k10_stats = generate_v07_multiobj_corpus(
            counts_by_k={10: 50}, split="test", seed=71000, verify_with_mujoco=True,
            exclude_canonical_shas=tr_shas, n_workers=16,
        )
        k10_recs = [_add_anchored_target(r) for r in k10_recs]
        _write_jsonl(k10_path, k10_recs)
        print(f"[v1.0] K=10 suite ready: {k10_stats}", flush=True)
    else:
        k10_recs = _load_jsonl(k10_path)

    print(f"[v1.0] Re-encoding frozen v0.7 MO corpus (N=4,000) to `full_decimal_anchored`...", flush=True)
    raw_tr = [_add_anchored_target(r) for r in _load_jsonl(data_dir / "mo_train_4000.jsonl")]
    val_recs = [_add_anchored_target(r) for r in _load_jsonl(data_dir / "val_mo_ood_80.jsonl")]
    mo_test_500 = [_add_anchored_target(r) for r in _load_jsonl(data_dir / "mo_test_500.jsonl")]

    order = np.random.default_rng(stable_seed("v07_order", "mo", 4000, 42)).permutation(4000)
    ordered_recs = [raw_tr[int(i)] for i in order]
    sys_p = get_v07_system_prompt("full_decimal_anchored", "text")

    mon = UUIDScopedGPUMonitor(out_root / "logs" / f"gpu_monitor_{run_id}.log", GPU1_UUID)
    mon.start()
    t0 = time.perf_counter()
    try:
        base, processor = load_base_and_processor("4B")
        model, lora_audit = attach_and_audit_lora(base, vit_last4=False, lora_dropout=0.05)
        trainable = [p for p in model.parameters() if p.requires_grad]
        opt = bnb.optim.AdamW8bit(trainable, lr=2.0e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)

        enc_all = [
            encode_text_example(processor.tokenizer, sys_p, r["prompt"], r["targets"]["full_decimal_anchored"])
            for r in ordered_recs
        ]
        total_steps = len(enc_all) // 16
        warmup_steps = max(2, int(0.08 * total_steps))
        model.train()
        torch.cuda.reset_peak_memory_stats()
        t_tr0 = time.perf_counter()
        loss_hist: list[float] = []

        for step in range(total_steps):
            lr_cur = 2.0e-4 * _lr_multiplier(step, total_steps, warmup_steps)
            for pg in opt.param_groups:
                pg["lr"] = lr_cur
            opt.zero_grad(set_to_none=True)
            step_ex = sorted(enc_all[step * 16:(step + 1) * 16], key=lambda e: len(e["input_ids"]))
            mbs = [collate_text_batch(step_ex[k:k + 4], processor.tokenizer.pad_token_id) for k in range(0, 16, 4)]
            s_step = sum(int((b["labels"][:, 1:] != -100).sum().item()) for b in mbs)
            s_loss = 0.0
            for b in mbs:
                ls, _ = _sup_only_loss_sum(model, b)
                (ls / float(max(s_step, 1))).backward()
                s_loss += float((ls / float(max(s_step, 1))).item())
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            loss_hist.append(round(s_loss, 5))
            if (step + 1) % 50 == 0 or (step + 1) == total_steps:
                dt = time.perf_counter() - t_tr0
                print(
                    f"  [{run_id}] step {step+1}/{total_steps} | loss50={float(np.mean(loss_hist[-50:])):.4f} | "
                    f"lr={lr_cur:.2e} | {((step+1)*16/max(dt,1e-6)*60):.1f} ex/min",
                    flush=True,
                )

        torch.cuda.synchronize()
        train_s = time.perf_counter() - t_tr0
        pk_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)

        ad_dir = out_root / "adapters" / run_id
        model.save_pretrained(str(ad_dir))
        sf = ad_dir / "adapter_model.safetensors"
        ad_sha = sha256_file(sf if sf.exists() else ad_dir / "adapter_model.bin")
        del opt, trainable
        gc.collect()
        torch.cuda.empty_cache()

        val_nll = compute_val_ood_nll(model, processor, val_recs, "mo", "full_decimal_anchored", sys_p, batch_size=4)
        print(f"  [VAL NLL] {run_id}: micro={val_nll['token_micro_nll']:.5f} | macro={val_nll['world_macro_nll']:.5f}", flush=True)

        gen_si = generate_text_batched_fa2(model, processor.tokenizer, mo_test_500, sys_p, "prompt_si", max_new_tokens=1984, batch_size=12)
        gen_hd = generate_text_batched_fa2(model, processor.tokenizer, mo_test_500, sys_p, "prompt_derived_hard", max_new_tokens=1984, batch_size=12)
        gen_k10 = generate_text_batched_fa2(model, processor.tokenizer, k10_recs, sys_p, "prompt_si", max_new_tokens=2432, batch_size=8)

        pred_path = out_root / "preds" / f"{run_id}.json"
        pred_path.write_text(json.dumps({
            "run_id": run_id,
            "codec": "full_decimal_anchored",
            "suites": {
                "mo_test_500_si": gen_si["predictions"],
                "mo_test_500_hard": gen_hd["predictions"],
                "mo_test_k10_50_si": gen_k10["predictions"],
            },
            "truncations": {
                "mo_test_500_si": gen_si["truncation_count"],
                "mo_test_500_hard": gen_hd["truncation_count"],
                "mo_test_k10_50_si": gen_k10["truncation_count"],
            },
        }, ensure_ascii=False), encoding="utf-8")

        summary = {
            "run_id": run_id,
            "codec": "full_decimal_anchored",
            "gpu_uuid": GPU1_UUID,
            "train_elapsed_s": round(train_s, 2),
            "total_elapsed_s": round(time.perf_counter() - t0, 2),
            "peak_alloc_gib": round(pk_gib, 2),
            "adapter_dir": str(ad_dir),
            "adapter_sha256": ad_sha,
            "val_ood_nll": val_nll,
            "lora_audit": lora_audit,
        }
        done_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        del model, base, processor
        gc.collect()
        torch.cuda.empty_cache()
        return summary
    finally:
        mon.stop()


def run_mm_grounded_consolidation(v07_root: Path, out_root: Path) -> dict[str, Any]:
    import bitsandbytes as bnb
    import torch
    from peft import PeftModel
    from experiments.run_v07_scaling import (
        FROZEN_MM_SUITES,
        GPU1_UUID,
        UUIDScopedGPUMonitor,
        _lr_multiplier,
        _seed_all,
        _sup_only_loss_sum,
        assert_single_gpu_uuid,
        collate_mm_batch,
        compute_val_ood_nll,
        generate_mm_batched_fa2,
        load_base_and_processor,
    )

    run_id = "v10_4B_mm_grounded_v1"
    done_path = out_root / "runs" / f"{run_id}.done.json"
    if done_path.exists():
        print(f"[SKIP COMPLETED] {run_id}", flush=True)
        return json.loads(done_path.read_text(encoding="utf-8"))

    assert_single_gpu_uuid(GPU1_UUID)
    _seed_all(1042)
    data_dir = v07_root / "data"
    init_ad = v07_root / "adapters" / "w1a_4B_mm_full_decimal_N9600"
    assert init_ad.exists(), f"Missing base v0.7 MM adapter: {init_ad}"

    mm_tr = _load_jsonl(data_dir / "mm_train_9600.jsonl")
    val_recs = _load_jsonl(data_dir / "val_mm_ood_200.jsonl")
    rng = np.random.default_rng(1042)
    idx_clean = rng.choice(len(mm_tr), size=1360, replace=False)
    idx_dist_img = rng.choice(len(mm_tr), size=240, replace=False)
    mix_recs = [mm_tr[int(i)] for i in idx_clean]
    by_cnt: dict[int, list[int]] = {}
    for idx_r, r in enumerate(mm_tr):
        nc = len(r.get("meta", {}).get("objects", []))
        by_cnt.setdefault(nc, []).append(idx_r)
    for i in idx_dist_img:
        nc = len(mm_tr[int(i)].get("meta", {}).get("objects", []))
        pool = by_cnt.get(nc, [int(i)])
        j = int(pool[(pool.index(int(i)) + 137) % len(pool)]) if len(pool) > 1 else int(i)
        mix_recs.append(_make_rgb_distractor_record(mm_tr[int(i)], mm_tr[j]))
    rng.shuffle(mix_recs)
    sys_p = get_v07_system_prompt("full_decimal", "mm")

    mon = UUIDScopedGPUMonitor(out_root / "logs" / f"gpu_monitor_{run_id}.log", GPU1_UUID)
    mon.start()
    t0 = time.perf_counter()
    try:
        base, processor = load_base_and_processor("4B")
        model = PeftModel.from_pretrained(base, str(init_ad), is_trainable=True)
        trainable = [p for p in model.parameters() if p.requires_grad]
        opt = bnb.optim.AdamW8bit(trainable, lr=5.0e-5, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)

        total_steps = len(mix_recs) // 16
        warmup_steps = max(2, int(0.10 * total_steps))
        model.train()
        torch.cuda.reset_peak_memory_stats()
        t_tr0 = time.perf_counter()
        loss_hist: list[float] = []

        for step in range(total_steps):
            lr_cur = 5.0e-5 * _lr_multiplier(step, total_steps, warmup_steps)
            for pg in opt.param_groups:
                pg["lr"] = lr_cur
            opt.zero_grad(set_to_none=True)
            chunk = mix_recs[step * 16:(step + 1) * 16]
            mbs = []
            s_step = 0
            for k in range(0, 16, 4):
                b, ns_k, _ = collate_mm_batch(processor, chunk[k:k + 4], sys_p, "full_decimal", prompt_key="prompt")
                mbs.append(b)
                s_step += ns_k
            s_loss = 0.0
            for b in mbs:
                ls, _ = _sup_only_loss_sum(model, b)
                (ls / float(max(s_step, 1))).backward()
                s_loss += float((ls / float(max(s_step, 1))).item())
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            loss_hist.append(round(s_loss, 5))
            if (step + 1) % 25 == 0 or (step + 1) == total_steps:
                print(
                    f"  [{run_id}] step {step+1}/{total_steps} | loss25={float(np.mean(loss_hist[-25:])):.4f} | lr={lr_cur:.2e}",
                    flush=True,
                )

        torch.cuda.synchronize()
        train_s = time.perf_counter() - t_tr0
        pk_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)
        ad_dir = out_root / "adapters" / run_id
        model.save_pretrained(str(ad_dir))
        del opt, trainable
        gc.collect()
        torch.cuda.empty_cache()

        val_nll = compute_val_ood_nll(model, processor, val_recs, "mm", "full_decimal", sys_p, batch_size=4)
        mm_te100 = _load_jsonl(FROZEN_MM_SUITES["mm_test_100"])
        mm_vcf60 = _load_jsonl(FROZEN_MM_SUITES["vis_cf60"])
        mm_shuf = _load_jsonl(FROZEN_MM_SUITES["gnd_rgb_shuffle_100_bijective"])
        mm_bswap = _load_jsonl(FROZEN_MM_SUITES["gnd_binding_swap_48"])

        pred_suites = {}
        for tag, recs, pkey in (
            ("mm_test_100_hard", mm_te100, "prompt_mm_hard"),
            ("mm_test_100_si", mm_te100, "prompt_mm_si"),
            ("vis_cf60_hard", mm_vcf60, "prompt_mm_hard"),
            ("gnd_rgb_shuffle_100_hard", mm_shuf, "prompt_mm_hard"),
            ("gnd_binding_swap_48_hard", mm_bswap, "prompt_mm_hard"),
        ):
            gen = generate_mm_batched_fa2(model, processor, recs, sys_p, pkey, max_new_tokens=640, batch_size=16)
            pred_suites[tag] = gen["predictions"]

        (out_root / "preds" / f"{run_id}.json").write_text(
            json.dumps({"run_id": run_id, "codec": "full_decimal", "suites": pred_suites}, ensure_ascii=False),
            encoding="utf-8",
        )
        summary = {
            "run_id": run_id,
            "gpu_uuid": GPU1_UUID,
            "train_elapsed_s": round(train_s, 2),
            "total_elapsed_s": round(time.perf_counter() - t0, 2),
            "peak_alloc_gib": round(pk_gib, 2),
            "adapter_dir": str(ad_dir),
            "val_ood_nll": val_nll,
        }
        done_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        del model, base, processor
        gc.collect()
        torch.cuda.empty_cache()
        return summary
    finally:
        mon.stop()


def main():
    ap = argparse.ArgumentParser(description="Nuxel v1.0 Milestone 1 Surgical GPU Upgrades")
    ap.add_argument("--v07-root", type=Path, default=Path("results_v07_scaling"))
    ap.add_argument("--out-root", type=Path, default=Path("results_v10_release/milestone1"))
    ap.add_argument("--only", choices=("all", "mo", "mm"), default="all")
    ap.add_argument("--dry-check-only", action="store_true")
    args = ap.parse_args()
    if args.dry_check_only:
        print("run_v10_milestone1 dry-check OK")
        return
    if args.only in ("all", "mo"):
        run_mo_anchored(args.v07_root, args.out_root)
    if args.only in ("all", "mm"):
        run_mm_grounded_consolidation(args.v07_root, args.out_root)


if __name__ == "__main__":
    main()
