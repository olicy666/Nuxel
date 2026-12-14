"""Multimodal GPU Runner for Physel-3D v0.5 Bench 12 (Calibrated Dual-View Blender RGB + Geometry-Free Physics -> Physel-3D).

Includes:
- Phase 0 Gate 12 (`--phase0-gate12`): LoRA target-module path verification (0 trainable ViT backbone params),
  exact `image_grid_thw` visual token count at 448x448, non-zero gradient verification on LLM & merger adapters,
  adapter save/reload logit consistency, and real 5-step train + 8-sample eval VRAM/throughput profiling!
- Full 3-seed training & eval for all 5 controlled conditions (`MM_Blind_TextOnly`, `MM_Opaque10`, `MM_FullDecimal`,
  `MM_CompactJSON`, `MM_FullDecimal_SingleView`) + `TopDown-Only` & 3 grounding interventions (`RGB-Shuffle`,
  `Color-Permutation`, `Binding-Swap`).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from experiments.run_bench10_train import get_system_prompt


MM_LORA_TARGET_REGEX = (
    r".*(language_model.*(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
    r"|visual\.merger\.linear_fc[12]"
    r"|visual\.deepstack_merger_list\.\d+\.linear_fc[12])$"
)

MM_SYSTEM_ADDENDUM = (
    "\nMULTIMODAL CALIBRATION PROTOCOL (BENCH 12):\n"
    "- View 1 (oblique_full, 448x448): fixed camera at (1.30,-1.30,1.50) looking at (0,0,0.04), lens=32mm, sensor=36mm; shows full table & 3D heights.\n"
    "- View 2 (topdown_zoom, 448x448): fixed overhead camera at (0,0,0.972) looking at (0,0,0), lens=35mm, sensor=36mm; covers [-0.50,+0.50]m (2.23mm/px).\n"
    "- Tabletop z=0 has a 10cm checkerboard grid with 10cm +X (crimson) and +Y (emerald) origin ticks at (0,0,0).\n"
    "- Infer ALL 3D geometry (table size, object positions, extents, solid vs hollow cavity, cavity wall thickness, stacking) strictly from the RGB view(s), "
    "and bind each visible object's non-visual physical parameters by its color tag.\n"
)

MM_CONDITIONS = {
    # name: (codec, view_mode, eval_grounding)
    "MM_Blind_TextOnly": ("full_decimal", "none", False),
    "MM_Opaque10": ("opaque_10bit", "dual", False),
    "MM_FullDecimal": ("full_decimal", "dual", True),
    "MM_CompactJSON": ("compact_json", "dual", False),
    "MM_FullDecimal_SingleView": ("full_decimal", "oblique_only", False),
}


def _load_jsonl(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def get_mm_system_prompt(codec: str, view_mode: str) -> str:
    base = get_system_prompt(codec, use_calc=False)
    if view_mode == "none":
        return base + "\nNo images are provided; infer the Physel-3D world strictly from the given physical specification.\n"
    return base + MM_SYSTEM_ADDENDUM


def _load_record_images(rec: dict, view_mode: str) -> list[Image.Image]:
    if view_mode == "none":
        return []
    imgs = rec["images"]
    if view_mode == "dual":
        return [Image.open(imgs["oblique_full"]).convert("RGB"), Image.open(imgs["topdown_zoom"]).convert("RGB")]
    if view_mode == "oblique_only":
        return [Image.open(imgs["oblique_full"]).convert("RGB")]
    if view_mode == "topdown_only":
        return [Image.open(imgs["topdown_zoom"]).convert("RGB")]
    raise ValueError(f"Unknown view_mode: {view_mode!r}")


def _build_mm_messages(sys_prompt: str, user_text: str, images: list[Image.Image], assistant_text: str | None = None) -> list[dict]:
    user_content = [{"type": "image", "image": im} for im in images] + [{"type": "text", "text": user_text}]
    msgs = [
        {"role": "system", "content": [{"type": "text", "text": sys_prompt}]},
        {"role": "user", "content": user_content},
    ]
    if assistant_text is not None:
        msgs.append({"role": "assistant", "content": [{"type": "text", "text": assistant_text}]})
    return msgs


def _encode_mm_training_example(processor, sys_prompt: str, user_text: str, images: list[Image.Image], target_text: str, verify_p_len: bool = False) -> dict:
    """Build exact masked-prompt training tensors (`labels = -100` on system+image+user prompt tokens)."""
    prompt_msgs = _build_mm_messages(sys_prompt, user_text, images, assistant_text=None)
    full_msgs = _build_mm_messages(sys_prompt, user_text, images, assistant_text=target_text)
    prompt_str = processor.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
    full_str = processor.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False)

    if images:
        f_enc = processor(text=[full_str], images=images, return_tensors="pt")
        # Compute exact expanded prompt length without running CPU vision preprocessing twice!
        raw_p_ids = processor.tokenizer(prompt_str, add_special_tokens=False)["input_ids"]
        extra_vis = sum(int((t * h * w) // 4) - 1 for t, h, w in f_enc["image_grid_thw"].tolist())
        p_len = len(raw_p_ids) + extra_vis
        if verify_p_len:
            ref_p_enc = processor(text=[prompt_str], images=images, return_tensors="pt")
            ref_p_len = int(ref_p_enc["input_ids"].shape[1])
            assert p_len == ref_p_len, f"Prompt length mismatch: fast={p_len} vs ref={ref_p_len}"
            assert torch.equal(f_enc["input_ids"][:, :p_len], ref_p_enc["input_ids"]), "Prompt prefix tokens mismatch!"
    else:
        p_enc = processor(text=[prompt_str], return_tensors="pt")
        f_enc = processor(text=[full_str], return_tensors="pt")
        p_len = int(p_enc["input_ids"].shape[1])

    labels = f_enc["input_ids"].clone()
    labels[:, :p_len] = -100
    f_enc["labels"] = labels
    return f_enc


def _build_mm_schedule(train_records: list[dict], seed: int = 202662) -> list[tuple[int, str]]:
    """Balanced stratified 1:1 schedule (`prompt_mm_si` : `prompt_mm_hard`) across 2 epochs; every world sees both!"""
    rng = np.random.default_rng(seed)
    strata: dict[tuple[str, str], list[int]] = {}
    for i, r in enumerate(train_records):
        strata.setdefault((r["archetype"], r["gravity_band"]), []).append(i)
    ep1 = ["prompt_mm_si"] * len(train_records)
    for idxs in strata.values():
        perm = list(rng.permutation(idxs))
        half = len(perm) // 2
        for k in perm[:half]:
            ep1[int(k)] = "prompt_mm_hard"
    ep2 = ["prompt_mm_si" if p == "prompt_mm_hard" else "prompt_mm_hard" for p in ep1]
    return [(i, ep1[i]) for i in range(len(train_records))] + [(i, ep2[i]) for i in range(len(train_records))]


def _create_mm_lora_model(base_model):
    from peft import LoraConfig, get_peft_model

    lora_cfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=MM_LORA_TARGET_REGEX,
    )
    model = get_peft_model(base_model, lora_cfg)
    # Audit matched module paths & strictly reject ANY unknown or ViT backbone trainable params (Gate 12, Astra P1-7)
    llm_hits, main_merger_hits, deepstack_hits, vit_block_trainable, unknown_trainable = [], [], [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "visual.blocks" in n:
            vit_block_trainable.append(n)
        elif "deepstack_merger_list" in n:
            deepstack_hits.append(n)
        elif "visual.merger" in n:
            main_merger_hits.append(n)
        elif "language_model" in n:
            llm_hits.append(n)
        else:
            unknown_trainable.append(n)
    assert len(vit_block_trainable) == 0, f"Gate 12 FAILED: ViT backbone trainable params = {vit_block_trainable[:5]}"
    assert len(unknown_trainable) == 0, f"Gate 12 FAILED: unexpected trainable params = {unknown_trainable[:5]}"
    assert len(llm_hits) > 0 and len(main_merger_hits) > 0 and len(deepstack_hits) > 0, (
        f"Gate 12 FAILED: LoRA regex mismatch! llm={len(llm_hits)}, merger={len(main_merger_hits)}, deepstack={len(deepstack_hits)}"
    )
    return model, {
        "llm_lora_tensors": len(llm_hits),
        "main_merger_lora_tensors": len(main_merger_hits),
        "deepstack_merger_lora_tensors": len(deepstack_hits),
        "vit_backbone_trainable_tensors": len(vit_block_trainable),
        "unknown_trainable_tensors": len(unknown_trainable),
    }


@torch.no_grad()
def _generate_mm_predictions(
    model,
    processor,
    records: list[dict],
    codec: str,
    prompt_key: str,
    view_mode: str,
    device: str,
    batch_size: int = 8,
    max_new_tokens: int = 640,
) -> dict:
    model.eval()
    tok = processor.tokenizer
    orig_side = tok.padding_side
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    sys_prompt = get_mm_system_prompt(codec, view_mode)
    eos_id = tok.eos_token_id

    t0 = time.perf_counter()
    preds, gen_lens = [], []
    trunc_cnt = 0
    for start in range(0, len(records), batch_size):
        chunk = records[start:start + batch_size]
        texts, all_imgs = [], []
        for r in chunk:
            ims = _load_record_images(r, view_mode)
            msgs = _build_mm_messages(sys_prompt, r[prompt_key], ims, assistant_text=None)
            texts.append(processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
            all_imgs.extend(ims)
        if all_imgs:
            enc = processor(text=texts, images=all_imgs, padding=True, return_tensors="pt").to(device)
        else:
            enc = processor(text=texts, padding=True, return_tensors="pt").to(device)
        out = model.generate(
            **enc, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True,
            pad_token_id=tok.pad_token_id, eos_token_id=eos_id,
        )
        in_len = enc["input_ids"].shape[1]
        for r, seq in zip(chunk, out):
            gids = seq[in_len:].tolist()
            if eos_id in gids:
                rlen = gids.index(eos_id) + 1
            else:
                rlen = len(gids)
                if rlen >= max_new_tokens:
                    trunc_cnt += 1
            gen_lens.append(rlen)
            preds.append({
                "id": r["id"],
                "archetype": r.get("archetype", ""),
                "prediction": tok.decode(seq[in_len:], skip_special_tokens=True).strip(),
            })
        del enc, out

    tok.padding_side = orig_side
    return {
        "infer_time_s": float(time.perf_counter() - t0),
        "truncation_count": int(trunc_cnt),
        "mean_gen_tokens": float(np.mean(gen_lens)) if gen_lens else 0.0,
        "max_gen_tokens": int(np.max(gen_lens)) if gen_lens else 0,
        "predictions": preds,
    }


def _train_mm_lora(
    base_model,
    processor,
    train_records: list[dict],
    codec: str,
    view_mode: str,
    max_steps: int,
    grad_accum: int,
    seed: int,
    device: str,
    lr: float = 2e-4,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model, lora_audit = _create_mm_lora_model(base_model)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.train()

    sys_prompt = get_mm_system_prompt(codec, view_mode)
    schedule = _build_mm_schedule(train_records, seed=202662)
    n = len(train_records)
    import math
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    def _lr_lambda(step: int) -> float:
        warmup = max(2, int(0.08 * max_steps))
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = (step - warmup) / max(1, max_steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    step_count = 0
    losses = []
    total_batch_tokens = 0
    total_sup_tokens = 0
    max_seq = 0
    opt.zero_grad()

    for ep in range(4):
        if step_count >= max_steps:
            break
        ep_sched = schedule[(ep % 2) * n:((ep % 2) + 1) * n]
        perm = rng.permutation(len(ep_sched))
        micro_idx = 0
        accum_loss = 0.0
        for p_i in perm:
            if step_count >= max_steps:
                break
            rec_idx, pk = ep_sched[int(p_i)]
            r = train_records[rec_idx]
            ims = _load_record_images(r, view_mode)
            batch = _encode_mm_training_example(processor, sys_prompt, r[pk], ims, r["targets"][codec], verify_p_len=(step_count == 0 and micro_idx == 0))
            batch = {k: v.to(device) for k, v in batch.items()}
            seq_l = int(batch["input_ids"].shape[1])
            max_seq = max(max_seq, seq_l)
            total_batch_tokens += seq_l
            total_sup_tokens += int((batch["labels"] != -100).sum().item())
            out = model(**batch)
            loss = out.loss / grad_accum
            loss.backward()
            accum_loss += float(loss.item())
            del out, loss, batch
            micro_idx += 1
            if micro_idx % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
                step_count += 1
                losses.append(accum_loss)
                accum_loss = 0.0

    elapsed = time.perf_counter() - t0
    peak_vram = float(torch.cuda.max_memory_allocated() / (1024.0 ** 3)) if torch.cuda.is_available() else 0.0
    train_info = {
        "n_samples": len(train_records),
        "codec": codec,
        "view_mode": view_mode,
        "seed": int(seed),
        "optimizer_steps": step_count,
        "initial_loss": float(losses[0]) if losses else None,
        "final_loss": float(losses[-1]) if losses else None,
        "train_time_s": float(elapsed),
        "peak_vram_gib": peak_vram,
        "train_total_tokens": int(total_batch_tokens),
        "train_supervised_tokens": int(total_sup_tokens),
        "max_seq_bpe_tokens": int(max_seq),
        "sys_prompt_sha256": hashlib.sha256(sys_prompt.encode("utf-8")).hexdigest()[:16],
        **lora_audit,
    }
    return model, train_info


def run_phase0_gate12(model_path: str, train_records: list[dict], test_records: list[dict], out_json: Path) -> None:
    """Gate 12: Verify exact LoRA module paths, 0 ViT backbone params, image_grid_thw visual tokens,
    non-zero grads on LLM & merger, adapter save/reload logit identity, and 5-step real train + eval speed/VRAM!"""
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    base_model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_path, dtype=torch.bfloat16, device_map=device, local_files_only=True,
    )
    base_model.config.use_cache = False

    # Pick longest 2-object training sample for worst-case sequence & VRAM check
    two_obj_recs = [r for r in train_records if len(r["meta"]["objects"]) == 2]
    sample_r = max(two_obj_recs, key=lambda r: len(r["targets"]["full_decimal"]))
    sys_p = get_mm_system_prompt("full_decimal", "dual")
    ims = _load_record_images(sample_r, "dual")
    enc = _encode_mm_training_example(processor, sys_p, sample_r["prompt_mm_hard"], ims, sample_r["targets"]["full_decimal"])
    grid_thw = enc["image_grid_thw"].tolist() if "image_grid_thw" in enc else None
    merged_vis_toks_per_img = [int((t * h * w) // 4) for t, h, w in grid_thw] if grid_thw else []

    # Capture base logits BEFORE 5-step training, then test save/reload AFTER optimizer updates (Astra P1-D)
    enc_gpu = {k: v.to(device) for k, v in enc.items()}
    base_model.eval()
    with torch.no_grad():
        base_logits = base_model(input_ids=enc_gpu["input_ids"], attention_mask=enc_gpu["attention_mask"], pixel_values=enc_gpu["pixel_values"], image_grid_thw=enc_gpu["image_grid_thw"]).logits[:, -16:, :].float().cpu()

    peft_m, lora_audit = _create_mm_lora_model(base_model)
    peft_m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    peft_m.enable_input_require_grads()
    peft_m.train()

    # Check non-zero gradients on BOTH LLM and merger LoRA adapters!
    torch.cuda.reset_peak_memory_stats()
    out = peft_m(**enc_gpu)
    out.loss.backward()
    llm_grad_nz = sum(1 for n, p in peft_m.named_parameters() if p.requires_grad and "language_model" in n and p.grad is not None and p.grad.abs().sum().item() > 0)
    merger_grad_nz = sum(1 for n, p in peft_m.named_parameters() if p.requires_grad and "merger" in n and p.grad is not None and p.grad.abs().sum().item() > 0)
    assert llm_grad_nz > 0 and merger_grad_nz > 0, f"Zero grads! llm_nz={llm_grad_nz}, merger_nz={merger_grad_nz}"
    peft_m.zero_grad()
    base_model = peft_m.unload()
    del peft_m
    gc.collect()
    torch.cuda.empty_cache()

    # 5-step real training throughput + POST-TRAINING save/reload logit identity + 8-sample eval throughput!
    peft_m, tinfo = _train_mm_lora(base_model, processor, train_records, codec="full_decimal", view_mode="dual", max_steps=5, grad_accum=16, seed=42, device=device)
    peft_m.gradient_checkpointing_disable()
    peft_m.eval()
    tmp_adapter = out_json.parent / "_gate12_tmp_adapter"
    with torch.no_grad():
        logits_before = peft_m(input_ids=enc_gpu["input_ids"], attention_mask=enc_gpu["attention_mask"], pixel_values=enc_gpu["pixel_values"], image_grid_thw=enc_gpu["image_grid_thw"]).logits[:, -16:, :].float().cpu()
    trained_vs_base_diff = float((logits_before - base_logits).abs().max().item())
    assert trained_vs_base_diff > 1e-3, f"Gate 12 trained adapter produced zero shift vs base: {trained_vs_base_diff}"
    peft_m.save_pretrained(str(tmp_adapter))
    base_model = peft_m.unload()
    del peft_m
    gc.collect()
    torch.cuda.empty_cache()

    reloaded = PeftModel.from_pretrained(base_model, str(tmp_adapter))
    reloaded.eval()
    with torch.no_grad():
        logits_after = reloaded(input_ids=enc_gpu["input_ids"], attention_mask=enc_gpu["attention_mask"], pixel_values=enc_gpu["pixel_values"], image_grid_thw=enc_gpu["image_grid_thw"]).logits[:, -16:, :].float().cpu()
    reload_max_diff = float((logits_before - logits_after).abs().max().item())
    assert reload_max_diff < 1e-2, f"Gate 12 post-train reload logit mismatch: {reload_max_diff}"
    del enc_gpu
    reloaded.config.use_cache = True
    ev8 = _generate_mm_predictions(reloaded, processor, test_records[:8], codec="full_decimal", prompt_key="prompt_mm_hard", view_mode="dual", device=device, batch_size=8, max_new_tokens=640)

    est_150_train_min = (tinfo["train_time_s"] / 5.0) * 150.0 / 60.0
    est_48_eval_min = (ev8["infer_time_s"] / 8.0) * 48.0 / 60.0
    report = {
        "gate12_lora_audit": lora_audit,
        "llm_nonzero_grad_tensors": llm_grad_nz,
        "merger_nonzero_grad_tensors": merger_grad_nz,
        "trained_vs_base_logit_max_abs_diff": trained_vs_base_diff,
        "reload_logit_max_abs_diff": reload_max_diff,
        "gate12_sample_2obj_seq_len": int(enc["input_ids"].shape[1]),
        "image_grid_thw": grid_thw,
        "merged_visual_tokens_per_image": merged_vis_toks_per_img,
        "train_5step_time_s": tinfo["train_time_s"],
        "est_150step_train_min": round(est_150_train_min, 2),
        "peak_vram_gib": round(tinfo["peak_vram_gib"], 2),
        "safe_under_22gib": bool(tinfo["peak_vram_gib"] < 22.0),
        "eval_8sample_time_s": round(ev8["infer_time_s"], 2),
        "est_48sample_eval_min": round(est_48_eval_min, 2),
    }
    assert report["safe_under_22gib"], f"Gate 12 VRAM exceeded 22 GiB: {report}"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--mm-dir", default="results_v05_mm")
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--only-conditions", default="")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=150)
    parser.add_argument("--max-new-tokens", type=int, default=640)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--phase0-gate12", action="store_true")
    args = parser.parse_args()

    mm_dir = Path(args.mm_dir)
    train_records = _load_jsonl(mm_dir / "mm_train.jsonl")
    test_records = _load_jsonl(mm_dir / "mm_test.jsonl")

    if args.phase0_gate12:
        run_phase0_gate12(args.model_path, train_records, test_records, Path(args.out_json))
        return

    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    vcf24_records = _load_jsonl(mm_dir / "mm_visual_cf24.jsonl")
    gnd_shuf = _load_jsonl(mm_dir / "mm_gnd_rgb_shuffle.jsonl")
    gnd_cperm = _load_jsonl(mm_dir / "mm_gnd_color_perm.jsonl")
    gnd_bswap = _load_jsonl(mm_dir / "mm_gnd_binding_swap.jsonl")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(args.model_path, local_files_only=True)
    print(f"Loading Qwen3-VL-4B-Instruct on {device} (Bench 12, seed={args.seed})...", flush=True)
    base_model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model_path, dtype=torch.bfloat16, device_map=device, local_files_only=True,
    )
    base_model.config.use_cache = False

    cond_names = list(MM_CONDITIONS.keys())
    if args.only_conditions.strip():
        keep = [c.strip() for c in args.only_conditions.split(",") if c.strip()]
        cond_names = [c for c in keep if c in MM_CONDITIONS]

    adapter_root = mm_dir / "adapters"
    adapter_root.mkdir(parents=True, exist_ok=True)
    results = {"benchmark": "bench12_mm", "model_path": args.model_path, "seed": int(args.seed), "conditions": {}}

    for base_name in cond_names:
        codec, view_mode, eval_grounding = MM_CONDITIONS[base_name]
        cname = f"{base_name}_seed{args.seed}"
        print(f"\n=== Bench 12 Condition: {cname} (codec={codec}, view={view_mode}) ===", flush=True)
        peft_m, tinfo = _train_mm_lora(
            base_model, processor, train_records, codec=codec, view_mode=view_mode,
            max_steps=args.max_steps, grad_accum=16, seed=args.seed, device=device,
        )
        save_path = adapter_root / cname
        peft_m.save_pretrained(str(save_path))
        tinfo["adapter_path"] = str(save_path)
        print(
            f"  Trained {cname}: {tinfo['train_time_s']:.1f}s | loss {tinfo['initial_loss']:.3f}->{tinfo['final_loss']:.3f} "
            f"| peak_vram={tinfo['peak_vram_gib']:.2f} GiB | max_seq={tinfo['max_seq_bpe_tokens']}",
            flush=True,
        )

        peft_m.gradient_checkpointing_disable()
        peft_m.config.use_cache = True
        eval_out = {}
        for sp_name, ds, pk, vm in (
            ("mm_si", test_records, "prompt_mm_si", view_mode),
            ("mm_hard", test_records, "prompt_mm_hard", view_mode),
            ("vis_cf24_si", vcf24_records, "prompt_mm_si", view_mode),
        ):
            eval_out[sp_name] = _generate_mm_predictions(
                peft_m, processor, ds, codec=codec, prompt_key=pk, view_mode=vm,
                device=device, batch_size=args.eval_batch_size, max_new_tokens=args.max_new_tokens,
            )
            print(f"  Eval {sp_name:16s}: {eval_out[sp_name]['infer_time_s']:.1f}s (trunc={eval_out[sp_name]['truncation_count']})", flush=True)

        if eval_grounding:
            for sp_name, ds, pk, vm in (
                ("topdown_only_si", test_records, "prompt_mm_si", "topdown_only"),
                ("gnd_rgb_shuffle", gnd_shuf, "prompt_mm_si", "dual"),
                ("gnd_color_perm", gnd_cperm, "prompt_mm_si", "dual"),
                ("gnd_binding_swap", gnd_bswap, "prompt_mm_si", "dual"),
            ):
                eval_out[sp_name] = _generate_mm_predictions(
                    peft_m, processor, ds, codec=codec, prompt_key=pk, view_mode=vm,
                    device=device, batch_size=args.eval_batch_size, max_new_tokens=args.max_new_tokens,
                )
                print(f"  Eval {sp_name:16s}: {eval_out[sp_name]['infer_time_s']:.1f}s (trunc={eval_out[sp_name]['truncation_count']})", flush=True)

        results["conditions"][cname] = {
            "base_condition": base_name,
            "seed": int(args.seed),
            "codec": codec,
            "view_mode": view_mode,
            "train_info": tinfo,
            "eval_splits": eval_out,
        }
        base_model = peft_m.unload()
        base_model.config.use_cache = False
        del peft_m
        gc.collect()
        torch.cuda.empty_cache()

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved Bench 12 shard to {out_path}", flush=True)


if __name__ == "__main__":
    main()
