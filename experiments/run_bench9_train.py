"""Benchmark 9 (v0.3): Multi-Codec LoRA Training, Multi-Split Inference, Adapter Saving & Phase 0 BPE/VRAM Audit.

Runs in the server GPU environment with torch bf16 + transformers + peft (Qwen3-VL-4B-Instruct).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch


SHARED_PHYSICS_PROMPT = (
    "You are a direct Physel-3D world generator. Given a physical scene specification, directly emit "
    "the Physel-3D world representation without using Blender or external code. "
    "Physical construction conventions: table top is at z=0 (table center z=-sz); resting object center z=sz+0.001; "
    "stacked top object center z=2*sz_base+sz_top+0.002; prismatic drawer center z=sz+0.06; "
    "hollow vessel cavity (sign=-1, level=1, parent=1) has r_cav=r-wall, h_cav=h-0.5*wall, z_cav=z_outer+wall, "
    "mass=0, rel_m=0. When given derived measurements: half_size=full_dims/2, mass=weight/|g|, "
    "friction=breakaway_at_2N/2.0, stiffness=spring_at_2mm/0.002."
)

CODEC_SYSTEM_PROMPTS = {
    "opaque_10bit": (
        SHARED_PHYSICS_PROMPT
        + " Output <W>...</W> using 10-bit discrete bin integers (0..1023): "
          "F (6 bins), B (regime container fill), P (20 bins), /B, EJ (7 bins)."
    ),
    "material_decimal": (
        SHARED_PHYSICS_PROMPT
        + " Output <W>...</W> using 10-bit discrete bins (0..1023) for F, B, EJ and P geometry/uncertainty slots, "
          "and SI decimals (mass_kg, friction, stiffness_Npm, yield_N; 0 for cavity mass) in P slots 14..17."
    ),
    "full_decimal": (
        SHARED_PHYSICS_PROMPT
        + " Output <W>...</W> using fixed-slot SI decimals: "
          "F (gx gy gz L_ref m_ref damp), B (regime container fill), "
          "P (meta parent x y z qa qb qc sx sy sz e1 e2 mass mu k Fy rm rmu rk), /B, "
          "EJ (jtype ba bb axis limit fric damp). Print zeros strictly as 0."
    ),
    "compact_json": (
        SHARED_PHYSICS_PROMPT
        + " Output a bare compact JSON object {\"f\":[...],\"b\":[{\"r\":...,\"c\":...,\"fl\":...,\"p\":[[20 SI numbers]]}],\"e\":[...]} "
          "carrying identical SI units (x,y,z,qa,qb,qc,sx,sy,sz,e1,e2,mass,mu,k,Fy,rm,rmu,rk; 0 for cavity mass)."
    ),
}

# Condition specification:
# name -> (codec, target_key, train_prompt_key, n_train, max_steps, use_one_shot, eval_specs)
# eval_specs: list of (eval_split_name, dataset_kind["test"|"cf"], prompt_key)
CONDITION_SPECS = {
    "FullDecimal_ZeroShot": (
        "full_decimal", "full_decimal", "prompt_si", 0, 0, False,
        [("test_si", "test", "prompt_si"), ("test_derived_hard", "test", "prompt_derived_hard")],
    ),
    "FullDecimal_OneShot": (
        "full_decimal", "full_decimal", "prompt_si", 0, 0, True,
        [("test_si", "test", "prompt_si"), ("test_derived_hard", "test", "prompt_derived_hard")],
    ),
    "Opaque10_SI_N1200_S150": (
        "opaque_10bit", "opaque_10bit", "prompt_si", 1200, 150, False,
        [("test_si", "test", "prompt_si"), ("test_derived_easy", "test", "prompt_derived_easy"), ("test_derived_hard", "test", "prompt_derived_hard")],
    ),
    "MaterialDecimal_SI_N1200_S150": (
        "material_decimal", "material_decimal", "prompt_si", 1200, 150, False,
        [("test_si", "test", "prompt_si"), ("test_derived_easy", "test", "prompt_derived_easy"), ("test_derived_hard", "test", "prompt_derived_hard")],
    ),
    "FullDecimal_SI_N1200_S150": (
        "full_decimal", "full_decimal", "prompt_si", 1200, 150, False,
        [("test_si", "test", "prompt_si"), ("test_derived_easy", "test", "prompt_derived_easy"), ("test_derived_hard", "test", "prompt_derived_hard")],
    ),
    "CompactJSON_SI_N1200_S150": (
        "compact_json", "compact_json", "prompt_si", 1200, 150, False,
        [("test_si", "test", "prompt_si"), ("test_derived_easy", "test", "prompt_derived_easy"), ("test_derived_hard", "test", "prompt_derived_hard")],
    ),
    "Opaque10_DerivedHard_N1200_S150": (
        "opaque_10bit", "opaque_10bit", "prompt_derived_hard", 1200, 150, False,
        [("test_derived_hard", "test", "prompt_derived_hard"), ("cf_derived_hard", "cf", "prompt_derived_hard"), ("test_si", "test", "prompt_si")],
    ),
    "MaterialDecimal_DerivedHard_N1200_S150": (
        "material_decimal", "material_decimal", "prompt_derived_hard", 1200, 150, False,
        [("test_derived_hard", "test", "prompt_derived_hard"), ("cf_derived_hard", "cf", "prompt_derived_hard"), ("test_si", "test", "prompt_si")],
    ),
    "FullDecimal_DerivedHard_N1200_S150": (
        "full_decimal", "full_decimal", "prompt_derived_hard", 1200, 150, False,
        [("test_derived_hard", "test", "prompt_derived_hard"), ("cf_derived_hard", "cf", "prompt_derived_hard"), ("test_si", "test", "prompt_si")],
    ),
    "CompactJSON_DerivedHard_N1200_S150": (
        "compact_json", "compact_json", "prompt_derived_hard", 1200, 150, False,
        [("test_derived_hard", "test", "prompt_derived_hard"), ("cf_derived_hard", "cf", "prompt_derived_hard"), ("test_si", "test", "prompt_si")],
    ),
    "FullDecimal_NonCanonical_SI_N400_S100": (
        "full_decimal", "full_decimal_noncanonical", "prompt_si", 400, 100, False,
        [("test_si", "test", "prompt_si")],
    ),
    "FullDecimal_Canonical_SI_N400_S100": (
        "full_decimal", "full_decimal", "prompt_si", 400, 100, False,
        [("test_si", "test", "prompt_si")],
    ),
}


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_jsonl(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _format_messages(
    codec: str,
    prompt: str,
    one_shot_pair: tuple[str, str] | None = None,
) -> list[dict]:
    msgs = [{"role": "system", "content": CODEC_SYSTEM_PROMPTS[codec]}]
    if one_shot_pair is not None:
        msgs.append({"role": "user", "content": one_shot_pair[0]})
        msgs.append({"role": "assistant", "content": one_shot_pair[1]})
    msgs.append({"role": "user", "content": prompt})
    return msgs


def _build_training_tensors(
    tokenizer,
    records: list[dict],
    codec: str,
    prompt_key: str,
    target_key: str,
) -> tuple[list[dict], dict]:
    items = []
    eos_id = tokenizer.eos_token_id
    target_lens = []
    seq_lens = []
    for r in records:
        msgs = _format_messages(codec, r[prompt_key])
        prompt_text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        target_text = r["targets"][target_key]
        p_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        t_ids = tokenizer(target_text, add_special_tokens=False)["input_ids"] + [eos_id]
        input_ids = p_ids + t_ids
        labels = [-100] * len(p_ids) + t_ids
        items.append({"input_ids": input_ids, "labels": labels})
        target_lens.append(len(t_ids))
        seq_lens.append(len(input_ids))
    stats = {
        "mean_target_bpe_tokens": float(np.mean(target_lens)),
        "p95_target_bpe_tokens": float(np.percentile(target_lens, 95)),
        "max_target_bpe_tokens": int(np.max(target_lens)),
        "mean_seq_bpe_tokens": float(np.mean(seq_lens)),
        "max_seq_bpe_tokens": int(np.max(seq_lens)),
    }
    return items, stats


def _collate_batch(batch: list[dict], pad_id: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    max_len = max(len(x["input_ids"]) for x in batch)
    inp, att, lab = [], [], []
    pad_tokens = 0
    total_tokens = max_len * len(batch)
    for x in batch:
        pad_n = max_len - len(x["input_ids"])
        pad_tokens += pad_n
        inp.append(x["input_ids"] + [pad_id] * pad_n)
        att.append([1] * len(x["input_ids"]) + [0] * pad_n)
        lab.append(x["labels"] + [-100] * pad_n)
    return (
        torch.tensor(inp, dtype=torch.long),
        torch.tensor(att, dtype=torch.long),
        torch.tensor(lab, dtype=torch.long),
        total_tokens,
        pad_tokens,
    )


@torch.no_grad()
def _generate_predictions(
    model,
    tokenizer,
    records: list[dict],
    codec: str,
    prompt_key: str,
    device: str,
    one_shot_pair: tuple[str, str] | None = None,
    batch_size: int = 8,
    max_new_tokens: int = 640,
) -> dict:
    model.eval()
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    t0 = time.perf_counter()
    preds = []
    gen_lens = []
    trunc_cnt = 0
    eos_id = tokenizer.eos_token_id

    for start in range(0, len(records), batch_size):
        chunk = records[start:start + batch_size]
        texts = [
            tokenizer.apply_chat_template(
                _format_messages(codec, r[prompt_key], one_shot_pair=one_shot_pair),
                tokenize=False,
                add_generation_prompt=True,
            )
            for r in chunk
        ]
        enc = tokenizer(texts, return_tensors="pt", padding=True).to(device)
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=eos_id,
        )
        in_len = enc["input_ids"].shape[1]
        for r, seq in zip(chunk, out):
            gen_ids = seq[in_len:].tolist()
            # Count real generated tokens up to first EOS (if present)
            if eos_id in gen_ids:
                real_len = gen_ids.index(eos_id) + 1
            else:
                real_len = len(gen_ids)
                if real_len >= max_new_tokens:
                    trunc_cnt += 1
            gen_lens.append(real_len)
            gen_text = tokenizer.decode(seq[in_len:], skip_special_tokens=True).strip()
            preds.append({"id": r["id"], "archetype": r["archetype"], "prediction": gen_text})
        del enc, out

    tokenizer.padding_side = orig_side
    return {
        "infer_time_s": float(time.perf_counter() - t0),
        "max_new_tokens": int(max_new_tokens),
        "truncation_count": int(trunc_cnt),
        "mean_gen_tokens": float(np.mean(gen_lens)) if gen_lens else 0.0,
        "max_gen_tokens": int(np.max(gen_lens)) if gen_lens else 0,
        "predictions": preds,
    }


def _train_lora(
    base_model,
    tokenizer,
    train_records: list[dict],
    codec: str,
    prompt_key: str,
    target_key: str,
    max_steps: int,
    micro_batch: int = 2,
    grad_accum: int = 8,
    lr: float = 3e-4,
    seed: int = 42,
    device: str = "cuda",
):
    from peft import LoraConfig, get_peft_model

    _set_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_cfg)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()

    items, bpe_stats = _build_training_tensors(tokenizer, train_records, codec, prompt_key, target_key)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)

    total_steps = int(max_steps)
    eff_batch = micro_batch * grad_accum

    def _lr_lambda(step: int) -> float:
        warmup = max(2, int(0.08 * total_steps))
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)
    rng = random.Random(seed)
    losses = []
    t0 = time.perf_counter()
    step_count = 0
    accum_loss = 0.0
    micro_idx = 0
    total_batch_tokens = 0
    total_pad_tokens = 0
    total_supervised_tokens = 0
    opt.zero_grad()

    while step_count < total_steps:
        order = list(range(len(items)))
        rng.shuffle(order)
        for s in range(0, len(order), micro_batch):
            if step_count >= total_steps:
                break
            batch = [items[idx] for idx in order[s:s + micro_batch]]
            inp, att, lab, n_tok, n_pad = _collate_batch(batch, pad_id)
            total_batch_tokens += n_tok
            total_pad_tokens += n_pad
            total_supervised_tokens += int((lab != -100).sum().item())
            inp, att, lab = inp.to(device), att.to(device), lab.to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(input_ids=inp, attention_mask=att, labels=lab)
                loss = out.loss / grad_accum
            loss.backward()
            accum_loss += float(loss.detach().cpu())
            del out, loss, inp, att, lab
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
    peak_vram_gib = (
        float(torch.cuda.max_memory_allocated() / (1024.0 ** 3))
        if torch.cuda.is_available()
        else 0.0
    )
    train_info = {
        "n_samples": len(train_records),
        "codec": codec,
        "prompt_key": prompt_key,
        "target_key": target_key,
        "epochs": float(step_count * eff_batch / max(len(train_records), 1)),
        "optimizer_steps": step_count,
        "micro_batch": micro_batch,
        "grad_accum": grad_accum,
        "initial_loss": float(losses[0]) if losses else None,
        "final_loss": float(losses[-1]) if losses else None,
        "train_time_s": float(elapsed),
        "peak_vram_gib": peak_vram_gib,
        "train_total_tokens": int(total_batch_tokens),
        "train_supervised_tokens": int(total_supervised_tokens),
        "train_padding_ratio": float(total_pad_tokens / max(total_batch_tokens, 1)),
        **bpe_stats,
    }
    return model, train_info


def run_phase0_bpe_and_vram_check(
    model_path: str,
    train_records: list[dict],
    out_json: Path,
    micro_batch: int = 2,
) -> None:
    """Measure exact real Qwen3-VL BPE token lengths for all 5 codecs and worst-case LoRA VRAM peak."""
    from peft import LoraConfig, get_peft_model
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    tokenizer = processor.tokenizer
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    bpe_summary = {}
    for codec in ("opaque_8bit", "opaque_10bit", "material_decimal", "full_decimal", "compact_json"):
        lens = [len(tokenizer(r["targets"][codec], add_special_tokens=False)["input_ids"]) for r in train_records]
        sys_codec = "opaque_10bit" if codec == "opaque_8bit" else codec
        seq_hard = []
        for r in train_records[:200]:
            p_txt = tokenizer.apply_chat_template(
                _format_messages(sys_codec, r["prompt_derived_hard"]),
                tokenize=False, add_generation_prompt=True,
            )
            seq_hard.append(
                len(tokenizer(p_txt, add_special_tokens=False)["input_ids"])
                + len(tokenizer(r["targets"][codec], add_special_tokens=False)["input_ids"]) + 1
            )
        bpe_summary[codec] = {
            "target_bpe_mean": float(np.mean(lens)),
            "target_bpe_p95": float(np.percentile(lens, 95)),
            "target_bpe_max": int(np.max(lens)),
            "seq_derived_hard_max": int(np.max(seq_hard)),
            "fits_max_new_640": bool(int(np.max(lens)) + 16 < 640),
        }

    # Worst-case VRAM stress test on longest full_decimal and compact_json sequences
    base_model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_path, dtype=torch.bfloat16, device_map=device, local_files_only=True,
    )
    base_model.config.use_cache = False
    vram_tests = {}
    for codec in ("full_decimal", "compact_json"):
        items, _ = _build_training_tensors(tokenizer, train_records[:200], codec, "prompt_derived_hard", codec)
        items.sort(key=lambda x: len(x["input_ids"]), reverse=True)
        worst = items[:micro_batch]
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        lora_cfg = LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            task_type="CAUSAL_LM",
        )
        m = get_peft_model(base_model, lora_cfg)
        m.enable_input_require_grads()
        m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=3e-4)
        inp, att, lab, _, _ = _collate_batch(worst, tokenizer.pad_token_id)
        inp, att, lab = inp.to(device), att.to(device), lab.to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = m(input_ids=inp, attention_mask=att, labels=lab)
            loss = out.loss
        loss.backward()
        opt.step()
        opt.zero_grad()
        peak_gib = float(torch.cuda.max_memory_allocated() / (1024.0 ** 3)) if torch.cuda.is_available() else 0.0
        vram_tests[codec] = {
            "worst_seq_len": int(inp.shape[1]),
            "micro_batch": micro_batch,
            "peak_vram_gib": peak_gib,
            "safe_under_22gib": bool(peak_gib < 22.0),
        }
        del out, loss, inp, att, lab, opt
        base_model = m.unload()
        base_model.config.use_cache = False
        del m
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    out = {"model_path": model_path, "bpe_token_stats": bpe_summary, "vram_stress_test": vram_tests}
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--train-jsonl", required=True)
    parser.add_argument("--test-jsonl", default=None)
    parser.add_argument("--cf-jsonl", default=None)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--adapter-dir", default="results_v03/adapters")
    parser.add_argument("--only-conditions", default="")
    parser.add_argument("--micro-batch", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=640)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--phase0-vram-check", action="store_true")
    args = parser.parse_args()

    train_all = _load_jsonl(Path(args.train_jsonl))
    if args.phase0_vram_check:
        run_phase0_bpe_and_vram_check(args.model_path, train_all, Path(args.out_json), micro_batch=args.micro_batch)
        return

    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    test_records = _load_jsonl(Path(args.test_jsonl))
    cf_records = _load_jsonl(Path(args.cf_jsonl)) if args.cf_jsonl else []
    datasets = {"test": test_records, "cf": cf_records}

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(args.model_path, local_files_only=True)
    tokenizer = processor.tokenizer
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    print(f"Loading Qwen3-VL-4B-Instruct from {args.model_path} on {device} (bf16)...", flush=True)
    base_model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model_path, dtype=torch.bfloat16, device_map=device, local_files_only=True,
    )
    base_model.config.use_cache = False

    cond_names = list(CONDITION_SPECS.keys())
    if args.only_conditions.strip():
        keep = [c.strip() for c in args.only_conditions.split(",") if c.strip()]
        cond_names = [c for c in keep if c in CONDITION_SPECS]

    adapter_root = Path(args.adapter_dir)
    adapter_root.mkdir(parents=True, exist_ok=True)
    results = {"model_path": args.model_path, "n_test": len(test_records), "conditions": {}}

    for cname in cond_names:
        codec, target_key, train_prompt_key, n_tr, step_cap, use_one_shot, eval_specs = CONDITION_SPECS[cname]
        print(
            f"\n=== Bench 9 Condition: {cname} (codec={codec}, target={target_key}, "
            f"prompt={train_prompt_key}, N={n_tr}, steps={step_cap}) ===",
            flush=True,
        )
        if n_tr == 0:
            base_model.config.use_cache = True
            eval_out = {}
            for split_name, ds_kind, eval_pk in eval_specs:
                ex = (train_all[0][eval_pk], train_all[0]["targets"][target_key]) if use_one_shot else None
                eval_out[split_name] = _generate_predictions(
                    base_model, tokenizer, datasets[ds_kind], codec=codec, prompt_key=eval_pk,
                    device=device, one_shot_pair=ex, max_new_tokens=args.max_new_tokens,
                )
                print(
                    f"  Eval {split_name}: {eval_out[split_name]['infer_time_s']:.1f}s "
                    f"(trunc={eval_out[split_name]['truncation_count']}, mean_tok={eval_out[split_name]['mean_gen_tokens']:.1f})",
                    flush=True,
                )
            results["conditions"][cname] = {
                "codec": codec,
                "train_prompt_mode": "si" if train_prompt_key == "prompt_si" else "derived_hard",
                "train_info": {
                    "n_samples": 0, "codec": codec, "optimizer_steps": 0, "one_shot": bool(use_one_shot),
                },
                "eval_splits": eval_out,
            }
            base_model.config.use_cache = False
            gc.collect()
            torch.cuda.empty_cache()
        else:
            subset = train_all[:min(n_tr, len(train_all))]
            peft_model, train_info = _train_lora(
                base_model, tokenizer, subset, codec=codec, prompt_key=train_prompt_key,
                target_key=target_key, max_steps=step_cap, micro_batch=args.micro_batch,
                grad_accum=args.grad_accum, seed=args.seed, device=device,
            )
            save_path = adapter_root / cname
            peft_model.save_pretrained(str(save_path))
            train_info["adapter_path"] = str(save_path)
            print(
                f"  Trained {cname}: {train_info['train_time_s']:.1f}s | "
                f"loss {train_info['initial_loss']:.3f}->{train_info['final_loss']:.3f} | "
                f"peak_vram={train_info['peak_vram_gib']:.2f} GiB | pad={100*train_info['train_padding_ratio']:.1f}%",
                flush=True,
            )

            peft_model.gradient_checkpointing_disable()
            peft_model.config.use_cache = True
            eval_out = {}
            for split_name, ds_kind, eval_pk in eval_specs:
                if not datasets[ds_kind]:
                    continue
                eval_out[split_name] = _generate_predictions(
                    peft_model, tokenizer, datasets[ds_kind], codec=codec, prompt_key=eval_pk,
                    device=device, one_shot_pair=None, max_new_tokens=args.max_new_tokens,
                )
                print(
                    f"  Eval {split_name}: {eval_out[split_name]['infer_time_s']:.1f}s "
                    f"(trunc={eval_out[split_name]['truncation_count']}, mean_tok={eval_out[split_name]['mean_gen_tokens']:.1f})",
                    flush=True,
                )
            results["conditions"][cname] = {
                "codec": codec,
                "train_prompt_mode": "si" if train_prompt_key == "prompt_si" else "derived_hard",
                "train_info": train_info,
                "eval_splits": eval_out,
            }
            base_model = peft_model.unload()
            base_model.config.use_cache = False
            del peft_model
            gc.collect()
            torch.cuda.empty_cache()

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved Bench 9 predictions shard to {out_path}", flush=True)


if __name__ == "__main__":
    main()
