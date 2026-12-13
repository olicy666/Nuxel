"""Benchmark 8 (Stage A): Single-RTX-4090 direct zero-Blender LLM-to-Physel-3D token scaling (LoRA).

Runs in the server Python environment with torch bf16 + transformers + peft.
Evaluates:
  1. Zero-Shot (N=0) frozen Qwen/Qwen3-VL-4B-Instruct (with 1-shot grammar format example)
  2. LoRA-NonCanonical (N=400, matched scenes/prompts/epochs/steps/seed)
  3. LoRA-Canonical (N=100)
  4. LoRA-Canonical (N=400, exact matched pair against NonCanonical)
  5. LoRA-Canonical (N=1200)
Saves all raw held-out test generations + training loss traces to bench8_predictions.json
for independent real MuJoCo 4.1.0 and Blender 5.0.1 verification in Stage B.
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


SYSTEM_PROMPT = (
    "You are a direct Physel-3D world generator. Given a natural-language physical scene specification, "
    "directly output the discrete Physel-3D world token sequence enclosed in <W> and </W> without using "
    "Blender or external code. Every F line has 6 bin integers, every B line has regime container fill, "
    "every P line has 20 bin integers, and every EJ line has 7 bin integers."
)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_jsonl(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _format_messages(prompt: str, one_shot_example: dict | None = None) -> list[dict]:
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    if one_shot_example is not None:
        msgs.append({"role": "user", "content": one_shot_example["prompt"]})
        msgs.append({"role": "assistant", "content": one_shot_example["canonical_tokens"]})
    msgs.append({"role": "user", "content": prompt})
    return msgs


def _build_training_tensors(tokenizer, records: list[dict], target_field: str) -> list[dict]:
    items = []
    eos_id = tokenizer.eos_token_id
    for r in records:
        prompt_msgs = _format_messages(r["prompt"])
        prompt_text = tokenizer.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
        target_text = r[target_field]
        p_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        t_ids = tokenizer(target_text, add_special_tokens=False)["input_ids"] + [eos_id]
        input_ids = p_ids + t_ids
        labels = [-100] * len(p_ids) + t_ids
        items.append({"input_ids": input_ids, "labels": labels})
    return items


def _collate_batch(batch: list[dict], pad_id: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_len = max(len(x["input_ids"]) for x in batch)
    inp, att, lab = [], [], []
    for x in batch:
        pad_n = max_len - len(x["input_ids"])
        inp.append(x["input_ids"] + [pad_id] * pad_n)
        att.append([1] * len(x["input_ids"]) + [0] * pad_n)
        lab.append(x["labels"] + [-100] * pad_n)
    return (
        torch.tensor(inp, dtype=torch.long),
        torch.tensor(att, dtype=torch.long),
        torch.tensor(lab, dtype=torch.long),
    )


@torch.no_grad()
def _generate_predictions(
    model,
    tokenizer,
    test_records: list[dict],
    device: str,
    one_shot_example: dict | None = None,
    batch_size: int = 8,
    max_new_tokens: int = 512,
) -> list[dict]:
    model.eval()
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    preds = []
    for start in range(0, len(test_records), batch_size):
        chunk = test_records[start:start + batch_size]
        texts = [
            tokenizer.apply_chat_template(
                _format_messages(r["prompt"], one_shot_example=one_shot_example),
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
            eos_token_id=tokenizer.eos_token_id,
        )
        in_len = enc["input_ids"].shape[1]
        for r, seq in zip(chunk, out):
            gen_text = tokenizer.decode(seq[in_len:], skip_special_tokens=True).strip()
            preds.append({"id": r["id"], "archetype": r["archetype"], "prediction": gen_text})

    tokenizer.padding_side = orig_side
    return preds


def _train_lora(
    base_model,
    tokenizer,
    train_records: list[dict],
    target_field: str,
    epochs: int = 4,
    max_steps: int | None = None,
    micro_batch: int = 2,
    grad_accum: int = 8,
    lr: float = 3e-4,
    seed: int = 42,
    device: str = "cuda",
):
    from peft import LoraConfig, get_peft_model

    _set_seed(seed)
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

    items = _build_training_tensors(tokenizer, train_records, target_field)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)

    eff_batch = micro_batch * grad_accum
    if max_steps is not None and int(max_steps) > 0:
        total_steps = int(max_steps)
    else:
        total_micro = math.ceil(len(items) / micro_batch) * int(epochs)
        total_steps = max(1, math.ceil(total_micro / grad_accum))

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
    opt.zero_grad()

    if max_steps is not None and int(max_steps) > 0:
        # Exact step-counted loop guarantees step_count == max_steps regardless of dataset size N
        while step_count < total_steps:
            order = list(range(len(items)))
            rng.shuffle(order)
            for s in range(0, len(order), micro_batch):
                if step_count >= total_steps:
                    break
                batch = [items[idx] for idx in order[s:s + micro_batch]]
                inp, att, lab = _collate_batch(batch, pad_id)
                inp, att, lab = inp.to(device), att.to(device), lab.to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(input_ids=inp, attention_mask=att, labels=lab)
                    loss = out.loss / grad_accum
                loss.backward()
                accum_loss += float(loss.detach().cpu())
                micro_idx += 1
                if micro_idx % grad_accum == 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    sched.step()
                    opt.zero_grad()
                    step_count += 1
                    losses.append(accum_loss)
                    accum_loss = 0.0
    else:
        for ep in range(int(epochs)):
            order = list(range(len(items)))
            rng.shuffle(order)
            for s in range(0, len(order), micro_batch):
                batch = [items[idx] for idx in order[s:s + micro_batch]]
                inp, att, lab = _collate_batch(batch, pad_id)
                inp, att, lab = inp.to(device), att.to(device), lab.to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(input_ids=inp, attention_mask=att, labels=lab)
                    loss = out.loss / grad_accum
                loss.backward()
                accum_loss += float(loss.detach().cpu())
                micro_idx += 1
                hit_end = (ep == int(epochs) - 1 and s + micro_batch >= len(order))
                if micro_idx % grad_accum == 0 or hit_end:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    sched.step()
                    opt.zero_grad()
                    step_count += 1
                    losses.append(accum_loss)
                    accum_loss = 0.0

    elapsed = time.perf_counter() - t0
    train_info = {
        "n_samples": len(train_records),
        "target_field": target_field,
        "epochs": float(step_count * eff_batch / max(len(train_records), 1)),
        "optimizer_steps": step_count,
        "fixed_steps_cap": max_steps,
        "initial_loss": float(losses[0]) if losses else None,
        "final_loss": float(losses[-1]) if losses else None,
        "train_time_s": float(elapsed),
    }
    return model, train_info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--train-jsonl", required=True)
    parser.add_argument("--test-jsonl", required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--only-conditions", default="")
    args = parser.parse_args()

    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_all = _load_jsonl(Path(args.train_jsonl))
    test_records = _load_jsonl(Path(args.test_jsonl))

    processor = AutoProcessor.from_pretrained(args.model_path, local_files_only=True)
    tokenizer = processor.tokenizer
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    print(f"Loading base model from {args.model_path} on {device} (bf16)...")
    base_model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16,
        device_map=device,
        local_files_only=True,
    )
    base_model.config.use_cache = False

    # Tuple: (name, n_train, target_field, max_steps_or_None, use_one_shot)
    conditions = [
        ("ZeroShot_N0", 0, "canonical_tokens", 0, False),
        ("OneShot_N0", 0, "canonical_tokens", 0, True),
        ("LoRA_NonCanonical_N400_S100", 400, "noncanonical_tokens", 100, False),
        ("LoRA_Canonical_N400_S100", 400, "canonical_tokens", 100, False),
        ("LoRA_Canonical_N100_S150", 100, "canonical_tokens", 150, False),
        ("LoRA_Canonical_N400_S150", 400, "canonical_tokens", 150, False),
        ("LoRA_Canonical_N1200_S150", min(1200, len(train_all)), "canonical_tokens", 150, False),
        ("LoRA_Canonical_N1200_S300", min(1200, len(train_all)), "canonical_tokens", 300, False),
    ]
    if args.only_conditions.strip():
        keep = {c.strip() for c in args.only_conditions.split(",") if c.strip()}
        conditions = [c for c in conditions if c[0] in keep]

    results = {"model_path": args.model_path, "n_test": len(test_records), "conditions": {}}

    for cname, n_tr, field_key, step_cap, use_one_shot in conditions:
        print(f"\n=== Running Bench 8 condition: {cname} (N={n_tr}, steps={step_cap}, field={field_key}, 1shot={use_one_shot}) ===", flush=True)
        if n_tr == 0:
            base_model.config.use_cache = True
            t_inf = time.perf_counter()
            preds = _generate_predictions(
                base_model, tokenizer, test_records, device=device,
                one_shot_example=(train_all[0] if use_one_shot else None),
                max_new_tokens=args.max_new_tokens,
            )
            results["conditions"][cname] = {
                "train_info": {
                    "n_samples": 0, "target_field": field_key, "epochs": 0,
                    "optimizer_steps": 0, "one_shot": bool(use_one_shot),
                },
                "infer_time_s": float(time.perf_counter() - t_inf),
                "predictions": preds,
            }
            base_model.config.use_cache = False
            gc.collect()
            torch.cuda.empty_cache()
        else:
            subset = train_all[:n_tr]
            peft_model, train_info = _train_lora(
                base_model,
                tokenizer,
                subset,
                target_field=field_key,
                epochs=args.epochs,
                max_steps=step_cap,
                seed=args.seed,
                device=device,
            )
            peft_model.gradient_checkpointing_disable()
            peft_model.config.use_cache = True
            t_inf = time.perf_counter()
            preds = _generate_predictions(
                peft_model, tokenizer, test_records, device=device,
                one_shot_example=None, max_new_tokens=args.max_new_tokens,
            )
            inf_s = float(time.perf_counter() - t_inf)
            print(f"  Done {cname}: train={train_info['train_time_s']:.1f}s (loss {train_info['initial_loss']:.3f}->{train_info['final_loss']:.3f}), infer={inf_s:.1f}s", flush=True)
            results["conditions"][cname] = {
                "train_info": train_info,
                "infer_time_s": inf_s,
                "predictions": preds,
            }
            # Unload LoRA cleanly so next condition starts from exact identical frozen base weights
            base_model = peft_model.unload()
            base_model.config.use_cache = False
            del peft_model
            gc.collect()
            torch.cuda.empty_cache()

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved Bench 8 raw predictions to {out_path}", flush=True)


if __name__ == "__main__":
    main()
