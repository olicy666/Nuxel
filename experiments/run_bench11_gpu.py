"""GPU Runner for Physel-3D v0.5 Bench 11:
- Wave 11A: Zero-shot stress evaluation of ALL 12 saved v0.4 adapters (4 conditions x 3 seeds) on 7 stress suites.
- Wave 11B: 3-seed noisy/variable-precision training (`Opaque10_Direct_v05Noisy`, `FullDecimal_Direct_v05Noisy`,
  `FullDecimal_Calc_v05Noisy`) with observed-quotient supervision, evaluated on all 7 stress suites!
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch

from experiments.run_bench10_train import (
    _generate_predictions,
    _load_jsonl,
    _train_lora,
    get_system_prompt,
)
from physel3d.factory import build_stratified_mixed_schedule


STRESS_SUITE_NAMES = (
    "clean4_elastic",
    "round2",
    "round2_pad4",
    "noisy15",
    "unseen_dx_clean4",
    "unseen_irreg_dx",
    "stress_cf40",
)

WAVE11A_ADAPTERS = (
    ("Opaque10_Direct", "opaque_10bit", False),
    ("FullDecimal_Direct", "full_decimal", False),
    ("CompactJSON_Direct", "compact_json", False),
    ("FullDecimal_Calc", "full_decimal", True),
)

WAVE11B_CONDITIONS = {
    "Opaque10_Direct_v05Noisy": ("opaque_10bit", "opaque_10bit_obs_mixed", False),
    "FullDecimal_Direct_v05Noisy": ("full_decimal", "full_decimal_obs_mixed", False),
    "FullDecimal_Calc_v05Noisy": ("full_decimal", "full_decimal_calc_obs_mixed", True),
}


def _load_stress_suites(bench11_dir: Path) -> dict[str, list[dict]]:
    return {s: _load_jsonl(bench11_dir / f"suite_{s}.jsonl") for s in STRESS_SUITE_NAMES}


def _train_lora_v05_noisy(
    base_model,
    tokenizer,
    train_records: list[dict],
    codec: str,
    target_mode: str,
    use_calc: bool,
    max_steps: int,
    micro_batch: int,
    grad_accum: int,
    seed: int,
    device: str,
    lr: float = 3e-4,
):
    """Same exact LoRA recipe as Bench 10, routing DerivedHard targets to observed-quotient supervision!"""
    import hashlib
    from peft import LoraConfig, get_peft_model

    # Build temporary records where Hard targets point to `*_hard_obs` so `_train_lora` reuses exact same schedule & optimizer!
    remapped = []
    for r in train_records:
        rc = dict(r)
        tg = dict(r["targets"])
        if target_mode == "opaque_10bit_obs_mixed":
            tg["opaque_10bit_hard_v05"] = tg["opaque_10bit_hard_obs"]
            tkey = "opaque_10bit_v05_obs"
        elif target_mode == "full_decimal_obs_mixed":
            tg["full_decimal_hard_v05"] = tg["full_decimal_hard_obs"]
            tkey = "full_decimal_v05_obs"
        else:
            tg["full_decimal_calc_hard"] = tg["full_decimal_calc_hard_obs"]
            tkey = "full_decimal_calc"
        rc["targets"] = tg
        remapped.append(rc)

    # For Direct obs-mixed, build explicit epoch items where SI/Easy use clean targets and Hard uses observed-quotient targets!
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    sys_prompt = get_system_prompt(codec, use_calc=use_calc)
    eos_id = tokenizer.eos_token_id
    schedule = build_stratified_mixed_schedule(remapped, seed=202642)
    n = len(remapped)
    epochs_items = []
    target_lens, seq_lens = [], []
    for ep in range(2):
        ep_items = []
        for idx, pk in schedule[ep * n:(ep + 1) * n]:
            r = remapped[idx]
            p_txt = tokenizer.apply_chat_template(
                [{"role": "system", "content": sys_prompt}, {"role": "user", "content": r[pk]}],
                tokenize=False, add_generation_prompt=True,
            )
            if use_calc:
                if pk == "prompt_si":
                    t_txt = r["targets"]["full_decimal_calc_si"]
                elif pk == "prompt_derived_easy":
                    t_txt = r["targets"]["full_decimal_calc_easy"]
                else:
                    t_txt = r["targets"]["full_decimal_calc_hard_obs"]
            else:
                if pk == "prompt_derived_hard":
                    t_txt = r["targets"][f"{codec}_hard_obs"]
                else:
                    t_txt = r["targets"][codec]
            p_ids = tokenizer(p_txt, add_special_tokens=False)["input_ids"]
            t_ids = tokenizer(t_txt, add_special_tokens=False)["input_ids"] + [eos_id]
            ep_items.append({"input_ids": p_ids + t_ids, "labels": [-100] * len(p_ids) + t_ids})
            target_lens.append(len(t_ids))
            seq_lens.append(len(p_ids) + len(t_ids))
        epochs_items.append(ep_items)

    lora_cfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base_model, lora_cfg)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.train()

    import math
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    def _lr_lambda(step: int) -> float:
        warmup = max(2, int(0.08 * max_steps))
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = (step - warmup) / max(1, max_steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    step_count = 0
    losses = []
    total_batch_tokens = 0
    total_supervised_tokens = 0
    opt.zero_grad()

    for ep in range(4):
        if step_count >= max_steps:
            break
        ep_items = epochs_items[ep % len(epochs_items)]
        perm = rng.permutation(len(ep_items))
        micro_idx = 0
        accum_loss = 0.0
        for p_start in range(0, len(perm), micro_batch):
            if step_count >= max_steps:
                break
            b_idxs = perm[p_start:p_start + micro_batch]
            batch = [ep_items[int(i)] for i in b_idxs]
            max_len = max(len(x["input_ids"]) for x in batch)
            inp = torch.tensor([x["input_ids"] + [pad_id] * (max_len - len(x["input_ids"])) for x in batch], dtype=torch.long, device=device)
            att = torch.tensor([[1] * len(x["input_ids"]) + [0] * (max_len - len(x["input_ids"])) for x in batch], dtype=torch.long, device=device)
            lab = torch.tensor([x["labels"] + [-100] * (max_len - len(x["labels"])) for x in batch], dtype=torch.long, device=device)
            total_batch_tokens += int(inp.numel())
            total_supervised_tokens += int((lab != -100).sum().item())
            out = model(input_ids=inp, attention_mask=att, labels=lab)
            loss = out.loss / grad_accum
            loss.backward()
            accum_loss += float(loss.item())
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
    peak_vram = float(torch.cuda.max_memory_allocated() / (1024.0 ** 3)) if torch.cuda.is_available() else 0.0
    train_info = {
        "n_samples": len(train_records),
        "codec": codec,
        "target_mode": target_mode,
        "use_calc": bool(use_calc),
        "seed": int(seed),
        "optimizer_steps": step_count,
        "initial_loss": float(losses[0]) if losses else None,
        "final_loss": float(losses[-1]) if losses else None,
        "train_time_s": float(elapsed),
        "peak_vram_gib": peak_vram,
        "train_total_tokens": int(total_batch_tokens),
        "train_supervised_tokens": int(total_supervised_tokens),
        "sys_prompt_sha256": hashlib.sha256(sys_prompt.encode("utf-8")).hexdigest()[:16],
        "mean_target_bpe_tokens": float(np.mean(target_lens)),
        "max_target_bpe_tokens": int(np.max(target_lens)),
        "max_seq_bpe_tokens": int(np.max(seq_lens)),
    }
    return model, train_info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wave", choices=("11A", "11B"), required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--bench11-dir", default="results_v05_arith")
    parser.add_argument("--v04-adapter-dir", default="results_v04/adapters")
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=150)
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    args = parser.parse_args()

    from peft import PeftModel
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    bench11_dir = Path(args.bench11_dir)
    suites = _load_stress_suites(bench11_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(args.model_path, local_files_only=True)
    tokenizer = processor.tokenizer
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    print(f"Loading Qwen3-VL-4B-Instruct on {device} (Wave {args.wave}, seed={args.seed})...", flush=True)
    base_model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model_path, dtype=torch.bfloat16, device_map=device, local_files_only=True,
    )
    base_model.config.use_cache = False

    results = {"wave": args.wave, "model_path": args.model_path, "seed": int(args.seed), "conditions": {}}

    if args.wave == "11A":
        v04_root = Path(args.v04_adapter_dir)
        for base_name, codec, use_calc in WAVE11A_ADAPTERS:
            cname = f"{base_name}_seed{args.seed}"
            ap = v04_root / cname
            assert ap.exists(), f"Missing v0.4 adapter: {ap}"
            print(f"\n=== Wave 11A Zero-Shot Stress Eval: {cname} ===", flush=True)
            peft_m = PeftModel.from_pretrained(base_model, str(ap))
            peft_m.config.use_cache = True
            eval_out = {}
            for sname, srecs in suites.items():
                eval_out[sname] = _generate_predictions(
                    peft_m, tokenizer, srecs, codec=codec, prompt_key="prompt_derived_hard",
                    use_calc=use_calc, device=device, batch_size=args.eval_batch_size, max_new_tokens=args.max_new_tokens,
                )
                print(
                    f"  {sname:18s}: {eval_out[sname]['infer_time_s']:.1f}s "
                    f"(trunc={eval_out[sname]['truncation_count']}, mean_tok={eval_out[sname]['mean_gen_tokens']:.1f})",
                    flush=True,
                )
            results["conditions"][cname] = {
                "base_condition": base_name,
                "wave": "11A",
                "seed": int(args.seed),
                "codec": codec,
                "expect_calc": bool(use_calc),
                "adapter_path": str(ap),
                "eval_splits": eval_out,
            }
            base_model = peft_m.unload()
            base_model.config.use_cache = False
            del peft_m
            gc.collect()
            torch.cuda.empty_cache()

    else:  # Wave 11B
        train_records = _load_jsonl(bench11_dir / "corpus_train_v05_noisy.jsonl")
        adapter_root = bench11_dir / "adapters"
        adapter_root.mkdir(parents=True, exist_ok=True)
        for base_name, (codec, tmode, use_calc) in WAVE11B_CONDITIONS.items():
            cname = f"{base_name}_seed{args.seed}"
            print(f"\n=== Wave 11B Noisy Training: {cname} (codec={codec}, calc={use_calc}) ===", flush=True)
            peft_m, tinfo = _train_lora_v05_noisy(
                base_model, tokenizer, train_records, codec=codec, target_mode=tmode,
                use_calc=use_calc, max_steps=args.max_steps, micro_batch=1, grad_accum=16,
                seed=args.seed, device=device,
            )
            save_path = adapter_root / cname
            peft_m.save_pretrained(str(save_path))
            tinfo["adapter_path"] = str(save_path)
            print(
                f"  Trained {cname}: {tinfo['train_time_s']:.1f}s | loss {tinfo['initial_loss']:.3f}->{tinfo['final_loss']:.3f} "
                f"| sup_tok={tinfo['train_supervised_tokens']} | peak_vram={tinfo['peak_vram_gib']:.2f} GiB",
                flush=True,
            )
            peft_m.gradient_checkpointing_disable()
            peft_m.config.use_cache = True
            eval_out = {}
            for sname, srecs in suites.items():
                eval_out[sname] = _generate_predictions(
                    peft_m, tokenizer, srecs, codec=codec, prompt_key="prompt_derived_hard",
                    use_calc=use_calc, device=device, batch_size=args.eval_batch_size, max_new_tokens=args.max_new_tokens,
                )
                print(
                    f"  {sname:18s}: {eval_out[sname]['infer_time_s']:.1f}s "
                    f"(trunc={eval_out[sname]['truncation_count']}, mean_tok={eval_out[sname]['mean_gen_tokens']:.1f})",
                    flush=True,
                )
            results["conditions"][cname] = {
                "base_condition": base_name,
                "wave": "11B",
                "seed": int(args.seed),
                "codec": codec,
                "expect_calc": bool(use_calc),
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
    print(f"\nSaved Bench 11 Wave {args.wave} shard to {out_path}", flush=True)


if __name__ == "__main__":
    main()
