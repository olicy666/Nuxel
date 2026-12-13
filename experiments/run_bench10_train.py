"""Benchmark 10 (v0.4): Strictly Equal-Information Multi-Codec 3-Seed LoRA Trainer,
Stratified 1:1:2 Mixed-Prompt Schedule, Controlled Direct vs <calc> Ablation,
and v0.3 Size-Sorted vs v0.4 Closest-Identity Canonicalization Ablation.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from physel3d.factory import build_stratified_mixed_schedule


# Verbatim identical physical construction & field-semantic specification shared across ALL codecs (closes Astra M2)
EQUAL_INFO_SEMANTICS_PREFIX = (
    "You are a direct Physel-3D world generator. Given a physical scene specification, emit the Physel-3D world "
    "representation directly without using Blender or external code.\n"
    "Physical conventions: fixed table top at z=0 (table center z=-sz, default fixed material mass=50.00kg, "
    "friction=0.50, stiffness=5000N/m, yield=500.0N, rel_std=0); resting object center z=sz+0.001; stacked top object "
    "center z=2*sz_base+sz_top+0.002; prismatic drawer center z=sz+0.06; hollow vessel cavity (sign=-1, level=1, "
    "parent=1) has r_cav=r-wall, h_cav=h-0.5*wall, z_cav=z_outer+wall, structural mass=0 and rel_m=0. "
    "Derived measurement laws: half_size=full_dims/2, mass=weight/|g|, friction=breakaway_force/normal_load, "
    "stiffness=spring_force/(indentation_mm/1000), yield_N=crush_limit_mN/1000.\n"
    "Unified World Schema (exact fields & order):\n"
    "- Field F (6): gx, gy, gz, scale_ref_m (0.10), mass_ref_kg (0.50), env_damping (0.01).\n"
    "- Body B (3): regime (fixed|rigid|articulated|elastoplastic|granular|fluid), container (0-based body idx or none), fill_ratio.\n"
    "- Physel P (20): meta=(level<<3)|(neg<<2)|q_largest (0..31; neg=1 if sign=-1 else 0; q_largest=index 0..3 of largest |q|), "
    "parent (0=root, k+1=physel p_k), x, y, z, smallest-3 quat (qa, qb, qc; q_max=sqrt(1-qa^2-qb^2-qc^2)), "
    "sx, sy, sz, e1, e2, mass, friction, stiffness, yield_f, rel_m, rel_mu, rel_k.\n"
    "- Joint Edge EJ (7): jtype (0=prismatic, 1=revolute), body_a_idx, body_b_idx, axis_id (0..5=+X,+Y,+Z,-X,-Y,-Z), limit, static_fric, damp.\n"
)

V04_CODEC_RULES = {
    "opaque_10bit": (
        "Serialization (Opaque 10-Bit Discrete): enclose in <W>...</W> with lines F (6 ints), B regime container(-|idx) fill, "
        "P (20 ints), /B, EJ (7 ints). Discrete bins use n_bins=1024: symmetric ranges use 0..1022 (exact 0->511), "
        "asymmetric ranges use 0..1023. Normalized pos_hat=pos/L_ref, size_hat=size/L_ref. Ranges: "
        "gravity[-20,20], log10(scale_ref)[-2,1], log10(mass_ref)[-3,3], log10(damp+0.001)[-3,1.5], pos_hat[-12,12], "
        "quat_s3[-0.7071,0.7071], log10(size_hat)[-2,1.5], eps[0.1,2.0], log10(mass)[-3,3], log10(mu)[-2,0.5], "
        "log10(k)[1,7], log10(Fy)[-1,4], rel_std[0,1.5], fill[0,1], joint_limit[0,3.2], log10(j_param)[-2,2.5]. "
        "Cavities (sign=-1) use mass_bin=0 and rel_m_bin=0."
    ),
    "material_decimal": (
        "Serialization (Material-Decimal Hybrid): enclose in <W>...</W> with lines F, B, P, /B, EJ. Use 10-bit discrete bins "
        "(identical RANGES and 0..1022/0..1023 rules as Opaque-10bit) for F, B, EJ, and P geometry/uncertainty slots, "
        "EXCEPT P slots 14..17 (mass, friction, stiffness, yield_f) use ties-to-even SI decimals: mass %.2f (0 for cavity), "
        "friction %.2f, stiffness %.0f, yield_f %.1f."
    ),
    "full_decimal": (
        "Serialization (Full-Decimal Fixed-Slot): enclose in <W>...</W> with lines F (6 vals), B regime container(-|idx) fill, "
        "P (20 vals), /B, EJ (7 vals). Use direct SI units (ties-to-even; print exact zero strictly as 0): "
        "%.4f for x,y,z,qa,qb,qc,sx,sy,sz,limit; %.2f for gravity,scale_ref,mass_ref,damp,fill,e1,e2,mass,friction,rel_m,rel_mu,rel_k; "
        "%.0f for stiffness; %.1f for yield_f,static_fric,damp. Cavities (sign=-1) use mass=0 and rel_m=0."
    ),
    "compact_json": (
        "Serialization (Compact Canonical JSON): output a single bare JSON object with no prose: "
        "{\"f\":[6 vals],\"b\":[{\"r\":regime,\"c\":null_or_int,\"fl\":fill,\"p\":[[20 vals],...]}],\"e\":[[\"J\",7 vals],...]}. "
        "Use identical SI units and ties-to-even precisions as Full-Decimal (4 dec geom/quat/limit, 2 dec field/eps/mass/mu/rel, "
        "0 dec stiffness, 1 dec yield/joint; 0 for zero and cavity mass/rel_m)."
    ),
}

CALC_ADDENDUM = (
    "\nStructured Calculation Format: before <W>...</W>, first emit a <calc>...</calc> block with one line per dynamic body "
    "(b1, b2, ...) showing the derived parameters (m=..., mu=..., k=..., Fy=...), then emit the exact matching <W>...</W> block."
)


def get_system_prompt(codec: str, use_calc: bool = False) -> str:
    base = EQUAL_INFO_SEMANTICS_PREFIX + V04_CODEC_RULES[codec]
    return (base + CALC_ADDENDUM) if use_calc else base


# Base condition specs:
# base_name -> (codec, target_key, train_mode["mixed"|"si"], use_calc, n_train, max_steps, eval_specs)
BASE_CONDITIONS = {
    "Opaque10_Direct": (
        "opaque_10bit", "opaque_10bit", "mixed", False, 1200, 150,
        [("test_si", "test", "prompt_si"), ("test_derived_easy", "test", "prompt_derived_easy"),
         ("test_derived_hard", "test", "prompt_derived_hard"), ("cf_derived_hard", "cf", "prompt_derived_hard")],
    ),
    "MaterialDecimal_Direct": (
        "material_decimal", "material_decimal", "mixed", False, 1200, 150,
        [("test_si", "test", "prompt_si"), ("test_derived_easy", "test", "prompt_derived_easy"),
         ("test_derived_hard", "test", "prompt_derived_hard"), ("cf_derived_hard", "cf", "prompt_derived_hard")],
    ),
    "FullDecimal_Direct": (
        "full_decimal", "full_decimal", "mixed", False, 1200, 150,
        [("test_si", "test", "prompt_si"), ("test_derived_easy", "test", "prompt_derived_easy"),
         ("test_derived_hard", "test", "prompt_derived_hard"), ("cf_derived_hard", "cf", "prompt_derived_hard")],
    ),
    "CompactJSON_Direct": (
        "compact_json", "compact_json", "mixed", False, 1200, 150,
        [("test_si", "test", "prompt_si"), ("test_derived_easy", "test", "prompt_derived_easy"),
         ("test_derived_hard", "test", "prompt_derived_hard"), ("cf_derived_hard", "cf", "prompt_derived_hard")],
    ),
    "FullDecimal_Calc": (
        "full_decimal", "full_decimal_calc", "mixed", True, 1200, 150,
        [("test_si", "test", "prompt_si"), ("test_derived_easy", "test", "prompt_derived_easy"),
         ("test_derived_hard", "test", "prompt_derived_hard"), ("cf_derived_hard", "cf", "prompt_derived_hard")],
    ),
    "FullDecimal_OldCanon_N400_S100": (
        "full_decimal", "full_decimal_oldcanon", "si", False, 400, 100,
        [("test_si", "test", "prompt_si")],
    ),
    "FullDecimal_NewCanon_N400_S100": (
        "full_decimal", "full_decimal", "si", False, 400, 100,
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


def _resolve_target_text(record: dict, target_key: str, prompt_key: str) -> str:
    if target_key == "full_decimal_calc":
        suffix = {"prompt_si": "si", "prompt_derived_easy": "easy", "prompt_derived_hard": "hard"}[prompt_key]
        return record["targets"][f"full_decimal_calc_{suffix}"]
    return record["targets"][target_key]


def _build_training_presentations(
    tokenizer,
    train_records: list[dict],
    codec: str,
    target_key: str,
    train_mode: str,
    use_calc: bool,
    schedule_seed: int = 2026,
) -> tuple[list[list[dict]], dict]:
    """Build epoch-separated tokenized presentations (fixed prompt assignments across seeds/codecs)."""
    sys_prompt = get_system_prompt(codec, use_calc=use_calc)
    eos_id = tokenizer.eos_token_id

    if train_mode == "mixed":
        sched = build_stratified_mixed_schedule(train_records, seed=schedule_seed)
        n = len(train_records)
        epoch_pairs = [sched[:n], sched[n:]]
    else:
        epoch_pairs = [[(i, "prompt_si") for i in range(len(train_records))]]

    epochs_items: list[list[dict]] = []
    target_lens, seq_lens = [], []
    for ep_list in epoch_pairs:
        ep_items = []
        for idx, pk in ep_list:
            r = train_records[idx]
            msgs = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": r[pk]}]
            p_txt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            t_txt = _resolve_target_text(r, target_key, pk)
            p_ids = tokenizer(p_txt, add_special_tokens=False)["input_ids"]
            t_ids = tokenizer(t_txt, add_special_tokens=False)["input_ids"] + [eos_id]
            ep_items.append({"input_ids": p_ids + t_ids, "labels": [-100] * len(p_ids) + t_ids})
            target_lens.append(len(t_ids))
            seq_lens.append(len(p_ids) + len(t_ids))
        epochs_items.append(ep_items)

    stats = {
        "sys_prompt_sha256": hashlib.sha256(sys_prompt.encode("utf-8")).hexdigest()[:16],
        "mean_target_bpe_tokens": float(np.mean(target_lens)),
        "max_target_bpe_tokens": int(np.max(target_lens)),
        "mean_seq_bpe_tokens": float(np.mean(seq_lens)),
        "max_seq_bpe_tokens": int(np.max(seq_lens)),
    }
    return epochs_items, stats


def _collate_batch(batch: list[dict], pad_id: int):
    max_len = max(len(x["input_ids"]) for x in batch)
    inp, att, lab = [], [], []
    pad_tokens = 0
    for x in batch:
        pn = max_len - len(x["input_ids"])
        pad_tokens += pn
        inp.append(x["input_ids"] + [pad_id] * pn)
        att.append([1] * len(x["input_ids"]) + [0] * pn)
        lab.append(x["labels"] + [-100] * pn)
    return (
        torch.tensor(inp, dtype=torch.long),
        torch.tensor(att, dtype=torch.long),
        torch.tensor(lab, dtype=torch.long),
        max_len * len(batch),
        pad_tokens,
    )


@torch.no_grad()
def _generate_predictions(
    model,
    tokenizer,
    records: list[dict],
    codec: str,
    prompt_key: str,
    use_calc: bool,
    device: str,
    batch_size: int = 8,
    max_new_tokens: int = 768,
) -> dict:
    model.eval()
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    sys_prompt = get_system_prompt(codec, use_calc=use_calc)
    eos_id = tokenizer.eos_token_id

    t0 = time.perf_counter()
    preds, gen_lens = [], []
    trunc_cnt = 0
    for start in range(0, len(records), batch_size):
        chunk = records[start:start + batch_size]
        texts = [
            tokenizer.apply_chat_template(
                [{"role": "system", "content": sys_prompt}, {"role": "user", "content": r[prompt_key]}],
                tokenize=False, add_generation_prompt=True,
            )
            for r in chunk
        ]
        enc = tokenizer(texts, return_tensors="pt", padding=True).to(device)
        out = model.generate(
            **enc, max_new_tokens=max_new_tokens, do_sample=False,
            pad_token_id=tokenizer.pad_token_id, eos_token_id=eos_id,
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
                "id": r["id"], "archetype": r["archetype"],
                "prediction": tokenizer.decode(seq[in_len:], skip_special_tokens=True).strip(),
            })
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
    target_key: str,
    train_mode: str,
    use_calc: bool,
    max_steps: int,
    micro_batch: int = 1,
    grad_accum: int = 16,
    lr: float = 3e-4,
    seed: int = 42,
    device: str = "cuda",
):
    from peft import LoraConfig, get_peft_model

    _set_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    lora_cfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_cfg)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()

    epochs_items, bpe_stats = _build_training_presentations(
        tokenizer, train_records, codec, target_key, train_mode, use_calc, schedule_seed=2026,
    )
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
    ep_cursor = 0
    total_batch_tokens = 0
    total_pad_tokens = 0
    total_supervised_tokens = 0
    opt.zero_grad()

    while step_count < total_steps:
        items = epochs_items[ep_cursor % len(epochs_items)]
        ep_cursor += 1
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
    peak_vram_gib = float(torch.cuda.max_memory_allocated() / (1024.0 ** 3)) if torch.cuda.is_available() else 0.0
    train_info = {
        "n_samples": len(train_records),
        "codec": codec,
        "target_key": target_key,
        "train_mode": train_mode,
        "use_calc": bool(use_calc),
        "seed": int(seed),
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


def run_phase0_throughput_check(model_path: str, train_records: list[dict], out_json: Path) -> None:
    """Measure FULL-corpus (all 1200 records!) BPE lengths, worst-case VRAM, and 5-step real throughput."""
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    tokenizer = processor.tokenizer
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    bpe_full = {}
    for label, codec, tkey, use_calc in (
        ("opaque_10bit", "opaque_10bit", "opaque_10bit", False),
        ("full_decimal", "full_decimal", "full_decimal", False),
        ("compact_json", "compact_json", "compact_json", False),
        ("full_decimal_calc", "full_decimal", "full_decimal_calc", True),
    ):
        _, st = _build_training_presentations(tokenizer, train_records, codec, tkey, "mixed", use_calc)
        bpe_full[label] = st

    base_model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_path, dtype=torch.bfloat16, device_map=device, local_files_only=True,
    )
    base_model.config.use_cache = False
    t0 = time.perf_counter()
    peft_m, info = _train_lora(
        base_model, tokenizer, train_records, codec="full_decimal",
        target_key="full_decimal_calc", train_mode="mixed", use_calc=True,
        max_steps=5, micro_batch=1, grad_accum=16, seed=42, device=device,
    )
    est_150_min = (info["train_time_s"] / 5.0) * 150.0 / 60.0
    out = {
        "model_path": model_path,
        "corpus_size": len(train_records),
        "bpe_full_corpus_stats": bpe_full,
        "throughput_5step_full_decimal_calc": {
            "time_5_steps_s": info["train_time_s"],
            "est_150_steps_min": est_150_min,
            "peak_vram_gib": info["peak_vram_gib"],
            "safe_under_22gib": bool(info["peak_vram_gib"] < 22.0),
        },
    }
    base_model = peft_m.unload()
    del peft_m, base_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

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
    parser.add_argument("--adapter-dir", default="results_v04/adapters")
    parser.add_argument("--only-conditions", default="")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--micro-batch", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--phase0-throughput-check", action="store_true")
    args = parser.parse_args()

    train_all = _load_jsonl(Path(args.train_jsonl))
    if args.phase0_throughput_check:
        run_phase0_throughput_check(args.model_path, train_all, Path(args.out_json))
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

    print(f"Loading Qwen3-VL-4B-Instruct on {device} (bf16, seed={args.seed})...", flush=True)
    base_model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model_path, dtype=torch.bfloat16, device_map=device, local_files_only=True,
    )
    base_model.config.use_cache = False

    cond_names = list(BASE_CONDITIONS.keys())
    if args.only_conditions.strip():
        keep = [c.strip() for c in args.only_conditions.split(",") if c.strip()]
        cond_names = [c for c in keep if c in BASE_CONDITIONS]

    adapter_root = Path(args.adapter_dir)
    adapter_root.mkdir(parents=True, exist_ok=True)
    results = {"model_path": args.model_path, "seed": int(args.seed), "n_test": len(test_records), "conditions": {}}

    for base_name in cond_names:
        codec, target_key, train_mode, use_calc, n_tr, step_cap, eval_specs = BASE_CONDITIONS[base_name]
        cname = f"{base_name}_seed{args.seed}"
        print(
            f"\n=== Bench 10 Condition: {cname} (codec={codec}, target={target_key}, "
            f"mode={train_mode}, calc={use_calc}, N={n_tr}, steps={step_cap}) ===",
            flush=True,
        )
        subset = train_all[:min(n_tr, len(train_all))]
        peft_model, train_info = _train_lora(
            base_model, tokenizer, subset, codec=codec, target_key=target_key,
            train_mode=train_mode, use_calc=use_calc, max_steps=step_cap,
            micro_batch=args.micro_batch, grad_accum=args.grad_accum, seed=args.seed, device=device,
        )
        save_path = adapter_root / cname
        peft_model.save_pretrained(str(save_path))
        train_info["adapter_path"] = str(save_path)
        print(
            f"  Trained {cname}: {train_info['train_time_s']:.1f}s | "
            f"loss {train_info['initial_loss']:.3f}->{train_info['final_loss']:.3f} | "
            f"peak_vram={train_info['peak_vram_gib']:.2f} GiB | max_seq={train_info['max_seq_bpe_tokens']}",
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
                use_calc=use_calc, device=device, max_new_tokens=args.max_new_tokens,
            )
            print(
                f"  Eval {split_name}: {eval_out[split_name]['infer_time_s']:.1f}s "
                f"(trunc={eval_out[split_name]['truncation_count']}, mean_tok={eval_out[split_name]['mean_gen_tokens']:.1f})",
                flush=True,
            )

        results["conditions"][cname] = {
            "base_condition": base_name,
            "seed": int(args.seed),
            "codec": codec,
            "expect_calc": bool(use_calc),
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
    print(f"\nSaved Bench 10 shard to {out_path}", flush=True)


if __name__ == "__main__":
    main()
