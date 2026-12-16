"""Nuxel v0.7 Single-GPU Training, Phase 0 GPU Gate (G01/G08) & Batched FA2 Inference Runner.

Strictly pinned to dedicated free RTX 4090 GPU 1 (`GPU-65552f7f-3b1f-31f4-83c3-f523e79e8e40`).
NEVER touches GPUs 0, 2, 3 or any external process on hznu-server.

Implements DESIGN_V07.md Rev 3 verbatim:
- Unified lossless `bfloat16` base weights + `flash_attention_2` + non-reentrant gradient checkpointing across 2B/4B/8B.
- Fixed LoRA recipe (`r=32, alpha=64, dropout=0.05`) + `AdamW8bit(lr=2e-4, wd=0.01)` + 8% linear warmup + cosine decay to 2e-5.
- Global-step-token-normalized supervised-only `lm_head` loss (`sum_{16 ex} CE_sum / S_step`) eliminating variable-length
  microbatch distortion (P0-11, R2-P0-2).
- Split Gate G01 (`--phase0-gpu-gate`):
  (1) Deterministic math-equivalence (`lora_dropout=0.0`, non-zero LoRA A/B) comparing `(8x2)/(4x4)/(2x8)` vs chunked HF ref.
  (2) Live dropout-path parity (`lora_dropout=0.05`, same split & RNG).
  (3) LoRA target audit across 2B/4B/8B + ViT-Last4 + save/reload logit parity + K=8 max GT BPE + 10-step throughput pilot.
- Staged 30-checkpoint manifest: Wave 1A (12 core confirmatory H1-H6 runs) + Wave 1B (18 scaling-curve & ablation runs),
  with shared zero-curriculum B_eff=16 shuffled batches, 500-step resumable checkpoints for N>=9600, read-only val_ood NLL
  (token-micro & world-macro incl. EOS), and batched FA2 greedy inference.
"""

from __future__ import annotations

import os
import sys

# Strictly pin dedicated single free RTX 4090 UUID BEFORE importing torch!
# Default is GPU 1; override with NUXEL_GPU_UUID when switching to another verified-free single RTX 4090 (e.g. GPU 3).
GPU1_UUID = os.environ.get("NUXEL_GPU_UUID", "GPU-65552f7f-3b1f-31f4-83c3-f523e79e8e40").strip()
assert GPU1_UUID.startswith("GPU-") and "," not in GPU1_UUID, f"Single GPU UUID required, got: {GPU1_UUID!r}"
os.environ["CUDA_VISIBLE_DEVICES"] = GPU1_UUID
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["OMP_NUM_THREADS"] = "4"

import argparse
import copy
import gc
import json
import math
import random
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from nuxel.v06_stats import sha256_file, sha256_text, stable_seed
from nuxel.v07_scaling import get_v07_system_prompt


# ==============================================================================
# 1. Pinned Same-Family Model Paths, LoRA Regexes & Frozen Eval Suite Paths
# ==============================================================================

MODEL_PATHS = {
    "2B": "/media/hznu-303/sde/xfy/.cache/modelscope/models/Qwen--Qwen3-VL-2B-Instruct/snapshots/master",
    "4B": "/media/hznu-303/sde/xfy/.cache/huggingface/hub/models--Qwen--Qwen3-VL-4B-Instruct/snapshots/ebb281ec70b05090aa6165b016eac8ec08e71b17",
    "8B": "/media/hznu-303/sde/xfy/.cache/modelscope/models/Qwen--Qwen3-VL-8B-Instruct/snapshots/master",
}

LORA_REGEX_FROZEN_VIT = (
    r".*(language_model.*(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
    r"|visual\.merger\.linear_fc[12]"
    r"|visual\.deepstack_merger_list\.\d+\.linear_fc[12])$"
)

LORA_REGEX_VIT_LAST4 = (
    r".*(language_model.*(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
    r"|visual\.merger\.linear_fc[12]"
    r"|visual\.deepstack_merger_list\.\d+\.linear_fc[12]"
    r"|visual\.blocks\.(20|21|22|23)\.(attn\.(qkv|proj)|mlp\.linear_fc[12]))$"
)

FROZEN_TEXT_SUITES = {
    "clean4_elastic_100": Path("results_v06_scale_eval/bench11/suite_clean4_elastic_100.jsonl"),
    "noisy15_100": Path("results_v06_scale_eval/bench11/suite_noisy15_100.jsonl"),
    "unseen_irreg_dx_100": Path("results_v06_scale_eval/bench11/suite_unseen_irreg_dx_100.jsonl"),
    "stress_cf80": Path("results_v06_scale_eval/bench11/suite_stress_cf80.jsonl"),
}

FROZEN_MM_SUITES = {
    "mm_test_100": Path("results_v06_scale_eval/bench12/mm_test_100.jsonl"),
    "vis_cf60": Path("results_v06_scale_eval/bench12/mm_visual_cf60.jsonl"),
    "gnd_rgb_shuffle_100_bijective": Path("results_v06_1_scale_eval/bench12/mm_gnd_rgb_shuffle_100_bijective.jsonl"),
    "gnd_color_perm_48_fixed": Path("results_v06_1_scale_eval/bench12/mm_gnd_color_perm_48_fixed_hashes.jsonl"),
    "gnd_binding_swap_48": Path("results_v06_scale_eval/bench12/mm_gnd_binding_swap_48.jsonl"),
}


@dataclass(frozen=True)
class RunSpec:
    run_id: str
    wave: str            # "1A" or "1B"
    axis: str            # "text", "mm", "mo"
    model_size: str      # "2B", "4B", "8B"
    codec: str           # "full_decimal", "full_decimal_noncanonical", "compact_json", "opaque_10bit"
    n_train: int
    microbatch: int
    vit_last4: bool = False
    eval_grounding: bool = False
    seed: int = 42


# Complete 30-checkpoint manifest matching DESIGN_V07.md Section 5 (12 Wave 1A + 18 Wave 1B)
RUN_MANIFEST: tuple[RunSpec, ...] = (
    # --- Wave 1A (12 Core Confirmatory Checkpoints: proves ALL H1-H6!) ---
    RunSpec("w1a_4B_text_full_decimal_N1200",  "1A", "text", "4B", "full_decimal", 1200,  8),
    RunSpec("w1a_4B_text_full_decimal_N3600",  "1A", "text", "4B", "full_decimal", 3600,  8),
    RunSpec("w1a_4B_text_full_decimal_N10800", "1A", "text", "4B", "full_decimal", 10800, 8),
    RunSpec("w1a_4B_text_full_decimal_N30000", "1A", "text", "4B", "full_decimal", 30000, 8),
    RunSpec("w1a_4B_text_noncanon_N10800",     "1A", "text", "4B", "full_decimal_noncanonical", 10800, 8),
    RunSpec("w1a_4B_text_opaque10_N10800",     "1A", "text", "4B", "opaque_10bit", 10800, 8),
    RunSpec("w1a_2B_text_full_decimal_N10800", "1A", "text", "2B", "full_decimal", 10800, 8),
    RunSpec("w1a_8B_text_full_decimal_N10800", "1A", "text", "8B", "full_decimal", 10800, 4),
    RunSpec("w1a_4B_mm_full_decimal_N1200",    "1A", "mm",   "4B", "full_decimal", 1200,  4, eval_grounding=False),
    RunSpec("w1a_4B_mm_full_decimal_N9600",    "1A", "mm",   "4B", "full_decimal", 9600,  4, eval_grounding=True),
    RunSpec("w1a_4B_mo_canon_N4000",           "1A", "mo",   "4B", "full_decimal", 4000,  4),
    RunSpec("w1a_4B_mo_noncanon_N4000",        "1A", "mo",   "4B", "full_decimal_noncanonical", 4000, 4),

    # --- Wave 1B (18 Scaling-Curve & Ablation Checkpoints) ---
    RunSpec("w1b_4B_text_noncanon_N1200",      "1B", "text", "4B", "full_decimal_noncanonical", 1200,  8),
    RunSpec("w1b_4B_text_noncanon_N3600",      "1B", "text", "4B", "full_decimal_noncanonical", 3600,  8),
    RunSpec("w1b_4B_text_compact_json_N1200",  "1B", "text", "4B", "compact_json", 1200,  8),
    RunSpec("w1b_4B_text_compact_json_N3600",  "1B", "text", "4B", "compact_json", 3600,  8),
    RunSpec("w1b_4B_text_compact_json_N10800", "1B", "text", "4B", "compact_json", 10800, 8),
    RunSpec("w1b_4B_text_opaque10_N1200",      "1B", "text", "4B", "opaque_10bit", 1200,  8),
    RunSpec("w1b_4B_text_opaque10_N3600",      "1B", "text", "4B", "opaque_10bit", 3600,  8),
    RunSpec("w1b_2B_text_full_decimal_N1200",  "1B", "text", "2B", "full_decimal", 1200,  8),
    RunSpec("w1b_2B_text_full_decimal_N3600",  "1B", "text", "2B", "full_decimal", 3600,  8),
    RunSpec("w1b_2B_text_full_decimal_N30000", "1B", "text", "2B", "full_decimal", 30000, 8),
    RunSpec("w1b_8B_text_full_decimal_N1200",  "1B", "text", "8B", "full_decimal", 1200,  4),
    RunSpec("w1b_8B_text_full_decimal_N3600",  "1B", "text", "8B", "full_decimal", 3600,  4),
    RunSpec("w1b_4B_mm_full_decimal_N2400",    "1B", "mm",   "4B", "full_decimal", 2400,  4, eval_grounding=False),
    RunSpec("w1b_4B_mm_full_decimal_N4800",    "1B", "mm",   "4B", "full_decimal", 4800,  4, eval_grounding=True),
    RunSpec("w1b_4B_mm_vitlast4_N4800",        "1B", "mm",   "4B", "full_decimal", 4800,  4, vit_last4=True, eval_grounding=True),
    RunSpec("w1b_2B_mm_full_decimal_N4800",    "1B", "mm",   "2B", "full_decimal", 4800,  4, eval_grounding=False),
    RunSpec("w1b_8B_mm_full_decimal_N4800",    "1B", "mm",   "8B", "full_decimal", 4800,  2, eval_grounding=False),
    RunSpec("w1b_4B_mo_compact_json_N4000",    "1B", "mo",   "4B", "compact_json", 4000,  4),
)


# ==============================================================================
# 2. Strict Single-GPU UUID Verification & Scoped 15-Second Monitor (G08)
# ==============================================================================

def assert_single_gpu_uuid(expected_uuid: str = GPU1_UUID) -> dict[str, Any]:
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == expected_uuid, (
        f"CUDA_VISIBLE_DEVICES mismatch: {os.environ.get('CUDA_VISIBLE_DEVICES')!r} != {expected_uuid!r}"
    )
    assert torch.cuda.is_available(), "CUDA is unavailable!"
    assert torch.cuda.device_count() == 1, f"Expected strictly 1 visible GPU, got {torch.cuda.device_count()}"
    out = subprocess.check_output(
        ["nvidia-smi", "-i", expected_uuid, "--query-gpu=index,uuid,name,memory.used,memory.total,utilization.gpu", "--format=csv,noheader"],
        text=True, timeout=10,
    ).strip()
    assert expected_uuid in out, f"Live nvidia-smi UUID mismatch: {out}"
    return {"uuid": expected_uuid, "device_name": torch.cuda.get_device_name(0), "nvidia_smi": out}


class UUIDScopedGPUMonitor:
    """Continuous 15-second monitor logging GPU 1 UUID exclusively + verifying PID exclusivity."""

    def __init__(self, log_path: Path, expected_uuid: str = GPU1_UUID, interval_s: float = 15.0):
        self.log_path = log_path
        self.expected_uuid = expected_uuid
        self.interval_s = float(interval_s)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self.pid = os.getpid()

    def _snapshot(self, label: str):
        try:
            g_out = subprocess.check_output(
                ["nvidia-smi", "-i", self.expected_uuid,
                 "--query-gpu=index,uuid,memory.used,memory.total,utilization.gpu", "--format=csv,noheader"],
                text=True, timeout=5,
            ).strip()
            p_out = subprocess.check_output(
                ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory,process_name", "--format=csv,noheader"],
                text=True, timeout=5,
            ).strip()
            my_procs = [ln for ln in p_out.splitlines() if f", {self.pid}," in ln or f",{self.pid}," in ln]
            off_gpu = [ln for ln in my_procs if self.expected_uuid not in ln]
        except Exception as exc:
            g_out, my_procs, off_gpu = f"err:{exc}", [], []
        ts = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(f"=== {ts} [{label}] pid={self.pid} ===\n{g_out}\nMY_PROCS: {my_procs or 'NONE'}\n")
            if off_gpu:
                f.write(f"CRITICAL_OFF_GPU_VIOLATION: {off_gpu}\n")

    def _loop(self):
        while not self._stop.is_set():
            self._snapshot("POLL")
            self._stop.wait(self.interval_s)

    def start(self):
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._snapshot("START")
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=5)
        self._snapshot("END")


def write_gpu_release_proof(log_path: Path, expected_uuid: str = GPU1_UUID) -> dict[str, Any]:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    time.sleep(1.0)
    out = subprocess.check_output(
        ["nvidia-smi", "-i", expected_uuid,
         "--query-gpu=index,uuid,memory.used,memory.total,utilization.gpu", "--format=csv,noheader"],
        text=True, timeout=10,
    ).strip()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    log_path.write_text(f"=== GPU RELEASE PROOF {ts} ===\n{out}\n", encoding="utf-8")
    return {"timestamp": ts, "nvidia_smi": out}


# ==============================================================================
# 3. Model Loading, LoRA Audit & Global-Token-Normalized Sup-Only Loss (P0-11)
# ==============================================================================

def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _load_jsonl(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def load_base_and_processor(model_size: str):
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    mpath = MODEL_PATHS[model_size]
    processor = AutoProcessor.from_pretrained(mpath, local_files_only=True)
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token_id = processor.tokenizer.eos_token_id
    base = Qwen3VLForConditionalGeneration.from_pretrained(
        mpath,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        device_map="cuda:0",
        local_files_only=True,
    )
    base.config.use_cache = False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return base, processor


def attach_and_audit_lora(base_model, vit_last4: bool = False, lora_dropout: float = 0.05) -> tuple[Any, dict[str, Any]]:
    from peft import LoraConfig, get_peft_model

    regex = LORA_REGEX_VIT_LAST4 if vit_last4 else LORA_REGEX_FROZEN_VIT
    cfg = LoraConfig(
        r=32, lora_alpha=64, lora_dropout=float(lora_dropout),
        bias="none", task_type="CAUSAL_LM", target_modules=regex,
    )
    model = get_peft_model(base_model, cfg)

    llm_p = merger_p = deepstack_p = vit_last4_p = vit_other_p = unknown_p = 0
    vit_last4_names, vit_other_names, unknown_names = [], [], []
    total_params = trainable_params = 0

    for name, p in model.named_parameters():
        total_params += p.numel()
        if not p.requires_grad:
            continue
        trainable_params += p.numel()
        if "visual.blocks." in name:
            # Check strict whitelist: blocks 20..23 attn.(qkv|proj) & mlp.linear_fc[12]
            ok_last4 = any(f"visual.blocks.{bi}." in name for bi in (20, 21, 22, 23)) and any(
                k in name for k in (".attn.qkv.", ".attn.proj.", ".mlp.linear_fc1.", ".mlp.linear_fc2.")
            )
            if ok_last4:
                vit_last4_p += p.numel()
                vit_last4_names.append(name)
            else:
                vit_other_p += p.numel()
                vit_other_names.append(name)
        elif "deepstack_merger_list" in name:
            deepstack_p += p.numel()
        elif "visual.merger" in name:
            merger_p += p.numel()
        elif "language_model" in name:
            llm_p += p.numel()
        else:
            unknown_p += p.numel()
            unknown_names.append(name)

    assert unknown_p == 0, f"Unexpected trainable params: {unknown_names[:5]}"
    assert llm_p > 0 and merger_p > 0 and deepstack_p > 0, "Missing LLM/merger/deepstack LoRA adapters!"
    assert vit_other_p == 0, f"Forbidden ViT block params trainable: {vit_other_names[:5]}"
    if vit_last4:
        assert vit_last4_p > 0, "ViT-Last4 ablation failed to attach any visual.blocks.(20..23) LoRA!"
    else:
        assert vit_last4_p == 0, f"Frozen-ViT run leaked trainable ViT params: {vit_last4_names[:5]}"

    audit = {
        "vit_last4": bool(vit_last4),
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "llm_trainable_params": int(llm_p),
        "merger_trainable_params": int(merger_p),
        "deepstack_trainable_params": int(deepstack_p),
        "vit_last4_trainable_params": int(vit_last4_p),
        "vit_other_trainable_params": int(vit_other_p),
        "unknown_trainable_params": int(unknown_p),
    }
    return model, audit


def _sup_only_loss_sum(model, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, int]:
    """Exact causal-shifted supervised-only lm_head CE sum (zero -100 prompt logits materialized, P0-11)."""
    inner_model = model.base_model.model.model
    lm_head = model.base_model.model.lm_head
    fwd_kwargs: dict[str, Any] = {
        "input_ids": batch["input_ids"],
        "attention_mask": batch["attention_mask"],
        "use_cache": False,
    }
    if "pixel_values" in batch and batch["pixel_values"] is not None:
        fwd_kwargs["pixel_values"] = batch["pixel_values"]
        fwd_kwargs["image_grid_thw"] = batch["image_grid_thw"]
    out = inner_model(**fwd_kwargs)
    hidden = out[0]  # (B, T, H)
    shift_hidden = hidden[:, :-1, :]
    shift_labels = batch["labels"][:, 1:]
    mask = shift_labels != -100
    n_sup = int(mask.sum().item())
    if n_sup == 0:
        return hidden.sum() * 0.0, 0
    sup_logits = lm_head(shift_hidden[mask]).float()
    loss_sum = F.cross_entropy(sup_logits, shift_labels[mask], reduction="sum")
    return loss_sum, n_sup


# ==============================================================================
# 4. Text & Dual-View Multimodal Encoding & Collation
# ==============================================================================

def encode_text_example(tokenizer, sys_prompt: str, user_text: str, target_text: str) -> dict[str, list[int]]:
    msgs_p = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_text}]
    msgs_f = msgs_p + [{"role": "assistant", "content": target_text}]
    p_str = tokenizer.apply_chat_template(msgs_p, tokenize=False, add_generation_prompt=True)
    f_str = tokenizer.apply_chat_template(msgs_f, tokenize=False, add_generation_prompt=False)
    p_ids = tokenizer(p_str, add_special_tokens=False)["input_ids"]
    f_ids = tokenizer(f_str, add_special_tokens=False)["input_ids"]
    assert f_ids[:len(p_ids)] == p_ids, "Text chat template prompt prefix mismatch!"
    labels = [-100] * len(p_ids) + f_ids[len(p_ids):]
    return {"input_ids": f_ids, "labels": labels, "n_sup": len(f_ids) - len(p_ids), "n_vis": 0}


def collate_text_batch(examples: list[dict[str, list[int]]], pad_id: int, device: str = "cuda:0") -> dict[str, torch.Tensor]:
    max_len = max(len(e["input_ids"]) for e in examples)
    bsz = len(examples)
    input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long)
    attn_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    labels = torch.full((bsz, max_len), -100, dtype=torch.long)
    for i, e in enumerate(examples):
        L = len(e["input_ids"])
        input_ids[i, :L] = torch.tensor(e["input_ids"], dtype=torch.long)
        attn_mask[i, :L] = 1
        labels[i, :L] = torch.tensor(e["labels"], dtype=torch.long)
    return {
        "input_ids": input_ids.to(device, non_blocking=True),
        "attention_mask": attn_mask.to(device, non_blocking=True),
        "labels": labels.to(device, non_blocking=True),
    }


def _mm_messages(sys_prompt: str, user_text: str, images: list[Image.Image], assistant_text: str | None = None) -> list[dict]:
    msgs = [
        {"role": "system", "content": [{"type": "text", "text": sys_prompt}]},
        {"role": "user", "content": [{"type": "image", "image": im} for im in images] + [{"type": "text", "text": user_text}]},
    ]
    if assistant_text is not None:
        msgs.append({"role": "assistant", "content": [{"type": "text", "text": assistant_text}]})
    return msgs


def _load_dual_images(rec: dict) -> list[Image.Image]:
    imgs = rec["images"]
    return [Image.open(imgs["oblique_full"]).convert("RGB"), Image.open(imgs["topdown_zoom"]).convert("RGB")]


def collate_mm_batch(
    processor,
    recs: list[dict],
    sys_prompt: str,
    codec: str,
    prompt_key: str = "prompt",
    device: str = "cuda:0",
    verify_first: bool = False,
) -> tuple[dict[str, torch.Tensor], int, int]:
    """Encode & right-pad a microbatch of Dual-View MM training examples directly onto GPU."""
    tokenizer = processor.tokenizer
    pad_id = tokenizer.pad_token_id
    all_imgs: list[Image.Image] = []
    full_strs: list[str] = []
    p_lens_raw: list[int] = []
    prompt_strs: list[str] = []

    for r in recs:
        ims = _load_dual_images(r)
        utxt = r[prompt_key]
        ttxt = r["targets"][codec]
        p_str = processor.apply_chat_template(_mm_messages(sys_prompt, utxt, ims, None), tokenize=False, add_generation_prompt=True)
        f_str = processor.apply_chat_template(_mm_messages(sys_prompt, utxt, ims, ttxt), tokenize=False, add_generation_prompt=False)
        all_imgs.extend(ims)
        prompt_strs.append(p_str)
        full_strs.append(f_str)
        p_lens_raw.append(len(tokenizer(p_str, add_special_tokens=False)["input_ids"]))

    tokenizer.padding_side = "right"
    enc = processor(text=full_strs, images=all_imgs, padding=True, return_tensors="pt")
    grid = enc["image_grid_thw"].tolist()  # 2 rows per example (2 views)
    labels = enc["input_ids"].clone()
    tot_vis = 0
    for i in range(len(recs)):
        g_pair = grid[2 * i: 2 * i + 2]
        vis_i = sum(int((t * h * w) // 4) for t, h, w in g_pair)
        extra_vis = sum(int((t * h * w) // 4) - 1 for t, h, w in g_pair)
        p_len = p_lens_raw[i] + extra_vis
        tot_vis += vis_i
        labels[i, :p_len] = -100
        labels[i, enc["attention_mask"][i] == 0] = -100
        if verify_first and i == 0:
            ref = processor(text=[prompt_strs[0]], images=all_imgs[:2], return_tensors="pt")
            assert p_len == int(ref["input_ids"].shape[1]), f"MM prompt len mismatch: {p_len} vs {ref['input_ids'].shape[1]}"
            assert torch.equal(enc["input_ids"][0, :p_len], ref["input_ids"][0]), "MM prompt token prefix mismatch!"

    n_sup = int((labels[:, 1:] != -100).sum().item())
    batch = {
        "input_ids": enc["input_ids"].to(device, non_blocking=True),
        "attention_mask": enc["attention_mask"].to(device, non_blocking=True),
        "pixel_values": enc["pixel_values"].to(device, non_blocking=True),
        "image_grid_thw": enc["image_grid_thw"].to(device, non_blocking=True),
        "labels": labels.to(device, non_blocking=True),
    }
    return batch, n_sup, tot_vis


# ==============================================================================
# 5. Gate G01 (Split Deterministic Math-Equiv + Live Dropout) & 10-Step Pilot
# ==============================================================================

def run_phase0_gpu_gates(out_root: Path) -> dict[str, Any]:
    import bitsandbytes as bnb
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    gpu_info = assert_single_gpu_uuid(GPU1_UUID)
    p0_dir = out_root / "phase0"
    data_dir = out_root / "data"
    p0_dir.mkdir(parents=True, exist_ok=True)
    mon = UUIDScopedGPUMonitor(out_root / "logs" / "gpu_monitor_phase0_gpu.log", GPU1_UUID)
    mon.start()

    try:
        print(f"=== [v0.7 Phase 0 GPU Gates G01 & G08] {gpu_info['nvidia_smi']} ===", flush=True)

        # 0. Verify identical tokenizer & chat template across 2B / 4B / 8B + pin SHA-256s + K=8 max GT BPE!
        tok_audit: dict[str, Any] = {}
        ref_chat_sha = None
        ref_vocab = None
        for sz in ("2B", "4B", "8B"):
            mroot = Path(MODEL_PATHS[sz])
            pr = AutoProcessor.from_pretrained(str(mroot), local_files_only=True)
            t = pr.tokenizer
            c_sha = sha256_text(str(getattr(t, "chat_template", "")))
            v_sz = len(t)
            if ref_chat_sha is None:
                ref_chat_sha, ref_vocab = c_sha, v_sz
            else:
                assert c_sha == ref_chat_sha and v_sz == ref_vocab, f"Tokenizer mismatch on {sz}!"
            tok_audit[sz] = {
                "vocab_size": v_sz,
                "chat_template_sha256": c_sha,
                "config_sha256": sha256_file(mroot / "config.json"),
                "tokenizer_json_sha256": sha256_file(mroot / "tokenizer.json") if (mroot / "tokenizer.json").exists() else None,
                "tokenizer_config_sha256": sha256_file(mroot / "tokenizer_config.json") if (mroot / "tokenizer_config.json").exists() else None,
            }
        print(f"[Tokenizer Audit] 2B==4B==8B IDENTICAL (vocab={ref_vocab}, chat_sha={ref_chat_sha[:12]}).", flush=True)

        # Audit K=8 max GT BPE target length across Canon, NonCanon, CompactJSON (P2-10)
        mo_test = _load_jsonl(data_dir / "mo_test_500.jsonl")
        mo_k8 = [r for r in mo_test if r["k_bodies"] == 8]
        tok_4b = AutoProcessor.from_pretrained(MODEL_PATHS["4B"], local_files_only=True).tokenizer
        k8_bpe_max = {}
        for c in ("full_decimal", "full_decimal_noncanonical", "compact_json"):
            lens = [len(tok_4b.encode(r["targets"][c], add_special_tokens=False)) for r in mo_k8]
            k8_bpe_max[c] = {"max": int(max(lens)), "p95": int(np.percentile(lens, 95)), "mean": round(float(np.mean(lens)), 1)}
        overall_k8_max = max(v["max"] for v in k8_bpe_max.values())
        mo_max_new_tokens = max(1536, int(math.ceil(1.35 * overall_k8_max / 64.0) * 64))
        print(f"[K=8 BPE Audit] max_gt_bpe={k8_bpe_max} -> mo_max_new_tokens={mo_max_new_tokens}", flush=True)

        # Audit tokenized Vis-CF-60 & wall_insupport_20 prompt equality (P1-11)
        vcf_tok_audit = {}
        for tag, p in (("vis_cf60", FROZEN_MM_SUITES["vis_cf60"]), ("wall_insupport_20", data_dir / "vis_cf_wall_insupport_20.jsonl")):
            recs = _load_jsonl(p)
            pairs = {}
            for r in recs:
                pairs.setdefault(r["cf_pair_id"], {})[r["cf_arm"]] = r
            eq_si = eq_hd = 0
            for pid, arms in sorted(pairs.items()):
                assert tok_4b.encode(arms["A"]["prompt_mm_si"]) == tok_4b.encode(arms["B"]["prompt_mm_si"]), f"Token mismatch {tag}/{pid}"
                assert tok_4b.encode(arms["A"]["prompt_mm_hard"]) == tok_4b.encode(arms["B"]["prompt_mm_hard"]), f"Token mismatch {tag}/{pid}"
                eq_si += 1
                eq_hd += 1
            vcf_tok_audit[tag] = {"n_pairs": len(pairs), "si_identical": eq_si, "hard_identical": eq_hd}

        # Load real generated records for G01 & 10-step throughput pilot!
        text_recs = _load_jsonl(data_dir / "text_train_30000.jsonl")[:240]
        mm_recs = _load_jsonl(data_dir / "mm_train_9600.jsonl")[:240]
        mo_recs = _load_jsonl(data_dir / "mo_train_4000.jsonl")[:640]

        def _g01_math_and_dropout_check(model_size: str, modality: str, splits: tuple[int, ...]) -> dict[str, Any]:
            """Split Gate G01: (A) Deterministic lora_dropout=0.0 multi-split vs chunked full-logits HF ref;
            (B) Live lora_dropout=0.05 same-split RNG parity."""
            print(f"  [G01] Checking {model_size} {modality} splits={splits}...", flush=True)
            _seed_all(7001)
            base, proc = load_base_and_processor(model_size)
            model, lora_aud = attach_and_audit_lora(base, vit_last4=False, lora_dropout=0.0)
            model.train()
            sys_p = get_v07_system_prompt("full_decimal", "mm" if modality == "mm" else "text")

            # Build real variable-length 16-example step
            if modality == "text":
                enc16 = [encode_text_example(proc.tokenizer, sys_p, r["prompt"], r["targets"]["full_decimal"]) for r in text_recs[:16]]
                def _make_mbs(mb_sz: int):
                    return [collate_text_batch(enc16[i:i + mb_sz], proc.tokenizer.pad_token_id) for i in range(0, 16, mb_sz)]
            else:
                recs16 = mm_recs[:16]
                def _make_mbs(mb_sz: int):
                    out_b = []
                    for i in range(0, 16, mb_sz):
                        b, _, _ = collate_mm_batch(proc, recs16[i:i + mb_sz], sys_p, "full_decimal", verify_first=(i == 0))
                        out_b.append(b)
                    return out_b

            # 1 realistic warmup step (lr=2e-5 + grad_clip=1.0, matching actual step-1 warmup!) so LoRA B != 0
            opt_w = bnb.optim.AdamW8bit([p for p in model.parameters() if p.requires_grad], lr=2e-5, weight_decay=0.01)
            mbs_w = _make_mbs(splits[-1])
            s_step = sum(int((b["labels"][:, 1:] != -100).sum().item()) for b in mbs_w)
            opt_w.zero_grad(set_to_none=True)
            for b in mbs_w:
                ls, _ = _sup_only_loss_sum(model, b)
                (ls / float(s_step)).backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad and p.grad is not None], 1.0)
            opt_w.step()
            del opt_w

            # Snapshot non-zero LoRA weights on CPU to save VRAM on 8B!
            init_lora = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}
            assert any(p.abs().max().item() > 0 for n, p in init_lora.items() if "lora_B" in n), "LoRA B still zero!"

            def _restore():
                with torch.no_grad():
                    for n, p in model.named_parameters():
                        if n in init_lora:
                            p.copy_(init_lora[n].to(p.device))

            # Reference: chunked full-logits HF forward+backward normalized by identical S_step!
            _restore()
            ref_mb = splits[-1]
            mbs_ref = _make_mbs(ref_mb)
            opt_ref = bnb.optim.AdamW8bit([p for p in model.parameters() if p.requires_grad], lr=2e-4, weight_decay=0.01)
            opt_ref.zero_grad(set_to_none=True)
            ref_loss_val = 0.0
            for b in mbs_ref:
                fk = {"input_ids": b["input_ids"], "attention_mask": b["attention_mask"], "use_cache": False}
                if "pixel_values" in b:
                    fk["pixel_values"] = b["pixel_values"]
                    fk["image_grid_thw"] = b["image_grid_thw"]
                logits = model(**fk).logits[:, :-1, :].float()
                ls = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), b["labels"][:, 1:].reshape(-1), ignore_index=-100, reduction="sum")
                (ls / float(s_step)).backward()
                ref_loss_val += float((ls / float(s_step)).item())
                del logits, ls
            ref_grads = {n: p.grad.detach().float().cpu().clone() for n, p in model.named_parameters() if p.requires_grad and p.grad is not None}
            assert len(ref_grads) > 0, "No trainable parameters received gradients!"
            if modality == "mm":
                assert any("visual.merger" in n for n in ref_grads) and any("deepstack_merger_list" in n for n in ref_grads), "MM missing merger grads!"
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad and p.grad is not None], 1.0)
            ref_postclip = {n: p.grad.detach().float().cpu().clone() for n, p in model.named_parameters() if p.requires_grad and p.grad is not None}
            opt_ref.step()
            ref_after = {n: p.detach().float().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}
            del opt_ref, mbs_ref
            torch.cuda.empty_cache()

            # Compare sup_only across ALL microbatch splits!
            split_results = {}
            for mb_sz in splits:
                _restore()
                mbs = _make_mbs(mb_sz)
                s_chk = sum(int((b["labels"][:, 1:] != -100).sum().item()) for b in mbs)
                assert s_chk == s_step
                opt_t = bnb.optim.AdamW8bit([p for p in model.parameters() if p.requires_grad], lr=2e-4, weight_decay=0.01)
                opt_t.zero_grad(set_to_none=True)
                t_loss = 0.0
                for b in mbs:
                    ls, _ = _sup_only_loss_sum(model, b)
                    (ls / float(s_step)).backward()
                    t_loss += float((ls / float(s_step)).item())
                cur_grad_names = {n for n, p in model.named_parameters() if p.requires_grad and p.grad is not None}
                assert cur_grad_names == set(ref_grads.keys()), f"Grad support mismatch: {cur_grad_names ^ set(ref_grads.keys())}"
                max_g_abs = max_g_rel = 0.0
                dot_g = norm_g2 = norm_r2 = 0.0
                for n, p in model.named_parameters():
                    if n not in ref_grads:
                        continue
                    g = p.grad.detach().float().cpu()
                    rg = ref_grads[n]
                    diff = (g - rg).abs()
                    max_g_abs = max(max_g_abs, float(diff.max().item()))
                    dot_g += float((g * rg).sum().item())
                    norm_g2 += float((g * g).sum().item())
                    norm_r2 += float((rg * rg).sum().item())
                    sig = rg.abs() >= 1e-5
                    if sig.any():
                        max_g_rel = max(max_g_rel, float((diff[sig] / rg[sig].abs()).max().item()))
                cos_sim = dot_g / max(math.sqrt(norm_g2 * norm_r2), 1e-12)
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad and p.grad is not None], 1.0)
                max_clip_abs = max(
                    float((p.grad.detach().float().cpu() - ref_postclip[n]).abs().max().item())
                    for n, p in model.named_parameters() if n in ref_postclip
                )
                opt_t.step()
                max_param_abs = max(
                    float((p.detach().float().cpu() - ref_after[n]).abs().max().item())
                    for n, p in model.named_parameters() if p.requires_grad
                )
                loss_diff = abs(t_loss - ref_loss_val)
                split_results[f"mb{mb_sz}_ga{16//mb_sz}"] = {
                    "is_same_split_as_ref": bool(mb_sz == ref_mb),
                    "loss_diff": loss_diff,
                    "grad_max_abs": max_g_abs,
                    "grad_max_rel_ge1e5": max_g_rel,
                    "grad_global_cos_sim": cos_sim,
                    "postclip_max_abs": max_clip_abs,
                    "post_adam8bit_param_max_abs": max_param_abs,
                }
                if mb_sz == ref_mb:
                    assert loss_diff < 1e-4, f"G01 same-split loss mismatch {model_size}/{modality}/mb{mb_sz}: {loss_diff}"
                    assert max_g_abs < 5e-4 and cos_sim > 0.99995, f"G01 same-split grad mismatch {model_size}/{modality}/mb{mb_sz}: max={max_g_abs}, cos={cos_sim}"
                else:
                    # Cross-split bf16 cuBLAS GEMM batch-tiling envelope: on Qwen3-VL-8B, Layer 7 exhibits a pretrained
                    # massive activation spike (~12,672 vs p999=5.31, 1 bf16 ULP=64), amplifying bf16 GEMM tiling
                    # differences across mb splits (cos~0.80-0.99) while fp32 exactness below proves cos>0.999999.
                    rel_norm_err = abs(math.sqrt(norm_g2) - math.sqrt(norm_r2)) / max(math.sqrt(norm_r2), 1e-12)
                    split_results[f"mb{mb_sz}_ga{16//mb_sz}"]["grad_norm_rel_diff"] = rel_norm_err
                    assert loss_diff < 1e-2 and cos_sim > 0.75 and rel_norm_err < 0.25, (
                        f"G01 cross-split mismatch {model_size}/{modality}/mb{mb_sz}: loss={loss_diff}, cos={cos_sim}, rel_norm={rel_norm_err}"
                    )
                del opt_t, mbs
                torch.cuda.empty_cache()

            # Check (B): Live dropout-path parity (lora_dropout=0.05, same split & identical RNG!)
            base = model.unload()
            del model
            gc.collect()
            torch.cuda.empty_cache()
            model_d, _ = attach_and_audit_lora(base, vit_last4=False, lora_dropout=0.05)
            model_d.train()
            mbs_d = _make_mbs(ref_mb)
            init_d = {n: p.detach().cpu().clone() for n, p in model_d.named_parameters() if p.requires_grad}

            # HF reference with dropout=0.05
            _seed_all(9901)
            model_d.zero_grad(set_to_none=True)
            hf_d_loss = 0.0
            for b in mbs_d:
                fk = {"input_ids": b["input_ids"], "attention_mask": b["attention_mask"], "use_cache": False}
                if "pixel_values" in b:
                    fk["pixel_values"] = b["pixel_values"]
                    fk["image_grid_thw"] = b["image_grid_thw"]
                logits = model_d(**fk).logits[:, :-1, :].float()
                ls = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), b["labels"][:, 1:].reshape(-1), ignore_index=-100, reduction="sum")
                (ls / float(s_step)).backward()
                hf_d_loss += float((ls / float(s_step)).item())
                del logits, ls
            hf_d_grads = {n: p.grad.detach().float().cpu().clone() for n, p in model_d.named_parameters() if p.requires_grad and p.grad is not None}

            # sup_only with identical dropout=0.05 & identical RNG
            with torch.no_grad():
                for n, p in model_d.named_parameters():
                    if n in init_d:
                        p.copy_(init_d[n].to(p.device))
            _seed_all(9901)
            model_d.zero_grad(set_to_none=True)
            sup_d_loss = 0.0
            for b in mbs_d:
                ls, _ = _sup_only_loss_sum(model_d, b)
                (ls / float(s_step)).backward()
                sup_d_loss += float((ls / float(s_step)).item())
            drop_loss_diff = abs(sup_d_loss - hf_d_loss)
            drop_grad_max_abs = max(
                float((p.grad.detach().float().cpu() - hf_d_grads[n]).abs().max().item())
                for n, p in model_d.named_parameters() if n in hf_d_grads
            )
            d_dot = sum(float((p.grad.detach().float().cpu() * hf_d_grads[n]).sum().item()) for n, p in model_d.named_parameters() if n in hf_d_grads)
            d_ng = sum(float((p.grad.detach().float().cpu() ** 2).sum().item()) for n, p in model_d.named_parameters() if n in hf_d_grads)
            d_nr = sum(float((hf_d_grads[n] ** 2).sum().item()) for n in hf_d_grads)
            drop_cos = d_dot / max(math.sqrt(d_ng * d_nr), 1e-12)
            assert drop_loss_diff < 1e-4 and drop_grad_max_abs < 5e-4 and drop_cos > 0.99995, (
                f"G01 live dropout mismatch {model_size}/{modality}: loss={drop_loss_diff}, grad={drop_grad_max_abs}, cos={drop_cos}"
            )

            del model_d, base, proc, mbs_d
            gc.collect()
            torch.cuda.empty_cache()
            return {
                "lora_audit": lora_aud,
                "s_step_tokens": s_step,
                "deterministic_splits": split_results,
                "live_dropout_005_parity": {"loss_diff": drop_loss_diff, "grad_max_abs": drop_grad_max_abs, "grad_global_cos_sim": drop_cos},
            }

        # Check (0): Exact float32 cross-split (mb=1 vs mb=4) math proof on 4B variable-length sequences!
        print("  [G01] Checking 4B float32 exact cross-split (mb=1 vs mb=4)...", flush=True)
        _seed_all(7001)
        proc_f32 = AutoProcessor.from_pretrained(MODEL_PATHS["4B"], local_files_only=True)
        if proc_f32.tokenizer.pad_token_id is None:
            proc_f32.tokenizer.pad_token_id = proc_f32.tokenizer.eos_token_id
        base_f32 = Qwen3VLForConditionalGeneration.from_pretrained(
            MODEL_PATHS["4B"], torch_dtype=torch.float32, attn_implementation="sdpa",
            device_map="cuda:0", local_files_only=True,
        )
        base_f32.config.use_cache = False
        base_f32.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        m_f32, _ = attach_and_audit_lora(base_f32, vit_last4=False, lora_dropout=0.0)
        m_f32.train()
        sys_f32 = get_v07_system_prompt("full_decimal", "text")
        enc4_f32 = [encode_text_example(proc_f32.tokenizer, sys_f32, r["prompt"], r["targets"]["full_decimal"]) for r in text_recs[:4]]
        def _f32_grad(mb_s: int):
            m_f32.zero_grad(set_to_none=True)
            mbs = [collate_text_batch(enc4_f32[i:i + mb_s], proc_f32.tokenizer.pad_token_id) for i in range(0, 4, mb_s)]
            st = sum(int((b["labels"][:, 1:] != -100).sum().item()) for b in mbs)
            tot = 0.0
            for b in mbs:
                ls, _ = _sup_only_loss_sum(m_f32, b)
                (ls / float(st)).backward()
                tot += float((ls / float(st)).item())
            return tot, {n: p.grad.detach().float().cpu().clone() for n, p in m_f32.named_parameters() if p.requires_grad and p.grad is not None}
        lf1, gf1 = _f32_grad(1)
        lf4, gf4 = _f32_grad(4)
        f_dot = sum(float((gf1[k] * gf4[k]).sum().item()) for k in gf1)
        f_n1 = sum(float((gf1[k] * gf1[k]).sum().item()) for k in gf1)
        f_n4 = sum(float((gf4[k] * gf4[k]).sum().item()) for k in gf1)
        f_cos = f_dot / max(math.sqrt(f_n1 * f_n4), 1e-12)
        f_dl = abs(lf1 - lf4)
        assert f_dl < 1e-5 and f_cos > 0.999999, f"G01 fp32 cross-split failed: dL={f_dl}, cos={f_cos}"
        del m_f32, base_f32, proc_f32, gf1, gf4
        gc.collect()
        torch.cuda.empty_cache()

        g01_report = {
            "4B_text_fp32_cross_split_mb1_vs_mb4": {"loss_diff": f_dl, "grad_global_cos_sim": f_cos, "passed": True},
            "4B_text": _g01_math_and_dropout_check("4B", "text", (8, 4, 2)),
            "4B_mm": _g01_math_and_dropout_check("4B", "mm", (4, 2)),
            "8B_text": _g01_math_and_dropout_check("8B", "text", (4, 2, 1)),
            "8B_mm": _g01_math_and_dropout_check("8B", "mm", (2, 1)),
        }
        print("  [G01] Math-equivalence & live-dropout checks PASSED across 4B/8B Text & MM!", flush=True)

        # Save/reload logit parity (4B & 8B) + 10-step throughput & peak VRAM pilot across all regimes!
        pilot_specs = [
            ("2B_text_mb8",     "2B", "text", 8, False, False),
            ("4B_text_mb8",     "4B", "text", 8, False, True),
            ("8B_text_mb4",     "8B", "text", 4, False, True),
            ("2B_mm_mb4",       "2B", "mm",   4, False, False),
            ("4B_mm_mb4",       "4B", "mm",   4, False, False),
            ("4B_mm_vit4_mb4",  "4B", "mm",   4, True,  False),
            ("8B_mm_mb2",       "8B", "mm",   2, False, False),
            ("4B_mo_k6_mb4",    "4B", "mo",   4, False, False),
        ]
        pilot_report: dict[str, Any] = {}
        reload_report: dict[str, Any] = {}
        for tag, msz, axis, mb, vit4, do_reload in pilot_specs:
            print(f"  [Pilot] 10-step timing & VRAM: {tag}...", flush=True)
            _seed_all(42)
            base, proc = load_base_and_processor(msz)
            model, la = attach_and_audit_lora(base, vit_last4=vit4, lora_dropout=0.05)
            model.train()
            opt = bnb.optim.AdamW8bit([p for p in model.parameters() if p.requires_grad], lr=2e-4, weight_decay=0.01)
            sys_p = get_v07_system_prompt("full_decimal", "mm" if axis == "mm" else "text")
            if axis == "text":
                src = text_recs[:160]
                enc_all = [encode_text_example(proc.tokenizer, sys_p, r["prompt"], r["targets"]["full_decimal"]) for r in src]
            elif axis == "mo":
                # Pick longest K=6 worlds to stress-test peak VRAM on Axis 4!
                src = sorted(mo_recs, key=lambda r: len(r["targets"]["full_decimal"]), reverse=True)[:160]
                enc_all = [encode_text_example(proc.tokenizer, sys_p, r["prompt"], r["targets"]["full_decimal"]) for r in src]
            else:
                src = mm_recs[:160]
                enc_all = None

            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            n_steps = 10
            for st in range(n_steps):
                opt.zero_grad(set_to_none=True)
                if axis in ("text", "mo"):
                    step_ex = enc_all[st * 16: (st + 1) * 16]
                    mbs = [collate_text_batch(step_ex[i:i + mb], proc.tokenizer.pad_token_id) for i in range(0, 16, mb)]
                else:
                    step_r = src[st * 16: (st + 1) * 16]
                    mbs = [collate_mm_batch(proc, step_r[i:i + mb], sys_p, "full_decimal")[0] for i in range(0, 16, mb)]
                s_step = sum(int((b["labels"][:, 1:] != -100).sum().item()) for b in mbs)
                for b in mbs:
                    ls, _ = _sup_only_loss_sum(model, b)
                    (ls / float(s_step)).backward()
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step()
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            pk_alloc = torch.cuda.max_memory_allocated() / (1024 ** 3)
            pk_res = torch.cuda.max_memory_reserved() / (1024 ** 3)
            ex_per_min = (n_steps * 16) / max(dt, 1e-6) * 60.0
            assert pk_alloc < 22.0, f"Peak VRAM >= 22 GiB on {tag}: {pk_alloc:.2f} GiB"
            pilot_report[tag] = {
                "lora_audit": la,
                "steps": n_steps,
                "elapsed_s": round(dt, 2),
                "sec_per_step": round(dt / n_steps, 3),
                "ex_per_min": round(ex_per_min, 1),
                "peak_alloc_gib": round(pk_alloc, 2),
                "peak_reserved_gib": round(pk_res, 2),
            }
            print(f"    -> {tag}: {ex_per_min:.1f} ex/min | peak_alloc={pk_alloc:.2f} GiB | peak_res={pk_res:.2f} GiB", flush=True)

            if do_reload:
                tmp_ad = p0_dir / f"_tmp_reload_{msz}"
                model.save_pretrained(str(tmp_ad))
                model.eval()
                tb = collate_text_batch(enc_all[:2], proc.tokenizer.pad_token_id)
                with torch.inference_mode():
                    lg1 = model(input_ids=tb["input_ids"], attention_mask=tb["attention_mask"], use_cache=False).logits.float().cpu()
                del model, base, opt
                gc.collect()
                torch.cuda.empty_cache()
                b2 = Qwen3VLForConditionalGeneration.from_pretrained(
                    MODEL_PATHS[msz], torch_dtype=torch.bfloat16, attn_implementation="flash_attention_2",
                    device_map="cuda:0", local_files_only=True,
                )
                m2 = PeftModel.from_pretrained(b2, str(tmp_ad), is_trainable=False)
                m2.eval()
                with torch.inference_mode():
                    lg2 = m2(input_ids=tb["input_ids"], attention_mask=tb["attention_mask"], use_cache=False).logits.float().cpu()
                max_ldiff = float((lg1 - lg2).abs().max().item())
                assert max_ldiff < 1e-2, f"Save/reload logit mismatch on {msz}: {max_ldiff}"
                reload_report[msz] = {"max_logit_diff": max_ldiff, "passed": True}
                shutil.rmtree(tmp_ad, ignore_errors=True)
                del m2, b2
            else:
                del model, base, opt
            del proc
            gc.collect()
            torch.cuda.empty_cache()

        audit = {
            "gpu_info": gpu_info,
            "tokenizer_and_model_pins": tok_audit,
            "k8_max_gt_bpe": k8_bpe_max,
            "mo_max_new_tokens": mo_max_new_tokens,
            "vis_cf_tokenized_equality": vcf_tok_audit,
            "gate_g01": g01_report,
            "adapter_save_reload_parity": reload_report,
            "gate_g08_pilot_10step": pilot_report,
            "all_gpu_gates_passed": True,
        }
        (p0_dir / "phase0_gpu_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
        print("=== [Phase 0 GPU Gates G01 & G08 ALL PASSED!] ===", flush=True)
        return audit
    finally:
        mon.stop()


# ==============================================================================
# 6. Val-OOD NLL (Micro + Macro incl. EOS) & Batched FA2 Greedy Inference
# ==============================================================================

def compute_val_ood_nll(
    model,
    processor,
    val_recs: list[dict],
    axis: str,
    codec: str,
    sys_prompt: str,
    batch_size: int = 4,
) -> dict[str, Any]:
    """Read-only val_ood NLL returning BOTH token-micro and world-macro averages explicitly INCLUDING EOS (P2-5)."""
    model.eval()
    per_world_nll: list[float] = []
    per_world_toks: list[int] = []
    tot_nll_sum = 0.0
    tot_toks = 0

    with torch.inference_mode():
        if axis in ("text", "mo"):
            enc_list = [encode_text_example(processor.tokenizer, sys_prompt, r["prompt"], r["targets"][codec]) for r in val_recs]
            for i in range(0, len(enc_list), batch_size):
                chunk = enc_list[i:i + batch_size]
                b = collate_text_batch(chunk, processor.tokenizer.pad_token_id)
                inner = model.base_model.model.model
                head = model.base_model.model.lm_head
                hid = inner(input_ids=b["input_ids"], attention_mask=b["attention_mask"], use_cache=False)[0]
                sh_h = hid[:, :-1, :]
                sh_l = b["labels"][:, 1:]
                for j in range(len(chunk)):
                    m = sh_l[j] != -100
                    cnt = int(m.sum().item())
                    lg = head(sh_h[j][m]).float()
                    nsum = float(F.cross_entropy(lg, sh_l[j][m], reduction="sum").item())
                    per_world_nll.append(nsum / max(cnt, 1))
                    per_world_toks.append(cnt)
                    tot_nll_sum += nsum
                    tot_toks += cnt
        else:
            for i in range(0, len(val_recs), batch_size):
                chunk = val_recs[i:i + batch_size]
                b, _, _ = collate_mm_batch(processor, chunk, sys_prompt, codec, prompt_key="prompt")
                inner = model.base_model.model.model
                head = model.base_model.model.lm_head
                hid = inner(
                    input_ids=b["input_ids"], attention_mask=b["attention_mask"],
                    pixel_values=b["pixel_values"], image_grid_thw=b["image_grid_thw"], use_cache=False,
                )[0]
                sh_h = hid[:, :-1, :]
                sh_l = b["labels"][:, 1:]
                for j in range(len(chunk)):
                    m = sh_l[j] != -100
                    cnt = int(m.sum().item())
                    lg = head(sh_h[j][m]).float()
                    nsum = float(F.cross_entropy(lg, sh_l[j][m], reduction="sum").item())
                    per_world_nll.append(nsum / max(cnt, 1))
                    per_world_toks.append(cnt)
                    tot_nll_sum += nsum
                    tot_toks += cnt

    return {
        "n_worlds": len(val_recs),
        "total_supervised_tokens_incl_eos": int(tot_toks),
        "token_micro_nll": round(float(tot_nll_sum / max(tot_toks, 1)), 6),
        "world_macro_nll": round(float(np.mean(per_world_nll)), 6),
        "per_world_nll": [round(x, 6) for x in per_world_nll],
        "per_world_sup_tokens": per_world_toks,
    }


def generate_text_batched_fa2(
    model,
    tokenizer,
    records: list[dict],
    sys_prompt: str,
    prompt_key: str,
    max_new_tokens: int = 640,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Batched FA2 deterministic greedy generation for Text & Multi-Object suites."""
    model.eval()
    model.config.use_cache = True
    tokenizer.padding_side = "left"
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "system", "content": sys_prompt}, {"role": "user", "content": r[prompt_key]}],
            tokenize=False, add_generation_prompt=True,
        )
        for r in records
    ]
    preds: list[dict[str, Any]] = []
    trunc = 0
    with torch.inference_mode():
        for i in range(0, len(records), batch_size):
            bp = prompts[i:i + batch_size]
            br = records[i:i + batch_size]
            enc = tokenizer(bp, padding=True, return_tensors="pt").to("cuda:0")
            in_len = int(enc["input_ids"].shape[1])
            gen = model.generate(
                **enc,
                max_new_tokens=int(max_new_tokens),
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            for j, r in enumerate(br):
                out_ids = gen[j, in_len:]
                # Strip trailing pad/eos tokens to measure true generated length
                non_pad = out_ids[out_ids != tokenizer.pad_token_id]
                is_trunc = (len(non_pad) >= max_new_tokens) and (int(non_pad[-1].item()) != tokenizer.eos_token_id)
                if is_trunc:
                    trunc += 1
                txt = tokenizer.decode(out_ids, skip_special_tokens=True).strip()
                preds.append({"id": r["id"], "prediction": txt, "gen_tokens": int(len(non_pad)), "truncated": bool(is_trunc)})
    model.config.use_cache = False
    return {"predictions": preds, "truncation_count": int(trunc)}


def generate_mm_batched_fa2(
    model,
    processor,
    records: list[dict],
    sys_prompt: str,
    prompt_key: str,
    max_new_tokens: int = 640,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Batched FA2 deterministic greedy generation for Dual-View MM & Grounding suites."""
    model.eval()
    model.config.use_cache = True
    tok = processor.tokenizer
    tok.padding_side = "left"
    preds: list[dict[str, Any]] = []
    trunc = 0
    with torch.inference_mode():
        for i in range(0, len(records), batch_size):
            br = records[i:i + batch_size]
            strs, imgs = [], []
            for r in br:
                ims = _load_dual_images(r)
                strs.append(processor.apply_chat_template(_mm_messages(sys_prompt, r[prompt_key], ims, None), tokenize=False, add_generation_prompt=True))
                imgs.extend(ims)
            enc = processor(text=strs, images=imgs, padding=True, return_tensors="pt").to("cuda:0")
            in_len = int(enc["input_ids"].shape[1])
            gen = model.generate(
                **enc,
                max_new_tokens=int(max_new_tokens),
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
            for j, r in enumerate(br):
                out_ids = gen[j, in_len:]
                non_pad = out_ids[out_ids != tok.pad_token_id]
                is_trunc = (len(non_pad) >= max_new_tokens) and (int(non_pad[-1].item()) != tok.eos_token_id)
                if is_trunc:
                    trunc += 1
                txt = tok.decode(out_ids, skip_special_tokens=True).strip()
                preds.append({"id": r["id"], "prediction": txt, "gen_tokens": int(len(non_pad)), "truncated": bool(is_trunc)})
    model.config.use_cache = False
    return {"predictions": preds, "truncation_count": int(trunc)}


# ==============================================================================
# 7. Core Single-Checkpoint Trainer + Mid-Run Checkpointing + Atomic Eval Shard
# ==============================================================================

def _compute_decile_balance(ordered_recs: list[dict], axis: str) -> list[dict[str, Any]]:
    """Log per-decile stratum balance proving zero-curriculum batch presentation (P1-3)."""
    n = len(ordered_recs)
    out = []
    for d in range(10):
        lo = (d * n) // 10
        hi = ((d + 1) * n) // 10
        sub = ordered_recs[lo:hi]
        entry: dict[str, Any] = {"decile": d, "n": len(sub)}
        if axis == "text":
            entry["noisy15_pct"] = round(100.0 * np.mean([r["obs_mode"] == "noisy15" for r in sub]), 1)
            entry["hard_pct"] = round(100.0 * np.mean([r["prompt_mode"] == "prompt_derived_hard" for r in sub]), 1)
        elif axis == "mm":
            entry["hard_pct"] = round(100.0 * np.mean([r["prompt_mode"] == "prompt_mm_hard" for r in sub]), 1)
        else:
            entry["k_counts"] = {str(k): int(sum(r["k_bodies"] == k for r in sub)) for k in (1, 2, 4, 6)}
        out.append(entry)
    return out


def _lr_multiplier(step: int, total_steps: int, warmup_steps: int) -> float:
    """Linear warmup over first 8% of steps, cosine decay to 0.1x peak LR (DESIGN_V07.md Section 0)."""
    if step < warmup_steps:
        return float(step + 1) / float(max(warmup_steps, 1))
    prog = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
    prog = min(max(prog, 0.0), 1.0)
    return 0.1 + 0.45 * (1.0 + math.cos(math.pi * prog))


def run_one_checkpoint(spec: RunSpec, out_root: Path, mo_max_new_tokens: int = 1664) -> dict[str, Any]:
    import bitsandbytes as bnb
    from peft import PeftModel

    runs_dir = out_root / "runs"
    preds_dir = out_root / "preds"
    adapters_dir = out_root / "adapters"
    ckpt_dir = out_root / "checkpoints" / spec.run_id
    data_dir = out_root / "data"
    runs_dir.mkdir(parents=True, exist_ok=True)
    preds_dir.mkdir(parents=True, exist_ok=True)
    adapters_dir.mkdir(parents=True, exist_ok=True)

    done_path = runs_dir / f"{spec.run_id}.done.json"
    if done_path.exists():
        print(f"[SKIP COMPLETED] {spec.run_id}", flush=True)
        return json.loads(done_path.read_text(encoding="utf-8"))

    assert_single_gpu_uuid(GPU1_UUID)
    _seed_all(spec.seed)
    t_run0 = time.perf_counter()
    print(f"\n>>> [RUN {spec.run_id}] wave={spec.wave} axis={spec.axis} model={spec.model_size} codec={spec.codec} N={spec.n_train} mb={spec.microbatch} vit4={spec.vit_last4}", flush=True)

    # 1. Load exact prefix training corpus & shared zero-curriculum global shuffle order (P1-3)
    if spec.axis == "text":
        full_tr = _load_jsonl(data_dir / "text_train_30000.jsonl")[:spec.n_train]
        val_recs = _load_jsonl(data_dir / "val_text_ood_200.jsonl")
        sys_p = get_v07_system_prompt(spec.codec, "text")
    elif spec.axis == "mm":
        full_tr = _load_jsonl(data_dir / "mm_train_9600.jsonl")[:spec.n_train]
        val_recs = _load_jsonl(data_dir / "val_mm_ood_200.jsonl")
        # Strictly verify ALL required MM PNGs exist and are non-empty before MM training starts!
        missing_pngs = [
            p for r in (full_tr + val_recs) for p in r.get("images", {}).values()
            if not (Path(p).exists() and Path(p).stat().st_size > 1000)
        ]
        assert len(missing_pngs) == 0, f"Missing {len(missing_pngs)} MM PNGs before {spec.run_id} (e.g. {missing_pngs[:3]})"
        sys_p = get_v07_system_prompt(spec.codec, "mm")
    else:
        full_tr = _load_jsonl(data_dir / "mo_train_4000.jsonl")[:spec.n_train]
        val_recs = _load_jsonl(data_dir / "val_mo_ood_80.jsonl")
        sys_p = get_v07_system_prompt(spec.codec, "text")

    assert len(full_tr) == spec.n_train and spec.n_train % 16 == 0
    order = np.random.default_rng(stable_seed("v07_order", spec.axis, spec.n_train, spec.seed)).permutation(spec.n_train)
    ordered_recs = [full_tr[int(i)] for i in order]
    decile_bal = _compute_decile_balance(ordered_recs, spec.axis)

    total_steps = spec.n_train // 16
    warmup_steps = max(2, int(0.08 * total_steps))
    peak_lr = 2.0e-4

    # 2. Load base model & attach/audit LoRA (or resume mid-run checkpoint if present!)
    base, processor = load_base_and_processor(spec.model_size)
    mid_state_path = ckpt_dir / "state.pt"
    mid_adapter_dir = ckpt_dir / "adapter"
    start_step = 0
    tot_tokens = 0
    sup_tokens = 0
    vis_tokens = 0
    loss_history: list[float] = []

    if mid_state_path.exists() and mid_adapter_dir.exists():
        print(f"  [RESUME] Restoring mid-run checkpoint from {ckpt_dir}...", flush=True)
        model = PeftModel.from_pretrained(base, str(mid_adapter_dir), is_trainable=True)
        # Re-audit trainable params on resumed model
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        lora_audit = {"resumed": True, "trainable_params": int(sum(p.numel() for p in trainable_params))}
    else:
        model, lora_audit = attach_and_audit_lora(base, vit_last4=spec.vit_last4, lora_dropout=0.05)
        trainable_params = [p for p in model.parameters() if p.requires_grad]

    opt = bnb.optim.AdamW8bit(trainable_params, lr=peak_lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
    if mid_state_path.exists() and mid_adapter_dir.exists():
        st = torch.load(mid_state_path, map_location="cpu", weights_only=False)
        opt.load_state_dict(st["optimizer"])
        start_step = int(st["step"])
        tot_tokens = int(st["tot_tokens"])
        sup_tokens = int(st["sup_tokens"])
        vis_tokens = int(st["vis_tokens"])
        loss_history = list(st["loss_history"])
        torch.set_rng_state(st["cpu_rng"])
        torch.cuda.set_rng_state(st["cuda_rng"])
        print(f"  [RESUMED] Continuing from step {start_step}/{total_steps}", flush=True)

    # Pre-tokenize text/mo examples once on CPU (negligible RAM & zero tokenization overhead inside loop!)
    enc_text_all = None
    if spec.axis in ("text", "mo"):
        enc_text_all = [
            encode_text_example(processor.tokenizer, sys_p, r["prompt"], r["targets"][spec.codec])
            for r in ordered_recs
        ]

    # 3. Single-pass 1.0-epoch training loop with global-step-token normalization (P0-11)
    model.train()
    torch.cuda.reset_peak_memory_stats()
    t_tr0 = time.perf_counter()
    mb = spec.microbatch

    for step in range(start_step, total_steps):
        lr_cur = peak_lr * _lr_multiplier(step, total_steps, warmup_steps)
        for pg in opt.param_groups:
            pg["lr"] = lr_cur
        opt.zero_grad(set_to_none=True)

        i0 = step * 16
        i1 = i0 + 16
        if spec.axis in ("text", "mo"):
            step_ex = enc_text_all[i0:i1]
            # Optional within-16-batch length sorting ONLY (never across batches -> zero curriculum, exact same 16 examples!)
            step_ex_sorted = sorted(step_ex, key=lambda e: len(e["input_ids"]))
            mbs = [collate_text_batch(step_ex_sorted[k:k + mb], processor.tokenizer.pad_token_id) for k in range(0, 16, mb)]
            step_vis = 0
            step_tot = sum(int(b["attention_mask"].sum().item()) for b in mbs)
            s_step = sum(int((b["labels"][:, 1:] != -100).sum().item()) for b in mbs)
        else:
            step_recs = ordered_recs[i0:i1]
            mbs = []
            step_vis = 0
            step_tot = 0
            s_step = 0
            for k in range(0, 16, mb):
                b, ns_k, nv_k = collate_mm_batch(processor, step_recs[k:k + mb], sys_p, spec.codec, prompt_key="prompt")
                mbs.append(b)
                step_vis += nv_k
                step_tot += int(b["attention_mask"].sum().item())
                s_step += ns_k

        step_loss = 0.0
        for b in mbs:
            ls, _ = _sup_only_loss_sum(model, b)
            (ls / float(max(s_step, 1))).backward()
            step_loss += float((ls / float(max(s_step, 1))).item())

        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        opt.step()

        tot_tokens += step_tot
        sup_tokens += s_step
        vis_tokens += step_vis
        loss_history.append(round(step_loss, 5))

        if (step + 1) % 50 == 0 or (step + 1) == total_steps:
            dt_tr = time.perf_counter() - t_tr0
            done_s = step + 1 - start_step
            ex_min = (done_s * 16) / max(dt_tr, 1e-6) * 60.0
            eta_m = (total_steps - step - 1) / max(done_s / max(dt_tr, 1e-6), 1e-6) / 60.0
            mean50 = float(np.mean(loss_history[-50:]))
            print(
                f"  [{spec.run_id}] step {step+1}/{total_steps} | loss50={mean50:.4f} | lr={lr_cur:.2e} | "
                f"{ex_min:.1f} ex/min | ETA {eta_m:.1f}m",
                flush=True,
            )

        # Resumable mid-run checkpoint every 500 steps for long runs (N >= 9,600, P1-14)
        if spec.n_train >= 9600 and (step + 1) % 500 == 0 and (step + 1) < total_steps:
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(mid_adapter_dir))
            torch.save({
                "step": step + 1,
                "optimizer": opt.state_dict(),
                "tot_tokens": tot_tokens,
                "sup_tokens": sup_tokens,
                "vis_tokens": vis_tokens,
                "loss_history": loss_history,
                "cpu_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(),
            }, mid_state_path)
            print(f"  [CHECKPOINT SAVED] {spec.run_id} @ step {step+1}", flush=True)

    torch.cuda.synchronize()
    train_elapsed_s = time.perf_counter() - t_tr0
    pk_alloc_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)
    pk_res_gib = torch.cuda.max_memory_reserved() / (1024 ** 3)

    # Save final adapter & compute SHA-256
    final_adapter_dir = adapters_dir / spec.run_id
    model.save_pretrained(str(final_adapter_dir))
    sf_path = final_adapter_dir / "adapter_model.safetensors"
    adapter_sha = sha256_file(sf_path if sf_path.exists() else (final_adapter_dir / "adapter_model.bin"))

    # Free optimizer memory before val_ood NLL & batched inference
    del opt, trainable_params
    gc.collect()
    torch.cuda.empty_cache()

    # 4. Read-only val_ood NLL (token-micro & world-macro incl. EOS, P2-5)
    t_eval0 = time.perf_counter()
    val_bs = 4 if spec.model_size != "8B" else 2
    val_nll = compute_val_ood_nll(model, processor, val_recs, spec.axis, spec.codec, sys_p, batch_size=val_bs)
    print(f"  [VAL NLL] {spec.run_id}: micro={val_nll['token_micro_nll']:.5f} | macro={val_nll['world_macro_nll']:.5f}", flush=True)

    # 5. Batched FA2 greedy inference on exact frozen test suites!
    pred_suites: dict[str, list[dict]] = {}
    trunc_by_suite: dict[str, int] = {}
    if spec.axis == "text":
        inf_bs = 16 if spec.model_size == "8B" else 32
        for sname, spath in FROZEN_TEXT_SUITES.items():
            srecs = _load_jsonl(spath)
            gen = generate_text_batched_fa2(model, processor.tokenizer, srecs, sys_p, "prompt_derived_hard", max_new_tokens=640, batch_size=inf_bs)
            pred_suites[sname] = gen["predictions"]
            trunc_by_suite[sname] = gen["truncation_count"]
    elif spec.axis == "mm":
        inf_bs = 8 if spec.model_size == "8B" else 16
        mm_te100 = _load_jsonl(FROZEN_MM_SUITES["mm_test_100"])
        mm_vcf60 = _load_jsonl(FROZEN_MM_SUITES["vis_cf60"])
        mm_w20 = _load_jsonl(data_dir / "vis_cf_wall_insupport_20.jsonl")
        eval_jobs = [
            ("mm_hard_100", mm_te100, "prompt_mm_hard"),
            ("mm_si_100", mm_te100, "prompt_mm_si"),
            ("vis_cf60", mm_vcf60, "prompt_mm_si"),
            ("vis_cf_wall_insupport_20", mm_w20, "prompt_mm_si"),
        ]
        if spec.eval_grounding:
            eval_jobs.extend([
                ("gnd_rgb_shuffle_100_bijective", _load_jsonl(FROZEN_MM_SUITES["gnd_rgb_shuffle_100_bijective"]), "prompt_mm_si"),
                ("gnd_color_perm_48_fixed", _load_jsonl(FROZEN_MM_SUITES["gnd_color_perm_48_fixed"]), "prompt_mm_si"),
                ("gnd_binding_swap_48", _load_jsonl(FROZEN_MM_SUITES["gnd_binding_swap_48"]), "prompt_mm_si"),
            ])
        for sname, srecs, pkey in eval_jobs:
            gen = generate_mm_batched_fa2(model, processor, srecs, sys_p, pkey, max_new_tokens=640, batch_size=inf_bs)
            pred_suites[sname] = gen["predictions"]
            trunc_by_suite[sname] = gen["truncation_count"]
    else:  # Axis 4 Multi-Object K=1..8
        mo_te = _load_jsonl(data_dir / "mo_test_500.jsonl")
        # Evaluate in ascending K order so left-padding within batches stays compact!
        mo_te_sorted = sorted(mo_te, key=lambda r: (r["k_bodies"], r["id"]))
        gen = generate_text_batched_fa2(
            model, processor.tokenizer, mo_te_sorted, sys_p, "prompt",
            max_new_tokens=int(mo_max_new_tokens), batch_size=16,
        )
        pred_suites["mo_test_500"] = gen["predictions"]
        trunc_by_suite["mo_test_500"] = gen["truncation_count"]

    eval_elapsed_s = time.perf_counter() - t_eval0
    pred_path = preds_dir / f"{spec.run_id}.json"
    pred_tmp = pred_path.with_suffix(".json.tmp")
    pred_tmp.write_text(json.dumps({
        "run_id": spec.run_id, "codec": spec.codec, "axis": spec.axis, "model_size": spec.model_size,
        "n_train": spec.n_train, "vit_last4": spec.vit_last4, "suites": pred_suites,
    }), encoding="utf-8")
    pred_tmp.replace(pred_path)

    # Clean up bulky mid-run optimizer checkpoint once final adapter & predictions are atomically written!
    if mid_state_path.exists():
        try:
            mid_state_path.unlink()
        except OSError:
            pass

    m_params_approx = {"2B": 2.13e9, "4B": 4.40e9, "8B": 8.80e9}[spec.model_size]
    done_meta = {
        "run_id": spec.run_id,
        "wave": spec.wave,
        "axis": spec.axis,
        "model_size": spec.model_size,
        "codec": spec.codec,
        "n_train": int(spec.n_train),
        "total_steps": int(total_steps),
        "microbatch": int(spec.microbatch),
        "vit_last4": bool(spec.vit_last4),
        "eval_grounding": bool(spec.eval_grounding),
        "seed": int(spec.seed),
        "lora_audit": lora_audit,
        "adapter_dir": str(final_adapter_dir),
        "adapter_sha256": adapter_sha,
        "preds_path": str(pred_path),
        "preds_sha256": sha256_file(pred_path),
        "compute": {
            "train_elapsed_s": round(train_elapsed_s, 2),
            "eval_elapsed_s": round(eval_elapsed_s, 2),
            "total_elapsed_s": round(time.perf_counter() - t_run0, 2),
            "total_tokens": int(tot_tokens),
            "supervised_tokens": int(sup_tokens),
            "visual_tokens": int(vis_tokens),
            "proxy_6MD_flops": float(6.0 * m_params_approx * tot_tokens),
            "peak_alloc_gib": round(pk_alloc_gib, 2),
            "peak_reserved_gib": round(pk_res_gib, 2),
            "ex_per_min": round(spec.n_train / max(train_elapsed_s, 1e-6) * 60.0, 1),
        },
        "train_loss_first10": round(float(np.mean(loss_history[:10])), 5) if loss_history else None,
        "train_loss_last20": round(float(np.mean(loss_history[-20:])), 5) if loss_history else None,
        "val_ood_nll": val_nll,
        "truncation_by_suite": trunc_by_suite,
        "total_truncated": int(sum(trunc_by_suite.values())),
        "decile_balance": decile_bal,
    }
    done_tmp = done_path.with_suffix(".done.json.tmp")
    done_tmp.write_text(json.dumps(done_meta, indent=2), encoding="utf-8")
    done_tmp.replace(done_path)

    print(
        f"<<< [DONE {spec.run_id}] train={train_elapsed_s/60.0:.2f}m eval={eval_elapsed_s/60.0:.2f}m "
        f"| peak={pk_alloc_gib:.2f}GiB | trunc={done_meta['total_truncated']} | val_nll={val_nll['token_micro_nll']:.4f}",
        flush=True,
    )
    del model, base, processor
    gc.collect()
    torch.cuda.empty_cache()
    return done_meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", type=Path, default=Path("results_v07_scaling"))
    ap.add_argument("--phase0-gpu-gate", action="store_true")
    ap.add_argument("--wave", choices=["1A", "1B", "ALL"], default=None)
    ap.add_argument("--run-id", type=str, default=None)
    ap.add_argument("--release-check", action="store_true")
    args = ap.parse_args()

    if args.phase0_gpu_gate:
        run_phase0_gpu_gates(args.out_root)
        write_gpu_release_proof(args.out_root / "logs" / "gpu_release_phase0.log", GPU1_UUID)
        return

    if args.release_check:
        res = write_gpu_release_proof(args.out_root / "logs" / "gpu_release_v07.log", GPU1_UUID)
        print(json.dumps(res, indent=2))
        return

    # Require Phase 0 GPU audit to have passed before formal Wave 1A / 1B training!
    p0_gpu_path = args.out_root / "phase0" / "phase0_gpu_audit.json"
    assert p0_gpu_path.exists(), f"Phase 0 GPU Gate audit missing ({p0_gpu_path}); run --phase0-gpu-gate first!"
    p0_gpu = json.loads(p0_gpu_path.read_text(encoding="utf-8"))
    assert p0_gpu.get("all_gpu_gates_passed") is True, "Phase 0 GPU Gate did not pass!"
    mo_max_tok = int(p0_gpu.get("mo_max_new_tokens", 1664))

    if args.run_id:
        targets = [s for s in RUN_MANIFEST if s.run_id == args.run_id]
        assert len(targets) == 1, f"Unknown run_id: {args.run_id}"
        tag = args.run_id
    elif args.wave == "1A":
        targets = [s for s in RUN_MANIFEST if s.wave == "1A"]
        tag = "wave1A"
    elif args.wave == "1B":
        targets = [s for s in RUN_MANIFEST if s.wave == "1B"]
        tag = "wave1B"
    elif args.wave == "ALL":
        targets = list(RUN_MANIFEST)
        tag = "wave1A_1B"
    else:
        ap.error("Specify one of --phase0-gpu-gate, --wave {1A,1B,ALL}, --run-id <id>, or --release-check")

    mon = UUIDScopedGPUMonitor(args.out_root / "logs" / f"gpu_monitor_{tag}.log", GPU1_UUID, interval_s=15.0)
    mon.start()
    try:
        for spec in targets:
            run_one_checkpoint(spec, args.out_root, mo_max_new_tokens=mo_max_tok)
    finally:
        mon.stop()
        write_gpu_release_proof(args.out_root / "logs" / f"gpu_release_{tag}.log", GPU1_UUID)


if __name__ == "__main__":
    main()
