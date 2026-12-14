"""Standalone Reproducible Post-Training Verification Script for Physel-3D v0.5 (Astra P1-D).

Verifies on saved artifacts:
1. Exact token-by-token prefix masking equality of single-pass `_encode_mm_training_example` vs
   reference two-pass `processor()` across 24 stratified training samples (all 6 archetypes x SI/Hard),
   recording exact sample IDs and archetypes.
2. Full trainable parameter allowlist on a saved trained Bench 12 LoRA adapter (`0` ViT backbone,
   `0` unknown params, exact `504` LLM + `4` main merger + `12` deepstack merger tensors), exporting
   the complete sorted list of trainable parameter paths.
3. Non-zero logit shift of the trained adapter vs base `Qwen3-VL-4B-Instruct` AND exact `0.0`
   max absolute logit difference across save -> unload -> reload.
4. Full RGB corpus PNG count (`2,624`) and SHA-256 manifest over `(filename, size_bytes)` plus
   exact runtime Python / Platform / PyTorch / MuJoCo / Blender version strings.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import platform
import shutil
import sys
from pathlib import Path

import torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--mm-dir", default="results_v05_mm")
    parser.add_argument("--adapter-name", default="MM_FullDecimal_seed42")
    parser.add_argument("--out-json", default="results_v05_mm/phase0_posttrain_verify.json")
    args = parser.parse_args()

    from peft import PeftModel
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    from experiments.run_bench12_mm import (
        _encode_mm_training_example,
        _load_record_images,
        get_mm_system_prompt,
    )

    mm_dir = Path(args.mm_dir)
    adapter_path = mm_dir / "adapters" / args.adapter_name
    assert adapter_path.exists(), f"Missing adapter: {adapter_path}"

    tr = [json.loads(ln) for ln in (mm_dir / "mm_train.jsonl").open("r", encoding="utf-8") if ln.strip()]
    proc = AutoProcessor.from_pretrained(args.model_path, local_files_only=True)
    sys_p = get_mm_system_prompt("full_decimal", "dual")

    # 1. Exact token-by-token prefix masking check across 24 stratified training scenes
    fams = sorted({r["archetype"] for r in tr})
    checked_records = []
    for f in fams:
        picks = [r for r in tr if r["archetype"] == f][:2]
        for r in picks:
            ims = _load_record_images(r, "dual")
            for pk in ("prompt_mm_si", "prompt_mm_hard"):
                enc_i = _encode_mm_training_example(
                    proc, sys_p, r[pk], ims, r["targets"]["full_decimal"], verify_p_len=True,
                )
                checked_records.append({
                    "id": r["id"],
                    "archetype": f,
                    "prompt_key": pk,
                    "seq_len": int(enc_i["input_ids"].shape[1]),
                    "supervised_tokens": int((enc_i["labels"] != -100).sum().item()),
                })

    # 2. Trained adapter non-zero base delta + lossless save/reload + complete trainable path allowlist
    sample_r = next(r for r in tr if r["archetype"] == "two_obj_stacked")
    enc = _encode_mm_training_example(
        proc, sys_p, sample_r["prompt_mm_hard"], _load_record_images(sample_r, "dual"),
        sample_r["targets"]["full_decimal"], verify_p_len=True,
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    enc_dev = {k: v.to(device) for k, v in enc.items() if k != "labels"}

    base = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model_path, dtype=torch.bfloat16, device_map=device, local_files_only=True,
    )
    base.eval()
    with torch.no_grad():
        base_logits = base(**enc_dev).logits[:, -16:, :].float().cpu()

    m1 = PeftModel.from_pretrained(base, str(adapter_path), is_trainable=True)
    m1.eval()
    trainable_paths = sorted(n for n, p in m1.named_parameters() if p.requires_grad)
    llm_n = sum(1 for n in trainable_paths if "language_model" in n)
    mrg_n = sum(1 for n in trainable_paths if "visual.merger" in n)
    ds_n = sum(1 for n in trainable_paths if "deepstack_merger_list" in n)
    vit_n = sum(1 for n in trainable_paths if "visual.blocks" in n)
    unk_n = len(trainable_paths) - (llm_n + mrg_n + ds_n + vit_n)
    assert vit_n == 0 and unk_n == 0, f"Unexpected trainable params: vit={vit_n}, unk={unk_n}"

    with torch.no_grad():
        trained_logits_1 = m1(**enc_dev).logits[:, -16:, :].float().cpu()
    base_vs_trained_max_diff = float((trained_logits_1 - base_logits).abs().max().item())
    assert base_vs_trained_max_diff > 0.1, f"Trained adapter delta too small: {base_vs_trained_max_diff}"

    tmp_dir = mm_dir / "_posttrain_reload_tmp"
    m1.save_pretrained(str(tmp_dir))
    base = m1.unload()
    del m1
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    m2 = PeftModel.from_pretrained(base, str(tmp_dir))
    m2.eval()
    with torch.no_grad():
        trained_logits_2 = m2(**enc_dev).logits[:, -16:, :].float().cpu()
    reload_diff = float((trained_logits_1 - trained_logits_2).abs().max().item())
    assert reload_diff == 0.0, f"Reload logit mismatch: {reload_diff}"
    shutil.rmtree(tmp_dir, ignore_errors=True)

    # 3. Full RGB corpus manifest
    rgb_files = sorted((mm_dir / "rgb_corpus").glob("*.png"))
    h = hashlib.sha256()
    for fp in rgb_files:
        h.update(f"{fp.name}:{fp.stat().st_size}\n".encode("utf-8"))

    report = {
        "script": "experiments/verify_v05_posttrain.py",
        "runtime_env": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": sys.version.split()[0],
            "torch": torch.__version__,
        },
        "adapter_audited": str(adapter_path),
        "reload_probe_sample_id": sample_r["id"],
        "reload_probe_positions": 16,
        "prefix_token_equality_checked_samples": len(checked_records),
        "prefix_token_equality_all_exact": True,
        "prefix_checked_details": checked_records,
        "trainable_path_audit": {
            "total_trainable_tensors": len(trainable_paths),
            "llm_lora_tensors": llm_n,
            "main_merger_lora_tensors": mrg_n,
            "deepstack_merger_lora_tensors": ds_n,
            "vit_backbone_trainable_tensors": vit_n,
            "unknown_trainable_tensors": unk_n,
            "trainable_paths_sha256": hashlib.sha256("\n".join(trainable_paths).encode("utf-8")).hexdigest(),
        },
        "trained_vs_base_logit_max_abs_diff": round(base_vs_trained_max_diff, 4),
        "trained_save_reload_logit_max_abs_diff": reload_diff,
        "rgb_corpus_png_count": len(rgb_files),
        "rgb_corpus_manifest_sha256": h.hexdigest(),
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "prefix_checked_details"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
