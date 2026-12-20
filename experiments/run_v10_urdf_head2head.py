#!/usr/bin/env python3
"""Head-to-Head Benchmark: Dual-View RGB -> Nuxel vs RGB -> URDF XML (+ VLM Wall-Clock Decode Latency).

Closes the #1 peer skepticism question: "Why not just ask a VLM to output URDF XML?"
Supports three modes:
  1. `--mode cpu-audit` (0 GPU): Verifies URDF <-> Nuxel roundtrip, canonical multiplicity,
     exact Qwen3-VL BPE token inflation across 100 scenes, and outputs `urdf_h2h_cpu_audit.json`.
  2. `--mode latency --gpu <ID>` (~2 min on 1 free RTX 4090): Real wall-clock ms/world & tokens/sec
     measurement of Qwen3-VL-4B generating Nuxel vs CompactJSON vs Blender Python vs URDF XML.
  3. `--mode train --gpu <ID>` (~25 min on 1 free RTX 4090): Matched dual-view RGB -> Qwen3-VL-4B
     LoRA training (N=2,400, identical hyperparams & images) comparing Nuxel vs URDF XML on
     valid XML/compile rate, 3D PosMAE (mm), Mat<5%, Hollow F1, MuJoCo rollout, and wall-clock speed.

Strict GPU Safety: refuses to run GPU modes unless the chosen GPU has <500 MiB used and 0 compute apps.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

from nuxel.baselines.representations import BlenderCodeRep
from nuxel.bridges.urdf_bridge import compile_to_urdf, load_from_urdf
from nuxel.canonical import canonicalize_world
from nuxel.sdk import demo_world, format_world
from nuxel.world import NuxelWorld

DEFAULT_QWEN_MODEL_PATH = (
    "/media/hznu-303/sde/xfy/.cache/huggingface/hub/"
    "models--Qwen--Qwen3-VL-4B-Instruct/snapshots/ebb281ec70b05090aa6165b016eac8ec08e71b17"
)


def assert_gpu_strictly_free(gpu_id: int, max_used_mib: int = 500, max_util_pct: int = 10) -> str:
    """Hard guard: verify target GPU has <500 MiB used, <10% util, and zero active compute processes."""
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            str(gpu_id),
            "--query-gpu=uuid,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    uuid, mem_s, util_s = [x.strip() for x in out.split(",")]
    mem_mib, util_pct = int(mem_s), int(util_s)
    procs = subprocess.check_output(
        ["nvidia-smi", "-i", str(gpu_id), "--query-compute-apps=pid,used_memory", "--format=csv,noheader"],
        text=True,
    ).strip()
    if mem_mib >= max_used_mib or util_pct >= max_util_pct or procs:
        raise RuntimeError(
            f"REFUSING GPU {gpu_id} ({uuid}): occupied ({mem_mib} MiB, util={util_pct}%, procs={procs!r}). "
            "Wait until a GPU is completely free (<500 MiB, <10% util, 0 compute apps)."
        )
    return uuid


def _count_qwen_bpe(texts: list[str]) -> tuple[list[int], str]:
    try:
        from transformers import AutoTokenizer
        if Path(DEFAULT_QWEN_MODEL_PATH).exists():
            tok = AutoTokenizer.from_pretrained(DEFAULT_QWEN_MODEL_PATH, local_files_only=True)
            return [len(tok.encode(t, add_special_tokens=False)) for t in texts], "Qwen3-VL-4B-Instruct (direct)"
    except Exception:
        pass
    conda_py = "/home/xfy/conda/miniconda3/bin/python"
    if Path(conda_py).exists() and Path(DEFAULT_QWEN_MODEL_PATH).exists():
        code = (
            "import json, sys; from transformers import AutoTokenizer; "
            f"tok = AutoTokenizer.from_pretrained({DEFAULT_QWEN_MODEL_PATH!r}, local_files_only=True); "
            "texts = json.load(sys.stdin); "
            "print(json.dumps([len(tok.encode(t, add_special_tokens=False)) for t in texts]))"
        )
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        res = subprocess.run([conda_py, "-c", code], input=json.dumps(texts), text=True, capture_output=True, env=env, timeout=120)
        if res.returncode == 0 and res.stdout.strip():
            return json.loads(res.stdout.strip()), "Qwen3-VL-4B-Instruct (exact_bpe_subprocess)"
    return [max(1, round(len(t) / 4)) for t in texts], "char_div4_fallback"


def _load_mm_eval_worlds(limit: int = 100, strict: bool = False) -> tuple[list[tuple[str, NuxelWorld]], str, str | None]:
    """Load real frozen v0.7 OOD multimodal/multiobj worlds if present, else deterministic demo worlds."""
    import hashlib

    for cand in (
        Path("results_v07_scaling/data/val_mm_ood_200.jsonl"),
        Path("results_v07_scaling/data/mo_test_500.jsonl"),
    ):
        if cand.exists():
            raw_bytes = cand.read_bytes()
            sha = hashlib.sha256(raw_bytes).hexdigest()[:16]
            worlds: list[tuple[str, NuxelWorld]] = []
            for line in raw_bytes.decode("utf-8").splitlines()[:limit]:
                rec = json.loads(line)
                w_raw = rec.get("nuxir_json") or rec.get("world") or rec.get("gt_world")
                if w_raw is None:
                    continue
                txt = w_raw if isinstance(w_raw, str) else json.dumps(w_raw)
                worlds.append((rec.get("id", f"w_{len(worlds)}"), NuxelWorld.from_nuxir(txt, fmt="json")))
            if worlds:
                return worlds, str(cand), sha
    if strict:
        raise FileNotFoundError("Frozen v0.7 OOD dataset not found (refusing demo fallback in strict mode)")
    return [(name, demo_world(name)) for name in ("stack", "hollow_cup", "drawer", "lunar_desk")], "builtin_demo_worlds", None


def run_cpu_audit(out_dir: Path, limit: int = 100, strict: bool = False) -> dict[str, Any]:
    worlds, src_path, src_sha = _load_mm_eval_worlds(limit=limit, strict=strict)
    nux_txts, anc_txts, json_txts, urdf_txts, bl_txts = [], [], [], [], []
    urdf_roundtrip_ok = 0
    urdf_roundtrip_errors: list[str] = []
    urdf_max_pos_err_mm = 0.0
    urdf_hollow_bodies_preserved = 0
    hollow_bodies_total = 0

    for wid, w in worlds:
        wc = canonicalize_world(w)
        nux_txts.append(format_world(wc, codec="full_decimal", canonicalize=True))
        anc_txts.append(format_world(wc, codec="full_decimal_anchored", canonicalize=True))
        json_txts.append(format_world(wc, codec="compact_json", canonicalize=True))
        u_xml = compile_to_urdf(wc)
        urdf_txts.append(u_xml)
        bl_txts.append(BlenderCodeRep.from_world(wc).script)

        try:
            w_back = load_from_urdf(u_xml)
            if len(w_back.bodies) == len(wc.bodies):
                urdf_roundtrip_ok += 1
            for b_orig in wc.bodies:
                if any(p.sign < 0 for p in b_orig.nuxels):
                    hollow_bodies_total += 1
                    b_re = next((b for b in w_back.bodies if b.id == b_orig.id), None)
                    if b_re and any(p.sign < 0 for p in b_re.nuxels):
                        urdf_hollow_bodies_preserved += 1
                b_re = next((b for b in w_back.bodies if b.id == b_orig.id), None)
                if b_re and b_re.nuxels and b_orig.nuxels:
                    s0 = [p for p in b_orig.nuxels if p.sign >= 0][0]
                    r0 = [p for p in b_re.nuxels if p.sign >= 0][0]
                    urdf_max_pos_err_mm = max(urdf_max_pos_err_mm, 1000.0 * float(np.linalg.norm(s0.pos - r0.pos)))
        except Exception as exc:
            urdf_roundtrip_errors.append(f"{wid}: {exc}")

    all_texts = nux_txts + anc_txts + json_txts + urdf_txts + bl_txts
    all_cnts, tok_label = _count_qwen_bpe(all_texts)
    if strict and tok_label == "char_div4_fallback":
        raise RuntimeError("Exact Qwen3-VL BPE tokenizer unavailable (refusing char/4 fallback in strict mode)")
    n = len(worlds)
    c_nux = all_cnts[0:n]
    c_anc = all_cnts[n:2 * n]
    c_json = all_cnts[2 * n:3 * n]
    c_urdf = all_cnts[3 * n:4 * n]
    c_bl = all_cnts[4 * n:5 * n]

    def _s(vals):
        a = np.asarray(vals, dtype=float)
        return {"mean": round(float(np.mean(a)), 1), "p95": round(float(np.percentile(a, 95)), 1), "max": int(np.max(a))}

    base_mean = float(np.mean(c_nux))
    summary = {
        "n_worlds": n,
        "dataset_source": src_path,
        "dataset_sha256_prefix": src_sha,
        "tokenizer": tok_label,
        "bpe_tokens": {
            "nuxel_full_decimal": {**_s(c_nux), "ratio": 1.0},
            "nuxel_v10_anchored": {**_s(c_anc), "ratio": round(float(np.mean(c_anc)) / base_mean, 2)},
            "compact_json": {**_s(c_json), "ratio": round(float(np.mean(c_json)) / base_mean, 2)},
            "urdf_xml": {**_s(c_urdf), "ratio": round(float(np.mean(c_urdf)) / base_mean, 2)},
            "blender_python_simplified": {**_s(c_bl), "ratio": round(float(np.mean(c_bl)) / base_mean, 2)},
        },
        "urdf_structural_audit": {
            "roundtrip_body_count_ok": f"{urdf_roundtrip_ok}/{n}",
            "roundtrip_error_count": len(urdf_roundtrip_errors),
            "max_solid_pos_diff_mm": round(urdf_max_pos_err_mm, 3),
            "hollow_bodies_in_primitive_urdf_export": f"{urdf_hollow_bodies_preserved}/{hollow_bodies_total} (our primitive URDF exporter skips negative CSG cavities; standard URDF requires external meshes or multi-link convex parts for hollow geometry and has no native yield/uncertainty tags)",
        },
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "urdf_h2h_cpu_audit.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def run_gpu_latency(gpu_id: int, out_dir: Path, n_samples: int = 20) -> dict[str, Any]:
    """Measure real wall-clock autoregressive generation ms/world across formats on 1 free RTX 4090."""
    uuid = assert_gpu_strictly_free(gpu_id)
    os.environ["NUXEL_GPU_UUID"] = uuid
    os.environ["CUDA_VISIBLE_DEVICES"] = uuid
    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(DEFAULT_QWEN_MODEL_PATH, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        DEFAULT_QWEN_MODEL_PATH,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        local_files_only=True,
    )
    model.eval()

    worlds, _, _ = _load_mm_eval_worlds(limit=n_samples)
    formats = {
        "nuxel_full_decimal": lambda w: format_world(w, codec="full_decimal", canonicalize=True),
        "compact_json": lambda w: format_world(w, codec="compact_json", canonicalize=True),
        "urdf_xml": lambda w: compile_to_urdf(w),
    }

    # Measure length-matched autoregressive decode latency (fixed prompt, exact per-format BPE lengths on timed subset)
    results: dict[str, Any] = {
        "gpu_id": gpu_id,
        "gpu_uuid": uuid,
        "model": "Qwen3-VL-4B-Instruct (BF16)",
        "note": "Length-matched autoregressive decoding latency benchmark on fixed prompt (measures token-length decode scaling, not schema validity).",
        "formats": {},
    }
    base_prompt = "Output the exact 3D physical scene specification for a tabletop manipulation workspace:\n"
    inp = tok(base_prompt, return_tensors="pt").to("cuda:0")

    with torch.inference_mode():
        _ = model.generate(**inp, max_new_tokens=32, min_new_tokens=32, do_sample=False, use_cache=True)
    torch.cuda.synchronize()

    for fname, fn in formats.items():
        timed_lengths = [len(tok.encode(fn(w), add_special_tokens=False)) for _, w in worlds[: min(10, len(worlds))]]
        latencies_ms = []
        torch.cuda.reset_peak_memory_stats()
        for tgt_len in timed_lengths:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.inference_mode():
                _ = model.generate(
                    **inp,
                    max_new_tokens=int(tgt_len),
                    min_new_tokens=int(tgt_len),
                    do_sample=False,
                    use_cache=True,
                )
            torch.cuda.synchronize()
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        peak_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)
        med_ms = float(np.median(latencies_ms))
        med_len = int(round(float(np.median(timed_lengths))))
        total_toks = int(sum(timed_lengths))
        total_s = float(sum(latencies_ms)) / 1000.0
        results["formats"][fname] = {
            "n_timed": len(timed_lengths),
            "median_bpe_tokens": med_len,
            "mean_bpe_tokens": round(float(np.mean(timed_lengths)), 1),
            "median_decode_ms": round(med_ms, 1),
            "p95_decode_ms": round(float(np.percentile(latencies_ms, 95)), 1),
            "tokens_per_sec": round(total_toks / max(total_s, 1e-6), 1),
            "peak_vram_gib": round(peak_gib, 2),
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "vlm_decode_latency_4b.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    return results


def run_gpu_train_urdf_vs_nuxel(
    gpu_id: int,
    out_dir: Path,
    v07_root: Path = Path("results_v07_scaling"),
    n_train: int = 2400,
    test_jsonl: Path | None = None,
) -> dict[str, Any]:
    """Matched Dual-View RGB -> Qwen3-VL-4B LoRA showdown: Nuxel vs URDF XML (1 free RTX 4090)."""
    import gc
    import hashlib

    uuid = assert_gpu_strictly_free(gpu_id)
    os.environ["NUXEL_GPU_UUID"] = uuid
    os.environ["CUDA_VISIBLE_DEVICES"] = uuid
    import bitsandbytes as bnb
    import torch
    from experiments.run_v07_scaling import (
        FROZEN_MM_SUITES,
        UUIDScopedGPUMonitor,
        _lr_multiplier,
        _seed_all,
        _sup_only_loss_sum,
        assert_single_gpu_uuid,
        attach_and_audit_lora,
        collate_mm_batch,
        generate_mm_batched_fa2,
        load_base_and_processor,
    )
    from nuxel.v06_stats import sha256_file, stable_seed
    from nuxel.v07_scaling import get_v07_system_prompt

    assert_single_gpu_uuid(uuid)

    tr_path = v07_root / "data" / "mm_train_9600.jsonl"
    te_path = test_jsonl or FROZEN_MM_SUITES["mm_test_100"]
    if not tr_path.exists() or not te_path.exists():
        raise FileNotFoundError(f"Missing frozen v0.7 multimodal corpus at {tr_path} / {te_path}")

    all_tr = [json.loads(ln) for ln in tr_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    # Deterministic identical subset & shuffle order matching v0.7 protocol
    perm = np.random.default_rng(stable_seed("v10_urdf_h2h", n_train, 42)).permutation(len(all_tr))[:n_train]
    raw_tr = [all_tr[int(i)] for i in perm]
    raw_te = [json.loads(ln) for ln in te_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    # Precompute canonical URDF target into every training record's `targets["urdf_xml"]` slot
    for rec in raw_tr:
        w_raw = rec.get("nuxir_json") or rec.get("world")
        w_obj = NuxelWorld.from_nuxir(w_raw if isinstance(w_raw, str) else json.dumps(w_raw), fmt="json")
        rec.setdefault("targets", {})["urdf_xml"] = compile_to_urdf(canonicalize_world(w_obj))

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)
    mon = UUIDScopedGPUMonitor(out_dir / "logs" / f"gpu_monitor_urdf_h2h_N{len(raw_tr)}.log", uuid)
    mon.start()
    summary: dict[str, Any] = {
        "gpu_id": gpu_id,
        "gpu_uuid": uuid,
        "n_train": len(raw_tr),
        "n_test": len(raw_te),
        "train_jsonl": str(tr_path),
        "test_jsonl": str(te_path),
        "shared_neutral_prompt": True,
        "arms": {},
    }
    def _format_neutral_prompt(txt: str) -> str:
        """Remove target-format branding from user prompts so Nuxel & URDF arms receive identical neutral instructions."""
        out = txt.replace(
            "Compile the observed physical scene from the calibrated RGB views directly into Physel-3D format.",
            "Reconstruct the observed physical scene from the calibrated RGB views into the requested target schema.",
        ).replace(
            "Compile the observed physical scene from the calibrated RGB views directly into Nuxel format.",
            "Reconstruct the observed physical scene from the calibrated RGB views into the requested target schema.",
        )
        return out

    # Pre-sanitize copies so raw frozen JSONLs on disk remain untouched
    raw_tr_neutral = []
    for rec in raw_tr:
        rc = dict(rec)
        rc["prompt"] = _format_neutral_prompt(rec["prompt"])
        raw_tr_neutral.append(rc)
    raw_te_neutral = []
    for rec in raw_te:
        rc = dict(rec)
        rc["prompt_mm_hard"] = _format_neutral_prompt(rec["prompt_mm_hard"])
        rc["prompt_mm_si"] = _format_neutral_prompt(rec["prompt_mm_si"])
        raw_te_neutral.append(rc)
    raw_tr, raw_te = raw_tr_neutral, raw_te_neutral

    shared_h2h_prefix = (
        "Reconstruct the calibrated physical scene directly in the requested format (no Blender/code).\n"
        "Physics rules: fixed table top z=0 (center z=-sz, mass=50.00kg, mu=0.50, k=5000, Fy=500.0, rel=0); "
        "resting z=sz+0.001; stacked z=z_base_top+sz+0.001; prismatic drawer z=sz+0.06; "
        "hollow cavity: r_cav=r-wall, h_cav=h-0.5*wall, z_cav=z_outer+wall, mass=0, rel_m=0. "
        "Derived laws: half=full/2, m=W/|g|, mu=F_break/N_load, k=F_spring/(dx_mm/1000), Fy=crush_mN/1000.\n"
        "Multimodal views (448x448): View1 oblique_full loc=(1.30,-1.30,1.50)->(0,0,0.04) f=32mm/36mm; "
        "View2 topdown_zoom loc=(0,0,0.972)->(0,0,0) f=35mm/36mm ([-0.50,+0.50]m, 2.23mm/px). "
        "Table z=0 has 10cm checkerboard + 10cm +X crimson / +Y emerald origin cross. "
        "Infer ALL 3D geometry/hollowness/wall/stacking from RGB and bind non-visual physics by color tag.\n"
    )
    arm_specs = [
        (
            "full_decimal",
            shared_h2h_prefix
            + "Target Schema (Nuxel FullDecimal): <W>...</W> lines F, B, P, /B, EJ in SI units (ties-to-even; exact zero='0'; "
            "%.4f pos/quat/size/lim; %.2f field/eps/m/mu/rel; %.0f k; %.1f Fy/joint; cavity m=0,rel_m=0). "
            "F(6)=[gx,gy,gz,L_ref,M_ref,damp]; B(3)=[regime,container(-|idx),fill]; "
            "P(20)=[meta=(level<<3)|(neg<<2)|q_max_idx,parent,x,y,z,qa,qb,qc,sx,sy,sz,e1,e2,m,mu,k,Fy,rel_m,rel_mu,rel_k]; "
            "EJ(7)=[jtype(0=prism,1=rev),ba,bb,axis_id(0..5),limit,sfric,damp].",
            640,
        ),
        (
            "urdf_xml",
            shared_h2h_prefix
            + 'Target Schema (URDF XML): output <?xml version="1.0" encoding="utf-8"?> and a single valid <robot name="nuxel_world">...</robot> '
            'with <link name="world"/> plus one <link name="..."> per body containing <inertial><origin xyz="0 0 0" rpy="0 0 0"/>'
            '<mass value="..."/><inertia ixx="..." ixy="0" ixz="0" iyy="..." iyz="0" izz="..."/></inertial>, '
            'optional <contact><lateral_friction value="..."/></contact> (when mu!=0.5), and matching <visual>/<collision> blocks '
            '(link-local <origin xyz="..." rpy="..."/> with <box size="2*sx 2*sy 2*sz"/>, <cylinder radius="r" length="2*sz"/>, or <sphere radius="r"/>). '
            'Connect every body via <joint name="j_<id>_world" type="fixed|floating"><parent link="world"/><child link="..."/><origin xyz="..." rpy="..."/></joint> '
            '(or parent link + <axis>/<limit>/<dynamics> for articulated prismatic/revolute joints).',
            1536,
        ),
    ]

    summary["shared_h2h_prefix_sha256"] = hashlib.sha256(shared_h2h_prefix.encode("utf-8")).hexdigest()
    try:
        for arm_codec, sys_p, max_new in arm_specs:
            print(f"\n[URDF-H2H] === Starting Arm: {arm_codec} (N={len(raw_tr)}, max_new={max_new}) ===", flush=True)
            _seed_all(42)
            base, processor = load_base_and_processor("4B")
            model, lora_audit = attach_and_audit_lora(base, vit_last4=False, lora_dropout=0.05)
            trainable = [p for p in model.parameters() if p.requires_grad]
            opt = bnb.optim.AdamW8bit(trainable, lr=2.0e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)

            total_steps = len(raw_tr) // 16
            warmup = max(2, int(0.08 * total_steps))
            model.train()
            torch.cuda.reset_peak_memory_stats()
            t_tr0 = time.perf_counter()
            tot_sup_tokens = 0
            loss_hist: list[float] = []

            for step in range(total_steps):
                lr_cur = 2.0e-4 * _lr_multiplier(step, total_steps, warmup)
                for pg in opt.param_groups:
                    pg["lr"] = lr_cur
                opt.zero_grad(set_to_none=True)
                step_recs = raw_tr[step * 16:(step + 1) * 16]
                mbs = [
                    collate_mm_batch(processor, step_recs[k:k + 2], sys_p, arm_codec, prompt_key="prompt", device="cuda:0")
                    for k in range(0, 16, 2)
                ]
                s_step = sum(n_sup for _, n_sup, _ in mbs)
                tot_sup_tokens += s_step
                s_loss = 0.0
                for batch, _, _ in mbs:
                    ls, _ = _sup_only_loss_sum(model, batch)
                    (ls / float(max(s_step, 1))).backward()
                    s_loss += float((ls / float(max(s_step, 1))).item())
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                loss_hist.append(s_loss)
                if (step + 1) % 25 == 0 or step == total_steps - 1:
                    print(
                        f"  [{arm_codec}] step {step + 1}/{total_steps} | loss={s_loss:.4f} | elapsed={(time.perf_counter()-t_tr0)/60:.1f}m",
                        flush=True,
                    )

            torch.cuda.synchronize()
            train_min = (time.perf_counter() - t_tr0) / 60.0
            peak_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)

            ad_dir = out_dir / "adapters" / f"h2h_4B_mm_{arm_codec}_N{len(raw_tr)}"
            ad_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(ad_dir))
            sf = ad_dir / "adapter_model.safetensors"
            ad_sha = sha256_file(sf if sf.exists() else ad_dir / "adapter_model.bin")

            del opt, trainable
            gc.collect()
            torch.cuda.empty_cache()

            # Batched FA2 greedy inference on frozen MM-Hard-100 & MM-SI-100 (MuJoCo eval runs cleanly in --mode eval-h2h!)
            model.eval()
            infer_meta: dict[str, Any] = {}
            saved_preds: dict[str, Any] = {}
            for sname, pkey in (("mm_hard_100", "prompt_mm_hard"), ("mm_si_100", "prompt_mm_si")):
                # Strictly matched batch_size=4 for BOTH arms so wall-clock ms/world comparison is 100% apples-to-apples (P1)!
                inf_bs = 4
                torch.cuda.synchronize()
                ti0 = time.perf_counter()
                gen_out = generate_mm_batched_fa2(
                    model, processor, raw_te, sys_p, prompt_key=pkey, max_new_tokens=max_new, batch_size=inf_bs
                )
                torch.cuda.synchronize()
                infer_total_s = time.perf_counter() - ti0
                preds = gen_out["predictions"]
                gen_toks = [int(p["gen_tokens"]) for p in preds]
                infer_meta[sname] = {
                    "infer_total_s": round(infer_total_s, 2),
                    "mean_infer_ms_per_world": round((infer_total_s * 1000.0) / max(len(raw_te), 1), 1),
                    "mean_gen_tokens": round(float(np.mean(gen_toks)), 1),
                    "max_gen_tokens": int(np.max(gen_toks)),
                    "truncation_count": int(gen_out["truncation_count"]),
                    "batch_size": inf_bs,
                }
                saved_preds[sname] = preds
                print(
                    f"  [{arm_codec} | {sname}] gen_tok={infer_meta[sname]['mean_gen_tokens']} | "
                    f"infer={infer_meta[sname]['mean_infer_ms_per_world']}ms/w | trunc={infer_meta[sname]['truncation_count']}",
                    flush=True,
                )

            (out_dir / f"preds_{arm_codec}_N{len(raw_tr)}.json").write_text(json.dumps(saved_preds, indent=2), encoding="utf-8")
            summary["arms"][arm_codec] = {
                "train_min": round(train_min, 2),
                "peak_vram_gib": round(peak_gib, 2),
                "supervised_tokens": int(tot_sup_tokens),
                "final_loss": round(float(loss_hist[-1]), 5) if loss_hist else None,
                "lora_trainable_params": lora_audit.get("trainable_params"),
                "adapter_dir": str(ad_dir),
                "adapter_sha256": ad_sha,
                "system_prompt_chars": len(sys_p),
                "system_prompt_sha256": hashlib.sha256(sys_p.encode("utf-8")).hexdigest(),
                "infer": infer_meta,
            }
            del model, base, processor
            gc.collect()
            torch.cuda.empty_cache()
    finally:
        mon.stop()

    meta_path = out_dir / "urdf_vs_nuxel_train_meta.json"
    meta_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[URDF-H2H] GPU phase complete -> {meta_path} (run --mode eval-h2h in MuJoCo venv next)", flush=True)
    return summary


def _validate_urdf_xml_strict(xml_str: str) -> tuple[bool, str]:
    """Strict URDF semantic validator before `load_from_urdf` (fixes P1-06 permissive joint-type/schema bypass!)."""
    import xml.etree.ElementTree as ET

    try:
        root = ET.fromstring(xml_str)
    except Exception as exc:
        return False, f"xml_parse_error:{exc}"
    if root.tag != "robot":
        return False, f"invalid_root_tag:{root.tag}"
    links = root.findall("link")
    if not links:
        return False, "no_links"
    link_names: set[str] = set()
    non_world_links: set[str] = set()

    def _parse_floats(attr: str | None, n: int) -> list[float] | None:
        if attr is None:
            return None
        parts = attr.strip().split()
        if len(parts) != n:
            return None
        try:
            vals = [float(x) for x in parts]
        except Exception:
            return None
        if not all(np.isfinite(vals)):
            return None
        return vals

    for lk in links:
        lname = (lk.get("name") or "").strip()
        if not lname or lname in link_names:
            return False, f"invalid_or_duplicate_link:{lname!r}"
        link_names.add(lname)
        is_world = (lname == "world")
        if not is_world:
            non_world_links.add(lname)

        inerts = lk.findall("inertial")
        if (not is_world and len(inerts) != 1) or (is_world and len(inerts) > 1):
            return False, f"invalid_inertial_count:{lname}:{len(inerts)}"
        if inerts:
            inert = inerts[0]
            iorigs = inert.findall("origin")
            if len(iorigs) > 1:
                return False, f"duplicate_inertial_origin:{lname}"
            if iorigs:
                if iorigs[0].get("xyz") is not None and _parse_floats(iorigs[0].get("xyz"), 3) is None:
                    return False, f"invalid_inertial_xyz:{lname}"
                if iorigs[0].get("rpy") is not None and _parse_floats(iorigs[0].get("rpy"), 3) is None:
                    return False, f"invalid_inertial_rpy:{lname}"
            masses = inert.findall("mass")
            if len(masses) != 1:
                return False, f"missing_or_dup_mass:{lname}"
            try:
                m_val = float(masses[0].get("value", ""))
            except Exception:
                return False, f"invalid_mass:{lname}"
            if (not np.isfinite(m_val)) or m_val <= 0.0:
                return False, f"nonpositive_mass:{lname}"
            iners = inert.findall("inertia")
            if len(iners) != 1:
                return False, f"missing_or_dup_inertia_tensor:{lname}"
            iner_el = iners[0]
            for attr in ("ixx", "iyy", "izz"):
                try:
                    iv = float(iner_el.get(attr, ""))
                except Exception:
                    return False, f"invalid_inertia_{attr}:{lname}"
                if (not np.isfinite(iv)) or iv <= 0.0:
                    return False, f"nonpositive_inertia_{attr}:{lname}"
            for attr in ("ixy", "ixz", "iyz"):
                if iner_el.get(attr) is not None:
                    try:
                        if not np.isfinite(float(iner_el.get(attr, ""))):
                            return False, f"nonfinite_inertia_{attr}:{lname}"
                    except Exception:
                        return False, f"invalid_inertia_{attr}:{lname}"

        colls = lk.findall("collision")
        viss = lk.findall("visual")
        geoms = colls + viss
        if (not is_world) and (not geoms):
            return False, f"missing_geometry:{lname}"
        for gel in geoms:
            origs = gel.findall("origin")
            if len(origs) > 1:
                return False, f"duplicate_geom_origin:{lname}"
            if origs:
                if origs[0].get("xyz") is not None and _parse_floats(origs[0].get("xyz"), 3) is None:
                    return False, f"invalid_geom_xyz:{lname}"
                if origs[0].get("rpy") is not None and _parse_floats(origs[0].get("rpy"), 3) is None:
                    return False, f"invalid_geom_rpy:{lname}"
            gnodes = gel.findall("geometry")
            if len(gnodes) != 1:
                return False, f"invalid_geometry_count:{lname}:{len(gnodes)}"
            shapes = list(gnodes[0])
            if len(shapes) != 1:
                return False, f"invalid_shape_count:{lname}:{len(shapes)}"
            shape = shapes[0]
            if shape.tag == "box":
                sz = _parse_floats(shape.get("size"), 3)
                if sz is None or any(v <= 0.0 for v in sz):
                    return False, f"invalid_box_size:{lname}"
            elif shape.tag == "cylinder":
                try:
                    rad, length = float(shape.get("radius", "")), float(shape.get("length", ""))
                except Exception:
                    return False, f"invalid_cylinder:{lname}"
                if not (np.isfinite(rad) and np.isfinite(length) and rad > 0.0 and length > 0.0):
                    return False, f"nonpositive_cylinder:{lname}"
            elif shape.tag == "sphere":
                try:
                    rad = float(shape.get("radius", ""))
                except Exception:
                    return False, f"invalid_sphere:{lname}"
                if not (np.isfinite(rad) and rad > 0.0):
                    return False, f"nonpositive_sphere:{lname}"
            else:
                return False, f"unsupported_geometry:{lname}:{shape.tag}"

    if not non_world_links:
        return False, "no_non_world_links"

    valid_jtypes = {"fixed", "floating", "revolute", "prismatic", "continuous", "planar"}
    parent_of: dict[str, str] = {}
    joint_names: set[str] = set()
    for jel in root.findall("joint"):
        jname = (jel.get("name") or "").strip()
        jtype = (jel.get("type") or "").strip()
        if not jname or jname in joint_names:
            return False, f"invalid_or_duplicate_joint:{jname!r}"
        joint_names.add(jname)
        if jtype not in valid_jtypes:
            return False, f"invalid_joint_type:{jtype!r}"
        p_els, c_els = jel.findall("parent"), jel.findall("child")
        if len(p_els) != 1 or len(c_els) != 1:
            return False, f"missing_or_dup_joint_endpoints:{jname}"
        plink = (p_els[0].get("link") or "").strip()
        clink = (c_els[0].get("link") or "").strip()
        # Require BOTH parent and child links (including `world` when referenced!) to be explicitly declared (P1-06!)
        if (plink not in link_names) or (clink not in non_world_links):
            return False, f"dangling_joint_link:{jname}"
        if plink == clink or clink in parent_of:
            return False, f"self_or_duplicate_child_joint:{jname}"
        parent_of[clink] = plink
        origs = jel.findall("origin")
        if len(origs) > 1:
            return False, f"duplicate_joint_origin:{jname}"
        if origs:
            if origs[0].get("xyz") is not None and _parse_floats(origs[0].get("xyz"), 3) is None:
                return False, f"invalid_joint_xyz:{jname}"
            if origs[0].get("rpy") is not None and _parse_floats(origs[0].get("rpy"), 3) is None:
                return False, f"invalid_joint_rpy:{jname}"
        if jtype in ("revolute", "prismatic"):
            lims = jel.findall("limit")
            if len(lims) != 1:
                return False, f"missing_or_dup_joint_limit:{jname}"
            try:
                lo, hi = float(lims[0].get("lower", "")), float(lims[0].get("upper", ""))
            except Exception:
                return False, f"invalid_joint_limit:{jname}"
            if not (np.isfinite(lo) and np.isfinite(hi) and lo < hi):
                return False, f"degenerate_joint_limit:{jname}"
        if jtype in ("revolute", "prismatic", "continuous", "planar"):
            axes = jel.findall("axis")
            if len(axes) > 1:
                return False, f"duplicate_joint_axis:{jname}"
            if axes:
                ax_v = _parse_floats(axes[0].get("xyz"), 3)
                if ax_v is None or float(np.linalg.norm(ax_v)) <= 1e-6:
                    return False, f"invalid_joint_axis:{jname}"

    for clink in parent_of:
        cur = clink
        seen: set[str] = set()
        while cur in parent_of:
            if cur in seen:
                return False, f"joint_cycle:{clink}"
            seen.add(cur)
            cur = parent_of[cur]
    # Require a single connected kinematic root tree (reject disconnected multi-root forests, P1-06!)
    roots = [lname for lname in link_names if lname not in parent_of]
    if len(roots) != 1:
        return False, f"disconnected_or_multi_root:{len(roots)}"
    return True, "ok"


def run_cpu_eval_h2h(out_dir: Path, n_train: int = 2400) -> dict[str, Any]:
    """Run real Linux MuJoCo 4.1.0 evaluation on saved URDF vs Nuxel predictions (CPU-only, .venv).
    Explicitly separates (P0-13):
      1) Primary jointly-expressible URDF-native head-to-head metrics (+ paired Wilcoxon/McNemar/Bootstrap CIs + solid-only 56 subset)
      2) Secondary full-physics expressivity metrics (+ exact GT round-trip ceilings for both formats).
    """
    import xml.etree.ElementTree as ET
    from scipy.optimize import linear_sum_assignment
    from scipy.stats import binomtest, wilcoxon
    from nuxel.bridges.mujoco_bridge import MuJoCoVerifier
    from nuxel.v07_eval import evaluate_mm_world_v07

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    meta_path = out_dir / "urdf_vs_nuxel_train_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    raw_te = [json.loads(ln) for ln in Path(meta["test_jsonl"]).read_text(encoding="utf-8").splitlines() if ln.strip()]
    verifier = MuJoCoVerifier()

    def _align_by_id(recs: list[dict], plist: list[dict]) -> list[tuple[dict, dict]]:
        by_id = {str(p["id"]): p for p in plist}
        if len(by_id) != len(plist) or len(by_id) != len(recs):
            raise ValueError(f"Prediction ID/count mismatch: {len(plist)} vs {len(recs)}")
        return [(r, by_id[str(r["id"])]) for r in recs]

    def _check_urdf_native_mass_5pct(w_gt_c: NuxelWorld, w_pr_c: NuxelWorld) -> bool:
        g_dyn = [b for b in w_gt_c.bodies if b.regime != "fixed"]
        p_dyn = [b for b in w_pr_c.bodies if b.regime != "fixed"]
        if len(g_dyn) != len(p_dyn) or not g_dyn:
            return False
        cost = np.array([[float(np.linalg.norm(a.com_world() - b.com_world())) for b in p_dyn] for a in g_dyn])
        ri, ci = linear_sum_assignment(cost)
        for ig, ip in zip(ri, ci):
            gm = float(g_dyn[int(ig)].total_mass_belief().mean)
            pm = float(p_dyn[int(ip)].total_mass_belief().mean)
            if abs(pm - gm) / max(gm, 1e-6) >= 0.05:
                return False
        return True

    def _normalize_primary_rollout_world(w_in: NuxelWorld, w_gt_ref: NuxelWorld) -> NuxelWorld:
        """Equalize non-shared physical fields (ambient gravity + contact stiffness/yield) across BOTH Nuxel & URDF
        strictly for the Primary jointly-expressible rollout (P0-13), isolating 3D pose/extent/mass/joint/stability."""
        import copy
        from nuxel import GaussianParam
        wn = copy.deepcopy(w_in)
        wn.field = copy.deepcopy(w_gt_ref.field)
        for b in wn.bodies:
            for p in b.nuxels:
                p.belief.stiffness_npm = GaussianParam(20000.0, 0.0)
                p.belief.yield_force_n = GaussianParam(500.0, 0.0)
        return wn

    def _primary_rollout_stable(w_in: NuxelWorld, w_gt_ref: NuxelWorld) -> bool:
        try:
            wn = _normalize_primary_rollout_world(w_in, w_gt_ref)
            res = verifier.verify_rollout(wn, duration_s=0.30, timestep=0.002, include_floor=False)
            return bool(res.get("passed")) and bool(res.get("rest_stable"))
        except Exception:
            return False

    # Compute exact GT round-trip ceilings for BOTH formats & exact paired GT-feasible subset (P0-13!)
    gt_ceilings: dict[str, dict[str, float]] = {}
    gt_ok_ids_by_arm: dict[str, set[str]] = {}
    for arm_c in ("full_decimal", "urdf_xml"):
        c_gram = c_stab = c_mass = c_native = c_full = c_solid_native = c_solid_tot = 0
        ok_ids: set[str] = set()
        for rec in raw_te:
            w_gt0 = canonicalize_world(NuxelWorld.from_nuxir(rec["physir_json"], fmt="json"), True, True)
            is_sol = not any(bool(o.get("hollow")) for o in rec.get("meta", {}).get("objects", []))
            w_rt = (
                canonicalize_world(load_from_urdf(compile_to_urdf(w_gt0), gravity_mps2=tuple(w_gt0.field.gravity_mps2)), True, True)
                if arm_c == "urdf_xml"
                else w_gt0
            )
            tok_rt = format_world(w_rt, codec="full_decimal", canonicalize=True)
            ev_rt = evaluate_mm_world_v07(tok_rt, rec, codec="full_decimal", suite_name="mm_si_100", verifier=verifier)
            m5_rt = _check_urdf_native_mass_5pct(w_gt0, w_rt)
            p_ok = (ev_rt.get("vis_pos_err_mm") is not None) and float(ev_rt["vis_pos_err_mm"]) < 25.0
            e_ok = (ev_rt.get("vis_ext_err_mm") is not None) and float(ev_rt["vis_ext_err_mm"]) < 15.0
            prim_stab_rt = _primary_rollout_stable(w_rt, w_gt0)
            nat_ok = bool(ev_rt.get("grammar_valid") and p_ok and e_ok and m5_rt and prim_stab_rt)
            c_gram += int(bool(ev_rt.get("grammar_valid")))
            c_stab += int(prim_stab_rt)
            c_mass += int(m5_rt)
            c_native += int(nat_ok)
            c_full += int(bool(ev_rt.get("s_joint_full_vis")))
            if nat_ok:
                ok_ids.add(str(rec["id"]))
            if is_sol:
                c_solid_tot += 1
                c_solid_native += int(nat_ok)
        gt_ok_ids_by_arm[arm_c] = ok_ids
        gt_ceilings[arm_c] = {
            "grammar_valid_pct": round(100.0 * c_gram / len(raw_te), 1),
            "primary_equalized_stable_pct": round(100.0 * c_stab / len(raw_te), 1),
            "mass_5pct_pct": round(100.0 * c_mass / len(raw_te), 1),
            "urdf_native_joint_pct": round(100.0 * c_native / len(raw_te), 1),
            "solid_only_urdf_native_joint_pct": round(100.0 * c_solid_native / max(c_solid_tot, 1), 1),
            "full_physics_s_joint_vis_pct": round(100.0 * c_full / len(raw_te), 1),
        }
    paired_gt_feasible_ids = sorted(gt_ok_ids_by_arm["full_decimal"] & gt_ok_ids_by_arm["urdf_xml"])

    full_report = dict(meta)
    full_report["gt_roundtrip_ceiling"] = gt_ceilings
    full_report["paired_gt_feasible_count"] = len(paired_gt_feasible_ids)
    full_report["eval"] = {}
    all_rows_by_arm: dict[str, dict[str, list[dict]]] = {}

    for arm_codec in ("full_decimal", "urdf_xml"):
        pred_file = out_dir / f"preds_{arm_codec}_N{n_train}.json"
        saved_preds = json.loads(pred_file.read_text(encoding="utf-8"))
        arm_suites: dict[str, Any] = {}
        arm_rows: dict[str, Any] = {}
        for sname in ("mm_hard_100", "mm_si_100"):
            aligned = _align_by_id(raw_te, saved_preds[sname])
            rows = []
            xml_valid = parse_ok = mat5_ok = mass5_ok = geom_ok_cnt = native_joint_ok = mj_ok = prim_mj_ok = s_dyn_ok = s_full_ok = s_strict_ok = 0
            solid_native_ok = solid_full_ok = solid_total = 0
            pos_errs: list[float] = []
            ext_errs: list[float] = []
            hollow_tp = hollow_fp = hollow_fn = 0

            for rec, pred_item in aligned:
                pred_txt = str(pred_item["prediction"]).strip()
                is_hollow_gt = any(bool(o.get("hollow")) for o in rec.get("meta", {}).get("objects", []))
                w_gt_c = canonicalize_world(NuxelWorld.from_nuxir(rec["physir_json"], fmt="json"), True, True)
                w_pr_c: NuxelWorld | None = None
                if arm_codec == "urdf_xml":
                    try:
                        ET.fromstring(pred_txt)
                        xml_valid += 1
                    except Exception:
                        pass
                    urdf_sem_ok, urdf_sem_err = _validate_urdf_xml_strict(pred_txt)
                    if not urdf_sem_ok:
                        w_pr_c = None
                        ev = {
                            "grammar_valid": False,
                            "s_joint_dyn_vis": False,
                            "s_joint_full_vis": False,
                            "s_joint_full": False,
                            "error": urdf_sem_err,
                        }
                    else:
                        try:
                            w_pr_c = canonicalize_world(load_from_urdf(pred_txt, gravity_mps2=tuple(w_gt_c.field.gravity_mps2)), True, True)
                            pred_as_nux = format_world(w_pr_c, codec="full_decimal", canonicalize=True)
                            ev = evaluate_mm_world_v07(pred_as_nux, rec, codec="full_decimal", suite_name=sname, verifier=verifier)
                        except Exception as exc:
                            w_pr_c = None
                            ev = {"grammar_valid": False, "s_joint_dyn_vis": False, "s_joint_full_vis": False, "s_joint_full": False, "error": str(exc)}
                else:
                    ev = evaluate_mm_world_v07(pred_txt, rec, codec="full_decimal", suite_name=sname, verifier=verifier)
                    if ev.get("grammar_valid"):
                        try:
                            from nuxel.v07_eval import strict_decode_v07
                            w_pr_c = strict_decode_v07(pred_txt, codec="full_decimal")["canon_world"]
                        except Exception:
                            w_pr_c = None

                m5_native = bool(w_pr_c is not None and _check_urdf_native_mass_5pct(w_gt_c, w_pr_c))
                prim_stab = bool(w_pr_c is not None and _primary_rollout_stable(w_pr_c, w_gt_c))
                p_mm = float(ev["vis_pos_err_mm"]) if ev.get("vis_pos_err_mm") is not None else None
                e_mm = float(ev["vis_ext_err_mm"]) if ev.get("vis_ext_err_mm") is not None else None
                g_ok = bool(ev.get("grammar_valid") and (p_mm is not None and p_mm < 25.0) and (e_mm is not None and e_mm < 15.0))
                nat_ok = bool(g_ok and m5_native and prim_stab)

                if ev.get("grammar_valid"):
                    parse_ok += 1
                    if p_mm is not None:
                        pos_errs.append(p_mm)
                    if e_mm is not None:
                        ext_errs.append(e_mm)
                    if ev.get("acc_material_5pct"):
                        mat5_ok += 1
                    if ev.get("mujoco_stable"):
                        mj_ok += 1
                    hollow_tp += int(ev.get("hollow_tp", 0))
                    hollow_fp += int(ev.get("hollow_fp", 0))
                    hollow_fn += int(ev.get("hollow_fn", 0))
                else:
                    # Invalid predictions count honestly as false negatives for GT hollow bodies (P1-01!)
                    hollow_fn += sum(1 for o in rec.get("meta", {}).get("objects", []) if bool(o.get("hollow")))
                if prim_stab:
                    prim_mj_ok += 1
                if m5_native:
                    mass5_ok += 1
                if g_ok:
                    geom_ok_cnt += 1
                if nat_ok:
                    native_joint_ok += 1
                if ev.get("s_joint_dyn_vis"):
                    s_dyn_ok += 1
                if ev.get("s_joint_full_vis"):
                    s_full_ok += 1
                if ev.get("s_joint_full"):
                    s_strict_ok += 1
                if not is_hollow_gt:
                    solid_total += 1
                    if nat_ok:
                        solid_native_ok += 1
                    if ev.get("s_joint_full_vis"):
                        solid_full_ok += 1

                rows.append({
                    "id": rec["id"],
                    "archetype": rec.get("archetype"),
                    "is_hollow_gt": is_hollow_gt,
                    "in_paired_gt_feasible": str(rec["id"]) in set(paired_gt_feasible_ids),
                    "gen_tokens": int(pred_item["gen_tokens"]),
                    "truncated": bool(pred_item["truncated"]),
                    "grammar_valid": bool(ev.get("grammar_valid", False)),
                    "vis_pos_err_mm": round(p_mm, 3) if p_mm is not None else None,
                    "vis_ext_err_mm": round(e_mm, 3) if e_mm is not None else None,
                    "urdf_native_mass_5pct": m5_native,
                    "urdf_native_geom_ok": g_ok,
                    "primary_equalized_stable": prim_stab,
                    "urdf_native_joint_ok": nat_ok,
                    "acc_material_5pct": bool(ev.get("acc_material_5pct", False)),
                    "mujoco_stable": bool(ev.get("mujoco_stable", False)),
                    "hollow_exact_world": bool(ev.get("hollow_exact_world", False)),
                    "s_joint_dyn_vis": bool(ev.get("s_joint_dyn_vis", False)),
                    "s_joint_full_vis": bool(ev.get("s_joint_full_vis", False)),
                    "s_joint_full_strict": bool(ev.get("s_joint_full", False)),
                })

            denom_f1 = 2 * hollow_tp + hollow_fp + hollow_fn
            hollow_f1 = round(100.0 * (2 * hollow_tp) / denom_f1, 2) if denom_f1 > 0 else 0.0
            arm_suites[sname] = {
                **meta["arms"][arm_codec]["infer"][sname],
                "xml_syntax_valid_pct": round(100.0 * xml_valid / len(raw_te), 1) if arm_codec == "urdf_xml" else None,
                "parse_compile_rate_pct": round(100.0 * parse_ok / len(raw_te), 1),
                "primary_equalized_stable_pct": round(100.0 * prim_mj_ok / len(raw_te), 1),
                "mujoco_stable_pct": round(100.0 * mj_ok / len(raw_te), 1),
                "vis_pos_mae_mm": round(float(np.mean(pos_errs)), 2) if pos_errs else None,
                "vis_pos_med_mm": round(float(np.median(pos_errs)), 2) if pos_errs else None,
                "vis_pos_coverage_n": len(pos_errs),
                "vis_ext_mae_mm": round(float(np.mean(ext_errs)), 2) if ext_errs else None,
                "primary_urdf_native_mass_5pct": round(100.0 * mass5_ok / len(raw_te), 1),
                "primary_urdf_native_geom_25_15_pct": round(100.0 * geom_ok_cnt / len(raw_te), 1),
                "primary_urdf_native_joint_pct": round(100.0 * native_joint_ok / len(raw_te), 1),
                "primary_solid_only_56_urdf_native_joint_pct": round(100.0 * solid_native_ok / max(solid_total, 1), 1),
                "solid_only_count": solid_total,
                "expressivity_acc_material_5pct": round(100.0 * mat5_ok / len(raw_te), 1),
                "expressivity_hollow_f1_pct": hollow_f1,
                "expressivity_s_joint_dyn_vis_pct": round(100.0 * s_dyn_ok / len(raw_te), 1),
                "expressivity_s_joint_full_vis_pct": round(100.0 * s_full_ok / len(raw_te), 1),
                "expressivity_s_joint_full_strict_pct": round(100.0 * s_strict_ok / len(raw_te), 1),
                "expressivity_solid_only_full_vis_pct": round(100.0 * solid_full_ok / max(solid_total, 1), 1),
            }
            arm_rows[sname] = rows
            print(
                f"[EVAL {arm_codec} | {sname}] parse={arm_suites[sname]['parse_compile_rate_pct']}% | "
                f"PosMAE={arm_suites[sname]['vis_pos_mae_mm']}mm (med {arm_suites[sname]['vis_pos_med_mm']}mm) | "
                f"PRIMARY_URDF_NATIVE={arm_suites[sname]['primary_urdf_native_joint_pct']}% "
                f"(solid56={arm_suites[sname]['primary_solid_only_56_urdf_native_joint_pct']}%) | "
                f"FullPhys={arm_suites[sname]['expressivity_s_joint_full_vis_pct']}%",
                flush=True,
            )
        full_report["eval"][arm_codec] = arm_suites
        all_rows_by_arm[arm_codec] = arm_rows
        (out_dir / f"eval_rows_{arm_codec}_N{n_train}.json").write_text(json.dumps(arm_rows, indent=2), encoding="utf-8")

    # Compute exact paired statistical comparison (McNemar + Wilcoxon + paired bootstrap 95% CI) on Primary URDF-Native metrics!
    paired_stats: dict[str, Any] = {}
    rng = np.random.default_rng(2026)
    for sname in ("mm_hard_100", "mm_si_100"):
        rn = {r["id"]: r for r in all_rows_by_arm["full_decimal"][sname]}
        ru = {r["id"]: r for r in all_rows_by_arm["urdf_xml"][sname]}
        ids = sorted(rn.keys())

        def _mc_ci(key: str, id_subset: list[str]) -> dict[str, Any]:
            a = [bool(rn[i][key]) for i in id_subset]
            b = [bool(ru[i][key]) for i in id_subset]
            b10 = sum(1 for x, y in zip(a, b) if x and not y)
            b01 = sum(1 for x, y in zip(a, b) if (not x) and y)
            p = float(binomtest(min(b10, b01), b10 + b01, 0.5).pvalue) if (b10 + b01) > 0 else 1.0
            diffs = np.array([float(x) - float(y) for x, y in zip(a, b)], dtype=float)
            boots = [float(np.mean(diffs[rng.integers(0, len(diffs), size=len(diffs))])) * 100.0 for _ in range(5000)]
            return {
                "nuxel_pct": round(100.0 * float(np.mean(a)), 1),
                "urdf_pct": round(100.0 * float(np.mean(b)), 1),
                "nuxel_only_wins": b10,
                "urdf_only_wins": b01,
                "mcnemar_exact_p": p,
                "delta_ci95_pct": [round(float(np.percentile(boots, 2.5)), 2), round(float(np.percentile(boots, 97.5)), 2)],
            }

        both_pos = [i for i in ids if rn[i]["vis_pos_err_mm"] is not None and ru[i]["vis_pos_err_mm"] is not None]
        both_ext = [i for i in ids if rn[i]["vis_ext_err_mm"] is not None and ru[i]["vis_ext_err_mm"] is not None]
        sol_ids = [i for i in ids if not rn[i]["is_hollow_gt"]]
        paired_stats[sname] = {
            "primary_urdf_native_joint_all100": _mc_ci("urdf_native_joint_ok", ids),
            "primary_urdf_native_joint_paired_gt_feasible": {
                "n_feasible": len(paired_gt_feasible_ids),
                **_mc_ci("urdf_native_joint_ok", paired_gt_feasible_ids),
            },
            "primary_urdf_native_joint_solid56": _mc_ci("urdf_native_joint_ok", sol_ids),
            "primary_urdf_native_geom_25_15": _mc_ci("urdf_native_geom_ok", ids),
            "primary_urdf_native_mass_5pct": _mc_ci("urdf_native_mass_5pct", ids),
            "pos_wilcoxon_n_and_p": [
                len(both_pos),
                float(wilcoxon([rn[i]["vis_pos_err_mm"] for i in both_pos], [ru[i]["vis_pos_err_mm"] for i in both_pos]).pvalue)
                if len(both_pos) >= 5 else None,
            ],
            "ext_wilcoxon_n_and_p": [
                len(both_ext),
                float(wilcoxon([rn[i]["vis_ext_err_mm"] for i in both_ext], [ru[i]["vis_ext_err_mm"] for i in both_ext]).pvalue)
                if len(both_ext) >= 5 else None,
            ],
        }
    full_report["paired_primary_urdf_native_stats"] = paired_stats

    out_path = out_dir / "urdf_vs_nuxel_train_h2h.json"
    out_path.write_text(json.dumps(full_report, indent=2), encoding="utf-8")
    print(f"[EVAL DONE] Saved {out_path}", flush=True)
    return full_report


def main() -> None:
    ap = argparse.ArgumentParser(description="Nuxel vs URDF Head-to-Head & VLM Wall-Clock Latency Benchmark")
    ap.add_argument("--mode", choices=("cpu-audit", "latency", "train", "eval-h2h"), default="cpu-audit")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--n-train", type=int, default=2400)
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=Path("results_v10_release/speed"))
    args = ap.parse_args()

    if args.mode == "cpu-audit":
        run_cpu_audit(args.out_dir, limit=args.limit, strict=args.strict)
    elif args.mode == "latency":
        run_gpu_latency(args.gpu, args.out_dir, n_samples=min(20, args.limit))
    elif args.mode == "train":
        run_gpu_train_urdf_vs_nuxel(args.gpu, args.out_dir, n_train=args.n_train)
    elif args.mode == "eval-h2h":
        run_cpu_eval_h2h(args.out_dir, n_train=args.n_train)


if __name__ == "__main__":
    main()
