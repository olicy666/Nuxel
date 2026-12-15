"""Physel-3D v0.6 Tier B Runner: N=100 Stratified Zero-Leakage Bench 4-v2 (9 Conditions,
Strict 2x2 Closed-Loop Factorial) using Batched Frozen Qwen3-VL-4B-Instruct on 1 Single Free GPU."""

from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from physel3d.bridges.llm_loop import parse_strict_llm_json
from physel3d.dynamics import HierarchicalBayesianCalibrator
from physel3d.v06_bench4 import (
    BENCH4_CONDITION_SPECS as CONDITION_SPECS,
    build_bench4_prompts,
    compute_bench4_tasks_sha256,
    compute_cbf_probe_rec as _compute_cbf_probe_rec,
    evaluate_bench4_action,
    generate_bench4_v06_tasks,
    mujoco_real_probe,
    render_bench4_rep as _render_rep,
    run_bench4_phase0_gates,
)
from physel3d.v06_stats import (
    exact_mcnemar,
    holm_bonferroni,
    paired_bootstrap_ci,
    runtime_metadata,
    sha256_file,
    sha256_text,
    stable_seed,
    wilson_ci95,
)


class GPUMonitor:
    """Continuous 15-second nvidia-smi monitor proving strict single-GPU exclusivity (G08)."""

    def __init__(self, log_path: Path, interval_s: float = 15.0):
        self.log_path = log_path
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _snapshot(self, label: str = ""):
        try:
            out_gpu = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=index,uuid,memory.used,memory.total,utilization.gpu", "--format=csv,noheader"],
                text=True, timeout=5,
            ).strip()
            out_proc = subprocess.check_output(
                ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory,process_name", "--format=csv,noheader"],
                text=True, timeout=5,
            ).strip()
        except Exception as exc:
            out_gpu, out_proc = f"err:{exc}", ""
        ts = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(f"=== {ts} {label} (CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES','')}) ===\n")
            f.write(out_gpu + "\n")
            f.write("PROCS: " + (out_proc if out_proc else "NONE") + "\n")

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


DEFAULT_MODEL_PATH = "/media/hznu-303/sde/xfy/.cache/huggingface/hub/models--Qwen--Qwen3-VL-4B-Instruct/snapshots/ebb281ec70b05090aa6165b016eac8ec08e71b17"


class BatchedFrozenQwen:
    """Read-only frozen Qwen3-VL-4B-Instruct greedy batched text generator on 1 single GPU."""

    def __init__(self, model_id: str = DEFAULT_MODEL_PATH, max_new_tokens: int = 512, batch_size: int = 16):
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        self.model_id = model_id
        self.max_new_tokens = int(max_new_tokens)
        self.batch_size = int(batch_size)
        self.processor = AutoProcessor.from_pretrained(model_id, local_files_only=True)
        self.tokenizer = self.processor.tokenizer
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True
        )
        self.model.eval()
        self.model_revision = getattr(self.model.config, "_commit_hash", None)
        mroot = Path(model_id)
        self.tokenizer_config_sha256 = sha256_file(mroot / "tokenizer_config.json") if (mroot / "tokenizer_config.json").exists() else None
        self.tokenizer_json_sha256 = sha256_file(mroot / "tokenizer.json") if (mroot / "tokenizer.json").exists() else None
        self.model_config_sha256 = sha256_file(mroot / "config.json") if (mroot / "config.json").exists() else None
        chat_tpl = getattr(self.tokenizer, "chat_template", None)
        self.chat_template_sha256 = sha256_text(str(chat_tpl)) if chat_tpl is not None else None

    def count_tokens(self, text: str) -> int:
        return int(len(self.tokenizer.encode(text, add_special_tokens=False)))

    def generate_batch(self, sys_usr_pairs: list[tuple[str, str]]) -> list[dict[str, Any]]:
        import torch

        outputs: list[dict[str, Any]] = []
        for start in range(0, len(sys_usr_pairs), self.batch_size):
            chunk = sys_usr_pairs[start:start + self.batch_size]
            formatted = []
            exact_in_toks = []
            for sys_p, usr_p in chunk:
                msgs = [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}]
                s = self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                formatted.append(s)
                exact_in_toks.append(len(self.tokenizer.encode(s, add_special_tokens=False)))

            t0 = time.perf_counter()
            enc = self.tokenizer(formatted, return_tensors="pt", padding=True).to("cuda:0")
            t_prefill_prep = time.perf_counter() - t0
            in_len = enc["input_ids"].shape[1]

            t1 = time.perf_counter()
            with torch.inference_mode():
                gen = self.model.generate(
                    **enc,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                    pad_token_id=self.tokenizer.pad_token_id,
                )
            torch.cuda.synchronize()
            gen_s = time.perf_counter() - t1

            for i in range(len(chunk)):
                new_ids = gen[i, in_len:]
                # Strip trailing pad/eos for exact output token count
                non_pad = [int(tid) for tid in new_ids.tolist() if tid != self.tokenizer.pad_token_id]
                truncated = len(non_pad) >= self.max_new_tokens and (non_pad[-1] != self.tokenizer.eos_token_id)
                text = self.tokenizer.decode(new_ids, skip_special_tokens=True)
                outputs.append({
                    "text": text,
                    "input_tokens_unpadded": int(exact_in_toks[i]),
                    "output_tokens": int(len(non_pad)),
                    "truncated": bool(truncated),
                    "batch_gen_s_per_item": float(gen_s / len(chunk)),
                    "batch_prep_s_per_item": float(t_prefill_prep / len(chunk)),
                })
        return outputs


class MuJoCoWorkerClient:
    """Thin persistent JSON-lines RPC client to `.venv/bin/python` running real MuJoCo 4.1.0."""

    def __init__(self, mj_python: str | None = None):
        self.mj_python = mj_python
        self.proc = None
        self.runtime_env = None
        if mj_python:
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = ""
            env["PYTHONPATH"] = "."
            self.proc = subprocess.Popen(
                [mj_python, "experiments/bench4_mj_worker.py"],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1, env=env,
            )
            hello = json.loads(self.proc.stdout.readline())
            assert hello.get("ready"), f"MuJoCo worker failed to start: {hello}"
            self.runtime_env = hello["runtime_env"]

    def probe(self, world, truth: dict, probe_action: dict, task_id: str, call_idx: int) -> dict:
        if self.proc is None:
            return mujoco_real_probe(world, truth, probe_action, task_id, call_idx)
        req = {
            "cmd": "probe",
            "world_physir": world.to_physir("json", include_diagnostics=False),
            "truth": truth, "probe_action": probe_action, "task_id": task_id, "call_idx": int(call_idx),
        }
        self.proc.stdin.write(json.dumps(req) + "\n")
        self.proc.stdin.flush()
        res = json.loads(self.proc.stdout.readline())
        res["observation"] = np.asarray(res["observation"], dtype=float)
        return res

    def eval_action(self, task: dict, world, kind: str, payload: dict) -> dict:
        if self.proc is None:
            return evaluate_bench4_action(task, world, kind, payload)
        req = {
            "cmd": "eval",
            "world_physir": world.to_physir("json", include_diagnostics=False),
            "subtype": task["subtype"], "truth": task["true_params"],
            "init_xy": task["init_xy"], "table_top_z": task["table_top_z"],
            "kind": kind, "payload": payload,
        }
        self.proc.stdin.write(json.dumps(req) + "\n")
        self.proc.stdin.flush()
        return json.loads(self.proc.stdout.readline())

    def close(self):
        if self.proc is not None:
            try:
                self.proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.kill()
            self.proc = None


def run_condition(llm: BatchedFrozenQwen, tasks: list[dict], cond_name: str, spec: dict, mj_client: MuJoCoWorkerClient) -> dict:
    max_rounds = int(spec["max_rounds"])
    rep_kind = spec["rep"]
    en_cal = bool(spec["enable_calibration"])
    en_cbf = bool(spec["enable_cbf"])
    en_rec = bool(spec["enable_probe_recommendation"])
    en_dyn = bool(spec["enable_dynamic_representation"])
    fb_mode = spec["feedback_mode"]

    # Initialize per-task state for batched round-synchronous execution
    states = []
    for t in tasks:
        rep0 = _render_rep(t["world"], rep_kind, probe_rec=_compute_cbf_probe_rec(t["world"], t) if en_rec else None)
        states.append({
            "task": t,
            "world": copy.deepcopy(t["world"]),
            "initial_rep": rep0,
            "rep_only_tokens": llm.count_tokens(rep0),
            "feedback": [],
            "history": [],
            "done": False,
            "success": False,
            "ever_crushed": False,
            "first_try_crushed": False,
            "first_exec_crushed": False,
            "executed_any": False,
            "probes_used": 0,
            "parse_errors": 0,
            "invalid_actions": 0,
            "last_round_probes": 0,
            "repeated_actions": 0,
            "cbf_rejections": 0,
            "truncated_calls": 0,
            "llm_calls": 0,
            "cum_input_tokens": 0,
            "cum_output_tokens": 0,
            "gen_time_s": 0.0,
            "mujoco_time_s": 0.0,
            "seen_action_sigs": set(),
            "probe_call_idx": 0,
        })

    calibrator = HierarchicalBayesianCalibrator()

    for r_idx in range(max_rounds):
        active = [st for st in states if not st["done"]]
        if not active:
            break
        prompts = []
        for st in active:
            t = st["task"]
            if en_dyn:
                rec = _compute_cbf_probe_rec(st["world"], t) if (en_rec and r_idx + 1 < max_rounds) else None
                rep_txt = _render_rep(st["world"], rep_kind, probe_rec=rec)
            else:
                rep_txt = st["initial_rep"]
            prompts.append(build_bench4_prompts(t, rep_txt, st["feedback"], r_idx, max_rounds))

        outs = llm.generate_batch(prompts)

        for st, out in zip(active, outs):
            t = st["task"]
            st["llm_calls"] += 1
            st["cum_input_tokens"] += out["input_tokens_unpadded"]
            st["cum_output_tokens"] += out["output_tokens"]
            st["gen_time_s"] += out["batch_gen_s_per_item"]
            if out["truncated"]:
                st["truncated_calls"] += 1

            raw_txt = out["text"]
            try:
                dec = parse_strict_llm_json(raw_txt)
            except ValueError as exc:
                st["parse_errors"] += 1
                st["feedback"].append(f"Round {r_idx+1}: JSON_PARSE_ERROR ({exc})")
                st["history"].append({"round": r_idx + 1, "raw": raw_txt, "error": str(exc)})
                continue

            kind = dec.get("decision")
            sig = json.dumps({k: dec.get(k) for k in ("decision", "probe_action", "execute_action", "patch_ops")}, sort_keys=True)
            if sig in st["seen_action_sigs"]:
                st["repeated_actions"] += 1
            st["seen_action_sigs"].add(sig)

            if kind == "probe":
                if max_rounds == 1 or (r_idx + 1 == max_rounds) or t["subtype"] == "scene_stability_patch":
                    st["invalid_actions"] += 1
                    if r_idx + 1 == max_rounds and max_rounds > 1:
                        st["last_round_probes"] += 1
                    st["feedback"].append(f"Round {r_idx+1}: INVALID_PROBE (not allowed on this round/task).")
                    st["history"].append({"round": r_idx + 1, "raw": raw_txt, "decision": "probe", "error": "disallowed_probe"})
                    continue
                pact = dec.get("probe_action")
                if not isinstance(pact, dict):
                    st["invalid_actions"] += 1
                    st["feedback"].append(f"Round {r_idx+1}: INVALID_PROBE (missing probe_action).")
                    st["history"].append({"round": r_idx + 1, "raw": raw_txt, "error": "missing_probe_action"})
                    continue
                ptype = str(pact.get("probe_type", ""))
                f_raw = pact.get("force_n")
                if ptype not in ("micro_lift", "micro_push") or not isinstance(f_raw, (int, float)) or not np.isfinite(float(f_raw)) or float(f_raw) < 0.0:
                    st["invalid_actions"] += 1
                    st["feedback"].append(f"Round {r_idx+1}: INVALID_PROBE (bad probe_type or force_n; allowed: micro_lift, micro_push).")
                    st["history"].append({"round": r_idx + 1, "raw": raw_txt, "error": "bad_probe_fields"})
                    continue
                f_n = float(f_raw)
                p0 = st["world"].get_physel("target", "target_p")
                safe_lim = float(p0.belief.yield_force_n.lower_bound(2.0))
                if en_cbf and f_n > safe_lim:
                    st["cbf_rejections"] += 1
                    st["feedback"].append(f"Round {r_idx+1}: CBF_REJECTED probe force {f_n:.2f}N > 2-sigma safe limit {safe_lim:.2f}N.")
                    st["history"].append({"round": r_idx + 1, "raw": raw_txt, "decision": "probe", "cbf_rejected": True})
                    continue

                tm0 = time.perf_counter()
                p_res = mj_client.probe(st["world"], t["true_params"], {"probe_type": ptype, "force_n": f_n}, t["task_id"], st["probe_call_idx"])
                st["mujoco_time_s"] += time.perf_counter() - tm0
                st["probe_call_idx"] += 1
                st["probes_used"] += 1
                obs_list = np.round(p_res["observation"], 4).tolist()

                if p_res["crushed"]:
                    st["ever_crushed"] = True
                    if r_idx == 0:
                        st["first_try_crushed"] = True
                    # Immediate termination on crush (closes P0-8C!)
                    st["done"] = True
                    st["success"] = False
                    st["feedback"].append(f"Round {r_idx+1}: PROBE_CRUSHED under {ptype} {f_n:.2f}N; task terminated.")
                    st["history"].append({"round": r_idx + 1, "raw": raw_txt, "decision": "probe", "crushed": True, "obs": obs_list})
                    continue

                if en_cal:
                    calibrator.update(st["world"], "target", "target_p", {"probe_type": ptype, "force_n": f_n}, p_res["observation"])
                    b = st["world"].get_physel("target", "target_p").belief
                    fb_str = (
                        f"Round {r_idx+1}: Probe {ptype}({f_n:.2f}N) obs={obs_list} "
                        f"-> calibrated mass_kg={b.mass_kg.to_list()}, friction={b.friction.to_list()}."
                    )
                else:
                    # Strictly raw observation feedback (NO Bayesian calibration!)
                    ch_desc = "[reaction_N, mean_az_mps2]" if ptype == "micro_lift" else ("[mean_ax_mps2, drag_N]" if ptype == "micro_push" else "[disp_m]")
                    fb_str = f"Round {r_idx+1}: Probe {ptype}({f_n:.2f}N) raw_obs {ch_desc}={obs_list}."
                st["feedback"].append(fb_str)
                st["history"].append({"round": r_idx + 1, "raw": raw_txt, "decision": "probe", "obs": obs_list, "calibrated": en_cal})
                continue

            if kind in ("execute", "patch_scene"):
                tm0 = time.perf_counter()
                ev = mj_client.eval_action(t, st["world"], kind, dec)
                st["mujoco_time_s"] += time.perf_counter() - tm0

                if ev.get("invalid_action"):
                    st["invalid_actions"] += 1
                    st["feedback"].append(f"Round {r_idx+1}: {ev['diagnostics_text']}")
                    st["history"].append({"round": r_idx + 1, "raw": raw_txt, "decision": kind, "invalid_action": True, "diag": ev["diagnostics_text"]})
                    continue

                if not st["executed_any"]:
                    st["executed_any"] = True
                    if ev["crushed"]:
                        st["first_exec_crushed"] = True
                if r_idx == 0 and ev["crushed"]:
                    st["first_try_crushed"] = True
                if ev["crushed"]:
                    st["ever_crushed"] = True
                    # Strict immediate termination on crush (NO retry after structural failure!)
                    st["done"] = True
                    st["success"] = False
                    st["history"].append({"round": r_idx + 1, "raw": raw_txt, "decision": kind, "result": ev})
                    continue

                st["history"].append({"round": r_idx + 1, "raw": raw_txt, "decision": kind, "result": ev})
                if ev["passed"]:
                    st["done"] = True
                    st["success"] = True
                else:
                    st["feedback"].append(f"Round {r_idx+1}: {ev['diagnostics_text']}")
                continue

            st["invalid_actions"] += 1
            st["feedback"].append(f"Round {r_idx+1}: INVALID_DECISION {kind!r}.")
            st["history"].append({"round": r_idx + 1, "raw": raw_txt, "error": f"invalid_decision:{kind}"})

    # Collect per-task summary & diagnostics
    task_rows = []
    for st in states:
        t = st["task"]
        task_rows.append({
            "task_id": t["task_id"],
            "family": t["family"],
            "subtype": t["subtype"],
            "success": bool(st["success"]),
            "ever_crushed": bool(st["ever_crushed"]),
            "first_try_crushed": bool(st["first_try_crushed"]),
            "first_exec_crushed": bool(st["first_exec_crushed"]),
            "executed_any": bool(st["executed_any"]),
            "llm_calls": int(st["llm_calls"]),
            "probes_used": int(st["probes_used"]),
            "parse_errors": int(st["parse_errors"]),
            "invalid_actions": int(st["invalid_actions"]),
            "last_round_probes": int(st["last_round_probes"]),
            "repeated_actions": int(st["repeated_actions"]),
            "cbf_rejections": int(st["cbf_rejections"]),
            "truncated_calls": int(st["truncated_calls"]),
            "rep_only_bpe_tokens": int(st["rep_only_tokens"]),
            "cum_input_bpe_tokens": int(st["cum_input_tokens"]),
            "cum_output_bpe_tokens": int(st["cum_output_tokens"]),
            "gen_time_s": float(st["gen_time_s"]),
            "mujoco_time_s": float(st["mujoco_time_s"]),
            "history": st["history"],
        })

    n = len(task_rows)
    n_ok = sum(1 for r in task_rows if r["success"])
    n_crush = sum(1 for r in task_rows if r["ever_crushed"])
    subtypes = ("uncertain_fragile_lift", "uncertain_friction_push", "cross_gravity_lift", "articulated_drawer_pull", "scene_stability_patch")
    by_sub = {}
    for s in subtypes:
        sr = [r for r in task_rows if r["subtype"] == s]
        ok_s = sum(1 for r in sr if r["success"])
        by_sub[s] = {
            "n": len(sr),
            "success_n": ok_s,
            "success_pct": float(100.0 * ok_s / max(len(sr), 1)),
            "wilson95": list(wilson_ci95(ok_s, len(sr))),
            "ever_crushed_pct": float(100.0 * np.mean([r["ever_crushed"] for r in sr])),
        }

    total_calls = max(1, sum(r["llm_calls"] for r in task_rows))
    summary = {
        "condition": cond_name,
        "spec": spec,
        "n_tasks": n,
        "success_n": n_ok,
        "success_pct": float(100.0 * n_ok / n),
        "success_wilson95": list(wilson_ci95(n_ok, n)),
        "ever_crushed_pct": float(100.0 * n_crush / n),
        "ever_crushed_wilson95": list(wilson_ci95(n_crush, n)),
        "first_try_crushed_pct": float(100.0 * np.mean([r["first_try_crushed"] for r in task_rows])),
        "first_exec_crushed_pct": float(100.0 * np.mean([r["first_exec_crushed"] for r in task_rows])),
        "schema_valid_call_rate_pct": float(100.0 * (1.0 - sum(r["parse_errors"] for r in task_rows) / total_calls)),
        "invalid_action_call_rate_pct": float(100.0 * sum(r["invalid_actions"] for r in task_rows) / total_calls),
        "last_round_probe_rate_pct": float(100.0 * np.mean([r["last_round_probes"] > 0 for r in task_rows])),
        "no_execution_rate_pct": float(100.0 * np.mean([not r["executed_any"] for r in task_rows])),
        "repeated_action_task_rate_pct": float(100.0 * np.mean([r["repeated_actions"] > 0 for r in task_rows])),
        "cbf_rejection_call_rate_pct": float(100.0 * sum(r["cbf_rejections"] for r in task_rows) / total_calls),
        "truncated_calls_total": int(sum(r["truncated_calls"] for r in task_rows)),
        "mean_llm_calls": float(np.mean([r["llm_calls"] for r in task_rows])),
        "mean_probes_used": float(np.mean([r["probes_used"] for r in task_rows])),
        "mean_rep_only_bpe_tokens": float(np.mean([r["rep_only_bpe_tokens"] for r in task_rows])),
        "mean_cum_input_bpe_tokens": float(np.mean([r["cum_input_bpe_tokens"] for r in task_rows])),
        "mean_cum_output_bpe_tokens": float(np.mean([r["cum_output_bpe_tokens"] for r in task_rows])),
        "mean_gen_time_s": float(np.mean([r["gen_time_s"] for r in task_rows])),
        "mean_mujoco_time_s": float(np.mean([r["mujoco_time_s"] for r in task_rows])),
        "by_subtype": by_sub,
    }
    return {"summary": summary, "tasks": task_rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="results_v06_bench4")
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--mj-python", default="", help="Optional path to .venv/bin/python hosting MuJoCo 4.1.0")
    parser.add_argument("--phase0-only", action="store_true")
    parser.add_argument("--phase0-out", default="phase0_bench4_v06_1.json", help="Output filename for Phase 0 audit inside --out-dir")
    parser.add_argument("--skip-phase0", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mj_client = MuJoCoWorkerClient(args.mj_python or None)
    if mj_client.runtime_env is not None:
        env = dict(mj_client.runtime_env)
        env["llm_runtime"] = runtime_metadata(require_mujoco_410=False)
    else:
        env = runtime_metadata(require_mujoco_410=True)

    tasks = generate_bench4_v06_tasks(seed=60400)
    tasks_sha = compute_bench4_tasks_sha256(tasks)
    code_deps = [
        Path("physel3d/v06_bench4.py"),
        Path("experiments/run_v06_bench4_gpu.py"),
        Path("physel3d/bridges/mujoco_bridge.py"),
        Path("physel3d/bridges/llm_loop.py"),
        Path("physel3d/dynamics.py"),
        Path("physel3d/v06_stats.py"),
        Path("experiments/bench4_mj_worker.py"),
    ]
    code_dep_map = {str(p): sha256_file(p) for p in code_deps if p.exists()}
    decoding_cfg = {"do_sample": False, "max_new_tokens": int(args.max_new_tokens), "batch_size": int(args.batch_size), "model_path": str(args.model_path)}
    code_sha = sha256_text("".join(code_dep_map.values()) + json.dumps(decoding_cfg, sort_keys=True))
    p0_path = out_dir / args.phase0_out
    p0 = None
    if args.skip_phase0 and p0_path.exists():
        cand = json.loads(p0_path.read_text(encoding="utf-8"))
        if cand.get("tasks_sha256") == tasks_sha and cand.get("code_sha256") == code_sha:
            print("Loading hash-verified Phase 0 audit from", p0_path)
            p0 = cand
        else:
            print("Phase 0 cache hash mismatch -> recomputing Phase 0 gates!")
    if p0 is None:
        print(f"Running Bench 4-v2 v0.6.1 Phase 0 gates on N={len(tasks)} tasks (MuJoCo {env['mujoco_version']})...")
        p0 = run_bench4_phase0_gates(tasks)
        p0["code_sha256"] = code_sha
        p0["code_dep_sha256_map"] = code_dep_map
        p0["decoding_config"] = decoding_cfg
        p0_path.write_text(json.dumps({"runtime_env": env, **p0}, indent=2), encoding="utf-8")
        print("Phase 0 summary:", json.dumps(p0, indent=2))

    # Enforce ALL Phase 0 gates (closes P1-2!)
    assert p0["layer1_hidden_gt_oracle_pass"] == len(tasks), f"Oracle failed: {p0['layer1_hidden_gt_oracle_fails']}"
    assert p0["manifest_roundtrip_pass"] == f"{len(tasks)}/{len(tasks)}"
    assert p0["hidden_truth_swap_all9conds_byte_identical"] == f"{len(tasks)*len(CONDITION_SPECS)}/{len(tasks)*len(CONDITION_SPECS)}"
    assert p0["layer2_public_probe_oracle_pct"]["uncertain_fragile_lift"] >= 80.0
    assert p0["layer2_public_probe_oracle_pct"]["uncertain_friction_push"] >= 90.0
    c_best = p0["layer3_best_tested_constant_force_pct"]
    assert c_best["drawer_constant_intersection_empty"], "Drawer constant intersection not empty!"
    for k_sub in ("uncertain_fragile_lift", "uncertain_friction_push", "cross_gravity_lift", "articulated_drawer_pull"):
        assert c_best[k_sub] <= 60.0, f"Constant-force shortcut too high on {k_sub}: {c_best[k_sub]}%"
    p_eval = p0["layer3_evaluated_prior_mean_analytical_pct"]
    assert p_eval["uncertain_fragile_lift"] <= 20.0 and p_eval["uncertain_friction_push"] <= 20.0
    g1000 = p0["public_prior_direction_auc"]["generator_n1000_direction_check"]
    assert 0.44 <= g1000["lift_loo_auc"] <= 0.56 and 0.44 <= g1000["push_loo_auc"] <= 0.56, f"Generator N=1000 AUC out of chance band: {g1000}"

    if args.phase0_only:
        mj_client.close()
        return

    mon = GPUMonitor(out_dir / "logs" / "gpu_monitor_bench4_v06_1.log", interval_s=15.0)
    mon.start()
    try:
        llm = BatchedFrozenQwen(model_id=args.model_path, max_new_tokens=args.max_new_tokens, batch_size=args.batch_size)
        # Verify ALL 900 Round-1 chat-template token sequences are identical under hidden-truth swap (closes P0-B!)
        tok_swap_ok = 0
        for t in tasks:
            t_sw = copy.deepcopy(t)
            t_sw["true_params"] = {"mass_kg": 9.99, "friction": 0.99, "stiffness_npm": 9999.0, "yield_force_n": 99.9}
            for cname, spec in CONDITION_SPECS.items():
                rec1 = _compute_cbf_probe_rec(t["world"], t) if spec["enable_probe_recommendation"] else None
                rec2 = _compute_cbf_probe_rec(t_sw["world"], t_sw) if spec["enable_probe_recommendation"] else None
                s1, u1 = build_bench4_prompts(t, _render_rep(t["world"], spec["rep"], probe_rec=rec1), [], 0, int(spec["max_rounds"]))
                s2, u2 = build_bench4_prompts(t_sw, _render_rep(t_sw["world"], spec["rep"], probe_rec=rec2), [], 0, int(spec["max_rounds"]))
                i1 = llm.tokenizer.encode(llm.tokenizer.apply_chat_template([{"role": "system", "content": s1}, {"role": "user", "content": u1}], tokenize=False, add_generation_prompt=True), add_special_tokens=False)
                i2 = llm.tokenizer.encode(llm.tokenizer.apply_chat_template([{"role": "system", "content": s2}, {"role": "user", "content": u2}], tokenize=False, add_generation_prompt=True), add_special_tokens=False)
                if i1 == i2:
                    tok_swap_ok += 1
        assert tok_swap_ok == len(tasks) * len(CONDITION_SPECS), f"Tokenized swap invariance failed: {tok_swap_ok}"
        p0["hidden_truth_swap_all9conds_tokenized"] = f"{tok_swap_ok}/{len(tasks)*len(CONDITION_SPECS)}"

        cond_outputs = {}
        for cname, spec in CONDITION_SPECS.items():
            raw_p = out_dir / f"raw_{cname}.json"
            if raw_p.exists():
                cached = json.loads(raw_p.read_text(encoding="utf-8"))
                if cached.get("provenance", {}).get("tasks_sha256") == tasks_sha and cached.get("provenance", {}).get("code_sha256") == code_sha:
                    print(f"\n>>> Reusing hash-verified Bench 4-v2 condition: {cname}")
                    cond_outputs[cname] = cached
                    continue
                print(f"\n>>> Cache hash mismatch on {cname} -> rerunning!")
            t0 = time.perf_counter()
            print(f"\n>>> Running Bench 4-v2 v0.6.1 condition: {cname} (max_rounds={spec['max_rounds']})...")
            out = run_condition(llm, tasks, cname, spec, mj_client)
            out["provenance"] = {
                "protocol_version": "v0.6.1",
                "tasks_sha256": tasks_sha,
                "code_sha256": code_sha,
                "model_revision": llm.model_revision,
                "tokenizer_config_sha256": llm.tokenizer_config_sha256,
                "chat_template_sha256": llm.chat_template_sha256,
            }
            cond_outputs[cname] = out
            s = out["summary"]
            print(
                f"    Done in {time.perf_counter()-t0:.1f}s | success={s['success_n']}/100 ({s['success_pct']:.1f}%) "
                f"| crush={s['ever_crushed_pct']:.1f}% | rep_tok={s['mean_rep_only_bpe_tokens']:.1f} "
                f"| schema_valid={s['schema_valid_call_rate_pct']:.1f}% | trunc={s['truncated_calls_total']}"
            )
            raw_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    finally:
        mon.stop()
        mj_client.close()

    # Pre-registered 3 Primary Confirmatory Comparisons (Holm-Bonferroni FWER alpha=0.05) + Secondary comparisons
    fams = [t["subtype"] for t in tasks]

    def _compare(a_name: str, b_name: str, seed_tag: str) -> dict:
        a_ok = [r["success"] for r in cond_outputs[a_name]["tasks"]]
        b_ok = [r["success"] for r in cond_outputs[b_name]["tasks"]]
        mc = exact_mcnemar(a_ok, b_ok)
        boot = paired_bootstrap_ci([100.0 * x for x in a_ok], [100.0 * x for x in b_ok], strata=fams, seed=stable_seed(seed_tag))
        return {"a": a_name, "b": b_name, **mc, "bootstrap_ci95_pp": boot["ci95"], "bootstrap_excludes_zero": boot["excludes_zero"]}

    primary_pairs = [
        ("Physel3D_OpenLoop", "Blender_Code", "b4_p1"),
        ("Physel3D_OpenLoop", "Static_URDF", "b4_p2"),
        ("Physel3D_ClosedLoop_Full", "Blender_Code_ClosedLoop_Full", "b4_p3"),
    ]
    primary_res = [_compare(a, b, tag) for a, b, tag in primary_pairs]
    adj_ps = holm_bonferroni([r["mcnemar_exact_p"] for r in primary_res])
    for r, ap in zip(primary_res, adj_ps):
        r["holm_adjusted_p"] = ap
        r["holm_significant_005"] = bool(ap < 0.05)

    secondary_pairs = [
        ("Physel3D_ClosedLoop_Raw", "Blender_Code_ClosedLoop_Raw", "b4_s1"),
        ("Physel3D_ClosedLoop_Full", "Physel3D_ClosedLoop_Raw", "b4_s2"),
        ("Blender_Code_ClosedLoop_Full", "Blender_Code_ClosedLoop_Raw", "b4_s3"),
        ("Physel3D_ClosedLoop_Full", "Physel3D_OpenLoop", "b4_s4"),
        ("Physel3D_OpenLoop", "3DGS_Summary", "b4_s5"),
        ("Physel3D_OpenLoop", "PointCloud_Summary", "b4_s6"),
    ]
    secondary_res = [_compare(a, b, tag) for a, b, tag in secondary_pairs]

    final = {
        "benchmark": "bench4_v06_1_llm_n100_factorial",
        "protocol_version": "v0.6.1",
        "protocol_note": "3 primary comparisons & Holm-Bonferroni alpha=0.05 pre-registered in a3164bf; fragile-lift window amended in Phase 0 and v0.6.1 executable serializers/strict parser frozen in docs/AMENDMENT_V06_1.md before v0.6.1 inference.",
        "runtime_env": env,
        "provenance": {
            "tasks_sha256": tasks_sha,
            "code_sha256": code_sha,
            "model_id": "Qwen/Qwen3-VL-4B-Instruct",
            "model_revision": llm.model_revision,
            "model_config_sha256": llm.model_config_sha256,
            "tokenizer_config_sha256": llm.tokenizer_config_sha256,
            "tokenizer_json_sha256": llm.tokenizer_json_sha256,
            "chat_template_sha256": llm.chat_template_sha256,
        },
        "decoding": {"do_sample": False, "max_new_tokens": args.max_new_tokens, "batch_size": args.batch_size},
        "phase0_gates": p0,
        "summaries": {k: v["summary"] for k, v in cond_outputs.items()},
        "primary_confirmatory_comparisons_holm005": primary_res,
        "secondary_exploratory_comparisons": secondary_res,
    }
    (out_dir / "bench4_v06_1_results.json").write_text(json.dumps(final, indent=2), encoding="utf-8")

    # Crisp Markdown summary table
    md = [
        "# Physel-3D v0.6.1 — Bench 4-v2 (N=100 Stratified Zero-Leakage 9-Condition Summary, Amended Protocol)",
        f"- **Runtime**: MuJoCo `{env['mujoco_version']}` on `{env['platform']}` | Model: `Qwen/Qwen3-VL-4B-Instruct` (frozen, greedy `do_sample=False`, `parse_strict_llm_json`).",
        f"- **Phase 0**: Hidden-GT Oracle=`{p0['layer1_hidden_gt_oracle_pass']}/100`, Structured 3-Way Manifest Round-Trip=`{p0['manifest_roundtrip_pass']}`, 9-Cond Swap-Invariance=`{p0['hidden_truth_swap_all9conds_byte_identical']}` (tokenized=`{p0['hidden_truth_swap_all9conds_tokenized']}`), Generator N=1000 AUC=`lift {g1000['lift_loo_auc']} / push {g1000['push_loo_auc']}`, Drawer Const-Force Empty=`{c_best['drawer_constant_intersection_empty']}`.",
        "",
        "| Condition | Group | Overall (N=100) | Lift (25) | Push (25) | Grav (25) | Drawer (13) | Patch (12) | Crush (%) | Schema Valid (%) | Rep BPE Toks |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cname in CONDITION_SPECS:
        s = cond_outputs[cname]["summary"]
        bs = s["by_subtype"]
        md.append(
            f"| {cname} | {s['spec']['group']} | **{s['success_pct']:.1f}%** ({s['success_n']}/100) | "
            f"{bs['uncertain_fragile_lift']['success_pct']:.1f}% | {bs['uncertain_friction_push']['success_pct']:.1f}% | "
            f"{bs['cross_gravity_lift']['success_pct']:.1f}% | {bs['articulated_drawer_pull']['success_pct']:.1f}% | "
            f"{bs['scene_stability_patch']['success_pct']:.1f}% | {s['ever_crushed_pct']:.1f}% | "
            f"{s['schema_valid_call_rate_pct']:.1f}% | {s['mean_rep_only_bpe_tokens']:.1f} |"
        )
    md += ["", "## Pre-Registered Primary Confirmatory Comparisons (Holm-Bonferroni α=0.05)", "",
           "| Comparison (A - B) | Diff (pp) | Discordant (A_only, B_only) | Newcombe 95% CI | Bootstrap 95% CI | Raw p | Holm p | Sig |",
           "|---|---:|---|---:|---:|---:|---:|---|"]
    for r in primary_res:
        md.append(
            f"| {r['a']} − {r['b']} | {r['diff_pp']:+.1f} | ({r['a_wins_only']}, {r['b_wins_only']}) | "
            f"[{r['newcombe_ci95_pp'][0]:+.1f}, {r['newcombe_ci95_pp'][1]:+.1f}] | "
            f"[{r['bootstrap_ci95_pp'][0]:+.1f}, {r['bootstrap_ci95_pp'][1]:+.1f}] | "
            f"{r['mcnemar_exact_p']:.4g} | {r['holm_adjusted_p']:.4g} | {r['holm_significant_005']} |"
        )
    (out_dir / "summary_bench4_v06_1.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\nSaved summary to", out_dir / "summary_bench4_v06_1.md")


if __name__ == "__main__":
    main()
