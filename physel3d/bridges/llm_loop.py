"""LLM-facing PhysIR compiler loop with probing and verifier feedback."""

from __future__ import annotations

import base64
import copy
import json
import re
from abc import ABC, abstractmethod

import numpy as np

from ..dynamics import HierarchicalBayesianCalibrator, SafeActiveProber, step_world
from ..world import PhyselWorld


def parse_llm_json(text: str) -> dict:
    """Parse a JSON object from ordinary, fenced, or think-tagged output."""
    cleaned = re.sub(r"<think>.*?</think>", "", text or "", flags=re.IGNORECASE | re.DOTALL).strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    candidate = fenced.group(1) if fenced else None
    if candidate is None:
        start = cleaned.find("{")
        if start < 0:
            raise ValueError("LLM response contains no JSON object")
        depth = 0
        in_string = False
        escaped = False
        end = None
        for index in range(start, len(cleaned)):
            char = cleaned[index]
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
            elif char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    end = index + 1
                    break
        if end is None:
            raise ValueError("LLM response contains an unbalanced JSON object")
        candidate = cleaned[start:end]
    try:
        value = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid LLM JSON: {exc.msg}") from exc
    if not isinstance(value, dict):
        raise ValueError("LLM JSON must be an object")
    return value


def parse_strict_llm_json(text: str) -> dict:
    """Strict single-JSON-object parser for Bench 4-v2 (v0.6.1-final, closes P1-3 & P2-R2-1).

    Accepts optional LEADING `<think>...</think>` blocks only (never mid-JSON) and an
    optional single markdown code fence ONLY when the entire trimmed output is that single
    JSON object; strictly rejects trailing prose, multiple JSON objects, NaN/Infinity
    constants, and duplicate JSON object keys.
    """
    cleaned = (text or "").lstrip()
    while True:
        m_th = re.match(r"<think>.*?</think>\s*", cleaned, flags=re.IGNORECASE | re.DOTALL)
        if not m_th:
            break
        cleaned = cleaned[m_th.end():]
    cleaned = cleaned.strip()
    if not cleaned:
        raise ValueError("LLM response is empty")
    fence_match = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    candidate = fence_match.group(1).strip() if fence_match else cleaned
    if not (candidate.startswith("{") and candidate.endswith("}")):
        raise ValueError("LLM response must contain strictly one JSON object with no surrounding prose")

    def _reject_const(tok: str):
        raise ValueError(f"disallowed non-standard JSON constant: {tok}")

    def _reject_dups(pairs: list[tuple[str, object]]) -> dict:
        out: dict = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"duplicate JSON key: {k!r}")
            out[k] = v
        return out

    try:
        value = json.loads(candidate, parse_constant=_reject_const, object_pairs_hook=_reject_dups)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid strict LLM JSON: {exc.msg}") from exc
    if not isinstance(value, dict):
        raise ValueError("LLM JSON must be an object")
    return value


class LLMBackend(ABC):
    @abstractmethod
    def complete(self, system_prompt: str, user_prompt: str,
                 image_paths: list[str] | None = None) -> str:
        raise NotImplementedError


class OpenAICompatibleBackend(LLMBackend):
    def __init__(self, base_url: str, model: str, api_key: str = "EMPTY",
                 temperature: float = 0.0, max_tokens: int = 768, timeout: float = 120.0):
        self.base_url = base_url
        self.model = model
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout

    def complete(self, system_prompt: str, user_prompt: str,
                 image_paths: list[str] | None = None) -> str:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError("OpenAI-compatible backends require the optional 'openai' package") from exc
        content = [{"type": "text", "text": user_prompt}]
        for path in image_paths or []:
            with open(path, "rb") as handle:
                encoded = base64.b64encode(handle.read()).decode("ascii")
            content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}})
        client = OpenAI(base_url=self.base_url, api_key=self.api_key, timeout=self.timeout)
        response = client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": system_prompt},
                      {"role": "user", "content": content if image_paths else user_prompt}],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        return response.choices[0].message.content or ""


class ScriptedTestBackend(LLMBackend):
    """Deterministic response source used only by offline state-machine tests."""

    def __init__(self, responses: list[str]):
        self.responses = list(responses)
        self.calls = []

    def complete(self, system_prompt: str, user_prompt: str,
                 image_paths: list[str] | None = None) -> str:
        self.calls.append((system_prompt, user_prompt, image_paths))
        if not self.responses:
            raise RuntimeError("ScriptedTestBackend has no responses left")
        return self.responses.pop(0)


def build_physir_system_prompt(allow_probe: bool = True) -> str:
    probe_clause = (
        "Allowed decisions:\n"
        '1. "probe" (use when physical properties have high uncertainty before acting): '
        '{"reasoning":"...","decision":"probe","probe_action":{"body_id":"target","pid":"target_p",'
        '"probe_type":"micro_lift"|"micro_push"|"micro_squeeze","force_n":<float>}}\n'
        '2. "execute" (apply manipulation force/grip): '
        '{"reasoning":"...","decision":"execute","execute_action":{"body_id":"target",'
        '"force_xyz":[fx,fy,fz],"grip_force_n":<float>,"duration_s":0.4}}\n'
        '3. "patch_scene" (repair pose/stability): '
        '{"reasoning":"...","decision":"patch_scene","patch_ops":[{"op":"set_pose","body_id":"target",'
        '"pid":"target_p","pos":[x,y,z],"quat":[w,x,y,z]}]}\n'
        if allow_probe
        else
        "Single-shot open-loop mode (do NOT choose probe; respond directly with execute or patch_scene):\n"
        '1. "execute": {"reasoning":"...","decision":"execute","execute_action":{"body_id":"target",'
        '"force_xyz":[fx,fy,fz],"grip_force_n":<float>,"duration_s":0.4}}\n'
        '2. "patch_scene": {"reasoning":"...","decision":"patch_scene","patch_ops":[{"op":"set_pose",'
        '"body_id":"target","pid":"target_p","pos":[x,y,z],"quat":[w,x,y,z]}]}\n'
    )
    return (
        "You are a robotic physics reasoning controller. Respond with one strict JSON object only. "
        "Include reasoning and decision. Never use markdown outside the JSON object.\n"
        + probe_clause
    )


def build_physir_user_prompt(task_instruction: str, representation_text: str,
                             feedback_history: list[str]) -> str:
    feedback = "\n".join(feedback_history) if feedback_history else "(none)"
    return (f"Task instruction:\n{task_instruction}\n\nScene representation:\n{representation_text}\n\n"
            f"Verifier and compiler feedback:\n{feedback}\n\nReturn the required strict JSON object.")


class PhysicsCompilerLoop:
    def __init__(self, backend: LLMBackend, calibrator: HierarchicalBayesianCalibrator | None = None,
                 prober: SafeActiveProber | None = None, verifier=None, max_rounds: int = 4,
                 use_compiler_feedback: bool = True, use_cbf_guard: bool = True):
        self.backend = backend
        self.calibrator = calibrator or HierarchicalBayesianCalibrator()
        self.prober = prober or SafeActiveProber()
        self.verifier = verifier
        self.max_rounds = max(1, int(max_rounds))
        self.use_compiler_feedback = use_compiler_feedback
        self.use_cbf_guard = use_cbf_guard

    def run(self, world: PhyselWorld, task_instruction: str, env_probe_fn=None,
            eval_execute_fn=None, representation_fn=None,
            image_paths: list[str] | None = None) -> dict:
        current_world = world
        feedback_history, history = [], []
        probes_used = compiler_repairs = parse_errors = llm_calls = 0
        crushed = False
        first_try_crushed = False
        allow_probe = self.max_rounds > 1
        sys_prompt = build_physir_system_prompt(allow_probe=allow_probe)
        for round_index in range(self.max_rounds):
            if representation_fn is None:
                current_world.compute_diagnostics()
                if self.use_cbf_guard and current_world.diagnostics.get("high_uncertainty_vars"):
                    recs = []
                    for b_obj in current_world.bodies:
                        if b_obj.regime == "fixed" or not b_obj.physels:
                            continue
                        if self.prober.needs_probing(current_world, b_obj.id, uncertainty_thresh=0.25):
                            try:
                                sel = self.prober.select_safe_probe(current_world, b_obj.id)
                                solids = [p for p in b_obj.physels if p.sign >= 0]
                                p0 = solids[0] if solids else b_obj.physels[0]
                                if sel.get("abstained") or sel.get("probe_action") is None:
                                    recs.append({
                                        "body_id": b_obj.id,
                                        "pid": p0.pid,
                                        "abstained": True,
                                        "reason": sel.get("reason", "safe_limit_zero"),
                                        "cbf_safe_limit_n": round(float(sel.get("safe_limit_n", 0.0)), 4),
                                    })
                                else:
                                    recs.append({
                                        "body_id": b_obj.id,
                                        "pid": p0.pid,
                                        **sel["probe_action"],
                                        "cbf_safe_limit_n": round(float(sel.get("safe_limit_n", p0.belief.yield_force_n.lower_bound(2.0))), 3),
                                        "expected_info_gain_nats": round(float(sel["expected_info_gain_nats"]), 3),
                                    })
                            except RuntimeError:
                                pass
                    if recs:
                        current_world.diagnostics["cbf_safe_probe_recommendation"] = recs[0]
                representation = current_world.to_physir("yaml", include_diagnostics=True)
            else:
                representation = representation_fn(current_world)
            prompt = build_physir_user_prompt(task_instruction, representation, feedback_history)
            try:
                llm_calls += 1
                raw_text = self.backend.complete(sys_prompt, prompt, image_paths)
                decision = parse_llm_json(raw_text)
            except ValueError as exc:
                parse_errors += 1
                history.append({"round": round_index + 1, "error": str(exc)})
                if self.use_compiler_feedback and round_index + 1 < self.max_rounds:
                    feedback_history.append(f"JSON parse error: {exc}")
                    continue
                break
            kind = decision.get("decision")
            if kind == "probe":
                action = dict(decision.get("probe_action") or {})
                try:
                    body_id = action.get("body_id")
                    body = current_world.get_body(body_id) if body_id else current_world.bodies[-1]
                    pid = action.get("pid") or body.physels[0].pid
                    physel = current_world.get_physel(body.id, pid)
                    force_n = float(action.get("force_n", 0.0))
                    probe_type = str(action.get("probe_type", "micro_lift"))
                    if probe_type not in {"micro_lift", "micro_push", "micro_squeeze"}:
                        raise ValueError(f"unsupported probe_type {probe_type!r}")
                    action["body_id"] = body.id
                    action["pid"] = pid
                    action["probe_type"] = probe_type
                    action["force_n"] = force_n
                except (ValueError, KeyError, TypeError) as exc:
                    parse_errors += 1
                    warning = f"invalid probe_action: {exc}"
                    feedback_history.append(warning)
                    history.append({"round": round_index + 1, "decision": "probe", "warning": warning})
                    continue
                limit = physel.belief.yield_force_n.lower_bound(2.0)
                if self.use_cbf_guard and force_n > limit:
                    warning = f"probe rejected by CBF safety guard: force {force_n:.3g} N exceeds 2-sigma safe limit {limit:.3g} N"
                    feedback_history.append(warning)
                    history.append({"round": round_index + 1, "decision": "probe", "warning": warning})
                    continue
                if env_probe_fn is None:
                    raise RuntimeError("probe decision requires env_probe_fn")
                observation = env_probe_fn(action)
                if isinstance(observation, dict) and observation.get("crushed"):
                    crushed = True
                    if round_index == 0:
                        first_try_crushed = True
                obs_vec = observation.get("observation", observation) if isinstance(observation, dict) else observation
                calibration = self.calibrator.update(current_world, body.id, pid, action, obs_vec)
                probes_used += 1
                current_world.compute_diagnostics()
                b = physel.belief
                feedback_history.append(
                    f"Probe {probe_type} ({force_n:.2f}N) observed {np.round(obs_vec, 4).tolist()}; "
                    f"calibrated belief -> mass_kg={b.mass_kg.to_list()}, friction={b.friction.to_list()}, "
                    f"stiffness_npm={b.stiffness_npm.to_list()}, yield_force_n={b.yield_force_n.to_list()}"
                )
                history.append({"round": round_index + 1, "decision": "probe",
                                "probe_action": action, "observation": np.asarray(obs_vec).tolist(),
                                "calibration": calibration})
                continue
            if kind == "patch_scene":
                patch_ops = decision.get("patch_ops") or []
                candidate_world = copy.deepcopy(current_world)
                try:
                    candidate_world.apply_patch(patch_ops)
                except (ValueError, KeyError, TypeError, AttributeError) as exc:
                    parse_errors += 1
                    msg = f"invalid patch_ops: {exc}"
                    history.append({"round": round_index + 1, "decision": kind, "error": msg})
                    if self.use_compiler_feedback and round_index + 1 < self.max_rounds:
                        feedback_history.append(msg)
                        compiler_repairs += 1
                    continue
                if eval_execute_fn:
                    result = eval_execute_fn(candidate_world, {"patch_ops": patch_ops})
                elif self.verifier:
                    result = self.verifier.verify_rollout(candidate_world)
                else:
                    result = {"passed": True}
                step_crushed = bool(result.get("crushed", result.get("crush_events")))
                if round_index == 0 and step_crushed:
                    first_try_crushed = True
                crushed = crushed or step_crushed
                # Strict transactional commit: NEVER mutate current_world on rejected or failed patches
                if result.get("passed", False):
                    current_world = candidate_world
                history.append({"round": round_index + 1, "decision": kind, "patch_ops": patch_ops, "result": result})
                if result.get("passed", False):
                    return self._result(True, crushed, llm_calls, probes_used,
                                        compiler_repairs, parse_errors, current_world, history, first_try_crushed)
                if self.use_compiler_feedback and round_index + 1 < self.max_rounds:
                    feedback_history.append(result.get("diagnostics_text", str(result)))
                    compiler_repairs += 1
                continue
            if kind == "execute":
                action = decision.get("execute_action") or {}
                if eval_execute_fn:
                    result = eval_execute_fn(current_world, action)
                elif self.verifier:
                    result = self.verifier.verify_rollout(current_world, applied_forces=action.get("applied_forces"))
                else:
                    current_world, telemetry = step_world(current_world, actions=action.get("actions"))
                    result = {"passed": not telemetry["crush_events"], "crushed": bool(telemetry["crush_events"]),
                              "diagnostics_text": str(telemetry), **telemetry}
                step_crushed = bool(result.get("crushed", result.get("crush_events")))
                if round_index == 0 and step_crushed:
                    first_try_crushed = True
                crushed = crushed or step_crushed
                history.append({"round": round_index + 1, "decision": kind, "execute_action": action,
                                "result": result})
                if result.get("passed", False):
                    return self._result(True, crushed, llm_calls, probes_used,
                                        compiler_repairs, parse_errors, current_world, history, first_try_crushed)
                if self.use_compiler_feedback and round_index + 1 < self.max_rounds:
                    feedback_history.append(result.get("diagnostics_text", str(result)))
                    compiler_repairs += 1
                continue
            error = f"invalid decision {kind!r}"
            parse_errors += 1
            history.append({"round": round_index + 1, "error": error})
            feedback_history.append(error)
        return self._result(False, crushed, llm_calls, probes_used,
                            compiler_repairs, parse_errors, current_world, history, first_try_crushed)

    @staticmethod
    def _result(success, crushed, rounds_used, probes_used, compiler_repairs,
                parse_errors, final_world, history, first_try_crushed=False):
        return {"success": bool(success), "crushed": bool(crushed),
                "ever_crushed": bool(crushed),
                "first_try_crushed": bool(first_try_crushed),
                "rounds_used": int(rounds_used),
                "llm_calls": int(rounds_used),
                "probes_used": int(probes_used), "compiler_repairs": int(compiler_repairs),
                "parse_errors": int(parse_errors), "final_world": final_world, "history": history}
