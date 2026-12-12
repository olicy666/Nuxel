"""LLM-facing PhysIR compiler loop with probing and verifier feedback."""

from __future__ import annotations

import base64
import json
import re
from abc import ABC, abstractmethod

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


def build_physir_system_prompt() -> str:
    return (
        "You are a PhysIR physics compiler. Respond with one strict JSON object only. "
        "Include reasoning and decision. decision must be probe, execute, or patch_scene. "
        "For probe include probe_action, for execute include execute_action, and for "
        "patch_scene include patch_ops. Never use markdown outside the JSON object."
    )


def build_physir_user_prompt(task_instruction: str, representation_text: str,
                             feedback_history: list[str]) -> str:
    feedback = "\n".join(feedback_history) if feedback_history else "(none)"
    return (f"Task instruction:\n{task_instruction}\n\nPhysIR representation:\n{representation_text}\n\n"
            f"Verifier and compiler feedback:\n{feedback}\n\nReturn the required JSON decision.")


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
        probes_used = compiler_repairs = parse_errors = 0
        crushed = False
        for round_index in range(self.max_rounds):
            representation = (representation_fn(current_world) if representation_fn else
                              current_world.to_physir("yaml", include_diagnostics=True))
            prompt = build_physir_user_prompt(task_instruction, representation, feedback_history)
            try:
                decision = parse_llm_json(self.backend.complete(build_physir_system_prompt(), prompt, image_paths))
            except ValueError as exc:
                parse_errors += 1
                if self.use_compiler_feedback and round_index + 1 < self.max_rounds:
                    feedback_history.append(f"JSON parse error: {exc}")
                    continue
                history.append({"round": round_index + 1, "error": str(exc)})
                break
            kind = decision.get("decision")
            if kind == "probe":
                action = dict(decision.get("probe_action") or {})
                body_id = action.get("body_id")
                body = current_world.get_body(body_id) if body_id else current_world.bodies[0]
                pid = action.get("pid") or body.physels[0].pid
                physel = current_world.get_physel(body.id, pid)
                limit = physel.belief.yield_force_n.lower_bound(2.0)
                if self.use_cbf_guard and float(action.get("force_n", 0.0)) > limit:
                    warning = f"probe rejected by safety guard: force exceeds {limit:.6g} N"
                    feedback_history.append(warning)
                    history.append({"round": round_index + 1, "decision": "probe", "warning": warning})
                    continue
                if env_probe_fn is None:
                    raise RuntimeError("probe decision requires env_probe_fn")
                observation = env_probe_fn(action)
                calibration = self.calibrator.update(current_world, body.id, pid, action,
                                                     observation.get("observation", observation)
                                                     if isinstance(observation, dict) else observation)
                probes_used += 1
                current_world.compute_diagnostics()
                history.append({"round": round_index + 1, "decision": "probe",
                                "probe_action": action, "observation": observation,
                                "calibration": calibration})
                continue
            if kind == "patch_scene":
                patch_ops = decision.get("patch_ops") or []
                current_world.apply_patch(patch_ops)
                result = self.verifier.verify_rollout(current_world) if self.verifier else {"passed": True}
                history.append({"round": round_index + 1, "decision": kind, "result": result})
                if result.get("passed", False):
                    return self._result(True, crushed, round_index + 1, probes_used,
                                        compiler_repairs, parse_errors, current_world, history)
                if self.use_compiler_feedback:
                    feedback_history.append(result.get("diagnostics_text", str(result)))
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
                crushed = bool(result.get("crushed", result.get("crush_events")))
                history.append({"round": round_index + 1, "decision": kind, "execute_action": action,
                                "result": result})
                if result.get("passed", False):
                    return self._result(True, crushed, round_index + 1, probes_used,
                                        compiler_repairs, parse_errors, current_world, history)
                if self.use_compiler_feedback and round_index + 1 < self.max_rounds:
                    feedback_history.append(result.get("diagnostics_text", str(result)))
                    compiler_repairs += 1
                continue
            error = f"invalid decision {kind!r}"
            parse_errors += 1
            feedback_history.append(error)
        return self._result(False, crushed, min(self.max_rounds, len(history)), probes_used,
                            compiler_repairs, parse_errors, current_world, history)

    @staticmethod
    def _result(success, crushed, rounds_used, probes_used, compiler_repairs,
                parse_errors, final_world, history):
        return {"success": bool(success), "crushed": bool(crushed), "rounds_used": int(rounds_used),
                "probes_used": int(probes_used), "compiler_repairs": int(compiler_repairs),
                "parse_errors": int(parse_errors), "final_world": final_world, "history": history}
