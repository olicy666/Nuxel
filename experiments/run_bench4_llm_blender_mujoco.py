"""Benchmark 4: Blender, MuJoCo, visual skins, and frozen LLM compiler loops."""

from __future__ import annotations

import argparse
import copy
import json
import socket
from pathlib import Path

import numpy as np

from physel3d.baselines.representations import (
    BlenderCodeRep,
    Gaussian3DRep,
    PointCloudRep,
    StaticURDFRep,
    TwoDSceneSummaryRep,
)
from physel3d.baselines.scenes import make_bench4_llm_tasks
from physel3d.bridges.blender_bridge import render_with_bpy
from physel3d.bridges.llm_loop import OpenAICompatibleBackend, PhysicsCompilerLoop
from physel3d.bridges.mujoco_bridge import MuJoCoVerifier
from physel3d.bridges.skin_bridge import bind_skin_to_body, transform_skin_world


def _reachable(url: str) -> bool:
    try:
        from urllib.parse import urlparse
        parsed = urlparse(url)
        with socket.create_connection((parsed.hostname, parsed.port or 80), timeout=1.0):
            return True
    except OSError:
        return False


def _render(task: dict, render_dir: Path) -> dict:
    render_dir.mkdir(parents=True, exist_ok=True)
    blender_png = render_dir / f"blender_{task['task_id']}.png"
    blender_blend = render_dir / f"blender_{task['task_id']}.blend"
    mujoco_png = render_dir / f"mujoco_{task['task_id']}.png"
    out: dict = {"blender": None, "mujoco": None, "skin": None}

    world_copy = copy.deepcopy(task["world"])
    try:
        out["blender"] = render_with_bpy(
            world_copy, str(blender_png), str(blender_blend), samples=12, resolution=(320, 240)
        )
    except (ImportError, RuntimeError) as exc:
        out["blender"] = {"status": "unavailable", "error": str(exc)}

    try:
        result = MuJoCoVerifier().verify_rollout(
            copy.deepcopy(task["world"]), duration_s=0.2, render_path=str(mujoco_png), width=320, height=240
        )
        out["mujoco"] = {
            key: result.get(key)
            for key in ("passed", "crush_events", "tipping_events", "render_path", "max_penetration_m")
        }
    except (ImportError, RuntimeError) as exc:
        out["mujoco"] = {"status": "unavailable", "error": str(exc)}

    # Evaluate decoupled visual-skin binding on a deep copy (never mutate task["world"]!)
    skin_world = copy.deepcopy(task["world"])
    body = skin_world.get_body("target")
    skin = bind_skin_to_body(body, n_surfels_per_physel=32)
    before, _ = transform_skin_world(body, skin)
    d_before = body.sdf(before)
    delta = np.array([0.01, -0.02, 0.03], dtype=float)
    body.physels[0].pos = np.asarray(body.physels[0].pos, dtype=float) + delta
    after, _ = transform_skin_world(body, skin)
    d_after = body.sdf(after)
    out["skin"] = {
        "sdf_drift": float(np.max(np.abs(d_after - d_before))),
        "rigid_translation_error": float(np.max(np.abs((after - before) - delta))),
    }
    return out


def _condition_reps(task: dict, render: dict) -> dict[str, tuple[str | None, list[str], bool]]:
    """Return {condition_name: (static_text_or_None_for_dynamic_physir, image_paths, is_closed_loop)}."""
    world = task["world"]
    target = world.get_body("target")
    points, normals = target.physels[0].sample_surface(180, seed=11)
    free = points + normals * 0.03

    png_path = None
    if isinstance(render.get("blender"), dict) and render["blender"].get("output_png"):
        png_path = render["blender"]["output_png"]
    elif isinstance(render.get("mujoco"), dict) and render["mujoco"].get("render_path"):
        png_path = render["mujoco"]["render_path"]

    return {
        "2D_RGB_VLM": (
            TwoDSceneSummaryRep.from_world(world, png_path).to_llm_text(),
            [png_path] if png_path and Path(png_path).exists() else [],
            False,
        ),
        "PointCloud_BBox": (
            PointCloudRep.from_surface(points, normals=None).to_llm_text(),
            [],
            False,
        ),
        "3DGS_Summary": (
            Gaussian3DRep.from_observations(points, normals, n_gaussians=120, floater_ratio=0.0).to_llm_text(),
            [],
            False,
        ),
        "Static_URDF": (
            StaticURDFRep.from_world(world).to_llm_text(),
            [],
            False,
        ),
        "Blender_Code": (
            BlenderCodeRep.from_world(world).to_llm_text(),
            [],
            False,
        ),
        "Physel3D_OpenLoop (w/o Compiler Feedback)": (
            world.to_physir("yaml", include_diagnostics=True),
            [],
            False,
        ),
        "Physel3D_Full (PhysIR + Active Probe + Compiler Loop)": (
            None,  # Dynamically re-serializes updated PhysIR belief & diagnostics on each round
            [],
            True,
        ),
    }


def _mujoco_verifier_or_none():
    try:
        import mujoco  # noqa: F401
        return MuJoCoVerifier()
    except ImportError:
        return None


def run(
    out_dir="results",
    llm_base_url="http://127.0.0.1:8192/v1",
    llm_model="Qwen/Qwen3-VL-4B-Instruct",
    api_key="EMPTY",
    max_rounds=4,
    skip_llm_if_offline=False,
):
    out_path = Path(out_dir)
    render_dir = out_path / "renders"
    out_path.mkdir(parents=True, exist_ok=True)
    tasks = make_bench4_llm_tasks()
    rendered = {task["task_id"]: _render(task, render_dir) for task in tasks}
    offline = not _reachable(llm_base_url)
    backend = (
        None
        if offline and skip_llm_if_offline
        else OpenAICompatibleBackend(llm_base_url, llm_model, api_key, 0.0, 768)
    )
    verifier = _mujoco_verifier_or_none()

    rows = []
    condition_names: list[str] = []
    for task in tasks:
        task_row = {"task_id": task["task_id"], "verification": rendered[task["task_id"]], "conditions": {}}
        reps = _condition_reps(task, rendered[task["task_id"]])
        if not condition_names:
            condition_names = list(reps.keys())
        for name, (text, images, is_closed_loop) in reps.items():
            est_tokens = max(
                1,
                round(
                    len(
                        task["world"].to_physir("yaml", include_diagnostics=True)
                        if text is None
                        else text
                    )
                    / 4
                ),
            )
            if backend is None:
                task_row["conditions"][name] = {
                    "llm_status": "skipped_offline",
                    "estimated_input_tokens": est_tokens,
                }
                continue
            loop = PhysicsCompilerLoop(
                backend,
                verifier=verifier if is_closed_loop else None,
                max_rounds=int(max_rounds) if is_closed_loop else 1,
                use_compiler_feedback=is_closed_loop,
                use_cbf_guard=is_closed_loop,
            )
            rep_fn = None if text is None else (lambda _w, value=text: value)
            try:
                result = loop.run(
                    copy.deepcopy(task["world"]),
                    task["instruction"],
                    env_probe_fn=task["env_probe_fn"],
                    eval_execute_fn=task["eval_execute_fn"],
                    representation_fn=rep_fn,
                    image_paths=images,
                )
                entry = {key: value for key, value in result.items() if key != "final_world"}
                entry["estimated_input_tokens"] = est_tokens
                task_row["conditions"][name] = entry
            except Exception as exc:
                task_row["conditions"][name] = {
                    "llm_status": "error",
                    "error": str(exc),
                    "estimated_input_tokens": est_tokens,
                }
        rows.append(task_row)

    aggregate = {}
    for name in condition_names:
        items = [r["conditions"][name] for r in rows]
        executed = [x for x in items if "success" in x]
        if executed:
            aggregate[name] = {
                "successful_tasks": int(sum(bool(x["success"]) for x in executed)),
                "total_tasks": int(len(executed)),
                "success_rate_pct": float(100.0 * np.mean([bool(x["success"]) for x in executed])),
                "crush_rate_pct": float(100.0 * np.mean([bool(x.get("ever_crushed", x.get("crushed", False))) for x in executed])),
                "ever_crushed_rate_pct": float(100.0 * np.mean([bool(x.get("ever_crushed", x.get("crushed", False))) for x in executed])),
                "first_try_crush_rate_pct": float(
                    100.0 * np.mean([bool(x.get("first_try_crushed", False)) for x in executed])
                ),
                "mean_rounds": float(np.mean([x.get("llm_calls", x.get("rounds_used", 0)) for x in executed])),
                "mean_llm_calls": float(np.mean([x.get("llm_calls", x.get("rounds_used", 0)) for x in executed])),
                "mean_probes": float(np.mean([x.get("probes_used", 0) for x in executed])),
                "mean_compiler_repairs": float(np.mean([x.get("compiler_repairs", 0) for x in executed])),
                "mean_parse_errors": float(np.mean([x.get("parse_errors", 0) for x in executed])),
                "mean_input_tokens_est": float(np.mean([x.get("estimated_input_tokens", 0) for x in executed])),
            }
        else:
            aggregate[name] = {
                "llm_status": "skipped_offline",
                "mean_input_tokens_est": float(np.mean([x.get("estimated_input_tokens", 0) for x in items])),
            }

    result = {
        "benchmark": "bench4_llm_blender_mujoco",
        "llm_status": "skipped_offline" if backend is None else "executed",
        "llm_endpoint": llm_base_url,
        "llm_model": llm_model,
        "tasks": rows,
        "aggregate_mean": aggregate,
    }
    (out_path / "bench4_llm_blender_mujoco.json").write_text(
        json.dumps(result, indent=2, default=str), encoding="utf-8"
    )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--llm-base-url", default="http://127.0.0.1:8192/v1")
    parser.add_argument("--llm-model", default="Qwen/Qwen3-VL-4B-Instruct")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--max-rounds", type=int, default=4)
    parser.add_argument("--skip-llm-if-offline", action="store_true")
    args = parser.parse_args()
    run(args.out_dir, args.llm_base_url, args.llm_model, args.api_key, args.max_rounds, args.skip_llm_if_offline)


if __name__ == "__main__":
    main()
