"""Interactive Gradio Web Playground for Nuxel v1.0 (launch via `nuxel playground` or HF Spaces `app.py`)."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
from typing import Any

import numpy as np

from .bridges.mesh_bridge import export_to_mesh
from .bridges.urdf_bridge import compile_to_urdf
from .embodied.tasks import EMBODIED_TASKS, run_embodied_episode
from .sdk import DEMO_SCENES, demo_world, edit_world, format_world, parse, simulate_world


def _world_overview_md(world) -> str:
    rows = [
        "| Body ID | Regime | Nuxels | Hollow CSG | Mass (kg) | Friction μ | Yield (N) |",
        "|---|---|---:|---|---:|---:|---:|",
    ]
    for b in world.bodies:
        solids = [p for p in b.nuxels if p.sign >= 0]
        hol = "Yes (`sign=-1`)" if any(p.sign < 0 for p in b.nuxels) else "No"
        mu = solids[0].belief.friction.mean if solids else 0.0
        yf = min((p.belief.yield_force_n.mean for p in solids), default=0.0)
        rows.append(
            f"| `{b.id}` | `{b.regime}` | {len(b.nuxels)} | {hol} | {b.total_mass_belief().mean:.2f} | {mu:.2f} | {yf:.1f} |"
        )
    toks = format_world(world, codec="full_decimal_anchored")
    n_tok_est = max(1, len(toks.split()))
    g = world.field.gravity_mps2
    header = (
        f"**Gravity**: `({g[0]:.2f}, {g[1]:.2f}, {g[2]:.2f}) m/s²` · "
        f"**Bodies**: `{len(world.bodies)}` · **Primitives**: `{world.primitive_count()}` · "
        f"**Joints**: `{len(world.interactions)}` · **Approx. Tokens**: `{n_tok_est}`\n\n"
    )
    return header + "\n".join(rows)


def build_app():
    """Construct and return the Gradio Blocks application."""
    import gradio as gr

    tmp_root = Path(tempfile.mkdtemp(prefix="nuxel_playground_"))

    def load_scene(scene_name: str):
        # Round-trip through canonical tokens FIRST so dropdown body IDs (`b1`, `b2`, ...) match parsed token IDs (P0-3)!
        toks = format_world(demo_world(scene_name), codec="full_decimal_anchored")
        w = parse(toks, codec="full_decimal_anchored", strict=True)
        dyn_ids = [b.id for b in w.bodies if b.regime != "fixed"]
        target = dyn_ids[0] if dyn_ids else w.bodies[0].id
        solids = [p for p in w.get_body(target).nuxels if p.sign >= 0]
        return (
            toks,
            _world_overview_md(w),
            gr.Dropdown(choices=dyn_ids, value=target),
            abs(float(w.field.gravity_mps2[2])),
            round(float(solids[0].belief.friction.mean), 2) if solids else 0.5,
            round(float(w.get_body(target).total_mass_belief().mean), 2),
            round(float(solids[0].belief.yield_force_n.mean), 1) if solids else 30.0,
        )

    def apply_sliders_and_simulate(
        token_text: str,
        target_body: str,
        g_mag: float,
        friction: float,
        mass: float,
        yield_f: float,
        push_x: float,
    ):
        w = parse(token_text, codec="auto", strict=False)
        valid_ids = {b.id for b in w.bodies}
        if target_body not in valid_ids:
            dyn = [b.id for b in w.bodies if b.regime != "fixed"]
            target_body = dyn[0] if dyn else w.bodies[0].id
        edited = edit_world(
            w,
            body_id=target_body,
            gravity=(0.0, 0.0, -abs(float(g_mag))),
            friction=float(friction),
            mass=float(mass),
            yield_force=float(yield_f),
        )
        new_tokens = format_world(edited, codec="full_decimal_anchored")
        md = _world_overview_md(edited)

        forces = None
        if abs(float(push_x)) > 1e-4:
            forces = {target_body: np.array([float(push_x), 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)}

        # Per-request isolated directory prevents concurrent multi-user file overwrites (P2-4)
        req_dir = Path(tempfile.mkdtemp(dir=str(tmp_root), prefix="req_"))
        vid_path = req_dir / "sim_preview.mp4"
        glb_path = req_dir / "world.glb"
        urdf_path = req_dir / "world.urdf"
        mjcf_path = req_dir / "world.xml"
        export_to_mesh(edited, glb_path)
        urdf_path.write_text(compile_to_urdf(edited), encoding="utf-8")
        mjcf_path.write_text(edited.to_mjcf(), encoding="utf-8")

        try:
            res = simulate_world(edited, duration_s=0.8, applied_forces=forces, video_path=vid_path, width=640, height=480)
            verdict = {
                "passed": res["passed"],
                "rest_stable": res["rest_stable"],
                "max_contact_force_n": round(float(res["max_contact_force_n"]), 2),
                "crush_events": res["crush_events"],
                "tipping_events": res["tipping_events"],
                "diagnostics": res["diagnostics_text"],
            }
            return new_tokens, md, str(vid_path), json.dumps(verdict, indent=2), str(glb_path), str(urdf_path), str(mjcf_path)
        except Exception as exc:
            return new_tokens, md, None, json.dumps({"error": str(exc)}, indent=2), str(glb_path), str(urdf_path), str(mjcf_path)

    def run_franka_live(task: str, method: str, seed: int):
        import cv2
        req_dir = Path(tempfile.mkdtemp(dir=str(tmp_root), prefix="franka_"))
        vid_path = req_dir / f"franka_{task}_{method}_{int(seed)}.mp4"
        res = run_embodied_episode(task, method, seed=int(seed), record_frames=True, width=640, height=480)
        frames = res["frames"]
        h, w = frames[0].shape[:2]
        writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 24.0, (w, h))
        for f in frames:
            writer.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
        writer.release()
        return str(vid_path), json.dumps({"metrics": res["metrics"], "plan": res["plan"]}, indent=2)

    with gr.Blocks(title="Nuxel v1.0 — Language-Native Physical AI World Playground") as demo:
        gr.Markdown(
            "# Nuxel v1.0 Interactive Playground\n"
            "**A Canonical, Language-Native 3D World Representation that Compiles Directly into MuJoCo, URDF, GLB & Blender.**"
        )

        with gr.Tab("1. Edit Nuxel & Live MuJoCo Physics"):
            with gr.Row():
                scene_dd = gr.Dropdown(choices=list(DEMO_SCENES), value="stack", label="Preset World")
                load_btn = gr.Button("Load Preset", variant="secondary")
            with gr.Row():
                with gr.Column(scale=5):
                    tok_box = gr.Code(label="Canonical Nuxel Tokens (`full_decimal_anchored`)", language="shell", lines=14)
                    info_md = gr.Markdown()
                with gr.Column(scale=4):
                    target_dd = gr.Dropdown(label="Target Body to Edit / Probe")
                    g_sl = gr.Slider(0.5, 20.0, value=9.81, step=0.05, label="Gravity |g| (m/s² — Moon 1.62 / Mars 3.72 / Earth 9.81)")
                    mu_sl = gr.Slider(0.05, 1.20, value=0.50, step=0.02, label="Friction μ")
                    m_sl = gr.Slider(0.05, 5.00, value=0.70, step=0.05, label="Mass (kg)")
                    yf_sl = gr.Slider(3.0, 200.0, value=95.0, step=1.0, label="Yield / Crush Threshold (N)")
                    fx_sl = gr.Slider(0.0, 25.0, value=0.0, step=0.5, label="Applied Lateral Push +X (N)")
                    sim_btn = gr.Button("Apply Physics & Run MuJoCo", variant="primary")
            with gr.Row():
                sim_vid = gr.Video(label="Real MuJoCo 4.1.0 Rollout")
                verdict_box = gr.Code(label="Physics Diagnostics", language="json")
            with gr.Row():
                dl_glb = gr.File(label="Export 3D Mesh (.glb)")
                dl_urdf = gr.File(label="Export Robot/Scene (.urdf)")
                dl_mjcf = gr.File(label="Export MuJoCo (.xml)")

            load_btn.click(load_scene, inputs=[scene_dd], outputs=[tok_box, info_md, target_dd, g_sl, mu_sl, m_sl, yf_sl])
            scene_dd.change(load_scene, inputs=[scene_dd], outputs=[tok_box, info_md, target_dd, g_sl, mu_sl, m_sl, yf_sl])
            sim_btn.click(
                apply_sliders_and_simulate,
                inputs=[tok_box, target_dd, g_sl, mu_sl, m_sl, yf_sl, fx_sl],
                outputs=[tok_box, info_md, sim_vid, verdict_box, dl_glb, dl_urdf, dl_mjcf],
            )
            demo.load(load_scene, inputs=[scene_dd], outputs=[tok_box, info_md, target_dd, g_sl, mu_sl, m_sl, yf_sl])

        with gr.Tab("2. 7-DoF Franka Panda Closed-Loop Lab"):
            gr.Markdown("Run live **7-DoF Franka Panda** manipulation comparing Geometry-Only vs Nuxel Physics-Reasoning Closed-Loop.")
            with gr.Row():
                f_task = gr.Dropdown(choices=list(EMBODIED_TASKS), value="anti_collapse_stack", label="Manipulation Task")
                f_method = gr.Dropdown(
                    choices=["nuxel_vlm_noisy", "nuxel_closedloop", "no_rollout", "geometry_only"],
                    value="nuxel_vlm_noisy",
                    label="Controller",
                )
                f_seed = gr.Number(value=0, precision=0, label="Scene Seed (0–29)")
                f_btn = gr.Button("Run 7-DoF Episode", variant="primary")
            with gr.Row():
                f_vid = gr.Video(label="7-DoF Franka Panda Rollout")
                f_json = gr.Code(label="Episode Metrics & Mental Rollout Plan", language="json")
            f_btn.click(run_franka_live, inputs=[f_task, f_method, f_seed], outputs=[f_vid, f_json])

    return demo


def launch_playground(server_name: str = "127.0.0.1", server_port: int = 7860, share: bool = False) -> None:
    app = build_app()
    app.launch(server_name=server_name, server_port=server_port, share=share)
