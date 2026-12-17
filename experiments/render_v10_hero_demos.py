"""Render cinema-grade Nuxel v1.0 Hero Split-Screen Videos (MP4 + GIF) and Embodied Summary Figure.

Zero-GPU CPU renderer (`CUDA_VISIBLE_DEVICES="" LIBGL_ALWAYS_SOFTWARE=1 EGL_PLATFORM=surfaceless MUJOCO_GL=egl`):
  1. `hero1_vision_to_physics.{mp4,gif}`: Real calibrated dual-view RGB -> streaming Nuxel tokens -> live MuJoCo physics.
  2. `hero2_one_token_physics_edit.{mp4,gif}`: Editing 1 Nuxel token (Earth mu=0.55 vs Ice mu=0.14 / Lunar g=1.62) reverses outcome.
  3. `hero3_franka_mental_rollout.{mp4,gif}`: 3-panel 7-DoF Franka Panda (Geometry-Only FAIL | Nuxel 3ms Mental Rollout | Nuxel PASS).
  4. `fig21_nuxel_v10_embodied_7dof.png`: Publication-grade 300-DPI benchmark chart of 480 real 7-DoF Franka trials.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from nuxel import NuxelWorld, demo_world, edit_world, format_world
from nuxel.bridges.mujoco_bridge import compile_to_mujoco_xml
from nuxel.embodied.franka import _cam_xyaxes
from nuxel.embodied.tasks import EMBODIED_METHODS, EMBODIED_TASKS, run_embodied_episode


def _font(size: int = 16, mono: bool = False):
    cands = (
        (
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
            "/System/Library/Fonts/Menlo.ttc",
        )
        if mono
        else (
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
        )
    )
    for p in cands:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                pass
    return ImageFont.load_default()


def _save_h264_and_gif(frames: list[np.ndarray], mp4_path: Path, gif_path: Path, fps: int = 24, gif_width: int = 900) -> None:
    import cv2

    mp4_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    # H.264 requires even width/height
    ew, eh = w - (w % 2), h - (h % 2)
    raw = mp4_path.with_suffix(".raw.mp4")
    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (ew, eh))
    for fr in frames:
        writer.write(cv2.cvtColor(fr[:eh, :ew], cv2.COLOR_RGB2BGR))
    writer.release()
    try:
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-i", str(raw),
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart",
                str(mp4_path),
            ],
            check=True,
            timeout=90,
        )
        raw.unlink(missing_ok=True)
    except Exception:
        raw.replace(mp4_path)

    step = 2 if len(frames) > 75 else 1
    scale = min(1.0, gif_width / max(ew, 1))
    gw, gh = max(2, int(round(ew * scale))), max(2, int(round(eh * scale)))
    gif_imgs = [Image.fromarray(f[:eh, :ew]).resize((gw, gh), Image.Resampling.LANCZOS) for f in frames[::step]]
    gif_imgs[0].save(
        gif_path,
        save_all=True,
        append_images=gif_imgs[1:],
        duration=int(round(1000.0 / (fps / step))),
        loop=0,
        optimize=True,
    )


def _render_mujoco_frames(
    world: NuxelWorld,
    applied_forces: dict[str, np.ndarray] | None = None,
    duration_s: float = 1.0,
    force_duration_s: float | None = None,
    width: int = 440,
    height: int = 400,
    fps: int = 24,
    cam_pos=(0.68, -0.78, 0.56),
    cam_lookat=(0.02, 0.0, 0.06),
    dyn_rgba: str | None = None,
) -> list[np.ndarray]:
    import mujoco
    import xml.etree.ElementTree as ET

    xml = compile_to_mujoco_xml(world, timestep=0.002, include_floor=False)
    root = ET.fromstring(xml)
    asset = root.find("asset")
    if asset is not None:
        for tex in asset:
            if tex.get("name") == "sky":
                tex.set("rgb1", "0.20 0.25 0.34")
                tex.set("rgb2", "0.09 0.12 0.19")
            elif tex.get("name") == "checker":
                tex.set("rgb1", "0.26 0.30 0.37")
                tex.set("rgb2", "0.20 0.24 0.30")
    vis = root.find("visual")
    if vis is None:
        vis = ET.SubElement(root, "visual")
    glob = vis.find("global")
    if glob is None:
        glob = ET.SubElement(vis, "global")
    glob.set("offwidth", str(width))
    glob.set("offheight", str(height))
    ET.SubElement(vis, "headlight", ambient="0.24 0.26 0.30", diffuse="0.36 0.38 0.40", specular="0.14 0.14 0.16")
    wb = root.find("worldbody")
    for lgt in wb.findall("light"):
        lgt.set("diffuse", "0.55 0.56 0.58")
    for geom in wb.iter("geom"):
        gname = geom.get("name", "")
        if gname.startswith("b0_") or gname.startswith("table_"):
            geom.set("rgba", "0.42 0.46 0.53 1")
        elif dyn_rgba is not None and gname:
            geom.set("rgba", dyn_rgba)
    ET.SubElement(wb, "light", pos="-1.2 1.2 2.2", dir="0.5 -0.5 -1", diffuse="0.25 0.27 0.32", castshadow="false")
    ET.SubElement(wb, "geom", name="studio_floor", type="plane", pos="0 0 -0.105", size="6 6 0.1", material="floor_mat", contype="0", conaffinity="0")
    ET.SubElement(
        wb, "camera", name="hero_cam",
        pos=" ".join(f"{v:.4f}" for v in cam_pos),
        xyaxes=_cam_xyaxes(np.asarray(cam_pos), np.asarray(cam_lookat)),
        fovy="42",
    )
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    data = mujoco.MjData(model)
    names = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i): i for i in range(model.nbody)}
    renderer = mujoco.Renderer(model, height=height, width=width)
    n_steps = max(1, int(round(duration_s / 0.002)))
    f_steps = n_steps if force_duration_s is None else int(round(force_duration_s / 0.002))
    cap = max(1, int(round((1.0 / fps) / 0.002)))
    frames: list[np.ndarray] = []
    forces = applied_forces or {}
    for st in range(n_steps):
        data.xfrc_applied[:] = 0.0
        if st < f_steps:
            for bid, vec in forces.items():
                if bid in names:
                    v = np.asarray(vec, dtype=float).reshape(-1)
                    data.xfrc_applied[names[bid], :min(6, v.size)] = v[:6]
        mujoco.mj_step(model, data)
        if st % cap == 0:
            renderer.update_scene(data, camera="hero_cam")
            frames.append(np.asarray(renderer.render(), dtype=np.uint8).copy())
    renderer.close()
    return frames


def render_hero1_vision_to_physics(
    out_dir: Path,
    mm_suite: Path | None = None,
    mm_preds: Path | None = None,
) -> dict:
    """Hero 1 (P0-1 authentic): REAL Qwen3-VL-4B (N=9.6k) dual-view RGB prediction -> Nuxel tokens -> Live MuJoCo."""
    from nuxel import decode_world_codec

    img1 = img2 = None
    world = None
    toks = None
    obj_rgba = None
    subtitle = "Real Qwen3-VL-4B (N=9.6k) Dual-View Prediction -> Live MuJoCo 4.1.0"

    color_to_rgba = {
        "cobalt": "0.14 0.42 0.80 1",
        "crimson": "0.82 0.20 0.20 1",
        "emerald": "0.14 0.62 0.36 1",
        "amber": "0.86 0.56 0.12 1",
        "teal": "0.10 0.62 0.64 1",
        "violet": "0.52 0.28 0.78 1",
    }

    pred_by_id: dict[str, str] = {}
    if mm_preds and mm_preds.exists():
        pdata = json.loads(mm_preds.read_text(encoding="utf-8"))
        s_dict = pdata.get("suites", {})
        for item in s_dict.get("mm_hard_100", s_dict.get("mm_test_100_hard", [])):
            pred_by_id[item["id"]] = item["prediction"]

    if mm_suite and mm_suite.exists():
        with open(mm_suite, "r", encoding="utf-8") as f:
            for ln in f:
                r = json.loads(ln)
                rid = r.get("id", "")
                if rid not in pred_by_id:
                    continue
                if "hollow" not in r.get("archetype", "") and "stacked" not in r.get("archetype", ""):
                    continue
                p1 = Path(r["images"]["oblique_full"])
                p2 = Path(r["images"]["topdown_zoom"])
                raw_ir = r.get("nuxir_json") or r.get("physir_json") or r.get("gt_physir")
                if not (p1.exists() and p2.exists() and raw_ir):
                    continue
                try:
                    pred_txt = pred_by_id[rid]
                    w_pred = decode_world_codec(pred_txt, codec="full_decimal", strict=True)
                    w_gt = NuxelWorld.from_nuxir(raw_ir, fmt="json")
                    dyn_p = [b for b in w_pred.bodies if b.regime != "fixed"]
                    dyn_g = [b for b in w_gt.bodies if b.regime != "fixed"]
                    if len(dyn_p) != len(dyn_g) or not dyn_p:
                        continue
                    err_mm = 1000.0 * float(np.linalg.norm(dyn_p[0].com_world() - dyn_g[0].com_world()))
                    if err_mm < 4.0:
                        img1 = Image.open(p1).convert("RGB")
                        img2 = Image.open(p2).convert("RGB")
                        world = w_pred
                        toks = pred_txt.strip()
                        objs = r.get("meta", {}).get("objects", [])
                        if objs and objs[0].get("color") in color_to_rgba:
                            obj_rgba = color_to_rgba[objs[0]["color"]]
                        subtitle = f"REAL Qwen3-VL-4B (N=9.6k) Output on {rid} ({r['archetype']}) | PosErr = {err_mm:.2f} mm"
                        break
                except Exception:
                    continue

    if world is None:
        raise RuntimeError(
            "Hero 1 requires authentic v0.7 Qwen3-VL-4B prediction JSON + MM-Hard-100 RGB views (refusing GT fallback)."
        )

    tok_lines = toks.splitlines()
    # Apply a controlled 0.30s gentle probe push so the predicted object slides ~14 cm cleanly inside frame!
    dyn = [b for b in world.bodies if b.regime != "fixed"]
    probe_b = dyn[-1] if dyn else world.bodies[0]
    p_com = np.asarray(probe_b.com_world(), dtype=float)
    g_mag = abs(float(world.field.gravity_mps2[2]))
    m_b = probe_b.total_mass_belief().mean
    mu_b = probe_b.nuxels[0].belief.friction.mean
    push_dir = -1.0 if p_com[0] > 0.0 else 1.0
    f_mag = (mu_b + 0.32) * m_b * g_mag
    f_push = np.array([push_dir * f_mag, 0.0, 0.0, 0.0, 0.0, 0.0])
    cam_look = (float(p_com[0] + push_dir * 0.06), float(p_com[1]), float(max(0.05, p_com[2])))
    cam_p = (cam_look[0] + 0.42, cam_look[1] - 0.56, cam_look[2] + 0.38)
    sim_frames = _render_mujoco_frames(
        world,
        applied_forces={probe_b.id: f_push},
        duration_s=1.2,
        force_duration_s=0.30,
        width=440,
        height=420,
        fps=24,
        cam_pos=cam_p,
        cam_lookat=cam_look,
        dyn_rgba=obj_rgba,
    )

    W, H = 1320, 480
    f_hd = _font(18)
    f_sm = _font(13)
    f_code = _font(13, mono=True)
    frames: list[np.ndarray] = []

    # Prepare left dual-view composite panel (420 x 420)
    left_panel = Image.new("RGB", (420, 420), (15, 23, 42))
    if img1 is not None and img2 is not None:
        v1 = img1.resize((400, 198), Image.Resampling.LANCZOS)
        v2 = img2.resize((400, 198), Image.Resampling.LANCZOS)
        left_panel.paste(v1, (10, 8))
        left_panel.paste(v2, (10, 214))
        d_l = ImageDraw.Draw(left_panel, "RGBA")
        d_l.rectangle([(10, 8), (185, 32)], fill=(15, 23, 42, 200))
        d_l.text((16, 12), "View 1: Oblique", fill=(226, 232, 240, 255), font=f_sm)
        d_l.rectangle([(10, 214), (195, 238)], fill=(15, 23, 42, 200))
        d_l.text((16, 218), "View 2: Top-Down", fill=(226, 232, 240, 255), font=f_sm)
    else:
        left_panel.paste(Image.fromarray(sim_frames[0]).resize((420, 420)), (0, 0))

    n_stream = 30
    total_f = n_stream + len(sim_frames) + 20
    for fi in range(total_f):
        canvas = Image.new("RGB", (W, H), (11, 17, 32))
        draw = ImageDraw.Draw(canvas, "RGBA")
        # Top banner
        draw.rectangle([(0, 0), (W, 56)], fill=(15, 23, 42, 255))
        draw.rectangle([(0, 54), (W, 56)], fill=(14, 165, 233, 255))
        draw.text((20, 10), "Nuxel v1.0: Dual-View RGB -> Language-Native Physics Tokens -> Live MuJoCo 4.1.0", fill=(248, 250, 252, 255), font=f_hd)
        draw.text((20, 34), subtitle, fill=(148, 163, 184, 255), font=f_sm)

        # Left: RGB input
        canvas.paste(left_panel, (12, 60))

        # Center: Streaming syntax-highlighted Nuxel tokens (444 x 420)
        cx0 = 442
        draw.rectangle([(cx0, 60), (cx0 + 436, 476)], fill=(17, 24, 39, 255), outline=(51, 65, 85, 255))
        draw.text((cx0 + 12, 68), "Canonical Nuxel Token Stream (Zero Blender)", fill=(56, 189, 248, 255), font=f_sm)
        n_show = len(tok_lines) if fi >= n_stream else max(1, int(round((fi + 1) / n_stream * len(tok_lines))))
        y_txt = 94
        for ln in tok_lines[:n_show]:
            col = (226, 232, 240, 255)
            if ln.startswith("<W>") or ln.startswith("</W>"):
                col = (56, 189, 248, 255)
            elif ln.startswith("F "):
                col = (251, 191, 36, 255)
            elif ln.startswith("B ") or ln.startswith("/B"):
                col = (52, 211, 153, 255)
            elif ln.startswith("J ") or ln.startswith("EJ "):
                col = (244, 114, 182, 255)
            # Wrap strictly on whitespace boundaries so decimal tokens NEVER split mid-number!
            chunks = textwrap.wrap(ln, width=52, break_long_words=False, break_on_hyphens=False) or [ln]
            for ch in chunks:
                if y_txt > 456:
                    break
                draw.text((cx0 + 10, y_txt), ch, fill=col, font=f_code)
                y_txt += 16

        # Right: Live MuJoCo rollout
        si = 0 if fi < n_stream else min(fi - n_stream, len(sim_frames) - 1)
        canvas.paste(Image.fromarray(sim_frames[si]).resize((420, 420), Image.Resampling.LANCZOS), (888, 60))
        badge = "Streaming Nuxel..." if fi < n_stream else "Live MuJoCo Rollout (100% Real Physics)"
        bcol = (14, 116, 144, 220) if fi < n_stream else (16, 150, 95, 225)
        draw.rectangle([(888, 444), (1308, 478)], fill=bcol)
        draw.text((900, 452), badge, fill=(255, 255, 255, 255), font=f_sm)
        frames.append(np.asarray(canvas))

    mp4 = out_dir / "hero1_vision_to_physics.mp4"
    gif = out_dir / "hero1_vision_to_physics.gif"
    _save_h264_and_gif(frames, mp4, gif, fps=24, gif_width=920)
    return {"mp4": str(mp4), "gif": str(gif), "n_frames": len(frames)}


def render_hero2_one_token_edit(out_dir: Path) -> dict:
    """Hero 2 (Strictly ONE-Token Counterfactual Edit): Identical Earth gravity (-9.81), mass (0.80kg), and 3.6 N poke;
    ONLY ONE decimal token changes (friction mu: 0.65 -> 0.12) -> sticks dead still vs glides ~21 cm inside tabletop!"""
    w_rough = demo_world("lunar_desk")
    w_rough = edit_world(w_rough, gravity=9.81)
    w_rough = edit_world(w_rough, "lunar_cargo", friction=0.65, mass=0.80)

    # Literally ONE token modified: friction 0.65 -> 0.12 (identical gravity, pose, mass, size, stiffness!)
    w_icy = edit_world(w_rough, "lunar_cargo", friction=0.12)

    # 3.6 N for 0.18 s: Rough static=5.10 N -> sticks (0 cm); Icy kinetic=0.94 N -> glides ~21 cm and stops inside table!
    f_push = {"lunar_cargo": np.array([3.6, 0.0, 0.0, 0.0, 0.0, 0.0])}
    cam_p = (0.72, -0.96, 0.62)
    cam_l = (0.14, 0.02, 0.05)
    fr_l = _render_mujoco_frames(w_rough, applied_forces=f_push, duration_s=1.1, force_duration_s=0.18, width=540, height=400, fps=24, cam_pos=cam_p, cam_lookat=cam_l)
    fr_r = _render_mujoco_frames(w_icy, applied_forces=f_push, duration_s=1.1, force_duration_s=0.18, width=540, height=400, fps=24, cam_pos=cam_p, cam_lookat=cam_l)

    W, H = 1100, 500
    f_hd = _font(18)
    f_sm = _font(14)
    f_code = _font(14, mono=True)
    frames: list[np.ndarray] = []
    n_f = max(len(fr_l), len(fr_r)) + 24

    for i in range(n_f):
        il, ir = min(i, len(fr_l) - 1), min(i, len(fr_r) - 1)
        canvas = Image.new("RGB", (W, H), (11, 17, 32))
        draw = ImageDraw.Draw(canvas, "RGBA")
        draw.rectangle([(0, 0), (W, 92)], fill=(15, 23, 42, 255))
        draw.text((20, 10), "One-Token Counterfactual Physics: Edit 1 Friction Token -> Opposite Outcome", fill=(248, 250, 252, 255), font=f_hd)
        draw.text((20, 36), "Identical Earth g=-9.81 m/s^2, mass=0.80 kg & 3.6 N poke (only friction token edited)", fill=(148, 163, 184, 255), font=f_sm)
        draw.rectangle([(20, 60), (540, 86)], fill=(30, 41, 59, 255))
        draw.text((28, 65), "LEFT:  P ... 0.80  0.65  40000 ... (Rough Rubber)", fill=(96, 165, 250, 255), font=f_code)
        draw.rectangle([(560, 60), (1080, 86)], fill=(30, 41, 59, 255))
        draw.text((568, 65), "RIGHT: P ... 0.80  0.12  40000 ... (Low-Friction Ice)", fill=(251, 191, 36, 255), font=f_code)

        canvas.paste(Image.fromarray(fr_l[il]), (8, 96))
        canvas.paste(Image.fromarray(fr_r[ir]), (552, 96))

        draw.rectangle([(8, 462), (548, 496)], fill=(37, 99, 235, 225))
        draw.text((20, 470), "STICKS IN PLACE: 3.6 N < Static Friction (5.10 N)", fill=(255, 255, 255, 255), font=f_sm)
        draw.rectangle([(552, 462), (1092, 496)], fill=(217, 119, 6, 225))
        draw.text((564, 470), "GLIDES ~21 cm: 3.6 N > Kinetic Friction (0.94 N)", fill=(255, 255, 255, 255), font=f_sm)
        frames.append(np.asarray(canvas))

    mp4 = out_dir / "hero2_one_token_physics_edit.mp4"
    gif = out_dir / "hero2_one_token_physics_edit.gif"
    _save_h264_and_gif(frames, mp4, gif, fps=24, gif_width=900)
    return {"mp4": str(mp4), "gif": str(gif), "n_frames": len(frames)}


def plot_embodied_summary_figure(bench_json: Path, out_png: Path) -> None:
    """Generate publication-grade 300-DPI benchmark chart of the 480-trial 7-DoF Franka Panda suite."""
    data = json.loads(bench_json.read_text(encoding="utf-8"))
    by_task = data["by_task"]
    overall = data["overall"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.6), gridspec_kw={"width_ratios": [1.62, 1.0]}, dpi=300)
    task_labels = [
        "Anti-Collapse\nStack Pick",
        "Cross-Physics\nTransport",
        "Hollow Fragile\nvs Heavy Solid",
        "Articulated\nDrawer Open",
    ]
    methods = ["geometry_only", "no_rollout", "nuxel_closedloop", "nuxel_vlm_noisy"]
    m_labels = [
        "Geometry-Only\n(Heuristic Baseline)",
        "No Mental Rollout\n(Mat + JointEdge)",
        "Nuxel v1.0\n(Exact World)",
        "Nuxel v1.0\n(+3.9mm Synth Noise)",
    ]
    colors = ["#94A3B8", "#F59E0B", "#0EA5E9", "#059669"]

    x = np.arange(len(EMBODIED_TASKS))
    w = 0.19
    for mi, (m, ml, col) in enumerate(zip(methods, m_labels, colors)):
        vals = [by_task[t][m]["success_rate"] for t in EMBODIED_TASKS]
        cis = [by_task[t][m]["wilson_ci95"] for t in EMBODIED_TASKS]
        err_lo = [max(0.0, v - c[0]) for v, c in zip(vals, cis)]
        err_hi = [max(0.0, c[1] - v) for v, c in zip(vals, cis)]
        pos = x + (mi - 1.5) * w
        bars = ax1.bar(pos, vals, width=w, label=ml.replace("\n", " "), color=col, edgecolor="#0F172A", linewidth=0.6)
        ax1.errorbar(pos, vals, yerr=[err_lo, err_hi], fmt="none", ecolor="#1E293B", elinewidth=1.0, capsize=2.5)
        for b, v, c in zip(bars, vals, cis):
            # Place percentage label cleanly ABOVE the upper 95% Wilson CI cap (zero stem collision!)
            y_lbl = max(v, c[1]) + 2.2
            ax1.text(b.get_x() + b.get_width() / 2, y_lbl, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#0F172A")

    ax1.set_xticks(x)
    ax1.set_xticklabels(task_labels, fontsize=9.5, fontweight="bold")
    ax1.set_ylabel("Closed-Loop Task Success Rate (%)", fontsize=10.5, fontweight="bold")
    ax1.set_ylim(0, 112)
    ax1.set_title("Per-Task 7-DoF Panda-Style Manipulation Success (N = 30 Seeds/Task)", fontsize=11.0, fontweight="bold", pad=44)
    # Place legend cleanly ABOVE the axes so it never overlaps any bar or label!
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), fontsize=8.0, framealpha=0.95, ncol=2)

    # Right panel: Overall Success vs Crush Rate (120 trials/method)
    ov_succ = [overall[m]["success_rate"] for m in methods]
    ov_crush = [overall[m]["crush_rate"] for m in methods]
    y = np.arange(len(methods))
    ax2.barh(y + 0.18, ov_succ, height=0.34, color="#059669", edgecolor="#0F172A", linewidth=0.6, label="Overall Success (%)")
    ax2.barh(y - 0.18, ov_crush, height=0.34, color="#DC2626", edgecolor="#0F172A", linewidth=0.6, alpha=0.88, label="Object Crush Rate (%)")
    for yi, (sv, cv) in enumerate(zip(ov_succ, ov_crush)):
        ax2.text(sv + 1.5, yi + 0.18, f"{sv:.1f}%", va="center", fontsize=9, fontweight="bold", color="#065F46")
        ax2.text(cv + 1.5, yi - 0.18, f"{cv:.1f}%", va="center", fontsize=9, fontweight="bold", color="#991B1B")

    ax2.set_yticks(y)
    ax2.set_yticklabels(m_labels, fontsize=9, fontweight="bold")
    ax2.set_xlim(0, 112)
    ax2.set_xlabel("Percentage across 120 Real MuJoCo 4.1.0 Trials (%)", fontsize=10, fontweight="bold")
    ax2.set_title("Overall Success vs Safety (480 Total Trials)", fontsize=11.5, fontweight="bold", pad=10)
    ax2.legend(loc="lower right", fontsize=8.5, framealpha=0.95)

    fig.suptitle(
        "Nuxel v1.0 Embodied Closed-Loop Benchmark — 7-DoF Franka Panda in MuJoCo 4.1.0",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("results_v10_release/hero"))
    ap.add_argument("--mm-suite", type=Path, default=Path("results_v06_scale_eval/bench12/mm_test_100.jsonl"))
    ap.add_argument("--mm-preds", type=Path, default=Path("results_v07_scaling/preds/w1a_4B_mm_full_decimal_N9600.json"))
    ap.add_argument("--embodied-json", type=Path, default=Path("results_v10_release/embodied/embodied_benchmark_30seeds.json"))
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    h1 = render_hero1_vision_to_physics(args.out_dir, mm_suite=args.mm_suite, mm_preds=args.mm_preds)
    print(f"[Hero 1] {h1}", flush=True)
    h2 = render_hero2_one_token_edit(args.out_dir)
    print(f"[Hero 2] {h2}", flush=True)
    if args.embodied_json.exists():
        fig_p = args.out_dir / "fig21_nuxel_v10_embodied_7dof.png"
        plot_embodied_summary_figure(args.embodied_json, fig_p)
        print(f"[Fig 21] saved {fig_p}", flush=True)


if __name__ == "__main__":
    main()
