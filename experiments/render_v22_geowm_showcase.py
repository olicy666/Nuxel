"""Render Nuxel v2.2 publication figure (`fig30_nuxel_v22_geowm_rl.png`) and real MuJoCo 4.1
side-by-side comparison video (`nuxel_v22_geowm_showcase.mp4` + `fig31_nuxel_v22_geowm_rollouts.png`).

Usage:
  - Plot fig30 only:   PYTHONPATH=. python experiments/render_v22_geowm_showcase.py --plot-only
  - Render MuJoCo vid: CUDA_VISIBLE_DEVICES="" MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1 ... \
                       PYTHONPATH=. python experiments/render_v22_geowm_showcase.py --render-video
  - Both:              PYTHONPATH=. python experiments/render_v22_geowm_showcase.py --plot-only --render-video
"""

from __future__ import annotations

import argparse
from decimal import Decimal, ROUND_HALF_UP
import json
import math
from pathlib import Path
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
RES_DIR = REPO_ROOT / "results_v22_geowm"
RES_JSON = RES_DIR / "v22_geowm_results.json"
CKPT_DIR = RES_DIR / "checkpoints"
OUT_FIG30 = REPO_ROOT / "docs" / "assets" / "fig30_nuxel_v22_geowm_rl.png"
OUT_FIG31 = REPO_ROOT / "docs" / "assets" / "fig31_nuxel_v22_geowm_rollouts.png"
OUT_MP4 = REPO_ROOT / "docs" / "assets" / "nuxel_v22_geowm_showcase.mp4"
OUT_GIF = REPO_ROOT / "docs" / "assets" / "nuxel_v22_geowm_showcase.gif"

TASK_ORDER = ("fragile_cup", "eccentric_box", "oil_patch_slide", "articulated_drawer")
TASK_LABELS = {
    "fragile_cup": "Fragile Cup\n(F_yield)",
    "eccentric_box": "Eccentric Box\n(Hidden ΔCoM)",
    "oil_patch_slide": "Oil Patch\n(Spatial SP)",
    "articulated_drawer": "Prismatic Drawer\n(Damp + Stic)",
}


def _fmt1(v: float) -> str:
    return str(Decimal(str(v)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def _fmt0(v: float) -> str:
    return str(int(Decimal(str(v)).quantize(Decimal("1"), rounding=ROUND_HALF_UP)))


def plot_fig30(payload: dict) -> None:
    summary = payload["summary"]
    n_seeds = min(summary[t]["n_seeds"] for t in TASK_ORDER if t in summary)
    plt.rcParams.update({
        "figure.facecolor": "#0b1120",
        "axes.facecolor": "#111827",
        "axes.edgecolor": "#334155",
        "axes.labelcolor": "#e2e8f0",
        "xtick.color": "#cbd5e1",
        "ytick.color": "#cbd5e1",
        "text.color": "#f8fafc",
        "font.size": 10.0,
    })

    fig, axes = plt.subplots(2, 2, figsize=(16.5, 10.2), dpi=160)
    fig.suptitle(
        f"Nuxel v2.2 (Clean Causal Protocol) — Nuxel-GeoWM · {n_seeds}-Seed Mean ± SD (Real MuJoCo 4.1 · Causal Kinematics + Net EE-Force · 1× RTX 4090)",
        fontsize=12.4, fontweight="bold", y=0.975, color="#f8fafc",
    )

    methods_plot = [
        ("PPO_Oracle_120k", "5× PPO Oracle (120k)", "#64748b"),
        ("Blind_WM_BPTT", "Blind-WM BPTT (24k)", "#f59e0b"),
        ("Nuxel_GeoWM_PriorOnly", "GeoWM PriorOnly (24k)", "#fb7185"),
        ("MLP_WM_OnlineGradID", "MLP-WM RawGeo GradID", "#a78bfa"),
        ("Nuxel_GeoWM_OnlineGradID", "Nuxel-GeoWM GradID", "#34d399"),
        ("Nuxel_GeoWM_KnownPhi", "Nuxel-GeoWM Known φ", "#38bdf8"),
    ]
    x = np.arange(len(TASK_ORDER))
    w = 0.142

    for panel_idx, (split, title) in enumerate([
        ("id", "A. Held-Out ID Manipulation Success Rate (N=64/task)"),
        ("ood", "B. Strict OOD Extrapolation Success Rate (N=64/task)"),
    ]):
        ax = axes[0, panel_idx]
        bar_groups: dict[str, tuple] = {}
        for mi, (mk, lbl, col) in enumerate(methods_plot):
            means = [summary[t][split][mk]["success_rate"]["mean"] * 100.0 for t in TASK_ORDER]
            sds = [summary[t][split][mk]["success_rate"]["sd"] * 100.0 for t in TASK_ORDER]
            offs = x + (mi - 2.5) * w
            bars = ax.bar(
                offs, means, w * 0.90, yerr=sds, capsize=2.0,
                color=col, label=lbl, edgecolor="#0f172a", linewidth=0.5,
                error_kw=dict(ecolor="#e2e8f0", lw=0.9, alpha=0.85),
            )
            bar_groups[mk] = (bars, means, sds, col)

        # Collision-free annotations strictly above upper error-bar caps with centered valley fit & smart stagger
        g_bars, g_m, g_s, g_col = bar_groups["Nuxel_GeoWM_OnlineGradID"]
        k_bars, k_m, k_s, k_col = bar_groups["Nuxel_GeoWM_KnownPhi"]
        for ti in range(len(TASK_ORDER)):
            xg = g_bars[ti].get_x() + g_bars[ti].get_width() / 2.0
            xk = k_bars[ti].get_x() + k_bars[ti].get_width() / 2.0
            yg = g_m[ti] + g_s[ti] + 2.4
            yk = k_m[ti] + k_s[ti] + 2.4
            dx_g, dx_k = 0.0, 0.0
            if abs(yg - yk) < 9.5:
                dx_g, dx_k = -0.012, +0.022
                if yk >= yg:
                    yk = max(yk, yg + 9.5)
                else:
                    yg = max(yg, yk + 9.5)
            ax.text(xg + dx_g, yg, f"{_fmt0(g_m[ti])}%", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=g_col)
            ax.text(xk + dx_k, yk, f"{_fmt0(k_m[ti])}%", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=k_col)

        ax.set_xticks(x)
        ax.set_xticklabels([TASK_LABELS[t] for t in TASK_ORDER], fontsize=9.5)
        ax.set_ylabel("Success Rate (%)")
        ax.set_ylim(0, 144 if panel_idx == 0 else 136)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.set_title(title, fontweight="bold", pad=9)
        ax.grid(axis="y", color="#1e293b", linestyle="--", alpha=0.7)
        if panel_idx == 0:
            ax.legend(loc="upper left", ncol=3, frameon=True, facecolor="#0f172a", edgecolor="#334155", fontsize=7.8, columnspacing=1.0, handlelength=1.4)
        else:
            # Compute 4-task OOD macro means directly from unrounded per-seed episode counts (zero double-rounding!)
            per_seed = payload["per_seed"]
            def _exact_ood_pct(mk_name: str) -> float:
                tot_ok, tot_n = 0, 0
                for sd_data in per_seed.values():
                    for t in TASK_ORDER:
                        rec = sd_data[t]["ood"][mk_name]
                        n_ep = int(rec["n_episodes"])
                        tot_ok += int(round(float(rec["success_rate"]) * n_ep))
                        tot_n += n_ep
                return 100.0 * float(tot_ok) / max(tot_n, 1)

            avg_geo_k = _exact_ood_pct("Nuxel_GeoWM_KnownPhi")
            avg_geo_g = _exact_ood_pct("Nuxel_GeoWM_OnlineGradID")
            avg_mlp_g = _exact_ood_pct("MLP_WM_OnlineGradID")
            avg_prior = _exact_ood_pct("Nuxel_GeoWM_PriorOnly")
            avg_blind = _exact_ood_pct("Blind_WM_BPTT")
            avg_ppo5 = _exact_ood_pct("PPO_Oracle_120k")
            ax.text(
                0.02, 0.96,
                f"4-Task OOD Mean (3 Seeds):\n"
                f"GeoWM (Known / GradID / Prior): {avg_geo_k:.1f}% / {avg_geo_g:.1f}% / {avg_prior:.1f}%\n"
                f"MLP-RawGeo GradID: {avg_mlp_g:.1f}% | Blind: {avg_blind:.1f}% | 5× PPO: {avg_ppo5:.1f}%",
                transform=ax.transAxes, ha="left", va="top", fontsize=8.0, fontweight="bold", color="#bae6fd",
                bbox=dict(boxstyle="round,pad=0.35", fc="#0c4a6e", ec="#38bdf8", lw=1.0),
            )

    # Panel C: Open-Loop 10-Step World-Model Position Rollout Error (OOD)
    ax = axes[1, 0]
    wm_vars = [
        ("blind", "Blind-WM (No Physics)", "#f59e0b"),
        ("mlp_phys", "MLP-WM (Raw Geo)", "#a78bfa"),
        ("nuxel_geowm", "Nuxel-GeoWM (+Analytical Geo)", "#38bdf8"),
    ]
    w_c = 0.24
    for vi, (vk, lbl, col) in enumerate(wm_vars):
        vals = [summary[t]["wm_mse_ood"][vk]["step10_pos_mae_mm"]["mean"] for t in TASK_ORDER]
        sds = [summary[t]["wm_mse_ood"][vk]["step10_pos_mae_mm"]["sd"] for t in TASK_ORDER]
        offs = x + (vi - 1.0) * w_c
        bars = ax.bar(
            offs, vals, w_c * 0.92, yerr=sds, capsize=2.5,
            color=col, label=lbl, edgecolor="#0f172a", linewidth=0.5,
            error_kw=dict(ecolor="#e2e8f0", lw=0.9, alpha=0.85),
        )
        for b, mv, sv in zip(bars, vals, sds):
            ax.text(
                b.get_x() + b.get_width() / 2.0, mv + sv + 1.0,
                f"{mv:.1f}", ha="center", va="bottom",
                fontsize=8.3, fontweight="bold" if vk == "nuxel_geowm" else "normal",
                color=col if vk == "nuxel_geowm" else "#cbd5e1",
            )
    ax.set_xticks(x)
    ax.set_xticklabels([TASK_LABELS[t] for t in TASK_ORDER], fontsize=9.5)
    ax.set_ylabel("10-Step OOD Pos MAE (mm, lower is better)")
    ax.set_ylim(0, max(summary[t]["wm_mse_ood"]["blind"]["step10_pos_mae_mm"]["mean"] for t in TASK_ORDER) * 1.48)
    ax.set_title("C. World-Model 10-Step OOD Rollout Error (True φ, Policy's Own Traj.)", fontweight="bold", pad=9)
    ax.legend(loc="upper center", ncol=3, frameon=True, facecolor="#0f172a", edgecolor="#334155", fontsize=7.9, columnspacing=1.0)
    ax.grid(axis="y", color="#1e293b", linestyle="--", alpha=0.7)

    # Panel D: Causal Online Gradient System-ID Error Reduction (ALL key parameters incl. mu_oil — zero omission!)
    ax = axes[1, 1]
    id_items = [
        ("fragile_cup", "mass_kg", "Cup\nMass (ID)", "id"),
        ("eccentric_box", "com_dy", "Box\nΔCoM (ID)", "id"),
        ("eccentric_box", "com_dy", "Box\nΔCoM (OOD)", "ood"),
        ("oil_patch_slide", "mass_kg", "Oil\nMass (OOD)", "ood"),
        ("oil_patch_slide", "friction_dry", "Oil\nμ_dry (OOD)", "ood"),
        ("oil_patch_slide", "mu_oil", "Oil\nμ_oil (OOD)", "ood"),
        ("articulated_drawer", "mass_kg", "Drawer\nMass (ID)", "id"),
        ("articulated_drawer", "joint_stiction", "Drawer\nStic (OOD)", "ood"),
    ]
    xd = np.arange(len(id_items))
    w_d = 0.27
    mlp_pct, geo_pct, geo_raw_lbl = [], [], []
    for t, pk, _lbl, sp in id_items:
        pr = summary[t][sp]["Nuxel_GeoWM_OnlineGradID"]["prior_param_mae"][pk]
        em = summary[t][sp]["MLP_WM_OnlineGradID"]["inferred_param_mae"][pk]
        eg = summary[t][sp]["Nuxel_GeoWM_OnlineGradID"]["inferred_param_mae"][pk]
        mlp_pct.append(100.0 * em / max(pr, 1e-9))
        geo_pct.append(100.0 * eg / max(pr, 1e-9))
        if pk == "com_dy":
            geo_raw_lbl.append(f"{eg*1000:.1f}mm")
        elif pk == "mass_kg":
            geo_raw_lbl.append(f"{eg:.2f}kg")
        elif pk == "joint_stiction":
            geo_raw_lbl.append(f"{eg:.1f}N")
        else:
            geo_raw_lbl.append(f"{eg:.2f}")

    ax.axhline(100.0, color="#64748b", linestyle=":", linewidth=1.3, label="Uninformed Prior (100%)")
    ax.bar(xd - w_d / 2, mlp_pct, w_d * 0.90, color="#a78bfa", label="MLP-WM Grad-ID", edgecolor="#0f172a", lw=0.5)
    b_g = ax.bar(xd + w_d / 2, geo_pct, w_d * 0.90, color="#34d399", label="Nuxel-GeoWM Grad-ID", edgecolor="#0f172a", lw=0.5)
    for b, pv, rl in zip(b_g, geo_pct, geo_raw_lbl):
        ax.text(
            b.get_x() + b.get_width() * 0.72, pv + 2.2,
            f"{_fmt0(pv)}%\n{rl}", ha="center", va="bottom",
            fontsize=6.2, fontweight="bold", color="#6ee7b7",
        )
    ax.set_xticks(xd)
    ax.set_xticklabels([it[2] for it in id_items], fontsize=8.5)
    ax.set_xlim(-0.55, len(id_items) - 0.15)
    ax.set_ylabel("Remaining MAE (% of Prior, lower = better)")
    ax.set_ylim(0, max(135.0, max(mlp_pct + geo_pct) * 1.24))
    ax.set_title("D. Online Gradient System-ID (Causal Kinematics + EE-Force, Incl. μ_oil)", fontweight="bold", pad=9)
    ax.legend(loc="upper right", frameon=True, facecolor="#0f172a", edgecolor="#334155", fontsize=8.4)
    ax.grid(axis="y", color="#1e293b", linestyle="--", alpha=0.7)

    plt.tight_layout(rect=[0, 0.01, 1, 0.945])
    OUT_FIG30.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUT_FIG30, dpi=160)
    plt.close(fig)
    print(f"Saved fig30 -> {OUT_FIG30} ({OUT_FIG30.stat().st_size} B)")


def _draw_panel_hud(frame: np.ndarray, title: str, lines: list[str], badge: str, badge_rgb: tuple[int, int, int]) -> np.ndarray:
    from PIL import Image, ImageDraw, ImageFont
    img = Image.fromarray(frame).convert("RGBA")
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    W, H = img.size
    try:
        f_title = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 13)
        f_body = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 11)
        f_badge = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 12)
    except Exception:
        f_title = f_body = f_badge = ImageFont.load_default()

    # Top title strip
    dr.rectangle([0, 0, W, 30], fill=(10, 15, 28, 222))
    dr.text((10, 7), title, fill=(248, 250, 252, 255), font=f_title)
    # Right status badge (centered text inside crisp pill)
    bw = 104
    bx0, bx1 = W - bw - 8, W - 8
    dr.rounded_rectangle([bx0, 4, bx1, 26], radius=5, fill=(*badge_rgb, 240))
    bb = dr.textbbox((0, 0), badge, font=f_badge)
    tw = bb[2] - bb[0]
    dr.text((bx0 + (bw - tw) // 2, 7), badge, fill=(255, 255, 255, 255), font=f_badge)

    # Bottom telemetry bar
    bh = 16 * len(lines) + 10
    dr.rectangle([0, H - bh, W, H], fill=(10, 15, 28, 212))
    for i, ln in enumerate(lines):
        dr.text((10, H - bh + 5 + 16 * i), ln, fill=(226, 232, 240, 255), font=f_body)

    out = Image.alpha_composite(img, ov).convert("RGB")
    return np.asarray(out, dtype=np.uint8)


def _add_visual_marker(scene, geom_type: int, size, pos, rgba) -> None:
    """Append a pure-visual decorative geom to MuJoCo MjvScene (zero physics impact!)."""
    import mujoco
    if scene.ngeom >= scene.maxgeom:
        return
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        g,
        int(geom_type),
        np.asarray(size, dtype=np.float64),
        np.asarray(pos, dtype=np.float64),
        np.eye(3, dtype=np.float64).ravel(),
        np.asarray(rgba, dtype=np.float32),
    )
    scene.ngeom += 1


def _rollout_and_record(
    task: str,
    spec,
    policy,
    wm,
    mode: str,
    width: int = 480,
    height: int = 330,
    render: bool = True,
) -> tuple[list[np.ndarray], dict]:
    import mujoco
    import torch
    from nuxel.envs.manipulation import NuxelManipulationEnv, task_physics_prior
    from nuxel.world_model import infer_physics_online_grad

    env = NuxelManipulationEnv(task, sensor_noise=True, seed=2026)
    obs, _ = env.reset(spec)
    m, d = env.session.model, env.session.data

    # Configure well-framed cameras so 100% of objects, pusher, start & goal markers sit cleanly above bottom HUD
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    if task == "eccentric_box":
        cam.lookat[:] = [0.11, 0.0, 0.015]
        cam.distance = 0.88
        cam.elevation = -46.0
        cam.azimuth = 114.0
    elif task == "oil_patch_slide":
        cam.lookat[:] = [0.16, 0.0, 0.02]
        cam.distance = 0.72
        cam.elevation = -36.0
        cam.azimuth = 108.0
    elif task == "articulated_drawer":
        cam.lookat[:] = [0.10, 0.0, 0.045]
        cam.distance = 0.66
        cam.elevation = -34.0
        cam.azimuth = 122.0
    else:
        cam.lookat[:] = [0.12, 0.0, 0.035]
        cam.distance = 0.68
        cam.elevation = -30.0
        cam.azimuth = 114.0

    opt_v = mujoco.MjvOption()
    opt_v.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True
    opt_v.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = True

    renderer = mujoco.Renderer(m, height=height, width=width) if render else None

    mu0, _ = task_physics_prior(task)
    geo_t = torch.tensor(spec.geo, dtype=torch.float32).unsqueeze(0)
    gol_t = torch.tensor(spec.goal, dtype=torch.float32).unsqueeze(0)
    saf_t = torch.tensor(spec.safety_prior, dtype=torch.float32).unsqueeze(0)
    phi_cur = torch.tensor(spec.phys_true if mode == "known_phi" else mu0, dtype=torch.float32).unsqueeze(0)

    H = env.horizon
    s_hist = np.zeros((1, H + 1, obs.shape[0]), dtype=np.float32)
    a_hist = np.zeros((1, H, 3), dtype=np.float32)
    f_hist = np.zeros((1, H), dtype=np.float32)
    s_hist[0, 0] = obs

    short_task = {
        "fragile_cup": "Fragile Cup",
        "eccentric_box": "Eccentric Box",
        "oil_patch_slide": "Oil Patch",
        "articulated_drawer": "Drawer",
    }[task]
    short_mode = {
        "blind": "Blind-WM",
        "online_grad_id": "Nuxel-GeoWM (Grad-ID)",
        "known_phi": "Nuxel-GeoWM (Known)",
    }[mode]

    frames: list[np.ndarray] = []
    last_info = {"success": False, "crushed": False, "goal_err_m": float(spec.goal[0]), "yaw_deg": 0.0, "max_contact_force_n": 0.0}
    max_f_seen = 0.0

    for t in range(H + 1):
        if render and renderer is not None:
            renderer.update_scene(d, camera=cam, scene_option=opt_v)
            # Add crisp visual-only landmarks directly into MuJoCo 3D scene (start line + green goal strip + eccentric CoM beacon!)
            xg = float(spec.goal[0])
            _add_visual_marker(renderer.scene, mujoco.mjtGeom.mjGEOM_BOX, [0.0025, 0.14, 0.0006], [0.0, 0.0, 0.0008], [0.55, 0.65, 0.78, 0.55])
            _add_visual_marker(renderer.scene, mujoco.mjtGeom.mjGEOM_BOX, [0.022, 0.14, 0.0008], [xg, 0.0, 0.0010], [0.10, 0.85, 0.52, 0.42])
            if task == "eccentric_box":
                com_p = np.asarray(d.xpos[env._obj_bid], dtype=float)
                az_b = float(spec.geo[2])
                _add_visual_marker(renderer.scene, mujoco.mjtGeom.mjGEOM_SPHERE, [0.011, 0.011, 0.011], [com_p[0], com_p[1], com_p[2] + az_b + 0.010], [0.98, 0.25, 0.25, 0.95])
            if task == "articulated_drawer":
                _add_visual_marker(renderer.scene, mujoco.mjtGeom.mjGEOM_BOX, [0.095, 0.008, 0.042], [0.0, 0.084, 0.048], [0.35, 0.42, 0.52, 0.50])
                _add_visual_marker(renderer.scene, mujoco.mjtGeom.mjGEOM_BOX, [0.095, 0.008, 0.042], [0.0, -0.084, 0.048], [0.35, 0.42, 0.52, 0.50])
                _add_visual_marker(renderer.scene, mujoco.mjtGeom.mjGEOM_BOX, [0.008, 0.092, 0.042], [-0.092, 0.0, 0.048], [0.35, 0.42, 0.52, 0.55])

            rgb = np.asarray(renderer.render(), dtype=np.uint8).copy()

            err_mm = last_info["goal_err_m"] * 1000.0
            yaw_d = last_info["yaw_deg"]
            is_crushed = bool(last_info["crushed"])
            is_succ = bool(last_info["success"])
            if is_crushed:
                badge, bcol = "CRUSHED!", (220, 38, 38)
            elif t == H and is_succ:
                badge, bcol = "SAFE PASS", (16, 185, 129)
            elif t == H:
                badge, bcol = "MISS / FAIL", (217, 119, 6)
            else:
                badge, bcol = f"t = {t*0.04:.2f}s", (51, 65, 85)

            p_est = phi_cur[0].numpy()
            if task == "fragile_cup":
                l1 = f"err={err_mm:5.1f}mm | F_max={max_f_seen:4.1f}N / Fy={spec.yield_true_n:4.1f}N"
                l2 = (
                    f"m_true={spec.phys_true[0]:.2f}kg | mu_true={spec.phys_true[1]:.2f} (Blind: no ID)"
                    if mode == "blind"
                    else f"m_true={spec.phys_true[0]:.2f}kg | m_hat={p_est[0]:.2f}kg | mu_hat={p_est[1]:.2f}"
                )
            elif task == "eccentric_box":
                l1 = f"err={err_mm:5.1f}mm | yaw={yaw_d:4.1f}deg (goal <10deg)"
                l2 = (
                    f"dCoM_true={spec.phys_true[3]*1000:+5.1f}mm | (Blind: no online ID)"
                    if mode == "blind"
                    else f"dCoM_true={spec.phys_true[3]*1000:+5.1f}mm | dCoM_hat={p_est[3]*1000:+5.1f}mm"
                )
            elif task == "oil_patch_slide":
                l1 = f"err={err_mm:5.1f}mm | x={obs[6]:.3f}m / goal={spec.goal[0]:.3f}m"
                l2 = f"m={spec.phys_true[0]:.2f}kg | mu_dry={spec.phys_true[1]:.2f} | mu_oil={spec.phys_true[5]:.2f}"
            else:
                l1 = f"err={err_mm:5.1f}mm | F_max={max_f_seen:4.1f}N / Fy={spec.yield_true_n:4.1f}N"
                l2 = (
                    f"stic_true={spec.phys_true[7]:.1f}N | m_true={spec.phys_true[0]:.2f}kg (Blind: no ID)"
                    if mode == "blind"
                    else f"stic_true={spec.phys_true[7]:.1f}N | stic_hat={p_est[7]:.1f}N | m_hat={p_est[0]:.2f}kg"
                )

            lbl_head = f"{short_task} · {short_mode}"
            frames.append(_draw_panel_hud(rgb, lbl_head, [l1, l2], badge, bcol))

        if t == H:
            break
        if mode == "online_grad_id" and wm is not None and t in (2, 4, 7, 11, 16):
            phi_cur = infer_physics_online_grad(
                wm, task,
                torch.tensor(s_hist[:, :t + 1]),
                torch.tensor(a_hist[:, :t]),
                torch.tensor(f_hist[:, :t]),
                geo_t, phi_init=phi_cur, n_steps=16, lr=0.12,
            )
        with torch.no_grad():
            act = policy(torch.tensor(obs, dtype=torch.float32).unsqueeze(0), gol_t, geo_t, phi_cur, saf_t)[0].numpy()
        obs, _r, _tm, _tr, last_info = env.step(act)
        max_f_seen = max(max_f_seen, last_info["ee_contact_force_n"])
        s_hist[0, t + 1] = obs
        a_hist[0, t] = act
        f_hist[0, t] = last_info["measured_force_n"]

    if renderer is not None:
        renderer.close()
    return frames, last_info


def render_showcase_video() -> None:
    import torch
    from PIL import Image
    from nuxel.envs.manipulation import sample_task_spec
    from nuxel.world_model import BPTTPolicy, NuxelGeoWorldModel

    # Pick the clearest visual contrast instance per task from the held-out test set!
    panel_seqs: list[tuple[list[np.ndarray], list[np.ndarray]]] = []
    for ti, task in enumerate(TASK_ORDER):
        ck = torch.load(CKPT_DIR / f"{task}_seed2026.pt", map_location="cpu", weights_only=True)
        pol_b = BPTTPolicy(use_physics=False); pol_b.load_state_dict(ck["pol_blind"]); pol_b.eval()
        wm_g = NuxelGeoWorldModel("nuxel_geowm"); wm_g.load_state_dict(ck["wm_geo"]); wm_g.eval()
        pol_g = BPTTPolicy(use_physics=True); pol_g.load_state_dict(ck["pol_geo"]); pol_g.eval()

        salt = (ti + 1) * 100003
        rng_ev = np.random.default_rng((900007 if task in ("oil_patch_slide", "articulated_drawer") else 700001) + salt)
        split_ev = "ood" if task in ("oil_patch_slide", "articulated_drawer") else "id"
        right_mode = "online_grad_id"
        specs = [sample_task_spec(task, rng_ev, split=split_ev) for _ in range(48)]

        best_score = -1e9
        best_sp = specs[0]
        best_meta = None
        for sp in specs:
            _, ib = _rollout_and_record(task, sp, pol_b, None, "blind", render=False)
            _, ig = _rollout_and_record(task, sp, pol_g, wm_g, right_mode, render=False)
            if ig["success"] and (not ib["success"]):
                score = (
                    (120.0 if ib["crushed"] else 0.0)
                    + ib["goal_err_m"] * 250.0
                    + (ib["yaw_deg"] * 4.0 if task == "eccentric_box" else 0.0)
                    - ig["goal_err_m"] * 100.0
                )
                if score > best_score:
                    best_score = score
                    best_sp = sp
                    best_meta = (ib, ig)
        fb, ib = _rollout_and_record(task, best_sp, pol_b, None, "blind", render=True)
        fg, ig = _rollout_and_record(task, best_sp, pol_g, wm_g, right_mode, render=True)
        print(f"  Selected contrast for {task} ({split_ev}, {right_mode}): Blind err={ib['goal_err_m']*1000:.1f}mm yaw={ib['yaw_deg']:.1f}d crush={ib['crushed']} vs GeoWM err={ig['goal_err_m']*1000:.1f}mm yaw={ig['yaw_deg']:.1f}d", flush=True)
        panel_seqs.append((fb, fg))

    # Compose 2x4 grid with explicit header banner disclosing selected qualitative contrast examples
    from PIL import ImageDraw, ImageFont
    n_f = len(panel_seqs[0][0])
    indices = list(range(n_f)) + [n_f - 1] * 12
    grid_w = panel_seqs[0][0][0].shape[1] * 4
    banner_h = 34
    banner_img = Image.new("RGB", (grid_w, banner_h), (11, 17, 32))
    bdraw = ImageDraw.Draw(banner_img)
    try:
        bf = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
    except Exception:
        bf = ImageFont.load_default()
    btxt = "Nuxel v2.2 — Selected Qualitative Contrasts in Real MuJoCo 4.1 (Top: Blind-WM  |  Bottom: Nuxel-GeoWM Online Grad-ID, Noisy Sensors)"
    bb = bdraw.textbbox((0, 0), btxt, font=bf)
    bdraw.text(((grid_w - (bb[2] - bb[0])) // 2, 8), btxt, fill=(241, 245, 249), font=bf)
    banner_arr = np.asarray(banner_img, dtype=np.uint8)

    grid_frames = []
    for fi in indices:
        row_blind = np.concatenate([panel_seqs[c][0][fi] for c in range(4)], axis=1)
        row_geo = np.concatenate([panel_seqs[c][1][fi] for c in range(4)], axis=1)
        sep = np.full((6, row_blind.shape[1], 3), 30, dtype=np.uint8)
        grid = np.concatenate([banner_arr, row_blind, sep, row_geo], axis=0)
        grid_frames.append(grid)

    # Save final contact sheet fig31
    OUT_FIG31.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(grid_frames[-1]).save(OUT_FIG31)
    print(f"Saved fig31 -> {OUT_FIG31} ({OUT_FIG31.stat().st_size} B)")

    # Write H.264 MP4 + GIF via ffmpeg
    tmp_dir = RES_DIR / "_vid_frames"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    for k, fr in enumerate(grid_frames):
        Image.fromarray(fr).save(tmp_dir / f"f_{k:04d}.png")

    # Locate ffmpeg binary (PATH, imageio_ffmpeg, or conda fallback)
    import shutil
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        try:
            import imageio_ffmpeg
            ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            ffmpeg_bin = "/home/xfy/conda/miniconda3/bin/ffmpeg"

    subprocess.run([
        ffmpeg_bin, "-y", "-framerate", "14", "-i", str(tmp_dir / "f_%04d.png"),
        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(OUT_MP4),
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run([
        ffmpeg_bin, "-y", "-framerate", "12", "-i", str(tmp_dir / "f_%04d.png"),
        "-vf", "scale=960:-1:flags=lanczos,split[s0][s1];[s0]palettegen[p];[s1][p]paletteuse",
        str(OUT_GIF),
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for p in tmp_dir.glob("*.png"):
        p.unlink()
    tmp_dir.rmdir()
    print(f"Saved video -> {OUT_MP4} ({OUT_MP4.stat().st_size} B) & {OUT_GIF} ({OUT_GIF.stat().st_size} B)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--render-video", action="store_true")
    args = ap.parse_args()
    if not args.plot_only and not args.render_video:
        args.plot_only = True
    if args.plot_only:
        plot_fig30(json.loads(RES_JSON.read_text(encoding="utf-8")))
    if args.render_video:
        render_showcase_video()


if __name__ == "__main__":
    main()
