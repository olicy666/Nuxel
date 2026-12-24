"""Render Publication Figures Fig 38 & Fig 39 for Direction 1 (C99 Scene Showdown) & Direction 2 (3DGS Physics).

100% JSON-driven (ZERO hardcoded metric values, ratios, or outcome tags), Visual-QA & Astra-hardened layout:
  - `docs/assets/fig38_nuxel_scene_showdown.png`:
      4-panel quantitative synthesis of:
        (A) Matched-budget live 24-YCB speedup (`v2.5 live 1w` vs `v2.6 Fast 1w` & `4w`, inclusive of wire)
        (B) 12-scene (72 cluttered real-YCB objects) Speed vs Chamfer vs Wire-Size Pareto (matched 6-thread budget)
        (C) Whole-Scene Payload (KiB) & 6-Object MuJoCo 4.1.0 Throughput (kFPS) + unified COM drift
        (D) Full 6-Object Cluttered Hollow Catch (N=24) & Full-Traj Neighbor-Safe Grasp-Lift (N=36) + McNemar & 2^12 scene p-values
  - `docs/assets/fig39_nuxel_3dgs_physics_proof.png`:
      3-row real `gsplat` 3DGS visual & quantitative proof:
        Row 1: Held-out View #7 (GT vs Trained SH3 .ply with exact View #7 PSNR!) + Direct `.ply` Extraction Table (matched 6-thread)
        Row 2: Real `gsplat` Dynamic MuJoCo Action Filmstrip (`3DGS + Nuxel`, t = 0.00s -> 0.16s -> 0.35s -> 1.18s)
        Row 3: Serialized NuxIR Counterfactual Physics Editing (Earth Dry / Icy Oil / 1-Token Lunar) + Telemetry
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "results_v26_scene_3dgs"
KF_DIR = RES_DIR / "keyframes"
DOCS_ASSETS = ROOT / "docs" / "assets"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.9,
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#f8fafc",
})

PALETTE = {
    "Scene_Nuxel_Fast": "#0284c7",
    "Scene_Nuxel_TwinSelect": "#0284c7",
    "Scene_Nuxel_SurfaceThin": "#38bdf8",
    "Scene_Mesh_CoACD": "#e11d48",
    "Scene_CoACD_SurfaceThin": "#e11d48",
    "Scene_Voxel_Closed": "#d97706",
    "Scene_Voxel_SurfaceThin": "#d97706",
    "Scene_OBB": "#64748b",
    "Scene_OBB_SurfaceThin": "#64748b",
}


def _fmt_p(p: float) -> str:
    if p < 1e-4:
        return "p < 1e-4"
    if p < 0.001:
        return f"p = {p:.4f}"
    return f"p = {p:.3f}"


def render_fig38() -> Path:
    scene_data = json.loads((RES_DIR / "v26_scene_showdown_results.json").read_text())
    c99_path = RES_DIR / "v26_c99_24ycb_speedup.json"
    c99_data = json.loads(c99_path.read_text()) if c99_path.exists() else None

    ss = scene_data["scene_summary"]
    gs = scene_data["grasp_summary"]
    pt = scene_data["paired_tests"]
    meta = scene_data["meta"]

    fig = plt.figure(figsize=(17.2, 12.0), dpi=220)
    fig.patch.set_facecolor("#ffffff")
    grid = GridSpec(2, 2, figure=fig, left=0.065, right=0.975, top=0.885, bottom=0.075, wspace=0.25, hspace=0.42)

    fig.suptitle(
        "Instance-Guided Cluttered Multi-Object Real-YCB Showdown (12 Scenes × 6 Objects = 72 Objects)",
        fontsize=15.8, fontweight="bold", color="#0f172a", y=0.965,
    )
    fig.text(
        0.5, 0.930,
        "Matched 6-thread budget (incl. wire)  |  C99 Multi-Part Real2Nuxel vs Scene_Mesh_CoACD, Scene_Voxel_Closed & Scene_OBB  |  "
        f"MuJoCo {meta['mujoco_version']}  |  External 12-Obj CoACD GT",
        ha="center", fontsize=10.0, color="#475569",
    )

    # ---- Panel A: Matched-Budget Live 24-YCB Speedup (v2.5 live 1w vs v2.6 Fast 1w & 4w, incl. wire) ----
    axA = fig.add_subplot(grid[0, 0])
    if c99_data is not None:
        cats = ["simple_13", "multipart_11", "all_24"]
        labels = ["Simple (13)", "Multi-Part (11)", "All 24 YCB"]
        t_v25 = [c99_data["subsets"][c]["v25_live_1w_ms"] for c in cats]
        t_1w = [c99_data["subsets"][c]["v26_1w_ms"] for c in cats]
        t_4w = [c99_data["subsets"][c]["v26_4w_ms"] for c in cats]

        x = np.arange(len(cats))
        w = 0.25
        axA.bar(x - w, t_v25, w, label="v2.5 Live 1w (C99 LM + Py MDL)", color="#94a3b8", alpha=0.92, edgecolor="#0f172a", linewidth=0.6)
        axA.bar(x, t_1w, w, label="v2.6 Fast 1w (C99 MDL + Top-2)", color="#0284c7", alpha=0.96, edgecolor="#0f172a", linewidth=0.8)
        axA.bar(x + w, t_4w, w, label="v2.6 Fast 4w (Candidate Par.)", color="#0ea5e9", alpha=0.90, edgecolor="#0f172a", linewidth=0.7)
        axA.set_yscale("log")
        axA.set_ylim(20, max(t_v25) * 18.0)
        axA.set_xticks(x)
        axA.set_xticklabels(labels, fontsize=10, fontweight="bold")
        axA.set_ylabel("Mean Fit + Wire Time / Object (ms, log)", fontsize=9.8, fontweight="bold")
        axA.set_title("A. Matched-Budget Live 24-YCB Acceleration (Same Process)", fontsize=11.8, fontweight="bold", color="#0f172a", pad=10)
        axA.grid(True, axis="y", linestyle="--", alpha=0.45)
        axA.legend(loc="upper center", ncol=1, fontsize=7.9, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")
        for i, c in enumerate(cats):
            sp1 = c99_data["subsets"][c]["speedup_1w_vs_v25_live_1w"]
            sp4 = c99_data["subsets"][c]["speedup_4w_vs_v25_live_1w"]
            v25_str = f"{t_v25[i]/1000:.2f}s" if t_v25[i] >= 1000 else f"{t_v25[i]:.0f}ms"
            axA.text(x[i] - w, t_v25[i] * 1.15, v25_str, ha="center", va="bottom", fontsize=8.0, color="#475569", fontweight="bold")
            axA.text(x[i], t_1w[i] * 1.16, f"{t_1w[i]:.0f}ms\n({sp1:.1f}×)", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color="#0369a1")
            axA.text(x[i] + w, t_4w[i] * 1.16, f"{t_4w[i]:.0f}ms\n({sp4:.1f}×)", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#0284c7")
        axA.text(
            0.5, -0.18,
            f"C99 vs Py SDF parity: {c99_data['max_sdf_diff_m']:.1e} m  |  simple_13: {c99_data['simple_13_bit_identical']} bit-identical  |  "
            f"all_24 Chamfer: {c99_data['subsets']['all_24']['v26_c99_cd_mm']:.2f} vs v2.5 {c99_data['subsets']['all_24']['v25_live_cd_mm']:.2f} mm",
            transform=axA.transAxes, ha="center", va="top", fontsize=7.8, color="#0c4a6e",
            bbox=dict(boxstyle="round,pad=0.30", facecolor="#e0f2fe", edgecolor="#38bdf8", alpha=0.95),
        )
    else:
        axA.text(0.5, 0.5, "C99 24-YCB JSON missing", ha="center", va="center")

    # ---- Panel B: Cluttered 6-Object Whole-Scene Pareto (Fit Time vs Chamfer vs Wire KiB) ----
    axB = fig.add_subplot(grid[0, 1])
    reps = [
        ("Scene_Nuxel_Fast", "Scene_Nuxel_Fast", "o", (15.0, 3.2), "left"),
        ("Scene_Mesh_CoACD", "Scene_Mesh_CoACD", "s", (24.0, 9.8), "right"),
        ("Scene_Voxel_Closed", "Scene_Voxel_Closed", "^", (0.28, 7.6), "left"),
        ("Scene_OBB", "Scene_OBB", "D", (0.35, 11.4), "left"),
    ]
    for rk, lbl, mk, (tx, ty), ha in reps:
        xv = ss[rk]["fit_s_mean"]
        yv = ss[rk]["chamfer_mm_mean"]
        kib = ss[rk]["wire_utf8_bytes_mean"] / 1024.0
        sz = 140 + 160 * math.log10(max(kib, 1.0) + 1.0)
        axB.scatter([xv], [yv], s=sz, c=PALETTE[rk], marker=mk, edgecolors="#0f172a", linewidths=1.3, zorder=6)
        kib_str = f"{kib:.2f}" if kib < 10.0 else f"{kib:.1f}"
        axB.annotate(
            f"{lbl}\n{yv:.2f} mm | {xv:.2f}s | {kib_str} KiB",
            xy=(xv, yv), xytext=(tx, ty),
            ha=ha, va="center", fontsize=8.4, fontweight="bold", color="#0f172a", zorder=7,
            bbox=dict(boxstyle="round,pad=0.30", facecolor="#ffffff", edgecolor=PALETTE[rk], alpha=0.96, lw=1.1),
            arrowprops=dict(arrowstyle="-", color=PALETTE[rk], lw=1.2, shrinkA=4, shrinkB=7),
        )
    axB.set_xscale("log")
    axB.set_xlim(0.04, 380.0)
    axB.set_ylim(2.2, 13.2)
    axB.set_xlabel("Whole-Scene 6-Obj Fit + Wire Time (s, log, 6 threads)  ← Faster", fontsize=9.8, fontweight="bold")
    axB.set_ylabel("Whole-Scene Chamfer Error (mm)  ← Better", fontsize=9.8, fontweight="bold")
    axB.set_title("B. Cluttered 6-Object Scene Pareto Frontier (72 Objects)", fontsize=11.8, fontweight="bold", color="#0f172a", pad=10)
    axB.grid(True, which="both", linestyle="--", alpha=0.4)
    axB.text(
        0.02, 0.04, "Bottom-left & smaller marker = faster, tighter, more compact",
        transform=axB.transAxes, fontsize=8.2, color="#334155", style="italic",
    )

    # ---- Panel C: Whole-Scene Payload (KiB, log) & 6-Object MuJoCo 4.1.0 Throughput (kFPS) + COM Drift ----
    axC = fig.add_subplot(grid[1, 0])
    rk_ord = ["Scene_Nuxel_Fast", "Scene_OBB", "Scene_Voxel_Closed", "Scene_Mesh_CoACD"]
    lbl_ord = ["Nuxel Fast\n(Ours)", "OBB", "Voxel\nClosed", "Mesh\nCoACD"]
    y_pos = np.arange(len(rk_ord), dtype=float)
    kibs = [ss[r]["wire_utf8_bytes_mean"] / 1024.0 for r in rk_ord]
    kfps = [ss[r]["sim_fps_mean"] / 1000.0 for r in rk_ord]
    cols = [PALETTE[r] for r in rk_ord]

    h = 0.36
    axC.barh(y_pos - 0.14, kibs, h, color=cols, alpha=0.92, edgecolor="#0f172a", linewidth=0.7)
    axC.set_xscale("log")
    axC.set_xlim(0.4, max(kibs) * 44.0)
    axC.set_ylim(3.78, -0.58)
    axC.set_yticks(y_pos)
    axC.set_yticklabels(lbl_ord, fontsize=9.8, fontweight="bold")
    axC.set_xlabel("6-Object Scene Wire UTF-8 Payload (KiB, log scale)  ← Smaller", fontsize=9.8, fontweight="bold")
    axC.set_title("C. Whole-Scene Footprint, MuJoCo kFPS & Unified COM Settling", fontsize=11.8, fontweight="bold", color="#0f172a", pad=10)
    axC.grid(True, axis="x", linestyle="--", alpha=0.45)

    for i, r in enumerate(rk_ord):
        ratio = ss["Scene_Mesh_CoACD"]["wire_utf8_bytes_mean"] / max(ss[r]["wire_utf8_bytes_mean"], 1.0)
        if r == "Scene_Nuxel_Fast":
            tag = f"  {kibs[i]:.2f} KiB ({ratio:.0f}× < CoACD)  |  {kfps[i]:.1f} kFPS"
        else:
            kstr = f"{kibs[i]:.2f}" if kibs[i] < 10.0 else f"{kibs[i]:.1f}"
            tag = f"  {kstr} KiB  |  {kfps[i]:.1f} kFPS"
        axC.text(kibs[i] * 1.14, y_pos[i] - 0.14, tag, va="center", ha="left", fontsize=8.4, fontweight="bold", color="#0f172a")
        axC.text(
            0.52, y_pos[i] + 0.26,
            f"Geoms/scene: {ss[r]['n_geoms_mean']:.1f} | Mean scene-max COM drift: {ss[r]['mean_scene_max_com_drift_mm']:.2f}mm "
            f"(global max: {ss[r]['global_max_com_drift_mm']:.1f}mm)",
            va="center", ha="left", fontsize=7.6, color="#475569",
        )

    # ---- Panel D: Full 6-Obj Cluttered Hollow Catch (N=24) + Full-Traj Neighbor-Safe Grasp-Lift (N=36) ----
    axD = fig.add_subplot(grid[1, 1])
    g_order = [
        ("Scene_Nuxel_TwinSelect", "Nuxel\nTwinSelect", "Scene_Nuxel_Fast"),
        ("Scene_Nuxel_SurfaceThin", "Nuxel\nSurfThin", "Scene_Nuxel_Fast"),
        ("Scene_CoACD_SurfaceThin", "Mesh\nCoACD", "Scene_Mesh_CoACD"),
        ("Scene_Voxel_SurfaceThin", "Voxel\nClosed", "Scene_Voxel_Closed"),
        ("Scene_OBB_SurfaceThin", "OBB", "Scene_OBB"),
    ]
    x_d = np.arange(len(g_order))
    w_d = 0.36
    cav_pcts = [ss[src]["hollow_catch_pct"] for _, _, src in g_order]
    grasp_pcts = [gs[gm]["clutter_safe_lift_pct"] for gm, _, _ in g_order]

    axD.bar(x_d - w_d / 2, cav_pcts, w_d, label=f"Full 6-Obj Cluttered Hollow Catch (N={ss['Scene_Nuxel_Fast']['hollow_total']})", color="#0ea5e9", alpha=0.88, edgecolor="#0f172a", linewidth=0.7)
    axD.bar(x_d + w_d / 2, grasp_pcts, w_d, label=f"Full-Traj Safe 80mm Grasp-Lift (N={meta['n_grasp_episodes']})", color="#10b981", alpha=0.90, edgecolor="#0f172a", linewidth=0.7)
    axD.set_ylim(0, 144)
    axD.set_xticks(x_d)
    axD.set_xticklabels([lbl for _, lbl, _ in g_order], fontsize=8.8, fontweight="bold")
    axD.set_ylabel("Verified Success Rate (%)", fontsize=9.8, fontweight="bold")
    axD.set_title("D. Full 6-Obj Cluttered Hollow Catch & Full-Traj Safe Grasp-Lift", fontsize=11.8, fontweight="bold", color="#0f172a", pad=10)
    axD.grid(True, axis="y", linestyle="--", alpha=0.45)
    axD.legend(loc="upper right", bbox_to_anchor=(0.985, 0.69), fontsize=7.8, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")

    for i, (gm, _, src) in enumerate(g_order):
        hc, ht = ss[src]["hollow_catches"], ss[src]["hollow_total"]
        gc, gt = gs[gm]["clutter_safe_lift_count"], gs[gm]["n_episodes"]
        axD.text(x_d[i] - w_d / 2, cav_pcts[i] + 2.2, f"{cav_pcts[i]:.1f}%\n({hc}/{ht})", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#0369a1")
        axD.text(x_d[i] + w_d / 2, grasp_pcts[i] + 2.2, f"{grasp_pcts[i]:.1f}%\n({gc}/{gt})", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#047857")

    p_coa = pt["TwinSelect_vs_Scene_CoACD_SurfaceThin"]["mcnemar_exact_p"]
    p_vox = pt["TwinSelect_vs_Scene_Voxel_SurfaceThin"]["mcnemar_exact_p"]
    p_obb = pt["TwinSelect_vs_Scene_OBB_SurfaceThin"]["mcnemar_exact_p"]
    p_st = pt["TwinSelect_vs_Scene_Nuxel_SurfaceThin"]["mcnemar_exact_p"]
    ps_coa = pt["TwinSelect_vs_Scene_CoACD_SurfaceThin"]["scene_level_signflip_exact_p"]
    ps_st = pt["TwinSelect_vs_Scene_Nuxel_SurfaceThin"]["scene_level_signflip_exact_p"]
    axD.text(
        0.50, 0.962,
        f"McNemar vs CoACD: {_fmt_p(p_coa)} | Voxel: {_fmt_p(p_vox)} | OBB: {_fmt_p(p_obb)} | SurfThin: {_fmt_p(p_st)}\n"
        f"Scene-level 2^12 sign-flip — vs CoACD: {_fmt_p(ps_coa)} | vs SurfThin: {_fmt_p(ps_st)}\n"
        f"Full-traj neighbor disp < 35mm  |  Plan: Twin {gs['Scene_Nuxel_TwinSelect']['plan_s_mean']:.2f}s vs SurfThin {gs['Scene_Nuxel_SurfaceThin']['plan_s_mean']:.2f}s",
        transform=axD.transAxes, ha="center", va="top", fontsize=6.8, color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#f0fdf4", edgecolor="#34d399", alpha=0.95),
    )

    DOCS_ASSETS.mkdir(parents=True, exist_ok=True)
    out_p = DOCS_ASSETS / "fig38_nuxel_scene_showdown.png"
    fig.savefig(out_p, dpi=220)
    plt.close(fig)
    print(f"Rendered -> {out_p} ({out_p.stat().st_size / 1024:.1f} KiB)", flush=True)
    return out_p


def render_fig39() -> Path:
    d = json.loads((RES_DIR / "v26_3dgs_physics_results.json").read_text())
    tr = d["gs_training"]
    ex = d["extraction"]
    ro = d["rollouts"]
    nx = d["nuxir_counterfactual_audit"]

    ply_mib = tr["ply_bytes"] / (1024.0 * 1024.0)
    nux_kib = ex["3DGS_Nuxel_Fast"]["wire_utf8_bytes"] / 1024.0
    fw_kib = nx["full_world_nuxir_utf8_bytes"] / 1024.0
    fw_ratio = nx["full_world_compression_vs_ply_utf8"]
    coa_kib = ex["3DGS_Mesh_CoACD"]["wire_utf8_bytes"] / 1024.0
    vox_kib = ex["3DGS_Voxel_Closed"]["wire_utf8_bytes"] / 1024.0
    ratio_ply = ex["3DGS_Nuxel_Fast"]["compression_vs_ply_utf8"]
    v7_psnr = tr["test_view_psnrs_db"]["view_007"]

    # Build Suite-A outcome summary strictly from recorded JSON outcome_tags (ZERO hardcoded tags!)
    def _suite_a_tags(method_key: str) -> str:
        po = ex[method_key]["per_object"]
        tags = [f"{oid.split('_')[1]}:{po[oid]['hollow_outcome_tag']}" for oid in ("025_mug", "024_bowl") if oid in po]
        return ", ".join(tags)

    fig = plt.figure(figsize=(17.6, 13.8), dpi=210)
    fig.patch.set_facecolor("#0b101c")
    gs_top = GridSpec(3, 4, figure=fig, left=0.025, right=0.980, top=0.902, bottom=0.048, wspace=0.10, hspace=0.28)

    fig.suptitle(
        "Real 3DGS (.ply)  ↔  Nuxel Physical Brain  ↔  MuJoCo 4.1.0 Interactive Physics Engine",
        fontsize=16.8, fontweight="bold", color="#f8fafc", y=0.968,
    )
    fig.text(
        0.5, 0.934,
        f"100% Real gsplat SH3 3DGS ({tr['n_gaussians']:,} splats, {ply_mib:.1f} MiB .ply, {tr['test_psnr_db']:.2f} dB 6-view held-out PSNR)  |  "
        f"5-Obj Wire {nux_kib:.2f} KiB ({ratio_ply:,.0f}× < .ply) / Full World {fw_kib:.2f} KiB ({fw_ratio:,.0f}×)  |  "
        f"{ro['nuxel_earth']['end_to_end_step_fps']:.0f} FPS E2E",
        ha="center", fontsize=9.4, color="#94a3b8",
    )

    def _show_img(ax, path: Path, title: str, border: str, subtitle: str = ""):
        img = np.asarray(Image.open(path).convert("RGB"))
        ax.imshow(img)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(border)
            sp.set_linewidth(2.0)
        ax.set_title(title, fontsize=9.6, fontweight="bold", color="#f1f5f9", pad=5)
        if subtitle:
            ax.set_xlabel(subtitle, fontsize=8.3, color="#cbd5e1", labelpad=4)

    # ---- Row 1: Held-out GT vs 3DGS .ply render (exact View #7 PSNR!) + Matched 6-Thread Extraction Table ----
    ax10 = fig.add_subplot(gs_top[0, 0])
    _show_img(ax10, KF_DIR / "heldout_gt_view07.png", "Held-Out View #7 (Blender GT)", "#64748b", "5 real laser-scanned textured YCB + marble")

    ax11 = fig.add_subplot(gs_top[0, 1])
    _show_img(
        ax11, KF_DIR / "heldout_3dgs_view07.png",
        f"SH3 3DGS .ply (View #7: {v7_psnr:.2f} dB)",
        "#38bdf8", f"6-view mean: {tr['test_psnr_db']:.2f} dB | {tr['n_gaussians']:,} splats | {tr['train_time_s']:.0f}s train",
    )

    ax12 = fig.add_subplot(gs_top[0, 2:4])
    ax12.set_facecolor("#111827")
    ax12.set_xticks([]); ax12.set_yticks([])
    for sp in ax12.spines.values():
        sp.set_edgecolor("#334155")
        sp.set_linewidth(1.5)
    ax12.set_title("Unsupervised .ply → Physical Brain Extraction (Zero GT Mesh Access, Matched 6-Thread)", fontsize=10.2, fontweight="bold", color="#38bdf8", pad=5)

    rows = [
        ["Method (from .ply)", "Extract", "5-Obj Wire", "vs .ply", "Chamfer", "Suite-A", "E2E FPS"],
        [
            "3DGS + Nuxel (Ours)",
            f"{ex['3DGS_Nuxel_Fast']['extract_s']:.2f} s",
            f"{nux_kib:.2f} KiB",
            f"{ratio_ply:,.0f}×",
            f"{ex['3DGS_Nuxel_Fast']['chamfer_mm_mean']:.2f} mm",
            f"{ex['3DGS_Nuxel_Fast']['hollow_catches']}/{ex['3DGS_Nuxel_Fast']['hollow_total']}",
            f"{ro['nuxel_earth']['end_to_end_step_fps']:.0f} FPS",
        ],
        [
            "3DGS + Mesh_CoACD",
            f"{ex['3DGS_Mesh_CoACD']['extract_s']:.1f} s",
            f"{coa_kib:.1f} KiB",
            f"{ex['3DGS_Mesh_CoACD']['compression_vs_ply_utf8']:,.0f}×",
            f"{ex['3DGS_Mesh_CoACD']['chamfer_mm_mean']:.2f} mm",
            f"{ex['3DGS_Mesh_CoACD']['hollow_catches']}/{ex['3DGS_Mesh_CoACD']['hollow_total']}",
            f"{ro['coacd_earth']['end_to_end_step_fps']:.0f} FPS",
        ],
        [
            "3DGS + Voxel_Closed",
            f"{ex['3DGS_Voxel_Closed']['extract_s']:.2f} s",
            f"{vox_kib:.1f} KiB",
            f"{ex['3DGS_Voxel_Closed']['compression_vs_ply_utf8']:,.0f}×",
            f"{ex['3DGS_Voxel_Closed']['chamfer_mm_mean']:.2f} mm",
            f"{ex['3DGS_Voxel_Closed']['hollow_catches']}/{ex['3DGS_Voxel_Closed']['hollow_total']}",
            "—",
        ],
    ]
    col_widths = [0.275, 0.11, 0.145, 0.105, 0.135, 0.10, 0.13]
    tbl = ax12.table(cellText=rows, colWidths=col_widths, loc="center", cellLoc="center", bbox=[0.015, 0.25, 0.97, 0.69])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.8)
    for (ri, ci), cell in tbl.get_celld().items():
        cell.set_edgecolor("#334155")
        if ci == 0:
            cell._loc = "left"
            cell.PAD = 0.04
        if ri == 0:
            cell.set_facecolor("#1e293b")
            cell.set_text_props(color="#e2e8f0", fontweight="bold")
        elif ri == 1:
            cell.set_facecolor("#0c4a6e")
            cell.set_text_props(color="#e0f2fe", fontweight="bold")
        else:
            cell.set_facecolor("#0f172a")
            cell.set_text_props(color="#cbd5e1")
    ax12.text(
        0.5, 0.115,
        f"RTX 4090 step (Nuxel): MuJoCo {ro['nuxel_earth']['avg_mj_ms_per_frame']:.2f}ms + fwd {ro['nuxel_earth']['avg_forward_ms_per_frame']:.2f}ms + "
        f"C99 SH3 {ro['nuxel_earth']['avg_skin_ms_per_frame']:.2f}ms + gsplat {ro['nuxel_earth']['avg_gsplat_ms_per_frame']:.2f}ms  |  Bind: {tr['bind_time_ms']:.1f}ms\n"
        f"Suite-A 8mm marble outcomes — Nuxel [{_suite_a_tags('3DGS_Nuxel_Fast')}] vs CoACD [{_suite_a_tags('3DGS_Mesh_CoACD')}]",
        transform=ax12.transAxes, ha="center", va="center", fontsize=7.8, color="#93c5fd",
    )

    # ---- Row 2: 4 Non-Redundant Real gsplat Action Frames of 3DGS + Nuxel (100% JSON-driven titles!) ----
    ne = ro["nuxel_earth"]
    def _r2_title(ki: int) -> str:
        t_s = ki * 8 * 0.002
        if ki == 0:
            return f"t = {t_s:.2f}s  (Initial Trained .ply)"
        if ki == len(ne["marble_z_hist_mm"]) - 1:
            return f"t = {t_s:.2f}s  (Settled | Catch={'YES' if ne['marble_caught_in_mug'] else 'NO'})"
        caught_k = bool(ne["marble_caught_hist"][ki])
        hit_k = bool(ne["box_can_contact_hist"][ki])
        tag_parts = []
        if caught_k:
            tag_parts.append("Caught")
        else:
            tag_parts.append("Drop")
        if hit_k:
            tag_parts.append("Box-Can Hit")
        else:
            tag_parts.append("Box Motion")
        return f"t = {t_s:.2f}s  ({' + '.join(tag_parts)})"

    r2_frames = [
        (0, _r2_title(0), f"Marble poised above 025_mug (z={ne['marble_z_hist_mm'][0]:.0f} mm)"),
        (10, _r2_title(10), f"Marble z={ne['marble_z_hist_mm'][10]:.0f}mm | Box disp: {ne['cracker_box_disp_hist_mm'][10]:.0f} mm"),
        (22, _r2_title(22), f"Marble z={ne['marble_z_hist_mm'][22]:.0f}mm | Can disp: {ne['soup_can_disp_hist_mm'][22]:.0f} mm"),
        (74, _r2_title(74), f"Caught={ne['marble_caught_in_mug']} (z={ne['marble_z_final_mm']:.0f}mm) | Can: {ne['soup_can_disp_mm']:.0f} mm"),
    ]
    for ci, (ki, title_s, sub_s) in enumerate(r2_frames):
        ax = fig.add_subplot(gs_top[1, ci])
        _show_img(ax, KF_DIR / f"nuxel_earth_f{ki:02d}.png", title_s, "#22d3ee", sub_s)

    # ---- Row 3: Real Serialized NuxIR Counterfactual Physics Law Editing + Telemetry ----
    kf_ice = 28
    kf_lunar = 15
    t_ice = kf_ice * 8 * 0.002
    t_lun = kf_lunar * 8 * 0.002

    ax30 = fig.add_subplot(gs_top[2, 0])
    _show_img(
        ax30, KF_DIR / f"nuxel_earth_f{kf_ice:02d}.png",
        f"1. Baseline NuxIR (g=-9.81, μ=0.65) @ {t_ice:.2f}s", "#22d3ee",
        f"Can slide: {ro['nuxel_earth']['soup_can_disp_hist_mm'][kf_ice]:.0f} mm | Marble z: {ro['nuxel_earth']['marble_z_hist_mm'][kf_ice]:.0f} mm",
    )

    ax31 = fig.add_subplot(gs_top[2, 1])
    _show_img(
        ax31, KF_DIR / f"nuxel_ice_f{kf_ice:02d}.png",
        f"2. NuxIR Edit: Icy Oil (μ=0.04) @ {t_ice:.2f}s", "#38bdf8",
        f"Can glides {ro['nuxel_ice']['soup_can_disp_hist_mm'][kf_ice]:.0f} mm ({ro['nuxel_ice']['soup_can_disp_mm']:.0f} mm final)",
    )

    ax32 = fig.add_subplot(gs_top[2, 2])
    _show_img(
        ax32, KF_DIR / f"nuxel_lunar_f{kf_lunar:02d}.png",
        f"3. 1-Token NuxIR Edit: Lunar (g=-1.62) @ {t_lun:.2f}s", "#a78bfa",
        f"Marble z={ro['nuxel_lunar']['marble_z_hist_mm'][kf_lunar]:.0f}mm vs Earth {ro['nuxel_earth']['marble_z_hist_mm'][kf_lunar]:.0f}mm",
    )

    ax33_slot = gs_top[2, 3].get_position(fig)
    ax33 = fig.add_axes([ax33_slot.x0 + 0.042, ax33_slot.y0, ax33_slot.width - 0.044, ax33_slot.height])
    ax33.set_facecolor("#111827")
    t_axis = np.arange(len(ro["nuxel_earth"]["marble_z_hist_mm"])) * 8 * 0.002
    ax33.plot(t_axis, ro["nuxel_earth"]["soup_can_disp_hist_mm"], color="#22d3ee", lw=2.1, label="Earth: Can Slide (mm)")
    ax33.plot(t_axis, ro["nuxel_ice"]["soup_can_disp_hist_mm"], color="#38bdf8", lw=2.3, ls="--", label="Icy (μ=0.04): Can Slide")
    ax33.plot(t_axis, ro["nuxel_earth"]["marble_z_hist_mm"], color="#fbbf24", lw=2.0, label="Earth: Marble z (mm)")
    ax33.plot(t_axis, ro["nuxel_lunar"]["marble_z_hist_mm"], color="#c084fc", lw=2.3, ls="-.", label="Lunar (g=-1.62): Marble z")
    ax33.axvline(t_lun, color="#c084fc", lw=1.0, ls=":", alpha=0.75)
    ax33.axvline(t_ice, color="#38bdf8", lw=1.0, ls=":", alpha=0.75)
    ax33.set_xlabel("MuJoCo Simulation Time (s)", fontsize=8.8, color="#cbd5e1", fontweight="bold")
    ax33.set_ylabel("Displacement / Height (mm)", fontsize=8.8, color="#cbd5e1", fontweight="bold", labelpad=4)
    ax33.set_title("Counterfactual Telemetry (Same .ply)", fontsize=9.6, fontweight="bold", color="#f1f5f9", pad=5)
    ax33.tick_params(colors="#cbd5e1", labelsize=8.0)
    for sp in ax33.spines.values():
        sp.set_edgecolor("#475569")
    ax33.grid(True, linestyle="--", alpha=0.25, color="#94a3b8")
    ax33.legend(loc="upper left", fontsize=7.3, facecolor="#1e293b", edgecolor="#475569", labelcolor="#f1f5f9")

    DOCS_ASSETS.mkdir(parents=True, exist_ok=True)
    out_p = DOCS_ASSETS / "fig39_nuxel_3dgs_physics_proof.png"
    fig.savefig(out_p, dpi=210, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Rendered -> {out_p} ({out_p.stat().st_size / 1024:.1f} KiB)", flush=True)
    return out_p


def main() -> None:
    if (RES_DIR / "v26_scene_showdown_results.json").exists():
        render_fig38()
    if (RES_DIR / "v26_3dgs_physics_results.json").exists():
        render_fig39()


if __name__ == "__main__":
    main()
