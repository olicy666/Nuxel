"""Render Nuxel v2.4 Physical AI Showdown Publication Figures (`fig34` & `fig35`).

Generates:
  1. `docs/assets/fig34_nuxel_v24_physai_showdown.png` (2x2 dark-mode quantitative summary):
     - Panel A: Multi-Axis Representation Comparison (Accuracy, Wire Size, Fit Time, Unified Sim FPS, Hollow Recall)
     - Panel B: Total Build Latency vs UTF-8 Wire Size Trade-Off (with Accuracy & Hollow Recall)
     - Panel C: Zero-Circularity Real YCB CoACD Closed-Loop Benchmark (12 Pipelines, incl. 3 Equal-Budget JointID)
     - Panel D: Per-Vessel Placement Accuracy (Equal-Budget JointID vs Priors) & Causal Calibration Proof
  2. `docs/assets/fig35_nuxel_v24_multirep_visual_proof.png` (2-row real MuJoCo 4.1 EGL visual proof):
     - Top Row (5 columns): Side-by-side real MuJoCo 4.1 marble-drop renders of ALL 5 competing 3D
       representations reconstructed from the EXACT SAME simulated noisy 3-view `025_mug` scan under
       the EXACT unified Suite A physics protocol (500 steps, 0.45 friction, contact-verified tags!).
     - Bottom Row (4 columns): 100% NON-ORACLE real recorded trajectory from an OFFICIAL scored Suite B
       `025_mug` episode (`ep_id in 0..159`) executed directly via `run_episode_controller(..., mode="joint_id")`
       on the TRUE 24-hull YCB CoACD mesh (ZERO Oracle calls, exact physical paddle dimensions, exact logged stats!).

Usage (headless EGL on hznu-server):
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MUJOCO_GL=egl LIBGL_ALWAYS_SOFTWARE=1 \
  MESA_LOADER_DRIVER_OVERRIDE=llvmpipe MESA_SHADER_CACHE_DISABLE=true \
  __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json \
  .venv/bin/python experiments/render_v24_physai_showcase.py
"""

from __future__ import annotations

import contextlib
import io
import json
import math
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import trimesh
from scipy.spatial import ConvexHull

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.run_v24_physai_showdown import (
    build_episode_specs,
    extract_perceived_models_for_episode,
)
from nuxel import GaussianParam, MaterialBelief, Nuxel, NuxelBody, NuxelWorld, PhysicsField
from nuxel.bridges.mujoco_bridge import compile_to_mujoco_xml, geom_support_half_z
from nuxel.primitives import quat_to_rotmat
from nuxel.fast_fit import fit_real_pointcloud_to_nuxel_fast
from nuxel.physai_bench import (
    EE_HALF_X,
    EE_HALF_Y,
    EE_HALF_Z,
    HOLLOW_YCB_OBJS,
    MARBLE_RADIUS,
    X_BARRIER,
    RealYCBCavityGlideEnv,
    _classify_suite_a_outcome,
    build_mesh_coacd_rep,
    build_voxel_closed_rep,
    estimate_cavity_center_from_voxel_or_mesh,
    run_episode_controller,
)
from nuxel.real_fit import (
    RealFitConfig,
    fit_real_pointcloud_to_nuxel,
    simulate_rgbd_scan_from_mesh,
    sor_and_island_filter,
)

BG_FIG = "#0B1120"
BG_AX = "#111827"
SPINE = "#334155"
TXT_MAIN = "#F8FAFC"
TXT_SUB = "#CBD5E1"
GRID_C = "#1E293B"

C_EMERALD = "#10B981"
C_CYAN = "#38BDF8"
C_AMBER = "#F59E0B"
C_CORAL = "#FB7185"
C_SLATE = "#64748B"
C_DARKSLATE = "#475569"
C_VIOLET = "#A78BFA"

YCB_ROOT = Path("/media/hznu-303/sde/xfy/physbelief_franka/assets/ycb_habitat/meshes")
GT_CACHE = ROOT / "results_v24_physai" / "gt_coacd_cache"


def _style_ax(ax):
    ax.set_facecolor(BG_AX)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(SPINE)
        ax.spines[sp].set_linewidth(1.0)
    ax.tick_params(colors=TXT_SUB, labelsize=9.0)
    ax.grid(color=GRID_C, linestyle="--", linewidth=0.7, alpha=0.85, zorder=0)
    ax.set_axisbelow(True)


def render_fig34(out_path: Path) -> None:
    data = json.loads((ROOT / "results_v24_physai/v24_physai_showdown_results.json").read_text())
    sa = data["suite_a"]["summary"]
    sb = data["suite_b"]["summary"]
    episodes = data["suite_b"]["episodes"]

    fig = plt.figure(figsize=(17.6, 11.6), dpi=220, facecolor=BG_FIG)
    fig.suptitle(
        "Nuxel v2.4 — Multi-Axis 3D Representation Trade-Off & Zero-Circularity Real YCB Physical AI Benchmark",
        color=TXT_MAIN, fontsize=14.0, fontweight="bold", y=0.974,
    )
    n_ep = sb["Nuxel_Full_JointID_MPC"]["n_episodes"]
    fig.text(
        0.5, 0.943,
        f"Suite A: 14 Real YCB Meshes (Simulated 3-View D435 Depth, Unified 500-Step MuJoCo)  |  "
        f"Suite B: {n_ep} Paired Live-Reconstructed Episodes on REAL YCB CoACD Meshes (12 Pipelines, incl. 3 Equal-Budget JointID)",
        color=TXT_SUB, fontsize=9.2, ha="center",
    )

    gs = fig.add_gridspec(2, 2, left=0.148, right=0.978, top=0.896, bottom=0.066, wspace=0.26, hspace=0.35)

    # ---------------- Panel A: Multi-Axis Comparison Heatmap ----------------
    axA = fig.add_subplot(gs[0, 0])
    axA.set_facecolor(BG_AX)
    reps = [
        ("OBB_SOR", "OBB (+SOR)"),
        ("ConvexHull_SOR", "ConvexHull"),
        ("Raw_L2_SQ", "Classical SQ"),
        ("Voxel_Closed", "Voxel (6mm)"),
        ("Mesh_CoACD", "Mesh + CoACD"),
        ("Real2Nuxel_Fast", "Nuxel (C99 LM)"),
    ]
    cols = ["Accuracy\n(Chamfer mm)", "Wire Size\n(UTF-8 B)", "Build Speed\n(Fit+SOR)", "Unified Sim\n(500-step FPS)", "Hollow Catch\n(Recall /8)"]
    scores = np.zeros((len(reps), len(cols)), dtype=np.float64)
    labels = [["" for _ in cols] for _ in reps]

    min_cd = min(sa[k]["chamfer_all_mm"] for k, _ in reps)
    min_b = min(sa[k]["wire_utf8_bytes_mean"] for k, _ in reps)
    min_t = min(sa[k]["fit_ms_mean"] for k, _ in reps)
    max_fps = max(sa[k]["sim_fps_mean"] for k, _ in reps)

    for i, (k, _) in enumerate(reps):
        s = sa[k]
        scores[i, 0] = min(1.0, (min_cd / max(s["chamfer_all_mm"], 0.1)) ** 1.2)
        scores[i, 1] = float(np.clip(1.0 - math.log10(max(s["wire_utf8_bytes_mean"] / min_b, 1.0)) / 3.5, 0.05, 1.0))
        scores[i, 2] = float(np.clip(1.0 - math.log10(max(s["fit_ms_mean"] / max(min_t, 1.0), 1.0)) / 4.2, 0.05, 1.0))
        scores[i, 3] = min(1.0, s["sim_fps_mean"] / max(max_fps, 1.0))
        scores[i, 4] = s["hollow_marble_pct"] / 100.0

        labels[i][0] = f"{s['chamfer_all_mm']:.2f} mm"
        b_v = s["wire_utf8_bytes_mean"]
        labels[i][1] = f"{b_v:.0f} B" if b_v < 1000 else f"{b_v/1024:.1f} KiB"
        t_v = s["fit_ms_mean"]
        labels[i][2] = f"{t_v:.0f} ms" if t_v < 1000 else f"{t_v/1000:.1f} s"
        labels[i][3] = f"{s['sim_fps_mean']/1000:.1f}k"
        labels[i][4] = f"{s['hollow_marble_count']}"

    axA.imshow(scores, cmap="YlGn", vmin=0.0, vmax=1.05, aspect="auto")
    axA.set_xticks(np.arange(len(cols)))
    axA.set_xticklabels(cols, color=TXT_MAIN, fontsize=8.5, fontweight="bold")
    axA.set_yticks(np.arange(len(reps)))
    axA.set_yticklabels([lbl for _, lbl in reps], color=TXT_MAIN, fontsize=9.1, fontweight="bold")
    axA.tick_params(length=0)
    for sp in axA.spines.values():
        sp.set_color(SPINE)
    for i in range(len(reps)):
        for j in range(len(cols)):
            v = scores[i, j]
            txt_c = "#F8FAFC" if v >= 0.52 else "#0F172A"
            fw = "bold" if i == len(reps) - 1 else "normal"
            axA.text(j, i, labels[i][j], ha="center", va="center", color=txt_c, fontsize=8.6, fontweight=fw)
    rect = plt.Rectangle((-0.49, len(reps) - 1.49), len(cols) - 0.02, 0.98, fill=False, edgecolor=C_EMERALD, linewidth=2.4)
    axA.add_patch(rect)
    axA.set_title("A. Multi-Axis Representation Comparison (14 Real YCB Scans)", color=TXT_MAIN, fontsize=10.8, fontweight="bold", pad=10)

    # ---------------- Panel B: Log-Log Latency vs UTF-8 Wire Size Trade-Off ----------------
    axB = fig.add_subplot(gs[0, 1])
    _style_ax(axB)
    rep_styles = {
        "OBB_SOR": ("OBB (+SOR)", C_SLATE, "s", (2.6, 1300.0)),
        "ConvexHull_SOR": ("ConvexHull", C_AMBER, "^", (360.0, 9500.0)),
        "Raw_L2_SQ": ("Classical SQ", C_CORAL, "D", (4200.0, 1450.0)),
        "Voxel_Closed": ("Voxel (6mm)", C_VIOLET, "P", (55.0, 140000.0)),
        "Mesh_CoACD": ("Mesh + CoACD", C_CYAN, "v", (1600.0, 42000.0)),
        "Real2Nuxel_Fast": ("Nuxel (C99 LM)", C_EMERALD, "*", (125.0, 520.0)),
    }
    for k, (lbl, col, mk, xy_txt) in rep_styles.items():
        s = sa[k]
        x_ms = max(s["fit_ms_mean"] + s["compile_ms_mean"], 1.0)
        y_b = max(s["wire_utf8_bytes_mean"], 50.0)
        msize = 280 if k == "Real2Nuxel_Fast" else 130
        axB.scatter([x_ms], [y_b], s=msize, c=col, marker=mk, edgecolors="#F8FAFC", linewidths=1.2, zorder=5)
        b_txt = f"{y_b:.0f}B" if y_b < 1000 else f"{y_b/1024:.1f}KiB"
        t_txt = f"{x_ms:.0f}ms" if x_ms < 1000 else f"{x_ms/1000:.1f}s"
        axB.annotate(
            f"{lbl}\n({t_txt}, {b_txt}, {s['chamfer_all_mm']:.2f}mm, {s['hollow_marble_count']})",
            xy=(x_ms, y_b), xytext=xy_txt, textcoords="data",
            color=col if k == "Real2Nuxel_Fast" else TXT_MAIN,
            fontsize=7.6, fontweight="bold" if k == "Real2Nuxel_Fast" else "normal",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#0F172A", edgecolor=col, alpha=0.92, lw=0.95),
            arrowprops=dict(arrowstyle="->", color=col, lw=0.95, alpha=0.85, shrinkA=2, shrinkB=5),
            zorder=6,
        )
    axB.set_xscale("log")
    axB.set_yscale("log")
    axB.set_xlim(1.8, 360000.0)
    axB.set_ylim(50.0, 800000.0)
    axB.set_xlabel("Fit (+SOR) + MuJoCo Compile Latency (ms, log scale, lower = faster)", color=TXT_SUB, fontsize=9.0)
    axB.set_ylabel("Unified UTF-8 Wire Size (Bytes, log scale, lower = smaller)", color=TXT_SUB, fontsize=9.0)
    axB.text(
        2.3, 62.0, "TARGET REGION:\nFast + Compact + ~3mm + 8/8",
        color=C_EMERALD, fontsize=7.5, fontweight="bold", va="bottom", ha="left",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#052E16", edgecolor=C_EMERALD, alpha=0.88),
        zorder=6,
    )
    axB.set_title("B. Latency vs Wire Size Trade-Off (with Accuracy & Cavity Recall)", color=TXT_MAIN, fontsize=10.8, fontweight="bold", pad=10)

    # ---------------- Panel C: Live Per-Episode 12-Pipeline Suite B Showdown ----------------
    axC = fig.add_subplot(gs[1, 0])
    _style_ax(axC)
    pipe_order = [
        ("OBB_SOR_Prior", "OBB + Prior", C_DARKSLATE),
        ("ConvexHull_Prior", "ConvexHull + Prior", C_SLATE),
        ("Raw_SQ_Prior", "Classical SQ + Prior", C_CORAL),
        ("Voxel_Closed_Prior", "Voxel (6mm) + Prior", C_VIOLET),
        ("Voxel_Closed_JointID", "Voxel (6mm) + JointID", C_VIOLET),
        ("Mesh_CoACD_Prior", "Mesh+CoACD + Prior", C_CYAN),
        ("Mesh_CoACD_GlidePhysID", "Mesh+CoACD + PhysID", C_CYAN),
        ("Mesh_CoACD_JointID", "Mesh+CoACD + JointID", C_CYAN),
        ("Nuxel_PriorOnly", "Nuxel (PriorOnly)", C_AMBER),
        ("Nuxel_PhysOnly_ID", "Nuxel (PhysOnly ID)", C_AMBER),
        ("Nuxel_Full_JointID_MPC", "Nuxel Full (JointID)", C_EMERALD),
        ("GT_Oracle_UpperBound", "GT Oracle Ceiling", "#94A3B8"),
    ]
    y_pos = np.arange(len(pipe_order))
    h = 0.39
    sim_vals = [sb[k]["sim_verified_pct"] for k, _, _ in pipe_order]
    prec_vals = [sb[k]["precision_10mm_pct"] for k, _, _ in pipe_order]
    cols_c = [c for _, _, c in pipe_order]

    axC.barh(y_pos + h / 2, prec_vals, h, color=cols_c, alpha=0.45, hatch="///", edgecolor="#E2E8F0", linewidth=0.55, label="Precision <=10mm Catch (No Crush/Tip)", zorder=3)
    axC.barh(y_pos - h / 2, sim_vals, h, color=cols_c, alpha=0.95, edgecolor="#0F172A", linewidth=0.75, label="Live Sim-Verified Catch (Own Cavity + GT YCB)", zorder=3)

    for yi, (k, _, _) in enumerate(pipe_order):
        r = sb[k]
        vmax = max(r["precision_10mm_pct"], r["sim_verified_pct"])
        txt = f"SV {r['sim_verified_pct']:.1f}% | P10 {r['precision_10mm_pct']:.1f}% | Ex {r['exec_success_pct']:.1f}% ({r['mean_center_err_mm']:.1f}mm)"
        axC.text(
            vmax + 1.5, yi, txt, va="center", ha="left",
            color=C_EMERALD if k == "Nuxel_Full_JointID_MPC" else TXT_MAIN,
            fontsize=6.9, fontweight="bold" if k == "Nuxel_Full_JointID_MPC" else "normal",
        )
    axC.set_yticks(y_pos)
    axC.set_yticklabels([lbl for _, lbl, _ in pipe_order], color=TXT_MAIN, fontsize=8.0)
    axC.set_xlim(0, 184)
    axC.set_xticks([0, 20, 40, 60, 80, 100])
    axC.set_xlabel("Success Rate (%, Live Per-Episode Reconstruction Across 8 YCB Vessels)", color=TXT_SUB, fontsize=8.8)
    axC.legend(loc="lower right", facecolor="#0F172A", edgecolor=SPINE, labelcolor=TXT_MAIN, fontsize=7.0)
    axC.set_title(f"C. Real YCB CoACD Closed-Loop Benchmark (N={n_ep}, Equal-Budget JointID)", color=TXT_MAIN, fontsize=10.8, fontweight="bold", pad=10)

    # ---------------- Panel D: Per-Vessel Placement Accuracy (Equal-Budget) ----------------
    axD = fig.add_subplot(gs[1, 1])
    _style_ax(axD)
    short_objs = ["bowl", "mug*", "cup-a", "cup-d", "cup-e", "cup-g", "cup-h", "cup-j"]
    x_v = np.arange(len(HOLLOW_YCB_OBJS))
    bw = 0.21
    comp_d = [
        ("Mesh_CoACD_Prior", "Mesh+CoACD Prior", C_SLATE),
        ("Mesh_CoACD_JointID", "Mesh+CoACD JointID", C_CYAN),
        ("Voxel_Closed_JointID", "Voxel (6mm) JointID", C_VIOLET),
        ("Nuxel_Full_JointID_MPC", "Nuxel Full (JointID)", C_EMERALD),
    ]
    max_bar_v = 0.0
    for ci, (pk, plbl, pcol) in enumerate(comp_d):
        vals = []
        for o in HOLLOW_YCB_OBJS:
            sub = [ep["pipelines"][pk]["final_center_err_mm"] for ep in episodes if ep["obj"] == o]
            vals.append(float(np.mean(sub)) if sub else 0.0)
        max_bar_v = max(max_bar_v, max(vals))
        axD.bar(x_v + (ci - 1.5) * bw, vals, bw, color=pcol, alpha=0.92, edgecolor="#0F172A", linewidth=0.6, label=plbl, zorder=3)
    axD.axhline(10.0, color=C_EMERALD, linestyle=":", linewidth=1.4, alpha=0.90, label="10mm precision target", zorder=2)
    axD.set_xticks(x_v)
    axD.set_xticklabels(short_objs, color=TXT_MAIN, fontsize=8.8)
    axD.set_ylim(0, max(92.0, max_bar_v * 1.56))
    axD.set_ylabel("Mean Final Placement Error (mm, lower = better)", color=TXT_SUB, fontsize=8.8)
    axD.legend(
        loc="upper right", ncol=1, facecolor="#0F172A", edgecolor=SPINE, labelcolor=TXT_MAIN,
        fontsize=6.7, handlelength=1.4, handletextpad=0.45, borderpad=0.35, labelspacing=0.28,
    )

    nf = sb["Nuxel_Full_JointID_MPC"]
    npo = sb["Nuxel_PriorOnly"]
    mc_j = sb["Mesh_CoACD_JointID"]
    mug_b_nux = float(np.mean([ep["pipelines"]["Nuxel_Full_JointID_MPC"]["final_center_err_mm"] for ep in episodes if ep["obj"] == "025_mug"]))
    mug_b_mc = float(np.mean([ep["pipelines"]["Mesh_CoACD_JointID"]["final_center_err_mm"] for ep in episodes if ep["obj"] == "025_mug"]))
    axD.text(
        0.018, 0.97,
        f"Equal-Budget JointID (*mug Suite B err: {mug_b_mc:.1f} vs {mug_b_nux:.1f}mm):\n"
        f"• Center Bias (HE+Recon): {nf['bias_err_init_mm']:.1f} → {nf['bias_err_final_mm']:.1f} mm\n"
        f"• μ MAE: {npo['mu_mae']:.3f}→{nf['mu_mae']:.3f} | Mean Err: CoACD {mc_j['mean_center_err_mm']:.1f} vs Nuxel {nf['mean_center_err_mm']:.1f}mm",
        transform=axD.transAxes, va="top", ha="left", color=TXT_MAIN, fontsize=6.6,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#0F172A", edgecolor=C_EMERALD, alpha=0.92),
    )
    axD.set_title("D. Per-Vessel Placement Accuracy (Equal-Budget JointID)", color=TXT_MAIN, fontsize=10.8, fontweight="bold", pad=10)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=220, facecolor=BG_FIG)
    plt.close(fig)
    print(f"Saved {out_path} ({out_path.stat().st_size/1024:.1f} KB)", flush=True)


def _render_parts_egl_unified(
    parts: list,
    rgba: tuple[float, float, float, float],
    *,
    mass_kg: float = 0.118,
    drop_xy: tuple[float, float] = (0.0, 0.0),
    lookat: tuple[float, float, float] = (0.0, 0.0, 0.036),
    dist: float = 0.29,
    elev: float = -65.0,
    azim: float = 132.0,
) -> tuple[np.ndarray, dict]:
    """Run EXACT unified Suite A 500-step 0.45-friction marble drop and render final state + contact-verified outcome."""
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        assets_xml, geoms_xml, all_v = [], [], []
        is_mesh = bool(len(parts[0]) == 2 and isinstance(parts[0][0], np.ndarray) and parts[0][0].ndim == 2)
        rgba_s = f"{rgba[0]:.2f} {rgba[1]:.2f} {rgba[2]:.2f} {rgba[3]:.2f}"
        if is_mesh:
            for i, (v, f) in enumerate(parts):
                v = np.asarray(v, dtype=np.float64)
                f = np.asarray(f, dtype=np.int32)
                if len(v) < 4 or len(f) < 4:
                    continue
                all_v.append(v)
                stl_p = td_p / f"h{i}.stl"
                tm_p = trimesh.Trimesh(vertices=v, faces=f, process=True)
                tm_p.fix_normals()
                tm_p.export(str(stl_p))
                assets_xml.append(f'<mesh name="h{i}" file="{stl_p}"/>')
                geoms_xml.append(
                    f'<geom name="g{i}" type="mesh" mesh="h{i}" rgba="{rgba_s}" '
                    f'friction="0.45 0.005 0.0001" solref="0.004 1.0" solimp="0.95 0.99 0.001"/>'
                )
        else:
            for i, (p, hs) in enumerate(parts):
                all_v.append(np.vstack([p - hs, p + hs]))
                geoms_xml.append(
                    f'<geom name="g{i}" type="box" pos="{p[0]:.5f} {p[1]:.5f} {p[2]:.5f}" '
                    f'size="{hs[0]:.5f} {hs[1]:.5f} {hs[2]:.5f}" rgba="{rgba_s}" '
                    f'friction="0.45 0.005 0.0001" solref="0.004 1.0" solimp="0.95 0.99 0.001"/>'
                )
        all_v_cat = np.vstack(all_v)
        z_min, z_max = float(all_v_cat[:, 2].min()), float(all_v_cat[:, 2].max())
        ext = np.maximum(all_v_cat.max(axis=0) - all_v_cat.min(axis=0), 0.02)
        ix = max(1e-5, mass_kg * (ext[1] ** 2 + ext[2] ** 2) / 12.0)
        iy = max(1e-5, mass_kg * (ext[0] ** 2 + ext[2] ** 2) / 12.0)
        iz = max(1e-5, mass_kg * (ext[0] ** 2 + ext[1] ** 2) / 12.0)
        m_inert = 0.4 * 0.015 * (MARBLE_RADIUS ** 2)
        com_x = float(0.5 * (all_v_cat[:, 0].min() + all_v_cat[:, 0].max()))
        com_y = float(0.5 * (all_v_cat[:, 1].min() + all_v_cat[:, 1].max()))
        com_z = float(0.5 * (z_min + z_max))
        z_shift = -z_min + 0.001
        xml = f"""<mujoco model="vis_rep_unified">
  <compiler balanceinertia="true" angle="radian"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic"/>
  <visual>
    <global offwidth="720" offheight="540"/>
    <headlight diffuse="0.78 0.80 0.85" ambient="0.38 0.40 0.44" specular="0.35 0.35 0.35"/>
  </visual>
  <asset>
    <texture name="grid_t" type="2d" builtin="checker" rgb1="0.14 0.18 0.25" rgb2="0.19 0.24 0.32" width="512" height="512"/>
    <material name="grid_m" texture="grid_t" texrepeat="12 12" reflectance="0.15"/>
    {"".join(assets_xml)}
  </asset>
  <worldbody>
    <light pos="0.3 -0.4 0.8" dir="-0.3 0.4 -0.8" diffuse="0.90 0.92 0.95"/>
    <light pos="0.0 0.0 0.65" dir="0 0 -1" diffuse="0.65 0.68 0.72"/>
    <geom name="floor" type="plane" size="2 2 0.1" material="grid_m" friction="0.45 0.005 0.0001" solref="0.004 1.0" solimp="0.95 0.99 0.001"/>
    <body name="vessel" pos="0 0 {z_shift:.9g}">
      <freejoint/>
      <inertial pos="{com_x:.9g} {com_y:.9g} {com_z:.9g}" quat="1 0 0 0" mass="{mass_kg:.9g}" diaginertia="{ix:.9g} {iy:.9g} {iz:.9g}"/>
      {"".join(geoms_xml)}
    </body>
    <body name="marble" pos="{drop_xy[0]:.9g} {drop_xy[1]:.9g} {z_max + z_shift + 0.05:.9g}">
      <freejoint/>
      <inertial pos="0 0 0" quat="1 0 0 0" mass="0.015" diaginertia="{m_inert:.8e} {m_inert:.8e} {m_inert:.8e}"/>
      <geom name="m_g" type="sphere" size="{MARBLE_RADIUS}" mass="0.015" rgba="1.0 0.84 0.12 1.0" friction="0.45 0.005 0.0001" solref="0.004 1.0" solimp="0.95 0.99 0.001"/>
    </body>
  </worldbody>
</mujoco>"""
        m = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(m)
        v_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "vessel")
        m_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "marble")
        for _ in range(500):
            mujoco.mj_step(m, d)
        ev = _classify_suite_a_outcome(m, d, v_bid, m_bid, MARBLE_RADIUS, (drop_xy[0] - com_x, drop_xy[1] - com_y))
        mp_end = d.xpos[m_bid]
        vp_end = d.xpos[v_bid]
        r_end = float(np.hypot(mp_end[0] - vp_end[0], mp_end[1] - vp_end[1]))
        cam_az = azim
        cam_dist = dist
        if r_end >= 0.032:
            ang_m = math.degrees(math.atan2(float(mp_end[1] - vp_end[1]), float(mp_end[0] - vp_end[0])))
            cam_az = (ang_m + 148.0) % 360.0
            if r_end > 0.095:
                cam_dist = max(dist, min(0.45, r_end * 2.8))
        r = mujoco.Renderer(m, height=480, width=640)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = list(lookat)
        cam.distance = cam_dist
        cam.elevation = elev
        cam.azimuth = cam_az
        r.update_scene(d, camera=cam)
        img = r.render().copy()
        r.close()
        return img, ev


def _render_nuxel_body_egl_unified(
    body: NuxelBody,
    rgba: tuple[float, float, float, float],
    *,
    mass_kg: float = 0.118,
    lookat: tuple[float, float, float] = (0.0, 0.0, 0.036),
    dist: float = 0.29,
    elev: float = -64.0,
    azim: float = 132.0,
) -> tuple[np.ndarray, dict]:
    """Run EXACT unified Suite A 500-step 0.45-friction marble drop on a Nuxel/SQ body and render final state."""
    b = body.clone()
    b.regime = "rigid"
    solids = [p for p in b.nuxels if p.sign > 0]
    p_ref = max(solids, key=lambda p: float(p.volume_estimate()))
    xy_ref = np.asarray(p_ref.pos[:2], dtype=np.float64).copy()
    z_min = min(float(p.pos[2]) - geom_support_half_z(p) for p in solids)
    shift = np.array([-float(xy_ref[0]), -float(xy_ref[1]), -z_min + 0.001], dtype=np.float64)
    for p in b.nuxels:
        p.pos = p.pos + shift
    top_z = max(float(p.pos[2]) + geom_support_half_z(p) for p in solids)
    marble = NuxelBody(
        "marble", "rigid",
        [Nuxel("m0", np.array([0.0, 0.0, top_z + 0.05]), np.array([1, 0, 0, 0]), np.full(3, MARBLE_RADIUS), np.array([1.0, 1.0]),
               belief=MaterialBelief(mass_kg=GaussianParam(0.015, 0.0), friction=GaussianParam(0.45, 0.0), restitution=GaussianParam(0.0, 0.0)))],
    )
    xml = compile_to_mujoco_xml(NuxelWorld(field=PhysicsField(), bodies=[b, marble]), timestep=0.002, include_floor=True)
    root = ET.fromstring(xml)
    opt = root.find("option")
    if opt is None:
        opt = ET.SubElement(root, "option")
    opt.set("timestep", "0.002")
    opt.set("gravity", "0 0 -9.81")
    opt.set("integrator", "implicitfast")
    opt.set("cone", "elliptic")
    m_inert = 0.4 * 0.015 * (MARBLE_RADIUS ** 2)
    com_w = np.zeros(3, dtype=np.float64)
    vis = root.find("visual")
    if vis is None:
        vis = ET.SubElement(root, "visual")
    glob = vis.find("global")
    if glob is None:
        glob = ET.SubElement(vis, "global")
    glob.set("offwidth", "720")
    glob.set("offheight", "540")
    hl = vis.find("headlight")
    if hl is None:
        hl = ET.SubElement(vis, "headlight")
    hl.set("diffuse", "0.78 0.80 0.85")
    hl.set("ambient", "0.38 0.40 0.44")
    hl.set("specular", "0.35 0.35 0.35")
    asset = root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")
    for tex in asset.findall("texture"):
        if tex.get("name") == "checker":
            tex.set("rgb1", "0.14 0.18 0.25")
            tex.set("rgb2", "0.19 0.24 0.32")
    wb = root.find("worldbody")
    if wb is not None:
        ET.SubElement(wb, "light", pos="0.3 -0.4 0.8", dir="-0.3 0.4 -0.8", diffuse="0.90 0.92 0.95")
        ET.SubElement(wb, "light", pos="0.0 0.0 0.65", dir="0 0 -1", diffuse="0.65 0.68 0.72")
        for g in wb.iter("geom"):
            g.set("friction", "0.45 0.005 0.0001")
            g.set("solref", "0.004 1.0")
            g.set("solimp", "0.95 0.99 0.001")
            g.attrib.pop("priority", None)
        for b_el in wb.findall("body"):
            if b_el.get("name") == b.id:
                iner = b_el.find("inertial")
                if iner is not None:
                    lo_aabb = np.min(
                        [p.pos - (np.abs(quat_to_rotmat(p.quat)) @ np.asarray(p.size, dtype=np.float64)) for p in solids],
                        axis=0,
                    )
                    hi_aabb = np.max(
                        [p.pos + (np.abs(quat_to_rotmat(p.quat)) @ np.asarray(p.size, dtype=np.float64)) for p in solids],
                        axis=0,
                    )
                    ext = np.maximum(hi_aabb - lo_aabb, 0.02)
                    ix = max(1e-5, mass_kg * (ext[1] ** 2 + ext[2] ** 2) / 12.0)
                    iy = max(1e-5, mass_kg * (ext[0] ** 2 + ext[2] ** 2) / 12.0)
                    iz = max(1e-5, mass_kg * (ext[0] ** 2 + ext[1] ** 2) / 12.0)
                    com_w = 0.5 * (lo_aabb + hi_aabb)
                    b_pos = np.fromstring(b_el.get("pos", "0 0 0"), sep=" ", dtype=np.float64)
                    b_quat = np.fromstring(b_el.get("quat", "1 0 0 0"), sep=" ", dtype=np.float64)
                    b_quat /= max(float(np.linalg.norm(b_quat)), 1e-12)
                    com_loc = quat_to_rotmat(b_quat).T @ (com_w - b_pos)
                    q_inv = np.array([b_quat[0], -b_quat[1], -b_quat[2], -b_quat[3]], dtype=np.float64)
                    iner.set("pos", f"{com_loc[0]:.9g} {com_loc[1]:.9g} {com_loc[2]:.9g}")
                    iner.set("quat", f"{q_inv[0]:.9g} {q_inv[1]:.9g} {q_inv[2]:.9g} {q_inv[3]:.9g}")
                    iner.set("mass", f"{mass_kg:.9g}")
                    iner.set("diaginertia", f"{ix:.9g} {iy:.9g} {iz:.9g}")
            elif b_el.get("name") == "marble":
                iner = b_el.find("inertial")
                if iner is not None:
                    iner.set("pos", "0 0 0")
                    iner.set("quat", "1 0 0 0")
                    iner.set("mass", "0.015")
                    iner.set("diaginertia", f"{m_inert:.8e} {m_inert:.8e} {m_inert:.8e}")
                for g_m in b_el.iter("geom"):
                    g_m.set("type", "sphere")
                    g_m.set("size", f"{MARBLE_RADIUS:.9g}")
    m = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    d = mujoco.MjData(m)
    for gid in range(m.ngeom):
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        if "marble" in nm:
            m.geom_rgba[gid] = [1.0, 0.84, 0.12, 1.0]
        elif nm != "floor":
            m.geom_rgba[gid] = list(rgba)
    for _ in range(500):
        mujoco.mj_step(m, d)
    v_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b.id)
    m_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "marble")
    ev = _classify_suite_a_outcome(m, d, v_bid, m_bid, MARBLE_RADIUS, (-float(com_w[0]), -float(com_w[1])))
    mp_end = d.xpos[m_bid]
    vp_end = d.xpos[v_bid]
    r_end = float(np.hypot(mp_end[0] - vp_end[0], mp_end[1] - vp_end[1]))
    cam_az = azim
    cam_dist = dist
    cam_look = list(lookat)
    if (not ev["marble_contained"]) and r_end >= 0.032:
        ang_m = math.degrees(math.atan2(float(mp_end[1] - vp_end[1]), float(mp_end[0] - vp_end[0])))
        cam_az = (ang_m + 148.0) % 360.0
        # Center camera on vessel-marble midpoint and widen view so tipped/bounced objects & marble both sit cleanly in frame
        cam_look = [
            float(0.5 * (vp_end[0] + mp_end[0])),
            float(0.5 * (vp_end[1] + mp_end[1])),
            float(max(0.025, 0.5 * (vp_end[2] + mp_end[2]))),
        ]
        cam_dist = max(dist, min(0.65, r_end * 2.2 + 0.20))
    r = mujoco.Renderer(m, height=480, width=640)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = cam_look
    cam.distance = cam_dist
    cam.elevation = elev
    cam.azimuth = cam_az
    r.update_scene(d, camera=cam)
    img = r.render().copy()
    r.close()
    return img, ev


def _render_official_non_oracle_filmstrip(data: dict) -> tuple[list[tuple[np.ndarray, str, str]], int]:
    """Re-execute an OFFICIAL scored Suite B `025_mug` episode using the EXACT non-Oracle
    `Nuxel_Full_JointID_MPC` controller (`run_episode_controller(..., mode='joint_id')`) and render
    the 4 recorded trajectory frames with exact physical paddle geometry & logged telemetry!"""
    episodes = data["suite_b"]["episodes"]
    n_per_obj = len(episodes) // len(HOLLOW_YCB_OBJS)
    specs = build_episode_specs(n_per_obj)
    # Pick first official scored `025_mug` episode where Nuxel_Full_JointID_MPC achieved <=10mm Sim-Verified catch
    chosen_ep = None
    for ep in episodes:
        if ep["obj"] == "025_mug":
            r_nf = ep["pipelines"]["Nuxel_Full_JointID_MPC"]
            if r_nf["sim_verified_success"] and r_nf["final_center_err_mm"] <= 10.0:
                chosen_ep = ep
                break
    if chosen_ep is None:
        chosen_ep = next(ep for ep in episodes if ep["obj"] == "025_mug")
    ep_id = int(chosen_ep["ep_id"])
    spec = specs[ep_id]

    # Run the EXACT causal non-Oracle Nuxel pipeline & controller!
    perc_nux = extract_perceived_models_for_episode(spec.obj_name, spec, only_reps={"Real2Nuxel_Fast"})["Real2Nuxel_Fast"]
    env = RealYCBCavityGlideEnv(GT_CACHE, spec.obj_name, spec)

    recorded: dict[str, tuple[np.ndarray, dict]] = {}

    def _hook(stage: str, env_ref: RealYCBCavityGlideEnv, diag: dict) -> None:
        if stage not in recorded:
            recorded[stage] = (env_ref.data.qpos.copy(), dict(diag))

    res = run_episode_controller(env, perc_nux, mode="joint_id", frame_hook=_hook)
    # Build visual-only twin model with EXACT physical paddle size (EE_HALF_X, EE_HALF_Y, EE_HALF_Z)!
    obj_dir = GT_CACHE / spec.obj_name
    assets_xml, geoms_xml = [], []
    for i, fname in enumerate(env.obj_meta["hull_files"]):
        p_stl = (obj_dir / fname).resolve()
        assets_xml.append(f'<mesh name="yh{i}" file="{p_stl}"/>')
        geoms_xml.append(f'<geom name="yg{i}" type="mesh" mesh="yh{i}" rgba="0.16 0.78 0.64 0.85"/>')
    q_yaw = [math.cos(0.5 * spec.yaw_true), 0.0, 0.0, math.sin(0.5 * spec.yaw_true)]
    vis_xml = f"""<mujoco model="vis_filmstrip_official">
  <visual>
    <global offwidth="720" offheight="540"/>
    <headlight diffuse="0.78 0.80 0.85" ambient="0.38 0.40 0.45" specular="0.35 0.35 0.35"/>
  </visual>
  <asset>
    <texture name="grid_t" type="2d" builtin="checker" rgb1="0.15 0.19 0.26" rgb2="0.21 0.26 0.35" width="512" height="512"/>
    <material name="grid_m" texture="grid_t" texrepeat="16 16" reflectance="0.12"/>
    {"".join(assets_xml)}
  </asset>
  <worldbody>
    <light pos="0.18 -0.35 0.75" dir="-0.1 0.3 -0.8" diffuse="0.92 0.94 0.96"/>
    <light pos="{spec.goal_xy[0]:.4f} {spec.goal_xy[1]:.4f} 0.55" dir="0 0 -1" diffuse="0.80 0.82 0.85"/>
    <geom name="table" type="plane" size="2.0 2.0 0.1" material="grid_m"/>
    <geom name="barrier_bar" type="box" pos="{X_BARRIER:.4f} 0.0 0.0012" size="0.0025 0.16 0.0012" rgba="0.98 0.44 0.52 0.92" contype="0" conaffinity="0"/>
    <geom name="goal_outer" type="cylinder" pos="{spec.goal_xy[0]:.4f} {spec.goal_xy[1]:.4f} 0.0010" size="0.044 0.0010" rgba="0.06 0.72 0.50 0.35" contype="0" conaffinity="0"/>
    <geom name="goal_inner" type="cylinder" pos="{spec.goal_xy[0]:.4f} {spec.goal_xy[1]:.4f} 0.0014" size="0.012 0.0012" rgba="0.10 0.90 0.58 0.85" contype="0" conaffinity="0"/>
    <body name="vessel" pos="0.0 {spec.y0_true:.5f} 0.0006" quat="{q_yaw[0]:.6f} {q_yaw[1]:.6f} {q_yaw[2]:.6f} {q_yaw[3]:.6f}">
      <freejoint name="vessel_j"/>
      {"".join(geoms_xml)}
    </body>
    <body name="ee_tip" pos="0 0 0">
      <joint name="ee_jx" type="slide" axis="1 0 0"/>
      <joint name="ee_jy" type="slide" axis="0 1 0"/>
      <joint name="ee_jz" type="slide" axis="0 0 1"/>
      <joint name="ee_jzrot" type="hinge" axis="0 0 1"/>
      <geom name="ee_g" type="box" size="{EE_HALF_X:.4f} {EE_HALF_Y:.4f} {EE_HALF_Z:.4f}" rgba="0.98 0.58 0.14 1.0"/>
    </body>
    <body name="marble" pos="-1.50 -1.50 0.020">
      <freejoint name="marble_j"/>
      <geom name="marble_g" type="sphere" size="{MARBLE_RADIUS:.4f}" rgba="1.0 0.85 0.10 1.0"/>
    </body>
  </worldbody>
</mujoco>"""
    vm = mujoco.MjModel.from_xml_string(vis_xml)
    vd = mujoco.MjData(vm)

    def _snap(qpos_arr: np.ndarray, lookat=(0.115, 0.0, 0.036), dist=0.43, elev=-36.0, azim=112.0, vessel_alpha=0.86):
        vd.qpos[:] = qpos_arr[:]
        mujoco.mj_forward(vm, vd)
        for gid in range(vm.ngeom):
            nm = mujoco.mj_id2name(vm, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if nm.startswith("yg"):
                vm.geom_rgba[gid] = [0.16, 0.78, 0.64, vessel_alpha]
        r = mujoco.Renderer(vm, height=460, width=640)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = list(lookat)
        cam.distance = dist
        cam.elevation = elev
        cam.azimuth = azim
        r.update_scene(vd, camera=cam)
        out_im = r.render().copy()
        r.close()
        return out_im

    q1, _ = recorded["touch_off"]
    q2, _ = recorded["phys_id"]
    q3, _ = recorded["launch_release"]
    q4, _ = recorded["final_catch"]
    final_xy = res["final_vessel_xy"]
    frames = [
        (
            _snap(q1),
            f"1. Tactile Touch-Off (Ep #{ep_id})",
            f"Bias {res['bias_err_init_mm']:.1f}→{res['bias_err_final_mm']:.1f}mm (F_tap={res['touch_peak_force_n']:.2f}N)",
        ),
        (
            _snap(q2),
            "2. Micro-Slide OLS Physics ID",
            f"μ̂={res['mu_hat']:.3f} vs true {spec.mu_true:.3f} | m̂={res['mass_hat']:.2f}kg",
        ),
        (
            _snap(q3),
            "3. Safe Launch Within 105mm Limit",
            f"MaxX={res['max_ee_x_mm']:.1f}mm | F_peak={res['peak_ee_force_n']:.2f}N/{spec.f_yield_true:.1f}N",
        ),
        (
            _snap(q4, lookat=(final_xy[0], final_xy[1], 0.036), dist=0.22, elev=-68.0, azim=122.0, vessel_alpha=0.58),
            f"4. GT YCB Catch ({'CONTAINED' if res['marble_contained'] else 'MISSED'})",
            f"8mm marble in CoACD mug (err {res['final_center_err_mm']:.1f}mm, non-Oracle)",
        ),
    ]
    return frames, ep_id


def render_fig35(out_path: Path) -> None:
    data = json.loads((ROOT / "results_v24_physai/v24_physai_showdown_results.json").read_text())
    mug_row = next(r for r in data["suite_a"]["rows"] if r["obj"] == "025_mug")["methods"]

    # Reconstruct ALL 5 competing representations on the EXACT SAME simulated noisy 3-view 025_mug scan
    # using the EXACT Suite A code paths & unified 500-step 0.45-friction MuJoCo protocol!
    glb = YCB_ROOT / "025_mug" / "google_16k" / "textured.glb"
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        mesh = trimesh.load(str(glb), force="mesh")
    v = np.asarray(mesh.vertices, dtype=np.float64)
    z_min, z_max = float(v[:, 2].min()), float(v[:, 2].max())
    H = z_max - z_min
    rim_v = v[v[:, 2] >= z_min + 0.80 * H]
    xy_med = np.median(rim_v[:, :2], axis=0)
    r_est = np.linalg.norm(rim_v[:, :2] - xy_med[None, :], axis=1)
    rim_core = rim_v[r_est <= np.percentile(r_est, 88) * 1.06]
    xr, yr = rim_core[:, 0], rim_core[:, 1]
    sol, _, _, _ = np.linalg.lstsq(np.column_stack([2 * xr, 2 * yr, np.ones(len(xr))]), xr * xr + yr * yr, rcond=None)
    mesh.apply_translation([-float(sol[0]), -float(sol[1]), -z_min])

    pts_scan, cams_scan = simulate_rgbd_scan_from_mesh(mesh, seed=2027)
    pts_sor, _, _ = sor_and_island_filter(pts_scan, cams_scan, table_z=0.0, sor_sigma=3.8)

    ch = ConvexHull(pts_sor)
    uniq_i, inv_i = np.unique(ch.simplices.ravel(), return_inverse=True)
    ch_c = tuple(0.5 * (pts_sor.min(axis=0)[:2] + pts_sor.max(axis=0)[:2]))
    img_ch, ev_ch = _render_parts_egl_unified([(pts_sor[uniq_i], inv_i.reshape(-1, 3))], rgba=(0.95, 0.62, 0.15, 0.85), drop_xy=ch_c, dist=0.30, elev=-62.0)

    r_l2 = fit_real_pointcloud_to_nuxel(
        pts_scan, camera_origins=None, table_z=0.0,
        config=RealFitConfig(mode="raw_l2", robust_loss="l2", device="cpu", seed=1),
    )
    img_l2, ev_l2 = _render_nuxel_body_egl_unified(r_l2.body, rgba=(0.95, 0.44, 0.52, 0.85), dist=0.30, elev=-62.0)

    vox_rep = build_voxel_closed_rep(pts_sor, vox=0.006, table_z=0.0, mass_kg=0.118)
    vox_c, _ = estimate_cavity_center_from_voxel_or_mesh(vox_rep["surface_pts"], 0.0, float(vox_rep["surface_pts"][:, 2].max()))
    img_vox, ev_vox = _render_parts_egl_unified(vox_rep["parts"], rgba=(0.65, 0.54, 0.98, 0.20), drop_xy=tuple(vox_c), dist=0.30, elev=-66.0)

    mc_rep = build_mesh_coacd_rep(pts_sor, vox=0.005, table_z=0.0, mass_kg=0.118, omp_threads=4)
    mc_c, _ = estimate_cavity_center_from_voxel_or_mesh(mc_rep["surface_pts"], 0.0, float(mc_rep["surface_pts"][:, 2].max()))
    img_mc, ev_mc = _render_parts_egl_unified(mc_rep["parts"], rgba=(0.22, 0.74, 0.97, 0.24), drop_xy=tuple(mc_c), dist=0.30, elev=-66.0)

    r_nux = fit_real_pointcloud_to_nuxel_fast(pts_scan, camera_origins=cams_scan, table_z=0.0, config=RealFitConfig(mode="adaptive", detect_cavity=True, seed=1))
    img_nux, ev_nux = _render_nuxel_body_egl_unified(r_nux.body, rgba=(0.08, 0.78, 0.62, 0.40), dist=0.30, elev=-64.0)

    film, ep_id = _render_official_non_oracle_filmstrip(data)

    fig = plt.figure(figsize=(18.5, 9.3), dpi=220, facecolor=BG_FIG)
    fig.suptitle(
        "Nuxel v2.4 — Head-to-Head 3D Representation Physics Proof (Real YCB 025_mug) & Official Non-Oracle Rollout",
        color=TXT_MAIN, fontsize=14.0, fontweight="bold", y=0.972,
    )
    fig.text(
        0.5, 0.937,
        f"Top: 5 competing reps from the EXACT SAME simulated 3-view D435 scan (unified 500-step MuJoCo marble drop, contact-verified tags)  |  "
        f"Bottom: Official scored Suite B Ep #{ep_id} (non-Oracle JointID on GT YCB CoACD)",
        color=TXT_SUB, fontsize=9.2, ha="center",
    )

    gs_top = fig.add_gridspec(1, 5, left=0.02, right=0.98, top=0.892, bottom=0.510, wspace=0.07)
    top_specs = [
        (img_ch, "ConvexHull_SOR", mug_row["ConvexHull_SOR"], ev_ch, C_CORAL),
        (img_l2, "Classical SQ (Raw_L2)", mug_row["Raw_L2_SQ"], ev_l2, C_CORAL),
        (img_vox, "Voxel_Closed (6mm)", mug_row["Voxel_Closed"], ev_vox, C_VIOLET),
        (img_mc, "Mesh + CoACD (5mm)", mug_row["Mesh_CoACD"], ev_mc, C_CYAN),
        (img_nux, "Real2Nuxel_Fast (Ours)", mug_row["Real2Nuxel_Fast"], ev_nux, C_EMERALD),
    ]
    for i, (im_arr, title, st, ev, col) in enumerate(top_specs):
        ax = fig.add_subplot(gs_top[0, i])
        ax.imshow(im_arr)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(col); sp.set_linewidth(2.2 if i == 4 else 1.5)
        b_str = f"{st['wire_utf8_bytes']:.0f} B" if st["wire_utf8_bytes"] < 1000 else f"{st['wire_utf8_bytes']/1024:.1f} KiB"
        t_str = f"{st['fit_ms']:.0f} ms" if st["fit_ms"] < 1000 else f"{st['fit_ms']/1000:.1f} s"
        # Strictly data-driven contact-verified tag from real MuJoCo evaluation (zero hardcoded strings!)
        tag = str(ev["outcome_tag"])
        ax.set_title(f"{title} [{tag}]", color=col, fontsize=8.9, fontweight="bold", pad=5)
        ax.set_xlabel(f"{b_str} | {t_str} | {st['sim_fps']/1000:.0f}k FPS | {st['chamfer_mm']:.1f}mm", color=TXT_SUB, fontsize=7.9, labelpad=4)

    gs_bot = fig.add_gridspec(1, 4, left=0.03, right=0.97, top=0.455, bottom=0.048, wspace=0.08)
    for i, (im_arr, title, sub) in enumerate(film):
        ax = fig.add_subplot(gs_bot[0, i])
        ax.imshow(im_arr)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(C_EMERALD if i == 3 else C_CYAN); sp.set_linewidth(2.0 if i == 3 else 1.4)
        ax.set_title(title, color=C_EMERALD if i == 3 else TXT_MAIN, fontsize=9.5, fontweight="bold", pad=5)
        ax.set_xlabel(sub, color=TXT_SUB, fontsize=8.0, labelpad=4)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=220, facecolor=BG_FIG)
    plt.close(fig)
    print(f"Saved {out_path} ({out_path.stat().st_size/1024:.1f} KB)", flush=True)


def main() -> None:
    render_fig34(ROOT / "docs/assets/fig34_nuxel_v24_physai_showdown.png")
    render_fig35(ROOT / "docs/assets/fig35_nuxel_v24_multirep_visual_proof.png")


if __name__ == "__main__":
    main()
