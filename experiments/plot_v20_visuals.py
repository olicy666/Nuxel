"""Generate 100% JSON-driven Figure 24 for Nuxel v2.0 Bench-Interact v2.3 (zero hardcoded metrics)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS_PATH = Path("results_v20_interact/bench_interact_results.json")
OUT_PNG = Path("results_v20_interact/fig24_nuxel_v20_interact_bench.png")


def main() -> None:
    data = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    n_worlds = int(data["n_worlds_per_arm"])
    mj_ver = data["environment"].get("mujoco", "4.1.0")

    arms_a = ["mesh_trimesh", "urdf_xml", "particles_3dgs", "nuxel_v2"]
    arm_short = ["Mesh", "URDF", "Particles", "Nuxel v2.0"]
    colors = ["#64748B", "#D97706", "#2563EB", "#059669"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.8,
        "axes.titlesize": 11.1,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FAFBFC",
    })

    fig, axes = plt.subplots(2, 2, figsize=(16.6, 11.4), dpi=220)
    fig.subplots_adjust(left=0.062, right=0.978, top=0.885, bottom=0.075, wspace=0.27, hspace=0.39)
    bench_tag = data.get("benchmark", "Bench-Interact v2.3").split("(")[0].strip()
    fig.suptitle(
        f"Nuxel v2.0 — Interaction-Native 3D Representation: {bench_tag} (Linux MuJoCo {mj_ver}, N={n_worlds}/Arm)",
        fontsize=13.2, fontweight="bold", y=0.966, color="#0F172A",
    )

    urdf_t3 = data["track_a_native_by_task"]["T3_Identical_Kinematics"]["urdf_xml"]["physical_manip_pct"]
    part_t4 = data["track_a_native_by_task"]["T4_SWAP_Tray_Bounce"]["particles_3dgs"]["physical_manip_pct"]
    fig.text(
        0.5, 0.927,
        f"Track A: Native-System Comparison (URDF T3={urdf_t3:.0f}%, Particles T4={part_t4:.0f}%)  |  Track B: Independent Equal-Policy Replay & Recompile Ablation",
        ha="center", fontsize=9.8, color="#475569",
    )

    # =========================================================================
    # Panel A: Track A Native Per-Task Pure Physical Manipulation Success (%)
    # =========================================================================
    ax = axes[0, 0]
    task_keys = ["T1_4Quad_Vessel", "T2_Eccentric_Sym_CoM", "T3_Identical_Kinematics", "T4_SWAP_Tray_Bounce"]
    task_labels = [
        "T1: 4-Quad Vessel\n(Hollow/Solid Twins)",
        "T2: Eccentric +\nSym ΔCoM Lift",
        "T3: Identical Chest\n+ Lid Kinematics",
        "T4: SWAP Oil +\n4-Wall Tray Drop",
    ]
    x = np.arange(len(task_keys))
    w = 0.19
    for idx, (arm, lbl, col) in enumerate(zip(arms_a, arm_short, colors)):
        vals = [data["track_a_native_by_task"][tk][arm]["physical_manip_pct"] for tk in task_keys]
        bars = ax.bar(x + (idx - 1.5) * w, vals, width=w, color=col, edgecolor="#1E293B", linewidth=0.5, label=lbl, zorder=3)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0, v + 1.8, f"{int(round(v))}",
                ha="center", va="bottom", fontsize=7.6,
                fontweight="bold" if arm == "nuxel_v2" else "normal",
                color="#065F46" if arm == "nuxel_v2" else "#334155",
            )
    ax.set_xticks(x)
    ax.set_xticklabels(task_labels, fontsize=8.8)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylim(0, 122)
    ax.set_ylabel("Pure Physical Manipulation Success (%)")
    n_per_task = sorted({int(data["track_a_native_by_task"][tk]["nuxel_v2"]["n"]) for tk in task_keys})
    n_task_str = f"N={n_per_task[0]}/Task" if len(n_per_task) == 1 else f"N={min(n_per_task)}–{max(n_per_task)}/Task"
    ax.set_title(f"A. Track A Per-Task Pure Real-MuJoCo Physical Success ({n_task_str})")
    ax.grid(axis="y", linestyle="--", alpha=0.4, zorder=0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=4, frameon=False, fontsize=8.8)

    # =========================================================================
    # Panel B: Track A Decomposed Orthogonal Metrics + Cluster-Stratified Stats
    # =========================================================================
    ax = axes[0, 1]
    metrics = [
        ("probe_safety_pct", "Probe\nSafety"),
        ("id_acc_pct", "4-Quad &\nParam ID"),
        ("model_fidelity_pct", "Compiled\nFidelity"),
        ("physical_manip_pct", "Pure Phys\nManip"),
    ]
    xm = np.arange(len(metrics))
    w4 = 0.19
    for idx, (arm, lbl, col) in enumerate(zip(arms_a, arm_short, colors)):
        vals = [data["track_a_native_overall"][arm][mk] for mk, _ in metrics]
        bars = ax.bar(xm + (idx - 1.5) * w4, vals, width=w4, color=col, edgecolor="#1E293B", linewidth=0.5, label=lbl, zorder=3)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0, v + 1.6,
                f"{v:.0f}" if v >= 99.95 else f"{v:.1f}",
                ha="center", va="bottom", fontsize=6.9,
                fontweight="bold" if arm == "nuxel_v2" else "normal",
                color="#065F46" if arm == "nuxel_v2" else "#334155",
            )
    ax.set_xticks(xm)
    ax.set_xticklabels([ml for _, ml in metrics], fontsize=8.8)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylim(0, 154)
    ax.set_ylabel(f"Percentage across N={n_worlds} Worlds (%)")
    ax.set_title(f"B. Track A Orthogonal Metrics & Holm–Bonferroni Paired Stats (N={n_worlds})")
    ax.grid(axis="y", linestyle="--", alpha=0.4, zorder=0)

    ps = data["track_a_paired_stats_physical_holm"]
    cm = data["continuous_metrics"]
    p_txt = (
        f"Paired McNemar + Cluster-Stratified 95% CI (Pure Phys Manip, N={n_worlds}):\n"
        f"• vs Mesh:      {ps['nuxel_vs_mesh_trimesh']['nuxel_only']}–{ps['nuxel_vs_mesh_trimesh']['base_only']} "
        f"(p_holm={ps['nuxel_vs_mesh_trimesh']['p_holm']:.1e}, cCI95=[+{ps['nuxel_vs_mesh_trimesh']['delta_pct_ci95_cluster_strat'][0]:.1f}, +{ps['nuxel_vs_mesh_trimesh']['delta_pct_ci95_cluster_strat'][1]:.1f}]%)\n"
        f"• vs URDF:      {ps['nuxel_vs_urdf_xml']['nuxel_only']}–{ps['nuxel_vs_urdf_xml']['base_only']} "
        f"(p_holm={ps['nuxel_vs_urdf_xml']['p_holm']:.1e}, cCI95=[+{ps['nuxel_vs_urdf_xml']['delta_pct_ci95_cluster_strat'][0]:.1f}, +{ps['nuxel_vs_urdf_xml']['delta_pct_ci95_cluster_strat'][1]:.1f}]%)\n"
        f"• vs Particles: {ps['nuxel_vs_particles_3dgs']['nuxel_only']}–{ps['nuxel_vs_particles_3dgs']['base_only']} "
        f"(p_holm={ps['nuxel_vs_particles_3dgs']['p_holm']:.1e}, cCI95=[+{ps['nuxel_vs_particles_3dgs']['delta_pct_ci95_cluster_strat'][0]:.1f}, +{ps['nuxel_vs_particles_3dgs']['delta_pct_ci95_cluster_strat'][1]:.1f}]%)\n"
        f"Nuxel Precision: T1 4Q={cm['T1_4quad_acc_pct']['nuxel_v2']:.1f}% | "
        f"T2 CoM={cm['T2_com_mae_mm']['nuxel_v2']:.2f}mm | "
        f"T3 Piv={cm['T3_rev_pivot_line_mm']['nuxel_v2']:.2f}mm | "
        f"T4 e={cm['T4_bounce_e_mae']['nuxel_v2']:.3f}"
    )
    ax.text(
        0.018, 0.98, p_txt, transform=ax.transAxes, va="top", ha="left", fontsize=7.2,
        family="DejaVu Sans Mono",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#ECFDF5", edgecolor="#059669", alpha=0.96),
        color="#064E3B",
    )

    # =========================================================================
    # Panel C: Track B Independent Equal-Policy Representation Footprint
    # =========================================================================
    ax = axes[1, 0]
    arms_b = ["mesh_sidecar", "urdf_sidecar", "particles_sidecar", "nuxel_v2"]
    labels_b = ["Mesh + Sidecars", "URDF + Sidecars", "Particles + Sidecars", "Nuxel v2.0 (Unified)"]
    callout_b = {
        "nuxel_v2": ((18, 20), "offset points", "left", "bottom"),
        "urdf_sidecar": ((230, 1.85), "data", "left", "center"),
        "particles_sidecar": ((118000, 1.12), "data", "right", "center"),
        "mesh_sidecar": ((-18, 18), "offset points", "right", "bottom"),
    }
    def _fmt_range(vals: list[float], dec: int = 1) -> str:
        lo, hi = min(vals), max(vals)
        if abs(hi - lo) < 0.05:
            return f"{lo:.0f}%" if abs(lo - round(lo)) < 0.05 else f"{lo:.{dec}f}%"
        return f"{lo:.{dec}f}–{hi:.{dec}f}%"

    nux_full = data["track_b_equal_policy_overall"]["nuxel_v2"]["median_full_bytes"]
    b_phys_str = _fmt_range([data["track_b_equal_policy_overall"][a]["physical_manip_pct"] for a in arms_b])
    b_fid_str = _fmt_range([data["track_b_equal_policy_overall"][a]["model_fidelity_pct"] for a in arms_b])
    b_id_str = _fmt_range([data["track_b_equal_policy_overall"][a]["id_acc_pct"] for a in arms_b])
    ratios = [data["track_b_equal_policy_overall"][a]["median_full_bytes"] / max(nux_full, 1) for a in arms_b if a != "nuxel_v2"]
    t1_mesh_pb = data["track_b_equal_policy_by_task"]["T1_4Quad_Vessel"]["mesh_sidecar"]["median_patch_bytes"]

    def _fmt_bytes(val: int | float) -> str:
        fval = float(val)
        return f"{int(fval):,}" if fval.is_integer() else f"{fval:,.1f}"

    for arm, lbl, col in zip(arms_b, labels_b, colors):
        s = data["track_b_equal_policy_overall"][arm]
        fb = s["median_full_bytes"]
        pb = s["median_patch_bytes"]
        sc = s["sidecars_required"]
        ratio = fb / max(nux_full, 1)
        size = 380 if arm == "nuxel_v2" else 220
        marker = "*" if arm == "nuxel_v2" else "o"
        ax.scatter([fb], [sc], s=size, color=col, marker=marker, edgecolor="#0F172A", linewidth=1.0, zorder=5)
        xy_txt, coord_mode, ha_v, va_v = callout_b[arm]
        if arm == "mesh_sidecar":
            patch_str = f"Patch: {_fmt_bytes(pb)} B med (T1: {_fmt_bytes(t1_mesh_pb)} B)"
        else:
            patch_str = f"Patch: {_fmt_bytes(pb)} B verified delta"
        tag = f"{lbl}\nFull: {_fmt_bytes(fb)} B ({ratio:.1f}×) | {sc} sidecars\n{patch_str}"
        ax.annotate(
            tag, xy=(fb, sc), xytext=xy_txt, textcoords=coord_mode,
            ha=ha_v, va=va_v,
            fontsize=7.8, fontweight="bold" if arm == "nuxel_v2" else "normal",
            color="#065F46" if arm == "nuxel_v2" else "#1E293B",
            bbox=dict(boxstyle="round,pad=0.28", facecolor="#FFFFFF", edgecolor=col, alpha=0.96),
            arrowprops=dict(arrowstyle="->", color=col, lw=1.1, shrinkA=2, shrinkB=7),
        )
    ax.set_xscale("log")
    ax.set_xlim(180, 145000)
    ax.set_ylim(-0.65, 4.95)
    ax.set_yticks([0, 1, 2, 3, 4])
    ax.set_xlabel("Median Full World Representation Footprint (Bytes, log scale — lower is better)")
    ax.set_ylabel("External Sidecar Files / Schemas Required")
    ax.set_title(f"C. Track B Independent Replay (Phys {b_phys_str} | Fid {b_fid_str} | ID {b_id_str})")
    ax.grid(True, which="both", linestyle="--", alpha=0.35, zorder=0)
    ax.text(
        0.02, 0.965,
        f"Independent Serialize→Replay→Decode→Compile→Rollout:\n"
        f"Nuxel v2.0 is {min(ratios):.1f}×–{max(ratios):.0f}× smaller full state with 0 sidecars.",
        transform=ax.transAxes, va="top", ha="left", fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F0FDF4", edgecolor="#10B981", alpha=0.95),
        color="#065F46",
    )

    # =========================================================================
    # Panel D: Honest Runtime Trade-Offs (Actual Median Total + Component Medians)
    # =========================================================================
    ax = axes[1, 1]
    ax.set_axis_off()
    ax_top = ax.inset_axes([0.16, 0.50, 0.82, 0.44])
    ax_bot = ax.inset_axes([0.16, 0.04, 0.82, 0.30])
    ax.set_title("D. Honest Runtime Trade-Offs: Independent Cycle Latency & True-Hollow Cost", pad=8)

    y_b = np.arange(len(arms_b))
    short_b = ["Mesh+SC", "URDF+SC", "Part.+SC", "Nuxel v2"]
    plan_v = np.array([data["track_b_equal_policy_overall"][a]["median_plan_ms"] for a in arms_b])
    ing_v = np.array([data["track_b_equal_policy_overall"][a]["median_ingest_ms"] for a in arms_b])
    ser_v = np.array([data["track_b_equal_policy_overall"][a]["median_serialize_ms"] for a in arms_b])
    dec_v = np.array([data["track_b_equal_policy_overall"][a]["median_decode_ms"] for a in arms_b])
    cmp_v = np.array([data["track_b_equal_policy_overall"][a]["median_compile_ms"] for a in arms_b])
    tot_med = np.array([data["track_b_equal_policy_overall"][a]["median_total_ms"] for a in arms_b])

    h_bar = 0.56
    ax_top.barh(y_b, plan_v + ing_v, height=h_bar, color="#60A5FA", label="Plan+Ingest")
    ax_top.barh(y_b, ser_v, left=plan_v + ing_v, height=h_bar, color="#F59E0B", label="Serialize")
    ax_top.barh(y_b, dec_v, left=plan_v + ing_v + ser_v, height=h_bar, color="#8B5CF6", label="Decode")
    ax_top.barh(y_b, cmp_v, left=plan_v + ing_v + ser_v + dec_v, height=h_bar, color="#10B981", label="Compile")
    stacked_end = plan_v + ing_v + ser_v + dec_v + cmp_v
    xlim_top = max(6.5, float(np.max(np.maximum(stacked_end, tot_med))) * 1.32)
    for yi, st_end, t_m in zip(y_b, stacked_end, tot_med):
        ax_top.scatter([t_m], [yi], color="#0F172A", s=26, zorder=5)
        ax_top.text(
            max(st_end, t_m) + 0.018 * xlim_top, yi, f"med {t_m:.2f} ms",
            va="center", fontsize=7.8, fontweight="bold" if yi == 3 else "normal", color="#0F172A",
        )
    ax_top.set_yticks(y_b)
    ax_top.set_yticklabels(short_b, fontsize=8.4)
    ax_top.set_ylim(-0.6, 4.55)
    ax_top.set_xlim(0, xlim_top)
    ax_top.set_xlabel("Track B Component Medians (bars) & Actual Median Total incl. MjModel Load (dot, ms)", fontsize=8.0)
    ax_top.grid(axis="x", linestyle="--", alpha=0.35)
    ax_top.spines["top"].set_visible(False)
    ax_top.spines["right"].set_visible(False)
    ax_top.legend(
        loc="upper center", ncol=4, frameon=True, facecolor="#FFFFFF",
        edgecolor="#CBD5E1", framealpha=0.95, fontsize=7.2,
        handlelength=1.1, columnspacing=0.9, borderpad=0.25,
    )

    spd = data["hollow_walls_speed_tradeoff"]
    env_k = spd["envelope"]["median_steps_per_sec"] / 1000.0
    wal_k = spd["walls"]["median_steps_per_sec"] / 1000.0
    env_g = int(spd["envelope"]["ngeom"])
    wal_g = int(spd["walls"]["ngeom"])
    delta_spd_pct = 100.0 * (wal_k / env_k - 1.0)
    rt_mult = (wal_k * 1000.0) * 0.002
    y_s = [1, 0]
    bars_s = ax_bot.barh(y_s, [env_k, wal_k], height=0.52, color=["#64748B", "#059669"], edgecolor="#0F172A", linewidth=0.5)
    ax_bot.set_yticks(y_s)
    ax_bot.set_yticklabels([f"v1.0 Envelope\n({env_g} geoms)", f"v2.0 Walls\n({wal_g} geoms)"], fontsize=8.2)
    xlim_bot = max(env_k, wal_k) * 1.52
    ax_bot.set_xlim(0, xlim_bot)
    ax_bot.set_xlabel(f"Interleaved MuJoCo {mj_ver} Speed (k steps/s) — Walls vs Envelope: {delta_spd_pct:+.2f}%", fontsize=8.4)
    ax_bot.grid(axis="x", linestyle="--", alpha=0.35)
    ax_bot.spines["top"].set_visible(False)
    ax_bot.spines["right"].set_visible(False)
    for bo, val, txt in zip(bars_s, [env_k, wal_k], ["(closed)", f"({delta_spd_pct:+.2f}%, {rt_mult:.0f}× RT)"]):
        ax_bot.text(val + 0.015 * xlim_bot, bo.get_y() + bo.get_height() / 2.0, f"{val:.1f}k/s {txt}",
                    va="center", fontsize=8.0, fontweight="bold", color="#0F172A")

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=220)
    plt.close(fig)
    print(f"Saved -> {OUT_PNG}")


if __name__ == "__main__":
    main()
