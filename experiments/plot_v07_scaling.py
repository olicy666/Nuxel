"""Publication-Grade 4-Figure Plotting Script for Nuxel v0.7 Scaling Laws (`fig17` - `fig20`).

Reads strictly from `results_v07_scaling/eval/eval_summary_v07.json` (zero hardcoded numbers!).
Generates 4 crisp 300-DPI figures under `results_v07_scaling/figures/`:
  - fig17_nuxel_v07_axis1_data_codec.png   (Axis 1: Data & Representation-Efficiency Scaling 1.2k -> 30k)
  - fig18_nuxel_v07_axis2_model_frontier.png (Axis 2: Unified-BF16 Model-Size Scaling 2B -> 4B -> 8B & Trade-Off)
  - fig19_nuxel_v07_axis3_mm_scaling.png   (Axis 3: Dual-View RGB -> Nuxel Scaling 1.2k -> 9.6k, 2B/4B/8B, ViT-Last4 & Wall)
  - fig20_nuxel_v07_axis4_multiobj_scaling.png (Axis 4: Multi-Object Cluttered Scene Scaling K=1..8 & p_obj(1)^K)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np


COLORS = {
    "FullDecimal_Canon": "#1b6ca8",
    "FullDecimal_NonCanon": "#d95f02",
    "CompactJSON_Canon": "#7570b3",
    "Opaque10_Canon": "#e7298a",
    "2B": "#66a61e",
    "4B": "#1b6ca8",
    "8B": "#984ea3",
    "ViTLast4": "#e6ab02",
}


def _style():
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.3,
        "legend.fontsize": 8.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "figure.dpi": 200,
    })


def _extract_curve(ckpts: dict, pairs: list[tuple[str, int]], getter):
    xs, ys = [], []
    for rid, n in pairs:
        if rid in ckpts:
            v = getter(ckpts[rid])
            if v is not None:
                xs.append(n)
                ys.append(float(v))
    return np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)


def _fmt_n_k(n: int) -> str:
    val = n / 1000.0
    return f"{int(val)}k" if abs(val - round(val)) < 1e-6 else f"{val:.1f}k"


def plot_fig17_axis1(ckpts: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.5))
    curves = [
        ("FullDecimal_Canon", [
            ("w1a_4B_text_full_decimal_N1200", 1200),
            ("w1a_4B_text_full_decimal_N3600", 3600),
            ("w1a_4B_text_full_decimal_N10800", 10800),
            ("w1a_4B_text_full_decimal_N30000", 30000),
        ], "o-"),
        ("FullDecimal_NonCanon", [
            ("w1b_4B_text_noncanon_N1200", 1200),
            ("w1b_4B_text_noncanon_N3600", 3600),
            ("w1a_4B_text_noncanon_N10800", 10800),
        ], "s--"),
        ("CompactJSON_Canon", [
            ("w1b_4B_text_compact_json_N1200", 1200),
            ("w1b_4B_text_compact_json_N3600", 3600),
            ("w1b_4B_text_compact_json_N10800", 10800),
        ], "^-."),
        ("Opaque10_Canon", [
            ("w1b_4B_text_opaque10_N1200", 1200),
            ("w1b_4B_text_opaque10_N3600", 3600),
            ("w1a_4B_text_opaque10_N10800", 10800),
        ], "D:"),
    ]

    # Per-(panel_idx, series_label, N) explicit non-overlapping (dx, dy) offsets
    offsets = {
        # Panel A: FullDecimal_Canon above, CompactJSON_Canon below when close
        (0, "FullDecimal_Canon", 1200): (0, 7),
        (0, "FullDecimal_Canon", 3600): (0, 7),
        (0, "FullDecimal_Canon", 10800): (0, 7),
        (0, "FullDecimal_Canon", 30000): (0, 7),
        (0, "CompactJSON_Canon", 1200): (0, -12),
        (0, "CompactJSON_Canon", 3600): (0, -12),
        (0, "CompactJSON_Canon", 10800): (0, -12),
        (0, "FullDecimal_NonCanon", 1200): (0, 7),
        (0, "FullDecimal_NonCanon", 3600): (0, 11),
        (0, "FullDecimal_NonCanon", 10800): (0, -12),
        (0, "Opaque10_Canon", 1200): (0, 7),
        (0, "Opaque10_Canon", 3600): (0, 7),
        (0, "Opaque10_Canon", 10800): (0, 7),
        # Panel B: Codec-Optimal Exact (values tightly grouped at 36-57%)
        (1, "FullDecimal_Canon", 1200): (0, -13),
        (1, "FullDecimal_Canon", 3600): (12, -13),
        (1, "FullDecimal_Canon", 10800): (0, 8),
        (1, "FullDecimal_Canon", 30000): (0, 8),
        (1, "CompactJSON_Canon", 1200): (10, 7),
        (1, "CompactJSON_Canon", 3600): (0, 8),
        (1, "CompactJSON_Canon", 10800): (12, -12),
        (1, "FullDecimal_NonCanon", 1200): (-8, 8),
        (1, "FullDecimal_NonCanon", 3600): (-11, -13),
        (1, "FullDecimal_NonCanon", 10800): (0, -13),
        (1, "Opaque10_Canon", 1200): (0, 7),
        (1, "Opaque10_Canon", 3600): (0, 7),
        (1, "Opaque10_Canon", 10800): (0, 7),
        # Panel C: UnseenIrregDx
        (2, "FullDecimal_Canon", 1200): (0, 7),
        (2, "FullDecimal_Canon", 3600): (0, 7),
        (2, "FullDecimal_Canon", 10800): (0, 7),
        (2, "FullDecimal_Canon", 30000): (0, 7),
        (2, "CompactJSON_Canon", 1200): (0, -12),
        (2, "CompactJSON_Canon", 3600): (0, -12),
        (2, "CompactJSON_Canon", 10800): (0, -12),
        (2, "FullDecimal_NonCanon", 1200): (0, 7),
        (2, "FullDecimal_NonCanon", 3600): (0, 11),
        (2, "FullDecimal_NonCanon", 10800): (0, -12),
        (2, "Opaque10_Canon", 1200): (0, 7),
        (2, "Opaque10_Canon", 3600): (0, 7),
        (2, "Opaque10_Canon", 10800): (0, 7),
    }

    panels = [
        (0, axes[0], "A. Noisy1.5%-100 Joint Physics Success (H1)", "S_joint_full (%)",
         lambda c: c["suites"]["noisy15_100"]["summary"]["s_joint_full_pct"]),
        (1, axes[1], "B. Noisy1.5%-100 Codec-Optimal Exact (H3)", "Codec-Optimal Exact (%)",
         lambda c: c["suites"]["noisy15_100"]["summary"]["codec_optimal_exact_pct"]),
        (2, axes[2], "C. UnseenIrregDx-100 Joint Physics Success (H2)", "S_joint_full (%)",
         lambda c: c["suites"]["unseen_irreg_dx_100"]["summary"]["s_joint_full_pct"]),
    ]
    for pi, ax, title, ylab, getter in panels:
        for lbl, pairs, fmt in curves:
            xs, ys = _extract_curve(ckpts, pairs, getter)
            if len(xs) > 0:
                ax.plot(xs, ys, fmt, color=COLORS[lbl], lw=2.0, ms=6.2, label=lbl, clip_on=False)
                for x, y in zip(xs, ys):
                    dx, dy = offsets.get((pi, lbl, int(x)), (0, 6))
                    ax.annotate(f"{y:.0f}", (x, y), textcoords="offset points", xytext=(dx, dy),
                                ha="center", fontsize=7.6, color=COLORS[lbl], fontweight="semibold")
        ax.set_xscale("log")
        ax.xaxis.set_minor_formatter(mticker.NullFormatter())
        ax.set_xticks([1200, 3600, 10800, 30000])
        ax.set_xticklabels(["1.2k", "3.6k", "10.8k", "30k"])
        ax.set_xlim(950, 39000)
        ax.set_xlabel("Training Worlds N (1.0 epoch, single-pass)")
        ax.set_ylabel(ylab)
        ax.set_ylim(-5, 108)
        ax.set_title(title)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.06), ncol=4, frameon=False, fontsize=8.8)
    fig.suptitle("Nuxel v0.7 Axis 1: Large-Scale Data & Representation-Efficiency Scaling (Qwen3-VL-4B, Seed 42)", fontsize=11.5, fontweight="bold", y=1.01)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig18_axis2(ckpts: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.5))
    m_curves = [
        ("2B", [
            ("w1b_2B_text_full_decimal_N1200", 1200),
            ("w1b_2B_text_full_decimal_N3600", 3600),
            ("w1a_2B_text_full_decimal_N10800", 10800),
            ("w1b_2B_text_full_decimal_N30000", 30000),
        ], "^--"),
        ("4B", [
            ("w1a_4B_text_full_decimal_N1200", 1200),
            ("w1a_4B_text_full_decimal_N3600", 3600),
            ("w1a_4B_text_full_decimal_N10800", 10800),
            ("w1a_4B_text_full_decimal_N30000", 30000),
        ], "o-"),
        ("8B", [
            ("w1b_8B_text_full_decimal_N1200", 1200),
            ("w1b_8B_text_full_decimal_N3600", 3600),
            ("w1a_8B_text_full_decimal_N10800", 10800),
        ], "s-"),
    ]

    # Panel A: Codec-Optimal Exact vs N (H4)
    off_a = {
        ("2B", 1200): (0, 8), ("2B", 3600): (0, -13), ("2B", 10800): (0, -13), ("2B", 30000): (0, -13),
        ("4B", 1200): (-10, 8), ("4B", 3600): (-10, -12), ("4B", 10800): (0, 8), ("4B", 30000): (0, 8),
        ("8B", 1200): (10, -12), ("8B", 3600): (10, 8), ("8B", 10800): (0, -13),
    }
    for lbl, pairs, fmt in m_curves:
        xs, ys = _extract_curve(ckpts, pairs, lambda c: c["suites"]["noisy15_100"]["summary"]["codec_optimal_exact_pct"])
        if len(xs):
            axes[0].plot(xs, ys, fmt, color=COLORS[lbl], lw=2.0, ms=6.2, label=f"Qwen3-VL-{lbl} (bf16)", clip_on=False)
            for x, y in zip(xs, ys):
                dx, dy = off_a.get((lbl, int(x)), (0, 6))
                axes[0].annotate(f"{y:.0f}", (x, y), textcoords="offset points", xytext=(dx, dy),
                                 ha="center", fontsize=7.6, color=COLORS[lbl], fontweight="semibold")
    axes[0].set_xscale("log")
    axes[0].xaxis.set_minor_formatter(mticker.NullFormatter())
    axes[0].set_xticks([1200, 3600, 10800, 30000])
    axes[0].set_xticklabels(["1.2k", "3.6k", "10.8k", "30k"])
    axes[0].set_xlim(950, 39000)
    axes[0].set_xlabel("Training Worlds N (1.0 epoch)")
    axes[0].set_ylabel("Noisy1.5%-100 Codec-Optimal Exact (%)")
    axes[0].set_ylim(-5, 105)
    axes[0].set_title("A. Same-Family Model Scaling vs N (H4)")
    axes[0].legend(frameon=False, loc="upper left")

    # Panel B: Val-OOD Token-Micro NLL vs N (log-log)
    for lbl, pairs, fmt in m_curves:
        xs, ys = _extract_curve(ckpts, pairs, lambda c: c["val_ood_nll"]["token_micro_nll"])
        if len(xs):
            axes[1].plot(xs, ys, fmt, color=COLORS[lbl], lw=2.0, ms=6.2, label=f"Qwen3-VL-{lbl}")
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].xaxis.set_minor_formatter(mticker.NullFormatter())
    axes[1].set_xticks([1200, 3600, 10800, 30000])
    axes[1].set_xticklabels(["1.2k", "3.6k", "10.8k", "30k"])
    axes[1].set_xlim(950, 39000)
    axes[1].set_xlabel("Training Worlds N (1.0 epoch)")
    axes[1].set_ylabel("Val-OOD Token-Micro NLL (incl. EOS)")
    axes[1].set_title("B. Val-OOD NLL Scaling (Within-Codec)")
    axes[1].legend(frameon=False, loc="upper right")

    # Panel C: Observed Compute–Performance Trade-Off (exact n/1000.0 labels, non-overlapping!)
    off_c = {
        ("2B", 1200): (16, -2), ("2B", 3600): (-12, -12), ("2B", 10800): (0, -13), ("2B", 30000): (8, -12),
        ("4B", 1200): (-4, 8), ("4B", 3600): (-6, 8), ("4B", 10800): (0, 8), ("4B", 30000): (-6, 8),
        ("8B", 1200): (15, -11), ("8B", 3600): (8, 5), ("8B", 10800): (-8, 8),
    }
    for lbl, pairs, fmt in m_curves:
        pts = [
            (ckpts[rid]["compute"]["train_elapsed_s"] / 60.0, ckpts[rid]["suites"]["noisy15_100"]["summary"]["codec_optimal_exact_pct"], n)
            for rid, n in pairs if rid in ckpts
        ]
        if pts:
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            axes[2].plot(xs, ys, fmt, color=COLORS[lbl], lw=2.0, ms=6.2, label=f"Qwen3-VL-{lbl}", clip_on=False)
            for x, y, n in pts:
                dx, dy = off_c.get((lbl, int(n)), (4, 5))
                axes[2].annotate(_fmt_n_k(int(n)), (x, y), textcoords="offset points", xytext=(dx, dy),
                                 ha="center", fontsize=7.3, color=COLORS[lbl], fontweight="semibold")
    axes[2].set_xscale("log")
    axes[2].set_xlim(4.0, 360.0)
    axes[2].set_xlabel("Observed Single-RTX-4090 Train Time (min)")
    axes[2].set_ylabel("Noisy1.5%-100 Codec-Optimal Exact (%)")
    axes[2].set_ylim(-5, 105)
    axes[2].set_title("C. Observed Compute–Performance Trade-Off")
    axes[2].legend(frameon=False, loc="upper left")

    fig.suptitle("Nuxel v0.7 Axis 2: Unified-BF16 Model-Size Scaling (Qwen3-VL 2B → 4B → 8B, FullDecimal Canonical)", fontsize=11.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig19_axis3(ckpts: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.5))
    mm_4b = [
        ("w1a_4B_mm_full_decimal_N1200", 1200),
        ("w1b_4B_mm_full_decimal_N2400", 2400),
        ("w1b_4B_mm_full_decimal_N4800", 4800),
        ("w1a_4B_mm_full_decimal_N9600", 9600),
    ]
    # Panel A: MM-Hard-100 S_joint_full_vis AND S_joint_full (strict) vs N + 2B/8B/ViTLast4 @ 4.8k
    xs, ys = _extract_curve(ckpts, mm_4b, lambda c: c["suites"]["mm_hard_100"]["summary"]["s_joint_full_vis_pct"])
    xs_s, ys_s = _extract_curve(ckpts, mm_4b, lambda c: c["suites"]["mm_hard_100"]["summary"]["s_joint_full_pct"])
    if len(xs):
        axes[0].plot(xs, ys, "o-", color=COLORS["4B"], lw=2.2, ms=6.8, label="4B Frozen-ViT Visual Joint (H5)", clip_on=False)
        for x, y in zip(xs, ys):
            off = (-10, 7) if int(x) == 1200 else ((0, 7) if int(x) != 9600 else (-8, -14))
            axes[0].annotate(f"{y:.0f}%", (x, y), textcoords="offset points", xytext=off,
                             ha="center", fontsize=7.8, color=COLORS["4B"], fontweight="semibold")
    if len(xs_s):
        axes[0].plot(xs_s, ys_s, "o--", color="#08306b", lw=1.7, ms=5.5, label="4B Frozen-ViT Strict Physics", clip_on=False)
        for x, y in zip(xs_s, ys_s):
            off = (14, 3) if int(x) == 1200 else ((0, 8) if int(x) == 2400 else ((0, -13) if int(x) != 9600 else (-12, 7)))
            axes[0].annotate(f"{y:.0f}%", (x, y), textcoords="offset points", xytext=off,
                             ha="center", fontsize=7.4, color="#08306b")
    for rid, lbl, col, mk in (
        ("w1b_2B_mm_full_decimal_N4800", "2B Frozen-ViT @ 4.8k", COLORS["2B"], "^"),
        ("w1b_8B_mm_full_decimal_N4800", "8B Frozen-ViT @ 4.8k", COLORS["8B"], "s"),
        ("w1b_4B_mm_vitlast4_N4800", "4B ViT-Last4 @ 4.8k", COLORS["ViTLast4"], "*"),
    ):
        if rid in ckpts:
            y = ckpts[rid]["suites"]["mm_hard_100"]["summary"]["s_joint_full_vis_pct"]
            axes[0].scatter([4800], [y], color=col, marker=mk, s=90, zorder=5, label=f"{lbl} ({y:.0f}%)")
    axes[0].set_xscale("log")
    axes[0].xaxis.set_minor_formatter(mticker.NullFormatter())
    axes[0].set_xticks([1200, 2400, 4800, 9600])
    axes[0].set_xticklabels(["1.2k", "2.4k", "4.8k", "9.6k"])
    axes[0].set_xlim(980, 12200)
    axes[0].set_xlabel("Multimodal Training Worlds N (1.0 epoch)")
    axes[0].set_ylabel("MM-Hard-100 Success Rate (%)")
    axes[0].set_ylim(-6, 110)
    axes[0].set_title("A. Dual-View RGB → Nuxel Scaling (H5)")
    axes[0].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=7.2)

    # Panel B: Capped 3D Position & Extent MAE (mm) vs N
    xs_p, ys_p = _extract_curve(ckpts, mm_4b, lambda c: c["suites"]["mm_hard_100"]["summary"]["vis_pos_mm"]["capped_unconditional_mean"])
    xs_e, ys_e = _extract_curve(ckpts, mm_4b, lambda c: c["suites"]["mm_hard_100"]["summary"]["vis_ext_mm"]["capped_unconditional_mean"])
    if len(xs_p):
        axes[1].plot(xs_p, ys_p, "o-", color=COLORS["4B"], lw=2.1, ms=6.2, label="3D Pos MAE (100% valid)")
        for x, y in zip(xs_p, ys_p):
            if int(x) == 2400:
                axes[1].annotate(f"{y:.1f}", (x, y), textcoords="offset points", xytext=(6, 6), ha="left", fontsize=7.6, color=COLORS["4B"], fontweight="semibold")
            elif int(x) in (4800, 9600):
                axes[1].annotate(f"{y:.1f}", (x, y), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=7.6, color=COLORS["4B"], fontweight="semibold")
            else:
                axes[1].annotate(f"{y:.1f}", (x, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7.6, color=COLORS["4B"], fontweight="semibold")
        axes[1].plot(xs_e, ys_e, "s-", color=COLORS["FullDecimal_NonCanon"], lw=2.0, ms=5.8, label="3D Ext MAE (100% valid)")
        for x, y in zip(xs_e, ys_e):
            dy = -12 if int(x) in (1200, 2400) else 8
            axes[1].annotate(f"{y:.1f}", (x, y), textcoords="offset points", xytext=(0, dy), ha="center", fontsize=7.4, color=COLORS["FullDecimal_NonCanon"])
    if "w1b_4B_mm_vitlast4_N4800" in ckpts:
        vp = ckpts["w1b_4B_mm_vitlast4_N4800"]["suites"]["mm_hard_100"]["summary"]["vis_pos_mm"]["capped_unconditional_mean"]
        axes[1].scatter([4800], [vp], color=COLORS["ViTLast4"], marker="*", s=115, zorder=5, label=f"ViT-Last4 Pos ({vp:.2f} mm)")
    axes[1].set_xscale("log")
    axes[1].xaxis.set_minor_formatter(mticker.NullFormatter())
    axes[1].set_xticks([1200, 2400, 4800, 9600])
    axes[1].set_xticklabels(["1.2k", "2.4k", "4.8k", "9.6k"])
    axes[1].set_xlim(980, 12200)
    axes[1].set_ylim(-2.5, 42)
    axes[1].set_xlabel("Multimodal Training Worlds N")
    axes[1].set_ylabel("3D Metric Localization Error (mm)")
    axes[1].set_title("B. 3D Localization Error vs N")
    axes[1].legend(frameon=False, fontsize=7.6, loc="upper right")

    # Panel C: Wall-Thickness Diagnostics (Within-Support 8mm/13mm vs OOD Vis-CF-60, including OOD Strict = 0%!)
    bar_runs = [
        ("4B@4.8k\nFrozenViT", "w1b_4B_mm_full_decimal_N4800"),
        ("4B@4.8k\nViTLast4", "w1b_4B_mm_vitlast4_N4800"),
        ("4B@9.6k\nFrozenViT", "w1a_4B_mm_full_decimal_N9600"),
    ]
    present = [(lbl, rid) for lbl, rid in bar_runs if rid in ckpts]
    if present:
        x = np.arange(len(present))
        w = 0.20
        v_insup_dir = [ckpts[rid]["suites"]["vis_cf_wall_insupport_20"]["wall_directional_05mm_pct"] or 0.0 for _, rid in present]
        v_insup_str = [ckpts[rid]["suites"]["vis_cf_wall_insupport_20"]["wall_strict_abs_diff_pct"] or 0.0 for _, rid in present]
        v_ood_dir = [ckpts[rid]["suites"]["vis_cf60"]["wall_directional_05mm_pct"] or 0.0 for _, rid in present]
        v_ood_str = [ckpts[rid]["suites"]["vis_cf60"]["wall_strict_abs_diff_pct"] or 0.0 for _, rid in present]
        bars = [
            axes[2].bar(x - 1.5 * w, v_insup_dir, w, color="#1b9e77", label="Within-Sup Dir (>0.5mm)"),
            axes[2].bar(x - 0.5 * w, v_insup_str, w, color="#1b6ca8", label="Within-Sup Strict (<3mm)"),
            axes[2].bar(x + 0.5 * w, v_ood_dir, w, color="#d95f02", label="OOD Vis-CF60 Dir (>0.5mm)"),
            axes[2].bar(x + 1.5 * w, v_ood_str, w, color="#e7298a", label="OOD Vis-CF60 Strict (<3mm)"),
        ]
        for bc in bars:
            for rect in bc:
                h = rect.get_height()
                axes[2].annotate(f"{h:.0f}%", (rect.get_x() + rect.get_width() / 2.0, h),
                                 textcoords="offset points", xytext=(0, 3), ha="center", fontsize=6.7)
        axes[2].set_xticks(x)
        axes[2].set_xticklabels([lbl for lbl, _ in present])
        axes[2].set_ylim(0, 68)
        axes[2].set_ylabel("Pair Pass Rate (%)")
        axes[2].legend(frameon=False, fontsize=7.0, loc="upper left", ncol=1)
    axes[2].set_title("C. Wall Discrimination (Within-Support vs OOD)")

    fig.suptitle("Nuxel v0.7 Axis 3: Dual-View RGB → Nuxel Multimodal Scaling & ViT-Last4 Ablation", fontsize=11.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig20_axis4(ckpts: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))
    ks = [1, 2, 4, 6, 8]
    mo_runs = [
        ("FullDecimal_Canon", "w1a_4B_mo_canon_N4000", "o-"),
        ("FullDecimal_NonCanon", "w1a_4B_mo_noncanon_N4000", "s--"),
        ("CompactJSON_Canon", "w1b_4B_mo_compact_json_N4000", "^-."),
    ]
    off_a = {
        ("FullDecimal_Canon", 1): (0, 7), ("FullDecimal_Canon", 2): (0, 7), ("FullDecimal_Canon", 4): (0, 7),
        ("FullDecimal_Canon", 6): (0, 9), ("FullDecimal_Canon", 8): (-14, -12),
        ("CompactJSON_Canon", 1): (0, -13), ("CompactJSON_Canon", 2): (0, -13), ("CompactJSON_Canon", 4): (0, -13),
        ("CompactJSON_Canon", 6): (-12, -10), ("CompactJSON_Canon", 8): (10, 7),
        ("FullDecimal_NonCanon", 1): (0, -13), ("FullDecimal_NonCanon", 2): (0, 7), ("FullDecimal_NonCanon", 4): (0, 7),
        ("FullDecimal_NonCanon", 6): (0, 7), ("FullDecimal_NonCanon", 8): (10, -4),
    }
    off_b = {
        ("FullDecimal_Canon", 8): (13, 6),
        ("CompactJSON_Canon", 8): (13, -12),
        ("FullDecimal_NonCanon", 8): (10, 6),
    }

    for lbl, rid, fmt in mo_runs:
        if rid not in ckpts:
            continue
        by_k = ckpts[rid]["suites"]["mo_test_500"]["by_k"]
        ys_full = [by_k[str(k)]["s_joint_full_pct"] for k in ks]
        ys_pobj = [by_k[str(k)]["p_obj_pct"] for k in ks]
        ys_base = [by_k[str(k)]["indep_error_baseline_p1_pow_k_pct"] for k in ks]
        axes[0].plot(ks, ys_full, fmt, color=COLORS[lbl], lw=2.2, ms=6.5, label=lbl, clip_on=False)
        for k, y in zip(ks, ys_full):
            dx, dy = off_a.get((lbl, k), (0, 6))
            axes[0].annotate(f"{y:.0f}", (k, y), textcoords="offset points", xytext=(dx, dy),
                             ha="center", fontsize=7.8, color=COLORS[lbl], fontweight="semibold")
        axes[1].plot(ks, ys_pobj, fmt, color=COLORS[lbl], lw=2.0, ms=6.2, label=lbl, clip_on=False)
        for k, y in zip(ks, ys_pobj):
            if k in (1, 6, 8):
                dx, dy = off_b.get((lbl, k), (0, 7 if lbl != "CompactJSON_Canon" else -13))
                axes[1].annotate(f"{y:.0f}", (k, y), textcoords="offset points", xytext=(dx, dy),
                                 ha="center", fontsize=7.6, color=COLORS[lbl], fontweight="semibold")
        if lbl == "FullDecimal_Canon":
            axes[0].plot(ks, ys_base, ":", color="#666666", lw=1.5, label="Canon indep. p_obj(1)^K")

    for ax in axes:
        ax.axvline(7.0, color="#aa0000", ls="--", lw=1.2, alpha=0.75)
        ax.text(7.12, 89, "Zero-Shot\nK=8 OOD", color="#aa0000", fontsize=8.0, fontweight="bold", va="top")
        ax.set_xticks(ks)
        ax.set_xlim(0.6, 8.65)
        ax.set_xlabel("Dynamic Bodies per Scene (K)")
        ax.set_ylim(-5, 110)

    axes[0].set_ylabel("Whole-Scene Joint Physics Success S_joint_full (%)")
    axes[0].set_title("A. Cluttered Scene Scaling & K=8 Extrapolation (H6)")
    axes[1].set_ylabel("Per-Object Pass Rate p_obj(K) (%)")
    axes[1].set_title("B. Per-Object Compositional Degradation")

    # Shared figure legend cleanly below the two subplots -> ZERO overlap with any curve!
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.06), ncol=4, frameon=False, fontsize=8.8)

    fig.suptitle("Nuxel v0.7 Axis 4: Multi-Object Cluttered Scene-Complexity Scaling (K=1..8, Qwen3-VL-4B, N=4,000)", fontsize=11.5, fontweight="bold", y=1.01)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", type=Path, default=Path("results_v07_scaling"))
    args = ap.parse_args()

    _style()
    summ_path = args.out_root / "eval" / "eval_summary_v07.json"
    master = json.loads(summ_path.read_text(encoding="utf-8"))
    ckpts = master["checkpoints"]
    fig_dir = args.out_root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    plot_fig17_axis1(ckpts, fig_dir / "fig17_nuxel_v07_axis1_data_codec.png")
    plot_fig18_axis2(ckpts, fig_dir / "fig18_nuxel_v07_axis2_model_frontier.png")
    plot_fig19_axis3(ckpts, fig_dir / "fig19_nuxel_v07_axis3_mm_scaling.png")
    plot_fig20_axis4(ckpts, fig_dir / "fig20_nuxel_v07_axis4_multiobj_scaling.png")
    print(f"Generated 4 figures under {fig_dir}", flush=True)


if __name__ == "__main__":
    main()
