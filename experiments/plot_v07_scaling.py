"""Publication-Grade 4-Figure Plotting Script for Nuxel v0.7 Scaling Laws (`fig17` - `fig20`).

Reads strictly from `results_v07_scaling/eval/eval_summary_v07.json` (zero hardcoded numbers!).
Generates 4 crisp 300-DPI figures under `results_v07_scaling/figures/`:
  - fig17_nuxel_v07_axis1_data_codec.png   (Axis 1: Data & Representation-Efficiency Scaling 1.2k -> 30k)
  - fig18_nuxel_v07_axis2_model_frontier.png (Axis 2: Unified-BF16 Model-Size Scaling 2B -> 4B -> 8B & Compute Frontier)
  - fig19_nuxel_v07_axis3_mm_scaling.png   (Axis 3: Dual-View RGB->Nuxel Scaling 1.2k -> 9.6k, 2B/4B/8B, ViT-Last4 & Grounding)
  - fig20_nuxel_v07_axis4_multiobj_scaling.png (Axis 4: Multi-Object Cluttered Scene Scaling K=1..8 & p_obj(1)^K)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.2,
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


def plot_fig17_axis1(ckpts: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3))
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

    panels = [
        (axes[0], "A. Noisy1.5%-100 Joint Physics Success (H1)", "S_joint_full (%)",
         lambda c: c["suites"]["noisy15_100"]["summary"]["s_joint_full_pct"], (0, 105)),
        (axes[1], "B. Noisy1.5%-100 Codec-Optimal Exact (H3)", "Codec-Optimal Exact (%)",
         lambda c: c["suites"]["noisy15_100"]["summary"]["codec_optimal_exact_pct"], (0, 105)),
        (axes[2], "C. UnseenIrregDx-100 Joint Physics Success (H2)", "S_joint_full (%)",
         lambda c: c["suites"]["unseen_irreg_dx_100"]["summary"]["s_joint_full_pct"], (0, 105)),
    ]
    for ax, title, ylab, getter, ylim in panels:
        for lbl, pairs, fmt in curves:
            xs, ys = _extract_curve(ckpts, pairs, getter)
            if len(xs) > 0:
                ax.plot(xs, ys, fmt, color=COLORS[lbl], lw=2.0, ms=6.5, label=lbl)
                for x, y in zip(xs, ys):
                    ax.annotate(f"{y:.0f}", (x, y), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7.5, color=COLORS[lbl])
        ax.set_xscale("log")
        ax.set_xticks([1200, 3600, 10800, 30000])
        ax.set_xticklabels(["1.2k", "3.6k", "10.8k", "30k"])
        ax.set_xlabel("Training Worlds N (1.0 epoch, single-pass)")
        ax.set_ylabel(ylab)
        ax.set_ylim(*ylim)
        ax.set_title(title)
        ax.legend(frameon=False, loc="lower right")

    fig.suptitle("Nuxel v0.7 Axis 1: Large-Scale Data & Representation-Efficiency Scaling (Qwen3-VL-4B, Seed 42)", fontsize=11.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig18_axis2(ckpts: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3))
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
    for lbl, pairs, fmt in m_curves:
        xs, ys = _extract_curve(ckpts, pairs, lambda c: c["suites"]["noisy15_100"]["summary"]["codec_optimal_exact_pct"])
        if len(xs):
            axes[0].plot(xs, ys, fmt, color=COLORS[lbl], lw=2.0, ms=6.5, label=f"Qwen3-VL-{lbl} (bf16)")
            for x, y in zip(xs, ys):
                axes[0].annotate(f"{y:.0f}", (x, y), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7.5, color=COLORS[lbl])
    axes[0].set_xscale("log")
    axes[0].set_xticks([1200, 3600, 10800, 30000])
    axes[0].set_xticklabels(["1.2k", "3.6k", "10.8k", "30k"])
    axes[0].set_xlabel("Training Worlds N (1.0 epoch)")
    axes[0].set_ylabel("Noisy1.5%-100 Codec-Optimal Exact (%)")
    axes[0].set_ylim(0, 105)
    axes[0].set_title("A. Same-Family Model Scaling vs N (H4)")
    axes[0].legend(frameon=False, loc="lower right")

    # Panel B: Val-OOD Token-Micro NLL vs N (log-log)
    for lbl, pairs, fmt in m_curves:
        xs, ys = _extract_curve(ckpts, pairs, lambda c: c["val_ood_nll"]["token_micro_nll"])
        if len(xs):
            axes[1].plot(xs, ys, fmt, color=COLORS[lbl], lw=2.0, ms=6.5, label=f"Qwen3-VL-{lbl}")
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_xticks([1200, 3600, 10800, 30000])
    axes[1].set_xticklabels(["1.2k", "3.6k", "10.8k", "30k"])
    axes[1].set_xlabel("Training Worlds N (1.0 epoch)")
    axes[1].set_ylabel("Val-OOD Token-Micro NLL (incl. EOS)")
    axes[1].set_title("B. Val-OOD NLL Scaling (Within-Codec)")
    axes[1].legend(frameon=False)

    # Panel C: Compute Frontier (GPU-minutes vs Noisy15 Codec-Optimal Exact)
    for lbl, pairs, fmt in m_curves:
        pts = [
            (ckpts[rid]["compute"]["train_elapsed_s"] / 60.0, ckpts[rid]["suites"]["noisy15_100"]["summary"]["codec_optimal_exact_pct"], n)
            for rid, n in pairs if rid in ckpts
        ]
        if pts:
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            axes[2].plot(xs, ys, fmt, color=COLORS[lbl], lw=2.0, ms=6.5, label=f"Qwen3-VL-{lbl}")
            for x, y, n in pts:
                axes[2].annotate(f"{n//1000 if n>=10000 else n/1000:.1f}k", (x, y), textcoords="offset points", xytext=(4, 4), fontsize=7.2, color=COLORS[lbl])
    axes[2].set_xscale("log")
    axes[2].set_xlabel("Single-RTX-4090 Training Time (minutes)")
    axes[2].set_ylabel("Noisy1.5%-100 Codec-Optimal Exact (%)")
    axes[2].set_ylim(0, 105)
    axes[2].set_title("C. Single-GPU Compute-Optimal Frontier")
    axes[2].legend(frameon=False, loc="lower right")

    fig.suptitle("Nuxel v0.7 Axis 2: Unified-BF16 Model-Size Scaling (Qwen3-VL 2B -> 4B -> 8B, FullDecimal Canonical)", fontsize=11.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig19_axis3(ckpts: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3))
    mm_4b = [
        ("w1a_4B_mm_full_decimal_N1200", 1200),
        ("w1b_4B_mm_full_decimal_N2400", 2400),
        ("w1b_4B_mm_full_decimal_N4800", 4800),
        ("w1a_4B_mm_full_decimal_N9600", 9600),
    ]
    # Panel A: MM-Hard-100 S_joint_full_vis vs N + 2B/8B/ViTLast4 @ 4.8k
    xs, ys = _extract_curve(ckpts, mm_4b, lambda c: c["suites"]["mm_hard_100"]["summary"]["s_joint_full_vis_pct"])
    if len(xs):
        axes[0].plot(xs, ys, "o-", color=COLORS["4B"], lw=2.2, ms=7, label="4B Frozen-ViT (H5)")
        for x, y in zip(xs, ys):
            axes[0].annotate(f"{y:.0f}%", (x, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8, color=COLORS["4B"])
    for rid, lbl, col, mk in (
        ("w1b_2B_mm_full_decimal_N4800", "2B Frozen-ViT @ 4.8k", COLORS["2B"], "^"),
        ("w1b_8B_mm_full_decimal_N4800", "8B Frozen-ViT @ 4.8k", COLORS["8B"], "s"),
        ("w1b_4B_mm_vitlast4_N4800", "4B ViT-Last4 @ 4.8k", COLORS["ViTLast4"], "*"),
    ):
        if rid in ckpts:
            y = ckpts[rid]["suites"]["mm_hard_100"]["summary"]["s_joint_full_vis_pct"]
            axes[0].scatter([4800], [y], color=col, marker=mk, s=95, zorder=5, label=f"{lbl} ({y:.0f}%)")
    axes[0].set_xscale("log")
    axes[0].set_xticks([1200, 2400, 4800, 9600])
    axes[0].set_xticklabels(["1.2k", "2.4k", "4.8k", "9.6k"])
    axes[0].set_xlabel("Multimodal Training Worlds N (1.0 epoch)")
    axes[0].set_ylabel("MM-Hard-100 S_joint_full_vis (%)")
    axes[0].set_ylim(0, 105)
    axes[0].set_title("A. Dual-View RGB->Nuxel Scaling (H5)")
    axes[0].legend(frameon=False, loc="lower right", fontsize=7.6)

    # Panel B: Capped 3D Position & Extent MAE (mm) vs N
    xs_p, ys_p = _extract_curve(ckpts, mm_4b, lambda c: c["suites"]["mm_hard_100"]["summary"]["vis_pos_mm"]["capped_unconditional_mean"])
    xs_e, ys_e = _extract_curve(ckpts, mm_4b, lambda c: c["suites"]["mm_hard_100"]["summary"]["vis_ext_mm"]["capped_unconditional_mean"])
    xs_u, ys_u = _extract_curve(ckpts, mm_4b, lambda c: c["suites"]["mm_hard_100"]["summary"]["vis_pos_mm"]["uncapped_valid_mean"])
    if len(xs_p):
        axes[1].plot(xs_p, ys_p, "o-", color=COLORS["4B"], lw=2.0, label="3D Pos MAE (capped)")
        axes[1].plot(xs_u, ys_u, "o--", color="#6baed6", lw=1.6, label="3D Pos MAE (valid-only)")
        axes[1].plot(xs_e, ys_e, "s-", color=COLORS["FullDecimal_NonCanon"], lw=2.0, label="3D Ext MAE (capped)")
    if "w1b_4B_mm_vitlast4_N4800" in ckpts:
        vp = ckpts["w1b_4B_mm_vitlast4_N4800"]["suites"]["mm_hard_100"]["summary"]["vis_pos_mm"]["capped_unconditional_mean"]
        axes[1].scatter([4800], [vp], color=COLORS["ViTLast4"], marker="*", s=110, zorder=5, label=f"ViT-Last4 Pos ({vp:.1f}mm)")
    axes[1].set_xscale("log")
    axes[1].set_xticks([1200, 2400, 4800, 9600])
    axes[1].set_xticklabels(["1.2k", "2.4k", "4.8k", "9.6k"])
    axes[1].set_xlabel("Multimodal Training Worlds N")
    axes[1].set_ylabel("3D Metric Localization Error (mm)")
    axes[1].set_title("B. 3D Localization Error vs N")
    axes[1].legend(frameon=False, fontsize=7.6)

    # Panel C: Wall-Thickness Diagnostics (OOD Vis-CF-60 vs In-Support 8mm/13mm) + Grounding
    bar_runs = [
        ("4B@4.8k\nFrozenViT", "w1b_4B_mm_full_decimal_N4800"),
        ("4B@4.8k\nViTLast4", "w1b_4B_mm_vitlast4_N4800"),
        ("4B@9.6k\nFrozenViT", "w1a_4B_mm_full_decimal_N9600"),
    ]
    present = [(lbl, rid) for lbl, rid in bar_runs if rid in ckpts]
    if present:
        x = np.arange(len(present))
        w = 0.25
        v_insup_dir = [ckpts[rid]["suites"]["vis_cf_wall_insupport_20"]["wall_directional_05mm_pct"] or 0.0 for _, rid in present]
        v_insup_str = [ckpts[rid]["suites"]["vis_cf_wall_insupport_20"]["wall_strict_abs_diff_pct"] or 0.0 for _, rid in present]
        v_ood_dir = [ckpts[rid]["suites"]["vis_cf60"]["wall_directional_05mm_pct"] or 0.0 for _, rid in present]
        axes[2].bar(x - w, v_insup_dir, w, color="#1b9e77", label="InSup Wall Dir (>0.5mm)")
        axes[2].bar(x, v_insup_str, w, color="#1b6ca8", label="InSup Wall Strict (<3mm)")
        axes[2].bar(x + w, v_ood_dir, w, color="#d95f02", label="OOD Vis-CF60 Wall Dir")
        axes[2].set_xticks(x)
        axes[2].set_xticklabels([lbl for lbl, _ in present])
        axes[2].set_ylim(0, 108)
        axes[2].set_ylabel("Pair Pass Rate (%)")
        axes[2].legend(frameon=False, fontsize=7.4, loc="upper left")
    axes[2].set_title("C. Wall Discrimination (In-Support vs OOD)")

    fig.suptitle("Nuxel v0.7 Axis 3: Dual-View RGB -> Nuxel Multimodal Scaling & ViT-Last4 Ablation", fontsize=11.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig20_axis4(ckpts: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    ks = [1, 2, 4, 6, 8]
    mo_runs = [
        ("FullDecimal_Canon", "w1a_4B_mo_canon_N4000", "o-"),
        ("FullDecimal_NonCanon", "w1a_4B_mo_noncanon_N4000", "s--"),
        ("CompactJSON_Canon", "w1b_4B_mo_compact_json_N4000", "^-."),
    ]
    for lbl, rid, fmt in mo_runs:
        if rid not in ckpts:
            continue
        by_k = ckpts[rid]["suites"]["mo_test_500"]["by_k"]
        ys_full = [by_k[str(k)]["s_joint_full_pct"] for k in ks]
        ys_pobj = [by_k[str(k)]["p_obj_pct"] for k in ks]
        ys_base = [by_k[str(k)]["indep_error_baseline_p1_pow_k_pct"] for k in ks]
        axes[0].plot(ks, ys_full, fmt, color=COLORS[lbl], lw=2.2, ms=6.8, label=lbl)
        for k, y in zip(ks, ys_full):
            axes[0].annotate(f"{y:.0f}", (k, y), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7.8, color=COLORS[lbl])
        axes[1].plot(ks, ys_pobj, fmt, color=COLORS[lbl], lw=2.0, ms=6.5, label=f"{lbl} p_obj(K)")
        if lbl == "FullDecimal_Canon":
            axes[0].plot(ks, ys_base, ":", color="#666666", lw=1.4, label="Canon indep. p_obj(1)^K")

    for ax in axes:
        ax.axvline(7.0, color="#aa0000", ls="--", lw=1.1, alpha=0.7)
        ax.text(7.15, 10, "Zero-Shot\nK=8 OOD", color="#aa0000", fontsize=8, fontweight="bold")
        ax.set_xticks(ks)
        ax.set_xlabel("Dynamic Bodies per Scene (K)")
        ax.set_ylim(0, 106)
        ax.legend(frameon=False, loc="lower left")

    axes[0].set_ylabel("Whole-Scene Joint Physics Success S_joint_full (%)")
    axes[0].set_title("A. Cluttered Scene Scaling & K=8 Extrapolation (H6)")
    axes[1].set_ylabel("Per-Object Pass Rate p_obj(K) (%)")
    axes[1].set_title("B. Per-Object Compositional Degradation")

    fig.suptitle("Nuxel v0.7 Axis 4: Multi-Object Cluttered Scene-Complexity Scaling (K=1..8, Qwen3-VL-4B, N=4,000)", fontsize=11.5, fontweight="bold", y=1.02)
    fig.tight_layout()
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
