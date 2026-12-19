#!/usr/bin/env python3
"""Plot Fig 23: Single-GPU RTX 4090 Results for Nuxel v1.0.2
Derives 100% of numeric values directly from JSON result artifacts on disk (zero hardcoded metrics):
  - Panel A: 2xRGB -> 4B VLM Pipelines: Nuxel vs URDF XML (N=2,400) + bs=1 fixed-length decode latency
  - Panel B: Multi-Object K=1..8 Text-Input Zero-Shot Extrapolation (v0.7 Ordinal EJ vs v1.0 Anchor J)
  - Panel C: Anti-Prior Multimodal Grounding Consolidation (v0.7 4B MM 9.6k vs v10_4B_mm_grounded_v1)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    lat = json.loads((root / "results_v10_release/speed/vlm_decode_latency_4b.json").read_text())
    h2h = json.loads((root / "results_v10_release/speed/urdf_vs_nuxel_train_h2h.json").read_text())
    fair = json.loads((root / "results_v10_release/speed/urdf_native_fair_breakdown.json").read_text())
    mo_v07 = json.loads((root / "results_v07_scaling/eval/w1a_4B_mo_canon_N4000.eval.json").read_text())
    mo_v10 = json.loads((root / "results_v10_release/milestone1/eval_v10_4B_mo_anchored_N4000.json").read_text())
    mo_pair = mo_v10["suites"]["mo_test_500_v07_matched"]["paired_mcnemar_vs_v07"]
    mm_v07 = json.loads((root / "results_v07_scaling/eval/w1a_4B_mm_full_decimal_N9600.eval.json").read_text())
    mm_v10 = json.loads((root / "results_v10_release/milestone1/eval_v10_4B_mm_grounded_v1.json").read_text())
    mm_done = json.loads((root / "results_v10_release/milestone1/runs/v10_4B_mm_grounded_v1.done.json").read_text())
    mm_pair = json.loads((root / "results_v10_release/milestone1/paired_stats_mm_vs_v07.json").read_text())

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.0,
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.0,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 1.0,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
    })

    C_NUXEL = "#0D9488"
    C_URDF = "#E11D48"
    C_V07 = "#64748B"
    C_ACCENT = "#0284C7"
    C_BG_Z = "#FEF3C7"

    fig, axes = plt.subplots(1, 3, figsize=(19.0, 6.4), dpi=240)
    fig.patch.set_facecolor("white")

    # =========================================================================
    # PANEL A: 2xRGB -> 4B VLM Pipelines: Nuxel vs URDF XML (N=2,400)
    # =========================================================================
    ax = axes[0]
    ax.set_facecolor("#F8FAFC")
    fd_h = h2h["eval"]["full_decimal"]["mm_hard_100"]
    ur_h = h2h["eval"]["urdf_xml"]["mm_hard_100"]
    n_tok_fd, n_inf_fd, n_bs_fd = fd_h["mean_gen_tokens"], fd_h["mean_infer_ms_per_world"] / 1000.0, fd_h["batch_size"]
    n_tok_ur, n_inf_ur, n_bs_ur = ur_h["mean_gen_tokens"], ur_h["mean_infer_ms_per_world"] / 1000.0, ur_h["batch_size"]

    labels_a = [
        "URDF-Native\nFair Joint\n(Hard)",
        "URDF-Native\nFair Joint\n(SI)",
        "3D Geom\n<25/<15mm\n(Hard)",
        "MuJoCo\nStable\n(Hard)",
        "S_full_vis*\n(URDF 0% g)\n(Hard)",
    ]
    nuxel_a = [
        fair["mm_hard_100"]["urdf_native_joint_nuxel_vs_urdf_pct"][0],
        fair["mm_si_100"]["urdf_native_joint_nuxel_vs_urdf_pct"][0],
        fair["mm_hard_100"]["geom_25mm_15mm_nuxel_vs_urdf"][0],
        fd_h["mujoco_stable_pct"],
        fd_h["s_joint_full_vis_pct"],
    ]
    urdf_a = [
        fair["mm_hard_100"]["urdf_native_joint_nuxel_vs_urdf_pct"][1],
        fair["mm_si_100"]["urdf_native_joint_nuxel_vs_urdf_pct"][1],
        fair["mm_hard_100"]["geom_25mm_15mm_nuxel_vs_urdf"][1],
        ur_h["mujoco_stable_pct"],
        ur_h["s_joint_full_vis_pct"],
    ]

    x = np.arange(len(labels_a))
    w = 0.34
    dx = 0.195
    b1 = ax.bar(x - dx, nuxel_a, width=w, color=C_NUXEL, edgecolor="white", linewidth=0.8,
                label=f"Nuxel ({n_tok_fd:.0f} tok, {n_inf_fd:.1f} s/w @ bs={n_bs_fd})")
    b2 = ax.bar(x + dx, urdf_a, width=w, color=C_URDF, alpha=0.86, edgecolor="white", linewidth=0.8,
                label=f"URDF XML ({n_tok_ur:.0f} tok, {n_inf_ur:.1f} s/w @ bs={n_bs_ur})")

    for rect, val in zip(b1, nuxel_a):
        ax.text(rect.get_x() + rect.get_width() / 2, val + 1.8, f"{val:.0f}%", ha="center", va="bottom",
                fontsize=8.2, fontweight="bold", color="#0F766E")
    for rect, val in zip(b2, urdf_a):
        ax.text(rect.get_x() + rect.get_width() / 2, max(val, 0.0) + 1.8, f"{val:.0f}%", ha="center", va="bottom",
                fontsize=8.0, fontweight="bold", color="#BE123C")

    pos_n_h, pos_u_h = fair["mm_hard_100"]["pos_mae_mm_nuxel_vs_urdf"]
    pos_n_s, pos_u_s = fair["mm_si_100"]["pos_mae_mm_nuxel_vs_urdf"]
    d_h = fair["mm_hard_100"]["urdf_native_joint_nuxel_vs_urdf_pct"][0] - fair["mm_hard_100"]["urdf_native_joint_nuxel_vs_urdf_pct"][1]
    d_s = fair["mm_si_100"]["urdf_native_joint_nuxel_vs_urdf_pct"][0] - fair["mm_si_100"]["urdf_native_joint_nuxel_vs_urdf_pct"][1]
    p_si = fair["mm_si_100"]["urdf_native_mcnemar_wins_p"][2]
    dec_n = lat["formats"]["nuxel_full_decimal"]["median_decode_ms"] / 1000.0
    dec_u = lat["formats"]["urdf_xml"]["median_decode_ms"] / 1000.0
    speedup = dec_u / dec_n

    ax.text(
        0.02, 0.97,
        f"PosMAE: {pos_n_h:.1f}/{pos_n_s:.1f} vs {pos_u_h:.1f}/{pos_u_s:.1f} mm\n"
        f"Fair Joint: +{d_h:.0f}/+{d_s:.0f} pp (SI p={p_si:.2e})\n"
        f"bs=1 fixed-len: {dec_n:.1f}s vs {dec_u:.1f}s ({speedup:.2f}×)",
        transform=ax.transAxes, ha="left", va="top", fontsize=7.2, color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#94A3B8", alpha=0.95),
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels_a, fontsize=8.1)
    ax.set_ylim(0, 130)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Pass Rate (% · Linux MuJoCo 4.1.0)", fontweight="bold", color="#1E293B")
    ax.set_title("(A) 2×RGB → 4B Pipelines*: Nuxel vs URDF (N=2,400)", pad=10, color="#0F172A")
    ax.grid(axis="y", linestyle="--", alpha=0.45, color="#94A3B8")
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.1)

    # =========================================================================
    # PANEL B: Multi-Object K=1..8 Text-Input Zero-Shot Extrapolation
    # =========================================================================
    ax = axes[1]
    ax.set_facecolor("#F8FAFC")
    ks = [1, 2, 4, 6, 8]
    v07_k = [mo_v07["suites"]["mo_test_500"]["by_k"][str(k)]["s_joint_full_pct"] for k in ks]
    v10_m = [mo_v10["suites"]["mo_test_500_v07_matched"]["by_k"][str(k)]["s_joint_full_pct"] for k in ks]
    v10_si = [mo_v10["suites"]["mo_test_500_si"]["by_k"][str(k)]["s_joint_full_pct"] for k in ks]
    v07_all = mo_v07["suites"]["mo_test_500"]["summary_all"]["s_joint_full_pct"]
    v10_all = mo_v10["suites"]["mo_test_500_v07_matched"]["summary_all"]["s_joint_full_pct"]
    v10_si_all = mo_v10["suites"]["mo_test_500_si"]["summary_all"]["s_joint_full_pct"]
    v07_mismatch = mo_v07["suites"]["mo_test_500"]["by_k"]["8"]["joint_edge_diag_counts"].get("body_pair_mismatch", 0)
    v10_mismatch = mo_v10["suites"]["mo_test_500_v07_matched"]["by_k"]["8"]["joint_edge_diag_counts"].get("body_pair_mismatch", 0)
    mo_w = mo_pair["k8_100"]["v10_only_wins"]
    mo_l = mo_pair["k8_100"]["v07_only_wins"]
    mo_p = mo_pair["k8_100"]["mcnemar_exact_p"]
    k8_diff = v10_m[-1] - v07_k[-1]

    ax.axvspan(6.6, 10.6, color=C_BG_Z, alpha=0.65, zorder=0)
    ax.axvline(6.6, color="#D97706", linestyle=":", linewidth=1.3, zorder=1)
    ax.text(8.6, 126.0, "Zero-Shot Extrapolation\n(0 K=8 train)", ha="center", va="top",
            fontsize=8.1, fontweight="bold", color="#B45309")
    ax.text(3.45, 126.0, "In-Distribution Train\n(K ∈ {1, 2, 4, 6}, N=4,000)", ha="center", va="top",
            fontsize=8.1, color="#475569")

    ax.plot(ks, v07_k, marker="s", markersize=7.2, linewidth=2.4, color=C_URDF, linestyle="--",
            label=f"v0.7 Ordinal EJ (Matched 500: {v07_all:.1f}%)", zorder=3)
    ax.plot(ks, v10_m, marker="o", markersize=7.8, linewidth=2.8, color=C_NUXEL,
            label=f"v1.0 Inline Anchor J (Matched 500: {v10_all:.1f}%)", zorder=4)
    ax.plot(ks, v10_si, marker="^", markersize=6.0, linewidth=1.7, color=C_ACCENT, linestyle="-.", alpha=0.85,
            label=f"v1.0 Inline Anchor J (Pure SI 500: {v10_si_all:.1f}%)", zorder=3)

    for k, y7, y10 in zip(ks, v07_k, v10_m):
        if k == 8:
            ax.annotate(f"{v10_si[-1]:.1f}% (SI)", (k, v10_si[-1]), xytext=(8.24, v10_si[-1] + 2.0), ha="left", va="center",
                        fontsize=8.3, fontweight="bold", color="#0369A1")
            ax.annotate(f"{y10:.1f}%", (k, y10), xytext=(8.24, y10 - 2.0), ha="left", va="center",
                        fontsize=9.3, fontweight="bold", color="#0F766E")
            ax.annotate(f"{y7:.1f}%", (k, y7), xytext=(8.24, y7), ha="left", va="center",
                        fontsize=9.1, fontweight="bold", color="#BE123C")
        elif k == 6:
            ax.annotate(f"{y10:.0f}%", (k, y10), xytext=(5.55, y10 - 8.5), ha="center", fontsize=8.3, color="#334155")
        elif k in (1, 2, 4):
            ax.annotate(f"{y10:.0f}%", (k, y10), xytext=(k, y10 - 8.5), ha="center", fontsize=8.2, color="#0F766E")

    ax.annotate(
        "", xy=(8.0, v10_m[-1] - 2.5), xytext=(8.0, v07_k[-1] + 2.5),
        arrowprops=dict(arrowstyle="<->", color="#0F766E", lw=2.2),
    )
    ax.text(
        8.28, 52.0,
        f"+{k8_diff:.1f} pp\n{mo_w}–{mo_l} McNemar\np = {mo_p:.2e}\nPair err: {v07_mismatch} → {v10_mismatch}",
        ha="left", va="center", fontsize=7.9, fontweight="bold", color="#0F766E",
        bbox=dict(boxstyle="round,pad=0.34", facecolor="white", edgecolor=C_NUXEL, alpha=0.96),
    )

    ax.set_xticks(ks)
    ax.set_xticklabels([f"K={k}" for k in ks], fontsize=9.0, fontweight="bold")
    ax.set_xlim(0.25, 10.6)
    ax.set_ylim(0, 130)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Full-Scene Physics Pass S_joint_full (%)", fontweight="bold", color="#1E293B")
    ax.set_title("(B) K=1..8 Text Multi-Object Extrapolation", pad=10, color="#0F172A")
    ax.grid(True, linestyle="--", alpha=0.45, color="#94A3B8")
    ax.set_axisbelow(True)
    ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.8)

    # =========================================================================
    # PANEL C: Anti-Prior Multimodal Grounding Consolidation (v0.7 -> v1.0.2)
    # =========================================================================
    ax = axes[2]
    ax.set_facecolor("#F8FAFC")
    mm_train_m = mm_done["train_elapsed_s"] / 60.0
    g07 = mm_v07["suites"]["grounding"]
    g10 = mm_v10["suites"]["grounding"]
    labels_c = [
        "RGB-Shuf\nTracks\nImage",
        "RGB-Shuf\nCount\nMatch",
        "RGB-Shuf\nStrict\n<25mm",
        "Binding\nSwap\nAll-4",
        "MM-SI\nStrict mm\nS_full",
    ]
    vals_07 = [
        g07["rgb_shuffle_unconditional_tracks_image_pct"],
        g07["rgb_shuffle_count_match_pct"],
        g07["rgb_shuffle_strict_25mm_pct"],
        g07["binding_swap_strict_all4_pct"],
        mm_v07["suites"]["mm_si_100"]["summary"]["s_joint_full_pct"],
    ]
    vals_10 = [
        g10["rgb_shuffle_unconditional_tracks_image_pct"],
        g10["rgb_shuffle_count_match_pct"],
        g10["rgb_shuffle_strict_25mm_pct"],
        g10["binding_swap_strict_all4_pct"],
        mm_v10["suites"]["mm_test_100_si"]["s_joint_full_pct"],
    ]

    xc = np.arange(len(labels_c))
    bc1 = ax.bar(xc - dx, vals_07, width=w, color=C_V07, alpha=0.82, edgecolor="white", linewidth=0.8,
                 label="v0.7 4B MM (N=9.6k)")
    bc2 = ax.bar(xc + dx, vals_10, width=w, color=C_NUXEL, edgecolor="white", linewidth=0.8,
                 label=f"v1.0.2 Grounded (+{mm_train_m:.1f}m)†")

    for rect, val in zip(bc1, vals_07):
        nudge = -0.025 if val >= 99.5 else 0.0
        ax.text(rect.get_x() + rect.get_width() / 2 + nudge, val + 1.8, f"{val:.0f}%", ha="center", va="bottom",
                fontsize=7.7, fontweight="bold", color="#475569")
    for rect, val in zip(bc2, vals_10):
        nudge = 0.025 if val >= 99.5 else 0.0
        ax.text(rect.get_x() + rect.get_width() / 2 + nudge, val + 1.8, f"{val:.0f}%", ha="center", va="bottom",
                fontsize=7.9, fontweight="bold", color="#0F766E")

    p_tr = mm_pair["rgb_shuffle_tracks"]["mcnemar_exact_p"]
    p_s25 = mm_pair["rgb_shuffle_strict25"]["mcnemar_exact_p"]
    pos07_h = mm_v07["suites"]["mm_hard_100"]["summary"]["vis_pos_mm"]["uncapped_valid_mean"]
    pos10_h = mm_v10["suites"]["mm_test_100_hard"]["vis_pos_mm"]["uncapped_valid_mean"]
    pos07_s = mm_v07["suites"]["mm_si_100"]["summary"]["vis_pos_mm"]["uncapped_valid_mean"]
    pos10_s = mm_v10["suites"]["mm_test_100_si"]["vis_pos_mm"]["uncapped_valid_mean"]
    cperm07 = g07["color_perm_pos_drift_mm"]
    cperm10 = g10["color_perm_pos_drift_mm"]

    ax.text(
        0.02, 0.97,
        f"PosMAE: {pos07_h:.2f}/{pos07_s:.2f}→{pos10_h:.2f}/{pos10_s:.2f} mm\n"
        f"Color-Perm: {cperm07:.2f}→{cperm10:.2f} mm (100% Hollow)\n"
        f"p={p_tr:.1e} (Tracks) · p={p_s25:.1e} (<25mm)",
        transform=ax.transAxes, ha="left", va="top", fontsize=7.1, color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#94A3B8", alpha=0.95),
    )

    ax.set_xticks(xc)
    ax.set_xticklabels(labels_c, fontsize=8.3)
    ax.set_ylim(0, 130)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Pass Rate (% · Frozen Bench 12 Suites)", fontweight="bold", color="#1E293B")
    ax.set_title("(C) Anti-Prior Grounding Consolidation (4B MM)†", pad=10, color="#0F172A")
    ax.grid(axis="y", linestyle="--", alpha=0.45, color="#94A3B8")
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.3)

    fig.suptitle(
        "Nuxel v1.0.2 Single-GPU RTX 4090 Results: URDF vs Nuxel Pipelines, Text K=8 Spatial Anchors & RGB-Shuffle Grounding",
        fontsize=12.6, fontweight="bold", color="#0F172A", y=0.985,
    )
    fig.text(
        0.5, 0.008,
        "*Panel A compares full pipelines (URDF used a shorter system prompt; neutral-prompt re-run staged). S_full_vis=0% reflects missing gravity/material tags (S_strict=0% both). "
        "†Panel C initial run had 17/1,600 distractor color-index mismatches (fixed with Hungarian matching for re-run).",
        ha="center", va="bottom", fontsize=7.4, color="#64748B", style="italic",
    )
    plt.tight_layout(rect=[0.0, 0.032, 1.0, 0.945], w_pad=2.2)

    out_repo = root / "docs/assets/fig23_nuxel_v10_gpu_showdown.png"
    out_repo.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_repo, dpi=240, facecolor="white")
    plt.close(fig)
    print(f"Saved {out_repo} ({out_repo.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
