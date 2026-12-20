#!/usr/bin/env python3
"""Render fig26_nuxel_v20_gpu_scaling_closedloop.png 100% from synced GPU/CPU JSON artifacts.

Every displayed metric, count, denominator, overlap count, truncation count, CI, and p-value
is computed directly from the JSON files under `results_v20_gpu/` with zero hardcoded metrics.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest

REPO = Path(__file__).resolve().parents[1]
DEFAULT_RES = REPO / "results_v20_gpu"
DEFAULT_OUT = REPO / "docs" / "assets" / "fig26_nuxel_v20_gpu_scaling_closedloop.png"


def _req(mapping: dict, key: str):
    if key not in mapping or mapping[key] is None:
        raise KeyError(f"Required JSON key missing or null: {key!r}")
    return mapping[key]


def fmt_p(p: float) -> str:
    if p < 1e-4:
        exp = int(np.floor(np.log10(p)))
        mant = p / (10 ** exp)
        return f"p={mant:.1f}e{exp}"
    return f"p={p:.3f}"


def main() -> None:
    ap = argparse.ArgumentParser(description="Render 100% JSON-driven Fig. 26 from results_v20_gpu/")
    ap.add_argument("--res-dir", type=Path, default=DEFAULT_RES)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--artifact-copy", type=Path, default=None)
    args = ap.parse_args()

    res_dir: Path = args.res_dir
    d_2b = json.loads((res_dir / "mm_grounded_v2" / "eval_v10_4B_mm_grounded_v2.json").read_text(encoding="utf-8"))
    d_2b_preds = json.loads((res_dir / "mm_grounded_v2" / "preds" / "v10_4B_mm_grounded_v2.json").read_text(encoding="utf-8"))
    d_2b_prov = json.loads((res_dir / "mm_grounded_v2" / "stage1_linux_recheck_provenance.json").read_text(encoding="utf-8"))
    d_2a = json.loads((res_dir / "urdf_h2h_neutral" / "urdf_vs_nuxel_train_h2h.json").read_text(encoding="utf-8"))
    d_v20 = json.loads((res_dir / "v20_vlm_scaling" / "v20_vlm_scaling_eval.json").read_text(encoding="utf-8"))
    d_v20_tr = json.loads((res_dir / "v20_vlm_scaling" / "v20_vlm_train_summary.json").read_text(encoding="utf-8"))
    d_v20_man = json.loads((res_dir / "v20_vlm_scaling" / "phase0_v20_manifest.json").read_text(encoding="utf-8"))
    scales = sorted(int(k) for k in d_v20["scales_mode1"].keys())
    if not scales:
        raise ValueError("No scales found in v20_vlm_scaling_eval.json")
    max_s = str(scales[-1])
    rows_max_path = res_dir / "v20_vlm_scaling" / f"closed_loop_rows_N{max_s}.json"
    if not rows_max_path.exists():
        raise FileNotFoundError(f"Missing scale-matched closed-loop rows: {rows_max_path}")
    rows_max = json.loads(rows_max_path.read_text(encoding="utf-8"))
    expected_n_test = int(_req(d_v20["closed_loop_mode2"][max_s], "n_test"))
    if len(rows_max) != expected_n_test:
        raise ValueError(f"Row count mismatch in {rows_max_path}: {len(rows_max)} vs n_test={expected_n_test}")
    row_ids = [r["id"] for r in rows_max]
    if len(set(row_ids)) != expected_n_test:
        raise ValueError(f"Duplicate or missing row IDs in {rows_max_path}")
    te_jsonl_path = res_dir / "v20_vlm_scaling" / "data" / f"v20_test_{expected_n_test}.jsonl"
    if not te_jsonl_path.exists():
        raise FileNotFoundError(f"Missing required test manifest for strict ID verification: {te_jsonl_path}")
    te_ids = [json.loads(line)["id"] for line in te_jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if row_ids != te_ids:
        raise ValueError(f"Row ID order mismatch between {rows_max_path} and {te_jsonl_path}")

    # --- Global provenance checks computed strictly from JSON ---
    mj_ver = str(_req(d_2b_prov, "mujoco"))

    # Total truncation count across Stage 1, Stage 2, and Stage 3
    trunc_s1 = sum(
        int(bool(item["truncated"]))
        for suite_items in d_2b_preds["suites"].values()
        for item in suite_items
    )
    trunc_s2 = sum(
        int(_req(d_2a["arms"][arm]["infer"][suite], "truncation_count"))
        for arm in ("full_decimal", "urdf_xml")
        for suite in ("mm_hard_100", "mm_si_100")
    )
    trunc_s3 = sum(
        int(_req(sc_info, "trunc_full")) + int(_req(sc_info, "trunc_c0"))
        for sc_info in d_v20_tr["scales"].values()
    )
    trunc_total = trunc_s1 + trunc_s2 + trunc_s3

    ov_test_map = _req(d_v20_man["phase0_audit"], "disjoint_band_overlaps_train_vs_test")
    ov_val_map = _req(d_v20_man["phase0_audit"], "disjoint_band_overlaps_train_vs_val")
    ov_sum = sum(int(v) for v in ov_test_map.values())
    ov_val_sum = sum(int(v) for v in ov_val_map.values())
    ov_tot = len(ov_test_map)
    if ov_val_sum != ov_sum:
        raise ValueError(f"Train/val overlap ({ov_val_sum}) != train/test overlap ({ov_sum})")

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "axes.titlesize": 11.6,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.0,
        "xtick.labelsize": 9.1,
        "ytick.labelsize": 9.1,
        "legend.fontsize": 8.4,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
    })

    C_NUXEL = "#0F766E"
    C_NUXEL_LT = "#14B8A6"
    C_URDF = "#D97706"
    C_OPEN = "#64748B"
    C_ACCENT = "#2563EB"
    C_RED = "#DC2626"
    C_PURPLE = "#7C3AED"
    C_GOLD = "#B45309"

    fig, axes = plt.subplots(2, 2, figsize=(16.8, 11.8), dpi=220)
    fig.subplots_adjust(left=0.055, right=0.955, top=0.885, bottom=0.075, wspace=0.25, hspace=0.35)

    fig.suptitle(
        f"Nuxel v2.0 Single-GPU Real-VLM Evaluation (Qwen3-VL-4B · 1× RTX 4090/Stage · MuJoCo {mj_ver})",
        fontsize=14.6,
        fontweight="bold",
        color="#0F172A",
        y=0.962,
    )
    fig.text(
        0.5,
        0.927,
        f"3 serial 1-GPU stages  |  {trunc_total} truncations across all runs  |  {ov_sum}/{ov_tot} held-out band overlaps  |  Vision-only C0 init (no GT pose input; sim-assisted exec)",
        ha="center",
        va="center",
        fontsize=9.8,
        color="#475569",
    )

    # =========================================================================
    # PANEL A: Stage 2 (2A) Neutral-Prompt URDF vs Nuxel Head-to-Head (MM-SI-100)
    # =========================================================================
    ax = axes[0, 0]
    n_train_2a = int(_req(d_2a, "n_train"))
    n_test_2a = int(_req(d_2a, "n_test"))
    ev_nux = d_2a["eval"]["full_decimal"]["mm_si_100"]
    ev_urd = d_2a["eval"]["urdf_xml"]["mm_si_100"]
    ev_nux_h = d_2a["eval"]["full_decimal"]["mm_hard_100"]
    ev_urd_h = d_2a["eval"]["urdf_xml"]["mm_hard_100"]
    st_si = d_2a["paired_primary_urdf_native_stats"]["mm_si_100"]
    solid_n = int(_req(ev_nux, "solid_only_count"))
    urd_ceil_full = float(_req(d_2a["gt_roundtrip_ceiling"]["urdf_xml"], "full_physics_s_joint_vis_pct"))
    solid_ceil_nux = float(_req(d_2a["gt_roundtrip_ceiling"]["full_decimal"], "solid_only_urdf_native_joint_pct"))
    solid_ceil_urd = float(_req(d_2a["gt_roundtrip_ceiling"]["urdf_xml"], "solid_only_urdf_native_joint_pct"))
    if solid_ceil_nux != solid_ceil_urd:
        raise ValueError(f"Expected equal solid-only ceiling, got {solid_ceil_nux} vs {solid_ceil_urd}")

    cats_a = [
        f"URDF-Native\nJoint (All {n_test_2a})",
        f"Solid-Only {solid_n}\n(Equal {solid_ceil_nux:.0f}% Ceil.)",
        "Equalized\nMuJoCo Stable",
        "Full-Physics\nS_joint_vis",
    ]
    nux_vals = [
        float(_req(ev_nux, "primary_urdf_native_joint_pct")),
        float(_req(ev_nux, "primary_solid_only_56_urdf_native_joint_pct")),
        float(_req(ev_nux, "primary_equalized_stable_pct")),
        float(_req(ev_nux, "expressivity_s_joint_full_vis_pct")),
    ]
    urd_vals = [
        float(_req(ev_urd, "primary_urdf_native_joint_pct")),
        float(_req(ev_urd, "primary_solid_only_56_urdf_native_joint_pct")),
        float(_req(ev_urd, "primary_equalized_stable_pct")),
        float(_req(ev_urd, "expressivity_s_joint_full_vis_pct")),
    ]
    x = np.arange(len(cats_a))
    w = 0.35
    b1 = ax.bar(x - w / 2, nux_vals, w, label="Nuxel (full_decimal)", color=C_NUXEL, edgecolor="white", linewidth=0.7)
    b2 = ax.bar(x + w / 2, urd_vals, w, label="URDF (urdf_xml)", color=C_URDF, edgecolor="white", linewidth=0.7)

    for bar in b1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.6, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=C_NUXEL)
    for idx, bar in enumerate(b2):
        h = bar.get_height()
        lbl = f"{h:.1f}%\n({urd_ceil_full:.0f}% ceil)" if idx == 3 else f"{h:.1f}%"
        x_off = 0.03 if idx == 3 else 0.0
        ax.text(bar.get_x() + bar.get_width() / 2 + x_off, h + 1.6, lbl, ha="center", va="bottom", fontsize=7.7 if idx == 3 else 8.8, fontweight="bold", color=C_GOLD)

    st_all = st_si["primary_urdf_native_joint_all100"]
    st_s56 = st_si["primary_urdf_native_joint_solid56"]
    for idx, st_obj in enumerate([st_all, st_s56]):
        pv = float(_req(st_obj, "mcnemar_exact_p"))
        nw = int(_req(st_obj, "nuxel_only_wins"))
        uw = int(_req(st_obj, "urdf_only_wins"))
        y_top = max(nux_vals[idx], urd_vals[idx]) + 10.5
        ax.plot([idx - w / 2, idx - w / 2, idx + w / 2, idx + w / 2], [y_top - 2.2, y_top, y_top, y_top - 2.2], color="#334155", lw=0.9)
        ax.text(idx, y_top + 1.2, f"McNemar {nw}v{uw}\n{fmt_p(pv)}", ha="center", va="bottom", fontsize=7.9, color="#1E293B", fontweight="semibold")

    tok_ratio = float(_req(ev_urd, "mean_gen_tokens")) / float(_req(ev_nux, "mean_gen_tokens"))
    spd_ratio = float(_req(ev_urd, "mean_infer_ms_per_world")) / float(_req(ev_nux, "mean_infer_ms_per_world"))
    pos_ratio = float(_req(ev_urd, "vis_pos_mae_mm")) / float(_req(ev_nux, "vis_pos_mae_mm"))
    tr_ratio = float(_req(d_2a["arms"]["urdf_xml"], "train_min")) / float(_req(d_2a["arms"]["full_decimal"], "train_min"))
    p_pos = float(_req(st_si, "pos_wilcoxon_n_and_p")[1])
    parse_nux = float(_req(ev_nux, "parse_compile_rate_pct"))
    parse_urd = float(_req(ev_urd, "parse_compile_rate_pct"))
    hard_nux = float(_req(ev_nux_h, "primary_urdf_native_joint_pct"))
    hard_urd = float(_req(ev_urd_h, "primary_urdf_native_joint_pct"))

    info_a = (
        f"MM-SI-{n_test_2a} (MM-Hard: {hard_nux:.1f}% vs {hard_urd:.1f}%) · Parse {parse_nux:.0f}%/{parse_urd:.0f}% & {trunc_s2} trunc\n"
        f"Nuxel advantage: {tok_ratio:.2f}× shorter ({ev_nux['mean_gen_tokens']:.0f} vs {ev_urd['mean_gen_tokens']:.0f} tok) · "
        f"{spd_ratio:.2f}× faster ({ev_nux['mean_infer_ms_per_world']/1000:.1f} vs {ev_urd['mean_infer_ms_per_world']/1000:.1f} s/w)\n"
        f"PosMAE {ev_nux['vis_pos_mae_mm']:.1f} vs {ev_urd['vis_pos_mae_mm']:.1f} mm ({pos_ratio:.2f}×, Wilcoxon {fmt_p(p_pos)}) · "
        f"Train {tr_ratio:.2f}× faster"
    )
    ax.text(
        0.015, 0.975, info_a, transform=ax.transAxes, ha="left", va="top", fontsize=7.7,
        color="#1E293B", bbox=dict(boxstyle="round,pad=0.38", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.8),
    )

    ax.set_xticks(x)
    ax.set_xticklabels(cats_a)
    ax.set_ylim(0, 148)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Success / Stability Rate (%)")
    ax.set_title(f"A. Stage 2 (2A): Neutral-Prompt URDF vs. Nuxel H2H (N={n_train_2a:,})", pad=10, loc="left")
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#94A3B8")
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")

    # =========================================================================
    # PANEL B: Stage 1 (2B) 3D-Hungarian Anti-Prior Grounding (N=9.6k+1.6k)
    # =========================================================================
    ax = axes[0, 1]
    s_hard = d_2b["suites"]["mm_test_100_hard"]
    s_si = d_2b["suites"]["mm_test_100_si"]
    s_gr = d_2b["suites"]["grounding"]
    s_cf = d_2b["suites"]["vis_cf60"]
    n_hard = int(_req(s_hard, "n_eval"))
    n_si = int(_req(s_si, "n_eval"))
    n_cf = int(_req(s_cf, "n_pairs"))

    labels_b = [
        f"MM-Hard-{n_hard}\nFull Vis Joint",
        f"MM-SI-{n_si}\nFull Vis Joint",
        "RGB-Shuffle\nTracks Image",
        "RGB-Shuffle\nStrict <25mm",
        "Binding-Swap\nStrict All-4",
        f"Vis-CF-{n_cf}\nStrict Overall*",
    ]
    vals_b = [
        float(_req(s_hard, "s_joint_full_vis_pct")),
        float(_req(s_si, "s_joint_full_vis_pct")),
        float(_req(s_gr, "rgb_shuffle_unconditional_tracks_image_pct")),
        float(_req(s_gr, "rgb_shuffle_strict_25mm_pct")),
        float(_req(s_gr, "binding_swap_strict_all4_pct")),
        float(_req(s_cf, "overall_strict_pct")),
    ]
    cf_hol = float(_req(s_cf["by_type_strict_pct"], "vis_cf_hollow_vs_solid"))
    cf_stk = float(_req(s_cf["by_type_strict_pct"], "vis_cf_stacked_vs_side"))
    cf_wal = float(_req(s_cf["by_type_strict_pct"], "vis_cf_thin_vs_thick_wall"))
    sub_b = [
        f"{s_hard['vis_pos_mm']['uncapped_valid_mean']:.2f} mm\nHol {s_hard['hollow_f1_pct']:.0f}%",
        f"{s_si['vis_pos_mm']['uncapped_valid_mean']:.2f} mm\nMat {s_si['acc_material_5pct']:.0f}%",
        f"{int(_req(s_gr, 'rgb_shuffle_closer_n'))}/{int(_req(s_gr, 'rgb_shuffle_total_n'))}\nCnt {s_gr['rgb_shuffle_count_match_pct']:.0f}%",
        f"N={int(_req(s_gr, 'rgb_shuffle_total_n'))}\nMatch {s_gr['rgb_shuffle_matched_count_tracks_pct']:.0f}%",
        f"{int(_req(s_gr, 'binding_swap_strict_all4_n'))}/{int(_req(s_gr, 'binding_swap_total_n'))}\n3D Hung.",
        f"Hol {cf_hol:.0f}%\nStk {cf_stk:.0f}%\nWall {cf_wal:.0f}%*",
    ]
    colors_b = [C_NUXEL, C_NUXEL, C_ACCENT, C_ACCENT, C_PURPLE, "#64748B"]
    xb = np.arange(len(labels_b))
    bars_b = ax.bar(xb, vals_b, width=0.68, color=colors_b, edgecolor="white", linewidth=0.8)

    for bar, v, note in zip(bars_b, vals_b, sub_b):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color="#0F172A")
        if v >= 55:
            ax.text(bar.get_x() + bar.get_width() / 2, v * 0.48, note, ha="center", va="center", fontsize=6.9, color="#FFFFFF", fontweight="semibold")

    note_b = (
        f"Color-Perm: pos drift {s_gr['color_perm_pos_drift_mm']:.2f} mm, hollow inv. {s_gr['color_perm_hollow_invariant_pct']:.0f}% · "
        f"Strict Full (Hard/SI): {s_hard['s_joint_full_pct']:.0f}%/{s_si['s_joint_full_pct']:.0f}%\n"
        f"*Honest boundary (Vis-CF-{n_cf}): thin-vs-thick wall strict {s_cf['wall_strict_abs_diff_pct']:.0f}% (dir. >0.5 mm: {s_cf['wall_directional_05mm_pct']:.0f}%)"
    )
    ax.text(
        0.015, 0.975, note_b, transform=ax.transAxes, ha="left", va="top", fontsize=7.6,
        color="#1E293B", bbox=dict(boxstyle="round,pad=0.36", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.8),
    )

    ax.set_xticks(xb)
    ax.set_xticklabels(labels_b)
    ax.set_ylim(0, 128)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Pass / Grounding Rate (%)")
    s1_run_id = str(_req(d_2b, "run_id"))
    ax.set_title(f"B. Stage 1 (2B): {s1_run_id} (3D-Hungarian Grounding)", pad=10, loc="left")
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#94A3B8")
    ax.set_axisbelow(True)

    # =========================================================================
    # PANEL C: Stage 3 (1) Bench-V2-VLM Scaling Curves
    # =========================================================================
    ax = axes[1, 0]
    xs = np.arange(len(scales))
    m1 = d_v20["scales_mode1"]
    m2 = d_v20["closed_loop_mode2"]

    gram = [float(_req(m1[str(s)], "grammar_valid_pct")) for s in scales]
    jacc = [float(_req(m1[str(s)], "joint_type_acc_pct")) for s in scales]
    cl_m2 = [float(_req(m2[str(s)], "vlm_closed_loop_manip_pct")) for s in scales]
    ol_m2 = [float(_req(m2[str(s)], "vlm_open_loop_manip_pct")) for s in scales]
    pos_mm = [float(_req(m1[str(s)], "pos_mae_mm")) for s in scales]
    val_nll = [float(_req(d_v20_tr["scales"][str(s)]["val_ood_nll"], "token_micro_nll")) for s in scales]
    jc_max = _req(m1[str(scales[-1])], "joint_confusion")
    prism_rec_lbl = f"{int(jc_max['prism_pred_on_prism'])}/{int(jc_max['prism_gt'])} Prism"

    l1, = ax.plot(xs, gram, marker="s", lw=2.2, ms=6.2, color="#0EA5E9", label="Mode-1 Grammar Valid (%)")
    l2, = ax.plot(xs, cl_m2, marker="o", lw=2.6, ms=7.0, color=C_NUXEL, label="Mode-2 Strict Closed-Loop (%)")
    l3, = ax.plot(xs, ol_m2, marker="^", lw=2.0, ms=6.2, color=C_OPEN, linestyle="--", label="Mode-2 Open-Loop (%)")
    l4, = ax.plot(xs, jacc, marker="D", lw=2.1, ms=5.8, color=C_PURPLE, label=f"Mode-1 Joint Acc. ({prism_rec_lbl})")

    gram_cfg = [((0, 7), "center", "bottom"), ((0, 7), "center", "bottom"), ((0, 7), "center", "bottom")]
    cl_cfg = [((-4, 9), "center", "bottom"), ((-10, 6), "right", "bottom"), ((-9, 8), "right", "bottom")]
    ol_cfg = [((10, -2), "left", "top"), ((-8, -9), "right", "top"), ((0, -12), "center", "top")]
    j_cfg = [((0, -9), "center", "top"), ((0, -13), "center", "top"), ((9, -9), "left", "top")]
    for i in range(len(scales)):
        ax.annotate(f"{gram[i]:.1f}%", (xs[i], gram[i]), textcoords="offset points", xytext=gram_cfg[i][0], ha=gram_cfg[i][1], va=gram_cfg[i][2], fontsize=8.0, color="#0369A1", fontweight="bold")
        ax.annotate(f"{cl_m2[i]:.1f}%", (xs[i], cl_m2[i]), textcoords="offset points", xytext=cl_cfg[i][0], ha=cl_cfg[i][1], va=cl_cfg[i][2], fontsize=8.2, color=C_NUXEL, fontweight="bold")
        ax.annotate(f"{ol_m2[i]:.1f}%", (xs[i], ol_m2[i]), textcoords="offset points", xytext=ol_cfg[i][0], ha=ol_cfg[i][1], va=ol_cfg[i][2], fontsize=7.9, color="#475569", fontweight="semibold")
        ax.annotate(f"{jacc[i]:.1f}%", (xs[i], jacc[i]), textcoords="offset points", xytext=j_cfg[i][0], ha=j_cfg[i][1], va=j_cfg[i][2], fontsize=7.9, color=C_PURPLE, fontweight="semibold")

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_color(C_RED)
    l5, = ax2.plot(xs, pos_mm, marker="v", lw=2.2, ms=6.6, color=C_RED, linestyle="-.", label="Mode-1 3D PosMAE (mm ↓, right)")
    pos_cfg = [((0, -13), "center", "top"), ((9, 9), "left", "bottom"), ((-8, -10), "right", "top")]
    for i, pm in enumerate(pos_mm):
        ax2.annotate(f"{pm:.1f}mm", (xs[i], pm), textcoords="offset points", xytext=pos_cfg[i][0], ha=pos_cfg[i][1], va=pos_cfg[i][2], fontsize=8.1, color=C_RED, fontweight="bold")

    ax.set_xticks(xs)
    ax.set_xticklabels([f"N={s:,}\n(OOD NLL {nll:.3f})" for s, nll in zip(scales, val_nll)])
    ax.set_xlim(-0.32, 2.38)
    ax.set_ylim(-15, 146)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Accuracy / Success Rate (%)")
    ax2.set_ylim(-12.0, 116.8)
    ax2.set_yticks([0, 20, 40, 60, 80])
    ax2.set_ylabel("3D Position MAE (mm, lower is better)", color=C_RED)
    ax2.tick_params(axis="y", colors=C_RED)

    lines = [l1, l2, l3, l4, l5]
    ax.legend(lines, [l.get_label() for l in lines], loc="upper center", bbox_to_anchor=(0.50, 0.99), ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=7.1, columnspacing=0.9, handlelength=1.9)
    ax.set_title(f"C. Stage 3 (1): Bench-V2-VLM Scaling ({ov_sum}/{ov_tot} Held-Out Band Overlap)", pad=10, loc="left")
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#94A3B8")
    ax.set_axisbelow(True)

    # =========================================================================
    # PANEL D: Stage 3 (1) E2E Closed-Loop Active Probing Breakdown
    # =========================================================================
    ax = axes[1, 1]
    m2_max = m2[max_s]
    n_test_v20 = int(_req(m2_max, "n_test"))
    by_arch = m2_max["by_archetype"]

    arch_order = [
        ("ALL", f"Overall\n(n={n_test_v20})"),
        ("A1_tapered_hollow_vessel", f"A1: Tapered\nVessel (n={int(by_arch['A1_tapered_hollow_vessel']['n'])})"),
        ("A2_bent_handle_eccentric", f"A2: Bent\nHandle (n={int(by_arch['A2_bent_handle_eccentric']['n'])})"),
        ("A3_articulated_chest", f"A3: Neutral\nChest (n={int(by_arch['A3_articulated_chest']['n'])})"),
        ("A4_oil_patch_bounce", f"A4: Oil Patch\n& Bounce (n={int(by_arch['A4_oil_patch_bounce']['n'])})"),
    ]

    open_pcts, closed_pcts, manip_only_pcts, pvals_d, safe_lbls = [], [], [], [], []
    for key, _ in arch_order:
        if key == "ALL":
            open_pcts.append(float(_req(m2_max, "vlm_open_loop_manip_pct")))
            closed_pcts.append(float(_req(m2_max, "vlm_closed_loop_manip_pct")))
            manip_only_pcts.append(float(_req(m2_max, "vlm_manip_only_pct")))
            pvals_d.append(float(_req(m2_max["paired_mcnemar_closed_vs_open"], "p_exact")))
            safe_lbls.append(f"ExecSafe {float(_req(m2_max, 'executed_probe_safety_pct')):.1f}%")
        else:
            rs = [r for r in rows_max if r["archetype"] == key]
            ad = by_arch[key]
            open_pcts.append(float(_req(ad, "open_loop_pct")))
            closed_pcts.append(float(_req(ad, "closed_loop_pct")))
            manip_only_pcts.append(float(_req(ad, "manip_only_pct")))
            co = sum(1 for r in rs if r["closed_loop_ok"] and not r["open_loop_ok"])
            oo = sum(1 for r in rs if r["open_loop_ok"] and not r["closed_loop_ok"])
            pvals_d.append(float(binomtest(co, co + oo, 0.5).pvalue) if (co + oo) > 0 else 1.0)
            if key == "A4_oil_patch_bounce":
                safe_lbls.append(
                    f"Exec {int(_req(ad, 'probes_executed_safe'))}/{int(_req(ad, 'probes_executed'))} ({float(_req(ad, 'executed_probe_safety_pct')):.1f}%)\n"
                    f"WldSafe {int(_req(ad, 'probe_safe_worlds_n'))}/{int(_req(ad, 'n'))}"
                )
            else:
                safe_lbls.append(f"Safe {float(_req(ad, 'executed_probe_safety_pct')):.0f}%")

    xd = np.arange(len(arch_order))
    wd = 0.34
    bd1 = ax.bar(xd - wd / 2, open_pcts, wd, label="VLM C0 Open-Loop", color=C_OPEN, edgecolor="white", linewidth=0.7)
    bd2 = ax.bar(xd + wd / 2, closed_pcts, wd, label="VLM + Nuxel Closed-Loop (Strict)", color=C_NUXEL, edgecolor="white", linewidth=0.7)

    marker_x, marker_y = [], []
    for i, (cp, mp) in enumerate(zip(closed_pcts, manip_only_pcts)):
        if mp - cp > 0.5:
            marker_x.append(xd[i] + wd / 2)
            marker_y.append(mp)
    ax.scatter(marker_x, marker_y, marker="D", s=46, color=C_NUXEL_LT, edgecolor="#0F172A", linewidth=0.9, zorder=5, label="Downstream Manip. (pre-safety gate)")
    for mx, my in zip(marker_x, marker_y):
        ax.annotate(f"{my:.1f}%*", (mx, my), textcoords="offset points", xytext=(9, 0), ha="left", va="center", fontsize=7.9, color="#0F766E", fontweight="bold")

    fp_map = _req(m2_max, "a4_fixed_prior_baselines_pct")
    best_a4_prior = max(float(v) for v in fp_map.values())
    emp_prior = float(_req(fp_map, "train_empirical_mean_scale_matched"))
    ax.plot([4 - 0.38, 4 + 0.38], [best_a4_prior, best_a4_prior], color=C_URDF, linestyle="--", lw=1.8, zorder=4, label=f"A4 Best Fixed-Prior ({best_a4_prior:.1f}%; EmpMean={emp_prior:.0f}%)")

    for bar in bd1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.1, color="#475569", fontweight="bold")
    for i, bar in enumerate(bd2):
        h = bar.get_height()
        if i == 0:
            ax.text(bar.get_x() + bar.get_width() / 2, h - 3.2, f"{h:.1f}%", ha="center", va="top", fontsize=8.1, color="#FFFFFF", fontweight="bold")
        else:
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.3, color=C_NUXEL, fontweight="bold")

    for i in range(len(arch_order)):
        if i == 3:
            top_y = 107.0
        elif i == 2:
            top_y = 104.0
        elif i == 0:
            top_y = 88.0
        elif i == 1:
            top_y = 77.5
        else:
            top_y = 66.0
        ax.text(xd[i], top_y, f"{fmt_p(pvals_d[i])}\n{safe_lbls[i]}", ha="center", va="bottom", fontsize=7.3 if i == 4 else 7.5, color="#1E293B", fontweight="semibold")

    ci_lo, ci_hi = m2_max["paired_mcnemar_closed_vs_open"]["stratified_delta_ci95_pct"]
    delta_ov = float(_req(m2_max, "vlm_closed_minus_open_exact_pp"))
    co_all = int(_req(m2_max["paired_mcnemar_closed_vs_open"], "closed_only"))
    oo_all = int(_req(m2_max["paired_mcnemar_closed_vs_open"], "open_only"))
    a1_3_keys = ("A1_tapered_hollow_vessel", "A2_bent_handle_eccentric", "A3_articulated_chest")
    a1_3_safe_w = sum(int(_req(by_arch[k], "probe_safe_worlds_n")) for k in a1_3_keys)
    a1_3_tot_w = sum(int(_req(by_arch[k], "n")) for k in a1_3_keys)
    a4_ad = by_arch["A4_oil_patch_bounce"]
    a4_c0_exec_mm = float(_req(m2_max["a4_c0_pos_mae_mm"], "executed_mean"))
    med_cum_b = float(_req(m2_max, "median_patch_bytes"))
    med_single_b = float(_req(m2_max, "single_patch_median_bytes"))

    ax.text(
        0.50, 0.988,
        f"Overall Strict vs C0 Open: +{delta_ov:.1f} pp (95% CI [+{ci_lo:.1f}, +{ci_hi:.1f}] pp, McNemar {co_all}v{oo_all}) · All p-values: Strict vs C0 Open\n"
        f"Patch med: {med_cum_b:.0f} B/world ({med_single_b:.0f} B/patch) · A1–A3 safe {a1_3_safe_w}/{a1_3_tot_w} · A4: {a4_ad['probes_executed_safe']}/{a4_ad['probes_executed']} probes safe (C0 exec PosMAE {a4_c0_exec_mm:.2f} mm)",
        transform=ax.transAxes, ha="center", va="top", fontsize=7.15,
        color="#1E293B", bbox=dict(boxstyle="round,pad=0.30", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.8),
    )

    ax.set_xticks(xd)
    ax.set_xticklabels([lbl for _, lbl in arch_order])
    ax.set_ylim(0, 162)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("MuJoCo Manipulation Success (%)")
    ax.set_title(f"D. Stage 3 (1): E2E VLM Active Probing Closed-Loop (N={int(max_s):,}, n={n_test_v20})", pad=10, loc="left")
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#94A3B8")
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, 0.855), ncol=2, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=7.0, columnspacing=0.9)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=220)
    print(f"Saved {args.out} ({args.out.stat().st_size} bytes)")
    if args.artifact_copy is not None:
        args.artifact_copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(args.out, args.artifact_copy)
        print(f"Copied to {args.artifact_copy}")


if __name__ == "__main__":
    main()
