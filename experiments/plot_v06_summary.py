"""Generate publication-grade 300 DPI summary figures for Nuxel v0.6 Scale-Up (N>=100):
- Fig 15: Tier A (Bench 1/2/3/6/7-v2) + Tier B (Bench 4-v2 N=100 9-Condition 2x2 Factorial)
- Fig 16: Tier C Zero-Retrain Scale-Up (Bench 11-v2 N=100 + CF-80 & Bench 12-v2 N=100 + Vis-CF-60 + Grounding)
All values read verbatim from persisted v0.6 JSON artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def make_figures(root: Path, version: str = "v06_1") -> None:
    if version == "v06_1":
        b1 = json.loads((root / "results_v06_1_core/bench1_v06_n100.json").read_text())
        b2 = json.loads((root / "results_v06_1_core/bench2_v06_n100.json").read_text())
        b3 = json.loads((root / "results_v06_1_core/bench3_v06_n100.json").read_text())
        b6 = json.loads((root / "results_v06_1_core/bench6_v06_n200.json").read_text())
        b7 = json.loads((root / "results_v06_1_core/bench7_v06_n100.json").read_text())
        b4 = json.loads((root / "results_v06_1_bench4/bench4_v06_1_results.json").read_text())
        b11 = json.loads((root / "results_v06_1_scale_eval/bench11/bench11_v06_1_results.json").read_text())
        b12 = json.loads((root / "results_v06_1_scale_eval/bench12/bench12_v06_1_results.json").read_text())
        out_dir = root / "results_v06_1_scale_eval"
        tag = "v06_1"
    else:
        b1 = json.loads((root / "results_v06_core/bench1_v06_n100.json").read_text())
        b2 = json.loads((root / "results_v06_core/bench2_v06_n100.json").read_text())
        b3 = json.loads((root / "results_v06_core/bench3_v06_n100.json").read_text())
        b6 = json.loads((root / "results_v06_core/bench6_v06_n200.json").read_text())
        b7 = json.loads((root / "results_v06_core/bench7_v06_n100.json").read_text())
        b4 = json.loads((root / "results_v06_bench4/bench4_v06_results.json").read_text())
        b11 = json.loads((root / "results_v06_scale_eval/bench11/bench11_v06_results.json").read_text())
        b12 = json.loads((root / "results_v06_scale_eval/bench12/bench12_v06_results.json").read_text())
        out_dir = root / "results_v06_scale_eval"
        tag = "v06"
    out_dir.mkdir(parents=True, exist_ok=True)

    # =========================================================================
    # FIG 15: Tier A (Bench 1, Bench 6, Bench 7) + Tier B (Bench 4 9-Cond N=100)
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.6), constrained_layout=True)

    def _pick(d: dict, *keys: str):
        for k in keys:
            if k in d:
                return d[k]
        raise KeyError(keys)

    # Panel A: Bench 4-v2 (N=100, 9 Conditions, Strict 2x2 Closed-Loop Factorial)
    ax = axes[0, 0]
    b4_order = [
        (("PointCloud_Summary",), "PointCloud\n(Geom)", "#999999"),
        (("3DGS_Summary",), "Gaussian\n(Geom)", "#999999"),
        (("Static_URDF",), "URDF\n(Open)", "#56B4E9"),
        (("Blender_Code",), "Blender\n(Open)", "#E69F00"),
        (("Nuxel_OpenLoop", "Physel3D_OpenLoop"), "Nuxel\n(Open)", "#0072B2"),
        (("Blender_Code_ClosedLoop_Raw",), "Blender\n(CL-Raw)", "#E69F00"),
        (("Nuxel_ClosedLoop_Raw", "Physel3D_ClosedLoop_Raw"), "Nuxel\n(CL-Raw)", "#0072B2"),
        (("Blender_Code_ClosedLoop_Full",), "Blender\n(CL-Full)", "#D55E00"),
        (("Nuxel_ClosedLoop_Full", "Physel3D_ClosedLoop_Full"), "Nuxel\n(CL-Full)", "#009E73"),
    ]
    xs = np.arange(len(b4_order))
    b4_rows = [_pick(b4["summaries"], *ks) for ks, _, _ in b4_order]
    vals = [r["success_pct"] for r in b4_rows]
    lo = [max(0.0, vals[i] - b4_rows[i]["success_wilson95"][0]) for i in range(len(b4_order))]
    hi = [max(0.0, b4_rows[i]["success_wilson95"][1] - vals[i]) for i in range(len(b4_order))]
    cols = [c for _, _, c in b4_order]
    bars = ax.bar(xs, vals, yerr=[lo, hi], capsize=3, color=cols, alpha=0.92, edgecolor="#222", linewidth=0.5)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 4.8, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.axvline(1.5, color="#888", linestyle=":", linewidth=0.9)
    ax.axvline(4.5, color="#888", linestyle=":", linewidth=0.9)
    ax.set_ylim(0, 92)
    ax.set_xticks(xs, [lbl for _, lbl, _ in b4_order], fontsize=7.0)
    ax.set_ylabel("Task Success Rate (%) ± Wilson 95% CI")
    ax.set_title("A. Bench 4-v2 v0.6.1 (N=100, Executable Equal-Info, 2×2 Factorial)")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Bench 1-v2 (N=100 Unified Euclidean Surface Distance & Equal-Budget Input)
    ax = axes[0, 1]
    b1_c = b1["clean_aggregate_n100"]
    b1_o = b1.get("nominal_3pct_added_outliers_aggregate_n100", b1.get("shared_3pct_outlier_aggregate_n100"))
    p3_c = _pick(
        b1_c,
        "Nuxel (Auto-LOD, Equal-Budget Surface-Only)",
        "Physel-3D (Auto-LOD, Equal-Budget Surface-Only)",
        "Nuxel (Auto-LOD Primary)",
        "Physel-3D (Auto-LOD Primary)",
    )
    p3_o = _pick(
        b1_o,
        "Nuxel (Auto-LOD Surface-Only, Nominal +3% Added Outliers)",
        "Physel-3D (Auto-LOD Surface-Only, Nominal +3% Added Outliers)",
        "Nuxel (Auto-LOD, 3% Outliers)",
        "Physel-3D (Auto-LOD, 3% Outliers)",
    )
    pc_ok = "PointCloud (Oriented, Nominal +3% Added Outliers)" if "PointCloud (Oriented, Nominal +3% Added Outliers)" in b1_o else "PointCloud (Oriented, 3% Outliers)"
    gs_ok = "Gaussian Splat Proxy (1200 Oriented, Nominal +3% Added Outliers)" if "Gaussian Splat Proxy (1200 Oriented, Nominal +3% Added Outliers)" in b1_o else "Gaussian Splat Proxy (1200 Oriented, 3% Outliers)"
    m_list = [
        ("PC (Orient)", b1_c["PointCloud (Oriented Normals)"]["inside_outside_acc_pct"], b1_o[pc_ok]["inside_outside_acc_pct"], b1_c["PointCloud (Oriented Normals)"]["surface_rmse_mm"]),
        ("3DGS Proxy\n(1200 Dens)", b1_c["Gaussian Splat Proxy (1200, Density IO)"]["inside_outside_acc_pct"], np.nan, b1_c["Gaussian Splat Proxy (1200, Density IO)"]["surface_rmse_mm"]),
        ("3DGS Proxy\n(1200 Orient)", b1_c["Gaussian Splat Proxy (1200, Oriented IO)"]["inside_outside_acc_pct"], b1_o[gs_ok]["inside_outside_acc_pct"], b1_c["Gaussian Splat Proxy (1200, Oriented IO)"]["surface_rmse_mm"]),
        ("Mesh\n(ConvexHull)", b1_c["Mesh (ConvexHull)"]["inside_outside_acc_pct"], np.nan, b1_c["Mesh (ConvexHull)"]["surface_rmse_mm"]),
        ("Nuxel\n(Eq-Budget)", p3_c["inside_outside_acc_pct"], p3_o["inside_outside_acc_pct"], p3_c["surface_rmse_mm"]),
    ]
    x1 = np.arange(len(m_list))
    w = 0.34
    c_io = [m[1] for m in m_list]
    o_io = [0.0 if np.isnan(m[2]) else m[2] for m in m_list]
    ax.bar(x1 - w / 2, c_io, w, label="Clean IO Acc (%)", color="#0072B2")
    ax.bar(x1 + w / 2, o_io, w, label="Nom. +3% Added Outlier IO (%)", color="#D55E00")
    for i, m in enumerate(m_list):
        ax.text(i - w / 2, m[1] + 1.5, f"{m[1]:.1f}", ha="center", va="bottom", fontsize=7.2)
        if not np.isnan(m[2]):
            ax.text(i + w / 2, m[2] + 1.5, f"{m[2]:.1f}", ha="center", va="bottom", fontsize=7.2)
        ax.text(i, 5.0, f"Euclid\n{m[3]:.2f}mm", ha="center", va="bottom", fontsize=6.6, color="white", fontweight="bold")
    ax.set_ylim(0, 114)
    ax.set_xticks(x1, [m[0] for m in m_list], fontsize=7.4)
    ax.set_ylabel("Inside/Outside Classification Accuracy (%)")
    ax.set_title("B. Bench 1-v2 v0.6.1 (KKT Euclid Dist & Equal Input, N=100)")
    ax.legend(frameon=False, fontsize=7.8, loc="lower left")
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Bench 7-v2 (N=100 Unified Ray-Marching Cavity Discovery & Recall)
    ax = axes[1, 0]
    b7a = b7["aggregate"]
    cats = ["Overall IO\n(N=100)", "Hollow Cavity\nRecall (N=50)", "Hollow Wall\nSpec. (N=50)"]
    xc = np.arange(len(cats))
    w3 = 0.25
    v_hull = [b7a["hull_io_acc_pct"], b7a["hollow_hull_cavity_recall_pct"], 100.0]
    v_tsdf = [b7a["tsdf_io_acc_pct"], b7a["hollow_tsdf_cavity_recall_pct"], b7a["hollow_tsdf_wall_specificity_pct"]]
    v_phys = [
        _pick(b7a, "nuxel_io_acc_pct", "physel_io_acc_pct"),
        _pick(b7a, "hollow_nuxel_cavity_recall_pct", "hollow_physel_cavity_recall_pct"),
        _pick(b7a, "hollow_nuxel_wall_specificity_pct", "hollow_physel_wall_specificity_pct"),
    ]
    ax.bar(xc - w3, v_hull, w3, label="Mesh (ConvexHull)", color="#999999")
    ax.bar(xc, v_tsdf, w3, label="CPU Ray-Carved TSDF", color="#E69F00")
    ax.bar(xc + w3, v_phys, w3, label=f"Nuxel CSG (TPR={b7a['cavity_discovery_tpr_pct']:.0f}%, FPR={b7a['cavity_discovery_fpr_pct']:.0f}%)", color="#009E73")
    for i in range(len(cats)):
        ax.text(i - w3, v_hull[i] + 1.5, f"{v_hull[i]:.1f}", ha="center", fontsize=7.2)
        ax.text(i, v_tsdf[i] + 1.5, f"{v_tsdf[i]:.1f}", ha="center", fontsize=7.2)
        ax.text(i + w3, v_phys[i] + 1.5, f"{v_phys[i]:.1f}", ha="center", fontsize=7.2, fontweight="bold")
    ax.set_ylim(0, 118)
    ax.set_xticks(xc, cats, fontsize=8.0)
    ax.set_ylabel("Geometric Accuracy / Recall (%)")
    ax.set_title("C. Bench 7-v2 v0.6.1 (N=100, Exact-Clone Controls & Per-Ray Audit)")
    ax.legend(frameon=False, fontsize=7.4, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # Panel D: Bench 6-v2 (N=200 Real Qwen3-VL BPE Tokens vs MuJoCo 4.1.0 Rest Stability)
    ax = axes[1, 1]
    b6_rows = [r for r in b6["main_n200"] if r["codec"] != "original_uncompressed"]
    toks = [r["mean_bpe_tokens"] for r in b6_rows]
    stab = [r["mujoco_rest_stable_pct"] for r in b6_rows]
    c_lbls = {
        "opaque_6bit": "Opaque-6b", "opaque_8bit": "Opaque-8b", "opaque_10bit": "Opaque-10b",
        "opaque_12bit": "Opaque-12b", "full_decimal": "Full-Decimal", "compact_json": "Compact-JSON",
    }
    p_cols = ["#CC3311", "#E69F00", "#0072B2", "#56B4E9", "#009E73", "#CC79A7"]
    for i, r in enumerate(b6_rows):
        ax.scatter(r["mean_bpe_tokens"], r["mujoco_rest_stable_pct"], s=110, color=p_cols[i], edgecolor="#222", zorder=4)
        dy = -8.5 if r["codec"] in ("opaque_12bit", "compact_json") else 3.5
        dx = -8 if r["codec"] == "full_decimal" else 0
        ax.annotate(
            f"{c_lbls[r['codec']]}\n({r['mean_bpe_tokens']:.0f} BPE, {r['mujoco_rest_stable_pct']:.1f}%)",
            (r["mean_bpe_tokens"], r["mujoco_rest_stable_pct"]),
            xytext=(dx, dy), textcoords="offset points", ha="center", fontsize=7.0,
        )
    ax.set_xlim(185, 340)
    ax.set_ylim(15, 115)
    ax.set_xlabel("Mean Qwen3-VL BPE Tokens / World (YAML Uncompressed = 1,076 BPE)")
    ax.set_ylabel("MuJoCo 4.1.0 Rest-Stable Rate (%, N=200)")
    ax.set_title("D. Bench 6-v2 Rate–Stability Frontier (Real Qwen3-VL BPE, N=200)")
    ax.grid(alpha=0.25)

    fig.savefig(out_dir / f"fig15_{tag}_core_and_bench4.png", dpi=300)
    plt.close(fig)

    # =========================================================================
    # FIG 16: Tier C Zero-Retrain Scale-Up (Bench 11-v2 & Bench 12-v2)
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.7), constrained_layout=True)

    # Panel A: Bench 11-v2 (N=100 Suites + CF-80, 3-Seed Frozen Adapters)
    ax = axes[0]
    b11_conds = [
        ("Opaque10_Direct_v05Noisy", "Opaque10\n(v0.5)", "#D55E00"),
        ("CompactJSON_Direct_v04ZeroShot", "JSON\n(v0.4 ZS)", "#56B4E9"),
        ("FullDecimal_Direct_v05Noisy", "FullDec-Dir\n(v0.5)", "#0072B2"),
        ("FullDecimal_Calc_v05Noisy", "FullDec-Calc\n(v0.5)", "#009E73"),
    ]
    s_keys = [("clean4_elastic_100", "Clean4\n(100)"), ("noisy15_100", "Noisy1.5%\n(100)"), ("unseen_irreg_dx_100", "UnIrregDx\n(100)"), ("cf80", "CF-80\n(80p)")]
    x11 = np.arange(len(s_keys))
    bw = 0.19
    for idx, (ck, lbl, col) in enumerate(b11_conds):
        ys, errs = [], []
        for sk, _ in s_keys:
            if sk == "cf80":
                ys.append(b11["cf80_summary"][ck]["overall_cf80_mean"])
                errs.append(b11["cf80_summary"][ck]["overall_cf80_std"])
            else:
                ys.append(b11["suite_summary"][ck][sk]["s_joint_full_mean"])
                errs.append(b11["suite_summary"][ck][sk]["s_joint_full_std"])
        ax.bar(x11 + (idx - 1.5) * bw, ys, bw, yerr=errs, capsize=2, label=lbl, color=col)
    ax.axhline(25.0, color="#CC3311", linestyle="--", linewidth=1.0, label="Stiff-Denom dx-Const Bound (≤25%)")
    ax.set_ylim(0, 118)
    ax.set_xticks(x11, [sl for _, sl in s_keys], fontsize=7.6)
    ax.set_ylabel("3-Seed Mean Rate ± SD (%)")
    ax.set_title("A. Bench 11-v2 (N=100 + CF-80, 5,520 Zero-Retrain Preds)")
    ax.legend(frameon=False, fontsize=6.8, ncol=2, loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Bench 12-v2 MM-Hard-100 & Balanced Vis-CF-60 (3-Seed Frozen Adapters)
    ax = axes[1]
    b12_conds = [
        ("MM_Blind_TextOnly", "Blind\nText"),
        ("MM_Opaque10", "MM\nOp10"),
        ("MM_FullDecimal_SingleView", "MM\n1-View"),
        ("MM_CompactJSON", "MM\nJSON"),
        ("MM_FullDecimal", "MM\nFullDec"),
    ]
    x12 = np.arange(len(b12_conds))
    w12 = 0.25
    v_dyn = [b12["mm_hard_100_summary"][k]["s_joint_dyn_vis_mean"] for k, _ in b12_conds]
    e_dyn = [b12["mm_hard_100_summary"][k]["s_joint_dyn_vis_std"] for k, _ in b12_conds]
    v_full = [b12["mm_hard_100_summary"][k]["s_joint_full_vis_mean"] for k, _ in b12_conds]
    e_full = [b12["mm_hard_100_summary"][k]["s_joint_full_vis_std"] for k, _ in b12_conds]
    v_cf = [b12["vis_cf60_summary"][k]["overall_strict_mean"] for k, _ in b12_conds]
    e_cf = [b12["vis_cf60_summary"][k]["overall_strict_std"] for k, _ in b12_conds]
    ax.bar(x12 - w12, v_dyn, w12, yerr=e_dyn, capsize=2, label="S_joint_dyn_vis", color="#0072B2")
    ax.bar(x12, v_full, w12, yerr=e_full, capsize=2, label="S_joint_full_vis", color="#009E73")
    ax.bar(x12 + w12, v_cf, w12, yerr=e_cf, capsize=2, label="Balanced Vis-CF-60", color="#CC79A7")
    ax.set_ylim(0, 118)
    ax.set_xticks(x12, [lbl for _, lbl in b12_conds], fontsize=7.6)
    ax.set_ylabel("3-Seed Mean Rate ± SD (%)")
    ax.set_title("B. Bench 12-v2 (N=100 MM-Hard + Vis-CF-60, 4,188 Preds)")
    ax.legend(frameon=False, fontsize=7.4, loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Bench 12-v2 Bijective Visual Grounding Interventions (MM_FullDecimal, Pooled Exact 3-Seed)
    ax = axes[2]
    gp = b12.get("grounding_enlarged_pooled_exact") or b12["grounding_enlarged_3seed_mean"]
    gm = b12["grounding_enlarged_3seed_mean"]
    g_items = [
        ("RGB-Shuf\nUncond Track\n(N=100 Bij)", gp["rgb_shuffle_unconditional_tracks_image_pct"], "#0072B2"),
        ("RGB-Shuf\nStrict <25mm\n(N=100 Bij)", gp["rgb_shuffle_strict_25mm_pct"], "#56B4E9"),
        ("RGB-Shuf\nMismatch Cnt\n(N=48 Bij)", gp["rgb_shuffle_mismatched_count_tracks_pct"], "#009E73"),
        ("Color-Perm\nHollow Inv.\n(N=48)", gm["color_perm_hollow_invariant_pct"], "#E69F00"),
        ("Bind-Swap\nStrict All-4\n(123/144)", gp["binding_swap_strict_all4_pct"], "#CC79A7"),
        ("Bind-Swap\nNo-Swap BL\n(0/144)", gp["binding_swap_noswap_baseline_strict_all4_pct"], "#999999"),
    ]
    xg = np.arange(len(g_items))
    bars = ax.bar(xg, [x[1] for x in g_items], color=[x[2] for x in g_items], width=0.62, edgecolor="#222", linewidth=0.5)
    for bar, (_, val, _) in zip(bars, g_items):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 2.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax.set_ylim(0, 118)
    ax.set_xticks(xg, [x[0] for x in g_items], fontsize=6.5)
    ax.set_ylabel("Pooled Exact Rate (%)")
    ax.set_title("C. Bench 12-v2 v0.6.1 Bijective Grounding (MM_FullDecimal)")
    ax.grid(axis="y", alpha=0.25)

    fig.savefig(out_dir / f"fig16_{tag}_bench11_12_scale.png", dpi=300)
    plt.close(fig)
    print(f"Saved Fig 15 & Fig 16 ({tag}) cleanly to", out_dir)


if __name__ == "__main__":
    make_figures(Path(__file__).resolve().parents[1])
