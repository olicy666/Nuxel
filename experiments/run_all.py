"""Run all benchmarks and create publication figures and exact summary tables."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .run_bench1_geometry import run as run_bench1
from .run_bench2_calibration import run as run_bench2
from .run_bench3_cross_physics import run as run_bench3
from .run_bench4_llm_blender_mujoco import run as run_bench4


PALETTE = ("#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#333333")


def _save_figures(out: Path, b1: dict, b2: dict, b3: dict, b4: dict) -> None:
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "figure.dpi": 120})

    # Fig 1: Geometry accuracy, anti-floater, and 5-body full-scene compactness
    names = list(b1["aggregate_mean"])
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), constrained_layout=True)
    x = np.arange(len(names))
    axes[0].bar(x, [100.0 * b1["aggregate_mean"][n]["inside_outside_acc"] for n in names], color=PALETTE[:len(names)])
    axes[0].set_title("Inside/Outside Sign Accuracy (%)")
    axes[0].set_ylim(0, 108)
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_xticks(x, names, rotation=30, ha="right")

    axes[1].bar(x, [100.0 * b1["aggregate_mean"][n]["floater_false_contact_rate"] for n in names], color=PALETTE[:len(names)])
    axes[1].set_title("Free-Space Floater False-Contact (%)")
    axes[1].set_ylabel("False-Contact (%)")
    axes[1].set_xticks(x, names, rotation=30, ha="right")

    compact = b1["full_scene_compactness"]
    cn = list(compact)
    cx = np.arange(len(cn))
    axes[2].bar(cx, [compact[n]["primitive_count"] for n in cn], color=PALETTE[:len(cn)])
    axes[2].set_yscale("log")
    axes[2].set_title("Full 5-Body Scene Primitives (log)")
    axes[2].set_ylabel("Primitives (log scale)")
    axes[2].set_xticks(cx, cn, rotation=30, ha="right")
    fig.savefig(out / "fig1_geometry_comparison.png", dpi=300)
    plt.close(fig)

    # Fig 2: Counterfactual Twins calibration, fragile crush rate, and SWAP outlier drift
    methods = list(b2["aggregate_mean"])
    short_m = [m.split(" (")[0] for m in methods]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), constrained_layout=True)
    x = np.arange(len(methods))
    width = 0.36
    axes[0].bar(x - width / 2, [b2["aggregate_mean"][m]["mae_reduction_pct"] for m in methods], width, label="Rel. MAE Reduction (%)", color="#0072B2")
    axes[0].bar(x + width / 2, [b2["aggregate_mean"][m]["fragile_crush_rate_pct"] for m in methods], width, label="Fragile Twin Crush Rate (%)", color="#D55E00")
    axes[0].set_title("Counterfactual Twins: Calibration vs Fragile Safety")
    axes[0].set_ylabel("Percentage (%)")
    axes[0].set_ylim(0, 110)
    axes[0].set_xticks(x, short_m, rotation=22, ha="right")
    axes[0].legend(frameon=False, loc="upper left")

    drifts = [b2["aggregate_mean"][m]["swap_friction_drift"] for m in methods]
    bars = axes[1].bar(x, drifts, color=PALETTE[:len(methods)])
    if max(drifts) > 10.0:
        axes[1].set_yscale("symlog", linthresh=0.01)
    for bar, val in zip(bars, drifts):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2.0,
            max(val, 1e-4),
            f"{val:.4f}" if val < 1.0 else f"{val:.1f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    axes[1].set_title("SWAP Local-Patch Outlier Friction Drift (lower is better)")
    axes[1].set_ylabel("Friction Mean Drift |mu - mu*|")
    axes[1].set_xticks(x, short_m, rotation=22, ha="right")
    fig.savefig(out / "fig2_calibration_swap.png", dpi=300)
    plt.close(fig)

    # Fig 3: Cross-gravity (Earth/Mars/Moon) & cross-scale (0.5x/1.0x/2.0x) transfer
    policies = list(b3["aggregate_mean"])
    fig, ax = plt.subplots(figsize=(10.5, 3.9), constrained_layout=True)
    buckets = [
        ("Earth 1g", "cross_gravity", "earth"),
        ("Mars 0.38g", "cross_gravity", "mars"),
        ("Moon 0.16g", "cross_gravity", "moon"),
        ("Scale 0.5x", "cross_scale", "0.5x"),
        ("Scale 1.0x", "cross_scale", "1.0x"),
        ("Scale 2.0x", "cross_scale", "2.0x"),
    ]
    rows = b3["cases"]
    values = [
        [
            100.0 * float(np.mean([r["policies"][p]["passed"] for r in rows if r["suite"] == suite and r["gravity"] == label]))
            for _, suite, label in buckets
        ]
        for p in policies
    ]
    x = np.arange(len(buckets))
    n_pol = max(1, len(policies))
    width = 0.80 / n_pol
    for i, (p, vals) in enumerate(zip(policies, values)):
        offset = (i - 0.5 * (n_pol - 1)) * width
        ax.bar(x + offset, vals, width, label=p.split(" (")[0], color=PALETTE[i % len(PALETTE)])
    ax.axvline(2.5, color="#888888", linestyle="--", linewidth=1.0)
    ax.set_xticks(x, [title for title, _, _ in buckets])
    ax.set_ylim(0, 118)
    ax.set_ylabel("Task Success Rate (%)")
    ax.set_title(f"Cross-Gravity & Cross-Scale Zero-Shot Transfer (Engine: {b3['engine']})")
    ax.legend(frameon=False, ncol=min(4, n_pol), loc="upper center", fontsize=8)
    fig.savefig(out / "fig3_cross_physics.png", dpi=300)
    plt.close(fig)

    # Fig 4: Frozen LLM comparison across 7 3D representations
    agg4 = b4.get("aggregate_mean", {})
    if agg4:
        names4 = list(agg4.keys())
        success = [agg4[n].get("success_rate_pct", 0.0) for n in names4]
        crush = [agg4[n].get("crush_rate_pct", 0.0) for n in names4]
        fig, ax = plt.subplots(figsize=(11.5, 4.2), constrained_layout=True)
        x = np.arange(len(names4))
        w = 0.36
        ax.bar(x - w / 2, success, w, label="Task Success Rate (%)", color="#009E73")
        ax.bar(x + w / 2, crush, w, label="Crush Rate (%)", color="#D55E00")
        ax.set_ylim(0, 112)
        ax.set_ylabel("Percentage (%)")
        ax.set_title(f"Frozen VLM/LLM Manipulation & Reasoning ({b4.get('llm_model', 'offline')})")
        ax.set_xticks(x, [n.split(" (")[0] for n in names4], rotation=28, ha="right")
        ax.legend(frameon=False, loc="upper left")
        fig.savefig(out / "fig4_llm_comparison.png", dpi=300)
        plt.close(fig)


def _tables(out: Path, b1: dict, b2: dict, b3: dict, b4: dict) -> None:
    lines = [
        "# Physel-3D Benchmark Summary",
        "",
        f"## Bench 1: Geometry Fidelity (backend={b1['backend']}, n_iters={b1['n_iters']})",
        "",
        "| Representation | Inside/Out Acc (%) | Surface RMSE (m) | Normal Err (deg) | Floater False-Contact (%) | Primitives | Query FPS |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, row in b1["aggregate_mean"].items():
        lines.append(
            f"| {name} | {100.0 * row['inside_outside_acc']:.2f} | {row['surface_rmse']:.5f} | "
            f"{row['normal_error_deg']:.2f} | {100.0 * row['floater_false_contact_rate']:.2f} | "
            f"{row['primitive_count']:.1f} | {row['query_fps']:.0f} |"
        )
    if "shared_corruption_stress" in b1:
        lines += [
            "",
            "### Bench 1b: Shared 3% Off-Surface Input-Corruption Stress Test",
            "",
            "| Representation | Inside/Out Acc (%) | Surface RMSE (m) | Normal Err (deg) | Floater False-Contact (%) |",
            "|---|---:|---:|---:|---:|",
        ]
        for name, row in b1["shared_corruption_stress"]["aggregate_mean"].items():
            lines.append(
                f"| {name} | {100.0 * row['inside_outside_acc']:.2f} | {row['surface_rmse']:.5f} | "
                f"{row['normal_error_deg']:.2f} | {100.0 * row['floater_false_contact_rate']:.2f} |"
            )
    lines += [
        "",
        "### Full 5-Body Scene Compactness (`multi_body_desk`)",
        "",
        "| Representation | Primitives | Bytes | Est. LLM Tokens |",
        "|---|---:|---:|---:|",
    ]
    for name, row in b1["full_scene_compactness"].items():
        lines.append(f"| {name} | {row['primitive_count']} | {row['byte_size']} | {row['estimated_tokens']} |")

    lines += [
        "",
        "## Bench 2: Counterfactual Twins Online Calibration & SWAP Outlier Robustness",
        "",
        "| Method | Rel. MAE Red. (%) | Mass MAE (kg) | Stiffness MAE (N/m) | Friction MAE | Crush All / Fragile (%) | Ultra-Fragile Abstain (%) | SWAP Drift / Patch Logged (%) | Std Red. (%) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, row in b2["aggregate_mean"].items():
        lines.append(
            f"| {name} | {row['mae_reduction_pct']:.2f} | {row['mass_mae']:.4f} | {row['stiffness_mae']:.2f} | "
            f"{row['friction_mae']:.4f} | {row['crush_rate_pct']:.1f} / {row['fragile_crush_rate_pct']:.1f} | "
            f"{row.get('ultra_fragile_abstain_pct', 0.0):.1f} | "
            f"{row['swap_friction_drift']:.4f} / {row.get('swap_patch_logged_pct', 0.0):.0f} | "
            f"{row['uncertainty_std_reduction_pct']:.2f} |"
        )

    lines += [
        "",
        f"## Bench 3: Cross-Gravity & Cross-Scale Transfer (engine={b3['engine']})",
        "",
        "| Policy | Overall Success (%) | Cross-Gravity (%) | Cross-Scale (%) | Overshoot (%) | Trajectory MAE (m) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, row in b3["aggregate_mean"].items():
        lines.append(
            f"| {name} | {row['success_rate_pct']:.2f} | {row['cross_gravity_success_pct']:.2f} | "
            f"{row['cross_scale_success_pct']:.2f} | {row['overshoot_rate_pct']:.2f} | {row['trajectory_mae_m']:.4f} |"
        )

    lines += [
        "",
        f"## Bench 4: Frozen LLM/VLM Comparison ({b4.get('llm_model')}, status={b4.get('llm_status')})",
        "",
        "| Representation | Success | Ever-Crushed (%) | First-Try Crush (%) | Mean LLM Calls | Mean Probes | Compiler Repairs | Est. Input Tokens |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, row in b4.get("aggregate_mean", {}).items():
        if "successful_tasks" in row:
            lines.append(
                f"| {name} | {row['successful_tasks']}/{row['total_tasks']} ({row['success_rate_pct']:.1f}%) | "
                f"{row.get('ever_crushed_rate_pct', row['crush_rate_pct']):.1f} | "
                f"{row.get('first_try_crush_rate_pct', 0.0):.1f} | {row.get('mean_llm_calls', row['mean_rounds']):.2f} | "
                f"{row['mean_probes']:.2f} | {row['mean_compiler_repairs']:.2f} | {row['mean_input_tokens_est']:.0f} |"
            )
        else:
            lines.append(f"| {name} | skipped_offline | - | - | - | - | - | {row['mean_input_tokens_est']:.0f} |")

    (out / "summary_tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(args):
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    b1 = run_bench1(out, args.backend, args.n_iters)
    b2 = run_bench2(out)
    b3 = run_bench3(out)
    b4 = run_bench4(
        out,
        args.llm_base_url,
        args.llm_model,
        args.api_key,
        args.max_rounds,
        args.skip_llm_if_offline,
    )
    _save_figures(out, b1, b2, b3, b4)
    _tables(out, b1, b2, b3, b4)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--backend", default="auto")
    parser.add_argument("--n-iters", type=int, default=160)
    parser.add_argument("--llm-base-url", default="http://127.0.0.1:8192/v1")
    parser.add_argument("--llm-model", default="Qwen/Qwen3-VL-4B-Instruct")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--max-rounds", type=int, default=4)
    parser.add_argument("--skip-llm-if-offline", action="store_true")
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
