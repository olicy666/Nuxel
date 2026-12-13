"""Benchmark 8 (Stage B) & v0.2 Aggregator: MuJoCo 4.1.0 + Blender 5.0.1 evaluation, figures, and tables."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from physel3d.bridges.blender_bridge import render_with_bpy
from physel3d.bridges.mujoco_bridge import MuJoCoVerifier
from physel3d.interactions import JointEdge
from physel3d.tokenizer import PhyselTokenizer


PALETTE = ("#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9")


def _load_jsonl(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _evaluate_prediction(pred_text: str, gt_record: dict, tok: PhyselTokenizer, verifier: MuJoCoVerifier | None) -> dict:
    gt_world = tok.decode_from_str(gt_record["canonical_tokens"])
    try:
        pred_world = tok.decode_from_str(pred_text)
    except Exception as exc:
        return {"grammar_valid": False, "mujoco_stable": False, "error": str(exc)}

    if not pred_world.bodies or any(len(b.physels) == 0 for b in pred_world.bodies):
        return {"grammar_valid": False, "mujoco_stable": False, "error": "empty body/physels"}

    # Gravity accuracy
    gz_gt = float(gt_world.field.gravity_mps2[2])
    gz_pr = float(pred_world.field.gravity_mps2[2])
    gravity_ok = abs(gz_pr - gz_gt) < 0.30

    # Topology accuracy: exact body count, hollow CSG cavity presence, articulated joint presence
    gt_has_cav = any(p.sign < 0 for b in gt_world.bodies for p in b.physels)
    pr_has_cav = any(p.sign < 0 for b in pred_world.bodies for p in b.physels)
    gt_has_jnt = any(isinstance(e, JointEdge) for e in gt_world.interactions)
    pr_has_jnt = any(isinstance(e, JointEdge) for e in pred_world.interactions)
    topo_ok = (len(pred_world.bodies) == len(gt_world.bodies)) and (pr_has_cav == gt_has_cav) and (pr_has_jnt == gt_has_jnt)

    # Match dynamic bodies to GT dynamic bodies by nearest XY
    gt_dyn = [b for b in gt_world.bodies if b.regime != "fixed"]
    pr_dyn = [b for b in pred_world.bodies if b.regime != "fixed"]
    pos_errs, mass_errs, fric_errs, yield_errs = [], [], [], []
    if gt_dyn and pr_dyn:
        used = set()
        for gb in gt_dyn:
            gcom = gb.com_world()
            best_j, best_d = None, 1e9
            for j, pb in enumerate(pr_dyn):
                if j in used:
                    continue
                d = float(np.linalg.norm(pb.com_world()[:2] - gcom[:2]))
                if d < best_d:
                    best_d, best_j = d, j
            if best_j is None:
                best_j = 0
            used.add(best_j)
            pb = pr_dyn[best_j]
            pos_errs.append(float(np.linalg.norm(pb.com_world() - gcom)))
            gm = max(gb.total_mass_belief().mean, 1e-4)
            pm = pb.total_mass_belief().mean
            mass_errs.append(abs(pm - gm) / gm)
            gf = max(gb.physels[0].belief.friction.mean, 1e-4)
            pf = pb.physels[0].belief.friction.mean
            fric_errs.append(abs(pf - gf) / gf)
            gy = max(gb.physels[0].belief.yield_force_n.mean, 1e-4)
            py = pb.physels[0].belief.yield_force_n.mean
            yield_errs.append(abs(py - gy) / gy)

    mj_stable = False
    mj_diag = "mujoco_unavailable"
    if verifier is not None:
        try:
            roll = verifier.verify_rollout(pred_world, duration_s=0.30)
            mj_stable = bool(roll["passed"])
            mj_diag = roll["diagnostics_text"]
        except Exception as exc:
            mj_stable = False
            mj_diag = f"mujoco_error: {exc}"

    return {
        "grammar_valid": True,
        "mujoco_stable": mj_stable,
        "mujoco_diag": mj_diag,
        "gravity_ok": bool(gravity_ok),
        "topology_ok": bool(topo_ok),
        "cavity_match": bool(pr_has_cav == gt_has_cav),
        "pos_err_mm": float(1000.0 * np.mean(pos_errs)) if pos_errs else None,
        "mass_rel_err_pct": float(100.0 * np.mean(mass_errs)) if mass_errs else None,
        "friction_rel_err_pct": float(100.0 * np.mean(fric_errs)) if fric_errs else None,
        "yield_rel_err_pct": float(100.0 * np.mean(yield_errs)) if yield_errs else None,
    }


def evaluate_bench8(out_dir: Path, preds_json: Path, test_jsonl: Path) -> dict:
    raw = json.loads(preds_json.read_text(encoding="utf-8"))
    test_records = {r["id"]: r for r in _load_jsonl(test_jsonl)}
    tok = PhyselTokenizer(n_bins=256)
    try:
        import mujoco  # noqa: F401
        verifier = MuJoCoVerifier()
    except ImportError:
        verifier = None

    cond_summary = {}
    per_cond_details = {}
    for cname, cdata in raw["conditions"].items():
        rows = []
        for p in cdata["predictions"]:
            gt_rec = test_records[p["id"]]
            ev = _evaluate_prediction(p["prediction"], gt_rec, tok, verifier)
            ev["id"] = p["id"]
            ev["archetype"] = p["archetype"]
            rows.append(ev)
        per_cond_details[cname] = rows
        valid = [r for r in rows if r["grammar_valid"]]
        cond_summary[cname] = {
            "n_samples": cdata["train_info"]["n_samples"],
            "optimizer_steps": cdata["train_info"]["optimizer_steps"],
            "train_time_s": cdata["train_info"].get("train_time_s", 0.0),
            "final_loss": cdata["train_info"].get("final_loss"),
            "grammar_valid_pct": float(100.0 * np.mean([r["grammar_valid"] for r in rows])),
            "mujoco_stable_pct": float(100.0 * np.mean([r["mujoco_stable"] for r in rows])),
            "gravity_acc_pct": float(100.0 * np.mean([r.get("gravity_ok", False) for r in rows])),
            "topology_acc_pct": float(100.0 * np.mean([r.get("topology_ok", False) for r in rows])),
            "pos_err_mm_valid": float(np.mean([r["pos_err_mm"] for r in valid if r["pos_err_mm"] is not None])) if valid else None,
            "mass_rel_err_pct_valid": float(np.mean([r["mass_rel_err_pct"] for r in valid if r["mass_rel_err_pct"] is not None])) if valid else None,
            "friction_rel_err_pct_valid": float(np.mean([r["friction_rel_err_pct"] for r in valid if r["friction_rel_err_pct"] is not None])) if valid else None,
        }

    # Render 3 held-out direct-LLM-generated worlds (from best condition LoRA_Canonical_N1200) in Blender + MuJoCo
    best_name = "LoRA_Canonical_N1200" if "LoRA_Canonical_N1200" in raw["conditions"] else list(raw["conditions"])[-1]
    best_preds = {p["id"]: p["prediction"] for p in raw["conditions"][best_name]["predictions"]}
    render_dir = out_dir / "renders_v02"
    render_dir.mkdir(parents=True, exist_ok=True)
    rendered_demos = []
    chosen_archs = set()
    for r in per_cond_details[best_name]:
        if r["mujoco_stable"] and r["topology_ok"] and r["archetype"] not in chosen_archs:
            chosen_archs.add(r["archetype"])
            gt_w = tok.decode_from_str(test_records[r["id"]]["canonical_tokens"])
            pr_w = tok.decode_from_str(best_preds[r["id"]])
            entry = {"id": r["id"], "archetype": r["archetype"]}
            try:
                gt_b = str(render_dir / f"llm_gt_{r['archetype']}.png")
                pr_b = str(render_dir / f"llm_pred_{r['archetype']}.png")
                render_with_bpy(gt_w, gt_b, samples=20, resolution=(400, 300))
                render_with_bpy(pr_w, pr_b, samples=20, resolution=(400, 300))
                entry["gt_blender"] = gt_b
                entry["pred_blender"] = pr_b
            except Exception as exc:
                entry["blender_error"] = str(exc)
            if verifier is not None:
                try:
                    mj_p = str(render_dir / f"llm_mujoco_{r['archetype']}.png")
                    verifier.verify_rollout(pr_w, duration_s=0.30, render_path=mj_p, width=400, height=300)
                    entry["pred_mujoco"] = mj_p
                except Exception as exc:
                    entry["mujoco_error"] = str(exc)
            rendered_demos.append(entry)
            if len(rendered_demos) >= 3:
                break

    if rendered_demos and all("gt_blender" in d and "pred_blender" in d for d in rendered_demos):
        fig, axes = plt.subplots(len(rendered_demos), 3, figsize=(12.5, 3.6 * len(rendered_demos)), constrained_layout=True)
        if len(rendered_demos) == 1:
            axes = np.asarray([axes])
        for row_i, d in enumerate(rendered_demos):
            axes[row_i, 0].imshow(np.asarray(Image.open(d["gt_blender"])))
            axes[row_i, 0].set_title(f"GT World ({d['archetype']})", fontsize=9.5, fontweight="bold")
            axes[row_i, 0].axis("off")
            axes[row_i, 1].imshow(np.asarray(Image.open(d["pred_blender"])))
            axes[row_i, 1].set_title("LLM Direct Physel-3D (Blender 5)", fontsize=9.5, fontweight="bold")
            axes[row_i, 1].axis("off")
            if "pred_mujoco" in d and Path(d["pred_mujoco"]).exists():
                axes[row_i, 2].imshow(np.asarray(Image.open(d["pred_mujoco"])))
                axes[row_i, 2].set_title("LLM Direct World -> MuJoCo PASS", fontsize=9.5, fontweight="bold")
            axes[row_i, 2].axis("off")
        fig.savefig(out_dir / "demo_v02_llm_direct_worlds.png", dpi=220)
        plt.close(fig)

    result = {
        "benchmark": "bench8_direct_llm_scaling",
        "model_path": raw["model_path"],
        "n_test": raw["n_test"],
        "aggregate": cond_summary,
        "rendered_demos": rendered_demos,
        "details": per_cond_details,
    }
    (out_dir / "bench8_llm_scaling.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def plot_v02_figures_and_tables(out_dir: Path) -> None:
    b5 = json.loads((out_dir / "bench5_canonical.json").read_text())
    b6 = json.loads((out_dir / "bench6_tokenizer.json").read_text())
    b7 = json.loads((out_dir / "bench7_autolod_factory.json").read_text())
    b8_path = out_dir / "bench8_llm_scaling.json"
    b8 = json.loads(b8_path.read_text()) if b8_path.exists() else None

    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "figure.dpi": 130})

    # Fig 5: Canonicalization uniqueness & Rate-Distortion curve
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8), constrained_layout=True)
    sc = b5["scenes"]
    x5 = np.arange(len(sc))
    w = 0.36
    axes[0].bar(x5 - w / 2, [r["uncanon_unique_forms"] for r in sc], w, label="Uncanonicalized", color="#D55E00")
    axes[0].bar(x5 + w / 2, [r["canon_unique_forms"] for r in sc], w, label="Canonicalized (Ours)", color="#009E73")
    axes[0].set_title("Bench 5: Distinct Forms per 40 Symmetries")
    axes[0].set_ylabel("Unique Token Strings (1 = Ideal)")
    axes[0].set_xticks(x5, [r["scene_id"] for r in sc], rotation=28, ha="right")
    axes[0].legend(frameon=False)

    bw = b6["bitwidths"]
    bits = [r["bits"] for r in bw]
    axes[1].plot(bits, [r["pos_rmse_mm"] for r in bw], "o-", label="Pos RMSE (mm)", color="#0072B2", linewidth=2)
    axes[1].plot(bits, [r["sdf_rmse_mm"] for r in bw], "s--", label="SDF RMSE (mm)", color="#009E73", linewidth=2)
    axes[1].set_yscale("log")
    axes[1].set_title("Bench 6: Tokenizer Geometry Rate-Distortion")
    axes[1].set_xlabel("Quantization Bit-Width")
    axes[1].set_ylabel("Error (mm, log scale)")
    axes[1].set_xticks(bits)
    axes[1].legend(frameon=False)

    axes[2].plot(bits, [r["mass_rel_err_pct"] for r in bw], "o-", label="Mass Rel. Err (%)", color="#E69F00", linewidth=2)
    axes[2].plot(bits, [r["stiffness_rel_err_pct"] for r in bw], "s-", label="Stiffness Rel. Err (%)", color="#CC79A7", linewidth=2)
    if bw[0]["mujoco_stability_pass_pct"] is not None:
        ax2 = axes[2].twinx()
        ax2.plot(bits, [r["mujoco_stability_pass_pct"] for r in bw], "^:", label="MuJoCo Pass (%)", color="#009E73", linewidth=2)
        ax2.set_ylim(0, 110)
        ax2.set_ylabel("MuJoCo Stability (%)")
    axes[2].set_title("Bench 6: Material Fidelity & MuJoCo Pass")
    axes[2].set_xlabel("Quantization Bit-Width")
    axes[2].set_ylabel("Material Rel. Error (%)")
    axes[2].set_xticks(bits)
    axes[2].legend(frameon=False, loc="upper right")
    fig.savefig(out_dir / "fig5_canonical_and_tokenizer.png", dpi=300)
    plt.close(fig)

    # Fig 6: Bench 7 Auto-LOD & CSG Cavity Discovery
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), constrained_layout=True)
    sh = b7["shapes"]
    x7 = np.arange(len(sh))
    axes[0].bar(x7, [r["inside_outside_acc_pct"] for r in sh], color=PALETTE[:len(sh)])
    axes[0].set_ylim(0, 110)
    axes[0].set_title("Bench 7: Auto-LOD Inside/Outside Accuracy (%)")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_xticks(x7, [f"{r['shape_id']}\n({r['discovered_physels']}p{'+cav' if r['discovered_cavity'] else ''})" for r in sh], fontsize=8)

    cav_sh = [r for r in sh if r["cavity_interior_acc_pct"] is not None]
    if cav_sh:
        xc = np.arange(len(cav_sh))
        axes[1].bar(xc - 0.18, [r["mesh_convex_hull_cavity_acc_pct"] for r in cav_sh], 0.36, label="Mesh ConvexHull", color="#D55E00")
        axes[1].bar(xc + 0.18, [r["cavity_interior_acc_pct"] for r in cav_sh], 0.36, label="Physel-3D CSG Cavity (Ours)", color="#009E73")
        axes[1].set_ylim(0, 110)
        axes[1].set_title("Hollow Interior Cavity Recognition (%)")
        axes[1].set_ylabel("Interior Cavity Free-Space Acc (%)")
        axes[1].set_xticks(xc, [r["shape_id"] for r in cav_sh])
        axes[1].legend(frameon=False)
    fig.savefig(out_dir / "fig6_autolod_csg_cavity.png", dpi=300)
    plt.close(fig)

    # Fig 7: Bench 8 Single-4090 Direct LLM-to-Physel-3D Scaling Curve & Canonical Ablation
    if b8 is not None:
        agg = b8["aggregate"]
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0), constrained_layout=True)
        # Left: Scaling curve N = 0 -> 100 -> 400 -> 1200 (Canonical)
        scale_keys = ["ZeroShot_N0", "LoRA_Canonical_N100", "LoRA_Canonical_N400", "LoRA_Canonical_N1200"]
        scale_keys = [k for k in scale_keys if k in agg]
        xs = np.arange(len(scale_keys))
        axes[0].plot(xs, [agg[k]["grammar_valid_pct"] for k in scale_keys], "o-", label="Token Grammar Valid (%)", color="#0072B2", linewidth=2.2)
        axes[0].plot(xs, [agg[k]["mujoco_stable_pct"] for k in scale_keys], "s-", label="Real MuJoCo 4.1 Pass (%)", color="#009E73", linewidth=2.2)
        axes[0].plot(xs, [agg[k]["topology_acc_pct"] for k in scale_keys], "^--", label="Exact Topology+CSG (%)", color="#E69F00", linewidth=2.0)
        axes[0].set_ylim(-2, 108)
        axes[0].set_xticks(xs, [f"N={agg[k]['n_samples']}" for k in scale_keys])
        axes[0].set_xlabel("Training Corpus Size (MuJoCo-Verified Canonical Scenes)")
        axes[0].set_ylabel("Held-Out Test Rate (%)")
        axes[0].set_title("Bench 8: Zero-Blender LLM-to-Physel Scaling (RTX 4090)")
        axes[0].legend(frameon=False, loc="lower right")

        # Right: Matched N=400 Canonical vs Non-Canonical Ablation
        if "LoRA_NonCanonical_N400" in agg and "LoRA_Canonical_N400" in agg:
            metrics = [("Grammar\nValid", "grammar_valid_pct"), ("MuJoCo\nStable", "mujoco_stable_pct"),
                       ("Gravity\nAcc", "gravity_acc_pct"), ("Topology\n+CSG", "topology_acc_pct")]
            xm = np.arange(len(metrics))
            nc = agg["LoRA_NonCanonical_N400"]
            ca = agg["LoRA_Canonical_N400"]
            axes[1].bar(xm - 0.18, [nc[k] for _, k in metrics], 0.36, label="Non-Canonical (N=400, matched)", color="#D55E00")
            axes[1].bar(xm + 0.18, [ca[k] for _, k in metrics], 0.36, label="Canonical (N=400, matched)", color="#009E73")
            axes[1].set_ylim(0, 112)
            axes[1].set_xticks(xm, [lbl for lbl, _ in metrics])
            axes[1].set_ylabel("Held-Out Test Rate (%)")
            axes[1].set_title("Matched-Compute Ablation: Canonicalization Impact")
            axes[1].legend(frameon=False)
        fig.savefig(out_dir / "fig7_llm_scaling_law.png", dpi=300)
        plt.close(fig)

    # Exact Markdown summary tables
    lines = [
        "# Physel-3D v0.2 Regularization & Scaling Benchmark Summary",
        "",
        "## Bench 5: Canonicalization Uniqueness & Symmetry Invariance",
        "",
        "| Scene | Trials | Uncanon Unique Forms | Canon Unique Forms | Uncanon Match (%) | Canon Match (%) | Max SDF Err (m) | ms/world |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in b5["scenes"]:
        lines.append(
            f"| {r['scene_id']} | {r['n_trials']} | {r['uncanon_unique_forms']} | {r['canon_unique_forms']} | "
            f"{r['uncanon_match_pct']:.1f} | {r['canon_match_pct']:.1f} | {r['max_sdf_invariance_err_m']:.2e} | {r['ms_per_world']:.2f} |"
        )
    lines += [
        "",
        "## Bench 6: Fixed-Slot Tokenizer Rate-Distortion & MuJoCo Preservation",
        "",
        "| Bits | Vocab | Tokens/World | Comp vs YAML | Pos RMSE (mm) | SDF RMSE (mm) | Quat Err (deg) | Mass Err (%) | Stiff Err (%) | MuJoCo Pass (%) | MuJoCo Drift (mm) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in b6["bitwidths"]:
        mp = "-" if r["mujoco_stability_pass_pct"] is None else f"{r['mujoco_stability_pass_pct']:.1f}"
        md = "-" if r["mujoco_pose_drift_mm"] is None else f"{r['mujoco_pose_drift_mm']:.2f}"
        lines.append(
            f"| {r['bits']} | {r['vocab_size']} | {r['mean_discrete_tokens']:.1f} | {r['compression_vs_yaml_x']:.2f}x | "
            f"{r['pos_rmse_mm']:.2f} | {r['sdf_rmse_mm']:.2f} | {r['quat_err_deg']:.2f} | "
            f"{r['mass_rel_err_pct']:.2f} | {r['stiffness_rel_err_pct']:.2f} | {mp} | {md} |"
        )
    lines += [
        "",
        "## Bench 7: Auto-LOD CSG Cavity Discovery & RLVR Factory",
        "",
        "| Shape | GT Physels (Cavity) | Discovered (Cavity) | Inside/Out (%) | Cavity Acc (%) vs ConvexHull (%) | RMSE (mm) | Normal Err (deg) | Time (s) |",
        "|---|---|---|---:|---|---:|---:|---:|",
    ]
    for r in b7["shapes"]:
        cav_col = "-" if r["cavity_interior_acc_pct"] is None else f"{r['cavity_interior_acc_pct']:.1f}% vs {r['mesh_convex_hull_cavity_acc_pct']:.1f}%"
        lines.append(
            f"| {r['shape_id']} | {r['gt_physels']} ({r['gt_has_cavity']}) | {r['discovered_physels']} ({r['discovered_cavity']}) | "
            f"{r['inside_outside_acc_pct']:.2f} | {cav_col} | {r['surface_rmse_mm']:.2f} | {r['normal_error_deg']:.2f} | {r['fit_time_s']:.2f} |"
        )
    ft = b7["aggregate"]["factory_train_stats"]
    lines.append(
        f"\nFactory throughput: **{ft['scenes_per_sec']:.1f} MuJoCo-verified scenes/sec** "
        f"(generated={ft['generated']}, pass_rate={ft['pass_rate_pct']:.1f}%, train/test overlap={b7['aggregate']['train_test_canonical_hash_overlap']})."
    )
    if b8 is not None:
        lines += [
            "",
            "## Bench 8: Single-RTX-4090 Direct Zero-Blender LLM-to-Physel-3D Scaling (Held-Out N=48)",
            "",
            "| Condition | N | Steps | Grammar Valid (%) | Real MuJoCo Pass (%) | Gravity Acc (%) | Topology+CSG (%) | Pos Err (mm) | Mass Rel Err (%) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for cname, row in b8["aggregate"].items():
            pe = "-" if row["pos_err_mm_valid"] is None else f"{row['pos_err_mm_valid']:.1f}"
            me = "-" if row["mass_rel_err_pct_valid"] is None else f"{row['mass_rel_err_pct_valid']:.1f}"
            lines.append(
                f"| {cname} | {row['n_samples']} | {row['optimizer_steps']} | {row['grammar_valid_pct']:.1f} | "
                f"{row['mujoco_stable_pct']:.1f} | {row['gravity_acc_pct']:.1f} | {row['topology_acc_pct']:.1f} | {pe} | {me} |"
            )

    (out_dir / "summary_v02.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="results_v02")
    parser.add_argument("--preds-json", default=None)
    parser.add_argument("--test-jsonl", default=None)
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    if args.preds_json and args.test_jsonl:
        evaluate_bench8(out_dir, Path(args.preds_json), Path(args.test_jsonl))
    plot_v02_figures_and_tables(out_dir)


if __name__ == "__main__":
    main()
