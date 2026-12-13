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
from scipy.optimize import linear_sum_assignment

from physel3d.bridges.blender_bridge import render_with_bpy
from physel3d.bridges.mujoco_bridge import MuJoCoVerifier
from physel3d.factory import GRAVITY_SPECS
from physel3d.interactions import JointEdge
from physel3d.tokenizer import PhyselTokenizer


PALETTE = ("#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9")


def _load_jsonl(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _gt_dynamic_objects_unquantized(gt_record: dict) -> list[dict]:
    """Reconstruct exact unquantized dynamic object targets directly from meta."""
    meta = gt_record["meta"]
    objs = []
    base_top_z = 0.0
    for item in meta["objects"]:
        sz = float(item["sz"])
        if item.get("stacked_on"):
            cz = base_top_z + sz + 0.001
        elif item.get("joint"):
            cz = sz + 0.06
        else:
            cz = sz + 0.001
            base_top_z = 2.0 * sz + 0.001
        objs.append({
            "kind": item["kind"],
            "stacked_on": item.get("stacked_on"),
            "pos": np.array([float(item["x"]), float(item["y"]), cz], dtype=float),
            "size": np.array([float(item["sx"]), float(item["sy"]), sz], dtype=float),
            "regime": item["regime"],
            "mass": float(item["mass"]),
            "friction": float(item["friction"]),
            "stiffness": float(item["stiffness"]),
            "yield_f": float(item["yield_f"]),
            "hollow": bool(item.get("hollow", False)),
            "joint": item.get("joint"),
        })
    return objs


def _hungarian_3d_match(gt_objs: list[dict], pr_dyn: list) -> tuple[list[tuple[dict, object]], int]:
    """Optimal 3D Hungarian matching with shape + regime costs (eliminates stacked-block XY swaps)."""
    n_g, n_p = len(gt_objs), len(pr_dyn)
    if n_g == 0 or n_p == 0:
        return [], abs(n_g - n_p)
    cost = np.zeros((n_g, n_p), dtype=float)
    for i, g in enumerate(gt_objs):
        for j, pb in enumerate(pr_dyn):
            p_solid = next((p for p in pb.physels if p.sign >= 0), pb.physels[0])
            d3 = float(np.linalg.norm(pb.com_world() - g["pos"]))
            dsz = float(np.linalg.norm(np.sort(p_solid.size) - np.sort(g["size"])))
            reg_pen = 0.0 if pb.regime == g["regime"] else 0.35
            cav_pen = 0.0 if any(p.sign < 0 for p in pb.physels) == g["hollow"] else 0.25
            cost[i, j] = d3 + 0.5 * dsz + reg_pen + cav_pen
    row_ind, col_ind = linear_sum_assignment(cost)
    pairs = [(gt_objs[i], pr_dyn[j]) for i, j in zip(row_ind, col_ind)]
    return pairs, abs(n_g - n_p)


def _evaluate_prediction(pred_text: str, gt_record: dict, tok: PhyselTokenizer, verifier: MuJoCoVerifier | None) -> dict:
    gt_world_q = tok.decode_from_str(gt_record["canonical_tokens"], strict=True)
    try:
        pred_world = tok.decode_from_str(pred_text, strict=True)
    except Exception as exc:
        return {
            "grammar_valid": False,
            "mujoco_stable": False,
            "active_probe_ok": False,
            "joint_success": False,
            "error": str(exc),
        }

    # Gravity accuracy strictly vs UNQUANTIZED GT planetary gravity
    g_key = gt_record["meta"]["gravity_key"]
    gz_gt = float(GRAVITY_SPECS[g_key][1])
    gz_pr = float(pred_world.field.gravity_mps2[2])
    gxy_pr = float(np.hypot(pred_world.field.gravity_mps2[0], pred_world.field.gravity_mps2[1]))
    gravity_ok = (abs(gz_pr - gz_gt) < 0.30) and (gxy_pr < 0.20)

    # Strict topology: body count, regime multiset, exact cavity count, exact joint count & valid articulated link
    gt_regimes = sorted(b.regime for b in gt_world_q.bodies)
    pr_regimes = sorted(b.regime for b in pred_world.bodies)
    gt_cav_cnt = sum(1 for b in gt_world_q.bodies for p in b.physels if p.sign < 0)
    pr_cav_cnt = sum(1 for b in pred_world.bodies for p in b.physels if p.sign < 0)
    gt_jnts = [e for e in gt_world_q.interactions if isinstance(e, JointEdge)]
    pr_jnts = [e for e in pred_world.interactions if isinstance(e, JointEdge)]
    pr_body_map = {b.id: b for b in pred_world.bodies}
    jnt_conn_ok = True
    for e in pr_jnts:
        ba = e.pair[0].split(".", 1)[0]
        bb = e.pair[1].split(".", 1)[0]
        if ba not in pr_body_map or bb not in pr_body_map or pr_body_map[bb].regime != "articulated":
            jnt_conn_ok = False
    topo_ok = (
        (pr_regimes == gt_regimes)
        and (pr_cav_cnt == gt_cav_cnt)
        and (len(pr_jnts) == len(gt_jnts))
        and jnt_conn_ok
    )

    # 3D Hungarian matching against BOTH unquantized GT meta AND quantized target
    gt_objs_unq = _gt_dynamic_objects_unquantized(gt_record)
    pr_dyn = [b for b in pred_world.bodies if b.regime != "fixed"]
    pairs, unmatched = _hungarian_3d_match(gt_objs_unq, pr_dyn)

    pos_errs, size_errs, mass_errs, fric_errs, stiff_errs, yield_errs = [], [], [], [], [], []
    for g, pb in pairs:
        p_solid = next((p for p in pb.physels if p.sign >= 0), pb.physels[0])
        pos_errs.append(float(np.linalg.norm(pb.com_world() - g["pos"])))
        size_errs.append(float(np.linalg.norm(np.sort(p_solid.size) - np.sort(g["size"]))))
        mass_errs.append(abs(pb.total_mass_belief().mean - g["mass"]) / max(g["mass"], 1e-4))
        fric_errs.append(abs(p_solid.belief.friction.mean - g["friction"]) / max(g["friction"], 1e-4))
        stiff_errs.append(abs(p_solid.belief.stiffness_npm.mean - g["stiffness"]) / max(g["stiffness"], 1e-4))
        yield_errs.append(abs(p_solid.belief.yield_force_n.mean - g["yield_f"]) / max(g["yield_f"], 1e-4))

    # Also compute 3D Hungarian position error vs quantized target for codec-floor comparison
    gt_q_objs = [
        {
            "pos": gb.com_world(),
            "size": next((p for p in gb.physels if p.sign >= 0), gb.physels[0]).size,
            "regime": gb.regime,
            "hollow": any(p.sign < 0 for p in gb.physels),
        }
        for gb in gt_world_q.bodies if gb.regime != "fixed"
    ]
    q_pairs, _ = _hungarian_3d_match(gt_q_objs, pr_dyn)
    pos_errs_q = [float(np.linalg.norm(pb.com_world() - g["pos"])) for g, pb in q_pairs]

    # Real MuJoCo 4.1.0 rest stability + permutation-invariant active excitation test (strict crush gating!)
    mj_stable = False
    active_ok = False
    mj_diag = "mujoco_unavailable"
    if verifier is not None:
        try:
            roll = verifier.verify_rollout(pred_world, duration_s=0.30)
            mj_stable = bool(roll["passed"] and roll.get("rest_stable", True))
            mj_diag = roll["diagnostics_text"]
            if mj_stable and pairs and unmatched == 0:
                # Select targets strictly by GT identity (100% independent of predicted body order!)
                # On stacked_blocks, lift the top block (free to move); on all others, test every matched object
                targets = (
                    [(g, pb) for g, pb in pairs if g.get("stacked_on")]
                    if gt_record["archetype"] == "stacked_blocks"
                    else pairs
                )
                if not targets:
                    targets = pairs
                all_probes_ok = True
                for g, pb in targets:
                    p0 = pb.com_world()
                    if g.get("joint"):
                        act_roll = verifier.verify_rollout(
                            pred_world,
                            applied_forces={pb.id: np.array([8.0, 0.0, 0.0, 0.0, 0.0, 0.0])},
                            duration_s=0.25,
                        )
                        p1 = np.asarray(act_roll["final_poses"][pb.id]["pos"], dtype=float)
                        disp = p1 - p0
                        ok_one = bool(
                            act_roll["passed"]
                            and disp[0] > 0.025
                            and abs(disp[1]) < 0.02
                            and abs(disp[2]) < 0.02
                        )
                    else:
                        # Apply target physical lift force (1.45 * m_pred * |g_pred|) and strictly require passed (NO crush!)
                        fz = 1.45 * max(pb.total_mass_belief().mean, 0.05) * max(abs(gz_pr), 1.0)
                        act_roll = verifier.verify_rollout(
                            pred_world,
                            applied_forces={pb.id: np.array([0.0, 0.0, fz, 0.0, 0.0, 0.0])},
                            duration_s=0.20,
                        )
                        p1 = np.asarray(act_roll["final_poses"][pb.id]["pos"], dtype=float)
                        ok_one = bool(act_roll["passed"] and (p1[2] - p0[2]) > 0.015)
                    if not ok_one:
                        all_probes_ok = False
                        break
                active_ok = all_probes_ok
        except Exception as exc:
            mj_stable = False
            active_ok = False
            mj_diag = f"mujoco_error: {exc}"

    pos_mm = float(1000.0 * np.mean(pos_errs)) if pos_errs else None
    size_mm = float(1000.0 * np.mean(size_errs)) if size_errs else None
    pos_q_mm = float(1000.0 * np.mean(pos_errs_q)) if pos_errs_q else None
    mass_pct = float(100.0 * np.mean(mass_errs)) if mass_errs else None
    fric_pct = float(100.0 * np.mean(fric_errs)) if fric_errs else None
    stiff_pct = float(100.0 * np.mean(stiff_errs)) if stiff_errs else None
    yield_pct = float(100.0 * np.mean(yield_errs)) if yield_errs else None

    props_ok = (
        unmatched == 0
        and pos_mm is not None and pos_mm < 30.0
        and size_mm is not None and size_mm < 15.0
        and mass_pct is not None and mass_pct < 20.0
        and fric_pct is not None and fric_pct < 25.0
        and stiff_pct is not None and stiff_pct < 25.0
        and yield_pct is not None and yield_pct < 25.0
    )
    joint_success = bool(gravity_ok and topo_ok and props_ok and mj_stable and active_ok)

    return {
        "grammar_valid": True,
        "mujoco_stable": mj_stable,
        "active_probe_ok": active_ok,
        "joint_success": joint_success,
        "mujoco_diag": mj_diag,
        "gravity_ok": bool(gravity_ok),
        "topology_ok": bool(topo_ok),
        "props_ok": bool(props_ok),
        "cavity_match": bool(pr_cav_cnt == gt_cav_cnt),
        "pos_err_mm": pos_mm,
        "size_err_mm": size_mm,
        "pos_err_vs_quant_mm": pos_q_mm,
        "mass_rel_err_pct": mass_pct,
        "friction_rel_err_pct": fric_pct,
        "stiffness_rel_err_pct": stiff_pct,
        "yield_rel_err_pct": yield_pct,
    }


def evaluate_bench8(out_dir: Path, preds_jsons: list[Path], test_jsonl: Path) -> dict:
    raw = {"model_path": "", "n_test": 0, "conditions": {}}
    for pjson in preds_jsons:
        part = json.loads(pjson.read_text(encoding="utf-8"))
        raw["model_path"] = part.get("model_path", raw["model_path"])
        raw["n_test"] = part.get("n_test", raw["n_test"])
        raw["conditions"].update(part.get("conditions", {}))
    # Preserve canonical presentation order
    preferred = [
        "ZeroShot_N0", "OneShot_N0",
        "LoRA_NonCanonical_N400_S100", "LoRA_Canonical_N400_S100",
        "LoRA_Canonical_N100_S150", "LoRA_Canonical_N400_S150", "LoRA_Canonical_N1200_S150",
        "LoRA_Canonical_N1200_S300",
    ]
    ordered_conds = {k: raw["conditions"][k] for k in preferred if k in raw["conditions"]}
    for k, v in raw["conditions"].items():
        if k not in ordered_conds:
            ordered_conds[k] = v
    raw["conditions"] = ordered_conds

    test_list = _load_jsonl(test_jsonl)
    test_records = {r["id"]: r for r in test_list}
    # Add transparent 8-bit Quantized GT self-evaluation ceiling through the exact same evaluator
    raw["conditions"]["Quantized_GT_Ceiling"] = {
        "train_info": {"n_samples": 0, "optimizer_steps": 0, "train_time_s": 0.0, "final_loss": 0.0},
        "predictions": [
            {"id": r["id"], "archetype": r["archetype"], "prediction": r["canonical_tokens"]}
            for r in test_list
        ],
    }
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
            "active_probe_ok_pct": float(100.0 * np.mean([r.get("active_probe_ok", False) for r in rows])),
            "joint_success_pct": float(100.0 * np.mean([r.get("joint_success", False) for r in rows])),
            "gravity_acc_pct": float(100.0 * np.mean([r.get("gravity_ok", False) for r in rows])),
            "topology_acc_pct": float(100.0 * np.mean([r.get("topology_ok", False) for r in rows])),
            "pos_err_mm_valid": float(np.mean([r["pos_err_mm"] for r in valid if r["pos_err_mm"] is not None])) if valid else None,
            "pos_err_vs_quant_mm_valid": float(np.mean([r["pos_err_vs_quant_mm"] for r in valid if r["pos_err_vs_quant_mm"] is not None])) if valid else None,
            "mass_rel_err_pct_valid": float(np.mean([r["mass_rel_err_pct"] for r in valid if r["mass_rel_err_pct"] is not None])) if valid else None,
            "friction_rel_err_pct_valid": float(np.mean([r["friction_rel_err_pct"] for r in valid if r["friction_rel_err_pct"] is not None])) if valid else None,
            "yield_rel_err_pct_valid": float(np.mean([r["yield_rel_err_pct"] for r in valid if r["yield_rel_err_pct"] is not None])) if valid else None,
        }

    # Render 3 held-out direct-LLM-generated worlds (from best condition) in Blender + MuJoCo
    best_name = (
        "LoRA_Canonical_N1200_S300"
        if "LoRA_Canonical_N1200_S300" in raw["conditions"]
        else list(raw["conditions"])[-1]
    )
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

    # Fig 7: Bench 8 Direct LLM-to-Physel-3D Fixed-Step Data Scaling & Matched Canonical Ablation
    if b8 is not None:
        agg = b8["aggregate"]
        fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.1), constrained_layout=True)
        # Left: Fixed-step data scaling N = 0 -> 100 -> 400 -> 1200 (steps=150) + full S300
        scale_keys = [
            "ZeroShot_N0", "OneShot_N0",
            "LoRA_Canonical_N100_S150", "LoRA_Canonical_N400_S150",
            "LoRA_Canonical_N1200_S150", "LoRA_Canonical_N1200_S300",
        ]
        scale_keys = [k for k in scale_keys if k in agg]
        xs = np.arange(len(scale_keys))
        axes[0].plot(xs, [agg[k]["grammar_valid_pct"] for k in scale_keys], "o-", label="Strict Grammar (%)", color="#0072B2", linewidth=2.0)
        axes[0].plot(xs, [agg[k]["mujoco_stable_pct"] for k in scale_keys], "s-", label="MuJoCo Rest Stable (%)", color="#56B4E9", linewidth=2.0)
        axes[0].plot(xs, [agg[k].get("joint_success_pct", 0.0) for k in scale_keys], "D-", label="Joint Success S_joint (%)", color="#009E73", linewidth=2.4)
        axes[0].set_ylim(-2, 108)
        xlabels = [
            "0-shot" if k == "ZeroShot_N0" else (
                "1-shot" if k == "OneShot_N0" else f"N={agg[k]['n_samples']}\n({agg[k]['optimizer_steps']}st)"
            )
            for k in scale_keys
        ]
        axes[0].set_xticks(xs, xlabels, fontsize=8)
        axes[0].set_xlabel("Corpus Size & Fixed-Step Compute Control")
        axes[0].set_ylabel("Held-Out Test Rate (%)")
        axes[0].set_title("Bench 8: De-Confounded Zero-Blender LLM Scaling")
        axes[0].legend(frameon=False, loc="lower right", fontsize=8)

        # Right: Exact Matched N=400, 100-Step Canonical vs Non-Canonical Ablation (Neutral Prompts)
        nc_k = "LoRA_NonCanonical_N400_S100" if "LoRA_NonCanonical_N400_S100" in agg else "LoRA_NonCanonical_N400"
        ca_k = "LoRA_Canonical_N400_S100" if "LoRA_Canonical_N400_S100" in agg else "LoRA_Canonical_N400"
        if nc_k in agg and ca_k in agg:
            metrics = [
                ("Strict\nGrammar", "grammar_valid_pct"),
                ("MuJoCo\nRest", "mujoco_stable_pct"),
                ("Active\nProbe", "active_probe_ok_pct"),
                ("Joint\nS_joint", "joint_success_pct"),
            ]
            xm = np.arange(len(metrics))
            nc = agg[nc_k]
            ca = agg[ca_k]
            axes[1].bar(xm - 0.18, [nc.get(k, 0.0) for _, k in metrics], 0.36, label="Non-Canonical (N=400, 100st)", color="#D55E00")
            axes[1].bar(xm + 0.18, [ca.get(k, 0.0) for _, k in metrics], 0.36, label="Canonical (N=400, 100st)", color="#009E73")
            axes[1].set_ylim(0, 112)
            axes[1].set_xticks(xm, [lbl for lbl, _ in metrics])
            axes[1].set_ylabel("Held-Out Test Rate (%)")
            axes[1].set_title("Matched-Compute Ablation (Neutral Prompts, Fixed Axis)")
            axes[1].legend(frameon=False, fontsize=8)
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
            "## Bench 8: De-Confounded Direct Zero-Blender LLM-to-Physel-3D Scaling (Held-Out N=48, 3D Hungarian)",
            "",
            "| Condition | N | Steps | Strict Grammar (%) | MuJoCo Rest (%) | Active Probe (%) | Joint S_joint (%) | Gravity (%) | Topo+CSG (%) | Pos 3D Err vs GT / Quant (mm) | Mass Err (%) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for cname, row in b8["aggregate"].items():
            pe = "-" if row["pos_err_mm_valid"] is None else f"{row['pos_err_mm_valid']:.2f} / {row.get('pos_err_vs_quant_mm_valid', 0.0):.2f}"
            me = "-" if row["mass_rel_err_pct_valid"] is None else f"{row['mass_rel_err_pct_valid']:.2f}"
            lines.append(
                f"| {cname} | {row['n_samples']} | {row['optimizer_steps']} | {row['grammar_valid_pct']:.1f} | "
                f"{row['mujoco_stable_pct']:.1f} | {row.get('active_probe_ok_pct', 0.0):.1f} | "
                f"{row.get('joint_success_pct', 0.0):.1f} | {row['gravity_acc_pct']:.1f} | "
                f"{row['topology_acc_pct']:.1f} | {pe} | {me} |"
            )

    (out_dir / "summary_v02.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="results_v02")
    parser.add_argument("--preds-json", default=None, help="Path or comma-separated shard paths")
    parser.add_argument("--test-jsonl", default=None)
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    if args.preds_json and args.test_jsonl:
        shard_paths = [Path(s.strip()) for s in args.preds_json.split(",") if s.strip()]
        evaluate_bench8(out_dir, shard_paths, Path(args.test_jsonl))
    plot_v02_figures_and_tables(out_dir)


if __name__ == "__main__":
    main()
