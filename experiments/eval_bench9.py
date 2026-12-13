"""Benchmark 9 (v0.3) Evaluator: Multi-Codec Generalization, GT-Controlled Paired MuJoCo Rollouts,
Band-Snapping Diagnostics, Counterfactual Physics Sensitivity, Bootstrap CIs, Figures, and Tables.
"""

from __future__ import annotations

import argparse
import copy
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
from physel3d.factory import GRAVITY_SPECS, MATERIAL_BANDS
from physel3d.interactions import JointEdge
from physel3d.primitives import GaussianParam
from physel3d.tokenizer import decode_world_codec
from physel3d.world import PhyselWorld


PALETTE = ("#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9")


def load_jsonl(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def gt_dynamic_objects_unquantized(gt_record: dict) -> list[dict]:
    """Reconstruct exact continuous dynamic object & CSG cavity targets directly from meta."""
    meta = gt_record["meta"]
    objs = []
    base_top_z = 0.0
    for item in meta["objects"]:
        sz = float(item["sz"])
        sx = float(item["sx"])
        sy = float(item["sy"])
        x = float(item["x"])
        y = float(item["y"])
        if item.get("stacked_on"):
            cz = base_top_z + sz + 0.001
        elif item.get("joint"):
            cz = sz + 0.06
        else:
            cz = sz + 0.001
            base_top_z = 2.0 * sz + 0.001
        obj = {
            "kind": item["kind"],
            "stacked_on": item.get("stacked_on"),
            "pos": np.array([x, y, cz], dtype=float),
            "size": np.array([sx, sy, sz], dtype=float),
            "regime": item["regime"],
            "mass": float(item["mass"]),
            "friction": float(item["friction"]),
            "stiffness": float(item["stiffness"]),
            "yield_f": float(item["yield_f"]),
            "hollow": bool(item.get("hollow", False)),
            "joint": item.get("joint"),
        }
        if obj["hollow"]:
            wall = float(item["wall"])
            obj["wall"] = wall
            obj["cav_pos"] = np.array([x, y, cz + wall], dtype=float)
            obj["cav_size"] = np.array([
                max(0.012, sx - wall),
                max(0.012, sy - wall),
                max(0.015, sz - 0.5 * wall),
            ], dtype=float)
        objs.append(obj)
    return objs


def hungarian_3d_match(gt_objs: list[dict], pr_dyn: list) -> tuple[list[tuple[int, dict, object]], int]:
    """Optimal 3D Hungarian matching returning [(gt_idx, gt_obj, pred_body), ...] and unmatched count."""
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
    pairs = [(int(i), gt_objs[i], pr_dyn[j]) for i, j in zip(row_ind, col_ind)]
    return pairs, abs(n_g - n_p)


def _find_true_test_band(val: float, prop: str) -> tuple[float, float] | None:
    key = "mass_all" if prop == "mass" else ("yield_all" if prop == "yield_f" else prop)
    for lo, hi in MATERIAL_BANDS["test"][key]:
        if lo - 1e-9 <= val <= hi + 1e-9:
            return (lo, hi)
    return None


def _in_train_bands(val: float, prop: str) -> bool:
    key = "mass_all" if prop == "mass" else ("yield_all" if prop == "yield_f" else prop)
    return any(lo - 1e-9 <= val <= hi + 1e-9 for lo, hi in MATERIAL_BANDS["train"][key])


def _get_gt_rollout_reference(
    gt_record: dict,
    gt_world: PhyselWorld,
    gt_objs: list[dict],
    verifier: MuJoCoVerifier,
    cache: dict | None = None,
) -> dict:
    rec_id = gt_record["id"]
    if cache is not None and rec_id in cache:
        return cache[rec_id]
    gt_dyn = [b for b in gt_world.bodies if b.regime != "fixed"]
    gt_pairs, _ = hungarian_3d_match(gt_objs, gt_dyn)
    gt_bid_map = {idx: b.id for idx, _, b in gt_pairs}
    gz_gt = float(GRAVITY_SPECS[gt_record["meta"]["gravity_key"]][1])
    targets = (
        [(idx, g) for idx, g in enumerate(gt_objs) if g.get("stacked_on")]
        if gt_record["archetype"] == "stacked_blocks"
        else list(enumerate(gt_objs))
    )
    if not targets:
        targets = list(enumerate(gt_objs))

    probes = {}
    for idx, g in targets:
        gt_bid = gt_bid_map[idx]
        if g.get("joint"):
            f_vec = np.array([8.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
            r = verifier.verify_rollout(gt_world, applied_forces={gt_bid: f_vec}, duration_s=0.25)
            p0 = np.asarray(r["initial_poses"][gt_bid]["pos"], dtype=float)
            p1 = np.asarray(r["final_poses"][gt_bid]["pos"], dtype=float)
            probes[idx] = {
                "kind": "joint",
                "force": f_vec,
                "duration_s": 0.25,
                "gt_passed": bool(r["passed"]),
                "gt_disp": (p1 - p0).tolist(),
            }
        else:
            fz_gt = 1.45 * float(g["mass"]) * abs(gz_gt)
            f_lift = np.array([0.0, 0.0, fz_gt, 0.0, 0.0, 0.0], dtype=float)
            r_lift = verifier.verify_rollout(gt_world, applied_forces={gt_bid: f_lift}, duration_s=0.25)
            p0_l = np.asarray(r_lift["initial_poses"][gt_bid]["pos"], dtype=float)
            p1_l = np.asarray(r_lift["final_poses"][gt_bid]["pos"], dtype=float)
            entry = {
                "kind": "free",
                "lift_force": f_lift,
                "lift_duration_s": 0.25,
                "gt_lift_passed": bool(r_lift["passed"]),
                "gt_lift_disp": (p1_l - p0_l).tolist(),
            }
            if not g.get("stacked_on"):
                fx_gt = (float(g["friction"]) + 0.35) * float(g["mass"]) * abs(gz_gt)
                f_slide = np.array([fx_gt, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
                r_slide = verifier.verify_rollout(gt_world, applied_forces={gt_bid: f_slide}, duration_s=0.25)
                p0_s = np.asarray(r_slide["initial_poses"][gt_bid]["pos"], dtype=float)
                p1_s = np.asarray(r_slide["final_poses"][gt_bid]["pos"], dtype=float)
                entry.update({
                    "slide_force": f_slide,
                    "slide_duration_s": 0.25,
                    "gt_slide_passed": bool(r_slide["passed"]),
                    "gt_slide_tipped": bool(r_slide["tipping_events"]),
                    "gt_slide_crushed": bool(r_slide["crush_events"]),
                    "gt_slide_disp": (p1_s - p0_s).tolist(),
                })
            probes[idx] = entry
    ref = {"targets": [idx for idx, _ in targets], "probes": probes}
    if cache is not None:
        cache[rec_id] = ref
    return ref


def evaluate_world_against_gt(
    pred_world: PhyselWorld,
    gt_record: dict,
    verifier: MuJoCoVerifier | None = None,
    gt_rollout_cache: dict | None = None,
) -> dict:
    """Evaluate any decoded or continuous PhyselWorld against exact continuous GT (PhysIR + meta)."""
    gt_world = PhyselWorld.from_physir(gt_record["physir_json"], fmt="json")
    gt_objs = gt_dynamic_objects_unquantized(gt_record)

    # 1. Gravity accuracy strictly vs continuous GT
    gz_gt = float(GRAVITY_SPECS[gt_record["meta"]["gravity_key"]][1])
    gz_pr = float(pred_world.field.gravity_mps2[2])
    gxy_pr = float(np.hypot(pred_world.field.gravity_mps2[0], pred_world.field.gravity_mps2[1]))
    gravity_ok = (abs(gz_pr - gz_gt) < 0.30) and (gxy_pr < 0.20)

    # 2. Strict topology (regimes, cavities, joints, articulated link validity)
    gt_regimes = sorted(b.regime for b in gt_world.bodies)
    pr_regimes = sorted(b.regime for b in pred_world.bodies)
    gt_cav_cnt = sum(1 for b in gt_world.bodies for p in b.physels if p.sign < 0)
    pr_cav_cnt = sum(1 for b in pred_world.bodies for p in b.physels if p.sign < 0)
    gt_jnts = [e for e in gt_world.interactions if isinstance(e, JointEdge)]
    pr_jnts = [e for e in pred_world.interactions if isinstance(e, JointEdge)]
    pr_body_map = {b.id: b for b in pred_world.bodies}
    jnt_conn_ok = True
    for e in pr_jnts:
        ba = e.pair[0].split(".", 1)[0]
        bb = e.pair[1].split(".", 1)[0]
        if ba not in pr_body_map or bb not in pr_body_map or pr_body_map[bb].regime != "articulated":
            jnt_conn_ok = False
    topo_basic_ok = (
        (pr_regimes == gt_regimes)
        and (pr_cav_cnt == gt_cav_cnt)
        and (len(pr_jnts) == len(gt_jnts))
        and jnt_conn_ok
    )

    # 3. 3D Hungarian matching vs unquantized continuous GT
    pr_dyn = [b for b in pred_world.bodies if b.regime != "fixed"]
    pairs, unmatched = hungarian_3d_match(gt_objs, pr_dyn)

    pos_errs, size_errs = [], []
    mat_rel_errs = {"mass": [], "friction": [], "stiffness": [], "yield_f": []}
    band_hits = {"mass": [], "friction": [], "stiffness": [], "yield_f": []}
    seen_snaps = {"mass": [], "friction": [], "stiffness": [], "yield_f": []}
    obj_all4_5pct = []
    csg_checks = []
    cav_pos_errs, cav_size_errs = [], []

    for _, g, pb in pairs:
        p_solid = next((p for p in pb.physels if p.sign >= 0), pb.physels[0])
        pos_errs.append(float(np.linalg.norm(pb.com_world() - g["pos"])))
        size_errs.append(float(np.linalg.norm(np.sort(p_solid.size) - np.sort(g["size"]))))

        pr_vals = {
            "mass": float(pb.total_mass_belief().mean),
            "friction": float(p_solid.belief.friction.mean),
            "stiffness": float(p_solid.belief.stiffness_npm.mean),
            "yield_f": float(p_solid.belief.yield_force_n.mean),
        }
        all4_ok = True
        for prop in ("mass", "friction", "stiffness", "yield_f"):
            rel = abs(pr_vals[prop] - g[prop]) / max(g[prop], 1e-6)
            mat_rel_errs[prop].append(rel)
            if rel >= 0.05:
                all4_ok = False
            true_band = _find_true_test_band(g[prop], prop)
            if true_band is not None:
                lo, hi = true_band
                band_hits[prop].append(bool(lo - 1e-9 <= pr_vals[prop] <= hi + 1e-9))
            seen_snaps[prop].append(_in_train_bands(pr_vals[prop], prop))
        obj_all4_5pct.append(all4_ok)

        # Strict per-body CSG cavity ownership, hierarchy, and geometry check (< 5 mm)
        cavs = [p for p in pb.physels if p.sign < 0]
        if g["hollow"]:
            if len(cavs) == 1:
                c = cavs[0]
                c_pos_err = float(np.linalg.norm(c.pos - g["cav_pos"]))
                c_sz_err = float(np.linalg.norm(np.sort(c.size) - np.sort(g["cav_size"])))
                cav_pos_errs.append(c_pos_err)
                cav_size_errs.append(c_sz_err)
                csg_ok = bool(
                    c.sign == -1
                    and c.level == 1
                    and c.parent_pid == "p0"
                    and abs(c.belief.mass_kg.mean) < 1e-9
                    and c_pos_err < 0.005
                    and c_sz_err < 0.005
                )
            else:
                csg_ok = False
        else:
            csg_ok = (len(cavs) == 0)
        csg_checks.append(csg_ok)

    csg_geometry_ok = bool(unmatched == 0 and bool(csg_checks) and all(csg_checks))
    topo_strict_ok = bool(topo_basic_ok and csg_geometry_ok)
    acc_material_5pct = bool(unmatched == 0 and bool(obj_all4_5pct) and all(obj_all4_5pct))

    # 4. GT-Controlled Paired MuJoCo 4.1.0 Rollout (same GT-derived forces on BOTH GT and Predicted worlds!)
    mj_stable = False
    gt_rollout_ok = False
    mj_diag = "mujoco_unavailable"
    lift_disp_errs_mm: list[float] = []
    slide_disp_errs_mm: list[float] = []

    if verifier is not None:
        try:
            rest_roll = verifier.verify_rollout(pred_world, duration_s=0.30)
            mj_stable = bool(rest_roll["passed"] and rest_roll.get("rest_stable", True))
            mj_diag = rest_roll["diagnostics_text"]
            if mj_stable and pairs and unmatched == 0:
                gt_ref = _get_gt_rollout_reference(gt_record, gt_world, gt_objs, verifier, cache=gt_rollout_cache)
                pred_by_idx = {idx: pb for idx, _, pb in pairs}
                all_probes_ok = True
                for tidx in gt_ref["targets"]:
                    pb = pred_by_idx[tidx]
                    spec = gt_ref["probes"][tidx]
                    if spec["kind"] == "joint":
                        pr_r = verifier.verify_rollout(
                            pred_world, applied_forces={pb.id: spec["force"]}, duration_s=spec["duration_s"],
                        )
                        p0 = np.asarray(pr_r["initial_poses"][pb.id]["pos"], dtype=float)
                        p1 = np.asarray(pr_r["final_poses"][pb.id]["pos"], dtype=float)
                        d_pr = p1 - p0
                        d_gt = np.asarray(spec["gt_disp"], dtype=float)
                        tol = max(0.03, 0.35 * abs(d_gt[0]))
                        ok_one = bool(
                            pr_r["passed"]
                            and d_pr[0] > 0.025
                            and abs(d_pr[1]) < 0.02
                            and abs(d_pr[2]) < 0.02
                            and abs(d_pr[0] - d_gt[0]) <= tol
                        )
                        slide_disp_errs_mm.append(float(1000.0 * abs(d_pr[0] - d_gt[0])))
                    else:
                        # Lift probe under exact GT force 1.45 * m_gt * |g_gt|
                        pr_l = verifier.verify_rollout(
                            pred_world, applied_forces={pb.id: spec["lift_force"]}, duration_s=spec["lift_duration_s"],
                        )
                        p0_l = np.asarray(pr_l["initial_poses"][pb.id]["pos"], dtype=float)
                        p1_l = np.asarray(pr_l["final_poses"][pb.id]["pos"], dtype=float)
                        dz_pr = float(p1_l[2] - p0_l[2])
                        dz_gt = float(spec["gt_lift_disp"][2])
                        tol_l = max(0.012, 0.30 * abs(dz_gt))
                        ok_lift = bool(pr_l["passed"] and dz_pr > 0.015 and abs(dz_pr - dz_gt) <= tol_l)
                        lift_disp_errs_mm.append(float(1000.0 * abs(dz_pr - dz_gt)))

                        # Slide probe under exact GT force (mu_gt + 0.35) * m_gt * |g_gt|
                        ok_slide = True
                        if "slide_force" in spec:
                            pr_s = verifier.verify_rollout(
                                pred_world,
                                applied_forces={pb.id: spec["slide_force"]},
                                duration_s=spec["slide_duration_s"],
                            )
                            if spec["gt_slide_passed"]:
                                p0_s = np.asarray(pr_s["initial_poses"][pb.id]["pos"], dtype=float)
                                p1_s = np.asarray(pr_s["final_poses"][pb.id]["pos"], dtype=float)
                                dx_pr = float(p1_s[0] - p0_s[0])
                                dx_gt = float(spec["gt_slide_disp"][0])
                                tol_s = max(0.012, 0.30 * abs(dx_gt))
                                ok_slide = bool(pr_s["passed"] and abs(dx_pr - dx_gt) <= tol_s)
                                slide_disp_errs_mm.append(float(1000.0 * abs(dx_pr - dx_gt)))
                            else:
                                ok_slide = bool(
                                    pr_s["all_finite"]
                                    and (bool(pr_s["tipping_events"]) == bool(spec["gt_slide_tipped"]))
                                    and (bool(pr_s["crush_events"]) == bool(spec["gt_slide_crushed"]))
                                )
                        ok_one = bool(ok_lift and ok_slide)
                    if not ok_one:
                        all_probes_ok = False
                        break
                gt_rollout_ok = all_probes_ok
        except Exception as exc:
            mj_stable = False
            gt_rollout_ok = False
            mj_diag = f"mujoco_error: {exc}"

    pos_mm = float(1000.0 * np.mean(pos_errs)) if pos_errs else None
    size_mm = float(1000.0 * np.mean(size_errs)) if size_errs else None
    mass_pct = float(100.0 * np.mean(mat_rel_errs["mass"])) if mat_rel_errs["mass"] else None
    fric_pct = float(100.0 * np.mean(mat_rel_errs["friction"])) if mat_rel_errs["friction"] else None
    stiff_pct = float(100.0 * np.mean(mat_rel_errs["stiffness"])) if mat_rel_errs["stiffness"] else None
    yield_pct = float(100.0 * np.mean(mat_rel_errs["yield_f"])) if mat_rel_errs["yield_f"] else None

    # Backward-compatible v0.2 S_joint (reported alongside strict S_joint_v03 for direct comparison)
    props_v02 = (
        unmatched == 0
        and pos_mm is not None and pos_mm < 30.0
        and size_mm is not None and size_mm < 15.0
        and mass_pct is not None and mass_pct < 20.0
        and fric_pct is not None and fric_pct < 25.0
        and stiff_pct is not None and stiff_pct < 25.0
        and yield_pct is not None and yield_pct < 25.0
    )
    s_joint_v02 = bool(gravity_ok and topo_basic_ok and props_v02 and mj_stable and gt_rollout_ok)

    # Strict v0.3 S_joint: closes Nearest-Seen Oracle loophole AND enforces CSG geometry + GT-controlled dynamics
    s_joint_v03 = bool(
        gravity_ok
        and topo_strict_ok
        and unmatched == 0
        and pos_mm is not None and pos_mm < 15.0
        and size_mm is not None and size_mm < 8.0
        and acc_material_5pct
        and mj_stable
        and gt_rollout_ok
    )

    all_hits = [h for lst in band_hits.values() for h in lst]
    all_snaps = [s for lst in seen_snaps.values() for s in lst]

    return {
        "grammar_valid": True,
        "gravity_ok": bool(gravity_ok),
        "topo_basic_ok": bool(topo_basic_ok),
        "csg_geometry_ok": bool(csg_geometry_ok),
        "topo_strict_ok": bool(topo_strict_ok),
        "acc_material_5pct": bool(acc_material_5pct),
        "mujoco_stable": bool(mj_stable),
        "gt_controlled_rollout_ok": bool(gt_rollout_ok),
        "s_joint_v02": bool(s_joint_v02),
        "s_joint_v03": bool(s_joint_v03),
        "mujoco_diag": mj_diag,
        "pos_err_mm": pos_mm,
        "size_err_mm": size_mm,
        "cav_pos_err_mm": float(1000.0 * np.mean(cav_pos_errs)) if cav_pos_errs else None,
        "cav_size_err_mm": float(1000.0 * np.mean(cav_size_errs)) if cav_size_errs else None,
        "mass_rel_err_pct": mass_pct,
        "friction_rel_err_pct": fric_pct,
        "stiffness_rel_err_pct": stiff_pct,
        "yield_rel_err_pct": yield_pct,
        "heldout_band_hit_rate": float(np.mean(all_hits)) if all_hits else 0.0,
        "seen_snap_rate": float(np.mean(all_snaps)) if all_snaps else 0.0,
        "band_hit_by_prop": {k: (float(np.mean(v)) if v else None) for k, v in band_hits.items()},
        "seen_snap_by_prop": {k: (float(np.mean(v)) if v else None) for k, v in seen_snaps.items()},
        "lift_disp_err_mm": float(np.mean(lift_disp_errs_mm)) if lift_disp_errs_mm else None,
        "slide_disp_err_mm": float(np.mean(slide_disp_errs_mm)) if slide_disp_errs_mm else None,
    }


def evaluate_prediction_str(
    pred_text: str,
    codec: str,
    gt_record: dict,
    verifier: MuJoCoVerifier | None = None,
    gt_rollout_cache: dict | None = None,
) -> dict:
    try:
        pred_world = decode_world_codec(pred_text, codec=codec, strict=True)
    except Exception as exc:
        return {
            "grammar_valid": False,
            "gravity_ok": False,
            "topo_basic_ok": False,
            "csg_geometry_ok": False,
            "topo_strict_ok": False,
            "acc_material_5pct": False,
            "mujoco_stable": False,
            "gt_controlled_rollout_ok": False,
            "s_joint_v02": False,
            "s_joint_v03": False,
            "heldout_band_hit_rate": 0.0,
            "seen_snap_rate": 0.0,
            "error": str(exc),
        }
    return evaluate_world_against_gt(pred_world, gt_record, verifier=verifier, gt_rollout_cache=gt_rollout_cache)


def paired_bootstrap_ci(values: list[float], n_boot: int = 1000, seed: int = 2026) -> dict:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return {"mean": None, "ci95_lo": None, "ci95_hi": None}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = np.mean(arr[idx], axis=1)
    return {
        "mean": float(np.mean(arr)),
        "ci95_lo": float(np.percentile(means, 2.5)),
        "ci95_hi": float(np.percentile(means, 97.5)),
    }


def summarize_rows(rows: list[dict], train_info: dict | None = None) -> dict:
    valid = [r for r in rows if r["grammar_valid"]]
    def _pct_ci(key: str) -> dict:
        ci = paired_bootstrap_ci([100.0 * float(bool(r.get(key, False))) for r in rows])
        return ci

    def _rate_ci(key: str) -> dict:
        ci = paired_bootstrap_ci([100.0 * float(r.get(key, 0.0)) for r in rows])
        return ci

    def _mean_valid(key: str) -> float | None:
        vals = [r[key] for r in valid if r.get(key) is not None]
        return float(np.mean(vals)) if vals else None

    s_v03 = _pct_ci("s_joint_v03")
    acc5 = _pct_ci("acc_material_5pct")
    band_hit = _rate_ci("heldout_band_hit_rate")
    snap = _rate_ci("seen_snap_rate")
    csg = _pct_ci("csg_geometry_ok")
    roll = _pct_ci("gt_controlled_rollout_ok")

    per_prop_hit = {}
    per_prop_snap = {}
    for prop in ("mass", "friction", "stiffness", "yield_f"):
        hv = [100.0 * float(r["band_hit_by_prop"][prop]) for r in valid if r.get("band_hit_by_prop", {}).get(prop) is not None]
        sv = [100.0 * float(r["seen_snap_by_prop"][prop]) for r in valid if r.get("seen_snap_by_prop", {}).get(prop) is not None]
        per_prop_hit[prop] = float(np.mean(hv)) if hv else 0.0
        per_prop_snap[prop] = float(np.mean(sv)) if sv else 0.0

    out = {
        "n_eval": len(rows),
        "grammar_valid_pct": float(100.0 * np.mean([r["grammar_valid"] for r in rows])),
        "gravity_acc_pct": float(100.0 * np.mean([r["gravity_ok"] for r in rows])),
        "topo_basic_pct": float(100.0 * np.mean([r["topo_basic_ok"] for r in rows])),
        "csg_geometry_acc_pct": csg["mean"],
        "csg_geometry_ci95": [csg["ci95_lo"], csg["ci95_hi"]],
        "acc_material_5pct": acc5["mean"],
        "acc_material_5pct_ci95": [acc5["ci95_lo"], acc5["ci95_hi"]],
        "heldout_band_hit_pct": band_hit["mean"],
        "heldout_band_hit_ci95": [band_hit["ci95_lo"], band_hit["ci95_hi"]],
        "seen_snap_rate_pct": snap["mean"],
        "seen_snap_rate_ci95": [snap["ci95_lo"], snap["ci95_hi"]],
        "heldout_band_hit_by_prop_valid": per_prop_hit,
        "seen_snap_by_prop_valid": per_prop_snap,
        "mujoco_stable_pct": float(100.0 * np.mean([r["mujoco_stable"] for r in rows])),
        "gt_controlled_rollout_pct": roll["mean"],
        "gt_controlled_rollout_ci95": [roll["ci95_lo"], roll["ci95_hi"]],
        "s_joint_v02_pct": float(100.0 * np.mean([r["s_joint_v02"] for r in rows])),
        "s_joint_v03_pct": s_v03["mean"],
        "s_joint_v03_ci95": [s_v03["ci95_lo"], s_v03["ci95_hi"]],
        "pos_err_mm_valid": _mean_valid("pos_err_mm"),
        "size_err_mm_valid": _mean_valid("size_err_mm"),
        "cav_pos_err_mm_valid": _mean_valid("cav_pos_err_mm"),
        "mass_rel_err_pct_valid": _mean_valid("mass_rel_err_pct"),
        "friction_rel_err_pct_valid": _mean_valid("friction_rel_err_pct"),
        "stiffness_rel_err_pct_valid": _mean_valid("stiffness_rel_err_pct"),
        "yield_rel_err_pct_valid": _mean_valid("yield_rel_err_pct"),
        "lift_disp_err_mm_valid": _mean_valid("lift_disp_err_mm"),
        "slide_disp_err_mm_valid": _mean_valid("slide_disp_err_mm"),
    }
    if train_info is not None:
        out["train_info"] = train_info
    return out


def build_diagnostic_oracle_worlds(train_records: list[dict], test_records: list[dict]) -> dict[str, list[PhyselWorld]]:
    """Build Train_Median_Oracle and Nearest_Seen_Train_Oracle (exact GT geometry + baseline materials)."""
    seen_vals = {k: [] for k in ("mass", "friction", "stiffness", "yield_f")}
    for r in train_records:
        for o in r["meta"]["objects"]:
            for k in seen_vals:
                seen_vals[k].append(float(o[k]))
    medians = {k: float(np.median(v)) for k, v in seen_vals.items()}
    unique_sorted = {k: np.array(sorted(set(v)), dtype=float) for k, v in seen_vals.items()}

    median_worlds = []
    nearest_worlds = []
    for r in test_records:
        w_base = PhyselWorld.from_physir(r["physir_json"], fmt="json")
        w_med = copy.deepcopy(w_base)
        w_near = copy.deepcopy(w_base)
        for b in w_med.bodies:
            if b.regime == "fixed":
                continue
            for p in b.physels:
                if p.sign >= 0:
                    p.belief.mass_kg = GaussianParam(medians["mass"], 0.05 * medians["mass"])
                p.belief.friction = GaussianParam(medians["friction"], 0.05 * medians["friction"])
                p.belief.stiffness_npm = GaussianParam(medians["stiffness"], 0.05 * medians["stiffness"])
                p.belief.yield_force_n = GaussianParam(medians["yield_f"], 0.1 * medians["yield_f"])
        for b in w_near.bodies:
            if b.regime == "fixed":
                continue
            for p in b.physels:
                if p.sign >= 0:
                    nm = float(unique_sorted["mass"][np.argmin(np.abs(unique_sorted["mass"] - p.belief.mass_kg.mean))])
                    p.belief.mass_kg = GaussianParam(nm, 0.05 * nm)
                nmu = float(unique_sorted["friction"][np.argmin(np.abs(unique_sorted["friction"] - p.belief.friction.mean))])
                nk = float(unique_sorted["stiffness"][np.argmin(np.abs(unique_sorted["stiffness"] - p.belief.stiffness_npm.mean))])
                ny = float(unique_sorted["yield_f"][np.argmin(np.abs(unique_sorted["yield_f"] - p.belief.yield_force_n.mean))])
                p.belief.friction = GaussianParam(nmu, 0.05 * nmu)
                p.belief.stiffness_npm = GaussianParam(nk, 0.05 * nk)
                p.belief.yield_force_n = GaussianParam(ny, 0.1 * ny)
        median_worlds.append(w_med)
        nearest_worlds.append(w_near)
    return {"Train_Median_Oracle": median_worlds, "Nearest_Seen_Train_Oracle": nearest_worlds}


def evaluate_counterfactual_pairs(
    preds: list[dict],
    codec: str,
    cf_records: list[dict],
) -> dict:
    """Evaluate 24 counterfactual pairs (gravity_weight, material_force, cavity_wall) for causal physics derivation."""
    rec_map = {r["id"]: r for r in cf_records}
    pred_map = {p["id"]: p["prediction"] for p in preds}
    pairs_by_id: dict[str, dict[str, dict]] = {}
    for r in cf_records:
        pid = r["cf_pair_id"]
        pairs_by_id.setdefault(pid, {})[r["cf_arm"]] = r

    results_by_type: dict[str, list[bool]] = {"gravity_weight": [], "material_force": [], "cavity_wall": []}
    pair_details = []

    for pid, arms in sorted(pairs_by_id.items()):
        ra, rb = arms["A"], arms["B"]
        cf_type = ra["cf_type"]
        try:
            wa = decode_world_codec(pred_map[ra["id"]], codec=codec, strict=True)
            wb = decode_world_codec(pred_map[rb["id"]], codec=codec, strict=True)
        except Exception as exc:
            results_by_type[cf_type].append(False)
            pair_details.append({"pair_id": pid, "cf_type": cf_type, "passed": False, "error": str(exc)})
            continue

        ga = gt_dynamic_objects_unquantized(ra)[0]
        gb = gt_dynamic_objects_unquantized(rb)[0]
        da = [b for b in wa.bodies if b.regime != "fixed"]
        db = [b for b in wb.bodies if b.regime != "fixed"]
        if len(da) != 1 or len(db) != 1:
            results_by_type[cf_type].append(False)
            pair_details.append({"pair_id": pid, "cf_type": cf_type, "passed": False, "error": "body_count_mismatch"})
            continue
        ba, bb = da[0], db[0]
        pa = next((p for p in ba.physels if p.sign >= 0), ba.physels[0])
        pb = next((p for p in bb.physels if p.sign >= 0), bb.physels[0])

        if cf_type == "gravity_weight":
            gz_a_gt = float(GRAVITY_SPECS[ra["meta"]["gravity_key"]][1])
            gz_b_gt = float(GRAVITY_SPECS[rb["meta"]["gravity_key"]][1])
            grav_ok = (
                abs(float(wa.field.gravity_mps2[2]) - gz_a_gt) < 0.30
                and abs(float(wb.field.gravity_mps2[2]) - gz_b_gt) < 0.30
            )
            ma = float(ba.total_mass_belief().mean)
            mb = float(bb.total_mass_belief().mean)
            gt_ratio = gb["mass"] / max(ga["mass"], 1e-6)
            pr_ratio = mb / max(ma, 1e-6)
            err_a = abs(ma - ga["mass"]) / ga["mass"]
            err_b = abs(mb - gb["mass"]) / gb["mass"]
            ratio_err = abs(pr_ratio / gt_ratio - 1.0)
            invar_ok = (
                abs(pa.belief.friction.mean - pb.belief.friction.mean) / max(ga["friction"], 1e-6) < 0.08
                and float(np.linalg.norm(pa.size - pb.size)) < 0.005
            )
            passed = bool(grav_ok and mb > ma and ratio_err < 0.10 and err_a < 0.10 and err_b < 0.10 and invar_ok)
            pair_details.append({
                "pair_id": pid, "cf_type": cf_type, "passed": passed,
                "m_A": ma, "m_B": mb, "gt_m_A": ga["mass"], "gt_m_B": gb["mass"],
                "pr_ratio": pr_ratio, "gt_ratio": gt_ratio,
            })

        elif cf_type == "material_force":
            mu_a, mu_b = float(pa.belief.friction.mean), float(pb.belief.friction.mean)
            k_a, k_b = float(pa.belief.stiffness_npm.mean), float(pb.belief.stiffness_npm.mean)
            ma, mb = float(ba.total_mass_belief().mean), float(bb.total_mass_belief().mean)
            ok_mu = (
                mu_b > mu_a
                and abs(mu_a - ga["friction"]) / ga["friction"] < 0.05
                and abs(mu_b - gb["friction"]) / gb["friction"] < 0.05
            )
            ok_k = (
                k_b > k_a
                and abs(k_a - ga["stiffness"]) / ga["stiffness"] < 0.05
                and abs(k_b - gb["stiffness"]) / gb["stiffness"] < 0.05
            )
            invar_ok = (
                abs(ma - mb) / max(ga["mass"], 1e-6) < 0.08
                and float(np.linalg.norm(pa.size - pb.size)) < 0.005
            )
            passed = bool(ok_mu and ok_k and invar_ok)
            pair_details.append({
                "pair_id": pid, "cf_type": cf_type, "passed": passed,
                "mu_A": mu_a, "mu_B": mu_b, "k_A": k_a, "k_B": k_b,
            })

        else:  # cavity_wall (wall 8mm vs 14mm -> d_wall = +6mm, d_r_cav = -6mm, d_h_cav = -3mm, d_z_cav = +6mm)
            cav_a = [p for p in ba.physels if p.sign < 0]
            cav_b = [p for p in bb.physels if p.sign < 0]
            if len(cav_a) != 1 or len(cav_b) != 1:
                passed = False
                pair_details.append({"pair_id": pid, "cf_type": cf_type, "passed": False, "error": "missing_cavity"})
            else:
                ca, cb = cav_a[0], cav_b[0]
                hier_ok = (
                    ca.level == 1 and ca.parent_pid == "p0" and cb.level == 1 and cb.parent_pid == "p0"
                    and abs(ca.belief.mass_kg.mean) < 1e-9 and abs(cb.belief.mass_kg.mean) < 1e-9
                )
                outer_invar = float(np.linalg.norm(pa.size - pb.size)) < 0.002 and float(np.linalg.norm(pa.pos - pb.pos)) < 0.002
                dr = float(0.5 * (ca.size[0] + ca.size[1]) - 0.5 * (cb.size[0] + cb.size[1]))
                dh = float(ca.size[2] - cb.size[2])
                dz = float(cb.pos[2] - ca.pos[2])
                shift_ok = (abs(dr - 0.006) < 0.002) and (abs(dh - 0.003) < 0.002) and (abs(dz - 0.006) < 0.002)
                passed = bool(hier_ok and outer_invar and shift_ok)
                pair_details.append({
                    "pair_id": pid, "cf_type": cf_type, "passed": passed,
                    "dr_mm": 1000.0 * dr, "dh_mm": 1000.0 * dh, "dz_mm": 1000.0 * dz,
                })
        results_by_type[cf_type].append(passed)

    all_flags = [f for lst in results_by_type.values() for f in lst]
    overall_ci = paired_bootstrap_ci([100.0 * float(x) for x in all_flags])
    return {
        "n_pairs": len(all_flags),
        "overall_cf_pass_pct": overall_ci["mean"],
        "overall_cf_ci95": [overall_ci["ci95_lo"], overall_ci["ci95_hi"]],
        "by_type_pct": {k: float(100.0 * np.mean(v)) if v else 0.0 for k, v in results_by_type.items()},
        "details": pair_details,
    }


def evaluate_all_codec_gt_references(
    test_records: list[dict],
    verifier: MuJoCoVerifier | None = None,
    gt_rollout_cache: dict | None = None,
) -> dict[str, dict]:
    """Evaluate all 5 Codec_GT_Reference baselines through the exact same v0.3 evaluator."""
    refs = {}
    # 1. Continuous Original GT
    orig_rows = []
    for r in test_records:
        w_orig = PhyselWorld.from_physir(r["physir_json"], fmt="json")
        ev = evaluate_world_against_gt(w_orig, r, verifier=verifier, gt_rollout_cache=gt_rollout_cache)
        ev["id"] = r["id"]
        orig_rows.append(ev)
    refs["Original_GT"] = summarize_rows(orig_rows)

    for label, codec in (
        ("Opaque8_GT", "opaque_8bit"),
        ("Opaque10_GT", "opaque_10bit"),
        ("MaterialDecimal_GT", "material_decimal"),
        ("FullDecimal_GT", "full_decimal"),
        ("CompactJSON_GT", "compact_json"),
    ):
        rows = []
        for r in test_records:
            ev = evaluate_prediction_str(
                r["targets"][codec], codec=codec, gt_record=r,
                verifier=verifier, gt_rollout_cache=gt_rollout_cache,
            )
            ev["id"] = r["id"]
            rows.append(ev)
        refs[label] = summarize_rows(rows)
    return refs


def plot_v03_figures_and_summary(out_dir: Path, report: dict) -> None:
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "figure.dpi": 140})

    # Fig 8: Bench 9A Codec Generalization (Band-Snapping vs Unseen Continuous Interpolation)
    b9a = report["bench9a_si"]
    refs = report["codec_gt_references"]
    oracles = report["diagnostic_oracles"]
    cond_order_9a = [
        ("Opaque10_SI_N1200_S150", "Opaque-10bit\n(SI LoRA)"),
        ("MaterialDecimal_SI_N1200_S150", "Material-Dec\n(Hybrid LoRA)"),
        ("FullDecimal_SI_N1200_S150", "Full-Decimal\n(SI LoRA)"),
        ("CompactJSON_SI_N1200_S150", "Compact-JSON\n(SI LoRA)"),
    ]
    present_9a = [(k, lbl) for k, lbl in cond_order_9a if k in b9a]
    if present_9a:
        fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.2), constrained_layout=True)
        x = np.arange(len(present_9a))
        w = 0.25

        # Panel 1: Strict S_joint_v03 vs Acc_material_5pct vs GT-Controlled Rollout
        s3 = [b9a[k]["s_joint_v03_pct"] for k, _ in present_9a]
        m5 = [b9a[k]["acc_material_5pct"] for k, _ in present_9a]
        rl = [b9a[k]["gt_controlled_rollout_pct"] for k, _ in present_9a]
        axes[0].bar(x - w, m5, w, label="Acc_material (<5%)", color="#0072B2")
        axes[0].bar(x, rl, w, label="GT-Ctrl MuJoCo Rollout", color="#56B4E9")
        axes[0].bar(x + w, s3, w, label="Strict S_joint_v03", color="#009E73")
        axes[0].set_ylim(0, 112)
        axes[0].set_xticks(x, [lbl for _, lbl in present_9a], fontsize=8)
        axes[0].set_ylabel("Held-Out Test Rate (%)")
        axes[0].set_title("Bench 9A (SI): Codec Generalization (N=48)")
        axes[0].legend(frameon=False, fontsize=7.5, loc="upper left")

        # Panel 2: Band-Snapping Decomposition (Held-Out Band Hit vs Seen-Band Snap!)
        bh = [b9a[k]["heldout_band_hit_pct"] for k, _ in present_9a]
        sn = [b9a[k]["seen_snap_rate_pct"] for k, _ in present_9a]
        axes[1].bar(x - 0.18, bh, 0.36, label="Held-Out Band Hit (%)", color="#009E73")
        axes[1].bar(x + 0.18, sn, 0.36, label="Seen-Band Snap Rate (%)", color="#D55E00")
        axes[1].set_ylim(0, 112)
        axes[1].set_xticks(x, [lbl for _, lbl in present_9a], fontsize=8)
        axes[1].set_ylabel("Per-Property Rate (%)")
        axes[1].set_title("Band-Snapping vs. True Interpolation")
        axes[1].legend(frameon=False, fontsize=8)

        # Panel 3: Codec_GT_Reference & Matched Canonical Ablation (N=400, S=100)
        nc_k = "FullDecimal_NonCanonical_SI_N400_S100"
        ca_k = "FullDecimal_Canonical_SI_N400_S100"
        if nc_k in b9a and ca_k in b9a:
            ab_labels = ["Grammar", "CSG Geom", "Mat <5%", "S_joint_v03"]
            ab_keys = ["grammar_valid_pct", "csg_geometry_acc_pct", "acc_material_5pct", "s_joint_v03_pct"]
            xa = np.arange(len(ab_labels))
            axes[2].bar(xa - 0.18, [b9a[nc_k][mk] for mk in ab_keys], 0.36, label="Non-Canonical (N=400)", color="#D55E00")
            axes[2].bar(xa + 0.18, [b9a[ca_k][mk] for mk in ab_keys], 0.36, label="Canonical (N=400)", color="#009E73")
            axes[2].set_ylim(0, 112)
            axes[2].set_xticks(xa, ab_labels, fontsize=8)
            axes[2].set_ylabel("Held-Out Test Rate (%)")
            axes[2].set_title("Full-Decimal Canonical Ablation (100 Steps)")
            axes[2].legend(frameon=False, fontsize=8)
        else:
            rk = ["Opaque8_GT", "Opaque10_GT", "MaterialDecimal_GT", "FullDecimal_GT"]
            xr = np.arange(len(rk))
            axes[2].bar(xr, [refs[k]["s_joint_v03_pct"] for k in rk], color=PALETTE[:len(rk)])
            axes[2].set_ylim(0, 112)
            axes[2].set_xticks(xr, ["8-bit", "10-bit", "MatDec", "FullDec"], fontsize=8)
            axes[2].set_ylabel("Codec GT Reference S_joint_v03 (%)")
            axes[2].set_title("Codec GT Reference Ceiling")

        fig.savefig(out_dir / "fig8_v03_codec_generalization.png", dpi=300)
        plt.close(fig)

    # Fig 9: Bench 9B-Hard Anti-Copying Physics Derivation & 24 Counterfactual Pairs
    b9b_sup = report.get("bench9b_hard_supervised", {})
    cf_res = report.get("counterfactuals_24", {})
    cond_order_9b = [
        ("Opaque10_DerivedHard_N1200_S150", "Opaque-10bit"),
        ("MaterialDecimal_DerivedHard_N1200_S150", "Material-Dec"),
        ("FullDecimal_DerivedHard_N1200_S150", "Full-Decimal"),
        ("CompactJSON_DerivedHard_N1200_S150", "Compact-JSON"),
    ]
    present_9b = [(k, lbl) for k, lbl in cond_order_9b if k in b9b_sup]
    if present_9b:
        fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.2), constrained_layout=True)
        xb = np.arange(len(present_9b))
        w = 0.25
        axes[0].bar(xb - w, [b9b_sup[k]["acc_material_5pct"] for k, _ in present_9b], w, label="Acc_material (<5%)", color="#0072B2")
        axes[0].bar(xb, [b9b_sup[k]["heldout_band_hit_pct"] for k, _ in present_9b], w, label="Held-Out Band Hit", color="#E69F00")
        axes[0].bar(xb + w, [b9b_sup[k]["s_joint_v03_pct"] for k, _ in present_9b], w, label="Strict S_joint_v03", color="#009E73")
        axes[0].set_ylim(0, 112)
        axes[0].set_xticks(xb, [lbl for _, lbl in present_9b], fontsize=8.5)
        axes[0].set_ylabel("Held-Out Test Rate (%)")
        axes[0].set_title("Bench 9B-Hard: Anti-Copying Physical Law Derivation")
        axes[0].legend(frameon=False, fontsize=8)

        # Panel 2: 24 Counterfactual Pairs by Type
        cf_present = [(k, lbl) for k, lbl in present_9b if k in cf_res]
        if cf_present:
            xc = np.arange(len(cf_present))
            w2 = 0.20
            axes[1].bar(xc - 1.5 * w2, [cf_res[k]["by_type_pct"]["gravity_weight"] for k, _ in cf_present], w2, label="Gravity-Weight (m=W/|g|)", color="#0072B2")
            axes[1].bar(xc - 0.5 * w2, [cf_res[k]["by_type_pct"]["material_force"] for k, _ in cf_present], w2, label="Breakaway+Spring", color="#E69F00")
            axes[1].bar(xc + 0.5 * w2, [cf_res[k]["by_type_pct"]["cavity_wall"] for k, _ in cf_present], w2, label="CSG Wall Cavity", color="#CC79A7")
            axes[1].bar(xc + 1.5 * w2, [cf_res[k]["overall_cf_pass_pct"] for k, _ in cf_present], w2, label="Overall CF (24 pairs)", color="#009E73")
            axes[1].set_ylim(0, 112)
            axes[1].set_xticks(xc, [lbl for _, lbl in cf_present], fontsize=8.5)
            axes[1].set_ylabel("Counterfactual Pair Pass Rate (%)")
            axes[1].set_title("24 Counterfactual Pairs (Zero-Leakage Unseen Bands)")
            axes[1].legend(frameon=False, fontsize=7.5)
        fig.savefig(out_dir / "fig9_v03_anticopying_and_cf.png", dpi=300)
        plt.close(fig)

    # Markdown Summary
    def _fmt_row(name: str, row: dict) -> str:
        ci = row.get("s_joint_v03_ci95", [0.0, 0.0])
        pe = "-" if row.get("pos_err_mm_valid") is None else f"{row['pos_err_mm_valid']:.2f}"
        me = "-" if row.get("mass_rel_err_pct_valid") is None else f"{row['mass_rel_err_pct_valid']:.2f}"
        return (
            f"| {name} | {row['grammar_valid_pct']:.1f} | {row['csg_geometry_acc_pct']:.1f} | "
            f"{row['acc_material_5pct']:.1f} | {row['heldout_band_hit_pct']:.1f} | {row['seen_snap_rate_pct']:.1f} | "
            f"{row['gt_controlled_rollout_pct']:.1f} | {row['s_joint_v02_pct']:.1f} | "
            f"**{row['s_joint_v03_pct']:.1f}** [{ci[0]:.1f}, {ci[1]:.1f}] | {pe} | {me} |"
        )

    header = [
        "| Condition | Grammar (%) | CSG Geom (%) | Mat <5% (%) | Band Hit (%) | Seen Snap (%) | GT-Ctrl Rollout (%) | S_joint_v02 (%) | S_joint_v03 (%) [95% CI] | Pos3D (mm) | Mass Err (%) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    lines = ["# Physel-3D v0.3 Benchmark 9 Verified Summary", "", "## 1. Codec GT References & Diagnostic Oracles (Fresh Held-Out N=48)", ""] + header
    for k, v in refs.items():
        lines.append(_fmt_row(k, v))
    for k, v in oracles.items():
        lines.append(_fmt_row(k, v))

    lines += ["", "## 2. Bench 9A: Direct SI Multi-Codec & Canonical Ablation (N=48)", ""] + header
    for k, v in b9a.items():
        lines.append(_fmt_row(k, v))

    if report.get("bench9b_easy_transfer"):
        lines += ["", "## 3. Bench 9B-Easy Zero-Shot Transfer (SI-Trained -> Unit Conversion, N=48)", ""] + header
        for k, v in report["bench9b_easy_transfer"].items():
            lines.append(_fmt_row(k, v))

    if report.get("bench9b_hard_transfer"):
        lines += ["", "## 4. Bench 9B-Hard Zero-Shot Transfer (SI-Trained -> Derived Physics, N=48)", ""] + header
        for k, v in report["bench9b_hard_transfer"].items():
            lines.append(_fmt_row(k, v))

    if report.get("bench9a_reverse_transfer"):
        lines += ["", "## 4b. Bench 9A Reverse Zero-Shot Transfer (DerivedHard-Trained -> SI, N=48)", ""] + header
        for k, v in report["bench9a_reverse_transfer"].items():
            lines.append(_fmt_row(k, v))

    if b9b_sup:
        lines += ["", "## 5. Bench 9B-Hard Supervised Anti-Copying Physics Derivation (N=48)", ""] + header
        for k, v in b9b_sup.items():
            lines.append(_fmt_row(k, v))

    if cf_res:
        lines += [
            "",
            "## 6. 24 Counterfactual Physics Pairs (Gravity-Weight, Breakaway+Spring, CSG Cavity Wall)",
            "",
            "| Condition | Gravity-Weight (%) | Material-Force (%) | CSG Cavity Wall (%) | Overall CF (%) [95% CI] |",
            "|---|---:|---:|---:|---:|",
        ]
        for k, v in cf_res.items():
            ci = v["overall_cf_ci95"]
            bt = v["by_type_pct"]
            lines.append(
                f"| {k} | {bt['gravity_weight']:.1f} | {bt['material_force']:.1f} | {bt['cavity_wall']:.1f} | "
                f"**{v['overall_cf_pass_pct']:.1f}** [{ci[0]:.1f}, {ci[1]:.1f}] |"
            )

    (out_dir / "summary_v03.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="results_v03")
    parser.add_argument("--train-jsonl", required=True)
    parser.add_argument("--test-jsonl", required=True)
    parser.add_argument("--cf-jsonl", required=True)
    parser.add_argument("--preds-json", required=True, help="Comma-separated prediction shard JSON paths")
    parser.add_argument("--render-demos", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_records = load_jsonl(Path(args.train_jsonl))
    test_records = load_jsonl(Path(args.test_jsonl))
    cf_records = load_jsonl(Path(args.cf_jsonl))
    test_map = {r["id"]: r for r in test_records}

    merged_conds: dict[str, dict] = {}
    model_path = ""
    for p_str in args.preds_json.split(","):
        p = Path(p_str.strip())
        if not p.exists():
            continue
        part = json.loads(p.read_text(encoding="utf-8"))
        model_path = part.get("model_path", model_path)
        merged_conds.update(part.get("conditions", {}))

    try:
        import mujoco  # noqa: F401
        verifier = MuJoCoVerifier()
    except ImportError:
        verifier = None

    gt_cache: dict = {}
    print("Evaluating 5 Codec_GT_References...", flush=True)
    codec_gt_refs = evaluate_all_codec_gt_references(test_records, verifier=verifier, gt_rollout_cache=gt_cache)

    print("Evaluating Diagnostic Oracles (Train_Median, Nearest_Seen_Train)...", flush=True)
    oracle_worlds = build_diagnostic_oracle_worlds(train_records, test_records)
    diagnostic_oracles = {}
    for oname, worlds in oracle_worlds.items():
        rows = []
        for r, w in zip(test_records, worlds):
            ev = evaluate_world_against_gt(w, r, verifier=verifier, gt_rollout_cache=gt_cache)
            ev["id"] = r["id"]
            rows.append(ev)
        diagnostic_oracles[oname] = summarize_rows(rows)

    bench9a_si = {}
    bench9a_reverse_transfer = {}
    bench9b_easy_transfer = {}
    bench9b_hard_transfer = {}
    bench9b_hard_supervised = {}
    counterfactuals_24 = {}
    all_details = {}

    for cname, cdata in merged_conds.items():
        codec = cdata["codec"]
        train_prompt_mode = cdata.get("train_prompt_mode", "si")
        tinfo = cdata.get("train_info", {})
        eval_splits = cdata.get("eval_splits", {})
        print(f"Evaluating {cname} (codec={codec}, splits={list(eval_splits.keys())})...", flush=True)

        for split_name, sdata in eval_splits.items():
            preds = sdata["predictions"]
            if split_name == "cf_derived_hard":
                cf_eval = evaluate_counterfactual_pairs(preds, codec=codec, cf_records=cf_records)
                cf_eval["truncation_count"] = sdata.get("truncation_count", 0)
                counterfactuals_24[cname] = cf_eval
                continue
            rows = []
            for p in preds:
                ev = evaluate_prediction_str(
                    p["prediction"], codec=codec, gt_record=test_map[p["id"]],
                    verifier=verifier, gt_rollout_cache=gt_cache,
                )
                ev["id"] = p["id"]
                ev["archetype"] = p["archetype"]
                rows.append(ev)
            summ = summarize_rows(rows, train_info=tinfo)
            summ["codec"] = codec
            summ["truncation_count"] = sdata.get("truncation_count", 0)
            summ["mean_gen_tokens"] = sdata.get("mean_gen_tokens")
            summ["infer_time_s"] = sdata.get("infer_time_s")
            all_details[f"{cname}::{split_name}"] = rows

            if split_name == "test_si":
                if train_prompt_mode == "derived_hard":
                    bench9a_reverse_transfer[cname] = summ
                else:
                    bench9a_si[cname] = summ
            elif split_name == "test_derived_easy":
                bench9b_easy_transfer[cname] = summ
            elif split_name == "test_derived_hard":
                if train_prompt_mode == "derived_hard":
                    bench9b_hard_supervised[cname] = summ
                else:
                    bench9b_hard_transfer[cname] = summ

    # Optional Blender 5 + MuJoCo visual verification of 3 held-out 9B-Hard direct worlds
    rendered_demos = []
    if args.render_demos and "FullDecimal_DerivedHard_N1200_S150" in merged_conds:
        cname = "FullDecimal_DerivedHard_N1200_S150"
        detail_key = f"{cname}::test_derived_hard"
        if detail_key in all_details:
            pred_map = {
                p["id"]: p["prediction"]
                for p in merged_conds[cname]["eval_splits"]["test_derived_hard"]["predictions"]
            }
            render_dir = out_dir / "renders_v03"
            render_dir.mkdir(parents=True, exist_ok=True)
            chosen_archs = set()
            for r in all_details[detail_key]:
                if r["s_joint_v03"] and r["archetype"] not in chosen_archs:
                    chosen_archs.add(r["archetype"])
                    gt_w = PhyselWorld.from_physir(test_map[r["id"]]["physir_json"], fmt="json")
                    pr_w = decode_world_codec(pred_map[r["id"]], codec="full_decimal", strict=True)
                    entry = {"id": r["id"], "archetype": r["archetype"]}
                    try:
                        gt_b = str(render_dir / f"v03_gt_{r['archetype']}.png")
                        pr_b = str(render_dir / f"v03_pred_{r['archetype']}.png")
                        render_with_bpy(gt_w, gt_b, samples=20, resolution=(400, 300))
                        render_with_bpy(pr_w, pr_b, samples=20, resolution=(400, 300))
                        entry["gt_blender"] = gt_b
                        entry["pred_blender"] = pr_b
                    except Exception as exc:
                        entry["blender_error"] = str(exc)
                    if verifier is not None:
                        try:
                            mj_p = str(render_dir / f"v03_mujoco_{r['archetype']}.png")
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
                    axes[row_i, 0].set_title(f"Continuous GT ({d['archetype']})", fontsize=9.5, fontweight="bold")
                    axes[row_i, 0].axis("off")
                    axes[row_i, 1].imshow(np.asarray(Image.open(d["pred_blender"])))
                    axes[row_i, 1].set_title("9B-Hard Derived -> Full-Decimal (Blender 5)", fontsize=9.5, fontweight="bold")
                    axes[row_i, 1].axis("off")
                    if "pred_mujoco" in d and Path(d["pred_mujoco"]).exists():
                        axes[row_i, 2].imshow(np.asarray(Image.open(d["pred_mujoco"])))
                        axes[row_i, 2].set_title("GT-Controlled MuJoCo PASS (S_joint_v03)", fontsize=9.5, fontweight="bold")
                    axes[row_i, 2].axis("off")
                fig.savefig(out_dir / "demo_v03_direct_worlds.png", dpi=220)
                plt.close(fig)

    report = {
        "benchmark": "bench9_v03_hybrid_codecs",
        "model_path": model_path,
        "n_train": len(train_records),
        "n_test": len(test_records),
        "n_cf_pairs": len(cf_records) // 2,
        "codec_gt_references": codec_gt_refs,
        "diagnostic_oracles": diagnostic_oracles,
        "bench9a_si": bench9a_si,
        "bench9a_reverse_transfer": bench9a_reverse_transfer,
        "bench9b_easy_transfer": bench9b_easy_transfer,
        "bench9b_hard_transfer": bench9b_hard_transfer,
        "bench9b_hard_supervised": bench9b_hard_supervised,
        "counterfactuals_24": counterfactuals_24,
        "rendered_demos": rendered_demos,
        "details": all_details,
    }
    (out_dir / "bench9_v03_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    plot_v03_figures_and_summary(out_dir, report)
    print(f"Saved Bench 9 v0.3 results and summary to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
