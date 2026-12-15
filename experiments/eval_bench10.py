"""Benchmark 10 (v0.4) Evaluator: Continuous OOD Physics Laws, 48 Independent 1-Factor Counterfactuals,
Closest-Identity Full-Scene Verification, Direct vs <calc> Diagnostics, and 3-Seed Clustered Bootstrap CIs.
"""

from __future__ import annotations

import argparse
import copy
from decimal import Decimal
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linear_sum_assignment

from nuxel.bridges.mujoco_bridge import MuJoCoVerifier
from nuxel.factory import GRAVITY_SPECS, MATERIAL_BANDS, strip_calc_prefix
from nuxel.interactions import JointEdge
from nuxel.primitives import GaussianParam, quat_to_rotmat
from nuxel.tokenizer import decode_world_codec, encode_world_codec
from nuxel.world import NuxelWorld


PALETTE = ("#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9")


def load_jsonl(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def gt_gz(gt_record: dict) -> float:
    meta = gt_record["meta"]
    if "gravity_z" in meta:
        return float(meta["gravity_z"])
    return float(GRAVITY_SPECS[meta["gravity_key"]][1])


def gt_dynamic_objects_unquantized(gt_record: dict) -> list[dict]:
    meta = gt_record["meta"]
    objs = []
    base_top_z = 0.0
    for item in meta["objects"]:
        sz, sx, sy = float(item["sz"]), float(item["sx"]), float(item["sy"])
        x, y = float(item["x"]), float(item["y"])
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
    n_g, n_p = len(gt_objs), len(pr_dyn)
    if n_g == 0 or n_p == 0:
        return [], abs(n_g - n_p)
    cost = np.zeros((n_g, n_p), dtype=float)
    for i, g in enumerate(gt_objs):
        for j, pb in enumerate(pr_dyn):
            p_solid = next((p for p in pb.nuxels if p.sign >= 0), pb.nuxels[0])
            d3 = float(np.linalg.norm(pb.com_world() - g["pos"]))
            dsz = float(np.linalg.norm(np.sort(p_solid.size) - np.sort(g["size"])))
            reg_pen = 0.0 if pb.regime == g["regime"] else 0.35
            cav_pen = 0.0 if any(p.sign < 0 for p in pb.nuxels) == g["hollow"] else 0.25
            cost[i, j] = d3 + 0.5 * dsz + reg_pen + cav_pen
    row_ind, col_ind = linear_sum_assignment(cost)
    return [(int(i), gt_objs[i], pr_dyn[j]) for i, j in zip(row_ind, col_ind)], abs(n_g - n_p)


def _world_oriented_extents(nuxel) -> np.ndarray:
    return np.abs(quat_to_rotmat(nuxel.quat)) @ np.asarray(nuxel.size, dtype=float)


def _csg_body_sdf_agreement(gt_body, pred_body, grid_n: int = 6) -> float:
    gt_solid = next((p for p in gt_body.nuxels if p.sign >= 0), gt_body.nuxels[0])
    ext = _world_oriented_extents(gt_solid) * 1.25
    c = np.asarray(gt_solid.pos, dtype=float)
    xs = np.linspace(c[0] - ext[0], c[0] + ext[0], grid_n)
    ys = np.linspace(c[1] - ext[1], c[1] + ext[1], grid_n)
    zs = np.linspace(c[2] - ext[2], c[2] + ext[2], grid_n)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.column_stack((gx.ravel(), gy.ravel(), gz.ravel()))
    return float(np.mean((np.asarray(gt_body.sdf(pts), dtype=float) <= 0.0) == (np.asarray(pred_body.sdf(pts), dtype=float) <= 0.0)))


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
    gt_world: NuxelWorld,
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
    gz = gt_gz(gt_record)
    is_stacked = (
        gt_record["archetype"] in ("stacked_blocks", "two_obj_stacked")
        or any(g.get("stacked_on") for g in gt_objs)
    )
    targets = (
        [(idx, g) for idx, g in enumerate(gt_objs) if g.get("stacked_on")]
        if is_stacked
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
                "kind": "joint", "force": f_vec, "duration_s": 0.25,
                "gt_passed": bool(r["passed"]), "gt_disp": (p1 - p0).tolist(),
            }
        else:
            fz_gt = 1.45 * float(g["mass"]) * abs(gz)
            f_lift = np.array([0.0, 0.0, fz_gt, 0.0, 0.0, 0.0], dtype=float)
            r_lift = verifier.verify_rollout(gt_world, applied_forces={gt_bid: f_lift}, duration_s=0.25)
            p0_l = np.asarray(r_lift["initial_poses"][gt_bid]["pos"], dtype=float)
            p1_l = np.asarray(r_lift["final_poses"][gt_bid]["pos"], dtype=float)
            entry = {
                "kind": "free", "lift_force": f_lift, "lift_duration_s": 0.25,
                "gt_lift_passed": bool(r_lift["passed"]), "gt_lift_disp": (p1_l - p0_l).tolist(),
            }
            if not g.get("stacked_on"):
                fx_gt = (float(g["friction"]) + 0.35) * float(g["mass"]) * abs(gz)
                f_slide = np.array([fx_gt, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
                r_slide = verifier.verify_rollout(gt_world, applied_forces={gt_bid: f_slide}, duration_s=0.25)
                p0_s = np.asarray(r_slide["initial_poses"][gt_bid]["pos"], dtype=float)
                p1_s = np.asarray(r_slide["final_poses"][gt_bid]["pos"], dtype=float)
                entry.update({
                    "slide_force": f_slide, "slide_duration_s": 0.25,
                    "gt_slide_passed": bool(r_slide["passed"]),
                    "gt_slide_target_tipped": bool(gt_bid in r_slide["tipping_events"]),
                    "gt_slide_target_crushed": bool(gt_bid in r_slide["crush_events"]),
                    "gt_slide_penetration_m": float(r_slide["max_penetration_m"]),
                    "gt_slide_disp": (p1_s - p0_s).tolist(),
                })
            probes[idx] = entry
    ref = {"targets": [idx for idx, _ in targets], "probes": probes}
    if cache is not None:
        cache[rec_id] = ref
    return ref


def _parse_calc_block(calc_block: str) -> dict[str, dict[str, float]]:
    parsed: dict[str, dict[str, float]] = {}
    for ln in calc_block.splitlines():
        s = ln.strip()
        if not s or s in ("<calc>", "</calc>"):
            continue
        m_id = re.match(r"^(b\d+):\s*(.+)$", s)
        if not m_id:
            continue
        bid, rest = m_id.group(1), m_id.group(2)
        vals = {}
        for key, pat in (
            ("mass", r"m=[^ \n]*?=([0-9.]+)|m=([0-9.]+)"),
            ("friction", r"mu=[^ \n]*?=([0-9.]+)|mu=([0-9.]+)"),
            ("stiffness", r"k=[^ \n]*?=([0-9.]+)|k=([0-9.]+)"),
            ("yield_f", r"Fy=[^ \n]*?=([0-9.]+)|Fy=([0-9.]+)"),
        ):
            mm = re.search(pat, rest)
            if mm:
                vals[key] = float(mm.group(1) if mm.group(1) is not None else mm.group(2))
        parsed[bid] = vals
    return parsed


def evaluate_world_against_gt(
    pred_world: NuxelWorld,
    gt_record: dict,
    verifier: MuJoCoVerifier | None = None,
    gt_rollout_cache: dict | None = None,
    calc_block: str | None = None,
) -> dict:
    gt_world = NuxelWorld.from_nuxir((gt_record.get("nuxir_json") or gt_record["physir_json"]), fmt="json")
    gt_objs = gt_dynamic_objects_unquantized(gt_record)
    gz = gt_gz(gt_record)

    gz_pr = float(pred_world.field.gravity_mps2[2])
    gxy_pr = float(np.hypot(pred_world.field.gravity_mps2[0], pred_world.field.gravity_mps2[1]))
    gravity_ok = (abs(gz_pr - gz) < 0.30) and (gxy_pr < 0.20)

    gt_regimes = sorted(b.regime for b in gt_world.bodies)
    pr_regimes = sorted(b.regime for b in pred_world.bodies)
    gt_cav_cnt = sum(1 for b in gt_world.bodies for p in b.nuxels if p.sign < 0)
    pr_cav_cnt = sum(1 for b in pred_world.bodies for p in b.nuxels if p.sign < 0)
    gt_jnts = [e for e in gt_world.interactions if isinstance(e, JointEdge)]
    pr_jnts = [e for e in pred_world.interactions if isinstance(e, JointEdge)]
    pr_body_map = {b.id: b for b in pred_world.bodies}
    jnt_conn_ok = True
    for e in pr_jnts:
        ba, bb = e.pair[0].split(".", 1)[0], e.pair[1].split(".", 1)[0]
        if ba not in pr_body_map or bb not in pr_body_map or pr_body_map[bb].regime != "articulated":
            jnt_conn_ok = False
    topo_basic_ok = (
        (pr_regimes == gt_regimes) and (pr_cav_cnt == gt_cav_cnt)
        and (len(pr_jnts) == len(gt_jnts)) and jnt_conn_ok
    )

    gt_fixed = [b for b in gt_world.bodies if b.regime == "fixed"]
    pr_fixed = [b for b in pred_world.bodies if b.regime == "fixed"]
    table_geom_ok = False
    table_world_ext_err_mm = None
    if len(gt_fixed) == len(pr_fixed) == 1 and len(pr_fixed[0].nuxels) == 1:
        gt_tp, pr_tp = gt_fixed[0].nuxels[0], pr_fixed[0].nuxels[0]
        t_pos_err = float(np.linalg.norm(pr_tp.pos - gt_tp.pos))
        t_ext_err = float(np.linalg.norm(_world_oriented_extents(pr_tp) - _world_oriented_extents(gt_tp)))
        t_eps_err = float(np.max(np.abs(np.asarray(pr_tp.eps) - np.asarray(gt_tp.eps))))
        table_world_ext_err_mm = float(1000.0 * t_ext_err)
        table_geom_ok = bool(t_pos_err < 0.015 and t_ext_err < 0.008 and t_eps_err < 0.05)

    gt_dyn = [b for b in gt_world.bodies if b.regime != "fixed"]
    gt_dyn_pairs, _ = hungarian_3d_match(gt_objs, gt_dyn)
    gt_body_by_idx = {idx: gb for idx, _, gb in gt_dyn_pairs}

    pr_dyn = [b for b in pred_world.bodies if b.regime != "fixed"]
    pairs, unmatched = hungarian_3d_match(gt_objs, pr_dyn)

    pos_errs, size_errs, world_ext_errs = [], [], []
    mat_rel_errs = {"mass": [], "friction": [], "stiffness": [], "yield_f": []}
    band_hits = {"mass": [], "friction": [], "stiffness": [], "yield_f": []}
    seen_snaps = {"mass": [], "friction": [], "stiffness": [], "yield_f": []}
    exact_hits = {"mass": [], "friction": [], "stiffness": [], "yield_f": []}
    tol1_hits = {"mass": [], "friction": [], "stiffness": [], "yield_f": []}
    tol3_hits = {"mass": [], "friction": [], "stiffness": [], "yield_f": []}
    tol5_hits = {"mass": [], "friction": [], "stiffness": [], "yield_f": []}
    obj_all4_5pct, obj_all4_3pct, obj_all4_1pct = [], [], []
    csg_checks, hollow_csg_checks, full_body_geom_checks = [], [], []
    calc_write_match_flags: list[bool] = []
    calc_parsed = _parse_calc_block(calc_block) if calc_block else {}

    for g_idx, g, pb in pairs:
        gb = gt_body_by_idx[g_idx]
        gt_solid = next((p for p in gb.nuxels if p.sign >= 0), gb.nuxels[0])
        pos_nuxels = [p for p in pb.nuxels if p.sign >= 0]
        p_solid = pos_nuxels[0] if pos_nuxels else pb.nuxels[0]
        pos_errs.append(float(np.linalg.norm(pb.com_world() - g["pos"])))
        size_errs.append(float(np.linalg.norm(np.sort(p_solid.size) - np.sort(g["size"]))))
        w_ext_err = float(np.linalg.norm(_world_oriented_extents(p_solid) - _world_oriented_extents(gt_solid)))
        world_ext_errs.append(w_ext_err)
        eps_err = float(np.max(np.abs(np.asarray(p_solid.eps) - np.asarray(gt_solid.eps))))

        pr_vals = {
            "mass": float(pb.total_mass_belief().mean),
            "friction": float(p_solid.belief.friction.mean),
            "stiffness": float(p_solid.belief.stiffness_npm.mean),
            "yield_f": float(p_solid.belief.yield_force_n.mean),
        }
        if calc_block is not None:
            cv = calc_parsed.get(pb.id, {})
            calc_write_match_flags.append(bool(
                all(k in cv and abs(cv[k] - pr_vals[k]) <= 1e-6 for k in ("mass", "friction", "stiffness", "yield_f"))
            ))

        ok5 = ok3 = ok1 = True
        for prop, dec in (("mass", 2), ("friction", 2), ("stiffness", 0), ("yield_f", 1)):
            rel = abs(pr_vals[prop] - g[prop]) / max(g[prop], 1e-6)
            mat_rel_errs[prop].append(rel)
            exact_hits[prop].append(bool(round(pr_vals[prop], dec) == round(g[prop], dec)))
            tol1_hits[prop].append(bool(rel < 0.01))
            tol3_hits[prop].append(bool(rel < 0.03))
            tol5_hits[prop].append(bool(rel < 0.05))
            if rel >= 0.05:
                ok5 = False
            if rel >= 0.03:
                ok3 = False
            if rel >= 0.01:
                ok1 = False
            tb = _find_true_test_band(g[prop], prop)
            if tb is not None:
                band_hits[prop].append(bool(tb[0] - 1e-9 <= pr_vals[prop] <= tb[1] + 1e-9))
            seen_snaps[prop].append(_in_train_bands(pr_vals[prop], prop))
        obj_all4_5pct.append(ok5)
        obj_all4_3pct.append(ok3)
        obj_all4_1pct.append(ok1)

        cavs = [p for p in pb.nuxels if p.sign < 0]
        if g["hollow"]:
            if len(cavs) == 1 and len(pos_nuxels) == 1:
                c = cavs[0]
                gt_cav = next(p for p in gb.nuxels if p.sign < 0)
                c_pos_err = float(np.linalg.norm(c.pos - g["cav_pos"]))
                c_sz_err = float(np.linalg.norm(_world_oriented_extents(c) - _world_oriented_extents(gt_cav)))
                c_eps_err = float(np.max(np.abs(np.asarray(c.eps) - np.asarray(gt_cav.eps))))
                sdf_agree = _csg_body_sdf_agreement(gb, pb, grid_n=6)
                csg_ok = bool(
                    c.sign == -1 and c.level == 1 and c.parent_pid == "p0"
                    and abs(c.belief.mass_kg.mean) < 1e-9
                    and c_pos_err < 0.005 and c_sz_err < 0.005 and c_eps_err < 0.05 and sdf_agree >= 0.95
                )
            else:
                csg_ok = False
            hollow_csg_checks.append(csg_ok)
        else:
            csg_ok = (len(cavs) == 0)
        csg_checks.append(csg_ok)
        full_body_geom_checks.append(bool(
            len(pos_nuxels) == 1 and float(np.linalg.norm(pb.com_world() - g["pos"])) < 0.015
            and w_ext_err < 0.008 and eps_err < 0.05 and csg_ok
        ))

    csg_geometry_ok = bool(unmatched == 0 and bool(csg_checks) and all(csg_checks))
    has_hollow = bool(hollow_csg_checks)
    csg_hollow_ok = bool(unmatched == 0 and all(hollow_csg_checks)) if has_hollow else None
    full_scene_geom_ok = bool(unmatched == 0 and table_geom_ok and bool(full_body_geom_checks) and all(full_body_geom_checks))
    topo_strict_ok = bool(topo_basic_ok and csg_geometry_ok)
    acc_material_5pct = bool(unmatched == 0 and bool(obj_all4_5pct) and all(obj_all4_5pct))
    acc_material_3pct = bool(unmatched == 0 and bool(obj_all4_3pct) and all(obj_all4_3pct))
    acc_material_1pct = bool(unmatched == 0 and bool(obj_all4_1pct) and all(obj_all4_1pct))

    mj_stable = False
    gt_rollout_ok = False
    mj_diag = "mujoco_unavailable"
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
                        pr_r = verifier.verify_rollout(pred_world, applied_forces={pb.id: spec["force"]}, duration_s=spec["duration_s"])
                        p0 = np.asarray(pr_r["initial_poses"][pb.id]["pos"], dtype=float)
                        p1 = np.asarray(pr_r["final_poses"][pb.id]["pos"], dtype=float)
                        d_pr = p1 - p0
                        d_gt = np.asarray(spec["gt_disp"], dtype=float)
                        ok_one = bool(
                            pr_r["passed"] and d_pr[0] > 0.025 and abs(d_pr[1]) < 0.02 and abs(d_pr[2]) < 0.02
                            and abs(d_pr[0] - d_gt[0]) <= max(0.03, 0.35 * abs(d_gt[0]))
                        )
                    else:
                        pr_l = verifier.verify_rollout(pred_world, applied_forces={pb.id: spec["lift_force"]}, duration_s=spec["lift_duration_s"])
                        p0_l = np.asarray(pr_l["initial_poses"][pb.id]["pos"], dtype=float)
                        p1_l = np.asarray(pr_l["final_poses"][pb.id]["pos"], dtype=float)
                        dz_pr = float(p1_l[2] - p0_l[2])
                        dz_gt = float(spec["gt_lift_disp"][2])
                        ok_lift = bool(pr_l["passed"] and dz_pr > 0.015 and abs(dz_pr - dz_gt) <= max(0.012, 0.30 * abs(dz_gt)))
                        ok_slide = True
                        if "slide_force" in spec:
                            pr_s = verifier.verify_rollout(pred_world, applied_forces={pb.id: spec["slide_force"]}, duration_s=spec["slide_duration_s"])
                            p0_s = np.asarray(pr_s["initial_poses"][pb.id]["pos"], dtype=float)
                            p1_s = np.asarray(pr_s["final_poses"][pb.id]["pos"], dtype=float)
                            dx_pr = float(p1_s[0] - p0_s[0])
                            dx_gt = float(spec["gt_slide_disp"][0])
                            if spec["gt_slide_passed"]:
                                ok_slide = bool(pr_s["passed"] and abs(dx_pr - dx_gt) <= max(0.012, 0.30 * abs(dx_gt)))
                            else:
                                ok_slide = bool(
                                    pr_s["all_finite"]
                                    and (pr_s["max_penetration_m"] <= max(0.015, spec["gt_slide_penetration_m"] + 0.005))
                                    and ((pb.id in pr_s["tipping_events"]) == spec["gt_slide_target_tipped"])
                                    and ((pb.id in pr_s["crush_events"]) == spec["gt_slide_target_crushed"])
                                    and (abs(dx_pr - dx_gt) <= max(0.015, 0.30 * abs(dx_gt)))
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
    s_joint_dyn = bool(
        gravity_ok and topo_strict_ok and unmatched == 0
        and pos_mm is not None and pos_mm < 15.0 and size_mm is not None and size_mm < 8.0
        and acc_material_5pct and mj_stable and gt_rollout_ok
    )
    s_joint_full = bool(s_joint_dyn and full_scene_geom_ok)

    all_hits = [h for lst in band_hits.values() for h in lst]
    all_snaps = [s for lst in seen_snaps.values() for s in lst]
    return {
        "grammar_valid": True,
        "gravity_band": gt_record.get("gravity_band", gt_record["meta"].get("gravity_band")),
        "gravity_ok": bool(gravity_ok),
        "table_geom_ok": bool(table_geom_ok),
        "csg_geometry_ok": bool(csg_geometry_ok),
        "has_hollow": bool(has_hollow),
        "csg_hollow_ok": csg_hollow_ok,
        "full_scene_geom_ok": bool(full_scene_geom_ok),
        "acc_material_1pct": bool(acc_material_1pct),
        "acc_material_3pct": bool(acc_material_3pct),
        "acc_material_5pct": bool(acc_material_5pct),
        "mujoco_stable": bool(mj_stable),
        "gt_controlled_rollout_ok": bool(gt_rollout_ok),
        "s_joint_dyn": bool(s_joint_dyn),
        "s_joint_full": bool(s_joint_full),
        "mujoco_diag": mj_diag,
        "pos_err_mm": pos_mm,
        "size_err_mm": size_mm,
        "table_world_ext_err_mm": table_world_ext_err_mm,
        "mass_rel_err_pct": float(100.0 * np.mean(mat_rel_errs["mass"])) if mat_rel_errs["mass"] else None,
        "friction_rel_err_pct": float(100.0 * np.mean(mat_rel_errs["friction"])) if mat_rel_errs["friction"] else None,
        "stiffness_rel_err_pct": float(100.0 * np.mean(mat_rel_errs["stiffness"])) if mat_rel_errs["stiffness"] else None,
        "yield_rel_err_pct": float(100.0 * np.mean(mat_rel_errs["yield_f"])) if mat_rel_errs["yield_f"] else None,
        "exact_by_prop": {k: (float(np.mean(v)) if v else None) for k, v in exact_hits.items()},
        "tol1_by_prop": {k: (float(np.mean(v)) if v else None) for k, v in tol1_hits.items()},
        "tol3_by_prop": {k: (float(np.mean(v)) if v else None) for k, v in tol3_hits.items()},
        "tol5_by_prop": {k: (float(np.mean(v)) if v else None) for k, v in tol5_hits.items()},
        "heldout_band_hit_rate": float(np.mean(all_hits)) if all_hits else 0.0,
        "seen_snap_rate": float(np.mean(all_snaps)) if all_snaps else 0.0,
        "calc_write_consistent": bool(all(calc_write_match_flags)) if calc_write_match_flags else None,
    }


def evaluate_prediction_str(
    pred_text: str,
    codec: str,
    gt_record: dict,
    verifier: MuJoCoVerifier | None = None,
    gt_rollout_cache: dict | None = None,
    expect_calc: bool = False,
) -> dict:
    has_hollow = any(o.get("hollow", False) for o in gt_record["meta"]["objects"])
    calc_block = None
    world_text = pred_text
    try:
        if expect_calc:
            calc_block, world_text = strip_calc_prefix(pred_text, strict=True)
        pred_world = decode_world_codec(world_text, codec=codec, strict=True)
    except Exception as exc:
        return {
            "grammar_valid": False,
            "gravity_band": gt_record.get("gravity_band", gt_record["meta"].get("gravity_band")),
            "gravity_ok": False, "table_geom_ok": False, "csg_geometry_ok": False,
            "has_hollow": bool(has_hollow), "csg_hollow_ok": False if has_hollow else None,
            "full_scene_geom_ok": False, "acc_material_1pct": False, "acc_material_3pct": False,
            "acc_material_5pct": False, "mujoco_stable": False, "gt_controlled_rollout_ok": False,
            "s_joint_dyn": False, "s_joint_full": False,
            "heldout_band_hit_rate": 0.0, "seen_snap_rate": 0.0,
            "calc_write_consistent": False if expect_calc else None,
            "error": str(exc),
        }
    return evaluate_world_against_gt(
        pred_world, gt_record, verifier=verifier, gt_rollout_cache=gt_rollout_cache, calc_block=calc_block,
    )


def bootstrap_ci(values: list[float], n_boot: int = 1000, seed: int = 2026) -> dict:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return {"mean": None, "ci95_lo": None, "ci95_hi": None}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = np.mean(arr[idx], axis=1)
    return {"mean": float(np.mean(arr)), "ci95_lo": float(np.percentile(means, 2.5)), "ci95_hi": float(np.percentile(means, 97.5))}


def clustered_paired_diff_ci(
    seed_rows_a: list[list[dict]],
    seed_rows_b: list[list[dict]],
    metric_key: str,
    id_key: str = "id",
    n_boot: int = 1000,
    seed: int = 2026,
) -> dict:
    """World-clustered / pair-clustered paired-difference bootstrap CI across multiple seeds.

    First averages each cluster's paired difference (A - B) across the K seeds, then bootstraps over the
    N independent clusters (48 worlds or 48 CF pairs) — never falsely inflating N to N*K!
    Raises ValueError on mismatched seed counts or cluster IDs (never silently drops missing shards/worlds).
    """
    if len(seed_rows_a) == 0 or len(seed_rows_a) != len(seed_rows_b):
        raise ValueError(f"Mismatched seed counts in clustered_paired_diff_ci: {len(seed_rows_a)} vs {len(seed_rows_b)}")
    per_seed_diffs = []
    common_ids = None
    for s_idx, (ra, rb) in enumerate(zip(seed_rows_a, seed_rows_b)):
        ma = {r[id_key]: 100.0 * float(bool(r.get(metric_key, False))) for r in ra}
        mb = {r[id_key]: 100.0 * float(bool(r.get(metric_key, False))) for r in rb}
        if len(ma) != len(ra) or len(mb) != len(rb):
            raise ValueError(f"Duplicate cluster IDs detected on seed index {s_idx}")
        if set(ma.keys()) != set(mb.keys()) or len(ma) == 0:
            raise ValueError(f"Mismatched cluster IDs on seed index {s_idx}: {len(ma)} vs {len(mb)}")
        ids = set(ma.keys())
        if common_ids is not None and ids != common_ids:
            raise ValueError(f"Inconsistent cluster IDs across seeds at index {s_idx}")
        common_ids = ids
        per_seed_diffs.append((ma, mb))
    sorted_ids = sorted(common_ids or ())
    cluster_diffs = [
        float(np.mean([ma[cid] - mb[cid] for ma, mb in per_seed_diffs]))
        for cid in sorted_ids
    ]
    ci = bootstrap_ci(cluster_diffs, n_boot=n_boot, seed=seed)
    return {
        "n_clusters": len(sorted_ids),
        "n_seeds": len(per_seed_diffs),
        "diff_pp": ci["mean"],
        "ci95_lo": ci["ci95_lo"],
        "ci95_hi": ci["ci95_hi"],
        "ci95_excludes_zero": bool(ci["ci95_lo"] > 0.0 or ci["ci95_hi"] < 0.0) if ci["ci95_lo"] is not None else False,
        "significant_95": bool(ci["ci95_lo"] > 0.0 or ci["ci95_hi"] < 0.0) if ci["ci95_lo"] is not None else False,
    }


def summarize_rows(rows: list[dict], train_info: dict | None = None) -> dict:
    valid = [r for r in rows if r["grammar_valid"]]
    def _mean_valid(k: str) -> float | None:
        vs = [r[k] for r in valid if r.get(k) is not None]
        return float(np.mean(vs)) if vs else None

    s_full = bootstrap_ci([100.0 * float(bool(r["s_joint_full"])) for r in rows])
    s_dyn = bootstrap_ci([100.0 * float(bool(r["s_joint_dyn"])) for r in rows])
    hollow_rows = [r for r in rows if r.get("has_hollow")]
    interp_rows = [r for r in rows if r.get("gravity_band") == "ood_interp"]
    extrap_rows = [r for r in rows if r.get("gravity_band") == "ood_extrap"]

    exact_prop = {}
    tol5_prop = {}
    for p in ("mass", "friction", "stiffness", "yield_f"):
        ev = [100.0 * float(r["exact_by_prop"][p]) for r in valid if r.get("exact_by_prop", {}).get(p) is not None]
        tv = [100.0 * float(r["tol5_by_prop"][p]) for r in valid if r.get("tol5_by_prop", {}).get(p) is not None]
        exact_prop[p] = float(np.mean(ev)) if ev else 0.0
        tol5_prop[p] = float(np.mean(tv)) if tv else 0.0

    calc_flags = [r["calc_write_consistent"] for r in valid if r.get("calc_write_consistent") is not None]
    out = {
        "n_eval": len(rows),
        "grammar_valid_pct": float(100.0 * np.mean([r["grammar_valid"] for r in rows])),
        "gravity_acc_pct": float(100.0 * np.mean([r["gravity_ok"] for r in rows])),
        "table_geom_acc_pct": float(100.0 * np.mean([r["table_geom_ok"] for r in rows])),
        "csg_geometry_acc_pct": float(100.0 * np.mean([r["csg_geometry_ok"] for r in rows])),
        "csg_hollow_subset_acc_pct": float(100.0 * np.mean([bool(r.get("csg_hollow_ok", False)) for r in hollow_rows])) if hollow_rows else None,
        "full_scene_geom_acc_pct": float(100.0 * np.mean([r["full_scene_geom_ok"] for r in rows])),
        "acc_material_1pct": float(100.0 * np.mean([r["acc_material_1pct"] for r in rows])),
        "acc_material_3pct": float(100.0 * np.mean([r["acc_material_3pct"] for r in rows])),
        "acc_material_5pct": float(100.0 * np.mean([r["acc_material_5pct"] for r in rows])),
        "exact_by_prop_valid": exact_prop,
        "tol5_by_prop_valid": tol5_prop,
        "heldout_band_hit_pct": float(100.0 * np.mean([r["heldout_band_hit_rate"] for r in rows])),
        "seen_snap_rate_pct": float(100.0 * np.mean([r["seen_snap_rate"] for r in rows])),
        "mujoco_stable_pct": float(100.0 * np.mean([r["mujoco_stable"] for r in rows])),
        "gt_controlled_rollout_pct": float(100.0 * np.mean([r["gt_controlled_rollout_ok"] for r in rows])),
        "s_joint_dyn_pct": s_dyn["mean"],
        "s_joint_dyn_ci95": [s_dyn["ci95_lo"], s_dyn["ci95_hi"]],
        "s_joint_full_pct": s_full["mean"],
        "s_joint_full_ci95": [s_full["ci95_lo"], s_full["ci95_hi"]],
        "s_joint_full_interp_pct": float(100.0 * np.mean([r["s_joint_full"] for r in interp_rows])) if interp_rows else None,
        "s_joint_full_extrap_pct": float(100.0 * np.mean([r["s_joint_full"] for r in extrap_rows])) if extrap_rows else None,
        "pos_err_mm_valid": _mean_valid("pos_err_mm"),
        "mass_rel_err_pct_valid": _mean_valid("mass_rel_err_pct"),
        "friction_rel_err_pct_valid": _mean_valid("friction_rel_err_pct"),
        "stiffness_rel_err_pct_valid": _mean_valid("stiffness_rel_err_pct"),
        "yield_rel_err_pct_valid": _mean_valid("yield_rel_err_pct"),
        "calc_write_consistent_pct_valid": float(100.0 * np.mean(calc_flags)) if calc_flags else None,
    }
    if train_info is not None:
        out["train_info"] = train_info
    return out


CF_TYPES = (
    "cf_gravity_denom",
    "cf_friction_num",
    "cf_friction_denom",
    "cf_stiffness_num",
    "cf_stiffness_denom",
    "cf_wall_only",
)


def evaluate_v04_counterfactual_pairs(
    preds: list[dict],
    codec: str,
    cf_records: list[dict],
    expect_calc: bool = False,
) -> dict:
    """Evaluate all 48 independent 1-factor CF pairs (6 groups x 8) with strict non-intervened invariance."""
    pred_map = {p["id"]: p["prediction"] for p in preds}
    pairs_by_id: dict[str, dict[str, dict]] = {}
    for r in cf_records:
        pairs_by_id.setdefault(r["cf_pair_id"], {})[r["cf_arm"]] = r

    res_by_type: dict[str, list[bool]] = {t: [] for t in CF_TYPES}
    pair_details = []

    for pid, arms in sorted(pairs_by_id.items()):
        ra, rb = arms["A"], arms["B"]
        cf_type = ra["cf_type"]
        try:
            sa, sb = pred_map[ra["id"]], pred_map[rb["id"]]
            if expect_calc:
                _, sa = strip_calc_prefix(sa, strict=True)
                _, sb = strip_calc_prefix(sb, strict=True)
            wa = decode_world_codec(sa, codec=codec, strict=True)
            wb = decode_world_codec(sb, codec=codec, strict=True)
        except Exception as exc:
            res_by_type[cf_type].append(False)
            pair_details.append({"pair_id": pid, "cf_type": cf_type, "passed": False, "error": str(exc)})
            continue

        ga, gb = gt_dynamic_objects_unquantized(ra)[0], gt_dynamic_objects_unquantized(rb)[0]
        gt_wa = NuxelWorld.from_nuxir((ra.get("nuxir_json") or ra["physir_json"]), fmt="json")
        gt_wb = NuxelWorld.from_nuxir((rb.get("nuxir_json") or rb["physir_json"]), fmt="json")
        gt_ba = next(b for b in gt_wa.bodies if b.regime != "fixed")
        gt_bb = next(b for b in gt_wb.bodies if b.regime != "fixed")
        gt_pa = next(p for p in gt_ba.nuxels if p.sign >= 0)
        gt_pb = next(p for p in gt_bb.nuxels if p.sign >= 0)

        da = [b for b in wa.bodies if b.regime != "fixed"]
        db = [b for b in wb.bodies if b.regime != "fixed"]
        fa = [b for b in wa.bodies if b.regime == "fixed"]
        fb = [b for b in wb.bodies if b.regime == "fixed"]
        if len(da) != 1 or len(db) != 1 or len(fa) != 1 or len(fb) != 1:
            res_by_type[cf_type].append(False)
            pair_details.append({"pair_id": pid, "cf_type": cf_type, "passed": False, "error": "body_count_mismatch"})
            continue

        ba, bb = da[0], db[0]
        pa = next((p for p in ba.nuxels if p.sign >= 0), ba.nuxels[0])
        pb = next((p for p in bb.nuxels if p.sign >= 0), bb.nuxels[0])
        gt_ta = next(b for b in gt_wa.bodies if b.regime == "fixed").nuxels[0]
        gt_tb = next(b for b in gt_wb.bodies if b.regime == "fixed").nuxels[0]
        ta, tb = fa[0].nuxels[0], fb[0].nuxels[0]

        # Strict full-gravity check (zero lateral gx/gy, accurate gz on both arms, cross-arm gz invariant unless cf_gravity_denom)
        ga_vec = np.asarray(wa.field.gravity_mps2, dtype=float)
        gb_vec = np.asarray(wb.field.gravity_mps2, dtype=float)
        grav_ok = bool(
            abs(ga_vec[0]) < 1e-4 and abs(ga_vec[1]) < 1e-4
            and abs(gb_vec[0]) < 1e-4 and abs(gb_vec[1]) < 1e-4
            and abs(float(ga_vec[2]) - gt_gz(ra)) < 0.30
            and abs(float(gb_vec[2]) - gt_gz(rb)) < 0.30
            and (cf_type == "cf_gravity_denom" or abs(float(ga_vec[2]) - float(gb_vec[2])) < 1e-4)
        )
        # Strict regime, topology, interactions, table position/extents/eps/pose, and cross-arm outer geometry invariance
        regime_topo_ok = bool(
            len(fa[0].nuxels) == 1 and len(fb[0].nuxels) == 1
            and len(wa.interactions) == len(gt_wa.interactions)
            and len(wb.interactions) == len(gt_wb.interactions)
            and len(wa.interactions) == len(wb.interactions)
            and ba.regime == gt_ba.regime and bb.regime == gt_bb.regime and ba.regime == bb.regime
            and [p.sign for p in ba.nuxels] == [p.sign for p in gt_ba.nuxels]
            and [p.sign for p in bb.nuxels] == [p.sign for p in gt_bb.nuxels]
        )
        abs_geom_ok = bool(
            regime_topo_ok
            and float(np.linalg.norm(pa.pos - ga["pos"])) < 0.005
            and float(np.linalg.norm(pb.pos - gb["pos"])) < 0.005
            and float(np.max(np.abs(pa.pos - pb.pos))) < 1e-4
            and float(np.linalg.norm(_world_oriented_extents(pa) - _world_oriented_extents(gt_pa))) < 0.005
            and float(np.linalg.norm(_world_oriented_extents(pb) - _world_oriented_extents(gt_pb))) < 0.005
            and float(np.max(np.abs(_world_oriented_extents(pa) - _world_oriented_extents(pb)))) < 1e-4
            and float(np.max(np.abs(pa.eps - pb.eps))) < 1e-3
            and abs(float(np.dot(pa.quat, pb.quat))) > 0.9999
            and float(np.linalg.norm(ta.pos - gt_ta.pos)) < 0.005
            and float(np.linalg.norm(tb.pos - gt_tb.pos)) < 0.005
            and float(np.max(np.abs(ta.pos - tb.pos))) < 1e-4
            and float(np.max(np.abs(ta.eps - gt_ta.eps))) < 1e-3
            and float(np.max(np.abs(tb.eps - gt_tb.eps))) < 1e-3
            and float(np.max(np.abs(ta.eps - tb.eps))) < 1e-3
            and abs(float(np.dot(ta.quat, tb.quat))) > 0.9999
            and float(np.linalg.norm(_world_oriented_extents(ta) - _world_oriented_extents(gt_ta))) < 0.008
            and float(np.linalg.norm(_world_oriented_extents(tb) - _world_oriented_extents(gt_tb))) < 0.008
            and float(np.max(np.abs(_world_oriented_extents(ta) - _world_oriented_extents(tb)))) < 1e-4
        )
        ma, mb = float(ba.total_mass_belief().mean), float(bb.total_mass_belief().mean)
        mua, mub = float(pa.belief.friction.mean), float(pb.belief.friction.mean)
        ka, kb = float(pa.belief.stiffness_npm.mean), float(pb.belief.stiffness_npm.mean)
        ya, yb = float(pa.belief.yield_force_n.mean), float(pb.belief.yield_force_n.mean)

        def _err_ok(val_a, val_b, gt_a, gt_b, tol=0.05) -> bool:
            return (abs(val_a - gt_a) / max(gt_a, 1e-6) < tol) and (abs(val_b - gt_b) / max(gt_b, 1e-6) < tol)

        def _inv_ok(val_a, val_b, gt_a, gt_b, abs_tol=1e-4, rel_tol=0.05) -> bool:
            """Non-intervened material parameter must match GT AND be strictly invariant across Arm A & B."""
            return _err_ok(val_a, val_b, gt_a, gt_b, rel_tol) and (abs(val_a - val_b) <= abs_tol)

        if cf_type == "cf_gravity_denom":
            gt_ratio = gb["mass"] / ga["mass"]
            pr_ratio = mb / max(ma, 1e-6)
            passed = bool(
                grav_ok and abs_geom_ok and mb > ma
                and _err_ok(ma, mb, ga["mass"], gb["mass"], 0.05)
                and abs(pr_ratio / gt_ratio - 1.0) < 0.08
                and _inv_ok(mua, mub, ga["friction"], gb["friction"], abs_tol=1e-4)
                and _inv_ok(ka, kb, ga["stiffness"], gb["stiffness"], abs_tol=0.5)
                and _inv_ok(ya, yb, ga["yield_f"], gb["yield_f"], abs_tol=1e-3)
            )
            pair_details.append({"pair_id": pid, "cf_type": cf_type, "passed": passed, "m_A": ma, "m_B": mb, "gt_m_A": ga["mass"], "gt_m_B": gb["mass"]})

        elif cf_type in ("cf_friction_num", "cf_friction_denom"):
            gt_ratio = gb["friction"] / ga["friction"]
            pr_ratio = mub / max(mua, 1e-6)
            passed = bool(
                grav_ok and abs_geom_ok and mub > mua
                and _err_ok(mua, mub, ga["friction"], gb["friction"], 0.05)
                and abs(pr_ratio / gt_ratio - 1.0) < 0.08
                and _inv_ok(ma, mb, ga["mass"], gb["mass"], abs_tol=1e-4)
                and _inv_ok(ka, kb, ga["stiffness"], gb["stiffness"], abs_tol=0.5)
                and _inv_ok(ya, yb, ga["yield_f"], gb["yield_f"], abs_tol=1e-3)
            )
            pair_details.append({"pair_id": pid, "cf_type": cf_type, "passed": passed, "mu_A": mua, "mu_B": mub, "gt_mu_A": ga["friction"], "gt_mu_B": gb["friction"]})

        elif cf_type in ("cf_stiffness_num", "cf_stiffness_denom"):
            gt_ratio = gb["stiffness"] / ga["stiffness"]
            pr_ratio = kb / max(ka, 1e-6)
            passed = bool(
                grav_ok and abs_geom_ok and kb > ka
                and _err_ok(ka, kb, ga["stiffness"], gb["stiffness"], 0.05)
                and abs(pr_ratio / gt_ratio - 1.0) < 0.08
                and _inv_ok(ma, mb, ga["mass"], gb["mass"], abs_tol=1e-4)
                and _inv_ok(mua, mub, ga["friction"], gb["friction"], abs_tol=1e-4)
                and _inv_ok(ya, yb, ga["yield_f"], gb["yield_f"], abs_tol=1e-3)
            )
            pair_details.append({"pair_id": pid, "cf_type": cf_type, "passed": passed, "k_A": ka, "k_B": kb, "gt_k_A": ga["stiffness"], "gt_k_B": gb["stiffness"]})

        else:  # cf_wall_only: exact Decimal 0.1-mm comparison eliminating binary float boundary artifacts!
            cav_a = [p for p in ba.nuxels if p.sign < 0]
            cav_b = [p for p in bb.nuxels if p.sign < 0]
            if len(cav_a) != 1 or len(cav_b) != 1:
                passed = False
                pair_details.append({"pair_id": pid, "cf_type": cf_type, "passed": False, "error": "missing_cavity"})
            else:
                ca, cb = cav_a[0], cav_b[0]
                gt_ca = next(p for p in gt_ba.nuxels if p.sign < 0)
                gt_cb = next(p for p in gt_bb.nuxels if p.sign < 0)
                def _d4(v: float) -> Decimal:
                    return Decimal(f"{float(v):.4f}")
                dw_d = _d4(gb["wall"]) - _d4(ga["wall"])
                hier_ok = (
                    ca.level == 1 and ca.parent_pid == "p0" and cb.level == 1 and cb.parent_pid == "p0"
                    and abs(ca.belief.mass_kg.mean) < 1e-9 and abs(cb.belief.mass_kg.mean) < 1e-9
                )
                def _d_l2_lt(v1, v2, lim_d: Decimal) -> bool:
                    sq = sum((_d4(a) - _d4(b)) ** 2 for a, b in zip(v1, v2))
                    return sq < (lim_d * lim_d)
                lim3 = Decimal("0.0030")
                abs_cav_ok = bool(
                    abs_geom_ok
                    and _d_l2_lt(ca.pos, ga["cav_pos"], lim3)
                    and _d_l2_lt(cb.pos, gb["cav_pos"], lim3)
                    and _d_l2_lt(_world_oriented_extents(ca), _world_oriented_extents(gt_ca), lim3)
                    and _d_l2_lt(_world_oriented_extents(cb), _world_oriented_extents(gt_cb), lim3)
                )
                dr_d = (Decimal("0.5") * (_d4(ca.size[0]) + _d4(ca.size[1]))) - (Decimal("0.5") * (_d4(cb.size[0]) + _d4(cb.size[1])))
                dh_d = _d4(ca.size[2]) - _d4(cb.size[2])
                dz_d = _d4(cb.pos[2]) - _d4(ca.pos[2])
                lim2 = Decimal("0.0020")
                shift_ok = (
                    abs(dr_d - dw_d) < lim2
                    and abs(dh_d - (Decimal("0.5") * dw_d)) < lim2
                    and abs(dz_d - dw_d) < lim2
                )
                mat_ok = (
                    _inv_ok(ma, mb, ga["mass"], gb["mass"], abs_tol=1e-4)
                    and _inv_ok(mua, mub, ga["friction"], gb["friction"], abs_tol=1e-4)
                    and _inv_ok(ka, kb, ga["stiffness"], gb["stiffness"], abs_tol=0.5)
                    and _inv_ok(ya, yb, ga["yield_f"], gb["yield_f"], abs_tol=1e-3)
                )
                passed = bool(grav_ok and hier_ok and abs_cav_ok and shift_ok and mat_ok)
                pair_details.append({
                    "pair_id": pid, "cf_type": cf_type, "passed": passed,
                    "dw_mm": float(dw_d * 1000), "dr_mm": float(dr_d * 1000),
                    "dh_mm": float(dh_d * 1000), "dz_mm": float(dz_d * 1000),
                })
        res_by_type[cf_type].append(passed)

    all_flags = [f for t in CF_TYPES for f in res_by_type[t]]
    denom_flags = res_by_type["cf_gravity_denom"] + res_by_type["cf_friction_denom"] + res_by_type["cf_stiffness_denom"]
    overall_ci = bootstrap_ci([100.0 * float(x) for x in all_flags])
    denom_ci = bootstrap_ci([100.0 * float(x) for x in denom_flags])
    return {
        "n_pairs": len(all_flags),
        "overall_cf_pass_pct": overall_ci["mean"],
        "overall_cf_ci95": [overall_ci["ci95_lo"], overall_ci["ci95_hi"]],
        "denom_only_cf_pass_pct": denom_ci["mean"],
        "denom_only_cf_ci95": [denom_ci["ci95_lo"], denom_ci["ci95_hi"]],
        "by_type_pct": {t: float(100.0 * np.mean(res_by_type[t])) if res_by_type[t] else 0.0 for t in CF_TYPES},
        "details": pair_details,
    }


def _build_cf_numerator_only_oracle(cf_records: list[dict]) -> list[dict]:
    """Diagnostic oracle that knows exact numerator & geometry but ignores denominator changes (fixed avg denominator)."""
    preds = []
    for r in cf_records:
        w = NuxelWorld.from_nuxir((r.get("nuxir_json") or r["physir_json"]), fmt="json")
        # For denominator-varying CF pairs, Arm A and Arm B share identical numerator -> predict same Arm-A value on both!
        if r["cf_type"] in ("cf_gravity_denom", "cf_friction_denom", "cf_stiffness_denom"):
            # Look up Arm A record for this pair
            arm_a = next(x for x in cf_records if x["cf_pair_id"] == r["cf_pair_id"] and x["cf_arm"] == "A")
            oa = arm_a["meta"]["objects"][0]
            for b in w.bodies:
                if b.regime != "fixed":
                    for p in b.nuxels:
                        if p.sign >= 0:
                            p.belief.mass_kg = GaussianParam(oa["mass"], 0.1 * oa["mass"])
                        p.belief.friction = GaussianParam(oa["friction"], 0.05 * oa["friction"])
                        p.belief.stiffness_npm = GaussianParam(oa["stiffness"], 0.05 * oa["stiffness"])
        preds.append({"id": r["id"], "archetype": r["archetype"], "prediction": encode_world_codec(w, "full_decimal", canonicalize=False)})
    return preds


def evaluate_all_codec_gt_references_v04(
    test_records: list[dict],
    cf_records: list[dict],
    verifier: MuJoCoVerifier,
    gt_rollout_cache: dict | None = None,
) -> dict:
    refs = {}
    orig_rows = []
    for r in test_records:
        w = NuxelWorld.from_nuxir((r.get("nuxir_json") or r["physir_json"]), fmt="json")
        ev = evaluate_world_against_gt(w, r, verifier=verifier, gt_rollout_cache=gt_rollout_cache)
        ev["id"] = r["id"]
        orig_rows.append(ev)
    refs["Original_GT"] = summarize_rows(orig_rows)

    cf_refs = {}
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
        if cf_records:
            cf_preds = [{"id": r["id"], "archetype": r["archetype"], "prediction": r["targets"][codec]} for r in cf_records]
            cf_refs[label] = evaluate_v04_counterfactual_pairs(cf_preds, codec=codec, cf_records=cf_records)
    return {"test_refs": refs, "cf_refs": cf_refs}


def _strip_seed_suffix(cname: str) -> tuple[str, int | None]:
    m = re.match(r"^(.+)_seed(\d+)$", cname)
    if m:
        return m.group(1), int(m.group(2))
    return cname, None


def plot_v04_figures_and_summary(out_dir: Path, report: dict) -> None:
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "figure.dpi": 140})

    agg = report["multi_seed_summary"]
    # Fig 10: 3-Seed Mean ± Std across ALL 4 Suites (SI, Easy, OOD-Hard, CF-48)
    primary = [
        ("Opaque10_Direct", "Opaque-10bit\n(Direct)"),
        ("FullDecimal_Direct", "Full-Decimal\n(Direct)"),
        ("CompactJSON_Direct", "Compact-JSON\n(Direct)"),
        ("FullDecimal_Calc", "Full-Decimal\n(<calc>)"),
    ]
    present = [(k, lbl) for k, lbl in primary if k in agg]
    if present:
        fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.3), constrained_layout=True)
        x = np.arange(len(present))
        w = 0.25
        for ax, split_key, title in (
            (axes[0], "test_si", "Bench 10-SI (3-Seed Mean ± SD)"),
            (axes[1], "test_derived_easy", "Bench 10-Easy (Unit Conv, 3-Seed)"),
            (axes[2], "test_derived_hard", "Bench 10-OOD-Hard (Unseen |g|,N,dx)"),
        ):
            m5 = [agg[k].get(split_key, {}).get("acc_material_5pct_mean", 0.0) for k, _ in present]
            m5_sd = [agg[k].get(split_key, {}).get("acc_material_5pct_std", 0.0) for k, _ in present]
            sdyn = [agg[k].get(split_key, {}).get("s_joint_dyn_mean", 0.0) for k, _ in present]
            sdyn_sd = [agg[k].get(split_key, {}).get("s_joint_dyn_std", 0.0) for k, _ in present]
            sfull = [agg[k].get(split_key, {}).get("s_joint_full_mean", 0.0) for k, _ in present]
            sfull_sd = [agg[k].get(split_key, {}).get("s_joint_full_std", 0.0) for k, _ in present]
            ax.bar(x - w, m5, w, yerr=m5_sd, capsize=3, label="Mat <5%", color="#0072B2")
            ax.bar(x, sdyn, w, yerr=sdyn_sd, capsize=3, label="S_joint_dyn", color="#56B4E9")
            ax.bar(x + w, sfull, w, yerr=sfull_sd, capsize=3, label="S_joint_full", color="#009E73")
            ax.set_ylim(0, 114)
            ax.set_xticks(x, [lbl for _, lbl in present], fontsize=8)
            ax.set_ylabel("Held-Out Test Rate (%)")
            ax.set_title(title)
            ax.legend(frameon=False, fontsize=7.5, loc="upper left")
        fig.savefig(out_dir / "fig10_v04_ood_3seed.png", dpi=300)
        plt.close(fig)

    # Fig 11: 48 Independent Counterfactuals + v0.3 OldCanon vs v0.4 NewCanon Head-to-Head
    cf_agg = report.get("multi_seed_cf", {})
    cf_present = [(k, lbl) for k, lbl in primary if k in cf_agg]
    if cf_present:
        fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.3), constrained_layout=True)
        xc = np.arange(len(cf_present))
        w2 = 0.25
        ov = [cf_agg[k]["overall_cf_mean"] for k, _ in cf_present]
        ov_sd = [cf_agg[k]["overall_cf_std"] for k, _ in cf_present]
        dn = [cf_agg[k]["denom_only_cf_mean"] for k, _ in cf_present]
        dn_sd = [cf_agg[k]["denom_only_cf_std"] for k, _ in cf_present]
        wl = [cf_agg[k]["by_type_mean"]["cf_wall_only"] for k, _ in cf_present]
        axes[0].bar(xc - w2, dn, w2, yerr=dn_sd, capsize=3, label="Fixed-Num / Denom-Swap (24p)", color="#0072B2")
        axes[0].bar(xc, wl, w2, label="CSG Wall-Only (8p)", color="#CC79A7")
        axes[0].bar(xc + w2, ov, w2, yerr=ov_sd, capsize=3, label="Overall CF-48 (48p)", color="#009E73")
        oracle_diag = report.get("cf_diagnostic_baselines", {}).get("CF_Numerator_Only_Oracle")
        if oracle_diag is not None:
            o_pct = float(oracle_diag["overall_cf_pass_pct"])
            o_den = float(oracle_diag["denom_only_cf_pass_pct"])
            axes[0].axhline(
                o_pct, color="#666666", linestyle="--", linewidth=1.1,
                label=f"Constructed Numerator-Only Control ({o_pct:.1f}% overall / {o_den:.1f}% denom)",
            )
        axes[0].set_ylim(0, 122)
        axes[0].set_xticks(xc, [lbl for _, lbl in cf_present], fontsize=8)
        axes[0].set_ylabel("CF Pair Pass Rate (%)")
        axes[0].set_title("48 Independent 1-Factor Counterfactuals (3-Seed)")
        axes[0].legend(frameon=False, fontsize=7.5, loc="upper left")

        old_k, new_k = "FullDecimal_OldCanon_N400_S100", "FullDecimal_NewCanon_N400_S100"
        if old_k in agg and new_k in agg:
            per_cond = report.get("per_condition", {})
            def _seed_sd(base_k: str, raw_key: str) -> float:
                vals = [
                    v["splits"]["test_si"][raw_key]
                    for ck, v in per_cond.items()
                    if (v.get("base_condition") == base_k or ck.startswith(f"{base_k}_seed"))
                    and "test_si" in v.get("splits", {})
                ]
                return float(np.std(vals, ddof=0)) if vals else 0.0
            metrics = [
                ("Table Geom", "table_geom_mean", "table_geom_acc_pct"),
                ("CSG+SDF", "csg_mean", "csg_geometry_acc_pct"),
                ("S_joint_dyn", "s_joint_dyn_mean", "s_joint_dyn_pct"),
                ("S_joint_full", "s_joint_full_mean", "s_joint_full_pct"),
            ]
            xa = np.arange(len(metrics))
            old_vals = [agg[old_k]["test_si"][mk] for _, mk, _ in metrics]
            old_sds = [_seed_sd(old_k, rk) for _, _, rk in metrics]
            new_vals = [agg[new_k]["test_si"][mk] for _, mk, _ in metrics]
            new_sds = [_seed_sd(new_k, rk) for _, _, rk in metrics]
            axes[1].bar(xa - 0.18, old_vals, 0.36, yerr=old_sds, capsize=3, label="v0.3 Size-Sorted Canon (3-Seed)", color="#D55E00")
            axes[1].bar(xa + 0.18, new_vals, 0.36, yerr=new_sds, capsize=3, label="v0.4 Closest-Identity Canon (3-Seed)", color="#009E73")
            axes[1].set_ylim(0, 122)
            axes[1].set_xticks(xa, [lbl for lbl, _, _ in metrics], fontsize=8.5)
            axes[1].set_ylabel("Held-Out SI Test Rate (%)")
            axes[1].set_title("v0.3 Size-Sorted vs. v0.4 Closest-Identity (N=400, S=100)")
            axes[1].legend(frameon=False, fontsize=8, loc="upper left")
        fig.savefig(out_dir / "fig11_v04_cf48_and_canon.png", dpi=300)
        plt.close(fig)

    # Write Markdown summary
    mj_ver = report.get("mujoco_version", "unknown")
    lines = [
        "# Nuxel v0.4 (Bench 10) Verified 3-Seed Summary",
        "",
        f"- **Runtime Physics Engine**: MuJoCo `{mj_ver}` (no fallback; `gt_controlled_rollout_ok` measures GT behavioral rollout equivalence).",
        "- **CSG Cavity Metric**: `CSG Hollow-24 (%)` reports 216-point (`6³`) inside/outside SDF sign agreement on the `N=24` hollow worlds only (`CSG All` mixes 24 hollow + 24 solid worlds).",
        "",
    ]
    lines += [
        "## 1. Codec GT References (OOD Test N=48 & CF-48)",
        "",
        "| Reference | Grammar (%) | CSG All (%) | CSG Hollow-24 (%) | Mat <5% (%) | GT-Rollout (%) | S_joint_dyn (%) | S_joint_full (%) | CF-48 (%) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, v in report["codec_gt_references"]["test_refs"].items():
        cf_v = report["codec_gt_references"]["cf_refs"].get(k, {}).get("overall_cf_pass_pct")
        cf_s = "-" if cf_v is None else f"{cf_v:.1f}"
        hol_v = v.get("csg_hollow_subset_acc_pct")
        hol_s = "-" if hol_v is None else f"{hol_v:.1f}"
        lines.append(
            f"| {k} | {v['grammar_valid_pct']:.1f} | {v['csg_geometry_acc_pct']:.1f} | {hol_s} | {v['acc_material_5pct']:.1f} | "
            f"{v['gt_controlled_rollout_pct']:.1f} | {v['s_joint_dyn_pct']:.1f} | **{v['s_joint_full_pct']:.1f}** | {cf_s} |"
        )

    for split_key, title in (
        ("test_si", "## 2. Bench 10-SI (3-Seed Mean ± SD, N=48)"),
        ("test_derived_easy", "## 3. Bench 10-Easy Unit Conversion (3-Seed Mean ± SD, N=48)"),
        ("test_derived_hard", "## 4. Bench 10-OOD-Hard Unseen Gravity/Load Physics (3-Seed Mean ± SD, N=48)"),
    ):
        lines += [
            "", title, "",
            "| Condition | Seeds | Grammar (%) | Table Geom (%) | CSG Hollow-24 (%) | Mat 1% / 3% / 5% (%) | Band Hit (%) | Seen Snap (%) | S_joint_dyn (%) | S_joint_full (%) | Interp / Extrap Full (%) | Per-Seed Full (%) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
        for base_name, splits in agg.items():
            if split_key not in splits:
                continue
            r = splits[split_key]
            ie = f"{r['interp_full_mean']:.1f} / {r['extrap_full_mean']:.1f}" if r.get("interp_full_mean") is not None else "-"
            ps = ", ".join(f"{v:.1f}" for v in r["per_seed_s_joint_full"])
            m_str = f"{r['acc_material_1pct_mean']:.1f} / {r['acc_material_3pct_mean']:.1f} / {r['acc_material_5pct_mean']:.1f}"
            hol_m = r.get("csg_hollow_mean")
            hol_s = "-" if hol_m is None else f"{hol_m:.1f}"
            lines.append(
                f"| {base_name} | {r['n_seeds']} | {r['grammar_mean']:.1f} | {r['table_geom_mean']:.1f} | {hol_s} | "
                f"{m_str} | {r['band_hit_mean']:.1f} | {r['seen_snap_mean']:.1f} | "
                f"{r['s_joint_dyn_mean']:.1f} ± {r['s_joint_dyn_std']:.1f} | **{r['s_joint_full_mean']:.1f} ± {r['s_joint_full_std']:.1f}** | {ie} | [{ps}] |"
            )

    if cf_agg:
        lines += [
            "", "## 5. 48 Independent 1-Factor Counterfactual Pairs (3-Seed Mean ± SD)", "",
            "| Condition | Seeds | Grav-Denom | Fric-Num | Fric-Denom | Stiff-Num | Stiff-Denom | Wall-Only | Denom-24 (%) | Overall CF-48 (%) | Per-Seed CF-48 (%) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
        for base_name, r in cf_agg.items():
            bt = r["by_type_mean"]
            ps = ", ".join(f"{v:.1f}" for v in r["per_seed_overall"])
            lines.append(
                f"| {base_name} | {r['n_seeds']} | {bt['cf_gravity_denom']:.1f} | {bt['cf_friction_num']:.1f} | "
                f"{bt['cf_friction_denom']:.1f} | {bt['cf_stiffness_num']:.1f} | {bt['cf_stiffness_denom']:.1f} | "
                f"{bt['cf_wall_only']:.1f} | {r['denom_only_cf_mean']:.1f} ± {r['denom_only_cf_std']:.1f} | "
                f"**{r['overall_cf_mean']:.1f} ± {r['overall_cf_std']:.1f}** | [{ps}] |"
            )
    if report.get("cf_diagnostic_baselines"):
        for bname, bv in report["cf_diagnostic_baselines"].items():
            bt = bv["by_type_pct"]
            lines.append(
                f"| {bname} | - | {bt['cf_gravity_denom']:.1f} | {bt['cf_friction_num']:.1f} | "
                f"{bt['cf_friction_denom']:.1f} | {bt['cf_stiffness_num']:.1f} | {bt['cf_stiffness_denom']:.1f} | "
                f"{bt['cf_wall_only']:.1f} | {bv['denom_only_cf_pass_pct']:.1f} | **{bv['overall_cf_pass_pct']:.1f}** | - |"
            )

    if report.get("clustered_paired_diff_ci95"):
        lines += [
            "", "## 6. World-Clustered / Pair-Clustered Paired-Difference Bootstrap 95% CIs (B=1000, Conditional on 3 Training Seeds)", "",
            "| Comparison | Clusters | Seeds | Diff (pp) | Paired 95% CI | 95% CI Excludes Zero |",
            "|---|---:|---:|---:|---:|---|",
        ]
        for label, d in report["clustered_paired_diff_ci95"].items():
            excl = d.get("ci95_excludes_zero", d.get("significant_95", False))
            lines.append(
                f"| {label} | {d['n_clusters']} | {d['n_seeds']} | {d['diff_pp']:+.1f} | [{d['ci95_lo']:+.1f}, {d['ci95_hi']:+.1f}] | {excl} |"
            )

    (out_dir / "summary_v04.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="results_v04")
    parser.add_argument("--test-jsonl", required=True)
    parser.add_argument("--cf-jsonl", required=True)
    parser.add_argument("--preds-json", required=True, help="Comma-separated prediction shard JSON paths")
    parser.add_argument("--allow-no-mujoco", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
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
        for ck, cv in part.get("conditions", {}).items():
            if ck in merged_conds:
                raise ValueError(f"Duplicate condition key {ck!r} across prediction shards (seed collision prevented!)")
            merged_conds[ck] = cv

    try:
        import mujoco as _mj
        mj_version = getattr(_mj, "__version__", "unknown")
        verifier = MuJoCoVerifier()
    except ImportError as exc:
        if not args.allow_no_mujoco:
            raise ImportError("MuJoCo is required for Bench 10 evaluation.") from exc
        mj_version = "unavailable"
        verifier = None
    print(f"Runtime MuJoCo version: {mj_version}", flush=True)

    gt_cache: dict = {}
    print("Evaluating v0.4 Codec GT References (OOD Test-48 + CF-48)...", flush=True)
    codec_gt_refs = evaluate_all_codec_gt_references_v04(test_records, cf_records, verifier=verifier, gt_rollout_cache=gt_cache)

    per_cond_results = {}
    per_cond_cf = {}
    all_details = {}
    grouped_details: dict[str, dict[str, list[tuple[int, list[dict]]]]] = {}
    grouped_summaries: dict[str, dict[str, list[tuple[int, dict]]]] = {}
    grouped_cf: dict[str, list[tuple[int, dict]]] = {}

    for cname, cdata in sorted(merged_conds.items()):
        codec = cdata["codec"]
        expect_calc = bool(cdata.get("expect_calc", False))
        tinfo = cdata.get("train_info", {})
        base_name, seed_num = _strip_seed_suffix(cname)
        seed_val = seed_num if seed_num is not None else 0
        eval_splits = cdata.get("eval_splits", {})
        print(f"Evaluating {cname} (codec={codec}, calc={expect_calc}, splits={list(eval_splits.keys())})...", flush=True)

        per_cond_results[cname] = {"codec": codec, "seed": seed_val, "train_info": tinfo, "splits": {}}
        for split_name, sdata in eval_splits.items():
            preds = sdata["predictions"]
            if split_name == "cf_derived_hard":
                cf_ev = evaluate_v04_counterfactual_pairs(preds, codec=codec, cf_records=cf_records, expect_calc=expect_calc)
                cf_ev["truncation_count"] = sdata.get("truncation_count", 0)
                per_cond_cf[cname] = cf_ev
                grouped_cf.setdefault(base_name, []).append((seed_val, cf_ev))
                continue
            rows = []
            for p in preds:
                ev = evaluate_prediction_str(
                    p["prediction"], codec=codec, gt_record=test_map[p["id"]],
                    verifier=verifier, gt_rollout_cache=gt_cache, expect_calc=expect_calc,
                )
                ev["id"] = p["id"]
                ev["archetype"] = p["archetype"]
                rows.append(ev)
            summ = summarize_rows(rows, train_info=tinfo)
            summ["truncation_count"] = sdata.get("truncation_count", 0)
            summ["mean_gen_tokens"] = sdata.get("mean_gen_tokens")
            per_cond_results[cname]["splits"][split_name] = summ
            all_details[f"{cname}::{split_name}"] = rows
            grouped_details.setdefault(base_name, {}).setdefault(split_name, []).append((seed_val, rows))
            grouped_summaries.setdefault(base_name, {}).setdefault(split_name, []).append((seed_val, summ))

    # Multi-seed summary aggregation (preserving exact per-seed values + mean ± std)
    multi_seed_summary = {}
    for base_name, sp_map in grouped_summaries.items():
        multi_seed_summary[base_name] = {}
        for sp, seed_list in sp_map.items():
            seed_list.sort(key=lambda x: x[0])
            summs = [s for _, s in seed_list]
            def _ms(k: str) -> tuple[float, float]:
                vals = [s[k] for s in summs if s.get(k) is not None]
                return (float(np.mean(vals)), float(np.std(vals, ddof=0))) if vals else (0.0, 0.0)
            multi_seed_summary[base_name][sp] = {
                "n_seeds": len(summs),
                "seeds": [sd for sd, _ in seed_list],
                "grammar_mean": _ms("grammar_valid_pct")[0],
                "table_geom_mean": _ms("table_geom_acc_pct")[0],
                "csg_mean": _ms("csg_geometry_acc_pct")[0],
                "csg_hollow_mean": _ms("csg_hollow_subset_acc_pct")[0],
                "acc_material_1pct_mean": _ms("acc_material_1pct")[0],
                "acc_material_3pct_mean": _ms("acc_material_3pct")[0],
                "acc_material_5pct_mean": _ms("acc_material_5pct")[0],
                "acc_material_5pct_std": _ms("acc_material_5pct")[1],
                "band_hit_mean": _ms("heldout_band_hit_pct")[0],
                "seen_snap_mean": _ms("seen_snap_rate_pct")[0],
                "s_joint_dyn_mean": _ms("s_joint_dyn_pct")[0],
                "s_joint_dyn_std": _ms("s_joint_dyn_pct")[1],
                "s_joint_full_mean": _ms("s_joint_full_pct")[0],
                "s_joint_full_std": _ms("s_joint_full_pct")[1],
                "interp_full_mean": _ms("s_joint_full_interp_pct")[0],
                "extrap_full_mean": _ms("s_joint_full_extrap_pct")[0],
                "per_seed_s_joint_full": [s["s_joint_full_pct"] for s in summs],
                "per_seed_s_joint_dyn": [s["s_joint_dyn_pct"] for s in summs],
            }

    multi_seed_cf = {}
    for base_name, seed_list in grouped_cf.items():
        seed_list.sort(key=lambda x: x[0])
        evs = [e for _, e in seed_list]
        ov = [e["overall_cf_pass_pct"] for e in evs]
        dn = [e["denom_only_cf_pass_pct"] for e in evs]
        multi_seed_cf[base_name] = {
            "n_seeds": len(evs),
            "seeds": [sd for sd, _ in seed_list],
            "overall_cf_mean": float(np.mean(ov)),
            "overall_cf_std": float(np.std(ov, ddof=0)),
            "denom_only_cf_mean": float(np.mean(dn)),
            "denom_only_cf_std": float(np.std(dn, ddof=0)),
            "by_type_mean": {t: float(np.mean([e["by_type_pct"][t] for e in evs])) for t in CF_TYPES},
            "per_seed_overall": ov,
        }

    # Diagnostic numerator-only oracle baseline on CF-48
    cf_diag_baselines = {}
    if cf_records:
        num_only_preds = _build_cf_numerator_only_oracle(cf_records)
        cf_diag_baselines["CF_Numerator_Only_Oracle"] = evaluate_v04_counterfactual_pairs(
            num_only_preds, codec="full_decimal", cf_records=cf_records,
        )

    # World-clustered & pair-clustered paired-difference bootstrap 95% CIs across aligned seeds
    clustered_diffs = {}
    diff_specs = [
        ("FullDecimal_Direct - Opaque10_Direct (OOD-Hard, S_joint_full)", "FullDecimal_Direct", "Opaque10_Direct", "test_derived_hard", "s_joint_full"),
        ("FullDecimal_Direct - CompactJSON_Direct (OOD-Hard, S_joint_full)", "FullDecimal_Direct", "CompactJSON_Direct", "test_derived_hard", "s_joint_full"),
        ("FullDecimal_Calc - FullDecimal_Direct (OOD-Hard, S_joint_full)", "FullDecimal_Calc", "FullDecimal_Direct", "test_derived_hard", "s_joint_full"),
        ("FullDecimal_Direct - Opaque10_Direct (SI, S_joint_full)", "FullDecimal_Direct", "Opaque10_Direct", "test_si", "s_joint_full"),
        ("NewCanon - OldCanon (N400 S100 SI, S_joint_full)", "FullDecimal_NewCanon_N400_S100", "FullDecimal_OldCanon_N400_S100", "test_si", "s_joint_full"),
        ("NewCanon - OldCanon (N400 S100 SI, S_joint_dyn)", "FullDecimal_NewCanon_N400_S100", "FullDecimal_OldCanon_N400_S100", "test_si", "s_joint_dyn"),
    ]
    for label, ba, bb, sp, mkey in diff_specs:
        if ba in grouped_details and bb in grouped_details and sp in grouped_details[ba] and sp in grouped_details[bb]:
            da = dict(grouped_details[ba][sp])
            db = dict(grouped_details[bb][sp])
            if set(da.keys()) != set(db.keys()) or len(da) == 0:
                raise ValueError(f"Mismatched seed sets for {label}: {sorted(da.keys())} vs {sorted(db.keys())}")
            common_seeds = sorted(da.keys())
            clustered_diffs[label] = clustered_paired_diff_ci(
                [da[s] for s in common_seeds], [db[s] for s in common_seeds], metric_key=mkey, id_key="id",
            )

    for label, ba, bb in (
        ("FullDecimal_Direct - Opaque10_Direct (CF-48)", "FullDecimal_Direct", "Opaque10_Direct"),
        ("FullDecimal_Calc - FullDecimal_Direct (CF-48)", "FullDecimal_Calc", "FullDecimal_Direct"),
        ("FullDecimal_Direct - CompactJSON_Direct (CF-48)", "FullDecimal_Direct", "CompactJSON_Direct"),
    ):
        if ba in grouped_cf and bb in grouped_cf:
            da = dict(grouped_cf[ba])
            db = dict(grouped_cf[bb])
            if set(da.keys()) != set(db.keys()) or len(da) == 0:
                raise ValueError(f"Mismatched seed sets for {label}: {sorted(da.keys())} vs {sorted(db.keys())}")
            common_seeds = sorted(da.keys())
            clustered_diffs[label] = clustered_paired_diff_ci(
                [da[s]["details"] for s in common_seeds],
                [db[s]["details"] for s in common_seeds],
                metric_key="passed",
                id_key="pair_id",
            )

    report = {
        "benchmark": "bench10_v04_ood_3seed",
        "mujoco_version": mj_version,
        "model_path": model_path,
        "n_test": len(test_records),
        "n_cf_pairs": len(cf_records) // 2,
        "codec_gt_references": codec_gt_refs,
        "multi_seed_summary": multi_seed_summary,
        "multi_seed_cf": multi_seed_cf,
        "cf_diagnostic_baselines": cf_diag_baselines,
        "clustered_paired_diff_ci95": clustered_diffs,
        "per_condition": per_cond_results,
        "per_condition_cf": per_cond_cf,
        "details": all_details,
    }
    (out_dir / "bench10_v04_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    plot_v04_figures_and_summary(out_dir, report)
    print(f"Saved Bench 10 v0.4 3-seed results and summary to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
