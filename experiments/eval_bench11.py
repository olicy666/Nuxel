"""Bench 11 (v0.5) Evaluator: Noisy / Non-Divisible / Variable-Precision Arithmetic Stress Suites & CF-40.

Implements:
- Composite MuJoCo GT rollout cache key `(suite, world_id, gt_hash, gravity, probe_cfg, mj_version)` (P1-7).
- Three-error decomposition: `E_arithmetic` (vs exact observed quotient q*), `E_physical` (vs clean GT),
  `E_quant` (codec quantization error), plus `Codec-Optimal Exact` (P1-1).
- `<calc>` operand-copy accuracy, internal equation accuracy, and `<calc>`-to-`<W>` write consistency (P1-3).
- Strict H1/H2 CF-40 evaluator with randomized A/B display order support + `CF_Numerator_Only_Oracle`.
- Type-safe world-clustered / pair-clustered paired-difference bootstrap (`B=10,000`, exact `{42, 123, 2026}` seed guard)
  supporting both binary rates and continuous float errors (P1-6).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linear_sum_assignment

from experiments.eval_bench10 import (
    _strip_seed_suffix,
    _world_oriented_extents,
    evaluate_prediction_str,
    gt_dynamic_objects_unquantized,
    gt_gz,
)
from physel3d.bridges.mujoco_bridge import MuJoCoVerifier
from physel3d.factory import strip_calc_prefix
from physel3d.primitives import GaussianParam
from physel3d.tokenizer import decode_world_codec, encode_world_codec
from physel3d.world import PhyselWorld


REQUIRED_SEEDS = (42, 123, 2026)
CF40_TYPES = ("cf_grav_noisy_denom", "cf_fric_noisy_denom", "cf_stiff_wide_denom", "cf_stiff_wide_num")
BENCH11_SUITES = ("clean4_elastic", "round2", "round2_pad4", "noisy15", "unseen_dx_clean4", "unseen_irreg_dx")


def _load_jsonl(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def type_safe_clustered_paired_diff_ci(
    seed_rows_a: dict[int, list[dict]],
    seed_rows_b: dict[int, list[dict]],
    metric_key: str,
    metric_kind: str = "binary",  # "binary" | "float" | "median"
    id_key: str = "id",
    expected_seeds: tuple[int, ...] = REQUIRED_SEEDS,
    n_boot: int = 10000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Type-safe clustered paired-difference bootstrap CI conditional on exact training seed set (Astra P1-6)."""
    sa, sb = tuple(sorted(seed_rows_a.keys())), tuple(sorted(seed_rows_b.keys()))
    if sa != sb or len(sa) == 0:
        raise ValueError(f"Mismatched seeds: {sa} vs {sb}")
    if expected_seeds is not None and sa != tuple(sorted(expected_seeds)):
        raise ValueError(f"Seed set {sa} does not match required {tuple(sorted(expected_seeds))}")

    per_seed_maps = []
    common_ids = None
    for sd in sa:
        ra, rb = seed_rows_a[sd], seed_rows_b[sd]
        ma, mb = {}, {}
        for r in ra:
            cid = r[id_key]
            if cid in ma:
                raise ValueError(f"Duplicate cluster ID {cid!r} in A seed {sd}")
            val = r.get(metric_key)
            if metric_kind == "binary":
                ma[cid] = 100.0 * float(bool(val))
            else:
                ma[cid] = None if val is None else float(val)
        for r in rb:
            cid = r[id_key]
            if cid in mb:
                raise ValueError(f"Duplicate cluster ID {cid!r} in B seed {sd}")
            val = r.get(metric_key)
            if metric_kind == "binary":
                mb[cid] = 100.0 * float(bool(val))
            else:
                mb[cid] = None if val is None else float(val)
        if set(ma.keys()) != set(mb.keys()) or len(ma) == 0:
            raise ValueError(f"Mismatched cluster IDs on seed {sd}: {len(ma)} vs {len(mb)}")
        ids = set(ma.keys())
        if common_ids is not None and ids != common_ids:
            raise ValueError(f"Inconsistent cluster IDs across seeds at seed {sd}")
        common_ids = ids
        per_seed_maps.append((ma, mb))

    sorted_ids = sorted(common_ids or ())
    rng = np.random.default_rng(seed)

    if metric_kind in ("binary", "float"):
        valid_diffs = []
        for cid in sorted_ids:
            ds = [ma[cid] - mb[cid] for ma, mb in per_seed_maps if ma[cid] is not None and mb[cid] is not None]
            if ds:
                valid_diffs.append(float(np.mean(ds)))
        arr = np.asarray(valid_diffs, dtype=float)
        if len(arr) == 0:
            return {"n_clusters": 0, "n_seeds": len(sa), "diff": None, "ci95_lo": None, "ci95_hi": None, "ci95_excludes_zero": False}
        idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
        boots = np.mean(arr[idx], axis=1)
        lo, hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
        return {
            "n_clusters": len(arr),
            "n_seeds": len(sa),
            "diff": float(np.mean(arr)),
            "ci95_lo": lo,
            "ci95_hi": hi,
            "ci95_excludes_zero": bool(lo > 0.0 or hi < 0.0),
        }
    elif metric_kind == "median":
        # Recompute difference of medians inside each bootstrap resample!
        va_list, vb_list = [], []
        for cid in sorted_ids:
            a_vals = [ma[cid] for ma, _ in per_seed_maps if ma[cid] is not None]
            b_vals = [mb[cid] for _, mb in per_seed_maps if mb[cid] is not None]
            if a_vals and b_vals:
                va_list.append(float(np.mean(a_vals)))
                vb_list.append(float(np.mean(b_vals)))
        va, vb = np.asarray(va_list, dtype=float), np.asarray(vb_list, dtype=float)
        if len(va) == 0:
            return {"n_clusters": 0, "n_seeds": len(sa), "diff": None, "ci95_lo": None, "ci95_hi": None, "ci95_excludes_zero": False}
        idx = rng.integers(0, len(va), size=(n_boot, len(va)))
        boots = np.median(va[idx], axis=1) - np.median(vb[idx], axis=1)
        lo, hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
        return {
            "n_clusters": len(va),
            "n_seeds": len(sa),
            "diff": float(np.median(va) - np.median(vb)),
            "ci95_lo": lo,
            "ci95_hi": hi,
            "ci95_excludes_zero": bool(lo > 0.0 or hi < 0.0),
        }
    else:
        raise ValueError(f"Unsupported metric_kind: {metric_kind!r}")


def _audit_calc_block_v05(calc_block: str | None, pred_world: PhyselWorld, gt_record: dict) -> dict[str, Any]:
    """Audit <calc> operand copy accuracy, internal arithmetic accuracy, and write consistency (P1-3)."""
    if not calc_block:
        return {"calc_present": False}
    oqs = gt_record.get("obs_quotients", [])
    by_bid = {o["body_id"]: o for o in oqs}
    pred_dyn = {b.id: b for b in pred_world.bodies if b.regime != "fixed"}

    eq_total = eq_correct = 0
    op_total = op_exact = 0
    write_total = write_consistent = 0

    pat = re.compile(
        r"^(b\d+):\s*m=([0-9.]+)/([0-9.]+)=([0-9.]+)\s+mu=([0-9.]+)/([0-9.]+)=([0-9.]+)\s+k=([0-9.]+)/([0-9.]+)=([0-9.]+)\s+Fy=([0-9.]+)/1000=([0-9.]+)$"
    )
    for ln in calc_block.splitlines():
        m = pat.match(ln.strip())
        if not m:
            continue
        bid = m.group(1)
        w_n, g_d, m_r = m.group(2), m.group(3), float(m.group(4))
        fb_n, n_d, mu_r = m.group(5), m.group(6), float(m.group(7))
        fc_n, dx_d, k_r = m.group(8), m.group(9), float(m.group(10))
        ymn_n, y_r = m.group(11), float(m.group(12))

        # 1. Internal equation correctness (does RHS equal rounded LHS/denom?)
        eq_total += 3
        if abs(m_r - round(float(w_n) / max(float(g_d), 1e-9), 2)) <= 0.0101:
            eq_correct += 1
        if abs(mu_r - round(float(fb_n) / max(float(n_d), 1e-9), 2)) <= 0.0101:
            eq_correct += 1
        if abs(k_r - round(float(fc_n) / max(float(dx_d), 1e-9))) <= 1.01:
            eq_correct += 1

        # 2. Operand copy accuracy vs prompt observed strings
        if bid in by_bid:
            oq = by_bid[bid]
            op_total += 3
            if w_n == oq["w_str"] and abs(float(g_d) - oq["g_mag"]) < 1e-6:
                op_exact += 1
            if fb_n == oq["fb_str"] and abs(float(n_d) - oq["probe_normal_n"]) < 1e-6:
                op_exact += 1
            if fc_n == oq["fc_str"] and abs(float(dx_d) - oq["probe_dx_mm"] / 1000.0) < 1e-6:
                op_exact += 1

        # 3. Write consistency (<calc> RHS vs <W> decoded body!)
        if bid in pred_dyn:
            b = pred_dyn[bid]
            p0 = next(p for p in b.physels if p.sign >= 0)
            write_total += 4
            if abs(float(b.total_mass_belief().mean) - m_r) <= 1e-3:
                write_consistent += 1
            if abs(float(p0.belief.friction.mean) - mu_r) <= 1e-3:
                write_consistent += 1
            if abs(float(p0.belief.stiffness_npm.mean) - k_r) <= 1.0:
                write_consistent += 1
            if abs(float(p0.belief.yield_force_n.mean) - y_r) <= 0.06:
                write_consistent += 1

    return {
        "calc_present": True,
        "eq_total": eq_total,
        "eq_correct": eq_correct,
        "op_total": op_total,
        "op_exact": op_exact,
        "write_total": write_total,
        "write_consistent": write_consistent,
    }


def evaluate_bench11_suite(
    preds: list[dict],
    records: list[dict],
    codec: str,
    suite_name: str,
    verifier: MuJoCoVerifier | None,
    expect_calc: bool = False,
    gt_rollout_cache: dict | None = None,
    mj_version: str = "4.1.0",
) -> dict[str, Any]:
    """Evaluate one Bench 11 stress suite with composite MuJoCo GT cache key & 3-error decomposition."""
    rec_map = {r["id"]: r for r in records}
    if gt_rollout_cache is None:
        gt_rollout_cache = {}
    rows = []
    calc_totals = {"eq_total": 0, "eq_correct": 0, "op_total": 0, "op_exact": 0, "write_total": 0, "write_consistent": 0}

    for p in preds:
        r = rec_map[p["id"]]
        # Composite GT rollout cache key (P1-7) — prevents changed-gravity suites from reading stale clean rollouts!
        probe_sig = tuple((o["probe_normal_n"], o["probe_dx_mm"]) for o in r["meta"]["objects"])
        cache_key = f"{suite_name}|{r['id']}|{r['world_hash']}|{r['meta']['gravity_z']}|{probe_sig}|{mj_version}"
        r_for_eval = dict(r)
        r_for_eval["id"] = cache_key

        ev = evaluate_prediction_str(
            p["prediction"], codec=codec, gt_record=r_for_eval,
            verifier=verifier, gt_rollout_cache=gt_rollout_cache, expect_calc=expect_calc,
        )
        ev["id"] = p["id"]
        ev["suite"] = suite_name

        # Three-error decomposition (P1-1): E_arithmetic vs exact q*, E_physical vs clean GT, E_quant, Codec-Optimal Exact
        e_arith_vals, e_phys_vals, e_quant_vals = [], [], []
        codec_opt_all = True
        if ev["grammar_valid"]:
            raw_s = p["prediction"]
            calc_blk = None
            if expect_calc:
                calc_blk, raw_s = strip_calc_prefix(raw_s, strict=True)
            pw = decode_world_codec(raw_s, codec=codec, strict=True)
            if expect_calc:
                ca = _audit_calc_block_v05(calc_blk, pw, r)
                for ck in calc_totals:
                    calc_totals[ck] += ca.get(ck, 0)
            dyn = [b for b in pw.bodies if b.regime != "fixed"]
            oqs = r.get("obs_quotients", [])
            gt_objs = gt_dynamic_objects_unquantized(r)
            if len(dyn) == len(oqs) and len(oqs) > 0:
                cost = np.zeros((len(oqs), len(dyn)))
                for i, oq in enumerate(oqs):
                    go = gt_objs[oq["obj_idx"]]
                    for j, b in enumerate(dyn):
                        cost[i, j] = float(np.linalg.norm(b.com_world() - go["pos"]))
                ri, ci = linear_sum_assignment(cost)
                for i, j in zip(ri, ci):
                    oq = oqs[i]
                    go = gt_objs[oq["obj_idx"]]
                    b = dyn[j]
                    p0 = next(x for x in b.physels if x.sign >= 0)
                    pm, pmu, pk = float(b.total_mass_belief().mean), float(p0.belief.friction.mean), float(p0.belief.stiffness_npm.mean)
                    for pval, qstar, qgt, qq, tol_opt in (
                        (pm, oq["m_star"], go["mass"], oq["m_q"], 0.0051),
                        (pmu, oq["mu_star"], go["friction"], oq["mu_q"], 0.0051),
                        (pk, oq["k_star"], go["stiffness"], oq["k_q"], 0.51),
                    ):
                        e_arith_vals.append(100.0 * abs(pval - qstar) / max(qstar, 1e-9))
                        e_phys_vals.append(100.0 * abs(pval - qgt) / max(qgt, 1e-9))
                        e_quant_vals.append(100.0 * abs(qq - qstar) / max(qstar, 1e-9))
                        if abs(pval - qq) > tol_opt:
                            codec_opt_all = False
            else:
                codec_opt_all = False
        else:
            codec_opt_all = False

        ev["e_arithmetic_pct"] = float(np.mean(e_arith_vals)) if e_arith_vals else None
        ev["e_physical_pct"] = float(np.mean(e_phys_vals)) if e_phys_vals else None
        ev["e_quant_pct"] = float(np.mean(e_quant_vals)) if e_quant_vals else None
        ev["div_err_2pct"] = bool(e_arith_vals and max(e_arith_vals) < 2.0)
        ev["div_err_5pct"] = bool(e_arith_vals and max(e_arith_vals) < 5.0)
        ev["codec_optimal_exact"] = bool(ev["grammar_valid"] and codec_opt_all)
        rows.append(ev)

    valid_ea = [r["e_arithmetic_pct"] for r in rows if r["e_arithmetic_pct"] is not None]
    valid_ep = [r["e_physical_pct"] for r in rows if r["e_physical_pct"] is not None]
    valid_eq = [r["e_quant_pct"] for r in rows if r["e_quant_pct"] is not None]
    summ = {
        "n_eval": len(rows),
        "grammar_valid_pct": float(100.0 * np.mean([r["grammar_valid"] for r in rows])),
        "acc_material_5pct": float(100.0 * np.mean([r["acc_material_5pct"] for r in rows])),
        "div_err_2pct": float(100.0 * np.mean([r["div_err_2pct"] for r in rows])),
        "div_err_5pct": float(100.0 * np.mean([r["div_err_5pct"] for r in rows])),
        "codec_optimal_exact_pct": float(100.0 * np.mean([r["codec_optimal_exact"] for r in rows])),
        "seen_snap_rate_pct": float(100.0 * np.mean([r["seen_snap_rate"] for r in rows])),
        "s_joint_dyn_pct": float(100.0 * np.mean([r["s_joint_dyn"] for r in rows])),
        "s_joint_full_pct": float(100.0 * np.mean([r["s_joint_full"] for r in rows])),
        "e_arithmetic_mean_pct": float(np.mean(valid_ea)) if valid_ea else None,
        "e_physical_mean_pct": float(np.mean(valid_ep)) if valid_ep else None,
        "e_quant_mean_pct": float(np.mean(valid_eq)) if valid_eq else None,
        "calc_audit": {
            "eq_acc_pct": round(100.0 * calc_totals["eq_correct"] / max(calc_totals["eq_total"], 1), 2) if calc_totals["eq_total"] else None,
            "operand_copy_acc_pct": round(100.0 * calc_totals["op_exact"] / max(calc_totals["op_total"], 1), 2) if calc_totals["op_total"] else None,
            "write_consistent_pct": round(100.0 * calc_totals["write_consistent"] / max(calc_totals["write_total"], 1), 2) if calc_totals["write_total"] else None,
            **calc_totals,
        } if expect_calc else None,
    }
    return {"summary": summ, "rows": rows}


def evaluate_bench11_cf40(
    preds: list[dict],
    cf_records: list[dict],
    codec: str,
    expect_calc: bool = False,
) -> dict[str, Any]:
    """Strict H1/H2 CF-40 evaluator supporting randomized display order (`cf_arm == LOW | HIGH`) & noisy probes."""
    pred_map = {p["id"]: p["prediction"] for p in preds}
    pairs_by_id: dict[str, dict[str, dict]] = {}
    for r in cf_records:
        pairs_by_id.setdefault(r["cf_pair_id"], {})[r["cf_arm"]] = r

    res_by_type: dict[str, list[bool]] = {t: [] for t in CF40_TYPES}
    details = []

    for pid, arms in sorted(pairs_by_id.items()):
        r_lo, r_hi = arms["LOW"], arms["HIGH"]
        cf_type = r_lo["cf_type"]
        try:
            s_lo, s_hi = pred_map[r_lo["id"]], pred_map[r_hi["id"]]
            if expect_calc:
                _, s_lo = strip_calc_prefix(s_lo, strict=True)
                _, s_hi = strip_calc_prefix(s_hi, strict=True)
            w_lo = decode_world_codec(s_lo, codec=codec, strict=True)
            w_hi = decode_world_codec(s_hi, codec=codec, strict=True)
        except Exception as exc:
            res_by_type[cf_type].append(False)
            details.append({"pair_id": pid, "cf_type": cf_type, "passed": False, "error": str(exc)})
            continue

        g_lo, g_hi = gt_dynamic_objects_unquantized(r_lo)[0], gt_dynamic_objects_unquantized(r_hi)[0]
        gt_w_lo = PhyselWorld.from_physir(r_lo["physir_json"], fmt="json")
        gt_w_hi = PhyselWorld.from_physir(r_hi["physir_json"], fmt="json")
        gt_b_lo = next(b for b in gt_w_lo.bodies if b.regime != "fixed")
        gt_b_hi = next(b for b in gt_w_hi.bodies if b.regime != "fixed")
        gt_p_lo = next(p for p in gt_b_lo.physels if p.sign >= 0)
        gt_p_hi = next(p for p in gt_b_hi.physels if p.sign >= 0)
        gt_t_lo = next(b for b in gt_w_lo.bodies if b.regime == "fixed").physels[0]
        gt_t_hi = next(b for b in gt_w_hi.bodies if b.regime == "fixed").physels[0]

        d_lo = [b for b in w_lo.bodies if b.regime != "fixed"]
        d_hi = [b for b in w_hi.bodies if b.regime != "fixed"]
        f_lo = [b for b in w_lo.bodies if b.regime == "fixed"]
        f_hi = [b for b in w_hi.bodies if b.regime == "fixed"]
        if len(d_lo) != 1 or len(d_hi) != 1 or len(f_lo) != 1 or len(f_hi) != 1:
            res_by_type[cf_type].append(False)
            details.append({"pair_id": pid, "cf_type": cf_type, "passed": False, "error": "body_count_mismatch"})
            continue

        b_lo, b_hi = d_lo[0], d_hi[0]
        p_lo = next((p for p in b_lo.physels if p.sign >= 0), b_lo.physels[0])
        p_hi = next((p for p in b_hi.physels if p.sign >= 0), b_hi.physels[0])
        t_lo, t_hi = f_lo[0].physels[0], f_hi[0].physels[0]

        gv_lo = np.asarray(w_lo.field.gravity_mps2, dtype=float)
        gv_hi = np.asarray(w_hi.field.gravity_mps2, dtype=float)
        grav_ok = bool(
            abs(gv_lo[0]) < 1e-4 and abs(gv_lo[1]) < 1e-4 and abs(gv_hi[0]) < 1e-4 and abs(gv_hi[1]) < 1e-4
            and abs(float(gv_lo[2]) - gt_gz(r_lo)) < 0.30 and abs(float(gv_hi[2]) - gt_gz(r_hi)) < 0.30
            and (cf_type == "cf_grav_noisy_denom" or abs(float(gv_lo[2]) - float(gv_hi[2])) < 1e-4)
        )
        geom_ok = bool(
            len(f_lo[0].physels) == 1 and len(f_hi[0].physels) == 1
            and len(w_lo.interactions) == len(gt_w_lo.interactions) == len(w_hi.interactions)
            and b_lo.regime == gt_b_lo.regime == b_hi.regime
            and [p.sign for p in b_lo.physels] == [p.sign for p in gt_b_lo.physels]
            and [p.sign for p in b_hi.physels] == [p.sign for p in gt_b_hi.physels]
            and float(np.linalg.norm(p_lo.pos - g_lo["pos"])) < 0.005
            and float(np.linalg.norm(p_hi.pos - g_hi["pos"])) < 0.005
            and float(np.max(np.abs(p_lo.pos - p_hi.pos))) < 1e-4
            and float(np.linalg.norm(_world_oriented_extents(p_lo) - _world_oriented_extents(gt_p_lo))) < 0.005
            and float(np.linalg.norm(_world_oriented_extents(p_hi) - _world_oriented_extents(gt_p_hi))) < 0.005
            and float(np.max(np.abs(_world_oriented_extents(p_lo) - _world_oriented_extents(p_hi)))) < 1e-4
            and float(np.max(np.abs(p_lo.eps - p_hi.eps))) < 1e-3
            and abs(float(np.dot(p_lo.quat, p_hi.quat))) > 0.9999
            and float(np.linalg.norm(t_lo.pos - gt_t_lo.pos)) < 0.005
            and float(np.max(np.abs(t_lo.pos - t_hi.pos))) < 1e-4
            and float(np.max(np.abs(t_lo.eps - gt_t_lo.eps))) < 1e-3
            and float(np.max(np.abs(t_lo.eps - t_hi.eps))) < 1e-3
            and float(np.linalg.norm(_world_oriented_extents(t_lo) - _world_oriented_extents(gt_t_lo))) < 0.008
            and float(np.max(np.abs(_world_oriented_extents(t_lo) - _world_oriented_extents(t_hi)))) < 1e-4
        )
        m_lo, m_hi = float(b_lo.total_mass_belief().mean), float(b_hi.total_mass_belief().mean)
        mu_lo, mu_hi = float(p_lo.belief.friction.mean), float(p_hi.belief.friction.mean)
        k_lo, k_hi = float(p_lo.belief.stiffness_npm.mean), float(p_hi.belief.stiffness_npm.mean)
        y_lo, y_hi = float(p_lo.belief.yield_force_n.mean), float(p_hi.belief.yield_force_n.mean)

        def _err5(va, vb, ga, gb):
            return (abs(va - ga) / max(ga, 1e-6) < 0.05) and (abs(vb - gb) / max(gb, 1e-6) < 0.05)

        def _inv(va, vb, ga, gb, atol):
            return _err5(va, vb, ga, gb) and (abs(va - vb) <= atol)

        if cf_type == "cf_grav_noisy_denom":
            gt_r, pr_r = g_hi["mass"] / g_lo["mass"], m_hi / max(m_lo, 1e-6)
            passed = bool(
                grav_ok and geom_ok and m_hi > m_lo and _err5(m_lo, m_hi, g_lo["mass"], g_hi["mass"])
                and abs(pr_r / gt_r - 1.0) < 0.08
                and _inv(mu_lo, mu_hi, g_lo["friction"], g_hi["friction"], 1e-4)
                and _inv(k_lo, k_hi, g_lo["stiffness"], g_hi["stiffness"], 0.5)
                and _inv(y_lo, y_hi, g_lo["yield_f"], g_hi["yield_f"], 1e-3)
            )
        elif cf_type == "cf_fric_noisy_denom":
            gt_r, pr_r = g_hi["friction"] / g_lo["friction"], mu_hi / max(mu_lo, 1e-6)
            passed = bool(
                grav_ok and geom_ok and mu_hi > mu_lo and _err5(mu_lo, mu_hi, g_lo["friction"], g_hi["friction"])
                and abs(pr_r / gt_r - 1.0) < 0.08
                and _inv(m_lo, m_hi, g_lo["mass"], g_hi["mass"], 1e-4)
                and _inv(k_lo, k_hi, g_lo["stiffness"], g_hi["stiffness"], 0.5)
                and _inv(y_lo, y_hi, g_lo["yield_f"], g_hi["yield_f"], 1e-3)
            )
        else:  # cf_stiff_wide_denom & cf_stiff_wide_num
            gt_r, pr_r = g_hi["stiffness"] / g_lo["stiffness"], k_hi / max(k_lo, 1e-6)
            passed = bool(
                grav_ok and geom_ok and k_hi > k_lo and _err5(k_lo, k_hi, g_lo["stiffness"], g_hi["stiffness"])
                and abs(pr_r / gt_r - 1.0) < 0.08
                and _inv(m_lo, m_hi, g_lo["mass"], g_hi["mass"], 1e-4)
                and _inv(mu_lo, mu_hi, g_lo["friction"], g_hi["friction"], 1e-4)
                and _inv(y_lo, y_hi, g_lo["yield_f"], g_hi["yield_f"], 1e-3)
            )
        res_by_type[cf_type].append(passed)
        details.append({"pair_id": pid, "cf_type": cf_type, "passed": passed})

    all_flags = [f for t in CF40_TYPES for f in res_by_type[t]]
    denom_flags = res_by_type["cf_grav_noisy_denom"] + res_by_type["cf_fric_noisy_denom"] + res_by_type["cf_stiff_wide_denom"]
    return {
        "n_pairs": len(all_flags),
        "overall_cf_pass_pct": float(100.0 * np.mean(all_flags)) if all_flags else 0.0,
        "denom_32_pass_pct": float(100.0 * np.mean(denom_flags)) if denom_flags else 0.0,
        "by_type_pct": {t: float(100.0 * np.mean(res_by_type[t])) if res_by_type[t] else 0.0 for t in CF40_TYPES},
        "details": details,
    }


def _build_cf40_num_only_oracle(cf_records: list[dict]) -> list[dict]:
    preds = []
    by_pair = {}
    for r in cf_records:
        by_pair.setdefault(r["cf_pair_id"], {})[r["cf_arm"]] = r
    for r in cf_records:
        w = PhyselWorld.from_physir(r["physir_json"], fmt="json")
        if r["cf_type"] in ("cf_grav_noisy_denom", "cf_fric_noisy_denom", "cf_stiff_wide_denom"):
            lo_o = by_pair[r["cf_pair_id"]]["LOW"]["meta"]["objects"][0]
            for b in w.bodies:
                if b.regime != "fixed":
                    for p in b.physels:
                        if p.sign >= 0:
                            p.belief.mass_kg = GaussianParam(lo_o["mass"], 0.1 * lo_o["mass"])
                        p.belief.friction = GaussianParam(lo_o["friction"], 0.05 * lo_o["friction"])
                        p.belief.stiffness_npm = GaussianParam(lo_o["stiffness"], 0.05 * lo_o["stiffness"])
        preds.append({"id": r["id"], "archetype": r["archetype"], "prediction": encode_world_codec(w, "full_decimal", canonicalize=False)})
    return preds


def plot_bench11_figure_and_summary(out_dir: Path, report: dict) -> None:
    agg = report["multi_seed_summary"]
    cf_agg = report["multi_seed_cf"]

    # Fig 12: Wave 11A (Zero-Shot v0.4) vs Wave 11B (Noisy-Trained v0.5) across Stress Suites & CF-40
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4), constrained_layout=True)

    # Panel A: Wave 11A Zero-Shot v0.4 Models across Stress Suites (S_joint_full)
    w11a_conds = [("Opaque10_Direct", "Opaque10"), ("FullDecimal_Direct", "FullDec-Dir"), ("CompactJSON_Direct", "JSON-Dir"), ("FullDecimal_Calc", "FullDec-Calc")]
    w11a_present = [(k, lbl) for k, lbl in w11a_conds if k in agg]
    suite_plot = [("clean4_elastic", "Clean4"), ("round2", "Round2"), ("round2_pad4", "R2-Pad4"), ("noisy15", "Noisy1.5%"), ("unseen_dx_clean4", "UnDx-Cln"), ("unseen_irreg_dx", "UnIrregDx")]
    if w11a_present:
        xs = np.arange(len(suite_plot))
        bw = 0.19
        cols = ("#D55E00", "#0072B2", "#56B4E9", "#009E73")
        for idx, (ck, lbl) in enumerate(w11a_present):
            vals = [agg[ck].get(sk, {}).get("s_joint_full_mean", 0.0) for sk, _ in suite_plot]
            sds = [agg[ck].get(sk, {}).get("s_joint_full_std", 0.0) for sk, _ in suite_plot]
            axes[0].bar(xs + (idx - 1.5) * bw, vals, bw, yerr=sds, capsize=2, label=lbl, color=cols[idx % len(cols)])
        axes[0].set_ylim(0, 118)
        axes[0].set_xticks(xs, [sl for _, sl in suite_plot], fontsize=7.5)
        axes[0].set_ylabel("S_joint_full (%)")
        axes[0].set_title("Wave 11A: Zero-Shot v0.4 Stress Eval (3-Seed)")
        axes[0].legend(frameon=False, fontsize=7.5, ncol=2, loc="upper right")

    # Panel B: Wave 11B Noisy-Trained v0.5 Models across Stress Suites (S_joint_full)
    w11b_conds = [("Opaque10_Direct_v05Noisy", "Opaque10-v05"), ("FullDecimal_Direct_v05Noisy", "FullDec-Dir-v05"), ("FullDecimal_Calc_v05Noisy", "FullDec-Calc-v05")]
    w11b_present = [(k, lbl) for k, lbl in w11b_conds if k in agg]
    if w11b_present:
        xs = np.arange(len(suite_plot))
        bw = 0.25
        cols = ("#D55E00", "#0072B2", "#009E73")
        for idx, (ck, lbl) in enumerate(w11b_present):
            vals = [agg[ck].get(sk, {}).get("s_joint_full_mean", 0.0) for sk, _ in suite_plot]
            sds = [agg[ck].get(sk, {}).get("s_joint_full_std", 0.0) for sk, _ in suite_plot]
            axes[1].bar(xs + (idx - 1.0) * bw, vals, bw, yerr=sds, capsize=2, label=lbl, color=cols[idx % len(cols)])
        axes[1].set_ylim(0, 118)
        axes[1].set_xticks(xs, [sl for _, sl in suite_plot], fontsize=7.5)
        axes[1].set_ylabel("S_joint_full (%)")
        axes[1].set_title("Wave 11B: Noisy-Trained v0.5 Stress Eval (3-Seed)")
        axes[1].legend(frameon=False, fontsize=7.5, loc="upper left")

    # Panel C: Strict CF-40 (Wide-Stiffness Non-Divisible Denom-16 + Overall CF-40)
    cf_order = [
        ("FullDecimal_Direct", "v0.4\nDir"),
        ("FullDecimal_Calc", "v0.4\nCalc"),
        ("Opaque10_Direct_v05Noisy", "v0.5\nOp10"),
        ("FullDecimal_Direct_v05Noisy", "v0.5\nDir"),
        ("FullDecimal_Calc_v05Noisy", "v0.5\nCalc"),
    ]
    cf_present = [(k, lbl) for k, lbl in cf_order if k in cf_agg]
    if cf_present:
        xc = np.arange(len(cf_present))
        w2 = 0.34
        sden = [cf_agg[k]["by_type_mean"]["cf_stiff_wide_denom"] for k, _ in cf_present]
        ov = [cf_agg[k]["overall_cf_mean"] for k, _ in cf_present]
        ov_sd = [cf_agg[k]["overall_cf_std"] for k, _ in cf_present]
        axes[2].bar(xc - w2 / 2, sden, w2, label="Wide-Stiff Denom (16p)", color="#0072B2")
        axes[2].bar(xc + w2 / 2, ov, w2, yerr=ov_sd, capsize=3, label="Overall CF-40 (40p)", color="#009E73")
        axes[2].axhline(25.0, color="#CC3311", linestyle="--", linewidth=1.1, label="Best Constant/dx Upper Bound (≤25%)")
        axes[2].set_ylim(0, 118)
        axes[2].set_xticks(xc, [lbl for _, lbl in cf_present], fontsize=7.5)
        axes[2].set_ylabel("Strict CF Pass Rate (%)")
        axes[2].set_title("Wide-Stiffness Non-Divisible CF-40 (3-Seed)")
        axes[2].legend(frameon=False, fontsize=7.2, loc="upper left")

    fig.savefig(out_dir / "fig12_v05_bench11_noisy_arith.png", dpi=300)
    plt.close(fig)

    # Write Markdown summary
    mj_ver = report.get("mujoco_version", "unknown")
    lines = [
        "# Physel-3D v0.5 — Bench 11 (Noisy / Non-Divisible Arithmetic Stress Test) 3-Seed Summary",
        "",
        f"- **Runtime Physics Engine**: MuJoCo `{mj_ver}` (composite GT cache keys across suites).",
        "",
        "## 1. S_joint_full (%) Across All 6 Stress Suites (3-Seed Mean ± SD, N=48)",
        "",
        "| Condition | Clean4-Elastic | Round2 | Round2-Pad4 | Noisy1.5% | UnseenDx-Clean4 | UnseenIrregDx | Noisy1.5% E_arith (%) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for base_name, sp_map in sorted(agg.items()):
        row = [base_name]
        for sk in BENCH11_SUITES:
            if sk in sp_map:
                row.append(f"{sp_map[sk]['s_joint_full_mean']:.1f} ± {sp_map[sk]['s_joint_full_std']:.1f}")
            else:
                row.append("-")
        ea = sp_map.get("noisy15", {}).get("e_arithmetic_mean")
        row.append("-" if ea is None else f"{ea:.2f}%")
        lines.append("| " + " | ".join(row) + " |")

    lines += [
        "",
        "## 2. Strict Wide-Stiffness Non-Divisible CF-40 (3-Seed Mean ± SD)",
        "",
        "| Condition | Grav-Denom (8) | Fric-Denom (8) | Wide-Stiff-Denom (16) | Wide-Stiff-Num (8) | Denom-32 (%) | Overall CF-40 (%) | Per-Seed CF-40 (%) |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for base_name, r in sorted(cf_agg.items()):
        bt = r["by_type_mean"]
        ps = ", ".join(f"{v:.1f}" for v in r["per_seed_overall"])
        lines.append(
            f"| {base_name} | {bt['cf_grav_noisy_denom']:.1f} | {bt['cf_fric_noisy_denom']:.1f} | "
            f"**{bt['cf_stiff_wide_denom']:.1f}** | {bt['cf_stiff_wide_num']:.1f} | "
            f"{r['denom_32_mean']:.1f} ± {r['denom_32_std']:.1f} | **{r['overall_cf_mean']:.1f} ± {r['overall_cf_std']:.1f}** | [{ps}] |"
        )
    if report.get("cf_diagnostic_baselines"):
        for bname, bv in report["cf_diagnostic_baselines"].items():
            bt = bv["by_type_pct"]
            lines.append(
                f"| {bname} | {bt['cf_grav_noisy_denom']:.1f} | {bt['cf_fric_noisy_denom']:.1f} | "
                f"**{bt['cf_stiff_wide_denom']:.1f}** | {bt['cf_stiff_wide_num']:.1f} | "
                f"{bv['denom_32_pass_pct']:.1f} | **{bv['overall_cf_pass_pct']:.1f}** | - |"
            )

    if report.get("clustered_paired_diff_ci95"):
        lines += [
            "",
            "## 3. Type-Safe Clustered Paired-Difference Bootstrap 95% CIs (B=10,000, Conditional on Seeds {42, 123, 2026})",
            "",
            "| Comparison | Kind | Clusters | Seeds | Diff | Paired 95% CI | 95% CI Excludes Zero |",
            "|---|---|---:|---:|---:|---:|---|",
        ]
        for label, d in report["clustered_paired_diff_ci95"].items():
            lines.append(
                f"| {label} | {d['kind']} | {d['n_clusters']} | {d['n_seeds']} | {d['diff']:+.2f} | [{d['ci95_lo']:+.2f}, {d['ci95_hi']:+.2f}] | {d['ci95_excludes_zero']} |"
            )
    (out_dir / "summary_bench11.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench11-dir", default="results_v05_arith")
    parser.add_argument("--preds-json", required=True, help="Comma-separated Wave 11A/11B shard JSON paths")
    parser.add_argument("--allow-no-mujoco", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.bench11_dir)
    suites = {s: _load_jsonl(out_dir / f"suite_{s}.jsonl") for s in BENCH11_SUITES}
    cf40 = _load_jsonl(out_dir / "suite_stress_cf40.jsonl")

    try:
        import mujoco as _mj
        mj_ver = getattr(_mj, "__version__", "unknown")
        verifier = MuJoCoVerifier()
    except ImportError as exc:
        if not args.allow_no_mujoco:
            raise ImportError("MuJoCo is required for Bench 11 evaluation") from exc
        mj_ver = "unavailable"
        verifier = None
    print(f"Runtime MuJoCo version: {mj_ver}", flush=True)

    merged_conds: dict[str, dict] = {}
    for p_str in args.preds_json.split(","):
        p = Path(p_str.strip())
        if not p.exists():
            raise FileNotFoundError(f"Missing prediction shard: {p}")
        data = json.loads(p.read_text(encoding="utf-8"))
        for ck, cv in data["conditions"].items():
            if ck in merged_conds:
                raise ValueError(f"Duplicate condition {ck!r} across shards")
            merged_conds[ck] = cv

    gt_cache: dict = {}
    per_cond = {}
    per_cond_cf = {}
    grouped_rows: dict[str, dict[str, dict[int, list[dict]]]] = {}
    grouped_summs: dict[str, dict[str, list[tuple[int, dict]]]] = {}
    grouped_cf: dict[str, dict[int, dict]] = {}

    for cname, cdata in sorted(merged_conds.items()):
        base_name = cdata.get("base_condition") or _strip_seed_suffix(cname)[0]
        seed_val = int(cdata.get("seed") if cdata.get("seed") is not None else _strip_seed_suffix(cname)[1])
        codec = cdata["codec"]
        expect_calc = bool(cdata.get("expect_calc", False))
        print(f"Evaluating {cname} (codec={codec}, calc={expect_calc})...", flush=True)
        per_cond[cname] = {"base_condition": base_name, "seed": seed_val, "codec": codec, "expect_calc": expect_calc, "train_info": cdata.get("train_info"), "splits": {}}
        for sname, sdata in cdata["eval_splits"].items():
            preds = sdata["predictions"]
            if sname == "stress_cf40":
                cf_ev = evaluate_bench11_cf40(preds, cf40, codec=codec, expect_calc=expect_calc)
                cf_ev["truncation_count"] = sdata.get("truncation_count", 0)
                per_cond_cf[cname] = cf_ev
                grouped_cf.setdefault(base_name, {})[seed_val] = cf_ev
                continue
            ev = evaluate_bench11_suite(
                preds, suites[sname], codec=codec, suite_name=sname, verifier=verifier,
                expect_calc=expect_calc, gt_rollout_cache=gt_cache, mj_version=mj_ver,
            )
            ev["summary"]["truncation_count"] = sdata.get("truncation_count", 0)
            per_cond[cname]["splits"][sname] = ev["summary"]
            grouped_rows.setdefault(base_name, {}).setdefault(sname, {})[seed_val] = ev["rows"]
            grouped_summs.setdefault(base_name, {}).setdefault(sname, []).append((seed_val, ev["summary"]))

    multi_seed_summary = {}
    for base_name, sp_map in grouped_summs.items():
        multi_seed_summary[base_name] = {}
        for sk, slist in sp_map.items():
            slist.sort(key=lambda x: x[0])
            summs = [s for _, s in slist]
            def _ms(k):
                vs = [s[k] for s in summs if s.get(k) is not None]
                return (float(np.mean(vs)), float(np.std(vs, ddof=0))) if vs else (None, None)
            multi_seed_summary[base_name][sk] = {
                "seeds": [sd for sd, _ in slist],
                "grammar_mean": _ms("grammar_valid_pct")[0],
                "mat5_mean": _ms("acc_material_5pct")[0],
                "div2_mean": _ms("div_err_2pct")[0],
                "codec_opt_exact_mean": _ms("codec_optimal_exact_pct")[0],
                "s_joint_dyn_mean": _ms("s_joint_dyn_pct")[0],
                "s_joint_dyn_std": _ms("s_joint_dyn_pct")[1],
                "s_joint_full_mean": _ms("s_joint_full_pct")[0],
                "s_joint_full_std": _ms("s_joint_full_pct")[1],
                "e_arithmetic_mean": _ms("e_arithmetic_mean_pct")[0],
                "e_physical_mean": _ms("e_physical_mean_pct")[0],
                "per_seed_s_joint_full": [s["s_joint_full_pct"] for s in summs],
            }

    multi_seed_cf = {}
    for base_name, smap in grouped_cf.items():
        skeys = sorted(smap.keys())
        evs = [smap[s] for s in skeys]
        ov = [e["overall_cf_pass_pct"] for e in evs]
        dn = [e["denom_32_pass_pct"] for e in evs]
        multi_seed_cf[base_name] = {
            "seeds": skeys,
            "overall_cf_mean": float(np.mean(ov)),
            "overall_cf_std": float(np.std(ov, ddof=0)),
            "denom_32_mean": float(np.mean(dn)),
            "denom_32_std": float(np.std(dn, ddof=0)),
            "by_type_mean": {t: float(np.mean([e["by_type_pct"][t] for e in evs])) for t in CF40_TYPES},
            "per_seed_overall": ov,
        }

    cf_diag = {
        "CF_Numerator_Only_Oracle": evaluate_bench11_cf40(_build_cf40_num_only_oracle(cf40), cf40, codec="full_decimal"),
    }

    # Type-safe clustered paired-difference 95% CIs (B=10,000, strict {42, 123, 2026} seed check!)
    diffs = {}
    suite_diff_specs = [
        ("v0.5 FullDec-Dir - v0.5 Opaque10 (Noisy1.5%, S_joint_full)", "FullDecimal_Direct_v05Noisy", "Opaque10_Direct_v05Noisy", "noisy15", "s_joint_full", "binary"),
        ("v0.5 FullDec-Dir - v0.5 Opaque10 (UnseenIrregDx, S_joint_full)", "FullDecimal_Direct_v05Noisy", "Opaque10_Direct_v05Noisy", "unseen_irreg_dx", "s_joint_full", "binary"),
        ("v0.5 FullDec-Calc - v0.5 FullDec-Dir (Noisy1.5%, S_joint_full)", "FullDecimal_Calc_v05Noisy", "FullDecimal_Direct_v05Noisy", "noisy15", "s_joint_full", "binary"),
        ("v0.5 FullDec-Calc - v0.5 FullDec-Dir (UnseenIrregDx, S_joint_full)", "FullDecimal_Calc_v05Noisy", "FullDecimal_Direct_v05Noisy", "unseen_irreg_dx", "s_joint_full", "binary"),
        ("v0.5 FullDec-Calc - v0.5 FullDec-Dir (Noisy1.5%, E_arith%)", "FullDecimal_Calc_v05Noisy", "FullDecimal_Direct_v05Noisy", "noisy15", "e_arithmetic_pct", "float"),
        ("v0.5 FullDec-Dir - v0.4 FullDec-Dir (Noisy1.5%, S_joint_full)", "FullDecimal_Direct_v05Noisy", "FullDecimal_Direct", "noisy15", "s_joint_full", "binary"),
        ("v0.5 FullDec-Dir - v0.4 FullDec-Dir (UnseenIrregDx, S_joint_full)", "FullDecimal_Direct_v05Noisy", "FullDecimal_Direct", "unseen_irreg_dx", "s_joint_full", "binary"),
        ("v0.4 FullDec-Dir - v0.4 Opaque10 (Round2, S_joint_full)", "FullDecimal_Direct", "Opaque10_Direct", "round2", "s_joint_full", "binary"),
    ]
    for label, ba, bb, sk, mkey, kind in suite_diff_specs:
        if ba in grouped_rows and bb in grouped_rows and sk in grouped_rows[ba] and sk in grouped_rows[bb]:
            d = type_safe_clustered_paired_diff_ci(grouped_rows[ba][sk], grouped_rows[bb][sk], metric_key=mkey, metric_kind=kind, id_key="id")
            d["kind"] = kind
            diffs[label] = d

    for label, ba, bb in (
        ("v0.5 FullDec-Dir - v0.5 Opaque10 (CF-40)", "FullDecimal_Direct_v05Noisy", "Opaque10_Direct_v05Noisy"),
        ("v0.5 FullDec-Calc - v0.5 FullDec-Dir (CF-40)", "FullDecimal_Calc_v05Noisy", "FullDecimal_Direct_v05Noisy"),
        ("v0.5 FullDec-Dir - v0.4 FullDec-Dir (CF-40)", "FullDecimal_Direct_v05Noisy", "FullDecimal_Direct"),
    ):
        if ba in grouped_cf and bb in grouped_cf:
            sa = {sd: ev["details"] for sd, ev in grouped_cf[ba].items()}
            sb = {sd: ev["details"] for sd, ev in grouped_cf[bb].items()}
            d = type_safe_clustered_paired_diff_ci(sa, sb, metric_key="passed", metric_kind="binary", id_key="pair_id")
            d["kind"] = "binary"
            diffs[label] = d

    report = {
        "benchmark": "bench11_v05_noisy_arithmetic",
        "mujoco_version": mj_ver,
        "multi_seed_summary": multi_seed_summary,
        "multi_seed_cf": multi_seed_cf,
        "cf_diagnostic_baselines": cf_diag,
        "clustered_paired_diff_ci95": diffs,
        "per_condition": per_cond,
        "per_condition_cf": per_cond_cf,
    }
    (out_dir / "bench11_v05_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    plot_bench11_figure_and_summary(out_dir, report)
    print(f"Saved Bench 11 results and summary to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
