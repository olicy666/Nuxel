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
from decimal import Decimal, ROUND_HALF_EVEN
import json
import math
import platform
import re
import sys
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
from nuxel.bridges.mujoco_bridge import MuJoCoVerifier
from nuxel.factory import strip_calc_prefix
from nuxel.primitives import GaussianParam
from nuxel.tokenizer import NuxelTokenizer, decode_world_codec, encode_world_codec
from nuxel.world import NuxelWorld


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
                if not isinstance(val, (bool, np.bool_)):
                    raise TypeError(f"Binary metric {metric_key!r} for {cid!r} must be bool, got {type(val).__name__}: {val!r}")
                ma[cid] = 100.0 * float(bool(val))
            else:
                ma[cid] = None if val is None else float(val)
        for r in rb:
            cid = r[id_key]
            if cid in mb:
                raise ValueError(f"Duplicate cluster ID {cid!r} in B seed {sd}")
            val = r.get(metric_key)
            if metric_kind == "binary":
                if not isinstance(val, (bool, np.bool_)):
                    raise TypeError(f"Binary metric {metric_key!r} for {cid!r} must be bool, got {type(val).__name__}: {val!r}")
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
        n_valid_pairs = 0
        n_total_pairs = len(sorted_ids) * len(sa)
        for cid in sorted_ids:
            ds = [ma[cid] - mb[cid] for ma, mb in per_seed_maps if ma[cid] is not None and mb[cid] is not None]
            n_valid_pairs += len(ds)
            if ds:
                valid_diffs.append(float(np.mean(ds)))
        arr = np.asarray(valid_diffs, dtype=float)
        if len(arr) == 0:
            return {"n_clusters": 0, "n_seeds": len(sa), "n_valid_pairs": 0, "n_total_pairs": n_total_pairs, "diff": None, "ci95_lo": None, "ci95_hi": None, "ci95_excludes_zero": False}
        idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
        boots = np.mean(arr[idx], axis=1)
        lo, hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
        return {
            "n_clusters": len(arr),
            "n_seeds": len(sa),
            "n_valid_pairs": int(n_valid_pairs),
            "n_total_pairs": int(n_total_pairs),
            "diff": float(np.mean(arr)),
            "ci95_lo": lo,
            "ci95_hi": hi,
            "ci95_excludes_zero": bool(lo > 0.0 or hi < 0.0),
        }
    elif metric_kind == "median":
        # Paired valid-observation median difference bootstrap (Astra P2-10)
        va_list, vb_list = [], []
        n_valid_pairs = 0
        n_total_pairs = len(sorted_ids) * len(sa)
        for cid in sorted_ids:
            paired = [(ma[cid], mb[cid]) for ma, mb in per_seed_maps if ma[cid] is not None and mb[cid] is not None]
            n_valid_pairs += len(paired)
            if paired:
                va_list.append(float(np.mean([x[0] for x in paired])))
                vb_list.append(float(np.mean([x[1] for x in paired])))
        va, vb = np.asarray(va_list, dtype=float), np.asarray(vb_list, dtype=float)
        if len(va) == 0:
            return {"n_clusters": 0, "n_seeds": len(sa), "n_valid_pairs": 0, "n_total_pairs": n_total_pairs, "diff": None, "ci95_lo": None, "ci95_hi": None, "ci95_excludes_zero": False}
        idx = rng.integers(0, len(va), size=(n_boot, len(va)))
        boots = np.median(va[idx], axis=1) - np.median(vb[idx], axis=1)
        lo, hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
        return {
            "n_clusters": len(va),
            "n_seeds": len(sa),
            "n_valid_pairs": int(n_valid_pairs),
            "n_total_pairs": int(n_total_pairs),
            "diff": float(np.median(va) - np.median(vb)),
            "ci95_lo": lo,
            "ci95_hi": hi,
            "ci95_excludes_zero": bool(lo > 0.0 or hi < 0.0),
        }
    else:
        raise ValueError(f"Unsupported metric_kind: {metric_kind!r}")


_OPAQUE_TOKS: dict[str, NuxelTokenizer] = {}


def _get_opaque_tok(codec: str) -> NuxelTokenizer:
    if codec not in _OPAQUE_TOKS:
        _OPAQUE_TOKS[codec] = NuxelTokenizer(n_bins=256 if codec == "opaque_8bit" else 1024)
    return _OPAQUE_TOKS[codec]


def compute_true_codec_optimal_material(
    q_m: Decimal, q_mu: Decimal, q_k: Decimal, codec: str,
) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[int | None, int | None, int | None]]:
    """Compute TRUE direct Q_codec(q*) optimal values for E_quant & Codec-Optimal Exact (Astra P0-2).

    Returns:
      - direct_opt: (m_opt, mu_opt, k_opt) quantized directly from exact Decimal q* into `codec`
      - twostage_opt: (m_2s, mu_2s, k_2s) decimal-rounded then encoded into `codec` (for Wave 11B Opaque10 supervision audit)
      - opt_bins: (m_bin, mu_bin, k_bin) for opaque codecs, or (None, None, None) for decimal codecs
    """
    dm_q = q_m.quantize(Decimal("0.01"), rounding=ROUND_HALF_EVEN)
    dmu_q = q_mu.quantize(Decimal("0.01"), rounding=ROUND_HALF_EVEN)
    dk_q = q_k.quantize(Decimal("1"), rounding=ROUND_HALF_EVEN)
    dec_vals = (float(dm_q), float(dmu_q), float(dk_q))

    if codec in ("opaque_10bit", "opaque_8bit"):
        tok = _get_opaque_tok(codec)
        def _qdq(val: float, field: str) -> tuple[float, int]:
            b = tok._quant(math.log10(max(val, 1e-12)), field, {})
            return float(10.0 ** tok._dequant(b, field)), int(b)
        m1, bm = _qdq(float(q_m), "log_mass")
        mu1, bmu = _qdq(float(q_mu), "log_friction")
        k1, bk = _qdq(float(q_k), "log_stiffness")
        m2, _ = _qdq(dec_vals[0], "log_mass")
        mu2, _ = _qdq(dec_vals[1], "log_friction")
        k2, _ = _qdq(dec_vals[2], "log_stiffness")
        return (m1, mu1, k1), (m2, mu2, k2), (bm, bmu, bk)
    return dec_vals, dec_vals, (None, None, None)


def _audit_calc_block_v05(calc_block: str | None, pred_world: NuxelWorld, gt_record: dict) -> dict[str, Any]:
    """Audit <calc> operand copy accuracy (from actual prompt obs_measurements!), BOTH exact Decimal ties-to-even
    AND 1-ULP equation accuracy (including Fy!), and <calc>-to-<W> write consistency (Astra P1-2)."""
    if not calc_block:
        return {"calc_present": False}
    oqs = gt_record.get("obs_quotients", [])
    obs_meas = gt_record.get("obs_measurements", [])
    g_mag_true = abs(float(gt_record["meta"]["gravity_z"]))
    by_bid = {o["body_id"]: o for o in oqs}
    pred_dyn = {b.id: b for b in pred_world.bodies if b.regime != "fixed"}

    eq_total = eq_exact_3 = eq_tol1ulp_3 = 0
    eq4_total = eq4_exact = 0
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
        w_n, g_d, m_rs = m.group(2), m.group(3), m.group(4)
        fb_n, n_d, mu_rs = m.group(5), m.group(6), m.group(7)
        fc_n, dx_d, k_rs = m.group(8), m.group(9), m.group(10)
        ymn_n, y_rs = m.group(11), m.group(12)
        m_r, mu_r, k_r, y_r = float(m_rs), float(mu_rs), float(k_rs), float(y_rs)

        # 1. Exact Decimal ties-to-even AND 1-ULP internal equation correctness (m, mu, k, plus Fy!)
        eq_total += 3
        eq4_total += 4
        dm_exp = (Decimal(w_n) / Decimal(g_d)).quantize(Decimal("0.01"), rounding=ROUND_HALF_EVEN)
        dmu_exp = (Decimal(fb_n) / Decimal(n_d)).quantize(Decimal("0.01"), rounding=ROUND_HALF_EVEN)
        dk_exp = (Decimal(fc_n) / Decimal(dx_d)).quantize(Decimal("1"), rounding=ROUND_HALF_EVEN)
        dy_exp = (Decimal(ymn_n) / Decimal("1000")).quantize(Decimal("0.1"), rounding=ROUND_HALF_EVEN)

        m_ex = (Decimal(m_rs) == dm_exp)
        mu_ex = (Decimal(mu_rs) == dmu_exp)
        k_ex = (Decimal(k_rs) == dk_exp)
        y_ex = (Decimal(y_rs) == dy_exp)
        eq_exact_3 += int(m_ex) + int(mu_ex) + int(k_ex)
        eq4_exact += int(m_ex) + int(mu_ex) + int(k_ex) + int(y_ex)

        if abs(Decimal(m_rs) - dm_exp) <= Decimal("0.01"):
            eq_tol1ulp_3 += 1
        if abs(Decimal(mu_rs) - dmu_exp) <= Decimal("0.01"):
            eq_tol1ulp_3 += 1
        if abs(Decimal(k_rs) - dk_exp) <= Decimal("1"):
            eq_tol1ulp_3 += 1

        # 2. Operand copy accuracy vs ACTUAL prompt obs_measurements strings (fixes round2_pad4!)
        if bid in by_bid:
            oq = by_bid[bid]
            oidx = int(oq["obj_idx"])
            obs_p = obs_meas[oidx] if oidx < len(obs_meas) else oq
            op_total += 3
            if w_n == obs_p["w_str"] and abs(float(g_d) - g_mag_true) < 1e-6:
                op_exact += 1
            if fb_n == obs_p["fb_str"] and abs(float(n_d) - float(obs_p["probe_normal_n"])) < 1e-6:
                op_exact += 1
            if fc_n == obs_p["fc_str"] and abs(float(dx_d) - float(obs_p["probe_dx_mm"]) / 1000.0) < 1e-6:
                op_exact += 1

        # 3. Write consistency (<calc> RHS vs <W> decoded body!)
        if bid in pred_dyn:
            b = pred_dyn[bid]
            p0 = next(p for p in b.nuxels if p.sign >= 0)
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
        "eq_exact_3": eq_exact_3,
        "eq_tol1ulp_3": eq_tol1ulp_3,
        "eq4_total": eq4_total,
        "eq4_exact": eq4_exact,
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
    calc_totals = {
        "eq_total": 0, "eq_exact_3": 0, "eq_tol1ulp_3": 0, "eq4_total": 0, "eq4_exact": 0,
        "op_total": 0, "op_exact": 0, "write_total": 0, "write_consistent": 0,
    }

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

        # Unconditional codec property E_quant across ALL worlds regardless of model grammar parse (Astra P1-B)
        oqs_all = r.get("obs_quotients", [])
        obs_meas_all = r.get("obs_measurements", [])
        g_mag_all = abs(float(r["meta"]["gravity_z"]))
        uncond_eq_vals, uncond_eq_2s_vals = [], []
        for oq in oqs_all:
            oidx = int(oq["obj_idx"])
            obs_p = obs_meas_all[oidx] if oidx < len(obs_meas_all) else oq
            qm_dec = Decimal(obs_p["w_str"]) / Decimal(f"{g_mag_all:.2f}")
            qmu_dec = Decimal(obs_p["fb_str"]) / Decimal(f"{float(obs_p['probe_normal_n']):.2f}")
            qk_dec = Decimal(obs_p["fc_str"]) / Decimal(f"{float(obs_p['probe_dx_mm'])/1000.0:.4f}")
            opt_dir, opt_2s, _ = compute_true_codec_optimal_material(qm_dec, qmu_dec, qk_dec, codec)
            for qstar, qopt, q2s in (
                (float(qm_dec), opt_dir[0], opt_2s[0]),
                (float(qmu_dec), opt_dir[1], opt_2s[1]),
                (float(qk_dec), opt_dir[2], opt_2s[2]),
            ):
                uncond_eq_vals.append(100.0 * abs(qopt - qstar) / max(qstar, 1e-9))
                uncond_eq_2s_vals.append(100.0 * abs(q2s - qstar) / max(qstar, 1e-9))

        # Three-error decomposition (Astra P0-2 / P1-1): exact Decimal q*, TRUE per-codec E_quant & Codec-Optimal Exact!
        e_arith_vals, e_phys_vals, e_quant_vals, e_quant_2s_vals = [], [], [], []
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
            obs_meas = r.get("obs_measurements", [])
            gt_objs = gt_dynamic_objects_unquantized(r)
            g_mag_true = abs(float(r["meta"]["gravity_z"]))
            if len(dyn) == len(oqs) and len(oqs) > 0:
                cost = np.zeros((len(oqs), len(dyn)))
                for i, oq in enumerate(oqs):
                    go = gt_objs[oq["obj_idx"]]
                    for j, b in enumerate(dyn):
                        cost[i, j] = float(np.linalg.norm(b.com_world() - go["pos"]))
                ri, ci = linear_sum_assignment(cost)
                for i, j in zip(ri, ci):
                    oq = oqs[i]
                    oidx = int(oq["obj_idx"])
                    obs_p = obs_meas[oidx] if oidx < len(obs_meas) else oq
                    go = gt_objs[oidx]
                    b = dyn[j]
                    p0 = next(x for x in b.nuxels if x.sign >= 0)
                    pm, pmu, pk = float(b.total_mass_belief().mean), float(p0.belief.friction.mean), float(p0.belief.stiffness_npm.mean)

                    # Exact Decimal observed quotients directly from prompt strings
                    qm_dec = Decimal(obs_p["w_str"]) / Decimal(f"{g_mag_true:.2f}")
                    qmu_dec = Decimal(obs_p["fb_str"]) / Decimal(f"{float(obs_p['probe_normal_n']):.2f}")
                    qk_dec = Decimal(obs_p["fc_str"]) / Decimal(f"{float(obs_p['probe_dx_mm'])/1000.0:.4f}")
                    opt_dir, opt_2s, opt_bins = compute_true_codec_optimal_material(qm_dec, qmu_dec, qk_dec, codec)
                    tok = _get_opaque_tok(codec) if codec in ("opaque_10bit", "opaque_8bit") else None

                    for pval, qstar, qgt, qopt, q2s, obin, field_n, dec_tol in (
                        (pm, float(qm_dec), go["mass"], opt_dir[0], opt_2s[0], opt_bins[0], "log_mass", 1e-4),
                        (pmu, float(qmu_dec), go["friction"], opt_dir[1], opt_2s[1], opt_bins[1], "log_friction", 1e-4),
                        (pk, float(qk_dec), go["stiffness"], opt_dir[2], opt_2s[2], opt_bins[2], "log_stiffness", 1e-3),
                    ):
                        e_arith_vals.append(100.0 * abs(pval - qstar) / max(qstar, 1e-9))
                        e_phys_vals.append(100.0 * abs(pval - qgt) / max(qgt, 1e-9))
                        e_quant_vals.append(100.0 * abs(qopt - qstar) / max(qstar, 1e-9))
                        e_quant_2s_vals.append(100.0 * abs(q2s - qstar) / max(qstar, 1e-9))
                        if tok is not None:
                            pbin = int(tok._quant(math.log10(max(pval, 1e-12)), field_n, {}))
                            if pbin != obin:
                                codec_opt_all = False
                        else:
                            if abs(pval - qopt) > dec_tol:
                                codec_opt_all = False
            else:
                codec_opt_all = False
        else:
            codec_opt_all = False

        ev["e_arithmetic_pct"] = float(np.mean(e_arith_vals)) if e_arith_vals else None
        ev["e_physical_pct"] = float(np.mean(e_phys_vals)) if e_phys_vals else None
        ev["e_quant_all_pct"] = float(np.mean(uncond_eq_vals)) if uncond_eq_vals else None
        ev["e_quant_twostage_all_pct"] = float(np.mean(uncond_eq_2s_vals)) if uncond_eq_2s_vals else None
        ev["e_quant_pct"] = float(np.mean(e_quant_vals)) if e_quant_vals else None
        ev["e_quant_twostage_pct"] = float(np.mean(e_quant_2s_vals)) if e_quant_2s_vals else None
        ev["div_err_2pct"] = bool(e_arith_vals and max(e_arith_vals) < 2.0)
        ev["div_err_5pct"] = bool(e_arith_vals and max(e_arith_vals) < 5.0)
        ev["codec_optimal_exact"] = bool(ev["grammar_valid"] and codec_opt_all)
        rows.append(ev)

    valid_ea = [r["e_arithmetic_pct"] for r in rows if r["e_arithmetic_pct"] is not None]
    valid_ep = [r["e_physical_pct"] for r in rows if r["e_physical_pct"] is not None]
    valid_eq = [r["e_quant_pct"] for r in rows if r["e_quant_pct"] is not None]
    valid_eq2 = [r["e_quant_twostage_pct"] for r in rows if r["e_quant_twostage_pct"] is not None]
    all_eq = [r["e_quant_all_pct"] for r in rows if r["e_quant_all_pct"] is not None]
    all_eq2 = [r["e_quant_twostage_all_pct"] for r in rows if r["e_quant_twostage_all_pct"] is not None]
    summ = {
        "n_eval": len(rows),
        "e_arith_valid_n": len(valid_ea),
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
        "e_quant_all_mean_pct": float(np.mean(all_eq)) if all_eq else None,
        "e_quant_twostage_all_mean_pct": float(np.mean(all_eq2)) if all_eq2 else None,
        "e_quant_mean_pct": float(np.mean(valid_eq)) if valid_eq else None,
        "e_quant_twostage_mean_pct": float(np.mean(valid_eq2)) if valid_eq2 else None,
        "calc_audit": {
            "eq_exact_3_pct": round(100.0 * calc_totals["eq_exact_3"] / max(calc_totals["eq_total"], 1), 2) if calc_totals["eq_total"] else None,
            "eq_tol1ulp_3_pct": round(100.0 * calc_totals["eq_tol1ulp_3"] / max(calc_totals["eq_total"], 1), 2) if calc_totals["eq_total"] else None,
            "eq4_exact_pct": round(100.0 * calc_totals["eq4_exact"] / max(calc_totals["eq4_total"], 1), 2) if calc_totals["eq4_total"] else None,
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
        gt_w_lo = NuxelWorld.from_nuxir((r_lo.get("nuxir_json") or r_lo["physir_json"]), fmt="json")
        gt_w_hi = NuxelWorld.from_nuxir((r_hi.get("nuxir_json") or r_hi["physir_json"]), fmt="json")
        gt_b_lo = next(b for b in gt_w_lo.bodies if b.regime != "fixed")
        gt_b_hi = next(b for b in gt_w_hi.bodies if b.regime != "fixed")
        gt_p_lo = next(p for p in gt_b_lo.nuxels if p.sign >= 0)
        gt_p_hi = next(p for p in gt_b_hi.nuxels if p.sign >= 0)
        gt_t_lo = next(b for b in gt_w_lo.bodies if b.regime == "fixed").nuxels[0]
        gt_t_hi = next(b for b in gt_w_hi.bodies if b.regime == "fixed").nuxels[0]

        d_lo = [b for b in w_lo.bodies if b.regime != "fixed"]
        d_hi = [b for b in w_hi.bodies if b.regime != "fixed"]
        f_lo = [b for b in w_lo.bodies if b.regime == "fixed"]
        f_hi = [b for b in w_hi.bodies if b.regime == "fixed"]
        if len(d_lo) != 1 or len(d_hi) != 1 or len(f_lo) != 1 or len(f_hi) != 1:
            res_by_type[cf_type].append(False)
            details.append({"pair_id": pid, "cf_type": cf_type, "passed": False, "error": "body_count_mismatch"})
            continue

        b_lo, b_hi = d_lo[0], d_hi[0]
        p_lo = next((p for p in b_lo.nuxels if p.sign >= 0), b_lo.nuxels[0])
        p_hi = next((p for p in b_hi.nuxels if p.sign >= 0), b_hi.nuxels[0])
        t_lo, t_hi = f_lo[0].nuxels[0], f_hi[0].nuxels[0]

        gv_lo = np.asarray(w_lo.field.gravity_mps2, dtype=float)
        gv_hi = np.asarray(w_hi.field.gravity_mps2, dtype=float)
        grav_ok = bool(
            abs(gv_lo[0]) < 1e-4 and abs(gv_lo[1]) < 1e-4 and abs(gv_hi[0]) < 1e-4 and abs(gv_hi[1]) < 1e-4
            and abs(float(gv_lo[2]) - gt_gz(r_lo)) < 0.30 and abs(float(gv_hi[2]) - gt_gz(r_hi)) < 0.30
            and (cf_type == "cf_grav_noisy_denom" or abs(float(gv_lo[2]) - float(gv_hi[2])) < 1e-4)
        )
        geom_ok = bool(
            len(f_lo[0].nuxels) == 1 and len(f_hi[0].nuxels) == 1
            and len(w_lo.interactions) == len(gt_w_lo.interactions) == len(w_hi.interactions)
            and b_lo.regime == gt_b_lo.regime == b_hi.regime
            and [p.sign for p in b_lo.nuxels] == [p.sign for p in gt_b_lo.nuxels]
            and [p.sign for p in b_hi.nuxels] == [p.sign for p in gt_b_hi.nuxels]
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
        w = NuxelWorld.from_nuxir((r.get("nuxir_json") or r["physir_json"]), fmt="json")
        if r["cf_type"] in ("cf_grav_noisy_denom", "cf_fric_noisy_denom", "cf_stiff_wide_denom"):
            lo_o = by_pair[r["cf_pair_id"]]["LOW"]["meta"]["objects"][0]
            for b in w.bodies:
                if b.regime != "fixed":
                    for p in b.nuxels:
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
    rt_env = report.get("runtime_env", {})
    lines = [
        "# Nuxel v0.5 — Bench 11 (Noisy / Non-Divisible Arithmetic Stress Test) 3-Seed Summary",
        "",
        f"- **Runtime Environment**: MuJoCo `{mj_ver}` (`{rt_env.get('mj_version_string', mj_ver)}`) on `{rt_env.get('platform', 'unknown')}` (`{rt_env.get('machine', 'unknown')}`, composite GT cache keys across suites).",
        "",
        "## 1. S_joint_full (%) Across All 6 Stress Suites (3-Seed Mean ± SD, N=48)",
        "",
        "| Condition | Clean4-Elastic | Round2 | Round2-Pad4 | Noisy1.5% | UnseenDx-Clean4 | UnseenIrregDx | Noisy1.5% E_arith (Valid N) | Direct E_quant (%) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for base_name, sp_map in sorted(agg.items()):
        row = [base_name]
        for sk in BENCH11_SUITES:
            if sk in sp_map:
                row.append(f"{sp_map[sk]['s_joint_full_mean']:.1f} ± {sp_map[sk]['s_joint_full_std']:.1f}")
            else:
                row.append("-")
        ea = sp_map.get("noisy15", {}).get("e_arithmetic_mean")
        vn = sp_map.get("noisy15", {}).get("e_arith_valid_total", 0)
        eq_all = sp_map.get("noisy15", {}).get("e_quant_all_mean")
        row.append("-" if ea is None else f"{ea:.2f}% ({vn}/144)")
        row.append("-" if eq_all is None else f"{eq_all:.3f}%")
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
            vp = f"{d.get('n_valid_pairs', d['n_clusters']*d['n_seeds'])}/{d.get('n_total_pairs', d['n_clusters']*d['n_seeds'])}"
            lines.append(
                f"| {label} | {d['kind']} | {d['n_clusters']} ({vp}) | {d['n_seeds']} | {d['diff']:+.2f} | [{d['ci95_lo']:+.2f}, {d['ci95_hi']:+.2f}] | {d['ci95_excludes_zero']} |"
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
                "e_arith_valid_total": int(sum(int(s.get("e_arith_valid_n", 0)) for s in summs)),
                "e_physical_mean": _ms("e_physical_mean_pct")[0],
                "e_quant_all_mean": _ms("e_quant_all_mean_pct")[0],
                "e_quant_twostage_all_mean": _ms("e_quant_twostage_all_mean_pct")[0],
                "e_quant_valid_subset_mean": _ms("e_quant_mean_pct")[0],
                "e_quant_mean": _ms("e_quant_mean_pct")[0],
                "e_quant_twostage_mean": _ms("e_quant_twostage_mean_pct")[0],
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

    # Persist compact per-world records for 100% reproducible independent CI & rollout audits (Astra P0-3)
    per_world_compact: dict[str, dict[str, list[dict]]] = {}
    keep_keys = (
        "id", "suite", "grammar_valid", "gravity_ok", "table_geom_ok", "csg_geometry_ok",
        "full_scene_geom_ok", "acc_material_5pct", "mujoco_stable", "gt_controlled_rollout_ok",
        "mujoco_diag", "s_joint_dyn", "s_joint_full", "e_arithmetic_pct", "e_physical_pct",
        "e_quant_pct", "e_quant_twostage_pct", "div_err_2pct", "codec_optimal_exact",
    )
    for base_name, sp_map in grouped_rows.items():
        for sk, sd_map in sp_map.items():
            for sd, rlist in sd_map.items():
                ck = f"{base_name}_seed{sd}"
                per_world_compact.setdefault(ck, {})[sk] = [{k: row.get(k) for k in keep_keys} for row in rlist]

    mj_ver_str = mj_ver
    try:
        import mujoco as _mj2
        mj_ver_str = _mj2.mj_versionString()
    except Exception:
        pass

    # Audit Original_Raw_NuxIR_GT, FullDecimal_GT, Frozen Noisy Oracle (historical training rounding), AND Decimal-Corrected Quotient Oracle (Astra P0-3 / P1-A)
    suite_oracle_ceilings = {}
    if verifier is not None:
        from experiments.eval_bench10 import evaluate_world_against_gt
        from nuxel.v05_stress import build_observed_quotient_world_and_calc
        for sk in BENCH11_SUITES:
            srecs = suites[sk]
            raw_pass = 0
            dec_oq_preds = []
            for r in srecs:
                probe_sig = tuple((o["probe_normal_n"], o["probe_dx_mm"]) for o in r["meta"]["objects"])
                r_e = dict(r)
                r_e["id"] = f"{sk}|{r['id']}|{r['world_hash']}|{r['meta']['gravity_z']}|{probe_sig}|{mj_ver}"
                w_raw = NuxelWorld.from_nuxir((r.get("nuxir_json") or r["physir_json"]), fmt="json")
                ev_raw = evaluate_world_against_gt(
                    w_raw, gt_record=r_e, verifier=verifier, gt_rollout_cache=gt_cache,
                )
                raw_pass += int(bool(ev_raw["s_joint_full"]))
                w_dec_q, _, _ = build_observed_quotient_world_and_calc(w_raw, r["meta"], r["obs_measurements"])
                dec_oq_preds.append({
                    "id": r["id"],
                    "archetype": r["archetype"],
                    "prediction": encode_world_codec(w_dec_q, "full_decimal", canonicalize=True),
                })
            fd_preds = [{"id": r["id"], "archetype": r["archetype"], "prediction": r["targets"]["full_decimal"]} for r in srecs]
            ev_fd = evaluate_bench11_suite(fd_preds, srecs, codec="full_decimal", suite_name=sk, verifier=verifier, expect_calc=False, gt_rollout_cache=gt_cache, mj_version=mj_ver)
            oq_preds = [{"id": r["id"], "archetype": r["archetype"], "prediction": r["obs_oracle_full_decimal"]} for r in srecs]
            ev_oq_frozen = evaluate_bench11_suite(oq_preds, srecs, codec="full_decimal", suite_name=sk, verifier=verifier, expect_calc=False, gt_rollout_cache=gt_cache, mj_version=mj_ver)
            ev_oq_dec = evaluate_bench11_suite(dec_oq_preds, srecs, codec="full_decimal", suite_name=sk, verifier=verifier, expect_calc=False, gt_rollout_cache=gt_cache, mj_version=mj_ver)
            suite_oracle_ceilings[sk] = {
                "raw_nuxir_gt_s_joint_full_pct": round(100.0 * raw_pass / max(len(srecs), 1), 2),
                "raw_nuxir_gt_pass_n": int(raw_pass),
                "full_decimal_gt_s_joint_full_pct": round(ev_fd["summary"]["s_joint_full_pct"], 2),
                "frozen_noisy_quotient_oracle_s_joint_full_pct": round(ev_oq_frozen["summary"]["s_joint_full_pct"], 2),
                "frozen_noisy_quotient_oracle_codec_opt_pct": round(ev_oq_frozen["summary"]["codec_optimal_exact_pct"], 2),
                "decimal_corrected_quotient_oracle_s_joint_full_pct": round(ev_oq_dec["summary"]["s_joint_full_pct"], 2),
                "decimal_corrected_quotient_oracle_codec_opt_pct": round(ev_oq_dec["summary"]["codec_optimal_exact_pct"], 2),
                "decimal_corrected_quotient_oracle_mat5_pct": round(ev_oq_dec["summary"]["acc_material_5pct"], 2),
            }

    report = {
        "benchmark": "bench11_v05_noisy_arithmetic",
        "mujoco_version": mj_ver,
        "runtime_env": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": sys.version.split()[0],
            "mj_version_string": mj_ver_str,
        },
        "suite_oracle_ceilings": suite_oracle_ceilings,
        "multi_seed_summary": multi_seed_summary,
        "multi_seed_cf": multi_seed_cf,
        "cf_diagnostic_baselines": cf_diag,
        "clustered_paired_diff_ci95": diffs,
        "per_condition": per_cond,
        "per_condition_cf": per_cond_cf,
        "per_world_rows": per_world_compact,
    }
    (out_dir / "bench11_v05_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    plot_bench11_figure_and_summary(out_dir, report)
    print(f"Saved Bench 11 results and summary to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
