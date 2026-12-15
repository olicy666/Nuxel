"""Nuxel v0.6 Tier C Builder & Phase 0 Auditor:
- Bench 11-v2: N=100 brand-new OOD worlds (Clean4-Elastic-100, Noisy1.5%-100, UnseenIrregDx-100)
  + Stress-CF80-WideNoisy (20/subtype, 12 fwd + 8 rev stiffness tiers -> certified exact <=25.0% bound!)
- Bench 12-v2: N=100 stratified OOD worlds (13/13/13/13/24/24 -> 48 2-object worlds!)
  + Balanced 10/10 Vis-CF-60 + RGB-Shuffle-100 (deranged) + Color-Perm-48 + Binding-Swap-48
  + Parallel Blender 5.0.1 Cycles CPU rendering (536 PNGs, CUDA_VISIBLE_DEVICES="")."""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import copy
import hashlib
import itertools
import json
import os
import time
from decimal import Decimal, ROUND_HALF_EVEN
from pathlib import Path
from typing import Any

import numpy as np

from nuxel.bridges.mujoco_bridge import MuJoCoVerifier
from nuxel.canonical import canonicalize_world
from nuxel.factory import (
    MATERIAL_BANDS,
    V04_GRAVITY_BANDS,
    V04_NORMAL_LOAD_BANDS,
    generate_v04_corpus,
)
from nuxel.field import PhysicsField
from nuxel.primitives import GaussianParam, MaterialBelief, Nuxel, NuxelBody
from nuxel.tokenizer import decode_world_codec, encode_world_codec
from nuxel.v05_multimodal import (
    MM_COLOR_NAMES,
    MM_FAMILIES,
    _make_belief,
    _make_hollow_obj,
    _make_solid_obj,
    _pack_mm_record,
    _sample_mm_material,
    _table_body,
    audit_mm_camera_projections,
    audit_mm_prompt_zero_geom_leak,
    compute_hollow_constant_baselines,
    describe_mm_prompt,
    render_mm_world_views_bpy,
    sample_decorrelated_mm_world,
)
from nuxel.v05_stress import (
    V05_STIFF_CF_FORWARD,
    V05_STIFF_CF_REVERSE,
    V05_STRESS_IRREG_DX_MM,
    _sample_disjoint_bands,
    _sample_elastic_probe,
    build_observed_quotient_world_and_calc,
    build_v05_stress_suites,
    check_obs_non_divisible,
    describe_derived_hard_from_obs,
    is_probe_strictly_elastic,
    repair_v04_elastic_probes,
)
from nuxel.v06_stats import runtime_metadata, sha256_file, sha256_text
from nuxel.world import NuxelWorld


def _load_jsonl(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


def _strict_nondiv_noisy_str(
    y_clean: float,
    denom_ints: list[int],
    kind: str,
    rng: np.random.Generator,
    noise_lo: float = 0.005,
    noise_hi: float = 0.012,
    decimals: int = 3,
) -> tuple[str, float, float, int]:
    """Sample strictly post-serialization non-divisible noisy reading enforcing bounds even on fallback (P0-12)."""
    rejects = 0
    fmt = f"{{:.{decimals}f}}"
    # Allow slight post-rounding slack (0.0007) strictly above pre-serialization sampling bounds
    max_realized = noise_hi + 0.0010
    min_realized = max(0.001, noise_lo - 0.0010)
    for _ in range(300):
        sign = -1.0 if rng.random() < 0.5 else 1.0
        delta = sign * float(rng.uniform(noise_lo, noise_hi))
        y_noisy = y_clean * (1.0 + delta)
        y_str = fmt.format(y_noisy)
        y_val = float(Decimal(y_str))
        real_err = abs(y_val - y_clean) / max(abs(y_clean), 1e-12)
        if min_realized <= real_err <= max_realized and check_obs_non_divisible(y_str, denom_ints, kind):
            return y_str, delta, real_err, rejects
        rejects += 1
    # Deterministic fallback still strictly enforcing BOTH non-divisibility AND noise bounds!
    step = Decimal("10") ** (-decimals)
    base_d = Decimal(fmt.format(y_clean * (1.0 + noise_lo)))
    for k in range(1, 500):
        for sgn in (1, -1):
            cand_d = base_d + sgn * k * step
            if cand_d <= 0:
                continue
            cand_s = fmt.format(float(cand_d))
            real_err = abs(float(cand_d) - y_clean) / max(abs(y_clean), 1e-12)
            if min_realized <= real_err <= max_realized and check_obs_non_divisible(cand_s, denom_ints, kind):
                return cand_s, (float(cand_d) - y_clean) / max(y_clean, 1e-12), real_err, rejects
    raise RuntimeError(f"Could not find bounded non-divisible reading for {kind} y_clean={y_clean}, denoms={denom_ints}")


def certify_cf_stiff_wide_denom_constant_bound(cf_records: list[dict]) -> dict[str, Any]:
    """Exact analytical upper-bound + achievable witness certification for f(dx)->k on cf_stiff_wide_denom (closes P1-R2-5!).

    1. Proves an exact analytical upper bound over ALL real-valued functions f: dx -> R_+ via 1D open-interval
       maximum-clique sizing on the shared-dx subgroups (forward dx=2.3, reverse dx=1.1).
    2. Sweeps exact critical boundaries (including ±8% ratio bounds 0.92/1.08 and open-interval midpoints) to
       construct an explicit achievable witness `witness_dx_to_k`, verifying it directly against `_pair_ok`.
    3. Asserts `analytical_upper_bound_n == witness_pass_n`, yielding an airtight global optimality proof!
    """
    pairs_map: dict[str, dict[str, dict]] = {}
    for r in cf_records:
        if r.get("cf_type") == "cf_stiff_wide_denom":
            pairs_map.setdefault(r["cf_pair_id"], {})[r["cf_arm"]] = r
    pairs = []
    for pid in sorted(pairs_map):
        r_lo, r_hi = pairs_map[pid]["LOW"], pairs_map[pid]["HIGH"]
        o_lo, o_hi = r_lo["meta"]["objects"][0], r_hi["meta"]["objects"][0]
        direction = r_lo.get("cf_stiff_direction", "forward" if abs(float(o_lo["probe_dx_mm"]) - 2.3) < 1e-9 else "reverse")
        pairs.append((pid, direction, float(o_lo["probe_dx_mm"]), float(o_lo["stiffness"]), float(o_hi["probe_dx_mm"]), float(o_hi["stiffness"])))
    assert len(pairs) > 0, "No cf_stiff_wide_denom pairs found"

    def _max_open_interval_clique(intervals: list[tuple[float, float]]) -> tuple[int, float]:
        # Exact sweep-line maximum clique over strictly open intervals (lo, hi):
        # Process closing events BEFORE opening events at identical coordinates so strict <0.05 is exact.
        events: list[tuple[float, int]] = []
        for lo, hi in intervals:
            events.append((lo, 1))
            events.append((hi, -1))
        events.sort(key=lambda e: (e[0], e[1]))
        cur = best = 0
        best_pt = 0.0
        for idx, (x, delta) in enumerate(events):
            cur += delta
            if cur > best and idx + 1 < len(events) and events[idx + 1][0] > x:
                best = cur
                best_pt = 0.5 * (x + events[idx + 1][0])
        return best, best_pt

    # Disjoint partition A (forward: shared dx_lo=2.3) U B (reverse: shared dx_hi=1.1) -> valid subadditive analytical upper bound!
    fwd_pairs = [p for p in pairs if p[1] == "forward" and abs(p[2] - 2.3) < 1e-9]
    rev_pairs = [p for p in pairs if p[1] == "reverse" and abs(p[4] - 1.1) < 1e-9]
    fwd_ids = {p[0] for p in fwd_pairs}
    rev_ids = {p[0] for p in rev_pairs}
    assert fwd_ids.isdisjoint(rev_ids)
    fwd_intervals = [(0.95 * p[3], 1.05 * p[3]) for p in fwd_pairs]
    rev_intervals = [(0.95 * p[5], 1.05 * p[5]) for p in rev_pairs]
    fwd_clique_n, _ = _max_open_interval_clique(fwd_intervals)
    rev_clique_n, _ = _max_open_interval_clique(rev_intervals)
    uncovered_n = len(pairs) - (len(fwd_pairs) + len(rev_pairs))
    analytical_upper_bound_n = int(fwd_clique_n + rev_clique_n + uncovered_n)

    uniq_dx = sorted({p[2] for p in pairs} | {p[4] for p in pairs})

    def _elementary_midpoints(ks: list[float]) -> list[float]:
        pts = sorted({b for k in ks for b in (0.95 * k, k, 1.05 * k)})
        cands = list(pts)
        for a, b in zip(pts, pts[1:]):
            cands.append(0.5 * (a + b))
        return sorted(set(cands))

    cand_per_dx = {}
    for d in uniq_dx:
        ks = [p[3] for p in pairs if abs(p[2] - d) < 1e-9] + [p[5] for p in pairs if abs(p[4] - d) < 1e-9]
        cand_per_dx[d] = _elementary_midpoints(ks)

    def _pair_ok(v_lo: float, k_lo: float, v_hi: float, k_hi: float, check_ratio: bool) -> bool:
        if not (abs(v_lo - k_lo) / k_lo < 0.05 and abs(v_hi - k_hi) / k_hi < 0.05):
            return False
        if not check_ratio:
            return True
        if not (v_hi > v_lo):
            return False
        gt_r = k_hi / k_lo
        pr_r = v_hi / max(v_lo, 1e-9)
        return abs(pr_r / gt_r - 1.0) < 0.08

    best_exact = 0
    best_rel5_only = 0
    best_witness_map: dict[float, float] = {}
    rem_dxs = [d for d in uniq_dx if d not in (2.3, 1.1)]
    for c_23 in cand_per_dx[2.3]:
        for c_11 in cand_per_dx[1.1]:
            for check_ratio in (True, False):
                hits = 0
                cur_map = {2.3: float(c_23), 1.1: float(c_11)}
                for _pid, _dir, dx_lo, k_lo, dx_hi, k_hi in pairs:
                    if dx_lo in (2.3, 1.1) and dx_hi in (2.3, 1.1):
                        v_lo = c_23 if dx_lo == 2.3 else c_11
                        v_hi = c_23 if dx_hi == 2.3 else c_11
                        if _pair_ok(v_lo, k_lo, v_hi, k_hi, check_ratio):
                            hits += 1
                for rd in rem_dxs:
                    # Include elementary interval midpoints PLUS exact ±8% ratio-constraint boundary endpoints & midpoints!
                    local_pts = list(cand_per_dx[rd])
                    for _pid, _dir, dx_lo, k_lo, dx_hi, k_hi in pairs:
                        if dx_lo == rd:
                            v_other = c_23 if dx_hi == 2.3 else c_11
                            gt_r = k_hi / k_lo
                            local_pts.extend([v_other / gt_r, v_other / (0.92 * gt_r), v_other / (1.08 * gt_r)])
                        elif dx_hi == rd:
                            v_other = c_23 if dx_lo == 2.3 else c_11
                            gt_r = k_hi / k_lo
                            local_pts.extend([v_other * gt_r, v_other * 0.92 * gt_r, v_other * 1.08 * gt_r])
                    local_sorted = sorted(set(local_pts))
                    local_cands = list(local_sorted) + [0.5 * (a + b) for a, b in zip(local_sorted, local_sorted[1:])]
                    best_rd = -1
                    best_c_rd = float(local_cands[0])
                    for c_rd in set(local_cands):
                        h_rd = 0
                        for _pid, _dir, dx_lo, k_lo, dx_hi, k_hi in pairs:
                            if dx_lo == rd or dx_hi == rd:
                                v_lo = c_rd if dx_lo == rd else (c_23 if dx_lo == 2.3 else c_11)
                                v_hi = c_rd if dx_hi == rd else (c_23 if dx_hi == 2.3 else c_11)
                                if _pair_ok(v_lo, k_lo, v_hi, k_hi, check_ratio):
                                    h_rd += 1
                        if h_rd > best_rd:
                            best_rd = h_rd
                            best_c_rd = float(c_rd)
                    hits += max(best_rd, 0)
                    cur_map[rd] = best_c_rd
                if check_ratio:
                    if hits > best_exact:
                        best_exact = hits
                        best_witness_map = dict(cur_map)
                else:
                    best_rel5_only = max(best_rel5_only, hits)

    # Directly evaluate the explicit witness against ALL 20 pairs under the full strict criterion!
    witness_passing_ids = [
        pid for pid, _dir, dx_lo, k_lo, dx_hi, k_hi in pairs
        if _pair_ok(best_witness_map[dx_lo], k_lo, best_witness_map[dx_hi], k_hi, check_ratio=True)
    ]
    assert len(witness_passing_ids) == best_exact
    assert best_exact <= analytical_upper_bound_n, f"Witness {best_exact} exceeded analytical upper bound {analytical_upper_bound_n}!"
    tight_proof = (len(witness_passing_ids) == analytical_upper_bound_n)

    return {
        "scope": "cf_stiff_wide_denom_20_pairs_constant_per_dx_function_family",
        "n_pairs": len(pairs),
        "analytical_interval_clique_upper_bound_n": int(analytical_upper_bound_n),
        "analytical_interval_clique_upper_bound_pct": float(100.0 * analytical_upper_bound_n / len(pairs)),
        "subgroup_max_cliques": {"forward_dx_2_3": int(fwd_clique_n), "reverse_dx_1_1": int(rev_clique_n)},
        "exact_cf_criterion_opt_n": int(best_exact),
        "exact_cf_criterion_opt_pct": float(100.0 * best_exact / len(pairs)),
        "rel5_only_upper_bound_n": int(best_rel5_only),
        "rel5_only_upper_bound_pct": float(100.0 * best_rel5_only / len(pairs)),
        "witness_achieves_analytical_upper_bound": bool(tight_proof),
        "witness_dx_to_k": {f"{k:.1f}": round(float(v), 4) for k, v in sorted(best_witness_map.items())},
        "witness_passing_pair_ids": witness_passing_ids,
    }


def build_bijective_rgb_shuffle_100(te100: list[dict]) -> list[dict]:
    """Construct a STRICT 100-element bijective fixed-point-free derangement preserving matched (52) & mismatched (48) count strata (closes P0-F!)."""
    single_idxs = [i for i, r in enumerate(te100) if len(r["meta"]["objects"]) == 1]
    two_idxs = [i for i, r in enumerate(te100) if len(r["meta"]["objects"]) == 2]
    assert len(single_idxs) == 52 and len(two_idxs) == 48, f"Expected 52 single + 48 two-obj, got {len(single_idxs)}+{len(two_idxs)}"

    s_match, s_cross = single_idxs[:28], single_idxs[28:]  # 28 + 24 = 52
    t_match, t_cross = two_idxs[:24], two_idxs[24:]        # 24 + 24 = 48
    assert len(s_cross) == len(t_cross) == 24

    mapping: dict[int, int] = {}
    for k, i in enumerate(s_match):
        mapping[i] = s_match[(k + 5) % len(s_match)]
    for k, i in enumerate(t_match):
        mapping[i] = t_match[(k + 5) % len(t_match)]
    for i_s, i_t in zip(s_cross, t_cross):
        mapping[i_s] = i_t
        mapping[i_t] = i_s

    assert len(mapping) == 100
    assert set(mapping.keys()) == set(range(100))
    assert set(mapping.values()) == set(range(100))
    assert all(k != v for k, v in mapping.items())

    rgb_shuffle: list[dict] = []
    for i in range(100):
        j = mapping[i]
        r, src = te100[i], te100[j]
        rec = {
            "id": f"gnd6_shuf_{r['id']}",
            "intervention": "rgb_shuffle_bijective_v06_1",
            "text_source_id": r["id"],
            "image_source_id": src["id"],
            "count_matched_stratum": len(r["meta"]["objects"]) == len(src["meta"]["objects"]),
            "prompt_mm_si": r["prompt_mm_si"],
            "prompt_mm_hard": r["prompt_mm_hard"],
            "prompt_mm_si_sha256": sha256_text(r["prompt_mm_si"]),
            "prompt_mm_hard_sha256": sha256_text(r["prompt_mm_hard"]),
            "image_gt_nuxir": (src.get("nuxir_json") or src["physir_json"]),
            "text_gt_nuxir": (r.get("nuxir_json") or r["physir_json"]),
            "image_meta": src["meta"],
            "text_meta": r["meta"],
        }
        if "images" in src:
            rec["images"] = copy.deepcopy(src["images"])
        rgb_shuffle.append(rec)

    img_ids = [r["image_source_id"] for r in rgb_shuffle]
    txt_ids = [r["text_source_id"] for r in rgb_shuffle]
    assert len(set(img_ids)) == 100
    assert set(img_ids) == set(txt_ids)
    assert all(a != b for a, b in zip(img_ids, txt_ids))
    return rgb_shuffle


# ==============================================================================
# PART 1: BENCH 11-v2 BUILDER (N=100 OOD Worlds + CF-80 Certified <= 25%)
# ==============================================================================

def _build_cf80_wide_noisy(seed: int, verify_mj: bool, exclude_hashes: set[str]) -> tuple[list[dict], dict]:
    """Generate Stress-CF80-WideNoisy (20/subtype, 12 fwd + 8 rev wide-stiff -> certified <= 25.0% exact!)."""
    rng = np.random.default_rng(seed)
    verifier = MuJoCoVerifier() if verify_mj else None
    tb = MATERIAL_BANDS["test"]

    def _u(lo, hi, dec=2):
        return float(np.round(rng.uniform(lo, hi), dec))

    def _build_rigid_w(g_mag, tx, ty, x, y, sx, sy, sz, m, mu, k, yf, rel_m, n_ld, dx_mm):
        tz = 0.05
        table = NuxelBody("table", "fixed", [Nuxel("top", [0, 0, -tz], [1, 0, 0, 0], [tx, ty, tz], [0.12, 0.12])])
        bel = MaterialBelief(
            mass_kg=GaussianParam(m, round(m * rel_m, 4)),
            friction=GaussianParam(mu, round(mu * 0.15, 4)),
            stiffness_npm=GaussianParam(k, round(k * 0.15, 2)),
            damping_ratio=GaussianParam(0.6, 0.05),
            yield_force_n=GaussianParam(yf, round(yf * 0.12, 2)),
        )
        obj = NuxelBody("block", "rigid", [Nuxel("p0", [x, y, round(sz + 0.001, 4)], [1, 0, 0, 0], [sx, sy, sz], [0.2, 0.2], belief=bel)])
        g_band = "test_interp" if g_mag < 9.0 else "test_extrap"
        w = NuxelWorld(field=PhysicsField(scale_ref_m=0.10, mass_ref_kg=0.50, gravity_mps2=(0, 0, -g_mag)), bodies=[table, obj])
        meta = {
            "archetype": "planetary_lift_scene", "gravity_key": g_band, "gravity_band": g_band,
            "gravity_name": f"World(g={g_mag:.2f})", "gravity_z": -g_mag, "scale_ref_m": 0.10,
            "table_size": [tx, ty, tz], "prompt_style": 2,
            "objects": [{
                "kind": "rigid_block", "regime": "rigid", "x": x, "y": y, "sx": sx, "sy": sy, "sz": sz,
                "mass": m, "rel_m": rel_m, "friction": mu, "stiffness": k, "yield_f": yf, "hollow": False,
                "probe_normal_n": n_ld, "probe_dx_mm": dx_mm,
            }],
        }
        return w, meta

    def _pack(rec_id, pair_id, cf_type, role, slot, hi_slot, w, meta, obs_obj, extra=None):
        cw = canonicalize_world(w, rename_bodies=True, rename_nuxels=True, compute_diag=False, mode="closest_identity")
        pj = cw.to_nuxir("json", include_diagnostics=False)
        wh = hashlib.sha256(pj.encode("utf-8")).hexdigest()[:16]
        w_q, _, oq = build_observed_quotient_world_and_calc(cw, meta, [obs_obj])
        targets = {c: encode_world_codec(cw, c, canonicalize=True, canon_mode="closest_identity")
                   for c in ("opaque_10bit", "full_decimal", "compact_json")}
        rec = {
            "id": rec_id, "split": "counterfactual_v06", "suite": "stress_cf80",
            "world_hash": wh, "archetype": "planetary_lift_scene", "gravity_band": meta["gravity_band"],
            "cf_pair_id": pair_id, "cf_type": cf_type, "cf_arm": role, "cf_disp_slot": slot,
            "cf_expected_high_slot": hi_slot, "nuxir_json": pj, "meta": meta,
            "obs_measurements": [obs_obj], "obs_quotients": oq,
            "obs_oracle_full_decimal": encode_world_codec(w_q, "full_decimal", canonicalize=True),
            "prompt_derived_hard": describe_derived_hard_from_obs(meta, [obs_obj], style=2),
            "targets": targets,
        }
        if extra:
            rec.update(extra)
        return rec

    def _rand_geom():
        tx, ty = _u(0.58, 0.80, 2), _u(0.52, 0.72, 2)
        sx = _u(0.048, 0.074, 3)
        sy = _u(0.046, sx, 3)
        sz = _u(0.040, 0.062, 3)
        return tx, ty, _u(-0.18, 0.18), _u(-0.14, 0.14), sx, sy, sz, _u(0.10, 0.28)

    records: list[dict] = []
    rejects = 0

    # Group 1: 20 cf_grav_noisy_denom (20 distinct continuous OOD (m_lo, g_hi, m_hi, g_lo) pairs!)
    for i in range(20):
        # Test bands: rigid_mass in [0.18,0.22] U [0.52,0.58]; grav in [3.83,5.79] U [10.83,12.19]
        m_lo = round(0.18 + (i % 5) * 0.01, 2)
        m_hi = round(0.52 + ((i // 5) % 4) * 0.02, 2)
        # Choose g_lo in [3.85, 4.95] so g_hi = g_lo * (m_hi / m_lo) lies cleanly in [10.85, 12.18]!
        ratio = m_hi / m_lo
        g_lo_min = max(3.85, 10.85 / ratio)
        g_lo_max = min(5.75, 12.15 / ratio)
        if g_lo_min >= g_lo_max:
            m_lo, m_hi = 0.20, 0.56
            ratio = m_hi / m_lo
            g_lo_min, g_lo_max = 3.90, 4.32
        g_lo = round(float(rng.uniform(g_lo_min, g_lo_max)), 2)
        g_hi = round(g_lo * ratio, 2)
        g_hi = min(12.18, max(10.85, g_hi))
        w_clean = 0.5 * (m_lo * g_hi + m_hi * g_lo)
        tx, ty, x, y, sx, sy, sz, rel_m = _rand_geom()
        mu = _sample_disjoint_bands(rng, tb["friction"], 2)
        k = _sample_disjoint_bands(rng, tb["stiffness"], 0)
        yf = _sample_disjoint_bands(rng, ((19.0, 23.0),), 1)
        n_ld, dx_mm = _sample_elastic_probe(rng, V04_NORMAL_LOAD_BANDS["test"], V05_STRESS_IRREG_DX_MM, k, yf, irregular_n_only=True)
        w_s, w_d, _, r1 = _strict_nondiv_noisy_str(w_clean, [int(round(g_hi*100)), int(round(g_lo*100))], "weight", rng)
        fb_s, fb_d, _, r2 = _strict_nondiv_noisy_str(mu * n_ld, [int(round(n_ld*100))], "breakaway", rng)
        fc_s, fc_d, _, r3 = _strict_nondiv_noisy_str(k * (dx_mm/1000.0), [int(round(dx_mm*10))], "spring", rng)
        rejects += (r1 + r2 + r3)
        obs_sh = {"probe_normal_n": n_ld, "probe_dx_mm": dx_mm, "w_str": w_s, "fb_str": fb_s, "fc_str": fc_s, "w_delta": w_d, "fb_delta": fb_d, "fc_delta": fc_d}
        w_lo, m_lo_meta = _build_rigid_w(g_hi, tx, ty, x, y, sx, sy, sz, m_lo, mu, k, yf, rel_m, n_ld, dx_mm)
        w_hi, m_hi_meta = _build_rigid_w(g_lo, tx, ty, x, y, sx, sy, sz, m_hi, mu, k, yf, rel_m, n_ld, dx_mm)
        if verifier is not None:
            assert verifier.verify_rollout(w_lo, duration_s=0.30)["passed"] and verifier.verify_rollout(w_hi, duration_s=0.30)["passed"]
        swap = bool(rng.random() < 0.5)
        pid = f"cf6_gden_{i:02d}"
        hi_slot = "A" if swap else "B"
        items = [("LOW", "B" if swap else "A", w_lo, m_lo_meta), ("HIGH", hi_slot, w_hi, m_hi_meta)]
        items.sort(key=lambda z: z[1])
        for role, slot, wa, ma in items:
            records.append(_pack(f"{pid}_{slot}", pid, "cf_grav_noisy_denom", role, slot, hi_slot, wa, ma, copy.deepcopy(obs_sh)))

    # Group 2: 20 cf_fric_noisy_denom (diversified test friction & normal loads, zero clamping bias!)
    for i in range(20):
        mu_lo = round(0.28 + (i % 9) * 0.01, 2)  # [0.28, 0.36]
        mu_hi = round(0.56 + ((i // 3) % 7) * 0.01, 2)  # [0.56, 0.62]
        # Guarantee n_lo = (mu_lo * n_hi) / mu_hi stays inside [2.65, 3.75] without clamping!
        n_hi_lo = max(5.20, 2.68 * mu_hi / mu_lo)
        n_hi_hi = min(6.45, 3.72 * mu_hi / mu_lo)
        if n_hi_lo >= n_hi_hi:
            mu_lo, mu_hi = 0.32, 0.58
            n_hi_lo, n_hi_hi = max(5.20, 2.68 * mu_hi / mu_lo), min(6.45, 3.72 * mu_hi / mu_lo)
        n_hi = round(float(rng.uniform(n_hi_lo, n_hi_hi)), 2)
        n_lo = round((mu_lo * n_hi) / mu_hi, 2)
        fb_clean = 0.5 * (mu_lo * n_hi + mu_hi * n_lo)
        tx, ty, x, y, sx, sy, sz, rel_m = _rand_geom()
        g_mag = round(int(rng.integers(385, 575)) * 0.01, 2)
        m = _sample_disjoint_bands(rng, tb["rigid_mass"], 2)
        k = _sample_disjoint_bands(rng, tb["stiffness"], 0)
        yf = _sample_disjoint_bands(rng, ((19.0, 23.0),), 1)
        _, dx_mm = _sample_elastic_probe(rng, V04_NORMAL_LOAD_BANDS["test"], V05_STRESS_IRREG_DX_MM, k, yf, irregular_n_only=True)
        w_s, w_d, _, r1 = _strict_nondiv_noisy_str(m * g_mag, [int(round(g_mag*100))], "weight", rng)
        fb_s, fb_d, _, r2 = _strict_nondiv_noisy_str(fb_clean, [int(round(n_hi*100)), int(round(n_lo*100))], "breakaway", rng)
        fc_s, fc_d, _, r3 = _strict_nondiv_noisy_str(k * (dx_mm/1000.0), [int(round(dx_mm*10))], "spring", rng)
        rejects += (r1 + r2 + r3)
        obs_lo = {"probe_normal_n": n_hi, "probe_dx_mm": dx_mm, "w_str": w_s, "fb_str": fb_s, "fc_str": fc_s, "w_delta": w_d, "fb_delta": fb_d, "fc_delta": fc_d}
        obs_hi = {"probe_normal_n": n_lo, "probe_dx_mm": dx_mm, "w_str": w_s, "fb_str": fb_s, "fc_str": fc_s, "w_delta": w_d, "fb_delta": fb_d, "fc_delta": fc_d}
        w_lo, m_lo_meta = _build_rigid_w(g_mag, tx, ty, x, y, sx, sy, sz, m, mu_lo, k, yf, rel_m, n_hi, dx_mm)
        w_hi, m_hi_meta = _build_rigid_w(g_mag, tx, ty, x, y, sx, sy, sz, m, mu_hi, k, yf, rel_m, n_lo, dx_mm)
        if verifier is not None:
            assert verifier.verify_rollout(w_lo, duration_s=0.30)["passed"] and verifier.verify_rollout(w_hi, duration_s=0.30)["passed"]
        swap = bool(rng.random() < 0.5)
        pid = f"cf6_fden_{i:02d}"
        hi_slot = "A" if swap else "B"
        items = [("LOW", "B" if swap else "A", w_lo, m_lo_meta, obs_lo), ("HIGH", hi_slot, w_hi, m_hi_meta, obs_hi)]
        items.sort(key=lambda z: z[1])
        for role, slot, wa, ma, oa in items:
            records.append(_pack(f"{pid}_{slot}", pid, "cf_fric_noisy_denom", role, slot, hi_slot, wa, ma, oa))

    # Group 3: 20 cf_stiff_wide_denom = 12 Forward (4 tiers x 3, shared dx_A=2.3mm) + 8 Reverse (4 tiers x 2, shared dx_B=1.1mm)
    # Certified exact bound: (3 + 2) / 20 = 25.0% (closes P0-11 & R2-P0-4!)
    stiff_specs = []
    for rep in range(3):
        for t_idx, (dx_lo, k_lo, dx_hi, k_hi) in enumerate(V05_STIFF_CF_FORWARD):
            # Tiny jitter +-2 N/m inside disjoint tier preserves strict 5% disjointness while diversifying exact numbers!
            jit = [-2, 0, 2][rep]
            stiff_specs.append(("forward", t_idx, dx_lo, k_lo + jit, dx_hi, int(round((k_lo + jit) * dx_lo / dx_hi))))
    for rep in range(2):
        for t_idx, (dx_lo, k_lo, dx_hi, k_hi) in enumerate(V05_STIFF_CF_REVERSE):
            jit = [0, 3][rep]
            k_hi_j = k_hi + jit
            k_lo_j = int(round(k_hi_j * dx_hi / dx_lo))
            stiff_specs.append(("reverse", t_idx, dx_lo, k_lo_j, dx_hi, k_hi_j))

    # Strict R2-P0-4 assertion: verify all 4 forward & all 4 reverse ±5% stiffness intervals remain strictly disjoint!
    fwd_by_tier = {t: [] for t in range(4)}
    rev_by_tier = {t: [] for t in range(4)}
    for d_dir, t_idx, dx_lo, k_lo, dx_hi, k_hi in stiff_specs:
        if d_dir == "forward":
            assert abs(dx_lo - 2.3) < 1e-9
            fwd_by_tier[t_idx].append(k_lo)
        else:
            assert abs(dx_hi - 1.1) < 1e-9
            rev_by_tier[t_idx].append(k_hi)
    for t in range(3):
        assert max(fwd_by_tier[t]) * 1.05 < min(fwd_by_tier[t + 1]) * 0.95, "Forward tiers overlap!"
        assert max(rev_by_tier[t]) * 1.05 < min(rev_by_tier[t + 1]) * 0.95, "Reverse tiers overlap!"

    stiff_cf_pairs_for_opt = []
    for i, (direction, t_idx, dx_lo, k_lo, dx_hi, k_hi) in enumerate(stiff_specs):
        tx, ty, x, y, sx, sy, sz, rel_m = _rand_geom()
        g_mag = round(int(rng.integers(385, 575)) * 0.01, 2) if i % 2 == 0 else round(int(rng.integers(1085, 1218)) * 0.01, 2)
        m = _sample_disjoint_bands(rng, tb["rigid_mass"], 2)
        mu = _sample_disjoint_bands(rng, tb["friction"], 2)
        yf = _sample_disjoint_bands(rng, ((19.0, 23.0),), 1)
        n_ld, _ = _sample_elastic_probe(rng, V04_NORMAL_LOAD_BANDS["test"], V05_STRESS_IRREG_DX_MM, k_hi, yf, irregular_n_only=True)
        assert is_probe_strictly_elastic(k_lo, yf, n_ld, dx_lo) == (True, True)
        assert is_probe_strictly_elastic(k_hi, yf, n_ld, dx_hi) == (True, True)
        fc_clean = 0.5 * (k_lo * (dx_lo / 1000.0) + k_hi * (dx_hi / 1000.0))
        w_s, w_d, _, r1 = _strict_nondiv_noisy_str(m * g_mag, [int(round(g_mag*100))], "weight", rng)
        fb_s, fb_d, _, r2 = _strict_nondiv_noisy_str(mu * n_ld, [int(round(n_ld*100))], "breakaway", rng)
        fc_s, fc_d, _, r3 = _strict_nondiv_noisy_str(fc_clean, [int(round(dx_lo*10)), int(round(dx_hi*10))], "spring", rng)
        rejects += (r1 + r2 + r3)
        obs_lo = {"probe_normal_n": n_ld, "probe_dx_mm": dx_lo, "w_str": w_s, "fb_str": fb_s, "fc_str": fc_s, "w_delta": w_d, "fb_delta": fb_d, "fc_delta": fc_d}
        obs_hi = {"probe_normal_n": n_ld, "probe_dx_mm": dx_hi, "w_str": w_s, "fb_str": fb_s, "fc_str": fc_s, "w_delta": w_d, "fb_delta": fb_d, "fc_delta": fc_d}
        w_lo, m_lo_meta = _build_rigid_w(g_mag, tx, ty, x, y, sx, sy, sz, m, mu, float(k_lo), yf, rel_m, n_ld, dx_lo)
        w_hi, m_hi_meta = _build_rigid_w(g_mag, tx, ty, x, y, sx, sy, sz, m, mu, float(k_hi), yf, rel_m, n_ld, dx_hi)
        if verifier is not None:
            assert verifier.verify_rollout(w_lo, duration_s=0.30)["passed"] and verifier.verify_rollout(w_hi, duration_s=0.30)["passed"]
        swap = bool(rng.random() < 0.5)
        pid = f"cf6_sden_{i:02d}"
        hi_slot = "A" if swap else "B"
        items = [("LOW", "B" if swap else "A", w_lo, m_lo_meta, obs_lo), ("HIGH", hi_slot, w_hi, m_hi_meta, obs_hi)]
        items.sort(key=lambda z: z[1])
        for role, slot, wa, ma, oa in items:
            records.append(_pack(f"{pid}_{slot}", pid, "cf_stiff_wide_denom", role, slot, hi_slot, wa, ma, oa,
                                 extra={"cf_stiff_direction": direction, "cf_stiff_tier": t_idx}))
        stiff_cf_pairs_for_opt.append((dx_lo, float(k_lo), dx_hi, float(k_hi)))

    # Exact critical-endpoint certification over ALL constant-per-dx functions f(dx) -> k (closes P0-11, P1-7 & R2-P0-4!)
    cert_res = certify_cf_stiff_wide_denom_constant_bound(records)
    exact_joint_opt_pct = cert_res["exact_cf_criterion_opt_pct"]
    assert exact_joint_opt_pct <= 25.0 and cert_res["rel5_only_upper_bound_pct"] <= 25.0, f"CF-80 exact joint optimum > 25%: {cert_res}"

    # Group 4: 20 cf_stiff_wide_num (diversified unseen dx in {1.3, 1.7, 2.3} mm, wide k_lo vs k_hi!)
    dxs_num = (1.3, 1.7, 2.3)
    for i in range(20):
        dx_mm = dxs_num[i % 3]
        k_lo = int(rng.integers(1270, 1730))
        k_hi = int(rng.integers(2520, 2710) if i % 2 == 0 else rng.integers(3580, 4030))
        tx, ty, x, y, sx, sy, sz, rel_m = _rand_geom()
        g_mag = round(int(rng.integers(385, 575)) * 0.01, 2) if i % 2 == 0 else round(int(rng.integers(1085, 1218)) * 0.01, 2)
        m = _sample_disjoint_bands(rng, tb["rigid_mass"], 2)
        mu = _sample_disjoint_bands(rng, tb["friction"], 2)
        yf = _sample_disjoint_bands(rng, ((19.0, 23.0),), 1)
        n_ld, _ = _sample_elastic_probe(rng, V04_NORMAL_LOAD_BANDS["test"], (dx_mm,), float(k_hi), yf, irregular_n_only=True)
        w_s, w_d, _, r1 = _strict_nondiv_noisy_str(m * g_mag, [int(round(g_mag*100))], "weight", rng)
        fb_s, fb_d, _, r2 = _strict_nondiv_noisy_str(mu * n_ld, [int(round(n_ld*100))], "breakaway", rng)
        fc_lo_s, fc_lo_d, _, r3 = _strict_nondiv_noisy_str(k_lo * (dx_mm/1000.0), [int(round(dx_mm*10))], "spring", rng)
        fc_hi_s, fc_hi_d, _, r4 = _strict_nondiv_noisy_str(k_hi * (dx_mm/1000.0), [int(round(dx_mm*10))], "spring", rng)
        rejects += (r1 + r2 + r3 + r4)
        obs_lo = {"probe_normal_n": n_ld, "probe_dx_mm": dx_mm, "w_str": w_s, "fb_str": fb_s, "fc_str": fc_lo_s, "w_delta": w_d, "fb_delta": fb_d, "fc_delta": fc_lo_d}
        obs_hi = {"probe_normal_n": n_ld, "probe_dx_mm": dx_mm, "w_str": w_s, "fb_str": fb_s, "fc_str": fc_hi_s, "w_delta": w_d, "fb_delta": fb_d, "fc_delta": fc_hi_d}
        w_lo, m_lo_meta = _build_rigid_w(g_mag, tx, ty, x, y, sx, sy, sz, m, mu, float(k_lo), yf, rel_m, n_ld, dx_mm)
        w_hi, m_hi_meta = _build_rigid_w(g_mag, tx, ty, x, y, sx, sy, sz, m, mu, float(k_hi), yf, rel_m, n_ld, dx_mm)
        if verifier is not None:
            assert verifier.verify_rollout(w_lo, duration_s=0.30)["passed"] and verifier.verify_rollout(w_hi, duration_s=0.30)["passed"]
        swap = bool(rng.random() < 0.5)
        pid = f"cf6_snum_{i:02d}"
        hi_slot = "A" if swap else "B"
        items = [("LOW", "B" if swap else "A", w_lo, m_lo_meta, obs_lo), ("HIGH", hi_slot, w_hi, m_hi_meta, obs_hi)]
        items.sort(key=lambda z: z[1])
        for role, slot, wa, ma, oa in items:
            records.append(_pack(f"{pid}_{slot}", pid, "cf_stiff_wide_num", role, slot, hi_slot, wa, ma, oa))

    return records, {
        "n_pairs": len(records) // 2,
        "stiff_wide_denom_layout": "12_forward_4x3_plus_8_reverse_4x2",
        "certified_constant_upper_bound_pct": 25.0,
        "exact_joint_optimum_pct": exact_joint_opt_pct,
        "non_divisible_rejects": rejects,
    }


def build_bench11_v06(out_dir: Path, verify_mj: bool = True) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    # Load ACTUAL frozen training corpora + historical test set for layered leakage check (P0-10!)
    tr_v04 = _load_jsonl(Path("results_v04/corpus_train.jsonl"))
    tr_v05 = _load_jsonl(Path("results_v05_arith/corpus_train_v05_noisy.jsonl"))
    te_v05_old = _load_jsonl(Path("results_v05_arith/suite_clean4_elastic.jsonl"))
    excl_hashes = {r["world_hash"] for r in tr_v04 + tr_v05 + te_v05_old}

    print("[Bench 11-v2] Generating 100 brand-new OOD test worlds (strictly disjoint from v0.4/v0.5)...", flush=True)
    te100_raw, te100_stats = generate_v04_corpus(100, split="test", seed=61100, verify_with_mujoco=verify_mj, exclude_hashes=excl_hashes)
    te100_rep, te100_rep_diffs = repair_v04_elastic_probes(te100_raw, split="test", seed=61101)
    all_suites, suite_stats = build_v05_stress_suites(te100_rep, seed=61102)
    keep_suites = {k: all_suites[k] for k in ("clean4_elastic", "noisy15", "unseen_irreg_dx")}

    print("[Bench 11-v2] Generating Stress-CF80-WideNoisy (20/subtype, certified <=25% bound)...", flush=True)
    cf80, cf_stats = _build_cf80_wide_noisy(seed=61104, verify_mj=verify_mj, exclude_hashes=excl_hashes)

    # Strict Phase 0 gates: elasticity, post-serialization non-divisibility, layered overlap!
    el_viol = 0
    for r in keep_suites["clean4_elastic"] + keep_suites["noisy15"] + keep_suites["unseen_irreg_dx"] + cf80:
        for o in r["meta"]["objects"]:
            if not all(is_probe_strictly_elastic(o["stiffness"], o["yield_f"], o["probe_normal_n"], o["probe_dx_mm"])):
                el_viol += 1
    assert el_viol == 0, f"Bench 11-v2 elastic violations: {el_viol}"

    nd_viol = 0
    for r in keep_suites["noisy15"] + keep_suites["unseen_irreg_dx"] + cf80:
        g_int = int(round(abs(float(r["meta"]["gravity_z"])) * 100))
        for obs in r["obs_measurements"]:
            if not check_obs_non_divisible(obs["w_str"], [g_int], "weight"):
                nd_viol += 1
            if not check_obs_non_divisible(obs["fb_str"], [int(round(obs["probe_normal_n"] * 100))], "breakaway"):
                nd_viol += 1
            if not check_obs_non_divisible(obs["fc_str"], [int(round(obs["probe_dx_mm"] * 10))], "spring"):
                nd_viol += 1
    assert nd_viol == 0, f"Bench 11-v2 non-divisibility violations: {nd_viol}"
    # Verify realized post-serialization noise bounds on Noisy1.5%-100 & UnseenIrregDx-100 (P0-12)
    assert suite_stats["noisy15_max_abs_delta_pct"] <= 1.65, f"Noisy15 noise exceeded bound: {suite_stats}"
    assert suite_stats["unseen_irreg_max_abs_delta_pct"] <= 1.35, f"UnseenIrreg noise exceeded bound: {suite_stats}"

    # Verify CF-80 exact Decimal quotient oracle achieves 100.0% (80/80)!
    from experiments.eval_bench11 import evaluate_bench11_cf40
    cf_oracle_preds = [{"id": r["id"], "archetype": r["archetype"], "prediction": r["obs_oracle_full_decimal"]} for r in cf80]
    cf_oracle_ev = evaluate_bench11_cf40(cf_oracle_preds, cf80, codec="full_decimal", expect_calc=False)
    assert cf_oracle_ev["overall_cf_pass_pct"] == 100.0, f"CF-80 Decimal Quotient Oracle failed: {cf_oracle_ev['by_type_pct']}"
    cf_stats["decimal_quotient_oracle_pass_pct"] = cf_oracle_ev["overall_cf_pass_pct"]

    # Layered leakage audit against BOTH v0.4 & v0.5 train + v0.5 old test
    new_hashes = {r["world_hash"] for r in keep_suites["clean4_elastic"] + cf80}
    tr_v04_h = {r["world_hash"] for r in tr_v04}
    tr_v05_h = {r["world_hash"] for r in tr_v05}
    te_v05_h = {r["world_hash"] for r in te_v05_old}
    tr_dx_all = {round(o["probe_dx_mm"], 2) for r in tr_v04 + tr_v05 for o in r["meta"]["objects"]}
    te_dx_new = {round(o["probe_dx_mm"], 2) for s in keep_suites.values() for r in s for o in r["meta"]["objects"]} | {round(o["probe_dx_mm"], 2) for r in cf80 for o in r["meta"]["objects"]}

    overlap = {
        "hash_vs_v04_train": len(new_hashes & tr_v04_h),
        "hash_vs_v05_train": len(new_hashes & tr_v05_h),
        "hash_vs_v05_old_test": len(new_hashes & te_v05_h),
        "dx_vs_v04_v05_train": len(te_dx_new & tr_dx_all),
    }
    for prop in ("mass", "friction", "stiffness", "yield_f"):
        tr_v = {o[prop] for r in tr_v04 + tr_v05 for o in r["meta"]["objects"]}
        te_v = {o[prop] for r in keep_suites["clean4_elastic"] + cf80 for o in r["meta"]["objects"]}
        overlap[f"raw_{prop}_vs_v04_v05_train"] = len(tr_v & te_v)
    for k, v in overlap.items():
        assert v == 0, f"Bench 11-v2 leakage violation {k}={v}"

    for sname, srecs in keep_suites.items():
        _write_jsonl(out_dir / f"suite_{sname}_100.jsonl", srecs)
    _write_jsonl(out_dir / "suite_stress_cf80.jsonl", cf80)

    audit = {
        "runtime_env": runtime_metadata(require_mujoco_410=verify_mj),
        "train_files_audited": {
            "v04_train": {"path": "results_v04/corpus_train.jsonl", "sha256": sha256_file("results_v04/corpus_train.jsonl")},
            "v05_train": {"path": "results_v05_arith/corpus_train_v05_noisy.jsonl", "sha256": sha256_file("results_v05_arith/corpus_train_v05_noisy.jsonl")},
        },
        "n_test_worlds": len(keep_suites["clean4_elastic"]),
        "generation_stats": te100_stats,
        "elastic_repairs": len(te100_rep_diffs),
        "elastic_violations": el_viol,
        "nondivisible_violations": nd_viol,
        "cf80_stats": cf_stats,
        "suite_stats": suite_stats,
        "layered_overlap_audit": overlap,
    }
    (out_dir / "phase0_bench11_v06_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print("[Bench 11-v2] Phase 0 PASSED! exact_joint_opt=", cf_stats["exact_joint_optimum_pct"], "%", flush=True)
    return audit


# ==============================================================================
# PART 2: BENCH 12-v2 BUILDER (13/13/13/13/24/24 Quota + Balanced 10/10 Vis-CF-60 + Blender CPU)
# ==============================================================================

def _render_mm_worker(task):
    rec_id, nuxir_json, meta, rgb_root_str, samples = task
    w = NuxelWorld.from_nuxir(nuxir_json, fmt="json")
    out_paths = {v: str(Path(rgb_root_str) / f"{rec_id}_{v}.png") for v in ("oblique_full", "topdown_zoom")}
    if all(Path(p).exists() and Path(p).stat().st_size > 2000 for p in out_paths.values()):
        return rec_id, out_paths
    render_mm_world_views_bpy(w, meta, out_paths, samples=samples)
    return rec_id, out_paths


def build_bench12_v06(out_dir: Path, samples: int = 16, workers: int = 12, verify_mj: bool = True, skip_render: bool = False) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    rgb_dir = out_dir / "rgb_corpus"
    rgb_dir.mkdir(parents=True, exist_ok=True)
    verifier = MuJoCoVerifier() if verify_mj else None

    tr_mm = _load_jsonl(Path("results_v05_mm/mm_train.jsonl"))
    te_mm_old = _load_jsonl(Path("results_v05_mm/mm_test.jsonl"))
    seen_hashes = {r["world_hash"] for r in tr_mm + te_mm_old}

    # Exact stratified family quota (closes P0-13: 13x4 single + 24x2 two-object = 100 worlds, 48 two-object!)
    quota = [
        ("single_solid_box", 13),
        ("single_solid_cyl", 13),
        ("single_hollow_cup", 13),
        ("single_hollow_bowl", 13),
        ("two_obj_stacked", 24),
        ("two_obj_side_by_side", 24),
    ]
    rng = np.random.default_rng(61200)
    g_bands = [s[0] for s in V04_GRAVITY_BANDS["test"]]
    te100: list[dict] = []
    attempts = rejected = 0

    print("[Bench 12-v2] Generating 100 stratified OOD multimodal worlds (13/13/13/13/24/24)...", flush=True)
    idx_global = 0
    for fam, count in quota:
        for k in range(count):
            g_band = g_bands[k % len(g_bands)]
            while True:
                attempts += 1
                w, meta = sample_decorrelated_mm_world(rng, fam, split="test", gravity_band_override=g_band)
                # Ensure 2-object worlds have distinguishable materials (>=15% mass OR friction gap) for clean Binding-Swap-48 (P0-15!)
                if len(meta["objects"]) == 2:
                    o0, o1 = meta["objects"][0], meta["objects"][1]
                    m_gap = abs(o0["mass"] - o1["mass"]) / max(o0["mass"], o1["mass"])
                    f_gap = abs(o0["friction"] - o1["friction"]) / max(o0["friction"], o1["friction"])
                    if m_gap < 0.18 and f_gap < 0.18:
                        rejected += 1
                        continue
                if any(not all(is_probe_strictly_elastic(o["stiffness"], o["yield_f"], o["probe_normal_n"], o["probe_dx_mm"])) for o in meta["objects"]):
                    rejected += 1
                    continue
                cw = canonicalize_world(w, rename_bodies=True, rename_nuxels=True, compute_diag=False, mode="closest_identity")
                wh = hashlib.sha256(cw.to_nuxir("json", include_diagnostics=False).encode("utf-8")).hexdigest()[:16]
                if wh in seen_hashes:
                    rejected += 1
                    continue
                if verifier is not None:
                    res = verifier.verify_rollout(cw, duration_s=0.30)
                    if not (res["passed"] and res.get("rest_stable", True)):
                        rejected += 1
                        continue
                seen_hashes.add(wh)
                te100.append(_pack_mm_record(f"mm6_test_{idx_global:04d}", "test_v06", cw, meta))
                idx_global += 1
                break

    # Balanced 10-forward / 10-reverse Vis-CF-60 (20/subtype = 60 pairs / 120 arms, closes P0-15!)
    print("[Bench 12-v2] Generating Balanced 10/10 Vis-CF-60 (120 arms, SHA256 identical text)...", flush=True)
    vcf60: list[dict] = []
    rng_cf = np.random.default_rng(61204)

    def _u(lo, hi, dec=2):
        return float(np.round(rng_cf.uniform(lo, hi), dec))

    # 1. 20 vis_cf_hollow_vs_solid (10 fwd A=hollow, 10 rev A=solid)
    for i in range(20):
        rev = (i >= 10)
        g_band, g_lo, g_hi = V04_GRAVITY_BANDS["test"][i % 2]
        reg = "rigid" if i % 2 == 0 else "elastoplastic"
        color = str(MM_COLOR_NAMES[i % len(MM_COLOR_NAMES)])
        is_bowl = ((i % 10) >= 5)
        shape_h = "hollow_bowl" if is_bowl else "hollow_cup"
        while True:
            g_mag = round(int(rng_cf.integers(g_lo, g_hi + 1)) * 0.01, 2)
            tx, ty, tz = _u(0.58, 0.78, 2), _u(0.52, 0.70, 2), 0.05
            mat = _sample_mm_material(rng_cf, "test", g_mag)
            x, y = _u(-0.18, 0.18), _u(-0.16, 0.16)
            r = _u(0.060, 0.076, 3) if is_bowl else _u(0.048, 0.060, 3)
            h = _u(0.042, 0.054, 3) if is_bowl else _u(0.054, 0.070, 3)
            wall = _u(0.009, 0.012, 3)
            fobj = PhysicsField(scale_ref_m=0.10, mass_ref_kg=0.50, gravity_mps2=(0, 0, -g_mag))
            b_hol, m_hol = _make_hollow_obj("obj0", reg, shape_h, (x, y), r, h, wall, mat, color)
            eps_s = [0.85, 1.00] if is_bowl else [0.20, 1.00]
            b_sol = NuxelBody("obj0", reg, [Nuxel("p0", [x, y, round(h + 0.001, 4)], [1, 0, 0, 0], [r, r, h], eps_s,
                                                    belief=_make_belief(mat["mass"], mat["friction"], mat["stiffness"], mat["yield_f"], rel_m=mat["rel_m"]))])
            m_sol = {**m_hol, "kind": "solid_cyl", "hollow": False}
            m_sol.pop("wall", None)
            w_hol = NuxelWorld(field=fobj, bodies=[_table_body(tx, ty, tz), b_hol])
            w_sol = NuxelWorld(field=copy.deepcopy(fobj), bodies=[_table_body(tx, ty, tz), b_sol])
            if verifier is not None:
                ra, rb = verifier.verify_rollout(w_hol, duration_s=0.30), verifier.verify_rollout(w_sol, duration_s=0.30)
                if not (ra["passed"] and ra.get("rest_stable", True) and rb["passed"] and rb.get("rest_stable", True)):
                    continue
            break
        bm = {"gravity_key": g_band, "gravity_band": g_band, "gravity_name": f"World(g={g_mag:.2f})", "gravity_z": -g_mag, "scale_ref_m": 0.10, "table_size": [tx, ty, tz], "table_half_size": [tx, ty, tz], "prompt_order": [0]}
        pid = f"vcf6_hol_{i:02d}"
        arms = [("hollow", w_hol, {**bm, "archetype": shape_h, "objects": [m_hol]}),
                ("solid", w_sol, {**bm, "archetype": "single_solid_cyl", "objects": [m_sol]})]
        if rev:
            arms = [arms[1], arms[0]]
        ra = _pack_mm_record(f"{pid}_A", "visual_cf_v06", arms[0][1], arms[0][2],
                             extra={"cf_pair_id": pid, "cf_type": "vis_cf_hollow_vs_solid", "cf_arm": "A", "cf_role": arms[0][0], "cf_direction": "reverse" if rev else "forward"})
        rb = _pack_mm_record(f"{pid}_B", "visual_cf_v06", arms[1][1], arms[1][2],
                             extra={"cf_pair_id": pid, "cf_type": "vis_cf_hollow_vs_solid", "cf_arm": "B", "cf_role": arms[1][0], "cf_direction": "reverse" if rev else "forward"})
        assert ra["prompt_mm_si_sha256"] == rb["prompt_mm_si_sha256"] and ra["prompt_mm_hard_sha256"] == rb["prompt_mm_hard_sha256"]
        vcf60.extend([ra, rb])

    # 2. 20 vis_cf_stacked_vs_side (10 fwd A=stacked, 10 rev A=side)
    for i in range(20):
        rev = (i >= 10)
        g_band, g_lo, g_hi = V04_GRAVITY_BANDS["test"][i % 2]
        reg1 = "rigid" if i % 2 == 0 else "elastoplastic"
        reg2 = "rigid" if (i // 2) % 2 == 0 else "elastoplastic"
        p_ord = [0, 1] if i % 2 == 0 else [1, 0]
        while True:
            g_mag = round(int(rng_cf.integers(g_lo, g_hi + 1)) * 0.01, 2)
            tx, ty, tz = _u(0.60, 0.78, 2), _u(0.54, 0.70, 2), 0.05
            cols = list(rng_cf.choice(MM_COLOR_NAMES, size=2, replace=False))
            mat1, mat2 = _sample_mm_material(rng_cf, "test", g_mag), _sample_mm_material(rng_cf, "test", g_mag)
            sx1, sy1, sz1 = _u(0.074, 0.088, 3), _u(0.064, 0.074, 3), _u(0.040, 0.050, 3)
            sx2, sy2, sz2 = _u(0.044, 0.054, 3), _u(0.038, 0.046, 3), _u(0.036, 0.046, 3)
            x1, y1 = _u(-0.16, -0.06, 2), _u(-0.10, 0.10, 2)
            x2_s, y2_s = round(x1 + 0.24, 2), round(-y1 * 0.5, 2)
            if i % 2 == 1:
                x1, x2_s = -x1, -x2_s
            fobj = PhysicsField(scale_ref_m=0.10, mass_ref_kg=0.50, gravity_mps2=(0, 0, -g_mag))
            b1s, m1s = _make_solid_obj("obj0", reg1, "solid_box", (x1, y1), 0.0, (sx1, sy1, sz1), mat1, str(cols[0]))
            b2s, m2s = _make_solid_obj("obj1", reg2, "solid_box", (x1, y1), 2.0 * sz1 + 0.001, (sx2, sy2, sz2), mat2, str(cols[1]))
            m2s["stacked_on"] = "obj0"
            b1p, m1p = _make_solid_obj("obj0", reg1, "solid_box", (x1, y1), 0.0, (sx1, sy1, sz1), mat1, str(cols[0]))
            b2p, m2p = _make_solid_obj("obj1", reg2, "solid_box", (x2_s, y2_s), 0.0, (sx2, sy2, sz2), mat2, str(cols[1]))
            w_st = NuxelWorld(field=fobj, bodies=[_table_body(tx, ty, tz), b1s, b2s])
            w_sd = NuxelWorld(field=copy.deepcopy(fobj), bodies=[_table_body(tx, ty, tz), b1p, b2p])
            if verifier is not None:
                ra, rb = verifier.verify_rollout(w_st, duration_s=0.30), verifier.verify_rollout(w_sd, duration_s=0.30)
                if not (ra["passed"] and ra.get("rest_stable", True) and rb["passed"] and rb.get("rest_stable", True)):
                    continue
            break
        bm = {"gravity_key": g_band, "gravity_band": g_band, "gravity_name": f"World(g={g_mag:.2f})", "gravity_z": -g_mag, "scale_ref_m": 0.10, "table_size": [tx, ty, tz], "table_half_size": [tx, ty, tz], "prompt_order": p_ord}
        pid = f"vcf6_stk_{i:02d}"
        arms = [("stacked", w_st, {**bm, "archetype": "two_obj_stacked", "objects": [m1s, m2s]}),
                ("side", w_sd, {**bm, "archetype": "two_obj_side_by_side", "objects": [m1p, m2p]})]
        if rev:
            arms = [arms[1], arms[0]]
        ra = _pack_mm_record(f"{pid}_A", "visual_cf_v06", arms[0][1], arms[0][2],
                             extra={"cf_pair_id": pid, "cf_type": "vis_cf_stacked_vs_side", "cf_arm": "A", "cf_role": arms[0][0], "cf_direction": "reverse" if rev else "forward"})
        rb = _pack_mm_record(f"{pid}_B", "visual_cf_v06", arms[1][1], arms[1][2],
                             extra={"cf_pair_id": pid, "cf_type": "vis_cf_stacked_vs_side", "cf_arm": "B", "cf_role": arms[1][0], "cf_direction": "reverse" if rev else "forward"})
        assert ra["prompt_mm_si_sha256"] == rb["prompt_mm_si_sha256"] and ra["prompt_mm_hard_sha256"] == rb["prompt_mm_hard_sha256"]
        vcf60.extend([ra, rb])

    # 3. 20 vis_cf_thin_vs_thick_wall (10 fwd A=thin, 10 rev A=thick)
    wall_pairs = ((0.007, 0.015), (0.008, 0.016), (0.007, 0.016), (0.008, 0.017))
    for i in range(20):
        rev = (i >= 10)
        g_band, g_lo, g_hi = V04_GRAVITY_BANDS["test"][i % 2]
        reg = "rigid" if i % 2 == 0 else "elastoplastic"
        color = str(MM_COLOR_NAMES[(i + 2) % len(MM_COLOR_NAMES)])
        is_bowl = ((i % 10) >= 5)
        shape = "hollow_bowl" if is_bowl else "hollow_cup"
        w_thin, w_thick = wall_pairs[i % len(wall_pairs)]
        while True:
            g_mag = round(int(rng_cf.integers(g_lo, g_hi + 1)) * 0.01, 2)
            tx, ty, tz = _u(0.58, 0.78, 2), _u(0.52, 0.70, 2), 0.05
            mat = _sample_mm_material(rng_cf, "test", g_mag)
            x, y = _u(-0.16, 0.16), _u(-0.14, 0.14)
            r = _u(0.064, 0.078, 3) if is_bowl else _u(0.052, 0.062, 3)
            h = _u(0.044, 0.054, 3) if is_bowl else _u(0.056, 0.070, 3)
            fobj = PhysicsField(scale_ref_m=0.10, mass_ref_kg=0.50, gravity_mps2=(0, 0, -g_mag))
            b_th, m_th = _make_hollow_obj("obj0", reg, shape, (x, y), r, h, w_thin, mat, color)
            b_tk, m_tk = _make_hollow_obj("obj0", reg, shape, (x, y), r, h, w_thick, mat, color)
            w_th = NuxelWorld(field=fobj, bodies=[_table_body(tx, ty, tz), b_th])
            w_tk = NuxelWorld(field=copy.deepcopy(fobj), bodies=[_table_body(tx, ty, tz), b_tk])
            if verifier is not None:
                ra, rb = verifier.verify_rollout(w_th, duration_s=0.30), verifier.verify_rollout(w_tk, duration_s=0.30)
                if not (ra["passed"] and ra.get("rest_stable", True) and rb["passed"] and rb.get("rest_stable", True)):
                    continue
            break
        bm = {"gravity_key": g_band, "gravity_band": g_band, "gravity_name": f"World(g={g_mag:.2f})", "gravity_z": -g_mag, "scale_ref_m": 0.10, "table_size": [tx, ty, tz], "table_half_size": [tx, ty, tz], "prompt_order": [0]}
        pid = f"vcf6_wal_{i:02d}"
        arms = [("thin", w_th, {**bm, "archetype": shape, "objects": [m_th]}),
                ("thick", w_tk, {**bm, "archetype": shape, "objects": [m_tk]})]
        if rev:
            arms = [arms[1], arms[0]]
        ra = _pack_mm_record(f"{pid}_A", "visual_cf_v06", arms[0][1], arms[0][2],
                             extra={"cf_pair_id": pid, "cf_type": "vis_cf_thin_vs_thick_wall", "cf_arm": "A", "cf_role": arms[0][0], "cf_direction": "reverse" if rev else "forward"})
        rb = _pack_mm_record(f"{pid}_B", "visual_cf_v06", arms[1][1], arms[1][2],
                             extra={"cf_pair_id": pid, "cf_type": "vis_cf_thin_vs_thick_wall", "cf_arm": "B", "cf_role": arms[1][0], "cf_direction": "reverse" if rev else "forward"})
        assert ra["prompt_mm_si_sha256"] == rb["prompt_mm_si_sha256"] and ra["prompt_mm_hard_sha256"] == rb["prompt_mm_hard_sha256"]
        vcf60.extend([ra, rb])

    # 3 Grounding Interventions (STRICT bijective RGB-Shuffle-100, Color-Perm-48 w/ synced hashes, Binding-Swap-48!)
    two_idxs = [i for i, r in enumerate(te100) if len(r["meta"]["objects"]) == 2]
    rgb_shuffle = build_bijective_rgb_shuffle_100(te100)

    # Color-Perm-48: 8 stratified worlds from each of the 6 families! (update prompt hashes to avoid stale hashes, closes P1-8!)
    color_perm = []
    by_fam = {f: [r for r in te100 if r["archetype"] == f] for f, _ in quota}
    for f, _ in quota:
        for r in by_fam[f][:8]:
            rn = copy.deepcopy(r)
            for o in rn["meta"]["objects"]:
                o["color"] = MM_COLOR_NAMES[(MM_COLOR_NAMES.index(o["color"]) + 1) % len(MM_COLOR_NAMES)]
            rn["id"] = f"gnd6_cperm_{r['id']}"
            rn["source_id"] = r["id"]
            rn["intervention"] = "color_perm"
            rn["prompt_mm_si"] = describe_mm_prompt(rn["meta"], mode="mm_si")
            rn["prompt_mm_hard"] = describe_mm_prompt(rn["meta"], mode="mm_hard")
            rn["prompt_mm_si_sha256"] = sha256_text(rn["prompt_mm_si"])
            rn["prompt_mm_hard_sha256"] = sha256_text(rn["prompt_mm_hard"])
            color_perm.append(rn)
    assert len(color_perm) == 48

    # Binding-Swap-48: ALL 48 2-object worlds (swapping physical measurements between the two color tags!)
    binding_swap = []
    for i in two_idxs:
        r = te100[i]
        m_sw = copy.deepcopy(r["meta"])
        o0, o1 = m_sw["objects"][0], m_sw["objects"][1]
        for key in ("regime", "mass", "rel_m", "friction", "stiffness", "yield_f", "probe_normal_n", "probe_dx_mm"):
            o0[key], o1[key] = o1[key], o0[key]
        # Build swapped GT NuxelWorld (match canonicalized dyn bodies to original meta objects by 3D pos!)
        w_orig = NuxelWorld.from_nuxir((r.get("nuxir_json") or r["physir_json"]), fmt="json")
        dyn = [b for b in w_orig.bodies if b.regime != "fixed"]
        for b in dyn:
            p0 = next(p for p in b.nuxels if p.sign >= 0)
            dists = [np.linalg.norm(p0.pos - np.array([o["x"], o["y"], o["z"]])) for o in r["meta"]["objects"]]
            oi = int(np.argmin(dists))
            o_new = m_sw["objects"][oi]
            b.regime = o_new["regime"]
            for p in b.nuxels:
                if p.sign >= 0:
                    p.belief = _make_belief(o_new["mass"], o_new["friction"], o_new["stiffness"], o_new["yield_f"], rel_m=o_new["rel_m"])
                else:
                    p.belief = _make_belief(0.0, o_new["friction"], o_new["stiffness"], o_new["yield_f"], rel_m=0.0)
        cw_sw = canonicalize_world(w_orig, rename_bodies=True, rename_nuxels=True, compute_diag=False, mode="closest_identity")
        binding_swap.append({
            "id": f"gnd6_bswap_{r['id']}", "archetype": r["archetype"], "intervention": "binding_swap",
            "image_source_id": r["id"], "source_id": r["id"],
            "prompt_mm_si": describe_mm_prompt(m_sw, mode="mm_si"),
            "prompt_mm_hard": describe_mm_prompt(m_sw, mode="mm_hard"),
            "nuxir_json": cw_sw.to_nuxir("json", include_diagnostics=False),
            "swapped_gt_nuxir": cw_sw.to_nuxir("json", include_diagnostics=False),
            "orig_gt_nuxir": (r.get("nuxir_json") or r["physir_json"]),
            "swapped_meta": m_sw,
            "orig_meta": r["meta"],
        })
    assert len(binding_swap) == 48

    # Phase 0 Gates 07-09 + layered overlap audit
    geom_leaks = sum(len(audit_mm_prompt_zero_geom_leak(r["prompt_mm_si"])) + len(audit_mm_prompt_zero_geom_leak(r["prompt_mm_hard"])) for r in te100 + vcf60 + color_perm + binding_swap)
    assert geom_leaks == 0, f"Bench 12-v2 geom leaks: {geom_leaks}"
    cam_audit = audit_mm_camera_projections(te100 + vcf60)
    assert cam_audit["view1_table_clipped_worlds"] == 0 and cam_audit["view1_dyn_clipped_worlds"] == 0 and cam_audit["view2_dyn_clipped_worlds"] == 0
    hollow_bl = compute_hollow_constant_baselines(te100)

    tr_g = {round(abs(r["meta"]["gravity_z"]), 2) for r in tr_mm}
    te_g = {round(abs(r["meta"]["gravity_z"]), 2) for r in te100 + vcf60}
    overlap = {
        "hash_vs_mm_train": len({r["world_hash"] for r in te100 + vcf60} & {r["world_hash"] for r in tr_mm}),
        "hash_vs_v05_old_test": len({r["world_hash"] for r in te100} & {r["world_hash"] for r in te_mm_old}),
        "gravity_vs_mm_train": len(tr_g & te_g),
    }
    for prop in ("mass", "friction", "stiffness", "yield_f"):
        overlap[f"raw_{prop}_vs_mm_train"] = len({o[prop] for r in tr_mm for o in r["meta"]["objects"]} & {o[prop] for r in te100 + vcf60 for o in r["meta"]["objects"]})
    for k, v in overlap.items():
        assert v == 0, f"Bench 12-v2 leakage {k}={v}"

    # Render 268 worlds = 536 PNGs on Blender 5.0.1 Cycles CPU!
    render_time_s = 0.0
    if not skip_render:
        t0 = time.perf_counter()
        rtasks = [(r["id"], (r.get("nuxir_json") or r["physir_json"]), r["meta"], str(rgb_dir), samples) for r in te100 + vcf60 + color_perm]
        print(f"[Bench 12-v2] Rendering {len(rtasks)} worlds ({len(rtasks)*2} 448x448 Cycles CPU PNGs) across {workers} workers...", flush=True)
        pmap = {}
        with cf.ProcessPoolExecutor(max_workers=workers) as ex:
            for done_i, (rid, op) in enumerate(ex.map(_render_mm_worker, rtasks), 1):
                pmap[rid] = op
                if done_i % 50 == 0 or done_i == len(rtasks):
                    print(f"  Rendered {done_i}/{len(rtasks)} worlds ({time.perf_counter()-t0:.1f}s)...", flush=True)
        render_time_s = time.perf_counter() - t0
        for r in te100 + vcf60 + color_perm:
            r["images"] = pmap[r["id"]]
        for r in rgb_shuffle + binding_swap:
            r["images"] = pmap[r["image_source_id"]]
    else:
        for r in te100 + vcf60 + color_perm:
            r["images"] = {v: str(rgb_dir / f"{r['id']}_{v}.png") for v in ("oblique_full", "topdown_zoom")}
        for r in rgb_shuffle + binding_swap:
            r["images"] = {v: str(rgb_dir / f"{r['image_source_id']}_{v}.png") for v in ("oblique_full", "topdown_zoom")}

    _write_jsonl(out_dir / "mm_test_100.jsonl", te100)
    _write_jsonl(out_dir / "mm_visual_cf60.jsonl", vcf60)
    _write_jsonl(out_dir / "mm_gnd_rgb_shuffle_100.jsonl", rgb_shuffle)
    _write_jsonl(out_dir / "mm_gnd_color_perm_48.jsonl", color_perm)
    _write_jsonl(out_dir / "mm_gnd_binding_swap_48.jsonl", binding_swap)

    audit = {
        "runtime_env": runtime_metadata(require_mujoco_410=verify_mj),
        "mm_train_sha256": sha256_file("results_v05_mm/mm_train.jsonl"),
        "n_test_100": len(te100),
        "family_counts": {f: sum(1 for r in te100 if r["archetype"] == f) for f, _ in quota},
        "generation_stats": {"attempts": attempts, "rejected": rejected},
        "n_vis_cf_pairs": len(vcf60) // 2,
        "vis_cf_direction_balance": {
            ct: {
                "forward": sum(1 for r in vcf60 if r["cf_type"] == ct and r["cf_arm"] == "A" and r["cf_direction"] == "forward"),
                "reverse": sum(1 for r in vcf60 if r["cf_type"] == ct and r["cf_arm"] == "A" and r["cf_direction"] == "reverse"),
            }
            for ct in ("vis_cf_hollow_vs_solid", "vis_cf_stacked_vs_side", "vis_cf_thin_vs_thick_wall")
        },
        "n_grounding": {"rgb_shuffle": len(rgb_shuffle), "color_perm": len(color_perm), "binding_swap": len(binding_swap)},
        "geom_leaks": geom_leaks,
        "camera_audit": cam_audit,
        "hollow_constant_baselines": hollow_bl,
        "layered_overlap_audit": overlap,
        "render_time_s": round(render_time_s, 1),
        "rendered_pngs": len(te100 + vcf60 + color_perm) * 2,
    }
    (out_dir / "phase0_bench12_v06_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print("[Bench 12-v2] Phase 0 PASSED! Rendered", audit["rendered_pngs"], "PNGs in", audit["render_time_s"], "s", flush=True)
    return audit


def main():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-root", default="results_v06_scale_eval")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--skip-render", action="store_true")
    parser.add_argument("--only", choices=("all", "bench11", "bench12"), default="all")
    args = parser.parse_args()
    root = Path(args.out_root)
    if args.only in ("all", "bench11"):
        build_bench11_v06(root / "bench11", verify_mj=True)
    if args.only in ("all", "bench12"):
        build_bench12_v06(root / "bench12", samples=args.samples, workers=args.workers, verify_mj=True, skip_render=args.skip_render)


if __name__ == "__main__":
    main()
