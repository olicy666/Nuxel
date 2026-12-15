"""Bench 12 (v0.5) Multimodal Evaluator:
- Exact v0.4 strict `S_joint_dyn` & `S_joint_full` PLUS distinctly named visual-tolerance `S_joint_dyn_vis` / `S_joint_full_vis`.
- Explicit `invalid_parse_pct` and `unmatched_object_pct` alongside continuous 3D pos MAE/median, ext MAE, table ext MAE,
  Hollow F1/Precision/Recall (with resampled F1 inside bootstrap!), wall MAE, and Wall-Region Boundary SDF (%).
- Visual CF-24 evaluator (`vis_cf_hollow_vs_solid`, `vis_cf_stacked_vs_side`, `vis_cf_thin_vs_thick_wall`).
- 3 Visual Grounding Intervention evaluators (`RGB-Shuffle`, `Color-Permutation`, `Binding-Swap`).
- Pre-registered real Blender 5.0.1 Qualitative Reconstruction Gallery (`fig14_v05_multimodal_gallery.png`) including
  unseen Novel 3rd View (`novel_rear`) + quantitative Figure 13 (`fig13_v05_bench12_multimodal.png`) + `summary_bench12.md`.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment

from experiments.eval_bench10 import (
    _strip_seed_suffix,
    _world_oriented_extents,
    evaluate_prediction_str,
    gt_dynamic_objects_unquantized,
)
from experiments.eval_bench11 import REQUIRED_SEEDS, type_safe_clustered_paired_diff_ci
from nuxel.bridges.mujoco_bridge import MuJoCoVerifier
from nuxel.tokenizer import decode_world_codec
from nuxel.v05_multimodal import (
    compute_hollow_constant_baselines,
    compute_wall_region_sdf_agreement,
    extract_hollow_wall_m,
    render_mm_world_views_bpy,
)
from nuxel.world import NuxelWorld


VCF_TYPES = ("vis_cf_hollow_vs_solid", "vis_cf_stacked_vs_side", "vis_cf_thin_vs_thick_wall")
# Pre-registered fixed gallery scene IDs (covering cup, bowl, stacked, side-by-side — zero cherry-picking!)
PREREG_GALLERY_IDS = ("mm_test_0002", "mm_test_0003", "mm_test_0004", "mm_test_0005")


def _load_jsonl(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def hollow_f1_clustered_paired_diff_ci(
    seed_rows_a: dict[int, list[dict]],
    seed_rows_b: dict[int, list[dict]],
    expected_seeds: tuple[int, ...] = REQUIRED_SEEDS,
    n_boot: int = 10000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Bootstrap Hollow F1 difference by resampling world clusters and re-aggregating TP/FP/FN inside each resample (P1-6)."""
    sa, sb = tuple(sorted(seed_rows_a.keys())), tuple(sorted(seed_rows_b.keys()))
    if sa != sb or sa != tuple(sorted(expected_seeds)):
        raise ValueError(f"Mismatched seed sets in F1 bootstrap: {sa} vs {sb}")

    # Strict duplicate-ID and cross-seed ID-set validation (Astra P1-8)
    ref_ids = None
    for label, smap in (("A", seed_rows_a), ("B", seed_rows_b)):
        for sd in sa:
            id_list = [r["id"] for r in smap[sd]]
            if len(id_list) != len(set(id_list)):
                raise ValueError(f"Duplicate cluster IDs in {label} seed {sd}")
            id_set = set(id_list)
            if ref_ids is None:
                ref_ids = id_set
            elif id_set != ref_ids:
                raise ValueError(f"Inconsistent cluster IDs in {label} seed {sd}: {len(id_set)} vs {len(ref_ids)}")
    ids = sorted(ref_ids or ())
    if not ids:
        raise ValueError("Empty cluster ID set in Hollow F1 bootstrap")

    # Aggregate per-world (tp, fp, fn) across the 3 seeds for each system (pooled F1!)
    def _counts(smap):
        mat = []
        by_seed_id = {sd: {r["id"]: r for r in smap[sd]} for sd in sa}
        for cid in ids:
            tp = fp = fn = 0
            for sd in sa:
                row = by_seed_id[sd][cid]
                tp += int(row["hollow_tp"])
                fp += int(row["hollow_fp"])
                fn += int(row["hollow_fn"])
            mat.append((tp, fp, fn))
        return np.asarray(mat, dtype=float)

    ca, cb = _counts(seed_rows_a), _counts(seed_rows_b)
    def _f1(c):
        tp, fp, fn = c[..., 0], c[..., 1], c[..., 2]
        denom = 2.0 * tp + fp + fn
        return np.where(denom > 0, 100.0 * (2.0 * tp) / np.maximum(denom, 1e-9), 0.0)

    f1_a = float(_f1(ca.sum(axis=0)))
    f1_b = float(_f1(cb.sum(axis=0)))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ids), size=(n_boot, len(ids)))
    boots = _f1(ca[idx].sum(axis=1)) - _f1(cb[idx].sum(axis=1))
    lo, hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
    return {
        "n_clusters": len(ids),
        "n_seeds": len(sa),
        "n_valid_pairs": len(ids) * len(sa),
        "n_total_pairs": len(ids) * len(sa),
        "kind": "hollow_f1_pooled",
        "pooled_f1_a": round(f1_a, 3),
        "pooled_f1_b": round(f1_b, 3),
        "diff": f1_a - f1_b,
        "ci95_lo": lo,
        "ci95_hi": hi,
        "ci95_excludes_zero": bool(lo > 0.0 or hi < 0.0),
    }


def evaluate_mm_world_row(
    pred_str: str,
    gt_record: dict,
    codec: str,
    verifier: MuJoCoVerifier | None,
    gt_cache: dict,
    mj_ver: str,
) -> dict[str, Any]:
    """Evaluate one multimodal prediction on BOTH strict v0.4 metrics AND continuous 3D visual perception metrics."""
    r_eval = dict(gt_record)
    r_eval["id"] = f"mm|{gt_record['id']}|{gt_record['world_hash']}|{mj_ver}"
    ev = evaluate_prediction_str(
        pred_str, codec=codec, gt_record=r_eval, verifier=verifier, gt_rollout_cache=gt_cache, expect_calc=False,
    )
    ev["id"] = gt_record["id"]
    ev["archetype"] = gt_record["archetype"]

    gt_w = NuxelWorld.from_nuxir((gt_record.get("nuxir_json") or gt_record["physir_json"]), fmt="json")
    gt_dyn = [b for b in gt_w.bodies if b.regime != "fixed"]
    gt_tbl = next(b for b in gt_w.bodies if b.regime == "fixed").nuxels[0]
    gt_hollow_flags = [any(p.sign < 0 for p in b.nuxels) for b in gt_dyn]

    ev.update({
        "unmatched_objects": False,
        "vis_pos_err_mm": None,
        "vis_xy_err_mm": None,
        "vis_z_err_mm": None,
        "vis_ext_err_mm": None,
        "vis_table_ext_err_mm": None,
        "wall_err_mm": None,
        "wall_region_sdf_pct": None,
        "hollow_tp": 0,
        "hollow_fp": 0,
        "hollow_fn": sum(int(h) for h in gt_hollow_flags),
        "hollow_exact_world": False,
        "s_joint_dyn_vis": False,
        "s_joint_full_vis": False,
    })

    if not ev["grammar_valid"]:
        return ev

    pw = decode_world_codec(pred_str, codec=codec, strict=True)
    p_dyn = [b for b in pw.bodies if b.regime != "fixed"]
    p_tbls = [b for b in pw.bodies if b.regime == "fixed"]
    if p_tbls:
        ev["vis_table_ext_err_mm"] = float(np.linalg.norm(_world_oriented_extents(p_tbls[0].nuxels[0]) - _world_oriented_extents(gt_tbl)) * 1000.0)

    if len(p_dyn) != len(gt_dyn):
        ev["unmatched_objects"] = True
        ev["hollow_fp"] = sum(int(any(p.sign < 0 for p in b.nuxels)) for b in p_dyn)
        return ev

    # Hungarian matching by 3D outer solid center distance
    cost = np.zeros((len(gt_dyn), len(p_dyn)))
    for i, gb in enumerate(gt_dyn):
        gp = next(p for p in gb.nuxels if p.sign >= 0)
        for j, pb in enumerate(p_dyn):
            pp = next((p for p in pb.nuxels if p.sign >= 0), pb.nuxels[0])
            cost[i, j] = float(np.linalg.norm(pp.pos - gp.pos))
    ri, ci = linear_sum_assignment(cost)

    pos_errs, xy_errs, z_errs, ext_errs, wall_errs, wr_sdfs = [], [], [], [], [], []
    tp = fp = fn = 0
    for i, j in zip(ri, ci):
        gb, pb = gt_dyn[i], p_dyn[j]
        gp = next(p for p in gb.nuxels if p.sign >= 0)
        pp = next((p for p in pb.nuxels if p.sign >= 0), pb.nuxels[0])
        diff = pp.pos - gp.pos
        pos_errs.append(float(np.linalg.norm(diff) * 1000.0))
        xy_errs.append(float(np.linalg.norm(diff[:2]) * 1000.0))
        z_errs.append(float(abs(diff[2]) * 1000.0))
        ext_errs.append(float(np.linalg.norm(_world_oriented_extents(pp) - _world_oriented_extents(gp)) * 1000.0))

        gt_h = any(p.sign < 0 for p in gb.nuxels)
        pr_h = any(p.sign < 0 for p in pb.nuxels)
        if gt_h and pr_h:
            tp += 1
            gt_wall = extract_hollow_wall_m(gb)
            pr_wall = extract_hollow_wall_m(pb)
            if gt_wall is not None and pr_wall is not None:
                wall_errs.append(abs(pr_wall - gt_wall) * 1000.0)
                wr_sdfs.append(100.0 * compute_wall_region_sdf_agreement(pb, gb, gt_wall))
        elif gt_h and not pr_h:
            fn += 1
            gt_wall = extract_hollow_wall_m(gb)
            if gt_wall is not None:
                wr_sdfs.append(100.0 * compute_wall_region_sdf_agreement(pb, gb, gt_wall))
        elif (not gt_h) and pr_h:
            fp += 1

    ev["vis_pos_err_mm"] = float(np.mean(pos_errs))
    ev["vis_xy_err_mm"] = float(np.mean(xy_errs))
    ev["vis_z_err_mm"] = float(np.mean(z_errs))
    ev["vis_ext_err_mm"] = float(np.mean(ext_errs))
    ev["wall_err_mm"] = float(np.mean(wall_errs)) if wall_errs else None
    ev["wall_region_sdf_pct"] = float(np.mean(wr_sdfs)) if wr_sdfs else None
    ev["hollow_tp"], ev["hollow_fp"], ev["hollow_fn"] = tp, fp, fn
    ev["hollow_exact_world"] = bool(fp == 0 and fn == 0)

    # Distinctly named visual-resolution-calibrated joint success metrics (P0-6, Gate 10!)
    vis_dyn_geom = (max(pos_errs) < 25.0) and (max(ext_errs) < 15.0) and ev["hollow_exact_world"]
    vis_tbl_ok = (ev["vis_table_ext_err_mm"] is not None and ev["vis_table_ext_err_mm"] < 25.0)
    ev["s_joint_dyn_vis"] = bool(ev["grammar_valid"] and ev["gravity_ok"] and vis_dyn_geom and ev["acc_material_5pct"] and ev["mujoco_stable"])
    ev["s_joint_full_vis"] = bool(ev["s_joint_dyn_vis"] and vis_tbl_ok)
    return ev


def summarize_mm_rows(rows: list[dict]) -> dict[str, Any]:
    def _mean_nonnull(k):
        vs = [r[k] for r in rows if r.get(k) is not None]
        return float(np.mean(vs)) if vs else None
    def _med_nonnull(k):
        vs = [r[k] for r in rows if r.get(k) is not None]
        return float(np.median(vs)) if vs else None

    tp = sum(r["hollow_tp"] for r in rows)
    fp = sum(r["hollow_fp"] for r in rows)
    fn = sum(r["hollow_fn"] for r in rows)
    prec = 100.0 * tp / max(tp + fp, 1) if (tp + fp) > 0 else 0.0
    rec = 100.0 * tp / max(tp + fn, 1) if (tp + fn) > 0 else 0.0
    f1 = 100.0 * (2.0 * tp) / max(2.0 * tp + fp + fn, 1) if (2.0 * tp + fp + fn) > 0 else 0.0

    return {
        "n_eval": len(rows),
        "grammar_valid_pct": float(100.0 * np.mean([r["grammar_valid"] for r in rows])),
        "invalid_parse_pct": float(100.0 * np.mean([not r["grammar_valid"] for r in rows])),
        "unmatched_object_pct": float(100.0 * np.mean([r["unmatched_objects"] for r in rows])),
        "acc_material_5pct": float(100.0 * np.mean([r["acc_material_5pct"] for r in rows])),
        "seen_snap_rate_pct": float(100.0 * np.mean([r["seen_snap_rate"] for r in rows])),
        "mujoco_stable_pct": float(100.0 * np.mean([r["mujoco_stable"] for r in rows])),
        "pos_mae_mm": _mean_nonnull("vis_pos_err_mm"),
        "pos_median_mm": _med_nonnull("vis_pos_err_mm"),
        "xy_mae_mm": _mean_nonnull("vis_xy_err_mm"),
        "z_mae_mm": _mean_nonnull("vis_z_err_mm"),
        "ext_mae_mm": _mean_nonnull("vis_ext_err_mm"),
        "table_ext_mae_mm": _mean_nonnull("vis_table_ext_err_mm"),
        "hollow_precision_pct": float(prec),
        "hollow_recall_pct": float(rec),
        "hollow_f1_pct": float(f1),
        "wall_mae_mm": _mean_nonnull("wall_err_mm"),
        "wall_region_sdf_pct": _mean_nonnull("wall_region_sdf_pct"),
        "s_joint_dyn_vis_pct": float(100.0 * np.mean([r["s_joint_dyn_vis"] for r in rows])),
        "s_joint_full_vis_pct": float(100.0 * np.mean([r["s_joint_full_vis"] for r in rows])),
        "s_joint_dyn_strict_pct": float(100.0 * np.mean([r["s_joint_dyn"] for r in rows])),
        "s_joint_full_strict_pct": float(100.0 * np.mean([r["s_joint_full"] for r in rows])),
    }


def evaluate_visual_cf24(preds: list[dict], vcf_records: list[dict], codec: str) -> dict[str, Any]:
    """Evaluate 24 Byte-Identical-Text Visual CF pairs (Hollow/Solid, Stacked/Side, Thin/Thick Wall)."""
    pmap = {p["id"]: p["prediction"] for p in preds}
    pairs: dict[str, dict[str, dict]] = {}
    for r in vcf_records:
        pairs.setdefault(r["cf_pair_id"], {})[r["cf_arm"]] = r

    res_by_type: dict[str, list[bool]] = {t: [] for t in VCF_TYPES}
    details = []
    for pid, arms in sorted(pairs.items()):
        ra, rb = arms["A"], arms["B"]
        ct = ra["cf_type"]
        try:
            wa = decode_world_codec(pmap[ra["id"]], codec=codec, strict=True)
            wb = decode_world_codec(pmap[rb["id"]], codec=codec, strict=True)
        except Exception as exc:
            res_by_type[ct].append(False)
            details.append({"pair_id": pid, "cf_type": ct, "passed": False, "error": str(exc)})
            continue

        da = [b for b in wa.bodies if b.regime != "fixed"]
        db = [b for b in wb.bodies if b.regime != "fixed"]
        if ct == "vis_cf_hollow_vs_solid":
            if len(da) == 1 and len(db) == 1:
                ha = any(p.sign < 0 for p in da[0].nuxels)
                hb = any(p.sign < 0 for p in db[0].nuxels)
                pa = next((p for p in da[0].nuxels if p.sign >= 0), da[0].nuxels[0])
                pb = next((p for p in db[0].nuxels if p.sign >= 0), db[0].nuxels[0])
                # Arm A MUST be hollow, Arm B MUST be solid, and outer 3D position consistent (< 25mm)!
                passed = bool(ha and (not hb) and float(np.linalg.norm(pa.pos - pb.pos)) < 0.025)
            else:
                passed = False
        elif ct == "vis_cf_stacked_vs_side":
            if len(da) == 2 and len(db) == 2:
                # Arm A stacked: XY distance between the 2 objects < 35mm and |dz| > 40mm
                # Arm B side-by-side: XY distance > 120mm and |dz| < 35mm
                pa0, pa1 = da[0].com_world(), da[1].com_world()
                pb0, pb1 = db[0].com_world(), db[1].com_world()
                a_xy, a_dz = float(np.linalg.norm(pa0[:2] - pa1[:2])), abs(float(pa0[2] - pa1[2]))
                b_xy, b_dz = float(np.linalg.norm(pb0[:2] - pb1[:2])), abs(float(pb0[2] - pb1[2]))
                passed = bool(a_xy < 0.035 and a_dz > 0.040 and b_xy > 0.120 and b_dz < 0.035)
            else:
                passed = False
        else:  # vis_cf_thin_vs_thick_wall: Arm A thin (7-8mm), Arm B thick (15-17mm); aligned to DESIGN_V05 (<3mm err!)
            if len(da) == 1 and len(db) == 1:
                wa_m = extract_hollow_wall_m(da[0])
                wb_m = extract_hollow_wall_m(db[0])
                gt_dw = float(rb["meta"]["objects"][0]["wall"] - ra["meta"]["objects"][0]["wall"])
                if wa_m is not None and wb_m is not None:
                    dw_pr = wb_m - wa_m
                    # Positive direction (wb > wa) & wall-difference accuracy within 3 mm (aligned to DESIGN_V05.md)
                    passed = bool(dw_pr > 0.0 and abs(dw_pr - gt_dw) < 0.003)
                else:
                    passed = False
            else:
                passed = False
        res_by_type[ct].append(passed)
        details.append({"pair_id": pid, "cf_type": ct, "passed": passed})

    all_f = [x for t in VCF_TYPES for x in res_by_type[t]]
    return {
        "n_pairs": len(all_f),
        "overall_vcf_pass_pct": float(100.0 * np.mean(all_f)) if all_f else 0.0,
        "by_type_pct": {t: float(100.0 * np.mean(res_by_type[t])) if res_by_type[t] else 0.0 for t in VCF_TYPES},
        "details": details,
    }


def evaluate_mm_grounding_interventions(
    eval_splits: dict,
    mm_dir: Path,
    codec: str,
) -> dict[str, Any]:
    """Evaluate 3 inference-only visual grounding interventions (RGB-Shuffle, Color-Perm, Binding-Swap, P1-5)."""
    out = {}
    if "gnd_rgb_shuffle" in eval_splits:
        recs = _load_jsonl(mm_dir / "mm_gnd_rgb_shuffle.jsonl")
        pmap = {p["id"]: p["prediction"] for p in eval_splits["gnd_rgb_shuffle"]["predictions"]}
        closer_to_img = 0
        count_match_img = 0
        strict_25mm_img = 0
        valid_n = 0
        total_n = len(recs)
        for r in recs:
            try:
                pw = decode_world_codec(pmap[r["id"]], codec=codec, strict=True)
            except Exception:
                continue
            w_img = NuxelWorld.from_nuxir((r.get("image_gt_nuxir") or r["image_gt_physir"]), fmt="json")
            w_txt = NuxelWorld.from_nuxir((r.get("text_gt_nuxir") or r["text_gt_physir"]), fmt="json")
            p_dyn = [b for b in pw.bodies if b.regime != "fixed"]
            i_dyn = [b for b in w_img.bodies if b.regime != "fixed"]
            t_dyn = [b for b in w_txt.bodies if b.regime != "fixed"]
            if not p_dyn:
                continue
            valid_n += 1
            p_c = np.mean([b.com_world() for b in p_dyn], axis=0)
            i_c = np.mean([b.com_world() for b in i_dyn], axis=0)
            t_c = np.mean([b.com_world() for b in t_dyn], axis=0)
            if float(np.linalg.norm(p_c - i_c)) < float(np.linalg.norm(p_c - t_c)):
                closer_to_img += 1
            if len(p_dyn) == len(i_dyn):
                count_match_img += 1
                cost = np.array([[np.linalg.norm(a.com_world() - b.com_world()) for b in i_dyn] for a in p_dyn])
                ri, ci = linear_sum_assignment(cost)
                if all(cost[i, j] < 0.025 for i, j in zip(ri, ci)):
                    strict_25mm_img += 1
        out["rgb_shuffle_valid_n"] = int(valid_n)
        out["rgb_shuffle_total_n"] = int(total_n)
        out["rgb_shuffle_closer_n"] = int(closer_to_img)
        out["rgb_shuffle_count_match_n"] = int(count_match_img)
        out["rgb_shuffle_strict_25mm_n"] = int(strict_25mm_img)
        out["rgb_shuffle_valid_tracks_image_pct"] = round(100.0 * closer_to_img / max(valid_n, 1), 2)
        out["rgb_shuffle_unconditional_tracks_image_pct"] = round(100.0 * closer_to_img / max(total_n, 1), 2)
        out["rgb_shuffle_count_match_pct"] = round(100.0 * count_match_img / max(total_n, 1), 2)
        out["rgb_shuffle_strict_25mm_pct"] = round(100.0 * strict_25mm_img / max(total_n, 1), 2)

    if "gnd_color_perm" in eval_splits and "mm_si" in eval_splits:
        recs = _load_jsonl(mm_dir / "mm_gnd_color_perm.jsonl")
        pmap = {p["id"]: p["prediction"] for p in eval_splits["gnd_color_perm"]["predictions"]}
        orig_map = {p["id"]: p["prediction"] for p in eval_splits["mm_si"]["predictions"]}
        pos_diffs, hollow_same, exact_str_same = [], 0, 0
        for r in recs:
            if pmap[r["id"]].strip() == orig_map[r["orig_id"]].strip():
                exact_str_same += 1
            try:
                w_p = decode_world_codec(pmap[r["id"]], codec=codec, strict=True)
                w_o = decode_world_codec(orig_map[r["orig_id"]], codec=codec, strict=True)
            except Exception:
                continue
            dp = [b for b in w_p.bodies if b.regime != "fixed"]
            do = [b for b in w_o.bodies if b.regime != "fixed"]
            if len(dp) != len(do):
                continue
            cost = np.array([[np.linalg.norm(a.com_world() - b.com_world()) for b in do] for a in dp])
            ri, ci = linear_sum_assignment(cost)
            pos_diffs.append(float(np.mean([cost[i, j] for i, j in zip(ri, ci)]) * 1000.0))
            if all(any(p.sign < 0 for p in dp[i].nuxels) == any(p.sign < 0 for p in do[j].nuxels) for i, j in zip(ri, ci)):
                hollow_same += 1
        out["color_perm_pos_drift_mm"] = round(float(np.mean(pos_diffs)), 2) if pos_diffs else None
        out["color_perm_hollow_same_n"] = int(hollow_same)
        out["color_perm_total_n"] = int(len(recs))
        out["color_perm_hollow_invariant_pct"] = round(100.0 * hollow_same / max(len(recs), 1), 2)
        out["color_perm_exact_str_same_n"] = int(exact_str_same)

    if "gnd_binding_swap" in eval_splits:
        recs = _load_jsonl(mm_dir / "mm_gnd_binding_swap.jsonl")
        pmap = {p["id"]: p["prediction"] for p in eval_splits["gnd_binding_swap"]["predictions"]}
        swapped_ok = 0
        swapped_strict_all4 = 0
        for r in recs:
            try:
                pw = decode_world_codec(pmap[r["id"]], codec=codec, strict=True)
            except Exception:
                continue
            gt_w = NuxelWorld.from_nuxir((r.get("nuxir_json") or r["physir_json"]), fmt="json")
            pd = [b for b in pw.bodies if b.regime != "fixed"]
            gd = [b for b in gt_w.bodies if b.regime != "fixed"]
            if len(pd) != 2 or len(gd) != 2:
                continue
            cost = np.array([[np.linalg.norm(a.com_world() - b.com_world()) for b in pd] for a in gd])
            ri, ci = linear_sum_assignment(cost)
            ok = True
            ok_strict = True
            for i, j in zip(ri, ci):
                if cost[i, j] > 0.030:
                    ok = False
                    ok_strict = False
                gp0 = next(p for p in gd[i].nuxels if p.sign >= 0)
                pp0 = next(p for p in pd[j].nuxels if p.sign >= 0)
                gm, pm = float(gd[i].total_mass_belief().mean), float(pd[j].total_mass_belief().mean)
                if abs(pm - gm) / max(gm, 1e-6) > 0.08:
                    ok = False
                if pd[j].regime != gd[i].regime:
                    ok_strict = False
                for pv, gv in (
                    (pm, gm),
                    (float(pp0.belief.friction.mean), float(gp0.belief.friction.mean)),
                    (float(pp0.belief.stiffness_npm.mean), float(gp0.belief.stiffness_npm.mean)),
                    (float(pp0.belief.yield_force_n.mean), float(gp0.belief.yield_force_n.mean)),
                ):
                    if abs(pv - gv) / max(gv, 1e-6) >= 0.05:
                        ok_strict = False
            swapped_ok += int(ok)
            swapped_strict_all4 += int(ok_strict)
        out["binding_swap_ok_n"] = int(swapped_ok)
        out["binding_swap_strict_all4_n"] = int(swapped_strict_all4)
        out["binding_swap_total_n"] = int(len(recs))
        out["binding_swap_correct_pct"] = round(100.0 * swapped_ok / max(len(recs), 1), 2)
        out["binding_swap_strict_all4_pct"] = round(100.0 * swapped_strict_all4 / max(len(recs), 1), 2)
    return out


def render_preregistered_gallery(
    out_dir: Path,
    test_records: list[dict],
    seed42_preds: list[dict],
    seed42_rows: list[dict],
) -> None:
    """Render fixed pre-registered qualitative gallery (Fig 14) with real Blender 5.0.1 including Novel 3rd View!"""
    try:
        import bpy
        _bpy_ver = bpy.app.version_string
    except ImportError:
        print("WARNING: bpy unavailable; skipping pre-registered Blender qualitative gallery.", flush=True)
        return

    rec_map = {r["id"]: r for r in test_records}
    pmap = {p["id"]: p["prediction"] for p in seed42_preds}
    rmap = {r["id"]: r for r in seed42_rows}
    tmp_dir = out_dir / "gallery_renders"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(len(PREREG_GALLERY_IDS), 4, figsize=(13.5, 3.3 * len(PREREG_GALLERY_IDS)), constrained_layout=True)
    col_titles = ["Input View 1 (Oblique 448²)", "Input View 2 (TopDown 448²)", "Pred Nuxel (Oblique)", "Pred Nuxel (Unseen 3rd View)"]
    for ci, ct in enumerate(col_titles):
        axes[0, ci].set_title(ct, fontsize=10, fontweight="bold")

    for ri, sid in enumerate(PREREG_GALLERY_IDS):
        r = rec_map[sid]
        row = rmap[sid]
        im1 = Image.open(r["images"]["oblique_full"]).convert("RGB")
        im2 = Image.open(r["images"]["topdown_zoom"]).convert("RGB")
        axes[ri, 0].imshow(im1)
        axes[ri, 1].imshow(im2)
        axes[ri, 0].set_ylabel(f"{sid}\n({r['archetype']})", fontsize=8.5)
        try:
            pw = decode_world_codec(pmap[sid], codec="full_decimal", strict=True)
            p_out = {
                "oblique_full": str(tmp_dir / f"{sid}_pred_oblique.png"),
                "novel_rear": str(tmp_dir / f"{sid}_pred_novel.png"),
            }
            render_mm_world_views_bpy(pw, r["meta"], p_out, samples=16)
            axes[ri, 2].imshow(Image.open(p_out["oblique_full"]).convert("RGB"))
            axes[ri, 3].imshow(Image.open(p_out["novel_rear"]).convert("RGB"))
            pos_s = f"{row['vis_pos_err_mm']:.1f}mm" if row.get("vis_pos_err_mm") is not None else "NA"
            ext_s = f"{row['vis_ext_err_mm']:.1f}mm" if row.get("vis_ext_err_mm") is not None else "NA"
            st = "VIS-PASS" if row["s_joint_full_vis"] else "FAIL"
            axes[ri, 2].set_xlabel(f"pos={pos_s}, ext={ext_s}, {st}", fontsize=8)
            axes[ri, 3].set_xlabel(f"MuJoCo stable={row['mujoco_stable']}, Mat5={row['acc_material_5pct']}", fontsize=8)
        except Exception as exc:
            axes[ri, 2].text(0.5, 0.5, f"Parse fail:\n{exc}", ha="center", va="center", fontsize=8)
            axes[ri, 3].text(0.5, 0.5, "N/A", ha="center", va="center", fontsize=8)
        for ci in range(4):
            axes[ri, ci].set_xticks([])
            axes[ri, ci].set_yticks([])

    fig.savefig(out_dir / "fig14_v05_multimodal_gallery.png", dpi=240)
    plt.close(fig)


def plot_bench12_figure_and_summary(out_dir: Path, report: dict) -> None:
    agg = report["multi_seed_summary"]
    vcf_agg = report["multi_seed_vcf"]
    order = [
        ("MM_Blind_TextOnly", "Blind\nTextOnly"),
        ("MM_Opaque10", "MM\nOpaque10"),
        ("MM_FullDecimal", "MM\nFullDec"),
        ("MM_CompactJSON", "MM\nJSON"),
        ("MM_FullDecimal_SingleView", "MM\n1-View"),
    ]
    present = [(k, lbl) for k, lbl in order if k in agg]

    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.4), constrained_layout=True)
    if present:
        x = np.arange(len(present))
        w = 0.25
        # Panel A: MM-OOD-Hard Visual & Strict Joint Success + Hollow F1
        hf1 = [agg[k]["mm_hard"]["hollow_f1_mean"] for k, _ in present]
        svis = [agg[k]["mm_hard"]["s_joint_full_vis_mean"] for k, _ in present]
        svis_sd = [agg[k]["mm_hard"]["s_joint_full_vis_std"] for k, _ in present]
        sstr = [agg[k]["mm_hard"]["s_joint_full_strict_mean"] for k, _ in present]
        axes[0].bar(x - w, hf1, w, label="Hollow F1 (%)", color="#CC79A7")
        axes[0].bar(x, svis, w, yerr=svis_sd, capsize=3, label="S_joint_full_vis (%)", color="#0072B2")
        axes[0].bar(x + w, sstr, w, label="S_joint_full_strict (%)", color="#009E73")
        axes[0].set_ylim(0, 118)
        axes[0].set_xticks(x, [lbl for _, lbl in present], fontsize=7.8)
        axes[0].set_ylabel("Held-Out OOD Rate (%)")
        axes[0].set_title("Bench 12 MM-OOD-Hard (3-Seed Mean ± SD)")
        axes[0].legend(frameon=False, fontsize=7.5, loc="upper left")

        # Panel B: Continuous 3D Geometry Errors (mm — lower is better!)
        p_mae = [agg[k]["mm_hard"]["pos_mae_mean"] or 0.0 for k, _ in present]
        e_mae = [agg[k]["mm_hard"]["ext_mae_mean"] or 0.0 for k, _ in present]
        t_mae = [agg[k]["mm_hard"]["table_ext_mae_mean"] or 0.0 for k, _ in present]
        axes[1].bar(x - w, p_mae, w, label="Dyn 3D Pos MAE (mm)", color="#0072B2")
        axes[1].bar(x, e_mae, w, label="Dyn 3D Ext MAE (mm)", color="#E69F00")
        axes[1].bar(x + w, t_mae, w, label="Table Ext MAE (mm)", color="#56B4E9")
        axes[1].set_xticks(x, [lbl for _, lbl in present], fontsize=7.8)
        axes[1].set_ylabel("3D Metric Error (mm, lower=better)")
        axes[1].set_title("3D Visual Reconstruction Error (MM-OOD-Hard)")
        axes[1].legend(frameon=False, fontsize=7.5, loc="upper right")

        # Panel C: Byte-Identical-Text Visual CF-24 Pass Rate (%)
        vcf_present = [(k, lbl) for k, lbl in present if k in vcf_agg]
        xv = np.arange(len(vcf_present))
        hs = [vcf_agg[k]["by_type_mean"]["vis_cf_hollow_vs_solid"] for k, _ in vcf_present]
        ss = [vcf_agg[k]["by_type_mean"]["vis_cf_stacked_vs_side"] for k, _ in vcf_present]
        wl = [vcf_agg[k]["by_type_mean"]["vis_cf_thin_vs_thick_wall"] for k, _ in vcf_present]
        axes[2].bar(xv - w, hs, w, label="Hollow vs Solid (8p)", color="#0072B2")
        axes[2].bar(xv, ss, w, label="Stacked vs Side (8p)", color="#009E73")
        axes[2].bar(xv + w, wl, w, label="Thin vs Thick Wall (8p)", color="#CC79A7")
        axes[2].set_ylim(0, 118)
        axes[2].set_xticks(xv, [lbl for _, lbl in vcf_present], fontsize=7.8)
        axes[2].set_ylabel("Identical-Text Visual CF (%)")
        axes[2].set_title("24 Byte-Identical-Text Visual CF Pairs (3-Seed)")
        axes[2].legend(frameon=False, fontsize=7.5, loc="upper left")

    fig.savefig(out_dir / "fig13_v05_bench12_multimodal.png", dpi=300)
    plt.close(fig)

    # Markdown Summary
    mj_ver = report.get("mujoco_version", "unknown")
    rt_env = report.get("runtime_env", {})
    bpy_ver = rt_env.get("blender_version", "unavailable")
    hb = report.get("hollow_constant_baselines", {})
    lines = [
        "# Nuxel v0.5 — Bench 12 (Decorrelated Multimodal RGB → Nuxel) 3-Seed Summary",
        "",
        f"- **Runtime Environment**: MuJoCo `{mj_ver}` (`{rt_env.get('mj_version_string', mj_ver)}`) on `{rt_env.get('platform', 'unknown')}` | **Synthetic RGB Renderer**: Blender `{bpy_ver}` Cycles (`448×448`, 0 clipping on audited views).",
        f"- **Gate 09 Wall Baselines (28 Hollow Objects, GT outer geometry)**: Fixed-10mm MAE=`{hb.get('fixed_10mm_wall_mae_mm')} mm` (Wall-Region SDF=`{hb.get('fixed_10mm_wall_region_sdf_pct')}%`), Solid-NoCavity=`{hb.get('solid_nocavity_wall_region_sdf_pct')}%`, Empty-Space=`{hb.get('empty_space_wall_region_sdf_pct')}%`.",
        "",
    ]
    if report.get("gt_oracle_ceilings"):
        gto = report["gt_oracle_ceilings"]
        lines += [
            f"- **Bench 12 Strict MuJoCo GT Ceilings (N=48, post stacked-topology fix)**: "
            + ", ".join(f"`{k}` = `{v['s_joint_full_strict_pct']:.2f}%` (`{v['n_pass']}/48`)" for k, v in gto.items()),
            "",
        ]
    for sp, title in (("mm_si", "## 1. Bench 12 MM-SI (RGB + Geometry-Free SI Physics, 3-Seed, N=48)"), ("mm_hard", "## 2. Bench 12 MM-OOD-Hard (RGB + Geometry-Free Unseen-Law Physics, 3-Seed, N=48)")):
        lines += [
            title, "",
            "| Condition | Parse Fail (%) | Unmatched (%) | Pos MAE / Med (mm) | Ext MAE (mm) | Tbl MAE (mm) | Hollow F1 (%) | Wall MAE (mm) | Wall-Reg SDF (%) | Mat <5% (%) | MuJoCo Stable (%) | S_joint_dyn_vis (%) | S_joint_full_vis (%) | S_joint_full_strict (%) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for base_name, sp_map in sorted(agg.items()):
            if sp not in sp_map:
                continue
            r = sp_map[sp]
            def _f(v, fmt=".1f"):
                return "-" if v is None else format(v, fmt)
            lines.append(
                f"| {base_name} | {r['invalid_parse_mean']:.1f} | {r['unmatched_mean']:.1f} | "
                f"{_f(r['pos_mae_mean'])} / {_f(r['pos_med_mean'])} | {_f(r['ext_mae_mean'])} | {_f(r['table_ext_mae_mean'])} | "
                f"**{r['hollow_f1_mean']:.1f}** | {_f(r['wall_mae_mean'], '.2f')} | {_f(r['wall_reg_sdf_mean'])} | "
                f"{r['mat5_mean']:.1f} | {r['stable_mean']:.1f} | **{r['s_joint_dyn_vis_mean']:.1f} ± {r['s_joint_dyn_vis_std']:.1f}** | "
                f"**{r['s_joint_full_vis_mean']:.1f} ± {r['s_joint_full_vis_std']:.1f}** | "
                f"{r['s_joint_full_strict_mean']:.1f} ± {r['s_joint_full_strict_std']:.1f} |"
            )
        lines.append("")

    if vcf_agg:
        lines += [
            "## 3. 24 Byte-Identical-Text Visual Counterfactual Pairs (SHA256(text_A) == SHA256(text_B), 3-Seed)",
            "",
            "| Condition | Hollow vs Solid (8) | Stacked vs Side (8) | Thin vs Thick Wall (8) | Overall Vis-CF-24 (%) | Per-Seed (%) |",
            "|---|---:|---:|---:|---:|---|",
        ]
        for base_name, r in sorted(vcf_agg.items()):
            bt = r["by_type_mean"]
            ps = ", ".join(f"{v:.1f}" for v in r["per_seed_overall"])
            lines.append(
                f"| {base_name} | {bt['vis_cf_hollow_vs_solid']:.1f} | {bt['vis_cf_stacked_vs_side']:.1f} | "
                f"{bt['vis_cf_thin_vs_thick_wall']:.1f} | **{r['overall_vcf_mean']:.1f} ± {r['overall_vcf_std']:.1f}** | [{ps}] |"
            )
        lines.append("")

    if report.get("grounding_interventions"):
        lines += ["## 4. Visual Grounding Interventions & TopDown-Only Diagnostic (3-Seed Aggregate)", ""]
        for k, v in sorted(report["grounding_interventions"].items()):
            lines.append(f"- **{k} Grounding**: `{json.dumps(v)}`")
        if "MM_FullDecimal" in agg and "topdown_only_si" in agg["MM_FullDecimal"]:
            td = agg["MM_FullDecimal"]["topdown_only_si"]
            lines.append(
                f"- **MM_FullDecimal `topdown_only_si` (3-Seed Mean)**: Pos MAE=`{td['pos_mae_mean']:.2f} mm`, "
                f"Ext MAE=`{td['ext_mae_mean']:.2f} mm`, Table Ext MAE=`{td['table_ext_mae_mean']:.2f} mm`, "
                f"Hollow F1=`{td['hollow_f1_mean']:.2f}%`, MuJoCo Stable=`{td['stable_mean']:.2f}%`, "
                f"S_joint_dyn_vis=`{td['s_joint_dyn_vis_mean']:.2f} ± {td['s_joint_dyn_vis_std']:.2f}%`, "
                f"S_joint_full_vis=`{td['s_joint_full_vis_mean']:.2f} ± {td['s_joint_full_vis_std']:.2f}%`."
            )
        lines.append("")

    if report.get("clustered_paired_diff_ci95"):
        lines += [
            "## 5. Type-Safe Clustered Paired-Difference Bootstrap 95% CIs (B=10,000, Seeds {42, 123, 2026})",
            "",
            "| Comparison | Kind | Clusters | Seeds | Diff | Paired 95% CI | 95% CI Excludes Zero |",
            "|---|---|---:|---:|---:|---:|---|",
        ]
        for label, d in report["clustered_paired_diff_ci95"].items():
            lines.append(
                f"| {label} | {d['kind']} | {d['n_clusters']} | {d['n_seeds']} | {d['diff']:+.2f} | [{d['ci95_lo']:+.2f}, {d['ci95_hi']:+.2f}] | {d['ci95_excludes_zero']} |"
            )
    (out_dir / "summary_bench12.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mm-dir", default="results_v05_mm")
    parser.add_argument("--preds-json", required=True)
    parser.add_argument("--allow-no-mujoco", action="store_true")
    parser.add_argument("--skip-gallery", action="store_true")
    args = parser.parse_args()

    mm_dir = Path(args.mm_dir)
    test_records = _load_jsonl(mm_dir / "mm_test.jsonl")
    vcf_records = _load_jsonl(mm_dir / "mm_visual_cf24.jsonl")
    test_map = {r["id"]: r for r in test_records}

    try:
        import mujoco as _mj
        mj_ver = getattr(_mj, "__version__", "unknown")
        verifier = MuJoCoVerifier()
    except ImportError as exc:
        if not args.allow_no_mujoco:
            raise ImportError("MuJoCo required for Bench 12 evaluation") from exc
        mj_ver = "unavailable"
        verifier = None
    print(f"Runtime MuJoCo version: {mj_ver}", flush=True)

    merged_conds = {}
    for p_str in args.preds_json.split(","):
        p = Path(p_str.strip())
        data = json.loads(p.read_text(encoding="utf-8"))
        for ck, cv in data["conditions"].items():
            if ck in merged_conds:
                raise ValueError(f"Duplicate condition {ck}")
            merged_conds[ck] = cv

    gt_cache: dict = {}
    per_cond = {}
    per_cond_vcf = {}
    grouped_rows: dict[str, dict[str, dict[int, list[dict]]]] = {}
    grouped_summs: dict[str, dict[str, list[tuple[int, dict]]]] = {}
    grouped_vcf: dict[str, dict[int, dict]] = {}
    grounding_by_base: dict[str, list[dict]] = {}

    for cname, cdata in sorted(merged_conds.items()):
        base_name = cdata.get("base_condition") or _strip_seed_suffix(cname)[0]
        seed_val = int(cdata.get("seed") if cdata.get("seed") is not None else _strip_seed_suffix(cname)[1])
        codec = cdata["codec"]
        print(f"Evaluating {cname} (codec={codec})...", flush=True)
        per_cond[cname] = {"base_condition": base_name, "seed": seed_val, "codec": codec, "train_info": cdata.get("train_info"), "splits": {}}
        for sp_name in ("mm_si", "mm_hard", "topdown_only_si"):
            if sp_name not in cdata["eval_splits"]:
                continue
            preds = cdata["eval_splits"][sp_name]["predictions"]
            rows = [evaluate_mm_world_row(p["prediction"], test_map[p["id"]], codec, verifier, gt_cache, mj_ver) for p in preds]
            summ = summarize_mm_rows(rows)
            summ["truncation_count"] = cdata["eval_splits"][sp_name].get("truncation_count", 0)
            per_cond[cname]["splits"][sp_name] = summ
            grouped_rows.setdefault(base_name, {}).setdefault(sp_name, {})[seed_val] = rows
            grouped_summs.setdefault(base_name, {}).setdefault(sp_name, []).append((seed_val, summ))

        if "vis_cf24_si" in cdata["eval_splits"]:
            vcf_ev = evaluate_visual_cf24(cdata["eval_splits"]["vis_cf24_si"]["predictions"], vcf_records, codec=codec)
            per_cond_vcf[cname] = vcf_ev
            grouped_vcf.setdefault(base_name, {})[seed_val] = vcf_ev

        gnd = evaluate_mm_grounding_interventions(cdata["eval_splits"], mm_dir, codec=codec)
        if gnd:
            grounding_by_base.setdefault(base_name, []).append(gnd)

    multi_seed_summary = {}
    for base_name, sp_map in grouped_summs.items():
        multi_seed_summary[base_name] = {}
        for sp, slist in sp_map.items():
            slist.sort(key=lambda x: x[0])
            summs = [s for _, s in slist]
            def _ms(k):
                vs = [s[k] for s in summs if s.get(k) is not None]
                return (float(np.mean(vs)), float(np.std(vs, ddof=0))) if vs else (None, None)
            multi_seed_summary[base_name][sp] = {
                "seeds": [sd for sd, _ in slist],
                "invalid_parse_mean": _ms("invalid_parse_pct")[0],
                "unmatched_mean": _ms("unmatched_object_pct")[0],
                "pos_mae_mean": _ms("pos_mae_mm")[0],
                "pos_med_mean": _ms("pos_median_mm")[0],
                "ext_mae_mean": _ms("ext_mae_mm")[0],
                "table_ext_mae_mean": _ms("table_ext_mae_mm")[0],
                "hollow_f1_mean": _ms("hollow_f1_pct")[0],
                "wall_mae_mean": _ms("wall_mae_mm")[0],
                "wall_reg_sdf_mean": _ms("wall_region_sdf_pct")[0],
                "mat5_mean": _ms("acc_material_5pct")[0],
                "stable_mean": _ms("mujoco_stable_pct")[0],
                "s_joint_dyn_vis_mean": _ms("s_joint_dyn_vis_pct")[0],
                "s_joint_dyn_vis_std": _ms("s_joint_dyn_vis_pct")[1],
                "s_joint_full_vis_mean": _ms("s_joint_full_vis_pct")[0],
                "s_joint_full_vis_std": _ms("s_joint_full_vis_pct")[1],
                "s_joint_dyn_strict_mean": _ms("s_joint_dyn_strict_pct")[0],
                "s_joint_dyn_strict_std": _ms("s_joint_dyn_strict_pct")[1],
                "s_joint_full_strict_mean": _ms("s_joint_full_strict_pct")[0],
                "s_joint_full_strict_std": _ms("s_joint_full_strict_pct")[1],
            }

    multi_seed_vcf = {}
    for base_name, smap in grouped_vcf.items():
        skeys = sorted(smap.keys())
        evs = [smap[s] for s in skeys]
        ov = [e["overall_vcf_pass_pct"] for e in evs]
        multi_seed_vcf[base_name] = {
            "seeds": skeys,
            "overall_vcf_mean": float(np.mean(ov)),
            "overall_vcf_std": float(np.std(ov, ddof=0)),
            "by_type_mean": {t: float(np.mean([e["by_type_pct"][t] for e in evs])) for t in VCF_TYPES},
            "per_seed_overall": ov,
        }

    # Exact raw-count aggregation across seeds for grounding interventions (fixes rounding drift & exposes unconditional denominators, Astra P1-5)
    gnd_agg = {}
    for base_name, glist in grounding_by_base.items():
        if not glist:
            continue
        agg_one: dict[str, Any] = {}
        if all("rgb_shuffle_total_n" in g for g in glist):
            tot = sum(g["rgb_shuffle_total_n"] for g in glist)
            val = sum(g["rgb_shuffle_valid_n"] for g in glist)
            cls = sum(g["rgb_shuffle_closer_n"] for g in glist)
            cnt = sum(g["rgb_shuffle_count_match_n"] for g in glist)
            s25 = sum(g["rgb_shuffle_strict_25mm_n"] for g in glist)
            agg_one["rgb_shuffle_valid_n"] = val
            agg_one["rgb_shuffle_total_n"] = tot
            agg_one["rgb_shuffle_closer_n"] = cls
            agg_one["rgb_shuffle_valid_tracks_image_pct"] = round(100.0 * cls / max(val, 1), 2)
            agg_one["rgb_shuffle_unconditional_tracks_image_pct"] = round(100.0 * cls / max(tot, 1), 2)
            agg_one["rgb_shuffle_count_match_pct"] = round(100.0 * cnt / max(tot, 1), 2)
            agg_one["rgb_shuffle_strict_25mm_pct"] = round(100.0 * s25 / max(tot, 1), 2)
        if all("color_perm_total_n" in g for g in glist):
            tot = sum(g["color_perm_total_n"] for g in glist)
            hs = sum(g["color_perm_hollow_same_n"] for g in glist)
            es = sum(g["color_perm_exact_str_same_n"] for g in glist)
            drifts = [g["color_perm_pos_drift_mm"] for g in glist if g.get("color_perm_pos_drift_mm") is not None]
            agg_one["color_perm_pos_drift_mm"] = round(float(np.mean(drifts)), 2) if drifts else None
            agg_one["color_perm_hollow_same_n"] = hs
            agg_one["color_perm_total_n"] = tot
            agg_one["color_perm_hollow_invariant_pct"] = round(100.0 * hs / max(tot, 1), 2)
            agg_one["color_perm_exact_str_same_n"] = es
        if all("binding_swap_total_n" in g for g in glist):
            tot = sum(g["binding_swap_total_n"] for g in glist)
            ok = sum(g["binding_swap_ok_n"] for g in glist)
            st = sum(g["binding_swap_strict_all4_n"] for g in glist)
            agg_one["binding_swap_ok_n"] = ok
            agg_one["binding_swap_strict_all4_n"] = st
            agg_one["binding_swap_total_n"] = tot
            agg_one["binding_swap_correct_pct"] = round(100.0 * ok / max(tot, 1), 2)
            agg_one["binding_swap_strict_all4_pct"] = round(100.0 * st / max(tot, 1), 2)
        gnd_agg[base_name] = agg_one

    # Type-safe clustered bootstrap 95% CIs (binary, float MAE, median, resampled Hollow F1, pair CF!)
    diffs = {}
    mm_diff_specs = [
        ("MM_FullDecimal - MM_Blind_TextOnly (MM-Hard, S_joint_full_vis)", "MM_FullDecimal", "MM_Blind_TextOnly", "mm_hard", "s_joint_full_vis", "binary"),
        ("MM_FullDecimal - MM_Opaque10 (MM-Hard, S_joint_full_vis)", "MM_FullDecimal", "MM_Opaque10", "mm_hard", "s_joint_full_vis", "binary"),
        ("MM_FullDecimal - MM_CompactJSON (MM-Hard, S_joint_full_vis)", "MM_FullDecimal", "MM_CompactJSON", "mm_hard", "s_joint_full_vis", "binary"),
        ("MM_FullDecimal - MM_FullDecimal_SingleView (MM-Hard, S_joint_full_vis)", "MM_FullDecimal", "MM_FullDecimal_SingleView", "mm_hard", "s_joint_full_vis", "binary"),
        ("MM_FullDecimal - MM_Blind_TextOnly (MM-Hard, Pos MAE mm)", "MM_FullDecimal", "MM_Blind_TextOnly", "mm_hard", "vis_pos_err_mm", "float"),
        ("MM_FullDecimal - MM_FullDecimal_SingleView (MM-Hard, Pos MAE mm)", "MM_FullDecimal", "MM_FullDecimal_SingleView", "mm_hard", "vis_pos_err_mm", "float"),
    ]
    for label, ba, bb, sp, mkey, kind in mm_diff_specs:
        if ba in grouped_rows and bb in grouped_rows and sp in grouped_rows[ba] and sp in grouped_rows[bb]:
            d = type_safe_clustered_paired_diff_ci(grouped_rows[ba][sp], grouped_rows[bb][sp], metric_key=mkey, metric_kind=kind, id_key="id")
            d["kind"] = kind
            diffs[label] = d

    if "MM_FullDecimal" in grouped_rows and "MM_Blind_TextOnly" in grouped_rows:
        diffs["MM_FullDecimal - MM_Blind_TextOnly (MM-Hard, Hollow F1)"] = hollow_f1_clustered_paired_diff_ci(
            grouped_rows["MM_FullDecimal"]["mm_hard"], grouped_rows["MM_Blind_TextOnly"]["mm_hard"],
        )
    if "MM_FullDecimal" in grouped_vcf and "MM_Blind_TextOnly" in grouped_vcf:
        sa = {sd: ev["details"] for sd, ev in grouped_vcf["MM_FullDecimal"].items()}
        sb = {sd: ev["details"] for sd, ev in grouped_vcf["MM_Blind_TextOnly"].items()}
        d = type_safe_clustered_paired_diff_ci(sa, sb, metric_key="passed", metric_kind="binary", id_key="pair_id")
        d["kind"] = "binary"
        diffs["MM_FullDecimal - MM_Blind_TextOnly (Vis-CF-24)"] = d
    if "MM_FullDecimal" in grouped_vcf and "MM_FullDecimal_SingleView" in grouped_vcf:
        sa = {sd: ev["details"] for sd, ev in grouped_vcf["MM_FullDecimal"].items()}
        sb = {sd: ev["details"] for sd, ev in grouped_vcf["MM_FullDecimal_SingleView"].items()}
        d = type_safe_clustered_paired_diff_ci(sa, sb, metric_key="passed", metric_kind="binary", id_key="pair_id")
        d["kind"] = "binary"
        diffs["MM_FullDecimal - MM_FullDecimal_SingleView (Vis-CF-24)"] = d

    # Audit true Raw NuxIR GT + codec GT ceilings on Bench 12 test-48 (Astra P0-1 regression proof!)
    gt_oracle_ceilings = {}
    if verifier is not None:
        for gt_label, codec_key, pred_fn in (
            ("Original_Raw_NuxIR_GT", "nuxir_json", lambda r: (r.get("nuxir_json") or r["physir_json"])),
            ("FullDecimal_GT", "full_decimal", lambda r: r["targets"]["full_decimal"]),
            ("CompactJSON_GT", "compact_json", lambda r: r["targets"]["compact_json"]),
            ("Opaque10_GT", "opaque_10bit", lambda r: r["targets"]["opaque_10bit"]),
        ):
            n_pass = 0
            for r in test_records:
                if codec_key == "nuxir_json":
                    from experiments.eval_bench10 import evaluate_world_against_gt
                    r_e = dict(r)
                    r_e["id"] = f"mm|{r['id']}|{r['world_hash']}|{mj_ver}"
                    ev_gt = evaluate_world_against_gt(
                        NuxelWorld.from_nuxir((r.get("nuxir_json") or r["physir_json"]), fmt="json"),
                        gt_record=r_e, verifier=verifier, gt_rollout_cache=gt_cache,
                    )
                else:
                    ev_gt = evaluate_mm_world_row(pred_fn(r), r, codec=codec_key, verifier=verifier, gt_cache=gt_cache, mj_ver=mj_ver)
                n_pass += int(bool(ev_gt["s_joint_full"]))
            gt_oracle_ceilings[gt_label] = {
                "n_pass": int(n_pass),
                "n_eval": len(test_records),
                "s_joint_full_strict_pct": round(100.0 * n_pass / max(len(test_records), 1), 2),
            }

    # Persist compact per-world records for 100% reproducible independent CI & rollout audits (Astra P0-3)
    per_world_compact: dict[str, dict[str, list[dict]]] = {}
    keep_mm_keys = (
        "id", "archetype", "grammar_valid", "unmatched_objects", "gravity_ok",
        "mujoco_stable", "gt_controlled_rollout_ok", "mujoco_diag", "acc_material_5pct",
        "vis_pos_err_mm", "vis_ext_err_mm", "vis_table_ext_err_mm", "wall_err_mm",
        "wall_region_sdf_pct", "hollow_tp", "hollow_fp", "hollow_fn", "hollow_exact_world",
        "s_joint_dyn_vis", "s_joint_full_vis", "s_joint_dyn", "s_joint_full",
    )
    for base_name, sp_map in grouped_rows.items():
        for sp, sd_map in sp_map.items():
            for sd, rlist in sd_map.items():
                ck = f"{base_name}_seed{sd}"
                per_world_compact.setdefault(ck, {})[sp] = [{k: row.get(k) for k in keep_mm_keys} for row in rlist]

    mj_ver_str = mj_ver
    try:
        import mujoco as _mj2
        mj_ver_str = _mj2.mj_versionString()
    except Exception:
        pass
    bpy_ver_str = "unavailable"
    try:
        import bpy as _bpy
        bpy_ver_str = _bpy.app.version_string
    except Exception:
        pass

    report = {
        "benchmark": "bench12_v05_multimodal",
        "mujoco_version": mj_ver,
        "runtime_env": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": sys.version.split()[0],
            "mj_version_string": mj_ver_str,
            "blender_version": bpy_ver_str,
        },
        "gt_oracle_ceilings": gt_oracle_ceilings,
        "hollow_constant_baselines": compute_hollow_constant_baselines(test_records),
        "multi_seed_summary": multi_seed_summary,
        "multi_seed_vcf": multi_seed_vcf,
        "grounding_interventions": gnd_agg,
        "clustered_paired_diff_ci95": diffs,
        "per_condition": per_cond,
        "per_condition_vcf": per_cond_vcf,
        "per_world_rows": per_world_compact,
    }
    (mm_dir / "bench12_v05_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    plot_bench12_figure_and_summary(mm_dir, report)

    if not args.skip_gallery and "MM_FullDecimal_seed42" in merged_conds:
        render_preregistered_gallery(
            mm_dir,
            test_records,
            merged_conds["MM_FullDecimal_seed42"]["eval_splits"]["mm_hard"]["predictions"],
            grouped_rows["MM_FullDecimal"]["mm_hard"][42],
        )
    print(f"Saved Bench 12 results and summary to {mm_dir}", flush=True)


if __name__ == "__main__":
    main()
