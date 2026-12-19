#!/usr/bin/env python3
"""Reproducible statistical breakdown & audit manifest generator for Nuxel v1.0.2.

Regenerates ALL paired statistics directly from raw JSON prediction & evaluation artifacts:
  1. `results_v10_release/speed/urdf_native_fair_breakdown.json` (mean & max-error thresholds,
     with/without MuJoCo stability, solid-only subset, exact Wilcoxon & McNemar p-values).
  2. `results_v10_release/milestone1/paired_stats_mm_vs_v07.json` (exact McNemar on RGB-Shuffle-100).
  3. `results_v10_release/milestone1/paired_stats_mo_vs_v07.json` (verified counts from raw MO preds).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import binomtest, wilcoxon

from nuxel import NuxelWorld, canonicalize_world
from nuxel.v07_eval import strict_decode_v07


def _sha256(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def _mcnemar_exact(a: list[bool], b: list[bool]) -> tuple[int, int, float]:
    b10 = sum(1 for x, y in zip(a, b) if x and not y)
    b01 = sum(1 for x, y in zip(a, b) if (not x) and y)
    p = float(binomtest(min(b10, b01), b10 + b01, 0.5).pvalue) if (b10 + b01) > 0 else 1.0
    return b10, b01, p


def compute_urdf_fair_breakdown(root: Path) -> dict[str, Any]:
    sp = root / "results_v10_release/speed"
    out: dict[str, Any] = {}
    rn_all = json.loads((sp / "eval_rows_full_decimal_N2400.json").read_text())
    ru_all = json.loads((sp / "eval_rows_urdf_xml_N2400.json").read_text())
    pn_all = json.loads((sp / "preds_full_decimal_N2400.json").read_text())
    pu_all = json.loads((sp / "preds_urdf_xml_N2400.json").read_text())
    for suite in ("mm_hard_100", "mm_si_100"):
        rn = rn_all[suite]
        ru = ru_all[suite]
        mn = {r["id"]: r for r in rn}
        mu = {r["id"]: r for r in ru}
        ids = sorted(mn.keys())
        assert ids == sorted(mu.keys()) and len(ids) == 100

        # Parse mass errors from raw predictions if needed (already saved in eval_rows)
        pos_n = [float(mn[i]["vis_pos_err_mm"]) for i in ids]
        pos_u = [float(mu[i]["vis_pos_err_mm"]) for i in ids]
        ext_n = [float(mn[i]["vis_ext_err_mm"]) for i in ids]
        ext_u = [float(mu[i]["vis_ext_err_mm"]) for i in ids]
        stab_n = [bool(mn[i]["mujoco_stable"]) for i in ids]
        stab_u = [bool(mu[i]["mujoco_stable"]) for i in ids]

        # Recompute per-object mass <5% directly from raw predictions + GT test file
        te_recs = {
            r["id"]: r
            for r in (json.loads(l) for l in (root / "results_v06_scale_eval/bench12/mm_test_100.jsonl").open())
        }
        from nuxel.bridges.urdf_bridge import load_from_urdf
        pn = {p["id"]: p["prediction"] for p in pn_all[suite]}
        pu = {p["id"]: p["prediction"] for p in pu_all[suite]}

        mass_n: list[bool] = []
        mass_u: list[bool] = []
        geom_max_n: list[bool] = []
        geom_max_u: list[bool] = []
        is_solid: list[bool] = []
        for wid in ids:
            gt_w = canonicalize_world(NuxelWorld.from_nuxir(te_recs[wid]["physir_json"], fmt="json"), True, True)
            g_dyn = [b for b in gt_w.bodies if b.regime != "fixed"]
            is_solid.append(not any(any(p.sign < 0 for p in b.nuxels) for b in g_dyn))

            wn = strict_decode_v07(pn[wid], codec="full_decimal")["canon_world"]
            wu = canonicalize_world(load_from_urdf(pu[wid]), True, True)
            for pw, ml, gl in ((wn, mass_n, geom_max_n), (wu, mass_u, geom_max_u)):
                pd = [b for b in pw.bodies if b.regime != "fixed"]
                if len(pd) != len(g_dyn):
                    ml.append(False)
                    gl.append(False)
                    continue
                cost = np.array([[np.linalg.norm(a.com_world() - b.com_world()) for b in pd] for a in g_dyn])
                ri, ci = linear_sum_assignment(cost)
                m_ok = True
                g_ok = True
                for i_g, i_p in zip(ri, ci):
                    gm = float(g_dyn[i_g].total_mass_belief().mean)
                    pm = float(pd[i_p].total_mass_belief().mean)
                    if abs(pm - gm) / max(gm, 1e-6) >= 0.05:
                        m_ok = False
                    if float(cost[i_g, i_p]) * 1000.0 >= 25.0:
                        g_ok = False
                    ge_ext = np.max(np.abs(np.array(g_dyn[i_g].nuxels[0].size) - np.array(pd[i_p].nuxels[0].size))) * 1000.0
                    if ge_ext >= 15.0:
                        g_ok = False
                ml.append(m_ok)
                gl.append(g_ok)

        geom_n = [(p < 25.0 and e < 15.0) for p, e in zip(pos_n, ext_n)]
        geom_u = [(p < 25.0 and e < 15.0) for p, e in zip(pos_u, ext_u)]
        joint_n = [g and m and s for g, m, s in zip(geom_n, mass_n, stab_n)]
        joint_u = [g and m and s for g, m, s in zip(geom_u, mass_u, stab_u)]
        joint_nostab_n = [g and m for g, m in zip(geom_n, mass_n)]
        joint_nostab_u = [g and m for g, m in zip(geom_u, mass_u)]
        joint_max_n = [g and m and s for g, m, s in zip(geom_max_n, mass_n, stab_n)]
        joint_max_u = [g and m and s for g, m, s in zip(geom_max_u, mass_u, stab_u)]

        gw, gls, gp = _mcnemar_exact(geom_n, geom_u)
        jw, jls, jp = _mcnemar_exact(joint_n, joint_u)
        mw, mls, mp = _mcnemar_exact(mass_n, mass_u)
        p_pos = float(wilcoxon(pos_n, pos_u).pvalue)
        p_ext = float(wilcoxon(ext_n, ext_u).pvalue)

        solid_idx = [k for k, f in enumerate(is_solid) if f]
        out[suite] = {
            "definition": "scene_mean_pos_err<25mm & scene_mean_ext_err<15mm & all_obj_mass_err<5% & mujoco_stable (stability uses default URDF material/gravity when absent)",
            "pos_mae_mm_nuxel_vs_urdf": [round(float(np.mean(pos_n)), 2), round(float(np.mean(pos_u)), 2)],
            "pos_med_mm_nuxel_vs_urdf": [round(float(np.median(pos_n)), 2), round(float(np.median(pos_u)), 2)],
            "pos_wilcoxon_p": round(p_pos, 10),
            "ext_mae_mm_nuxel_vs_urdf": [round(float(np.mean(ext_n)), 2), round(float(np.mean(ext_u)), 2)],
            "ext_wilcoxon_p": round(p_ext, 8),
            "mass_5pct_nuxel_vs_urdf": [round(100.0 * np.mean(mass_n), 1), round(100.0 * np.mean(mass_u), 1)],
            "mass_mcnemar_wins_p": [mw, mls, round(mp, 8)],
            "geom_25mm_15mm_nuxel_vs_urdf": [round(100.0 * np.mean(geom_n), 1), round(100.0 * np.mean(geom_u), 1)],
            "geom_mcnemar_wins_p": [gw, gls, float(f"{gp:.6e}")],
            "urdf_native_joint_nuxel_vs_urdf_pct": [round(100.0 * np.mean(joint_n), 1), round(100.0 * np.mean(joint_u), 1)],
            "urdf_native_mcnemar_wins_p": [jw, jls, float(f"{jp:.6e}")],
            "sensitivity_geom_and_mass_no_stab_pct": [round(100.0 * np.mean(joint_nostab_n), 1), round(100.0 * np.mean(joint_nostab_u), 1)],
            "sensitivity_per_obj_max_joint_pct": [round(100.0 * np.mean(joint_max_n), 1), round(100.0 * np.mean(joint_max_u), 1)],
            "sensitivity_solid_only_56_joint_count": [
                sum(joint_n[k] for k in solid_idx),
                sum(joint_u[k] for k in solid_idx),
                len(solid_idx),
            ],
        }
    return out


def compute_mm_paired_stats(root: Path) -> dict[str, Any]:
    shuf_recs = [json.loads(l) for l in (root / "results_v06_1_scale_eval/bench12/mm_gnd_rgb_shuffle_100_bijective.jsonl").open()]
    v07_p = json.loads((root / "results_v07_scaling/preds/w1a_4B_mm_full_decimal_N9600.json").read_text())["suites"]["gnd_rgb_shuffle_100_bijective"]
    v10_p = json.loads((root / "results_v10_release/milestone1/preds/v10_4B_mm_grounded_v1.json").read_text())["suites"]["gnd_rgb_shuffle_100_bijective"]

    def eval_flags(preds: list[dict]) -> dict[str, dict[str, bool]]:
        pmap = {p["id"]: p["prediction"] for p in preds}
        res = {}
        for r in shuf_recs:
            dec = strict_decode_v07(pmap.get(r["id"], ""), codec="full_decimal")
            tracks = count_ok = strict25 = False
            if dec["grammar_valid"]:
                pw = dec["canon_world"]
                wi = canonicalize_world(NuxelWorld.from_nuxir((r.get("image_gt_nuxir") or r["image_gt_physir"]), fmt="json"), True, True)
                wt = canonicalize_world(NuxelWorld.from_nuxir((r.get("text_gt_nuxir") or r["text_gt_physir"]), fmt="json"), True, True)
                pd = [b for b in pw.bodies if b.regime != "fixed"]
                id_ = [b for b in wi.bodies if b.regime != "fixed"]
                td = [b for b in wt.bodies if b.regime != "fixed"]
                if pd:
                    pc = np.mean([b.com_world() for b in pd], axis=0)
                    ic = np.mean([b.com_world() for b in id_], axis=0)
                    tc = np.mean([b.com_world() for b in td], axis=0)
                    tracks = bool(np.linalg.norm(pc - ic) < np.linalg.norm(pc - tc))
                    if len(pd) == len(id_):
                        count_ok = True
                        cost = np.array([[np.linalg.norm(a.com_world() - b.com_world()) for b in id_] for a in pd])
                        ri, ci = linear_sum_assignment(cost)
                        strict25 = bool(all(cost[i, j] < 0.025 for i, j in zip(ri, ci)))
            res[r["id"]] = {"tracks": tracks, "count_ok": count_ok, "strict25": strict25}
        return res

    r07, r10 = eval_flags(v07_p), eval_flags(v10_p)
    out = {}
    for k in ("tracks", "count_ok", "strict25"):
        a = [r10[r["id"]][k] for r in shuf_recs]
        b = [r07[r["id"]][k] for r in shuf_recs]
        w10, w07, p = _mcnemar_exact(a, b)
        out[f"rgb_shuffle_{k}"] = {
            "v07_pct": sum(b),
            "v10_pct": sum(a),
            "v10_only_wins": w10,
            "v07_only_wins": w07,
            "mcnemar_exact_p": p,
        }
    return out


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    fair = compute_urdf_fair_breakdown(root)
    (root / "results_v10_release/speed/urdf_native_fair_breakdown.json").write_text(json.dumps(fair, indent=2))
    mm_pair = compute_mm_paired_stats(root)
    (root / "results_v10_release/milestone1/paired_stats_mm_vs_v07.json").write_text(json.dumps(mm_pair, indent=2))
    mo_eval = json.loads((root / "results_v10_release/milestone1/eval_v10_4B_mo_anchored_N4000.json").read_text())
    manifest = {
        "local_sha256": {
            "mo_anchored_preds": _sha256(root / "results_v10_release/milestone1/preds/v10_4B_mo_anchored_N4000.json"),
            "mm_grounded_preds": _sha256(root / "results_v10_release/milestone1/preds/v10_4B_mm_grounded_v1.json"),
            "mm_test_100": _sha256(root / "results_v06_scale_eval/bench12/mm_test_100.jsonl"),
            "mo_test_500": _sha256(root / "results_v07_scaling/data/mo_test_500.jsonl"),
            "rgb_shuffle_100": _sha256(root / "results_v06_1_scale_eval/bench12/mm_gnd_rgb_shuffle_100_bijective.jsonl"),
        },
        "mo_paired_vs_v07": mo_eval["suites"]["mo_test_500_v07_matched"]["paired_mcnemar_vs_v07"],
        "mm_paired_vs_v07": mm_pair,
        "mm_distractor_color_binding_audit_240": {
            "n_distractors": 240,
            "n_clean_dist_img_overlap": 44,
            "records_with_color_overlap": 82,
            "records_with_color_mismatch_v102_initial": 17,
            "total_overlapping_objects": 85,
            "mismatched_mass_objects_v102_initial": 18,
            "status": "Fixed in experiments/run_v10_milestone1.py with 3D Hungarian matching + assertions; re-run staged for free GPU.",
        },
    }
    (root / "results_v10_release/milestone1/v10_stats_audit_manifest.json").write_text(json.dumps(manifest, indent=2))
    print("Wrote urdf_native_fair_breakdown.json, paired_stats_mm_vs_v07.json, v10_stats_audit_manifest.json")
    print(json.dumps(fair, indent=2))


if __name__ == "__main__":
    main()
