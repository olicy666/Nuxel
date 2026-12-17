"""Comprehensive unit & regression tests for Nuxel v0.7 Scaling Law pipeline (`nuxel/v07_scaling.py` & `nuxel/v07_eval.py`).

Directly verifies EVERY Astra Round-1 & Round-2 counterexample and Gate G03-G07 invariant:
1. Equal-information v0.7 prompts (Canon == NonCanon byte-identical; legacy Physel-3D mapping present).
2. Strict JSON precision grid (accepts `0.2 == 0.20`, rejects `0.20009` & `1500.5` for integer `k`).
3. Strict Opaque10 smallest-3 quat domain check (100% legal SO(3) pass, out-of-domain rejected without silent repair).
4. Symmetry-invariant evaluation & MuJoCo parity (45-deg rotated cylinder & randomized octahedral symmetries achieve
   100% verdict parity; illegal 45-deg rotated box fails 0%!).
5. Direct Q_10(q*) supervision yields 100% Codec-Optimal Exact on noisy non-divisible worlds for ALL 4 codecs!
6. Symmetry-invariant & shape-verified CF-80 evaluator:
   - Randomized-symmetry FullDecimal Oracle -> 100% pass
   - Direct Q_10(q*) Opaque10 Oracle -> 100% pass
   - Negative control #1 (both arms ellipsoid eps=(1.0, 1.0)) -> 0% pass!
   - Negative control #2 (copy one arm's answer to both arms) -> 0% pass!
7. Balanced 240-world text superblock & 24-world MM superblock exact stratum balance & prefix determinism.
8. Analytical Tier-3 ban-set rejects boundary-crossing noisy quotients cleanly & achieves low rejection rate.
9. Axis 4 Multi-Object generator (K=1..8) support graph, pre-verified clear slide axes, independent per-object probes
   (no global `is_stacked` skip!), stack_base_support_check, and `executed_probe_count != eligible_probe_count` rejection.
10. Axis 3 in-support wall diagnostic (8mm vs 13mm) byte-identical prompts + 3 wall metrics + unified 28x18 camera audit.
11. Confirmatory H1-H6 Holm-Bonferroni, survivor-bias-free 4-part continuous summaries, 2-param power-law fit,
    and M_eff 4-category censoring classification.
"""

from __future__ import annotations

import copy
import json
from decimal import Decimal

import numpy as np
import pytest

from nuxel.canonical import canonicalize_world
from nuxel.factory import (
    ARCHETYPES,
    _make_belief,
    _table_body,
    make_hollow_vessel,
    randomize_world_symmetries,
)
from nuxel.field import PhysicsField
from nuxel.primitives import Nuxel, NuxelBody, quat_normalize
from nuxel.tokenizer import NuxelTokenizer, encode_world_codec
from nuxel.v05_multimodal import MM_FAMILIES, audit_mm_prompt_zero_geom_leak
from nuxel.v07_eval import (
    compute_confirmatory_h1_h6,
    compute_meff_bootstrap,
    evaluate_cf80_v07,
    evaluate_mm_world_v07,
    evaluate_vcf_v07,
    evaluate_world_v07,
    fit_power_law_2param,
    strict_decode_v07,
    summarize_continuous_v07,
)
from nuxel.v07_scaling import (
    audit_mm_camera_projections_v07,
    build_analytical_test_ban_sets,
    build_direct_obs_targets_v07,
    check_obs_hits_analytical_ban,
    generate_v07_mm_corpus,
    generate_v07_multiobj_corpus,
    generate_v07_text_corpus,
    generate_v07_wall_insupport_20,
    get_v07_system_prompt,
)
from nuxel.world import NuxelWorld


def _has_mujoco() -> bool:
    try:
        import mujoco  # noqa: F401
        return True
    except ImportError:
        return False


def _get_verifier():
    if not _has_mujoco():
        return None
    from nuxel.bridges.mujoco_bridge import MuJoCoVerifier
    return MuJoCoVerifier()


# ------------------------------------------------------------------------------
# 1. Equal-Information Prompts
# ------------------------------------------------------------------------------

def test_v07_prompts_equal_info_and_legacy_mapping():
    p_can = get_v07_system_prompt("full_decimal", "text")
    p_nc = get_v07_system_prompt("full_decimal_noncanonical", "text")
    p_js = get_v07_system_prompt("compact_json", "text")
    p_op = get_v07_system_prompt("opaque_10bit", "text")
    assert p_can == p_nc, "Canonical and NonCanonical MUST receive byte-identical system prompts!"
    for p in (p_can, p_js, p_op):
        assert "Physel-3D" in p and "Nuxel" in p
    p_mm = get_v07_system_prompt("full_decimal", "mm")
    assert "oblique_full" in p_mm and "topdown_zoom" in p_mm


# ------------------------------------------------------------------------------
# 2. Strict JSON Precision Grid & Opaque10 Smallest-3 Quat Domain Checks (P0-5)
# ------------------------------------------------------------------------------

def test_strict_compact_json_precision_grid():
    w = canonicalize_world(
        NuxelWorld(
            field=PhysicsField(scale_ref_m=0.10, mass_ref_kg=0.50, gravity_mps2=(0.0, 0.0, -9.81)),
            bodies=[
                _table_body(0.60, 0.50, 0.05),
                NuxelBody("obj0", "rigid", [
                    Nuxel("p0", [0.10, -0.05, 0.051], [1, 0, 0, 0], [0.05, 0.04, 0.05], [0.20, 0.20],
                          belief=_make_belief(0.42, 0.35, 1500.0, 12.5, rel_m=0.20))
                ]),
            ],
        ),
        True, True,
    )
    js_ok = encode_world_codec(w, "compact_json", canonicalize=False)
    d_ok = strict_decode_v07(js_ok, "compact_json")
    assert d_ok["grammar_valid"] and d_ok["precision_grid_valid"]

    # Trailing-zero-omitted JSON (`0.2` == `0.20`) MUST be accepted!
    obj = json.loads(js_ok)
    assert obj["b"][1]["p"][0][11] == 0.2  # eps1=0.20 serialized as 0.2 in Python json
    assert strict_decode_v07(json.dumps(obj, separators=(",", ":")), "compact_json")["grammar_valid"]

    # Astra P0-5 counterexample: `0.20009` in a 2-decimal (or 4-decimal) field MUST BE REJECTED!
    bad1 = copy.deepcopy(obj)
    bad1["b"][1]["p"][0][14] = 0.35009  # friction (2 decimals)
    d_bad1 = strict_decode_v07(json.dumps(bad1, separators=(",", ":")), "compact_json")
    assert not d_bad1["precision_grid_valid"]
    assert not d_bad1["grammar_valid"]

    bad2 = copy.deepcopy(obj)
    bad2["b"][1]["p"][0][2] = 0.10009  # pos x (4 decimals)
    d_bad2 = strict_decode_v07(json.dumps(bad2, separators=(",", ":")), "compact_json")
    assert not d_bad2["precision_grid_valid"]
    assert not d_bad2["grammar_valid"]

    bad3 = copy.deepcopy(obj)
    bad3["b"][1]["p"][0][15] = 1500.5  # stiffness k (0 decimals!)
    d_bad3 = strict_decode_v07(json.dumps(bad3, separators=(",", ":")), "compact_json")
    assert not d_bad3["precision_grid_valid"]
    assert not d_bad3["grammar_valid"]


def test_strict_opaque10_quat_domain_check():
    tok = NuxelTokenizer(n_bins=1024)
    rng = np.random.default_rng(12345)
    # 1. Verify 200 random legal SO(3) unit quaternions ALL pass strict_decode_v07!
    for _ in range(200):
        q = quat_normalize(rng.normal(size=4))
        w = NuxelWorld(
            field=PhysicsField(scale_ref_m=0.10, mass_ref_kg=0.50, gravity_mps2=(0.0, 0.0, -9.81)),
            bodies=[
                _table_body(0.60, 0.50, 0.05),
                NuxelBody("obj0", "rigid", [
                    Nuxel("p0", [0.10, 0.0, 0.051], q, [0.05, 0.05, 0.05], [0.20, 0.20],
                          belief=_make_belief(0.42, 0.35, 1500.0, 12.5))
                ]),
            ],
        )
        s = tok.encode_to_str(w, canonicalize=False)
        dec = strict_decode_v07(s, "opaque_10bit")
        assert dec["grammar_valid"] and dec["opaque_quat_domain_valid"], f"Legal SO(3) quat rejected: {dec['error']}"

    # 2. Out-of-domain smallest-3 quat bins (e.g., all 3 components = 950 -> ~0.61 -> norm_sq > 1.1) MUST BE REJECTED!
    lines = s.splitlines()
    for idx, ln in enumerate(lines):
        if ln.startswith("P "):
            cols = ln.split()
            cols[6] = cols[7] = cols[8] = "950"
            lines[idx] = " ".join(cols)
            break
    bad_s = "\n".join(lines)
    dec_bad = strict_decode_v07(bad_s, "opaque_10bit")
    assert not dec_bad["opaque_quat_domain_valid"]
    assert not dec_bad["grammar_valid"]
    assert dec_bad["opaque_quat_repair_attempts"] >= 1


# ------------------------------------------------------------------------------
# 3. Symmetry-Invariant Evaluation & Illegal 45-Deg Box Negative Control (G03-A)
# ------------------------------------------------------------------------------

def test_symmetry_invariant_cylinder_and_illegal_box_control():
    verifier = _get_verifier()
    # Build a hollow cup (axisymmetric) AND a non-axisymmetric rigid block on a table
    w_cup = canonicalize_world(
        NuxelWorld(
            field=PhysicsField(scale_ref_m=0.10, mass_ref_kg=0.50, gravity_mps2=(0.0, 0.0, -5.20)),
            bodies=[
                _table_body(0.65, 0.55, 0.05),
                make_hollow_vessel("cup0", "elastoplastic", (0.05, -0.04), 0.050, 0.056, 0.010,
                                   _make_belief(0.20, 0.34, 1500.0, 7.5, rel_m=0.15), is_bowl=False),
            ],
        ),
        True, True,
    )
    meta_cup = {
        "archetype": "hollow_cup", "gravity_band": "test_interp", "gravity_z": -5.20,
        "table_half_size": [0.65, 0.55, 0.05],
        "objects": [{
            "kind": "hollow_cup", "regime": "elastoplastic", "x": 0.05, "y": -0.04, "z": 0.057,
            "sx": 0.050, "sy": 0.050, "sz": 0.056, "hollow": True, "wall": 0.010,
            "mass": 0.20, "friction": 0.34, "stiffness": 1500.0, "yield_f": 7.5,
            "probe_normal_n": 3.50, "probe_dx_mm": 1.3,
        }],
    }
    rec_cup = {"id": "cup_sym", "world_hash": "cup1", "archetype": "hollow_cup", "gravity_band": "test_interp",
               "nuxir_json": w_cup.to_nuxir("json", include_diagnostics=False), "meta": meta_cup}

    # Rotate hollow cup by 45 degrees around Z (Astra P0-1 counterexample that previously inflated extents by 29.3 mm!)
    w_cup_45 = copy.deepcopy(w_cup)
    q45 = np.array([np.cos(np.pi / 8.0), 0.0, 0.0, np.sin(np.pi / 8.0)], dtype=float)
    for p in w_cup_45.bodies[1].nuxels:
        p.quat = q45.copy()
    s_can = encode_world_codec(w_cup, "full_decimal", canonicalize=False)
    s_45 = encode_world_codec(w_cup_45, "full_decimal", canonicalize=False)
    s_nc = encode_world_codec(randomize_world_symmetries(w_cup, np.random.default_rng(77)), "full_decimal", canonicalize=False)

    cache = {}
    ev_can = evaluate_world_v07(s_can, rec_cup, "full_decimal", "sym_test", verifier=verifier, gt_rollout_cache=cache)
    ev_45 = evaluate_world_v07(s_45, rec_cup, "full_decimal_noncanonical", "sym_test", verifier=verifier, gt_rollout_cache=cache)
    ev_nc = evaluate_world_v07(s_nc, rec_cup, "full_decimal_noncanonical", "sym_test", verifier=verifier, gt_rollout_cache=cache)

    for ev_alt in (ev_45, ev_nc):
        for k in ("grammar_valid", "full_scene_geom_ok", "csg_geometry_ok", "acc_material_5pct",
                  "mujoco_stable", "gt_controlled_rollout_ok", "s_joint_dyn", "s_joint_full"):
            assert ev_alt[k] == ev_can[k], f"Symmetry parity violated on {k}: {ev_alt[k]} vs {ev_can[k]}"
        assert ev_alt["ext_err_mm"] < 0.05, f"45-deg rotated cylinder inflated extents: {ev_alt['ext_err_mm']} mm"

    # Illegal negative control (R2-P1-3): rotate a NON-axisymmetric box by 45 deg around Z -> MUST FAIL geometry!
    w_box = canonicalize_world(
        NuxelWorld(
            field=PhysicsField(scale_ref_m=0.10, mass_ref_kg=0.50, gravity_mps2=(0.0, 0.0, -5.20)),
            bodies=[
                _table_body(0.65, 0.55, 0.05),
                NuxelBody("box0", "rigid", [
                    Nuxel("p0", [0.05, -0.04, 0.051], [1, 0, 0, 0], [0.060, 0.050, 0.050], [0.20, 0.20],
                          belief=_make_belief(0.55, 0.34, 1500.0, 20.0))
                ]),
            ],
        ),
        True, True,
    )
    meta_box = {
        "archetype": "rigid_block", "gravity_band": "test_interp", "gravity_z": -5.20,
        "table_half_size": [0.65, 0.55, 0.05],
        "objects": [{
            "kind": "rigid_block", "regime": "rigid", "x": 0.05, "y": -0.04, "z": 0.051,
            "sx": 0.060, "sy": 0.050, "sz": 0.050, "hollow": False,
            "mass": 0.55, "friction": 0.34, "stiffness": 1500.0, "yield_f": 20.0,
            "probe_normal_n": 3.50, "probe_dx_mm": 1.3,
        }],
    }
    rec_box = {"id": "box_neg", "world_hash": "box1", "archetype": "rigid_block", "gravity_band": "test_interp",
               "nuxir_json": w_box.to_nuxir("json", include_diagnostics=False), "meta": meta_box}
    w_box_45 = copy.deepcopy(w_box)
    w_box_45.bodies[1].nuxels[0].quat = q45.copy()
    s_box_45 = encode_world_codec(w_box_45, "full_decimal", canonicalize=False)
    ev_box_45 = evaluate_world_v07(s_box_45, rec_box, "full_decimal_noncanonical", "neg_ctrl", verifier=None)
    assert not ev_box_45["full_scene_geom_ok"], "Illegal 45-deg rotated box MUST FAIL full_scene_geom_ok!"


# ------------------------------------------------------------------------------
# 4. Direct Q_10(q*) Supervision & 100% Codec-Optimal Exact Across All 4 Codecs
# ------------------------------------------------------------------------------

def test_direct_q10_supervision_all4_codecs_100pct_exact():
    recs, stats = generate_v07_text_corpus(n_samples=24, split="test", seed=77701, verify_with_mujoco=False, n_workers=1)
    assert len(recs) == 24
    hard_recs = [r for r in recs if r["obs_mode"] == "noisy15"]
    assert len(hard_recs) > 0
    for codec in ("full_decimal", "full_decimal_noncanonical", "compact_json", "opaque_10bit"):
        for r in hard_recs:
            ev = evaluate_world_v07(r["hard_targets"][codec], r, codec=codec, suite_name="unit_noisy", verifier=None)
            assert ev["grammar_valid"], f"{codec} failed grammar on {r['id']}: {ev['parse_error']}"
            assert ev["codec_optimal_exact"], f"{codec} failed Codec-Optimal Exact on {r['id']}!"
            assert ev["acc_material_5pct"], f"{codec} failed acc_material_5pct on {r['id']}!"
            if codec != "opaque_10bit" or not ev["has_hollow"]:
                assert ev["full_scene_geom_ok"], f"{codec} failed full_scene_geom_ok on {r['id']}!"


# ------------------------------------------------------------------------------
# 5. Symmetry-Invariant & Shape-Verified CF-80 Evaluator (G03-B, R2-P0-1)
# ------------------------------------------------------------------------------

def test_cf80_v07_sym_opaque_and_negative_controls():
    # Construct 4 synthetic CF pairs (one per subtype!) to test positive & negative controls rigorously
    cf_recs = []
    oracle_dec_nc_preds = []
    oracle_op10_preds = []
    neg_ellipsoid_preds = []
    neg_copy_arm_preds = []

    configs = [
        ("p_grav", "cf_grav_noisy_denom", (-11.20, 0.20, 0.34, 1500.0, 20.0, 3.30, 1.3), (-4.00, 0.56, 0.34, 1500.0, 20.0, 3.30, 1.3)),
        ("p_fric", "cf_fric_noisy_denom", (-4.80, 0.54, 0.30, 1500.0, 20.0, 6.00, 1.3), (-4.80, 0.54, 0.60, 1500.0, 20.0, 3.00, 1.3)),
        ("p_sden", "cf_stiff_wide_denom", (-4.80, 0.54, 0.34, 1400.0, 20.0, 3.30, 2.3), (-4.80, 0.54, 0.34, 2927.0, 20.0, 3.30, 1.1)),
        ("p_snum", "cf_stiff_wide_num", (-4.80, 0.54, 0.34, 1400.0, 20.0, 3.30, 1.7), (-4.80, 0.54, 0.34, 3600.0, 20.0, 3.30, 1.7)),
    ]
    rng = np.random.default_rng(999)
    for pid, ct, lo_cfg, hi_cfg in configs:
        arm_worlds = {}
        arm_recs = {}
        for arm_name, (gz, m, mu, k, yf, n_ld, dx_mm) in (("LOW", lo_cfg), ("HIGH", hi_cfg)):
            w = canonicalize_world(
                NuxelWorld(
                    field=PhysicsField(scale_ref_m=0.10, mass_ref_kg=0.50, gravity_mps2=(0.0, 0.0, gz)),
                    bodies=[
                        _table_body(0.64, 0.56, 0.05),
                        NuxelBody("block", "rigid", [
                            Nuxel("p0", [0.08, -0.06, 0.051], [1, 0, 0, 0], [0.060, 0.050, 0.050], [0.20, 0.20],
                                  belief=_make_belief(m, mu, k, yf, rel_m=0.18))
                        ]),
                    ],
                ),
                True, True,
            )
            meta = {
                "archetype": "planetary_lift_scene", "gravity_band": "test_interp", "gravity_z": gz,
                "table_half_size": [0.64, 0.56, 0.05],
                "objects": [{
                    "kind": "rigid_block", "regime": "rigid", "x": 0.08, "y": -0.06, "z": 0.051,
                    "sx": 0.060, "sy": 0.050, "sz": 0.050, "hollow": False,
                    "mass": m, "rel_m": 0.18, "friction": mu, "stiffness": k, "yield_f": yf,
                    "probe_normal_n": n_ld, "probe_dx_mm": dx_mm,
                }],
            }
            rec = {
                "id": f"{pid}_{arm_name}", "cf_pair_id": pid, "cf_type": ct, "cf_arm": arm_name,
                "nuxir_json": w.to_nuxir("json", include_diagnostics=False), "meta": meta,
            }
            cf_recs.append(rec)
            arm_worlds[arm_name] = w
            arm_recs[arm_name] = rec

            # Randomized legal symmetry (NonCanon Oracle) -> MUST PASS 100%!
            w_nc = randomize_world_symmetries(w, rng)
            oracle_dec_nc_preds.append({"id": rec["id"], "prediction": encode_world_codec(w_nc, "full_decimal", canonicalize=False)})
            # Direct Opaque10 Oracle -> MUST PASS 100%!
            oracle_op10_preds.append({"id": rec["id"], "prediction": encode_world_codec(w, "opaque_10bit", canonicalize=False)})
            # Negative control #1 (Astra R2-P0-1): replace block with ellipsoid eps=(1.0, 1.0) on BOTH arms -> MUST FAIL 0%!
            w_ell = copy.deepcopy(w)
            w_ell.bodies[1].nuxels[0].eps = np.array([1.0, 1.0], dtype=float)
            neg_ellipsoid_preds.append({"id": rec["id"], "prediction": encode_world_codec(w_ell, "full_decimal", canonicalize=False)})

        # Negative control #2: copy LOW arm's exact answer to BOTH arms -> MUST FAIL 0%!
        s_lo_copy = encode_world_codec(arm_worlds["LOW"], "full_decimal", canonicalize=False)
        neg_copy_arm_preds.append({"id": arm_recs["LOW"]["id"], "prediction": s_lo_copy})
        neg_copy_arm_preds.append({"id": arm_recs["HIGH"]["id"], "prediction": s_lo_copy})

    r_nc = evaluate_cf80_v07(oracle_dec_nc_preds, cf_recs, codec="full_decimal_noncanonical")
    r_op = evaluate_cf80_v07(oracle_op10_preds, cf_recs, codec="opaque_10bit")
    r_ell = evaluate_cf80_v07(neg_ellipsoid_preds, cf_recs, codec="full_decimal")
    r_cpy = evaluate_cf80_v07(neg_copy_arm_preds, cf_recs, codec="full_decimal")

    assert r_nc["overall_cf_pass_pct"] == 100.0, f"NonCanon CF-80 Oracle failed: {r_nc}"
    assert r_op["overall_cf_pass_pct"] == 100.0, f"Opaque10 CF-80 Oracle failed: {r_op}"
    assert r_ell["overall_cf_pass_pct"] == 0.0, f"Ellipsoid negative control MUST score 0%: {r_ell}"
    assert r_cpy["overall_cf_pass_pct"] == 0.0, f"Copy-arm negative control MUST score 0%: {r_cpy}"


# ------------------------------------------------------------------------------
# 6. Balanced 240/24 Superblocks & Analytical Tier-3 Ban Sets (G04, G05)
# ------------------------------------------------------------------------------

def test_balanced_text_240_and_mm_24_superblocks():
    recs_t, st_t = generate_v07_text_corpus(n_samples=240, split="train", seed=70100, verify_with_mujoco=False, n_workers=1)
    assert len(recs_t) == 240
    assert st_t["analytical_ban_rate_pct"] < 15.0
    assert st_t["max_realized_noisy15_pct"] <= 1.61
    # Exact stratum counts in one 240-world superblock!
    for a in ARCHETYPES:
        assert sum(r["archetype"] == a for r in recs_t) == 40
    assert sum(r["obs_mode"] == "clean4" for r in recs_t) == 48   # 20%
    assert sum(r["obs_mode"] == "round2" for r in recs_t) == 96   # 40%
    assert sum(r["obs_mode"] == "noisy15" for r in recs_t) == 96  # 40%
    assert sum(r["prompt_mode"] == "prompt_si" for r in recs_t) == 60           # 25%
    assert sum(r["prompt_mode"] == "prompt_derived_easy" for r in recs_t) == 60 # 25%
    assert sum(r["prompt_mode"] == "prompt_derived_hard" for r in recs_t) == 120 # 50%

    # Verify analytical Tier-3 ban-set actually blocked every training observed quotient from test intervals!
    ban = build_analytical_test_ban_sets()
    for r in recs_t:
        hit, reasons = check_obs_hits_analytical_ban(r["obs_quotients"], ban)
        assert not hit, f"Training record {r['id']} crossed analytical ban set: {reasons}"

    # Verify 24-world MM superblock balance + 28x18 camera audit (G06) + 20-pair in-support wall diagnostic
    recs_m, _ = generate_v07_mm_corpus(n_samples=24, split="train", seed=70300, verify_with_mujoco=False, n_workers=1)
    assert len(recs_m) == 24
    for fam in MM_FAMILIES:
        assert sum(r["archetype"] == fam for r in recs_m) == 4
    assert sum(r["prompt_mode"] == "prompt_mm_si" for r in recs_m) == 12
    assert sum(r["prompt_mode"] == "prompt_mm_hard" for r in recs_m) == 12
    cam_aud = audit_mm_camera_projections_v07(recs_m, u_res=28, v_res=18)
    assert cam_aud["view1_table_clipped_worlds"] == 0
    assert cam_aud["view1_dyn_clipped_worlds"] == 0
    assert cam_aud["view2_dyn_clipped_worlds"] == 0

    wall20 = generate_v07_wall_insupport_20(seed=70399, verify_with_mujoco=False)
    assert len(wall20) == 40
    cam_w20 = audit_mm_camera_projections_v07(wall20, u_res=28, v_res=18)
    assert cam_w20["view1_table_clipped_worlds"] == 0 and cam_w20["view2_dyn_clipped_worlds"] == 0
    # Oracle evaluation on wall20 -> 100% on all 3 wall metrics!
    w20_preds = [{"id": r["id"], "prediction": r["targets"]["full_decimal"]} for r in wall20]
    w20_ev = evaluate_vcf_v07(w20_preds, wall20, codec="full_decimal")
    assert w20_ev["wall_strict_abs_diff_pct"] == 100.0
    assert w20_ev["wall_legacy_diff_only_pct"] == 100.0
    assert w20_ev["wall_directional_05mm_pct"] == 100.0


# ------------------------------------------------------------------------------
# 7. Axis 4 Multi-Object (K=1..8) Independent Probes & Strict Coverage (R2-P0-3)
# ------------------------------------------------------------------------------

def test_axis4_multiobj_k1_to_k8_and_independent_probes():
    verifier = _get_verifier()
    recs, st = generate_v07_multiobj_corpus(
        counts_by_k={1: 1, 2: 1, 4: 1, 6: 1, 8: 2},
        split="test", seed=70499, verify_with_mujoco=(verifier is not None), n_workers=1,
    )
    assert len(recs) == 6
    cache = {}
    for r in recs:
        assert len(r["meta"]["objects"]) == r["k_bodies"]
        for o in r["meta"]["objects"]:
            if o["role"] == "free":
                assert o["slide_axis"] in ("+X", "-X", "+Y", "-Y")
        # Both Canon and NonCanon GT Oracles MUST pass 100% with exact probe count coverage!
        for codec in ("full_decimal", "full_decimal_noncanonical", "compact_json"):
            ev = evaluate_world_v07(
                r["targets"][codec], r, codec=codec, suite_name="unit_mo",
                verifier=verifier, gt_rollout_cache=cache,
            )
            assert ev["grammar_valid"] and ev["full_scene_geom_ok"] and ev["acc_material_5pct"] and ev["joint_edge_ok"]
            if verifier is not None:
                assert ev["executed_probe_count"] == ev["eligible_probe_count"] and ev["eligible_probe_count"] >= r["k_bodies"]
                assert ev["s_joint_full"], f"Axis 4 Oracle failed on {r['id']} ({codec}): {ev}"
                assert all(ev["obj_pass_flags"])

    # Drop one dynamic body from a K=8 prediction -> executed_probe_count != eligible_probe_count MUST fail s_joint_full!
    r8 = next(r for r in recs if r["k_bodies"] == 8)
    w8 = NuxelWorld.from_nuxir(r8["nuxir_json"], fmt="json")
    w7 = copy.deepcopy(w8)
    # Remove one non-fixed, non-articulated body
    rm_idx = next(i for i, b in enumerate(w7.bodies) if b.regime != "fixed" and b.regime != "articulated")
    w7.bodies.pop(rm_idx)
    s7 = encode_world_codec(w7, "full_decimal", canonicalize=True)
    ev7 = evaluate_world_v07(s7, r8, codec="full_decimal", suite_name="unit_mo", verifier=verifier, gt_rollout_cache=cache)
    assert not ev7["s_joint_full"]
    assert not ev7["gt_controlled_rollout_ok"]


# ------------------------------------------------------------------------------
# 8. Confirmatory H1-H6 Holm, Survivor-Bias-Free Summaries, Power Law & M_eff
# ------------------------------------------------------------------------------

def test_confirmatory_stats_powerlaw_and_meff_censoring():
    # 1. Confirmatory H1-H6 Holm-Bonferroni
    comps = [
        {"id": f"H{i+1}", "label": f"test_{i+1}",
         "a_flags": [True] * 90 + [False] * 10,
         "b_flags": [True] * (75 if i < 4 else 88) + [False] * (25 if i < 4 else 12)}
        for i in range(6)
    ]
    res = compute_confirmatory_h1_h6(comps, n_boot=500)
    assert len(res["hypotheses"]) == 6
    assert all(res["hypotheses"][i]["confirmed_fwer_05"] for i in range(4))
    assert not res["hypotheses"][4]["confirmed_fwer_05"]

    # 2. Survivor-bias-free continuous summary: valid error > cap is capped so failure never beats valid!
    rows_a = [{"e_arithmetic_pct": 0.5}, {"e_arithmetic_pct": 150.0}, {"e_arithmetic_pct": None}]
    rows_b = [{"e_arithmetic_pct": 1.0}, {"e_arithmetic_pct": 2.0}, {"e_arithmetic_pct": 3.0}]
    sc = summarize_continuous_v07(rows_a, "e_arithmetic_pct", cap=100.0, rows_b=rows_b)
    assert sc["n_valid"] == 2 and sc["valid_coverage_pct"] == 66.67
    assert abs(sc["capped_unconditional_mean"] - (0.5 + 100.0 + 100.0) / 3.0) < 1e-6
    assert sc["common_valid_paired"]["n_obs"] == 2

    # 3. 2-param power law recovery (exact noiseless synthetic y = 100 * N^(-0.5))
    ns = [1200, 3600, 10800, 30000]
    mat = np.array([[100.0 * (n ** -0.5)] * 50 for n in ns])
    fit = fit_power_law_2param(ns, mat, n_boot=500)
    assert abs(fit["alpha"] - 0.5) < 1e-3 and fit["r2_loglog"] > 0.9999

    # 4. M_eff censoring classification: unified point & bootstrap ratio algebra (P0-1)
    ns4 = [1200, 3600, 10800, 30000]
    ns3 = [1200, 3600, 10800]
    m_fast = np.array([[60.0] * 40, [85.0] * 40, [92.0] * 40, [96.0] * 40])
    m_slow = np.array([[40.0] * 40, [55.0] * 40, [75.0] * 40, [88.0] * 40])
    m_never = np.array([[30.0] * 40, [40.0] * 40, [50.0] * 40, [60.0] * 40])
    m_never3 = np.array([[0.0] * 40, [0.0] * 40, [0.0] * 40])
    m_above = np.array([[85.0] * 40, [90.0] * 40, [93.0] * 40, [95.0] * 40])
    m_nonmono = np.array([[70.0] * 40, [85.0] * 40, [75.0] * 40, [90.0] * 40])
    # Starts above target (0.65 <= 1.0) then dips above 1.0 (1.59) then back below 1.0 (0.58) -> MUST be non_identifiable!
    m_nonmono_start_ok = np.array([[0.65] * 40, [1.59] * 40, [0.58] * 40])

    r_fin = compute_meff_bootstrap(ns4, m_fast, ns4, m_slow, target_y=80.0, higher_is_better=True, n_boot=200)
    assert r_fin["point_category"] == "finite" and r_fin["point_meff"] > 3.0 and r_fin["bootstrap_category_pct"]["finite"] == 100.0
    r_rc = compute_meff_bootstrap(ns4, m_fast, ns4, m_never, target_y=80.0, higher_is_better=True, n_boot=200)
    assert r_rc["point_category"] == "right_censored" and r_rc["point_lower_bound_gt"] > 5.0 and r_rc["bootstrap_category_pct"]["right_censored"] == 100.0
    # Left(A<=1200) vs Right(B>10800) => M_eff = N_B/N_A > 10800/1200 = 9.0 (right_censored, matching 100% bootstrap!)
    r_lr = compute_meff_bootstrap(ns4, m_above, ns3, m_never3, target_y=80.0, higher_is_better=True, n_boot=200)
    assert r_lr["point_category"] == "right_censored" and r_lr["point_lower_bound_gt"] == 9.0 and r_lr["bootstrap_category_pct"]["right_censored"] == 100.0
    # Left(A<=1200) vs Finite(B) => M_eff >= N_B/1200 (right_censored!)
    r_lf = compute_meff_bootstrap(ns4, m_above, ns4, m_slow, target_y=80.0, higher_is_better=True, n_boot=200)
    assert r_lf["point_category"] == "right_censored" and r_lf["point_lower_bound_gt"] > 10.0 and r_lf["bootstrap_category_pct"]["right_censored"] == 100.0
    # Finite(A) vs Left(B<=1200) => M_eff <= 1200/N_A (left_censored!)
    r_fl = compute_meff_bootstrap(ns4, m_slow, ns4, m_above, target_y=80.0, higher_is_better=True, n_boot=200)
    assert r_fl["point_category"] == "left_censored" and r_fl["point_upper_bound_lt"] < 0.1 and r_fl["bootstrap_category_pct"]["left_censored"] == 100.0
    # Both right-censored => non_identifiable!
    r_rr = compute_meff_bootstrap(ns4, m_never, ns4, m_never, target_y=80.0, higher_is_better=True, n_boot=200)
    assert r_rr["point_category"] == "non_identifiable" and r_rr["bootstrap_category_pct"]["non_identifiable"] == 100.0
    # Non-monotone (including starting on satisfied side then leaving) => non_identifiable!
    r_ni = compute_meff_bootstrap(ns4, m_nonmono, ns4, m_slow, target_y=80.0, higher_is_better=True, n_boot=200)
    assert r_ni["point_category"] == "non_identifiable"
    r_ni2 = compute_meff_bootstrap(ns3, m_nonmono_start_ok, ns3, m_never3 + 2.0, target_y=1.0, higher_is_better=False, n_boot=200)
    assert r_ni2["curve_a_status"] == "non_identifiable" and r_ni2["point_category"] == "non_identifiable"


def test_wall_thickness_exact_decimal_boundaries_p0_2():
    """Exact Decimal wall-thickness boundary test closing Astra P0-2 (err == 3.0mm MUST FAIL; diff == 0.5mm MUST FAIL)."""
    from nuxel.v07_eval import evaluate_vcf_v07

    def _make_hollow_world(r_out_m: float, wall_m: float) -> str:
        r_in = round(r_out_m - wall_m, 4)
        w = canonicalize_world(
            NuxelWorld(
                field=PhysicsField(scale_ref_m=0.10, mass_ref_kg=0.50, gravity_mps2=(0.0, 0.0, -9.81)),
                bodies=[
                    _table_body(0.60, 0.50, 0.05),
                    NuxelBody("cup0", "rigid", [
                        Nuxel("p0", [0.0, 0.0, 0.051], [1, 0, 0, 0], [r_out_m, r_out_m, 0.050], [0.20, 1.00],
                              belief=_make_belief(0.50, 0.40, 1500.0, 20.0)),
                        Nuxel("p1", [0.0, 0.0, 0.060], [1, 0, 0, 0], [r_in, r_in, 0.042], [0.20, 1.00],
                              sign=-1, level=1, parent_pid="p0",
                              belief=_make_belief(0.0, 0.40, 1500.0, 20.0)),
                    ]),
                ],
            ),
            True, True,
        )
        return encode_world_codec(w, "full_decimal", canonicalize=True)

    # Exact Astra P0-2 counterexample: GT=(8mm, 13mm), Pred=(11mm via 0.030-0.019, 15mm via 0.030-0.015) -> err_thin == 3.0mm MUST FAIL!
    recs = [
        {"id": "p0_thin", "cf_pair_id": "p0", "cf_type": "vis_cf_wall_insupport", "cf_role": "thin", "meta": {"objects": [{"wall": 0.008}]}},
        {"id": "p0_thick", "cf_pair_id": "p0", "cf_type": "vis_cf_wall_insupport", "cf_role": "thick", "meta": {"objects": [{"wall": 0.013}]}},
    ]
    # 1. Exact err == 3.0 mm (0.030 - 0.019 = 11.0 mm vs 8.0 mm): strict MUST FAIL, legacy (|4-5|=1<3) PASS, dir05 (4>0.5) PASS!
    res_eq3 = evaluate_vcf_v07(
        [{"id": "p0_thin", "prediction": _make_hollow_world(0.030, 0.011)},
         {"id": "p0_thick", "prediction": _make_hollow_world(0.030, 0.015)}],
        recs, codec="full_decimal",
    )
    assert res_eq3["wall_strict_abs_diff_pct"] == 0.0, f"Exact 3.0mm boundary erroneously passed: {res_eq3}"
    assert res_eq3["wall_legacy_diff_only_pct"] == 100.0
    assert res_eq3["wall_directional_05mm_pct"] == 100.0

    # 2. err == 2.9 mm (10.9 mm vs 8.0 mm) and 2.0 mm (15.0 mm vs 13.0 mm): strict MUST PASS!
    res_lt3 = evaluate_vcf_v07(
        [{"id": "p0_thin", "prediction": _make_hollow_world(0.030, 0.0109)},
         {"id": "p0_thick", "prediction": _make_hollow_world(0.030, 0.0150)}],
        recs, codec="full_decimal",
    )
    assert res_lt3["wall_strict_abs_diff_pct"] == 100.0

    # 3. Exact diff == 0.5 mm (10.0 vs 10.5 mm): directional >0.5mm MUST FAIL; diff == 0.6 mm MUST PASS!
    res_eq05 = evaluate_vcf_v07(
        [{"id": "p0_thin", "prediction": _make_hollow_world(0.030, 0.0100)},
         {"id": "p0_thick", "prediction": _make_hollow_world(0.030, 0.0105)}],
        recs, codec="full_decimal",
    )
    assert res_eq05["wall_directional_05mm_pct"] == 0.0
    res_gt05 = evaluate_vcf_v07(
        [{"id": "p0_thin", "prediction": _make_hollow_world(0.030, 0.0100)},
         {"id": "p0_thick", "prediction": _make_hollow_world(0.030, 0.0106)}],
        recs, codec="full_decimal",
    )
    assert res_gt05["wall_directional_05mm_pct"] == 100.0

    # 4. Exact diff == 0.0 mm -> all three MUST FAIL!
    res_eq0 = evaluate_vcf_v07(
        [{"id": "p0_thin", "prediction": _make_hollow_world(0.030, 0.0100)},
         {"id": "p0_thick", "prediction": _make_hollow_world(0.030, 0.0100)}],
        recs, codec="full_decimal",
    )
    assert res_eq0["wall_strict_abs_diff_pct"] == 0.0 and res_eq0["wall_legacy_diff_only_pct"] == 0.0 and res_eq0["wall_directional_05mm_pct"] == 0.0
