"""Unit tests for Physel-3D v0.4 (Bench 10): Closest-to-Identity Canonicalization,
45-deg Quantization Fixed-Point (No 2-Cycle), Trace-Boundary Invariance, Uncertainty Tie-Break,
OOD Continuous-Law Disjointness, 48-Pair Independent Counterfactuals, and Stratified 1:1:2 Schedule.
"""

import re

import numpy as np
import pytest

from physel3d import (
    GaussianParam,
    MaterialBelief,
    MuJoCoVerifier,
    Physel,
    PhyselBody,
    PhyselWorld,
    PhysicsField,
    SUPPORTED_CODECS,
    audit_prompt_leakage,
    build_stratified_mixed_schedule,
    canonicalize_physel,
    canonicalize_world,
    decode_world_codec,
    encode_world_codec,
    generate_v04_counterfactual_pairs,
    generate_v04_corpus,
    quat_normalize,
    quat_to_rotmat,
    rotmat_to_quat,
    strip_calc_prefix,
)
from physel3d.canonical import D4_Z_GROUP, OCTAHEDRAL_GROUP
from experiments.eval_bench10 import (
    _build_cf_numerator_only_oracle,
    evaluate_v04_counterfactual_pairs,
    evaluate_world_against_gt,
)


def test_v04_closest_identity_canonicalization_and_45deg_fixed_point():
    # 1. Astra M3 counterexample [0.66001, 0.66002, 0.05]: stays at identity before & after 4-decimal encoding!
    p_near = Physel("p0", [0, 0, -0.05], [1, 0, 0, 0], [0.66001, 0.66002, 0.05], [0.12, 0.12])
    w_near = PhyselWorld(bodies=[PhyselBody("table", "fixed", [p_near])])
    for codec in ("full_decimal", "compact_json"):
        s1 = encode_world_codec(w_near, codec=codec, canonicalize=True)
        w1 = decode_world_codec(s1, codec=codec, strict=True)
        assert np.allclose(w1.bodies[0].physels[0].quat, [1, 0, 0, 0], atol=1e-6)
        assert encode_world_codec(w1, codec=codec, canonicalize=True) == s1

    # 2. Upright rectangular table with ty > tx (0.55 < 0.71) stays at q=[1,0,0,0] across ALL 24 O_24 perturbations!
    ref_table = Physel("p0", [0, 0, -0.05], [1, 0, 0, 0], [0.55, 0.71, 0.05], [0.12, 0.12])
    c_ref = canonicalize_physel(ref_table)
    assert np.allclose(c_ref.quat, [1, 0, 0, 0], atol=1e-9)
    assert np.allclose(c_ref.size, [0.55, 0.71, 0.05], atol=1e-9)
    for P, perm in OCTAHEDRAL_GROUP:
        p_pert = Physel("p0", [0, 0, -0.05], rotmat_to_quat(P), np.array([0.55, 0.71, 0.05])[list(perm)], [0.12, 0.12])
        c_p = canonicalize_physel(p_pert)
        assert np.allclose(c_p.quat, c_ref.quat, atol=1e-9)
        assert np.allclose(c_p.size, c_ref.size, atol=1e-9)

    # 3. Astra P0-1 exact 45-deg quantization 2-cycle counterexample (both O_24 and D4_Z): ZERO 2-cycle!
    q45 = quat_normalize([np.cos(np.pi / 8.0), 0.0, 0.0, np.sin(np.pi / 8.0)])
    for eps in ([0.20, 0.20], [0.20, 0.40]):
        w45 = PhyselWorld(bodies=[PhyselBody("b", "rigid", [
            Physel("p0", [0.1, -0.05, 0.05], q45, [0.07, 0.05, 0.04], eps)
        ])])
        for codec in ("full_decimal", "compact_json"):
            s1 = encode_world_codec(w45, codec=codec, canonicalize=True)
            w1 = decode_world_codec(s1, codec=codec, strict=True)
            s2 = encode_world_codec(w1, codec=codec, canonicalize=True)
            w2 = decode_world_codec(s2, codec=codec, strict=True)
            s3 = encode_world_codec(w2, codec=codec, canonicalize=True)
            assert s1 == s2 == s3, f"45-deg 2-cycle detected on {codec} eps={eps}"

    # 4. Astra P0-1 trace-rounding floating-point boundary counterexample
    q_edge = np.array([0.9238795409503053, 0.0, 0.0, 0.382683411991496])
    P_edge = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
    p_a = Physel("p0", [0, 0, 0.05], q_edge, [0.07, 0.05, 0.04], [0.2, 0.2])
    p_b = Physel("p0", [0, 0, 0.05], rotmat_to_quat(quat_to_rotmat(q_edge) @ P_edge), [0.05, 0.07, 0.04], [0.2, 0.2])
    ca, cb = canonicalize_physel(p_a), canonicalize_physel(p_b)
    assert np.allclose(ca.quat, cb.quat, atol=1e-6) and np.allclose(ca.size, cb.size, atol=1e-9)

    # 5. Astra P1 uncertainty tie-break counterexample (only mass.std differs: 0.10 vs 0.20)
    b1 = PhyselBody("a", "rigid", [Physel("p0", [0, 0, 0.05], [1, 0, 0, 0], [0.05]*3, [0.2, 0.2],
                                          belief=MaterialBelief(mass_kg=GaussianParam(0.50, 0.10)))])
    b2 = PhyselBody("b", "rigid", [Physel("p0", [0, 0, 0.05], [1, 0, 0, 0], [0.05]*3, [0.2, 0.2],
                                          belief=MaterialBelief(mass_kg=GaussianParam(0.50, 0.20)))])
    s_12 = encode_world_codec(PhyselWorld(bodies=[b1, b2]), "full_decimal", canonicalize=True)
    s_21 = encode_world_codec(PhyselWorld(bodies=[b2, b1]), "full_decimal", canonicalize=True)
    assert s_12 == s_21


def test_v04_ood_corpus_disjointness_stratified_schedule_and_cf48():
    tr, _ = generate_v04_corpus(24, split="train", seed=101, verify_with_mujoco=False)
    te, _ = generate_v04_corpus(12, split="test", seed=202, verify_with_mujoco=False, exclude_hashes={r["world_hash"] for r in tr})
    cf = generate_v04_counterfactual_pairs(seed=303, verify_with_mujoco=False)
    assert len(cf) == 96  # 48 pairs!

    # Disjoint gravities, normal loads, spring dx, and all 4 material properties
    tr_g = {round(abs(r["meta"]["gravity_z"]), 2) for r in tr}
    te_g = {round(abs(r["meta"]["gravity_z"]), 2) for r in te + cf}
    assert tr_g.isdisjoint(te_g)

    tr_n = {round(o["probe_normal_n"], 2) for r in tr for o in r["meta"]["objects"]}
    te_n = {round(o["probe_normal_n"], 2) for r in te + cf for o in r["meta"]["objects"]}
    assert tr_n.isdisjoint(te_n)

    tr_dx = {round(o["probe_dx_mm"], 2) for r in tr for o in r["meta"]["objects"]}
    te_dx = {round(o["probe_dx_mm"], 2) for r in te + cf for o in r["meta"]["objects"]}
    assert tr_dx.isdisjoint(te_dx)

    for prop in ("mass", "friction", "stiffness", "yield_f"):
        assert {o[prop] for r in tr for o in r["meta"]["objects"]}.isdisjoint(
            {o[prop] for r in te + cf for o in r["meta"]["objects"]}
        )

    # Zero same-field leaks + exact <calc> prefix strip + strict decode
    for r in tr + te + cf:
        assert audit_prompt_leakage(r["prompt_derived_hard"], r["meta"])["same_field_leaked_count"] == 0
        cblk, wpay = strip_calc_prefix(r["targets"]["full_decimal_calc_hard"], strict=True)
        assert cblk is not None and wpay == r["targets"]["full_decimal"]
        assert decode_world_codec(wpay, "full_decimal", strict=True) is not None

    # Exact fixed-numerator string match across ALL 24 denominator-varying CF pairs!
    cf_pairs = {}
    for r in cf:
        cf_pairs.setdefault(r["cf_pair_id"], {})[r["cf_arm"]] = r
    for pid, arms in cf_pairs.items():
        ct = arms["A"]["cf_type"]
        pa, pb = arms["A"]["prompt_derived_hard"], arms["B"]["prompt_derived_hard"]
        if ct == "cf_gravity_denom":
            assert re.search(r"weight=(\d+\.\d+)N", pa).group(1) == re.search(r"weight=(\d+\.\d+)N", pb).group(1)
        elif ct == "cf_friction_denom":
            assert re.search(r"breakaway_at_[0-9.]+N=(\d+\.\d+)N", pa).group(1) == re.search(r"breakaway_at_[0-9.]+N=(\d+\.\d+)N", pb).group(1)
        elif ct == "cf_stiffness_denom":
            assert re.search(r"spring_at_[0-9.]+mm=(\d+\.\d+)N", pa).group(1) == re.search(r"spring_at_[0-9.]+mm=(\d+\.\d+)N", pb).group(1)

    # Numerator-only oracle MUST fail 0/24 on denominator-varying pairs while FullDecimal_GT passes 48/48!
    gt_preds = [{"id": r["id"], "archetype": r["archetype"], "prediction": r["targets"]["full_decimal"]} for r in cf]
    ev_gt = evaluate_v04_counterfactual_pairs(gt_preds, codec="full_decimal", cf_records=cf)
    assert ev_gt["overall_cf_pass_pct"] == 100.0 and ev_gt["denom_only_cf_pass_pct"] == 100.0

    num_preds = _build_cf_numerator_only_oracle(cf)
    ev_num = evaluate_v04_counterfactual_pairs(num_preds, codec="full_decimal", cf_records=cf)
    assert ev_num["denom_only_cf_pass_pct"] == 0.0

    # Stratified 1:1:2 schedule: every world appears in Hard at least once across 2 epochs!
    sched = build_stratified_mixed_schedule(tr, seed=2026)
    assert len(sched) == 2 * len(tr)
    hard_worlds = {idx for idx, pk in sched if pk == "prompt_derived_hard"}
    assert len(hard_worlds) == len(tr)


def test_v04_ood_mujoco_gt_passes_both_interp_and_extrap():
    try:
        import mujoco  # noqa: F401
    except ImportError:
        pytest.skip("mujoco not installed in local env")
    te, _ = generate_v04_corpus(12, split="test", seed=202649, verify_with_mujoco=True)
    verifier = MuJoCoVerifier()
    for r in te:
        w = PhyselWorld.from_physir(r["physir_json"], fmt="json")
        ev = evaluate_world_against_gt(w, r, verifier=verifier)
        assert ev["s_joint_full"] is True, f"Original_GT failed on {r['id']} ({r['gravity_band']}): {ev}"
