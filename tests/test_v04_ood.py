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
from physel3d.interactions import JointEdge
from experiments.eval_bench10 import (
    _build_cf_numerator_only_oracle,
    clustered_paired_diff_ci,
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


def test_v04_astra_h3_h5_symmetry_promotion_and_tiebreak_regressions():
    """Regressions for Astra high audit H3 (symmetry promotion after decimal quantization) & H5 (std tie-break)."""
    # H3a: size=[0.66001, 0.66002, 0.05] with eps=[0.20, 1.00] @ Rz(45 deg) promotes D4_Z -> SO(2)_Z after rounding!
    q45 = quat_normalize([np.cos(np.pi / 8.0), 0.0, 0.0, np.sin(np.pi / 8.0)])
    w_h3a = PhyselWorld(bodies=[PhyselBody("b", "rigid", [
        Physel("p0", [0.0, 0.0, 0.05], q45, [0.66001, 0.66002, 0.05], [0.20, 1.00])
    ])])
    # H3b: eps=[0.20, 0.201] @ Rx(60 deg) promotes D4_Z -> O_24 after rounding!
    q60x = quat_normalize([np.cos(np.pi / 6.0), np.sin(np.pi / 6.0), 0.0, 0.0])
    w_h3b = PhyselWorld(bodies=[PhyselBody("b", "rigid", [
        Physel("p0", [0.0, 0.0, 0.05], q60x, [0.07, 0.05, 0.04], [0.20, 0.201])
    ])])
    for w_case in (w_h3a, w_h3b):
        for codec in ("full_decimal", "compact_json"):
            s1 = encode_world_codec(w_case, codec=codec, canonicalize=True)
            w1 = decode_world_codec(s1, codec=codec, strict=True)
            s2 = encode_world_codec(w1, codec=codec, canonicalize=True)
            assert s1 == s2, f"H3 1-round idempotence failed on {codec}:\n{s1}\nvs\n{s2}"

    # H5: mass.std 0.102499 vs 0.102501 (same round(std, 5) = 0.10250, different encoded rel_std 0.20 vs 0.21!)
    b_a = PhyselBody("a", "rigid", [Physel("p0", [0, 0, 0.05], [1, 0, 0, 0], [0.05]*3, [0.2, 0.2],
                                           belief=MaterialBelief(mass_kg=GaussianParam(0.50, 0.102499)))])
    b_b = PhyselBody("b", "rigid", [Physel("p0", [0, 0, 0.05], [1, 0, 0, 0], [0.05]*3, [0.2, 0.2],
                                           belief=MaterialBelief(mass_kg=GaussianParam(0.50, 0.102501)))])
    for codec in ("full_decimal", "compact_json"):
        s_ab = encode_world_codec(PhyselWorld(bodies=[b_a, b_b]), codec=codec, canonicalize=True)
        s_ba = encode_world_codec(PhyselWorld(bodies=[b_b, b_a]), codec=codec, canonicalize=True)
        assert s_ab == s_ba, f"H5 body-swap uniqueness failed on {codec}"

    # H3c (re-audit): multi-body AABB shift from 4-dec quaternion quantization must be 1-round idempotent!
    q_tiny = quat_normalize([np.cos(0.00204 / 2.0), 0.0, 0.0, np.sin(0.00204 / 2.0)])
    w_h3c = PhyselWorld(bodies=[
        PhyselBody("a", "elastoplastic", [Physel("p0", [0.0, 0.0, 0.05], q_tiny, [0.07, 0.05, 0.04], [0.20, 0.20])]),
        PhyselBody("b", "rigid", [Physel("p0", [0.0702, 0.0, 0.16], [1, 0, 0, 0], [0.07, 0.05, 0.04], [0.20, 0.20])]),
    ])
    for codec in ("full_decimal", "compact_json"):
        s1 = encode_world_codec(w_h3c, codec=codec, canonicalize=True)
        w1 = decode_world_codec(s1, codec=codec, strict=True)
        s2 = encode_world_codec(w1, codec=codec, canonicalize=True)
        assert s1 == s2, f"H3c multi-body 1-round idempotence failed on {codec}"

    # H5b (re-audit): 0.1 mm distinct positions (0.0000 vs 0.0001) across bodies AND within a body!
    bp_a = PhyselBody("a", "rigid", [Physel("p0", [0.0000, 0, 0.05], [1, 0, 0, 0], [0.05]*3, [0.2, 0.2])])
    bp_b = PhyselBody("b", "rigid", [Physel("p0", [0.0001, 0, 0.05], [1, 0, 0, 0], [0.05]*3, [0.2, 0.2])])
    pa1 = Physel("p0", [0.0000, 0, 0.05], [1, 0, 0, 0], [0.05]*3, [0.2, 0.2])
    pa2 = Physel("p1", [0.0001, 0, 0.05], [1, 0, 0, 0], [0.05]*3, [0.2, 0.2])
    for codec in ("full_decimal", "compact_json"):
        assert encode_world_codec(PhyselWorld(bodies=[bp_a, bp_b]), codec=codec, canonicalize=True) == \
               encode_world_codec(PhyselWorld(bodies=[bp_b, bp_a]), codec=codec, canonicalize=True)
        assert encode_world_codec(PhyselWorld(bodies=[PhyselBody("x", "rigid", [pa1, pa2])]), codec=codec, canonicalize=True) == \
               encode_world_codec(PhyselWorld(bodies=[PhyselBody("x", "rigid", [pa2, pa1])]), codec=codec, canonicalize=True)


def test_v04_astra_h1_h2_h4_cf_strict_invariance_and_elastic_cap():
    """Regressions for Astra high audit H1 (exact decimal 2.0mm CF boundary), H2 (full cross-arm invariance), H4 (elastic cap)."""
    # H4: newly sampled v0.4 train scenes strictly enforce < 0.90 * F_yield via exact integer math (including yf=4.70!)
    tr_new, _ = generate_v04_corpus(48, split="train", seed=777, verify_with_mujoco=False)
    for r in tr_new:
        for o in r["meta"]["objects"]:
            assert o["stiffness"] * (o["probe_dx_mm"] / 1000.0) < 0.90 * o["yield_f"] - 1e-9
            assert o["probe_normal_n"] < 0.90 * o["yield_f"] - 1e-9

    # H3 (no silent identity fallback): fault-injected impossible canonical check must raise RuntimeError!
    from physel3d import tokenizer as _tok_mod
    orig_canon = _tok_mod.canonicalize_physel
    try:
        # Force canonicalize_physel to always rotate away from candidate so search exhausts without silent identity fallback
        _tok_mod.canonicalize_physel = lambda p, mode="closest_identity": Physel(
            p.pid, p.pos, quat_normalize([0.5, 0.5, 0.5, 0.5]), p.size + 0.1, p.eps,
        )
        p_dummy = Physel("p0", [0, 0, 0.05], [1, 0, 0, 0], [0.05, 0.05, 0.05], [0.2, 0.2])
        with pytest.raises(RuntimeError):
            _tok_mod.PhyselTokenizer._encode_quat_s3_dec(np.array([1.0, 0.0, 0.0, 0.0]), decimals=4, physel_for_canon_check=p_dummy)
    finally:
        _tok_mod.canonicalize_physel = orig_canon

    cf = generate_v04_counterfactual_pairs(seed=303, verify_with_mujoco=False)
    base_preds = {r["id"]: r["targets"]["full_decimal"] for r in cf}

    def _eval_mutated(mutate_fn):
        mut_preds = []
        for r in cf:
            w = PhyselWorld.from_physir(r["physir_json"], fmt="json")
            mutate_fn(r, w)
            mut_preds.append({"id": r["id"], "archetype": r["archetype"], "prediction": encode_world_codec(w, "full_decimal", canonicalize=False)})
        return evaluate_v04_counterfactual_pairs(mut_preds, codec="full_decimal", cf_records=cf)

    # H2a: lateral gx = 9.0 m/s^2 must fail 0/48!
    assert _eval_mutated(lambda r, w: setattr(w.field, "gravity_mps2", np.array([9.0, 0.0, w.field.gravity_mps2[2]])))["overall_cf_pass_pct"] == 0.0

    # H2b: shifting Arm B table z by +1.0 m must fail 0/48!
    def _shift_table_b(r, w):
        if r["cf_arm"] == "B":
            for b in w.bodies:
                if b.regime == "fixed":
                    b.physels[0].pos[2] += 1.0
    assert _eval_mutated(_shift_table_b)["overall_cf_pass_pct"] == 0.0

    # H2c: swapping rigid <-> elastoplastic regime on Arm B must fail 0/48!
    def _swap_regime_b(r, w):
        if r["cf_arm"] == "B":
            for b in w.bodies:
                if b.regime != "fixed":
                    b.regime = "elastoplastic" if b.regime == "rigid" else "rigid"
    assert _eval_mutated(_swap_regime_b)["overall_cf_pass_pct"] == 0.0

    # H2d: drifting non-intervened mass by 0.01 kg on cf_friction_num Arm B must fail cf_friction_num!
    def _drift_mass_fnum(r, w):
        if r["cf_type"] == "cf_friction_num" and r["cf_arm"] == "B":
            for b in w.bodies:
                if b.regime != "fixed":
                    b.physels[0].belief.mass_kg = GaussianParam(b.physels[0].belief.mass_kg.mean + 0.01, 0.05)
    assert _eval_mutated(_drift_mass_fnum)["by_type_pct"]["cf_friction_num"] == 0.0

    # H1: exact 2.0 mm error on dh_mm in cf_wall_only MUST fail strictly (< 2.0 mm)!
    def _exact_2mm_dh(r, w):
        if r["cf_type"] == "cf_wall_only" and r["cf_arm"] == "B":
            for b in w.bodies:
                if b.regime != "fixed":
                    for p in b.physels:
                        if p.sign < 0:
                            p.size[2] += 0.0020  # shifts dh by exact -2.0 mm (error == 2.0 mm, must NOT pass!)
    assert _eval_mutated(_exact_2mm_dh)["by_type_pct"]["cf_wall_only"] == 0.0

    # H2e (re-audit): inserting an extra prismatic joint on Arm B must fail 0/48!
    def _add_joint_b(r, w):
        if r["cf_arm"] == "B":
            w.interactions.append(JointEdge(
                eid="j_extra", pair=(f"{w.bodies[0].id}.p0", f"{w.bodies[1].id}.p0"),
                joint_type="prismatic", axis=np.array([1.0, 0.0, 0.0]), anchor=np.zeros(3), limits=(0.0, 0.25),
                damping_belief=GaussianParam(1.0, 0.1), static_friction_belief=GaussianParam(1.0, 0.1),
            ))
    assert _eval_mutated(_add_joint_b)["overall_cf_pass_pct"] == 0.0

    # H2f (re-audit): modifying table eps on Arm B must fail 0/48!
    def _mod_table_eps_b(r, w):
        if r["cf_arm"] == "B":
            for b in w.bodies:
                if b.regime == "fixed":
                    b.physels[0].eps = np.array([0.40, 0.40])
    assert _eval_mutated(_mod_table_eps_b)["overall_cf_pass_pct"] == 0.0

    # H2g (re-audit): drifting non-intervened stiffness by +1 N/m on Arm B must fail all 32 non-stiffness CF pairs!
    def _drift_stiff_1npm(r, w):
        if r["cf_type"] not in ("cf_stiffness_num", "cf_stiffness_denom") and r["cf_arm"] == "B":
            for b in w.bodies:
                if b.regime != "fixed":
                    for p in b.physels:
                        p.belief.stiffness_npm = GaussianParam(p.belief.stiffness_npm.mean + 1.0, 50.0)
    ev_stiff_drift = _eval_mutated(_drift_stiff_1npm)
    for ct in ("cf_gravity_denom", "cf_friction_num", "cf_friction_denom", "cf_wall_only"):
        assert ev_stiff_drift["by_type_pct"][ct] == 0.0

    # M6 (re-audit): duplicate cluster IDs and mismatched seed counts must raise ValueError!
    with pytest.raises(ValueError):
        clustered_paired_diff_ci([[{"id": "w1", "ok": True}, {"id": "w1", "ok": False}]], [[{"id": "w1", "ok": True}, {"id": "w2", "ok": True}]], "ok")
    with pytest.raises(ValueError):
        clustered_paired_diff_ci([[{"id": "w1", "ok": True}]], [[{"id": "w1", "ok": True}], [{"id": "w1", "ok": True}]], "ok")
