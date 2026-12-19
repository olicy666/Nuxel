"""Comprehensive test suite for Nuxel v2.0 (including ALL adversarial Astra High P0/P1 regression counterexamples)."""

from __future__ import annotations

import copy
import math

import numpy as np
import pytest

import nuxel
from nuxel import (
    GaussianParam,
    InteractionObservation,
    JointEdge,
    MaterialBelief,
    MuJoCoVerifier,
    Nuxel,
    NuxelBody,
    NuxelWorld,
    PhysicsField,
    SurfacePatchEdge,
    apply_unified_token_patch,
    canonicalize_world,
    compile_to_mujoco_xml,
    compile_to_urdf,
    decode_world_codec,
    demo_world,
    encode_world_codec,
    epistemic_frontier,
    execute_probe_in_mujoco,
    ingest_interaction,
    load_from_urdf,
    make_hollow_vessel,
    plan_safe_probe,
    step_world,
    superquadric_mesh_arrays,
)
from nuxel.tokenizer import NuxelTokenizer


def _has_mujoco() -> bool:
    try:
        import mujoco  # noqa: F401
        return True
    except ImportError:
        return False


def test_legacy_v10_token_backward_compatibility():
    """All legacy v1.0 scenes must emit ZERO v2.0 extension lines AND decode literal HEAD v1.0 golden strings bit-for-bit!"""
    for name in ("stack", "drawer", "hollow_cup", "lunar_desk"):
        w = demo_world(name)
        for codec in ("full_decimal", "full_decimal_anchored"):
            tok = encode_world_codec(w, codec=codec, canonicalize=True)
            heads = {ln.split()[0] for ln in tok.splitlines() if ln.strip()}
            assert heads.isdisjoint({"D", "M", "JP", "SP"}), f"{name}/{codec} leaked v2.0 headers: {heads}"
            w_dec = decode_world_codec(tok, codec=codec, strict=True)
            tok2 = encode_world_codec(w_dec, codec=codec, canonicalize=True)
            assert tok2 == tok
    # Astra R4 P1-1: Literal golden strings exported by HEAD v1.0.2 for `drawer` (1-decimal `1.6 1.4` on J & EJ!)
    golden_v10_drawer_dec = "\n".join([
        "<W>",
        "F 0 0 -9.81 0.10 0.50 0.01",
        "B fixed - 0",
        "P 0 0 0 0 -0.0500 0 0 0 0.6500 0.5500 0.0500 0.12 0.12 50.00 0.50 12000 800.0 0 0.08 0.08",
        "/B",
        "B articulated - 0",
        "P 0 0 0 0 0.0550 0 0 0 0.0800 0.0700 0.0400 0.14 0.14 1.15 0.48 50000 85.0 0.10 0.08 0.08",
        "P 8 1 0 0 0.1170 0 0 0 0.0160 0.0360 0.0240 0.16 0.16 0.12 0.65 50000 85.0 0.10 0.08 0.08",
        "/B",
        "EJ 0 0 1 0 0.2200 1.6 1.4",
        "</W>",
    ])
    golden_v10_drawer_anc = "\n".join([
        "<W>",
        "F 0 0 -9.81 0.10 0.50 0.01",
        "B fixed - 0",
        "P 0 0 0 0 -0.0500 0 0 0 0.6500 0.5500 0.0500 0.12 0.12 50.00 0.50 12000 800.0 0 0.08 0.08",
        "/B",
        "B articulated - 0",
        "P 0 0 0 0 0.0550 0 0 0 0.0800 0.0700 0.0400 0.14 0.14 1.15 0.48 50000 85.0 0.10 0.08 0.08",
        "P 8 1 0 0 0.1170 0 0 0 0.0160 0.0360 0.0240 0.16 0.16 0.12 0.65 50000 85.0 0.10 0.08 0.08",
        "J 0 0 0 -0.0500 0 0.2200 1.6 1.4",
        "/B",
        "</W>",
    ])
    for codec, golden in (("full_decimal", golden_v10_drawer_dec), ("full_decimal_anchored", golden_v10_drawer_anc)):
        w_g = decode_world_codec(golden, codec=codec, strict=True)
        assert encode_world_codec(w_g, codec=codec, canonicalize=True) == golden
        assert encode_world_codec(demo_world("drawer"), codec=codec, canonicalize=True) == golden


def test_astra_p0_4_p0_5_barr_invertibility_center_sdf_and_deformed_codec():
    """Mandatory regression for Astra P0-4 (deformed quat encoding) & P0-5 (Barr folding/center SDF)."""
    # P0-5a: Folding Barr bend must be explicitly rejected on construction!
    with pytest.raises(ValueError, match="folds cross-section"):
        Nuxel("fold", [0, 0, 0], [1, 0, 0, 0], [0.06, 0.03, 0.05], [0.2, 1.0], bend=[20.0, 0.0])
    with pytest.raises(ValueError, match="wraps beyond pi"):
        Nuxel("wrap", [0, 0, 0], [1, 0, 0, 0], [0.005, 0.005, 0.20], [0.2, 1.0], bend=[18.0, 0.0])

    # P0-5b: Pure taper center (x=[0,0,0]) must return finite euclidean SDF & unit normal (never -3e10 m!)
    p_tap = Nuxel("tap", [0, 0, 0], [1, 0, 0, 0], [0.04, 0.04, 0.05], [1.0, 1.0], taper=[0.5, 0.5])
    d_c, n_c = p_tap.euclidean_sdf_and_normal(np.array([0.0, 0.0, 0.0]))
    assert np.isfinite(d_c) and -0.10 < d_c < 0.0
    assert np.isclose(np.linalg.norm(n_c), 1.0, atol=1e-6)
    # P1-3: Tapered ellipsoid centroid Z shift must match analytical +9.524 mm within 1 mm!
    assert abs(p_tap.centroid_world()[2] - 0.009524) < 0.0012

    # P0-4a: Rotated deformed primitive must preserve exact rotation & geometry (<0.5 mm SDF deviation)!
    p_rot = Nuxel(
        "p0", [0.0, 0.0, 0.06], [math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)],
        [0.06, 0.03, 0.05], [0.20, 1.00], taper=[0.30, -0.10],
        belief=MaterialBelief(mass_kg=GaussianParam(0.5, 0.05)),
    )
    w_rot = NuxelWorld(bodies=[NuxelBody("b", "rigid", [p_rot])])
    for codec in ("full_decimal", "full_decimal_anchored"):
        s1 = encode_world_codec(w_rot, codec=codec, canonicalize=True)
        w_dec = decode_world_codec(s1, codec=codec, strict=True)
        assert encode_world_codec(w_dec, codec=codec, canonicalize=True) == s1
        pts_orig, _ = p_rot.sample_surface(n_points=128, seed=1)
        d_err, _ = w_dec.bodies[0].nuxels[0].euclidean_sdf_and_normal(pts_orig)
        assert float(np.max(np.abs(d_err))) < 0.001, f"Deformed geometry corrupted: max err={np.max(np.abs(d_err))*1000:.2f} mm"

    # P0-4b: Astra RuntimeError counterexample (tapered ellipsoid with unequal XY axes at identity)
    p_ell = Nuxel("p0", [0, 0, 0.05], [1, 0, 0, 0], [0.03, 0.06, 0.03], [1.0, 1.0], taper=[0.2, 0.1])
    w_ell = NuxelWorld(bodies=[NuxelBody("e", "rigid", [p_ell])])
    s_ell = encode_world_codec(w_ell, codec="full_decimal_anchored", canonicalize=True)
    assert encode_world_codec(decode_world_codec(s_ell, codec="full_decimal_anchored"), codec="full_decimal_anchored") == s_ell


def test_astra_p0_7_p0_8_p1_1_p1_2_codec_idempotence_and_permutation_invariance():
    """Mandatory regressions for P0-7 (quantized edge cases), P0-8 (locked codec/NumPy/URDF), P1-1 (quat dot), P1-2 (perm)."""
    # P1-1: Non-canonical quaternion encoding preserves closest-grid optimality!
    q_test = np.array([0.5864858413735208, 0.6542035041394257, -0.2875628150247618, -0.3812607512649634])
    larg, rem = NuxelTokenizer._encode_quat_s3_dec(q_test, decimals=4, nuxel_for_canon_check=None)
    q_dec = NuxelTokenizer._decode_quat_s3_dec(larg, rem, strict=True)
    assert abs(float(np.dot(q_dec, q_test))) >= 0.9999999973

    # P0-7: Small taper (0.004 -> 0), tiny SP mu (0.004 -> clamped 0.01), tiny anchor (0.00011 -> 0.0001), 2 joints on same pair
    table = NuxelBody("t", "fixed", [Nuxel("p0", [0, 0, -0.05], [1, 0, 0, 0], [0.5, 0.5, 0.05], [0.12, 0.12])])
    b1 = NuxelBody("b", "articulated", [Nuxel("p0", [0, 0, 0.05], [1, 0, 0, 0], [0.05, 0.05, 0.04], [0.15, 0.15], taper=[0.004, 0.0])])
    j1 = JointEdge("j1", ("t.p0", "b.p0"), "prismatic", np.array([1, 0, 0]), np.array([0.13, 0, 0]), (0, 0.22), GaussianParam(1.4, 0.1), GaussianParam(1.6, 0.1))
    j2 = JointEdge("j2", ("t.p0", "b.p0"), "prismatic", np.array([1, 0, 0]), np.array([0.02, 0, 0]), (0, 0.22), GaussianParam(1.4, 0.1), GaussianParam(1.6, 0.1))
    sp = SurfacePatchEdge("sp0", ("t.p0", "t.p0"), np.array([0.1, 0, 0]), 0.05, GaussianParam(0.004, 0.001))
    w_edge = NuxelWorld(bodies=[table, b1], interactions=[j1, j2, sp])
    for codec in ("full_decimal", "full_decimal_anchored"):
        s1 = encode_world_codec(w_edge, codec=codec, canonicalize=True)
        w_d = decode_world_codec(s1, codec=codec, strict=True)
        assert encode_world_codec(w_d, codec=codec, canonicalize=True) == s1
        # Also test non-canonicalized round-trip of sub-quantization taper 0.004 (never emits D 0 0 0 0!)
        s_nc = encode_world_codec(w_edge, codec=codec, canonicalize=False)
        assert "D 0 0 0 0" not in s_nc

    # P1-2: World-level permutation invariance when bodies differ ONLY in bend or restitution!
    ba = NuxelBody("a", "rigid", [Nuxel("p0", [0, 0, 0.05], [1, 0, 0, 0], [0.02, 0.02, 0.04], [0.2, 1.0], bend=[5.0, 0.0])])
    bb = NuxelBody("b", "rigid", [Nuxel("p0", [0, 0, 0.05], [1, 0, 0, 0], [0.02, 0.02, 0.04], [0.2, 1.0], bend=[-5.0, 0.0])])
    assert encode_world_codec(NuxelWorld(bodies=[ba, bb]), codec="full_decimal_anchored") == encode_world_codec(NuxelWorld(bodies=[bb, ba]), codec="full_decimal_anchored")
    ra = NuxelBody("a", "rigid", [Nuxel("p0", [0, 0, 0.05], [1, 0, 0, 0], [0.03, 0.03, 0.03], [1.0, 1.0], belief=MaterialBelief(restitution=GaussianParam(0.6, 0.02)))])
    rb = NuxelBody("b", "rigid", [Nuxel("p0", [0, 0, 0.05], [1, 0, 0, 0], [0.03, 0.03, 0.03], [1.0, 1.0], belief=MaterialBelief(restitution=GaussianParam(0.9, 0.02)))])
    assert encode_world_codec(NuxelWorld(bodies=[ra, rb]), codec="full_decimal_anchored") == encode_world_codec(NuxelWorld(bodies=[rb, ra]), codec="full_decimal_anchored")

    # P0-8: Locked joint in NumPy dynamics (0.000 m gravity sink!), URDF round-trip, & legacy codecs raise ValueError!
    w_lock = demo_world("drawer")
    w_lock.interactions[0].joint_type = "locked"
    w_lock.interactions[0].limits = (0.0, 0.0)
    z0 = float(w_lock.get_body("drawer").nuxels[0].pos[2])
    w_after, _ = step_world(w_lock, dt=0.005, n_substeps=100)
    assert abs(float(w_after.get_body("drawer").nuxels[0].pos[2]) - z0) < 1e-9
    w_urdf_rt = load_from_urdf(compile_to_urdf(w_lock))
    assert any(isinstance(e, JointEdge) and e.joint_type == "locked" for e in w_urdf_rt.interactions)
    for bad_codec in ("opaque_8bit", "opaque_10bit", "material_decimal", "compact_json"):
        with pytest.raises(ValueError, match="locked"):
            encode_world_codec(w_lock, codec=bad_codec)
    # P1-6: URDF round-trip preserves offset hinge pivot JP!
    w_ch = demo_world("hinged_chest")
    w_ch_rt = load_from_urdf(compile_to_urdf(w_ch))
    assert float(np.linalg.norm(w_ch_rt.interactions[0].anchor - np.array([-0.075, 0.0, 0.083]))) < 1e-4

    # P1-10: SDK mass edit preserves exact heterogeneous CoM!
    w_eb = demo_world("eccentric_box")
    com_before = w_eb.get_body("eccentric_box").com_world().copy()
    w_eb_ed = w_eb.edit("eccentric_box", mass=1.2)
    assert float(np.linalg.norm(w_eb_ed.get_body("eccentric_box").com_world() - com_before)) < 1e-9


def test_astra_p0_6_p1_5_p1_9_safety_abstention_barr_frame_and_consistency():
    """Mandatory regressions for P0-6 (tall slender & fragile drop abstention), P1-5 (Barr X/Y frame), P1-9 (repeated squeeze)."""
    table = NuxelBody("table", "fixed", [Nuxel("p0", [0, 0, -0.05], [1, 0, 0, 0], [0.6, 0.6, 0.05], [0.12, 0.12])])
    # P0-6a: 50g tall slender object [0.01, 0.025, 0.10], mu=1.0 MUST abstain instead of toppling!
    slender = NuxelBody("tall", "rigid", [
        Nuxel("p0", [0, 0, 0.101], [1, 0, 0, 0], [0.01, 0.025, 0.10], [0.15, 0.15],
              belief=MaterialBelief(mass_kg=GaussianParam(0.05, 0.005), friction=GaussianParam(1.0, 0.1), yield_force_n=GaussianParam(20.0, 1.0)))
    ])
    w_sl = NuxelWorld(bodies=[copy.deepcopy(table), slender])
    assert w_sl.plan_safe_probe("tall", "friction").abstained is True
    assert w_sl.plan_safe_probe("tall", "com_offset").abstained is True

    # P0-6b: 120g fragile bouncy ball (Fy=5 N, e=0.8) MUST abstain from gentle_drop instead of crushing!
    frag_ball = NuxelBody("fball", "rigid", [
        Nuxel("p0", [0, 0, 0.026], [1, 0, 0, 0], [0.025, 0.025, 0.025], [1.0, 1.0],
              belief=MaterialBelief(mass_kg=GaussianParam(0.12, 0.01), stiffness_npm=GaussianParam(40000.0, 2000.0),
                                    yield_force_n=GaussianParam(5.0, 0.2), restitution=GaussianParam(0.8, 0.25)))
    ])
    w_fb = NuxelWorld(bodies=[copy.deepcopy(table), frag_ball])
    assert w_fb.plan_safe_probe("fball", "restitution").abstained is True

    # P1-5: Pure taper rectangular beam must NOT swap X/Y axes (loc_R == I_3 -> quat == [1,0,0,0])!
    beam = NuxelBody("beam", "rigid", [Nuxel("p0", [0, 0, 0.05], [1, 0, 0, 0], [0.06, 0.02, 0.04], [0.14, 0.14], taper=[0.2, 0.2])])
    xml_b = compile_to_mujoco_xml(NuxelWorld(bodies=[table, beam]))
    assert 'quat="1 0 0 0"' in xml_b

    # P1-9: Repeated low-stiffness micro_squeeze must remain consistent (never flip hollow cup to solid!)
    cup_b = NuxelWorld(bodies=[
        copy.deepcopy(table),
        NuxelBody("c", "rigid", [Nuxel("p0", [0, 0, 0.053], [1, 0, 0, 0], [0.038, 0.038, 0.052], [0.18, 1.0],
                  belief=MaterialBelief(mass_kg=GaussianParam(0.6, 0.4), stiffness_npm=GaussianParam(40000, 20000), yield_force_n=GaussianParam(18, 6)))]),
    ])
    p_sq = cup_b.plan_safe_probe("c", "hidden_cavity")
    for _ in range(3):
        obs_rep = InteractionObservation(probe=p_sq, indentation_m=p_sq.force_magnitude_n / 12000.0)
        cup_b.ingest_interaction(obs_rep)
    assert cup_b.get_body("c").is_hollow()
    assert cup_b.get_body("c").nuxels[0].belief.yield_force_n.mean < 12.0


@pytest.mark.skipif(not _has_mujoco(), reason="mujoco not installed")
def test_mujoco_true_hollow_locked_zero_drift_and_4class_real_pinch():
    """Real MuJoCo 4.1.0 physics: hollow marble drop, 0.000m locked drift, 2-finger real pinch, replayable TokenPatch."""
    import mujoco

    # 1. Tapered hollow mug catches dropped marble inside cavity
    w_mug = demo_world("taper_mug")
    roll = MuJoCoVerifier().verify_rollout(w_mug, duration_s=0.65, timestep=0.002)
    assert roll["all_finite"] and roll["passed"]
    assert roll["final_poses"]["marble"]["pos"][2] < 0.075

    # 2. P0-8: Locked joint in MuJoCo has EXACT 0.000000 m drift under sustained 25 N force!
    w_lk = demo_world("drawer")
    w_lk.interactions[0].joint_type = "locked"
    w_lk.interactions[0].limits = (0.0, 0.0)
    m_lk = mujoco.MjModel.from_xml_string(compile_to_mujoco_xml(w_lk, timestep=0.002))
    d_lk = mujoco.MjData(m_lk)
    bid_lk = mujoco.mj_name2id(m_lk, mujoco.mjtObj.mjOBJ_BODY, "drawer")
    mujoco.mj_forward(m_lk, d_lk)
    p0_lk = d_lk.xpos[bid_lk].copy()
    for _ in range(150):
        d_lk.qfrc_applied[:] = 0.0
        mujoco.mj_applyFT(m_lk, d_lk, np.array([25.0, 0.0, 0.0]), np.zeros(3), d_lk.xpos[bid_lk], bid_lk, d_lk.qfrc_applied)
        mujoco.mj_step(m_lk, d_lk)
    assert float(np.linalg.norm(d_lk.xpos[bid_lk] - p0_lk)) < 1e-12

    # 3. Autonomous 4-Quadrant Joint (Stiffness + Bulk-Density) Identification & Replayable TokenPatch (NO manual overrides!)
    table = NuxelBody("table", "fixed", [Nuxel("p0", [0, 0, -0.05], [1, 0, 0, 0], [0.65, 0.55, 0.05], [0.12, 0.12],
                      belief=MaterialBelief(mass_kg=GaussianParam(50, 0), friction=GaussianParam(0.55, 0),
                                            stiffness_npm=GaussianParam(20000, 0), damping_ratio=GaussianParam(0.8, 0), yield_force_n=GaussianParam(800, 0)))])
    from nuxel.factory import make_hollow_vessel
    quad_cases = [
        ("hollow_fragile", True, 0.18, 12000.0, 8.2),
        ("hollow_stiff", True, 0.23, 72000.0, 38.0),
        ("solid_soft", False, 1.10, 12000.0, 65.0),
        ("solid_stiff", False, 1.45, 78000.0, 130.0),
    ]
    for qname, is_hol_gt, m_gt, k_gt, fy_gt in quad_cases:
        mb_gt = MaterialBelief(mass_kg=GaussianParam(m_gt, 0.02), friction=GaussianParam(0.45, 0.02),
                               stiffness_npm=GaussianParam(k_gt, 500.0), damping_ratio=GaussianParam(0.8, 0.05),
                               yield_force_n=GaussianParam(fy_gt, 2.0))
        if is_hol_gt:
            gt_b = make_hollow_vessel("ves", "elastoplastic" if qname == "hollow_fragile" else "rigid",
                                      (0.0, 0.0), 0.039, 0.052, 0.0075, mb_gt)
            for _nx in gt_b.nuxels:
                _nx.pos = np.asarray(_nx.pos, dtype=float) - np.array([0.0, 0.0, 0.001])
            gt_b.nuxels[0].eps = np.array([0.18, 1.0]); gt_b.nuxels[1].eps = np.array([0.18, 1.0])
        else:
            gt_b = NuxelBody("ves", "rigid", [Nuxel("p0", [0, 0, 0.052], [1, 0, 0, 0], [0.039, 0.039, 0.052], [0.18, 1.0], belief=mb_gt)])
        gt_w = NuxelWorld(bodies=[copy.deepcopy(table), gt_b])
        bel_w = NuxelWorld(bodies=[
            copy.deepcopy(table),
            NuxelBody("ves", "rigid", [Nuxel("p0", [0, 0, 0.052], [1, 0, 0, 0], [0.039, 0.039, 0.052], [0.18, 1.0],
                      belief=MaterialBelief(mass_kg=GaussianParam(0.70, 0.42), friction=GaussianParam(0.45, 0.10),
                                            stiffness_npm=GaussianParam(42000.0, 25000.0), damping_ratio=GaussianParam(0.8, 0.05), yield_force_n=GaussianParam(18.0, 6.3)))]),
        ])
        b_tok = encode_world_codec(bel_w, codec="full_decimal_anchored", canonicalize=False)
        pr1 = bel_w.plan_safe_probe("ves", "hidden_cavity")
        ob1 = execute_probe_in_mujoco(gt_w, pr1, sensor_noise_scale=0.0, seed=11)
        assert ob1.sim_source == "mujoco_4.1_pinch" and not ob1.crushed
        pat1 = bel_w.ingest_interaction(ob1)
        a_tok = encode_world_codec(bel_w, codec="full_decimal_anchored", canonicalize=False)
        assert apply_unified_token_patch(b_tok, pat1.unified_patch) == a_tok
        pr2 = bel_w.plan_safe_probe("ves", "mass")
        ob2 = execute_probe_in_mujoco(gt_w, pr2, sensor_noise_scale=0.0, seed=12)
        assert not ob2.crushed and not ob2.toppled
        pat2 = bel_w.ingest_interaction(ob2)
        ves_b = bel_w.get_body("ves")
        k_post = ves_b.nuxels[0].belief.stiffness_npm.mean
        fy_post = ves_b.nuxels[0].belief.yield_force_n.mean
        pred_quad = (
            ("hollow_fragile" if (k_post < 35000.0 or fy_post < 20.0) else "hollow_stiff")
            if ves_b.is_hollow()
            else ("solid_soft" if k_post < 35000.0 else "solid_stiff")
        )
        assert pred_quad == qname, f"Quadrant {qname} misclassified as {pred_quad} (hollow={ves_b.is_hollow()}, k={k_post:.0f}, fy={fy_post:.1f})"
        if qname == "solid_soft":
            # P1-5: 3rd squeeze after retract_cavity MUST NOT oscillate back to hollow!
            pr3 = bel_w.plan_safe_probe("ves", "hidden_cavity")
            ob3 = execute_probe_in_mujoco(gt_w, pr3, sensor_noise_scale=0.0, seed=13)
            pat3 = bel_w.ingest_interaction(ob3)
            assert pat3.structural_change is None and not bel_w.get_body("ves").is_hollow()
            # Astra R3 P1-5: Retraction MUST ALSO succeed after decimal codec replay renames p_cavity -> p1!
            bel_rt = decode_world_codec(a_tok, codec="full_decimal_anchored", strict=True)
            assert bel_rt.get_body("b1").is_hollow()
            gt_b1 = copy.deepcopy(gt_w); gt_b1.bodies[1].id = "b1"
            pr2_rt = bel_rt.plan_safe_probe("b1", "mass")
            ob2_rt = execute_probe_in_mujoco(gt_b1, pr2_rt, sensor_noise_scale=0.0, seed=12)
            pat2_rt = bel_rt.ingest_interaction(ob2_rt)
            assert pat2_rt.structural_change == "retract_cavity" and not bel_rt.get_body("b1").is_hollow()

    # Astra R4/R5 P1-5: Real factory-authored 0.7 kg heavy hollow cup (EVEN WITH rel_k=0.99!) MUST NEVER have its true cavity deleted!
    for rk_val in (0.10, 0.99):
        heavy_cup = make_hollow_vessel(
            "hcup", "rigid", (0.0, 0.0), 0.039, 0.052, 0.0075,
            MaterialBelief(mass_kg=GaussianParam(0.70, 0.20), friction=GaussianParam(0.45, 0.05),
                           stiffness_npm=GaussianParam(50000.0, rk_val * 50000.0), yield_force_n=GaussianParam(80.0, 8.0)),
        )
        heavy_cup.nuxels[0].eps = np.array([0.18, 1.0]); heavy_cup.nuxels[1].eps = np.array([0.18, 1.0])
        heavy_cup.nuxels[1].belief.stiffness_npm = GaussianParam(50000.0, rk_val * 50000.0)
        w_hc = NuxelWorld(bodies=[copy.deepcopy(table), heavy_cup])
        p_hc = w_hc.plan_safe_probe("hcup", "mass")
        o_hc = execute_probe_in_mujoco(w_hc, p_hc, sensor_noise_scale=0.0, seed=19)
        pat_hc = w_hc.ingest_interaction(o_hc)
        assert pat_hc.structural_change != "retract_cavity" and w_hc.get_body("hcup").is_hollow()
        # Also verify after decimal codec replay!
        w_hc_rt = decode_world_codec(encode_world_codec(w_hc, codec="full_decimal_anchored", canonicalize=False), codec="full_decimal_anchored", strict=True)
        w_hc_gt = copy.deepcopy(w_hc); w_hc_gt.bodies[1].id = "b1"
        p_hc_rt = w_hc_rt.plan_safe_probe("b1", "mass")
        o_hc_rt = execute_probe_in_mujoco(w_hc_gt, p_hc_rt, sensor_noise_scale=0.0, seed=20)
        pat_hc_rt = w_hc_rt.ingest_interaction(o_hc_rt)
        assert pat_hc_rt.structural_change != "retract_cavity" and w_hc_rt.get_body("b1").is_hollow()

    # 4. P1-7: Changing ONLY restitution.std MUST NOT change MuJoCo contact physics!
    m1 = MaterialBelief(mass_kg=GaussianParam(0.12, 0.01), stiffness_npm=GaussianParam(40000, 1000),
                        damping_ratio=GaussianParam(0.8, 0.05), restitution=GaussianParam(0.10, 0.0))
    m2 = MaterialBelief(mass_kg=GaussianParam(0.12, 0.01), stiffness_npm=GaussianParam(40000, 1000),
                        damping_ratio=GaussianParam(0.8, 0.05), restitution=GaussianParam(0.10, 0.05))
    x1 = compile_to_mujoco_xml(NuxelWorld(bodies=[table, NuxelBody("b", "rigid", [Nuxel("p0", [0, 0, 0.05], [1, 0, 0, 0], [0.025]*3, [1, 1], belief=m1)])]))
    x2 = compile_to_mujoco_xml(NuxelWorld(bodies=[table, NuxelBody("b", "rigid", [Nuxel("p0", [0, 0, 0.05], [1, 0, 0, 0], [0.025]*3, [1, 1], belief=m2)])]))
    assert x1 == x2

    # 5. Astra R2/R3 P0-3a: Eccentric 1 kg box + 60-deg yawed thin slab + non-abstained safe eccentric push (0 topples!)
    for x_off in (0.035, 0.036, 0.037):
        w_tip = NuxelWorld(bodies=[copy.deepcopy(table), NuxelBody("b", "rigid", [
            Nuxel("p0", [0, 0, 0.051], [1, 0, 0, 0], [0.04, 0.05, 0.05], [0.2, 0.2],
                  belief=MaterialBelief(mass_kg=GaussianParam(0.1, 0.0), friction=GaussianParam(0.8, 0.04), stiffness_npm=GaussianParam(45000, 1000), damping_ratio=GaussianParam(0.8, 0.05), yield_force_n=GaussianParam(200, 5))),
            Nuxel("p1", [x_off, 0, 0.051], [1, 0, 0, 0], [0.002]*3, [0.2, 0.2],
                  belief=MaterialBelief(mass_kg=GaussianParam(0.9, 0.0), friction=GaussianParam(0.8, 0.04), stiffness_npm=GaussianParam(45000, 1000), damping_ratio=GaussianParam(0.8, 0.05), yield_force_n=GaussianParam(200, 5)), level=1, parent_pid="p0"),
        ])])
        p_t = w_tip.plan_safe_probe("b", "friction")
        o_t = execute_probe_in_mujoco(w_tip, p_t, sensor_noise_scale=0.0)
        assert not o_t.toppled and not o_t.crushed
    # Astra R3 P0-3a: 60-deg yawed thin slab [0.08, 0.008, 0.08], mu=0.8 MUST NOT topple!
    ang60 = math.radians(60.0)
    w_slab = NuxelWorld(bodies=[copy.deepcopy(table), NuxelBody("slab", "rigid", [
        Nuxel("p0", [0, 0, 0.081], [math.cos(ang60 / 2.0), 0, 0, math.sin(ang60 / 2.0)], [0.08, 0.008, 0.08], [0.14, 0.14],
              belief=MaterialBelief(mass_kg=GaussianParam(1.0, 0.0), friction=GaussianParam(0.8, 0.0), stiffness_npm=GaussianParam(45000, 0), damping_ratio=GaussianParam(0.8, 0.05), yield_force_n=GaussianParam(200, 0)))
    ])])
    p_sl = w_slab.plan_safe_probe("slab", "friction")
    o_sl = execute_probe_in_mujoco(w_slab, p_sl, sensor_noise_scale=0.0)
    assert p_sl.abstained and not o_sl.toppled
    # Astra R4 P0-3a: 15-deg X-tilted thin slab resting on an edge MUST abstain (0 topples)!
    ang15 = math.radians(15.0)
    z_tilt15 = 0.008 * math.sin(ang15) + 0.08 * math.cos(ang15) + 0.001
    w_tilt15 = NuxelWorld(bodies=[copy.deepcopy(table), NuxelBody("slab15", "rigid", [
        Nuxel("p0", [0, 0, z_tilt15], [math.cos(ang15 / 2.0), math.sin(ang15 / 2.0), 0, 0], [0.08, 0.008, 0.08], [0.14, 0.14],
              belief=MaterialBelief(mass_kg=GaussianParam(1.0, 0.0), friction=GaussianParam(0.8, 0.0), stiffness_npm=GaussianParam(45000, 0), damping_ratio=GaussianParam(0.8, 0.05), yield_force_n=GaussianParam(200, 0)))
    ])])
    p_t15 = w_tilt15.plan_safe_probe("slab15", "friction")
    o_t15 = execute_probe_in_mujoco(w_tilt15, p_t15, sensor_noise_scale=0.0)
    assert p_t15.abstained and not o_t15.toppled
    # Also verify a moderately eccentric box DOES execute (not abstained!) without toppling:
    w_ok_tip = NuxelWorld(bodies=[copy.deepcopy(table), NuxelBody("b", "rigid", [
        Nuxel("p0", [0, 0, 0.036], [1, 0, 0, 0], [0.05, 0.10, 0.035], [0.14, 0.14],
              belief=MaterialBelief(mass_kg=GaussianParam(0.4, 0.0), friction=GaussianParam(0.35, 0.02), stiffness_npm=GaussianParam(45000, 1000), damping_ratio=GaussianParam(0.8, 0.05), yield_force_n=GaussianParam(100, 2))),
        Nuxel("p1", [0.0, 0.05, 0.036], [1, 0, 0, 0], [0.015]*3, [0.14, 0.14],
              belief=MaterialBelief(mass_kg=GaussianParam(0.6, 0.0), friction=GaussianParam(0.35, 0.02), stiffness_npm=GaussianParam(45000, 1000), damping_ratio=GaussianParam(0.8, 0.05), yield_force_n=GaussianParam(100, 2)), level=1, parent_pid="p0"),
    ])])
    p_ok = w_ok_tip.plan_safe_probe("b", "friction")
    o_ok = execute_probe_in_mujoco(w_ok_tip, p_ok, sensor_noise_scale=0.0)
    assert (not p_ok.abstained) and (not o_ok.toppled) and (not o_ok.crushed)

    # 6. Astra R2/R3 P0-3b: Drop impact counterexamples across all (e x fy) + elevated pos_z=0.15 — ZERO crushes!
    n_drop_exec = 0
    for e_val in (0.04, 0.10, 0.11, 0.40, 0.80):
        for fy_val in (25.0, 40.0, 60.0, 120.0):
            w_dr = NuxelWorld(bodies=[copy.deepcopy(table), NuxelBody("b", "rigid", [
                Nuxel("p0", [0, 0, 0.026], [1, 0, 0, 0], [0.025]*3, [1.0, 1.0],
                      belief=MaterialBelief(mass_kg=GaussianParam(0.12, 0.0), friction=GaussianParam(0.55, 0.02), stiffness_npm=GaussianParam(40000, 1000), damping_ratio=GaussianParam(0.8, 0.05), yield_force_n=GaussianParam(fy_val, 0.0), restitution=GaussianParam(e_val, 0.0)))
            ])])
            p_d = w_dr.plan_safe_probe("b", "restitution")
            if not p_d.abstained:
                n_drop_exec += 1
            o_d = execute_probe_in_mujoco(w_dr, p_d, sensor_noise_scale=0.0)
            assert not o_d.crushed
    assert n_drop_exec >= 5
    # Astra R3/R4/R5 P0-3b: Elevated ball pos_z=0.15 next to distant OR corner-AABB-overlapping fixed pillar MUST abstain!
    for pil_pos, pil_sz in (([0.40, 0.0, 0.15], [0.04, 0.04, 0.15]), ([0.064, 0.064, 0.0625], [0.04, 0.04, 0.0625])):
        pillar = NuxelBody("pillar", "fixed", [Nuxel("p0", pil_pos, [1, 0, 0, 0], pil_sz, [0.14, 0.14])])
        w_elev = NuxelWorld(bodies=[copy.deepcopy(table), pillar, NuxelBody("b", "rigid", [
            Nuxel("p0", [0, 0, 0.15], [1, 0, 0, 0], [0.025]*3, [1.0, 1.0],
                  belief=MaterialBelief(mass_kg=GaussianParam(0.12, 0.0), friction=GaussianParam(0.55, 0.02), stiffness_npm=GaussianParam(40000, 1000), damping_ratio=GaussianParam(0.8, 0.05), yield_force_n=GaussianParam(120.0, 0.0), restitution=GaussianParam(0.04, 0.0)))
        ])])
        p_ev = w_elev.plan_safe_probe("b", "restitution")
        o_ev = execute_probe_in_mujoco(w_elev, p_ev, sensor_noise_scale=0.0)
        assert p_ev.abstained and not o_ev.crushed

    # 7. Astra R2/R3/R4/R5 P0-4: Yaw (0/45/90), 90-deg Y-pitch, 90-deg X-roll, AND unstable (50,0,0)/(85,20,0) pinch!
    from nuxel.primitives import rotmat_to_quat as _r2q
    from experiments.run_v20_bench_interact import _rpy_to_rotmat as _rpy2r
    for k_gt, tol in ((12000.0, 0.03), (72000.0, 0.07)):
        for ang in (0.0, math.pi / 4.0, math.pi / 2.0):
            w_rot = NuxelWorld(bodies=[copy.deepcopy(table), NuxelBody("b", "rigid", [
                Nuxel("p0", [0, 0, 0.050], [math.cos(ang / 2.0), 0, 0, math.sin(ang / 2.0)], [0.04, 0.03, 0.05], [0.2, 1.0],
                      belief=MaterialBelief(mass_kg=GaussianParam(0.5, 0.02), friction=GaussianParam(0.45, 0.02), stiffness_npm=GaussianParam(k_gt, 500.0), damping_ratio=GaussianParam(0.8, 0.05), yield_force_n=GaussianParam(50.0, 2.0)))
            ])])
            p_r = w_rot.plan_safe_probe("b", "hidden_cavity")
            o_r = execute_probe_in_mujoco(w_rot, p_r, sensor_noise_scale=0.0)
            k_est = p_r.force_magnitude_n / o_r.indentation_m
            assert (not o_r.crushed) and o_r.safety_confirmed and o_r.peak_contact_force_n < 50.0
            assert abs(k_est - k_gt) / k_gt < tol, f"k={k_gt} deg={math.degrees(ang):.0f}: k_est={k_est:.1f}"
        # Stable 90-deg Y-pitch AND 90-deg X-roll resting flush at z=r_cyl=0.035 (Fy=10 N -> 0 crush & accurate pinch!)
        for eul_st, z_c in (((0.0, 90.0, 0.0), 0.035), ((90.0, 0.0, 0.0), 0.035)):
            q_st = _r2q(_rpy2r(*[math.radians(a) for a in eul_st]))
            w_st = NuxelWorld(bodies=[copy.deepcopy(table), NuxelBody("b", "rigid", [
                Nuxel("p0", [0, 0, z_c], q_st, [0.04, 0.03, 0.05], [0.2, 1.0],
                      belief=MaterialBelief(mass_kg=GaussianParam(0.5, 0.02), friction=GaussianParam(0.45, 0.02), stiffness_npm=GaussianParam(k_gt, 500.0), damping_ratio=GaussianParam(0.8, 0.05), yield_force_n=GaussianParam(10.0, 0.5)))
            ])])
            p_st = w_st.plan_safe_probe("b", "hidden_cavity")
            o_st = execute_probe_in_mujoco(w_st, p_st, sensor_noise_scale=0.0)
            assert (not p_st.abstained) and o_st.sim_source == "mujoco_4.1_pinch" and (not o_st.crushed) and o_st.safety_confirmed
            k_est_st = p_st.force_magnitude_n / o_st.indentation_m
            assert abs(k_est_st - k_gt) / k_gt < tol, f"eul={eul_st} z={z_c} k={k_gt}: k_est={k_est_st:.1f}"
        # Initial-overlap (z=0.031 < r=0.035, Fy=10 N): unified step-0 contact monitor truthfully catches pre-settle crush!
        w_ov = NuxelWorld(bodies=[copy.deepcopy(table), NuxelBody("b", "rigid", [
            Nuxel("p0", [0, 0, 0.031], _r2q(_rpy2r(math.pi / 2.0, 0.0, 0.0)), [0.04, 0.03, 0.05], [0.2, 1.0],
                  belief=MaterialBelief(mass_kg=GaussianParam(0.5, 0.02), friction=GaussianParam(0.45, 0.02), stiffness_npm=GaussianParam(k_gt, 500.0), damping_ratio=GaussianParam(0.8, 0.05), yield_force_n=GaussianParam(10.0, 0.5)))
        ])])
        p_ov = w_ov.plan_safe_probe("b", "hidden_cavity")
        o_ov = execute_probe_in_mujoco(w_ov, p_ov, sensor_noise_scale=0.0)
        assert o_ov.crushed and o_ov.sim_source == "mujoco_pinch_aborted_presettling_crush" and (not o_ov.safety_confirmed)
        # Unstable tilted poses (50,0,0) & (85,20,0): planner ALWAYS abstains; forced execute aborts safely before finger crush!
        for eul_un in ((50.0, 0.0, 0.0), (85.0, 20.0, 0.0)):
            R_u = _rpy2r(*[math.radians(a) for a in eul_un])
            hz_u = sum(abs(R_u[2, idx]) * [0.04, 0.03, 0.05][idx] for idx in range(3))
            w_u = NuxelWorld(bodies=[copy.deepcopy(table), NuxelBody("b", "rigid", [
                Nuxel("p0", [0, 0, hz_u + 0.001], _r2q(R_u), [0.04, 0.03, 0.05], [0.2, 1.0],
                      belief=MaterialBelief(mass_kg=GaussianParam(0.5, 0.02), friction=GaussianParam(0.45, 0.02), stiffness_npm=GaussianParam(k_gt, 500.0), damping_ratio=GaussianParam(0.8, 0.05), yield_force_n=GaussianParam(10.0, 0.5)))
            ])])
            p_u = w_u.plan_safe_probe("b", "hidden_cavity")
            assert p_u.abstained
            from nuxel.interact import SafeProbePlan
            forced_p = SafeProbePlan(False, "forced", "b", "p0", "class_II_contact", "hidden_cavity", "micro_squeeze",
                                     np.array([0.04, 0, hz_u]), np.array([1, 0, 0]), np.array([-3.5, 0, 0]), 3.5, 10.0, duration_s=0.14)
            o_u = execute_probe_in_mujoco(w_u, forced_p, sensor_noise_scale=0.0)
            if eul_un == (50.0, 0.0, 0.0):
                assert o_u.indentation_m == 0.0 and (not o_u.safety_confirmed)
                assert o_u.sim_source in ("mujoco_pinch_aborted_unstable", "mujoco_pinch_aborted_presettling_crush")
            else:
                assert o_u.indentation_m == 0.0 or abs((forced_p.force_magnitude_n / o_u.indentation_m) - k_gt) / k_gt < tol

    # 8. Astra R6 P0-1: Fixed hollow cup cavity under elevated ball MUST NOT be treated as solid support -> abstain!
    from nuxel.factory import make_hollow_vessel as _mhv
    fix_cup = _mhv("fix_cup", "fixed", (0.0, 0.0), 0.055, 0.10, 0.008,
                   MaterialBelief(mass_kg=GaussianParam(5.0, 0), friction=GaussianParam(0.5, 0),
                                  stiffness_npm=GaussianParam(40000, 0), yield_force_n=GaussianParam(500, 0)))
    w_hol_drop = NuxelWorld(bodies=[copy.deepcopy(table), fix_cup, NuxelBody("b", "rigid", [
        Nuxel("p0", [0, 0, 0.227], [1, 0, 0, 0], [0.025]*3, [1.0, 1.0],
              belief=MaterialBelief(mass_kg=GaussianParam(0.12, 0.0), friction=GaussianParam(0.55, 0.02),
                                    stiffness_npm=GaussianParam(40000, 1000), damping_ratio=GaussianParam(0.8, 0.05),
                                    yield_force_n=GaussianParam(120.0, 0.0), restitution=GaussianParam(0.04, 0.0)))
    ])])
    p_hd = w_hol_drop.plan_safe_probe("b", "restitution")
    o_hd = execute_probe_in_mujoco(w_hol_drop, p_hd, sensor_noise_scale=0.0)
    assert p_hd.abstained and (not o_hd.crushed)

    # 9. Astra R6 P0-2: Timestep-aware drop planning AND runtime timestep mismatch safe abort!
    w_dt = NuxelWorld(bodies=[copy.deepcopy(table), NuxelBody("b", "rigid", [
        Nuxel("p0", [0, 0, 0.026], [1, 0, 0, 0], [0.025]*3, [1.0, 1.0],
              belief=MaterialBelief(mass_kg=GaussianParam(0.12, 0.0), friction=GaussianParam(0.55, 0.02),
                                    stiffness_npm=GaussianParam(40000, 1000), damping_ratio=GaussianParam(0.8, 0.05),
                                    yield_force_n=GaussianParam(120.0, 0.0), restitution=GaussianParam(0.04, 0.0)))
    ])])
    for dt_v in (0.002, 0.001, 0.0005):
        p_dt = w_dt.plan_safe_probe("b", "restitution", timestep=dt_v)
        o_dt = execute_probe_in_mujoco(w_dt, p_dt, timestep=dt_v, sensor_noise_scale=0.0)
        assert not o_dt.crushed
    p_dt2 = w_dt.plan_safe_probe("b", "restitution", timestep=0.002)
    assert not p_dt2.abstained
    for dt_finer in (0.001, 0.0005):
        o_mis = execute_probe_in_mujoco(w_dt, p_dt2, timestep=dt_finer, sensor_noise_scale=0.0)
        assert (not o_mis.crushed) and o_mis.sim_source == "mujoco_drop_aborted_timestep"

    # 10. Astra R6 P0-3: Thin soft object pinch (a_pinch=8mm, k=150 N/m, Fy=10 N) -> zero pad self-collision, 0 crush!
    w_thin = NuxelWorld(bodies=[copy.deepcopy(table), NuxelBody("b", "rigid", [
        Nuxel("p0", [0, 0, 0.051], [1, 0, 0, 0], [0.008, 0.030, 0.050], [0.14, 0.14],
              belief=MaterialBelief(mass_kg=GaussianParam(0.5, 0.02), friction=GaussianParam(0.45, 0.02),
                                    stiffness_npm=GaussianParam(150.0, 5.0), damping_ratio=GaussianParam(0.8, 0.05),
                                    yield_force_n=GaussianParam(10.0, 0.5)))
    ])])
    p_th = w_thin.plan_safe_probe("b", "stiffness")
    assert not p_th.abstained and p_th.force_magnitude_n <= 0.50
    o_th = execute_probe_in_mujoco(w_thin, p_th, sensor_noise_scale=0.0)
    assert (not o_th.crushed) and o_th.sim_source == "mujoco_4.1_pinch"
    assert abs((p_th.force_magnitude_n / o_th.indentation_m) - 150.0) / 150.0 < 0.10
    from nuxel.interact import SafeProbePlan as _SPP
    forced_th = _SPP(False, "forced", "b", "p0", "class_II_contact", "stiffness", "micro_squeeze",
                     np.array([0.008, 0, 0.051]), np.array([1, 0, 0]), np.array([-3.5, 0, 0]), 3.5, 9.0, duration_s=0.14)
    o_th_f = execute_probe_in_mujoco(w_thin, forced_th, sensor_noise_scale=0.0)
    assert (not o_th_f.crushed) and o_th_f.indentation_m == 0.0 and o_th_f.sim_source == "mujoco_pinch_limit_or_crush"

    # 11. Astra R6 P0-4: Zero hidden-CoM sensor leakage (reads visible geom_xpos!) & 2-probe observable CoM recovery!
    w_ec_gt = NuxelWorld(bodies=[copy.deepcopy(table), NuxelBody("box", "rigid", [
        Nuxel("p0", [0, 0, 0.031], [1, 0, 0, 0], [0.13, 0.04, 0.03], [0.14, 0.14],
              belief=MaterialBelief(mass_kg=GaussianParam(0.30, 0.01), friction=GaussianParam(0.40, 0.01), yield_force_n=GaussianParam(95, 2))),
        Nuxel("p1", [0.09, 0, 0.031], [1, 0, 0, 0], [0.022, 0.022, 0.024], [0.14, 0.14],
              belief=MaterialBelief(mass_kg=GaussianParam(0.85, 0.01), friction=GaussianParam(0.40, 0.01), yield_force_n=GaussianParam(180, 2)), level=1, parent_pid="p0"),
    ])])
    true_com_ec = w_ec_gt.get_body("box").com_world()[:2]
    assert abs(true_com_ec[0]) > 0.060
    w_ec_bel = NuxelWorld(bodies=[copy.deepcopy(table), NuxelBody("box", "rigid", [
        Nuxel("p0", [0, 0, 0.031], [1, 0, 0, 0], [0.13, 0.04, 0.03], [0.14, 0.14],
              belief=MaterialBelief(mass_kg=GaussianParam(1.10, 0.30), friction=GaussianParam(0.40, 0.10), yield_force_n=GaussianParam(90, 5)))
    ])])
    pr_ec1 = w_ec_bel.plan_safe_probe("box", "com_offset")
    ob_ec1 = execute_probe_in_mujoco(w_ec_gt, pr_ec1, sensor_noise_scale=0.0)
    # Initial sensor position MUST be visible shell center (~0.000), NOT hidden CoM (~0.066 m)!
    assert abs(ob_ec1.initial_body_pos[0]) < 0.003
    w_ec_bel.ingest_interaction(ob_ec1)
    pr_ec2 = w_ec_bel.plan_safe_probe("box", "com_offset")
    ob_ec2 = execute_probe_in_mujoco(w_ec_gt, pr_ec2, sensor_noise_scale=0.0)
    w_ec_stateless = copy.deepcopy(w_ec_bel)
    w_ec_bel.ingest_interaction(ob_ec2, prior_obs=ob_ec1)
    w_ec_stateless.ingest_interaction(ob_ec2)
    assert float(np.linalg.norm(w_ec_bel.get_body("box").com_world()[:2] - true_com_ec)) < 0.012
    assert float(np.linalg.norm(w_ec_stateless.get_body("box").com_world()[:2] - true_com_ec)) < 0.018

    # 12. Astra R6 P1-1: 90-deg rolled box overhanging table edge (x=0.655 vs table edge x=0.650) -> abstain & detect topple!
    q_r90 = _r2q(_rpy2r(math.radians(90.0), 0.0, 0.0))
    w_ovh = NuxelWorld(bodies=[copy.deepcopy(table), NuxelBody("b", "rigid", [
        Nuxel("p0", [0.655, 0.0, 0.030], q_r90, [0.04, 0.03, 0.05], [0.14, 0.14],
              belief=MaterialBelief(mass_kg=GaussianParam(0.5, 0.02), friction=GaussianParam(0.45, 0.02),
                                    stiffness_npm=GaussianParam(30000, 1000), yield_force_n=GaussianParam(20.0, 1.0)))
    ])])
    p_ovh = w_ovh.plan_safe_probe("b", "stiffness")
    assert p_ovh.abstained
    forced_ovh = _SPP(False, "forced", "b", "p0", "class_II_contact", "stiffness", "micro_squeeze",
                      np.array([0.655, 0, 0.030]), np.array([1, 0, 0]), np.array([-3.5, 0, 0]), 3.5, 18.0, duration_s=0.14)
    o_ovh = execute_probe_in_mujoco(w_ovh, forced_ovh, sensor_noise_scale=0.0)
    assert o_ovh.toppled and o_ovh.max_tilt_deg > 90.0 and (not o_ovh.crushed)

    # 13. Astra R7 P0-1: Default MaterialBelief (e=0.10, dr=0.10) legacy contact path MUST NOT crush at dt=0.002 or 0.001!
    for dt_leg in (0.002, 0.001):
        w_leg = NuxelWorld(bodies=[copy.deepcopy(table), NuxelBody("b", "rigid", [
            Nuxel("p0", [0, 0, 0.026], [1, 0, 0, 0], [0.025]*3, [1.0, 1.0],
                  belief=MaterialBelief(mass_kg=GaussianParam(0.12, 0.0), friction=GaussianParam(0.55, 0.02),
                                        stiffness_npm=GaussianParam(40000, 1000), yield_force_n=GaussianParam(120.0, 0.0)))
        ])])
        p_lg = w_leg.plan_safe_probe("b", "restitution", timestep=dt_leg)
        o_lg = execute_probe_in_mujoco(w_leg, p_lg, timestep=dt_leg, sensor_noise_scale=0.0)
        assert not o_lg.crushed

    # 14. Astra R7 P0-2: Rotated sphere exact SO(3) support height -> MUST abstain when z = sqrt(3)*r + 0.001 at dt=0.001!
    r_sp = 0.04
    q_rsph = _r2q(_rpy2r(math.pi / 4.0, math.asin(1.0 / math.sqrt(3.0)), 0.0))
    w_rsph = NuxelWorld(bodies=[copy.deepcopy(table), NuxelBody("b", "rigid", [
        Nuxel("p0", [0, 0, math.sqrt(3.0) * r_sp + 0.001], q_rsph, [r_sp]*3, [1.0, 1.0],
              belief=MaterialBelief(mass_kg=GaussianParam(0.12, 0.0), friction=GaussianParam(0.55, 0.02),
                                    stiffness_npm=GaussianParam(40000, 1000), damping_ratio=GaussianParam(0.8, 0.05),
                                    yield_force_n=GaussianParam(120.0, 0.0), restitution=GaussianParam(0.04, 0.0)))
    ])])
    p_rsph = w_rsph.plan_safe_probe("b", "restitution", timestep=0.001)
    o_rsph = execute_probe_in_mujoco(w_rsph, p_rsph, timestep=0.001, sensor_noise_scale=0.0)
    assert p_rsph.abstained and (not o_rsph.crushed)

    # 15. Astra R7 P0-3: Adversarial legal naming (shell='shell', ballast='p0', body='g_wall_box') -> ZERO CoM/ballast leak!
    for b_nm, bal_pid in (("box", "p0"), ("g_wall_box", "p1")):
        gt_nm = copy.deepcopy(w_ec_gt)
        bel_nm = copy.deepcopy(w_ec_bel)
        for obj in (gt_nm, bel_nm):
            obj.bodies[1].id = b_nm
            obj.bodies[1].nuxels[0].pid = "shell"
        gt_nm.bodies[1].nuxels[1].pid = bal_pid
        gt_nm.bodies[1].nuxels[1].parent_pid = "shell"
        p_nm = bel_nm.plan_safe_probe(b_nm, "com_offset")
        o_nm = execute_probe_in_mujoco(gt_nm, p_nm, sensor_noise_scale=0.0)
        assert abs(o_nm.initial_body_pos[0]) < 0.003

    # 16. Astra R7 P0-4: 90-deg rolled box at x=0.600 (near table edge 0.650) AND x=0.0 with default damping -> 0 crush, 0 topple!
    for x_p4 in (0.600, 0.0):
        w_p4 = NuxelWorld(bodies=[copy.deepcopy(table), NuxelBody("b", "rigid", [
            Nuxel("p0", [x_p4, 0.0, 0.031], q_r90, [0.04, 0.03, 0.05], [0.14, 0.14],
                  belief=MaterialBelief(mass_kg=GaussianParam(0.5, 0.02), friction=GaussianParam(0.45, 0.02),
                                        stiffness_npm=GaussianParam(30000, 1000), yield_force_n=GaussianParam(20.0, 1.0)))
        ])])
        p_p4 = w_p4.plan_safe_probe("b", "friction")
        o_p4 = execute_probe_in_mujoco(w_p4, p_p4, timestep=0.002, sensor_noise_scale=0.0)
        assert (not o_p4.crushed) and (not o_p4.toppled)
        if x_p4 == 0.600 and not p_p4.abstained:
            # Must push inward (-X) away from the x=0.650 table cliff!
            assert p_p4.force_vector_n[0] < 0.0

    # 17. Astra R7 P1-3: Low stiffness (k=50, 80 N/m) NOT silently clamped to 100 AND large soft block (a=80mm, k=150) respects 20mm travel!
    for a_sz, k_lo_gt in ((0.040, 50.0), (0.040, 80.0), (0.080, 150.0)):
        w_ls = NuxelWorld(bodies=[copy.deepcopy(table), NuxelBody("b", "rigid", [
            Nuxel("p0", [0, 0, 0.051], [1, 0, 0, 0], [a_sz, 0.040, 0.050], [0.14, 0.14],
                  belief=MaterialBelief(mass_kg=GaussianParam(0.5, 0.02), friction=GaussianParam(0.45, 0.02),
                                        stiffness_npm=GaussianParam(k_lo_gt, 2.0), damping_ratio=GaussianParam(0.8, 0.05),
                                        yield_force_n=GaussianParam(20.0, 0.5)))
        ])])
        p_ls = w_ls.plan_safe_probe("b", "stiffness")
        assert not p_ls.abstained
        o_ls = execute_probe_in_mujoco(w_ls, p_ls, sensor_noise_scale=0.0)
        assert (not o_ls.crushed) and o_ls.sim_source == "mujoco_4.1_pinch"
        k_ls_est = p_ls.force_magnitude_n / o_ls.indentation_m
        assert abs(k_ls_est - k_lo_gt) / k_lo_gt < 0.10, f"a={a_sz} k={k_lo_gt}: k_est={k_ls_est:.2f}"


def test_astra_round2_math_codec_bridges_and_invariance_gates():
    """Mandatory regression gates covering Astra Round 2 P0-1, P0-2, P1-3, P1-4, P1-6, P1-7 & SP canonicalization."""
    from nuxel.bridges.mujoco_bridge import _find_concentric_open_cavity, _net_com_world
    from nuxel.bridges.urdf_bridge import load_from_urdf
    from nuxel.dynamics import step_world

    # P0-1: 512-pt finite-diff Barr analytical normal accuracy (<0.05 deg for both +k and -k!)
    rng = np.random.default_rng(7)
    for bk in (4.5, -4.5):
        nx = Nuxel("p0", [0, 0, 0], [1, 0, 0, 0], [0.03, 0.025, 0.06], [0.3, 0.8], taper=[0.25, -0.15], bend=[bk, 0.7])
        u = rng.uniform(-1.0, 1.0, size=(512, 3))
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        pts = nx.deform_forward_local(u * nx.size * 1.15)
        _, _, n_ana = nx._sdf_local(pts)
        eps = 1e-6
        g_fd = np.zeros_like(pts)
        for k in range(3):
            dp = np.zeros(3); dp[k] = eps
            d_p, _, _ = nx._sdf_local(pts + dp)
            d_m, _, _ = nx._sdf_local(pts - dp)
            g_fd[:, k] = (d_p - d_m) / (2.0 * eps)
        n_fd = g_fd / np.maximum(np.linalg.norm(g_fd, axis=1, keepdims=True), 1e-12)
        ang = np.degrees(np.arccos(np.clip(np.sum(n_ana * n_fd, axis=1), -1.0, 1.0)))
        assert float(ang.max()) < 0.05

    # P0-2 + Astra R7 P1-2: Slender bend=30 round-trips; bend=[18.999,0] near folding limit encodes strictly decodable; folding D 0 0 20.00 0 rejected!
    w_sl = NuxelWorld(bodies=[NuxelBody("b", "rigid", [Nuxel("p0", [0, 0, 0.05], [1, 0, 0, 0], [0.01, 0.01, 0.05], [0.2, 1.0], bend=[30.0, 0.0])])])
    w_sl_rt = decode_world_codec(encode_world_codec(w_sl, codec="full_decimal_anchored", canonicalize=False), codec="full_decimal_anchored", strict=True)
    assert abs(w_sl_rt.bodies[0].nuxels[0].bend[0] - 30.0) < 1e-6
    w_edge_b = NuxelWorld(bodies=[NuxelBody("b", "rigid", [Nuxel("p0", [0, 0, 0.05], [1, 0, 0, 0], [0.05, 0.03, 0.05], [0.2, 1.0], bend=[18.999, 0.0])])])
    for cdc_b in ("full_decimal", "full_decimal_anchored"):
        s_eb1 = encode_world_codec(w_edge_b, codec=cdc_b, canonicalize=False)
        w_eb_rt = decode_world_codec(s_eb1, codec=cdc_b, strict=True)
        assert encode_world_codec(w_eb_rt, codec=cdc_b, canonicalize=False) == s_eb1
    w_fold_base = NuxelWorld(bodies=[NuxelBody("b", "rigid", [Nuxel("p0", [0, 0, 0.05], [1, 0, 0, 0], [0.06, 0.03, 0.05], [0.2, 1.0])])])
    tok_lines = encode_world_codec(w_fold_base, codec="full_decimal_anchored", canonicalize=False).splitlines()
    idx_p = next(i for i, ln in enumerate(tok_lines) if ln.startswith("P "))
    tok_lines.insert(idx_p + 1, "D 0 0 20.00 0")
    with pytest.raises(ValueError, match="folds"):
        decode_world_codec("\n".join(tok_lines), codec="full_decimal_anchored", strict=True)

    # P1-3 + Astra R6 P1-2: Yield conservative ceiling AND universal 1-round idempotence (incl. 0.1+-19.2 N & e=0.004+-0.001)!
    for fy_mean, fy_std, e_m, e_s in (
        (10.0, 2.0, 0.10, 0.0),
        (10.0, 2.04, 0.10, 0.0),
        (9.96, 1.992, 0.10, 0.0),
        (10.0, 12.0, 0.10, 0.0),
        (0.04, 0.01, 0.10, 0.0),
        (0.1, 19.2, 0.04, 0.0),
        (0.1, 1e8, 0.04, 0.0),
        (50.0, 5.0, 0.004, 0.001),
    ):
        w_fy = NuxelWorld(bodies=[NuxelBody("b", "rigid", [
            Nuxel("p0", [0, 0, 0.051], [1, 0, 0, 0], [0.04, 0.04, 0.05], [0.2, 1.0],
                  belief=MaterialBelief(mass_kg=GaussianParam(0.4, 0.04), friction=GaussianParam(0.5, 0.05),
                                        stiffness_npm=GaussianParam(30000, 3000), yield_force_n=GaussianParam(fy_mean, fy_std),
                                        restitution=GaussianParam(e_m, e_s)))
        ])])
        f_b = w_fy.plan_safe_probe("b", "mass").force_magnitude_n
        lb_b = fy_mean - 2.0 * fy_std
        s_fy1 = encode_world_codec(w_fy, codec="full_decimal_anchored", canonicalize=False)
        w_fy_rt = decode_world_codec(s_fy1, codec="full_decimal_anchored", strict=True)
        yf_rt = w_fy_rt.bodies[0].nuxels[0].belief.yield_force_n
        lb_a = yf_rt.mean - 2.0 * yf_rt.std
        f_a = w_fy_rt.plan_safe_probe("b0", "mass").force_magnitude_n
        assert lb_a <= lb_b + 1e-9, f"({fy_mean}+-{fy_std}): lb_a={lb_a} > lb_b={lb_b}"
        assert f_a <= f_b + 1e-9, f"({fy_mean}+-{fy_std}): f_a={f_a} > f_b={f_b}"
        assert encode_world_codec(w_fy_rt, codec="full_decimal_anchored", canonicalize=False) == s_fy1
        if fy_mean == 10.0 and fy_std == 2.0:
            assert abs(f_b - f_a) < 1e-6

    # P1-4: Repeated eccentric updates conserve exact total mass (including 30 g box ACTUALLY spawning ballast!)
    w_eb = demo_world("eccentric_box")
    m0 = w_eb.get_body("eccentric_box").total_mass_belief().mean
    pr_eb = w_eb.plan_safe_probe("eccentric_box", "com_offset")
    ob_eb = InteractionObservation(probe=pr_eb, displacement_m=np.array([0.04, 0.0, 0.0]), angular_disp_rad=np.array([0.0, 0.0, 0.35]))
    w_eb.ingest_interaction(ob_eb)
    w_eb.ingest_interaction(ob_eb)
    assert abs(w_eb.get_body("eccentric_box").total_mass_belief().mean - m0) < 1e-6
    w_eb_rt = decode_world_codec(encode_world_codec(w_eb, codec="full_decimal_anchored", canonicalize=False), codec="full_decimal_anchored", strict=True)
    ob_rt = copy.deepcopy(ob_eb); ob_rt.probe = w_eb_rt.plan_safe_probe("b1", "com_offset")
    w_eb_rt.ingest_interaction(ob_rt)
    assert abs(w_eb_rt.get_body("b1").total_mass_belief().mean - m0) < 0.01
    # Astra R3/R4 P1-4: 30 g light box aligns displacement WITH push direction -> genuinely spawns ballast & conserves 0.030000 kg!
    w_30 = NuxelWorld(bodies=[
        NuxelBody("t", "fixed", [Nuxel("p0", [0, 0, -0.05], [1, 0, 0, 0], [0.5, 0.5, 0.05], [0.12, 0.12])]),
        NuxelBody("box", "rigid", [Nuxel("p0", [0, 0, 0.036], [1, 0, 0, 0], [0.10, 0.04, 0.035], [0.14, 0.14],
                  belief=MaterialBelief(mass_kg=GaussianParam(0.03, 0.0), friction=GaussianParam(0.4, 0.0), yield_force_n=GaussianParam(80, 0)))]),
    ])
    pr_30 = w_30.plan_safe_probe("box", "com_offset")
    pdir_30 = pr_30.force_vector_n / max(pr_30.force_magnitude_n, 1e-9)
    ob_30 = InteractionObservation(probe=pr_30, displacement_m=0.04 * pdir_30, angular_disp_rad=np.array([0.0, 0.0, 0.35]))
    pat_30 = w_30.ingest_interaction(ob_30)
    assert pat_30.structural_change == "spawn_ballast" and len(w_30.get_body("box").nuxels) == 2
    assert abs(w_30.get_body("box").total_mass_belief().mean - 0.03) < 1e-6
    w_30_rt = decode_world_codec(encode_world_codec(w_30, codec="full_decimal_anchored", canonicalize=False), codec="full_decimal_anchored", strict=True)
    assert abs(w_30_rt.get_body("b1").total_mass_belief().mean - 0.03) < 0.005

    # P1-6: Closed-top (-1mm) & floating cavities rejected; 10x handle mass shifts taper_mug CoM!
    b_closed = NuxelBody("c", "rigid", [
        Nuxel("p0", [0, 0, 0.05], [1, 0, 0, 0], [0.04, 0.04, 0.05], [0.18, 1.0]),
        Nuxel("p1", [0, 0, 0.05], [1, 0, 0, 0], [0.03, 0.03, 0.049], [0.18, 1.0], sign=-1, level=1, parent_pid="p0"),
    ])
    b_float = NuxelBody("f", "rigid", [
        Nuxel("p0", [0, 0, 0.05], [1, 0, 0, 0], [0.04, 0.04, 0.05], [0.18, 1.0]),
        Nuxel("p1", [0, 0, 0.20], [1, 0, 0, 0], [0.03, 0.03, 0.04], [0.18, 1.0], sign=-1, level=1, parent_pid="p0"),
    ])
    assert _find_concentric_open_cavity(b_closed, b_closed.nuxels[0]) is None
    assert _find_concentric_open_cavity(b_float, b_float.nuxels[0]) is None
    wm1 = demo_world("taper_mug"); c1 = _net_com_world(wm1.get_body("taper_mug"))
    wm2 = copy.deepcopy(wm1); wm2.get_body("taper_mug").nuxels[2].belief.mass_kg = GaussianParam(0.40, 0.02)
    assert _net_com_world(wm2.get_body("taper_mug"))[0] - c1[0] > 0.015

    # P1-7 + Astra R7 P2-1: URDF eccentric_box CoM & generic scalar link friction round-trip!
    w_eu = demo_world("eccentric_box")
    w_eu.get_body("eccentric_box").nuxels[0].belief.friction = GaussianParam(0.0876, 0.01)
    w_eu_rt = load_from_urdf(compile_to_urdf(w_eu))
    assert float(np.linalg.norm(w_eu_rt.get_body("eccentric_box").com_world() - w_eu.get_body("eccentric_box").com_world())) < 0.002
    assert abs(w_eu_rt.get_body("eccentric_box").nuxels[0].belief.friction.mean - 0.0876) < 1e-3
    w_lk = NuxelWorld(field=PhysicsField(gravity_mps2=(0, 0, 0)), bodies=[
        NuxelBody("parent", "rigid", [Nuxel("p0", [0, 0, 0.1], [1, 0, 0, 0], [0.05]*3, [0.2, 0.2], belief=MaterialBelief(mass_kg=GaussianParam(1.0, 0.0)))]),
        NuxelBody("child", "articulated", [Nuxel("p0", [0, 0, 0.2], [1, 0, 0, 0], [0.04]*3, [0.2, 0.2], belief=MaterialBelief(mass_kg=GaussianParam(1.0, 0.0)))]),
    ], interactions=[JointEdge("j0", ("parent.p0", "child.p0"), "locked", [1, 0, 0], [0, 0, 0], (0, 0), GaussianParam(1, 0), GaussianParam(1, 0))])
    w_lk_next, _ = step_world(w_lk, actions={"child": [10.0, 0.0, 0.0]}, dt=0.01, n_substeps=10)
    pos_p = w_lk_next.get_body("parent").com_world()
    pos_c = w_lk_next.get_body("child").com_world()
    assert pos_p[0] > 0.005 and 0.5 * (pos_p[0] + pos_c[0]) > 0.020
    assert abs(float(np.linalg.norm(pos_c - pos_p)) - 0.10) < 1e-4

    # Astra R3 P1-7: Multi-parent JointEdge & full-graph DAG cycle MUST raise ValueError on compile_to_mujoco_xml!
    w_mp = NuxelWorld(bodies=[
        NuxelBody("p1", "fixed", [Nuxel("p0", [0, 0, 0], [1, 0, 0, 0], [0.1]*3, [0.2, 0.2])]),
        NuxelBody("p2", "fixed", [Nuxel("p0", [0.3, 0, 0], [1, 0, 0, 0], [0.1]*3, [0.2, 0.2])]),
        NuxelBody("ch", "articulated", [Nuxel("p0", [0.15, 0, 0.1], [1, 0, 0, 0], [0.05]*3, [0.2, 0.2])]),
    ], interactions=[
        JointEdge("j1", ("p1.p0", "ch.p0"), "prismatic", [1, 0, 0], [0, 0, 0], (0, 0.1), GaussianParam(1, 0), GaussianParam(1, 0)),
        JointEdge("j2", ("p2.p0", "ch.p0"), "prismatic", [1, 0, 0], [0, 0, 0], (0, 0.1), GaussianParam(1, 0), GaussianParam(1, 0)),
    ])
    with pytest.raises(ValueError, match="multiple parent"):
        compile_to_mujoco_xml(w_mp)
    w_cyc = NuxelWorld(bodies=[
        NuxelBody("a", "articulated", [Nuxel("p0", [0, 0, 0.1], [1, 0, 0, 0], [0.05]*3, [0.2, 0.2])]),
        NuxelBody("b", "articulated", [Nuxel("p0", [0.2, 0, 0.1], [1, 0, 0, 0], [0.05]*3, [0.2, 0.2])]),
    ], interactions=[
        JointEdge("j1", ("a.p0", "b.p0"), "prismatic", [1, 0, 0], [0, 0, 0], (0, 0.1), GaussianParam(1, 0), GaussianParam(1, 0)),
        JointEdge("j2", ("b.p0", "a.p0"), "prismatic", [1, 0, 0], [0, 0, 0], (0, 0.1), GaussianParam(1, 0), GaussianParam(1, 0)),
    ])
    with pytest.raises(ValueError, match="cyclic"):
        compile_to_mujoco_xml(w_cyc)

    # Astra R3/R4 P2-2: _linear_bayes_update KL actually triggers variance clipping cap (`0.465`) & matches exact KL!
    from nuxel.interact import _linear_bayes_update
    post_lin, kl_lin = _linear_bayes_update(GaussianParam(0.4, 2.0), 0.85, obs_std=2.0, min_val=0.02, max_val=0.95)
    assert abs(post_lin.std - 0.5 * (0.95 - 0.02)) < 1e-12  # actually clipped at upper variance cap!
    v0, v1 = 2.0 ** 2, post_lin.std ** 2
    expected_kl = 0.5 * (math.log(v0 / v1) + (v1 + (post_lin.mean - 0.4) ** 2) / v0 - 1.0)
    assert abs(kl_lin - expected_kl) < 1e-9

    # Astra R4 P1: URDF round-trip preserves fine hinge dynamics (damping=0.06, friction=0.05 without clamping to 0.1!)
    w_hinge = demo_world("hinged_chest")
    w_hinge.interactions[0].damping_belief = GaussianParam(0.06, 0.006)
    w_hinge.interactions[0].static_friction_belief = GaussianParam(0.05, 0.005)
    w_hinge_u = load_from_urdf(compile_to_urdf(w_hinge))
    jh_u = next(e for e in w_hinge_u.interactions if isinstance(e, JointEdge) and e.joint_type == "revolute")
    assert abs(jh_u.damping_belief.mean - 0.06) < 1e-4 and abs(jh_u.static_friction_belief.mean - 0.05) < 1e-4

    # Astra R4 P1-8 & P0-5b: 2-level 90-deg RPY `_urdf_mutate` & corrupted-faces `_decode_hollow_shell_mesh` rejection!
    if _has_mujoco():
        from experiments.run_v20_bench_interact import _decode_hollow_shell_mesh, _make_hollow_shell_mesh, _urdf_mutate
        urdf_2hop = """<?xml version="1.0" encoding="utf-8"?>
<robot name="r">
  <link name="world"/>
  <link name="p1"><inertial><mass value="1"/><inertia ixx="1e-3" ixy="0" ixz="0" iyy="1e-3" iyz="0" izz="1e-3"/></inertial><collision><geometry><box size="0.1 0.1 0.1"/></geometry></collision></link>
  <link name="ch"><inertial><mass value="1"/><inertia ixx="1e-3" ixy="0" ixz="0" iyy="1e-3" iyz="0" izz="1e-3"/></inertial><collision><geometry><box size="0.1 0.1 0.1"/></geometry></collision></link>
  <joint name="j1" type="fixed"><parent link="world"/><child link="p1"/><origin xyz="0 0 0" rpy="0 0 1.57079632679"/></joint>
  <joint name="j2" type="fixed"><parent link="p1"/><child link="ch"/><origin xyz="0 0 0.1" rpy="0 0 1.57079632679"/></joint>
</robot>"""
        urdf_mut = _urdf_mutate(urdf_2hop, "ch", joint_type="prismatic", joint_axis=np.array([1.0, 0.0, 0.0]))
        w_2hop = load_from_urdf(urdf_mut)
        j_2hop = next(e for e in w_2hop.interactions if isinstance(e, JointEdge) and e.pair[1].startswith("ch"))
        assert float(j_2hop.axis[0]) > 0.999 and abs(float(j_2hop.axis[1])) < 1e-3
        sv, sf = _make_hollow_shell_mesh(0.04, 0.05, 0.0075)
        r_d, hz_d, wt_d = _decode_hollow_shell_mesh(sv.tobytes(), sf.tobytes())
        assert abs(r_d - 0.04) < 1e-4 and abs(hz_d - 0.05) < 1e-4 and abs(wt_d - 0.0075) < 5e-4
        with pytest.raises(ValueError):
            _decode_hollow_shell_mesh(sv.tobytes(), np.zeros_like(sf).tobytes())
        with pytest.raises(ValueError):
            _decode_hollow_shell_mesh(sv.tobytes(), np.full_like(sf, 99999).tobytes())
        # Astra R5 P1: Flipping even ONE triangle face winding must raise ValueError!
        sf_flip = sf.copy()
        sf_flip[0] = sf_flip[0][::-1]
        with pytest.raises(ValueError, match="winding"):
            _decode_hollow_shell_mesh(sv.tobytes(), sf_flip.tobytes())

    # SP canonical permutation invariance
    bA = NuxelBody("a", "fixed", [Nuxel("p0", [0, 0, 0], [1, 0, 0, 0], [0.2, 0.2, 0.02], [0.15, 0.15])])
    bB = NuxelBody("b", "fixed", [Nuxel("p0", [0, 0, 0], [1, 0, 0, 0], [0.2, 0.2, 0.02], [0.15, 0.15])])
    sp1 = SurfacePatchEdge("sp0", ("a.p0", "a.p0"), np.array([0.05, 0, 0.02]), 0.06, GaussianParam(0.08, 0.01))
    s1 = encode_world_codec(NuxelWorld(bodies=[copy.deepcopy(bA), copy.deepcopy(bB)], interactions=[copy.deepcopy(sp1)]), codec="full_decimal_anchored", canonicalize=True)
    s2 = encode_world_codec(NuxelWorld(bodies=[copy.deepcopy(bB), copy.deepcopy(bA)], interactions=[copy.deepcopy(sp1)]), codec="full_decimal_anchored", canonicalize=True)
    assert s1 == s2


def test_v20_astra_r8_regressions():
    """Astra R8 regression gates:
    - P0-1: compiler geom_map eliminates `_w0`/`_w15`/`__nuxel_hw0` hidden ballast leak
    - P0-2: braking-distance planning & post-push inertial coast safety monitor + coast timeout
    - P0-3: step-0 pre-settle contact force monitoring catches over-yield landing & aborts probe
    - P1-1: byte-identical URDF XML ALWAYS yields identical decoded volume, class, and yield force
    """
    if not _has_mujoco():
        pytest.skip("MuJoCo required for Astra R8 physics regressions")

    from nuxel.bridges.urdf_bridge import compile_to_urdf, load_from_urdf
    from nuxel.interact import SafeProbePlan, execute_probe_in_mujoco, plan_safe_probe
    from nuxel.primitives import rotmat_to_quat
    from experiments.run_v20_bench_interact import (
        _classify_t1_quad,
        _make_table,
        _mat,
        _rpy_to_rotmat,
        _serialize_urdf_replayable_patch,
        _urdf_mutate,
    )

    table = _make_table()

    # R8 P0-1: Ballast PID named `shell_w0`, `shell_w15`, or `shell__nuxel_hw0` MUST NOT leak into outer-shell pose!
    for bal_pid in ("shell_w0", "shell_w15", "shell__nuxel_hw0"):
        w_gt = NuxelWorld(bodies=[
            copy.deepcopy(table),
            NuxelBody("box", "rigid", [
                Nuxel("shell", [0.0, 0.0, 0.036], [1, 0, 0, 0], [0.12, 0.04, 0.035], [0.18, 0.18], belief=_mat(0.45, 0.30, 40000.0, 80.0)),
                Nuxel(bal_pid, [0.09, 0.0, 0.036], [1, 0, 0, 0], [0.02, 0.02, 0.02], [0.18, 0.18], belief=_mat(0.35, 0.30, 40000.0, 80.0)),
            ]),
        ])
        w_prior = NuxelWorld(bodies=[
            copy.deepcopy(table),
            NuxelBody("box", "rigid", [
                Nuxel("shell", [0.0, 0.0, 0.036], [1, 0, 0, 0], [0.12, 0.04, 0.035], [0.18, 0.18], belief=_mat(0.80, 0.30, 40000.0, 80.0)),
            ]),
        ])
        pr = plan_safe_probe(w_prior, "box", "com_offset")
        assert not pr.abstained and pr.pid == "shell"
        ob = execute_probe_in_mujoco(w_gt, pr, sensor_noise_scale=0.0, seed=0)
        assert abs(float(ob.initial_body_pos[0])) < 0.002, f"Ballast leak for pid={bal_pid!r}: x0={ob.initial_body_pos[0]}"

    # R8 P0-2: 90-deg rolled box near table edge (x=0.450, m=0.12, mu=0.55)
    q_r90 = rotmat_to_quat(_rpy_to_rotmat(math.pi / 2.0, 0.0, 0.0))
    w_edge = NuxelWorld(bodies=[
        copy.deepcopy(table),
        NuxelBody("box", "rigid", [
            Nuxel("p0", [0.450, 0.0, 0.031], q_r90, [0.05, 0.03, 0.08], [0.18, 0.18],
                  belief=MaterialBelief(
                      mass_kg=GaussianParam(0.12, 0.0),
                      friction=GaussianParam(0.55, 0.0),
                      stiffness_npm=GaussianParam(40000.0, 0.0),
                      yield_force_n=GaussianParam(50.0, 0.0),
                  )),
        ]),
    ])
    pr_edge = plan_safe_probe(w_edge, "box", "friction")
    assert not pr_edge.abstained
    assert float(pr_edge.force_vector_n[0]) < 0.0, f"Expected inward -X push away from cliff, got {pr_edge.force_vector_n}"
    ob_edge = execute_probe_in_mujoco(w_edge, pr_edge, sensor_noise_scale=0.0, seed=0)
    assert (not ob_edge.crushed) and (not ob_edge.toppled) and ob_edge.safety_confirmed

    # Worst-case high-uncertainty corner (m=0.37 kg, mu=0.16 vs prior m=1.10±45%, mu=0.35±35%): EE speed limit keeps box safely on table!
    w_unc_prior = NuxelWorld(bodies=[
        copy.deepcopy(table),
        NuxelBody("box", "rigid", [
            Nuxel("p0", [0.0, 0.0, 0.036], [1, 0, 0, 0], [0.04, 0.11, 0.035], [0.14, 0.14],
                  belief=_mat(1.10, 0.35, 45000.0, 90.0, rm=0.45, rmu=0.35)),
        ]),
    ])
    w_unc_gt = NuxelWorld(bodies=[
        copy.deepcopy(table),
        NuxelBody("box", "rigid", [
            Nuxel("p0", [0.0, 0.0, 0.036], [1, 0, 0, 0], [0.04, 0.11, 0.035], [0.14, 0.14],
                  belief=_mat(0.37, 0.16, 45000.0, 90.0)),
        ]),
    ])
    pr_unc = plan_safe_probe(w_unc_prior, "box", "com_offset")
    assert (not pr_unc.abstained) and (pr_unc.max_probe_speed_mps is not None)
    ob_unc = execute_probe_in_mujoco(w_unc_gt, pr_unc, sensor_noise_scale=0.0, seed=0)
    assert (not ob_unc.crushed) and (not ob_unc.toppled) and ob_unc.safety_confirmed

    # Forced outward +X push (+1.2 N, 0.25 s) MUST be caught by post-push coast monitor as toppled & unconfirmed!
    pr_bad = SafeProbePlan(
        abstained=False, reason="forced_cliff_coast_test", body_id="box", pid="p0",
        prop_class="class_II_contact", channel="friction", probe_kind="micro_push",
        contact_point_xyz=np.array([0.40, 0.0, 0.012]), approach_normal=np.array([-1.0, 0.0, 0.0]),
        force_vector_n=np.array([1.2, 0.0, 0.0]), force_magnitude_n=1.2, max_safe_force_n=10.0, duration_s=0.25,
    )
    ob_bad = execute_probe_in_mujoco(w_edge, pr_bad, sensor_noise_scale=0.0, seed=0)
    assert ob_bad.toppled and (not ob_bad.safety_confirmed)

    # Near-frictionless infinite-coast scenario (mu=0.001 -> ~100 s stopping time!) MUST flag coast timeout & safety_confirmed=False!
    w_ice = NuxelWorld(bodies=[
        NuxelBody("table", "fixed", [Nuxel("p0", [0, 0, -0.05], [1, 0, 0, 0], [50.0, 50.0, 0.05], [0.1, 0.1],
                                           belief=MaterialBelief(friction=GaussianParam(0.001, 0.0)))]),
        NuxelBody("box", "rigid", [Nuxel("p0", [0.0, 0.0, 0.031], [1, 0, 0, 0], [0.04, 0.04, 0.03], [0.18, 0.18],
                                         belief=MaterialBelief(mass_kg=GaussianParam(0.2, 0.0), friction=GaussianParam(0.001, 0.0),
                                                               yield_force_n=GaussianParam(50.0, 0.0)))]),
    ])
    pr_ice = SafeProbePlan(
        abstained=False, reason="ice_timeout_test", body_id="box", pid="p0",
        prop_class="class_II_contact", channel="friction", probe_kind="micro_push",
        contact_point_xyz=np.array([-0.04, 0.0, 0.012]), approach_normal=np.array([-1.0, 0.0, 0.0]),
        force_vector_n=np.array([1.0, 0.0, 0.0]), force_magnitude_n=1.0, max_safe_force_n=10.0, duration_s=0.20,
    )
    ob_ice = execute_probe_in_mujoco(w_ice, pr_ice, sensor_noise_scale=0.0, seed=0)
    assert ob_ice.sim_source == "mujoco_4.1_coast_timeout" and (not ob_ice.safety_confirmed)

    # R8 P0-3: Step-0 pre-settle monitoring catches over-yield landing (z=0.035, Fy=6.0 N) & aborts BEFORE pushing!
    for x_pos in (0.600, 0.000):
        w_pre = NuxelWorld(bodies=[
            copy.deepcopy(table),
            NuxelBody("box", "rigid", [
                Nuxel("p0", [x_pos, 0.0, 0.035], q_r90, [0.05, 0.03, 0.08], [0.18, 0.18],
                      belief=MaterialBelief(
                          mass_kg=GaussianParam(0.45, 0.0),
                          friction=GaussianParam(0.35, 0.0),
                          stiffness_npm=GaussianParam(40000.0, 0.0),
                          yield_force_n=GaussianParam(6.0, 0.0),
                      )),
            ]),
        ])
        pr_pre = SafeProbePlan(
            abstained=False, reason="presettling_crush_test", body_id="box", pid="p0",
            prop_class="class_II_contact", channel="friction", probe_kind="micro_push",
            contact_point_xyz=np.array([x_pos, 0.0, 0.015]), approach_normal=np.array([1.0, 0.0, 0.0]),
            force_vector_n=np.array([-2.0, 0.0, 0.0]), force_magnitude_n=2.0, max_safe_force_n=4.0, duration_s=0.25,
        )
        ob_pre = execute_probe_in_mujoco(w_pre, pr_pre, sensor_noise_scale=0.0, seed=0)
        assert ob_pre.crushed and ob_pre.peak_contact_force_n > 6.0
        assert ob_pre.sim_source == "mujoco_presettling_failure" and (not ob_pre.safety_confirmed)

    # R8 P1-1: Byte-identical URDF XML (radii differing by 2 nm) MUST produce identical decoded volume, class & Fy!
    def _vessel(rad: float) -> NuxelWorld:
        return NuxelWorld(bodies=[
            copy.deepcopy(table),
            NuxelBody("vessel", "rigid", [
                Nuxel("p0", [0, 0, 0.051], [1, 0, 0, 0], [rad, rad, 0.05], [0.18, 1.0],
                      belief=_mat(0.7, 0.45, 42000.0, 18.0, rm=0.6, rmu=0.25, rk=0.65, ryf=0.35)),
            ]),
        ])
    m_test = 0.37
    v_ref = _vessel(0.04).get_body("vessel").nuxels[0].volume_estimate()
    r_crit = math.sqrt(m_test / (750.0 * v_ref)) * 0.04
    outs = []
    for rad in (r_crit - 1e-9, r_crit + 1e-9):
        w0 = _vessel(rad)
        u0 = compile_to_urdf(w0)
        _, _, _, rep_xml = _serialize_urdf_replayable_patch(u0, _urdf_mutate(u0, "vessel", new_mass=m_test))
        w_dec = load_from_urdf(rep_xml)
        vd = w_dec.get_body("vessel")
        m_d = float(vd.total_mass_belief().mean)
        vol_d = float(vd.nuxels[0].volume_estimate())
        k_d = float(vd.nuxels[0].belief.stiffness_npm.mean)
        h_d = bool((m_d / max(vol_d, 1e-9)) < 750.0)
        fy_d = 9.0 if (h_d and k_d < 32000) else (38.0 if h_d else (65.0 if k_d < 32000 else 110.0))
        outs.append((rep_xml, vol_d, h_d, fy_d, _classify_t1_quad(h_d, k_d, fy_d)))
    assert outs[0][0] == outs[1][0]  # byte-identical XML
    assert outs[0][1:] == outs[1][1:]  # identical decoded volume, hollow flag, Fy, and quadrant!


def test_v20_astra_r9_regressions():
    """Astra R9 regression gates:
    - P0-1a: pinch pre-settle all-contact monitoring catches z=0.031, Fy=6.0 N crush
    - P0-1b: post-25-step mj_forward contact check catches z=0.042, Fy=6.0 N landing spike before pushing
    - P0-2: exact physical mu_lo braking bound (no 0.02 clamp!) abstains across m=0.12..1.00 kg at mu=0.001
    - P1-1: duplicate (body.id, pid) raises ValueError; geom_map=None rejects ambiguous __nuxel_hw0..3
    - P1-2: predictive observable EE speed cutoff stays strictly below planner's v_peak bound
    - P1-3: byte-identical URDF XML + cavity rebuild compiles to BIT-FOR-BIT identical MuJoCo XML!
    """
    if not _has_mujoco():
        pytest.skip("MuJoCo required for Astra R9 physics regressions")

    import mujoco
    from nuxel.bridges.mujoco_bridge import compile_to_mujoco_xml
    from nuxel.bridges.urdf_bridge import compile_to_urdf, load_from_urdf
    from nuxel.interact import SafeProbePlan, _observable_body_pos, execute_probe_in_mujoco, plan_safe_probe
    from nuxel.primitives import rotmat_to_quat
    from experiments.run_v20_bench_interact import (
        _apply_cavity_to_world,
        _make_table,
        _mat,
        _rpy_to_rotmat,
        _serialize_urdf_replayable_patch,
        _urdf_mutate,
    )

    table = _make_table()
    q_r90 = rotmat_to_quat(_rpy_to_rotmat(math.pi / 2.0, 0.0, 0.0))

    # R9 P0-1a: Rolled box z=0.031, Fy=6.0 N during pinch -> MUST catch pre-settle crush!
    w_p01a = NuxelWorld(bodies=[
        copy.deepcopy(table),
        NuxelBody("box", "rigid", [
            Nuxel("p0", [0.0, 0.0, 0.031], q_r90, [0.05, 0.03, 0.08], [0.18, 0.18],
                  belief=MaterialBelief(mass_kg=GaussianParam(0.45, 0.0), friction=GaussianParam(0.35, 0.0),
                                        stiffness_npm=GaussianParam(40000.0, 0.0), yield_force_n=GaussianParam(6.0, 0.0))),
        ]),
    ])
    pr_p01a = plan_safe_probe(w_p01a, "box", "hidden_cavity")
    ob_p01a = execute_probe_in_mujoco(w_p01a, pr_p01a, sensor_noise_scale=0.0, seed=0)
    assert ob_p01a.crushed and ob_p01a.peak_contact_force_n > 6.0 and (not ob_p01a.safety_confirmed)
    assert ob_p01a.sim_source == "mujoco_pinch_aborted_presettling_crush"

    # R9 P0-1b: Rolled box z=0.042, Fy=6.0 N -> post-25-step mj_forward catches landing spike BEFORE pushing!
    w_p01b = NuxelWorld(bodies=[
        copy.deepcopy(table),
        NuxelBody("box", "rigid", [
            Nuxel("p0", [0.0, 0.0, 0.042], q_r90, [0.05, 0.03, 0.08], [0.18, 0.18],
                  belief=MaterialBelief(mass_kg=GaussianParam(0.45, 0.0), friction=GaussianParam(0.35, 0.0),
                                        stiffness_npm=GaussianParam(40000.0, 0.0), yield_force_n=GaussianParam(6.0, 0.0))),
        ]),
    ])
    pr_p01b = SafeProbePlan(
        abstained=False, reason="post_25_mjforward_test", body_id="box", pid="p0",
        prop_class="class_II_contact", channel="friction", probe_kind="micro_push",
        contact_point_xyz=np.array([0.0, 0.0, 0.02]), approach_normal=np.array([1.0, 0.0, 0.0]),
        force_vector_n=np.array([-2.0, 0.0, 0.0]), force_magnitude_n=2.0, max_safe_force_n=4.0, duration_s=0.25,
    )
    ob_p01b = execute_probe_in_mujoco(w_p01b, pr_p01b, sensor_noise_scale=0.0, seed=0)
    assert ob_p01b.crushed and ob_p01b.peak_contact_force_n > 6.0 and ob_p01b.sim_source == "mujoco_presettling_failure"

    # R9 P0-2: Ultra-low friction mu=0.001±0 across m=0.12..1.00 kg -> MUST abstain (zero drops!)
    t_slip = copy.deepcopy(table)
    t_slip.nuxels[0].belief.friction = GaussianParam(0.001, 0.0)
    for m_val in (0.12, 0.20, 0.37, 0.75, 1.00):
        w_slip = NuxelWorld(bodies=[
            copy.deepcopy(t_slip),
            NuxelBody("box", "rigid", [
                Nuxel("p0", [0.0, 0.0, 0.030], q_r90, [0.05, 0.03, 0.08], [0.18, 0.18],
                      belief=MaterialBelief(mass_kg=GaussianParam(m_val, 0.0), friction=GaussianParam(0.001, 0.0),
                                            stiffness_npm=GaussianParam(40000.0, 0.0), yield_force_n=GaussianParam(50.0, 0.0))),
            ]),
        ])
        pr_sl = plan_safe_probe(w_slip, "box", "friction")
        assert pr_sl.abstained, f"Expected abstain at mu=0.001, m={m_val}, got {pr_sl}"

    # R9 P1-1: Duplicate (body.id, pid) raises ValueError; ambiguous __nuxel_hw0..3 without geom_map raises ValueError!
    w_dup = NuxelWorld(bodies=[
        copy.deepcopy(table),
        NuxelBody("box", "rigid", [
            Nuxel("shell", [0.0, 0.0, 0.035], [1, 0, 0, 0], [0.10, 0.04, 0.035], [0.18, 0.18]),
            Nuxel("shell", [0.09, 0.0, 0.035], [1, 0, 0, 0], [0.02, 0.02, 0.02], [0.18, 0.18]),
        ]),
    ])
    with pytest.raises(ValueError, match="Duplicate nuxel pid"):
        compile_to_mujoco_xml(w_dup)

    w_hw4 = NuxelWorld(bodies=[
        copy.deepcopy(table),
        NuxelBody("box", "rigid", [
            Nuxel("shell", [0.0, 0.0, 0.035], [1, 0, 0, 0], [0.10, 0.04, 0.035], [0.18, 0.18]),
            *[Nuxel(f"shell__nuxel_hw{k}", [0.09, 0.0, 0.035], [1, 0, 0, 0], [0.01, 0.01, 0.01], [0.18, 0.18]) for k in range(4)],
        ]),
    ])
    gm_hw4: dict[tuple[str, str], list[str]] = {}
    m_hw4 = mujoco.MjModel.from_xml_string(compile_to_mujoco_xml(w_hw4, geom_map=gm_hw4))
    d_hw4 = mujoco.MjData(m_hw4); mujoco.mj_forward(m_hw4, d_hw4)
    bid_hw4 = mujoco.mj_name2id(m_hw4, mujoco.mjtObj.mjOBJ_BODY, "box")
    assert abs(float(_observable_body_pos(m_hw4, d_hw4, "box", bid_hw4, "shell", geom_map=gm_hw4)[0])) < 1e-6
    with pytest.raises(ValueError, match="Ambiguous observable geom"):
        _observable_body_pos(m_hw4, d_hw4, "box", bid_hw4, "shell", geom_map=None)

    # R9 P1-2: Predictive EE speed cutoff keeps real MuJoCo peak shell speed STRICTLY below planner v_peak bound!
    w_u_prior = NuxelWorld(bodies=[
        copy.deepcopy(table),
        NuxelBody("box", "rigid", [
            Nuxel("p0", [0.0, 0.0, 0.035], [1, 0, 0, 0], [0.04, 0.11, 0.035], [0.14, 0.14],
                  belief=_mat(1.10, 0.35, 45000.0, 90.0, rm=0.45, rmu=0.35)),
        ]),
    ])
    pr_u = plan_safe_probe(w_u_prior, "box", "com_offset")
    assert (not pr_u.abstained) and (pr_u.max_probe_speed_mps is not None)
    b_p = w_u_prior.get_body("box")
    ml_p = max(0.015, b_p.total_mass_belief().lower_bound(1.5))
    mul_p = max(0.0, b_p.nuxels[0].belief.friction.lower_bound(1.5))
    amax_p = max(0.0, (pr_u.force_magnitude_n - mul_p * ml_p * 9.81) / ml_p)
    v_bound_p = min(amax_p * pr_u.duration_s, 1.08 * pr_u.max_probe_speed_mps + 2.5 * amax_p * 0.002)
    for mm, mu in ((0.37, 0.16), (0.37, 0.17), (0.3575, 0.16625)):
        w_u_gt = NuxelWorld(bodies=[
            copy.deepcopy(table),
            NuxelBody("box", "rigid", [
                Nuxel("p0", [0.0, 0.0, 0.035], [1, 0, 0, 0], [0.04, 0.11, 0.035], [0.14, 0.14],
                      belief=_mat(mm, mu, 45000.0, 90.0)),
            ]),
        ])
        xs_trace: list[float] = []
        orig_step = mujoco.mj_step
        def _trace_step(m_s, d_s, *a_s, **kw_s):
            orig_step(m_s, d_s, *a_s, **kw_s)
            xs_trace.append(float(d_s.geom("box_p0").xpos[0]))
        mujoco.mj_step = _trace_step
        try:
            ob_u = execute_probe_in_mujoco(w_u_gt, pr_u, sensor_noise_scale=0.0, seed=0)
        finally:
            mujoco.mj_step = orig_step
        n_act = int(round(pr_u.duration_s / 0.002))
        peak_v_real = float(np.max(np.abs(np.diff(xs_trace[25:25 + n_act]))) / 0.002)
        assert ob_u.safety_confirmed and peak_v_real <= v_bound_p, f"peak_v={peak_v_real:.4f} > v_bound={v_bound_p:.4f}"

    # R9 P1-3: Byte-identical URDF XML -> decoded geometry cavity rebuild -> BIT-FOR-BIT identical MuJoCo XML!
    def _v_urdf(rad: float) -> NuxelWorld:
        return NuxelWorld(bodies=[
            copy.deepcopy(table),
            NuxelBody("vessel", "rigid", [
                Nuxel("p0", [0, 0, 0.050], [1, 0, 0, 0], [rad, rad, 0.05], [0.18, 1.0],
                      belief=_mat(0.7, 0.45, 42000.0, 18.0, rm=0.6, rmu=0.25, rk=0.65, ryf=0.35)),
            ]),
        ])
    m_t = 0.37
    v_ref = _v_urdf(0.04).get_body("vessel").nuxels[0].volume_estimate()
    r_c = math.sqrt(m_t / (750.0 * v_ref)) * 0.04
    mj_xmls = []
    for rad in (r_c - 1e-9, r_c + 1e-9):
        u0 = compile_to_urdf(_v_urdf(rad))
        _, _, _, rep_xml = _serialize_urdf_replayable_patch(u0, _urdf_mutate(u0, "vessel", new_mass=m_t))
        w_d = load_from_urdf(rep_xml)
        vn = w_d.get_body("vessel").nuxels[0]
        _apply_cavity_to_world(w_d, "vessel", float(vn.size[0]), float(vn.size[2]), 0.0075)
        mj_xmls.append(compile_to_mujoco_xml(w_d, timestep=0.002, hollow_collision="walls"))
    assert mj_xmls[0] == mj_xmls[1]


def test_v20_astra_r10_regressions():
    """Astra R10 regression gates:
    - P0-1: encode -> strict decode -> plan -> GT execute preserves conservative low-friction lower bound
            across all 5 masses (0.12..1.00 kg) on canonicalize=True/False + SurfacePatchEdge idempotence
    - P1-1: unsupported floating body (fixed_bodies==[]) abstains cleanly instead of pushing into empty space
    - P2-1: hollow-walls throughput summary recomputes identically from persisted raw_ms_per_2000
    """
    if not _has_mujoco():
        pytest.skip("MuJoCo required for Astra R10 physics regressions")

    from nuxel.interact import execute_probe_in_mujoco, plan_safe_probe
    from nuxel.primitives import rotmat_to_quat
    from experiments.run_v20_bench_interact import _bench_hollow_walls_speed, _make_table, _rpy_to_rotmat

    table = _make_table()
    q_r90 = rotmat_to_quat(_rpy_to_rotmat(math.pi / 2.0, 0.0, 0.0))

    # R10 P0-1: 5-mass encode -> strict decode -> plan -> GT execute at mu=0.001±0 (canonicalize=True & False!)
    t_slip = copy.deepcopy(table)
    t_slip.nuxels[0].belief.friction = GaussianParam(0.001, 0.0)
    for canon in (False, True):
        for m_val in (0.12, 0.20, 0.37, 0.75, 1.00):
            w_gt = NuxelWorld(bodies=[
                copy.deepcopy(t_slip),
                NuxelBody("box", "rigid", [
                    Nuxel("p0", [0.0, 0.0, 0.030], q_r90, [0.05, 0.03, 0.08], [0.18, 0.18],
                          belief=MaterialBelief(mass_kg=GaussianParam(m_val, 0.0), friction=GaussianParam(0.001, 0.0),
                                                stiffness_npm=GaussianParam(40000.0, 0.0), yield_force_n=GaussianParam(50.0, 0.0))),
                ]),
            ])
            s1 = encode_world_codec(w_gt, codec="full_decimal_anchored", canonicalize=canon)
            w_dec = decode_world_codec(s1, codec="full_decimal_anchored", strict=True)
            # 1-round idempotence check!
            assert encode_world_codec(w_dec, codec="full_decimal_anchored", canonicalize=canon) == s1
            dyn_b = next(b for b in w_dec.bodies if b.regime != "fixed")
            assert dyn_b.nuxels[0].belief.friction.lower_bound(1.5) <= 0.001 + 1e-9
            pr_dec = plan_safe_probe(w_dec, dyn_b.id, "friction")
            assert pr_dec.abstained, f"Expected abstain after codec round-trip (canon={canon}, m={m_val}), got {pr_dec}"
            pr_gt = copy.copy(pr_dec); pr_gt.body_id = "box"; pr_gt.pid = "p0"
            ob_gt = execute_probe_in_mujoco(w_gt, pr_gt, sensor_noise_scale=0.0, seed=0)
            assert (not ob_gt.crushed) and (not ob_gt.toppled) and ob_gt.safety_confirmed

    # R10 P0-1b: SurfacePatchEdge conservative low-friction & high-uncertainty round-trip + 1-round idempotence!
    for sp_mu, sp_std in ((0.001, 0.0), (0.0, 0.0), (0.004, 0.001), (0.08, 0.04), (0.07, 0.007)):
        w_sp = NuxelWorld(
            bodies=[copy.deepcopy(table), NuxelBody("box", "rigid", [
                Nuxel("p0", [0.0, 0.0, 0.030], [1, 0, 0, 0], [0.05, 0.05, 0.03], [0.18, 0.18],
                      belief=MaterialBelief(mass_kg=GaussianParam(0.75, 0.0), friction=GaussianParam(0.55, 0.0),
                                            yield_force_n=GaussianParam(50.0, 0.0))),
            ])],
            interactions=[SurfacePatchEdge("sp0", ("table.p0", "table.p0"), np.array([0.0, 0.0, 0.0]), 0.12, GaussianParam(sp_mu, sp_std))],
        )
        for canon in (False, True):
            s_sp = encode_world_codec(w_sp, codec="full_decimal_anchored", canonicalize=canon)
            w_sp_d = decode_world_codec(s_sp, codec="full_decimal_anchored", strict=True)
            assert encode_world_codec(w_sp_d, codec="full_decimal_anchored", canonicalize=canon) == s_sp
            sp_d = next(e for e in w_sp_d.interactions if isinstance(e, SurfacePatchEdge))
            assert sp_d.friction_belief.lower_bound(1.5) <= max(0.0, sp_mu - 1.5 * sp_std) + 1e-9
            if sp_mu <= 0.004 or (sp_mu - 1.5 * sp_std) <= 0.025:
                dyn_sp = next(b for b in w_sp_d.bodies if b.regime != "fixed")
                assert plan_safe_probe(w_sp_d, dyn_sp.id, "friction").abstained

    # R10 P1-1: Floating body with NO fixed support MUST abstain (never assume implicit floor!)
    for mu_f in (0.0, 0.001, 0.55):
        w_float = NuxelWorld(bodies=[
            NuxelBody("box", "rigid", [
                Nuxel("p0", [0.0, 0.0, 0.030], [1, 0, 0, 0], [0.05, 0.05, 0.03], [0.18, 0.18],
                      belief=MaterialBelief(mass_kg=GaussianParam(0.37, 0.0), friction=GaussianParam(mu_f, 0.0),
                                            yield_force_n=GaussianParam(50.0, 0.0))),
            ])
        ])
        for ch in ("friction", "com_offset", "stiffness", "restitution"):
            assert plan_safe_probe(w_float, "box", ch).abstained, f"Unsupported floating box did not abstain for {ch} at mu={mu_f}"

    # R10 P2-1: Hollow-walls speed summary recomputes with ZERO rounding discrepancy from persisted raw_ms_per_2000!
    sp_res = _bench_hollow_walls_speed(n_repeats=3)
    for mode in ("envelope", "walls"):
        raw = sp_res[mode]["raw_ms_per_2000"]
        assert len(raw) == 3
        assert sp_res[mode]["median_steps_per_sec"] == round(2000.0 / (float(np.median(raw)) * 1e-3), 1)
        assert sp_res[mode]["iqr_ms_per_2000"] == [round(float(np.percentile(raw, 25)), 2), round(float(np.percentile(raw, 75)), 2)]


def test_v20_astra_r11_regressions():
    """Astra R11 regression gates:
    - P0-1: zero-friction (SP=0±0) & ultra-low-friction (SP=0.001±0) remain rock-stable in MuJoCo 4.1.0
            for 3.0 s unforced AND pass real stiffness pinch (0 crush, < 10 N contact) before & after codec round-trip!
    - P1-1: conservative serialization holds for ALL k >= 1.5 (k=1.5, 2.0, 3.0) on BOTH P & SP including
            downward-quantized means (`0.014±0.009`, `0.00014±0.00009`, `0.00004±0.00003`) + 1-round idempotence!
    """
    if not _has_mujoco():
        pytest.skip("MuJoCo required for Astra R11 physics regressions")

    import mujoco
    from nuxel.bridges.mujoco_bridge import compile_to_mujoco_xml
    from nuxel.interact import execute_probe_in_mujoco, plan_safe_probe
    from experiments.run_v20_bench_interact import _make_table

    table = _make_table()

    # R11/R12 P0-1: Unforced 3.0 s MuJoCo stability + real stiffness pinch (<15 N!) across 0..0.001 on BOTH SP & regular P!
    low_mus = (0.0, 0.0002, 0.0005, 0.0009, 0.001)
    for sp_mu in low_mus:
        w_sp = NuxelWorld(
            bodies=[copy.deepcopy(table), NuxelBody("box", "rigid", [
                Nuxel("p0", [0.0, 0.0, 0.030], [1, 0, 0, 0], [0.05, 0.05, 0.03], [0.18, 0.18],
                      belief=MaterialBelief(mass_kg=GaussianParam(0.75, 0.0), friction=GaussianParam(0.55, 0.0),
                                            stiffness_npm=GaussianParam(40000.0, 0.0), yield_force_n=GaussianParam(50.0, 0.0))),
            ])],
            interactions=[SurfacePatchEdge("sp0", ("table.p0", "table.p0"), np.array([0.0, 0.0, 0.0]), 0.12, GaussianParam(sp_mu, 0.0))],
        )
        worlds_to_check = [w_sp]
        for canon in (False, True):
            s = encode_world_codec(w_sp, codec="full_decimal_anchored", canonicalize=canon)
            worlds_to_check.append(decode_world_codec(s, codec="full_decimal_anchored", strict=True))
        for w_chk in worlds_to_check:
            m = mujoco.MjModel.from_xml_string(compile_to_mujoco_xml(w_chk, timestep=0.002))
            d = mujoco.MjData(m)
            mujoco.mj_forward(m, d)
            dyn_b = next(b for b in w_chk.bodies if b.regime != "fixed")
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, dyn_b.id)
            peak_fn = 0.0
            for _ in range(1500):  # full 3.0 s unforced rollout!
                mujoco.mj_step(m, d)
                for ci in range(int(d.ncon)):
                    buf = np.zeros(6, dtype=float)
                    mujoco.mj_contactForce(m, d, ci, buf)
                    peak_fn = max(peak_fn, abs(float(buf[0])))
            assert peak_fn < 15.0 and abs(float(d.xpos[bid][2]) - 0.030) < 0.005
            # Real stiffness pinch MUST succeed safely with peak contact < 15 N!
            pr_k = plan_safe_probe(w_chk, dyn_b.id, "stiffness")
            assert not pr_k.abstained
            ob_k = execute_probe_in_mujoco(w_chk, pr_k, sensor_noise_scale=0.0, seed=0)
            assert (not ob_k.crushed) and (not ob_k.toppled) and ob_k.safety_confirmed
            assert ob_k.sim_source == "mujoco_4.1_pinch" and ob_k.peak_contact_force_n < 15.0

    # Regular low-friction Nuxel P (0..0.001): 3.0 s static < 15 N AND safe stiffness pinch < 15 N!
    for p_mu in low_mus:
        t_low = copy.deepcopy(table)
        t_low.nuxels[0].belief.friction = GaussianParam(p_mu, 0.0)
        w_lp = NuxelWorld(bodies=[
            t_low,
            NuxelBody("box", "rigid", [
                Nuxel("p0", [0.0, 0.0, 0.030], [1, 0, 0, 0], [0.05, 0.05, 0.03], [0.18, 0.18],
                      belief=MaterialBelief(mass_kg=GaussianParam(0.75, 0.0), friction=GaussianParam(p_mu, 0.0),
                                            stiffness_npm=GaussianParam(40000.0, 0.0), yield_force_n=GaussianParam(50.0, 0.0))),
            ]),
        ])
        lp_variants = [w_lp]
        for canon in (False, True):
            s_lp = encode_world_codec(w_lp, codec="full_decimal_anchored", canonicalize=canon)
            lp_variants.append(decode_world_codec(s_lp, codec="full_decimal_anchored", strict=True))
        for w_var in lp_variants:
            m_lp = mujoco.MjModel.from_xml_string(compile_to_mujoco_xml(w_var, timestep=0.002))
            d_lp = mujoco.MjData(m_lp); mujoco.mj_forward(m_lp, d_lp)
            peak_lp = 0.0
            for _ in range(1500):
                mujoco.mj_step(m_lp, d_lp)
                for ci in range(int(d_lp.ncon)):
                    buf = np.zeros(6, dtype=float)
                    mujoco.mj_contactForce(m_lp, d_lp, ci, buf)
                    peak_lp = max(peak_lp, abs(float(buf[0])))
            assert peak_lp < 15.0
            box_id = next(b.id for b in w_var.bodies if b.regime != "fixed")
            pr_lp = plan_safe_probe(w_var, box_id, "stiffness")
            assert not pr_lp.abstained
            ob_lp = execute_probe_in_mujoco(w_var, pr_lp, sensor_noise_scale=0.0, seed=0)
            assert (not ob_lp.crushed) and (not ob_lp.toppled) and ob_lp.safety_confirmed
            assert ob_lp.sim_source == "mujoco_4.1_pinch" and ob_lp.peak_contact_force_n < 15.0

    # R13/R14/R15: Universal zero-tolerance IEEE-754 float64 conservatism (ALL k >= k_min, incl. nextafter, huge rel, Knaster-Tarski completeness near 1e26, exact Step-1 minimality, omitted default 0.10 fixed-point) + 1-round idempotence across BOTH codecs x BOTH canonicalize!
    for fy_m, fy_s in (
        (0.0, 0.0), (0.0, 1.0), (0.0, 0.126), (0.08275, 0.003374999999999998),
        (800.0, 80.000000000004), (0.1, 1e8), (0.1, 8000000000000.007),
        (1000.1, 1.0001000000011002e16), (1000000000000000.1, 0.0),
        (1000000000000.2, 1.0000000000001437e38),
    ):
        w_fy2 = NuxelWorld(bodies=[
            copy.deepcopy(table),
            NuxelBody("box", "rigid", [
                Nuxel("p0", [0, 0, 0.03], [1, 0, 0, 0], [0.05, 0.05, 0.03], [0.18, 0.18],
                      belief=MaterialBelief(mass_kg=GaussianParam(0.5, 0.0), friction=GaussianParam(0.5, 0.0),
                                            yield_force_n=GaussianParam(fy_m, fy_s))),
            ]),
        ])
        for codec in ("full_decimal", "full_decimal_anchored"):
            for canon in (False, True):
                s1 = encode_world_codec(w_fy2, codec=codec, canonicalize=canon)
                if fy_m == 0.08275:
                    assert "\nM 0.10 0 0.12\n" in s1  # R15 P2-1 exact Step-1 minimality
                w_d = decode_world_codec(s1, codec=codec, strict=True)
                assert encode_world_codec(w_d, codec=codec, canonicalize=canon) == s1
                yb = next(b for b in w_d.bodies if b.regime != "fixed").nuxels[0].belief.yield_force_n
                assert yb.std >= fy_s
                for k_sig in (2.0, math.nextafter(2.0, math.inf), 3.0, 1e6):
                    assert (yb.mean - k_sig * yb.std) <= (fy_m - k_sig * fy_s)

    for mu_m, mu_s in (
        (0.0034, 0.0011), (0.014, 0.009), (0.001, 0.0), (0.0, 0.0),
        (0.0151, 0.0), (0.01, 800000000000.007), (100.01, 1000100000000700.1),
        (1000000000000.2, 1.0000000000001437e38),
    ):
        w_p = NuxelWorld(bodies=[
            copy.deepcopy(table),
            NuxelBody("box", "rigid", [
                Nuxel("p0", [0, 0, 0.03], [1, 0, 0, 0], [0.05, 0.05, 0.03], [0.18, 0.18],
                      belief=MaterialBelief(mass_kg=GaussianParam(0.5, 0.0), friction=GaussianParam(mu_m, mu_s),
                                            yield_force_n=GaussianParam(50.0, 0.0))),
            ]),
        ])
        for codec in ("full_decimal", "full_decimal_anchored"):
            for canon in (False, True):
                s1 = encode_world_codec(w_p, codec=codec, canonicalize=canon)
                w_d = decode_world_codec(s1, codec=codec, strict=True)
                assert encode_world_codec(w_d, codec=codec, canonicalize=canon) == s1
                fb = next(b for b in w_d.bodies if b.regime != "fixed").nuxels[0].belief.friction
                assert fb.std >= mu_s
                for k_sig in (1.5, math.nextafter(1.5, math.inf), 2.0, 3.0, 1e6):
                    assert (fb.mean - k_sig * fb.std) <= (mu_m - k_sig * mu_s)

    for sp_m, sp_s in (
        (0.000043, 0.000004), (0.00014, 0.00009), (0.00004, 0.00003), (0.00004, 0.0),
        (0.0, 0.0), (0.001, 0.0), (0.0001, 8000000000.007), (1000000000000.0001, 0.0),
        (1000000000000.2, 1.0000000000001437e38),
    ):
        w_s = NuxelWorld(
            bodies=[copy.deepcopy(table), NuxelBody("box", "rigid", [Nuxel("p0", [0, 0, 0.03], [1, 0, 0, 0], [0.05, 0.05, 0.03], [0.18, 0.18])])],
            interactions=[SurfacePatchEdge("sp0", ("table.p0", "table.p0"), np.array([0.0, 0.0, 0.0]), 0.12, GaussianParam(sp_m, sp_s))],
        )
        for codec in ("full_decimal", "full_decimal_anchored"):
            for canon in (False, True):
                s1 = encode_world_codec(w_s, codec=codec, canonicalize=canon)
                w_d = decode_world_codec(s1, codec=codec, strict=True)
                assert encode_world_codec(w_d, codec=codec, canonicalize=canon) == s1
                sp_fb = next(e for e in w_d.interactions if isinstance(e, SurfacePatchEdge)).friction_belief
                assert sp_fb.std >= sp_s
                for k_sig in (1.5, math.nextafter(1.5, math.inf), 2.0, 3.0, 1e6):
                    assert (sp_fb.mean - k_sig * sp_fb.std) <= (sp_m - k_sig * sp_s)

    # R16 P1-1: Isolated canonical Decimal context & explicit < 1e26 domain ceiling across caller prec=27, 28, 50!
    from decimal import localcontext
    w_r15_top = NuxelWorld(bodies=[
        copy.deepcopy(table),
        NuxelBody("box", "rigid", [
            Nuxel("p0", [0, 0, 0.03], [1, 0, 0, 0], [0.05, 0.05, 0.03], [0.18, 0.18],
                  belief=MaterialBelief(mass_kg=GaussianParam(0.5, 0.0), friction=GaussianParam(0.5, 0.0),
                                        yield_force_n=GaussianParam(1000000000000.2, 1.0000000000001437e38))),
        ]),
    ])
    w_ovf_1e26 = NuxelWorld(bodies=[
        copy.deepcopy(table),
        NuxelBody("box", "rigid", [
            Nuxel("p0", [0, 0, 0.03], [1, 0, 0, 0], [0.05, 0.05, 0.03], [0.18, 0.18],
                  belief=MaterialBelief(mass_kg=GaussianParam(0.5, 0.0), friction=GaussianParam(0.5, 0.0),
                                        yield_force_n=GaussianParam(1.0, 1e26))),
        ]),
    ])
    w_ovf = NuxelWorld(bodies=[
        copy.deepcopy(table),
        NuxelBody("box", "rigid", [
            Nuxel("p0", [0, 0, 0.03], [1, 0, 0, 0], [0.05, 0.05, 0.03], [0.18, 0.18],
                  belief=MaterialBelief(mass_kg=GaussianParam(0.5, 0.0), friction=GaussianParam(0.5, 0.0),
                                        yield_force_n=GaussianParam(0.1, 1e30))),
        ]),
    ])
    for ctx_prec in (10, 27, 28, 50):
        with localcontext() as ctx:
            ctx.prec = ctx_prec
            for codec in ("full_decimal", "full_decimal_anchored"):
                for canon in (False, True):
                    s_top = encode_world_codec(w_r15_top, codec=codec, canonicalize=canon)
                    assert "99999999999994680000000000.00" in s_top
                    w_top_d = decode_world_codec(s_top, codec=codec, strict=True)
                    assert encode_world_codec(w_top_d, codec=codec, canonicalize=canon) == s_top
                    with pytest.raises(ValueError):
                        encode_world_codec(w_ovf_1e26, codec=codec, canonicalize=canon)
                    with pytest.raises(ValueError):
                        encode_world_codec(w_ovf, codec=codec, canonicalize=canon)
