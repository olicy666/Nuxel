"""Unit tests for Physel-3D v0.3: Multi-Codec Idempotence, Quaternion Edge Cases,
Strict Decimal/JSON Validation, Anti-Copying Prompts, Counterfactuals, and GT-Controlled Rollouts.
"""

import copy
import re

import numpy as np
import pytest

from physel3d import (
    GaussianParam,
    JointEdge,
    MaterialBelief,
    MuJoCoVerifier,
    Physel,
    PhyselBody,
    PhyselTokenizer,
    PhyselWorld,
    PhysicsField,
    SUPPORTED_CODECS,
    audit_prompt_leakage,
    canonicalize_world,
    decode_world_codec,
    encode_world_codec,
    generate_counterfactual_pairs,
    generate_v03_corpus,
    make_hollow_vessel,
    quat_normalize,
)
from experiments.eval_bench9 import evaluate_world_against_gt


def _sample_rich_world() -> PhyselWorld:
    # Half-mm hollow vessel cavity: half_h=0.055, wall=0.011 => cav_h = 0.0495 m!
    table = PhyselBody("table", "fixed", [
        Physel("p0", [0.0, 0.0, -0.05], [1, 0, 0, 0], [0.70, 0.60, 0.05], [0.12, 0.12],
               belief=MaterialBelief(mass_kg=GaussianParam(50.0, 0.0), friction=GaussianParam(0.50, 0.0),
                                     stiffness_npm=GaussianParam(5000.0, 0.0), yield_force_n=GaussianParam(500.0, 0.0)))
    ])
    cup = make_hollow_vessel(
        "cup", "elastoplastic", (0.18, -0.09), outer_r=0.046, half_h=0.055, wall=0.011,
        belief=MaterialBelief(
            mass_kg=GaussianParam(0.21, 0.21 * 0.22),
            friction=GaussianParam(0.33, 0.33 * 0.05),
            stiffness_npm=GaussianParam(1520.0, 1520.0 * 0.05),
            yield_force_n=GaussianParam(7.2, 0.72),
        ),
    )
    drw = PhyselBody("drawer", "articulated", [
        Physel("p0", [-0.08, 0.14, 0.108], [1, 0, 0, 0], [0.110, 0.092, 0.048], [0.15, 0.15],
               belief=MaterialBelief(
                   mass_kg=GaussianParam(0.56, 0.056),
                   friction=GaussianParam(0.61, 0.0305),
                   stiffness_npm=GaussianParam(2610.0, 130.5),
                   yield_force_n=GaussianParam(21.4, 2.14),
               ))
    ])
    return PhyselWorld(
        field=PhysicsField.mars(),
        bodies=[table, cup, drw],
        interactions=[
            JointEdge(
                eid="j0", pair=("table.p0", "drawer.p0"), joint_type="prismatic",
                axis=np.array([1.0, 0.0, 0.0]), anchor=np.zeros(3), limits=(0.0, 0.32),
                damping_belief=GaussianParam(2.4, 0.24), static_friction_belief=GaussianParam(1.9, 0.19),
            )
        ],
    )


def test_v03_all_codecs_string_idempotence_and_half_mm_cavities():
    w = _sample_rich_world()
    for codec in SUPPORTED_CODECS:
        s1 = encode_world_codec(w, codec=codec, canonicalize=True)
        w_dec = decode_world_codec(s1, codec=codec, strict=True)
        assert encode_world_codec(w_dec, codec=codec, canonicalize=False) == s1, f"nocanon idempotence failed on {codec}"
        assert encode_world_codec(w_dec, codec=codec, canonicalize=True) == s1, f"canon idempotence failed on {codec}"

    # Full-Decimal and Compact-JSON preserve exact half-mm cavity (0.0495 m) and exact materials (0.00% error)
    for codec in ("full_decimal", "compact_json"):
        s = encode_world_codec(w, codec=codec, canonicalize=True)
        dec = decode_world_codec(s, codec=codec, strict=True)
        assert abs(dec.field.gravity_mps2[2] - (-3.72)) < 1e-9
        cup_b = next(b for b in dec.bodies if b.regime == "elastoplastic")
        cav = next(p for p in cup_b.physels if p.sign < 0)
        assert cav.level == 1 and cav.parent_pid == "p0" and cav.belief.mass_kg.mean == 0.0
        assert abs(cav.size[2] - 0.0495) < 1e-6
        assert abs(cup_b.total_mass_belief().mean - 0.21) < 1e-9
        assert abs(cup_b.physels[0].belief.friction.mean - 0.33) < 1e-9
        assert abs(cup_b.physels[0].belief.stiffness_npm.mean - 1520.0) < 1e-9
        assert abs(cup_b.physels[0].belief.yield_force_n.mean - 7.2) < 1e-9

    # Material-Decimal matches opaque_10bit on geometry bins while keeping exact SI decimal materials
    s10 = encode_world_codec(w, codec="opaque_10bit", canonicalize=True)
    smd = encode_world_codec(w, codec="material_decimal", canonicalize=True)
    lines10 = s10.splitlines()
    linesmd = smd.splitlines()
    assert len(lines10) == len(linesmd)
    for l10, lmd in zip(lines10, linesmd):
        if l10.startswith("P "):
            c10, cmd = l10.split(), lmd.split()
            assert c10[:14] == cmd[:14] and c10[18:] == cmd[18:]
        else:
            assert l10 == lmd
    dec_md = decode_world_codec(smd, codec="material_decimal", strict=True)
    cup_md = next(b for b in dec_md.bodies if b.regime == "elastoplastic")
    assert abs(cup_md.total_mass_belief().mean - 0.21) < 1e-9
    assert abs(cup_md.physels[0].belief.stiffness_npm.mean - 1520.0) < 1e-9


def test_v03_quaternion_edge_cases_and_strict_parser_rejections():
    tok = PhyselTokenizer(n_bins=1024)
    rng = np.random.default_rng(2026)
    edge_quats = [
        np.array([1.0, 0.0, 0.0, 0.0]),
        np.array([-1.0, 0.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 1.0, 0.0]),
        np.array([0.0, 1.0, 0.0, 0.0]),
        np.array([np.sqrt(0.5), np.sqrt(0.5), 0.0, 0.0]),
        np.array([0.5, 0.5, 0.5, 0.5]),
        np.array([-0.5, -0.5, -0.5, -0.5]),
        np.array([1.0, 1.0, 1.0, 0.0]) / np.sqrt(3.0),
        np.array([0.0, 1.0, 1.0, 1.0]) / np.sqrt(3.0),
        np.array([0.0, -1.0, 1.0, 1.0]) / np.sqrt(3.0),
    ] + [quat_normalize(rng.normal(size=4)) for _ in range(40)]

    for q in edge_quats:
        lq1, rem1 = tok._encode_quat_s3_dec(q, decimals=4)
        q_dec = tok._decode_quat_s3_dec(lq1, rem1, strict=True)
        lq2, rem2 = tok._encode_quat_s3_dec(q_dec, decimals=4)
        assert lq1 == lq2 and rem1 == rem2
        ang_deg = float(np.rad2deg(2.0 * np.arccos(np.clip(abs(np.dot(quat_normalize(q), q_dec)), 0.0, 1.0))))
        assert ang_deg < 0.03

    # Strict parser rejections on full_decimal
    w = _sample_rich_world()
    good_dec = encode_world_codec(w, "full_decimal", canonicalize=True)
    # No negative zero emitted
    assert "-0" not in good_dec.split()
    assert "-0.0000" not in good_dec
    assert "0.0000" not in good_dec

    # Reject negative zero, leading zeros, sci-notation, NaN, prose, non-ASCII digits, wrong field width
    for bad in (
        good_dec.replace("F 0 0 -3.72", "F -0 0 -3.72"),
        good_dec.replace("F 0 0 -3.72", "F 0.00 0 -3.72"),
        good_dec.replace("F 0 0 -3.72", "F 00.0 0 -3.72"),
        good_dec.replace("0.10", "1e-1", 1),
        good_dec.replace("0.10", "+0.10", 1),
        good_dec.replace("0.10", "NaN", 1),
        good_dec.replace(" 0.21 ", " 0.1995 "),
        good_dec.replace("1520", "1520.0"),
        good_dec.replace("0.21", "0.٢١"),
        "extra prose\n" + good_dec,
        good_dec + "\n" + good_dec,
    ):
        with pytest.raises(ValueError):
            decode_world_codec(bad, "full_decimal", strict=True)

    # Illegal smallest-3 quat norm rejected in strict mode
    with pytest.raises(ValueError, match="illegal smallest-3"):
        tok._decode_quat_s3_dec(0, (0.7071, 0.7071, 0.7071), strict=True)

    # Negative CSG cavity with non-zero mass rejected in ALL 4 codecs (opaque_10bit, material_decimal, full_decimal, compact_json)
    for c_name, bad_val in (
        ("full_decimal", "0.05"),
        ("material_decimal", "0.05"),
        ("opaque_10bit", "42"),
    ):
        s_ok = encode_world_codec(w, c_name, canonicalize=True)
        bad_cav_lines = []
        for ln in s_ok.splitlines():
            if ln.startswith("P ") and ((int(ln.split()[1]) >> 2) & 1) == 1:
                cols = ln.split()
                cols[14] = bad_val
                bad_cav_lines.append(" ".join(cols))
            else:
                bad_cav_lines.append(ln)
        with pytest.raises(ValueError, match="negative CSG cavity"):
            decode_world_codec("\n".join(bad_cav_lines), c_name, strict=True)

    # Strict JSON rejections (bool, NaN, prose, duplicate keys, integer -0, sci-notation)
    good_json = encode_world_codec(w, "compact_json", canonicalize=True)
    for bad_j in (
        "here is json: " + good_json,
        good_json.replace("[0,0,-3.72", "[true,0,-3.72"),
        good_json.replace("-3.72", "NaN"),
        good_json.replace("[0,0,-3.72", "[-0,0,-3.72"),
        good_json.replace("0.1,0.5", "1e-1,0.5"),
        '{"f":[0,0,-3.72,0.1,0.5,0.01],"f":[0,0,-3.72,0.1,0.5,0.01],"b":[],"e":[]}',
    ):
        with pytest.raises(ValueError):
            decode_world_codec(bad_j, "compact_json", strict=True)

    # No pre-rounding double-rounding in _quant_decimal (Astra M3 regression)
    from physel3d.tokenizer import _fmt_canon_dec
    assert _fmt_canon_dec(0.1250000000001, 2) == "0.13"


def test_v03_derived_prompts_zero_leakage_and_counterfactuals():
    tr, _ = generate_v03_corpus(18, split="train", seed=11, verify_with_mujoco=False)
    te, _ = generate_v03_corpus(12, split="test", seed=22, verify_with_mujoco=False, exclude_hashes={r["world_hash"] for r in tr})
    cf = generate_counterfactual_pairs(n_pairs=12, seed=33, verify_with_mujoco=False)
    assert len(cf) == 24

    # Zero same-field target leakage across ALL prompts + zero 'canonical' word + scanner catches x-adjacent numbers
    for r in tr + te + cf:
        leak = audit_prompt_leakage(r["prompt_derived_hard"], r["meta"])
        assert leak["same_field_leaked_count"] == 0, f"Same-field leakage in {r['id']}: {leak}"
        for pk in ("prompt_si", "prompt_derived_easy", "prompt_derived_hard"):
            assert "canonical" not in r[pk].lower()
    # Verify full lexical scanner catches x-adjacent cross-field numbers (Astra M1 regression)
    synth_meta = {"objects": [{"mass": 0.21, "friction": 0.33, "stiffness": 1500.0, "yield_f": 9.8, "sx": 0.05, "sy": 0.05, "sz": 0.05}]}
    synth_leak = audit_prompt_leakage("full_dims=(13.8x9.8x10.4)cm, crush_limit=9800mN", synth_meta)
    assert synth_leak["leaked_count"] == 1 and synth_leak["same_field_leaked_count"] == 0

    # Exact bit-for-bit weight string invariance on gravity_weight counterfactual pairs
    grav_arms: dict[str, dict[str, dict]] = {}
    for r in cf:
        if r["cf_type"] == "gravity_weight":
            grav_arms.setdefault(r["cf_pair_id"], {})[r["cf_arm"]] = r
    assert len(grav_arms) == 4
    for pid, arms in grav_arms.items():
        wa = re.search(r"weight=\d+\.\d+N", arms["A"]["prompt_derived_hard"])
        wb = re.search(r"weight=\d+\.\d+N", arms["B"]["prompt_derived_hard"])
        assert wa is not None and wb is not None and wa.group(0) == wb.group(0)
        ma = arms["A"]["meta"]["objects"][0]["mass"]
        mb = arms["B"]["meta"]["objects"][0]["mass"]
        assert abs((mb / ma) / (9.81 / 3.72) - 1.0) < 0.03


def test_v03_gt_controlled_rollout_catches_mass_error():
    try:
        import mujoco  # noqa: F401
    except ImportError:
        pytest.skip("mujoco not installed in local env")
    te, _ = generate_v03_corpus(6, split="test", seed=202609, verify_with_mujoco=True)
    verifier = MuJoCoVerifier()
    # Pick the planetary_lift_scene (single rigid block)
    rec = next(r for r in te if r["archetype"] == "planetary_lift_scene")
    w_gt = PhyselWorld.from_physir(rec["physir_json"], fmt="json")
    ev_gt = evaluate_world_against_gt(w_gt, rec, verifier=verifier)
    assert ev_gt["s_joint_v03"] is True and ev_gt["gt_controlled_rollout_ok"] is True

    # Full-Decimal GT also passes S_joint_v03 cleanly
    w_dec = decode_world_codec(rec["targets"]["full_decimal"], "full_decimal", strict=True)
    ev_dec = evaluate_world_against_gt(w_dec, rec, verifier=verifier)
    assert ev_dec["s_joint_v03"] is True and ev_dec["gt_controlled_rollout_ok"] is True

    # Corrupt predicted mass by 1.8x (exact GT geometry): GT-controlled lift force 1.45*m_gt*|g| CANNOT lift it!
    w_heavy = copy.deepcopy(w_gt)
    for b in w_heavy.bodies:
        if b.regime != "fixed":
            for p in b.physels:
                if p.sign >= 0:
                    m_bad = p.belief.mass_kg.mean * 1.8
                    p.belief.mass_kg = GaussianParam(m_bad, 0.05 * m_bad)
    ev_heavy = evaluate_world_against_gt(w_heavy, rec, verifier=verifier)
    assert ev_heavy["acc_material_5pct"] is False
    assert ev_heavy["gt_controlled_rollout_ok"] is False
    assert ev_heavy["s_joint_v03"] is False

    # Astra H3 regression: swapped table X/Y orientation (160mm error) MUST fail full-scene S_joint_v03!
    w_bad_table = copy.deepcopy(w_gt)
    tb = next(b for b in w_bad_table.bodies if b.regime == "fixed")
    tb.physels[0].size = np.array([tb.physels[0].size[1] + 0.12, tb.physels[0].size[0], tb.physels[0].size[2]])
    ev_bt = evaluate_world_against_gt(w_bad_table, rec, verifier=verifier)
    assert ev_bt["table_geom_ok"] is False
    assert ev_bt["s_joint_v03"] is False

    # Astra H3 regression: rotated hollow cavity + wrong eps=[3,3] MUST fail CSG+SDF check!
    rec_cup = next(r for r in te if r["archetype"] == "fragile_cup_table")
    w_bad_cav = PhyselWorld.from_physir(rec_cup["physir_json"], fmt="json")
    cb = next(b for b in w_bad_cav.bodies if b.regime != "fixed")
    cav = next(p for p in cb.physels if p.sign < 0)
    cav.quat = quat_normalize([np.sqrt(0.5), np.sqrt(0.5), 0.0, 0.0])
    cav.eps = np.array([3.0, 3.0])
    ev_bc = evaluate_world_against_gt(w_bad_cav, rec_cup, verifier=verifier)
    assert ev_bc["csg_geometry_ok"] is False
    assert ev_bc["s_joint_v03"] is False
