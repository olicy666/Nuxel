"""Tests for Nuxel v1.0 spatial-anchor inline joint addressing (`full_decimal_anchored`)."""

from __future__ import annotations

import numpy as np
import pytest

from nuxel import (
    BondEdge,
    GaussianParam,
    JointEdge,
    MaterialBelief,
    Nuxel,
    NuxelBody,
    NuxelWorld,
    PhysicsField,
    decode_world_codec,
    encode_world_codec,
)
from nuxel.factory import V04_GRAVITY_BANDS
from nuxel.v07_eval import strict_decode_v07
from nuxel.v07_scaling import _sample_multiobj_world_v07, get_v07_system_prompt


def _belief(m=1.0, mu=0.45, k=50000.0, yf=30.0) -> MaterialBelief:
    return MaterialBelief(
        mass_kg=GaussianParam(m, 0.15 * m),
        friction=GaussianParam(mu, 0.1 * mu),
        stiffness_npm=GaussianParam(k, 0.1 * k),
        yield_force_n=GaussianParam(yf, 0.1 * yf),
    )


def _make_articulated_scene(n_distractors: int = 8) -> NuxelWorld:
    bodies = [
        NuxelBody(
            "table",
            "fixed",
            [Nuxel("p0", [0.0, 0.0, -0.05], [1, 0, 0, 0], [0.85, 0.75, 0.05], [0.15, 0.15], belief=_belief(50.0, 0.5, 5000.0, 500.0))],
        ),
        NuxelBody(
            "cabinet",
            "fixed",
            [Nuxel("p0", [0.32, 0.25, 0.15], [1, 0, 0, 0], [0.16, 0.14, 0.15], [0.15, 0.15], belief=_belief(12.0, 0.5, 50000.0, 200.0))],
        ),
        NuxelBody(
            "drawer_table",
            "articulated",
            [Nuxel("p0", [-0.30, 0.10, 0.105], [1, 0, 0, 0], [0.09, 0.08, 0.045], [0.15, 0.15], belief=_belief(1.4, 0.4, 42000.0, 35.0))],
        ),
        NuxelBody(
            "drawer_cab",
            "articulated",
            [Nuxel("p0", [0.32, 0.25, 0.22], [1, 0, 0, 0], [0.12, 0.10, 0.04], [0.15, 0.15], belief=_belief(0.9, 0.35, 38000.0, 28.0))],
        ),
    ]
    for i in range(n_distractors):
        x = -0.55 + 0.14 * (i % 5)
        y = -0.45 + 0.22 * (i // 5)
        bodies.append(
            NuxelBody(
                f"box_{i}",
                "rigid",
                [Nuxel("p0", [x, y, 0.046], [1, 0, 0, 0], [0.045, 0.045, 0.045], [0.20, 0.20], belief=_belief(0.75 + 0.1 * i))],
            )
        )
    interactions = [
        JointEdge(
            eid="j_table",
            pair=("table.p0", "drawer_table.p0"),
            joint_type="prismatic",
            axis=np.array([1.0, 0.0, 0.0]),
            anchor=np.zeros(3),
            limits=(0.0, 0.24),
            damping_belief=GaussianParam(1.5, 0.15),
            static_friction_belief=GaussianParam(1.8, 0.18),
        ),
        JointEdge(
            eid="j_cab",
            pair=("cabinet.p0", "drawer_cab.p0"),
            joint_type="revolute",
            axis=np.array([0.0, 0.0, 1.0]),
            anchor=np.zeros(3),
            limits=(0.0, 1.57),
            damping_belief=GaussianParam(0.8, 0.08),
            static_friction_belief=GaussianParam(0.6, 0.06),
        ),
        BondEdge(
            eid="bond_0",
            pair=("table.p0", "box_0.p0"),
            rest_rel_pos=np.zeros(3),
            stiffness_npm=12000.0,
            yield_strain=0.12,
        ),
    ]
    return NuxelWorld(field=PhysicsField(gravity_mps2=(0.0, 0.0, -9.81)), bodies=bodies, interactions=interactions)


def test_anchored_joint_zero_ordinal_and_exact_idempotence():
    w = _make_articulated_scene(n_distractors=10)
    s1 = encode_world_codec(w, "full_decimal_anchored", canonicalize=True)
    assert "\nEJ " not in s1
    assert "\nEB " not in s1
    assert "\nJ " in s1
    assert "\nJB " in s1

    w1 = decode_world_codec(s1, "full_decimal_anchored", strict=True)
    s2 = encode_world_codec(w1, "full_decimal_anchored", canonicalize=True)
    assert s1 == s2

    # Also verifies strict_decode_v07 compatibility + exact joint parent/child preservation
    dec = strict_decode_v07(s1, "full_decimal_anchored")
    assert dec["grammar_valid"] is True
    assert dec["precision_grid_valid"] is True
    jnts = [e for e in dec["canon_world"].interactions if isinstance(e, JointEdge)]
    assert len(jnts) == 2
    bmap = {b.id: b for b in dec["canon_world"].bodies}
    for j in jnts:
        p_id, c_id = j.pair[0].split(".")[0], j.pair[1].split(".")[0]
        assert bmap[c_id].regime == "articulated"
        assert p_id != c_id


def test_anchored_joint_invariant_to_distractor_count_and_body_permutation():
    w_small = _make_articulated_scene(n_distractors=2)
    w_large = _make_articulated_scene(n_distractors=12)
    s_small = encode_world_codec(w_small, "full_decimal_anchored", canonicalize=True)
    s_large = encode_world_codec(w_large, "full_decimal_anchored", canonicalize=True)

    # Extract J lines from both: identical J tokens regardless of K=2 vs K=12!
    j_small = sorted(ln for ln in s_small.splitlines() if ln.startswith("J "))
    j_large = sorted(ln for ln in s_large.splitlines() if ln.startswith("J "))
    assert j_small == j_large

    # Shuffling input body order yields the exact same canonical anchored string
    rng = np.random.default_rng(7)
    w_perm = _make_articulated_scene(n_distractors=8)
    rng.shuffle(w_perm.bodies)
    s_orig = encode_world_codec(_make_articulated_scene(n_distractors=8), "full_decimal_anchored", canonicalize=True)
    s_perm = encode_world_codec(w_perm, "full_decimal_anchored", canonicalize=True)
    assert s_orig == s_perm


def test_anchored_joint_multiobj_k1_to_k10_roundtrip():
    rng = np.random.default_rng(2026)
    g_band = V04_GRAVITY_BANDS["test"][0][0]
    for k in (2, 6, 8, 10):
        found = False
        for _ in range(120):
            res = _sample_multiobj_world_v07(rng, k_bodies=k, split="test", g_band=g_band)
            if res is None:
                continue
            w, _meta = res
            if not any(isinstance(e, JointEdge) for e in w.interactions):
                continue
            s1 = encode_world_codec(w, "full_decimal_anchored", canonicalize=True)
            w1 = decode_world_codec(s1, "full_decimal_anchored", strict=True)
            s2 = encode_world_codec(w1, "full_decimal_anchored", canonicalize=True)
            assert s1 == s2
            assert len(w1.interactions) == len(w.interactions)
            found = True
            break
        assert found, f"failed to sample articulated world for K={k}"


def test_anchored_joint_rejects_out_of_range_anchor_and_preserves_legacy():
    w = _make_articulated_scene(n_distractors=2)
    s = encode_world_codec(w, "full_decimal_anchored", canonicalize=True)
    bad = s.replace("J 0 0 0 -0.0500", "J 0 9.0000 9.0000 9.0000", 1)
    with pytest.raises(ValueError, match="cannot resolve parent"):
        decode_world_codec(bad, "full_decimal_anchored", strict=True)

    # Check P0-2: coinciding/ambiguous parent anchors rejected at encode AND decode (even when strict=False!)
    w_dup = _make_articulated_scene(n_distractors=1)
    w_dup.bodies[1].nuxels[0].pos = w_dup.bodies[0].nuxels[0].pos.copy()
    with pytest.raises(ValueError, match="ambiguous spatial anchor"):
        encode_world_codec(w_dup, "full_decimal_anchored", canonicalize=True)

    # Ambiguous midpoint between two bodies 20mm apart MUST raise even with strict=False!
    ambig_txt = (
        "<W>\n"
        "F 0 0 -9.81 0.10 0.50 0\n"
        "B fixed - 0\n"
        "P 0 0 0 0 -0.0500 0 0 0 0.5000 0.5000 0.0500 0.15 0.15 50.00 0.50 5000 500.0 0 0.10 0.10\n"
        "/B\n"
        "B fixed - 0\n"
        "P 0 0 0.0200 0 -0.0500 0 0 0 0.1000 0.1000 0.0500 0.15 0.15 5.00 0.50 5000 500.0 0 0.10 0.10\n"
        "/B\n"
        "B articulated - 0\n"
        "P 0 0 0.1500 0 0.0600 0 0 0 0.0800 0.0700 0.0400 0.15 0.15 1.00 0.40 30000 50.0 0.10 0.10 0.10\n"
        "J 0 0.0100 0 -0.0500 0 0.2000 1.0 1.0\n"
        "/B\n"
        "</W>"
    )
    with pytest.raises(ValueError, match="ambiguous anchored parent"):
        decode_world_codec(ambig_txt, "full_decimal_anchored", strict=False)

    # Legacy full_decimal EJ still works identically
    s_leg = encode_world_codec(w, "full_decimal", canonicalize=True)
    assert "\nEJ " in s_leg
    assert "\nJ " not in s_leg
    w_leg = decode_world_codec(s_leg, "full_decimal", strict=True)
    assert encode_world_codec(w_leg, "full_decimal", canonicalize=True) == s_leg

    # System prompt exists for new codec
    sp = get_v07_system_prompt("full_decimal_anchored", modality="text")
    assert "FullDecimal-Anchored" in sp
