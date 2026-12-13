"""Unit tests for Physel-3D v0.2: CSG LOD cavities, canonicalization, tokenizer, auto-fit, and factory."""

import copy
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
    canonicalize_physel,
    canonicalize_world,
    compile_to_mujoco_xml,
    fit_physel_body_adaptive,
    generate_verified_corpus,
    make_hollow_vessel,
    quat_normalize,
    randomize_world_symmetries,
    render_with_bpy,
)


def test_csg_cavity_sdf_finite_diff_gradient_and_mass_exclusion():
    cup = make_hollow_vessel(
        "mug",
        "elastoplastic",
        (0.0, 0.0),
        outer_r=0.05,
        half_h=0.06,
        wall=0.01,
        belief=MaterialBelief(mass_kg=GaussianParam(0.30, 0.05), yield_force_n=GaussianParam(8.0, 1.0)),
    )
    # Cavity has 0 mass and does not inflate total mass or shift COM
    assert cup.total_mass_belief().mean == pytest.approx(0.30, abs=1e-9)
    assert cup.net_volume_estimate() < cup.physels[0].volume_estimate()

    # Center of hollow interior is OUTSIDE the solid (d > 0), while wall ring is INSIDE (d < 0)
    assert float(cup.sdf(np.array([0.0, 0.0, 0.07]))) > 0.005
    assert float(cup.sdf(np.array([0.045, 0.0, 0.06]))) < -0.001
    # Level-0 coarse query treats it as a closed envelope (interior center < 0)
    assert float(cup.sdf(np.array([0.0, 0.0, 0.07]), max_level=0)) < -0.01

    # Finite-difference check on analytical normal along inner cavity wall & outer rim
    test_pts = np.array([
        [0.039, 0.0, 0.075],   # inner cavity wall
        [0.051, 0.0, 0.060],   # outer wall
        [0.0, 0.0, 0.015],     # bottom cavity floor
    ])
    _, normals = cup.sdf_and_normal(test_pts)
    eps = 1e-5
    for pt, n_ana in zip(test_pts, normals):
        grad_fd = np.zeros(3)
        for ax in range(3):
            dp = np.zeros(3)
            dp[ax] = eps
            grad_fd[ax] = (float(cup.sdf(pt + dp)) - float(cup.sdf(pt - dp))) / (2.0 * eps)
        n_fd = grad_fd / np.linalg.norm(grad_fd)
        assert float(np.dot(n_ana, n_fd)) > 0.99

    # Malformed parent_pid rejected on construction
    with pytest.raises(ValueError, match="unknown parent_pid"):
        PhyselBody("bad", "rigid", [Physel("p0", [0, 0, 0], [1, 0, 0, 0], [0.1]*3, [0.2, 0.2], parent_pid="ghost")])


def test_canonicalization_uniqueness_symmetry_invariance_and_cycle_safety():
    table = PhyselBody("table", "fixed", [Physel("top", [0, 0, -0.05], [1, 0, 0, 0], [0.7, 0.6, 0.05], [0.15, 0.15])])
    cup = make_hollow_vessel("cup", "elastoplastic", (0.20, 0.05), 0.045, 0.06, 0.01,
                             MaterialBelief(mass_kg=GaussianParam(0.25, 0.05)))
    box = PhyselBody("box", "rigid", [Physel("b", [-0.18, 0.04, 0.051], quat_normalize([0.92, 0.1, -0.2, 0.3]),
                                             [0.07, 0.05, 0.04], [0.2, 0.2],
                                             belief=MaterialBelief(mass_kg=GaussianParam(0.50, 0.05)))])
    drw = PhyselBody("drawer", "articulated", [Physel("d", [0.0, -0.25, 0.08], [1, 0, 0, 0], [0.12, 0.08, 0.04], [0.15, 0.15])])
    world = PhyselWorld(
        field=PhysicsField.moon(),
        bodies=[table, cup, box, drw],
        interactions=[JointEdge("j1", ("table.top", "drawer.d"), "prismatic", np.array([1, 0, 0]),
                                np.zeros(3), (0.0, 0.30), GaussianParam(2.0, 0.2), GaussianParam(2.0, 0.2))],
    )

    ref_canon = canonicalize_world(world, rename_bodies=True, rename_physels=True)
    tok = PhyselTokenizer(n_bins=256)
    ref_str = tok.encode_to_str(ref_canon, canonicalize=False)

    rng = np.random.default_rng(7)
    probe_pts = rng.uniform(-0.35, 0.35, size=(120, 3))
    for _ in range(25):
        perturbed = randomize_world_symmetries(world, rng)
        c = canonicalize_world(perturbed, rename_bodies=True, rename_physels=True)
        assert tok.encode_to_str(c, canonicalize=False) == ref_str
        # Verify exact SDF invariance for every body
        for b_ref, b_c in zip(ref_canon.bodies, c.bodies):
            assert np.max(np.abs(b_ref.sdf(probe_pts) - b_c.sdf(probe_pts))) < 1e-8

    # Cyclic support-like overlapping bodies must still canonicalize cleanly without hanging
    ov1 = PhyselBody("a", "rigid", [Physel("p", [0, 0, 0.05], [1, 0, 0, 0], [0.06, 0.06, 0.05], [0.2, 0.2])])
    ov2 = PhyselBody("b", "rigid", [Physel("p", [0.01, 0, 0.051], [1, 0, 0, 0], [0.06, 0.06, 0.05], [0.2, 0.2])])
    w_cyc = PhyselWorld(bodies=[ov1, ov2])
    c_cyc1 = canonicalize_world(w_cyc, rename_bodies=True)
    c_cyc2 = canonicalize_world(PhyselWorld(bodies=[ov2, ov1]), rename_bodies=True)
    assert tok.encode_to_str(c_cyc1, canonicalize=False) == tok.encode_to_str(c_cyc2, canonicalize=False)


    # Verify strict non-symmetric near-threshold superquadric preserves exact SDF (< 1e-9 m)
    near_sym = Physel("ns", [0.1, -0.05, 0.08], quat_normalize([0.8, 0.2, -0.3, 0.5]), [0.050, 0.0515, 0.06], [0.20, 0.23])
    c_ns = canonicalize_physel(near_sym)
    assert np.max(np.abs(near_sym.sdf(probe_pts) - c_ns.sdf(probe_pts))) < 1e-9


def test_tokenizer_smallest3_qw_zero_and_strict_bounds():
    # Extreme 180-degree rotation where qw == 0 (fragile under naive 3-component sqrt!)
    q_180 = np.array([0.0, 0.0, 1.0, 0.0])
    # Multi-level tree with non-p0 parent_pid to verify explicit parent_code round-trip
    p_root0 = Physel("p0", [0.15, -0.10, 0.08], q_180, [0.08, 0.05, 0.04], [0.2, 0.2],
                     belief=MaterialBelief(mass_kg=GaussianParam(0.45, 0.12),
                                           friction=GaussianParam(0.32, 0.08),
                                           stiffness_npm=GaussianParam(2400.0, 300.0),
                                           yield_force_n=GaussianParam(15.0, 1.5)),
                     sign=1, level=0, parent_pid=None)
    p_root1 = Physel("p1", [0.15, -0.02, 0.08], [1, 0, 0, 0], [0.04, 0.04, 0.03], [0.2, 0.2],
                     sign=1, level=0, parent_pid=None)
    p_cav = Physel("p2", [0.15, -0.02, 0.09], [1, 0, 0, 0], [0.025, 0.025, 0.02], [0.2, 0.2],
                   sign=-1, level=1, parent_pid="p1")
    box = PhyselBody("b", "rigid", [p_root0, p_root1, p_cav])
    w = PhyselWorld(field=PhysicsField.mars(), bodies=[box])

    tok10 = PhyselTokenizer(n_bins=1024, strict_bounds=True)
    ids = tok10.encode(w)
    dec = tok10.decode(ids)
    assert abs(dec.field.gravity_mps2[2] - (-3.72)) < 0.05
    # Verify non-p0 parent_pid preserved cleanly
    cav_dec = [p for p in dec.bodies[0].physels if p.sign < 0][0]
    assert cav_dec.parent_pid == "p1"
    p_orig = canonicalize_physel(p_root0)
    p_dec = dec.bodies[0].physels[0]
    assert np.linalg.norm(p_orig.pos - p_dec.pos) < 0.003
    assert abs(p_orig.belief.mass_kg.mean - p_dec.belief.mass_kg.mean) / p_orig.belief.mass_kg.mean < 0.02
    # Hallucinated out-of-ball smallest-3 triple (a=b=c=0.707 -> r^2=1.5 > 1) safely projects to valid unit quat
    q_hall = tok10._decode_quat_s3(0, (0.707, 0.707, 0.707))
    assert np.isclose(np.linalg.norm(q_hall), 1.0) and q_hall[0] >= 0.49
    # String grammar 1-to-1 round trip (strict rejects extra prose; strict=False extracts from prose)
    s = tok10.encode_to_str(w)
    dec_s = tok10.decode_from_str(s, strict=True)
    assert tok10.encode(dec_s, canonicalize=False) == tok10.encode(dec, canonicalize=False)
    dec_prose = tok10.decode_from_str("prefix\n" + s + "\nsuffix", strict=False)
    assert tok10.encode(dec_prose, canonicalize=False) == tok10.encode(dec, canonicalize=False)
    with pytest.raises(ValueError, match="extra text"):
        tok10.decode_from_str("prefix\n" + s + "\nsuffix", strict=True)

    # Low out-of-range yield_force (0.01 N < 0.1 N) raises under strict_bounds=True (not silently pre-clamped!)
    tiny_y = PhyselBody("ty", "rigid", [
        Physel("p0", [0, 0, 0.05], [1, 0, 0, 0], [0.05]*3, [0.2, 0.2],
               belief=MaterialBelief(yield_force_n=GaussianParam(0.01, 0.0)))
    ])
    with pytest.raises(ValueError, match="out of range"):
        tok10.encode(PhyselWorld(bodies=[tiny_y]))

    # Axisymmetric spheroid (0.1, 0.1, 0.06) yaw invariance & stiffness-only tie-break in canonicalizer
    q_y1 = quat_normalize([np.cos(0.3), 0, 0, np.sin(0.3)])
    q_y2 = quat_normalize([np.cos(1.1), 0, 0, np.sin(1.1)])
    sp1 = canonicalize_physel(Physel("s", [0, 0, 0], q_y1, [0.1, 0.1, 0.06], [1.0, 1.0]))
    sp2 = canonicalize_physel(Physel("s", [0, 0, 0], q_y2, [0.1, 0.1, 0.06], [1.0, 1.0]))
    assert np.allclose(sp1.quat, sp2.quat, atol=1e-6)
    b_k1 = PhyselBody("k1", "rigid", [Physel("p", [0, 0, 0.05], [1, 0, 0, 0], [0.05]*3, [0.2, 0.2],
                                             belief=MaterialBelief(stiffness_npm=GaussianParam(500.0, 10.0)))])
    b_k2 = PhyselBody("k2", "rigid", [Physel("p", [0, 0, 0.05], [1, 0, 0, 0], [0.05]*3, [0.2, 0.2],
                                             belief=MaterialBelief(stiffness_npm=GaussianParam(5000.0, 10.0)))])
    assert tok10.encode_to_str(PhyselWorld(bodies=[b_k1, b_k2])) == tok10.encode_to_str(PhyselWorld(bodies=[b_k2, b_k1]))

    # Overflow raises when strict_bounds=True
    huge = PhyselBody("h", "rigid", [Physel("p0", [99.0, 0.0, 0.0], [1, 0, 0, 0], [0.05]*3, [0.2, 0.2])])
    with pytest.raises(ValueError, match="out of range"):
        tok10.encode(PhyselWorld(bodies=[huge]))

    # Regression checks for Audit Findings #02, #10, #11:
    # 1. Exact-zero symmetric quantization (zero lateral gravity drift!) & zero clipping on cavities
    tok256 = PhyselTokenizer(n_bins=256, strict_bounds=True)
    cup = make_hollow_vessel("cup", "elastoplastic", (0.0, 0.0), 0.05, 0.06, 0.01,
                             MaterialBelief(mass_kg=GaussianParam(0.25, 0.02)))
    j_world = PhyselWorld(
        field=PhysicsField.earth(),
        bodies=[
            PhyselBody("table", "fixed", [Physel("p0", [0, 0, -0.05], [1, 0, 0, 0], [0.6, 0.6, 0.05], [0.12, 0.12])]),
            cup,
            PhyselBody("drawer", "articulated", [Physel("p0", [0, 0.2, 0.1], [1, 0, 0, 0], [0.1, 0.08, 0.05], [0.15, 0.15])]),
        ],
        interactions=[
            JointEdge(
                eid="j0", pair=("table.p0", "drawer.p0"), joint_type="prismatic",
                axis=np.array([1.0, 0.0, 0.0]), anchor=np.zeros(3), limits=(0.0, 0.30),
                damping_belief=GaussianParam(1.2, 0.1), static_friction_belief=GaussianParam(3.8, 0.2),
            )
        ],
    )
    ids256 = tok256.encode(j_world)
    assert tok256.last_encode_stats["clipped_count"] == 0
    dec256 = tok256.decode(ids256, strict=True)
    assert dec256.field.gravity_mps2[0] == 0.0 and dec256.field.gravity_mps2[1] == 0.0
    # Cavity decodes strictly to 0 kg mass
    cav_p = [p for b in dec256.bodies for p in b.physels if p.sign < 0][0]
    assert cav_p.belief.mass_kg.mean == 0.0
    # JointEdge damping (1.2) vs static_friction (3.8) NOT swapped!
    je = dec256.interactions[0]
    assert abs(je.damping_belief.mean - 1.2) < 0.15 and abs(je.static_friction_belief.mean - 3.8) < 0.25

    # 2. Smallest-3 tie-break deterministic under 1-ULP perturbation on 90-degree rotation
    q_a = np.array([np.cos(np.pi / 4), 0.0, np.sin(np.pi / 4), 0.0])
    q_b = q_a + np.array([-1e-15, 0.0, 1e-15, 0.0])
    assert tok256._encode_quat_s3(q_a)[0] == tok256._encode_quat_s3(q_b)[0] == 0
    # Smallest-3 decode enforces q_max >= max(|a|, |b|, |c|) even for (0.707, 0.4, 0.0)
    q_dom = tok256._decode_quat_s3(0, (0.7071, 0.4, 0.0))
    assert q_dom[0] >= max(abs(q_dom[1]), abs(q_dom[2]), abs(q_dom[3])) - 1e-9

    # 3. Strict parser rejects missing /B delimiter
    bad_str = tok256.encode_to_str(j_world).replace("\n/B\n", "\n", 1)
    with pytest.raises(ValueError, match="missing closing"):
        tok256.decode_from_str(bad_str, strict=True)


def test_adaptive_auto_lod_hollow_cup_and_l_bracket():
    # 1. Hollow cup: adaptive fitter discovers CSG cavity (sign == -1) automatically
    gt_cup = make_hollow_vessel("gt_cup", "elastoplastic", (0.0, 0.0), 0.05, 0.06, 0.01,
                                MaterialBelief(mass_kg=GaussianParam(0.25, 0.02)))
    pts_out, _ = gt_cup.physels[0].sample_surface(180, seed=1)
    pts_in, _ = gt_cup.physels[1].sample_surface(120, seed=2)
    # Keep true outer & inner cavity points lying cleanly on the zero-level CSG surface
    all_pts = np.vstack([pts_out, pts_in])
    d_all, n_all = gt_cup.sdf_and_normal(all_pts)
    surf_mask = np.abs(d_all) < 0.001
    surf_pts, surf_norms = all_pts[surf_mask], n_all[surf_mask]

    res_cup = fit_physel_body_adaptive(
        surf_pts, body_id="auto_cup", surface_normals=surf_norms,
        max_physels=3, rmse_tol=0.005, n_iters=60, backend="numpy", allow_cavities=True,
    )
    assert any(p.sign < 0 for p in res_cup.body.physels)
    assert float(res_cup.body.sdf(np.array([0.0, 0.0, 0.075]))) > 0.0
    # Verify cavity breaches outer rim (open through-rim cup, NOT a sealed internal air bubble!)
    p_out = [p for p in res_cup.body.physels if p.sign >= 0][0]
    assert float(res_cup.body.sdf(np.array([0.0, 0.0, p_out.pos[2] + p_out.size[2]]))) > 0.0
    # Verify max_physels=1 is strictly respected (Finding #07)
    res_one = fit_physel_body_adaptive(
        surf_pts, body_id="one_only", surface_normals=surf_norms,
        max_physels=1, rmse_tol=0.001, n_iters=20, backend="numpy", allow_cavities=True,
    )
    assert len(res_one.body.physels) == 1

    # 2. Non-convex L-bracket: adaptive fitter automatically splits from 1 -> 2 positive physels
    l_gt = PhyselBody("l_gt", "rigid", [
        Physel("v", [-0.08, 0.0, 0.12], [1, 0, 0, 0], [0.05, 0.06, 0.12], [0.2, 0.2]),
        Physel("h", [0.04, 0.0, 0.04], [1, 0, 0, 0], [0.12, 0.06, 0.04], [0.2, 0.2]),
    ])
    p0, _ = l_gt.physels[0].sample_surface(120, seed=3)
    p1, _ = l_gt.physels[1].sample_surface(120, seed=4)
    raw = np.vstack([p0, p1])
    dl, nl = l_gt.sdf_and_normal(raw)
    mask = np.abs(dl) < 0.01
    res_l = fit_physel_body_adaptive(
        raw[mask], body_id="auto_l", surface_normals=nl[mask],
        max_physels=3, rmse_tol=0.008, n_iters=45, backend="numpy", allow_cavities=True,
    )
    assert len(res_l.body.physels) >= 2
    assert not any(p.sign < 0 for p in res_l.body.physels)
    assert res_l.surface_rmse < 0.015


def test_factory_corpus_disjoint_splits_and_bridges(tmp_path):
    from physel3d import compile_to_blender_script
    import ast

    train, st_tr = generate_verified_corpus(18, split="train", seed=10, verify_with_mujoco=False)
    train_hashes = {r["hash"] for r in train}
    test, st_te = generate_verified_corpus(12, split="test", seed=999, verify_with_mujoco=False, exclude_hashes=train_hashes)
    assert st_tr["generated"] == 18 and st_te["generated"] == 12
    assert train_hashes.isdisjoint({r["hash"] for r in test})
    # Verify strictly disjoint train/test bands across ALL 4 physical properties & neutral prompts (Finding #02)
    for key in ("mass", "friction", "stiffness", "yield_f"):
        train_vals = {obj[key] for r in train for obj in r["meta"]["objects"]}
        test_vals = {obj[key] for r in test for obj in r["meta"]["objects"]}
        assert train_vals.isdisjoint(test_vals), f"Train/test overlap on {key}: {train_vals & test_vals}"
    for r in train + test:
        assert "canonical" not in r["prompt"].lower()

    # Verify rotated articulated drawer slides along world +X identically after body-local axis transform (Finding #02)
    q90z = quat_normalize([np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)])
    drw_rot = PhyselBody("drawer", "articulated", [
        Physel("p0", [0.0, 0.0, 0.12], q90z, [0.08, 0.10, 0.05], [0.15, 0.15],
               belief=MaterialBelief(mass_kg=GaussianParam(0.5, 0.05), yield_force_n=GaussianParam(20.0, 1.0)))
    ])
    w_drw = PhyselWorld(
        bodies=[PhyselBody("table", "fixed", [Physel("p0", [0, 0, -0.05], [1, 0, 0, 0], [0.6, 0.6, 0.05], [0.12, 0.12])]), drw_rot],
        interactions=[JointEdge(
            eid="j_drw", pair=("table.p0", "drawer.p0"), joint_type="prismatic",
            axis=np.array([1.0, 0.0, 0.0]), anchor=np.zeros(3), limits=(0.0, 0.30),
            damping_belief=GaussianParam(1.0, 0.1), static_friction_belief=GaussianParam(1.5, 0.1),
        )],
    )
    xml_drw = compile_to_mujoco_xml(w_drw)
    # R_body is +90 deg around Z, so world +X maps to body-local -Y ([0, -1, 0])!
    assert 'axis="0 -1 0"' in xml_drw or 'axis="2.22044605e-16 -1 0"' in xml_drw or "-1 0" in xml_drw

    # Verify hollow vessel compiles cleanly to MuJoCo XML without emitting negative-cavity collision geom
    cup = make_hollow_vessel("cup", "elastoplastic", (0.0, 0.0), 0.05, 0.06, 0.01,
                             MaterialBelief(mass_kg=GaussianParam(0.28, 0.02), yield_force_n=GaussianParam(10.0, 1.0)))
    table = PhyselBody("table", "fixed", [Physel("p0", [0, 0, -0.05], [1, 0, 0, 0], [0.6, 0.6, 0.05], [0.12, 0.12])])
    w = PhyselWorld(bodies=[table, cup])
    xml = compile_to_mujoco_xml(w)
    assert "cup_p0" in xml and "cup_p1" not in xml
    # Standalone Blender script now applies EXACT Boolean Difference for cavities
    script = compile_to_blender_script(w)
    ast.parse(script)
    assert "BOOLEAN" in script and "DIFFERENCE" in script

    try:
        import mujoco  # noqa: F401
        roll = MuJoCoVerifier().verify_rollout(w, duration_s=0.25)
        assert roll["passed"] is True
    except ImportError:
        with pytest.raises(ImportError, match="verify_with_mujoco=True"):
            generate_verified_corpus(1, split="train", seed=0, verify_with_mujoco=True)

    try:
        import bpy  # noqa: F401
        out = render_with_bpy(w, str(tmp_path / "hollow_cup.png"), samples=8, resolution=(160, 120))
        assert out["mesh_count"] == 2 and out["mean_intensity"] > 3.0
    except ImportError:
        pass
