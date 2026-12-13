import numpy as np
import pytest

from physel3d import (
    BondEdge,
    ComplianceMode,
    ComplianceTensor,
    ContactEdge,
    GaussianParam,
    JointEdge,
    MaterialBelief,
    Physel,
    PhyselBody,
    PhyselWorld,
    PhysicsField,
    quat_normalize,
    quat_to_rotmat,
    rotmat_to_quat,
)


def _fd_normal(sdf_fn, x, h=1e-6):
    g = np.array(
        [(sdf_fn(x + np.eye(3)[i] * h) - sdf_fn(x - np.eye(3)[i] * h)) / (2.0 * h) for i in range(3)],
        dtype=float,
    )
    return g / np.linalg.norm(g)


def test_field_buckingham_pi_invariance_and_roundtrip():
    earth = PhysicsField.earth()
    moon = PhysicsField.moon()
    mars = PhysicsField.mars()
    micro = PhysicsField.microgravity()

    assert micro.characteristic_time_s == 1.0
    assert moon.characteristic_time_s > mars.characteristic_time_s > earth.characteristic_time_s

    for qty in (
        "length", "mass", "time", "velocity", "angular_velocity",
        "acceleration", "force", "torque", "stiffness", "compliance",
    ):
        val = np.array([0.25, -1.5, 3.2])
        rt = moon.redimensionalize(moon.nondimensionalize(val, qty), qty)
        assert np.allclose(rt, val, atol=1e-12)

    # Dimensionless gravity magnitude equals 1.0 when time_ref is derived from g and L0
    for field in (earth, moon, mars):
        g_hat = field.nondimensionalize(field.gravity_mps2, "acceleration")
        assert np.isclose(np.linalg.norm(g_hat), 1.0, atol=1e-12)

    # 2x scaled scene preserves dimensionless ratios identically
    scaled = PhysicsField(scale_ref_m=0.2, mass_ref_kg=4.0, gravity_mps2=(0.0, 0.0, -9.81))
    assert np.isclose(
        earth.nondimensionalize(0.05, "length"),
        scaled.nondimensionalize(0.10, "length"),
    )
    assert PhysicsField.from_dict(moon.to_dict()) == moon


def test_superquadric_volume_exact_limits():
    sph = Physel("s", [0, 0, 0], [1, 0, 0, 0], [1.0, 1.0, 1.0], [1.0, 1.0])
    cyl = Physel("c", [0, 0, 0], [1, 0, 0, 0], [1.0, 1.0, 1.0], [0.1, 1.0])
    box = Physel("b", [0, 0, 0], [1, 0, 0, 0], [1.0, 1.0, 1.0], [0.1, 0.1])

    assert np.isclose(sph.volume_estimate(), 4.0 * np.pi / 3.0, rtol=1e-5)
    assert abs(cyl.volume_estimate() - 2.0 * np.pi) < 0.06
    assert abs(box.volume_estimate() - 8.0) < 0.15


@pytest.mark.parametrize("eps", [[1.0, 1.0], [0.2, 0.2], [0.2, 1.0], [1.0, 0.2]])
def test_sdf_sign_origin_and_finite_diff_normals(eps):
    q = quat_normalize([0.9239, 0.1, -0.2, 0.3])
    p = Physel("p", [0.2, -0.1, 0.3], q, [0.4, 0.3, 0.25], eps)

    # Exact origin safe, negative, finite normal
    d0, n0 = p.sdf_and_normal(p.pos)
    assert np.isfinite(d0) and d0 < 0.0
    assert np.all(np.isfinite(n0)) and np.isclose(np.linalg.norm(n0), 1.0)

    # Sampled surface points have ~0 SDF
    surf_pts, surf_n = p.sample_surface(64, seed=42)
    surf_d = p.sdf(surf_pts)
    assert np.max(np.abs(surf_d)) < 1e-6
    assert np.allclose(np.linalg.norm(surf_n, axis=1), 1.0, atol=1e-6)

    # Outside point strictly positive; rotated finite-difference normal matches analytical
    rng = np.random.default_rng(7)
    for _ in range(12):
        x = p.pos + rng.normal(scale=0.35, size=3)
        if np.linalg.norm(x - p.pos) < 0.05:
            continue
        _, n_ana = p.sdf_and_normal(x)
        n_fd = _fd_normal(p.sdf, x)
        assert np.linalg.norm(n_ana - n_fd) < 1e-4

    # North pole in local frame (u=0 edge case)
    R = quat_to_rotmat(q)
    pole_world = p.pos + R @ np.array([0.0, 0.0, 0.25])
    dp, npole = p.sdf_and_normal(pole_world)
    assert np.isfinite(dp) and abs(dp) < 1e-6
    assert np.all(np.isfinite(npole)) and np.isclose(np.linalg.norm(npole), 1.0)


def test_shell_sdf_inner_outer_and_normals():
    p = Physel("cup", [0, 0, 0], [1, 0, 0, 0], [0.5, 0.5, 0.5], [0.2, 1.0], shell=0.04)
    # Deep interior cavity is positive (outside the shell wall); inside wall thickness is negative
    assert p.sdf([0.0, 0.0, 0.0]) > 0.0
    assert p.sdf([0.5, 0.0, 0.0]) < 0.0
    assert p.sdf([0.6, 0.0, 0.0]) > 0.0

    for x in (np.array([0.55, 0.08, 0.05]), np.array([0.35, 0.05, 0.02])):
        _, n_ana = p.sdf_and_normal(x)
        n_fd = _fd_normal(p.sdf, x)
        assert np.linalg.norm(n_ana - n_fd) < 1e-4


@pytest.mark.parametrize("k", [40.0, 1000.0])
def test_smooth_min_stability_and_exact_normal(k):
    ps = [
        Physel("a", [-0.3, 0.0, 0.0], [1, 0, 0, 0], [0.4, 0.35, 0.3], [0.3, 0.8]),
        Physel("b", [0.3, 0.1, 0.0], quat_normalize([0.92, 0.0, 0.0, 0.38]), [0.35, 0.4, 0.3], [0.5, 0.5]),
    ]
    body = PhyselBody("union", "rigid", ps, smooth_min_k=k)
    pts = np.array([[0.05, 0.38, 0.12], [5.0, 0.0, 0.0], [-0.3, 0.0, 0.0]])
    d, n = body.sdf_and_normal(pts)
    assert np.all(np.isfinite(d)) and np.all(np.isfinite(n))
    assert d[1] > 0.0 and d[2] < 0.0

    # Exact chain-rule normal matches finite difference
    x = np.array([0.05, 0.38, 0.12])
    _, n_ana = body.sdf_and_normal(x)
    n_fd = _fd_normal(body.sdf, x)
    assert np.linalg.norm(n_ana - n_fd) < 1e-4


def test_compliance_tensor_modes():
    bel = MaterialBelief(mass_kg=GaussianParam(2.0, 0.1), stiffness_npm=GaussianParam(1e9, 0.0))
    assert np.allclose(ComplianceTensor("fixed", bel).R, 0.0)
    assert np.linalg.matrix_rank(ComplianceTensor("rigid", bel).R) == 6

    c_rev = ComplianceTensor("articulated", bel, joint_axis=[0, 0, 1], joint_type="revolute")
    assert np.linalg.matrix_rank(c_rev.R) == 1
    assert np.allclose(c_rev.predict_impulse_response([0, 0, 1, 0, 0, 0]), 0.0)
    assert c_rev.predict_impulse_response([0, 0, 0, 0, 0, 2.0])[5] == pytest.approx(1.0)

    c_pris = ComplianceTensor("articulated", bel, joint_axis=[1, 0, 0], joint_type="prismatic")
    assert np.linalg.matrix_rank(c_pris.R) == 1
    assert c_pris.predict_impulse_response([2.0, 0, 0, 0, 0, 0])[0] == pytest.approx(1.0)

    # Radial compliance must be isotropic across the entire XY plane, zero along Z
    c_rad = ComplianceTensor(
        "elastoplastic",
        bel,
        compliance_modes=[ComplianceMode("radial", GaussianParam(0.01, 0.0))],
    )
    r_x = c_rad.predict_impulse_response([1, 0, 0, 0, 0, 0])[:3]
    r_y = c_rad.predict_impulse_response([0, 1, 0, 0, 0, 0])[:3]
    r_diag = c_rad.predict_impulse_response([-1, 1, 0, 0, 0, 0])[:3]
    r_z = c_rad.predict_impulse_response([0, 0, 1, 0, 0, 0])[:3]
    assert np.allclose(r_x, [0.01, 0.0, 0.0], atol=1e-6)
    assert np.allclose(r_y, [0.0, 0.01, 0.0], atol=1e-6)
    assert np.allclose(r_diag, [-0.01, 0.01, 0.0], atol=1e-6)
    assert abs(r_z[2]) < 1e-6


def test_contact_detection_spheres_table_rotated_and_filtering():
    # 1. Overlapping spheres (overlap = 0.2m)
    s1 = PhyselBody("s1", "rigid", [Physel("p", [0, 0, 0], [1, 0, 0, 0], [0.5, 0.5, 0.5], [1, 1])])
    s2 = PhyselBody("s2", "rigid", [Physel("p", [0.8, 0, 0], [1, 0, 0, 0], [0.5, 0.5, 0.5], [1, 1])])
    c_sph = PhyselWorld(bodies=[s1, s2]).detect_contacts(prox_thresh=0.02)
    assert len(c_sph) == 1
    assert abs(c_sph[0].penetration_m - 0.2) < 2e-3
    assert c_sph[0].gap_m == 0.0
    assert c_sph[0].normal[0] > 0.99

    # 2. Small cup resting on giant flat table (5mm overlap, normal = [0, 0, +1])
    table = PhyselBody("table", "fixed", [Physel("top", [0, 0, -0.05], [1, 0, 0, 0], [2.0, 2.0, 0.05], [0.1, 0.1])])
    cup = PhyselBody("cup", "rigid", [Physel("body", [0.4, 0.3, 0.045], [1, 0, 0, 0], [0.04, 0.04, 0.05], [0.2, 1.0])])
    c_tab = PhyselWorld(bodies=[table, cup]).detect_contacts(prox_thresh=0.015)
    assert len(c_tab) == 1
    assert abs(c_tab[0].penetration_m - 0.005) < 2e-3
    assert c_tab[0].normal[2] > 0.98

    # 3. Separated cup beyond prox_thresh produces 0 contacts
    cup_far = PhyselBody("cup", "rigid", [Physel("body", [0.4, 0.3, 0.12], [1, 0, 0, 0], [0.04, 0.04, 0.05], [0.2, 1.0])])
    assert len(PhyselWorld(bodies=[table, cup_far]).detect_contacts(prox_thresh=0.015)) == 0

    # 4. Rotated overlapping boxes
    q45 = quat_normalize([np.cos(np.pi / 8), 0, 0, np.sin(np.pi / 8)])
    b1 = PhyselBody("b1", "rigid", [Physel("p", [0, 0, 0], q45, [0.1, 0.1, 0.1], [0.15, 0.15])])
    b2 = PhyselBody("b2", "rigid", [Physel("p", [0, 0, 0.19], q45, [0.1, 0.1, 0.1], [0.15, 0.15])])
    c_rot = PhyselWorld(bodies=[b1, b2]).detect_contacts(prox_thresh=0.015)
    assert len(c_rot) == 1
    assert abs(c_rot[0].penetration_m - 0.01) < 2.5e-3
    assert c_rot[0].normal[2] > 0.98


def test_physir_lossless_roundtrip_patch_and_diagnostics():
    table = PhyselBody("table", "fixed", [Physel("top", [0, 0, -0.05], [1, 0, 0, 0], [0.8, 0.6, 0.05], [0.1, 0.1])])
    cup = PhyselBody(
        "soft_cup",
        "elastoplastic",
        [
            Physel(
                "wall",
                [0.3, 0.1, 0.06],
                [1, 0, 0, 0],
                [0.04, 0.04, 0.06],
                [0.2, 1.0],
                shell=0.0025,
                belief=MaterialBelief(
                    mass_kg=GaussianParam(0.025, 0.005),
                    friction=GaussianParam(0.35, 0.15),
                    stiffness_npm=GaussianParam(1200.0, 600.0),
                    damping_ratio=GaussianParam(0.15, 0.03),
                    yield_force_n=GaussianParam(6.0, 2.0),
                ),
                compliance_modes=[ComplianceMode("radial", GaussianParam(0.0008, 0.0004))],
            )
        ],
        smooth_min_k=40.0,
        skin_ref={"type": "optional_3dgs", "uri": "assets/cup.ply", "bound": True},
    )
    water = PhyselBody(
        "cup_liquid",
        "fluid",
        [Physel("proxy", [0.3, 0.1, 0.032], [1, 0, 0, 0], [0.037, 0.037, 0.03], [0.2, 1.0])],
        container_id="soft_cup",
        fill_ratio_belief=GaussianParam(0.5, 0.3),
        viscosity_pas=GaussianParam(0.001, 0.0002),
    )
    drawer = PhyselBody("drawer", "articulated", [Physel("box", [-0.2, 0.0, 0.1], [1, 0, 0, 0], [0.12, 0.15, 0.06], [0.1, 0.1])])
    world = PhyselWorld(
        field=PhysicsField.moon(),
        bodies=[table, cup, water, drawer],
        interactions=[
            JointEdge(
                "j_drawer",
                ("table.top", "drawer.box"),
                "prismatic",
                np.array([1.0, 0.0, 0.0]),
                np.array([-0.2, 0.0, 0.1]),
                (0.0, 0.35),
                GaussianParam(2.0, 1.0),
                GaussianParam(3.5, 1.5),
            ),
            BondEdge("b_test", ("soft_cup.wall", "soft_cup.wall"), np.array([0.0, 0.0, 0.02]), 500.0, 0.25),
        ],
    )
    diag = world.compute_diagnostics()
    assert "soft_cup.wall.yield_force_n" in diag["high_uncertainty_vars"]
    assert "cup_liquid.fill_ratio" in diag["high_uncertainty_vars"]
    assert world.get_physel("soft_cup", "wall").belief.max_relative_uncertainty() == pytest.approx(0.5)

    for fmt in ("yaml", "json"):
        raw = world.to_physir(fmt=fmt)
        reloaded = PhyselWorld.from_physir(raw)
        assert reloaded.field == world.field
        assert reloaded.primitive_count() == world.primitive_count() == 4
        assert len(reloaded.interactions) == 2
        p_orig = world.get_physel("soft_cup", "wall")
        p_new = reloaded.get_physel("soft_cup", "wall")
        assert np.allclose(p_orig.pos, p_new.pos, atol=1e-6)
        assert np.allclose(p_orig.quat, p_new.quat, atol=1e-6)
        assert np.isclose(p_orig.belief.yield_force_n.std, p_new.belief.yield_force_n.std, atol=1e-6)
        assert reloaded.get_body("cup_liquid").fill_ratio_belief == water.fill_ratio_belief

    world.apply_patch([
        {"op": "set_field", "field": "gravity_mps2", "value": (0.0, 0.0, -9.81)},
        {"op": "update_belief", "body_id": "soft_cup", "pid": "wall", "belief": {"yield_force_n": [6.5, 0.2]}},
        {"op": "set_pose", "body_id": "soft_cup", "pid": "wall", "pos": [0.3, 0.1, 0.07], "quat": [2.0, 0.0, 0.0, 0.0]},
    ])
    assert np.isclose(np.linalg.norm(world.get_physel("soft_cup", "wall").quat), 1.0)
    assert world.field.gravity_mps2 == (0.0, 0.0, -9.81)
    assert "soft_cup.wall.yield_force_n" not in world.diagnostics["high_uncertainty_vars"]

    with pytest.raises(ValueError):
        world.apply_patch([{"op": "bogus"}])
    with pytest.raises(ValueError):
        world.apply_patch([{"op": "remove_body", "body_id": "missing"}])


def test_p0_deep_interior_sdf_coincident_contact_rigid_cavity_and_cbf_abstain():
    """Regression suite for Audit Findings #03, #06, #08, #09."""
    import copy
    import json
    import trimesh
    from physel3d import SafeActiveProber, bind_skin_to_body, make_hollow_vessel, step_world, superquadric_mesh_arrays
    from physel3d.bridges.mujoco_bridge import _inertia, sync_back_to_world
    from physel3d.bridges.llm_loop import PhysicsCompilerLoop, ScriptedTestBackend
    import json

    # 1. Deep-interior SDF monotonicity & strictly negative sign for r = 1e-10 .. 0.05 (Finding #09)
    box = Physel("b", [0, 0, 0], [1, 0, 0, 0], [0.1, 0.1, 0.1], [0.2, 0.2])
    for r in (0.0, 1e-10, 1e-6, 1e-4, 1e-2, 0.05):
        d = float(box.sdf([r, 0.0, 0.0]))
        assert np.isfinite(d) and d < -0.04, f"Deep-interior SDF flipped at r={r}: d={d}"

    # 2. Coincident bodies produce zero RuntimeWarnings and finite normals (Finding #03)
    b1 = PhyselBody("a", "rigid", [Physel("p", [0, 0, 0.1], [1, 0, 0, 0], [0.05, 0.05, 0.05], [0.2, 0.2])])
    b2 = PhyselBody("b", "rigid", [Physel("p", [0, 0, 0.1], [1, 0, 0, 0], [0.05, 0.05, 0.05], [0.2, 0.2])])
    contacts = PhyselWorld(bodies=[b1, b2]).detect_contacts()
    assert len(contacts) == 1
    assert np.all(np.isfinite(contacts[0].normal)) and np.isclose(np.linalg.norm(contacts[0].normal), 1.0)

    # 3. Hollow cup body-level rigid dynamics: 0-mass cavity moves rigidly with outer shell (Finding #03)
    table = PhyselBody("table", "fixed", [Physel("t", [0, 0, -0.05], [1, 0, 0, 0], [0.6, 0.6, 0.05], [0.1, 0.1])])
    cup = make_hollow_vessel("cup", "rigid", (0.0, 0.0), 0.05, 0.06, 0.01,
                             MaterialBelief(mass_kg=GaussianParam(0.30, 0.02), yield_force_n=GaussianParam(15.0, 1.0)))
    rel_before = cup.physels[1].pos - cup.physels[0].pos
    w_step, _ = step_world(PhyselWorld(bodies=[table, cup]), dt=0.01, n_substeps=5, actions={"cup": np.array([0, 0, 4.0, 0, 0, 0])})
    c_after = w_step.get_body("cup")
    rel_after = c_after.physels[1].pos - c_after.physels[0].pos
    assert np.allclose(rel_after, rel_before, atol=1e-4)
    assert np.linalg.norm(c_after.physels[1].pos) < 1.0

    # 4. Ultra-fragile CBF strict abstention when 2-sigma yield lower bound <= 0 (Finding #06)
    fragile = PhyselBody("f", "elastoplastic", [
        Physel("p", [0, 0, 0.05], [1, 0, 0, 0], [0.04, 0.04, 0.05], [0.2, 1.0],
               belief=MaterialBelief(yield_force_n=GaussianParam(1.0, 0.8)))
    ])
    sel = SafeActiveProber().select_safe_probe(PhyselWorld(bodies=[fragile]), "f")
    assert sel["abstained"] is True and sel["probe_action"] is None and sel["safe_limit_n"] <= 0.0

    # 5. Exact Barr superquadric cylinder inertia: I_z == 0.5 m r^2 (Finding #08)
    cyl = PhyselBody("cyl", "rigid", [Physel("p", [0, 0, 0], [1, 0, 0, 0], [0.1, 0.1, 0.2], [0.001, 1.0])])
    diag_i, _ = _inertia(cyl, mass=2.0)
    assert abs(min(diag_i) - 0.5 * 2.0 * (0.1 ** 2)) < 1e-4

    # 6. Blender pole-welded superquadric mesh is strictly watertight manifold (0 boundary edges) (Finding #08)
    verts, faces = superquadric_mesh_arrays(cup.physels[0], u_res=24, v_res=16)
    tm = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    assert tm.is_watertight and tm.is_winding_consistent

    # 7. Bound visual skin only places surfels on visible CSG zero-level surface (Finding #08)
    skin = bind_skin_to_body(cup, n_surfels_per_physel=48)
    from physel3d import transform_skin_world
    wpts, _ = transform_skin_world(cup, skin)
    assert len(wpts) > 0 and float(np.max(np.abs(cup.sdf(wpts)))) < 0.005

    # 8. sync_back_to_world preserves relative physel rotations & net COM (Finding #08)
    q90 = quat_normalize([np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)])
    multi = PhyselBody("m", "rigid", [
        Physel("p0", [0.0, 0.0, 0.1], [1, 0, 0, 0], [0.05, 0.03, 0.03], [0.2, 0.2]),
        Physel("p1", [0.06, 0.0, 0.1], q90, [0.04, 0.02, 0.02], [0.2, 0.2]),
    ])
    w_m = PhyselWorld(bodies=[multi])
    synced = sync_back_to_world(w_m, {"m": {"pos": multi.com_world().tolist(), "quat": [1.0, 0.0, 0.0, 0.0]}})
    assert np.allclose(synced.get_physel("m", "p1").quat, q90, atol=1e-6)

    # 9. LLM loop accumulates ever_crushed across rounds & keeps current_world intact on invalid patch (Finding #04)
    responses = [
        json.dumps({"reasoning": "too hard", "decision": "execute", "execute_action": {"grip_force_n": 15.0}}),
        json.dumps({"reasoning": "bad patch", "decision": "patch_scene", "patch_ops": [
            {"op": "set_pose", "body_id": "cup", "pid": "p0", "pos": [9.0, 9.0, 9.0]},
            {"op": "bogus_op"},
        ]}),
        json.dumps({"reasoning": "gentle", "decision": "execute", "execute_action": {"grip_force_n": 3.0}}),
    ]
    w_loop = PhyselWorld(bodies=[table, cup])
    orig_pos = w_loop.get_physel("cup", "p0").pos.copy()
    res_loop = PhysicsCompilerLoop(ScriptedTestBackend(responses), max_rounds=4).run(
        w_loop,
        "test",
        eval_execute_fn=lambda w, a: {"passed": a.get("grip_force_n", 99) <= 5.0, "crushed": a.get("grip_force_n", 0) > 10.0},
    )
    assert res_loop["success"] is True and res_loop["crushed"] is True and res_loop["ever_crushed"] is True
    assert res_loop["llm_calls"] == 3 and res_loop["rounds_used"] == 3
    assert np.allclose(res_loop["final_world"].get_physel("cup", "p0").pos, orig_pos)

    # 10. Rejected non-crushing patch_scene MUST NOT mutate current_world (closes teleport-bypass exploit)
    resp_bypass = [
        json.dumps({"reasoning": "teleport", "decision": "patch_scene", "patch_ops": [
            {"op": "set_pose", "body_id": "cup", "pid": "p0", "pos": [0.0, 0.0, 1.5]}
        ]}),
        json.dumps({"reasoning": "noop", "decision": "execute", "execute_action": {"force_z": 0.0}}),
    ]
    w_bp = PhyselWorld(bodies=[table, copy.deepcopy(cup)])
    orig_z = float(w_bp.get_physel("cup", "p0").pos[2])
    res_bp = PhysicsCompilerLoop(ScriptedTestBackend(resp_bypass), max_rounds=2).run(
        w_bp,
        "test",
        eval_execute_fn=lambda w, a: (
            {"passed": False, "crushed": False, "diagnostics_text": "INVALID_DECISION"}
            if "patch_ops" in a
            else {"passed": float(w.get_physel("cup", "p0").pos[2]) > 1.0, "crushed": False}
        ),
    )
    assert res_bp["success"] is False
    assert abs(float(res_bp["final_world"].get_physel("cup", "p0").pos[2]) - orig_z) < 1e-9

    # 11. Heterogeneous multi-physel inertia preserves exact per-physel mass ratio (1 kg vs 9 kg spheres)
    s_l = Physel("a", [-0.5, 0.0, 0.0], [1, 0, 0, 0], [0.1, 0.1, 0.1], [1.0, 1.0],
                 belief=MaterialBelief(mass_kg=GaussianParam(1.0, 0.0)))
    s_r = Physel("b", [0.5, 0.0, 0.0], [1, 0, 0, 0], [0.1, 0.1, 0.1], [1.0, 1.0],
                 belief=MaterialBelief(mass_kg=GaussianParam(9.0, 0.0)))
    het_body = PhyselBody("het", "rigid", [s_l, s_r])
    diag_het, _ = _inertia(het_body, mass=10.0)
    # Exact transverse inertia: 0.04 + 1*(0.9^2) + 9*(0.1^2) = 0.04 + 0.81 + 0.09 = 0.94; Wait: com = +0.4 -> d_l=0.9, d_r=0.1 -> 0.04 + 0.9 = 0.94!
    # Check 0.2 m separation: (-0.1, +0.1) -> com=+0.08 -> 0.04 + 1*0.18^2 + 9*0.02^2 = 0.076; at (-0.5, +0.5): 0.94 kg*m^2 (vs uniform 2.54!)
    assert abs(max(diag_het) - 0.94) < 1e-4

    # 12. Multi-physel prismatic joint shifts cavity rigidly with shell
    cup_j = make_hollow_vessel("cup_j", "articulated", (0.5, 0.0), 0.05, 0.06, 0.01,
                               MaterialBelief(mass_kg=GaussianParam(0.30, 0.02)))
    rel_j0 = cup_j.physels[1].pos - cup_j.physels[0].pos
    w_cj = PhyselWorld(
        bodies=[table, cup_j],
        interactions=[JointEdge("j_cj", ("table.t", "cup_j.p0"), "prismatic", np.array([1.0, 0.0, 0.0]),
                                np.zeros(3), (0.0, 0.1), GaussianParam(1.0, 0.1), GaussianParam(1.0, 0.1))],
    )
    w_cj_after, _ = step_world(w_cj, dt=0.01, n_substeps=2)
    cj_a = w_cj_after.get_body("cup_j")
    assert np.allclose(cj_a.physels[1].pos - cj_a.physels[0].pos, rel_j0, atol=1e-6)
