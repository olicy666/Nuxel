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
