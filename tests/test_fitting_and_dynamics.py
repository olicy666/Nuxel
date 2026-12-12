import numpy as np
import pytest

from physel3d import (
    ComplianceMode,
    FitConfig,
    GaussianParam,
    HierarchicalBayesianCalibrator,
    JointEdge,
    MaterialBelief,
    Physel,
    PhyselBody,
    PhyselWorld,
    PhysicsField,
    SafeActiveProber,
    fit_physel_body,
    quat_normalize,
    sample_free_space_along_rays,
    step_world,
)


def _make_camera_origins():
    return np.array([
        [1.2, 0.0, 0.8],
        [-1.2, 0.0, 0.8],
        [0.0, 1.2, 0.8],
        [0.0, -1.2, 0.8],
    ])


def _visible_camera_per_point(points, normals):
    cams = _make_camera_origins()
    # Select a camera strictly in front of each surface point's outward normal (valid visibility ray)
    dirs = cams[None, :, :] - points[:, None, :]
    dots = np.sum(dirs * normals[:, None, :], axis=-1)
    best_cam = np.argmax(dots, axis=1)
    return cams[best_cam]


def test_numpy_fit_solid_rounded_box_anti_floater():
    q = quat_normalize([0.9659, 0.0, 0.0, 0.2588])
    gt = Physel("gt", [0.1, -0.05, 0.2], q, [0.22, 0.14, 0.10], [0.25, 0.25])
    points, normals = gt.sample_surface(160, seed=4)
    cam_per_pt = _visible_camera_per_point(points, normals)
    free = sample_free_space_along_rays(cam_per_pt, points, n_per_ray=2, margin=0.02, seed=1)
    assert np.mean(gt.sdf(free) < -1e-4) == 0.0  # ground truth obeys visibility rays

    belief = MaterialBelief(mass_kg=GaussianParam(0.4, 0.2))
    res = fit_physel_body(
        points,
        body_id="box",
        surface_normals=normals,
        free_space_points=free,
        config=FitConfig(n_physels=1, n_iters=60, seed=0),
        backend="numpy",
        initial_belief=belief,
    )
    assert res.backend == "numpy"
    assert res.surface_rmse < 0.015
    assert res.normal_error_deg < 12.0
    assert res.free_space_violation_rate < 0.02
    assert res.body.physels[0].belief.mass_kg.mean == pytest.approx(0.4)


def test_torch_fit_solid_and_normals():
    pytest.importorskip("torch")
    gt = Physel("gt", [0.0, 0.0, 0.15], [1, 0, 0, 0], [0.18, 0.12, 0.10], [0.3, 0.8])
    points, normals = gt.sample_surface(200, seed=11)
    cam_per_pt = _visible_camera_per_point(points, normals)
    free = sample_free_space_along_rays(cam_per_pt, points, n_per_ray=2, margin=0.02, seed=2)

    res = fit_physel_body(
        points,
        body_id="torch_cup",
        surface_normals=normals,
        free_space_points=free,
        config=FitConfig(n_physels=1, n_iters=180, lr=0.03, seed=0),
        backend="torch",
    )
    assert res.backend == "torch"
    assert res.surface_rmse < 0.015
    assert res.normal_error_deg < 12.0
    assert res.free_space_violation_rate < 0.02


def test_dimensionless_free_fall_earth_moon_and_scale_equivalence():
    def run_drop(field, z0, n_steps):
        body = PhyselBody("b", "rigid", [Physel("p", [0, 0, z0], [1, 0, 0, 0], [0.05] * 3, [1, 1])])
        body.physels[0].belief.mass_kg = GaussianParam(1.0, 0.0)
        w = PhyselWorld(field=field, bodies=[body])
        dt = 0.05 * field.characteristic_time_s
        for _ in range(n_steps):
            w, _ = step_world(w, dt=dt)
        return w.get_physel("b", "p").pos[2], n_steps * dt

    earth = PhysicsField(scale_ref_m=0.1, mass_ref_kg=1.0, gravity_mps2=(0, 0, -9.81), env_damping=0.0)
    moon = PhysicsField(scale_ref_m=0.1, mass_ref_kg=1.0, gravity_mps2=(0, 0, -1.62), env_damping=0.0)
    scaled = PhysicsField(scale_ref_m=0.2, mass_ref_kg=2.0, gravity_mps2=(0, 0, -9.81), env_damping=0.0)

    z_e, t_e = run_drop(earth, 1.0, 20)
    z_m, t_m = run_drop(moon, 1.0, 20)
    z_s, _ = run_drop(scaled, 2.0, 20)

    assert z_e == pytest.approx(1.0 - 0.5 * 9.81 * t_e**2, abs=6e-3)
    assert z_m == pytest.approx(1.0 - 0.5 * 1.62 * t_m**2, abs=6e-3)
    # Identical dimensionless fall distance across Earth, Moon, and 2x scaled worlds
    dz_e_hat = (1.0 - z_e) / earth.scale_ref_m
    dz_m_hat = (1.0 - z_m) / moon.scale_ref_m
    dz_s_hat = (2.0 - z_s) / scaled.scale_ref_m
    assert dz_e_hat == pytest.approx(dz_m_hat, rel=1e-5)
    assert dz_e_hat == pytest.approx(dz_s_hat, rel=1e-5)


def test_contact_crush_and_prismatic_joint_limits():
    table = PhyselBody("table", "fixed", [Physel("top", [0, 0, -0.05], [1, 0, 0, 0], [1.0, 1.0, 0.05], [0.1, 0.1])])
    fragile = PhyselBody(
        "cup",
        "elastoplastic",
        [
            Physel(
                "wall",
                [0, 0, 0.04],
                [1, 0, 0, 0],
                [0.04, 0.04, 0.05],
                [0.2, 1.0],
                belief=MaterialBelief(
                    mass_kg=GaussianParam(0.1, 0.01),
                    stiffness_npm=GaussianParam(2000.0, 100.0),
                    yield_force_n=GaussianParam(5.0, 0.5),
                ),
            )
        ],
    )
    _, telem = step_world(PhyselWorld(bodies=[table, fragile]), dt=0.005)
    assert len(telem["crush_events"]) >= 1

    # Prismatic drawer clamped at upper limit 0.25m
    cab = PhyselBody("cab", "fixed", [Physel("frame", [0, 0, 0.5], [1, 0, 0, 0], [0.2, 0.2, 0.2], [0.1, 0.1])])
    drw = PhyselBody("drw", "articulated", [Physel("box", [0.24, 0, 0.5], [1, 0, 0, 0], [0.1, 0.1, 0.05], [0.1, 0.1])])
    joint = JointEdge("j", ("cab.frame", "drw.box"), "prismatic", np.array([1.0, 0.0, 0.0]),
                      np.array([0.0, 0.0, 0.0]), (0.0, 0.25), GaussianParam(0.5, 0.1), GaussianParam(0.1, 0.05))
    w = PhyselWorld(field=PhysicsField.microgravity(), bodies=[cab, drw], interactions=[joint])
    for _ in range(10):
        w, _ = step_world(w, actions={"drw": np.array([15.0, 0.0, 0.0])}, dt=0.01)
    assert w.get_physel("drw", "box").pos[0] <= 0.25 + 1e-6


def test_hierarchical_bayesian_calibration_and_swap_outlier_robustness():
    # True hidden object: mass=0.35kg, friction=0.25, stiffness=450 N/m
    true_m, true_mu, true_k = 0.35, 0.25, 450.0
    g = 9.81
    prior = MaterialBelief(
        mass_kg=GaussianParam(0.15, 0.12),
        friction=GaussianParam(0.60, 0.30),
        stiffness_npm=GaussianParam(1200.0, 700.0),
        yield_force_n=GaussianParam(12.0, 2.0),
    )
    cup = PhyselBody(
        "cup",
        "elastoplastic",
        [Physel("wall", [0, 0, 0.06], [1, 0, 0, 0], [0.04, 0.04, 0.06], [0.2, 1.0],
                belief=prior, compliance_modes=[ComplianceMode("radial", GaussianParam(1 / 1200.0, 0.0005))])],
    )
    world = PhyselWorld(field=PhysicsField.earth(), bodies=[cup])
    cal = HierarchicalBayesianCalibrator()

    err_m0 = abs(prior.mass_kg.mean - true_m)
    err_k0 = abs(prior.stiffness_npm.mean - true_k)
    err_mu0 = abs(prior.friction.mean - true_mu)

    # 1. Micro-lift calibrates mass
    f_lift = 4.5
    obs_lift = np.array([min(f_lift, true_m * g), max(0.0, (f_lift - true_m * g) / true_m)])
    u1 = cal.update(world, "cup", "wall", {"probe_type": "micro_lift", "force_n": f_lift}, obs_lift)
    assert u1["info_gain_nats"] > 0.3

    # 2. Micro-squeeze calibrates stiffness & radial compliance
    f_sq = 2.0
    obs_sq = np.array([f_sq / true_k])
    u2 = cal.update(world, "cup", "wall", {"probe_type": "micro_squeeze", "force_n": f_sq}, obs_sq)
    assert u2["info_gain_nats"] > 0.3

    # 3. Micro-push calibrates friction
    f_push = 1.8
    obs_push = np.array([max(0.0, (f_push - true_mu * true_m * g) / true_m), min(f_push, true_mu * true_m * g)])
    u3 = cal.update(world, "cup", "wall", {"probe_type": "micro_push", "force_n": f_push}, obs_push)
    assert u3["info_gain_nats"] > 0.2

    b = world.get_physel("cup", "wall").belief
    assert abs(b.mass_kg.mean - true_m) < 0.35 * err_m0
    assert abs(b.stiffness_npm.mean - true_k) < 0.35 * err_k0
    assert abs(b.friction.mean - true_mu) < 0.40 * err_mu0

    # 4. SWAP outlier patch: anomalous spike does NOT corrupt calibrated friction belief
    mu_before = b.friction.mean
    u_out = cal.update(world, "cup", "wall", {"probe_type": "micro_push", "force_n": 1.8}, np.array([0.0, 15.0]))
    assert u_out["outlier_damped"] is True
    assert abs(b.friction.mean - mu_before) < 0.08


def test_safe_active_prober_cbf_and_modality_selection():
    # High stiffness uncertainty, low mass/friction uncertainty -> must pick micro_squeeze safely
    b_stiff = MaterialBelief(
        mass_kg=GaussianParam(0.3, 0.005),
        friction=GaussianParam(0.4, 0.005),
        stiffness_npm=GaussianParam(800.0, 600.0),
        yield_force_n=GaussianParam(6.0, 1.5),  # 2-sigma lower bound = 3.0 N
    )
    w1 = PhyselWorld(bodies=[PhyselBody("c", "elastoplastic", [Physel("p", [0, 0, 0.06], [1, 0, 0, 0], [0.04, 0.04, 0.06], [0.2, 1.0], belief=b_stiff)])])
    prober = SafeActiveProber()
    assert prober.needs_probing(w1, "c")
    res1 = prober.select_safe_probe(w1, "c", candidate_forces=[0.5, 1.5, 2.5, 5.0, 10.0])
    assert res1["rejected_unsafe_count"] == 6  # 5.0 and 10.0 rejected across all 3 probe types
    assert res1["probe_action"]["force_n"] <= 3.0
    assert res1["probe_action"]["probe_type"] == "micro_squeeze"

    # High mass uncertainty, low stiffness/friction uncertainty -> must pick micro_lift safely
    b_mass = MaterialBelief(
        mass_kg=GaussianParam(0.2, 0.18),
        friction=GaussianParam(0.4, 0.005),
        stiffness_npm=GaussianParam(800.0, 10.0),
        yield_force_n=GaussianParam(10.0, 1.0),  # 2-sigma lower bound = 8.0 N
    )
    w2 = PhyselWorld(bodies=[PhyselBody("c", "rigid", [Physel("p", [0, 0, 0.06], [1, 0, 0, 0], [0.04, 0.04, 0.06], [0.2, 1.0], belief=b_mass)])])
    res2 = prober.select_safe_probe(w2, "c", candidate_forces=[1.0, 3.0, 6.0, 12.0])
    assert res2["probe_action"]["force_n"] <= 8.0
    assert res2["probe_action"]["probe_type"] == "micro_lift"
