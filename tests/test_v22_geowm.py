"""Unit tests & real MuJoCo physics sanity checks for Nuxel v2.2 Geometric Physics World Model."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from nuxel.envs.manipulation import (
    ACT_DIM,
    GEO_DIM,
    MultiPhysicsNuxelEnvPool,
    NuxelManipulationEnv,
    PHYS_DIM,
    STATE_DIM,
    TASK_NAMES,
    sample_task_spec,
)
from nuxel.world_model import (
    DifferentiableNuxelGeometryLayer,
    NuxelGeoWorldModel,
    evaluate_policy_in_mujoco,
    train_ppo_baseline,
    train_world_model_bptt,
)


def test_zero_action_rest_stability_all_tasks():
    """All 4 tasks must rest stably with zero crush/tipping and zero CoM position leakage at t=0."""
    rng = np.random.default_rng(123)
    for task in TASK_NAMES:
        env = NuxelManipulationEnv(task, sensor_noise=False, seed=1)
        for split in ("train", "ood"):
            spec = sample_task_spec(task, rng, split=split)
            obs, info = env.reset(spec)
            assert np.all(np.isfinite(obs))
            # Anti-leakage check: eccentric_box initial observable shell y MUST be ~0.0 regardless of com_dy!
            if task == "eccentric_box":
                assert abs(float(obs[7])) < 1e-4, f"CoM leaked into observable obj_y={obs[7]} (com_dy={spec.phys_true[3]})"
            # Step 5 ticks with zero/neutral hold
            a0 = np.array([-0.55, 0.0, 0.0]) if task != "articulated_drawer" else np.array([-10.0 / 18.0, 0.0, 0.0])
            for _ in range(5):
                obs, rew, term, trunc, st_info = env.step(a0)
                assert np.all(np.isfinite(obs))
                assert np.isfinite(rew)
            assert not st_info["crushed"], f"{task} ({split}) crushed at rest! max_f={st_info['max_contact_force_n']} vs fy={spec.yield_true_n}"
            assert not st_info["tipped"], f"{task} ({split}) tipped at rest!"


def test_real_mujoco_physics_sensitivity():
    """Verify each task genuinely exhibits its target physical phenomenon in MuJoCo 4.1."""
    rng = np.random.default_rng(77)

    # 1. Fragile cup: gentle push moves safely; reckless slam triggers real crush on fragile cup
    env_cup = NuxelManipulationEnv("fragile_cup", sensor_noise=False, seed=10)
    spec_cup = sample_task_spec("fragile_cup", rng, split="train")
    spec_cup.phys_true[0] = 0.25
    spec_cup.phys_true[1] = 0.35
    spec_cup.yield_true_n = 8.0
    env_cup.reset(spec_cup)
    for _ in range(15):
        obs_g, _, _, _, info_g = env_cup.step(np.array([-0.25, 0.0, 0.0]))  # gentle ~2.4 N
    assert not info_g["crushed"], f"Gentle push should not crush cup (max_f={info_g['max_contact_force_n']:.2f})"
    assert float(obs_g[6]) > 0.05, f"Gentle push should actually move cup, got x={obs_g[6]:.3f}"
    env_cup.reset(spec_cup)
    max_f_hard = 0.0
    for _ in range(15):
        _, _, _, _, info_h = env_cup.step(np.array([1.0, 0.0, 0.0]))    # reckless slam ~17.4 N
        max_f_hard = max(max_f_hard, info_h["max_contact_force_n"])
    assert info_h["crushed"], f"Hard slam should crush fragile cup (max_f={max_f_hard:.2f} vs fy=8.0)"

    # 2. Eccentric box: center push creates large yaw; CoM-aligned push keeps yaw small!
    env_box = NuxelManipulationEnv("eccentric_box", sensor_noise=False, seed=20)
    spec_box = sample_task_spec("eccentric_box", rng, split="train")
    spec_box.ballast_y_m = 0.075
    spec_box.shell_mass_kg = 0.25
    spec_box.ballast_mass_kg = 0.95
    spec_box.phys_true[0] = 1.20
    spec_box.phys_true[1] = 0.40
    spec_box.phys_true[3] = 0.075 * (0.95 / 1.20)
    env_box.reset(spec_box)
    for t in range(18):
        _, _, _, _, info_center = env_box.step(np.array([0.45 if t >= 2 else -0.45, 0.0, 0.0]))
    env_box.reset(spec_box)
    y_cmd = float(np.clip(spec_box.phys_true[3] / 0.095, -1.0, 1.0))
    for t in range(18):
        # First 2 ticks pre-align laterally to y_cmd, then push forward cleanly!
        _, _, _, _, info_aligned = env_box.step(np.array([0.45 if t >= 2 else -0.45, y_cmd, 0.0]))
    assert info_center["yaw_deg"] > 6.0, f"Center push on eccentric box should yaw strongly, got {info_center['yaw_deg']:.2f} deg"
    assert info_aligned["yaw_deg"] < 0.35 * info_center["yaw_deg"], (
        f"CoM-aligned push should slash yaw ({info_aligned['yaw_deg']:.2f} vs {info_center['yaw_deg']:.2f} deg)"
    )

    # 3. Oil patch slide: identical push slides farther over low-mu oil patch than dry patch!
    env_oil = NuxelManipulationEnv("oil_patch_slide", sensor_noise=False, seed=30)
    spec_slick = sample_task_spec("oil_patch_slide", rng, split="train")
    spec_slick.geo[7] = 0.14  # x_oil
    spec_slick.geo[8] = 0.09  # r_oil
    spec_slick.phys_true[0] = 0.70
    spec_slick.phys_true[1] = 0.60
    spec_slick.phys_true[5] = 0.03
    env_oil.reset(spec_slick)
    for t in range(24):
        a = np.array([0.65 if t < 8 else -0.8, 0.0, 0.0])
        obs_slick, _, _, _, _ = env_oil.step(a)
    spec_dry = sample_task_spec("oil_patch_slide", rng, split="train")
    spec_dry.geo[:] = spec_slick.geo
    spec_dry.phys_true[:] = spec_slick.phys_true
    spec_dry.phys_true[5] = 0.60
    env_oil.reset(spec_dry)
    for t in range(24):
        a = np.array([0.65 if t < 8 else -0.8, 0.0, 0.0])
        obs_dry, _, _, _, _ = env_oil.step(a)
    assert float(obs_slick[6]) > float(obs_dry[6]) + 0.04, (
        f"Slick oil patch should slide clearly farther ({obs_slick[6]:.3f} vs {obs_dry[6]:.3f} m)"
    )

    # 4. Articulated drawer: stiction + damping modulate opening cleanly
    env_drw = NuxelManipulationEnv("articulated_drawer", sensor_noise=False, seed=40)
    spec_lo = sample_task_spec("articulated_drawer", rng, split="train")
    spec_lo.phys_true[0] = 1.0
    spec_lo.phys_true[6] = 1.5
    spec_lo.phys_true[7] = 1.0
    env_drw.reset(spec_lo)
    for _ in range(15):
        obs_lo, _, _, _, _ = env_drw.step(np.array([-0.15, 0.0, 0.0]))  # ~7.3 N pull
    spec_hi = sample_task_spec("articulated_drawer", rng, split="train")
    spec_hi.phys_true[:] = spec_lo.phys_true
    spec_hi.phys_true[6] = 10.0
    spec_hi.phys_true[7] = 8.5
    env_drw.reset(spec_hi)
    for _ in range(15):
        obs_hi, _, _, _, _ = env_drw.step(np.array([-0.15, 0.0, 0.0]))  # ~7.3 N < 8.5 N stiction!
    assert float(obs_lo[6]) > float(obs_hi[6]) + 0.08, (
        f"Low-stiction drawer should open much farther ({obs_lo[6]:.3f} vs {obs_hi[6]:.3f} m)"
    )


def test_differentiable_geometry_layer_gradients():
    """Verify analytical gradients of DifferentiableNuxelGeometryLayer match finite differences."""
    layer = DifferentiableNuxelGeometryLayer().double()
    state = torch.tensor(
        [[-0.06, 0.02, 0.03, 0.3, 0.0, 0.0, 0.12, 0.0, 0.035, 0.15, 0.02, 0.1, 0.0, 0.05]],
        dtype=torch.float64, requires_grad=True,
    )
    geo = torch.tensor([[0.042, 0.105, 0.035, 0.14, 0.14, 0.0, 0.0, 0.14, 0.07, 0.0]], dtype=torch.float64)
    phi = torch.tensor([[1.1, 0.45, 0.0, 0.04, 0.0, 0.06, 3.0, 2.0]], dtype=torch.float64, requires_grad=True)

    feats = layer(state, geo, phi)
    assert torch.all(torch.isfinite(feats))
    loss = (feats ** 2).sum()
    loss.backward()
    assert torch.all(torch.isfinite(state.grad))
    assert torch.all(torch.isfinite(phi.grad))
    # Verify non-zero exact sensitivity w.r.t. com_dy (idx 3), mass (idx 0), mu_oil (idx 5)
    assert abs(float(phi.grad[0, 0])) > 1e-4
    assert abs(float(phi.grad[0, 3])) > 1e-4
    assert abs(float(phi.grad[0, 5])) > 1e-4

    # Finite-difference spot check on com_dy & p_ee_y
    eps = 1e-6
    for idx_p in (0, 1, 3, 5):
        p_plus = phi.detach().clone(); p_plus[0, idx_p] += eps
        p_minus = phi.detach().clone(); p_minus[0, idx_p] -= eps
        fd = ((layer(state.detach(), geo, p_plus) ** 2).sum() - (layer(state.detach(), geo, p_minus) ** 2).sum()) / (2 * eps)
        assert abs(float(fd) - float(phi.grad[0, idx_p])) < 1e-3


def test_smoke_bptt_grad_id_and_ppo():
    """Fast end-to-end smoke test of Nuxel-GeoWM + BPTT + Online Grad-ID + PPO on GPU/CPU."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with MultiPhysicsNuxelEnvPool("eccentric_box", n_envs=4, n_workers=4, seed=55) as pool:
        wm, pol, info_wm = train_world_model_bptt(
            "eccentric_box", "nuxel_geowm", pool, device,
            seed=55, init_episodes=20, dagger_rounds=1, round_episodes=12, wm_epochs=6, bptt_iters=15,
        )
        rng = np.random.default_rng(88)
        specs = [sample_task_spec("eccentric_box", rng, split="id") for _ in range(8)]
        ev_known = evaluate_policy_in_mujoco("eccentric_box", pool, specs, pol, device, mode="known_phi")
        ev_grad = evaluate_policy_in_mujoco(
            "eccentric_box", pool, specs, pol, device,
            mode="online_grad_id", world_model=wm, id_steps=(3, 8), grad_steps=8,
        )
        assert np.isfinite(ev_known["mean_return"])
        assert np.isfinite(ev_grad["mean_return"])
        assert ev_grad["mean_grad_id_ms_per_env"] > 0.0

        ppo, info_ppo = train_ppo_baseline(
            "eccentric_box", False, pool, device, seed=55, total_transitions=480, episodes_per_update=8, ppo_epochs=2,
        )
        ev_ppo = evaluate_policy_in_mujoco("eccentric_box", pool, specs, ppo, device, mode="ppo_blind")
        assert np.isfinite(ev_ppo["mean_return"])


def test_p0_1_fyield_prior_non_invertible():
    """Verify safety_prior std depends ONLY on prior_mean and NEVER reversibly leaks yield_true_n."""
    for task in ("fragile_cup", "articulated_drawer"):
        rng = np.random.default_rng(1234)
        specs = [sample_task_spec(task, rng, split="id") for _ in range(64)]
        diffs = []
        for sp in specs:
            p_mean, p_std = float(sp.safety_prior[0]), float(sp.safety_prior[1])
            assert abs(p_std - 0.08 * p_mean) < 1e-5, f"prior std must depend only on prior_mean, got {p_std} vs {0.08*p_mean}"
            diffs.append(abs(float(sp.yield_true_n) - p_mean))
        # Genuine stochastic spread between prior_mean and true F_yield
        assert float(np.std(diffs)) > 0.25, f"yield_true_n too tightly coupled to safety_prior in {task}"


def test_p0_2_zero_contact_force_no_mass_leak():
    """With neutral zero-contact action, measured_force_n MUST NOT leak object mass via table support force."""
    for task in ("fragile_cup", "eccentric_box", "oil_patch_slide"):
        rng = np.random.default_rng(2026)
        env = NuxelManipulationEnv(task, sensor_noise=True)
        masses, forces = [], []
        # Retract fingertip away from object so ee_obj_f_step == 0
        retract_a = np.array([-1.0, 0.0, 0.0], dtype=np.float32)
        for _ in range(48):
            sp = sample_task_spec(task, rng, split="id")
            env.reset(sp)
            _, _, _, _, info = env.step(retract_a)
            assert info["ee_contact_force_n"] < 1e-6, f"Unexpected fingertip contact on retract in {task}"
            masses.append(float(sp.phys_true[0]))
            forces.append(float(info["measured_force_n"]))
        corr = float(np.corrcoef(masses, forces)[0, 1]) if np.std(forces) > 1e-9 else 0.0
        assert abs(corr) < 0.35, f"Mass leaked into zero-contact force in {task}: Pearson r={corr:.3f}"


def test_p0_3_shell_velocity_matches_geom_not_com():
    """Rotating eccentric_box must observe exact outer geometric shell velocity (mj_objectVelocity), never CoM cvel."""
    rng = np.random.default_rng(99)
    sp = sample_task_spec("eccentric_box", rng, split="ood")
    sp.ballast_y_m = 0.075
    sp.phys_true[3] = 0.75 * 0.075
    env = NuxelManipulationEnv("eccentric_box", sensor_noise=False)
    env.reset(sp)
    # Push off-center to induce strong yaw rotation so v_shell != v_CoM!
    for _ in range(6):
        obs, _, _, _, info = env.step(np.array([0.85, -0.75, 0.0], dtype=np.float32))
    mj = env.session._mj
    vel6 = np.zeros(6, dtype=np.float64)
    mj.mj_objectVelocity(env.session.model, env.session.data, mj.mjtObj.mjOBJ_GEOM, env._shell_gid, vel6, 0)
    com_v = env.session.data.cvel[env._obj_bid, 3:6]
    # Confirm non-trivial divergence between shell & CoM velocity, and that obs matches shell velocity exactly!
    assert abs(float(vel6[3] - com_v[0])) > 0.005, "Expected measurable shell vs CoM velocity separation"
    assert np.allclose(obs[11:13], vel6[3:5], atol=1e-5), f"obs vel {obs[11:13]} != shell vel {vel6[3:5]}"


def test_p0_7_thin_box_zero_initial_penetration():
    """Thin YCB-sized eccentric box (15mm half-height gelatin box) must reset with zero table penetration."""
    sp = sample_task_spec("eccentric_box", np.random.default_rng(7), split="id")
    sp.geo[:3] = np.array([0.0447, 0.0505, 0.0150], dtype=np.float32)
    sp.ballast_y_m = 0.025
    env = NuxelManipulationEnv("eccentric_box", sensor_noise=False)
    env.reset(sp)
    d = env.session.data
    for ci in range(int(d.ncon)):
        assert float(d.contact[ci].dist) >= -2e-4, f"Initial penetration detected: {d.contact[ci].dist*1000:.2f}mm"


def test_p0_2_multicontact_net_ee_force_crushes_cup():
    """Verify multi-contact paddle-cup force is summed as a world normal resultant (never single-contact max)."""
    rng = np.random.default_rng(77)
    env_cup = NuxelManipulationEnv("fragile_cup", sensor_noise=False, seed=10)
    spec_cup = sample_task_spec("fragile_cup", rng, split="train")
    spec_cup.phys_true[0] = 0.25
    spec_cup.phys_true[1] = 0.35
    spec_cup.yield_true_n = 8.0
    env_cup.reset(spec_cup)
    peak_ee_f = 0.0
    for _ in range(15):
        _, _, _, _, info_h = env_cup.step(np.array([1.0, 0.0, 0.0], dtype=np.float32))
        peak_ee_f = max(peak_ee_f, float(info_h["ee_contact_force_n"]))
    assert info_h["crushed"], f"Hard slam must crush fragile cup via net EE normal force (peak={peak_ee_f:.2f} vs fy=8.0)"
    assert peak_ee_f > 10.0, f"Multi-contact net EE normal force peak unexpectedly small: {peak_ee_f:.2f} N"


def test_p1_exact_sphere_normal_and_zero_sdf():
    """Verify exact 3D superquadric SDF and analytical normal at features [3:6] for equator, 3D off-axis sphere, and general SQ."""
    import math
    layer = DifferentiableNuxelGeometryLayer().double()
    phi = torch.tensor([[1.0, 0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0]], dtype=torch.float64)

    # 1. Sphere r=50mm: check equator (40,30,0) AND off-equator 3D points (30,24,32) and (28.8675, 28.8675, 28.8675) mm!
    geo_sph = torch.tensor([[0.05, 0.05, 0.05, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float64)
    c3 = 0.05 / math.sqrt(3.0)
    for rel in [(0.04, 0.03, 0.0), (0.03, 0.024, 0.032), (c3, c3, c3), (-0.03, 0.024, -0.032)]:
        state = torch.tensor(
            [[rel[0], rel[1], 0.05 + rel[2], 0.0, 0.0, 0.0, 0.0, 0.0, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0]],
            dtype=torch.float64,
        )
        feats = layer(state, geo_sph, phi)
        # feats[0, 0] is sdf * 10.0 -> convert to mm via * 100.0
        sdf_mm = abs(float(feats[0, 0])) * 100.0
        n_hat = np.array([float(feats[0, 3]), float(feats[0, 4]), float(feats[0, 5])], dtype=np.float64)
        n_norm = float(np.linalg.norm(n_hat))
        assert abs(n_norm - 1.0) < 1e-5, f"Normal not unit length: ||n||={n_norm:.6f} for rel={rel}"
        n_true = np.array(rel, dtype=np.float64) / np.linalg.norm(rel)
        ang_deg = math.degrees(math.acos(float(np.clip(np.dot(n_hat, n_true), -1.0, 1.0))))
        assert sdf_mm < 1e-3, f"Sphere surface SDF bias too large at {rel}: {sdf_mm:.5f} mm"
        assert ang_deg < 1e-3, f"Sphere 3D normal error too large at {rel}: {ang_deg:.4f} deg (got {n_hat} vs {n_true})"

    # 2. General non-spherical rotated 3D superquadric (e1=0.45, e2=0.75, yaw=0.55): compare [3:6] against autograd of SDF!
    geo_sq = torch.tensor([[0.042, 0.068, 0.051, 0.45, 0.75, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float64)
    for rel in [(0.035, 0.042, 0.028), (-0.029, 0.051, 0.036), (0.038, -0.022, -0.041)]:
        state = torch.tensor(
            [[rel[0], rel[1], 0.06 + rel[2], 0.0, 0.0, 0.0, 0.0, 0.0, 0.06, 0.55, 0.0, 0.0, 0.0, 0.0]],
            dtype=torch.float64,
            requires_grad=True,
        )
        feats = layer(state, geo_sq, phi)
        n_hat = np.array([float(feats[0, 3]), float(feats[0, 4]), float(feats[0, 5])], dtype=np.float64)
        assert abs(float(np.linalg.norm(n_hat)) - 1.0) < 1e-5
        # Exact world-frame gradient of implicit F(x) == gradient of SDF on level set (and parallel radially!)
        # Verify against finite differences of F_val directly in local frame rotated back to world:
        yaw = 0.55
        cy, sy = math.cos(yaw), math.sin(yaw)
        lx0 = cy * rel[0] + sy * rel[1]
        ly0 = -sy * rel[0] + cy * rel[1]
        lz0 = rel[2]
        ax, ay, az, e1, e2 = 0.042, 0.068, 0.051, 0.45, 0.75

        def _sq_F(lx, ly, lz):
            return (((abs(lx) / ax) ** (2.0 / e2) + (abs(ly) / ay) ** (2.0 / e2)) ** (e2 / e1) + (abs(lz) / az) ** (2.0 / e1)) ** (0.5 * e1)

        eps = 1e-7
        g_loc = np.array([
            (_sq_F(lx0 + eps, ly0, lz0) - _sq_F(lx0 - eps, ly0, lz0)) / (2 * eps),
            (_sq_F(lx0, ly0 + eps, lz0) - _sq_F(lx0, ly0 - eps, lz0)) / (2 * eps),
            (_sq_F(lx0, ly0, lz0 + eps) - _sq_F(lx0, ly0, lz0 - eps)) / (2 * eps),
        ], dtype=np.float64)
        g_loc /= np.linalg.norm(g_loc)
        g_world = np.array([cy * g_loc[0] - sy * g_loc[1], sy * g_loc[0] + cy * g_loc[1], g_loc[2]], dtype=np.float64)
        ang_deg = math.degrees(math.acos(float(np.clip(np.dot(n_hat, g_world), -1.0, 1.0))))
        assert ang_deg < 0.05, f"General 3D SQ normal error too large at {rel}: {ang_deg:.4f} deg (got {n_hat} vs {g_world})"

    # 3. Documented accuracy envelope: true local-frame near-axis checks (rotated properly into world frame!)
    geo_hi = torch.tensor([[0.042, 0.068, 0.051, 1.8, 1.9, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float64)
    for yaw_t in (0.0, 0.55):
        cy_t, sy_t = math.cos(yaw_t), math.sin(yaw_t)
        for lx_t, ly_t, lz_t in ((1e-6, 0.0544, 0.0204), (0.035, 1e-6, 0.0204), (0.035, 0.042, 1e-6)):
            # Rotate local offset -> world frame so local coordinate genuinely approaches 0!
            wx_t = cy_t * lx_t - sy_t * ly_t
            wy_t = sy_t * lx_t + cy_t * ly_t
            state_ax = torch.tensor(
                [[wx_t, wy_t, 0.06 + lz_t, 0.0, 0.0, 0.0, 0.0, 0.0, 0.06, yaw_t, 0.0, 0.0, 0.0, 0.0]],
                dtype=torch.float64,
                requires_grad=True,
            )
            feats_ax = layer(state_ax, geo_hi, phi)
            assert torch.all(torch.isfinite(feats_ax)), f"Near-axis SQ features non-finite for yaw={yaw_t}, loc={(lx_t, ly_t, lz_t)}"
            n_ax = np.array([float(feats_ax[0, 3]), float(feats_ax[0, 4]), float(feats_ax[0, 5])], dtype=np.float64)
            assert abs(float(np.linalg.norm(n_ax)) - 1.0) < 1e-5, f"Near-axis normal not unit length: {np.linalg.norm(n_ax)}"
            (feats_ax ** 2).sum().backward()
            assert torch.all(torch.isfinite(state_ax.grad)), f"Near-axis SQ backward grad non-finite for yaw={yaw_t}"


def test_joint_geo_phys_online_grad_bounds_and_zero_wm_grad():
    """Verify P0-3 circular intersection bounds, P1-1 trust-gate monotonicity, P1-2 matched w_force, and zero WM grad."""
    import pytest
    from nuxel.online_id import infer_joint_geo_phys_online_grad

    torch.manual_seed(42)
    wm = NuxelGeoWorldModel(variant="nuxel_geowm", hidden_dim=64)
    B, T = 4, 6
    s_hist = torch.randn(B, T + 1, STATE_DIM) * 0.05
    a_hist = torch.tanh(torch.randn(B, T, ACT_DIM))
    f_hist = torch.rand(B, T) * 5.0

    # 1. Astra Round-8 P0-3 Counterexample: circular input right next to upper bound (ax=ay=139mm, eps2=1.0)!
    geo_edge = torch.tensor([[0.139, 0.139, 0.045, 0.18, 1.0, 1.0, 0.008, 0.0, 0.0, 0.0]]).expand(B, -1).clone()
    phi_out, geo_out, diag = infer_joint_geo_phys_online_grad(
        wm, "fragile_cup", s_hist, a_hist, f_hist, geo_edge,
        geo_steps=8, phys_steps=8, lr_geo=1.5, optimize_geo=True, use_trust_gate=True, return_diagnostics=True,
    )
    assert phi_out.shape == (B, PHYS_DIM) and torch.all(torch.isfinite(phi_out))
    assert geo_out.shape == (B, GEO_DIM) and torch.all(torch.isfinite(geo_out))
    # Strict circular symmetry EVEN AT THE 140 mm UPPER BOUND (cannot become elliptical!)
    assert torch.allclose(geo_out[:, 0], geo_out[:, 1], atol=1e-7), f"Circular symmetry broken at 139mm boundary: {geo_out[:, :2]}"
    assert float(torch.max(geo_out[:, 0]).item()) <= 0.140 + 1e-6
    assert float(torch.min(geo_out[:, 0]).item()) >= 0.015 - 1e-6
    assert float(torch.max(torch.abs(geo_out[:, :2] - geo_edge[:, :2])).item()) <= 0.022 + 1e-6
    # Strict P1-1 trust-gate monotonicity: returned error MUST NEVER exceed visual prior error!
    assert torch.all(diag["e_returned"] <= diag["e_prior"] + 1e-6)
    # World model parameters MUST have zero / None .grad (no leaked gradients!)
    for p in wm.parameters():
        assert p.grad is None, "infer_joint_geo_phys_online_grad must never populate world_model parameter .grad!"

    # 2. P0-3 out-of-bounds, infeasible, and mismatched circular priors MUST raise ValueError (including T == 0!)
    for bad_g, md in (
        ([0.200, 0.200, 0.045, 0.18, 1.0, 1.0, 0.008, 0.0, 0.0, 0.0], 0.022),  # far above upper bound
        ([0.150, 0.150, 0.045, 0.18, 1.0, 1.0, 0.008, 0.0, 0.0, 0.0], 0.022),  # Astra R9: 150mm > 140mm abs bound!
        ([0.010, 0.010, 0.045, 0.18, 1.0, 1.0, 0.008, 0.0, 0.0, 0.0], 0.022),  # Astra R9: 10mm < 15mm abs bound!
        ([0.14000005, 0.14000005, 0.045, 0.18, 1.0, 1.0, 0.008, 0.0, 0.0, 0.0], 0.0),  # Astra R10: zero-slack 140.00005mm!
        ([0.040, 0.050, 0.045, 0.18, 1.0, 1.0, 0.008, 0.0, 0.0, 0.0], 0.022),  # mismatched circular axes
        ([0.0400000, 0.0400008, 0.045, 0.18, 1.0, 1.0, 0.008, 0.0, 0.0, 0.0], 0.0),  # Astra R9: zero-delta mismatch
        ([0.04000000, 0.04000009, 0.045, 0.18, 1.0, 1.0, 0.008, 0.0, 0.0, 0.0], 1e-8),  # Astra R10: tiny-delta mismatch!
    ):
        g_bad = torch.tensor([bad_g], dtype=torch.float32)
        with pytest.raises(ValueError):
            infer_joint_geo_phys_online_grad(wm, "fragile_cup", s_hist[:1], a_hist[:1], f_hist[:1], g_bad, max_geo_delta_m=md)
    # T == 0 empty-history path MUST ALSO reject out-of-bounds visual priors (including 140.00005mm with zero slack!)
    for bad_t0, md_t0 in (
        ([0.150, 0.150, 0.045, 0.18, 1.0, 1.0, 0.008, 0.0, 0.0, 0.0], 0.022),
        ([0.14000005, 0.14000005, 0.045, 0.18, 1.0, 1.0, 0.008, 0.0, 0.0, 0.0], 0.0),
    ):
        g_t0 = torch.tensor([bad_t0], dtype=torch.float32)
        with pytest.raises(ValueError):
            infer_joint_geo_phys_online_grad(wm, "fragile_cup", s_hist[:1, :1], a_hist[:1, :0], f_hist[:1, :0], g_t0, max_geo_delta_m=md_t0)
    # Valid exact circular priors under max_geo_delta_m=0.0, 1e-8, 0.022, 1e39 (P2-1), AND Astra R13 float32/float64
    # outward-rounding counterexamples (`float32` nextafter(2**-28, 0) & `float64` 0.05+0.022)!
    import math
    for r_val in (0.016, 0.040, 0.139):
        g_ok0 = torch.tensor([[r_val, r_val, 0.045, 0.18, 1.0, 1.0, 0.008, 0.0, 0.0, 0.0]], dtype=torch.float32)
        for use_tg in (True, False):
            for md_v in (0.0, math.nextafter(2.0 ** -28, 0.0), 1e-8, 0.022, 1e39):
                _, g_out_v = infer_joint_geo_phys_online_grad(
                    wm, "fragile_cup", s_hist[:1], a_hist[:1], f_hist[:1], g_ok0,
                    geo_init=g_ok0 + 0.04, max_geo_delta_m=md_v, use_trust_gate=use_tg, lr_geo=1.5,
                )
                gf64 = g_out_v[:, :2].double()
                gv64 = g_ok0[:, :2].double()
                assert float(gf64.min().item()) >= 0.015, f"Exact float64 lower bound violated: {gf64.min().item()}"
                assert float(gf64.max().item()) <= 0.140, f"Exact float64 upper bound violated: {gf64.max().item()}"
                assert float(torch.max(torch.abs(gf64 - gv64)).item()) <= md_v, f"Relative shift overrun at r={r_val}, d={md_v}, tg={use_tg}"
                assert torch.equal(g_out_v[:, 0], g_out_v[:, 1])
    # Astra R13 P0-1 float64 outward-rounding counterexample: 0.05 + 0.022 in float64 MUST NOT overrun 0.022!
    wm64 = NuxelGeoWorldModel(variant="nuxel_geowm", hidden_dim=64).eval().double()
    g64 = torch.tensor([[0.05, 0.05, 0.04, 0.18, 1.0, 1.0, 0.008, 0.0, 0.0, 0.0]], dtype=torch.float64)
    _, y64 = infer_joint_geo_phys_online_grad(
        wm64, "fragile_cup", torch.zeros(1, 2, STATE_DIM, dtype=torch.float64),
        torch.zeros(1, 1, ACT_DIM, dtype=torch.float64), torch.zeros(1, 1, dtype=torch.float64),
        g64, geo_init=g64 + 0.04, geo_steps=2, phys_steps=2,
        max_geo_delta_m=0.022, use_trust_gate=False,
    )
    assert float(torch.max(torch.abs(y64[:, :2] - g64[:, :2])).item()) <= 0.022
    assert torch.equal(y64[:, 0], y64[:, 1])
    # optimize_geo=False MUST ALSO reject out-of-bounds or asymmetric circular priors!
    for bad_nogeo in (
        [0.150, 0.150, 0.045, 0.18, 1.0, 1.0, 0.008, 0.0, 0.0, 0.0],
        [0.040, 0.050, 0.045, 0.18, 1.0, 1.0, 0.008, 0.0, 0.0, 0.0],
    ):
        with pytest.raises(ValueError):
            infer_joint_geo_phys_online_grad(wm, "fragile_cup", s_hist[:1], a_hist[:1], f_hist[:1], torch.tensor([bad_nogeo]), optimize_geo=False)

    # 3. Astra Round-8/9 P1-1 Forced-Rejection Coupled Counterexample (100% feasible physics m in [0.15, 0.85] kg!):
    #    At (mu0=0.45, g0=0.04): r=+0.40; at (mu0=0.45, g*=0.055): r=+1.00 (WORSE -> geo REJECTED!);
    #    at (m*=0.25, g*=0.055): r=0.00 (joint optimum); at (m*=0.25, g0=0.04): r=-0.60 (WORSE -> phi MUST BE REJECTED!).
    class _CoupledToyWM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("d_std", torch.ones(STATE_DIM))

        def forward(self, s, a, g, p):
            dm = (p[:, 0] - 0.45) / 0.20      # -1.0 at feasible mass m = 0.25 kg
            dg = (g[:, 0] - 0.040) / 0.015    # +1.0 at feasible radius g = 0.055 m
            r = 0.40 + 0.60 * dg + 1.00 * dm
            s_out = torch.zeros_like(s)
            s_out[:, 6] = r
            f_out = torch.zeros(s.shape[0], device=s.device, dtype=s.dtype)
            return s_out, f_out

    toy_wm = _CoupledToyWM()
    s0 = torch.zeros((1, 3, STATE_DIM))
    a0 = torch.zeros((1, 2, ACT_DIM))
    f0 = torch.zeros((1, 2))
    g0 = torch.tensor([[0.040, 0.040, 0.040, 0.18, 1.0, 1.0, 0.008, 0.0, 0.0, 0.0]])
    g_start = torch.tensor([[0.055, 0.055, 0.040, 0.18, 1.0, 1.0, 0.008, 0.0, 0.0, 0.0]])
    phi_t, geo_t, diag_t = infer_joint_geo_phys_online_grad(
        toy_wm, "fragile_cup", s0, a0, f0, g0, geo_init=g_start,
        geo_steps=0, phys_steps=25, lr_phi=0.25, lr_geo=0.05,
        prior_reg_geo=0.0, prior_reg_phi=0.0,
        optimize_geo=True, use_trust_gate=True, return_diagnostics=True,
    )
    assert float(diag_t["alpha_geo"].item()) == 0.0, f"Expected forced geo rejection, got alpha_geo={diag_t['alpha_geo'].item()}"
    assert float(diag_t["alpha_phi"].item()) == 0.0, f"Expected forced phi rejection on rejected geo, got alpha_phi={diag_t['alpha_phi'].item()}"
    assert abs(float(diag_t["e_returned"].item()) - float(diag_t["e_prior"].item())) < 1e-6
    assert torch.allclose(geo_t, g0, atol=1e-7)

    # 4. P1-6 Finite-difference verification of d(SDF)/d(ax) in DifferentiableNuxelGeometryLayer
    layer = DifferentiableNuxelGeometryLayer()
    st_fd = torch.tensor([[0.055, 0.005, 0.030, 0.0, 0.0, 0.0, 0.0, 0.0, 0.030, 0.2, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float64)
    geo_fd = torch.tensor([[0.040, 0.060, 0.035, 0.25, 0.85, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float64, requires_grad=True)
    phi_fd = torch.tensor([[0.5, 0.4, 0.0, 0.0, 0.0, 0.4, 0.0, 0.0]], dtype=torch.float64)
    sdf_val = layer(st_fd, geo_fd, phi_fd)[0, 0]
    (grad_ax,) = torch.autograd.grad(sdf_val, geo_fd)
    eps_fd = 1e-6
    g_plus = geo_fd.detach().clone(); g_plus[0, 0] += eps_fd
    g_minus = geo_fd.detach().clone(); g_minus[0, 0] -= eps_fd
    fd_est = float((layer(st_fd, g_plus, phi_fd)[0, 0] - layer(st_fd, g_minus, phi_fd)[0, 0]) / (2 * eps_fd))
    assert abs(float(grad_ax[0, 0].item()) - fd_est) < 1e-4, f"d(SDF)/d(ax) analytic vs FD mismatch: {grad_ax[0,0].item()} vs {fd_est}"

    # 5. P0-1 / P1-6 No-contact far-field unit check: a physical contact-only dynamics model produces zero ax drift when F == 0
    class _ContactOnlyToyWM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("d_std", torch.ones(STATE_DIM))

        def forward(self, s, a, g, p):
            # True contact force only activates when ee_x + 0.008 > obj_x - g_ax
            pen = torch.relu((s[:, 0] + 0.008) - (s[:, 6] - g[:, 0]))
            s_out = s.clone()
            s_out[:, 0] = s[:, 0] - 0.01  # pure retract motion
            f_out = 400.0 * pen
            return s_out, f_out

    nc_wm = _ContactOnlyToyWM()
    s_nc = torch.zeros((2, 5, STATE_DIM))
    for ti in range(5):
        s_nc[:, ti, 0] = -0.10 - 0.01 * ti  # strictly far-field (no contact with any ax <= 92mm)
    a_nc = torch.zeros((2, 4, ACT_DIM))
    f_nc = torch.zeros((2, 4))
    g_nc = torch.tensor([
        [0.035, 0.035, 0.040, 0.18, 1.0, 1.0, 0.005, 0.0, 0.0, 0.0],
        [0.055, 0.055, 0.040, 0.18, 1.0, 1.0, 0.005, 0.0, 0.0, 0.0],
    ])
    _, g_nc_out, d_nc = infer_joint_geo_phys_online_grad(
        nc_wm, "fragile_cup", s_nc, a_nc, f_nc, g_nc,
        geo_steps=8, phys_steps=8, optimize_geo=True, use_trust_gate=True, return_diagnostics=True,
    )
    assert torch.allclose(g_nc_out, g_nc, atol=1e-6), f"No-contact far-field trajectory drifted geo: {g_nc_out[:, :2]} vs {g_nc[:, :2]}"
    assert float(d_nc["alpha_geo"].max().item()) == 0.0
