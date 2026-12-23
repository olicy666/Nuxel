"""Regression, Adversarial Physics Counterexample & Zero-Leakage Tests for Nuxel v2.4."""

from __future__ import annotations

import ctypes
import math
from pathlib import Path

import numpy as np
import pytest

from nuxel.fast_fit import build_fit_native, fit_real_pointcloud_to_nuxel_fast, get_fit_native_lib
from nuxel.primitives import Nuxel, NuxelBody
from nuxel.real_fit import RealFitConfig


def _sample_hollow_cup_cloud(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n_out, n_in, n_rim, n_bot = 360, 260, 120, 100
    th_o = rng.uniform(0, 2 * math.pi, n_out)
    z_o = rng.uniform(0.002, 0.070, n_out)
    pts_o = np.column_stack([0.040 * np.cos(th_o), 0.040 * np.sin(th_o), z_o])

    th_i = rng.uniform(0, 2 * math.pi, n_in)
    z_i = rng.uniform(0.008, 0.070, n_in)
    pts_i = np.column_stack([0.035 * np.cos(th_i), 0.035 * np.sin(th_i), z_i])

    th_r = rng.uniform(0, 2 * math.pi, n_rim)
    r_r = rng.uniform(0.035, 0.040, n_rim)
    pts_r = np.column_stack([r_r * np.cos(th_r), r_r * np.sin(th_r), np.full(n_rim, 0.070)])

    th_b = rng.uniform(0, 2 * math.pi, n_bot)
    r_b = 0.034 * np.sqrt(rng.uniform(0.0, 1.0, n_bot))
    pts_b = np.column_stack([r_b * np.cos(th_b), r_b * np.sin(th_b), np.full(n_bot, 0.008)])

    pts = np.vstack([pts_o, pts_i, pts_r, pts_b]) + rng.normal(0.0, 0.001, (n_out + n_in + n_rim + n_bot, 3))
    cams = np.tile(np.array([0.0, 0.0, 0.45]), (len(pts), 1))
    return pts, cams


def _sample_solid_box_cloud(seed: int = 1) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    pts_list = []
    n = 120
    pts_list.append(np.column_stack([rng.uniform(-0.04, 0.04, n), rng.uniform(-0.03, 0.03, n), np.full(n, 0.05)]))
    for sx in (-0.04, 0.04):
        pts_list.append(np.column_stack([np.full(n, sx), rng.uniform(-0.03, 0.03, n), rng.uniform(0.0, 0.05, n)]))
    for sy in (-0.03, 0.03):
        pts_list.append(np.column_stack([rng.uniform(-0.04, 0.04, n), np.full(n, sy), rng.uniform(0.0, 0.05, n)]))
    pts = np.vstack(pts_list) + rng.normal(0.0, 0.0008, (5 * n, 3))
    cams = np.tile(np.array([0.0, 0.0, 0.45]), (len(pts), 1))
    return pts, cams


def test_c99_fast_fit_hollow_and_solid_discrimination():
    lib = build_fit_native(force=False)
    assert lib is not None and lib.exists()

    pts_cup, cams_cup = _sample_hollow_cup_cloud(seed=7)
    r_cup = fit_real_pointcloud_to_nuxel_fast(
        pts_cup, camera_origins=cams_cup, table_z=0.0,
        config=RealFitConfig(mode="adaptive", detect_cavity=True, seed=7),
    )
    assert r_cup.backend == "c99-lm"
    assert r_cup.has_cavity is True
    assert r_cup.n_primitives == 2
    assert r_cup.inlier_rmse_m < 0.006
    for p in r_cup.body.nuxels:
        assert np.all(np.isfinite(p.pos)) and np.all(np.isfinite(p.size))
        assert abs(float(np.linalg.norm(p.quat)) - 1.0) < 1e-6

    pts_box, cams_box = _sample_solid_box_cloud(seed=9)
    r_box = fit_real_pointcloud_to_nuxel_fast(
        pts_box, camera_origins=cams_box, table_z=0.0,
        config=RealFitConfig(mode="adaptive", detect_cavity=True, seed=9),
    )
    assert r_box.backend == "c99-lm"
    assert r_box.has_cavity is False
    assert r_box.n_primitives == 1
    assert r_box.inlier_rmse_m < 0.005


def test_c99_invalid_params_raise_and_raw_l2_uses_true_l2():
    """Astra P1-07 & P1-09 regression: invalid configs raise ValueError; mode='raw_l2' uses true L2."""
    pts_box, _ = _sample_solid_box_cloud(seed=3)
    with pytest.raises(ValueError):
        fit_real_pointcloud_to_nuxel_fast(pts_box, table_z=0.0, config=RealFitConfig(lambda_volume=-0.01))
    with pytest.raises(ValueError):
        fit_real_pointcloud_to_nuxel_fast(pts_box, table_z=0.0, config=RealFitConfig(lambda_table=float("nan")))
    with pytest.raises(ValueError):
        fit_real_pointcloud_to_nuxel_fast(np.zeros((2, 3)), table_z=0.0)

    r_raw = fit_real_pointcloud_to_nuxel_fast(pts_box, table_z=0.0, config=RealFitConfig(mode="raw_l2", seed=5))
    r_l2 = fit_real_pointcloud_to_nuxel_fast(
        pts_box, table_z=0.0, config=RealFitConfig(mode="raw_l2", robust_loss="l2", seed=5),
    )
    assert abs(r_raw.inlier_rmse_m - r_l2.inlier_rmse_m) < 1e-12

    # Astra Round 3 NEW-P2-04: verify valid baseline call succeeds with exact 22-arg ABI & 19-double buffer,
    # then verify flipping EACH boolean flag individually to 2 returns NAN!
    lib = get_fit_native_lib()
    assert lib is not None
    pts_c = np.ascontiguousarray(pts_box[:32], dtype=np.float64)
    init_pos = np.ascontiguousarray([[0.0, 0.0, 0.025]], dtype=np.float64)
    init_R = np.ascontiguousarray([np.eye(3).ravel()], dtype=np.float64)
    init_lsz = np.ascontiguousarray([[math.log(0.04), math.log(0.03), math.log(0.025)]], dtype=np.float64)
    init_eps = np.ascontiguousarray([[0.3, 0.3]], dtype=np.float64)
    out19 = np.zeros(19, dtype=np.float64)
    c_dp = ctypes.POINTER(ctypes.c_double)

    val_ok = float(lib.fit_sq_multistart_lm_c(
        pts_c.ctypes.data_as(c_dp), len(pts_c), 1,
        init_pos.ctypes.data_as(c_dp), init_R.ctypes.data_as(c_dp),
        init_lsz.ctypes.data_as(c_dp), init_eps.ctypes.data_as(c_dp),
        1, 0.0, 0.10, math.log(0.005), math.log(0.20),
        0, 0.06, 0, 1, 0.002, 1.0, 5, 5, 0,
        out19.ctypes.data_as(c_dp),
    ))
    assert math.isfinite(val_ok) and np.all(np.isfinite(out19))

    for bad_has_tz, bad_taper, bad_up in ((2, 0, 1), (1, 2, 1), (1, 0, 2)):
        out_bad = np.zeros(19, dtype=np.float64)
        val = float(lib.fit_sq_multistart_lm_c(
            pts_c.ctypes.data_as(c_dp), len(pts_c), 1,
            init_pos.ctypes.data_as(c_dp), init_R.ctypes.data_as(c_dp),
            init_lsz.ctypes.data_as(c_dp), init_eps.ctypes.data_as(c_dp),
            bad_has_tz, 0.0, 0.10, math.log(0.005), math.log(0.20),
            bad_taper, 0.06, 0, bad_up, 0.002, 1.0, 5, 5, 0,
            out_bad.ctypes.data_as(c_dp),
        ))
        assert math.isnan(val)


def test_directional_support_radius_anisotropic_ellipsoid():
    """Astra P1-10 regression: exact directional support radius respects anisotropy & 3D rotation."""
    pytest.importorskip("mujoco")
    from nuxel.physai_bench import nuxel_directional_support_radius

    # 50 mm X, 30 mm Y, 40 mm Z ellipsoid centered at z=0.04
    ell = Nuxel("e0", np.array([0.0, 0.0, 0.04]), np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.050, 0.030, 0.040]), np.array([1.0, 1.0]))
    rx = nuxel_directional_support_radius(ell, np.array([1.0, 0.0]), 0.030, 0.050)
    ry = nuxel_directional_support_radius(ell, np.array([0.0, 1.0]), 0.030, 0.050)
    assert abs(rx - 0.050) < 0.0005
    assert abs(ry - 0.030) < 0.0005

    # Rotate 90 deg around Z: X and Y support radii must swap cleanly!
    q90 = np.array([math.cos(math.pi / 4.0), 0.0, 0.0, math.sin(math.pi / 4.0)])
    ell90 = Nuxel("e1", np.array([0.0, 0.0, 0.04]), q90, np.array([0.050, 0.030, 0.040]), np.array([1.0, 1.0]))
    rx90 = nuxel_directional_support_radius(ell90, np.array([1.0, 0.0]), 0.030, 0.050)
    ry90 = nuxel_directional_support_radius(ell90, np.array([0.0, 1.0]), 0.030, 0.050)
    assert abs(rx90 - 0.030) < 0.0005
    assert abs(ry90 - 0.050) < 0.0005


def test_real_ycb_env_strict_barrier_and_zero_leakage():
    """Astra P0-01 & P0-03 regression: zero 105 mm barrier overshoot across ALL 25 steps + zero GT/H leak."""
    pytest.importorskip("mujoco")
    from nuxel.physai_bench import (
        X_BARRIER,
        PerceivedVesselModel,
        PhysAIEpisodeSpec,
        RealYCBCavityGlideEnv,
        run_episode_controller,
    )

    cache_dir = Path(__file__).resolve().parents[1] / "results_v24_physai" / "gt_coacd_cache"
    if not (cache_dir / "manifest.json").exists():
        pytest.skip("GT YCB CoACD cache not built locally")

    spec = PhysAIEpisodeSpec(
        ep_id=0, obj_name="024_bowl", seed=101,
        yaw_true=0.4, y0_true=0.0,
        goal_xy=np.array([0.24, 0.0]),
        cam_bias_xy=np.array([0.007, -0.006]),
        mu_true=0.32, mass_true=0.25,
        f_prior_mean=6.0, f_prior_std=0.9, f_yield_true=5.8,
    )
    env = RealYCBCavityGlideEnv(cache_dir, "024_bowl", spec)

    # 1) Zero table mg force leak in free air
    env.teleport_ee_safe(np.array([-0.25, 0.0, 0.025]))
    ob_air = env.step_impedance(vx_cmd=0.0, vy_cmd=0.0, z_tgt=0.025, f_cap_xy=5.0)
    assert env.peak_ee_force_n == 0.0
    assert ob_air["ee_force_n"] < 0.25

    # 2) Astra P0-01: Aggressive +X drive MUST NEVER exceed X_BARRIER = 105.000 mm on ANY frame (nor in retract!)
    env.teleport_ee_safe(np.array([0.05, 0.20, 0.025]))
    for _ in range(25):
        env.step_impedance(vx_cmd=1.2, vy_cmd=0.0, z_tgt=0.025, f_cap_xy=10.0)
        assert float(env.data.qpos[env._ee_jx]) <= X_BARRIER + 1e-6
        assert float(env.data.xpos[env._ee_bid, 0]) <= X_BARRIER + 1e-6
    env.step_impedance(vx_cmd=0.8, vy_cmd=0.0, z_tgt=0.025, f_cap_xy=8.0, retract=True)
    assert float(env.data.qpos[env._ee_jx]) <= X_BARRIER + 1e-6
    assert env.max_ee_x_m <= X_BARRIER + 1e-6

    # 3) Astra P0-03: Blinding true_vessel_xy, true_vessel_vxy AND poisoning env.H=NaN during non-oracle controllers
    perc = PerceivedVesselModel(
        rep_name="Real2Nuxel_Fast",
        cavity_center_vis_xy=np.array([0.007, -0.006]),
        r_outer_push=0.068, r_touch_x=0.068, r_touch_y=0.068,
        z_push=0.020, height_m=0.055,
        internal_sim_cavity_ok=True, internal_outcome_tag="CAUGHT", internal_marble_z_mm=16.0,
        clean_x_side=-1.0, clean_y_side=1.0, fit_ms=100.0, bytes_size=230,
    )
    orig_measure = env._measure_obs

    def _blinded(f_val: float):
        d = orig_measure(f_val)
        d.pop("true_vessel_xy", None)
        d.pop("true_vessel_vxy", None)
        return d

    orig_H = env.H
    env._measure_obs = _blinded
    for mode in ("prior_only", "phys_only", "joint_id"):
        env.reset()
        # Poison env.H during control, restore right before settle_and_drop_marble via wrapper
        orig_settle = env.settle_and_drop_marble

        def _restore_and_settle(*a, _os=orig_settle, **kw):
            env.H = orig_H
            return _os(*a, **kw)

        env.H = float("nan")
        env.settle_and_drop_marble = _restore_and_settle
        res = run_episode_controller(env, perc, mode=mode)
        env.settle_and_drop_marble = orig_settle
        assert res["max_ee_x_mm"] <= X_BARRIER * 1000.0 + 0.01
        assert math.isfinite(res["final_center_err_mm"])


def test_bottomless_vessel_rejected_in_suite_b():
    """Astra P0-02 regression: 16-wall bottomless cylinder ring resting on table MUST NOT pass containment."""
    mujoco = pytest.importorskip("mujoco")
    from nuxel.physai_bench import G_ACCEL, MARBLE_RADIUS, SIM_DT, PhysAIEpisodeSpec, RealYCBCavityGlideEnv

    # Construct a 16-wall bottomless hollow ring directly in MuJoCo 4.1 (zero floor geoms!)
    walls = []
    r_ring, H_ring = 0.040, 0.070
    for i in range(16):
        ang = 2.0 * math.pi * i / 16.0
        wx, wy = r_ring * math.cos(ang), r_ring * math.sin(ang)
        q = [math.cos(0.5 * ang), 0.0, 0.0, math.sin(0.5 * ang)]
        walls.append(
            f'<geom name="yg{i}" type="box" pos="{wx:.5f} {wy:.5f} {0.5*H_ring:.5f}" '
            f'quat="{q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}" size="0.004 0.010 {0.5*H_ring:.5f}" '
            f'friction="0.45 0.001 0.0001"/>'
        )
    xml = f"""<mujoco model="bottomless_ring">
  <option timestep="{SIM_DT}" gravity="0 0 -{G_ACCEL}" integrator="implicitfast" cone="elliptic"/>
  <worldbody>
    <geom name="table" type="plane" size="2 2 0.1" friction="0.45 0.001 0.0001"/>
    <body name="vessel" pos="0.20 0.0 0.0006">
      <freejoint name="vessel_j"/>
      <inertial pos="0 0 0.035" mass="0.15" diaginertia="0.0004 0.0004 0.0004"/>
      {"".join(walls)}
    </body>
    <body name="ee_tip" pos="0 0 0">
      <joint name="ee_jx" type="slide" axis="1 0 0" limited="true" range="-0.55 0.105"/>
      <joint name="ee_jy" type="slide" axis="0 1 0"/>
      <joint name="ee_jz" type="slide" axis="0 0 1"/>
      <joint name="ee_jzrot" type="hinge" axis="0 0 1"/>
      <inertial pos="0 0 0" mass="0.10" diaginertia="0.004 0.004 0.004"/>
      <geom name="ee_g" type="box" size="0.006 0.022 0.008"/>
    </body>
    <body name="marble" pos="-1.5 -1.5 0.02">
      <freejoint name="marble_j"/>
      <geom name="marble_g" type="sphere" size="{MARBLE_RADIUS}" mass="0.015" friction="0.42 0.002 0.0001"/>
    </body>
  </worldbody>
</mujoco>"""
    env = object.__new__(RealYCBCavityGlideEnv)
    env.spec = PhysAIEpisodeSpec(
        ep_id=0, obj_name="ring", seed=1, yaw_true=0.0, y0_true=0.0,
        goal_xy=np.array([0.20, 0.0]), cam_bias_xy=np.zeros(2),
        mu_true=0.45, mass_true=0.15, f_prior_mean=6.0, f_prior_std=0.9, f_yield_true=6.0,
    )
    env.H = H_ring
    env.obj_meta = {"rim_radius_m": r_ring}
    env.model = mujoco.MjModel.from_xml_string(xml)
    env.data = mujoco.MjData(env.model)
    env._v_bid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "vessel")
    env._ee_bid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "ee_tip")
    env._m_bid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "marble")
    env._ee_gid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, "ee_g")
    env._table_gid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, "table")
    env._m_gid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, "marble_g")
    env._v_gids = {g for g in range(env.model.ngeom) if int(env.model.geom_bodyid[g]) == env._v_bid}
    env._ee_jx = int(env.model.jnt_qposadr[mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, "ee_jx")])
    env._ee_jy = int(env.model.jnt_qposadr[mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, "ee_jy")])
    env._ee_jz = int(env.model.jnt_qposadr[mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, "ee_jz")])
    env._ee_jrot = int(env.model.jnt_qposadr[mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, "ee_jzrot")])
    env._ee_vx = int(env.model.jnt_dofadr[mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, "ee_jx")])
    env._ee_vy = int(env.model.jnt_dofadr[mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, "ee_jy")])
    env._ee_vz = int(env.model.jnt_dofadr[mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, "ee_jz")])
    env._ee_vrot = int(env.model.jnt_dofadr[mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, "ee_jzrot")])
    env._m_qadr = int(env.model.jnt_qposadr[mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, "marble_j")])
    env._m_vadr = int(env.model.jnt_dofadr[mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, "marble_j")])
    env._v_vadr = int(env.model.jnt_dofadr[mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, "vessel_j")])
    env.peak_ee_force_n = 0.0
    env.peak_tilt_deg = 0.0
    env.max_ee_x_m = -0.35
    env.crushed = False
    env.tipped = False
    env._ee_target_yaw = 0.0

    res = env.settle_and_drop_marble(drop_xy=np.array([0.20, 0.0]))
    assert res["marble_contained"] is False
    assert res["exec_success"] is False
    assert res["down_ray_hit_vessel"] is False
    assert res["marble_touches_table"] is True


def test_inactive_gap_contact_rejected_in_suite_b():
    """Astra Round 2 P0-02 regression: bouncing marble with inactive (exclude=1, efc_address=-1) gap plate MUST fail."""
    mujoco = pytest.importorskip("mujoco")
    from nuxel.physai_bench import G_ACCEL, MARBLE_RADIUS, SIM_DT, PhysAIEpisodeSpec, RealYCBCavityGlideEnv

    walls = []
    r_ring, H_ring = 0.040, 0.070
    for i in range(16):
        ang = 2.0 * math.pi * i / 16.0
        wx, wy = r_ring * math.cos(ang), r_ring * math.sin(ang)
        q = [math.cos(0.5 * ang), 0.0, 0.0, math.sin(0.5 * ang)]
        walls.append(
            f'<geom name="yg{i}" type="box" pos="{wx:.5f} {wy:.5f} {0.5*H_ring:.5f}" '
            f'quat="{q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}" size="0.004 0.010 {0.5*H_ring:.5f}" '
            f'friction="0.45 0.001 0.0001"/>'
        )
    # Exact Astra Round 2 counterexample plate: gap="0.010" creates inactive contact while marble is 7.58mm airborne!
    walls.append(
        '<geom name="plate" type="box" pos="0 0 0.005" size="0.026 0.026 0.004" '
        'gap="0.010" priority="1" solref="0.006 0.252"/>'
    )
    xml = f"""<mujoco model="inactive_gap_plate">
  <option timestep="{SIM_DT}" gravity="0 0 -{G_ACCEL}" integrator="implicitfast" cone="elliptic"/>
  <worldbody>
    <geom name="table" type="plane" size="2 2 0.1" friction="0.45 0.001 0.0001"/>
    <body name="vessel" pos="0.20 0.0 0.0006">
      <freejoint name="vessel_j"/>
      <inertial pos="0 0 0.035" mass="0.15" diaginertia="0.0004 0.0004 0.0004"/>
      {"".join(walls)}
    </body>
    <body name="ee_tip" pos="0 0 0">
      <joint name="ee_jx" type="slide" axis="1 0 0" limited="true" range="-0.55 0.105"/>
      <joint name="ee_jy" type="slide" axis="0 1 0"/>
      <joint name="ee_jz" type="slide" axis="0 0 1"/>
      <joint name="ee_jzrot" type="hinge" axis="0 0 1"/>
      <inertial pos="0 0 0" mass="0.10" diaginertia="0.004 0.004 0.004"/>
      <geom name="ee_g" type="box" size="0.006 0.022 0.008"/>
    </body>
    <body name="marble" pos="-1.5 -1.5 0.02">
      <freejoint name="marble_j"/>
      <geom name="marble_g" type="sphere" size="{MARBLE_RADIUS}" mass="0.015" friction="0.42 0.002 0.0001"/>
    </body>
  </worldbody>
</mujoco>"""
    env = object.__new__(RealYCBCavityGlideEnv)
    env.spec = PhysAIEpisodeSpec(
        ep_id=0, obj_name="gap_ring", seed=1, yaw_true=0.0, y0_true=0.0,
        goal_xy=np.array([0.20, 0.0]), cam_bias_xy=np.zeros(2),
        mu_true=0.45, mass_true=0.15, f_prior_mean=6.0, f_prior_std=0.9, f_yield_true=6.0,
    )
    env.H = H_ring
    env.obj_meta = {"rim_radius_m": r_ring}
    env.model = mujoco.MjModel.from_xml_string(xml)
    env.data = mujoco.MjData(env.model)
    env._v_bid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "vessel")
    env._ee_bid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "ee_tip")
    env._m_bid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "marble")
    env._ee_gid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, "ee_g")
    env._table_gid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, "table")
    env._m_gid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, "marble_g")
    env._v_gids = {g for g in range(env.model.ngeom) if int(env.model.geom_bodyid[g]) == env._v_bid}
    env._ee_jx = int(env.model.jnt_qposadr[mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, "ee_jx")])
    env._ee_jy = int(env.model.jnt_qposadr[mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, "ee_jy")])
    env._ee_jz = int(env.model.jnt_qposadr[mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, "ee_jz")])
    env._ee_jrot = int(env.model.jnt_qposadr[mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, "ee_jzrot")])
    env._ee_vx = int(env.model.jnt_dofadr[mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, "ee_jx")])
    env._ee_vy = int(env.model.jnt_dofadr[mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, "ee_jy")])
    env._ee_vz = int(env.model.jnt_dofadr[mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, "ee_jz")])
    env._ee_vrot = int(env.model.jnt_dofadr[mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, "ee_jzrot")])
    env._m_qadr = int(env.model.jnt_qposadr[mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, "marble_j")])
    env._m_vadr = int(env.model.jnt_dofadr[mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, "marble_j")])
    env._v_vadr = int(env.model.jnt_dofadr[mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, "vessel_j")])
    env.peak_ee_force_n = 0.0
    env.peak_tilt_deg = 0.0
    env.max_ee_x_m = -0.35
    env.crushed = False
    env.tipped = False
    env._ee_target_yaw = 0.0

    res = env.settle_and_drop_marble(drop_xy=np.array([0.20, 0.0]))
    assert res["marble_touches_vessel"] is False
    assert res["marble_active_contact_count"] == 0
    assert res["marble_active_upward_contact_count"] == 0
    assert res["marble_contained"] is False
    assert res["exec_success"] is False

    # Astra Round 4 P0-02 Suite B side-clamp counterexample: two vertical friction clamps hold the marble 9.4 mm
    # above the gap plate with active lateral contacts (n_z ~ 0) and ZERO upward support; MUST be rejected!
    walls_clamp = list(walls)
    walls_clamp.append(
        '<geom name="clamp_l" type="box" pos="-0.0095 0 0.020" size="0.002 0.016 0.014" '
        'friction="0.45 0.001 0.0001" solref="0.005 1"/>'
    )
    walls_clamp.append(
        '<geom name="clamp_r" type="box" pos="0.0095 0 0.020" size="0.002 0.016 0.014" '
        'friction="0.45 0.001 0.0001" solref="0.005 1"/>'
    )
    xml_clamp = xml.replace("".join(walls), "".join(walls_clamp))
    env_c = object.__new__(RealYCBCavityGlideEnv)
    env_c.spec = env.spec
    env_c.H = H_ring
    env_c.obj_meta = {"rim_radius_m": r_ring}
    env_c.model = mujoco.MjModel.from_xml_string(xml_clamp)
    env_c.data = mujoco.MjData(env_c.model)
    env_c._v_bid = mujoco.mj_name2id(env_c.model, mujoco.mjtObj.mjOBJ_BODY, "vessel")
    env_c._ee_bid = mujoco.mj_name2id(env_c.model, mujoco.mjtObj.mjOBJ_BODY, "ee_tip")
    env_c._m_bid = mujoco.mj_name2id(env_c.model, mujoco.mjtObj.mjOBJ_BODY, "marble")
    env_c._ee_gid = mujoco.mj_name2id(env_c.model, mujoco.mjtObj.mjOBJ_GEOM, "ee_g")
    env_c._table_gid = mujoco.mj_name2id(env_c.model, mujoco.mjtObj.mjOBJ_GEOM, "table")
    env_c._m_gid = mujoco.mj_name2id(env_c.model, mujoco.mjtObj.mjOBJ_GEOM, "marble_g")
    env_c._v_gids = {g for g in range(env_c.model.ngeom) if int(env_c.model.geom_bodyid[g]) == env_c._v_bid}
    env_c._ee_jx = int(env_c.model.jnt_qposadr[mujoco.mj_name2id(env_c.model, mujoco.mjtObj.mjOBJ_JOINT, "ee_jx")])
    env_c._ee_jy = int(env_c.model.jnt_qposadr[mujoco.mj_name2id(env_c.model, mujoco.mjtObj.mjOBJ_JOINT, "ee_jy")])
    env_c._ee_jz = int(env_c.model.jnt_qposadr[mujoco.mj_name2id(env_c.model, mujoco.mjtObj.mjOBJ_JOINT, "ee_jz")])
    env_c._ee_jrot = int(env_c.model.jnt_qposadr[mujoco.mj_name2id(env_c.model, mujoco.mjtObj.mjOBJ_JOINT, "ee_jzrot")])
    env_c._ee_vx = int(env_c.model.jnt_dofadr[mujoco.mj_name2id(env_c.model, mujoco.mjtObj.mjOBJ_JOINT, "ee_jx")])
    env_c._ee_vy = int(env_c.model.jnt_dofadr[mujoco.mj_name2id(env_c.model, mujoco.mjtObj.mjOBJ_JOINT, "ee_jy")])
    env_c._ee_vz = int(env_c.model.jnt_dofadr[mujoco.mj_name2id(env_c.model, mujoco.mjtObj.mjOBJ_JOINT, "ee_jz")])
    env_c._ee_vrot = int(env_c.model.jnt_dofadr[mujoco.mj_name2id(env_c.model, mujoco.mjtObj.mjOBJ_JOINT, "ee_jzrot")])
    env_c._m_qadr = int(env_c.model.jnt_qposadr[mujoco.mj_name2id(env_c.model, mujoco.mjtObj.mjOBJ_JOINT, "marble_j")])
    env_c._m_vadr = int(env_c.model.jnt_dofadr[mujoco.mj_name2id(env_c.model, mujoco.mjtObj.mjOBJ_JOINT, "marble_j")])
    env_c._v_vadr = int(env_c.model.jnt_dofadr[mujoco.mj_name2id(env_c.model, mujoco.mjtObj.mjOBJ_JOINT, "vessel_j")])
    env_c.peak_ee_force_n = 0.0
    env_c.peak_tilt_deg = 0.0
    env_c.max_ee_x_m = -0.35
    env_c.crushed = False
    env_c.tipped = False
    env_c._ee_target_yaw = 0.0

    res_c = env_c.settle_and_drop_marble(drop_xy=np.array([0.20, 0.0]))
    assert res_c["marble_active_contact_count"] >= 1
    assert res_c["marble_active_upward_contact_count"] == 0
    assert res_c["marble_contained"] is False
    assert res_c["exec_success"] is False

    # Astra Round 4 NEW-P1-13 dynamic Suite A counterexample: assert precondition that frozen ray-fallback
    # evaluator `_evaluate_mujoco_marble_containment` WOULD falsely accept a hovering frame, while strict
    # `_classify_suite_a_outcome` rejects it cleanly!
    from nuxel.physai_bench import _classify_suite_a_outcome
    from nuxel.real_fit import _evaluate_mujoco_marble_containment

    walls_a = [w for w in walls[:-1]]
    walls_a.append(
        '<geom name="plate" type="box" pos="0 0 0.005" size="0.026 0.026 0.004" '
        'gap="0.010" priority="1" solref="0.006 0.186"/>'
    )
    xml_a = f"""<mujoco model="suite_a_hover_counterexample">
  <compiler balanceinertia="true" angle="radian"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic"/>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 0.1" friction="0.45 0.005 0.0001" solref="0.004 1.0" solimp="0.95 0.99 0.001"/>
    <body name="vessel" pos="0 0 0.001">
      <freejoint/>
      <inertial pos="0 0 0.035" quat="1 0 0 0" mass="0.15" diaginertia="0.0004 0.0004 0.0004"/>
      {"".join(walls_a)}
    </body>
    <body name="marble" pos="0 0 0.12133">
      <freejoint/>
      <geom name="m_g" type="sphere" size="{MARBLE_RADIUS}" mass="0.015" friction="0.45 0.005 0.0001" solref="0.004 1.0" solimp="0.95 0.99 0.001"/>
    </body>
  </worldbody>
</mujoco>"""
    ma = mujoco.MjModel.from_xml_string(xml_a)
    da = mujoco.MjData(ma)
    vb_a = mujoco.mj_name2id(ma, mujoco.mjtObj.mjOBJ_BODY, "vessel")
    mb_a = mujoco.mj_name2id(ma, mujoco.mjtObj.mjOBJ_BODY, "marble")
    found_hover_precondition = False
    for step_i in range(600):
        mujoco.mj_step(ma, da)
        if step_i >= 450:
            old_cont, _, _ = _evaluate_mujoco_marble_containment(ma, da, vb_a, mb_a, MARBLE_RADIUS)
            ev_a = _classify_suite_a_outcome(ma, da, vb_a, mb_a, MARBLE_RADIUS, (0.0, 0.0))
            if old_cont and ev_a["marble_active_contact_count"] == 0:
                found_hover_precondition = True
                assert ev_a["marble_active_upward_contact_count"] == 0
                assert ev_a["marble_contained"] is False
                assert ev_a["outcome_tag"] != "CAUGHT"
                break
    assert found_hover_precondition is True


def test_unified_suite_a_mujoco_protocol_parity():
    """Astra Round 3 P1-04 regression: identical (30,40,50)mm box gives identical compiled MjModel, sphere geom & 3D marble pos."""
    mujoco = pytest.importorskip("mujoco")
    from nuxel.physai_bench import MARBLE_RADIUS, eval_nuxel_body_in_mujoco, eval_parts_in_mujoco

    hs = np.array([0.030, 0.040, 0.050], dtype=np.float64)
    center = np.array([0.0, 0.0, 0.050], dtype=np.float64)
    nux_box = NuxelBody(
        "box_ref", "rigid",
        [Nuxel("b0", center.copy(), np.array([1.0, 0.0, 0.0, 0.0]), hs.copy(), np.array([0.1, 0.1]))],
    )

    captured = []
    orig_from_xml = mujoco.MjModel.from_xml_string

    def _cap(xml_s: str):
        m = orig_from_xml(xml_s)
        captured.append(m)
        return m

    mujoco.MjModel.from_xml_string = _cap
    try:
        ev_parts = eval_parts_in_mujoco([(center, hs)], mass_kg=0.118, drop_xy=(0.0, 0.0))
        ev_nuxel = eval_nuxel_body_in_mujoco(nux_box, mass_kg=0.118)
    finally:
        mujoco.MjModel.from_xml_string = orig_from_xml

    mp, mn = captured
    assert mp.opt.timestep == mn.opt.timestep
    assert mp.opt.integrator == mn.opt.integrator
    assert mp.opt.cone == mn.opt.cone
    assert np.allclose(mp.opt.gravity, mn.opt.gravity, atol=1e-12)
    for nm_p, nm_n in (("vessel", "box_ref"), ("marble", "marble")):
        bp = mujoco.mj_name2id(mp, mujoco.mjtObj.mjOBJ_BODY, nm_p)
        bn = mujoco.mj_name2id(mn, mujoco.mjtObj.mjOBJ_BODY, nm_n)
        assert np.allclose(mp.body_mass[bp], mn.body_mass[bn], atol=1e-12)
        assert np.allclose(mp.body_inertia[bp], mn.body_inertia[bn], atol=1e-12)
        assert np.allclose(mp.body_iquat[bp], mn.body_iquat[bn], atol=1e-12)
    # Verify marble geom type (sphere) and size match identically!
    gp_m = next(g for g in range(mp.ngeom) if int(mp.geom_bodyid[g]) == mujoco.mj_name2id(mp, mujoco.mjtObj.mjOBJ_BODY, "marble"))
    gn_m = next(g for g in range(mn.ngeom) if int(mn.geom_bodyid[g]) == mujoco.mj_name2id(mn, mujoco.mjtObj.mjOBJ_BODY, "marble"))
    assert int(mp.geom_type[gp_m]) == int(mn.geom_type[gn_m]) == int(mujoco.mjtGeom.mjGEOM_SPHERE)
    assert np.allclose(mp.geom_size[gp_m], mn.geom_size[gn_m], atol=1e-12)
    assert abs(float(mp.geom_size[gp_m, 0]) - MARBLE_RADIUS) < 1e-12
    for m_i in (mp, mn):
        for g in range(m_i.ngeom):
            assert np.allclose(m_i.geom_friction[g], [0.45, 0.005, 0.0001], atol=1e-12)
            assert np.allclose(m_i.geom_solref[g], [0.004, 1.0], atol=1e-12)
            assert np.allclose(m_i.geom_solimp[g][:3], [0.95, 0.99, 0.001], atol=1e-12)
            assert int(m_i.geom_priority[g]) == 0
    assert abs(ev_parts["marble_z_mm"] - ev_nuxel["marble_z_mm"]) < 1e-5
    assert abs(ev_parts["marble_r_mm"] - ev_nuxel["marble_r_mm"]) < 1e-5
    assert ev_parts["outcome_tag"] == ev_nuxel["outcome_tag"]
    assert ev_parts["marble_active_contact_count"] == ev_nuxel["marble_active_contact_count"] >= 1

    # Astra Round 4 P1-04 multi-primitive stacked box parity: overall-AABB inertia MUST match identically!
    hs_half = np.array([0.030, 0.040, 0.025], dtype=np.float64)
    c_bot = np.array([0.0, 0.0, 0.025], dtype=np.float64)
    c_top = np.array([0.0, 0.0, 0.075], dtype=np.float64)
    nux_stack = NuxelBody(
        "box_stack", "rigid",
        [
            Nuxel("b0", c_bot.copy(), np.array([1.0, 0.0, 0.0, 0.0]), hs_half.copy(), np.array([0.1, 0.1])),
            Nuxel("b1", c_top.copy(), np.array([1.0, 0.0, 0.0, 0.0]), hs_half.copy(), np.array([0.1, 0.1])),
        ],
    )
    cap2 = []

    def _cap2(xml_s: str):
        m = orig_from_xml(xml_s)
        cap2.append(m)
        return m

    mujoco.MjModel.from_xml_string = _cap2
    try:
        ev_p2 = eval_parts_in_mujoco([(c_bot, hs_half), (c_top, hs_half)], mass_kg=0.118, drop_xy=(0.0, 0.0))
        ev_n2 = eval_nuxel_body_in_mujoco(nux_stack, mass_kg=0.118)
    finally:
        mujoco.MjModel.from_xml_string = orig_from_xml

    mp2, mn2 = cap2
    bp2 = mujoco.mj_name2id(mp2, mujoco.mjtObj.mjOBJ_BODY, "vessel")
    bn2 = mujoco.mj_name2id(mn2, mujoco.mjtObj.mjOBJ_BODY, "box_stack")
    assert np.allclose(mp2.body_inertia[bp2], mn2.body_inertia[bn2], atol=1e-12)
    assert np.allclose(mp2.body_iquat[bp2], mn2.body_iquat[bn2], atol=1e-12)
    assert abs(ev_p2["marble_z_mm"] - ev_n2["marble_z_mm"]) < 1e-5
    assert abs(ev_p2["marble_r_mm"] - ev_n2["marble_r_mm"]) < 1e-5

    # Astra Round 5 P1-04 rotated equivalence: 90-deg Z-rotated (40,30,25) stacked boxes have identical world geometry,
    # world inertia tensor, world COM, and off-center (15,10)mm marble drop endpoint to unrotated Parts!
    q90 = np.array([math.cos(math.pi / 4.0), 0.0, 0.0, math.sin(math.pi / 4.0)], dtype=np.float64)
    hs_rot = np.array([0.040, 0.030, 0.025], dtype=np.float64)
    nux_rot = NuxelBody(
        "box_rot", "rigid",
        [
            Nuxel("b0", c_bot.copy(), q90.copy(), hs_rot.copy(), np.array([0.1, 0.1])),
            Nuxel("b1", c_top.copy(), q90.copy(), hs_rot.copy(), np.array([0.1, 0.1])),
        ],
    )
    cap3 = []

    def _cap3(xml_s: str):
        m = orig_from_xml(xml_s)
        cap3.append(m)
        return m

    mujoco.MjModel.from_xml_string = _cap3
    try:
        ev_pr = eval_parts_in_mujoco([(c_bot, hs_half), (c_top, hs_half)], mass_kg=0.118, drop_xy=(0.015, 0.010))
        ev_nr = eval_nuxel_body_in_mujoco(nux_rot, mass_kg=0.118, drop_xy=(0.015, 0.010))
        # Also verify NEW-P1-14: changing drop_xy MUST NOT move vessel COM!
        eval_parts_in_mujoco([(c_bot, hs_half), (c_top, hs_half)], mass_kg=0.118, drop_xy=(0.0, 0.0))
    finally:
        mujoco.MjModel.from_xml_string = orig_from_xml

    m_pr, m_nr, m_p0 = cap3
    d_pr, d_nr, d_p0 = mujoco.MjData(m_pr), mujoco.MjData(m_nr), mujoco.MjData(m_p0)
    mujoco.mj_forward(m_pr, d_pr)
    mujoco.mj_forward(m_nr, d_nr)
    mujoco.mj_forward(m_p0, d_p0)
    b_pr = mujoco.mj_name2id(m_pr, mujoco.mjtObj.mjOBJ_BODY, "vessel")
    b_nr = mujoco.mj_name2id(m_nr, mujoco.mjtObj.mjOBJ_BODY, "box_rot")
    b_p0 = mujoco.mj_name2id(m_p0, mujoco.mjtObj.mjOBJ_BODY, "vessel")
    # 1) World-frame COM & inertia tensor match across 90-deg rotation!
    assert np.allclose(d_pr.xipos[b_pr], d_nr.xipos[b_nr], atol=1e-12)
    R_ip = d_pr.ximat[b_pr].reshape(3, 3)
    R_in = d_nr.ximat[b_nr].reshape(3, 3)
    I_wp = R_ip @ np.diag(m_pr.body_inertia[b_pr]) @ R_ip.T
    I_wn = R_in @ np.diag(m_nr.body_inertia[b_nr]) @ R_in.T
    assert np.allclose(I_wp, I_wn, atol=1e-12)
    assert abs(ev_pr["marble_z_mm"] - ev_nr["marble_z_mm"]) < 1e-5
    assert abs(ev_pr["marble_r_mm"] - ev_nr["marble_r_mm"]) < 1e-5
    # 2) Vessel COM is strictly independent of drop_xy!
    assert np.allclose(d_pr.xipos[b_pr], d_p0.xipos[b_p0], atol=1e-12)
    assert np.allclose(m_pr.body_ipos[b_pr], m_p0.body_ipos[b_p0], atol=1e-12)


def test_voxel_exterior_surface_excludes_sealed_interior_cavity():
    """Astra Round 3 NEW-P1-11 regression: 6-connected exterior flood-fill excludes sealed interior cavity faces."""
    pytest.importorskip("mujoco")
    from nuxel.physai_bench import _sample_exposed_voxel_surface

    grid = np.ones((5, 5, 5), dtype=bool)
    grid[1:4, 1:4, 1:4] = False  # completely sealed 3x3x3 internal hollow cavity
    lo = np.zeros(3, dtype=np.float64)
    vox = 0.01
    pts = _sample_exposed_voxel_surface(grid, lo, vox, n_samples=2000, seed=42)
    assert pts.shape == (2000, 3)
    # Every single sampled point MUST lie on the outer 0..0.05 cube boundary (0 points inside!)
    on_outer_face = np.any((pts <= 1e-9) | (pts >= 0.05 - 1e-9), axis=1)
    assert int(np.sum(~on_outer_face)) == 0
