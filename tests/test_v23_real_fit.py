"""Unit & integration tests for Nuxel v2.3 Real-to-Nuxel (`nuxel/real_fit.py`)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nuxel import (
    MaterialBelief,
    Nuxel,
    NuxelBody,
    make_hollow_vessel,
)
from nuxel.real_fit import (
    RealFitConfig,
    chamfer_distance_and_fscore,
    fit_obb_baseline,
    fit_real_pointcloud_to_nuxel,
    sample_body_surface,
    simulate_rgbd_scan_from_mesh,
    verify_mujoco_convex_hull_marble,
    verify_mujoco_rest_and_marble,
)


def test_1_noisy_cluttered_box_beats_raw_l2():
    """Real-to-Nuxel must suppress 20% flying clutter where naive L2 blows up."""
    rng = np.random.default_rng(42)
    gt_body = NuxelBody(
        "gt_box",
        "rigid",
        [Nuxel("p0", np.array([0.02, -0.01, 0.08]), np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.05, 0.08, 0.08]), np.array([0.15, 0.15]))],
    )
    gt_surf = sample_body_surface(gt_body, n_points=1024, seed=1)
    # Add realistic depth jitter + 22% peripheral clutter wall/flying pixels
    noisy = gt_surf + rng.normal(0.0, 0.002, size=gt_surf.shape)
    clutter = np.column_stack([
        rng.uniform(-0.28, 0.28, size=280),
        rng.uniform(-0.28, 0.28, size=280),
        rng.uniform(-0.02, 0.26, size=280),
    ])
    pts_in = np.vstack([noisy, clutter])

    res_l2 = fit_real_pointcloud_to_nuxel(pts_in, config=RealFitConfig(mode="raw_l2", seed=0))
    res_r2n = fit_real_pointcloud_to_nuxel(pts_in, config=RealFitConfig(mode="single", seed=0))

    m_l2 = chamfer_distance_and_fscore(sample_body_surface(res_l2.body, 1024, seed=2), gt_surf)
    m_r2n = chamfer_distance_and_fscore(sample_body_surface(res_r2n.body, 1024, seed=2), gt_surf)
    print(f"[T1] Cluttered Box CD: Raw_L2={m_l2['chamfer_mm']:.2f}mm  Real2Nuxel={m_r2n['chamfer_mm']:.2f}mm  time={res_r2n.fit_time_s*1000:.0f}ms")
    assert m_r2n["chamfer_mm"] < 7.0, f"Real2Nuxel CD too high: {m_r2n['chamfer_mm']:.2f}mm"
    assert m_r2n["chamfer_mm"] < m_l2["chamfer_mm"] * 0.55, f"Real2Nuxel did not clearly beat Raw_L2: {m_r2n['chamfer_mm']:.2f} vs {m_l2['chamfer_mm']:.2f}"


def test_2_hollow_cup_cavity_and_marble_drop_mujoco():
    """Open-top noisy cup must be recovered as hollow CSG and catch a falling marble in MuJoCo 4.1."""
    rng = np.random.default_rng(7)
    gt_cup = NuxelBody(
        "gt_cup",
        "rigid",
        [
            Nuxel("outer", np.array([0.0, 0.0, 0.05]), np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.045, 0.045, 0.05]), np.array([0.15, 1.0]), sign=1, level=0),
            Nuxel("cav", np.array([0.0, 0.0, 0.059]), np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.039, 0.039, 0.051]), np.array([0.15, 1.0]), sign=-1, level=1, parent_pid="outer"),
        ],
    )
    gt_surf = sample_body_surface(gt_cup, n_points=1200, seed=3)
    noisy = gt_surf + rng.normal(0.0, 0.0015, size=gt_surf.shape)
    res_cup = fit_real_pointcloud_to_nuxel(
        noisy,
        camera_origins=None,
        table_z=0.0,
        config=RealFitConfig(mode="adaptive", detect_cavity=True, seed=0),
    )
    res_obb = fit_obb_baseline(noisy, denoise_sor=True, table_z=0.0)
    mj_cup = verify_mujoco_rest_and_marble(res_cup.body, is_hollow_test=True)
    mj_obb = verify_mujoco_rest_and_marble(res_obb.body, is_hollow_test=True)
    print(f"[T2] Hollow Cup: has_cavity={res_cup.has_cavity} n_prims={res_cup.n_primitives} "
          f"MuJoCo_marble_contained: Real2Nuxel={mj_cup['marble_contained']} (z={mj_cup['marble_z_mm']:.1f}mm / top={mj_cup['vessel_top_mm']:.1f}mm) "
          f"OBB={mj_obb['marble_contained']}")
    assert res_cup.has_cavity, "Failed to detect open-mouth cavity on noisy cup"
    assert mj_cup["compiled"] and mj_cup["stable"], f"Cup failed MuJoCo rest stability: {mj_cup}"
    assert mj_cup["marble_contained"], f"Marble did not land inside hollow Nuxel cup: {mj_cup}"
    assert not mj_obb["marble_contained"], "OBB should not contain marble"


def test_3_solid_cylinder_zero_false_positive_cavity():
    """A closed solid soup can must NOT trigger a false-positive cavity."""
    rng = np.random.default_rng(11)
    gt_can = NuxelBody(
        "gt_can",
        "rigid",
        [Nuxel("p0", np.array([0.0, 0.0, 0.05]), np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.035, 0.035, 0.050]), np.array([0.15, 1.0]))],
    )
    gt_surf = sample_body_surface(gt_can, n_points=1024, seed=5)
    noisy = gt_surf + rng.normal(0.0, 0.0015, size=gt_surf.shape)
    res_can = fit_real_pointcloud_to_nuxel(
        noisy,
        camera_origins=None,
        table_z=0.0,
        config=RealFitConfig(mode="adaptive", detect_cavity=True, seed=0),
    )
    print(f"[T3] Solid Can: has_cavity={res_can.has_cavity} n_prims={res_can.n_primitives} rmse={res_can.inlier_rmse_m*1000:.2f}mm")
    assert not res_can.has_cavity, "False-positive cavity detected on closed solid cylinder!"
    assert res_can.inlier_rmse_m * 1000.0 < 4.5


def test_4_real_ycb_bowl_and_mug_if_available():
    """End-to-end test on real laser-scanned YCB 024_bowl & 025_mug when YCB assets are mounted."""
    ycb_root = Path("/media/hznu-303/sde/xfy/physbelief_franka/assets/ycb_habitat/meshes")
    if not ycb_root.exists():
        try:
            import pytest
            pytest.skip("YCB assets not mounted locally — server-only test")
        except ImportError:
            print("[T4] YCB assets not mounted locally — skipping server-only real YCB check.")
            return
    import contextlib, io, trimesh

    for obj in ("024_bowl", "025_mug", "065-e_cups"):
        glb = ycb_root / obj / "google_16k" / "textured.glb"
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            mesh = trimesh.load(str(glb), force="mesh")
        mesh.apply_translation([0.0, 0.0, -float(mesh.bounds[0, 2])])
        pts, cams = simulate_rgbd_scan_from_mesh(mesh, seed=101)
        res = fit_real_pointcloud_to_nuxel(
            pts,
            camera_origins=cams,
            table_z=0.0,
            body_id=f"ycb_{obj}",
            config=RealFitConfig(mode="adaptive", detect_cavity=True, seed=0),
        )
        gt_pts, _ = trimesh.sample.sample_surface(mesh, 1500, seed=7)
        metrics = chamfer_distance_and_fscore(sample_body_surface(res.body, 1500, seed=7), gt_pts)
        mj = verify_mujoco_rest_and_marble(res.body, is_hollow_test=True)
        print(
            f"[T4] Real YCB {obj:10s}: cavity={res.has_cavity} K={res.n_primitives} "
            f"CD={metrics['chamfer_mm']:.2f}mm F@10mm={metrics['fscore_10mm']:.1f}% "
            f"marble={mj['marble_contained']} time={res.fit_time_s*1000:.0f}ms"
        )
        assert res.has_cavity, f"Missed real YCB hollow cavity on {obj}!"
        assert mj["compiled"] and mj["sim_valid"] and mj["marble_contained"], f"MuJoCo marble test failed on {obj}: {mj}"


def test_5_astra_counterexamples_rotation_translation_and_convex_hull():
    """Verify rotation-invariant marble containment, translation-invariant sim_valid, and real ConvexHull MuJoCo."""
    # 1. Astra P0-6 counterexample: two identical world-space solid flat boxes parameterized with different local Z!
    box_a = NuxelBody(
        "solid_a", "rigid",
        [Nuxel("p0", np.array([0.0, 0.0, 0.020]), np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.04, 0.08, 0.02]), np.array([0.14, 0.14]))],
    )
    # Rotate +90 deg around X -> local Z becomes world -Y, local Y (0.02) becomes world Z! Same physical box!
    q_rx90 = np.array([np.cos(np.pi / 4.0), np.sin(np.pi / 4.0), 0.0, 0.0])
    box_b = NuxelBody(
        "solid_b", "rigid",
        [Nuxel("p0", np.array([0.0, 0.0, 0.020]), q_rx90, np.array([0.04, 0.02, 0.08]), np.array([0.14, 0.14]))],
    )
    mj_a = verify_mujoco_rest_and_marble(box_a, is_hollow_test=True)
    mj_b = verify_mujoco_rest_and_marble(box_b, is_hollow_test=True)
    print(f"[T5a] Rotated solid box counterexample: A={mj_a['marble_contained']} (top={mj_a['vessel_top_mm']:.1f}mm) B={mj_b['marble_contained']} (top={mj_b['vessel_top_mm']:.1f}mm)")
    assert not mj_a["marble_contained"] and not mj_b["marble_contained"], f"False positive marble containment on solid box: {mj_a} | {mj_b}"

    # 2. Astra P1-3.10 counterexample: identical static box at x=0 vs x=3.1m must give identical sim_valid=True!
    box_far = NuxelBody(
        "solid_far", "rigid",
        [Nuxel("p0", np.array([3.1, -2.5, 0.04]), np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.05, 0.05, 0.04]), np.array([0.14, 0.14]))],
    )
    mj_far = verify_mujoco_rest_and_marble(box_far, is_hollow_test=False)
    print(f"[T5b] Translation-invariant sim_valid at x=3.1m: sim_valid={mj_far['sim_valid']} reason={mj_far['fail_reason']}")
    assert mj_far["compiled"] and mj_far["sim_valid"], f"Translation-invariance failed: {mj_far}"

    # 3. Astra Round 2 P0-6 open-step counterexample (equivalent 90-deg rotated multi-part open shelf, 3/4/5/6 mm base)
    for hz_mm in (3.0, 4.0, 5.0, 6.0):
        hz = hz_mm / 1000.0
        step_a = NuxelBody(
            f"open_step_a_{int(hz_mm)}", "rigid",
            [
                Nuxel("base", np.array([0.0, 0.0, hz]), np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.025, 0.160, hz]), np.array([0.14, 0.14])),
                Nuxel("lip", np.array([0.0, 0.145, 2.0 * hz + 0.015]), np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.025, 0.004, 0.015]), np.array([0.14, 0.14])),
            ],
        )
        step_b = NuxelBody(
            f"open_step_b_{int(hz_mm)}", "rigid",
            [
                Nuxel("base", np.array([0.0, 0.0, hz]), q_rx90, np.array([0.025, hz, 0.160]), np.array([0.14, 0.14])),
                Nuxel("lip", np.array([0.0, 0.145, 2.0 * hz + 0.015]), np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.025, 0.004, 0.015]), np.array([0.14, 0.14])),
            ],
        )
        mj_sa = verify_mujoco_rest_and_marble(step_a, is_hollow_test=True)
        mj_sb = verify_mujoco_rest_and_marble(step_b, is_hollow_test=True)
        assert not mj_sa["marble_contained"], f"Open step A ({hz_mm}mm) false-positive containment: {mj_sa}"
        assert not mj_sb["marble_contained"], f"Open step B ({hz_mm}mm) false-positive containment: {mj_sb}"
        assert mj_sa["marble_contained"] == mj_sb["marble_contained"]
    print("[T5c] Astra Round-2 open-step + rotated equivalent representation (3/4/5/6mm): ALL False & strictly invariant!")

    # 4. Astra Round 3 P0-6 Counterexamples A & B: Open U-channel & 320mm Open-Ended Tunnel across arbitrary yaw angles!
    def _rot_z_body(body: NuxelBody, yaw_deg: float) -> NuxelBody:
        th = np.deg2rad(yaw_deg)
        c, s = float(np.cos(th)), float(np.sin(th))
        Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        qz = np.array([np.cos(0.5 * th), 0.0, 0.0, np.sin(0.5 * th)])
        b2 = body.clone()
        b2.id = f"{body.id}_yaw{str(yaw_deg).replace('.', 'p')}"
        for p in b2.nuxels:
            p.pos = Rz @ np.asarray(p.pos, dtype=np.float64)
            # q_new = qz * p.quat
            w1, x1, y1, z1 = qz
            w2, x2, y2, z2 = p.quat
            p.quat = np.array([
                w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            ])
        return b2

    # Counterexample A: Open U-channel (40mm front mouth > 16mm marble)
    u_channel = NuxelBody(
        "u_channel", "rigid",
        [
            Nuxel("base", np.array([0.0, 0.0, 0.006]), np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.060, 0.030, 0.006]), np.array([0.14, 0.14])),
            Nuxel("w_l", np.array([0.0, 0.025, 0.027]), np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.060, 0.005, 0.015]), np.array([0.14, 0.14])),
            Nuxel("w_r", np.array([0.0, -0.025, 0.027]), np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.060, 0.005, 0.015]), np.array([0.14, 0.14])),
            Nuxel("w_b", np.array([-0.056, 0.0, 0.027]), np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.004, 0.020, 0.015]), np.array([0.14, 0.14])),
        ],
    )
    # Counterexample B: 320mm Open-Ended 3-Primitive Tunnel (40mm open at both ends)
    open_tunnel = NuxelBody(
        "open_tunnel", "rigid",
        [
            Nuxel("base", np.array([0.0, 0.0, 0.006]), np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.160, 0.030, 0.006]), np.array([0.14, 0.14])),
            Nuxel("w_l", np.array([0.0, 0.025, 0.027]), np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.160, 0.005, 0.015]), np.array([0.14, 0.14])),
            Nuxel("w_r", np.array([0.0, -0.025, 0.027]), np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.160, 0.005, 0.015]), np.array([0.14, 0.14])),
        ],
    )
    for yaw_deg in (0.0, 7.5, 15.0, 37.3, 90.0):
        mj_u = verify_mujoco_rest_and_marble(_rot_z_body(u_channel, yaw_deg), is_hollow_test=True)
        mj_t = verify_mujoco_rest_and_marble(_rot_z_body(open_tunnel, yaw_deg), is_hollow_test=True)
        assert not mj_u["marble_contained"], f"Open U-channel false positive at yaw={yaw_deg}: {mj_u}"
        assert not mj_t["marble_contained"], f"Open 320mm tunnel false positive at yaw={yaw_deg}: {mj_t}"
    print("[T5d] Astra Round-3 open U-channel & 320mm open tunnel @ yaw=(0, 7.5, 15, 37.3, 90)deg: ALL False!")

    # Positive yaw-invariance check: true closed hollow cup stays True at arbitrary yaw angles!
    gt_cup = NuxelBody(
        "gt_cup_ch", "rigid",
        [
            Nuxel("outer", np.array([0.0, 0.0, 0.05]), np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.045, 0.045, 0.05]), np.array([0.15, 1.0]), sign=1),
            Nuxel("cav", np.array([0.0, 0.0, 0.059]), np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.039, 0.039, 0.051]), np.array([0.15, 1.0]), sign=-1, level=1, parent_pid="outer"),
        ],
    )
    for yaw_deg in (0.0, 7.5, 23.0, 90.0):
        mj_c = verify_mujoco_rest_and_marble(_rot_z_body(gt_cup, yaw_deg), is_hollow_test=True)
        assert mj_c["marble_contained"], f"True hollow cup missed at yaw={yaw_deg}: {mj_c}"
    print("[T5e] Closed hollow cup @ yaw=(0, 7.5, 23, 90)deg: ALL True!")

    # 5. Real MuJoCo <mesh> ConvexHull marble-drop on lightweight 13g cup (exact mass parity, no 50g floor!)
    pts_cup = sample_body_surface(gt_cup, 800, seed=11)
    mj_ch = verify_mujoco_convex_hull_marble(pts_cup, mass_kg=0.013, is_hollow_test=True)
    print(f"[T5f] Real MuJoCo ConvexHull <mesh> 13g marble test: compiled={mj_ch['compiled']} sim_valid={mj_ch['sim_valid']} contained={mj_ch['marble_contained']} z={mj_ch['marble_z_mm']:.1f}mm")
    assert mj_ch["compiled"] and mj_ch["sim_valid"] and (not mj_ch["marble_contained"])

    # 6. Astra Round 4 P0-6a/b/c Counterexamples C (Box vs identical 8-vertex Mesh overhang),
    #    D (Ellipsoid overhang), exact ellipsoid distance, and inactive gap-contact hover!
    import mujoco
    from nuxel.real_fit import _evaluate_mujoco_marble_containment, _exact_ellipsoid_signed_dist

    # 6a. Exact ellipsoid distance spot checks: (60,10,10)mm at (60,10,0)mm & axial (0,0,10.1)mm
    d_ell = float(_exact_ellipsoid_signed_dist(np.array([[0.060, 0.010, 0.0]]), np.array([0.060, 0.010, 0.010]))[0])
    assert abs(d_ell - 0.007494760351) < 1e-11, f"Exact ellipsoid dist mismatch: {d_ell*1000:.9f} mm"
    d_ell_ax = float(_exact_ellipsoid_signed_dist(np.array([[0.0, 0.0, 0.0101]]), np.array([0.060, 0.010, 0.010]))[0])
    assert abs(d_ell_ax - 0.0001) < 1e-13, f"Axial ellipsoid dist accuracy mismatch: {abs(d_ell_ax - 0.0001):.3e} m"

    # Helper to run Astra Counterexamples C (Box & Mesh overhang) and D (Ellipsoid overhang) across 5 yaw angles
    def _run_overhang_xml(mode: str, yaw_deg: float) -> bool:
        th = np.deg2rad(yaw_deg)
        qz = f"{np.cos(0.5*th):.9f} 0 0 {np.sin(0.5*th):.9f}"
        # 8-vertex box mesh matching half-size (0.020, 0.0119, 0.010)
        vx, vy, vz = 0.020, 0.0119, 0.010
        v_str = " ".join(f"{sx*vx:.6f} {sy*vy:.6f} {sz*vz:.6f}" for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1))
        asset = f'<asset><mesh name="oh_m" vertex="{v_str}"/></asset>' if mode == "mesh" else ""
        if mode == "box":
            oh = (
                '<geom type="box" pos="0.040 0.0181 0.0373" size="0.020 0.0119 0.010" density="1000"/>'
                '<geom type="box" pos="0.040 -0.0181 0.0373" size="0.020 0.0119 0.010" density="1000"/>'
            )
        elif mode == "mesh":
            oh = (
                '<geom type="mesh" mesh="oh_m" pos="0.040 0.0181 0.0373" density="1000"/>'
                '<geom type="mesh" mesh="oh_m" pos="0.040 -0.0181 0.0373" density="1000"/>'
            )
        else:  # ellipsoid
            oh = (
                '<geom type="ellipsoid" pos="0.040 0.090 0.0317" size="0.017 0.090 0.010" density="1000"/>'
                '<geom type="ellipsoid" pos="0.040 -0.090 0.0317" size="0.017 0.090 0.010" density="1000"/>'
            )
        xml = (
            '<mujoco model="ce"><compiler balanceinertia="true" angle="radian"/>'
            '<option gravity="0 0 -9.81" timestep="0.002" integrator="implicitfast" cone="elliptic"/>'
            f'{asset}<worldbody>'
            '<geom name="floor" type="plane" pos="0 0 0" size="10 10 0.1" friction="0.8 0.005 0.0001"/>'
            f'<body name="v" pos="0 0 0.001" quat="{qz}"><freejoint/>'
            '<geom type="box" pos="0 0 0.006" size="0.060 0.030 0.006" density="1000"/>'
            '<geom type="box" pos="0 0.025 0.020" size="0.060 0.005 0.008" density="1000"/>'
            '<geom type="box" pos="0 -0.025 0.020" size="0.060 0.005 0.008" density="1000"/>'
            '<geom type="box" pos="-0.056 0 0.027" size="0.004 0.020 0.015" density="1000"/>'
            f'{oh}</body>'
            '<body name="m" pos="0 0 0.080"><freejoint/>'
            '<geom type="ellipsoid" size="0.008 0.008 0.008" mass="0.015" friction="0.45 0.005 0.0001"/>'
            '</body></worldbody></mujoco>'
        )
        mod = mujoco.MjModel.from_xml_string(xml)
        dat = mujoco.MjData(mod)
        for _ in range(325):
            mujoco.mj_step(mod, dat)
        vb = mujoco.mj_name2id(mod, mujoco.mjtObj.mjOBJ_BODY, "v")
        mb = mujoco.mj_name2id(mod, mujoco.mjtObj.mjOBJ_BODY, "m")
        cont, _, _ = _evaluate_mujoco_marble_containment(mod, dat, vb, mb, 0.008)
        return bool(cont)

    for yaw_deg in (0.0, 7.5, 15.0, 37.3, 90.0):
        assert not _run_overhang_xml("box", yaw_deg), f"Counterexample C (box) FP at yaw={yaw_deg}"
        assert not _run_overhang_xml("mesh", yaw_deg), f"Counterexample C (mesh) FP at yaw={yaw_deg}"
        assert not _run_overhang_xml("ellipsoid", yaw_deg), f"Counterexample D (ellipsoid) FP at yaw={yaw_deg}"
    print("[T5g] Astra Round-4 Counterexamples C (Box & identical Mesh) + D (Ellipsoid) @ 5 yaws: ALL False!")

    # 6b. Inactive gap-contact hover test: marble hovering 4mm above cup floor with margin=0, gap=5mm MUST return False!
    xml_hover = (
        '<mujoco model="hover"><compiler balanceinertia="true" angle="radian"/>'
        '<option gravity="0 0 -9.81" timestep="0.002"/>'
        '<worldbody>'
        '<geom name="floor" type="plane" pos="0 0 0" size="10 10 0.1"/>'
        '<body name="cup" pos="0 0 0.001"><freejoint/>'
        '<geom type="box" pos="0 0 0.004" size="0.04 0.04 0.004" mass="0.2" margin="0" gap="0.005"/>'
        '<geom type="box" pos="0.036 0 0.030" size="0.004 0.04 0.030" mass="0.05"/>'
        '<geom type="box" pos="-0.036 0 0.030" size="0.004 0.04 0.030" mass="0.05"/>'
        '<geom type="box" pos="0 0.036 0.030" size="0.04 0.004 0.030" mass="0.05"/>'
        '<geom type="box" pos="0 -0.036 0.030" size="0.04 0.004 0.030" mass="0.05"/>'
        '</body>'
        '<body name="m" pos="0 0 0.021"><freejoint/>'
        '<geom type="sphere" size="0.008" mass="0.015" margin="0" gap="0.005"/>'
        '</body></worldbody></mujoco>'
    )
    mh = mujoco.MjModel.from_xml_string(xml_hover)
    dh = mujoco.MjData(mh)
    mujoco.mj_forward(mh, dh)
    cont_h, _, _ = _evaluate_mujoco_marble_containment(
        mh, dh, mujoco.mj_name2id(mh, mujoco.mjtObj.mjOBJ_BODY, "cup"),
        mujoco.mj_name2id(mh, mujoco.mjtObj.mjOBJ_BODY, "m"), 0.008,
    )
    assert not cont_h, "Inactive gap-contact 4mm hover must NOT pass containment!"
    print("[T5h] Astra Round-4 inactive gap-contact 4mm hover check: False (PASS)!")

    # 7. Astra Round 5 P0-6c-E Counterexample E: 320mm open slot (18mm inner gap) on 16m bottom plate @ 6 yaws!
    for yaw_deg in (0.0, 7.5, 15.0, 37.3, 45.0, 90.0):
        th = np.deg2rad(yaw_deg)
        qz = f"{np.cos(0.5*th):.9f} 0 0 {np.sin(0.5*th):.9f}"
        xml_e = (
            '<mujoco model="ce_e"><compiler balanceinertia="true" angle="radian"/>'
            '<option gravity="0 0 -9.81" timestep="0.002" integrator="implicitfast" cone="elliptic"/>'
            '<worldbody>'
            '<geom name="floor" type="plane" pos="0 0 0" size="25 25 0.1" friction="0.8 0.005 0.0001"/>'
            f'<body name="v" pos="0 0 0.001" quat="{qz}"><freejoint/>'
            '<geom type="box" pos="0 0 0.006" size="8.0 8.0 0.006" density="1000"/>'
            '<geom type="box" pos="0 0.014 0.027" size="0.160 0.005 0.015" density="1000"/>'
            '<geom type="box" pos="0 -0.014 0.027" size="0.160 0.005 0.015" density="1000"/>'
            '</body>'
            '<body name="m" pos="0 0 0.080"><freejoint/>'
            '<geom type="ellipsoid" size="0.008 0.008 0.008" mass="0.015" friction="0.45 0.005 0.0001"/>'
            '</body></worldbody></mujoco>'
        )
        me = mujoco.MjModel.from_xml_string(xml_e)
        de = mujoco.MjData(me)
        for _ in range(325):
            mujoco.mj_step(me, de)
        cont_e, _, _ = _evaluate_mujoco_marble_containment(
            me, de, mujoco.mj_name2id(me, mujoco.mjtObj.mjOBJ_BODY, "v"),
            mujoco.mj_name2id(me, mujoco.mjtObj.mjOBJ_BODY, "m"), 0.008,
        )
        assert not cont_e, f"Counterexample E (16m base open slot) FP at yaw={yaw_deg}!"
    print("[T5i] Astra Round-5 Counterexample E (320mm 18mm-gap open slot on 16m slab @ 6 yaws): ALL False!")

    # 8. Astra Round 6 P0-6c-F Counterexample F: extreme 300m/400m aspect-ratio walls MUST NOT exceed 640k grid budget,
    #    while normal 0.1m closed slot MUST remain True!
    for wall_len_m, expected_cont in ((0.1, True), (300.0, False), (400.0, False)):
        hx = 0.5 * wall_len_m
        xml_f = (
            '<mujoco model="ce_f"><compiler balanceinertia="true" angle="radian"/>'
            '<option gravity="0 0 -9.81" timestep="0.002" integrator="implicitfast" cone="elliptic"/>'
            '<worldbody>'
            '<geom name="floor" type="plane" pos="0 0 0" size="500 500 0.1" friction="0.8 0.005 0.0001"/>'
            '<body name="v" pos="0 0 0.001"><freejoint/>'
            f'<geom type="box" pos="0 0 0.006" size="{hx:.4f} 0.020 0.006" density="1000"/>'
            f'<geom type="box" pos="0 0.014 0.027" size="{hx:.4f} 0.005 0.015" density="1000"/>'
            f'<geom type="box" pos="0 -0.014 0.027" size="{hx:.4f} 0.005 0.015" density="1000"/>'
            '<geom type="box" pos="0.040 0 0.027" size="0.004 0.014 0.015" density="1000"/>'
            '<geom type="box" pos="-0.040 0 0.027" size="0.004 0.014 0.015" density="1000"/>'
            '</body>'
            '<body name="m" pos="0 0 0.080"><freejoint/>'
            '<geom type="ellipsoid" size="0.008 0.008 0.008" mass="0.015" friction="0.45 0.005 0.0001"/>'
            '</body></worldbody></mujoco>'
        )
        mf = mujoco.MjModel.from_xml_string(xml_f)
        df = mujoco.MjData(mf)
        for _ in range(325):
            mujoco.mj_step(mf, df)
        cont_f, _, _ = _evaluate_mujoco_marble_containment(
            mf, df, mujoco.mj_name2id(mf, mujoco.mjtObj.mjOBJ_BODY, "v"),
            mujoco.mj_name2id(mf, mujoco.mjtObj.mjOBJ_BODY, "m"), 0.008,
        )
        assert cont_f is expected_cont, f"Counterexample F (len={wall_len_m}m): expected {expected_cont}, got {cont_f}"
    print("[T5j] Astra Round-6 Counterexample F (0.1m True, 300m/400m strict 640k-budget reject False): PASS!")


def test_6_multipart_lshape_decomposition_and_clutter_rejection():
    """Verify Core-Peeling + Attached SDF-EM, direct attachment/planar/post-fit guards (P1-3),
    exact MT6 iso-surface sampler counterexamples (P0-2), and compact codec round-trip (P1-4)."""
    import math
    from nuxel import NuxelWorld, PhysicsField, decode_world_codec, encode_world_codec
    from nuxel.real_fit import (
        _clusters_physically_attached,
        _fitted_parts_attached,
        _is_planar_clutter_sheet,
    )

    rng = np.random.default_rng(77)

    # 1. Astra Round-8 P0-2 Counterexamples for `sample_body_surface`:
    # (a) Unequal separated spheres (40mm + 10mm -> true area share 5.88%, NOT 50%!)
    b_un = NuxelBody("unequal", "rigid", [
        Nuxel("a", [-0.10, 0.0, 0.0], [1, 0, 0, 0], [0.04, 0.04, 0.04], [1.0, 1.0]),
        Nuxel("b", [0.10, 0.0, 0.0], [1, 0, 0, 0], [0.01, 0.01, 0.01], [1.0, 1.0]),
    ], smooth_min_k=45.0)
    pts_un = sample_body_surface(b_un, 2000, seed=0)
    frac_small = float(np.mean(pts_un[:, 0] > 0.0) * 100.0)
    assert abs(frac_small - 5.88) < 1.5, f"P0-2 unequal sphere area ratio failed: {frac_small:.2f}% vs 5.88%"
    assert float(np.median(np.abs(b_un.sdf(pts_un)))) < 2e-4

    # (b) Coincident 30mm spheres k=45 -> exact smooth-min shift r = 30 + ln(2)/45*1000 = 45.403mm!
    b_co = NuxelBody("coinc", "rigid", [
        Nuxel("a", [0.0, 0.0, 0.0], [1, 0, 0, 0], [0.03, 0.03, 0.03], [1.0, 1.0]),
        Nuxel("b", [0.0, 0.0, 0.0], [1, 0, 0, 0], [0.03, 0.03, 0.03], [1.0, 1.0]),
    ], smooth_min_k=45.0)
    pts_co = sample_body_surface(b_co, 2000, seed=0)
    r_true_mm = 30.0 + math.log(2.0) / 45.0 * 1000.0
    r_est_mm = float(np.mean(np.linalg.norm(pts_co, axis=1)) * 1000.0)
    assert abs(r_est_mm - r_true_mm) < 0.25, f"P0-2 coincident smooth-min radius failed: {r_est_mm:.3f} vs {r_true_mm:.3f}"
    assert float(np.median(np.abs(b_co.sdf(pts_co)))) < 2e-4

    # (c) Tangent 30mm spheres k=45 -> continuous fillet neck bridge around x=0!
    b_tg = NuxelBody("tang", "rigid", [
        Nuxel("a", [-0.03, 0.0, 0.0], [1, 0, 0, 0], [0.03, 0.03, 0.03], [1.0, 1.0]),
        Nuxel("b", [0.03, 0.0, 0.0], [1, 0, 0, 0], [0.03, 0.03, 0.03], [1.0, 1.0]),
    ], smooth_min_k=45.0)
    pts_tg = sample_body_surface(b_tg, 2000, seed=0)
    neck = pts_tg[np.abs(pts_tg[:, 0]) < 0.008]
    assert len(neck) >= 120, f"P0-2 tangent fillet neck missing: only {len(neck)} neck samples"
    assert float(np.median(np.abs(b_tg.sdf(pts_tg)))) < 2e-4

    # (d) Hollow CSG cup zero-level-set precision
    b_hol = make_hollow_vessel("cup_iso", "rigid", (0.0, 0.0), 0.04, 0.05, 0.008, MaterialBelief())
    pts_hol = sample_body_surface(b_hol, 1500, seed=0)
    assert float(np.percentile(np.abs(b_hol.sdf(pts_hol)), 95)) < 5e-4

    # (e) Astra Round-9/10/11 P1-A: separated 40mm + 1mm spheres MUST NOT silently drop the 1mm component
    #     at 200mm, 100mm, 90mm, OR under equivalent SO(3) rotation on the diagonal (110/sqrt(3), 110/sqrt(3), 110/sqrt(3))!
    for sep_m in (0.200, 0.100, 0.090):
        b_tiny_comp = NuxelBody(f"tiny_comp_{int(sep_m*1000)}", "rigid", [
            Nuxel("big", [0.0, 0.0, 0.0], [1, 0, 0, 0], [0.04, 0.04, 0.04], [1.0, 1.0]),
            Nuxel("tiny", [sep_m, 0.0, 0.0], [1, 0, 0, 0], [0.001, 0.001, 0.001], [1.0, 1.0]),
        ], smooth_min_k=45.0)
        pts_tc = sample_body_surface(b_tiny_comp, 40000, seed=0)
        mid_x = 0.5 * (0.04 + sep_m)
        tiny_pts = pts_tc[pts_tc[:, 0] > mid_x]
        n_tiny = len(tiny_pts)
        assert n_tiny >= 8, f"P1-A separated 1mm sphere at sep={sep_m*1000:.0f}mm dropped: {n_tiny}/40000 samples"
        assert float(np.median(np.abs(b_tiny_comp.sdf(tiny_pts)))) < 1e-4

    # Astra R11 diagonal rotated big sphere + 1mm sphere (q=(0,1,1,1)/sqrt(3)) AND rotated 40mm cube + 1mm sphere
    q_diag = [0.0, 1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0)]
    c_diag = 0.110 / math.sqrt(3.0)
    for nm_rot, eps_big in (("rot_sph", [1.0, 1.0]), ("rot_box", [0.15, 0.15])):
        b_rot = NuxelBody(nm_rot, "rigid", [
            Nuxel("big", [0.0, 0.0, 0.0], q_diag, [0.04, 0.04, 0.04], eps_big),
            Nuxel("tiny", [c_diag, c_diag, c_diag], [1, 0, 0, 0], [0.001, 0.001, 0.001], [1.0, 1.0]),
        ], smooth_min_k=45.0)
        pts_rot = sample_body_surface(b_rot, 40000, seed=0)
        d_to_tiny = np.linalg.norm(pts_rot - np.array([c_diag, c_diag, c_diag]), axis=1)
        tiny_rot = pts_rot[d_to_tiny < 0.015]
        assert len(tiny_rot) >= 20, f"Astra R11 rotated {nm_rot} dropped 1mm sphere: {len(tiny_rot)}/40000 (min_dist={d_to_tiny.min()*1000:.2f}mm)"
        assert float(np.median(np.abs(b_rot.sdf(tiny_rot)))) < 1e-4

    # Astra R12 & R13 Extended Counterexamples (sub-mm gaps, narrow bridges, thin hollow shells, rotated thin SQ, overlap, tiny k!)
    for tag, d_mm, axis_v, k_sm in (
        ("R12A_ax_71.81",    71.81, np.array([1.0, 0.0, 0.0]),                  45.0),
        ("R12A_diag_71.81",  71.81, np.array([1.0, 1.0, 1.0]) / math.sqrt(3.0), 45.0),
        ("R12B_diag_42.5",   42.50, np.array([1.0, 1.0, 1.0]) / math.sqrt(3.0), 1000.0),
        ("R12C_ax_41.75",    41.75, np.array([1.0, 0.0, 0.0]),                  2000.0),
        ("R13_diag_41.02",   41.02, np.array([1.0, 1.0, 1.0]) / math.sqrt(3.0), 100000.0),
        ("R13_neck_41.10",   41.10, np.array([1.0, 1.0, 1.0]) / math.sqrt(3.0), 10000.0),
        ("R12E_thin_41.3",   41.30, np.array([1.0, 1.0, 1.0]) / math.sqrt(3.0), 1000.0),
        ("R12F_thin_71.7",   71.70, np.array([1.0, 1.0, 1.0]) / math.sqrt(3.0), 45.0),
    ):
        t_pos = (d_mm / 1000.0) * axis_v
        b_r12 = NuxelBody(tag, "rigid", [
            Nuxel("big", [0.0, 0.0, 0.0], [1, 0, 0, 0], [0.04, 0.04, 0.04], [1.0, 1.0]),
            Nuxel("tiny", t_pos.tolist(), [1, 0, 0, 0], [0.001, 0.001, 0.001], [1.0, 1.0]),
        ], smooth_min_k=k_sm)
        pts_r12 = sample_body_surface(b_r12, 40000, seed=0)
        s_big = b_r12.nuxels[0].sdf(pts_r12)
        s_tiny = b_r12.nuxels[1].sdf(pts_r12)
        near_tiny = pts_r12[s_tiny < s_big]
        assert len(near_tiny) >= 10, f"Astra {tag} dropped tiny 1mm sphere: {len(near_tiny)}/40000"
        assert float(np.median(np.abs(b_r12.sdf(near_tiny)))) < 1e-4

    # Astra R13/R14 topological (CC, Euler chi) + SDF residual checks covering P1-A..D and P2-A!
    import nuxel.real_fit as _rf_topo
    from scipy.spatial.transform import Rotation as _Rot
    from scipy.sparse import coo_matrix as _coo
    from scipy.sparse.csgraph import connected_components as _cc_g

    def _run_with_topo_spy(body_t: NuxelBody, n_pts: int = 8000):
        topo_log: list[tuple[int, int, int, int, int]] = []
        raw_fn = _rf_topo._extract_mt6_triangles_in_box

        def _spy(*args, **kwargs):
            res_t = raw_fn(*args, **kwargs)
            if res_t[0] is not None and bool(np.all(res_t[-1])):
                v_all = np.vstack(res_t[:3])
                u_v, inv_v = np.unique(v_all, axis=0, return_inverse=True)
                f_t = inv_v.reshape(3, -1).T
                ed = f_t[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
                e_u, e_c = np.unique(np.sort(ed, axis=1), axis=0, return_counts=True)
                g_t = _coo((np.ones(len(e_u)), e_u.T), shape=(len(u_v), len(u_v)))
                nc_t = int(_cc_g(g_t, directed=False, return_labels=False))
                chi_t = int(len(u_v) - len(e_u) + len(f_t))
                z_a = int(np.sum(np.linalg.norm(np.cross(res_t[1] - res_t[0], res_t[2] - res_t[0]), axis=1) == 0.0))
                topo_log.append((nc_t, chi_t, int(np.sum(e_c == 1)), int(np.sum(e_c > 2)), z_a))
            return res_t

        _rf_topo._extract_mt6_triangles_in_box = _spy
        try:
            pts_t = sample_body_surface(body_t, n_pts, seed=0)
        finally:
            _rf_topo._extract_mt6_triangles_in_box = raw_fn
        d_mm = np.abs(body_t.sdf(pts_t)) * 1000.0
        return topo_log, float(np.max(d_mm)), int(np.sum(d_mm > 0.1)), pts_t

    # P1-A: Shallow overlapping ellipsoid+sphere across arbitrary SO(3) rotations -> CC=1, chi=2, zero_area=0!
    for r_rot in (_Rot.identity(), _Rot.random(random_state=1), _Rot.random(random_state=3)):
        q_r = np.roll(r_rot.as_quat(), 1).tolist()
        b_p1a = NuxelBody("r14_p1a", "rigid", [
            Nuxel("ell", [0.0, 0.0, 0.0], q_r, [0.040, 0.020, 0.010], [1.0, 1.0]),
            Nuxel("sph", r_rot.apply([0.03787, 0.01149, 0.00504]).tolist(), q_r, [0.005, 0.005, 0.005], [1.0, 1.0]),
        ], smooth_min_k=100000.0)
        tlog, mx_mm, n_hi, _ = _run_with_topo_spy(b_p1a, 8000)
        assert tlog == [(1, 2, 0, 0, 0)], f"P1-A topology mismatch: {tlog}"
        assert n_hi == 0 and mx_mm < 0.05, f"P1-A residual too high: max={mx_mm:.4f}mm"

    # P1-B1 / R15 P1-1: Ultra-thin closed shells (40/39.94, 40/39.9495 k=2000, 40/39.94 k=1680, 40/39.96 k=2000)
    # Verify BOTH CC=2, chi=4, zero_area=0 AND balanced outer/inner shell sample coverage!
    for r_in_mm, k_sh in ((39.9400, 2000.0), (39.9495, 2000.0), (39.9400, 1680.0), (39.9600, 2000.0)):
        b_sh = NuxelBody(f"r15_sh_{r_in_mm}_{int(k_sh)}", "rigid", [
            Nuxel("out", [0.0, 0.0, 0.0], [1, 0, 0, 0], [0.040, 0.040, 0.040], [1.0, 1.0], sign=1),
            Nuxel("in", [0.0, 0.0, 0.0], [1, 0, 0, 0], [r_in_mm / 1000.0] * 3, [1.0, 1.0], sign=-1, level=1, parent_pid="out"),
        ], smooth_min_k=k_sh)
        tlog, mx_mm, n_hi, pts_sh = _run_with_topo_spy(b_sh, 8000)
        assert tlog == [(1, 2, 0, 0, 0), (1, 2, 0, 0, 0)], f"P1-1 shell {r_in_mm}/k={k_sh} topology mismatch: {tlog}"
        assert n_hi == 0 and mx_mm < 0.05, f"P1-1 shell {r_in_mm}/k={k_sh} residual too high: max={mx_mm:.4f}mm"
        radii_mm = np.linalg.norm(pts_sh, axis=1) * 1000.0
        mid_r = 0.5 * (40.0 + r_in_mm)
        frac_in = float(np.mean(radii_mm < mid_r))
        assert 0.35 < frac_in < 0.65, f"P1-1 shell {r_in_mm}/k={k_sh} lost inner/outer coverage: frac_in={frac_in:.3f}"

    # P1-B2 / R15 P1-2: Thin-walled open cups down to 0.06 mm wall AND curved bowls (e1=0.50, 1.00) -> CC=1, chi=2, zero=0!
    for r_cav_mm, e1_cup in ((44.50, 0.15), (44.75, 0.15), (44.90, 0.15), (44.94, 0.15), (44.50, 0.50), (44.50, 1.00)):
        b_cup = NuxelBody(f"r15_cup_{r_cav_mm}_{e1_cup}", "rigid", [
            Nuxel("out", [0.0, 0.0, 0.050], [1, 0, 0, 0], [0.045, 0.045, 0.050], [e1_cup, 1.0], sign=1),
            Nuxel("in", [0.0, 0.0, 0.059], [1, 0, 0, 0], [r_cav_mm / 1000.0, r_cav_mm / 1000.0, 0.051], [e1_cup, 1.0], sign=-1, level=1, parent_pid="out"),
        ], smooth_min_k=2000.0)
        tlog, mx_mm, n_hi, _ = _run_with_topo_spy(b_cup, 12000)
        assert tlog == [(1, 2, 0, 0, 0)], f"P1-2 open cup {r_cav_mm}/e1={e1_cup} topology mismatch: {tlog}"
        assert n_hi == 0 and mx_mm < 0.05, f"P1-2 open cup {r_cav_mm}/e1={e1_cup} residual too high: max={mx_mm:.4f}mm"

    # P1-C: Rotated thin superquadric (30,8,{1.0,0.25})mm CONNECTED to r=3mm sphere at (2,0,0)mm -> CC=1, chi=2, zero=0!
    for th_mm in (1.0, 0.25):
        for e_th in (1.0, 0.25):
            b_p1c = NuxelBody(f"r14_p1c_{th_mm}_{e_th}", "rigid", [
                Nuxel("thin", [0.0, 0.0, 0.0], [0.8, 0.2, 0.4, 0.4], [0.030, 0.008, th_mm / 1000.0], [e_th, e_th]),
                Nuxel("sph", [0.002, 0.0, 0.0], [1, 0, 0, 0], [0.003, 0.003, 0.003], [1.0, 1.0]),
            ], smooth_min_k=10000.0)
            tlog, mx_mm, n_hi, _ = _run_with_topo_spy(b_p1c, 12000)
            assert tlog == [(1, 2, 0, 0, 0)], f"P1-C connected thin SQ th={th_mm} e={e_th} topology mismatch: {tlog}"
            assert n_hi == 0 and mx_mm < 0.1, f"P1-C residual too high for th={th_mm} e={e_th}: max={mx_mm:.4f}mm"

    # P1-D: Multi-cavity smooth-min peanut (k=40) AND nested concentric cavities (40/25/10mm, k=2000)!
    b_p1d1 = NuxelBody("r14_p1d1", "rigid", [
        Nuxel("a", [0.0, 0.0, 0.0], [1, 0, 0, 0], [0.040, 0.040, 0.040], [1.0, 1.0], sign=1),
        Nuxel("-b", [-0.012, 0.0, 0.0], [1, 0, 0, 0], [0.010, 0.010, 0.010], [1.0, 1.0], sign=-1, level=1, parent_pid="a"),
        Nuxel("-c", [0.012, 0.0, 0.0], [1, 0, 0, 0], [0.010, 0.010, 0.010], [1.0, 1.0], sign=-1, level=1, parent_pid="a"),
    ], smooth_min_k=40.0)
    tlog, mx_mm, n_hi, _ = _run_with_topo_spy(b_p1d1, 12000)
    assert tlog == [(1, 2, 0, 0, 0), (1, 2, 0, 0, 0)], f"P1-D1 dual peanut cavity topology mismatch: {tlog}"
    assert n_hi == 0 and mx_mm < 0.02

    b_p1d2 = NuxelBody("r14_p1d2", "rigid", [
        Nuxel("a", [0.0, 0.0, 0.0], [1, 0, 0, 0], [0.040, 0.040, 0.040], [1.0, 1.0], sign=1),
        Nuxel("-b", [0.0, 0.0, 0.0], [1, 0, 0, 0], [0.025, 0.025, 0.025], [1.0, 1.0], sign=-1, level=1, parent_pid="a"),
        Nuxel("-c", [0.0, 0.0, 0.0], [1, 0, 0, 0], [0.010, 0.010, 0.010], [1.0, 1.0], sign=-1, level=1, parent_pid="a"),
    ], smooth_min_k=2000.0)
    tlog, mx_mm, n_hi, _ = _run_with_topo_spy(b_p1d2, 12000)
    assert tlog == [(1, 2, 0, 0, 0), (1, 2, 0, 0, 0)], f"P1-D2 nested concentric cavity topology mismatch: {tlog}"
    assert n_hi == 0 and mx_mm < 0.01

    # P2-A: Ultra-small positive smooth_min_k=1e-7 MUST succeed cleanly!
    b_p2a = NuxelBody("r14_k1e7", "rigid", [
        Nuxel("a", [0.0, 0.0, 0.0], [1, 0, 0, 0], [0.04, 0.04, 0.04], [1.0, 1.0]),
        Nuxel("b", [0.08, 0.0, 0.0], [1, 0, 0, 0], [0.001, 0.001, 0.001], [1.0, 1.0]),
    ], smooth_min_k=1e-7)
    tlog, mx_mm, n_hi, _ = _run_with_topo_spy(b_p2a, 2000)
    assert tlog == [(1, 2, 0, 0, 0)] and n_hi == 0

    # (f) Astra Round-9 P1-B: single primitive Newton zero-level-set precision, tiny sphere non-degenerate, negative-only raises ValueError
    import pytest
    b_s40 = NuxelBody("s40", "rigid", [Nuxel("a", [0.0, 0.0, 0.0], [1, 0, 0, 0], [0.04, 0.04, 0.04], [1.0, 1.0])])
    pts_s40 = sample_body_surface(b_s40, 2000, seed=0)
    assert float(np.median(np.abs(b_s40.sdf(pts_s40)))) < 1e-5, f"Single sphere SDF bias too large: {np.median(np.abs(b_s40.sdf(pts_s40)))*1000:.4f}mm"
    b_stiny = NuxelBody("stiny", "rigid", [Nuxel("a", [0.1, 0.2, 0.3], [1, 0, 0, 0], [1e-5, 1e-5, 1e-5], [1.0, 1.0])])
    pts_stiny = sample_body_surface(b_stiny, 256, seed=0)
    rad_stiny = np.linalg.norm(pts_stiny - np.array([0.1, 0.2, 0.3]), axis=1)
    assert np.allclose(rad_stiny, 1e-5, rtol=1e-2), f"Tiny positive sphere collapsed or drifted: min={rad_stiny.min()}, max={rad_stiny.max()}"
    b_neg = NuxelBody("neg_only", "rigid", [Nuxel("c", [0.0, 0.0, 0.0], [1, 0, 0, 0], [0.03, 0.03, 0.03], [1.0, 1.0], sign=-1)])
    with pytest.raises(ValueError):
        sample_body_surface(b_neg, 256, seed=0)
    print(f"[T6-iso] P0-2/P1-A/P1-B sampler PASS: small={frac_small:.2f}%, tiny1mm={n_tiny}/40000, coinc_r={r_est_mm:.2f}mm, neck={len(neck)}pts")

    # 2. Synthetic L-shaped power-drill-like tool (horizontal barrel + vertical grip) resting on z=0
    grip = Nuxel("g", [0.0, 0.0, 0.065], [1, 0, 0, 0], [0.022, 0.018, 0.065], [0.22, 0.22])
    barrel = Nuxel("b", [0.045, 0.0, 0.135], [1, 0, 0, 0], [0.075, 0.024, 0.024], [0.25, 0.85])
    gt_tool = NuxelBody("l_tool", "rigid", [grip, barrel], smooth_min_k=200.0)
    pts_tool = sample_body_surface(gt_tool, 1200, seed=77) + rng.normal(0.0, 0.0015, size=(1200, 3))

    r_single = fit_real_pointcloud_to_nuxel(
        pts_tool, table_z=0.0,
        config=RealFitConfig(mode="single", max_primitives=1, detect_cavity=False, device="cpu", seed=7),
    )
    r_adapt = fit_real_pointcloud_to_nuxel(
        pts_tool, table_z=0.0,
        config=RealFitConfig(mode="adaptive", max_primitives=3, detect_cavity=False, device="cpu", seed=7),
    )
    cd_s = chamfer_distance_and_fscore(sample_body_surface(r_single.body, 1200, seed=7), pts_tool)["chamfer_mm"]
    cd_a = chamfer_distance_and_fscore(sample_body_surface(r_adapt.body, 1200, seed=7), pts_tool)["chamfer_mm"]
    mj_a = verify_mujoco_rest_and_marble(r_adapt.body, is_hollow_test=False)
    # P1-4 Compact full_decimal encode -> decode round-trip parity check!
    txt_enc = encode_world_codec(NuxelWorld(field=PhysicsField(), bodies=[r_adapt.body]), codec="full_decimal")
    body_dec = decode_world_codec(txt_enc, codec="full_decimal").bodies[0]
    cd_dec = chamfer_distance_and_fscore(sample_body_surface(body_dec, 1200, seed=7), pts_tool)["chamfer_mm"]
    mj_dec = verify_mujoco_rest_and_marble(body_dec, is_hollow_test=False)
    print(f"[T6a] L-shape tool: single={cd_s:.2f}mm vs adaptive={cd_a:.2f}mm (decoded={cd_dec:.2f}mm, K={r_adapt.n_primitives}) sim_valid={mj_a['sim_valid']}/{mj_dec['sim_valid']}")
    assert r_adapt.n_primitives >= 2, f"Expected multi-part K>=2 on L-shape tool, got K={r_adapt.n_primitives}"
    assert cd_a < cd_s * 0.65 and cd_dec < cd_s * 0.65
    assert mj_a["sim_valid"] and mj_dec["sim_valid"]

    # 3. Direct unit tests of P1-3 attachment, planar-clutter, and post-fit attachment guards
    assert not _fitted_parts_attached(b_un.nuxels, diag=0.25), "Detached 150mm-gap primitives must fail post-fit guard"
    assert _fitted_parts_attached(b_tg.nuxels, diag=0.12), "Tangent primitives must pass post-fit guard"
    # Astra P1-3 small-object counterexample: 120mm object with 20mm detached gap MUST be rejected by BOTH guards!
    sp_a = Nuxel("sa", [-0.030, 0.0, 0.0], [1, 0, 0, 0], [0.020, 0.020, 0.020], [1.0, 1.0])
    sp_b = Nuxel("sb", [0.030, 0.0, 0.0], [1, 0, 0, 0], [0.020, 0.020, 0.020], [1.0, 1.0])  # 20mm surface gap
    cl_a = sample_body_surface(NuxelBody("ca", "rigid", [sp_a]), 150, seed=1)
    cl_b = sample_body_surface(NuxelBody("cb", "rigid", [sp_b]), 150, seed=2)
    assert not _clusters_physically_attached([cl_a, cl_b], diag=0.12), "20mm gap on 120mm object must fail cluster guard"
    assert not _fitted_parts_attached([sp_a, sp_b], diag=0.12), "20mm gap on 120mm object must fail post-fit guard"
    wall_cl = np.column_stack([
        np.full(120, 0.12) + rng.normal(0.0, 0.001, size=120),
        rng.uniform(-0.20, 0.20, size=120),
        rng.uniform(0.0, 0.25, size=120),
    ])
    box_cl = sample_body_surface(NuxelBody("bx", "rigid", [Nuxel("b0", [0, 0, 0.08], [1, 0, 0, 0], [0.06, 0.05, 0.08], [0.16, 0.16])]), 300, seed=88)
    assert _is_planar_clutter_sheet(wall_cl, body_diag=0.35), "Planar wall sheet must be flagged"
    assert not _is_planar_clutter_sheet(box_cl, body_diag=0.35), "3D solid box must not be flagged as planar sheet"
    assert not _clusters_physically_attached([box_cl, wall_cl + np.array([0.12, 0.0, 0.0])], diag=0.35)

    # End-to-end clutter guard WITH remove_islands=False AND verified live multi-part branch execution (P1-3)!
    # Construct a 0.35m box + large planar wall 0.22m away (bi_best > trig_mm=48mm) connected via a sparse noise bridge
    # so multi-part decomposition ACTUALLY TRIGGERS and is genuinely rejected by the planar/attachment guards!
    import nuxel.real_fit as _rf
    box_big = sample_body_surface(NuxelBody("bx_big", "rigid", [Nuxel("b0", [0, 0, 0.14], [1, 0, 0, 0], [0.10, 0.09, 0.14], [0.16, 0.16])]), 320, seed=89)
    wall_far = np.column_stack([
        np.full(220, 0.34) + rng.normal(0.0, 0.001, size=220),
        rng.uniform(-0.28, 0.28, size=220),
        rng.uniform(0.0, 0.36, size=220),
    ])
    bridge = np.column_stack([
        np.linspace(0.11, 0.33, 24),
        rng.normal(0.0, 0.005, size=24),
        np.full(24, 0.14) + rng.normal(0.0, 0.005, size=24),
    ])
    em_calls = {"called": 0, "rejected": 0}
    orig_em = _rf._run_attached_sdf_em

    def _spy_em(*args, **kwargs):
        em_calls["called"] += 1
        out = orig_em(*args, **kwargs)
        if out is None:
            em_calls["rejected"] += 1
        return out

    _rf._run_attached_sdf_em = _spy_em
    try:
        r_clut = fit_real_pointcloud_to_nuxel(
            np.vstack([box_big, wall_far, bridge]), table_z=None,
            config=RealFitConfig(mode="adaptive", max_primitives=3, detect_cavity=False, remove_islands=False, denoise_sor=False, device="cpu", seed=8),
        )
    finally:
        _rf._run_attached_sdf_em = orig_em
    print(f"[T6b] Direct guards + verified live multi-part rejection: em_calls={em_calls}, K={r_clut.n_primitives}")
    assert em_calls["called"] >= 1, f"P1-3 T6b failed to trigger multi-part branch: em_calls={em_calls}"
    assert em_calls["rejected"] >= 1, f"P1-3 T6b multi-part guard did not reject planar clutter: em_calls={em_calls}"
    assert r_clut.n_primitives == 1, f"Planar clutter wall triggering multi-part must stay K=1, got K={r_clut.n_primitives}"


if __name__ == "__main__":
    test_1_noisy_cluttered_box_beats_raw_l2()
    test_2_hollow_cup_cavity_and_marble_drop_mujoco()
    test_3_solid_cylinder_zero_false_positive_cavity()
    test_4_real_ycb_bowl_and_mug_if_available()
    test_5_astra_counterexamples_rotation_translation_and_convex_hull()
    test_6_multipart_lshape_decomposition_and_clutter_rejection()
    print("ALL v2.3 REAL-TO-NUXEL + ASTRA COUNTEREXAMPLE TESTS PASSED!")
