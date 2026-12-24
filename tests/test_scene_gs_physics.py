"""Comprehensive unit, C99 safety, & physics verification tests for v2.6 (C99 Fast Multi-Part, Scene-Level Real2Nuxel, and 3DGS-Physics Bridge)."""

from __future__ import annotations

import ctypes
import json
import math
from pathlib import Path

import mujoco
import numpy as np
import pytest

from nuxel.bridges.mujoco_bridge import compile_to_mujoco_xml
from nuxel.field import PhysicsField
from nuxel.gs_bridge import (
    GaussianSplatScene,
    bind_3dgs_to_nuxel,
    compute_sh_rotation_matrices,
    eval_sh_basis,
    extract_nuxel_from_3dgs,
    inpaint_static_table_shadows,
    intrinsics_from_fov,
    load_3dgs_ply,
    look_at_viewmat,
    render_3dgs_cpu_preview,
    save_3dgs_ply,
)
from nuxel.multipart_fast import (
    eval_body_sdf_c99,
    fit_real_pointcloud_to_nuxel_multipart_fast,
    get_scene_native_lib,
    pack_body_solids_and_cavs_live,
)
from nuxel.multipart_fit import eval_body_sdf_v25
from nuxel.primitives import GaussianParam, Nuxel, NuxelBody, quat_normalize, quat_to_rotmat
from nuxel.real_fit import RealFitConfig
from nuxel.scene_fit import (
    SceneFitConfig,
    estimate_table_plane_ransac,
    fit_cluttered_scene_to_nuxel,
    resolve_scene_interpenetrations_detailed,
    segment_cluttered_instances,
)
from nuxel.world import NuxelWorld


def _random_so3(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    q = rng.normal(size=4)
    q = quat_normalize(q)
    return q, quat_to_rotmat(q)


def test_c99_multipart_sdf_exact_parity_with_v25():
    assert get_scene_native_lib() is not None, "Native C99 scene library must be compiled and loaded"
    rng = np.random.default_rng(101)
    s0 = Nuxel(
        "p0",
        np.array([0.02, -0.01, 0.045]),
        quat_normalize(np.array([0.96, 0.1, -0.2, 0.15])),
        np.array([0.042, 0.040, 0.045]),
        np.array([0.22, 0.95]),
        taper=np.array([0.16, 0.12]),
        sign=1,
    )
    c0 = Nuxel(
        "p0_cav",
        np.array([0.02, -0.01, 0.056]),
        s0.quat.copy(),
        np.array([0.032, 0.031, 0.039]),
        np.array([0.22, 0.95]),
        taper=np.array([0.16, 0.12]),
        sign=-1,
        level=1,
        parent_pid="p0",
    )
    s1 = Nuxel(
        "p1",
        np.array([0.072, -0.01, 0.048]),
        quat_normalize(np.array([0.92, 0.0, 0.39, 0.0])),
        np.array([0.026, 0.011, 0.014]),
        np.array([0.35, 0.85]),
        sign=1,
        level=1,
        parent_pid="p0",
    )
    body = NuxelBody("mug_test", "rigid", [s0, c0, s1], smooth_min_k=450.0)
    pts = rng.uniform(-0.12, 0.14, size=(2048, 3))
    d_c99 = eval_body_sdf_c99(body, pts)
    d_ref = eval_body_sdf_v25(body, pts)
    assert np.all(np.isfinite(d_c99))
    assert float(np.max(np.abs(d_c99 - d_ref))) < 1e-13


def test_c99_csg_empty_solid_and_low_smooth_min_k_parity():
    """Regression test for Astra P0-01 (empty-solid CSG sign flip) & P1-04 (smooth_min_k < 1)."""
    assert get_scene_native_lib() is not None
    # 1. Two coincident 40 mm spheres carved completely by an identical global subtractive sphere
    s0 = Nuxel("s0", np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]), np.full(3, 0.04), np.array([1.0, 1.0]), sign=1)
    s1 = Nuxel("s1", np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]), np.full(3, 0.04), np.array([1.0, 1.0]), sign=1)
    c_glob = Nuxel("cg", np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]), np.full(3, 0.04), np.array([1.0, 1.0]), sign=-1)
    body_empty = NuxelBody("empty_csg", "rigid", [s0, s1, c_glob], smooth_min_k=45.0)
    probe = np.array([[0.0405, 0.0, 0.0], [0.0, 0.0, 0.0], [0.02, 0.01, -0.01]], dtype=np.float64)
    d_c = eval_body_sdf_c99(body_empty, probe)
    d_v = eval_body_sdf_v25(body_empty, probe)
    assert float(np.max(np.abs(d_c - d_v))) < 1e-13
    assert d_c[0] > 0.0  # Must NOT flip sign to negative!

    # 2. Partial carve: 1 completely dead solid + 1 live solid + global cavity
    s_live = Nuxel("s2", np.array([0.12, 0.0, 0.0]), np.array([1.0, 0.0, 0.0, 0.0]), np.full(3, 0.03), np.array([1.0, 1.0]), sign=1)
    body_part = NuxelBody("part_csg", "rigid", [s0, c_glob, s_live], smooth_min_k=45.0)
    rng = np.random.default_rng(19)
    pts = rng.uniform(-0.08, 0.18, size=(512, 3))
    assert float(np.max(np.abs(eval_body_sdf_c99(body_part, pts) - eval_body_sdf_v25(body_part, pts)))) < 1e-13

    # 3. Low positive smooth_min_k = 0.5 (must NOT clamp to 1.0!)
    body_lowk = NuxelBody("lowk", "rigid", [s0, s1], smooth_min_k=0.5)
    d_c_lk = eval_body_sdf_c99(body_lowk, np.array([[0.0, 0.0, 0.0]]))
    d_v_lk = eval_body_sdf_v25(body_lowk, np.array([[0.0, 0.0, 0.0]]))
    assert float(np.max(np.abs(d_c_lk - d_v_lk))) < 1e-12

    # 4. Non-positive / non-finite smooth_min_k explicitly rejected
    for bad_k in (0.0, -5.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            eval_body_sdf_c99(NuxelBody("badk", "rigid", [s0, s1], smooth_min_k=bad_k), probe)


def test_c99_overflow_and_input_safety():
    """Regression test for Astra P0-02 (>32 solids, >16 cavities) & P0-03 (bounds, NULL, div0, bad SH)."""
    lib = get_scene_native_lib()
    assert lib is not None

    # 1. 33 solids -> 33rd solid center must match v2.5 (-40 mm), NOT silent truncation (+60 mm)!
    solids_33 = [
        Nuxel(f"s{i}", np.array([i * 0.10, 0.0, 0.0]), np.array([1.0, 0.0, 0.0, 0.0]), np.full(3, 0.04), np.array([1.0, 1.0]), sign=1)
        for i in range(33)
    ]
    b33 = NuxelBody("b33", "rigid", solids_33, smooth_min_k=450.0)
    p33 = np.array([[3.2, 0.0, 0.0]], dtype=np.float64)
    d_c33 = eval_body_sdf_c99(b33, p33)
    d_v33 = eval_body_sdf_v25(b33, p33)
    assert float(np.max(np.abs(d_c33 - d_v33))) < 1e-12
    assert d_c33[0] < -0.039

    # 2. 17 cavities on 1 solid -> 17th cavity center must match v2.5 (+3 mm), NOT silent truncation (-7 mm)!
    base = Nuxel("s0", np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.40, 0.05, 0.05]), np.array([0.1, 0.1]), sign=1)
    cavs_17 = [
        Nuxel(f"c{i}", np.array([-0.32 + i * 0.04, 0.0, 0.0]), np.array([1.0, 0.0, 0.0, 0.0]), np.full(3, 0.015), np.array([1.0, 1.0]), sign=-1, parent_pid="s0")
        for i in range(17)
    ]
    b17 = NuxelBody("b17", "rigid", [base] + cavs_17, smooth_min_k=450.0)
    p17 = np.array([[0.32, 0.0, 0.0]], dtype=np.float64)
    d_c17 = eval_body_sdf_c99(b17, p17)
    d_v17 = eval_body_sdf_v25(b17, p17)
    assert float(np.max(np.abs(d_c17 - d_v17))) < 1e-12
    assert d_c17[0] > 0.0

    # 3. Direct C99 safety checks: n_surf_target==0, invalid SH band, invalid binding offsets, NULL cavities
    c_dp = ctypes.POINTER(ctypes.c_double)
    c_ip = ctypes.POINTER(ctypes.c_int)
    c_fp = ctypes.POINTER(ctypes.c_float)
    dummy_d = np.zeros(19, dtype=np.float64)
    dummy_pt = np.zeros((4, 3), dtype=np.float64)
    # n_surf_target == 0 -> must return safe error without crashing (no div-by-zero!)
    mdl_err = float(lib.eval_multipart_mdl_c(
        dummy_pt.ctypes.data_as(c_dp), 4,
        c_dp(), 0,
        1, dummy_d.ctypes.data_as(c_dp),
        0, c_dp(), c_ip(),
        45.0, 0,
        0, 1.0,
        0.004, 1.0,
        0, 42,
        c_dp(),
    ))
    assert math.isnan(mdl_err) or mdl_err >= 1e20
    # Illegal n_sh_rest = 5 -> must return -1
    f1 = np.zeros(16, dtype=np.float32)
    d1 = np.zeros(49, dtype=np.float64)
    i1 = np.zeros(1, dtype=np.int32)
    rc_sh = int(lib.transform_gaussians_rigid_c(
        1,
        i1.ctypes.data_as(c_ip),
        f1.ctypes.data_as(c_fp),
        f1.ctypes.data_as(c_fp),
        f1.ctypes.data_as(c_fp),
        5,
        1,
        d1.ctypes.data_as(c_dp),
        d1.ctypes.data_as(c_dp),
        d1.ctypes.data_as(c_dp),
        d1.ctypes.data_as(c_dp),
        d1.ctypes.data_as(c_dp),
        d1.ctypes.data_as(c_dp),
        f1.ctypes.data_as(c_fp),
        f1.ctypes.data_as(c_fp),
        f1.ctypes.data_as(c_fp),
    ))
    assert rc_sh == -1
    # Dataclass validation rejects mismatched shapes
    with pytest.raises(ValueError):
        GaussianSplatScene(
            xyz=np.zeros((4, 3), dtype=np.float32),
            f_dc=np.zeros((3, 3), dtype=np.float32),
            f_rest=np.zeros((4, 0, 3), dtype=np.float32),
            opacity_logit=np.zeros(4, dtype=np.float32),
            log_scale=np.zeros((4, 3), dtype=np.float32),
            quat_wxyz=np.tile([1.0, 0.0, 0.0, 0.0], (4, 1)).astype(np.float32),
        )


def test_c99_table_lift_eliminates_penetration_including_tilted_ellipsoid():
    """Regression test for Astra P1-05 (tilted ellipsoid 1.10 rad residual penetration must be < 0.15 mm)."""
    lib = get_scene_native_lib()
    assert lib is not None
    # Astra counterexample: semi-axes (80, 20, 20) mm rotated 1.10 rad about Y at initial z = 32 mm
    ang = 1.10
    q_y = np.array([math.cos(0.5 * ang), 0.0, math.sin(0.5 * ang), 0.0], dtype=np.float64)
    ell = Nuxel("e0", np.array([0.0, 0.0, 0.032]), q_y, np.array([0.080, 0.020, 0.020]), np.array([1.0, 1.0]), sign=1)
    body = NuxelBody("tilted_ell", "rigid", [ell], smooth_min_k=450.0)
    s_buf, c_buf, cp_arr, use_hard = pack_body_solids_and_cavs_live(body)
    c_dp = ctypes.POINTER(ctypes.c_double)
    c_ip = ctypes.POINTER(ctypes.c_int)
    dz = float(lib.compute_table_lift_c(
        len(s_buf), s_buf.ctypes.data_as(c_dp), 0, c_dp(), c_ip(), 450.0, int(use_hard), 0.0, 1e-4
    ))
    # Exact analytical lift: sqrt((0.08*sin(1.10))^2 + (0.02*cos(1.10))^2) - 0.032 = 0.03987 m
    assert 0.039 < dz < 0.041
    ell.pos[2] += dz
    gx, gy = np.meshgrid(np.linspace(-0.12, 0.12, 80), np.linspace(-0.08, 0.08, 80))
    plane_pts = np.stack([gx.ravel(), gy.ravel(), np.zeros_like(gx.ravel())], axis=1)
    min_sdf_mm = float(np.min(eval_body_sdf_c99(body, plane_pts)) * 1000.0)
    assert min_sdf_mm >= -0.15, f"Residual tilted-ellipsoid penetration too large: {min_sdf_mm:.3f} mm"


def test_fast_fit_preserves_config_and_raw_l2_semantics():
    """Regression test for Astra P1-03 (config forwarding & raw_l2 SOR bypass)."""
    rng = np.random.default_rng(42)
    u = rng.normal(size=(360, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    pts = u * np.array([0.04, 0.04, 0.04]) + np.array([0.0, 0.0, 0.04])
    # Add 2 distant outlier points that SOR would strip if mistakenly run under raw_l2
    pts_out = np.vstack([pts, np.array([[0.35, 0.35, 0.35], [-0.35, -0.35, 0.35]])])

    res_k = fit_real_pointcloud_to_nuxel_multipart_fast(
        pts, table_z=0.0, body_id="k79", config=RealFitConfig(mode="adaptive", smooth_min_k=79.0, seed=1), n_workers=1
    )
    assert abs(float(res_k.body.smooth_min_k) - 79.0) < 1e-9

    res_raw = fit_real_pointcloud_to_nuxel_multipart_fast(
        pts_out, table_z=0.0, body_id="raw", config=RealFitConfig(mode="raw_l2", seed=1), n_workers=1
    )
    assert res_raw.n_input_points == len(pts_out)
    assert res_raw.n_inlier_points == len(pts_out), "raw_l2 must NOT strip outliers via SOR!"


def test_resolve_scene_interpenetrations_detailed_reports_remaining_overlap():
    """Regression test for Astra P1-06 (honest remaining_overlap_mm & convergence)."""
    s_a = NuxelBody("a", "rigid", [Nuxel("p0", np.array([0.0, 0.0, 0.08]), np.array([1.0, 0.0, 0.0, 0.0]), np.full(3, 0.08), np.array([1.0, 1.0]), sign=1)])
    s_b = NuxelBody("b", "rigid", [Nuxel("p0", np.array([0.0, 0.0, 0.08]), np.array([1.0, 0.0, 0.0, 0.0]), np.full(3, 0.08), np.array([1.0, 1.0]), sign=1)])
    # With only 1 iteration, must honestly report unresolved remaining overlap > 0 and converged=False
    info1 = resolve_scene_interpenetrations_detailed([s_a.clone(), s_b.clone()], margin_m=0.002, max_iters=1)
    assert info1["initial_overlap_mm"] > 75.0
    assert info1["remaining_overlap_mm"] > 10.0
    assert info1["unresolved_pairs"] == 1
    assert info1["converged"] is False

    # With sufficient iterations, fully resolves overlap and reports converged=True
    info_full = resolve_scene_interpenetrations_detailed([s_a.clone(), s_b.clone()], margin_m=0.002, max_iters=30)
    assert info_full["remaining_overlap_mm"] < 1.0
    assert info_full["unresolved_pairs"] == 0
    assert info_full["converged"] is True


def test_scene_fit_nan_filtering_and_float_zero_background_and_int_body_id_map():
    """Regression test for Astra P2-04 (NaN RANSAC, float 0.0 bg label, int body_id_map)."""
    rng = np.random.default_rng(9)
    tab = np.column_stack([rng.uniform(-0.3, 0.3, 200), rng.uniform(-0.3, 0.3, 200), np.zeros(200)])
    bad = np.array([[np.nan, 0.0, 0.0], [0.0, np.inf, 0.0]])
    plane = estimate_table_plane_ransac(np.vstack([tab, bad]), seed=0)
    assert abs(plane.table_z) < 1e-3

    # Float 0.0 background must be excluded; int label 7 should map via body_id_map
    obj = rng.normal(loc=[0.0, 0.0, 0.05], scale=0.01, size=(120, 3))
    fg_pts = np.vstack([tab[:50], obj])
    fg_ids = np.concatenate([np.zeros(50, dtype=np.float64), np.full(120, 7.0, dtype=np.float64)])
    groups = segment_cluttered_instances(fg_pts, fg_instance_ids=fg_ids, min_points=40)
    assert len(groups) == 1 and groups[0][0] == "obj_07"
    sc_res = fit_cluttered_scene_to_nuxel(
        fg_pts, instance_ids=fg_ids, body_id_map={7: "custom_7"},
        config=SceneFitConfig(table_z_known=0.0, min_instance_points=40, n_scene_workers=1, n_part_workers=1, seed=0),
    )
    assert any(b.id == "custom_7" for b in sc_res.world.bodies if b.regime != "fixed")


def test_exact_sh_rotation_equivariance_all_bands_and_c99_float32_sh3():
    """Verify exact Wigner-D SH rotation in BOTH Python float64 (<1e-12) AND C99 float32 skinning (<1e-5)."""
    assert get_scene_native_lib() is not None
    rng = np.random.default_rng(2026)
    dirs = rng.normal(size=(64, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    for _ in range(15):
        q, R = _random_so3(rng)
        m1, m2, m3 = compute_sh_rotation_matrices(R, sh_degree=3)
        assert m1 is not None and m2 is not None and m3 is not None
        assert float(np.max(np.abs(m1.T @ m1 - np.eye(3)))) < 1e-12
        assert float(np.max(np.abs(m2.T @ m2 - np.eye(5)))) < 1e-12
        assert float(np.max(np.abs(m3.T @ m3 - np.eye(7)))) < 1e-12

        c_rest = rng.normal(size=(15, 3))
        c_rot = np.vstack([m1 @ c_rest[0:3], m2 @ c_rest[3:8], m3 @ c_rest[8:15]])
        Y_world = eval_sh_basis(dirs, 3)[:, 1:]
        Y_local = eval_sh_basis(dirs @ R, 3)[:, 1:]
        assert float(np.max(np.abs(Y_world @ c_rot - Y_local @ c_rest))) < 1e-12

    # End-to-end C99 float32 SH3 skinning parity check!
    s0 = Nuxel("p0", np.array([0.0, 0.0, 0.05]), np.array([1.0, 0.0, 0.0, 0.0]), np.full(3, 0.04), np.array([1.0, 1.0]), sign=1)
    world = NuxelWorld(field=PhysicsField(), bodies=[NuxelBody("b0", "rigid", [s0])], interactions=[])
    n = 32
    xyz = rng.uniform(-0.02, 0.02, size=(n, 3)).astype(np.float32) + np.array([0.0, 0.0, 0.05], dtype=np.float32)
    f_rest0 = rng.normal(scale=0.3, size=(n, 15, 3)).astype(np.float32)
    gs = GaussianSplatScene(
        xyz=xyz,
        f_dc=np.zeros((n, 3), dtype=np.float32),
        f_rest=f_rest0,
        opacity_logit=np.full(n, 3.0, dtype=np.float32),
        log_scale=np.full((n, 3), math.log(0.004), dtype=np.float32),
        quat_wxyz=np.tile([1.0, 0.0, 0.0, 0.0], (n, 1)).astype(np.float32),
    )
    bound = bind_3dgs_to_nuxel(gs, world, table_z=None, max_bind_dist_m=0.05)
    q_rot, R_rot = _random_so3(rng)
    gs_rot = bound.update_from_body_poses(np.array([[0.1, -0.05, 0.08]], dtype=np.float64), q_rot.reshape(1, 4))
    m1, m2, m3 = compute_sh_rotation_matrices(R_rot, sh_degree=3)
    ref_rest = np.concatenate([
        np.einsum("ij,njc->nic", m1, f_rest0[:, 0:3, :]),
        np.einsum("ij,njc->nic", m2, f_rest0[:, 3:8, :]),
        np.einsum("ij,njc->nic", m3, f_rest0[:, 8:15, :]),
    ], axis=1)
    assert float(np.max(np.abs(gs_rot.f_rest - ref_rest))) < 1e-5


def test_3dgs_ply_lossless_roundtrip_all_sh_degrees_and_validation(tmp_path: Path):
    """Regression test for Astra P2-01 (SH0..SH3 bit-exact roundtrip + invalid header/SH rejection)."""
    rng = np.random.default_rng(7)
    n = 64
    for deg, n_rest in ((0, 0), (1, 3), (2, 8), (3, 15)):
        q = rng.normal(size=(n, 4)).astype(np.float32)
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        sc = GaussianSplatScene(
            xyz=rng.uniform(-0.5, 0.5, size=(n, 3)).astype(np.float32),
            f_dc=rng.uniform(-1.5, 1.5, size=(n, 3)).astype(np.float32),
            f_rest=rng.normal(scale=0.1, size=(n, n_rest, 3)).astype(np.float32),
            opacity_logit=rng.uniform(-2.0, 4.0, size=(n,)).astype(np.float32),
            log_scale=rng.uniform(-6.0, -3.0, size=(n, 3)).astype(np.float32),
            quat_wxyz=q,
        )
        ply_p = tmp_path / f"test_sh{deg}.ply"
        assert save_3dgs_ply(sc, ply_p) > 0
        loaded = load_3dgs_ply(ply_p)
        assert loaded.n_gaussians == n and loaded.sh_degree == deg
        np.testing.assert_array_equal(loaded.xyz, sc.xyz)
        np.testing.assert_array_equal(loaded.f_dc, sc.f_dc)
        np.testing.assert_array_equal(loaded.f_rest, sc.f_rest)
        np.testing.assert_array_equal(loaded.opacity_logit, sc.opacity_logit)
        np.testing.assert_array_equal(loaded.log_scale, sc.log_scale)
        np.testing.assert_array_equal(loaded.quat_wxyz, sc.quat_wxyz)

    # Reject bad magic, ASCII PLY, and non-contiguous f_rest indices
    bad_magic = tmp_path / "bad_magic.ply"
    bad_magic.write_bytes(b"not_a_ply\nend_header\n")
    with pytest.raises(ValueError):
        load_3dgs_ply(bad_magic)

    bad_ascii = tmp_path / "bad_ascii.ply"
    bad_ascii.write_bytes(b"ply\nformat ascii 1.0\nelement vertex 1\nend_header\n")
    with pytest.raises(ValueError):
        load_3dgs_ply(bad_ascii)

    bad_sh = tmp_path / "bad_sh.ply"
    hdr = (
        "ply\nformat binary_little_endian 1.0\nelement vertex 1\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n"
        "property float f_rest_0\nproperty float f_rest_2\n"
        "property float opacity\n"
        "property float scale_0\nproperty float scale_1\nproperty float scale_2\n"
        "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n"
        "end_header\n"
    ).encode("ascii")
    bad_sh.write_bytes(hdr + np.zeros(16, dtype="<f4").tobytes())
    with pytest.raises(ValueError):
        load_3dgs_ply(bad_sh)


def test_3dgs_binding_shell_hollow_and_shadow_inpainting():
    """Regression test for Astra P1-13 (shell>0 & true exterior bind gate), P2-02 (strict missing body), & P2-03 (k=1)."""
    # Radius 50 mm hollow sphere with shell = 2 mm -> center has true SDF +49 mm > 32 mm -> MUST stay unbound!
    s_shell = Nuxel(
        "sh0", np.array([0.0, 0.0, 0.06]), np.array([1.0, 0.0, 0.0, 0.0]),
        np.full(3, 0.05), np.array([1.0, 1.0]), sign=1, shell=0.002,
    )
    tab = NuxelBody("table", "fixed", [Nuxel("t0", np.array([0.0, 0.0, -0.02]), np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.4, 0.4, 0.02]), np.array([0.1, 0.1]))])
    world = NuxelWorld(field=PhysicsField(), bodies=[tab, NuxelBody("shell_obj", "rigid", [s_shell])], interactions=[])

    xyz = np.array([
        [0.0, 0.0, 0.06],     # center of hollow shell (SDF = +49 mm -> MUST be -1!)
        [0.05, 0.0, 0.06],    # on outer shell wall (SDF = 0 mm -> MUST bind to body 0!)
        [0.0, 0.0, 0.0],      # table under object shadow
        [0.25, 0.25, 0.0],    # clean sunlit table far away
        [-0.25, -0.25, 0.0],  # clean sunlit table far away
    ], dtype=np.float32)
    n = len(xyz)
    gs = GaussianSplatScene(
        xyz=xyz,
        f_dc=np.array([[0.1, 0.1, 0.1], [0.2, 0.2, 0.2], [-1.2, -1.2, -1.2], [0.8, 0.8, 0.8], [0.8, 0.8, 0.8]], dtype=np.float32),
        f_rest=np.zeros((n, 3, 3), dtype=np.float32),
        opacity_logit=np.full(n, 3.0, dtype=np.float32),
        log_scale=np.full((n, 3), math.log(0.005), dtype=np.float32),
        quat_wxyz=np.tile([1.0, 0.0, 0.0, 0.0], (n, 1)).astype(np.float32),
    )
    bound = bind_3dgs_to_nuxel(gs, world, table_z=0.0, table_guard_m=0.003, max_bind_dist_m=0.032)
    assert bound.body_idx[0] == -1, "Hollow shell interior center (SDF=+49mm) must NOT bind!"
    assert bound.body_idx[1] == 0, "Hollow shell surface point (SDF=0mm) must bind to body 0!"

    # P2-03: k_neighbors=1 must succeed without SciPy 1D AxisError!
    n_inp1 = inpaint_static_table_shadows(bound, table_z=0.0, shadow_margin_m=0.04, k_neighbors=1)
    assert n_inp1 >= 1
    assert float(bound.base_scene.f_dc[2, 0]) > 0.5  # dark shadow splat inpainted to clean table color!

    # P2-02: strict=True raises KeyError when MuJoCo model lacks a bound body
    m_empty = mujoco.MjModel.from_xml_string("<mujoco><worldbody><geom type='plane' size='1 1 0.1'/></worldbody></mujoco>")
    d_empty = mujoco.MjData(m_empty)
    with pytest.raises(KeyError):
        bound.sync_initial_poses_from_mujoco(m_empty, d_empty, strict=True)


def test_world_frame_com_impulse_equivalence_and_nuxel_table_geom_detection():
    """Regression test for Astra P0-06 (equal world-frame COM impulse regardless of body origin/orientation) & P0-07."""
    # Model A: CoACD-like offset origin (`body pos=0 0 0`, `inertial pos=0.12 -0.05 0.08`)
    xml_a = """<mujoco><worldbody>
      <body name="box" pos="0 0 0"><freejoint/>
        <inertial pos="0.12 -0.05 0.08" quat="1 0 0 0" mass="0.411" diaginertia="0.001 0.002 0.0015"/>
        <geom type="box" pos="0.12 -0.05 0.08" size="0.04 0.06 0.08"/>
      </body></worldbody></mujoco>"""
    # Model B: Nuxel-like COM origin rotated 90 deg around Z
    xml_b = """<mujoco><worldbody>
      <body name="box" pos="0.12 -0.05 0.08" quat="0.7071068 0 0 0.7071068"><freejoint/>
        <inertial pos="0 0 0" quat="1 0 0 0" mass="0.411" diaginertia="0.002 0.001 0.0015"/>
        <geom type="box" size="0.06 0.04 0.08"/>
      </body></worldbody></mujoco>"""
    v_target = np.array([0.0, -1.08, 0.0])
    w_target = np.array([6.8, 0.0, 0.0])
    for xml in (xml_a, xml_b):
        m = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "box")
        dof = int(m.jnt_dofadr[int(m.body_jntadr[bid])])
        R_b = d.xmat[bid].reshape(3, 3)
        r_com = d.xipos[bid] - d.xpos[bid]
        d.qvel[dof : dof + 3] = v_target - np.cross(w_target, r_com)
        d.qvel[dof + 3 : dof + 6] = R_b.T @ w_target
        mujoco.mj_forward(m, d)
        vel6 = np.zeros(6)
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, bid, vel6, 0)
        np.testing.assert_allclose(vel6[:3], w_target, atol=1e-10)
        np.testing.assert_allclose(vel6[3:6], v_target, atol=1e-10)

    # P0-07: Nuxel tabletop geom detection MUST find `table_t0` even when fixed body geoms live on worldbody!
    tab = NuxelBody("table", "fixed", [Nuxel("t0", np.array([0.0, 0.0, -0.02]), np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.5, 0.5, 0.02]), np.array([0.1, 0.1]))])
    mar = NuxelBody("marble", "rigid", [Nuxel("m0", np.array([0.0, 0.0, 0.03]), np.array([1.0, 0.0, 0.0, 0.0]), np.full(3, 0.01), np.array([1.0, 1.0]))])
    m_nux = mujoco.MjModel.from_xml_string(compile_to_mujoco_xml(NuxelWorld(field=PhysicsField(), bodies=[tab, mar], interactions=[])))
    d_nux = mujoco.MjData(m_nux)
    bid_tab = mujoco.mj_name2id(m_nux, mujoco.mjtObj.mjOBJ_BODY, "table")
    bid_mar = mujoco.mj_name2id(m_nux, mujoco.mjtObj.mjOBJ_BODY, "marble")
    table_gids = {
        g for g in range(m_nux.ngeom)
        if (bid_tab >= 0 and int(m_nux.geom_bodyid[g]) == bid_tab)
        or (mujoco.mj_id2name(m_nux, mujoco.mjtObj.mjOBJ_GEOM, g) or "") == "table"
        or (mujoco.mj_id2name(m_nux, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("table_")
    }
    assert len(table_gids) >= 1
    for _ in range(150):
        mujoco.mj_step(m_nux, d_nux)
    mujoco.mj_forward(m_nux, d_nux)
    touched = any(
        (int(m_nux.geom_bodyid[int(d_nux.contact[c].geom1)]) == bid_mar and int(d_nux.contact[c].geom2) in table_gids)
        or (int(m_nux.geom_bodyid[int(d_nux.contact[c].geom2)]) == bid_mar and int(d_nux.contact[c].geom1) in table_gids)
        for c in range(d_nux.ncon)
    )
    assert touched, "Nuxel marble resting on Nuxel tabletop MUST register floor contact!"


def test_real_serialized_nuxir_counterfactual_roundtrip():
    """Regression test for Astra P1-12 (real serialized NuxIR 1-token gravity & friction editing)."""
    p0 = Nuxel("p0", np.array([0.0, 0.0, 0.05]), np.array([1.0, 0.0, 0.0, 0.0]), np.full(3, 0.04), np.array([0.2, 0.2]))
    p0.belief.friction = GaussianParam(0.65, 0.05)
    w_earth = NuxelWorld(field=PhysicsField(gravity_mps2=(0.0, 0.0, -9.81)), bodies=[NuxelBody("b0", "rigid", [p0])], interactions=[])
    s_earth = w_earth.to_nuxir("json", include_diagnostics=False)
    assert s_earth.count('"gravity_mps2":[0.0,0.0,-9.81]') == 1
    s_lunar = s_earth.replace('"gravity_mps2":[0.0,0.0,-9.81]', '"gravity_mps2":[0.0,0.0,-1.62]', 1)
    w_lunar = NuxelWorld.from_nuxir(s_lunar, "json")
    assert w_lunar.field.gravity_mps2 == (0.0, 0.0, -1.62)
    assert json.loads(s_lunar)["bodies"] == json.loads(s_earth)["bodies"]

    s_ice = s_earth.replace('"friction":[0.65,0.05]', '"friction":[0.04,0.05]')
    w_ice = NuxelWorld.from_nuxir(s_ice, "json")
    assert abs(w_ice.bodies[0].nuxels[0].belief.friction.mean - 0.04) < 1e-12
    assert w_ice.field.gravity_mps2 == (0.0, 0.0, -9.81)


def test_cluttered_scene_fit_and_3dgs_mujoco_skinning():
    """End-to-end synthetic cluttered tabletop -> SceneFit -> 3DGS Binding -> Live MuJoCo 4.1.0 Step -> Render."""
    rng = np.random.default_rng(303)
    tx = rng.uniform(-0.35, 0.35, size=800)
    ty = rng.uniform(-0.28, 0.28, size=800)
    tz = rng.normal(0.0, 0.001, size=800)
    table_pts = np.stack([tx, ty, tz], axis=1)

    import trimesh

    m1 = trimesh.creation.box(extents=[0.08, 0.06, 0.08])
    m1.apply_translation([-0.15, -0.05, 0.04])
    m2 = trimesh.creation.cylinder(radius=0.035, height=0.09, sections=32)
    m2.apply_translation([0.02, 0.06, 0.045])
    m3a = trimesh.creation.box(extents=[0.11, 0.036, 0.05])
    m3a.apply_translation([0.17, -0.03, 0.025])
    m3b = trimesh.creation.box(extents=[0.036, 0.09, 0.05])
    m3b.apply_translation([0.205, 0.035, 0.025])
    m3 = trimesh.util.concatenate([m3a, m3b])

    p1 = np.asarray(trimesh.sample.sample_surface(m1, 500, seed=1)[0], dtype=np.float64) + rng.normal(0, 0.0008, (500, 3))
    p2 = np.asarray(trimesh.sample.sample_surface(m2, 500, seed=2)[0], dtype=np.float64) + rng.normal(0, 0.0008, (500, 3))
    p3 = np.asarray(trimesh.sample.sample_surface(m3, 650, seed=3)[0], dtype=np.float64) + rng.normal(0, 0.0008, (650, 3))
    all_pts = np.vstack([table_pts, p1, p2, p3])

    floaters = rng.uniform(-0.3, 0.3, size=(40, 3))
    floaters[:, 2] += 0.25
    xyz = np.vstack([all_pts, floaters]).astype(np.float32)
    n_tot = len(xyz)
    op = np.full(n_tot, 2.5, dtype=np.float32)
    op[-40:] = -4.0
    q = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (n_tot, 1))
    gs = GaussianSplatScene(
        xyz=xyz,
        f_dc=rng.uniform(-0.8, 0.8, size=(n_tot, 3)).astype(np.float32),
        f_rest=rng.normal(scale=0.05, size=(n_tot, 15, 3)).astype(np.float32),
        opacity_logit=op,
        log_scale=np.full((n_tot, 3), math.log(0.005), dtype=np.float32),
        quat_wxyz=q,
    )

    sc_cfg = SceneFitConfig(table_z_known=None, cluster_radius_m=0.035, n_scene_workers=3, n_part_workers=2, seed=42)
    fit_res, bound = extract_nuxel_from_3dgs(gs, scene_config=sc_cfg)
    assert abs(fit_res.table_plane.table_z) < 0.004
    assert fit_res.n_objects == 3
    assert fit_res.fit_time_s < 8.0
    assert int(np.sum(bound.body_idx[: len(table_pts)] == -1)) >= int(0.95 * len(table_pts))
    assert all(cnt >= 150 for cnt in bound.bound_counts.values())

    xml = compile_to_mujoco_xml(fit_res.world)
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    dyn0 = bound.dynamic_body_ids[0]
    bid0 = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, dyn0)
    bound.sync_initial_poses_from_mujoco(m, d, strict=True)
    jnt_adr = m.body_jntadr[bid0]
    dof_adr = m.jnt_dofadr[jnt_adr]
    d.qvel[dof_adr : dof_adr + 6] = [0.65, 0.15, 0.0, 0.0, 0.0, 3.5]
    for _ in range(150):
        mujoco.mj_step(m, d)
    mujoco.mj_forward(m, d)
    assert np.all(np.isfinite(d.qpos))

    gs_after = bound.step_from_mujoco(m, d)
    mask0 = bound.body_idx == 0
    mask_bg = bound.body_idx == -1
    disp0 = float(np.mean(np.linalg.norm(gs_after.xyz[mask0] - gs.xyz[mask0], axis=1)))
    disp_bg = float(np.max(np.linalg.norm(gs_after.xyz[mask_bg] - gs.xyz[mask_bg], axis=1)))
    assert disp0 > 0.02
    assert disp_bg == 0.0

    V = look_at_viewmat(np.array([0.0, -0.65, 0.45]), np.array([0.0, 0.0, 0.04]))
    K = intrinsics_from_fov(160, 120)
    img = render_3dgs_cpu_preview(gs_after, V, K, 160, 120)
    assert img.shape == (120, 160, 3) and img.dtype == np.uint8


def test_sync_initial_poses_from_mujoco_zero_frame0_drift():
    """Verify Bound3DGSScene.sync_initial_poses_from_mujoco gives near-zero float32 frame-0 drift (xyz, quat, SH3)."""
    rng = np.random.default_rng(77)
    s0 = Nuxel(
        "p0",
        np.array([0.12, -0.08, 0.045]),
        quat_normalize(np.array([0.88, 0.15, -0.22, 0.39])),
        np.array([0.04, 0.035, 0.045]),
        np.array([0.25, 0.90]),
        sign=1,
    )
    s1 = Nuxel(
        "p1",
        np.array([0.17, -0.06, 0.052]),
        quat_normalize(np.array([0.92, -0.1, 0.35, 0.12])),
        np.array([0.025, 0.012, 0.015]),
        np.array([0.35, 0.85]),
        sign=1,
        level=1,
        parent_pid="p0",
    )
    tab = NuxelBody("table", "fixed", [Nuxel("t0", np.array([0.0, 0.0, -0.02]), np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.5, 0.5, 0.02]), np.array([0.1, 0.1]))])
    body = NuxelBody("rot_tool", "rigid", [s0, s1], smooth_min_k=450.0)
    world = NuxelWorld(field=PhysicsField(), bodies=[tab, body], interactions=[])

    pts_obj = rng.normal(loc=[0.13, -0.075, 0.048], scale=0.022, size=(120, 3))
    pts_tab = np.column_stack([rng.uniform(-0.3, 0.3, 60), rng.uniform(-0.3, 0.3, 60), np.zeros(60)])
    xyz = np.vstack([pts_obj, pts_tab]).astype(np.float32)
    n = len(xyz)
    q = rng.normal(size=(n, 4)).astype(np.float32)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    gs = GaussianSplatScene(
        xyz=xyz,
        f_dc=rng.uniform(-0.5, 0.5, size=(n, 3)).astype(np.float32),
        f_rest=rng.normal(scale=0.08, size=(n, 15, 3)).astype(np.float32),
        opacity_logit=np.full(n, 2.5, dtype=np.float32),
        log_scale=np.full((n, 3), math.log(0.004), dtype=np.float32),
        quat_wxyz=q,
    )
    bound = bind_3dgs_to_nuxel(gs, world, table_z=0.0, table_guard_m=0.004, max_bind_dist_m=0.04)
    assert bound.bound_counts["rot_tool"] > 80

    xml = compile_to_mujoco_xml(world)
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    missing = bound.sync_initial_poses_from_mujoco(m, d, strict=True)
    assert missing == []
    gs0 = bound.step_from_mujoco(m, d)
    np.testing.assert_allclose(gs0.xyz, gs.xyz, atol=1e-6)
    np.testing.assert_allclose(gs0.f_rest, gs.f_rest, atol=1e-6)
    # Quaternion sign-invariant parity (q and -q represent the same rotation)
    q_dots = np.abs(np.sum(gs0.quat_wxyz * gs.quat_wxyz, axis=1))
    assert float(np.min(q_dots)) > 1.0 - 1e-6


def test_gsplat_cuda_render_smoke():
    """Verify official gsplat CUDA rasterization when a CUDA GPU is available."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("No CUDA GPU available")
    pytest.importorskip("gsplat")
    from nuxel.gs_bridge import render_3dgs_gsplat

    rng = np.random.default_rng(11)
    n = 128
    q = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (n, 1))
    sc = GaussianSplatScene(
        xyz=rng.uniform(-0.08, 0.08, size=(n, 3)).astype(np.float32) + np.array([0.0, 0.0, 0.08], dtype=np.float32),
        f_dc=np.full((n, 3), 0.8, dtype=np.float32),
        f_rest=np.zeros((n, 15, 3), dtype=np.float32),
        opacity_logit=np.full(n, 3.0, dtype=np.float32),
        log_scale=np.full((n, 3), math.log(0.012), dtype=np.float32),
        quat_wxyz=q,
    )
    V = look_at_viewmat(np.array([0.0, -0.45, 0.25]), np.array([0.0, 0.0, 0.08]))
    K = intrinsics_from_fov(160, 120)
    img = render_3dgs_gsplat(sc, V, K, 160, 120, device="cuda")
    assert img.shape == (120, 160, 3) and img.dtype == np.uint8
    assert float(img.mean()) > 15.0


def test_astra_r2_production_mdl_fallback_and_offset_sphere_deoverlap():
    """Direct production regression tests for Astra P1-R2-01 (MDL fallback) & P1-R2-02 (offset 80 mm spheres)."""
    from nuxel.multipart_fast import _causal_mdl_score_c99, scene_native_has_openmp
    from nuxel.multipart_fit import MultiPartFitConfig

    lib = get_scene_native_lib()
    assert lib is not None
    rng = np.random.default_rng(77)
    pts = rng.uniform(-0.04, 0.04, size=(120, 3)) + np.array([0.0, 0.0, 0.05])
    mp_cfg = MultiPartFitConfig()

    # 1. 33 solids, 17 cavities, and n_surf=0 MUST cleanly fall back to v2.5 _causal_mdl_score without TypeError!
    s33 = [Nuxel(f"s{i}", np.array([i * 0.08, 0.0, 0.05]), np.array([1.0, 0.0, 0.0, 0.0]), np.full(3, 0.03), np.array([1.0, 1.0]), sign=1) for i in range(33)]
    sc33, st33 = _causal_mdl_score_c99(lib, NuxelBody("b33", "rigid", s33, smooth_min_k=45.0), pts, None, 0.0, mp_cfg, seed=0)
    assert math.isfinite(sc33) and "mean_s2m" in st33

    base = Nuxel("s0", np.array([0.0, 0.0, 0.05]), np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.35, 0.05, 0.05]), np.array([0.1, 0.1]), sign=1)
    c17 = [Nuxel(f"c{i}", np.array([-0.28 + i * 0.035, 0.0, 0.05]), np.array([1.0, 0.0, 0.0, 0.0]), np.full(3, 0.012), np.array([1.0, 1.0]), sign=-1, parent_pid="s0") for i in range(17)]
    sc17, _ = _causal_mdl_score_c99(lib, NuxelBody("b17", "rigid", [base] + c17, smooth_min_k=45.0), pts, None, 0.0, mp_cfg, seed=0)
    assert math.isfinite(sc17)

    sc0, _ = _causal_mdl_score_c99(lib, NuxelBody("b1", "rigid", [base], smooth_min_k=45.0), pts, None, 0.0, mp_cfg, seed=0, n_surf=0)
    assert math.isfinite(sc0)

    # 2. P1-R2-02: Two radius-80 mm spheres offset 0.5 mm at 1.25 rad -> MUST resolve analytical penetration to < 0.2 mm!
    dx = 0.0005 * math.cos(1.25)
    dy = 0.0005 * math.sin(1.25)
    ba = NuxelBody("a", "rigid", [Nuxel("p0", np.array([0.0, 0.0, 0.08]), np.array([1.0, 0.0, 0.0, 0.0]), np.full(3, 0.08), np.array([1.0, 1.0]), sign=1)])
    bb = NuxelBody("b", "rigid", [Nuxel("p0", np.array([dx, dy, 0.08]), np.array([1.0, 0.0, 0.0, 0.0]), np.full(3, 0.08), np.array([1.0, 1.0]), sign=1)])
    info = resolve_scene_interpenetrations_detailed([ba, bb], margin_m=0.0015, max_iters=30)
    true_dist_m = float(np.linalg.norm(bb.nuxels[0].pos - ba.nuxels[0].pos))
    analytical_rem_mm = max(0.0, (0.160 - true_dist_m) * 1000.0)
    assert info["converged"] is True
    assert analytical_rem_mm < 0.2, f"Analytical residual overlap too large: {analytical_rem_mm:.3f} mm"

    # 3. P2-R2-01 & P2-R2-03: Reject all-zero/NaN quaternions and NaN max_bind_dist_m!
    with pytest.raises(ValueError):
        GaussianSplatScene(
            xyz=np.zeros((2, 3), dtype=np.float32),
            f_dc=np.zeros((2, 3), dtype=np.float32),
            f_rest=np.zeros((2, 0, 3), dtype=np.float32),
            opacity_logit=np.zeros(2, dtype=np.float32),
            log_scale=np.zeros((2, 3), dtype=np.float32),
            quat_wxyz=np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]], dtype=np.float32),
        )
    with pytest.raises(ValueError):
        GaussianSplatScene(
            xyz=np.zeros((1, 3), dtype=np.float32),
            f_dc=np.zeros((1, 3), dtype=np.float32),
            f_rest=np.zeros((1, 0, 3), dtype=np.float32),
            opacity_logit=np.zeros(1, dtype=np.float32),
            log_scale=np.zeros((1, 3), dtype=np.float32),
            quat_wxyz=np.array([[float("nan"), 0.0, 0.0, 0.0]], dtype=np.float32),
        )
    valid_gs = GaussianSplatScene(
        xyz=np.array([[0.0, 0.0, 0.05]], dtype=np.float32),
        f_dc=np.zeros((1, 3), dtype=np.float32),
        f_rest=np.zeros((1, 0, 3), dtype=np.float32),
        opacity_logit=np.array([2.0], dtype=np.float32),
        log_scale=np.full((1, 3), -5.0, dtype=np.float32),
        quat_wxyz=np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
    )
    w_small = NuxelWorld(field=PhysicsField(), bodies=[NuxelBody("b0", "rigid", [base])], interactions=[])
    with pytest.raises(ValueError):
        bind_3dgs_to_nuxel(valid_gs, w_small, max_bind_dist_m=float("nan"))

    # 4. P2-R2-02: Honest SceneFitResult.backend matches actual compiled OpenMP status!
    sc_pts = np.vstack([
        np.column_stack([rng.uniform(-0.3, 0.3, 150), rng.uniform(-0.3, 0.3, 150), np.zeros(150)]),
        pts,
    ])
    sc_res = fit_cluttered_scene_to_nuxel(
        sc_pts, config=SceneFitConfig(table_z_known=0.0, min_instance_points=40, n_scene_workers=1, n_part_workers=1, seed=0)
    )
    if scene_native_has_openmp():
        assert sc_res.backend == "c99-openmp-scene-multipart"
    else:
        assert sc_res.backend == "c99-scene-multipart"


def test_astra_r2_production_hollow_ledge_rejection_tilt_stats_and_video_labels(tmp_path: Path):
    """Direct production regression tests for P0-R2-01/P0-R3-01, P1-R3-01/P1-R4-01, P1-R2-03/04, P2-R2-03/05, & P2-R3-01."""
    from experiments.run_v26_3dgs_physics import _marble_status_label
    from experiments.run_v26_scene_showdown import (
        _compute_max_gravity_tilt_deg,
        _eval_cluttered_marble_catch_in_full_scene,
        _eval_cluttered_scene_mujoco_fps_and_drift,
        _exact_scene_signflip_p,
        _exact_wilcoxon_p,
        _harmonize_obb_body_belief,
    )
    from nuxel.multipart_bench import deserialize_nuxel_v25_wire, serialize_nuxel_v25_wire
    from nuxel.real_fit import fit_obb_baseline

    tab = NuxelBody("table", "fixed", [Nuxel("t0", np.array([0.0, 0.0, -0.02]), np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.5, 0.5, 0.02]), np.array([0.1, 0.1]))])

    # 1A. P0-R2-01: Astra's exact 100 mm solid L-shaped step MUST be rejected!
    ledge_base = Nuxel("s0", np.array([0.0, 0.0, 0.020]), np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.05, 0.05, 0.020]), np.array([0.1, 0.1]), sign=1)
    ledge_back = Nuxel("s1", np.array([-0.035, 0.0, 0.050]), np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.015, 0.05, 0.050]), np.array([0.1, 0.1]), sign=1)
    l_step = NuxelBody("solid_l_step", "rigid", [ledge_base, ledge_back])
    w_step = NuxelWorld(field=PhysicsField(), bodies=[tab, l_step], interactions=[])
    ev_step = _eval_cluttered_marble_catch_in_full_scene(
        "nuxel", w_step, "solid_l_step", np.array([0.015, 0.0]), 0.100, tmp_path / "lstep"
    )
    assert ev_step["caught"] is False and ev_step["max_open_gap_rays"] >= 8

    # 1B. P0-R3-01: Astra's narrow 17 mm x 200 mm open straight channel at 0 deg, 5 deg, & 22.5 deg MUST ALL be rejected!
    for deg in (0.0, 5.0, 22.5):
        ang = math.radians(deg)
        ca, sa = math.cos(ang), math.sin(ang)
        qa = np.array([math.cos(0.5 * ang), 0.0, 0.0, math.sin(0.5 * ang)], dtype=np.float64)
        # 200 mm long, 17 mm clear inner width -> walls offset by +/- (8.5mm + 7.5mm) = +/- 16.0mm
        flr = Nuxel("f0", np.array([0.0, 0.0, 0.010]), qa, np.array([0.100, 0.0235, 0.010]), np.array([0.1, 0.1]), sign=1)
        wl = Nuxel("wl", np.array([-0.016 * sa, 0.016 * ca, 0.050]), qa, np.array([0.100, 0.0075, 0.050]), np.array([0.1, 0.1]), sign=1)
        wr = Nuxel("wr", np.array([0.016 * sa, -0.016 * ca, 0.050]), qa, np.array([0.100, 0.0075, 0.050]), np.array([0.1, 0.1]), sign=1)
        w_slot = NuxelWorld(field=PhysicsField(), bodies=[tab, NuxelBody("open_slot", "rigid", [flr, wl, wr])], interactions=[])
        ev_slot = _eval_cluttered_marble_catch_in_full_scene(
            "nuxel", w_slot, "open_slot", np.array([0.0, 0.0]), 0.100, tmp_path / f"slot_{int(deg)}"
        )
        assert ev_slot["caught"] is False, f"17mm open channel at {deg} deg must NOT pass: {ev_slot}"
        assert ev_slot["max_open_gap_rays"] >= 8

    # 2A. P1-R3-01: Sub-millimeter air gap (0.04 mm) between cup floor (49.92 mm) and ball (r=10mm, z=59.96mm) -> 0.0 mm overlap!
    mug_s = Nuxel("s0", np.array([0.0, 0.0, 0.05]), np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.045, 0.045, 0.05]), np.array([0.2, 1.0]), sign=1)
    mug_c = Nuxel("c0", np.array([0.0, 0.0, 0.07492]), np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.034, 0.034, 0.025]), np.array([0.2, 1.0]), sign=-1, parent_pid="s0")
    b_mug_gap = NuxelBody("mug_gap", "rigid", [mug_s.clone(), mug_c.clone()], smooth_min_k=450.0)
    b_ball_gap = NuxelBody("ball_gap", "rigid", [Nuxel("b0", np.array([0.0, 0.0, 0.05996]), np.array([1.0, 0.0, 0.0, 0.0]), np.full(3, 0.010), np.array([1.0, 1.0]), sign=1)])
    pos_gap0 = b_ball_gap.nuxels[0].pos.copy()
    deov_gap = resolve_scene_interpenetrations_detailed([b_mug_gap, b_ball_gap], margin_m=0.0015, max_iters=10)
    assert deov_gap["initial_overlap_mm"] == 0.0
    assert float(np.linalg.norm(b_ball_gap.nuxels[0].pos - pos_gap0)) == 0.0

    # 2B. P1-R4-01: Ball inside hollow mug grazing +X inner wall (offset 24.5 mm, 0.5 mm penetration) MUST resolve INWARD!
    mug_c2 = Nuxel("c0", np.array([0.0, 0.0, 0.06]), np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.034, 0.034, 0.045]), np.array([0.2, 1.0]), sign=-1, parent_pid="s0")
    b_mug_in = NuxelBody("mug_in", "rigid", [mug_s.clone(), mug_c2.clone()], smooth_min_k=450.0)
    b_ball_in = NuxelBody("ball_in", "rigid", [Nuxel("b0", np.array([0.0245, 0.0, 0.055]), np.array([1.0, 0.0, 0.0, 0.0]), np.full(3, 0.010), np.array([1.0, 1.0]), sign=1)])
    deov_in = resolve_scene_interpenetrations_detailed([b_mug_in, b_ball_in], margin_m=0.0015, max_iters=10)
    rel_xy = float(np.linalg.norm(b_ball_in.nuxels[0].pos[:2] - b_mug_in.nuxels[0].pos[:2]))
    assert deov_in["converged"] is True
    assert rel_xy < 0.0245, f"Ball must move INWARD away from inner wall, not through wall (rel_xy={rel_xy*1000:.2f} mm)"

    # 2C. P1-R5-01: Off-axis 52 deg, z=65mm shallow 0.4 mm cup-wall penetration MUST be detected and resolved inward!
    b_mug_52 = NuxelBody("mug_52", "rigid", [mug_s.clone(), mug_c2.clone()], smooth_min_k=450.0)
    b_ball_52 = NuxelBody("ball_52", "rigid", [Nuxel("b0", np.array([0.015022140, 0.019227462, 0.065]), np.array([1.0, 0.0, 0.0, 0.0]), np.full(3, 0.010), np.array([1.0, 1.0]), sign=1)])
    deov_52 = resolve_scene_interpenetrations_detailed([b_mug_52, b_ball_52], margin_m=0.0015, max_iters=10)
    rel_xy_52 = float(np.linalg.norm(b_ball_52.nuxels[0].pos[:2] - b_mug_52.nuxels[0].pos[:2]))
    assert deov_52["initial_overlap_mm"] > 0.30, f"Missed 52 deg 0.4 mm overlap: {deov_52}"
    assert deov_52["converged"] is True and deov_52["remaining_overlap_mm"] == 0.0
    assert rel_xy_52 < 0.0244, f"52 deg grazing ball must resolve inward (rel_xy={rel_xy_52*1000:.2f} mm)"

    # 2D. P1-R6-01 & P2-R6-01: Astra's exact 10 deg Y-tilted hollow mug with 0.15 mm shallow penetration in BOTH orders!
    ang10 = math.radians(10.0)
    q10 = np.array([math.cos(0.5 * ang10), 0.0, math.sin(0.5 * ang10), 0.0], dtype=np.float64)
    R10 = quat_to_rotmat(q10)
    piv = np.array([0.0, 0.0, 0.050], dtype=np.float64)
    ms10 = Nuxel("s0", piv.copy(), q10.copy(), np.array([0.045, 0.045, 0.050]), np.array([0.2, 1.0]), sign=1)
    mc10 = Nuxel("c0", piv + R10 @ np.array([0.0, 0.0, 0.010]), q10.copy(), np.array([0.034, 0.034, 0.045]), np.array([0.2, 1.0]), sign=-1, parent_pid="s0")
    ball10_pos = piv + R10 @ np.array([0.02415, 0.0, 0.015])
    for swap in (False, True):
        bm10 = NuxelBody("mug_t10", "rigid", [ms10.clone(), mc10.clone()], smooth_min_k=450.0)
        bb10 = NuxelBody("ball_t10", "rigid", [Nuxel("b0", ball10_pos.copy(), np.array([1.0, 0.0, 0.0, 0.0]), np.full(3, 0.010), np.array([1.0, 1.0]), sign=1)])
        pair10 = [bb10, bm10] if swap else [bm10, bb10]
        deov_10 = resolve_scene_interpenetrations_detailed(pair10, margin_m=0.0015, max_iters=10)
        assert deov_10["initial_overlap_mm"] >= 0.12, f"Missed 10deg 0.15mm overlap (swap={swap}): {deov_10}"
        assert deov_10["converged"] is True and deov_10["remaining_overlap_mm"] == 0.0, f"Unconverged 10deg (swap={swap}): {deov_10}"

    # 3. P1-R2-03: Call PRODUCTION _compute_max_gravity_tilt_deg on real MuJoCo 90 deg yaw & 90 deg roll poses!
    xml_rot = "<mujoco><worldbody><body name='b' pos='0 0 0.5'><freejoint/><geom type='box' size='0.05 0.04 0.03'/></body></worldbody></mujoco>"
    m_rot = mujoco.MjModel.from_xml_string(xml_rot)
    d_rot = mujoco.MjData(m_rot)
    mujoco.mj_forward(m_rot, d_rot)
    up0 = d_rot.xmat[1].reshape(3, 3)[:, 2:3].T.copy()
    d_rot.qpos[3:7] = [math.cos(math.pi / 4.0), 0.0, 0.0, math.sin(math.pi / 4.0)]
    mujoco.mj_forward(m_rot, d_rot)
    up_yaw = d_rot.xmat[1].reshape(3, 3)[:, 2:3].T.copy()
    assert _compute_max_gravity_tilt_deg(up0, up_yaw) < 1e-6
    d_rot.qpos[3:7] = [math.cos(math.pi / 4.0), math.sin(math.pi / 4.0), 0.0, 0.0]
    mujoco.mj_forward(m_rot, d_rot)
    up_roll = d_rot.xmat[1].reshape(3, 3)[:, 2:3].T.copy()
    assert abs(_compute_max_gravity_tilt_deg(up0, up_roll) - 90.0) < 1e-6

    # 4. P1-R2-04: Call PRODUCTION _harmonize_obb_body_belief and verify exact MuJoCo mass/friction parity vs wire!
    pts_obb = np.random.default_rng(37).uniform(-0.04, 0.04, (400, 3)) + np.array([0.0, 0.0, 0.05])
    obb_b = _harmonize_obb_body_belief(fit_obb_baseline(pts_obb, table_z=0.0, body_id="obb_chk").body)
    obb_rt = deserialize_nuxel_v25_wire(serialize_nuxel_v25_wire(obb_b)["utf8_payload"])
    m_pre = mujoco.MjModel.from_xml_string(compile_to_mujoco_xml(NuxelWorld(field=PhysicsField(), bodies=[obb_b], interactions=[])))
    m_post = mujoco.MjModel.from_xml_string(compile_to_mujoco_xml(NuxelWorld(field=PhysicsField(), bodies=[obb_rt], interactions=[])))
    assert abs(float(m_pre.body_mass[-1]) - float(m_post.body_mass[-1])) < 1e-6
    assert abs(float(m_pre.geom_friction[-1, 0]) - float(m_post.geom_friction[-1, 0])) < 1e-6

    # 5. P2-R2-03: Native C99 bind_gaussians_to_world_c directly rejects nan, +inf, -inf with -1!
    lib = get_scene_native_lib()
    assert lib is not None
    c_dp = ctypes.POINTER(ctypes.c_double)
    c_ip = ctypes.POINTER(ctypes.c_int)
    z_arr = np.zeros(19, dtype=np.float64)
    so_arr = np.array([0], dtype=np.int32)
    sc_arr = np.array([1], dtype=np.int32)
    k_arr = np.array([45.0], dtype=np.float64)
    out_i = np.zeros(1, dtype=np.int32)
    for bad_d in (float("nan"), float("inf"), float("-inf")):
        rc_b = int(lib.bind_gaussians_to_world_c(
            z_arr.ctypes.data_as(c_dp), 1, 1, 1,
            so_arr.ctypes.data_as(c_ip), sc_arr.ctypes.data_as(c_ip), z_arr.ctypes.data_as(c_dp),
            0, c_ip(), c_ip(), c_dp(), c_ip(),
            k_arr.ctypes.data_as(c_dp), c_ip(), bad_d,
            out_i.ctypes.data_as(c_ip), c_dp(),
        ))
        assert rc_b == -1

    # 6. P1-R2-06 + P2-R3-01: Velocity-driven status formatter handles poised, descending, low-speed rising (+0.4mm), & caught!
    assert "poised" in _marble_status_label(0, 172.0, False, 0.0)
    lbl_desc = _marble_status_label(5, 110.0, False, -12.0)
    assert "descending" in lbl_desc.lower() and "caught" not in lbl_desc.lower()
    lbl_rise_slow = _marble_status_label(10, 79.37, False, +0.4)
    assert "bouncing" in lbl_rise_slow.lower() and "descending" not in lbl_rise_slow.lower() and "caught" not in lbl_rise_slow.lower()
    assert "caught" in _marble_status_label(25, 61.6, True, 0.0).lower()

    # 7. Exact statistical helpers
    assert abs(_exact_scene_signflip_p(np.array([1, 1, 1, 1])) - 2.0 / 16.0) < 1e-12
    assert abs(_exact_wilcoxon_p(np.array([1.0, 2.0, 3.0, 4.0])) - 2.0 / 16.0) < 1e-12

    # 8. End-to-end artifact regression verification when benchmark outputs are present
    repo_root = Path(__file__).resolve().parents[1]
    mp4_p = repo_root / "docs" / "assets" / "nuxel_3dgs_physics_showcase.mp4"
    j3d = repo_root / "results_v26_scene_3dgs" / "v26_3dgs_physics_results.json"
    jsc = repo_root / "results_v26_scene_3dgs" / "v26_scene_showdown_results.json"
    if mp4_p.exists() and j3d.exists():
        assert b"avc1" in mp4_p.read_bytes(), "Showcase MP4 must be H.264 avc1"
        d3 = json.loads(j3d.read_text())
        assert d3["media"]["video_codec"] == "avc1"
        assert d3["pipeline_assumptions"]["runtime_thread_budget"]["process_omp_num_threads"] == "1"
        assert d3["rollouts"]["nuxel_earth"]["marble_caught_hist"][9] is False
        assert d3["rollouts"]["nuxel_earth"]["marble_caught_hist"][10] is False
    if jsc.exists():
        dsc = json.loads(jsc.read_text())
        assert dsc["scene_cache_hits"] == 0
        for sc_row in dsc["scenes"]:
            for out in sc_row["methods"]["Scene_Nuxel_Fast"]["hollow_outcomes"]:
                if out["caught"]:
                    assert out["enclosure_rays_hit"] == 360 and out["max_open_gap_rays"] == 0

