"""Comprehensive unit, adversarial physics, provenance, and statistical tests for Nuxel v2.5 (`Multi-Part Real2Nuxel`)."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import mujoco
import numpy as np
import pytest
import trimesh
from scipy.spatial import ConvexHull, cKDTree
from scipy.stats import rankdata, wilcoxon

from experiments.run_v25_multipart_showdown import (
    _bodies_bit_identical,
    _body_canonical_geom_sha256,
    _wilcoxon_exact_dp,
)
from nuxel.fast_fit import fit_real_pointcloud_to_nuxel_fast, get_fit_native_lib
from nuxel.multipart_bench import (
    CAUSAL_PRIOR_MASS_KG,
    FRANKA_MAX_OPEN_M,
    JAW_LIMIT_TOL_MM,
    _build_nuxel_twin_grasp_xml,
    _execute_grasp_in_model,
    build_voxel_closed_rep_v25,
    deserialize_mesh_v25_wire,
    deserialize_nuxel_v25_wire,
    deserialize_voxel_v25_wire,
    extract_nuxel_hybrid_grasp_pool,
    extract_thin_grasp_from_surface,
    select_twin_verified_grasp,
    serialize_mesh_v25_wire,
    serialize_nuxel_v25_wire,
    serialize_voxel_v25_wire,
)
from nuxel.multipart_fit import (
    MultiPartFitConfig,
    _causal_mdl_score,
    _enforce_combined_body_table_non_penetration,
    _enforce_table_non_penetration,
    _fit_residual_attachments,
    _primitive_has_live_material,
    _primitive_min_z_world,
    _sample_body_surface_fast,
    eval_body_sdf_v25,
    extract_graspable_subparts,
    fit_real_pointcloud_to_nuxel_multipart,
    sample_body_surface_v25,
)
from nuxel.primitives import Nuxel, NuxelBody, quat_normalize, quat_to_rotmat, rotmat_to_quat
from nuxel.real_fit import RealFitConfig, chamfer_distance_and_fscore, sample_body_surface

ROOT = Path(__file__).resolve().parents[1]


def _make_synthetic_box_pts(center: list[float], half_sz: list[float], n: int, seed: int) -> np.ndarray:
    """Sample points on the 6 faces of an axis-aligned box."""
    rng = np.random.default_rng(seed)
    a, b, c = [float(x) for x in half_sz]
    areas = np.array([b * c, b * c, a * c, a * c, a * b, a * b], dtype=np.float64)
    probs = areas / np.sum(areas)
    f = rng.choice(6, size=n, p=probs)
    u = rng.uniform(-1.0, 1.0, size=(n, 3))
    u[f == 0, 0] = 1.0
    u[f == 1, 0] = -1.0
    u[f == 2, 1] = 1.0
    u[f == 3, 1] = -1.0
    u[f == 4, 2] = 1.0
    u[f == 5, 2] = -1.0
    return u * np.asarray(half_sz)[None, :] + np.asarray(center)[None, :]


def test_simple_box_bit_identical_zero_regression_all_params():
    """Simple solid must preserve bit-identical geometry across EVERY parameter and report true wall-clock time."""
    pts = _make_synthetic_box_pts([0.0, 0.0, 0.05], [0.04, 0.03, 0.05], n=600, seed=11)
    vis = pts[pts[:, 2] >= 0.004]
    rng = np.random.default_rng(12)
    vis = vis + rng.normal(0.0, 0.0008, size=vis.shape)
    cams = np.tile(np.array([[0.35, 0.25, 0.45]]), (len(vis), 1))
    cfg = RealFitConfig(mode="adaptive", seed=7)

    r_single = fit_real_pointcloud_to_nuxel_fast(vis, camera_origins=cams, table_z=0.0, config=cfg)
    r_multi = fit_real_pointcloud_to_nuxel_multipart(vis, camera_origins=cams, table_z=0.0, config=cfg)

    assert r_multi.n_primitives == r_single.n_primitives == 1
    assert r_multi.has_cavity == r_single.has_cavity is False
    assert _bodies_bit_identical(r_single.body, r_multi.body) is True
    assert r_multi.fit_time_s > 0.0 and math.isfinite(r_multi.fit_time_s)


def test_synthetic_l_tool_multipart_decomposition_and_handle_extraction():
    """L-shaped tool (wide head + thin handle) decomposes into >=2 parts with sharp Chamfer drop & non-penetration."""
    head = _make_synthetic_box_pts([0.0, 0.0, 0.030], [0.055, 0.055, 0.030], n=450, seed=21)
    handle = _make_synthetic_box_pts([0.115, 0.0, 0.022], [0.065, 0.012, 0.014], n=350, seed=22)
    gt_pts = np.vstack([head, handle])
    vis = gt_pts[gt_pts[:, 2] >= 0.004]
    rng = np.random.default_rng(23)
    vis = vis + rng.normal(0.0, 0.0008, size=vis.shape)
    cams = np.tile(np.array([[0.10, 0.40, 0.50]]), (len(vis), 1))
    cfg = RealFitConfig(mode="adaptive", seed=5)

    r_s = fit_real_pointcloud_to_nuxel_fast(vis, camera_origins=cams, table_z=0.0, config=cfg)
    r_m = fit_real_pointcloud_to_nuxel_multipart(vis, camera_origins=cams, table_z=0.0, config=cfg)

    ch_s = chamfer_distance_and_fscore(sample_body_surface(r_s.body, 1500, seed=0), gt_pts)["chamfer_mm"]
    ch_m = chamfer_distance_and_fscore(sample_body_surface(r_m.body, 1500, seed=0), gt_pts)["chamfer_mm"]

    assert 2 <= sum(1 for p in r_m.body.nuxels if p.sign > 0) <= 4
    assert ch_m < 0.60 * ch_s and ch_m < 7.0
    # Strict taper-aware tabletop non-penetration on every positive primitive
    for p in r_m.body.nuxels:
        if p.sign > 0:
            assert _primitive_min_z_world(p) >= -0.0002

    cands = extract_graspable_subparts(r_m.body, max_grip_width_m=0.070, table_z=0.0)
    assert len(cands) >= 1 and cands[0]["grip_width_m"] <= 0.045 and cands[0]["is_secondary_part"] is True


def test_tilted_tapered_strict_table_non_penetration():
    """Tapered + tilted primitive clamped against table_z=0 must have min_z_world >= -0.0001 m."""
    ang = math.radians(38.0)
    R = np.array([
        [math.cos(ang), 0.0, math.sin(ang)],
        [0.0, 1.0, 0.0],
        [-math.sin(ang), 0.0, math.cos(ang)],
    ], dtype=np.float64)
    p = Nuxel(
        pid="p_tilt",
        pos=np.array([0.0, 0.0, 0.020]),
        quat=quat_normalize(rotmat_to_quat(R)),
        size=np.array([0.040, 0.035, 0.050]),
        eps=np.array([0.20, 0.25]),
        taper=np.array([0.45, -0.35]),
        sign=1,
    )
    assert _primitive_min_z_world(p) < -0.010
    pts_above = np.array([[0.0, 0.0, 0.01], [0.02, 0.01, 0.07], [-0.02, -0.01, 0.05]], dtype=np.float64)
    p_clamped = _enforce_table_non_penetration(p, table_z=0.0, pts_fit=pts_above, min_sz=0.004)
    assert _primitive_min_z_world(p_clamped) >= -0.0001
    surf = _sample_body_surface_fast(NuxelBody("b", "rigid", [p_clamped]), n_samples=500, seed=1)
    assert float(np.min(surf[:, 2])) >= -0.0001


def test_max_positive_parts_budget_strictly_enforced_under_double_lobe_split():
    """Three residual clusters including a double-lobe must NEVER exceed max_positive_parts=4."""
    lib = get_fit_native_lib()
    assert lib is not None
    p0 = Nuxel(
        pid="p0",
        pos=np.array([0.0, 0.0, 0.04]),
        quat=np.array([1.0, 0.0, 0.0, 0.0]),
        size=np.array([0.04, 0.04, 0.04]),
        eps=np.array([0.15, 0.15]),
        sign=1,
    )
    base_body = NuxelBody("b", "rigid", [p0])
    # Construct 3 distinct residual clusters around p0, with cluster 1 intentionally bent/double-lobed!
    c1a = _make_synthetic_box_pts([0.085, 0.0, 0.05], [0.020, 0.012, 0.012], n=45, seed=1)
    c1b = _make_synthetic_box_pts([0.105, 0.025, 0.07], [0.012, 0.022, 0.012], n=45, seed=2)
    c2 = _make_synthetic_box_pts([-0.085, 0.0, 0.05], [0.018, 0.014, 0.018], n=50, seed=3)
    c3 = _make_synthetic_box_pts([0.0, 0.085, 0.05], [0.014, 0.018, 0.018], n=50, seed=4)
    pts_base = _make_synthetic_box_pts([0.0, 0.0, 0.04], [0.04, 0.04, 0.04], n=180, seed=5)
    pts_all = np.vstack([pts_base, c1a, c1b, c2, c3])
    d_ext = base_body.sdf(pts_all)
    cfg = RealFitConfig(mode="adaptive", seed=0)
    mp_cfg = MultiPartFitConfig(max_positive_parts=4)

    att = _fit_residual_attachments(lib, base_body, pts_all, d_ext, 0.008, 0.22, cfg, mp_cfg, table_z=0.0, seed=9)
    assert att is not None
    n_pos = sum(1 for p in att.nuxels if p.sign > 0)
    assert n_pos <= mp_cfg.max_positive_parts, f"Exceeded positive part budget: {n_pos} > {mp_cfg.max_positive_parts}"


def test_adversarial_franka_80mm_jaw_boundary_and_thin_handle_lift():
    """Adversarial MuJoCo 4.1 jaw-boundary test: 76 mm lifts cleanly; 81 mm, 82 mm, 120 mm MUST FAIL!"""
    for width_mm, expect_ok in ((76.0, True), (81.0, False), (82.0, False), (120.0, False)):
        hx = 0.5 * (width_mm / 1000.0)
        box = NuxelBody(
            f"box_{int(width_mm)}",
            "rigid",
            [Nuxel(pid="p0", pos=np.array([0.0, 0.0, 0.030]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                   size=np.array([hx, 0.035, 0.030]), eps=np.array([0.15, 0.15]), sign=1)],
        )
        xml = _build_nuxel_twin_grasp_xml(box, mass_est=0.25, mu_est=0.45)
        mod = mujoco.MjModel.from_xml_string(xml)
        res = _execute_grasp_in_model(
            mod, np.array([0.0, 0.0, 0.030]), np.array([1.0, 0.0]), FRANKA_MAX_OPEN_M,
        )
        if expect_ok:
            assert res["lifted_success"] is True, f"{width_mm}mm box should lift cleanly: {res}"
            assert res["max_jaw_gap_mm"] <= FRANKA_MAX_OPEN_M * 1000.0 + JAW_LIMIT_TOL_MM
            assert res["left_opposing_force_n"] > 0.20 and res["right_opposing_force_n"] > 0.20
            assert res["table_contacts"] == 0
        else:
            assert res["lifted_success"] is False, f"{width_mm}mm box MUST NOT pass 80mm Franka gripper: {res}"

    # Wide 110 mm head + thin 22 mm handle lifts cleanly via handle
    l_body = NuxelBody(
        "l_handle_tool",
        "rigid",
        [
            Nuxel(pid="p0", pos=np.array([-0.045, 0.0, 0.030]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                  size=np.array([0.055, 0.055, 0.030]), eps=np.array([0.15, 0.15]), sign=1),
            Nuxel(pid="p1", pos=np.array([0.055, 0.0, 0.030]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                  size=np.array([0.055, 0.011, 0.015]), eps=np.array([0.15, 0.15]), sign=1, level=1, parent_pid="p0"),
        ],
        smooth_min_k=450.0,
    )
    cands = extract_graspable_subparts(l_body, max_grip_width_m=0.070, table_z=0.0)
    best_c, tw_ms, verified, _ = select_twin_verified_grasp(l_body, cands, max_eval=2, mass_est=CAUSAL_PRIOR_MASS_KG)
    assert verified is True and tw_ms >= 0.0
    mod_l = mujoco.MjModel.from_xml_string(_build_nuxel_twin_grasp_xml(l_body, mass_est=0.22, mu_est=0.45))
    res_l = _execute_grasp_in_model(mod_l, best_c["grasp_pos"], best_c["close_dir_xy"], best_c["pregrasp_width_m"])
    assert res_l["lifted_success"] is True and res_l["table_contacts"] == 0
    assert res_l["max_jaw_gap_mm"] <= FRANKA_MAX_OPEN_M * 1000.0 + JAW_LIMIT_TOL_MM


def test_surface_thin_grasp_rejects_120mm_cube_corner_sparse_and_dense():
    """Thin-section finder MUST reject 120x120x60 mm cube corners (incl. seeds 138, 204, 848, 6665 & rotated boxes)."""
    # Adversarial sparse 400-pt seeds (explicitly including Astra R3/R4 counterexamples 138, 204, 848, 6665) + 800/1600-pt sweeps
    seeds_400 = list(range(250)) + [848, 6665]
    for n_pts, seeds in ((400, seeds_400), (800, range(100)), (1600, [41, 63, 100, 138, 204, 6665])):
        for s in seeds:
            wide_surf = _make_synthetic_box_pts([0.0, 0.0, 0.030], [0.060, 0.060, 0.030], n=n_pts, seed=s)
            g_wide = extract_thin_grasp_from_surface(wide_surf, max_grip_width_m=0.070, min_grip_width_m=0.012, table_z=0.0, seed=4)
            assert g_wide["found_thin"] is False, f"Wide cube corner falsely accepted at n={n_pts}, seed={s}: {g_wide}"

    # Verify rotated seed 6665 across 10 yaw angles + 30 additional rotated seeds
    pts6665 = _make_synthetic_box_pts([0.0, 0.0, 0.030], [0.060, 0.060, 0.030], n=400, seed=6665)
    for deg in (0.0, 1.0, 13.0, 22.5, 37.0, 45.0, 73.0, 90.0, 137.0, 179.0):
        ang = math.radians(deg)
        Rz = np.array([[math.cos(ang), -math.sin(ang), 0.0], [math.sin(ang), math.cos(ang), 0.0], [0.0, 0.0, 1.0]])
        g_rot = extract_thin_grasp_from_surface(pts6665 @ Rz.T, max_grip_width_m=0.070, min_grip_width_m=0.012, table_z=0.0, seed=4)
        assert g_rot["found_thin"] is False, f"Rotated seed 6665 accepted at deg={deg}: {g_rot}"

    ang37 = math.radians(37.0)
    Rz37 = np.array([[math.cos(ang37), -math.sin(ang37), 0.0], [math.sin(ang37), math.cos(ang37), 0.0], [0.0, 0.0, 1.0]])
    for s in range(30):
        wide_rot = _make_synthetic_box_pts([0.0, 0.0, 0.030], [0.060, 0.060, 0.030], n=400, seed=s) @ Rz37.T
        g_rot = extract_thin_grasp_from_surface(wide_rot, max_grip_width_m=0.070, min_grip_width_m=0.012, table_z=0.0, seed=4)
        assert g_rot["found_thin"] is False, f"Rotated wide box falsely accepted at seed={s}: {g_rot}"

    head = _make_synthetic_box_pts([-0.04, 0.0, 0.035], [0.055, 0.055, 0.035], n=900, seed=31)
    handle = _make_synthetic_box_pts([0.07, 0.0, 0.035], [0.055, 0.012, 0.015], n=600, seed=32)
    g_l = extract_thin_grasp_from_surface(np.vstack([head, handle]), max_grip_width_m=0.070, min_grip_width_m=0.012, table_z=0.0, seed=4)
    assert g_l["found_thin"] is True and g_l["grip_width_m"] <= 0.035 and float(g_l["grasp_pos"][0]) > 0.02


def test_twin_mass_inertia_consistency_and_upright_cylinder_min_z():
    """Tripling mass_est MUST triple compiled MuJoCo inertia; upright 120 mm cylinder MUST report min_z ≈ 0 mm."""
    cyl = NuxelBody(
        "cyl120",
        "rigid",
        [Nuxel(pid="p0", pos=np.array([0.0, 0.0, 0.060]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
               size=np.array([0.060, 0.060, 0.060]), eps=np.array([0.13, 1.00]), sign=1)],
    )
    m1 = mujoco.MjModel.from_xml_string(_build_nuxel_twin_grasp_xml(cyl, mass_est=0.12))
    m3 = mujoco.MjModel.from_xml_string(_build_nuxel_twin_grasp_xml(cyl, mass_est=0.36))
    bid1 = mujoco.mj_name2id(m1, mujoco.mjtObj.mjOBJ_BODY, "target_obj")
    bid3 = mujoco.mj_name2id(m3, mujoco.mjtObj.mjOBJ_BODY, "target_obj")
    assert math.isclose(float(m3.body_mass[bid3]) / float(m1.body_mass[bid1]), 3.0, rel_tol=1e-5)
    assert np.allclose(m3.body_inertia[bid3], 3.0 * m1.body_inertia[bid1], rtol=1e-5, atol=1e-10)

    # Wide 120 mm diameter cylinder cannot lift -> rests on table at z ≈ 0.0 mm (NOT 60 mm!)
    res = _execute_grasp_in_model(m1, np.array([0.0, 0.0, 0.060]), np.array([1.0, 0.0]), FRANKA_MAX_OPEN_M)
    assert res["lifted_success"] is False
    assert abs(res["obj_min_z_mm"]) < 3.0, f"Expected upright cylinder min_z ≈ 0 mm, got {res['obj_min_z_mm']:.2f} mm"


def test_lossless_v25_wire_roundtrip_bit_exact_adversarial_float64():
    """ALL v2.5 wire codecs (Nuxel, Mesh, Voxel) MUST decode bit-exactly across 500 random rotated multi-part bodies."""
    rng = np.random.default_rng(73)
    for i in range(500):
        q0 = quat_normalize(rng.normal(size=4))
        q1 = quat_normalize(rng.normal(size=4))
        body = NuxelBody(
            f"mp_rot_{i}",
            "rigid",
            [
                Nuxel(pid="p0", pos=rng.uniform(-0.1, 0.1, size=3), quat=q0,
                      size=rng.uniform(0.01, 0.08, size=3), eps=rng.uniform(0.12, 1.1, size=2),
                      taper=rng.uniform(-0.3, 0.3, size=2), sign=1),
                Nuxel(pid="p1", pos=rng.uniform(-0.1, 0.1, size=3), quat=q1,
                      size=rng.uniform(0.008, 0.04, size=3), eps=rng.uniform(0.12, 1.1, size=2),
                      taper=rng.uniform(-0.3, 0.3, size=2), sign=1, level=1, parent_pid="p0"),
            ],
            smooth_min_k=450.0,
        )
        wire = serialize_nuxel_v25_wire(body, causal_mass_kg=CAUSAL_PRIOR_MASS_KG)
        dec = deserialize_nuxel_v25_wire(wire["utf8_payload"])
        assert _body_canonical_geom_sha256(body) == _body_canonical_geom_sha256(dec)
        assert _bodies_bit_identical(body, dec) is True
        for po, pd in zip(body.nuxels, dec.nuxels):
            assert np.array_equal(quat_to_rotmat(po.quat), quat_to_rotmat(pd.quat))

    # Adversarial zero-level-set SDF exactness on non-identity rotated body (0.0 mm diff, 0 sign flips)
    q_adv = quat_normalize(rng.normal(size=4))
    b_adv = NuxelBody(
        "mp_wire_adv",
        "rigid",
        [
            Nuxel(pid="p0", pos=np.array([0.0, 0.0, 0.03]), quat=q_adv,
                  size=np.array([0.15, 0.00500049, 0.012]), eps=np.array([0.15123456, 0.95123456]),
                  taper=np.array([0.0812345, 0.0412345]), sign=1),
            Nuxel(pid="p1", pos=np.array([0.035, 0.0, 0.03]), quat=quat_normalize(rng.normal(size=4)),
                  size=np.array([0.022, 0.010, 0.025]), eps=np.array([0.15, 0.25]), sign=1, level=1, parent_pid="p0"),
        ],
        smooth_min_k=450.0,
    )
    dec_adv = deserialize_nuxel_v25_wire(serialize_nuxel_v25_wire(b_adv)["utf8_payload"])
    pts = rng.uniform([-0.16, -0.04, 0.0], [0.16, 0.04, 0.08], size=(4000, 3))
    d_orig = eval_body_sdf_v25(b_adv, pts)
    d_dec = eval_body_sdf_v25(dec_adv, pts)
    assert float(np.max(np.abs(d_orig - d_dec))) == 0.0
    assert np.array_equal(d_orig > 0.0, d_dec > 0.0)

    # Bit-exact float64 Mesh & Voxel wire codecs MUST distinguish 0.001010 m vs 0.001040 m (zero 0.1 mm quantization!)
    v1 = np.array([[0.001010, 0.0, 0.0], [0.02, 0.0, 0.0], [0.0, 0.02, 0.0], [0.0, 0.0, 0.02]], dtype=np.float64)
    v2 = v1.copy()
    v2[0, 0] = 0.001040
    f0 = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]], dtype=np.int32)
    wm1 = serialize_mesh_v25_wire([(v1, f0)])
    wm2 = serialize_mesh_v25_wire([(v2, f0)])
    assert wm1["utf8_payload"] != wm2["utf8_payload"]
    parts_dec, _, _ = deserialize_mesh_v25_wire(wm1["utf8_payload"])
    assert np.array_equal(parts_dec[0][0], v1) and np.array_equal(parts_dec[0][1], f0)

    wv1 = serialize_voxel_v25_wire(v1, vox=0.006)
    wv2 = serialize_voxel_v25_wire(v2, vox=0.006)
    assert wv1["utf8_payload"] != wv2["utf8_payload"]
    c_dec, vox_dec, _, _ = deserialize_voxel_v25_wire(wv1["utf8_payload"])
    assert np.array_equal(c_dec, v1) and vox_dec == 0.006

    # Stage-separated v2.5 voxel builder must NOT embed surface sampling inside reconstruction
    vox_rep = build_voxel_closed_rep_v25(_make_synthetic_box_pts([0.0, 0.0, 0.03], [0.03, 0.03, 0.03], n=200, seed=1))
    assert "surface_pts" not in vox_rep and "wire_utf8_bytes" in vox_rep

    # ConvexHull wire MUST serialize post-fix_normals() faces so decoded mesh has identical winding & sample_surface!
    pts_ch = _make_synthetic_box_pts([0.0, 0.0, 0.03], [0.06, 0.015, 0.03], n=1000, seed=42)
    ch = ConvexHull(pts_ch)
    ch_raw = trimesh.Trimesh(vertices=pts_ch, faces=ch.simplices, process=False)
    ch_raw.fix_normals()
    ch_ff = np.asarray(ch_raw.faces, dtype=np.int32)
    u_i, inv_i = np.unique(ch_ff.ravel(), return_inverse=True)
    vc = np.ascontiguousarray(pts_ch[u_i], dtype=np.float64)
    fc = np.ascontiguousarray(inv_i.reshape(-1, 3), dtype=np.int32)
    tm_plan = trimesh.Trimesh(vertices=vc, faces=fc, process=False)
    parts_ch, _, _ = deserialize_mesh_v25_wire(serialize_mesh_v25_wire([(vc, fc)])["utf8_payload"])
    tm_dec = trimesh.Trimesh(vertices=parts_ch[0][0], faces=parts_ch[0][1], process=False)
    assert tm_dec.is_winding_consistent and tm_dec.volume > 0.0
    assert np.array_equal(tm_plan.faces, tm_dec.faces)
    s_plan, _ = trimesh.sample.sample_surface(tm_plan, 1600, seed=4)
    s_dec, _ = trimesh.sample.sample_surface(tm_dec, 1600, seed=4)
    assert np.array_equal(s_plan, s_dec)


def test_combined_smooth_union_table_non_penetration_and_invalid_budget():
    """Combined smooth-union SDF at table_z=0 must stay >= 0.0 for BOTH symmetric AND asymmetric primitives."""
    # 1. Symmetric overlap
    p0 = Nuxel(pid="p0", pos=np.array([-0.01, 0.0, 0.03]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
               size=np.array([0.03, 0.03, 0.03]), eps=np.array([0.15, 0.15]), sign=1)
    p1 = Nuxel(pid="p1", pos=np.array([0.01, 0.0, 0.03]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
               size=np.array([0.03, 0.03, 0.03]), eps=np.array([0.15, 0.15]), sign=1, level=1, parent_pid="p0")
    b = NuxelBody("overlap", "rigid", [p0, p1], smooth_min_k=450.0)
    assert float(eval_body_sdf_v25(b, np.array([[0.0, 0.0, 0.0]]))[0]) < -0.001
    _enforce_combined_body_table_non_penetration(b, table_z=0.0)
    gx, gy = np.meshgrid(np.linspace(-0.05, 0.05, 25), np.linspace(-0.05, 0.05, 25))
    plane_z0 = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)])
    assert float(np.min(eval_body_sdf_v25(b, plane_z0))) >= 0.0
    assert float(np.min(b.sdf(plane_z0))) >= 0.0

    # 2. Asymmetric 80 mm + 10 mm overlap (Astra R3 counterexample!) for BOTH k=450 and k=45
    for k_val in (450.0, 45.0):
        a0 = Nuxel(pid="p0", pos=np.array([0.0, 0.0, 0.080]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                   size=np.array([0.080, 0.080, 0.080]), eps=np.array([0.15, 0.15]), sign=1)
        a1 = Nuxel(pid="p1", pos=np.array([0.085, 0.0, 0.010]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                   size=np.array([0.010, 0.010, 0.010]), eps=np.array([0.15, 0.15]), sign=1, level=1, parent_pid="p0")
        ba = NuxelBody(f"asym_{int(k_val)}", "rigid", [a0, a1], smooth_min_k=k_val)
        _enforce_combined_body_table_non_penetration(ba, table_z=0.0)
        xs = np.linspace(-0.10, 0.12, 10001)
        q_line = np.column_stack([xs, np.zeros_like(xs), np.zeros_like(xs)])
        assert float(np.min(eval_body_sdf_v25(ba, q_line))) >= 0.0
        assert float(np.min(ba.sdf(q_line))) >= 0.0

    pts = _make_synthetic_box_pts([0.0, 0.0, 0.05], [0.04, 0.03, 0.05], n=120, seed=9)
    with pytest.raises(ValueError):
        fit_real_pointcloud_to_nuxel_multipart(pts, table_z=0.0, mp_config=MultiPartFitConfig(max_positive_parts=0))


def test_parent_scoped_cavity_sdf_and_signed_zero_digest():
    """Parent-scoped cavity MUST be consistent across eval_body_sdf_v25, fast sampling, AND formal M-A sampling."""
    p0 = Nuxel(pid="p0", pos=np.array([0.0, 0.0, 0.04]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
               size=np.array([0.04, 0.04, 0.04]), eps=np.array([0.15, 0.95]), sign=1)
    cav = Nuxel(pid="p0_cav", pos=np.array([0.0, 0.0, 0.055]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                size=np.array([0.032, 0.032, 0.032]), eps=np.array([0.15, 0.95]), sign=-1, level=1, parent_pid="p0")
    att = Nuxel(pid="p1", pos=np.array([0.025, 0.0, 0.045]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                size=np.array([0.015, 0.012, 0.015]), eps=np.array([0.15, 0.15]), sign=1, level=1, parent_pid="p0")
    b = NuxelBody("scoped", "rigid", [p0, cav, att], smooth_min_k=450.0)
    q = np.array([[0.022, 0.0, 0.045]])
    assert float(cav.sdf(q)[0]) < -0.005 and float(att.sdf(q)[0]) < -0.005
    # 1. Parent-scoped SDF preserves overlapping attachment inside parent cavity
    assert float(eval_body_sdf_v25(b, q)[0]) < -0.005
    # 2. Fast sampler produces ZERO points deeper than 5 mm inside eval_body_sdf_v25
    surf_fast = _sample_body_surface_fast(b, n_samples=4000, seed=7)
    d_fast = eval_body_sdf_v25(b, surf_fast)
    assert int(np.sum(d_fast < -0.005)) == 0, f"Fast sampler leaked {np.sum(d_fast < -0.005)} interior points!"
    # 3. Formal Suite M-A sampler produces ZERO interior points > 1 mm inside eval_body_sdf_v25
    surf_ma = sample_body_surface_v25(b, n_points=2000, seed=7)
    d_ma = eval_body_sdf_v25(b, surf_ma)
    assert int(np.sum(d_ma < -0.005)) == 0 and float(np.max(np.abs(d_ma))) < 0.001

    # 4. Exact 1600-point budget AND zero-interior-leak on overlapping spheres (k=450 & k=45) and k=45 3-prim cavity!
    for k_sph in (450.0, 45.0):
        s0 = Nuxel(pid="p0", pos=np.array([0.0, 0.0, 0.04]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                   size=np.array([0.04, 0.04, 0.04]), eps=np.array([1.0, 1.0]), sign=1)
        s1 = Nuxel(pid="p1", pos=np.array([0.02, 0.0, 0.04]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                   size=np.array([0.04, 0.04, 0.04]), eps=np.array([1.0, 1.0]), sign=1, level=1, parent_pid="p0")
        b_sph = NuxelBody(f"sph_{int(k_sph)}", "rigid", [s0, s1], smooth_min_k=k_sph)
        for sd in range(5):
            sp = _sample_body_surface_fast(b_sph, n_samples=1600, seed=sd)
            assert len(sp) == 1600, f"Expected exact 1600 pts at k={k_sph}, seed={sd}, got {len(sp)}"
            d_sp = eval_body_sdf_v25(b_sph, sp)
            assert int(np.sum(d_sp < -0.005)) == 0, f"Interior leak at k={k_sph}: min={np.min(d_sp)*1000:.2f}mm"

    att_k45 = Nuxel(pid="p1", pos=np.array([0.006, 0.0, 0.04]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                    size=np.array([0.035, 0.035, 0.035]), eps=np.array([0.15, 0.95]), sign=1, level=1, parent_pid="p0")
    b_k45 = NuxelBody("scoped_k45", "rigid", [p0, cav, att_k45], smooth_min_k=45.0)
    sp45 = _sample_body_surface_fast(b_k45, n_samples=1600, seed=7)
    assert len(sp45) == 1600 and int(np.sum(eval_body_sdf_v25(b_k45, sp45) < -0.005)) == 0

    # 5. Completely carved empty bodies (equal-radius & near-size cavities, incl. Astra R5 40/42 & 20/22 mm) MUST raise ValueError!
    for r_s, r_c in ((0.040, 0.040), (0.040, 0.0405), (0.040, 0.042), (0.040, 0.04249), (0.020, 0.022)):
        ps = Nuxel(pid="p0", pos=np.array([0.0, 0.0, 0.04]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                   size=np.array([r_s, r_s, r_s]), eps=np.array([1.0, 1.0]), sign=1)
        pc = Nuxel(pid="c", pos=np.array([0.0, 0.0, 0.04]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                   size=np.array([r_c, r_c, r_c]), eps=np.array([1.0, 1.0]), sign=-1, level=1, parent_pid="p0")
        b_empty = NuxelBody(f"empty_{int(r_s*1000)}_{int(r_c*10000)}", "rigid", [ps, pc], smooth_min_k=450.0)
        with pytest.raises(ValueError):
            _sample_body_surface_fast(b_empty, n_samples=1600, seed=7)
        with pytest.raises(ValueError):
            sample_body_surface_v25(b_empty, n_points=1600, seed=7)

    # 6. Vanished primary + live independent secondary + buried inner cavity MUST NOT emit ghost surface points!
    p_van = Nuxel(pid="p0", pos=np.array([0.0, 0.0, 0.04]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                  size=np.array([0.040, 0.040, 0.040]), eps=np.array([1.0, 1.0]), sign=1)
    c_van = Nuxel(pid="c", pos=np.array([0.0, 0.0, 0.04]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                  size=np.array([0.042, 0.042, 0.042]), eps=np.array([1.0, 1.0]), sign=-1, level=1, parent_pid="p0")
    p_live = Nuxel(pid="p1", pos=np.array([0.100, 0.0, 0.04]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                   size=np.array([0.015, 0.015, 0.015]), eps=np.array([1.0, 1.0]), sign=1, level=1, parent_pid="p0")
    b_live = NuxelBody("van_plus_live", "rigid", [p_van, c_van, p_live], smooth_min_k=450.0)
    sp_live = _sample_body_surface_fast(b_live, n_samples=1600, seed=7)
    assert len(sp_live) == 1600 and float(np.min(sp_live[:, 0])) > 0.080
    assert float(np.max(np.abs(eval_body_sdf_v25(b_live, sp_live)))) <= 0.004

    c_inner = Nuxel(pid="c_in", pos=np.array([0.0, 0.0, 0.055]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                    size=np.array([0.015, 0.015, 0.015]), eps=np.array([1.0, 1.0]), sign=-1, level=1, parent_pid="p0")
    b_buried = NuxelBody("buried_cav", "rigid", [p0, cav, c_inner], smooth_min_k=450.0)
    sp_bur = _sample_body_surface_fast(b_buried, n_samples=1600, seed=7)
    assert len(sp_bur) == 1600 and float(np.max(np.abs(eval_body_sdf_v25(b_buried, sp_bur)))) <= 0.004

    # 7. Flat wide dual ellipsoids (Astra R5 NEW-R5-P1-1: 100x50x4 mm, k=450 & k=45) MUST converge cleanly (< 1 mm)!
    for k_el in (450.0, 45.0):
        e0 = Nuxel(pid="p0", pos=np.array([0.0, 0.0, 0.100]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                   size=np.array([0.100, 0.050, 0.004]), eps=np.array([1.0, 1.0]), sign=1)
        e1 = Nuxel(pid="p1", pos=np.array([0.020, 0.0, 0.100]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                   size=np.array([0.100, 0.050, 0.004]), eps=np.array([1.0, 1.0]), sign=1, level=1, parent_pid="p0")
        b_el = NuxelBody(f"flat_ell_{int(k_el)}", "rigid", [e0, e1], smooth_min_k=k_el)
        for sd in range(5):
            sf = _sample_body_surface_fast(b_el, n_samples=1600, seed=sd)
            sm = sample_body_surface_v25(b_el, n_points=2000, seed=sd)
            assert len(sf) == 1600 and len(sm) == 2000
            df = eval_body_sdf_v25(b_el, sf)
            dm = eval_body_sdf_v25(b_el, sm)
            assert int(np.sum(np.abs(df) > 0.005)) == 0, f"Fast flat ell leak k={k_el} sd={sd}: max={np.max(np.abs(df))*1000:.3f}mm"
            assert float(np.max(np.abs(dm))) <= 0.001, f"Formal flat ell leak k={k_el} sd={sd}: max={np.max(np.abs(dm))*1000:.3f}mm"

    # 8. Carved-out vanished handle (Astra R6 NEW-R6-P1-1) MUST NOT be proposed or verified by TwinSelect!
    h_main = Nuxel(pid="p0", pos=np.array([0.0, 0.0, 0.015]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                   size=np.array([0.045, 0.045, 0.015]), eps=np.array([0.15, 0.15]), sign=1)
    h_van = Nuxel(pid="p1", pos=np.array([0.072, 0.0, 0.015]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                  size=np.array([0.015, 0.011, 0.015]), eps=np.array([0.15, 0.15]), sign=1, level=1, parent_pid="p0")
    h_cav = Nuxel(pid="c", pos=np.array([0.072, 0.0, 0.015]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                  size=np.array([0.018, 0.014, 0.018]), eps=np.array([0.15, 0.15]), sign=-1, level=2, parent_pid="p1")
    b_vh = NuxelBody("vanished_handle", "rigid", [h_main, h_van, h_cav], smooth_min_k=450.0)
    assert len(extract_graspable_subparts(b_vh, max_grip_width_m=0.070, table_z=0.0)) == 0
    g0_vh, pool_vh = extract_nuxel_hybrid_grasp_pool(b_vh, table_z=0.0, seed=7)
    g_tw_vh, _, tw_ok_vh, tw_idx_vh = select_twin_verified_grasp(b_vh, pool_vh, max_eval=4, mass_est=CAUSAL_PRIOR_MASS_KG)
    assert tw_ok_vh is False and tw_idx_vh == 0
    assert np.allclose(g_tw_vh["grasp_pos"], g0_vh["grasp_pos"], atol=1e-12)

    # 9. Slender needle attachment (Astra R6 NEW-R6-P1-2: r=3.2 mm on 120 mm sphere) MUST be resolved by formal sampler!
    n_big = Nuxel(pid="p0", pos=np.array([0.0, 0.0, 0.120]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                  size=np.array([0.120, 0.120, 0.120]), eps=np.array([1.0, 1.0]), sign=1)
    n_sl = Nuxel(pid="p1", pos=np.array([0.165, 0.0, 0.120]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                 size=np.array([0.055, 0.0032, 0.0032]), eps=np.array([1.0, 1.0]), sign=1, level=1, parent_pid="p0")
    b_sl = NuxelBody("slender_att", "rigid", [n_big, n_sl], smooth_min_k=450.0)
    sm_sl = sample_body_surface_v25(b_sl, n_points=2000, seed=7)
    assert len(sm_sl) == 2000 and int(np.sum(sm_sl[:, 0] > 0.125)) >= 5 and float(np.max(np.abs(eval_body_sdf_v25(b_sl, sm_sl)))) <= 0.001

    # 10. Global cavity (parent_pid=None, Astra R6 NEW-R6-P1-3) MUST be permutation-invariant over solid order!
    s_a = Nuxel(pid="A", pos=np.array([0.0, 0.0, 0.040]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                size=np.array([0.040, 0.040, 0.040]), eps=np.array([1.0, 1.0]), sign=1)
    s_b = Nuxel(pid="B", pos=np.array([0.120, 0.0, 0.040]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                size=np.array([0.040, 0.040, 0.040]), eps=np.array([1.0, 1.0]), sign=1)
    c_g = Nuxel(pid="C", pos=np.array([0.120, 0.0, 0.040]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                size=np.array([0.030, 0.030, 0.030]), eps=np.array([1.0, 1.0]), sign=-1, level=1, parent_pid=None)
    sp_ab = _sample_body_surface_fast(NuxelBody("ab", "rigid", [s_a, s_b, c_g], smooth_min_k=450.0), n_samples=1600, seed=7)
    sp_ba = _sample_body_surface_fast(NuxelBody("ba", "rigid", [s_b, s_a, c_g], smooth_min_k=450.0), n_samples=1600, seed=7)
    r_ab = np.linalg.norm(sp_ab - np.array([[0.120, 0.0, 0.040]]), axis=1)
    r_ba = np.linalg.norm(sp_ba - np.array([[0.120, 0.0, 0.040]]), axis=1)
    assert int(np.sum(np.abs(r_ab - 0.030) < 0.002)) >= 150 and int(np.sum(np.abs(r_ba - 0.030) < 0.002)) >= 150

    # 11. Barr bend (Astra R6 NEW-R6-P1-4: bend=[10, 0], tip at x=45.97 mm) MUST NOT be clipped in fast or formal sampling!
    bd0 = Nuxel(pid="p0", pos=np.array([0.0, 0.0, 0.100]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                size=np.array([0.010, 0.010, 0.100]), eps=np.array([1.0, 1.0]), bend=np.array([10.0, 0.0]), sign=1)
    bd1 = Nuxel(pid="p1", pos=np.array([-0.040, 0.0, 0.100]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                size=np.array([0.012, 0.012, 0.012]), eps=np.array([1.0, 1.0]), sign=1, level=1, parent_pid="p0")
    b_bend = NuxelBody("barr_bend", "rigid", [bd0, bd1], smooth_min_k=450.0)
    sf_bd = _sample_body_surface_fast(b_bend, n_samples=1600, seed=7)
    sm_bd = sample_body_surface_v25(b_bend, n_points=2000, seed=7)
    tip = np.array([0.045969769, 0.0, 0.184147098])
    assert float(np.max(sf_bd[:, 0])) > 0.040 and float(np.max(sm_bd[:, 0])) > 0.040
    assert float(np.min(np.linalg.norm(sm_bd - tip[None, :], axis=1))) < 0.006
    assert float(np.max(np.abs(eval_body_sdf_v25(b_bend, sm_bd)))) <= 0.001

    # 12. Thin-walled 1.5 mm hollow sphere shell & 2 mm open cup with handle (Astra R7 NEW-R7-P1-1) MUST survive!
    sh_p0 = Nuxel(pid="p0", pos=np.array([0.0, 0.0, 0.040]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                  size=np.array([0.040, 0.040, 0.040]), eps=np.array([1.0, 1.0]), sign=1)
    sh_c = Nuxel(pid="c", pos=np.array([0.0, 0.0, 0.040]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                 size=np.array([0.0385, 0.0385, 0.0385]), eps=np.array([1.0, 1.0]), sign=-1, level=1, parent_pid="p0")
    sh_p1 = Nuxel(pid="p1", pos=np.array([0.100, 0.0, 0.040]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                  size=np.array([0.015, 0.015, 0.015]), eps=np.array([1.0, 1.0]), sign=1, level=1, parent_pid="p0")
    assert _primitive_has_live_material(sh_p0, [sh_c], 450.0) is True
    sm_sh = sample_body_surface_v25(NuxelBody("shell15", "rigid", [sh_p0, sh_c, sh_p1], smooth_min_k=450.0), n_points=2000, seed=7)
    assert float(np.min(sm_sh[:, 0])) < 0.0

    cup_p0 = Nuxel(pid="p0", pos=np.array([0.0, 0.0, 0.040]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                   size=np.array([0.040, 0.040, 0.040]), eps=np.array([0.15, 0.15]), sign=1)
    cup_c = Nuxel(pid="c", pos=np.array([0.0, 0.0, 0.046]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                  size=np.array([0.038, 0.038, 0.044]), eps=np.array([0.15, 0.15]), sign=-1, level=1, parent_pid="p0")
    cup_h = Nuxel(pid="p1", pos=np.array([0.052, 0.0, 0.040]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                  size=np.array([0.015, 0.011, 0.015]), eps=np.array([0.15, 0.15]), sign=1, level=1, parent_pid="p0")
    b_cup = NuxelBody("cup2mm", "rigid", [cup_p0, cup_c, cup_h], smooth_min_k=450.0)
    assert _primitive_has_live_material(cup_p0, [cup_c], 450.0) is True
    assert "target_obj_p0" in _build_nuxel_twin_grasp_xml(b_cup)
    sm_cup = sample_body_surface_v25(b_cup, n_points=2000, seed=7)
    assert float(np.min(sm_cup[:, 0])) < -0.035 and float(np.max(sm_cup[:, 0])) > 0.062

    # 13. Asymmetric partial-view MDL MUST be bit-identical under solid permutation (Astra R7 NEW-R7-P1-2)!
    rng_m = np.random.default_rng(42)
    u1 = rng_m.normal(size=(400, 3)); u1 /= np.linalg.norm(u1, axis=1, keepdims=True)
    obs_asym = np.vstack([u1[:300] * 0.040 + np.array([[0.0, 0.0, 0.040]]), u1[:20] * 0.040 + np.array([[0.120, 0.0, 0.040]])])
    mp_cfg = MultiPartFitConfig()
    tree_asym = cKDTree(obs_asym)
    mdl_ab = _causal_mdl_score(NuxelBody("ab", "rigid", [s_a, s_b, c_g], smooth_min_k=450.0), obs_asym, tree_asym, None, 0.0, mp_cfg, seed=4)
    mdl_ba = _causal_mdl_score(NuxelBody("ba", "rigid", [s_b, s_a, c_g], smooth_min_k=450.0), obs_asym, tree_asym, None, 0.0, mp_cfg, seed=4)
    assert mdl_ab == mdl_ba, f"Permutation changed MDL: {mdl_ab} vs {mdl_ba}"

    # 14. Rotated Barr-bent slender rod (Astra R7 NEW-R7-P1-4) MUST NOT be clipped by local 44^3 refinement!
    q_r = np.array([math.cos(0.375), 0.0, math.sin(0.375), 0.0], dtype=np.float64)
    rb0 = Nuxel(pid="p0", pos=np.array([0.0, 0.0, 0.200]), quat=q_r,
                size=np.array([0.006, 0.006, 0.300]), eps=np.array([1.0, 1.0]), bend=np.array([10.0, 0.0]), sign=1)
    rb1 = Nuxel(pid="p1", pos=np.array([0.0, 0.0, 0.200]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                size=np.array([0.020, 0.020, 0.020]), eps=np.array([1.0, 1.0]), sign=1, level=1, parent_pid="p0")
    b_rb = NuxelBody("rot_barr", "rigid", [rb0, rb1], smooth_min_k=450.0)
    sm_rb = sample_body_surface_v25(b_rb, n_points=2000, seed=7)
    assert int(np.sum(sm_rb[:, 0] < -0.025)) >= 5 and int(np.sum(sm_rb[:, 2] > 0.235)) >= 5
    assert float(np.min(np.linalg.norm(sm_rb - np.array([[-0.032640588, 0.0, 0.131836124]]), axis=1))) < 0.006
    assert float(np.max(np.abs(eval_body_sdf_v25(b_rb, sm_rb)))) <= 0.001

    # 15. Off-center 2.04 mm spherical cap (Astra R8 NEW-R8-P1-1) MUST survive in live check, fast, formal, & twin XML!
    oc_p0 = Nuxel(pid="p0", pos=np.array([0.0, 0.0, 0.040]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                  size=np.array([0.040, 0.040, 0.040]), eps=np.array([1.0, 1.0]), sign=1)
    oc_c = Nuxel(pid="c", pos=np.array([0.0046, 0.0215, 0.0415]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                 size=np.array([0.060, 0.060, 0.060]), eps=np.array([1.0, 1.0]), sign=-1, level=1, parent_pid="p0")
    oc_p1 = Nuxel(pid="p1", pos=np.array([0.100, 0.0, 0.040]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                  size=np.array([0.015, 0.015, 0.015]), eps=np.array([1.0, 1.0]), sign=1, level=1, parent_pid="p0")
    assert _primitive_has_live_material(oc_p0, [oc_c], 450.0) is True
    b_oc = NuxelBody("offcap", "rigid", [oc_p0, oc_c, oc_p1], smooth_min_k=450.0)
    assert "target_obj_p0" in _build_nuxel_twin_grasp_xml(b_oc)
    sm_oc = sample_body_surface_v25(b_oc, n_points=2000, seed=7)
    assert float(np.min(sm_oc[:, 0])) < 0.02 and float(np.max(np.abs(eval_body_sdf_v25(b_oc, sm_oc)))) <= 0.001

    # 16. Thin-wall 1.5 mm shell (X < -39 mm) & extended-handle 2 mm cup (Astra R8 NEW-R8-P1-2) MUST preserve full walls!
    assert int(np.sum(sm_sh[:, 0] < -0.039)) >= 1
    cup_h_ext = Nuxel(pid="p1", pos=np.array([0.055, 0.0, 0.040]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                      size=np.array([0.018, 0.011, 0.015]), eps=np.array([0.15, 0.15]), sign=1, level=1, parent_pid="p0")
    sm_cup_ext = sample_body_surface_v25(NuxelBody("cup2mm_ext", "rigid", [cup_p0, cup_c, cup_h_ext], smooth_min_k=450.0), n_points=2000, seed=7)
    wall_hits = (sm_cup_ext[:, 0] < -0.035) & (np.abs(sm_cup_ext[:, 1]) < 0.020) & (np.abs(sm_cup_ext[:, 2] - 0.040) < 0.020)
    assert int(np.sum(wall_hits)) >= 50 and float(np.max(np.abs(eval_body_sdf_v25(NuxelBody("cup2mm_ext", "rigid", [cup_p0, cup_c, cup_h_ext], smooth_min_k=450.0), sm_cup_ext)))) <= 0.001

    # 17. Two dead solids under global cavity (Astra R8 NEW-R8-P1-3) MUST NOT create smooth-min ghost surfaces!
    da = Nuxel(pid="A", pos=np.array([-0.0005, 0.0, 0.040]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
               size=np.array([0.040, 0.040, 0.040]), eps=np.array([1.0, 1.0]), sign=1)
    db = Nuxel(pid="B", pos=np.array([0.0005, 0.0, 0.040]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
               size=np.array([0.040, 0.040, 0.040]), eps=np.array([1.0, 1.0]), sign=1)
    dc = Nuxel(pid="C", pos=np.array([0.0, 0.0, 0.040]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
               size=np.array([0.041, 0.041, 0.041]), eps=np.array([1.0, 1.0]), sign=-1, level=1, parent_pid=None)
    b_dead2 = NuxelBody("dead2", "rigid", [da, db, dc], smooth_min_k=450.0)
    assert float(eval_body_sdf_v25(b_dead2, np.array([[0.0, 0.041, 0.040]]))[0]) > 0.0
    with pytest.raises(ValueError):
        _sample_body_surface_fast(b_dead2, n_samples=1600, seed=7)
    with pytest.raises(ValueError):
        sample_body_surface_v25(b_dead2, n_points=2000, seed=7)

    # 18. Bit-exact 0-ULP permutation invariance across 3 overlapping solids at k=45 (Astra R8 NEW-R8-P2-1)!
    t0 = Nuxel(pid="A", pos=np.array([0.0, 0.0, 0.040]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
               size=np.array([0.040, 0.040, 0.040]), eps=np.array([1.0, 1.0]), sign=1)
    t1 = Nuxel(pid="B", pos=np.array([0.006, 0.0, 0.040]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
               size=np.array([0.040, 0.040, 0.040]), eps=np.array([1.0, 1.0]), sign=1)
    t2 = Nuxel(pid="C", pos=np.array([0.0, 0.006, 0.040]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
               size=np.array([0.040, 0.040, 0.040]), eps=np.array([1.0, 1.0]), sign=1)
    b_abc = NuxelBody("t_abc", "rigid", [t0, t1, t2], smooth_min_k=45.0)
    b_cba = NuxelBody("t_cba", "rigid", [t2, t1, t0], smooth_min_k=45.0)
    assert np.array_equal(_sample_body_surface_fast(b_abc, 1600, seed=7), _sample_body_surface_fast(b_cba, 1600, seed=7))
    assert np.array_equal(eval_body_sdf_v25(b_abc, obs_asym), eval_body_sdf_v25(b_cba, obs_asym))
    assert _causal_mdl_score(b_abc, obs_asym, tree_asym, None, 0.0, mp_cfg, seed=4) == _causal_mdl_score(b_cba, obs_asym, tree_asym, None, 0.0, mp_cfg, seed=4)

    # 19. Astra R9 NEW-R9-P1-1: ultra-thin live shells (0.13 mm @ k=450, 1.01 mm @ k=45, 0.13 mm off-center cap) MUST stay live!
    sh13_p0 = Nuxel(pid="p0", pos=np.array([0.0, 0.0, 0.040]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                    size=np.array([0.040, 0.040, 0.040]), eps=np.array([1.0, 1.0]), sign=1)
    sh13_c = Nuxel(pid="c", pos=np.array([0.0, 0.0, 0.040]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                   size=np.array([0.03987, 0.03987, 0.03987]), eps=np.array([1.0, 1.0]), sign=-1, level=1, parent_pid="p0")
    sh13_p1 = Nuxel(pid="p1", pos=np.array([0.100, 0.0, 0.040]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                    size=np.array([0.015, 0.015, 0.015]), eps=np.array([1.0, 1.0]), sign=1, level=1, parent_pid="p0")
    assert _primitive_has_live_material(sh13_p0, [sh13_c], 450.0) is True
    b_sh13 = NuxelBody("sh13", "rigid", [sh13_p0, sh13_c, sh13_p1], smooth_min_k=450.0)
    assert float(eval_body_sdf_v25(b_sh13, np.array([[-0.039935, 0.0, 0.040]]))[0]) < -9e-6
    assert "target_obj_p0" in _build_nuxel_twin_grasp_xml(b_sh13)
    sh101_c = Nuxel(pid="c", pos=np.array([0.0, 0.0, 0.040]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                    size=np.array([0.03899, 0.03899, 0.03899]), eps=np.array([1.0, 1.0]), sign=-1, level=1, parent_pid="p0")
    assert _primitive_has_live_material(sh13_p0, [sh101_c], 45.0) is True
    b_sh101 = NuxelBody("sh101_k45", "rigid", [sh13_p0, sh101_c, sh13_p1], smooth_min_k=45.0)
    assert float(eval_body_sdf_v25(b_sh101, np.array([[-0.039495, 0.0, 0.040]]))[0]) < -4e-6
    oc13_c = Nuxel(pid="c", pos=np.array([0.0046, 0.0215, 0.0415]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                   size=np.array([0.06190769498, 0.06190769498, 0.06190769498]), eps=np.array([1.0, 1.0]), sign=-1, level=1, parent_pid="p0")
    assert _primitive_has_live_material(oc_p0, [oc13_c], 450.0) is True
    b_oc13 = NuxelBody("oc13", "rigid", [oc_p0, oc13_c, oc_p1], smooth_min_k=450.0)
    assert float(eval_body_sdf_v25(b_oc13, np.array([[-0.00833576289, -0.03896063090, 0.03728181645]]))[0]) < -9e-6

    # 20. Astra R9 NEW-R9-P1-2: 0.2 mm & 0.4 mm shells + 0.14 mm cap MUST cover BOTH inner & outer walls in Formal AND Fast!
    sh20_c = Nuxel(pid="c", pos=np.array([0.0, 0.0, 0.040]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                   size=np.array([0.0398, 0.0398, 0.0398]), eps=np.array([1.0, 1.0]), sign=-1, level=1, parent_pid="p0")
    b_sh20 = NuxelBody("sh20", "rigid", [sh13_p0, sh20_c, sh13_p1], smooth_min_k=450.0)
    for pts_s in (sample_body_surface_v25(b_sh20, 2000, seed=7), _sample_body_surface_fast(b_sh20, 1600, seed=7)):
        r_s = np.linalg.norm(pts_s - np.array([0.0, 0.0, 0.040]), axis=1)
        sh_pts = r_s[r_s < 0.050]
        assert int(np.sum(sh_pts > 0.0399)) >= 300 and int(np.sum(sh_pts < 0.0399)) >= 300
    sh40_c = Nuxel(pid="c", pos=np.array([0.0, 0.0, 0.040]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                   size=np.array([0.0396, 0.0396, 0.0396]), eps=np.array([1.0, 1.0]), sign=-1, level=1, parent_pid="p0")
    sh40_p1 = Nuxel(pid="p1", pos=np.array([0.100, 0.0, 0.040]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                    size=np.array([0.035, 0.035, 0.035]), eps=np.array([1.0, 1.0]), sign=1, level=1, parent_pid="p0")
    b_sh40 = NuxelBody("sh40", "rigid", [sh13_p0, sh40_c, sh40_p1], smooth_min_k=450.0)
    pts_f40 = _sample_body_surface_fast(b_sh40, 1600, seed=7)
    r_f40 = np.linalg.norm(pts_f40 - np.array([0.0, 0.0, 0.040]), axis=1)
    assert int(np.sum((r_f40 < 0.050) & (r_f40 > 0.0398))) >= 200 and int(np.sum((r_f40 < 0.050) & (r_f40 < 0.0398))) >= 200
    oc14_c = Nuxel(pid="c", pos=np.array([0.0046, 0.0215, 0.0415]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                   size=np.array([0.06189769498, 0.06189769498, 0.06189769498]), eps=np.array([1.0, 1.0]), sign=-1, level=1, parent_pid="p0")
    b_oc14 = NuxelBody("oc14", "rigid", [oc_p0, oc14_c, oc_p1], smooth_min_k=450.0)
    for pts_c in (sample_body_surface_v25(b_oc14, 2000, seed=7), _sample_body_surface_fast(b_oc14, 1600, seed=7)):
        assert int(np.sum(pts_c[:, 0] < 0.030)) >= 10

    # 21. Astra R9 NEW-R9-P1-3: internal 15 mm cavity MUST NOT delete k=45 smooth-union blend surface (AND hybrid thin-shell + blend neck)!
    u_p0 = Nuxel(pid="p0", pos=np.array([0.0, 0.0, 0.040]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                 size=np.array([0.040, 0.040, 0.040]), eps=np.array([1.0, 1.0]), sign=1)
    u_p1 = Nuxel(pid="p1", pos=np.array([0.055, 0.0, 0.040]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                 size=np.array([0.040, 0.040, 0.040]), eps=np.array([1.0, 1.0]), sign=1, level=1, parent_pid="p0")
    u_c15 = Nuxel(pid="c", pos=np.array([0.0, 0.0, 0.040]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                  size=np.array([0.015, 0.015, 0.015]), eps=np.array([1.0, 1.0]), sign=-1, level=1, parent_pid="p0")
    b_blend_cav = NuxelBody("blend_cav", "rigid", [u_p0, u_p1, u_c15], smooth_min_k=45.0)
    pts_bc = sample_body_surface_v25(b_blend_cav, 4000, seed=7)
    p_ref = np.array([0.012, 0.04764145717445327, 0.040])
    neck_hits = int(np.sum((pts_bc[:, 0] > 0.005) & (pts_bc[:, 0] < 0.020)))
    assert neck_hits >= 300 and float(np.min(np.linalg.norm(pts_bc - p_ref[None, :], axis=1))) < 0.004
    assert float(np.max(np.abs(eval_body_sdf_v25(b_blend_cav, pts_bc)))) <= 0.001
    # Hybrid torture test: LIVE 1.2 mm thin shell (above h/2=1.0 mm at k=45) on p0 smooth-unioned with p1 keeps BOTH thin shell AND blend neck!
    sh120_c = Nuxel(pid="c", pos=np.array([0.0, 0.0, 0.040]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                    size=np.array([0.0388, 0.0388, 0.0388]), eps=np.array([1.0, 1.0]), sign=-1, level=1, parent_pid="p0")
    b_hybrid = NuxelBody("hybrid_thin_blend", "rigid", [u_p0, u_p1, sh120_c], smooth_min_k=45.0)
    pts_hb = sample_body_surface_v25(b_hybrid, 4000, seed=7)
    assert float(np.min(np.linalg.norm(pts_hb - p_ref[None, :], axis=1))) < 0.005
    assert int(np.sum(pts_hb[:, 0] < -0.038)) >= 50 and int(np.sum(pts_hb[:, 0] < -0.030)) >= 250
    assert float(np.max(np.abs(eval_body_sdf_v25(b_hybrid, pts_hb)))) <= 0.001

    # 22. Astra R10 NEW-R10-P1-1: large-radius (120 mm, 200 mm) & ultra-thin (0.02 mm @ k=4500) shells MUST keep ~50% outer share!
    big_p0 = Nuxel(pid="p0", pos=np.array([0.0, 0.0, 0.120]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                   size=np.array([0.120, 0.120, 0.120]), eps=np.array([1.0, 1.0]), sign=1)
    big_c = Nuxel(pid="c", pos=np.array([0.0, 0.0, 0.120]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                  size=np.array([0.11987, 0.11987, 0.11987]), eps=np.array([1.0, 1.0]), sign=-1, level=1, parent_pid="p0")
    big_p1 = Nuxel(pid="p1", pos=np.array([0.185, 0.0, 0.120]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                   size=np.array([0.015, 0.015, 0.015]), eps=np.array([1.0, 1.0]), sign=1, level=1, parent_pid="p0")
    b_big = NuxelBody("big120", "rigid", [big_p0, big_c, big_p1], smooth_min_k=450.0)
    pts_big = sample_body_surface_v25(b_big, 6000, seed=7)
    r_big = np.linalg.norm(pts_big - np.array([0.0, 0.0, 0.120]), axis=1)
    sh_big = r_big[r_big < 0.140]
    outer_frac_120 = float(np.mean(sh_big > 0.119935))
    assert 0.46 <= outer_frac_120 <= 0.54 and float(np.max(np.abs(eval_body_sdf_v25(b_big, pts_big)))) <= 0.001
    thin02_c = Nuxel(pid="c", pos=np.array([0.0, 0.0, 0.040]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                     size=np.array([0.03998, 0.03998, 0.03998]), eps=np.array([1.0, 1.0]), sign=-1, level=1, parent_pid="p0")
    b_thin02 = NuxelBody("thin02_k4500", "rigid", [sh13_p0, thin02_c, sh13_p1], smooth_min_k=4500.0)
    pts_t02 = sample_body_surface_v25(b_thin02, 6000, seed=7)
    r_t02 = np.linalg.norm(pts_t02 - np.array([0.0, 0.0, 0.040]), axis=1)
    sh_t02 = r_t02[r_t02 < 0.050]
    outer_frac_02 = float(np.mean(sh_t02 > 0.03999))
    assert 0.46 <= outer_frac_02 <= 0.54 and float(np.max(np.abs(eval_body_sdf_v25(b_thin02, pts_t02)))) <= 0.001

    # 23. Astra R10 NEW-R10-P1-2: 0.112 mm off-center cap MUST be recovered by Formal & Fast (zero silent quad-limit skip)!
    oc112_c = Nuxel(pid="c", pos=np.array([0.0046, 0.0215, 0.0415]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                    size=np.array([0.06192569498, 0.06192569498, 0.06192569498]), eps=np.array([1.0, 1.0]), sign=-1, level=1, parent_pid="p0")
    b_oc112 = NuxelBody("oc112", "rigid", [oc_p0, oc112_c, oc_p1], smooth_min_k=450.0)
    pts_112 = sample_body_surface_v25(b_oc112, 40000, seed=7)
    assert int(np.sum(pts_112[:, 0] < 0.030)) >= 6 and float(np.max(np.abs(eval_body_sdf_v25(b_oc112, pts_112)))) <= 0.001
    pts_112_fast = _sample_body_surface_fast(b_oc112, 1600, seed=7)
    assert int(np.sum(pts_112_fast[:, 0] < 0.030)) >= 1

    # 24. Astra R10 NEW-R10-P1-3: single-positive-primitive real off-center caps (0.13 / 0.14 mm) MUST succeed consistently!
    for cap_name, cap_c in [("single_oc13", oc13_c), ("single_oc14", oc14_c)]:
        b_s_cap = NuxelBody(cap_name, "rigid", [oc_p0, cap_c], smooth_min_k=450.0)
        pts_sc_f = sample_body_surface_v25(b_s_cap, 2000, seed=7)
        pts_sc_fast = _sample_body_surface_fast(b_s_cap, 512, seed=7)
        assert len(pts_sc_f) == 2000 and float(np.max(np.abs(eval_body_sdf_v25(b_s_cap, pts_sc_f)))) <= 0.001
        assert len(pts_sc_fast) == 512

    # 25. Astra R10 NEW-R10-P2-1: Fast MUST preserve exposed live parts after downsampling (0.13 mm cap + 50 mm / 35 mm sphere)!
    big50_p1 = Nuxel(pid="p1", pos=np.array([0.100, 0.0, 0.040]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                     size=np.array([0.050, 0.050, 0.050]), eps=np.array([1.0, 1.0]), sign=1, level=1, parent_pid="p0")
    b_cap50 = NuxelBody("oc13_p50", "rigid", [oc_p0, oc13_c, big50_p1], smooth_min_k=450.0)
    for sd in range(5):
        assert int(np.sum(_sample_body_surface_fast(b_cap50, 1600, seed=sd)[:, 0] < 0.030)) >= 1
    b_cap35 = NuxelBody("oc13_p35", "rigid", [oc_p0, oc13_c, sh40_p1], smooth_min_k=450.0)
    for sd in range(10):
        assert int(np.sum(_sample_body_surface_fast(b_cap35, 512, seed=sd)[:, 0] < 0.030)) >= 1

    # 26. Astra R10 NEW-R10-P2-2: Fast MUST recover low-k (k=45) strong smooth-union blend neck cleanly!
    pts_fast_blend = _sample_body_surface_fast(b_blend_cav, 4000, seed=7)
    fast_neck_hits = int(np.sum((pts_fast_blend[:, 0] > 0.005) & (pts_fast_blend[:, 0] < 0.020)))
    assert fast_neck_hits >= 300 and float(np.min(np.linalg.norm(pts_fast_blend - p_ref[None, :], axis=1))) < 0.004

    # 27. Astra R11 NEW-R11-P1-1: symmetric dual caps (oblate cavity leaving top & bottom caps) MUST cover BOTH sides equally!
    dc_s = Nuxel(pid="p0", pos=np.array([0.0, 0.0, 0.040]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                 size=np.array([0.040, 0.040, 0.040]), eps=np.array([1.0, 1.0]), sign=1)
    dc_c = Nuxel(pid="c", pos=np.array([0.0, 0.0, 0.040]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                 size=np.array([0.050, 0.050, 0.039885]), eps=np.array([1.0, 1.0]), sign=-1, level=1, parent_pid="p0")
    b_dual = NuxelBody("dual_cap", "rigid", [dc_s, dc_c], smooth_min_k=450.0)
    pts_dual = sample_body_surface_v25(b_dual, 4000, seed=7)
    top_n = int(np.sum(pts_dual[:, 2] > 0.040))
    bot_n = int(np.sum(pts_dual[:, 2] < 0.040))
    assert top_n >= 1600 and bot_n >= 1600 and float(np.max(np.abs(eval_body_sdf_v25(b_dual, pts_dual)))) <= 0.001

    # 28. Astra R11 NEW-R11-P1-2: single-solid 0.20 mm off-center cap MUST NOT return truncated frozen MT6 bubble!
    oc20_c = Nuxel(pid="c", pos=np.array([0.0046, 0.0215, 0.0415]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                   size=np.array([0.06183769498, 0.06183769498, 0.06183769498]), eps=np.array([1.0, 1.0]), sign=-1, level=1, parent_pid="p0")
    b_oc20_s = NuxelBody("oc20_single", "rigid", [oc_p0, oc20_c], smooth_min_k=450.0)
    pts_oc20 = sample_body_surface_v25(b_oc20_s, 4000, seed=7)
    axis_oc = oc_p0.pos - oc20_c.pos
    axis_oc = axis_oc / float(np.linalg.norm(axis_oc))
    rel_oc = pts_oc20 - oc_p0.pos[None, :]
    rad_oc = np.linalg.norm(rel_oc - (rel_oc @ axis_oc)[:, None] * axis_oc[None, :], axis=1)
    assert float(np.max(rad_oc)) > 0.0040 and float(np.min(rad_oc)) < 0.0005

    # 29. Astra R11 NEW-R11-P1-3: 1.40 mm & 1.50 mm caps MUST preserve exact theoretical area share (~38.6% / 40.4%, zero 15% cliff)!
    for r_cav_mm, lo_sh, hi_sh in ((60.63769498, 0.35, 0.42), (60.53769498, 0.37, 0.44)):
        c_t = Nuxel(pid="c", pos=np.array([0.0046, 0.0215, 0.0415]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                    size=np.array([r_cav_mm / 1000.0] * 3), eps=np.array([1.0, 1.0]), sign=-1, level=1, parent_pid="p0")
        b_ct = NuxelBody(f"cap_{r_cav_mm}", "rigid", [oc_p0, c_t, oc_p1], smooth_min_k=450.0)
        pts_ct = sample_body_surface_v25(b_ct, 10000, seed=7)
        sh_frac = float(np.mean(pts_ct[:, 0] < 0.050))
        assert lo_sh <= sh_frac <= hi_sh, f"Cap area share out of range for r_cav={r_cav_mm}: {sh_frac:.4f}"

    # 30. Astra R11 NEW-R11-P2-1: invalid smooth_min_k <= 0 MUST raise ValueError (never silently coerced)!
    for bad_k in (0.0, -1.0):
        b_badk = NuxelBody("badk", "rigid", [u_p0, u_c15], smooth_min_k=bad_k)
        with pytest.raises(ValueError):
            sample_body_surface_v25(b_badk, 512, seed=7)
        with pytest.raises(ValueError):
            eval_body_sdf_v25(b_badk, np.array([[0.0, 0.0, 0.04]]))

    # 31. Astra R11/R12: Fast MUST recover smooth-union bridges at k=175/200 (dist=86 mm), k=450 (dist=82 mm),
    # AND unequal-radius spheres (38/42 mm, dist=82 mm, k=450 — free gap only 2 mm at x in (38, 40) mm)!
    for k_br, r_a, r_b, d_br, gap_lo, gap_hi in (
        (175.0, 0.040, 0.040, 0.086, 0.040, 0.046),
        (200.0, 0.040, 0.040, 0.086, 0.040, 0.046),
        (450.0, 0.040, 0.040, 0.082, 0.040, 0.042),
        (450.0, 0.038, 0.042, 0.082, 0.038, 0.040),
    ):
        s_a = Nuxel(pid="p0", pos=np.array([0.0, 0.0, 0.042]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                    size=np.array([r_a, r_a, r_a]), eps=np.array([1.0, 1.0]), sign=1)
        s_b = Nuxel(pid="p1", pos=np.array([d_br, 0.0, 0.042]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                    size=np.array([r_b, r_b, r_b]), eps=np.array([1.0, 1.0]), sign=1, level=1, parent_pid="p0")
        b_br = NuxelBody(f"br_{int(k_br)}_{int(r_a*1000)}_{int(r_b*1000)}", "rigid", [s_a, s_b], smooth_min_k=k_br)
        pts_br = _sample_body_surface_fast(b_br, 10000, seed=7)
        br_hits = int(np.sum((pts_br[:, 0] > gap_lo) & (pts_br[:, 0] < gap_hi)))
        assert br_hits >= 5, f"Fast missed bridge at k={k_br}, r=({r_a},{r_b}), d={d_br}: {br_hits} hits"
    # Also verify off-axis parallel rods whose closest gap lies OFF the center-to-center line!
    sa_off = Nuxel(pid="p0", pos=np.array([0.0, 0.0, 0.040]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                   size=np.array([0.015, 0.060, 0.015]), eps=np.array([0.15, 0.15]), sign=1)
    sb_off = Nuxel(pid="p1", pos=np.array([0.0315, 0.090, 0.040]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                   size=np.array([0.015, 0.060, 0.015]), eps=np.array([0.15, 0.15]), sign=1, level=1, parent_pid="p0")
    b_off = NuxelBody("offaxis_bridge", "rigid", [sa_off, sb_off], smooth_min_k=450.0)
    pts_off = _sample_body_surface_fast(b_off, 10000, seed=7)
    off_hits = int(np.sum((pts_off[:, 0] > 0.015) & (pts_off[:, 0] < 0.0165) & (pts_off[:, 1] > 0.030) & (pts_off[:, 1] < 0.060)))
    assert off_hits >= 10, f"Fast missed off-axis parallel-rod bridge: {off_hits} hits"

    # 32. Astra R12 NEW-R12-P1-1: Rotated symmetric dual cap (short axis = normalize([1, 6, 7])) MUST cover BOTH sides!
    q_rot = np.array([0.93670417, -0.34535804, 0.05755967, 0.0], dtype=np.float64)
    q_rot /= np.linalg.norm(q_rot)
    axis_rot = np.array([1.0, 6.0, 7.0], dtype=np.float64)
    axis_rot /= np.linalg.norm(axis_rot)
    s_rdual = Nuxel(pid="p0", pos=np.array([0.0, 0.0, 0.040]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                    size=np.array([0.040, 0.040, 0.040]), eps=np.array([1.0, 1.0]), sign=1)
    c_rdual = Nuxel(pid="c0", pos=np.array([0.0, 0.0, 0.040]), quat=q_rot,
                    size=np.array([0.050, 0.050, 0.039885]), eps=np.array([1.0, 1.0]), sign=-1, level=1, parent_pid="p0")
    b_rdual = NuxelBody("rot_dual_cap", "rigid", [s_rdual, c_rdual], smooth_min_k=450.0)
    pts_rd = sample_body_surface_v25(b_rdual, 4000, seed=7)
    proj_rd = (pts_rd - np.array([0.0, 0.0, 0.040])) @ axis_rot
    pos_rd = int(np.sum(proj_rd > 0.03))
    neg_rd = int(np.sum(proj_rd < -0.03))
    assert pos_rd >= 1400 and neg_rd >= 1400, f"Rotated dual cap imbalanced/missing side: pos={pos_rd}, neg={neg_rd}"

    # 33. Astra R12 NEW-R12-P1-2: Single-solid 0.20 mm off-center cap at arbitrary offset [3.6, 21.7, 41.2] mm MUST
    # NOT accept truncated 1.82 mm frozen MT6 bubble (must recover full ~4.46 mm radial skirt)!
    s_oc = Nuxel(pid="p0", pos=np.array([0.0, 0.0, 0.040]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                 size=np.array([0.040, 0.040, 0.040]), eps=np.array([1.0, 1.0]), sign=1)
    c_oc = Nuxel(pid="c0", pos=np.array([0.0036, 0.0217, 0.0412]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                 size=np.array([0.06182929867244983] * 3), eps=np.array([1.0, 1.0]), sign=-1, level=1, parent_pid="p0")
    b_oc = NuxelBody("offcenter_cap_r12", "rigid", [s_oc, c_oc], smooth_min_k=450.0)
    pts_oc = sample_body_surface_v25(b_oc, 4000, seed=7)
    u_oc = s_oc.pos - c_oc.pos
    u_oc /= np.linalg.norm(u_oc)
    rel_oc = pts_oc - s_oc.pos[None, :]
    r_perp_oc = np.linalg.norm(rel_oc - (rel_oc @ u_oc)[:, None] * u_oc[None, :], axis=1)
    assert float(np.max(r_perp_oc)) >= 0.0040, f"Single-solid off-center cap truncated: max r_perp={np.max(r_perp_oc)*1e3:.3f} mm"
    assert float(np.mean(r_perp_oc > 0.0025)) >= 0.45, f"Single-solid off-center cap skirt under-sampled: {np.mean(r_perp_oc > 0.0025):.3f}"

    # 34. Astra R13 NEW-R13-P1-1: Scale-invariant 1/20 (2 mm @ k=9000) & default-k (1.95 mm @ k=450) rotated dual caps!
    for tag_sc, r_sc, c_ax_sc, k_sc in (
        ("scaled_2mm_k9000", 0.002, [0.0025, 0.0025, 0.00199425], 9000.0),
        ("small_1p95mm_k450", 0.00195, [0.0024375, 0.0024375, 0.0018387], 450.0),
    ):
        s_sc = Nuxel(pid="p0", pos=np.array([0.0, 0.0, r_sc]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                     size=np.array([r_sc, r_sc, r_sc]), eps=np.array([1.0, 1.0]), sign=1)
        c_sc = Nuxel(pid="c0", pos=np.array([0.0, 0.0, r_sc]), quat=q_rot,
                     size=np.array(c_ax_sc, dtype=np.float64), eps=np.array([1.0, 1.0]), sign=-1, level=1, parent_pid="p0")
        b_sc = NuxelBody(tag_sc, "rigid", [s_sc, c_sc], smooth_min_k=k_sc)
        pts_sc = sample_body_surface_v25(b_sc, 4000, seed=7)
        pr_sc = (pts_sc - np.array([0.0, 0.0, r_sc])) @ axis_rot
        assert int(np.sum(pr_sc > 0.7 * r_sc)) >= 1400 and int(np.sum(pr_sc < -0.7 * r_sc)) >= 1400, (
            f"Scaled dual cap {tag_sc} missing side: pos={int(np.sum(pr_sc > 0.7 * r_sc))}, neg={int(np.sum(pr_sc < -0.7 * r_sc))}"
        )

    # 35. Astra R13 NEW-R13-P2-1 & NEW-R13-P2-2: Oblique unequal-radius spheres (38/42 mm, dir=[1,3,2]) WITH
    # concentric 15 mm interior cavity in Sphere A — Fast MUST recover bridge AND Formal MUST strictly converge
    # on neck surface (analytical neck radius 6.6714 mm; ZERO interior points with r < 4 mm)!
    u_ob = np.array([1.0, 3.0, 2.0], dtype=np.float64)
    u_ob /= np.linalg.norm(u_ob)
    p_a_ob = np.array([0.0, 0.0, 0.040], dtype=np.float64)
    p_b_ob = p_a_ob + 0.082 * u_ob
    s_ob_a = Nuxel(pid="p0", pos=p_a_ob, quat=np.array([1.0, 0.0, 0.0, 0.0]),
                   size=np.array([0.038, 0.038, 0.038]), eps=np.array([1.0, 1.0]), sign=1)
    c_ob_a = Nuxel(pid="c0", pos=p_a_ob, quat=np.array([1.0, 0.0, 0.0, 0.0]),
                   size=np.array([0.015, 0.015, 0.015]), eps=np.array([1.0, 1.0]), sign=-1, level=1, parent_pid="p0")
    s_ob_b = Nuxel(pid="p1", pos=p_b_ob, quat=np.array([1.0, 0.0, 0.0, 0.0]),
                   size=np.array([0.042, 0.042, 0.042]), eps=np.array([1.0, 1.0]), sign=1, level=1, parent_pid="p0")
    b_ob = NuxelBody("oblique_uneq_cav", "rigid", [s_ob_a, c_ob_a, s_ob_b], smooth_min_k=450.0)
    # Fast bridge hits
    pts_ob_fast = _sample_body_surface_fast(b_ob, 20000, seed=7)
    rel_ob_f = pts_ob_fast - p_a_ob[None, :]
    ax_ob_f = rel_ob_f @ u_ob
    gap_ob_f = int(np.sum((ax_ob_f > 0.038) & (ax_ob_f < 0.040)))
    assert gap_ob_f >= 20, f"Fast missed oblique cavity-sphere bridge: {gap_ob_f} hits"
    # Formal strict convergence on blend neck (analytical neck radius 6.6714 mm -> min radial >= 6.0 mm, max |SDF| <= 0.01 mm)
    pts_ob_form = sample_body_surface_v25(b_ob, 20000, seed=7)
    rel_ob = pts_ob_form - p_a_ob[None, :]
    ax_ob = rel_ob @ u_ob
    gap_mask = (ax_ob > 0.038) & (ax_ob < 0.040)
    assert int(np.sum(gap_mask)) >= 20
    r_perp_gap = np.linalg.norm(rel_ob[gap_mask] - ax_ob[gap_mask, None] * u_ob[None, :], axis=1)
    assert float(np.min(r_perp_gap)) >= 0.0060, f"Unconverged interior neck point: min_r={np.min(r_perp_gap)*1e3:.3f} mm"
    assert float(np.max(np.abs(eval_body_sdf_v25(b_ob, pts_ob_form)))) <= 1e-5

    # 36. Astra R14 NEW-R14-P2-1: Scale-invariant cavity-connectivity protection in witness clustering (1x, 1/10, 1/100 + slot-split cap)
    from nuxel.multipart_fit import _cluster_witness_points, _eval_part_sdf_v25, _find_live_material_witnesses
    for sc_c in (1.0, 0.1, 0.01):
        s_sl = Nuxel(pid="p0", pos=np.array([0.0, 0.0, 0.040 * sc_c]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                     size=np.array([0.040 * sc_c] * 3), eps=np.array([1.0, 1.0]), sign=1)
        c_sl = Nuxel(pid="c0", pos=np.array([0.0, 0.0, 0.040 * sc_c]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                     size=np.array([5e-5 * sc_c, 0.060 * sc_c, 0.060 * sc_c]), eps=np.array([0.15, 0.15]), sign=-1, level=1, parent_pid="p0")
        p_pair = np.array([[-5e-4 * sc_c, 0.0, 0.040 * sc_c], [5e-4 * sc_c, 0.0, 0.040 * sc_c]], dtype=np.float64)
        k_sl = 450.0 / sc_c
        ev_sl = lambda q, _s=s_sl, _c=c_sl, _k=k_sl: _eval_part_sdf_v25(_s, [_c], q, _k)
        w_res = _cluster_witness_points(p_pair, ev_sl(p_pair), min_sep=0.15 * 0.040 * sc_c, max_w=16, eval_fn=ev_sl, char_scale=0.040 * sc_c)
        assert len(w_res) == 2, f"Slot-separated witnesses merged at scale {sc_c}: {w_res}"
    # Counterexample B: slot-split thin bottom cap (2 cavities -> witnesses 0.274 mm apart across X=0 slot!)
    s_sb = Nuxel(pid="p0", pos=np.array([0.0, 0.0, 0.040]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                 size=np.array([0.040, 0.040, 0.040]), eps=np.array([1.0, 1.0]), sign=1)
    c_sb1 = Nuxel(pid="c0", pos=np.array([0.0, 0.0, 0.040]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                  size=np.array([5e-5, 0.060, 0.060]), eps=np.array([0.15, 0.15]), sign=-1, level=1, parent_pid="p0")
    c_sb2 = Nuxel(pid="c1", pos=np.array([0.0, 0.0, 0.062]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                  size=np.array([0.061885, 0.061885, 0.061885]), eps=np.array([1.0, 1.0]), sign=-1, level=1, parent_pid="p0")
    w_sb = _find_live_material_witnesses(s_sb, [c_sb1, c_sb2], 450.0)
    xs_sb = [w[0] for w in w_sb]
    assert any(x > 0.0 for x in xs_sb) and any(x < 0.0 for x in xs_sb), f"Slot-split cap missed one side: {w_sb}"

    # 37. Astra R14 NEW-R14-P2-2: 1/2000 scaled oblique unequal spheres (19/21 um, dist=41 um, k=900000) Fast bridge!
    sc_m = 1.0 / 2000.0
    p_a_m = p_a_ob * sc_m
    p_b_m = p_a_m + (0.082 * sc_m) * u_ob
    s_ma = Nuxel(pid="p0", pos=p_a_m, quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.038 * sc_m] * 3), eps=np.array([1.0, 1.0]), sign=1)
    c_ma = Nuxel(pid="c0", pos=p_a_m, quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.015 * sc_m] * 3), eps=np.array([1.0, 1.0]), sign=-1, level=1, parent_pid="p0")
    s_mb = Nuxel(pid="p1", pos=p_b_m, quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.042 * sc_m] * 3), eps=np.array([1.0, 1.0]), sign=1, level=1, parent_pid="p0")
    b_micro = NuxelBody("micro_bridge_1_2000", "rigid", [s_ma, c_ma, s_mb], smooth_min_k=450.0 / sc_m)
    pts_micro_f = _sample_body_surface_fast(b_micro, 20000, seed=7)
    ax_micro = (pts_micro_f - p_a_m[None, :]) @ u_ob
    micro_hits = int(np.sum((ax_micro > 0.038 * sc_m) & (ax_micro < 0.040 * sc_m)))
    assert micro_hits >= 20, f"Fast missed 1/2000 scaled bridge: {micro_hits} hits"

    # 38. Astra R14 NEW-R14-P2-3: Single flat ellipsoid [60, 15, 2] mm MUST obey unified <= 0.0004 mm residual contract!
    s_flat = Nuxel(pid="p0", pos=np.array([0.0, 0.0, 0.040]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                   size=np.array([0.060, 0.015, 0.002]), eps=np.array([1.0, 1.0]), sign=1)
    b_flat = NuxelBody("flat_ellipsoid", "rigid", [s_flat], smooth_min_k=450.0)
    pts_flat = sample_body_surface_v25(b_flat, 20000, seed=7)
    max_flat_res = float(np.max(np.abs(eval_body_sdf_v25(b_flat, pts_flat))))
    assert max_flat_res <= 4.0e-7, f"Flat ellipsoid exceeded unified residual contract: max|f|={max_flat_res*1e3:.5f} mm"

    # 39. Astra R15 NEW-R15-P2-1: Asymmetric (-0.4/+0.6 mm across 1x..1/1000x) AND wide (±2 mm) slot-separated clustering!
    for sc_a in (1.0, 0.1, 0.01, 0.001):
        s_a15 = Nuxel(pid="p0", pos=np.array([0.0, 0.0, 0.040 * sc_a]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                      size=np.array([0.040 * sc_a] * 3), eps=np.array([1.0, 1.0]), sign=1)
        c_a15 = Nuxel(pid="c0", pos=np.array([0.0, 0.0, 0.040 * sc_a]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                      size=np.array([5e-5 * sc_a, 0.060 * sc_a, 0.060 * sc_a]), eps=np.array([0.15, 0.15]), sign=-1, level=1, parent_pid="p0")
        ev_a15 = lambda q, _s=s_a15, _c=c_a15, _k=450.0 / sc_a: _eval_part_sdf_v25(_s, [_c], q, _k)
        for xl, xr in ((-4e-4, 6e-4), (-2e-3, 2e-3)):
            p_pr = np.array([[xl * sc_a, 0.0, 0.040 * sc_a], [xr * sc_a, 0.0, 0.040 * sc_a]], dtype=np.float64)
            w_a15 = _cluster_witness_points(p_pr, ev_a15(p_pr), min_sep=0.15 * 0.040 * sc_a, max_w=16, eval_fn=ev_a15, char_scale=0.040 * sc_a)
            assert len(w_a15) == 2, f"Asymmetric/wide slot witnesses merged at scale={sc_a}, ({xl},{xr}): {w_a15}"

    # 40. Astra R15 NEW-R15-P2-2: Offset +0.7 mm slot-split thin bottom cap MUST discover BOTH left & right witnesses!
    c_sb1_off = Nuxel(pid="c0", pos=np.array([0.0007, 0.0, 0.040]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                      size=np.array([5e-5, 0.060, 0.060]), eps=np.array([0.15, 0.15]), sign=-1, level=1, parent_pid="p0")
    w_sb_off = _find_live_material_witnesses(s_sb, [c_sb1_off, c_sb2], 450.0)
    xs_off = [w[0] for w in w_sb_off]
    assert any(x < 0.00065 for x in xs_off) and any(x > 0.00075 for x in xs_off), f"Offset slot cap missed side: {w_sb_off}"

    # 41. Astra R15 NEW-R15-P2-3: 30-deg rotated offset boxes (2.5 mm physical gap, overlapping world AABBs) Fast bridge!
    th30 = math.pi / 6.0
    q30 = np.array([math.cos(0.5 * th30), 0.0, 0.0, math.sin(0.5 * th30)], dtype=np.float64)
    u30 = np.array([math.cos(th30), math.sin(th30), 0.0], dtype=np.float64)
    v30 = np.array([-math.sin(th30), math.cos(th30), 0.0], dtype=np.float64)
    p_r30_a = np.array([0.0, 0.0, 0.040], dtype=np.float64)
    p_r30_b = p_r30_a + 0.2425 * u30 + 0.053 * v30
    s_r30_a = Nuxel(pid="p0", pos=p_r30_a, quat=q30, size=np.array([0.120, 0.120, 0.030]), eps=np.array([0.15, 0.15]), sign=1)
    s_r30_b = Nuxel(pid="p1", pos=p_r30_b, quat=q30, size=np.array([0.120, 0.030, 0.030]), eps=np.array([0.15, 0.15]), sign=1, level=1, parent_pid="p0")
    for b_r30 in (
        NuxelBody("rot30_ab", "rigid", [s_r30_a, s_r30_b], smooth_min_k=450.0),
        NuxelBody("rot30_ba", "rigid", [s_r30_b, s_r30_a], smooth_min_k=450.0),
    ):
        pts_r30 = _sample_body_surface_fast(b_r30, 20000, seed=7)
        proj_u30 = (pts_r30 - p_r30_a[None, :]) @ u30
        hits_r30 = int(np.sum((proj_u30 > 0.120) & (proj_u30 < 0.1225)))
        assert hits_r30 >= 20, f"Fast missed 30-deg rotated offset box bridge ({b_r30.id}): {hits_r30} hits"

    # 42. Astra R16 NEW-R16-P2-1: Rotation-invariant spherical cavity barrier (0 deg vs 45 deg MUST both detect barrier!)
    from nuxel.multipart_fit import _segment_has_cavity_barrier
    s_sph16 = Nuxel(pid="p0", pos=np.array([0.0, 0.0, 0.040]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                    size=np.array([0.040, 0.040, 0.040]), eps=np.array([1.0, 1.0]), sign=1)
    p_l16 = np.array([-0.00296, 0.0, 0.079888], dtype=np.float64)
    p_r16 = np.array([0.00296, 0.0, 0.079888], dtype=np.float64)
    for deg_c in (0.0, 45.0):
        th_c = math.radians(deg_c)
        q_c = np.array([math.cos(0.5 * th_c), 0.0, 0.0, math.sin(0.5 * th_c)], dtype=np.float64)
        c_sph16 = Nuxel(pid="c0", pos=np.array([0.000185, 0.000195, 0.079888]), quat=q_c,
                        size=np.array([0.0002, 0.0002, 0.0002]), eps=np.array([1.0, 1.0]), sign=-1, level=1, parent_pid="p0")
        ev_16 = lambda q, _s=s_sph16, _c=c_sph16: _eval_part_sdf_v25(_s, [_c], q, 450.0)
        assert _segment_has_cavity_barrier(p_l16, p_r16, ev_16, [c_sph16]) is True, f"Missed barrier at rot={deg_c}"
        assert _segment_has_cavity_barrier(p_l16, p_r16, ev_16, None) is True, f"Missed barrier (no cavs) at rot={deg_c}"
        pair_16 = np.vstack([p_l16, p_r16])
        w_16 = _cluster_witness_points(pair_16, ev_16(pair_16), min_sep=0.006, max_w=16, eval_fn=ev_16, owned_cavs=[c_sph16])
        assert len(w_16) == 2, f"Spherical barrier witnesses merged at rot={deg_c}: {w_16}"

    # 43. Astra R16 NEW-R16-P2-2: Pass 1 MUST NOT drop unvisited candidates (17-pt minimal + X=12..38 mm slot-split sphere)!
    for off_s in (0.012, 0.020, 0.030, 0.038):
        c_slot16 = Nuxel(pid="c0", pos=np.array([off_s, 0.0, 0.040]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                         size=np.array([5e-5, 0.060, 0.060]), eps=np.array([0.15, 0.15]), sign=-1, level=1, parent_pid="p0")
        w_slot16 = _find_live_material_witnesses(s_sph16, [c_slot16], 450.0)
        assert any(w[0] > off_s + 5e-5 for w in w_slot16), f"Offset slot X={off_s*1e3:.0f}mm lost right side: {w_slot16}"
    # 17-point minimal clustering test (16 left + 1 right, all >= 8 mm apart > min_sep=6 mm)
    c_sl20 = Nuxel(pid="c0", pos=np.array([0.020, 0.0, 0.040]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                   size=np.array([5e-5, 0.060, 0.060]), eps=np.array([0.15, 0.15]), sign=-1, level=1, parent_pid="p0")
    ev_sl20 = lambda q: _eval_part_sdf_v25(s_sph16, [c_sl20], q, 450.0)
    left_16 = np.array([[x, y, 0.040] for x in (-0.016, -0.008, 0.0, 0.008) for y in (-0.016, -0.008, 0.0, 0.008)], dtype=np.float64)
    right_1 = np.array([[0.030, 0.0, 0.040]], dtype=np.float64)
    pts_17 = np.vstack([left_16, right_1])
    for mw in (17, 24):
        w_17 = _cluster_witness_points(pts_17, ev_sl20(pts_17), min_sep=0.006, max_w=mw, eval_fn=ev_sl20, owned_cavs=[c_sl20])
        assert len(w_17) == 17 and any(w[0] > 0.025 for w in w_17), f"17-pt minimal clustering lost right witness at max_w={mw}: {len(w_17)}"
    # 3-component 2-slot sphere (X=15 mm & X=32 mm slots -> MUST retain witnesses in L, M, AND R!)
    c_2s_a = Nuxel(pid="c0", pos=np.array([0.015, 0.0, 0.040]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                   size=np.array([5e-5, 0.060, 0.060]), eps=np.array([0.15, 0.15]), sign=-1, level=1, parent_pid="p0")
    c_2s_b = Nuxel(pid="c1", pos=np.array([0.032, 0.0, 0.040]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                   size=np.array([5e-5, 0.060, 0.060]), eps=np.array([0.15, 0.15]), sign=-1, level=1, parent_pid="p0")
    w_3comp = _find_live_material_witnesses(s_sph16, [c_2s_a, c_2s_b], 450.0)
    assert any(w[0] < 0.01495 for w in w_3comp) and any(0.01505 < w[0] < 0.03195 for w in w_3comp) and any(w[0] > 0.03205 for w in w_3comp), (
        f"3-component 2-slot sphere missed a component: {w_3comp}"
    )

    # 44. Astra R17 NEW-R17-P2-1: 7 cavities along segment (6 miss + 1 hit at X=19 mm), k=50000, owned_cavs=None!
    cavs_7r = [
        Nuxel(pid=f"c7_{i}", pos=np.array([x_m * 1e-3, 1.1e-3, 0.040]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
              size=np.array([1e-3, 1e-3, 1e-3]), eps=np.array([1.0, 1.0]), sign=-1, level=1, parent_pid="p0")
        for i, x_m in enumerate((-24, -18, -12, -6, 0, 6))
    ] + [
        Nuxel(pid="c7_6", pos=np.array([19e-3, 0.9e-3, 0.040]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
              size=np.array([1e-3, 1e-3, 1e-3]), eps=np.array([1.0, 1.0]), sign=-1, level=1, parent_pid="p0")
    ]
    ev_7r = lambda q: _eval_part_sdf_v25(s_sph16, cavs_7r, q, 50000.0)
    pa_7r, pb_7r = np.array([-0.032, 0.0, 0.040]), np.array([0.032, 0.0, 0.040])
    for oc_7 in (None, cavs_7r):
        assert _segment_has_cavity_barrier(pa_7r, pb_7r, ev_7r, oc_7) is True
        assert _segment_has_cavity_barrier(pb_7r, pa_7r, ev_7r, oc_7) is True

    # 45. Astra R17 NEW-R17-P2-2 (A & B): Deformed bent thin slot + narrow 0.05 mm sphere (explicit & None, both dirs)!
    c_bend17 = Nuxel(pid="c0", pos=np.array([0.0, 0.0, 0.040]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                     size=np.array([5e-5, 0.060, 0.060]), eps=np.array([0.15, 0.15]), bend=np.array([20.0, 0.0]),
                     sign=-1, level=1, parent_pid="p0")
    ev_b17 = lambda q: _eval_part_sdf_v25(s_sph16, [c_bend17], q, 450.0)
    pa_b17, pb_b17 = np.array([-0.012, 0.0, 0.060]), np.array([0.0043, 0.0, 0.060])
    for oc_b in ([c_bend17], None):
        assert _segment_has_cavity_barrier(pa_b17, pb_b17, ev_b17, oc_b) is True
        assert _segment_has_cavity_barrier(pb_b17, pa_b17, ev_b17, oc_b) is True
    c_sp17 = Nuxel(pid="c0", pos=np.array([0.0021275, 0.00004875, 0.079888]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                   size=np.array([5e-5, 5e-5, 5e-5]), eps=np.array([1.0, 1.0]), sign=-1, level=1, parent_pid="p0")
    ev_sp17 = lambda q: _eval_part_sdf_v25(s_sph16, [c_sp17], q, 4500.0)
    for oc_s in ([c_sp17], None):
        assert _segment_has_cavity_barrier(p_l16, p_r16, ev_sp17, oc_s) is True
        assert _segment_has_cavity_barrier(p_r16, p_l16, ev_sp17, oc_s) is True

    # 46. Astra R17 NEW-R17-P2-3 & P2-4: Bent thin slot clustering (no dropped right side; redundant point never hides side)!
    pts_p23 = np.array([[-0.010, 0.0, 0.060], [0.0038, 0.0, 0.060], [0.0044, 0.0, 0.060]], dtype=np.float64)
    w_p23 = _cluster_witness_points(pts_p23, ev_b17(pts_p23), min_sep=0.006, max_w=24, eval_fn=ev_b17, char_scale=0.04, owned_cavs=[c_bend17])
    assert any(w[0] < 0.0041 for w in w_p23) and any(w[0] > 0.0042 for w in w_p23), f"P2-3 failed: {w_p23}"
    pts_p24 = np.array([[0.0032, 0.0, 0.060], [0.0036, 0.0, 0.060], [0.00435, 0.0, 0.060]], dtype=np.float64)
    w_p24 = _cluster_witness_points(pts_p24, ev_b17(pts_p24), min_sep=0.006, max_w=24, eval_fn=ev_b17, char_scale=0.04, owned_cavs=[c_bend17])
    assert len(w_p24) == 2 and any(w[0] > 0.0042 for w in w_p24), f"P2-4 failed: {w_p24}"

    # 47. Astra R17 NEW-R17-P2-5: Default budget max_w=16 (and 2) on pts_17 MUST cover BOTH left and right components!
    for mw17 in (2, 16):
        w_mw17 = _cluster_witness_points(pts_17, ev_sl20(pts_17), min_sep=0.006, max_w=mw17, eval_fn=ev_sl20, char_scale=0.04, owned_cavs=[c_sl20])
        assert len(w_mw17) == mw17 and any(w[0] > 0.025 for w in w_mw17), f"P2-5 failed at max_w={mw17}: {w_mw17}"

    # 48. Astra R17 NEW-R17-P2-6: Non-convex 1 mm hollow spherical shell + X=38 mm thin slot (1x & 1/1000x)!
    for sc_h in (1.0, 1e-3):
        s_h17 = Nuxel(pid="p0", pos=np.array([0.0, 0.0, 0.040 * sc_h]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                      size=np.array([0.040 * sc_h] * 3), eps=np.array([1.0, 1.0]), sign=1)
        c_hin = Nuxel(pid="c_in", pos=np.array([0.0, 0.0, 0.040 * sc_h]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                      size=np.array([0.039 * sc_h] * 3), eps=np.array([1.0, 1.0]), sign=-1, level=1, parent_pid="p0")
        c_hsl = Nuxel(pid="c_sl", pos=np.array([0.038 * sc_h, 0.0, 0.040 * sc_h]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                      size=np.array([5e-5 * sc_h, 0.060 * sc_h, 0.060 * sc_h]), eps=np.array([0.15, 0.15]), sign=-1, level=1, parent_pid="p0")
        w_h17 = _find_live_material_witnesses(s_h17, [c_hin, c_hsl], 450.0 / sc_h)
        assert any(w[0] < 0.03795 * sc_h for w in w_h17) and any(w[0] > 0.03805 * sc_h for w in w_h17), (
            f"P2-6 hollow shell lost right cap at sc={sc_h}: max_x={max(w[0] for w in w_h17)}"
        )

    # 49. Astra R17 NEW-R17-P2-7: Micro-scale 1/1000 sphere cavity (r = 2e-7 m) MUST NOT raise probability ValueError!
    sc_m17 = 1e-3
    s_m17 = Nuxel(pid="p0", pos=np.array([0.0, 0.0, 0.040 * sc_m17]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                  size=np.array([0.040 * sc_m17] * 3), eps=np.array([1.0, 1.0]), sign=1)
    c_m17 = Nuxel(pid="c0", pos=np.array([0.000185 * sc_m17, 0.000195 * sc_m17, 0.079888 * sc_m17]),
                  quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.0002 * sc_m17] * 3),
                  eps=np.array([1.0, 1.0]), sign=-1, level=1, parent_pid="p0")
    w_m17 = _find_live_material_witnesses(s_m17, [c_m17], 450.0 / sc_m17)
    pts_m17 = sample_body_surface_v25(NuxelBody("micro17", "rigid", [s_m17, c_m17], smooth_min_k=450.0 / sc_m17), 500, seed=7)
    assert len(w_m17) >= 1 and len(pts_m17) == 500

    # 50. Astra R17 NEW-R17-P2-8: Sub-1e-11 coordinate tie-breaking MUST stay strictly permutation-invariant!
    pts_p28 = np.array([[0.0, 0.0, 0.04], [3e-12, 0.0, 0.04], [0.006000000001, 0.0, 0.04]], dtype=np.float64)
    w_28f = _cluster_witness_points(pts_p28, ev_sl20(pts_p28), min_sep=0.006, max_w=24, eval_fn=ev_sl20, char_scale=0.04, owned_cavs=[c_sl20])
    w_28r = _cluster_witness_points(pts_p28[::-1], ev_sl20(pts_p28[::-1]), min_sep=0.006, max_w=24, eval_fn=ev_sl20, char_scale=0.04, owned_cavs=[c_sl20])
    assert w_28f == w_28r, f"P2-8 permutation mismatch: {w_28f} vs {w_28r}"

    # 51. Astra R17 NEW-R17-P2-9: Multi-cavity single-solid surface sampling MUST be bit-exact permutation-invariant!
    c_p29a = Nuxel(pid="c1", pos=np.array([-0.020, 0.0, 0.040]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                   size=np.array([0.008, 0.008, 0.008]), eps=np.array([1.0, 1.0]), sign=-1, level=1, parent_pid="p0")
    c_p29b = Nuxel(pid="c2", pos=np.array([0.020, 0.0, 0.040]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                   size=np.array([0.008, 0.008, 0.008]), eps=np.array([1.0, 1.0]), sign=-1, level=1, parent_pid="p0")
    pa_29 = sample_body_surface_v25(NuxelBody("x", "rigid", [s_sph16, c_p29a, c_p29b], smooth_min_k=450.0), 2000, seed=7)
    pb_29 = sample_body_surface_v25(NuxelBody("x", "rigid", [s_sph16, c_p29b, c_p29a], smooth_min_k=450.0), 2000, seed=7)
    assert np.array_equal(pa_29, pb_29), f"P2-9 cavity-order permutation diff: max={np.max(np.abs(pa_29 - pb_29))}"

    # 52. Astra R18 NEW-R18-P2-2: Bracketed brentq root-finding catches 20 nm bent thin slot with owned_cavs!
    s_o18 = Nuxel(pid="p0", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                  size=np.array([0.040, 0.040, 0.040]), eps=np.array([1.0, 1.0]), sign=1)
    c_b20nm = Nuxel(pid="c0", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                    size=np.array([2e-8, 0.060, 0.060]), eps=np.array([0.15, 0.15]), bend=np.array([20.0, 0.0]),
                    sign=-1, level=1, parent_pid="p0")
    ev_b20 = lambda q: _eval_part_sdf_v25(s_o18, [c_b20nm], q, 450.0)
    p_b18 = np.array([[-0.03, 0.001, 0.02], [0.03, 0.001, 0.02]], dtype=np.float64)
    assert _segment_has_cavity_barrier(p_b18[0], p_b18[1], ev_b20, [c_b20nm]) is True
    assert _segment_has_cavity_barrier(p_b18[1], p_b18[0], ev_b20, [c_b20nm]) is True
    assert len(_cluster_witness_points(p_b18, ev_b20(p_b18), 0.07, 2, ev_b20, 0.04, [c_b20nm])) == 2

    # 53. Astra R18 NEW-R18-P2-3: Spherical thin-shell cavity (`shell > 0`) MUST NOT use solid-ellipsoid shortcut!
    z_sh18 = 0.03998
    s_sh18 = Nuxel(pid="p0", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                   size=np.array([0.040, 0.040, 0.040]), eps=np.array([0.15, 0.15]), sign=1)
    c_sh18 = Nuxel(pid="c0", pos=np.array([0.0, 0.0, z_sh18]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                   size=np.array([0.0102, 0.0102, 0.0102]), eps=np.array([1.0, 1.0]), shell=0.0001,
                   sign=-1, level=1, parent_pid="p0")
    ev_sh18 = lambda q: _eval_part_sdf_v25(s_sh18, [c_sh18], q, 5000.0)
    p_sh18 = np.array([[0.0, 0.0, z_sh18], [0.02, 0.0, z_sh18]], dtype=np.float64)
    assert _segment_has_cavity_barrier(p_sh18[0], p_sh18[1], ev_sh18, [c_sh18]) is True
    assert len(_cluster_witness_points(p_sh18, ev_sh18(p_sh18), 0.021, 2, ev_sh18, 0.04, [c_sh18])) == 2

    # 54. Astra R18 NEW-R18-P2-4 & P2-5: 200:1 tapered needle & smooth cavity-union bulge MUST NOT false-merge!
    x_n18 = 0.1100817368760403
    s_n18 = Nuxel(pid="p0", pos=np.array([x_n18, 0.0, 0.0]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                  size=np.array([0.04, 0.04, 0.04]), eps=np.array([1.0, 1.0]), sign=1)
    c_n18 = Nuxel(pid="c0", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                  size=np.array([0.1, 0.0005, 0.0005]), eps=np.array([1.0, 1.0]), taper=np.array([0.5, 0.0]),
                  sign=-1, level=1, parent_pid="p0")
    ev_n18 = lambda q: _eval_part_sdf_v25(s_n18, [c_n18], q, 450.0)
    p_n18 = np.array([[x_n18, 0.0, -0.00024198729810778066], [x_n18, 0.0, 0.0006580127018922193]], dtype=np.float64)
    assert len(_cluster_witness_points(p_n18, ev_n18(p_n18), 0.006, 2, ev_n18, 0.04, [c_n18], smooth_k=450.0, solid_prim=s_n18)) == 2

    x_u18 = 0.1014
    s_u18 = Nuxel(pid="p0", pos=np.array([x_u18, 0.0, 0.0]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                  size=np.array([0.04, 0.04, 0.04]), eps=np.array([1.0, 1.0]), sign=1)
    cs_u18 = [
        Nuxel(pid=f"cu{j}", pos=np.array([0.0, j * 0.000013, 0.0]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
              size=np.array([0.1, 0.00025, 0.00025]), eps=np.array([1.0, 1.0]), sign=-1, level=1, parent_pid="p0")
        for j in (-1, 1)
    ]
    ev_u18 = lambda q: _eval_part_sdf_v25(s_u18, cs_u18, q, 450.0)
    p_u18 = np.array([[x_u18, -0.001 * 8.5 / 18.0, 0.0], [x_u18, 0.001 * 9.5 / 18.0, 0.0]], dtype=np.float64)
    assert len(_cluster_witness_points(p_u18, ev_u18(p_u18), 0.006, 2, ev_u18, 0.04, cs_u18, smooth_k=450.0, solid_prim=s_u18)) == 2

    # 55. Astra R18 NEW-R18-P2-6 & P2-7 & P2-8: Stage B occluded closest pair, min_sep=0 uniqueness, O(M) identical dedup!
    p_occ18 = np.array([[u * (13.0 + 0.5 * i) + (u < 0), 10.0 + 1.5 * i, 0.0] for u in (-1, 1) for i in range(8)] + [[35.0, 0.0, 0.0]], dtype=np.float64) / 1000.0
    cs_occ18 = [
        Nuxel(pid="c1", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.015] * 3), eps=np.array([1.0, 1.0]), sign=-1, level=1, parent_pid="p0"),
        Nuxel(pid="c2", pos=np.array([0.03, 0.0, 0.0]), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([5e-5, 0.06, 0.06]), eps=np.array([0.15, 0.15]), sign=-1, level=1, parent_pid="p0"),
    ]
    ev_occ18 = lambda q: _eval_part_sdf_v25(s_o18, cs_occ18, q, 450.0)
    w_occ18 = _cluster_witness_points(p_occ18, ev_occ18(p_occ18), 0.006, 2, ev_occ18, 0.04, cs_occ18)
    assert len(w_occ18) == 2 and any(w[0] > 0.032 for w in w_occ18), f"P2-6 occluded bridge failed: {w_occ18}"

    ev_s18 = lambda q: _eval_part_sdf_v25(s_o18, [], q, 450.0)
    p_ms0 = np.array([[0.0, 0.0, 0.0], [0.01, 0.0, 0.0]], dtype=np.float64)
    w_ms0 = _cluster_witness_points(p_ms0, ev_s18(p_ms0), 0.0, 2, ev_s18, 0.04, [])
    assert len(w_ms0) == 2 and w_ms0[0] != w_ms0[1], f"P2-7 min_sep=0 duplicate: {w_ms0}"

    w_z1024 = _cluster_witness_points(np.zeros((1024, 3)), -np.ones(1024), 0.006, 16, lambda q: -np.ones(len(q)), 0.04, [])
    assert len(w_z1024) == 1

    # 56. Astra R18 NEW-R18-P2-9, P2-10, P2-11, P2-12, P2-13: size validation, exact Z-pole, scale-free multi-prim areas, shell witnesses & dual-surface sampling!
    from nuxel.multipart_fit import _eval_sq_on_cube_uv, _sample_single_sq_surface_fast
    for bad_v in (0.0, -0.01):
        p_bad = Nuxel(pid="pb", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.01] * 3), eps=np.array([1.0, 1.0]), sign=1)
        p_bad.size[0] = bad_v
        with pytest.raises(ValueError):
            _sample_single_sq_surface_fast(p_bad, 1, np.random.default_rng(1))

    for e_mix in ([1.0, 0.1], [2.0, 0.1]):
        p_mix = Nuxel(pid="pm", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.04] * 3), eps=np.array(e_mix), sign=1)
        q_pole = _eval_sq_on_cube_uv(p_mix, np.array([4]), np.zeros(1), np.zeros(1))
        assert abs(float(q_pole[0, 2]) - 0.04) < 1e-14 and abs(float(p_mix.sdf(q_pole)[0])) < 1e-14
        pts_mix = _sample_single_sq_surface_fast(p_mix, 2000, np.random.default_rng(0))
        assert float(np.max(np.abs(p_mix.sdf(pts_mix)))) < 1e-12

    cnt_sc = []
    for sc_a in (1.0, 1e-3):
        pa_sc = Nuxel(pid="a", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.04 * sc_a] * 3), eps=np.array([1.0, 1.0]), sign=1)
        pb_sc = Nuxel(pid="b", pos=np.array([0.1 * sc_a, 0.0, 0.0]), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.004 * sc_a] * 3), eps=np.array([1.0, 1.0]), sign=1)
        pts_sc = _sample_body_surface_fast(NuxelBody("sc", "rigid", [pa_sc, pb_sc], smooth_min_k=450.0 / sc_a), 5000, seed=7) / sc_a
        cnt_sc.append(int(np.sum(pts_sc[:, 0] > 0.06)))
    assert cnt_sc[0] == cnt_sc[1] and 25 <= cnt_sc[0] <= 90, f"P2-11 scale area mismatch: {cnt_sc}"

    p_sh_s = Nuxel(pid="sh", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.04] * 3), eps=np.array([1.0, 1.0]), shell=0.002, sign=1)
    w_sh_s = _find_live_material_witnesses(p_sh_s, [], 450.0)
    assert len(w_sh_s) >= 1 and bool(np.all(p_sh_s.sdf(np.array(w_sh_s)) < -1e-4)), f"P2-12 shell witness positive: {w_sh_s}"
    b_sh_s = NuxelBody("sh_b", "rigid", [p_sh_s], smooth_min_k=450.0)
    for pts_sh_chk in (_sample_body_surface_fast(b_sh_s, 1000, seed=7), sample_body_surface_v25(b_sh_s, 1000, seed=7)):
        assert float(np.max(np.abs(p_sh_s.sdf(pts_sh_chk)))) < 1e-13
        r_sh_chk = np.linalg.norm(pts_sh_chk, axis=1)
        assert int(np.sum(r_sh_chk < 0.04)) >= 300 and int(np.sum(r_sh_chk > 0.04)) >= 300

    # 57. Astra R19 NEW-R19-P2-1 & P2-2: bent slot double crossing & non-ellipsoidal thin-shell cavity double crossing + grazing!
    s19 = Nuxel(pid="p0", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.04] * 3), eps=np.array([1.0, 1.0]), sign=1)
    c19_b = Nuxel(pid="c19b", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([2e-8, 0.06, 0.06]),
                  eps=np.array([0.15, 0.15]), bend=np.array([20.0, 0.0]), sign=-1, level=1, parent_pid="p0")
    p19_b = np.array([[1e-7, 0.0, -0.0293], [1e-7, 0.0, 0.0307]], dtype=np.float64)
    ev19_b = lambda q: _eval_part_sdf_v25(s19, [c19_b], q, 450.0)
    assert _segment_has_cavity_barrier(p19_b[0], p19_b[1], ev19_b, [c19_b])
    assert _segment_has_cavity_barrier(p19_b[1], p19_b[0], ev19_b, [c19_b])
    assert len(_cluster_witness_points(p19_b, ev19_b(p19_b), 1.0, 2, ev19_b, 0.04, [c19_b], smooth_k=450.0, solid_prim=s19)) == 2

    c19_sh = Nuxel(pid="c19s", pos=np.array([0.0021, 0.0, 0.0]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                   size=np.array([0.0001, 0.02, 0.02]), eps=np.array([0.5, 0.5]), shell=2e-8, sign=-1, level=1, parent_pid="p0")
    p19_sh = np.array([[-0.03, 0.004, 0.0], [0.03, 0.004, 0.0]], dtype=np.float64)
    ev19_sh = lambda q: _eval_part_sdf_v25(s19, [c19_sh], q, 450.0)
    assert _segment_has_cavity_barrier(p19_sh[0], p19_sh[1], ev19_sh, [c19_sh])
    assert _segment_has_cavity_barrier(p19_sh[1], p19_sh[0], ev19_sh, [c19_sh])
    assert len(_cluster_witness_points(p19_sh, ev19_sh(p19_sh), 1.0, 2, ev19_sh, 0.04, [c19_sh], smooth_k=450.0, solid_prim=s19)) == 2

    # 58. Astra R19 NEW-R19-P2-3, P2-4, P2-5, P2-6: exact MVT gradient bound, Stage B 17x17, eval_fn=None dedup, scale-homogeneous buried sphere!
    s19_ndl = Nuxel(pid="sn", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.1, 0.001, 0.001]), eps=np.array([1.0, 1.0]), sign=1)
    q19_ndl = np.array([[0.0006, 0.000004, 0.0]], dtype=np.float64)
    _, g19_ndl, _ = s19_ndl._sdf_local(q19_ndl)
    r19_ndl = float(np.linalg.norm(q19_ndl[0]))
    bnd19_ndl = 1.02 * (1.0 + (float(np.linalg.norm(s19_ndl.size)) ** 2 / r19_ndl) * float(np.linalg.norm(1.0 / s19_ndl.size)))
    assert float(np.linalg.norm(g19_ndl[0])) < bnd19_ndl

    cs19_sb = [
        Nuxel(pid="c1", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.015] * 3), eps=np.array([1.0, 1.0]), sign=-1, level=1, parent_pid="p0"),
        Nuxel(pid="sl", pos=np.array([0.0, -0.018, 0.0]), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.06, 5e-5, 0.06]), eps=np.array([0.15, 0.15]), sign=-1, level=1, parent_pid="p0"),
    ]
    p19_sb = np.array([[u * (16.0 + t), 6.0 + t, 0.0] for u in (-1, 1) for t in np.linspace(0.0, 11.2, 17)] + [[0.0, -20.0, 0.0]], dtype=np.float64) / 1000.0
    ev19_sb = lambda q: _eval_part_sdf_v25(s19, cs19_sb, q, 450.0)
    w19_sb = _cluster_witness_points(p19_sb, ev19_sb(p19_sb), 0.006, 2, ev19_sb, 0.04, cs19_sb, smooth_k=450.0, solid_prim=s19)
    assert len(w19_sb) == 2 and any(w[1] < -0.019 for w in w19_sb), f"P2-4 Stage B 17x17 failed: {w19_sb}"

    assert len(_cluster_witness_points(np.zeros((3, 3)), -np.ones(3), 0.0, 3)) == 1

    for sc_b in (1.0, 0.1, 0.001):
        b_bur = NuxelBody("bur", "rigid", [
            Nuxel(pid="a", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.04 * sc_b] * 3), eps=np.array([1.0, 1.0]), sign=1),
            Nuxel(pid="b", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.032 * sc_b] * 3), eps=np.array([1.0, 1.0]), sign=1),
        ], smooth_min_k=450.0 / sc_b)
        pts_bur = _sample_body_surface_fast(b_bur, 2000, seed=7)
        assert int(np.sum(np.linalg.norm(pts_bur, axis=1) / sc_b < 0.039)) == 0

    # 59. Astra R19 NEW-R19-P2-7, P2-8, P2-9, P2-10: exact non-spherical shell areas, non-invertible bent shell rejection, shell+cav, multi-part 10um shell!
    s19_ns = Nuxel(pid="ns", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.04, 0.04, 0.01]), eps=np.array([1.0, 1.0]), shell=0.016, sign=1)
    pts_ns = sample_body_surface_v25(NuxelBody("nsb", "rigid", [s19_ns]), 20000, seed=7)
    r_ns = np.linalg.norm(pts_ns, axis=1)
    t_ns = pts_ns[:, 2] / r_ns
    rho_ns = ((1.0 - t_ns * t_ns) / (0.04 ** 2) + (t_ns * t_ns) / (0.01 ** 2)) ** (-0.5)
    assert abs(float(np.mean(r_ns > rho_ns)) - 0.704176) < 0.012 and float(np.max(np.abs(s19_ns.sdf(pts_ns)))) < 1e-12

    s19_bsh = Nuxel(pid="bsh", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.04] * 3), eps=np.array([1.0, 1.0]), shell=0.01, bend=np.array([23.5, 0.0]), sign=1)
    with pytest.raises(ValueError):
        sample_body_surface_v25(NuxelBody("bshb", "rigid", [s19_bsh]), 500, seed=7)

    s19_sc = Nuxel(pid="sc", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.04] * 3), eps=np.array([1.0, 1.0]), shell=0.002, sign=1)
    c19_sc = Nuxel(pid="cc", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.005] * 3), eps=np.array([1.0, 1.0]), sign=-1, level=1, parent_pid="sc")
    pts_sc19 = sample_body_surface_v25(NuxelBody("scb", "rigid", [s19_sc, c19_sc]), 2000, seed=7)
    r_sc19 = np.linalg.norm(pts_sc19, axis=1)
    assert 750 <= int(np.sum(r_sc19 < 0.04)) <= 1150 and float(np.max(np.abs(eval_body_sdf_v25(NuxelBody("scb", "rigid", [s19_sc, c19_sc]), pts_sc19)))) <= 5e-6

    a19_mp = Nuxel(pid="a", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.04] * 3), eps=np.array([1.0, 1.0]), shell=1e-5, sign=1)
    b19_mp = Nuxel(pid="b", pos=np.array([0.14, 0.0, 0.0]), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.015] * 3), eps=np.array([1.0, 1.0]), sign=1)
    pts_mp19 = sample_body_surface_v25(NuxelBody("mpb", "rigid", [a19_mp, b19_mp]), 2000, seed=7)
    assert int(np.sum(pts_mp19[:, 0] < 0.08)) >= 1700 and float(np.max(np.abs(eval_body_sdf_v25(NuxelBody("mpb", "rigid", [a19_mp, b19_mp]), pts_mp19)))) <= 5e-6

    # 60. Astra R19 NEW-R19-P2-11 & P2-12: single shell table non-penetration & global cavity single rigid-body lift!
    s19_tbl = Nuxel(pid="st", pos=np.array([0.0, 0.0, 0.04]), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.04] * 3), eps=np.array([1.0, 1.0]), shell=0.002, sign=1)
    _enforce_combined_body_table_non_penetration(NuxelBody("stb", "rigid", [s19_tbl]), 0.0)
    assert s19_tbl.pos[2] - 0.041 >= 0.0 and float(s19_tbl.sdf(np.zeros((1, 3)))[0]) >= 0.0

    a19_g = Nuxel(pid="a", pos=np.array([0.0, 0.0, 0.03]), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.04] * 3), eps=np.array([1.0, 1.0]), sign=1)
    b19_g = Nuxel(pid="b", pos=np.array([0.12, 0.0, 0.03]), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.04] * 3), eps=np.array([1.0, 1.0]), sign=1)
    c19_g = Nuxel(pid="c", pos=np.array([0.0, 0.0, 0.03]), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.01] * 3), eps=np.array([1.0, 1.0]), sign=-1)
    b19_gc = NuxelBody("gcb", "rigid", [a19_g, b19_g, c19_g], smooth_min_k=450.0)
    sdf_before = float(eval_body_sdf_v25(b19_gc, a19_g.pos[None])[0])
    _enforce_combined_body_table_non_penetration(b19_gc, 0.0)
    sdf_after = float(eval_body_sdf_v25(b19_gc, a19_g.pos[None])[0])
    assert abs(a19_g.pos[2] - c19_g.pos[2]) < 1e-12 and abs(sdf_after - sdf_before) < 1e-12 and abs(sdf_after - 0.01) < 1e-6

    # 61. Astra R20 NEW-R20-P2-1, P2-2, P2-3: Stage B 33x33 narrow pinhole, aliased pos array rigid lift, negative/NaN shell rejection!
    s20 = Nuxel(pid="s", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.025] * 3), eps=np.array([1.0, 1.0]), sign=1)
    y20 = np.linspace(-0.012, 0.012, 33)
    h20 = (y20[1] - y20[0]) * 0.11
    cs20 = [
        Nuxel(pid=f"c{i}", pos=np.array([0.0, y20[3] + i * (0.025 + h20), 0.0]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
              size=np.array([0.012, 0.025, 0.05]), eps=np.array([0.1, 0.1]), sign=-1, level=1, parent_pid="s")
        for i in (-1, 1)
    ] + [Nuxel(pid="sep", pos=np.array([0.0, 0.0, 0.009]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
               size=np.array([0.04, 0.04, 0.0005]), eps=np.array([0.1, 0.1]), sign=-1, level=1, parent_pid="s")]
    p20 = np.vstack([np.array([[x, t, 0.0] for x in (-0.02, 0.02) for t in y20]), [-0.015, 0.0, 0.014]])
    ev20 = lambda q: _eval_part_sdf_v25(s20, cs20, q, 1e5)
    w20 = _cluster_witness_points(p20, ev20(p20), 0.00375, 2, ev20, 0.04, cs20, smooth_k=1e5, solid_prim=s20)
    assert len(w20) == 2 and any(w[2] > 0.01 for w in w20), f"R20 P2-1 pinhole failed: {w20}"

    v_shared = np.array([0.0, 0.0, 0.03], dtype=np.float64)
    a20_s = Nuxel(pid="a", pos=v_shared, quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.04] * 3), eps=np.array([1.0, 1.0]), sign=1)
    b20_s = Nuxel(pid="b", pos=np.array([0.12, 0.0, 0.03]), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.04] * 3), eps=np.array([1.0, 1.0]), sign=1)
    c20_s = Nuxel(pid="c", pos=v_shared, quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.01] * 3), eps=np.array([1.0, 1.0]), sign=-1)
    _enforce_combined_body_table_non_penetration(NuxelBody("sh_pos", "rigid", [a20_s, b20_s, c20_s], smooth_min_k=450.0), 0.0)
    assert np.allclose(v_shared, [0.0, 0.0, 0.03]) and abs(a20_s.pos[2] - b20_s.pos[2]) < 1e-12 and abs(a20_s.pos[2] - c20_s.pos[2]) < 1e-12

    for bad_sh in (-0.001, float("nan"), float("inf")):
        p_bsh = Nuxel(pid="bsh", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.04] * 3), eps=np.array([1.0, 1.0]), shell=bad_sh, sign=1)
        with pytest.raises(ValueError):
            sample_body_surface_v25(NuxelBody("bsh_b", "rigid", [p_bsh]), 50)
        with pytest.raises(ValueError):
            _eval_sq_on_cube_uv(p_bsh, np.array([0]), np.zeros(1), np.zeros(1), 1)
        with pytest.raises(ValueError):
            eval_body_sdf_v25(NuxelBody("bsh_b", "rigid", [p_bsh]), np.zeros((1, 3)))

    # 62. Astra R20 NEW-R20-P2-4 & P2-5: 40:1 needle partial shell area & coinciding multi-shell post-projection area!
    s20_n = Nuxel(pid="sn", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.001, 0.001, 0.04]), eps=np.array([1.0, 1.0]), shell=0.02, sign=1)
    p20_n = sample_body_surface_v25(NuxelBody("snb", "rigid", [s20_n]), 20000, seed=7)
    eq20_n = float(np.mean(np.abs(p20_n[:, 2]) / np.linalg.norm(p20_n, axis=1) <= 0.5))
    assert abs(eq20_n - 0.3244887) < 0.015 and float(np.max(np.abs(s20_n.sdf(p20_n)))) < 1e-12

    a20_u = Nuxel(pid="a", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.04] * 3), eps=np.array([1.0, 1.0]), shell=0.0001, sign=1)
    b20_u = Nuxel(pid="b", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.04] * 3), eps=np.array([1.0, 1.0]), shell=0.0001, sign=1)
    o20_u = NuxelBody("msh", "rigid", [a20_u, b20_u], smooth_min_k=200.0)
    p20_u = sample_body_surface_v25(o20_u, 20000, seed=7)
    out20_u = float(np.mean(np.linalg.norm(p20_u, axis=1) > 0.04))
    assert abs(out20_u - 0.5872196) < 0.015 and float(np.max(np.abs(eval_body_sdf_v25(o20_u, p20_u)))) <= 5e-6

    # 63. Astra R20 NEW-R20-P2-6 & P2-7: exact scale invariance & zero buried-sphere leakage (0.038 inside 0.04)!
    med20, pol20 = [], []
    for sc20 in (1.0, 0.1):
        o20_sc = NuxelBody("sc", "rigid", [
            Nuxel(pid="a", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.04 * sc20] * 3), eps=np.array([1.0, 1.0]), sign=1),
            Nuxel(pid="b", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.032 * sc20] * 3), eps=np.array([1.0, 1.0]), sign=1),
        ], smooth_min_k=450.0 / sc20)
        pts20_sc = _sample_body_surface_fast(o20_sc, 5000, seed=7)
        r20_sc = np.linalg.norm(pts20_sc, axis=1)
        med20.append(float(np.median(r20_sc / sc20)))
        pol20.append(float(np.mean(np.abs(pts20_sc[:, 2]) / r20_sc > 0.9)))
    assert abs(med20[0] - med20[1]) < 1e-12 and abs(pol20[0] - pol20[1]) < 1e-12

    o20_b = NuxelBody("bur38", "rigid", [
        Nuxel(pid="a", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.04] * 3), eps=np.array([1.0, 1.0]), sign=1),
        Nuxel(pid="b", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.038] * 3), eps=np.array([1.0, 1.0]), sign=1),
    ], smooth_min_k=450.0)
    pts20_b = _sample_body_surface_fast(o20_b, 5000, seed=7)
    assert int(np.sum(np.linalg.norm(pts20_b, axis=1) < 0.039)) == 0

    # 64. Astra R21 NEW-R21-P2-1 & P2-2: 97x97 rotated diagonal pinhole & 400:1 pancake shell exact Jacobian area (single & carved)!
    y21 = np.linspace(-0.012, 0.012, 97)
    pL21 = np.array([-0.02, y21[3], 0.0])
    pR21 = np.array([0.02, y21[19], 0.0])
    mid21 = 0.5 * (pL21 + pR21)
    ang21 = math.atan2(pR21[1] - pL21[1], pR21[0] - pL21[0])
    q21 = np.array([math.cos(0.5 * ang21), 0.0, 0.0, math.sin(0.5 * ang21)])
    np21 = np.array([-math.sin(ang21), math.cos(ang21), 0.0])
    cs21 = [
        Nuxel(pid=f"w{i}", pos=mid21 + i * (0.025 + 4e-5) * np21, quat=q21,
              size=np.array([0.012, 0.025, 0.05]), eps=np.array([0.1, 0.1]), sign=-1, level=1, parent_pid="s")
        for i in (-1, 1)
    ] + [Nuxel(pid="sep", pos=np.array([0.0, 0.0, 0.009]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
               size=np.array([0.04, 0.04, 0.0005]), eps=np.array([0.1, 0.1]), sign=-1, level=1, parent_pid="s")]
    p21 = np.vstack([np.array([[x, t, 0.0] for x in (-0.02, 0.02) for t in y21]), [-0.015, 0.0, 0.014]])
    ev21 = lambda q: _eval_part_sdf_v25(s20, cs21, q, 1e5)
    w21 = _cluster_witness_points(p21, ev21(p21), 0.00375, 2, ev21, 0.04, cs21, smooth_k=1e5, solid_prim=s20)
    assert len(w21) == 2 and any(w[2] > 0.01 for w in w21), f"R21 P2-1 97x97 diagonal pinhole failed: {w21}"

    s21_pk = Nuxel(pid="pk", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.04, 0.04, 0.0001]), eps=np.array([1.0, 1.0]), shell=0.004, sign=1)
    p21_pk = sample_body_surface_v25(NuxelBody("pkb", "rigid", [s21_pk]), 20000, seed=7)
    assert abs(float(np.mean(np.hypot(p21_pk[:, 0], p21_pk[:, 1]) < 0.028)) - 0.489135) < 0.015 and float(np.max(np.abs(s21_pk.sdf(p21_pk)))) < 1e-12
    c21_far = Nuxel(pid="cf", pos=np.array([0.5, 0.0, 0.0]), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.01] * 3), eps=np.array([1.0, 1.0]), sign=-1, level=1, parent_pid="pk")
    p21_pk_c = sample_body_surface_v25(NuxelBody("pkbc", "rigid", [s21_pk, c21_far]), 20000, seed=7)
    assert abs(float(np.mean(np.hypot(p21_pk_c[:, 0], p21_pk_c[:, 1]) < 0.028)) - 0.489135) < 0.015 and float(np.max(np.abs(s21_pk.sdf(p21_pk_c)))) < 1e-12

    # 65. Astra R21 NEW-R21-P2-3 & P2-4: offset two-shell smooth union exact area & owned cavity smooth-union non-burial!
    a21_o = Nuxel(pid="a", pos=np.array([-0.003, 0.0, 0.0]), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.04] * 3), eps=np.array([1.0, 1.0]), shell=0.0001, sign=1)
    b21_o = Nuxel(pid="b", pos=np.array([0.003, 0.0, 0.0]), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.04] * 3), eps=np.array([1.0, 1.0]), shell=0.0001, sign=1)
    o21_o = NuxelBody("offsh", "rigid", [a21_o, b21_o], smooth_min_k=200.0)
    p21_o = sample_body_surface_v25(o21_o, 20000, seed=7)
    assert abs(float(np.mean(np.abs(p21_o[:, 0]) < 0.005)) - 0.12397) < 0.015
    assert abs(float(np.mean(np.abs(p21_o[:, 0]) >= 0.035)) - 0.13174) < 0.015
    assert float(np.max(np.abs(eval_body_sdf_v25(o21_o, p21_o)))) <= 5e-6

    par21 = Nuxel(pid="par", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.05] * 3), eps=np.array([1.0, 1.0]), sign=1)
    cav21 = Nuxel(pid="cav", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.02] * 3), eps=np.array([1.0, 1.0]), sign=-1, level=1, parent_pid="par")
    q1_21 = Nuxel(pid="q1", pos=np.array([0.0050, 0.0, 0.0]), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.02] * 3), eps=np.array([1.0, 1.0]), sign=1)
    q2_21 = Nuxel(pid="q2", pos=np.array([0.0051, 0.0, 0.0]), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.02] * 3), eps=np.array([1.0, 1.0]), sign=1)
    pts21_c = _sample_body_surface_fast(NuxelBody("ocav", "rigid", [par21, cav21, q1_21, q2_21], smooth_min_k=800.0), 5000, seed=7)
    dq1_21, dq2_21 = q1_21.sdf(pts21_c), q2_21.sdf(pts21_c)
    dm_21 = np.minimum(dq1_21, dq2_21)
    d_q12_21 = dm_21 - np.log(np.exp(-800.0 * (dq1_21 - dm_21)) + np.exp(-800.0 * (dq2_21 - dm_21))) / 800.0
    assert int(np.sum((np.abs(cav21.sdf(pts21_c)) < 1e-4) & (d_q12_21 < -1e-5))) == 0

    # 66. Astra R22/R23 NEW-R22-P2-1, P2-2 & NEW-R23-P2-1: >48-component Tier-2 completeness + strict O(1) streaming slice!
    from nuxel.multipart_fit import _eval_shell_uv_jacobian
    s22_cyl = Nuxel(pid="c22", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.04, 0.04, 0.1]), eps=np.array([0.1, 1.0]), shell=2e-5, sign=1)
    p22_ring = np.array([
        [0.04 * math.cos(t), 0.04 * math.sin(t), z]
        for t in np.arange(48) * math.pi / 24.0
        for z in ([-0.04, 0.04] if t == 0 else [-0.04 if t <= 3 else 0.04])
    ])
    for n22, exp22 in ((48, 47), (49, 48)):
        q22 = p22_ring[:n22]
        w22 = _cluster_witness_points(q22, s22_cyl.sdf(q22), 0.3, n22, s22_cyl.sdf, 0.1, [], smooth_k=200.0, solid_prim=s22_cyl)
        assert len(w22) == exp22, f"R22 P2-1 >48-comp Tier-2 missed valid bridge: n={n22}, got={len(w22)}"
    # Verify strict O(1) 32-element Tier-2 streaming slices across separated components of size 64 & 128
    for n_sl in (64, 128):
        p_sl = np.array([[x, y, 0.0] for x in (-0.02, 0.02) for y in np.linspace(-0.01, 0.01, n_sl)])
        ev_sl = lambda q: 0.005 - np.abs(q[:, 0])
        w_sl = _cluster_witness_points(p_sl, ev_sl(p_sl), 0.2, 2, ev_sl, 0.04, [])
        assert len(w_sl) == 2

    # 67. Astra R22/R23 NEW-R22-P2-3, P2-4 & NEW-R23-P2-2: exact analytical shell Jacobian (ridges + cone apex) & zero-violation!
    p22_sh = Nuxel(pid="sh22", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.04, 0.04, 4e-6]), eps=np.array([2.0, 1.0]), shell=0.004, sign=1)
    j22 = float(_eval_shell_uv_jacobian(p22_sh, np.array([0]), np.array([0.0]), np.array([1e-8]), 1)[0])
    assert abs(j22 - 16.79504108) / 16.79504108 < 1e-7
    p23_cone = Nuxel(pid="cn23", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.001, 0.001, 0.04]), eps=np.array([2.0, 1.0]), shell=0.0002, sign=1)
    j23_c = _eval_shell_uv_jacobian(p23_cone, np.full(3, 4), np.array([0.0, 1e-16, 1e-12]), np.zeros(3), 1)
    assert abs(float(j23_c[0]) - float(j23_c[1])) / float(j23_c[1]) < 1e-12
    p23_ell_cone = Nuxel(pid="ecn23", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.001, 0.002, 0.04]), eps=np.array([2.0, 1.0]), shell=0.0002, sign=1)
    assert np.isnan(_eval_shell_uv_jacobian(p23_ell_cone, np.array([4]), np.array([0.0]), np.array([0.0]), 1)[0])
    pts22_sh = sample_body_surface_v25(NuxelBody("sh22b", "rigid", [p22_sh]), 30000, seed=7)
    fr22_sh = float(np.mean(np.abs(pts22_sh[:, 2]) < 1e-6 * np.hypot(pts22_sh[:, 0], pts22_sh[:, 1])))
    assert abs(fr22_sh - 0.0196334) < 0.004 and float(np.max(np.abs(p22_sh.sdf(pts22_sh)))) < 1e-12
    p22_10k = Nuxel(pid="p10k", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.04, 0.04, 4e-6]), eps=np.array([1.0, 1.0]), shell=0.004, sign=1)
    p22_dis = Nuxel(pid="pdis", pos=np.array([0.15, 0.0, 0.0]), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.01] * 3), eps=np.array([1.0, 1.0]), sign=1)
    b22_10k_m = NuxelBody("p10km", "rigid", [p22_10k, p22_dis], smooth_min_k=800.0)
    pts22_10k_s = sample_body_surface_v25(NuxelBody("p10ks", "rigid", [p22_10k]), 10000, seed=7)
    pts22_10k_m = sample_body_surface_v25(b22_10k_m, 10000, seed=7)
    assert float(np.max(np.abs(p22_10k.sdf(pts22_10k_s)))) < 1e-12
    assert float(np.max(np.abs(eval_body_sdf_v25(b22_10k_m, pts22_10k_m)))) <= 5e-6

    # 68. Astra R22/R23 NEW-R22-P2-5 & NEW-R23-P2-3: offset two-shell smooth union across k & ultra-thin 5-10 um shells!
    for dx22, k22, sh22, ref22 in (
        (0.003, 800.0, 0.0001, 0.41091),
        (0.002, 1000.0, 0.0001, 0.38655),
        (0.001, 1500.0, 0.0001, 0.33582),
        (0.003, 1000.0, 1e-5, 0.43496),
        (0.003, 1000.0, 5e-6, 0.43523),
    ):
        sa22 = Nuxel(pid="sa", pos=np.array([-dx22, 0.0, 0.0]), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.04] * 3), eps=np.array([1.0, 1.0]), shell=sh22, sign=1)
        sb22 = Nuxel(pid="sb", pos=np.array([+dx22, 0.0, 0.0]), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.04] * 3), eps=np.array([1.0, 1.0]), shell=sh22, sign=1)
        b22_two = NuxelBody("two22", "rigid", [sa22, sb22], smooth_min_k=k22)
        pts22_two = sample_body_surface_v25(b22_two, 15000, seed=7)
        fr22_two = float(np.mean(np.abs(pts22_two[:, 0]) < 0.020))
        assert abs(fr22_two - ref22) < 0.015, f"R22/R23 P2-5/3 dx={dx22}, k={k22}, sh={sh22}: got={fr22_two:.4f} vs ref={ref22:.4f}"
        assert float(np.max(np.abs(eval_body_sdf_v25(b22_two, pts22_two)))) <= 5e-6

    # 69. Astra R22/R23 NEW-R22-P2-6 & NEW-R23-P2-4: nested owned, global, triple & multi-group cavities in fast sampler!
    for par_sz22, r1_22, r2_22, k22_n, par_id22 in (
        (0.10, 0.040, 0.037, 200.0, "s"),
        (0.10, 0.040, 0.037, 200.0, None),
        (0.05, 0.020, 0.019, 800.0, "s"),
    ):
        sp22 = Nuxel(pid="s", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([par_sz22] * 3), eps=np.array([1.0, 1.0]), sign=1)
        c1_22 = Nuxel(pid="c1", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([r1_22] * 3), eps=np.array([1.0, 1.0]), sign=-1, level=1, parent_pid=par_id22)
        c2_22 = Nuxel(pid="c2", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([r2_22] * 3), eps=np.array([1.0, 1.0]), sign=-1, level=1, parent_pid=par_id22)
        bn22 = NuxelBody("nest22", "rigid", [sp22, c1_22, c2_22], smooth_min_k=k22_n)
        pn22 = _sample_body_surface_fast(bn22, 5000, seed=7)
        rn22 = np.linalg.norm(pn22, axis=1)
        assert int(np.sum(np.abs(rn22 - r2_22) < 1e-4)) == 0
        assert float(np.max(np.abs(eval_body_sdf_v25(bn22, pn22)))) < 2e-4
        assert int(np.sum(rn22 < 0.7 * par_sz22)) > 100
    # Triple concentric mutually-inflated group + independent distant cavity (owned & global)!
    for par_id23 in ("s", None):
        ps23 = [Nuxel(pid="s", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.1] * 3), eps=np.array([1.0, 1.0]), sign=1)]
        for ci23, rc23 in enumerate((0.030, 0.0299, 0.0298)):
            ps23.append(Nuxel(pid=f"c{ci23}", pos=np.array([-0.035, 0.0, 0.0]), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([rc23] * 3), eps=np.array([1.0, 1.0]), sign=-1, level=1, parent_pid=par_id23))
        ps23.append(Nuxel(pid="d", pos=np.array([0.045, 0.0, 0.0]), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.02] * 3), eps=np.array([1.0, 1.0]), sign=-1, level=1, parent_pid=par_id23))
        b23_mg = NuxelBody("mg23", "rigid", ps23, smooth_min_k=800.0)
        p23_mg = _sample_body_surface_fast(b23_mg, 5000, seed=7)
        assert int(np.sum(np.linalg.norm(p23_mg - np.array([-0.035, 0.0, 0.0]), axis=1) < 0.04)) > 200
        assert float(np.max(np.abs(eval_body_sdf_v25(b23_mg, p23_mg)))) <= 5e-6

    # 70. Astra R23 NEW-R23-P1-1: _min_per_part=1 top-up strictly obeys envelope rebuild & final zero-level-set check!
    p23_pk = Nuxel(pid="pk", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.04, 0.0004, 4e-6]), eps=np.array([0.1, 0.1]), shell=0.0001, sign=1)
    p23_big = Nuxel(pid="big", pos=np.array([0.65, 0.0, 0.0]), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.4] * 3), eps=np.array([1.0, 1.0]), sign=1)
    b23_p1 = NuxelBody("p1_23", "rigid", [p23_pk, p23_big], smooth_min_k=800.0)
    pts23_p1 = sample_body_surface_v25(b23_p1, 2, seed=65, _min_per_part=1)
    assert np.all(np.isfinite(pts23_p1)) and float(np.max(np.abs(eval_body_sdf_v25(b23_p1, pts23_p1)))) <= 1e-8

    # 71. Astra R24 NEW-R24-P2-1 & P2-2: per-target-solid cavity recovery & unique smooth-min cavity wall weighting!
    ps24_mix = [
        Nuxel(pid="A", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.10] * 3), eps=np.array([1.0, 1.0]), sign=1),
        Nuxel(pid="B", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.045] * 3), eps=np.array([1.0, 1.0]), sign=1),
        Nuxel(pid="d", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.060] * 3), eps=np.array([1.0, 1.0]), sign=-1, level=1, parent_pid="A"),
    ] + [
        Nuxel(pid=f"c{i}", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([r] * 3), eps=np.array([1.0, 1.0]), sign=-1, level=1, parent_pid=None)
        for i, r in enumerate((0.030, 0.0299, 0.0298))
    ]
    b24_mix = NuxelBody("mix24", "rigid", ps24_mix, smooth_min_k=800.0)
    p24_mix = _sample_body_surface_fast(b24_mix, 5000, seed=7)
    n24_inner = int(np.sum(np.linalg.norm(p24_mix, axis=1) < 0.038))
    assert 220 <= n24_inner <= 380, f"R24 P2-1/P2-2 expected ~295 (5.89%) inner wall pts, got {n24_inner}"
    assert float(np.max(np.abs(eval_body_sdf_v25(b24_mix, p24_mix)))) <= 5e-6

    for n24_c, ref24_c in ((1, 0.25714), (2, 0.26755), (3, 0.27337)):
        ps24_d = [
            Nuxel(pid="A", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.05] * 3), eps=np.array([1.0, 1.0]), sign=1),
            Nuxel(pid="B", pos=np.array([0.2, 0.0, 0.0]), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.01] * 3), eps=np.array([1.0, 1.0]), sign=1),
        ] + [
            Nuxel(pid=f"c{i}", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.03 - i * 0.0001] * 3), eps=np.array([1.0, 1.0]), sign=-1, level=1, parent_pid="A")
            for i in range(n24_c)
        ]
        b24_d = NuxelBody("dup24", "rigid", ps24_d, smooth_min_k=800.0)
        p24_d = sample_body_surface_v25(b24_d, 20000, seed=7)
        fr24_c = float(np.mean(np.linalg.norm(p24_d, axis=1) < 0.04))
        assert abs(fr24_c - ref24_c) < 0.015, f"R24 P2-2 n={n24_c}: got={fr24_c:.4f} vs ref={ref24_c:.4f}"
        assert float(np.max(np.abs(eval_body_sdf_v25(b24_d, p24_d)))) <= 5e-6

    # 72. Astra R24 NEW-R24-P2-3 & P2-4: near-transition 5 um dual-shell MC dedup & bent circular cone apex limit!
    b24_sh = NuxelBody(
        "sh24",
        "rigid",
        [
            Nuxel(pid="a", pos=np.array([-0.0007, 0.0, 0.0]), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.04] * 3), eps=np.array([1.0, 1.0]), shell=5e-6, sign=1),
            Nuxel(pid="b", pos=np.array([+0.0007, 0.0, 0.0]), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.04] * 3), eps=np.array([1.0, 1.0]), shell=5e-6, sign=1),
        ],
        smooth_min_k=1000.0,
    )
    p24_sh = sample_body_surface_v25(b24_sh, 20000, seed=7)
    assert abs(float(np.mean(np.abs(p24_sh[:, 0]) < 0.020)) - 0.496745) < 0.015
    assert float(np.max(np.abs(eval_body_sdf_v25(b24_sh, p24_sh)))) <= 5e-6

    p24_bc = Nuxel(pid="bc24", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.001, 0.001, 0.04]), eps=np.array([2.0, 1.0]), bend=np.array([10.0, 0.3]), shell=0.0002, sign=1)
    j24_bc = _eval_shell_uv_jacobian(p24_bc, np.full(4, 4), np.array([0.0, 1e-16, 0.0, 1e-16]), np.array([0.0, 0.0, 1e-16, 1e-16]), 1)
    assert np.all(np.isfinite(j24_bc)) and float(np.max(np.abs(j24_bc - j24_bc[1]))) / float(j24_bc[1]) < 1e-12

    # 73. Astra R25 NEW-R25-P2-1 & P2-2: fast sampler multi-cavity delegation (mixed global+owned on A/B & coinciding duplicate cavities)!
    b25_ab = NuxelBody("ab25", "rigid", [
        Nuxel(pid="A", pos=np.array([-0.04, 0.0, 0.0]), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.035] * 3), eps=np.array([1.0, 1.0]), sign=1),
        Nuxel(pid="B", pos=np.array([+0.04, 0.0, 0.0]), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.035] * 3), eps=np.array([1.0, 1.0]), sign=1),
        Nuxel(pid="g", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.0300] * 3), eps=np.array([1.0, 1.0]), sign=-1, level=1, parent_pid=None),
        Nuxel(pid="c1", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.0299] * 3), eps=np.array([1.0, 1.0]), sign=-1, level=1, parent_pid="B"),
        Nuxel(pid="c2", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.0298] * 3), eps=np.array([1.0, 1.0]), sign=-1, level=1, parent_pid="B"),
    ], smooth_min_k=800.0)
    p25_ab = _sample_body_surface_fast(b25_ab, 10000, seed=7)
    n25_b_in = int(np.sum(np.linalg.norm(p25_ab - np.array([0.04, 0.0, 0.0]), axis=1) < 0.032))
    assert 500 <= n25_b_in <= 1000 and float(np.max(np.abs(eval_body_sdf_v25(b25_ab, p25_ab)))) <= 5e-6

    b25_dup = NuxelBody("dup25", "rigid", [
        Nuxel(pid="A", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.05] * 3), eps=np.array([1.0, 1.0]), sign=1),
        Nuxel(pid="c1", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.03] * 3), eps=np.array([1.0, 1.0]), sign=-1, level=1, parent_pid="A"),
        Nuxel(pid="c2", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.03] * 3), eps=np.array([1.0, 1.0]), sign=-1, level=1, parent_pid="A"),
    ], smooth_min_k=800.0)
    p25_dup = _sample_body_surface_fast(b25_dup, 20000, seed=7)
    fr25_dup = float(np.mean(np.linalg.norm(p25_dup, axis=1) < 0.04))
    assert abs(fr25_dup - 0.275937) < 0.015 and float(np.max(np.abs(eval_body_sdf_v25(b25_dup, p25_dup)))) <= 5e-6

    # 74. Astra R25 NEW-R25-P2-3 & P2-4: shrinking global cavity exact post-projection area & taper-compensated cone apex!
    b25_shk = NuxelBody("shk25", "rigid", [
        Nuxel(pid="A", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.05] * 3), eps=np.array([1.0, 1.0]), sign=1),
        Nuxel(pid="B", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.045] * 3), eps=np.array([1.0, 1.0]), sign=1),
        Nuxel(pid="c", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.03] * 3), eps=np.array([1.0, 1.0]), sign=-1, level=1, parent_pid=None),
    ], smooth_min_k=200.0)
    for fn25_s in (sample_body_surface_v25, _sample_body_surface_fast):
        p25_shk = fn25_s(b25_shk, 20000, seed=7)
        fr25_shk = float(np.mean(np.linalg.norm(p25_shk, axis=1) < 0.04))
        assert abs(fr25_shk - 0.209347) < 0.015 and float(np.max(np.abs(eval_body_sdf_v25(b25_shk, p25_shk)))) <= 5e-6

    p25_tc = Nuxel(
        pid="tc25", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]),
        size=np.array([0.001, 0.0015, 0.04]), eps=np.array([2.0, 1.0]),
        taper=np.array([0.5, 0.0]), bend=np.array([10.0, 0.3]), shell=0.0002, sign=1,
    )
    j25_tc = _eval_shell_uv_jacobian(p25_tc, np.full(4, 4), np.array([0.0, 1e-16, 0.0, 1e-16]), np.array([0.0, 0.0, 1e-16, 1e-16]), 1)
    assert np.all(np.isfinite(j25_tc)) and abs(float(j25_tc[0]) - 0.06420532233670527) < 1e-12
    assert float(np.max(np.abs(j25_tc - j25_tc[0]))) / float(j25_tc[0]) < 1e-12
    # Opposite apex (face=5, z_norm=-1 -> eff_a=0.0005 != eff_b=0.0015) MUST still return NaN!
    assert np.isnan(_eval_shell_uv_jacobian(p25_tc, np.array([5]), np.array([0.0]), np.array([0.0]), 1)[0])

    # 75. Astra R26 NEW-R26-P2-1, P2-2, P2-3: extreme low-k cavity expansion (>80% wall), thin-gap uncarved solid, and tiny-taper is_deformed consistency!
    for k26 in (40.0, 37.0, 36.6):
        b26_lk = NuxelBody("lk26", "rigid", [
            Nuxel(pid="A", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.050] * 3), eps=np.array([1.0, 1.0]), sign=1),
            Nuxel(pid="B", pos=np.array([1.0, 0.0, 0.0]), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.015] * 3), eps=np.array([1.0, 1.0]), sign=1),
            Nuxel(pid="c1", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.030] * 3), eps=np.array([1.0, 1.0]), sign=-1, level=1, parent_pid="A"),
            Nuxel(pid="c2", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.030] * 3), eps=np.array([1.0, 1.0]), sign=-1, level=1, parent_pid="A"),
        ], smooth_min_k=k26)
        r_mid26 = 0.5 * (0.050 + 0.030 + math.log(2.0) / k26)
        lo_i, hi_i = 0.030, r_mid26
        for _ in range(50):
            m_i = 0.5 * (lo_i + hi_i)
            if float(eval_body_sdf_v25(b26_lk, np.array([[m_i, 0.0, 0.0]]))[0]) > 0.0:
                lo_i = m_i
            else:
                hi_i = m_i
        ri26 = 0.5 * (lo_i + hi_i)
        lo_o, hi_o = r_mid26, 0.055
        for _ in range(50):
            m_o = 0.5 * (lo_o + hi_o)
            if float(eval_body_sdf_v25(b26_lk, np.array([[m_o, 0.0, 0.0]]))[0]) < 0.0:
                lo_o = m_o
            else:
                hi_o = m_o
        ro26 = 0.5 * (lo_o + hi_o)
        ref26_a = (ri26 * ri26) / (ri26 * ri26 + ro26 * ro26)
        for fn26_s in (sample_body_surface_v25, _sample_body_surface_fast):
            p26_lk = fn26_s(b26_lk, 20000, seed=7)
            in_a26 = p26_lk[:, 0] < 0.5
            r_a26 = np.linalg.norm(p26_lk[in_a26], axis=1)
            fr26_in = float(np.mean(r_a26 < r_mid26))
            assert abs(fr26_in - ref26_a) < 0.015, f"R26 P2-1 k={k26}: got {fr26_in:.4f} vs {ref26_a:.4f}"
            assert float(np.max(np.abs(eval_body_sdf_v25(b26_lk, p26_lk)))) <= 5e-6

    b26_gap = NuxelBody("gap26", "rigid", [
        Nuxel(pid="A", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.100] * 3), eps=np.array([1.0, 1.0]), sign=1),
        Nuxel(pid="B", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.02825] * 3), eps=np.array([1.0, 1.0]), sign=1),
        Nuxel(pid="c", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.030] * 3), eps=np.array([1.0, 1.0]), sign=-1, level=1, parent_pid="A"),
    ], smooth_min_k=800.0)
    for fn26_g in (sample_body_surface_v25, _sample_body_surface_fast):
        p26_g = fn26_g(b26_gap, 20000, seed=7)
        r26_g = np.linalg.norm(p26_g, axis=1)
        n_b26 = int(np.sum(r26_g < 0.029125))
        assert 1200 <= n_b26 <= 1680, f"R26 P2-2 thin-gap B pts: got {n_b26} (expected ~1436)"
        assert float(np.max(np.abs(eval_body_sdf_v25(b26_gap, p26_g)))) <= 5e-6

    p26_tt1 = Nuxel(pid="tt1", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.001, 0.001, 0.04]), eps=np.array([2.0, 1.0]), taper=np.array([5e-7, 0.0]), shell=0.0002, sign=1)
    j26_1 = _eval_shell_uv_jacobian(p26_tt1, np.full(3, 4), np.array([0.0, 1e-16, 0.0]), np.array([0.0, 0.0, 1e-16]), 1)
    assert np.all(np.isfinite(j26_1)) and abs(float(j26_1[0]) - float(j26_1[1])) / float(j26_1[1]) < 1e-12
    p26_tt2 = Nuxel(pid="tt2", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.001, 0.0010000005, 0.04]), eps=np.array([2.0, 1.0]), taper=np.array([5e-7, 0.0]), shell=0.0002, sign=1)
    assert np.isnan(_eval_shell_uv_jacobian(p26_tt2, np.array([4]), np.array([0.0]), np.array([0.0]), 1)[0])
    # When bend > 1e-6 activates is_deformed(), taper 5e-7 IS applied -> a*sx == b*sy becomes unique!
    p26_tt3 = Nuxel(pid="tt3", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.001, 0.0010000005, 0.04]), eps=np.array([2.0, 1.0]), taper=np.array([5e-7, 0.0]), bend=np.array([10.0, 0.3]), shell=0.0002, sign=1)
    j26_3 = _eval_shell_uv_jacobian(p26_tt3, np.full(3, 4), np.array([0.0, 1e-16, 0.0]), np.array([0.0, 0.0, 1e-16]), 1)
    assert np.all(np.isfinite(j26_3)) and abs(float(j26_3[0]) - float(j26_3[1])) / float(j26_3[1]) < 1e-12

    # 76. Astra R27 NEW-R27-P2-1, P2-2, P2-3: near-extinction thin outer wall (k=36.49), uncarved thin plates signed-normal gap, & closed-gap zero phantom!
    b27_ext = NuxelBody("ext27", "rigid", [
        Nuxel(pid="A", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.050] * 3), eps=np.array([1.0, 1.0]), sign=1),
        Nuxel(pid="B", pos=np.array([1.0, 0.0, 0.0]), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.015] * 3), eps=np.array([1.0, 1.0]), sign=1),
        Nuxel(pid="c1", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.030] * 3), eps=np.array([1.0, 1.0]), sign=-1, level=1, parent_pid="A"),
        Nuxel(pid="c2", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.030] * 3), eps=np.array([1.0, 1.0]), sign=-1, level=1, parent_pid="A"),
    ], smooth_min_k=36.49)
    for fn27_e in (sample_body_surface_v25, _sample_body_surface_fast):
        p27_e = fn27_e(b27_ext, 20000, seed=7)
        in_a27 = p27_e[:, 0] < 0.5
        ra27 = np.linalg.norm(p27_e[in_a27], axis=1)
        fr27_in = float(np.mean(ra27 < 0.049498))
        assert abs(fr27_in - 0.498650) < 0.015 and int(np.sum(ra27 >= 0.049498)) > 8000
        assert float(np.max(np.abs(eval_body_sdf_v25(b27_ext, p27_e)))) <= 5e-6

    b27_pl = NuxelBody("pl27", "rigid", [
        Nuxel(pid="A", pos=np.array([-0.0011, 0.0, 0.0]), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.001, 0.05, 0.05]), eps=np.array([0.1, 0.1]), sign=1),
        Nuxel(pid="B", pos=np.array([+0.0011, 0.0, 0.0]), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.001, 0.05, 0.05]), eps=np.array([0.1, 0.1]), sign=1),
    ], smooth_min_k=8000.0)
    for fn27_p in (sample_body_surface_v25, _sample_body_surface_fast):
        p27_p = fn27_p(b27_pl, 20000, seed=7)
        mid27 = (np.abs(p27_p[:, 1]) < 0.035) & (np.abs(p27_p[:, 2]) < 0.035)
        n27_in = int(np.sum(mid27 & (np.abs(p27_p[:, 0]) < 0.0011)))
        n27_out = int(np.sum(mid27 & (np.abs(p27_p[:, 0]) >= 0.0011)))
        assert 4000 <= n27_in <= 5400 and abs(n27_in - n27_out) / max(n27_in + n27_out, 1) < 0.08
        assert float(np.max(np.abs(eval_body_sdf_v25(b27_pl, p27_p)))) <= 5e-6

    b27_cl = NuxelBody("cl27", "rigid", [
        Nuxel(pid="A", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.100] * 3), eps=np.array([1.0, 1.0]), sign=1),
        Nuxel(pid="B", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.028268] * 3), eps=np.array([1.0, 1.0]), sign=1),
        Nuxel(pid="c", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.030] * 3), eps=np.array([1.0, 1.0]), sign=-1, level=1, parent_pid="A"),
    ], smooth_min_k=800.0)
    for fn27_c in (sample_body_surface_v25, _sample_body_surface_fast):
        p27_c = fn27_c(b27_cl, 20000, seed=7)
        assert int(np.sum(np.linalg.norm(p27_c, axis=1) < 0.06)) == 0
        assert float(np.max(np.abs(eval_body_sdf_v25(b27_cl, p27_c)))) <= 5e-6

    # 77. Astra R28 NEW-R28-P2-1 & P2-2: eccentric closed-gap zero phantom points AND ultra-narrow +2 nm open gaps at k=80000 & k=200!
    b28_ecc = NuxelBody("ecc28", "rigid", [
        Nuxel(pid="A", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.100] * 3), eps=np.array([1.0, 1.0]), sign=1),
        Nuxel(pid="B", pos=np.array([5e-6, 0.0, 0.0]), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.028268] * 3), eps=np.array([1.0, 1.0]), sign=1),
        Nuxel(pid="c", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.030] * 3), eps=np.array([1.0, 1.0]), sign=-1, level=1, parent_pid="A"),
    ], smooth_min_k=800.0)
    for fn28_e in (sample_body_surface_v25, _sample_body_surface_fast):
        p28_e = fn28_e(b28_ecc, 20000, seed=7)
        int28 = np.linalg.norm(p28_e, axis=1) < 0.06
        if np.any(int28):
            pi28 = p28_e[int28]
            u28 = pi28 / np.linalg.norm(pi28, axis=1, keepdims=True)
            c_sum28 = 0.030 + 0.028268
            r_star28 = (c_sum28 * c_sum28 - 25e-12) / (2.0 * (c_sum28 - 5e-6 * u28[:, 0]))
            f_peak28 = eval_body_sdf_v25(b28_ecc, u28 * r_star28[:, None])
            assert int(np.sum(f_peak28 <= 0.0)) == 0, f"R28 P2-1 leaked {int(np.sum(f_peak28 <= 0.0))} closed-region phantom pts!"
        assert float(np.max(np.abs(eval_body_sdf_v25(b28_ecc, p28_e)))) <= 5e-6

    for k28, rb28, exp28 in ((80000.0, 0.029982667320486, 3049.4), (80000.0, 0.029982670920486, 3049.4), (200.0, 0.0230685241944, 2468.6)):
        b28_o = NuxelBody("open28", "rigid", [
            Nuxel(pid="A", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.100] * 3), eps=np.array([1.0, 1.0]), sign=1),
            Nuxel(pid="B", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([rb28] * 3), eps=np.array([1.0, 1.0]), sign=1),
            Nuxel(pid="c", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.030] * 3), eps=np.array([1.0, 1.0]), sign=-1, level=1, parent_pid="A"),
        ], smooth_min_k=k28)
        for fn28_o in (sample_body_surface_v25, _sample_body_surface_fast):
            p28_o = fn28_o(b28_o, 20000, seed=7)
            n28_int = int(np.sum(np.linalg.norm(p28_o, axis=1) < 0.06))
            assert abs(n28_int - exp28) / 20000.0 < 0.015, f"R28 P2-2 k={k28}: got {n28_int} vs exp {exp28:.1f}"
            assert float(np.max(np.abs(eval_body_sdf_v25(b28_o, p28_o)))) <= 5e-6

    # 78. Astra R29 NEW-R29-P2-1: critical closed tangent gap (-2.23e-18 m) MUST emit 0 float64-rounding ghost points!
    b29_tan = NuxelBody("tan29", "rigid", [
        Nuxel(pid="A", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.100] * 3), eps=np.array([1.0, 1.0]), sign=1),
        Nuxel(pid="B", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.029982671320486005] * 3), eps=np.array([1.0, 1.0]), sign=1),
        Nuxel(pid="c", pos=np.zeros(3), quat=np.array([1.0, 0.0, 0.0, 0.0]), size=np.array([0.030] * 3), eps=np.array([1.0, 1.0]), sign=-1, level=1, parent_pid="A"),
    ], smooth_min_k=80000.0)
    for sd29 in (7, 42, 123):
        for fn29 in (sample_body_surface_v25, _sample_body_surface_fast):
            p29 = fn29(b29_tan, 20000, seed=sd29)
            assert int(np.sum(np.linalg.norm(p29, axis=1) < 0.06)) == 0
            assert float(np.max(np.abs(eval_body_sdf_v25(b29_tan, p29)))) <= 5e-6

    # Canonical IEEE-754 byte SHA-256 distinguishes +0.0 vs -0.0!
    b_pos0 = NuxelBody("z", "rigid", [Nuxel(pid="p0", pos=np.array([0.0, 0.0, 0.04]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                                            size=np.array([0.04, 0.04, 0.04]), eps=np.array([0.15, 0.15]), sign=1)])
    b_neg0 = NuxelBody("z", "rigid", [Nuxel(pid="p0", pos=np.array([-0.0, 0.0, 0.04]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                                            size=np.array([0.04, 0.04, 0.04]), eps=np.array([0.15, 0.15]), sign=1)])
    assert _body_canonical_geom_sha256(b_pos0) != _body_canonical_geom_sha256(b_neg0)


def test_unified_twin_select_fallback_equals_surface_thin():
    """When NO candidate passes twin verification, TwinSelect MUST fall back identically to pool[0]."""
    wide_cube = NuxelBody(
        "wide_unliftable",
        "rigid",
        [Nuxel(pid="p0", pos=np.array([0.0, 0.0, 0.05]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
               size=np.array([0.065, 0.065, 0.05]), eps=np.array([0.15, 0.15]), sign=1)],
    )
    g_surf, pool = extract_nuxel_hybrid_grasp_pool(wide_cube, table_z=0.0, seed=10)
    chosen, _, verified, idx = select_twin_verified_grasp(wide_cube, pool, max_eval=4, mass_est=CAUSAL_PRIOR_MASS_KG)
    assert verified is False and idx == 0
    assert np.allclose(chosen["grasp_pos"], g_surf["grasp_pos"], atol=1e-12)
    assert np.allclose(chosen["close_dir_xy"], g_surf["close_dir_xy"], atol=1e-12)


def test_exact_dp_wilcoxon_matches_bruteforce_and_scipy_exact():
    """Integer-DP Wilcoxon signed-rank test MUST match exact 2^N enumeration (with & without ties) and SciPy exact."""
    # Strictly untied sample (all 10 absolute differences distinct!)
    a1 = [10.0, 20.0, 35.0, 12.0, 41.0, 55.0, 18.0, 27.0, 9.5, 31.0]
    b1 = [5.0, 22.0, 20.0, 11.0, 25.0, 41.0, 19.5, 10.0, 4.0, 20.0]
    p_dp = _wilcoxon_exact_dp(a1, b1)
    p_sp = float(wilcoxon(np.asarray(a1) - np.asarray(b1), alternative="two-sided", method="exact").pvalue)
    assert math.isclose(p_dp, p_sp, rel_tol=1e-12, abs_tol=1e-12)

    # Tied sample vs explicit 2^N brute force
    diff = np.array([2.0, -2.0, 5.0, 5.0, 5.0, -1.0, 8.0, 8.0, -3.0], dtype=np.float64)
    p_dp_t = _wilcoxon_exact_dp(diff.tolist(), [0.0] * len(diff))
    ranks = rankdata(np.abs(diff), method="average")
    w_obs = min(float(np.sum(ranks[diff > 0])), float(np.sum(ranks[diff < 0])))
    n = len(diff)
    cnt = 0
    for mask in range(1 << n):
        s = sum(ranks[i] for i in range(n) if (mask >> i) & 1)
        if s <= w_obs + 1e-9:
            cnt += 1
    p_bf = min(1.0, 2.0 * cnt / (1 << n))
    assert math.isclose(p_dp_t, p_bf, rel_tol=1e-12, abs_tol=1e-12)


def test_v25_gt_coacd_manifest_and_all_96_stls_sha256():
    """Verify multi-part GT CoACD cache manifest AND every single one of the 96 STL SHA-256 digests on disk."""
    gt_dir = ROOT / "results_v25_multipart" / "gt_coacd_cache"
    man_p = gt_dir / "manifest.json"
    if not man_p.exists():
        pytest.skip("v2.5 GT CoACD cache manifest not generated yet")
    man = json.loads(man_p.read_text())
    expected_objs = {"025_mug", "019_pitcher_base", "027_skillet", "035_power_drill", "048_hammer", "033_spatula"}
    assert expected_objs.issubset(set(man.keys()))
    total_stls = 0
    for obj in expected_objs:
        entry = man[obj]
        assert entry["rebuilt_from_scratch"] is True
        assert entry["settled_ok"] is True
        assert len(entry["hull_files"]) == len(entry["hull_sha256"]) >= 4
        for fn in entry["hull_files"]:
            fp = gt_dir / obj / fn
            assert fp.exists(), f"Missing STL: {fp}"
            got = hashlib.sha256(fp.read_bytes()).hexdigest()
            assert got == entry["hull_sha256"][fn], f"SHA-256 mismatch for {fp}"
            total_stls += 1
    assert total_stls == 96
