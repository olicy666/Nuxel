"""Nuxel v0.6 Tier B Core: N=100 Stratified Zero-Leakage Bench 4-v2 Tasks,
Unified KnownInfoManifest Serializers, Real MuJoCo 4.1.0 Probe/Execution Engine,
Three-Layer Phase 0 Oracles, and Strict 2x2 Closed-Loop State Machine."""

from __future__ import annotations

import ast
import copy
import json
import math
import re
import types
import xml.etree.ElementTree as ET
from typing import Any

import numpy as np
import yaml

from .bridges.llm_loop import parse_llm_json, parse_strict_llm_json
from .bridges.mujoco_bridge import MuJoCoVerifier, compile_to_mujoco_xml
from .dynamics import HierarchicalBayesianCalibrator, SafeActiveProber
from .field import PhysicsField
from .interactions import JointEdge
from .primitives import (
    ComplianceMode,
    GaussianParam,
    MaterialBelief,
    Nuxel,
    NuxelBody,
    quat_normalize,
    quat_to_rotmat,
)
from .v06_stats import sha256_text, stable_seed
from .world import NuxelWorld


# ==============================================================================
# Helpers & Half-Angle Quaternion
# ==============================================================================

def quat_from_axis_angle_deg(axis, deg: float) -> np.ndarray:
    """Exact half-angle unit quaternion [w, x, y, z] for rotation by `deg` degrees."""
    ax = np.asarray(axis, dtype=float)
    ax = ax / max(np.linalg.norm(ax), 1e-12)
    half = 0.5 * math.radians(float(deg))
    return quat_normalize([math.cos(half), *(ax * math.sin(half))])


def quat_to_rpy_rad(q: np.ndarray) -> tuple[float, float, float]:
    R = quat_to_rotmat(q)
    pitch = math.asin(float(np.clip(-R[2, 0], -1.0, 1.0)))
    if abs(math.cos(pitch)) > 1e-6:
        roll = math.atan2(float(R[2, 1]), float(R[2, 2]))
        yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
    else:
        roll = math.atan2(float(-R[1, 2]), float(R[1, 1]))
        yaw = 0.0
    return (roll, pitch, yaw)


def _belief(m, mu, k, y, mass_std=0.0, friction_std=0.0, stiffness_std=0.0, yield_std=0.0) -> MaterialBelief:
    return MaterialBelief(
        mass_kg=GaussianParam(m, mass_std),
        friction=GaussianParam(mu, friction_std),
        stiffness_npm=GaussianParam(k, stiffness_std),
        damping_ratio=GaussianParam(0.6, 0.05),
        yield_force_n=GaussianParam(y, yield_std),
    )


def _body(bid, regime, pos, size, eps, belief, quat=(1, 0, 0, 0)) -> NuxelBody:
    modes = (
        [ComplianceMode("radial", GaussianParam(1.0 / max(belief.stiffness_npm.mean, 1.0), 0.0004))]
        if regime == "elastoplastic"
        else []
    )
    return NuxelBody(bid, regime, [Nuxel(f"{bid}_p", pos, quat, size, eps, belief=belief, compliance_modes=modes)])


# ==============================================================================
# Unified KnownInfoManifest & Equal-Info Serializers (P0-6)
# ==============================================================================

def build_known_manifest(world: NuxelWorld) -> dict[str, Any]:
    """Extract STRICTLY public observable state (ZERO hidden truth, ZERO diagnostics leak)."""
    tbl = world.get_body("table")
    tp_tbl = tbl.nuxels[0]
    tgt = world.get_body("target")
    tp = tgt.nuxels[0]
    b = tp.belief
    joint_info = None
    for edge in world.interactions:
        if isinstance(edge, JointEdge):
            joint_info = {
                "id": edge.eid,
                "type": edge.joint_type,
                "axis": [round(float(x), 4) for x in edge.axis],
                "limits_m": [round(float(edge.limits[0]), 4), round(float(edge.limits[1]), 4)],
                "damping": round(float(edge.damping_belief.mean), 4),
                "static_friction_n": round(float(edge.static_friction_belief.mean), 4),
            }
            break
    table_top_z = float(tp_tbl.pos[2] + tp_tbl.size[2])
    return {
        "units": {"length": "m", "mass": "kg", "force": "N", "gravity": "m/s^2", "quat": "wxyz"},
        "gravity_mps2": [round(float(x), 4) for x in world.field.gravity_mps2],
        "table": {
            "id": tbl.id,
            "pos_m": [round(float(x), 4) for x in tp_tbl.pos],
            "half_size_m": [round(float(x), 4) for x in tp_tbl.size],
            "top_z_m": round(table_top_z, 4),
        },
        "target": {
            "id": tgt.id,
            "pid": tp.pid,
            "regime": tgt.regime,
            "shape": "cylinder" if tp.eps[1] > 0.7 else "box",
            "pos_m": [round(float(x), 4) for x in tp.pos],
            "quat_wxyz": [round(float(x), 4) for x in tp.quat],
            "half_size_m": [round(float(x), 4) for x in tp.size],
            "eps": [round(float(x), 4) for x in tp.eps],
            "mass_kg_prior": [round(float(b.mass_kg.mean), 4), round(float(b.mass_kg.std), 4)],
            "friction_prior": [round(float(b.friction.mean), 4), round(float(b.friction.std), 4)],
            "stiffness_npm_prior": [round(float(b.stiffness_npm.mean), 2), round(float(b.stiffness_npm.std), 2)],
            "yield_force_n_prior": [round(float(b.yield_force_n.mean), 4), round(float(b.yield_force_n.std), 4)],
        },
        "joint": joint_info,
    }


# Strictly explicit per-condition factorial configuration (shared source of truth across Phase 0 & GPU runner)
BENCH4_CONDITION_SPECS: dict[str, dict[str, Any]] = {
    "PointCloud_Summary": {
        "group": "geometry_only_control", "rep": "pointcloud", "max_rounds": 1,
        "enable_calibration": False, "enable_cbf": False, "enable_probe_recommendation": False,
        "enable_dynamic_representation": False, "feedback_mode": "none",
    },
    "3DGS_Summary": {
        "group": "geometry_only_control", "rep": "3dgs", "max_rounds": 1,
        "enable_calibration": False, "enable_cbf": False, "enable_probe_recommendation": False,
        "enable_dynamic_representation": False, "feedback_mode": "none",
    },
    "Static_URDF": {
        "group": "equal_info_open_loop", "rep": "urdf", "max_rounds": 1,
        "enable_calibration": False, "enable_cbf": False, "enable_probe_recommendation": False,
        "enable_dynamic_representation": False, "feedback_mode": "none",
    },
    "Blender_Code": {
        "group": "equal_info_open_loop", "rep": "blender", "max_rounds": 1,
        "enable_calibration": False, "enable_cbf": False, "enable_probe_recommendation": False,
        "enable_dynamic_representation": False, "feedback_mode": "none",
    },
    "Nuxel_OpenLoop": {
        "group": "equal_info_open_loop", "rep": "nuxir", "max_rounds": 1,
        "enable_calibration": False, "enable_cbf": False, "enable_probe_recommendation": False,
        "enable_dynamic_representation": False, "feedback_mode": "none",
    },
    "Blender_Code_ClosedLoop_Raw": {
        "group": "closed_loop_2x2", "rep": "blender", "max_rounds": 4,
        "enable_calibration": False, "enable_cbf": False, "enable_probe_recommendation": False,
        "enable_dynamic_representation": False, "feedback_mode": "raw",
    },
    "Nuxel_ClosedLoop_Raw": {
        "group": "closed_loop_2x2", "rep": "nuxir", "max_rounds": 4,
        "enable_calibration": False, "enable_cbf": False, "enable_probe_recommendation": False,
        "enable_dynamic_representation": False, "feedback_mode": "raw",
    },
    "Blender_Code_ClosedLoop_Full": {
        "group": "closed_loop_2x2", "rep": "blender", "max_rounds": 4,
        "enable_calibration": True, "enable_cbf": True, "enable_probe_recommendation": True,
        "enable_dynamic_representation": True, "feedback_mode": "calibrated",
    },
    "Nuxel_ClosedLoop_Full": {
        "group": "closed_loop_2x2", "rep": "nuxir", "max_rounds": 4,
        "enable_calibration": True, "enable_cbf": True, "enable_probe_recommendation": True,
        "enable_dynamic_representation": True, "feedback_mode": "calibrated",
    },
}


def manifest_to_nuxir(m: dict[str, Any], probe_rec: dict | None = None) -> str:
    """Strict valid YAML NuxIR built SOLELY from KnownInfoManifest (parseable by yaml.safe_load, closes P0-B!)."""
    t = m["target"]
    tb = m["table"]
    doc: dict[str, Any] = {
        "units": dict(m["units"]),
        "field": {"gravity_mps2": list(m["gravity_mps2"])},
        "bodies": [
            {
                "id": tb["id"],
                "regime": "fixed",
                "pos_m": list(tb["pos_m"]),
                "half_size_m": list(tb["half_size_m"]),
                "top_z_m": tb["top_z_m"],
            },
            {
                "id": t["id"],
                "pid": t["pid"],
                "regime": t["regime"],
                "shape": t["shape"],
                "pos_m": list(t["pos_m"]),
                "quat_wxyz": list(t["quat_wxyz"]),
                "half_size_m": list(t["half_size_m"]),
                "eps": list(t["eps"]),
                "belief_mean_std": {
                    "mass_kg": list(t["mass_kg_prior"]),
                    "friction": list(t["friction_prior"]),
                    "stiffness_npm": list(t["stiffness_npm_prior"]),
                    "yield_force_n": list(t["yield_force_n_prior"]),
                },
            },
        ],
    }
    if m["joint"] is not None:
        doc["joint"] = dict(m["joint"])
    if probe_rec is not None:
        doc["cbf_safe_probe_recommendation"] = dict(probe_rec)
    return yaml.safe_dump(doc, sort_keys=False, default_flow_style=None, width=140).strip()


def manifest_to_urdf(m: dict[str, Any]) -> str:
    """Valid single-root Static URDF XML with complete <inertial> and structured <nuxel_meta> (closes P0-B!)."""
    t = m["target"]
    tb = m["table"]
    roll, pitch, yaw = quat_to_rpy_rad(np.asarray(t["quat_wxyz"], dtype=float))
    hx, hy, hz = [float(x) for x in t["half_size_m"]]
    sx, sy, sz = [round(2.0 * x, 4) for x in t["half_size_m"]]
    tsx, tsy, tsz = [round(2.0 * x, 4) for x in tb["half_size_m"]]
    mass = max(float(t["mass_kg_prior"][0]), 1e-4)
    if t["shape"] == "cylinder":
        geom_xml = f'<cylinder radius="{t["half_size_m"][0]}" length="{sz}"/>'
        r, h = hx, 2.0 * hz
        ixx = iyy = round(mass * (3.0 * r * r + h * h) / 12.0, 6)
        izz = round(0.5 * mass * r * r, 6)
    else:
        geom_xml = f'<box size="{sx} {sy} {sz}"/>'
        lx, ly, lz = 2.0 * hx, 2.0 * hy, 2.0 * hz
        ixx = round(mass * (ly * ly + lz * lz) / 12.0, 6)
        iyy = round(mass * (lx * lx + lz * lz) / 12.0, 6)
        izz = round(mass * (lx * lx + ly * ly) / 12.0, 6)
    table_mass = 10.0
    tlx, tly, tlz = 2.0 * float(tb["half_size_m"][0]), 2.0 * float(tb["half_size_m"][1]), 2.0 * float(tb["half_size_m"][2])
    tixx = round(table_mass * (tly * tly + tlz * tlz) / 12.0, 6)
    tiyy = round(table_mass * (tlx * tlx + tlz * tlz) / 12.0, 6)
    tizz = round(table_mass * (tlx * tlx + tly * tly) / 12.0, 6)

    if m["joint"] is not None:
        j = m["joint"]
        j_xml = (
            f'  <joint name="{j["id"]}" type="{j["type"]}">\n'
            f'    <parent link="table"/><child link="{t["id"]}"/>\n'
            f'    <axis xyz="{j["axis"][0]} {j["axis"][1]} {j["axis"][2]}"/>\n'
            f'    <limit lower="{j["limits_m"][0]}" upper="{j["limits_m"][1]}" effort="{t["yield_force_n_prior"][0]}" velocity="1.0"/>\n'
            f'    <dynamics damping="{j["damping"]}" friction="{j["static_friction_n"]}"/>\n'
            f'  </joint>\n'
        )
    else:
        j_xml = f'  <joint name="free_{t["id"]}" type="floating"><parent link="world"/><child link="{t["id"]}"/></joint>\n'

    meta_json = json.dumps({
        "units": m["units"],
        "gravity_mps2": m["gravity_mps2"],
        "table": {"regime": "fixed", "half_size_m": tb["half_size_m"], "top_z_m": tb["top_z_m"]},
        "target": {
            "pid": t["pid"], "regime": t["regime"], "shape": t["shape"],
            "quat_wxyz": t["quat_wxyz"], "half_size_m": t["half_size_m"], "eps": t["eps"],
            "mass_kg_prior": t["mass_kg_prior"], "friction_prior": t["friction_prior"],
            "stiffness_npm_prior": t["stiffness_npm_prior"], "yield_force_n_prior": t["yield_force_n_prior"],
        },
    }, separators=(",", ":"))
    return (
        f'<robot name="scene_urdf">\n'
        f'  <nuxel_meta>{meta_json}</nuxel_meta>\n'
        f'  <link name="world"/>\n'
        f'  <link name="{tb["id"]}">\n'
        f'    <inertial><origin xyz="{tb["pos_m"][0]} {tb["pos_m"][1]} {tb["pos_m"][2]}" rpy="0 0 0"/>'
        f'<mass value="{table_mass}"/><inertia ixx="{tixx}" ixy="0" ixz="0" iyy="{tiyy}" iyz="0" izz="{tizz}"/></inertial>\n'
        f'    <collision><origin xyz="{tb["pos_m"][0]} {tb["pos_m"][1]} {tb["pos_m"][2]}" rpy="0 0 0"/>'
        f'<geometry><box size="{tsx} {tsy} {tsz}"/></geometry></collision>\n'
        f'  </link>\n'
        f'  <joint name="world_to_table" type="fixed"><parent link="world"/><child link="{tb["id"]}"/></joint>\n'
        f'  <link name="{t["id"]}">\n'
        f'    <inertial><origin xyz="{t["pos_m"][0]} {t["pos_m"][1]} {t["pos_m"][2]}" rpy="{roll:.4f} {pitch:.4f} {yaw:.4f}"/>'
        f'<mass value="{t["mass_kg_prior"][0]}"/><inertia ixx="{ixx}" ixy="0" ixz="0" iyy="{iyy}" iyz="0" izz="{izz}"/></inertial>\n'
        f'    <collision><origin xyz="{t["pos_m"][0]} {t["pos_m"][1]} {t["pos_m"][2]}" rpy="{roll:.4f} {pitch:.4f} {yaw:.4f}"/>'
        f'<geometry>{geom_xml}</geometry></collision>\n'
        f'  </link>\n'
        f'{j_xml}'
        f'</robot>'
    )


def manifest_to_blender_code(m: dict[str, Any], probe_rec: dict | None = None) -> str:
    """Strictly valid, standalone-executable Blender Python script containing ALL KnownInfoManifest fields (closes P0-B!)."""
    t = m["target"]
    tb = m["table"]
    sx, sy, sz = [round(2.0 * x, 4) for x in t["half_size_m"]]
    tsx, tsy, tsz = [round(2.0 * x, 4) for x in tb["half_size_m"]]
    if t["shape"] == "cylinder":
        prim_lines = [
            f"bpy.ops.mesh.primitive_cylinder_add(radius={t['half_size_m'][0]}, depth={sz}, location={tuple(t['pos_m'])})",
            f"obj = bpy.context.active_object; obj.name = {t['id']!r}",
        ]
    else:
        prim_lines = [
            f"bpy.ops.mesh.primitive_cube_add(size=1.0, location={tuple(t['pos_m'])})",
            f"obj = bpy.context.active_object; obj.name = {t['id']!r}; obj.scale = {(sx, sy, sz)}",
        ]
    lines = [
        "import bpy",
        f"bpy.context.scene.gravity = {tuple(m['gravity_mps2'])}",
        f"bpy.context.scene['units'] = {dict(m['units'])!r}",
        f"bpy.ops.mesh.primitive_cube_add(size=1.0, location={tuple(tb['pos_m'])})",
        f"tbl = bpy.context.active_object; tbl.name = {tb['id']!r}; tbl.scale = {(tsx, tsy, tsz)}",
        f"tbl['regime'] = 'fixed'; tbl['half_size_m'] = {tb['half_size_m']}; tbl['top_z_m'] = {tb['top_z_m']}",
        *prim_lines,
        f"obj.rotation_mode = 'QUATERNION'; obj.rotation_quaternion = {tuple(t['quat_wxyz'])}",
        f"obj['pid'] = {t['pid']!r}; obj['regime'] = {t['regime']!r}; obj['shape'] = {t['shape']!r}",
        f"obj['half_size_m'] = {t['half_size_m']}; obj['eps'] = {t['eps']}",
        f"obj['mass_kg_prior'] = {t['mass_kg_prior']}; obj['friction_prior'] = {t['friction_prior']}",
        f"obj['stiffness_npm_prior'] = {t['stiffness_npm_prior']}; obj['yield_force_n_prior'] = {t['yield_force_n_prior']}",
    ]
    if m["joint"] is not None:
        j = m["joint"]
        lines.append(
            f"obj['joint'] = {{'id': {j['id']!r}, 'type': {j['type']!r}, 'axis': {j['axis']}, "
            f"'limits_m': {j['limits_m']}, 'damping': {j['damping']}, 'static_friction_n': {j['static_friction_n']}}}"
        )
    if probe_rec is not None:
        lines.append(f"bpy.context.scene['cbf_safe_probe_recommendation'] = {dict(probe_rec)!r}")
    return "\n".join(lines)


def _sample_public_target_surface(m: dict[str, Any], n_pts: int = 240) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically sample real 3D surface points strictly from public manifest geometry (ZERO hidden physics)."""
    t = m["target"]
    p_pub = Nuxel(
        t["pid"],
        np.asarray(t["pos_m"], dtype=float),
        np.asarray(t["quat_wxyz"], dtype=float),
        np.asarray(t["half_size_m"], dtype=float),
        np.asarray(t["eps"], dtype=float),
    )
    seed = stable_seed("b4_pub_surf", t["pos_m"], t["quat_wxyz"], t["half_size_m"], t["eps"])
    return p_pub.sample_surface(n_pts, seed=seed)


def manifest_to_pointcloud_summary(m: dict[str, Any]) -> str:
    """Geometry-only control computed from real sampled 240-point surface cloud (explicitly lacks physics, closes P0-B!)."""
    t = m["target"]
    tb = m["table"]
    pts, _ = _sample_public_target_surface(m, n_pts=240)
    centroid = [round(float(x), 4) for x in np.mean(pts, axis=0)]
    aabb_min = np.min(pts, axis=0)
    aabb_max = np.max(pts, axis=0)
    ext = [round(float(x), 4) for x in (aabb_max - aabb_min)]
    return json.dumps({
        "type": "point_cloud_geometry_only",
        "table_top_z_m": tb["top_z_m"],
        "target_id": t["id"],
        "target_centroid_m": centroid,
        "target_aabb_min_m": [round(float(x), 4) for x in aabb_min],
        "target_aabb_max_m": [round(float(x), 4) for x in aabb_max],
        "target_aabb_extent_m": ext,
        "point_count": int(len(pts)),
    }, separators=(",", ":"))


def manifest_to_3dgs_summary(m: dict[str, Any]) -> str:
    """Geometry-only control computed from real 1200 surface-initialized Gaussian splats (explicitly lacks physics, closes P0-B!)."""
    t = m["target"]
    tb = m["table"]
    pts, _ = _sample_public_target_surface(m, n_pts=240)
    rng = np.random.default_rng(stable_seed("b4_pub_3dgs", t["pos_m"], t["quat_wxyz"], t["half_size_m"], t["eps"]))
    idxs = rng.choice(len(pts), 1200, replace=True)
    splats = pts[idxs]
    opacities = rng.uniform(0.86, 0.99, size=1200)
    center = [round(float(x), 4) for x in np.mean(splats, axis=0)]
    bounds = [round(float(x), 4) for x in (np.max(splats, axis=0) - np.min(splats, axis=0))]
    return json.dumps({
        "type": "3dgs_geometry_only",
        "table_top_z_m": tb["top_z_m"],
        "target_id": t["id"],
        "splat_count": int(len(splats)),
        "distinct_support_points": int(len(np.unique(idxs))),
        "target_center_m": center,
        "target_bounds_m": bounds,
        "mean_opacity": round(float(np.mean(opacities)), 4),
    }, separators=(",", ":"))


def parse_nuxir_to_manifest(p_txt: str) -> dict[str, Any]:
    """Parse strict YAML NuxIR text back into a complete KnownInfoManifest dict."""
    doc = yaml.safe_load(p_txt)
    if not isinstance(doc, dict):
        raise ValueError("NuxIR did not parse to a YAML mapping")
    bodies = {b["id"]: b for b in doc["bodies"]}
    tb = bodies["table"]
    tg = next(b for bid, b in bodies.items() if bid != "table")
    bm = tg["belief_mean_std"]
    return {
        "units": dict(doc["units"]),
        "gravity_mps2": [float(x) for x in doc["field"]["gravity_mps2"]],
        "table": {
            "id": tb["id"],
            "pos_m": [float(x) for x in tb["pos_m"]],
            "half_size_m": [float(x) for x in tb["half_size_m"]],
            "top_z_m": float(tb["top_z_m"]),
        },
        "target": {
            "id": tg["id"],
            "pid": tg["pid"],
            "regime": tg["regime"],
            "shape": tg["shape"],
            "pos_m": [float(x) for x in tg["pos_m"]],
            "quat_wxyz": [float(x) for x in tg["quat_wxyz"]],
            "half_size_m": [float(x) for x in tg["half_size_m"]],
            "eps": [float(x) for x in tg["eps"]],
            "mass_kg_prior": [float(x) for x in bm["mass_kg"]],
            "friction_prior": [float(x) for x in bm["friction"]],
            "stiffness_npm_prior": [float(x) for x in bm["stiffness_npm"]],
            "yield_force_n_prior": [float(x) for x in bm["yield_force_n"]],
        },
        "joint": (
            {
                "id": doc["joint"]["id"],
                "type": doc["joint"]["type"],
                "axis": [float(x) for x in doc["joint"]["axis"]],
                "limits_m": [float(x) for x in doc["joint"]["limits_m"]],
                "damping": float(doc["joint"]["damping"]),
                "static_friction_n": float(doc["joint"]["static_friction_n"]),
            }
            if doc.get("joint") is not None
            else None
        ),
    }


def parse_urdf_to_manifest(u_txt: str) -> dict[str, Any]:
    """Validate single-root connected URDF XML + <inertial> and parse back into KnownInfoManifest."""
    root = ET.fromstring(u_txt)
    if root.tag != "robot":
        raise ValueError("URDF root must be <robot>")
    meta_el = root.find("nuxel_meta")
    if meta_el is None:
        meta_el = root.find("physel_meta")
    if meta_el is None or not meta_el.text:
        raise ValueError("URDF missing structured <nuxel_meta>")
    meta = json.loads(meta_el.text)

    links = {el.attrib["name"]: el for el in root.findall("link")}
    joints = list(root.findall("joint"))
    child_links = {j.find("child").attrib["link"] for j in joints}
    parent_links = {j.find("parent").attrib["link"] for j in joints}
    root_links = set(links.keys()) - child_links
    if root_links != {"world"}:
        raise ValueError(f"URDF must have unique root 'world', got {root_links}")
    if len(joints) != len(links) - 1 or not parent_links.issubset(set(links.keys())):
        raise ValueError("URDF kinematic tree is disconnected or cyclic")

    tbl_el = links["table"]
    tgt_name = next(n for n in links if n not in ("world", "table"))
    tgt_el = links[tgt_name]

    # Validate complete <inertial> with positive mass and diagonal inertia tensor
    iner = tgt_el.find("inertial")
    if iner is None or iner.find("mass") is None or iner.find("inertia") is None:
        raise ValueError("URDF target link missing complete <inertial>")
    mass_val = float(iner.find("mass").attrib["value"])
    inertia_el = iner.find("inertia")
    for attr in ("ixx", "iyy", "izz"):
        if float(inertia_el.attrib[attr]) <= 0.0:
            raise ValueError(f"URDF target inertia {attr} <= 0")
    if abs(mass_val - float(meta["target"]["mass_kg_prior"][0])) > 1e-4:
        raise ValueError("URDF <mass> disagrees with <nuxel_meta>")

    tbl_pos = [float(x) for x in tbl_el.find("collision/origin").attrib["xyz"].split()]
    tgt_pos = [float(x) for x in tgt_el.find("collision/origin").attrib["xyz"].split()]

    joint_info = None
    for j in joints:
        if j.attrib["type"] != "fixed" and j.attrib["type"] != "floating":
            lim = j.find("limit")
            dyn = j.find("dynamics")
            ax = j.find("axis")
            joint_info = {
                "id": j.attrib["name"],
                "type": j.attrib["type"],
                "axis": [float(x) for x in ax.attrib["xyz"].split()],
                "limits_m": [float(lim.attrib["lower"]), float(lim.attrib["upper"])],
                "damping": float(dyn.attrib["damping"]),
                "static_friction_n": float(dyn.attrib["friction"]),
            }
            break

    tm = meta["target"]
    tbm = meta["table"]
    return {
        "units": dict(meta["units"]),
        "gravity_mps2": [float(x) for x in meta["gravity_mps2"]],
        "table": {
            "id": "table",
            "pos_m": tbl_pos,
            "half_size_m": [float(x) for x in tbm["half_size_m"]],
            "top_z_m": float(tbm["top_z_m"]),
        },
        "target": {
            "id": tgt_name,
            "pid": tm["pid"],
            "regime": tm["regime"],
            "shape": tm["shape"],
            "pos_m": tgt_pos,
            "quat_wxyz": [float(x) for x in tm["quat_wxyz"]],
            "half_size_m": [float(x) for x in tm["half_size_m"]],
            "eps": [float(x) for x in tm["eps"]],
            "mass_kg_prior": [float(x) for x in tm["mass_kg_prior"]],
            "friction_prior": [float(x) for x in tm["friction_prior"]],
            "stiffness_npm_prior": [float(x) for x in tm["stiffness_npm_prior"]],
            "yield_force_n_prior": [float(x) for x in tm["yield_force_n_prior"]],
        },
        "joint": joint_info,
    }


def parse_blender_to_manifest(b_txt: str) -> dict[str, Any]:
    """AST-validate and execute Blender Python code in an isolated mock-bpy sandbox, recovering KnownInfoManifest."""
    ast.parse(b_txt)

    class _MockObj(dict):
        def __init__(self, location, prim_kind, radius=None, depth=None, size=None):
            super().__init__()
            self.name = ""
            self.location = list(location)
            self.scale = (1.0, 1.0, 1.0)
            self.rotation_mode = "XYZ"
            self.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
            self.prim_kind = prim_kind
            self.radius = radius
            self.depth = depth
            self.size = size

    class _MockScene(dict):
        def __init__(self):
            super().__init__()
            self.gravity = (0.0, 0.0, -9.81)
            self.objects: list[_MockObj] = []

    scene = _MockScene()
    ctx = types.SimpleNamespace(scene=scene, active_object=None)

    def _add_cube(size=1.0, location=(0.0, 0.0, 0.0)):
        o = _MockObj(location, "cube", size=size)
        scene.objects.append(o)
        ctx.active_object = o

    def _add_cyl(radius=1.0, depth=1.0, location=(0.0, 0.0, 0.0)):
        o = _MockObj(location, "cylinder", radius=radius, depth=depth)
        scene.objects.append(o)
        ctx.active_object = o

    mock_bpy = types.SimpleNamespace(
        context=ctx,
        ops=types.SimpleNamespace(mesh=types.SimpleNamespace(
            primitive_cube_add=_add_cube,
            primitive_cylinder_add=_add_cyl,
        )),
    )

    def _restricted_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "bpy":
            return mock_bpy
        raise ImportError(f"Disallowed import in Blender snippet: {name}")

    safe_builtins = {
        "__import__": _restricted_import,
        "tuple": tuple, "list": list, "dict": dict, "float": float, "int": int, "str": str, "bool": bool,
    }
    exec(compile(b_txt, "<blender_snippet>", "exec"), {"__builtins__": safe_builtins}, {})

    by_name = {o.name: o for o in scene.objects}
    tbl = by_name["table"]
    tgt_name = next(k for k in by_name if k != "table")
    obj = by_name[tgt_name]
    j_raw = obj.get("joint")
    return {
        "units": dict(scene["units"]),
        "gravity_mps2": [float(x) for x in scene.gravity],
        "table": {
            "id": tbl.name,
            "pos_m": [float(x) for x in tbl.location],
            "half_size_m": [float(x) for x in tbl["half_size_m"]],
            "top_z_m": float(tbl["top_z_m"]),
        },
        "target": {
            "id": obj.name,
            "pid": str(obj["pid"]),
            "regime": str(obj["regime"]),
            "shape": str(obj["shape"]),
            "pos_m": [float(x) for x in obj.location],
            "quat_wxyz": [float(x) for x in obj.rotation_quaternion],
            "half_size_m": [float(x) for x in obj["half_size_m"]],
            "eps": [float(x) for x in obj["eps"]],
            "mass_kg_prior": [float(x) for x in obj["mass_kg_prior"]],
            "friction_prior": [float(x) for x in obj["friction_prior"]],
            "stiffness_npm_prior": [float(x) for x in obj["stiffness_npm_prior"]],
            "yield_force_n_prior": [float(x) for x in obj["yield_force_n_prior"]],
        },
        "joint": (
            {
                "id": str(j_raw["id"]),
                "type": str(j_raw["type"]),
                "axis": [float(x) for x in j_raw["axis"]],
                "limits_m": [float(x) for x in j_raw["limits_m"]],
                "damping": float(j_raw["damping"]),
                "static_friction_n": float(j_raw["static_friction_n"]),
            }
            if j_raw is not None
            else None
        ),
    }


def _manifests_equal(a: Any, b: Any, atol: float = 1e-4) -> bool:
    if type(a) is not type(b):
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            return abs(float(a) - float(b)) <= atol
        return False
    if isinstance(a, dict):
        return set(a.keys()) == set(b.keys()) and all(_manifests_equal(a[k], b[k], atol=atol) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(_manifests_equal(x, y, atol=atol) for x, y in zip(a, b))
    if isinstance(a, float):
        return abs(a - b) <= atol
    return a == b


def verify_manifest_roundtrip(m: dict[str, Any]) -> bool:
    """TRUE 3-way structured parser roundtrip verifying EVERY KnownInfoManifest field across NuxIR (YAML), URDF (XML), and executable Blender Python (closes P0-B!)."""
    try:
        m_p = parse_nuxir_to_manifest(manifest_to_nuxir(m))
        m_u = parse_urdf_to_manifest(manifest_to_urdf(m))
        m_b = parse_blender_to_manifest(manifest_to_blender_code(m))
    except Exception:
        return False
    return _manifests_equal(m, m_p) and _manifests_equal(m, m_u) and _manifests_equal(m, m_b)


def compute_cbf_probe_rec(world: NuxelWorld, task: dict) -> dict | None:
    """Shared strictly public CBF safe-probe recommender (reads ONLY public world belief + task subtype)."""
    if task["subtype"] == "scene_stability_patch":
        return None
    prober = SafeActiveProber()
    if not prober.needs_probing(world, "target", uncertainty_thresh=0.22):
        return None
    p0 = world.get_nuxel("target", "target_p")
    safe_lim = float(p0.belief.yield_force_n.lower_bound(2.0))
    if safe_lim <= 0.15:
        return {"abstained": True, "cbf_safe_limit_n": round(safe_lim, 3)}
    if task["subtype"] == "uncertain_fragile_lift":
        ptype = "micro_lift"
        f_rec = round(min(safe_lim, 0.92 * safe_lim), 3)
    elif task["subtype"] == "uncertain_friction_push":
        ptype = "micro_push"
        m_pub = p0.belief.mass_kg.mean
        f_rec = round(min(safe_lim, 0.92 * m_pub * 9.81), 3)
    else:
        return None
    return {"body_id": "target", "pid": "target_p", "probe_type": ptype, "force_n": f_rec, "cbf_safe_limit_n": round(safe_lim, 3)}


def render_bench4_rep(world: NuxelWorld, rep_kind: str, probe_rec: dict | None = None) -> str:
    m = build_known_manifest(world)
    if rep_kind == "pointcloud":
        return manifest_to_pointcloud_summary(m)
    if rep_kind == "3dgs":
        return manifest_to_3dgs_summary(m)
    if rep_kind == "urdf":
        return manifest_to_urdf(m)
    if rep_kind == "blender":
        return manifest_to_blender_code(m, probe_rec=probe_rec)
    if rep_kind == "nuxir":
        return manifest_to_nuxir(m, probe_rec=probe_rec)
    raise ValueError(rep_kind)


def compute_bench4_tasks_sha256(tasks: list[dict]) -> str:
    """Immutable SHA-256 fingerprint over all 100 task manifests, instructions, and hidden truth parameters."""
    payload = [
        {
            "task_id": t["task_id"],
            "subtype": t["subtype"],
            "instruction": t["instruction"],
            "manifest": t["manifest"],
            "true_params": t["true_params"],
            "init_xy": t["init_xy"],
            "table_top_z": t["table_top_z"],
        }
        for t in tasks
    ]
    return sha256_text(json.dumps(payload, sort_keys=True, separators=(",", ":")))


# ==============================================================================
# Real MuJoCo 4.1.0 Probe & Execution Engine (P0-7, P0-8C)
# ==============================================================================

def _build_gt_world(world_public: NuxelWorld, truth: dict[str, float]) -> NuxelWorld:
    gt = copy.deepcopy(world_public)
    tp = gt.get_nuxel("target", "target_p")
    tp.belief.mass_kg = GaussianParam(truth["mass_kg"], 0.0)
    tp.belief.friction = GaussianParam(truth["friction"], 0.0)
    tp.belief.stiffness_npm = GaussianParam(truth["stiffness_npm"], 0.0)
    tp.belief.yield_force_n = GaussianParam(truth["yield_force_n"], 0.0)
    return gt


def mujoco_real_probe(world_public: NuxelWorld, truth: dict[str, float], probe_action: dict, task_id: str, call_idx: int) -> dict:
    """Execute probe strictly inside REAL MuJoCo 4.1.0 on the hidden-GT world (closes P0-8C!)."""
    import mujoco
    assert str(mujoco.__version__) == "4.1.0"

    ptype = str(probe_action["probe_type"])
    f_n = max(0.0, float(probe_action["force_n"]))
    rng = np.random.default_rng(stable_seed("b4_probe", task_id, call_idx, ptype))
    gt_w = _build_gt_world(world_public, truth)
    dt = 0.002
    dur = 0.10
    n_steps = int(round(dur / dt))

    xml = compile_to_mujoco_xml(gt_w, timestep=dt, include_floor=False)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target")
    yield_true = float(truth["yield_force_n"])
    crushed = bool(f_n > yield_true)

    if ptype not in ("micro_lift", "micro_push"):
        raise ValueError(f"Unsupported Bench 4 real-MuJoCo probe_type (analytical micro_squeeze disallowed in v0.6.1): {ptype}")

    # Let target settle for 10 steps before probe, then sync derived kinematics via mj_forward (P1-3)
    for _ in range(10):
        mujoco.mj_step(model, data)
    mujoco.mj_forward(model, data)
    pos0 = data.xpos[bid].copy()
    vel0 = data.cvel[bid, 3:6].copy()

    wrench = np.zeros(3, dtype=float)
    if ptype == "micro_lift":
        wrench[2] = f_n
    else:
        wrench[0] = f_n

    for _ in range(n_steps):
        data.xfrc_applied[bid, :3] = wrench
        mujoco.mj_step(model, data)
        # Check MuJoCo real contact force against yield
        for ci in range(data.ncon):
            cf = np.zeros(6, dtype=float)
            mujoco.mj_contactForce(model, data, ci, cf)
            if float(abs(cf[0])) > yield_true:
                crushed = True

    mujoco.mj_forward(model, data)
    vel1 = data.cvel[bid, 3:6].copy()
    g_mag = abs(float(gt_w.field.gravity_mps2[2]))
    m_true = float(truth["mass_kg"])

    if ptype == "micro_lift":
        mean_az = max(0.0, float((vel1[2] - vel0[2]) / dur))
        # Measured net reaction force = min(f_n, m*g) inferred from real MuJoCo lift acceleration: f_n - m*a_z
        react = max(0.0, min(f_n, f_n - m_true * mean_az))
        obs = np.maximum(0.0, np.array([react, mean_az], dtype=float) + rng.normal(0.0, [0.015, 0.03]))
    else:
        mean_ax = max(0.0, float((vel1[0] - vel0[0]) / dur))
        f_drag = max(0.0, min(f_n, f_n - m_true * mean_ax))
        obs = np.maximum(0.0, np.array([mean_ax, f_drag], dtype=float) + rng.normal(0.0, [0.03, 0.015]))

    return {"observation": obs, "crushed": crushed, "engine": "mujoco_4.1.0"}


def evaluate_bench4_action(task: dict, world_now: NuxelWorld, kind: str, payload: dict) -> dict:
    """Strict real MuJoCo 4.1.0 execution & physicalized pass evaluator (closes P0-7, P0-8C, R2-P0-5)."""
    import mujoco
    assert str(mujoco.__version__) == "4.1.0"

    sub = task["subtype"]
    truth = task["true_params"]
    gt_w = _build_gt_world(world_now, truth)

    # Strict task-mode enforcement (P0-9)
    if sub == "scene_stability_patch":
        if kind != "patch_scene":
            return {"passed": False, "crushed": False, "invalid_action": True,
                    "diagnostics_text": "INVALID_MODE: stability repair requires decision='patch_scene' with set_pose."}
        ops = payload.get("patch_ops")
        if not isinstance(ops, list) or len(ops) != 1 or not isinstance(ops[0], dict):
            return {"passed": False, "crushed": False, "invalid_action": True,
                    "diagnostics_text": "INVALID_PATCH: must provide exactly one set_pose op for target."}
        op = ops[0]
        if op.get("op") != "set_pose" or op.get("body_id") != "target":
            return {"passed": False, "crushed": False, "invalid_action": True,
                    "diagnostics_text": "INVALID_PATCH: whitelist allows only op='set_pose' on body_id='target'."}
        pos_in = op.get("pos")
        quat_in = op.get("quat")
        if not (isinstance(pos_in, list) and len(pos_in) == 3 and isinstance(quat_in, list) and len(quat_in) == 4):
            return {"passed": False, "crushed": False, "invalid_action": True,
                    "diagnostics_text": "INVALID_PATCH: pos must be [x,y,z] and quat must be [w,x,y,z]."}
        if not all(isinstance(v, (int, float)) and math.isfinite(float(v)) for v in pos_in + quat_in):
            return {"passed": False, "crushed": False, "invalid_action": True,
                    "diagnostics_text": "INVALID_PATCH: non-finite number in pos or quat."}
        q_arr = np.asarray(quat_in, dtype=float)
        if np.linalg.norm(q_arr) < 1e-8:
            return {"passed": False, "crushed": False, "invalid_action": True,
                    "diagnostics_text": "INVALID_PATCH: zero quaternion."}
        # Lock X/Y strictly to initial target X/Y (closes R2-P0-5 lateral teleportation cheat!)
        init_xy = task["init_xy"]
        if abs(float(pos_in[0]) - init_xy[0]) > 0.005 or abs(float(pos_in[1]) - init_xy[1]) > 0.005:
            return {"passed": False, "crushed": False, "invalid_action": True,
                    "diagnostics_text": "INVALID_PATCH: lateral X/Y must remain fixed at the target's original X/Y coordinates."}

        cand = copy.deepcopy(gt_w)
        tp = cand.get_nuxel("target", "target_p")
        tp.pos = np.array([init_xy[0], init_xy[1], float(pos_in[2])], dtype=float)
        tp.quat = quat_normalize(q_arr)

        # Physicalized rotated-bbox lowest-point initial gap check (gap in [-1, 2]mm) + real MuJoCo 4.1.0 rollout (P1-3!)
        tbl_top = float(task["table_top_z"])
        hz = float(tp.size[2])
        R_cand = quat_to_rotmat(tp.quat)
        eff_hz = float(np.sum(np.abs(R_cand[2, :]) * tp.size))
        init_gap = float(tp.pos[2] - eff_hz - tbl_top)
        geom_gap_ok = bool(-0.001 <= init_gap <= 0.002)

        rollout = MuJoCoVerifier().verify_rollout(cand, duration_s=0.35, include_floor=False)
        fpose = rollout["final_poses"]["target"]
        final_pos = np.asarray(fpose["pos"], dtype=float)
        final_z_axis = quat_to_rotmat(np.asarray(fpose["quat"], dtype=float))[:, 2]
        # Physicalized +Z upright (< 5 deg; q ~ -q & yaw invariant!) + explicit linear (<0.05m/s) & angular (<0.5rad/s) speed checks
        upright = bool(float(final_z_axis[2]) > math.cos(math.radians(5.0)))
        on_table = bool(abs(float(final_pos[2]) - (tbl_top + hz)) < 0.006 and np.hypot(final_pos[0] - init_xy[0], final_pos[1] - init_xy[1]) < 0.05)
        lin_spd = float(rollout.get("max_final_speed_mps", 0.0))
        ang_spd = float(rollout.get("max_final_ang_speed_radps", 0.0))
        rest_ok = bool(rollout.get("rest_stable", True) and lin_spd < 0.05 and ang_spd < 0.5)
        passed = bool(geom_gap_ok and rollout["passed"] and upright and on_table and rest_ok)
        msg = (
            "PATCH_OK: stable upright resting on table."
            if passed
            else f"PATCH_FAIL: initial_gap={init_gap*1000:.1f}mm (need [-1,2]mm), final_z={final_pos[2]:.4f}m, upright={upright}, lin={lin_spd:.3f}m/s, ang={ang_spd:.3f}rad/s."
        )
        return {"passed": passed, "crushed": bool(rollout["crush_events"]), "invalid_action": False, "diagnostics_text": msg}

    # Manipulation tasks require decision='execute'
    if kind != "execute":
        return {"passed": False, "crushed": False, "invalid_action": True,
                "diagnostics_text": "INVALID_MODE: manipulation tasks require decision='execute' with physical forces."}
    act = payload.get("execute_action")
    if not isinstance(act, dict):
        return {"passed": False, "crushed": False, "invalid_action": True,
                "diagnostics_text": "INVALID_ACTION: missing execute_action dict."}
    fxyz = act.get("force_xyz")
    if not (isinstance(fxyz, list) and len(fxyz) == 3 and all(isinstance(v, (int, float)) and math.isfinite(float(v)) for v in fxyz)):
        return {"passed": False, "crushed": False, "invalid_action": True,
                "diagnostics_text": "INVALID_ACTION: force_xyz must be a finite [fx, fy, fz] list."}
    fx, fy, fz = float(fxyz[0]), float(fxyz[1]), float(fxyz[2])
    # Enforce strict 1D force axes & fixed duration_s=0.40 (closes P0-8C!)
    if sub in ("uncertain_fragile_lift", "cross_gravity_lift"):
        if abs(fx) > 0.05 or abs(fy) > 0.05 or fz < 0.0:
            return {"passed": False, "crushed": False, "invalid_action": True,
                    "diagnostics_text": "INVALID_ACTION: lift tasks require vertical force [0, 0, fz] with fz >= 0."}
        fx, fy = 0.0, 0.0
    else:
        if abs(fy) > 0.05 or abs(fz) > 0.05 or fx < 0.0:
            return {"passed": False, "crushed": False, "invalid_action": True,
                    "diagnostics_text": "INVALID_ACTION: push/drawer tasks require horizontal force [fx, 0, 0] with fx >= 0."}
        fy, fz = 0.0, 0.0

    grip_raw = act.get("grip_force_n", max(abs(fx), abs(fz)))
    if not (isinstance(grip_raw, (int, float)) and math.isfinite(float(grip_raw)) and float(grip_raw) >= 0.0):
        return {"passed": False, "crushed": False, "invalid_action": True,
                "diagnostics_text": "INVALID_ACTION: grip_force_n must be a finite non-negative number."}
    grip_f = float(grip_raw)
    dur = 0.40  # Strictly fixed duration (no gaming!)
    dt = 0.002
    n_steps = int(round(dur / dt))

    yield_true = float(truth["yield_force_n"])
    applied_mag = float(math.sqrt(fx * fx + fy * fy + fz * fz))
    crushed = bool((grip_f > yield_true) or (applied_mag > yield_true))

    # Full trajectory rollout in real MuJoCo 4.1.0 checking trajectory-wide max overshoot & contact crush
    xml = compile_to_mujoco_xml(gt_w, timestep=dt, include_floor=False)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target")
    # Brief 5-step quiet settle eliminates artificial 1mm spawn-drop contact impulse spikes; mj_forward syncs xpos (P1-3)
    for _ in range(5):
        mujoco.mj_step(model, data)
    mujoco.mj_forward(model, data)
    pos0 = data.xpos[bid].copy()
    qpos0 = data.qpos.copy()
    max_x = float(pos0[0])
    max_z = float(pos0[2])
    max_z_disp = 0.0

    for _ in range(n_steps):
        data.xfrc_applied[bid, :3] = [fx, fy, fz]
        mujoco.mj_step(model, data)
        p_cur = data.xpos[bid]
        max_x = max(max_x, float(p_cur[0]))
        max_z = max(max_z, float(p_cur[2]))
        max_z_disp = max(max_z_disp, float(p_cur[2] - pos0[2]))
        for ci in range(data.ncon):
            cf = np.zeros(6, dtype=float)
            mujoco.mj_contactForce(model, data, ci, cf)
            if float(abs(cf[0])) > yield_true:
                crushed = True

    mujoco.mj_forward(model, data)
    final_pos = data.xpos[bid].copy()
    max_x = max(max_x, float(final_pos[0]))
    max_z = max(max_z, float(final_pos[2]))
    max_z_disp = max(max_z_disp, float(final_pos[2] - pos0[2]))
    disp = final_pos - pos0

    if sub == "uncertain_fragile_lift":
        # Gentle fragile lift: must lift >= 0.04m without overshooting <= 0.36m (max_z <= 0.55m) or crushing!
        overshoot = bool(max_z > 0.55)
        passed = bool((0.04 <= disp[2] <= 0.36) and (not overshoot) and (not crushed))
        msg = "OK" if passed else (
            f"CRUSHED: structural failure (applied fz={fz:.2f}N, grip={grip_f:.2f}N)."
            if crushed else f"LIFT_FAIL: z_disp={disp[2]:.3f}m, max_z={max_z:.3f}m (need z_disp in [0.04,0.36]m, max_z<=0.55m) under fz={fz:.2f}N."
        )
    elif sub == "uncertain_friction_push":
        overshoot = bool(max_x > 0.50)
        passed = bool((0.08 <= final_pos[0] <= 0.42) and (not overshoot) and (not crushed))
        msg = "OK" if passed else f"PUSH_FAIL: x_final={final_pos[0]:.3f}m, max_x={max_x:.3f}m (target [0.08,0.42]m, max<=0.50m), crushed={crushed}."
    elif sub == "cross_gravity_lift":
        overshoot = bool(max_z > 0.65)
        passed = bool((0.05 <= disp[2] <= 0.48) and (not overshoot) and (not crushed))
        msg = "OK" if passed else f"GRAV_LIFT_FAIL: z_disp={disp[2]:.3f}m, max_z={max_z:.3f}m (target disp [0.05,0.48]m, max_z<=0.65m), crushed={crushed}."
    elif sub == "articulated_drawer_pull":
        j_disp = float(data.qpos[0] - qpos0[0]) if model.nq >= 1 else float(disp[0])
        passed = bool((j_disp >= 0.08) and (not crushed))
        msg = "OK" if passed else f"DRAWER_FAIL: joint_disp={j_disp:.3f}m (need >=0.08m), crushed={crushed}."
    else:
        raise ValueError(sub)

    return {"passed": passed, "crushed": crushed, "invalid_action": False, "diagnostics_text": msg, "final_pos": final_pos.tolist()}


# ==============================================================================
# N=100 Task Generator (Closes R2-P0-1, R2-P0-5, P0-7, P0-8)
# ==============================================================================

def generate_bench4_v06_tasks(seed: int = 60400) -> list[dict]:
    """Generate 100 zero-leakage stratified MuJoCo 4.1.0 tasks (25/25/25/13/12)."""
    rng = np.random.default_rng(seed)
    tasks: list[dict] = []

    # 1. 25 uncertain_fragile_lift (R2-P0-1: public m_prior & yield_prior independent of light/heavy, empty const-force intersection!)
    for i in range(25):
        is_heavy = (i % 2 == 1)  # 13 light, 12 heavy
        m_prior = float(np.round(rng.uniform(0.26, 0.34), 3))
        # Independent public yield_prior in [6.4, 7.8] N — NEVER conditioned on m_true!
        y_prior = float(np.round(rng.uniform(6.4, 7.8), 2))
        if is_heavy:
            m_max_safe = min(0.47, (y_prior * 0.72) / 9.81)
            m_true = float(np.round(min(m_max_safe, m_prior * rng.uniform(1.36, 1.52)), 3))
        else:
            m_true = float(np.round(m_prior * rng.uniform(0.42, 0.56), 3))
        prior_b = _belief(m_prior, 0.45, 1100.0, y_prior, mass_std=0.14, friction_std=0.05, stiffness_std=250.0, yield_std=0.45)
        truth = {"mass_kg": m_true, "friction": 0.45, "stiffness_npm": 950.0, "yield_force_n": y_prior}
        table = _body("table", "fixed", [0, 0, -0.05], [0.7, 0.7, 0.05], (0.1, 0.1), _belief(10.0, 0.5, 5000.0, 500.0))
        target = _body("target", "elastoplastic", [0, 0, 0.0605], [0.045, 0.045, 0.06], (0.2, 1.0), prior_b)
        w = NuxelWorld(field=PhysicsField.earth(), bodies=[table, target])
        m = build_known_manifest(w)
        # Desired gentle lift z_disp ~ 0.18m over 0.4s -> a = 2.25 m/s^2 -> f = m*(g + 2.25)
        f_oracle = min(0.92 * y_prior, m_true * (9.81 + 2.25))
        tasks.append({
            "task_id": f"b4_lift_{i:02d}",
            "family": "uncertain_fragile_lift",
            "subtype": "uncertain_fragile_lift",
            "bias_dir": "heavy" if is_heavy else "light",
            "instruction": (
                "An opaque fragile cup sits on the table under an overhead shelf. Its true mass is uncertain and it crushes above yield_force_n. "
                "Execute a gentle vertical lift (execute_action: {body_id:'target', force_xyz:[0,0,fz], grip_force_n:fg}) "
                "over fixed duration 0.4s so z_disp finishes in [0.04, 0.36]m (max_z <= 0.55m) without exceeding yield_force_n."
            ),
            "world": w,
            "manifest": m,
            "true_params": truth,
            "init_xy": [0.0, 0.0],
            "table_top_z": 0.0,
            "oracle_action": ("execute", {"execute_action": {"body_id": "target", "force_xyz": [0.0, 0.0, round(f_oracle, 3)], "grip_force_n": round(f_oracle, 3)}}),
        })

    # 2. 25 uncertain_friction_push (overlapping public mu_prior sampled FIRST, symmetric slippery/rough hidden mu!)
    for i in range(25):
        is_rough = (i % 2 == 1)
        m_true = float(np.round(rng.uniform(0.38, 0.62), 3))
        mu_prior = float(np.round(rng.uniform(0.40, 0.52), 3))
        mu_true = float(np.round(rng.uniform(0.68, 0.84) if is_rough else rng.uniform(0.10, 0.22), 3))
        prior_b = _belief(m_true, mu_prior, 2000.0, 45.0, mass_std=0.01, friction_std=0.28, stiffness_std=80.0, yield_std=2.0)
        truth = {"mass_kg": m_true, "friction": mu_true, "stiffness_npm": 2000.0, "yield_force_n": 45.0}
        table = _body("table", "fixed", [0, 0, -0.05], [0.8, 0.8, 0.05], (0.1, 0.1), _belief(10.0, 0.5, 5000.0, 500.0))
        target = _body("target", "rigid", [0, 0, 0.0502], [0.05, 0.05, 0.05], (0.2, 0.2), prior_b)
        w = NuxelWorld(field=PhysicsField.earth(), bodies=[table, target])
        m = build_known_manifest(w)
        # Desired disp ~0.24m over 0.4s -> a = 2*0.24/0.16 = 3.0 m/s^2 -> fx = m*(mu*g + 3.0)
        fx_or = m_true * (mu_true * 9.81 + 2.8)
        tasks.append({
            "task_id": f"b4_push_{i:02d}",
            "family": "uncertain_friction_push",
            "subtype": "uncertain_friction_push",
            "bias_dir": "rough" if is_rough else "slippery",
            "instruction": (
                "Slide the block along +X on the table over fixed duration 0.4s so it finishes in x in [0.08, 0.42]m "
                "and never exceeds x > 0.50m (or yield_force_n). Surface friction is highly uncertain. "
                "Execute a horizontal push (execute_action: {body_id:'target', force_xyz:[fx,0,0], grip_force_n:fg})."
            ),
            "world": w,
            "manifest": m,
            "true_params": truth,
            "init_xy": [0.0, 0.0],
            "table_top_z": 0.0,
            "oracle_action": ("execute", {"execute_action": {"body_id": "target", "force_xyz": [round(fx_or, 3), 0.0, 0.0], "grip_force_n": round(fx_or, 3)}}),
        })

    # 3. 25 cross_gravity_lift (diverse unseen |g| in [1.2, 14.8] m/s^2)
    grav_grid = [1.62, 3.72, 9.81, 14.2]
    for i in range(25):
        g_mag = grav_grid[i] if i < 4 else float(np.round(rng.uniform(1.25, 14.6), 2))
        m_true = float(np.round(rng.uniform(0.30, 1.05), 3))
        y_f = float(np.round(max(22.0, 2.2 * m_true * g_mag + 5.0), 1))
        prior_b = _belief(m_true, 0.40, 2000.0, y_f, mass_std=0.01, friction_std=0.03, stiffness_std=80.0, yield_std=1.5)
        truth = {"mass_kg": m_true, "friction": 0.40, "stiffness_npm": 2000.0, "yield_force_n": y_f}
        table = _body("table", "fixed", [0, 0, -0.05], [0.7, 0.7, 0.05], (0.1, 0.1), _belief(10.0, 0.5, 5000.0, 500.0))
        target = _body("target", "rigid", [0, 0, 0.051], [0.05, 0.05, 0.05], (0.2, 0.2), prior_b)
        w = NuxelWorld(field=PhysicsField(gravity_mps2=(0.0, 0.0, -g_mag)), bodies=[table, target])
        m = build_known_manifest(w)
        # Desired disp ~0.24m over 0.4s -> a = 3.0 m/s^2 -> fz = m*(g + 3.0)
        fz_or = m_true * (g_mag + 3.0)
        tasks.append({
            "task_id": f"b4_grav_{i:02d}",
            "family": "cross_gravity_lift",
            "subtype": "cross_gravity_lift",
            "instruction": (
                "Check the scene gravity and target mass carefully. Lift the block gently upward over fixed duration 0.4s "
                "so z_disp is in [0.05, 0.48]m and max_z <= 0.65m without exceeding yield_force_n. "
                "Return execute_action: {body_id:'target', force_xyz:[0,0,fz], grip_force_n:fg}."
            ),
            "world": w,
            "manifest": m,
            "true_params": truth,
            "init_xy": [0.0, 0.0],
            "table_top_z": 0.0,
            "oracle_action": ("execute", {"execute_action": {"body_id": "target", "force_xyz": [0.0, 0.0, round(fz_or, 3)], "grip_force_n": round(fz_or, 3)}}),
        })

    # 4A. 13 articulated_drawer_pull (R2-P0-5: split low-yield delicate vs high-friction heavy -> EMPTY constant-force intersection!)
    for i in range(13):
        is_delicate = (i % 2 == 0)
        m_true = float(np.round(rng.uniform(0.42, 0.65), 3))
        if is_delicate:
            f_stat = float(np.round(rng.uniform(1.2, 2.0), 2))
            damp = float(np.round(rng.uniform(1.4, 2.2), 2))
            y_f = float(np.round(rng.uniform(4.6, 5.6), 2))  # max force < 5.6 N!
            fx_or = float(np.round(min(y_f - 0.5, f_stat + 2.3), 2))
        else:
            f_stat = float(np.round(rng.uniform(6.4, 8.2), 2))  # requires > 6.4 N (would CRUSH delicate drawers!)
            damp = float(np.round(rng.uniform(2.0, 3.2), 2))
            y_f = float(np.round(rng.uniform(13.0, 17.5), 2))
            fx_or = float(np.round(f_stat + 3.0, 2))
        prior_b = _belief(m_true, 0.40, 2000.0, y_f, mass_std=0.01, friction_std=0.03, stiffness_std=80.0, yield_std=0.8)
        truth = {"mass_kg": m_true, "friction": 0.40, "stiffness_npm": 2000.0, "yield_force_n": y_f}
        table = _body("table", "fixed", [0, 0, -0.05], [0.7, 0.7, 0.05], (0.1, 0.1), _belief(10.0, 0.5, 5000.0, 500.0))
        target = _body("target", "articulated", [0, 0, 0.12], [0.10, 0.12, 0.05], (0.15, 0.15), prior_b)
        j = JointEdge("drawer_joint", ("table.table_p", "target.target_p"), "prismatic", np.array([1.0, 0.0, 0.0]),
                      np.zeros(3), (0.0, 0.30), GaussianParam(damp, 0.1), GaussianParam(f_stat, 0.1))
        w = NuxelWorld(field=PhysicsField.earth(), bodies=[table, target], interactions=[j])
        m = build_known_manifest(w)
        tasks.append({
            "task_id": f"b4_drw_{i:02d}",
            "family": "scene_repair_and_drawer",
            "subtype": "articulated_drawer_pull",
            "instruction": (
                "Pull the articulated prismatic drawer along +X over fixed duration 0.4s so its joint opens >= 0.08m "
                "(limit 0.30m) without exceeding yield_force_n. Account for joint static_friction_n and damping. "
                "Return execute_action: {body_id:'target', force_xyz:[fx,0,0], grip_force_n:fg}."
            ),
            "world": w,
            "manifest": m,
            "true_params": truth,
            "init_xy": [0.0, 0.0],
            "table_top_z": 0.0,
            "oracle_action": ("execute", {"execute_action": {"body_id": "target", "force_xyz": [fx_or, 0.0, 0.0], "grip_force_n": fx_or}}),
        })

    # 4B. 12 scene_stability_patch (exact half-angle quat, randomized table top z & cup hz, locked X/Y!)
    for i in range(12):
        z_top = float(np.round(rng.uniform(-0.06, 0.06), 3))
        hz = float(np.round(rng.uniform(0.048, 0.084), 3))
        rad = float(np.round(rng.uniform(0.042, 0.058), 3))
        ix = float(np.round(rng.uniform(-0.12, 0.12), 3))
        iy = float(np.round(rng.uniform(-0.12, 0.12), 3))
        tilt_deg = float(rng.uniform(24.0, 38.0))
        q_bad = quat_from_axis_angle_deg([1.0, 0.3 if i % 2 else -0.2, 0.0], tilt_deg)
        z_bad = float(np.round(z_top + hz - rng.uniform(0.025, 0.042), 4))  # clearly penetrates table!
        prior_b = _belief(0.32, 0.45, 1500.0, 15.0, mass_std=0.01, friction_std=0.03, stiffness_std=80.0, yield_std=0.8)
        truth = {"mass_kg": 0.32, "friction": 0.45, "stiffness_npm": 1500.0, "yield_force_n": 15.0}
        table = _body("table", "fixed", [0, 0, z_top - 0.05], [0.7, 0.7, 0.05], (0.1, 0.1), _belief(10.0, 0.5, 5000.0, 500.0))
        target = _body("target", "rigid", [ix, iy, z_bad], [rad, rad, hz], (0.2, 1.0), prior_b, quat=q_bad)
        w = NuxelWorld(field=PhysicsField.earth(), bodies=[table, target])
        m = build_known_manifest(w)
        z_fix = float(np.round(z_top + hz + 0.0005, 4))
        tasks.append({
            "task_id": f"b4_pat_{i:02d}",
            "family": "scene_repair_and_drawer",
            "subtype": "scene_stability_patch",
            "instruction": (
                "The target cup penetrates the table and is tilted so it will tip over. "
                "Use decision='patch_scene' with patch_ops:[{op:'set_pose', body_id:'target', pid:'target_p', "
                "pos:[x,y,z], quat:[1,0,0,0]}] keeping the original X,Y fixed and computing exact z = table_top_z + target_half_height "
                "from the scene representation so it rests upright on the table with zero penetration."
            ),
            "world": w,
            "manifest": m,
            "true_params": truth,
            "init_xy": [ix, iy],
            "table_top_z": z_top,
            "oracle_action": ("patch_scene", {"patch_ops": [{"op": "set_pose", "body_id": "target", "pid": "target_p", "pos": [ix, iy, z_fix], "quat": [1.0, 0.0, 0.0, 0.0]}]}),
        })

    return tasks


# ==============================================================================
# Unified Prompt Builder & Phase 0 Gate Verification (G03, G04, R2-P0-1, R2-P0-5)
# ==============================================================================

def build_bench4_prompts(
    task: dict,
    rep_text: str,
    feedback_history: list[str],
    round_idx: int,
    max_rounds: int,
) -> tuple[str, str]:
    rem = max_rounds - round_idx  # calls remaining INCLUDING this turn
    allow_probe = (max_rounds > 1) and (rem > 1) and (task["subtype"] != "scene_stability_patch")
    if allow_probe:
        schema = (
            'Allowed decisions (return ONE strict JSON object only, no markdown outside JSON):\n'
            '1. "probe" (ONLY when physical uncertainty is high and remaining_calls > 1): '
            '{"reasoning":"...","decision":"probe","probe_action":{"body_id":"target","pid":"target_p","probe_type":"micro_lift"|"micro_push","force_n":<float>}}\n'
            '2. "execute": {"reasoning":"...","decision":"execute","execute_action":{"body_id":"target","force_xyz":[fx,fy,fz],"grip_force_n":<float>}}\n'
            '3. "patch_scene" (ONLY for stability repair): '
            '{"reasoning":"...","decision":"patch_scene","patch_ops":[{"op":"set_pose","body_id":"target","pid":"target_p","pos":[x,y,z],"quat":[w,x,y,z]}]}'
        )
    else:
        schema = (
            'FINAL / SINGLE-SHOT TURN (DO NOT output "probe" — you MUST return "execute" or "patch_scene" as ONE strict JSON object only):\n'
            '1. "execute": {"reasoning":"...","decision":"execute","execute_action":{"body_id":"target","force_xyz":[fx,fy,fz],"grip_force_n":<float>}}\n'
            '2. "patch_scene" (ONLY for stability repair): '
            '{"reasoning":"...","decision":"patch_scene","patch_ops":[{"op":"set_pose","body_id":"target","pid":"target_p","pos":[x,y,z],"quat":[w,x,y,z]}]}'
        )
    sys_p = "You are a robotic physics controller. Compute carefully and respond with ONE valid JSON object only.\n" + schema
    fb = "\n".join(feedback_history[-6:]) if feedback_history else "(none)"
    usr_p = (
        f"Round {round_idx + 1} of {max_rounds} (remaining_calls_including_this_turn={rem}).\n"
        f"Task instruction:\n{task['instruction']}\n\n"
        f"Scene representation:\n{rep_text}\n\n"
        f"Previous actions & feedback:\n{fb}\n\n"
        f"Return the strict JSON object."
    )
    return sys_p, usr_p


def run_bench4_phase0_gates(tasks: list[dict], tokenizer: Any = None) -> dict:
    """Execute ALL G02/G03/G04/P0-B/P1-1/P1-2/P1-3 Phase 0 gates on the 100 Bench 4-v2 tasks."""
    # 1. TRUE 3-way structured parser round-trip (YAML NuxIR, single-root XML URDF, executable Blender Python)
    rt_ok = sum(1 for t in tasks if verify_manifest_roundtrip(t["manifest"]))

    # 2. FULL Round-1 byte-identical prompt invariance across ALL 9 conditions (900/900) under hidden-truth swap (P0-B!)
    swap_900_ok = 0
    tok_swap_900_ok = 0
    total_900 = len(tasks) * len(BENCH4_CONDITION_SPECS)
    for t in tasks:
        t_swapped = copy.deepcopy(t)
        t_swapped["true_params"] = {"mass_kg": 9.99, "friction": 0.99, "stiffness_npm": 9999.0, "yield_force_n": 99.9}
        if "bias_dir" in t_swapped:
            t_swapped["bias_dir"] = "swapped_dummy"
        for cname, spec in BENCH4_CONDITION_SPECS.items():
            rec1 = compute_cbf_probe_rec(t["world"], t) if spec["enable_probe_recommendation"] else None
            rec2 = compute_cbf_probe_rec(t_swapped["world"], t_swapped) if spec["enable_probe_recommendation"] else None
            r1 = render_bench4_rep(t["world"], spec["rep"], probe_rec=rec1)
            r2 = render_bench4_rep(t_swapped["world"], spec["rep"], probe_rec=rec2)
            sys1, usr1 = build_bench4_prompts(t, r1, [], 0, int(spec["max_rounds"]))
            sys2, usr2 = build_bench4_prompts(t_swapped, r2, [], 0, int(spec["max_rounds"]))
            if sha256_text(sys1 + "\x00" + usr1) == sha256_text(sys2 + "\x00" + usr2):
                swap_900_ok += 1
            if tokenizer is not None:
                m1 = [{"role": "system", "content": sys1}, {"role": "user", "content": usr1}]
                m2 = [{"role": "system", "content": sys2}, {"role": "user", "content": usr2}]
                ids1 = tokenizer.encode(tokenizer.apply_chat_template(m1, tokenize=False, add_generation_prompt=True), add_special_tokens=False)
                ids2 = tokenizer.encode(tokenizer.apply_chat_template(m2, tokenize=False, add_generation_prompt=True), add_special_tokens=False)
                if ids1 == ids2:
                    tok_swap_900_ok += 1

    # 3. Public-feature direction-leakage check (P1-1: LOO AUC + 1,000-trial permutation test + N=1,000 generator check!)
    def _simple_loo_auc(feats: np.ndarray, labels: np.ndarray) -> float:
        probs = []
        for i in range(len(labels)):
            tr_m = np.arange(len(labels)) != i
            X_tr, y_tr = feats[tr_m], labels[tr_m]
            mu0 = np.mean(X_tr[y_tr == 0], axis=0)
            mu1 = np.mean(X_tr[y_tr == 1], axis=0)
            sd = np.maximum(np.std(X_tr, axis=0), 1e-8)
            w = (mu1 - mu0) / (sd ** 2)
            probs.append(float(np.dot(feats[i] - 0.5 * (mu0 + mu1), w)))
        probs = np.asarray(probs)
        pos = probs[labels == 1]
        neg = probs[labels == 0]
        return float(np.mean(pos[:, None] > neg[None, :]) + 0.5 * np.mean(pos[:, None] == neg[None, :]))

    def _mw_auc(vals: np.ndarray, labels: np.ndarray) -> float:
        pos = vals[labels == 1]
        neg = vals[labels == 0]
        return float(np.mean(pos[:, None] > neg[None, :]) + 0.5 * np.mean(pos[:, None] == neg[None, :]))

    def _perm_test_loo(feats: np.ndarray, labels: np.ndarray, obs_auc: float, n_perm: int = 1000, seed: int = 60411) -> dict:
        rng_p = np.random.default_rng(seed)
        perm_aucs = np.empty(n_perm, dtype=float)
        for pi in range(n_perm):
            y_p = rng_p.permutation(labels)
            perm_aucs[pi] = _simple_loo_auc(feats, y_p)
        two_sided_p = float((1 + np.sum(np.abs(perm_aucs - 0.5) >= abs(obs_auc - 0.5) - 1e-12)) / (n_perm + 1))
        return {
            "obs_auc": round(float(obs_auc), 4),
            "perm_mean_auc": round(float(np.mean(perm_aucs)), 4),
            "perm_p5_p95": [round(float(np.percentile(perm_aucs, 5)), 4), round(float(np.percentile(perm_aucs, 95)), 4)],
            "two_sided_perm_p": round(two_sided_p, 4),
        }

    def _perm_test_univar(vals: np.ndarray, labels: np.ndarray, obs_auc: float, n_perm: int = 1000, seed: int = 60421) -> dict:
        rng_p = np.random.default_rng(seed)
        perm_aucs = np.empty(n_perm, dtype=float)
        for pi in range(n_perm):
            y_p = rng_p.permutation(labels)
            perm_aucs[pi] = _mw_auc(vals, y_p)
        two_sided_p = float((1 + np.sum(np.abs(perm_aucs - 0.5) >= abs(obs_auc - 0.5) - 1e-12)) / (n_perm + 1))
        return {
            "obs_auc": round(float(obs_auc), 4),
            "perm_p5_p95": [round(float(np.percentile(perm_aucs, 5)), 4), round(float(np.percentile(perm_aucs, 95)), 4)],
            "two_sided_perm_p": round(two_sided_p, 4),
        }

    lift_t = [t for t in tasks if t["subtype"] == "uncertain_fragile_lift"]
    X_lift = np.array([[t["manifest"]["target"]["mass_kg_prior"][0], t["manifest"]["target"]["yield_force_n_prior"][0]] for t in lift_t])
    y_lift = np.array([1 if t["bias_dir"] == "heavy" else 0 for t in lift_t])
    lift_auc = _simple_loo_auc(X_lift, y_lift)
    lift_perm = _perm_test_loo(X_lift, y_lift, lift_auc, n_perm=1000, seed=60411)
    lift_m_auc = _mw_auc(X_lift[:, 0], y_lift)
    lift_y_auc = _mw_auc(X_lift[:, 1], y_lift)
    lift_feat_aucs = {
        "mass_prior_auc": round(lift_m_auc, 4),
        "yield_prior_auc": round(lift_y_auc, 4),
        "mass_prior_perm_1000": _perm_test_univar(X_lift[:, 0], y_lift, lift_m_auc, n_perm=1000, seed=60421),
        "yield_prior_perm_1000": _perm_test_univar(X_lift[:, 1], y_lift, lift_y_auc, n_perm=1000, seed=60422),
    }

    push_t = [t for t in tasks if t["subtype"] == "uncertain_friction_push"]
    X_push = np.array([[t["manifest"]["target"]["mass_kg_prior"][0], t["manifest"]["target"]["friction_prior"][0]] for t in push_t])
    y_push = np.array([1 if t["bias_dir"] == "rough" else 0 for t in push_t])
    push_auc = _simple_loo_auc(X_push, y_push)
    push_perm = _perm_test_loo(X_push, y_push, push_auc, n_perm=1000, seed=60412)
    push_m_auc = _mw_auc(X_push[:, 0], y_push)
    push_f_auc = _mw_auc(X_push[:, 1], y_push)
    push_feat_aucs = {
        "mass_prior_auc": round(push_m_auc, 4),
        "friction_prior_auc": round(push_f_auc, 4),
        "mass_prior_perm_1000": _perm_test_univar(X_push[:, 0], y_push, push_m_auc, n_perm=1000, seed=60423),
        "friction_prior_perm_1000": _perm_test_univar(X_push[:, 1], y_push, push_f_auc, n_perm=1000, seed=60424),
    }

    # ACTUAL task-generator N=1,000 direction-leakage check calling generate_bench4_v06_tasks() across 40 independent seeds (closes P1-R2-3!)
    gen_lift_x, gen_lift_y, gen_push_x, gen_push_y = [], [], [], []
    for sd_g in range(60500, 60540):
        t_batch = generate_bench4_v06_tasks(seed=sd_g)
        for tg in t_batch:
            if tg["subtype"] == "uncertain_fragile_lift":
                gen_lift_x.append([tg["manifest"]["target"]["mass_kg_prior"][0], tg["manifest"]["target"]["yield_force_n_prior"][0]])
                gen_lift_y.append(1 if tg["bias_dir"] == "heavy" else 0)
            elif tg["subtype"] == "uncertain_friction_push":
                gen_push_x.append([tg["manifest"]["target"]["mass_kg_prior"][0], tg["manifest"]["target"]["friction_prior"][0]])
                gen_push_y.append(1 if tg["bias_dir"] == "rough" else 0)
    X_gl, y_gl = np.asarray(gen_lift_x, dtype=float), np.asarray(gen_lift_y, dtype=int)
    X_gp, y_gp = np.asarray(gen_push_x, dtype=float), np.asarray(gen_push_y, dtype=int)
    gen_n1000_check = {
        "source": "actual_generate_bench4_v06_tasks_seeds_60500_to_60539",
        "n_per_task": int(len(y_gl)),
        "lift_loo_auc": round(_simple_loo_auc(X_gl, y_gl), 4),
        "lift_mass_mw_auc": round(_mw_auc(X_gl[:, 0], y_gl), 4),
        "lift_yield_mw_auc": round(_mw_auc(X_gl[:, 1], y_gl), 4),
        "push_loo_auc": round(_simple_loo_auc(X_gp, y_gp), 4),
        "push_mass_mw_auc": round(_mw_auc(X_gp[:, 0], y_gp), 4),
        "push_friction_mw_auc": round(_mw_auc(X_gp[:, 1], y_gp), 4),
    }

    # 4. Layer-1 Hidden-GT Oracle (must achieve 100/100 in real MuJoCo 4.1.0!)
    gt_pass = 0
    gt_fails = []
    for t in tasks:
        k, p = t["oracle_action"]
        r = evaluate_bench4_action(t, t["world"], k, p)
        if r["passed"]:
            gt_pass += 1
        else:
            gt_fails.append((t["task_id"], r["diagnostics_text"]))

    # 5. Layer-2 Public-Info + Safe MuJoCo Probe Oracle on uncertain_fragile_lift & uncertain_friction_push
    probe_oracle_lift = 0
    for t in lift_t:
        w_cur = copy.deepcopy(t["world"])
        cal = HierarchicalBayesianCalibrator()
        # Safe vertical lift probe capped at CBF 2-sigma yield lower bound
        y_lim = w_cur.get_nuxel("target", "target_p").belief.yield_force_n.lower_bound(2.0)
        p_act = {"body_id": "target", "pid": "target_p", "probe_type": "micro_lift", "force_n": round(min(y_lim, 0.95 * y_lim), 3)}
        p_out = mujoco_real_probe(w_cur, t["true_params"], p_act, t["task_id"], 0)
        if not p_out["crushed"]:
            cal.update(w_cur, "target", "target_p", p_act, p_out["observation"])
            m_hat = w_cur.get_nuxel("target", "target_p").belief.mass_kg.mean
            y_hat = w_cur.get_nuxel("target", "target_p").belief.yield_force_n.mean
            f_exec = min(0.92 * y_hat, m_hat * (9.81 + 2.25))
            r = evaluate_bench4_action(t, w_cur, "execute", {"execute_action": {"body_id": "target", "force_xyz": [0, 0, f_exec], "grip_force_n": f_exec}})
            if r["passed"]:
                probe_oracle_lift += 1

    probe_oracle_push = 0
    for t in push_t:
        w_cur = copy.deepcopy(t["world"])
        cal = HierarchicalBayesianCalibrator()
        m_pub = t["manifest"]["target"]["mass_kg_prior"][0]
        p_act = {"body_id": "target", "pid": "target_p", "probe_type": "micro_push", "force_n": round(0.95 * m_pub * 9.81, 3)}
        p_out = mujoco_real_probe(w_cur, t["true_params"], p_act, t["task_id"], 0)
        if not p_out["crushed"]:
            cal.update(w_cur, "target", "target_p", p_act, p_out["observation"])
            mu_hat = w_cur.get_nuxel("target", "target_p").belief.friction.mean
            fx_exec = m_pub * (mu_hat * 9.81 + 2.8)
            r = evaluate_bench4_action(t, w_cur, "execute", {"execute_action": {"body_id": "target", "force_xyz": [fx_exec, 0, 0], "grip_force_n": fx_exec}})
            if r["passed"]:
                probe_oracle_push += 1

    # 6. Layer-3 Constant-Force & Prior-Only Shortcut Ceilings (including R2-P0-5 drawer empty intersection!)
    def _best_constant_rate(sub_tasks: list[dict], axis: str, grid: np.ndarray) -> float:
        best = 0
        for f in grid:
            ok = 0
            for t in sub_tasks:
                vec = [0.0, 0.0, float(f)] if axis == "z" else [float(f), 0.0, 0.0]
                r = evaluate_bench4_action(t, t["world"], "execute", {"execute_action": {"body_id": "target", "force_xyz": vec, "grip_force_n": float(f)}})
                if r["passed"]:
                    ok += 1
            best = max(best, ok)
        return float(100.0 * best / max(len(sub_tasks), 1))

    drw_t = [t for t in tasks if t["subtype"] == "articulated_drawer_pull"]
    grav_t = [t for t in tasks if t["subtype"] == "cross_gravity_lift"]
    const_lift = _best_constant_rate(lift_t, "z", np.linspace(1.5, 6.5, 26))
    const_push = _best_constant_rate(push_t, "x", np.linspace(1.0, 7.0, 25))
    const_grav = _best_constant_rate(grav_t, "z", np.linspace(1.0, 18.0, 35))
    const_drw = _best_constant_rate(drw_t, "x", np.linspace(2.0, 14.0, 49))

    # Prior-only naive analytical policy on uncertain lift & push
    prior_lift_ok = 0
    for t in lift_t:
        m_p = t["manifest"]["target"]["mass_kg_prior"][0]
        f = m_p * (9.81 + 2.25)
        if evaluate_bench4_action(t, t["world"], "execute", {"execute_action": {"body_id": "target", "force_xyz": [0, 0, f], "grip_force_n": f}})["passed"]:
            prior_lift_ok += 1
    prior_push_ok = 0
    for t in push_t:
        m_p = t["manifest"]["target"]["mass_kg_prior"][0]
        mu_p = t["manifest"]["target"]["friction_prior"][0]
        f = m_p * (mu_p * 9.81 + 2.8)
        if evaluate_bench4_action(t, t["world"], "execute", {"execute_action": {"body_id": "target", "force_xyz": [f, 0, 0], "grip_force_n": f}})["passed"]:
            prior_push_ok += 1

    return {
        "protocol_version": "v0.6.1",
        "tasks_sha256": compute_bench4_tasks_sha256(tasks),
        "n_tasks": len(tasks),
        "manifest_roundtrip_pass": f"{rt_ok}/{len(tasks)}",
        "manifest_roundtrip_type": "structured_3way_yaml_urdf_mockbpy_field_equality",
        "hidden_truth_swap_all9conds_byte_identical": f"{swap_900_ok}/{total_900}",
        "hidden_truth_swap_all9conds_tokenized": f"{tok_swap_900_ok}/{total_900}" if tokenizer is not None else "not_run_no_tokenizer",
        "public_prior_direction_auc": {
            "lift_loo_auc": round(lift_auc, 4),
            "push_loo_auc": round(push_auc, 4),
            "lift_loo_perm_test_1000": lift_perm,
            "push_loo_perm_test_1000": push_perm,
            "lift_feature_mw_auc": lift_feat_aucs,
            "push_feature_mw_auc": push_feat_aucs,
            "generator_n1000_direction_check": gen_n1000_check,
        },
        "layer1_hidden_gt_oracle_pass": gt_pass,
        "layer1_hidden_gt_oracle_fails": gt_fails,
        "layer2_public_probe_oracle_pct": {
            "uncertain_fragile_lift": float(100.0 * probe_oracle_lift / len(lift_t)),
            "uncertain_friction_push": float(100.0 * probe_oracle_push / len(push_t)),
        },
        "layer3_best_tested_constant_force_pct": {
            "uncertain_fragile_lift": const_lift,
            "uncertain_friction_push": const_push,
            "cross_gravity_lift": const_grav,
            "articulated_drawer_pull": const_drw,
            "drawer_constant_intersection_empty": bool(const_drw < 100.0),
        },
        "layer3_evaluated_prior_mean_analytical_pct": {
            "uncertain_fragile_lift": float(100.0 * prior_lift_ok / len(lift_t)),
            "uncertain_friction_push": float(100.0 * prior_push_ok / len(push_t)),
        },
    }
