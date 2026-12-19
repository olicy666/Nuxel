"""Bidirectional URDF bridge (`compile_to_urdf` / `load_from_urdf`) for ROS, Isaac Lab, PyBullet & Gazebo."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET

import numpy as np

from ..bridges.mujoco_bridge import (
    _body_frame_quat,
    _geom_type,
    _inertia,
    _net_com_world,
    _quat_multiply,
    _regime_rgba,
)
from ..field import PhysicsField
from ..interactions import JointEdge
from ..primitives import (
    GaussianParam,
    MaterialBelief,
    Nuxel,
    NuxelBody,
    quat_normalize,
    quat_to_rotmat,
    rotmat_to_quat,
)
from ..world import NuxelWorld


def _fmt(vals) -> str:
    return " ".join(f"{float(v):.6g}" for v in np.asarray(vals).reshape(-1))


def _quat_to_rpy(quat: np.ndarray) -> tuple[float, float, float]:
    """Convert unit quaternion [w, x, y, z] to URDF extrinsic XYZ roll-pitch-yaw radians."""
    R = quat_to_rotmat(quat_normalize(quat))
    sy = -float(np.clip(R[2, 0], -1.0, 1.0))
    pitch = math.asin(sy)
    if abs(math.cos(pitch)) > 1e-6:
        roll = math.atan2(R[2, 1], R[2, 2])
        yaw = math.atan2(R[1, 0], R[0, 0])
    else:
        roll = math.atan2(-R[1, 2], R[1, 1])
        yaw = 0.0
    return roll, pitch, yaw


def _rpy_to_quat(rpy: tuple[float, float, float]) -> np.ndarray:
    """Convert URDF roll-pitch-yaw radians to unit quaternion [w, x, y, z]."""
    r, p, y = [float(v) for v in rpy]
    cr, sr = math.cos(r * 0.5), math.sin(r * 0.5)
    cp, sp = math.cos(p * 0.5), math.sin(p * 0.5)
    cy, sy = math.cos(y * 0.5), math.sin(y * 0.5)
    return quat_normalize(np.array([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ], dtype=float))


def compile_to_urdf(world: NuxelWorld, robot_name: str = "nuxel_world") -> str:
    """Compile a `NuxelWorld` into a clean, valid URDF XML document (with joints, inertials & materials)."""
    robot = ET.Element("robot", name=str(robot_name))
    ET.SubElement(robot, "link", name="world")

    # Map child_body_id -> JointEdge
    child_joints: dict[str, JointEdge] = {}
    for edge in world.interactions:
        if isinstance(edge, JointEdge):
            child_id = edge.pair[1].split(".", 1)[0]
            child_joints[child_id] = edge

    body_origins: dict[str, np.ndarray] = {}
    body_quats: dict[str, np.ndarray] = {}
    for body in world.bodies:
        if body.regime == "fluid" and body.container_id:
            continue
        if not body.nuxels:
            continue
        com_w = _net_com_world(body)
        edge_for_body = child_joints.get(body.id)
        # Standard URDF semantics: link origin sits at the revolute joint pivot `anchor` when non-zero!
        if (
            edge_for_body is not None
            and edge_for_body.joint_type == "revolute"
            and float(np.linalg.norm(edge_for_body.anchor)) > 1e-6
        ):
            origin = np.asarray(edge_for_body.anchor, dtype=float)
        else:
            origin = com_w
        q_frame = _body_frame_quat(body) if body.regime != "fixed" else np.array([1.0, 0.0, 0.0, 0.0])
        R_body = quat_to_rotmat(q_frame)
        body_origins[body.id] = origin
        body_quats[body.id] = q_frame

        link = ET.SubElement(robot, "link", name=body.id)
        mass = max(float(body.total_mass_belief().mean), 1e-4)
        diag_i, inert_quat = _inertia(body, mass)
        # _inertia() returns principal axes relative to _body_frame_quat(body); for fixed links whose URDF link frame
        # is world-aligned (identity), rotate inertial orientation into the world-aligned link frame!
        if body.regime == "fixed":
            inert_quat = quat_normalize(_quat_multiply(_body_frame_quat(body), inert_quat))
        inert = ET.SubElement(link, "inertial")
        inert_rel = R_body.T @ (com_w - origin)
        ET.SubElement(inert, "origin", xyz=_fmt(inert_rel), rpy=_fmt(_quat_to_rpy(inert_quat)))
        ET.SubElement(inert, "mass", value=f"{mass:.6g}")
        ET.SubElement(
            inert,
            "inertia",
            ixx=f"{diag_i[0]:.6g}",
            ixy="0",
            ixz="0",
            iyy=f"{diag_i[1]:.6g}",
            iyz="0",
            izz=f"{diag_i[2]:.6g}",
        )
        prim_solid = next((p for p in body.nuxels if p.sign >= 0), body.nuxels[0])
        mu_link = float(prim_solid.belief.friction.mean)
        if abs(mu_link - 0.5) > 1e-4:
            c_el = ET.SubElement(link, "contact")
            ET.SubElement(c_el, "lateral_friction", value=f"{mu_link:.4g}")

        rgba = _regime_rgba(body.regime)
        for p in body.nuxels:
            if p.sign < 0:
                continue
            kind, dims = _geom_type(p)
            rel_pos = R_body.T @ (np.asarray(p.pos, dtype=float) - origin)
            rel_R = R_body.T @ quat_to_rotmat(p.quat)
            rel_rpy = _quat_to_rpy(rotmat_to_quat(rel_R))

            for tag in ("visual", "collision"):
                el = ET.SubElement(link, tag, name=f"{body.id}_{p.pid}_{tag}")
                ET.SubElement(el, "origin", xyz=_fmt(rel_pos), rpy=_fmt(rel_rpy))
                geom = ET.SubElement(el, "geometry")
                if kind == "box":
                    ET.SubElement(geom, "box", size=_fmt(2.0 * np.asarray(dims)))
                elif kind == "cylinder":
                    ET.SubElement(geom, "cylinder", radius=f"{dims[0]:.6g}", length=f"{2.0 * dims[1]:.6g}")
                else:
                    r_eq = float((dims[0] * dims[1] * dims[2]) ** (1.0 / 3.0))
                    ET.SubElement(geom, "sphere", radius=f"{r_eq:.6g}")
                if tag == "visual":
                    mat = ET.SubElement(el, "material", name=f"mat_{body.id}_{p.pid}")
                    ET.SubElement(mat, "color", rgba=rgba)

    # Emit URDF joints connecting every body to its parent link (or world)
    for body in world.bodies:
        if body.id not in body_origins:
            continue
        origin = body_origins[body.id]
        q_frame = body_quats[body.id]
        edge = child_joints.get(body.id)
        if edge is not None:
            parent_id = edge.pair[0].split(".", 1)[0]
            if parent_id not in body_origins:
                parent_id = "world"
            p_orig = body_origins.get(parent_id, np.zeros(3))
            p_quat = body_quats.get(parent_id, np.array([1.0, 0.0, 0.0, 0.0]))
            R_p = quat_to_rotmat(p_quat)
            rel_xyz = R_p.T @ (origin - p_orig)
            rel_rpy = _quat_to_rpy(rotmat_to_quat(R_p.T @ quat_to_rotmat(q_frame)))
            jtype = "prismatic" if edge.joint_type == "prismatic" else ("fixed" if edge.joint_type == "locked" else "revolute")
            j_el = ET.SubElement(robot, "joint", name=edge.eid, type=jtype)
            ET.SubElement(j_el, "parent", link=parent_id)
            ET.SubElement(j_el, "child", link=body.id)
            ET.SubElement(j_el, "origin", xyz=_fmt(rel_xyz), rpy=_fmt(rel_rpy))
            if jtype != "fixed":
                ax_local = quat_to_rotmat(q_frame).T @ np.asarray(edge.axis, dtype=float)
                ax_norm = float(np.linalg.norm(ax_local))
                ax_local = ax_local / ax_norm if ax_norm > 1e-12 else np.array([1.0, 0.0, 0.0])
                ET.SubElement(j_el, "axis", xyz=_fmt(ax_local))
                ET.SubElement(
                    j_el,
                    "limit",
                    lower=f"{float(edge.limits[0]):.6g}",
                    upper=f"{float(edge.limits[1]):.6g}",
                    effort="100",
                    velocity="2.0",
                )
                ET.SubElement(
                    j_el,
                    "dynamics",
                    damping=f"{float(edge.damping_belief.mean):.6g}",
                    friction=f"{float(edge.static_friction_belief.mean):.6g}",
                )
        else:
            jtype = "fixed" if body.regime == "fixed" else "floating"
            j_el = ET.SubElement(robot, "joint", name=f"j_{body.id}_world", type=jtype)
            ET.SubElement(j_el, "parent", link="world")
            ET.SubElement(j_el, "child", link=body.id)
            ET.SubElement(j_el, "origin", xyz=_fmt(origin), rpy=_fmt(_quat_to_rpy(q_frame)))

    ET.indent(robot, space="  ")
    return '<?xml version="1.0" encoding="utf-8"?>\n' + ET.tostring(robot, encoding="unicode") + "\n"


def load_from_urdf(urdf_xml: str, gravity_mps2: tuple[float, float, float] = (0.0, 0.0, -9.81)) -> NuxelWorld:
    """Parse a URDF XML string into a `NuxelWorld` (preserving geometry, masses, and prismatic/revolute joints)."""
    root = ET.fromstring(urdf_xml)
    if root.tag != "robot":
        raise ValueError(f"Expected <robot> root element, got <{root.tag}>")

    def _parse_vec(raw: str | None, default=(0.0, 0.0, 0.0)) -> np.ndarray:
        if not raw:
            return np.asarray(default, dtype=float)
        return np.array([float(x) for x in raw.strip().split()], dtype=float)

    joints_by_child: dict[str, dict] = {}
    for j_el in root.findall("joint"):
        parent_el = j_el.find("parent")
        child_el = j_el.find("child")
        if parent_el is None or child_el is None:
            continue
        orig_el = j_el.find("origin")
        ax_el = j_el.find("axis")
        lim_el = j_el.find("limit")
        dyn_el = j_el.find("dynamics")
        joints_by_child[child_el.get("link", "")] = {
            "name": j_el.get("name", f"j_{len(joints_by_child)}"),
            "type": j_el.get("type", "fixed"),
            "parent": parent_el.get("link", "world"),
            "xyz": _parse_vec(orig_el.get("xyz") if orig_el is not None else None),
            "rpy": _parse_vec(orig_el.get("rpy") if orig_el is not None else None),
            "axis": _parse_vec(ax_el.get("xyz") if ax_el is not None else None, (1.0, 0.0, 0.0)),
            "lower": float(lim_el.get("lower", "0.0")) if lim_el is not None else 0.0,
            "upper": float(lim_el.get("upper", "0.2")) if lim_el is not None else 0.2,
            "damping": float(dyn_el.get("damping", "1.0")) if dyn_el is not None else 1.0,
            "friction": float(dyn_el.get("friction", "0.5")) if dyn_el is not None else 0.5,
        }

    # Resolve world pose of each link via kinematic tree traversal
    link_pose: dict[str, tuple[np.ndarray, np.ndarray]] = {"world": (np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]))}

    def _world_pose(lname: str, depth: int = 0) -> tuple[np.ndarray, np.ndarray]:
        if lname in link_pose:
            return link_pose[lname]
        if depth > 64 or lname not in joints_by_child:
            pose = (np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]))
            link_pose[lname] = pose
            return pose
        j = joints_by_child[lname]
        p_pos, p_q = _world_pose(j["parent"], depth + 1)
        R_p = quat_to_rotmat(p_q)
        w_pos = p_pos + R_p @ j["xyz"]
        R_loc = quat_to_rotmat(_rpy_to_quat(tuple(j["rpy"])))
        w_q = rotmat_to_quat(R_p @ R_loc)
        link_pose[lname] = (w_pos, w_q)
        return w_pos, w_q

    bodies: list[NuxelBody] = []
    valid_link_ids: set[str] = set()
    for link in root.findall("link"):
        lname = link.get("name", "")
        if not lname or lname == "world":
            continue
        geoms = link.findall("collision") or link.findall("visual")
        if not geoms:
            continue
        w_pos, w_q = _world_pose(lname)
        R_w = quat_to_rotmat(w_q)

        inert_el = link.find("inertial")
        mass_el = inert_el.find("mass") if inert_el is not None else None
        total_mass = max(float(mass_el.get("value", "1.0")) if mass_el is not None else 1.0, 0.01)
        contact_el = link.find("contact")
        lat_fric_el = contact_el.find("lateral_friction") if contact_el is not None else None
        link_mu = float(lat_fric_el.get("value", "0.5")) if lat_fric_el is not None else 0.5
        link_mu = float(np.clip(link_mu, 0.01, 5.0))
        inert_orig_el = inert_el.find("origin") if inert_el is not None else None
        inert_com_local = _parse_vec(inert_orig_el.get("xyz") if inert_orig_el is not None else None)
        inert_com_world = w_pos + R_w @ inert_com_local
        jinfo = joints_by_child.get(lname)
        if jinfo is None or (jinfo["type"] == "fixed" and jinfo["parent"] == "world"):
            regime = "fixed"
        elif jinfo["type"] in ("prismatic", "revolute") or (jinfo["type"] == "fixed" and jinfo["parent"] != "world"):
            regime = "articulated"
        else:
            regime = "rigid"

        # Weight multi-geom mass proportionally to geometric volume so body CoM is accurately preserved!
        raw_shapes: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, list[float], float]] = []
        for g_idx, g_wrap in enumerate(geoms):
            g_el = g_wrap.find("geometry")
            if g_el is None:
                continue
            orig_el = g_wrap.find("origin")
            g_xyz = _parse_vec(orig_el.get("xyz") if orig_el is not None else None)
            g_rpy = _parse_vec(orig_el.get("rpy") if orig_el is not None else None)
            p_world = w_pos + R_w @ g_xyz
            q_world = rotmat_to_quat(R_w @ quat_to_rotmat(_rpy_to_quat(tuple(g_rpy))))

            box = g_el.find("box")
            cyl = g_el.find("cylinder")
            sph = g_el.find("sphere")
            if box is not None:
                full = _parse_vec(box.get("size"), (0.1, 0.1, 0.1))
                size = np.maximum(0.5 * full, 1e-3)
                eps = [0.15, 0.15]
                vol = float(8.0 * size[0] * size[1] * size[2])
            elif cyl is not None:
                r = max(float(cyl.get("radius", "0.05")), 1e-3)
                h = max(0.5 * float(cyl.get("length", "0.1")), 1e-3)
                size = np.array([r, r, h], dtype=float)
                eps = [0.15, 1.0]
                vol = float(math.pi * r * r * 2.0 * h)
            elif sph is not None:
                r = max(float(sph.get("radius", "0.05")), 1e-3)
                size = np.array([r, r, r], dtype=float)
                eps = [1.0, 1.0]
                vol = float((4.0 / 3.0) * math.pi * r**3)
            else:
                continue
            raw_shapes.append((g_idx, p_world, q_world, size, eps, max(vol, 1e-9)))

        tot_vol = sum(item[5] for item in raw_shapes) or 1.0
        nuxels: list[Nuxel] = []
        for g_idx, p_world, q_world, size, eps, vol in raw_shapes:
            per_mass = total_mass * (vol / tot_vol)
            belief = MaterialBelief(
                mass_kg=GaussianParam(per_mass, 0.1 * per_mass),
                friction=GaussianParam(link_mu, 0.1 * link_mu),
                stiffness_npm=GaussianParam(30000.0, 3000.0),
                damping_ratio=GaussianParam(0.6, 0.05),
                yield_force_n=GaussianParam(100.0, 10.0),
            )
            nuxels.append(Nuxel(f"p{g_idx}", p_world, q_world, size, eps, belief=belief))

        # Preserve <inertial><origin xyz="..."/> CoM offset faithfully on URDF round-trip!
        if nuxels and inert_el is not None:
            geom_com = sum(nx.belief.mass_kg.mean * nx.pos for nx in nuxels) / max(total_mass, 1e-9)
            if float(np.linalg.norm(inert_com_world - geom_com)) > 1e-3:
                solved_existing = False
                if len(nuxels) == 2:
                    d01 = nuxels[1].pos - nuxels[0].pos
                    d01_n2 = float(np.dot(d01, d01))
                    if d01_n2 > 1e-8:
                        t_seg = float(np.dot(inert_com_world - nuxels[0].pos, d01)) / d01_n2
                        proj_err = float(np.linalg.norm((nuxels[0].pos + t_seg * d01) - inert_com_world))
                        if 0.01 <= t_seg <= 0.99 and proj_err <= 2e-3:
                            m0 = total_mass * (1.0 - t_seg)
                            m1 = total_mass * t_seg
                            nuxels[0].belief.mass_kg = GaussianParam(m0, 0.1 * m0)
                            nuxels[1].belief.mass_kg = GaussianParam(m1, 0.1 * m1)
                            solved_existing = True
                if not solved_existing:
                    # Spawn balanced internal ballast so total mass and exact CoM match <inertial>
                    d_vec = inert_com_world - geom_com
                    d_norm = float(np.linalg.norm(d_vec))
                    p0 = nuxels[0]
                    max_reach = max(float(np.max(p0.size)) * 0.85, d_norm * 1.05, 0.01)
                    f_bal = float(np.clip(d_norm / max_reach, 0.40, 0.92))
                    bal_pos = geom_com + d_vec / f_bal
                    for nx in nuxels:
                        m_new = nx.belief.mass_kg.mean * (1.0 - f_bal)
                        nx.belief.mass_kg = GaussianParam(m_new, 0.1 * m_new)
                    m_bal = total_mass * f_bal
                    bal_size = np.maximum(0.25 * p0.size, 0.005)
                    bal_bel = MaterialBelief(
                        mass_kg=GaussianParam(m_bal, 0.1 * m_bal),
                        friction=GaussianParam(0.5, 0.05),
                        stiffness_npm=GaussianParam(60000.0, 6000.0),
                        damping_ratio=GaussianParam(0.6, 0.05),
                        yield_force_n=GaussianParam(120.0, 12.0),
                    )
                    nuxels.append(Nuxel("p_ballast", bal_pos, p0.quat.copy(), bal_size, [0.15, 0.15], belief=bal_bel, level=1, parent_pid=p0.pid))

        if nuxels:
            bodies.append(NuxelBody(id=lname, regime=regime, nuxels=nuxels))
            valid_link_ids.add(lname)

    interactions: list = []
    for child_id, jinfo in joints_by_child.items():
        is_locked_pair = (jinfo["type"] == "fixed" and jinfo["parent"] != "world")
        if jinfo["type"] not in ("prismatic", "revolute") and not is_locked_pair:
            continue
        if child_id not in valid_link_ids:
            continue
        parent_id = jinfo["parent"]
        if parent_id not in valid_link_ids:
            # Attach to first fixed body if URDF parent was abstract "world"
            fixed_b = next((b.id for b in bodies if b.regime == "fixed"), None)
            if fixed_b is None or fixed_b == child_id:
                continue
            parent_id = fixed_b
        c_pos, c_q = _world_pose(child_id)
        ax_w = quat_to_rotmat(c_q) @ jinfo["axis"]
        ax_w = ax_w / max(float(np.linalg.norm(ax_w)), 1e-12)
        child_body = next(b for b in bodies if b.id == child_id)
        com_child = child_body.com_world()
        anchor_w = c_pos.copy() if (jinfo["type"] == "revolute" and float(np.linalg.norm(c_pos - com_child)) > 1e-4) else np.zeros(3)
        interactions.append(
            JointEdge(
                eid=jinfo["name"],
                pair=(f"{parent_id}.p0", f"{child_id}.p0"),
                joint_type="locked" if is_locked_pair else jinfo["type"],
                axis=ax_w,
                anchor=anchor_w,
                limits=(0.0, 0.0) if is_locked_pair else (jinfo["lower"], jinfo["upper"]),
                damping_belief=GaussianParam(max(jinfo["damping"], 0.0), 0.1 * max(jinfo["damping"], 0.0)),
                static_friction_belief=GaussianParam(max(jinfo["friction"], 0.0), 0.1 * max(jinfo["friction"], 0.0)),
            )
        )

    return NuxelWorld(field=PhysicsField(gravity_mps2=gravity_mps2), bodies=bodies, interactions=interactions)
