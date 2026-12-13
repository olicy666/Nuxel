"""MuJoCo XML compilation and optional rollout verification."""

from __future__ import annotations

import copy
import os
import xml.etree.ElementTree as ET

import numpy as np

from ..interactions import JointEdge
from ..primitives import quat_to_rotmat
from ..world import PhyselWorld


def _fmt(values) -> str:
    return " ".join(f"{float(value):.9g}" for value in np.asarray(values).reshape(-1))


def _quat_conjugate(quat):
    value = np.asarray(quat, dtype=float)
    return np.array([value[0], -value[1], -value[2], -value[3]])


def _quat_multiply(left, right):
    w1, x1, y1, z1 = np.asarray(left, dtype=float)
    w2, x2, y2, z2 = np.asarray(right, dtype=float)
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def _regime_rgba(regime: str) -> str:
    return {
        "fixed": "0.35 0.38 0.44 1",
        "rigid": "0.20 0.45 0.72 1",
        "elastoplastic": "0.85 0.32 0.24 1",
        "articulated": "0.88 0.58 0.14 1",
        "granular": "0.68 0.58 0.42 1",
        "fluid": "0.15 0.72 0.88 0.55",
    }.get(regime, "0.55 0.55 0.55 1")


def _geom_type(physel):
    e1, e2 = physel.eps
    ax, ay, az = physel.size
    if e1 < 0.4 and e2 < 0.4:
        return "box", [ax, ay, az]
    if e1 < 0.4 and e2 >= 0.7:
        return "cylinder", [0.5 * (ax + ay), az]
    return "ellipsoid", [ax, ay, az]


def _body_joint(world, body):
    for interaction in world.interactions:
        if not isinstance(interaction, JointEdge):
            continue
        body_ids = {item.split(".", 1)[0] for item in interaction.pair}
        if body.id in body_ids:
            return interaction
    return None


def _net_com_world(body):
    """Signed-volume net center of mass accounting for eccentric CSG cavities."""
    solids = [p for p in body.physels if p.sign >= 0]
    cavs = [p for p in body.physels if p.sign < 0]
    if not cavs:
        return np.asarray(body.com_world(), dtype=float)
    pos_v = sum(p.volume_estimate() for p in solids)
    neg_v = sum(p.volume_estimate() for p in cavs)
    net_v = pos_v - neg_v
    if net_v <= 0.1 * max(pos_v, 1e-12):
        return np.asarray(body.com_world(), dtype=float)
    weighted = sum((1.0 if p.sign >= 0 else -1.0) * p.volume_estimate() * np.asarray(p.pos, dtype=float) for p in body.physels)
    return weighted / net_v


def _inertia(body, mass):
    """Oriented composite inertia with signed-volume net COM, eps-aware factor, and parallel-axis theorem."""
    solids = [p for p in body.physels if p.sign >= 0]
    if not solids:
        return [max(1e-6, mass * 1e-3)] * 3
    com = _net_com_world(body)
    pos_vol = sum(p.volume_estimate() for p in solids)
    neg_vol = sum(p.volume_estimate() for p in body.physels if p.sign < 0)
    net_vol = max(pos_vol - neg_vol, 0.1 * pos_vol, 1e-12)
    density = max(float(mass), 1e-9) / net_vol
    I_total = np.zeros((3, 3), dtype=float)
    for p in body.physels:
        m_i = density * p.volume_estimate() * (1.0 if p.sign >= 0 else -1.0)
        ax, ay, az = np.asarray(p.size, dtype=float)
        # Smooth analytical superquadric inertia factor: 1/3 at box (eps=0), 1/5 at ellipsoid (eps=1)
        f_xy = float(np.clip(1.0 / 3.0 - (2.0 / 15.0) * p.eps[1], 0.15, 0.35))
        f_z = float(np.clip(1.0 / 3.0 - (2.0 / 15.0) * p.eps[0], 0.15, 0.35))
        I_loc = np.diag([
            m_i * (f_xy * ay * ay + f_z * az * az),
            m_i * (f_xy * ax * ax + f_z * az * az),
            m_i * (f_xy * (ax * ax + ay * ay)),
        ])
        R = quat_to_rotmat(p.quat)
        r = np.asarray(p.pos, dtype=float) - com
        I_world = R @ I_loc @ R.T + m_i * (float(np.dot(r, r)) * np.eye(3) - np.outer(r, r))
        I_total += I_world
    frame_rot = quat_to_rotmat(solids[0].quat)
    I_body = frame_rot.T @ I_total @ frame_rot
    diag = np.diag(I_body)
    floor = max(1e-6, float(mass) * 1e-5)
    ix, iy, iz = [float(max(v, floor)) for v in diag]
    # Enforce exact rigid-body triangle inequality (I_a + I_b >= I_c) required by MuJoCo
    total_i = ix + iy + iz
    max_i = max(ix, iy, iz)
    if 2.0 * max_i > total_i:
        bump = 0.55 * (2.0 * max_i - total_i) + 1e-8
        if ix == max_i:
            iy += bump
            iz += bump
        elif iy == max_i:
            ix += bump
            iz += bump
        else:
            ix += bump
            iy += bump
    return [ix, iy, iz]


def compile_to_mujoco_xml(
    world: PhyselWorld,
    timestep: float = 0.002,
    include_floor: bool = False,
) -> str:
    """Compile a PhysIR world into a self-contained MuJoCo XML string."""
    root = ET.Element("mujoco", model="physel3d")
    ET.SubElement(root, "compiler", balanceinertia="true")
    ET.SubElement(root, "option", gravity=_fmt(world.field.gravity_mps2),
                  timestep=f"{float(timestep):.9g}", integrator="implicitfast")
    asset = ET.SubElement(root, "asset")
    ET.SubElement(asset, "texture", name="sky", type="skybox", builtin="gradient",
                  rgb1="0.35 0.55 0.80", rgb2="0.05 0.08 0.15", width="512", height="512")
    ET.SubElement(asset, "texture", name="checker", type="2d", builtin="checker",
                  rgb1="0.15 0.15 0.15", rgb2="0.25 0.25 0.25", width="512", height="512")
    ET.SubElement(asset, "material", name="floor_mat", texture="checker", texrepeat="8 8",
                  reflectance="0.1")
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", offwidth="640", offheight="480")
    worldbody = ET.SubElement(root, "worldbody")
    ET.SubElement(worldbody, "light", pos="0.5 -1.0 2.5", dir="-0.2 0.4 -1")
    ET.SubElement(worldbody, "camera", name="main_cam", pos="0.75 -0.75 0.55",
                  xyaxes="0.707 0.707 0 -0.35 0.35 0.87")
    if include_floor:
        ET.SubElement(worldbody, "geom", name="floor", type="plane", pos="0 0 0",
                      size="10 10 0.1", material="floor_mat", friction="0.8 0.005 0.0001")

    fluid_mass = {}
    for body in world.bodies:
        if body.regime == "fluid" and body.container_id:
            fluid_mass[body.container_id] = fluid_mass.get(body.container_id, 0.0) + body.total_mass_belief().mean

    for body in world.bodies:
        if body.regime == "fluid" and body.container_id:
            continue
        if not body.physels:
            continue
        origin = _net_com_world(body)
        dynamic = body.regime != "fixed"
        joint = _body_joint(world, body) if body.regime == "articulated" else None
        if dynamic:
            frame_quat = body.physels[0].quat
            node = ET.SubElement(worldbody, "body", name=body.id, pos=_fmt(origin), quat=_fmt(frame_quat))
            mass = body.total_mass_belief().mean + fluid_mass.get(body.id, 0.0)
            ET.SubElement(node, "inertial", pos="0 0 0", mass=f"{mass:.9g}",
                          diaginertia=_fmt(_inertia(body, mass)))
            if joint is not None:
                jtype = "slide" if joint.joint_type == "prismatic" else "hinge"
                ET.SubElement(node, "joint", name=joint.eid, type=jtype, axis=_fmt(joint.axis),
                              limited="true", range=_fmt(joint.limits),
                              damping=f"{joint.damping_belief.mean:.9g}",
                              frictionloss=f"{joint.static_friction_belief.mean:.9g}")
            else:
                ET.SubElement(node, "freejoint", name=f"fj_{body.id}")
        else:
            node = worldbody
            frame_quat = np.array([1.0, 0.0, 0.0, 0.0])
        for physel in body.physels:
            if physel.sign < 0:
                # Subtractive CSG cavities carve inertial void above; never emit solid collision geoms for cavities
                continue
            kind, size = _geom_type(physel)
            if dynamic:
                frame_rotation = np.array([
                    [1 - 2 * (frame_quat[2] ** 2 + frame_quat[3] ** 2),
                     2 * (frame_quat[1] * frame_quat[2] - frame_quat[3] * frame_quat[0]),
                     2 * (frame_quat[1] * frame_quat[3] + frame_quat[2] * frame_quat[0])],
                    [2 * (frame_quat[1] * frame_quat[2] + frame_quat[3] * frame_quat[0]),
                     1 - 2 * (frame_quat[1] ** 2 + frame_quat[3] ** 2),
                     2 * (frame_quat[2] * frame_quat[3] - frame_quat[1] * frame_quat[0])],
                    [2 * (frame_quat[1] * frame_quat[3] - frame_quat[2] * frame_quat[0]),
                     2 * (frame_quat[2] * frame_quat[3] + frame_quat[1] * frame_quat[0]),
                     1 - 2 * (frame_quat[1] ** 2 + frame_quat[2] ** 2)],
                ])
                rel = (np.asarray(physel.pos) - origin) @ frame_rotation
                geom_pos = rel
                geom_quat = _quat_multiply(_quat_conjugate(frame_quat), physel.quat)
            else:
                geom_pos = physel.pos
                geom_quat = physel.quat
            stiffness = max(physel.belief.stiffness_npm.mean, 1.0)
            damping = float(np.clip(physel.belief.damping_ratio.mean, 0.2, 2.0))
            eff_mass = max(physel.belief.mass_kg.mean, 0.05)
            timeconst = float(np.clip(1.0 / np.sqrt(stiffness / eff_mass), 2.5 * timestep, 0.05))
            solref = f"{timeconst:.6g} {damping:.6g}"
            geom_attrs = {
                "name": f"{body.id}_{physel.pid}",
                "type": kind,
                "pos": _fmt(geom_pos),
                "quat": _fmt(geom_quat),
                "size": _fmt(size),
                "rgba": _regime_rgba(body.regime),
                "friction": f"{physel.belief.friction.mean:.9g} 0.005 0.0001",
                "solref": solref,
            }
            if dynamic:
                geom_attrs["priority"] = "1"
            ET.SubElement(node, "geom", **geom_attrs)
    return ET.tostring(root, encoding="unicode")


class MuJoCoVerifier:
    """Run a real MuJoCo rollout when the optional dependency is available."""

    def verify_rollout(
        self,
        world: PhyselWorld,
        applied_forces: dict[str, np.ndarray] | None = None,
        duration_s: float = 0.5,
        timestep: float = 0.002,
        render_path: str | None = None,
        width: int = 320,
        height: int = 240,
        include_floor: bool = False,
    ) -> dict:
        try:
            import mujoco
        except ImportError as exc:
            raise ImportError("MuJoCo verification requires the optional 'mujoco' package") from exc
        xml = compile_to_mujoco_xml(world, timestep, include_floor)
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        forces = applied_forces or {}
        names = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i): i
                 for i in range(model.nbody)}
        max_force = 0.0
        max_penetration = 0.0
        crush_events, tipping_events = [], []
        initial_z = {
            body.id: quat_to_rotmat(body.physels[0].quat)[:, 2]
            for body in world.bodies
            if body.regime != "fixed" and body.physels
        }
        thresholds = {body.id: min((p.belief.yield_force_n.mean for p in body.physels), default=np.inf)
                      for body in world.bodies}
        for _ in range(max(1, int(round(duration_s / timestep)))):
            for body_id, force in forces.items():
                if body_id not in names:
                    continue
                value = np.asarray(force, dtype=float).reshape(-1)
                data.xfrc_applied[names[body_id], :min(6, value.size)] = value[:6]
                if np.linalg.norm(value[:3]) > thresholds.get(body_id, np.inf):
                    if body_id not in crush_events:
                        crush_events.append(body_id)
            mujoco.mj_step(model, data)
            for index in range(data.ncon):
                contact = data.contact[index]
                buf = np.zeros(6, dtype=float)
                mujoco.mj_contactForce(model, data, index, buf)
                fn = abs(float(buf[0]))
                max_force = max(max_force, fn)
                max_penetration = max(max_penetration, max(0.0, -float(contact.dist)))
                for geom_id in (contact.geom1, contact.geom2):
                    body_id = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY,
                                                 model.geom_bodyid[geom_id])
                    if body_id in thresholds and fn > thresholds[body_id] and body_id not in crush_events:
                        crush_events.append(body_id)
            for body_id in initial_z:
                bid = names.get(body_id)
                if bid is None:
                    continue
                axis = np.asarray(data.xmat[bid], dtype=float).reshape(3, 3)[:, 2]
                angle = np.arccos(np.clip(np.dot(axis, initial_z[body_id]), -1.0, 1.0))
                if angle > np.deg2rad(45.0) and body_id not in tipping_events:
                    tipping_events.append(body_id)
        rendered = None
        if render_path is not None:
            try:
                from PIL import Image
                renderer = mujoco.Renderer(model, height=height, width=width)
                renderer.update_scene(data, camera="main_cam")
                Image.fromarray(np.asarray(renderer.render(), dtype=np.uint8)).save(render_path)
                renderer.close()
                rendered = render_path
            except Exception as exc:
                raise RuntimeError(f"MuJoCo rendering failed: {exc}") from exc
        final_poses = {}
        for body in world.bodies:
            if body.id in names:
                bid = names[body.id]
                final_poses[body.id] = {"pos": data.xpos[bid].tolist(), "quat": data.xquat[bid].tolist()}
        violations = ["penetration"] if max_penetration > 0.015 else []
        passed = not crush_events and not tipping_events and not violations
        diagnostics = ("rollout passed" if passed else
                       f"crush={crush_events}, tipping={tipping_events}, penetration={max_penetration:.6g}")
        return {"passed": passed, "max_contact_force_n": max_force,
                "max_penetration_m": max_penetration, "final_poses": final_poses,
                "crush_events": crush_events, "tipping_events": tipping_events,
                "penetration_violations": violations, "diagnostics_text": diagnostics,
                "render_path": rendered, "xml": xml}


def sync_back_to_world(world: PhyselWorld, final_poses: dict) -> PhyselWorld:
    """Return a deep copy with MuJoCo body poses applied to each physel."""
    updated = copy.deepcopy(world)
    for body in updated.bodies:
        pose = final_poses.get(body.id)
        if pose is None or not body.physels:
            continue
        old_com = np.asarray(body.com_world(), dtype=float)
        new_pos = np.asarray(pose["pos"], dtype=float)
        old_frame = np.asarray(body.physels[0].quat, dtype=float)
        new_frame = np.asarray(pose.get("quat", old_frame), dtype=float)
        old_rotation = quat_to_rotmat(old_frame)
        new_rotation = quat_to_rotmat(new_frame)
        for physel in body.physels:
            local_offset = (physel.pos - old_com) @ old_rotation
            physel.pos = local_offset @ new_rotation.T + new_pos
            physel.quat = new_frame.copy()
    return updated
