"""MuJoCo XML compilation and optional rollout verification."""

from __future__ import annotations

import copy
import os
import xml.etree.ElementTree as ET

import numpy as np
from scipy.special import beta as _beta

from ..interactions import JointEdge
from ..primitives import local_to_world, quat_normalize, quat_to_rotmat, rotmat_to_quat
from ..world import NuxelWorld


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


def _geom_type(nuxel):
    e1, e2 = nuxel.eps
    ax, ay, az = nuxel.size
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


def _body_frame_quat(body) -> np.ndarray:
    """Canonical body reference frame quaternion (first solid nuxel, fallback to first nuxel)."""
    solids = [p for p in body.nuxels if p.sign >= 0]
    ref = solids[0] if solids else body.nuxels[0]
    return quat_normalize(np.asarray(ref.quat, dtype=float))


def _carved_cavity_stats(solids, cav, grid_n: int = 10) -> tuple[float, np.ndarray, np.ndarray]:
    """Return (volume, centroid, inertia_about_centroid) of cav strictly intersected with solids."""
    ax, ay, az = np.asarray(cav.size, dtype=float)
    lin = np.linspace(-1.0 + 1.0 / grid_n, 1.0 - 1.0 / grid_n, grid_n)
    gx, gy, gz = np.meshgrid(lin * ax, lin * ay, lin * az, indexing="ij")
    pts_loc = np.column_stack((gx.ravel(), gy.ravel(), gz.ravel()))
    pts_world = local_to_world(pts_loc, cav.pos, cav.quat)
    in_cav = cav.sdf(pts_world) <= 0.0
    if not np.any(in_cav):
        return 0.0, np.asarray(cav.pos, dtype=float), np.zeros((3, 3), dtype=float)
    solid_d = np.min(np.stack([s.sdf(pts_world[in_cav]) for s in solids], axis=0), axis=0)
    pts_in = pts_world[in_cav][solid_d <= 0.0]
    if len(pts_in) == 0:
        return 0.0, np.asarray(cav.pos, dtype=float), np.zeros((3, 3), dtype=float)
    cell_vol = (2.0 * ax / grid_n) * (2.0 * ay / grid_n) * (2.0 * az / grid_n)
    vol = float(len(pts_in) * cell_vol)
    centroid = np.mean(pts_in, axis=0)
    rel = pts_in - centroid
    r2 = np.sum(rel * rel, axis=1)
    # Unit-density inertia tensor about centroid
    I_unit = cell_vol * (float(np.sum(r2)) * np.eye(3) - rel.T @ rel)
    return vol, centroid, I_unit


def _net_com_world(body):
    """Signed-volume net center of mass accounting for CSG cavities clipped to the solid hull."""
    solids = [p for p in body.nuxels if p.sign >= 0]
    cavs = [p for p in body.nuxels if p.sign < 0]
    if not solids:
        return np.asarray(body.com_world(), dtype=float)
    if not cavs:
        return np.asarray(body.com_world(), dtype=float)
    pos_v = sum(p.volume_estimate() for p in solids)
    weighted = sum(p.volume_estimate() * np.asarray(p.pos, dtype=float) for p in solids)
    neg_v = 0.0
    for cav in cavs:
        cv, cc, _ = _carved_cavity_stats(solids, cav)
        neg_v += cv
        weighted = weighted - cv * cc
    net_v = pos_v - neg_v
    if net_v <= 0.05 * max(pos_v, 1e-12):
        return np.asarray(body.com_world(), dtype=float)
    return weighted / net_v


def _superquadric_second_moment_factors(e1: float, e2: float) -> tuple[float, float]:
    """Exact Barr/Dirichlet dimensionless second-moment factors (k_xy, k_z) for superquadrics.

    Limits:
      - Box (e1->0, e2->0): k_xy = 1/3, k_z = 1/3
      - Cylinder (e1->0, e2=1): k_xy = 1/4 (=> I_z = 0.5 m r^2), k_z = 1/3
      - Ellipsoid (e1=1, e2=1): k_xy = 1/5, k_z = 1/5
    """
    a1 = max(float(e1), 1e-4)
    a2 = max(float(e2), 1e-4)
    k_xy = (
        0.6
        * float(_beta(1.5 * a2, 0.5 * a2) / _beta(0.5 * a2, 0.5 * a2))
        * float(_beta(2.0 * a1, 0.5 * a1) / _beta(a1, 0.5 * a1))
    )
    k_z = 0.6 * float(_beta(a1, 1.5 * a1) / _beta(a1, 0.5 * a1))
    return k_xy, k_z


def _inertia(body, mass) -> tuple[list[float], np.ndarray]:
    """Exact principal inertia (diaginertia, inertial_quat) respecting per-nuxel heterogeneous mass & CSG cavities."""
    solids = [p for p in body.nuxels if p.sign >= 0]
    if not solids:
        return [max(1e-6, mass * 1e-3)] * 3, np.array([1.0, 0.0, 0.0, 0.0])
    com = _net_com_world(body)
    cavs = [p for p in body.nuxels if p.sign < 0]
    cav_stats = [_carved_cavity_stats(solids, c) for c in cavs]
    pos_vol = sum(p.volume_estimate() for p in solids)
    neg_vol = sum(item[0] for item in cav_stats)
    net_vol = max(pos_vol - neg_vol, 0.05 * pos_vol, 1e-12)
    I_total = np.zeros((3, 3), dtype=float)
    if not cavs:
        # Preserve heterogeneous per-nuxel masses directly (scaled only if fluid mass was folded in)
        raw_masses = [max(float(p.belief.mass_kg.mean), 0.0) for p in solids]
        sum_raw = sum(raw_masses)
        if sum_raw > 1e-9:
            scale_m = max(float(mass), 1e-9) / sum_raw
            solid_masses = [m * scale_m for m in raw_masses]
        else:
            density = max(float(mass), 1e-9) / max(pos_vol, 1e-12)
            solid_masses = [density * p.volume_estimate() for p in solids]
        for p, m_i in zip(solids, solid_masses):
            ax, ay, az = np.asarray(p.size, dtype=float)
            k_xy, k_z = _superquadric_second_moment_factors(p.eps[0], p.eps[1])
            I_loc = np.diag([
                m_i * (k_xy * ay * ay + k_z * az * az),
                m_i * (k_xy * ax * ax + k_z * az * az),
                m_i * (k_xy * (ax * ax + ay * ay)),
            ])
            R = quat_to_rotmat(p.quat)
            r = np.asarray(p.pos, dtype=float) - com
            I_total += R @ I_loc @ R.T + m_i * (float(np.dot(r, r)) * np.eye(3) - np.outer(r, r))
    else:
        density = max(float(mass), 1e-9) / net_vol
        for p in solids:
            m_i = density * p.volume_estimate()
            ax, ay, az = np.asarray(p.size, dtype=float)
            k_xy, k_z = _superquadric_second_moment_factors(p.eps[0], p.eps[1])
            I_loc = np.diag([
                m_i * (k_xy * ay * ay + k_z * az * az),
                m_i * (k_xy * ax * ax + k_z * az * az),
                m_i * (k_xy * (ax * ax + ay * ay)),
            ])
            R = quat_to_rotmat(p.quat)
            r = np.asarray(p.pos, dtype=float) - com
            I_total += R @ I_loc @ R.T + m_i * (float(np.dot(r, r)) * np.eye(3) - np.outer(r, r))
        for cv, cc, I_unit in cav_stats:
            if cv <= 0.0:
                continue
            m_c = density * cv
            r = cc - com
            I_total -= density * I_unit + m_c * (float(np.dot(r, r)) * np.eye(3) - np.outer(r, r))

    frame_rot = quat_to_rotmat(_body_frame_quat(body))
    I_body = frame_rot.T @ I_total @ frame_rot
    I_body = 0.5 * (I_body + I_body.T)
    eigvals, eigvecs = np.linalg.eigh(I_body)
    if np.linalg.det(eigvecs) < 0.0:
        eigvecs[:, 2] *= -1.0
    inertial_quat = quat_normalize(rotmat_to_quat(eigvecs))
    floor = max(1e-6, float(mass) * 1e-5)
    ix, iy, iz = [float(max(v, floor)) for v in eigvals]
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
    return [ix, iy, iz], inertial_quat


def compile_to_mujoco_xml(
    world: NuxelWorld,
    timestep: float = 0.002,
    include_floor: bool = False,
) -> str:
    """Compile a NuxIR world into a self-contained MuJoCo XML string."""
    root = ET.Element("mujoco", model="nuxel")
    ET.SubElement(root, "compiler", balanceinertia="true", angle="radian")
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
        if not body.nuxels:
            continue
        origin = _net_com_world(body)
        dynamic = body.regime != "fixed"
        joint = _body_joint(world, body) if body.regime == "articulated" else None
        if dynamic:
            frame_quat = _body_frame_quat(body)
            R_body = quat_to_rotmat(frame_quat)
            node = ET.SubElement(worldbody, "body", name=body.id, pos=_fmt(origin), quat=_fmt(frame_quat))
            mass = body.total_mass_belief().mean + fluid_mass.get(body.id, 0.0)
            diag_inertia, inertial_quat = _inertia(body, mass)
            ET.SubElement(node, "inertial", pos="0 0 0", quat=_fmt(inertial_quat), mass=f"{mass:.9g}",
                          diaginertia=_fmt(diag_inertia))
            if joint is not None:
                jtype = "slide" if joint.joint_type == "prismatic" else "hinge"
                axis_world = np.asarray(joint.axis, dtype=float)
                axis_norm = float(np.linalg.norm(axis_world))
                axis_world = axis_world / axis_norm if axis_norm > 1e-12 else np.array([1.0, 0.0, 0.0])
                # MuJoCo joint axis is expressed in the BODY's local frame, not world frame
                axis_local = R_body.T @ axis_world
                j_attrs = {
                    "name": joint.eid,
                    "type": jtype,
                    "axis": _fmt(axis_local),
                    "limited": "true",
                    "range": _fmt(joint.limits),
                    "damping": f"{joint.damping_belief.mean:.9g}",
                    "frictionloss": f"{joint.static_friction_belief.mean:.9g}",
                }
                if jtype == "hinge" and float(np.linalg.norm(joint.anchor)) > 1e-9:
                    j_attrs["pos"] = _fmt(R_body.T @ (np.asarray(joint.anchor, dtype=float) - origin))
                ET.SubElement(node, "joint", **j_attrs)
            else:
                ET.SubElement(node, "freejoint", name=f"fj_{body.id}")
        else:
            node = worldbody
            frame_quat = np.array([1.0, 0.0, 0.0, 0.0])
            R_body = np.eye(3, dtype=float)
        for nuxel in body.nuxels:
            if nuxel.sign < 0:
                # Subtractive CSG cavities carve inertial void above; never emit solid collision geoms for cavities
                continue
            kind, size = _geom_type(nuxel)
            if dynamic:
                geom_pos = R_body.T @ (np.asarray(nuxel.pos, dtype=float) - origin)
                geom_quat = quat_normalize(_quat_multiply(_quat_conjugate(frame_quat), nuxel.quat))
            else:
                geom_pos = nuxel.pos
                geom_quat = nuxel.quat
            stiffness = max(nuxel.belief.stiffness_npm.mean, 1.0)
            damping = float(np.clip(nuxel.belief.damping_ratio.mean, 0.2, 2.0))
            eff_mass = max(nuxel.belief.mass_kg.mean, 0.05)
            timeconst = float(np.clip(1.0 / np.sqrt(stiffness / eff_mass), 2.5 * timestep, 0.05))
            solref = f"{timeconst:.6g} {damping:.6g}"
            geom_attrs = {
                "name": f"{body.id}_{nuxel.pid}",
                "type": kind,
                "pos": _fmt(geom_pos),
                "quat": _fmt(geom_quat),
                "size": _fmt(size),
                "rgba": _regime_rgba(body.regime),
                "friction": f"{nuxel.belief.friction.mean:.9g} 0.005 0.0001",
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
        world: NuxelWorld,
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
        unknown_bodies = [bid for bid in forces if bid not in names]
        if unknown_bodies:
            raise KeyError(f"applied_forces references unknown MuJoCo body IDs: {unknown_bodies}")

        # Initialize body linear/angular velocities from Nuxel states
        for body in world.bodies:
            if body.regime == "fixed" or body.id not in names or not body.nuxels:
                continue
            bid = names[body.id]
            jnum = int(model.body_jntnum[bid])
            if jnum <= 0:
                continue
            solids = [p for p in body.nuxels if p.sign >= 0]
            ref_p = solids[0] if solids else body.nuxels[0]
            jadr = int(model.body_jntadr[bid])
            dofadr = int(model.jnt_dofadr[jadr])
            jtype = int(model.jnt_type[jadr])
            if jtype == mujoco.mjtJoint.mjJNT_FREE:
                data.qvel[dofadr:dofadr + 3] = np.asarray(ref_p.lin_vel, dtype=float)
                R_body = quat_to_rotmat(_body_frame_quat(body))
                data.qvel[dofadr + 3:dofadr + 6] = R_body.T @ np.asarray(ref_p.ang_vel, dtype=float)
            elif jtype == mujoco.mjtJoint.mjJNT_SLIDE:
                R_body = quat_to_rotmat(_body_frame_quat(body))
                ax_world = R_body @ np.asarray(model.jnt_axis[jadr], dtype=float)
                data.qvel[dofadr] = float(np.dot(ref_p.lin_vel, ax_world))
            elif jtype == mujoco.mjtJoint.mjJNT_HINGE:
                R_body = quat_to_rotmat(_body_frame_quat(body))
                ax_world = R_body @ np.asarray(model.jnt_axis[jadr], dtype=float)
                data.qvel[dofadr] = float(np.dot(ref_p.ang_vel, ax_world))
        mujoco.mj_forward(model, data)
        initial_poses = {
            body.id: {"pos": data.xpos[names[body.id]].tolist(), "quat": data.xquat[names[body.id]].tolist()}
            for body in world.bodies
            if body.id in names
        }

        max_force = 0.0
        max_penetration = 0.0
        crush_events, tipping_events = [], []
        crush_details: list[dict] = []
        all_finite = True
        initial_z = {
            body.id: quat_to_rotmat(_body_frame_quat(body))[:, 2]
            for body in world.bodies
            if body.regime != "fixed" and body.nuxels
        }
        thresholds = {
            body.id: min((p.belief.yield_force_n.mean for p in body.nuxels if p.sign >= 0), default=np.inf)
            for body in world.bodies
        }
        for step_idx in range(max(1, int(round(duration_s / timestep)))):
            for body_id, force in forces.items():
                value = np.asarray(force, dtype=float).reshape(-1)
                data.xfrc_applied[names[body_id], :min(6, value.size)] = value[:6]
                f_app = float(np.linalg.norm(value[:3]))
                if f_app > thresholds.get(body_id, np.inf):
                    if body_id not in crush_events:
                        crush_events.append(body_id)
                        crush_details.append({
                            "body_id": body_id, "step": int(step_idx), "time_s": round(float(step_idx * timestep), 5),
                            "source": "applied_force", "force_n": round(f_app, 6),
                            "yield_threshold_n": round(float(thresholds[body_id]), 6),
                        })
            mujoco.mj_step(model, data)
            if not (np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel))):
                all_finite = False
                break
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
                        crush_details.append({
                            "body_id": body_id, "step": int(step_idx), "time_s": round(float((step_idx + 1) * timestep), 5),
                            "source": "contact_force", "force_n": round(float(fn), 6),
                            "yield_threshold_n": round(float(thresholds[body_id]), 6),
                        })
            for body_id in initial_z:
                bid = names.get(body_id)
                if bid is None:
                    continue
                axis = np.asarray(data.xmat[bid], dtype=float).reshape(3, 3)[:, 2]
                angle = np.arccos(np.clip(np.dot(axis, initial_z[body_id]), -1.0, 1.0))
                if angle > np.deg2rad(45.0) and body_id not in tipping_events:
                    tipping_events.append(body_id)
        # Recompute derived kinematics (xpos/xquat/cvel) at the final integrated qpos/qvel
        if all_finite:
            mujoco.mj_forward(model, data)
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
        max_final_speed = 0.0
        max_final_ang_speed = 0.0
        min_body_z = np.inf
        for body in world.bodies:
            if body.id in names:
                bid = names[body.id]
                ang_s = 0.0
                lin_s = 0.0
                if body.regime != "fixed":
                    min_body_z = min(min_body_z, float(data.xpos[bid][2]))
                    ang_v = np.asarray(data.cvel[bid, :3], dtype=float)
                    lin_v = np.asarray(data.cvel[bid, 3:6], dtype=float)
                    ang_s = float(np.linalg.norm(ang_v))
                    lin_s = float(np.linalg.norm(lin_v))
                    max_final_ang_speed = max(max_final_ang_speed, ang_s)
                    max_final_speed = max(max_final_speed, lin_s)
                final_poses[body.id] = {
                    "pos": data.xpos[bid].tolist(),
                    "quat": data.xquat[bid].tolist(),
                    "lin_speed": lin_s,
                    "ang_speed": ang_s,
                }
        violations = []
        if not all_finite:
            violations.append("non_finite_state")
        if max_penetration > 0.015:
            violations.append("penetration")
        passed = not crush_events and not tipping_events and not violations
        rest_stable = bool(passed and max_final_speed < 0.15 and max_final_ang_speed < 0.5 and (min_body_z > -0.25 if np.isfinite(min_body_z) else True))
        diagnostics = ("rollout passed" if passed else
                       f"crush={crush_events}, tipping={tipping_events}, penetration={max_penetration:.6g}, violations={violations}")
        return {"passed": passed, "rest_stable": rest_stable, "all_finite": all_finite,
                "max_contact_force_n": max_force,
                "max_penetration_m": max_penetration, "max_final_speed_mps": max_final_speed,
                "max_final_ang_speed_radps": max_final_ang_speed,
                "min_body_z_m": float(min_body_z) if np.isfinite(min_body_z) else 0.0,
                "initial_poses": initial_poses,
                "final_poses": final_poses,
                "crush_events": crush_events, "crush_details": crush_details, "tipping_events": tipping_events,
                "penetration_violations": violations, "diagnostics_text": diagnostics,
                "render_path": rendered, "xml": xml}


def sync_back_to_world(world: NuxelWorld, final_poses: dict) -> NuxelWorld:
    """Return a deep copy with MuJoCo body poses rigidly applied to all nuxels (preserving relative rotations)."""
    updated = copy.deepcopy(world)
    for body in updated.bodies:
        pose = final_poses.get(body.id)
        if pose is None or not body.nuxels:
            continue
        old_origin = _net_com_world(body)
        new_pos = np.asarray(pose["pos"], dtype=float)
        old_frame = _body_frame_quat(body)
        new_frame = quat_normalize(np.asarray(pose.get("quat", old_frame), dtype=float))
        R_old = quat_to_rotmat(old_frame)
        R_new = quat_to_rotmat(new_frame)
        q_delta = quat_normalize(_quat_multiply(new_frame, _quat_conjugate(old_frame)))
        for nuxel in body.nuxels:
            local_offset = R_old.T @ (np.asarray(nuxel.pos, dtype=float) - old_origin)
            nuxel.pos = R_new @ local_offset + new_pos
            nuxel.quat = quat_normalize(_quat_multiply(q_delta, nuxel.quat))
    return updated
