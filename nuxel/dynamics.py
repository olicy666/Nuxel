"""Dimensionless dynamics, online calibration, and safe probing."""
from __future__ import annotations

import copy
import math

import numpy as np

from .interactions import BondEdge, ContactEdge, JointEdge
from .primitives import ComplianceMode, GaussianParam, quat_normalize, quat_to_rotmat


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=float)


def _quat_from_rotvec(rotvec: np.ndarray) -> np.ndarray:
    ang = float(np.linalg.norm(rotvec))
    if ang < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    axis = rotvec / ang
    s = math.sin(0.5 * ang)
    return quat_normalize(np.array([math.cos(0.5 * ang), axis[0] * s, axis[1] * s, axis[2] * s], dtype=float))


def _nuxel_key(body, nuxel):
    return f"{body.id}.{nuxel.pid}"


def step_world(world, actions=None, dt=0.005, n_substeps=1, in_place=False):
    """Body-level dimensionless rigid dynamics: negative cavities rigidly follow their parent body."""
    state = world if in_place else copy.deepcopy(world)
    actions = actions or {}
    field = state.field
    t_ref = field.characteristic_time_s
    l_ref, m_ref = field.scale_ref_m, field.mass_ref_kg
    dt_hat = float(dt) / t_ref
    gravity_hat = np.asarray(field.gravity_mps2, dtype=float) * t_ref**2 / l_ref
    crush_events, tipping_events = [], []
    max_force = 0.0
    initial_z_axes = {
        b.id: quat_to_rotmat(next((p for p in b.nuxels if p.sign >= 0), b.nuxels[0]).quat)[:, 2]
        for b in state.bodies
        if b.regime != "fixed" and b.nuxels
    }
    # Snapshot exact parent-child relative transforms for locked joints (zero gravity sink / drift!)
    locked_rel: dict[str, list[tuple[str, np.ndarray, np.ndarray]]] = {}
    for joint in state.interactions:
        if isinstance(joint, JointEdge) and joint.joint_type == "locked":
            ba, pa = joint.pair[0].split(".", 1)
            bb, _ = joint.pair[1].split(".", 1)
            a_ref = state.get_nuxel(ba, pa)
            R_a = quat_to_rotmat(a_ref.quat)
            qa_conj = np.array([a_ref.quat[0], -a_ref.quat[1], -a_ref.quat[2], -a_ref.quat[3]], dtype=float)
            body_b = state.get_body(bb)
            locked_rel[joint.eid] = [
                (p.pid, R_a.T @ (np.asarray(p.pos, dtype=float) - np.asarray(a_ref.pos, dtype=float)),
                 quat_normalize(_quat_mul(qa_conj, p.quat)))
                for p in body_b.nuxels
            ]
    # Build welded composite clusters for locked joints so forces/torques on a locked child transmit to its parent!
    locked_adj: dict[str, set[str]] = {b.id: set() for b in state.bodies}
    for joint in state.interactions:
        if isinstance(joint, JointEdge) and joint.joint_type == "locked":
            ba = joint.pair[0].split(".", 1)[0]
            bb = joint.pair[1].split(".", 1)[0]
            if ba in locked_adj and bb in locked_adj:
                locked_adj[ba].add(bb)
                locked_adj[bb].add(ba)
    visited_lock: set[str] = set()
    body_clusters: list[list] = []
    for b in state.bodies:
        if b.id in visited_lock:
            continue
        comp_ids: list[str] = []
        stack = [b.id]
        visited_lock.add(b.id)
        while stack:
            cur = stack.pop()
            comp_ids.append(cur)
            for nb in locked_adj.get(cur, ()):
                if nb not in visited_lock:
                    visited_lock.add(nb)
                    stack.append(nb)
        body_clusters.append([state.get_body(cid) for cid in comp_ids])

    for _ in range(max(1, int(n_substeps))):
        for cluster in body_clusters:
            if any(b.regime == "fixed" for b in cluster):
                continue
            dyn_members = [b for b in cluster if b.nuxels and any(p.sign >= 0 for p in b.nuxels)]
            if not dyn_members:
                continue
            if len(dyn_members) == 1:
                body = dyn_members[0]
                solids = [p for p in body.nuxels if p.sign >= 0]
                mass = max(body.total_mass_belief().mean, 1e-9)
                mass_hat = mass / m_ref
                raw_act = np.asarray(actions.get(body.id, np.zeros(3)), dtype=float).reshape(-1)
                force = raw_act[:3] if raw_act.size >= 3 else np.zeros(3)
                torque = raw_act[3:6] if raw_act.size >= 6 else np.zeros(3)
                force_hat = force * t_ref**2 / (m_ref * l_ref)
                damping = max(0.0, float(field.env_damping))

                com = np.asarray(body.com_world(), dtype=float)
                lin_vel = np.asarray(solids[0].lin_vel, dtype=float)
                ang_vel = np.asarray(solids[0].ang_vel, dtype=float)
                accel = gravity_hat + force_hat / mass_hat - damping * lin_vel * t_ref / l_ref
                velocity_hat = lin_vel * t_ref / l_ref + dt_hat * accel
                new_lin_vel = velocity_hat * l_ref / t_ref
                delta_pos = (velocity_hat * dt_hat) * l_ref

                _, bound_r = body.bounding_sphere()
                i_eff = max(0.2 * mass * max(bound_r, 0.02) ** 2, 1e-6)
                new_ang_vel = (ang_vel + (torque / i_eff) * dt) * max(0.0, 1.0 - damping * dt)
                dq = _quat_from_rotvec(new_ang_vel * dt)
                dR = quat_to_rotmat(dq)

                for nuxel in body.nuxels:
                    rel = nuxel.pos - com
                    nuxel.pos = com + delta_pos + dR @ rel
                    nuxel.quat = quat_normalize(_quat_mul(dq, nuxel.quat))
                    nuxel.lin_vel = new_lin_vel.copy()
                    nuxel.ang_vel = new_ang_vel.copy()
            else:
                # Composite welded rigid body integration (transmits child external wrenches to parent!)
                m_list = [max(b.total_mass_belief().mean, 1e-9) for b in dyn_members]
                c_list = [np.asarray(b.com_world(), dtype=float) for b in dyn_members]
                m_comp = sum(m_list)
                com_comp = sum(m_k * c_k for m_k, c_k in zip(m_list, c_list)) / max(m_comp, 1e-9)
                f_comp = np.zeros(3, dtype=float)
                tau_comp = np.zeros(3, dtype=float)
                lin_vel_comp = np.zeros(3, dtype=float)
                ang_vel_comp = np.zeros(3, dtype=float)
                i_comp = 0.0
                for b_k, m_k, c_k in zip(dyn_members, m_list, c_list):
                    s_k = next(p for p in b_k.nuxels if p.sign >= 0)
                    raw_act = np.asarray(actions.get(b_k.id, np.zeros(3)), dtype=float).reshape(-1)
                    f_k = raw_act[:3] if raw_act.size >= 3 else np.zeros(3)
                    t_k = raw_act[3:6] if raw_act.size >= 6 else np.zeros(3)
                    f_comp += f_k
                    tau_comp += t_k + np.cross(c_k - com_comp, f_k)
                    lin_vel_comp += (m_k / m_comp) * np.asarray(s_k.lin_vel, dtype=float)
                    ang_vel_comp += (m_k / m_comp) * np.asarray(s_k.ang_vel, dtype=float)
                    _, r_k = b_k.bounding_sphere()
                    r_off = float(np.linalg.norm(c_k - com_comp))
                    i_comp += 0.2 * m_k * max(r_k, 0.02) ** 2 + m_k * (r_off ** 2)
                damping = max(0.0, float(field.env_damping))
                mass_hat = m_comp / m_ref
                force_hat = f_comp * t_ref**2 / (m_ref * l_ref)
                accel = gravity_hat + force_hat / mass_hat - damping * lin_vel_comp * t_ref / l_ref
                velocity_hat = lin_vel_comp * t_ref / l_ref + dt_hat * accel
                new_lin_vel = velocity_hat * l_ref / t_ref
                delta_pos = (velocity_hat * dt_hat) * l_ref
                new_ang_vel = (ang_vel_comp + (tau_comp / max(i_comp, 1e-6)) * dt) * max(0.0, 1.0 - damping * dt)
                dq = _quat_from_rotvec(new_ang_vel * dt)
                dR = quat_to_rotmat(dq)
                for b_k in dyn_members:
                    for nuxel in b_k.nuxels:
                        rel = nuxel.pos - com_comp
                        nuxel.pos = com_comp + delta_pos + dR @ rel
                        nuxel.quat = quat_normalize(_quat_mul(dq, nuxel.quat))
                        nuxel.lin_vel = new_lin_vel + np.cross(new_ang_vel, dR @ rel)
                        nuxel.ang_vel = new_ang_vel.copy()

        _apply_bonds(state, dt, crush_events)
        _apply_joints(state, dt, locked_rel=locked_rel)
        contacts = state.detect_contacts(update_interactions=True)
        for contact in contacts:
            a_id, b_id = contact.pair
            ba, pa = a_id.split(".", 1)
            bb, pb = b_id.split(".", 1)
            body_a, body_b = state.get_body(ba), state.get_body(bb)
            p_a, p_b = state.get_nuxel(ba, pa), state.get_nuxel(bb, pb)
            penetration = max(contact.penetration_m, 0.0)
            if penetration <= 0.0:
                contact.normal_force_n = 0.0
                contact.tangential_force_n = 0.0
                continue
            ka = p_a.belief.stiffness_npm.mean
            kb = p_b.belief.stiffness_npm.mean
            fn = penetration * max(ka, kb)
            relative = p_b.lin_vel - p_a.lin_vel
            vn = float(np.dot(relative, contact.normal))
            fn = max(0.0, fn - 0.1 * max(ka, kb) * vn)
            tangent = relative - vn * contact.normal
            t_norm = float(np.linalg.norm(tangent))
            ft = min(contact.friction_cone_mu * fn, max(ka, kb) * dt * t_norm)
            impulse = (fn * contact.normal - ft * tangent / max(t_norm, 1e-12)) * dt
            if body_a.regime != "fixed":
                dv_a = impulse / max(body_a.total_mass_belief().mean, 1e-9)
                for p in body_a.nuxels:
                    p.lin_vel = p.lin_vel - dv_a
            if body_b.regime != "fixed":
                dv_b = impulse / max(body_b.total_mass_belief().mean, 1e-9)
                for p in body_b.nuxels:
                    p.lin_vel = p.lin_vel + dv_b
            contact.normal_force_n, contact.tangential_force_n = fn, ft
            max_force = max(max_force, fn)
            if fn > min(p_a.belief.yield_force_n.mean, p_b.belief.yield_force_n.mean):
                crush_events.append(contact.eid)

        for bid, z0 in initial_z_axes.items():
            b_obj = state.get_body(bid)
            p_ref = next((p for p in b_obj.nuxels if p.sign >= 0), b_obj.nuxels[0])
            z_cur = quat_to_rotmat(p_ref.quat)[:, 2]
            ang = float(np.degrees(np.arccos(np.clip(np.dot(z_cur, z0), -1.0, 1.0))))
            if ang > 45.0 and bid not in tipping_events:
                tipping_events.append(bid)

    kinetic = sum(
        0.5 * b.total_mass_belief().mean * float(np.dot(b.nuxels[0].lin_vel, b.nuxels[0].lin_vel))
        for b in state.bodies if b.regime != "fixed" and b.nuxels
    )
    return state, {"max_contact_force_n": float(max_force), "crush_events": crush_events,
                   "tipping_events": tipping_events, "kinetic_energy_j": float(kinetic),
                   "contacts_count": len(state.detect_contacts()), "dimensionless_dt": dt_hat}


def _apply_bonds(world, dt, crush_events):
    for bond in world.interactions:
        if not isinstance(bond, BondEdge) or bond.fractured:
            continue
        ba, pa = bond.pair[0].split(".", 1)
        bb, pb = bond.pair[1].split(".", 1)
        body_a, body_b = world.get_body(ba), world.get_body(bb)
        a, b = world.get_nuxel(ba, pa), world.get_nuxel(bb, pb)
        current = b.pos - a.pos
        rest = np.asarray(bond.rest_rel_pos, dtype=float)
        delta = current - rest
        force = bond.stiffness_npm * delta
        if body_a.regime != "fixed":
            dv_a = force * dt / max(body_a.total_mass_belief().mean, 1e-9)
            for p in body_a.nuxels:
                p.lin_vel = np.asarray(p.lin_vel, dtype=float) + dv_a
        if body_b.regime != "fixed":
            dv_b = force * dt / max(body_b.total_mass_belief().mean, 1e-9)
            for p in body_b.nuxels:
                p.lin_vel = np.asarray(p.lin_vel, dtype=float) - dv_b
        strain = np.linalg.norm(delta) / max(np.linalg.norm(rest), 1e-9)
        if strain > bond.yield_strain:
            bond.fractured = True
            crush_events.append(bond.eid)


def _apply_joints(world, dt, locked_rel=None):
    locked_rel = locked_rel or {}
    for joint in world.interactions:
        if not isinstance(joint, JointEdge):
            continue
        ba, pa = joint.pair[0].split(".", 1)
        bb, pb = joint.pair[1].split(".", 1)
        body_b = world.get_body(bb)
        a, b = world.get_nuxel(ba, pa), world.get_nuxel(bb, pb)
        axis = np.asarray(joint.axis, dtype=float)
        axis /= max(np.linalg.norm(axis), 1e-12)
        if joint.joint_type == "prismatic":
            rel = b.pos - a.pos - np.asarray(joint.anchor)
            coordinate = float(np.dot(rel, axis))
            clipped = float(np.clip(coordinate, *joint.limits))
            shift = (clipped - coordinate) * axis
            v_proj = float(np.dot(b.lin_vel, axis)) * axis
            m_b = max(body_b.total_mass_belief().mean, 1e-6)
            friction = joint.static_friction_belief.mean
            if np.linalg.norm(v_proj) < (friction / m_b) * dt:
                v_proj[:] = 0.0
            v_proj *= max(0.0, 1.0 - joint.damping_belief.mean * dt)
            # Apply prismatic shift and projected velocity rigidly to ALL nuxels of body_b (including cavities!)
            for p in body_b.nuxels:
                p.pos = np.asarray(p.pos, dtype=float) + shift
                p.lin_vel = v_proj.copy()
        elif joint.joint_type == "revolute":
            w_proj = float(np.dot(b.ang_vel, axis)) * axis
            for p in body_b.nuxels:
                p.ang_vel = w_proj.copy()
        elif joint.joint_type == "locked":
            R_a = quat_to_rotmat(a.quat)
            rel_map = {pid: (rp, rq) for pid, rp, rq in locked_rel.get(joint.eid, [])}
            for p in body_b.nuxels:
                if p.pid in rel_map:
                    rp, rq = rel_map[p.pid]
                    p.pos = np.asarray(a.pos, dtype=float) + R_a @ rp
                    p.quat = quat_normalize(_quat_mul(a.quat, rq))
                r_vec = np.asarray(p.pos, dtype=float) - np.asarray(a.pos, dtype=float)
                p.lin_vel = np.asarray(a.lin_vel, dtype=float) + np.cross(np.asarray(a.ang_vel, dtype=float), r_vec)
                p.ang_vel = np.asarray(a.ang_vel, dtype=float).copy()


class HierarchicalBayesianCalibrator:
    """Hierarchical log-space iterated EKF separating local contact noise from global belief."""

    PARAM_NAMES = ("mass_kg", "friction", "stiffness_npm", "yield_force_n")

    @staticmethod
    def _channel_noise_std(probe_type: str, sensor_std: float | None, local_contact_std: float | None) -> np.ndarray:
        """Per-channel physical observation std (respecting physical units of each probe)."""
        defaults = {
            "micro_lift": (np.array([0.04, 0.06]), np.array([0.05, 0.08])),        # [force N, accel m/s^2]
            "micro_squeeze": (np.array([6.0e-5]), np.array([6.0e-5])),             # [radial indentation m, 0.085mm tactile]
            "micro_push": (np.array([0.06, 0.04]), np.array([0.10, 0.08])),        # [accel m/s^2, drag N]
        }
        if probe_type not in defaults:
            raise ValueError(f"unknown probe_type {probe_type}")
        s_def, l_def = defaults[probe_type]
        s = s_def if sensor_std is None else np.full_like(s_def, float(sensor_std))
        loc = l_def if local_contact_std is None else np.full_like(l_def, float(local_contact_std))
        return np.sqrt(s ** 2 + loc ** 2)

    @staticmethod
    def _softplus(x: float, beta: float = 12.0) -> float:
        bx = beta * x
        if bx > 35.0:
            return x
        if bx < -35.0:
            return 0.0
        return math.log1p(math.exp(bx)) / beta

    @classmethod
    def _forward_obs(cls, probe_type: str, force: float, g: float, mass: float, friction: float, stiffness: float) -> np.ndarray:
        if probe_type == "micro_lift":
            weight = mass * g
            excess = cls._softplus(force - weight, beta=12.0)
            f_react = max(0.0, force - excess)
            a_z = excess / max(mass, 1e-9)
            return np.array([f_react, a_z], dtype=float)
        if probe_type == "micro_squeeze":
            return np.array([force / max(stiffness, 1e-9)], dtype=float)
        if probe_type == "micro_push":
            f_max = friction * mass * g
            excess = cls._softplus(force - f_max, beta=12.0)
            f_drag = max(0.0, force - excess)
            a_x = excess / max(mass, 1e-9)
            return np.array([a_x, f_drag], dtype=float)
        raise ValueError(f"unknown probe_type {probe_type}")

    def predict_probe_observation(self, world, body_id, pid, probe_action, log_space: bool = False):
        p = world.get_nuxel(body_id, pid)
        b = p.belief
        typ = probe_action.get("probe_type")
        force = float(probe_action.get("force_n", 0.0))
        g = max(float(np.linalg.norm(world.field.gravity_mps2)), 1e-6)
        theta = np.array([getattr(b, n).mean for n in self.PARAM_NAMES], dtype=float)
        y = self._forward_obs(typ, force, g, theta[0], theta[1], theta[2])
        J = np.zeros((len(y), 4), dtype=float)
        for j in range(4):
            if log_space:
                h = 1e-4
                hi = theta.copy()
                lo = theta.copy()
                hi[j] = theta[j] * math.exp(h)
                lo[j] = theta[j] * math.exp(-h)
                yp = self._forward_obs(typ, force, g, hi[0], hi[1], hi[2])
                ym = self._forward_obs(typ, force, g, lo[0], lo[1], lo[2])
                J[:, j] = (yp - ym) / (2.0 * h)
            else:
                h = max(abs(theta[j]) * 1e-4, 1e-6)
                hi = theta.copy()
                lo = theta.copy()
                hi[j] += h
                lo[j] = max(1e-9, lo[j] - h)
                yp = self._forward_obs(typ, force, g, hi[0], hi[1], hi[2])
                ym = self._forward_obs(typ, force, g, lo[0], lo[1], lo[2])
                J[:, j] = (yp - ym) / (hi[j] - lo[j])
        return y, J

    def update(self, world, body_id, pid, probe_action, observation,
               sensor_std=None, local_contact_std=None, n_gn_iters: int = 5,
               enable_outlier_damping: bool = True):
        p = world.get_nuxel(body_id, pid)
        b = p.belief
        typ = probe_action.get("probe_type")
        force = float(probe_action.get("force_n", 0.0))
        g = max(float(np.linalg.norm(world.field.gravity_mps2)), 1e-6)
        before = {n: getattr(b, n).to_list() for n in self.PARAM_NAMES}
        obs = np.asarray(observation, dtype=float)

        prior_means = np.array([max(getattr(b, n).mean, 1e-8) for n in self.PARAM_NAMES], dtype=float)
        prior_stds = np.array([max(getattr(b, n).std, 1e-5) for n in self.PARAM_NAMES], dtype=float)
        # Exact log-normal moment conversion: E[X]=exp(mu + v/2), Var[X]=E[X]^2*(exp(v)-1)
        log_var0 = np.maximum(np.log1p((prior_stds / prior_means) ** 2), 1e-8)
        log_mu0 = np.log(prior_means) - 0.5 * log_var0
        prior_prec = np.diag(1.0 / log_var0)

        chan_std = self._channel_noise_std(typ, sensor_std, local_contact_std)
        Q_base = np.diag(chan_std ** 2)

        # Evaluate initial prior predictive residual for SWAP outlier detection
        pred0, J0 = self.predict_probe_observation(world, body_id, pid, probe_action, log_space=True)
        res0 = obs - pred0
        pred_cov0 = Q_base + J0 @ np.diag(log_var0) @ J0.T
        mahal = float(np.sqrt(max(0.0, res0 @ np.linalg.pinv(pred_cov0) @ res0)))
        damped = bool(enable_outlier_damping and mahal > 3.0)
        if damped:
            body_obj = world.get_body(body_id)
            if not hasattr(body_obj, "local_anomalies") or body_obj.local_anomalies is None:
                body_obj.local_anomalies = []
            body_obj.local_anomalies.append({
                "pid": pid,
                "probe_type": typ,
                "force_n": force,
                "z_score": mahal,
                "observation": obs.tolist(),
            })
        # Heavy-tailed Student-t / Huber inflation protects global belief from single anomalous contact patches
        inflation = (mahal / 3.0) ** 4 if damped else 1.0
        Q_eff = Q_base * inflation
        Q_inv = np.linalg.inv(Q_eff)

        log_mu = log_mu0.copy()
        # Closed-form warm start when slip/liftoff is observed outside the prior's stick regime
        if not damped:
            if typ == "micro_push" and obs.size >= 2 and obs[0] > 0.05:
                m_est = float(np.exp(log_mu[0]))
                mu_init = np.clip(obs[1] / max(m_est * g, 1e-6), 0.02, 5.0)
                log_mu[1] = math.log(mu_init)
            elif typ == "micro_lift" and obs.size >= 2 and obs[1] > 0.05:
                m_init = np.clip(obs[0] / max(g, 1e-6), 1e-4, 500.0)
                log_mu[0] = math.log(m_init)
            elif typ == "micro_squeeze" and obs.size >= 1 and obs[0] > 1e-7:
                k_init = np.clip(force / obs[0], 1.0, 1e7)
                log_mu[2] = math.log(k_init)
        for _ in range(max(1, int(n_gn_iters))):
            theta_cur = np.exp(log_mu)
            pred = self._forward_obs(typ, force, g, theta_cur[0], theta_cur[1], theta_cur[2])
            J = np.zeros((len(pred), 4), dtype=float)
            for j in range(4):
                h = 1e-4
                hi = theta_cur.copy()
                lo = theta_cur.copy()
                hi[j] *= math.exp(h)
                lo[j] *= math.exp(-h)
                yp = self._forward_obs(typ, force, g, hi[0], hi[1], hi[2])
                ym = self._forward_obs(typ, force, g, lo[0], lo[1], lo[2])
                J[:, j] = (yp - ym) / (2.0 * h)
            H = prior_prec + J.T @ Q_inv @ J
            rhs = J.T @ Q_inv @ (obs - pred) - prior_prec @ (log_mu - log_mu0)
            step = np.linalg.solve(H + 1e-9 * np.eye(4), rhs)
            step = np.clip(step, -1.5, 1.5)
            log_mu = log_mu + step
            if np.linalg.norm(step) < 1e-6:
                break

        # Recompute Jacobian at final converged MAP estimate before posterior covariance
        theta_fin = np.exp(log_mu)
        J_fin = np.zeros((len(obs), 4), dtype=float)
        for j in range(4):
            h = 1e-4
            hi = theta_fin.copy()
            lo = theta_fin.copy()
            hi[j] *= math.exp(h)
            lo[j] *= math.exp(-h)
            yp = self._forward_obs(typ, force, g, hi[0], hi[1], hi[2])
            ym = self._forward_obs(typ, force, g, lo[0], lo[1], lo[2])
            J_fin[:, j] = (yp - ym) / (2.0 * h)
        post_cov = np.linalg.pinv(prior_prec + J_fin.T @ Q_inv @ J_fin)
        post_var = np.maximum(np.diag(post_cov), 0.0)
        # Exact inverse log-normal moment mapping
        post_means = np.exp(log_mu + 0.5 * post_var)
        post_stds = post_means * np.sqrt(np.maximum(np.expm1(post_var), 1e-10))
        mass_std_ratio = float(post_stds[0] / max(prior_stds[0], 1e-9))
        for i, n in enumerate(self.PARAM_NAMES):
            setattr(b, n, GaussianParam(max(1e-8, float(post_means[i])), max(1e-4, float(post_stds[i]))))

        # Keep radial compliance mode synchronized with calibrated stiffness
        if typ == "micro_squeeze" and p.compliance_modes:
            for mode in p.compliance_modes:
                if mode.axis == "radial":
                    k_mean = max(b.stiffness_npm.mean, 1e-6)
                    k_rel = b.stiffness_npm.relative_uncertainty()
                    mode.gain_mpn = GaussianParam(1.0 / k_mean, k_rel / k_mean)

        # Propagate ONLY genuine mass uncertainty shrinkage to coupled contained fluid bodies
        if mass_std_ratio < 0.99:
            for other in world.bodies:
                if other.container_id == body_id and other.fill_ratio_belief is not None:
                    other.fill_ratio_belief.std = max(1e-4, other.fill_ratio_belief.std * mass_std_ratio)

        after = {n: getattr(b, n).to_list() for n in self.PARAM_NAMES}
        info = 0.5 * math.log(
            max(float(np.linalg.det(np.diag(log_var0))), 1e-300)
            / max(float(np.linalg.det(post_cov)), 1e-300)
        )
        return {
            "before_belief": before,
            "after_belief": after,
            "residual": res0,
            "z_score": mahal,
            "mahalanobis": mahal,
            "outlier_damped": damped,
            "info_gain_nats": float(max(0.0, info)),
        }


class SafeActiveProber:
    def needs_probing(self, world, body_id, uncertainty_thresh=0.25):
        body = world.get_body(body_id)
        if any(p.belief.max_relative_uncertainty() > uncertainty_thresh for p in body.nuxels):
            return True
        for other in world.bodies:
            if other.container_id == body_id and other.fill_ratio_belief is not None:
                if other.fill_ratio_belief.relative_uncertainty() > uncertainty_thresh:
                    return True
        return False

    def select_safe_probe(self, world, body_id, pid=None, k_safe=2.0, candidate_forces=None):
        """Chance-constrained D-optimal active probe selector (abstains when no safe positive force exists)."""
        p = world.get_nuxel(body_id, pid or world.get_body(body_id).nuxels[0].pid)
        limit = float(p.belief.yield_force_n.lower_bound(k_safe))
        if limit <= 1e-6:
            rejected = 3 * (len(candidate_forces) if candidate_forces is not None else 6)
            return {
                "abstained": True,
                "reason": "zero_safe_yield_margin",
                "probe_action": None,
                "expected_info_gain_nats": 0.0,
                "safe_limit_n": float(limit),
                "safety_margin_n": float(limit),
                "rejected_unsafe_count": rejected,
                "all_candidates_scored": [],
            }
        if candidate_forces is None:
            scaled = [round(frac * limit, 4) for frac in (0.15, 0.35, 0.60, 0.80, 0.96) if frac * limit > 1e-5]
            base = [f for f in (0.5, 1.0, 2.0, 4.0, 8.0, 15.0) if f <= limit]
            forces = sorted(set(scaled + base))
        else:
            forces = candidate_forces
        calibrator = HierarchicalBayesianCalibrator()
        candidates = []
        rejected = 0
        prior_means = np.array([max(getattr(p.belief, n).mean, 1e-8) for n in calibrator.PARAM_NAMES], dtype=float)
        prior_stds = np.array([max(getattr(p.belief, n).std, 1e-5) for n in calibrator.PARAM_NAMES], dtype=float)
        log_var0 = np.maximum(np.log1p((prior_stds / prior_means) ** 2), 1e-8)
        prior_prec = np.diag(1.0 / log_var0)
        for typ in ("micro_lift", "micro_squeeze", "micro_push"):
            Q_inv = np.diag(1.0 / (calibrator._channel_noise_std(typ, None, None) ** 2))
            for force in forces:
                if force > limit or force <= 0.0:
                    rejected += 1
                    continue
                action = {"probe_type": typ, "force_n": float(force)}
                _, J = calibrator.predict_probe_observation(world, body_id, p.pid, action, log_space=True)
                post = np.linalg.pinv(prior_prec + J.T @ Q_inv @ J)
                gain = 0.5 * math.log(
                    max(float(np.linalg.det(np.diag(log_var0))), 1e-300)
                    / max(float(np.linalg.det(post)), 1e-300)
                )
                candidates.append((max(0.0, gain), action, limit - force))
        if not candidates:
            return {
                "abstained": True,
                "reason": "no_safe_candidate_force",
                "probe_action": None,
                "expected_info_gain_nats": 0.0,
                "safe_limit_n": float(limit),
                "safety_margin_n": float(limit),
                "rejected_unsafe_count": rejected,
                "all_candidates_scored": [],
            }
        candidates.sort(key=lambda x: x[0], reverse=True)
        gain, action, margin = candidates[0]
        return {
            "abstained": False,
            "probe_action": action,
            "expected_info_gain_nats": float(gain),
            "safe_limit_n": float(limit),
            "safety_margin_n": float(margin),
            "rejected_unsafe_count": rejected,
            "all_candidates_scored": [{"probe_action": a, "info_gain_nats": float(g)} for g, a, _ in candidates],
        }
