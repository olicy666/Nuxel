"""Four closed-loop 7-DoF Franka Panda manipulation tasks benchmarking Nuxel vs Geometry-Only baselines.

Tasks (100% real MuJoCo 4.1.0 contact forces, friction cones, articulated joints, and 7-DoF Jacobian IK):
  1. `anti_collapse_stack`: Mental MuJoCo rollout detects stack instability & unstacks fragile cup before moving base.
  2. `cross_physics_transport`: Zero-shot grip-force & motion adaptation across Lunar/Mars/Earth/High-G and icy/rough friction.
  3. `hollow_fragile_grasp`: Differentiates hollow fragile vessels vs heavy solid cylinders via CSG + yield-force CBF.
  4. `articulated_drawer_open`: Uses Nuxel JointEdge (axis, limits, friction) to pull prismatic drawers along their rail.

Evaluates 4 cleanly separated methods:
  - `geometry_only`: 3D poses & sizes only; fixed Earth industrial grip (24 N), no JointEdge, no mental rollout.
  - `no_rollout`: Geometry + Nuxel materials + JointEdge, but NO Nuxel mental MuJoCo rollout.
  - `nuxel_vlm_noisy`: Full Nuxel closed-loop planning using realistic v0.7 4B dual-view perceptual noise
    (pos sigma=2.6mm, ext sigma=3.2mm, material rel sigma=5%, joint limit sigma=5mm).
  - `nuxel_closedloop`: Full Nuxel closed-loop planning from exact Nuxel world.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..bridges.mujoco_bridge import MuJoCoVerifier
from ..factory import make_hollow_vessel
from ..field import PhysicsField
from ..interactions import JointEdge
from ..primitives import GaussianParam, MaterialBelief, Nuxel, NuxelBody, quat_to_rotmat
from ..world import NuxelWorld
from .franka import FrankaController, compile_world_with_franka, topdown_rotmat

EMBODIED_TASKS = (
    "anti_collapse_stack",
    "cross_physics_transport",
    "hollow_fragile_grasp",
    "articulated_drawer_open",
)

EMBODIED_METHODS = (
    "geometry_only",
    "no_rollout",
    "nuxel_vlm_noisy",
    "nuxel_closedloop",
)


def _belief(m: float, mu: float, k: float, yf: float, rel_m: float = 0.08) -> MaterialBelief:
    return MaterialBelief(
        mass_kg=GaussianParam(m, rel_m * m),
        friction=GaussianParam(mu, 0.06 * mu),
        stiffness_npm=GaussianParam(k, 0.08 * k),
        damping_ratio=GaussianParam(0.6, 0.05),
        yield_force_n=GaussianParam(yf, 0.08 * yf),
    )


def _table(tx: float = 0.65, ty: float = 0.55, tz: float = 0.05) -> NuxelBody:
    return NuxelBody(
        "table",
        "fixed",
        [
            Nuxel(
                "p0",
                [0.0, 0.0, -tz],
                [1.0, 0.0, 0.0, 0.0],
                [tx, ty, tz],
                [0.12, 0.12],
                belief=_belief(50.0, 0.50, 12000.0, 800.0, rel_m=0.0),
            )
        ],
    )


def sample_embodied_scene(task: str, seed: int) -> tuple[NuxelWorld, dict[str, Any]]:
    """Deterministically sample a physically valid 7-DoF manipulation scene & goal specification."""
    rng = np.random.default_rng(100_000 + 997 * EMBEDDED_TASK_IDX[task] + int(seed))

    if task == "anti_collapse_stack":
        is_stacked = (int(seed) % 10) < 7  # 70% stacked (collapse risk), 30% side-by-side (safe direct pick)
        bx = float(np.round(rng.uniform(0.02, 0.12), 3))
        by = float(np.round(rng.uniform(-0.08, 0.08), 3))
        bsx = float(np.round(rng.uniform(0.044, 0.052), 3))
        bsy = float(np.round(rng.uniform(0.036, 0.042), 3))
        bsz = float(np.round(rng.uniform(0.036, 0.042), 3))
        bmass = float(np.round(rng.uniform(0.55, 0.85), 2))
        bmu = float(np.round(rng.uniform(0.45, 0.65), 2))

        cr = float(np.round(rng.uniform(0.032, 0.037), 3))
        ch = float(np.round(rng.uniform(0.038, 0.044), 3))
        cwall = 0.008
        cmass = float(np.round(rng.uniform(0.16, 0.26), 2))
        cmu = float(np.round(rng.uniform(0.42, 0.58), 2))
        cyf = float(np.round(rng.uniform(8.5, 12.5), 1))

        base_body = NuxelBody(
            "target_block",
            "rigid",
            [
                Nuxel(
                    "p0",
                    [bx, by, bsz + 0.001],
                    [1, 0, 0, 0],
                    [bsx, bsy, bsz],
                    [0.16, 0.16],
                    belief=_belief(bmass, bmu, 45000.0, 95.0),
                )
            ],
        )
        if is_stacked:
            cx = float(np.round(bx + rng.uniform(-0.006, 0.006), 3))
            cy = float(np.round(by + rng.uniform(-0.006, 0.006), 3))
            cz = round(2.0 * bsz + ch + 0.002, 4)
        else:
            cx = bx
            cy = float(np.round(by + (0.16 if by <= 0.0 else -0.16), 3))
            cz = round(ch + 0.001, 4)

        cup_body = make_hollow_vessel(
            "fragile_cup",
            "elastoplastic",
            (cx, cy),
            cr,
            ch,
            cwall,
            _belief(cmass, cmu, 18000.0, cyf),
            is_bowl=False,
        )
        # Shift cup to exact vertical stack height `cz`
        dz_cup = cz - float(cup_body.nuxels[0].pos[2])
        for p in cup_body.nuxels:
            p.pos = np.asarray(p.pos, dtype=float) + np.array([0.0, 0.0, dz_cup])

        # Always place goal_xy on the OPPOSITE side of target_block from fragile_cup (fair on side-by-side seeds!)
        goal_dir = -1.0 if by <= 0.0 else 1.0
        goal_xy = (bx, float(np.round(by + goal_dir * 0.17, 3)))
        stage_xy = (float(np.round(bx - 0.11, 3)), float(np.round(by - goal_dir * 0.16, 3)))
        world = NuxelWorld(field=PhysicsField(gravity_mps2=(0.0, 0.0, -9.81)), bodies=[_table(), base_body, cup_body])
        meta = {
            "task": task,
            "seed": int(seed),
            "target_id": "target_block",
            "fragile_id": "fragile_cup",
            "is_stacked": bool(is_stacked),
            "goal_xy": goal_xy,
            "stage_xy": stage_xy,
            "body_colors": {
                "table": "0.42 0.46 0.53 1",
                "target_block": "0.14 0.45 0.78 1",
                "fragile_cup": "0.90 0.34 0.22 1",
            },
        }
        return world, meta

    if task == "cross_physics_transport":
        # Four distinct physical regimes: Lunar fragile, Mars light, Earth slippery, High-G heavy
        regimes = (
            ("lunar_fragile", 1.62, (0.28, 0.50), (0.38, 0.56), (6.5, 9.5)),
            ("mars_slippery", 3.72, (0.65, 1.05), (0.14, 0.20), (45.0, 75.0)),
            ("earth_icy",     9.81, (0.70, 1.10), (0.14, 0.20), (95.0, 145.0)),
            ("highg_heavy",  14.20, (0.80, 1.15), (0.22, 0.30), (120.0, 180.0)),
        )
        r_name, g_mag, m_rng, mu_rng, yf_rng = regimes[int(seed) % len(regimes)]
        mass = float(np.round(rng.uniform(*m_rng), 2))
        mu = float(np.round(rng.uniform(*mu_rng), 2))
        yf = float(np.round(rng.uniform(*yf_rng), 1))
        # Ensure physically feasible grip window [1.5 * mg/(2*mu), 0.70 * yf]
        min_req = 1.50 * mass * g_mag / max(2.0 * mu, 0.1)
        if yf < min_req * 1.75:
            yf = round(min_req * 1.85, 1)

        bx = float(np.round(rng.uniform(0.02, 0.12), 3))
        by = float(np.round(rng.uniform(-0.14, -0.05), 3))
        sx, sy, sz = 0.044, 0.036, 0.040
        cargo = NuxelBody(
            "cargo",
            "rigid" if yf > 20.0 else "elastoplastic",
            [
                Nuxel(
                    "p0",
                    [bx, by, sz + 0.001],
                    [1, 0, 0, 0],
                    [sx, sy, sz],
                    [0.16, 0.16],
                    belief=_belief(mass, mu, 40000.0, yf),
                )
            ],
        )
        goal_xy = (bx, float(np.round(by + 0.20, 3)))
        world = NuxelWorld(field=PhysicsField(gravity_mps2=(0.0, 0.0, -g_mag)), bodies=[_table(), cargo])
        meta = {
            "task": task,
            "seed": int(seed),
            "regime_tag": r_name,
            "gravity_mag": g_mag,
            "target_id": "cargo",
            "goal_xy": goal_xy,
            "body_colors": {
                "table": "0.42 0.46 0.53 1",
                "cargo": "0.10 0.62 0.56 1" if "icy" in r_name or "slip" in r_name else "0.86 0.52 0.14 1",
            },
        }
        return world, meta

    if task == "hollow_fragile_grasp":
        is_hollow = (int(seed) % 2 == 0)
        bx = float(np.round(rng.uniform(0.02, 0.14), 3))
        by = float(np.round(rng.uniform(-0.10, 0.10), 3))
        rad = float(np.round(rng.uniform(0.034, 0.039), 3))
        hz = float(np.round(rng.uniform(0.046, 0.054), 3))
        if is_hollow:
            mass = float(np.round(rng.uniform(0.15, 0.26), 2))
            mu = float(np.round(rng.uniform(0.40, 0.56), 2))
            yf = float(np.round(rng.uniform(6.5, 10.5), 1))
            obj = make_hollow_vessel(
                "vessel",
                "elastoplastic",
                (bx, by),
                rad,
                hz,
                0.008,
                _belief(mass, mu, 16000.0, yf),
                is_bowl=False,
            )
            col = "0.88 0.34 0.24 1"
        else:
            mass = float(np.round(rng.uniform(1.15, 1.75), 2))
            mu = float(np.round(rng.uniform(0.22, 0.32), 2))
            yf = float(np.round(rng.uniform(95.0, 160.0), 1))
            obj = NuxelBody(
                "vessel",
                "rigid",
                [
                    Nuxel(
                        "p0",
                        [bx, by, hz + 0.001],
                        [1, 0, 0, 0],
                        [rad, rad, hz],
                        [0.18, 1.00],
                        belief=_belief(mass, mu, 80000.0, yf),
                    )
                ],
            )
            col = "0.22 0.42 0.68 1"
        world = NuxelWorld(field=PhysicsField(gravity_mps2=(0.0, 0.0, -9.81)), bodies=[_table(), obj])
        meta = {
            "task": task,
            "seed": int(seed),
            "target_id": "vessel",
            "is_hollow": bool(is_hollow),
            "body_colors": {"table": "0.42 0.46 0.53 1", "vessel": col},
        }
        return world, meta

    if task == "articulated_drawer_open":
        axis_choices = (
            ("+X", np.array([1.0, 0.0, 0.0])),
            ("+Y", np.array([0.0, 1.0, 0.0])),
            ("-Y", np.array([0.0, -1.0, 0.0])),
        )
        ax_name, ax_vec = axis_choices[int(seed) % len(axis_choices)]
        if ax_name == "+X":
            dx, dy = float(np.round(rng.uniform(-0.04, 0.04), 3)), float(np.round(rng.uniform(-0.08, 0.08), 3))
        elif ax_name == "+Y":
            dx, dy = float(np.round(rng.uniform(0.02, 0.12), 3)), float(np.round(rng.uniform(-0.14, -0.06), 3))
        else:
            dx, dy = float(np.round(rng.uniform(0.02, 0.12), 3)), float(np.round(rng.uniform(0.06, 0.14), 3))

        dsx, dsy, dsz = 0.075, 0.068, 0.040
        zc = round(dsz + 0.015, 4)
        lim = float(np.round(rng.uniform(0.18, 0.25), 2))
        j_fric = float(np.round(rng.uniform(1.0, 2.4), 1))
        j_damp = float(np.round(rng.uniform(1.0, 2.2), 1))
        dmass = float(np.round(rng.uniform(0.85, 1.45), 2))

        # Drawer main box + top pinchable handle rib aligned perpendicular to pull axis
        h_sx = 0.016 if ax_name == "+X" else 0.036
        h_sy = 0.036 if ax_name == "+X" else 0.016
        h_sz = 0.024
        h_pos = [dx, dy, round(zc + dsz + h_sz - 0.002, 4)]

        drawer = NuxelBody(
            "drawer",
            "articulated",
            [
                Nuxel(
                    "p0",
                    [dx, dy, zc],
                    [1, 0, 0, 0],
                    [dsx, dsy, dsz],
                    [0.14, 0.14],
                    belief=_belief(dmass, 0.48, 50000.0, 85.0),
                ),
                Nuxel(
                    "p1",
                    h_pos,
                    [1, 0, 0, 0],
                    [h_sx, h_sy, h_sz],
                    [0.16, 0.16],
                    belief=_belief(0.12, 0.65, 50000.0, 85.0),
                    level=1,
                    parent_pid="p0",
                ),
            ],
        )
        # Distractor block placed safely out of drawer travel corridor
        dist_y = 0.24 if dy <= 0.0 else -0.24
        distractor = NuxelBody(
            "distractor",
            "rigid",
            [
                Nuxel(
                    "p0",
                    [0.08, dist_y, 0.041],
                    [1, 0, 0, 0],
                    [0.040, 0.040, 0.040],
                    [0.18, 0.18],
                    belief=_belief(0.60, 0.50, 40000.0, 60.0),
                )
            ],
        )
        joint = JointEdge(
            eid="j_drawer",
            pair=("table.p0", "drawer.p0"),
            joint_type="prismatic",
            axis=ax_vec.copy(),
            anchor=np.zeros(3),
            limits=(0.0, lim),
            damping_belief=GaussianParam(j_damp, 0.15),
            static_friction_belief=GaussianParam(j_fric, 0.15),
        )
        world = NuxelWorld(
            field=PhysicsField(gravity_mps2=(0.0, 0.0, -9.81)),
            bodies=[_table(), drawer, distractor],
            interactions=[joint],
        )
        meta = {
            "task": task,
            "seed": int(seed),
            "target_id": "drawer",
            "axis_name": ax_name,
            "axis_vec": ax_vec.tolist(),
            "rail_limit": lim,
            "body_colors": {
                "table": "0.42 0.46 0.53 1",
                "drawer": "0.88 0.56 0.14 1",
                "distractor": "0.35 0.42 0.52 1",
            },
        }
        return world, meta

    raise ValueError(f"Unknown embodied task: {task!r}")


EMBEDDED_TASK_IDX = {name: i for i, name in enumerate(EMBODIED_TASKS)}


def perturb_world_vlm_noise(world: NuxelWorld, seed: int) -> NuxelWorld:
    """Inject calibrated perceptual noise matching v0.7 Qwen3-VL-4B Dual-View empirical errors
    (PosMAE ~ 2.58 mm, ExtMAE ~ 3.20 mm, material rel ~ 5%, joint limit ~ 5 mm)."""
    rng = np.random.default_rng(777_000 + int(seed))
    pw = copy.deepcopy(world)
    for b in pw.bodies:
        if b.regime == "fixed":
            continue
        dp = rng.normal(0.0, 0.0026, size=3)
        dp[2] *= 0.6  # table-contact z is more accurate
        for p in b.nuxels:
            p.pos = np.asarray(p.pos, dtype=float) + dp
            if p.sign >= 0:
                ds = rng.normal(0.0, 0.0020, size=3)
                p.size = np.maximum(np.asarray(p.size, dtype=float) + ds, 0.008)
                for attr in ("mass_kg", "friction", "yield_force_n"):
                    gp = getattr(p.belief, attr)
                    factor = float(np.clip(1.0 + rng.normal(0.0, 0.05), 0.82, 1.18))
                    setattr(p.belief, attr, GaussianParam(gp.mean * factor, gp.std))
    for e in pw.interactions:
        if isinstance(e, JointEdge):
            lim_hi = max(0.08, float(e.limits[1]) + float(rng.normal(0.0, 0.005)))
            e.limits = (0.0, lim_hi)
            sf = max(0.2, float(e.static_friction_belief.mean) * float(np.clip(1.0 + rng.normal(0.0, 0.06), 0.8, 1.2)))
            e.static_friction_belief = GaussianParam(sf, e.static_friction_belief.std)
    return pw


def _compute_cbf_grip_force(body: NuxelBody, g_mag: float, extra_pull_n: float = 0.0) -> float:
    """Exact Coulomb-friction + CBF yield-force safe finger normal force from Nuxel beliefs."""
    solids = [p for p in body.nuxels if p.sign >= 0]
    m_mean = sum(float(p.belief.mass_kg.mean) for p in solids)
    m_std = sum(float(p.belief.mass_kg.std) for p in solids)
    mu_min = min(max(float(p.belief.friction.mean) - float(p.belief.friction.std), 0.06) for p in solids)
    yf_min = min(float(p.belief.yield_force_n.mean) for p in solids)

    # Normal force per finger required so 2 * mu * F_n >= safety * (load)
    load_n = 1.55 * (m_mean + 0.5 * m_std) * max(g_mag, 0.5) + 1.55 * extra_pull_n
    f_needed = load_n / max(2.0 * mu_min, 0.12)
    f_cap = 0.62 * yf_min
    if f_needed > f_cap:
        return max(1.5, 0.70 * yf_min)
    return float(np.clip(max(f_needed, 2.2), 2.2, min(f_cap, 65.0)))


def _mental_rollout_detects_collapse(perceived_world: NuxelWorld, target_id: str) -> dict[str, Any]:
    """Run a real fast MuJoCo mental rollout on the perceived Nuxel world BEFORE touching the real arm.
    Simulates pulling `target_id` sideways/upward and checks if any other body tips > 18 deg or drops > 15 mm.
    """
    verifier = MuJoCoVerifier()
    tb = perceived_world.get_body(target_id)
    g_mag = abs(float(perceived_world.field.gravity_mps2[2]))
    m_t = tb.total_mass_belief().mean
    # Virtual probe pull laterally on target body
    f_pull = np.array([0.0, 2.2 * m_t * g_mag + 3.0, 0.5 * m_t * g_mag, 0.0, 0.0, 0.0], dtype=float)
    res = verifier.verify_rollout(perceived_world, applied_forces={target_id: f_pull}, duration_s=0.35, timestep=0.002)

    disturbed: list[str] = []
    for b in perceived_world.bodies:
        if b.regime == "fixed" or b.id == target_id:
            continue
        p0 = np.asarray(res["initial_poses"][b.id]["pos"], dtype=float)
        p1 = np.asarray(res["final_poses"][b.id]["pos"], dtype=float)
        q0 = np.asarray(res["initial_poses"][b.id]["quat"], dtype=float)
        q1 = np.asarray(res["final_poses"][b.id]["quat"], dtype=float)
        z0 = quat_to_rotmat(q0)[:, 2]
        z1 = quat_to_rotmat(q1)[:, 2]
        tilt_deg = float(np.rad2deg(np.arccos(np.clip(np.dot(z0, z1), -1.0, 1.0))))
        drop_m = float(p0[2] - p1[2])
        if tilt_deg > 18.0 or drop_m > 0.015 or (b.id in res["tipping_events"]) or (b.id in res["crush_events"]):
            disturbed.append(b.id)
    return {
        "collapse_predicted": len(disturbed) > 0,
        "disturbed_bodies": disturbed,
        "rollout_passed": bool(res["passed"]),
    }


def _pick_and_place(
    ctrl: FrankaController,
    obj_pos: np.ndarray,
    obj_half_y: float,
    goal_pos: np.ndarray,
    grip_force_n: float,
    lift_z: float = 0.24,
    yaw_rad: float = 0.0,
    frame_cb=None,
) -> None:
    R = topdown_rotmat(yaw_rad)
    open_w = min(0.066, obj_half_y + 0.024)
    close_w = max(0.0, obj_half_y - 0.025)
    ctrl.set_finger_max_force(max(12.0, grip_force_n))
    above_pick = np.array([obj_pos[0], obj_pos[1], max(lift_z, obj_pos[2] + 0.14)])
    at_pick = np.array([obj_pos[0], obj_pos[1], obj_pos[2] + 0.002])
    above_goal = np.array([goal_pos[0], goal_pos[1], max(lift_z, goal_pos[2] + 0.14)])
    pre_place = np.array([goal_pos[0], goal_pos[1], goal_pos[2] + 0.030])
    # Compliant soft touch-down 5 mm above table: zero free-fall drop shock AND zero stiff arm ramming!
    at_goal = np.array([goal_pos[0], goal_pos[1], goal_pos[2] + 0.005])

    ctrl.move_to(above_pick, duration_s=0.45, finger_width=open_w, target_rotmat=R, frame_cb=frame_cb)
    ctrl.move_to(at_pick, duration_s=0.42, finger_width=open_w, target_rotmat=R, frame_cb=frame_cb)
    ctrl.grip(close_w, duration_s=0.42, target_force_n=grip_force_n, frame_cb=frame_cb)
    ctrl.move_to(above_pick, duration_s=0.52, finger_width=close_w, target_rotmat=R, frame_cb=frame_cb)
    ctrl.move_to(above_goal, duration_s=0.55, finger_width=close_w, target_rotmat=R, frame_cb=frame_cb)
    ctrl.move_to(pre_place, duration_s=0.38, finger_width=close_w, target_rotmat=R, frame_cb=frame_cb)
    ctrl.set_arm_stiffness_scale(0.30)
    ctrl.move_to(at_goal, duration_s=0.42, finger_width=close_w, target_rotmat=R, frame_cb=frame_cb)
    ctrl.grip(open_w, duration_s=0.28, target_force_n=max(12.0, grip_force_n), frame_cb=frame_cb)
    ctrl.set_arm_stiffness_scale(1.0)
    ctrl.move_to(above_goal, duration_s=0.35, finger_width=open_w, target_rotmat=R, frame_cb=frame_cb)
    ctrl.settle(duration_s=0.25, frame_cb=frame_cb)


def run_embodied_episode(
    task: str,
    method: str,
    seed: int,
    record_frames: bool = False,
    width: int = 640,
    height: int = 480,
    camera: str = "hero_cam",
) -> dict[str, Any]:
    """Execute one complete real 7-DoF Franka Panda MuJoCo episode and return strict metrics (+ optional RGB frames)."""
    import mujoco

    assert task in EMBODIED_TASKS, f"Unknown task {task!r}"
    assert method in EMBODIED_METHODS, f"Unknown method {method!r}"

    gt_world, meta = sample_embodied_scene(task, seed)
    if method == "nuxel_vlm_noisy":
        perceived_world = perturb_world_vlm_noise(gt_world, seed)
    else:
        perceived_world = copy.deepcopy(gt_world)

    xml = compile_world_with_franka(
        gt_world,
        finger_max_force_n=40.0,
        timestep=0.002,
        width=width,
        height=height,
        body_colors=meta.get("body_colors"),
    )
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    ctrl = FrankaController(model, data, world=gt_world)
    ctrl.settle(duration_s=0.12)
    ctrl.clear_monitor()

    frames: list[np.ndarray] = []
    renderer = mujoco.Renderer(model, height=height, width=width) if record_frames else None
    step_notes: list[dict[str, Any]] = []
    phase_label = ["Init"]

    def _on_frame(m, d, mon):
        if renderer is None:
            return
        renderer.update_scene(d, camera=camera)
        frames.append(np.asarray(renderer.render(), dtype=np.uint8).copy())
        step_notes.append({
            "t": round(float(d.time), 3),
            "phase": phase_label[0],
            "max_finger_f": round(float(mon.max_finger_force_n), 2),
            "crushes": list(mon.crush_events),
        })

    cb = _on_frame if record_frames else None
    g_mag = abs(float(perceived_world.field.gravity_mps2[2]))
    names = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i): i for i in range(model.nbody)}

    def _body_pos(bid: str) -> np.ndarray:
        return np.asarray(data.xpos[names[bid]], dtype=float).copy()

    def _body_tilt_deg(bid: str, init_z: np.ndarray) -> float:
        cur_z = np.asarray(data.xmat[names[bid]], dtype=float).reshape(3, 3)[:, 2]
        return float(np.rad2deg(np.arccos(np.clip(np.dot(cur_z, init_z), -1.0, 1.0))))

    init_pos_map = {b.id: _body_pos(b.id) for b in gt_world.bodies if b.regime != "fixed"}
    init_z_map = {
        b.id: np.asarray(data.xmat[names[b.id]], dtype=float).reshape(3, 3)[:, 2].copy()
        for b in gt_world.bodies if b.regime != "fixed"
    }

    plan_info: dict[str, Any] = {}
    if cb is not None:
        _on_frame(model, data, ctrl.monitor)

    # ------------------------------------------------------------------
    # Task 1: Anti-Collapse Stack Relocation
    # ------------------------------------------------------------------
    if task == "anti_collapse_stack":
        tid = meta["target_id"]
        fid = meta["fragile_id"]
        tb = perceived_world.get_body(tid)
        fb = perceived_world.get_body(fid)
        t_p0 = tb.nuxels[0]
        f_p0 = fb.nuxels[0]
        gx, gy = meta["goal_xy"]
        sx, sy = meta["stage_xy"]

        use_rollout = method in ("nuxel_closedloop", "nuxel_vlm_noisy")
        need_unstack = False
        if use_rollout:
            phase_label[0] = "Nuxel Mental Rollout"
            roll_diag = _mental_rollout_detects_collapse(perceived_world, tid)
            need_unstack = roll_diag["collapse_predicted"]
            plan_info["mental_rollout"] = roll_diag
        else:
            plan_info["mental_rollout"] = None

        f_cup = 24.0 if method == "geometry_only" else _compute_cbf_grip_force(fb, g_mag)
        f_blk = 24.0 if method == "geometry_only" else _compute_cbf_grip_force(tb, g_mag)

        if need_unstack:
            phase_label[0] = "Unstack Fragile Cup (CBF)"
            _pick_and_place(
                ctrl,
                obj_pos=np.asarray(f_p0.pos, dtype=float),
                obj_half_y=float(f_p0.size[1]),
                goal_pos=np.array([sx, sy, float(f_p0.size[2]) + 0.002]),
                grip_force_n=f_cup,
                lift_z=float(f_p0.pos[2]) + 0.12,
                frame_cb=cb,
            )
            phase_label[0] = "Relocate Target Block"
            _pick_and_place(
                ctrl,
                obj_pos=np.asarray(t_p0.pos, dtype=float),
                obj_half_y=float(t_p0.size[1]),
                goal_pos=np.array([gx, gy, float(t_p0.size[2]) + 0.002]),
                grip_force_n=f_blk,
                lift_z=0.22,
                frame_cb=cb,
            )
        else:
            phase_label[0] = "Direct Pick Target"
            # Direct pick (if stacked, robot pulls base laterally/upward right under the cup!)
            _pick_and_place(
                ctrl,
                obj_pos=np.asarray(t_p0.pos, dtype=float),
                obj_half_y=float(t_p0.size[1]),
                goal_pos=np.array([gx, gy, float(t_p0.size[2]) + 0.002]),
                grip_force_n=f_blk,
                lift_z=0.22,
                frame_cb=cb,
            )

        t_fin = _body_pos(tid)
        f_fin = _body_pos(fid)
        goal_err = float(np.linalg.norm(t_fin[:2] - np.array([gx, gy])))
        cup_tilt = _body_tilt_deg(fid, init_z_map[fid])
        no_crush = len(ctrl.monitor.crush_events) == 0
        # Also detect uncontrolled drop if cup was stacked and wasn't unstacked
        cup_dropped_uncontrolled = bool(meta["is_stacked"] and (not need_unstack) and (init_pos_map[fid][2] - f_fin[2] > 0.025))
        success = bool(goal_err < 0.06 and cup_tilt < 35.0 and no_crush and (not cup_dropped_uncontrolled))
        metrics = {
            "success": success,
            "goal_err_m": round(goal_err, 4),
            "cup_tilt_deg": round(cup_tilt, 2),
            "cup_dropped_uncontrolled": cup_dropped_uncontrolled,
            "unstacked": need_unstack,
            "crush_events": list(ctrl.monitor.crush_events),
            "max_contact_force_by_body": {k: round(v, 2) for k, v in ctrl.monitor.max_contact_force_by_body.items()},
        }

    # ------------------------------------------------------------------
    # Task 2: Cross-Physics Transport (Friction x Gravity)
    # ------------------------------------------------------------------
    elif task == "cross_physics_transport":
        tid = meta["target_id"]
        tb = perceived_world.get_body(tid)
        p0 = tb.nuxels[0]
        gx, gy = meta["goal_xy"]
        if method == "geometry_only":
            grip_f = 13.5  # Fixed Earth-tuned grip: slips on icy/high-G, crushes lunar fragile!
        else:
            grip_f = _compute_cbf_grip_force(tb, g_mag)
        plan_info["grip_force_n"] = round(grip_f, 2)

        phase_label[0] = f"Transport (g={meta['gravity_mag']:.2f}, F={grip_f:.1f}N)"
        _pick_and_place(
            ctrl,
            obj_pos=np.asarray(p0.pos, dtype=float),
            obj_half_y=float(p0.size[1]),
            goal_pos=np.array([gx, gy, float(p0.size[2]) + 0.002]),
            grip_force_n=grip_f,
            lift_z=0.22,
            frame_cb=cb,
        )
        t_fin = _body_pos(tid)
        goal_err = float(np.linalg.norm(t_fin[:2] - np.array([gx, gy])))
        tilt = _body_tilt_deg(tid, init_z_map[tid])
        no_crush = len(ctrl.monitor.crush_events) == 0
        success = bool(goal_err < 0.055 and tilt < 40.0 and no_crush)
        metrics = {
            "success": success,
            "regime_tag": meta["regime_tag"],
            "goal_err_m": round(goal_err, 4),
            "tilt_deg": round(tilt, 2),
            "grip_force_n": round(grip_f, 2),
            "crush_events": list(ctrl.monitor.crush_events),
            "max_contact_force_n": round(ctrl.monitor.max_contact_force_by_body.get(tid, 0.0), 2),
        }

    # ------------------------------------------------------------------
    # Task 3: Hollow Fragile Vessel vs Heavy Solid Cylinder Grasp
    # ------------------------------------------------------------------
    elif task == "hollow_fragile_grasp":
        tid = meta["target_id"]
        tb = perceived_world.get_body(tid)
        p0 = tb.nuxels[0]
        if method == "geometry_only":
            grip_f = 26.0  # Fixed industrial grip: crushes fragile hollow cups!
        else:
            grip_f = _compute_cbf_grip_force(tb, g_mag)
        plan_info["grip_force_n"] = round(grip_f, 2)

        R = topdown_rotmat(0.0)
        open_w = min(0.066, float(p0.size[1]) + 0.024)
        close_w = max(0.0, float(p0.size[1]) - 0.025)
        ctrl.set_finger_max_force(max(12.0, grip_f))
        above = np.array([float(p0.pos[0]), float(p0.pos[1]), 0.24])
        at_obj = np.array([float(p0.pos[0]), float(p0.pos[1]), float(p0.pos[2])])

        phase_label[0] = f"Grasp ({'Hollow' if meta['is_hollow'] else 'Solid'}, F={grip_f:.1f}N)"
        ctrl.move_to(above, duration_s=0.45, finger_width=open_w, target_rotmat=R, frame_cb=cb)
        ctrl.move_to(at_obj, duration_s=0.38, finger_width=open_w, target_rotmat=R, frame_cb=cb)
        ctrl.grip(close_w, duration_s=0.36, target_force_n=grip_f, frame_cb=cb)
        phase_label[0] = "Lift & Hold"
        ctrl.move_to(above, duration_s=0.55, finger_width=close_w, target_rotmat=R, frame_cb=cb)
        ctrl.settle(duration_s=0.30, frame_cb=cb)

        fin_pos = _body_pos(tid)
        lift_dz = float(fin_pos[2] - init_pos_map[tid][2])
        no_crush = len(ctrl.monitor.crush_events) == 0
        success = bool(lift_dz >= 0.095 and no_crush)
        metrics = {
            "success": success,
            "is_hollow": meta["is_hollow"],
            "lift_dz_m": round(lift_dz, 4),
            "grip_force_n": round(grip_f, 2),
            "crush_events": list(ctrl.monitor.crush_events),
            "max_contact_force_n": round(ctrl.monitor.max_contact_force_by_body.get(tid, 0.0), 2),
            "yield_threshold_n": round(ctrl.yield_thresholds.get(tid, 0.0), 2),
        }

    # ------------------------------------------------------------------
    # Task 4: Articulated Prismatic Drawer Opening
    # ------------------------------------------------------------------
    elif task == "articulated_drawer_open":
        tid = meta["target_id"]
        tb = perceived_world.get_body(tid)
        handle = tb.nuxels[1] if len(tb.nuxels) > 1 else tb.nuxels[0]
        h_pos = np.asarray(handle.pos, dtype=float)
        joint = next((e for e in perceived_world.interactions if isinstance(e, JointEdge)), None)

        if method == "geometry_only" or joint is None:
            # Geometry-only has no JointEdge -> treats drawer like rigid box & tries to lift +Z (jams!)
            phase_label[0] = "Naive Lift (No JointEdge)"
            R = topdown_rotmat(0.0)
            open_w = min(0.066, float(handle.size[1]) + 0.018)
            close_w = max(0.002, float(handle.size[1]) - 0.008)
            ctrl.set_finger_max_force(24.0)
            ctrl.move_to(h_pos + np.array([0, 0, 0.14]), duration_s=0.45, finger_width=open_w, target_rotmat=R, frame_cb=cb)
            ctrl.move_to(h_pos, duration_s=0.38, finger_width=open_w, target_rotmat=R, frame_cb=cb)
            ctrl.grip(close_w, duration_s=0.28, frame_cb=cb)
            ctrl.move_to(h_pos + np.array([0, 0, 0.18]), duration_s=0.60, finger_width=close_w, target_rotmat=R, frame_cb=cb)
            ctrl.settle(duration_s=0.20, frame_cb=cb)
        else:
            ax = np.asarray(joint.axis, dtype=float)
            ax = ax / max(float(np.linalg.norm(ax)), 1e-9)
            lim_hi = float(joint.limits[1])
            pull_dist = min(lim_hi * 0.88, 0.22)
            # Orient fingers perpendicular to pull axis so jaws pinch the narrow handle face!
            if abs(ax[0]) > abs(ax[1]):
                yaw = math.pi / 2.0
                half_pinch = float(handle.size[0])
            else:
                yaw = 0.0
                half_pinch = float(handle.size[1])
            R = topdown_rotmat(yaw)
            open_w = min(0.064, half_pinch + 0.022)
            close_w = max(0.0, half_pinch - 0.020)
            req_pull = float(joint.static_friction_belief.mean) + 0.6 * float(joint.damping_belief.mean) + 3.5
            grip_f = _compute_cbf_grip_force(tb, 0.0, extra_pull_n=req_pull)
            grip_f = max(grip_f, 16.0)
            plan_info["axis"] = ax.tolist()
            plan_info["pull_dist_m"] = round(pull_dist, 4)
            plan_info["grip_force_n"] = round(grip_f, 2)

            phase_label[0] = f"Align Joint Axis ({meta['axis_name']})"
            ctrl.set_finger_max_force(max(16.0, grip_f))
            ctrl.move_to(h_pos + np.array([0, 0, 0.13]), duration_s=0.45, finger_width=open_w, target_rotmat=R, frame_cb=cb)
            ctrl.move_to(h_pos + np.array([0, 0, 0.003]), duration_s=0.40, finger_width=open_w, target_rotmat=R, frame_cb=cb)
            ctrl.grip(close_w, duration_s=0.35, target_force_n=grip_f, frame_cb=cb)
            phase_label[0] = f"Pull Along Rail ({pull_dist*100:.0f}cm)"
            # Compliant Franka Cartesian impedance during constrained 1-DoF rail pulling!
            ctrl.set_arm_stiffness_scale(0.50)
            ctrl.move_to(h_pos + np.array([0, 0, 0.003]) + ax * pull_dist, duration_s=0.90, finger_width=close_w, target_rotmat=R, frame_cb=cb)
            ctrl.set_arm_stiffness_scale(1.0)
            ctrl.grip(open_w, duration_s=0.22, target_force_n=15.0, frame_cb=cb)
            ctrl.settle(duration_s=0.20, frame_cb=cb)

        fin_pos = _body_pos(tid)
        true_ax = np.asarray(meta["axis_vec"], dtype=float)
        travel = float(np.dot(fin_pos - init_pos_map[tid], true_ax))
        req_travel = 0.58 * float(meta["rail_limit"])
        dist_disp = float(np.linalg.norm(_body_pos("distractor") - init_pos_map["distractor"]))
        no_crush = len(ctrl.monitor.crush_events) == 0
        success = bool(travel >= req_travel and dist_disp < 0.025 and no_crush)
        metrics = {
            "success": success,
            "axis_name": meta["axis_name"],
            "travel_m": round(travel, 4),
            "rail_limit_m": meta["rail_limit"],
            "travel_ratio": round(travel / max(float(meta["rail_limit"]), 1e-6), 3),
            "distractor_disp_m": round(dist_disp, 4),
            "crush_events": list(ctrl.monitor.crush_events),
        }

    if renderer is not None:
        renderer.close()

    return {
        "task": task,
        "method": method,
        "seed": int(seed),
        "meta": meta,
        "plan": plan_info,
        "metrics": metrics,
        "frames": frames if record_frames else None,
        "step_notes": step_notes if record_frames else None,
    }


def evaluate_embodied_benchmark(
    tasks: tuple[str, ...] = EMBODIED_TASKS,
    methods: tuple[str, ...] = EMBODIED_METHODS,
    n_seeds: int = 30,
) -> dict[str, Any]:
    """Run the full N-seed x 4-task x 4-method 7-DoF Franka Panda MuJoCo benchmark."""
    rows: list[dict[str, Any]] = []
    summary: dict[str, dict[str, Any]] = {}
    for task in tasks:
        summary[task] = {}
        for method in methods:
            t_rows = []
            for s in range(n_seeds):
                res = run_embodied_episode(task, method, seed=s, record_frames=False)
                entry = {
                    "task": task,
                    "method": method,
                    "seed": s,
                    "success": bool(res["metrics"]["success"]),
                    "metrics": res["metrics"],
                }
                rows.append(entry)
                t_rows.append(entry)
            n_ok = sum(int(r["success"]) for r in t_rows)
            n_crush = sum(int(len(r["metrics"].get("crush_events", [])) > 0) for r in t_rows)
            summary[task][method] = {
                "n_trials": n_seeds,
                "n_success": n_ok,
                "success_rate": round(100.0 * n_ok / max(n_seeds, 1), 2),
                "crush_rate": round(100.0 * n_crush / max(n_seeds, 1), 2),
            }

    overall: dict[str, Any] = {}
    for method in methods:
        m_rows = [r for r in rows if r["method"] == method]
        n_ok = sum(int(r["success"]) for r in m_rows)
        n_crush = sum(int(len(r["metrics"].get("crush_events", [])) > 0) for r in m_rows)
        overall[method] = {
            "n_trials": len(m_rows),
            "n_success": n_ok,
            "success_rate": round(100.0 * n_ok / max(len(m_rows), 1), 2),
            "crush_rate": round(100.0 * n_crush / max(len(m_rows), 1), 2),
        }
    return {"n_seeds": n_seeds, "tasks": list(tasks), "methods": list(methods), "by_task": summary, "overall": overall, "rows": rows}
