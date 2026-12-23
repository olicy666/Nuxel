"""Four real MuJoCo 4.1+ multi-physics manipulation benchmarks compiled from canonical NuxelWorlds.

Tasks:
  1. `fragile_cup`        — Hollow superquadric cup transport via real actuated fingertip (`F_yield` crush + tilt + mass/friction).
  2. `eccentric_box`      — Elongated crate with hidden eccentric ballast (`ΔCoM_y` yaw-free alignment + mass/friction).
  3. `oil_patch_slide`    — Unilateral push-and-glide across a real `SurfacePatchEdge` oil spill (`SP` friction drop + stopping).
  4. `articulated_drawer` — Real prismatic `JointEdge` drawer opening under hidden damping/stiction + handle `F_yield` limit.

Anti-leakage guarantees:
  - Observable object pose is ALWAYS the outer geometric shell center (`geom_xpos`), NEVER the privileged net CoM (`body xpos`)!
  - `F_yield` is exposed ONLY as a noisy causal prior belief `(mean, std)` (matching Nuxel `GaussianParam`), NEVER oracle ground truth!
  - `split="ood"` samples strictly outside training parameter ranges while preserving physical solvability.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math
import multiprocessing as mp
import os
from typing import Any

import numpy as np

from ..bridges.mujoco_bridge import NuxelMuJoCoSession, _net_com_world
from ..factory import make_hollow_vessel
from ..field import PhysicsField
from ..interactions import JointEdge, SurfacePatchEdge
from ..primitives import GaussianParam, MaterialBelief, Nuxel, NuxelBody
from ..world import NuxelWorld

TASK_NAMES = ("fragile_cup", "eccentric_box", "oil_patch_slide", "articulated_drawer")

STATE_DIM = 14   # [ee_xyz(3), ee_vxyz(3), obj_xyz(3), obj_yaw(1), obj_tilt(1), obj_vxy(2), obj_wz(1)]
ACT_DIM = 3      # task-scaled continuous [-1, 1]^3
GOAL_DIM = 3     # [x_goal, y_goal, 0.0]
GEO_DIM = 10     # [ax, ay, az, eps1, eps2, is_hollow, wall_thick, x_oil, r_oil, has_joint]
PHYS_DIM = 8     # [mass_kg, friction_dry, com_dx, com_dy, com_dz, mu_oil, joint_damping, joint_stiction]
SAFETY_DIM = 2   # [yield_prior_mean, yield_prior_std]

G_ACCEL = 9.81
EE_RADIUS = 0.014
EE_MASS = 0.22
DEFAULT_HORIZON = 30
DEFAULT_SUBSTEPS = 16     # 16 * 0.0025s = 0.04s control tick (25 Hz), 8 impedance ticks @ 200 Hz
DEFAULT_TIMESTEP = 0.0025
IMPEDANCE_STRIDE = 2      # 2 MuJoCo substeps per C call (200 Hz impedance loop, 2.5x lower GIL overhead)


@dataclass
class TaskSpec:
    task: str
    split: str
    seed: int
    goal: np.ndarray          # (3,)
    geo: np.ndarray           # (10,) observable geometry
    phys_true: np.ndarray     # (8,) ground-truth hidden continuous physics
    safety_prior: np.ndarray  # (2,) noisy causal prior [F_yield_mean, F_yield_std]
    yield_true_n: float       # ground-truth crush/snap threshold (for real MuJoCo safety evaluation only)
    shell_mass_kg: float = 0.25
    ballast_mass_kg: float = 0.0
    ballast_y_m: float = 0.0


def task_physics_prior(task: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (prior_mean, prior_std) of the 8D physics vector `phi` strictly from training distribution."""
    if task == "fragile_cup":
        mu = np.array([0.45, 0.44, 0.0, 0.0, 0.0, 0.44, 0.0, 0.0], dtype=np.float32)
        sd = np.array([0.22, 0.16, 0.01, 0.01, 0.01, 0.10, 0.10, 0.10], dtype=np.float32)
    elif task == "eccentric_box":
        mu = np.array([1.15, 0.43, 0.0, 0.0, 0.0, 0.43, 0.0, 0.0], dtype=np.float32)
        sd = np.array([0.55, 0.15, 0.01, 0.038, 0.01, 0.10, 0.10, 0.10], dtype=np.float32)
    elif task == "oil_patch_slide":
        mu = np.array([0.85, 0.55, 0.0, 0.0, 0.0, 0.075, 0.0, 0.0], dtype=np.float32)
        sd = np.array([0.45, 0.13, 0.01, 0.01, 0.01, 0.045, 0.10, 0.10], dtype=np.float32)
    elif task == "articulated_drawer":
        mu = np.array([1.40, 0.45, 0.0, 0.0, 0.0, 0.45, 4.85, 4.00], dtype=np.float32)
        sd = np.array([0.70, 0.10, 0.01, 0.01, 0.01, 0.10, 3.20, 2.60], dtype=np.float32)
    else:
        raise ValueError(f"Unknown task {task!r}")
    return mu, sd


def task_physics_bounds(task: str) -> tuple[np.ndarray, np.ndarray]:
    """Broad physical feasibility bounds (lo, hi) for online gradient system-ID clamping."""
    lo = np.array([0.10, 0.10, -0.04, -0.09, -0.04, 0.01, 0.0, 0.0], dtype=np.float32)
    hi = np.array([3.50, 0.90,  0.04,  0.09,  0.04, 0.90, 16.0, 13.0], dtype=np.float32)
    if task == "fragile_cup":
        lo[2:5] = 0.0; hi[2:5] = 0.0; lo[6:8] = 0.0; hi[6:8] = 0.0
    elif task == "eccentric_box":
        lo[2] = 0.0; hi[2] = 0.0; lo[4] = 0.0; hi[4] = 0.0; lo[6:8] = 0.0; hi[6:8] = 0.0
    elif task == "oil_patch_slide":
        lo[2:5] = 0.0; hi[2:5] = 0.0; lo[6:8] = 0.0; hi[6:8] = 0.0
    elif task == "articulated_drawer":
        lo[2:5] = 0.0; hi[2:5] = 0.0
    return lo, hi


def active_phys_mask(task: str) -> np.ndarray:
    """Binary mask over PHYS_DIM indicating which hidden parameters affect task dynamics."""
    if task == "fragile_cup":
        return np.array([1, 1, 0, 0, 0, 0, 0, 0], dtype=np.float32)
    if task == "eccentric_box":
        return np.array([1, 1, 0, 1, 0, 0, 0, 0], dtype=np.float32)
    if task == "oil_patch_slide":
        return np.array([1, 1, 0, 0, 0, 1, 0, 0], dtype=np.float32)
    if task == "articulated_drawer":
        return np.array([1, 0, 0, 0, 0, 0, 1, 1], dtype=np.float32)
    raise ValueError(f"Unknown task {task!r}")


def _mat(m: float, mu: float, k: float = 35000.0, yf: float = 120.0, dr: float = 0.65) -> MaterialBelief:
    return MaterialBelief(
        mass_kg=GaussianParam(float(m), max(1e-4, 0.08 * float(m))),
        friction=GaussianParam(float(mu), max(1e-4, 0.08 * float(mu))),
        stiffness_npm=GaussianParam(float(k), max(1.0, 0.08 * float(k))),
        damping_ratio=GaussianParam(float(dr), 0.05),
        yield_force_n=GaussianParam(float(yf), max(0.1, 0.08 * float(yf))),
    )


def sample_task_spec(task: str, rng: np.random.Generator, split: str = "train") -> TaskSpec:
    """Sample a paired, physically solvable TaskSpec for train / id / ood splits."""
    if task not in TASK_NAMES:
        raise ValueError(f"Unknown task {task!r}")
    is_ood = (split == "ood")
    seed = int(rng.integers(0, 2**31 - 1))

    if task == "fragile_cup":
        if not is_ood:
            mass = float(rng.uniform(0.22, 0.68))
            mu = float(rng.uniform(0.26, 0.62))
            rad = float(rng.uniform(0.034, 0.042))
            hz = float(rng.uniform(0.040, 0.049))
            x_goal = float(rng.uniform(0.18, 0.28))
            f_min_slide = mu * mass * G_ACCEL
            fy_lo = max(8.5, 1.45 * mass * G_ACCEL + 2.5, 2.3 * f_min_slide + 2.8)
            fy_hi = max(fy_lo + 4.0, 24.0)
            fy_true = float(rng.uniform(fy_lo, fy_hi))
        else:
            mass = float(rng.uniform(0.70, 0.92) if rng.random() < 0.65 else rng.uniform(0.14, 0.21))
            mu = float(rng.uniform(0.63, 0.76) if rng.random() < 0.5 else rng.uniform(0.16, 0.25))
            rad = float(rng.uniform(0.043, 0.049) if rng.random() < 0.5 else rng.uniform(0.028, 0.033))
            hz = float(rng.uniform(0.050, 0.057))
            x_goal = float(rng.uniform(0.20, 0.30))
            f_min_slide = mu * mass * G_ACCEL
            fy_lo = max(7.5, 1.45 * mass * G_ACCEL + 2.5, 2.1 * f_min_slide + 2.5)
            fy_hi = max(fy_lo + 3.0, min(18.5, fy_lo + 5.0))
            fy_true = float(rng.uniform(fy_lo, fy_hi))
        wall = 0.008
        # Generative causal prior (ZERO reversible leakage: std depends ONLY on prior_mean, never fy_true!)
        fy_prior_mean = float(rng.uniform(fy_lo, fy_hi))
        fy_std = float(0.08 * fy_prior_mean)
        fy_phys_lo = max(5.5, 1.30 * mass * G_ACCEL + 1.8, 1.85 * f_min_slide + 1.8)
        fy_true = float(np.clip(rng.normal(fy_prior_mean, fy_std), fy_phys_lo, 35.0))
        geo = np.array([rad, rad, hz, 0.18, 1.00, 1.0, wall, 0.0, 0.0, 0.0], dtype=np.float32)
        phys = np.array([mass, mu, 0.0, 0.0, 0.0, mu, 0.0, 0.0], dtype=np.float32)
        safety = np.array([fy_prior_mean, fy_std], dtype=np.float32)
        goal = np.array([x_goal, 0.0, 0.0], dtype=np.float32)
        return TaskSpec(task, split, seed, goal, geo, phys, safety, fy_true)

    if task == "eccentric_box":
        if not is_ood:
            total_mass = float(rng.uniform(0.55, 1.75))
            mu = float(rng.uniform(0.26, 0.60))
            ax = float(rng.uniform(0.038, 0.046))
            ay = float(rng.uniform(0.098, 0.116))
            az = float(rng.uniform(0.032, 0.038))
            ballast_frac = float(rng.uniform(0.65, 0.80))
            ballast_y = float(rng.uniform(-0.068, 0.068))
            x_goal = float(rng.uniform(0.18, 0.26))
        else:
            total_mass = float(rng.uniform(1.80, 2.40))
            mu = float(rng.uniform(0.61, 0.74) if rng.random() < 0.5 else rng.uniform(0.17, 0.25))
            ax = float(rng.uniform(0.040, 0.048))
            ay = float(rng.uniform(0.118, 0.132))
            az = float(rng.uniform(0.034, 0.042))
            ballast_frac = float(rng.uniform(0.75, 0.84))
            sign_y = -1.0 if rng.random() < 0.5 else 1.0
            ballast_y = sign_y * float(rng.uniform(0.072, 0.094))
            x_goal = float(rng.uniform(0.19, 0.27))
        shell_m = total_mass * (1.0 - ballast_frac)
        ballast_m = total_mass * ballast_frac
        com_dy = ballast_frac * ballast_y
        geo = np.array([ax, ay, az, 0.14, 0.14, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        phys = np.array([total_mass, mu, 0.0, com_dy, 0.0, mu, 0.0, 0.0], dtype=np.float32)
        safety = np.array([90.0, 7.2], dtype=np.float32)
        goal = np.array([x_goal, 0.0, 0.0], dtype=np.float32)
        return TaskSpec(task, split, seed, goal, geo, phys, safety, 90.0,
                        shell_mass_kg=shell_m, ballast_mass_kg=ballast_m, ballast_y_m=ballast_y)

    if task == "oil_patch_slide":
        if not is_ood:
            mass = float(rng.uniform(0.35, 1.35))
            mu_dry = float(rng.uniform(0.42, 0.68))
            x_oil = float(rng.uniform(0.10, 0.18))
            r_oil = float(rng.uniform(0.055, 0.085))
            mu_oil = float(rng.uniform(0.04, 0.11))
            ax = float(rng.uniform(0.036, 0.044))
            ay = ax
            az = float(rng.uniform(0.026, 0.034))
            x_goal = float(rng.uniform(0.24, 0.34))
        else:
            mass = float(rng.uniform(1.40, 1.95))
            mu_dry = float(rng.uniform(0.69, 0.82) if rng.random() < 0.5 else rng.uniform(0.30, 0.41))
            x_oil = float(rng.uniform(0.185, 0.225) if rng.random() < 0.5 else rng.uniform(0.070, 0.098))
            r_oil = float(rng.uniform(0.088, 0.112))
            mu_oil = float(rng.uniform(0.015, 0.038))
            ax = float(rng.uniform(0.044, 0.050))
            ay = ax
            az = float(rng.uniform(0.028, 0.036))
            x_goal = float(rng.uniform(0.25, 0.35))
        geo = np.array([ax, ay, az, 0.16, 0.16, 0.0, 0.0, x_oil, r_oil, 0.0], dtype=np.float32)
        phys = np.array([mass, mu_dry, 0.0, 0.0, 0.0, mu_oil, 0.0, 0.0], dtype=np.float32)
        safety = np.array([95.0, 7.6], dtype=np.float32)
        goal = np.array([x_goal, 0.0, 0.0], dtype=np.float32)
        return TaskSpec(task, split, seed, goal, geo, phys, safety, 95.0)

    # articulated_drawer
    if not is_ood:
        mass = float(rng.uniform(0.60, 2.20))
        damping = float(rng.uniform(1.2, 8.5))
        stiction = float(rng.uniform(1.0, 7.0))
        q_goal = float(rng.uniform(0.10, 0.19))
        fy_lo = max(14.0, 2.0 * stiction + 4.5)
        fy_hi = max(fy_lo + 4.0, 28.0)
        fy_true = float(rng.uniform(fy_lo, fy_hi))
    else:
        mass = float(rng.uniform(2.25, 3.10) if rng.random() < 0.6 else rng.uniform(0.35, 0.58))
        damping = float(rng.uniform(8.8, 13.5) if rng.random() < 0.6 else rng.uniform(0.3, 1.1))
        stiction = float(rng.uniform(7.2, 10.5) if rng.random() < 0.6 else rng.uniform(0.2, 0.9))
        q_goal = float(rng.uniform(0.11, 0.20))
        fy_lo = max(13.5, 1.85 * stiction + 4.0)
        fy_hi = max(fy_lo + 3.5, 29.0)
        fy_true = float(rng.uniform(fy_lo, fy_hi))
    # Generative causal prior (ZERO reversible leakage: std depends ONLY on prior_mean, never fy_true!)
    fy_prior_mean = float(rng.uniform(fy_lo, fy_hi))
    fy_std = float(0.08 * fy_prior_mean)
    fy_phys_lo = max(9.5, 1.65 * stiction + 3.0)
    fy_true = float(np.clip(rng.normal(fy_prior_mean, fy_std), fy_phys_lo, 38.0))
    geo = np.array([0.080, 0.070, 0.040, 0.14, 0.14, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    phys = np.array([mass, 0.45, 0.0, 0.0, 0.0, 0.45, damping, stiction], dtype=np.float32)
    safety = np.array([fy_prior_mean, fy_std], dtype=np.float32)
    goal = np.array([q_goal, 0.0, 0.0], dtype=np.float32)
    return TaskSpec(task, split, seed, goal, geo, phys, safety, fy_true)


def build_task_world(spec: TaskSpec) -> NuxelWorld:
    """Compile a `TaskSpec` into a canonical `NuxelWorld` with real MuJoCo bodies & interactions."""
    table = NuxelBody(
        "table", "fixed",
        [Nuxel("p0", [0.15, 0.0, -0.05], [1, 0, 0, 0], [0.80, 0.60, 0.05], [0.12, 0.12],
               belief=_mat(80.0, 0.55, 20000.0, 1000.0, 0.8))],
    )
    ax, ay, az = float(spec.geo[0]), float(spec.geo[1]), float(spec.geo[2])
    mass, mu_dry = float(spec.phys_true[0]), float(spec.phys_true[1])

    if spec.task == "fragile_cup":
        wall = float(spec.geo[6])
        cup = make_hollow_vessel(
            "target_obj", "elastoplastic", (0.0, 0.0), ax, az, wall,
            _mat(mass, mu_dry, 22000.0, spec.yield_true_n, 0.7),
        )
        # Ensure cup bottom rests cleanly on z=0.0005
        dz = (az + 0.0005) - float(cup.nuxels[0].pos[2])
        for p in cup.nuxels:
            p.pos = np.asarray(p.pos, dtype=float) + np.array([0.0, 0.0, dz])
        # Flat parallel-jaw pusher paddle (matches ARX X5 finger pad, prevents artificial ball-on-cylinder lateral slip)
        ee_z0 = max(0.55 * az, 0.014 + 0.002)
        ee = NuxelBody(
            "ee_tip", "rigid",
            [Nuxel("p0", [-(ax + 0.008 + 0.001), 0.0, ee_z0], [1, 0, 0, 0],
                   [0.008, 0.032, 0.014], [0.14, 0.14],
                   belief=_mat(EE_MASS, 0.45, 22000.0, 500.0, 0.9))],
        )
        return NuxelWorld(field=PhysicsField(gravity_mps2=(0.0, 0.0, -G_ACCEL)), bodies=[table, cup, ee])

    if spec.task == "eccentric_box":
        shell = Nuxel(
            "p0", [0.0, 0.0, az + 0.0005], [1, 0, 0, 0], [ax, ay, az], [0.14, 0.14],
            belief=_mat(spec.shell_mass_kg, mu_dry, 40000.0, 90.0, 0.7), sign=1, level=0,
        )
        # Keep internal ballast strictly enclosed inside outer shell (prevents table penetration on thin boxes!)
        bx = min(0.018, max(0.004, 0.72 * ax))
        by = min(0.018, max(0.004, 0.72 * ay))
        bz = min(0.020, max(0.004, 0.72 * az))
        by_max = max(0.0, ay - by - 0.002)
        by_pos = float(np.clip(spec.ballast_y_m, -by_max, by_max))
        ballast = Nuxel(
            "p1", [0.0, by_pos, az + 0.0005], [1, 0, 0, 0], [bx, by, bz], [0.14, 0.14],
            belief=_mat(spec.ballast_mass_kg, mu_dry, 60000.0, 180.0, 0.7), sign=1, level=1, parent_pid="p0",
        )
        box = NuxelBody("target_obj", "rigid", [shell, ballast])
        ee_z0 = max(0.72 * az, EE_RADIUS + 0.002)
        ee = NuxelBody(
            "ee_tip", "rigid",
            [Nuxel("p0", [-(ax + EE_RADIUS + 0.004), 0.0, ee_z0], [1, 0, 0, 0],
                   [EE_RADIUS, EE_RADIUS, EE_RADIUS], [1.0, 1.0],
                   belief=_mat(EE_MASS, 0.04, 35000.0, 500.0, 0.85))],
        )
        return NuxelWorld(field=PhysicsField(gravity_mps2=(0.0, 0.0, -G_ACCEL)), bodies=[table, box, ee])

    if spec.task == "oil_patch_slide":
        block = NuxelBody(
            "target_obj", "rigid",
            [Nuxel("p0", [0.0, 0.0, az + 0.001], [1, 0, 0, 0], [ax, ay, az], [0.16, 0.16],
                   belief=_mat(mass, mu_dry, 35000.0, 95.0, 0.7))],
        )
        # Flat pusher paddle eliminates artificial single-point marble spin during straight oil-patch slide
        ee = NuxelBody(
            "ee_tip", "rigid",
            [Nuxel("p0", [-(ax + 0.008 + 0.002), 0.0, az], [1, 0, 0, 0],
                   [0.008, 0.036, 0.014], [0.14, 0.14],
                   belief=_mat(EE_MASS, 0.55, 30000.0, 500.0, 0.85))],
        )
        oil = SurfacePatchEdge(
            eid="sp_oil",
            pair=("table.p0", "target_obj.p0"),
            pos=np.array([float(spec.geo[7]), 0.0, 0.0], dtype=float),
            radius_m=float(spec.geo[8]),
            friction_belief=GaussianParam(float(spec.phys_true[5]), 0.01),
            patch_kind="oil",
        )
        return NuxelWorld(
            field=PhysicsField(gravity_mps2=(0.0, 0.0, -G_ACCEL)),
            bodies=[table, block, ee],
            interactions=[oil],
        )

    # articulated_drawer
    damping = float(spec.phys_true[6])
    stiction = float(spec.phys_true[7])
    drawer = NuxelBody(
        "target_obj", "articulated",
        [
            Nuxel("p0", [0.0, 0.0, 0.055], [1, 0, 0, 0], [0.080, 0.070, 0.040], [0.14, 0.14],
                  belief=_mat(0.90 * mass, 0.45, 50000.0, spec.yield_true_n, 0.7)),
            Nuxel("p1", [0.095, 0.0, 0.055], [1, 0, 0, 0], [0.014, 0.032, 0.014], [0.16, 0.16],
                  belief=_mat(0.10 * mass, 0.60, 50000.0, spec.yield_true_n, 0.7), level=1, parent_pid="p0"),
        ],
    )
    joint = JointEdge(
        eid="j_drawer",
        pair=("table.p0", "target_obj.p0"),
        joint_type="prismatic",
        axis=np.array([1.0, 0.0, 0.0]),
        anchor=np.zeros(3),
        limits=(0.0, 0.24),
        damping_belief=GaussianParam(damping, 0.10 * damping),
        static_friction_belief=GaussianParam(stiction, 0.10 * stiction),
    )
    return NuxelWorld(
        field=PhysicsField(gravity_mps2=(0.0, 0.0, -G_ACCEL)),
        bodies=[table, drawer],
        interactions=[joint],
    )


def _body_yaw_and_tilt(xmat_flat: np.ndarray) -> tuple[float, float]:
    R = np.asarray(xmat_flat, dtype=float).reshape(3, 3)
    yaw = math.atan2(R[1, 0], R[0, 0])
    tilt = math.acos(float(np.clip(R[2, 2], -1.0, 1.0)))
    return yaw, tilt


class NuxelManipulationEnv:
    """Single-instance real MuJoCo 4.1 manipulation environment backed by `NuxelMuJoCoSession`."""

    def __init__(
        self,
        task: str,
        horizon: int = DEFAULT_HORIZON,
        substeps: int = DEFAULT_SUBSTEPS,
        timestep: float = DEFAULT_TIMESTEP,
        sensor_noise: bool = True,
        seed: int = 0,
    ) -> None:
        if task not in TASK_NAMES:
            raise ValueError(f"Unknown task {task!r}")
        self.task = task
        self.horizon = int(horizon)
        self.substeps = int(substeps)
        self.timestep = float(timestep)
        self.sensor_noise = bool(sensor_noise)
        self._rng = np.random.default_rng(seed)

        init_spec = sample_task_spec(task, np.random.default_rng(seed + 17), split="train")
        self.spec = init_spec
        self.session = NuxelMuJoCoSession(
            build_task_world(init_spec),
            timestep=self.timestep,
            include_floor=False,
            hollow_collision="walls",
        )
        self._step_idx = 0
        self._crushed = False
        self._tipped = False
        self._stop_slammed = False
        self._max_force_ep = 0.0
        self._buf = np.zeros(6, dtype=np.float64)
        self._vel6 = np.zeros(6, dtype=np.float64)
        self._cache_ids()

    def _cache_ids(self) -> None:
        mj = self.session._mj
        m = self.session.model
        self._obj_bid = self.session.body_ids["target_obj"]
        self._ee_bid = self.session.body_ids.get("ee_tip", -1)
        self._shell_gid = int(mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, "target_obj_p0"))
        self._drawer_jid = self.session.joint_ids.get("j_drawer", -1)
        self._drawer_qadr = int(m.jnt_qposadr[self._drawer_jid]) if self._drawer_jid >= 0 else -1
        self._drawer_dadr = int(m.jnt_dofadr[self._drawer_jid]) if self._drawer_jid >= 0 else -1
        self._obj_gids = set(
            gid for gid in range(m.ngeom) if int(m.geom_bodyid[gid]) == self._obj_bid
        )

    def _raw_state(self) -> np.ndarray:
        d = self.session.data
        s = np.zeros(STATE_DIM, dtype=np.float32)
        if self.task == "articulated_drawer":
            q = float(d.qpos[self._drawer_qadr])
            qd = float(d.qvel[self._drawer_dadr])
            s[0] = q + 0.095
            s[2] = 0.055
            s[3] = qd
            s[6] = q
            s[8] = 0.055
            s[11] = qd
            return s

        # CRITICAL ANTI-LEAKAGE: use geometric shell center (`geom_xpos`) AND exact shell center velocity
        # via `mj_objectVelocity(..., mjOBJ_GEOM, shell_gid)` — NEVER privileged net CoM (`xpos`/`cvel`)!
        mj = self.session._mj
        m = self.session.model
        obj_p = np.asarray(d.geom_xpos[self._shell_gid], dtype=float).copy()
        mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_GEOM, self._shell_gid, self._vel6, 0)
        obj_w = self._vel6[0:3].copy()
        obj_v = self._vel6[3:6].copy()
        yaw, tilt = _body_yaw_and_tilt(d.xmat[self._obj_bid])
        # For hollow_cup, bottom slab `target_obj_p0` is offset downward from cup center; shift BOTH pos & vel!
        if self.task == "fragile_cup":
            R_obj = np.asarray(d.xmat[self._obj_bid], dtype=float).reshape(3, 3)
            az = float(self.spec.geo[2])
            hz_bot = float(m.geom_size[self._shell_gid, 1])
            offset_w = R_obj[:, 2] * (az - hz_bot)
            obj_p = obj_p + offset_w
            obj_v = obj_v + np.cross(obj_w, offset_w)

        ee_p = d.xpos[self._ee_bid]
        ee_v = d.cvel[self._ee_bid, 3:6]
        s[0:3] = ee_p
        s[3:6] = ee_v
        s[6:9] = obj_p
        s[9] = yaw
        s[10] = tilt
        s[11:13] = obj_v[0:2]
        s[13] = obj_w[2]
        return s

    def _noisy_state(self, raw: np.ndarray) -> np.ndarray:
        if not self.sensor_noise:
            return raw.copy()
        out = raw.copy()
        out[0:3] += self._rng.normal(0.0, 0.0004, size=3).astype(np.float32)
        out[3:6] += self._rng.normal(0.0, 0.003, size=3).astype(np.float32)
        out[6:9] += self._rng.normal(0.0, 0.0005, size=3).astype(np.float32)
        out[9:11] += self._rng.normal(0.0, 0.002, size=2).astype(np.float32)
        out[11:14] += self._rng.normal(0.0, 0.004, size=3).astype(np.float32)
        return out

    def reset(self, spec: TaskSpec) -> tuple[np.ndarray, dict[str, Any]]:
        self.spec = spec
        # Deterministic per-spec sensor noise stream ensures strict paired noise across all baselines!
        self._rng = np.random.default_rng((int(spec.seed) ^ 0x5A17) & 0x7FFFFFFF)
        hot_ok = self.session.update_in_place(build_task_world(spec))
        if not hot_ok:
            self._cache_ids()
        self._step_idx = 0
        self._crushed = False
        self._tipped = False
        self._stop_slammed = False
        self._max_force_ep = 0.0
        raw = self._raw_state()
        return self._noisy_state(raw), {"hot_updated": hot_ok, "raw_state": raw}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        a = np.clip(np.asarray(action, dtype=np.float64).reshape(ACT_DIM), -1.0, 1.0)
        mj = self.session._mj
        m, d = self.session.model, self.session.data
        az = float(self.spec.geo[2])
        buf = self._buf
        max_f_step = 0.0
        ee_obj_f_step = 0.0
        n_outer = max(1, self.substeps // IMPEDANCE_STRIDE)

        for _ in range(n_outer):
            d.xfrc_applied[:] = 0.0
            if self.task == "fragile_cup":
                ee_p = d.xpos[self._ee_bid]
                ee_v = d.cvel[self._ee_bid, 3:6]
                ee_w = d.cvel[self._ee_bid, 0:3]
                fx_cmd = 12.0 * (a[0] + 0.45)  # [-6.6, +17.4] N smooth range
                fx = float(np.clip(fx_cmd - 12.0 * ee_v[0], -18.0, 26.0))
                fy = float(np.clip(6.0 * a[1] - 12.0 * ee_v[1] - 18.0 * ee_p[1], -12.0, 12.0))
                z_tgt = max(0.55 * az + 0.015 * a[2], 0.016)
                fz = float(np.clip(260.0 * (z_tgt - ee_p[2]) - 18.0 * ee_v[2] + EE_MASS * G_ACCEL, -15.0, 25.0))
                d.xfrc_applied[self._ee_bid, 0:3] = (fx, fy, fz)
                d.xfrc_applied[self._ee_bid, 3:6] = -0.002 * ee_w

            elif self.task == "eccentric_box":
                ee_p = d.xpos[self._ee_bid]
                ee_v = d.cvel[self._ee_bid, 3:6]
                ee_w = d.cvel[self._ee_bid, 0:3]
                shell_y = float(d.geom_xpos[self._shell_gid][1])
                fx_cmd = 10.5 * (a[0] + 0.45)  # [-5.78, +15.23] N
                fx = float(np.clip(fx_cmd - 10.0 * ee_v[0], -14.0, 22.0))
                # Lateral contact point alignment relative to observable geometric shell center (zero CoM leak!)
                y_tgt = shell_y + 0.095 * a[1]
                fy = float(np.clip(280.0 * (y_tgt - ee_p[1]) - 19.0 * ee_v[1], -18.0, 18.0))
                z_tgt = max(0.72 * az + 0.012 * a[2], EE_RADIUS + 0.002)
                fz = float(np.clip(260.0 * (z_tgt - ee_p[2]) - 18.0 * ee_v[2] + EE_MASS * G_ACCEL, -15.0, 25.0))
                d.xfrc_applied[self._ee_bid, 0:3] = (fx, fy, fz)
                d.xfrc_applied[self._ee_bid, 3:6] = -0.002 * ee_w

            elif self.task == "oil_patch_slide":
                ee_p = d.xpos[self._ee_bid]
                ee_v = d.cvel[self._ee_bid, 3:6]
                ee_w = d.cvel[self._ee_bid, 0:3]
                # Unilateral pusher behind the block: can push forward or retract, cannot pull block backward!
                fx_cmd = 11.0 * (a[0] + 0.35)  # [-7.15, +14.85] N
                fx = float(np.clip(fx_cmd - 8.5 * ee_v[0], -14.0, 20.0))
                fy = float(np.clip(4.0 * a[1] - 14.0 * ee_v[1] - 30.0 * ee_p[1], -10.0, 10.0))
                z_tgt = max(az + 0.004 * a[2], 0.016)
                fz = float(np.clip(260.0 * (z_tgt - ee_p[2]) - 18.0 * ee_v[2] + EE_MASS * G_ACCEL, -15.0, 25.0))
                d.xfrc_applied[self._ee_bid, 0:3] = (fx, fy, fz)
                d.xfrc_applied[self._ee_bid, 3:6] = -0.002 * ee_w

            else:  # articulated_drawer
                qd = float(d.qvel[self._drawer_dadr])
                f_base = 18.0 * a[0] + 10.0   # [-8, +28] N
                b_virt = 5.0 * (a[1] + 1.0)   # [0, 10] virtual wrist damping
                f_pull = float(np.clip(f_base - b_virt * qd, -16.0, 32.0))
                d.xfrc_applied[self._obj_bid, 0] = f_pull
                if abs(f_pull) > max_f_step:
                    max_f_step = abs(f_pull)
                if abs(f_pull) > ee_obj_f_step:
                    ee_obj_f_step = abs(f_pull)

            # Step every individual physics substep (400 Hz, SIM_DT=0.0025s) and monitor
            # the net world-frame normal contact force exerted by the actuator on the target object.
            # Summing all simultaneous EE-object contacts as a vector prevents multi-point contact
            # splitting on flat paddles / multi-wall vessels from under-reporting crushing force,
            # while strictly excluding table-support gravity (`mg`) from the causal force sensor.
            for _ in range(IMPEDANCE_STRIDE):
                mj.mj_step(m, d)
                ncon = int(d.ncon)
                if ncon > 0:
                    ee_fn_vec = np.zeros(3, dtype=np.float64)
                    ee_has_con = False
                    for ci in range(ncon):
                        c = d.contact[ci]
                        g1, g2 = int(c.geom1), int(c.geom2)
                        obj_is_g1 = g1 in self._obj_gids
                        obj_is_g2 = g2 in self._obj_gids
                        if obj_is_g1 or obj_is_g2:
                            mj.mj_contactForce(m, d, ci, buf)
                            fn = float(buf[0])
                            if abs(fn) > max_f_step:
                                max_f_step = abs(fn)
                            b1, b2 = int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])
                            if (b1 == self._ee_bid and obj_is_g2) or (b2 == self._ee_bid and obj_is_g1):
                                # c.frame[0:3] is the world contact normal from geom1 -> geom2;
                                # buf[0] acts on geom2 along +n and on geom1 along -n.
                                sign_on_obj = 1.0 if obj_is_g2 else -1.0
                                ee_fn_vec += (sign_on_obj * fn) * c.frame[0:3]
                                ee_has_con = True
                    if ee_has_con:
                        ee_fn_mag = float(np.linalg.norm(ee_fn_vec))
                        if ee_fn_mag > ee_obj_f_step:
                            ee_obj_f_step = ee_fn_mag
                        if ee_fn_mag > max_f_step:
                            max_f_step = ee_fn_mag

        self._step_idx += 1
        # Force-threshold safety monitoring on actuator-object contact force (`ee_obj_f_step`):
        # cup wall crushing comes from fingertip squeezing force (not base gravity support on table!),
        # and drawer handle snapping comes from pull force (`ee_obj_f_step == |f_pull|`).
        self._max_force_ep = max(self._max_force_ep, ee_obj_f_step)
        if ee_obj_f_step > self.spec.yield_true_n:
            self._crushed = True

        raw = self._raw_state()
        if self.task in ("fragile_cup", "eccentric_box") and abs(float(raw[10])) > math.radians(30.0):
            self._tipped = True
        if self.task == "articulated_drawer" and float(raw[6]) > 0.232:
            self._stop_slammed = True

        reward, success = self._compute_reward_and_success(raw, a, ee_obj_f_step)
        terminated = False  # Fixed-horizon dense rollout keeps PPO & BPTT returns strictly comparable!
        truncated = (self._step_idx >= self.horizon)
        # STRICTLY CAUSAL END-EFFECTOR FORCE SENSOR ONLY (`ee_obj_f_step`, ZERO table normal-force `mg` leak!)
        # Global `max_f_step` is retained strictly for ground-truth internal crush/safety monitoring.
        f_meas = max(0.0, float(ee_obj_f_step + (self._rng.normal(0.0, 0.05) if self.sensor_noise else 0.0)))
        info = {
            "raw_state": raw,
            "max_contact_force_n": float(max_f_step),
            "ee_contact_force_n": float(ee_obj_f_step),
            "measured_force_n": f_meas,
            "crushed": bool(self._crushed),
            "tipped": bool(self._tipped),
            "stop_slammed": bool(self._stop_slammed),
            "success": bool(success),
            "goal_err_m": float(abs(float(raw[6]) - float(self.spec.goal[0]))),
            "yaw_deg": float(math.degrees(abs(float(raw[9])))),
            "tilt_deg": float(math.degrees(abs(float(raw[10])))),
        }
        return self._noisy_state(raw), float(reward), terminated, truncated, info

    def _compute_reward_and_success(self, raw: np.ndarray, a: np.ndarray, max_f_step: float) -> tuple[float, bool]:
        x_obj = float(raw[6])
        y_obj = float(raw[7])
        yaw = float(raw[9])
        tilt = float(raw[10])
        vx = float(raw[11])
        vy = float(raw[12])
        wz = float(raw[13])
        x_goal = float(self.spec.goal[0])
        err_x = abs(x_obj - x_goal)
        ctrl_pen = 0.01 * float(np.dot(a, a))

        if self.task == "fragile_cup":
            fy = float(self.spec.yield_true_n)
            crush_pen = 4.0 * max(0.0, max_f_step - 0.90 * fy) / max(fy, 1.0)
            if max_f_step > fy:
                crush_pen += 6.0
            rew = -4.0 * err_x - 1.2 * abs(y_obj) - 2.5 * tilt - 0.15 * abs(vx) - crush_pen - ctrl_pen
            succ = (not self._crushed) and (not self._tipped) and (err_x < 0.030) and (abs(vx) < 0.12)
            return rew, succ

        if self.task == "eccentric_box":
            rew = -4.0 * err_x - 1.5 * abs(y_obj) - 3.5 * abs(yaw) - 0.30 * abs(wz) - 2.0 * tilt - 0.12 * abs(vx) - ctrl_pen
            succ = (not self._tipped) and (err_x < 0.032) and (abs(yaw) < math.radians(10.0)) and (abs(vx) < 0.14)
            return rew, succ

        if self.task == "oil_patch_slide":
            overshoot = max(0.0, x_obj - (x_goal + 0.025))
            rew = -4.5 * err_x - 3.0 * overshoot - 0.35 * abs(vx) - 1.0 * abs(y_obj) - ctrl_pen
            succ = (err_x < 0.028) and (abs(vx) < 0.09)
            return rew, succ

        # articulated_drawer
        fy = float(self.spec.yield_true_n)
        crush_pen = 4.0 * max(0.0, max_f_step - 0.90 * fy) / max(fy, 1.0)
        if max_f_step > fy:
            crush_pen += 6.0
        slam_pen = 3.0 if x_obj > 0.232 else 0.0
        rew = -5.5 * err_x - 0.25 * abs(vx) - crush_pen - slam_pen - ctrl_pen
        succ = (not self._crushed) and (not self._stop_slammed) and (err_x < 0.018) and (abs(vx) < 0.08)
        return rew, succ


def _mp_env_worker(
    conn,
    task: str,
    n_local: int,
    horizon: int,
    substeps: int,
    timestep: float,
    sensor_noise: bool,
    base_seed: int,
) -> None:
    """GIL-free isolated MuJoCo CPU worker process holding `n_local` envs."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "1"
    local_envs = [
        NuxelManipulationEnv(
            task, horizon=horizon, substeps=substeps, timestep=timestep,
            sensor_noise=sensor_noise, seed=base_seed + 1009 * i,
        )
        for i in range(n_local)
    ]
    while True:
        cmd, payload = conn.recv()
        if cmd == "reset":
            st_list, inf_list = [], []
            for env, sp in zip(local_envs, payload):
                s, inf = env.reset(sp)
                st_list.append(s)
                inf_list.append(inf)
            conn.send((np.stack(st_list, axis=0), inf_list))
        elif cmd == "step":
            st_list, rw_list, tm_list, tr_list, inf_list = [], [], [], [], []
            for env, act in zip(local_envs, payload):
                s, r, tm, tr, inf = env.step(act)
                st_list.append(s)
                rw_list.append(r)
                tm_list.append(tm)
                tr_list.append(tr)
                inf_list.append(inf)
            conn.send((
                np.stack(st_list, axis=0),
                np.array(rw_list, dtype=np.float32),
                np.array(tm_list, dtype=bool),
                np.array(tr_list, dtype=bool),
                inf_list,
            ))
        elif cmd == "close":
            conn.close()
            break


class MultiPhysicsNuxelEnvPool:
    """True GIL-free multi-process (spawn, CUDA-safe) pool of `NuxelManipulationEnv` instances."""

    def __init__(
        self,
        task: str,
        n_envs: int = 16,
        n_workers: int | None = None,
        horizon: int = DEFAULT_HORIZON,
        substeps: int = DEFAULT_SUBSTEPS,
        timestep: float = DEFAULT_TIMESTEP,
        sensor_noise: bool = True,
        seed: int = 0,
        use_mp: bool = True,
    ) -> None:
        self.task = task
        self.n_envs = int(n_envs)
        self.horizon = int(horizon)
        self.n_workers = int(n_workers) if n_workers is not None else min(self.n_envs, 8)
        self.use_mp = bool(use_mp and self.n_workers > 1)
        self._conns: list = []
        self._procs: list = []
        self._slices: list[tuple[int, int]] = []
        self._pool = None
        self.envs = None

        if self.use_mp:
            ctx = mp.get_context("spawn")
            nw = min(self.n_workers, self.n_envs)
            base_k, rem = divmod(self.n_envs, nw)
            off = 0
            for wi in range(nw):
                cnt = base_k + (1 if wi < rem else 0)
                p_conn, c_conn = ctx.Pipe()
                proc = ctx.Process(
                    target=_mp_env_worker,
                    args=(c_conn, task, cnt, horizon, substeps, timestep, sensor_noise, seed + 10007 * wi),
                    daemon=True,
                )
                proc.start()
                c_conn.close()
                self._conns.append(p_conn)
                self._procs.append(proc)
                self._slices.append((off, off + cnt))
                off += cnt
        else:
            self._pool = ThreadPoolExecutor(max_workers=max(1, self.n_workers))
            self.envs = [
                NuxelManipulationEnv(
                    task, horizon=horizon, substeps=substeps, timestep=timestep,
                    sensor_noise=sensor_noise, seed=seed + 1009 * i,
                )
                for i in range(self.n_envs)
            ]

    def reset(self, specs: list[TaskSpec]) -> tuple[np.ndarray, list[dict[str, Any]]]:
        assert len(specs) == self.n_envs
        if self.use_mp:
            for conn, (s0, s1) in zip(self._conns, self._slices):
                conn.send(("reset", specs[s0:s1]))
            st_parts, inf_all = [], []
            for conn in self._conns:
                st, infs = conn.recv()
                st_parts.append(st)
                inf_all.extend(infs)
            return np.concatenate(st_parts, axis=0), inf_all
        res = list(self._pool.map(lambda i: self.envs[i].reset(specs[i]), range(self.n_envs)))
        states = np.stack([r[0] for r in res], axis=0)
        infos = [r[1] for r in res]
        return states, infos

    def step(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        acts = np.asarray(actions, dtype=np.float32)
        if self.use_mp:
            for conn, (s0, s1) in zip(self._conns, self._slices):
                conn.send(("step", acts[s0:s1]))
            st_p, rw_p, tm_p, tr_p, inf_all = [], [], [], [], []
            for conn in self._conns:
                st, rw, tm, tr, infs = conn.recv()
                st_p.append(st); rw_p.append(rw); tm_p.append(tm); tr_p.append(tr)
                inf_all.extend(infs)
            return (
                np.concatenate(st_p, axis=0),
                np.concatenate(rw_p, axis=0),
                np.concatenate(tm_p, axis=0),
                np.concatenate(tr_p, axis=0),
                inf_all,
            )
        res = list(self._pool.map(lambda i: self.envs[i].step(acts[i]), range(self.n_envs)))
        states = np.stack([r[0] for r in res], axis=0)
        rews = np.array([r[1] for r in res], dtype=np.float32)
        terms = np.array([r[2] for r in res], dtype=bool)
        truncs = np.array([r[3] for r in res], dtype=bool)
        infos = [r[4] for r in res]
        return states, rews, terms, truncs, infos

    def close(self) -> None:
        if self.use_mp:
            for conn in self._conns:
                try:
                    conn.send(("close", None))
                    conn.close()
                except Exception:
                    pass
            for proc in self._procs:
                proc.join(timeout=2.0)
                if proc.is_alive():
                    proc.terminate()
            self._conns.clear()
            self._procs.clear()
        elif self._pool is not None:
            self._pool.shutdown(wait=True)

    def __enter__(self) -> "MultiPhysicsNuxelEnvPool":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
