"""Benchmark 3: cross-gravity and cross-scale dimensionless transfer."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np

from physel3d.baselines.scenes import make_bench3_cross_physics_cases
from physel3d.bridges.mujoco_bridge import MuJoCoVerifier, compile_to_mujoco_xml


def _engine() -> str:
    try:
        import mujoco  # noqa: F401
        return "mujoco"
    except ImportError:
        return "native"


def _body_pos(world) -> np.ndarray:
    return np.asarray(world.get_physel("target", "target_p").pos, dtype=float)


def _mujoco_trajectory(
    world,
    applied_force: np.ndarray | None,
    duration_s: float,
    timestep: float = 0.002,
    include_floor: bool = False,
    n_samples: int = 10,
) -> dict:
    """Record multi-timestep MuJoCo trajectory (raises on error; never silently falls back)."""
    import mujoco

    xml = compile_to_mujoco_xml(world, timestep=timestep, include_floor=include_floor)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target")
    if bid < 0:
        raise KeyError("target body missing from compiled MuJoCo model")
    n_steps = max(1, int(round(duration_s / timestep)))
    sample_steps = sorted({max(1, int(round((k + 1) * n_steps / n_samples))) for k in range(n_samples)})
    yield_f = min((p.belief.yield_force_n.mean for p in world.get_body("target").physels if p.sign >= 0), default=np.inf)
    crushed = False
    times, positions = [], []
    for step in range(1, n_steps + 1):
        if applied_force is not None:
            data.xfrc_applied[bid, :3] = applied_force[:3]
            if float(np.linalg.norm(applied_force[:3])) > yield_f:
                crushed = True
        mujoco.mj_step(model, data)
        if step in sample_steps or step == n_steps:
            mujoco.mj_forward(model, data)
            times.append(step * timestep)
            positions.append(data.xpos[bid].copy())
    return {
        "times": np.asarray(times, dtype=float),
        "positions": np.asarray(positions, dtype=float),
        "final_pos": positions[-1],
        "crushed": crushed,
    }


def _policy_force(case: dict, policy: str, noise_factor: float = 1.0) -> np.ndarray:
    world = case["world"]
    body = world.get_body("target")
    mass = body.total_mass_belief().mean * noise_factor
    mu = body.physels[0].belief.friction.mean
    g_true = abs(float(world.field.gravity_mps2[2]))
    ref = case["reference_earth_parameters"]
    task = case["task"]

    if policy == "Earth-Hardcoded (w/o Dimensionless Field)":
        m_used, g_used, mu_used = ref["mass_kg"], abs(ref["gravity"]), ref["friction"]
    elif policy == "No-Gravity-Field-Update (Ablation)":
        m_used, g_used, mu_used = mass, abs(ref["gravity"]), mu
    elif policy.startswith("SI-Units Analytical"):
        # Equal-information SI-units control: computes explicit dimensional force F = 1.40*m*g or (mu+0.45)*m*g
        m_used, g_used, mu_used = mass, g_true, mu
    else:
        # Dimensionless-Physel3D: constant Buckingham-Pi thrust/push ratios mapped through PhysicsField
        m_used, g_used, mu_used = mass, g_true, mu

    if task == "lift_to_target":
        return np.array([0.0, 0.0, 1.40 * m_used * g_used], dtype=float)
    if task == "push_without_overshoot":
        return np.array([(mu_used + 0.45) * m_used * g_used, 0.0, 0.0], dtype=float)
    return np.zeros(3, dtype=float)


def _run_case(case: dict, policy: str, engine: str, noise_factor: float = 1.0) -> dict:
    world = copy.deepcopy(case["world"])
    task = case["task"]
    scale = float(case["scale_factor"])
    l_ref = float(world.field.scale_ref_m)
    t_ref = float(world.field.characteristic_time_s)
    g_true = abs(float(world.field.gravity_mps2[2]))

    if task == "free_drop_prediction":
        t_drop = 0.30
        knows_g = policy.startswith("Dimensionless-Physel3D") or policy.startswith("SI-Units Analytical")
        g_pred = g_true * noise_factor if knows_g else 9.81
        z0 = float(_body_pos(world)[2])
        if engine == "mujoco":
            traj = _mujoco_trajectory(world, None, duration_s=t_drop, include_floor=False, n_samples=10)
            ts = traj["times"]
            actual_drops = np.maximum(0.0, z0 - traj["positions"][:, 2])
            pred_drops = 0.5 * g_pred * (ts ** 2)
        else:
            ts = np.linspace(t_drop / 10.0, t_drop, 10)
            actual_drops = 0.5 * g_true * (ts ** 2)
            pred_drops = 0.5 * g_pred * (ts ** 2)
        traj_mae = float(np.mean(np.abs(pred_drops - actual_drops)))
        end_err = float(abs(pred_drops[-1] - actual_drops[-1]))
        passed = end_err <= 0.03 * scale
        return {
            "passed": bool(passed),
            "overshoot": bool(pred_drops[-1] > actual_drops[-1] + 0.03 * scale),
            "trajectory_mae_m": traj_mae,
            "endpoint_error_m": end_err,
            "predicted_drop_m": float(pred_drops[-1]),
            "actual_drop_m": float(actual_drops[-1]),
            "engine": engine,
        }

    # Identical dimensionless horizon T_hat = 2.5 for all policies on a given case
    duration_s = 2.5 * t_ref
    force = _policy_force(case, policy, noise_factor=noise_factor)
    init_pos = _body_pos(world)
    desired = 1.25 * l_ref if task == "lift_to_target" else 1.40 * l_ref
    lo_bound = 0.45 * l_ref if task == "lift_to_target" else 0.40 * l_ref
    hi_bound = 3.00 * l_ref if task == "lift_to_target" else 3.50 * l_ref
    a_star = (0.40 if task == "lift_to_target" else 0.45) * g_true

    if engine == "mujoco":
        traj = _mujoco_trajectory(world, force, duration_s=duration_s, include_floor=False, n_samples=10)
        ts = traj["times"]
        ref_disp = 0.5 * a_star * (ts ** 2)
        actual_disp = (
            traj["positions"][:, 2] - init_pos[2]
            if task == "lift_to_target"
            else traj["positions"][:, 0] - init_pos[0]
        )
        disp = float(actual_disp[-1])
        traj_mae = float(np.mean(np.abs(actual_disp - ref_disp)))
        crushed = bool(traj["crushed"])
        overshoot = disp > hi_bound
        passed = (lo_bound <= disp <= hi_bound) and not crushed and not overshoot
        return {
            "passed": bool(passed),
            "overshoot": bool(overshoot),
            "crushed": crushed,
            "displacement_m": disp,
            "desired_m": float(desired),
            "trajectory_mae_m": traj_mae,
            "endpoint_error_m": float(abs(disp - desired)),
            "duration_s": float(duration_s),
            "engine": engine,
        }

    # Native analytical kinematics when MuJoCo package is not installed
    body = world.get_body("target")
    mass = body.total_mass_belief().mean
    mu = body.physels[0].belief.friction.mean
    yield_f = body.physels[0].belief.yield_force_n.mean
    crushed = bool(np.linalg.norm(force) > yield_f)
    ts = np.linspace(duration_s / 10.0, duration_s, 10)
    ref_disp = 0.5 * a_star * (ts ** 2)
    if task == "lift_to_target":
        a_act = max(0.0, (force[2] - mass * g_true) / max(mass, 1e-9))
    else:
        a_act = max(0.0, (force[0] - mu * mass * g_true) / max(mass, 1e-9))
    actual_disp = 0.5 * a_act * (ts ** 2)
    disp = float(actual_disp[-1])
    traj_mae = float(np.mean(np.abs(actual_disp - ref_disp)))
    overshoot = disp > hi_bound
    passed = (lo_bound <= disp <= hi_bound) and not crushed and not overshoot
    return {
        "passed": bool(passed),
        "overshoot": bool(overshoot),
        "crushed": crushed,
        "displacement_m": float(disp),
        "desired_m": float(desired),
        "trajectory_mae_m": traj_mae,
        "endpoint_error_m": float(abs(disp - desired)),
        "duration_s": float(duration_s),
        "engine": engine,
    }


def run(out_dir="results"):
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    engine = _engine()
    policies = (
        "Earth-Hardcoded (w/o Dimensionless Field)",
        "No-Gravity-Field-Update (Ablation)",
        "SI-Units Analytical (Equal-Info Control)",
        "Dimensionless-Physel3D (Ours)",
    )
    rows = []
    noisy_rows = []
    for case in make_bench3_cross_physics_cases():
        rows.append({
            "case_id": case["case_id"],
            "suite": case["suite"],
            "gravity": case["regime_label"],
            "scale": case["scale_factor"],
            "task": case["task"],
            "policies": {p: _run_case(case, p, engine, noise_factor=1.0) for p in policies},
        })
        noisy_rows.append({
            "case_id": case["case_id"],
            "policies": {
                p: _run_case(case, p, engine, noise_factor=1.15)
                for p in ("SI-Units Analytical (Equal-Info Control)", "Dimensionless-Physel3D (Ours)")
            },
        })
    aggregate = {
        p: {
            "success_rate_pct": float(100.0 * np.mean([r["policies"][p]["passed"] for r in rows])),
            "cross_gravity_success_pct": float(
                100.0 * np.mean([r["policies"][p]["passed"] for r in rows if r["suite"] == "cross_gravity"])
            ),
            "cross_scale_success_pct": float(
                100.0 * np.mean([r["policies"][p]["passed"] for r in rows if r["suite"] == "cross_scale"])
            ),
            "overshoot_rate_pct": float(100.0 * np.mean([r["policies"][p]["overshoot"] for r in rows])),
            "trajectory_mae_m": float(np.mean([r["policies"][p]["trajectory_mae_m"] for r in rows])),
            "endpoint_error_m": float(np.mean([r["policies"][p]["endpoint_error_m"] for r in rows])),
        }
        for p in policies
    }
    noisy_aggregate = {
        p: {
            "success_rate_pct": float(100.0 * np.mean([r["policies"][p]["passed"] for r in noisy_rows])),
            "trajectory_mae_m": float(np.mean([r["policies"][p]["trajectory_mae_m"] for r in noisy_rows])),
        }
        for p in ("SI-Units Analytical (Equal-Info Control)", "Dimensionless-Physel3D (Ours)")
    }
    result = {
        "benchmark": "bench3_cross_physics",
        "engine": engine,
        "trajectory_checkpoints": 10,
        "cases": rows,
        "aggregate_mean": aggregate,
        "noisy_param_stress_15pct": noisy_aggregate,
    }
    (out_path / "bench3_cross_physics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()
    run(args.out_dir)


if __name__ == "__main__":
    main()
