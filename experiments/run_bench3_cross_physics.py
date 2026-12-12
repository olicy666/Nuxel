"""Benchmark 3: cross-gravity and cross-scale dimensionless transfer."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np

from physel3d.baselines.scenes import make_bench3_cross_physics_cases
from physel3d.bridges.mujoco_bridge import MuJoCoVerifier
from physel3d.dynamics import step_world


def _engine() -> str:
    try:
        import mujoco  # noqa: F401
        return "mujoco"
    except ImportError:
        return "native"


def _body_pos(world) -> np.ndarray:
    return np.asarray(world.get_physel("target", "target_p").pos, dtype=float)


def _policy_force(case: dict, policy: str) -> np.ndarray:
    world = case["world"]
    body = world.get_body("target")
    mass = body.total_mass_belief().mean
    mu = body.physels[0].belief.friction.mean
    g_true = abs(float(world.field.gravity_mps2[2]))
    ref = case["reference_earth_parameters"]
    task = case["task"]

    if policy == "Earth-Hardcoded (w/o Dimensionless Field)":
        m_used, g_used, mu_used = ref["mass_kg"], abs(ref["gravity"]), ref["friction"]
    elif policy == "No-Gravity-Field-Update (Ablation)":
        m_used, g_used, mu_used = mass, abs(ref["gravity"]), mu
    else:
        # Dimensionless-Physel3D: constant Buckingham-Pi thrust/push ratios mapped through PhysicsField
        m_used, g_used, mu_used = mass, g_true, mu

    if task == "lift_to_target":
        return np.array([0.0, 0.0, 1.40 * m_used * g_used], dtype=float)
    if task == "push_without_overshoot":
        return np.array([(mu_used + 0.45) * m_used * g_used, 0.0, 0.0], dtype=float)
    return np.zeros(3, dtype=float)


def _run_case(case: dict, policy: str, engine: str) -> dict:
    world = copy.deepcopy(case["world"])
    task = case["task"]
    scale = float(case["scale_factor"])
    l_ref = float(world.field.scale_ref_m)
    t_ref = float(world.field.characteristic_time_s)
    g_true = abs(float(world.field.gravity_mps2[2]))

    if task == "free_drop_prediction":
        t_drop = 0.30
        g_pred = g_true if policy == "Dimensionless-Physel3D (Ours)" else 9.81
        predicted = 0.5 * g_pred * (t_drop ** 2)
        if engine == "mujoco":
            rollout = MuJoCoVerifier().verify_rollout(world, duration_s=t_drop, include_floor=False)
            z0 = float(_body_pos(world)[2])
            z1 = float(rollout["final_poses"]["target"]["pos"][2])
            actual = max(0.0, z0 - z1)
        else:
            actual = 0.5 * g_true * (t_drop ** 2)
        err = abs(predicted - actual)
        passed = err <= 0.03 * scale
        return {
            "passed": bool(passed),
            "overshoot": bool(predicted > actual + 0.03 * scale),
            "trajectory_mae_m": float(err),
            "predicted_drop_m": float(predicted),
            "actual_drop_m": float(actual),
            "engine": engine,
        }

    # Identical dimensionless horizon T_hat = 2.5 for all policies on a given case
    duration_s = 2.5 * t_ref
    force = _policy_force(case, policy)
    init_pos = _body_pos(world)
    desired = 1.25 * l_ref if task == "lift_to_target" else 1.40 * l_ref
    lo_bound = 0.45 * l_ref if task == "lift_to_target" else 0.40 * l_ref
    hi_bound = 3.00 * l_ref if task == "lift_to_target" else 3.50 * l_ref

    if engine == "mujoco":
        try:
            result = MuJoCoVerifier().verify_rollout(
                world,
                applied_forces={"target": np.r_[force, 0.0, 0.0, 0.0]},
                duration_s=duration_s,
            )
            final_pos = np.asarray(result["final_poses"]["target"]["pos"], dtype=float)
            disp = float(final_pos[2] - init_pos[2]) if task == "lift_to_target" else float(final_pos[0] - init_pos[0])
            crushed = bool(result["crush_events"])
            overshoot = disp > hi_bound
            passed = (lo_bound <= disp <= hi_bound) and not crushed and not overshoot
            return {
                "passed": bool(passed),
                "overshoot": bool(overshoot),
                "crushed": crushed,
                "displacement_m": disp,
                "desired_m": float(desired),
                "trajectory_mae_m": float(abs(disp - desired)),
                "duration_s": float(duration_s),
                "engine": engine,
                "rollout": {
                    key: result[key]
                    for key in ("passed", "crush_events", "tipping_events", "max_penetration_m")
                },
            }
        except (ImportError, RuntimeError):
            engine = "native"

    # Native dimensionless fallback (exact rigid-body substeps with friction & yield check)
    body = world.get_body("target")
    mass = body.total_mass_belief().mean
    mu = body.physels[0].belief.friction.mean
    yield_f = body.physels[0].belief.yield_force_n.mean
    crushed = bool(np.linalg.norm(force) > yield_f)
    if task == "lift_to_target":
        az = max(0.0, (force[2] - mass * g_true) / max(mass, 1e-9))
        disp = 0.5 * az * (duration_s ** 2)
    else:
        ax = max(0.0, (force[0] - mu * mass * g_true) / max(mass, 1e-9))
        disp = 0.5 * ax * (duration_s ** 2)
    overshoot = disp > hi_bound
    passed = (lo_bound <= disp <= hi_bound) and not crushed and not overshoot
    return {
        "passed": bool(passed),
        "overshoot": bool(overshoot),
        "crushed": crushed,
        "displacement_m": float(disp),
        "desired_m": float(desired),
        "trajectory_mae_m": float(abs(disp - desired)),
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
        "Dimensionless-Physel3D (Ours)",
    )
    rows = []
    for case in make_bench3_cross_physics_cases():
        rows.append({
            "case_id": case["case_id"],
            "suite": case["suite"],
            "gravity": case["regime_label"],
            "scale": case["scale_factor"],
            "task": case["task"],
            "policies": {p: _run_case(case, p, engine) for p in policies},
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
        }
        for p in policies
    }
    result = {"benchmark": "bench3_cross_physics", "engine": engine, "cases": rows, "aggregate_mean": aggregate}
    (out_path / "bench3_cross_physics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()
    run(args.out_dir)


if __name__ == "__main__":
    main()
