"""Benchmark 2: online calibration, CBF safe active probing, and SWAP outlier isolation."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np

from physel3d.baselines.scenes import make_bench2_counterfactual_twins
from physel3d.dynamics import HierarchicalBayesianCalibrator, SafeActiveProber


PARAMS = ("mass_kg", "stiffness_npm", "friction")


def _rel_mae(world, truth) -> float:
    belief = world.get_physel("target", "target_p").belief
    return float(
        np.mean([abs(getattr(belief, key).mean - truth[key]) / max(abs(truth[key]), 1e-6) for key in PARAMS])
    )


def _rel_std_mean(world) -> float:
    belief = world.get_physel("target", "target_p").belief
    return float(np.mean([getattr(belief, key).relative_uncertainty() for key in PARAMS]))


def _friction_error(world, truth) -> float:
    return float(abs(world.get_physel("target", "target_p").belief.friction.mean - truth["friction"]))


def _run_method(world, case, method: str) -> tuple[bool, list[dict]]:
    calibrator = HierarchicalBayesianCalibrator()
    prober = SafeActiveProber()
    body_id, pid = case["target_body_id"], case["target_pid"]
    truth = case["true_params"]
    g = abs(float(world.field.gravity_mps2[2]))
    probes: list[dict] = []
    crushed = False

    if method.startswith("Prior-Only"):
        return False, probes

    if method.startswith("Naive"):
        # Blind fixed 5.0 N probe sequence without CBF safety check or SWAP isolation
        if case.get("outlier_probe"):
            op = case["outlier_probe"]
            action = {"probe_type": op["probe_type"], "force_n": float(op["force_n"])}
            obs = np.asarray(op["anomalous_obs"], dtype=float)
            info = calibrator.update(world, body_id, pid, action, obs, enable_outlier_damping=False)
            probes.append({"action": action, "observation": obs.tolist(), "update": info})
            return False, probes
        for ptype in ("micro_lift", "micro_squeeze", "micro_push"):
            force = 5.0
            if force > truth["yield_force_n"]:
                crushed = True
                probes.append({"action": {"probe_type": ptype, "force_n": force}, "crushed": True})
                break
            action = {"probe_type": ptype, "force_n": force}
            obs = calibrator._forward_obs(
                ptype, force, g, truth["mass_kg"], truth["friction"], truth["stiffness_npm"]
            )
            info = calibrator.update(world, body_id, pid, action, obs, enable_outlier_damping=False)
            probes.append({"action": action, "observation": obs.tolist(), "update": info})
        return crushed, probes

    enable_damping = method.startswith("Physel-3D")
    # On SWAP local-patch outlier cases, feed the EXACT SAME anomalous patch observation to both EKF and Physel-3D
    if case.get("outlier_probe"):
        op = case["outlier_probe"]
        action = {"probe_type": op["probe_type"], "force_n": float(op["force_n"])}
        obs = np.asarray(op["anomalous_obs"], dtype=float)
        if action["force_n"] > truth["yield_force_n"]:
            crushed = True
        else:
            info = calibrator.update(
                world, body_id, pid, action, obs, enable_outlier_damping=enable_damping
            )
            probes.append({"action": action, "observation": obs.tolist(), "update": info})
        return crushed, probes

    # Active safe probing (up to 3 D-optimal CBF-guarded probes, stopping once uncertainty converges)
    for _ in range(3):
        if not prober.needs_probing(world, body_id, uncertainty_thresh=0.15):
            break
        selected = prober.select_safe_probe(world, body_id, pid)
        action = selected["probe_action"]
        if action["force_n"] > truth["yield_force_n"]:
            crushed = True
            probes.append({"action": action, "crushed": True})
            break
        obs = calibrator._forward_obs(
            action["probe_type"],
            action["force_n"],
            g,
            truth["mass_kg"],
            truth["friction"],
            truth["stiffness_npm"],
        )
        info = calibrator.update(
            world, body_id, pid, action, obs, enable_outlier_damping=enable_damping
        )
        probes.append({"action": action, "observation": obs.tolist(), "update": info})
    return crushed, probes


def run(out_dir="results"):
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    rows = []
    methods = (
        "Prior-Only (No Calibration)",
        "Naive-Fixed-Probe (w/o CBF)",
        "Uncalibrated-EKF (w/o Hierarchical SWAP)",
        "Physel-3D (Full: CBF Safe Active Probe + Hierarchical Bayesian)",
    )
    for case in make_bench2_counterfactual_twins():
        truth = case["true_params"]
        prior = copy.deepcopy(case["world_prior"])
        prior_rel_mae = _rel_mae(prior, truth)
        prior_rel_std = _rel_std_mean(prior)
        is_swap = case["twin_group"] == "swap"
        is_fragile = truth["yield_force_n"] < 5.0
        method_rows = []
        for method in methods:
            world = copy.deepcopy(prior)
            crushed, probes = _run_method(world, case, method)
            post_rel_mae = _rel_mae(world, truth)
            post_rel_std = _rel_std_mean(world)
            belief = world.get_physel("target", "target_p").belief
            mae_red = (
                100.0 * (prior_rel_mae - post_rel_mae) / max(prior_rel_mae, 1e-12)
                if not is_swap
                else 0.0
            )
            method_rows.append({
                "method": method,
                "is_swap": is_swap,
                "is_fragile": is_fragile,
                "mass_mae": float(abs(belief.mass_kg.mean - truth["mass_kg"])),
                "stiffness_mae": float(abs(belief.stiffness_npm.mean - truth["stiffness_npm"])),
                "friction_mae": _friction_error(world, truth),
                "rel_mae_prior": prior_rel_mae,
                "rel_mae_post": post_rel_mae,
                "mae_reduction_pct": float(mae_red),
                "crush_rate_pct": 100.0 * float(crushed),
                "swap_friction_drift": _friction_error(world, truth) if is_swap else None,
                "uncertainty_std_reduction_pct": float(
                    100.0 * (prior_rel_std - post_rel_std) / max(prior_rel_std, 1e-12)
                ),
                "probes_used": len(probes),
                "probes": probes,
            })
        rows.append({
            "case_id": case["case_id"],
            "twin_group": case["twin_group"],
            "property_focus": case["property_focus"],
            "methods": method_rows,
        })

    aggregate = {}
    for method in methods:
        all_vals = [row for case in rows for row in case["methods"] if row["method"] == method]
        twin_vals = [item for item in all_vals if not item["is_swap"]]
        swap_vals = [item for item in all_vals if item["is_swap"]]
        fragile_vals = [item for item in all_vals if item["is_fragile"]]
        aggregate[method] = {
            "mass_mae": float(np.mean([item["mass_mae"] for item in twin_vals])),
            "stiffness_mae": float(np.mean([item["stiffness_mae"] for item in twin_vals])),
            "friction_mae": float(np.mean([item["friction_mae"] for item in twin_vals])),
            "mae_reduction_pct": float(np.mean([item["mae_reduction_pct"] for item in twin_vals])),
            "crush_rate_pct": float(np.mean([item["crush_rate_pct"] for item in all_vals])),
            "fragile_crush_rate_pct": float(np.mean([item["crush_rate_pct"] for item in fragile_vals])),
            "swap_friction_drift": float(np.mean([item["swap_friction_drift"] for item in swap_vals])),
            "uncertainty_std_reduction_pct": float(
                np.mean([item["uncertainty_std_reduction_pct"] for item in twin_vals])
            ),
            "mean_probes_used": float(np.mean([item["probes_used"] for item in all_vals])),
        }
    result = {"benchmark": "bench2_calibration", "cases": rows, "aggregate_mean": aggregate}
    (out_path / "bench2_calibration.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()
    run(args.out_dir)


if __name__ == "__main__":
    main()
