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


def _simulate_physical_probe(
    probe_type: str,
    force_n: float,
    g_mag: float,
    truth: dict,
    rng: np.random.Generator,
) -> np.ndarray:
    """Independent noisy sub-stepped physical probe simulator (never calls calibrator._forward_obs)."""
    m = float(truth["mass_kg"])
    mu = float(truth["friction"])
    k = float(truth["stiffness_npm"])
    f = max(0.0, float(force_n))
    dt = 0.004
    n_steps = 25
    if probe_type == "micro_lift":
        v = 0.0
        for _ in range(n_steps):
            a = max(0.0, (f - m * g_mag) / max(m, 1e-6))
            v += a * dt
        mean_az = v / (n_steps * dt)
        react = min(f, m * g_mag)
        obs = np.array([react, mean_az], dtype=float) + rng.normal(0.0, [0.015, 0.03])
        return np.maximum(0.0, obs)
    if probe_type == "micro_push":
        v = 0.0
        f_static = mu * m * g_mag
        for _ in range(n_steps):
            a = max(0.0, (f - f_static) / max(m, 1e-6))
            v += a * dt
        mean_ax = v / (n_steps * dt)
        f_tang = min(f, f_static)
        obs = np.array([mean_ax, f_tang], dtype=float) + rng.normal(0.0, [0.03, 0.015])
        return np.maximum(0.0, obs)
    # micro_squeeze: slight Hertzian stiffening + realistic displacement & force sensor noise
    lin_disp = f / max(k, 1.0)
    disp = lin_disp * (1.0 - 0.01 * min(lin_disp, 0.01) / 0.01)
    obs = np.array([disp, f], dtype=float) + rng.normal(0.0, [3e-5, 0.015])
    return np.maximum(0.0, obs)


def _apply_update(calibrator, world, body_id, pid, action, obs, method: str) -> dict:
    if method.startswith("Innovation-Gated"):
        # Strong robust baseline: Chi2 innovation gating (rejects outlier update, no local anomaly patch)
        trial = copy.deepcopy(world)
        trial_info = calibrator.update(trial, body_id, pid, action, obs, enable_outlier_damping=True)
        if float(trial_info["mahalanobis"]) > 3.5:
            return {"gated_rejected": True, "mahalanobis": float(trial_info["mahalanobis"]), "outlier_detected": True}
        return calibrator.update(world, body_id, pid, action, obs, enable_outlier_damping=False)
    enable_damping = method.startswith("Physel-3D")
    return calibrator.update(world, body_id, pid, action, obs, enable_outlier_damping=enable_damping)


def _run_method(world, case, method: str, case_seed: int) -> tuple[bool, bool, list[dict]]:
    calibrator = HierarchicalBayesianCalibrator()
    prober = SafeActiveProber()
    body_id, pid = case["target_body_id"], case["target_pid"]
    truth = case["true_params"]
    g = abs(float(world.field.gravity_mps2[2]))
    rng = np.random.default_rng(case_seed)
    probes: list[dict] = []
    crushed = False
    abstained = False

    if method.startswith("Prior-Only"):
        return False, False, probes

    if method.startswith("Naive"):
        # Blind fixed 5.0 N probe sequence without CBF safety check or SWAP isolation
        if case.get("outlier_probe"):
            if case.get("clean_global_probe"):
                cp = case["clean_global_probe"]
                c_act = {"probe_type": cp["probe_type"], "force_n": float(cp["force_n"])}
                c_obs = _simulate_physical_probe(c_act["probe_type"], c_act["force_n"], g, truth, rng)
                c_info = calibrator.update(world, body_id, pid, c_act, c_obs, enable_outlier_damping=False)
                probes.append({"action": c_act, "observation": c_obs.tolist(), "update": c_info})
            op = case["outlier_probe"]
            action = {"probe_type": op["probe_type"], "force_n": float(op["force_n"])}
            obs = np.asarray(op["anomalous_obs"], dtype=float)
            info = calibrator.update(world, body_id, pid, action, obs, enable_outlier_damping=False)
            probes.append({"action": action, "observation": obs.tolist(), "update": info})
            return False, False, probes
        for ptype in ("micro_lift", "micro_squeeze", "micro_push"):
            force = 5.0
            if force > truth["yield_force_n"]:
                crushed = True
                probes.append({"action": {"probe_type": ptype, "force_n": force}, "crushed": True})
                break
            action = {"probe_type": ptype, "force_n": force}
            obs = _simulate_physical_probe(ptype, force, g, truth, rng)
            info = calibrator.update(world, body_id, pid, action, obs, enable_outlier_damping=False)
            probes.append({"action": action, "observation": obs.tolist(), "update": info})
        return crushed, False, probes

    # On SWAP local-patch outlier cases: 1 clean global probe (must learn mu=0.50!) + 1 local-patch glitch
    if case.get("outlier_probe"):
        if case.get("clean_global_probe"):
            cp = case["clean_global_probe"]
            c_act = {"probe_type": cp["probe_type"], "force_n": float(cp["force_n"])}
            c_obs = _simulate_physical_probe(c_act["probe_type"], c_act["force_n"], g, truth, rng)
            c_info = _apply_update(calibrator, world, body_id, pid, c_act, c_obs, method)
            probes.append({"action": c_act, "observation": c_obs.tolist(), "update": c_info})
        op = case["outlier_probe"]
        action = {"probe_type": op["probe_type"], "force_n": float(op["force_n"])}
        obs = np.asarray(op["anomalous_obs"], dtype=float)
        if action["force_n"] > truth["yield_force_n"]:
            crushed = True
        else:
            info = _apply_update(calibrator, world, body_id, pid, action, obs, method)
            probes.append({"action": action, "observation": obs.tolist(), "update": info})
        return crushed, False, probes

    # Active safe probing (up to 3 D-optimal CBF-guarded probes; strict abstention when safe limit <= 0)
    for _ in range(3):
        if not prober.needs_probing(world, body_id, uncertainty_thresh=0.15):
            break
        selected = prober.select_safe_probe(world, body_id, pid)
        if selected.get("abstained") or selected.get("probe_action") is None:
            abstained = True
            probes.append({"abstained": True, "reason": selected.get("reason"), "safe_limit_n": selected.get("safe_limit_n", 0.0)})
            break
        action = selected["probe_action"]
        if action["force_n"] > truth["yield_force_n"]:
            crushed = True
            probes.append({"action": action, "crushed": True})
            break
        obs = _simulate_physical_probe(action["probe_type"], action["force_n"], g, truth, rng)
        info = _apply_update(calibrator, world, body_id, pid, action, obs, method)
        probes.append({"action": action, "observation": obs.tolist(), "update": info})
    return crushed, abstained, probes


def run(out_dir="results"):
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    rows = []
    methods = (
        "Prior-Only (No Calibration)",
        "Naive-Fixed-Probe (w/o CBF)",
        "Uncalibrated-EKF (w/o Robust Gating)",
        "Innovation-Gated EKF (Chi2 Gating)",
        "Physel-3D (Full: CBF + Hierarchical SWAP)",
    )
    for c_idx, case in enumerate(make_bench2_counterfactual_twins()):
        truth = case["true_params"]
        prior = copy.deepcopy(case["world_prior"])
        prior_rel_mae = _rel_mae(prior, truth)
        prior_rel_std = _rel_std_mean(prior)
        is_swap = case["twin_group"] == "swap"
        is_ultra_fragile = case["twin_group"] == "ultra_fragile"
        is_fragile = truth["yield_force_n"] < 5.0
        method_rows = []
        for method in methods:
            world = copy.deepcopy(prior)
            # Use identical case_seed across methods so every method observes identical sensor noise realizations
            crushed, abstained, probes = _run_method(world, case, method, case_seed=9100 + c_idx)
            post_rel_mae = _rel_mae(world, truth)
            post_rel_std = _rel_std_mean(world)
            belief = world.get_physel("target", "target_p").belief
            target_body = world.get_body("target")
            mae_red = (
                100.0 * (prior_rel_mae - post_rel_mae) / max(prior_rel_mae, 1e-12)
                if (not is_swap and not is_ultra_fragile)
                else 0.0
            )
            method_rows.append({
                "method": method,
                "is_swap": is_swap,
                "is_ultra_fragile": is_ultra_fragile,
                "is_fragile": is_fragile,
                "abstained": abstained,
                "mass_mae": float(abs(belief.mass_kg.mean - truth["mass_kg"])),
                "stiffness_mae": float(abs(belief.stiffness_npm.mean - truth["stiffness_npm"])),
                "friction_mae": _friction_error(world, truth),
                "rel_mae_prior": prior_rel_mae,
                "rel_mae_post": post_rel_mae,
                "mae_reduction_pct": float(mae_red),
                "crush_rate_pct": 100.0 * float(crushed),
                "swap_friction_drift": _friction_error(world, truth) if is_swap else None,
                "swap_patch_logged": bool(len(getattr(target_body, "local_anomalies", None) or []) > 0) if is_swap else None,
                "uncertainty_std_reduction_pct": float(
                    100.0 * (prior_rel_std - post_rel_std) / max(prior_rel_std, 1e-12)
                ),
                "probes_used": sum(1 for p in probes if not p.get("abstained")),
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
        twin_vals = [item for item in all_vals if not item["is_swap"] and not item["is_ultra_fragile"]]
        swap_vals = [item for item in all_vals if item["is_swap"]]
        fragile_vals = [item for item in all_vals if item["is_fragile"]]
        ultra_vals = [item for item in all_vals if item["is_ultra_fragile"]]
        aggregate[method] = {
            "mass_mae": float(np.mean([item["mass_mae"] for item in twin_vals])),
            "stiffness_mae": float(np.mean([item["stiffness_mae"] for item in twin_vals])),
            "friction_mae": float(np.mean([item["friction_mae"] for item in twin_vals])),
            "mae_reduction_pct": float(np.mean([item["mae_reduction_pct"] for item in twin_vals])),
            "crush_rate_pct": float(np.mean([item["crush_rate_pct"] for item in all_vals])),
            "fragile_crush_rate_pct": float(np.mean([item["crush_rate_pct"] for item in fragile_vals])),
            "ultra_fragile_abstain_pct": float(100.0 * np.mean([bool(item["abstained"]) for item in ultra_vals])),
            "swap_friction_drift": float(np.mean([item["swap_friction_drift"] for item in swap_vals])),
            "swap_patch_logged_pct": float(100.0 * np.mean([bool(item["swap_patch_logged"]) for item in swap_vals])),
            "uncertainty_std_reduction_pct": float(
                np.mean([item["uncertainty_std_reduction_pct"] for item in twin_vals])
            ),
            "mean_probes_used": float(np.mean([item["probes_used"] for item in all_vals])),
        }
    result = {
        "benchmark": "bench2_calibration",
        "simulator": "independent_noisy_substepped_physics",
        "cases": rows,
        "aggregate_mean": aggregate,
    }
    (out_path / "bench2_calibration.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()
    run(args.out_dir)


if __name__ == "__main__":
    main()
