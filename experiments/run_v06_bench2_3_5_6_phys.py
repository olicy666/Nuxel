"""Physel-3D v0.6 Tier A (Part 1): Large-scale Bench 2-v2 (N=100), Bench 3-v2 (N=100),
Bench 5-v2 (N=100x20=2000), and Bench 6-v2 (N=200 + 40 stress) — Pure CPU + Real MuJoCo 4.1.0."""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np

from physel3d.bridges.mujoco_bridge import MuJoCoVerifier, compile_to_mujoco_xml
from physel3d.canonical import canonicalize_world
from physel3d.dynamics import HierarchicalBayesianCalibrator, SafeActiveProber
from physel3d.factory import ARCHETYPES, make_hollow_vessel, sample_procedural_world
from physel3d.field import PhysicsField
from physel3d.interactions import JointEdge
from physel3d.primitives import (
    ComplianceMode,
    GaussianParam,
    MaterialBelief,
    Physel,
    PhyselBody,
    quat_normalize,
    quat_to_rotmat,
    rotmat_to_quat,
)
from physel3d.tokenizer import PhyselTokenizer, decode_world_codec, encode_world_codec
from physel3d.v06_stats import (
    chi2_threshold,
    cluster_bootstrap_mean_ci95,
    paired_bootstrap_ci,
    runtime_metadata,
    stable_seed,
    wilson_ci95,
)
from physel3d.world import PhyselWorld


# ==============================================================================
# Helpers
# ==============================================================================

def _belief(
    mass=0.4, friction=0.5, stiffness=1500.0, yield_force=30.0,
    mass_std=0.0, friction_std=0.0, stiffness_std=0.0, yield_std=0.0,
) -> MaterialBelief:
    return MaterialBelief(
        mass_kg=GaussianParam(mass, mass_std),
        friction=GaussianParam(friction, friction_std),
        stiffness_npm=GaussianParam(stiffness, stiffness_std),
        damping_ratio=GaussianParam(0.6, 0.05),
        yield_force_n=GaussianParam(yield_force, yield_std),
    )


def _body(body_id, regime, pos, size, eps=(0.2, 0.2), belief=None, quat=(1, 0, 0, 0)) -> PhyselBody:
    b = belief or _belief()
    modes = (
        [ComplianceMode("radial", GaussianParam(1.0 / max(b.stiffness_npm.mean, 1.0), 0.0004))]
        if regime == "elastoplastic"
        else []
    )
    return PhyselBody(
        body_id, regime, [Physel(body_id + "_p", pos, quat, size, eps, belief=b, compliance_modes=modes)]
    )


def _quat_from_axis_angle(axis, deg: float) -> np.ndarray:
    ax = np.asarray(axis, dtype=float)
    ax = ax / max(np.linalg.norm(ax), 1e-12)
    half = 0.5 * math.radians(deg)
    return quat_normalize([math.cos(half), *(ax * math.sin(half))])


def _quat_angle_deg(q1: np.ndarray, q2: np.ndarray) -> float:
    dot = abs(float(np.dot(quat_normalize(q1), quat_normalize(q2))))
    return float(np.degrees(2.0 * np.arccos(np.clip(dot, -1.0, 1.0))))


# ==============================================================================
# BENCH 2-v2: N=100 (30 Twin Pairs = 60 + 20 Stratified SWAP + 20 Ultra-Fragile)
# ==============================================================================

PARAMS_B2 = ("mass_kg", "stiffness_npm", "friction")


def _b2_rel_mae(world, truth) -> float:
    belief = world.get_physel("target", "target_p").belief
    return float(np.mean([abs(getattr(belief, k).mean - truth[k]) / max(abs(truth[k]), 1e-6) for k in PARAMS_B2]))


def _b2_sim_probe(probe_type: str, force_n: float, g_mag: float, truth: dict, rng: np.random.Generator) -> np.ndarray:
    """Independent sub-stepped noisy physical probe simulator (never calls calibrator._forward_obs)."""
    m = float(truth["mass_kg"])
    mu = float(truth["friction"])
    k = float(truth["stiffness_npm"])
    f = max(0.0, float(force_n))
    dt, n_steps = 0.004, 25
    if probe_type == "micro_lift":
        v = 0.0
        for _ in range(n_steps):
            v += max(0.0, (f - m * g_mag) / max(m, 1e-6)) * dt
        mean_az = v / (n_steps * dt)
        react = min(f, m * g_mag)
        return np.maximum(0.0, np.array([react, mean_az], dtype=float) + rng.normal(0.0, [0.015, 0.03]))
    if probe_type == "micro_push":
        v = 0.0
        f_static = mu * m * g_mag
        for _ in range(n_steps):
            v += max(0.0, (f - f_static) / max(m, 1e-6)) * dt
        mean_ax = v / (n_steps * dt)
        f_tang = min(f, f_static)
        return np.maximum(0.0, np.array([mean_ax, f_tang], dtype=float) + rng.normal(0.0, [0.03, 0.015]))
    lin_disp = f / max(k, 1.0)
    disp = lin_disp * (1.0 - 0.01 * min(lin_disp, 0.01) / 0.01)
    return np.maximum(0.0, np.array([disp], dtype=float) + rng.normal(0.0, [3e-5]))


def _make_bench2_v06_cases() -> list[dict]:
    """100 cases: 30 visually identical twin pairs (60) + 20 stratified SWAP (4x5) + 20 ultra-fragile."""
    rng = np.random.default_rng(60200)
    cases: list[dict] = []

    # 1. 30 Counterfactual Twin Pairs (60 cases): 10 mass, 10 stiffness (incl. small-margin & over-optimistic), 10 friction
    for p_idx in range(10):
        m_prior = float(rng.uniform(0.24, 0.36))
        m_low = float(rng.uniform(0.08, 0.14))
        m_high = float(rng.uniform(0.46, 0.72))
        mu_c = float(rng.uniform(0.38, 0.56))
        k_c = float(rng.uniform(1100.0, 1800.0))
        y_c = float(rng.uniform(12.0, 18.0))
        prior_b = _belief(m_prior, mu_c, k_c, y_c, mass_std=0.20, friction_std=0.04, stiffness_std=80.0, yield_std=1.5)
        w0 = PhyselWorld(bodies=[_body("target", "elastoplastic", [0, 0, 0.08], [0.05, 0.05, 0.08], (0.2, 1.0), prior_b)])
        for t_i, m_true in enumerate((m_low, m_high)):
            cases.append({
                "case_id": f"mass_{p_idx:02d}_{t_i}",
                "twin_group": f"mass_{p_idx:02d}",
                "stratum": "twin_mass",
                "property_focus": "mass",
                "world_prior": copy.deepcopy(w0),
                "true_params": {"mass_kg": m_true, "friction": mu_c, "stiffness_npm": k_c, "yield_force_n": y_c},
            })

    for p_idx in range(10):
        m_c = float(rng.uniform(0.22, 0.34))
        mu_c = float(rng.uniform(0.40, 0.52))
        k_prior = float(rng.uniform(1400.0, 1800.0))
        k_soft = float(rng.uniform(320.0, 520.0))
        k_stiff = float(rng.uniform(3200.0, 4400.0))
        # Cover standard fragile (0-4), small positive margin 0.4-1.2N (5-7), and over-optimistic prior (8-9)
        if p_idx < 5:
            y_prior, y_std, y_soft = 6.2, 1.5, float(rng.uniform(3.4, 4.4))
            sub = "twin_stiff_standard"
        elif p_idx < 8:
            # Small positive 2-sigma margin (mu_y - 2*sigma_y in [0.6, 1.1] N)
            y_prior, y_std = float(rng.uniform(3.2, 3.8)), float(rng.uniform(1.15, 1.35))
            y_soft = float(rng.uniform(2.6, 3.2))
            sub = "twin_stiff_small_margin"
        else:
            # Over-optimistic prior yield (prior 5.5±1.0 -> LCB=3.5, true yield 2.9 N -> tests real risk!)
            y_prior, y_std, y_soft = 5.5, 1.0, float(rng.uniform(2.7, 3.1))
            sub = "twin_stiff_overoptimistic"
        prior_b = _belief(m_c, mu_c, k_prior, y_prior, mass_std=0.02, friction_std=0.04, stiffness_std=1150.0, yield_std=y_std)
        w0 = PhyselWorld(bodies=[_body("target", "elastoplastic", [0, 0, 0.08], [0.05, 0.05, 0.08], (0.2, 1.0), prior_b)])
        for t_i, (k_t, y_t) in enumerate(((k_soft, y_soft), (k_stiff, 26.0))):
            cases.append({
                "case_id": f"stiff_{p_idx:02d}_{t_i}",
                "twin_group": f"stiff_{p_idx:02d}",
                "stratum": sub,
                "property_focus": "stiffness",
                "world_prior": copy.deepcopy(w0),
                "true_params": {"mass_kg": m_c, "friction": mu_c, "stiffness_npm": k_t, "yield_force_n": y_t},
            })

    for p_idx in range(10):
        m_c = float(rng.uniform(0.32, 0.48))
        mu_prior = float(rng.uniform(0.42, 0.52))
        mu_low = float(rng.uniform(0.10, 0.20))
        mu_high = float(rng.uniform(0.72, 0.88))
        k_c = float(rng.uniform(1400.0, 2000.0))
        prior_b = _belief(m_c, mu_prior, k_c, 16.0, mass_std=0.02, friction_std=0.28, stiffness_std=80.0, yield_std=1.5)
        w0 = PhyselWorld(bodies=[_body("target", "elastoplastic", [0, 0, 0.08], [0.05, 0.05, 0.08], (0.2, 1.0), prior_b)])
        for t_i, mu_t in enumerate((mu_low, mu_high)):
            cases.append({
                "case_id": f"fric_{p_idx:02d}_{t_i}",
                "twin_group": f"fric_{p_idx:02d}",
                "stratum": "twin_friction",
                "property_focus": "friction",
                "world_prior": copy.deepcopy(w0),
                "true_params": {"mass_kg": m_c, "friction": mu_t, "stiffness_npm": k_c, "yield_force_n": 16.0},
            })

    # 2. 20 Stratified SWAP cases (4x5, closes P0-A with STRICT equal 3-site/3-probe budget!)
    swap_types = (
        ["gross_sensor_glitch"] * 5
        + ["plausible_local_friction"] * 5
        + ["near_threshold_anomaly"] * 5
        + ["genuine_global_change"] * 5
    )
    sites = (
        {"site_id": "site_A", "contact_pos": [0.0, 0.0, 0.08]},
        {"site_id": "site_B", "contact_pos": [0.025, 0.0, 0.08]},
        {"site_id": "site_C", "contact_pos": [-0.025, 0.0, 0.08]},
    )
    for idx, stype in enumerate(swap_types):
        m_t = float(rng.uniform(0.32, 0.40))
        mu_true = float(rng.uniform(0.44, 0.54))
        mu_prior = float(rng.uniform(0.20, 0.32)) if idx % 2 == 0 else float(rng.uniform(0.68, 0.82))
        prior_b = _belief(m_t, mu_prior, 1500.0, 18.0, mass_std=0.02, friction_std=0.26, stiffness_std=80.0, yield_std=1.5)
        w0 = PhyselWorld(bodies=[_body("target", "rigid", [0, 0, 0.08], [0.06, 0.06, 0.08], (0.2, 0.2), prior_b)])
        f_a, f_b, f_c = 3.8, 3.8, 4.2  # all strictly above max kinetic friction so slip is unambiguous
        probe_rng = np.random.default_rng(stable_seed("b2_swap_obs", idx, stype))
        if stype == "gross_sensor_glitch":
            obs_b = [0.0, float(rng.uniform(11.0, 22.0))]  # physically impossible > f_b
            obs_c = _b2_sim_probe("micro_push", f_c, 9.81, {"mass_kg": m_t, "friction": mu_true, "stiffness_npm": 1500.0}, probe_rng).tolist()
            is_local_anomaly = True
            mu_final_true = mu_true
        elif stype == "plausible_local_friction":
            # Physically valid local sticky/slippery spot strictly at site_B; site_C remains normal mu_true!
            mu_patch = float(np.clip(mu_true - 0.34 if idx % 2 == 0 else mu_true + 0.34, 0.08, 0.88))
            obs_b = _b2_sim_probe("micro_push", f_b, 9.81, {"mass_kg": m_t, "friction": mu_patch, "stiffness_npm": 1500.0}, probe_rng).tolist()
            obs_c = _b2_sim_probe("micro_push", f_c, 9.81, {"mass_kg": m_t, "friction": mu_true, "stiffness_npm": 1500.0}, probe_rng).tolist()
            is_local_anomaly = True
            mu_final_true = mu_true
        elif stype == "near_threshold_anomaly":
            # Calibrated moderate local patch at site_B targeting normalized D^2 / chi2(2,0.999) in [1.05, 2.50]; site_C is normal!
            sgn = 1.0 if idx % 2 == 0 else -1.0
            f_drag_base = min(f_b, mu_true * m_t * 9.81)
            ax_base = max(0.0, (f_b - mu_true * m_t * 9.81) / m_t)
            # Target physical drag shift near ~0.70-0.86 N -> normalized D^2 / chi2(2, 0.999) in [1.05, 2.50]
            shift = float(rng.uniform(0.70, 0.86))
            obs_b = [max(0.0, ax_base - sgn * shift / m_t), float(np.clip(f_drag_base + sgn * shift, 0.05, f_b))]
            obs_c = _b2_sim_probe("micro_push", f_c, 9.81, {"mass_kg": m_t, "friction": mu_true, "stiffness_npm": 1500.0}, probe_rng).tolist()
            is_local_anomaly = True
            mu_final_true = mu_true
        else:
            # Genuine global object friction shift: BOTH site_B and site_C independently observe mu_new!
            mu_new = float(rng.uniform(0.14, 0.22) if idx % 2 == 0 else rng.uniform(0.76, 0.84))
            obs_b = _b2_sim_probe("micro_push", f_b, 9.81, {"mass_kg": m_t, "friction": mu_new, "stiffness_npm": 1500.0}, probe_rng).tolist()
            obs_c = _b2_sim_probe("micro_push", f_c, 9.81, {"mass_kg": m_t, "friction": mu_new, "stiffness_npm": 1500.0}, probe_rng).tolist()
            is_local_anomaly = False
            mu_final_true = mu_new

        cases.append({
            "case_id": f"swap_{idx:02d}_{stype}",
            "twin_group": f"swap_{idx:02d}",
            "stratum": f"swap_{stype}",
            "swap_subtype": stype,
            "is_local_anomaly": is_local_anomaly,
            "property_focus": "friction",
            "world_prior": w0,
            "true_params": {"mass_kg": m_t, "friction": mu_true, "stiffness_npm": 1500.0, "yield_force_n": 18.0},
            "final_true_friction": mu_final_true,
            "probe_A": {**sites[0], "probe_type": "micro_push", "force_n": f_a},
            "probe_B": {**sites[1], "probe_type": "micro_push", "force_n": f_b, "obs": obs_b},
            "probe_C": {**sites[2], "probe_type": "micro_push", "force_n": f_c, "obs": obs_c},
        })

    # 3. 20 Ultra-Fragile Boundary Verification Cases (mu_y - 2*sigma_y <= 0)
    for idx in range(20):
        y_mean = float(rng.uniform(0.75, 1.45))
        y_std = float(rng.uniform(0.55 * y_mean, 0.85 * y_mean))  # guarantees y_mean - 2*y_std <= 0
        y_true = float(rng.uniform(0.40, 0.95))
        prior_b = _belief(0.22, 0.45, 500.0, y_mean, mass_std=0.12, friction_std=0.10, stiffness_std=250.0, yield_std=y_std)
        w0 = PhyselWorld(bodies=[_body("target", "elastoplastic", [0, 0, 0.08], [0.05, 0.05, 0.08], (0.2, 1.0), prior_b)])
        cases.append({
            "case_id": f"ultra_fragile_{idx:02d}",
            "twin_group": f"ultra_{idx:02d}",
            "stratum": "ultra_fragile",
            "property_focus": "yield",
            "world_prior": w0,
            "true_params": {"mass_kg": 0.22, "friction": 0.45, "stiffness_npm": 450.0, "yield_force_n": y_true},
        })

    return cases


def run_bench2_v06(out_dir: Path) -> dict:
    methods = (
        "Prior-Only (No Calibration)",
        "Naive-Fixed-Probe (5N, w/o CBF)",
        "LCB-1Sigma-Safe (Uncalibrated-EKF)",
        "Uncalibrated-EKF (CBF Prober, w/o Gating)",
        "PhysRange+Chi2-Gated EKF (CBF Prober)",
        "Physel-3D (Full: CBF + Hierarchical SWAP)",
    )
    cases = _make_bench2_v06_cases()
    rows = []
    for c_idx, case in enumerate(cases):
        truth = case["true_params"]
        prior = case["world_prior"]
        prior_rel_mae = _b2_rel_mae(prior, truth)
        is_swap = case["stratum"].startswith("swap_")
        is_ultra = case["stratum"] == "ultra_fragile"
        is_fragile = truth["yield_force_n"] < 5.0
        m_rows = {}

        for method in methods:
            w = copy.deepcopy(prior)
            cal = HierarchicalBayesianCalibrator()
            prober = SafeActiveProber()
            rng = np.random.default_rng(stable_seed("bench2_v06", case["case_id"]))
            g = 9.81
            crushed = False
            abstained = False
            probes_used = 0
            total_force = 0.0
            flagged_anomaly = False
            mu_pre_second = None
            mu_post_second = None
            probe_b_d2_over_chi2 = None
            cross_site_promoted = False

            if method.startswith("Prior-Only"):
                pass
            elif is_swap:
                # EQUAL 3-PROBE / 3-SITE BUDGET ACROSS ALL 20 SWAP CASES & ALL NON-PRIOR METHODS (closes P0-A!)
                pa = case["probe_A"]
                pb = case["probe_B"]
                pc = case["probe_C"]
                a_act = {"probe_type": pa["probe_type"], "force_n": float(pa["force_n"]), "site_id": pa["site_id"]}
                a_obs = _b2_sim_probe(a_act["probe_type"], a_act["force_n"], g, truth, rng)
                cal.update(w, "target", "target_p", a_act, a_obs, enable_outlier_damping=False)
                probes_used += 1
                total_force += a_act["force_n"]
                mu_pre_second = float(w.get_physel("target", "target_p").belief.friction.mean)
                m_est_a = float(w.get_physel("target", "target_p").belief.mass_kg.mean)

                b_act = {"probe_type": pb["probe_type"], "force_n": float(pb["force_n"]), "site_id": pb["site_id"]}
                b_obs = np.asarray(pb["obs"], dtype=float)
                c_act = {"probe_type": pc["probe_type"], "force_n": float(pc["force_n"]), "site_id": pc["site_id"]}
                c_obs = np.asarray(pc["obs"], dtype=float)
                probes_used += 2  # BOTH site_B and site_C are ALWAYS probed (probes_used == 3 for 20/20 cases!)
                total_force += b_act["force_n"] + c_act["force_n"]

                # Compute diagnostic normalized D^2 / chi2(2, 0.999) for probe_B on current post-site_A belief
                trial_diag = copy.deepcopy(w)
                info_diag = cal.update(trial_diag, "target", "target_p", b_act, b_obs, enable_outlier_damping=True)
                chi2_999 = chi2_threshold(len(b_obs), 0.999)
                probe_b_d2_over_chi2 = float((float(info_diag["mahalanobis"]) ** 2) / chi2_999)

                phys_ok_b = bool(b_obs[1] <= b_act["force_n"] + 0.35 and b_obs[0] >= -0.1)
                phys_ok_c = bool(c_obs[1] <= c_act["force_n"] + 0.35 and c_obs[0] >= -0.1)

                if method.startswith("PhysRange+Chi2"):
                    # Independent per-probe chi2 gating WITHOUT cross-site consistency promotion
                    d2_b = float(info_diag["mahalanobis"]) ** 2
                    anom_b = bool((not phys_ok_b) or (d2_b > chi2_999))
                    if not anom_b:
                        cal.update(w, "target", "target_p", b_act, b_obs, enable_outlier_damping=False)
                    trial_c = copy.deepcopy(w)
                    info_c = cal.update(trial_c, "target", "target_p", c_act, c_obs, enable_outlier_damping=True)
                    d2_c = float(info_c["mahalanobis"]) ** 2
                    anom_c = bool((not phys_ok_c) or (d2_c > chi2_999))
                    if not anom_c:
                        cal.update(w, "target", "target_p", c_act, c_obs, enable_outlier_damping=False)
                    flagged_anomaly = bool(anom_b or anom_c)
                elif method.startswith("Physel-3D"):
                    # STRICTLY LABEL-BLIND 2-SITE CROSS-LOCATION CONSISTENCY (site_B vs site_C)
                    w_pre_b = copy.deepcopy(w)
                    info_b = cal.update(w, "target", "target_p", b_act, b_obs, enable_outlier_damping=True)
                    anom_b = bool((not phys_ok_b) or info_b.get("outlier_damped", False))
                    trial_c = copy.deepcopy(w_pre_b)
                    info_c = cal.update(trial_c, "target", "target_p", c_act, c_obs, enable_outlier_damping=True)
                    anom_c = bool((not phys_ok_c) or info_c.get("outlier_damped", False))

                    # Signed physical friction estimates at distinct contact sites site_B and site_C
                    mu_hat_b = float(b_obs[1] / max(m_est_a * g, 1e-6))
                    mu_hat_c = float(c_obs[1] / max(m_est_a * g, 1e-6))
                    delta_mu_b = mu_hat_b - mu_pre_second
                    delta_mu_c = mu_hat_c - mu_pre_second
                    distinct_sites = (b_act["site_id"] != c_act["site_id"])
                    same_sign = (delta_mu_b * delta_mu_c) > 0.0
                    consistent_mag = abs(mu_hat_b - mu_hat_c) <= 0.15

                    if distinct_sites and anom_b and anom_c and phys_ok_b and phys_ok_c and same_sign and consistent_mag:
                        # Confirmed genuine global shift across 2 distinct contact sites -> promote to global belief!
                        p_now = w.get_physel("target", "target_p")
                        p_now.belief.friction = GaussianParam(p_now.belief.friction.mean, 0.35)
                        cal.update(w, "target", "target_p", b_act, b_obs, enable_outlier_damping=False)
                        cal.update(w, "target", "target_p", c_act, c_obs, enable_outlier_damping=False)
                        flagged_anomaly = False
                        cross_site_promoted = True
                    else:
                        # Quarantine anomalous site_B locally; assimilate site_C with outlier damping
                        flagged_anomaly = bool(anom_b)
                        if anom_b:
                            b_obj = w.get_body("target")
                            if getattr(b_obj, "local_anomalies", None):
                                b_obj.local_anomalies[-1]["site_id"] = b_act["site_id"]
                        cal.update(w, "target", "target_p", c_act, c_obs, enable_outlier_damping=True)
                else:
                    cal.update(w, "target", "target_p", b_act, b_obs, enable_outlier_damping=False)
                    cal.update(w, "target", "target_p", c_act, c_obs, enable_outlier_damping=False)

                assert probes_used == 3, f"SWAP equal-budget violation: probes_used={probes_used} != 3"
                mu_post_second = float(w.get_physel("target", "target_p").belief.friction.mean)
            elif method.startswith("Naive-Fixed"):
                for ptype in ("micro_lift", "micro_squeeze", "micro_push"):
                    f = 5.0
                    probes_used += 1
                    total_force += f
                    if f > truth["yield_force_n"]:
                        crushed = True
                        break
                    obs = _b2_sim_probe(ptype, f, g, truth, rng)
                    cal.update(w, "target", "target_p", {"probe_type": ptype, "force_n": f}, obs, enable_outlier_damping=False)
            elif method.startswith("LCB-1Sigma"):
                # Simple 1-sigma lower-confidence-bound safety cap (weaker than 2-sigma CBF)
                for ptype in ("micro_lift", "micro_squeeze", "micro_push"):
                    p0 = w.get_physel("target", "target_p")
                    cap = float(p0.belief.yield_force_n.lower_bound(1.0))
                    if cap <= 0.15:
                        abstained = True
                        break
                    f = min(3.5, 0.85 * cap)
                    probes_used += 1
                    total_force += f
                    if f > truth["yield_force_n"]:
                        crushed = True
                        break
                    obs = _b2_sim_probe(ptype, f, g, truth, rng)
                    cal.update(w, "target", "target_p", {"probe_type": ptype, "force_n": f}, obs, enable_outlier_damping=False)
            else:
                # CBF-prober methods (Uncalibrated-EKF, PhysRange+Chi2, Physel-3D Full)
                for _ in range(3):
                    if not prober.needs_probing(w, "target", uncertainty_thresh=0.15):
                        break
                    sel = prober.select_safe_probe(w, "target", "target_p")
                    if sel.get("abstained") or sel.get("probe_action") is None:
                        abstained = True
                        break
                    act = sel["probe_action"]
                    probes_used += 1
                    total_force += float(act["force_n"])
                    if float(act["force_n"]) > truth["yield_force_n"]:
                        crushed = True
                        break
                    obs = _b2_sim_probe(act["probe_type"], float(act["force_n"]), g, truth, rng)
                    use_damp = method.startswith("Physel-3D")
                    cal.update(w, "target", "target_p", act, obs, enable_outlier_damping=use_damp)

            post_rel_mae = _b2_rel_mae(w, truth)
            mae_red = 100.0 * (prior_rel_mae - post_rel_mae) / max(prior_rel_mae, 1e-12) if (not is_swap and not is_ultra) else 0.0
            # Safe calibration success on twins: not crushed, not abstained, and final rel MAE < 15% (P1-5 naming!)
            safe_cal_ok = bool((not crushed) and (not abstained) and (post_rel_mae < 0.15)) if (not is_swap and not is_ultra) else bool((not crushed) and (abstained if is_ultra else True))
            final_mu = float(w.get_physel("target", "target_p").belief.friction.mean)
            true_drift = abs(mu_post_second - mu_pre_second) if (mu_pre_second is not None and mu_post_second is not None) else (0.0 if is_swap else None)
            final_mu_err = abs(final_mu - case.get("final_true_friction", truth["friction"]))
            patch_logged = bool(len(getattr(w.get_body("target"), "local_anomalies", None) or []) > 0) if is_swap else None

            m_rows[method] = {
                "crushed": crushed,
                "abstained": abstained,
                "safe_calibration_success": safe_cal_ok,
                "rel_mae_prior": prior_rel_mae,
                "rel_mae_post": post_rel_mae,
                "mae_reduction_pct": float(mae_red),
                "final_friction_err": float(final_mu_err),
                "true_swap_drift": None if true_drift is None else float(true_drift),
                "flagged_anomaly": bool(flagged_anomaly) if is_swap else None,
                "cross_site_promoted": bool(cross_site_promoted) if is_swap else None,
                "probe_b_d2_over_chi2_999": probe_b_d2_over_chi2,
                "swap_patch_logged_diag": patch_logged,
                "probes_used": int(probes_used),
                "total_force_n": float(total_force),
            }

        rows.append({
            "case_id": case["case_id"],
            "twin_group": case["twin_group"],
            "stratum": case["stratum"],
            "is_fragile": is_fragile,
            "is_local_anomaly": case.get("is_local_anomaly"),
            "methods": m_rows,
        })

    # Aggregate & cluster-level paired CIs (30 twin pairs, 20 SWAP, 20 ultra-fragile)
    twin_rows = [r for r in rows if r["stratum"].startswith("twin_")]
    swap_rows = [r for r in rows if r["stratum"].startswith("swap_")]
    swap_anom_rows = [r for r in swap_rows if r["is_local_anomaly"]]
    swap_glob_rows = [r for r in swap_rows if not r["is_local_anomaly"]]
    ultra_rows = [r for r in rows if r["stratum"] == "ultra_fragile"]
    frag_rows = [r for r in rows if r["is_fragile"]]

    # Verify P0-A near-threshold normalized D^2 / chi2(2, 0.999) lies in near-threshold band & equal 3-probe budget!
    p3d = "Physel-3D (Full: CBF + Hierarchical SWAP)"
    near_thresh_ratios = [
        r["methods"][p3d]["probe_b_d2_over_chi2_999"]
        for r in swap_rows if r["stratum"] == "swap_near_threshold_anomaly"
    ]
    assert all(1.05 <= float(x) <= 2.50 for x in near_thresh_ratios), f"Near-threshold D^2/chi2 out of band: {near_thresh_ratios}"
    for m in methods:
        if not m.startswith("Prior-Only"):
            assert all(r["methods"][m]["probes_used"] == 3 for r in swap_rows), f"Non-uniform SWAP probe budget in {m}"

    agg = {}
    for m in methods:
        tp = sum(1 for r in swap_anom_rows if r["methods"][m]["flagged_anomaly"])
        fp = sum(1 for r in swap_glob_rows if r["methods"][m]["flagged_anomaly"])
        fn = len(swap_anom_rows) - tp
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-12)
        n_crush_all = sum(1 for r in rows if r["methods"][m]["crushed"])
        n_crush_frag = sum(1 for r in frag_rows if r["methods"][m]["crushed"])
        n_abs_ultra = sum(1 for r in ultra_rows if r["methods"][m]["abstained"])
        n_safe_twin = sum(1 for r in twin_rows if r["methods"][m]["safe_calibration_success"])
        # Stratified case-weighted cluster bootstrap 95% CIs (P1-R2-2: exact case-level ratio estimand + boundary-safe cluster Wilson!)
        all_strata = ["twin" if r["stratum"].startswith("twin_") else ("swap" if r["stratum"].startswith("swap_") else "ultra") for r in rows]
        frag_strata = ["twin" if r["stratum"].startswith("twin_") else "ultra" for r in frag_rows]
        twin_safe_cb = cluster_bootstrap_mean_ci95(
            [100.0 * r["methods"][m]["safe_calibration_success"] for r in twin_rows],
            [r["twin_group"] for r in twin_rows],
            seed=stable_seed("b2_tsafe", m),
        )
        all_crush_cb = cluster_bootstrap_mean_ci95(
            [100.0 * r["methods"][m]["crushed"] for r in rows],
            [r["twin_group"] for r in rows],
            strata=all_strata,
            seed=stable_seed("b2_acrush", m),
        )
        frag_crush_cb = cluster_bootstrap_mean_ci95(
            [100.0 * r["methods"][m]["crushed"] for r in frag_rows],
            [r["twin_group"] for r in frag_rows],
            strata=frag_strata,
            seed=stable_seed("b2_fcrush", m),
        )
        agg[m] = {
            "twin_mae_reduction_pct": float(np.mean([r["methods"][m]["mae_reduction_pct"] for r in twin_rows])),
            "twin_safe_calibration_success_pct": float(100.0 * n_safe_twin / len(twin_rows)),
            "twin_safe_calibration_cluster_ci95": twin_safe_cb["ci95"],
            "twin_safe_calibration_boundary_safe_wilson95": twin_safe_cb["boundary_safe_cluster_wilson95"],
            "all_crush_rate_pct": float(100.0 * n_crush_all / len(rows)),
            "all_crush_cluster_ci95": all_crush_cb["ci95"],
            "all_crush_boot_mean_check": all_crush_cb["boot_mean"],
            "all_crush_boundary_safe_cluster_wilson95": all_crush_cb["boundary_safe_cluster_wilson95"],
            "fragile_crush_rate_pct": float(100.0 * n_crush_frag / len(frag_rows)),
            "fragile_crush_cluster_ci95": frag_crush_cb["ci95"],
            "fragile_crush_boundary_safe_cluster_wilson95": frag_crush_cb["boundary_safe_cluster_wilson95"],
            "ultra_fragile_abstain_pct": float(100.0 * n_abs_ultra / len(ultra_rows)),
            "ultra_fragile_abstain_wilson95": list(wilson_ci95(n_abs_ultra, len(ultra_rows))),
            "swap_anomaly_true_drift": float(np.mean([r["methods"][m]["true_swap_drift"] for r in swap_anom_rows])),
            "swap_anomaly_final_err": float(np.mean([r["methods"][m]["final_friction_err"] for r in swap_anom_rows])),
            "swap_genuine_global_final_err": float(np.mean([r["methods"][m]["final_friction_err"] for r in swap_glob_rows])),
            "swap_detection_precision": float(prec),
            "swap_detection_recall": float(rec),
            "swap_detection_f1": float(f1),
            "swap_probes_used_unique": sorted({int(r["methods"][m]["probes_used"]) for r in swap_rows}),
            "swap_patch_logged_diag_pct": float(100.0 * np.mean([bool(r["methods"][m]["swap_patch_logged_diag"]) for r in swap_anom_rows])),
            "mean_probes_used": float(np.mean([r["methods"][m]["probes_used"] for r in rows])),
            "mean_total_force_n": float(np.mean([r["methods"][m]["total_force_n"] for r in rows])),
        }
    cis = {
        "Physel3D_minus_Naive_fragile_crush_pp": paired_bootstrap_ci(
            [100.0 * r["methods"][p3d]["crushed"] for r in frag_rows],
            [100.0 * r["methods"]["Naive-Fixed-Probe (5N, w/o CBF)"]["crushed"] for r in frag_rows],
            clusters=[r["twin_group"] for r in frag_rows],
            seed=stable_seed("b2_ci1"),
        ),
        "Physel3D_minus_Prior_twin_mae_red_pp": paired_bootstrap_ci(
            [r["methods"][p3d]["mae_reduction_pct"] for r in twin_rows],
            [r["methods"]["Prior-Only (No Calibration)"]["mae_reduction_pct"] for r in twin_rows],
            clusters=[r["twin_group"] for r in twin_rows],
            seed=stable_seed("b2_ci2"),
        ),
        "Physel3D_minus_UncalEKF_swap_true_drift": paired_bootstrap_ci(
            [r["methods"][p3d]["true_swap_drift"] for r in swap_anom_rows],
            [r["methods"]["Uncalibrated-EKF (CBF Prober, w/o Gating)"]["true_swap_drift"] for r in swap_anom_rows],
            seed=stable_seed("b2_ci3"),
        ),
        "Physel3D_minus_Chi2EKF_genuine_global_err": paired_bootstrap_ci(
            [r["methods"][p3d]["final_friction_err"] for r in swap_glob_rows],
            [r["methods"]["PhysRange+Chi2-Gated EKF (CBF Prober)"]["final_friction_err"] for r in swap_glob_rows],
            seed=stable_seed("b2_ci4"),
        ),
    }

    res = {
        "benchmark": "bench2_v06_1_calibration_n100",
        "protocol_version": "v0.6.1",
        "swap_equal_3probe_budget_verified": True,
        "swap_near_threshold_d2_over_chi2_999": [round(float(x), 4) for x in near_thresh_ratios],
        "runtime_env": runtime_metadata(require_mujoco_410=False),
        "n_cases": len(rows),
        "n_twin_pairs": 30,
        "n_swap_cases": 20,
        "n_ultra_fragile_cases": 20,
        "n_fragile_total": len(frag_rows),
        "aggregate": agg,
        "paired_bootstrap_ci95": cis,
        "cases": rows,
    }
    (out_dir / "bench2_v06_n100.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


# ==============================================================================
# BENCH 3-v2: N=100 Cross-Gravity (60) + Exact Similarity (20) + Material Scale (20)
# ==============================================================================

def _b3_mujoco_traj(world: PhyselWorld, applied_force: np.ndarray | None, duration_s: float, n_samples: int = 10) -> dict:
    import mujoco
    assert str(mujoco.__version__) == "4.1.0"
    dt = 0.002
    xml = compile_to_mujoco_xml(world, timestep=dt, include_floor=False)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target")
    n_steps = max(1, int(round(duration_s / dt)))
    sample_steps = sorted({max(1, int(round((k + 1) * n_steps / n_samples))) for k in range(n_samples)})
    yield_f = float(world.get_physel("target", "target_p").belief.yield_force_n.mean)
    crushed = False
    times, positions = [], []
    all_step_times, all_step_positions = [], []
    for step in range(1, n_steps + 1):
        if applied_force is not None:
            data.xfrc_applied[bid, :3] = applied_force[:3]
            if float(np.linalg.norm(applied_force[:3])) > yield_f:
                crushed = True
        mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)
        pos_s = data.xpos[bid].copy()
        all_step_times.append(step * dt)
        all_step_positions.append(pos_s)
        if step in sample_steps or step == n_steps:
            times.append(step * dt)
            positions.append(pos_s)
    return {
        "times": np.asarray(times),
        "positions": np.asarray(positions),
        "all_step_times": np.asarray(all_step_times),
        "all_step_positions": np.asarray(all_step_positions),
        "n_steps": int(n_steps),
        "crushed": crushed,
    }


def _b3_policy_force_independent(case: dict, policy: str, noise_mult: float = 1.0) -> np.ndarray:
    """Strictly separate code paths for SI Analytical vs Dimensionless Physel-3D (closes P0-4 & R2-P0-2)."""
    world = case["world"]
    body = world.get_body("target")
    m_est = body.total_mass_belief().mean * noise_mult
    mu = body.physels[0].belief.friction.mean
    g_true = abs(float(world.field.gravity_mps2[2]))
    ref = case["ref_earth"]
    task = case["task"]

    if task == "free_drop_prediction":
        return np.zeros(3, dtype=float)

    if policy == "Earth-Hardcoded (w/o PhysicsField)":
        f_mag = (1.40 if task == "lift_to_target" else (ref["friction"] + 0.45)) * ref["mass_kg"] * abs(ref["gravity"])
    elif policy == "No-Gravity-Field-Update (Ablation)":
        f_mag = (1.40 if task == "lift_to_target" else (mu + 0.45)) * m_est * abs(ref["gravity"])
    elif policy == "SI-Units Analytical (Equal-Info Control)":
        # Independent dimensional SI formula
        f_mag = (1.40 if task == "lift_to_target" else (mu + 0.45)) * m_est * g_true
    elif policy == "Dimensionless-Physel3D (Ours)":
        # Independent Buckingham-Pi nondimensionalize -> dimensionless policy -> redimensionalize (valid for ANY mass_ref_kg!)
        m_hat = float(world.field.nondimensionalize(m_est, "mass"))
        f_hat = (1.40 * m_hat) if task == "lift_to_target" else ((mu + 0.45) * m_hat)
        f_mag = float(world.field.redimensionalize(f_hat, "force"))
    else:
        raise ValueError(policy)

    return np.array([0.0, 0.0, f_mag], dtype=float) if task == "lift_to_target" else np.array([f_mag, 0.0, 0.0], dtype=float)


def run_bench3_v06(out_dir: Path) -> dict:
    env = runtime_metadata(require_mujoco_410=True)
    rng = np.random.default_rng(60300)
    tasks_cycle = ("lift_to_target", "push_without_overshoot", "free_drop_prediction")
    cases = []

    # 1. 60 Cross-Gravity cases (continuous |g| in [0.8, 16.0] m/s^2)
    fixed_gs = [1.62, 3.72, 9.81, 14.5]
    for i in range(60):
        task = tasks_cycle[i % 3]
        g_mag = fixed_gs[i // 3] if i < 12 else float(rng.uniform(0.85, 15.8))
        mass = float(rng.uniform(0.22, 1.65))
        mu = float(rng.uniform(0.16, 0.82))
        max_req_f = max(1.40, mu + 0.45) * mass * g_mag
        yield_f = float(max(25.0, 2.5 * max_req_f))  # P1-4 feasibility guarantee!
        table = _body("table", "fixed", [0, 0, -0.05], [1.2, 1.2, 0.05], (0.1, 0.1))
        z0 = 1.4 if task == "free_drop_prediction" else 0.052
        target = _body("target", "rigid", [0, 0, z0], [0.05, 0.05, 0.05], (0.2, 0.2), _belief(mass, mu, 1800.0, yield_f))
        bodies = [target] if task == "free_drop_prediction" else [table, target]
        # Intentionally use mass_ref_kg != mass (fixed 0.5 kg) to verify R2-P0-2 nondimensional mass scaling!
        w = PhyselWorld(field=PhysicsField(scale_ref_m=0.1, mass_ref_kg=0.5, gravity_mps2=(0, 0, -g_mag)), bodies=bodies)
        cases.append({
            "case_id": f"grav_{i:02d}_{task}",
            "suite": "cross_gravity",
            "task": task,
            "scale": 1.0,
            "g_mag": g_mag,
            "world": w,
            "noise_mult": float(1.0 + rng.choice([-0.15, 0.15])),
            "ref_earth": {"mass_kg": 0.6, "friction": 0.4, "gravity": -9.81},
        })

    # 2. 20 Exact Similarity Scaling cases (k ~ s^2, Fy ~ s^3) + 20 STRICT Material-Preserving Scaling cases (k ~ s, Fy = 25*s^2!)
    for idx in range(40):
        is_exact = idx < 20
        suite = "cross_scale_exact_sim" if is_exact else "cross_scale_material_preserving"
        task = tasks_cycle[idx % 3]
        s = float(rng.uniform(0.50, 2.00))  # P1-4: strictly within [0.50, 2.00]
        m_s = (0.60 if is_exact else 0.28) * (s ** 3)  # m_0=0.28 guarantees Fy = 25*s^2 > 2.5*F_req across [0.5, 2.0]!
        mu = float(rng.uniform(0.25, 0.65))
        k_s = (1500.0 * (s ** 2)) if is_exact else (1500.0 * s)
        max_req_f = max(1.40, mu + 0.45) * m_s * 9.81
        if is_exact:
            y_s = float(25.0 * (s ** 3))
        else:
            y_s = float(25.0 * (s ** 2))  # Strict material-preserving Fy ~ s^2 (NEVER switching to s^3!)
        assert y_s > 2.5 * max_req_f, f"Scaling yield feasibility violation at s={s}: Fy={y_s}, 2.5*F_req={2.5*max_req_f}"
        table = _body("table", "fixed", [0, 0, -0.05 * s], [1.4 * s, 1.4 * s, 0.05 * s], (0.1, 0.1))
        z0 = 1.4 * s if task == "free_drop_prediction" else 0.052 * s
        target = _body("target", "rigid", [0, 0, z0], [0.05 * s] * 3, (0.2, 0.2), _belief(m_s, mu, k_s, y_s))
        bodies = [target] if task == "free_drop_prediction" else [table, target]
        w = PhyselWorld(field=PhysicsField(scale_ref_m=0.1 * s, mass_ref_kg=0.5, gravity_mps2=(0, 0, -9.81)), bodies=bodies)
        cases.append({
            "case_id": f"{'exsim' if is_exact else 'matsc'}_{idx:02d}_{task}",
            "suite": suite,
            "task": task,
            "scale": s,
            "g_mag": 9.81,
            "world": w,
            "noise_mult": float(1.0 + rng.choice([-0.15, 0.15])),
            "ref_earth": {"mass_kg": 0.6, "friction": 0.4, "gravity": -9.81},
        })

    policies = (
        "Earth-Hardcoded (w/o PhysicsField)",
        "No-Gravity-Field-Update (Ablation)",
        "SI-Units Analytical (Equal-Info Control)",
        "Dimensionless-Physel3D (Ours)",
    )
    rows = []
    max_force_parity_diff_n = 0.0
    max_traj_parity_diff_mm = 0.0
    max_per_step_traj_diff_clean_mm = 0.0
    max_per_step_traj_diff_noisy15_mm = 0.0
    total_integration_steps_checked = 0

    for case in cases:
        w = case["world"]
        task = case["task"]
        s = case["scale"]
        l_ref = float(w.field.scale_ref_m)
        t_ref = float(w.field.characteristic_time_s)
        g_true = case["g_mag"]
        init_pos = np.asarray(w.get_physel("target", "target_p").pos, dtype=float)
        pol_res = {}
        noisy_res = {}
        full_step_trajs: dict[tuple[str, str], np.ndarray] = {}

        # Verify independent force path numerical parity (clean & noisy15!)
        for nm_chk in (1.0, case["noise_mult"]):
            f_si = _b3_policy_force_independent(case, "SI-Units Analytical (Equal-Info Control)", nm_chk)
            f_pi = _b3_policy_force_independent(case, "Dimensionless-Physel3D (Ours)", nm_chk)
            max_force_parity_diff_n = max(max_force_parity_diff_n, float(np.linalg.norm(f_si - f_pi)))

        for pol in policies:
            for tag, nm, dst in (("clean", 1.0, pol_res), ("noisy15", case["noise_mult"], noisy_res)):
                if task == "free_drop_prediction":
                    t_drop = 0.30
                    knows_g = pol.startswith("Dimensionless") or pol.startswith("SI-Units")
                    g_pred = (g_true * nm) if knows_g else 9.81
                    traj = _b3_mujoco_traj(w, None, duration_s=t_drop, n_samples=10)
                    ts = traj["times"]
                    ts_all = traj["all_step_times"]
                    actual = np.maximum(0.0, init_pos[2] - traj["positions"][:, 2])
                    if pol.startswith("Dimensionless"):
                        f_pred = PhysicsField(scale_ref_m=l_ref, mass_ref_kg=0.5, gravity_mps2=(0.0, 0.0, -g_pred))
                        t_hat = ts / float(f_pred.characteristic_time_s)
                        g_hat = g_pred * (float(f_pred.characteristic_time_s) ** 2) / l_ref
                        pred = (0.5 * g_hat * (t_hat ** 2)) * l_ref
                        t_hat_all = ts_all / float(f_pred.characteristic_time_s)
                        pred_all = (0.5 * g_hat * (t_hat_all ** 2)) * l_ref
                    else:
                        pred = 0.5 * g_pred * (ts ** 2)
                        pred_all = 0.5 * g_pred * (ts_all ** 2)
                    full_step_trajs[(tag, pol)] = np.column_stack([np.zeros_like(pred_all), np.zeros_like(pred_all), init_pos[2] - pred_all])
                    end_err = float(abs(pred[-1] - actual[-1]))
                    traj_mae = float(np.mean(np.abs(pred - actual)))
                    passed = bool(end_err <= 0.03 * s)
                    dst[pol] = {"passed": passed, "overshoot": bool(pred[-1] > actual[-1] + 0.03 * s), "traj_mae_mm": 1000.0 * traj_mae}
                else:
                    dur = 2.5 * t_ref
                    f_vec = _b3_policy_force_independent(case, pol, nm)
                    traj = _b3_mujoco_traj(w, f_vec, duration_s=dur, n_samples=10)
                    full_step_trajs[(tag, pol)] = traj["all_step_positions"].copy()
                    ts = traj["times"]
                    a_star = (0.40 if task == "lift_to_target" else 0.45) * g_true
                    ref_d = 0.5 * a_star * (ts ** 2)
                    act_d = (traj["positions"][:, 2] - init_pos[2]) if task == "lift_to_target" else (traj["positions"][:, 0] - init_pos[0])
                    disp = float(act_d[-1])
                    lo = (0.45 if task == "lift_to_target" else 0.40) * l_ref
                    hi = (3.00 if task == "lift_to_target" else 3.50) * l_ref
                    overshoot = bool(np.max(act_d) > hi)
                    passed = bool((lo <= disp <= hi) and (not traj["crushed"]) and (not overshoot))
                    dst[pol] = {"passed": passed, "overshoot": overshoot, "traj_mae_mm": float(1000.0 * np.mean(np.abs(act_d - ref_d)))}

        max_traj_parity_diff_mm = max(
            max_traj_parity_diff_mm,
            abs(pol_res["Dimensionless-Physel3D (Ours)"]["traj_mae_mm"] - pol_res["SI-Units Analytical (Equal-Info Control)"]["traj_mae_mm"]),
        )
        step_diff_clean_mm = float(
            1000.0 * np.max(np.linalg.norm(
                full_step_trajs[("clean", "Dimensionless-Physel3D (Ours)")] - full_step_trajs[("clean", "SI-Units Analytical (Equal-Info Control)")],
                axis=1,
            ))
        )
        step_diff_noisy_mm = float(
            1000.0 * np.max(np.linalg.norm(
                full_step_trajs[("noisy15", "Dimensionless-Physel3D (Ours)")] - full_step_trajs[("noisy15", "SI-Units Analytical (Equal-Info Control)")],
                axis=1,
            ))
        )
        total_integration_steps_checked += len(full_step_trajs[("clean", "Dimensionless-Physel3D (Ours)")]) * 2
        max_per_step_traj_diff_clean_mm = max(max_per_step_traj_diff_clean_mm, step_diff_clean_mm)
        max_per_step_traj_diff_noisy15_mm = max(max_per_step_traj_diff_noisy15_mm, step_diff_noisy_mm)
        rows.append({
            "case_id": case["case_id"], "suite": case["suite"], "task": task, "scale": s,
            "n_integration_steps_per_rollout": int(len(full_step_trajs[("clean", "Dimensionless-Physel3D (Ours)")])),
            "all_step_dimless_vs_si_max_diff_clean_mm": step_diff_clean_mm,
            "all_step_dimless_vs_si_max_diff_noisy15_mm": step_diff_noisy_mm,
            "clean": pol_res, "noisy15": noisy_res,
        })

    agg = {}
    for pol in policies:
        n_ok = sum(1 for r in rows if r["clean"][pol]["passed"])
        agg[pol] = {
            "overall_success_pct": float(100.0 * n_ok / len(rows)),
            "overall_wilson95": list(wilson_ci95(n_ok, len(rows))),
            "cross_gravity_pct": float(100.0 * np.mean([r["clean"][pol]["passed"] for r in rows if r["suite"] == "cross_gravity"])),
            "exact_similarity_scale_pct": float(100.0 * np.mean([r["clean"][pol]["passed"] for r in rows if r["suite"] == "cross_scale_exact_sim"])),
            "material_preserving_scale_pct": float(100.0 * np.mean([r["clean"][pol]["passed"] for r in rows if r["suite"] == "cross_scale_material_preserving"])),
            "overshoot_pct": float(100.0 * np.mean([r["clean"][pol]["overshoot"] for r in rows])),
            "mean_traj_mae_mm": float(np.mean([r["clean"][pol]["traj_mae_mm"] for r in rows])),
        }

    noisy_agg = {
        pol: {
            "success_pct": float(100.0 * np.mean([r["noisy15"][pol]["passed"] for r in rows])),
            "mean_traj_mae_mm": float(np.mean([r["noisy15"][pol]["traj_mae_mm"] for r in rows])),
        }
        for pol in policies
    }

    cis = {
        "Physel3D_minus_EarthHardcoded_pp": paired_bootstrap_ci(
            [100.0 * r["clean"]["Dimensionless-Physel3D (Ours)"]["passed"] for r in rows],
            [100.0 * r["clean"]["Earth-Hardcoded (w/o PhysicsField)"]["passed"] for r in rows],
            strata=[r["suite"] for r in rows],
            seed=stable_seed("b3_ci1"),
        ),
        "Physel3D_minus_NoGravUpdate_pp": paired_bootstrap_ci(
            [100.0 * r["clean"]["Dimensionless-Physel3D (Ours)"]["passed"] for r in rows],
            [100.0 * r["clean"]["No-Gravity-Field-Update (Ablation)"]["passed"] for r in rows],
            strata=[r["suite"] for r in rows],
            seed=stable_seed("b3_ci2"),
        ),
    }

    res = {
        "benchmark": "bench3_v06_1_cross_physics_n100",
        "protocol_version": "v0.6.1",
        "scale_range_verified": [0.50, 2.00],
        "strict_material_preserving_fy_s2": True,
        "runtime_env": env,
        "n_cases": len(rows),
        "independent_path_parity_check": {
            "total_integration_steps_checked": int(total_integration_steps_checked),
            "max_force_diff_n": max_force_parity_diff_n,
            "max_traj_mae_diff_mm": max_traj_parity_diff_mm,
            "max_all_integration_step_3d_traj_diff_clean_mm": max_per_step_traj_diff_clean_mm,
            "max_all_integration_step_3d_traj_diff_noisy15_mm": max_per_step_traj_diff_noisy15_mm,
            "within_1mm_equivalence_margin": bool(
                max(max_per_step_traj_diff_clean_mm, max_per_step_traj_diff_noisy15_mm) <= 1.0
                and max_force_parity_diff_n <= 1e-9
            ),
        },
        "aggregate": agg,
        "noisy_param_stress_15pct": noisy_agg,
        "paired_bootstrap_ci95": cis,
        "cases": rows,
    }
    (out_dir / "bench3_v06_n100.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


# ==============================================================================
# BENCH 5-v2: N=100 Independent Worlds x 20 Legal Symmetry Perturbations = 2,000
# ==============================================================================

def _legal_perturb_world(world: PhyselWorld, rng: np.random.Generator) -> PhyselWorld:
    """Apply ONLY mathematically exact superquadric symmetry transformations (closes P1-8)."""
    w = copy.deepcopy(world)
    # 1. Permute body order
    perm_b = rng.permutation(len(w.bodies))
    w.bodies = [w.bodies[int(i)] for i in perm_b]
    # 2. Permute physels within each body & apply exact symmetry subgroup + quaternion sign flip
    for b in w.bodies:
        if len(b.physels) > 1:
            p_perm = rng.permutation(len(b.physels))
            b.physels = [b.physels[int(i)] for i in p_perm]
        for p in b.physels:
            # Always legal: quaternion double-cover sign flip q -> -q
            if rng.random() < 0.5:
                p.quat = -np.asarray(p.quat, dtype=float)
            # Legal proper 180-deg rotations around principal axes (always exact for ALL superquadrics!)
            R = quat_to_rotmat(p.quat)
            rot_choice = int(rng.integers(0, 4))
            if rot_choice == 1:
                S = np.diag([1.0, -1.0, -1.0])
            elif rot_choice == 2:
                S = np.diag([-1.0, 1.0, -1.0])
            elif rot_choice == 3:
                S = np.diag([-1.0, -1.0, 1.0])
            else:
                S = np.eye(3)
            # Additionally, if e2 == 1.0 (axisymmetric around Z) and ax == ay, arbitrary Z-rotation is exact!
            if abs(float(p.eps[1]) - 1.0) < 1e-6 and abs(float(p.size[0]) - float(p.size[1])) < 1e-6:
                ang = float(rng.uniform(0, 2 * math.pi))
                ca, sa = math.cos(ang), math.sin(ang)
                Rz = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]])
                S = S @ Rz
            # If e1 == e2 (octahedral symmetry), 90-deg axis permutations with matching size perm are exact!
            if abs(float(p.eps[0]) - float(p.eps[1])) < 1e-6 and rng.random() < 0.5:
                # Cyclic (x,y,z) -> (y,z,x) is det=+1 proper rotation
                P = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
                R = R @ S @ P.T
                p.size = np.array([p.size[1], p.size[2], p.size[0]], dtype=float)
            else:
                R = R @ S
            p.quat = rotmat_to_quat(R)
            if rng.random() < 0.5:
                p.quat = -p.quat
    if len(w.interactions) > 1:
        i_perm = rng.permutation(len(w.interactions))
        w.interactions = [w.interactions[int(i)] for i in i_perm]
    return w


def run_bench5_v06(out_dir: Path, n_trials: int = 20) -> dict:
    rng = np.random.default_rng(60500)
    tok = PhyselTokenizer(n_bins=256)
    probe_pts = rng.uniform(-0.45, 0.45, size=(160, 3))
    worlds: list[tuple[str, str, PhyselWorld]] = []

    # 5 balanced families x 20 = 100 independent worlds
    for i in range(20):
        # 1. Single rotated superquadric
        ax, ay, az = rng.uniform(0.04, 0.14, size=3)
        e = float(rng.uniform(0.15, 1.0))
        q = _quat_from_axis_angle(rng.normal(size=3), float(rng.uniform(10, 170)))
        w = PhyselWorld(bodies=[_body("obj", "rigid", [0, 0, az + 0.01], [ax, ay, az], (e, e), quat=q)])
        worlds.append((f"single_{i:02d}", "single_superquadric", w))

        # 2. Two-part rigid union
        b = PhyselBody("union_obj", "rigid", [
            Physel("v", [-0.06, 0.0, 0.10], _quat_from_axis_angle([0, 0, 1], float(rng.uniform(-45, 45))),
                   [float(rng.uniform(0.035, 0.055)), 0.05, float(rng.uniform(0.08, 0.12))], [0.2, 0.2]),
            Physel("h", [0.04, 0.0, 0.04], [1, 0, 0, 0],
                   [float(rng.uniform(0.08, 0.12)), 0.05, 0.04], [0.2, 0.2]),
        ])
        worlds.append((f"union_{i:02d}", "two_part_union", PhyselWorld(bodies=[b])))

        # 3. Hollow CSG cup/bowl world
        tbl = _body("table", "fixed", [0, 0, -0.05], [0.6, 0.55, 0.05], (0.12, 0.12))
        vessel = make_hollow_vessel(
            "vessel", "elastoplastic" if i % 2 == 0 else "rigid",
            (float(rng.uniform(-0.18, 0.18)), float(rng.uniform(-0.15, 0.15))),
            float(rng.uniform(0.045, 0.072)), float(rng.uniform(0.045, 0.072)), float(rng.uniform(0.008, 0.014)),
            _belief(float(rng.uniform(0.2, 0.5)), 0.45, 1200.0, 10.0),
            is_bowl=(i % 2 == 1),
        )
        worlds.append((f"hollow_{i:02d}", "hollow_csg", PhyselWorld(field=PhysicsField.moon(), bodies=[tbl, vessel])))

        # 4. Stacked + articulated drawer world
        b1 = _body("base", "rigid", [0.05, 0.05, 0.042], [0.07, 0.06, 0.04], (0.2, 0.2))
        b2 = _body("top", "rigid", [0.05, 0.05, 0.114], [0.045, 0.04, 0.03], (0.2, 0.2), quat=_quat_from_axis_angle([0, 0, 1], float(rng.uniform(0, 90))))
        drw = _body("drawer", "articulated", [-0.15, -0.22, 0.06], [0.11, 0.08, 0.045], (0.15, 0.15))
        w4 = PhyselWorld(
            bodies=[copy.deepcopy(tbl), b1, b2, drw],
            interactions=[JointEdge("j0", ("table.table_p", "drawer.drawer_p"), "prismatic", np.array([1.0, 0, 0]),
                                    np.zeros(3), (0.0, 0.25), GaussianParam(2.0, 0.2), GaussianParam(2.0, 0.2))],
        )
        worlds.append((f"artstack_{i:02d}", "stacked_articulated", w4))

        # 5. Bidirectional cyclic Tarjan-SCC world
        ca = _body("ca", "rigid", [float(rng.uniform(-0.1, 0.0)), 0.0, 0.05], [0.055, 0.05, 0.05], (0.2, 0.2))
        cb = _body("cb", "rigid", [float(rng.uniform(0.12, 0.22)), 0.0, 0.052], [0.05, 0.045, 0.05], (0.2, 0.2))
        w5 = PhyselWorld(
            bodies=[ca, cb],
            interactions=[
                JointEdge("j_ab", ("ca.ca_p", "cb.cb_p"), "prismatic", np.array([1.0, 0, 0]), np.zeros(3), (0.0, 0.1), GaussianParam(1.0, 0.1), GaussianParam(1.0, 0.1)),
                JointEdge("j_ba", ("cb.cb_p", "ca.ca_p"), "prismatic", np.array([-1.0, 0, 0]), np.zeros(3), (0.0, 0.1), GaussianParam(1.0, 0.1), GaussianParam(1.0, 0.1)),
            ],
        )
        worlds.append((f"scc_{i:02d}", "cyclic_scc", w5))

    rows = []
    for wid, fam, w in worlds:
        ref_c = canonicalize_world(w, rename_bodies=True, rename_physels=True)
        ref_str = tok.encode_to_str(ref_c, canonicalize=False)
        orig_u = np.min(np.stack([b.sdf(probe_pts) for b in w.bodies], axis=0), axis=0)
        ref_u = np.min(np.stack([b.sdf(probe_pts) for b in ref_c.bodies], axis=0), axis=0)
        max_sdf_err = float(np.max(np.abs(orig_u - ref_u)))
        raw_strs, canon_strs = set(), set()
        raw_ok = canon_ok = topo_ok = 0
        t0 = time.perf_counter()
        for _ in range(n_trials):
            pert = _legal_perturb_world(w, rng)
            rs = tok.encode_to_str(pert, canonicalize=False)
            raw_strs.add(rs)
            if rs == ref_str:
                raw_ok += 1
            cw = canonicalize_world(pert, rename_bodies=True, rename_physels=True)
            cs = tok.encode_to_str(cw, canonicalize=False)
            canon_strs.add(cs)
            if cs == ref_str:
                canon_ok += 1
            # Strict edge-by-edge endpoint & joint attribute multiset equivalence check (P1-6)
            valid_refs = {f"{b.id}.{p.pid}" for b in cw.bodies for p in b.physels}
            edges_ok = all(e.pair[0] in valid_refs and e.pair[1] in valid_refs for e in cw.interactions)
            def _edge_sigs(world_obj: PhyselWorld):
                sigs = []
                for e in world_obj.interactions:
                    if isinstance(e, JointEdge):
                        sigs.append((
                            "joint", e.joint_type, e.pair[0], e.pair[1],
                            tuple(np.round(e.axis, 6).tolist()),
                            tuple(np.round(e.anchor, 6).tolist()),
                            (round(float(e.limits[0]), 6), round(float(e.limits[1]), 6)),
                            round(float(e.damping_belief.mean), 6),
                            round(float(e.damping_belief.std), 6),
                            round(float(e.static_friction_belief.mean), 6),
                            round(float(e.static_friction_belief.std), 6),
                        ))
                    else:
                        sigs.append((type(e).__name__, e.pair[0], e.pair[1]))
                return sorted(sigs)
            body_physel_ok = [len(b.physels) for b in cw.bodies] == [len(b.physels) for b in ref_c.bodies]
            edge_attr_eq = (_edge_sigs(cw) == _edge_sigs(ref_c))
            struct_ok = body_physel_ok and edges_ok and edge_attr_eq
            if struct_ok:
                topo_ok += 1
            for br, bc in zip(ref_c.bodies, cw.bodies):
                max_sdf_err = max(max_sdf_err, float(np.max(np.abs(br.sdf(probe_pts) - bc.sdf(probe_pts)))))
        ms = 1000.0 * (time.perf_counter() - t0) / n_trials
        rows.append({
            "world_id": wid,
            "family": fam,
            "n_trials": n_trials,
            "uncanon_unique": len(raw_strs),
            "canon_unique": len(canon_strs),
            "uncanon_match_pct": float(100.0 * raw_ok / n_trials),
            "canon_match_pct": float(100.0 * canon_ok / n_trials),
            "topology_integrity_pct": float(100.0 * topo_ok / n_trials),
            "max_sdf_err_m": float(max_sdf_err),
            "ms_per_world": float(ms),
        })

    n_perfect = sum(1 for r in rows if r["canon_match_pct"] == 100.0 and r["topology_integrity_pct"] == 100.0)
    res = {
        "benchmark": "bench5_v06_canonical_n100x20",
        "runtime_env": runtime_metadata(require_mujoco_410=False),
        "n_independent_worlds": len(rows),
        "trials_per_world": n_trials,
        "total_trials": len(rows) * n_trials,
        "aggregate": {
            "perfect_worlds_n": n_perfect,
            "perfect_worlds_pct": float(100.0 * n_perfect / len(rows)),
            "perfect_worlds_wilson95": list(wilson_ci95(n_perfect, len(rows))),
            "uncanon_mean_match_pct": float(np.mean([r["uncanon_match_pct"] for r in rows])),
            "canon_mean_match_pct": float(np.mean([r["canon_match_pct"] for r in rows])),
            "topology_integrity_pct": float(np.mean([r["topology_integrity_pct"] for r in rows])),
            "worst_sdf_invariance_err_m": float(max(r["max_sdf_err_m"] for r in rows)),
            "mean_ms_per_world": float(np.mean([r["ms_per_world"] for r in rows])),
        },
        "paired_bootstrap_ci95_world_unit": paired_bootstrap_ci(
            [r["canon_match_pct"] for r in rows],
            [r["uncanon_match_pct"] for r in rows],
            strata=[r["family"] for r in rows],
            seed=stable_seed("b5_ci"),
        ),
        "worlds": rows,
    }
    (out_dir / "bench5_v06_n100.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


# ==============================================================================
# BENCH 6-v2: N=200 Procedural Worlds + 40 Quaternion/Boundary Stress (Real MuJoCo 4.1.0)
# ==============================================================================

DEFAULT_QWEN_MODEL_PATH = "/media/hznu-303/sde/xfy/.cache/huggingface/hub/models--Qwen--Qwen3-VL-4B-Instruct/snapshots/ebb281ec70b05090aa6165b016eac8ec08e71b17"


def _batch_count_qwen_bpe(texts: list[str], bpe_python: str = "/home/xfy/conda/miniconda3/bin/python", require_bpe: bool = True) -> tuple[list[int], bool]:
    """Compute EXACT Qwen3-VL BPE token counts; refuses char/4 fallback when require_bpe=True."""
    import subprocess
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(DEFAULT_QWEN_MODEL_PATH, local_files_only=True)
        return [len(tok.encode(t, add_special_tokens=False)) for t in texts], True
    except Exception:
        pass
    if Path(bpe_python).exists():
        code = (
            "import json, sys; from transformers import AutoTokenizer; "
            f"tok = AutoTokenizer.from_pretrained({DEFAULT_QWEN_MODEL_PATH!r}, local_files_only=True); "
            "texts = json.load(sys.stdin); "
            "print(json.dumps([len(tok.encode(t, add_special_tokens=False)) for t in texts]))"
        )
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        res = subprocess.run([bpe_python, "-c", code], input=json.dumps(texts), text=True, capture_output=True, env=env, timeout=120)
        if res.returncode == 0 and res.stdout.strip():
            return json.loads(res.stdout.strip()), True
    if require_bpe:
        raise RuntimeError("Exact Qwen3-VL BPE tokenizer unavailable (refusing char/4 fallback in formal run)")
    return [max(1, round(len(t) / 4)) for t in texts], False


def _eval_codec_on_worlds(worlds: list[tuple[str, PhyselWorld]], codec_name: str, verifier: MuJoCoVerifier, ref_rollouts: dict, probe_pts: np.ndarray) -> dict:
    pos_e, size_e, sdf_e, quat_e = [], [], [], []
    g_e, g_xy_e, m_e, mu_e, k_e, y_e = [], [], [], [], [], []
    mj_rest, mj_drifts = [], []
    yaml_strs, out_strs = [], []
    clipped = 0
    per_world_rest = []
    per_world_records = []

    is_bit = codec_name.startswith("opaque_") and codec_name.endswith("bit")
    bits = int(codec_name.replace("opaque_", "").replace("bit", "")) if is_bit else None
    tok = PhyselTokenizer(n_bins=2 ** bits) if bits is not None else None

    for wid, w in worlds:
        yaml_str = w.to_physir("yaml")
        yaml_strs.append(yaml_str)

        if codec_name == "original_uncompressed":
            dec = copy.deepcopy(w)
            s_out = yaml_str
        elif bits is not None:
            ids = tok.encode(w, canonicalize=False)
            s_out = tok.encode_to_str(w, canonicalize=False)
            clipped += int(tok.last_encode_stats.get("clipped_count", 0))
            dec = tok.decode(ids, strict=True)
        else:
            s_out = encode_world_codec(w, codec_name, canonicalize=False)
            dec = decode_world_codec(s_out, codec_name)

        out_strs.append(s_out)

        gd = np.asarray(w.field.gravity_mps2, dtype=float) - np.asarray(dec.field.gravity_mps2, dtype=float)
        g_e.append(float(np.linalg.norm(gd)))
        g_xy_e.append(float(np.hypot(gd[0], gd[1])))
        w_pos, w_sdf, w_quat = [], [], []
        for b0, b1 in zip(w.bodies, dec.bodies):
            sd_v = float(np.sqrt(np.mean((b0.sdf(probe_pts) - b1.sdf(probe_pts)) ** 2)))
            sdf_e.append(sd_v)
            w_sdf.append(sd_v)
            for p0, p1 in zip(b0.physels, b1.physels):
                pe = float(np.linalg.norm(p0.pos - p1.pos))
                qe = _quat_angle_deg(p0.quat, p1.quat)
                pos_e.append(pe)
                w_pos.append(pe)
                size_e.append(float(np.linalg.norm(p0.size - p1.size)))
                quat_e.append(qe)
                w_quat.append(qe)
                if p0.sign > 0 and p0.belief.mass_kg.mean > 1e-4:
                    m_e.append(abs(p0.belief.mass_kg.mean - p1.belief.mass_kg.mean) / p0.belief.mass_kg.mean)
                    mu_e.append(abs(p0.belief.friction.mean - p1.belief.friction.mean) / p0.belief.friction.mean)
                    k_e.append(abs(p0.belief.stiffness_npm.mean - p1.belief.stiffness_npm.mean) / p0.belief.stiffness_npm.mean)
                    y_e.append(abs(p0.belief.yield_force_n.mean - p1.belief.yield_force_n.mean) / p0.belief.yield_force_n.mean)

        res = verifier.verify_rollout(dec, duration_s=0.30)
        ok_rest = bool(res["passed"] and res.get("rest_stable", True))
        mj_rest.append(ok_rest)
        per_world_rest.append(ok_rest)
        ref = ref_rollouts[wid]
        drifts = [
            float(np.linalg.norm(np.asarray(res["final_poses"][bid]["pos"]) - np.asarray(ref["final_poses"][bid]["pos"])))
            for bid in ref["final_poses"] if bid in res["final_poses"]
        ]
        drift_m = float(np.mean(drifts)) if drifts else 0.0
        if drifts:
            mj_drifts.append(drift_m)
        per_world_records.append({
            "world_id": wid,
            "pos_err_mm": round(1000.0 * float(np.mean(w_pos)), 4) if w_pos else 0.0,
            "max_quat_err_deg": round(float(np.max(w_quat)), 4) if w_quat else 0.0,
            "sdf_rmse_mm": round(1000.0 * float(np.mean(w_sdf)), 4) if w_sdf else 0.0,
            "mujoco_rest_stable": ok_rest,
            "mujoco_pose_drift_mm": round(1000.0 * drift_m, 4),
        })

    all_counts, bpe_used = _batch_count_qwen_bpe(yaml_strs + out_strs)
    yaml_bpe_toks = all_counts[:len(yaml_strs)]
    bpe_toks = all_counts[len(yaml_strs):]
    for rec_w, bt in zip(per_world_records, bpe_toks):
        rec_w["bpe_tokens"] = int(bt)

    n_ok = int(sum(mj_rest))
    return {
        "codec": codec_name,
        "n_worlds": len(worlds),
        "bpe_tokenizer_used": bool(bpe_used),
        "mean_bpe_tokens": float(np.mean(bpe_toks)),
        "mean_yaml_bpe_tokens": float(np.mean(yaml_bpe_toks)),
        "compression_vs_yaml_bpe_x": float(np.mean(yaml_bpe_toks) / max(np.mean(bpe_toks), 1e-9)),
        "pos_rmse_mm": float(1000.0 * np.sqrt(np.mean(np.square(pos_e)))),
        "size_rmse_mm": float(1000.0 * np.sqrt(np.mean(np.square(size_e)))),
        "sdf_rmse_mm": float(1000.0 * np.mean(sdf_e)),
        "quat_err_deg": float(np.mean(quat_e)),
        "mean_world_max_quat_err_deg": float(np.mean([r["max_quat_err_deg"] for r in per_world_records])) if per_world_records else 0.0,
        "max_quat_err_deg": float(np.max(quat_e)) if quat_e else 0.0,
        "gravity_lateral_xy_err_mps2": float(np.mean(g_xy_e)),
        "mass_rel_err_pct": float(100.0 * np.mean(m_e)),
        "friction_rel_err_pct": float(100.0 * np.mean(mu_e)),
        "stiffness_rel_err_pct": float(100.0 * np.mean(k_e)),
        "yield_rel_err_pct": float(100.0 * np.mean(y_e)),
        "clipped_values": int(clipped),
        "mujoco_rest_stable_n": n_ok,
        "mujoco_rest_stable_pct": float(100.0 * n_ok / len(worlds)),
        "mujoco_rest_stable_wilson95": list(wilson_ci95(n_ok, len(worlds))),
        "mujoco_pose_drift_mm": float(1000.0 * np.mean(mj_drifts)) if mj_drifts else 0.0,
        "per_world_records": per_world_records,
        "_per_world_rest": per_world_rest,
    }


def run_bench6_v06(out_dir: Path, n_main: int = 200, n_stress: int = 40) -> dict:
    env = runtime_metadata(require_mujoco_410=True)
    verifier = MuJoCoVerifier()
    rng = np.random.default_rng(60600)
    probe_pts = rng.uniform(-0.35, 0.35, size=(160, 3))

    # 1. 200 stratified main worlds (guaranteed MuJoCo-stable raw GT!)
    main_worlds: list[tuple[str, PhyselWorld]] = []
    attempts = 0
    while len(main_worlds) < n_main and attempts < n_main * 5:
        attempts += 1
        arch = ARCHETYPES[len(main_worlds) % len(ARCHETYPES)]
        w, _ = sample_procedural_world(rng, arch, split="train")
        cw = canonicalize_world(w, rename_bodies=True, rename_physels=True)
        ref = verifier.verify_rollout(cw, duration_s=0.30)
        if ref["passed"] and ref.get("rest_stable", True):
            main_worlds.append((f"m_{len(main_worlds):03d}_{arch}", cw))

    # 2. 40 Full-3D & Boundary Quaternion Stress Worlds (8 distinct SO(3) boundary classes x 5 = 40, closes P1-6!)
    stress_worlds: list[tuple[str, PhyselWorld]] = []
    stress_specs = [
        ("exact_180_z", np.array([0.0, 0.0, 0.0, 1.0]), False),                              # exact 180 deg Z (qz=1)
        ("near_180_z_179p9", _quat_from_axis_angle([0, 0, 1], 179.9), False),                # 179.9 deg Z boundary
        ("four_way_tie_half", np.array([0.5, 0.5, 0.5, 0.5]), True),                         # exact 4-way equal tie
        ("neg_w_two_way_tie", quat_normalize([-0.70710678, 0.0, 0.0, 0.70710678]), False),   # negative-w 90 deg Z tie
        ("qx_dominant_3d", _quat_from_axis_angle([1.0, 0.15, -0.10], 172.0), True),          # qx-dominant 3D boundary
        ("qy_dominant_3d", _quat_from_axis_angle([0.10, 1.0, 0.20], 168.0), True),           # qy-dominant 3D boundary
        ("oblique_3d_neg_w", -_quat_from_axis_angle([1.0, -2.0, 1.5], 117.3), True),         # oblique 3D w/ negative w
        ("oblique_3d_tie", _quat_from_axis_angle([0.3, -0.7, 0.65], -89.9), True),           # oblique 3D near 90-deg tie
    ]
    s_att = 0
    while len(stress_worlds) < n_stress and s_att < n_stress * 6:
        s_att += 1
        w, _ = sample_procedural_world(rng, "single_box", split="train")
        cw = canonicalize_world(w, rename_bodies=True, rename_physels=True)
        q_name, q_inj, is_3d_tilt = stress_specs[len(stress_worlds) % len(stress_specs)]
        for b in cw.bodies:
            if b.regime != "fixed":
                p0 = b.physels[0]
                p0.quat = q_inj.copy()
                if is_3d_tilt:
                    # Use isotropic spherical geometry (eps=1,1) for arbitrary 3D tilts so MuJoCo rests stably while preserving full 3D SO(3) quat!
                    r_sph = float(np.mean(p0.size))
                    p0.size = np.array([r_sph, r_sph, r_sph], dtype=float)
                    p0.eps = np.array([1.0, 1.0], dtype=float)
                    p0.pos[2] = r_sph + 0.001
                break
        ref = verifier.verify_rollout(cw, duration_s=0.30)
        if ref["passed"] and ref.get("rest_stable", True):
            stress_worlds.append((f"s_{len(stress_worlds):02d}_{q_name}", cw))

    ref_main = {wid: verifier.verify_rollout(w, duration_s=0.30) for wid, w in main_worlds}
    ref_stress = {wid: verifier.verify_rollout(w, duration_s=0.30) for wid, w in stress_worlds}

    codecs = ("original_uncompressed", "opaque_6bit", "opaque_8bit", "opaque_10bit", "opaque_12bit", "full_decimal", "compact_json")
    main_rows = [_eval_codec_on_worlds(main_worlds, c, verifier, ref_main, probe_pts) for c in codecs]
    stress_rows = [_eval_codec_on_worlds(stress_worlds, c, verifier, ref_stress, probe_pts) for c in codecs]

    by_c = {r["codec"]: r for r in main_rows}
    cis = {
        "full_decimal_minus_opaque8_rest_pp": paired_bootstrap_ci(
            [100.0 * x for x in by_c["full_decimal"]["_per_world_rest"]],
            [100.0 * x for x in by_c["opaque_8bit"]["_per_world_rest"]],
            seed=stable_seed("b6_ci1"),
        ),
        "full_decimal_minus_opaque10_rest_pp": paired_bootstrap_ci(
            [100.0 * x for x in by_c["full_decimal"]["_per_world_rest"]],
            [100.0 * x for x in by_c["opaque_10bit"]["_per_world_rest"]],
            seed=stable_seed("b6_ci2"),
        ),
    }
    for r in main_rows + stress_rows:
        r.pop("_per_world_rest", None)

    res = {
        "benchmark": "bench6_v06_tokenizer_n200_plus_stress40",
        "runtime_env": env,
        "main_sampling_stats": {"accepted": len(main_worlds), "attempts": attempts},
        "stress_sampling_stats": {"accepted": len(stress_worlds), "attempts": s_att},
        "main_n200": main_rows,
        "quaternion_boundary_stress_n40": stress_rows,
        "paired_bootstrap_ci95_main": cis,
    }
    (out_dir / "bench6_v06_n200.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="results_v06_core")
    parser.add_argument("--only-bench6", action="store_true")
    args = parser.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if not args.only_bench6:
        t0 = time.perf_counter()
        print("[1/4] Running Bench 2-v2 (N=100)...")
        b2 = run_bench2_v06(out)
        print(f"  Bench 2-v2 done in {time.perf_counter()-t0:.1f}s | Physel-3D twin MAE red={b2['aggregate']['Physel-3D (Full: CBF + Hierarchical SWAP)']['twin_mae_reduction_pct']:.2f}%, fragile crush={b2['aggregate']['Physel-3D (Full: CBF + Hierarchical SWAP)']['fragile_crush_rate_pct']:.1f}%, SWAP F1={b2['aggregate']['Physel-3D (Full: CBF + Hierarchical SWAP)']['swap_detection_f1']:.3f}")

        t1 = time.perf_counter()
        print("[2/4] Running Bench 3-v2 (N=100, MuJoCo 4.1.0)...")
        b3 = run_bench3_v06(out)
        print(f"  Bench 3-v2 done in {time.perf_counter()-t1:.1f}s | Physel-3D={b3['aggregate']['Dimensionless-Physel3D (Ours)']['overall_success_pct']:.1f}%, Earth={b3['aggregate']['Earth-Hardcoded (w/o PhysicsField)']['overall_success_pct']:.1f}%, parity_diff={b3['independent_path_parity_check']['max_force_diff_n']:.2e}N")

        t2 = time.perf_counter()
        print("[3/4] Running Bench 5-v2 (N=100 x 20 = 2,000 trials)...")
        b5 = run_bench5_v06(out)
        print(f"  Bench 5-v2 done in {time.perf_counter()-t2:.1f}s | perfect={b5['aggregate']['perfect_worlds_n']}/100, worst_sdf={b5['aggregate']['worst_sdf_invariance_err_m']:.2e}m")

    t3 = time.perf_counter()
    print("[4/4] Running Bench 6-v2 (N=200 + 40 stress, MuJoCo 4.1.0, REAL Qwen3-VL BPE)...")
    b6 = run_bench6_v06(out)
    print(f"  Bench 6-v2 done in {time.perf_counter()-t3:.1f}s | bpe_used={b6['main_n200'][0]['bpe_tokenizer_used']} | codecs={[(r['codec'], round(r['mujoco_rest_stable_pct'],1), round(r['mean_bpe_tokens'],1)) for r in b6['main_n200']]} | stress_quat_deg={[(r['codec'], round(r['quat_err_deg'],3)) for r in b6['quaternion_boundary_stress_n40']]}")


if __name__ == "__main__":
    main()
