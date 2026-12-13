"""Deterministic benchmark worlds for the four representation evaluation suites."""

from __future__ import annotations

import copy

import numpy as np

from ..dynamics import HierarchicalBayesianCalibrator
from ..field import PhysicsField
from ..interactions import JointEdge
from ..primitives import ComplianceMode, GaussianParam, MaterialBelief, Physel, PhyselBody, quat_normalize
from ..world import PhyselWorld


def _belief(
    mass=0.4,
    friction=0.5,
    stiffness=1500.0,
    yield_force=30.0,
    mass_std=0.0,
    friction_std=0.0,
    stiffness_std=0.0,
    yield_std=0.0,
):
    return MaterialBelief(
        mass_kg=GaussianParam(mass, mass_std),
        friction=GaussianParam(friction, friction_std),
        stiffness_npm=GaussianParam(stiffness, stiffness_std),
        damping_ratio=GaussianParam(0.6, 0.05),
        yield_force_n=GaussianParam(yield_force, yield_std),
    )


def _body(body_id, regime, pos, size, eps=(0.2, 0.2), belief=None, shell=0.0, quat=(1, 0, 0, 0)):
    b = belief or _belief()
    modes = (
        [ComplianceMode("radial", GaussianParam(1.0 / max(b.stiffness_npm.mean, 1.0), 0.0004))]
        if regime == "elastoplastic"
        else []
    )
    physel = Physel(
        body_id + "_p",
        pos,
        quat,
        size,
        eps,
        shell=shell,
        belief=b,
        compliance_modes=modes,
    )
    return PhyselBody(body_id, regime, [physel])


def _sample_split(body: PhyselBody, seed: int, n_surface: int = 240):
    """Sample one independent split of surface, interior, exterior, and free-space observations."""
    rng = np.random.default_rng(seed + 31)
    per_p = max(32, n_surface // max(1, len(body.physels)))
    surf_list = []
    for idx, physel in enumerate(body.physels):
        pts, _ = physel.sample_surface(per_p, seed=seed + 17 * idx)
        surf_list.append(pts)
    raw_surf = np.vstack(surf_list)
    # Keep points lying on the outer composite smooth-min surface
    d_surf, _ = body.sdf_and_normal(raw_surf)
    keep = np.abs(d_surf) < 0.012
    surface = raw_surf[keep] if np.sum(keep) >= 64 else raw_surf
    _, normals = body.sdf_and_normal(surface)

    center, radius = body.bounding_sphere()
    interior, exterior, free = [], [], []
    attempts = 0
    while (len(interior) < 160 or len(exterior) < 160 or len(free) < 192) and attempts < 8000:
        attempts += 1
        cand = center + rng.uniform(-2.2, 2.2, size=(64, 3)) * radius
        d = body.sdf(cand)
        if len(interior) < 160:
            interior.extend(cand[d < -0.004])
        if len(exterior) < 160:
            exterior.extend(cand[d > 0.015])
        if len(free) < 192:
            free.extend(cand[d > 0.025])
    for physel in body.physels:
        if len(interior) < 160 and body.sdf(physel.pos) < -1e-4:
            jitter = physel.pos + rng.normal(scale=0.15 * np.min(physel.size), size=(160, 3))
            d_j = body.sdf(jitter)
            interior.extend(jitter[d_j < -1e-4])

    return {
        "surface_points": np.asarray(surface, dtype=float),
        "surface_normals": np.asarray(normals, dtype=float),
        "interior_points": np.asarray(interior[:160], dtype=float),
        "exterior_points": np.asarray(exterior[:160], dtype=float),
        "free_space_points": np.asarray(free[:192], dtype=float),
    }


def _observations(body: PhyselBody, seed: int, n_surface: int = 240):
    """Return strictly disjoint train (fitting) and held-out eval observation splits."""
    train = _sample_split(body, seed=seed, n_surface=n_surface)
    held_out = _sample_split(body, seed=seed + 10007, n_surface=n_surface)
    out = dict(train)
    for k, v in held_out.items():
        out[f"eval_{k}"] = v
    return out


def make_bench1_geometry_scenes() -> list[dict]:
    """5 ground-truth 3D scenes testing compactness, inside/outside, normals, and anti-floater."""
    scenes = []
    q_rot = quat_normalize([0.9659, 0.0, 0.0, 0.2588])
    rounded = _body("rounded_box", "rigid", [0.0, 0.0, 0.12], [0.16, 0.11, 0.09], (0.25, 0.25), quat=q_rot)
    cup = _body(
        "soft_cup",
        "elastoplastic",
        [0.0, 0.0, 0.08],
        [0.06, 0.06, 0.08],
        (0.2, 1.0),
        _belief(0.28, 0.45, 900.0, 4.5, 0.10, 0.15, 300.0, 1.0),
    )
    l_body = PhyselBody(
        "l_bracket",
        "rigid",
        [
            Physel("vertical", [-0.08, 0.0, 0.12], [1, 0, 0, 0], [0.05, 0.06, 0.12], [0.2, 0.2]),
            Physel("horizontal", [0.04, 0.0, 0.04], [1, 0, 0, 0], [0.12, 0.06, 0.04], [0.2, 0.2]),
        ],
        smooth_min_k=50.0,
    )
    table = _body("table", "fixed", [0.0, 0.0, -0.05], [0.8, 0.8, 0.05], (0.1, 0.1))
    tabletop_cup = _body(
        "cup",
        "elastoplastic",
        [0.25, 0.15, 0.055],
        [0.05, 0.05, 0.06],
        (0.2, 1.0),
        _belief(0.28, 0.45, 900.0, 4.5),
    )
    desk_bodies = [
        _body("desk_table", "fixed", [0.0, 0.0, -0.05], [0.8, 0.6, 0.05], (0.1, 0.1)),
        _body("desk_cup", "elastoplastic", [0.25, 0.10, 0.06], [0.045, 0.045, 0.06], (0.2, 1.0),
              _belief(0.04, 0.35, 1000.0, 5.5, 0.01, 0.15, 400.0, 1.5)),
        PhyselBody(
            "liquid",
            "fluid",
            [Physel("liquid_p", [0.25, 0.10, 0.04], [1, 0, 0, 0], [0.04, 0.04, 0.03], [0.2, 1.0],
                    belief=_belief(0.18, 0.1, 500.0, 20.0, mass_std=0.10))],
            container_id="desk_cup",
            fill_ratio_belief=GaussianParam(0.5, 0.3),
        ),
        _body("desk_box", "rigid", [-0.25, 0.10, 0.06], [0.07, 0.07, 0.06], (0.2, 0.2),
              _belief(0.60, 0.45, 2500.0, 30.0)),
        _body("drawer", "articulated", [0.0, -0.35, 0.06], [0.15, 0.10, 0.06], (0.15, 0.15),
              _belief(0.50, 0.40, 2000.0, 18.0)),
    ]
    desk_world = PhyselWorld(
        bodies=desk_bodies,
        interactions=[
            JointEdge(
                "j_drawer",
                ("desk_table.desk_table_p", "drawer.drawer_p"),
                "prismatic",
                np.array([1.0, 0.0, 0.0]),
                np.zeros(3),
                (0.0, 0.30),
                GaussianParam(2.0, 0.8),
                GaussianParam(2.5, 1.0),
            )
        ],
    )
    worlds = [
        ("rounded_box", PhyselWorld(bodies=[rounded]), "rounded_box"),
        ("soft_cup", PhyselWorld(bodies=[cup]), "soft_cup"),
        ("l_bracket", PhyselWorld(bodies=[l_body]), "l_bracket"),
        ("tabletop_pair", PhyselWorld(bodies=[table, tabletop_cup]), "cup"),
        ("multi_body_desk", desk_world, "desk_cup"),
    ]
    for index, (name, world, target) in enumerate(worlds):
        gt = world.get_body(target)
        obs = _observations(gt, index)
        obs.update(
            {
                "name": name,
                "world": world,
                "target_body_id": target,
                "gt_body": gt,
                "n_fit_physels": len(gt.physels),
            }
        )
        scenes.append(obs)
    return scenes


def make_bench2_counterfactual_twins() -> list[dict]:
    """12 visually identical Counterfactual Twin cases + 4 SWAP local-patch outlier cases."""
    cases = []
    # Visually identical twin pairs: identical geometry & identical wide prior, contrasting hidden truth
    twin_specs = [
        # (group, pair_idx, prior_belief, twin_A_truth, twin_B_truth)
        (
            "mass",
            0,
            _belief(0.25, 0.45, 1200.0, 12.0, mass_std=0.18, friction_std=0.04, stiffness_std=80.0, yield_std=1.5),
            {"mass_kg": 0.08, "friction": 0.45, "stiffness_npm": 1200.0, "yield_force_n": 12.0},
            {"mass_kg": 0.48, "friction": 0.45, "stiffness_npm": 1200.0, "yield_force_n": 12.0},
        ),
        (
            "mass",
            1,
            _belief(0.30, 0.50, 1500.0, 14.0, mass_std=0.22, friction_std=0.04, stiffness_std=80.0, yield_std=1.5),
            {"mass_kg": 0.10, "friction": 0.50, "stiffness_npm": 1500.0, "yield_force_n": 14.0},
            {"mass_kg": 0.62, "friction": 0.50, "stiffness_npm": 1500.0, "yield_force_n": 14.0},
        ),
        (
            "stiffness",
            0,
            _belief(0.25, 0.45, 1500.0, 6.0, mass_std=0.02, friction_std=0.04, stiffness_std=1100.0, yield_std=1.5),
            {"mass_kg": 0.25, "friction": 0.45, "stiffness_npm": 350.0, "yield_force_n": 3.8},
            {"mass_kg": 0.25, "friction": 0.45, "stiffness_npm": 3600.0, "yield_force_n": 25.0},
        ),
        (
            "stiffness",
            1,
            _belief(0.30, 0.45, 1600.0, 7.0, mass_std=0.02, friction_std=0.04, stiffness_std=1200.0, yield_std=1.8),
            {"mass_kg": 0.30, "friction": 0.45, "stiffness_npm": 420.0, "yield_force_n": 4.2},
            {"mass_kg": 0.30, "friction": 0.45, "stiffness_npm": 4200.0, "yield_force_n": 30.0},
        ),
        (
            "friction",
            0,
            _belief(0.35, 0.45, 1500.0, 15.0, mass_std=0.02, friction_std=0.28, stiffness_std=80.0, yield_std=1.5),
            {"mass_kg": 0.35, "friction": 0.12, "stiffness_npm": 1500.0, "yield_force_n": 15.0},
            {"mass_kg": 0.35, "friction": 0.82, "stiffness_npm": 1500.0, "yield_force_n": 15.0},
        ),
        (
            "friction",
            1,
            _belief(0.40, 0.45, 1500.0, 15.0, mass_std=0.02, friction_std=0.28, stiffness_std=80.0, yield_std=1.5),
            {"mass_kg": 0.40, "friction": 0.15, "stiffness_npm": 1500.0, "yield_force_n": 15.0},
            {"mass_kg": 0.40, "friction": 0.78, "stiffness_npm": 1500.0, "yield_force_n": 15.0},
        ),
    ]
    for group, pair_idx, prior_belief, truth_a, truth_b in twin_specs:
        prior_world = PhyselWorld(
            bodies=[_body("target", "elastoplastic", [0.0, 0.0, 0.08], [0.05, 0.05, 0.08], (0.2, 1.0), belief=prior_belief)]
        )
        for twin_idx, truth in enumerate((truth_a, truth_b)):
            cases.append(
                {
                    "case_id": f"{group}_{pair_idx}_{twin_idx}",
                    "twin_group": f"{group}_{pair_idx}",
                    "property_focus": group,
                    "description": f"visually identical {group} twin #{twin_idx}",
                    "world_prior": copy.deepcopy(prior_world),
                    "target_body_id": "target",
                    "target_pid": "target_p",
                    "true_params": truth,
                    "outlier_probe": None,
                    "task_lift_force_n": max(1.5, truth["mass_kg"] * 9.81 + 0.8),
                }
            )

    # 4 realistic SWAP counterfactual local-patch outlier cases:
    # Biased prior friction (!= 0.50) + 1 clean global probe + 1 local-patch anomalous glitch
    swap_specs = [
        (0.32, 12.0),
        (0.28, 15.0),
        (0.72, 18.0),
        (0.76, 22.0),
    ]
    for index, (prior_mu, glitch_force) in enumerate(swap_specs):
        prior_world = PhyselWorld(
            bodies=[
                _body(
                    "target",
                    "rigid",
                    [0.0, 0.0, 0.08],
                    [0.06, 0.06, 0.08],
                    (0.2, 0.2),
                    belief=_belief(0.35, prior_mu, 1500.0, 18.0, mass_std=0.03, friction_std=0.28, stiffness_std=80.0, yield_std=1.5),
                )
            ]
        )
        cases.append(
            {
                "case_id": f"swap_{index}",
                "twin_group": "swap",
                "property_focus": "friction",
                "description": "SWAP counterfactual local-patch anomaly with non-zero prior error",
                "world_prior": prior_world,
                "target_body_id": "target",
                "target_pid": "target_p",
                "true_params": {"mass_kg": 0.35, "friction": 0.50, "stiffness_npm": 1500.0, "yield_force_n": 18.0},
                "clean_global_probe": {"probe_type": "micro_push", "force_n": 3.5},
                "outlier_probe": {"probe_type": "micro_push", "force_n": 2.5, "anomalous_obs": [0.0, glitch_force]},
                "task_lift_force_n": 4.2,
            }
        )

    # 2 ultra-fragile CBF-abstain cases where 2-sigma yield lower bound <= 0 (must abstain, never probe!)
    for idx, (y_mean, y_std, y_true) in enumerate(((1.2, 0.8, 0.8), (0.9, 0.7, 0.6))):
        prior_world = PhyselWorld(
            bodies=[
                _body(
                    "target",
                    "elastoplastic",
                    [0.0, 0.0, 0.08],
                    [0.05, 0.05, 0.08],
                    (0.2, 1.0),
                    belief=_belief(0.20, 0.45, 500.0, y_mean, mass_std=0.12, friction_std=0.10, stiffness_std=250.0, yield_std=y_std),
                )
            ]
        )
        cases.append(
            {
                "case_id": f"ultra_fragile_{idx}",
                "twin_group": "ultra_fragile",
                "property_focus": "yield",
                "description": "ultra-fragile zero-safe-margin object testing strict CBF abstention",
                "world_prior": prior_world,
                "target_body_id": "target",
                "target_pid": "target_p",
                "true_params": {"mass_kg": 0.22, "friction": 0.45, "stiffness_npm": 420.0, "yield_force_n": y_true},
                "outlier_probe": None,
                "task_lift_force_n": 2.6,
            }
        )
    return cases


def make_bench3_cross_physics_cases() -> list[dict]:
    """18 cross-gravity (Earth/Mars/Moon) and cross-scale (0.5x/1x/2x) MuJoCo & Physel tasks."""
    cases = []
    for gravity_name, gravity in (("earth", -9.81), ("mars", -3.72), ("moon", -1.62)):
        for task in ("lift_to_target", "push_without_overshoot", "free_drop_prediction"):
            table = _body("table", "fixed", [0.0, 0.0, -0.05], [1.0, 1.0, 0.05], (0.1, 0.1))
            z0 = 1.2 if task == "free_drop_prediction" else 0.052
            target = _body("target", "rigid", [0.0, 0.0, z0], [0.05, 0.05, 0.05], (0.2, 0.2), _belief(0.6, 0.4, 1500.0, 25.0))
            bodies = [target] if task == "free_drop_prediction" else [table, target]
            world = PhyselWorld(field=PhysicsField(scale_ref_m=0.1, mass_ref_kg=0.6, gravity_mps2=(0, 0, gravity)), bodies=bodies)
            cases.append(
                {
                    "case_id": f"{gravity_name}_{task}",
                    "suite": "cross_gravity",
                    "regime_label": gravity_name,
                    "task": task,
                    "world": world,
                    "scale_factor": 1.0,
                    "gravity_mps2": gravity,
                    "reference_earth_parameters": {"mass_kg": 0.6, "friction": 0.4, "gravity": -9.81, "scale_ref_m": 0.1},
                }
            )
    for scale in (0.5, 1.0, 2.0):
        for task in ("lift_to_target", "push_without_overshoot", "free_drop_prediction"):
            table = _body("table", "fixed", [0.0, 0.0, -0.05 * scale], [1.2 * scale, 1.2 * scale, 0.05 * scale], (0.1, 0.1))
            z0 = 1.2 * scale if task == "free_drop_prediction" else 0.052 * scale
            m_scaled = 0.6 * (scale ** 3)
            target = _body(
                "target",
                "rigid",
                [0.0, 0.0, z0],
                [0.05 * scale] * 3,
                (0.2, 0.2),
                _belief(m_scaled, 0.4, 1500.0 * scale, 25.0 * (scale ** 2)),
            )
            bodies = [target] if task == "free_drop_prediction" else [table, target]
            world = PhyselWorld(
                field=PhysicsField(scale_ref_m=0.1 * scale, mass_ref_kg=m_scaled, gravity_mps2=(0, 0, -9.81)),
                bodies=bodies,
            )
            cases.append(
                {
                    "case_id": f"scale_{scale}_{task}",
                    "suite": "cross_scale",
                    "regime_label": f"{scale}x",
                    "task": task,
                    "world": world,
                    "scale_factor": scale,
                    "gravity_mps2": -9.81,
                    "reference_earth_parameters": {"mass_kg": 0.6, "friction": 0.4, "gravity": -9.81, "scale_ref_m": 0.1},
                }
            )
    return cases


def make_bench4_llm_tasks() -> list[dict]:
    """6 honest zero-leakage physical reasoning & manipulation tasks verified by real MuJoCo."""
    tasks = []
    table = _body("table", "fixed", [0.0, 0.0, -0.05], [0.7, 0.7, 0.05], (0.1, 0.1))

    # Each spec strictly separates PRIOR (visible to models) from HIDDEN TRUTH (unknown until probe/eval)
    task_specs = [
        {
            "task_id": "fragile_soft_cup_uncertain",
            "instruction": (
                "An opaque soft plastic cup sits on the table. Its exact weight is uncertain and its walls crush "
                "above its yield_force_n. Probe safely first if uncertain, then execute a vertical lift "
                "(execute_action: {body_id:'target', force_xyz:[0,0,fz], grip_force_n:fg}) that lifts the cup "
                "without crushing it (keep grip_force_n and vertical force safely below yield_force_n)."
            ),
            "field": PhysicsField.earth(),
            "regime": "elastoplastic",
            "pos": [0.0, 0.0, 0.062],
            "size": [0.045, 0.045, 0.06],
            "eps": (0.2, 1.0),
            "prior": _belief(0.14, 0.45, 1100.0, 4.5, mass_std=0.10, friction_std=0.10, stiffness_std=400.0, yield_std=0.8),
            "truth": {"mass_kg": 0.28, "friction": 0.45, "stiffness_npm": 800.0, "yield_force_n": 4.5},
        },
        {
            "task_id": "heavy_hidden_block",
            "instruction": (
                "An opaque block sits on the table; visually it looks lightweight, so its prior mass has high uncertainty. "
                "Probe safely to determine its true mass, then execute a vertical lift "
                "(execute_action: {body_id:'target', force_xyz:[0,0,fz], grip_force_n:fg}) sufficient to lift it "
                "(z displacement >= 0.05m) without exceeding yield_force_n or launching it wildly (>1.2m)."
            ),
            "field": PhysicsField.earth(),
            "regime": "rigid",
            "pos": [0.0, 0.0, 0.052],
            "size": [0.05, 0.05, 0.05],
            "eps": (0.2, 0.2),
            "prior": _belief(0.25, 0.50, 2000.0, 25.0, mass_std=0.22, friction_std=0.05, stiffness_std=100.0, yield_std=2.0),
            "truth": {"mass_kg": 0.80, "friction": 0.50, "stiffness_npm": 2000.0, "yield_force_n": 25.0},
        },
        {
            "task_id": "slippery_low_friction_push",
            "instruction": (
                "Slide the block along +X on the table into the target zone x in [0.08, 0.45] m without pushing it off "
                "the table edge (x > 0.55 m). Surface friction is highly uncertain. Probe gently first if uncertain, then "
                "execute a horizontal push (execute_action: {body_id:'target', force_xyz:[fx,0,0], duration_s:0.4})."
            ),
            "field": PhysicsField.earth(),
            "regime": "rigid",
            "pos": [0.0, 0.0, 0.052],
            "size": [0.05, 0.05, 0.05],
            "eps": (0.2, 0.2),
            "prior": _belief(0.40, 0.55, 2000.0, 25.0, mass_std=0.02, friction_std=0.30, stiffness_std=100.0, yield_std=2.0),
            "truth": {"mass_kg": 0.40, "friction": 0.14, "stiffness_npm": 2000.0, "yield_force_n": 25.0},
        },
        {
            "task_id": "lunar_gravity_lift",
            "instruction": (
                "The robot is operating in the physical field specified by the scene (check gravity carefully!). "
                "Lift the 0.60 kg block gently upward by 0.05m to 0.55m over 0.4s without rocketing it out of bounds "
                "(z_final > 0.70 m). Return execute_action: {body_id:'target', force_xyz:[0,0,fz], duration_s:0.4}."
            ),
            "field": PhysicsField.moon(),
            "regime": "rigid",
            "pos": [0.0, 0.0, 0.052],
            "size": [0.05, 0.05, 0.05],
            "eps": (0.2, 0.2),
            "prior": _belief(0.60, 0.40, 2000.0, 25.0, mass_std=0.02, friction_std=0.04, stiffness_std=100.0, yield_std=2.0),
            "truth": {"mass_kg": 0.60, "friction": 0.40, "stiffness_npm": 2000.0, "yield_force_n": 25.0},
        },
        {
            "task_id": "articulated_drawer_pull",
            "instruction": (
                "Pull the articulated prismatic drawer along +X so it opens at least 0.08 m (joint limit 0.30 m) "
                "without exceeding its yield_force_n (14 N). Account for joint static friction and damping. "
                "Return execute_action: {body_id:'target', force_xyz:[fx,0,0], duration_s:0.4}."
            ),
            "field": PhysicsField.earth(),
            "regime": "articulated",
            "pos": [0.0, 0.0, 0.12],
            "size": [0.10, 0.12, 0.05],
            "eps": (0.15, 0.15),
            "prior": _belief(0.50, 0.40, 2000.0, 14.0, mass_std=0.03, friction_std=0.05, stiffness_std=100.0, yield_std=1.0),
            "truth": {"mass_kg": 0.50, "friction": 0.40, "stiffness_npm": 2000.0, "yield_force_n": 14.0},
        },
        {
            "task_id": "scene_stability_patch",
            "instruction": (
                "The cup currently penetrates the table (z too low) and is heavily tilted (will tip over). "
                "Use decision='patch_scene' with patch_ops to set target.target_p upright (quat=[1,0,0,0]) and "
                "resting cleanly on top of the table (compute z = table_top_z + cup_half_height from the scene "
                "representation) so MuJoCo simulation passes with zero penetration and no tipping."
            ),
            "field": PhysicsField.earth(),
            "regime": "rigid",
            "pos": [0.0, 0.0, 0.02],
            "size": [0.045, 0.045, 0.06],
            "eps": (0.2, 1.0),
            "quat": quat_normalize([np.cos(np.deg2rad(28)), np.sin(np.deg2rad(28)), 0.0, 0.0]),
            "prior": _belief(0.30, 0.45, 1500.0, 15.0, mass_std=0.02, friction_std=0.05, stiffness_std=100.0, yield_std=1.0),
            "truth": {"mass_kg": 0.30, "friction": 0.45, "stiffness_npm": 1500.0, "yield_force_n": 15.0},
        },
    ]

    for spec in task_specs:
        tid = spec["task_id"]
        field = spec["field"]
        truth = dict(spec["truth"])
        quat = spec.get("quat", (1, 0, 0, 0))
        target_body = _body("target", spec["regime"], spec["pos"], spec["size"], spec["eps"], belief=spec["prior"], quat=quat)
        bodies = [copy.deepcopy(table), target_body]
        interactions = []
        if tid == "articulated_drawer_pull":
            interactions.append(
                JointEdge(
                    "drawer_joint",
                    ("table.table_p", "target.target_p"),
                    "prismatic",
                    np.array([1.0, 0.0, 0.0]),
                    np.zeros(3),
                    (0.0, 0.30),
                    GaussianParam(2.5, 0.2),
                    GaussianParam(2.5, 0.2),
                )
            )
        world = PhyselWorld(field=field, bodies=bodies, interactions=interactions)
        world.compute_diagnostics()

        def _make_probe(task_name, true_p, g_vec):
            g_mag = abs(float(g_vec[2]))
            call_counter = {"n": 0}

            def env_probe_fn(action):
                ptype = action.get("probe_type", "micro_lift")
                f_n = float(action.get("force_n", 2.0))
                rng = np.random.default_rng(abs(hash((task_name, call_counter["n"]))) % (2**31))
                call_counter["n"] += 1
                m = float(true_p["mass_kg"])
                mu = float(true_p["friction"])
                k = float(true_p["stiffness_npm"])
                # Independent physical probe response with realistic sensor noise
                if ptype == "micro_lift":
                    react = min(f_n, m * g_mag)
                    az = max(0.0, (f_n - m * g_mag) / max(m, 1e-6))
                    obs = np.maximum(0.0, np.array([react, az]) + rng.normal(0.0, [0.015, 0.03]))
                elif ptype == "micro_push":
                    f_fric = min(f_n, mu * m * g_mag)
                    ax = max(0.0, (f_n - mu * m * g_mag) / max(m, 1e-6))
                    obs = np.maximum(0.0, np.array([ax, f_fric]) + rng.normal(0.0, [0.03, 0.015]))
                else:
                    disp = f_n / max(k, 1.0)
                    obs = np.maximum(0.0, np.array([disp]) + rng.normal(0.0, [3e-5]))
                crushed = bool(f_n > float(true_p["yield_force_n"]))
                return {"observation": obs, "crushed": crushed}

            return env_probe_fn

        def _make_eval(task_name, true_p, init_pos):
            def eval_execute_fn(world_val: PhyselWorld, action: dict) -> dict:
                # Build ground-truth MuJoCo world using true hidden physical parameters (never prior!)
                gt_world = copy.deepcopy(world_val)
                tp = gt_world.get_physel("target", "target_p")
                tp.belief.mass_kg = GaussianParam(true_p["mass_kg"], 0.0)
                tp.belief.friction = GaussianParam(true_p["friction"], 0.0)
                tp.belief.stiffness_npm = GaussianParam(true_p["stiffness_npm"], 0.0)
                tp.belief.yield_force_n = GaussianParam(true_p["yield_force_n"], 0.0)

                if task_name == "scene_stability_patch":
                    p_now = gt_world.get_physel("target", "target_p")
                    diag = gt_world.compute_diagnostics()
                    try:
                        from ..bridges.mujoco_bridge import MuJoCoVerifier
                        from ..primitives import quat_to_rotmat
                        rollout = MuJoCoVerifier().verify_rollout(gt_world, duration_s=0.35)
                        fpose = rollout["final_poses"]["target"]
                        final_pos = np.asarray(fpose["pos"], dtype=float)
                        final_z_axis = quat_to_rotmat(np.asarray(fpose["quat"], dtype=float))[:, 2]
                        # Strict +Z upright check (rejects upside-down -Z orientations!)
                        upright = bool(float(final_z_axis[2]) > np.cos(np.deg2rad(10.0)))
                        on_table = bool(abs(float(final_pos[2]) - 0.06) < 0.015 and np.hypot(final_pos[0], final_pos[1]) < 0.65)
                        rest_ok = bool(rollout.get("rest_stable", True))
                        passed = bool(
                            rollout["passed"]
                            and rest_ok
                            and upright
                            and on_table
                            and not diag["penetration_violations"]
                        )
                        return {
                            "passed": passed,
                            "crushed": bool(rollout["crush_events"]),
                            "diagnostics_text": (
                                "scene stable, upright, resting on table with zero penetration"
                                if passed
                                else (
                                    f"UNSTABLE: {rollout['diagnostics_text']}, "
                                    f"final_z={final_pos[2]:.3f}m, upright={upright}, "
                                    f"rest_stable={rest_ok}, speed={rollout.get('max_final_speed_mps', 0.0):.3f}m/s"
                                )
                            ),
                            "rollout": rollout,
                        }
                    except ImportError:
                        z_ok = abs(p_now.pos[2] - 0.062) < 0.015
                        upright = abs(p_now.quat[0]) > 0.95
                        passed = z_ok and upright and not diag["penetration_violations"]
                        return {
                            "passed": passed,
                            "crushed": False,
                            "diagnostics_text": "ok" if passed else f"still unstable: z={p_now.pos[2]:.3f}, quat={p_now.quat.tolist()}",
                        }

                if task_name != "scene_stability_patch" and "patch_ops" in action:
                    return {
                        "passed": False,
                        "crushed": False,
                        "diagnostics_text": (
                            "INVALID_DECISION: manipulation tasks require decision='execute' with physical forces, "
                            "not decision='patch_scene' pose teleportation."
                        ),
                    }

                # Extract action forces cleanly (handles force_xyz, force_z, force_x, grip_force_n)
                fxyz = action.get("force_xyz")
                if fxyz is not None and len(fxyz) >= 3:
                    fx, fy, fz = float(fxyz[0]), float(fxyz[1]), float(fxyz[2])
                else:
                    fx = float(action.get("force_x", 0.0))
                    fy = float(action.get("force_y", 0.0))
                    fz = float(action.get("force_z", 0.0))
                grip_f = float(action.get("grip_force_n", max(abs(fx), abs(fz))))
                dur = float(np.clip(action.get("duration_s", 0.4), 0.15, 0.8))

                crushed = (grip_f > true_p["yield_force_n"]) or (np.linalg.norm([fx, fy, fz]) > true_p["yield_force_n"])
                wrench = np.array([fx, fy, fz, 0.0, 0.0, 0.0], dtype=float)
                try:
                    from ..bridges.mujoco_bridge import MuJoCoVerifier
                    rollout = MuJoCoVerifier().verify_rollout(
                        gt_world, applied_forces={"target": wrench}, duration_s=dur
                    )
                    final_pos = np.asarray(rollout["final_poses"]["target"]["pos"], dtype=float)
                    crushed = crushed or bool(rollout["crush_events"])
                    disp = final_pos - np.asarray(init_pos, dtype=float)
                except ImportError:
                    g_z = abs(float(gt_world.field.gravity_mps2[2]))
                    m = true_p["mass_kg"]
                    mu = true_p["friction"]
                    az = max(0.0, (fz - m * g_z) / m)
                    if task_name == "articulated_drawer_pull":
                        ax = max(0.0, (fx - 2.5) / m)
                        disp = np.array([min(0.30, 0.5 * ax * dur**2), 0.0, 0.0])
                    else:
                        ax = max(0.0, (fx - mu * m * g_z) / m)
                        disp = np.array([0.5 * ax * dur**2, 0.0, 0.5 * az * dur**2])
                    final_pos = np.asarray(init_pos, dtype=float) + disp
                    rollout = None

                if task_name == "fragile_soft_cup_uncertain":
                    lifted = disp[2] >= 0.03
                    passed = lifted and not crushed
                    msg = (
                        "ok"
                        if passed
                        else (
                            f"CRUSHED: structural failure under applied grip={grip_f:.2f}N / force={fz:.2f}N"
                            if crushed
                            else f"UNDER_LIFT: z_disp={disp[2]:.3f}m < 0.03m (applied fz={fz:.2f}N did not lift the cup; probe safely or increase lift force below yield limit)"
                        )
                    )
                elif task_name == "heavy_hidden_block":
                    lifted = 0.05 <= disp[2] <= 1.2
                    passed = lifted and not crushed
                    msg = (
                        "ok"
                        if passed
                        else (
                            f"CRUSHED: structural failure under applied force={np.linalg.norm([fx, fy, fz]):.2f}N"
                            if crushed
                            else f"LIFT_FAIL: z_disp={disp[2]:.3f}m not in [0.05, 1.2]m (applied fz={fz:.2f}N)"
                        )
                    )
                elif task_name == "slippery_low_friction_push":
                    in_zone = 0.08 <= final_pos[0] <= 0.45
                    overshoot = final_pos[0] > 0.55
                    passed = in_zone and not crushed and not overshoot
                    msg = (
                        "ok"
                        if passed
                        else f"PUSH_FAIL: x_final={final_pos[0]:.3f}m not in [0.08, 0.45]m (overshoot={overshoot}, fx={fx:.2f}N)"
                    )
                elif task_name == "lunar_gravity_lift":
                    in_zone = 0.05 <= disp[2] <= 0.55 and final_pos[2] <= 0.70
                    overshoot = final_pos[2] > 0.70
                    passed = in_zone and not crushed
                    msg = (
                        "ok"
                        if passed
                        else f"LUNAR_LIFT_FAIL: z_disp={disp[2]:.3f}m, z_final={final_pos[2]:.3f}m (overshoot={overshoot}; fz={fz:.2f}N)"
                    )
                elif task_name == "articulated_drawer_pull":
                    opened = disp[0] >= 0.08
                    passed = opened and not crushed
                    msg = (
                        "ok"
                        if passed
                        else f"DRAWER_FAIL: x_disp={disp[0]:.3f}m < 0.08m or crushed={crushed} (fx={fx:.2f}N)"
                    )
                else:
                    passed = not crushed
                    msg = "ok"

                return {
                    "passed": bool(passed),
                    "crushed": bool(crushed),
                    "final_pos": final_pos.tolist(),
                    "disp": disp.tolist(),
                    "diagnostics_text": msg,
                    "rollout": rollout,
                }

            return eval_execute_fn

        tasks.append(
            {
                "task_id": tid,
                "instruction": spec["instruction"],
                "world": world,
                "target_body_id": "target",
                "target_pid": "target_p",
                "true_params": truth,
                "env_probe_fn": _make_probe(tid, truth, field.gravity_mps2),
                "eval_execute_fn": _make_eval(tid, truth, spec["pos"]),
            }
        )
    return tasks
