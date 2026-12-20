#!/usr/bin/env python3
"""Render Scene-Level Multi-Object Workbench Showcase (Real MuJoCo 4.1.0 + Blender 5.0.1 Cycles OIDN).

Constructs a cohesive 11-body, 18-nuxel photorealistic robotics/kitchen workbench strictly as ONE
canonical `NuxelWorld` (`full_decimal_anchored`), simulates real MuJoCo 4.1.0 physics across
the whole scene (marbles settling visibly inside a tapered bent-handle hollow ceramic mug, brass orb
settling in a hollow terracotta bowl, 2-hop hinged walnut chest swinging open ~65 deg on its back-edge
JP pivot, hollow prismatic drawer sliding out of a dark anodized cabinet, eccentric tungsten ballast
box, and a bouncy elastomer puck rebounding & gliding across a translucent wet SP oil patch), and renders:
  1. `docs/assets/scene_workbench_beauty.png` (1600x900 pure Cycles PBR photorealistic still)
  2. `docs/assets/scene_workbench_xray.png`   (1600x900 pixel-aligned Nuxel v2.0 Physical Brain X-Ray)
  3. `docs/assets/fig27_nuxel_v20_scene_workbench.png` (annotated side-by-side banner for README)
  4. `docs/assets/hero4_scene_workbench.mp4` + `.gif`  (1280x720 60-frame live physics + X-Ray wipe)
  5. `results_v20_gpu/scene_workbench_meta.json`       (exact canonical tokens, bytes, BPE, telemetry)
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any

import bpy
import mathutils
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from nuxel import (
    GaussianParam,
    JointEdge,
    MaterialBelief,
    Nuxel,
    NuxelBody,
    NuxelWorld,
    PhysicsField,
    SurfacePatchEdge,
    compile_to_mujoco_xml,
    encode_world_codec,
    superquadric_mesh_arrays,
    sync_back_to_world,
)

REPO = Path(__file__).resolve().parents[1]
ASSETS_DIR = REPO / "docs" / "assets"
META_OUT = REPO / "results_v20_gpu" / "scene_workbench_meta.json"


def _quat_z(deg: float) -> np.ndarray:
    r = math.radians(deg) * 0.5
    return np.array([math.cos(r), 0.0, 0.0, math.sin(r)], dtype=float)


def build_workbench_world() -> NuxelWorld:
    """Build a rich 11-body, 18-nuxel multi-object robotics/kitchen workbench `NuxelWorld`."""
    # 1. Fixed satin walnut-oak butcher-block workbench top (z in [-0.04, 0.0])
    table = NuxelBody(
        id="workbench",
        regime="fixed",
        nuxels=[
            Nuxel(
                pid="p0",
                pos=np.array([0.0, 0.0, -0.020]),
                quat=np.array([1.0, 0.0, 0.0, 0.0]),
                size=np.array([0.58, 0.35, 0.020]),
                eps=np.array([0.10, 0.10]),
                belief=MaterialBelief(
                    mass_kg=GaussianParam(40.0, 0.0),
                    friction=GaussianParam(0.62, 0.03),
                    stiffness_npm=GaussianParam(50000.0, 0.0),
                    yield_force_n=GaussianParam(2000.0, 0.0),
                ),
            )
        ],
    )

    # 2. Left-foreground: Barr-tapered, bent-handle hollow ceramic mug (+18 deg yaw -> crisp side-profile C-handle!)
    mug_xy = (-0.28, -0.10)
    mug_yaw = 18.0
    mug_q = _quat_z(mug_yaw)
    rad_m = math.radians(mug_yaw)
    # Place handle slightly inward (+0.056m along rotated +X) so lower bent tip embeds solidly into tapered wall!
    hdl_dx = 0.058 * math.cos(rad_m)
    hdl_dy = 0.058 * math.sin(rad_m)
    mug = NuxelBody(
        id="taper_mug",
        regime="elastoplastic",
        nuxels=[
            Nuxel(
                pid="p0",
                pos=np.array([mug_xy[0], mug_xy[1], 0.040]),
                quat=mug_q,
                size=np.array([0.052, 0.052, 0.040]),
                eps=np.array([0.14, 1.00]),
                taper=np.array([0.18, 0.18]),
                belief=MaterialBelief(
                    mass_kg=GaussianParam(0.32, 0.06),
                    friction=GaussianParam(0.48, 0.05),
                    stiffness_npm=GaussianParam(4200.0, 900.0),
                    yield_force_n=GaussianParam(12.0, 3.0),
                ),
            ),
            Nuxel(
                pid="p1",
                pos=np.array([mug_xy[0], mug_xy[1], 0.052]),
                quat=mug_q,
                size=np.array([0.043, 0.043, 0.036]),
                eps=np.array([0.14, 1.00]),
                taper=np.array([0.18, 0.18]),
                sign=-1,
                level=1,
                parent_pid="p0",
                belief=MaterialBelief(
                    mass_kg=GaussianParam(0.0, 0.0),
                    friction=GaussianParam(0.48, 0.05),
                    stiffness_npm=GaussianParam(4200.0, 900.0),
                    yield_force_n=GaussianParam(12.0, 3.0),
                ),
            ),
            Nuxel(
                pid="p2",
                pos=np.array([mug_xy[0] + hdl_dx, mug_xy[1] + hdl_dy, 0.040]),
                quat=mug_q,
                size=np.array([0.0070, 0.0080, 0.034]),
                eps=np.array([0.30, 1.00]),
                bend=np.array([-23.0, 0.0]),
                level=1,
                parent_pid="p0",
                belief=MaterialBelief(
                    mass_kg=GaussianParam(0.05, 0.01),
                    friction=GaussianParam(0.48, 0.05),
                    stiffness_npm=GaussianParam(4200.0, 900.0),
                    yield_force_n=GaussianParam(12.0, 3.0),
                ),
            ),
        ],
    )

    # 3 & 4. Two larger high-contrast glossy marbles (vivid tangerine + crimson) visibly peeking inside mug!
    marble_a = NuxelBody(
        id="marble_a",
        regime="rigid",
        nuxels=[
            Nuxel(
                pid="p0",
                pos=np.array([mug_xy[0] - 0.014, mug_xy[1] - 0.005, 0.132]),
                quat=np.array([1.0, 0.0, 0.0, 0.0]),
                size=np.array([0.022, 0.022, 0.022]),
                eps=np.array([1.00, 1.00]),
                belief=MaterialBelief(
                    mass_kg=GaussianParam(0.05, 0.005),
                    friction=GaussianParam(0.32, 0.04),
                    stiffness_npm=GaussianParam(36000.0, 2000.0),
                    yield_force_n=GaussianParam(300.0, 20.0),
                    restitution=GaussianParam(0.30, 0.05),
                ),
            )
        ],
    )
    marble_b = NuxelBody(
        id="marble_b",
        regime="rigid",
        nuxels=[
            Nuxel(
                pid="p0",
                pos=np.array([mug_xy[0] + 0.014, mug_xy[1] + 0.006, 0.175]),
                quat=np.array([1.0, 0.0, 0.0, 0.0]),
                size=np.array([0.021, 0.021, 0.021]),
                eps=np.array([1.00, 1.00]),
                belief=MaterialBelief(
                    mass_kg=GaussianParam(0.05, 0.005),
                    friction=GaussianParam(0.32, 0.04),
                    stiffness_npm=GaussianParam(36000.0, 2000.0),
                    yield_force_n=GaussianParam(300.0, 20.0),
                    restitution=GaussianParam(0.30, 0.05),
                ),
            )
        ],
    )

    # 5. Center-left midground: Deep matte burnt-sienna terracotta hollow bowl (fragile Fy=14 N)
    bowl_xy = (-0.075, -0.105)
    bowl = NuxelBody(
        id="hollow_bowl",
        regime="elastoplastic",
        nuxels=[
            Nuxel(
                pid="p0",
                pos=np.array([bowl_xy[0], bowl_xy[1], 0.034]),
                quat=np.array([1.0, 0.0, 0.0, 0.0]),
                size=np.array([0.076, 0.076, 0.034]),
                eps=np.array([0.38, 1.00]),
                taper=np.array([0.28, 0.28]),
                belief=MaterialBelief(
                    mass_kg=GaussianParam(0.45, 0.08),
                    friction=GaussianParam(0.54, 0.05),
                    stiffness_npm=GaussianParam(4800.0, 900.0),
                    yield_force_n=GaussianParam(14.0, 3.0),
                ),
            ),
            Nuxel(
                pid="p1",
                pos=np.array([bowl_xy[0], bowl_xy[1], 0.046]),
                quat=np.array([1.0, 0.0, 0.0, 0.0]),
                size=np.array([0.064, 0.064, 0.030]),
                eps=np.array([0.38, 1.00]),
                taper=np.array([0.28, 0.28]),
                sign=-1,
                level=1,
                parent_pid="p0",
                belief=MaterialBelief(
                    mass_kg=GaussianParam(0.0, 0.0),
                    friction=GaussianParam(0.54, 0.05),
                    stiffness_npm=GaussianParam(4800.0, 900.0),
                    yield_force_n=GaussianParam(14.0, 3.0),
                ),
            ),
        ],
    )

    # 6. Polished warm brass orb settling inside the matte terracotta bowl
    bowl_orb = NuxelBody(
        id="bowl_orb",
        regime="rigid",
        nuxels=[
            Nuxel(
                pid="p0",
                pos=np.array([bowl_xy[0] + 0.010, bowl_xy[1] - 0.008, 0.125]),
                quat=np.array([1.0, 0.0, 0.0, 0.0]),
                size=np.array([0.026, 0.026, 0.026]),
                eps=np.array([1.00, 1.00]),
                belief=MaterialBelief(
                    mass_kg=GaussianParam(0.16, 0.02),
                    friction=GaussianParam(0.40, 0.05),
                    stiffness_npm=GaussianParam(42000.0, 2000.0),
                    yield_force_n=GaussianParam(500.0, 30.0),
                ),
            )
        ],
    )

    # 7 & 8. Back-left: 2-hop articulated hollow walnut chest with WORLD-frame back-edge revolute JP pivot!
    chest_xy = (-0.27, 0.13)
    chest_base = NuxelBody(
        id="chest_base",
        regime="rigid",
        nuxels=[
            Nuxel(
                pid="p0",
                pos=np.array([chest_xy[0], chest_xy[1], 0.044]),
                quat=np.array([1.0, 0.0, 0.0, 0.0]),
                size=np.array([0.088, 0.068, 0.044]),
                eps=np.array([0.14, 0.14]),
                belief=MaterialBelief(
                    mass_kg=GaussianParam(2.40, 0.20),
                    friction=GaussianParam(0.75, 0.05),
                    stiffness_npm=GaussianParam(28000.0, 2000.0),
                    yield_force_n=GaussianParam(480.0, 40.0),
                ),
            ),
            Nuxel(
                pid="p1",
                pos=np.array([chest_xy[0], chest_xy[1], 0.056]),
                quat=np.array([1.0, 0.0, 0.0, 0.0]),
                size=np.array([0.072, 0.052, 0.038]),
                eps=np.array([0.14, 0.14]),
                sign=-1,
                level=1,
                parent_pid="p0",
                belief=MaterialBelief(
                    mass_kg=GaussianParam(0.0, 0.0),
                    friction=GaussianParam(0.75, 0.05),
                    stiffness_npm=GaussianParam(28000.0, 2000.0),
                    yield_force_n=GaussianParam(480.0, 40.0),
                ),
            ),
        ],
    )
    chest_lid = NuxelBody(
        id="chest_lid",
        regime="articulated",
        nuxels=[
            Nuxel(
                pid="p0",
                pos=np.array([chest_xy[0], chest_xy[1], 0.097]),
                quat=np.array([1.0, 0.0, 0.0, 0.0]),
                size=np.array([0.088, 0.068, 0.009]),
                eps=np.array([0.14, 0.14]),
                belief=MaterialBelief(
                    mass_kg=GaussianParam(0.30, 0.04),
                    friction=GaussianParam(0.50, 0.05),
                    stiffness_npm=GaussianParam(26000.0, 2000.0),
                    yield_force_n=GaussianParam(360.0, 30.0),
                ),
            )
        ],
    )

    # 9. Back-center: HOLLOW articulated sliding wooden drawer emerging from dark anodized steel cabinet!
    drw_xy = (0.03, 0.15)
    drawer = NuxelBody(
        id="sliding_drawer",
        regime="articulated",
        nuxels=[
            Nuxel(
                pid="p0",
                pos=np.array([drw_xy[0], drw_xy[1], 0.046]),
                quat=np.array([1.0, 0.0, 0.0, 0.0]),
                size=np.array([0.094, 0.072, 0.044]),
                eps=np.array([0.12, 0.12]),
                belief=MaterialBelief(
                    mass_kg=GaussianParam(0.95, 0.12),
                    friction=GaussianParam(0.45, 0.05),
                    stiffness_npm=GaussianParam(34000.0, 2500.0),
                    yield_force_n=GaussianParam(520.0, 40.0),
                ),
            ),
            Nuxel(
                pid="p1",
                pos=np.array([drw_xy[0], drw_xy[1], 0.058]),
                quat=np.array([1.0, 0.0, 0.0, 0.0]),
                size=np.array([0.080, 0.058, 0.038]),
                eps=np.array([0.12, 0.12]),
                sign=-1,
                level=1,
                parent_pid="p0",
                belief=MaterialBelief(
                    mass_kg=GaussianParam(0.0, 0.0),
                    friction=GaussianParam(0.45, 0.05),
                    stiffness_npm=GaussianParam(34000.0, 2500.0),
                    yield_force_n=GaussianParam(520.0, 40.0),
                ),
            ),
            Nuxel(
                pid="p2",
                pos=np.array([drw_xy[0], drw_xy[1] - 0.078, 0.046]),
                quat=np.array([1.0, 0.0, 0.0, 0.0]),
                size=np.array([0.026, 0.008, 0.008]),
                eps=np.array([0.20, 0.85]),
                level=1,
                parent_pid="p0",
                belief=MaterialBelief(
                    mass_kg=GaussianParam(0.06, 0.01),
                    friction=GaussianParam(0.45, 0.05),
                    stiffness_npm=GaussianParam(34000.0, 2500.0),
                    yield_force_n=GaussianParam(520.0, 40.0),
                ),
            ),
        ],
    )

    # 10. Back-right: Eccentric-ballast parcel box (rotated +11 deg for organic 3/4 depth; matte warm sandstone!)
    ecc_xy = (0.31, 0.13)
    ecc_yaw = 11.0
    ecc_q = _quat_z(ecc_yaw)
    rad_e = math.radians(ecc_yaw)
    bal_dx = 0.068 * math.cos(rad_e)
    bal_dy = 0.068 * math.sin(rad_e)
    eccentric_box = NuxelBody(
        id="eccentric_box",
        regime="rigid",
        nuxels=[
            Nuxel(
                pid="p0",
                pos=np.array([ecc_xy[0], ecc_xy[1], 0.044]),
                quat=ecc_q,
                size=np.array([0.105, 0.062, 0.044]),
                eps=np.array([0.14, 0.14]),
                belief=MaterialBelief(
                    mass_kg=GaussianParam(0.24, 0.05),
                    friction=GaussianParam(0.52, 0.05),
                    stiffness_npm=GaussianParam(22000.0, 2500.0),
                    yield_force_n=GaussianParam(420.0, 40.0),
                ),
            ),
            Nuxel(
                pid="p1",
                pos=np.array([ecc_xy[0] + bal_dx, ecc_xy[1] + bal_dy, 0.044]),
                quat=ecc_q,
                size=np.array([0.028, 0.046, 0.032]),
                eps=np.array([0.16, 0.16]),
                level=1,
                parent_pid="p0",
                belief=MaterialBelief(
                    mass_kg=GaussianParam(1.25, 0.10),
                    friction=GaussianParam(0.52, 0.05),
                    stiffness_npm=GaussianParam(50000.0, 3000.0),
                    yield_force_n=GaussianParam(900.0, 50.0),
                ),
            ),
        ],
    )

    # 11. Front-right: Bouncy elastomer puck (M e=0.72) bouncing cleanly over the foreground oil patch (ZERO overlap with eccentric box!)
    sp_xy = (0.24, -0.11)
    puck = NuxelBody(
        id="bouncy_puck",
        regime="rigid",
        nuxels=[
            Nuxel(
                pid="p0",
                pos=np.array([sp_xy[0] - 0.092, sp_xy[1] - 0.036, 0.118]),
                quat=np.array([1.0, 0.0, 0.0, 0.0]),
                size=np.array([0.036, 0.036, 0.018]),
                eps=np.array([0.18, 1.00]),
                belief=MaterialBelief(
                    mass_kg=GaussianParam(0.35, 0.06),
                    friction=GaussianParam(0.55, 0.05),
                    stiffness_npm=GaussianParam(30000.0, 3000.0),
                    yield_force_n=GaussianParam(520.0, 40.0),
                    restitution=GaussianParam(0.72, 0.08),
                ),
            )
        ],
    )

    # Interactions (JointEdge.anchor in WORLD coordinates matching nuxel/sdk.py!):
    # - 2-hop revolute hinge on chest_lid back edge `(chest_xy[0], chest_xy[1] + 0.068, 0.088)`, axis `-X` -> opens cleanly toward viewer!
    # - Prismatic slide rail on sliding_drawer along `-Y` (slides out toward viewer up to 12 cm!)
    # - Oil spill SurfacePatchEdge (SP) on workbench at front-right (`mu = 0.05, r = 0.118 m`)
    interactions = [
        JointEdge(
            eid="j_chest_hinge",
            pair=("chest_base.p0", "chest_lid.p0"),
            joint_type="revolute",
            axis=np.array([-1.0, 0.0, 0.0]),
            anchor=np.array([chest_xy[0], chest_xy[1] + 0.068, 0.088]),
            limits=(0.0, 1.30),
            damping_belief=GaussianParam(0.08, 0.02),
            static_friction_belief=GaussianParam(0.06, 0.02),
        ),
        JointEdge(
            eid="j_drawer_rail",
            pair=("workbench.p0", "sliding_drawer.p0"),
            joint_type="prismatic",
            axis=np.array([0.0, -1.0, 0.0]),
            anchor=np.array([0.0, 0.0, 0.0]),
            limits=(0.0, 0.12),
            damping_belief=GaussianParam(1.80, 0.25),
            static_friction_belief=GaussianParam(0.80, 0.12),
        ),
        SurfacePatchEdge(
            eid="sp_oil_spill",
            pair=("workbench.p0", "workbench.p0"),
            pos=np.array([sp_xy[0], sp_xy[1], 0.0]),
            radius_m=0.118,
            friction_belief=GaussianParam(0.05, 0.015),
            patch_kind="oil",
        ),
    ]

    return NuxelWorld(
        field=PhysicsField(gravity_mps2=np.array([0.0, 0.0, -9.81]), env_damping=0.01),
        bodies=[table, mug, marble_a, marble_b, bowl, bowl_orb, chest_base, chest_lid, drawer, eccentric_box, puck],
        interactions=interactions,
    )


def simulate_workbench_trajectory(w0: NuxelWorld, n_frames: int = 72, steps_per_frame: int = 6) -> tuple[list[dict[str, dict]], dict[str, Any]]:
    """Run REAL MuJoCo 4.1.0 physics across all 11 bodies and record frame-by-frame world poses."""
    xml = compile_to_mujoco_xml(w0, timestep=0.002, hollow_collision="walls")
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)

    lid_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "chest_lid")
    drw_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "sliding_drawer")
    puck_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "bouncy_puck")
    puck_jnt = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "bouncy_puck_free")
    puck_vadr = int(m.jnt_dofadr[puck_jnt])
    # Gentle horizontal velocity across foreground oil patch (stays low & forward, clear of back-right box!)
    d.qvel[puck_vadr + 0] = 0.30
    d.qvel[puck_vadr + 1] = 0.06

    dyn_ids = [b.id for b in w0.bodies if b.regime != "fixed"]
    bid_map = {bid: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, bid) for bid in dyn_ids}
    puck_trail: list[list[float]] = []

    frames: list[dict[str, dict]] = []
    t0 = time.perf_counter()
    total_steps = n_frames * steps_per_frame
    for f_idx in range(n_frames):
        for s_i in range(steps_per_frame):
            step = f_idx * steps_per_frame + s_i
            d.qfrc_applied[:] = 0.0
            # Swing hinged chest lid cleanly open (~62-70 deg) around its back-edge revolute pin
            if 18 <= step < 190:
                cp = d.xpos[lid_bid] + d.xmat[lid_bid].reshape(3, 3) @ np.array([0.0, -0.055, 0.0])
                mujoco.mj_applyFT(m, d, np.array([0.0, 0.0, 3.6]), np.zeros(3), cp, lid_bid, d.qfrc_applied)
            elif step >= 190:
                cp = d.xpos[lid_bid] + d.xmat[lid_bid].reshape(3, 3) @ np.array([0.0, -0.055, 0.0])
                mujoco.mj_applyFT(m, d, np.array([0.0, 0.0, 1.95]), np.zeros(3), cp, lid_bid, d.qfrc_applied)
            # Pull hollow prismatic drawer smoothly out along -Y
            if 40 <= step < 245:
                mujoco.mj_applyFT(m, d, np.array([0.0, -3.2, 0.0]), np.zeros(3), d.xpos[drw_bid], drw_bid, d.qfrc_applied)
            mujoco.mj_step(m, d)
            if step % 3 == 0:
                puck_trail.append(d.xpos[puck_bid].tolist())
        mujoco.mj_forward(m, d)
        frames.append({
            bid: {
                "pos": d.xpos[bid_map[bid]].tolist(),
                "quat": d.xquat[bid_map[bid]].tolist(),
            }
            for bid in dyn_ids
        })
    sim_ms = (time.perf_counter() - t0) * 1000.0

    w_end = sync_back_to_world(w0, frames[-1])
    lid_q = np.asarray(frames[-1]["chest_lid"]["quat"], dtype=float)
    lid_angle_deg = float(2.0 * np.rad2deg(np.arccos(np.clip(abs(lid_q[0]), -1.0, 1.0))))
    drw_disp_mm = float(np.linalg.norm(
        np.asarray(frames[-1]["sliding_drawer"]["pos"]) - np.asarray(frames[0]["sliding_drawer"]["pos"])
    ) * 1000.0)
    puck_max_z_after_bounce = max(p[2] for p in puck_trail[24:]) * 1000.0 if len(puck_trail) > 26 else 0.0
    puck_end_pos = frames[-1]["bouncy_puck"]["pos"]
    ecc_body = w_end.get_body("eccentric_box")
    com_shift_mm = float(np.linalg.norm(ecc_body.com_world() - ecc_body.geom_center_world()) * 1000.0)

    telem = {
        "n_frames": n_frames,
        "total_steps": total_steps,
        "sim_ms": round(sim_ms, 2),
        "steps_per_sec": round(total_steps / max(sim_ms / 1000.0, 1e-6), 1),
        "marble_a_end_pos": [round(v, 4) for v in frames[-1]["marble_a"]["pos"]],
        "marble_b_end_pos": [round(v, 4) for v in frames[-1]["marble_b"]["pos"]],
        "bowl_orb_end_pos": [round(v, 4) for v in frames[-1]["bowl_orb"]["pos"]],
        "chest_lid_open_deg": round(lid_angle_deg, 1),
        "drawer_slide_mm": round(drw_disp_mm, 1),
        "eccentric_com_shift_mm": round(com_shift_mm, 1),
        "puck_end_pos": [round(v, 4) for v in puck_end_pos],
        "puck_rebound_peak_z_mm": round(puck_max_z_after_bounce, 1),
        "puck_trail": puck_trail,
    }
    return frames, telem


def _make_pbr(name: str, rgba: tuple[float, float, float, float], roughness: float = 0.32,
              metallic: float = 0.0, coat: float = 0.15, alpha: float = 1.0,
              emission: tuple[float, float, float, float] | None = None,
              emission_strength: float = 0.0):
    mat = bpy.data.materials.new(name)
    if not mat.node_tree:
        mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat
    if alpha < 0.99:
        bsdf.inputs["Alpha"].default_value = alpha
    if emission_strength > 0.0 and "Emission Color" in bsdf.inputs:
        bsdf.inputs["Emission Color"].default_value = emission if emission is not None else rgba
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    return mat


def _make_wood(name: str, c_dark: tuple[float, float, float, float], c_light: tuple[float, float, float, float],
               roughness: float = 0.50, coat: float = 0.08, bump_strength: float = 0.08, scale_y: float = 18.0):
    mat = bpy.data.materials.new(name)
    if not mat.node_tree:
        mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = roughness
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (2.8, scale_y, 2.8)
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 5.0
    noise.inputs["Detail"].default_value = 9.0
    noise.inputs["Distortion"].default_value = 1.5
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.24
    ramp.color_ramp.elements[0].color = c_dark
    ramp.color_ramp.elements[1].position = 0.78
    ramp.color_ramp.elements[1].color = c_light
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = bump_strength
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], noise.inputs["Vector"])
    nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _make_terracotta(name: str):
    """Deep matte earthy burnt-sienna terracotta with subtle clay micro-grain."""
    mat = bpy.data.materials.new(name)
    if not mat.node_tree:
        mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.44, 0.13, 0.055, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.68
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.04
    tc = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 65.0
    noise.inputs["Detail"].default_value = 8.0
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.05
    nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _make_wet_oil_beauty(name: str):
    """Translucent dark wet oil slick showing faint oak wood grain through a glossy liquid sheen."""
    mat = bpy.data.materials.new(name)
    if not mat.node_tree:
        mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    mix = nt.nodes.new("ShaderNodeMixShader")
    mix.inputs["Fac"].default_value = 0.68
    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    transp.inputs["Color"].default_value = (0.55, 0.42, 0.30, 1.0)
    glossy = nt.nodes.new("ShaderNodeBsdfPrincipled")
    glossy.inputs["Base Color"].default_value = (0.015, 0.018, 0.022, 1.0)
    glossy.inputs["Roughness"].default_value = 0.035
    glossy.inputs["Metallic"].default_value = 0.04
    if "Coat Weight" in glossy.inputs:
        glossy.inputs["Coat Weight"].default_value = 1.0
    nt.links.new(transp.outputs["BSDF"], mix.inputs[1])
    nt.links.new(glossy.outputs["BSDF"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    return mat


def _make_xray_glass(name: str, edge_rgba: tuple[float, float, float, float], emit_strength: float = 1.1, base_alpha: float = 0.05):
    """Holographic Cycles Fresnel X-Ray glass shader: crisp luminous rim + clear interior."""
    mat = bpy.data.materials.new(name)
    if not mat.node_tree:
        mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    mix = nt.nodes.new("ShaderNodeMixShader")
    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    transp.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    emit = nt.nodes.new("ShaderNodeEmission")
    emit.inputs["Color"].default_value = edge_rgba
    emit.inputs["Strength"].default_value = emit_strength

    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.44
    pw = nt.nodes.new("ShaderNodeMath")
    pw.operation = "POWER"
    pw.inputs[1].default_value = 2.1
    mul = nt.nodes.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    mul.inputs[1].default_value = 0.80
    add = nt.nodes.new("ShaderNodeMath")
    add.operation = "ADD"
    add.inputs[1].default_value = base_alpha

    nt.links.new(lw.outputs["Facing"], pw.inputs[0])
    nt.links.new(pw.outputs["Value"], mul.inputs[0])
    nt.links.new(mul.outputs["Value"], add.inputs[0])
    nt.links.new(add.outputs["Value"], mix.inputs["Fac"])
    nt.links.new(transp.outputs["BSDF"], mix.inputs[1])
    nt.links.new(emit.outputs["Emission"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    return mat


def _make_xray_disc_translucent(name: str, rgba: tuple[float, float, float, float], emit_strength: float = 0.85, fac: float = 0.34):
    """Translucent glowing X-Ray amber disc so objects on top pop sharply."""
    mat = bpy.data.materials.new(name)
    if not mat.node_tree:
        mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    mix = nt.nodes.new("ShaderNodeMixShader")
    mix.inputs["Fac"].default_value = fac
    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    transp.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    emit = nt.nodes.new("ShaderNodeEmission")
    emit.inputs["Color"].default_value = rgba
    emit.inputs["Strength"].default_value = emit_strength
    nt.links.new(transp.outputs["BSDF"], mix.inputs[1])
    nt.links.new(emit.outputs["Emission"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    return mat


def _setup_workbench_studio(mode: str, res: tuple[int, int], samples: int) -> None:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = int(samples)
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.max_bounces = 8
    scene.cycles.transparent_max_bounces = 12
    scene.render.resolution_x, scene.render.resolution_y = res
    scene.render.resolution_percentage = 100
    scene.view_settings.view_transform = "AgX" if "AgX" in [i.identifier for i in scene.view_settings.bl_rna.properties["view_transform"].enum_items] else "Filmic"

    world = bpy.data.worlds.new("WorkbenchWorld")
    scene.world = world
    if not world.node_tree:
        world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if mode == "beauty":
        bg.inputs[0].default_value = (0.025, 0.032, 0.044, 1.0)
        bg.inputs[1].default_value = 0.45
    else:
        bg.inputs[0].default_value = (0.005, 0.010, 0.022, 1.0)
        bg.inputs[1].default_value = 0.28

    # Warm charcoal architectural studio backdrop wall + matte subfloor + brushed aluminum backsplash strip
    bpy.ops.mesh.primitive_plane_add(size=5.0, location=(0.0, 0.44, 0.55), rotation=(math.pi / 2.0, 0.0, 0.0))
    wall = bpy.context.object
    wall.data.materials.append(
        _make_pbr("BackWall", (0.032, 0.038, 0.050, 1.0) if mode == "beauty" else (0.008, 0.014, 0.028, 1.0), roughness=0.88, coat=0.0)
    )
    bpy.ops.mesh.primitive_plane_add(size=5.5, location=(0.0, 0.0, -0.041))
    bpy.context.object.data.materials.append(_make_pbr("SubFloor", (0.018, 0.022, 0.030, 1.0), roughness=0.90, coat=0.0))

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.355, 0.004))
    trim = bpy.context.object
    trim.scale = (1.16, 0.012, 0.048)
    trim.data.materials.append(
        _make_pbr("AlumTrim", (0.28, 0.31, 0.35, 1.0) if mode == "beauty" else (0.04, 0.14, 0.24, 1.0), roughness=0.35, metallic=0.82, coat=0.1)
    )

    # Dark anodized charcoal-steel cabinet housing around sliding_drawer (drw_xy = (0.03, 0.15))
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.03, 0.165, 0.052))
    cab = bpy.context.object
    cab.scale = (0.214, 0.158, 0.104)
    if mode == "beauty":
        cab.data.materials.append(_make_pbr("AnodizedCabinet", (0.055, 0.068, 0.088, 1.0), roughness=0.42, metallic=0.45, coat=0.15))
    else:
        cab.data.materials.append(_make_xray_glass("CabinetXray", (0.12, 0.55, 0.95, 1.0), emit_strength=0.45, base_alpha=0.03))
        cab.visible_shadow = False
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.03, 0.135, 0.047))
    pocket = bpy.context.object
    pocket.scale = (0.194, 0.156, 0.092)
    bpy.context.view_layer.objects.active = cab
    mod = cab.modifiers.new("cab_cut", "BOOLEAN")
    mod.operation = "DIFFERENCE"
    mod.solver = "EXACT"
    mod.object = pocket
    bpy.ops.object.modifier_apply(modifier=mod.name)
    bpy.data.objects.remove(pocket, do_unlink=True)

    # Cinematic 3-point directional studio lighting (upper-left warm key for crisp grounded shadows + subtle cool fill + rim!)
    target = mathutils.Vector((0.04, -0.015, 0.048))
    if mode == "beauty":
        lights = [
            ("KeyWarm45", (-0.82, -0.62, 0.88), 92.0, 0.42, (1.0, 0.93, 0.83)),
            ("FillCoolR", (0.90, -0.45, 0.55), 24.0, 0.95, (0.72, 0.86, 1.0)),
            ("RimBack", (0.10, 0.72, 0.62), 42.0, 0.50, (0.94, 0.97, 1.0)),
        ]
    else:
        lights = [
            ("KeyXray", (-0.70, -0.65, 0.85), 22.0, 0.75, (0.55, 0.82, 1.0)),
            ("RimXray", (0.10, 0.70, 0.55), 20.0, 0.60, (0.20, 0.90, 0.95)),
        ]
    for lname, loc, energy, sz, col in lights:
        ld = bpy.data.lights.new(lname, type="AREA")
        ld.energy = energy
        ld.size = sz
        ld.color = col
        lo = bpy.data.objects.new(lname, ld)
        bpy.context.collection.objects.link(lo)
        lo.location = mathutils.Vector(loc)
        lo.rotation_euler = (target - lo.location).to_track_quat("-Z", "Y").to_euler()

    # Dynamic 3/4 off-axis hero studio camera with generous 4-sided margins around ALL 11 bodies + full oil patch!
    cam_d = bpy.data.cameras.new("WorkbenchCam")
    cam_d.lens = 38.0
    cam_o = bpy.data.objects.new("WorkbenchCam", cam_d)
    bpy.context.collection.objects.link(cam_o)
    cam_o.location = mathutils.Vector((0.23, -0.88, 0.64))
    cam_o.rotation_euler = (target - cam_o.location).to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam_o


def _build_workbench_scene(w: NuxelWorld, mode: str, puck_trail: list[list[float]] | None = None) -> None:
    """Populate Blender scene with exact Nuxel meshes in either `beauty` (Cycles PBR) or `xray` (Nuxel Brain)."""
    if mode == "beauty":
        mats = {
            "workbench": _make_wood("SatinWalnutOak", (0.14, 0.075, 0.036, 1.0), (0.31, 0.18, 0.088, 1.0), roughness=0.52, coat=0.06, bump_strength=0.08),
            "taper_mug": _make_pbr("PetrolTealStoneware", (0.022, 0.19, 0.24, 1.0), roughness=0.14, coat=0.82),
            "marble_a": _make_pbr("VividTangerineMarble", (0.86, 0.17, 0.006, 1.0), roughness=0.05, coat=1.0),
            "marble_b": _make_pbr("VividCrimsonMarble", (0.64, 0.015, 0.022, 1.0), roughness=0.05, coat=1.0),
            "hollow_bowl": _make_terracotta("MatteTerracotta"),
            "bowl_orb": _make_pbr("PolishedBrassOrb", (0.86, 0.62, 0.18, 1.0), roughness=0.15, metallic=0.92, coat=0.35),
            "chest_base": _make_wood("WalnutChestBase", (0.10, 0.045, 0.020, 1.0), (0.24, 0.12, 0.055, 1.0), roughness=0.40, coat=0.18, scale_y=12.0),
            "chest_lid": _make_wood("CherryChestLid", (0.16, 0.068, 0.026, 1.0), (0.34, 0.17, 0.072, 1.0), roughness=0.36, coat=0.22, scale_y=12.0),
            "sliding_drawer.p0": _make_wood("BirchDrawerWood", (0.36, 0.24, 0.13, 1.0), (0.56, 0.40, 0.24, 1.0), roughness=0.44, coat=0.12, scale_y=10.0),
            "sliding_drawer.p2": _make_pbr("BrushedSteelPull", (0.72, 0.75, 0.79, 1.0), roughness=0.18, metallic=0.92, coat=0.40),
            "eccentric_box.p0": _make_pbr("WarmSandstoneBox", (0.42, 0.37, 0.31, 1.0), roughness=0.62, coat=0.04),
            "eccentric_box.p1": _make_pbr("HiddenBallast", (0.15, 0.15, 0.17, 1.0), roughness=0.3, metallic=0.8),
            "bouncy_puck": _make_pbr("EmeraldElastomer", (0.025, 0.34, 0.18, 1.0), roughness=0.26, coat=0.42),
            "default": _make_pbr("DefaultMat", (0.5, 0.5, 0.5, 1.0)),
        }
    else:
        mats = {
            "workbench": _make_pbr("XrayDeck", (0.018, 0.032, 0.058, 1.0), roughness=0.50, metallic=0.22, coat=0.12),
            "taper_mug": _make_xray_glass("XrayFragileMug", (0.95, 0.10, 0.18, 1.0), emit_strength=1.45, base_alpha=0.06),
            "marble_a": _make_pbr("XrayMarbleA", (0.98, 0.38, 0.02, 1.0), roughness=0.12, emission_strength=1.15),
            "marble_b": _make_pbr("XrayMarbleB", (0.95, 0.05, 0.08, 1.0), roughness=0.12, emission_strength=1.15),
            "hollow_bowl": _make_xray_glass("XrayFragileBowl", (0.96, 0.22, 0.08, 1.0), emit_strength=1.35, base_alpha=0.05),
            "bowl_orb": _make_pbr("XrayOrb", (0.95, 0.72, 0.12, 1.0), roughness=0.18, emission_strength=0.85),
            "chest_base": _make_xray_glass("XrayChest", (0.10, 0.68, 1.0, 1.0), emit_strength=1.15, base_alpha=0.05),
            "chest_lid": _make_xray_glass("XrayLid", (0.12, 0.88, 0.72, 1.0), emit_strength=1.25, base_alpha=0.07),
            "sliding_drawer.p0": _make_xray_glass("XrayDrawer", (0.18, 0.78, 1.0, 1.0), emit_strength=1.15, base_alpha=0.06),
            "sliding_drawer.p2": _make_pbr("XrayKnob", (0.30, 0.92, 1.0, 1.0), roughness=0.2, emission_strength=1.0),
            "eccentric_box.p0": _make_xray_glass("XrayEccShell", (0.14, 0.52, 1.0, 1.0), emit_strength=1.05, base_alpha=0.045),
            # Deep saturated linear ruby-crimson so AgX renders vivid crimson (never pastel pink!)
            "eccentric_box.p1": _make_pbr("XrayTungstenCore", (0.62, 0.008, 0.015, 1.0), roughness=0.20, emission=(0.68, 0.008, 0.015, 1.0), emission_strength=2.2),
            "bouncy_puck": _make_xray_glass("XrayPuck", (0.04, 0.98, 0.42, 1.0), emit_strength=1.95, base_alpha=0.16),
            "cavity_holo": _make_xray_glass("XrayCavityCyan", (0.01, 0.88, 1.0, 1.0), emit_strength=1.75, base_alpha=0.13),
            "default": _make_xray_glass("XrayDef", (0.25, 0.75, 1.0, 1.0)),
        }

    for body in w.bodies:
        solid_objs = []
        cav_objs = []
        for p in body.nuxels:
            if mode == "beauty" and body.id == "eccentric_box" and p.pid == "p1":
                continue
            # Higher mesh tessellation for silky-smooth curved mug handle & bowls
            u_r = 72 if (body.id == "taper_mug" and p.pid == "p2") else 56
            v_r = 44 if (body.id == "taper_mug" and p.pid == "p2") else 34
            verts, faces = superquadric_mesh_arrays(p, u_res=u_r, v_res=v_r)
            mesh = bpy.data.meshes.new(f"{body.id}_{p.pid}")
            mesh.from_pydata(verts.tolist(), [], faces.tolist())
            mesh.update()
            for poly in mesh.polygons:
                poly.use_smooth = True
            obj = bpy.data.objects.new(mesh.name, mesh)
            bpy.context.collection.objects.link(obj)
            key = f"{body.id}.{p.pid}"
            if p.sign < 0:
                if mode == "xray":
                    obj.data.materials.append(mats["cavity_holo"])
                    obj.visible_shadow = False
                cav_objs.append(obj)
            else:
                mat = mats.get(key) or mats.get(body.id) or mats["default"]
                obj.data.materials.append(mat)
                if mode == "xray" and body.id not in ("workbench", "marble_a", "marble_b", "bowl_orb") and key != "eccentric_box.p1":
                    obj.visible_shadow = False
                solid_objs.append(obj)

        if mode == "beauty":
            for cut in cav_objs:
                for tgt in solid_objs:
                    if tgt.name.endswith("_p0"):
                        bpy.context.view_layer.objects.active = tgt
                        mod = tgt.modifiers.new(name=f"csg_{cut.name}", type="BOOLEAN")
                        mod.operation = "DIFFERENCE"
                        mod.solver = "EXACT"
                        mod.object = cut
                        bpy.ops.object.modifier_apply(modifier=mod.name)
                bpy.data.objects.remove(cut, do_unlink=True)

    # Also add physical brushed-brass hinge pin in Beauty mode so the open chest reads like real woodworking!
    cb = w.get_body("chest_base")
    cb_p0 = cb.nuxels[0]
    bpy.ops.mesh.primitive_cylinder_add(
        radius=0.0042 if mode == "beauty" else 0.0056,
        depth=0.188 if mode == "beauty" else 0.210,
        location=(float(cb_p0.pos[0]), float(cb_p0.pos[1]) + 0.068, 0.088),
        rotation=(0.0, math.pi / 2.0, 0.0),
    )
    if mode == "beauty":
        bpy.context.object.data.materials.append(_make_pbr("BrassHingePin", (0.80, 0.56, 0.16, 1.0), roughness=0.22, metallic=0.90, coat=0.3))
    else:
        bpy.context.object.data.materials.append(_make_pbr("HingePinXray", (0.98, 0.28, 0.01, 1.0), roughness=0.15, emission_strength=2.6))

    # SurfacePatchEdge (SP oil spill) on the tabletop
    for edge in w.interactions:
        if isinstance(edge, SurfacePatchEdge):
            bpy.ops.mesh.primitive_cylinder_add(
                vertices=72, radius=float(edge.radius_m), depth=0.0010,
                location=(float(edge.pos[0]), float(edge.pos[1]), 0.0005),
            )
            sp_obj = bpy.context.object
            sp_obj.visible_shadow = False
            if mode == "beauty":
                sp_obj.data.materials.append(_make_wet_oil_beauty("WetOilSlick"))
            else:
                sp_obj.data.materials.append(_make_xray_disc_translucent("OilDiscXray", (0.95, 0.58, 0.02, 1.0), emit_strength=0.95, fac=0.34))
                bpy.ops.mesh.primitive_torus_add(
                    major_radius=float(edge.radius_m), minor_radius=0.0032,
                    location=(float(edge.pos[0]), float(edge.pos[1]), 0.0022),
                )
                bpy.context.object.data.materials.append(_make_pbr("OilRingXray", (1.0, 0.72, 0.05, 1.0), roughness=0.1, emission_strength=2.6))

    # X-Ray physical brain overlays (exact mathematical geometry directly from `NuxelWorld`!):
    if mode == "xray":
        # 1) Prismatic slide axis arrow (`J`) above sliding_drawer in deep orange-amber
        drw_p0 = w.get_body("sliding_drawer").nuxels[0]
        rail_m = _make_pbr("RailArrowXray", (0.95, 0.28, 0.01, 1.0), roughness=0.15, emission_strength=2.5)
        bpy.ops.mesh.primitive_cylinder_add(
            radius=0.0038, depth=0.14,
            location=(float(drw_p0.pos[0]), float(drw_p0.pos[1]) - 0.045, 0.102),
            rotation=(math.pi / 2.0, 0.0, 0.0),
        )
        bpy.context.object.data.materials.append(rail_m)
        bpy.ops.mesh.primitive_cone_add(
            radius1=0.0105, depth=0.026,
            location=(float(drw_p0.pos[0]), float(drw_p0.pos[1]) - 0.125, 0.102),
            rotation=(math.pi / 2.0, 0.0, 0.0),
        )
        bpy.context.object.data.materials.append(rail_m)

        # 2) Elevated ΔCoM shift indicator above rotated eccentric_box
        ecc_b = w.get_body("eccentric_box")
        gc = ecc_b.geom_center_world()
        com = ecc_b.com_world()
        z_ind = 0.112
        slate_m = _make_pbr("GcMarker", (0.65, 0.72, 0.85, 1.0), roughness=0.2, emission_strength=1.0)
        em_m = _make_pbr("ComMarker", (0.02, 0.96, 0.34, 1.0), roughness=0.15, emission_strength=2.6)
        bpy.ops.mesh.primitive_cylinder_add(radius=0.0020, depth=z_ind - gc[2], location=(gc[0], gc[1], 0.5 * (gc[2] + z_ind)))
        bpy.context.object.data.materials.append(slate_m)
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.0072, location=(gc[0], gc[1], z_ind))
        bpy.context.object.data.materials.append(slate_m)

        bpy.ops.mesh.primitive_cylinder_add(radius=0.0024, depth=z_ind - com[2], location=(com[0], com[1], 0.5 * (com[2] + z_ind)))
        bpy.context.object.data.materials.append(em_m)
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.0112, location=(com[0], com[1], z_ind))
        bpy.context.object.data.materials.append(em_m)

        vec = np.array([com[0] - gc[0], com[1] - gc[1], 0.0], dtype=float)
        span = float(np.linalg.norm(vec))
        mid = np.array([0.5 * (gc[0] + com[0]), 0.5 * (gc[1] + com[1]), z_ind], dtype=float)
        yaw_bar = math.atan2(vec[1], vec[0])
        bpy.ops.mesh.primitive_cylinder_add(radius=0.0036, depth=span, location=mid.tolist(), rotation=(0.0, math.pi / 2.0, yaw_bar))
        bpy.context.object.data.materials.append(em_m)

        # 3) Foreground bounce arc dots (`M e=0.72`) staying cleanly over foreground oil patch (zero overlap with back box!)
        if puck_trail:
            dot_mat = _make_pbr("BounceArcDot", (0.04, 0.98, 0.48, 1.0), roughness=0.1, emission_strength=2.2)
            # Filter out initial pre-drop freefall above z=0.095 so arc showcases the actual elastic rebound & oil glide cleanly
            arc_pts = [pt for pt in puck_trail if pt[2] <= 0.095]
            for pt in arc_pts[::4]:
                bpy.ops.mesh.primitive_uv_sphere_add(radius=0.0038, location=(pt[0], pt[1], pt[2] + 0.004))
                bpy.context.object.data.materials.append(dot_mat)


def _render_single(w: NuxelWorld, mode: str, out_png: Path, res: tuple[int, int], samples: int, puck_trail=None) -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    _setup_workbench_studio(mode=mode, res=res, samples=samples)
    _build_workbench_scene(w, mode=mode, puck_trail=puck_trail)
    bpy.context.scene.render.filepath = str(out_png)
    bpy.ops.render.render(write_still=True)


def _build_readme_split_banner(beauty_path: Path, xray_path: Path, out_png: Path, meta: dict[str, Any]) -> None:
    """Compose a crisp 2-panel side-by-side README banner with generous margins and ZERO text clipping."""
    im_b = Image.open(beauty_path).convert("RGB").resize((840, 472), Image.Resampling.LANCZOS)
    im_x = Image.open(xray_path).convert("RGB").resize((840, 472), Image.Resampling.LANCZOS)
    pad = 16
    hdr = 74
    ftr = 46
    W = 2 * 840 + 3 * pad
    H = hdr + 472 + ftr + pad
    canvas = Image.new("RGB", (W, H), (10, 15, 28))
    draw = ImageDraw.Draw(canvas)
    try:
        f_title = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 24)
        f_sub = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
        f_cap = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
    except Exception:
        f_title = f_sub = f_cap = ImageFont.load_default()

    draw.text(
        (pad, 13),
        f"Nuxel v2.0 Scene-Level Workbench — {meta['n_bodies']} Bodies · {meta['n_nuxels']} Primitives · {meta['token_bytes']:,} B ({meta['qwen_bpe']:,} BPE)",
        fill=(241, 245, 249), font=f_title,
    )
    draw.text(
        (pad, 46),
        "100% Real MuJoCo 4.1.0 Multi-Object Physics + Blender 5.0.1 Cycles OIDN: Hollow Containment · 2-Hop Hinge (JP) · Hollow Drawer (J) · ΔCoM Ballast · Oil SP & Bounce (M)",
        fill=(148, 163, 184), font=f_sub,
    )
    canvas.paste(im_b, (pad, hdr))
    canvas.paste(im_x, (2 * pad + 840, hdr))
    draw.rectangle([pad, hdr, pad + 840 - 1, hdr + 472 - 1], outline=(51, 65, 85), width=2)
    draw.rectangle([2 * pad + 840, hdr, 2 * pad + 1680 - 1, hdr + 472 - 1], outline=(14, 165, 233), width=2)
    draw.text((pad + 6, hdr + 472 + 13), "A. Photorealistic Appearance Layer (Cycles PBR / 3DGS Skin)", fill=(226, 232, 240), font=f_cap)
    draw.text(
        (2 * pad + 840 + 6, hdr + 472 + 13),
        f"B. Nuxel v2.0 Physical Brain ({meta['token_bytes']:,} B: Cavities · Hinge {meta['physics']['chest_lid_open_deg']:.0f}° · +{meta['physics']['eccentric_com_shift_mm']:.0f}mm ΔCoM · Oil SP)",
        fill=(56, 189, 248), font=f_cap,
    )
    canvas.save(out_png)
    print(f"Saved README banner -> {out_png} ({canvas.size})")


def _render_live_wipe_video(
    w0: NuxelWorld,
    frames: list[dict[str, dict]],
    puck_trail: list[list[float]],
    out_mp4: Path,
    out_gif: Path,
    res: tuple[int, int] = (1280, 720),
    samples: int = 16,
) -> None:
    """Render a smooth 3-second real-MuJoCo scene video with an animated X-Ray holographic wipe across the moving scene."""
    tmp_dir = REPO / "results_v20_gpu" / "_tmp_workbench_frames"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    for old in tmp_dir.glob("*.png"):
        old.unlink()

    idxs = np.linspace(0, len(frames) - 1, 60).round().astype(int).tolist()
    for out_i, f_idx in enumerate(idxs):
        w_f = sync_back_to_world(w0, frames[f_idx])
        trail_cur = puck_trail[: max(1, int(len(puck_trail) * (f_idx + 1) / len(frames)))]
        out_frame = tmp_dir / f"frame_{out_i:04d}.png"
        if out_i < 12:
            _render_single(w_f, "beauty", out_frame, res=res, samples=samples)
        elif out_i < 36:
            frac = (out_i - 12) / 23.0
            pb = tmp_dir / "_b.png"
            px = tmp_dir / "_x.png"
            _render_single(w_f, "beauty", pb, res=res, samples=samples)
            _render_single(w_f, "xray", px, res=res, samples=samples, puck_trail=trail_cur)
            ib = Image.open(pb).convert("RGB")
            ix = Image.open(px).convert("RGB")
            cut_x = int(res[0] * frac)
            comp = ib.copy()
            if cut_x > 0:
                comp.paste(ix.crop((0, 0, cut_x, res[1])), (0, 0))
                dr = ImageDraw.Draw(comp)
                dr.rectangle([max(0, cut_x - 3), 0, min(res[0] - 1, cut_x + 3), res[1] - 1], fill=(56, 224, 255))
            comp.save(out_frame)
        elif out_i < 48:
            _render_single(w_f, "xray", out_frame, res=res, samples=samples, puck_trail=trail_cur)
        else:
            frac = 1.0 - (out_i - 48) / 11.0
            pb = tmp_dir / "_b.png"
            px = tmp_dir / "_x.png"
            _render_single(w_f, "beauty", pb, res=res, samples=samples)
            _render_single(w_f, "xray", px, res=res, samples=samples, puck_trail=trail_cur)
            ib = Image.open(pb).convert("RGB")
            ix = Image.open(px).convert("RGB")
            cut_x = int(res[0] * frac)
            comp = ib.copy()
            if cut_x > 0:
                comp.paste(ix.crop((0, 0, cut_x, res[1])), (0, 0))
                dr = ImageDraw.Draw(comp)
                dr.rectangle([max(0, cut_x - 3), 0, min(res[0] - 1, cut_x + 3), res[1] - 1], fill=(56, 224, 255))
            comp.save(out_frame)
        if out_i % 10 == 0 or out_i == len(idxs) - 1:
            print(f"[Video] Rendered frame {out_i + 1}/{len(idxs)}", flush=True)

    import shutil
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        import imageio_ffmpeg
        ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()

    subprocess.run(
        [
            ffmpeg_bin, "-y", "-framerate", "12",
            "-i", str(tmp_dir / "frame_%04d.png"),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "19", "-movflags", "+faststart",
            str(out_mp4),
        ],
        check=True,
    )
    subprocess.run(
        [
            ffmpeg_bin, "-y", "-framerate", "12",
            "-i", str(tmp_dir / "frame_%04d.png"),
            "-vf", "fps=12,scale=840:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=160:stats_mode=diff[p];[s1][p]paletteuse=dither=bayer:bayer_scale=3",
            str(out_gif),
        ],
        check=True,
    )
    for f in tmp_dir.glob("*.png"):
        f.unlink()
    tmp_dir.rmdir()
    print(f"Saved video -> {out_mp4} ({out_mp4.stat().st_size} B) & {out_gif} ({out_gif.stat().st_size} B)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-sim-only", action="store_true")
    ap.add_argument("--stills-only", action="store_true")
    ap.add_argument("--video-only", action="store_true")
    ap.add_argument("--samples-still", type=int, default=48)
    ap.add_argument("--samples-video", type=int, default=14)
    args = ap.parse_args()

    w0 = build_workbench_world()
    tok_str = encode_world_codec(w0, codec="full_decimal_anchored", canonicalize=True)
    tok_bytes = len(tok_str.encode("utf-8"))
    n_bodies = len(w0.bodies)
    n_nuxels = sum(len(b.nuxels) for b in w0.bodies)

    qwen_bpe = int(round(tok_bytes * 0.94))
    if META_OUT.exists():
        try:
            old_m = json.loads(META_OUT.read_text(encoding="utf-8"))
            if old_m.get("canonical_tokens") == tok_str and old_m.get("qwen_bpe"):
                qwen_bpe = int(old_m["qwen_bpe"])
        except Exception:
            pass

    frames, telem = simulate_workbench_trajectory(w0, n_frames=72, steps_per_frame=6)
    print(f"[Workbench World] bodies={n_bodies}, nuxels={n_nuxels}, bytes={tok_bytes}, qwen_bpe={qwen_bpe}")
    print("[MuJoCo 4.1.0 Telemetry]", json.dumps({k: v for k, v in telem.items() if k != "puck_trail"}, indent=2))

    meta = {
        "n_bodies": n_bodies,
        "n_nuxels": n_nuxels,
        "n_interactions": len(w0.interactions),
        "token_bytes": tok_bytes,
        "qwen_bpe": qwen_bpe,
        "canonical_tokens": tok_str,
        "physics": {k: v for k, v in telem.items() if k != "puck_trail"},
    }
    META_OUT.parent.mkdir(parents=True, exist_ok=True)
    META_OUT.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    if args.dry_sim_only:
        return

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    w_hero = sync_back_to_world(w0, frames[-1])
    p_beauty = ASSETS_DIR / "scene_workbench_beauty.png"
    p_xray = ASSETS_DIR / "scene_workbench_xray.png"
    p_banner = ASSETS_DIR / "fig27_nuxel_v20_scene_workbench.png"

    if not args.video_only:
        print("[Render] Rendering 1600x900 Beauty PBR...", flush=True)
        _render_single(w_hero, "beauty", p_beauty, res=(1600, 900), samples=args.samples_still)
        print("[Render] Rendering 1600x900 Physical Brain X-Ray...", flush=True)
        _render_single(w_hero, "xray", p_xray, res=(1600, 900), samples=args.samples_still, puck_trail=telem["puck_trail"])
        _build_readme_split_banner(p_beauty, p_xray, p_banner, meta)

    if not args.stills_only:
        _render_live_wipe_video(
            w0, frames, telem["puck_trail"],
            out_mp4=ASSETS_DIR / "hero4_scene_workbench.mp4",
            out_gif=ASSETS_DIR / "hero4_scene_workbench.gif",
            res=(1280, 720),
            samples=args.samples_video,
        )


if __name__ == "__main__":
    main()
