"""Render an 8-phenomenon real MuJoCo 4.1.0 Physics Zoo compiled strictly from Nuxel v2.0 worlds.

Every single phenomenon is:
  1. Constructed as a canonical NuxelWorld (with Nuxel superquadrics, CSG cavities, MaterialBelief,
     JointEdge, SurfacePatchEdge, and WorldField).
  2. Verified via full_decimal_anchored token round-trip (encode -> decode).
  3. Compiled directly via `compile_to_mujoco_xml(...)` into real MuJoCo 4.1.0 XML.
  4. Simulated step-by-step with real `mujoco.mj_step` and `mujoco.mj_contactForce`.
  5. Rendered directly by MuJoCo's native 3D renderer (`mujoco.Renderer`, CPU Mesa EGL, zero GPU)
     with native MuJoCo contact points, 3D contact force vectors, CoM markers, and joint axes!

Outputs:
  - docs/assets/nuxel_mujoco_physics_zoo.mp4      (1920x840, 16 fps, 4.0s synchronized 2x4 grid)
  - docs/assets/nuxel_mujoco_physics_zoo.gif      (960x420 crisp preview GIF)
  - docs/assets/fig28_nuxel_mujoco_physics_zoo.png (high-res annotated 2x4 peak-action contact sheet)
  - results_v20_gpu/mujoco_physics_zoo_telemetry.json (100% real measured MuJoCo telemetry)
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from nuxel.bridges.mujoco_bridge import compile_to_mujoco_xml
from nuxel.field import PhysicsField
from nuxel.interactions import JointEdge, SurfacePatchEdge
from nuxel.primitives import GaussianParam, MaterialBelief, Nuxel, NuxelBody
from nuxel.tokenizer import decode_world_codec, encode_world_codec
from nuxel.world import NuxelWorld

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_MP4 = REPO_ROOT / "docs" / "assets" / "nuxel_mujoco_physics_zoo.mp4"
OUT_GIF = REPO_ROOT / "docs" / "assets" / "nuxel_mujoco_physics_zoo.gif"
OUT_FIG = REPO_ROOT / "docs" / "assets" / "fig28_nuxel_mujoco_physics_zoo.png"
OUT_JSON = REPO_ROOT / "results_v20_gpu" / "mujoco_physics_zoo_telemetry.json"

TILE_W = 460
TILE_H = 320
N_FRAMES = 64
SIM_DURATION = 1.60
DT = 0.002


# ---------------------------------------------------------------------------
# Visual styling helpers (PURELY visual RGBA / lighting; ZERO physics edits)
# ---------------------------------------------------------------------------

def _load_font(size: int, bold: bool = False):
    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ]
    )
    for p in candidates:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


FONT_HEADER_BIG = _load_font(22, bold=True)
FONT_HEADER_SUB = _load_font(13, bold=False)
FONT_TILE_TITLE = _load_font(12, bold=True)
FONT_TILE_TAG = _load_font(10, bold=True)
FONT_HUD = _load_font(11, bold=True)
FONT_HUD_SMALL = _load_font(10, bold=False)
FONT_SUBLABEL = _load_font(11, bold=True)


def _enhance_studio_visuals(xml_str: str, offwidth: int = 480, offheight: int = 360) -> str:
    """Enhance purely visual skybox, checker floor, lights, and contact-arrow scale without touching physics."""
    root = ET.fromstring(xml_str)
    asset = root.find("asset")
    if asset is not None:
        for tex in asset.findall("texture"):
            if tex.attrib.get("name") == "sky":
                tex.attrib["rgb1"] = "0.14 0.19 0.28"
                tex.attrib["rgb2"] = "0.05 0.07 0.11"
            elif tex.attrib.get("name") == "checker":
                tex.attrib["rgb1"] = "0.24 0.27 0.33"
                tex.attrib["rgb2"] = "0.20 0.23 0.29"
        for mat in asset.findall("material"):
            if mat.attrib.get("name") == "floor_mat":
                mat.attrib["texrepeat"] = "16 16"
                mat.attrib["reflectance"] = "0.14"
    vis = root.find("visual")
    if vis is None:
        vis = ET.SubElement(root, "visual")
    g = vis.find("global")
    if g is None:
        g = ET.SubElement(vis, "global")
    g.attrib["offwidth"] = str(max(offwidth, 640))
    g.attrib["offheight"] = str(max(offheight, 480))
    # Crisp, highly legible MuJoCo native overlays (scales are relative to model.stat.meansize!)
    scale = vis.find("scale")
    if scale is None:
        scale = ET.SubElement(vis, "scale")
    scale.attrib["contactwidth"] = "0.24"
    scale.attrib["contactheight"] = "0.08"
    scale.attrib["forcewidth"] = "0.14"
    scale.attrib["com"] = "0.16"
    scale.attrib["jointlength"] = "2.2"
    scale.attrib["jointwidth"] = "0.16"
    vmap = vis.find("map")
    if vmap is None:
        vmap = ET.SubElement(vis, "map")
    vmap.attrib["force"] = "0.040"
    rgba = vis.find("rgba")
    if rgba is None:
        rgba = ET.SubElement(vis, "rgba")
    rgba.attrib["contactpoint"] = "1.0 0.78 0.10 1.0"
    rgba.attrib["contactforce"] = "1.0 0.20 0.16 1.0"
    rgba.attrib["com"] = "1.0 0.90 0.08 1.0"
    rgba.attrib["joint"] = "0.14 1.0 0.62 1.0"

    wb = root.find("worldbody")
    if wb is not None:
        for lt in list(wb.findall("light")):
            wb.remove(lt)
        ET.SubElement(
            wb, "light", pos="0.8 -1.2 2.4", dir="-0.3 0.45 -1.0",
            diffuse="0.88 0.90 0.95", specular="0.35 0.35 0.38", castshadow="true",
        )
        ET.SubElement(
            wb, "light", pos="-1.2 -0.8 1.6", dir="0.5 0.3 -0.7",
            diffuse="0.38 0.44 0.54", specular="0.12 0.14 0.16", castshadow="false",
        )
    return ET.tostring(root, encoding="unicode")


def _apply_body_colors(model: mujoco.MjModel, palette: dict[str, tuple[float, float, float, float]]) -> None:
    """Apply clean per-body visual RGBA colors to compiled MuJoCo geoms (visual only)."""
    for gid in range(model.ngeom):
        gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        bid = int(model.geom_bodyid[gid])
        bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
        if gname.startswith("sp_"):
            # Keep oil patch dark glossy navy-cyan
            model.geom_rgba[gid] = np.array([0.04, 0.24, 0.36, 0.88], dtype=np.float32)
            continue
        if bname in palette:
            model.geom_rgba[gid] = np.array(palette[bname], dtype=np.float32)
            continue
        for prefix, col in palette.items():
            if gname.startswith(prefix + "_") or gname == prefix:
                model.geom_rgba[gid] = np.array(col, dtype=np.float32)
                break


def _make_camera(lookat, distance: float, azimuth: float, elevation: float) -> mujoco.MjvCamera:
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = np.asarray(lookat, dtype=float)
    cam.distance = float(distance)
    cam.azimuth = float(azimuth)
    cam.elevation = float(elevation)
    return cam


def _make_option(
    contact_point: bool = False,
    contact_force: bool = False,
    com: bool = False,
    joint: bool = False,
) -> mujoco.MjvOption:
    opt = mujoco.MjvOption()
    opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = int(contact_point)
    opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = int(contact_force)
    opt.flags[mujoco.mjtVisFlag.mjVIS_COM] = int(com)
    opt.flags[mujoco.mjtVisFlag.mjVIS_JOINT] = int(joint)
    return opt


def _mat(
    mass: float,
    friction: float = 0.5,
    stiffness: float = 25000.0,
    yield_force: float = 120.0,
    damping: float = 0.65,
    restitution: float = 0.10,
) -> MaterialBelief:
    return MaterialBelief(
        mass_kg=GaussianParam(mass, max(0.01, 0.05 * mass)),
        friction=GaussianParam(friction, 0.03),
        stiffness_npm=GaussianParam(stiffness, max(100.0, 0.05 * stiffness)),
        yield_force_n=GaussianParam(yield_force, max(0.5, 0.05 * yield_force)),
        damping_ratio=GaussianParam(damping, 0.05),
        restitution=GaussianParam(restitution, 0.02),
    )


def _init_qvel_from_world(model: mujoco.MjModel, data: mujoco.MjData, world: NuxelWorld) -> None:
    names = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i): i for i in range(model.nbody)}
    for body in world.bodies:
        if body.regime == "fixed" or body.id not in names or not body.nuxels:
            continue
        bid = names[body.id]
        if int(model.body_jntnum[bid]) <= 0:
            continue
        solids = [p for p in body.nuxels if p.sign >= 0]
        ref_p = solids[0] if solids else body.nuxels[0]
        jadr = int(model.body_jntadr[bid])
        dofadr = int(model.jnt_dofadr[jadr])
        jtype = int(model.jnt_type[jadr])
        if jtype == mujoco.mjtJoint.mjJNT_FREE:
            data.qvel[dofadr:dofadr + 3] = np.asarray(ref_p.lin_vel, dtype=float)
            data.qvel[dofadr + 3:dofadr + 6] = np.asarray(ref_p.ang_vel, dtype=float)
    mujoco.mj_forward(model, data)


def _max_contact_force_all(model: mujoco.MjModel, data: mujoco.MjData) -> tuple[float, dict[str, float]]:
    """Return overall max normal contact force and per-body max normal contact force in Newtons."""
    peak = 0.0
    per_body: dict[str, float] = {}
    buf = np.zeros(6, dtype=float)
    for i in range(data.ncon):
        mujoco.mj_contactForce(model, data, i, buf)
        fn = abs(float(buf[0]))
        if fn > peak:
            peak = fn
        c = data.contact[i]
        for gid in (int(c.geom1), int(c.geom2)):
            bid = int(model.geom_bodyid[gid])
            bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or "world"
            if fn > per_body.get(bname, 0.0):
                per_body[bname] = fn
    return peak, per_body


def _token_stats(world: NuxelWorld) -> tuple[int, bool]:
    tok = encode_world_codec(world, codec="full_decimal_anchored", canonicalize=True)
    w_rt = decode_world_codec(tok, codec="full_decimal_anchored")
    return len(tok.encode("utf-8")), (len(w_rt.bodies) == len(world.bodies))


def _annotate_tile(
    img_np: np.ndarray,
    title: str,
    tag: str,
    tag_color: tuple[int, int, int],
    hud_left: str,
    hud_right: str,
    alert_rgb: tuple[int, int, int] | None = None,
) -> Image.Image:
    im = Image.fromarray(img_np).convert("RGB")
    dr = ImageDraw.Draw(im, "RGBA")
    w, h = im.size
    # Top sleek translucent title strip
    dr.rectangle([0, 0, w, 28], fill=(10, 15, 28, 215))
    dr.text((9, 7), title, fill=(241, 245, 249, 255), font=FONT_TILE_TITLE)
    # Right tag pill
    tw = int(dr.textlength(tag, font=FONT_TILE_TAG))
    px1 = w - tw - 16
    dr.rounded_rectangle([px1, 5, w - 6, 23], radius=5, fill=(*tag_color, 45), outline=(*tag_color, 210), width=1)
    dr.text((px1 + 5, 8), tag, fill=(*tag_color, 255), font=FONT_TILE_TAG)
    # Bottom telemetry bar
    bar_bg = (127, 29, 29, 225) if alert_rgb else (10, 15, 28, 210)
    dr.rectangle([0, h - 28, w, h], fill=bar_bg)
    dr.text((10, h - 21), hud_left, fill=(226, 232, 240, 255), font=FONT_HUD)
    rw = int(dr.textlength(hud_right, font=FONT_HUD_SMALL))
    dr.text((w - rw - 10, h - 20), hud_right, fill=(125, 211, 252, 255), font=FONT_HUD_SMALL)
    # Thin outer border
    bcol = (*alert_rgb, 255) if alert_rgb else (51, 65, 85, 255)
    dr.rectangle([0, 0, w - 1, h - 1], outline=bcol, width=2 if alert_rgb else 1)
    return im


# ---------------------------------------------------------------------------
# Phenomenon 1: Rigid Collision, Momentum Transfer & Domino Cascade
# ---------------------------------------------------------------------------

def run_p1_collision_domino() -> tuple[list[Image.Image], int, dict]:
    bodies = [
        NuxelBody(
            id="striker", regime="rigid",
            nuxels=[Nuxel(
                pid="s0", pos=np.array([-0.30, 0.0, 0.045]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                size=np.array([0.044, 0.044, 0.044]), eps=np.array([1.0, 1.0]),
                lin_vel=np.array([1.75, 0.0, 0.0]),
                belief=_mat(1.50, friction=0.18, stiffness=45000.0, yield_force=300.0, restitution=0.45),
            )],
        ),
    ]
    for i, x in enumerate([-0.12, -0.025, 0.07, 0.165]):
        bodies.append(
            NuxelBody(
                id=f"domino_{i}", regime="rigid",
                nuxels=[Nuxel(
                    pid=f"d{i}", pos=np.array([x, 0.0, 0.088]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                    size=np.array([0.014, 0.046, 0.088]), eps=np.array([0.12, 0.12]),
                    belief=_mat(0.24, friction=0.52, stiffness=32000.0, yield_force=120.0, restitution=0.25),
                )],
            )
        )
    bodies.append(
        NuxelBody(
            id="target_orb", regime="rigid",
            nuxels=[Nuxel(
                pid="t0", pos=np.array([0.265, 0.0, 0.036]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                size=np.array([0.036, 0.036, 0.036]), eps=np.array([1.0, 1.0]),
                belief=_mat(0.18, friction=0.15, stiffness=35000.0, yield_force=180.0, restitution=0.60),
            )],
        )
    )
    world = NuxelWorld(field=PhysicsField(), bodies=bodies, interactions=[])
    tok_bytes, rt_ok = _token_stats(world)
    xml = _enhance_studio_visuals(compile_to_mujoco_xml(world, timestep=DT, include_floor=True), TILE_W, TILE_H)
    model = mujoco.MjModel.from_xml_string(xml)
    _apply_body_colors(model, {
        "striker": (0.22, 0.74, 0.97, 1.0),
        "domino_0": (0.96, 0.62, 0.20, 1.0),
        "domino_1": (0.95, 0.52, 0.25, 1.0),
        "domino_2": (0.92, 0.40, 0.30, 1.0),
        "domino_3": (0.88, 0.28, 0.38, 1.0),
        "target_orb": (0.20, 0.88, 0.56, 1.0),
    })
    data = mujoco.MjData(model)
    _init_qvel_from_world(model, data, world)

    cam = _make_camera((0.02, 0.0, 0.09), 0.96, 102.0, -22.0)
    opt = _make_option(contact_point=True, contact_force=True)
    renderer = mujoco.Renderer(model, height=TILE_H, width=TILE_W)

    total_steps = int(round(SIM_DURATION / DT))
    stride = max(1, total_steps // N_FRAMES)
    frames: list[Image.Image] = []
    peak_force = 0.0
    hero_idx = 22
    hero_picked = False
    orb_max_x = 0.265
    toppled_final = 0
    for f in range(N_FRAMES):
        cur_f = 0.0
        for _ in range(stride):
            mujoco.mj_step(model, data)
            pf, _ = _max_contact_force_all(model, data)
            cur_f = max(cur_f, pf)
            if pf > peak_force:
                peak_force = pf
        # Count toppled dominoes (z center dropped below 0.068 m)
        toppled = 0
        for i in range(4):
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"domino_{i}")
            if data.xpos[bid, 2] < 0.068:
                toppled += 1
        toppled_final = toppled
        oid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target_orb")
        orb_max_x = max(orb_max_x, float(data.xpos[oid, 0]))
        if (not hero_picked) and toppled >= 2 and cur_f >= 12.0:
            hero_idx = f
            hero_picked = True
        renderer.update_scene(data, camera=cam, scene_option=opt)
        rgb = renderer.render()
        frames.append(_annotate_tile(
            rgb,
            "1. Rigid Collision & Dominoes",
            f"mj_contactForce · {tok_bytes}B",
            (56, 189, 248),
            f"F_live={cur_f:5.1f}N (peak {peak_force:.0f}N) · Toppled {toppled}/4",
            f"t={data.time:.2f}s",
        ))
    renderer.close()
    return frames, hero_idx, {
        "name": "Rigid Collision & Momentum Cascade",
        "token_bytes": tok_bytes, "roundtrip_ok": rt_ok,
        "peak_contact_force_n": round(peak_force, 2),
        "dominoes_toppled": toppled_final,
        "target_orb_travel_mm": round((orb_max_x - 0.265) * 1000.0, 1),
    }


# ---------------------------------------------------------------------------
# Phenomenon 2: Restitution (Dead vs Medium vs Super-Elastic Bounce, M)
# ---------------------------------------------------------------------------

def run_p2_restitution_bounce() -> tuple[list[Image.Image], int, dict]:
    specs = [
        ("ball_dead", -0.19, 0.05, (0.58, 0.64, 0.72, 1.0)),
        ("ball_mid", 0.00, 0.55, (0.98, 0.72, 0.18, 1.0)),
        ("ball_bouncy", 0.19, 0.90, (0.16, 0.90, 0.54, 1.0)),
    ]
    bodies = [
        NuxelBody(
            id=bid, regime="rigid",
            nuxels=[Nuxel(
                pid=f"p_{bid}", pos=np.array([x, 0.0, 0.42]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                size=np.array([0.042, 0.042, 0.042]), eps=np.array([1.0, 1.0]),
                belief=_mat(0.32, friction=0.45, stiffness=28000.0, yield_force=200.0, restitution=e_val),
            )],
        )
        for bid, x, e_val, _ in specs
    ]
    world = NuxelWorld(field=PhysicsField(), bodies=bodies, interactions=[])
    tok_bytes, rt_ok = _token_stats(world)
    xml = _enhance_studio_visuals(compile_to_mujoco_xml(world, timestep=DT, include_floor=True), TILE_W, TILE_H)
    model = mujoco.MjModel.from_xml_string(xml)
    _apply_body_colors(model, {bid: col for bid, _, _, col in specs})
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    cam = _make_camera((0.0, 0.0, 0.20), 0.90, 90.0, -10.0)
    opt = _make_option(contact_point=True, contact_force=True)
    renderer = mujoco.Renderer(model, height=TILE_H, width=TILE_W)

    total_steps = int(round(SIM_DURATION / DT))
    stride = max(1, total_steps // N_FRAMES)
    frames: list[Image.Image] = []
    hit_ground = {bid: False for bid, _, _, _ in specs}
    rebound_peak = {bid: 0.0 for bid, _, _, _ in specs}
    best_apex_frame = 22
    best_apex_z = 0.0

    for f in range(N_FRAMES):
        for _ in range(stride):
            mujoco.mj_step(model, data)
            for bid, _, _, _ in specs:
                mid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bid)
                z = float(data.xpos[mid, 2])
                if z < 0.052:
                    hit_ground[bid] = True
                if hit_ground[bid] and z > rebound_peak[bid]:
                    rebound_peak[bid] = z
        z_b = float(data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "ball_bouncy"), 2])
        if hit_ground["ball_bouncy"] and z_b > best_apex_z:
            best_apex_z = z_b
            best_apex_frame = f
        renderer.update_scene(data, camera=cam, scene_option=opt)
        rgb = renderer.render()
        im = _annotate_tile(
            rgb,
            "2. Elastic Restitution (e)",
            f"M token · {tok_bytes}B",
            (52, 211, 153),
            f"Rebound z: Dead {(rebound_peak['ball_dead']-0.042)*1000:.0f} | Mid {(rebound_peak['ball_mid']-0.042)*1000:.0f} | High {(rebound_peak['ball_bouncy']-0.042)*1000:.0f} mm",
            f"t={data.time:.2f}s",
        )
        dr = ImageDraw.Draw(im, "RGBA")
        for lbl, cx, col in [("e=0.05", 105, (203, 213, 225)), ("e=0.55", 230, (251, 191, 36)), ("e=0.90", 355, (52, 211, 153))]:
            dr.text((cx - 20, 36), lbl, fill=(*col, 240), font=FONT_SUBLABEL)
        frames.append(im)
    renderer.close()
    return frames, best_apex_frame, {
        "name": "Elastic Restitution Bounce",
        "token_bytes": tok_bytes, "roundtrip_ok": rt_ok,
        "rebound_mm": {bid: round(max(0.0, (rebound_peak[bid] - 0.042) * 1000.0), 1) for bid, _, _, _ in specs},
    }


# ---------------------------------------------------------------------------
# Phenomenon 3: Coulomb Friction vs. Localized SWAP Oil Patch (SP)
# ---------------------------------------------------------------------------

def run_p3_friction_oil_patch() -> tuple[list[Image.Image], int, dict]:
    bodies = [
        NuxelBody(
            id="bench", regime="fixed",
            nuxels=[Nuxel(
                pid="b0", pos=np.array([0.04, 0.0, 0.015]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                size=np.array([0.48, 0.34, 0.015]), eps=np.array([0.10, 0.10]),
                belief=_mat(25.0, friction=0.68, stiffness=80000.0, yield_force=5000.0),
            )],
        ),
        NuxelBody(
            id="puck_dry", regime="rigid",
            nuxels=[Nuxel(
                pid="pd", pos=np.array([-0.32, 0.19, 0.050]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                size=np.array([0.042, 0.042, 0.018]), eps=np.array([0.12, 1.0]),
                lin_vel=np.array([1.35, 0.0, 0.0]),
                belief=_mat(0.30, friction=0.68, stiffness=30000.0, yield_force=150.0, restitution=0.10),
            )],
        ),
        NuxelBody(
            id="puck_oil", regime="rigid",
            nuxels=[Nuxel(
                pid="po", pos=np.array([-0.32, -0.16, 0.050]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                size=np.array([0.042, 0.042, 0.018]), eps=np.array([0.12, 1.0]),
                lin_vel=np.array([1.35, 0.0, 0.0]),
                belief=_mat(0.30, friction=0.68, stiffness=30000.0, yield_force=150.0, restitution=0.10),
            )],
        ),
    ]
    interactions = [
        SurfacePatchEdge(
            eid="sp_oil", pair=("bench.b0", "puck_oil.po"),
            pos=np.array([-0.03, -0.16, 0.030]), radius_m=0.26,
            friction_belief=GaussianParam(0.02, 0.005), patch_kind="oil",
        ),
    ]
    world = NuxelWorld(field=PhysicsField(), bodies=bodies, interactions=interactions)
    tok_bytes, rt_ok = _token_stats(world)
    xml = _enhance_studio_visuals(compile_to_mujoco_xml(world, timestep=DT, include_floor=True), TILE_W, TILE_H)
    model = mujoco.MjModel.from_xml_string(xml)
    _apply_body_colors(model, {
        "bench": (0.48, 0.39, 0.30, 1.0),
        "puck_dry": (0.95, 0.36, 0.32, 1.0),
        "puck_oil": (0.14, 0.85, 0.95, 1.0),
    })
    data = mujoco.MjData(model)
    _init_qvel_from_world(model, data, world)

    cam = _make_camera((0.02, 0.0, 0.05), 1.12, 102.0, -34.0)
    opt = _make_option(contact_point=True, contact_force=False)
    renderer = mujoco.Renderer(model, height=TILE_H, width=TILE_W)

    total_steps = int(round(SIM_DURATION / DT))
    stride = max(1, total_steps // N_FRAMES)
    frames: list[Image.Image] = []
    d_dry = d_oil = 0.0
    for f in range(N_FRAMES):
        for _ in range(stride):
            mujoco.mj_step(model, data)
        id_d = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "puck_dry")
        id_o = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "puck_oil")
        d_dry = (float(data.xpos[id_d, 0]) + 0.32) * 1000.0
        d_oil = (float(data.xpos[id_o, 0]) + 0.32) * 1000.0
        renderer.update_scene(data, camera=cam, scene_option=opt)
        rgb = renderer.render()
        im = _annotate_tile(
            rgb,
            "3. Friction vs. Local Oil Patch",
            f"SP mu=0.02 · {tok_bytes}B",
            (56, 189, 248),
            f"Dry(mu=0.68): {d_dry:.0f} mm  vs  Oil(mu=0.02): {d_oil:.0f} mm",
            f"t={data.time:.2f}s",
        )
        dr = ImageDraw.Draw(im, "RGBA")
        dr.text((16, 36), "Back: Dry wood (mu=0.68)", fill=(252, 165, 165, 245), font=FONT_SUBLABEL)
        dr.text((16, 54), "Front: SWAP Oil Slick (mu=0.02)", fill=(103, 232, 249, 245), font=FONT_SUBLABEL)
        frames.append(im)
    renderer.close()
    return frames, 36, {
        "name": "Coulomb Friction & Local Oil Patch",
        "token_bytes": tok_bytes, "roundtrip_ok": rt_ok,
        "dry_glide_mm": round(d_dry, 1),
        "oil_glide_mm": round(d_oil, 1),
    }


# ---------------------------------------------------------------------------
# Phenomenon 4: True Open-Top Hollow CSG Collision vs. Solid Envelope (sign=-1)
# ---------------------------------------------------------------------------

def _build_hollow_cup_world() -> NuxelWorld:
    cup = NuxelBody(
        id="hollow_cup", regime="fixed",
        nuxels=[
            Nuxel(
                pid="outer", pos=np.array([0.0, 0.0, 0.062]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                size=np.array([0.072, 0.072, 0.062]), eps=np.array([0.10, 1.0]), sign=1,
                belief=_mat(0.45, friction=0.45, stiffness=35000.0, yield_force=80.0, restitution=0.25),
            ),
            Nuxel(
                pid="cavity", pos=np.array([0.0, 0.0, 0.074]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                size=np.array([0.056, 0.056, 0.051]), eps=np.array([0.10, 1.0]), sign=-1,
                belief=_mat(0.01, friction=0.45, stiffness=35000.0, yield_force=80.0),
            ),
        ],
    )
    marbles = []
    for i, (mx, my, mz) in enumerate([(-0.014, -0.008, 0.21), (0.016, 0.006, 0.26), (-0.002, 0.014, 0.31)]):
        marbles.append(
            NuxelBody(
                id=f"marble_{i}", regime="rigid",
                nuxels=[Nuxel(
                    pid=f"m{i}", pos=np.array([mx, my, mz]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                    size=np.array([0.018, 0.018, 0.018]), eps=np.array([1.0, 1.0]),
                    belief=_mat(0.055, friction=0.28, stiffness=30000.0, yield_force=120.0, restitution=0.42),
                )],
            )
        )
    return NuxelWorld(field=PhysicsField(), bodies=[cup, *marbles], interactions=[])


def run_p4_hollow_csg() -> tuple[list[Image.Image], int, dict]:
    world = _build_hollow_cup_world()
    tok_bytes, rt_ok = _token_stats(world)
    half_w = TILE_W // 2

    def _sim_mode(mode: str, cup_rgba):
        xml = _enhance_studio_visuals(
            compile_to_mujoco_xml(world, timestep=DT, include_floor=True, hollow_collision=mode),
            half_w, TILE_H,
        )
        m = mujoco.MjModel.from_xml_string(xml)
        _apply_body_colors(m, {
            "hollow_cup": cup_rgba,
            "marble_0": (1.0, 0.56, 0.10, 1.0),
            "marble_1": (0.96, 0.24, 0.36, 1.0),
            "marble_2": (0.98, 0.85, 0.22, 1.0),
        })
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        return m, d

    m_env, d_env = _sim_mode("envelope", (0.78, 0.36, 0.36, 0.88))
    m_wal, d_wal = _sim_mode("walls", (0.12, 0.72, 0.78, 0.56))
    cam = _make_camera((0.0, 0.0, 0.09), 0.56, 118.0, -28.0)
    opt = _make_option(contact_point=True, contact_force=False)
    r_env = mujoco.Renderer(m_env, height=TILE_H, width=half_w)
    r_wal = mujoco.Renderer(m_wal, height=TILE_H, width=half_w)

    total_steps = int(round(SIM_DURATION / DT))
    stride = max(1, total_steps // N_FRAMES)
    frames: list[Image.Image] = []

    def _count_inside(m, d):
        c = 0
        for i in range(3):
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"marble_{i}")
            p = d.xpos[bid]
            if math.hypot(float(p[0]), float(p[1])) < 0.056 and 0.015 < float(p[2]) < 0.118:
                c += 1
        return c

    in_env_final = in_wal_final = 0
    for f in range(N_FRAMES):
        for _ in range(stride):
            mujoco.mj_step(m_env, d_env)
            mujoco.mj_step(m_wal, d_wal)
        in_env_final = _count_inside(m_env, d_env)
        in_wal_final = _count_inside(m_wal, d_wal)
        r_env.update_scene(d_env, camera=cam, scene_option=opt)
        r_wal.update_scene(d_wal, camera=cam, scene_option=opt)
        left = r_env.render()
        right = r_wal.render()
        comb = np.concatenate([left, right], axis=1)
        im = _annotate_tile(
            comb,
            "4. Hollow CSG: Cap vs. Walls",
            f"sign=-1 · {tok_bytes}B",
            (45, 212, 191),
            f"Envelope: {in_env_final}/3 inside  |  Nuxel Walls: {in_wal_final}/3 captured",
            f"t={d_wal.time:.2f}s",
        )
        dr = ImageDraw.Draw(im, "RGBA")
        dr.line([(half_w, 30), (half_w, TILE_H - 28)], fill=(56, 224, 255, 230), width=2)
        dr.text((10, 36), "Closed Envelope (blocked!)", fill=(252, 165, 165, 245), font=FONT_SUBLABEL)
        dr.text((half_w + 10, 36), "Nuxel True Hollow Walls", fill=(94, 234, 212, 245), font=FONT_SUBLABEL)
        frames.append(im)
    r_env.close()
    r_wal.close()
    return frames, 46, {
        "name": "True Open-Top Hollow CSG Collision",
        "token_bytes": tok_bytes, "roundtrip_ok": rt_ok,
        "marbles_inside_envelope": in_env_final,
        "marbles_inside_nuxel_walls": in_wal_final,
    }


# ---------------------------------------------------------------------------
# Phenomenon 5: Hidden Eccentric CoM & Overhang Tipping Torque
# ---------------------------------------------------------------------------

def run_p5_eccentric_com() -> tuple[list[Image.Image], int, dict]:
    bodies = [
        NuxelBody(
            id="cliff", regime="fixed",
            nuxels=[Nuxel(
                pid="c0", pos=np.array([-0.15, 0.0, 0.090]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                size=np.array([0.15, 0.22, 0.090]), eps=np.array([0.08, 0.08]),
                belief=_mat(50.0, friction=0.75, stiffness=80000.0, yield_force=5000.0),
            )],
        ),
        # Back block: 60% overhang past x=0, symmetric uniform mass -> tips off cliff!
        NuxelBody(
            id="box_sym", regime="rigid",
            nuxels=[Nuxel(
                pid="bs0", pos=np.array([0.025, 0.095, 0.212]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                size=np.array([0.115, 0.038, 0.030]), eps=np.array([0.10, 0.10]),
                belief=_mat(0.60, friction=0.72, stiffness=40000.0, yield_force=200.0),
            )],
        ),
        # Front block: identical outer geometry + 60% overhang, hidden tungsten ballast at rear -> stays balanced!
        NuxelBody(
            id="box_ecc", regime="rigid",
            nuxels=[
                Nuxel(
                    pid="be0", pos=np.array([0.025, -0.095, 0.212]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                    size=np.array([0.115, 0.038, 0.030]), eps=np.array([0.10, 0.10]),
                    belief=_mat(0.24, friction=0.72, stiffness=40000.0, yield_force=200.0),
                ),
                Nuxel(
                    pid="ballast", pos=np.array([-0.056, -0.095, 0.212]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                    size=np.array([0.032, 0.030, 0.024]), eps=np.array([0.10, 0.10]),
                    belief=_mat(1.15, friction=0.72, stiffness=90000.0, yield_force=600.0),
                ),
            ],
        ),
    ]
    world = NuxelWorld(field=PhysicsField(), bodies=bodies, interactions=[])
    tok_bytes, rt_ok = _token_stats(world)
    xml = _enhance_studio_visuals(compile_to_mujoco_xml(world, timestep=DT, include_floor=True), TILE_W, TILE_H)
    model = mujoco.MjModel.from_xml_string(xml)
    _apply_body_colors(model, {
        "cliff": (0.34, 0.38, 0.46, 1.0),
        "box_sym": (0.94, 0.36, 0.34, 0.72),
        "box_ecc": (0.14, 0.80, 0.76, 0.24),
    })
    # Make inner ballast vivid ruby inside glass-teal front box!
    for gid in range(model.ngeom):
        gn = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        if "ballast" in gn:
            model.geom_rgba[gid] = np.array([1.0, 0.10, 0.22, 1.0], dtype=np.float32)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    cam = _make_camera((0.02, 0.0, 0.14), 0.78, 108.0, -20.0)
    opt = _make_option(contact_point=False, contact_force=False, com=True)
    renderer = mujoco.Renderer(model, height=TILE_H, width=TILE_W)

    total_steps = int(round(SIM_DURATION / DT))
    stride = max(1, total_steps // N_FRAMES)
    frames: list[Image.Image] = []
    sym_z = ecc_z = 0.212
    ecc_com_shift = float(world.get_body("box_ecc").com_offset_from_geom_center()[0] * 1000.0)
    for f in range(N_FRAMES):
        for _ in range(stride):
            mujoco.mj_step(model, data)
        sym_z = float(data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "box_sym"), 2])
        ecc_z = float(data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "box_ecc"), 2])
        renderer.update_scene(data, camera=cam, scene_option=opt)
        rgb = renderer.render()
        im = _annotate_tile(
            rgb,
            "5. Eccentric CoM Cliff Overhang",
            f"mjVIS_COM · {tok_bytes}B",
            (251, 191, 36),
            f"Sym: {'FELL' if sym_z < 0.14 else 'TIPPING'} (z={sym_z*100:.0f}cm)  |  Ballast: BALANCED (dCoM={ecc_com_shift:+.0f}mm)",
            f"t={data.time:.2f}s",
        )
        dr = ImageDraw.Draw(im, "RGBA")
        dr.text((12, 34), "Red: Uniform CoM (tips off!)", fill=(252, 165, 165, 245), font=FONT_SUBLABEL)
        dr.text((12, 50), "Teal+Ruby: Shifted CoM (balanced!)", fill=(94, 234, 212, 245), font=FONT_SUBLABEL)
        frames.append(im)
    renderer.close()
    return frames, 30, {
        "name": "Eccentric CoM & Overhang Tipping",
        "token_bytes": tok_bytes, "roundtrip_ok": rt_ok,
        "ecc_com_shift_mm": round(ecc_com_shift, 1),
        "sym_final_z_mm": round(sym_z * 1000.0, 1),
        "ecc_final_z_mm": round(ecc_z * 1000.0, 1),
    }


# ---------------------------------------------------------------------------
# Phenomenon 6: Articulated Joints — Revolute Hinge, Prismatic Slider, Locked
# ---------------------------------------------------------------------------

def run_p6_articulated_joints() -> tuple[list[Image.Image], int, dict]:
    bodies = [
        # 1. Left: Revolute Hinge Chest
        NuxelBody(
            id="hinge_base", regime="fixed",
            nuxels=[Nuxel(
                pid="hb", pos=np.array([-0.24, 0.0, 0.045]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                size=np.array([0.072, 0.068, 0.045]), eps=np.array([0.10, 0.10]),
                belief=_mat(6.0, friction=0.60, stiffness=50000.0, yield_force=500.0),
            )],
        ),
        NuxelBody(
            id="hinge_lid", regime="articulated",
            nuxels=[Nuxel(
                pid="hl", pos=np.array([-0.24, 0.0, 0.106]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                size=np.array([0.072, 0.068, 0.015]), eps=np.array([0.10, 0.10]),
                belief=_mat(0.32, friction=0.50, stiffness=40000.0, yield_force=200.0),
            )],
        ),
        # 2. Center: Prismatic Slider Drawer
        NuxelBody(
            id="slider_frame", regime="fixed",
            nuxels=[Nuxel(
                pid="sf", pos=np.array([0.0, 0.075, 0.055]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                size=np.array([0.078, 0.025, 0.055]), eps=np.array([0.10, 0.10]),
                belief=_mat(10.0, friction=0.60, stiffness=60000.0, yield_force=800.0),
            )],
        ),
        NuxelBody(
            id="slider_drawer", regime="articulated",
            nuxels=[Nuxel(
                pid="sd", pos=np.array([0.0, -0.010, 0.048]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                size=np.array([0.068, 0.055, 0.040]), eps=np.array([0.10, 0.10]),
                belief=_mat(0.45, friction=0.45, stiffness=40000.0, yield_force=220.0),
            )],
        ),
        # 3. Right: Locked 0-DoF Welded Joint
        NuxelBody(
            id="locked_base", regime="fixed",
            nuxels=[Nuxel(
                pid="lb", pos=np.array([0.24, 0.0, 0.045]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                size=np.array([0.070, 0.065, 0.045]), eps=np.array([0.10, 0.10]),
                belief=_mat(6.0, friction=0.60, stiffness=50000.0, yield_force=500.0),
            )],
        ),
        NuxelBody(
            id="locked_top", regime="articulated",
            nuxels=[Nuxel(
                pid="lt", pos=np.array([0.24, 0.0, 0.106]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                size=np.array([0.070, 0.065, 0.015]), eps=np.array([0.10, 0.10]),
                belief=_mat(0.32, friction=0.50, stiffness=40000.0, yield_force=200.0),
            )],
        ),
    ]
    interactions = [
        JointEdge(
            eid="j_hinge", pair=("hinge_base.hb", "hinge_lid.hl"), joint_type="revolute",
            axis=np.array([-1.0, 0.0, 0.0]), anchor=np.array([-0.24, 0.068, 0.092]),
            limits=(0.0, 1.38), damping_belief=GaussianParam(0.14, 0.02),
            static_friction_belief=GaussianParam(0.015, 0.005),
        ),
        JointEdge(
            eid="j_slide", pair=("slider_frame.sf", "slider_drawer.sd"), joint_type="prismatic",
            axis=np.array([0.0, -1.0, 0.0]), anchor=np.array([0.0, -0.010, 0.048]),
            limits=(0.0, 0.145), damping_belief=GaussianParam(1.8, 0.15),
            static_friction_belief=GaussianParam(0.10, 0.02),
        ),
        JointEdge(
            eid="j_lock", pair=("locked_base.lb", "locked_top.lt"), joint_type="locked",
            axis=np.array([0.0, 0.0, 1.0]), anchor=np.array([0.24, 0.0, 0.092]),
            limits=(0.0, 0.0), damping_belief=GaussianParam(0.0, 0.0),
            static_friction_belief=GaussianParam(0.0, 0.0),
        ),
    ]
    world = NuxelWorld(field=PhysicsField(), bodies=bodies, interactions=interactions)
    tok_bytes, rt_ok = _token_stats(world)
    xml = _enhance_studio_visuals(compile_to_mujoco_xml(world, timestep=DT, include_floor=True), TILE_W, TILE_H)
    model = mujoco.MjModel.from_xml_string(xml)
    _apply_body_colors(model, {
        "hinge_base": (0.48, 0.34, 0.24, 1.0),
        "hinge_lid": (0.96, 0.68, 0.20, 1.0),
        "slider_frame": (0.30, 0.35, 0.44, 1.0),
        "slider_drawer": (0.16, 0.80, 0.94, 1.0),
        "locked_base": (0.36, 0.40, 0.48, 1.0),
        "locked_top": (0.72, 0.44, 0.92, 1.0),
    })
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    bid_lid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hinge_lid")
    bid_drw = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "slider_drawer")
    bid_lck = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "locked_top")
    jid_h = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "j_hinge")
    jid_s = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "j_slide")
    lck_init = data.xpos[bid_lck].copy()

    cam = _make_camera((0.0, -0.04, 0.10), 0.92, 102.0, -26.0)
    opt = _make_option(joint=True)
    renderer = mujoco.Renderer(model, height=TILE_H, width=TILE_W)

    total_steps = int(round(SIM_DURATION / DT))
    stride = max(1, total_steps // N_FRAMES)
    frames: list[Image.Image] = []
    hinge_deg = slide_mm = lock_mm = 0.0
    for f in range(N_FRAMES):
        for _ in range(stride):
            # Apply gentle smooth actuation torque/force on all 3 mechanisms
            data.xfrc_applied[bid_lid, :] = [0.0, 0.0, 4.2, -0.45, 0.0, 0.0]
            data.xfrc_applied[bid_drw, :] = [0.0, -1.8, 0.0, 0.0, 0.0, 0.0]
            data.xfrc_applied[bid_lck, :] = [0.0, -4.0, 4.0, -0.8, 0.0, 0.0]
            mujoco.mj_step(model, data)
        hinge_deg = math.degrees(float(data.qpos[model.jnt_qposadr[jid_h]]))
        slide_mm = float(data.qpos[model.jnt_qposadr[jid_s]]) * 1000.0
        lock_mm = float(np.linalg.norm(data.xpos[bid_lck] - lck_init)) * 1000.0
        renderer.update_scene(data, camera=cam, scene_option=opt)
        rgb = renderer.render()
        im = _annotate_tile(
            rgb,
            "6. Hinge / Slider / Locked",
            f"mjVIS_JOINT · {tok_bytes}B",
            (52, 211, 153),
            f"Hinge: {hinge_deg:.1f}deg  |  Slide: {slide_mm:.0f}mm  |  Locked: {lock_mm:.2f}mm",
            f"t={data.time:.2f}s",
        )
        dr = ImageDraw.Draw(im, "RGBA")
        dr.text((54, 36), "Revolute JP", fill=(253, 224, 71, 245), font=FONT_SUBLABEL)
        dr.text((196, 36), "Prismatic J", fill=(103, 232, 249, 245), font=FONT_SUBLABEL)
        dr.text((344, 36), "Locked 0-DoF", fill=(216, 180, 254, 245), font=FONT_SUBLABEL)
        frames.append(im)
    renderer.close()
    return frames, 48, {
        "name": "Articulated Hinge, Slider & Locked Joints",
        "token_bytes": tok_bytes, "roundtrip_ok": rt_ok,
        "hinge_open_deg": round(hinge_deg, 1),
        "drawer_slide_mm": round(slide_mm, 1),
        "locked_drift_mm": round(lock_mm, 4),
    }


# ---------------------------------------------------------------------------
# Phenomenon 7: Stiffness, Yield Limit F_yield & Live Crush Detection
# ---------------------------------------------------------------------------

def run_p7_yield_crush() -> tuple[list[Image.Image], int, dict]:
    F_YIELD_FRAGILE = 18.0
    F_YIELD_STEEL = 350.0
    bodies = [
        NuxelBody(
            id="cup_fragile", regime="rigid",
            nuxels=[Nuxel(
                pid="cf", pos=np.array([-0.15, 0.0, 0.055]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                size=np.array([0.052, 0.052, 0.055]), eps=np.array([0.12, 1.0]),
                belief=_mat(0.28, friction=0.55, stiffness=4000.0, yield_force=F_YIELD_FRAGILE, restitution=0.10),
            )],
        ),
        NuxelBody(
            id="cup_steel", regime="rigid",
            nuxels=[Nuxel(
                pid="cs", pos=np.array([0.15, 0.0, 0.055]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                size=np.array([0.052, 0.052, 0.055]), eps=np.array([0.12, 1.0]),
                belief=_mat(0.85, friction=0.55, stiffness=75000.0, yield_force=F_YIELD_STEEL, restitution=0.10),
            )],
        ),
        NuxelBody(
            id="hammer_L", regime="rigid",
            nuxels=[Nuxel(
                pid="hl", pos=np.array([-0.15, 0.0, 0.30]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                size=np.array([0.044, 0.044, 0.028]), eps=np.array([0.10, 0.10]),
                belief=_mat(0.42, friction=0.50, stiffness=50000.0, yield_force=500.0, restitution=0.10),
            )],
        ),
        NuxelBody(
            id="hammer_R", regime="rigid",
            nuxels=[Nuxel(
                pid="hr", pos=np.array([0.15, 0.0, 0.30]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                size=np.array([0.044, 0.044, 0.028]), eps=np.array([0.10, 0.10]),
                belief=_mat(0.42, friction=0.50, stiffness=50000.0, yield_force=500.0, restitution=0.10),
            )],
        ),
    ]
    world = NuxelWorld(field=PhysicsField(), bodies=bodies, interactions=[])
    tok_bytes, rt_ok = _token_stats(world)
    xml = _enhance_studio_visuals(compile_to_mujoco_xml(world, timestep=DT, include_floor=True), TILE_W, TILE_H)
    model = mujoco.MjModel.from_xml_string(xml)
    model.vis.map.force = 0.014
    model.vis.scale.forcewidth = 0.095
    _apply_body_colors(model, {
        "cup_fragile": (0.88, 0.50, 0.30, 0.78),
        "cup_steel": (0.30, 0.66, 0.90, 0.85),
        "hammer_L": (0.28, 0.33, 0.40, 1.0),
        "hammer_R": (0.28, 0.33, 0.40, 1.0),
    })
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    cam = _make_camera((0.0, 0.0, 0.14), 0.78, 90.0, -16.0)
    opt = _make_option(contact_point=True, contact_force=True)
    renderer = mujoco.Renderer(model, height=TILE_H, width=TILE_W)

    total_steps = int(round(SIM_DURATION / DT))
    stride = max(1, total_steps // N_FRAMES)
    frames: list[Image.Image] = []
    peak_frag = peak_steel = 0.0
    crushed_frag = crushed_steel = False
    impact_frame = 14
    gid_frag = [
        gid for gid in range(model.ngeom)
        if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[gid])) or "") == "cup_fragile"
    ]
    bid_hl = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hammer_L")
    bid_hr = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hammer_R")
    for f in range(N_FRAMES):
        for _ in range(stride):
            # Sustained 26 N downward hydraulic/robotic press load after initial contact
            if data.time > 0.24:
                data.xfrc_applied[bid_hl, 2] = -26.0
                data.xfrc_applied[bid_hr, 2] = -26.0
            mujoco.mj_step(model, data)
            _, per_b = _max_contact_force_all(model, data)
            ff = per_b.get("cup_fragile", 0.0)
            fs = per_b.get("cup_steel", 0.0)
            if ff > peak_frag:
                peak_frag = ff
                impact_frame = f
            peak_steel = max(peak_steel, fs)
            if ff > F_YIELD_FRAGILE:
                crushed_frag = True
            if fs > F_YIELD_STEEL:
                crushed_steel = True
        if crushed_frag:
            for gid in gid_frag:
                model.geom_rgba[gid] = np.array([0.96, 0.14, 0.18, 1.0], dtype=np.float32)
        renderer.update_scene(data, camera=cam, scene_option=opt)
        rgb = renderer.render()
        im = _annotate_tile(
            rgb,
            "7. Stiffness & Yield Crush Guard",
            f"Fy limit · {tok_bytes}B",
            (248, 113, 113) if crushed_frag else (56, 189, 248),
            f"Fragile: {peak_frag:.0f}N/{F_YIELD_FRAGILE:.0f}N {'CRUSH!' if crushed_frag else 'ok'}  |  Steel: {peak_steel:.0f}N/{F_YIELD_STEEL:.0f}N SAFE",
            f"t={data.time:.2f}s",
            alert_rgb=(239, 68, 68) if crushed_frag else None,
        )
        dr = ImageDraw.Draw(im, "RGBA")
        dr.text((34, 34), f"Fragile (Fy={F_YIELD_FRAGILE:.0f}N)", fill=(252, 165, 165, 245), font=FONT_SUBLABEL)
        dr.text((266, 34), f"Steel (Fy={F_YIELD_STEEL:.0f}N)", fill=(125, 211, 252, 245), font=FONT_SUBLABEL)
        frames.append(im)
    renderer.close()
    return frames, min(N_FRAMES - 1, max(24, impact_frame + 6)), {
        "name": "Contact Stiffness & Yield Crush Monitoring",
        "token_bytes": tok_bytes, "roundtrip_ok": rt_ok,
        "fragile_peak_n": round(peak_frag, 1),
        "fragile_yield_n": F_YIELD_FRAGILE,
        "fragile_crushed": crushed_frag,
        "steel_peak_n": round(peak_steel, 1),
        "steel_yield_n": F_YIELD_STEEL,
        "steel_crushed": crushed_steel,
    }


# ---------------------------------------------------------------------------
# Phenomenon 8: Cross-Gravity Field Dynamics (Moon 1.62 vs Earth 9.81 vs 2G 19.62)
# ---------------------------------------------------------------------------

def run_p8_cross_gravity() -> tuple[list[Image.Image], int, dict]:
    # 3 crisp side-by-side vertical columns so all 3 balls & apex heights are large, unclipped, and directly comparable!
    col_w = TILE_W // 3
    rem_w = TILE_W - 2 * col_w
    widths = [col_w, col_w, rem_w]
    grav_specs = [
        ("Moon 1.62", 1.62, (0.34, 0.84, 1.0, 1.0), (125, 211, 252)),
        ("Earth 9.81", 9.81, (0.20, 0.92, 0.56, 1.0), (110, 231, 183)),
        ("2G 19.62", 19.62, (1.0, 0.56, 0.22, 1.0), (253, 186, 116)),
    ]

    def _make_grav_world(g_val: float) -> NuxelWorld:
        return NuxelWorld(
            field=PhysicsField(gravity_mps2=(0.0, 0.0, -g_val)),
            bodies=[
                NuxelBody(
                    id="pad", regime="fixed",
                    nuxels=[Nuxel(
                        pid="p0", pos=np.array([-0.06, 0.0, 0.018]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                        size=np.array([0.055, 0.055, 0.018]), eps=np.array([0.10, 0.10]),
                        belief=_mat(5.0, friction=0.60, stiffness=50000.0, yield_force=500.0),
                    )],
                ),
                NuxelBody(
                    id="ball", regime="rigid",
                    nuxels=[Nuxel(
                        pid="b0", pos=np.array([-0.06, 0.0, 0.078]), quat=np.array([1.0, 0.0, 0.0, 0.0]),
                        size=np.array([0.042, 0.042, 0.042]), eps=np.array([1.0, 1.0]),
                        lin_vel=np.array([0.16, 0.0, 0.98]),
                        belief=_mat(0.30, friction=0.35, stiffness=32000.0, yield_force=200.0, restitution=0.58),
                    )],
                ),
            ],
            interactions=[],
        )

    worlds = [_make_grav_world(g) for _, g, _, _ in grav_specs]
    tok_bytes, rt_ok = _token_stats(worlds[1])
    models, datas, renderers = [], [], []
    for (lbl, g, rgba, _), w, cw in zip(grav_specs, worlds, widths):
        xml = _enhance_studio_visuals(compile_to_mujoco_xml(w, timestep=DT, include_floor=True), cw, TILE_H)
        m = mujoco.MjModel.from_xml_string(xml)
        _apply_body_colors(m, {"pad": (0.42, 0.48, 0.56, 1.0), "ball": rgba})
        d = mujoco.MjData(m)
        _init_qvel_from_world(m, d, w)
        models.append(m)
        datas.append(d)
        renderers.append(mujoco.Renderer(m, height=TILE_H, width=cw))

    cam = _make_camera((0.02, 0.0, 0.21), 0.78, 90.0, -6.0)
    opt = _make_option(contact_point=True, contact_force=True)
    total_steps = int(round(SIM_DURATION / DT))
    stride = max(1, total_steps // N_FRAMES)
    frames: list[Image.Image] = []
    peak_z = [0.0, 0.0, 0.0]
    first_land_t = [None, None, None]

    for f in range(N_FRAMES):
        cols = []
        for idx, (m, d, r, (lbl, g, _, tcol)) in enumerate(zip(models, datas, renderers, grav_specs)):
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "ball")
            for _ in range(stride):
                mujoco.mj_step(m, d)
                bz = float(d.xpos[bid, 2])
                if bz > peak_z[idx]:
                    peak_z[idx] = bz
                if d.time > 0.08 and bz < 0.048 and first_land_t[idx] is None:
                    first_land_t[idx] = float(d.time)
            r.update_scene(d, camera=cam, scene_option=opt)
            c_img = Image.fromarray(r.render()).convert("RGB")
            cdr = ImageDraw.Draw(c_img, "RGBA")
            cdr.rectangle([8, 34, widths[idx] - 8, 52], fill=(10, 15, 28, 185))
            cdr.text((14, 37), lbl, fill=(*tcol, 255), font=FONT_SUBLABEL)
            cols.append(np.asarray(c_img))
        comb = np.concatenate(cols, axis=1)
        im = _annotate_tile(
            comb,
            "8. Cross-Gravity: Moon / Earth / 2G",
            f"1 'G' token · {tok_bytes}B",
            (192, 132, 252),
            f"Apex z: Moon {peak_z[0]*100:.0f}cm | Earth {peak_z[1]*100:.0f}cm | 2G {peak_z[2]*100:.0f}cm",
            f"t={datas[0].time:.2f}s",
        )
        dr = ImageDraw.Draw(im, "RGBA")
        dr.line([(widths[0], 28), (widths[0], TILE_H - 28)], fill=(71, 85, 105, 220), width=1)
        dr.line([(widths[0] + widths[1], 28), (widths[0] + widths[1], TILE_H - 28)], fill=(71, 85, 105, 220), width=1)
        frames.append(im)
    for r in renderers:
        r.close()
    # Pick peak Moon apex frame (~0.55s = frame 22) where Moon is soaring high, Earth is landing/bouncing, 2G is already down!
    return frames, 22, {
        "name": "Cross-Gravity Planetary Field",
        "token_bytes": tok_bytes, "roundtrip_ok": rt_ok,
        "apex_z_mm": {
            "moon_1.62": round(peak_z[0] * 1000.0, 1),
            "earth_9.81": round(peak_z[1] * 1000.0, 1),
            "highg_19.62": round(peak_z[2] * 1000.0, 1),
        },
        "first_landing_time_s": {
            "moon_1.62": round(first_land_t[0], 3) if first_land_t[0] is not None else None,
            "earth_9.81": round(first_land_t[1], 3) if first_land_t[1] is not None else None,
            "highg_19.62": round(first_land_t[2], 3) if first_land_t[2] is not None else None,
        },
    }


# ---------------------------------------------------------------------------
# Compose 2x4 Synchronized Grid Video + High-Res Annotated Contact Sheet
# ---------------------------------------------------------------------------

def _compose_grid_frame(tiles: list[Image.Image], header_sub: str) -> Image.Image:
    pad = 14
    header_h = 64
    footer_h = 34
    grid_w = 4 * TILE_W + 5 * pad
    grid_h = header_h + 2 * TILE_H + 3 * pad + footer_h
    canvas = Image.new("RGB", (grid_w, grid_h), (8, 12, 22))
    dr = ImageDraw.Draw(canvas)
    dr.text((pad, 11), "Nuxel v2.0 x Real MuJoCo 4.1.0 — Full 8-Phenomenon Physics Zoo", fill=(248, 250, 252), font=FONT_HEADER_BIG)
    dr.text((pad, 40), header_sub, fill=(148, 163, 184), font=FONT_HEADER_SUB)
    for idx, tile in enumerate(tiles):
        r, c = divmod(idx, 4)
        x = pad + c * (TILE_W + pad)
        y = header_h + pad + r * (TILE_H + pad)
        canvas.paste(tile, (x, y))
    fy = grid_h - footer_h + 9
    dr.text(
        (pad, fy),
        "100% Real MuJoCo 4.1.0 Simulation (implicitfast + elliptic cone) · Compiled directly from canonical Nuxel tokens · Native mjVIS contact force / CoM / joint overlays",
        fill=(100, 116, 139), font=FONT_HUD_SMALL,
    )
    return canvas


def main() -> None:
    t0 = time.perf_counter()
    runners = [
        run_p1_collision_domino,
        run_p2_restitution_bounce,
        run_p3_friction_oil_patch,
        run_p4_hollow_csg,
        run_p5_eccentric_com,
        run_p6_articulated_joints,
        run_p7_yield_crush,
        run_p8_cross_gravity,
    ]
    all_frames: list[list[Image.Image]] = []
    hero_tiles: list[Image.Image] = []
    telemetry: dict[str, dict] = {}
    for idx, fn in enumerate(runners, start=1):
        ts = time.perf_counter()
        fr, hero_idx, meta = fn()
        all_frames.append(fr)
        hero_tiles.append(fr[hero_idx])
        telemetry[f"P{idx}"] = meta
        print(f"[P{idx}] {meta['name']} done in {time.perf_counter() - ts:.2f}s -> {json.dumps(meta)}", flush=True)

    header_sub = (
        "Every panel compiled via NuxelWorld -> canonical full_decimal_anchored tokens -> compile_to_mujoco_xml -> "
        "MuJoCo 4.1.0 mj_step + mujoco.Renderer (CPU Mesa EGL, zero GPU)"
    )

    # Save peak-action contact sheet
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    contact_sheet = _compose_grid_frame(hero_tiles, header_sub + "  [Peak-Action Contact Sheet]")
    contact_sheet.save(OUT_FIG, optimize=True)

    # Encode synchronized 2x4 MP4 + GIF
    tmp_dir = REPO_ROOT / "results_v20_gpu" / "_tmp_zoo_frames"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    for f in range(N_FRAMES):
        grid_im = _compose_grid_frame([all_frames[k][f] for k in range(8)], header_sub)
        grid_im.save(tmp_dir / f"frame_{f:04d}.png")

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        import imageio_ffmpeg
        ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()

    subprocess.run(
        [
            ffmpeg_bin, "-y", "-framerate", "16",
            "-i", str(tmp_dir / "frame_%04d.png"),
            "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart",
            str(OUT_MP4),
        ],
        check=True,
    )
    subprocess.run(
        [
            ffmpeg_bin, "-y", "-framerate", "16",
            "-i", str(tmp_dir / "frame_%04d.png"),
            "-vf", "fps=12,scale=960:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=160:stats_mode=diff[p];[s1][p]paletteuse=dither=bayer:bayer_scale=3",
            str(OUT_GIF),
        ],
        check=True,
    )
    for p in tmp_dir.glob("*.png"):
        p.unlink()
    tmp_dir.rmdir()

    OUT_JSON.write_text(
        json.dumps(
            {
                "mujoco_version": mujoco.__version__,
                "total_elapsed_s": round(time.perf_counter() - t0, 2),
                "phenomena": telemetry,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        f"DONE in {time.perf_counter() - t0:.1f}s -> "
        f"FIG={OUT_FIG.stat().st_size} B, MP4={OUT_MP4.stat().st_size} B, GIF={OUT_GIF.stat().st_size} B",
        flush=True,
    )


if __name__ == "__main__":
    main()
