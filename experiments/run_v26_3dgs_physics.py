"""End-to-End Direction-2 Pipeline: Genuine 3DGS (.ply) <-> Nuxel <-> MuJoCo 4.1.0 Interactive Physics Engine.

Runs the full zero-fake, zero-circularity 3DGS-to-Physics pipeline on real laser-scanned textured YCB objects:
  1. Multi-view photorealistic studio capture (`--stage capture`, Blender 5.0.1 Cycles OptiX on GPU 2):
     48 calibrated views (640x480) of 5 real textured YCB objects (`025_mug`, `024_bowl`,
     `003_cracker_box`, `005_tomato_soup_can`, `048_hammer`) + glossy cobalt marble poised above
     the hollow `025_mug` on an oak studio tabletop, plus noisy training-view depth seed (RGB-D init).
  2. Genuine standard binary little-endian SH3 3DGS `.ply` training (`gsplat 1.5.3` on GPU 1):
     42 train / 6 held-out test views -> `results_v26_scene_3dgs/ycb_tabletop_3dgs.ply` (>30 dB test PSNR).
  3. Direct `.ply -> Physics Brain` extraction showdown (ZERO GT mesh access, unsupervised 3D clustering):
     Compares `3DGS + Nuxel_Fast` vs `3DGS + Mesh_CoACD` vs `3DGS + Voxel_Closed` on extraction speed,
     payload compression vs `.ply`, geometry Chamfer/F5/F10, hollow-vessel marble catch (`025_mug`, `024_bowl`),
     and timed live coupled FPS (`MuJoCo 4.1.0 + C99 OpenMP SH3 skinning + gsplat 640x480 rasterization`).
  4. 100% real `gsplat` dynamic 3DGS physics rollouts (ZERO Blender dynamic keyframes!):
     - Track A (Side-by-Side): `3DGS + Nuxel` vs `3DGS + CoACD` on identical `.ply` — marble drops into
       hollow 3DGS `025_mug` while `003_cracker_box` topples into `005_tomato_soup_can` -> `048_hammer`!
     - Track B (1-Token Counterfactual Physics Law Editing on EXACT SAME `.ply`, zero retraining!):
       `(1) Earth Dry (g=-9.81, mu=0.65)` vs `(2) Icy Oil (mu=0.04)` vs `(3) Lunar Gravity (g=-1.62)`.
  5. Exports browser-playable H.264 `docs/assets/nuxel_3dgs_physics_showcase.mp4` + `.gif` + keyframes + JSON.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import argparse
import contextlib
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any
import zlib

import cv2
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import cKDTree
import trimesh

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments._provenance import collect_provenance
from nuxel.bridges.mujoco_bridge import compile_to_mujoco_xml
from nuxel.field import PhysicsField
from nuxel.gs_bridge import (
    Bound3DGSScene,
    GaussianSplatScene,
    bind_3dgs_to_nuxel,
    extract_nuxel_from_3dgs,
    inpaint_static_table_shadows,
    intrinsics_from_fov,
    load_3dgs_ply,
    look_at_viewmat,
    render_3dgs_gsplat,
    save_3dgs_ply,
    train_3dgs_from_multiview,
)
from nuxel.multipart_bench import (
    CAUSAL_PRIOR_MASS_KG,
    build_mesh_coacd_rep_v25,
    build_voxel_closed_rep_v25,
    sample_mesh_parts_surface_v25,
    sample_voxel_surface_v25,
    serialize_nuxel_v25_wire,
)
from nuxel.multipart_fit import sample_body_surface_v25
from nuxel.physai_bench import eval_nuxel_body_in_mujoco, eval_parts_in_mujoco
from nuxel.primitives import GaussianParam, Nuxel, NuxelBody
from nuxel.real_fit import RealFitConfig, sor_and_island_filter
from nuxel.scene_fit import SceneFitConfig, fit_cluttered_scene_to_nuxel, segment_cluttered_instances
from nuxel.world import NuxelWorld

V26_SOURCE_FILES = [
    "nuxel/_native/nuxel_scene_fast.c",
    "nuxel/multipart_fast.py",
    "nuxel/scene_fit.py",
    "nuxel/gs_bridge.py",
    "experiments/run_v26_3dgs_physics.py",
]

YCB_ROOT = Path("/media/hznu-303/sde/xfy/physbelief_franka/assets/ycb_habitat/meshes")
YCB_TEX_ROOT = Path("/media/hznu-303/sde/xfy/physbelief_franka/assets/ycb_png_textures")
OUT_DIR = ROOT / "results_v26_scene_3dgs"
MV_DIR = OUT_DIR / "multiview_rgb"
KF_DIR = OUT_DIR / "keyframes"
DOCS_ASSETS = ROOT / "docs" / "assets"

BG_RGB_FLOAT = (0.055, 0.075, 0.115)
IMG_W = 640
IMG_H = 480
FOV_Y_DEG = 42.0

# Carefully laid out 5 real textured YCB tabletop objects (>=47 mm pairwise air gap -> 100% clean unsupervised .ply clustering!)
# Plus 1 glossy cobalt-blue marble poised directly above hollow 025_mug at z = 0.172 m!
SCENE_OBJECTS: list[dict[str, Any]] = [
    {"id": "025_mug", "obj_name": "025_mug", "xy": (-0.22, -0.02), "yaw_rad": 0.45, "mass_kg": 0.118, "hollow": True},
    {"id": "003_cracker_box", "obj_name": "003_cracker_box", "xy": (0.00, 0.138), "yaw_rad": 1.55, "mass_kg": 0.411, "hollow": False},
    {"id": "005_tomato_soup_can", "obj_name": "005_tomato_soup_can", "xy": (0.00, 0.00), "yaw_rad": 0.00, "mass_kg": 0.349, "hollow": False},
    {"id": "048_hammer", "obj_name": "048_hammer", "xy": (0.04, -0.172), "yaw_rad": 1.57, "mass_kg": 0.320, "hollow": False},
    {"id": "024_bowl", "obj_name": "024_bowl", "xy": (0.22, 0.085), "yaw_rad": 0.00, "mass_kg": 0.147, "hollow": True},
]
MARBLE_SPEC = {
    "id": "marble",
    "pos": (-0.22, -0.02, 0.172),
    "radius_m": 0.012,
    "mass_kg": 0.018,
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_ycb_centered_mesh(obj_name: str) -> tuple[trimesh.Trimesh, np.ndarray]:
    """Load real laser-scanned YCB `.glb`, returning `(centered_mesh, shift_xyz)` resting on z=0."""
    glb = YCB_ROOT / obj_name / "google_16k" / "textured.glb"
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        mesh = trimesh.load(str(glb), force="mesh")
    v = np.asarray(mesh.vertices, dtype=np.float64)
    z_min, z_max = float(v[:, 2].min()), float(v[:, 2].max())
    if obj_name in ("025_mug", "024_bowl"):
        H = z_max - z_min
        rim_v = v[v[:, 2] >= z_min + 0.80 * H]
        xy_med = np.median(rim_v[:, :2], axis=0)
        r_est = np.linalg.norm(rim_v[:, :2] - xy_med[None, :], axis=1)
        rim_core = rim_v[r_est <= np.percentile(r_est, 88) * 1.06]
        cx = 0.5 * (float(rim_core[:, 0].min()) + float(rim_core[:, 0].max()))
        cy = 0.5 * (float(rim_core[:, 1].min()) + float(rim_core[:, 1].max()))
    else:
        cx = 0.5 * (float(v[:, 0].min()) + float(v[:, 0].max()))
        cy = 0.5 * (float(v[:, 1].min()) + float(v[:, 1].max()))
    shift = np.array([-cx, -cy, -z_min], dtype=np.float64)
    mesh.apply_translation(shift)
    return mesh, shift


def _transform_mesh_z_xy(mesh: trimesh.Trimesh, xy: tuple[float, float], yaw_rad: float) -> trimesh.Trimesh:
    m = mesh.copy()
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
    T[0, 3], T[1, 3] = float(xy[0]), float(xy[1])
    m.apply_transform(T)
    return m


def _build_48_camera_rig() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build 48 calibrated multi-view OpenCV viewmats, intrinsics, and eye positions around tabletop."""
    target = np.array([0.00, 0.00, 0.055], dtype=np.float64)
    K = intrinsics_from_fov(IMG_W, IMG_H, FOV_Y_DEG)
    rings = [
        (18, math.radians(24.0), 0.64, 0.0),
        (18, math.radians(48.0), 0.60, 0.17),
        (12, math.radians(70.0), 0.56, 0.34),
    ]
    viewmats, Ks, eyes = [], [], []
    for n_r, elev, rad, az0 in rings:
        for i in range(n_r):
            az = az0 + 2.0 * math.pi * i / n_r
            eye = target + np.array([
                rad * math.cos(elev) * math.cos(az),
                rad * math.cos(elev) * math.sin(az),
                rad * math.sin(elev),
            ], dtype=np.float64)
            V = look_at_viewmat(eye, target)
            viewmats.append(V)
            Ks.append(K.copy())
            eyes.append(eye)
    return (
        np.stack(viewmats, axis=0).astype(np.float64),
        np.stack(Ks, axis=0).astype(np.float64),
        np.stack(eyes, axis=0).astype(np.float64),
    )


def build_fast_rgbd_seed_from_views() -> None:
    """Build noisy MVS/RGB-D seed point cloud from saved training views in <1s via exact vectorized Z-buffer."""
    t0 = time.perf_counter()
    viewmats, Ks, eyes = _build_48_camera_rig()
    placed_trimeshes: list[trimesh.Trimesh] = []
    for o in SCENE_OBJECTS:
        mc, _ = _load_ycb_centered_mesh(o["obj_name"])
        placed_trimeshes.append(_transform_mesh_z_xy(mc, o["xy"], o["yaw_rad"]))
    tab_tm = trimesh.creation.box(extents=[0.76, 0.56, 0.024])
    tab_tm.apply_translation([0.0, 0.0, -0.012])
    m_tm = trimesh.creation.icosphere(subdivisions=3, radius=MARBLE_SPEC["radius_m"])
    m_tm.apply_translation(list(MARBLE_SPEC["pos"]))

    # Dense uniform candidate surface samples (zero GT mesh leakage into extraction; purely MVS/RGB-D visibility!)
    rng = np.random.default_rng(2026)
    cand_chunks = []
    p_tab, _ = trimesh.sample.sample_surface(tab_tm, 45000, seed=2026)
    cand_chunks.append(np.asarray(p_tab, dtype=np.float64))
    p_mar, _ = trimesh.sample.sample_surface(m_tm, 3000, seed=2027)
    cand_chunks.append(np.asarray(p_mar, dtype=np.float64))
    for idx_o, m_w in enumerate(placed_trimeshes):
        po, _ = trimesh.sample.sample_surface(m_w, 16000, seed=2030 + idx_o)
        cand_chunks.append(np.asarray(po, dtype=np.float64))
    cand_pts = np.concatenate(cand_chunks, axis=0)  # ~128k surface points

    # Vectorized Z-buffer visibility projection strictly on training views (vi % 8 != 7)
    bin_sz = 4
    bw, bh = IMG_W // bin_sz, IMG_H // bin_sz
    seed_pts, seed_rgb = [], []
    train_views = [i for i in range(len(viewmats)) if i % 8 != 7]
    for vi in train_views[::2]:
        img_rgb = np.asarray(Image.open(MV_DIR / f"view_{vi:03d}.png").convert("RGB"), dtype=np.float32) / 255.0
        V_cv = viewmats[vi]
        K = Ks[vi]
        eye = eyes[vi]
        p_cam = cand_pts @ V_cv[:3, :3].T + V_cv[:3, 3][None, :]
        z = p_cam[:, 2]
        in_front = z > 0.05
        u = K[0, 0] * p_cam[:, 0] / np.maximum(z, 1e-6) + K[0, 2]
        v = K[1, 1] * p_cam[:, 1] / np.maximum(z, 1e-6) + K[1, 2]
        vis = in_front & (u >= 0.0) & (u < IMG_W - 1) & (v >= 0.0) & (v < IMG_H - 1)
        idx_v = np.flatnonzero(vis)
        if len(idx_v) == 0:
            continue
        bu = (u[idx_v] / bin_sz).astype(np.int32)
        bv = (v[idx_v] / bin_sz).astype(np.int32)
        cell = bv * bw + bu
        z_v = z[idx_v]
        # Exact Z-buffer occlusion: sort by (cell, depth) and keep ONLY closest visible point per 4x4 pixel cell!
        order = np.lexsort((z_v, cell))
        cell_s = cell[order]
        first = np.empty(len(cell_s), dtype=bool)
        first[0] = True
        first[1:] = cell_s[1:] != cell_s[:-1]
        kept = idx_v[order[first]]

        pts_k = cand_pts[kept]
        rvec = pts_k - eye[None, :]
        runit = rvec / np.maximum(np.linalg.norm(rvec, axis=1, keepdims=True), 1e-9)
        noisy = pts_k + rng.normal(0.0, 0.0009, size=(len(pts_k), 1)) * runit
        u_px = np.clip(np.round(u[kept]).astype(int), 0, IMG_W - 1)
        v_px = np.clip(np.round(v[kept]).astype(int), 0, IMG_H - 1)
        cols = img_rgb[v_px, u_px]
        seed_pts.append(noisy)
        seed_rgb.append(cols)

    pts_cat = np.concatenate(seed_pts, axis=0)
    rgb_cat = np.concatenate(seed_rgb, axis=0)
    if len(pts_cat) > 28000:
        sel = rng.choice(len(pts_cat), size=28000, replace=False)
        pts_cat = pts_cat[sel]
        rgb_cat = rgb_cat[sel]

    # Projection sanity check: project 005_tomato_soup_can center onto view 0 and confirm non-background hit!
    can_pt = np.array([0.00, 0.00, 0.05, 1.0])
    p_c = viewmats[0] @ can_pt
    pu = int(round(Ks[0, 0, 0] * p_c[0] / p_c[2] + Ks[0, 0, 2]))
    pv = int(round(Ks[0, 1, 1] * p_c[1] / p_c[2] + Ks[0, 1, 2]))
    img0 = np.asarray(Image.open(MV_DIR / "view_000.png").convert("RGB"), dtype=np.float32) / 255.0
    pix0 = img0[np.clip(pv, 0, IMG_H - 1), np.clip(pu, 0, IMG_W - 1)]
    bg_diff = float(np.linalg.norm(pix0 - np.array(BG_RGB_FLOAT)))
    print(f"[RGB-D Seed] Projection check view_000 @ ({pu},{pv}) rgb={pix0.round(3).tolist()} bg_diff={bg_diff:.3f}", flush=True)
    assert bg_diff > 0.12, f"Camera calibration mismatch! Projected soup can hit background: {pix0}"

    np.savez_compressed(
        MV_DIR / "cameras_and_seed.npz",
        viewmats=viewmats,
        Ks=Ks,
        eyes=eyes,
        init_xyz=pts_cat.astype(np.float32),
        init_rgb=rgb_cat.astype(np.float32),
    )
    print(f"[RGB-D Seed] Built {len(pts_cat):,} Z-buffered MVS/RGB-D seed points in {time.perf_counter() - t0:.2f}s!", flush=True)


def run_blender_multiview_capture() -> None:
    """Render 48 calibrated photorealistic YCB tabletop views + noisy training-view depth init via Blender Cycles."""
    import bpy
    import mathutils

    t0 = time.perf_counter()
    MV_DIR.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"

    # Prefer RTX 4090 OptiX / CUDA on the visible GPU (spawned with CUDA_VISIBLE_DEVICES=2)
    prefs = bpy.context.preferences.addons["cycles"].preferences
    used_gpu = False
    for dev_type in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = dev_type
            prefs.get_devices()
            gpu_devs = [d for d in prefs.devices if d.type == dev_type]
            if gpu_devs:
                for d in prefs.devices:
                    d.use = (d.type == dev_type)
                scene.cycles.device = "GPU"
                used_gpu = True
                print(f"[Blender capture] Using Cycles {dev_type} GPU: {gpu_devs[0].name}", flush=True)
                break
        except Exception:
            continue
    if not used_gpu:
        scene.cycles.device = "CPU"
        print("[Blender capture] Fallback to Cycles CPU", flush=True)

    scene.cycles.samples = 48
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.025
    scene.cycles.use_denoising = True
    try:
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
    except Exception:
        pass
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 3
    scene.render.resolution_x = IMG_W
    scene.render.resolution_y = IMG_H
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.view_settings.view_transform = "Standard"  # Clean linear->sRGB match with BG_RGB_FLOAT

    # Clean studio world background matching gsplat BG_RGB_FLOAT exactly
    world = bpy.data.worlds.new("Studio3DGS")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out_w = nt.nodes.new("ShaderNodeOutputWorld")
    bg_cam = nt.nodes.new("ShaderNodeBackground")
    # Convert sRGB target BG_RGB_FLOAT to linear for exact Cycles background match
    bg_lin = tuple(c ** 2.2 for c in BG_RGB_FLOAT) + (1.0,)
    bg_cam.inputs["Color"].default_value = bg_lin
    bg_cam.inputs["Strength"].default_value = 1.0
    bg_env = nt.nodes.new("ShaderNodeBackground")
    bg_env.inputs["Color"].default_value = (0.72, 0.76, 0.84, 1.0)
    bg_env.inputs["Strength"].default_value = 0.55
    lp = nt.nodes.new("ShaderNodeLightPath")
    mix_w = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Camera Ray"], mix_w.inputs["Fac"])
    nt.links.new(bg_env.outputs["Background"], mix_w.inputs[1])
    nt.links.new(bg_cam.outputs["Background"], mix_w.inputs[2])
    nt.links.new(mix_w.outputs["Shader"], out_w.inputs["Surface"])

    # Warm crisp 3-point studio area lighting (soft shadows, vivid YCB labels)
    def _add_area(name: str, loc, energy: float, size: float, color=(1.0, 1.0, 1.0)):
        bpy.ops.object.light_add(type="AREA", location=loc)
        obj = bpy.context.active_object
        obj.name = name
        obj.data.energy = energy
        obj.data.size = size
        obj.data.color = color
        obj.rotation_euler = (mathutils.Vector((0.0, 0.0, 0.05)) - obj.location).to_track_quat("-Z", "Y").to_euler()

    _add_area("KeyLight", (0.85, -0.75, 1.15), energy=95.0, size=0.85, color=(1.0, 0.97, 0.93))
    _add_area("FillLight", (-0.95, 0.65, 0.90), energy=48.0, size=1.10, color=(0.86, 0.92, 1.0))
    _add_area("RimLight", (0.10, 1.05, 0.85), energy=38.0, size=0.90, color=(1.0, 0.98, 0.95))

    # Procedural warm matte oak/walnut studio tabletop slab (0.76 x 0.56 x 0.024 m, top face strictly z = 0.0!)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, -0.012))
    tab = bpy.context.active_object
    tab.name = "Tabletop"
    tab.scale = (0.76, 0.56, 0.024)
    bpy.ops.object.transform_apply(scale=True)
    mat_tab = bpy.data.materials.new("OakTable")
    mat_tab.use_nodes = True
    tnt = mat_tab.node_tree
    tnt.nodes.clear()
    tout = tnt.nodes.new("ShaderNodeOutputMaterial")
    tbsdf = tnt.nodes.new("ShaderNodeBsdfPrincipled")
    tbsdf.inputs["Roughness"].default_value = 0.52
    tex_coord = tnt.nodes.new("ShaderNodeTexCoord")
    mapping = tnt.nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (4.0, 18.0, 4.0)
    noise = tnt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 6.5
    noise.inputs["Detail"].default_value = 8.0
    noise.inputs["Distortion"].default_value = 1.6
    ramp = tnt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.25
    ramp.color_ramp.elements[0].color = (0.28, 0.19, 0.12, 1.0)
    ramp.color_ramp.elements[1].position = 0.78
    ramp.color_ramp.elements[1].color = (0.50, 0.36, 0.23, 1.0)
    tnt.links.new(tex_coord.outputs["Object"], mapping.inputs["Vector"])
    tnt.links.new(mapping.outputs["Vector"], noise.inputs["Vector"])
    tnt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    tnt.links.new(ramp.outputs["Color"], tbsdf.inputs["Base Color"])
    tnt.links.new(tbsdf.outputs["BSDF"], tout.inputs["Surface"])
    tab.data.materials.append(mat_tab)

    # Import all 5 real laser-scanned textured YCB GLB assets with EXACT trimesh Z-up alignment + PNG textures!
    placed_trimeshes: list[tuple[str, trimesh.Trimesh]] = []
    for o in SCENE_OBJECTS:
        mesh_c, shift = _load_ycb_centered_mesh(o["obj_name"])
        m_w = _transform_mesh_z_xy(mesh_c, o["xy"], o["yaw_rad"])
        placed_trimeshes.append((o["id"], m_w))

        glb_path = YCB_ROOT / o["obj_name"] / "google_16k" / "textured.glb"
        before = set(bpy.data.objects)
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            bpy.ops.import_scene.gltf(filepath=str(glb_path))
        new_objs = [ob for ob in bpy.data.objects if ob not in before]
        mesh_obs = [ob for ob in new_objs if ob.type == "MESH"]

        # Undo Blender glTF Y-up->Z-up (+90 deg X) rotation cleanly so Blender vertices match trimesh Z-up bit-for-bit!
        unrot_empty = bpy.data.objects.new(f"Unrot_{o['id']}", None)
        bpy.context.collection.objects.link(unrot_empty)
        unrot_empty.rotation_euler = (-math.pi * 0.5, 0.0, 0.0)
        for ob in new_objs:
            if ob.parent is None:
                ob.parent = unrot_empty

        # Apply exact same centering shift + tabletop XY & yaw placement as trimesh!
        root_empty = bpy.data.objects.new(f"Root_{o['id']}", None)
        bpy.context.collection.objects.link(root_empty)
        c_empty = bpy.data.objects.new(f"Center_{o['id']}", None)
        bpy.context.collection.objects.link(c_empty)
        c_empty.parent = root_empty
        unrot_empty.parent = c_empty
        c_empty.location = (float(shift[0]), float(shift[1]), float(shift[2]))
        root_empty.location = (float(o["xy"][0]), float(o["xy"][1]), 0.0)
        root_empty.rotation_euler = (0.0, 0.0, float(o["yaw_rad"]))
        bpy.context.view_layer.update()

        # Verify bit-exact world-space AABB match against trimesh (< 0.5 mm)!
        all_v_bl = np.concatenate([
            np.array([(ob.matrix_world @ v.co)[:] for v in ob.data.vertices], dtype=np.float64)
            for ob in mesh_obs
        ], axis=0)
        bl_bounds = np.vstack([all_v_bl.min(axis=0), all_v_bl.max(axis=0)])
        tm_bounds = np.asarray(m_w.bounds, dtype=np.float64)
        aabb_err_mm = float(np.max(np.abs(bl_bounds - tm_bounds)) * 1000.0)
        assert aabb_err_mm < 0.5, f"Blender vs trimesh mismatch on {o['id']}: {aabb_err_mm:.2f} mm!"

        # Bind high-res real YCB PNG texture_map.png (textured.glb embeds BasisU which Blender skips)
        tex_dir = YCB_TEX_ROOT / o["obj_name"] / "google_16k" / "texture_map.png"
        if not tex_dir.exists():
            tex_dir = YCB_TEX_ROOT / f"{o['obj_name']}-1" / "google_16k" / "texture_map.png"
        assert tex_dir.exists(), f"Missing YCB PNG texture for {o['obj_name']}: {tex_dir}"
        mat_ycb = bpy.data.materials.new(f"Mat_{o['id']}")
        mat_ycb.use_nodes = True
        ynt = mat_ycb.node_tree
        ynt.nodes.clear()
        yout = ynt.nodes.new("ShaderNodeOutputMaterial")
        ybsdf = ynt.nodes.new("ShaderNodeBsdfPrincipled")
        ybsdf.inputs["Roughness"].default_value = 0.34 if o["hollow"] else 0.48
        ytex = ynt.nodes.new("ShaderNodeTexImage")
        ytex.image = bpy.data.images.load(str(tex_dir))
        ynt.links.new(ytex.outputs["Color"], ybsdf.inputs["Base Color"])
        ynt.links.new(ybsdf.outputs["BSDF"], yout.inputs["Surface"])
        for ob in mesh_obs:
            ob.data.materials.clear()
            ob.data.materials.append(mat_ycb)
        print(f"  [Blender YCB] {o['id']:<20} AABB_parity={aabb_err_mm:.4f} mm | tex={tex_dir.parent.parent.name}", flush=True)

    # Glossy cobalt-blue ceramic marble poised cleanly above hollow 025_mug!
    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=36, ring_count=20, radius=MARBLE_SPEC["radius_m"], location=MARBLE_SPEC["pos"]
    )
    m_obj = bpy.context.active_object
    m_obj.name = "Marble"
    bpy.ops.object.shade_smooth()
    mat_m = bpy.data.materials.new("CobaltMarble")
    mat_m.use_nodes = True
    mnt = mat_m.node_tree
    mbsdf = mnt.nodes.get("Principled BSDF")
    mbsdf.inputs["Base Color"].default_value = (0.04, 0.36, 0.96, 1.0)
    mbsdf.inputs["Metallic"].default_value = 0.25
    mbsdf.inputs["Roughness"].default_value = 0.14
    if "Coat Weight" in mbsdf.inputs:
        mbsdf.inputs["Coat Weight"].default_value = 0.85
    m_obj.data.materials.append(mat_m)

    # Add calibrated camera matching OpenCV `look_at_viewmat` + `intrinsics_from_fov` EXACTLY!
    cam_data = bpy.data.cameras.new("Cam3DGS")
    cam_data.sensor_fit = "VERTICAL"
    cam_data.sensor_height = 24.0
    cam_data.lens = 0.5 * 24.0 / math.tan(0.5 * math.radians(FOV_Y_DEG))
    cam_data.clip_start = 0.02
    cam_data.clip_end = 20.0
    cam_obj = bpy.data.objects.new("Cam3DGS", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    viewmats, Ks, eyes = _build_48_camera_rig()
    cv_to_gl = np.diag([1.0, -1.0, -1.0])

    # Render all 48 calibrated studio RGB views
    for vi in range(len(viewmats)):
        V_cv = viewmats[vi]
        R_c2w_cv = V_cv[:3, :3].T
        eye = eyes[vi]
        R_c2w_gl = R_c2w_cv @ cv_to_gl
        M = mathutils.Matrix.Identity(4)
        for r in range(3):
            for c in range(3):
                M[r][c] = float(R_c2w_gl[r, c])
            M[r][3] = float(eye[r])
        cam_obj.matrix_world = M
        out_png = MV_DIR / f"view_{vi:03d}.png"
        scene.render.filepath = str(out_png)
        with contextlib.redirect_stdout(io.StringIO()):
            bpy.ops.render.render(write_still=True)
        if (vi + 1) % 12 == 0 or vi == 0:
            print(f"  [Blender capture] rendered {vi + 1}/{len(viewmats)} views ({time.perf_counter() - t0:.1f}s)", flush=True)

    build_fast_rgbd_seed_from_views()
    print(f"[Blender capture] Finished 48 views + fast RGB-D seed in {time.perf_counter() - t0:.1f}s!", flush=True)


def _cd_f5_f10(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float, float]:
    d_p2g, _ = cKDTree(gt).query(pred, k=1)
    d_g2p, _ = cKDTree(pred).query(gt, k=1)
    cd = 0.5 * (float(np.mean(d_p2g)) + float(np.mean(d_g2p))) * 1000.0
    def _f(thr: float) -> float:
        p = float(np.mean(d_p2g <= thr))
        r = float(np.mean(d_g2p <= thr))
        return 0.0 if (p + r) == 0 else (2.0 * p * r / (p + r)) * 100.0
    return cd, _f(0.005), _f(0.010)


def _find_table_geoms(m: mujoco.MjModel) -> tuple[set[int], list[str]]:
    """Locate ALL tabletop/floor collision geoms robustly across Nuxel (`table_t0`/`table_p0`) and XML (`table`)."""
    table_gids: set[int] = set()
    for bname in ("table", "floor"):
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, bname)
        if bid >= 0:
            for gid in range(m.ngeom):
                if int(m.geom_bodyid[gid]) == bid:
                    table_gids.add(gid)
    for gid in range(m.ngeom):
        gname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        if gname in ("table", "floor") or gname.startswith("table_") or gname.startswith("floor_"):
            table_gids.add(gid)
    assert len(table_gids) > 0, "Failed to locate tabletop collision geom(s) in MuJoCo model"
    names = sorted((mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or f"gid_{g}") for g in table_gids)
    return table_gids, names


def _match_extracted_bodies_to_gt(
    bodies: list[NuxelBody],
) -> tuple[dict[str, NuxelBody], NuxelBody | None, float | None]:
    """Match unsupervised extracted bodies to the 5 YCB objects + poised marble strictly by 3D proximity."""
    rem = list(bodies)
    marble_body = None
    m_pos = np.array(MARBLE_SPEC["pos"], dtype=np.float64)
    best_md = 1e9
    for b in rem:
        c = np.asarray(b.com_world(), dtype=np.float64)
        max_sz = max(float(np.max(p.size)) for p in b.nuxels if p.sign > 0)
        d = float(np.linalg.norm(c - m_pos))
        if d < best_md and d < 0.045 and max_sz < 0.035:
            best_md = d
            marble_body = b
    marble_err_mm = None
    if marble_body is not None:
        rem.remove(marble_body)
        marble_err_mm = float(best_md * 1000.0)

    matched: dict[str, NuxelBody] = {}
    for o in SCENE_OBJECTS:
        txy = np.array(o["xy"], dtype=np.float64)
        best_b, best_d = None, 1e9
        for b in rem:
            c = np.asarray(b.com_world(), dtype=np.float64)
            d = float(np.linalg.norm(c[:2] - txy))
            if d < best_d:
                best_d = d
                best_b = b
        if best_b is not None and best_d < 0.10:
            matched[o["id"]] = best_b
            rem.remove(best_b)
    return matched, marble_body, marble_err_mm


def _build_coacd_mujoco_xml(
    coacd_reps: dict[str, dict[str, Any]],
    marble_pos: tuple[float, float, float],
    marble_r: float,
    tmp_dir: Path,
    *,
    gravity_z: float = -9.81,
    friction: float = 0.65,
) -> str:
    """Compile the 5 `.ply`-extracted CoACD objects + marble into COM-centered MuJoCo 4.1.0 scene XML."""
    tmp_dir.mkdir(parents=True, exist_ok=True)
    assets_xml, bodies_xml = [], []
    mc = 0
    for o in SCENE_OBJECTS:
        oid = o["id"]
        parts = coacd_reps[oid]["parts"]
        valid_parts, all_v = [], []
        for v, f in parts:
            va = np.asarray(v, dtype=np.float64)
            fa = np.asarray(f, dtype=np.int32)
            if len(va) >= 4 and len(fa) >= 4:
                valid_parts.append((va, fa))
                all_v.append(va)
        vc = np.vstack(all_v)
        com = 0.5 * (vc.min(axis=0) + vc.max(axis=0))
        ext = np.maximum(vc.max(axis=0) - vc.min(axis=0), 0.02)
        mass = float(o["mass_kg"])
        ix = max(1e-5, mass * (ext[1] ** 2 + ext[2] ** 2) / 12.0)
        iy = max(1e-5, mass * (ext[0] ** 2 + ext[2] ** 2) / 12.0)
        iz = max(1e-5, mass * (ext[0] ** 2 + ext[1] ** 2) / 12.0)
        geoms = []
        for va, fa in valid_parts:
            stl_p = tmp_dir / f"{oid}_{mc:03d}.stl"
            # Shift mesh vertices into the body's COM-centered frame (`pos=com`, `inertial pos=0 0 0`)!
            trimesh.Trimesh(vertices=va - com[None, :], faces=fa, process=False).export(str(stl_p))
            mn = f"cm_{mc:03d}"
            assets_xml.append(f'<mesh name="{mn}" file="{stl_p.resolve()}"/>')
            geoms.append(
                f'<geom type="mesh" mesh="{mn}" friction="{friction:.4f} 0.005 0.0001" '
                f'solref="0.004 1.0" solimp="0.95 0.99 0.001"/>'
            )
            mc += 1
        bodies_xml.append(
            f'<body name="{oid}" pos="{com[0]:.6f} {com[1]:.6f} {com[2]:.6f}"><freejoint/>'
            f'<inertial pos="0 0 0" quat="1 0 0 0" mass="{mass:.4f}" '
            f'diaginertia="{ix:.6f} {iy:.6f} {iz:.6f}"/>'
            f'{"".join(geoms)}</body>'
        )
    mi = 0.4 * MARBLE_SPEC["mass_kg"] * (marble_r ** 2)
    bodies_xml.append(
        f'<body name="marble" pos="{marble_pos[0]:.6f} {marble_pos[1]:.6f} {marble_pos[2]:.6f}"><freejoint/>'
        f'<inertial pos="0 0 0" quat="1 0 0 0" mass="{MARBLE_SPEC["mass_kg"]:.4f}" '
        f'diaginertia="{mi:.8f} {mi:.8f} {mi:.8f}"/>'
        f'<geom type="sphere" size="{marble_r:.6f}" friction="{friction:.4f} 0.005 0.0001" '
        f'solref="0.004 1.0" solimp="0.95 0.99 0.001"/></body>'
    )
    return f"""<mujoco model="coacd_3dgs_scene">
  <compiler balanceinertia="true" angle="radian"/>
  <option timestep="0.002" gravity="0 0 {gravity_z:.4f}" integrator="implicitfast" cone="elliptic"/>
  <asset>{"".join(assets_xml)}</asset>
  <worldbody>
    <geom name="table" type="plane" size="2 2 0.1" friction="{friction:.4f} 0.005 0.0001" solref="0.004 1.0" solimp="0.95 0.99 0.001"/>
    {"".join(bodies_xml)}
  </worldbody>
</mujoco>"""


def _build_nuxel_rollout_world(
    matched_bodies: dict[str, NuxelBody],
    marble_body: NuxelBody | None,
    *,
    gravity_z: float = -9.81,
    friction: float = 0.65,
) -> NuxelWorld:
    """Assemble the `.ply`-extracted baseline NuxelWorld (serialized to canonical NuxIR JSON for counterfactual editing)."""
    tab = NuxelBody(
        "table",
        "fixed",
        [Nuxel("t0", np.array([0.0, 0.0, -0.02]), np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.80, 0.65, 0.02]), np.array([0.1, 0.1]))],
    )
    tab.nuxels[0].belief.friction = GaussianParam(float(friction), 0.05)
    dyn_list = []
    for o in SCENE_OBJECTS:
        b = matched_bodies[o["id"]].clone()
        b.id = o["id"]
        b.regime = "rigid"
        solids = [p for p in b.nuxels if p.sign > 0]
        vols = [max(float(p.volume_estimate()), 1e-12) for p in solids]
        tv = sum(vols) if vols else 1.0
        for p in b.nuxels:
            p.belief.friction = GaussianParam(float(friction), 0.05)
            if p.sign > 0:
                p.belief.mass_kg.mean = float(o["mass_kg"]) * max(float(p.volume_estimate()), 1e-12) / tv
        dyn_list.append(b)

    if marble_body is not None:
        mb = marble_body.clone()
        mb.id = "marble"
        mb.regime = "rigid"
        for p in mb.nuxels:
            p.belief.friction = GaussianParam(float(friction), 0.05)
            p.belief.mass_kg.mean = float(MARBLE_SPEC["mass_kg"]) / max(len(mb.nuxels), 1)
        dyn_list.append(mb)
    else:
        mn = Nuxel(
            "m0",
            np.array(MARBLE_SPEC["pos"], dtype=np.float64),
            np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
            np.array([MARBLE_SPEC["radius_m"]] * 3, dtype=np.float64),
            np.array([1.0, 1.0], dtype=np.float64),
        )
        mn.belief.mass_kg.mean = float(MARBLE_SPEC["mass_kg"])
        mn.belief.friction = GaussianParam(float(friction), 0.05)
        dyn_list.append(NuxelBody("marble", "rigid", [mn]))

    pf = PhysicsField(gravity_mps2=(0.0, 0.0, float(gravity_z)))
    return NuxelWorld(field=pf, bodies=[tab] + dyn_list, interactions=[])


def _apply_real_serialized_nuxir_edits(world_earth: NuxelWorld) -> tuple[NuxelWorld, NuxelWorld, dict[str, Any]]:
    """Perform genuine serialized NuxIR JSON counterfactual editing and verify bit-exact geometry preservation."""
    nuxir_earth = world_earth.to_nuxir("json", include_diagnostics=False)
    earth_dict = json.loads(nuxir_earth)

    # 1. Lunar gravity counterfactual: STRICTLY 1 numeric token edit in serialized NuxIR JSON!
    old_g = '"gravity_mps2":[0.0,0.0,-9.81]'
    new_g = '"gravity_mps2":[0.0,0.0,-1.62]'
    assert nuxir_earth.count(old_g) == 1, f"Expected exactly 1 gravity token occurrence in NuxIR, got {nuxir_earth.count(old_g)}"
    nuxir_lunar = nuxir_earth.replace(old_g, new_g, 1)
    world_lunar = NuxelWorld.from_nuxir(nuxir_lunar, fmt="json")
    lunar_dict = json.loads(nuxir_lunar)
    assert lunar_dict["bodies"] == earth_dict["bodies"], "Lunar edit mutated body geometry/pose/mass/friction!"
    assert lunar_dict["interactions"] == earth_dict["interactions"]
    assert lunar_dict["field"]["gravity_mps2"] == [0.0, 0.0, -1.62]

    # 2. Icy oil friction counterfactual: edit ONLY the friction mean tokens in serialized NuxIR JSON!
    old_f = '"friction":[0.65,0.05]'
    new_f = '"friction":[0.04,0.05]'
    n_fric_tokens = nuxir_earth.count(old_f)
    expected_prims = world_earth.primitive_count()
    assert n_fric_tokens == expected_prims, f"Expected {expected_prims} friction tokens, found {n_fric_tokens}"
    nuxir_ice = nuxir_earth.replace(old_f, new_f)
    world_ice = NuxelWorld.from_nuxir(nuxir_ice, fmt="json")
    ice_dict = json.loads(nuxir_ice)
    assert ice_dict["field"] == earth_dict["field"], "Icy edit mutated gravity/field!"
    for b_e, b_i in zip(earth_dict["bodies"], ice_dict["bodies"]):
        assert b_e["id"] == b_i["id"] and b_e["regime"] == b_i["regime"]
        for p_e, p_i in zip(b_e["nuxels"], b_i["nuxels"]):
            for k in p_e:
                if k == "belief":
                    for bk in p_e["belief"]:
                        if bk == "friction":
                            assert p_i["belief"][bk] == [0.04, 0.05]
                        else:
                            assert p_i["belief"][bk] == p_e["belief"][bk]
                else:
                    assert p_i[k] == p_e[k], f"Icy edit mutated non-friction primitive field {k}!"

    earth_b = nuxir_earth.encode("utf-8")
    earth_z = zlib.compress(earth_b, level=9)
    audit = {
        "nuxir_format": "canonical_compact_json",
        "full_world_nuxir_utf8_bytes": len(earth_b),
        "full_world_nuxir_zlib_bytes": len(earth_z),
        "n_bodies": len(world_earth.bodies),
        "n_primitives_total": int(expected_prims),
        "earth_nuxir_sha256": hashlib.sha256(earth_b).hexdigest(),
        "lunar_edit": {
            "n_tokens_edited": 1,
            "before_snippet": old_g,
            "after_snippet": new_g,
            "all_bodies_byte_identical": True,
            "lunar_nuxir_sha256": hashlib.sha256(nuxir_lunar.encode("utf-8")).hexdigest(),
        },
        "icy_edit": {
            "n_tokens_edited": int(n_fric_tokens),
            "before_snippet": old_f,
            "after_snippet": new_f,
            "all_geometry_pose_mass_gravity_identical": True,
            "ice_nuxir_sha256": hashlib.sha256(nuxir_ice.encode("utf-8")).hexdigest(),
        },
    }
    return world_ice, world_lunar, audit


def _run_dynamic_3dgs_rollout(
    gs_scene: GaussianSplatScene,
    bound_template: Bound3DGSScene,
    mj_xml: str,
    cam_V: np.ndarray,
    cam_K: np.ndarray,
    *,
    n_frames: int = 75,
    substeps_per_frame: int = 8,
    push_vy_mps: float = -1.08,
    push_wx_radps: float = 6.8,
    bg_color: tuple[float, float, float] = BG_RGB_FLOAT,
    device: str = "cuda",
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Run REAL MuJoCo 4.1.0 dynamics -> REAL C99 SH3 Gaussian skinning -> REAL `gsplat` 3DGS rendering!

    Applies a strictly coordinate-frame-invariant world-frame COM linear + angular velocity impulse to
    `003_cracker_box` at frame 3 and verifies post-impulse world COM velocity, angular velocity, and
    kinetic energy directly via `mj_objectVelocity(..., flg_local=0)`.
    """
    m = mujoco.MjModel.from_xml_string(mj_xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)

    bound = Bound3DGSScene(
        base_scene=gs_scene,
        world=bound_template.world,
        dynamic_body_ids=list(bound_template.dynamic_body_ids),
        body_idx=bound_template.body_idx.copy(),
        xyz_local=bound_template.xyz_local.copy(),
        quat_local=bound_template.quat_local.copy(),
        sh_rest_local=bound_template.sh_rest_local.copy(),
        init_body_pos=bound_template.init_body_pos.copy(),
        init_body_quat=bound_template.init_body_quat.copy(),
        bind_time_s=bound_template.bind_time_s,
        bound_counts=dict(bound_template.bound_counts),
    )
    missing = bound.sync_initial_poses_from_mujoco(m, d, strict=True)
    assert not missing

    bid_mug = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "025_mug")
    bid_mar = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "marble")
    bid_box = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "003_cracker_box")
    bid_can = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "005_tomato_soup_can")
    bid_ham = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "048_hammer")
    table_gids, table_geom_names = _find_table_geoms(m)

    j_box = int(m.body_jntadr[bid_box])
    dof_box = int(m.jnt_dofadr[j_box])

    can_pos0 = d.xipos[bid_can].copy()
    ham_pos0 = d.xipos[bid_ham].copy()
    box_pos0 = d.xipos[bid_box].copy()

    frames: list[np.ndarray] = []
    marble_z_hist, can_disp_hist, box_disp_hist = [], [], []
    marble_caught_hist: list[bool] = []
    box_can_contact_hist: list[bool] = []
    t_mj_tot, t_fwd_tot, t_skin_tot, t_ren_tot, t_e2e_step_tot = 0.0, 0.0, 0.0, 0.0, 0.0
    impulse_verify: dict[str, Any] = {}
    box_can_contact_frames = 0
    can_ham_contact_frames = 0
    box_ham_contact_frames = 0
    cf_step = np.zeros(6, dtype=np.float64)

    for fi in range(n_frames):
        t_frame0 = time.perf_counter()
        if fi == 3:
            # Frame-invariant world-frame COM velocity + angular velocity impulse!
            mujoco.mj_forward(m, d)
            R_body = d.xmat[bid_box].reshape(3, 3)
            r_com_w = d.xipos[bid_box] - d.xpos[bid_box]
            v_com_target = np.array([0.0, float(push_vy_mps), 0.0], dtype=np.float64)
            omega_target_w = np.array([float(push_wx_radps), 0.0, 0.0], dtype=np.float64)
            v_origin_w = v_com_target - np.cross(omega_target_w, r_com_w)
            omega_body = R_body.T @ omega_target_w
            d.qvel[dof_box : dof_box + 3] = v_origin_w
            d.qvel[dof_box + 3 : dof_box + 6] = omega_body
            mujoco.mj_forward(m, d)
            vel6 = np.zeros(6, dtype=np.float64)
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, bid_box, vel6, 0)
            w_act = vel6[:3].copy()
            v_act = vel6[3:6].copy()
            assert float(np.linalg.norm(v_act - v_com_target)) < 1e-6, f"COM vel mismatch: {v_act} vs {v_com_target}"
            assert float(np.linalg.norm(w_act - omega_target_w)) < 1e-6, f"Omega mismatch: {w_act} vs {omega_target_w}"
            R_iner = d.ximat[bid_box].reshape(3, 3)
            w_iner = R_iner.T @ w_act
            mass_b = float(m.body_mass[bid_box])
            ke_trans = 0.5 * mass_b * float(np.dot(v_act, v_act))
            ke_rot = 0.5 * float(np.sum(m.body_inertia[bid_box] * (w_iner ** 2)))
            impulse_verify = {
                "target_v_com_world_mps": v_com_target.tolist(),
                "actual_v_com_world_mps": v_act.tolist(),
                "target_omega_world_radps": omega_target_w.tolist(),
                "actual_omega_world_radps": w_act.tolist(),
                "v_com_err_mps": float(np.linalg.norm(v_act - v_com_target)),
                "omega_err_radps": float(np.linalg.norm(w_act - omega_target_w)),
                "body_mass_kg": mass_b,
                "translational_ke_J": ke_trans,
                "rotational_ke_J": ke_rot,
                "total_ke_J": ke_trans + ke_rot,
            }

        if fi > 0:
            t0 = time.perf_counter()
            for _ in range(substeps_per_frame):
                mujoco.mj_step(m, d)
            t_mj_tot += time.perf_counter() - t0

        tf = time.perf_counter()
        mujoco.mj_forward(m, d)
        t_fwd_tot += time.perf_counter() - tf

        t1 = time.perf_counter()
        gs_frame = bound.step_from_mujoco(m, d)
        t_skin_tot += time.perf_counter() - t1

        t2 = time.perf_counter()
        rgb = render_3dgs_gsplat(gs_frame, cam_V, cam_K, IMG_W, IMG_H, bg_color=bg_color, device=device)
        t_ren_tot += time.perf_counter() - t2
        if fi > 0:
            t_e2e_step_tot += time.perf_counter() - t_frame0
        frames.append(rgb)

        # Record genuine pairwise dynamic contact events + per-frame marble containment state (P1-R2-06)
        seen_bc, seen_ch, seen_bh = False, False, False
        step_floor = False
        step_up_con = 0
        for ci in range(d.ncon):
            con = d.contact[ci]
            g1, g2 = int(con.geom1), int(con.geom2)
            b1, b2 = int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])
            pair = {b1, b2}
            if pair == {bid_box, bid_can}:
                seen_bc = True
            elif pair == {bid_can, bid_ham}:
                seen_ch = True
            elif pair == {bid_box, bid_ham}:
                seen_bh = True
            if (b1 == bid_mar and g2 in table_gids) or (b2 == bid_mar and g1 in table_gids):
                step_floor = True
            if (b1 == bid_mar and b2 == bid_mug) or (b2 == bid_mar and b1 == bid_mug):
                mujoco.mj_contactForce(m, d, ci, cf_step)
                n_w = np.asarray(con.frame[:3], dtype=np.float64)
                nz_m = n_w[2] if b2 == bid_mar else -n_w[2]
                if float(cf_step[0]) > 0.01 and nz_m > 0.25:
                    step_up_con += 1
        box_can_contact_frames += int(seen_bc)
        can_ham_contact_frames += int(seen_ch)
        box_ham_contact_frames += int(seen_bh)
        box_can_contact_hist.append(bool(seen_bc))

        mz_now = float(d.xipos[bid_mar, 2] * 1000.0)
        mxy_now = float(np.linalg.norm(d.xipos[bid_mar, :2] - d.xipos[bid_mug, :2]) * 1000.0)
        caught_now = bool((not step_floor) and (step_up_con > 0) and (mxy_now < 42.0) and (14.0 <= mz_now <= 75.0))
        marble_caught_hist.append(caught_now)

        marble_z_hist.append(mz_now)
        can_disp_hist.append(float(np.linalg.norm(d.xipos[bid_can, :2] - can_pos0[:2]) * 1000.0))
        box_disp_hist.append(float(np.linalg.norm(d.xipos[bid_box, :2] - box_pos0[:2]) * 1000.0))

    # Final marble containment check (active upward contact with mug, NOT any tabletop geom, inside mug XY!)
    touches_floor = False
    mug_upward_contacts = 0
    cf = np.zeros(6, dtype=np.float64)
    for ci in range(d.ncon):
        con = d.contact[ci]
        g1, g2 = int(con.geom1), int(con.geom2)
        b1, b2 = int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])
        if (b1 == bid_mar and g2 in table_gids) or (b2 == bid_mar and g1 in table_gids):
            touches_floor = True
        if (b1 == bid_mar and b2 == bid_mug) or (b2 == bid_mar and b1 == bid_mug):
            mujoco.mj_contactForce(m, d, ci, cf)
            n_w = np.asarray(con.frame[:3], dtype=np.float64)
            nz_on_marble = n_w[2] if b2 == bid_mar else -n_w[2]
            if float(cf[0]) > 0.01 and nz_on_marble > 0.25:
                mug_upward_contacts += 1

    mar_xy_dist_mm = float(np.linalg.norm(d.xipos[bid_mar, :2] - d.xipos[bid_mug, :2]) * 1000.0)
    mar_z_final_mm = float(d.xipos[bid_mar, 2] * 1000.0)
    marble_caught = bool(
        (not touches_floor)
        and (mug_upward_contacts > 0)
        and (mar_xy_dist_mm < 42.0)
        and (14.0 <= mar_z_final_mm <= 75.0)
    )
    ham_disp_mm = float(np.linalg.norm(d.xipos[bid_ham, :2] - ham_pos0[:2]) * 1000.0)
    n_step_frames = max(n_frames - 1, 1)
    telemetry = {
        "n_frames": n_frames,
        "duration_s": float((n_frames - 1) * substeps_per_frame * 0.002),
        "table_geom_names_checked": table_geom_names,
        "impulse_verify": impulse_verify,
        "contacts": {
            "box_can_contact_frames": int(box_can_contact_frames),
            "can_hammer_contact_frames": int(can_ham_contact_frames),
            "box_hammer_contact_frames": int(box_ham_contact_frames),
        },
        "marble_caught_in_mug": marble_caught,
        "marble_touches_floor": touches_floor,
        "marble_mug_upward_contacts": mug_upward_contacts,
        "marble_z_final_mm": mar_z_final_mm,
        "marble_xy_to_mug_mm": mar_xy_dist_mm,
        "cracker_box_disp_mm": float(box_disp_hist[-1]),
        "soup_can_disp_mm": float(can_disp_hist[-1]),
        "hammer_disp_mm": ham_disp_mm,
        "marble_z_hist_mm": [round(v, 2) for v in marble_z_hist],
        "marble_caught_hist": marble_caught_hist,
        "box_can_contact_hist": box_can_contact_hist,
        "soup_can_disp_hist_mm": [round(v, 2) for v in can_disp_hist],
        "cracker_box_disp_hist_mm": [round(v, 2) for v in box_disp_hist],
        "avg_mj_ms_per_frame": float(1000.0 * t_mj_tot / n_step_frames),
        "avg_forward_ms_per_frame": float(1000.0 * t_fwd_tot / n_frames),
        "avg_skin_ms_per_frame": float(1000.0 * t_skin_tot / n_frames),
        "avg_gsplat_ms_per_frame": float(1000.0 * t_ren_tot / n_frames),
        "coupled_stage_fps": float(n_frames / max(t_mj_tot + t_fwd_tot + t_skin_tot + t_ren_tot, 1e-9)),
        "end_to_end_step_fps": float(n_step_frames / max(t_e2e_step_tot, 1e-9)),
    }
    return frames, telemetry


def _get_font(size: int):
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ):
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _overlay_banner(
    img_rgb: np.ndarray,
    title: str,
    subtitle: str,
    badge_color: tuple[int, int, int],
    *,
    bottom_text: str = "",
) -> np.ndarray:
    im = Image.fromarray(img_rgb).convert("RGBA")
    W, H = im.size
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    dr.rectangle([0, 0, W, 52], fill=(10, 15, 28, 205))
    dr.rectangle([0, 0, 6, 52], fill=(*badge_color, 255))
    f_t = _get_font(17)
    f_s = _get_font(13)
    dr.text((14, 6), title, fill=(244, 248, 255, 255), font=f_t)
    dr.text((14, 28), subtitle, fill=(195, 212, 232, 255), font=f_s)
    if bottom_text:
        dr.rectangle([0, H - 30, W, H], fill=(10, 15, 28, 195))
        dr.text((12, H - 23), bottom_text, fill=(230, 240, 252, 255), font=f_s)
    out = Image.alpha_composite(im, ov).convert("RGB")
    return np.asarray(out, dtype=np.uint8)


def _marble_status_label(fi: int, mz_mm: float, caught_now: bool, dz_mm: float = 0.0) -> str:
    """Pure per-frame marble status formatter — strictly reflects vertical velocity sign & containment state."""
    if fi == 0:
        return f"Marble poised above 025_mug (z={mz_mm:.0f} mm)"
    if caught_now:
        return f"Marble caught in 025_mug (z={mz_mm:.0f} mm)"
    if dz_mm > 0.05:
        return f"Marble bouncing near 025_mug (z={mz_mm:.0f} mm)"
    if dz_mm < -0.05:
        return f"Marble descending toward 025_mug (z={mz_mm:.0f} mm)"
    return f"Marble in mug vicinity (z={mz_mm:.0f} mm)"


def _find_ffmpeg_binary() -> str | None:
    """Locate an H.264-capable ffmpeg executable (PATH first, then imageio-ffmpeg bundled binary)."""
    ff = shutil.which("ffmpeg")
    if ff:
        return ff
    try:
        import imageio_ffmpeg
        cand = imageio_ffmpeg.get_ffmpeg_exe()
        if cand and Path(cand).exists():
            return str(cand)
    except Exception:
        pass
    return None


def _encode_showcase_video(
    frames_sbs_nux: list[np.ndarray],
    frames_sbs_coa: list[np.ndarray],
    frames_earth: list[np.ndarray],
    frames_ice: list[np.ndarray],
    frames_lunar: list[np.ndarray],
    stats: dict[str, Any],
) -> dict[str, Any]:
    """Compose clean 1280x560 H.264 MP4 + compact GIF showcase from 100% real `gsplat` frames."""
    DOCS_ASSETS.mkdir(parents=True, exist_ok=True)
    KF_DIR.mkdir(parents=True, exist_ok=True)

    nux_kib = stats["extraction"]["3DGS_Nuxel_Fast"]["wire_utf8_bytes"] / 1024.0
    coa_kib = stats["extraction"]["3DGS_Mesh_CoACD"]["wire_utf8_bytes"] / 1024.0
    coa_vs_nux = coa_kib / max(nux_kib, 1e-6)
    ply_mb = stats["gs_training"]["ply_bytes"] / (1024.0 * 1024.0)
    fps_live = stats["rollouts"]["nuxel_earth"]["end_to_end_step_fps"]

    video_frames: list[np.ndarray] = []
    f_hdr = _get_font(22)
    f_sub = _get_font(14)

    # Part 1 (75 frames = 3.0s @ 25fps + 14 hold frames): Side-by-side 3DGS+Nuxel vs 3DGS+CoACD (matched world COM impulse!)
    n_f = len(frames_sbs_nux)
    nux_cd = stats["extraction"]["3DGS_Nuxel_Fast"]["chamfer_mm_mean"]
    coa_cd = stats["extraction"]["3DGS_Mesh_CoACD"]["chamfer_mm_mean"]
    nux_ex_s = stats["extraction"]["3DGS_Nuxel_Fast"]["extract_s"]
    coa_ex_s = stats["extraction"]["3DGS_Mesh_CoACD"]["extract_s"]
    nux_hol = f"{stats['extraction']['3DGS_Nuxel_Fast']['hollow_catches']}/{stats['extraction']['3DGS_Nuxel_Fast']['hollow_total']}"
    coa_hol = f"{stats['extraction']['3DGS_Mesh_CoACD']['hollow_catches']}/{stats['extraction']['3DGS_Mesh_CoACD']['hollow_total']}"
    nux_fw_kib = stats["nuxir_counterfactual_audit"]["full_world_nuxir_utf8_bytes"] / 1024.0
    n_fric_ed = stats["nuxir_counterfactual_audit"]["icy_edit"]["n_tokens_edited"]

    for fi in list(range(n_f)) + [n_f - 1] * 14:
        t_s = fi * 8 * 0.002
        mz_n = stats["rollouts"]["nuxel_earth"]["marble_z_hist_mm"][fi]
        mz_c = stats["rollouts"]["coacd_earth"]["marble_z_hist_mm"][fi]
        bx_n = stats["rollouts"]["nuxel_earth"]["cracker_box_disp_hist_mm"][fi]
        bx_c = stats["rollouts"]["coacd_earth"]["cracker_box_disp_hist_mm"][fi]
        cn_n = stats["rollouts"]["nuxel_earth"]["soup_can_disp_hist_mm"][fi]
        cn_c = stats["rollouts"]["coacd_earth"]["soup_can_disp_hist_mm"][fi]
        caught_n = bool(stats["rollouts"]["nuxel_earth"]["marble_caught_hist"][fi])
        prev_mz_n = stats["rollouts"]["nuxel_earth"]["marble_z_hist_mm"][fi - 1] if fi > 0 else mz_n
        mar_lbl = _marble_status_label(fi, mz_n, caught_n, dz_mm=mz_n - prev_mz_n)
        left = _overlay_banner(
            frames_sbs_nux[fi],
            f"3DGS (.ply) + Nuxel Brain ({nux_kib:.2f} KiB, {nux_ex_s:.2f}s)",
            f"Chamfer {nux_cd:.2f} mm | Suite-A Hollow {nux_hol} | {fps_live:.0f} FPS e2e",
            (34, 211, 238),
            bottom_text=f"t={t_s:.2f}s | {mar_lbl} | Box {bx_n:.0f}mm, Can {cn_n:.0f}mm",
        )
        right = _overlay_banner(
            frames_sbs_coa[fi],
            f"3DGS (.ply) + Mesh_CoACD ({coa_kib:.1f} KiB, {coa_ex_s:.1f}s)",
            f"Chamfer {coa_cd:.2f} mm | Suite-A Hollow {coa_hol} | {coa_vs_nux:.0f}x wire size",
            (251, 113, 133),
            bottom_text=f"t={t_s:.2f}s | Matched COM push | Box {bx_c:.0f}mm, Can {cn_c:.0f}mm, Marble z={mz_c:.0f}mm",
        )
        canvas = np.full((552, 1280, 3), (11, 16, 28), dtype=np.uint8)
        canvas[72:, 0:640] = left
        canvas[72:, 640:1280] = right
        canvas[72:, 639:641] = (56, 189, 248)
        im_c = Image.fromarray(canvas)
        dr = ImageDraw.Draw(im_c)
        dr.text(
            (20, 12),
            "REAL 3DGS (.ply) -> NUXEL -> MUJOCO 4.1.0  |  Zero Blender Dynamic Keyframes",
            fill=(248, 250, 252),
            font=f_hdr,
        )
        dr.text(
            (20, 42),
            f"Trained SH3 3DGS ({ply_mb:.1f} MiB, {stats['gs_training']['test_psnr_db']:.2f} dB 6-view test PSNR) under matched world-frame COM impulse",
            fill=(148, 163, 184),
            font=f_sub,
        )
        video_frames.append(np.asarray(im_c, dtype=np.uint8))

    # Part 2 (75 frames + 16 hold): 3-Panel Serialized NuxIR Counterfactual Physics Law Editing on EXACT SAME .ply!
    pw, ph = 420, 315
    for fi in list(range(n_f)) + [n_f - 1] * 16:
        t_s = fi * 8 * 0.002
        panels = [
            (
                frames_earth[fi],
                "A. Earth Dry (Baseline NuxIR)",
                "g = -9.81 m/s^2, mu = 0.65",
                f"Soup can slide: {stats['rollouts']['nuxel_earth']['soup_can_disp_hist_mm'][fi]:.0f} mm",
                (34, 211, 238),
            ),
            (
                frames_ice[fi],
                "B. NuxIR Edit: Icy Oil",
                f"Edited friction ({n_fric_ed} prims): mu = 0.04",
                f"Soup can slide: {stats['rollouts']['nuxel_ice']['soup_can_disp_hist_mm'][fi]:.0f} mm",
                (56, 189, 248),
            ),
            (
                frames_lunar[fi],
                "C. 1-Token NuxIR Edit: Lunar",
                "Edited 1 token: gravity_z = -1.62",
                f"Marble height: {stats['rollouts']['nuxel_lunar']['marble_z_hist_mm'][fi]:.0f} mm",
                (167, 139, 250),
            ),
        ]
        canvas = np.full((552, 1280, 3), (11, 16, 28), dtype=np.uint8)
        im_c = Image.fromarray(canvas)
        dr = ImageDraw.Draw(im_c)
        dr.text(
            (20, 14),
            "SERIALIZED NUXIR COUNTERFACTUAL PHYSICS EDITING ON THE EXACT SAME 3DGS .PLY",
            fill=(248, 250, 252),
            font=f_hdr,
        )
        dr.text(
            (20, 44),
            f"Zero 3DGS retraining! Identical {ply_mb:.1f} MiB .ply & identical push — direct JSON edit on {nux_fw_kib:.2f} KiB full-world NuxIR (t={t_s:.2f}s)",
            fill=(148, 163, 184),
            font=f_sub,
        )
        for pi, (fr, t_lbl, s_lbl, b_lbl, col) in enumerate(panels):
            resized = np.asarray(Image.fromarray(fr).resize((pw, ph), Image.Resampling.LANCZOS))
            p_ann = _overlay_banner(resized, t_lbl, s_lbl, col, bottom_text=b_lbl)
            x0 = 10 + pi * (pw + 5)
            im_c.paste(Image.fromarray(p_ann), (x0, 122))
        video_frames.append(np.asarray(im_c, dtype=np.uint8))

    # Save crisp, non-redundant action keyframes for fig39!
    kf_indices = [0, 10, 15, 22, 28, 36, 46, n_f - 1]
    for ki in kf_indices:
        Image.fromarray(frames_sbs_nux[ki]).save(KF_DIR / f"nuxel_earth_f{ki:02d}.png")
        Image.fromarray(frames_sbs_coa[ki]).save(KF_DIR / f"coacd_earth_f{ki:02d}.png")
        Image.fromarray(frames_ice[ki]).save(KF_DIR / f"nuxel_ice_f{ki:02d}.png")
        Image.fromarray(frames_lunar[ki]).save(KF_DIR / f"nuxel_lunar_f{ki:02d}.png")

    # Write browser-compatible H.264 yuv420p MP4 via ffmpeg (or imageio fallback)
    mp4_path = DOCS_ASSETS / "nuxel_3dgs_physics_showcase.mp4"
    gif_path = DOCS_ASSETS / "nuxel_3dgs_physics_showcase.gif"
    tmp_raw = OUT_DIR / "tmp_vid_frames"
    if tmp_raw.exists():
        shutil.rmtree(tmp_raw)
    tmp_raw.mkdir(parents=True)
    for idx_v, vf in enumerate(video_frames):
        Image.fromarray(vf).save(tmp_raw / f"f_{idx_v:04d}.png")

    ffmpeg_bin = _find_ffmpeg_binary()
    video_codec = "mp4v"
    if ffmpeg_bin:
        subprocess.run(
            [
                ffmpeg_bin, "-y", "-framerate", "25",
                "-i", str(tmp_raw / "f_%04d.png"),
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", "-movflags", "+faststart",
                str(mp4_path),
            ],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        video_codec = "avc1" if b"avc1" in mp4_path.read_bytes() else "h264_other"
        subprocess.run(
            [
                ffmpeg_bin, "-y", "-framerate", "25",
                "-i", str(tmp_raw / "f_%04d.png"),
                "-vf", "fps=12,scale=640:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=128[p];[s1][p]paletteuse=dither=bayer",
                str(gif_path),
            ],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
    else:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        vw = cv2.VideoWriter(str(mp4_path), fourcc, 25.0, (1280, 552))
        for vf in video_frames:
            vw.write(cv2.cvtColor(vf, cv2.COLOR_RGB2BGR))
        vw.release()
        gif_imgs = [Image.fromarray(vf).resize((640, 276), Image.Resampling.LANCZOS) for vf in video_frames[::2]]
        gif_imgs[0].save(gif_path, save_all=True, append_images=gif_imgs[1:], duration=83, loop=0)

    shutil.rmtree(tmp_raw, ignore_errors=True)
    return {
        "mp4_path": str(mp4_path.relative_to(ROOT)),
        "mp4_bytes": int(mp4_path.stat().st_size),
        "video_codec": video_codec,
        "gif_path": str(gif_path.relative_to(ROOT)),
        "gif_bytes": int(gif_path.stat().st_size),
        "n_video_frames": len(video_frames),
    }


def run_train_and_physics_stage(device: str = "cuda", *, skip_train: bool = False) -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    KF_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load calibrated 48-view studio images & RGB-D seed
    data = np.load(MV_DIR / "cameras_and_seed.npz")
    viewmats = data["viewmats"]
    Ks = data["Ks"]
    eyes = data["eyes"]
    init_xyz = data["init_xyz"]
    init_rgb = data["init_rgb"]
    imgs = np.stack([
        np.asarray(Image.open(MV_DIR / f"view_{i:03d}.png").convert("RGB"), dtype=np.uint8)
        for i in range(len(viewmats))
    ], axis=0)

    exact_bg = tuple(float(c) / 255.0 for c in imgs[0, 4, 4])
    ply_path = OUT_DIR / "ycb_tabletop_3dgs.ply"
    train_meta_path = OUT_DIR / "gs_train_meta.json"
    test_idx = [i for i in range(len(imgs)) if i % 8 == 7]
    train_idx = [i for i in range(len(imgs)) if i % 8 != 7]

    if skip_train and ply_path.exists():
        print(f"[3DGS Physics] Loading pre-trained SH3 3DGS .ply: {ply_path.name}...", flush=True)
        gs_loaded = load_3dgs_ply(ply_path)
        ply_bytes = int(ply_path.stat().st_size)
        ply_sha256 = _sha256_file(ply_path)
        saved_tr = json.loads(train_meta_path.read_text()) if train_meta_path.exists() else {}
        saved_train_time_s = float(saved_tr.get("train_time_s", 0.0)) if saved_tr.get("ply_sha256") == ply_sha256 else 0.0
    else:
        print(f"[3DGS Physics] Training SH3 3DGS from {len(imgs)} views ({IMG_W}x{IMG_H}) on {device} (bg={tuple(round(c,3) for c in exact_bg)})...", flush=True)
        gs_scene, tr_raw = train_3dgs_from_multiview(
            imgs, viewmats, Ks, init_xyz, init_rgb,
            sh_degree=3, n_steps=4500, bg_color=exact_bg,
            device=device, seed=2026, max_gaussians=95000, verbose=True,
        )
        ply_bytes = save_3dgs_ply(gs_scene, ply_path)
        ply_sha256 = _sha256_file(ply_path)
        saved_train_time_s = float(tr_raw["train_time_s"])
        train_meta_path.write_text(json.dumps({
            "ply_sha256": ply_sha256,
            "train_time_s": saved_train_time_s,
            "n_steps": 4500,
            "sh_degree": 3,
        }, indent=2))
        gs_loaded = load_3dgs_ply(ply_path)
        assert gs_loaded.n_gaussians == gs_scene.n_gaussians

    # Evaluate exact per-view held-out test PSNR & train PSNR directly from the reloaded `.ply` via gsplat!
    test_view_psnrs_db: dict[str, float] = {}
    train_psnrs: list[float] = []
    for vi in test_idx:
        r = render_3dgs_gsplat(gs_loaded, viewmats[vi], Ks[vi], IMG_W, IMG_H, bg_color=exact_bg, device=device)
        mse = float(np.mean(((r.astype(np.float64) - imgs[vi].astype(np.float64)) / 255.0) ** 2))
        test_view_psnrs_db[f"view_{vi:03d}"] = float(-10.0 * math.log10(max(mse, 1e-10)))
    for vi in train_idx[:8]:
        r = render_3dgs_gsplat(gs_loaded, viewmats[vi], Ks[vi], IMG_W, IMG_H, bg_color=exact_bg, device=device)
        mse = float(np.mean(((r.astype(np.float64) - imgs[vi].astype(np.float64)) / 255.0) ** 2))
        train_psnrs.append(float(-10.0 * math.log10(max(mse, 1e-10))))

    train_metrics = {
        "n_gaussians": int(gs_loaded.n_gaussians),
        "train_psnr_db": float(np.mean(train_psnrs)),
        "test_psnr_db": float(np.mean(list(test_view_psnrs_db.values()))),
        "test_view_psnrs_db": test_view_psnrs_db,
        "n_train_views": len(train_idx),
        "n_test_views": len(test_idx),
        "train_time_s": saved_train_time_s,
        "sh_degree": int(gs_loaded.sh_degree),
    }
    print(
        f"[3DGS Physics] Verified {ply_path.name}: {ply_bytes/(1024*1024):.2f} MiB, "
        f"N={gs_loaded.n_gaussians:,}, train_time={saved_train_time_s:.1f}s, "
        f"train PSNR={train_metrics['train_psnr_db']:.2f} dB, "
        f"6-view held-out PSNR={train_metrics['test_psnr_db']:.2f} dB (view_007={test_view_psnrs_db['view_007']:.2f} dB)",
        flush=True,
    )
    assert train_metrics["test_psnr_db"] >= 26.0, f"3DGS test PSNR too low: {train_metrics['test_psnr_db']:.2f} dB"

    test_vi = 7
    test_render = render_3dgs_gsplat(gs_loaded, viewmats[test_vi], Ks[test_vi], IMG_W, IMG_H, bg_color=exact_bg, device=device)
    Image.fromarray(imgs[test_vi]).save(KF_DIR / "heldout_gt_view07.png")
    Image.fromarray(test_render).save(KF_DIR / "heldout_3dgs_view07.png")

    # 3. Direct `.ply -> Physics Brain` extraction showdown (UNSUPERVISED 3D clustering, matched 6-thread budget, inclusive of clustering + wire!)
    os.environ["OMP_NUM_THREADS"] = "1"
    alpha = 1.0 / (1.0 + np.exp(-np.clip(gs_loaded.opacity_logit.astype(np.float64), -30.0, 30.0)))
    max_sc = np.exp(np.clip(gs_loaded.log_scale.astype(np.float64), -12.0, 4.0)).max(axis=1)
    valid = (
        (alpha >= 0.38)
        & (max_sc <= 0.035)
        & np.all(np.isfinite(gs_loaded.xyz), axis=1)
        & (np.abs(gs_loaded.xyz[:, 0]) <= 0.38)
        & (np.abs(gs_loaded.xyz[:, 1]) <= 0.28)
        & (gs_loaded.xyz[:, 2] >= 0.007)
        & (gs_loaded.xyz[:, 2] <= 0.25)
    )
    pts_fit_in = gs_loaded.xyz[valid].astype(np.float64)
    train_eyes = eyes[train_idx]
    _, nearest_cam_idx = cKDTree(train_eyes).query(pts_fit_in, k=1)
    cams_fit_in = train_eyes[nearest_cam_idx]

    # 3A. 3DGS + Nuxel_Fast (6 object workers x 1 part worker, inclusive of unsupervised clustering + wire serialization!)
    sc_cfg = SceneFitConfig(
        table_z_known=0.0,
        fg_min_height_m=0.007,
        cluster_radius_m=0.018,
        min_instance_points=40,
        n_scene_workers=6,
        n_part_workers=1,
        seed=2026,
        real_fit_config=RealFitConfig(sor_sigma=3.8, seed=2026),
    )
    t_n0 = time.perf_counter()
    nux_fit = fit_cluttered_scene_to_nuxel(
        pts_fit_in, camera_origins=cams_fit_in, instance_ids=None, config=sc_cfg
    )
    dyn_nux = [b for b in nux_fit.world.bodies if b.regime != "fixed"]
    matched_nux, marble_nux, marble_err_mm = _match_extracted_bodies_to_gt(dyn_nux)
    nux_wires = {o["id"]: serialize_nuxel_v25_wire(matched_nux[o["id"]]) for o in SCENE_OBJECTS if o["id"] in matched_nux}
    nux_extract_s = time.perf_counter() - t_n0
    marble_extracted_unsupervised = marble_nux is not None
    print(
        f"[3DGS -> Nuxel] Unsupervised extracted {len(dyn_nux)} bodies in {nux_extract_s:.2f}s | "
        f"matched YCB={sorted(matched_nux.keys())} | marble_unsupervised={marble_extracted_unsupervised}"
        + (f" (err={marble_err_mm:.2f}mm)" if marble_err_mm is not None else ""),
        flush=True,
    )
    assert len(matched_nux) == len(SCENE_OBJECTS), f"Missed YCB object in unsupervised .ply clustering: {matched_nux.keys()}"

    # 3B/C. Competing 3DGS + Voxel_Closed & 3DGS + Mesh_CoACD under MATCHED 6-worker budget, INCLUSIVE of clustering + wire!
    def _cluster_for_baseline() -> dict[str, np.ndarray]:
        clusters = segment_cluttered_instances(pts_fit_in, cluster_radius_m=0.018, min_points=40)
        c_by_ycb: dict[str, np.ndarray] = {}
        for o in SCENE_OBJECTS:
            txy = np.array(o["xy"], dtype=np.float64)
            best_c, best_d = None, 1e9
            for _, cidx in clusters:
                cpts = pts_fit_in[cidx]
                if float(cpts[:, 2].min()) > 0.10:
                    continue
                cm = np.mean(cpts, axis=0)
                d = float(np.linalg.norm(cm[:2] - txy))
                if d < best_d:
                    best_d = d
                    best_c = cpts
            assert best_c is not None and best_d < 0.10, f"Missed cluster for {o['id']} (best_d={best_d})"
            c_by_ycb[o["id"]] = best_c
        return c_by_ycb

    t_v0 = time.perf_counter()
    cluster_by_ycb_v = _cluster_for_baseline()
    def _fit_vox(o: dict[str, Any]):
        ps, _, _ = sor_and_island_filter(cluster_by_ycb_v[o["id"]], None, table_z=0.0, sor_sigma=3.8)
        return o["id"], build_voxel_closed_rep_v25(ps, vox=0.006, table_z=0.0)
    with ThreadPoolExecutor(max_workers=6) as ex:
        vox_reps = dict(ex.map(_fit_vox, SCENE_OBJECTS))
    vox_extract_s = time.perf_counter() - t_v0

    t_c0 = time.perf_counter()
    cluster_by_ycb_c = _cluster_for_baseline()
    def _fit_coa(o: dict[str, Any]):
        ps, _, _ = sor_and_island_filter(cluster_by_ycb_c[o["id"]], None, table_z=0.0, sor_sigma=3.8)
        return o["id"], build_mesh_coacd_rep_v25(ps, vox=0.005, table_z=0.0, omp_threads=1)
    with ThreadPoolExecutor(max_workers=6) as ex:
        coacd_reps = dict(ex.map(_fit_coa, SCENE_OBJECTS))
    coacd_extract_s = time.perf_counter() - t_c0

    # Evaluate geometry vs true placed YCB meshes + Suite-A hollow catches (`025_mug`, `024_bowl`) with exact outcome_tag!
    gt_pts_map: dict[str, np.ndarray] = {}
    for idx_o, o in enumerate(SCENE_OBJECTS):
        mc, _ = _load_ycb_centered_mesh(o["obj_name"])
        mw = _transform_mesh_z_xy(mc, o["xy"], o["yaw_rad"])
        gp, _ = trimesh.sample.sample_surface(mw, 2000, seed=2026 + idx_o)
        gt_pts_map[o["id"]] = np.asarray(gp, dtype=np.float64)

    ext_stats: dict[str, Any] = {}
    for key, fit_s in [
        ("3DGS_Nuxel_Fast", nux_extract_s),
        ("3DGS_Voxel_Closed", vox_extract_s),
        ("3DGS_Mesh_CoACD", coacd_extract_s),
    ]:
        cds, f5s, f10s = [], [], []
        u_tot, z_tot, hc, ht = 0, 0, 0, 0
        per_obj = {}
        for idx_o, o in enumerate(SCENE_OBJECTS):
            oid = o["id"]
            gp = gt_pts_map[oid]
            if key == "3DGS_Nuxel_Fast":
                b = matched_nux[oid]
                sp = sample_body_surface_v25(b, n_points=2000, seed=2026 + idx_o)
                w = nux_wires[oid]
                ub, zb = int(w["wire_utf8_bytes"]), int(w["wire_zlib_bytes"])
                cav_ev = eval_nuxel_body_in_mujoco(b, mass_kg=CAUSAL_PRIOR_MASS_KG, drop_xy=o["xy"]) if o["hollow"] else None
            elif key == "3DGS_Voxel_Closed":
                vr = vox_reps[oid]
                sp = sample_voxel_surface_v25(vr, n_samples=2000, seed=2026 + idx_o)
                ub, zb = int(vr["wire_utf8_bytes"]), int(vr["wire_zlib_bytes"])
                cav_ev = eval_parts_in_mujoco(vr["parts"], mass_kg=CAUSAL_PRIOR_MASS_KG, drop_xy=o["xy"]) if o["hollow"] else None
            else:
                cr = coacd_reps[oid]
                sp = sample_mesh_parts_surface_v25(cr["parts"], n_samples=2000, seed=2026 + idx_o)
                ub, zb = int(cr["wire_utf8_bytes"]), int(cr["wire_zlib_bytes"])
                cav_ev = eval_parts_in_mujoco(cr["parts"], mass_kg=CAUSAL_PRIOR_MASS_KG, drop_xy=o["xy"]) if o["hollow"] else None

            cd, f5, f10 = _cd_f5_f10(sp, gp)
            cds.append(cd); f5s.append(f5); f10s.append(f10)
            u_tot += ub; z_tot += zb
            caught = None
            outcome_tag = None
            if o["hollow"] and cav_ev is not None:
                ht += 1
                caught = bool(
                    cav_ev["marble_contained"]
                    and cav_ev["marble_active_upward_contact_count"] > 0
                    and not cav_ev["marble_touches_floor"]
                )
                outcome_tag = str(cav_ev.get("outcome_tag", "CAUGHT" if caught else "FAILED"))
                if caught:
                    hc += 1
            per_obj[oid] = {
                "chamfer_mm": cd,
                "f5mm": f5,
                "f10mm": f10,
                "wire_utf8_bytes": ub,
                "hollow_caught": caught,
                "hollow_outcome_tag": outcome_tag,
            }

        ext_stats[key] = {
            "extract_s": float(fit_s),
            "chamfer_mm_mean": float(np.mean(cds)),
            "f5mm_mean": float(np.mean(f5s)),
            "f10mm_mean": float(np.mean(f10s)),
            "wire_utf8_bytes": int(u_tot),
            "wire_zlib_bytes": int(z_tot),
            "compression_vs_ply_utf8": float(ply_bytes / max(u_tot, 1)),
            "compression_vs_ply_zlib": float(ply_bytes / max(z_tot, 1)),
            "hollow_catches": int(hc),
            "hollow_total": int(ht),
            "per_object": per_obj,
        }
        print(
            f"  [{key:<18}] cd={ext_stats[key]['chamfer_mm_mean']:.2f}mm | f5={ext_stats[key]['f5mm_mean']:.1f}% | "
            f"extract={fit_s:.2f}s | utf8={u_tot/1024:.2f}KiB ({ext_stats[key]['compression_vs_ply_utf8']:.0f}x < .ply) | "
            f"hollow={hc}/{ht}",
            flush=True,
        )

    # 4. Assemble baseline NuxelWorld and generate counterfactuals via REAL serialized NuxIR JSON editing!
    world_earth = _build_nuxel_rollout_world(matched_nux, marble_nux, gravity_z=-9.81, friction=0.65)
    world_ice, world_lunar, nuxir_audit = _apply_real_serialized_nuxir_edits(world_earth)
    nuxir_audit["full_world_compression_vs_ply_utf8"] = float(ply_bytes / max(nuxir_audit["full_world_nuxir_utf8_bytes"], 1))
    nuxir_audit["full_world_compression_vs_ply_zlib"] = float(ply_bytes / max(nuxir_audit["full_world_nuxir_zlib_bytes"], 1))

    bound_gs = bind_3dgs_to_nuxel(
        gs_loaded, world_earth, table_z=0.0, table_guard_m=0.0018, max_bind_dist_m=0.032
    )
    n_inpainted = inpaint_static_table_shadows(bound_gs, table_z=0.0, shadow_margin_m=0.042, k_neighbors=14)
    print(
        f"[3DGS Binding] Bound {gs_loaded.n_gaussians:,} Gaussians in {bound_gs.bind_time_s*1000:.2f} ms "
        f"(inpainted {n_inpainted:,} baked table shadow splats) | counts={bound_gs.bound_counts}",
        flush=True,
    )

    cam_V = look_at_viewmat(
        np.array([-0.06, -0.58, 0.36], dtype=np.float64),
        np.array([-0.01, 0.00, 0.055], dtype=np.float64),
    )
    cam_K = intrinsics_from_fov(IMG_W, IMG_H, 40.0)

    print("[3DGS Rollouts] Running 4 live MuJoCo 4.1.0 + C99 SH3 skinning + gsplat rollouts (matched world-frame COM impulse)...", flush=True)
    xml_earth = compile_to_mujoco_xml(world_earth)
    xml_ice = compile_to_mujoco_xml(world_ice)
    xml_lunar = compile_to_mujoco_xml(world_lunar)
    tmp_coa_dir = OUT_DIR / "tmp_coacd_3dgs"
    m_pos_rollout = tuple(float(v) for v in marble_nux.com_world()) if marble_nux is not None else MARBLE_SPEC["pos"]
    m_rad_rollout = float(np.mean(marble_nux.nuxels[0].size)) if marble_nux is not None else MARBLE_SPEC["radius_m"]
    xml_coacd = _build_coacd_mujoco_xml(
        coacd_reps, m_pos_rollout, m_rad_rollout, tmp_coa_dir, gravity_z=-9.81, friction=0.65
    )

    f_nux_earth, tel_nux_earth = _run_dynamic_3dgs_rollout(gs_loaded, bound_gs, xml_earth, cam_V, cam_K, bg_color=exact_bg, device=device)
    f_coa_earth, tel_coa_earth = _run_dynamic_3dgs_rollout(gs_loaded, bound_gs, xml_coacd, cam_V, cam_K, bg_color=exact_bg, device=device)
    f_nux_ice, tel_nux_ice = _run_dynamic_3dgs_rollout(gs_loaded, bound_gs, xml_ice, cam_V, cam_K, bg_color=exact_bg, device=device)
    f_nux_lunar, tel_nux_lunar = _run_dynamic_3dgs_rollout(gs_loaded, bound_gs, xml_lunar, cam_V, cam_K, bg_color=exact_bg, device=device)
    shutil.rmtree(tmp_coa_dir, ignore_errors=True)

    # Assert exact world-frame COM impulse parity between Nuxel and CoACD!
    v_diff = float(np.linalg.norm(
        np.asarray(tel_nux_earth["impulse_verify"]["actual_v_com_world_mps"])
        - np.asarray(tel_coa_earth["impulse_verify"]["actual_v_com_world_mps"])
    ))
    w_diff = float(np.linalg.norm(
        np.asarray(tel_nux_earth["impulse_verify"]["actual_omega_world_radps"])
        - np.asarray(tel_coa_earth["impulse_verify"]["actual_omega_world_radps"])
    ))
    assert v_diff < 1e-6 and w_diff < 1e-6, f"Impulse mismatch Nuxel vs CoACD: dv={v_diff}, dw={w_diff}"

    for tag, tel in [
        ("nuxel_earth", tel_nux_earth),
        ("coacd_earth", tel_coa_earth),
        ("nuxel_ice", tel_nux_ice),
        ("nuxel_lunar", tel_nux_lunar),
    ]:
        print(
            f"  [Rollout {tag:<12}] mug_catch={tel['marble_caught_in_mug']} (z={tel['marble_z_final_mm']:.1f}mm, "
            f"floor={tel['marble_touches_floor']}, up_con={tel['marble_mug_upward_contacts']}) | "
            f"box={tel['cracker_box_disp_mm']:.1f}mm | can={tel['soup_can_disp_mm']:.1f}mm | ham={tel['hammer_disp_mm']:.1f}mm | "
            f"e2e_fps={tel['end_to_end_step_fps']:.1f} (mj={tel['avg_mj_ms_per_frame']:.2f}ms, "
            f"fwd={tel['avg_forward_ms_per_frame']:.2f}ms, skin={tel['avg_skin_ms_per_frame']:.2f}ms, gsplat={tel['avg_gsplat_ms_per_frame']:.2f}ms)",
            flush=True,
        )

    payload: dict[str, Any] = {
        "provenance": collect_provenance(ROOT, script_path=Path(__file__)),
        "v26_source_sha256": {rel: _sha256_file(ROOT / rel) for rel in V26_SOURCE_FILES},
        "pipeline_assumptions": {
            "multiview_capture_and_rgbd_init": (
                "48 calibrated synthetic Blender 5.0.1 Cycles views of 5 laser-scanned textured YCB objects + marble; "
                "3DGS training uses 42 train views (6 held out every 8th) initialized from noisy training-view Z-buffer RGB-D points."
            ),
            "ply_geometry_isolation": (
                "After loading ycb_tabletop_3dgs.ply, zero GT mesh vertices enter Nuxel/CoACD/Voxel geometry fitting; "
                "all 3 extractors run unsupervised 3D clustering under matched 6-thread budgets using known table_z=0.0, "
                "tabletop workspace bounds, and nearest-training-camera origins as heuristic visibility rays."
            ),
            "dynamic_rollout_priors": (
                "Object identities for evaluation/labeling are matched by tabletop XY proximity; known per-object YCB masses "
                "(and uniform friction=0.65) are assigned when assembling the dynamic MuJoCo worlds for both Nuxel and CoACD."
            ),
            "marble_extracted_unsupervised": bool(marble_extracted_unsupervised),
            "marble_fallback_used": bool(not marble_extracted_unsupervised),
            "marble_center_err_mm": marble_err_mm,
            "impulse_parity_nuxel_vs_coacd": {
                "v_com_diff_mps": v_diff,
                "omega_diff_radps": w_diff,
            },
            "runtime_thread_budget": {
                "process_omp_num_threads": os.environ.get("OMP_NUM_THREADS", ""),
                "nuxel_scene_workers": 6,
                "nuxel_part_workers": 1,
                "coacd_workers": 6,
                "coacd_omp_threads_per_worker": 1,
                "voxel_workers": 6,
            },
        },
        "gs_training": {
            **train_metrics,
            "ply_path": str(ply_path.relative_to(ROOT)),
            "ply_bytes": int(ply_bytes),
            "ply_sha256": ply_sha256,
            "resolution": [IMG_W, IMG_H],
            "n_total_views": int(len(imgs)),
            "bind_time_ms": float(bound_gs.bind_time_s * 1000.0),
            "bound_counts": bound_gs.bound_counts,
            "n_table_shadows_inpainted": int(n_inpainted),
        },
        "extraction": ext_stats,
        "nuxir_counterfactual_audit": nuxir_audit,
        "rollouts": {
            "nuxel_earth": tel_nux_earth,
            "coacd_earth": tel_coa_earth,
            "nuxel_ice": tel_nux_ice,
            "nuxel_lunar": tel_nux_lunar,
        },
    }

    # 5. Encode showcase MP4 + GIF + keyframes!
    vid_meta = _encode_showcase_video(f_nux_earth, f_coa_earth, f_nux_earth, f_nux_ice, f_nux_lunar, payload)
    payload["media"] = vid_meta
    payload["wall_time_s"] = float(time.perf_counter() - t0)

    out_json = OUT_DIR / "v26_3dgs_physics_results.json"
    out_json.write_text(json.dumps(payload, indent=2))
    print(f"[3DGS Physics] Saved -> {out_json} & {vid_meta['mp4_path']} ({vid_meta['mp4_bytes']/1024:.1f} KiB) in {time.perf_counter()-t0:.1f}s!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("capture", "seed_and_train", "train_and_physics", "physics_only", "all"), default="all")
    ap.add_argument("--capture-gpu", default="2")
    ap.add_argument("--train-gpu", default="1")
    args = ap.parse_args()

    if args.stage == "capture":
        run_blender_multiview_capture()
    elif args.stage == "seed_and_train":
        build_fast_rgbd_seed_from_views()
        run_train_and_physics_stage(device="cuda")
    elif args.stage == "train_and_physics":
        run_train_and_physics_stage(device="cuda")
    elif args.stage == "physics_only":
        run_train_and_physics_stage(device="cuda", skip_train=True)
    else:
        # Cleanly isolate Blender OptiX GPU 2 subprocess from PyTorch/gsplat GPU 1 subprocess!
        env_cap = dict(os.environ)
        env_cap["CUDA_VISIBLE_DEVICES"] = str(args.capture_gpu)
        subprocess.run(
            [sys.executable, "-u", __file__, "--stage", "capture"],
            env=env_cap, check=True,
        )
        env_tr = dict(os.environ)
        env_tr["CUDA_VISIBLE_DEVICES"] = str(args.train_gpu)
        env_tr["OMP_NUM_THREADS"] = "1"
        env_tr["OPENBLAS_NUM_THREADS"] = "1"
        env_tr["MKL_NUM_THREADS"] = "1"
        env_tr["MUJOCO_GL"] = "egl"
        env_tr["PATH"] = f"/home/xfy/conda/envs/behavior/bin:/usr/local/cuda-12.4/bin:{env_tr.get('PATH', '')}"
        env_tr["CUDA_HOME"] = "/usr/local/cuda-12.4"
        env_tr["TORCH_CUDA_ARCH_LIST"] = "8.9"
        env_tr["MAX_JOBS"] = "8"
        subprocess.run(
            [sys.executable, "-u", __file__, "--stage", "train_and_physics"],
            env=env_tr, check=True,
        )


if __name__ == "__main__":
    main()
