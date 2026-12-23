"""Nuxel v2.4 Physical AI Showdown (`Nuxel-PhysAI-Bench`): Real-to-Sim-to-Interact.

Evaluates competing 3D representations end-to-end across ALL 4 axes — Speed, Size,
Accuracy, and Physical AI Interaction Quality — inside a ZERO-CIRCULARITY ground-truth
MuJoCo 4.1 simulator built from REAL laser-scanned YCB meshes (high-fidelity CoACD hulls).

Suite A — Multi-Axis 3D Representation Benchmark (Simulated Noisy 3-View RealSense D435 Scans):
  - 8 real YCB hollow vessels (`024_bowl`, `025_mug`, `065-a/d/e/g/h/j_cups`) + 6 solid controls
  - Competitors (all given identical noisy 3-view depth scans; SOR sigma=3.8 for SOR-based methods, while `Raw_L2_SQ` intentionally skips SOR as an uncleaned classical baseline):
      1. `OBB_SOR`        (Oriented Bounding Box)
      2. `ConvexHull_SOR` (MuJoCo native convex mesh hull)
      3. `Raw_L2_SQ`      (Classical single solid Superquadric)
      4. `Voxel_Closed`   (Steel-manned 6 mm morphological-closed voxel boxes with floor base)
      5. `Mesh_CoACD`     (Steel-manned 5.0 mm Marching Cubes surface + official CoACD hulls)
      6. `Real2Nuxel_Fast` (Our C99 IRLS Levenberg-Marquardt Superquadric + Hollow CSG)

Suite B — Closed-Loop Physical AI Task ("Fragile Hollow-Vessel Push-Glide & Cavity Drop-In"):
  - Real laser-scanned YCB CoACD ground-truth MuJoCo 4.1 environment (ZERO Nuxels in GT!)
  - Visually unobservable episode physics:
      * Table sliding friction mu_true in [0.14, 0.56] (isotropic elliptic Coulomb cone)
      * Vessel mass m_true in [0.06, 0.26] kg
      * Wall crush threshold F_yield_true (causal noisy safety prior only, zero leakage)
      * Arbitrary 360-deg vessel yaw (randomizing 025_mug handle angle!)
      * Realistic hand-eye RGB-D calibration bias cam_bias_xy in [-13 mm, +13 mm]^2
  - Workspace reach barrier at x_ee <= 0.105 m; overhead precision 8 mm marble dispenser
    at x_goal in [0.200, 0.250] m, y_goal in [-0.022, +0.022] m.
  - Strictly causal 400 Hz vector-summed EE-to-vessel contact force crush detection
    (excluding table support gravity `mg`) + exact 16-ray 360-deg C++ MuJoCo ray encirclement
    verifying marble containment inside the TRUE laser-scanned YCB CoACD vessel mesh.
"""

from __future__ import annotations

import contextlib
import json
import math
import struct
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import mujoco
import numpy as np
import trimesh
from scipy.ndimage import binary_closing, distance_transform_edt, label as nd_label
from skimage.measure import marching_cubes

from .bridges.mujoco_bridge import compile_to_mujoco_xml, geom_support_half_z
from .primitives import GaussianParam, MaterialBelief, Nuxel, NuxelBody, quat_to_rotmat
from .real_fit import _evaluate_mujoco_marble_containment
from .world import NuxelWorld
from .field import PhysicsField

G_ACCEL = 9.81
SIM_DT = 0.0025       # 400 Hz physics substeps
CTRL_SUBSTEPS = 4     # 100 Hz real-time control loop (0.01 s)
CTRL_DT = SIM_DT * CTRL_SUBSTEPS
EE_HALF_X = 0.006     # Smooth flat Cartesian pusher paddle (12 mm thick, 44 mm wide, 16 mm tall)
EE_HALF_Y = 0.022
EE_HALF_Z = 0.008
EE_RADIUS = EE_HALF_X # Contact face offset along paddle normal
EE_MASS = 0.10
X_BARRIER = 0.105     # Robot workspace reach boundary (dispenser is at 0.200-0.250 m)
MARBLE_RADIUS = 0.008 # 8 mm payload marble

HOLLOW_YCB_OBJS = [
    "024_bowl",
    "025_mug",
    "065-a_cups",
    "065-d_cups",
    "065-e_cups",
    "065-g_cups",
    "065-h_cups",
    "065-j_cups",
]

SOLID_YCB_OBJS = [
    ("003_cracker_box", "box", 0.411),
    ("008_pudding_box", "box", 0.187),
    ("077_rubiks_cube", "box", 0.094),
    ("005_tomato_soup_can", "round", 0.349),
    ("002_master_chef_can", "round", 0.414),
    ("013_apple", "round", 0.068),
]


def _run_coacd_subprocess(
    verts: np.ndarray,
    faces: np.ndarray,
    *,
    threshold: float = 0.055,
    max_hulls: int = 20,
    prep_res: int = 22,
    mcts_iters: int = 45,
    omp_threads: int = 4,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Run official CoACD in an isolated clean worker process (avoids libomp clash with PyTorch; raises on failure)."""
    import os
    env_sub = dict(os.environ)
    env_sub["OMP_NUM_THREADS"] = str(max(1, int(omp_threads)))
    with tempfile.TemporaryDirectory() as td:
        in_p = Path(td) / "in.npz"
        out_p = Path(td) / "out.npz"
        np.savez(in_p, v=np.asarray(verts, dtype=np.float64), f=np.asarray(faces, dtype=np.int32))
        code = (
            "import coacd, numpy as np\n"
            "coacd.set_log_level('error')\n"
            f"d = np.load({str(in_p)!r})\n"
            f"parts = coacd.run_coacd(coacd.Mesh(d['v'], d['f']), threshold={threshold}, max_convex_hull={max_hulls}, preprocess_resolution={prep_res}, resolution=700, mcts_iterations={mcts_iters})\n"
            "kw = {'n': np.array([len(parts)], dtype=np.int32)}\n"
            "for i, (hv, hf) in enumerate(parts):\n"
            "    kw[f'v{i}'] = np.asarray(hv, dtype=np.float64)\n"
            "    kw[f'f{i}'] = np.asarray(hf, dtype=np.int32)\n"
            f"np.savez({str(out_p)!r}, **kw)\n"
        )
        res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env_sub)
        if res.returncode != 0 or not out_p.exists():
            raise RuntimeError(
                f"CoACD subprocess failed (exit={res.returncode}): {res.stderr.strip()[:400]}"
            )
        d = np.load(out_p)
        n = int(d["n"][0])
        if n <= 0:
            raise RuntimeError("CoACD subprocess returned 0 convex hulls")
        return [(d[f"v{i}"], d[f"f{i}"]) for i in range(n)]


def serialize_mesh_wire_stats(parts: list[tuple[np.ndarray, np.ndarray]], mass_kg: float, friction: float = 0.45) -> dict[str, int]:
    """Unified UTF-8 JSON wire, zlib compressed, and actual packed float32/int32 binary byte metrics."""
    hulls_payload = []
    bin_chunks = [struct.pack("<4sIff", b"MESH", len(parts), float(mass_kg), float(friction))]
    for v, f in parts:
        va = np.asarray(v, dtype=np.float32)
        fa = np.asarray(f, dtype=np.int32)
        hulls_payload.append({
            "v": np.round(np.asarray(v, dtype=np.float64) * 1000.0, 1).tolist(),
            "f": fa.tolist(),
        })
        bin_chunks.append(struct.pack("<II", len(va), len(fa)))
        bin_chunks.append(va.tobytes())
        bin_chunks.append(fa.tobytes())
    wire_str = json.dumps(
        {"type": "mesh_hulls", "mass_kg": round(float(mass_kg), 4), "mu": round(float(friction), 3), "hulls": hulls_payload},
        separators=(",", ":"),
    )
    wire_bytes = wire_str.encode("utf-8")
    raw_bin_buf = b"".join(bin_chunks)
    return {
        "wire_utf8_bytes": len(wire_bytes),
        "wire_zlib_bytes": len(zlib.compress(wire_bytes, level=6)),
        "raw_bin_bytes": len(raw_bin_buf),
    }


def serialize_voxel_wire_stats(centers: np.ndarray, vox: float, mass_kg: float, friction: float = 0.45) -> dict[str, int]:
    """Unified UTF-8 JSON wire, zlib compressed, and actual packed float32 binary byte metrics."""
    c_arr = np.asarray(centers, dtype=np.float64)
    c_f32 = np.asarray(c_arr, dtype=np.float32)
    wire_str = json.dumps(
        {
            "type": "voxel_grid",
            "pitch_mm": round(float(vox * 1000.0), 2),
            "mass_kg": round(float(mass_kg), 4),
            "mu": round(float(friction), 3),
            "c_mm": np.round(c_arr * 1000.0, 1).tolist(),
        },
        separators=(",", ":"),
    )
    wire_bytes = wire_str.encode("utf-8")
    raw_bin_buf = struct.pack("<4sIfff", b"VOXL", len(c_f32), float(vox), float(mass_kg), float(friction)) + c_f32.tobytes()
    return {
        "wire_utf8_bytes": len(wire_bytes),
        "wire_zlib_bytes": len(zlib.compress(wire_bytes, level=6)),
        "raw_bin_bytes": len(raw_bin_buf),
    }


def serialize_nuxel_wire_stats(body: NuxelBody) -> dict[str, int]:
    """Unified UTF-8 codec wire, zlib compressed, and actual packed float32 binary byte metrics for Nuxel/OBB/SQ."""
    from .tokenizer import encode_world_codec

    wire_bytes = encode_world_codec(NuxelWorld(field=PhysicsField(), bodies=[body])).encode("utf-8")
    bin_chunks = [struct.pack("<4sI", b"NUXL", len(body.nuxels))]
    for p in body.nuxels:
        bel = p.belief
        mass_v = float(bel.mass_kg.mean) if bel is not None else 0.12
        mu_v = float(bel.friction.mean) if bel is not None else 0.45
        bin_chunks.append(
            struct.pack(
                "<3f4f3f2f2f2f2fi",
                float(p.pos[0]), float(p.pos[1]), float(p.pos[2]),
                float(p.quat[0]), float(p.quat[1]), float(p.quat[2]), float(p.quat[3]),
                float(p.size[0]), float(p.size[1]), float(p.size[2]),
                float(p.eps[0]), float(p.eps[1]),
                float(p.taper[0]), float(p.taper[1]),
                float(p.bend[0]), float(p.bend[1]),
                mass_v, mu_v, int(p.sign),
            )
        )
    raw_bin_buf = b"".join(bin_chunks)
    return {
        "wire_utf8_bytes": len(wire_bytes),
        "wire_zlib_bytes": len(zlib.compress(wire_bytes, level=6)),
        "raw_bin_bytes": len(raw_bin_buf),
    }


def _sample_exposed_voxel_surface(grid: np.ndarray, lo: np.ndarray, vox: float, n_samples: int = 2000, seed: int = 42) -> np.ndarray:
    """Build true exterior-air-exposed boundary triangle mesh of occupied voxels (excluding shared internal faces
    and sealed interior cavities via 6-connected exterior flood-fill) and sample `n_samples` uniform surface points."""
    padded = np.pad(grid, 1, mode="constant", constant_values=False)
    occ = np.argwhere(grid)
    if len(occ) == 0:
        return np.zeros((0, 3), dtype=np.float64)
    # 6-connected exterior air component starting from padded corner (0, 0, 0)
    air_labels, _ = nd_label(~padded)
    ext_air = air_labels == int(air_labels[0, 0, 0])
    # 6 axis-aligned face offsets and quad corner templates in unit-voxel coords
    face_defs = [
        ((-1, 0, 0), [(0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)]),
        ((1, 0, 0), [(1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)]),
        ((0, -1, 0), [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)]),
        ((0, 1, 0), [(0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0)]),
        ((0, 0, -1), [(0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0)]),
        ((0, 0, 1), [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]),
    ]
    verts_list = []
    faces_list = []
    v_off = 0
    for (dx, dy, dz), corners in face_defs:
        is_ext = ext_air[occ[:, 0] + 1 + dx, occ[:, 1] + 1 + dy, occ[:, 2] + 1 + dz]
        exposed = occ[is_ext]
        if len(exposed) == 0:
            continue
        k_n = len(exposed)
        base = lo[None, :] + exposed * vox
        c_arr = np.asarray(corners, dtype=np.float64) * vox  # (4, 3)
        quads = base[:, None, :] + c_arr[None, :, :]  # (k_n, 4, 3)
        verts_list.append(quads.reshape(-1, 3))
        idx0 = v_off + np.arange(k_n, dtype=np.int32) * 4
        t1 = np.column_stack([idx0, idx0 + 1, idx0 + 2])
        t2 = np.column_stack([idx0, idx0 + 2, idx0 + 3])
        faces_list.append(np.vstack([t1, t2]))
        v_off += k_n * 4
    tm = trimesh.Trimesh(vertices=np.vstack(verts_list), faces=np.vstack(faces_list), process=False)
    surf, _ = trimesh.sample.sample_surface(tm, n_samples, seed=seed)
    return np.asarray(surf, dtype=np.float64)


def sample_nuxel_mujoco_collision_surface(body: NuxelBody, n_samples: int = 2000, seed: int = 42) -> np.ndarray:
    """Sample `n_samples` uniform surface points directly from the compiled MuJoCo collision proxy geoms of a NuxelBody."""
    b_copy = body.clone()
    b_copy.regime = "rigid"
    xml = compile_to_mujoco_xml(NuxelWorld(field=PhysicsField(), bodies=[b_copy]), timestep=0.002, include_floor=False)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    v_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, b_copy.id)
    meshes: list[trimesh.Trimesh] = []
    for gid in range(model.ngeom):
        if int(model.geom_bodyid[gid]) != v_bid:
            continue
        gtype = int(model.geom_type[gid])
        sz = np.asarray(model.geom_size[gid], dtype=np.float64)
        if gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
            gm = trimesh.creation.box(extents=2.0 * sz)
        elif gtype == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
            gm = trimesh.creation.cylinder(radius=float(sz[0]), height=2.0 * float(sz[1]), sections=32)
        elif gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
            gm = trimesh.creation.icosphere(subdivisions=3, radius=float(sz[0]))
        elif gtype == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
            gm = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
            gm.apply_scale(sz)
        elif gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
            gm = trimesh.creation.capsule(height=2.0 * float(sz[1]), radius=float(sz[0]), count=[16, 16])
        else:
            continue
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = data.geom_xmat[gid].reshape(3, 3)
        T[:3, 3] = data.geom_xpos[gid]
        gm.apply_transform(T)
        meshes.append(gm)
    if not meshes:
        return np.zeros((0, 3), dtype=np.float64)
    cat_tm = trimesh.util.concatenate(meshes)
    surf, _ = trimesh.sample.sample_surface(cat_tm, n_samples, seed=seed)
    return np.asarray(surf, dtype=np.float64)


def nuxel_directional_support_radius(
    prim: Nuxel,
    dir_xy: np.ndarray,
    z_min: float,
    z_max: float,
    *,
    n_eta: int = 37,
    n_omega: int = 72,
) -> float:
    """Numerical directional support radius approximation (37x72 angular surface grid) of a 3D
    rotated/tapered superquadric along unit vector `dir_xy`, restricted to vertical slice `z in [z_min, z_max]`.

    Evaluates the parametric superquadric surface with full 3D rotation `quat`, both half-axes
    `size[0], size[1]`, shape exponents `eps[0], eps[1]`, and Barr taper `taper[0], taper[1]`,
    returning max dot(p_world_xy - pos_xy, dir_xy) over sampled surface points in `[z_min, z_max]`.
    """
    u = np.asarray(dir_xy, dtype=np.float64)[:2]
    un = float(np.linalg.norm(u))
    if un < 1e-12:
        raise ValueError("dir_xy must be non-zero")
    u = u / un

    ax, ay, az = [max(float(s), 1e-4) for s in prim.size]
    e1 = float(np.clip(prim.eps[0], 0.08, 2.5))
    e2 = float(np.clip(prim.eps[1], 0.08, 2.5))
    kx, ky = float(prim.taper[0]), float(prim.taper[1])
    R = quat_to_rotmat(prim.quat)

    etas = np.linspace(-0.5 * math.pi, 0.5 * math.pi, n_eta)
    omegas = np.linspace(-math.pi, math.pi, n_omega, endpoint=False)
    ee, oo = np.meshgrid(etas, omegas, indexing="ij")
    ce = np.cos(ee)
    se = np.sin(ee)
    co = np.cos(oo)
    so = np.sin(oo)

    c_e1 = np.sign(ce) * (np.abs(ce) ** e1)
    s_e1 = np.sign(se) * (np.abs(se) ** e1)
    c_e2 = np.sign(co) * (np.abs(co) ** e2)
    s_e2 = np.sign(so) * (np.abs(so) ** e2)

    z_loc = az * s_e1
    z_norm = np.clip(z_loc / az, -1.0, 1.0)
    sx = np.maximum(1.0 + kx * z_norm, 0.15)
    sy = np.maximum(1.0 + ky * z_norm, 0.15)
    x_loc = ax * sx * c_e1 * c_e2
    y_loc = ay * sy * c_e1 * s_e2

    pts_loc = np.stack([x_loc.ravel(), y_loc.ravel(), z_loc.ravel()], axis=1)
    pts_w = pts_loc @ R.T + prim.pos[None, :]
    in_band = (pts_w[:, 2] >= float(z_min)) & (pts_w[:, 2] <= float(z_max))
    if not np.any(in_band):
        # Fallback to full-body directional support if paddle slice falls slightly outside primitive Z span
        sel = pts_w
    else:
        sel = pts_w[in_band]
    proj = (sel[:, 0] - float(prim.pos[0])) * u[0] + (sel[:, 1] - float(prim.pos[1])) * u[1]
    return float(max(0.008, float(np.max(proj))))


def surface_directional_support_radius(
    surface_pts: np.ndarray,
    center_xy: np.ndarray,
    dir_xy: np.ndarray,
    z_min: float,
    z_max: float,
    fallback_r: float,
) -> float:
    """Representation-native directional outer wall support radius from mesh/voxel surface points."""
    u = np.asarray(dir_xy, dtype=np.float64)[:2]
    un = float(np.linalg.norm(u))
    if un < 1e-12:
        return float(fallback_r)
    u = u / un
    u_perp = np.array([-u[1], u[0]], dtype=np.float64)
    band = surface_pts[(surface_pts[:, 2] >= float(z_min)) & (surface_pts[:, 2] <= float(z_max))]
    if len(band) < 6:
        return float(fallback_r)
    rel = band[:, :2] - np.asarray(center_xy, dtype=np.float64)[None, :]
    p_along = rel @ u
    p_perp = np.abs(rel @ u_perp)
    # Match physical paddle half-width EE_HALF_Y along the tangent direction
    in_strip = (p_along > 0.005) & (p_perp <= EE_HALF_Y + 0.004)
    if int(np.sum(in_strip)) < 4:
        in_strip = p_along > 0.005
    if int(np.sum(in_strip)) < 4:
        return float(fallback_r)
    return float(max(0.010, float(np.percentile(p_along[in_strip], 92))))


def estimate_cavity_center_from_voxel_or_mesh(pts_surface: np.ndarray, z_min: float, z_max: float) -> tuple[np.ndarray, float]:
    """Generic top-rim ring centroid estimator (gives Voxel & Mesh+CoACD a fair shot at cavity localization)."""
    H = max(z_max - z_min, 0.02)
    rim = pts_surface[pts_surface[:, 2] >= z_min + 0.78 * H]
    if len(rim) < 12:
        c = 0.5 * (pts_surface.min(axis=0)[:2] + pts_surface.max(axis=0)[:2])
        r = 0.25 * float(np.linalg.norm(pts_surface.max(axis=0)[:2] - pts_surface.min(axis=0)[:2]))
        return c, max(r, 0.015)
    xy_med = np.median(rim[:, :2], axis=0)
    rr = np.linalg.norm(rim[:, :2] - xy_med[None, :], axis=1)
    core = rim[rr <= max(float(np.percentile(rr, 85)) * 1.08, 0.015)]
    if len(core) < 8:
        core = rim
    c = np.mean(core[:, :2], axis=0)
    r = float(np.median(np.linalg.norm(core[:, :2] - c[None, :], axis=1)))
    return c, max(r, 0.015)


def build_voxel_closed_rep(pts_sor: np.ndarray, vox: float = 0.006, table_z: float = 0.0, mass_kg: float = 0.12) -> dict[str, Any]:
    """Steel-manned 6 mm Voxel Grid representation with 3D morphological closing + solid floor base."""
    t0 = time.perf_counter()
    lo = pts_sor.min(axis=0) - vox
    lo[2] = min(lo[2], table_z)
    hi = pts_sor.max(axis=0) + vox
    shape = np.ceil((hi - lo) / vox).astype(int) + 1
    grid = np.zeros(shape, dtype=bool)
    ijk = np.clip(np.floor((pts_sor - lo) / vox).astype(int), 0, shape - 1)
    grid[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True
    # Morphological 1-voxel closing repairs sparse 3-view scan pinholes in walls
    grid = binary_closing(grid, iterations=1)
    # Close unseen table-contact footprint at z_idx=0 so marbles don't leak through unobserved underside
    xy_foot = np.any(grid[:, :, : min(3, shape[2])], axis=2)
    if np.any(xy_foot):
        from scipy.ndimage import binary_fill_holes
        grid[:, :, 0] |= binary_fill_holes(xy_foot)
    occ = np.argwhere(grid)
    centers = lo + (occ + 0.5) * vox
    parts = [(c, np.full(3, 0.5 * vox)) for c in centers]
    dt_ms = (time.perf_counter() - t0) * 1000.0
    wire = serialize_voxel_wire_stats(centers, vox, mass_kg)
    surf_exposed = _sample_exposed_voxel_surface(grid, lo, vox, n_samples=2000, seed=42)
    return {
        "parts": parts,
        "surface_pts": surf_exposed,
        "voxel_centers": centers,
        "bytes": wire["wire_utf8_bytes"],
        "wire_utf8_bytes": wire["wire_utf8_bytes"],
        "wire_zlib_bytes": wire["wire_zlib_bytes"],
        "raw_bin_bytes": wire["raw_bin_bytes"],
        "fit_ms": dt_ms,
        "n_geoms": len(parts),
    }


def build_mesh_coacd_rep(
    pts_sor: np.ndarray,
    vox: float = 0.005,
    table_z: float = 0.0,
    mass_kg: float = 0.12,
    omp_threads: int = 4,
) -> dict[str, Any]:
    """Steel-manned Volumetric Marching Cubes (5.0 mm) + official CoACD convex decomposition."""
    t0 = time.perf_counter()
    lo = pts_sor.min(axis=0) - 3 * vox
    lo[2] = min(lo[2], table_z - vox)
    hi = pts_sor.max(axis=0) + 3 * vox
    shape = np.ceil((hi - lo) / vox).astype(int) + 1
    grid = np.zeros(shape, dtype=bool)
    ijk = np.clip(np.floor((pts_sor - lo) / vox).astype(int), 0, shape - 1)
    grid[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True
    # Fill unobserved bottom footprint on table plane so Marching Cubes forms a closed floor
    from scipy.ndimage import binary_fill_holes
    z0_idx = int(np.clip(round((table_z - lo[2]) / vox), 0, shape[2] - 1))
    xy_foot = np.any(grid[:, :, z0_idx : min(z0_idx + 4, shape[2])], axis=2)
    if np.any(xy_foot):
        grid[:, :, z0_idx] |= binary_fill_holes(xy_foot)
    dist = distance_transform_edt(~grid) * vox
    verts, faces, _, _ = marching_cubes(dist, level=vox * 1.15, spacing=(vox, vox, vox))
    verts = verts + lo
    tm = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    parts = _run_coacd_subprocess(
        tm.vertices, tm.faces, threshold=0.055, max_hulls=20, prep_res=22, mcts_iters=45, omp_threads=omp_threads
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    wire = serialize_mesh_wire_stats(parts, mass_kg)
    pre_surf, _ = trimesh.sample.sample_surface(tm, 2000, seed=42)
    # Sample 2,000 uniform surface points from the ACTUAL FINAL CoACD collision hulls!
    hull_meshes = [trimesh.Trimesh(vertices=v, faces=f, process=False) for v, f in parts if len(v) >= 4 and len(f) >= 4]
    coacd_tm = trimesh.util.concatenate(hull_meshes)
    coacd_surf, _ = trimesh.sample.sample_surface(coacd_tm, 2000, seed=42)
    return {
        "mesh": tm,
        "parts": parts,
        "surface_pts": np.asarray(coacd_surf, dtype=np.float64),
        "pre_coacd_surface_pts": np.asarray(pre_surf, dtype=np.float64),
        "bytes": wire["wire_utf8_bytes"],
        "wire_utf8_bytes": wire["wire_utf8_bytes"],
        "wire_zlib_bytes": wire["wire_zlib_bytes"],
        "raw_bin_bytes": wire["raw_bin_bytes"],
        "fit_ms": dt_ms,
        "n_geoms": len(parts),
    }


def _classify_suite_a_outcome(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    v_bid: int,
    m_bid: int,
    marble_r: float,
    drop_xy: tuple[float, float],
) -> dict[str, Any]:
    """Unified Suite A marble-drop containment evaluator + raw contact & height evidence."""
    cont, mz_mm, vtop_m = _evaluate_mujoco_marble_containment(model, data, v_bid, m_bid, marble_r)
    v_gids = {g for g in range(model.ngeom) if int(model.geom_bodyid[g]) == v_bid}
    m_gids = {g for g in range(model.ngeom) if int(model.geom_bodyid[g]) == m_bid}
    floor_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    touches_floor = False
    touches_vessel = False
    active_vessel_contacts = 0
    active_upward_vessel_contacts = 0
    for ci in range(int(data.ncon)):
        c = data.contact[ci]
        # Strict active-solver contact guard (matches real_fit.py L3158)
        if int(c.exclude) != 0 or int(c.efc_address) < 0 or float(c.dist) > 1e-4:
            continue
        g1, g2 = int(c.geom1), int(c.geom2)
        if (g1 in m_gids and g2 == floor_gid) or (g2 in m_gids and g1 == floor_gid):
            touches_floor = True
        if (g1 in m_gids and g2 in v_gids) or (g2 in m_gids and g1 in v_gids):
            touches_vessel = True
            active_vessel_contacts += 1
            b2 = int(model.geom_bodyid[g2])
            n_on_marble_z = float(c.frame[2]) if b2 == int(m_bid) else -float(c.frame[2])
            if n_on_marble_z > 0.20:
                active_upward_vessel_contacts += 1
    # Strict v2.4 active-support containment: zero hovering ray-only fallback!
    cont_strict = bool(cont and (not touches_floor) and (active_upward_vessel_contacts >= 1))
    mp = data.xpos[m_bid]
    vp = data.xipos[v_bid]
    rel_speed = float(np.linalg.norm(data.cvel[m_bid, 3:6] - data.cvel[v_bid, 3:6]))
    r_drop_mm = float(math.hypot(float(mp[0] - vp[0] - drop_xy[0]), float(mp[1] - vp[1] - drop_xy[1])) * 1000.0)
    vtop_mm = float(vtop_m * 1000.0)
    R_v = data.xmat[v_bid].reshape(3, 3)
    tilt_deg = math.degrees(math.acos(float(np.clip(R_v[2, 2], -1.0, 1.0))))
    if cont_strict:
        tag = "CAUGHT"
    elif tilt_deg > 25.0:
        tag = "TIPPED"
    elif touches_floor and (not touches_vessel) and r_drop_mm <= 45.0:
        tag = "LEAKED_FLOOR"
    elif mz_mm >= vtop_mm - 5.0 and touches_vessel:
        tag = "BLOCKED_TOP"
    elif touches_floor:
        tag = "BOUNCED_OUT"
    else:
        tag = "FAILED"
    return {
        "marble_contained": bool(cont_strict),
        "marble_z_mm": float(mz_mm),
        "vessel_top_mm": vtop_mm,
        "marble_r_mm": r_drop_mm,
        "marble_touches_floor": bool(touches_floor),
        "marble_touches_vessel": bool(touches_vessel),
        "marble_active_contact_count": int(active_vessel_contacts),
        "marble_active_upward_contact_count": int(active_upward_vessel_contacts),
        "marble_rel_speed_mps": float(rel_speed),
        "vessel_tilt_deg": float(tilt_deg),
        "outcome_tag": tag,
    }


def eval_parts_in_mujoco(parts: list, mass_kg: float = 0.12, marble_r: float = MARBLE_RADIUS, drop_xy: tuple[float, float] | None = None) -> dict[str, Any]:
    """Unified Suite A MuJoCo 4.1 benchmark for mesh hulls or voxel boxes (500 steps vessel+marble, 1.0s)."""
    if not parts:
        raise ValueError("eval_parts_in_mujoco received empty parts list")
    t_exp0 = time.perf_counter()
    is_mesh = bool(len(parts[0]) == 2 and isinstance(parts[0][0], np.ndarray) and parts[0][0].ndim == 2)
    td_cm = tempfile.TemporaryDirectory() if is_mesh else contextlib.nullcontext()
    with td_cm as td:
        assets_xml, geoms_xml, all_v = [], [], []
        if is_mesh:
            td_p = Path(td)
            for i, (v, f) in enumerate(parts):
                v = np.asarray(v, dtype=np.float64)
                f = np.asarray(f, dtype=np.int32)
                if len(v) < 4 or len(f) < 4:
                    continue
                all_v.append(v)
                stl_p = td_p / f"h{i}.stl"
                trimesh.Trimesh(vertices=v, faces=f, process=False).export(str(stl_p))
                assets_xml.append(f'<mesh name="h{i}" file="{stl_p}"/>')
                geoms_xml.append(
                    f'<geom name="g{i}" type="mesh" mesh="h{i}" '
                    f'friction="0.45 0.005 0.0001" solref="0.004 1.0" solimp="0.95 0.99 0.001"/>'
                )
        else:
            for i, (p, hs) in enumerate(parts):
                all_v.append(np.vstack([p - hs, p + hs]))
                geoms_xml.append(
                    f'<geom name="g{i}" type="box" pos="{p[0]:.5f} {p[1]:.5f} {p[2]:.5f}" '
                    f'size="{hs[0]:.5f} {hs[1]:.5f} {hs[2]:.5f}" '
                    f'friction="0.45 0.005 0.0001" solref="0.004 1.0" solimp="0.95 0.99 0.001"/>'
                )
        if not geoms_xml:
            raise ValueError("eval_parts_in_mujoco produced 0 valid geoms")
        all_v_cat = np.vstack(all_v)
        z_min, z_max = float(all_v_cat[:, 2].min()), float(all_v_cat[:, 2].max())
        ext = np.maximum(all_v_cat.max(axis=0) - all_v_cat.min(axis=0), 0.02)
        ix = max(1e-5, mass_kg * (ext[1] ** 2 + ext[2] ** 2) / 12.0)
        iy = max(1e-5, mass_kg * (ext[0] ** 2 + ext[2] ** 2) / 12.0)
        iz = max(1e-5, mass_kg * (ext[0] ** 2 + ext[1] ** 2) / 12.0)
        m_inert = 0.4 * 0.015 * (marble_r ** 2)
        com_x = float(0.5 * (all_v_cat[:, 0].min() + all_v_cat[:, 0].max()))
        com_y = float(0.5 * (all_v_cat[:, 1].min() + all_v_cat[:, 1].max()))
        com_z = float(0.5 * (z_min + z_max))
        if drop_xy is None:
            cx, cy = com_x, com_y
        else:
            cx, cy = float(drop_xy[0]), float(drop_xy[1])
        z_shift = -z_min + 0.001
        xml = f"""<mujoco model="rep_eval">
  <compiler balanceinertia="true" angle="radian"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic"/>
  <asset>{"".join(assets_xml)}</asset>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 0.1" friction="0.45 0.005 0.0001" solref="0.004 1.0" solimp="0.95 0.99 0.001"/>
    <body name="vessel" pos="0 0 {z_shift:.9g}">
      <freejoint/>
      <inertial pos="{com_x:.9g} {com_y:.9g} {com_z:.9g}" quat="1 0 0 0" mass="{mass_kg:.9g}" diaginertia="{ix:.9g} {iy:.9g} {iz:.9g}"/>
      {"".join(geoms_xml)}
    </body>
    <body name="marble" pos="{cx:.9g} {cy:.9g} {z_max + z_shift + 0.05:.9g}">
      <freejoint/>
      <inertial pos="0 0 0" quat="1 0 0 0" mass="0.015" diaginertia="{m_inert:.8e} {m_inert:.8e} {m_inert:.8e}"/>
      <geom name="m_g" type="sphere" size="{marble_r}" mass="0.015" friction="0.45 0.005 0.0001" solref="0.004 1.0" solimp="0.95 0.99 0.001"/>
    </body>
  </worldbody>
</mujoco>"""
        export_ms = (time.perf_counter() - t_exp0) * 1000.0
        t_c0 = time.perf_counter()
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        compile_ms = (time.perf_counter() - t_c0) * 1000.0
        t_s0 = time.perf_counter()
        for _ in range(500):
            mujoco.mj_step(model, data)
        dt_s = max(time.perf_counter() - t_s0, 1e-9)
        v_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "vessel")
        m_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "marble")
        ev = _classify_suite_a_outcome(model, data, v_bid, m_bid, marble_r, (cx - com_x, cy - com_y))
        ev.update({
            "compiled": True,
            "export_ms": export_ms,
            "compile_ms": compile_ms,
            "fps": 500.0 / dt_s,
            "n_geoms": len(geoms_xml),
        })
        return ev


def eval_nuxel_body_in_mujoco(
    body: NuxelBody,
    mass_kg: float = 0.12,
    marble_r: float = MARBLE_RADIUS,
    drop_xy: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Unified Suite A MuJoCo 4.1 benchmark for Nuxel/OBB/SQ bodies — shared 500-step (1.0s)
    rigid-body protocol with matched sphere marble, 50mm drop clearance, 0.45 friction,
    stiff contact (solref='0.004 1.0', solimp='0.95 0.99 0.001'), world-aligned overall-AABB COM & inertia,
    and strict active-support audit."""
    t_exp0 = time.perf_counter()
    b_copy = body.clone()
    b_copy.regime = "rigid"
    solids = [p for p in b_copy.nuxels if p.sign > 0]
    p_ref = max(solids, key=lambda p: float(p.volume_estimate()))
    xy_ref = np.asarray(p_ref.pos[:2], dtype=np.float64).copy()
    z_min = min(float(p.pos[2]) - geom_support_half_z(p) for p in solids)
    shift = np.array([-float(xy_ref[0]), -float(xy_ref[1]), -z_min + 0.001], dtype=np.float64)
    for p in b_copy.nuxels:
        p.pos = p.pos + shift
    vessel_top_z0 = max(float(p.pos[2]) + geom_support_half_z(p) for p in solids)
    mx = 0.0 if drop_xy is None else float(drop_xy[0]) - float(xy_ref[0])
    my = 0.0 if drop_xy is None else float(drop_xy[1]) - float(xy_ref[1])
    marble_belief = MaterialBelief(
        mass_kg=GaussianParam(0.015, 0.0),
        friction=GaussianParam(0.45, 0.0),
        stiffness_npm=GaussianParam(25000.0, 0.0),
        damping_ratio=GaussianParam(0.9, 0.0),
        restitution=GaussianParam(0.0, 0.0),
    )
    marble_body = NuxelBody(
        "marble", "rigid",
        [Nuxel("m0", np.array([mx, my, vessel_top_z0 + 0.05], dtype=np.float64), np.array([1.0, 0.0, 0.0, 0.0]), np.full(3, marble_r), np.array([1.0, 1.0]), belief=marble_belief)],
    )
    xml = compile_to_mujoco_xml(NuxelWorld(field=PhysicsField(), bodies=[b_copy, marble_body]), timestep=0.002, include_floor=True)
    # Harmonize EVERY compiled MuJoCo parameter identically with `eval_parts_in_mujoco`:
    # integrator, cone, friction, solref, solimp, vessel inertia + identity quat, marble sphere inertia!
    root = ET.fromstring(xml)
    opt = root.find("option")
    if opt is None:
        opt = ET.SubElement(root, "option")
    opt.set("timestep", "0.002")
    opt.set("gravity", "0 0 -9.81")
    opt.set("integrator", "implicitfast")
    opt.set("cone", "elliptic")
    m_inert = 0.4 * 0.015 * (marble_r ** 2)
    com_w = np.zeros(3, dtype=np.float64)
    wb = root.find("worldbody")
    if wb is not None:
        for g in wb.iter("geom"):
            g.set("friction", "0.45 0.005 0.0001")
            g.set("solref", "0.004 1.0")
            g.set("solimp", "0.95 0.99 0.001")
            g.attrib.pop("priority", None)
        for b_el in wb.findall("body"):
            if b_el.get("name") == b_copy.id:
                iner = b_el.find("inertial")
                if iner is not None:
                    # Match `eval_parts_in_mujoco`: world-aligned overall-AABB COM & inertia across ALL solid primitives!
                    lo_aabb = np.min(
                        [p.pos - (np.abs(quat_to_rotmat(p.quat)) @ np.asarray(p.size, dtype=np.float64)) for p in solids],
                        axis=0,
                    )
                    hi_aabb = np.max(
                        [p.pos + (np.abs(quat_to_rotmat(p.quat)) @ np.asarray(p.size, dtype=np.float64)) for p in solids],
                        axis=0,
                    )
                    ext = np.maximum(hi_aabb - lo_aabb, 0.02)
                    ix = max(1e-5, mass_kg * (ext[1] ** 2 + ext[2] ** 2) / 12.0)
                    iy = max(1e-5, mass_kg * (ext[0] ** 2 + ext[2] ** 2) / 12.0)
                    iz = max(1e-5, mass_kg * (ext[0] ** 2 + ext[1] ** 2) / 12.0)
                    com_w = 0.5 * (lo_aabb + hi_aabb)
                    b_pos = np.fromstring(b_el.get("pos", "0 0 0"), sep=" ", dtype=np.float64)
                    b_quat = np.fromstring(b_el.get("quat", "1 0 0 0"), sep=" ", dtype=np.float64)
                    b_quat /= max(float(np.linalg.norm(b_quat)), 1e-12)
                    com_loc = quat_to_rotmat(b_quat).T @ (com_w - b_pos)
                    q_inv = np.array([b_quat[0], -b_quat[1], -b_quat[2], -b_quat[3]], dtype=np.float64)
                    iner.set("pos", f"{com_loc[0]:.9g} {com_loc[1]:.9g} {com_loc[2]:.9g}")
                    iner.set("quat", f"{q_inv[0]:.9g} {q_inv[1]:.9g} {q_inv[2]:.9g} {q_inv[3]:.9g}")
                    iner.set("mass", f"{mass_kg:.9g}")
                    iner.set("diaginertia", f"{ix:.9g} {iy:.9g} {iz:.9g}")
            elif b_el.get("name") == "marble":
                iner = b_el.find("inertial")
                if iner is not None:
                    iner.set("pos", "0 0 0")
                    iner.set("quat", "1 0 0 0")
                    iner.set("mass", "0.015")
                    iner.set("diaginertia", f"{m_inert:.8e} {m_inert:.8e} {m_inert:.8e}")
                for g_m in b_el.iter("geom"):
                    g_m.set("type", "sphere")
                    g_m.set("size", f"{marble_r:.9g}")
    xml_u = ET.tostring(root, encoding="unicode")
    export_ms = (time.perf_counter() - t_exp0) * 1000.0
    t_c0 = time.perf_counter()
    model = mujoco.MjModel.from_xml_string(xml_u)
    data = mujoco.MjData(model)
    compile_ms = (time.perf_counter() - t_c0) * 1000.0
    t_s0 = time.perf_counter()
    for _ in range(500):
        mujoco.mj_step(model, data)
    dt_s = max(time.perf_counter() - t_s0, 1e-9)
    v_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, b_copy.id)
    m_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "marble")
    n_vessel_geoms = sum(1 for g in range(model.ngeom) if int(model.geom_bodyid[g]) == v_bid)
    ev = _classify_suite_a_outcome(model, data, v_bid, m_bid, marble_r, (mx - float(com_w[0]), my - float(com_w[1])))
    ev.update({
        "compiled": True,
        "export_ms": export_ms,
        "compile_ms": compile_ms,
        "fps": 500.0 / dt_s,
        "n_geoms": n_vessel_geoms,
    })
    return ev


# ---------------------------------------------------------------------------
# Suite B: Zero-Circularity Real YCB CoACD MuJoCo 4.1 Manipulation Environment
# ---------------------------------------------------------------------------

@dataclass
class PhysAIEpisodeSpec:
    ep_id: int
    obj_name: str
    seed: int
    yaw_true: float
    y0_true: float
    goal_xy: np.ndarray        # (2,) overhead dispenser target in robot base frame
    cam_bias_xy: np.ndarray    # (2,) realistic static hand-eye calibration bias
    mu_true: float             # hidden table sliding friction [0.14, 0.56]
    mass_true: float           # hidden vessel mass [0.06, 0.26] kg
    f_prior_mean: float        # causal noisy wall-strength prior mean
    f_prior_std: float         # causal noisy wall-strength prior std (= 0.15 * mean)
    f_yield_true: float        # hidden true wall crush threshold


@dataclass
class PerceivedVesselModel:
    """Representation-native perceived geometry extracted strictly from simulated noisy 3-view RGB-D scan."""
    rep_name: str
    cavity_center_vis_xy: np.ndarray   # (2,) perceived cavity mouth center in camera frame
    r_outer_push: float                # perceived outer radius along push direction at z_push
    r_touch_x: float                   # directional outer support radius along clean_x_side over paddle Z span
    r_touch_y: float                   # directional outer support radius along clean_y_side over paddle Z span
    z_push: float                      # safe low push contact height
    height_m: float
    internal_sim_cavity_ok: bool       # live per-episode MuJoCo marble-drop pass on this episode's reconstruction
    internal_outcome_tag: str          # live per-episode internal marble-drop outcome tag
    internal_marble_z_mm: float        # live per-episode internal marble Z (mm)
    clean_x_side: float                # -1.0 or +1.0 (cleanest X side away from handle protrusion)
    clean_y_side: float                # +1.0 or -1.0 (cleanest Y side away from handle protrusion)
    fit_ms: float
    bytes_size: int
    raw_bin_bytes: int = 0
    internal_marble_active_contact_count: int = 0
    internal_marble_active_upward_contact_count: int = 0


class RealYCBCavityGlideEnv:
    """Ground-truth MuJoCo 4.1 tabletop environment using REAL laser-scanned YCB CoACD hulls.

    ZERO Nuxels exist in this simulator! Every contact, slide, tilt, crush force, and
    8 mm marble drop is simulated directly against the real decomposed YCB laser scan.
    """

    def __init__(self, cache_dir: Path, obj_name: str, spec: PhysAIEpisodeSpec) -> None:
        self.cache_dir = Path(cache_dir)
        self.obj_name = obj_name
        self.spec = spec
        self.manifest = json.loads((self.cache_dir / "manifest.json").read_text())
        self.obj_meta = self.manifest[obj_name]
        self.rng = np.random.default_rng(spec.seed * 997 + 13)
        self.H = float(self.obj_meta["height_m"])
        self.r_low = float(self.obj_meta["low_body_radius_m"])

        # Compile MuJoCo 4.1 world from cached GT YCB CoACD STL hulls
        obj_dir = self.cache_dir / obj_name
        assets_xml, geoms_xml = [], []
        mu_f = float(spec.mu_true)
        # Note: MuJoCo uses condim=3 friction = max(geom1, geom2); setting BOTH floor and vessel
        # sliding friction to mu_true ensures exact Coulomb friction = mu_true cleanly!
        for i, fname in enumerate(self.obj_meta["hull_files"]):
            p_stl = (obj_dir / fname).resolve()
            assets_xml.append(f'<mesh name="yh{i}" file="{p_stl}"/>')
            geoms_xml.append(
                f'<geom name="yg{i}" type="mesh" mesh="yh{i}" condim="3" '
                f'friction="{mu_f:.5f} 0.001 0.0001" solref="0.014 1.0" solimp="0.90 0.96 0.002"/>'
            )

        q_yaw = [math.cos(0.5 * spec.yaw_true), 0.0, 0.0, math.sin(0.5 * spec.yaw_true)]
        # Realistic inertia scaled cleanly with mass and outer geometry
        ixy = max(1e-4, spec.mass_true * (0.35 * self.r_low ** 2 + 0.12 * self.H ** 2))
        iz = max(1e-4, spec.mass_true * (0.70 * self.r_low ** 2))

        ee_x0 = -max(self.r_low + EE_RADIUS + 0.055, 0.11)
        ee_z0 = 0.025
        xml = f"""<mujoco model="real_ycb_{obj_name}">
  <option timestep="{SIM_DT}" gravity="0 0 -{G_ACCEL}" integrator="implicitfast" cone="elliptic" iterations="50"/>
  <asset>{"".join(assets_xml)}</asset>
  <worldbody>
    <geom name="table" type="plane" size="2.0 2.0 0.1" condim="3"
          friction="{mu_f:.5f} 0.001 0.0001" solref="0.014 1.0" solimp="0.90 0.96 0.002"/>
    <body name="vessel" pos="0.0 {spec.y0_true:.5f} 0.0006" quat="{q_yaw[0]:.6f} {q_yaw[1]:.6f} {q_yaw[2]:.6f} {q_yaw[3]:.6f}">
      <freejoint name="vessel_j"/>
      <inertial pos="0 0 {0.36 * self.H:.5f}" mass="{spec.mass_true:.5f}" diaginertia="{ixy:.6f} {ixy:.6f} {iz:.6f}"/>
      {"".join(geoms_xml)}
    </body>
    <body name="ee_tip" pos="0 0 0">
      <joint name="ee_jx" type="slide" axis="1 0 0" limited="true" range="-0.55 {X_BARRIER:.6f}" solreflimit="0.004 1.0" solimplimit="0.99 0.999 0.0002" damping="0.15"/>
      <joint name="ee_jy" type="slide" axis="0 1 0" damping="0.15"/>
      <joint name="ee_jz" type="slide" axis="0 0 1" damping="0.40"/>
      <joint name="ee_jzrot" type="hinge" axis="0 0 1" damping="1.2"/>
      <inertial pos="0 0 0" mass="{EE_MASS:.4f}" diaginertia="0.004 0.004 0.004"/>
      <geom name="ee_g" type="box" size="{EE_HALF_X:.4f} {EE_HALF_Y:.4f} {EE_HALF_Z:.4f}" condim="3"
            friction="0.06 0.001 0.0001" solref="0.022 1.0" solimp="0.88 0.95 0.003"/>
    </body>
    <body name="marble" pos="-1.50 -1.50 0.020">
      <freejoint name="marble_j"/>
      <geom name="marble_g" type="sphere" size="{MARBLE_RADIUS:.4f}" mass="0.015" condim="3"
            friction="0.42 0.002 0.0001" solref="0.008 1.0"/>
    </body>
  </worldbody>
</mujoco>"""
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self._v_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "vessel")
        self._ee_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "ee_tip")
        self._m_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "marble")
        self._ee_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "ee_g")
        self._table_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "table")
        self._m_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "marble_g")
        self._v_gids = {g for g in range(self.model.ngeom) if int(self.model.geom_bodyid[g]) == self._v_bid}
        self._ee_jx = int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "ee_jx")])
        self._ee_jy = int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "ee_jy")])
        self._ee_jz = int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "ee_jz")])
        self._ee_jrot = int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "ee_jzrot")])
        self._ee_vx = int(self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "ee_jx")])
        self._ee_vy = int(self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "ee_jy")])
        self._ee_vz = int(self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "ee_jz")])
        self._ee_vrot = int(self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "ee_jzrot")])
        self._m_qadr = int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "marble_j")])
        self._m_vadr = int(self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "marble_j")])
        self._v_vadr = int(self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "vessel_j")])
        self._buf = np.zeros(6, dtype=np.float64)

        # Place Cartesian pusher at safe initial standoff before settling vessel
        self.data.qpos[self._ee_jx] = ee_x0
        self.data.qpos[self._ee_jy] = spec.y0_true
        self.data.qpos[self._ee_jz] = ee_z0
        self.data.qpos[self._ee_jrot] = 0.0
        mujoco.mj_forward(self.model, self.data)

        # Let vessel settle cleanly on table (0.12 s) once and snapshot initial state for fast exact reset()!
        for _ in range(48):
            self.data.qfrc_applied[:] = 0.0
            self.data.qfrc_applied[self._ee_vz] = EE_MASS * G_ACCEL
            mujoco.mj_step(self.model, self.data)
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        self._init_qpos = self.data.qpos.copy()
        self._v_xy_init = self.data.xpos[self._v_bid, :2].copy()
        self.reset()

    def reset(self) -> None:
        """Reset MuJoCo state & episode RNG identically for paired multi-pipeline evaluation."""
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self._init_qpos
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        self.rng = np.random.default_rng(self.spec.seed * 997 + 13)
        self._ee_target_yaw = 0.0
        self.peak_ee_force_n = 0.0
        self.peak_tilt_deg = 0.0
        self.max_ee_x_m = float(self.data.xpos[self._ee_bid, 0])
        self.crushed = False
        self.tipped = False
        self.step_count = 0

    def teleport_ee_safe(self, xyz: np.ndarray, yaw: float = 0.0) -> None:
        """Reposition Cartesian pusher paddle safely in free air (yaw aligns paddle normal with push axis)."""
        x_cl = min(float(xyz[0]), X_BARRIER)
        self._ee_target_yaw = float(yaw)
        self.data.qpos[self._ee_jx] = x_cl
        self.data.qpos[self._ee_jy] = float(xyz[1])
        self.data.qpos[self._ee_jz] = max(float(xyz[2]), EE_HALF_Z + 0.003)
        self.data.qpos[self._ee_jrot] = float(yaw)
        self.data.qvel[self._ee_vx] = 0.0
        self.data.qvel[self._ee_vy] = 0.0
        self.data.qvel[self._ee_vz] = 0.0
        self.data.qvel[self._ee_vrot] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def _measure_obs(self, ee_f_step: float) -> dict[str, Any]:
        v_pos = self.data.xpos[self._v_bid].copy()
        v_vel = self.data.qvel[self._v_vadr : self._v_vadr + 3].copy()
        ee_pos = self.data.xpos[self._ee_bid].copy()
        ee_vel = np.array([
            float(self.data.qvel[self._ee_vx]),
            float(self.data.qvel[self._ee_vy]),
            float(self.data.qvel[self._ee_vz]),
        ], dtype=np.float64)
        # Causal relative visual odometry (displacement since t=0 + realistic 0.8 mm tracker noise; zero GT pose!)
        delta_vis_xy = (v_pos[:2] - self._v_xy_init) + self.rng.normal(0.0, 0.0008, 2)
        vis_vxy = v_vel[:2] + self.rng.normal(0.0, 0.008, 2)
        # Robot arm encoders are in TRUE robot base frame (+ tiny encoder noise)
        ee_xyz_meas = ee_pos + self.rng.normal(0.0, 0.00015, 3)
        ee_v_meas = ee_vel + self.rng.normal(0.0, 0.003, 3)
        f_meas = max(0.0, float(ee_f_step + self.rng.normal(0.0, 0.04)))
        return {
            "delta_vis_xy": delta_vis_xy,
            "vis_vxy": vis_vxy,
            "ee_xyz": ee_xyz_meas,
            "ee_v": ee_v_meas,
            "ee_force_n": f_meas,
            "true_vessel_xy": v_pos[:2].copy(),
            "true_vessel_vxy": v_vel[:2].copy(),
        }

    def step_impedance(
        self,
        *,
        vx_cmd: float,
        vy_cmd: float,
        z_tgt: float,
        f_cap_xy: float = 6.0,
        retract: bool = False,
        x_stop: float = X_BARRIER,
    ) -> dict[str, Any]:
        """Step 1 control frame (0.01 s = 4 x 400 Hz physics substeps) with exact force, barrier & tilt audit."""
        m, d = self.model, self.data
        buf = self._buf
        ee_f_peak_step = 0.0
        # NEVER lift vertically while in contact with a flared vessel/mug handle!
        # Retract pulls strictly horizontally along (vx_cmd, vy_cmd) while holding z_cmd constant.
        z_cmd = max(float(z_tgt), EE_HALF_Z + 0.003)

        for _ in range(CTRL_SUBSTEPS):
            d.qfrc_applied[:] = 0.0
            ee_x = float(d.qpos[self._ee_jx])
            ee_z = float(d.qpos[self._ee_jz])
            ee_vx = float(d.qvel[self._ee_vx])
            ee_vy = float(d.qvel[self._ee_vy])
            ee_vz = float(d.qvel[self._ee_vz])
            ee_yaw = float(d.qpos[self._ee_jrot])
            ee_vyaw = float(d.qvel[self._ee_vrot])

            # Enforce strict hardware workspace barrier x_ee <= x_stop in ALL modes (including retract)
            if retract:
                vx_ret = min(float(vx_cmd), 0.0) if ee_x >= x_stop else float(vx_cmd)
                fx = float(np.clip(22.0 * (vx_ret - ee_vx), -8.0, 8.0))
                fy = float(np.clip(22.0 * (float(vy_cmd) - ee_vy), -8.0, 8.0))
            else:
                if ee_x >= x_stop and vx_cmd > 0.0:
                    vx_eff = -0.15
                else:
                    vx_eff = float(vx_cmd)
                # Decompose impedance into paddle-frame (normal, tangent) so cross-track rail stiffness
                # prevents sideways slip across the vessel wall when the vessel resists along -normal.
                c_y = math.cos(self._ee_target_yaw)
                s_y = math.sin(self._ee_target_yaw)
                v_cmd_n = vx_eff * c_y + float(vy_cmd) * s_y
                v_cmd_t = -vx_eff * s_y + float(vy_cmd) * c_y
                v_ee_n = ee_vx * c_y + ee_vy * s_y
                v_ee_t = -ee_vx * s_y + ee_vy * c_y
                f_n_raw = 26.0 * (v_cmd_n - v_ee_n)
                f_t_raw = 55.0 * (v_cmd_t - v_ee_t)
                fx_raw = f_n_raw * c_y - f_t_raw * s_y
                fy_raw = f_n_raw * s_y + f_t_raw * c_y
                f_norm = math.hypot(fx_raw, fy_raw)
                cap = max(0.3, float(f_cap_xy))
                if f_norm > cap:
                    scale = cap / f_norm
                    fx, fy = fx_raw * scale, fy_raw * scale
                else:
                    fx, fy = fx_raw, fy_raw
            if ee_x >= X_BARRIER:
                fx = min(fx, -240.0 * (ee_x - X_BARRIER) - 25.0 * max(ee_vx, 0.0))

            # Soft Cartesian Z hold & firm wrist yaw hold (prevents sideways deflection on angled slides)
            fz = float(np.clip(180.0 * (z_cmd - ee_z) - 18.0 * ee_vz + EE_MASS * G_ACCEL, -8.0, 12.0))
            yaw_err = (self._ee_target_yaw - ee_yaw + math.pi) % (2.0 * math.pi) - math.pi
            tz = float(np.clip(18.0 * yaw_err - 0.8 * ee_vyaw, -3.0, 3.0))
            d.qfrc_applied[self._ee_vx] = fx
            d.qfrc_applied[self._ee_vy] = fy
            d.qfrc_applied[self._ee_vz] = fz
            d.qfrc_applied[self._ee_vrot] = tz

            mujoco.mj_step(m, d)

            # Hard kinematic hardware stop enforcing ee_x <= X_BARRIER on every 400 Hz substep (zero overshoot!)
            if float(d.qpos[self._ee_jx]) > X_BARRIER:
                d.qpos[self._ee_jx] = X_BARRIER
                if float(d.qvel[self._ee_vx]) > 0.0:
                    d.qvel[self._ee_vx] = 0.0
                mujoco.mj_forward(m, d)
            ee_x_now = max(float(d.qpos[self._ee_jx]), float(d.xpos[self._ee_bid, 0]))
            if ee_x_now > self.max_ee_x_m:
                self.max_ee_x_m = ee_x_now

            # 400 Hz vector-summed EE-to-vessel normal force (strictly excluding table support mg!)
            ncon = int(d.ncon)
            if ncon > 0:
                ee_fn_vec = np.zeros(3, dtype=np.float64)
                has_ee_con = False
                for ci in range(ncon):
                    c = d.contact[ci]
                    g1, g2 = int(c.geom1), int(c.geom2)
                    v_is_g1 = g1 in self._v_gids
                    v_is_g2 = g2 in self._v_gids
                    if (g1 == self._ee_gid and v_is_g2) or (g2 == self._ee_gid and v_is_g1):
                        mujoco.mj_contactForce(m, d, ci, buf)
                        fn = float(buf[0])
                        sgn = 1.0 if v_is_g2 else -1.0
                        ee_fn_vec += (sgn * fn) * c.frame[0:3]
                        has_ee_con = True
                if has_ee_con:
                    fmag = float(np.linalg.norm(ee_fn_vec))
                    if fmag > ee_f_peak_step:
                        ee_f_peak_step = fmag

            # Track vessel tilt angle from upright +Z
            R_v = d.xmat[self._v_bid].reshape(3, 3)
            tilt_deg = math.degrees(math.acos(float(np.clip(R_v[2, 2], -1.0, 1.0))))
            if tilt_deg > self.peak_tilt_deg:
                self.peak_tilt_deg = tilt_deg
            if tilt_deg > 25.0:
                self.tipped = True

        self.step_count += 1
        if ee_f_peak_step > self.peak_ee_force_n:
            self.peak_ee_force_n = ee_f_peak_step
        if ee_f_peak_step > self.spec.f_yield_true:
            self.crushed = True
        return self._measure_obs(ee_f_peak_step)

    def settle_and_drop_marble(self, drop_xy: np.ndarray | None = None) -> dict[str, Any]:
        """Let vessel finish gliding cleanly to rest, then drop real 8 mm marble from overhead dispenser."""
        # Lift EE completely out of the way and let vessel glide until rest (up to 1.8 s)
        self.teleport_ee_safe(np.array([-0.35, -0.35, self.H + 0.12]))
        for _ in range(180):
            for _ in range(CTRL_SUBSTEPS):
                self.data.qfrc_applied[:] = 0.0
                self.data.qfrc_applied[self._ee_vz] = EE_MASS * G_ACCEL
                mujoco.mj_step(self.model, self.data)
                R_v = self.data.xmat[self._v_bid].reshape(3, 3)
                tilt_deg = math.degrees(math.acos(float(np.clip(R_v[2, 2], -1.0, 1.0))))
                if tilt_deg > self.peak_tilt_deg:
                    self.peak_tilt_deg = tilt_deg
                if tilt_deg > 25.0:
                    self.tipped = True
            v_spd = float(np.linalg.norm(self.data.cvel[self._v_bid, 3:6]))
            if v_spd < 0.002:
                break

        final_v_xy = self.data.xpos[self._v_bid, :2].copy()
        d_xy = self.spec.goal_xy if drop_xy is None else np.asarray(drop_xy, dtype=np.float64)
        final_err_mm = float(np.linalg.norm(final_v_xy - d_xy) * 1000.0)

        # Release real 8 mm marble straight down from fixed overhead dispenser at (d_xy[0], d_xy[1])
        self.data.qpos[self._m_qadr : self._m_qadr + 3] = [float(d_xy[0]), float(d_xy[1]), self.H + 0.055]
        self.data.qpos[self._m_qadr + 3 : self._m_qadr + 7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qvel[self._m_vadr : self._m_vadr + 6] = 0.0
        mujoco.mj_forward(self.model, self.data)

        for _ in range(280):  # 0.70 s real MuJoCo drop + settle (keep auditing vessel tilt!)
            self.data.qfrc_applied[:] = 0.0
            self.data.qfrc_applied[self._ee_vz] = EE_MASS * G_ACCEL
            mujoco.mj_step(self.model, self.data)
            R_v_d = self.data.xmat[self._v_bid].reshape(3, 3)
            tilt_d = math.degrees(math.acos(float(np.clip(R_v_d[2, 2], -1.0, 1.0))))
            if tilt_d > self.peak_tilt_deg:
                self.peak_tilt_deg = tilt_d
            if tilt_d > 25.0:
                self.tipped = True

        # Exact 360-degree C++ MuJoCo ray-encirclement + VESSEL-ONLY floor support verification!
        # Proves the 8mm marble is physically enclosed on ALL 16 azimuth directions by vessel walls,
        # strictly below the top rim, supported from below by a VESSEL geom (NEVER the table!), and
        # in active contact with the vessel (NOT resting on the table through a bottomless shell!).
        v_pos = self.data.xpos[self._v_bid]
        v_R = self.data.xmat[self._v_bid].reshape(3, 3)
        m_pos = self.data.xpos[self._m_bid]
        m_loc = v_R.T @ (m_pos - v_pos)
        m_spd = float(np.linalg.norm(self.data.cvel[self._m_bid, 3:6]))
        r_rim_gt = float(self.obj_meta["rim_radius_m"])
        in_z = (0.002 <= float(m_loc[2]) <= self.H - 0.5 * MARBLE_RADIUS)
        in_r = (math.hypot(float(m_loc[0]), float(m_loc[1])) < r_rim_gt)
        touches_vessel = False
        touches_table = False
        active_vessel_contacts = 0
        active_upward_vessel_contacts = 0
        for ci in range(int(self.data.ncon)):
            c = self.data.contact[ci]
            # Strict active-solver contact guard (matches real_fit.py L3158; rejects gap/excluded/inactive contacts!)
            if int(c.exclude) != 0 or int(c.efc_address) < 0 or float(c.dist) > 1e-4:
                continue
            g1, g2 = int(c.geom1), int(c.geom2)
            if (g1 == self._m_gid and g2 in self._v_gids) or (g2 == self._m_gid and g1 in self._v_gids):
                touches_vessel = True
                active_vessel_contacts += 1
                b2 = int(self.model.geom_bodyid[g2])
                n_on_marble_z = float(c.frame[2]) if b2 == int(self._m_bid) else -float(c.frame[2])
                if n_on_marble_z > 0.20:
                    active_upward_vessel_contacts += 1
            if (g1 == self._m_gid and g2 == self._table_gid) or (g2 == self._m_gid and g1 == self._table_gid):
                touches_table = True
        down_ray_hit_vessel = False
        ray_ok = False
        if in_z and in_r and m_spd < 0.15 and float(m_pos[2]) >= 0.005:
            geomid_out = np.zeros(1, dtype=np.int32)
            hits = 0
            n_rays = 16
            max_wall_d = max(r_rim_gt * 1.45, 0.06)
            for ri in range(n_rays):
                ang = 2.0 * math.pi * ri / n_rays
                d_local = np.array([math.cos(ang), math.sin(ang), 0.0], dtype=np.float64)
                d_world = v_R @ d_local
                dist_hit = mujoco.mj_ray(
                    self.model, self.data, m_pos, d_world,
                    None, 1, self._m_bid, geomid_out,
                )
                if 0.0 < dist_hit <= max_wall_d and int(geomid_out[0]) in self._v_gids:
                    hits += 1
            # Downward support ray MUST hit a vessel geom (rejects bottomless vessels supported by table!)
            dist_down = mujoco.mj_ray(
                self.model, self.data, m_pos, np.array([0.0, 0.0, -1.0], dtype=np.float64),
                None, 1, self._m_bid, geomid_out,
            )
            down_ray_hit_vessel = bool(0.0 < dist_down <= 0.025 and int(geomid_out[0]) in self._v_gids)
            ray_ok = (
                (hits == n_rays)
                and down_ray_hit_vessel
                and touches_vessel
                and (active_upward_vessel_contacts >= 1)
                and (not touches_table)
            )
        cont = bool(ray_ok)
        mz = float(m_pos[2])
        exec_ok = (not self.crushed) and (not self.tipped) and cont
        return {
            "marble_contained": bool(cont),
            "crushed": bool(self.crushed),
            "tipped": bool(self.tipped),
            "exec_success": bool(exec_ok),
            "peak_ee_force_n": float(self.peak_ee_force_n),
            "peak_tilt_deg": float(self.peak_tilt_deg),
            "max_ee_x_mm": float(self.max_ee_x_m * 1000.0),
            "marble_touches_vessel": bool(touches_vessel),
            "marble_touches_table": bool(touches_table),
            "marble_active_contact_count": int(active_vessel_contacts),
            "marble_active_upward_contact_count": int(active_upward_vessel_contacts),
            "down_ray_hit_vessel": bool(down_ray_hit_vessel),
            "final_center_err_mm": final_err_mm,
            "final_vessel_xy": final_v_xy.tolist(),
            "marble_z_mm": float(mz * 1000.0),
        }


# ---------------------------------------------------------------------------
# Closed-Loop Controllers (PriorOnly / PhysOnly / Nuxel JointGradID + MPC / Oracle)
# ---------------------------------------------------------------------------

def _execute_safe_push_glide(
    env: RealYCBCavityGlideEnv,
    *,
    p0_cam_xy: np.ndarray,
    bias_hat_xy: np.ndarray,
    r_outer: float,
    z_push: float,
    mu_hat: float,
    mass_hat: float,
    f_safe_n: float,
    goal_xy: np.ndarray,
    use_true_obs: bool = False,
    frame_hook: Callable[[str, RealYCBCavityGlideEnv, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Unified analytical safe-force push-and-glide controller shared identically across ALL methods!"""
    def _cur_est(obs_d: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        if use_true_obs:
            return obs_d["true_vessel_xy"], obs_d["true_vessel_vxy"]
        return p0_cam_xy + obs_d["delta_vis_xy"] - bias_hat_xy, obs_d["vis_vxy"]

    obs0 = env._measure_obs(0.0)
    p_cur, _ = _cur_est(obs0)
    vec = goal_xy - p_cur
    dist_tot = float(np.linalg.norm(vec))
    if dist_tot < 0.006:
        return env.settle_and_drop_marble()
    u = vec / dist_tot

    # Orient flat rubberized paddle cleanly perpendicular to push axis u, 16 mm behind wall
    push_yaw = math.atan2(float(u[1]), float(u[0]))
    start_ee_xy = p_cur - u * (r_outer + EE_HALF_X + 0.016)
    env.teleport_ee_safe(np.array([start_ee_xy[0], start_ee_xy[1], z_push]), yaw=push_yaw)

    # Cap peak push force safely using causal safety budget (zero impact slam!)
    f_cap = float(np.clip(f_safe_n, 1.8, 6.2))
    # Smooth safe acceleration ramp: a_safe keeps F = m*(a + mu*g) comfortably below f_cap
    a_safe = max(1.2, min(5.2, (0.70 * f_cap - mu_hat * mass_hat * G_ACCEL) / max(mass_hat, 0.06)))

    # Phase 1: Soft zero-impact docking at 0.048 m/s until genuine tactile contact establishes!
    docked = False
    dock_streak = 0
    obs_cur = env._measure_obs(0.0)
    for _ in range(100):
        obs_cur = env.step_impedance(
            vx_cmd=float(u[0] * 0.048), vy_cmd=float(u[1] * 0.048),
            z_tgt=z_push, f_cap_xy=min(1.2, 0.35 * f_cap),
        )
        if obs_cur["ee_force_n"] > 0.22:
            dock_streak += 1
        else:
            dock_streak = 0
        if dock_streak >= 2:
            docked = True
            break
    if not docked:
        return env.settle_and_drop_marble()

    # Phase 2: Smoothly ramped launch with 100 Hz closed-loop heading steering & kinetic-energy release!
    v_ramp = 0.05
    for _ in range(180):
        p_now, v_vessel_obs = _cur_est(obs_cur)
        rem_vec = goal_xy - p_now
        d_rem_tot = float(np.linalg.norm(rem_vec))
        if d_rem_tot <= 0.004:
            env.step_impedance(vx_cmd=float(-0.45 * u[0]), vy_cmd=float(-0.45 * u[1]), z_tgt=z_push, f_cap_xy=f_cap, retract=True)
            break

        u_live = rem_vec / d_rem_tot
        u_perp = np.array([-u_live[1], u_live[0]], dtype=np.float64)
        d_rem = d_rem_tot
        v_req = math.sqrt(max(0.0, 2.0 * mu_hat * G_ACCEL * d_rem))
        ee_now = obs_cur["ee_xyz"]
        v_along = float(np.dot(v_vessel_obs, u_live))
        v_perp = float(np.dot(v_vessel_obs, u_perp))

        # Crisp 100 Hz dynamic kinetic-energy release trigger
        if v_along >= max(0.04, v_req * 0.985) or ee_now[0] >= (X_BARRIER - 0.004):
            if frame_hook is not None:
                frame_hook("launch_release", env, {"mu_hat": mu_hat, "mass_hat": mass_hat, "peak_f": env.peak_ee_force_n})
            env.step_impedance(vx_cmd=float(-0.45 * u_live[0]), vy_cmd=float(-0.45 * u_live[1]), z_tgt=z_push, f_cap_xy=f_cap, retract=True)
            break

        # Closed-loop heading alignment: aim paddle normal along u_live with gentle lateral drift damping
        yaw_aim = math.atan2(float(u_live[1]), float(u_live[0]))
        yaw_corr = float(np.clip(-0.32 * v_perp / max(v_along, 0.22), -0.10, 0.10)) if v_along > 0.12 else 0.0
        yaw_cmd = yaw_aim + yaw_corr
        env._ee_target_yaw = yaw_cmd
        u_steer = np.array([math.cos(yaw_cmd), math.sin(yaw_cmd)], dtype=np.float64)
        u_steer_perp = np.array([-u_steer[1], u_steer[0]], dtype=np.float64)
        e_ee_perp = float(np.dot(p_now - ee_now[:2], u_steer_perp))

        # Smooth force-margin back-off + centered push along u_steer
        if obs_cur["ee_force_n"] > 0.78 * f_cap:
            v_ramp = max(0.05, v_ramp - 1.5 * CTRL_DT)
        else:
            v_ramp = min(v_req, v_ramp + a_safe * CTRL_DT)
        v_cmd_mag = min(v_ramp, 1.45)
        v_lat_cmd = float(np.clip(4.5 * e_ee_perp, -0.06, 0.06))
        v_vec = u_steer * v_cmd_mag + u_steer_perp * v_lat_cmd
        obs_cur = env.step_impedance(vx_cmd=float(v_vec[0]), vy_cmd=float(v_vec[1]), z_tgt=z_push, f_cap_xy=f_cap)

        p_post, v_post_vec = _cur_est(obs_cur)
        rem_post = goal_xy - p_post
        d_rem_post = float(np.linalg.norm(rem_post))
        u_post = rem_post / max(d_rem_post, 1e-6)
        v_post = float(np.dot(v_post_vec, u_post))
        if d_rem_post <= 0.004 or v_post >= math.sqrt(max(0.0, 2.0 * mu_hat * G_ACCEL * max(d_rem_post, 0.0))) * 0.985:
            if frame_hook is not None:
                frame_hook("launch_release", env, {"mu_hat": mu_hat, "mass_hat": mass_hat, "peak_f": env.peak_ee_force_n})
            env.step_impedance(vx_cmd=float(-0.45 * u_post[0]), vy_cmd=float(-0.45 * u_post[1]), z_tgt=z_push, f_cap_xy=f_cap, retract=True)
            break

    res = env.settle_and_drop_marble()
    if frame_hook is not None:
        frame_hook("final_catch", env, dict(res))
    return res


def run_episode_controller(
    env: RealYCBCavityGlideEnv,
    perc: PerceivedVesselModel,
    *,
    mode: str,  # "prior_only" | "phys_only" | "joint_id" | "oracle"
    frame_hook: Callable[[str, RealYCBCavityGlideEnv, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run one complete closed-loop episode in REAL YCB CoACD MuJoCo 4.1."""
    t_plan0 = time.perf_counter()
    spec = env.spec
    # Safe force budget derived strictly from causal safety prior (zero GT F_yield leak!)
    f_safe = max(2.2, spec.f_prior_mean - 1.85 * spec.f_prior_std)

    if mode == "oracle":
        # Use precomputed GT low-body radius (15%-45% height band 65th percentile) for oracle launch clearance
        z_p_o = float(np.clip(0.28 * env.H, EE_HALF_Z + 0.004, 0.028))
        res = _execute_safe_push_glide(
            env,
            p0_cam_xy=np.zeros(2),
            bias_hat_xy=np.zeros(2),
            r_outer=float(env.obj_meta["low_body_radius_m"]),
            z_push=z_p_o,
            mu_hat=spec.mu_true,
            mass_hat=spec.mass_true,
            f_safe_n=max(2.0, 0.78 * spec.f_yield_true),
            goal_xy=spec.goal_xy,
            use_true_obs=True,
        )
        res.update({
            "mu_hat": spec.mu_true,
            "mu_err": 0.0,
            "mass_hat": spec.mass_true,
            "bias_err_init_mm": 0.0,
            "bias_err_final_mm": 0.0,
            "touch_peak_force_n": 0.0,
            "internal_sim_cavity_ok": True,
            "internal_outcome_tag": "ORACLE",
            "internal_marble_z_mm": float(res["marble_z_mm"]),
            "internal_marble_active_contact_count": int(res["marble_active_contact_count"]),
            "internal_marble_active_upward_contact_count": int(res["marble_active_upward_contact_count"]),
            "rep_fit_ms": 0.0,
            "rep_wire_utf8_bytes": 0,
            "rep_raw_bin_bytes": 0,
            "sim_verified_success": bool(res["exec_success"]),
            "plan_id_ms": (time.perf_counter() - t_plan0) * 1000.0,
        })
        return res

    # Strictly causal camera-frame initial center from the representation's own reconstruction
    p0_cam = perc.cavity_center_vis_xy.copy()
    bias_hat = np.zeros(2, dtype=np.float64)
    mu_hat = 0.36
    mass_hat = 0.18
    r_outer = float(perc.r_outer_push)
    r_tx = float(perc.r_touch_x)
    r_ty = float(perc.r_touch_y)
    z_push = float(perc.z_push)
    z_clear_causal = max(0.16, float(perc.height_m) + 0.06)

    # Diagnostic-only ground-truth error of initial camera-frame center vs true vessel cavity origin
    true_total_err0 = p0_cam - env._v_xy_init
    init_bias_err_mm = float(np.linalg.norm(true_total_err0) * 1000.0)

    # ------------------------------------------------------------------
    # Interactive Phase A: Guarded 2-Axis Tactile Touch-Off (`joint_id` — available equally to ANY rep!)
    # Flat rubberized paddle gently docks along cleanest X & Y sides at 0.042 m/s (command cap <= 0.95 N)
    # Uses each representation's own directional support radius (r_touch_x, r_touch_y) to cancel bias!
    # ------------------------------------------------------------------
    touch_peak_f = 0.0
    if mode == "joint_id":
        f_touch_cap = min(0.95, 0.25 * f_safe)
        # 1) Gentle X touch-off from cleanest X side (-1 or +1); require 2 consecutive >0.25N frames
        sx = float(perc.clean_x_side)
        yaw_x = 0.0 if sx < 0 else math.pi
        ob_x0 = env._measure_obs(0.0)
        p_est_x = p0_cam + ob_x0["delta_vis_xy"]
        env.teleport_ee_safe(np.array([p_est_x[0] + sx * (r_tx + EE_HALF_X + 0.030), p_est_x[1], z_push]), yaw=yaw_x)
        con_streak = 0
        for _ in range(135):
            ob = env.step_impedance(vx_cmd=-sx * 0.042, vy_cmd=0.0, z_tgt=z_push, f_cap_xy=f_touch_cap)
            touch_peak_f = max(touch_peak_f, float(ob["ee_force_n"]))
            if ob["ee_force_n"] > 0.25:
                con_streak += 1
            else:
                con_streak = 0
            if con_streak >= 2:
                x_wall_true = float(ob["ee_xyz"][0]) - sx * EE_HALF_X
                x_center_true_at_touch = x_wall_true - sx * r_tx
                bias_hat[0] = float(np.clip((p0_cam[0] + float(ob["delta_vis_xy"][0])) - x_center_true_at_touch, -0.028, 0.028))
                if frame_hook is not None:
                    frame_hook("touch_off", env, {"touch_peak_f": touch_peak_f, "bias_hat": bias_hat.copy(), "bias_init_mm": init_bias_err_mm})
                break
        env.step_impedance(vx_cmd=sx * 0.20, vy_cmd=0.0, z_tgt=z_push, f_cap_xy=f_touch_cap, retract=True)

        # 2) Gentle lateral Y touch-off from cleanest Y side (+1 or -1)
        sy = float(perc.clean_y_side)
        yaw_y = -0.5 * math.pi if sy > 0 else 0.5 * math.pi
        ob_y0 = env._measure_obs(0.0)
        p_est_y = p0_cam + ob_y0["delta_vis_xy"] - bias_hat
        env.teleport_ee_safe(np.array([p_est_y[0], p_est_y[1] + sy * (r_ty + EE_HALF_X + 0.030), z_push]), yaw=yaw_y)
        con_streak = 0
        for _ in range(135):
            ob = env.step_impedance(vx_cmd=0.0, vy_cmd=-sy * 0.042, z_tgt=z_push, f_cap_xy=f_touch_cap)
            touch_peak_f = max(touch_peak_f, float(ob["ee_force_n"]))
            if ob["ee_force_n"] > 0.25:
                con_streak += 1
            else:
                con_streak = 0
            if con_streak >= 2:
                y_wall_true = float(ob["ee_xyz"][1]) - sy * EE_HALF_X
                y_center_true_at_touch = y_wall_true - sy * r_ty
                bias_hat[1] = float(np.clip((p0_cam[1] + float(ob["delta_vis_xy"][1])) - y_center_true_at_touch, -0.028, 0.028))
                break
        env.step_impedance(vx_cmd=0.0, vy_cmd=sy * 0.20, z_tgt=z_push, f_cap_xy=f_touch_cap, retract=True)
        # Strictly causal safe clearance height (ZERO access to env.H!)
        env.teleport_ee_safe(np.array([-0.25, -0.25, z_clear_causal]), yaw=0.0)
        for _ in range(8):
            env.step_impedance(vx_cmd=0.0, vy_cmd=0.0, z_tgt=z_clear_causal, f_cap_xy=0.5, retract=True)

    # ------------------------------------------------------------------
    # Interactive Phase B: Soft-Dock Micro-Slide Physics ID (`phys_only` & `joint_id`)
    # Softly docks at 0.048 m/s -> ramps command up to 0.54 m/s (stops at vis vx >= 0.48 m/s or 38 mm stroke) -> retract & OLS glide ID
    # ------------------------------------------------------------------
    if mode in ("phys_only", "joint_id"):
        ob_s = env._measure_obs(0.0)
        p_est = p0_cam + ob_s["delta_vis_xy"] - bias_hat
        env.teleport_ee_safe(np.array([p_est[0] - (r_outer + EE_HALF_X + 0.022), p_est[1], z_push]), yaw=0.0)
        f_probe_cap = min(3.2, 0.62 * f_safe)

        # B1: Soft dock before ramping push (waits for 2 consecutive >0.22 N frames, or 110-step timeout fallback)
        dock_b = 0
        for _ in range(110):
            ob = env.step_impedance(vx_cmd=0.048, vy_cmd=0.0, z_tgt=z_push, f_cap_xy=min(1.0, 0.30 * f_safe))
            if ob["ee_force_n"] > 0.22:
                dock_b += 1
            else:
                dock_b = 0
            if dock_b >= 2:
                break

        # B2: Smooth ramp push inside reachable zone (~38 mm stroke or vis vx >= 0.48 m/s)
        x_start_rel = float(ob["delta_vis_xy"][0])
        push_f, push_a = [], []
        prev_v = float(ob["vis_vxy"][0])
        v_cmd_p = 0.06
        for _ in range(55):
            v_cmd_p = min(0.54, v_cmd_p + 4.2 * CTRL_DT)
            ob = env.step_impedance(vx_cmd=v_cmd_p, vy_cmd=0.0, z_tgt=z_push, f_cap_xy=f_probe_cap)
            vx_o = float(ob["vis_vxy"][0])
            ax_o = (vx_o - prev_v) / CTRL_DT
            if ob["ee_force_n"] > 0.20 and vx_o > 0.04:
                push_f.append(float(ob["ee_force_n"]))
                push_a.append(ax_o)
            prev_v = vx_o
            if vx_o >= 0.48 or (float(ob["delta_vis_xy"][0]) - x_start_rel) >= 0.038:
                break

        # B3: Crisp retract & observe detached free-glide frames filtered by measured ee_force_n < 0.14 N after 2 retract steps
        glide_t, glide_v, glide_x = [], [], []
        for k_rel in range(120):
            ob = env.step_impedance(vx_cmd=-0.45, vy_cmd=0.0, z_tgt=z_push, f_cap_xy=f_probe_cap, retract=True)
            vx_o = float(ob["vis_vxy"][0])
            if k_rel >= 2 and ob["ee_force_n"] < 0.14:
                if vx_o < 0.025:
                    # Stop collecting moving free-glide samples once speed falls below 0.025 m/s
                    break
                glide_t.append(k_rel * CTRL_DT)
                glide_v.append(vx_o)
                glide_x.append(float(ob["delta_vis_xy"][0]))

        mu_cands = []
        if len(glide_v) >= 3:
            # 1) Global linear OLS slope over ALL strictly-moving detached frames (optimal Gaussian noise rejection!)
            t_arr = np.asarray(glide_t, dtype=np.float64)
            v_arr = np.asarray(glide_v, dtype=np.float64)
            t_m = t_arr - t_arr.mean()
            denom_t = float(np.dot(t_m, t_m))
            if denom_t > 1e-8:
                slope = float(np.dot(t_m, v_arr - v_arr.mean()) / denom_t)
                mu_ols = -slope / G_ACCEL
                if 0.08 <= mu_ols <= 0.85:
                    mu_cands.extend([mu_ols, mu_ols, mu_ols])
            # 2) Work-energy displacement check over strictly moving span: (v0^2 - v1^2) / (2 g dx)
            d_mov = glide_x[len(glide_v) - 1] - glide_x[0]
            if d_mov > 0.005 and glide_v[0] > glide_v[-1] + 0.05:
                mu_we = (glide_v[0] ** 2 - glide_v[-1] ** 2) / (2.0 * G_ACCEL * d_mov)
                if 0.08 <= mu_we <= 0.85:
                    mu_cands.append(mu_we)
            # 3) Multi-step stride-2 robust slopes for outlier resistance
            stride = 2 if len(glide_v) >= 4 else 1
            for k in range(len(glide_v) - stride):
                mu_k = (glide_v[k] - glide_v[k + stride]) / (stride * CTRL_DT * G_ACCEL)
                if 0.08 <= mu_k <= 0.85:
                    mu_cands.append(mu_k)
        if mu_cands:
            mu_est = float(np.median(mu_cands))
            arr_mu = np.asarray(mu_cands, dtype=np.float64)
            for _ in range(6):
                res_m = arr_mu - mu_est
                w_m = np.where(np.abs(res_m) <= 0.025, 1.0, 0.025 / np.maximum(np.abs(res_m), 1e-6))
                mu_est = float(np.sum(w_m * arr_mu) / max(np.sum(w_m), 1e-9))
            mu_hat = float(np.clip(mu_est, 0.10, 0.72))

        if push_f:
            m_cands = []
            for fi, ai in zip(push_f, push_a):
                denom = ai + mu_hat * G_ACCEL
                if denom > 0.8:
                    mi = fi / denom
                    if 0.04 <= mi <= 0.50:
                        m_cands.append(mi)
            if m_cands:
                mass_hat = float(np.clip(np.median(m_cands), 0.05, 0.40))
        if frame_hook is not None:
            frame_hook("phys_id", env, {"mu_hat": mu_hat, "mass_hat": mass_hat, "touch_peak_f": touch_peak_f})

    # ------------------------------------------------------------------
    # Execution Phase C: Safe-Force Analytical MPC Push-and-Glide Launch
    # ------------------------------------------------------------------
    res = _execute_safe_push_glide(
        env,
        p0_cam_xy=p0_cam,
        bias_hat_xy=bias_hat,
        r_outer=r_outer,
        z_push=z_push,
        mu_hat=mu_hat,
        mass_hat=mass_hat,
        f_safe_n=f_safe,
        goal_xy=spec.goal_xy,
        use_true_obs=False,
        frame_hook=frame_hook,
    )
    final_bias_err_mm = float(np.linalg.norm(true_total_err0 - bias_hat) * 1000.0)
    res.update({
        "mu_hat": float(mu_hat),
        "mu_err": float(abs(mu_hat - spec.mu_true)),
        "mass_hat": float(mass_hat),
        "bias_err_init_mm": init_bias_err_mm,
        "bias_err_final_mm": final_bias_err_mm,
        "touch_peak_force_n": float(touch_peak_f),
        "internal_sim_cavity_ok": bool(perc.internal_sim_cavity_ok),
        "internal_outcome_tag": str(perc.internal_outcome_tag),
        "internal_marble_z_mm": float(perc.internal_marble_z_mm),
        "internal_marble_active_contact_count": int(perc.internal_marble_active_contact_count),
        "internal_marble_active_upward_contact_count": int(perc.internal_marble_active_upward_contact_count),
        "rep_fit_ms": float(perc.fit_ms),
        "rep_wire_utf8_bytes": int(perc.bytes_size),
        "rep_raw_bin_bytes": int(perc.raw_bin_bytes),
        "sim_verified_success": bool(res["exec_success"] and perc.internal_sim_cavity_ok),
        "plan_id_ms": (time.perf_counter() - t_plan0) * 1000.0,
    })
    return res
