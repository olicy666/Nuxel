"""Nuxel v2.5 Multi-Part Benchmark Environment & 80 mm Parallel-Jaw Grasp-and-Lift Suite (`multipart_bench.py`).

Implements:
  - Unified 24-object real YCB catalog (13 simple v2.4 objects + 11 complex multi-part objects).
  - Self-contained lossless v2.5 wire serialization (`serialize_nuxel_v25_wire` / `deserialize_nuxel_v25_wire`)
    preserving `smooth_min_k`, CSG hierarchy (`level`, `parent_pid`), and all primitive parameters.
  - Zero-circularity real laser-scanned YCB CoACD ground-truth MuJoCo 4.1 scenes (`implicitfast`, `elliptic`,
    `balanceinertia="true"`) with a realistic Franka-spec 80.0 mm max-opening parallel-jaw gripper
    (stiff mechanical stop limits + full-trajectory `max_jaw_gap_mm <= 80.5 mm` enforcement).
  - Strict active-solver physical grasp-and-lift criterion: opposing L+R active finger contacts with >0.2 N
    opposing normal force along the closing axis, ZERO table contact, true mesh lowest vertex >= 35 mm above
    table, COM lift >= 65 mm, settled velocity <= 0.15 m/s, and full-trajectory `max_jaw_gap_mm <= 80.5 mm`.
  - Steel-manned geometric thin-section antipodal grasp finder (`extract_thin_grasp_from_surface`)
    shared identically across `OBB`, `ConvexHull`, `Single`, `Voxel_Closed`, `Mesh_CoACD`, `MultiPart`,
    and `GT_Oracle_Reference`.
  - Offline twin-verified grasp selection (`select_twin_verified_grasp`) with exact volume-weighted
    inertia parity, per-geom-type support height (`_mujoco_geom_half_z`), object-agnostic causal mass prior,
    and unified fallback parity with `Nuxel_MultiPart_SurfaceThin`.

Zero modification to frozen v2.2/v2.3/v2.4 core modules.
"""

from __future__ import annotations

import json
import math
import struct
import time
import xml.etree.ElementTree as ET
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import trimesh
from scipy.ndimage import binary_closing, binary_fill_holes, distance_transform_edt
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes

from .bridges.mujoco_bridge import compile_to_mujoco_xml
from .field import PhysicsField
from .multipart_fit import (
    _primitive_has_live_material,
    _sample_body_surface_fast,
    extract_graspable_subparts,
)
from .physai_bench import (
    HOLLOW_YCB_OBJS,
    SOLID_YCB_OBJS,
    _run_coacd_subprocess,
    _sample_exposed_voxel_surface,
)
from .primitives import GaussianParam, MaterialBelief, Nuxel, NuxelBody, quat_to_rotmat
from .world import NuxelWorld

# 13 simple v2.4 objects (zero-regression verification set: 7 handleless hollow + 6 solid controls)
SIMPLE_13_OBJS: tuple[str, ...] = tuple(
    [o for o in HOLLOW_YCB_OBJS if o != "025_mug"] + [row[0] for row in SOLID_YCB_OBJS]
)

# 11 complex non-convex / handle-bearing / branching real YCB objects
MULTIPART_11_OBJS: tuple[str, ...] = (
    "025_mug",
    "019_pitcher_base",
    "027_skillet",
    "035_power_drill",
    "048_hammer",
    "033_spatula",
    "021_bleach_cleanser",
    "022_windex_bottle",
    "051_large_clamp",
    "072-a_toy_airplane",
    "042_adjustable_wrench",
)

# 6 wide multi-part real YCB objects with from-scratch CoACD GT caches (4–24 hulls each, 96 STLs total)
MULTIPART_GT_OBJS: tuple[str, ...] = (
    "025_mug",
    "019_pitcher_base",
    "027_skillet",
    "035_power_drill",
    "048_hammer",
    "033_spatula",
)

# Ground-truth episode mass centers (used ONLY to sample hidden GT episode mass, NEVER given to causal methods!)
MULTIPART_DEFAULT_MASS_KG: dict[str, float] = {
    "025_mug": 0.22,
    "019_pitcher_base": 0.24,
    "027_skillet": 0.34,
    "035_power_drill": 0.30,
    "048_hammer": 0.30,
    "033_spatula": 0.12,
    "021_bleach_cleanser": 0.28,
    "022_windex_bottle": 0.24,
    "051_large_clamp": 0.20,
    "072-a_toy_airplane": 0.18,
    "042_adjustable_wrench": 0.26,
}

# Single object-agnostic causal prior mass used uniformly across ALL causal representations & twin sims!
CAUSAL_PRIOR_MASS_KG = 0.25

# Realistic Franka Panda Hand parallel-jaw gripper geometry (strict 80.0 mm max inner opening!)
FRANKA_MAX_OPEN_M = 0.080          # Exact 80.0 mm maximum inner finger-to-finger gap
JAW_LIMIT_TOL_MM = 0.5             # Hard trajectory ceiling: 80.5 mm across ALL simulation timesteps
PAD_HALF_X = 0.004                 # 8 mm finger pad thickness along closing axis
PAD_HALF_Y = 0.010                 # 20 mm finger pad width
PAD_HALF_Z = 0.016                 # 32 mm finger pad height
FINGER_TIP_MIN_Z = 0.002           # 2 mm minimum clearance above tabletop z=0
GRIP_MAX_FORCE_N = 45.0            # Realistic per-finger grip force limit (<= 70 N Franka spec)


def serialize_nuxel_v25_wire(body: NuxelBody, causal_mass_kg: float = CAUSAL_PRIOR_MASS_KG) -> dict[str, Any]:
    """Bit-exact lossless self-contained v2.5 wire serialization preserving `smooth_min_k`, CSG hierarchy, & geometry.

    Encodes BOTH:
      - Compact UTF-8 JSON (`wire_utf8_bytes`, `wire_zlib_bytes`) using exact round-trip IEEE-754 float64 reprs
      - Packed little-endian binary IEEE-754 float64/int16 buffer (`raw_bin_bytes`)
    using a uniform object-agnostic `causal_mass_kg` so zero hidden GT mass leaks into wire stats!
    """
    prims_json = []
    bin_chunks: list[bytes] = [
        struct.pack("<Hdd", len(body.nuxels), float(body.smooth_min_k), float(causal_mass_kg))
    ]
    pid_to_idx = {p.pid: i for i, p in enumerate(body.nuxels)}
    for p in body.nuxels:
        parent_idx = pid_to_idx[p.parent_pid] if (p.parent_pid is not None and p.parent_pid in pid_to_idx) else -1
        rec = {
            "i": p.pid,
            "s": int(p.sign),
            "l": int(p.level),
            "r": parent_idx,
            "p": [float(v) for v in p.pos],
            "q": [float(v) for v in p.quat],
            "z": [float(v) for v in p.size],
            "e": [float(v) for v in p.eps],
            "t": [float(v) for v in p.taper],
            "b": [float(v) for v in p.bend],
            "h": float(p.shell),
        }
        prims_json.append(rec)
        bin_chunks.append(struct.pack(
            "<bbh17d",
            int(p.sign),
            int(p.level),
            int(parent_idx),
            float(p.pos[0]), float(p.pos[1]), float(p.pos[2]),
            float(p.quat[0]), float(p.quat[1]), float(p.quat[2]), float(p.quat[3]),
            float(p.size[0]), float(p.size[1]), float(p.size[2]),
            float(p.eps[0]), float(p.eps[1]),
            float(p.taper[0]), float(p.taper[1]),
            float(p.bend[0]), float(p.bend[1]),
            float(p.shell),
        ))

    payload_obj = {
        "v": 25,
        "id": body.id,
        "k": float(body.smooth_min_k),
        "m": float(causal_mass_kg),
        "n": prims_json,
    }
    utf8_bytes = json.dumps(payload_obj, separators=(",", ":")).encode("utf-8")
    zlib_bytes = zlib.compress(utf8_bytes, level=9)
    raw_bin = b"".join(bin_chunks)
    return {
        "wire_utf8_bytes": int(len(utf8_bytes)),
        "wire_zlib_bytes": int(len(zlib_bytes)),
        "raw_bin_bytes": int(len(raw_bin)),
        "utf8_payload": utf8_bytes,
        "bin_payload": raw_bin,
    }


def deserialize_nuxel_v25_wire(utf8_payload: bytes) -> NuxelBody:
    """Bit-exact decode of `serialize_nuxel_v25_wire` UTF-8 payload back into `NuxelBody` (preserving exact IEEE-754 quats)."""
    obj = json.loads(utf8_payload.decode("utf-8"))
    recs = obj["n"]
    pids = [str(r["i"]) for r in recs]
    mass_tot = float(obj.get("m", CAUSAL_PRIOR_MASS_KG))
    nuxels: list[Nuxel] = []
    for r in recs:
        p_idx = int(r["r"])
        parent_pid = pids[p_idx] if 0 <= p_idx < len(pids) else None
        pos_arr = np.asarray(r["p"], dtype=np.float64)
        q_raw = np.asarray(r["q"], dtype=np.float64)
        sz_arr = np.asarray(r["z"], dtype=np.float64)
        eps_arr = np.asarray(r["e"], dtype=np.float64)
        tap_arr = np.asarray(r["t"], dtype=np.float64)
        bnd_arr = np.asarray(r["b"], dtype=np.float64)
        sh_val = float(r["h"])
        for arr in (pos_arr, q_raw, sz_arr, eps_arr, tap_arr, bnd_arr):
            if not np.all(np.isfinite(arr)):
                raise ValueError("Non-finite float in v2.5 wire payload")
        if not math.isfinite(sh_val):
            raise ValueError("Non-finite shell in v2.5 wire payload")
        q_norm = float(np.linalg.norm(q_raw))
        p_obj = Nuxel(
            pid=str(r["i"]),
            pos=pos_arr,
            quat=q_raw.copy(),
            size=sz_arr,
            eps=eps_arr,
            taper=tap_arr,
            bend=bnd_arr,
            shell=sh_val,
            sign=int(r["s"]),
            level=int(r["l"]),
            parent_pid=parent_pid,
        )
        # Preserve exact IEEE-754 bytes for already-valid unit quaternions instead of 1-ULP re-normalization drift!
        if q_raw.shape == (4,) and abs(q_norm - 1.0) <= 1e-6:
            p_obj.quat = q_raw.copy()
        nuxels.append(p_obj)
    # Distribute causal mass proportionally by volume across positive primitives
    solids = [p for p in nuxels if p.sign > 0]
    vols = [max(float(p.volume_estimate()), 1e-12) for p in solids]
    tot_v = sum(vols) if vols else 1.0
    for p in nuxels:
        m_p = (mass_tot * max(float(p.volume_estimate()), 1e-12) / tot_v) if p.sign > 0 else 0.0
        p.belief = MaterialBelief(
            mass_kg=GaussianParam(m_p, 0.1 * max(m_p, 1e-4)),
            friction=GaussianParam(0.45, 0.08),
            stiffness_npm=GaussianParam(30000.0, 3000.0),
            damping_ratio=GaussianParam(0.65, 0.05),
            yield_force_n=GaussianParam(60.0, 6.0),
        )
    return NuxelBody(str(obj["id"]), "rigid", nuxels, smooth_min_k=float(obj["k"]))


def serialize_mesh_v25_wire(
    parts: list[tuple[np.ndarray, np.ndarray]],
    mass_kg: float = CAUSAL_PRIOR_MASS_KG,
    friction: float = 0.45,
) -> dict[str, Any]:
    """Bit-exact IEEE-754 float64 lossless wire codec for mesh / convex-hull representations (UTF-8 JSON + float64 bin)."""
    hulls_payload = []
    bin_chunks: list[bytes] = [struct.pack("<4sIdd", b"MS64", len(parts), float(mass_kg), float(friction))]
    for v, f in parts:
        va = np.ascontiguousarray(v, dtype=np.float64)
        fa = np.ascontiguousarray(f, dtype=np.int32)
        hulls_payload.append({"v": va.tolist(), "f": fa.tolist()})
        bin_chunks.append(struct.pack("<II", len(va), len(fa)))
        bin_chunks.append(va.tobytes())
        bin_chunks.append(fa.tobytes())
    utf8_bytes = json.dumps(
        {"v": 25, "type": "mesh_hulls_f64", "m": float(mass_kg), "mu": float(friction), "h": hulls_payload},
        separators=(",", ":"),
    ).encode("utf-8")
    zlib_bytes = zlib.compress(utf8_bytes, level=9)
    raw_bin = b"".join(bin_chunks)
    return {
        "wire_utf8_bytes": int(len(utf8_bytes)),
        "wire_zlib_bytes": int(len(zlib_bytes)),
        "raw_bin_bytes": int(len(raw_bin)),
        "utf8_payload": utf8_bytes,
        "bin_payload": raw_bin,
    }


def deserialize_mesh_v25_wire(utf8_payload: bytes) -> tuple[list[tuple[np.ndarray, np.ndarray]], float, float]:
    """Bit-exact decode of `serialize_mesh_v25_wire` back into `(parts, mass_kg, friction)`."""
    obj = json.loads(utf8_payload.decode("utf-8"))
    parts = [
        (np.asarray(h["v"], dtype=np.float64), np.asarray(h["f"], dtype=np.int32))
        for h in obj["h"]
    ]
    return parts, float(obj["m"]), float(obj["mu"])


def serialize_voxel_v25_wire(
    centers: np.ndarray,
    vox: float,
    mass_kg: float = CAUSAL_PRIOR_MASS_KG,
    friction: float = 0.45,
) -> dict[str, Any]:
    """Bit-exact IEEE-754 float64 lossless wire codec for voxel-grid representations (UTF-8 JSON + float64 bin)."""
    ca = np.ascontiguousarray(centers, dtype=np.float64)
    utf8_bytes = json.dumps(
        {"v": 25, "type": "voxel_grid_f64", "p": float(vox), "m": float(mass_kg), "mu": float(friction), "c": ca.tolist()},
        separators=(",", ":"),
    ).encode("utf-8")
    zlib_bytes = zlib.compress(utf8_bytes, level=9)
    raw_bin = struct.pack("<4sIddd", b"VX64", len(ca), float(vox), float(mass_kg), float(friction)) + ca.tobytes()
    return {
        "wire_utf8_bytes": int(len(utf8_bytes)),
        "wire_zlib_bytes": int(len(zlib_bytes)),
        "raw_bin_bytes": int(len(raw_bin)),
        "utf8_payload": utf8_bytes,
        "bin_payload": raw_bin,
    }


def deserialize_voxel_v25_wire(utf8_payload: bytes) -> tuple[np.ndarray, float, float, float]:
    """Bit-exact decode of `serialize_voxel_v25_wire` back into `(centers, vox, mass_kg, friction)`."""
    obj = json.loads(utf8_payload.decode("utf-8"))
    return np.asarray(obj["c"], dtype=np.float64), float(obj["p"]), float(obj["m"]), float(obj["mu"])


def build_voxel_closed_rep_v25(
    pts_sor: np.ndarray,
    vox: float = 0.006,
    table_z: float = 0.0,
    mass_kg: float = CAUSAL_PRIOR_MASS_KG,
) -> dict[str, Any]:
    """Stage-separated 6 mm Voxel Grid builder (reconstruction + bit-exact IEEE-754 wire ONLY; NO surface sampling)."""
    lo = pts_sor.min(axis=0) - vox
    lo[2] = min(lo[2], table_z)
    hi = pts_sor.max(axis=0) + vox
    shape = np.ceil((hi - lo) / vox).astype(int) + 1
    grid = np.zeros(shape, dtype=bool)
    ijk = np.clip(np.floor((pts_sor - lo) / vox).astype(int), 0, shape - 1)
    grid[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True
    grid = binary_closing(grid, iterations=1)
    xy_foot = np.any(grid[:, :, : min(3, shape[2])], axis=2)
    if np.any(xy_foot):
        grid[:, :, 0] |= binary_fill_holes(xy_foot)
    occ = np.argwhere(grid)
    centers = lo + (occ + 0.5) * vox
    parts = [(c, np.full(3, 0.5 * vox)) for c in centers]
    wire = serialize_voxel_v25_wire(centers, vox, mass_kg=mass_kg)
    return {
        "grid": grid,
        "lo": lo,
        "vox": float(vox),
        "parts": parts,
        "voxel_centers": centers,
        "wire_utf8_bytes": wire["wire_utf8_bytes"],
        "wire_zlib_bytes": wire["wire_zlib_bytes"],
        "raw_bin_bytes": wire["raw_bin_bytes"],
        "n_geoms": len(parts),
    }


def sample_voxel_surface_v25(rep: dict[str, Any], n_samples: int = 2000, seed: int = 42) -> np.ndarray:
    """Sample exposed outer/inner surface points from a `build_voxel_closed_rep_v25` result."""
    return _sample_exposed_voxel_surface(rep["grid"], rep["lo"], float(rep["vox"]), n_samples=n_samples, seed=seed)


def build_mesh_coacd_rep_v25(
    pts_sor: np.ndarray,
    vox: float = 0.005,
    table_z: float = 0.0,
    mass_kg: float = CAUSAL_PRIOR_MASS_KG,
    omp_threads: int = 2,
) -> dict[str, Any]:
    """Stage-separated 5 mm Marching Cubes + CoACD builder (reconstruction + bit-exact wire ONLY; NO surface sampling)."""
    lo = pts_sor.min(axis=0) - 3 * vox
    lo[2] = min(lo[2], table_z - vox)
    hi = pts_sor.max(axis=0) + 3 * vox
    shape = np.ceil((hi - lo) / vox).astype(int) + 1
    grid = np.zeros(shape, dtype=bool)
    ijk = np.clip(np.floor((pts_sor - lo) / vox).astype(int), 0, shape - 1)
    grid[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True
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
    wire = serialize_mesh_v25_wire(parts, mass_kg=mass_kg)
    return {
        "mesh": tm,
        "parts": parts,
        "wire_utf8_bytes": wire["wire_utf8_bytes"],
        "wire_zlib_bytes": wire["wire_zlib_bytes"],
        "raw_bin_bytes": wire["raw_bin_bytes"],
        "n_geoms": len(parts),
    }


def sample_mesh_parts_surface_v25(
    parts: list[tuple[np.ndarray, np.ndarray]],
    n_samples: int = 2000,
    seed: int = 42,
) -> np.ndarray:
    """Sample area-uniform surface points across final CoACD collision hull meshes."""
    hull_meshes = [trimesh.Trimesh(vertices=v, faces=f, process=False) for v, f in parts if len(v) >= 4 and len(f) >= 4]
    coacd_tm = trimesh.util.concatenate(hull_meshes)
    surf, _ = trimesh.sample.sample_surface(coacd_tm, n_samples, seed=seed)
    return np.asarray(surf, dtype=np.float64)


@dataclass
class HandleGraspEpisodeSpec:
    """Deterministic paired episode specification for Suite M-B."""
    ep_id: int
    obj_name: str
    seed: int
    yaw_true: float
    xy_true: np.ndarray            # (2,) true object XY spawn offset on tabletop
    cam_bias_xy: np.ndarray        # (2,) static hand-eye calibration offset in [-5, +5] mm
    mass_true: float               # hidden randomized true object mass (kg) — GT sim only!
    mu_true: float                 # hidden randomized tabletop sliding friction — GT sim only!


def generate_suite_mb_specs(n_per_obj: int = 15, base_seed: int = 20265) -> list[HandleGraspEpisodeSpec]:
    """Generate deterministic paired episode specs across all 6 multi-part GT YCB objects."""
    specs: list[HandleGraspEpisodeSpec] = []
    ep_id = 0
    for oi, obj_name in enumerate(MULTIPART_GT_OBJS):
        m_nom = MULTIPART_DEFAULT_MASS_KG[obj_name]
        for k in range(n_per_obj):
            s = base_seed + oi * 1000 + k * 17
            rng = np.random.default_rng(s)
            specs.append(HandleGraspEpisodeSpec(
                ep_id=ep_id,
                obj_name=obj_name,
                seed=s,
                yaw_true=float(rng.uniform(-math.pi, math.pi)),
                xy_true=rng.uniform(-0.04, 0.04, size=2).astype(np.float64),
                cam_bias_xy=rng.uniform(-0.005, 0.005, size=2).astype(np.float64),
                mass_true=float(rng.uniform(0.80 * m_nom, 1.20 * m_nom)),
                mu_true=float(rng.uniform(0.28, 0.55)),
            ))
            ep_id += 1
    return specs


def _build_franka_gripper_xml(z_start: float, pad_half_x: float = PAD_HALF_X) -> str:
    """Return MuJoCo body XML for a realistic 80.0 mm max-opening parallel-jaw gripper with stiff mechanical stops."""
    # Inner face sits at ±q_jaw (q_jaw in [0.001, 0.040] -> exact nominal inner gap = q_L + q_R <= 80.0 mm!).
    # Stiff mechanical limit params (`solreflimit="0.002 1.0"`, `solimplimit="0.99 0.999 0.0005"`) prevent
    # soft-limit over-travel when squeezing > 80 mm bodies; full-trajectory `max_jaw_gap_mm` is also asserted!
    return f"""
    <body name="gripper_base" pos="0 0 {z_start:.4f}">
      <joint name="gx" type="slide" axis="1 0 0" range="-0.60 0.60" damping="18"/>
      <joint name="gy" type="slide" axis="0 1 0" range="-0.60 0.60" damping="18"/>
      <joint name="gz" type="slide" axis="0 0 1" range="-0.55 0.30" damping="22"/>
      <joint name="gyaw" type="hinge" axis="0 0 1" range="-6.2832 6.2832" damping="4.0"/>
      <inertial pos="0 0 0.050" mass="0.80" diaginertia="0.002 0.002 0.002"/>
      <geom name="gripper_palm" type="box" pos="0 0 0.042" size="0.048 0.015 0.012"
            rgba="0.22 0.25 0.30 1" contype="1" conaffinity="1" friction="0.6 0.01 0.001"/>
      <body name="finger_left" pos="0 0 0">
        <joint name="j_fl" type="slide" axis="1 0 0" range="0.001 0.040" limited="true"
               solreflimit="0.002 1.0" solimplimit="0.99 0.999 0.0005" damping="6.0"/>
        <inertial pos="{pad_half_x:.4f} 0 0" mass="0.08" diaginertia="0.0001 0.0001 0.0001"/>
        <geom name="pad_left" type="box" pos="{pad_half_x:.4f} 0 0"
              size="{pad_half_x:.4f} {PAD_HALF_Y:.4f} {PAD_HALF_Z:.4f}"
              rgba="0.12 0.56 0.88 1" contype="1" conaffinity="1"
              friction="1.25 0.02 0.002" condim="4"/>
        <geom name="stem_left" type="box" pos="{pad_half_x + 0.002:.4f} 0 0.024"
              size="0.004 0.008 0.010" rgba="0.35 0.38 0.44 1" contype="1" conaffinity="1"/>
      </body>
      <body name="finger_right" pos="0 0 0">
        <joint name="j_fr" type="slide" axis="-1 0 0" range="0.001 0.040" limited="true"
               solreflimit="0.002 1.0" solimplimit="0.99 0.999 0.0005" damping="6.0"/>
        <inertial pos="{-pad_half_x:.4f} 0 0" mass="0.08" diaginertia="0.0001 0.0001 0.0001"/>
        <geom name="pad_right" type="box" pos="{-pad_half_x:.4f} 0 0"
              size="{pad_half_x:.4f} {PAD_HALF_Y:.4f} {PAD_HALF_Z:.4f}"
              rgba="0.12 0.56 0.88 1" contype="1" conaffinity="1"
              friction="1.25 0.02 0.002" condim="4"/>
        <geom name="stem_right" type="box" pos="{-(pad_half_x + 0.002):.4f} 0 0.024"
              size="0.004 0.008 0.010" rgba="0.35 0.38 0.44 1" contype="1" conaffinity="1"/>
      </body>
    </body>
    """


def _build_franka_actuators_xml() -> str:
    return f"""
  <actuator>
    <position name="act_gx" joint="gx" kp="800" kv="60" ctrlrange="-0.60 0.60" forcerange="-120 120"/>
    <position name="act_gy" joint="gy" kp="800" kv="60" ctrlrange="-0.60 0.60" forcerange="-120 120"/>
    <position name="act_gz" joint="gz" kp="900" kv="70" ctrlrange="-0.55 0.30" forcerange="-150 150"/>
    <position name="act_gyaw" joint="gyaw" kp="140" kv="18" ctrlrange="-6.2832 6.2832" forcerange="-20 20"/>
    <position name="act_fl" joint="j_fl" kp="600" kv="25" ctrlrange="0.001 0.040" forcerange="{-GRIP_MAX_FORCE_N:.1f} {GRIP_MAX_FORCE_N:.1f}"/>
    <position name="act_fr" joint="j_fr" kp="600" kv="25" ctrlrange="0.001 0.040" forcerange="{-GRIP_MAX_FORCE_N:.1f} {GRIP_MAX_FORCE_N:.1f}"/>
  </actuator>
    """


def _build_gt_coacd_grasp_xml(
    gt_cache_dir: Path,
    obj_name: str,
    spec: HandleGraspEpisodeSpec,
    z_start: float = 0.38,
) -> tuple[str, dict[str, Any]]:
    """Build unified MuJoCo 4.1 scene with REAL YCB CoACD STLs + Franka 80 mm parallel-jaw gripper."""
    manifest = json.loads((gt_cache_dir / "manifest.json").read_text())
    entry = manifest[obj_name]
    obj_dir = (gt_cache_dir / obj_name).resolve()
    hull_files = entry["hull_files"]

    ext = np.asarray(entry["extents_m"], dtype=np.float64)
    com_loc = np.asarray(entry["com_aabb_m"], dtype=np.float64)
    ixx = max((spec.mass_true / 12.0) * (ext[1] ** 2 + ext[2] ** 2), 1e-6)
    iyy = max((spec.mass_true / 12.0) * (ext[0] ** 2 + ext[2] ** 2), 1e-6)
    izz = max((spec.mass_true / 12.0) * (ext[0] ** 2 + ext[1] ** 2), 1e-6)

    assets = "\n".join(
        f'    <mesh name="gt_h{i}" file="{(obj_dir / fn).as_posix()}"/>'
        for i, fn in enumerate(hull_files)
    )
    geoms = "\n".join(
        f'      <geom name="obj_h{i}" type="mesh" mesh="gt_h{i}" rgba="0.82 0.38 0.22 1" '
        f'contype="1" conaffinity="1" friction="{spec.mu_true:.3f} 0.008 0.001" condim="4"/>'
        for i in range(len(hull_files))
    )
    half_yaw = 0.5 * spec.yaw_true
    qw, qz = math.cos(half_yaw), math.sin(half_yaw)

    xml = f"""<mujoco model="v25_parallel_jaw_grasp_{obj_name}">
  <compiler angle="radian" balanceinertia="true"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" iterations="80" ls_iterations="30"/>
  <default>
    <geom solref="0.004 1.0" solimp="0.95 0.99 0.001"/>
  </default>
  <asset>
{assets}
  </asset>
  <worldbody>
    <light pos="0.3 -0.4 1.0" dir="-0.2 0.3 -0.8" diffuse="0.9 0.9 0.9"/>
    <geom name="table" type="plane" pos="0 0 0" size="2 2 0.1"
          rgba="0.90 0.92 0.95 1" contype="1" conaffinity="1"
          friction="{spec.mu_true:.3f} 0.008 0.001" condim="4"/>
    <body name="target_obj" pos="{spec.xy_true[0]:.5f} {spec.xy_true[1]:.5f} 0.0005" quat="{qw:.6f} 0 0 {qz:.6f}">
      <freejoint name="obj_free"/>
      <inertial pos="{com_loc[0]:.5f} {com_loc[1]:.5f} {com_loc[2]:.5f}" mass="{spec.mass_true:.5f}"
                diaginertia="{ixx:.7f} {iyy:.7f} {izz:.7f}"/>
{geoms}
    </body>
{_build_franka_gripper_xml(z_start=z_start)}
  </worldbody>
{_build_franka_actuators_xml()}
</mujoco>"""
    return xml, entry


def _build_nuxel_twin_grasp_xml(
    body: NuxelBody,
    mass_est: float = CAUSAL_PRIOR_MASS_KG,
    mu_est: float = 0.40,
    z_start: float = 0.38,
) -> str:
    """Build lightweight MuJoCo 4.1 twin using ONLY the reconstructed NuxelBody + Franka 80 mm gripper.

    Assigns `mass_est` proportionally by primitive volume BEFORE calling `compile_to_mujoco_xml`
    so the compiled body mass AND full rotated parallel-axis inertia tensor scale consistently!
    """
    b_copy = body.clone()
    b_copy.id = "target_obj"
    b_copy.regime = "rigid"
    k_eff = max(float(b_copy.smooth_min_k), 1.0)
    cavs_all = [p for p in b_copy.nuxels if p.sign < 0]
    live_solids = [p for p in b_copy.nuxels if p.sign > 0 and _primitive_has_live_material(p, cavs_all, k_eff)]
    if not live_solids:
        raise ValueError(f"NuxelBody {body.id!r} has no live positive primitives for twin compilation")
    live_pids = {p.pid for p in live_solids}
    live_cavs = [c for c in cavs_all if c.parent_pid is None or c.parent_pid in live_pids]
    b_copy.nuxels = live_solids + live_cavs
    solids = live_solids
    vols = [max(float(p.volume_estimate()), 1e-12) for p in solids]
    tot_v = sum(vols) if vols else 1.0
    for p in b_copy.nuxels:
        m_p = (float(mass_est) * max(float(p.volume_estimate()), 1e-12) / tot_v) if p.sign > 0 else 0.0
        p.belief = MaterialBelief(
            mass_kg=GaussianParam(m_p, 0.1 * max(m_p, 1e-4)),
            friction=GaussianParam(float(mu_est), 0.08),
            stiffness_npm=GaussianParam(30000.0, 3000.0),
            damping_ratio=GaussianParam(0.65, 0.05),
            yield_force_n=GaussianParam(60.0, 6.0),
        )

    raw_xml = compile_to_mujoco_xml(
        NuxelWorld(field=PhysicsField(), bodies=[b_copy]),
        timestep=0.002,
        include_floor=False,
    )
    root = ET.fromstring(raw_xml)
    wb = root.find("worldbody")
    obj_el = None
    for b_el in wb.findall("body"):
        if b_el.get("name") == "target_obj":
            obj_el = b_el
            break
    if obj_el is None:
        raise RuntimeError("Failed to find compiled Nuxel body in twin XML")

    for g in obj_el.findall("geom"):
        g.attrib.pop("priority", None)
        g.set("friction", f"{mu_est:.3f} 0.008 0.001")
        g.set("condim", "4")
        g.set("contype", "1")
        g.set("conaffinity", "1")
    obj_xml = ET.tostring(obj_el, encoding="unicode")

    return f"""<mujoco model="v25_nuxel_twin_grasp">
  <compiler angle="radian" balanceinertia="true"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" iterations="60"/>
  <default>
    <geom solref="0.004 1.0" solimp="0.95 0.99 0.001"/>
  </default>
  <worldbody>
    <geom name="table" type="plane" pos="0 0 0" size="2 2 0.1"
          contype="1" conaffinity="1" friction="{mu_est:.3f} 0.008 0.001" condim="4"/>
    {obj_xml}
{_build_franka_gripper_xml(z_start=z_start)}
  </worldbody>
{_build_franka_actuators_xml()}
</mujoco>"""


def _mujoco_geom_half_z(g_type: int, g_sz: np.ndarray, g_rmat: np.ndarray) -> float:
    """Exact analytical half-height along world Z for any compiled MuJoCo primitive geom."""
    rz = np.asarray(g_rmat[2, :], dtype=np.float64)
    sx, sy, sz = float(g_sz[0]), float(g_sz[1]), float(g_sz[2])
    if g_type == int(mujoco.mjtGeom.mjGEOM_BOX):
        return float(abs(rz[0]) * sx + abs(rz[1]) * sy + abs(rz[2]) * sz)
    if g_type == int(mujoco.mjtGeom.mjGEOM_SPHERE):
        return sx
    if g_type == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
        return float(math.sqrt((rz[0] * sx) ** 2 + (rz[1] * sy) ** 2 + (rz[2] * sz) ** 2))
    if g_type == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
        # MuJoCo cylinder size = [radius, half_length, 0] with symmetry axis along local Z
        sin_t = math.sqrt(max(0.0, 1.0 - float(rz[2]) ** 2))
        return float(abs(rz[2]) * sy + sx * sin_t)
    if g_type == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
        # MuJoCo capsule size = [radius, half_length, 0]
        return float(abs(rz[2]) * sy + sx)
    return float(abs(rz[0]) * sx + abs(rz[1]) * sy + abs(rz[2]) * sz)


def _execute_grasp_in_model(
    model: mujoco.MjModel,
    grasp_pos: np.ndarray,
    close_dir_xy: np.ndarray,
    pregrasp_width_m: float,
    *,
    obj_local_verts: np.ndarray | None = None,
    z_start: float = 0.38,
    lift_dz: float = 0.120,
    record_frames: bool = False,
    cam_azimuth: float = 132.0,
    cam_elevation: float = -24.0,
    cam_distance: float = 0.66,
) -> dict[str, Any]:
    """Execute one full 4-phase Franka 80 mm parallel-jaw grasp-and-lift rollout and evaluate strict lift criteria."""
    data = mujoco.MjData(model)
    obj_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target_obj")
    pad_l_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "pad_left")
    pad_r_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "pad_right")
    table_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "table")
    obj_gids = {g for g in range(model.ngeom) if int(model.geom_bodyid[g]) == obj_bid}

    g_xy = np.asarray(grasp_pos[:2], dtype=np.float64)
    c_xy = np.asarray(close_dir_xy[:2], dtype=np.float64)
    cn = float(np.linalg.norm(c_xy))
    c_xy = np.array([1.0, 0.0], dtype=np.float64) if cn < 1e-9 else (c_xy / cn)
    yaw_cmd = float(math.atan2(c_xy[1], c_xy[0]))
    half_open = float(np.clip(0.5 * float(pregrasp_width_m), 0.012, 0.040))

    j_gx = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "gx")
    j_gy = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "gy")
    j_gz = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "gz")
    j_gyaw = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "gyaw")
    j_fl = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "j_fl")
    j_fr = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "j_fr")
    adr_fl = int(model.jnt_qposadr[j_fl])
    adr_fr = int(model.jnt_qposadr[j_fr])

    data.qpos[model.jnt_qposadr[j_gx]] = g_xy[0]
    data.qpos[model.jnt_qposadr[j_gy]] = g_xy[1]
    data.qpos[model.jnt_qposadr[j_gz]] = 0.0
    data.qpos[model.jnt_qposadr[j_gyaw]] = yaw_cmd
    data.qpos[adr_fl] = half_open
    data.qpos[adr_fr] = half_open
    data.ctrl[:] = [g_xy[0], g_xy[1], 0.0, yaw_cmd, half_open, half_open]
    mujoco.mj_forward(model, data)

    # Track peak finger & jaw opening from initial state across ALL 1,040 steps (including 80 settle steps!)
    max_fl_mm = float(data.qpos[adr_fl]) * 1000.0
    max_fr_mm = float(data.qpos[adr_fr]) * 1000.0
    max_jaw_gap_mm = max_fl_mm + max_fr_mm

    def _step_and_track() -> None:
        nonlocal max_fl_mm, max_fr_mm, max_jaw_gap_mm
        mujoco.mj_step(model, data)
        ql = float(data.qpos[adr_fl]) * 1000.0
        qr = float(data.qpos[adr_fr]) * 1000.0
        if ql > max_fl_mm:
            max_fl_mm = ql
        if qr > max_fr_mm:
            max_fr_mm = qr
        if ql + qr > max_jaw_gap_mm:
            max_jaw_gap_mm = ql + qr

    for _ in range(80):
        _step_and_track()
    # Synchronize derived body poses/velocities before capturing initial resting COM height!
    mujoco.mj_forward(model, data)

    com_z0 = float(data.xipos[obj_bid, 2])
    z_target = max(float(grasp_pos[2]), PAD_HALF_Z + FINGER_TIP_MIN_Z)
    gz_target = z_target - z_start
    gz_lift = min(gz_target + lift_dz, 0.25)

    frames: list[tuple[str, np.ndarray]] = []
    renderer = None
    cam = None
    if record_frames:
        renderer = mujoco.Renderer(model, height=480, width=640)
        cam = mujoco.MjvCamera()
        # Look slightly higher (`z = 0.14`) at wider `cam_distance = 0.66` so gripper is clearly visible in Frame 1!
        cam.lookat[:] = [float(data.xipos[obj_bid, 0]), float(data.xipos[obj_bid, 1]), 0.14]
        cam.distance = cam_distance
        cam.azimuth = cam_azimuth
        cam.elevation = cam_elevation

    def _snap(label: str) -> None:
        if renderer is not None and cam is not None:
            renderer.update_scene(data, camera=cam)
            frames.append((label, renderer.render().copy()))

    # Phase 1: Vertical descent onto target grasp pose (220 steps = 0.44 s); capture Frame 1 partway into approach
    n_desc = 220
    for s in range(n_desc):
        alpha = (s + 1) / n_desc
        gz_cmd = alpha * gz_target
        data.ctrl[:] = [g_xy[0], g_xy[1], gz_cmd, yaw_cmd, half_open, half_open]
        _step_and_track()
        if s == 75:
            _snap("approach")
    _snap("pre_close")

    # Phase 2: Close parallel jaws with bounded 45 N grip force (160 steps = 0.32 s)
    n_close = 160
    for s in range(n_close):
        alpha = min(1.0, (s + 1) / 100.0)
        f_cmd = (1.0 - alpha) * half_open + alpha * 0.001
        data.ctrl[:] = [g_xy[0], g_xy[1], gz_target, yaw_cmd, f_cmd, f_cmd]
        _step_and_track()
    _snap("clamped")

    # Phase 3: Smooth vertical lift command +120 mm (300 steps = 0.60 s)
    n_lift = 300
    for s in range(n_lift):
        alpha = (s + 1) / n_lift
        gz_cmd = (1.0 - alpha) * gz_target + alpha * gz_lift
        data.ctrl[:] = [g_xy[0], g_xy[1], gz_cmd, yaw_cmd, 0.001, 0.001]
        _step_and_track()
    _snap("lifted")

    # Phase 4: Static hold & settle (280 steps = 0.56 s) — unstable grasps slip and drop!
    for _ in range(280):
        data.ctrl[:] = [g_xy[0], g_xy[1], gz_lift, yaw_cmd, 0.001, 0.001]
        _step_and_track()
    # Synchronize all derived MuJoCo quantities (xpos, xmat, xipos, cvel, contacts, efc forces) at final qpos!
    mujoco.mj_forward(model, data)
    _snap("held")

    if renderer is not None:
        renderer.close()

    # Evaluate STRICT active-solver physical grasp & lift verification (including opposing normal forces!)
    grip_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gripper_base")
    close_axis_w = data.xmat[grip_bid].reshape(3, 3)[:, 0].copy()  # Left pad sits at +X, pushes object toward -X!

    left_contacts = 0
    right_contacts = 0
    left_force_n = 0.0
    right_force_n = 0.0
    left_opposing_force_n = 0.0
    right_opposing_force_n = 0.0
    left_pos_acc = np.zeros(3, dtype=np.float64)
    right_pos_acc = np.zeros(3, dtype=np.float64)
    table_contacts = 0
    cf6 = np.zeros(6, dtype=np.float64)

    for ci in range(int(data.ncon)):
        con = data.contact[ci]
        if int(con.exclude) != 0 or int(con.efc_address) < 0 or float(con.dist) > 1e-4:
            continue
        g1, g2 = int(con.geom1), int(con.geom2)
        if (g1 == table_gid and g2 in obj_gids) or (g2 == table_gid and g1 in obj_gids):
            table_contacts += 1
        elif (g1 == pad_l_gid and g2 in obj_gids) or (g2 == pad_l_gid and g1 in obj_gids):
            mujoco.mj_contactForce(model, data, ci, cf6)
            fn = float(abs(cf6[0]))
            # Normal pointing from pad_left INTO object should align with -close_axis_w
            n_g1_to_g2 = np.asarray(con.frame[0:3], dtype=np.float64)
            n_on_obj = n_g1_to_g2 if (g1 == pad_l_gid) else -n_g1_to_g2
            opp_proj = max(0.0, float(np.dot(n_on_obj, -close_axis_w)))
            if fn > 0.20 and opp_proj > 0.30:
                left_contacts += 1
                left_force_n += fn
                left_opposing_force_n += fn * opp_proj
                left_pos_acc += fn * np.asarray(con.pos, dtype=np.float64)
        elif (g1 == pad_r_gid and g2 in obj_gids) or (g2 == pad_r_gid and g1 in obj_gids):
            mujoco.mj_contactForce(model, data, ci, cf6)
            fn = float(abs(cf6[0]))
            # Normal pointing from pad_right INTO object should align with +close_axis_w
            n_g1_to_g2 = np.asarray(con.frame[0:3], dtype=np.float64)
            n_on_obj = n_g1_to_g2 if (g1 == pad_r_gid) else -n_g1_to_g2
            opp_proj = max(0.0, float(np.dot(n_on_obj, close_axis_w)))
            if fn > 0.20 and opp_proj > 0.30:
                right_contacts += 1
                right_force_n += fn
                right_opposing_force_n += fn * opp_proj
                right_pos_acc += fn * np.asarray(con.pos, dtype=np.float64)

    left_cpos_mm = (left_pos_acc / left_force_n * 1000.0).tolist() if left_force_n > 0.0 else None
    right_cpos_mm = (right_pos_acc / right_force_n * 1000.0).tolist() if right_force_n > 0.0 else None

    com_z_end = float(data.xipos[obj_bid, 2])
    com_lift_mm = (com_z_end - com_z0) * 1000.0
    if obj_local_verts is not None and len(obj_local_verts) > 0:
        R_obj = data.xmat[obj_bid].reshape(3, 3)
        p_obj = data.xpos[obj_bid]
        z_world = obj_local_verts @ R_obj[2, :] + float(p_obj[2])
        obj_min_z_mm = float(np.min(z_world)) * 1000.0
    else:
        # Exact per-geom-type vertical support height (box, cylinder, capsule, sphere, ellipsoid)!
        z_mins = []
        for gid in obj_gids:
            g_pos = data.geom_xpos[gid]
            g_rmat = data.geom_xmat[gid].reshape(3, 3)
            g_sz = model.geom_size[gid]
            g_type = int(model.geom_type[gid])
            hz = _mujoco_geom_half_z(g_type, g_sz, g_rmat)
            z_mins.append(float(g_pos[2]) - hz)
        obj_min_z_mm = (min(z_mins) if z_mins else com_z_end) * 1000.0

    obj_vel = np.asarray(data.cvel[obj_bid, 3:6], dtype=np.float64)
    obj_speed_mps = float(np.linalg.norm(obj_vel))
    jaw_gap_mm = float(data.qpos[adr_fl] + data.qpos[adr_fr]) * 1000.0
    jaw_limit_mm = FRANKA_MAX_OPEN_M * 1000.0 + JAW_LIMIT_TOL_MM

    lifted_ok = (
        left_contacts >= 1
        and right_contacts >= 1
        and left_opposing_force_n > 0.20
        and right_opposing_force_n > 0.20
        and table_contacts == 0
        and obj_min_z_mm >= 35.0
        and com_lift_mm >= 65.0
        and obj_speed_mps <= 0.15
        and jaw_gap_mm <= jaw_limit_mm
        and max_jaw_gap_mm <= jaw_limit_mm
    )

    return {
        "lifted_success": bool(lifted_ok),
        "left_finger_contacts": int(left_contacts),
        "right_finger_contacts": int(right_contacts),
        "left_force_n": float(left_force_n),
        "right_force_n": float(right_force_n),
        "left_opposing_force_n": float(left_opposing_force_n),
        "right_opposing_force_n": float(right_opposing_force_n),
        "left_contact_pos_mm": left_cpos_mm,
        "right_contact_pos_mm": right_cpos_mm,
        "table_contacts": int(table_contacts),
        "com_lift_mm": float(com_lift_mm),
        "obj_min_z_mm": float(obj_min_z_mm),
        "obj_speed_mps": float(obj_speed_mps),
        "jaw_gap_mm": float(jaw_gap_mm),
        "max_jaw_gap_mm": float(max_jaw_gap_mm),
        "max_fl_mm": float(max_fl_mm),
        "max_fr_mm": float(max_fr_mm),
        "grasp_pos_mm": [float(v * 1000.0) for v in grasp_pos],
        "close_dir_xy": [float(c_xy[0]), float(c_xy[1])],
        "pregrasp_width_mm": float(2.0 * half_open * 1000.0),
        "frames": frames,
    }


def eval_grasp_on_gt_coacd(
    gt_cache_dir: Path,
    obj_name: str,
    spec: HandleGraspEpisodeSpec,
    grasp_pos: np.ndarray,
    close_dir_xy: np.ndarray,
    pregrasp_width_m: float,
    *,
    obj_local_verts: np.ndarray | None = None,
    record_frames: bool = False,
) -> dict[str, Any]:
    """Run one grasp-and-lift attempt on the REAL YCB CoACD ground-truth MuJoCo 4.1 environment."""
    xml, _ = _build_gt_coacd_grasp_xml(gt_cache_dir, obj_name, spec)
    model = mujoco.MjModel.from_xml_string(xml)
    return _execute_grasp_in_model(
        model,
        grasp_pos,
        close_dir_xy,
        pregrasp_width_m,
        obj_local_verts=obj_local_verts,
        record_frames=record_frames,
    )


def select_twin_verified_grasp(
    body: NuxelBody,
    cands: list[dict[str, Any]],
    *,
    max_eval: int = 4,
    mass_est: float = CAUSAL_PRIOR_MASS_KG,
) -> tuple[dict[str, Any], float, bool, int]:
    """Offline twin-verified grasp selection inside the lightweight Nuxel MuJoCo twin (~15 ms/candidate).

    Strictly preserves `cands[0]` whenever NO candidate passes twin verification (guaranteed unified fallback
    parity with `Nuxel_MultiPart_SurfaceThin`), and returns `(chosen_cand, elapsed_ms, twin_verified, chosen_idx)`.
    """
    t0 = time.perf_counter()
    if not cands:
        solids = [p for p in body.nuxels if p.sign > 0]
        c_pos = solids[0].pos.copy() if solids else np.array([0.0, 0.0, 0.04])
        fallback = {
            "pid": "fallback",
            "grasp_pos": c_pos,
            "close_dir_xy": np.array([1.0, 0.0]),
            "grip_width_m": 0.075,
            "pregrasp_width_m": FRANKA_MAX_OPEN_M,
            "score": -10.0,
        }
        return fallback, 0.0, False, 0

    # Deduplicate candidates within 14 mm and similar angle so top-K explores distinct grasp locations/axes
    unique_cands: list[dict[str, Any]] = []
    for c in cands:
        is_dup = False
        for u in unique_cands:
            d_pos = float(np.linalg.norm(c["grasp_pos"] - u["grasp_pos"]))
            ang = abs(float(np.dot(c["close_dir_xy"], u["close_dir_xy"])))
            if d_pos < 0.014 and ang > 0.92:
                is_dup = True
                break
        if not is_dup:
            unique_cands.append(c)
        if len(unique_cands) >= max_eval:
            break

    xml = _build_nuxel_twin_grasp_xml(body, mass_est=mass_est)
    model = mujoco.MjModel.from_xml_string(xml)
    best_c = unique_cands[0]
    best_idx = 0
    any_verified = False

    for ci, c in enumerate(unique_cands):
        res = _execute_grasp_in_model(
            model,
            c["grasp_pos"],
            c["close_dir_xy"],
            c.get("pregrasp_width_m", min(0.078, float(c["grip_width_m"]) + 0.028)),
        )
        if res["lifted_success"]:
            best_c = c
            best_idx = ci
            any_verified = True
            break

    dt_ms = (time.perf_counter() - t0) * 1000.0
    return best_c, dt_ms, any_verified, best_idx


def extract_thin_grasp_from_surface(
    surface_pts: np.ndarray,
    *,
    max_grip_width_m: float = 0.070,
    min_grip_width_m: float = 0.012,
    table_z: float = 0.0,
    seed: int = 0,
) -> dict[str, Any]:
    """Steel-manned geometric thin-section antipodal grasp finder shared across all 3D representations.

    Scans up to 72 deterministic candidate surface anchors across the reconstructed exterior surface:
    computes local neighborhood PCA to estimate shaft vs pinch axes, estimates local cross-section width
    via the 2nd–98th percentile span inside a ±42 mm jaw window, applies bilateral sidewall-normal,
    strip-continuation, tangential-flare, and conservative solid-enclosure risk filters, checks open-jaw
    + palm collision clearance against the sampled surface, and returns the top grasp candidate.
    """
    pts = np.asarray(surface_pts, dtype=np.float64)
    if len(pts) < 16:
        return {
            "grasp_pos": np.array([0.0, 0.0, 0.04]),
            "close_dir_xy": np.array([1.0, 0.0]),
            "grip_width_m": 0.076,
            "pregrasp_width_m": FRANKA_MAX_OPEN_M,
            "collision_pts": 999,
            "found_thin": False,
            "score": -10.0,
        }

    rng = np.random.default_rng(seed)
    tree = cKDTree(pts)
    # Estimate unsigned local 3D surface normals & surface variation via k-NN PCA for antipodal sidewall filtering
    k_n = min(10, len(pts))
    _, nn_idx = tree.query(pts, k=k_n)
    nbrs = pts[nn_idx]
    nbrs_c = nbrs - np.mean(nbrs, axis=1, keepdims=True)
    cov3 = np.einsum("nki,nkj->nij", nbrs_c, nbrs_c) / max(k_n, 1)
    evals3, evecs3 = np.linalg.eigh(cov3)
    normals = evecs3[:, :, 0]
    surf_var = evals3[:, 0] / np.maximum(np.sum(evals3, axis=1), 1e-12)
    com_xy = np.mean(pts[:, :2], axis=0)

    hi_idx = np.flatnonzero(pts[:, 2] >= table_z + 0.008)
    pool = hi_idx if len(hi_idx) >= 32 else np.arange(len(pts))
    n_anc = min(72, len(pool))
    r_pool = np.linalg.norm(pts[pool, :2] - com_xy[None, :], axis=1)
    top_r = pool[np.argsort(r_pool)[-min(24, len(pool)):]]
    uni_a = rng.choice(pool, size=max(1, n_anc - len(top_r)), replace=False)
    anchors = np.unique(np.concatenate([top_r, uni_a]))

    best: dict[str, Any] | None = None
    for ai in anchors:
        p0 = pts[ai]
        nb = tree.query_ball_point(p0, r=0.036)
        if len(nb) < 10:
            continue
        loc = pts[nb]
        c_loc = np.mean(loc, axis=0)
        xy_c = loc[:, :2] - c_loc[:2]
        cov2 = (xy_c.T @ xy_c) / max(len(loc), 1)
        _, eigvecs = np.linalg.eigh(cov2)
        for k_ax in (0, 1):
            close_xy = eigvecs[:, k_ax]
            cn = float(np.linalg.norm(close_xy))
            if cn < 1e-9:
                continue
            close_xy = close_xy / cn
            tang_xy = np.array([-close_xy[1], close_xy[0]], dtype=np.float64)

            rel = pts - c_loc[None, :]
            proj_c = rel[:, 0] * close_xy[0] + rel[:, 1] * close_xy[1]
            proj_t = rel[:, 0] * tang_xy[0] + rel[:, 1] * tang_xy[1]
            proj_z = rel[:, 2]

            # Local jaw slice + antipodal sidewall normal + tangential flare checks (rejects 90-deg wide-box corners!)
            in_strip = (np.abs(proj_t) <= PAD_HALF_Y + 0.002) & (np.abs(proj_z) <= PAD_HALF_Z)
            jaw_idx = np.flatnonzero(in_strip & (np.abs(proj_c) <= 0.042))
            if len(jaw_idx) < 6:
                continue
            pc_jaw = proj_c[jaw_idx]
            lo_c, hi_c = float(np.percentile(pc_jaw, 2)), float(np.percentile(pc_jaw, 98))
            width = hi_c - lo_c
            if not (min_grip_width_m <= width <= max_grip_width_m):
                continue

            # (1) Bilateral wall support + direct patch-centroid opposition along close_xy (rejects diagonal corner shear!)
            mid_c = 0.5 * (lo_c + hi_c)
            pos_idx = jaw_idx[pc_jaw >= mid_c + 0.15 * width]
            neg_idx = jaw_idx[pc_jaw <= mid_c - 0.15 * width]
            if len(pos_idx) < 2 or len(neg_idx) < 2:
                continue
            d_pn = np.mean(pts[pos_idx, :2], axis=0) - np.mean(pts[neg_idx, :2], axis=0)
            d_pn_n = float(np.linalg.norm(d_pn))
            if d_pn_n < 0.65 * width or abs(float(np.dot(d_pn / d_pn_n, close_xy))) < 0.86:
                continue

            # (2) Antipodal planar-sidewall normal alignment on BOTH sides: requires >= 2 locally smooth sidewall points
            #     (|n_z| <= 0.72, ||n_xy|| >= 0.50, surface variation <= 0.065 to exclude 90-deg corner creases) with
            #     |n_xy . close_xy| >= 0.78 and median >= 0.80 (exceeding the 1/sqrt(2)=0.7071 orthogonal-face bound).
            def _sidewall_aligned(idxs: np.ndarray) -> bool:
                n_sub = normals[idxs]
                sv_sub = surf_var[idxs]
                xy_norm = np.linalg.norm(n_sub[:, :2], axis=1)
                side_mask = (np.abs(n_sub[:, 2]) <= 0.72) & (xy_norm >= 0.50) & (sv_sub <= 0.065)
                if int(np.sum(side_mask)) < 2:
                    return False
                n_xy = n_sub[side_mask, :2] / xy_norm[side_mask, None]
                align = np.abs(n_xy @ close_xy)
                return float(np.median(align)) >= 0.80 and int(np.sum(align >= 0.78)) >= 2

            if not (_sidewall_aligned(pos_idx) and _sidewall_aligned(neg_idx)):
                continue

            # (3) Strip continuation & tangential flare checks:
            #   - No solid continuation in [3, 52] mm past [lo_c, hi_c] along close_xy inside the pad strip;
            #   - Combined 30 mm tangential neighborhood (|proj_t| <= 30 mm, proj_c in [lo_c-28mm, hi_c+28mm])
            #     requires >= 8 points and combined 2nd-98th percentile span <= width + 18 mm;
            #   - Per-side 42 mm tangential flare check (proj_t > +6 mm and proj_t < -6 mm, |proj_t| <= 42 mm,
            #     proj_c in [lo_c-45mm, hi_c+45mm]): any side with >= 3 points must have ptp <= width + 16 mm.
            pc_strip = proj_c[in_strip]
            cont_pos = np.any((pc_strip > hi_c + 0.003) & (pc_strip <= hi_c + 0.052))
            cont_neg = np.any((pc_strip < lo_c - 0.003) & (pc_strip >= lo_c - 0.052))
            if cont_pos or cont_neg:
                continue
            wide_t = (
                (np.abs(proj_t) <= 0.030)
                & (np.abs(proj_z) <= PAD_HALF_Z)
                & (proj_c >= lo_c - 0.028)
                & (proj_c <= hi_c + 0.028)
            )
            if int(np.sum(wide_t)) < 8:
                continue
            wt_c = proj_c[wide_t]
            if (float(np.percentile(wt_c, 98)) - float(np.percentile(wt_c, 2))) > width + 0.018:
                continue
            wide_flare = (
                (np.abs(proj_t) <= 0.042)
                & (np.abs(proj_z) <= PAD_HALF_Z)
                & (proj_c >= lo_c - 0.045)
                & (proj_c <= hi_c + 0.045)
            )
            if int(np.sum(wide_flare)) >= 6:
                wf_t = proj_t[wide_flare]
                wf_c = proj_c[wide_flare]
                for side_mask in (wf_t > 0.006, wf_t < -0.006):
                    if int(np.sum(side_mask)) >= 3:
                        sc = wf_c[side_mask]
                        if (float(np.max(sc)) - float(np.min(sc))) > width + 0.016:
                            wide_flare = None
                            break
                if wide_flare is None:
                    continue

            g_pos = c_loc.copy()
            g_pos[0] += mid_c * close_xy[0]
            g_pos[1] += mid_c * close_xy[1]
            if float(g_pos[2]) < table_z + 0.006:
                continue

            half_open = min(0.039, 0.5 * width + 0.014)
            rel_g = pts - g_pos[None, :]
            gc = rel_g[:, 0] * close_xy[0] + rel_g[:, 1] * close_xy[1]
            gt = rel_g[:, 0] * tang_xy[0] + rel_g[:, 1] * tang_xy[1]
            gz = rel_g[:, 2]

            # (4) Conservative slab-enclosure risk filter: outside the local grasp width
            #     (|gc| in [0.5*width + 7 mm, 0.5*width + 48 mm], |gt| <= 24 mm), if sampled points exist
            #     both above (gz > +4 mm) and below (gz < -4 mm) the grasp center on the same side, reject
            #     as a conservative heuristic against wide-box corner pad penetration.
            slab_lo = 0.5 * width + 0.007
            slab_hi = 0.5 * width + 0.048
            t_band = np.abs(gt) <= 0.024
            pos_slab = t_band & (gc >= slab_lo) & (gc <= slab_hi)
            neg_slab = t_band & (gc <= -slab_lo) & (gc >= -slab_hi)
            if np.any(pos_slab & (gz > 0.004)) and np.any(pos_slab & (gz < -0.004)):
                continue
            if np.any(neg_slab & (gz > 0.004)) and np.any(neg_slab & (gz < -0.004)):
                continue

            # Swept closing-corridor + unbounded top-down vertical-descent clearance check
            inner_clr = 0.5 * width + 0.004
            outer_clr = half_open + 2.0 * PAD_HALF_X + 0.004
            pad_l_hit = (
                (gc >= inner_clr)
                & (gc <= outer_clr)
                & (np.abs(gt) <= PAD_HALF_Y + 0.003)
                & (gz >= -PAD_HALF_Z)
            )
            pad_r_hit = (
                (gc <= -inner_clr)
                & (gc >= -outer_clr)
                & (np.abs(gt) <= PAD_HALF_Y + 0.003)
                & (gz >= -PAD_HALF_Z)
            )
            palm_hit = (np.abs(gc) <= 0.045) & (np.abs(gt) <= 0.015) & (gz >= 0.028) & (gz <= 0.055)
            n_col = int(np.sum(pad_l_hit) + np.sum(pad_r_hit) + np.sum(palm_hit))

            width_pref = -abs(width - 0.026) * 10.0
            torque_pen = float(np.linalg.norm(g_pos[:2] - com_xy)) * 3.5
            col_pen = 3.0 * n_col
            z_bonus = min(max(float(g_pos[2]) - table_z, 0.0), 0.12) * 3.0
            score = 2.0 + width_pref + z_bonus - torque_pen - col_pen

            if best is None or score > best["score"]:
                best = {
                    "grasp_pos": g_pos.copy(),
                    "close_dir_xy": close_xy.copy(),
                    "grip_width_m": float(width),
                    "pregrasp_width_m": float(2.0 * half_open),
                    "collision_pts": n_col,
                    "found_thin": bool(n_col == 0),
                    "score": float(score),
                }

    if best is not None:
        return best

    c_all = np.mean(pts, axis=0)
    xy = pts[:, :2] - c_all[:2]
    _, vecs = np.linalg.eigh((xy.T @ xy) / max(len(pts), 1))
    close_xy = vecs[:, 0]
    close_xy = close_xy / max(float(np.linalg.norm(close_xy)), 1e-9)
    return {
        "grasp_pos": np.array([c_all[0], c_all[1], max(float(c_all[2]), table_z + 0.025)], dtype=np.float64),
        "close_dir_xy": close_xy,
        "grip_width_m": float(np.ptp(xy @ close_xy)),
        "pregrasp_width_m": FRANKA_MAX_OPEN_M,
        "collision_pts": 999,
        "found_thin": False,
        "score": -100.0,
    }


def extract_obb_or_single_nuxel_grasp(body: NuxelBody, table_z: float = 0.0) -> dict[str, Any]:
    """Extract top analytical grasp from a NuxelBody, falling back to narrowest horizontal axis of p0 if > 70 mm."""
    cands = extract_graspable_subparts(body, max_grip_width_m=0.070, table_z=table_z)
    if cands:
        c0 = dict(cands[0])
        c0["found_thin"] = True
        return c0
    solids = [p for p in body.nuxels if p.sign > 0]
    p0 = solids[0]
    R = quat_to_rotmat(p0.quat)
    best_w = 1e9
    best_dir = np.array([1.0, 0.0])
    for ax in range(3):
        v = R[:, ax]
        hn = float(math.hypot(v[0], v[1]))
        if hn < 0.35:
            continue
        w = float(2.0 * p0.size[ax])
        if w < best_w:
            best_w = w
            best_dir = np.array([v[0] / hn, v[1] / hn], dtype=np.float64)
    return {
        "pid": p0.pid,
        "grasp_pos": np.array([p0.pos[0], p0.pos[1], max(float(p0.pos[2]), table_z + 0.025)], dtype=np.float64),
        "close_dir_xy": best_dir,
        "grip_width_m": float(best_w),
        "pregrasp_width_m": FRANKA_MAX_OPEN_M,
        "found_thin": False,
        "score": -100.0,
    }


def extract_nuxel_hybrid_grasp_pool(
    body: NuxelBody,
    *,
    table_z: float = 0.0,
    min_grip_width_m: float = 0.012,
    seed: int = 0,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Derive BOTH parametric-surface thin grasp and analytical subpart grasps purely from NuxelBody parameters.

    Returns `(primary_cand, pool)` where `primary_cand` is ALWAYS identically `pool[0]` (guaranteed unified
    fallback parity between `Nuxel_MultiPart_SurfaceThin` and `Nuxel_MultiPart_TwinSelect`!).
    """
    surf_m = _sample_body_surface_fast(body, n_samples=1600, seed=seed)
    assert len(surf_m) == 1600, f"Expected exact 1600 surface points, got {len(surf_m)}"
    g_surf = extract_thin_grasp_from_surface(
        surf_m, max_grip_width_m=0.070, min_grip_width_m=min_grip_width_m, table_z=table_z, seed=seed,
    )
    cands_ana = extract_graspable_subparts(
        body, max_grip_width_m=0.070, min_grip_width_m=min_grip_width_m, table_z=table_z,
    )
    # Always place `g_surf` at `pool[0]` so `Nuxel_MultiPart_SurfaceThin` strictly uses the shared
    # surface-thin planner and `TwinSelect` fallback (`pool[0]`) is 100% identical when twin_verified == False!
    pool = [g_surf] + cands_ana[:3]
    return pool[0], pool
