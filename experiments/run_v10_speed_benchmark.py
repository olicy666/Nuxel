#!/usr/bin/env python3
"""Nuxel v1.0 Bench-Speed: Rigorous Footprint, SDF Query, MuJoCo Compile/Rollout & Pipeline Latency Benchmark.

Zero-GPU (CPU-only + Linux MuJoCo 4.1.0) controlled comparison of Nuxel against:
  - CompactJSON, URDF XML, MJCF XML, Procedural Blender Python (LLM / Simulator formats)
  - Triangle Mesh (1.5k & 6.1k tris, watertight incl. true open-top hollow cup), PointCloud (4,096 pts),
    3DGS minimal SH0 splats (4,096 splats), and Multi-Hull CoACD-style Decomposed Mesh in MuJoCo 4.1.0.

Outputs:
  - results_v10_release/speed/bench_speed_results.json
  - results_v10_release/speed/fig22_nuxel_v10_speed_footprint.png
  - docs/assets/fig22_nuxel_v10_speed_footprint.png
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import platform
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from nuxel.baselines.representations import BlenderCodeRep
from nuxel.bridges.blender_bridge import superquadric_mesh_arrays
from nuxel.bridges.mesh_bridge import export_to_mesh
from nuxel.bridges.mujoco_bridge import _net_com_world, compile_to_mujoco_xml
from nuxel.bridges.urdf_bridge import compile_to_urdf
from nuxel.canonical import canonicalize_world
from nuxel.dynamics import HierarchicalBayesianCalibrator, SafeActiveProber
from nuxel.embodied.franka import compile_world_with_franka
from nuxel.embodied.tasks import sample_embodied_scene
from nuxel.field import PhysicsField
from nuxel.primitives import GaussianParam, MaterialBelief, Nuxel, NuxelBody
from nuxel.sdk import demo_world, format_world, parse
from nuxel.world import NuxelWorld


def _stats(samples_s: list[float], scale: float = 1000.0) -> dict[str, float]:
    arr = np.asarray(samples_s, dtype=float) * scale
    return {
        "median": round(float(np.median(arr)), 4),
        "mean": round(float(np.mean(arr)), 4),
        "p95": round(float(np.percentile(arr, 95)), 4),
        "iqr": round(float(np.percentile(arr, 75) - np.percentile(arr, 25)), 4),
        "min": round(float(np.min(arr)), 4),
    }


DEFAULT_QWEN_MODEL_PATH = (
    "/media/hznu-303/sde/xfy/.cache/huggingface/hub/"
    "models--Qwen--Qwen3-VL-4B-Instruct/snapshots/ebb281ec70b05090aa6165b016eac8ec08e71b17"
)


class _SubprocessQwenTokenizer:
    """Thin batch/single wrapper over conda python's exact Qwen3-VL BPE tokenizer."""

    def __init__(self, python_bin: str = "/home/xfy/conda/miniconda3/bin/python", model_path: str = DEFAULT_QWEN_MODEL_PATH):
        self.python_bin = python_bin
        self.model_path = model_path

    def count_batch(self, texts: list[str]) -> list[int]:
        import subprocess
        code = (
            "import json, sys; from transformers import AutoTokenizer; "
            f"tok = AutoTokenizer.from_pretrained({self.model_path!r}, local_files_only=True); "
            "texts = json.load(sys.stdin); "
            "print(json.dumps([len(tok.encode(t, add_special_tokens=False)) for t in texts]))"
        )
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        res = subprocess.run([self.python_bin, "-c", code], input=json.dumps(texts), text=True, capture_output=True, env=env, timeout=120)
        if res.returncode != 0 or not res.stdout.strip():
            raise RuntimeError(f"Qwen3-VL BPE subprocess failed: {res.stderr}")
        return json.loads(res.stdout.strip())


def _load_qwen_tokenizer():
    """Load real Qwen3-VL BPE tokenizer (direct or via server conda python)."""
    try:
        from transformers import AutoTokenizer
        if Path(DEFAULT_QWEN_MODEL_PATH).exists():
            tok = AutoTokenizer.from_pretrained(DEFAULT_QWEN_MODEL_PATH, local_files_only=True)
            return tok, "Qwen3-VL-4B-Instruct (direct)"
    except Exception:
        pass
    conda_py = "/home/xfy/conda/miniconda3/bin/python"
    if Path(conda_py).exists() and Path(DEFAULT_QWEN_MODEL_PATH).exists():
        return _SubprocessQwenTokenizer(conda_py, DEFAULT_QWEN_MODEL_PATH), "Qwen3-VL-4B-Instruct (exact_bpe_subprocess)"
    return None, "unavailable"


def _make_cluttered_6obj_world() -> NuxelWorld:
    """Standardized 6-body tabletop scene: table + box + cylinder + hollow cup + heavy steel block + sphere."""
    table = NuxelBody(
        id="table",
        regime="fixed",
        nuxels=[
            Nuxel(
                pid="p0",
                pos=np.array([0.0, 0.0, -0.025]),
                quat=np.array([1.0, 0.0, 0.0, 0.0]),
                size=np.array([0.45, 0.35, 0.025]),
                eps=np.array([0.12, 0.12]),
                belief=MaterialBelief(
                    mass_kg=GaussianParam(15.0, 0.1),
                    friction=GaussianParam(0.60, 0.02),
                    stiffness_npm=GaussianParam(9000.0, 100.0),
                    yield_force_n=GaussianParam(500.0, 10.0),
                ),
            )
        ],
    )
    box = NuxelBody(
        id="wood_box",
        regime="rigid",
        nuxels=[
            Nuxel(
                pid="p0",
                pos=np.array([-0.14, -0.08, 0.045]),
                quat=np.array([1.0, 0.0, 0.0, 0.0]),
                size=np.array([0.055, 0.045, 0.045]),
                eps=np.array([0.16, 0.16]),
                belief=MaterialBelief(
                    mass_kg=GaussianParam(0.65, 0.05),
                    friction=GaussianParam(0.55, 0.03),
                    stiffness_npm=GaussianParam(4200.0, 200.0),
                    yield_force_n=GaussianParam(120.0, 5.0),
                ),
            )
        ],
    )
    cyl = NuxelBody(
        id="metal_can",
        regime="rigid",
        nuxels=[
            Nuxel(
                pid="p0",
                pos=np.array([0.14, -0.08, 0.055]),
                quat=np.array([1.0, 0.0, 0.0, 0.0]),
                size=np.array([0.038, 0.038, 0.055]),
                eps=np.array([0.14, 1.0]),
                belief=MaterialBelief(
                    mass_kg=GaussianParam(0.48, 0.04),
                    friction=GaussianParam(0.42, 0.03),
                    stiffness_npm=GaussianParam(6000.0, 200.0),
                    yield_force_n=GaussianParam(90.0, 5.0),
                ),
            )
        ],
    )
    cup = NuxelBody(
        id="ceramic_cup",
        regime="elastoplastic",
        nuxels=[
            Nuxel(
                pid="p0",
                pos=np.array([0.0, 0.04, 0.060]),
                quat=np.array([1.0, 0.0, 0.0, 0.0]),
                size=np.array([0.052, 0.052, 0.060]),
                eps=np.array([0.14, 1.0]),
                sign=+1,
                belief=MaterialBelief(
                    mass_kg=GaussianParam(0.34, 0.03),
                    friction=GaussianParam(0.48, 0.03),
                    stiffness_npm=GaussianParam(3400.0, 150.0),
                    yield_force_n=GaussianParam(7.0, 0.4),
                ),
            ),
            Nuxel(
                pid="c0",
                pos=np.array([0.0, 0.04, 0.070]),
                quat=np.array([1.0, 0.0, 0.0, 0.0]),
                size=np.array([0.042, 0.042, 0.052]),
                eps=np.array([0.14, 1.0]),
                sign=-1,
                belief=MaterialBelief(
                    mass_kg=GaussianParam(0.0, 0.0),
                    friction=GaussianParam(0.48, 0.03),
                    stiffness_npm=GaussianParam(3400.0, 150.0),
                    yield_force_n=GaussianParam(7.0, 0.4),
                ),
            ),
        ],
    )
    steel = NuxelBody(
        id="steel_weight",
        regime="rigid",
        nuxels=[
            Nuxel(
                pid="p0",
                pos=np.array([-0.14, 0.10, 0.042]),
                quat=np.array([1.0, 0.0, 0.0, 0.0]),
                size=np.array([0.048, 0.048, 0.042]),
                eps=np.array([0.12, 0.12]),
                belief=MaterialBelief(
                    mass_kg=GaussianParam(1.80, 0.08),
                    friction=GaussianParam(0.70, 0.04),
                    stiffness_npm=GaussianParam(8500.0, 250.0),
                    yield_force_n=GaussianParam(300.0, 10.0),
                ),
            )
        ],
    )
    ball = NuxelBody(
        id="rubber_sphere",
        regime="rigid",
        nuxels=[
            Nuxel(
                pid="p0",
                pos=np.array([0.14, 0.09, 0.040]),
                quat=np.array([1.0, 0.0, 0.0, 0.0]),
                size=np.array([0.040, 0.040, 0.040]),
                eps=np.array([1.0, 1.0]),
                belief=MaterialBelief(
                    mass_kg=GaussianParam(0.28, 0.02),
                    friction=GaussianParam(0.75, 0.04),
                    stiffness_npm=GaussianParam(2200.0, 120.0),
                    yield_force_n=GaussianParam(80.0, 4.0),
                ),
            )
        ],
    )
    return NuxelWorld(
        bodies=[table, box, cyl, cup, steel, ball],
        field=PhysicsField.earth(),
    )


def _make_watertight_hollow_cup_mesh(
    center: np.ndarray,
    r_out: float = 0.052,
    r_in: float = 0.042,
    hz: float = 0.060,
    bottom_thick: float = 0.012,
    n_seg: int = 48,
    n_z: int = 8,
):
    """Build a closed, watertight, outward-oriented open-top hollow cup Trimesh."""
    import trimesh

    z_bot = -hz
    z_top = hz
    z_in_bot = -hz + bottom_thick
    thetas = np.linspace(0.0, 2.0 * np.pi, n_seg, endpoint=False)

    verts: list[list[float]] = []
    faces: list[tuple[int, int, int]] = []

    # Outer bottom center & inner bottom center
    v_out_bot_c = 0
    verts.append([0.0, 0.0, z_bot])
    v_in_bot_c = 1
    verts.append([0.0, 0.0, z_in_bot])

    # Outer wall rings: z_bot -> z_top (n_z + 1 rings)
    z_out_levels = np.linspace(z_bot, z_top, n_z + 1)
    out_ring_start = len(verts)
    for z in z_out_levels:
        for th in thetas:
            verts.append([r_out * np.cos(th), r_out * np.sin(th), float(z)])

    # Inner wall rings: z_top -> z_in_bot (n_z + 1 rings)
    z_in_levels = np.linspace(z_top, z_in_bot, n_z + 1)
    in_ring_start = len(verts)
    for z in z_in_levels:
        for th in thetas:
            verts.append([r_in * np.cos(th), r_in * np.sin(th), float(z)])

    def out_idx(r_i: int, s_i: int) -> int:
        return out_ring_start + r_i * n_seg + (s_i % n_seg)

    def in_idx(r_i: int, s_i: int) -> int:
        return in_ring_start + r_i * n_seg + (s_i % n_seg)

    # Bottom outer cap (normal -Z)
    for s in range(n_seg):
        faces.append((v_out_bot_c, out_idx(0, s + 1), out_idx(0, s)))
    # Outer wall (normal +r)
    for r in range(n_z):
        for s in range(n_seg):
            a, b = out_idx(r, s), out_idx(r, s + 1)
            c, d = out_idx(r + 1, s + 1), out_idx(r + 1, s)
            faces.append((a, b, c))
            faces.append((a, c, d))
    # Top annular rim (normal +Z)
    for s in range(n_seg):
        a, b = out_idx(n_z, s), out_idx(n_z, s + 1)
        c, d = in_idx(0, s + 1), in_idx(0, s)
        faces.append((a, b, c))
        faces.append((a, c, d))
    # Inner wall (normal -r, facing cavity)
    for r in range(n_z):
        for s in range(n_seg):
            a, b = in_idx(r, s), in_idx(r, s + 1)
            c, d = in_idx(r + 1, s + 1), in_idx(r + 1, s)
            faces.append((a, b, c))
            faces.append((a, c, d))
    # Inner bottom cap (normal +Z)
    for s in range(n_seg):
        faces.append((v_in_bot_c, in_idx(n_z, s), in_idx(n_z, s + 1)))

    v_arr = np.asarray(verts, dtype=float) + np.asarray(center, dtype=float)
    mesh = trimesh.Trimesh(vertices=v_arr, faces=np.asarray(faces, dtype=np.int32), process=True)
    trimesh.repair.fix_normals(mesh)
    return mesh


def _body_to_watertight_trimesh(body: NuxelBody, u_res: int = 32, v_res: int = 24):
    import trimesh

    solids = [p for p in body.nuxels if p.sign >= 0]
    cavs = [p for p in body.nuxels if p.sign < 0]
    if cavs and solids:
        s0, c0 = solids[0], cavs[0]
        n_seg = max(24, u_res)
        n_z = max(4, v_res // 3)
        r_out = float(0.5 * (s0.size[0] + s0.size[1]))
        r_in = float(0.5 * (c0.size[0] + c0.size[1]))
        hz = float(s0.size[2])
        bottom_thick = max(0.006, float((c0.pos[2] - c0.size[2]) - (s0.pos[2] - s0.size[2])))
        return _make_watertight_hollow_cup_mesh(
            center=np.asarray(s0.pos, dtype=float),
            r_out=r_out,
            r_in=r_in,
            hz=hz,
            bottom_thick=bottom_thick,
            n_seg=n_seg,
            n_z=n_z,
        )
    parts = []
    for p in solids:
        v, f = superquadric_mesh_arrays(p, u_res=u_res, v_res=v_res)
        parts.append(trimesh.Trimesh(vertices=v, faces=f, process=False))
    return trimesh.util.concatenate(parts)


# ---------------------------------------------------------------------------
# Track S1: Storage Footprint & Real Qwen3-VL BPE Token Count
# ---------------------------------------------------------------------------
def run_track_s1_footprint(worlds: dict[str, NuxelWorld], tokenizer) -> dict[str, Any]:
    import trimesh

    per_world: dict[str, Any] = {}
    methods_bytes: dict[str, list[int]] = {}
    methods_gzip: dict[str, list[int]] = {}
    methods_bpe: dict[str, list[int]] = {}

    pending_bpe: list[tuple[str, str, str]] = []

    def _rec(wname: str, key: str, raw: bytes, text_for_bpe: str | None = None):
        gz = len(gzip.compress(raw, compresslevel=6))
        per_world[wname][key] = {"bytes": len(raw), "gzip_bytes": gz, "bpe_tokens": None}
        methods_bytes.setdefault(key, []).append(len(raw))
        methods_gzip.setdefault(key, []).append(gz)
        if text_for_bpe is not None:
            pending_bpe.append((wname, key, text_for_bpe))

    for wname, world in worlds.items():
        per_world[wname] = {"n_bodies": len(world.bodies), "n_nuxels": sum(len(b.nuxels) for b in world.bodies)}

        # Text / LLM-native formats
        nux_dec = format_world(world, codec="full_decimal", canonicalize=True)
        _rec(wname, "nuxel_full_decimal", nux_dec.encode("utf-8"), nux_dec)

        nux_anc = format_world(world, codec="full_decimal_anchored", canonicalize=True)
        _rec(wname, "nuxel_v10_anchored", nux_anc.encode("utf-8"), nux_anc)

        cjson = format_world(world, codec="compact_json", canonicalize=True)
        _rec(wname, "compact_json", cjson.encode("utf-8"), cjson)

        urdf_xml = compile_to_urdf(world)
        _rec(wname, "urdf_xml", urdf_xml.encode("utf-8"), urdf_xml)

        mjcf_xml = compile_to_mujoco_xml(world)
        _rec(wname, "mjcf_xml", mjcf_xml.encode("utf-8"), mjcf_xml)

        blender_py = BlenderCodeRep.from_world(world).script
        _rec(wname, "blender_python", blender_py.encode("utf-8"), blender_py)

        # Geometry-only 3D formats (no mass/friction/yield/joints!)
        meshes_med = [_body_to_watertight_trimesh(b, u_res=32, v_res=24) for b in world.bodies]
        scene_med = trimesh.Scene(meshes_med)
        glb_med = scene_med.export(file_type="glb")
        obj_med = trimesh.util.concatenate(meshes_med).export(file_type="obj").encode("utf-8")
        _rec(wname, "mesh_glb_1.5k_per_body", glb_med, None)
        _rec(wname, "mesh_obj_1.5k_per_body", obj_med, None)
        per_world[wname]["mesh_1.5k_total_tris"] = int(sum(len(m.faces) for m in meshes_med))

        meshes_hi = [_body_to_watertight_trimesh(b, u_res=64, v_res=48) for b in world.bodies]
        glb_hi = trimesh.Scene(meshes_hi).export(file_type="glb")
        _rec(wname, "mesh_glb_6.1k_per_body", glb_hi, None)
        per_world[wname]["mesh_6.1k_total_tris"] = int(sum(len(m.faces) for m in meshes_hi))

        # Point Cloud: 4,096 float32 XYZ + Normal per body (24 bytes/point)
        rng = np.random.default_rng(42)
        pc_chunks = []
        for m in meshes_med:
            pts, fidx = trimesh.sample.sample_surface(m, 4096, seed=42)
            nrms = m.face_normals[fidx]
            pc_chunks.append(np.hstack([pts, nrms]).astype(np.float32))
        pc_raw = np.vstack(pc_chunks).tobytes()
        _rec(wname, "pointcloud_4k_xyz_nrm", pc_raw, None)

        # 3DGS SH0 minimal: 4,096 splats/body * 14 float32s (pos3, quat4, scale3, opacity1, rgb3 = 56 B/splat)
        # Note: Full SH3 3DGS is 59 float32s = 236 B/splat (4.21x larger than minimal SH0).
        n_splats = 4096 * len(world.bodies)
        gs_arr = rng.normal(0.0, 0.1, size=(n_splats, 14)).astype(np.float32)
        _rec(wname, "3dgs_4k_sh0_minimal", gs_arr.tobytes(), None)

    # Batch-count exact Qwen3-VL BPE tokens once (zero per-string subprocess overhead)
    if tokenizer is not None and pending_bpe:
        texts = [item[2] for item in pending_bpe]
        if isinstance(tokenizer, _SubprocessQwenTokenizer):
            counts = tokenizer.count_batch(texts)
        else:
            counts = [len(tokenizer.encode(t, add_special_tokens=False)) for t in texts]
        for (wname, key, _), cnt in zip(pending_bpe, counts):
            per_world[wname][key]["bpe_tokens"] = int(cnt)
            methods_bpe.setdefault(key, []).append(int(cnt))

    summary = {}
    base_bytes = float(np.mean(methods_bytes["nuxel_full_decimal"]))
    base_bpe = float(np.mean(methods_bpe["nuxel_full_decimal"])) if "nuxel_full_decimal" in methods_bpe else None
    for key in methods_bytes:
        mb = float(np.mean(methods_bytes[key]))
        mg = float(np.mean(methods_gzip[key]))
        mt = float(np.mean(methods_bpe[key])) if key in methods_bpe else None
        summary[key] = {
            "mean_bytes": round(mb, 1),
            "mean_gzip_bytes": round(mg, 1),
            "bytes_ratio_vs_nuxel": round(mb / base_bytes, 2),
            "mean_bpe_tokens": round(mt, 1) if mt is not None else None,
            "bpe_ratio_vs_nuxel": round(mt / base_bpe, 2) if (mt is not None and base_bpe) else None,
        }
    return {"per_world": per_world, "summary": summary}


# ---------------------------------------------------------------------------
# Track S2: Contact SDF + Outward Unit Normal Query Throughput & Accuracy
# ---------------------------------------------------------------------------
def _nuxel_kkt_sdf_fast(nuxel: Nuxel, pts: np.ndarray, n_iters: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Numerical KKT Euclidean distance refinement for a single superquadric (honest exact-Euclid cost)."""
    from nuxel.primitives import quat_to_rotmat

    R = quat_to_rotmat(nuxel.quat)
    local = (pts - nuxel.pos) @ R
    size = np.maximum(np.asarray(nuxel.size, dtype=float), 1e-6)
    e1, e2 = float(nuxel.eps[0]), float(nuxel.eps[1])
    # Radial initial guess on zero-level surface
    u = np.abs(local) / size
    xy = (np.maximum(u[:, 0], 1e-12) ** (2.0 / e2) + np.maximum(u[:, 1], 1e-12) ** (2.0 / e2)) ** (e2 / e1)
    F = (xy + np.maximum(u[:, 2], 1e-12) ** (2.0 / e1)) ** (e1 / 2.0)
    sign = np.where(F < 1.0, -1.0, 1.0)
    x = local / np.maximum(F[:, None], 1e-6)
    for _ in range(n_iters):
        ux = np.abs(x) / size
        xy_g = (np.maximum(ux[:, 0], 1e-12) ** (2.0 / e2) + np.maximum(ux[:, 1], 1e-12) ** (2.0 / e2))
        xy_p = xy_g ** (e2 / e1)
        f_val = (xy_p + np.maximum(ux[:, 2], 1e-12) ** (2.0 / e1)) ** (e1 / 2.0) - 1.0
        # Analytical gradient of F(x)
        dF_dxy = 0.5 * e1 * ((xy_p + np.maximum(ux[:, 2], 1e-12) ** (2.0 / e1)) ** (e1 / 2.0 - 1.0)) * (e2 / e1) * (xy_g ** (e2 / e1 - 1.0))
        gx = dF_dxy * (2.0 / e2) * (np.maximum(ux[:, 0], 1e-12) ** (2.0 / e2 - 1.0)) * np.sign(x[:, 0]) / size[0]
        gy = dF_dxy * (2.0 / e2) * (np.maximum(ux[:, 1], 1e-12) ** (2.0 / e2 - 1.0)) * np.sign(x[:, 1]) / size[1]
        gz = 0.5 * e1 * ((xy_p + np.maximum(ux[:, 2], 1e-12) ** (2.0 / e1)) ** (e1 / 2.0 - 1.0)) * (2.0 / e1) * (np.maximum(ux[:, 2], 1e-12) ** (2.0 / e1 - 1.0)) * np.sign(x[:, 2]) / size[2]
        grad = np.column_stack([gx, gy, gz])
        g2 = np.maximum(np.sum(grad * grad, axis=1, keepdims=True), 1e-12)
        nrm = grad / np.sqrt(g2)
        # Project onto F=0 + tangent step toward local
        x = x - (f_val[:, None] / g2) * grad
        diff = local - x
        tang = diff - np.sum(diff * nrm, axis=1, keepdims=True) * nrm
        x = x + 0.35 * tang
    dists = sign * np.linalg.norm(local - x, axis=1)
    n_world = nrm @ R.T
    n_world /= np.maximum(np.linalg.norm(n_world, axis=1, keepdims=True), 1e-12)
    return dists, n_world


def _run_s2_on_body(name: str, body: NuxelBody, n_queries: int = 4096, n_runs: int = 15) -> dict[str, Any]:
    import trimesh

    rng = np.random.default_rng(2026)
    solids = [p for p in body.nuxels if p.sign >= 0]
    cavs = [p for p in body.nuxels if p.sign < 0]
    center = np.asarray(solids[0].pos, dtype=float)
    half = np.asarray(solids[0].size, dtype=float)

    # Stratified query points: around outer shell, inside wall, inside cavity (if hollow), and exterior
    q_parts = []
    q_parts.append(center + rng.uniform(-1.5 * half, 1.5 * half, size=(n_queries // 2, 3)))
    if cavs:
        c0 = cavs[0]
        q_parts.append(c0.pos + rng.uniform(-0.85 * c0.size, 0.85 * c0.size, size=(n_queries // 4, 3)))
        q_parts.append(center + rng.uniform(-1.15 * half, 1.15 * half, size=(n_queries - n_queries // 2 - n_queries // 4, 3)))
    else:
        q_parts.append(center + rng.uniform(-0.9 * half, 0.9 * half, size=(n_queries - n_queries // 2, 3)))
    pts = np.vstack(q_parts).astype(np.float64)

    # Exact analytical ground-truth inside/outside via CSG superquadric (and cavity mask)
    gt_sdf = body.sdf(pts)
    gt_inside = gt_sdf <= 0.0
    if cavs:
        cav_mask = (solids[0].sdf(pts) <= 0.0) & (cavs[0].sdf(pts) < -0.002)
    else:
        cav_mask = np.zeros(len(pts), dtype=bool)

    results: dict[str, Any] = {"n_queries": n_queries, "n_cavity_pts": int(np.sum(cav_mask))}

    # 1. Nuxel Analytic CSG SDF + Normal (zero build time!)
    for _ in range(3):
        _, _ = body.sdf_and_normal(pts)
    t_runs = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        d, n = body.sdf_and_normal(pts)
        t_runs.append(time.perf_counter() - t0)
    io_acc = float(np.mean((d <= 0.0) == gt_inside) * 100.0)
    cav_acc = float(np.mean((d[cav_mask] > 0.0)) * 100.0) if np.any(cav_mask) else None
    st = _stats(t_runs, 1000.0)
    results["nuxel_analytic_sdf"] = {
        "build_ms": 0.0,
        "query_ms": st,
        "m_queries_per_sec": round(n_queries / (st["median"] * 1e3), 3),
        "io_acc_pct": round(io_acc, 2),
        "cavity_acc_pct": round(cav_acc, 2) if cav_acc is not None else None,
    }

    # 2. Nuxel Exact KKT Euclidean SDF (honest exact-distance cost)
    def _kkt_body(p_in):
        d_s, n_s = _nuxel_kkt_sdf_fast(solids[0], p_in)
        if cavs:
            d_c, n_c = _nuxel_kkt_sdf_fast(cavs[0], p_in)
            use_c = (-d_c) > d_s
            d_out = np.where(use_c, -d_c, d_s)
            n_out = np.where(use_c[:, None], -n_c, n_s)
            return d_out, n_out
        return d_s, n_s

    for _ in range(2):
        _kkt_body(pts)
    t_runs = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        d, n = _kkt_body(pts)
        t_runs.append(time.perf_counter() - t0)
    st = _stats(t_runs, 1000.0)
    results["nuxel_kkt_euclid"] = {
        "build_ms": 0.0,
        "query_ms": st,
        "m_queries_per_sec": round(n_queries / (st["median"] * 1e3), 3),
        "io_acc_pct": round(float(np.mean((d <= 0.0) == gt_inside) * 100.0), 2),
        "cavity_acc_pct": round(float(np.mean(d[cav_mask] > 0.0) * 100.0), 2) if np.any(cav_mask) else None,
    }

    # Build watertight meshes for Mesh BVH, PointCloud, and 3DGS baselines
    mesh_med = _body_to_watertight_trimesh(body, u_res=32, v_res=24)
    mesh_hi = _body_to_watertight_trimesh(body, u_res=64, v_res=48)
    assert mesh_med.is_watertight, f"mesh_med not watertight for {name}"
    assert mesh_hi.is_watertight, f"mesh_hi not watertight for {name}"

    # 3. PointCloud (4,096 oriented points, cKDTree)
    surf_pts, fidx = trimesh.sample.sample_surface(mesh_med, 4096, seed=42)
    surf_nrm = mesh_med.face_normals[fidx]
    t0 = time.perf_counter()
    tree_pc = cKDTree(surf_pts)
    pc_build_ms = (time.perf_counter() - t0) * 1000.0

    def _pc_query(p_in):
        dists, idxs = tree_pc.query(p_in, k=1, workers=1)
        nrms = surf_nrm[idxs]
        diff = p_in - surf_pts[idxs]
        sgn = np.where(np.sum(diff * nrms, axis=1) < 0.0, -1.0, 1.0)
        return sgn * dists, nrms

    for _ in range(3):
        _pc_query(pts)
    t_runs = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        d, n = _pc_query(pts)
        t_runs.append(time.perf_counter() - t0)
    st = _stats(t_runs, 1000.0)
    results["pointcloud_4k_ckdtree"] = {
        "build_ms": round(pc_build_ms, 3),
        "query_ms": st,
        "m_queries_per_sec": round(n_queries / (st["median"] * 1e3), 3),
        "io_acc_pct": round(float(np.mean((d <= 0.0) == gt_inside) * 100.0), 2),
        "cavity_acc_pct": round(float(np.mean(d[cav_mask] > 0.0) * 100.0), 2) if np.any(cav_mask) else None,
    }

    # 4. 3DGS Proxy (1,200 surface Gaussians, k=16 local Mahalanobis density)
    gs_pts, gs_fidx = trimesh.sample.sample_surface(mesh_med, 1200, seed=7)
    gs_nrm = mesh_med.face_normals[gs_fidx]
    gs_sigma2 = (0.008 ** 2)
    t0 = time.perf_counter()
    tree_gs = cKDTree(gs_pts)
    gs_build_ms = (time.perf_counter() - t0) * 1000.0

    def _gs_query(p_in):
        dists, idxs = tree_gs.query(p_in, k=16, workers=1)
        w = np.exp(-0.5 * (dists ** 2) / gs_sigma2)
        density = np.sum(w, axis=1)
        w_nrm = np.sum(w[:, :, None] * gs_nrm[idxs], axis=1)
        w_nrm /= np.maximum(np.linalg.norm(w_nrm, axis=1, keepdims=True), 1e-12)
        # Density thresholded pseudo-SDF (standard 3DGS occupancy heuristic — cannot distinguish deep interior!)
        pseudo_sdf = np.where(density > 0.35, -dists[:, 0], dists[:, 0])
        return pseudo_sdf, w_nrm

    for _ in range(2):
        _gs_query(pts)
    t_runs = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        d, n = _gs_query(pts)
        t_runs.append(time.perf_counter() - t0)
    st = _stats(t_runs, 1000.0)
    results["3dgs_1200_density_k16"] = {
        "build_ms": round(gs_build_ms, 3),
        "query_ms": st,
        "m_queries_per_sec": round(n_queries / (st["median"] * 1e3), 3),
        "io_acc_pct": round(float(np.mean((d <= 0.0) == gt_inside) * 100.0), 2),
        "cavity_acc_pct": round(float(np.mean(d[cav_mask] > 0.0) * 100.0), 2) if np.any(cav_mask) else None,
    }

    # 5 & 6. Triangle Mesh BVH (1.5k tris & 6.1k tris, Trimesh ProximityQuery)
    # Note: Trimesh signed_distance returns positive inside, negative outside -> negate to match SDF<0 inside.
    for tag, mesh_obj in [("mesh_bvh_1.5k_tris", mesh_med), ("mesh_bvh_6.1k_tris", mesh_hi)]:
        t0 = time.perf_counter()
        pq = trimesh.proximity.ProximityQuery(mesh_obj)
        _ = mesh_obj.triangles_tree
        m_build_ms = (time.perf_counter() - t0) * 1000.0

        # Use smaller repeat count if mesh BVH takes >200ms per 4,096 pts so total runtime stays crisp
        t0 = time.perf_counter()
        closest, dists, tri_id = pq.on_surface(pts)
        inside_flags = mesh_obj.contains(pts)
        probe_s = time.perf_counter() - t0
        n_rep = 5 if probe_s > 0.15 else n_runs

        t_runs = []
        for _ in range(n_rep):
            t0 = time.perf_counter()
            _, dists, tri_id = pq.on_surface(pts)
            inside_flags = mesh_obj.contains(pts)
            nrms = mesh_obj.face_normals[tri_id]
            d_mesh = np.where(inside_flags, -dists, dists)
            t_runs.append(time.perf_counter() - t0)
        st = _stats(t_runs, 1000.0)
        results[tag] = {
            "n_tris": int(len(mesh_obj.faces)),
            "watertight": bool(mesh_obj.is_watertight),
            "build_ms": round(m_build_ms, 3),
            "query_ms": st,
            "m_queries_per_sec": round(n_queries / (st["median"] * 1e3), 3),
            "io_acc_pct": round(float(np.mean((d_mesh <= 0.0) == gt_inside) * 100.0), 2),
            "cavity_acc_pct": round(float(np.mean(d_mesh[cav_mask] > 0.0) * 100.0), 2) if np.any(cav_mask) else None,
        }

    return results


def run_track_s2_sdf(worlds: dict[str, NuxelWorld]) -> dict[str, Any]:
    box_body = worlds["W4_cluttered_6obj"].bodies[1]   # solid wood_box
    cup_body = worlds["W4_cluttered_6obj"].bodies[3]   # hollow ceramic_cup
    return {
        "solid_box": _run_s2_on_body("solid_box", box_body, n_queries=4096, n_runs=20),
        "hollow_cup": _run_s2_on_body("hollow_cup", cup_body, n_queries=4096, n_runs=20),
    }


# ---------------------------------------------------------------------------
# Track S3: Real Linux MuJoCo 4.1.0 Compile & Rollout Throughput
# ---------------------------------------------------------------------------
def _mesh_to_inline_mjcf_attrs(mesh_obj, center: np.ndarray) -> tuple[str, str]:
    """Serialize vertices & faces relative to body origin for inline MuJoCo <mesh> asset."""
    v = np.asarray(mesh_obj.vertices, dtype=float) - np.asarray(center, dtype=float)
    f = np.asarray(mesh_obj.faces, dtype=np.int32)
    v_str = " ".join(f"{x:.6g}" for x in v.ravel())
    f_str = " ".join(str(int(i)) for i in f.ravel())
    return v_str, f_str


def _build_coacd_hollow_cup_parts(r_out: float, r_in: float, hz: float, bottom_thick: float, n_parts: int = 16):
    """Build 16 convex wall wedges + 1 bottom disk mimicking CoACD/VHACD hollow cup decomposition."""
    import trimesh

    parts = []
    # Bottom disk
    bot = trimesh.creation.cylinder(radius=r_out, height=bottom_thick, sections=24)
    bot.apply_translation([0.0, 0.0, -hz + 0.5 * bottom_thick])
    parts.append(bot)
    # 16 annular convex wall wedges
    wall_h = 2.0 * hz - bottom_thick
    z_mid = -hz + bottom_thick + 0.5 * wall_h
    dth = 2.0 * np.pi / n_parts
    for k in range(n_parts):
        th0, th1 = k * dth, (k + 1) * dth
        verts = []
        for z in (z_mid - 0.5 * wall_h, z_mid + 0.5 * wall_h):
            for th in (th0, th1):
                verts.append([r_out * np.cos(th), r_out * np.sin(th), z])
                verts.append([r_in * np.cos(th), r_in * np.sin(th), z])
        wedge = trimesh.convex.convex_hull(np.asarray(verts, dtype=float))
        parts.append(wedge)
    return parts


def _convert_mjcf_to_mesh_variant(
    world: NuxelWorld,
    base_xml: str,
    u_res: int,
    v_res: int,
    decompose_hollow: bool = False,
) -> tuple[str, dict[str, int]]:
    """Replace Nuxel analytical geoms with equivalent inline MuJoCo <mesh> collision geoms."""
    root = ET.fromstring(base_xml)
    asset = root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")
    worldbody = root.find("worldbody")

    body_map = {b.id: b for b in world.bodies}
    total_meshes = 0
    total_tris = 0

    def _replace_body_geoms(parent_elem, body: NuxelBody, is_dynamic: bool):
        nonlocal total_meshes, total_tris
        solids = [p for p in body.nuxels if p.sign >= 0]
        cavs = [p for p in body.nuxels if p.sign < 0]
        if not solids:
            return
        # Find existing geom attrs (friction, solref, rgba, priority)
        target_geoms = [
            g for g in list(parent_elem)
            if g.tag == "geom" and g.attrib.get("name", "").startswith(f"{body.id}_")
        ]
        if not target_geoms:
            return
        ref_attrs = dict(target_geoms[0].attrib)
        for g in target_geoms:
            parent_elem.remove(g)

        origin = _net_com_world(body) if is_dynamic else np.zeros(3)
        if decompose_hollow and cavs:
            s0, c0 = solids[0], cavs[0]
            r_out = float(0.5 * (s0.size[0] + s0.size[1]))
            r_in = float(0.5 * (c0.size[0] + c0.size[1]))
            hz = float(s0.size[2])
            bthick = max(0.006, float((c0.pos[2] - c0.size[2]) - (s0.pos[2] - s0.size[2])))
            parts = _build_coacd_hollow_cup_parts(r_out, r_in, hz, bthick, n_parts=16)
            geom_shift = np.asarray(s0.pos, dtype=float) - origin
            for idx, part in enumerate(parts):
                mname = f"m_{body.id}_part{idx}"
                v_str, f_str = _mesh_to_inline_mjcf_attrs(part, np.zeros(3))
                ET.SubElement(asset, "mesh", name=mname, vertex=v_str, face=f_str)
                attrs = {k: v for k, v in ref_attrs.items() if k not in ("type", "size", "pos", "quat")}
                attrs["name"] = f"{body.id}_hull_{idx}"
                attrs["type"] = "mesh"
                attrs["mesh"] = mname
                attrs["pos"] = " ".join(f"{x:.6g}" for x in geom_shift)
                ET.SubElement(parent_elem, "geom", **attrs)
                total_meshes += 1
                total_tris += int(len(part.faces))
        else:
            m_obj = _body_to_watertight_trimesh(body, u_res=u_res, v_res=v_res)
            mname = f"m_{body.id}"
            v_str, f_str = _mesh_to_inline_mjcf_attrs(m_obj, origin)
            ET.SubElement(asset, "mesh", name=mname, vertex=v_str, face=f_str)
            attrs = {k: v for k, v in ref_attrs.items() if k not in ("type", "size", "pos", "quat")}
            attrs["name"] = f"{body.id}_mesh"
            attrs["type"] = "mesh"
            attrs["mesh"] = mname
            attrs["pos"] = "0 0 0"
            ET.SubElement(parent_elem, "geom", **attrs)
            total_meshes += 1
            total_tris += int(len(m_obj.faces))

    # Fixed bodies live directly on worldbody
    for b in world.bodies:
        if b.regime == "fixed":
            _replace_body_geoms(worldbody, b, is_dynamic=False)
    # Dynamic bodies are <body> elements
    for elem in worldbody.findall("body"):
        bid = elem.attrib.get("name")
        if bid in body_map and body_map[bid].regime != "fixed":
            _replace_body_geoms(elem, body_map[bid], is_dynamic=True)

    return ET.tostring(root, encoding="unicode"), {"total_meshes": total_meshes, "total_tris": total_tris}


def _bench_mujoco_xml(xml: str, n_steps: int = 250, n_compile: int = 20, n_rollout: int = 25) -> dict[str, Any]:
    import mujoco

    # Warmup
    for _ in range(3):
        m = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(m)
        for _ in range(20):
            mujoco.mj_step(m, d)

    compile_times = []
    for _ in range(n_compile):
        t0 = time.perf_counter()
        m = mujoco.MjModel.from_xml_string(xml)
        compile_times.append(time.perf_counter() - t0)

    d = mujoco.MjData(m)
    rollout_times = []
    ncon_samples = []
    for _ in range(n_rollout):
        mujoco.mj_resetData(m, d)
        t0 = time.perf_counter()
        for _ in range(n_steps):
            mujoco.mj_step(m, d)
        rollout_times.append(time.perf_counter() - t0)
        ncon_samples.append(int(d.ncon))

    # Record equilibrium positions for physics-consistency check
    mujoco.mj_forward(m, d)
    final_xpos = {
        mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i): d.xpos[i].tolist()
        for i in range(1, m.nbody)
        if mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) is not None
    }

    c_st = _stats(compile_times, 1000.0)
    r_st = _stats(rollout_times, 1000.0)
    sim_duration_s = n_steps * float(m.opt.timestep)
    rtf = sim_duration_s / (r_st["median"] / 1000.0)
    return {
        "ngeom": int(m.ngeom),
        "nmesh": int(m.nmesh),
        "nmeshvert": int(m.nmeshvert),
        "nmeshface": int(m.nmeshface),
        "mean_active_contacts": round(float(np.mean(ncon_samples)), 1),
        "compile_ms": c_st,
        "rollout_250step_ms": r_st,
        "step_us": round((r_st["median"] * 1000.0) / n_steps, 3),
        "real_time_factor": round(rtf, 1),
        "mental_rollouts_per_sec": round(1000.0 / r_st["median"], 1),
        "final_xpos": final_xpos,
    }


def run_track_s3_mujoco(cluttered: NuxelWorld) -> dict[str, Any]:
    results: dict[str, Any] = {}

    # Scene A: Cluttered 6-object tabletop with active contact
    base_xml_6 = compile_to_mujoco_xml(cluttered, timestep=0.002, include_floor=False)
    variants_6 = {
        "nuxel_native_primitives": (base_xml_6, {"total_meshes": 0, "total_tris": 0}),
        "mesh_single_hull_1.5k": _convert_mjcf_to_mesh_variant(cluttered, base_xml_6, u_res=32, v_res=24, decompose_hollow=False),
        "mesh_coacd_hollow_1.5k": _convert_mjcf_to_mesh_variant(cluttered, base_xml_6, u_res=32, v_res=24, decompose_hollow=True),
        "mesh_coacd_dense_6.1k": _convert_mjcf_to_mesh_variant(cluttered, base_xml_6, u_res=64, v_res=48, decompose_hollow=True),
    }
    scene_a: dict[str, Any] = {}
    ref_xpos = None
    for vname, (xml_s, meta) in variants_6.items():
        res = _bench_mujoco_xml(xml_s, n_steps=250, n_compile=20, n_rollout=30)
        res["xml_bytes"] = len(xml_s.encode("utf-8"))
        res["meta"] = meta
        if ref_xpos is None:
            ref_xpos = res["final_xpos"]
            res["max_final_pos_diff_vs_nuxel_mm"] = 0.0
        else:
            diffs = [
                1000.0 * float(np.linalg.norm(np.asarray(res["final_xpos"][k]) - np.asarray(ref_xpos[k])))
                for k in ref_xpos
                if k in res["final_xpos"]
            ]
            res["max_final_pos_diff_vs_nuxel_mm"] = round(max(diffs) if diffs else 0.0, 3)
        del res["final_xpos"]
        scene_a[vname] = res
    results["cluttered_6obj_mujoco"] = scene_a

    # Scene B: Full 7-DoF Panda-style robot + fragile ceramic cup + heavy steel weight (Mental-Rollout Kernel)
    stack_world, _ = sample_embodied_scene("anti_collapse_stack", seed=0)
    franka_base_xml = compile_world_with_franka(stack_world, timestep=0.002)
    variants_franka = {
        "nuxel_native_primitives": (franka_base_xml, {"total_meshes": 0, "total_tris": 0}),
        "mesh_single_hull_1.5k": _convert_mjcf_to_mesh_variant(stack_world, franka_base_xml, u_res=32, v_res=24, decompose_hollow=False),
        "mesh_coacd_hollow_1.5k": _convert_mjcf_to_mesh_variant(stack_world, franka_base_xml, u_res=32, v_res=24, decompose_hollow=True),
        "mesh_coacd_dense_6.1k": _convert_mjcf_to_mesh_variant(stack_world, franka_base_xml, u_res=64, v_res=48, decompose_hollow=True),
    }
    scene_b: dict[str, Any] = {}
    ref_xpos_b = None
    for vname, (xml_s, meta) in variants_franka.items():
        res = _bench_mujoco_xml(xml_s, n_steps=250, n_compile=15, n_rollout=25)
        res["xml_bytes"] = len(xml_s.encode("utf-8"))
        res["meta"] = meta
        if ref_xpos_b is None:
            ref_xpos_b = res["final_xpos"]
            res["max_final_pos_diff_vs_nuxel_mm"] = 0.0
        else:
            diffs = [
                1000.0 * float(np.linalg.norm(np.asarray(res["final_xpos"][k]) - np.asarray(ref_xpos_b[k])))
                for k in ("fragile_cup", "target_block")
                if k in res["final_xpos"] and k in ref_xpos_b
            ]
            res["max_final_pos_diff_vs_nuxel_mm"] = round(max(diffs) if diffs else 0.0, 3)
        del res["final_xpos"]
        scene_b[vname] = res
    results["franka_7dof_mental_rollout"] = scene_b
    return results


# ---------------------------------------------------------------------------
# Track S4: End-to-End Nuxel Closed-Loop CPU Budget (Component-by-Component)
# ---------------------------------------------------------------------------
def run_track_s4_pipeline(world: NuxelWorld) -> dict[str, Any]:
    import mujoco

    tok_str = format_world(world, codec="full_decimal_anchored", canonicalize=True)

    # 1. Parse + Canonicalize
    for _ in range(5):
        _ = canonicalize_world(parse(tok_str))
    t_parse = []
    for _ in range(50):
        t0 = time.perf_counter()
        w_p = canonicalize_world(parse(tok_str))
        t_parse.append(time.perf_counter() - t0)

    # 2. Compile to MuJoCo XML + MjModel
    t_compile = []
    for _ in range(30):
        t0 = time.perf_counter()
        xml = compile_to_mujoco_xml(w_p, timestep=0.002)
        m = mujoco.MjModel.from_xml_string(xml)
        t_compile.append(time.perf_counter() - t0)

    # 3. 4-Candidate MPC Mental Rollout WITH scoring & argmin selection (4 x 250 steps = 1,000 steps)
    d = mujoco.MjData(m)
    fragile_body = next((b for b in w_p.bodies if b.regime == "elastoplastic"), w_p.bodies[1])
    cup_yf = float(fragile_body.nuxels[0].belief.yield_force_n.mean)
    t_mpc = []
    for _ in range(25):
        t0 = time.perf_counter()
        best_f, best_cost = None, float("inf")
        for f_cand in (2.0, 4.0, 6.0, 8.0):
            mujoco.mj_resetData(m, d)
            d.xfrc_applied[2, 0] = f_cand
            for _ in range(250):
                mujoco.mj_step(m, d)
            disp_x = float(d.xpos[2, 0])
            crush_pen = 100.0 if f_cand > cup_yf else 0.0
            cost = abs(disp_x - 0.05) + crush_pen
            if cost < best_cost:
                best_cost, best_f = cost, f_cand
        t_mpc.append(time.perf_counter() - t0)

    # 4. Bayesian Calibration + CBF Safe Probe Decision (perturbed observation)
    import copy
    cal = HierarchicalBayesianCalibrator()
    prober = SafeActiveProber()
    target_bid = w_p.bodies[1].id
    target_pid = w_p.bodies[1].nuxels[0].pid
    probe_act = {"probe_type": "micro_push", "force_n": 2.4}
    obs_clean, _ = cal.predict_probe_observation(w_p, target_bid, target_pid, probe_act)
    obs_noisy = obs_clean * np.array([1.03, 0.98])
    t_bayes = []
    for _ in range(50):
        w_tmp = copy.deepcopy(w_p)
        t0 = time.perf_counter()
        _ = prober.select_safe_probe(w_tmp, target_bid, target_pid)
        _ = cal.update(w_tmp, target_bid, target_pid, probe_act, obs_noisy)
        t_bayes.append(time.perf_counter() - t0)

    # 4b. Direct end-to-end measured cold-compile loop (single perf_counter bracket, NOT sum of medians!)
    t_e2e = []
    for _ in range(20):
        t0 = time.perf_counter()
        w_e = canonicalize_world(parse(tok_str))
        xml_e = compile_to_mujoco_xml(w_e, timestep=0.002)
        m_e = mujoco.MjModel.from_xml_string(xml_e)
        d_e = mujoco.MjData(m_e)
        best_cost = float("inf")
        for f_cand in (2.0, 4.0, 6.0, 8.0):
            mujoco.mj_resetData(m_e, d_e)
            d_e.xfrc_applied[2, 0] = f_cand
            for _ in range(250):
                mujoco.mj_step(m_e, d_e)
            cost = abs(float(d_e.xpos[2, 0]) - 0.05) + (100.0 if f_cand > cup_yf else 0.0)
            if cost < best_cost:
                best_cost = cost
        _ = prober.select_safe_probe(w_e, target_bid, target_pid)
        _ = cal.update(w_e, target_bid, target_pid, probe_act, obs_noisy)
        t_e2e.append(time.perf_counter() - t0)

    # 5. Bidirectional URDF & GLB Export
    t_urdf = []
    for _ in range(30):
        t0 = time.perf_counter()
        _ = compile_to_urdf(w_p)
        t_urdf.append(time.perf_counter() - t0)

    t_glb = []
    with tempfile.TemporaryDirectory() as td:
        out_glb = Path(td) / "world.glb"
        for _ in range(15):
            t0 = time.perf_counter()
            export_to_mesh(w_p, out_glb)
            t_glb.append(time.perf_counter() - t0)

    st_parse = _stats(t_parse, 1000.0)
    st_compile = _stats(t_compile, 1000.0)
    st_mpc = _stats(t_mpc, 1000.0)
    st_bayes = _stats(t_bayes, 1000.0)
    st_urdf = _stats(t_urdf, 1000.0)
    st_glb = _stats(t_glb, 1000.0)
    st_e2e = _stats(t_e2e, 1000.0)

    sum_medians_ms = st_parse["median"] + st_compile["median"] + st_mpc["median"] + st_bayes["median"]
    return {
        "parse_and_canonicalize_ms": st_parse,
        "mujoco_compile_ms": st_compile,
        "mpc_4cand_mental_rollout_ms": st_mpc,
        "bayesian_and_cbf_ms": st_bayes,
        "urdf_export_ms": st_urdf,
        "glb_export_ms": st_glb,
        "e2e_measured_loop_ms": st_e2e,
        "sum_of_stage_medians_ms": round(sum_medians_ms, 3),
        "total_physics_brain_loop_ms": round(st_e2e["median"], 3),
        "closed_loop_physics_brain_hz": round(1000.0 / st_e2e["median"], 1),
    }


# ---------------------------------------------------------------------------
# Publication-Grade 4-Panel Speed & Footprint Chart (fig22)
# ---------------------------------------------------------------------------
def plot_fig22(data: dict[str, Any], out_paths: list[Path]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.8), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")

    c_nuxel = "#0F766E"     # deep teal
    c_nuxel2 = "#14B8A6"    # bright teal
    c_blue = "#2563EB"
    c_amber = "#D97706"
    c_slate = "#64748B"
    c_red = "#DC2626"

    # Panel A: Footprint (Bytes/World, log10 scale) + BPE annotation
    ax = axes[0, 0]
    s1 = data["track_s1_footprint"]["summary"]
    items_a = [
        ("Nuxel\n(full_decimal)", s1["nuxel_full_decimal"]["mean_bytes"], c_nuxel, f"{s1['nuxel_full_decimal']['mean_bpe_tokens']:.0f} BPE"),
        ("CompactJSON", s1["compact_json"]["mean_bytes"], c_blue, f"{s1['compact_json']['mean_bpe_tokens']:.0f} BPE"),
        ("URDF XML", s1["urdf_xml"]["mean_bytes"], c_amber, f"{s1['urdf_xml']['mean_bpe_tokens']:.0f} BPE"),
        ("Mesh GLB\n(1.5k tris/obj)", s1["mesh_glb_1.5k_per_body"]["mean_bytes"], c_slate, "No Physics"),
        ("PointCloud\n(4k pts/obj)", s1["pointcloud_4k_xyz_nrm"]["mean_bytes"], "#7C3AED", "No Physics"),
        ("3DGS (SH0)\n(4k splats/obj)", s1["3dgs_4k_sh0_minimal"]["mean_bytes"], c_red, "No Physics"),
    ]
    labels_a = [x[0] for x in items_a]
    vals_a = [x[1] / 1024.0 for x in items_a]  # KB
    cols_a = [x[2] for x in items_a]
    y_pos = np.arange(len(labels_a))
    bars = ax.barh(y_pos, vals_a, color=cols_a, height=0.62, edgecolor="#1E293B", linewidth=0.6)
    ax.set_xscale("log")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels_a, fontsize=9.5, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlabel("Mean World Payload Size (KiB, log scale)", fontsize=10, fontweight="bold")
    ax.set_title("(A) Memory & Qwen3-VL BPE Footprint (4-Scene Mean)", fontsize=11, fontweight="bold", pad=10)
    ax.set_xlim(0.35, max(vals_a) * 180.0)
    base_kb = vals_a[0]
    for bar, (_, raw_b, _, tag) in zip(bars, items_a):
        kb = raw_b / 1024.0
        ratio = kb / base_kb
        txt = f" {kb:,.1f} KiB ({tag})" if ratio < 1.05 else f" {kb:,.1f} KiB · {ratio:,.0f}x ({tag})" if ratio >= 10 else f" {kb:,.1f} KiB · {ratio:.1f}x ({tag})"
        ax.text(kb * 1.12, bar.get_y() + bar.get_height() / 2, txt, va="center", ha="left", fontsize=8.5, fontweight="bold", color="#0F172A")

    # Panel B: Hollow-Cup Contact SDF + Normal Query Latency (ms / 4,096 queries, log scale)
    ax = axes[0, 1]
    s2 = data["track_s2_sdf"]["hollow_cup"]
    n_t1 = s2["mesh_bvh_1.5k_tris"]["n_tris"]
    n_t2 = s2["mesh_bvh_6.1k_tris"]["n_tris"]
    items_b = [
        ("Nuxel Analytic\nCSG SDF", s2["nuxel_analytic_sdf"]["query_ms"]["median"], c_nuxel, s2["nuxel_analytic_sdf"]["cavity_acc_pct"]),
        ("PointCloud 4k\ncKDTree", s2["pointcloud_4k_ckdtree"]["query_ms"]["median"], "#7C3AED", s2["pointcloud_4k_ckdtree"]["cavity_acc_pct"]),
        ("Nuxel 8-Iter\nKKT Euclid", s2["nuxel_kkt_euclid"]["query_ms"]["median"], c_nuxel2, s2["nuxel_kkt_euclid"]["cavity_acc_pct"]),
        ("3DGS Proxy\n1.2k Density", s2["3dgs_1200_density_k16"]["query_ms"]["median"], c_red, s2["3dgs_1200_density_k16"]["cavity_acc_pct"]),
        (f"Trimesh BVH\n({n_t1:,} tris)", s2["mesh_bvh_1.5k_tris"]["query_ms"]["median"], c_amber, s2["mesh_bvh_1.5k_tris"]["cavity_acc_pct"]),
        (f"Trimesh BVH\n({n_t2:,} tris)", s2["mesh_bvh_6.1k_tris"]["query_ms"]["median"], c_slate, s2["mesh_bvh_6.1k_tris"]["cavity_acc_pct"]),
    ]
    labels_b = [x[0] for x in items_b]
    vals_b = [x[1] for x in items_b]
    cols_b = [x[2] for x in items_b]
    yb = np.arange(len(labels_b))
    bars_b = ax.barh(yb, vals_b, color=cols_b, height=0.62, edgecolor="#1E293B", linewidth=0.6)
    ax.set_xscale("log")
    ax.set_yticks(yb)
    ax.set_yticklabels(labels_b, fontsize=9.5, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlabel("Median Query Latency for 4,096 Points (ms, log scale — lower is faster)", fontsize=9.5, fontweight="bold")
    ax.set_title("(B) Hollow-Cup Contact SDF + Normal Latency (CPU)", fontsize=11, fontweight="bold", pad=10)
    ax.set_xlim(min(vals_b) * 0.45, max(vals_b) * 420.0)
    base_q = vals_b[0]
    for bar, (_, ms_v, _, cav_acc) in zip(bars_b, items_b):
        ratio = ms_v / base_q
        acc_s = f"Cavity {cav_acc:.0f}%" if cav_acc is not None else ""
        r_s = "1.0x" if ratio < 1.05 else f"{ratio:,.0f}x slower" if ratio >= 10 else f"{ratio:.1f}x slower"
        ax.text(ms_v * 1.15, bar.get_y() + bar.get_height() / 2, f" {ms_v:.2f} ms ({r_s} · {acc_s})", va="center", ha="left", fontsize=8.4, fontweight="bold", color="#0F172A")

    # Panel C: Real Linux MuJoCo 4.1.0 Compile & 250-Step Mental Rollout (Cluttered 6-Obj + 7-DoF Franka)
    ax = axes[1, 0]
    s3_6 = data["track_s3_mujoco"]["cluttered_6obj_mujoco"]
    s3_f = data["track_s3_mujoco"]["franka_7dof_mental_rollout"]
    cats_c = ["Nuxel\nNative", "Mesh Hull\n(Med)", "17-Part Hollow\n(Med)", "17-Part Hollow\n(Dense)"]
    keys_c = ["nuxel_native_primitives", "mesh_single_hull_1.5k", "mesh_coacd_hollow_1.5k", "mesh_coacd_dense_6.1k"]
    compile_6 = [s3_6[k]["compile_ms"]["median"] for k in keys_c]
    rollout_f = [s3_f[k]["rollout_250step_ms"]["median"] for k in keys_c]
    compile_f = [s3_f[k]["compile_ms"]["median"] for k in keys_c]
    x_c = np.arange(len(cats_c))
    w = 0.27
    b1 = ax.bar(x_c - w, compile_6, width=w, color=c_nuxel, edgecolor="#1E293B", linewidth=0.6, label="6-Obj Compile (ms)")
    b2 = ax.bar(x_c, compile_f, width=w, color=c_blue, edgecolor="#1E293B", linewidth=0.6, label="7-DoF Compile (ms)")
    b3 = ax.bar(x_c + w, rollout_f, width=w, color=c_amber, edgecolor="#1E293B", linewidth=0.6, label="7-DoF 0.5s Rollout (ms)")
    ax.set_yscale("log")
    ax.set_xticks(x_c)
    ax.set_xticklabels(cats_c, fontsize=9.2, fontweight="bold")
    ax.set_ylabel("Median Latency (ms, log scale)", fontsize=10, fontweight="bold")
    ax.set_title("(C) MuJoCo 4.1.0 Online Compile & Mental-Rollout Latency", fontsize=11, fontweight="bold", pad=10)
    ymax_c = max(max(compile_6), max(compile_f), max(rollout_f))
    ax.set_ylim(0.5, ymax_c * 4.5)
    ax.legend(loc="upper left", fontsize=8.5, frameon=True, facecolor="#F8FAFC")
    for bars_g in (b1, b2, b3):
        for bar in bars_g:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h * 1.14, f"{h:.1f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#0F172A")

    # Panel D: Single-CPU Nuxel Closed-Loop Physics Brain Budget (ms)
    ax = axes[1, 1]
    s4 = data["track_s4_pipeline"]
    stages = [
        ("Parse + Canonicalize\n(Nuxel Tokens)", s4["parse_and_canonicalize_ms"]["median"], c_nuxel),
        ("Online MuJoCo\nXML + Model Compile", s4["mujoco_compile_ms"]["median"], c_nuxel2),
        ("4-Candidate MPC\nMental Rollout (1k steps)", s4["mpc_4cand_mental_rollout_ms"]["median"], c_blue),
        ("Bayesian Calib +\nCBF Safe Probe", s4["bayesian_and_cbf_ms"]["median"], "#7C3AED"),
        ("URDF Export\n(Optional Bridge)", s4["urdf_export_ms"]["median"], c_amber),
        ("GLB Mesh Export\n(Optional Bridge)", s4["glb_export_ms"]["median"], c_slate),
    ]
    yd = np.arange(len(stages))
    vals_d = [x[1] for x in stages]
    bars_d = ax.barh(yd, vals_d, color=[x[2] for x in stages], height=0.60, edgecolor="#1E293B", linewidth=0.6)
    ax.set_yticks(yd)
    ax.set_yticklabels([x[0] for x in stages], fontsize=9.2, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlabel("Single-Core CPU Median Latency (ms)", fontsize=10, fontweight="bold")
    total_ms = s4["total_physics_brain_loop_ms"]
    hz = s4["closed_loop_physics_brain_hz"]
    ax.set_title(f"(D) E2E Cold-Compile Loop = {total_ms:.1f} ms ({hz:.1f} Hz, 1 Thread)", fontsize=11, fontweight="bold", pad=10)
    ax.set_xlim(0, max(vals_d) * 1.38)
    for bar, (_, ms_v, _) in zip(bars_d, stages):
        ax.text(ms_v + max(vals_d) * 0.02, bar.get_y() + bar.get_height() / 2, f"{ms_v:.2f} ms", va="center", ha="left", fontsize=8.8, fontweight="bold", color="#0F172A")

    fig.suptitle(
        "Nuxel v1.0 Bench-Speed: Footprint Compression, Contact SDF Speed & MuJoCo 4.1.0 Closed-Loop Throughput (CPU-Only)",
        fontsize=13,
        fontweight="bold",
        y=0.985,
        color="#0F172A",
    )
    plt.tight_layout(rect=[0, 0.01, 1, 0.955])
    for p in out_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=300)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Nuxel v1.0 Bench-Speed (Zero-GPU CPU + MuJoCo 4.1.0)")
    ap.add_argument("--out-dir", type=Path, default=Path("results_v10_release/speed"))
    ap.add_argument("--docs-assets", type=Path, default=Path("docs/assets"))
    args = ap.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    import mujoco
    import trimesh

    t_start = time.perf_counter()
    tok, tok_name = _load_qwen_tokenizer()
    cluttered = _make_cluttered_6obj_world()
    worlds = {
        "W1_stack": demo_world("stack"),
        "W2_hollow_cup": demo_world("hollow_cup"),
        "W3_drawer": demo_world("drawer"),
        "W4_cluttered_6obj": cluttered,
    }

    print(f"[Bench-Speed] Runtime: Python {platform.python_version()} | MuJoCo {mujoco.__version__} | Trimesh {trimesh.__version__} | Tokenizer: {tok_name}")
    s1 = run_track_s1_footprint(worlds, tok)
    print("[Bench-Speed] Track S1 (Footprint & BPE) done.")
    s2 = run_track_s2_sdf(worlds)
    print("[Bench-Speed] Track S2 (SDF + Normal Query) done.")
    s3 = run_track_s3_mujoco(cluttered)
    print("[Bench-Speed] Track S3 (MuJoCo 4.1.0 Compile & Rollout) done.")
    s4 = run_track_s4_pipeline(cluttered)
    print("[Bench-Speed] Track S4 (End-to-End CPU Physics Brain Budget) done.")

    payload = {
        "runtime": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "mujoco": mujoco.__version__,
            "trimesh": trimesh.__version__,
            "tokenizer": tok_name,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        },
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "track_s1_footprint": s1,
        "track_s2_sdf": s2,
        "track_s3_mujoco": s3,
        "track_s4_pipeline": s4,
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.out_dir / "bench_speed_results.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    fig_paths = [
        args.out_dir / "fig22_nuxel_v10_speed_footprint.png",
        args.docs_assets / "fig22_nuxel_v10_speed_footprint.png",
    ]
    plot_fig22(payload, fig_paths)

    print(f"\n=== BENCH-SPEED SUMMARY ({payload['elapsed_s']}s) ===")
    for k, v in s1["summary"].items():
        print(f"  S1 {k:24s}: {v['mean_bytes']:10.1f} B ({v['bytes_ratio_vs_nuxel']:6.1f}x) | BPE={v['mean_bpe_tokens']} ({v['bpe_ratio_vs_nuxel']}x)")
    print("  --- S2 Hollow Cup (4,096 queries) ---")
    for k, v in s2["hollow_cup"].items():
        if isinstance(v, dict) and "query_ms" in v:
            print(f"  S2 {k:24s}: {v['query_ms']['median']:8.3f} ms (build {v['build_ms']:6.2f} ms) | IO={v['io_acc_pct']}% Cav={v['cavity_acc_pct']}%")
    print("  --- S3 MuJoCo 4.1.0 (6-obj & 7-DoF Franka) ---")
    for sc in ("cluttered_6obj_mujoco", "franka_7dof_mental_rollout"):
        print(f"  [{sc}]")
        for k, v in s3[sc].items():
            print(f"    {k:24s}: compile={v['compile_ms']['median']:7.2f} ms | 250-step={v['rollout_250step_ms']['median']:6.2f} ms | RTF={v['real_time_factor']:6.1f}x | dFinalPos={v['max_final_pos_diff_vs_nuxel_mm']} mm")
    print(f"  --- S4 E2E Measured Loop: {s4['total_physics_brain_loop_ms']} ms ({s4['closed_loop_physics_brain_hz']} Hz, sum-of-medians={s4['sum_of_stage_medians_ms']} ms) ---")
    print(f"Saved: {out_json} and {fig_paths[1]}")


if __name__ == "__main__":
    main()
