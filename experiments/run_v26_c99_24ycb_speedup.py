"""Controlled matched-budget 24-YCB C99+OpenMP Multi-Part Real2Nuxel speedup benchmark vs live frozen v2.5.

Runs BOTH frozen `fit_real_pointcloud_to_nuxel_multipart` (v2.5) AND `fit_real_pointcloud_to_nuxel_multipart_fast`
(v2.6, in both single-worker `n_workers=1` and multi-worker `n_workers=4` modes) LIVE sequentially in the same
process with matched `OMP_NUM_THREADS=1` (for 1w vs 1w) and identical timing boundaries inclusive of
`serialize_nuxel_v25_wire(res.body)`.

Historical frozen v2.5 JSON numbers (`Mesh_CoACD` and original 22-worker v2.5 run) are stored separately as
reference context and NEVER mixed into live matched speedup ratios.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import struct
import sys
import time
from typing import Any

# Lock BLAS/OpenMP threads to 1 before NumPy/native init for strict matched 1w-vs-1w CPU accounting
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments._provenance import collect_provenance
from nuxel.fast_fit import fit_real_pointcloud_to_nuxel_fast
from nuxel.multipart_bench import MULTIPART_11_OBJS, SIMPLE_13_OBJS, serialize_nuxel_v25_wire
from nuxel.multipart_fast import (
    eval_body_sdf_c99,
    fit_real_pointcloud_to_nuxel_multipart_fast,
    get_scene_native_lib,
)
from nuxel.multipart_fit import (
    eval_body_sdf_v25,
    fit_real_pointcloud_to_nuxel_multipart,
    sample_body_surface_v25,
)
from nuxel.physai_bench import HOLLOW_YCB_OBJS
from nuxel.primitives import NuxelBody
from nuxel.real_fit import RealFitConfig, chamfer_distance_and_fscore, simulate_rgbd_scan_from_mesh

YCB_ROOT = Path("/media/hznu-303/sde/xfy/physbelief_franka/assets/ycb_habitat/meshes")
OUT_PATH = ROOT / "results_v26_scene_3dgs" / "v26_c99_24ycb_speedup.json"
V25_PATH = ROOT / "results_v25_multipart" / "v25_multipart_showdown_results.json"

V26_SOURCE_FILES = [
    "nuxel/_native/nuxel_scene_fast.c",
    "nuxel/multipart_fast.py",
    "nuxel/scene_fit.py",
    "nuxel/gs_bridge.py",
    "experiments/run_v26_c99_24ycb_speedup.py",
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _body_geom_sha256(body: NuxelBody) -> str:
    h = hashlib.sha256()
    h.update(struct.pack("<dI", float(body.smooth_min_k), len(body.nuxels)))
    for p in body.nuxels:
        pid_b = str(p.pid).encode("utf-8")
        par_b = ("" if p.parent_pid is None else str(p.parent_pid)).encode("utf-8")
        h.update(struct.pack("<I", len(pid_b)))
        h.update(pid_b)
        h.update(struct.pack("<bbI", int(p.sign), int(p.level), len(par_b)))
        h.update(par_b)
        h.update(struct.pack(
            "<17d",
            float(p.pos[0]), float(p.pos[1]), float(p.pos[2]),
            float(p.quat[0]), float(p.quat[1]), float(p.quat[2]), float(p.quat[3]),
            float(p.size[0]), float(p.size[1]), float(p.size[2]),
            float(p.eps[0]), float(p.eps[1]),
            float(p.taper[0]), float(p.taper[1]),
            float(p.bend[0]), float(p.bend[1]),
            float(p.shell),
        ))
    return h.hexdigest()


def _load_ycb_mesh_aligned(obj_name: str) -> trimesh.Trimesh:
    glb = YCB_ROOT / obj_name / "google_16k" / "textured.glb"
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        mesh = trimesh.load(str(glb), force="mesh")
    v = np.asarray(mesh.vertices, dtype=np.float64)
    z_min, z_max = float(v[:, 2].min()), float(v[:, 2].max())
    if obj_name in HOLLOW_YCB_OBJS:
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
    mesh.apply_translation([-cx, -cy, -z_min])
    return mesh


def main() -> None:
    # Warm up native library cleanly before timed loop
    lib = get_scene_native_lib()
    assert lib is not None, "libnuxel_scene_fast native library failed to load"

    v25 = json.loads(V25_PATH.read_text())
    ma_list = v25["suite_ma"]["objects"] if isinstance(v25.get("suite_ma"), dict) else v25["suite_ma"]
    v25_rows = {r["obj"]: r for r in ma_list}

    all_objs = [(o, "simple_13") for o in SIMPLE_13_OBJS] + [(o, "multipart_11") for o in MULTIPART_11_OBJS]
    rows: list[dict[str, Any]] = []
    max_sdf_diff = 0.0
    simple_bit_identical = 0

    print("Running matched-budget live sequential 24-YCB benchmark (v2.5 live 1w vs v2.6 live 1w & 4w, inclusive of wire serialization)...", flush=True)
    for idx, (obj_name, grp) in enumerate(all_objs):
        mesh = _load_ycb_mesh_aligned(obj_name)
        gt_pts, _ = trimesh.sample.sample_surface(mesh, 2000, seed=100 + idx)
        gt_pts = np.asarray(gt_pts, dtype=np.float64)
        pts_scan, cams_scan = simulate_rgbd_scan_from_mesh(mesh, seed=2026 + idx)
        cfg = RealFitConfig(mode="adaptive", seed=idx)

        # 1. LIVE frozen v2.5 (single-worker sequential, inclusive of wire serialization)
        t0 = time.perf_counter()
        res_v25_live = fit_real_pointcloud_to_nuxel_multipart(
            pts_scan, camera_origins=cams_scan, table_z=0.0, body_id=obj_name, config=cfg
        )
        wire_v25 = serialize_nuxel_v25_wire(res_v25_live.body)
        v25_live_1w_ms = (time.perf_counter() - t0) * 1000.0

        # 2. LIVE v2.6 Fast single-worker (matched 1-thread CPU budget, inclusive of wire serialization)
        t1 = time.perf_counter()
        res_1w = fit_real_pointcloud_to_nuxel_multipart_fast(
            pts_scan, camera_origins=cams_scan, table_z=0.0, body_id=obj_name, config=cfg, n_workers=1
        )
        wire_1w = serialize_nuxel_v25_wire(res_1w.body)
        v26_1w_ms = (time.perf_counter() - t1) * 1000.0

        # 3. LIVE v2.6 Fast 4-worker candidate-parallel (inclusive of wire serialization)
        t2 = time.perf_counter()
        res_4w = fit_real_pointcloud_to_nuxel_multipart_fast(
            pts_scan, camera_origins=cams_scan, table_z=0.0, body_id=obj_name, config=cfg, n_workers=4
        )
        wire_4w = serialize_nuxel_v25_wire(res_4w.body)
        v26_4w_ms = (time.perf_counter() - t2) * 1000.0

        # Exact IEEE-754 parity check against frozen Real2Nuxel_Fast on simple_13
        bit_id = None
        if grp == "simple_13":
            r_single = fit_real_pointcloud_to_nuxel_fast(
                pts_scan, camera_origins=cams_scan, table_z=0.0, body_id=obj_name, config=cfg
            )
            bit_id = (
                _body_geom_sha256(res_1w.body) == _body_geom_sha256(r_single.body)
                and _body_geom_sha256(res_4w.body) == _body_geom_sha256(r_single.body)
            )
            if bit_id:
                simple_bit_identical += 1

        # Exact C99 vs Python SDF parity check on fitted v2.6 body
        rng = np.random.default_rng(3000 + idx)
        probes = rng.uniform(-0.18, 0.18, size=(512, 3))
        probes[:, 2] = rng.uniform(-0.02, 0.25, size=512)
        d_py = eval_body_sdf_v25(res_1w.body, probes)
        d_c = eval_body_sdf_c99(res_1w.body, probes)
        max_sdf_diff = max(max_sdf_diff, float(np.max(np.abs(d_py - d_c))))

        surf_v25 = sample_body_surface_v25(res_v25_live.body, n_points=2000, seed=idx)
        cd_v25 = chamfer_distance_and_fscore(surf_v25, gt_pts, (0.005, 0.010))

        surf_v26 = sample_body_surface_v25(res_1w.body, n_points=2000, seed=idx)
        cd_v26 = chamfer_distance_and_fscore(surf_v26, gt_pts, (0.005, 0.010))
        v25_r = v25_rows[obj_name]

        rows.append({
            "obj": obj_name,
            "subset": grp,
            "v25_live_1w_ms": float(v25_live_1w_ms),
            "v25_live_cd_mm": float(cd_v25["chamfer_mm"]),
            "v25_live_wire_utf8": int(wire_v25["wire_utf8_bytes"]),
            "v26_1w_ms": float(v26_1w_ms),
            "v26_4w_ms": float(v26_4w_ms),
            "v26_c99_ms": float(v26_1w_ms),  # primary matched single-worker timing
            "v26_c99_cd_mm": float(cd_v26["chamfer_mm"]),
            "v26_c99_f5": float(cd_v26["fscore_5mm"]),
            "v26_c99_f10": float(cd_v26["fscore_10mm"]),
            "v26_wire_utf8": int(wire_1w["wire_utf8_bytes"]),
            "v26_1w_vs_4w_geom_identical": bool(_body_geom_sha256(res_1w.body) == _body_geom_sha256(res_4w.body)),
            "used_multipart": bool(sum(1 for p in res_1w.body.nuxels if p.sign > 0) > 1),
            "simple_bit_identical": bit_id,
            "n_primitives": len(res_1w.body.nuxels),
            # Historical frozen v2.5 JSON reference (22-worker benchmark run; NOT used for live speedup ratios!)
            "hist_v25_json_ms": float(v25_r["methods"]["Real2Nuxel_MultiPart"]["fit_ms"]),
            "hist_v25_json_cd_mm": float(v25_r["methods"]["Real2Nuxel_MultiPart"]["chamfer_mm"]),
            "hist_coacd_json_ms": float(v25_r["methods"]["Mesh_CoACD"]["fit_ms"]),
            "hist_coacd_json_cd_mm": float(v25_r["methods"]["Mesh_CoACD"]["chamfer_mm"]),
        })
        print(
            f"  [{idx+1:02d}/24] {obj_name:<22} ({grp:<12}) | v2.5 live 1w={v25_live_1w_ms:7.1f}ms | "
            f"v2.6 1w={v26_1w_ms:6.1f}ms ({v25_live_1w_ms/max(v26_1w_ms,1e-6):5.2f}x) | "
            f"v2.6 4w={v26_4w_ms:6.1f}ms ({v25_live_1w_ms/max(v26_4w_ms,1e-6):5.2f}x) | "
            f"cd={cd_v26['chamfer_mm']:.2f}mm (v2.5={cd_v25['chamfer_mm']:.2f}mm)",
            flush=True,
        )

    def _agg(sub_rows: list[dict[str, Any]]) -> dict[str, float]:
        m_v25 = float(np.mean([r["v25_live_1w_ms"] for r in sub_rows]))
        m_1w = float(np.mean([r["v26_1w_ms"] for r in sub_rows]))
        m_4w = float(np.mean([r["v26_4w_ms"] for r in sub_rows]))
        m_coa = float(np.mean([r["hist_coacd_json_ms"] for r in sub_rows]))
        return {
            "n": len(sub_rows),
            "v25_live_1w_ms": m_v25,
            "v25_live_cd_mm": float(np.mean([r["v25_live_cd_mm"] for r in sub_rows])),
            "v26_1w_ms": m_1w,
            "v26_4w_ms": m_4w,
            "v26_c99_cd_mm": float(np.mean([r["v26_c99_cd_mm"] for r in sub_rows])),
            "v26_c99_f5": float(np.mean([r["v26_c99_f5"] for r in sub_rows])),
            "v26_c99_f10": float(np.mean([r["v26_c99_f10"] for r in sub_rows])),
            "speedup_1w_vs_v25_live_1w": float(m_v25 / max(m_1w, 1e-6)),
            "speedup_4w_vs_v25_live_1w": float(m_v25 / max(m_4w, 1e-6)),
            "hist_v25_json_ms": float(np.mean([r["hist_v25_json_ms"] for r in sub_rows])),
            "hist_coacd_json_ms": m_coa,
            "hist_coacd_json_cd_mm": float(np.mean([r["hist_coacd_json_cd_mm"] for r in sub_rows])),
        }

    payload = {
        "provenance": collect_provenance(ROOT, script_path=Path(__file__)),
        "v26_source_sha256": {rel: _sha256_file(ROOT / rel) for rel in V26_SOURCE_FILES},
        "timing_protocol": {
            "mode": "same_process_sequential_live_matched",
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS", ""),
            "native_openmp_enabled": bool(lib.nuxel_scene_has_openmp()),
            "includes_wire_serialization": True,
            "algorithm_changes_vs_v25": (
                "v2.5 already uses C99 LM single-part fits with Python MDL scoring & per-candidate cavity upgrade; "
                "v2.6 accelerates multi-part decomposition via C99 MDL scorer (target 384 surface samples), "
                "top-2 cavity upgrade, 12-round converged C99 table-lift, and optional 4-worker candidate evaluation, "
                "while preserving bit-identical zero-false-split fast-path parity on simple_13."
            ),
        },
        "max_sdf_diff_m": float(max_sdf_diff),
        "simple_13_bit_identical": f"{simple_bit_identical}/{len(SIMPLE_13_OBJS)}",
        "subsets": {
            "simple_13": _agg([r for r in rows if r["subset"] == "simple_13"]),
            "multipart_11": _agg([r for r in rows if r["subset"] == "multipart_11"]),
            "all_24": _agg(rows),
        },
        "objects": rows,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload["subsets"], indent=2))
    print(f"max_sdf_diff_m={max_sdf_diff:.3e} | simple_13_bit_identical={simple_bit_identical}/{len(SIMPLE_13_OBJS)}")


if __name__ == "__main__":
    main()
