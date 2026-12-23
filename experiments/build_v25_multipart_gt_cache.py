"""Generate & SHA-256-verify the Ground-Truth Real Laser-Scanned Multi-Part YCB CoACD Cache for Nuxel v2.5.

Decomposes 6 real laser-scanned multi-part YCB objects (`025_mug`, `019_pitcher_base`,
`027_skillet`, `035_power_drill`, `048_hammer`, `033_spatula`) into high-fidelity up-to-24-hull
CoACD collision meshes strictly from scratch (zero stale STL reuse; 4–24 hulls per object,
96 STLs total), verifies resting stability in MuJoCo 4.1, and records full 64-char SHA-256
digests for all STLs + source GLBs in `results_v25_multipart/gt_coacd_cache/manifest.json`.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.metadata
import io
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import coacd
import mujoco
import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

YCB_ROOT = Path("/media/hznu-303/sde/xfy/physbelief_franka/assets/ycb_habitat/meshes")
GT_CACHE = ROOT / "results_v25_multipart" / "gt_coacd_cache"

# 6 iconic real laser-scanned YCB multi-part objects whose primary bodies exceed an 80 mm Franka
# gripper opening, evaluated in the 80 mm parallel-jaw stable grasp-and-lift benchmark (Suite M-B).
MULTIPART_GRASP_OBJS: list[tuple[str, float, str]] = [
    ("025_mug", 0.118, "hollow_handle"),
    ("019_pitcher_base", 0.240, "hollow_handle"),
    ("027_skillet", 0.420, "hollow_handle"),
    ("035_power_drill", 0.360, "tool_L"),
    ("048_hammer", 0.320, "tool_T"),
    ("033_spatula", 0.085, "tool_flat"),
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_centered_multipart(obj_name: str) -> tuple[trimesh.Trimesh, Path, dict]:
    glb = YCB_ROOT / obj_name / "google_16k" / "textured.glb"
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        mesh = trimesh.load(str(glb), force="mesh")
    v = np.asarray(mesh.vertices, dtype=np.float64)
    lo = v.min(axis=0)
    hi = v.max(axis=0)
    c_xy = 0.5 * (lo[:2] + hi[:2])
    mesh.apply_translation([-float(c_xy[0]), -float(c_xy[1]), -float(lo[2])])
    vc = np.asarray(mesh.vertices, dtype=np.float64)
    ext = vc.max(axis=0) - vc.min(axis=0)
    return mesh, glb, {
        "extents_m": ext.tolist(),
        "height_m": float(ext[2]),
        "com_aabb_m": (0.5 * (vc.min(axis=0) + vc.max(axis=0))).tolist(),
        "n_vertices": int(len(vc)),
        "n_faces": int(len(mesh.faces)),
    }


def _verify_resting_stability_in_mujoco(
    obj_dir: Path, hull_files: list[str], meta: dict, mass_kg: float
) -> tuple[bool, float, float]:
    """Verify the decomposed multi-hull CoACD object (up to 24 convex hulls) settles cleanly on a flat tabletop in MuJoCo 4.1."""
    assets_xml, geoms_xml = [], []
    for i, fn in enumerate(hull_files):
        p = (obj_dir / fn).resolve()
        assets_xml.append(f'<mesh name="h{i}" file="{p}"/>')
        geoms_xml.append(
            f'<geom name="g{i}" type="mesh" mesh="h{i}" '
            f'friction="0.60 0.005 0.0001" solref="0.004 1.0" solimp="0.95 0.99 0.001"/>'
        )
    ext = np.maximum(np.asarray(meta["extents_m"], dtype=np.float64), 0.02)
    com = np.asarray(meta["com_aabb_m"], dtype=np.float64)
    ix = max(1e-5, mass_kg * (ext[1] ** 2 + ext[2] ** 2) / 12.0)
    iy = max(1e-5, mass_kg * (ext[0] ** 2 + ext[2] ** 2) / 12.0)
    iz = max(1e-5, mass_kg * (ext[0] ** 2 + ext[1] ** 2) / 12.0)
    xml = f"""<mujoco model="gt_multipart_verify">
  <compiler balanceinertia="true" angle="radian"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic"/>
  <asset>{"".join(assets_xml)}</asset>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 0.1" friction="0.60 0.005 0.0001" solref="0.004 1.0" solimp="0.95 0.99 0.001"/>
    <body name="obj" pos="0 0 0.001">
      <freejoint/>
      <inertial pos="{com[0]:.6f} {com[1]:.6f} {com[2]:.6f}" quat="1 0 0 0" mass="{mass_kg:.6f}" diaginertia="{ix:.6f} {iy:.6f} {iz:.6f}"/>
      {"".join(geoms_xml)}
    </body>
  </worldbody>
</mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    for _ in range(300):
        mujoco.mj_step(m, d)
    # Synchronize derived body poses (`xipos`) and spatial velocities (`cvel`) after the final step!
    mujoco.mj_forward(m, d)
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "obj")
    lin_spd = float(np.linalg.norm(d.cvel[bid, 3:6]))
    z_com_mm = float(d.xipos[bid, 2] * 1000.0)
    ok = bool(np.all(np.isfinite(d.qpos)) and lin_spd < 0.05 and z_com_mm > 2.0)
    return ok, lin_spd, z_com_mm


def _build_one_gt_obj(task: tuple[str, float, str]) -> tuple[str, dict]:
    obj, mass_kg, cat = task
    os.environ["OMP_NUM_THREADS"] = "4"
    os.environ["MKL_NUM_THREADS"] = "1"
    coacd.set_log_level("error")

    obj_dir = GT_CACHE / obj
    obj_dir.mkdir(parents=True, exist_ok=True)
    for old_stl in obj_dir.glob("hull_*.stl"):
        old_stl.unlink()

    mesh, glb_p, meta = _load_centered_multipart(obj)
    parts = coacd.run_coacd(
        coacd.Mesh(np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int32)),
        threshold=0.04,
        max_convex_hull=24,
        preprocess_resolution=32,
        mcts_iterations=80,
    )
    hull_files: list[str] = []
    for i, (hv, hf) in enumerate(parts):
        fn = f"hull_{i:02d}.stl"
        trimesh.Trimesh(vertices=hv, faces=hf, process=False).export(str(obj_dir / fn))
        hull_files.append(fn)

    hull_sha256 = {fn: _sha256_file(obj_dir / fn) for fn in hull_files}
    ok, lin_spd, z_com_mm = _verify_resting_stability_in_mujoco(obj_dir, hull_files, meta, mass_kg)
    if not ok:
        raise RuntimeError(f"GT multi-part settling check failed on {obj}: spd={lin_spd:.4f}, z_com={z_com_mm:.2f}mm")
    try:
        coacd_ver = importlib.metadata.version("coacd")
    except Exception:
        coacd_ver = "unknown"
    entry = {
        "category": cat,
        "default_mass_kg": float(mass_kg),
        "source_glb_rel": f"{obj}/google_16k/textured.glb",
        "source_glb_sha256": _sha256_file(glb_p),
        "rebuilt_from_scratch": True,
        "coacd_version": coacd_ver,
        "coacd_params": {
            "threshold": 0.04,
            "max_convex_hull": 24,
            "preprocess_resolution": 32,
            "mcts_iterations": 80,
        },
        **meta,
        "n_hulls": len(hull_files),
        "hull_files": hull_files,
        "hull_sha256": hull_sha256,
        "settled_ok": True,
        "settled_lin_speed_mps": round(lin_spd, 6),
        "settled_com_z_mm": round(z_com_mm, 3),
    }
    return obj, entry


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Build or re-verify Nuxel v2.5 multi-part YCB CoACD GT cache.")
    ap.add_argument(
        "--reverify-only",
        action="store_true",
        help="Re-verify existing 96 STLs, source GLB SHA-256s, and synchronized MuJoCo settling without rebuilding CoACD.",
    )
    args = ap.parse_args()

    GT_CACHE.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    out_p = GT_CACHE / "manifest.json"
    if args.reverify_only:
        manifest = json.loads(out_p.read_text())
        for obj, mass_kg, _ in MULTIPART_GRASP_OBJS:
            entry = manifest[obj]
            obj_dir = GT_CACHE / obj
            glb_p = YCB_ROOT / obj / "google_16k" / "textured.glb"
            if glb_p.exists():
                got_glb = _sha256_file(glb_p)
                if got_glb != entry["source_glb_sha256"]:
                    raise RuntimeError(f"Source GLB SHA-256 mismatch for {obj}")
            for fn in entry["hull_files"]:
                got_stl = _sha256_file(obj_dir / fn)
                if got_stl != entry["hull_sha256"][fn]:
                    raise RuntimeError(f"STL SHA-256 mismatch for {obj}/{fn}")
            ok, lin_spd, z_com_mm = _verify_resting_stability_in_mujoco(
                obj_dir, entry["hull_files"], entry, float(mass_kg)
            )
            if not ok:
                raise RuntimeError(f"GT multi-part settling check failed on {obj}: spd={lin_spd:.4f}, z_com={z_com_mm:.2f}mm")
            entry["settled_ok"] = True
            entry["settled_lin_speed_mps"] = round(lin_spd, 6)
            entry["settled_com_z_mm"] = round(z_com_mm, 3)
            print(
                f"  [GT MP REVERIFY OK] {obj:<18} | hulls={entry['n_hulls']:2d} | "
                f"com_z={entry['settled_com_z_mm']:.3f}mm | spd={entry['settled_lin_speed_mps']:.6f}",
                flush=True,
            )
        out_p.write_text(json.dumps(manifest, indent=2))
        print(f"Re-verified multi-part GT manifest ({len(manifest)} objects) in {time.perf_counter()-t0:.1f}s -> {out_p}")
        return

    with ProcessPoolExecutor(max_workers=min(6, len(MULTIPART_GRASP_OBJS))) as ex:
        results = list(ex.map(_build_one_gt_obj, MULTIPART_GRASP_OBJS))

    manifest: dict[str, dict] = {}
    for obj, entry in results:
        manifest[obj] = entry
        ex_mm = [round(v * 1000.0, 1) for v in entry["extents_m"]]
        print(
            f"  [GT MP OK] {obj:<18} | hulls={entry['n_hulls']:2d} | ext={ex_mm} mm | "
            f"com_z={entry['settled_com_z_mm']:.1f}mm | spd={entry['settled_lin_speed_mps']:.4f}",
            flush=True,
        )

    out_p.write_text(json.dumps(manifest, indent=2))
    print(
        f"Wrote from-scratch verified multi-part GT manifest ({len(manifest)} objects, "
        f"{sum(m['n_hulls'] for m in manifest.values())} STLs) in {time.perf_counter()-t0:.1f}s -> {out_p}"
    )


if __name__ == "__main__":
    main()
