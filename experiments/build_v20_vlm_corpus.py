#!/usr/bin/env python3
"""CPU-Only Builder for Bench-V2-VLM (Nuxel v2.0 Dual-View VLM Scaling & Closed-Loop Corpus).

Generates strictly zero-leakage, MuJoCo-4.1.0-verified, camera-non-clipping-verified v2.0 worlds
and renders calibrated 448x448 dual-view Blender 5.0.1 Cycles PNGs:
  - Train: 2,400 worlds (600 x 4 archetypes, balanced prefixes at N=600, 1,200, 2,400)
  - Val OOD: 80 worlds (20 x 4 archetypes, strictly disjoint test bands)
  - Test OOD: 120 worlds (30 x 4 archetypes, strictly disjoint test bands)
    + 30 neutral-exterior A3 Mode-2 test renders (no red hinge pin / no gold slider bar)
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from nuxel.v06_stats import sha256_file, stable_seed
from nuxel.v20_vlm_corpus import (
    V20_ARCHETYPES,
    audit_v20_corpus_phase0,
    render_v20_world_views_bpy,
    sample_one_v20_record,
)
from nuxel.world import NuxelWorld


def _gen_worker(task: tuple[str, int, str, int, bool]) -> dict[str, Any]:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "1"
    rec_id, arch_idx, split, seed, verify_mj = task
    return sample_one_v20_record(rec_id, arch_idx, split, seed, verify_mujoco=verify_mj)


def _render_worker(task: tuple[str, str, dict, str, int, int, bool, str]) -> tuple[str, dict[str, str], bool]:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    rec_id, nuxir_json, meta, img_dir_str, samples, bpy_threads, show_cue, suffix = task
    os.environ["OMP_NUM_THREADS"] = str(int(bpy_threads))
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    img_dir = Path(img_dir_str)
    out_paths = {
        "oblique_full": str(img_dir / f"{rec_id}{suffix}_oblique_full.png"),
        "topdown_zoom": str(img_dir / f"{rec_id}{suffix}_topdown_zoom.png"),
    }
    if all(Path(p).exists() and Path(p).stat().st_size > 1000 for p in out_paths.values()):
        return rec_id, out_paths, True
    w = NuxelWorld.from_nuxir(nuxir_json, fmt="json")
    render_v20_world_views_bpy(
        w, meta, out_paths, samples=samples, u_res=28, v_res=18, threads=bpy_threads, show_joint_cue=show_cue,
    )
    assert all(Path(p).exists() and Path(p).stat().st_size > 1000 for p in out_paths.values()), f"Render failed: {rec_id}"
    return rec_id, out_paths, False


def _write_jsonl(path: Path, recs: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)


def _generate_split(split: str, n_total: int, seed_base: int, n_workers: int, verify_mj: bool) -> list[dict[str, Any]]:
    assert n_total % len(V20_ARCHETYPES) == 0, f"n_total={n_total} must be multiple of {len(V20_ARCHETYPES)}"
    tasks = [
        (f"v20_{split}_{i:04d}", i % len(V20_ARCHETYPES), split, stable_seed("v20_vlm", split, seed_base, i), verify_mj)
        for i in range(n_total)
    ]
    t0 = time.perf_counter()
    recs: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for idx, rec in enumerate(pool.map(_gen_worker, tasks, chunksize=8), start=1):
            recs.append(rec)
            if idx % 400 == 0 or idx == n_total:
                print(f"  [GEN {split}] {idx}/{n_total} ({time.perf_counter()-t0:.1f}s)", flush=True)
    return recs


def _render_split(
    recs: list[dict], img_dir: Path, samples: int, n_workers: int, bpy_threads: int,
    label: str, show_cue: bool = True, suffix: str = "", image_key: str = "images",
) -> dict[str, Any]:
    img_dir.mkdir(parents=True, exist_ok=True)
    tasks = [
        (r["id"], r["nuxir_json"], r["meta"], str(img_dir), samples, bpy_threads, show_cue, suffix)
        for r in recs
    ]
    t0 = time.perf_counter()
    reused = 0
    rmap: dict[str, dict[str, str]] = {}
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for idx, (rid, paths, was_reused) in enumerate(pool.map(_render_worker, tasks, chunksize=4), start=1):
            rmap[rid] = paths
            if was_reused:
                reused += 1
            if idx % 200 == 0 or idx == len(tasks):
                dt = time.perf_counter() - t0
                rate = idx / max(dt, 1e-6)
                rem_m = (len(tasks) - idx) / max(rate, 1e-6) / 60.0
                print(
                    f"  [Blender {label}] {idx}/{len(tasks)} ({reused} reused) | {dt/60:.1f}m | "
                    f"{rate:.2f} w/s | ETA {rem_m:.1f}m",
                    flush=True,
                )
    for r in recs:
        r[image_key] = rmap[r["id"]]
    return {"label": label, "n_worlds": len(recs), "reused": reused, "elapsed_s": round(time.perf_counter() - t0, 2)}


def main() -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    ap = argparse.ArgumentParser(description="Build Bench-V2-VLM corpus & calibrated Blender 5.0.1 Cycles views (CPU-only)")
    ap.add_argument("--out-root", type=Path, default=Path("results_v20_gpu/v20_vlm_scaling"))
    ap.add_argument("--n-train", type=int, default=2400)
    ap.add_argument("--n-val", type=int, default=80)
    ap.add_argument("--n-test", type=int, default=120)
    ap.add_argument("--samples", type=int, default=12)
    ap.add_argument("--gen-workers", type=int, default=16)
    ap.add_argument("--render-workers", type=int, default=8)
    ap.add_argument("--bpy-threads", type=int, default=3)
    ap.add_argument("--skip-render", action="store_true")
    args = ap.parse_args()

    data_dir = args.out_root / "data"
    img_root = args.out_root / "views"
    data_dir.mkdir(parents=True, exist_ok=True)

    tr_path = data_dir / f"v20_train_{args.n_train}.jsonl"
    va_path = data_dir / f"v20_val_{args.n_val}.jsonl"
    te_path = data_dir / f"v20_test_{args.n_test}.jsonl"
    corpus_code_sha = sha256_file(Path("nuxel/v20_vlm_corpus.py"))
    data_stamp_path = data_dir / ".corpus_code_stamp.json"
    expected_data_stamp = {
        "corpus_code_sha256": corpus_code_sha,
        "n_train": int(args.n_train),
        "n_val": int(args.n_val),
        "n_test": int(args.n_test),
    }

    if tr_path.exists() or va_path.exists() or te_path.exists():
        if not (tr_path.exists() and va_path.exists() and te_path.exists() and data_stamp_path.exists()):
            raise RuntimeError(
                f"Existing JSONL files in {data_dir} lack a matching {data_stamp_path.name} (P1-02). "
                "Remove stale data/ or use a fresh --out-root."
            )
        if json.loads(data_stamp_path.read_text(encoding="utf-8")) != expected_data_stamp:
            raise RuntimeError(
                f"Cached JSONL stamp mismatch in {data_dir} vs current v20_vlm_corpus.py SHA (P1-02). "
                "Remove stale data/ or use a fresh --out-root."
            )
        print("[Build V20] Loading provenance-verified existing JSONLs...", flush=True)
        tr_recs = [json.loads(l) for l in tr_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        va_recs = [json.loads(l) for l in va_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        te_recs = [json.loads(l) for l in te_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    else:
        print(f"[Build V20] Generating train={args.n_train}, val={args.n_val}, test={args.n_test} (MuJoCo 4.1.0 verified)...", flush=True)
        tr_recs = _generate_split("train", args.n_train, 202601, args.gen_workers, verify_mj=True)
        va_recs = _generate_split("val", args.n_val, 202602, args.gen_workers, verify_mj=True)
        te_recs = _generate_split("test", args.n_test, 202603, args.gen_workers, verify_mj=True)
        data_stamp_path.write_text(json.dumps(expected_data_stamp, indent=2), encoding="utf-8")

    # Verify zero cross-split canonical SHA & OOD band collisions (P0-01/P0-02)
    audit = audit_v20_corpus_phase0(tr_recs, va_recs, te_recs)
    print("[Phase-0 Audit]", json.dumps(audit, indent=2), flush=True)
    if not audit["all_zero_leakage_ok"]:
        raise RuntimeError(f"Phase-0 zero-leakage audit FAILED: {audit}")

    # Stamp render provenance BEFORE rendering so unstamped/stale PNGs can NEVER be silently reused (P1-02)!
    render_cfg = {"samples": int(args.samples), "u_res": 28, "v_res": 18, "corpus_code_sha256": corpus_code_sha}
    stamp_path = img_root / ".render_config_stamp.json"
    if stamp_path.exists():
        old_cfg = json.loads(stamp_path.read_text(encoding="utf-8"))
        if old_cfg != render_cfg:
            raise RuntimeError(
                f"Existing views/ stamp mismatch ({old_cfg} vs {render_cfg}). "
                "Remove views/ or choose a fresh --out-root to avoid stale render reuse."
            )
    elif img_root.exists() and any(img_root.rglob("*.png")):
        raise RuntimeError(
            f"Found unstamped PNGs inside {img_root} with no {stamp_path.name} (P1-02). "
            "Remove views/ or use a fresh --out-root."
        )
    else:
        stamp_path.parent.mkdir(parents=True, exist_ok=True)
        stamp_path.write_text(json.dumps(render_cfg, indent=2), encoding="utf-8")

    render_stats: list[dict[str, Any]] = []
    if not args.skip_render:
        render_stats.append(_render_split(tr_recs, img_root / "train", args.samples, args.render_workers, args.bpy_threads, "train"))
        render_stats.append(_render_split(va_recs, img_root / "val", args.samples, args.render_workers, args.bpy_threads, "val"))
        render_stats.append(_render_split(te_recs, img_root / "test", args.samples, args.render_workers, args.bpy_threads, "test"))
        # Mode-2 neutral-exterior renders for ALL A3 chests across train, val, AND test (NO red hinge pin / NO gold pull bar -> 0 visual shortcut!)
        for split_name, recs_sp in (("train", tr_recs), ("val", va_recs), ("test", te_recs)):
            a3_sp = [r for r in recs_sp if r["archetype"] == "A3_articulated_chest"]
            render_stats.append(_render_split(
                a3_sp, img_root / f"{split_name}_neutral", args.samples, args.render_workers, args.bpy_threads,
                f"{split_name}_a3_neutral", show_cue=False, suffix="_neutral", image_key="images_c0_neutral",
            ))
            for r in recs_sp:
                if r["archetype"] == "A3_articulated_chest":
                    if "images_c0_neutral" not in r or r["images_c0_neutral"] == r["images"]:
                        raise RuntimeError(f"Missing distinct neutral A3 render for {r['id']}")
                else:
                    r["images_c0_neutral"] = r["images"]
        stamp_path.parent.mkdir(parents=True, exist_ok=True)
        stamp_path.write_text(json.dumps(render_cfg, indent=2), encoding="utf-8")

    _write_jsonl(tr_path, tr_recs)
    _write_jsonl(va_path, va_recs)
    _write_jsonl(te_path, te_recs)
    manifest = {
        "phase0_audit": audit,
        "render_config": render_cfg,
        "render_stats": render_stats,
        "corpus_sha256": {
            "train": sha256_file(tr_path),
            "val": sha256_file(va_path),
            "test": sha256_file(te_path),
        },
        "paths": {"train": str(tr_path), "val": str(va_path), "test": str(te_path)},
    }
    (args.out_root / "phase0_v20_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[Build V20 DONE] Saved -> {args.out_root / 'phase0_v20_manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
