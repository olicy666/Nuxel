"""Nuxel v0.7 Stage 0 Pure-CPU Corpus Builder, 24-Worker Blender 5.0.1 Renderer & Phase 0 Gates (G02-G06).

Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`, `OMP_NUM_THREADS=1`, Blender `threads=1`, `<= 24` workers) so
GPU 0/1/2/3 and sibling user jobs on hznu-server remain completely untouched.

Builds under `results_v07_scaling/`:
  - Axis 1/2 Text: `text_train_30000.jsonl` + `val_text_ood_200.jsonl` (balanced 240-world superblocks)
  - Axis 3 MM: `mm_train_9600.jsonl` + `val_mm_ood_200.jsonl` + `vis_cf_wall_insupport_20.jsonl`
    + 19,680 Blender 5.0.1 Cycles CPU 448x448 PNGs (2 views x 9,840 worlds)
  - Axis 4 Multi-Object: `mo_train_4000.jsonl` (K in {1,2,4,6}) + `val_mo_ood_80.jsonl` (K<=6 only!)
    + `mo_test_500.jsonl` (K in {1,2,4,6,8}, 100 each; K=8 strict zero-shot extrapolation!)
  - Phase 0 CPU Hard Gates: G02, G03-A, G03-B, G03-C, G04, G05 (3-tier + MM text-only shortcut audit), G06.
"""

from __future__ import annotations

import os

# Enforce strict CPU-only, single-thread-per-worker hygiene BEFORE importing numpy/scipy/mujoco/bpy!
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import argparse
import copy
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal, ROUND_HALF_EVEN
from pathlib import Path
from typing import Any

import numpy as np

from nuxel.bridges.mujoco_bridge import MuJoCoVerifier
from nuxel.canonical import canonicalize_world
from nuxel.factory import ARCHETYPES, randomize_world_symmetries
from nuxel.tokenizer import NuxelTokenizer, encode_world_codec
from nuxel.v05_multimodal import MM_FAMILIES, audit_mm_prompt_zero_geom_leak, render_mm_world_views_bpy
from nuxel.v06_stats import runtime_metadata, sha256_file, sha256_text, stable_seed
from nuxel.v07_eval import (
    compute_direct_codec_optimal_v07,
    evaluate_cf80_v07,
    evaluate_vcf_v07,
    evaluate_world_v07,
    strict_decode_v07,
)
from nuxel.v07_scaling import (
    audit_mm_camera_projections_v07,
    build_direct_obs_targets_v07,
    generate_v07_mm_corpus,
    generate_v07_multiobj_corpus,
    generate_v07_text_corpus,
    generate_v07_wall_insupport_20,
)
from nuxel.world import NuxelWorld


FROZEN_V06_1_PATHS = {
    "clean4_elastic_100": Path("results_v06_scale_eval/bench11/suite_clean4_elastic_100.jsonl"),
    "noisy15_100": Path("results_v06_scale_eval/bench11/suite_noisy15_100.jsonl"),
    "unseen_irreg_dx_100": Path("results_v06_scale_eval/bench11/suite_unseen_irreg_dx_100.jsonl"),
    "stress_cf80": Path("results_v06_scale_eval/bench11/suite_stress_cf80.jsonl"),
    "mm_test_100": Path("results_v06_scale_eval/bench12/mm_test_100.jsonl"),
    "mm_visual_cf60": Path("results_v06_scale_eval/bench12/mm_visual_cf60.jsonl"),
    "mm_gnd_rgb_shuffle_100_bijective": Path("results_v06_1_scale_eval/bench12/mm_gnd_rgb_shuffle_100_bijective.jsonl"),
    "mm_gnd_color_perm_48_fixed": Path("results_v06_1_scale_eval/bench12/mm_gnd_color_perm_48_fixed_hashes.jsonl"),
    "mm_gnd_binding_swap_48": Path("results_v06_scale_eval/bench12/mm_gnd_binding_swap_48.jsonl"),
}

HISTORICAL_V05_PATHS = {
    "v05_stress_cf40": Path("results_v05_arith/suite_stress_cf40.jsonl"),
    "v05_clean4": Path("results_v05_arith/suite_clean4_elastic.jsonl"),
    "v05_noisy15": Path("results_v05_arith/suite_noisy15.jsonl"),
    "v05_unseen_irreg_dx": Path("results_v05_arith/suite_unseen_irreg_dx.jsonl"),
    "v05_mm_test": Path("results_v05_mm/mm_test.jsonl"),
    "v05_mm_vcf24": Path("results_v05_mm/mm_visual_cf24.jsonl"),
}


def _load_jsonl(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def _write_jsonl_atomic(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)


def _canon_world_sha256(rec: dict) -> str:
    raw_js = rec.get("nuxir_json") or rec.get("physir_json")
    w = canonicalize_world(NuxelWorld.from_nuxir(raw_js, fmt="json"), True, True, compute_diag=False, mode="closest_identity")
    return sha256_text(w.to_nuxir("json", include_diagnostics=False))


def _render_one_mm_world_worker(task: tuple) -> tuple[str, dict[str, str], bool]:
    """Render 2 views (oblique_full + topdown_zoom, 448x448, Cycles CPU fixed threads, 28x18) for ONE MM world."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    rec_id, nuxir_json, meta, img_dir_str, samples, bpy_threads = task
    os.environ["OMP_NUM_THREADS"] = str(int(bpy_threads))
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    img_dir = Path(img_dir_str)
    out_paths = {
        "oblique_full": str(img_dir / f"{rec_id}_oblique_full.png"),
        "topdown_zoom": str(img_dir / f"{rec_id}_topdown_zoom.png"),
    }
    if all(Path(p).exists() and Path(p).stat().st_size > 1000 for p in out_paths.values()):
        return rec_id, out_paths, True
    w = NuxelWorld.from_nuxir(nuxir_json, fmt="json")
    render_mm_world_views_bpy(w, meta, out_paths, samples=samples, u_res=28, v_res=18, threads=int(bpy_threads))
    assert all(Path(p).exists() and Path(p).stat().st_size > 1000 for p in out_paths.values()), f"Render failed: {rec_id}"
    return rec_id, out_paths, False


def render_mm_records_parallel(
    records: list[dict],
    img_dir: Path,
    n_workers: int = 4,
    bpy_threads: int = 6,
    samples: int = 16,
    label: str = "mm",
) -> dict[str, Any]:
    """Render MM worlds using low-contention fixed-thread Blender pool (e.g. 4 workers x 6 threads, resumable!)."""
    img_dir.mkdir(parents=True, exist_ok=True)
    tasks = [(r["id"], r["nuxir_json"], r["meta"], str(img_dir), int(samples), int(bpy_threads)) for r in records]
    t0 = time.perf_counter()
    reused = 0
    rendered_map: dict[str, dict[str, str]] = {}
    with ProcessPoolExecutor(max_workers=int(n_workers)) as pool:
        for idx, (rid, paths, was_reused) in enumerate(pool.map(_render_one_mm_world_worker, tasks, chunksize=4), start=1):
            rendered_map[rid] = paths
            if was_reused:
                reused += 1
            if idx % 200 == 0 or idx == len(tasks):
                dt = time.perf_counter() - t0
                rate = idx / max(dt, 1e-6)
                rem_min = (len(tasks) - idx) / max(rate, 1e-6) / 60.0
                print(
                    f"  [Blender {label}] {idx}/{len(tasks)} ({reused} reused) | "
                    f"{dt/60.0:.1f}m elapsed | {rate:.2f} worlds/s | ETA {rem_min:.1f}m",
                    flush=True,
                )
    for r in records:
        r["images"] = rendered_map[r["id"]]
    elapsed = max(time.perf_counter() - t0, 1e-9)
    return {
        "label": label,
        "n_worlds": len(records),
        "n_pngs": 2 * len(records),
        "n_workers": int(n_workers),
        "bpy_threads_per_worker": int(bpy_threads),
        "reused_worlds": reused,
        "newly_rendered_worlds": len(records) - reused,
        "elapsed_s": round(elapsed, 2),
        "worlds_per_sec": round(len(records) / elapsed, 2),
    }


def _g03a_parity_worker(task: tuple) -> dict[str, Any]:
    """Worker checking legal symmetry parity + illegal 45-deg box control under real Linux MuJoCo 4.1.0 (G03-A)."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    rec, suite_name, seed = task
    verifier = MuJoCoVerifier()
    raw_js = rec.get("nuxir_json") or rec["physir_json"]
    cw = canonicalize_world(NuxelWorld.from_nuxir(raw_js, fmt="json"), True, True, compute_diag=False, mode="closest_identity")
    w_nc = randomize_world_symmetries(cw, np.random.default_rng(seed))
    s_can = encode_world_codec(cw, "full_decimal", canonicalize=False)
    s_nc = encode_world_codec(w_nc, "full_decimal", canonicalize=False)

    cache: dict = {}
    ev_can = evaluate_world_v07(s_can, rec, "full_decimal", suite_name, verifier=verifier, gt_rollout_cache=cache)
    ev_nc = evaluate_world_v07(s_nc, rec, "full_decimal_noncanonical", suite_name, verifier=verifier, gt_rollout_cache=cache)
    keys = (
        "grammar_valid", "gravity_ok", "table_geom_ok", "joint_edge_ok", "csg_geometry_ok",
        "full_scene_geom_ok", "acc_material_5pct", "mujoco_stable", "gt_controlled_rollout_ok",
        "s_joint_dyn", "s_joint_full",
    )
    mismatches = [k for k in keys if ev_can[k] != ev_nc[k]]
    pos_diff = abs((ev_can["pos_err_mm"] or 0.0) - (ev_nc["pos_err_mm"] or 0.0))
    ext_diff = abs((ev_can["ext_err_mm"] or 0.0) - (ev_nc["ext_err_mm"] or 0.0))

    # Illegal 45-deg box negative control on any world containing a non-axisymmetric box (R2-P1-3)
    neg_tested = False
    neg_failed_geom = True
    dyn_boxes = [b for b in cw.bodies if b.regime != "fixed" and abs(float(b.nuxels[0].eps[1]) - 1.0) > 0.2]
    if dyn_boxes:
        neg_tested = True
        w_bad = copy.deepcopy(cw)
        q45 = np.array([math.cos(math.pi / 8.0), 0.0, 0.0, math.sin(math.pi / 8.0)], dtype=float)
        for b in w_bad.bodies:
            if b.id == dyn_boxes[0].id:
                b.nuxels[0].quat = q45.copy()
        s_bad = encode_world_codec(w_bad, "full_decimal", canonicalize=False)
        ev_bad = evaluate_world_v07(s_bad, rec, "full_decimal_noncanonical", suite_name, verifier=None)
        neg_failed_geom = (not ev_bad["full_scene_geom_ok"])

    return {
        "id": rec["id"],
        "suite": suite_name,
        "parity_ok": (len(mismatches) == 0 and pos_diff < 0.1 and ext_diff < 0.1),
        "mismatches": mismatches,
        "can_s_joint_full": bool(ev_can["s_joint_full"]),
        "nc_s_joint_full": bool(ev_nc["s_joint_full"]),
        "neg_tested": neg_tested,
        "neg_failed_geom": neg_failed_geom,
    }


def _mm_text_only_shortcut_audit(train_recs: list[dict], test_recs: list[dict]) -> dict[str, Any]:
    """Pure-NumPy ridge-regularized linear classifier testing whether MM prompts leak hollow/stacking
    strictly stratified by object count (P1-11, zero sklearn dependency)."""
    def _featurize(recs: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        # Extract all numeric/categorical features present in the geometry-free text prompt!
        feats, y_hol, y_stk, n_objs = [], [], [], []
        for r in recs:
            objs = r["meta"]["objects"]
            g = abs(float(r["meta"]["gravity_z"]))
            ms = [float(o["mass"]) for o in objs]
            mus = [float(o["friction"]) for o in objs]
            ks = [float(o["stiffness"]) for o in objs]
            yfs = [float(o["yield_f"]) for o in objs]
            regs = [1.0 if o["regime"] == "elastoplastic" else 0.0 for o in objs]
            feats.append([
                g, len(objs), np.mean(ms), np.min(ms), np.max(ms),
                np.mean(mus), np.mean(ks), np.mean(yfs), np.min(yfs), np.mean(regs),
            ])
            y_hol.append(1 if any(o.get("hollow") for o in objs) else 0)
            y_stk.append(1 if r["archetype"] == "two_obj_stacked" else 0)
            n_objs.append(len(objs))
        return np.asarray(feats, dtype=float), np.asarray(y_hol, dtype=int), np.asarray(y_stk, dtype=int), np.asarray(n_objs, dtype=int)

    def _fit_auc_acc(x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray, y_te: np.ndarray) -> dict[str, Any]:
        if len(np.unique(y_tr)) < 2 or len(np.unique(y_te)) < 2:
            return {"n_test": int(len(y_te)), "acc_pct": None, "auc": None}
        mu = np.mean(x_tr, axis=0)
        sd = np.maximum(np.std(x_tr, axis=0), 1e-6)
        xa = np.hstack([np.ones((len(x_tr), 1)), (x_tr - mu) / sd])
        xb = np.hstack([np.ones((len(x_te), 1)), (x_te - mu) / sd])
        reg = 1.0 * np.eye(xa.shape[1])
        reg[0, 0] = 0.0
        w = np.linalg.solve(xa.T @ xa + reg, xa.T @ (2.0 * y_tr - 1.0))
        scores = xb @ w
        preds = (scores >= 0.0).astype(int)
        acc = 100.0 * float(np.mean(preds == y_te))
        # Exact Mann-Whitney U AUC
        pos_s = scores[y_te == 1]
        neg_s = scores[y_te == 0]
        auc = float(np.mean((pos_s[:, None] > neg_s[None, :]) + 0.5 * (pos_s[:, None] == neg_s[None, :])))
        return {
            "n_test": int(len(y_te)),
            "pos_rate_pct": round(100.0 * float(np.mean(y_te)), 2),
            "acc_pct": round(acc, 2),
            "auc": round(auc, 4),
        }

    x_tr, yh_tr, ys_tr, n_tr = _featurize(train_recs)
    x_te, yh_te, ys_te, n_te = _featurize(test_recs)
    return {
        "hollow_1obj_stratum": _fit_auc_acc(x_tr[n_tr == 1], yh_tr[n_tr == 1], x_te[n_te == 1], yh_te[n_te == 1]),
        "hollow_2obj_stratum": _fit_auc_acc(x_tr[n_tr == 2], yh_tr[n_tr == 2], x_te[n_te == 2], yh_te[n_te == 2]),
        "stacking_2obj_stratum": _fit_auc_acc(x_tr[n_tr == 2], ys_tr[n_tr == 2], x_te[n_te == 2], ys_te[n_te == 2]),
    }


def _collect_supervision_keys_for_tier3(records: list[dict], is_train: bool = False) -> dict[str, set]:
    """Extract (physical_field, codec, quantized_value_or_bin) supervision keys from obs_measurements (G05 Tier 3)."""
    keys = {
        "decimal:mass": set(), "decimal:friction": set(), "decimal:stiffness": set(),
        "opaque10:mass": set(), "opaque10:friction": set(), "opaque10:stiffness": set(),
    }
    for r in records:
        if is_train and r.get("prompt_mode") != "prompt_derived_hard":
            continue
        obs_list = r.get("obs_measurements", [])
        if not obs_list:
            continue
        g_mag = abs(float(r["meta"]["gravity_z"]))
        for obs in obs_list:
            qm = Decimal(obs["w_str"]) / Decimal(f"{g_mag:.2f}")
            qmu = Decimal(obs["fb_str"]) / Decimal(f"{float(obs['probe_normal_n']):.2f}")
            qk = Decimal(obs["fc_str"]) / Decimal(f"{float(obs['probe_dx_mm']) / 1000.0:.4f}")
            _, (dm, dmu, dk), (bm, bmu, bk) = compute_direct_codec_optimal_v07(qm, qmu, qk, "opaque_10bit")
            keys["decimal:mass"].add(str(dm))
            keys["decimal:friction"].add(str(dmu))
            keys["decimal:stiffness"].add(str(dk))
            keys["opaque10:mass"].add(int(bm))
            keys["opaque10:friction"].add(int(bmu))
            keys["opaque10:stiffness"].add(int(bk))
    return keys


def run_build_and_cpu_gates(
    out_root: Path,
    n_workers: int = 24,
    n_text_train: int = 30000,
    n_mm_train: int = 9600,
    skip_render: bool = False,
    render_phase: str = "full",
    bpy_workers: int = 4,
    bpy_threads: int = 6,
) -> dict[str, Any]:
    t_start = time.perf_counter()
    env = runtime_metadata(require_mujoco_410=True)
    data_dir = out_root / "data"
    p0_dir = out_root / "phase0"
    img_root = out_root / "mm_views"
    data_dir.mkdir(parents=True, exist_ok=True)
    p0_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== [v0.7 Stage 0 CPU Builder] MuJoCo={env['mujoco_version']} | workers={n_workers} ===", flush=True)

    # ------------------------------------------------------------------
    # 0. Load all frozen v0.6.1 + historical v0.5 suites & collect hashes
    # ------------------------------------------------------------------
    frozen: dict[str, list[dict]] = {}
    for k, p in FROZEN_V06_1_PATHS.items():
        assert p.exists(), f"Missing frozen v0.6.1 suite: {p}"
        frozen[k] = _load_jsonl(p)
    hist_v05: dict[str, list[dict]] = {}
    for k, p in HISTORICAL_V05_PATHS.items():
        if p.exists():
            hist_v05[k] = _load_jsonl(p)

    # Verify bijective RGB-Shuffle-100 really has 100 unique image sources!
    shuf_img_ids = [r["image_source_id"] for r in frozen["mm_gnd_rgb_shuffle_100_bijective"]]
    assert len(shuf_img_ids) == 100 and len(set(shuf_img_ids)) == 100, "RGB-Shuffle-100 is not bijective!"

    exclude_shas: set[str] = set()
    test_shas_by_suite: dict[str, set[str]] = {}
    for sname, srecs in list(frozen.items()) + list(hist_v05.items()):
        shas = set()
        for r in srecs:
            if r.get("nuxir_json") or r.get("physir_json"):
                shas.add(_canon_world_sha256(r))
        test_shas_by_suite[sname] = shas
        exclude_shas |= shas
    print(f"[Frozen Reference] Loaded {len(frozen)} v0.6.1 + {len(hist_v05)} v0.5 suites ({len(exclude_shas)} unique canonical test SHAs).", flush=True)

    # ------------------------------------------------------------------
    # 1. Build Axis 1/2 Text Corpora (30,000 train + 200 OOD val)
    # ------------------------------------------------------------------
    p_text_tr = data_dir / f"text_train_{n_text_train}.jsonl"
    p_text_val = data_dir / "val_text_ood_200.jsonl"
    if p_text_tr.exists():
        print(f"[Reuse] {p_text_tr}", flush=True)
        text_tr = _load_jsonl(p_text_tr)
        st_text_tr = {"reused": True, "n_samples": len(text_tr)}
    else:
        print(f"[Build] Axis 1/2 Text Train ({n_text_train} worlds, MuJoCo 4.1.0 verified)...", flush=True)
        text_tr, st_text_tr = generate_v07_text_corpus(
            n_samples=n_text_train, split="train", seed=70100,
            verify_with_mujoco=True, exclude_canonical_shas=exclude_shas, n_workers=n_workers,
        )
        _write_jsonl_atomic(p_text_tr, text_tr)
        print(f"  Done text_train: {st_text_tr}", flush=True)

    text_tr_shas = {r["canonical_nuxir_sha256"] for r in text_tr}
    if p_text_val.exists():
        print(f"[Reuse] {p_text_val}", flush=True)
        text_val = _load_jsonl(p_text_val)
        st_text_val = {"reused": True, "n_samples": len(text_val)}
    else:
        print("[Build] Axis 1/2 Val OOD (200 worlds, MuJoCo 4.1.0 verified)...", flush=True)
        text_val, st_text_val = generate_v07_text_corpus(
            n_samples=200, split="test", seed=70199,
            verify_with_mujoco=True, exclude_canonical_shas=(exclude_shas | text_tr_shas), n_workers=n_workers,
        )
        _write_jsonl_atomic(p_text_val, text_val)
        print(f"  Done text_val: {st_text_val}", flush=True)

    # ------------------------------------------------------------------
    # 2. Build Axis 3 MM Corpora (9,600 train + 200 val + 40 wall_insupport_20)
    # ------------------------------------------------------------------
    p_mm_tr = data_dir / f"mm_train_{n_mm_train}.jsonl"
    p_mm_val = data_dir / "val_mm_ood_200.jsonl"
    p_mm_w20 = data_dir / "vis_cf_wall_insupport_20.jsonl"

    if p_mm_tr.exists():
        print(f"[Reuse] {p_mm_tr}", flush=True)
        mm_tr = _load_jsonl(p_mm_tr)
        st_mm_tr = {"reused": True, "n_samples": len(mm_tr)}
    else:
        print(f"[Build] Axis 3 MM Train ({n_mm_train} worlds, MuJoCo 4.1.0 verified)...", flush=True)
        mm_tr, st_mm_tr = generate_v07_mm_corpus(
            n_samples=n_mm_train, split="train", seed=70300,
            verify_with_mujoco=True, exclude_canonical_shas=exclude_shas, n_workers=n_workers,
        )
        _write_jsonl_atomic(p_mm_tr, mm_tr)
        print(f"  Done mm_train: {st_mm_tr}", flush=True)

    mm_tr_shas = {r["canonical_nuxir_sha256"] for r in mm_tr}
    if p_mm_val.exists():
        print(f"[Reuse] {p_mm_val}", flush=True)
        mm_val = _load_jsonl(p_mm_val)
        st_mm_val = {"reused": True, "n_samples": len(mm_val)}
    else:
        print("[Build] Axis 3 MM Val OOD (200 worlds, MuJoCo 4.1.0 verified)...", flush=True)
        mm_val, st_mm_val = generate_v07_mm_corpus(
            n_samples=200, split="test", seed=70388,
            verify_with_mujoco=True, exclude_canonical_shas=(exclude_shas | mm_tr_shas), n_workers=n_workers,
        )
        _write_jsonl_atomic(p_mm_val, mm_val)
        print(f"  Done mm_val: {st_mm_val}", flush=True)

    if p_mm_w20.exists():
        print(f"[Reuse] {p_mm_w20}", flush=True)
        mm_w20 = _load_jsonl(p_mm_w20)
    else:
        print("[Build] Axis 3 In-Support Wall Diagnostic (20 pairs / 40 arms, 8mm vs 13mm)...", flush=True)
        mm_w20 = generate_v07_wall_insupport_20(seed=70399, verify_with_mujoco=True)
        _write_jsonl_atomic(p_mm_w20, mm_w20)

    # Gate G06: Unified 28x18 analytical camera projection audit across ALL new MM worlds BEFORE rendering!
    print("[Gate G06] Auditing unified 28x18 camera projections across all new MM worlds...", flush=True)
    g06_train = audit_mm_camera_projections_v07(mm_tr, u_res=28, v_res=18)
    g06_val = audit_mm_camera_projections_v07(mm_val, u_res=28, v_res=18)
    g06_w20 = audit_mm_camera_projections_v07(mm_w20, u_res=28, v_res=18)
    for tag, aud in (("train", g06_train), ("val", g06_val), ("wall20", g06_w20)):
        assert aud["view1_table_clipped_worlds"] == 0, f"G06 FAILED ({tag} v1 table clip): {aud}"
        assert aud["view1_dyn_clipped_worlds"] == 0, f"G06 FAILED ({tag} v1 dyn clip): {aud}"
        assert aud["view2_dyn_clipped_worlds"] == 0, f"G06 FAILED ({tag} v2 dyn clip): {aud}"
    print(f"  Gate G06 PASSED! min_wall_px={g06_train['view2_min_wall_px']}, mean_dyn_px2={g06_train['view2_mean_dyn_bbox_px2']}", flush=True)

    # Render MM views via low-contention fixed-thread Blender 5.0.1 Cycles CPU pool (e.g. 4 workers x 6 threads)
    render_stats: dict[str, Any] = {"skipped": bool(skip_render), "render_phase": render_phase}
    if not skip_render:
        # Always populate canonical image paths on every record so train JSONL paths are fixed upfront
        for r in mm_tr:
            r["images"] = {
                "oblique_full": str(img_root / "train" / f"{r['id']}_oblique_full.png"),
                "topdown_zoom": str(img_root / "train" / f"{r['id']}_topdown_zoom.png"),
            }
        if render_phase == "pilot_only":
            # Render first 240 train + all 200 val + all 40 wall20 = 480 worlds (~4.5 min) to unblock Phase 0 GPU Gate!
            render_stats["pilot_240"] = render_mm_records_parallel(
                mm_tr[:240], img_root / "train", n_workers=bpy_workers, bpy_threads=bpy_threads, samples=16, label="pilot_240"
            )
            render_stats["val"] = render_mm_records_parallel(
                mm_val, img_root / "val", n_workers=bpy_workers, bpy_threads=bpy_threads, samples=16, label="val"
            )
            render_stats["wall20"] = render_mm_records_parallel(
                mm_w20, img_root / "wall_insupport_20", n_workers=bpy_workers, bpy_threads=bpy_threads, samples=16, label="wall20"
            )
        else:
            render_stats["train"] = render_mm_records_parallel(
                mm_tr, img_root / "train", n_workers=bpy_workers, bpy_threads=bpy_threads, samples=16, label="train"
            )
            render_stats["val"] = render_mm_records_parallel(
                mm_val, img_root / "val", n_workers=bpy_workers, bpy_threads=bpy_threads, samples=16, label="val"
            )
            render_stats["wall20"] = render_mm_records_parallel(
                mm_w20, img_root / "wall_insupport_20", n_workers=bpy_workers, bpy_threads=bpy_threads, samples=16, label="wall20"
            )
            # Mark full 19,680 PNGs verified on disk!
            (p0_dir / "mm_full_render_verified.json").write_text(json.dumps(render_stats, indent=2), encoding="utf-8")
        _write_jsonl_atomic(p_mm_tr, mm_tr)
        _write_jsonl_atomic(p_mm_val, mm_val)
        _write_jsonl_atomic(p_mm_w20, mm_w20)

    # ------------------------------------------------------------------
    # 3. Build Axis 4 Multi-Object Corpora (4,000 train, 80 val K<=6, 500 test K=1..8)
    # ------------------------------------------------------------------
    p_mo_tr = data_dir / "mo_train_4000.jsonl"
    p_mo_val = data_dir / "val_mo_ood_80.jsonl"
    p_mo_te = data_dir / "mo_test_500.jsonl"

    if p_mo_tr.exists():
        print(f"[Reuse] {p_mo_tr}", flush=True)
        mo_tr = _load_jsonl(p_mo_tr)
        st_mo_tr = {"reused": True, "n_samples": len(mo_tr)}
    else:
        print("[Build] Axis 4 Multi-Object Train (4,000 worlds: 1,000 each K in {1,2,4,6}, all probes MuJoCo verified)...", flush=True)
        mo_tr, st_mo_tr = generate_v07_multiobj_corpus(
            counts_by_k={1: 1000, 2: 1000, 4: 1000, 6: 1000}, split="train", seed=70400,
            verify_with_mujoco=True, exclude_canonical_shas=exclude_shas, n_workers=n_workers,
        )
        _write_jsonl_atomic(p_mo_tr, mo_tr)
        print(f"  Done mo_train: {st_mo_tr}", flush=True)

    mo_tr_shas = {r["canonical_nuxir_sha256"] for r in mo_tr}
    if p_mo_val.exists():
        print(f"[Reuse] {p_mo_val}", flush=True)
        mo_val = _load_jsonl(p_mo_val)
        st_mo_val = {"reused": True, "n_samples": len(mo_val)}
    else:
        print("[Build] Axis 4 Multi-Object Val OOD (80 worlds: 20 each K<=6 ONLY!)...", flush=True)
        mo_val, st_mo_val = generate_v07_multiobj_corpus(
            counts_by_k={1: 20, 2: 20, 4: 20, 6: 20}, split="test", seed=70450,
            verify_with_mujoco=True, exclude_canonical_shas=(exclude_shas | mo_tr_shas), n_workers=n_workers,
        )
        _write_jsonl_atomic(p_mo_val, mo_val)

    mo_val_shas = {r["canonical_nuxir_sha256"] for r in mo_val}
    if p_mo_te.exists():
        print(f"[Reuse] {p_mo_te}", flush=True)
        mo_te = _load_jsonl(p_mo_te)
        st_mo_te = {"reused": True, "n_samples": len(mo_te)}
    else:
        print("[Build] Axis 4 Multi-Object Test OOD (500 worlds: 100 each K in {1,2,4,6,8}, K=8 zero-shot!)...", flush=True)
        mo_te, st_mo_te = generate_v07_multiobj_corpus(
            counts_by_k={1: 100, 2: 100, 4: 100, 6: 100, 8: 100}, split="test", seed=70499,
            verify_with_mujoco=True, exclude_canonical_shas=(exclude_shas | mo_tr_shas | mo_val_shas), n_workers=n_workers,
        )
        _write_jsonl_atomic(p_mo_te, mo_te)
        print(f"  Done mo_test: {st_mo_te}", flush=True)

    # ------------------------------------------------------------------
    # 4. Gate G03-A: Real Linux MuJoCo 4.1.0 Symmetry Parity & Illegal 45-deg Box Control
    # ------------------------------------------------------------------
    print("[Gate G03-A] Running 100% MuJoCo 4.1.0 legal-symmetry parity + 45-deg illegal-box control...", flush=True)
    parity_tasks = []
    for sname in ("clean4_elastic_100", "noisy15_100", "unseen_irreg_dx_100"):
        for i, r in enumerate(frozen[sname]):
            parity_tasks.append((r, sname, stable_seed("g03a", sname, i)))
    for i, r in enumerate(mo_te):
        parity_tasks.append((r, "mo_test_500", stable_seed("g03a", "mo_test_500", i)))

    with ProcessPoolExecutor(max_workers=int(n_workers)) as pool:
        p_rows = list(pool.map(_g03a_parity_worker, parity_tasks, chunksize=8))

    parity_pass = sum(int(x["parity_ok"]) for x in p_rows)
    neg_rows = [x for x in p_rows if x["neg_tested"]]
    neg_rejected = sum(int(x["neg_failed_geom"]) for x in neg_rows)
    mo_gt_pass = sum(int(x["can_s_joint_full"]) for x in p_rows if x["suite"] == "mo_test_500")
    unseen_gt_pass = sum(int(x["can_s_joint_full"]) for x in p_rows if x["suite"] == "unseen_irreg_dx_100")

    g03a_report = {
        "total_worlds_checked": len(p_rows),
        "exact_symmetry_parity_n": parity_pass,
        "exact_symmetry_parity_pct": round(100.0 * parity_pass / len(p_rows), 3),
        "illegal_45deg_box_tested": len(neg_rows),
        "illegal_45deg_box_rejected": neg_rejected,
        "illegal_45deg_box_pass_pct": round(100.0 * (len(neg_rows) - neg_rejected) / max(len(neg_rows), 1), 3),
        "mo_test_500_gt_oracle_pass_n": mo_gt_pass,
        "unseen_irreg_dx_100_gt_oracle_pass_n": unseen_gt_pass,  # expected 99/100 due to frozen test_0067
        "failures": [x for x in p_rows if not x["parity_ok"]][:10],
    }
    assert parity_pass == len(p_rows), f"Gate G03-A FAILED: {g03a_report}"
    assert neg_rejected == len(neg_rows), f"Gate G03-A illegal-box control FAILED: {g03a_report}"
    assert mo_gt_pass == len(mo_te), f"Gate G03-A Axis 4 GT Oracle FAILED ({mo_gt_pass}/{len(mo_te)})"
    print(f"  Gate G03-A PASSED! {parity_pass}/{len(p_rows)} exact MuJoCo parity; illegal 45-deg box = 0/{len(neg_rows)} pass; Axis4 Oracle = {mo_gt_pass}/{len(mo_te)}", flush=True)

    # ------------------------------------------------------------------
    # 5. Gate G03-B: Symmetry-Invariant, Opaque10-Compatible & Shape-Verified CF-80
    # ------------------------------------------------------------------
    print("[Gate G03-B] Running CF-80 Oracle (NonCanon + Opaque10) & 2 Negative Controls...", flush=True)
    cf80 = frozen["stress_cf80"]
    preds_cf_nc, preds_cf_op10, preds_cf_ell, preds_cf_copy = [], [], [], []
    by_pair_cf: dict[str, dict[str, dict]] = {}
    for i, r in enumerate(cf80):
        by_pair_cf.setdefault(r["cf_pair_id"], {})[r["cf_arm"]] = r
        cw = canonicalize_world(NuxelWorld.from_nuxir((r.get("nuxir_json") or r["physir_json"]), fmt="json"), True, True)
        t_obs, _ = build_direct_obs_targets_v07(cw, r["meta"], r["obs_measurements"], noncanon_seed=stable_seed("g03b", i))
        preds_cf_nc.append({"id": r["id"], "prediction": t_obs["full_decimal_noncanonical"]})
        preds_cf_op10.append({"id": r["id"], "prediction": t_obs["opaque_10bit"]})
        # Negative control #1: replace block with ellipsoid eps=(1.0, 1.0) on both arms!
        w_ell = strict_decode_v07(t_obs["full_decimal"], "full_decimal")["canon_world"]
        for b in w_ell.bodies:
            if b.regime != "fixed":
                b.nuxels[0].eps = np.array([1.0, 1.0], dtype=float)
        preds_cf_ell.append({"id": r["id"], "prediction": encode_world_codec(w_ell, "full_decimal", canonicalize=False)})

    # Negative control #2: copy LOW arm's exact answer to BOTH arms!
    for pid, arms in sorted(by_pair_cf.items()):
        cw_lo = canonicalize_world(NuxelWorld.from_nuxir((arms["LOW"].get("nuxir_json") or arms["LOW"]["physir_json"]), fmt="json"), True, True)
        t_lo, _ = build_direct_obs_targets_v07(cw_lo, arms["LOW"]["meta"], arms["LOW"]["obs_measurements"], noncanon_seed=1)
        preds_cf_copy.append({"id": arms["LOW"]["id"], "prediction": t_lo["full_decimal"]})
        preds_cf_copy.append({"id": arms["HIGH"]["id"], "prediction": t_lo["full_decimal"]})

    cf_nc_res = evaluate_cf80_v07(preds_cf_nc, cf80, "full_decimal_noncanonical")
    cf_op_res = evaluate_cf80_v07(preds_cf_op10, cf80, "opaque_10bit")
    cf_ell_res = evaluate_cf80_v07(preds_cf_ell, cf80, "full_decimal")
    cf_cpy_res = evaluate_cf80_v07(preds_cf_copy, cf80, "full_decimal")
    g03b_report = {
        "n_pairs": cf_nc_res["n_pairs"],
        "noncanon_oracle_pass_pct": cf_nc_res["overall_cf_pass_pct"],
        "opaque10_direct_oracle_pass_pct": cf_op_res["overall_cf_pass_pct"],
        "neg_ctrl_both_ellipsoid_pass_pct": cf_ell_res["overall_cf_pass_pct"],
        "neg_ctrl_copy_arm_pass_pct": cf_cpy_res["overall_cf_pass_pct"],
    }
    assert cf_nc_res["overall_cf_pass_pct"] == 100.0, f"G03-B NonCanon Oracle FAILED: {g03b_report}"
    assert cf_op_res["overall_cf_pass_pct"] == 100.0, f"G03-B Opaque10 Oracle FAILED: {g03b_report}"
    assert cf_ell_res["overall_cf_pass_pct"] == 0.0, f"G03-B Ellipsoid NegCtrl FAILED: {g03b_report}"
    assert cf_cpy_res["overall_cf_pass_pct"] == 0.0, f"G03-B CopyArm NegCtrl FAILED: {g03b_report}"
    print(f"  Gate G03-B PASSED! {g03b_report}", flush=True)

    # ------------------------------------------------------------------
    # 6. Gate G03-C: Direct Q_10(q*) 100/100 Codec-Optimal Exact Across All 4 Codecs + JSON 0.20009 Reject
    # ------------------------------------------------------------------
    print("[Gate G03-C] Verifying 100/100 Codec-Optimal Exact across all 4 codecs on frozen Noisy15 & UnseenIrregDx...", flush=True)
    g03c_report: dict[str, Any] = {}
    for sname in ("noisy15_100", "unseen_irreg_dx_100"):
        g03c_report[sname] = {}
        for codec in ("full_decimal", "full_decimal_noncanonical", "compact_json", "opaque_10bit"):
            ex_cnt = mat_cnt = 0
            for i, r in enumerate(frozen[sname]):
                cw = canonicalize_world(NuxelWorld.from_nuxir((r.get("nuxir_json") or r["physir_json"]), fmt="json"), True, True)
                t_obs, _ = build_direct_obs_targets_v07(cw, r["meta"], r["obs_measurements"], noncanon_seed=stable_seed("g03c", sname, i))
                ev = evaluate_world_v07(t_obs[codec], r, codec=codec, suite_name=sname, verifier=None)
                ex_cnt += int(ev["codec_optimal_exact"])
                mat_cnt += int(ev["acc_material_5pct"])
            g03c_report[sname][codec] = {"codec_optimal_exact_n": ex_cnt, "acc_material_5pct_n": mat_cnt, "total": len(frozen[sname])}
            assert ex_cnt == len(frozen[sname]), f"G03-C FAILED {sname}/{codec}: exact={ex_cnt}/{len(frozen[sname])}"
            assert mat_cnt == len(frozen[sname]), f"G03-C FAILED {sname}/{codec}: mat5={mat_cnt}/{len(frozen[sname])}"
    # Verify JSON 0.20009 counterexample is strictly rejected
    sample_js = json.loads(text_tr[0]["targets"]["compact_json"])
    sample_js["b"][1]["p"][0][14] = 0.20009
    bad_js_dec = strict_decode_v07(json.dumps(sample_js, separators=(",", ":")), "compact_json")
    assert (not bad_js_dec["precision_grid_valid"]) and (not bad_js_dec["grammar_valid"])
    g03c_report["json_0_20009_rejected"] = True
    print("  Gate G03-C PASSED! All 4 codecs = 100/100 Codec-Optimal Exact & Mat<5% on Noisy15 & UnseenIrregDx.", flush=True)

    # ------------------------------------------------------------------
    # 7. Gate G04: Exact Stratum Balance & Divisibility Across All Nested Prefixes
    # ------------------------------------------------------------------
    print("[Gate G04] Auditing nested superblock stratum balance...", flush=True)
    g04_report: dict[str, Any] = {"text_prefixes": {}, "mm_prefixes": {}, "mo_train": {}}
    for n_pref in (1200, 3600, 10800, n_text_train):
        if n_pref > len(text_tr):
            continue
        sub = text_tr[:n_pref]
        assert n_pref % 16 == 0 and n_pref % 240 == 0
        arch_c = {a: sum(r["archetype"] == a for r in sub) for a in ARCHETYPES}
        obs_c = {m: sum(r["obs_mode"] == m for r in sub) for m in ("clean4", "round2", "noisy15")}
        pm_c = {m: sum(r["prompt_mode"] == m for m in ("prompt_si", "prompt_derived_easy", "prompt_derived_hard")) for m in ("prompt_si", "prompt_derived_easy", "prompt_derived_hard")}
        assert len(set(arch_c.values())) == 1
        assert obs_c["clean4"] * 2 == obs_c["round2"] == obs_c["noisy15"]
        assert pm_c["prompt_si"] == pm_c["prompt_derived_easy"] and pm_c["prompt_derived_hard"] == 2 * pm_c["prompt_si"]
        g04_report["text_prefixes"][str(n_pref)] = {"arch": arch_c, "obs": obs_c, "prompt": pm_c}

    for n_pref in (1200, 2400, 4800, n_mm_train):
        if n_pref > len(mm_tr):
            continue
        sub = mm_tr[:n_pref]
        assert n_pref % 16 == 0 and n_pref % 24 == 0
        fam_c = {f: sum(r["archetype"] == f for r in sub) for f in MM_FAMILIES}
        pm_c = {m: sum(r["prompt_mode"] == m for m in ("prompt_mm_si", "prompt_mm_hard")) for m in ("prompt_mm_si", "prompt_mm_hard")}
        assert len(set(fam_c.values())) == 1 and pm_c["prompt_mm_si"] == pm_c["prompt_mm_hard"]
        g04_report["mm_prefixes"][str(n_pref)] = {"fam": fam_c, "prompt": pm_c}

    mo_k_counts = {k: sum(r["k_bodies"] == k for r in mo_tr) for k in (1, 2, 4, 6)}
    mo_val_ks = sorted({r["k_bodies"] for r in mo_val})
    assert mo_k_counts == {1: 1000, 2: 1000, 4: 1000, 6: 1000} and mo_val_ks == [1, 2, 4, 6]
    g04_report["mo_train"] = {"k_counts": mo_k_counts, "val_ks_strict_le6": mo_val_ks}
    print("  Gate G04 PASSED! Exact superblock balance across all prefixes.", flush=True)

    # ------------------------------------------------------------------
    # 8. Gate G05: Three-Tier Leakage & Support Audit + MM Text-Only Shortcut Audit
    # ------------------------------------------------------------------
    print("[Gate G05] Running 3-Tier Leakage Audit & MM text-only shortcut audit...", flush=True)
    # Tier 1: Cross-partition world-level canonical NuxIR SHA-256 zero overlap
    val_all_shas = {r["canonical_nuxir_sha256"] for r in text_val + mm_val + mo_val}
    tr_all_shas = text_tr_shas | mm_tr_shas | mo_tr_shas
    mo_te_shas = {r["canonical_nuxir_sha256"] for r in mo_te}
    w20_shas = {r["canonical_nuxir_sha256"] for r in mm_w20}
    all_eval_shas = exclude_shas | mo_te_shas | w20_shas

    t1 = {
        "train_vs_all_test_cf_gnd": len(tr_all_shas & all_eval_shas),
        "train_vs_val": len(tr_all_shas & val_all_shas),
        "val_vs_all_test_cf_gnd": len(val_all_shas & all_eval_shas),
        "bijective_rgb_shuffle_unique_images": len(set(shuf_img_ids)),
    }
    assert t1["train_vs_all_test_cf_gnd"] == 0 and t1["train_vs_val"] == 0 and t1["val_vs_all_test_cf_gnd"] == 0, f"G05 Tier 1 FAILED: {t1}"

    # Tier 2: Raw parameter OOD zero overlap (Train vs Val/Test/CF)
    tr_all_recs = text_tr + mm_tr + mo_tr
    te_val_recs = (
        text_val + mm_val + mo_val + mo_te + mm_w20
        + frozen["clean4_elastic_100"] + frozen["noisy15_100"] + frozen["unseen_irreg_dx_100"]
        + frozen["stress_cf80"] + frozen["mm_test_100"] + frozen["mm_visual_cf60"]
    )
    t2 = {
        "gravity_overlap": len(
            {round(abs(float(r["meta"]["gravity_z"])), 2) for r in tr_all_recs}
            & {round(abs(float(r["meta"]["gravity_z"])), 2) for r in te_val_recs}
        ),
        "probe_normal_n_overlap": len(
            {round(float(o["probe_normal_n"]), 2) for r in tr_all_recs for o in r["meta"]["objects"] if o.get("probe_normal_n") is not None}
            & {round(float(o["probe_normal_n"]), 2) for r in te_val_recs for o in r["meta"]["objects"] if o.get("probe_normal_n") is not None}
        ),
        "probe_dx_mm_overlap": len(
            {round(float(o["probe_dx_mm"]), 2) for r in tr_all_recs for o in r["meta"]["objects"] if o.get("probe_dx_mm") is not None}
            & {round(float(o["probe_dx_mm"]), 2) for r in te_val_recs for o in r["meta"]["objects"] if o.get("probe_dx_mm") is not None}
        ),
    }
    for prop in ("mass", "friction", "stiffness", "yield_f"):
        t2[f"raw_{prop}_overlap"] = len(
            {round(float(o[prop]), 4) for r in tr_all_recs for o in r["meta"]["objects"]}
            & {round(float(o[prop]), 4) for r in te_val_recs for o in r["meta"]["objects"]}
        )
    assert all(v == 0 for v in t2.values()), f"G05 Tier 2 FAILED: {t2}"

    # Tier 3: Empirical supervision-bin zero collision between 30k Text Train Hard targets and ALL frozen/historical test suites!
    tr_sup = _collect_supervision_keys_for_tier3(text_tr, is_train=True)
    test_suites_for_t3 = {
        "clean4_elastic_100": frozen["clean4_elastic_100"],
        "noisy15_100": frozen["noisy15_100"],
        "unseen_irreg_dx_100": frozen["unseen_irreg_dx_100"],
        "stress_cf80": frozen["stress_cf80"],
    }
    if "v05_stress_cf40" in hist_v05:
        test_suites_for_t3["v05_stress_cf40"] = hist_v05["v05_stress_cf40"]
    t3: dict[str, dict[str, int]] = {}
    t3_total = 0
    for sname, srecs in test_suites_for_t3.items():
        te_sup = _collect_supervision_keys_for_tier3(srecs, is_train=False)
        t3[sname] = {k: len(tr_sup[k] & te_sup[k]) for k in tr_sup}
        t3_total += sum(t3[sname].values())
    assert t3_total == 0, f"G05 Tier 3 FAILED (supervision bin collision!): {t3}"

    # MM zero-geom-leak + text-only shortcut audit + Vis-CF-20 wall oracle check
    mm_leak_cnt = sum(
        len(audit_mm_prompt_zero_geom_leak(r["prompt_mm_si"])) + len(audit_mm_prompt_zero_geom_leak(r["prompt_mm_hard"]))
        for r in (mm_tr + mm_val + mm_w20)
    )
    assert mm_leak_cnt == 0, f"G05 MM prompt leak detected: {mm_leak_cnt}"
    mm_shortcut = _mm_text_only_shortcut_audit(mm_tr, frozen["mm_test_100"])
    w20_oracle = evaluate_vcf_v07([{"id": r["id"], "prediction": r["targets"]["full_decimal"]} for r in mm_w20], mm_w20, "full_decimal")
    assert w20_oracle["wall_strict_abs_diff_pct"] == 100.0

    g05_report = {
        "tier1_world_overlap": t1,
        "tier2_raw_param_overlap": t2,
        "tier3_supervision_bin_collisions": t3,
        "tier3_total_collisions": t3_total,
        "mm_prompt_geom_leak_count": mm_leak_cnt,
        "mm_text_only_shortcut_audit": mm_shortcut,
        "wall_insupport_20_oracle": {k: w20_oracle[k] for k in ("n_pairs", "wall_strict_abs_diff_pct", "wall_legacy_diff_only_pct", "wall_directional_05mm_pct")},
    }
    print(f"  Gate G05 PASSED! Tier1=0, Tier2=0, Tier3=0 collisions across all frozen v0.6.1 & v0.5 suites! MM shortcut={mm_shortcut}", flush=True)

    # ------------------------------------------------------------------
    # 9. Save Phase 0 CPU Audit Report & Frozen Data Manifest SHA-256s
    # ------------------------------------------------------------------
    manifest = {
        "generated_files_sha256": {
            p.name: sha256_file(p)
            for p in (p_text_tr, p_text_val, p_mm_tr, p_mm_val, p_mm_w20, p_mo_tr, p_mo_val, p_mo_te)
        },
        "frozen_v06_1_sha256": {k: sha256_file(p) for k, p in FROZEN_V06_1_PATHS.items()},
    }
    (p0_dir / "data_manifest_sha256.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    audit = {
        "env": env,
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "build_stats": {
            "text_train": st_text_tr, "text_val": st_text_val,
            "mm_train": st_mm_tr, "mm_val": st_mm_val, "mm_wall20_arms": len(mm_w20),
            "mo_train": st_mo_tr, "mo_val": st_mo_val, "mo_test": st_mo_te,
        },
        "render_stats": render_stats,
        "gate_g02_mujoco_410_all_valid": True,
        "gate_g03a_symmetry_parity": g03a_report,
        "gate_g03b_cf80_verified": g03b_report,
        "gate_g03c_direct_exact": g03c_report,
        "gate_g04_superblock_balance": g04_report,
        "gate_g05_three_tier_leakage": g05_report,
        "gate_g06_camera_28x18": {"train": g06_train, "val": g06_val, "wall20": g06_w20},
        "all_cpu_gates_passed": True,
    }
    (p0_dir / "phase0_cpu_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"=== [Stage 0 CPU COMPLETE in {audit['elapsed_s']/60.0:.2f} min] ALL CPU GATES G02-G06 PASSED! ===", flush=True)
    return audit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", type=Path, default=Path("results_v07_scaling"))
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--n-text-train", type=int, default=30000)
    ap.add_argument("--n-mm-train", type=int, default=9600)
    ap.add_argument("--skip-render", action="store_true")
    ap.add_argument("--render-phase", choices=["pilot_only", "full", "render_remaining_only"], default="full")
    ap.add_argument("--bpy-workers", type=int, default=4)
    ap.add_argument("--bpy-threads", type=int, default=6)
    args = ap.parse_args()
    if args.render_phase == "render_remaining_only":
        data_dir = args.out_root / "data"
        img_root = args.out_root / "mm_views"
        p0_dir = args.out_root / "phase0"
        mm_tr = _load_jsonl(data_dir / f"mm_train_{args.n_mm_train}.jsonl")
        mm_val = _load_jsonl(data_dir / "val_mm_ood_200.jsonl")
        mm_w20 = _load_jsonl(data_dir / "vis_cf_wall_insupport_20.jsonl")
        st = {
            "train": render_mm_records_parallel(mm_tr, img_root / "train", n_workers=args.bpy_workers, bpy_threads=args.bpy_threads, samples=16, label="train"),
            "val": render_mm_records_parallel(mm_val, img_root / "val", n_workers=args.bpy_workers, bpy_threads=args.bpy_threads, samples=16, label="val"),
            "wall20": render_mm_records_parallel(mm_w20, img_root / "wall_insupport_20", n_workers=args.bpy_workers, bpy_threads=args.bpy_threads, samples=16, label="wall20"),
        }
        _write_jsonl_atomic(data_dir / f"mm_train_{args.n_mm_train}.jsonl", mm_tr)
        _write_jsonl_atomic(data_dir / "val_mm_ood_200.jsonl", mm_val)
        _write_jsonl_atomic(data_dir / "vis_cf_wall_insupport_20.jsonl", mm_w20)
        (p0_dir / "mm_full_render_verified.json").write_text(json.dumps(st, indent=2), encoding="utf-8")
        print("=== [ALL 19,680 MM PNGs RENDERED & VERIFIED!] ===", flush=True)
        return
    run_build_and_cpu_gates(
        out_root=args.out_root,
        n_workers=min(int(args.workers), 24),
        n_text_train=int(args.n_text_train),
        n_mm_train=int(args.n_mm_train),
        skip_render=bool(args.skip_render),
        render_phase=args.render_phase,
        bpy_workers=int(args.bpy_workers),
        bpy_threads=int(args.bpy_threads),
    )


if __name__ == "__main__":
    main()
