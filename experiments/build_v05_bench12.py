"""Phase 0 Builder, Gates 07-09 Auditor, & Parallel Blender 5.0.1 Cycles Renderer for Bench 12 (Multimodal RGB -> Physel-3D)."""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import time
from pathlib import Path

from physel3d.v05_multimodal import (
    audit_mm_camera_projections,
    audit_mm_prompt_zero_geom_leak,
    build_mm_grounding_interventions,
    compute_hollow_constant_baselines,
    generate_v05_mm_corpus,
    generate_v05_visual_cf24,
    render_mm_world_views_bpy,
)
from physel3d.world import PhyselWorld


def _write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


def _render_worker(task: tuple[str, str, dict, str, list[str], int]) -> tuple[str, dict[str, str]]:
    rec_id, physir_json, meta, rgb_root_str, view_names, samples = task
    w = PhyselWorld.from_physir(physir_json, fmt="json")
    out_paths = {v: str(Path(rgb_root_str) / f"{rec_id}_{v}.png") for v in view_names}
    # Skip if already rendered cleanly
    if all(Path(p).exists() and Path(p).stat().st_size > 2000 for p in out_paths.values()):
        return rec_id, out_paths
    render_mm_world_views_bpy(w, meta, out_paths, samples=samples)
    return rec_id, out_paths


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="results_v05_mm")
    parser.add_argument("--n-train", type=int, default=1200)
    parser.add_argument("--n-test", type=int, default=48)
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--no-mujoco", action="store_true")
    parser.add_argument("--skip-render", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rgb_dir = out_dir / "rgb_corpus"
    rgb_dir.mkdir(parents=True, exist_ok=True)
    verify_mj = not args.no_mujoco

    print(f"1. Generating decorrelated Bench 12 train corpus (N={args.n_train})...", flush=True)
    tr_recs, st_tr = generate_v05_mm_corpus(args.n_train, split="train", seed=202661, verify_with_mujoco=verify_mj)
    tr_hashes = {r["world_hash"] for r in tr_recs}

    print(f"2. Generating decorrelated Bench 12 OOD test corpus (N={args.n_test})...", flush=True)
    te_recs, st_te = generate_v05_mm_corpus(args.n_test, split="test", seed=202669, verify_with_mujoco=verify_mj, exclude_hashes=tr_hashes)

    print("3. Generating 24 Byte-Identical-Text Visual Counterfactual pairs (48 arms) + 3 grounding interventions...", flush=True)
    vcf24 = generate_v05_visual_cf24(seed=202664, verify_with_mujoco=verify_mj)
    grounding = build_mm_grounding_interventions(te_recs, seed=202668)

    # Gate 07: Verify 0 text-geometry leaks, 0 material/gravity overlap, and exact SHA256 text identity on all 24 Visual CF pairs!
    geom_leaks = sum(len(audit_mm_prompt_zero_geom_leak(r["prompt_mm_si"])) + len(audit_mm_prompt_zero_geom_leak(r["prompt_mm_hard"])) for r in tr_recs + te_recs + vcf24)
    assert geom_leaks == 0, f"Gate 07 FAILED: {geom_leaks} geometry leaks in prompts"

    vcf_pairs = {}
    for r in vcf24:
        vcf_pairs.setdefault(r["cf_pair_id"], {})[r["cf_arm"]] = r
    assert len(vcf_pairs) == 24
    for pid, arms in vcf_pairs.items():
        assert arms["A"]["prompt_mm_si_sha256"] == arms["B"]["prompt_mm_si_sha256"], f"Gate 07 FAILED SI SHA256 on {pid}"
        assert arms["A"]["prompt_mm_hard_sha256"] == arms["B"]["prompt_mm_hard_sha256"], f"Gate 07 FAILED Hard SHA256 on {pid}"
        assert arms["A"]["world_hash"] != arms["B"]["world_hash"], f"Gate 07 FAILED identical GT worlds on {pid}"

    # Verify strict 0 overlap on gravities & all 4 material properties between train and test+vcf24
    tr_g = {round(abs(r["meta"]["gravity_z"]), 2) for r in tr_recs}
    te_g = {round(abs(r["meta"]["gravity_z"]), 2) for r in te_recs + vcf24}
    assert tr_g.isdisjoint(te_g), "Bench 12 gravity overlap!"
    for prop in ("mass", "friction", "stiffness", "yield_f"):
        assert {o[prop] for r in tr_recs for o in r["meta"]["objects"]}.isdisjoint(
            {o[prop] for r in te_recs + vcf24 for o in r["meta"]["objects"]}
        ), f"Bench 12 {prop} overlap!"

    # Gate 08: Full-corpus analytical 3D vertex projection & 0-clipping check BEFORE rendering!
    print("4. Running Gate 08 analytical full-corpus camera projection & 0-clipping audit...", flush=True)
    cam_audit = audit_mm_camera_projections(tr_recs + te_recs + vcf24)
    print("  Camera Audit:", json.dumps(cam_audit), flush=True)
    assert cam_audit["view1_table_clipped_worlds"] == 0, f"Gate 08 FAILED: View 1 table clipping = {cam_audit}"
    assert cam_audit["view1_dyn_clipped_worlds"] == 0, f"Gate 08 FAILED: View 1 dyn clipping = {cam_audit}"
    assert cam_audit["view2_dyn_clipped_worlds"] == 0, f"Gate 08 FAILED: View 2 dyn clipping = {cam_audit}"

    # Gate 09: Hollow constant-wall diagnostic baselines
    hollow_baselines = compute_hollow_constant_baselines(te_recs)
    print("  Gate 09 Hollow Baselines:", json.dumps(hollow_baselines), flush=True)

    # Render RGB corpus in parallel via real Blender 5.0.1 Cycles CPU!
    render_time_s = 0.0
    if not args.skip_render:
        t0 = time.perf_counter()
        tasks = []
        for r in tr_recs + te_recs + vcf24:
            tasks.append((r["id"], r["physir_json"], r["meta"], str(rgb_dir), ["oblique_full", "topdown_zoom"], args.samples))
        for r in grounding["color_perm"]:
            tasks.append((r["id"], r["physir_json"], r["meta"], str(rgb_dir), ["oblique_full", "topdown_zoom"], args.samples))
        print(f"5. Rendering {len(tasks)} worlds ({len(tasks)*2} calibrated 448x448 Cycles PNGs) across {args.workers} Blender workers...", flush=True)
        path_map = {}
        with cf.ProcessPoolExecutor(max_workers=args.workers) as ex:
            done = 0
            for rec_id, out_p in ex.map(_render_worker, tasks):
                path_map[rec_id] = out_p
                done += 1
                if done % 200 == 0 or done == len(tasks):
                    print(f"  Rendered {done}/{len(tasks)} worlds ({time.perf_counter()-t0:.1f}s)...", flush=True)
        render_time_s = time.perf_counter() - t0
        for r in tr_recs + te_recs + vcf24 + grounding["color_perm"]:
            r["images"] = path_map[r["id"]]
        for r in grounding["rgb_shuffle"]:
            r["images"] = path_map[r["image_source_id"]]
        for r in grounding["binding_swap"]:
            r["images"] = path_map[r["image_source_id"]]
    else:
        for r in tr_recs + te_recs + vcf24 + grounding["color_perm"]:
            r["images"] = {v: str(rgb_dir / f"{r['id']}_{v}.png") for v in ("oblique_full", "topdown_zoom")}
        for r in grounding["rgb_shuffle"]:
            r["images"] = {v: str(rgb_dir / f"{r['image_source_id']}_{v}.png") for v in ("oblique_full", "topdown_zoom")}
        for r in grounding["binding_swap"]:
            r["images"] = {v: str(rgb_dir / f"{r['image_source_id']}_{v}.png") for v in ("oblique_full", "topdown_zoom")}

    _write_jsonl(out_dir / "mm_train.jsonl", tr_recs)
    _write_jsonl(out_dir / "mm_test.jsonl", te_recs)
    _write_jsonl(out_dir / "mm_visual_cf24.jsonl", vcf24)
    for gname, grecs in grounding.items():
        _write_jsonl(out_dir / f"mm_gnd_{gname}.jsonl", grecs)

    audit = {
        "n_train": len(tr_recs),
        "n_test": len(te_recs),
        "n_visual_cf_pairs": len(vcf_pairs),
        "train_stats": st_tr,
        "test_stats": st_te,
        "gate07_zero_geom_leaks": geom_leaks == 0,
        "gate07_vcf24_identical_sha256": True,
        "gate08_camera_projection_audit": cam_audit,
        "gate09_hollow_constant_baselines": hollow_baselines,
        "render_time_s": round(render_time_s, 1),
    }
    (out_dir / "phase0_bench12_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print("\n=== BENCH 12 PHASE 0 GATES 07-09 PASSED 100% ===", flush=True)


if __name__ == "__main__":
    main()
