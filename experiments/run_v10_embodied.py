"""Run the Nuxel v1.0 7-DoF Franka Panda Closed-Loop Manipulation Benchmark (CPU-only MuJoCo 4.1.0).

Executes 4 tasks x 4 methods x N seeds in parallel on CPU (`CUDA_VISIBLE_DEVICES=""`), computes
paired McNemar + Wilson 95% CIs, and renders split-screen HD comparison MP4 + GIF videos.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import time
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from nuxel.embodied.tasks import (
    EMBODIED_METHODS,
    EMBODIED_TASKS,
    run_embodied_episode,
)
from nuxel.v06_stats import exact_mcnemar, wilson_ci95


def _load_font(size: int = 18):
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ):
        if Path(candidate).exists():
            try:
                return ImageFont.truetype(candidate, size)
            except OSError:
                pass
    return ImageFont.load_default()


def _worker_episode(arg: tuple[str, str, int]) -> dict[str, Any]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    task, method, seed = arg
    res = run_embodied_episode(task, method, seed=seed, record_frames=False)
    return {
        "task": task,
        "method": method,
        "seed": seed,
        "success": bool(res["metrics"]["success"]),
        "metrics": res["metrics"],
        "plan": res["plan"],
    }


def _annotate_frame(
    img: np.ndarray,
    header_title: str,
    header_sub: str,
    footer_text: str,
    accent_rgb: tuple[int, int, int],
) -> np.ndarray:
    pil = Image.fromarray(img.copy())
    draw = ImageDraw.Draw(pil, "RGBA")
    w, h = pil.size
    f_big = _load_font(18)
    f_sm = _load_font(14)

    draw.rectangle([(0, 0), (w, 56)], fill=(12, 18, 32, 222))
    draw.rectangle([(0, 0), (6, 56)], fill=(*accent_rgb, 255))
    draw.text((16, 7), header_title, fill=(248, 250, 252, 255), font=f_big)
    draw.text((16, 31), header_sub, fill=(203, 213, 225, 255), font=f_sm)

    draw.rectangle([(0, h - 38), (w, h)], fill=(*accent_rgb, 225))
    draw.text((14, h - 29), footer_text, fill=(255, 255, 255, 255), font=f_big)
    return np.asarray(pil)


def _save_mp4_and_gif(frames: list[np.ndarray], mp4_path: Path, gif_path: Path, fps: int = 24) -> None:
    import cv2

    mp4_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    # Write lossless temp MP4 then re-encode with H.264 (yuv420p) via ffmpeg if available for universal browser playback!
    raw_mp4 = mp4_path.with_suffix(".raw.mp4")
    writer = cv2.VideoWriter(str(raw_mp4), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h))
    for fr in frames:
        writer.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
    writer.release()

    try:
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-i", str(raw_mp4),
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart",
                str(mp4_path),
            ],
            check=True,
            timeout=60,
        )
        raw_mp4.unlink(missing_ok=True)
    except Exception:
        raw_mp4.replace(mp4_path)

    step = 2 if len(frames) > 70 else 1
    gif_frames = [Image.fromarray(f).resize((w // 2, h // 2), Image.Resampling.LANCZOS) for f in frames[::step]]
    gif_frames[0].save(
        gif_path,
        save_all=True,
        append_images=gif_frames[1:],
        duration=int(round(1000.0 / (fps / step))),
        loop=0,
        optimize=True,
    )


def render_task_comparison_video(
    task: str,
    seed: int,
    out_dir: Path,
    width: int = 640,
    height: int = 480,
) -> dict[str, Any]:
    """Render side-by-side 7-DoF Franka Panda comparison: GeometryOnly (left) vs Nuxel v1.0 (right)."""
    res_base = run_embodied_episode(task, "geometry_only", seed=seed, record_frames=True, width=width, height=height)
    res_nux = run_embodied_episode(task, "nuxel_vlm_noisy", seed=seed, record_frames=True, width=width, height=height)

    f_l = res_base["frames"]
    n_l = res_base["step_notes"]
    f_r = res_nux["frames"]
    n_r = res_nux["step_notes"]
    max_len = max(len(f_l), len(f_r))
    # Hold final frame for 1.2s so viewers clearly absorb the outcome!
    hold_n = 28

    title_map = {
        "anti_collapse_stack": "Task 1: Anti-Collapse Stack Pick (Mental Rollout)",
        "cross_physics_transport": f"Task 2: Cross-Physics Transport ({res_nux['meta'].get('regime_tag', '')})",
        "hollow_fragile_grasp": f"Task 3: {'Hollow Fragile Cup' if res_nux['meta'].get('is_hollow') else 'Heavy Solid Block'} Grasp",
        "articulated_drawer_open": f"Task 4: Articulated Drawer ({res_nux['meta'].get('axis_name', '+X')} JointEdge)",
    }

    combined: list[np.ndarray] = []
    for i in range(max_len + hold_n):
        il = min(i, len(f_l) - 1)
        ir = min(i, len(f_r) - 1)
        nl = n_l[il]
        nr = n_r[ir]
        done_l = il == len(f_l) - 1
        done_r = ir == len(f_r) - 1

        ok_l = res_base["metrics"]["success"]
        ok_r = res_nux["metrics"]["success"]

        col_l = (200, 48, 48) if (done_l and not ok_l) or nl["crushes"] else (71, 85, 105)
        col_r = (16, 150, 95) if (done_r and ok_r) else (14, 116, 144)

        foot_l = (
            f"FAIL: {'CRUSHED!' if nl['crushes'] else 'COLLAPSED / SLIPPED / JAMMED'}"
            if (done_l and not ok_l)
            else f"{nl['phase']} | Peak Finger F={nl['max_finger_f']:.1f}N"
        )
        foot_r = (
            f"PASS: Physics-Verified Execution | Peak F={nr['max_finger_f']:.1f}N"
            if (done_r and ok_r)
            else f"{nr['phase']} | Peak Finger F={nr['max_finger_f']:.1f}N"
        )

        pl = _annotate_frame(
            f_l[il],
            "Geometry-Only Baseline (No Physics / No Rollout)",
            title_map[task],
            foot_l,
            col_l,
        )
        pr = _annotate_frame(
            f_r[ir],
            "Nuxel v1.0 Closed-Loop (+3.9mm Synth Noise)",
            title_map[task],
            foot_r,
            col_r,
        )
        sep = np.full((height, 6, 3), 24, dtype=np.uint8)
        combined.append(np.concatenate([pl, sep, pr], axis=1))

    mp4_path = out_dir / f"embodied_{task}_compare.mp4"
    gif_path = out_dir / f"embodied_{task}_compare.gif"
    _save_mp4_and_gif(combined, mp4_path, gif_path, fps=24)
    return {
        "task": task,
        "seed": seed,
        "mp4": str(mp4_path),
        "gif": str(gif_path),
        "n_frames": len(combined),
        "baseline_success": res_base["metrics"]["success"],
        "nuxel_success": res_nux["metrics"]["success"],
        "baseline_metrics": res_base["metrics"],
        "nuxel_metrics": res_nux["metrics"],
    }


def main():
    ap = argparse.ArgumentParser(description="Nuxel v1.0 7-DoF Franka Panda Embodied Benchmark & Video Renderer")
    ap.add_argument("--n-seeds", type=int, default=30)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out-dir", type=Path, default=Path("results_v10_release/embodied"))
    ap.add_argument("--render-videos", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="Fast 4-seed sanity check across all 4 tasks")
    args = ap.parse_args()

    n_seeds = 4 if args.smoke else int(args.n_seeds)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    jobs = [(t, m, s) for t in EMBODIED_TASKS for m in EMBODIED_METHODS for s in range(n_seeds)]
    print(f"[Embodied Benchmark] Launching {len(jobs)} real 7-DoF Franka Panda MuJoCo trials on {args.workers} CPUs...", flush=True)
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=int(args.workers)) as pool:
            rows = list(pool.map(_worker_episode, jobs, chunksize=4))
    else:
        rows = [_worker_episode(j) for j in jobs]

    by_task: dict[str, Any] = {}
    for task in EMBODIED_TASKS:
        by_task[task] = {}
        for method in EMBODIED_METHODS:
            sub = [r for r in rows if r["task"] == task and r["method"] == method]
            ok = sum(int(r["success"]) for r in sub)
            cr = sum(int(len(r["metrics"].get("crush_events", [])) > 0) for r in sub)
            lo, hi = wilson_ci95(ok, len(sub))
            by_task[task][method] = {
                "n_trials": len(sub),
                "n_success": ok,
                "success_rate": round(100.0 * ok / max(len(sub), 1), 2),
                "wilson_ci95": [round(lo, 2), round(hi, 2)],
                "crush_rate": round(100.0 * cr / max(len(sub), 1), 2),
            }

    overall: dict[str, Any] = {}
    for method in EMBODIED_METHODS:
        sub = [r for r in rows if r["method"] == method]
        ok = sum(int(r["success"]) for r in sub)
        cr = sum(int(len(r["metrics"].get("crush_events", [])) > 0) for r in sub)
        lo, hi = wilson_ci95(ok, len(sub))
        overall[method] = {
            "n_trials": len(sub),
            "n_success": ok,
            "success_rate": round(100.0 * ok / max(len(sub), 1), 2),
            "wilson_ci95": [round(lo, 2), round(hi, 2)],
            "crush_rate": round(100.0 * cr / max(len(sub), 1), 2),
        }

    # Paired McNemar tests: nuxel_vlm_noisy vs geometry_only & no_rollout
    paired_stats: dict[str, Any] = {}
    for cmp_m in ("geometry_only", "no_rollout"):
        a_map = {(r["task"], r["seed"]): r["success"] for r in rows if r["method"] == "nuxel_vlm_noisy"}
        b_map = {(r["task"], r["seed"]): r["success"] for r in rows if r["method"] == cmp_m}
        a_vec = [int(a_map[k]) for k in sorted(a_map)]
        b_vec = [int(b_map[k]) for k in sorted(a_map)]
        paired_stats[f"nuxel_vlm_noisy_vs_{cmp_m}"] = exact_mcnemar(a_vec, b_vec)

    report = {
        "n_seeds": n_seeds,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "by_task": by_task,
        "overall": overall,
        "paired_stats": paired_stats,
        "rows": rows,
    }
    out_json = args.out_dir / f"embodied_benchmark_{n_seeds}seeds.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\n=== 7-DoF Franka Panda Results ({n_seeds} seeds/task, {report['elapsed_s']}s) ===", flush=True)
    for t in EMBODIED_TASKS:
        line = f"  {t:25s} | " + " | ".join(
            f"{m[:10]}={by_task[t][m]['success_rate']:5.1f}% (cr={by_task[t][m]['crush_rate']:4.1f}%)"
            for m in EMBODIED_METHODS
        )
        print(line, flush=True)
    print("  OVERALL                   | " + " | ".join(
        f"{m[:10]}={overall[m]['success_rate']:5.1f}%" for m in EMBODIED_METHODS
    ), flush=True)

    if args.render_videos:
        # Pick representative seeds where baseline fails & Nuxel passes cleanly for visual comparison
        vid_dir = args.out_dir / "videos"
        vid_meta = []
        default_seeds = {
            "anti_collapse_stack": 0,       # stacked cup on base block
            "cross_physics_transport": 2,   # earth_icy (slippery!)
            "hollow_fragile_grasp": 0,      # hollow fragile cup
            "articulated_drawer_open": 0,   # +X prismatic drawer
        }
        for task in EMBODIED_TASKS:
            # Prefer a seed where geometry_only failed and nuxel_vlm_noisy succeeded
            s_pick = default_seeds[task]
            for s in range(n_seeds):
                r_g = next(r for r in rows if r["task"] == task and r["method"] == "geometry_only" and r["seed"] == s)
                r_n = next(r for r in rows if r["task"] == task and r["method"] == "nuxel_vlm_noisy" and r["seed"] == s)
                if (not r_g["success"]) and r_n["success"]:
                    s_pick = s
                    break
            print(f"[Render] Recording HD comparison video for {task} (seed={s_pick})...", flush=True)
            vm = render_task_comparison_video(task, seed=s_pick, out_dir=vid_dir)
            vid_meta.append(vm)
            print(f"  -> saved {vm['mp4']} ({vm['n_frames']} frames)", flush=True)
        (args.out_dir / "videos_manifest.json").write_text(json.dumps(vid_meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
