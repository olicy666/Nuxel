"""CLI runner for Nuxel-Bench v1.0 (`python -m benchmarks.nuxel_bench`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import BENCHMARK_TRACKS, evaluate_embodied_benchmark
from nuxel.embodied.tasks import EMBODIED_METHODS, EMBODIED_TASKS


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="nuxel-bench", description="Nuxel-Bench v1.0 Evaluation Suite")
    ap.add_argument("--list", action="store_true", help="List available benchmark tracks")
    ap.add_argument("--track", choices=("embodied",), default=None, help="Run a self-contained benchmark track")
    ap.add_argument("--n-seeds", type=int, default=10)
    ap.add_argument("--output", type=Path, default=None)
    args = ap.parse_args(argv)

    if args.list or args.track is None:
        print("=== Nuxel-Bench v1.0 Tracks ===")
        for k, desc in BENCHMARK_TRACKS.items():
            print(f"  - {k:12s}: {desc}")
        return 0

    if args.track == "embodied":
        res = evaluate_embodied_benchmark(tasks=EMBODIED_TASKS, methods=EMBODIED_METHODS, n_seeds=int(args.n_seeds))
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(json.dumps({"overall": res["overall"], "by_task": res["by_task"]}, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
