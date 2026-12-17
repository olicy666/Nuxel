"""Nuxel-Bench v1.0: Open, Zero-Leakage Physical AI Representation Benchmark Suite.

Clean public facade isolating research evaluation suites from the lightweight `nuxel` core SDK.
Covers 4 evaluation tracks:
  1. `text-ood`: Noisy non-divisible physics arithmetic, CF-80 counterfactuals, and discrete vs decimal codecs.
  2. `multimodal`: Dual-view RGB -> Nuxel 3D millimeter geometry, hollowness, and RGB-Shuffle grounding.
  3. `multiobj`: Cluttered K=1..6 -> zero-shot K=8/10 articulated multi-object extrapolation.
  4. `embodied`: 7-DoF Panda-style arm closed-loop manipulation (480 MuJoCo trials across 4 physics tasks).
"""

from __future__ import annotations

from nuxel.embodied.tasks import EMBODIED_METHODS, EMBODIED_TASKS, evaluate_embodied_benchmark
from nuxel.v07_eval import (
    evaluate_cf80_v07,
    evaluate_grounding_v07,
    evaluate_mm_world_v07,
    evaluate_vcf_v07,
    evaluate_world_v07,
    strict_decode_v07,
)

BENCHMARK_TRACKS = {
    "text-ood": "Noisy non-divisible OOD physics inversion + CF-80 counterfactual pairs (100/80 worlds)",
    "multimodal": "Dual-view 448x448 RGB -> Nuxel 3D localization + Vis-CF-60 + RGB-Shuffle/Binding-Swap",
    "multiobj": "Cluttered tabletop K=1..6 -> zero-shot K=8/10 stacking + articulated drawer extrapolation",
    "embodied": "7-DoF Panda-style arm closed-loop manipulation in MuJoCo 4.1.0 (4 tasks x 30 seeds)",
}

__all__ = [
    "BENCHMARK_TRACKS",
    "EMBODIED_TASKS",
    "EMBODIED_METHODS",
    "evaluate_embodied_benchmark",
    "strict_decode_v07",
    "evaluate_world_v07",
    "evaluate_cf80_v07",
    "evaluate_mm_world_v07",
    "evaluate_vcf_v07",
    "evaluate_grounding_v07",
]
