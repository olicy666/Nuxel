"""Shared statistical, deterministic-seeding, and provenance utilities for Physel-3D v0.6."""

from __future__ import annotations

import hashlib
import math
import platform
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.stats import binomtest, chi2, norm


def stable_seed(*parts: Any) -> int:
    """Cross-process deterministic 31-bit integer seed derived from SHA-256 (never Python hash())."""
    h = hashlib.sha256()
    for p in parts:
        h.update(str(p).encode("utf-8"))
        h.update(b"\x1f")
    return int.from_bytes(h.digest()[:4], "big") & 0x7FFFFFFF


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def runtime_metadata(require_mujoco_410: bool = False) -> dict[str, Any]:
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "executable": sys.executable,
    }
    try:
        import mujoco
        info["mujoco_version"] = str(mujoco.__version__)
        if require_mujoco_410 and str(mujoco.__version__) != "4.1.0":
            raise RuntimeError(f"Expected MuJoCo 4.1.0, got {mujoco.__version__}")
    except ImportError as exc:
        if require_mujoco_410:
            raise RuntimeError("MuJoCo 4.1.0 is strictly required (no analytical fallback)") from exc
        info["mujoco_version"] = None
    try:
        import torch
        info["torch_version"] = str(torch.__version__)
    except ImportError:
        info["torch_version"] = None
    try:
        import transformers
        info["transformers_version"] = str(transformers.__version__)
    except ImportError:
        info["transformers_version"] = None
    try:
        import peft
        info["peft_version"] = str(peft.__version__)
    except ImportError:
        info["peft_version"] = None
    return info


def wilson_ci95(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Boundary-safe approximate Wilson score confidence interval (in %) for k independent successes out of n."""
    if n <= 0:
        return (0.0, 0.0)
    z = float(norm.ppf(1.0 - alpha / 2.0))
    p = float(k) / float(n)
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (100.0 * max(0.0, center - half), 100.0 * min(1.0, center + half))


def exact_mcnemar(a_ok: Sequence[bool], b_ok: Sequence[bool]) -> dict[str, Any]:
    """Exact two-sided binomial McNemar test + Newcombe (1998) Method 10 approximate paired-proportion CI (in pp).

    Note: The Newcombe-style score CI uses a continuity-corrected phi correlation estimate and is an
    approximate confidence interval rather than an exact inversion of the discrete binomial McNemar test.
    """
    a = np.asarray(a_ok, dtype=bool)
    b = np.asarray(b_ok, dtype=bool)
    assert len(a) == len(b) and len(a) > 0
    n = int(len(a))
    n11 = int(np.sum(a & b))
    n10 = int(np.sum(a & (~b)))  # A wins, B loses
    n01 = int(np.sum((~a) & b))  # B wins, A loses
    n00 = int(np.sum((~a) & (~b)))
    disc = n10 + n01
    p_val = 1.0 if disc == 0 else float(binomtest(min(n10, n01), disc, 0.5, alternative="two-sided").pvalue)
    diff_pp = 100.0 * float(n10 - n01) / float(n)

    # Newcombe (1998) Method 10 boundary-safe paired difference CI
    z = float(norm.ppf(0.975))
    l1, u1 = [x / 100.0 for x in wilson_ci95(n11 + n10, n)]
    l2, u2 = [x / 100.0 for x in wilson_ci95(n11 + n01, n)]
    p1 = (n11 + n10) / n
    p2 = (n11 + n01) / n
    if n11 + n10 in (0, n) or n11 + n01 in (0, n):
        phi = 0.0
    else:
        num = (n11 * n00 - n10 * n01)
        if num > 0:
            num = max(0.0, num - n / 2.0)
        elif num < 0:
            num = min(0.0, num + n / 2.0)
        denom = math.sqrt((n11 + n10) * (n01 + n00) * (n11 + n01) * (n10 + n00))
        phi = num / max(denom, 1e-12)
    dl = math.sqrt(max(0.0, (p1 - l1) ** 2 - 2.0 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2))
    du = math.sqrt(max(0.0, (p2 - l2) ** 2 - 2.0 * phi * (p2 - l2) * (u1 - p1) + (u1 - p1) ** 2))
    ci_lo = 100.0 * max(-1.0, (p1 - p2) - dl)
    ci_hi = 100.0 * min(1.0, (p1 - p2) + du)
    return {
        "n": n,
        "a_wins_only": n10,
        "b_wins_only": n01,
        "both_pass": n11,
        "both_fail": n00,
        "diff_pp": diff_pp,
        "newcombe_ci95_pp": [round(ci_lo, 4), round(ci_hi, 4)],
        "mcnemar_exact_p": p_val,
    }


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Step-down Holm-Bonferroni FWER adjusted p-values preserving input order."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(p_values[idx]) * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def paired_bootstrap_ci(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    strata: Sequence[str] | None = None,
    clusters: Sequence[str] | None = None,
    n_boot: int = 10000,
    seed: int = 202606,
    scale: float = 1.0,
) -> dict[str, Any]:
    """Stratified or clustered paired-difference bootstrap 95% CI (A - B)."""
    a = np.asarray(vals_a, dtype=float)
    b = np.asarray(vals_b, dtype=float)
    assert len(a) == len(b) and len(a) > 0
    diffs = (a - b) * float(scale)

    if clusters is not None:
        cl_arr = np.asarray(clusters)
        uniq = list(dict.fromkeys(cl_arr.tolist()))
        unit_sums = np.array([float(np.sum(diffs[cl_arr == c])) for c in uniq], dtype=float)
        unit_sizes = np.array([int(np.sum(cl_arr == c)) for c in uniq], dtype=float)
        unit_strata = (
            [str(strata[int(np.where(cl_arr == c)[0][0])]) for c in uniq]
            if strata is not None
            else None
        )
    else:
        unit_sums = diffs
        unit_sizes = np.ones(len(diffs), dtype=float)
        unit_strata = [str(s) for s in strata] if strata is not None else None

    n_units = len(unit_sums)
    rng = np.random.default_rng(seed)
    if unit_strata is None:
        idx = rng.integers(0, n_units, size=(n_boot, n_units))
        boot = np.sum(unit_sums[idx], axis=1) / np.sum(unit_sizes[idx], axis=1)
    else:
        st_arr = np.asarray(unit_strata)
        uniq_s = list(dict.fromkeys(unit_strata))
        tot_num = np.zeros(n_boot, dtype=float)
        tot_den = np.zeros(n_boot, dtype=float)
        for s in uniq_s:
            m = st_arr == s
            s_sums = unit_sums[m]
            s_sizes = unit_sizes[m]
            k_s = len(s_sums)
            idx = rng.integers(0, k_s, size=(n_boot, k_s))
            tot_num += np.sum(s_sums[idx], axis=1)
            tot_den += np.sum(s_sizes[idx], axis=1)
        boot = tot_num / tot_den

    lo, hi = np.percentile(boot, [2.5, 97.5])
    mean_diff = float(np.mean(diffs))
    return {
        "n_units": int(n_units),
        "n_obs": int(len(diffs)),
        "mean_diff": mean_diff,
        "ci95": [float(lo), float(hi)],
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
    }


def cluster_bootstrap_mean_ci95(
    vals: Sequence[float],
    clusters: Sequence[str],
    strata: Sequence[str] | None = None,
    n_boot: int = 10000,
    seed: int = 202606,
) -> dict[str, Any]:
    """Stratified case-weighted cluster-resampled percentile bootstrap 95% CI (exact ratio estimator for unequal cluster sizes).

    Preserves all observations within each sampled cluster and computes
    `sum(n_c * mean_c) / sum(n_c)`, matching the case-level estimand even when
    twin clusters (size 2) and singleton clusters (size 1) are combined (closes P1-R2-2!).
    Also provides a boundary-safe cluster-level Wilson 95% CI for zero/all-event cases (G07).
    """
    arr = np.asarray(vals, dtype=float)
    cl_arr = np.asarray(clusters)
    assert len(arr) == len(cl_arr) and len(arr) > 0
    uniq = list(dict.fromkeys(cl_arr.tolist()))
    cl_sums = np.array([float(np.sum(arr[cl_arr == c])) for c in uniq], dtype=float)
    cl_sizes = np.array([int(np.sum(cl_arr == c)) for c in uniq], dtype=float)
    cl_strata = (
        [str(strata[int(np.where(cl_arr == c)[0][0])]) for c in uniq]
        if strata is not None
        else None
    )
    n_cl = len(uniq)
    rng = np.random.default_rng(seed)

    if cl_strata is None:
        idx = rng.integers(0, n_cl, size=(n_boot, n_cl))
        boot = np.sum(cl_sums[idx], axis=1) / np.sum(cl_sizes[idx], axis=1)
    else:
        st_arr = np.asarray(cl_strata)
        uniq_s = list(dict.fromkeys(cl_strata))
        tot_num = np.zeros(n_boot, dtype=float)
        tot_den = np.zeros(n_boot, dtype=float)
        for s in uniq_s:
            m = st_arr == s
            s_sums = cl_sums[m]
            s_sizes = cl_sizes[m]
            k_s = len(s_sums)
            idx = rng.integers(0, k_s, size=(n_boot, k_s))
            tot_num += np.sum(s_sums[idx], axis=1)
            tot_den += np.sum(s_sizes[idx], axis=1)
        boot = tot_num / tot_den

    lo, hi = np.percentile(boot, [2.5, 97.5])
    # Boundary-safe cluster-level Wilson reference when values represent 0/100 percentages
    is_pct_binary = bool(np.all((np.abs(arr) < 1e-9) | (np.abs(arr - 100.0) < 1e-9)))
    cl_wilson = None
    if is_pct_binary:
        cl_any = int(np.sum(cl_sums > 1e-9))
        cl_wilson = list(wilson_ci95(cl_any, n_cl))
    return {
        "n_clusters": int(n_cl),
        "n_obs": int(len(arr)),
        "mean": float(np.mean(arr)),
        "boot_mean": float(np.mean(boot)),
        "ci95": [float(lo), float(hi)],
        "boundary_safe_cluster_wilson95": cl_wilson,
    }


def chi2_threshold(df: int, confidence: float = 0.999) -> float:
    return float(chi2.ppf(confidence, df=max(1, int(df))))
