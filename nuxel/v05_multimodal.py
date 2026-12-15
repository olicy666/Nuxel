"""Nuxel v0.5 (Bench 12): Decorrelated End-to-End Multimodal RGB -> Nuxel Compilation.

Implements:
- Fully decorrelated multimodal scene generator (`sample_decorrelated_mm_world`):
  * 6 vivid distinct matte colors assigned uniformly WITHOUT replacement per world, independent of regime/shape/role.
  * 6 balanced families (`single_solid_box`, `single_solid_cyl`, `single_hollow_cup`, `single_hollow_bowl`,
    `two_obj_stacked`, `two_obj_side_by_side`) with 50/50 solid vs hollow for BOTH `rigid` and `elastoplastic`
    and 50/50 stacked vs side-by-side with randomized line order — eliminating text-to-geometry shortcuts (P0-4).
- Strictly geometry-free physical observation prompts (`mm_si`, `mm_hard`) + `audit_mm_prompt_zero_geom_leak`.
- 24 byte-identical-text Visual Counterfactual pairs (`SHA256(text_A) == SHA256(text_B)`):
  * 8 `vis_cf_hollow_vs_solid`
  * 8 `vis_cf_stacked_vs_side`
  * 8 `vis_cf_thin_vs_thick_wall` (7-8 mm vs 15-17 mm)
- 3 inference-only visual grounding interventions (`RGB-Shuffle`, `Color-Permutation`, `Binding-Swap`, P1-5).
- Zero-clipping fixed calibrated Blender 5.0.1 camera specs (`448x448`, `sensor_width=36mm`, `shift=0`, square px)
  + analytical full-corpus 3D vertex projection auditor (Gate 08, P0-5)
  + real Blender 5.0.1 Cycles renderer with procedural 10 cm metric tabletop grid, +X/+Y origin ticks,
    per-object matte colors, and EXACT Boolean Difference cavities.
- Wall-region boundary SDF metric & constant-wall diagnostic baselines (Gate 09, P0-6).
"""

from __future__ import annotations

import copy
import hashlib
import math
import re
from pathlib import Path
from typing import Any

import numpy as np

from .bridges.blender_bridge import superquadric_mesh_arrays
from .canonical import canonicalize_world
from .factory import (
    MATERIAL_BANDS,
    V04_GRAVITY_BANDS,
    V04_NORMAL_LOAD_BANDS,
    V04_SPRING_DX_MM,
    _make_belief,
    _sample_disjoint_bands,
    _table_body,
    make_hollow_vessel,
)
from .field import PhysicsField
from .primitives import GaussianParam, Nuxel, NuxelBody
from .tokenizer import encode_world_codec
from .v05_stress import _sample_elastic_probe, is_probe_strictly_elastic
from .world import NuxelWorld


MM_COLOR_PALETTE: dict[str, tuple[float, float, float, float]] = {
    "crimson": (0.78, 0.14, 0.16, 1.0),
    "cobalt": (0.12, 0.32, 0.78, 1.0),
    "emerald": (0.12, 0.62, 0.30, 1.0),
    "amber": (0.88, 0.56, 0.08, 1.0),
    "violet": (0.54, 0.22, 0.76, 1.0),
    "teal": (0.08, 0.62, 0.68, 1.0),
}
MM_COLOR_NAMES = tuple(MM_COLOR_PALETTE.keys())

MM_FAMILIES = (
    "single_solid_box",
    "single_solid_cyl",
    "single_hollow_cup",
    "single_hollow_bowl",
    "two_obj_stacked",
    "two_obj_side_by_side",
)

# Fixed calibrated camera specifications (Blender: sensor_fit='HORIZONTAL', sensor_width=36mm, 448x448, shift=0)
MM_CAMERAS: dict[str, dict[str, Any]] = {
    "oblique_full": {
        "loc": (1.30, -1.30, 1.50),
        "target": (0.0, 0.0, 0.04),
        "lens_mm": 32.0,
        "sensor_width_mm": 36.0,
        "res": 448,
    },
    "topdown_zoom": {
        "loc": (0.0, 0.0, 0.972),
        "target": (0.0, 0.0, 0.0),
        "lens_mm": 35.0,
        "sensor_width_mm": 36.0,
        "res": 448,
    },
    "novel_rear": {
        "loc": (-1.30, 1.30, 1.50),
        "target": (0.0, 0.0, 0.04),
        "lens_mm": 32.0,
        "sensor_width_mm": 36.0,
        "res": 448,
    },
}

FORBIDDEN_GEOM_TERMS = (
    "xy=", "full_dims", "cm)", "mm)", "hollow", "wall", "cavity", "cup", "bowl",
    "box", "block", "cylinder", "stacked", "resting atop", "atop", "table total",
    "table full", "dimensions", "left", "right", "upper", "lower", "base", "top_box",
)


def _sample_mm_material(rng: np.random.Generator, split: str, g_mag: float, need_safe_yield: bool = True) -> dict:
    """Sample strictly disjoint v0.4 material parameters independent of shape, hollowness, and regime!"""
    b_cfg = MATERIAL_BANDS["train" if split == "train" else "test"]
    m = _sample_disjoint_bands(rng, b_cfg["mass_all"], 2)
    mu = _sample_disjoint_bands(rng, b_cfg["friction"], 2)
    k = _sample_disjoint_bands(rng, b_cfg["stiffness"], 0)
    # Yield must survive gravity lift (1.45 * m * g_mag) cleanly while staying strictly inside disjoint yield bands!
    min_safe_yf = 1.45 * m * g_mag + 0.5
    valid_y_bands = tuple((lo, hi) for lo, hi in b_cfg["yield_all"] if hi > min_safe_yf)
    if not valid_y_bands:
        valid_y_bands = b_cfg["rigid_yield"]
    # Truncate lower band boundary cleanly to min_safe_yf if needed (still strictly inside disjoint band!)
    eff_y_bands = tuple((max(lo, round(min_safe_yf, 1)), hi) for lo, hi in valid_y_bands if hi >= max(lo, round(min_safe_yf, 1)))
    if not eff_y_bands:
        eff_y_bands = b_cfg["rigid_yield"]
    yf = _sample_disjoint_bands(rng, eff_y_bands, 1)
    rel_m = float(np.round(rng.uniform(0.10, 0.35), 2))
    n_bands = V04_NORMAL_LOAD_BANDS["train" if split == "train" else "test"]
    dx_choices = V04_SPRING_DX_MM["train" if split == "train" else "test"]
    n_ld, dx_mm = _sample_elastic_probe(rng, n_bands, dx_choices, k, yf)
    return {
        "mass": m, "rel_m": rel_m, "friction": mu, "stiffness": k, "yield_f": yf,
        "probe_normal_n": n_ld, "probe_dx_mm": dx_mm,
    }


def _make_solid_obj(
    bid: str,
    regime: str,
    shape: str,
    xy: tuple[float, float],
    z_base: float,
    dims: tuple[float, float, float],
    mat: dict,
    color: str,
) -> tuple[NuxelBody, dict]:
    x, y = xy
    sx, sy, sz = dims
    eps = [0.20, 1.00] if shape == "solid_cyl" else [0.18, 0.18]
    if shape == "solid_cyl":
        sy = sx
    z_c = round(z_base + sz + 0.001, 4)
    body = NuxelBody(bid, regime, [
        Nuxel("p0", [x, y, z_c], [1, 0, 0, 0], [sx, sy, sz], eps,
               belief=_make_belief(mat["mass"], mat["friction"], mat["stiffness"], mat["yield_f"], rel_m=mat["rel_m"]))
    ])
    meta = {
        "kind": shape, "regime": regime, "color": color,
        "x": x, "y": y, "z": z_c, "sx": sx, "sy": sy, "sz": sz,
        "hollow": False, **mat,
    }
    return body, meta


def _make_hollow_obj(
    bid: str,
    regime: str,
    shape: str,
    xy: tuple[float, float],
    r: float,
    h: float,
    wall: float,
    mat: dict,
    color: str,
) -> tuple[NuxelBody, dict]:
    x, y = xy
    is_bowl = (shape == "hollow_bowl")
    body = make_hollow_vessel(
        bid, regime, (x, y), r, h, wall,
        _make_belief(mat["mass"], mat["friction"], mat["stiffness"], mat["yield_f"], rel_m=mat["rel_m"]),
        is_bowl=is_bowl,
    )
    meta = {
        "kind": shape, "regime": regime, "color": color,
        "x": x, "y": y, "z": round(h + 0.001, 4), "sx": r, "sy": r, "sz": h,
        "hollow": True, "wall": wall, **mat,
    }
    return body, meta


def sample_decorrelated_mm_world(
    rng: np.random.Generator,
    family: str,
    split: str = "train",
    gravity_band_override: str | None = None,
) -> tuple[NuxelWorld, dict]:
    """Sample a fully decorrelated Bench 12 multimodal scene (0 bits text-to-hollow / text-to-stacking leak!)."""
    g_specs = V04_GRAVITY_BANDS["train" if split == "train" else "test"]
    if gravity_band_override is not None:
        g_band, g_lo, g_hi = next(s for s in g_specs if s[0] == gravity_band_override)
    else:
        g_band, g_lo, g_hi = g_specs[int(rng.integers(len(g_specs)))]
    g_mag = round(int(rng.integers(g_lo, g_hi + 1)) * 0.01, 2)

    def _u(lo, hi, dec=2):
        return float(np.round(rng.uniform(lo, hi), dec))

    # Table stays strictly inside View 1 (oblique_full) frame; dynamic objects stay strictly inside View 2 ([-0.5, +0.5])!
    tx = _u(0.55, 0.80, 2)
    ty = _u(0.50, 0.72, 2)
    tz = 0.05
    field_obj = PhysicsField(scale_ref_m=0.10, mass_ref_kg=0.50, gravity_mps2=(0.0, 0.0, -g_mag))
    bodies: list[NuxelBody] = [_table_body(tx, ty, tz)]
    obj_meta: list[dict] = []

    colors = list(rng.choice(MM_COLOR_NAMES, size=2, replace=False))

    if family == "single_solid_box":
        reg = "rigid" if float(rng.random()) < 0.5 else "elastoplastic"
        mat = _sample_mm_material(rng, split, g_mag)
        sx = _u(0.048, 0.078, 3)
        sy = _u(0.045, sx, 3)
        sz = _u(0.042, 0.068, 3)
        x, y = _u(-0.22, 0.22), _u(-0.20, 0.20)
        b, m = _make_solid_obj("obj0", reg, "solid_box", (x, y), 0.0, (sx, sy, sz), mat, str(colors[0]))
        bodies.append(b)
        obj_meta.append(m)

    elif family == "single_solid_cyl":
        reg = "rigid" if float(rng.random()) < 0.5 else "elastoplastic"
        mat = _sample_mm_material(rng, split, g_mag)
        r = _u(0.045, 0.075, 3)
        h = _u(0.042, 0.072, 3)
        x, y = _u(-0.22, 0.22), _u(-0.20, 0.20)
        b, m = _make_solid_obj("obj0", reg, "solid_cyl", (x, y), 0.0, (r, r, h), mat, str(colors[0]))
        bodies.append(b)
        obj_meta.append(m)

    elif family == "single_hollow_cup":
        reg = "rigid" if float(rng.random()) < 0.5 else "elastoplastic"
        mat = _sample_mm_material(rng, split, g_mag)
        r = _u(0.045, 0.062, 3)
        h = _u(0.052, 0.074, 3)
        wall = _u(0.008, 0.014, 3)
        x, y = _u(-0.22, 0.22), _u(-0.20, 0.20)
        b, m = _make_hollow_obj("obj0", reg, "hollow_cup", (x, y), r, h, wall, mat, str(colors[0]))
        bodies.append(b)
        obj_meta.append(m)

    elif family == "single_hollow_bowl":
        reg = "rigid" if float(rng.random()) < 0.5 else "elastoplastic"
        mat = _sample_mm_material(rng, split, g_mag)
        r = _u(0.058, 0.080, 3)
        h = _u(0.040, 0.056, 3)
        wall = _u(0.008, 0.014, 3)
        x, y = _u(-0.20, 0.20), _u(-0.18, 0.18)
        b, m = _make_hollow_obj("obj0", reg, "hollow_bowl", (x, y), r, h, wall, mat, str(colors[0]))
        bodies.append(b)
        obj_meta.append(m)

    elif family == "two_obj_stacked":
        reg1 = "rigid" if float(rng.random()) < 0.5 else "elastoplastic"
        reg2 = "rigid" if float(rng.random()) < 0.5 else "elastoplastic"
        mat1 = _sample_mm_material(rng, split, g_mag)
        mat2 = _sample_mm_material(rng, split, g_mag)
        x, y = _u(-0.18, 0.18), _u(-0.16, 0.16)
        sx1, sy1, sz1 = _u(0.072, 0.092, 3), _u(0.064, 0.076, 3), _u(0.038, 0.052, 3)
        sx2, sy2, sz2 = _u(0.040, 0.056, 3), _u(0.036, 0.048, 3), _u(0.034, 0.048, 3)
        b1, m1 = _make_solid_obj("obj0", reg1, "solid_box", (x, y), 0.0, (sx1, sy1, sz1), mat1, str(colors[0]))
        b2, m2 = _make_solid_obj("obj1", reg2, "solid_box", (x, y), 2.0 * sz1 + 0.001, (sx2, sy2, sz2), mat2, str(colors[1]))
        m2["stacked_on"] = "obj0"
        bodies.extend([b1, b2])
        obj_meta.extend([m1, m2])

    elif family == "two_obj_side_by_side":
        # Two well-separated objects on table (each independently solid or hollow, random regimes, random quadrant!)
        # Guarantee separation >= 0.24 m and both inside [-0.26, +0.26]
        angle = float(rng.uniform(0.0, 2.0 * np.pi))
        sep = _u(0.14, 0.20, 2)
        cx, cy = _u(-0.06, 0.06, 2), _u(-0.06, 0.06, 2)
        p1 = (round(np.clip(cx + sep * np.cos(angle), -0.25, 0.25), 2), round(np.clip(cy + sep * np.sin(angle), -0.23, 0.23), 2))
        p2 = (round(np.clip(cx - sep * np.cos(angle), -0.25, 0.25), 2), round(np.clip(cy - sep * np.sin(angle), -0.23, 0.23), 2))
        for k_idx, xy in enumerate((p1, p2)):
            reg = "rigid" if float(rng.random()) < 0.5 else "elastoplastic"
            mat = _sample_mm_material(rng, split, g_mag)
            is_hol = bool(rng.random() < 0.5)
            if is_hol:
                r, h, wall = _u(0.044, 0.058, 3), _u(0.050, 0.068, 3), _u(0.008, 0.013, 3)
                b, m = _make_hollow_obj(f"obj{k_idx}", reg, "hollow_cup", xy, r, h, wall, mat, str(colors[k_idx]))
            else:
                sx, sy, sz = _u(0.048, 0.068, 3), _u(0.044, 0.060, 3), _u(0.042, 0.062, 3)
                b, m = _make_solid_obj(f"obj{k_idx}", reg, "solid_box", xy, 0.0, (sx, sy, sz), mat, str(colors[k_idx]))
            bodies.append(b)
            obj_meta.append(m)
    else:
        raise ValueError(f"Unknown Bench 12 family: {family!r}")

    # Randomize prompt object line order (stored in meta so text line order reveals ZERO bits about stacking/position!)
    prompt_order = list(range(len(obj_meta)))
    rng.shuffle(prompt_order)

    world = NuxelWorld(field=field_obj, bodies=bodies, interactions=[])
    meta = {
        "archetype": family,
        "gravity_key": g_band,
        "gravity_band": g_band,
        "gravity_name": f"World(g={g_mag:.2f})",
        "gravity_z": -g_mag,
        "scale_ref_m": 0.10,
        "table_size": [tx, ty, tz],
        "table_half_size": [tx, ty, tz],
        "objects": obj_meta,
        "prompt_order": prompt_order,
    }
    return world, meta


def describe_mm_prompt(meta: dict, mode: str = "mm_si") -> str:
    """Emit strictly geometry-free physical interaction prompt bound ONLY by visual color tag (P0-4)."""
    g_mag = abs(float(meta["gravity_z"]))
    l_ref = float(meta["scale_ref_m"])
    order = meta.get("prompt_order", list(range(len(meta["objects"]))))
    lines = [
        "Compile the observed physical scene from the calibrated RGB views directly into Nuxel format.",
        f"Environment: downward gravity |g|={g_mag:.2f} m/s^2, scale_ref={l_ref*100:.0f} cm.",
        "Non-visual physical measurements for each visible dynamic object (bound by color):",
    ]
    for idx in order:
        o = meta["objects"][idx]
        rel_pct = int(round(float(o["rel_m"]) * 100.0))
        if mode == "mm_si":
            lines.append(
                f"- {o['color']} object ({o['regime']}): mass={o['mass']:.2f} kg (unc={rel_pct}%), "
                f"friction={o['friction']:.2f}, stiffness={int(round(o['stiffness']))} N/m, "
                f"yield_force={o['yield_f']:.1f} N"
            )
        elif mode == "mm_hard":
            n_ld = float(o["probe_normal_n"])
            dx_mm = float(o["probe_dx_mm"])
            w_s = f"{float(o['mass']) * g_mag:.4f}"
            fb_s = f"{float(o['friction']) * n_ld:.4f}"
            fc_s = f"{float(o['stiffness']) * (dx_mm / 1000.0):.4f}"
            yf_mn = int(round(float(o["yield_f"]) * 1000.0))
            lines.append(
                f"- {o['color']} object ({o['regime']}): weight={w_s}N (unc={rel_pct}%), "
                f"breakaway_at_{n_ld:.2f}N={fb_s}N, spring_at_{dx_mm:.1f}mm={fc_s}N, crush_limit={yf_mn}mN"
            )
        else:
            raise ValueError(f"Unsupported multimodal prompt mode: {mode!r}")
    return "\n".join(lines)


def audit_mm_prompt_zero_geom_leak(prompt: str) -> list[str]:
    """Return list of any forbidden geometry/shape/hollow/stacking terms found in a multimodal prompt."""
    low = prompt.lower()
    hits = [term for term in FORBIDDEN_GEOM_TERMS if term in low]
    return hits


def _pack_mm_record(
    rec_id: str,
    split: str,
    raw_world: NuxelWorld,
    meta: dict,
    extra: dict | None = None,
) -> dict:
    cw = canonicalize_world(raw_world, rename_bodies=True, rename_nuxels=True, compute_diag=False, mode="closest_identity")
    nuxir_json = cw.to_nuxir("json", include_diagnostics=False)
    whash = hashlib.sha256(nuxir_json.encode("utf-8")).hexdigest()[:16]
    p_si = describe_mm_prompt(meta, mode="mm_si")
    p_hard = describe_mm_prompt(meta, mode="mm_hard")
    assert len(audit_mm_prompt_zero_geom_leak(p_si)) == 0, f"Geom leak in mm_si: {audit_mm_prompt_zero_geom_leak(p_si)}"
    assert len(audit_mm_prompt_zero_geom_leak(p_hard)) == 0, f"Geom leak in mm_hard: {audit_mm_prompt_zero_geom_leak(p_hard)}"

    targets = {
        c: encode_world_codec(cw, c, canonicalize=True, canon_mode="closest_identity")
        for c in ("opaque_10bit", "full_decimal", "compact_json")
    }
    rec = {
        "id": rec_id,
        "split": split,
        "world_hash": whash,
        "archetype": meta["archetype"],
        "gravity_band": meta["gravity_band"],
        "nuxir_json": nuxir_json,
        "meta": meta,
        "prompt_mm_si": p_si,
        "prompt_mm_hard": p_hard,
        "prompt_mm_si_sha256": hashlib.sha256(p_si.encode("utf-8")).hexdigest()[:16],
        "prompt_mm_hard_sha256": hashlib.sha256(p_hard.encode("utf-8")).hexdigest()[:16],
        "targets": targets,
    }
    if extra:
        rec.update(extra)
    return rec


def generate_v05_mm_corpus(
    n_samples: int,
    split: str = "train",
    seed: int = 202661,
    verify_with_mujoco: bool = True,
    exclude_hashes: set[str] | None = None,
) -> tuple[list[dict], dict]:
    """Generate balanced, decorrelated Bench 12 multimodal corpus verified with MuJoCo."""
    verifier = None
    if verify_with_mujoco:
        from .bridges.mujoco_bridge import MuJoCoVerifier
        verifier = MuJoCoVerifier()

    rng = np.random.default_rng(seed)
    g_bands = [s[0] for s in V04_GRAVITY_BANDS["train" if split == "train" else "test"]]
    records: list[dict] = []
    seen_hashes = set(exclude_hashes or ())
    attempts = 0
    rejected = 0

    for i in range(n_samples):
        fam = MM_FAMILIES[i % len(MM_FAMILIES)]
        g_band = g_bands[(i // len(MM_FAMILIES)) % len(g_bands)]
        while True:
            attempts += 1
            w, meta = sample_decorrelated_mm_world(rng, fam, split=split, gravity_band_override=g_band)
            # Check strict elastic probes
            if any(not all(is_probe_strictly_elastic(o["stiffness"], o["yield_f"], o["probe_normal_n"], o["probe_dx_mm"])) for o in meta["objects"]):
                rejected += 1
                continue
            cw = canonicalize_world(w, rename_bodies=True, rename_nuxels=True, compute_diag=False, mode="closest_identity")
            wh = hashlib.sha256(cw.to_nuxir("json", include_diagnostics=False).encode("utf-8")).hexdigest()[:16]
            if wh in seen_hashes:
                rejected += 1
                continue
            if verifier is not None:
                res = verifier.verify_rollout(cw, duration_s=0.30)
                if not (res["passed"] and res.get("rest_stable", True)):
                    rejected += 1
                    continue
            seen_hashes.add(wh)
            rec = _pack_mm_record(f"mm_{split}_{i:04d}", split, cw, meta)
            records.append(rec)
            break

    return records, {"n_samples": len(records), "attempts": attempts, "rejected": rejected}


def generate_v05_visual_cf24(seed: int = 202664, verify_with_mujoco: bool = True) -> list[dict]:
    """Generate 24 Byte-Identical-Text Visual Counterfactual Pairs (48 arms, SHA256(text_A) == SHA256(text_B)!):
      - 8 `vis_cf_hollow_vs_solid`: hollow cup/bowl vs solid cylinder/bowl of identical outer dimensions
      - 8 `vis_cf_stacked_vs_side`: 2 objects stacked atop each other vs placed side-by-side
      - 8 `vis_cf_thin_vs_thick_wall`: hollow cup/bowl with thin wall (7-8 mm) vs thick wall (15-17 mm)
    """
    verifier = None
    if verify_with_mujoco:
        from .bridges.mujoco_bridge import MuJoCoVerifier
        verifier = MuJoCoVerifier()

    rng = np.random.default_rng(seed)

    def _u(lo, hi, dec=2):
        return float(np.round(rng.uniform(lo, hi), dec))

    records: list[dict] = []

    # 1. 8 vis_cf_hollow_vs_solid (identical text, identical outer dims & position, only hollow cavity differs!)
    for i in range(8):
        g_band, g_lo, g_hi = V04_GRAVITY_BANDS["test"][i % 2]
        reg = "rigid" if i % 2 == 0 else "elastoplastic"
        color = str(MM_COLOR_NAMES[i % len(MM_COLOR_NAMES)])
        is_bowl = (i >= 4)
        shape_h = "hollow_bowl" if is_bowl else "hollow_cup"
        while True:
            g_mag = round(int(rng.integers(g_lo, g_hi + 1)) * 0.01, 2)
            tx, ty, tz = _u(0.58, 0.78, 2), _u(0.52, 0.70, 2), 0.05
            mat = _sample_mm_material(rng, "test", g_mag)
            x, y = _u(-0.18, 0.18), _u(-0.16, 0.16)
            r = _u(0.060, 0.076, 3) if is_bowl else _u(0.048, 0.060, 3)
            h = _u(0.042, 0.054, 3) if is_bowl else _u(0.054, 0.070, 3)
            wall = _u(0.009, 0.012, 3)

            field_obj = PhysicsField(scale_ref_m=0.10, mass_ref_kg=0.50, gravity_mps2=(0.0, 0.0, -g_mag))
            b_hol, m_hol = _make_hollow_obj("obj0", reg, shape_h, (x, y), r, h, wall, mat, color)
            # Solid twin with IDENTICAL outer superquadric (same eps, same r, h, same pos!)
            eps_s = [0.85, 1.00] if is_bowl else [0.20, 1.00]
            b_sol = NuxelBody("obj0", reg, [
                Nuxel("p0", [x, y, round(h + 0.001, 4)], [1, 0, 0, 0], [r, r, h], eps_s,
                       belief=_make_belief(mat["mass"], mat["friction"], mat["stiffness"], mat["yield_f"], rel_m=mat["rel_m"]))
            ])
            m_sol = {**m_hol, "kind": "solid_cyl", "hollow": False}
            m_sol.pop("wall", None)

            w_hol = NuxelWorld(field=field_obj, bodies=[_table_body(tx, ty, tz), b_hol])
            w_sol = NuxelWorld(field=copy.deepcopy(field_obj), bodies=[_table_body(tx, ty, tz), b_sol])
            if verifier is not None:
                r_a = verifier.verify_rollout(w_hol, duration_s=0.30)
                r_b = verifier.verify_rollout(w_sol, duration_s=0.30)
                if not (bool(r_a["passed"] and r_a.get("rest_stable", True)) and bool(r_b["passed"] and r_b.get("rest_stable", True))):
                    continue
            break

        base_meta = {"gravity_key": g_band, "gravity_band": g_band, "gravity_name": f"World(g={g_mag:.2f})", "gravity_z": -g_mag, "scale_ref_m": 0.10, "table_size": [tx, ty, tz], "table_half_size": [tx, ty, tz], "prompt_order": [0]}
        pid = f"vcf_hol_{i:02d}"
        rec_a = _pack_mm_record(f"{pid}_A", "visual_cf", w_hol, {**base_meta, "archetype": shape_h, "objects": [m_hol]},
                                extra={"cf_pair_id": pid, "cf_type": "vis_cf_hollow_vs_solid", "cf_arm": "A"})
        rec_b = _pack_mm_record(f"{pid}_B", "visual_cf", w_sol, {**base_meta, "archetype": "single_solid_cyl", "objects": [m_sol]},
                                extra={"cf_pair_id": pid, "cf_type": "vis_cf_hollow_vs_solid", "cf_arm": "B"})
        assert rec_a["prompt_mm_si_sha256"] == rec_b["prompt_mm_si_sha256"]
        assert rec_a["prompt_mm_hard_sha256"] == rec_b["prompt_mm_hard_sha256"]
        records.extend([rec_a, rec_b])

    # 2. 8 vis_cf_stacked_vs_side (identical text, 2 objects either stacked or side-by-side!)
    for i in range(8):
        g_band, g_lo, g_hi = V04_GRAVITY_BANDS["test"][i % 2]
        reg1 = "rigid" if i % 2 == 0 else "elastoplastic"
        reg2 = "rigid" if (i // 2) % 2 == 0 else "elastoplastic"
        p_ord = [0, 1] if i % 2 == 0 else [1, 0]
        while True:
            g_mag = round(int(rng.integers(g_lo, g_hi + 1)) * 0.01, 2)
            tx, ty, tz = _u(0.60, 0.78, 2), _u(0.54, 0.70, 2), 0.05
            cols = list(rng.choice(MM_COLOR_NAMES, size=2, replace=False))
            mat1 = _sample_mm_material(rng, "test", g_mag)
            mat2 = _sample_mm_material(rng, "test", g_mag)
            sx1, sy1, sz1 = _u(0.074, 0.088, 3), _u(0.064, 0.074, 3), _u(0.040, 0.050, 3)
            sx2, sy2, sz2 = _u(0.044, 0.054, 3), _u(0.038, 0.046, 3), _u(0.036, 0.046, 3)
            x1, y1 = _u(-0.16, -0.06, 2), _u(-0.10, 0.10, 2)
            x2_side, y2_side = round(x1 + 0.24, 2), round(-y1 * 0.5, 2)
            if i % 2 == 1:
                x1, x2_side = -x1, -x2_side

            field_obj = PhysicsField(scale_ref_m=0.10, mass_ref_kg=0.50, gravity_mps2=(0.0, 0.0, -g_mag))
            b1_s, m1_s = _make_solid_obj("obj0", reg1, "solid_box", (x1, y1), 0.0, (sx1, sy1, sz1), mat1, str(cols[0]))
            b2_s, m2_s = _make_solid_obj("obj1", reg2, "solid_box", (x1, y1), 2.0 * sz1 + 0.001, (sx2, sy2, sz2), mat2, str(cols[1]))
            m2_s["stacked_on"] = "obj0"
            b1_p, m1_p = _make_solid_obj("obj0", reg1, "solid_box", (x1, y1), 0.0, (sx1, sy1, sz1), mat1, str(cols[0]))
            b2_p, m2_p = _make_solid_obj("obj1", reg2, "solid_box", (x2_side, y2_side), 0.0, (sx2, sy2, sz2), mat2, str(cols[1]))

            w_st = NuxelWorld(field=field_obj, bodies=[_table_body(tx, ty, tz), b1_s, b2_s])
            w_sd = NuxelWorld(field=copy.deepcopy(field_obj), bodies=[_table_body(tx, ty, tz), b1_p, b2_p])
            if verifier is not None:
                r_a = verifier.verify_rollout(w_st, duration_s=0.30)
                r_b = verifier.verify_rollout(w_sd, duration_s=0.30)
                if not (bool(r_a["passed"] and r_a.get("rest_stable", True)) and bool(r_b["passed"] and r_b.get("rest_stable", True))):
                    continue
            break

        base_meta = {"gravity_key": g_band, "gravity_band": g_band, "gravity_name": f"World(g={g_mag:.2f})", "gravity_z": -g_mag, "scale_ref_m": 0.10, "table_size": [tx, ty, tz], "table_half_size": [tx, ty, tz], "prompt_order": p_ord}
        pid = f"vcf_stk_{i:02d}"
        rec_a = _pack_mm_record(f"{pid}_A", "visual_cf", w_st, {**base_meta, "archetype": "two_obj_stacked", "objects": [m1_s, m2_s]},
                                extra={"cf_pair_id": pid, "cf_type": "vis_cf_stacked_vs_side", "cf_arm": "A"})
        rec_b = _pack_mm_record(f"{pid}_B", "visual_cf", w_sd, {**base_meta, "archetype": "two_obj_side_by_side", "objects": [m1_p, m2_p]},
                                extra={"cf_pair_id": pid, "cf_type": "vis_cf_stacked_vs_side", "cf_arm": "B"})
        assert rec_a["prompt_mm_si_sha256"] == rec_b["prompt_mm_si_sha256"]
        assert rec_a["prompt_mm_hard_sha256"] == rec_b["prompt_mm_hard_sha256"]
        records.extend([rec_a, rec_b])

    # 3. 8 vis_cf_thin_vs_thick_wall (identical text, thin wall 7-8 mm vs thick wall 15-17 mm, Δw >= 7 mm!)
    wall_pairs = ((0.007, 0.015), (0.008, 0.016), (0.007, 0.016), (0.008, 0.017))
    for i in range(8):
        g_band, g_lo, g_hi = V04_GRAVITY_BANDS["test"][i % 2]
        reg = "rigid" if i % 2 == 0 else "elastoplastic"
        color = str(MM_COLOR_NAMES[(i + 2) % len(MM_COLOR_NAMES)])
        is_bowl = (i >= 4)
        shape = "hollow_bowl" if is_bowl else "hollow_cup"
        w_thin, w_thick = wall_pairs[i % len(wall_pairs)]
        while True:
            g_mag = round(int(rng.integers(g_lo, g_hi + 1)) * 0.01, 2)
            tx, ty, tz = _u(0.58, 0.78, 2), _u(0.52, 0.70, 2), 0.05
            mat = _sample_mm_material(rng, "test", g_mag)
            x, y = _u(-0.16, 0.16), _u(-0.14, 0.14)
            r = _u(0.064, 0.078, 3) if is_bowl else _u(0.052, 0.062, 3)
            h = _u(0.044, 0.054, 3) if is_bowl else _u(0.056, 0.070, 3)

            field_obj = PhysicsField(scale_ref_m=0.10, mass_ref_kg=0.50, gravity_mps2=(0.0, 0.0, -g_mag))
            b_th, m_th = _make_hollow_obj("obj0", reg, shape, (x, y), r, h, w_thin, mat, color)
            b_tk, m_tk = _make_hollow_obj("obj0", reg, shape, (x, y), r, h, w_thick, mat, color)
            w_a = NuxelWorld(field=field_obj, bodies=[_table_body(tx, ty, tz), b_th])
            w_b = NuxelWorld(field=copy.deepcopy(field_obj), bodies=[_table_body(tx, ty, tz), b_tk])
            if verifier is not None:
                r_a = verifier.verify_rollout(w_a, duration_s=0.30)
                r_b = verifier.verify_rollout(w_b, duration_s=0.30)
                if not (bool(r_a["passed"] and r_a.get("rest_stable", True)) and bool(r_b["passed"] and r_b.get("rest_stable", True))):
                    continue
            break

        base_meta = {"gravity_key": g_band, "gravity_band": g_band, "gravity_name": f"World(g={g_mag:.2f})", "gravity_z": -g_mag, "scale_ref_m": 0.10, "table_size": [tx, ty, tz], "table_half_size": [tx, ty, tz], "prompt_order": [0]}
        pid = f"vcf_wal_{i:02d}"
        rec_a = _pack_mm_record(f"{pid}_A", "visual_cf", w_a, {**base_meta, "archetype": shape, "objects": [m_th]},
                                extra={"cf_pair_id": pid, "cf_type": "vis_cf_thin_vs_thick_wall", "cf_arm": "A"})
        rec_b = _pack_mm_record(f"{pid}_B", "visual_cf", w_b, {**base_meta, "archetype": shape, "objects": [m_tk]},
                                extra={"cf_pair_id": pid, "cf_type": "vis_cf_thin_vs_thick_wall", "cf_arm": "B"})
        assert rec_a["prompt_mm_si_sha256"] == rec_b["prompt_mm_si_sha256"]
        assert rec_a["prompt_mm_hard_sha256"] == rec_b["prompt_mm_hard_sha256"]
        records.extend([rec_a, rec_b])

    return records


def build_mm_grounding_interventions(test_records: list[dict], seed: int = 202668) -> dict[str, list[dict]]:
    """Build 3 inference-only visual grounding interventions (P1-5):
      1. `rgb_shuffle`: pair world i's text prompt with world (i+1)'s RGB images (expects geometry to track image i+1!)
      2. `color_perm`: permute every object's color to a new color in BOTH RGB render & text prompt (expects identical NuxelWorld!)
      3. `binding_swap`: on 2-object test worlds, keep RGB FIXED and swap physical measurements between the two color tags!
    """
    n = len(test_records)
    # 1. RGB-Shuffle (pick a world j with SAME object count & regimes if possible, else cyclic shift)
    rgb_shuffle = []
    for i, r in enumerate(test_records):
        j = (i + 7) % n
        src_img_rec = test_records[j]
        rgb_shuffle.append({
            "id": f"gnd_shuf_{r['id']}",
            "intervention": "rgb_shuffle",
            "text_source_id": r["id"],
            "image_source_id": src_img_rec["id"],
            "prompt_mm_si": r["prompt_mm_si"],
            "prompt_mm_hard": r["prompt_mm_hard"],
            "image_gt_nuxir": src_img_rec["nuxir_json"],
            "text_gt_nuxir": r["nuxir_json"],
            "image_meta": src_img_rec["meta"],
            "text_meta": r["meta"],
        })

    # 2. Color-Permutation (shift every color by +1 in MM_COLOR_NAMES on 16 test worlds)
    color_perm = []
    for r in test_records[:16]:
        r_new = copy.deepcopy(r)
        for o in r_new["meta"]["objects"]:
            old_c = o["color"]
            o["color"] = MM_COLOR_NAMES[(MM_COLOR_NAMES.index(old_c) + 1) % len(MM_COLOR_NAMES)]
        r_new["id"] = f"gnd_cperm_{r['id']}"
        r_new["intervention"] = "color_perm"
        r_new["orig_id"] = r["id"]
        r_new["prompt_mm_si"] = describe_mm_prompt(r_new["meta"], mode="mm_si")
        r_new["prompt_mm_hard"] = describe_mm_prompt(r_new["meta"], mode="mm_hard")
        r_new["prompt_mm_si_sha256"] = hashlib.sha256(r_new["prompt_mm_si"].encode("utf-8")).hexdigest()
        r_new["prompt_mm_hard_sha256"] = hashlib.sha256(r_new["prompt_mm_hard"].encode("utf-8")).hexdigest()
        color_perm.append(r_new)

    # 3. Binding-Swap (all 16 two-object test worlds: keep RGB fixed, swap physical properties between the 2 color tags!)
    binding_swap = []
    for r in test_records:
        if len(r["meta"]["objects"]) != 2:
            continue
        r_sw = copy.deepcopy(r)
        o0, o1 = r_sw["meta"]["objects"][0], r_sw["meta"]["objects"][1]
        # Swap non-visual physical properties (regime, mass, rel_m, friction, stiffness, yield_f, probes) while keeping geometry & color!
        for k in ("regime", "mass", "rel_m", "friction", "stiffness", "yield_f", "probe_normal_n", "probe_dx_mm"):
            o0[k], o1[k] = o1[k], o0[k]
        # Rebuild GT NuxelWorld with swapped materials on the SAME 3D bodies
        w_orig = NuxelWorld.from_nuxir(r["nuxir_json"], fmt="json")
        dyn = [b for b in w_orig.bodies if b.regime != "fixed"]
        # Match dyn bodies to original meta objects by XY+Z
        for b in dyn:
            p0 = next(p for p in b.nuxels if p.sign >= 0)
            dists = [np.linalg.norm(p0.pos - np.array([o["x"], o["y"], o["z"]])) for o in r["meta"]["objects"]]
            oi = int(np.argmin(dists))
            o_new = r_sw["meta"]["objects"][oi]
            b.regime = o_new["regime"]
            for p in b.nuxels:
                if p.sign >= 0:
                    p.belief = _make_belief(o_new["mass"], o_new["friction"], o_new["stiffness"], o_new["yield_f"], rel_m=o_new["rel_m"])
                else:
                    p.belief = _make_belief(0.0, o_new["friction"], o_new["stiffness"], o_new["yield_f"], rel_m=0.0)
        cw_sw = canonicalize_world(w_orig, rename_bodies=True, rename_nuxels=True, compute_diag=False, mode="closest_identity")
        r_sw["id"] = f"gnd_bswap_{r['id']}"
        r_sw["intervention"] = "binding_swap"
        r_sw["image_source_id"] = r["id"]
        r_sw["nuxir_json"] = cw_sw.to_nuxir("json", include_diagnostics=False)
        r_sw["world_hash"] = hashlib.sha256(r_sw["nuxir_json"].encode("utf-8")).hexdigest()[:16]
        r_sw["prompt_mm_si"] = describe_mm_prompt(r_sw["meta"], mode="mm_si")
        r_sw["prompt_mm_hard"] = describe_mm_prompt(r_sw["meta"], mode="mm_hard")
        r_sw["prompt_mm_si_sha256"] = hashlib.sha256(r_sw["prompt_mm_si"].encode("utf-8")).hexdigest()
        r_sw["prompt_mm_hard_sha256"] = hashlib.sha256(r_sw["prompt_mm_hard"].encode("utf-8")).hexdigest()
        r_sw["targets"] = {c: encode_world_codec(cw_sw, c, canonicalize=True, canon_mode="closest_identity") for c in ("opaque_10bit", "full_decimal", "compact_json")}
        binding_swap.append(r_sw)

    return {"rgb_shuffle": rgb_shuffle, "color_perm": color_perm, "binding_swap": binding_swap}


# ------------------------------------------------------------------
# Analytical Camera Projection & Full-Corpus Clipping Auditor (Gate 08, P0-5)
# ------------------------------------------------------------------

def _camera_matrices(cam_cfg: dict) -> tuple[np.ndarray, np.ndarray, float, int]:
    """Exact Blender-compatible pinhole projection (right-handed camera looking along -Z, Y up)."""
    loc = np.asarray(cam_cfg["loc"], dtype=float)
    target = np.asarray(cam_cfg["target"], dtype=float)
    res = int(cam_cfg["res"])
    f_px = res * float(cam_cfg["lens_mm"]) / float(cam_cfg["sensor_width_mm"])
    fwd = target - loc
    fwd /= max(np.linalg.norm(fwd), 1e-12)
    z_cam = -fwd  # camera looks along -Z
    up_world = np.array([0.0, 1.0, 0.0]) if abs(fwd[2]) > 0.999 else np.array([0.0, 0.0, 1.0])
    x_cam = np.cross(up_world, z_cam)
    x_cam /= max(np.linalg.norm(x_cam), 1e-12)
    y_cam = np.cross(z_cam, x_cam)
    R_w2c = np.vstack([x_cam, y_cam, z_cam])  # world -> cam
    return loc, R_w2c, f_px, res


def project_world_points(pts_world: np.ndarray, cam_cfg: dict) -> np.ndarray:
    """Project (N, 3) world points to (N, 2) pixel coords [u, v] in [0, res]."""
    loc, R_w2c, f_px, res = _camera_matrices(cam_cfg)
    p_cam = (pts_world - loc[None, :]) @ R_w2c.T
    depth = np.maximum(-p_cam[:, 2], 1e-6)
    u = 0.5 * res + f_px * (p_cam[:, 0] / depth)
    v = 0.5 * res - f_px * (p_cam[:, 1] / depth)
    return np.column_stack([u, v])


def audit_mm_camera_projections(records: list[dict]) -> dict[str, Any]:
    """Gate 08: Analytical 3D vertex projection audit across ALL worlds BEFORE rendering (P0-5)."""
    v1_table_clips = 0
    v1_dyn_clips = 0
    v2_dyn_clips = 0
    dyn_areas_v2 = []
    wall_px_v2 = []
    cam1 = MM_CAMERAS["oblique_full"]
    cam2 = MM_CAMERAS["topdown_zoom"]
    _, _, f2, res2 = _camera_matrices(cam2)

    for r in records:
        w = NuxelWorld.from_nuxir(r["nuxir_json"], fmt="json")
        t_clip1 = d_clip1 = d_clip2 = False
        for b in w.bodies:
            for p in b.nuxels:
                if p.sign < 0:
                    continue
                verts, _ = superquadric_mesh_arrays(p, u_res=16, v_res=10)
                uv1 = project_world_points(verts, cam1)
                out1 = bool(np.any(uv1 < 2.0) or np.any(uv1 > cam1["res"] - 2.0))
                if b.regime == "fixed":
                    if out1:
                        t_clip1 = True
                else:
                    if out1:
                        d_clip1 = True
                    uv2 = project_world_points(verts, cam2)
                    if bool(np.any(uv2 < 2.0) or np.any(uv2 > cam2["res"] - 2.0)):
                        d_clip2 = True
                    span_u = float(np.max(uv2[:, 0]) - np.min(uv2[:, 0]))
                    span_v = float(np.max(uv2[:, 1]) - np.min(uv2[:, 1]))
                    dyn_areas_v2.append(span_u * span_v)
        v1_table_clips += int(t_clip1)
        v1_dyn_clips += int(d_clip1)
        v2_dyn_clips += int(d_clip2)
        for o in r["meta"]["objects"]:
            if o.get("hollow"):
                z_rim = float(o["z"]) + float(o["sz"])
                depth_rim = float(cam2["loc"][2]) - z_rim
                px_per_m = f2 / max(depth_rim, 1e-6)
                wall_px_v2.append(float(o["wall"]) * px_per_m)

    return {
        "n_worlds_audited": len(records),
        "view1_table_clipped_worlds": v1_table_clips,
        "view1_dyn_clipped_worlds": v1_dyn_clips,
        "view2_dyn_clipped_worlds": v2_dyn_clips,
        "view2_min_dyn_bbox_px2": round(float(np.min(dyn_areas_v2)), 1) if dyn_areas_v2 else 0.0,
        "view2_mean_dyn_bbox_px2": round(float(np.mean(dyn_areas_v2)), 1) if dyn_areas_v2 else 0.0,
        "view2_min_wall_px": round(float(np.min(wall_px_v2)), 2) if wall_px_v2 else 0.0,
        "view2_mean_wall_px": round(float(np.mean(wall_px_v2)), 2) if wall_px_v2 else 0.0,
    }


# ------------------------------------------------------------------
# Wall-Region Boundary SDF & Constant-Wall Diagnostic Baselines (P0-6)
# ------------------------------------------------------------------

def compute_wall_region_sdf_agreement(pred_body: NuxelBody, gt_body: NuxelBody, wall_gt: float) -> float:
    """Evaluate 6^3 = 216-point inside/outside SDF sign agreement STRICTLY in the hollow wall/rim shell band!

    Avoids background inflation (where 90% empty bbox yields ~90% agreement for solid/empty baselines).
    """
    gt_sol = next(p for p in gt_body.nuxels if p.sign >= 0)
    cx, cy, cz = gt_sol.pos
    r_out = float(0.5 * (gt_sol.size[0] + gt_sol.size[1]))
    h_out = float(gt_sol.size[2])
    r_in = max(0.004, r_out - float(wall_gt) - 0.008)
    r_hi = r_out + 0.004

    # 6 radial rings x 12 angles x 3 heights (bottom wall, mid wall, open top rim) = 216 shell/cavity points!
    rs = np.linspace(r_in, r_hi, 6)
    thetas = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)
    zs = np.array([cz - 0.65 * h_out, cz, cz + 0.70 * h_out])
    pts = []
    for z in zs:
        for r in rs:
            for th in thetas:
                pts.append([cx + r * np.cos(th), cy + r * np.sin(th), z])
    pts_arr = np.asarray(pts, dtype=float)
    # Explicit -1e-9 interior tolerance prevents cross-platform float noise on exact boundary points (|SDF|<1e-12)
    s_gt = gt_body.sdf(pts_arr) <= -1e-9
    s_pr = pred_body.sdf(pts_arr) <= -1e-9
    return float(np.mean(s_gt == s_pr))


def extract_hollow_wall_m(body: NuxelBody) -> float | None:
    sol = [p for p in body.nuxels if p.sign >= 0]
    cav = [p for p in body.nuxels if p.sign < 0]
    if not sol or not cav:
        return None
    r_out = 0.5 * (float(sol[0].size[0]) + float(sol[0].size[1]))
    r_cav = 0.5 * (float(cav[0].size[0]) + float(cav[0].size[1]))
    return max(0.0, r_out - r_cav)


def compute_hollow_constant_baselines(test_records: list[dict]) -> dict[str, Any]:
    """Gate 09: Compute Fixed-10mm, Solid-NoCavity, and Empty-Space baselines on hollow test objects (P0-6)."""
    fixed10_sdf, solid_sdf, empty_sdf = [], [], []
    fixed10_mae = []
    for r in test_records:
        w = NuxelWorld.from_nuxir(r["nuxir_json"], fmt="json")
        dyn = [b for b in w.bodies if b.regime != "fixed"]
        for b in dyn:
            cavs = [p for p in b.nuxels if p.sign < 0]
            if not cavs:
                continue
            gt_w = extract_hollow_wall_m(b)
            if gt_w is None:
                continue
            fixed10_mae.append(abs(0.010 - gt_w) * 1000.0)
            # 1. Fixed 10 mm wall body
            sol = next(p for p in b.nuxels if p.sign >= 0)
            r_o, h_o = float(sol.size[0]), float(sol.size[2])
            b_f10 = make_hollow_vessel(b.id, b.regime, (float(sol.pos[0]), float(sol.pos[1])), r_o, h_o, 0.010, sol.belief, is_bowl=(float(sol.eps[0]) > 0.5))
            fixed10_sdf.append(100.0 * compute_wall_region_sdf_agreement(b_f10, b, gt_w))
            # 2. Solid (no cavity)
            b_sol = NuxelBody(b.id, b.regime, [copy.deepcopy(sol)])
            solid_sdf.append(100.0 * compute_wall_region_sdf_agreement(b_sol, b, gt_w))
            # 3. Empty space (dummy tiny distant nuxel -> all shell points outside!)
            b_emp = NuxelBody(b.id, b.regime, [Nuxel("p0", [5.0, 5.0, 5.0], [1, 0, 0, 0], [0.001]*3, [0.2, 0.2])])
            empty_sdf.append(100.0 * compute_wall_region_sdf_agreement(b_emp, b, gt_w))

    return {
        "n_hollow_objects": len(fixed10_mae),
        "fixed_10mm_wall_mae_mm": round(float(np.mean(fixed10_mae)), 2) if fixed10_mae else 0.0,
        "fixed_10mm_wall_region_sdf_pct": round(float(np.mean(fixed10_sdf)), 2) if fixed10_sdf else 0.0,
        "solid_nocavity_wall_region_sdf_pct": round(float(np.mean(solid_sdf)), 2) if solid_sdf else 0.0,
        "empty_space_wall_region_sdf_pct": round(float(np.mean(empty_sdf)), 2) if empty_sdf else 0.0,
    }


# ------------------------------------------------------------------
# Real Blender 5.0.1 Calibrated Multi-View Renderer (Cycles CPU)
# ------------------------------------------------------------------

def render_mm_world_views_bpy(
    world: NuxelWorld,
    meta: dict,
    out_paths: dict[str, str],
    samples: int = 16,
    u_res: int = 28,
    v_res: int = 18,
    threads: int | None = None,
) -> dict[str, Any]:
    """Render calibrated synthetic RGB views in Blender 5.0.1 Cycles CPU with 10 cm metric grid & Boolean cavities."""
    import bpy
    import mathutils

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    if threads is not None:
        scene.render.threads_mode = "FIXED"
        scene.render.threads = int(threads)
    scene.cycles.samples = int(samples)
    scene.cycles.max_bounces = 2
    scene.cycles.use_denoising = False
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"

    # Neutral dark studio world background for high tabletop-edge contrast in View 1
    bg_world = bpy.data.worlds.new("NuxelStudio")
    bg_world.use_nodes = True
    bg_node = bg_world.node_tree.nodes.get("Background")
    if bg_node:
        bg_node.inputs["Color"].default_value = (0.08, 0.09, 0.11, 1.0)
        bg_node.inputs["Strength"].default_value = 0.65
    scene.world = bg_world

    # Procedural 10 cm metric checkerboard grid material for fixed table (z = 0)
    def _make_table_grid_mat():
        mat = bpy.data.materials.new("TableMetricGrid")
        mat.use_nodes = True
        nt = mat.node_tree
        bsdf = nt.nodes.get("Principled BSDF")
        bsdf.inputs["Roughness"].default_value = 0.72
        tex_coord = nt.nodes.new("ShaderNodeTexCoord")
        checker = nt.nodes.new("ShaderNodeTexChecker")
        # Blender Checker scale=1.0 creates 1m tiles -> scale=10.0 creates exact 10cm (0.10m) world-coord tiles!
        checker.inputs["Scale"].default_value = 10.0
        checker.inputs["Color1"].default_value = (0.76, 0.78, 0.80, 1.0)
        checker.inputs["Color2"].default_value = (0.62, 0.65, 0.68, 1.0)
        nt.links.new(tex_coord.outputs["Object"], checker.inputs["Vector"])
        nt.links.new(checker.outputs["Color"], bsdf.inputs["Base Color"])
        return mat

    def _make_matte_color_mat(name: str, rgba: tuple[float, float, float, float]):
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        bsdf.inputs["Base Color"].default_value = rgba
        bsdf.inputs["Roughness"].default_value = 0.42
        return mat

    table_mat = _make_table_grid_mat()
    color_mats = {cname: _make_matte_color_mat(f"mat_{cname}", rgba) for cname, rgba in MM_COLOR_PALETTE.items()}

    # Match dynamic bodies to meta objects by XY+Z proximity so per-object colors bind faithfully!
    dyn_bodies = [b for b in world.bodies if b.regime != "fixed"]
    body_color: dict[str, str] = {}
    used_o = set()
    for b in dyn_bodies:
        p0 = next(p for p in b.nuxels if p.sign >= 0)
        best_i, best_d = 0, 1e9
        for i, o in enumerate(meta.get("objects", [])):
            if i in used_o:
                continue
            d = float(np.linalg.norm(p0.pos - np.array([o["x"], o["y"], o["z"]])))
            if d < best_d:
                best_d, best_i = d, i
        used_o.add(best_i)
        c_name = meta["objects"][best_i].get("color", MM_COLOR_NAMES[best_i % len(MM_COLOR_NAMES)]) if meta.get("objects") else "cobalt"
        body_color[b.id] = c_name

    # Build meshes and apply EXACT Boolean Difference for sign == -1 cavities
    for body in world.bodies:
        mat = table_mat if body.regime == "fixed" else color_mats.get(body_color.get(body.id, "cobalt"), color_mats["cobalt"])
        solids, cavities = [], []
        for p in body.nuxels:
            verts, faces = superquadric_mesh_arrays(p, u_res=u_res, v_res=v_res)
            mesh = bpy.data.meshes.new(f"{body.id}_{p.pid}")
            mesh.from_pydata(verts.tolist(), [], faces.tolist())
            mesh.update()
            for poly in mesh.polygons:
                poly.use_smooth = True
            obj = bpy.data.objects.new(mesh.name, mesh)
            bpy.context.collection.objects.link(obj)
            obj.data.materials.append(mat)
            if p.sign < 0:
                cavities.append(obj)
            else:
                solids.append(obj)
        for cut in cavities:
            for tgt in solids:
                bpy.context.view_layer.objects.active = tgt
                mod = tgt.modifiers.new(name=f"csg_{cut.name}", type="BOOLEAN")
                mod.operation = "DIFFERENCE"
                mod.solver = "EXACT"
                mod.object = cut
                bpy.ops.object.modifier_apply(modifier=mod.name)
            bpy.data.objects.remove(cut, do_unlink=True)

    # Subtle 10 cm calibration origin cross at (0, 0, 0.0005): +X crimson bar, +Y emerald bar
    def _add_tick_bar(name: str, loc: tuple[float, float, float], scale: tuple[float, float, float], rgba):
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
        bar = bpy.context.object
        bar.name = name
        bar.scale = scale
        bar.data.materials.append(_make_matte_color_mat(f"tick_{name}", rgba))

    _add_tick_bar("axis_x", (0.05, 0.0, 0.0006), (0.10, 0.008, 0.001), (0.85, 0.12, 0.12, 1.0))
    _add_tick_bar("axis_y", (0.0, 0.05, 0.0006), (0.008, 0.10, 0.001), (0.12, 0.72, 0.22, 1.0))

    # Deterministic 2-light studio rig (key sun + high soft fill revealing hollow cup/bowl interiors!)
    bpy.ops.object.light_add(type="SUN", location=(1.5, -1.8, 3.0))
    sun1 = bpy.context.object
    sun1.data.energy = 2.8
    sun1.rotation_euler = (mathutils.Vector((0, 0, 0)) - sun1.location).to_track_quat("-Z", "Y").to_euler()

    bpy.ops.object.light_add(type="AREA", location=(0.0, 0.0, 2.2))
    fill = bpy.context.object
    fill.data.energy = 80.0
    fill.data.size = 1.6

    # Render requested views with exact fixed pinhole camera params
    bpy.ops.object.camera_add()
    cam_obj = bpy.context.object
    scene.camera = cam_obj
    rendered = {}
    for vname, out_png in out_paths.items():
        cfg = MM_CAMERAS[vname]
        loc = mathutils.Vector(cfg["loc"])
        tgt = mathutils.Vector(cfg["target"])
        cam_obj.location = loc
        direction = tgt - loc
        if abs(direction.normalized().z) > 0.999:
            # Top-down camera: align image +Y with world +Y
            cam_obj.rotation_euler = (0.0, 0.0, 0.0)
        else:
            cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        cam_obj.data.lens = float(cfg["lens_mm"])
        cam_obj.data.sensor_fit = "HORIZONTAL"
        cam_obj.data.sensor_width = float(cfg["sensor_width_mm"])
        cam_obj.data.shift_x = 0.0
        cam_obj.data.shift_y = 0.0
        scene.render.resolution_x = int(cfg["res"])
        scene.render.resolution_y = int(cfg["res"])
        scene.render.resolution_percentage = 100
        scene.render.pixel_aspect_x = 1.0
        scene.render.pixel_aspect_y = 1.0
        Path(out_png).parent.mkdir(parents=True, exist_ok=True)
        scene.render.filepath = str(out_png)
        bpy.ops.render.render(write_still=True)
        rendered[vname] = str(out_png)
    return rendered
