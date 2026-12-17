"""Standalone Nuxel v0.7 Evaluation, Statistics & Scaling-Law Analysis Module.

Implements all Astra-audited Phase 0 & Wave 1A/1B evaluation guarantees (DESIGN_V07.md Rev 3):
- Strict raw codec decoding (`strict_decode_v07`):
  * Exact JSON per-field precision-grid validation (e.g. `0.2 == 0.20` OK, `0.20009` rejected; P0-5).
  * Strict Opaque10 smallest-3 quaternion domain check (rejects out-of-domain bins without silent repair; P0-5).
  * Exact raw Decimal (0 ULP) and raw integer bin extraction preserved across canonicalization.
- Symmetry-invariant evaluation & MuJoCo 4.1.0 parity (`evaluate_world_v07`; closes P0-1, P0-3, P0-9, P0-12):
  * Canonicalizes decoded pred_world identically across ALL codecs BEFORE geometry, CSG, Hungarian matching, and MuJoCo!
  * Single unified pure-geometric Hungarian matching reused across geometry, CSG, material, arithmetic, and physics.
  * Full per-body regime, hollow cavity, and JointEdge verification.
  * Axis 4 independent per-object probe policy (`free` lift+slide, `stack_top` lift, `stack_base` support check, `drawer` +X rail)
    with strict `executed_probe_count == eligible_probe_count` enforcement and fail-fast internal error handling (R2-P0-3).
- Symmetry-invariant, shape-verified, tolerance-consistent CF-80 evaluator (`evaluate_cf80_v07`; closes P0-2, R2-P0-1).
- Multimodal Axis 3 evaluators (`evaluate_mm_suite_v07`, `evaluate_vcf_v07`, `evaluate_grounding_v07`) with
  three wall metrics (strict abs+diff, legacy diff-only, pure directional >0.5mm) and survivor-bias-free 4-part summaries.
- Confirmatory Holm-Bonferroni H1-H6 statistics, 2-parameter descriptive power-law fits with shared-world bootstrap
  & leave-one-N-out sensitivity, and pre-registered M_eff censoring classification (`R2-P1-4`).
"""

from __future__ import annotations

import json
import math
from decimal import Decimal, InvalidOperation, ROUND_HALF_EVEN
from typing import Any, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from .canonical import canonicalize_world
from .factory import MATERIAL_BANDS
from .interactions import JointEdge
from .primitives import NuxelBody, quat_to_rotmat
from .tokenizer import (
    NuxelTokenizer,
    REGIME_TO_ID,
    decode_world_codec,
)
from .v05_multimodal import (
    compute_wall_region_sdf_agreement,
    extract_hollow_wall_m,
)
from .v06_stats import (
    exact_mcnemar,
    holm_bonferroni,
    paired_bootstrap_ci,
    wilson_ci95,
)
from .world import NuxelWorld


# ==============================================================================
# 1. Exact Per-Field Precision Grids & Strict Raw Decoding (P0-5, G03-C)
# ==============================================================================

_F_DECIMALS = (2, 2, 2, 2, 2, 2)
# P row (20 fields): [meta, parent, px,py,pz, qa,qb,qc, sx,sy,sz, e1,e2, m,mu,k,Fy, rel_m,rel_mu,rel_k]
_P_NUM_DECIMALS = (4, 4, 4, 4, 4, 4, 4, 4, 4, 2, 2, 2, 2, 0, 1, 2, 2, 2)
_EJ_NUM_DECIMALS = (4, 1, 1)
_EB_NUM_DECIMALS = (2, 0)

_OP_TOKS: dict[str, NuxelTokenizer] = {}

_CARDINAL_VECS = {
    "+X": np.array([1.0, 0.0, 0.0], dtype=float),
    "-X": np.array([-1.0, 0.0, 0.0], dtype=float),
    "+Y": np.array([0.0, 1.0, 0.0], dtype=float),
    "-Y": np.array([0.0, -1.0, 0.0], dtype=float),
}

CF80_TYPES = (
    "cf_grav_noisy_denom",
    "cf_fric_noisy_denom",
    "cf_stiff_wide_denom",
    "cf_stiff_wide_num",
)

# Pre-registered survivor-bias-free unconditional error caps (DESIGN_V07.md Section 2 G07, R2-P1-4)
ERROR_CAPS_V07 = {
    "e_arithmetic_pct": 100.0,
    "vis_pos_err_mm": 250.0,
    "vis_ext_err_mm": 100.0,
    "wall_err_mm": 20.0,
}


def _get_op_tok(codec: str) -> NuxelTokenizer:
    if codec not in _OP_TOKS:
        _OP_TOKS[codec] = NuxelTokenizer(n_bins=256 if codec == "opaque_8bit" else 1024)
    return _OP_TOKS[codec]


def _base_codec(codec: str) -> str:
    return "full_decimal" if codec == "full_decimal_noncanonical" else codec


def _decimal_on_grid(val: Decimal, decimals: int) -> bool:
    """Return True iff `val` lies strictly on the 10^(-decimals) grid (`0.2 == 0.20` OK, `0.20009` rejected!)."""
    q = Decimal("1") if decimals <= 0 else Decimal(f"1e-{decimals}")
    return val == val.quantize(q, rounding=ROUND_HALF_EVEN)


def _validate_compact_json_grid_and_extract(text: str) -> tuple[bool, list[dict[str, Decimal]], str | None]:
    """Parse raw JSON using Decimal hooks and strictly verify every numeric field lies on its codec precision grid."""
    s = text.strip()
    if not (s.startswith("{") and s.endswith("}")):
        return False, [], "compact_json_not_bare_object"

    def _reject_const(c: str):
        raise ValueError(f"illegal JSON constant {c!r}")

    def _strict_pairs(pairs: list[tuple[str, object]]) -> dict:
        out: dict = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"duplicate JSON key {k!r}")
            out[k] = v
        return out

    def _parse_dec_num(raw: str) -> Decimal:
        if "e" in raw or "E" in raw:
            raise ValueError(f"scientific notation rejected: {raw!r}")
        d = Decimal(raw)
        if raw.startswith("-") and d == 0:
            raise ValueError(f"negative zero rejected: {raw!r}")
        return d

    try:
        data = json.loads(
            s,
            parse_constant=_reject_const,
            parse_int=_parse_dec_num,
            parse_float=_parse_dec_num,
            object_pairs_hook=_strict_pairs,
        )
    except Exception as exc:
        return False, [], f"json_parse_error: {exc}"

    if not isinstance(data, dict) or set(data.keys()) != {"f", "b", "e"}:
        return False, [], "json_top_keys_mismatch"
    f_arr, b_arr, e_arr = data["f"], data["b"], data["e"]
    if not isinstance(f_arr, list) or len(f_arr) != 6:
        return False, [], "json_f_len_mismatch"
    for idx, (v, dec) in enumerate(zip(f_arr, _F_DECIMALS)):
        if not isinstance(v, Decimal) or not _decimal_on_grid(v, dec):
            return False, [], f"json_grid_violation: f[{idx}]={v} (expected <={dec}d)"

    if not isinstance(b_arr, list) or len(b_arr) == 0 or not isinstance(e_arr, list):
        return False, [], "json_b_or_e_invalid"

    raw_body_mats: list[dict[str, Decimal]] = []
    for bi, b_item in enumerate(b_arr):
        if not isinstance(b_item, dict) or set(b_item.keys()) != {"r", "c", "fl", "p"}:
            return False, [], f"json_body_{bi}_keys_mismatch"
        fl = b_item["fl"]
        if not isinstance(fl, Decimal) or not _decimal_on_grid(fl, 2):
            return False, [], f"json_grid_violation: b[{bi}].fl={fl}"
        p_list = b_item["p"]
        if not isinstance(p_list, list) or len(p_list) == 0:
            return False, [], f"json_body_{bi}_empty_p"

        pos_mass_sum = Decimal("0")
        first_pos_mat: dict[str, Decimal] | None = None
        for pi, row in enumerate(p_list):
            if not isinstance(row, list) or len(row) != 20:
                return False, [], f"json_body_{bi}_p_{pi}_len_mismatch"
            if not isinstance(row[0], Decimal) or not _decimal_on_grid(row[0], 0):
                return False, [], f"json_body_{bi}_p_{pi}_meta_nonint"
            if not isinstance(row[1], Decimal) or not _decimal_on_grid(row[1], 0):
                return False, [], f"json_body_{bi}_p_{pi}_parent_nonint"
            for col_off, dec in enumerate(_P_NUM_DECIMALS):
                v = row[2 + col_off]
                if not isinstance(v, Decimal) or not _decimal_on_grid(v, dec):
                    return False, [], f"json_grid_violation: b[{bi}].p[{pi}][{2+col_off}]={v} (expected <={dec}d)"
            meta_i = int(row[0])
            sg = 1 if ((meta_i >> 2) & 1) == 0 else -1
            if sg >= 0:
                pos_mass_sum += row[13]
                if first_pos_mat is None:
                    first_pos_mat = {"friction": row[14], "stiffness": row[15], "yield_f": row[16]}
        if first_pos_mat is None:
            return False, [], f"json_body_{bi}_no_positive_nuxel"
        first_pos_mat["mass"] = pos_mass_sum
        raw_body_mats.append(first_pos_mat)

    for ei, erow in enumerate(e_arr):
        if not isinstance(erow, list) or len(erow) != 8:
            return False, [], f"json_edge_{ei}_len_mismatch"
        kind = erow[0]
        if kind == "J":
            for k_i, dec in enumerate(_EJ_NUM_DECIMALS):
                v = erow[5 + k_i]
                if not isinstance(v, Decimal) or not _decimal_on_grid(v, dec):
                    return False, [], f"json_grid_violation: e[{ei}][{5+k_i}]={v} (expected <={dec}d)"
        elif kind == "B":
            for k_i, dec in enumerate(_EB_NUM_DECIMALS):
                v = erow[5 + k_i]
                if not isinstance(v, Decimal) or not _decimal_on_grid(v, dec):
                    return False, [], f"json_grid_violation: e[{ei}][{5+k_i}]={v} (expected <={dec}d)"
        else:
            return False, [], f"json_edge_{ei}_unknown_kind"

    return True, raw_body_mats, None


def _extract_full_decimal_raw_materials(text: str) -> list[dict[str, Decimal]]:
    """Extract exact Decimal (mass, friction, stiffness, yield_f) per body from strict FullDecimal text."""
    s = text.strip()
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    body_mats: list[dict[str, Decimal]] = []
    cur_mass = Decimal("0")
    cur_first: dict[str, Decimal] | None = None
    in_body = False
    for ln in lines:
        cols = ln.split()
        h = cols[0]
        if h == "B":
            in_body = True
            cur_mass = Decimal("0")
            cur_first = None
        elif h == "P" and in_body:
            meta_i = int(cols[1])
            sg = 1 if ((meta_i >> 2) & 1) == 0 else -1
            if sg >= 0:
                cur_mass += Decimal(cols[14])
                if cur_first is None:
                    cur_first = {
                        "friction": Decimal(cols[15]),
                        "stiffness": Decimal(cols[16]),
                        "yield_f": Decimal(cols[17]),
                    }
        elif h == "/B" and in_body:
            assert cur_first is not None
            cur_first["mass"] = cur_mass
            body_mats.append(cur_first)
            in_body = False
    return body_mats


def _validate_opaque_quat_and_extract_bins(
    text: str, codec: str,
) -> tuple[bool, int, list[dict[str, int]], str | None]:
    """Validate Opaque10/8 smallest-3 quaternion bins WITHOUT silent repair (P0-5) and extract raw material bins.

    Exact analytical quantization overshoot bound for a valid unit quaternion encoded into n_bins:
      half_step = sqrt(2) / (2 * (n_bins - 2))
      Worst case at |a|=|b|=|c|=0.5: max(norm_sq + max_rem_sq) = 4*(0.5 + half_step)^2 <= 1 + 4*half_step + 4*half_step^2
      For 10-bit (n_bins=1024): 4*half_step = 0.00277 -> threshold 1.0035 allows 100% of legal SO(3) quats while
      strictly rejecting any out-of-domain bin triplet (e.g. (0.6, 0.6, 0.6) -> denom_sq=1.44)!
    """
    tok = _get_op_tok(codec)
    half_step = math.sqrt(2.0) / (2.0 * (tok.n_bins - 2))
    denom_tol = 4.0 * half_step + 4.0 * half_step * half_step + 5e-4  # ~0.0033 for 10-bit, ~0.012 for 8-bit
    norm_tol = 0.0035 if tok.n_bins >= 1024 else 0.012

    s = text.strip()
    start = s.find("<W>")
    end = s.find("</W>", start + 3) if start >= 0 else -1
    if start != 0 or end < 0 or (end + 4) != len(s) or s.count("<W>") != 1 or s.count("</W>") != 1:
        return False, 0, [], "opaque_framing_error"

    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    repair_attempts = 0
    raw_bins: list[dict[str, int]] = []
    cur_first: dict[str, int] | None = None
    in_body = False
    for ln in lines:
        cols = ln.split()
        h = cols[0]
        if h == "B":
            in_body = True
            cur_first = None
        elif h == "P" and in_body:
            if len(cols) != 21:
                return False, repair_attempts, [], "opaque_p_len_error"
            try:
                meta_i = int(cols[1])
                qa_b, qb_b, qc_b = int(cols[6]), int(cols[7]), int(cols[8])
                qa = tok._dequant(qa_b, "quat_s3", strict=True)
                qb = tok._dequant(qb_b, "quat_s3", strict=True)
                qc = tok._dequant(qc_b, "quat_s3", strict=True)
            except Exception as exc:
                return False, repair_attempts, [], f"opaque_bin_error: {exc}"
            norm_sq = qa * qa + qb * qb + qc * qc
            denom_sq = norm_sq + max(qa * qa, qb * qb, qc * qc)
            if denom_sq > 1.0:
                repair_attempts += 1
            if norm_sq > 1.0 + norm_tol or denom_sq > 1.0 + denom_tol:
                return False, repair_attempts, [], (
                    f"opaque_quat_out_of_domain: bins=({qa_b},{qb_b},{qc_b}) "
                    f"norm_sq={norm_sq:.5f} denom_sq={denom_sq:.5f}"
                )
            sg = 1 if ((meta_i >> 2) & 1) == 0 else -1
            if sg >= 0 and cur_first is None:
                cur_first = {
                    "mass_bin": int(cols[14]),
                    "friction_bin": int(cols[15]),
                    "stiffness_bin": int(cols[16]),
                    "yield_bin": int(cols[17]),
                }
        elif h == "/B" and in_body:
            if cur_first is not None:
                raw_bins.append(cur_first)
            in_body = False

    return True, repair_attempts, raw_bins, None


def strict_decode_v07(pred_text: str, codec: str) -> dict[str, Any]:
    """Strictly parse raw codec string, validate precision grids / quat domains, and canonicalize for evaluation."""
    bc = _base_codec(codec)
    out: dict[str, Any] = {
        "grammar_valid": False,
        "precision_grid_valid": False,
        "opaque_quat_domain_valid": True,
        "opaque_quat_repair_attempts": 0,
        "world": None,
        "canon_world": None,
        "canon_raw_decimals": {},
        "canon_raw_bins": {},
        "error": None,
    }
    if not isinstance(pred_text, str) or not pred_text.strip():
        out["error"] = "empty_prediction"
        return out

    raw_dec_list: list[dict[str, Decimal]] | None = None
    raw_bin_list: list[dict[str, int]] | None = None

    if bc == "compact_json":
        grid_ok, raw_dec_list, grid_err = _validate_compact_json_grid_and_extract(pred_text)
        out["precision_grid_valid"] = grid_ok
        if not grid_ok:
            out["error"] = grid_err
            return out
    elif bc in ("opaque_10bit", "opaque_8bit"):
        q_ok, q_rep, raw_bin_list, q_err = _validate_opaque_quat_and_extract_bins(pred_text, bc)
        out["opaque_quat_domain_valid"] = q_ok
        out["opaque_quat_repair_attempts"] = int(q_rep)
        if not q_ok:
            out["error"] = q_err
            return out
        out["precision_grid_valid"] = True
    else:
        out["precision_grid_valid"] = True

    try:
        raw_w = decode_world_codec(pred_text, codec=bc, strict=True)
    except Exception as exc:
        out["error"] = f"decode_error: {exc}"
        return out

    if bc in ("full_decimal", "full_decimal_anchored"):
        try:
            raw_dec_list = _extract_full_decimal_raw_materials(pred_text)
        except (InvalidOperation, ValueError, AssertionError) as exc:
            out["error"] = f"raw_decimal_extract_error: {exc}"
            return out

    # Preserve exact raw-body -> canonicalized-body mapping using rename_bodies=False first!
    w_keep_ids = canonicalize_world(raw_w, rename_bodies=False, rename_nuxels=False, compute_diag=False, mode="closest_identity")
    canon_w = canonicalize_world(raw_w, rename_bodies=True, rename_nuxels=True, compute_diag=False, mode="closest_identity")
    # Remove sub-ULP 4-decimal quantization residual of exact 90-deg octahedral symmetries (1/sqrt(2) -> 0.7071 leaves
    # |q_xyz| = 9.59e-6 rad, < 2e-5 << 1e-4 1-ULP) uniformly across ALL codecs so flat tabletops stay coplanar in MuJoCo!
    for b in canon_w.bodies:
        for p in b.nuxels:
            if float(np.max(np.abs(p.quat[1:]))) < 2e-5 and abs(float(p.quat[0])) > 1.0 - 1e-8:
                p.quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)

    raw_id_to_idx = {b.id: idx for idx, b in enumerate(raw_w.bodies)}
    canon_raw_dec: dict[str, dict[str, Decimal]] = {}
    canon_raw_bins: dict[str, dict[str, int]] = {}
    for b_keep, b_can in zip(w_keep_ids.bodies, canon_w.bodies):
        r_idx = raw_id_to_idx[b_keep.id]
        if raw_dec_list is not None and r_idx < len(raw_dec_list):
            canon_raw_dec[b_can.id] = raw_dec_list[r_idx]
        if raw_bin_list is not None and r_idx < len(raw_bin_list):
            canon_raw_bins[b_can.id] = raw_bin_list[r_idx]

    out.update({
        "grammar_valid": True,
        "world": raw_w,
        "canon_world": canon_w,
        "canon_raw_decimals": canon_raw_dec,
        "canon_raw_bins": canon_raw_bins,
        "error": None,
    })
    return out


# ==============================================================================
# 2. Symmetry-Invariant Geometry, Unified Matching & Physics Evaluation (G03-A)
# ==============================================================================

def _world_oriented_extents(nuxel) -> np.ndarray:
    return np.abs(quat_to_rotmat(nuxel.quat)) @ np.asarray(nuxel.size, dtype=float)


def _csg_body_sdf_agreement(body_a: NuxelBody, body_b: NuxelBody, grid_n: int = 6) -> float:
    p_a = next((p for p in body_a.nuxels if p.sign >= 0), body_a.nuxels[0])
    ext = _world_oriented_extents(p_a) * 1.25
    c = np.asarray(p_a.pos, dtype=float)
    xs = np.linspace(c[0] - ext[0], c[0] + ext[0], grid_n)
    ys = np.linspace(c[1] - ext[1], c[1] + ext[1], grid_n)
    zs = np.linspace(c[2] - ext[2], c[2] + ext[2], grid_n)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.column_stack((gx.ravel(), gy.ravel(), gz.ravel()))
    return float(np.mean((np.asarray(body_a.sdf(pts), dtype=float) <= 0.0) == (np.asarray(body_b.sdf(pts), dtype=float) <= 0.0)))


def _gt_gz(gt_record: dict) -> float:
    if "gravity_z" in gt_record.get("meta", {}):
        return float(gt_record["meta"]["gravity_z"])
    w = NuxelWorld.from_nuxir((gt_record.get("nuxir_json") or gt_record["physir_json"]), fmt="json")
    return float(w.field.gravity_mps2[2])


def _find_true_test_band(val: float, prop: str) -> tuple[float, float] | None:
    key = "mass_all" if prop == "mass" else ("yield_all" if prop == "yield_f" else prop)
    for lo, hi in MATERIAL_BANDS["test"][key]:
        if lo - 1e-9 <= val <= hi + 1e-9:
            return (lo, hi)
    return None


def _in_train_bands(val: float, prop: str) -> bool:
    key = "mass_all" if prop == "mass" else ("yield_all" if prop == "yield_f" else prop)
    return any(lo - 1e-9 <= val <= hi + 1e-9 for lo, hi in MATERIAL_BANDS["train"][key])


def gt_dynamic_objects_v07(gt_record: dict) -> tuple[NuxelWorld, list[dict[str, Any]]]:
    """Build canonicalized GT NuxelWorld and exact per-object metadata matched directly from canonical GT bodies (P0-7)."""
    raw_gt = NuxelWorld.from_nuxir((gt_record.get("nuxir_json") or gt_record["physir_json"]), fmt="json")
    gt_w = canonicalize_world(raw_gt, rename_bodies=True, rename_nuxels=True, compute_diag=False, mode="closest_identity")
    gt_dyn = [b for b in gt_w.bodies if b.regime != "fixed"]
    meta_objs = gt_record["meta"]["objects"]
    assert len(gt_dyn) == len(meta_objs), f"GT body count mismatch: {len(gt_dyn)} vs {len(meta_objs)}"

    # Estimate expected z for legacy metadata lacking explicit `z` so 3D Hungarian matching is exact
    base_top_z = 0.0
    for o in meta_objs:
        if o.get("kind") == "base_box" or o.get("role") == "stack_base":
            base_top_z = 2.0 * float(o["sz"]) + 0.001
    cost = np.zeros((len(meta_objs), len(gt_dyn)), dtype=float)
    for i, o in enumerate(meta_objs):
        if "z" in o:
            oz = float(o["z"])
        elif o.get("joint"):
            oz = float(o["sz"]) + 0.06
        elif o.get("stacked_on"):
            oz = base_top_z + float(o["sz"]) + 0.001
        else:
            oz = float(o["sz"]) + 0.001
        opos = np.array([float(o["x"]), float(o["y"]), oz], dtype=float)
        for j, gb in enumerate(gt_dyn):
            p0 = next(p for p in gb.nuxels if p.sign >= 0)
            reg_pen = 0.0 if gb.regime == o["regime"] else 5.0
            m_pen = abs(float(gb.total_mass_belief().mean) - float(o["mass"]))
            cost[i, j] = float(np.linalg.norm(p0.pos - opos)) + 0.5 * m_pen + reg_pen
    ri, ci = linear_sum_assignment(cost)

    objs: list[dict[str, Any]] = []
    for i, j in zip(ri, ci):
        o = meta_objs[i]
        gb = gt_dyn[j]
        gp = next(p for p in gb.nuxels if p.sign >= 0)
        gcav = next((p for p in gb.nuxels if p.sign < 0), None)
        entry = {
            "meta_idx": int(i),
            "canon_body_id": gb.id,
            "gt_body": gb,
            "pos": np.asarray(gb.com_world(), dtype=float),
            "outer_pos": np.asarray(gp.pos, dtype=float),
            "size": np.asarray(gp.size, dtype=float),
            "eps": np.asarray(gp.eps, dtype=float),
            "regime": gb.regime,
            "mass": float(o["mass"]),
            "friction": float(o["friction"]),
            "stiffness": float(o["stiffness"]),
            "yield_f": float(o["yield_f"]),
            "hollow": bool(gcav is not None),
            "wall": float(o["wall"]) if o.get("wall") is not None else None,
            "cav_pos": np.asarray(gcav.pos, dtype=float) if gcav is not None else None,
            "cav_size": np.asarray(gcav.size, dtype=float) if gcav is not None else None,
            "cav_eps": np.asarray(gcav.eps, dtype=float) if gcav is not None else None,
            "object_id": o.get("object_id", f"obj{i}"),
            "role": o.get("role"),
            "support_id": o.get("support_id"),
            "supported_child_id": o.get("supported_child_id"),
            "slide_axis": o.get("slide_axis"),
            "stacked_on": o.get("stacked_on"),
            "joint": o.get("joint"),
            "probe_normal_n": o.get("probe_normal_n"),
            "probe_dx_mm": o.get("probe_dx_mm"),
        }
        objs.append(entry)
    return gt_w, objs


def hungarian_geom_match_v07(
    gt_objs: list[dict[str, Any]],
    pr_dyn: list[NuxelBody],
) -> tuple[list[tuple[int, dict[str, Any], NuxelBody]], int]:
    """Single unified pure-geometric, order-invariant Hungarian matching (P0-9)."""
    n_g, n_p = len(gt_objs), len(pr_dyn)
    if n_g == 0 or n_p == 0:
        return [], abs(n_g - n_p)
    cost = np.zeros((n_g, n_p), dtype=float)
    for i, g in enumerate(gt_objs):
        g_sz = np.sort(g["size"])
        for j, pb in enumerate(pr_dyn):
            ps = next((p for p in pb.nuxels if p.sign >= 0), pb.nuxels[0])
            d3 = float(np.linalg.norm(pb.com_world() - g["pos"]))
            dsz = float(np.linalg.norm(np.sort(ps.size) - g_sz))
            cost[i, j] = d3 + 0.25 * dsz + 1e-12 * j
    ri, ci = linear_sum_assignment(cost)
    return [(int(i), gt_objs[i], pr_dyn[j]) for i, j in zip(ri, ci)], abs(n_g - n_p)


def _check_joint_edges_v07(
    gt_world: NuxelWorld,
    pred_world: NuxelWorld,
    gt_bid_to_pr_bid: dict[str, str],
) -> tuple[bool, str]:
    """Verify full JointEdge correspondence: (type, parent, child, axis, limit, friction, damping) (P0-9)."""
    gt_jnts = [e for e in gt_world.interactions if isinstance(e, JointEdge)]
    pr_jnts = [e for e in pred_world.interactions if isinstance(e, JointEdge)]
    if len(gt_jnts) != len(pr_jnts):
        return False, "count_mismatch"
    if not gt_jnts:
        return True, "ok"
    pr_bmap = {b.id: b for b in pred_world.bodies}
    used_pr: set[int] = set()
    for ge in gt_jnts:
        g_ba, g_bb = ge.pair[0].split(".", 1)[0], ge.pair[1].split(".", 1)[0]
        exp_ba = gt_bid_to_pr_bid.get(g_ba)
        exp_bb = gt_bid_to_pr_bid.get(g_bb)
        if exp_ba is None or exp_bb is None:
            return False, "unmatched_endpoint"
        g_ax = np.asarray(ge.axis, dtype=float)
        g_ax = g_ax / max(float(np.linalg.norm(g_ax)), 1e-12)
        g_lim = float(ge.limits[1])
        g_fr = float(ge.static_friction_belief.mean)
        g_dp = float(ge.damping_belief.mean)
        matched = False
        best_reason = "body_pair_mismatch"
        for pi, pe in enumerate(pr_jnts):
            if pi in used_pr:
                continue
            p_ba, p_bb = pe.pair[0].split(".", 1)[0], pe.pair[1].split(".", 1)[0]
            if p_ba != exp_ba or p_bb != exp_bb:
                continue
            if p_bb not in pr_bmap or pr_bmap[p_bb].regime != "articulated":
                best_reason = "child_regime_mismatch"
                continue
            if pe.joint_type != ge.joint_type:
                best_reason = "joint_type_mismatch"
                continue
            p_ax = np.asarray(pe.axis, dtype=float)
            p_ax = p_ax / max(float(np.linalg.norm(p_ax)), 1e-12)
            if float(np.dot(p_ax, g_ax)) < 0.99:
                best_reason = "axis_mismatch"
                continue
            if abs(float(pe.limits[1]) - g_lim) >= 0.02:
                best_reason = "limit_mismatch"
                continue
            if abs(float(pe.static_friction_belief.mean) - g_fr) / max(g_fr, 0.1) >= 0.15:
                best_reason = "friction_mismatch"
                continue
            if abs(float(pe.damping_belief.mean) - g_dp) / max(g_dp, 0.1) >= 0.15:
                best_reason = "damping_mismatch"
                continue
            used_pr.add(pi)
            matched = True
            break
        if not matched:
            return False, best_reason
    return True, "ok"


def _get_gt_rollout_ref_v07(
    cache_key: str,
    gt_record: dict,
    gt_world: NuxelWorld,
    gt_objs: list[dict[str, Any]],
    verifier,
    cache: dict | None,
) -> dict[str, Any]:
    if cache is not None and cache_key in cache:
        return cache[cache_key]

    gz = _gt_gz(gt_record)
    r_rest = verifier.verify_rollout(gt_world, duration_s=0.30)
    is_multiobj = any(o.get("role") is not None for o in gt_objs) or ("k_bodies" in gt_record)
    oid_to_gidx = {o["object_id"]: idx for idx, o in enumerate(gt_objs)}

    probes: list[dict[str, Any]] = []
    if is_multiobj:
        # Axis 4 independent per-object probe policy (R2-P0-3: ZERO global is_stacked skip!)
        for idx, g in enumerate(gt_objs):
            gt_bid = g["canon_body_id"]
            role = g["role"]
            if role == "drawer":
                f_vec = np.array([8.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
                r = verifier.verify_rollout(gt_world, applied_forces={gt_bid: f_vec}, duration_s=0.25)
                p0 = np.asarray(r["initial_poses"][gt_bid]["pos"], dtype=float)
                p1 = np.asarray(r["final_poses"][gt_bid]["pos"], dtype=float)
                probes.append({
                    "g_idx": idx, "kind": "mo_drawer", "force": f_vec, "duration_s": 0.25,
                    "gt_passed": bool(r["passed"]), "gt_disp": (p1 - p0).tolist(),
                })
            elif role == "stack_top":
                fz = 1.45 * float(g["mass"]) * abs(gz)
                f_lift = np.array([0.0, 0.0, fz, 0.0, 0.0, 0.0], dtype=float)
                r = verifier.verify_rollout(gt_world, applied_forces={gt_bid: f_lift}, duration_s=0.25)
                p0 = np.asarray(r["initial_poses"][gt_bid]["pos"], dtype=float)
                p1 = np.asarray(r["final_poses"][gt_bid]["pos"], dtype=float)
                probes.append({
                    "g_idx": idx, "kind": "mo_lift", "force": f_lift, "duration_s": 0.25,
                    "gt_passed": bool(r["passed"]), "gt_disp": (p1 - p0).tolist(),
                })
            elif role == "stack_base":
                child_idx = oid_to_gidx[g["supported_child_id"]]
                child_bid = gt_objs[child_idx]["canon_body_id"]
                probes.append({
                    "g_idx": idx, "kind": "mo_stack_base", "child_g_idx": child_idx,
                    "gt_base_final_pos": r_rest["final_poses"][gt_bid]["pos"],
                    "gt_top_final_pos": r_rest["final_poses"][child_bid]["pos"],
                })
            elif role == "free":
                fz = 1.45 * float(g["mass"]) * abs(gz)
                f_lift = np.array([0.0, 0.0, fz, 0.0, 0.0, 0.0], dtype=float)
                rl = verifier.verify_rollout(gt_world, applied_forces={gt_bid: f_lift}, duration_s=0.25)
                p0_l = np.asarray(rl["initial_poses"][gt_bid]["pos"], dtype=float)
                p1_l = np.asarray(rl["final_poses"][gt_bid]["pos"], dtype=float)
                probes.append({
                    "g_idx": idx, "kind": "mo_lift", "force": f_lift, "duration_s": 0.25,
                    "gt_passed": bool(rl["passed"]), "gt_disp": (p1_l - p0_l).tolist(),
                })
                ax_v = _CARDINAL_VECS[g["slide_axis"]]
                f_mag = (float(g["friction"]) + 0.35) * float(g["mass"]) * abs(gz)
                f_slide = np.array([f_mag * ax_v[0], f_mag * ax_v[1], 0.0, 0.0, 0.0, 0.0], dtype=float)
                rs = verifier.verify_rollout(gt_world, applied_forces={gt_bid: f_slide}, duration_s=0.15)
                p0_s = np.asarray(rs["initial_poses"][gt_bid]["pos"], dtype=float)
                p1_s = np.asarray(rs["final_poses"][gt_bid]["pos"], dtype=float)
                probes.append({
                    "g_idx": idx, "kind": "mo_slide", "force": f_slide, "duration_s": 0.15,
                    "gt_passed": bool(rs["passed"]),
                    "gt_target_tipped": bool(gt_bid in rs["tipping_events"]),
                    "gt_target_crushed": bool(gt_bid in rs["crush_events"]),
                    "gt_penetration_m": float(rs["max_penetration_m"]),
                    "gt_disp": (p1_s - p0_s).tolist(),
                })
            else:
                raise ValueError(f"Unknown Axis 4 object role: {role!r}")
    else:
        # Legacy single/two-object suites (canonicalized world -> 100% symmetry-invariant parity!)
        is_stacked = (
            gt_record.get("archetype") in ("stacked_blocks", "two_obj_stacked")
            or any(g.get("stacked_on") for g in gt_objs)
        )
        targets = [(i, g) for i, g in enumerate(gt_objs) if g.get("stacked_on")] if is_stacked else list(enumerate(gt_objs))
        if not targets:
            targets = list(enumerate(gt_objs))
        for idx, g in targets:
            gt_bid = g["canon_body_id"]
            if g.get("joint"):
                f_vec = np.array([8.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
                r = verifier.verify_rollout(gt_world, applied_forces={gt_bid: f_vec}, duration_s=0.25)
                p0 = np.asarray(r["initial_poses"][gt_bid]["pos"], dtype=float)
                p1 = np.asarray(r["final_poses"][gt_bid]["pos"], dtype=float)
                probes.append({
                    "g_idx": idx, "kind": "leg_joint", "force": f_vec, "duration_s": 0.25,
                    "gt_passed": bool(r["passed"]), "gt_disp": (p1 - p0).tolist(),
                })
            else:
                fz = 1.45 * float(g["mass"]) * abs(gz)
                f_lift = np.array([0.0, 0.0, fz, 0.0, 0.0, 0.0], dtype=float)
                rl = verifier.verify_rollout(gt_world, applied_forces={gt_bid: f_lift}, duration_s=0.25)
                p0_l = np.asarray(rl["initial_poses"][gt_bid]["pos"], dtype=float)
                p1_l = np.asarray(rl["final_poses"][gt_bid]["pos"], dtype=float)
                probes.append({
                    "g_idx": idx, "kind": "leg_lift", "force": f_lift, "duration_s": 0.25,
                    "gt_passed": bool(rl["passed"]), "gt_disp": (p1_l - p0_l).tolist(),
                })
                if not g.get("stacked_on"):
                    fx = (float(g["friction"]) + 0.35) * float(g["mass"]) * abs(gz)
                    f_slide = np.array([fx, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
                    rs = verifier.verify_rollout(gt_world, applied_forces={gt_bid: f_slide}, duration_s=0.25)
                    p0_s = np.asarray(rs["initial_poses"][gt_bid]["pos"], dtype=float)
                    p1_s = np.asarray(rs["final_poses"][gt_bid]["pos"], dtype=float)
                    probes.append({
                        "g_idx": idx, "kind": "leg_slide", "force": f_slide, "duration_s": 0.25,
                        "gt_passed": bool(rs["passed"]),
                        "gt_target_tipped": bool(gt_bid in rs["tipping_events"]),
                        "gt_target_crushed": bool(gt_bid in rs["crush_events"]),
                        "gt_penetration_m": float(rs["max_penetration_m"]),
                        "gt_disp": (p1_s - p0_s).tolist(),
                    })

    ref = {
        "is_multiobj": is_multiobj,
        "gt_rest_passed": bool(r_rest["passed"] and r_rest.get("rest_stable", True)),
        "eligible_probe_count": len(probes),
        "probes": probes,
    }
    if cache is not None:
        cache[cache_key] = ref
    return ref


def compute_direct_codec_optimal_v07(
    q_m: Decimal, q_mu: Decimal, q_k: Decimal, codec: str,
) -> tuple[tuple[float, float, float], tuple[Decimal, Decimal, Decimal], tuple[int | None, int | None, int | None]]:
    """Compute TRUE direct Q_codec(q*) optimal values (Decimal 0-ULP targets or exact Opaque10 bins)."""
    dm = q_m.quantize(Decimal("0.01"), rounding=ROUND_HALF_EVEN)
    dmu = q_mu.quantize(Decimal("0.01"), rounding=ROUND_HALF_EVEN)
    dk = q_k.quantize(Decimal("1"), rounding=ROUND_HALF_EVEN)
    bc = _base_codec(codec)
    if bc in ("opaque_10bit", "opaque_8bit"):
        tok = _get_op_tok(bc)
        bm = int(tok._quant(math.log10(max(float(q_m), 1e-12)), "log_mass", {}))
        bmu = int(tok._quant(math.log10(max(float(q_mu), 1e-12)), "log_friction", {}))
        bk = int(tok._quant(math.log10(max(float(q_k), 1e-12)), "log_stiffness", {}))
        m_v = float(10.0 ** tok._dequant(bm, "log_mass"))
        mu_v = float(10.0 ** tok._dequant(bmu, "log_friction"))
        k_v = float(10.0 ** tok._dequant(bk, "log_stiffness"))
        return (m_v, mu_v, k_v), (dm, dmu, dk), (bm, bmu, bk)
    return (float(dm), float(dmu), float(dk)), (dm, dmu, dk), (None, None, None)


def evaluate_world_v07(
    pred_text: str,
    gt_record: dict,
    codec: str,
    suite_name: str = "eval",
    verifier=None,
    gt_rollout_cache: dict | None = None,
    mj_ver: str = "4.1.0",
) -> dict[str, Any]:
    """Standalone symmetry-invariant, strict-grid, unified-matching v0.7 world evaluator (G03-A/C, R2-P0-3)."""
    gt_w, gt_objs = gt_dynamic_objects_v07(gt_record)
    gz = _gt_gz(gt_record)
    g_mag = abs(gz)
    bc = _base_codec(codec)

    # Unconditional specified-encoder quantization reference error (independent of model output, P0-14)
    oqs_all = gt_record.get("obs_quotients", [])
    obs_meas_all = gt_record.get("obs_measurements", [])
    uncond_eq_vals: list[float] = []
    obs_by_meta_idx: dict[int, dict] = {}
    for oq in oqs_all:
        oidx = int(oq["obj_idx"])
        obs_p = obs_meas_all[oidx] if oidx < len(obs_meas_all) else oq
        obs_by_meta_idx[oidx] = obs_p
        qm = Decimal(obs_p["w_str"]) / Decimal(f"{g_mag:.2f}")
        qmu = Decimal(obs_p["fb_str"]) / Decimal(f"{float(obs_p['probe_normal_n']):.2f}")
        qk = Decimal(obs_p["fc_str"]) / Decimal(f"{float(obs_p['probe_dx_mm']) / 1000.0:.4f}")
        opt_f, _, _ = compute_direct_codec_optimal_v07(qm, qmu, qk, bc)
        for qstar, qopt in ((float(qm), opt_f[0]), (float(qmu), opt_f[1]), (float(qk), opt_f[2])):
            uncond_eq_vals.append(100.0 * abs(qopt - qstar) / max(qstar, 1e-9))

    has_obs_quotients = len(obs_by_meta_idx) > 0
    is_multiobj = any(o.get("role") is not None for o in gt_objs) or ("k_bodies" in gt_record)
    if verifier is not None:
        if is_multiobj:
            expected_eligible_probes = sum(2 if o.get("role") == "free" else 1 for o in gt_objs)
        else:
            expected_eligible_probes = 1
    else:
        expected_eligible_probes = 0

    dec = strict_decode_v07(pred_text, codec=codec)
    base_res: dict[str, Any] = {
        "id": gt_record["id"],
        "suite": suite_name,
        "archetype": gt_record.get("archetype", gt_record["meta"].get("archetype")),
        "k_bodies": int(gt_record.get("k_bodies", len(gt_objs))),
        "gravity_band": gt_record.get("gravity_band", gt_record["meta"].get("gravity_band")),
        "grammar_valid": bool(dec["grammar_valid"]),
        "precision_grid_valid": bool(dec["precision_grid_valid"]),
        "opaque_quat_domain_valid": bool(dec["opaque_quat_domain_valid"]),
        "opaque_quat_repair_attempts": int(dec["opaque_quat_repair_attempts"]),
        "parse_error": dec["error"],
        "gravity_ok": False,
        "table_geom_ok": False,
        "joint_edge_ok": False,
        "joint_edge_diag": "parse_failed" if not dec["grammar_valid"] else "unchecked",
        "csg_geometry_ok": False,
        "has_hollow": any(g["hollow"] for g in gt_objs),
        "csg_hollow_ok": (False if any(g["hollow"] for g in gt_objs) else None),
        "full_scene_geom_ok": False,
        "acc_material_1pct": False,
        "acc_material_3pct": False,
        "acc_material_5pct": False,
        "has_obs_quotients": bool(has_obs_quotients),
        "codec_optimal_exact": (False if has_obs_quotients else None),
        "div_err_2pct": (False if has_obs_quotients else None),
        "div_err_5pct": (False if has_obs_quotients else None),
        "e_arithmetic_pct": None,
        "e_arithmetic_capped_pct": (ERROR_CAPS_V07["e_arithmetic_pct"] if has_obs_quotients else None),
        "e_physical_pct": None,
        "e_quant_reference_pct": float(np.mean(uncond_eq_vals)) if uncond_eq_vals else None,
        "pos_err_mm": None,
        "ext_err_mm": None,
        "table_ext_err_mm": None,
        "heldout_band_hit_rate": 0.0,
        "seen_snap_rate": 0.0,
        "mujoco_stable": False,
        "gt_controlled_rollout_ok": False,
        "executed_probe_count": 0,
        "eligible_probe_count": int(expected_eligible_probes),
        "obj_pass_flags": [False] * len(gt_objs),
        "s_joint_dyn": False,
        "s_joint_full": False,
        "mujoco_diag": "parse_failed" if not dec["grammar_valid"] else "mujoco_unavailable",
    }
    if not dec["grammar_valid"]:
        return base_res

    pw: NuxelWorld = dec["canon_world"]
    canon_raw_dec = dec["canon_raw_decimals"]
    canon_raw_bins = dec["canon_raw_bins"]

    # 1. Gravity check
    gz_pr = float(pw.field.gravity_mps2[2])
    gxy_pr = float(np.hypot(pw.field.gravity_mps2[0], pw.field.gravity_mps2[1]))
    gravity_ok = (abs(gz_pr - gz) < 0.30) and (gxy_pr < 0.20)

    # 2. Fixed table check (on canonicalized world!)
    gt_fixed = [b for b in gt_w.bodies if b.regime == "fixed"]
    pr_fixed = [b for b in pw.bodies if b.regime == "fixed"]
    table_geom_ok = False
    table_ext_err_mm = None
    gt_bid_to_pr_bid: dict[str, str] = {}
    if len(gt_fixed) == len(pr_fixed) == 1 and len(pr_fixed[0].nuxels) == 1:
        gt_bid_to_pr_bid[gt_fixed[0].id] = pr_fixed[0].id
        gt_tp, pr_tp = gt_fixed[0].nuxels[0], pr_fixed[0].nuxels[0]
        t_pos_err = float(np.linalg.norm(pr_tp.pos - gt_tp.pos))
        t_ext_err = float(np.linalg.norm(_world_oriented_extents(pr_tp) - _world_oriented_extents(gt_tp)))
        t_eps_err = float(np.max(np.abs(np.asarray(pr_tp.eps) - np.asarray(gt_tp.eps))))
        table_ext_err_mm = float(1000.0 * t_ext_err)
        table_geom_ok = bool(t_pos_err < 0.015 and t_ext_err < 0.008 and t_eps_err < 0.05)

    # 3. Single unified pure-geometric Hungarian matching (P0-9)
    pr_dyn = [b for b in pw.bodies if b.regime != "fixed"]
    pairs, unmatched = hungarian_geom_match_v07(gt_objs, pr_dyn)
    for _gi, g, pb in pairs:
        gt_bid_to_pr_bid[g["canon_body_id"]] = pb.id

    # 4. Full JointEdge check
    if unmatched == 0:
        joint_edge_ok, joint_edge_diag = _check_joint_edges_v07(gt_w, pw, gt_bid_to_pr_bid)
    else:
        joint_edge_ok, joint_edge_diag = False, "body_count_unmatched"

    pos_errs, size_errs, ext_errs = [], [], []
    mat_rel_errs = {"mass": [], "friction": [], "stiffness": [], "yield_f": []}
    band_hits, seen_snaps = [], []
    obj_geom_ok = [False] * len(gt_objs)
    obj_mat5_ok = [False] * len(gt_objs)
    obj_mat3_ok = [False] * len(gt_objs)
    obj_mat1_ok = [False] * len(gt_objs)
    obj_regime_ok = [False] * len(gt_objs)
    obj_csg_ok = [False] * len(gt_objs)
    hollow_csg_checks: list[bool] = []

    e_arith_vals: list[float] = []
    e_phys_vals: list[float] = []
    codec_opt_all = (unmatched == 0 and len(obs_by_meta_idx) > 0)

    for g_idx, g, pb in pairs:
        gb = g["gt_body"]
        gt_solid = next(p for p in gb.nuxels if p.sign >= 0)
        pos_nuxels = [p for p in pb.nuxels if p.sign >= 0]
        p_solid = pos_nuxels[0] if pos_nuxels else pb.nuxels[0]

        p_err = float(np.linalg.norm(pb.com_world() - g["pos"]))
        s_err = float(np.linalg.norm(np.sort(p_solid.size) - np.sort(g["size"])))
        e_err = float(np.linalg.norm(_world_oriented_extents(p_solid) - _world_oriented_extents(gt_solid)))
        eps_err = float(np.max(np.abs(np.asarray(p_solid.eps) - np.asarray(gt_solid.eps))))
        pos_errs.append(p_err)
        size_errs.append(s_err)
        ext_errs.append(e_err)

        reg_ok = (pb.regime == g["regime"])
        obj_regime_ok[g_idx] = reg_ok

        # CSG cavity & 216-pt SDF verification
        cavs = [p for p in pb.nuxels if p.sign < 0]
        if g["hollow"]:
            if len(cavs) == 1 and len(pos_nuxels) == 1:
                c = cavs[0]
                gt_cav = next(p for p in gb.nuxels if p.sign < 0)
                c_pos_err = float(np.linalg.norm(c.pos - gt_cav.pos))
                c_ext_err = float(np.linalg.norm(_world_oriented_extents(c) - _world_oriented_extents(gt_cav)))
                c_eps_err = float(np.max(np.abs(np.asarray(c.eps) - np.asarray(gt_cav.eps))))
                sdf_agree = _csg_body_sdf_agreement(gb, pb, grid_n=6)
                csg_ok = bool(
                    c.sign == -1 and c.level == 1 and c.parent_pid == "p0"
                    and abs(c.belief.mass_kg.mean) < 1e-9
                    and c_pos_err < 0.005 and c_ext_err < 0.005 and c_eps_err < 0.05 and sdf_agree >= 0.95
                )
            else:
                csg_ok = False
            hollow_csg_checks.append(csg_ok)
        else:
            csg_ok = (len(cavs) == 0)
        obj_csg_ok[g_idx] = csg_ok

        # Check solid SDF agreement too for non-axisymmetric illegal-rotation rejection!
        solid_sdf_ok = True if g["hollow"] else (_csg_body_sdf_agreement(gb, pb, grid_n=6) >= 0.95)
        obj_geom_ok[g_idx] = bool(
            len(pos_nuxels) == 1 and p_err < 0.015 and e_err < 0.008 and eps_err < 0.05 and csg_ok and solid_sdf_ok
        )

        # Material checks
        pr_vals = {
            "mass": float(pb.total_mass_belief().mean),
            "friction": float(p_solid.belief.friction.mean),
            "stiffness": float(p_solid.belief.stiffness_npm.mean),
            "yield_f": float(p_solid.belief.yield_force_n.mean),
        }
        ok5 = ok3 = ok1 = True
        for prop in ("mass", "friction", "stiffness", "yield_f"):
            rel = abs(pr_vals[prop] - g[prop]) / max(g[prop], 1e-6)
            mat_rel_errs[prop].append(rel)
            if rel >= 0.05:
                ok5 = False
            if rel >= 0.03:
                ok3 = False
            if rel >= 0.01:
                ok1 = False
            tb = _find_true_test_band(g[prop], prop)
            if tb is not None:
                band_hits.append(bool(tb[0] - 1e-9 <= pr_vals[prop] <= tb[1] + 1e-9))
            seen_snaps.append(_in_train_bands(pr_vals[prop], prop))
        obj_mat5_ok[g_idx], obj_mat3_ok[g_idx], obj_mat1_ok[g_idx] = ok5, ok3, ok1

        # Exact Decimal (0-ULP) / raw integer bin Codec-Optimal Exact + E_arith (P0-4, P0-5)
        obs_p = obs_by_meta_idx.get(g["meta_idx"])
        if obs_p is not None:
            qm_dec = Decimal(obs_p["w_str"]) / Decimal(f"{g_mag:.2f}")
            qmu_dec = Decimal(obs_p["fb_str"]) / Decimal(f"{float(obs_p['probe_normal_n']):.2f}")
            qk_dec = Decimal(obs_p["fc_str"]) / Decimal(f"{float(obs_p['probe_dx_mm']) / 1000.0:.4f}")
            _, (dm_opt, dmu_opt, dk_opt), (bm_opt, bmu_opt, bk_opt) = compute_direct_codec_optimal_v07(qm_dec, qmu_dec, qk_dec, bc)

            for pval, qstar, qgt in (
                (pr_vals["mass"], float(qm_dec), g["mass"]),
                (pr_vals["friction"], float(qmu_dec), g["friction"]),
                (pr_vals["stiffness"], float(qk_dec), g["stiffness"]),
            ):
                e_arith_vals.append(100.0 * abs(pval - qstar) / max(qstar, 1e-9))
                e_phys_vals.append(100.0 * abs(pval - qgt) / max(qgt, 1e-9))

            if bc in ("opaque_10bit", "opaque_8bit"):
                rb = canon_raw_bins.get(pb.id)
                if (
                    rb is None
                    or rb["mass_bin"] != bm_opt
                    or rb["friction_bin"] != bmu_opt
                    or rb["stiffness_bin"] != bk_opt
                ):
                    codec_opt_all = False
            else:
                rd = canon_raw_dec.get(pb.id)
                if (
                    rd is None
                    or rd["mass"] != dm_opt
                    or rd["friction"] != dmu_opt
                    or rd["stiffness"] != dk_opt
                ):
                    codec_opt_all = False

    csg_geometry_ok = bool(unmatched == 0 and all(obj_csg_ok))
    has_hollow = any(g["hollow"] for g in gt_objs)
    csg_hollow_ok = bool(unmatched == 0 and bool(hollow_csg_checks) and all(hollow_csg_checks)) if has_hollow else None
    all_regimes_ok = bool(unmatched == 0 and all(obj_regime_ok) and len(gt_fixed) == len(pr_fixed))
    topo_strict_ok = bool(all_regimes_ok and csg_geometry_ok and joint_edge_ok)
    full_scene_geom_ok = bool(unmatched == 0 and table_geom_ok and all(obj_geom_ok))
    acc_mat5 = bool(unmatched == 0 and all(obj_mat5_ok))
    acc_mat3 = bool(unmatched == 0 and all(obj_mat3_ok))
    acc_mat1 = bool(unmatched == 0 and all(obj_mat1_ok))

    # 5. MuJoCo 4.1.0 physics rollouts on CANONICALIZED pred_world (P0-3, R2-P0-3)
    mj_stable = False
    gt_rollout_ok = False
    mj_diag = "mujoco_unavailable"
    executed_probes = 0
    eligible_probes = 0
    obj_probes_ok = [True] * len(gt_objs)

    if verifier is not None:
        import mujoco  # strict runtime presence

        probe_sig = tuple((o.get("probe_normal_n"), o.get("probe_dx_mm"), o.get("role"), o.get("slide_axis")) for o in gt_objs)
        wh = gt_record.get("canonical_nuxir_sha256", gt_record.get("world_hash", ""))
        cache_key = f"{suite_name}|{gt_record['id']}|{wh}|{gz}|{probe_sig}|{mj_ver}"
        # GT reference rollout: NEVER catch unexpected exceptions (fail-fast R2-P0-3!)
        gt_ref = _get_gt_rollout_ref_v07(cache_key, gt_record, gt_w, gt_objs, verifier, gt_rollout_cache)
        eligible_probes = int(gt_ref["eligible_probe_count"])

        # Predicted world rest rollout: catch ONLY mujoco.FatalError from malformed predicted physics (fail-fast P1-4)!
        try:
            rest_roll = verifier.verify_rollout(pw, duration_s=0.30)
            mj_stable = bool(rest_roll["passed"] and rest_roll.get("rest_stable", True))
            mj_diag = rest_roll["diagnostics_text"]
        except mujoco.FatalError as exc:
            mj_stable = False
            mj_diag = f"pred_mujoco_compile_error: {exc}"
            rest_roll = None

        pred_by_gidx = {gi: pb for gi, _, pb in pairs}
        if mj_stable and rest_roll is not None and unmatched == 0:
            all_ok = True
            for spec in gt_ref["probes"]:
                gi = int(spec["g_idx"])
                if gi not in pred_by_gidx:
                    obj_probes_ok[gi] = False
                    all_ok = False
                    continue
                pb = pred_by_gidx[gi]
                kind = spec["kind"]
                try:
                    if kind == "mo_stack_base":
                        ci = int(spec["child_g_idx"])
                        if ci not in pred_by_gidx:
                            obj_probes_ok[gi] = False
                            all_ok = False
                            continue
                        pb_top = pred_by_gidx[ci]
                        fb = rest_roll["final_poses"][pb.id]
                        ft = rest_roll["final_poses"][pb_top.id]
                        p_b = np.asarray(fb["pos"], dtype=float)
                        p_t = np.asarray(ft["pos"], dtype=float)
                        gt_b = np.asarray(spec["gt_base_final_pos"], dtype=float)
                        gt_t = np.asarray(spec["gt_top_final_pos"], dtype=float)
                        ok_one = bool(
                            fb.get("lin_speed", rest_roll["max_final_speed_mps"]) < 0.05
                            and fb.get("ang_speed", rest_roll["max_final_ang_speed_radps"]) < 0.5
                            and abs(p_b[2] - gt_b[2]) < 0.005
                            and abs(p_t[2] - gt_t[2]) < 0.008
                            and float(np.linalg.norm(p_t[:2] - p_b[:2])) < 0.015
                        )
                        executed_probes += 1
                    elif kind == "mo_drawer":
                        pr_r = verifier.verify_rollout(pw, applied_forces={pb.id: spec["force"]}, duration_s=spec["duration_s"])
                        d_pr = np.asarray(pr_r["final_poses"][pb.id]["pos"], dtype=float) - np.asarray(pr_r["initial_poses"][pb.id]["pos"], dtype=float)
                        d_gt = np.asarray(spec["gt_disp"], dtype=float)
                        ok_one = bool(bool(pr_r["passed"]) == bool(spec["gt_passed"]) and float(np.linalg.norm(d_pr - d_gt)) < 0.035)
                        executed_probes += 1
                    elif kind == "mo_lift":
                        pr_r = verifier.verify_rollout(pw, applied_forces={pb.id: spec["force"]}, duration_s=spec["duration_s"])
                        d_pr = np.asarray(pr_r["final_poses"][pb.id]["pos"], dtype=float) - np.asarray(pr_r["initial_poses"][pb.id]["pos"], dtype=float)
                        d_gt = np.asarray(spec["gt_disp"], dtype=float)
                        ok_one = bool(bool(pr_r["passed"]) == bool(spec["gt_passed"]) and float(np.linalg.norm(d_pr - d_gt)) < 0.035)
                        executed_probes += 1
                    elif kind == "mo_slide":
                        pr_r = verifier.verify_rollout(pw, applied_forces={pb.id: spec["force"]}, duration_s=spec["duration_s"])
                        d_pr = np.asarray(pr_r["final_poses"][pb.id]["pos"], dtype=float) - np.asarray(pr_r["initial_poses"][pb.id]["pos"], dtype=float)
                        d_gt = np.asarray(spec["gt_disp"], dtype=float)
                        ok_one = bool(
                            bool(pr_r["passed"]) == bool(spec["gt_passed"])
                            and ((pb.id in pr_r["tipping_events"]) == spec["gt_target_tipped"])
                            and ((pb.id in pr_r["crush_events"]) == spec["gt_target_crushed"])
                            and float(np.linalg.norm(d_pr - d_gt)) < 0.025
                        )
                        executed_probes += 1
                    elif kind == "leg_joint":
                        pr_r = verifier.verify_rollout(pw, applied_forces={pb.id: spec["force"]}, duration_s=spec["duration_s"])
                        d_pr = np.asarray(pr_r["final_poses"][pb.id]["pos"], dtype=float) - np.asarray(pr_r["initial_poses"][pb.id]["pos"], dtype=float)
                        d_gt = np.asarray(spec["gt_disp"], dtype=float)
                        ok_one = bool(
                            pr_r["passed"] and d_pr[0] > 0.025 and abs(d_pr[1]) < 0.02 and abs(d_pr[2]) < 0.02
                            and abs(d_pr[0] - d_gt[0]) <= max(0.03, 0.35 * abs(d_gt[0]))
                        )
                        executed_probes += 1
                    elif kind == "leg_lift":
                        pr_r = verifier.verify_rollout(pw, applied_forces={pb.id: spec["force"]}, duration_s=spec["duration_s"])
                        dz_pr = float(pr_r["final_poses"][pb.id]["pos"][2] - pr_r["initial_poses"][pb.id]["pos"][2])
                        dz_gt = float(spec["gt_disp"][2])
                        ok_one = bool(pr_r["passed"] and dz_pr > 0.015 and abs(dz_pr - dz_gt) <= max(0.012, 0.30 * abs(dz_gt)))
                        executed_probes += 1
                    elif kind == "leg_slide":
                        pr_r = verifier.verify_rollout(pw, applied_forces={pb.id: spec["force"]}, duration_s=spec["duration_s"])
                        dx_pr = float(pr_r["final_poses"][pb.id]["pos"][0] - pr_r["initial_poses"][pb.id]["pos"][0])
                        dx_gt = float(spec["gt_disp"][0])
                        if spec["gt_passed"]:
                            ok_one = bool(pr_r["passed"] and abs(dx_pr - dx_gt) <= max(0.012, 0.30 * abs(dx_gt)))
                        else:
                            ok_one = bool(
                                pr_r["all_finite"]
                                and pr_r["max_penetration_m"] <= max(0.015, spec["gt_penetration_m"] + 0.005)
                                and ((pb.id in pr_r["tipping_events"]) == spec["gt_target_tipped"])
                                and ((pb.id in pr_r["crush_events"]) == spec["gt_target_crushed"])
                                and abs(dx_pr - dx_gt) <= max(0.015, 0.30 * abs(dx_gt))
                            )
                        executed_probes += 1
                    else:
                        raise ValueError(f"Unknown probe kind: {kind!r}")
                except mujoco.FatalError:
                    # Do NOT count aborted/crashed probes as executed, and never swallow internal ValueError bugs (P1-4)!
                    ok_one = False

                if not ok_one:
                    obj_probes_ok[gi] = False
                    all_ok = False
            # Strict coverage rule (R2-P0-3): executed_probe_count MUST equal eligible_probe_count!
            gt_rollout_ok = bool(all_ok and executed_probes == eligible_probes and eligible_probes > 0)
        else:
            obj_probes_ok = [False] * len(gt_objs)

    pos_mm = float(1000.0 * np.mean(pos_errs)) if pos_errs else None
    size_mm = float(1000.0 * np.mean(size_errs)) if size_errs else None
    ext_mm = float(1000.0 * np.mean(ext_errs)) if ext_errs else None
    s_joint_dyn = bool(
        gravity_ok and topo_strict_ok and unmatched == 0
        and pos_mm is not None and pos_mm < 15.0 and size_mm is not None and size_mm < 8.0
        and acc_mat5 and mj_stable and gt_rollout_ok
    )
    s_joint_full = bool(s_joint_dyn and full_scene_geom_ok)

    # Per-object joint pass flags for p_obj(K) vs p_obj(1)^K (P1-13)
    obj_pass_flags = [
        bool(obj_geom_ok[i] and obj_regime_ok[i] and obj_mat5_ok[i] and (obj_probes_ok[i] if verifier is not None else True))
        for i in range(len(gt_objs))
    ]

    e_arith_mean = float(np.mean(e_arith_vals)) if (has_obs_quotients and e_arith_vals and unmatched == 0) else None
    cap_ea = ERROR_CAPS_V07["e_arithmetic_pct"]
    e_arith_capped = (min(e_arith_mean, cap_ea) if e_arith_mean is not None else cap_ea) if has_obs_quotients else None

    base_res.update({
        "gravity_ok": bool(gravity_ok),
        "table_geom_ok": bool(table_geom_ok),
        "joint_edge_ok": bool(joint_edge_ok),
        "joint_edge_diag": joint_edge_diag,
        "csg_geometry_ok": bool(csg_geometry_ok),
        "csg_hollow_ok": csg_hollow_ok,
        "full_scene_geom_ok": bool(full_scene_geom_ok),
        "acc_material_1pct": bool(acc_mat1),
        "acc_material_3pct": bool(acc_mat3),
        "acc_material_5pct": bool(acc_mat5),
        "codec_optimal_exact": (bool(dec["grammar_valid"] and codec_opt_all and unmatched == 0) if has_obs_quotients else None),
        "div_err_2pct": (bool(unmatched == 0 and bool(e_arith_vals) and max(e_arith_vals) < 2.0) if has_obs_quotients else None),
        "div_err_5pct": (bool(unmatched == 0 and bool(e_arith_vals) and max(e_arith_vals) < 5.0) if has_obs_quotients else None),
        "e_arithmetic_pct": e_arith_mean,
        "e_arithmetic_capped_pct": (float(e_arith_capped) if e_arith_capped is not None else None),
        "e_physical_pct": float(np.mean(e_phys_vals)) if (e_phys_vals and unmatched == 0) else None,
        "pos_err_mm": pos_mm,
        "ext_err_mm": ext_mm,
        "table_ext_err_mm": table_ext_err_mm,
        "heldout_band_hit_rate": float(np.mean(band_hits)) if band_hits else 0.0,
        "seen_snap_rate": float(np.mean(seen_snaps)) if seen_snaps else 0.0,
        "mujoco_stable": bool(mj_stable),
        "gt_controlled_rollout_ok": bool(gt_rollout_ok),
        "executed_probe_count": int(executed_probes),
        "eligible_probe_count": int(eligible_probes),
        "obj_pass_flags": obj_pass_flags,
        "s_joint_dyn": bool(s_joint_dyn),
        "s_joint_full": bool(s_joint_full),
        "mujoco_diag": mj_diag,
    })
    return base_res


# ==============================================================================
# 3. Symmetry-Invariant, Shape-Verified CF-80 Evaluator (G03-B, R2-P0-1)
# ==============================================================================

def evaluate_cf80_v07(
    preds: list[dict],
    cf_records: list[dict],
    codec: str,
) -> dict[str, Any]:
    """Symmetry-invariant, Opaque10-tolerance-consistent, shape-verified CF-80 evaluator (R2-P0-1)."""
    pmap = {p["id"]: p["prediction"] for p in preds}
    pairs_by_id: dict[str, dict[str, dict]] = {}
    for r in cf_records:
        pairs_by_id.setdefault(r["cf_pair_id"], {})[r["cf_arm"]] = r

    res_by_type: dict[str, list[bool]] = {t: [] for t in CF80_TYPES}
    details: list[dict[str, Any]] = []

    def _err5(va: float, vb: float, ga: float, gb: float) -> bool:
        return (abs(va - ga) / max(ga, 1e-6) < 0.05) and (abs(vb - gb) / max(gb, 1e-6) < 0.05)

    def _inv(va: float, vb: float, ga: float, gb: float, atol: float) -> bool:
        return _err5(va, vb, ga, gb) and (abs(va - vb) <= atol)

    for pid, arms in sorted(pairs_by_id.items()):
        r_lo, r_hi = arms["LOW"], arms["HIGH"]
        cf_type = r_lo["cf_type"]
        d_lo = strict_decode_v07(pmap.get(r_lo["id"], ""), codec=codec)
        d_hi = strict_decode_v07(pmap.get(r_hi["id"], ""), codec=codec)
        if not (d_lo["grammar_valid"] and d_hi["grammar_valid"]):
            res_by_type[cf_type].append(False)
            details.append({"pair_id": pid, "cf_type": cf_type, "passed": False, "error": "parse_failed"})
            continue

        w_lo: NuxelWorld = d_lo["canon_world"]
        w_hi: NuxelWorld = d_hi["canon_world"]
        gt_w_lo, g_objs_lo = gt_dynamic_objects_v07(r_lo)
        gt_w_hi, g_objs_hi = gt_dynamic_objects_v07(r_hi)
        g_lo, g_hi = g_objs_lo[0], g_objs_hi[0]
        gt_b_lo, gt_b_hi = g_lo["gt_body"], g_hi["gt_body"]
        gt_p_lo = next(p for p in gt_b_lo.nuxels if p.sign >= 0)
        gt_p_hi = next(p for p in gt_b_hi.nuxels if p.sign >= 0)
        gt_t_lo = next(b for b in gt_w_lo.bodies if b.regime == "fixed").nuxels[0]
        gt_t_hi = next(b for b in gt_w_hi.bodies if b.regime == "fixed").nuxels[0]

        dyn_lo = [b for b in w_lo.bodies if b.regime != "fixed"]
        dyn_hi = [b for b in w_hi.bodies if b.regime != "fixed"]
        fix_lo = [b for b in w_lo.bodies if b.regime == "fixed"]
        fix_hi = [b for b in w_hi.bodies if b.regime == "fixed"]
        if len(dyn_lo) != 1 or len(dyn_hi) != 1 or len(fix_lo) != 1 or len(fix_hi) != 1:
            res_by_type[cf_type].append(False)
            details.append({"pair_id": pid, "cf_type": cf_type, "passed": False, "error": "body_count_mismatch"})
            continue

        b_lo, b_hi = dyn_lo[0], dyn_hi[0]
        p_lo = next((p for p in b_lo.nuxels if p.sign >= 0), b_lo.nuxels[0])
        p_hi = next((p for p in b_hi.nuxels if p.sign >= 0), b_hi.nuxels[0])
        t_lo, t_hi = fix_lo[0].nuxels[0], fix_hi[0].nuxels[0]

        gv_lo = np.asarray(w_lo.field.gravity_mps2, dtype=float)
        gv_hi = np.asarray(w_hi.field.gravity_mps2, dtype=float)
        grav_ok = bool(
            float(np.hypot(gv_lo[0], gv_lo[1])) < 0.20
            and float(np.hypot(gv_hi[0], gv_hi[1])) < 0.20
            and abs(float(gv_lo[2]) - _gt_gz(r_lo)) < 0.30
            and abs(float(gv_hi[2]) - _gt_gz(r_hi)) < 0.30
            and (cf_type == "cf_grav_noisy_denom" or abs(float(gv_lo[2]) - float(gv_hi[2])) < 1e-4)
        )

        # Arm-vs-GT continuous & discrete checks (unified tolerances compatible with Decimal AND Opaque10!)
        # PLUS arm-to-arm quotient-space invariance & 216-pt SDF 100% agreement!
        arm_sdf_lo_hi = _csg_body_sdf_agreement(b_lo, b_hi, grid_n=6)
        arm_sdf_lo_gt = _csg_body_sdf_agreement(b_lo, gt_b_lo, grid_n=6)
        arm_sdf_hi_gt = _csg_body_sdf_agreement(b_hi, gt_b_hi, grid_n=6)

        geom_ok = bool(
            len(fix_lo[0].nuxels) == 1 and len(fix_hi[0].nuxels) == 1
            and len(w_lo.interactions) == len(gt_w_lo.interactions) == len(w_hi.interactions)
            and b_lo.regime == gt_b_lo.regime == b_hi.regime
            and [p.sign for p in b_lo.nuxels] == [p.sign for p in gt_b_lo.nuxels]
            and [p.sign for p in b_hi.nuxels] == [p.sign for p in gt_b_hi.nuxels]
            and float(np.linalg.norm(p_lo.pos - g_lo["outer_pos"])) < 0.005
            and float(np.linalg.norm(p_hi.pos - g_hi["outer_pos"])) < 0.005
            and float(np.max(np.abs(p_lo.pos - p_hi.pos))) < 1e-4
            and float(np.linalg.norm(_world_oriented_extents(p_lo) - _world_oriented_extents(gt_p_lo))) < 0.005
            and float(np.linalg.norm(_world_oriented_extents(p_hi) - _world_oriented_extents(gt_p_hi))) < 0.005
            and float(np.max(np.abs(_world_oriented_extents(p_lo) - _world_oriented_extents(p_hi)))) < 1e-4
            and float(np.max(np.abs(np.asarray(p_lo.eps) - np.asarray(gt_p_lo.eps)))) < 0.05
            and float(np.max(np.abs(np.asarray(p_hi.eps) - np.asarray(gt_p_hi.eps)))) < 0.05
            and float(np.max(np.abs(np.asarray(p_lo.eps) - np.asarray(p_hi.eps)))) < 1e-3
            and abs(float(np.dot(p_lo.quat, p_hi.quat))) > 0.9999
            and arm_sdf_lo_hi == 1.0
            and arm_sdf_lo_gt >= 0.95
            and arm_sdf_hi_gt >= 0.95
            and float(np.linalg.norm(t_lo.pos - gt_t_lo.pos)) < 0.005
            and float(np.linalg.norm(t_hi.pos - gt_t_hi.pos)) < 0.005
            and float(np.max(np.abs(t_lo.pos - t_hi.pos))) < 1e-4
            and float(np.max(np.abs(np.asarray(t_lo.eps) - np.asarray(gt_t_lo.eps)))) < 0.05
            and float(np.max(np.abs(np.asarray(t_hi.eps) - np.asarray(gt_t_hi.eps)))) < 0.05
            and float(np.max(np.abs(np.asarray(t_lo.eps) - np.asarray(t_hi.eps)))) < 1e-3
            and float(np.linalg.norm(_world_oriented_extents(t_lo) - _world_oriented_extents(gt_t_lo))) < 0.008
            and float(np.linalg.norm(_world_oriented_extents(t_hi) - _world_oriented_extents(gt_t_hi))) < 0.008
            and float(np.max(np.abs(_world_oriented_extents(t_lo) - _world_oriented_extents(t_hi)))) < 1e-4
        )

        m_lo, m_hi = float(b_lo.total_mass_belief().mean), float(b_hi.total_mass_belief().mean)
        mu_lo, mu_hi = float(p_lo.belief.friction.mean), float(p_hi.belief.friction.mean)
        k_lo, k_hi = float(p_lo.belief.stiffness_npm.mean), float(p_hi.belief.stiffness_npm.mean)
        y_lo, y_hi = float(p_lo.belief.yield_force_n.mean), float(p_hi.belief.yield_force_n.mean)

        if cf_type == "cf_grav_noisy_denom":
            gt_r, pr_r = g_hi["mass"] / g_lo["mass"], m_hi / max(m_lo, 1e-6)
            passed = bool(
                grav_ok and geom_ok and m_hi > m_lo and _err5(m_lo, m_hi, g_lo["mass"], g_hi["mass"])
                and abs(pr_r / gt_r - 1.0) < 0.08
                and _inv(mu_lo, mu_hi, g_lo["friction"], g_hi["friction"], 1e-4)
                and _inv(k_lo, k_hi, g_lo["stiffness"], g_hi["stiffness"], 0.5)
                and _inv(y_lo, y_hi, g_lo["yield_f"], g_hi["yield_f"], 1e-3)
            )
        elif cf_type == "cf_fric_noisy_denom":
            gt_r, pr_r = g_hi["friction"] / g_lo["friction"], mu_hi / max(mu_lo, 1e-6)
            passed = bool(
                grav_ok and geom_ok and mu_hi > mu_lo and _err5(mu_lo, mu_hi, g_lo["friction"], g_hi["friction"])
                and abs(pr_r / gt_r - 1.0) < 0.08
                and _inv(m_lo, m_hi, g_lo["mass"], g_hi["mass"], 1e-4)
                and _inv(k_lo, k_hi, g_lo["stiffness"], g_hi["stiffness"], 0.5)
                and _inv(y_lo, y_hi, g_lo["yield_f"], g_hi["yield_f"], 1e-3)
            )
        else:  # cf_stiff_wide_denom & cf_stiff_wide_num
            gt_r, pr_r = g_hi["stiffness"] / g_lo["stiffness"], k_hi / max(k_lo, 1e-6)
            passed = bool(
                grav_ok and geom_ok and k_hi > k_lo and _err5(k_lo, k_hi, g_lo["stiffness"], g_hi["stiffness"])
                and abs(pr_r / gt_r - 1.0) < 0.08
                and _inv(m_lo, m_hi, g_lo["mass"], g_hi["mass"], 1e-4)
                and _inv(mu_lo, mu_hi, g_lo["friction"], g_hi["friction"], 1e-4)
                and _inv(y_lo, y_hi, g_lo["yield_f"], g_hi["yield_f"], 1e-3)
            )
        res_by_type[cf_type].append(passed)
        details.append({"pair_id": pid, "cf_type": cf_type, "passed": passed})

    all_flags = [f for t in CF80_TYPES for f in res_by_type[t]]
    denom_flags = res_by_type["cf_grav_noisy_denom"] + res_by_type["cf_fric_noisy_denom"] + res_by_type["cf_stiff_wide_denom"]
    return {
        "n_pairs": len(all_flags),
        "overall_cf_pass_pct": float(100.0 * np.mean(all_flags)) if all_flags else 0.0,
        "denom_60_pass_pct": float(100.0 * np.mean(denom_flags)) if denom_flags else 0.0,
        "by_type_pct": {t: float(100.0 * np.mean(res_by_type[t])) if res_by_type[t] else 0.0 for t in CF80_TYPES},
        "details": details,
    }


# ==============================================================================
# 4. Axis 3 Multimodal, Visual-CF (3 Wall Metrics) & Grounding Evaluators
# ==============================================================================

def evaluate_mm_world_v07(
    pred_text: str,
    gt_record: dict,
    codec: str,
    suite_name: str = "mm_eval",
    verifier=None,
    gt_rollout_cache: dict | None = None,
    mj_ver: str = "4.1.0",
) -> dict[str, Any]:
    """Evaluate one multimodal prediction with canonicalized visual geometry + survivor-bias-free capped errors."""
    ev = evaluate_world_v07(
        pred_text, gt_record=gt_record, codec=codec, suite_name=suite_name,
        verifier=verifier, gt_rollout_cache=gt_rollout_cache, mj_ver=mj_ver,
    )
    gt_w, gt_objs = gt_dynamic_objects_v07(gt_record)
    gt_tbl = next(b for b in gt_w.bodies if b.regime == "fixed").nuxels[0]
    gt_has_hollow = any(g["hollow"] for g in gt_objs)

    cap_pos = ERROR_CAPS_V07["vis_pos_err_mm"]
    cap_ext = ERROR_CAPS_V07["vis_ext_err_mm"]
    cap_wall = ERROR_CAPS_V07["wall_err_mm"]

    ev.update({
        "unmatched_objects": False,
        "vis_pos_err_mm": None,
        "vis_pos_err_capped_mm": cap_pos,
        "vis_xy_err_mm": None,
        "vis_z_err_mm": None,
        "vis_ext_err_mm": None,
        "vis_ext_err_capped_mm": cap_ext,
        "vis_table_ext_err_mm": None,
        "wall_err_mm": None,
        "wall_err_capped_mm": cap_wall if gt_has_hollow else None,
        "wall_region_sdf_pct": None,
        "hollow_tp": 0,
        "hollow_fp": 0,
        "hollow_fn": sum(int(g["hollow"]) for g in gt_objs),
        "hollow_exact_world": False,
        "s_joint_dyn_vis": False,
        "s_joint_full_vis": False,
    })
    if not ev["grammar_valid"]:
        return ev

    dec = strict_decode_v07(pred_text, codec=codec)
    pw: NuxelWorld = dec["canon_world"]
    p_dyn = [b for b in pw.bodies if b.regime != "fixed"]
    p_tbls = [b for b in pw.bodies if b.regime == "fixed"]
    if p_tbls:
        ev["vis_table_ext_err_mm"] = float(np.linalg.norm(_world_oriented_extents(p_tbls[0].nuxels[0]) - _world_oriented_extents(gt_tbl)) * 1000.0)

    if len(p_dyn) != len(gt_objs):
        ev["unmatched_objects"] = True
        ev["hollow_fp"] = sum(int(any(p.sign < 0 for p in b.nuxels)) for b in p_dyn)
        return ev

    pairs, _ = hungarian_geom_match_v07(gt_objs, p_dyn)
    pos_errs, xy_errs, z_errs, ext_errs, wall_errs, wall_capped_errs, wr_sdfs = [], [], [], [], [], [], []
    tp = fp = fn = 0
    for _gi, g, pb in pairs:
        gb = g["gt_body"]
        gp = next(p for p in gb.nuxels if p.sign >= 0)
        pp = next((p for p in pb.nuxels if p.sign >= 0), pb.nuxels[0])
        diff = pp.pos - gp.pos
        pos_errs.append(float(np.linalg.norm(diff) * 1000.0))
        xy_errs.append(float(np.linalg.norm(diff[:2]) * 1000.0))
        z_errs.append(float(abs(diff[2]) * 1000.0))
        ext_errs.append(float(np.linalg.norm(_world_oriented_extents(pp) - _world_oriented_extents(gp)) * 1000.0))

        gt_h = bool(g["hollow"])
        pr_h = any(p.sign < 0 for p in pb.nuxels)
        if gt_h and pr_h:
            tp += 1
            gt_wall_d = extract_hollow_wall_mm_dec(gb)
            pr_wall_d = extract_hollow_wall_mm_dec(pb)
            if gt_wall_d is not None and pr_wall_d is not None:
                we = float(abs(pr_wall_d - gt_wall_d))
                wall_errs.append(we)
                wall_capped_errs.append(min(we, cap_wall))
                wr_sdfs.append(100.0 * compute_wall_region_sdf_agreement(pb, gb, float(gt_wall_d) / 1000.0))
            elif gt_wall_d is not None:
                wall_capped_errs.append(cap_wall)
        elif gt_h and not pr_h:
            fn += 1
            wall_capped_errs.append(cap_wall)
            gt_wall = extract_hollow_wall_m(gb)
            if gt_wall is not None:
                wr_sdfs.append(100.0 * compute_wall_region_sdf_agreement(pb, gb, gt_wall))
        elif (not gt_h) and pr_h:
            fp += 1

    mean_pos = float(np.mean(pos_errs))
    mean_ext = float(np.mean(ext_errs))
    ev["vis_pos_err_mm"] = mean_pos
    ev["vis_pos_err_capped_mm"] = min(mean_pos, cap_pos)
    ev["vis_xy_err_mm"] = float(np.mean(xy_errs))
    ev["vis_z_err_mm"] = float(np.mean(z_errs))
    ev["vis_ext_err_mm"] = mean_ext
    ev["vis_ext_err_capped_mm"] = min(mean_ext, cap_ext)
    ev["wall_err_mm"] = float(np.mean(wall_errs)) if wall_errs else None
    ev["wall_err_capped_mm"] = float(np.mean(wall_capped_errs)) if wall_capped_errs else None
    ev["wall_region_sdf_pct"] = float(np.mean(wr_sdfs)) if wr_sdfs else None
    ev["hollow_tp"], ev["hollow_fp"], ev["hollow_fn"] = tp, fp, fn
    ev["hollow_exact_world"] = bool(fp == 0 and fn == 0)

    vis_dyn_geom = (max(pos_errs) < 25.0) and (max(ext_errs) < 15.0) and ev["hollow_exact_world"]
    vis_tbl_ok = (ev["vis_table_ext_err_mm"] is not None and ev["vis_table_ext_err_mm"] < 25.0)
    ev["s_joint_dyn_vis"] = bool(ev["grammar_valid"] and ev["gravity_ok"] and vis_dyn_geom and ev["acc_material_5pct"] and ev["mujoco_stable"])
    ev["s_joint_full_vis"] = bool(ev["s_joint_dyn_vis"] and vis_tbl_ok)
    return ev


def extract_hollow_wall_mm_dec(body: NuxelBody) -> Decimal | None:
    """Exact Decimal hollow wall thickness in mm (0-ULP binary-float immunity on 0/0.5/3.0 mm boundaries, P0-2)."""
    sol = [p for p in body.nuxels if p.sign >= 0]
    cav = [p for p in body.nuxels if p.sign < 0]
    if not sol or not cav:
        return None
    s0 = Decimal(str(round(float(sol[0].size[0]), 6)))
    s1 = Decimal(str(round(float(sol[0].size[1]), 6)))
    c0 = Decimal(str(round(float(cav[0].size[0]), 6)))
    c1 = Decimal(str(round(float(cav[0].size[1]), 6)))
    r_out = (s0 + s1) / Decimal("2")
    r_cav = (c0 + c1) / Decimal("2")
    w_mm = (r_out - r_cav) * Decimal("1000")
    return w_mm if w_mm > Decimal("0") else Decimal("0")


def evaluate_vcf_v07(preds: list[dict], vcf_recs: list[dict], codec: str) -> dict[str, Any]:
    """Role-based Visual-CF evaluator supporting BOTH Vis-CF-60 AND vis_cf_wall_insupport_20 with 3 wall metrics (P1-10)."""
    pmap = {p["id"]: p["prediction"] for p in preds}
    pairs: dict[str, dict[str, dict]] = {}
    for r in vcf_recs:
        pairs.setdefault(r["cf_pair_id"], {})[r["cf_role"]] = r

    by_type: dict[str, list[bool]] = {}
    wall_strict_flags: list[bool] = []
    wall_legacy_flags: list[bool] = []
    wall_dir05_flags: list[bool] = []
    details: list[dict[str, Any]] = []

    for pid, rdict in sorted(pairs.items()):
        any_r = next(iter(rdict.values()))
        ct = any_r["cf_type"]
        by_type.setdefault(ct, [])
        passed = False
        legacy_ok = None
        dir05_ok = None

        if ct == "vis_cf_hollow_vs_solid":
            dh_d = strict_decode_v07(pmap.get(rdict["hollow"]["id"], ""), codec=codec)
            ds_d = strict_decode_v07(pmap.get(rdict["solid"]["id"], ""), codec=codec)
            if dh_d["grammar_valid"] and ds_d["grammar_valid"]:
                dh = [b for b in dh_d["canon_world"].bodies if b.regime != "fixed"]
                ds = [b for b in ds_d["canon_world"].bodies if b.regime != "fixed"]
                if len(dh) == 1 and len(ds) == 1:
                    hol_has = any(p.sign < 0 for p in dh[0].nuxels)
                    sol_has = any(p.sign < 0 for p in ds[0].nuxels)
                    ph = next((p for p in dh[0].nuxels if p.sign >= 0), dh[0].nuxels[0])
                    ps = next((p for p in ds[0].nuxels if p.sign >= 0), ds[0].nuxels[0])
                    passed = bool(hol_has and (not sol_has) and float(np.linalg.norm(ph.pos - ps.pos)) < 0.025)
        elif ct == "vis_cf_stacked_vs_side":
            dst_d = strict_decode_v07(pmap.get(rdict["stacked"]["id"], ""), codec=codec)
            dsd_d = strict_decode_v07(pmap.get(rdict["side"]["id"], ""), codec=codec)
            if dst_d["grammar_valid"] and dsd_d["grammar_valid"]:
                dst = [b for b in dst_d["canon_world"].bodies if b.regime != "fixed"]
                dsd = [b for b in dsd_d["canon_world"].bodies if b.regime != "fixed"]
                if len(dst) == 2 and len(dsd) == 2:
                    pa0, pa1 = dst[0].com_world(), dst[1].com_world()
                    pb0, pb1 = dsd[0].com_world(), dsd[1].com_world()
                    a_xy, a_dz = float(np.linalg.norm(pa0[:2] - pa1[:2])), abs(float(pa0[2] - pa1[2]))
                    b_xy, b_dz = float(np.linalg.norm(pb0[:2] - pb1[:2])), abs(float(pb0[2] - pb1[2]))
                    passed = bool(a_xy < 0.035 and a_dz > 0.040 and b_xy > 0.120 and b_dz < 0.035)
        else:  # vis_cf_thin_vs_thick_wall OR vis_cf_wall_insupport (exact Decimal arithmetic, P0-2!)
            r_th, r_tk = rdict["thin"], rdict["thick"]
            gt_th_mm = Decimal(str(round(float(r_th["meta"]["objects"][0]["wall"]), 6))) * Decimal("1000")
            gt_tk_mm = Decimal(str(round(float(r_tk["meta"]["objects"][0]["wall"]), 6))) * Decimal("1000")
            dth_d = strict_decode_v07(pmap.get(r_th["id"], ""), codec=codec)
            dtk_d = strict_decode_v07(pmap.get(r_tk["id"], ""), codec=codec)
            legacy_ok = False
            dir05_ok = False
            p_th_mm = p_tk_mm = None
            if dth_d["grammar_valid"] and dtk_d["grammar_valid"]:
                dth = [b for b in dth_d["canon_world"].bodies if b.regime != "fixed"]
                dtk = [b for b in dtk_d["canon_world"].bodies if b.regime != "fixed"]
                if len(dth) == 1 and len(dtk) == 1:
                    p_th_mm = extract_hollow_wall_mm_dec(dth[0])
                    p_tk_mm = extract_hollow_wall_mm_dec(dtk[0])
                    if p_th_mm is not None and p_tk_mm is not None:
                        dw_pr = p_tk_mm - p_th_mm
                        dw_gt = gt_tk_mm - gt_th_mm
                        dir05_ok = bool(dw_pr > Decimal("0.5"))
                        legacy_ok = bool(dw_pr > Decimal("0") and abs(dw_pr - dw_gt) < Decimal("3"))
                        passed = bool(
                            dw_pr > Decimal("0")
                            and abs(p_th_mm - gt_th_mm) < Decimal("3")
                            and abs(p_tk_mm - gt_tk_mm) < Decimal("3")
                            and abs(dw_pr - dw_gt) < Decimal("3")
                        )
            wall_strict_flags.append(bool(passed))
            wall_legacy_flags.append(bool(legacy_ok))
            wall_dir05_flags.append(bool(dir05_ok))

        by_type[ct].append(bool(passed))
        det_entry: dict[str, Any] = {
            "pair_id": pid, "cf_type": ct, "passed": bool(passed),
            "wall_legacy_passed": legacy_ok, "wall_dir05_passed": dir05_ok,
        }
        if ct not in ("vis_cf_hollow_vs_solid", "vis_cf_stacked_vs_side"):
            det_entry.update({
                "gt_thin_mm": float(gt_th_mm),
                "gt_thick_mm": float(gt_tk_mm),
                "pred_thin_mm": float(p_th_mm) if p_th_mm is not None else None,
                "pred_thick_mm": float(p_tk_mm) if p_tk_mm is not None else None,
                "err_thin_mm": float(abs(p_th_mm - gt_th_mm)) if p_th_mm is not None else None,
                "err_thick_mm": float(abs(p_tk_mm - gt_tk_mm)) if p_tk_mm is not None else None,
                "pred_diff_mm": float(p_tk_mm - p_th_mm) if (p_th_mm is not None and p_tk_mm is not None) else None,
            })
        details.append(det_entry)

    all_p = [d["passed"] for d in details]
    return {
        "n_pairs": len(all_p),
        "overall_strict_pct": float(100.0 * np.mean(all_p)) if all_p else 0.0,
        "by_type_strict_pct": {k: float(100.0 * np.mean(v)) for k, v in by_type.items()},
        "wall_strict_abs_diff_pct": float(100.0 * np.mean(wall_strict_flags)) if wall_strict_flags else None,
        "wall_legacy_diff_only_pct": float(100.0 * np.mean(wall_legacy_flags)) if wall_legacy_flags else None,
        "wall_directional_05mm_pct": float(100.0 * np.mean(wall_dir05_flags)) if wall_dir05_flags else None,
        "details": details,
    }


def evaluate_grounding_v07(
    orig_si_preds: list[dict],
    shuf_preds: list[dict],
    cperm_preds: list[dict],
    bswap_preds: list[dict],
    shuf_recs: list[dict],
    cperm_recs: list[dict],
    bswap_recs: list[dict],
    codec: str,
) -> dict[str, Any]:
    """Bijective RGB-Shuffle-100, Color-Perm-48, and Binding-Swap-48 evaluator using strict canonical decoding."""
    out: dict[str, Any] = {}
    orig_pmap = {p["id"]: p["prediction"] for p in orig_si_preds}

    # 1. Bijective RGB-Shuffle-100
    shuf_pmap = {p["id"]: p["prediction"] for p in shuf_preds}
    closer_all = count_match = strict_25 = valid_n = 0
    m_ok = m_tot = mm_ok = mm_tot = 0
    for r in shuf_recs:
        is_m = bool(r["count_matched_stratum"])
        m_tot += int(is_m)
        mm_tot += int(not is_m)
        dec = strict_decode_v07(shuf_pmap.get(r["id"], ""), codec=codec)
        if not dec["grammar_valid"]:
            continue
        pw = dec["canon_world"]
        w_img = canonicalize_world(NuxelWorld.from_nuxir((r.get("image_gt_nuxir") or r["image_gt_physir"]), fmt="json"), True, True)
        w_txt = canonicalize_world(NuxelWorld.from_nuxir((r.get("text_gt_nuxir") or r["text_gt_physir"]), fmt="json"), True, True)
        p_dyn = [b for b in pw.bodies if b.regime != "fixed"]
        i_dyn = [b for b in w_img.bodies if b.regime != "fixed"]
        t_dyn = [b for b in w_txt.bodies if b.regime != "fixed"]
        if not p_dyn:
            continue
        valid_n += 1
        p_c = np.mean([b.com_world() for b in p_dyn], axis=0)
        i_c = np.mean([b.com_world() for b in i_dyn], axis=0)
        t_c = np.mean([b.com_world() for b in t_dyn], axis=0)
        if float(np.linalg.norm(p_c - i_c)) < float(np.linalg.norm(p_c - t_c)):
            closer_all += 1
            if is_m:
                m_ok += 1
            else:
                mm_ok += 1
        if len(p_dyn) == len(i_dyn):
            count_match += 1
            cost = np.array([[np.linalg.norm(a.com_world() - b.com_world()) for b in i_dyn] for a in p_dyn])
            ri, ci = linear_sum_assignment(cost)
            if all(cost[i, j] < 0.025 for i, j in zip(ri, ci)):
                strict_25 += 1
    tot_s = max(len(shuf_recs), 1)
    out.update({
        "rgb_shuffle_valid_n": int(valid_n),
        "rgb_shuffle_total_n": int(len(shuf_recs)),
        "rgb_shuffle_closer_n": int(closer_all),
        "rgb_shuffle_unconditional_tracks_image_pct": round(100.0 * closer_all / tot_s, 2),
        "rgb_shuffle_count_match_pct": round(100.0 * count_match / tot_s, 2),
        "rgb_shuffle_strict_25mm_pct": round(100.0 * strict_25 / tot_s, 2),
        "rgb_shuffle_matched_count_tracks_pct": round(100.0 * m_ok / max(m_tot, 1), 2),
        "rgb_shuffle_mismatched_count_tracks_pct": round(100.0 * mm_ok / max(mm_tot, 1), 2),
    })

    # 2. Color-Perm-48
    cperm_pmap = {p["id"]: p["prediction"] for p in cperm_preds}
    pos_diffs, hollow_same, exact_same = [], 0, 0
    for r in cperm_recs:
        oid = r.get("source_id", r.get("orig_id"))
        if cperm_pmap.get(r["id"], "").strip() == orig_pmap.get(oid, "").strip():
            exact_same += 1
        dp_d = strict_decode_v07(cperm_pmap.get(r["id"], ""), codec=codec)
        do_d = strict_decode_v07(orig_pmap.get(oid, ""), codec=codec)
        if not (dp_d["grammar_valid"] and do_d["grammar_valid"]):
            continue
        dp = [b for b in dp_d["canon_world"].bodies if b.regime != "fixed"]
        do = [b for b in do_d["canon_world"].bodies if b.regime != "fixed"]
        if len(dp) != len(do):
            continue
        cost = np.array([[np.linalg.norm(a.com_world() - b.com_world()) for b in do] for a in dp])
        ri, ci = linear_sum_assignment(cost)
        pos_diffs.append(float(np.mean([cost[i, j] for i, j in zip(ri, ci)]) * 1000.0))
        if all(any(p.sign < 0 for p in dp[i].nuxels) == any(p.sign < 0 for p in do[j].nuxels) for i, j in zip(ri, ci)):
            hollow_same += 1
    out.update({
        "color_perm_pos_drift_mm": round(float(np.mean(pos_diffs)), 2) if pos_diffs else None,
        "color_perm_hollow_invariant_pct": round(100.0 * hollow_same / max(len(cperm_recs), 1), 2),
        "color_perm_exact_str_same_n": int(exact_same),
        "color_perm_total_n": int(len(cperm_recs)),
    })

    # 3. Binding-Swap-48
    bswap_pmap = {p["id"]: p["prediction"] for p in bswap_preds}
    swapped_ok = swapped_strict_all4 = 0
    for r in bswap_recs:
        dec = strict_decode_v07(bswap_pmap.get(r["id"], ""), codec=codec)
        if not dec["grammar_valid"]:
            continue
        pw = dec["canon_world"]
        gt_w = canonicalize_world(NuxelWorld.from_nuxir((r.get("nuxir_json") or r["physir_json"]), fmt="json"), True, True)
        pd = [b for b in pw.bodies if b.regime != "fixed"]
        gd = [b for b in gt_w.bodies if b.regime != "fixed"]
        if len(pd) != 2 or len(gd) != 2:
            continue
        cost = np.array([[np.linalg.norm(a.com_world() - b.com_world()) for b in pd] for a in gd])
        ri, ci = linear_sum_assignment(cost)
        ok = ok_strict = True
        for i, j in zip(ri, ci):
            if cost[i, j] > 0.030:
                ok = ok_strict = False
            gp0 = next(p for p in gd[i].nuxels if p.sign >= 0)
            pp0 = next(p for p in pd[j].nuxels if p.sign >= 0)
            gm, pm = float(gd[i].total_mass_belief().mean), float(pd[j].total_mass_belief().mean)
            if abs(pm - gm) / max(gm, 1e-6) > 0.08:
                ok = False
            if pd[j].regime != gd[i].regime:
                ok_strict = False
            for pv, gv in (
                (pm, gm),
                (float(pp0.belief.friction.mean), float(gp0.belief.friction.mean)),
                (float(pp0.belief.stiffness_npm.mean), float(gp0.belief.stiffness_npm.mean)),
                (float(pp0.belief.yield_force_n.mean), float(gp0.belief.yield_force_n.mean)),
            ):
                if abs(pv - gv) / max(gv, 1e-6) >= 0.05:
                    ok_strict = False
        swapped_ok += int(ok)
        swapped_strict_all4 += int(ok_strict)
    out.update({
        "binding_swap_ok_n": int(swapped_ok),
        "binding_swap_strict_all4_n": int(swapped_strict_all4),
        "binding_swap_total_n": int(len(bswap_recs)),
        "binding_swap_correct_pct": round(100.0 * swapped_ok / max(len(bswap_recs), 1), 2),
        "binding_swap_strict_all4_pct": round(100.0 * swapped_strict_all4 / max(len(bswap_recs), 1), 2),
    })
    return out


# ==============================================================================
# 5. Survivor-Bias-Free Summaries, Confirmatory H1-H6, Power-Law & M_eff (G07)
# ==============================================================================

def summarize_continuous_v07(
    rows_a: list[dict],
    key: str,
    cap: float,
    rows_b: list[dict] | None = None,
    eligible_mask: Sequence[bool] | None = None,
    capped_key: str | None = None,
    seed: int = 202607,
) -> dict[str, Any]:
    """Four-part survivor-bias-free continuous summary (DESIGN_V07.md G07, R2-P1-4):
    (1) valid coverage %, (2) uncapped valid-only mean & median,
    (3) unconditional capped failure-penalized mean (uses pre-capped `capped_key` when provided so multi-object
        per-hollow penalties are preserved, else min(raw, cap) on valid and cap on failed),
    (4) common-valid paired difference (A - B) when `rows_b` is given.
    """
    idxs = [i for i in range(len(rows_a)) if (eligible_mask is None or eligible_mask[i])]
    raw_valid = [float(rows_a[i][key]) for i in idxs if rows_a[i].get(key) is not None]
    if capped_key is not None:
        capped_all = [
            float(rows_a[i][capped_key]) if rows_a[i].get(capped_key) is not None else float(cap)
            for i in idxs
        ]
    else:
        capped_all = [
            min(float(rows_a[i][key]), cap) if rows_a[i].get(key) is not None else float(cap)
            for i in idxs
        ]
    out: dict[str, Any] = {
        "n_eligible": len(idxs),
        "n_valid": len(raw_valid),
        "valid_coverage_pct": round(100.0 * len(raw_valid) / max(len(idxs), 1), 2),
        "uncapped_valid_mean": float(np.mean(raw_valid)) if raw_valid else None,
        "uncapped_valid_median": float(np.median(raw_valid)) if raw_valid else None,
        "cap": float(cap),
        "capped_unconditional_mean": float(np.mean(capped_all)) if capped_all else None,
    }
    if rows_b is not None:
        assert len(rows_b) == len(rows_a)
        a_cv, b_cv = [], []
        for i in idxs:
            if rows_a[i].get(key) is not None and rows_b[i].get(key) is not None:
                a_cv.append(float(rows_a[i][key]))
                b_cv.append(float(rows_b[i][key]))
        if a_cv:
            out["common_valid_paired"] = paired_bootstrap_ci(a_cv, b_cv, n_boot=10000, seed=seed, scale=1.0)
        else:
            out["common_valid_paired"] = {"n_obs": 0, "mean_diff": None, "ci95": [None, None], "excludes_zero": False}
    return out


def summarize_suite_rows_v07(rows: list[dict], is_mm: bool = False) -> dict[str, Any]:
    """Summarize evaluated v0.7 rows with survivor-bias-free continuous metrics and Axis 4 p_obj(K)."""
    n = len(rows)
    if n == 0:
        return {"n_eval": 0}
    s_j_full = [bool(r["s_joint_full"]) for r in rows]
    g_val = [bool(r["grammar_valid"]) for r in rows]
    has_arith = any(bool(r.get("has_obs_quotients", r.get("codec_optimal_exact") is not None)) for r in rows)
    if has_arith:
        c_opt = [bool(r["codec_optimal_exact"]) for r in rows]
        c_opt_pct: float | None = round(100.0 * float(np.mean(c_opt)), 2)
        c_opt_ci: list[float] | None = [round(x, 2) for x in wilson_ci95(sum(c_opt), n)]
        div2_pct: float | None = round(100.0 * float(np.mean([bool(r["div_err_2pct"]) for r in rows])), 2)
        div5_pct: float | None = round(100.0 * float(np.mean([bool(r["div_err_5pct"]) for r in rows])), 2)
        e_arith_summary: dict[str, Any] | None = summarize_continuous_v07(rows, "e_arithmetic_pct", ERROR_CAPS_V07["e_arithmetic_pct"])
    else:
        c_opt_pct = None
        c_opt_ci = None
        div2_pct = None
        div5_pct = None
        e_arith_summary = None

    out: dict[str, Any] = {
        "n_eval": n,
        "grammar_valid_pct": round(100.0 * float(np.mean(g_val)), 2),
        "precision_grid_valid_pct": round(100.0 * float(np.mean([bool(r["precision_grid_valid"]) for r in rows])), 2),
        "opaque_quat_domain_valid_pct": round(100.0 * float(np.mean([bool(r["opaque_quat_domain_valid"]) for r in rows])), 2),
        "opaque_quat_repair_attempts_total": int(sum(int(r["opaque_quat_repair_attempts"]) for r in rows)),
        "acc_material_5pct": round(100.0 * float(np.mean([bool(r["acc_material_5pct"]) for r in rows])), 2),
        "codec_optimal_exact_pct": c_opt_pct,
        "codec_optimal_exact_wilson95": c_opt_ci,
        "div_err_2pct": div2_pct,
        "div_err_5pct": div5_pct,
        "mujoco_stable_pct": round(100.0 * float(np.mean([bool(r["mujoco_stable"]) for r in rows])), 2),
        "gt_controlled_rollout_ok_pct": round(100.0 * float(np.mean([bool(r["gt_controlled_rollout_ok"]) for r in rows])), 2),
        "s_joint_dyn_pct": round(100.0 * float(np.mean([bool(r["s_joint_dyn"]) for r in rows])), 2),
        "s_joint_full_pct": round(100.0 * float(np.mean(s_j_full)), 2),
        "s_joint_full_wilson95": [round(x, 2) for x in wilson_ci95(sum(s_j_full), n)],
        "seen_snap_rate_pct": round(100.0 * float(np.mean([float(r["seen_snap_rate"]) for r in rows])), 2),
        "e_arithmetic": e_arith_summary,
        "e_quant_reference_mean_pct": (
            float(np.mean([r["e_quant_reference_pct"] for r in rows if r["e_quant_reference_pct"] is not None]))
            if any(r["e_quant_reference_pct"] is not None for r in rows) else None
        ),
    }
    # Per-object pass rate p_obj(K) for Axis 4 compositional analysis (P1-13)
    obj_flags_all = [f for r in rows for f in r.get("obj_pass_flags", [])]
    if obj_flags_all:
        out["p_obj_pct"] = round(100.0 * float(np.mean(obj_flags_all)), 2)

    if is_mm:
        tp = sum(int(r.get("hollow_tp", 0)) for r in rows)
        fp = sum(int(r.get("hollow_fp", 0)) for r in rows)
        fn = sum(int(r.get("hollow_fn", 0)) for r in rows)
        f1 = 100.0 * (2.0 * tp) / max(2.0 * tp + fp + fn, 1) if (2.0 * tp + fp + fn) > 0 else 0.0
        s_vis = [bool(r["s_joint_full_vis"]) for r in rows]
        hol_mask = [bool(r["has_hollow"]) for r in rows]
        out.update({
            "unmatched_object_pct": round(100.0 * float(np.mean([bool(r.get("unmatched_objects")) for r in rows])), 2),
            "hollow_f1_pct": round(float(f1), 2),
            "s_joint_dyn_vis_pct": round(100.0 * float(np.mean([bool(r["s_joint_dyn_vis"]) for r in rows])), 2),
            "s_joint_full_vis_pct": round(100.0 * float(np.mean(s_vis)), 2),
            "s_joint_full_vis_wilson95": [round(x, 2) for x in wilson_ci95(sum(s_vis), n)],
            "vis_pos_mm": summarize_continuous_v07(rows, "vis_pos_err_mm", ERROR_CAPS_V07["vis_pos_err_mm"]),
            "vis_ext_mm": summarize_continuous_v07(rows, "vis_ext_err_mm", ERROR_CAPS_V07["vis_ext_err_mm"]),
            "wall_mm": summarize_continuous_v07(
                rows, "wall_err_mm", ERROR_CAPS_V07["wall_err_mm"], eligible_mask=hol_mask, capped_key="wall_err_capped_mm"
            ),
        })
    return out


def compute_confirmatory_h1_h6(
    comparisons: list[dict[str, Any]],
    alpha: float = 0.05,
    n_boot: int = 10000,
    seed: int = 202607,
) -> dict[str, Any]:
    """Execute exact Holm-Bonferroni FWER analysis for pre-registered H1-H6 (DESIGN_V07.md G07).

    Each item in `comparisons` must have:
      - `id`: "H1".."H6"
      - `label`: description
      - `a_flags`: list[bool] (expected higher arm)
      - `b_flags`: list[bool] (reference arm)
      - `strata`: optional list[str] (e.g. K strata for H6)
    """
    raw_ps: list[float] = []
    entries: list[dict[str, Any]] = []
    for idx, c in enumerate(comparisons):
        a = [bool(x) for x in c["a_flags"]]
        b = [bool(x) for x in c["b_flags"]]
        mc = exact_mcnemar(a, b)
        bt = paired_bootstrap_ci(
            [1.0 if x else 0.0 for x in a],
            [1.0 if x else 0.0 for x in b],
            strata=c.get("strata"),
            n_boot=n_boot,
            seed=seed + idx * 101,
            scale=100.0,
        )
        raw_ps.append(float(mc["mcnemar_exact_p"]))
        entries.append({
            "id": c["id"],
            "label": c["label"],
            "n": len(a),
            "a_rate_pct": round(100.0 * float(np.mean(a)), 2),
            "b_rate_pct": round(100.0 * float(np.mean(b)), 2),
            "diff_pp": round(float(mc["diff_pp"]), 2),
            "direction_expected_positive": bool(mc["diff_pp"] > 0.0),
            "a_wins_only": int(mc["a_wins_only"]),
            "b_wins_only": int(mc["b_wins_only"]),
            "mcnemar_exact_p": float(mc["mcnemar_exact_p"]),
            "newcombe_ci95_pp": mc["newcombe_ci95_pp"],
            "bootstrap_ci95_pp_cond_seed42": [round(bt["ci95"][0], 2), round(bt["ci95"][1], 2)],
        })

    adj_ps = holm_bonferroni(raw_ps)
    for e, ap in zip(entries, adj_ps):
        e["holm_adj_p"] = float(ap)
        e["confirmed_fwer_05"] = bool(ap < alpha and e["direction_expected_positive"])

    return {
        "fwer_alpha": float(alpha),
        "n_hypotheses": len(entries),
        "seed_conditioning_note": "Bootstrap 95% CIs are conditional on training seed=42 and the realized training corpus.",
        "hypotheses": entries,
    }


def fit_power_law_2param(
    ns: Sequence[int],
    per_world_loss_by_n: Sequence[Sequence[float]],
    floor_eps: float = 1e-4,
    n_boot: int = 10000,
    seed: int = 202607,
) -> dict[str, Any]:
    """Descriptive 2-parameter log-log fit `log(max(y, eps)) = log A - alpha * log N` for 4-point curves (G07).

    Uses simultaneous shared-world bootstrap across all N points AND leave-one-N-out sensitivity (NO 3-param floor fits!).
    """
    ns_arr = np.asarray(ns, dtype=float)
    mat = np.asarray(per_world_loss_by_n, dtype=float)  # shape (K_points, N_worlds)
    assert mat.ndim == 2 and mat.shape[0] == len(ns_arr) and len(ns_arr) >= 4, "2-param fit requires >= 4 N points"
    k_pts, n_worlds = mat.shape
    log_n = np.log(ns_arr)

    def _ols_alpha(y_vec: np.ndarray) -> tuple[float, float, float]:
        ly = np.log(np.maximum(y_vec, floor_eps))
        x_c = log_n - np.mean(log_n)
        y_c = ly - np.mean(ly)
        slope = float(np.sum(x_c * y_c) / max(float(np.sum(x_c * x_c)), 1e-12))
        alpha = -slope
        log_a = float(np.mean(ly) - slope * np.mean(log_n))
        pred = log_a + slope * log_n
        ss_res = float(np.sum((ly - pred) ** 2))
        ss_tot = float(np.sum(y_c ** 2))
        r2 = 1.0 - ss_res / max(ss_tot, 1e-12) if ss_tot > 1e-12 else 1.0
        return alpha, log_a, r2

    point_y = np.mean(mat, axis=1)
    alpha_hat, log_a_hat, r2_hat = _ols_alpha(point_y)

    # Simultaneous shared-world bootstrap (resamples world indices identically across all N!)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_worlds, size=(n_boot, n_worlds))
    boot_y = np.mean(mat[:, idx], axis=2)  # (K_points, n_boot)
    ly_b = np.log(np.maximum(boot_y, floor_eps))
    x_c = (log_n - np.mean(log_n))[:, None]
    y_c = ly_b - np.mean(ly_b, axis=0, keepdims=True)
    boot_alphas = -np.sum(x_c * y_c, axis=0) / max(float(np.sum(x_c * x_c)), 1e-12)
    ci_lo, ci_hi = np.percentile(boot_alphas, [2.5, 97.5])

    # Leave-one-N-out sensitivity
    lono: dict[str, float] = {}
    for drop_i in range(k_pts):
        keep = [j for j in range(k_pts) if j != drop_i]
        ln_k = np.log(ns_arr[keep])
        ly_k = np.log(np.maximum(point_y[keep], floor_eps))
        xc_k = ln_k - np.mean(ln_k)
        yc_k = ly_k - np.mean(ly_k)
        lono[f"drop_N{int(ns_arr[drop_i])}"] = round(float(-np.sum(xc_k * yc_k) / max(float(np.sum(xc_k * xc_k)), 1e-12)), 4)

    return {
        "n_points": int(k_pts),
        "ns": [int(x) for x in ns_arr],
        "means": [round(float(x), 6) for x in point_y],
        "alpha": round(float(alpha_hat), 4),
        "alpha_boot_se": round(float(np.std(boot_alphas, ddof=1)), 4),
        "alpha_boot_ci95_cond_seed42": [round(float(ci_lo), 4), round(float(ci_hi), 4)],
        "log_A": round(float(log_a_hat), 4),
        "r2_loglog": round(float(r2_hat), 4),
        "leave_one_n_out_alpha": lono,
    }


def _classify_crossing_n(
    ns: np.ndarray,
    ys: np.ndarray,
    target_y: float,
    higher_is_better: bool = True,
) -> tuple[str, float | None]:
    """Classify piecewise log-linear crossing N*(target_y) into {finite, left_censored, right_censored, non_identifiable} (P0-1)."""
    # Transform so that reaching target means v >= 0
    v = (ys - target_y) if higher_is_better else (target_y - ys)
    if np.all(v >= 0.0):
        return "left_censored", None
    if np.all(v < 0.0):
        return "right_censored", None
    # Started at/above target but subsequently dropped below target -> non-monotone repeated crossing!
    if v[0] >= 0.0:
        return "non_identifiable", None

    # Count sign crossings along increasing N (v[0] < 0 guaranteed here)
    crossings: list[float] = []
    for i in range(len(ns) - 1):
        if (v[i] < 0.0 and v[i + 1] >= 0.0) or (v[i] >= 0.0 and v[i + 1] < 0.0):
            dv = v[i + 1] - v[i]
            t = 0.0 if abs(dv) < 1e-12 else float(-v[i] / dv)
            log_n_star = math.log(ns[i]) + t * (math.log(ns[i + 1]) - math.log(ns[i]))
            crossings.append(math.exp(log_n_star))
    if len(crossings) == 1:
        return "finite", float(crossings[0])
    return "non_identifiable", None


def _classify_meff_ratio(
    st_a: str,
    xa: float | None,
    n_min_a: float,
    n_max_a: float,
    st_b: str,
    xb: float | None,
    n_min_b: float,
    n_max_b: float,
) -> tuple[str, float | None, float | None, float | None]:
    """Unified ratio classification for M_eff(y) = N_B(y) / N_A(y) used identically for point & bootstrap (P0-1).

    Returns `(category, meff_val, lower_bound_gt, upper_bound_lt)`:
      - `finite`: both N_A and N_B finite -> exact `N_B / N_A`.
      - `right_censored` (lower-bounded M_eff > LB):
          (A=finite, B=right), (A=left, B=right), or (A=left, B=finite).
      - `left_censored` (upper-bounded M_eff < UB):
          (A=right, B=finite), (A=finite, B=left), or (A=right, B=left).
      - `non_identifiable`: both left, both right, or either non_identifiable.
    """
    if st_a == "non_identifiable" or st_b == "non_identifiable":
        return "non_identifiable", None, None, None
    if st_a == "finite" and st_b == "finite" and xa is not None and xb is not None:
        return "finite", float(xb / xa), None, None
    # Right-censored ratio (lower bound on M_eff = N_B / N_A):
    if st_a == "finite" and st_b == "right_censored" and xa is not None:
        return "right_censored", None, float(n_max_b / xa), None
    if st_a == "left_censored" and st_b == "right_censored":
        return "right_censored", None, float(n_max_b / n_min_a), None
    if st_a == "left_censored" and st_b == "finite" and xb is not None:
        return "right_censored", None, float(xb / n_min_a), None
    # Left-censored ratio (upper bound on M_eff = N_B / N_A):
    if st_a == "right_censored" and st_b == "finite" and xb is not None:
        return "left_censored", None, None, float(xb / n_max_a)
    if st_a == "finite" and st_b == "left_censored" and xa is not None:
        return "left_censored", None, None, float(n_min_b / xa)
    if st_a == "right_censored" and st_b == "left_censored":
        return "left_censored", None, None, float(n_min_b / n_max_a)
    # Same-side censoring (both left or both right): ratio direction unidentifiable!
    return "non_identifiable", None, None, None


def compute_meff_bootstrap(
    ns_a: Sequence[int],
    mat_a: Sequence[Sequence[float]],
    ns_b: Sequence[int],
    mat_b: Sequence[Sequence[float]],
    target_y: float,
    higher_is_better: bool = True,
    n_boot: int = 10000,
    seed: int = 202607,
) -> dict[str, Any]:
    """Compute M_eff(y) = N_B(y) / N_A(y) with unified 4-category censoring classification across point & bootstrap (P0-1)."""
    na = np.asarray(ns_a, dtype=float)
    nb = np.asarray(ns_b, dtype=float)
    ma = np.asarray(mat_a, dtype=float)
    mb = np.asarray(mat_b, dtype=float)
    assert ma.shape[1] == mb.shape[1]
    n_worlds = ma.shape[1]

    ya_pt = np.mean(ma, axis=1)
    yb_pt = np.mean(mb, axis=1)
    st_a, n_star_a = _classify_crossing_n(na, ya_pt, target_y, higher_is_better)
    st_b, n_star_b = _classify_crossing_n(nb, yb_pt, target_y, higher_is_better)
    point_cat, point_meff, point_lb, point_ub = _classify_meff_ratio(
        st_a, n_star_a, float(na[0]), float(na[-1]),
        st_b, n_star_b, float(nb[0]), float(nb[-1]),
    )

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_worlds, size=(n_boot, n_worlds))
    boot_ya = np.mean(ma[:, idx], axis=2)  # (Ka, n_boot)
    boot_yb = np.mean(mb[:, idx], axis=2)  # (Kb, n_boot)

    cats = {"finite": 0, "right_censored": 0, "left_censored": 0, "non_identifiable": 0}
    finite_vals: list[float] = []
    for bi in range(n_boot):
        ca, xa = _classify_crossing_n(na, boot_ya[:, bi], target_y, higher_is_better)
        cb, xb = _classify_crossing_n(nb, boot_yb[:, bi], target_y, higher_is_better)
        b_cat, b_val, _, _ = _classify_meff_ratio(
            ca, xa, float(na[0]), float(na[-1]),
            cb, xb, float(nb[0]), float(nb[-1]),
        )
        cats[b_cat] += 1
        if b_cat == "finite" and b_val is not None:
            finite_vals.append(b_val)

    finite_ci = [round(float(x), 3) for x in np.percentile(finite_vals, [2.5, 97.5])] if len(finite_vals) >= 20 else None
    return {
        "target_y": float(target_y),
        "higher_is_better": bool(higher_is_better),
        "n_boot": int(n_boot),
        "curve_a_status": st_a,
        "curve_a_n_star": round(float(n_star_a), 1) if n_star_a is not None else None,
        "curve_b_status": st_b,
        "curve_b_n_star": round(float(n_star_b), 1) if n_star_b is not None else None,
        "point_category": point_cat,
        "point_meff": round(float(point_meff), 3) if point_meff is not None else None,
        "point_lower_bound_gt": round(float(point_lb), 3) if point_lb is not None else None,
        "point_upper_bound_lt": round(float(point_ub), 3) if point_ub is not None else None,
        "bootstrap_category_pct": {k: round(100.0 * v / n_boot, 2) for k, v in cats.items()},
        "finite_boot_ci95_cond_seed42": finite_ci,
    }


def compute_single_curve_crossing_bootstrap(
    ns: Sequence[int],
    mat: Sequence[Sequence[float]],
    target_y: float,
    higher_is_better: bool = False,
    n_boot: int = 10000,
    seed: int = 202607,
) -> dict[str, Any]:
    """Single-curve target crossing N*(y) with 10,000-bootstrap censoring breakdown (e.g. MM PosMAE 12mm/9mm, P0-1)."""
    na = np.asarray(ns, dtype=float)
    ma = np.asarray(mat, dtype=float)
    n_worlds = ma.shape[1]
    st, n_star = _classify_crossing_n(na, np.mean(ma, axis=1), target_y, higher_is_better)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_worlds, size=(n_boot, n_worlds))
    boot_y = np.mean(ma[:, idx], axis=2)
    cats = {"finite": 0, "right_censored": 0, "left_censored": 0, "non_identifiable": 0}
    vals: list[float] = []
    for bi in range(n_boot):
        c, x = _classify_crossing_n(na, boot_y[:, bi], target_y, higher_is_better)
        cats[c] += 1
        if c == "finite" and x is not None:
            vals.append(float(x))
    ci = [round(float(x), 1) for x in np.percentile(vals, [2.5, 97.5])] if len(vals) >= 20 else None
    return {
        "target_y": float(target_y),
        "higher_is_better": bool(higher_is_better),
        "n_boot": int(n_boot),
        "point_status": st,
        "point_n_star": round(float(n_star), 1) if n_star is not None else None,
        "bootstrap_category_pct": {k: round(100.0 * v / n_boot, 2) for k, v in cats.items()},
        "finite_n_star_boot_ci95_cond_seed42": ci,
    }


def compute_local_loglog_increments(
    ns: Sequence[int],
    per_world_loss_by_n: Sequence[Sequence[float]],
    floor_eps: float = 1e-4,
    n_boot: int = 10000,
    seed: int = 202607,
) -> list[dict[str, Any]]:
    """Adjacent local log-log slope increments `-d(log y)/d(log N)` with shared-world bootstrap CIs for 3-point curves (P1-5)."""
    ns_arr = np.asarray(ns, dtype=float)
    mat = np.asarray(per_world_loss_by_n, dtype=float)
    n_worlds = mat.shape[1]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_worlds, size=(n_boot, n_worlds))
    boot_y = np.mean(mat[:, idx], axis=2)
    pt_y = np.mean(mat, axis=1)
    out: list[dict[str, Any]] = []
    for i in range(len(ns_arr) - 1):
        dlogn = math.log(ns_arr[i + 1]) - math.log(ns_arr[i])
        slope_pt = -(math.log(max(float(pt_y[i + 1]), floor_eps)) - math.log(max(float(pt_y[i]), floor_eps))) / dlogn
        ly0 = np.log(np.maximum(boot_y[i], floor_eps))
        ly1 = np.log(np.maximum(boot_y[i + 1], floor_eps))
        b_slopes = -(ly1 - ly0) / dlogn
        lo, hi = np.percentile(b_slopes, [2.5, 97.5])
        out.append({
            "interval": f"N{int(ns_arr[i])}->N{int(ns_arr[i+1])}",
            "y_start": round(float(pt_y[i]), 6),
            "y_end": round(float(pt_y[i + 1]), 6),
            "local_alpha": round(float(slope_pt), 4),
            "boot_ci95_cond_seed42": [round(float(lo), 4), round(float(hi), 4)],
        })
    return out
