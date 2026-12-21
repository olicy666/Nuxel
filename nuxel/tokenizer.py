"""Fixed-slot discrete tokenizer for Canonical Nuxel Worlds.

Key design properties:
  - Fixed arity: 7 tokens/Field, 4 tokens/Body, 21 tokens/Nuxel (explicit parent_idx), 8 tokens/Edge.
  - Exact-zero symmetric quantization: symmetric ranges (gravity, pos_hat, quat_s3) use an odd
    effective grid (0..n_bins-2 when n_bins is even) so exact 0.0 maps to the center bin with zero bias.
  - Structural zero mass for CSG cavities (sign == -1): avoids artificial clipping on 0 kg cavities.
  - Smallest-3 quaternion quantization: encodes largest_idx (2 bits) with deterministic 1-ULP tie-break
    and enforces q_max >= max(|a|, |b|, |c|) on decode.
  - JointEdge grammar currently encodes positive upper limits (0, lim_hi) and body-origin anchors.
  - Supports both integer token-ID streams (native Transformer pretraining) and compact
    BPE-clean grammar strings (frozen-vocab LLM LoRA / zero-Blender direct generation).
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from decimal import Context, Decimal, InvalidOperation, ROUND_CEILING, ROUND_HALF_EVEN
from fractions import Fraction
from functools import lru_cache

import numpy as np

from .canonical import canonicalize_nuxel, canonicalize_quat, canonicalize_world
from .field import PhysicsField
from .interactions import BondEdge, JointEdge, SurfacePatchEdge
from .primitives import GaussianParam, MaterialBelief, Nuxel, NuxelBody, quat_normalize
from .world import NuxelWorld


REGIMES = ("fixed", "rigid", "articulated", "elastoplastic", "granular", "fluid")
REGIME_TO_ID = {name: i for i, name in enumerate(REGIMES)}

AXES = (
    np.array([1.0, 0.0, 0.0]),
    np.array([0.0, 1.0, 0.0]),
    np.array([0.0, 0.0, 1.0]),
    np.array([-1.0, 0.0, 0.0]),
    np.array([0.0, -1.0, 0.0]),
    np.array([0.0, 0.0, -1.0]),
)
AXIS_NAMES = ("+X", "+Y", "+Z", "-X", "-Y", "-Z")

# Reserved special token IDs (0..15); quantized numeric bins occupy [16, 16 + n_bins - 1]
TOK_BOS = 0
TOK_EOS = 1
TOK_FIELD = 2
TOK_BODY = 3
TOK_END_BODY = 4
TOK_NUXEL = 5
TOK_EDGE_JOINT = 6
TOK_EDGE_BOND = 7
TOK_NONE = 8
BIN_OFFSET = 16

INV_SQRT2 = 1.0 / math.sqrt(2.0)

SUPPORTED_CODECS = (
    "opaque_8bit",
    "opaque_10bit",
    "material_decimal",
    "full_decimal",
    "full_decimal_anchored",
    "compact_json",
)

_CANON_DEC_RE = re.compile(r"^(?:0(?:\.\d+)?|-?(?:[1-9]\d*(?:\.\d+)?|0\.\d+))$", re.ASCII)
_NONNEG_INT_RE = re.compile(r"^(?:0|[1-9]\d*)$", re.ASCII)

# Isolated Decimal contexts so canonical formatting, decoding, and conservative bound proofs
# are 100% invariant to any caller-modified thread-local decimal.getcontext()!
_CANON_DEC_CTX = Context(prec=28, rounding=ROUND_HALF_EVEN)
_CANON_MUL_CTX = Context(prec=40, rounding=ROUND_HALF_EVEN)  # exact for any two <=17-sig-digit float64s
_QUANT_DECIMALS = {d: (Decimal("1") if d <= 0 else Decimal(f"1e-{d}")) for d in range(9)}
_DEC_ZERO = Decimal("0")
_U_FRAC = Fraction(1, 1 << 53)
_ETA_FRAC = Fraction(1, 1 << 1075)
_ONE_MINUS_U_FRAC = Fraction(1, 1) - _U_FRAC
_ONE_PLUS_U_FRAC = Fraction(1, 1) + _U_FRAC
_CENT_FRAC = Fraction(1, 100)


def _canon_dmul(a: float | str | Decimal, b: float | str | Decimal) -> Decimal:
    """Exact context-isolated Decimal product of two canonical operands."""
    da = a if isinstance(a, Decimal) else Decimal(str(a))
    db = b if isinstance(b, Decimal) else Decimal(str(b))
    return _CANON_MUL_CTX.multiply(da, db)


def _canon_dmul_float(a: float | str | Decimal, b: float | str | Decimal) -> float:
    """Context-isolated non-negative float64 decode of `a * b`."""
    return max(0.0, float(_canon_dmul(a, b)))


@lru_cache(maxsize=16384)
def _quant_decimal_cached(v: float, decimals: int) -> Decimal:
    q = _QUANT_DECIMALS.get(decimals)
    if q is None:
        q = Decimal("1") if decimals <= 0 else Decimal(f"1e-{decimals}")
    # Use exact shortest IEEE-754 decimal representation under isolated prec=28 context
    d = Decimal(str(v)).quantize(q, rounding=ROUND_HALF_EVEN, context=_CANON_DEC_CTX)
    if d == 0:
        return _DEC_ZERO
    return d


def _quant_decimal(val: float, decimals: int) -> Decimal:
    v = float(val)
    if v == 0.0:
        return _DEC_ZERO
    if not math.isfinite(v):
        raise ValueError(f"non-finite value cannot be formatted canonically: {val!r}")
    return _quant_decimal_cached(v, decimals)


@lru_cache(maxsize=16384)
def _fmt_canon_dec_cached(v: float, decimals: int) -> str:
    d = _quant_decimal_cached(v, decimals)
    if d == 0:
        return "0"
    if decimals <= 0:
        return str(int(d))
    return f"{d:.{decimals}f}"


def _fmt_canon_dec(val: float, decimals: int) -> str:
    """Format finite float canonically with ties-to-even; any zero prints strictly as '0'."""
    v = float(val)
    if v == 0.0:
        return "0"
    if not math.isfinite(v):
        raise ValueError(f"non-finite value cannot be formatted canonically: {val!r}")
    return _fmt_canon_dec_cached(v, decimals)


def _fmt_canon_dec_1or2(val: float) -> str:
    """Preserve exact v1.0 1-decimal joint tokens when exact at 0.1; use 2 decimals ONLY for finer values (e.g. 0.05)."""
    d2 = _quant_decimal(val, 2)
    if d2 == 0:
        return "0"
    d1 = _quant_decimal(float(d2), 1)
    if d2 == d1:
        return f"{d1:.1f}"
    return f"{d2:.2f}"


def _parse_canon_dec_1or2(raw: str, strict: bool = True) -> float:
    """Parse canonical joint parameter: '0', v1.0 1-decimal ('1.6'), or non-trailing-zero 2-decimal ('0.05')."""
    if not strict:
        return _parse_canon_dec(raw, strict=False)
    if not isinstance(raw, str) or not _CANON_DEC_RE.match(raw):
        raise ValueError(f"invalid canonical decimal token {raw!r}")
    v = float(raw)
    if not math.isfinite(v) or (raw.startswith("-") and v == 0.0):
        raise ValueError(f"invalid canonical decimal token {raw!r}")
    if v == 0.0:
        if raw != "0":
            raise ValueError(f"canonical zero must be '0', got {raw!r}")
        return 0.0
    if "." not in raw:
        raise ValueError(f"expected 1 or 2 decimal places, got {raw!r}")
    frac = raw.split(".", 1)[1]
    if len(frac) == 1 or (len(frac) == 2 and not frac.endswith("0")):
        return v
    raise ValueError(f"expected canonical 1-decimal or non-trailing-zero 2-decimal token, got {raw!r}")


_MAX_CANON_REL = math.nextafter(1e26, 0.0)


def _next_canon_2dec(r_dec: float, tok: str) -> float | None:
    """Return the immediately next strictly larger distinct canonical 2-decimal float <= _MAX_CANON_REL, or None."""
    if r_dec >= _MAX_CANON_REL:
        return None
    cand_ulp = math.nextafter(r_dec, math.inf)
    if not math.isfinite(cand_ulp) or cand_ulp > _MAX_CANON_REL:
        return None
    try:
        tok_ulp = _fmt_canon_dec(cand_ulp, 2)
    except (InvalidOperation, OverflowError, ValueError):
        return None
    if tok_ulp != tok:
        r_out = _parse_canon_dec(tok_ulp, strict=True, decimals=2)
        return r_out if r_out <= _MAX_CANON_REL else None
    # Here ulp < 0.005 so +0.01 cent is the exact next distinct canonical 2-decimal token.
    try:
        cand_cent = float(Fraction(Decimal(str(r_dec))) + Fraction(1, 100))
        if not math.isfinite(cand_cent) or cand_cent > _MAX_CANON_REL:
            return None
        tok_cent = _fmt_canon_dec(cand_cent, 2)
    except (InvalidOperation, OverflowError, ValueError):
        return None
    if tok_cent != tok:
        r_out = _parse_canon_dec(tok_cent, strict=True, decimals=2)
        return r_out if r_out <= _MAX_CANON_REL else None
    # Defensive fallback if rounding ties still collide with tok
    cur = cand_ulp
    while math.isfinite(cur) and cur < _MAX_CANON_REL:
        cur = math.nextafter(cur, math.inf)
        if cur > _MAX_CANON_REL:
            return None
        try:
            t_cur = _fmt_canon_dec(cur, 2)
        except (InvalidOperation, OverflowError, ValueError):
            return None
        if t_cur != tok:
            r_out = _parse_canon_dec(t_cur, strict=True, decimals=2)
            return r_out if r_out <= _MAX_CANON_REL else None
    return None


def _prev_canon_2dec(r_dec: float, tok: str) -> float | None:
    """Return the immediately preceding strictly smaller distinct non-negative canonical 2-decimal float."""
    if r_dec <= 0.0:
        return None
    cand_ulp = math.nextafter(r_dec, 0.0)
    if cand_ulp >= 0.0:
        try:
            tok_ulp = _fmt_canon_dec(cand_ulp, 2)
        except (InvalidOperation, OverflowError, ValueError):
            tok_ulp = tok
        if tok_ulp != tok:
            return _parse_canon_dec(tok_ulp, strict=True, decimals=2)
    prev_f = Fraction(Decimal(str(r_dec))) - Fraction(1, 100)
    if prev_f < 0:
        return 0.0
    cand_cent = float(prev_f)
    tok_cent = _fmt_canon_dec(cand_cent, 2)
    if tok_cent != tok:
        return _parse_canon_dec(tok_cent, strict=True, decimals=2)
    return None


@lru_cache(maxsize=8192)
def _conservative_rel_bound(
    mean: float,
    std: float,
    q: float,
    k_min: Fraction,
    default_rel: float = 0.0,
    _verify_idem: bool = True,
) -> float:
    """Exact provable conservative 2-decimal relative std ceiling for ALL IEEE-754 float64 k >= k_min.

    Guarantees on the ACTUAL serialized -> strictly parsed -> decoded standard deviation
    `s_dec = float(Decimal(str(q)) * Decimal(str(r_dec)))` (accounting for omitted default `default_rel`
    such as `0.10` on `M`/`SP` when omitted by the encoder) that:
      1. `s_dec >= std` (both exact Decimal/Fraction and IEEE-754 float64),
      2. `q - k * s_dec <= mean - k * std` for EVERY IEEE-754 float64 `k >= k_min` (zero tolerance!),
         proven via exact rational (`Fraction`) IEEE-754 roundoff bounds when `q > mean`
         and exact monotonicity of round-to-nearest-even when `q <= mean`,
      3. Exact minimality of Step 1 (`r_first_valid` tightened downward to the true minimum valid token),
      4. Soundness & Completeness of 1-round idempotence: combines Knaster-Tarski monotone fixed-point
         iteration (`T(r) = F_0(D(r))`, which provably skips zero fixed points) with multi-scale
         decimal coarsening (`10^p`) and an exhaustive Knaster-Tarski tail sweep to the canonical
         ceiling `< 1e26`, raising `ValueError` ONLY when no representable fixed point exists.
    """
    if q <= 1e-12:
        return 0.0
    m_f = max(0.0, float(mean))
    s_f = max(0.0, float(std))
    q_f = float(q)
    if not (math.isfinite(m_f) and math.isfinite(s_f) and math.isfinite(q_f)):
        raise ValueError(f"non-finite belief params: mean={mean!r}, std={std!r}, q={q!r}")

    fm = Fraction(m_f)
    fs = Fraction(s_f)
    fq = Fraction(q_f)
    if fq <= 0:
        return 0.0

    dm = Decimal(str(m_f))
    ds = Decimal(str(s_f))
    dq = Decimal(str(q_f))
    fdm = Fraction(dm)
    fds = Fraction(ds)
    fdq = Fraction(dq)
    lb_orig_dec = fdm - k_min * fds

    u = _U_FRAC
    eta = _ETA_FRAC
    one_minus_u = _ONE_MINUS_U_FRAC
    one_plus_u = _ONE_PLUS_U_FRAC
    upward = (q_f > m_f) or (dq > dm)

    if upward:
        s_need_dec = max(fds, fds + (fdq - fdm) / k_min)
        s_need_f64 = (fs * one_plus_u + ((fq - fm) + eta) / k_min) / one_minus_u
        r_need = max(s_need_dec / fdq, s_need_f64 / fdq)
    else:
        r_need = (fds / fdq) if fds > 0 else Fraction(0, 1)

    r_min_floor = float(default_rel) if default_rel > 0.0 else 0.0
    if default_rel > 0.0:
        r_def = Fraction(Decimal(str(default_rel)))
        if r_need < r_def:
            r_need = r_def

    if r_need <= 0:
        return 0.0

    n_cents = (r_need.numerator * 100 + r_need.denominator - 1) // r_need.denominator
    try:
        r_start = float(Fraction(n_cents, 100))
    except OverflowError:
        r_start = math.inf

    k_f = float(k_min)
    k_next_f = math.nextafter(k_f, math.inf)

    def _eval_bounds(r_val: float) -> tuple[bool, float, str, float] | None:
        """Returns (bounds_ok, r_dec, tok, s_dec_f) or None if r_val exceeds [0, _MAX_CANON_REL] / float64 range."""
        if not math.isfinite(r_val) or r_val < 0.0 or r_val > _MAX_CANON_REL:
            return None
        try:
            tok = _fmt_canon_dec(r_val, 2)
        except (InvalidOperation, OverflowError, ValueError):
            return None
        r_dec = _parse_canon_dec(tok, strict=True, decimals=2)
        if r_dec > _MAX_CANON_REL:
            return None
        try:
            s_dec_d = _canon_dmul(dq, Decimal(str(r_dec)))
        except (InvalidOperation, OverflowError):
            return None
        s_dec_f = float(s_dec_d)
        if not math.isfinite(s_dec_f):
            return None
        fs_dec_d = Fraction(s_dec_d)
        fs_dec_f = Fraction(s_dec_f)
        dec_ok = (fs_dec_d >= fds) and ((fdq - k_min * fs_dec_d) <= lb_orig_dec)
        if upward:
            slope_margin = one_minus_u * fs_dec_f - one_plus_u * fs
            f64_ok = (
                (s_dec_f >= s_f)
                and (slope_margin >= 0)
                and (k_min * slope_margin >= (fq - fm) + eta)
                and ((q_f - k_f * s_dec_f) <= (m_f - k_f * s_f))
                and ((q_f - k_next_f * s_dec_f) <= (m_f - k_next_f * s_f))
            )
        else:
            f64_ok = (
                (s_dec_f >= s_f)
                and ((q_f - k_f * s_dec_f) <= (m_f - k_f * s_f))
                and ((q_f - k_next_f * s_dec_f) <= (m_f - k_next_f * s_f))
            )
        return (dec_ok and f64_ok, r_dec, tok, s_dec_f)

    def _eval_tarski(r_val: float) -> tuple[bool, bool, float, str, float | None] | None:
        """Returns (bounds_ok, idem_ok, r_dec, tok, r_p2) or None on canonical/float64 overflow."""
        eb = _eval_bounds(r_val)
        if eb is None:
            return None
        bounds_ok, r_dec, tok, s_dec_f = eb
        if not bounds_ok:
            return (False, False, r_dec, tok, None)
        if not _verify_idem:
            return (True, True, r_dec, tok, r_dec)
        try:
            r_p2 = _conservative_rel_bound(
                q_f, s_dec_f, q_f, k_min, default_rel=default_rel, _verify_idem=False,
            )
        except ValueError:
            return None
        return (True, _fmt_canon_dec(r_p2, 2) == tok, r_dec, tok, r_p2)

    # Step 1: Locate the TRUE exact minimum valid token >= r_min_floor satisfying dec_ok and f64_ok.
    r_cand = r_start if (math.isfinite(r_start) and r_start <= _MAX_CANON_REL) else _MAX_CANON_REL
    ev0 = _eval_bounds(r_cand)
    if ev0 is None and math.isfinite(r_start) and r_start <= _MAX_CANON_REL:
        try:
            r_prev0 = _prev_canon_2dec(r_start, _fmt_canon_dec(r_start, 2))
        except (InvalidOperation, OverflowError, ValueError):
            r_prev0 = None
        if r_prev0 is not None and r_prev0 >= r_min_floor:
            ev0 = _eval_bounds(r_prev0)
    if ev0 is None:
        # Try largest canonical 2-decimal token < 1e26 (in case r_start just crossed 1e26 while float(dq*r) rounded up).
        ev0 = _eval_bounds(_MAX_CANON_REL)
        if ev0 is None or not ev0[0]:
            raise ValueError(
                f"conservative relative uncertainty {r_start!r} exceeds canonical decimal range "
                f"for mean={mean}, std={std}, q={q}"
            )
    while not ev0[0]:
        r_nxt = _next_canon_2dec(ev0[1], ev0[2])
        if r_nxt is None:
            raise ValueError(
                f"conservative relative uncertainty exceeds canonical decimal range for mean={mean}, std={std}, q={q}"
            )
        ev0 = _eval_bounds(r_nxt)
        if ev0 is None:
            raise ValueError(
                f"conservative relative uncertainty exceeds canonical decimal range for mean={mean}, std={std}, q={q}"
            )

    # Tighten downward to the literal minimum token >= r_min_floor satisfying bounds_ok!
    r_first, tok_first = ev0[1], ev0[2]
    while r_first > r_min_floor:
        r_prev = _prev_canon_2dec(r_first, tok_first)
        if r_prev is None or r_prev < r_min_floor:
            break
        ev_prev = _eval_bounds(r_prev)
        if ev_prev is not None and ev_prev[0]:
            r_first, tok_first = ev_prev[1], ev_prev[2]
        else:
            break

    if not _verify_idem:
        return r_first

    # Step 2a: Exact minimal Knaster-Tarski fixed-point iteration (64 iterations).
    # Since T(r) = F_0(D(r)) is monotone non-decreasing on the finite totally ordered set of
    # canonical 2-decimal tokens, jumping r -> T(r) (when T(r) > r) skips ZERO fixed points!
    r_cur = r_first
    for _ in range(64):
        ev = _eval_tarski(r_cur)
        if ev is None:
            raise ValueError(
                f"no representable canonical 2-decimal fixed point exists within <1e26 for mean={mean}, std={std}, q={q}"
            )
        bounds_ok, idem_ok, r_dec, tok_cur, r_p2 = ev
        if bounds_ok and idem_ok:
            return r_dec
        if r_p2 is not None and r_p2 > r_dec:
            r_cur = r_p2
        else:
            r_nxt = _next_canon_2dec(r_dec, tok_cur)
            if r_nxt is None:
                raise ValueError(
                    f"no representable canonical 2-decimal fixed point exists within <1e26 "
                    f"for mean={mean}, std={std}, q={q}"
                )
            r_cur = r_nxt

    # Step 2b: Fast multi-scale decimal coarsening (grid = 10^p, p = -1..25, next 10 multiples per decade).
    # Resolves long linear float64-rounding drifts (e.g. 900-step drift on 1000.1 * 1e13) in O(log10 r) checks.
    r_base_f = Fraction(Decimal(str(r_cur)))
    for p_exp in range(-1, 26):
        grid = Fraction(1, 10) if p_exp == -1 else Fraction(10 ** p_exp, 1)
        q_idx = (r_base_f.numerator * grid.denominator + r_base_f.denominator * grid.numerator - 1) // (
            r_base_f.denominator * grid.numerator
        )
        for j in range(10):
            cand_f = (q_idx + j) * grid
            try:
                cand_float = float(cand_f)
            except OverflowError:
                break
            if cand_float > _MAX_CANON_REL:
                break
            ev = _eval_tarski(cand_float)
            if ev is None:
                break
            bounds_ok, idem_ok, r_dec, _tok, _rp2 = ev
            if bounds_ok and idem_ok:
                return r_dec

    # Step 2c: Exhaustive Knaster-Tarski continuation to the exact canonical / float64 ceiling.
    # Guarantees 100% completeness: if ANY valid fixed point exists in [r_first, _MAX_CANON_REL],
    # monotone Tarski iteration from r_cur is mathematically guaranteed to reach it; only true
    # non-existence across the entire representable domain raises ValueError!
    while True:
        ev = _eval_tarski(r_cur)
        if ev is None:
            break
        bounds_ok, idem_ok, r_dec, tok_cur, r_p2 = ev
        if bounds_ok and idem_ok:
            return r_dec
        if r_p2 is not None and r_p2 > r_dec:
            r_cur = r_p2
        else:
            r_nxt = _next_canon_2dec(r_dec, tok_cur)
            if r_nxt is None:
                break
            r_cur = r_nxt

    raise ValueError(
        f"no representable canonical 2-decimal fixed point exists within <1e26 for mean={mean}, std={std}, q={q}"
    )


def _conservative_rel_fy(yf_mean: float, yf_std: float, yf_q: float, default_rel: float = 0.0) -> float:
    """Exact provable conservative 2-decimal rel_fy ceiling for ALL IEEE-754 float64 k >= 2.0."""
    return _conservative_rel_bound(yf_mean, yf_std, yf_q, Fraction(2, 1), default_rel=default_rel)


def _conservative_rel_mu(mu_mean: float, mu_std: float, mu_q: float, default_rel: float = 0.0) -> float:
    """Exact provable conservative 2-decimal rel_mu ceiling for ALL IEEE-754 float64 k >= 1.5."""
    return _conservative_rel_bound(mu_mean, mu_std, mu_q, Fraction(3, 2), default_rel=default_rel)


def _quantize_barr_safe(size_q: tuple[float, float, float], taper, bend) -> tuple[float, float, float, float]:
    """Quantize Barr taper/bend to 2 decimals while guaranteeing strict non-folding domain on quantized size!"""
    kx_q = float(np.clip(float(_quant_decimal(taper[0], 2)), -0.95, 0.95))
    ky_q = float(np.clip(float(_quant_decimal(taper[1], 2)), -0.95, 0.95))
    bk_q = float(_quant_decimal(bend[0], 2))
    ba_q = float(_quant_decimal(bend[1], 2)) if abs(bk_q) > 1e-6 else 0.0
    if abs(bk_q) > 1e-6:
        sx_q, sy_q, sz_q = float(size_q[0]), float(size_q[1]), float(size_q[2])
        u_max = abs(math.cos(ba_q)) * sx_q * (1.0 + abs(kx_q)) + abs(math.sin(ba_q)) * sy_q * (1.0 + abs(ky_q))
        lim_u = (0.95 / max(u_max, 1e-9)) if u_max > 1e-9 else 1e9
        lim_z = ((math.pi - 0.05) / max(sz_q, 1e-9)) if sz_q > 1e-9 else 1e9
        max_k = min(lim_u, lim_z)
        if abs(bk_q) >= max_k - 1e-12:
            # Step down to largest strictly valid 2-decimal curvature so strict decode ALWAYS succeeds!
            cand = math.floor(max_k * 100.0) / 100.0
            while cand > 0.0 and (cand * u_max >= 0.95 or cand * sz_q >= math.pi - 0.05):
                cand = round(cand - 0.01, 2)
            bk_q = math.copysign(max(0.0, cand), bk_q)
            if abs(bk_q) <= 1e-6:
                bk_q = 0.0
                ba_q = 0.0
    return kx_q, ky_q, bk_q, ba_q


def _json_canon_num(val: float, decimals: int) -> int | float:
    """Quantize float identically to _fmt_canon_dec for compact canonical JSON (idempotent)."""
    d = _quant_decimal(val, decimals)
    if d == 0:
        return 0
    if decimals <= 0:
        return int(d)
    return float(d)


def _parse_canon_dec(raw: str, strict: bool = True, decimals: int | None = None) -> float:
    """Parse canonical decimal token; strict mode enforces ASCII-only digits, no -0/sci/+/leading-0,
    and exact fixed decimal width when `decimals` is specified ('0' for zero, exact width for non-zero)."""
    if not isinstance(raw, str):
        raise ValueError(f"expected decimal string token, got {type(raw).__name__}")
    if strict:
        if not _CANON_DEC_RE.match(raw):
            raise ValueError(f"invalid canonical decimal token {raw!r}")
        v = float(raw)
        if not math.isfinite(v):
            raise ValueError(f"non-finite decimal token {raw!r}")
        if raw.startswith("-") and v == 0.0:
            raise ValueError(f"negative zero rejected in strict mode: {raw!r}")
        if decimals is not None:
            if v == 0.0:
                if raw != "0":
                    raise ValueError(f"canonical zero must be '0', got {raw!r}")
            elif decimals == 0:
                if "." in raw:
                    raise ValueError(f"integer decimal field (decimals=0) rejects fractional token {raw!r}")
            else:
                if "." not in raw or len(raw.split(".", 1)[1]) != decimals:
                    raise ValueError(f"expected exactly {decimals} decimal places, got {raw!r}")
        return v
    v = float(raw)
    if not math.isfinite(v):
        raise ValueError(f"non-finite decimal token {raw!r}")
    return 0.0 if v == 0.0 else v


def _parse_nonneg_int(raw: str, strict: bool = True) -> int:
    if not isinstance(raw, str):
        raise ValueError(f"expected integer string token, got {type(raw).__name__}")
    if strict and not _NONNEG_INT_RE.match(raw):
        raise ValueError(f"invalid non-negative integer token {raw!r}")
    v = int(raw)
    if v < 0:
        raise ValueError(f"negative integer token rejected: {raw!r}")
    return v


def _parse_json_num(val: object, strict: bool = True) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"expected JSON number, got {type(val).__name__}: {val!r}")
    v = float(val)
    if not math.isfinite(v):
        raise ValueError(f"non-finite JSON number: {val!r}")
    if strict and math.copysign(1.0, v) < 0.0 and v == 0.0:
        raise ValueError("negative zero rejected in strict JSON mode")
    return 0.0 if v == 0.0 else v


def _parse_json_int(val: object, strict: bool = True) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"expected JSON integer, got {type(val).__name__}: {val!r}")
    if strict and val < 0:
        raise ValueError(f"negative JSON integer rejected: {val!r}")
    return int(val)

# Physical quantization ranges (explicitly checked; strict_bounds=True raises on overflow)
RANGES = {
    "gravity": (-20.0, 20.0),
    "log_scale_ref": (-2.0, 1.0),         # 0.01 m .. 10 m
    "log_mass_ref": (-3.0, 3.0),          # 1 g .. 1000 kg
    "log_damping": (-3.0, 1.5),           # 0.001 .. 31.6
    "pos_hat": (-12.0, 12.0),             # +/- 12 * L_ref
    "quat_s3": (-INV_SQRT2, INV_SQRT2),   # smallest-3 components
    "log_size_hat": (-2.0, 1.5),          # 0.01*L_ref .. 31.6*L_ref
    "eps": (0.10, 2.00),
    "log_mass": (-3.0, 3.0),              # 1e-3 .. 1e3 kg
    "log_friction": (-2.0, 0.5),          # 0.01 .. 3.16
    "log_stiffness": (1.0, 7.0),          # 10 .. 1e7 N/m
    "log_yield": (-1.0, 4.0),             # 0.1 .. 1e4 N
    "rel_std": (0.0, 1.5),                # sigma / mean in [0, 1.5]
    "fill_ratio": (0.0, 1.0),
    "joint_limit": (0.0, 3.2),            # meters or radians
    "log_joint_param": (-2.0, 2.5),       # 0.01 .. 316
}


@dataclass
class NuxelTokenizer:
    n_bins: int = 256
    strict_bounds: bool = False
    last_encode_stats: dict = field(default_factory=dict)

    def __post_init__(self):
        self.n_bins = int(self.n_bins)
        if self.n_bins < 32:
            raise ValueError("n_bins must be >= 32 (required for packed meta & discrete indices)")

    @property
    def vocab_size(self) -> int:
        return BIN_OFFSET + self.n_bins

    def _max_bin(self, key: str) -> int:
        lo, hi = RANGES[key]
        # Symmetric ranges use an odd number of active levels so exact 0.0 hits the center bin
        if abs(lo + hi) < 1e-12 and (self.n_bins % 2 == 0):
            return self.n_bins - 2
        return self.n_bins - 1

    def _quant(self, value: float, key: str, stats: dict) -> int:
        lo, hi = RANGES[key]
        v = float(value)
        if v < lo or v > hi:
            if self.strict_bounds:
                raise ValueError(f"value {v} out of range [{lo}, {hi}] for {key}")
            stats["clipped_count"] += 1
            clipped_fields = stats.setdefault("clipped_fields", {})
            clipped_fields[key] = clipped_fields.get(key, 0) + 1
            v = min(max(v, lo), hi)
        max_b = self._max_bin(key)
        u = (v - lo) / max(hi - lo, 1e-12)
        return int(round(u * max_b))

    def _dequant(self, b: int, key: str, strict: bool = False) -> float:
        lo, hi = RANGES[key]
        max_b = self._max_bin(key)
        bi = int(b)
        if strict and (bi < 0 or bi > max_b):
            raise ValueError(f"bin {bi} out of valid range [0, {max_b}] for {key}")
        idx = min(max(bi, 0), max_b)
        if abs(lo + hi) < 1e-12 and idx * 2 == max_b:
            return 0.0
        return lo + (idx / max(max_b, 1)) * (hi - lo)

    def _bin_tok(self, b: int) -> int:
        return BIN_OFFSET + min(max(int(b), 0), self.n_bins - 1)

    def _tok_bin(self, tok: int, strict: bool = False) -> int:
        raw = int(tok) - BIN_OFFSET
        if strict and (raw < 0 or raw >= self.n_bins):
            raise ValueError(f"token {tok} is not a valid bin token in [{BIN_OFFSET}, {BIN_OFFSET + self.n_bins - 1}]")
        return min(max(raw, 0), self.n_bins - 1)

    @staticmethod
    def _encode_quat_s3(q: np.ndarray) -> tuple[int, tuple[float, float, float]]:
        qn = canonicalize_quat(q)
        abs_q = np.abs(qn)
        # Deterministic tie-break guards 1-ULP flips on 90-degree rotations (e.g. [0.7071, 0, 0.7071, 0])
        largest = int(np.flatnonzero(abs_q >= abs_q.max() - 1e-12)[0])
        if qn[largest] < 0.0:
            qn = -qn
        rem = [float(qn[i]) for i in range(4) if i != largest]
        return largest, (rem[0], rem[1], rem[2])

    @staticmethod
    def _decode_quat_s3(largest: int, rem: tuple[float, float, float]) -> np.ndarray:
        a, b, c = rem
        # Enforce q_max = sqrt(1 - ||r||^2) >= max(|a|, |b|, |c|) <=> ||r||^2 + max(r_i^2) <= 1
        norm_sq = a * a + b * b + c * c
        max_rem_sq = max(a * a, b * b, c * c)
        denom_sq = norm_sq + max_rem_sq
        if denom_sq > 1.0:
            scale = 1.0 / math.sqrt(denom_sq)
            a, b, c = a * scale, b * scale, c * scale
            norm_sq = a * a + b * b + c * c
        q_max = math.sqrt(max(0.0, 1.0 - norm_sq))
        out = [0.0, 0.0, 0.0, 0.0]
        vals = [a, b, c]
        vi = 0
        for i in range(4):
            if i == largest:
                out[i] = q_max
            else:
                out[i] = vals[vi]
                vi += 1
        return canonicalize_quat(np.asarray(out, dtype=float))

    @staticmethod
    def _pack_meta(level: int, sign: int, largest_q: int) -> int:
        lv = min(max(int(level), 0), 3)
        sg = 0 if int(sign) >= 0 else 1
        lq = min(max(int(largest_q), 0), 3)
        return (lv << 3) | (sg << 2) | lq  # 0..31

    @staticmethod
    def _unpack_meta(code: int) -> tuple[int, int, int]:
        c = int(code) & 0x1F
        lv = (c >> 3) & 0x3
        sg = 1 if ((c >> 2) & 0x1) == 0 else -1
        lq = c & 0x3
        return lv, sg, lq

    @staticmethod
    def _nearest_axis_id(axis: np.ndarray) -> int:
        v = np.asarray(axis, dtype=float)
        v /= max(np.linalg.norm(v), 1e-12)
        dots = [float(np.dot(v, a)) for a in AXES]
        return int(np.argmax(dots))

    def encode(self, world: NuxelWorld, canonicalize: bool = True) -> list[int]:
        """Encode a NuxelWorld into a fixed-slot discrete integer token sequence."""
        w = canonicalize_world(world, rename_bodies=True, rename_nuxels=True, compute_diag=False) if canonicalize else world
        stats = {"clipped_count": 0, "n_bodies": len(w.bodies), "n_nuxels": w.primitive_count(), "n_edges": 0}
        tokens: list[int] = [TOK_BOS]

        # Field block: 7 tokens
        f = w.field
        l_ref = max(float(f.scale_ref_m), 1e-4)
        tokens.extend([
            TOK_FIELD,
            self._bin_tok(self._quant(f.gravity_mps2[0], "gravity", stats)),
            self._bin_tok(self._quant(f.gravity_mps2[1], "gravity", stats)),
            self._bin_tok(self._quant(f.gravity_mps2[2], "gravity", stats)),
            self._bin_tok(self._quant(math.log10(l_ref), "log_scale_ref", stats)),
            self._bin_tok(self._quant(math.log10(max(float(f.mass_ref_kg), 1e-4)), "log_mass_ref", stats)),
            self._bin_tok(self._quant(math.log10(max(float(f.env_damping), 0.0) + 1e-3), "log_damping", stats)),
        ])

        body_idx = {b.id: i for i, b in enumerate(w.bodies)}

        for b in w.bodies:
            # Body header: 4 tokens
            r_id = REGIME_TO_ID.get(b.regime, 1)
            c_tok = self._bin_tok(body_idx[b.container_id]) if (b.container_id in body_idx) else TOK_NONE
            fill_b = self._quant(b.fill_ratio_belief.mean, "fill_ratio", stats) if b.fill_ratio_belief is not None else 0
            tokens.extend([TOK_BODY, self._bin_tok(r_id), c_tok, self._bin_tok(fill_b)])

            pid_to_idx = {p.pid: idx for idx, p in enumerate(b.nuxels)}
            for p in b.nuxels:
                # Nuxel fixed 21-token slot (explicit parent_idx preserves full LOD & multi-root CSG trees)
                lq, (qa, qb, qc) = self._encode_quat_s3(p.quat)
                meta = self._pack_meta(p.level, p.sign, lq)
                parent_code = 0 if (p.parent_pid is None or p.parent_pid not in pid_to_idx) else (pid_to_idx[p.parent_pid] + 1)
                pos_hat = p.pos / l_ref
                size_hat = np.maximum(p.size / l_ref, 1e-4)
                mb = p.belief
                # Structural zero mass code for CSG negative cavities (sign < 0) avoids clipping
                if p.sign < 0:
                    mass_bin = 0
                    rel_m_bin = 0
                else:
                    mass_bin = self._quant(math.log10(max(mb.mass_kg.mean, 1e-12)), "log_mass", stats)
                    rel_m_bin = self._quant(mb.mass_kg.relative_uncertainty(), "rel_std", stats)
                tokens.extend([
                    TOK_NUXEL,
                    self._bin_tok(meta),
                    self._bin_tok(parent_code),
                    self._bin_tok(self._quant(pos_hat[0], "pos_hat", stats)),
                    self._bin_tok(self._quant(pos_hat[1], "pos_hat", stats)),
                    self._bin_tok(self._quant(pos_hat[2], "pos_hat", stats)),
                    self._bin_tok(self._quant(qa, "quat_s3", stats)),
                    self._bin_tok(self._quant(qb, "quat_s3", stats)),
                    self._bin_tok(self._quant(qc, "quat_s3", stats)),
                    self._bin_tok(self._quant(math.log10(size_hat[0]), "log_size_hat", stats)),
                    self._bin_tok(self._quant(math.log10(size_hat[1]), "log_size_hat", stats)),
                    self._bin_tok(self._quant(math.log10(size_hat[2]), "log_size_hat", stats)),
                    self._bin_tok(self._quant(p.eps[0], "eps", stats)),
                    self._bin_tok(self._quant(p.eps[1], "eps", stats)),
                    self._bin_tok(mass_bin),
                    self._bin_tok(self._quant(math.log10(max(mb.friction.mean, 1e-12)), "log_friction", stats)),
                    self._bin_tok(self._quant(math.log10(max(mb.stiffness_npm.mean, 1e-12)), "log_stiffness", stats)),
                    self._bin_tok(self._quant(math.log10(max(mb.yield_force_n.mean, 1e-12)), "log_yield", stats)),
                    self._bin_tok(rel_m_bin),
                    self._bin_tok(self._quant(mb.friction.relative_uncertainty(), "rel_std", stats)),
                    self._bin_tok(self._quant(mb.stiffness_npm.relative_uncertainty(), "rel_std", stats)),
                ])
            tokens.append(TOK_END_BODY)

        # Interaction edge blocks: 8 tokens each (Joint & Bond)
        for edge in w.interactions:
            if isinstance(edge, JointEdge):
                if edge.joint_type == "locked":
                    raise ValueError(
                        "legacy codec does not support joint_type='locked'; "
                        "use 'full_decimal' or 'full_decimal_anchored'"
                    )
                ba = edge.pair[0].split(".", 1)[0]
                bb = edge.pair[1].split(".", 1)[0]
                if ba not in body_idx or bb not in body_idx:
                    continue
                j_code = 0 if edge.joint_type == "prismatic" else 1
                ax_id = self._nearest_axis_id(edge.axis)
                tokens.extend([
                    TOK_EDGE_JOINT,
                    self._bin_tok(j_code),
                    self._bin_tok(body_idx[ba]),
                    self._bin_tok(body_idx[bb]),
                    self._bin_tok(ax_id),
                    self._bin_tok(self._quant(float(edge.limits[1]), "joint_limit", stats)),
                    self._bin_tok(self._quant(math.log10(max(edge.static_friction_belief.mean, 1e-2)), "log_joint_param", stats)),
                    self._bin_tok(self._quant(math.log10(max(edge.damping_belief.mean, 1e-2)), "log_joint_param", stats)),
                ])
                stats["n_edges"] += 1
            elif isinstance(edge, BondEdge):
                ba = edge.pair[0].split(".", 1)[0]
                bb = edge.pair[1].split(".", 1)[0]
                if ba not in body_idx or bb not in body_idx:
                    continue
                tokens.extend([
                    TOK_EDGE_BOND,
                    self._bin_tok(0),
                    self._bin_tok(body_idx[ba]),
                    self._bin_tok(body_idx[bb]),
                    self._bin_tok(0),
                    self._bin_tok(self._quant(float(edge.yield_strain), "fill_ratio", stats)),
                    self._bin_tok(self._quant(math.log10(max(edge.stiffness_npm, 1.0)), "log_stiffness", stats)),
                    self._bin_tok(0),
                ])
                stats["n_edges"] += 1

        tokens.append(TOK_EOS)
        stats["total_tokens"] = len(tokens)
        self.last_encode_stats = stats
        return tokens

    def decode(self, token_ids: list[int], strict: bool = True) -> NuxelWorld:
        """Decode a discrete integer token stream back into a valid NuxelWorld.

        When strict=True (default), enforces closed /B and EOS delimiters, valid bin bounds,
        non-empty bodies with at least one positive nuxel, and valid container/edge references.
        """
        toks = [int(t) for t in token_ids]
        i = 0
        n = len(toks)
        if n < 9 or toks[0] != TOK_BOS:
            raise ValueError("token stream must start with TOK_BOS")
        i += 1
        if toks[i] != TOK_FIELD or i + 7 > n:
            raise ValueError("missing or truncated FIELD block")
        gx = self._dequant(self._tok_bin(toks[i + 1], strict=strict), "gravity", strict=strict)
        gy = self._dequant(self._tok_bin(toks[i + 2], strict=strict), "gravity", strict=strict)
        gz = self._dequant(self._tok_bin(toks[i + 3], strict=strict), "gravity", strict=strict)
        l_ref = 10.0 ** self._dequant(self._tok_bin(toks[i + 4], strict=strict), "log_scale_ref", strict=strict)
        m_ref = 10.0 ** self._dequant(self._tok_bin(toks[i + 5], strict=strict), "log_mass_ref", strict=strict)
        damping = max(0.0, 10.0 ** self._dequant(self._tok_bin(toks[i + 6], strict=strict), "log_damping", strict=strict) - 1e-3)
        field_obj = PhysicsField(scale_ref_m=l_ref, mass_ref_kg=m_ref, gravity_mps2=(gx, gy, gz), env_damping=damping)
        i += 7

        bodies: list[NuxelBody] = []
        interactions: list = []

        while i < n and toks[i] != TOK_EOS:
            if toks[i] == TOK_BODY:
                if i + 4 > n:
                    raise ValueError("truncated BODY header")
                r_raw = self._tok_bin(toks[i + 1], strict=strict)
                if strict and (r_raw < 0 or r_raw >= len(REGIMES)):
                    raise ValueError(f"invalid regime bin {r_raw}")
                r_idx = min(max(r_raw, 0), len(REGIMES) - 1)
                regime = REGIMES[r_idx]
                c_raw = toks[i + 2]
                container_id = None if c_raw == TOK_NONE else f"b{self._tok_bin(c_raw, strict=strict)}"
                fill_val = self._dequant(self._tok_bin(toks[i + 3], strict=strict), "fill_ratio", strict=strict)
                i += 4
                nuxels: list[Nuxel] = []
                while i < n and toks[i] == TOK_NUXEL:
                    if i + 21 > n:
                        raise ValueError("truncated NUXEL 21-token slot")
                    meta_raw = self._tok_bin(toks[i + 1], strict=strict)
                    if strict and (meta_raw < 0 or meta_raw > 31):
                        raise ValueError(f"invalid nuxel meta code {meta_raw}")
                    lv, sg, lq = self._unpack_meta(meta_raw)
                    parent_code = self._tok_bin(toks[i + 2], strict=strict)
                    px = self._dequant(self._tok_bin(toks[i + 3], strict=strict), "pos_hat", strict=strict) * l_ref
                    py = self._dequant(self._tok_bin(toks[i + 4], strict=strict), "pos_hat", strict=strict) * l_ref
                    pz = self._dequant(self._tok_bin(toks[i + 5], strict=strict), "pos_hat", strict=strict) * l_ref
                    qa = self._dequant(self._tok_bin(toks[i + 6], strict=strict), "quat_s3", strict=strict)
                    qb = self._dequant(self._tok_bin(toks[i + 7], strict=strict), "quat_s3", strict=strict)
                    qc = self._dequant(self._tok_bin(toks[i + 8], strict=strict), "quat_s3", strict=strict)
                    quat = self._decode_quat_s3(lq, (qa, qb, qc))
                    sx = (10.0 ** self._dequant(self._tok_bin(toks[i + 9], strict=strict), "log_size_hat", strict=strict)) * l_ref
                    sy = (10.0 ** self._dequant(self._tok_bin(toks[i + 10], strict=strict), "log_size_hat", strict=strict)) * l_ref
                    sz = (10.0 ** self._dequant(self._tok_bin(toks[i + 11], strict=strict), "log_size_hat", strict=strict)) * l_ref
                    e1 = self._dequant(self._tok_bin(toks[i + 12], strict=strict), "eps", strict=strict)
                    e2 = self._dequant(self._tok_bin(toks[i + 13], strict=strict), "eps", strict=strict)
                    mass_bin = self._tok_bin(toks[i + 14], strict=strict)
                    mu_mean = 10.0 ** self._dequant(self._tok_bin(toks[i + 15], strict=strict), "log_friction", strict=strict)
                    k_mean = 10.0 ** self._dequant(self._tok_bin(toks[i + 16], strict=strict), "log_stiffness", strict=strict)
                    y_mean = 10.0 ** self._dequant(self._tok_bin(toks[i + 17], strict=strict), "log_yield", strict=strict)
                    rel_m_bin = self._tok_bin(toks[i + 18], strict=strict)
                    rel_m = self._dequant(rel_m_bin, "rel_std", strict=strict)
                    rel_mu = self._dequant(self._tok_bin(toks[i + 19], strict=strict), "rel_std", strict=strict)
                    rel_k = self._dequant(self._tok_bin(toks[i + 20], strict=strict), "rel_std", strict=strict)
                    if sg < 0:
                        if strict and (mass_bin != 0 or rel_m_bin != 0):
                            raise ValueError(
                                f"negative CSG cavity must have mass_bin=0 and rel_m_bin=0, "
                                f"got mass_bin={mass_bin}, rel_m_bin={rel_m_bin}"
                            )
                        mass_param = GaussianParam(0.0, 0.0)
                    else:
                        m_mean = 10.0 ** self._dequant(mass_bin, "log_mass", strict=strict)
                        mass_param = GaussianParam(m_mean, rel_m * m_mean)
                    belief = MaterialBelief(
                        mass_kg=mass_param,
                        friction=GaussianParam(mu_mean, rel_mu * mu_mean),
                        stiffness_npm=GaussianParam(k_mean, rel_k * k_mean),
                        damping_ratio=GaussianParam(0.6, 0.05),
                        yield_force_n=GaussianParam(y_mean, 0.1 * y_mean),
                    )
                    if parent_code == 0:
                        parent_pid = None
                    elif 1 <= parent_code <= len(nuxels):
                        parent_pid = f"p{parent_code - 1}"
                    else:
                        raise ValueError(f"invalid parent_code {parent_code} for nuxel p{len(nuxels)}")
                    nuxels.append(
                        Nuxel(
                            f"p{len(nuxels)}",
                            [px, py, pz],
                            quat,
                            [sx, sy, sz],
                            [e1, e2],
                            belief=belief,
                            sign=sg,
                            level=lv,
                            parent_pid=parent_pid,
                        )
                    )
                    i += 21
                if i < n and toks[i] == TOK_END_BODY:
                    i += 1
                elif strict:
                    raise ValueError(f"body b{len(bodies)} missing closing TOK_END_BODY (/B)")
                if strict and (len(nuxels) == 0 or not any(p.sign >= 0 for p in nuxels)):
                    raise ValueError(f"body b{len(bodies)} must contain at least one positive nuxel")
                fill_belief = GaussianParam(fill_val, 0.15) if (regime == "fluid" and container_id is not None) else None
                bodies.append(
                    NuxelBody(
                        id=f"b{len(bodies)}",
                        regime=regime,
                        nuxels=nuxels,
                        container_id=container_id,
                        fill_ratio_belief=fill_belief,
                    )
                )
            elif toks[i] == TOK_EDGE_JOINT:
                if i + 8 > n:
                    raise ValueError("truncated JOINT edge")
                j_code = self._tok_bin(toks[i + 1], strict=strict)
                if strict and j_code not in (0, 1):
                    raise ValueError(f"invalid joint type code {j_code}")
                jtype = "prismatic" if j_code == 0 else "revolute"
                ba_idx = self._tok_bin(toks[i + 2], strict=strict)
                bb_idx = self._tok_bin(toks[i + 3], strict=strict)
                ax_raw = self._tok_bin(toks[i + 4], strict=strict)
                if strict and (ax_raw < 0 or ax_raw >= len(AXES)):
                    raise ValueError(f"invalid joint axis code {ax_raw}")
                ax_id = min(max(ax_raw, 0), len(AXES) - 1)
                lim_hi = self._dequant(self._tok_bin(toks[i + 5], strict=strict), "joint_limit", strict=strict)
                sfric = 10.0 ** self._dequant(self._tok_bin(toks[i + 6], strict=strict), "log_joint_param", strict=strict)
                damp = 10.0 ** self._dequant(self._tok_bin(toks[i + 7], strict=strict), "log_joint_param", strict=strict)
                interactions.append(
                    JointEdge(
                        eid=f"e{len(interactions)}",
                        pair=(f"b{ba_idx}.p0", f"b{bb_idx}.p0"),
                        joint_type=jtype,
                        axis=AXES[ax_id].copy(),
                        anchor=np.zeros(3),
                        limits=(0.0, lim_hi),
                        damping_belief=GaussianParam(damp, 0.1 * damp),
                        static_friction_belief=GaussianParam(sfric, 0.1 * sfric),
                    )
                )
                i += 8
            elif toks[i] == TOK_EDGE_BOND:
                if i + 8 > n:
                    raise ValueError("truncated BOND edge")
                ba_idx = self._tok_bin(toks[i + 2], strict=strict)
                bb_idx = self._tok_bin(toks[i + 3], strict=strict)
                ystrain = self._dequant(self._tok_bin(toks[i + 5], strict=strict), "fill_ratio", strict=strict)
                stiff = 10.0 ** self._dequant(self._tok_bin(toks[i + 6], strict=strict), "log_stiffness", strict=strict)
                interactions.append(
                    BondEdge(
                        eid=f"e{len(interactions)}",
                        pair=(f"b{ba_idx}.p0", f"b{bb_idx}.p0"),
                        rest_rel_pos=np.zeros(3),
                        stiffness_npm=stiff,
                        yield_strain=ystrain,
                    )
                )
                i += 8
            else:
                raise ValueError(f"unexpected token {toks[i]} at position {i}")

        if strict:
            if i >= n or toks[i] != TOK_EOS:
                raise ValueError("token stream missing terminating TOK_EOS")
            if i != n - 1:
                raise ValueError(f"trailing tokens after TOK_EOS at position {i + 1}")
            if len(bodies) == 0:
                raise ValueError("world must contain at least one body")

        valid_ids = {b.id for b in bodies}
        for b in bodies:
            if b.container_id is not None and b.container_id not in valid_ids:
                if strict:
                    raise ValueError(f"body {b.id} references unknown container_id {b.container_id}")
                b.container_id = None
        valid_interactions = []
        for e in interactions:
            ba = e.pair[0].split(".", 1)[0]
            bb = e.pair[1].split(".", 1)[0]
            if ba not in valid_ids or bb not in valid_ids or (ba == bb and not isinstance(e, SurfacePatchEdge)):
                if strict:
                    raise ValueError(f"edge {e.eid} has invalid endpoint pair {e.pair}")
                continue
            valid_interactions.append(e)
        world = NuxelWorld(field=field_obj, bodies=bodies, interactions=valid_interactions)
        return world

    def encode_to_str(self, world: NuxelWorld, canonicalize: bool = True) -> str:
        """Compact, BPE-clean, 1-to-1 grammar string representation of the fixed-slot token stream."""
        toks = self.encode(world, canonicalize=canonicalize)
        parts: list[str] = []
        i = 0
        n = len(toks)
        while i < n:
            t = toks[i]
            if t == TOK_BOS:
                parts.append("<W>")
                i += 1
            elif t == TOK_EOS:
                parts.append("</W>")
                i += 1
            elif t == TOK_FIELD:
                vals = [str(self._tok_bin(toks[i + k])) for k in range(1, 7)]
                parts.append("F " + " ".join(vals))
                i += 7
            elif t == TOK_BODY:
                r = REGIMES[min(self._tok_bin(toks[i + 1]), len(REGIMES) - 1)]
                c = "-" if toks[i + 2] == TOK_NONE else str(self._tok_bin(toks[i + 2]))
                fl = str(self._tok_bin(toks[i + 3]))
                parts.append(f"B {r} {c} {fl}")
                i += 4
            elif t == TOK_END_BODY:
                parts.append("/B")
                i += 1
            elif t == TOK_NUXEL:
                vals = [str(self._tok_bin(toks[i + k])) for k in range(1, 21)]
                parts.append("P " + " ".join(vals))
                i += 21
            elif t == TOK_EDGE_JOINT:
                vals = [str(self._tok_bin(toks[i + k])) for k in range(1, 8)]
                parts.append("EJ " + " ".join(vals))
                i += 8
            elif t == TOK_EDGE_BOND:
                vals = [str(self._tok_bin(toks[i + k])) for k in range(1, 8)]
                parts.append("EB " + " ".join(vals))
                i += 8
            else:
                raise ValueError(f"cannot stringify token {t}")
        return "\n".join(parts)

    def decode_from_str(self, text: str, strict: bool = True) -> NuxelWorld:
        """Parse a compact grammar string back to NuxelWorld.

        When strict=True (default), rejects surrounding prose or duplicate <W> blocks;
        pass strict=False to extract the first <W>...</W> block from free-form text.
        """
        s = text.strip()
        start = s.find("<W>")
        end = s.find("</W>", start + 3) if start >= 0 else -1
        if start < 0 or end < 0 or end <= start:
            raise ValueError("missing <W> ... </W> Nuxel world token block")
        if strict:
            if start != 0 or (end + 4) != len(s) or s.count("<W>") != 1 or s.count("</W>") != 1:
                raise ValueError("strict mode rejects extra text or multiple <W>...</W> blocks")
        block = s[start:end + 4]

        def _parse_bin(raw: str) -> int:
            if strict and not _NONNEG_INT_RE.match(raw):
                raise ValueError(f"invalid non-negative integer bin {raw!r}")
            v = int(raw)
            if strict and (v < 0 or v >= self.n_bins):
                raise ValueError(f"bin {v} out of range [0, {self.n_bins - 1}]")
            return self._bin_tok(v)

        toks: list[int] = []
        for raw_line in block.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            cols = line.split()
            head = cols[0]
            if head == "<W>":
                if strict and len(cols) != 1:
                    raise ValueError(f"<W> takes no arguments, got {cols}")
                toks.append(TOK_BOS)
            elif head == "</W>":
                if strict and len(cols) != 1:
                    raise ValueError(f"</W> takes no arguments, got {cols}")
                toks.append(TOK_EOS)
            elif head == "F":
                if len(cols) != 7:
                    raise ValueError(f"F expects 6 bins, got {len(cols) - 1}")
                toks.append(TOK_FIELD)
                toks.extend(_parse_bin(v) for v in cols[1:])
            elif head == "B":
                if len(cols) != 4:
                    raise ValueError(f"B expects 3 fields, got {len(cols) - 1}")
                if cols[1] not in REGIME_TO_ID:
                    raise ValueError(f"unknown regime {cols[1]!r}")
                toks.append(TOK_BODY)
                toks.append(self._bin_tok(REGIME_TO_ID[cols[1]]))
                toks.append(TOK_NONE if cols[2] == "-" else _parse_bin(cols[2]))
                toks.append(_parse_bin(cols[3]))
            elif head == "/B":
                if strict and len(cols) != 1:
                    raise ValueError(f"/B takes no arguments, got {cols}")
                toks.append(TOK_END_BODY)
            elif head == "P":
                if len(cols) != 21:
                    raise ValueError(f"P expects 20 bins, got {len(cols) - 1}")
                toks.append(TOK_NUXEL)
                toks.extend(_parse_bin(v) for v in cols[1:])
            elif head == "EJ":
                if len(cols) != 8:
                    raise ValueError(f"EJ expects 7 bins, got {len(cols) - 1}")
                toks.append(TOK_EDGE_JOINT)
                toks.extend(_parse_bin(v) for v in cols[1:])
            elif head == "EB":
                if len(cols) != 8:
                    raise ValueError(f"EB expects 7 bins, got {len(cols) - 1}")
                toks.append(TOK_EDGE_BOND)
                toks.extend(_parse_bin(v) for v in cols[1:])
            else:
                raise ValueError(f"unknown grammar token {head!r}")
        return self.decode(toks, strict=strict)

    # ------------------------------------------------------------------
    # Nuxel v0.3 Hybrid & Physical-Decimal Codecs
    # ------------------------------------------------------------------

    @staticmethod
    def _encode_quat_s3_dec(
        q: np.ndarray,
        decimals: int = 4,
        nuxel_for_canon_check: Nuxel | None = None,
        canon_mode: str = "closest_identity",
    ) -> tuple[int, tuple[float, float, float]]:
        """Smallest-3 decimal quaternion encoder guaranteeing exact string idempotence E(D(E(q))) == E(q).

        When `nuxel_for_canon_check` is provided (canonical encoding), enforces quantization-aware
        canonical cell invariance so boundary rotations like 45 deg (sin(22.5)=0.38268 -> 0.3826 instead
        of 0.3827) never cross Voronoi boundaries into a 2-cycle upon re-canonicalization.
        """
        qn = canonicalize_quat(q)
        largest, (a, b, c) = NuxelTokenizer._encode_quat_s3(qn)
        if qn[largest] < 0.0:
            qn = -qn
        scale = 10 ** decimals
        base_i = [int(_quant_decimal(x, decimals) * scale) for x in (a, b, c)]
        other_idx = [idx for idx in range(4) if idx != largest]

        q_size_dec = (
            np.array([float(_quant_decimal(v, decimals)) for v in nuxel_for_canon_check.size], dtype=float)
            if nuxel_for_canon_check is not None else None
        )
        q_eps_dec = (
            np.array([float(_quant_decimal(v, 2)) for v in nuxel_for_canon_check.eps], dtype=float)
            if nuxel_for_canon_check is not None else None
        )

        best_dot = -1.0
        best_rem: tuple[float, float, float] | None = None

        def _check_candidate(
            ia: int, ib: int, ic: int, require_canon_cell: bool, larg: int = largest
        ) -> tuple[float, int, tuple[float, float, float]] | None:
            ra, rb, rc = ia / scale, ib / scale, ic / scale
            r2 = ra * ra + rb * rb + rc * rc
            if r2 > 1.0:
                return None
            q_max = math.sqrt(max(0.0, 1.0 - r2))
            cand_other = [idx for idx in range(4) if idx != larg]
            for idx_k, rv in zip(cand_other, (ra, rb, rc)):
                if idx_k < larg:
                    if not (q_max > abs(rv) + 1e-9):
                        return None
                else:
                    if not (q_max >= abs(rv)):
                        return None
            # Verify exact fixed point under decode -> re-encode
            q_cand = NuxelTokenizer._decode_quat_s3_dec(larg, (ra, rb, rc), strict=True)
            l2, rem2 = NuxelTokenizer._encode_quat_s3(q_cand)
            if l2 != larg:
                return None
            re_i = tuple(int(_quant_decimal(x, decimals) * scale) for x in rem2)
            if re_i != (ia, ib, ic):
                return None
            # Quantization-aware canonical cell check (eliminates 45-deg Voronoi boundary 2-cycles & preserves Barr D!)
            if require_canon_cell and nuxel_for_canon_check is not None:
                p_probe = Nuxel(
                    "probe",
                    nuxel_for_canon_check.pos,
                    q_cand,
                    q_size_dec,
                    q_eps_dec,
                    taper=nuxel_for_canon_check.taper,
                    bend=nuxel_for_canon_check.bend,
                )
                p_rec = canonicalize_nuxel(p_probe, mode=canon_mode)
                l3, rem3 = NuxelTokenizer._encode_quat_s3(p_rec.quat)
                if l3 != larg:
                    return None
                re_i3 = tuple(int(_quant_decimal(x, decimals) * scale) for x in rem3)
                if re_i3 != (ia, ib, ic):
                    return None
                if np.max(np.abs(p_rec.size - q_size_dec)) > 1e-9:
                    return None
            dot = abs(float(np.dot(q_cand, qn)))
            return dot, larg, (ra, rb, rc)

        best_larg = largest
        req_cell = nuxel_for_canon_check is not None
        # Exact optimal fast-path ONLY when base_i already matches qn within 1e-10 dot (e.g. axis-aligned/already quantized)
        res0 = _check_candidate(base_i[0], base_i[1], base_i[2], require_canon_cell=req_cell)
        if res0 is not None and res0[0] >= 1.0 - 1e-10:
            return res0[1], res0[2]
        if res0 is not None:
            best_dot, best_larg, best_rem = res0
        # Search immediate 3x3x3 then 5x5x5 grid strictly enforcing canonical-cell fixed point (never silently relax!)
        for rad in (1, 2):
            offs = range(-rad, rad + 1)
            for da in offs:
                for db in offs:
                    for dc in offs:
                        if da == 0 and db == 0 and dc == 0:
                            continue
                        res = _check_candidate(base_i[0] + da, base_i[1] + db, base_i[2] + dc, require_canon_cell=req_cell)
                        if res is not None and res[0] > best_dot:
                            best_dot, best_larg, best_rem = res
            if best_rem is not None:
                break

        # If boundary rounding jumped cells under post-quantization re-canonicalization, seed directly from the
        # canonicalized quantized representative (preserving Barr taper/bend!) so strict 1-round idempotence ALWAYS holds.
        if best_rem is None and nuxel_for_canon_check is not None:
            p_rec0 = canonicalize_nuxel(
                Nuxel(
                    "probe",
                    nuxel_for_canon_check.pos,
                    qn,
                    q_size_dec,
                    q_eps_dec,
                    taper=nuxel_for_canon_check.taper,
                    bend=nuxel_for_canon_check.bend,
                ),
                mode=canon_mode,
            )
            l_alt, rem_alt = NuxelTokenizer._encode_quat_s3(p_rec0.quat)
            alt_i = [int(_quant_decimal(x, decimals) * scale) for x in rem_alt]
            for da in (-1, 0, 1):
                for db in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        res = _check_candidate(alt_i[0] + da, alt_i[1] + db, alt_i[2] + dc, require_canon_cell=True, larg=l_alt)
                        if res is not None and res[0] > best_dot:
                            best_dot, best_larg, best_rem = res

        # Guaranteed fallback: shrink toward 0 in integer steps while still enforcing req_cell when canonicalizing
        if best_rem is None:
            cur = list(base_i)
            for _ in range(16):
                cur = [c - 1 if c > 0 else (c + 1 if c < 0 else 0) for c in cur]
                res = _check_candidate(cur[0], cur[1], cur[2], require_canon_cell=req_cell)
                if res is not None:
                    best_larg, best_rem = res[1], res[2]
                    break
        if best_rem is None:
            raise RuntimeError(f"Failed to find fixed-point decimal quaternion for q={qn.tolist()}")
        return best_larg, best_rem

    @staticmethod
    def _decode_quat_s3_dec(largest: int, rem: tuple[float, float, float], strict: bool = True) -> np.ndarray:
        """Decode smallest-3 decimal quaternion; strict mode rejects illegal out-of-ball norms."""
        a, b, c = float(rem[0]), float(rem[1]), float(rem[2])
        if not (math.isfinite(a) and math.isfinite(b) and math.isfinite(c)):
            raise ValueError(f"non-finite quaternion components: {rem!r}")
        norm_sq = a * a + b * b + c * c
        max_rem_sq = max(a * a, b * b, c * c)
        denom_sq = norm_sq + max_rem_sq
        if strict and (norm_sq > 1.0 + 1e-6 or denom_sq > 1.0 + 2e-4):
            raise ValueError(
                f"illegal smallest-3 quaternion norm: ({a}, {b}, {c}) "
                f"(||r||^2={norm_sq:.6f}, ||r||^2+max^2={denom_sq:.6f})"
            )
        return NuxelTokenizer._decode_quat_s3(largest, (a, b, c))

    @staticmethod
    def _extract_world_block(text: str, strict: bool = True) -> str:
        s = text.strip()
        start = s.find("<W>")
        end = s.find("</W>", start + 3) if start >= 0 else -1
        if start < 0 or end < 0 or end <= start:
            raise ValueError("missing <W> ... </W> Nuxel world token block")
        if strict:
            if start != 0 or (end + 4) != len(s) or s.count("<W>") != 1 or s.count("</W>") != 1:
                raise ValueError("strict mode rejects extra text or multiple <W>...</W> blocks")
        return s[start:end + 4]

    @staticmethod
    def _validate_decoded_world(
        field_obj: PhysicsField,
        bodies: list[NuxelBody],
        interactions: list,
        strict: bool = True,
    ) -> NuxelWorld:
        if strict and len(bodies) == 0:
            raise ValueError("world must contain at least one body")
        valid_ids = {b.id for b in bodies}
        for b in bodies:
            if b.container_id is not None and b.container_id not in valid_ids:
                if strict:
                    raise ValueError(f"body {b.id} references unknown container_id {b.container_id}")
                b.container_id = None
        valid_interactions = []
        for e in interactions:
            ba = e.pair[0].split(".", 1)[0]
            bb = e.pair[1].split(".", 1)[0]
            if ba not in valid_ids or bb not in valid_ids or (ba == bb and not isinstance(e, SurfacePatchEdge)):
                if strict:
                    raise ValueError(f"edge {e.eid} has invalid endpoint pair {e.pair}")
                continue
            valid_interactions.append(e)
        world = NuxelWorld(field=field_obj, bodies=bodies, interactions=valid_interactions)
        return world

    @staticmethod
    def _canonicalize_decimal_quantized(world: NuxelWorld, canon_mode: str = "closest_identity") -> NuxelWorld:
        """Canonicalize, quantize decimal geometry/material slots, and re-canonicalize so symmetry-group
        promotions (e.g. [0.66001, 0.66002, 0.05] -> SO(2)_Z or eps=[0.20, 0.201] -> O_24) and rounded
        tie-breaks resolve deterministically on pass 1 (strict 1-round idempotence E(D(E(W))) == E(W))."""
        w = canonicalize_world(world, rename_bodies=True, rename_nuxels=True, compute_diag=False, mode=canon_mode)
        w.field = PhysicsField(
            scale_ref_m=float(_quant_decimal(w.field.scale_ref_m, 2)),
            mass_ref_kg=float(_quant_decimal(w.field.mass_ref_kg, 2)),
            gravity_mps2=tuple(float(_quant_decimal(v, 2)) for v in w.field.gravity_mps2),
            env_damping=float(_quant_decimal(w.field.env_damping, 2)),
        )
        for b in w.bodies:
            if b.fill_ratio_belief is not None:
                fv = float(_quant_decimal(b.fill_ratio_belief.mean, 2))
                b.fill_ratio_belief = GaussianParam(fv, max(0.05, 0.1 * fv))
            for p in b.nuxels:
                p.pos = np.array([float(_quant_decimal(v, 4)) for v in p.pos], dtype=float)
                p.size = np.array([float(_quant_decimal(v, 4)) for v in p.size], dtype=float)
                p.eps = np.array([float(_quant_decimal(v, 2)) for v in p.eps], dtype=float)
                if p.is_deformed():
                    kx_q, ky_q, bk_q, ba_q = _quantize_barr_safe(
                        (float(p.size[0]), float(p.size[1]), float(p.size[2])), p.taper, p.bend
                    )
                    p.taper = np.array([kx_q, ky_q], dtype=float)
                    p.bend = np.array([bk_q, ba_q], dtype=float)
                mb = p.belief
                if p.sign < 0:
                    m_q, rm_q = 0.0, 0.0
                else:
                    m_q = max(0.01, float(_quant_decimal(mb.mass_kg.mean, 2)))
                    rm_q = float(_quant_decimal(mb.mass_kg.relative_uncertainty(), 2))
                    p.tentative = False
                mu_q = max(0.01, float(_quant_decimal(mb.friction.mean, 2)))
                rmu_q = _conservative_rel_mu(mb.friction.mean, mb.friction.std, mu_q)
                k_q = max(1.0, float(_quant_decimal(mb.stiffness_npm.mean, 0)))
                rk_q = float(_quant_decimal(mb.stiffness_npm.relative_uncertainty(), 2))
                yf_q = max(0.1, float(_quant_decimal(mb.yield_force_n.mean, 1)))
                e_q = float(_quant_decimal(mb.restitution.mean, 2))
                re_q = 0.0 if e_q <= 1e-12 else float(_quant_decimal(mb.restitution.relative_uncertainty(), 2))
                # Conservative ceiling on rel_fy against quantized yf_q (including omitted default 0.10 fixed-point check!)
                m_ext_by_rest = (abs(e_q - 0.1) > 1e-6 or re_q > 1e-6)
                ryf_q = _conservative_rel_fy(
                    mb.yield_force_n.mean, mb.yield_force_n.std, yf_q,
                    default_rel=(0.0 if m_ext_by_rest else 0.10),
                )
                needs_m_ext = (p.sign >= 0) and (m_ext_by_rest or ryf_q > 0.10)
                yf_std = _canon_dmul_float(yf_q, ryf_q) if needs_m_ext else _canon_dmul_float(yf_q, "0.10")
                rest_param = GaussianParam(e_q, _canon_dmul_float(e_q, re_q)) if needs_m_ext else GaussianParam(0.1, 0.0)
                p.belief = MaterialBelief(
                    mass_kg=GaussianParam(m_q, _canon_dmul_float(m_q, rm_q)),
                    friction=GaussianParam(mu_q, _canon_dmul_float(mu_q, rmu_q)),
                    stiffness_npm=GaussianParam(k_q, _canon_dmul_float(k_q, rk_q)),
                    yield_force_n=GaussianParam(yf_q, yf_std),
                    restitution=rest_param,
                )
        for edge in w.interactions:
            if isinstance(edge, JointEdge):
                edge.anchor = np.array([float(_quant_decimal(v, 4)) for v in edge.anchor], dtype=float)
                sf_q = max(0.0, float(_quant_decimal(edge.static_friction_belief.mean, 2)))
                dp_q = max(0.0, float(_quant_decimal(edge.damping_belief.mean, 2)))
                edge.static_friction_belief = GaussianParam(sf_q, _canon_dmul_float(sf_q, "0.1"))
                edge.damping_belief = GaussianParam(dp_q, _canon_dmul_float(dp_q, "0.1"))
            elif isinstance(edge, SurfacePatchEdge):
                edge.pos = np.array([float(_quant_decimal(v, 4)) for v in edge.pos], dtype=float)
                edge.radius_m = max(0.001, float(_quant_decimal(edge.radius_m, 3)))
                mu_sp = max(0.0, float(_quant_decimal(edge.friction_belief.mean, 4)))
                if mu_sp <= 0.0 and float(edge.friction_belief.std) > 0.0:
                    mu_sp = 0.0001
                rmu_sp = _conservative_rel_mu(edge.friction_belief.mean, edge.friction_belief.std, mu_sp, default_rel=0.10)
                sp_rel = rmu_sp if rmu_sp > 0.10 else 0.10
                edge.friction_belief = GaussianParam(mu_sp, _canon_dmul_float(mu_sp, sp_rel))
        w = canonicalize_world(w, rename_bodies=True, rename_nuxels=True, compute_diag=False, mode=canon_mode)
        # Also quantize quaternions and re-canonicalize to fixed point so AABB/support-graph edges
        # computed after quaternion quantization match pass-2 decoding exactly (multi-body 1-round idempotence).
        for _ in range(3):
            changed = False
            for b in w.bodies:
                for p in b.nuxels:
                    lq, rem = NuxelTokenizer._encode_quat_s3_dec(
                        p.quat, decimals=4, nuxel_for_canon_check=p, canon_mode=canon_mode,
                    )
                    q_dec = NuxelTokenizer._decode_quat_s3_dec(lq, rem, strict=True)
                    if not np.allclose(p.quat, q_dec, atol=1e-12):
                        p.quat = q_dec
                        changed = True
            if not changed:
                break
            w_next = canonicalize_world(w, rename_bodies=True, rename_nuxels=True, compute_diag=False, mode=canon_mode)
            order_same = [
                (b.regime, len(b.nuxels), tuple(tuple(np.round(p.pos, 6)) for p in b.nuxels), tuple(tuple(np.round(p.quat, 6)) for p in b.nuxels))
                for b in w.bodies
            ] == [
                (b.regime, len(b.nuxels), tuple(tuple(np.round(p.pos, 6)) for p in b.nuxels), tuple(tuple(np.round(p.quat, 6)) for p in b.nuxels))
                for b in w_next.bodies
            ]
            w = w_next
            if order_same:
                break
        return w

    def encode_decimal_str(
        self,
        world: NuxelWorld,
        canonicalize: bool = True,
        canon_mode: str = "closest_identity",
        anchored_joints: bool = False,
    ) -> str:
        """Mode B (Full-Decimal Canonical): fixed 21-slot SI decimal grammar, string-idempotent.

        When `anchored_joints=True` (Nuxel v1.0 `full_decimal_anchored` codec), JointEdge and BondEdge
        declarations are emitted inline inside their child `B ... /B` block using the parent body's
        canonical 3D root position `(px, py, pz)` instead of global ordinal body indices (`b0..bK`).
        This eliminates unseen ordinal indices and long-range counting, enabling zero-shot extrapolation
        to arbitrary object counts K.
        """
        w = self._canonicalize_decimal_quantized(world, canon_mode=canon_mode) if canonicalize else world
        f = w.field
        parts: list[str] = [
            "<W>",
            "F " + " ".join([
                _fmt_canon_dec(f.gravity_mps2[0], 2),
                _fmt_canon_dec(f.gravity_mps2[1], 2),
                _fmt_canon_dec(f.gravity_mps2[2], 2),
                _fmt_canon_dec(f.scale_ref_m, 2),
                _fmt_canon_dec(f.mass_ref_kg, 2),
                _fmt_canon_dec(f.env_damping, 2),
            ]),
        ]
        body_idx = {b.id: i for i, b in enumerate(w.bodies)}
        body_root_pos = {
            b.id: np.asarray(next((p.pos for p in b.nuxels if p.sign >= 0), b.nuxels[0].pos), dtype=float)
            for b in w.bodies
            if b.nuxels
        }
        inline_joints: dict[str, list[tuple[str, str | None]]] = {}
        inline_bonds: dict[str, list[str]] = {}
        inline_patches: dict[str, list[str]] = {}
        for edge in w.interactions:
            if isinstance(edge, SurfacePatchEdge):
                ba = edge.pair[0].split(".", 1)[0]
                if ba in body_idx:
                    mu_sp_q = max(0.0, float(_quant_decimal(edge.friction_belief.mean, 4)))
                    if mu_sp_q <= 0.0 and float(edge.friction_belief.std) > 0.0:
                        mu_sp_q = 0.0001
                    rmu_sp_q = _conservative_rel_mu(edge.friction_belief.mean, edge.friction_belief.std, mu_sp_q, default_rel=0.10)
                    r_sp_q = max(0.001, float(_quant_decimal(edge.radius_m, 3)))
                    sp_fields = [
                        _fmt_canon_dec(edge.pos[0], 4),
                        _fmt_canon_dec(edge.pos[1], 4),
                        _fmt_canon_dec(edge.pos[2], 4),
                        _fmt_canon_dec(mu_sp_q, 4),
                        _fmt_canon_dec(r_sp_q, 3),
                    ]
                    if rmu_sp_q > 0.10:
                        sp_fields.append(_fmt_canon_dec(rmu_sp_q, 2))
                    inline_patches.setdefault(ba, []).append("SP " + " ".join(sp_fields))
        if anchored_joints:
            # Guard P0-2: reject colliding parent root positions at encode time so spatial anchors are unambiguous!
            for edge in w.interactions:
                if isinstance(edge, (JointEdge, BondEdge)):
                    ba = edge.pair[0].split(".", 1)[0]
                    bb = edge.pair[1].split(".", 1)[0]
                    if ba in body_root_pos and bb in body_idx:
                        p_pos = body_root_pos[ba]
                        for other_id, other_pos in body_root_pos.items():
                            if other_id != ba and other_id != bb:
                                if float(np.linalg.norm(other_pos - p_pos)) <= 1e-3:
                                    raise ValueError(
                                        f"ambiguous spatial anchor for parent {ba!r} (coincides within 1mm with {other_id!r}); "
                                        f"use distinct body root positions or ordinal `full_decimal` codec"
                                    )
            for edge in w.interactions:
                if isinstance(edge, JointEdge):
                    ba = edge.pair[0].split(".", 1)[0]
                    bb = edge.pair[1].split(".", 1)[0]
                    if ba not in body_idx or bb not in body_idx or ba not in body_root_pos:
                        continue
                    j_code = 0 if edge.joint_type == "prismatic" else (2 if edge.joint_type == "locked" else 1)
                    ax_id = self._nearest_axis_id(edge.axis)
                    p_pos = body_root_pos[ba]
                    line = "J " + " ".join([
                        str(j_code),
                        _fmt_canon_dec(p_pos[0], 4),
                        _fmt_canon_dec(p_pos[1], 4),
                        _fmt_canon_dec(p_pos[2], 4),
                        str(ax_id),
                        _fmt_canon_dec(float(edge.limits[1]), 4),
                        _fmt_canon_dec_1or2(edge.static_friction_belief.mean),
                        _fmt_canon_dec_1or2(edge.damping_belief.mean),
                    ])
                    jp_line = None
                    anc_q = [float(_quant_decimal(v, 4)) for v in edge.anchor]
                    if max(abs(v) for v in anc_q) > 1e-6:
                        jp_line = "JP " + " ".join([
                            _fmt_canon_dec(anc_q[0], 4),
                            _fmt_canon_dec(anc_q[1], 4),
                            _fmt_canon_dec(anc_q[2], 4),
                        ])
                    inline_joints.setdefault(bb, []).append((line, jp_line))
                elif isinstance(edge, BondEdge):
                    ba = edge.pair[0].split(".", 1)[0]
                    bb = edge.pair[1].split(".", 1)[0]
                    if ba not in body_idx or bb not in body_idx or ba not in body_root_pos:
                        continue
                    p_pos = body_root_pos[ba]
                    line = "JB " + " ".join([
                        _fmt_canon_dec(p_pos[0], 4),
                        _fmt_canon_dec(p_pos[1], 4),
                        _fmt_canon_dec(p_pos[2], 4),
                        _fmt_canon_dec(float(edge.yield_strain), 2),
                        _fmt_canon_dec(edge.stiffness_npm, 0),
                    ])
                    inline_bonds.setdefault(bb, []).append(line)
        for b in w.bodies:
            c_str = "-" if (b.container_id not in body_idx) else str(body_idx[b.container_id])
            fl_val = b.fill_ratio_belief.mean if b.fill_ratio_belief is not None else 0.0
            parts.append(f"B {b.regime} {c_str} {_fmt_canon_dec(fl_val, 2)}")
            pid_to_idx = {p.pid: idx for idx, p in enumerate(b.nuxels)}
            for p in b.nuxels:
                lq, (qa, qb, qc) = self._encode_quat_s3_dec(
                    p.quat, decimals=4,
                    nuxel_for_canon_check=(p if canonicalize else None),
                    canon_mode=canon_mode,
                )
                meta = self._pack_meta(p.level, p.sign, lq) | (32 if (p.tentative and p.sign < 0) else 0)
                parent_code = 0 if (p.parent_pid is None or p.parent_pid not in pid_to_idx) else (pid_to_idx[p.parent_pid] + 1)
                mb = p.belief
                if p.sign < 0:
                    mass_s = "0"
                    rel_m_s = "0"
                else:
                    m_enc = max(0.01, float(_quant_decimal(mb.mass_kg.mean, 2)))
                    mass_s = _fmt_canon_dec(m_enc, 2)
                    rel_m_s = _fmt_canon_dec(mb.mass_kg.relative_uncertainty(), 2)
                mu_enc = max(0.01, float(_quant_decimal(mb.friction.mean, 2)))
                rmu_enc = _conservative_rel_mu(mb.friction.mean, mb.friction.std, mu_enc)
                k_enc = max(1.0, float(_quant_decimal(mb.stiffness_npm.mean, 0)))
                yf_enc = max(0.1, float(_quant_decimal(mb.yield_force_n.mean, 1)))
                parts.append("P " + " ".join([
                    str(meta),
                    str(parent_code),
                    _fmt_canon_dec(p.pos[0], 4),
                    _fmt_canon_dec(p.pos[1], 4),
                    _fmt_canon_dec(p.pos[2], 4),
                    _fmt_canon_dec(qa, 4),
                    _fmt_canon_dec(qb, 4),
                    _fmt_canon_dec(qc, 4),
                    _fmt_canon_dec(p.size[0], 4),
                    _fmt_canon_dec(p.size[1], 4),
                    _fmt_canon_dec(p.size[2], 4),
                    _fmt_canon_dec(p.eps[0], 2),
                    _fmt_canon_dec(p.eps[1], 2),
                    mass_s,
                    _fmt_canon_dec(mu_enc, 2),
                    _fmt_canon_dec(k_enc, 0),
                    _fmt_canon_dec(yf_enc, 1),
                    rel_m_s,
                    _fmt_canon_dec(rmu_enc, 2),
                    _fmt_canon_dec(mb.stiffness_npm.relative_uncertainty(), 2),
                ]))
                sx_q = float(_quant_decimal(p.size[0], 4))
                sy_q = float(_quant_decimal(p.size[1], 4))
                sz_q = float(_quant_decimal(p.size[2], 4))
                kx_q, ky_q, bk_q, ba_q = _quantize_barr_safe((sx_q, sy_q, sz_q), p.taper, p.bend)
                if abs(kx_q) > 1e-6 or abs(ky_q) > 1e-6 or abs(bk_q) > 1e-6:
                    parts.append("D " + " ".join([
                        _fmt_canon_dec(kx_q, 2),
                        _fmt_canon_dec(ky_q, 2),
                        _fmt_canon_dec(bk_q, 2),
                        _fmt_canon_dec(ba_q, 2),
                    ]))
                if p.sign >= 0:
                    e_m_val = float(_quant_decimal(mb.restitution.mean, 2))
                    e_r_val = 0.0 if e_m_val <= 1e-12 else float(_quant_decimal(mb.restitution.relative_uncertainty(), 2))
                    m_ext_by_rest = (abs(e_m_val - 0.1) > 1e-6 or e_r_val > 1e-6)
                    fy_r_val = _conservative_rel_fy(
                        mb.yield_force_n.mean, mb.yield_force_n.std, yf_enc,
                        default_rel=(0.0 if m_ext_by_rest else 0.10),
                    )
                    if m_ext_by_rest or fy_r_val > 0.10:
                        parts.append("M " + " ".join([
                            _fmt_canon_dec(e_m_val, 2),
                            _fmt_canon_dec(e_r_val, 2),
                            _fmt_canon_dec(fy_r_val, 2),
                        ]))
            for spline in sorted(inline_patches.get(b.id, [])):
                parts.append(spline)
            if anchored_joints:
                for jline, jp_line in sorted(inline_joints.get(b.id, []), key=lambda item: (item[0], item[1] or "")):
                    parts.append(jline)
                    if jp_line is not None:
                        parts.append(jp_line)
                for bline in sorted(inline_bonds.get(b.id, [])):
                    parts.append(bline)
            parts.append("/B")
        if not anchored_joints:
            ej_items: list[tuple[str, str | None]] = []
            eb_items: list[str] = []
            for edge in w.interactions:
                if isinstance(edge, JointEdge):
                    ba = edge.pair[0].split(".", 1)[0]
                    bb = edge.pair[1].split(".", 1)[0]
                    if ba not in body_idx or bb not in body_idx:
                        continue
                    j_code = 0 if edge.joint_type == "prismatic" else (2 if edge.joint_type == "locked" else 1)
                    ax_id = self._nearest_axis_id(edge.axis)
                    ej_line = "EJ " + " ".join([
                        str(j_code),
                        str(body_idx[ba]),
                        str(body_idx[bb]),
                        str(ax_id),
                        _fmt_canon_dec(float(edge.limits[1]), 4),
                        _fmt_canon_dec_1or2(edge.static_friction_belief.mean),
                        _fmt_canon_dec_1or2(edge.damping_belief.mean),
                    ])
                    anc_q = [float(_quant_decimal(v, 4)) for v in edge.anchor]
                    jp_line = None
                    if max(abs(v) for v in anc_q) > 1e-6:
                        jp_line = "JP " + " ".join([
                            _fmt_canon_dec(anc_q[0], 4),
                            _fmt_canon_dec(anc_q[1], 4),
                            _fmt_canon_dec(anc_q[2], 4),
                        ])
                    ej_items.append((ej_line, jp_line))
                elif isinstance(edge, BondEdge):
                    ba = edge.pair[0].split(".", 1)[0]
                    bb = edge.pair[1].split(".", 1)[0]
                    if ba not in body_idx or bb not in body_idx:
                        continue
                    eb_items.append("EB " + " ".join([
                        "0",
                        str(body_idx[ba]),
                        str(body_idx[bb]),
                        "0",
                        _fmt_canon_dec(float(edge.yield_strain), 2),
                        _fmt_canon_dec(edge.stiffness_npm, 0),
                        "0",
                    ]))
            for ej_line, jp_line in sorted(ej_items, key=lambda item: (item[0], item[1] or "")):
                parts.append(ej_line)
                if jp_line is not None:
                    parts.append(jp_line)
            for eb_line in sorted(eb_items):
                parts.append(eb_line)
        parts.append("</W>")
        return "\n".join(parts)

    def decode_decimal_str(
        self,
        text: str,
        strict: bool = True,
        anchor_tol_m: float = 0.05,
    ) -> NuxelWorld:
        """Strictly parse Mode B (`full_decimal` and `full_decimal_anchored`) grammar back to NuxelWorld."""
        block = self._extract_world_block(text, strict=strict)
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if len(lines) < 3 or lines[0] != "<W>" or lines[-1] != "</W>":
            raise ValueError("invalid <W>...</W> framing")

        field_obj: PhysicsField | None = None
        bodies: list[NuxelBody] = []
        interactions: list = []
        pending_anchored_joints: list[list] = []
        pending_anchored_bonds: list[tuple[int, np.ndarray, float, float]] = []
        pending_surface_patches: list[tuple[int, np.ndarray, float, float, float]] = []
        in_body = False
        cur_regime = "rigid"
        cur_container: str | None = None
        cur_fill = 0.0
        cur_nuxels: list[Nuxel] = []
        last_head = ""
        cur_p_has_d = False
        cur_p_has_m = False
        cur_j_has_jp = False

        for idx_ln, line in enumerate(lines[1:-1], start=1):
            cols = line.split()
            head = cols[0]
            if head == "F":
                if field_obj is not None or in_body or idx_ln != 1:
                    raise ValueError("F block must appear exactly once immediately after <W>")
                if len(cols) != 7:
                    raise ValueError(f"F expects 6 decimal values, got {len(cols) - 1}")
                gx = _parse_canon_dec(cols[1], strict=strict, decimals=2)
                gy = _parse_canon_dec(cols[2], strict=strict, decimals=2)
                gz = _parse_canon_dec(cols[3], strict=strict, decimals=2)
                l_ref = _parse_canon_dec(cols[4], strict=strict, decimals=2)
                m_ref = _parse_canon_dec(cols[5], strict=strict, decimals=2)
                damp = _parse_canon_dec(cols[6], strict=strict, decimals=2)
                if l_ref <= 0.0 or m_ref <= 0.0 or damp < 0.0:
                    raise ValueError(f"invalid F physical constants: l_ref={l_ref}, m_ref={m_ref}, damp={damp}")
                field_obj = PhysicsField(scale_ref_m=l_ref, mass_ref_kg=m_ref, gravity_mps2=(gx, gy, gz), env_damping=damp)
            elif head == "B":
                if field_obj is None or in_body:
                    raise ValueError("unexpected B block (missing F or unclosed previous B)")
                if len(cols) != 4:
                    raise ValueError(f"B expects 3 fields, got {len(cols) - 1}")
                if cols[1] not in REGIME_TO_ID:
                    raise ValueError(f"unknown regime {cols[1]!r}")
                cur_regime = cols[1]
                cur_container = None if cols[2] == "-" else f"b{_parse_nonneg_int(cols[2], strict=strict)}"
                cur_fill = _parse_canon_dec(cols[3], strict=strict, decimals=2)
                if strict and not (0.0 <= cur_fill <= 1.0):
                    raise ValueError(f"fill_ratio {cur_fill} outside [0, 1]")
                cur_nuxels = []
                in_body = True
            elif head == "P":
                if not in_body:
                    raise ValueError("P line outside of B ... /B block")
                if len(cols) != 21:
                    raise ValueError(f"P expects 20 fields, got {len(cols) - 1}")
                meta_raw = _parse_nonneg_int(cols[1], strict=strict)
                if meta_raw < 0 or meta_raw > 63:
                    raise ValueError(f"invalid nuxel meta code {meta_raw}")
                is_tentative = bool(meta_raw & 32)
                lv, sg, lq = self._unpack_meta(meta_raw & 31)
                if strict and is_tentative and sg >= 0:
                    raise ValueError(f"tentative provenance bit (32) is only valid on negative cavities, got meta={meta_raw}")
                parent_code = _parse_nonneg_int(cols[2], strict=strict)
                px = _parse_canon_dec(cols[3], strict=strict, decimals=4)
                py = _parse_canon_dec(cols[4], strict=strict, decimals=4)
                pz = _parse_canon_dec(cols[5], strict=strict, decimals=4)
                qa = _parse_canon_dec(cols[6], strict=strict, decimals=4)
                qb = _parse_canon_dec(cols[7], strict=strict, decimals=4)
                qc = _parse_canon_dec(cols[8], strict=strict, decimals=4)
                quat = self._decode_quat_s3_dec(lq, (qa, qb, qc), strict=strict)
                sx = _parse_canon_dec(cols[9], strict=strict, decimals=4)
                sy = _parse_canon_dec(cols[10], strict=strict, decimals=4)
                sz = _parse_canon_dec(cols[11], strict=strict, decimals=4)
                e1 = _parse_canon_dec(cols[12], strict=strict, decimals=2)
                e2 = _parse_canon_dec(cols[13], strict=strict, decimals=2)
                mass = _parse_canon_dec(cols[14], strict=strict, decimals=2)
                mu = _parse_canon_dec(cols[15], strict=strict, decimals=2)
                stiff = _parse_canon_dec(cols[16], strict=strict, decimals=0)
                yf = _parse_canon_dec(cols[17], strict=strict, decimals=1)
                rel_m = _parse_canon_dec(cols[18], strict=strict, decimals=2)
                rel_mu = _parse_canon_dec(cols[19], strict=strict, decimals=2)
                rel_k = _parse_canon_dec(cols[20], strict=strict, decimals=2)
                if sx <= 0.0 or sy <= 0.0 or sz <= 0.0:
                    raise ValueError(f"non-positive nuxel size: ({sx}, {sy}, {sz})")
                if e1 <= 0.0 or e2 <= 0.0 or e1 > 4.0 or e2 > 4.0:
                    raise ValueError(f"invalid superquadric exponents: ({e1}, {e2})")
                if mu <= 0.0 or stiff <= 0.0 or yf <= 0.0 or rel_m < 0.0 or rel_mu < 0.0 or rel_k < 0.0:
                    raise ValueError(f"invalid material params: mu={mu}, k={stiff}, y={yf}")
                if sg < 0:
                    if strict and (mass != 0.0 or rel_m != 0.0):
                        raise ValueError(f"negative CSG cavity must have mass=0 and rel_m=0, got mass={mass}, rel_m={rel_m}")
                    mass_param = GaussianParam(0.0, 0.0)
                else:
                    if mass <= 0.0:
                        raise ValueError(f"positive nuxel must have mass > 0, got {mass}")
                    mass_param = GaussianParam(mass, _canon_dmul_float(mass, rel_m))
                if parent_code == 0:
                    parent_pid = None
                elif 1 <= parent_code <= len(cur_nuxels):
                    parent_pid = f"p{parent_code - 1}"
                else:
                    raise ValueError(f"invalid parent_code {parent_code} for nuxel p{len(cur_nuxels)}")
                belief = MaterialBelief(
                    mass_kg=mass_param,
                    friction=GaussianParam(mu, _canon_dmul_float(mu, rel_mu)),
                    stiffness_npm=GaussianParam(stiff, _canon_dmul_float(stiff, rel_k)),
                    damping_ratio=GaussianParam(0.6, 0.05),
                    yield_force_n=GaussianParam(yf, _canon_dmul_float(yf, "0.1")),
                )
                cur_nuxels.append(
                    Nuxel(
                        f"p{len(cur_nuxels)}",
                        [px, py, pz],
                        quat,
                        [sx, sy, sz],
                        [e1, e2],
                        belief=belief,
                        sign=sg,
                        level=lv,
                        parent_pid=parent_pid,
                        tentative=(is_tentative and sg < 0),
                    )
                )
                cur_p_has_d = False
                cur_p_has_m = False
                cur_j_has_jp = False
            elif head == "D":
                if not in_body or not cur_nuxels:
                    raise ValueError("D line must immediately follow P inside B ... /B block")
                if strict and (cur_p_has_d or last_head != "P"):
                    raise ValueError("D line must appear at most once immediately after P")
                if len(cols) != 5:
                    raise ValueError(f"D expects 4 fields (kx ky bk ba), got {len(cols) - 1}")
                kx = _parse_canon_dec(cols[1], strict=strict, decimals=2)
                ky = _parse_canon_dec(cols[2], strict=strict, decimals=2)
                bk = _parse_canon_dec(cols[3], strict=strict, decimals=2)
                ba_ang = _parse_canon_dec(cols[4], strict=strict, decimals=2)
                cur_nuxels[-1].taper = np.array([kx, ky], dtype=float)
                cur_nuxels[-1].bend = np.array([bk, ba_ang if abs(bk) > 1e-6 else 0.0], dtype=float)
                cur_nuxels[-1]._validate_barr_params()
                cur_p_has_d = True
            elif head == "M":
                if not in_body or not cur_nuxels:
                    raise ValueError("M line must follow P inside B ... /B block")
                if strict and (cur_p_has_m or last_head not in ("P", "D")):
                    raise ValueError("M line must appear at most once immediately after P or D")
                if strict and cur_nuxels[-1].sign < 0:
                    raise ValueError("M line is not allowed on negative CSG cavity P")
                if len(cols) != 4:
                    raise ValueError(f"M expects 3 fields (e rel_e rel_fy), got {len(cols) - 1}")
                e_val = _parse_canon_dec(cols[1], strict=strict, decimals=2)
                rel_e = _parse_canon_dec(cols[2], strict=strict, decimals=2)
                rel_fy = _parse_canon_dec(cols[3], strict=strict, decimals=2)
                if not (0.0 <= e_val <= 1.0) or rel_e < 0.0 or rel_fy < 0.0:
                    raise ValueError(f"invalid M material ext params: {(e_val, rel_e, rel_fy)}")
                if strict and e_val <= 1e-12 and rel_e > 0.0:
                    raise ValueError(f"zero restitution cannot carry non-zero rel_e={rel_e}")
                cur_nuxels[-1].belief.restitution = GaussianParam(e_val, _canon_dmul_float(e_val, rel_e))
                yf_mean = cur_nuxels[-1].belief.yield_force_n.mean
                cur_nuxels[-1].belief.yield_force_n = GaussianParam(yf_mean, _canon_dmul_float(yf_mean, rel_fy))
                cur_p_has_m = True
            elif head == "SP":
                if not in_body:
                    raise ValueError("SP line outside of B ... /B block")
                if len(cols) not in (6, 7):
                    raise ValueError(f"SP expects 5 or 6 fields (px py pz mu r [rel_mu]), got {len(cols) - 1}")
                spx = _parse_canon_dec(cols[1], strict=strict, decimals=4)
                spy = _parse_canon_dec(cols[2], strict=strict, decimals=4)
                spz = _parse_canon_dec(cols[3], strict=strict, decimals=4)
                spmu = _parse_canon_dec(cols[4], strict=strict, decimals=4)
                spr = _parse_canon_dec(cols[5], strict=strict, decimals=3)
                sp_rel = _parse_canon_dec(cols[6], strict=strict, decimals=2) if len(cols) == 7 else 0.10
                if spmu < 0.0 or spr <= 0.0 or sp_rel < 0.0:
                    raise ValueError(f"invalid SP surface patch params: mu={spmu}, r={spr}, rel_mu={sp_rel}")
                if strict and len(cols) == 7 and sp_rel <= 0.10:
                    raise ValueError(f"redundant SP rel_mu={sp_rel} <= 0.10 rejected in strict mode")
                pending_surface_patches.append((len(bodies), np.array([spx, spy, spz], dtype=float), spmu, spr, sp_rel))
            elif head == "J":
                if not in_body:
                    raise ValueError("inline J line outside of B ... /B block")
                if len(cols) != 9:
                    raise ValueError(f"J expects 8 fields, got {len(cols) - 1}")
                j_code = _parse_nonneg_int(cols[1], strict=strict)
                if j_code not in (0, 1, 2):
                    raise ValueError(f"invalid joint type code {j_code}")
                apx = _parse_canon_dec(cols[2], strict=strict, decimals=4)
                apy = _parse_canon_dec(cols[3], strict=strict, decimals=4)
                apz = _parse_canon_dec(cols[4], strict=strict, decimals=4)
                ax_id = _parse_nonneg_int(cols[5], strict=strict)
                if ax_id >= len(AXES):
                    raise ValueError(f"invalid joint axis code {ax_id}")
                lim_hi = _parse_canon_dec(cols[6], strict=strict, decimals=4)
                sfric = _parse_canon_dec_1or2(cols[7], strict=strict)
                damp = _parse_canon_dec_1or2(cols[8], strict=strict)
                if lim_hi < 0.0 or sfric < 0.0 or damp < 0.0:
                    raise ValueError("negative joint parameter rejected")
                pending_anchored_joints.append(
                    [len(bodies), np.array([apx, apy, apz], dtype=float), j_code, ax_id, lim_hi, sfric, damp, np.zeros(3)]
                )
                cur_j_has_jp = False
            elif head == "JP":
                if len(cols) != 4:
                    raise ValueError(f"JP expects 3 fields (px py pz), got {len(cols) - 1}")
                if strict and (cur_j_has_jp or last_head not in ("J", "EJ")):
                    raise ValueError("JP line must appear at most once immediately after J or EJ")
                jpx = _parse_canon_dec(cols[1], strict=strict, decimals=4)
                jpy = _parse_canon_dec(cols[2], strict=strict, decimals=4)
                jpz = _parse_canon_dec(cols[3], strict=strict, decimals=4)
                pivot = np.array([jpx, jpy, jpz], dtype=float)
                if in_body and pending_anchored_joints and pending_anchored_joints[-1][0] == len(bodies):
                    pending_anchored_joints[-1][7] = pivot
                    cur_j_has_jp = True
                elif (not in_body) and interactions and isinstance(interactions[-1], JointEdge):
                    interactions[-1].anchor = pivot
                    cur_j_has_jp = True
                else:
                    raise ValueError("JP line must immediately follow J or EJ")
            elif head == "JB":
                if not in_body:
                    raise ValueError("inline JB line outside of B ... /B block")
                if len(cols) != 6:
                    raise ValueError(f"JB expects 5 fields, got {len(cols) - 1}")
                apx = _parse_canon_dec(cols[1], strict=strict, decimals=4)
                apy = _parse_canon_dec(cols[2], strict=strict, decimals=4)
                apz = _parse_canon_dec(cols[3], strict=strict, decimals=4)
                ystrain = _parse_canon_dec(cols[4], strict=strict, decimals=2)
                stiff = _parse_canon_dec(cols[5], strict=strict, decimals=0)
                if ystrain < 0.0 or stiff <= 0.0:
                    raise ValueError("invalid anchored bond edge parameter")
                pending_anchored_bonds.append(
                    (len(bodies), np.array([apx, apy, apz], dtype=float), ystrain, stiff)
                )
            elif head == "/B":
                if not in_body or (strict and len(cols) != 1):
                    raise ValueError("unexpected or malformed /B delimiter")
                if strict and (len(cur_nuxels) == 0 or not any(p.sign >= 0 for p in cur_nuxels)):
                    raise ValueError(f"body b{len(bodies)} must contain at least one positive nuxel")
                fill_belief = GaussianParam(cur_fill, 0.15) if (cur_regime == "fluid" and cur_container is not None) else None
                bodies.append(
                    NuxelBody(
                        id=f"b{len(bodies)}",
                        regime=cur_regime,
                        nuxels=cur_nuxels,
                        container_id=cur_container,
                        fill_ratio_belief=fill_belief,
                    )
                )
                in_body = False
            elif head == "EJ":
                if field_obj is None or in_body:
                    raise ValueError("EJ line inside unclosed body or before F")
                if len(cols) != 8:
                    raise ValueError(f"EJ expects 7 fields, got {len(cols) - 1}")
                j_code = _parse_nonneg_int(cols[1], strict=strict)
                if j_code not in (0, 1, 2):
                    raise ValueError(f"invalid joint type code {j_code}")
                ba_idx = _parse_nonneg_int(cols[2], strict=strict)
                bb_idx = _parse_nonneg_int(cols[3], strict=strict)
                ax_id = _parse_nonneg_int(cols[4], strict=strict)
                if ax_id >= len(AXES):
                    raise ValueError(f"invalid joint axis code {ax_id}")
                lim_hi = _parse_canon_dec(cols[5], strict=strict, decimals=4)
                sfric = _parse_canon_dec_1or2(cols[6], strict=strict)
                damp = _parse_canon_dec_1or2(cols[7], strict=strict)
                if lim_hi < 0.0 or sfric < 0.0 or damp < 0.0:
                    raise ValueError("negative joint parameter rejected")
                interactions.append(
                    JointEdge(
                        eid=f"e{len(interactions)}",
                        pair=(f"b{ba_idx}.p0", f"b{bb_idx}.p0"),
                        joint_type="prismatic" if j_code == 0 else ("locked" if j_code == 2 else "revolute"),
                        axis=AXES[ax_id].copy(),
                        anchor=np.zeros(3),
                        limits=(0.0, lim_hi),
                        damping_belief=GaussianParam(damp, 0.1 * damp),
                        static_friction_belief=GaussianParam(sfric, 0.1 * sfric),
                    )
                )
                cur_j_has_jp = False
            elif head == "EB":
                if field_obj is None or in_body:
                    raise ValueError("EB line inside unclosed body or before F")
                if len(cols) != 8:
                    raise ValueError(f"EB expects 7 fields, got {len(cols) - 1}")
                ba_idx = _parse_nonneg_int(cols[2], strict=strict)
                bb_idx = _parse_nonneg_int(cols[3], strict=strict)
                ystrain = _parse_canon_dec(cols[5], strict=strict, decimals=2)
                stiff = _parse_canon_dec(cols[6], strict=strict, decimals=0)
                if ystrain < 0.0 or stiff <= 0.0:
                    raise ValueError("invalid bond edge parameter")
                interactions.append(
                    BondEdge(
                        eid=f"e{len(interactions)}",
                        pair=(f"b{ba_idx}.p0", f"b{bb_idx}.p0"),
                        rest_rel_pos=np.zeros(3),
                        stiffness_npm=stiff,
                        yield_strain=ystrain,
                    )
                )
            else:
                raise ValueError(f"unknown grammar token {head!r}")
            last_head = head

        if field_obj is None:
            raise ValueError("missing F block")
        if in_body:
            raise ValueError("unclosed B block (missing /B)")
        if pending_anchored_joints or pending_anchored_bonds:
            body_roots = [
                np.asarray(next((p.pos for p in b.nuxels if p.sign >= 0), b.nuxels[0].pos), dtype=float)
                for b in bodies
            ]

            def _resolve_parent_anchor(child_idx: int, anchor_xyz: np.ndarray) -> int | None:
                cands = sorted(
                    (float(np.linalg.norm(body_roots[idx] - anchor_xyz)), idx)
                    for idx in range(len(bodies))
                    if idx != child_idx
                )
                if not cands or cands[0][0] > float(anchor_tol_m):
                    if strict:
                        best_d = cands[0][0] if cands else float("inf")
                        raise ValueError(
                            f"anchored edge on b{child_idx} cannot resolve parent near "
                            f"{anchor_xyz.tolist()} (nearest={best_d:.4f}m > tol={anchor_tol_m}m)"
                        )
                    return None
                # Always reject ambiguous parent anchors even when strict=False (never silently attach to wrong parent!)
                if len(cands) >= 2 and (cands[1][0] - cands[0][0]) <= 1e-3:
                    raise ValueError(
                        f"ambiguous anchored parent on b{child_idx} near {anchor_xyz.tolist()}: "
                        f"b{cands[0][1]} ({cands[0][0]:.4f}m) vs b{cands[1][1]} ({cands[1][0]:.4f}m)"
                    )
                return cands[0][1]

            for child_idx, anchor_xyz, j_code, ax_id, lim_hi, sfric, damp, pivot_xyz in pending_anchored_joints:
                p_idx = _resolve_parent_anchor(child_idx, anchor_xyz)
                if p_idx is None:
                    continue
                interactions.append(
                    JointEdge(
                        eid=f"e{len(interactions)}",
                        pair=(f"b{p_idx}.p0", f"b{child_idx}.p0"),
                        joint_type="prismatic" if j_code == 0 else ("locked" if j_code == 2 else "revolute"),
                        axis=AXES[ax_id].copy(),
                        anchor=pivot_xyz,
                        limits=(0.0, lim_hi),
                        damping_belief=GaussianParam(damp, 0.1 * damp),
                        static_friction_belief=GaussianParam(sfric, 0.1 * sfric),
                    )
                )
            for child_idx, anchor_xyz, ystrain, stiff in pending_anchored_bonds:
                p_idx = _resolve_parent_anchor(child_idx, anchor_xyz)
                if p_idx is None:
                    continue
                interactions.append(
                    BondEdge(
                        eid=f"e{len(interactions)}",
                        pair=(f"b{p_idx}.p0", f"b{child_idx}.p0"),
                        rest_rel_pos=np.zeros(3),
                        stiffness_npm=stiff,
                        yield_strain=ystrain,
                    )
                )
        for host_idx, sp_pos, sp_mu, sp_r, sp_rel in pending_surface_patches:
            interactions.append(
                SurfacePatchEdge(
                    eid=f"e{len(interactions)}",
                    pair=(f"b{host_idx}.p0", f"b{host_idx}.p0"),
                    pos=sp_pos,
                    radius_m=sp_r,
                    friction_belief=GaussianParam(sp_mu, _canon_dmul_float(sp_mu, sp_rel)),
                )
            )
        return self._validate_decoded_world(field_obj, bodies, interactions, strict=strict)

    def encode_material_decimal_str(self, world: NuxelWorld, canonicalize: bool = True) -> str:
        """Mode C (Material-Decimal Hybrid): discrete bins for Field/Geom/Pose/Joints, SI decimals ONLY for 4 materials."""
        w = canonicalize_world(world, rename_bodies=True, rename_nuxels=True, compute_diag=False) if canonicalize else world
        stats = {"clipped_count": 0, "n_bodies": len(w.bodies), "n_nuxels": w.primitive_count(), "n_edges": 0}
        f = w.field
        l_ref = max(float(f.scale_ref_m), 1e-4)
        parts: list[str] = [
            "<W>",
            "F " + " ".join([
                str(self._quant(f.gravity_mps2[0], "gravity", stats)),
                str(self._quant(f.gravity_mps2[1], "gravity", stats)),
                str(self._quant(f.gravity_mps2[2], "gravity", stats)),
                str(self._quant(math.log10(l_ref), "log_scale_ref", stats)),
                str(self._quant(math.log10(max(float(f.mass_ref_kg), 1e-4)), "log_mass_ref", stats)),
                str(self._quant(math.log10(max(float(f.env_damping), 0.0) + 1e-3), "log_damping", stats)),
            ]),
        ]
        body_idx = {b.id: i for i, b in enumerate(w.bodies)}
        for b in w.bodies:
            c_str = "-" if (b.container_id not in body_idx) else str(body_idx[b.container_id])
            fill_b = self._quant(b.fill_ratio_belief.mean, "fill_ratio", stats) if b.fill_ratio_belief is not None else 0
            parts.append(f"B {b.regime} {c_str} {fill_b}")
            pid_to_idx = {p.pid: idx for idx, p in enumerate(b.nuxels)}
            for p in b.nuxels:
                lq, (qa, qb, qc) = self._encode_quat_s3(p.quat)
                meta = self._pack_meta(p.level, p.sign, lq)
                parent_code = 0 if (p.parent_pid is None or p.parent_pid not in pid_to_idx) else (pid_to_idx[p.parent_pid] + 1)
                pos_hat = p.pos / l_ref
                size_hat = np.maximum(p.size / l_ref, 1e-4)
                mb = p.belief
                if p.sign < 0:
                    mass_s = "0"
                    rel_m_bin = 0
                else:
                    mass_s = _fmt_canon_dec(mb.mass_kg.mean, 2)
                    rel_m_bin = self._quant(mb.mass_kg.relative_uncertainty(), "rel_std", stats)
                parts.append("P " + " ".join([
                    str(meta),
                    str(parent_code),
                    str(self._quant(pos_hat[0], "pos_hat", stats)),
                    str(self._quant(pos_hat[1], "pos_hat", stats)),
                    str(self._quant(pos_hat[2], "pos_hat", stats)),
                    str(self._quant(qa, "quat_s3", stats)),
                    str(self._quant(qb, "quat_s3", stats)),
                    str(self._quant(qc, "quat_s3", stats)),
                    str(self._quant(math.log10(size_hat[0]), "log_size_hat", stats)),
                    str(self._quant(math.log10(size_hat[1]), "log_size_hat", stats)),
                    str(self._quant(math.log10(size_hat[2]), "log_size_hat", stats)),
                    str(self._quant(p.eps[0], "eps", stats)),
                    str(self._quant(p.eps[1], "eps", stats)),
                    mass_s,
                    _fmt_canon_dec(mb.friction.mean, 2),
                    _fmt_canon_dec(mb.stiffness_npm.mean, 0),
                    _fmt_canon_dec(mb.yield_force_n.mean, 1),
                    str(rel_m_bin),
                    str(self._quant(mb.friction.relative_uncertainty(), "rel_std", stats)),
                    str(self._quant(mb.stiffness_npm.relative_uncertainty(), "rel_std", stats)),
                ]))
            parts.append("/B")
        for edge in w.interactions:
            if isinstance(edge, JointEdge):
                if edge.joint_type == "locked":
                    raise ValueError(
                        "legacy codec does not support joint_type='locked'; "
                        "use 'full_decimal' or 'full_decimal_anchored'"
                    )
                ba = edge.pair[0].split(".", 1)[0]
                bb = edge.pair[1].split(".", 1)[0]
                if ba not in body_idx or bb not in body_idx:
                    continue
                j_code = 0 if edge.joint_type == "prismatic" else 1
                ax_id = self._nearest_axis_id(edge.axis)
                parts.append("EJ " + " ".join([
                    str(j_code),
                    str(body_idx[ba]),
                    str(body_idx[bb]),
                    str(ax_id),
                    str(self._quant(float(edge.limits[1]), "joint_limit", stats)),
                    str(self._quant(math.log10(max(edge.static_friction_belief.mean, 1e-2)), "log_joint_param", stats)),
                    str(self._quant(math.log10(max(edge.damping_belief.mean, 1e-2)), "log_joint_param", stats)),
                ]))
                stats["n_edges"] += 1
            elif isinstance(edge, BondEdge):
                ba = edge.pair[0].split(".", 1)[0]
                bb = edge.pair[1].split(".", 1)[0]
                if ba not in body_idx or bb not in body_idx:
                    continue
                parts.append("EB " + " ".join([
                    "0",
                    str(body_idx[ba]),
                    str(body_idx[bb]),
                    "0",
                    str(self._quant(float(edge.yield_strain), "fill_ratio", stats)),
                    str(self._quant(math.log10(max(edge.stiffness_npm, 1.0)), "log_stiffness", stats)),
                    "0",
                ]))
                stats["n_edges"] += 1
        parts.append("</W>")
        self.last_encode_stats = stats
        return "\n".join(parts)

    def decode_material_decimal_str(self, text: str, strict: bool = True) -> NuxelWorld:
        """Strictly parse Mode C (Material-Decimal Hybrid) grammar back to NuxelWorld."""
        block = self._extract_world_block(text, strict=strict)
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if len(lines) < 3 or lines[0] != "<W>" or lines[-1] != "</W>":
            raise ValueError("invalid <W>...</W> framing")

        def _bin(raw: str) -> int:
            v = _parse_nonneg_int(raw, strict=strict)
            if strict and v >= self.n_bins:
                raise ValueError(f"bin {v} out of range [0, {self.n_bins - 1}]")
            return min(max(v, 0), self.n_bins - 1)

        field_obj: PhysicsField | None = None
        l_ref = 0.1
        bodies: list[NuxelBody] = []
        interactions: list = []
        in_body = False
        cur_regime = "rigid"
        cur_container: str | None = None
        cur_fill = 0.0
        cur_nuxels: list[Nuxel] = []

        for idx_ln, line in enumerate(lines[1:-1], start=1):
            cols = line.split()
            head = cols[0]
            if head == "F":
                if field_obj is not None or in_body or idx_ln != 1:
                    raise ValueError("F block must appear exactly once immediately after <W>")
                if len(cols) != 7:
                    raise ValueError(f"F expects 6 bins, got {len(cols) - 1}")
                gx = self._dequant(_bin(cols[1]), "gravity", strict=strict)
                gy = self._dequant(_bin(cols[2]), "gravity", strict=strict)
                gz = self._dequant(_bin(cols[3]), "gravity", strict=strict)
                l_ref = 10.0 ** self._dequant(_bin(cols[4]), "log_scale_ref", strict=strict)
                m_ref = 10.0 ** self._dequant(_bin(cols[5]), "log_mass_ref", strict=strict)
                damp = max(0.0, 10.0 ** self._dequant(_bin(cols[6]), "log_damping", strict=strict) - 1e-3)
                field_obj = PhysicsField(scale_ref_m=l_ref, mass_ref_kg=m_ref, gravity_mps2=(gx, gy, gz), env_damping=damp)
            elif head == "B":
                if field_obj is None or in_body:
                    raise ValueError("unexpected B block")
                if len(cols) != 4:
                    raise ValueError(f"B expects 3 fields, got {len(cols) - 1}")
                if cols[1] not in REGIME_TO_ID:
                    raise ValueError(f"unknown regime {cols[1]!r}")
                cur_regime = cols[1]
                cur_container = None if cols[2] == "-" else f"b{_bin(cols[2])}"
                cur_fill = self._dequant(_bin(cols[3]), "fill_ratio", strict=strict)
                cur_nuxels = []
                in_body = True
            elif head == "P":
                if not in_body:
                    raise ValueError("P line outside B ... /B")
                if len(cols) != 21:
                    raise ValueError(f"P expects 20 fields, got {len(cols) - 1}")
                meta_raw = _bin(cols[1])
                if strict and meta_raw > 31:
                    raise ValueError(f"invalid nuxel meta code {meta_raw}")
                lv, sg, lq = self._unpack_meta(meta_raw)
                parent_code = _bin(cols[2])
                px = self._dequant(_bin(cols[3]), "pos_hat", strict=strict) * l_ref
                py = self._dequant(_bin(cols[4]), "pos_hat", strict=strict) * l_ref
                pz = self._dequant(_bin(cols[5]), "pos_hat", strict=strict) * l_ref
                qa = self._dequant(_bin(cols[6]), "quat_s3", strict=strict)
                qb = self._dequant(_bin(cols[7]), "quat_s3", strict=strict)
                qc = self._dequant(_bin(cols[8]), "quat_s3", strict=strict)
                quat = self._decode_quat_s3(lq, (qa, qb, qc))
                sx = (10.0 ** self._dequant(_bin(cols[9]), "log_size_hat", strict=strict)) * l_ref
                sy = (10.0 ** self._dequant(_bin(cols[10]), "log_size_hat", strict=strict)) * l_ref
                sz = (10.0 ** self._dequant(_bin(cols[11]), "log_size_hat", strict=strict)) * l_ref
                e1 = self._dequant(_bin(cols[12]), "eps", strict=strict)
                e2 = self._dequant(_bin(cols[13]), "eps", strict=strict)
                mass = _parse_canon_dec(cols[14], strict=strict, decimals=2)
                mu = _parse_canon_dec(cols[15], strict=strict, decimals=2)
                stiff = _parse_canon_dec(cols[16], strict=strict, decimals=0)
                yf = _parse_canon_dec(cols[17], strict=strict, decimals=1)
                rel_m_b = _bin(cols[18])
                rel_m = self._dequant(rel_m_b, "rel_std", strict=strict)
                rel_mu = self._dequant(_bin(cols[19]), "rel_std", strict=strict)
                rel_k = self._dequant(_bin(cols[20]), "rel_std", strict=strict)
                if mu <= 0.0 or stiff <= 0.0 or yf <= 0.0:
                    raise ValueError(f"non-positive material params: mu={mu}, k={stiff}, y={yf}")
                if sg < 0:
                    if strict and (mass != 0.0 or rel_m_b != 0):
                        raise ValueError(f"negative CSG cavity must have mass=0 and rel_m_bin=0, got mass={mass}, rel_m_bin={rel_m_b}")
                    mass_param = GaussianParam(0.0, 0.0)
                else:
                    if mass <= 0.0:
                        raise ValueError(f"positive nuxel must have mass > 0, got {mass}")
                    mass_param = GaussianParam(mass, rel_m * mass)
                if parent_code == 0:
                    parent_pid = None
                elif 1 <= parent_code <= len(cur_nuxels):
                    parent_pid = f"p{parent_code - 1}"
                else:
                    raise ValueError(f"invalid parent_code {parent_code} for nuxel p{len(cur_nuxels)}")
                belief = MaterialBelief(
                    mass_kg=mass_param,
                    friction=GaussianParam(mu, rel_mu * mu),
                    stiffness_npm=GaussianParam(stiff, rel_k * stiff),
                    damping_ratio=GaussianParam(0.6, 0.05),
                    yield_force_n=GaussianParam(yf, 0.1 * yf),
                )
                cur_nuxels.append(
                    Nuxel(
                        f"p{len(cur_nuxels)}",
                        [px, py, pz],
                        quat,
                        [sx, sy, sz],
                        [e1, e2],
                        belief=belief,
                        sign=sg,
                        level=lv,
                        parent_pid=parent_pid,
                    )
                )
            elif head == "/B":
                if not in_body or (strict and len(cols) != 1):
                    raise ValueError("unexpected or malformed /B delimiter")
                if strict and (len(cur_nuxels) == 0 or not any(p.sign >= 0 for p in cur_nuxels)):
                    raise ValueError(f"body b{len(bodies)} must contain at least one positive nuxel")
                fill_belief = GaussianParam(cur_fill, 0.15) if (cur_regime == "fluid" and cur_container is not None) else None
                bodies.append(
                    NuxelBody(
                        id=f"b{len(bodies)}",
                        regime=cur_regime,
                        nuxels=cur_nuxels,
                        container_id=cur_container,
                        fill_ratio_belief=fill_belief,
                    )
                )
                in_body = False
            elif head == "EJ":
                if field_obj is None or in_body:
                    raise ValueError("EJ line inside unclosed body or before F")
                if len(cols) != 8:
                    raise ValueError(f"EJ expects 7 bins, got {len(cols) - 1}")
                j_code = _bin(cols[1])
                if strict and j_code not in (0, 1):
                    raise ValueError(f"invalid joint type code {j_code}")
                ba_idx = _bin(cols[2])
                bb_idx = _bin(cols[3])
                ax_raw = _bin(cols[4])
                if strict and ax_raw >= len(AXES):
                    raise ValueError(f"invalid joint axis code {ax_raw}")
                ax_id = min(ax_raw, len(AXES) - 1)
                lim_hi = self._dequant(_bin(cols[5]), "joint_limit", strict=strict)
                sfric = 10.0 ** self._dequant(_bin(cols[6]), "log_joint_param", strict=strict)
                damp = 10.0 ** self._dequant(_bin(cols[7]), "log_joint_param", strict=strict)
                interactions.append(
                    JointEdge(
                        eid=f"e{len(interactions)}",
                        pair=(f"b{ba_idx}.p0", f"b{bb_idx}.p0"),
                        joint_type="prismatic" if j_code == 0 else "revolute",
                        axis=AXES[ax_id].copy(),
                        anchor=np.zeros(3),
                        limits=(0.0, lim_hi),
                        damping_belief=GaussianParam(damp, 0.1 * damp),
                        static_friction_belief=GaussianParam(sfric, 0.1 * sfric),
                    )
                )
            elif head == "EB":
                if field_obj is None or in_body:
                    raise ValueError("EB line inside unclosed body or before F")
                if len(cols) != 8:
                    raise ValueError(f"EB expects 7 bins, got {len(cols) - 1}")
                ba_idx = _bin(cols[2])
                bb_idx = _bin(cols[3])
                ystrain = self._dequant(_bin(cols[5]), "fill_ratio", strict=strict)
                stiff = 10.0 ** self._dequant(_bin(cols[6]), "log_stiffness", strict=strict)
                interactions.append(
                    BondEdge(
                        eid=f"e{len(interactions)}",
                        pair=(f"b{ba_idx}.p0", f"b{bb_idx}.p0"),
                        rest_rel_pos=np.zeros(3),
                        stiffness_npm=stiff,
                        yield_strain=ystrain,
                    )
                )
            else:
                raise ValueError(f"unknown grammar token {head!r}")

        if field_obj is None:
            raise ValueError("missing F block")
        if in_body:
            raise ValueError("unclosed B block")
        return self._validate_decoded_world(field_obj, bodies, interactions, strict=strict)

    def encode_compact_json(self, world: NuxelWorld, canonicalize: bool = True, canon_mode: str = "closest_identity") -> str:
        """Mode D (Compact Canonical JSON): equal-info JSON baseline with identical fields & decimal precisions."""
        w = self._canonicalize_decimal_quantized(world, canon_mode=canon_mode) if canonicalize else world
        f = w.field
        body_idx = {b.id: i for i, b in enumerate(w.bodies)}
        bodies_payload = []
        for b in w.bodies:
            pid_to_idx = {p.pid: idx for idx, p in enumerate(b.nuxels)}
            p_rows = []
            for p in b.nuxels:
                lq, (qa, qb, qc) = self._encode_quat_s3_dec(
                    p.quat, decimals=4,
                    nuxel_for_canon_check=(p if canonicalize else None),
                    canon_mode=canon_mode,
                )
                meta = self._pack_meta(p.level, p.sign, lq)
                parent_code = 0 if (p.parent_pid is None or p.parent_pid not in pid_to_idx) else (pid_to_idx[p.parent_pid] + 1)
                mb = p.belief
                if p.sign < 0:
                    mass_v: int | float = 0
                    rel_m_v: int | float = 0
                else:
                    mass_v = _json_canon_num(mb.mass_kg.mean, 2)
                    rel_m_v = _json_canon_num(mb.mass_kg.relative_uncertainty(), 2)
                p_rows.append([
                    int(meta),
                    int(parent_code),
                    _json_canon_num(p.pos[0], 4),
                    _json_canon_num(p.pos[1], 4),
                    _json_canon_num(p.pos[2], 4),
                    _json_canon_num(qa, 4),
                    _json_canon_num(qb, 4),
                    _json_canon_num(qc, 4),
                    _json_canon_num(p.size[0], 4),
                    _json_canon_num(p.size[1], 4),
                    _json_canon_num(p.size[2], 4),
                    _json_canon_num(p.eps[0], 2),
                    _json_canon_num(p.eps[1], 2),
                    mass_v,
                    _json_canon_num(mb.friction.mean, 2),
                    _json_canon_num(mb.stiffness_npm.mean, 0),
                    _json_canon_num(mb.yield_force_n.mean, 1),
                    rel_m_v,
                    _json_canon_num(mb.friction.relative_uncertainty(), 2),
                    _json_canon_num(mb.stiffness_npm.relative_uncertainty(), 2),
                ])
            bodies_payload.append({
                "r": b.regime,
                "c": None if (b.container_id not in body_idx) else int(body_idx[b.container_id]),
                "fl": _json_canon_num(b.fill_ratio_belief.mean if b.fill_ratio_belief is not None else 0.0, 2),
                "p": p_rows,
            })
        edges_payload = []
        for edge in w.interactions:
            if isinstance(edge, JointEdge):
                if edge.joint_type == "locked":
                    raise ValueError(
                        "legacy codec does not support joint_type='locked'; "
                        "use 'full_decimal' or 'full_decimal_anchored'"
                    )
                ba = edge.pair[0].split(".", 1)[0]
                bb = edge.pair[1].split(".", 1)[0]
                if ba not in body_idx or bb not in body_idx:
                    continue
                edges_payload.append([
                    "J",
                    0 if edge.joint_type == "prismatic" else 1,
                    int(body_idx[ba]),
                    int(body_idx[bb]),
                    int(self._nearest_axis_id(edge.axis)),
                    _json_canon_num(float(edge.limits[1]), 4),
                    _json_canon_num(edge.static_friction_belief.mean, 1),
                    _json_canon_num(edge.damping_belief.mean, 1),
                ])
            elif isinstance(edge, BondEdge):
                ba = edge.pair[0].split(".", 1)[0]
                bb = edge.pair[1].split(".", 1)[0]
                if ba not in body_idx or bb not in body_idx:
                    continue
                edges_payload.append([
                    "B",
                    0,
                    int(body_idx[ba]),
                    int(body_idx[bb]),
                    0,
                    _json_canon_num(float(edge.yield_strain), 2),
                    _json_canon_num(edge.stiffness_npm, 0),
                    0,
                ])
        payload = {
            "f": [
                _json_canon_num(f.gravity_mps2[0], 2),
                _json_canon_num(f.gravity_mps2[1], 2),
                _json_canon_num(f.gravity_mps2[2], 2),
                _json_canon_num(f.scale_ref_m, 2),
                _json_canon_num(f.mass_ref_kg, 2),
                _json_canon_num(f.env_damping, 2),
            ],
            "b": bodies_payload,
            "e": edges_payload,
        }
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)

    def decode_compact_json(self, text: str, strict: bool = True) -> NuxelWorld:
        """Strictly parse Mode D (Compact Canonical JSON) back to NuxelWorld."""
        s = text.strip()
        if strict:
            if not (s.startswith("{") and s.endswith("}")):
                raise ValueError("strict compact_json requires a bare JSON object with no surrounding prose")
            raw_json = s
        else:
            start = s.find("{")
            end = s.rfind("}")
            if start < 0 or end <= start:
                raise ValueError("missing JSON object")
            raw_json = s[start:end + 1]

        def _reject_const(c: str):
            raise ValueError(f"illegal JSON constant {c!r}")

        def _strict_pairs(pairs: list[tuple[str, object]]) -> dict:
            out: dict = {}
            for k, v in pairs:
                if k in out:
                    raise ValueError(f"duplicate JSON key {k!r}")
                out[k] = v
            return out

        def _strict_int(raw: str) -> int:
            if raw.startswith("-0"):
                raise ValueError(f"negative integer zero rejected in strict JSON: {raw!r}")
            return int(raw)

        def _strict_float(raw: str) -> float:
            if "e" in raw or "E" in raw:
                raise ValueError(f"scientific notation rejected in strict JSON: {raw!r}")
            v = float(raw)
            if raw.startswith("-") and v == 0.0:
                raise ValueError(f"negative float zero rejected in strict JSON: {raw!r}")
            return v

        if strict:
            data = json.loads(
                raw_json,
                parse_constant=_reject_const,
                parse_int=_strict_int,
                parse_float=_strict_float,
                object_pairs_hook=_strict_pairs,
            )
        else:
            data = json.loads(raw_json, parse_constant=_reject_const)
        if not isinstance(data, dict):
            raise ValueError("top-level JSON must be an object")
        if strict and set(data.keys()) != {"f", "b", "e"}:
            raise ValueError(f"expected exact keys {{'f','b','e'}}, got {set(data.keys())}")
        f_arr = data.get("f")
        b_arr = data.get("b")
        e_arr = data.get("e", [])
        if not isinstance(f_arr, list) or len(f_arr) != 6:
            raise ValueError("field 'f' must be a 6-element list")
        if not isinstance(b_arr, list) or not isinstance(e_arr, list):
            raise ValueError("fields 'b' and 'e' must be lists")

        gx = _parse_json_num(f_arr[0], strict=strict)
        gy = _parse_json_num(f_arr[1], strict=strict)
        gz = _parse_json_num(f_arr[2], strict=strict)
        l_ref = _parse_json_num(f_arr[3], strict=strict)
        m_ref = _parse_json_num(f_arr[4], strict=strict)
        damp = _parse_json_num(f_arr[5], strict=strict)
        if l_ref <= 0.0 or m_ref <= 0.0 or damp < 0.0:
            raise ValueError("invalid JSON field physical constants")
        field_obj = PhysicsField(scale_ref_m=l_ref, mass_ref_kg=m_ref, gravity_mps2=(gx, gy, gz), env_damping=damp)

        bodies: list[NuxelBody] = []
        for b_item in b_arr:
            if not isinstance(b_item, dict):
                raise ValueError("body entry must be an object")
            if strict and set(b_item.keys()) != {"r", "c", "fl", "p"}:
                raise ValueError(f"expected body keys {{'r','c','fl','p'}}, got {set(b_item.keys())}")
            regime = b_item.get("r")
            if regime not in REGIME_TO_ID:
                raise ValueError(f"unknown regime {regime!r}")
            c_raw = b_item.get("c")
            container_id = None if c_raw is None else f"b{_parse_json_int(c_raw, strict=strict)}"
            fill_val = _parse_json_num(b_item.get("fl"), strict=strict)
            if strict and not (0.0 <= fill_val <= 1.0):
                raise ValueError(f"fill_ratio {fill_val} outside [0, 1]")
            p_list = b_item.get("p")
            if not isinstance(p_list, list):
                raise ValueError("body 'p' must be a list")
            nuxels: list[Nuxel] = []
            for row in p_list:
                if not isinstance(row, list) or len(row) != 20:
                    raise ValueError(f"nuxel row must have 20 values, got {len(row) if isinstance(row, list) else type(row).__name__}")
                meta_raw = _parse_json_int(row[0], strict=strict)
                if meta_raw < 0 or meta_raw > 31:
                    raise ValueError(f"invalid nuxel meta code {meta_raw}")
                lv, sg, lq = self._unpack_meta(meta_raw)
                parent_code = _parse_json_int(row[1], strict=strict)
                px = _parse_json_num(row[2], strict=strict)
                py = _parse_json_num(row[3], strict=strict)
                pz = _parse_json_num(row[4], strict=strict)
                qa = _parse_json_num(row[5], strict=strict)
                qb = _parse_json_num(row[6], strict=strict)
                qc = _parse_json_num(row[7], strict=strict)
                quat = self._decode_quat_s3_dec(lq, (qa, qb, qc), strict=strict)
                sx = _parse_json_num(row[8], strict=strict)
                sy = _parse_json_num(row[9], strict=strict)
                sz = _parse_json_num(row[10], strict=strict)
                e1 = _parse_json_num(row[11], strict=strict)
                e2 = _parse_json_num(row[12], strict=strict)
                mass = _parse_json_num(row[13], strict=strict)
                mu = _parse_json_num(row[14], strict=strict)
                stiff = _parse_json_num(row[15], strict=strict)
                yf = _parse_json_num(row[16], strict=strict)
                rel_m = _parse_json_num(row[17], strict=strict)
                rel_mu = _parse_json_num(row[18], strict=strict)
                rel_k = _parse_json_num(row[19], strict=strict)
                if sx <= 0.0 or sy <= 0.0 or sz <= 0.0 or e1 <= 0.0 or e2 <= 0.0 or e1 > 4.0 or e2 > 4.0:
                    raise ValueError("invalid JSON geometry parameters")
                if mu <= 0.0 or stiff <= 0.0 or yf <= 0.0 or rel_m < 0.0 or rel_mu < 0.0 or rel_k < 0.0:
                    raise ValueError("invalid JSON material parameters")
                if sg < 0:
                    if strict and (mass != 0.0 or rel_m != 0.0):
                        raise ValueError("negative CSG cavity must have mass=0 and rel_m=0")
                    mass_param = GaussianParam(0.0, 0.0)
                else:
                    if mass <= 0.0:
                        raise ValueError("positive nuxel must have mass > 0")
                    mass_param = GaussianParam(mass, rel_m * mass)
                if parent_code == 0:
                    parent_pid = None
                elif 1 <= parent_code <= len(nuxels):
                    parent_pid = f"p{parent_code - 1}"
                else:
                    raise ValueError(f"invalid parent_code {parent_code}")
                belief = MaterialBelief(
                    mass_kg=mass_param,
                    friction=GaussianParam(mu, rel_mu * mu),
                    stiffness_npm=GaussianParam(stiff, rel_k * stiff),
                    damping_ratio=GaussianParam(0.6, 0.05),
                    yield_force_n=GaussianParam(yf, 0.1 * yf),
                )
                nuxels.append(
                    Nuxel(
                        f"p{len(nuxels)}",
                        [px, py, pz],
                        quat,
                        [sx, sy, sz],
                        [e1, e2],
                        belief=belief,
                        sign=sg,
                        level=lv,
                        parent_pid=parent_pid,
                    )
                )
            if strict and (len(nuxels) == 0 or not any(p.sign >= 0 for p in nuxels)):
                raise ValueError(f"body b{len(bodies)} must contain at least one positive nuxel")
            fill_belief = GaussianParam(fill_val, 0.15) if (regime == "fluid" and container_id is not None) else None
            bodies.append(
                NuxelBody(
                    id=f"b{len(bodies)}",
                    regime=regime,
                    nuxels=nuxels,
                    container_id=container_id,
                    fill_ratio_belief=fill_belief,
                )
            )

        interactions: list = []
        for erow in e_arr:
            if not isinstance(erow, list) or len(erow) != 8:
                raise ValueError("edge row must be an 8-element list")
            kind = erow[0]
            if kind == "J":
                j_code = _parse_json_int(erow[1], strict=strict)
                if j_code not in (0, 1):
                    raise ValueError(f"invalid joint type {j_code}")
                ba_idx = _parse_json_int(erow[2], strict=strict)
                bb_idx = _parse_json_int(erow[3], strict=strict)
                ax_id = _parse_json_int(erow[4], strict=strict)
                if ax_id >= len(AXES):
                    raise ValueError(f"invalid joint axis {ax_id}")
                lim_hi = _parse_json_num(erow[5], strict=strict)
                sfric = _parse_json_num(erow[6], strict=strict)
                damp = _parse_json_num(erow[7], strict=strict)
                if lim_hi < 0.0 or sfric < 0.0 or damp < 0.0:
                    raise ValueError("negative joint parameter")
                interactions.append(
                    JointEdge(
                        eid=f"e{len(interactions)}",
                        pair=(f"b{ba_idx}.p0", f"b{bb_idx}.p0"),
                        joint_type="prismatic" if j_code == 0 else "revolute",
                        axis=AXES[ax_id].copy(),
                        anchor=np.zeros(3),
                        limits=(0.0, lim_hi),
                        damping_belief=GaussianParam(damp, 0.1 * damp),
                        static_friction_belief=GaussianParam(sfric, 0.1 * sfric),
                    )
                )
            elif kind == "B":
                ba_idx = _parse_json_int(erow[2], strict=strict)
                bb_idx = _parse_json_int(erow[3], strict=strict)
                ystrain = _parse_json_num(erow[5], strict=strict)
                stiff = _parse_json_num(erow[6], strict=strict)
                if ystrain < 0.0 or stiff <= 0.0:
                    raise ValueError("invalid bond edge parameter")
                interactions.append(
                    BondEdge(
                        eid=f"e{len(interactions)}",
                        pair=(f"b{ba_idx}.p0", f"b{bb_idx}.p0"),
                        rest_rel_pos=np.zeros(3),
                        stiffness_npm=stiff,
                        yield_strain=ystrain,
                    )
                )
            else:
                raise ValueError(f"unknown JSON edge kind {kind!r}")

        return self._validate_decoded_world(field_obj, bodies, interactions, strict=strict)


def encode_world_codec(
    world: NuxelWorld,
    codec: str = "full_decimal",
    canonicalize: bool = True,
    strict_bounds: bool = False,
    canon_mode: str = "closest_identity",
) -> str:
    """Unified multi-codec encoder operating directly on continuous NuxelWorld instances."""
    if codec in ("opaque_8bit", "opaque_10bit", "material_decimal", "compact_json"):
        for edge in world.interactions:
            if isinstance(edge, JointEdge) and edge.joint_type == "locked":
                raise ValueError(
                    f"codec {codec!r} does not support joint_type='locked'; "
                    f"use 'full_decimal' or 'full_decimal_anchored'"
                )
    if codec == "full_decimal":
        return NuxelTokenizer(n_bins=1024, strict_bounds=strict_bounds).encode_decimal_str(
            world, canonicalize=canonicalize, canon_mode=canon_mode,
        )
    if codec == "full_decimal_anchored":
        return NuxelTokenizer(n_bins=1024, strict_bounds=strict_bounds).encode_decimal_str(
            world, canonicalize=canonicalize, canon_mode=canon_mode, anchored_joints=True,
        )
    if codec == "compact_json":
        return NuxelTokenizer(n_bins=1024, strict_bounds=strict_bounds).encode_compact_json(
            world, canonicalize=canonicalize, canon_mode=canon_mode,
        )
    w = canonicalize_world(world, rename_bodies=True, rename_nuxels=True, compute_diag=False, mode=canon_mode) if canonicalize else world
    if codec == "opaque_8bit":
        return NuxelTokenizer(n_bins=256, strict_bounds=strict_bounds).encode_to_str(w, canonicalize=False)
    if codec == "opaque_10bit":
        return NuxelTokenizer(n_bins=1024, strict_bounds=strict_bounds).encode_to_str(w, canonicalize=False)
    if codec == "material_decimal":
        return NuxelTokenizer(n_bins=1024, strict_bounds=strict_bounds).encode_material_decimal_str(w, canonicalize=False)
    raise ValueError(f"unsupported codec {codec!r}; expected one of {SUPPORTED_CODECS}")


def decode_world_codec(text: str, codec: str = "full_decimal", strict: bool = True) -> NuxelWorld:
    """Unified multi-codec strict decoder returning a NuxelWorld."""
    if codec == "opaque_8bit":
        return NuxelTokenizer(n_bins=256).decode_from_str(text, strict=strict)
    if codec == "opaque_10bit":
        return NuxelTokenizer(n_bins=1024).decode_from_str(text, strict=strict)
    if codec == "material_decimal":
        return NuxelTokenizer(n_bins=1024).decode_material_decimal_str(text, strict=strict)
    if codec in ("full_decimal", "full_decimal_anchored"):
        return NuxelTokenizer(n_bins=1024).decode_decimal_str(text, strict=strict)
    if codec == "compact_json":
        return NuxelTokenizer(n_bins=1024).decode_compact_json(text, strict=strict)
    raise ValueError(f"unsupported codec {codec!r}; expected one of {SUPPORTED_CODECS}")
