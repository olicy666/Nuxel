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
from decimal import Decimal, ROUND_HALF_EVEN

import numpy as np

from .canonical import canonicalize_nuxel, canonicalize_quat, canonicalize_world
from .field import PhysicsField
from .interactions import BondEdge, JointEdge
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


def _quant_decimal(val: float, decimals: int) -> Decimal:
    v = float(val)
    if not math.isfinite(v):
        raise ValueError(f"non-finite value cannot be formatted canonically: {val!r}")
    q = Decimal("1") if decimals <= 0 else Decimal(f"1e-{decimals}")
    # Use exact shortest IEEE-754 decimal representation to avoid pre-rounding double-rounding
    d = Decimal(str(v)).quantize(q, rounding=ROUND_HALF_EVEN)
    if d == 0:
        return Decimal("0")
    return d


def _fmt_canon_dec(val: float, decimals: int) -> str:
    """Format finite float canonically with ties-to-even; any zero prints strictly as '0'."""
    d = _quant_decimal(val, decimals)
    if d == 0:
        return "0"
    if decimals <= 0:
        return str(int(d))
    return f"{d:.{decimals}f}"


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
            if ba not in valid_ids or bb not in valid_ids or ba == bb:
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
            # Quantization-aware canonical cell check (eliminates 45-deg Voronoi boundary 2-cycles!)
            if require_canon_cell and nuxel_for_canon_check is not None:
                p_probe = Nuxel(
                    "probe",
                    nuxel_for_canon_check.pos,
                    q_cand,
                    q_size_dec,
                    q_eps_dec,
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
        # Search immediate 3x3x3 then 5x5x5 grid strictly enforcing canonical-cell fixed point (never silently relax!)
        for rad in (1, 2):
            offs = range(-rad, rad + 1)
            for da in offs:
                for db in offs:
                    for dc in offs:
                        res = _check_candidate(base_i[0] + da, base_i[1] + db, base_i[2] + dc, require_canon_cell=req_cell)
                        if res is not None and res[0] > best_dot:
                            best_dot, best_larg, best_rem = res
            if best_rem is not None:
                break

        # If boundary rounding jumped cells under post-quantization re-canonicalization, seed directly from the
        # canonicalized quantized representative so strict 1-round idempotence ALWAYS holds.
        if best_rem is None and nuxel_for_canon_check is not None:
            p_rec0 = canonicalize_nuxel(
                Nuxel("probe", nuxel_for_canon_check.pos, qn, q_size_dec, q_eps_dec),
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
            if ba not in valid_ids or bb not in valid_ids or ba == bb:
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
                mb = p.belief
                if p.sign < 0:
                    m_q, rm_q = 0.0, 0.0
                else:
                    m_q = float(_quant_decimal(mb.mass_kg.mean, 2))
                    rm_q = float(_quant_decimal(mb.mass_kg.relative_uncertainty(), 2))
                mu_q = float(_quant_decimal(mb.friction.mean, 2))
                rmu_q = float(_quant_decimal(mb.friction.relative_uncertainty(), 2))
                k_q = float(_quant_decimal(mb.stiffness_npm.mean, 0))
                rk_q = float(_quant_decimal(mb.stiffness_npm.relative_uncertainty(), 2))
                yf_q = float(_quant_decimal(mb.yield_force_n.mean, 1))
                p.belief = MaterialBelief(
                    mass_kg=GaussianParam(m_q, max(0.0, m_q * rm_q)),
                    friction=GaussianParam(mu_q, max(0.0, mu_q * rmu_q)),
                    stiffness_npm=GaussianParam(k_q, max(0.0, k_q * rk_q)),
                    yield_force_n=GaussianParam(yf_q, max(0.0, 0.15 * yf_q)),
                )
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
            w_next = canonicalize_world(w, rename_bodies=True, rename_nuxels=True, compute_diag=False, mode=canon_mode)
            order_same = [
                (b.regime, len(b.nuxels), tuple(tuple(np.round(p.pos, 6)) for p in b.nuxels), tuple(tuple(np.round(p.quat, 6)) for p in b.nuxels))
                for b in w.bodies
            ] == [
                (b.regime, len(b.nuxels), tuple(tuple(np.round(p.pos, 6)) for p in b.nuxels), tuple(tuple(np.round(p.quat, 6)) for p in b.nuxels))
                for b in w_next.bodies
            ]
            w = w_next
            if not changed and order_same:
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
        inline_joints: dict[str, list[str]] = {}
        inline_bonds: dict[str, list[str]] = {}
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
                    j_code = 0 if edge.joint_type == "prismatic" else 1
                    ax_id = self._nearest_axis_id(edge.axis)
                    p_pos = body_root_pos[ba]
                    line = "J " + " ".join([
                        str(j_code),
                        _fmt_canon_dec(p_pos[0], 4),
                        _fmt_canon_dec(p_pos[1], 4),
                        _fmt_canon_dec(p_pos[2], 4),
                        str(ax_id),
                        _fmt_canon_dec(float(edge.limits[1]), 4),
                        _fmt_canon_dec(edge.static_friction_belief.mean, 1),
                        _fmt_canon_dec(edge.damping_belief.mean, 1),
                    ])
                    inline_joints.setdefault(bb, []).append(line)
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
                meta = self._pack_meta(p.level, p.sign, lq)
                parent_code = 0 if (p.parent_pid is None or p.parent_pid not in pid_to_idx) else (pid_to_idx[p.parent_pid] + 1)
                mb = p.belief
                if p.sign < 0:
                    mass_s = "0"
                    rel_m_s = "0"
                else:
                    mass_s = _fmt_canon_dec(mb.mass_kg.mean, 2)
                    rel_m_s = _fmt_canon_dec(mb.mass_kg.relative_uncertainty(), 2)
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
                    _fmt_canon_dec(mb.friction.mean, 2),
                    _fmt_canon_dec(mb.stiffness_npm.mean, 0),
                    _fmt_canon_dec(mb.yield_force_n.mean, 1),
                    rel_m_s,
                    _fmt_canon_dec(mb.friction.relative_uncertainty(), 2),
                    _fmt_canon_dec(mb.stiffness_npm.relative_uncertainty(), 2),
                ]))
            if anchored_joints:
                for jline in sorted(inline_joints.get(b.id, [])):
                    parts.append(jline)
                for bline in sorted(inline_bonds.get(b.id, [])):
                    parts.append(bline)
            parts.append("/B")
        if not anchored_joints:
            for edge in w.interactions:
                if isinstance(edge, JointEdge):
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
                        _fmt_canon_dec(float(edge.limits[1]), 4),
                        _fmt_canon_dec(edge.static_friction_belief.mean, 1),
                        _fmt_canon_dec(edge.damping_belief.mean, 1),
                    ]))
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
                        _fmt_canon_dec(float(edge.yield_strain), 2),
                        _fmt_canon_dec(edge.stiffness_npm, 0),
                        "0",
                    ]))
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
        pending_anchored_joints: list[tuple[int, np.ndarray, int, int, float, float, float]] = []
        pending_anchored_bonds: list[tuple[int, np.ndarray, float, float]] = []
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
                if meta_raw < 0 or meta_raw > 31:
                    raise ValueError(f"invalid nuxel meta code {meta_raw}")
                lv, sg, lq = self._unpack_meta(meta_raw)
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
            elif head == "J":
                if not in_body:
                    raise ValueError("inline J line outside of B ... /B block")
                if len(cols) != 9:
                    raise ValueError(f"J expects 8 fields, got {len(cols) - 1}")
                j_code = _parse_nonneg_int(cols[1], strict=strict)
                if j_code not in (0, 1):
                    raise ValueError(f"invalid joint type code {j_code}")
                apx = _parse_canon_dec(cols[2], strict=strict, decimals=4)
                apy = _parse_canon_dec(cols[3], strict=strict, decimals=4)
                apz = _parse_canon_dec(cols[4], strict=strict, decimals=4)
                ax_id = _parse_nonneg_int(cols[5], strict=strict)
                if ax_id >= len(AXES):
                    raise ValueError(f"invalid joint axis code {ax_id}")
                lim_hi = _parse_canon_dec(cols[6], strict=strict, decimals=4)
                sfric = _parse_canon_dec(cols[7], strict=strict, decimals=1)
                damp = _parse_canon_dec(cols[8], strict=strict, decimals=1)
                if lim_hi < 0.0 or sfric < 0.0 or damp < 0.0:
                    raise ValueError("negative joint parameter rejected")
                pending_anchored_joints.append(
                    (len(bodies), np.array([apx, apy, apz], dtype=float), j_code, ax_id, lim_hi, sfric, damp)
                )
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
                if j_code not in (0, 1):
                    raise ValueError(f"invalid joint type code {j_code}")
                ba_idx = _parse_nonneg_int(cols[2], strict=strict)
                bb_idx = _parse_nonneg_int(cols[3], strict=strict)
                ax_id = _parse_nonneg_int(cols[4], strict=strict)
                if ax_id >= len(AXES):
                    raise ValueError(f"invalid joint axis code {ax_id}")
                lim_hi = _parse_canon_dec(cols[5], strict=strict, decimals=4)
                sfric = _parse_canon_dec(cols[6], strict=strict, decimals=1)
                damp = _parse_canon_dec(cols[7], strict=strict, decimals=1)
                if lim_hi < 0.0 or sfric < 0.0 or damp < 0.0:
                    raise ValueError("negative joint parameter rejected")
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

            for child_idx, anchor_xyz, j_code, ax_id, lim_hi, sfric, damp in pending_anchored_joints:
                p_idx = _resolve_parent_anchor(child_idx, anchor_xyz)
                if p_idx is None:
                    continue
                interactions.append(
                    JointEdge(
                        eid=f"e{len(interactions)}",
                        pair=(f"b{p_idx}.p0", f"b{child_idx}.p0"),
                        joint_type="prismatic" if j_code == 0 else "revolute",
                        axis=AXES[ax_id].copy(),
                        anchor=np.zeros(3),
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
    w = canonicalize_world(world, rename_bodies=True, rename_nuxels=True, compute_diag=False, mode=canon_mode) if canonicalize else world
    if codec == "opaque_8bit":
        return NuxelTokenizer(n_bins=256, strict_bounds=strict_bounds).encode_to_str(w, canonicalize=False)
    if codec == "opaque_10bit":
        return NuxelTokenizer(n_bins=1024, strict_bounds=strict_bounds).encode_to_str(w, canonicalize=False)
    if codec == "material_decimal":
        return NuxelTokenizer(n_bins=1024, strict_bounds=strict_bounds).encode_material_decimal_str(w, canonicalize=False)
    if codec == "full_decimal":
        return NuxelTokenizer(n_bins=1024, strict_bounds=strict_bounds).encode_decimal_str(w, canonicalize=False) if not canonicalize else NuxelTokenizer(n_bins=1024, strict_bounds=strict_bounds).encode_decimal_str(world, canonicalize=True, canon_mode=canon_mode)
    if codec == "full_decimal_anchored":
        return (
            NuxelTokenizer(n_bins=1024, strict_bounds=strict_bounds).encode_decimal_str(w, canonicalize=False, anchored_joints=True)
            if not canonicalize
            else NuxelTokenizer(n_bins=1024, strict_bounds=strict_bounds).encode_decimal_str(world, canonicalize=True, canon_mode=canon_mode, anchored_joints=True)
        )
    if codec == "compact_json":
        return NuxelTokenizer(n_bins=1024, strict_bounds=strict_bounds).encode_compact_json(w, canonicalize=False) if not canonicalize else NuxelTokenizer(n_bins=1024, strict_bounds=strict_bounds).encode_compact_json(world, canonicalize=True, canon_mode=canon_mode)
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
