"""Fixed-slot discrete tokenizer for Canonical Physel-3D Worlds.

Key design properties:
  - Fixed arity: 7 tokens/Field, 4 tokens/Body, 21 tokens/Physel (explicit parent_idx), 8 tokens/Edge.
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

import math
from dataclasses import dataclass, field

import numpy as np

from .canonical import canonicalize_quat, canonicalize_world
from .field import PhysicsField
from .interactions import BondEdge, JointEdge
from .primitives import GaussianParam, MaterialBelief, Physel, PhyselBody, quat_normalize
from .world import PhyselWorld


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
TOK_PHYSEL = 5
TOK_EDGE_JOINT = 6
TOK_EDGE_BOND = 7
TOK_NONE = 8
BIN_OFFSET = 16

INV_SQRT2 = 1.0 / math.sqrt(2.0)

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
class PhyselTokenizer:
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

    def encode(self, world: PhyselWorld, canonicalize: bool = True) -> list[int]:
        """Encode a PhyselWorld into a fixed-slot discrete integer token sequence."""
        w = canonicalize_world(world, rename_bodies=True, rename_physels=True) if canonicalize else world
        stats = {"clipped_count": 0, "n_bodies": len(w.bodies), "n_physels": w.primitive_count(), "n_edges": 0}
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

            pid_to_idx = {p.pid: idx for idx, p in enumerate(b.physels)}
            for p in b.physels:
                # Physel fixed 21-token slot (explicit parent_idx preserves full LOD & multi-root CSG trees)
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
                    TOK_PHYSEL,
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

    def decode(self, token_ids: list[int], strict: bool = True) -> PhyselWorld:
        """Decode a discrete integer token stream back into a valid PhyselWorld.

        When strict=True (default), enforces closed /B and EOS delimiters, valid bin bounds,
        non-empty bodies with at least one positive physel, and valid container/edge references.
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

        bodies: list[PhyselBody] = []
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
                physels: list[Physel] = []
                while i < n and toks[i] == TOK_PHYSEL:
                    if i + 21 > n:
                        raise ValueError("truncated PHYSEL 21-token slot")
                    meta_raw = self._tok_bin(toks[i + 1], strict=strict)
                    if strict and (meta_raw < 0 or meta_raw > 31):
                        raise ValueError(f"invalid physel meta code {meta_raw}")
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
                    rel_m = self._dequant(self._tok_bin(toks[i + 18], strict=strict), "rel_std", strict=strict)
                    rel_mu = self._dequant(self._tok_bin(toks[i + 19], strict=strict), "rel_std", strict=strict)
                    rel_k = self._dequant(self._tok_bin(toks[i + 20], strict=strict), "rel_std", strict=strict)
                    if sg < 0:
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
                    elif 1 <= parent_code <= len(physels):
                        parent_pid = f"p{parent_code - 1}"
                    else:
                        raise ValueError(f"invalid parent_code {parent_code} for physel p{len(physels)}")
                    physels.append(
                        Physel(
                            f"p{len(physels)}",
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
                if strict and (len(physels) == 0 or not any(p.sign >= 0 for p in physels)):
                    raise ValueError(f"body b{len(bodies)} must contain at least one positive physel")
                fill_belief = GaussianParam(fill_val, 0.15) if (regime == "fluid" and container_id is not None) else None
                bodies.append(
                    PhyselBody(
                        id=f"b{len(bodies)}",
                        regime=regime,
                        physels=physels,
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
        world = PhyselWorld(field=field_obj, bodies=bodies, interactions=valid_interactions)
        world.compute_diagnostics()
        return world

    def encode_to_str(self, world: PhyselWorld, canonicalize: bool = True) -> str:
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
            elif t == TOK_PHYSEL:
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

    def decode_from_str(self, text: str, strict: bool = True) -> PhyselWorld:
        """Parse a compact grammar string back to PhyselWorld.

        When strict=True (default), rejects surrounding prose or duplicate <W> blocks;
        pass strict=False to extract the first <W>...</W> block from free-form text.
        """
        s = text.strip()
        start = s.find("<W>")
        end = s.find("</W>", start + 3) if start >= 0 else -1
        if start < 0 or end < 0 or end <= start:
            raise ValueError("missing <W> ... </W> Physel-3D world token block")
        if strict:
            if start != 0 or (end + 4) != len(s) or s.count("<W>") != 1 or s.count("</W>") != 1:
                raise ValueError("strict mode rejects extra text or multiple <W>...</W> blocks")
        block = s[start:end + 4]

        def _parse_bin(raw: str) -> int:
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
                toks.append(TOK_PHYSEL)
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
