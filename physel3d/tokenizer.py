"""Fixed-slot discrete tokenizer for Canonical Physel-3D Worlds.

Key design properties:
  - Fixed arity: 7 tokens/Field, 4 tokens/Body, 20 tokens/Physel, 8 tokens/Edge.
  - Smallest-3 quaternion quantization: encodes largest_idx (2 bits) in the Physel meta
    token and quantizes the 3 remaining components strictly in [-1/sqrt(2), +1/sqrt(2)],
    eliminating numerical singularity near qw = 0.
  - Dimensionless position & log-scale size/material buckets for scale-invariant coverage.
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

    def _quant(self, value: float, key: str, stats: dict) -> int:
        lo, hi = RANGES[key]
        v = float(value)
        if v < lo or v > hi:
            if self.strict_bounds:
                raise ValueError(f"value {v} out of range [{lo}, {hi}] for {key}")
            stats["clipped_count"] += 1
            v = min(max(v, lo), hi)
        u = (v - lo) / max(hi - lo, 1e-12)
        return int(round(u * (self.n_bins - 1)))

    def _dequant(self, b: int, key: str) -> float:
        lo, hi = RANGES[key]
        idx = min(max(int(b), 0), self.n_bins - 1)
        return lo + (idx / max(self.n_bins - 1, 1)) * (hi - lo)

    def _bin_tok(self, b: int) -> int:
        return BIN_OFFSET + min(max(int(b), 0), self.n_bins - 1)

    def _tok_bin(self, tok: int) -> int:
        return min(max(int(tok) - BIN_OFFSET, 0), self.n_bins - 1)

    @staticmethod
    def _encode_quat_s3(q: np.ndarray) -> tuple[int, tuple[float, float, float]]:
        qn = quat_normalize(q)
        largest = int(np.argmax(np.abs(qn)))
        if qn[largest] < 0.0:
            qn = -qn
        rem = [float(qn[i]) for i in range(4) if i != largest]
        return largest, (rem[0], rem[1], rem[2])

    @staticmethod
    def _decode_quat_s3(largest: int, rem: tuple[float, float, float]) -> np.ndarray:
        a, b, c = rem
        # Project onto radius sqrt(0.75) ball so q_max = sqrt(1 - r^2) >= 0.5 is ALWAYS dominant
        norm_sq = a * a + b * b + c * c
        if norm_sq > 0.75:
            scale = math.sqrt(0.75 / norm_sq)
            a, b, c = a * scale, b * scale, c * scale
            norm_sq = 0.75
        q_max = math.sqrt(max(0.25, 1.0 - norm_sq))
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
                    self._bin_tok(self._quant(math.log10(max(mb.mass_kg.mean, 1e-4)), "log_mass", stats)),
                    self._bin_tok(self._quant(math.log10(max(mb.friction.mean, 1e-3)), "log_friction", stats)),
                    self._bin_tok(self._quant(math.log10(max(mb.stiffness_npm.mean, 1.0)), "log_stiffness", stats)),
                    self._bin_tok(self._quant(math.log10(max(mb.yield_force_n.mean, 0.1)), "log_yield", stats)),
                    self._bin_tok(self._quant(mb.mass_kg.relative_uncertainty(), "rel_std", stats)),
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

    def decode(self, token_ids: list[int]) -> PhyselWorld:
        """Decode a discrete integer token stream back into a valid PhyselWorld."""
        toks = [int(t) for t in token_ids]
        i = 0
        n = len(toks)
        if n < 9 or toks[0] != TOK_BOS:
            raise ValueError("token stream must start with TOK_BOS")
        i += 1
        if toks[i] != TOK_FIELD or i + 7 > n:
            raise ValueError("missing or truncated FIELD block")
        gx = self._dequant(self._tok_bin(toks[i + 1]), "gravity")
        gy = self._dequant(self._tok_bin(toks[i + 2]), "gravity")
        gz = self._dequant(self._tok_bin(toks[i + 3]), "gravity")
        l_ref = 10.0 ** self._dequant(self._tok_bin(toks[i + 4]), "log_scale_ref")
        m_ref = 10.0 ** self._dequant(self._tok_bin(toks[i + 5]), "log_mass_ref")
        damping = max(0.0, 10.0 ** self._dequant(self._tok_bin(toks[i + 6]), "log_damping") - 1e-3)
        field_obj = PhysicsField(scale_ref_m=l_ref, mass_ref_kg=m_ref, gravity_mps2=(gx, gy, gz), env_damping=damping)
        i += 7

        bodies: list[PhyselBody] = []
        interactions: list = []

        while i < n and toks[i] != TOK_EOS:
            if toks[i] == TOK_BODY:
                if i + 4 > n:
                    raise ValueError("truncated BODY header")
                r_idx = min(max(self._tok_bin(toks[i + 1]), 0), len(REGIMES) - 1)
                regime = REGIMES[r_idx]
                c_raw = toks[i + 2]
                container_id = None if c_raw == TOK_NONE else f"b{self._tok_bin(c_raw)}"
                fill_val = self._dequant(self._tok_bin(toks[i + 3]), "fill_ratio")
                i += 4
                physels: list[Physel] = []
                while i < n and toks[i] == TOK_PHYSEL:
                    if i + 21 > n:
                        raise ValueError("truncated PHYSEL 21-token slot")
                    lv, sg, lq = self._unpack_meta(self._tok_bin(toks[i + 1]))
                    parent_code = self._tok_bin(toks[i + 2])
                    px = self._dequant(self._tok_bin(toks[i + 3]), "pos_hat") * l_ref
                    py = self._dequant(self._tok_bin(toks[i + 4]), "pos_hat") * l_ref
                    pz = self._dequant(self._tok_bin(toks[i + 5]), "pos_hat") * l_ref
                    qa = self._dequant(self._tok_bin(toks[i + 6]), "quat_s3")
                    qb = self._dequant(self._tok_bin(toks[i + 7]), "quat_s3")
                    qc = self._dequant(self._tok_bin(toks[i + 8]), "quat_s3")
                    quat = self._decode_quat_s3(lq, (qa, qb, qc))
                    sx = (10.0 ** self._dequant(self._tok_bin(toks[i + 9]), "log_size_hat")) * l_ref
                    sy = (10.0 ** self._dequant(self._tok_bin(toks[i + 10]), "log_size_hat")) * l_ref
                    sz = (10.0 ** self._dequant(self._tok_bin(toks[i + 11]), "log_size_hat")) * l_ref
                    e1 = self._dequant(self._tok_bin(toks[i + 12]), "eps")
                    e2 = self._dequant(self._tok_bin(toks[i + 13]), "eps")
                    m_mean = 10.0 ** self._dequant(self._tok_bin(toks[i + 14]), "log_mass")
                    mu_mean = 10.0 ** self._dequant(self._tok_bin(toks[i + 15]), "log_friction")
                    k_mean = 10.0 ** self._dequant(self._tok_bin(toks[i + 16]), "log_stiffness")
                    y_mean = 10.0 ** self._dequant(self._tok_bin(toks[i + 17]), "log_yield")
                    rel_m = self._dequant(self._tok_bin(toks[i + 18]), "rel_std")
                    rel_mu = self._dequant(self._tok_bin(toks[i + 19]), "rel_std")
                    rel_k = self._dequant(self._tok_bin(toks[i + 20]), "rel_std")
                    belief = MaterialBelief(
                        mass_kg=GaussianParam(m_mean, rel_m * m_mean),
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
                jtype = "prismatic" if self._tok_bin(toks[i + 1]) == 0 else "revolute"
                ba_idx = self._tok_bin(toks[i + 2])
                bb_idx = self._tok_bin(toks[i + 3])
                ax_id = min(max(self._tok_bin(toks[i + 4]), 0), len(AXES) - 1)
                lim_hi = self._dequant(self._tok_bin(toks[i + 5]), "joint_limit")
                sfric = 10.0 ** self._dequant(self._tok_bin(toks[i + 6]), "log_joint_param")
                damp = 10.0 ** self._dequant(self._tok_bin(toks[i + 7]), "log_joint_param")
                interactions.append(
                    JointEdge(
                        f"e{len(interactions)}",
                        (f"b{ba_idx}.p0", f"b{bb_idx}.p0"),
                        jtype,
                        AXES[ax_id].copy(),
                        np.zeros(3),
                        (0.0, lim_hi),
                        GaussianParam(sfric, 0.1 * sfric),
                        GaussianParam(damp, 0.1 * damp),
                    )
                )
                i += 8
            elif toks[i] == TOK_EDGE_BOND:
                if i + 8 > n:
                    raise ValueError("truncated BOND edge")
                ba_idx = self._tok_bin(toks[i + 2])
                bb_idx = self._tok_bin(toks[i + 3])
                ystrain = self._dequant(self._tok_bin(toks[i + 5]), "fill_ratio")
                stiff = 10.0 ** self._dequant(self._tok_bin(toks[i + 6]), "log_stiffness")
                interactions.append(
                    BondEdge(f"e{len(interactions)}", (f"b{ba_idx}.p0", f"b{bb_idx}.p0"), np.zeros(3), stiff, ystrain)
                )
                i += 8
            else:
                raise ValueError(f"unexpected token {toks[i]} at position {i}")

        valid_ids = {b.id for b in bodies}
        for b in bodies:
            if b.container_id is not None and b.container_id not in valid_ids:
                b.container_id = None
        valid_interactions = [
            e for e in interactions
            if e.pair[0].split(".", 1)[0] in valid_ids and e.pair[1].split(".", 1)[0] in valid_ids
        ]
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

    def decode_from_str(self, text: str) -> PhyselWorld:
        """Parse a compact grammar string (extracting <W>...</W> if surrounded by prose) back to PhyselWorld."""
        s = text.strip()
        start = s.find("<W>")
        end = s.find("</W>")
        if start < 0 or end < 0 or end <= start:
            raise ValueError("missing <W> ... </W> Physel-3D world token block")
        block = s[start:end + 4]
        toks: list[int] = []
        for raw_line in block.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            cols = line.split()
            head = cols[0]
            if head == "<W>":
                toks.append(TOK_BOS)
            elif head == "</W>":
                toks.append(TOK_EOS)
            elif head == "F":
                if len(cols) != 7:
                    raise ValueError(f"F expects 6 bins, got {len(cols) - 1}")
                toks.append(TOK_FIELD)
                toks.extend(self._bin_tok(int(v)) for v in cols[1:])
            elif head == "B":
                if len(cols) != 4:
                    raise ValueError(f"B expects 3 fields, got {len(cols) - 1}")
                if cols[1] not in REGIME_TO_ID:
                    raise ValueError(f"unknown regime {cols[1]!r}")
                toks.append(TOK_BODY)
                toks.append(self._bin_tok(REGIME_TO_ID[cols[1]]))
                toks.append(TOK_NONE if cols[2] == "-" else self._bin_tok(int(cols[2])))
                toks.append(self._bin_tok(int(cols[3])))
            elif head == "/B":
                toks.append(TOK_END_BODY)
            elif head == "P":
                if len(cols) != 21:
                    raise ValueError(f"P expects 20 bins, got {len(cols) - 1}")
                toks.append(TOK_PHYSEL)
                toks.extend(self._bin_tok(int(v)) for v in cols[1:])
            elif head == "EJ":
                if len(cols) != 8:
                    raise ValueError(f"EJ expects 7 bins, got {len(cols) - 1}")
                toks.append(TOK_EDGE_JOINT)
                toks.extend(self._bin_tok(int(v)) for v in cols[1:])
            elif head == "EB":
                if len(cols) != 8:
                    raise ValueError(f"EB expects 7 bins, got {len(cols) - 1}")
                toks.append(TOK_EDGE_BOND)
                toks.extend(self._bin_tok(int(v)) for v in cols[1:])
            else:
                raise ValueError(f"unknown grammar token {head!r}")
        return self.decode(toks)
