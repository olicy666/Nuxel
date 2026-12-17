"""Nuxel v0.7 Scaling Law Core Module:
- Concise equal-information v0.7 system prompts (with uniform legacy Physel-3D == Nuxel mapping).
- Analytical pre-registered Tier-3 supervision-support exclusion intervals (partitioned by field & codec).
- Direct exact-Decimal observed-quotient supervision across all 4 codecs (including direct Q_10(q*) for Opaque10!).
- Balanced 240-world text superblock generator (exact multiples of 16 & 240; 20/40/40 noise, 25/25/50 prompts).
- Balanced 24-world MM superblock generator + 20-pair in-support wall diagnostic (8mm vs 13mm) + unified 28x18 camera audit.
- Axis 4 Multi-Object (K=1..8 dynamic bodies) support-graph generator with pre-verified collision-clear slide axes & probes.
"""

from __future__ import annotations

import copy
import hashlib
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal, ROUND_HALF_EVEN
from pathlib import Path
from typing import Any

import numpy as np

from .bridges.blender_bridge import superquadric_mesh_arrays
from .canonical import canonicalize_world
from .factory import (
    ARCHETYPES,
    MATERIAL_BANDS,
    V04_GRAVITY_BANDS,
    V04_NORMAL_LOAD_BANDS,
    _make_belief,
    _sample_disjoint_bands,
    _table_body,
    describe_world_prompt_v04,
    make_hollow_vessel,
    randomize_world_symmetries,
    sample_procedural_world_v04,
)
from .field import PhysicsField
from .interactions import JointEdge
from .primitives import GaussianParam, MaterialBelief, Nuxel, NuxelBody
from .tokenizer import NuxelTokenizer, _fmt_canon_dec, encode_world_codec
from .v05_multimodal import (
    MM_CAMERAS,
    MM_COLOR_NAMES,
    MM_FAMILIES,
    _camera_matrices,
    _make_hollow_obj,
    _make_solid_obj,
    _sample_mm_material,
    audit_mm_prompt_zero_geom_leak,
    describe_mm_prompt,
    project_world_points,
    sample_decorrelated_mm_world,
)
from .v05_stress import (
    V05_ALL_TEST_STIFF_BANDS,
    V05_NOISY_TRAIN_DX_MM,
    V05_STIFF_CF_FORWARD,
    V05_STIFF_CF_REVERSE,
    _make_clean_obs_list,
    _sample_elastic_probe,
    check_obs_non_divisible,
    describe_derived_hard_from_obs,
    is_probe_strictly_elastic,
)
from .v06_stats import sha256_text, stable_seed
from .world import NuxelWorld


# ==============================================================================
# 1. Concise Strictly Equal-Information v0.7 System Prompts (Uniform Across Codecs)
# ==============================================================================

V07_SEMANTICS_PREFIX = (
    "Compile the physical scene directly into Nuxel format (no Blender/code). "
    "Legacy user prompts referencing Physel-3D denote the identical Nuxel format.\n"
    "Physics rules: fixed table top z=0 (center z=-sz, mass=50.00kg, mu=0.50, k=5000, Fy=500.0, rel=0); "
    "resting z=sz+0.001; stacked z=z_base_top+sz+0.001; prismatic drawer z=sz+0.06; "
    "hollow cavity (sign=-1, level=1, parent=1): r_cav=r-wall, h_cav=h-0.5*wall, z_cav=z_outer+wall, mass=0, rel_m=0. "
    "Derived laws: half=full/2, m=W/|g|, mu=F_break/N_load, k=F_spring/(dx_mm/1000), Fy=crush_mN/1000.\n"
    "Schema: F(6)=[gx,gy,gz,L_ref,M_ref,damp]; B(3)=[regime,container(-|idx),fill]; "
    "P(20)=[meta=(level<<3)|(neg<<2)|q_max_idx,parent,x,y,z,qa,qb,qc,sx,sy,sz,e1,e2,m,mu,k,Fy,rel_m,rel_mu,rel_k]; "
    "EJ(7)=[jtype(0=prism,1=rev),ba,bb,axis_id(0..5),limit,sfric,damp].\n"
)

V07_CODEC_RULES = {
    "full_decimal": (
        "Codec (FullDecimal): <W>...</W> lines F, B, P, /B, EJ in SI units (ties-to-even; exact zero='0'; "
        "%.4f pos/quat/size/lim; %.2f field/eps/m/mu/rel; %.0f k; %.1f Fy/joint; cavity m=0,rel_m=0)."
    ),
    "full_decimal_anchored": (
        "Codec (FullDecimal-Anchored): <W>...</W> lines F, B, P, J, /B in SI units (ties-to-even; exact zero='0'; "
        "%.4f pos/quat/size/anchor/lim; %.2f field/eps/m/mu/rel; %.0f k; %.1f Fy/joint; cavity m=0,rel_m=0). "
        "Emit joints inline inside the child B.../B block using parent root xyz (no ordinal indices): "
        "J(8)=[jtype(0=prism,1=rev),parent_px,parent_py,parent_pz,axis_id(0..5),limit,sfric,damp]."
    ),
    "compact_json": (
        "Codec (CompactJSON): bare JSON {\"f\":[6],\"b\":[{\"r\":reg,\"c\":null|int,\"fl\":fill,\"p\":[[20],...]}],"
        "\"e\":[[\"J\",7],...]} with identical SI ties-to-even precisions (4d geom/quat/lim, 2d field/eps/m/mu/rel, "
        "0d k, 1d Fy/joint; 0 for zero and cavity m/rel_m)."
    ),
    "opaque_10bit": (
        "Codec (Opaque10): <W>...</W> lines F, B, P, /B, EJ as 10-bit discrete bins (n_bins=1024; symmetric 0..1022 with 0->511, "
        "asymmetric 0..1023; pos_hat=pos/L_ref[-12,12], quat_s3[-0.7071,0.7071], log10(size/L_ref)[-2,1.5], "
        "g[-20,20], log10(m)[-3,3], log10(mu)[-2,0.5], log10(k)[1,7], log10(Fy)[-1,4]; cavity m_bin=0,rel_m_bin=0)."
    ),
}

V07_MM_ADDENDUM = (
    "\nMultimodal views (448x448): View1 oblique_full loc=(1.30,-1.30,1.50)->(0,0,0.04) f=32mm/36mm; "
    "View2 topdown_zoom loc=(0,0,0.972)->(0,0,0) f=35mm/36mm ([-0.50,+0.50]m, 2.23mm/px). "
    "Table z=0 has 10cm checkerboard + 10cm +X crimson / +Y emerald origin cross. "
    "Infer ALL 3D geometry/hollowness/wall/stacking from RGB and bind non-visual physics by color tag."
)


def get_v07_system_prompt(codec: str, modality: str = "text") -> str:
    """Return strictly equal-information v0.7 system prompt (identical for Canon & NonCanon!)."""
    base_codec = "full_decimal" if codec == "full_decimal_noncanonical" else codec
    if base_codec not in V07_CODEC_RULES:
        raise ValueError(f"Unsupported v0.7 codec: {codec!r}")
    p = V07_SEMANTICS_PREFIX + V07_CODEC_RULES[base_codec]
    if modality == "mm":
        p += V07_MM_ADDENDUM
    return p


# ==============================================================================
# 2. Analytical Pre-Registered Tier-3 Supervision-Support Ban Sets (R2-P1-1)
# ==============================================================================

_OP10_TOK = NuxelTokenizer(n_bins=1024)


def _op10_log_bin(val: float, field: str) -> int:
    return int(_OP10_TOK._quant(math.log10(max(float(val), 1e-12)), field, {}))


def build_analytical_test_ban_sets(noise_margin: float = 0.0155) -> dict[str, dict[str, set]]:
    """Construct analytical supervision-support exclusion sets purely from theoretical OOD test bands
    expanded by max test noise (±1.55%), partitioned strictly by (physical_field, codec) (R2-P1-1).
    NEVER reads realized frozen test files to shape training distributions!
    """
    tb = MATERIAL_BANDS["test"]
    # Theoretical test intervals (covering standard TEST bands + v0.5 extra upper stiffness + CF stiff bands)
    cf_stiff_ks = [k for _, kl, _, kh in (V05_STIFF_CF_FORWARD + V05_STIFF_CF_REVERSE) for k in (kl, kh)]
    cf_stiff_lo_band = (min(k for k in cf_stiff_ks if k < 2000) - 5.0, max(k for k in cf_stiff_ks if k < 2000) + 5.0)
    cf_stiff_mid_band = (min(k for k in cf_stiff_ks if 2000 <= k < 3200) - 5.0, max(k for k in cf_stiff_ks if 2000 <= k < 3200) + 5.0)
    cf_stiff_hi_band = (min(k for k in cf_stiff_ks if k >= 3200) - 5.0, max(k for k in cf_stiff_ks if k >= 3200) + 5.0)

    raw_bands = {
        "mass": list(tb["mass_all"]),
        "friction": list(tb["friction"]) + [(0.28, 0.37), (0.56, 0.63)],
        "stiffness": list(V05_ALL_TEST_STIFF_BANDS) + [cf_stiff_lo_band, cf_stiff_mid_band, cf_stiff_hi_band],
        "yield_f": list(tb["yield_all"]),
    }
    dec_cfg = {
        "mass": (Decimal("0.01"), 100, "log_mass"),
        "friction": (Decimal("0.01"), 100, "log_friction"),
        "stiffness": (Decimal("1"), 1, "log_stiffness"),
        "yield_f": (Decimal("0.1"), 10, "log_yield"),
    }
    ban: dict[str, dict[str, set]] = {
        "decimal": {f: set() for f in raw_bands},
        "opaque_10bit": {f: set() for f in raw_bands},
    }
    for field, intervals in raw_bands.items():
        q_step, scale, op_field = dec_cfg[field]
        for lo, hi in intervals:
            eff_lo = max(1e-6, lo * (1.0 - noise_margin))
            eff_hi = hi * (1.0 + noise_margin)
            i_lo = int(math.floor(eff_lo * scale))
            i_hi = int(math.ceil(eff_hi * scale))
            for iv in range(i_lo, i_hi + 1):
                d_val = (Decimal(iv) / Decimal(scale)).quantize(q_step, rounding=ROUND_HALF_EVEN)
                ban["decimal"][field].add(d_val)
            b_lo = _op10_log_bin(eff_lo, op_field)
            b_hi = _op10_log_bin(eff_hi, op_field)
            for b in range(min(b_lo, b_hi), max(b_lo, b_hi) + 1):
                ban["opaque_10bit"][field].add(int(b))
    return ban


def check_obs_hits_analytical_ban(
    obs_quotients: list[dict[str, Any]],
    ban_sets: dict[str, dict[str, set]],
) -> tuple[bool, list[str]]:
    """Return (is_banned, reasons) if ANY observed quotient crosses an analytical OOD test interval."""
    reasons: list[str] = []
    for oq in obs_quotients:
        for field, q_key, dec_q, op_field in (
            ("mass", "d_m", Decimal("0.01"), "log_mass"),
            ("friction", "d_mu", Decimal("0.01"), "log_friction"),
            ("stiffness", "d_k", Decimal("1"), "log_stiffness"),
        ):
            d_star = Decimal(oq[q_key])
            d_round = d_star.quantize(dec_q, rounding=ROUND_HALF_EVEN)
            b_op = _op10_log_bin(float(d_star), op_field)
            if d_round in ban_sets["decimal"][field]:
                reasons.append(f"dec:{field}={d_round}")
            if b_op in ban_sets["opaque_10bit"][field]:
                reasons.append(f"op10:{field}=bin{b_op}")
    return (len(reasons) > 0), reasons


# ==============================================================================
# 3. Direct Exact-Decimal Observed-Quotient Supervision Across All 4 Codecs (P0-4)
# ==============================================================================

def sample_strict_bounded_nondiv_str(
    y_clean: float,
    denom_ints: list[int],
    kind: str,
    rng: np.random.Generator,
    noise_lo: float = 0.005,
    noise_hi: float = 0.015,
    decimals: int = 3,
) -> tuple[str, float, int]:
    """Strictly bounded post-serialization non-divisible noise sampler (enforces bounds even on fallback, P1-12!)."""
    rejects = 0
    fmt = f"{{:.{decimals}f}}"
    max_realized = noise_hi + 0.0010
    min_realized = max(0.001, noise_lo - 0.0010)
    for _ in range(250):
        sgn = -1.0 if float(rng.random()) < 0.5 else 1.0
        delta = sgn * float(rng.uniform(noise_lo, noise_hi))
        y_str = fmt.format(y_clean * (1.0 + delta))
        y_val = float(Decimal(y_str))
        if y_val <= 0.0:
            rejects += 1
            continue
        real_err = abs(y_val - y_clean) / max(abs(y_clean), 1e-12)
        if min_realized <= real_err <= max_realized and check_obs_non_divisible(y_str, denom_ints, kind):
            return y_str, (y_val - y_clean) / max(abs(y_clean), 1e-12), rejects
        rejects += 1
    step = Decimal("10") ** (-decimals)
    base_d = Decimal(fmt.format(y_clean * (1.0 + noise_lo)))
    for k in range(1, 600):
        for sgn in (1, -1):
            cand_d = base_d + sgn * k * step
            if cand_d <= 0:
                continue
            cand_s = fmt.format(float(cand_d))
            real_err = abs(float(cand_d) - y_clean) / max(abs(y_clean), 1e-12)
            if min_realized <= real_err <= max_realized and check_obs_non_divisible(cand_s, denom_ints, kind):
                return cand_s, (float(cand_d) - y_clean) / max(abs(y_clean), 1e-12), rejects
    raise RuntimeError(f"Unable to sample bounded non-divisible {kind} for y_clean={y_clean}, denoms={denom_ints}")


def make_strict_noisy_obs_list(
    meta: dict,
    rng: np.random.Generator,
    noise_lo: float = 0.005,
    noise_hi: float = 0.015,
    decimals: int = 3,
) -> tuple[list[dict], int]:
    g_mag = abs(float(meta["gravity_z"]))
    g_int = int(round(g_mag * 100.0))
    obs_list: list[dict] = []
    rejects = 0
    for obj in meta["objects"]:
        n_ld = float(obj["probe_normal_n"])
        dx_mm = float(obj["probe_dx_mm"])
        w_s, w_d, r1 = sample_strict_bounded_nondiv_str(float(obj["mass"]) * g_mag, [g_int], "weight", rng, noise_lo, noise_hi, decimals)
        fb_s, fb_d, r2 = sample_strict_bounded_nondiv_str(float(obj["friction"]) * n_ld, [int(round(n_ld * 100))], "breakaway", rng, noise_lo, noise_hi, decimals)
        fc_s, fc_d, r3 = sample_strict_bounded_nondiv_str(float(obj["stiffness"]) * (dx_mm / 1000.0), [int(round(dx_mm * 10))], "spring", rng, noise_lo, noise_hi, decimals)
        rejects += (r1 + r2 + r3)
        obs_list.append({
            "probe_normal_n": n_ld, "probe_dx_mm": dx_mm,
            "w_str": w_s, "fb_str": fb_s, "fc_str": fc_s,
            "w_delta": w_d, "fb_delta": fb_d, "fc_delta": fc_d,
        })
    return obs_list, rejects


def build_direct_obs_targets_v07(
    clean_canon_world: NuxelWorld,
    meta: dict,
    obs_list: list[dict],
    noncanon_seed: int,
) -> tuple[dict[str, str], list[dict[str, Any]]]:
    """Compute exact Decimal observed quotients q* ONCE and construct fair per-codec supervision targets (P0-4):
      - `full_decimal`: Decimal ROUND_HALF_EVEN rounded q*, canonicalized.
      - `full_decimal_noncanonical`: EXACT same Decimal world + deterministic `randomize_world_symmetries`.
      - `compact_json`: EXACT same Decimal world, JSON serialized.
      - `opaque_10bit`: quantized DIRECTLY from unrounded exact Decimal q* into 10-bit log-bins (NO intermediate Decimal rounding!).
    """
    w_dec = copy.deepcopy(clean_canon_world)
    w_direct = copy.deepcopy(clean_canon_world)
    g_mag = abs(float(w_dec.field.gravity_mps2[2]))
    dyn_dec = [b for b in w_dec.bodies if b.regime != "fixed"]
    dyn_dir = [b for b in w_direct.bodies if b.regime != "fixed"]
    used: set[int] = set()
    obs_quotients: list[dict[str, Any]] = []

    for b_dec, b_dir in zip(dyn_dec, dyn_dir):
        p0 = next(p for p in b_dec.nuxels if p.sign >= 0)
        best_i, best_d = 0, 1e9
        for i, item in enumerate(meta["objects"]):
            if i in used:
                continue
            d = (
                abs(p0.pos[0] - item["x"]) + abs(p0.pos[1] - item["y"])
                + (0.0 if b_dec.regime == item["regime"] else 10.0)
                + abs(b_dec.total_mass_belief().mean - item["mass"])
            )
            if d < best_d:
                best_d, best_i = d, i
        used.add(best_i)
        item = meta["objects"][best_i]
        obs = obs_list[best_i]
        n_ld = float(obs["probe_normal_n"])
        dx_mm = float(obs["probe_dx_mm"])
        dx_m = dx_mm / 1000.0

        d_m = Decimal(obs["w_str"]) / Decimal(f"{g_mag:.2f}")
        d_mu = Decimal(obs["fb_str"]) / Decimal(f"{n_ld:.2f}")
        d_k = Decimal(obs["fc_str"]) / Decimal(f"{dx_m:.4f}")
        d_y = Decimal(f"{float(item['yield_f']):.4f}")

        m_q = float(d_m.quantize(Decimal("0.01"), rounding=ROUND_HALF_EVEN))
        mu_q = float(d_mu.quantize(Decimal("0.01"), rounding=ROUND_HALF_EVEN))
        k_q = float(d_k.quantize(Decimal("1"), rounding=ROUND_HALF_EVEN))
        y_q = float(d_y.quantize(Decimal("0.1"), rounding=ROUND_HALF_EVEN))
        rel_m = float(item["rel_m"])

        # Decimal-rounded world (for FullDecimal Canon, NonCanon, CompactJSON)
        for p in b_dec.nuxels:
            if p.sign >= 0:
                p.belief.mass_kg = GaussianParam(m_q, max(0.0, m_q * rel_m))
            p.belief.friction = GaussianParam(mu_q, max(0.0, mu_q * 0.05))
            p.belief.stiffness_npm = GaussianParam(k_q, max(0.0, k_q * 0.05))
            p.belief.yield_force_n = GaussianParam(y_q, max(0.0, y_q * 0.15))

        # Direct unrounded q* world (for Opaque10 direct Q_10(q*) quantization!)
        m_star, mu_star, k_star = float(d_m), float(d_mu), float(d_k)
        for p in b_dir.nuxels:
            if p.sign >= 0:
                p.belief.mass_kg = GaussianParam(m_star, max(0.0, m_star * rel_m))
            p.belief.friction = GaussianParam(mu_star, max(0.0, mu_star * 0.05))
            p.belief.stiffness_npm = GaussianParam(k_star, max(0.0, k_star * 0.05))
            p.belief.yield_force_n = GaussianParam(y_q, max(0.0, y_q * 0.15))

        obs_quotients.append({
            "obj_idx": best_i, "body_id": b_dec.id,
            "w_str": obs["w_str"], "fb_str": obs["fb_str"], "fc_str": obs["fc_str"],
            "g_mag": g_mag, "probe_normal_n": n_ld, "probe_dx_mm": dx_mm,
            "d_m": str(d_m), "d_mu": str(d_mu), "d_k": str(d_k),
            "m_star": m_star, "mu_star": mu_star, "k_star": k_star,
            "m_q": m_q, "mu_q": mu_q, "k_q": k_q, "y_q": y_q,
        })

    w_dec_c = canonicalize_world(w_dec, rename_bodies=True, rename_nuxels=True, compute_diag=False, mode="closest_identity")
    w_dir_c = canonicalize_world(w_direct, rename_bodies=True, rename_nuxels=True, compute_diag=False, mode="closest_identity")
    w_nc = randomize_world_symmetries(w_dec_c, np.random.default_rng(noncanon_seed))

    targets = {
        "full_decimal": encode_world_codec(w_dec_c, "full_decimal", canonicalize=False),
        "full_decimal_noncanonical": encode_world_codec(w_nc, "full_decimal", canonicalize=False),
        "compact_json": encode_world_codec(w_dec_c, "compact_json", canonicalize=False),
        "opaque_10bit": encode_world_codec(w_dir_c, "opaque_10bit", canonicalize=False),
    }
    return targets, obs_quotients


def build_clean_targets_v07(clean_canon_world: NuxelWorld, noncanon_seed: int) -> dict[str, str]:
    w_nc = randomize_world_symmetries(clean_canon_world, np.random.default_rng(noncanon_seed))
    return {
        "full_decimal": encode_world_codec(clean_canon_world, "full_decimal", canonicalize=False),
        "full_decimal_noncanonical": encode_world_codec(w_nc, "full_decimal", canonicalize=False),
        "compact_json": encode_world_codec(clean_canon_world, "compact_json", canonicalize=False),
        "opaque_10bit": encode_world_codec(clean_canon_world, "opaque_10bit", canonicalize=False),
    }


# ==============================================================================
# 4. Axis 1/2 Balanced 240-World Text Superblock Generator (P0-10, G04, G05)
# ==============================================================================

# Exact 240-world superblock design:
# 6 archetypes x 2 gravity bands x 5 noise slots (1 clean4, 2 round2, 2 noisy15 = 20%/40%/40%)
# x 4 prompt slots (1 prompt_si, 1 prompt_derived_easy, 2 prompt_derived_hard = 25%/25%/50%) = 240!
_NOISE_SLOTS_5 = ("clean4", "round2", "round2", "noisy15", "noisy15")
_PROMPT_SLOTS_4 = ("prompt_si", "prompt_derived_easy", "prompt_derived_hard", "prompt_derived_hard")


def _text_slot_spec(global_idx: int, split: str) -> tuple[str, str, str, str]:
    """Deterministic stratified superblock assignment for slot `global_idx`."""
    g_bands = [s[0] for s in V04_GRAVITY_BANDS["train" if split == "train" else "test"]]
    block_pos = global_idx % 240
    # Deterministic per-superblock permutation of the 240 cells so prefixes inside a block stay well-mixed
    block_id = global_idx // 240
    perm = np.random.default_rng(stable_seed("v07_text_blk", split, block_id)).permutation(240)
    cell = int(perm[block_pos])
    arch_i = cell % 6
    cell //= 6
    g_i = cell % 2
    cell //= 2
    n_i = cell % 5
    p_i = cell // 5
    return ARCHETYPES[arch_i], g_bands[g_i], _NOISE_SLOTS_5[n_i], _PROMPT_SLOTS_4[p_i]


def _generate_one_text_slot_worker(task: tuple) -> dict:
    """Pure-CPU worker generating ONE verified Axis 1/2 world (sets OMP_NUM_THREADS=1 inside worker)."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    slot_idx, split, verify_mj, ban_sets, base_seed = task
    arch, g_band, obs_mode, prompt_mode = _text_slot_spec(slot_idx, split)
    rec_id = f"v07_{split}_{slot_idx:05d}"
    rng = np.random.default_rng(stable_seed(base_seed, split, slot_idx))
    nc_seed = stable_seed("v07_nc", split, slot_idx)
    verifier = None
    if verify_mj:
        from .bridges.mujoco_bridge import MuJoCoVerifier
        verifier = MuJoCoVerifier()

    dx_pool = V05_NOISY_TRAIN_DX_MM if split == "train" else (1.2, 2.0)
    n_bands = V04_NORMAL_LOAD_BANDS["train" if split == "train" else "test"]
    attempts = mj_rej = ban_rej = nondiv_rej = 0

    while True:
        attempts += 1
        raw_w, meta = sample_procedural_world_v04(rng, arch, split=split, gravity_band_override=g_band)
        # Enforce strict elastic probes using v0.5 noisy-train dx pool (excludes 0.5/1.0 & all test dx!)
        elastic_ok = True
        for obj in meta["objects"]:
            try:
                n_ld, dx_mm = _sample_elastic_probe(rng, n_bands, dx_pool, obj["stiffness"], obj["yield_f"])
            except ValueError:
                elastic_ok = False
                break
            obj["probe_normal_n"] = n_ld
            obj["probe_dx_mm"] = dx_mm
        if not elastic_ok:
            continue

        cw = canonicalize_world(raw_w, rename_bodies=True, rename_nuxels=True, compute_diag=False, mode="closest_identity")
        style = 2 if split != "train" else int(rng.integers(2))
        meta["prompt_style"] = style

        # Generate serialized observations according to obs_mode
        if obs_mode == "clean4":
            obs_list = _make_clean_obs_list(meta, decimals=4)
        elif obs_mode == "round2":
            obs_list = _make_clean_obs_list(meta, decimals=2)
        else:
            obs_list, r_nd = make_strict_noisy_obs_list(meta, rng, noise_lo=0.005, noise_hi=0.015, decimals=3)
            nondiv_rej += r_nd

        hard_targets, obs_q = build_direct_obs_targets_v07(cw, meta, obs_list, noncanon_seed=nc_seed)
        # Tier-3 analytical ban-set check on training split (all Hard modes: clean4/round2/noisy15!)
        if split == "train" and ban_sets is not None:
            is_banned, _ = check_obs_hits_analytical_ban(obs_q, ban_sets)
            if is_banned:
                ban_rej += 1
                continue

        if verifier is not None:
            res = verifier.verify_rollout(cw, duration_s=0.30)
            if not (res["passed"] and res.get("rest_stable", True)):
                mj_rej += 1
                continue

        clean_targets = build_clean_targets_v07(cw, noncanon_seed=nc_seed)
        nuxir_json = cw.to_nuxir("json", include_diagnostics=False)
        wh = hashlib.sha256(nuxir_json.encode("utf-8")).hexdigest()[:16]

        # Build the single active prompt + matched target per codec (clean for SI/Easy, direct obs for Hard!)
        if prompt_mode == "prompt_si":
            active_prompt = describe_world_prompt_v04(cw, meta, mode="si", style=style)
            active_targets = clean_targets
        elif prompt_mode == "prompt_derived_easy":
            active_prompt = describe_world_prompt_v04(cw, meta, mode="derived_easy", style=style)
            active_targets = clean_targets
        else:
            active_prompt = describe_derived_hard_from_obs(meta, obs_list, style=style)
            active_targets = hard_targets

        return {
            "id": rec_id,
            "slot_idx": slot_idx,
            "split": split,
            "world_hash": wh,
            "canonical_nuxir_sha256": sha256_text(nuxir_json),
            "archetype": arch,
            "gravity_band": g_band,
            "obs_mode": obs_mode,
            "prompt_mode": prompt_mode,
            "meta": meta,
            "nuxir_json": nuxir_json,
            "obs_measurements": obs_list,
            "obs_quotients": obs_q,
            "prompt": active_prompt,
            "prompt_derived_hard": describe_derived_hard_from_obs(meta, obs_list, style=style),
            "targets": active_targets,
            "hard_targets": hard_targets,
            "clean_targets": clean_targets,
            "_stats": {"attempts": attempts, "mj_rej": mj_rej, "ban_rej": ban_rej, "nondiv_rej": nondiv_rej},
        }


def generate_v07_text_corpus(
    n_samples: int,
    split: str = "train",
    seed: int = 70100,
    verify_with_mujoco: bool = True,
    exclude_canonical_shas: set[str] | None = None,
    n_workers: int = 16,
) -> tuple[list[dict], dict[str, Any]]:
    """Generate strictly balanced 240-world-superblock Axis 1/2 corpus with Tier-3 analytical ban-set."""
    t0 = time.perf_counter()
    ban_sets = build_analytical_test_ban_sets() if split == "train" else None
    seen_shas = set(exclude_canonical_shas or ())

    tasks = [(i, split, verify_with_mujoco, ban_sets, seed) for i in range(n_samples)]
    if n_workers > 1:
        with ProcessPoolExecutor(max_workers=int(n_workers)) as pool:
            raw_recs = list(pool.map(_generate_one_text_slot_worker, tasks, chunksize=32))
    else:
        raw_recs = [_generate_one_text_slot_worker(t) for t in tasks]

    # Deduplicate any hash collision deterministically by re-rolling colliding slots
    records: list[dict] = []
    dup_rerolls = 0
    tot_attempts = tot_mj = tot_ban = tot_nd = 0
    ban_by_stratum: dict[str, int] = {}
    max_realized_noise_pct = 0.0

    for rec in raw_recs:
        st = rec.pop("_stats")
        tot_attempts += st["attempts"]
        tot_mj += st["mj_rej"]
        tot_ban += st["ban_rej"]
        tot_nd += st["nondiv_rej"]
        sk = f"{rec['archetype']}|{rec['gravity_band']}|{rec['obs_mode']}"
        ban_by_stratum[sk] = ban_by_stratum.get(sk, 0) + st["ban_rej"]

        reroll_k = 0
        while rec["canonical_nuxir_sha256"] in seen_shas:
            dup_rerolls += 1
            reroll_k += 1
            rec = _generate_one_text_slot_worker((rec["slot_idx"], split, verify_with_mujoco, ban_sets, seed + 1000003 * reroll_k))
            st2 = rec.pop("_stats")
            tot_attempts += st2["attempts"]
            tot_mj += st2["mj_rej"]
            tot_ban += st2["ban_rej"]
            tot_nd += st2["nondiv_rej"]

        seen_shas.add(rec["canonical_nuxir_sha256"])
        if rec["obs_mode"] == "noisy15":
            for o in rec["obs_measurements"]:
                for dk in ("w_delta", "fb_delta", "fc_delta"):
                    max_realized_noise_pct = max(max_realized_noise_pct, 100.0 * abs(float(o[dk])))
        records.append(rec)

    elapsed = max(time.perf_counter() - t0, 1e-9)
    stats = {
        "split": split,
        "n_samples": len(records),
        "attempts": tot_attempts,
        "mujoco_rejected": tot_mj,
        "analytical_ban_rejected": tot_ban,
        "analytical_ban_rate_pct": round(100.0 * tot_ban / max(tot_attempts, 1), 3),
        "analytical_ban_by_stratum": ban_by_stratum,
        "nondiv_rejected": tot_nd,
        "dup_rerolls": dup_rerolls,
        "max_realized_noisy15_pct": round(max_realized_noise_pct, 5),
        "elapsed_s": round(elapsed, 2),
        "worlds_per_sec": round(len(records) / elapsed, 2),
    }
    return records, stats


# ==============================================================================
# 5. Axis 3 Balanced 24-World MM Superblock Generator + Wall In-Support 20 + G06
# ==============================================================================

def _mm_slot_spec(global_idx: int, split: str) -> tuple[str, str, str]:
    """Exact 24-world balanced MM superblock: 6 families x 2 gravity bands x 2 prompt modes (SI/Hard) = 24."""
    g_bands = [s[0] for s in V04_GRAVITY_BANDS["train" if split == "train" else "test"]]
    block_id = global_idx // 24
    block_pos = global_idx % 24
    perm = np.random.default_rng(stable_seed("v07_mm_blk", split, block_id)).permutation(24)
    cell = int(perm[block_pos])
    fam_i = cell % 6
    cell //= 6
    g_i = cell % 2
    p_i = cell // 2
    return MM_FAMILIES[fam_i], g_bands[g_i], ("prompt_mm_si" if p_i == 0 else "prompt_mm_hard")


def _generate_one_mm_slot_worker(task: tuple) -> dict:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    slot_idx, split, verify_mj, base_seed = task
    fam, g_band, prompt_mode = _mm_slot_spec(slot_idx, split)
    rec_id = f"v07_mm_{split}_{slot_idx:05d}"
    rng = np.random.default_rng(stable_seed(base_seed, split, slot_idx))
    verifier = None
    if verify_mj:
        from .bridges.mujoco_bridge import MuJoCoVerifier
        verifier = MuJoCoVerifier()

    attempts = rej = 0
    while True:
        attempts += 1
        w, meta = sample_decorrelated_mm_world(rng, fam, split=split, gravity_band_override=g_band)
        if any(not all(is_probe_strictly_elastic(o["stiffness"], o["yield_f"], o["probe_normal_n"], o["probe_dx_mm"])) for o in meta["objects"]):
            rej += 1
            continue
        cw = canonicalize_world(w, rename_bodies=True, rename_nuxels=True, compute_diag=False, mode="closest_identity")
        if verifier is not None:
            res = verifier.verify_rollout(cw, duration_s=0.30)
            if not (res["passed"] and res.get("rest_stable", True)):
                rej += 1
                continue
        nuxir_json = cw.to_nuxir("json", include_diagnostics=False)
        wh = hashlib.sha256(nuxir_json.encode("utf-8")).hexdigest()[:16]
        p_si = describe_mm_prompt(meta, mode="mm_si")
        p_hard = describe_mm_prompt(meta, mode="mm_hard")
        assert len(audit_mm_prompt_zero_geom_leak(p_si)) == 0
        assert len(audit_mm_prompt_zero_geom_leak(p_hard)) == 0
        targets = {
            "full_decimal": encode_world_codec(cw, "full_decimal", canonicalize=False),
            "compact_json": encode_world_codec(cw, "compact_json", canonicalize=False),
            "opaque_10bit": encode_world_codec(cw, "opaque_10bit", canonicalize=False),
        }
        return {
            "id": rec_id,
            "slot_idx": slot_idx,
            "split": split,
            "world_hash": wh,
            "canonical_nuxir_sha256": sha256_text(nuxir_json),
            "archetype": fam,
            "gravity_band": g_band,
            "prompt_mode": prompt_mode,
            "nuxir_json": nuxir_json,
            "meta": meta,
            "prompt_mm_si": p_si,
            "prompt_mm_hard": p_hard,
            "prompt": p_si if prompt_mode == "prompt_mm_si" else p_hard,
            "targets": targets,
            "_stats": {"attempts": attempts, "rejected": rej},
        }


def generate_v07_mm_corpus(
    n_samples: int,
    split: str = "train",
    seed: int = 70300,
    verify_with_mujoco: bool = True,
    exclude_canonical_shas: set[str] | None = None,
    n_workers: int = 16,
) -> tuple[list[dict], dict[str, Any]]:
    t0 = time.perf_counter()
    seen_shas = set(exclude_canonical_shas or ())
    tasks = [(i, split, verify_with_mujoco, seed) for i in range(n_samples)]
    if n_workers > 1:
        with ProcessPoolExecutor(max_workers=int(n_workers)) as pool:
            raw_recs = list(pool.map(_generate_one_mm_slot_worker, tasks, chunksize=32))
    else:
        raw_recs = [_generate_one_mm_slot_worker(t) for t in tasks]

    records: list[dict] = []
    tot_att = tot_rej = dup_rerolls = 0
    for rec in raw_recs:
        st = rec.pop("_stats")
        tot_att += st["attempts"]
        tot_rej += st["rejected"]
        rk = 0
        while rec["canonical_nuxir_sha256"] in seen_shas:
            dup_rerolls += 1
            rk += 1
            rec = _generate_one_mm_slot_worker((rec["slot_idx"], split, verify_with_mujoco, seed + 1000033 * rk))
            st2 = rec.pop("_stats")
            tot_att += st2["attempts"]
            tot_rej += st2["rejected"]
        seen_shas.add(rec["canonical_nuxir_sha256"])
        records.append(rec)

    elapsed = max(time.perf_counter() - t0, 1e-9)
    return records, {
        "split": split, "n_samples": len(records), "attempts": tot_att,
        "rejected": tot_rej, "dup_rerolls": dup_rerolls,
        "elapsed_s": round(elapsed, 2), "worlds_per_sec": round(len(records) / elapsed, 2),
    }


def generate_v07_wall_insupport_20(seed: int = 70399, verify_with_mujoco: bool = True) -> list[dict]:
    """20 balanced (10 fwd / 10 rev) byte-identical-text hollow pairs strictly INSIDE training wall support [8, 14] mm (P1-10):
    thin=8mm vs thick=13mm (Δw=5mm, strictly inside [8,14]mm) isolating visual wall perception from OOD numeric extrapolation!
    """
    verifier = None
    if verify_with_mujoco:
        from .bridges.mujoco_bridge import MuJoCoVerifier
        verifier = MuJoCoVerifier()

    rng = np.random.default_rng(seed)
    records: list[dict] = []

    def _u(lo, hi, dec=2):
        return float(np.round(rng.uniform(lo, hi), dec))

    for i in range(20):
        rev = (i >= 10)
        g_band, g_lo, g_hi = V04_GRAVITY_BANDS["test"][i % 2]
        reg = "rigid" if i % 2 == 0 else "elastoplastic"
        color = str(MM_COLOR_NAMES[i % len(MM_COLOR_NAMES)])
        is_bowl = ((i % 10) >= 5)
        shape = "hollow_bowl" if is_bowl else "hollow_cup"
        w_thin, w_thick = 0.008, 0.013  # strictly inside training [0.008, 0.014] m!
        while True:
            g_mag = round(int(rng.integers(g_lo, g_hi + 1)) * 0.01, 2)
            tx, ty, tz = _u(0.58, 0.78, 2), _u(0.52, 0.70, 2), 0.05
            mat = _sample_mm_material(rng, "test", g_mag)
            x, y = _u(-0.16, 0.16), _u(-0.14, 0.14)
            r = _u(0.064, 0.078, 3) if is_bowl else _u(0.050, 0.060, 3)
            h = _u(0.044, 0.054, 3) if is_bowl else _u(0.054, 0.070, 3)
            field_obj = PhysicsField(scale_ref_m=0.10, mass_ref_kg=0.50, gravity_mps2=(0.0, 0.0, -g_mag))
            b_th, m_th = _make_hollow_obj("obj0", reg, shape, (x, y), r, h, w_thin, mat, color)
            b_tk, m_tk = _make_hollow_obj("obj0", reg, shape, (x, y), r, h, w_thick, mat, color)
            w_th = canonicalize_world(NuxelWorld(field=field_obj, bodies=[_table_body(tx, ty, tz), b_th]), True, True)
            w_tk = canonicalize_world(NuxelWorld(field=copy.deepcopy(field_obj), bodies=[_table_body(tx, ty, tz), b_tk]), True, True)
            if verifier is not None:
                ra = verifier.verify_rollout(w_th, duration_s=0.30)
                rb = verifier.verify_rollout(w_tk, duration_s=0.30)
                if not (ra["passed"] and ra.get("rest_stable", True) and rb["passed"] and rb.get("rest_stable", True)):
                    continue
            break

        base_meta = {
            "gravity_key": g_band, "gravity_band": g_band, "gravity_name": f"World(g={g_mag:.2f})",
            "gravity_z": -g_mag, "scale_ref_m": 0.10, "table_size": [tx, ty, tz], "table_half_size": [tx, ty, tz],
            "prompt_order": [0],
        }
        pid = f"v07_win_{i:02d}"
        pair_spec = [("thick", w_tk, m_tk), ("thin", w_th, m_th)] if rev else [("thin", w_th, m_th), ("thick", w_tk, m_tk)]
        arms = []
        for arm_lbl, (role, w_arm, m_arm) in zip(("A", "B"), pair_spec):
            meta_arm = {**base_meta, "archetype": shape, "objects": [m_arm]}
            pj = w_arm.to_nuxir("json", include_diagnostics=False)
            p_si = describe_mm_prompt(meta_arm, mode="mm_si")
            p_hard = describe_mm_prompt(meta_arm, mode="mm_hard")
            assert len(audit_mm_prompt_zero_geom_leak(p_si)) == 0
            arms.append({
                "id": f"{pid}_{arm_lbl}",
                "split": "wall_insupport_20",
                "world_hash": hashlib.sha256(pj.encode("utf-8")).hexdigest()[:16],
                "canonical_nuxir_sha256": sha256_text(pj),
                "archetype": shape,
                "gravity_band": g_band,
                "cf_pair_id": pid,
                "cf_type": "vis_cf_wall_insupport",
                "cf_arm": arm_lbl,
                "cf_role": role,
                "cf_orientation": "rev" if rev else "fwd",
                "nuxir_json": pj,
                "meta": meta_arm,
                "prompt_mm_si": p_si,
                "prompt_mm_hard": p_hard,
                "prompt_mm_si_sha256": sha256_text(p_si),
                "prompt_mm_hard_sha256": sha256_text(p_hard),
                "targets": {
                    "full_decimal": encode_world_codec(w_arm, "full_decimal", canonicalize=False),
                    "compact_json": encode_world_codec(w_arm, "compact_json", canonicalize=False),
                    "opaque_10bit": encode_world_codec(w_arm, "opaque_10bit", canonicalize=False),
                },
            })
        assert arms[0]["prompt_mm_si_sha256"] == arms[1]["prompt_mm_si_sha256"]
        assert arms[0]["prompt_mm_hard_sha256"] == arms[1]["prompt_mm_hard_sha256"]
        records.extend(arms)
    return records


def audit_mm_camera_projections_v07(records: list[dict], u_res: int = 28, v_res: int = 18) -> dict[str, Any]:
    """Gate G06 unified-resolution (28x18 matching Blender renderer, P2-8) analytical camera audit (P0-12):
    - View 1 (oblique_full): asserts 0 table clips AND 0 dynamic-object clips.
    - View 2 (topdown_zoom): asserts 0 dynamic-object clips (table extends past [-0.5, +0.5]m by design).
    """
    v1_table_clips = v1_dyn_clips = v2_dyn_clips = 0
    dyn_areas_v2: list[float] = []
    wall_px_v2: list[float] = []
    cam1, cam2 = MM_CAMERAS["oblique_full"], MM_CAMERAS["topdown_zoom"]
    _, _, f2, _ = _camera_matrices(cam2)

    for r in records:
        w = NuxelWorld.from_nuxir(r["nuxir_json"], fmt="json")
        tc1 = dc1 = dc2 = False
        for b in w.bodies:
            for p in b.nuxels:
                if p.sign < 0:
                    continue
                verts, _ = superquadric_mesh_arrays(p, u_res=u_res, v_res=v_res)
                uv1 = project_world_points(verts, cam1)
                out1 = bool(np.any(uv1 < 2.0) or np.any(uv1 > cam1["res"] - 2.0))
                if b.regime == "fixed":
                    if out1:
                        tc1 = True
                else:
                    if out1:
                        dc1 = True
                    uv2 = project_world_points(verts, cam2)
                    if bool(np.any(uv2 < 2.0) or np.any(uv2 > cam2["res"] - 2.0)):
                        dc2 = True
                    dyn_areas_v2.append(float((np.max(uv2[:, 0]) - np.min(uv2[:, 0])) * (np.max(uv2[:, 1]) - np.min(uv2[:, 1]))))
        v1_table_clips += int(tc1)
        v1_dyn_clips += int(dc1)
        v2_dyn_clips += int(dc2)
        for o in r["meta"]["objects"]:
            if o.get("hollow"):
                z_rim = float(o["z"]) + float(o["sz"])
                depth_rim = float(cam2["loc"][2]) - z_rim
                wall_px_v2.append(float(o["wall"]) * (f2 / max(depth_rim, 1e-6)))

    return {
        "mesh_resolution": [u_res, v_res],
        "n_worlds_audited": len(records),
        "view1_table_clipped_worlds": v1_table_clips,
        "view1_dyn_clipped_worlds": v1_dyn_clips,
        "view2_dyn_clipped_worlds": v2_dyn_clips,
        "view2_table_crop_expected_by_design": True,
        "view2_min_dyn_bbox_px2": round(float(np.min(dyn_areas_v2)), 1) if dyn_areas_v2 else 0.0,
        "view2_mean_dyn_bbox_px2": round(float(np.mean(dyn_areas_v2)), 1) if dyn_areas_v2 else 0.0,
        "view2_min_wall_px": round(float(np.min(wall_px_v2)), 2) if wall_px_v2 else 0.0,
        "view2_mean_wall_px": round(float(np.mean(wall_px_v2)), 2) if wall_px_v2 else 0.0,
    }


# ==============================================================================
# 6. Axis 4 Multi-Object Cluttered Scene Generator (K = 1, 2, 4, 6, 8; P0-7/8)
# ==============================================================================

_CARDINAL_DIRS = (
    ("+X", np.array([1.0, 0.0, 0.0])),
    ("-X", np.array([-1.0, 0.0, 0.0])),
    ("+Y", np.array([0.0, 1.0, 0.0])),
    ("-Y", np.array([0.0, -1.0, 0.0])),
)


def _find_clear_slide_axis(
    unit_idx: int,
    units: list[dict[str, Any]],
    tx: float,
    ty: float,
    slide_clear_m: float = 0.14,
    margin_m: float = 0.03,
) -> str | None:
    """Return a cardinal axis (+X/-X/+Y/-Y) with >= slide_clear_m obstacle-free tabletop corridor, or None."""
    u = units[unit_idx]
    cx, cy, hx, hy = u["x"], u["y"], u["hx"], u["hy"]
    for name, vec in _CARDINAL_DIRS:
        dx, dy = float(vec[0]), float(vec[1])
        # Swept AABB of moving unit along cardinal direction
        x_lo = min(cx - hx, cx + dx * slide_clear_m - hx)
        x_hi = max(cx + hx, cx + dx * slide_clear_m + hx)
        y_lo = min(cy - hy, cy + dy * slide_clear_m - hy)
        y_hi = max(cy + hy, cy + dy * slide_clear_m + hy)
        if x_lo < -tx + margin_m or x_hi > tx - margin_m or y_lo < -ty + margin_m or y_hi > ty - margin_m:
            continue
        blocked = False
        for j, other in enumerate(units):
            if j == unit_idx:
                continue
            # Also block drawer +X travel corridor!
            ox_lo = other["x"] - other["hx"] - 0.02
            ox_hi = other["x"] + other["hx"] + (other.get("rail_limit", 0.0) if other.get("is_drawer") else 0.0) + 0.02
            oy_lo = other["y"] - other["hy"] - 0.02
            oy_hi = other["y"] + other["hy"] + 0.02
            if not (x_hi < ox_lo or x_lo > ox_hi or y_hi < oy_lo or y_lo > oy_hi):
                blocked = True
                break
        if not blocked:
            return name
    return None


def describe_multiobj_prompt_v07(world: NuxelWorld, meta: dict, mode: str = "si", style: int = 0) -> str:
    """Unambiguous multi-object prompt naming every object_id explicitly (supports multiple independent stacks!)."""
    g_val = float(world.field.gravity_mps2[2])
    g_mag = abs(g_val)
    l_ref = float(world.field.scale_ref_m)
    tx, ty, tz = meta["table_half_size"]
    lines = []

    for item in meta["objects"]:
        oid = item["object_id"]
        if mode == "si":
            s = (
                f"{oid} {item['kind']} ({item['regime']}) at xy=({item['x']:.2f},{item['y']:.2f})m"
                f", half-size=({item['sx']:.3f},{item['sy']:.3f},{item['sz']:.3f})m"
                f", mass={item['mass']:.2f}kg (unc={item['rel_m']:.2f})"
                f", friction={item['friction']:.2f}, stiffness={item['stiffness']:.0f}N/m"
                f", yield={item['yield_f']:.1f}N"
            )
            if item.get("hollow"):
                s += f", hollow cavity wall={item['wall']:.3f}m"
            if item.get("support_id") and item["support_id"] != "table":
                s += f", stacked atop {item['support_id']}"
            if item.get("joint"):
                j = item["joint"]
                s += f", prismatic +X rail limit={j['limit']:.2f}m static_fric={j['fric']:.1f}N damp={j['damp']:.1f}"
        else:
            n_ld = float(item["probe_normal_n"])
            dx_mm = float(item["probe_dx_mm"])
            w_s = f"{float(item['mass']) * g_mag:.4f}"
            fb_s = f"{float(item['friction']) * n_ld:.4f}"
            fc_s = f"{float(item['stiffness']) * (dx_mm / 1000.0):.4f}"
            yf_mn = int(round(float(item["yield_f"]) * 1000.0))
            rel_pct = int(round(float(item["rel_m"]) * 100.0))
            s = (
                f"{oid} {item['kind']} ({item['regime']}) at xy=({int(round(item['x']*100))},{int(round(item['y']*100))})cm"
                f", full_dims=({item['sx']*200:.1f}x{item['sy']*200:.1f}x{item['sz']*200:.1f})cm"
                f", weight={w_s}N (mass_unc={rel_pct}%)"
                f", breakaway_at_{n_ld:.2f}N={fb_s}N, spring_at_{dx_mm:.1f}mm={fc_s}N"
                f", crush_limit={yf_mn}mN"
            )
            if item.get("hollow"):
                s += f", hollow wall={int(round(item['wall']*1000))}mm"
            if item.get("support_id") and item["support_id"] != "table":
                s += f", resting atop {item['support_id']}"
            if item.get("joint"):
                j = item["joint"]
                s += (
                    f", prismatic +X rail travel={j['limit']*100:.0f}cm"
                    f" static_fric={int(round(j['fric']*1000))}mN damp={int(round(j['damp']*1000))}mN*s/m"
                )
        lines.append(s)

    if mode == "si":
        if style == 0:
            return (
                f"Generate the Nuxel world specification directly (no Blender).\n"
                f"Environment: downward gravity gz={g_val:.2f} m/s^2, L_ref={l_ref:.2f} m.\n"
                f"Fixed table half-size=({tx:.2f},{ty:.2f},{tz:.2f})m with top at z=0.\n"
                f"Dynamic objects ({len(lines)} bodies):\n- " + "\n- ".join(lines)
            )
        if style == 1:
            return (
                f"Directly emit the Nuxel representation for this {len(lines)}-body scene:\n"
                f"Field: gz={g_val:.2f} m/s^2, scale_ref={l_ref:.2f}m. Table top z=0, half-extents ({tx:.2f},{ty:.2f},{tz:.2f})m.\n"
                f"Objects:\n* " + "\n* ".join(lines)
            )
        return (
            f"Compile the following {len(lines)}-body physical world specification straight into Nuxel format:\n"
            f"Gravity field gz={g_val:.2f} m/s^2, scale_ref={l_ref:.2f}m.\n"
            f"Support surface: fixed table half-extents ({tx:.2f},{ty:.2f},{tz:.2f})m, top surface z=0.\n"
            f"Entities to instantiate:\n" + "\n".join(f"{k+1}) {ln}" for k, ln in enumerate(lines))
        )
    else:
        t_cm = (tx * 200.0, ty * 200.0, tz * 200.0)
        if style == 0:
            return (
                f"Generate the Nuxel world specification directly (no Blender).\n"
                f"Environment: downward gravity |g|={g_mag:.2f} m/s^2, scale_ref={l_ref*100:.0f} cm.\n"
                f"Fixed table full_dims=({t_cm[0]:.0f}x{t_cm[1]:.0f}x{t_cm[2]:.0f})cm with top surface at z=0.\n"
                f"Measured dynamic objects ({len(lines)} bodies):\n- " + "\n- ".join(lines)
            )
        if style == 1:
            return (
                f"Directly emit the Nuxel representation for this {len(lines)}-body scene:\n"
                f"Field: downward |g|={g_mag:.2f} m/s^2, L_ref={l_ref*100:.0f}cm. Table top z=0, full dimensions ({t_cm[0]:.0f}x{t_cm[1]:.0f}x{t_cm[2]:.0f})cm.\n"
                f"Measured objects:\n* " + "\n* ".join(lines)
            )
        return (
            f"Compile the following {len(lines)}-body physical world specification straight into Nuxel format:\n"
            f"Downward gravity |g|={g_mag:.2f} m/s^2, scale_ref={l_ref*100:.0f}cm.\n"
            f"Support surface: fixed table total dimensions ({t_cm[0]:.0f}x{t_cm[1]:.0f}x{t_cm[2]:.0f})cm, top surface z=0.\n"
            f"Measured entities to instantiate:\n" + "\n".join(f"{k+1}) {ln}" for k, ln in enumerate(lines))
        )


def _sample_multiobj_world_v07(
    rng: np.random.Generator,
    k_bodies: int,
    split: str,
    g_band: str,
) -> tuple[NuxelWorld, dict[str, Any]] | None:
    """Sample a collision-free K-dynamic-body tabletop world with explicit object_id/support_id DAG and clear slide axes."""
    b_cfg = MATERIAL_BANDS["train" if split == "train" else "test"]
    g_specs = V04_GRAVITY_BANDS["train" if split == "train" else "test"]
    _, g_lo, g_hi = next(s for s in g_specs if s[0] == g_band)
    g_mag = round(int(rng.integers(g_lo, g_hi + 1)) * 0.01, 2)
    n_bands = V04_NORMAL_LOAD_BANDS["train" if split == "train" else "test"]
    dx_pool = V05_NOISY_TRAIN_DX_MM if split == "train" else (1.2, 2.0)

    def _u(lo, hi, dec=2):
        return float(np.round(rng.uniform(lo, hi), dec))

    # Larger tabletop for K >= 6 so all K=8 bodies have obstacle-free slide axes and >=3.5 cm AABB clearance!
    tx = _u(0.76, 0.90, 2) if k_bodies >= 6 else _u(0.66, 0.84, 2)
    ty = _u(0.68, 0.82, 2) if k_bodies >= 6 else _u(0.58, 0.74, 2)
    tz = 0.05

    # Partition K dynamic bodies into placement units (stacked_pair = 2 bodies; others = 1 body; at most 1 drawer!)
    unit_types: list[str] = []
    rem = int(k_bodies)
    has_drawer = False
    n_stacks = 0
    max_stacks = 2 if k_bodies >= 6 else (1 if k_bodies >= 2 else 0)
    while rem > 0:
        if rem >= 2 and n_stacks < max_stacks and float(rng.random()) < 0.30:
            unit_types.append("stacked_pair")
            n_stacks += 1
            rem -= 2
        elif (not has_drawer) and k_bodies >= 2 and float(rng.random()) < 0.20:
            unit_types.append("sliding_drawer")
            has_drawer = True
            rem -= 1
        else:
            unit_types.append(str(rng.choice(["rigid_block", "solid_cyl", "hollow_cup", "hollow_bowl"])))
            rem -= 1

    # Collision-free 2D placement of units (>= 3.5 cm AABB gap, >= 4 cm table margin)
    placed_units: list[dict[str, Any]] = []
    for ut in unit_types:
        if ut == "stacked_pair":
            hx, hy = _u(0.068, 0.082, 3), _u(0.060, 0.072, 3)
            rail_lim = 0.0
        elif ut == "sliding_drawer":
            hx, hy = _u(0.082, 0.105, 3), _u(0.072, 0.092, 3)
            rail_lim = _u(0.18, 0.28, 2)
        elif ut == "hollow_bowl":
            hx = hy = _u(0.056, 0.070, 3)
            rail_lim = 0.0
        elif ut == "hollow_cup":
            hx = hy = _u(0.042, 0.054, 3)
            rail_lim = 0.0
        else:
            hx = _u(0.044, 0.062, 3)
            hy = hx if ut == "solid_cyl" else _u(0.042, hx, 3)
            rail_lim = 0.0

        placed = False
        for _ in range(180):
            x_min = -tx + hx + 0.05
            x_max = tx - hx - rail_lim - 0.05
            y_min = -ty + hy + 0.05
            y_max = ty - hy - 0.05
            if x_min >= x_max or y_min >= y_max:
                return None
            cx = _u(x_min, x_max, 2)
            cy = _u(y_min, y_max, 2)
            # Check pairwise AABB gap >= 0.035 m (including drawer rail corridor!)
            ok = True
            c_xlo, c_xhi = cx - hx, cx + hx + rail_lim
            c_ylo, c_yhi = cy - hy, cy + hy
            for pu in placed_units:
                p_xlo, p_xhi = pu["x"] - pu["hx"], pu["x"] + pu["hx"] + pu["rail_limit"]
                p_ylo, p_yhi = pu["y"] - pu["hy"], pu["y"] + pu["hy"]
                gap_x = max(c_xlo - p_xhi, p_xlo - c_xhi)
                gap_y = max(c_ylo - p_yhi, p_ylo - c_yhi)
                if max(gap_x, gap_y) < 0.040:
                    ok = False
                    break
            if ok:
                placed_units.append({
                    "type": ut, "x": cx, "y": cy, "hx": hx, "hy": hy,
                    "is_drawer": ut == "sliding_drawer", "rail_limit": rail_lim,
                })
                placed = True
                break
        if not placed:
            return None

    # Pre-verify obstacle-free cardinal slide axis for EVERY standalone free body (R2-P0-3!)
    for ui, u in enumerate(placed_units):
        if u["type"] not in ("stacked_pair", "sliding_drawer"):
            ax = _find_clear_slide_axis(ui, placed_units, tx, ty, slide_clear_m=0.14)
            if ax is None:
                return None
            u["slide_axis"] = ax

    # Instantiate bodies, explicit object_ids, support_ids, and safe elastic probes!
    field_obj = PhysicsField(scale_ref_m=0.10, mass_ref_kg=0.50, gravity_mps2=(0.0, 0.0, -g_mag))
    bodies: list[NuxelBody] = [_table_body(tx, ty, tz)]
    interactions: list = []
    obj_meta: list[dict[str, Any]] = []
    oid_counter = 0

    def _safe_mat(is_cup: bool = False) -> dict | None:
        m = _sample_disjoint_bands(rng, b_cfg["cup_mass"] if is_cup else b_cfg["rigid_mass"], 2)
        mu = _sample_disjoint_bands(rng, b_cfg["friction"], 2)
        k = _sample_disjoint_bands(rng, b_cfg["stiffness"], 0)
        # Ensure yield safely survives lift (1.45*m*g) & slide/drop impacts in MuJoCo!
        min_yf = max(1.65 * m * g_mag + 0.8, 4.2)
        y_pool = b_cfg["cup_yield"] if is_cup else b_cfg["rigid_yield"]
        eff_y = tuple((max(lo, round(min_yf, 1)), hi) for lo, hi in y_pool if hi >= max(lo, round(min_yf, 1)))
        if not eff_y:
            eff_y = tuple((max(lo, round(min_yf, 1)), hi) for lo, hi in b_cfg["rigid_yield"] if hi >= max(lo, round(min_yf, 1)))
        if not eff_y:
            return None
        yf = _sample_disjoint_bands(rng, eff_y, 1)
        try:
            n_ld, dx_mm = _sample_elastic_probe(rng, n_bands, dx_pool, k, yf)
        except ValueError:
            return None
        rel_m = _u(0.10, 0.30, 2)
        return {"mass": m, "rel_m": rel_m, "friction": mu, "stiffness": k, "yield_f": yf, "probe_normal_n": n_ld, "probe_dx_mm": dx_mm}

    for u in placed_units:
        ut = u["type"]
        cx, cy, hx, hy = u["x"], u["y"], u["hx"], u["hy"]
        if ut == "stacked_pair":
            m1 = _safe_mat(is_cup=False)
            m2 = _safe_mat(is_cup=True)
            if m1 is None or m2 is None:
                return None
            sz1 = _u(0.038, 0.050, 3)
            sx2, sy2, sz2 = _u(0.038, min(0.052, hx - 0.015), 3), _u(0.034, min(0.044, hy - 0.015), 3), _u(0.032, 0.044, 3)
            oid1 = f"obj{oid_counter}"; oid_counter += 1
            oid2 = f"obj{oid_counter}"; oid_counter += 1
            z1 = round(sz1 + 0.001, 4)
            z2 = round(2.0 * sz1 + sz2 + 0.002, 4)
            bodies.append(NuxelBody(oid1, "rigid", [
                Nuxel("p0", [cx, cy, z1], [1, 0, 0, 0], [hx, hy, sz1], [0.18, 0.18],
                      belief=_make_belief(m1["mass"], m1["friction"], m1["stiffness"], m1["yield_f"], rel_m=m1["rel_m"]))
            ]))
            bodies.append(NuxelBody(oid2, "rigid", [
                Nuxel("p0", [cx, cy, z2], [1, 0, 0, 0], [sx2, sy2, sz2], [0.18, 0.18],
                      belief=_make_belief(m2["mass"], m2["friction"], m2["stiffness"], m2["yield_f"], rel_m=m2["rel_m"]))
            ]))
            obj_meta.append({
                "object_id": oid1, "kind": "base_box", "regime": "rigid", "role": "stack_base",
                "support_id": "table", "supported_child_id": oid2,
                "x": cx, "y": cy, "z": z1, "sx": hx, "sy": hy, "sz": sz1, "hollow": False, **m1,
            })
            obj_meta.append({
                "object_id": oid2, "kind": "top_box", "regime": "rigid", "role": "stack_top",
                "support_id": oid1, "stacked_on": oid1,
                "x": cx, "y": cy, "z": z2, "sx": sx2, "sy": sy2, "sz": sz2, "hollow": False, **m2,
            })
        elif ut == "sliding_drawer":
            mat = _safe_mat(is_cup=False)
            if mat is None:
                return None
            sz = _u(0.040, 0.052, 3)
            oid = f"obj{oid_counter}"; oid_counter += 1
            zc = round(sz + 0.06, 4)
            lim = u["rail_limit"]
            j_fric, j_damp = _u(1.2, 3.2, 1), _u(1.0, 3.0, 1)
            bodies.append(NuxelBody(oid, "articulated", [
                Nuxel("p0", [cx, cy, zc], [1, 0, 0, 0], [hx, hy, sz], [0.15, 0.15],
                      belief=_make_belief(mat["mass"], mat["friction"], mat["stiffness"], mat["yield_f"], rel_m=mat["rel_m"]))
            ]))
            interactions.append(JointEdge(
                eid=f"j_{oid}", pair=("table.p0", f"{oid}.p0"), joint_type="prismatic",
                axis=np.array([1.0, 0.0, 0.0]), anchor=np.zeros(3), limits=(0.0, lim),
                damping_belief=GaussianParam(j_damp, 0.2), static_friction_belief=GaussianParam(j_fric, 0.2),
            ))
            obj_meta.append({
                "object_id": oid, "kind": "sliding_drawer", "regime": "articulated", "role": "drawer",
                "support_id": "table", "x": cx, "y": cy, "z": zc, "sx": hx, "sy": hy, "sz": sz, "hollow": False,
                "joint": {"limit": lim, "fric": j_fric, "damp": j_damp}, **mat,
            })
        elif ut in ("hollow_cup", "hollow_bowl"):
            is_bowl = (ut == "hollow_bowl")
            mat = _safe_mat(is_cup=not is_bowl)
            if mat is None:
                return None
            sz = _u(0.038, 0.050, 3) if is_bowl else _u(0.050, 0.066, 3)
            wall = _u(0.009, 0.013, 3) if is_bowl else _u(0.008, 0.011, 3)
            oid = f"obj{oid_counter}"; oid_counter += 1
            reg = "rigid" if is_bowl else "elastoplastic"
            zc = round(sz + 0.001, 4)
            bodies.append(make_hollow_vessel(
                oid, reg, (cx, cy), hx, sz, wall,
                _make_belief(mat["mass"], mat["friction"], mat["stiffness"], mat["yield_f"], rel_m=mat["rel_m"]),
                is_bowl=is_bowl,
            ))
            obj_meta.append({
                "object_id": oid, "kind": ut, "regime": reg, "role": "free", "support_id": "table",
                "slide_axis": u["slide_axis"],
                "x": cx, "y": cy, "z": zc, "sx": hx, "sy": hx, "sz": sz, "hollow": True, "wall": wall, **mat,
            })
        else:
            mat = _safe_mat(is_cup=False)
            if mat is None:
                return None
            sz = _u(0.040, 0.060, 3)
            oid = f"obj{oid_counter}"; oid_counter += 1
            zc = round(sz + 0.001, 4)
            eps = [0.20, 1.00] if ut == "solid_cyl" else [0.20, 0.20]
            bodies.append(NuxelBody(oid, "rigid", [
                Nuxel("p0", [cx, cy, zc], [1, 0, 0, 0], [hx, hy, sz], eps,
                      belief=_make_belief(mat["mass"], mat["friction"], mat["stiffness"], mat["yield_f"], rel_m=mat["rel_m"]))
            ]))
            obj_meta.append({
                "object_id": oid, "kind": ut, "regime": "rigid", "role": "free", "support_id": "table",
                "slide_axis": u["slide_axis"],
                "x": cx, "y": cy, "z": zc, "sx": hx, "sy": hy, "sz": sz, "hollow": False, **mat,
            })

    assert len(obj_meta) == k_bodies
    world = NuxelWorld(field=field_obj, bodies=bodies, interactions=interactions)
    meta = {
        "archetype": f"multiobj_k{k_bodies}",
        "k_bodies": int(k_bodies),
        "gravity_key": g_band,
        "gravity_band": g_band,
        "gravity_name": f"World(g={g_mag:.2f})",
        "gravity_z": -g_mag,
        "table_half_size": [tx, ty, tz],
        "objects": obj_meta,
    }
    return world, meta


def _verify_all_multiobj_probes_gt(cw: NuxelWorld, meta: dict, verifier) -> tuple[bool, dict[str, Any]]:
    """Pre-verify rest stability + EVERY independent per-object probe with a 30% (0.70x) crush safety margin (R2-P0-3!)."""
    from scipy.optimize import linear_sum_assignment

    # Tighten yield thresholds by 0.70x during GT screening to eliminate chaotic rim-chatter crush cliffs!
    cw_safe = copy.deepcopy(cw)
    for b in cw_safe.bodies:
        if b.regime != "fixed":
            for p in b.nuxels:
                yf = float(p.belief.yield_force_n.mean)
                p.belief.yield_force_n = GaussianParam(0.70 * yf, 0.70 * float(p.belief.yield_force_n.std))

    r_rest = verifier.verify_rollout(cw_safe, duration_s=0.30)
    if not (r_rest["passed"] and r_rest.get("rest_stable", True)):
        return False, {"fail": "rest"}

    # Map meta objects to canonical body IDs by exact 3D position
    dyn = [b for b in cw.bodies if b.regime != "fixed"]
    objs = meta["objects"]
    cost = np.array([[float(np.linalg.norm(b.com_world() - np.array([o["x"], o["y"], o["z"]]))) for b in dyn] for o in objs])
    ri, ci = linear_sum_assignment(cost)
    oid_to_bid = {objs[i]["object_id"]: dyn[j].id for i, j in zip(ri, ci)}
    g_mag = abs(float(meta["gravity_z"]))

    # Verify stack_base_support_check on GT rest rollout (strictly matching R2-P0-3!)
    oid_to_obj = {o["object_id"]: o for o in objs}
    for o in objs:
        if o["role"] == "stack_base":
            bid_b = oid_to_bid[o["object_id"]]
            bid_t = oid_to_bid[o["supported_child_id"]]
            o_top = oid_to_obj[o["supported_child_id"]]
            fb = r_rest["final_poses"][bid_b]
            ft = r_rest["final_poses"][bid_t]
            pb = np.asarray(fb["pos"], dtype=float)
            pt = np.asarray(ft["pos"], dtype=float)
            if (
                fb.get("lin_speed", 0.0) >= 0.05
                or fb.get("ang_speed", 0.0) >= 0.5
                or abs(pb[2] - o["z"]) > 0.005
                or abs(pt[2] - o_top["z"]) > 0.008
                or float(np.linalg.norm(pt[:2] - pb[:2])) > 0.012
            ):
                return False, {"fail": "stack_support"}

    # Verify every active probe passes cleanly on GT!
    axis_vec = {k: v for k, v in _CARDINAL_DIRS}
    for o in objs:
        bid = oid_to_bid[o["object_id"]]
        role = o["role"]
        if role == "drawer":
            f_vec = np.array([8.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
            r = verifier.verify_rollout(cw_safe, applied_forces={bid: f_vec}, duration_s=0.25)
            p0 = np.asarray(r["initial_poses"][bid]["pos"], dtype=float)
            p1 = np.asarray(r["final_poses"][bid]["pos"], dtype=float)
            if (not r["passed"]) or float(p1[0] - p0[0]) < 0.02:
                return False, {"fail": "drawer_probe"}
        elif role == "stack_top":
            fz = 1.45 * float(o["mass"]) * g_mag
            r = verifier.verify_rollout(cw_safe, applied_forces={bid: np.array([0, 0, fz, 0, 0, 0], dtype=float)}, duration_s=0.25)
            if not r["passed"]:
                return False, {"fail": "stack_top_lift"}
        elif role == "free":
            fz = 1.45 * float(o["mass"]) * g_mag
            rl = verifier.verify_rollout(cw_safe, applied_forces={bid: np.array([0, 0, fz, 0, 0, 0], dtype=float)}, duration_s=0.25)
            if not rl["passed"]:
                return False, {"fail": "free_lift"}
            v_dir = axis_vec[o["slide_axis"]]
            f_mag = (float(o["friction"]) + 0.35) * float(o["mass"]) * g_mag
            fs = np.array([f_mag * v_dir[0], f_mag * v_dir[1], 0.0, 0.0, 0.0, 0.0], dtype=float)
            rs = verifier.verify_rollout(cw_safe, applied_forces={bid: fs}, duration_s=0.15)
            if not rs["passed"]:
                return False, {"fail": "free_slide"}
    return True, {"ok": True}


def _generate_one_mo_slot_worker(task: tuple) -> dict:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    slot_idx, k_bodies, split, verify_mj, base_seed = task
    g_bands = [s[0] for s in V04_GRAVITY_BANDS["train" if split == "train" else "test"]]
    g_band = g_bands[slot_idx % len(g_bands)]
    prompt_mode = "prompt_si" if (slot_idx // len(g_bands)) % 2 == 0 else "prompt_derived_hard"
    rec_id = f"v07_mo_{split}_k{k_bodies}_{slot_idx:04d}"
    rng = np.random.default_rng(stable_seed(base_seed, split, k_bodies, slot_idx))
    nc_seed = stable_seed("v07_mo_nc", split, k_bodies, slot_idx)
    verifier = None
    if verify_mj:
        from .bridges.mujoco_bridge import MuJoCoVerifier
        verifier = MuJoCoVerifier()

    attempts = rej = 0
    while True:
        attempts += 1
        sampled = _sample_multiobj_world_v07(rng, k_bodies=k_bodies, split=split, g_band=g_band)
        if sampled is None:
            rej += 1
            continue
        raw_w, meta = sampled
        cw = NuxelTokenizer._canonicalize_decimal_quantized(raw_w, canon_mode="closest_identity")
        if verifier is not None:
            ok, _ = _verify_all_multiobj_probes_gt(cw, meta, verifier)
            if not ok:
                rej += 1
                continue
        style = 2 if split != "train" else int(rng.integers(2))
        meta["prompt_style"] = style
        # For train: deterministic 50/50 SI/Hard; for test/val: generate BOTH SI and Hard prompts (primary eval on SI & Hard!)
        p_si = describe_multiobj_prompt_v07(cw, meta, mode="si", style=style)
        p_hard = describe_multiobj_prompt_v07(cw, meta, mode="derived_hard", style=style)
        nuxir_json = cw.to_nuxir("json", include_diagnostics=False)
        wh = hashlib.sha256(nuxir_json.encode("utf-8")).hexdigest()[:16]
        targets = build_clean_targets_v07(cw, noncanon_seed=nc_seed)
        return {
            "id": rec_id,
            "slot_idx": slot_idx,
            "split": split,
            "k_bodies": int(k_bodies),
            "world_hash": wh,
            "canonical_nuxir_sha256": sha256_text(nuxir_json),
            "archetype": meta["archetype"],
            "gravity_band": g_band,
            "prompt_mode": prompt_mode,
            "nuxir_json": nuxir_json,
            "meta": meta,
            "prompt_si": p_si,
            "prompt_derived_hard": p_hard,
            "prompt": p_si if prompt_mode == "prompt_si" else p_hard,
            "targets": targets,
            "_stats": {"attempts": attempts, "rejected": rej},
        }


def generate_v07_multiobj_corpus(
    counts_by_k: dict[int, int],
    split: str = "train",
    seed: int = 70400,
    verify_with_mujoco: bool = True,
    exclude_canonical_shas: set[str] | None = None,
    n_workers: int = 16,
) -> tuple[list[dict], dict[str, Any]]:
    """Generate Axis 4 Multi-Object corpus with interleaved K strata (exact 100% probe-preverified MuJoCo GT!)."""
    t0 = time.perf_counter()
    seen_shas = set(exclude_canonical_shas or ())
    ks = sorted(counts_by_k.keys())
    max_c = max(counts_by_k.values())
    tasks: list[tuple] = []
    # Interleave K values so any contiguous prefix is balanced across K
    per_k_idx = {k: 0 for k in ks}
    for _round in range(max_c):
        for k in ks:
            if per_k_idx[k] < counts_by_k[k]:
                tasks.append((per_k_idx[k], k, split, verify_with_mujoco, seed))
                per_k_idx[k] += 1

    if n_workers > 1:
        with ProcessPoolExecutor(max_workers=int(n_workers)) as pool:
            raw_recs = list(pool.map(_generate_one_mo_slot_worker, tasks, chunksize=8))
    else:
        raw_recs = [_generate_one_mo_slot_worker(t) for t in tasks]

    records: list[dict] = []
    tot_att = tot_rej = dup_rerolls = 0
    for rec in raw_recs:
        st = rec.pop("_stats")
        tot_att += st["attempts"]
        tot_rej += st["rejected"]
        rk = 0
        while rec["canonical_nuxir_sha256"] in seen_shas:
            dup_rerolls += 1
            rk += 1
            rec = _generate_one_mo_slot_worker((rec["slot_idx"], rec["k_bodies"], split, verify_with_mujoco, seed + 1000037 * rk))
            st2 = rec.pop("_stats")
            tot_att += st2["attempts"]
            tot_rej += st2["rejected"]
        seen_shas.add(rec["canonical_nuxir_sha256"])
        records.append(rec)

    elapsed = max(time.perf_counter() - t0, 1e-9)
    return records, {
        "split": split, "counts_by_k": counts_by_k, "n_samples": len(records),
        "attempts": tot_att, "rejected": tot_rej, "dup_rerolls": dup_rerolls,
        "elapsed_s": round(elapsed, 2), "worlds_per_sec": round(len(records) / elapsed, 2),
    }
