"""Physel-3D v0.5 (Bench 11): Noisy, Non-Divisible & Variable-Precision Arithmetic Stress Testing.

Implements:
- Exact integer elastic-probe repair (`< 0.90 * F_yield`) for frozen v0.4 train/test splits with diff manifest.
- Post-serialization integer non-divisibility sampling (`10*Y_W % G != 0`, `10*Y_F % N_c != 0`, `10*Y_C % D != 0`).
- Six OOD stress evaluation suites (`Clean4-Elastic`, `Round2`, `Round2-Pad4`, `Noisy1.5%`,
  `UnseenDx-Clean4`, `UnseenIrregularDx`) with synchronized gravity/PhysIR updates.
- 40-pair Wide-Range Non-Divisible Counterfactual suite (`Stress-CF40-WideNoisy`), including 16 shared-denominator
  wide-stiffness pairs (8 forward `dx_A=2.3mm`, 8 reverse `dx_B=1.1mm`) with provable `Best_Constant_Per_Dx <= 25%`.
- Wave 11B variable-precision noisy training corpus with exact observed-quotient target supervision (`Q_codec(y_obs / d)`).
- Five Phase 0 diagnostic shortcut attacks (`Suffix_Interval_Search`, `Band_Prototype`, `Candidate_Product_Match`,
  `Denominator_Only`, `Coarse_Reciprocal_LUT`) + `Best_Constant_Per_Dx_Oracle` + `Noisy_Quotient_Oracle`.
"""

from __future__ import annotations

import copy
import hashlib
import re
from decimal import Decimal, ROUND_HALF_UP
from typing import Any

import numpy as np

from .canonical import canonicalize_world
from .factory import (
    MATERIAL_BANDS,
    V04_GRAVITY_BANDS,
    V04_NORMAL_LOAD_BANDS,
    V04_SPRING_DX_MM,
    _make_belief,
    _sample_disjoint_bands,
    _table_body,
    audit_prompt_leakage,
    describe_world_prompt_v04,
    format_calc_prefix,
)
from .field import PhysicsField
from .primitives import GaussianParam, MaterialBelief, Physel, PhyselBody
from .tokenizer import _fmt_canon_dec, encode_world_codec
from .world import PhyselWorld


# Explicit v0.5 upper extrapolation stiffness band (disjoint from v0.4 train [600, 3400] and v0.4 test [1350..2700])
V05_EXTRA_STIFF_TEST_BAND = (3550.0, 4050.0)
V05_ALL_TEST_STIFF_BANDS = MATERIAL_BANDS["test"]["stiffness"] + (V05_EXTRA_STIFF_TEST_BAND,)

# Wave 11B noisy training dx pool: strictly excludes {0.5, 1.0} (which force integer k on 3-dec F) and ALL test dx!
V05_NOISY_TRAIN_DX_MM = (0.7, 0.8, 1.4, 1.5, 1.6, 2.2, 2.5)
V05_STRESS_IRREG_DX_MM = (1.3, 1.7, 2.3)

# Astra-verified shared-denominator wide-stiffness CF-16 tiers (adjacent ratios > 1.105263 -> Best Constant <= 25%!)
# Forward (8 pairs): shared dx_A = 2.3 mm across 4 disjoint 5% tiers
V05_STIFF_CF_FORWARD = (
    (2.3, 1265, 1.1, 2645),  # F_clean = 2.9095 N
    (2.3, 1404, 1.3, 2484),  # F_clean = 3.2292 N
    (2.3, 1557, 0.9, 3979),  # F_clean = 3.5811 N
    (2.3, 1727, 1.1, 3611),  # F_clean = 3.9721 N
)
# Reverse (8 pairs): shared dx_B = 1.1 mm across 4 disjoint 5% tiers (strictly inside [2450..2750] & [3550..4050] -> 0 overlap even with ±1.5% noisy train targets!)
V05_STIFF_CF_REVERSE = (
    (1.9, 1425, 1.1, 2462),  # F_clean = 2.7075 / 2.7082 N (2462 -> opaque_10bit bin 408 > max noisy train bin 407!)
    (2.1, 1429, 1.1, 2728),  # F_clean = 3.0009 / 3.0008 N (2728/2462=1.1080 > 1.1053; bin 415 < min noisy train bin 416!)
    (2.3, 1699, 1.1, 3553),  # F_clean = 3.9077 / 3.9083 N (3553/2728=1.3024 > 1.1053; 3553 > 3400*1.015=3451)
    (2.7, 1618, 1.1, 3971),  # F_clean = 4.3686 / 4.3681 N (3971/3553=1.1176 > 1.1053; strictly < 0.90*19N = 17.1N!)
)


def is_probe_strictly_elastic(stiff: float, yf: float, n_ld: float, dx_mm: float) -> tuple[bool, bool]:
    """Exact integer verification of N_load < 0.90 * F_yield and k * dx < 0.90 * F_yield."""
    yf_cents = int(round(float(yf) * 100.0))
    n_cents = int(round(float(n_ld) * 100.0))
    stiff_int = int(round(float(stiff)))
    dx_tenths = int(round(float(dx_mm) * 10.0))
    n_ok = (10 * n_cents) < (9 * yf_cents)
    k_ok = (stiff_int * dx_tenths * 10) < (9 * yf_cents * 100)
    return n_ok, k_ok


def check_obs_non_divisible(obs_str: str, denom_ints: list[int], kind: str) -> bool:
    """Post-serialization integer non-divisibility check (Astra P0-1).

    For 3-decimal serialized string `obs_str`, let Y = round(1000 * float(obs_str)):
      - weight / breakaway: denom_int = round(100 * denom), check (10 * Y) % denom_int != 0
      - spring: denom_int = round(10 * dx_mm), check (10 * Y) % denom_int != 0
    Returns True iff strictly non-divisible by EVERY denominator in `denom_ints`.
    """
    d_val = Decimal(obs_str)
    y_milli = int((d_val * Decimal("1000")).to_integral_value(rounding=ROUND_HALF_UP))
    for d_int in denom_ints:
        if d_int <= 0:
            return False
        if (10 * y_milli) % int(d_int) == 0:
            return False
    return True


def sample_non_divisible_noisy_str(
    clean_val: float,
    denom_ints: list[int],
    kind: str,
    rng: np.random.Generator,
    noise_lo: float = 0.005,
    noise_hi: float = 0.015,
    decimals: int = 3,
    max_attempts: int = 200,
) -> tuple[str, float, int]:
    """Sample multiplicative sensor noise and serialize to `decimals` places, guaranteeing strict non-divisibility."""
    for att in range(max_attempts):
        sign = -1.0 if float(rng.random()) < 0.5 else 1.0
        mag = float(rng.uniform(noise_lo, noise_hi))
        delta = sign * mag
        y_obs = round(float(clean_val) * (1.0 + delta), decimals)
        if y_obs <= 0.0:
            continue
        s = f"{y_obs:.{decimals}f}"
        if check_obs_non_divisible(s, denom_ints, kind):
            realized_delta = (float(s) - float(clean_val)) / max(float(clean_val), 1e-9)
            return s, realized_delta, att
    # Deterministic step scan around +noise_lo if random attempts hit a dense divisor
    base = int(round(float(clean_val) * (1.0 + noise_lo) * (10 ** decimals)))
    for step in range(1, 200):
        for cand_i in (base + step, base - step):
            if cand_i <= 0:
                continue
            s = f"{cand_i / (10 ** decimals):.{decimals}f}"
            if check_obs_non_divisible(s, denom_ints, kind):
                realized_delta = (float(s) - float(clean_val)) / max(float(clean_val), 1e-9)
                return s, realized_delta, max_attempts + step
    raise RuntimeError(f"Could not find non-divisible {kind} obs for clean={clean_val}, denoms={denom_ints}")


def _sample_elastic_probe(
    rng: np.random.Generator,
    n_bands: tuple[tuple[int, int], ...],
    dx_choices: tuple[float, ...],
    stiff: float,
    yf: float,
    irregular_n_only: bool = False,
) -> tuple[float, float]:
    yf_cents = int(round(float(yf) * 100.0))
    max_n_c = (9 * yf_cents - 1) // 10
    n_cands = []
    for lo, hi in n_bands:
        hi_cap = min(hi, max_n_c)
        for c in range(lo, hi_cap + 1):
            if irregular_n_only and (c % 10 not in (3, 7, 9)):
                continue
            n_cands.append(c)
    if not n_cands:
        raise ValueError(f"No elastic N_load available for yf={yf}, bands={n_bands}")
    n_ld = round(int(n_cands[int(rng.integers(len(n_cands)))]) * 0.01, 2)

    stiff_int = int(round(float(stiff)))
    valid_dx = [dx for dx in dx_choices if (stiff_int * int(round(dx * 10.0)) * 10) < (9 * yf_cents * 100)]
    if not valid_dx:
        raise ValueError(f"No elastic dx available for stiff={stiff}, yf={yf}, dx_choices={dx_choices}")
    dx_mm = float(valid_dx[int(rng.integers(len(valid_dx)))])
    return n_ld, dx_mm


def describe_derived_hard_from_obs(meta: dict, obs_list: list[dict], style: int = 0) -> str:
    """Format a DerivedHard prompt from explicit serialized observation strings (w_str, fb_str, fc_str)."""
    g_mag = abs(float(meta["gravity_z"]))
    l_ref = float(meta.get("scale_ref_m", 0.10))
    table_sz = meta.get("table_half_size") or meta["table_size"]
    obj_lines = []
    for item, obs in zip(meta["objects"], obs_list):
        n_ld = float(obs["probe_normal_n"])
        dx_mm = float(obs["probe_dx_mm"])
        yf_mn = int(round(float(item["yield_f"]) * 1000.0))
        rel_pct = int(round(float(item["rel_m"]) * 100.0))
        desc = (
            f"{item['kind']} ({item['regime']}) at xy=({int(round(item['x']*100))},{int(round(item['y']*100))})cm"
            f", full_dims=({item['sx']*200:.1f}x{item['sy']*200:.1f}x{item['sz']*200:.1f})cm"
            f", weight={obs['w_str']}N (mass_unc={rel_pct}%)"
            f", breakaway_at_{n_ld:.2f}N={obs['fb_str']}N, spring_at_{dx_mm:.1f}mm={obs['fc_str']}N"
            f", crush_limit={yf_mn}mN"
        )
        if item.get("hollow"):
            desc += f", hollow wall={int(round(item['wall']*1000))}mm"
        if item.get("stacked_on"):
            desc += f", resting atop {item['stacked_on']}"
        if item.get("joint"):
            j = item["joint"]
            desc += (
                f", prismatic +X rail travel={j['limit']*100:.0f}cm"
                f" static_fric={int(round(j['fric']*1000))}mN"
                f" damp={int(round(j['damp']*1000))}mN*s/m"
            )
        obj_lines.append(desc)
    t_cm = (table_sz[0] * 200.0, table_sz[1] * 200.0, table_sz[2] * 200.0)
    if style == 0:
        return (
            f"Generate the Physel-3D world specification directly (no Blender).\n"
            f"Environment: downward gravity |g|={g_mag:.2f} m/s^2, scale_ref={l_ref*100:.0f} cm.\n"
            f"Fixed table full_dims=({t_cm[0]:.0f}x{t_cm[1]:.0f}x{t_cm[2]:.0f})cm with top surface at z=0.\n"
            f"Measured dynamic objects:\n- " + "\n- ".join(obj_lines)
        )
    if style == 1:
        return (
            f"Directly emit the Physel-3D representation for this physical scene:\n"
            f"Field: downward |g|={g_mag:.2f} m/s^2, L_ref={l_ref*100:.0f}cm. "
            f"Table top z=0, full dimensions ({t_cm[0]:.0f}x{t_cm[1]:.0f}x{t_cm[2]:.0f})cm.\n"
            f"Measured objects:\n* " + "\n* ".join(obj_lines)
        )
    return (
        f"Compile the following physical world specification straight into Physel-3D format:\n"
        f"Downward gravity |g|={g_mag:.2f} m/s^2, scale_ref={l_ref*100:.0f}cm.\n"
        f"Support surface: fixed table total dimensions ({t_cm[0]:.0f}x{t_cm[1]:.0f}x{t_cm[2]:.0f})cm, top surface z=0.\n"
        f"Measured entities to instantiate:\n" + "\n".join(f"{k+1}) {line}" for k, line in enumerate(obj_lines))
    )


def build_observed_quotient_world_and_calc(
    clean_world: PhyselWorld,
    meta: dict,
    obs_list: list[dict],
) -> tuple[PhyselWorld, str, list[dict]]:
    """Build deterministic observed-quotient PhyselWorld (q_target = Q_codec(y_obs / d)) and matching <calc> block.

    Reads the EXACT serialized observation strings from `obs_list` so `<calc>` and `<W>` are 100% consistent (P1-1).
    """
    w = copy.deepcopy(clean_world)
    g_mag = abs(float(w.field.gravity_mps2[2]))
    dyn_bodies = [b for b in w.bodies if b.regime != "fixed"]
    used = set()
    lines = ["<calc>"]
    obs_quotients: list[dict] = []

    for b in dyn_bodies:
        p0 = next(p for p in b.physels if p.sign >= 0)
        best_i, best_d = None, 1e9
        for i, item in enumerate(meta["objects"]):
            if i in used:
                continue
            d = (
                abs(p0.pos[0] - item["x"]) + abs(p0.pos[1] - item["y"])
                + (0.0 if b.regime == item["regime"] else 10.0)
                + abs(b.total_mass_belief().mean - item["mass"])
            )
            if d < best_d:
                best_d, best_i = d, i
        used.add(best_i)
        item = meta["objects"][best_i]
        obs = obs_list[best_i]

        from decimal import Decimal, ROUND_HALF_EVEN
        n_ld = float(obs["probe_normal_n"])
        dx_mm = float(obs["probe_dx_mm"])
        dx_m = dx_mm / 1000.0

        # Exact Decimal division & ties-to-even directly from serialized prompt strings (Astra P1-2C)
        d_m = Decimal(obs["w_str"]) / Decimal(f"{g_mag:.2f}")
        d_mu = Decimal(obs["fb_str"]) / Decimal(f"{n_ld:.2f}")
        d_k = Decimal(obs["fc_str"]) / Decimal(f"{dx_m:.4f}")
        d_y = Decimal(f"{float(item['yield_f']):.4f}")

        m_star = float(d_m)
        mu_star = float(d_mu)
        k_star = float(d_k)

        m_s = format(d_m.quantize(Decimal("0.01"), rounding=ROUND_HALF_EVEN), "f")
        mu_s = format(d_mu.quantize(Decimal("0.01"), rounding=ROUND_HALF_EVEN), "f")
        k_s = format(d_k.quantize(Decimal("1"), rounding=ROUND_HALF_EVEN), "f")
        y_s = format(d_y.quantize(Decimal("0.1"), rounding=ROUND_HALF_EVEN), "f")

        m_q, mu_q, k_q, y_q = float(m_s), float(mu_s), float(k_s), float(y_s)
        rel_m = float(item["rel_m"])
        for p in b.physels:
            if p.sign >= 0:
                p.belief.mass_kg = GaussianParam(m_q, max(0.0, m_q * rel_m))
            p.belief.friction = GaussianParam(mu_q, max(0.0, mu_q * 0.05))
            p.belief.stiffness_npm = GaussianParam(k_q, max(0.0, k_q * 0.05))
            p.belief.yield_force_n = GaussianParam(y_q, max(0.0, y_q * 0.15))

        ymn = int(round(float(item["yield_f"]) * 1000.0))
        lines.append(
            f"{b.id}: m={obs['w_str']}/{g_mag:.2f}={m_s} mu={obs['fb_str']}/{n_ld:.2f}={mu_s} "
            f"k={obs['fc_str']}/{dx_m:.4f}={k_s} Fy={ymn}/1000={y_s}"
        )
        obs_quotients.append({
            "obj_idx": best_i,
            "body_id": b.id,
            "w_str": obs["w_str"],
            "fb_str": obs["fb_str"],
            "fc_str": obs["fc_str"],
            "g_mag": g_mag,
            "probe_normal_n": n_ld,
            "probe_dx_mm": dx_mm,
            "m_star": m_star,
            "mu_star": mu_star,
            "k_star": k_star,
            "m_q": m_q,
            "mu_q": mu_q,
            "k_q": k_q,
            "y_q": y_q,
        })
    lines.append("</calc>")
    return w, "\n".join(lines), obs_quotients


def repair_v04_elastic_probes(
    records: list[dict],
    split: str,
    seed: int,
    dx_override: tuple[float, ...] | None = None,
) -> tuple[list[dict], list[dict]]:
    """Repair ONLY non-elastic probes (`>= 0.90 * F_yield`) in frozen v0.4 records while freezing all geometry/materials."""
    rng = np.random.default_rng(seed)
    n_bands = V04_NORMAL_LOAD_BANDS["train" if split == "train" else "test"]
    dx_choices = dx_override if dx_override is not None else V04_SPRING_DX_MM["train" if split == "train" else "test"]

    repaired: list[dict] = []
    diffs: list[dict] = []
    for rec in records:
        r = copy.deepcopy(rec)
        changed = False
        for oi, obj in enumerate(r["meta"]["objects"]):
            n_ok, k_ok = is_probe_strictly_elastic(obj["stiffness"], obj["yield_f"], obj["probe_normal_n"], obj["probe_dx_mm"])
            dx_allowed = (obj["probe_dx_mm"] in dx_choices)
            if not (n_ok and k_ok and dx_allowed):
                old_n, old_dx = obj["probe_normal_n"], obj["probe_dx_mm"]
                new_n, new_dx = _sample_elastic_probe(rng, n_bands, dx_choices, obj["stiffness"], obj["yield_f"])
                if n_ok:
                    new_n = old_n
                if k_ok and dx_allowed:
                    new_dx = old_dx
                obj["probe_normal_n"] = new_n
                obj["probe_dx_mm"] = new_dx
                changed = True
                diffs.append({
                    "id": r["id"], "obj_idx": oi, "stiffness": obj["stiffness"], "yield_f": obj["yield_f"],
                    "old_n": old_n, "new_n": new_n, "old_dx": old_dx, "new_dx": new_dx,
                })
        if changed:
            style = int(r["meta"].get("prompt_style", 0))
            w = PhyselWorld.from_physir(r["physir_json"], fmt="json")
            r["prompt_derived_hard"] = describe_world_prompt_v04(w, r["meta"], mode="derived_hard", style=style)
            c_hard = format_calc_prefix(w, r["meta"], mode="derived_hard")
            r["targets"]["full_decimal_calc_hard"] = c_hard + "\n" + r["targets"]["full_decimal"]
        repaired.append(r)
    return repaired, diffs


def _make_clean_obs_list(meta: dict, decimals: int = 4, pad_to: int | None = None) -> list[dict]:
    g_mag = abs(float(meta["gravity_z"]))
    obs_list = []
    for obj in meta["objects"]:
        n_ld = float(obj["probe_normal_n"])
        dx_mm = float(obj["probe_dx_mm"])
        w_val = round(float(obj["mass"]) * g_mag, decimals)
        fb_val = round(float(obj["friction"]) * n_ld, decimals)
        fc_val = round(float(obj["stiffness"]) * (dx_mm / 1000.0), decimals)
        fmt_d = pad_to if pad_to is not None else decimals
        obs_list.append({
            "probe_normal_n": n_ld,
            "probe_dx_mm": dx_mm,
            "w_str": f"{w_val:.{fmt_d}f}",
            "fb_str": f"{fb_val:.{fmt_d}f}",
            "fc_str": f"{fc_val:.{fmt_d}f}",
            "w_delta": (w_val - float(obj["mass"]) * g_mag) / max(float(obj["mass"]) * g_mag, 1e-9),
            "fb_delta": (fb_val - float(obj["friction"]) * n_ld) / max(float(obj["friction"]) * n_ld, 1e-9),
            "fc_delta": (fc_val - float(obj["stiffness"]) * (dx_mm / 1000.0)) / max(float(obj["stiffness"]) * (dx_mm / 1000.0), 1e-9),
        })
    return obs_list


def _make_noisy_obs_list(
    meta: dict,
    rng: np.random.Generator,
    noise_lo: float = 0.005,
    noise_hi: float = 0.015,
    decimals: int = 3,
) -> tuple[list[dict], int]:
    g_mag = abs(float(meta["gravity_z"]))
    g_int = int(round(g_mag * 100.0))
    obs_list = []
    rejects = 0
    for obj in meta["objects"]:
        n_ld = float(obj["probe_normal_n"])
        dx_mm = float(obj["probe_dx_mm"])
        n_int = int(round(n_ld * 100.0))
        dx_int = int(round(dx_mm * 10.0))
        w_s, w_d, r1 = sample_non_divisible_noisy_str(float(obj["mass"]) * g_mag, [g_int], "weight", rng, noise_lo, noise_hi, decimals)
        fb_s, fb_d, r2 = sample_non_divisible_noisy_str(float(obj["friction"]) * n_ld, [n_int], "breakaway", rng, noise_lo, noise_hi, decimals)
        fc_s, fc_d, r3 = sample_non_divisible_noisy_str(float(obj["stiffness"]) * (dx_mm / 1000.0), [dx_int], "spring", rng, noise_lo, noise_hi, decimals)
        rejects += (r1 + r2 + r3)
        obs_list.append({
            "probe_normal_n": n_ld,
            "probe_dx_mm": dx_mm,
            "w_str": w_s,
            "fb_str": fb_s,
            "fc_str": fc_s,
            "w_delta": w_d,
            "fb_delta": fb_d,
            "fc_delta": fc_d,
        })
    return obs_list, rejects


def _rebuild_world_with_new_gravity(rec: dict, new_g_mag: float) -> dict:
    """Update gravity cleanly across meta, PhysIR, hash, and targets when creating UnseenIrregularDx suites (P1-7)."""
    r = copy.deepcopy(rec)
    w = PhyselWorld.from_physir(r["physir_json"], fmt="json")
    w.field = PhysicsField(
        scale_ref_m=w.field.scale_ref_m,
        mass_ref_kg=w.field.mass_ref_kg,
        gravity_mps2=(0.0, 0.0, -round(float(new_g_mag), 2)),
        env_damping=w.field.env_damping,
    )
    cw = canonicalize_world(w, rename_bodies=True, rename_physels=True, compute_diag=False, mode="closest_identity")
    r["physir_json"] = cw.to_physir("json", include_diagnostics=False)
    r["world_hash"] = hashlib.sha256(r["physir_json"].encode("utf-8")).hexdigest()[:16]
    r["meta"]["gravity_z"] = -round(float(new_g_mag), 2)
    r["meta"]["gravity_name"] = f"World(g={new_g_mag:.2f})"
    for c in ("opaque_8bit", "opaque_10bit", "material_decimal", "full_decimal", "compact_json"):
        r["targets"][c] = encode_world_codec(cw, c, canonicalize=True, canon_mode="closest_identity")
    return r


def build_v05_stress_suites(test_records_repaired: list[dict], seed: int = 202651) -> tuple[dict[str, list[dict]], dict]:
    """Construct all 6 OOD evaluation stress suites for Bench 11 (Wave 11A & 11B)."""
    rng = np.random.default_rng(seed)
    suites: dict[str, list[dict]] = {
        "clean4_elastic": [],
        "round2": [],
        "round2_pad4": [],
        "noisy15": [],
        "unseen_dx_clean4": [],
        "unseen_irreg_dx": [],
    }
    stats = {"noisy15_rejects": 0, "unseen_irreg_rejects": 0, "noisy15_deltas": [], "unseen_irreg_deltas": []}

    # Pre-sample irregular unseen gravities & probes for each test world (shared between UnseenDx-Clean4 & UnseenIrregularDx!)
    g_irreg_interp = [c for c in range(380, 581) if (c % 10 in (3, 7, 9))]
    g_irreg_extrap = [c for c in range(1080, 1221) if (c % 10 in (3, 7, 9))]

    for rec in test_records_repaired:
        style = int(rec["meta"].get("prompt_style", 0))
        cw_base = PhyselWorld.from_physir(rec["physir_json"], fmt="json")

        # 1. Clean4-Elastic
        obs_c4 = _make_clean_obs_list(rec["meta"], decimals=4)
        w_q_c4, calc_c4, oq_c4 = build_observed_quotient_world_and_calc(cw_base, rec["meta"], obs_c4)
        r_c4 = copy.deepcopy(rec)
        r_c4["suite"] = "clean4_elastic"
        r_c4["obs_measurements"] = obs_c4
        r_c4["obs_quotients"] = oq_c4
        r_c4["obs_oracle_full_decimal"] = encode_world_codec(w_q_c4, "full_decimal", canonicalize=True)
        r_c4["prompt_derived_hard"] = describe_derived_hard_from_obs(r_c4["meta"], obs_c4, style=style)
        suites["clean4_elastic"].append(r_c4)

        # 2. Round2
        obs_r2 = _make_clean_obs_list(rec["meta"], decimals=2)
        w_q_r2, _, oq_r2 = build_observed_quotient_world_and_calc(cw_base, rec["meta"], obs_r2)
        r_r2 = copy.deepcopy(rec)
        r_r2["suite"] = "round2"
        r_r2["obs_measurements"] = obs_r2
        r_r2["obs_quotients"] = oq_r2
        r_r2["obs_oracle_full_decimal"] = encode_world_codec(w_q_r2, "full_decimal", canonicalize=True)
        r_r2["prompt_derived_hard"] = describe_derived_hard_from_obs(r_r2["meta"], obs_r2, style=style)
        suites["round2"].append(r_r2)

        # 3. Round2-Pad4 (exact same 2-dec rounded numbers, zero-padded to 4 decimals; rebuild obs_quotients so operand strings match prompt!)
        obs_r2p4 = _make_clean_obs_list(rec["meta"], decimals=2, pad_to=4)
        w_q_r2p4, _, oq_r2p4 = build_observed_quotient_world_and_calc(cw_base, rec["meta"], obs_r2p4)
        r_r2p4 = copy.deepcopy(r_r2)
        r_r2p4["suite"] = "round2_pad4"
        r_r2p4["obs_measurements"] = obs_r2p4
        r_r2p4["obs_quotients"] = oq_r2p4
        r_r2p4["obs_oracle_full_decimal"] = encode_world_codec(w_q_r2p4, "full_decimal", canonicalize=True)
        r_r2p4["prompt_derived_hard"] = describe_derived_hard_from_obs(r_r2p4["meta"], obs_r2p4, style=style)
        suites["round2_pad4"].append(r_r2p4)

        # 4. Noisy1.5% (3-decimal strictly non-divisible)
        obs_n15, rej_n15 = _make_noisy_obs_list(rec["meta"], rng, noise_lo=0.005, noise_hi=0.015, decimals=3)
        stats["noisy15_rejects"] += rej_n15
        for o in obs_n15:
            stats["noisy15_deltas"].extend([abs(o["w_delta"]), abs(o["fb_delta"]), abs(o["fc_delta"])])
        w_q_n15, _, oq_n15 = build_observed_quotient_world_and_calc(cw_base, rec["meta"], obs_n15)
        r_n15 = copy.deepcopy(rec)
        r_n15["suite"] = "noisy15"
        r_n15["obs_measurements"] = obs_n15
        r_n15["obs_quotients"] = oq_n15
        r_n15["obs_oracle_full_decimal"] = encode_world_codec(w_q_n15, "full_decimal", canonicalize=True)
        r_n15["prompt_derived_hard"] = describe_derived_hard_from_obs(r_n15["meta"], obs_n15, style=style)
        suites["noisy15"].append(r_n15)

        # 5 & 6. UnseenDx-Clean4 & UnseenIrregularDx (new irregular gravity + irregular N_load + dx in {1.3, 1.7, 2.3})
        g_pool = g_irreg_interp if rec["gravity_band"] == "ood_interp" else g_irreg_extrap
        new_g = round(int(g_pool[int(rng.integers(len(g_pool)))]) * 0.01, 2)
        r_newg = _rebuild_world_with_new_gravity(rec, new_g)
        for obj in r_newg["meta"]["objects"]:
            n_ld, dx_mm = _sample_elastic_probe(
                rng, V04_NORMAL_LOAD_BANDS["test"], V05_STRESS_IRREG_DX_MM,
                obj["stiffness"], obj["yield_f"], irregular_n_only=True,
            )
            obj["probe_normal_n"] = n_ld
            obj["probe_dx_mm"] = dx_mm
        cw_newg = PhyselWorld.from_physir(r_newg["physir_json"], fmt="json")

        # 5. UnseenDx-Clean4 (0% noise, 4-dec)
        obs_uc4 = _make_clean_obs_list(r_newg["meta"], decimals=4)
        w_q_uc4, _, oq_uc4 = build_observed_quotient_world_and_calc(cw_newg, r_newg["meta"], obs_uc4)
        r_uc4 = copy.deepcopy(r_newg)
        r_uc4["suite"] = "unseen_dx_clean4"
        r_uc4["obs_measurements"] = obs_uc4
        r_uc4["obs_quotients"] = oq_uc4
        r_uc4["obs_oracle_full_decimal"] = encode_world_codec(w_q_uc4, "full_decimal", canonicalize=True)
        r_uc4["prompt_derived_hard"] = describe_derived_hard_from_obs(r_uc4["meta"], obs_uc4, style=style)
        suites["unseen_dx_clean4"].append(r_uc4)

        # 6. UnseenIrregularDx (same irregular denoms + 3-dec strictly non-divisible noise!)
        obs_uir, rej_uir = _make_noisy_obs_list(r_newg["meta"], rng, noise_lo=0.004, noise_hi=0.012, decimals=3)
        stats["unseen_irreg_rejects"] += rej_uir
        for o in obs_uir:
            stats["unseen_irreg_deltas"].extend([abs(o["w_delta"]), abs(o["fb_delta"]), abs(o["fc_delta"])])
        w_q_uir, _, oq_uir = build_observed_quotient_world_and_calc(cw_newg, r_newg["meta"], obs_uir)
        r_uir = copy.deepcopy(r_newg)
        r_uir["suite"] = "unseen_irreg_dx"
        r_uir["obs_measurements"] = obs_uir
        r_uir["obs_quotients"] = oq_uir
        r_uir["obs_oracle_full_decimal"] = encode_world_codec(w_q_uir, "full_decimal", canonicalize=True)
        r_uir["prompt_derived_hard"] = describe_derived_hard_from_obs(r_uir["meta"], obs_uir, style=style)
        suites["unseen_irreg_dx"].append(r_uir)

    summary_stats = {
        "noisy15_rejects": stats["noisy15_rejects"],
        "noisy15_mean_abs_delta_pct": float(100.0 * np.mean(stats["noisy15_deltas"])),
        "noisy15_max_abs_delta_pct": float(100.0 * np.max(stats["noisy15_deltas"])),
        "unseen_irreg_rejects": stats["unseen_irreg_rejects"],
        "unseen_irreg_mean_abs_delta_pct": float(100.0 * np.mean(stats["unseen_irreg_deltas"])),
        "unseen_irreg_max_abs_delta_pct": float(100.0 * np.max(stats["unseen_irreg_deltas"])),
    }
    return suites, summary_stats


def generate_v05_stress_cf40(seed: int = 202654, verify_with_mujoco: bool = True) -> tuple[list[dict], dict]:
    """Generate 40 independent 1-factor Noisy Non-Divisible CF pairs (80 arms) with provable Best Constant <= 25%.

    Groups:
      - 8 `cf_grav_noisy_denom`: identical 3-dec noisy W_obs, non-divisible by both g_A & g_B.
      - 8 `cf_fric_noisy_denom`: identical 3-dec noisy F_b_obs, non-divisible by both N_A & N_B.
      - 16 `cf_stiff_wide_denom`: 8 forward (shared dx_A=2.3mm) + 8 reverse (shared dx_B=1.1mm),
        identical 3-dec noisy F_c_obs, non-divisible by both dx_A & dx_B, 4 disjoint 5% tiers -> Best Const <= 25%!
      - 8 `cf_stiff_wide_num`: fixed unseen dx in {1.3, 1.7} mm, wide k_A vs k_B, non-divisible 3-dec F_c_obs.

    All pairs have randomized A/B arm order (`order_swapped`) and byte-identical non-intervened fields & noise!
    """
    verifier = None
    if verify_with_mujoco:
        from .bridges.mujoco_bridge import MuJoCoVerifier
        verifier = MuJoCoVerifier()

    rng = np.random.default_rng(seed)
    tb = MATERIAL_BANDS["test"]

    def _u(lo, hi, dec=2):
        return float(np.round(rng.uniform(lo, hi), dec))

    def _build_rigid_world(g_mag, tx, ty, x, y, sx, sy, sz, m, mu, k, yf, rel_m, n_ld, dx_mm):
        field_obj = PhysicsField(scale_ref_m=0.10, mass_ref_kg=0.50, gravity_mps2=(0.0, 0.0, -g_mag))
        bodies = [
            _table_body(tx, ty, 0.05),
            PhyselBody("block", "rigid", [
                Physel("p0", [x, y, sz + 0.001], [1, 0, 0, 0], [sx, sy, sz], [0.20, 0.20],
                       belief=_make_belief(m, mu, k, yf, rel_m=rel_m))
            ]),
        ]
        w = PhyselWorld(field=field_obj, bodies=bodies, interactions=[])
        meta = {
            "archetype": "planetary_lift_scene",
            "gravity_key": "ood_extrap" if g_mag >= 10.0 else "ood_interp",
            "gravity_band": "ood_extrap" if g_mag >= 10.0 else "ood_interp",
            "gravity_name": f"World(g={g_mag:.2f})",
            "gravity_z": -g_mag,
            "scale_ref_m": 0.10,
            "table_size": [tx, ty, 0.05],
            "objects": [{
                "kind": "rigid_block", "regime": "rigid", "x": x, "y": y,
                "sx": sx, "sy": sy, "sz": sz, "mass": m, "rel_m": rel_m, "friction": mu,
                "stiffness": k, "yield_f": yf, "hollow": False,
                "probe_normal_n": n_ld, "probe_dx_mm": dx_mm,
            }],
        }
        return w, meta

    def _pack_cf_arm(rec_id, pair_id, cf_type, arm_role, disp_slot, expected_high_arm, w, meta, obs_obj):
        cw = canonicalize_world(w, rename_bodies=True, rename_physels=True, compute_diag=False, mode="closest_identity")
        physir_json = cw.to_physir("json", include_diagnostics=False)
        whash = hashlib.sha256(physir_json.encode("utf-8")).hexdigest()[:16]
        obs_list = [obs_obj]
        w_q, calc_s, oq = build_observed_quotient_world_and_calc(cw, meta, obs_list)
        targets = {c: encode_world_codec(cw, c, canonicalize=True, canon_mode="closest_identity") for c in ("opaque_8bit", "opaque_10bit", "material_decimal", "full_decimal", "compact_json")}
        prompt_hard = describe_derived_hard_from_obs(meta, obs_list, style=2)
        return {
            "id": rec_id,
            "split": "counterfactual_v05",
            "suite": "stress_cf40",
            "world_hash": whash,
            "archetype": "planetary_lift_scene",
            "gravity_band": meta["gravity_band"],
            "cf_pair_id": pair_id,
            "cf_type": cf_type,
            "cf_arm": arm_role,             # "LOW" (smaller intervened param) or "HIGH" (larger intervened param)
            "cf_disp_slot": disp_slot,      # "A" or "B" (randomized display order!)
            "cf_expected_high_slot": expected_high_arm,
            "physir_json": physir_json,
            "meta": meta,
            "obs_measurements": obs_list,
            "obs_quotients": oq,
            "obs_oracle_full_decimal": encode_world_codec(w_q, "full_decimal", canonicalize=True),
            "prompt_derived_hard": prompt_hard,
            "targets": targets,
        }

    records: list[dict] = []
    rejects = 0

    def _rand_geom_base():
        tx, ty = _u(0.60, 0.80, 2), _u(0.54, 0.72, 2)
        sx = _u(0.050, 0.072, 3)
        sy = _u(0.048, sx, 3)
        sz = _u(0.042, 0.060, 3)
        x, y = _u(-0.18, 0.18), _u(-0.14, 0.14)
        rel_m = _u(0.10, 0.28)
        return tx, ty, x, y, sx, sy, sz, rel_m

    # Group 1: 8 cf_grav_noisy_denom (fixed noisy 3-dec W_obs, non-divisible by both g_A & g_B)
    grav_specs = (
        (0.18, 11.44, 0.52, 3.96),
        (0.19, 12.16, 0.58, 3.98),
        (0.20, 11.20, 0.56, 4.00),
        (0.20, 11.60, 0.58, 4.00),
        (0.21, 11.44, 0.52, 4.62),
        (0.21, 11.88, 0.54, 4.62),
        (0.22, 11.44, 0.52, 4.84),
        (0.22, 11.88, 0.54, 4.84),
    )
    for i, (m_lo, g_hi, m_hi, g_lo) in enumerate(grav_specs):
        tx, ty, x, y, sx, sy, sz, rel_m = _rand_geom_base()
        mu = _sample_disjoint_bands(rng, tb["friction"], 2)
        k = _sample_disjoint_bands(rng, tb["stiffness"], 0)
        yf = _sample_disjoint_bands(rng, ((19.0, 23.0),), 1)
        n_ld, dx_mm = _sample_elastic_probe(rng, V04_NORMAL_LOAD_BANDS["test"], V05_STRESS_IRREG_DX_MM, k, yf, irregular_n_only=True)
        w_clean = m_lo * g_hi  # == m_hi * g_lo (exact equal weight up to 0.003 N)
        w_s, w_d, r1 = sample_non_divisible_noisy_str(w_clean, [int(round(g_hi*100)), int(round(g_lo*100))], "weight", rng, 0.005, 0.012, 3)
        fb_s, fb_d, r2 = sample_non_divisible_noisy_str(mu * n_ld, [int(round(n_ld*100))], "breakaway", rng, 0.005, 0.012, 3)
        fc_s, fc_d, r3 = sample_non_divisible_noisy_str(k * (dx_mm/1000.0), [int(round(dx_mm*10))], "spring", rng, 0.005, 0.012, 3)
        rejects += (r1 + r2 + r3)
        obs_shared = {"probe_normal_n": n_ld, "probe_dx_mm": dx_mm, "w_str": w_s, "fb_str": fb_s, "fc_str": fc_s, "w_delta": w_d, "fb_delta": fb_d, "fc_delta": fc_d}
        w_low, m_low = _build_rigid_world(g_hi, tx, ty, x, y, sx, sy, sz, m_lo, mu, k, yf, rel_m, n_ld, dx_mm)
        w_high, m_high = _build_rigid_world(g_lo, tx, ty, x, y, sx, sy, sz, m_hi, mu, k, yf, rel_m, n_ld, dx_mm)
        if verifier is not None:
            r_lo = verifier.verify_rollout(w_low, duration_s=0.30)
            r_hi = verifier.verify_rollout(w_high, duration_s=0.30)
            assert bool(r_lo["passed"] and r_lo.get("rest_stable", True)) and bool(r_hi["passed"] and r_hi.get("rest_stable", True))
        swap = bool(rng.random() < 0.5)
        pid = f"cf5_gden_{i:02d}"
        pair_items = [
            ("LOW", "B" if swap else "A", w_low, m_low),
            ("HIGH", "A" if swap else "B", w_high, m_high),
        ]
        pair_items.sort(key=lambda t: t[1])
        hi_slot = "A" if swap else "B"
        for role, slot, w_arm, m_arm in pair_items:
            records.append(_pack_cf_arm(f"{pid}_{slot}", pid, "cf_grav_noisy_denom", role, slot, hi_slot, w_arm, m_arm, copy.deepcopy(obs_shared)))

    # Group 2: 8 cf_fric_noisy_denom (fixed noisy 3-dec F_b_obs, non-divisible by both N_A & N_B)
    fric_specs = (
        (0.29, 0.57), (0.30, 0.59), (0.31, 0.61), (0.32, 0.63),
        (0.33, 0.58), (0.34, 0.60), (0.35, 0.62), (0.36, 0.57),
    )
    for i, (mu_lo, mu_hi) in enumerate(fric_specs):
        tx, ty, x, y, sx, sy, sz, rel_m = _rand_geom_base()
        g_mag = round(int(rng.integers(383, 579)) * 0.01, 2)
        m = _sample_disjoint_bands(rng, tb["rigid_mass"], 2)
        k = _sample_disjoint_bands(rng, tb["stiffness"], 0)
        yf = _sample_disjoint_bands(rng, ((19.0, 23.0),), 1)
        n_hi = round(10.0 * mu_hi, 2)  # [5.70, 6.30] N
        n_lo = round(10.0 * mu_lo, 2)  # [2.90, 3.60] N
        _, dx_mm = _sample_elastic_probe(rng, V04_NORMAL_LOAD_BANDS["test"], V05_STRESS_IRREG_DX_MM, k, yf, irregular_n_only=True)
        fb_clean = mu_lo * n_hi  # == mu_hi * n_lo
        w_s, w_d, r1 = sample_non_divisible_noisy_str(m * g_mag, [int(round(g_mag*100))], "weight", rng, 0.005, 0.012, 3)
        fb_s, fb_d, r2 = sample_non_divisible_noisy_str(fb_clean, [int(round(n_hi*100)), int(round(n_lo*100))], "breakaway", rng, 0.005, 0.012, 3)
        fc_s, fc_d, r3 = sample_non_divisible_noisy_str(k * (dx_mm/1000.0), [int(round(dx_mm*10))], "spring", rng, 0.005, 0.012, 3)
        rejects += (r1 + r2 + r3)
        obs_low = {"probe_normal_n": n_hi, "probe_dx_mm": dx_mm, "w_str": w_s, "fb_str": fb_s, "fc_str": fc_s, "w_delta": w_d, "fb_delta": fb_d, "fc_delta": fc_d}
        obs_high = {"probe_normal_n": n_lo, "probe_dx_mm": dx_mm, "w_str": w_s, "fb_str": fb_s, "fc_str": fc_s, "w_delta": w_d, "fb_delta": fb_d, "fc_delta": fc_d}
        w_low, m_low = _build_rigid_world(g_mag, tx, ty, x, y, sx, sy, sz, m, mu_lo, k, yf, rel_m, n_hi, dx_mm)
        w_high, m_high = _build_rigid_world(g_mag, tx, ty, x, y, sx, sy, sz, m, mu_hi, k, yf, rel_m, n_lo, dx_mm)
        if verifier is not None:
            r_lo = verifier.verify_rollout(w_low, duration_s=0.30)
            r_hi = verifier.verify_rollout(w_high, duration_s=0.30)
            assert bool(r_lo["passed"] and r_lo.get("rest_stable", True)) and bool(r_hi["passed"] and r_hi.get("rest_stable", True))
        swap = bool(rng.random() < 0.5)
        pid = f"cf5_fden_{i:02d}"
        pair_items = [
            ("LOW", "B" if swap else "A", w_low, m_low, obs_low),
            ("HIGH", "A" if swap else "B", w_high, m_high, obs_high),
        ]
        pair_items.sort(key=lambda t: t[1])
        hi_slot = "A" if swap else "B"
        for role, slot, w_arm, m_arm, o_arm in pair_items:
            records.append(_pack_cf_arm(f"{pid}_{slot}", pid, "cf_fric_noisy_denom", role, slot, hi_slot, w_arm, m_arm, o_arm))

    # Group 3: 16 cf_stiff_wide_denom (8 forward shared dx_A=2.3mm + 8 reverse shared dx_B=1.1mm -> Best Const <= 25%!)
    stiff_denom_specs = []
    for rep in range(2):
        for dx_lo, k_lo, dx_hi, k_hi in V05_STIFF_CF_FORWARD:
            stiff_denom_specs.append(("forward", dx_lo, k_lo, dx_hi, k_hi))
    for rep in range(2):
        for dx_lo, k_lo, dx_hi, k_hi in V05_STIFF_CF_REVERSE:
            stiff_denom_specs.append(("reverse", dx_lo, k_lo, dx_hi, k_hi))

    for i, (direction, dx_lo, k_lo, dx_hi, k_hi) in enumerate(stiff_denom_specs):
        tx, ty, x, y, sx, sy, sz, rel_m = _rand_geom_base()
        g_mag = round(int(rng.integers(383, 579)) * 0.01, 2) if i % 2 == 0 else round(int(rng.integers(1083, 1219)) * 0.01, 2)
        m = _sample_disjoint_bands(rng, tb["rigid_mass"], 2)
        mu = _sample_disjoint_bands(rng, tb["friction"], 2)
        yf = _sample_disjoint_bands(rng, ((19.0, 23.0),), 1)
        n_ld, _ = _sample_elastic_probe(rng, V04_NORMAL_LOAD_BANDS["test"], V05_STRESS_IRREG_DX_MM, k_hi, yf, irregular_n_only=True)
        # Ensure both arms strictly elastic
        assert is_probe_strictly_elastic(k_lo, yf, n_ld, dx_lo) == (True, True)
        assert is_probe_strictly_elastic(k_hi, yf, n_ld, dx_hi) == (True, True)
        fc_clean = 0.5 * (k_lo * (dx_lo / 1000.0) + k_hi * (dx_hi / 1000.0))
        w_s, w_d, r1 = sample_non_divisible_noisy_str(m * g_mag, [int(round(g_mag*100))], "weight", rng, 0.005, 0.012, 3)
        fb_s, fb_d, r2 = sample_non_divisible_noisy_str(mu * n_ld, [int(round(n_ld*100))], "breakaway", rng, 0.005, 0.012, 3)
        fc_s, fc_d, r3 = sample_non_divisible_noisy_str(fc_clean, [int(round(dx_lo*10)), int(round(dx_hi*10))], "spring", rng, 0.005, 0.012, 3)
        rejects += (r1 + r2 + r3)
        obs_low = {"probe_normal_n": n_ld, "probe_dx_mm": dx_lo, "w_str": w_s, "fb_str": fb_s, "fc_str": fc_s, "w_delta": w_d, "fb_delta": fb_d, "fc_delta": fc_d}
        obs_high = {"probe_normal_n": n_ld, "probe_dx_mm": dx_hi, "w_str": w_s, "fb_str": fb_s, "fc_str": fc_s, "w_delta": w_d, "fb_delta": fb_d, "fc_delta": fc_d}
        w_low, m_low = _build_rigid_world(g_mag, tx, ty, x, y, sx, sy, sz, m, mu, float(k_lo), yf, rel_m, n_ld, dx_lo)
        w_high, m_high = _build_rigid_world(g_mag, tx, ty, x, y, sx, sy, sz, m, mu, float(k_hi), yf, rel_m, n_ld, dx_hi)
        if verifier is not None:
            r_lo = verifier.verify_rollout(w_low, duration_s=0.30)
            r_hi = verifier.verify_rollout(w_high, duration_s=0.30)
            assert bool(r_lo["passed"] and r_lo.get("rest_stable", True)) and bool(r_hi["passed"] and r_hi.get("rest_stable", True))
        swap = bool(rng.random() < 0.5)
        pid = f"cf5_sden_{i:02d}"
        pair_items = [
            ("LOW", "B" if swap else "A", w_low, m_low, obs_low),
            ("HIGH", "A" if swap else "B", w_high, m_high, obs_high),
        ]
        pair_items.sort(key=lambda t: t[1])
        hi_slot = "A" if swap else "B"
        for role, slot, w_arm, m_arm, o_arm in pair_items:
            rec_a = _pack_cf_arm(f"{pid}_{slot}", pid, "cf_stiff_wide_denom", role, slot, hi_slot, w_arm, m_arm, o_arm)
            rec_a["cf_stiff_direction"] = direction
            records.append(rec_a)

    # Group 4: 8 cf_stiff_wide_num (fixed unseen dx in {1.3, 1.7} mm, wide k_lo vs k_hi, noisy 3-dec F_c)
    stiff_num_specs = (
        (1.3, 1275, 2540), (1.7, 1390, 2680), (1.3, 1520, 3620), (1.7, 1690, 3940),
        (1.3, 1310, 3780), (1.7, 1460, 2590), (1.3, 1620, 3990), (1.7, 1730, 3660),
    )
    for i, (dx_mm, k_lo, k_hi) in enumerate(stiff_num_specs):
        tx, ty, x, y, sx, sy, sz, rel_m = _rand_geom_base()
        g_mag = round(int(rng.integers(383, 579)) * 0.01, 2) if i % 2 == 0 else round(int(rng.integers(1083, 1219)) * 0.01, 2)
        m = _sample_disjoint_bands(rng, tb["rigid_mass"], 2)
        mu = _sample_disjoint_bands(rng, tb["friction"], 2)
        yf = _sample_disjoint_bands(rng, ((19.0, 23.0),), 1)
        n_ld, _ = _sample_elastic_probe(rng, V04_NORMAL_LOAD_BANDS["test"], (dx_mm,), k_hi, yf, irregular_n_only=True)
        w_s, w_d, r1 = sample_non_divisible_noisy_str(m * g_mag, [int(round(g_mag*100))], "weight", rng, 0.005, 0.012, 3)
        fb_s, fb_d, r2 = sample_non_divisible_noisy_str(mu * n_ld, [int(round(n_ld*100))], "breakaway", rng, 0.005, 0.012, 3)
        fc_lo_s, fc_lo_d, r3 = sample_non_divisible_noisy_str(k_lo * (dx_mm/1000.0), [int(round(dx_mm*10))], "spring", rng, 0.005, 0.012, 3)
        fc_hi_s, fc_hi_d, r4 = sample_non_divisible_noisy_str(k_hi * (dx_mm/1000.0), [int(round(dx_mm*10))], "spring", rng, 0.005, 0.012, 3)
        rejects += (r1 + r2 + r3 + r4)
        obs_low = {"probe_normal_n": n_ld, "probe_dx_mm": dx_mm, "w_str": w_s, "fb_str": fb_s, "fc_str": fc_lo_s, "w_delta": w_d, "fb_delta": fb_d, "fc_delta": fc_lo_d}
        obs_high = {"probe_normal_n": n_ld, "probe_dx_mm": dx_mm, "w_str": w_s, "fb_str": fb_s, "fc_str": fc_hi_s, "w_delta": w_d, "fb_delta": fb_d, "fc_delta": fc_hi_d}
        w_low, m_low = _build_rigid_world(g_mag, tx, ty, x, y, sx, sy, sz, m, mu, float(k_lo), yf, rel_m, n_ld, dx_mm)
        w_high, m_high = _build_rigid_world(g_mag, tx, ty, x, y, sx, sy, sz, m, mu, float(k_hi), yf, rel_m, n_ld, dx_mm)
        if verifier is not None:
            r_lo = verifier.verify_rollout(w_low, duration_s=0.30)
            r_hi = verifier.verify_rollout(w_high, duration_s=0.30)
            assert bool(r_lo["passed"] and r_lo.get("rest_stable", True)) and bool(r_hi["passed"] and r_hi.get("rest_stable", True))
        swap = bool(rng.random() < 0.5)
        pid = f"cf5_snum_{i:02d}"
        pair_items = [
            ("LOW", "B" if swap else "A", w_low, m_low, obs_low),
            ("HIGH", "A" if swap else "B", w_high, m_high, obs_high),
        ]
        pair_items.sort(key=lambda t: t[1])
        hi_slot = "A" if swap else "B"
        for role, slot, w_arm, m_arm, o_arm in pair_items:
            records.append(_pack_cf_arm(f"{pid}_{slot}", pid, "cf_stiff_wide_num", role, slot, hi_slot, w_arm, m_arm, o_arm))

    return records, {"n_pairs": len(records) // 2, "non_divisible_rejects": rejects}


def build_v05_noisy_train_corpus(train_records_repaired: list[dict], seed: int = 202659) -> tuple[list[dict], dict]:
    """Build Wave 11B variable-precision noisy training corpus (20% clean4, 40% round2, 40% noisy1.5% 3-dec)
    with deterministic observed-quotient supervision targets (`Q_codec(y_obs / d)`) and strict train/test disjointness!"""
    rng = np.random.default_rng(seed)
    out: list[dict] = []
    mode_counts = {"clean4": 0, "round2": 0, "noisy15": 0}
    rejects = 0

    for idx, rec in enumerate(train_records_repaired):
        r = copy.deepcopy(rec)
        style = int(r["meta"].get("prompt_style", 0))
        cw = PhyselWorld.from_physir(r["physir_json"], fmt="json")
        # Assign stratified noise mode (20% clean4, 40% round2, 40% noisy15)
        slot = idx % 10
        if slot < 2:
            obs_mode = "clean4"
            obs_list = _make_clean_obs_list(r["meta"], decimals=4)
        elif slot < 6:
            obs_mode = "round2"
            obs_list = _make_clean_obs_list(r["meta"], decimals=2)
        else:
            obs_mode = "noisy15"
            obs_list, rej = _make_noisy_obs_list(r["meta"], rng, noise_lo=0.005, noise_hi=0.015, decimals=3)
            rejects += rej
        mode_counts[obs_mode] += 1

        r["v05_obs_mode"] = obs_mode
        r["obs_measurements"] = obs_list
        r["prompt_derived_hard"] = describe_derived_hard_from_obs(r["meta"], obs_list, style=style)

        # Deterministic observed-quotient supervision target (so noisy input -> exact rounded quotient!)
        w_q, calc_q, oq = build_observed_quotient_world_and_calc(cw, r["meta"], obs_list)
        r["obs_quotients"] = oq
        fd_q = encode_world_codec(w_q, "full_decimal", canonicalize=True, canon_mode="closest_identity")
        op10_q = encode_world_codec(w_q, "opaque_10bit", canonicalize=True, canon_mode="closest_identity")
        r["targets"]["full_decimal_hard_obs"] = fd_q
        r["targets"]["opaque_10bit_hard_obs"] = op10_q
        r["targets"]["full_decimal_calc_hard_obs"] = calc_q + "\n" + fd_q
        out.append(r)

    return out, {"n_train": len(out), "mode_counts": mode_counts, "non_divisible_rejects": rejects}


# ------------------------------------------------------------------
# Phase 0 Diagnostic Shortcut Attacks (Astra P0-1, P0-2)
# ------------------------------------------------------------------

def run_v05_bench11_shortcut_attacks(
    suites: dict[str, list[dict]],
    cf40_records: list[dict],
    train_records: list[dict],
) -> dict[str, Any]:
    """Run all 5 diagnostic shortcut attacks + Best_Constant_Per_Dx_Oracle + CF_Numerator_Only_Oracle."""
    # Allowed test candidate sets (giving attacker full knowledge of test bands as worst-case diagnostic!)
    test_m_grid = sorted({
        round(c * 0.01, 2)
        for lo, hi in MATERIAL_BANDS["test"]["mass_all"]
        for c in range(int(round(lo * 100)), int(round(hi * 100)) + 1)
    })
    test_mu_grid = sorted({
        round(c * 0.01, 2)
        for lo, hi in MATERIAL_BANDS["test"]["friction"]
        for c in range(int(round(lo * 100)), int(round(hi * 100)) + 1)
    })

    # Compute train band prototypes & coarse reciprocal LUT (4 buckets over train gravities)
    train_m_med = float(np.median([o["mass"] for r in train_records for o in r["meta"]["objects"]]))
    train_mu_med = float(np.median([o["friction"] for r in train_records for o in r["meta"]["objects"]]))
    train_k_med = float(np.median([o["stiffness"] for r in train_records for o in r["meta"]["objects"]]))

    def _audit_suite_attacks(recs: list[dict], decimals_obs: int) -> dict[str, Any]:
        tot = 0
        suffix_exact_m = suffix_exact_mu = 0
        suffix_interval_m = suffix_interval_mu = 0
        cand_prod_m = cand_prod_mu = 0
        band_proto_m5 = denom_only_m5 = coarse_lut_m5 = 0
        non_div_w = non_div_fb = non_div_fc = 0

        for r in recs:
            g_mag = abs(float(r["meta"]["gravity_z"]))
            g_int = int(round(g_mag * 100))
            for obj, obs in zip(r["meta"]["objects"], r["obs_measurements"]):
                tot += 1
                m_gt, mu_gt, k_gt = float(obj["mass"]), float(obj["friction"]), float(obj["stiffness"])
                n_ld, dx_mm = float(obs["probe_normal_n"]), float(obs["probe_dx_mm"])
                n_int, dx_int = int(round(n_ld * 100)), int(round(dx_mm * 10))
                w_obs, fb_obs = float(obs["w_str"]), float(obs["fb_str"])

                # 0. Exact post-serialization non-divisibility audit (on 3-dec suites)
                if decimals_obs == 3:
                    non_div_w += int(check_obs_non_divisible(obs["w_str"], [g_int], "weight"))
                    non_div_fb += int(check_obs_non_divisible(obs["fb_str"], [n_int], "breakaway"))
                    non_div_fc += int(check_obs_non_divisible(obs["fc_str"], [dx_int], "spring"))

                # 1. Exact MG mod 1000 suffix attack (only defined on 4-dec strings!)
                if len(obs["w_str"].split(".")[1]) == 4:
                    w_suf = int(round(w_obs * 10000)) % 1000
                    c_m = [M for M in range(1, 101) if (M * g_int) % 1000 == w_suf]
                    if len(c_m) == 1 and c_m[0] == int(round(m_gt * 100)):
                        suffix_exact_m += 1
                if len(obs["fb_str"].split(".")[1]) == 4:
                    f_suf = int(round(fb_obs * 10000)) % 1000
                    c_f = [F for F in range(1, 101) if (F * n_int) % 1000 == f_suf]
                    if len(c_f) == 1 and c_f[0] == int(round(mu_gt * 100)):
                        suffix_exact_mu += 1

                # 2. Suffix_Interval_Search (Astra P0-1: last-digit match after rounding to `decimals_obs`, knowing test bands!)
                scale = 10 ** decimals_obs
                w_last = int(round(w_obs * scale)) % 10
                c_im = [mv for mv in test_m_grid if int(round(round(mv * g_mag, decimals_obs) * scale)) % 10 == w_last]
                if len(c_im) == 1 and abs(c_im[0] - m_gt) < 1e-6:
                    suffix_interval_m += 1
                f_last = int(round(fb_obs * scale)) % 10
                c_if = [fv for fv in test_mu_grid if int(round(round(fv * n_ld, decimals_obs) * scale)) % 10 == f_last]
                if len(c_if) == 1 and abs(c_if[0] - mu_gt) < 1e-6:
                    suffix_interval_mu += 1

                # 3. Candidate_Product_Match (oracle knowing test bands picking argmin |mv * g - w_obs|; checks band-lookup power)
                best_m = min(test_m_grid, key=lambda mv: abs(mv * g_mag - w_obs))
                best_mu = min(test_mu_grid, key=lambda fv: abs(fv * n_ld - fb_obs))
                if abs(best_m - m_gt) / m_gt < 0.05:
                    cand_prod_m += 1
                if abs(best_mu - mu_gt) / mu_gt < 0.05:
                    cand_prod_mu += 1

                # 4. Band_Prototype & Denominator_Only (ignores numerator W_obs!)
                proto_m = 0.20 if obj["regime"] == "elastoplastic" else 0.45
                if abs(proto_m - m_gt) / m_gt < 0.05:
                    band_proto_m5 += 1
                if abs(train_m_med - m_gt) / m_gt < 0.05:
                    denom_only_m5 += 1

                # 5. Coarse_Reciprocal_LUT (2 coarse gravity buckets: interp center 4.80, extrap center 11.50)
                g_buck = 4.80 if g_mag < 8.0 else 11.50
                m_lut = w_obs / g_buck
                if abs(m_lut - m_gt) / m_gt < 0.05:
                    coarse_lut_m5 += 1

        return {
            "n_objects": tot,
            "non_divisible_pct": (
                {
                    "weight": round(100.0 * non_div_w / max(tot, 1), 2),
                    "breakaway": round(100.0 * non_div_fb / max(tot, 1), 2),
                    "spring": round(100.0 * non_div_fc / max(tot, 1), 2),
                }
                if decimals_obs == 3 else None
            ),
            "mg_mod1000_exact_unique_pct": {"mass": round(100.0 * suffix_exact_m / tot, 2), "friction": round(100.0 * suffix_exact_mu / tot, 2)},
            "suffix_interval_unique_pct": {"mass": round(100.0 * suffix_interval_m / tot, 2), "friction": round(100.0 * suffix_interval_mu / tot, 2)},
            "candidate_product_match_5pct": {"mass": round(100.0 * cand_prod_m / tot, 2), "friction": round(100.0 * cand_prod_mu / tot, 2)},
            "band_prototype_5pct": round(100.0 * band_proto_m5 / tot, 2),
            "denominator_only_5pct": round(100.0 * denom_only_m5 / tot, 2),
            "coarse_reciprocal_lut_5pct": round(100.0 * coarse_lut_m5 / tot, 2),
        }

    # Best-Possible Constant-Per-dx Oracle on all 16 `cf_stiff_wide_denom` pairs (Astra P0-2 Gate 03!)
    stiff_pairs: dict[str, dict[str, dict]] = {}
    for r in cf40_records:
        if r["cf_type"] == "cf_stiff_wide_denom":
            stiff_pairs.setdefault(r["cf_pair_id"], {})[r["cf_arm"]] = r

    # Exhaustively optimize constant k_const(dx) independently for every dx present to find true upper bound!
    all_dx = sorted({float(arm["meta"]["objects"][0]["probe_dx_mm"]) for arms in stiff_pairs.values() for arm in arms.values()})
    # For each dx, find all candidate k values from the union of endpoints of 5% intervals
    best_c_by_dx = {}
    for dx in all_dx:
        ks = [float(arm["meta"]["objects"][0]["stiffness"]) for arms in stiff_pairs.values() for arm in arms.values() if float(arm["meta"]["objects"][0]["probe_dx_mm"]) == dx]
        cands = sorted(set(ks + [0.5 * (a + b) for a in ks for b in ks]))
        best_c = max(cands, key=lambda c: sum(abs(c - k) / k < 0.05 for k in ks))
        best_c_by_dx[dx] = best_c

    # Check exact pair pass count (and also optimize jointly over pairs for forward & reverse!)
    const_pass = 0
    for pid, arms in stiff_pairs.items():
        lo_o, hi_o = arms["LOW"]["meta"]["objects"][0], arms["HIGH"]["meta"]["objects"][0]
        c_lo = best_c_by_dx[float(lo_o["probe_dx_mm"])]
        c_hi = best_c_by_dx[float(hi_o["probe_dx_mm"])]
        gt_ratio = hi_o["stiffness"] / lo_o["stiffness"]
        pr_ratio = c_hi / max(c_lo, 1e-6)
        ok = (
            c_hi > c_lo
            and abs(c_lo - lo_o["stiffness"]) / lo_o["stiffness"] < 0.05
            and abs(c_hi - hi_o["stiffness"]) / hi_o["stiffness"] < 0.05
            and abs(pr_ratio / gt_ratio - 1.0) < 0.08
        )
        const_pass += int(ok)

    # Exact 5%-tolerance interval endpoint sweep (open intervals (0.95*k, 1.05*k)) for provable upper bound (Astra Gate 03)
    def _max_interval_hits(ks: list[float]) -> int:
        events = []
        for k in ks:
            events.append((0.95 * k, 1))
            events.append((1.05 * k, -1))
        # Sort by coordinate; at ties process closing (-1) before opening (+1) for strict `< 0.05` open intervals!
        events.sort(key=lambda e: (e[0], e[1]))
        cur = best = 0
        for _, delta in events:
            cur += delta
            if cur > best:
                best = cur
        return best

    fwd_ks = [float(arms["LOW"]["meta"]["objects"][0]["stiffness"]) for arms in stiff_pairs.values() if arms["LOW"].get("cf_stiff_direction") == "forward"]
    rev_ks = [float(arms["HIGH"]["meta"]["objects"][0]["stiffness"]) for arms in stiff_pairs.values() if arms["HIGH"].get("cf_stiff_direction") == "reverse"]
    max_fwd = _max_interval_hits(fwd_ks)
    max_rev = _max_interval_hits(rev_ks)
    provable_upper_bound_pct = round(100.0 * (max_fwd + max_rev) / max(len(stiff_pairs), 1), 2)

    return {
        "clean4_elastic": _audit_suite_attacks(suites["clean4_elastic"], 4),
        "round2": _audit_suite_attacks(suites["round2"], 2),
        "noisy15": _audit_suite_attacks(suites["noisy15"], 3),
        "unseen_irreg_dx": _audit_suite_attacks(suites["unseen_irreg_dx"], 3),
        "best_constant_per_dx_stiff_cf16": {
            "n_pairs": len(stiff_pairs),
            "greedy_per_dx_pass_pct": round(100.0 * const_pass / max(len(stiff_pairs), 1), 2),
            "provable_upper_bound_pct": provable_upper_bound_pct,
            "max_fwd_hits_of_8": max_fwd,
            "max_rev_hits_of_8": max_rev,
        },
    }
