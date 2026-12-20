"""Nuxel v2.0 Dual-View Multimodal VLM Scaling & Active-Probing Closed-Loop Corpus (`Bench-V2-VLM`).

Exercises ALL Nuxel v2.0 interaction-native grammar extensions (`D` Barr taper/bend, `M` restitution/yield
uncertainty, `SP` local surface friction patch, `J` + `JP` inline spatial-anchor revolute/prismatic joints
on non-table parents, true-hollow open-top multi-wall CSG cavities) with:
  1. Strict disjoint Train vs Val/Test parameter bands across all continuous physical & deformation fields.
  2. Dual-mode supervision from the exact same calibrated 448x448 dual-view Blender 5.0.1 Cycles scenes:
     - Mode 1 (`v20_full`): zero-geometry-leakage physics prompt -> VLM infers all 3D geometry, Barr D,
       cavities, SP patch pose/radius, J+JP joints, and binds non-visual physics from RGB + prompt.
     - Mode 2 (`v20_c0_vision_only`): vision-only C0 initialization prompt (ambient gravity ONLY; zero
       hidden mass/CoM/stiffness/yield/oil-mu/restitution/joint-type!) -> VLM outputs honest C0 world
       with wide uncertainty priors ready for real MuJoCo 4.1.0 `plan_safe_probe` -> `TokenPatch` closed-loop!
  3. Zero-leakage Phase-0 audit: canonical SHA-256 disjointness, analytical 3D camera non-clipping audit
     in both views, strict 1-round `full_decimal_anchored` idempotence, and MuJoCo 4.1.0 GT pre-verification.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

import numpy as np

from .bridges.blender_bridge import superquadric_mesh_arrays
from .canonical import canonicalize_world
from .field import PhysicsField
from .interactions import JointEdge, SurfacePatchEdge
from .primitives import GaussianParam, MaterialBelief, Nuxel, NuxelBody
from .tokenizer import decode_world_codec, encode_world_codec
from .v05_multimodal import MM_CAMERAS, MM_COLOR_PALETTE, project_world_points
from .v06_stats import sha256_text, stable_seed
from .world import NuxelWorld

V20_ARCHETYPES: tuple[str, ...] = (
    "A1_tapered_hollow_vessel",
    "A2_bent_handle_eccentric",
    "A3_articulated_chest",
    "A4_oil_patch_bounce",
)

V20_COLORS: tuple[str, ...] = ("crimson", "cobalt", "amber", "emerald", "violet", "teal")

V20_FIELD_DAMP: float = 0.01

# Dedicated calibrated dual-view cameras for Bench-V2-VLM (448x448):
# - View 1 (`oblique_full`): close-up 3D oblique inspection view (~110-150 px objects; crystal-clear hollow rim,
#   Barr taper, Barr-bent side handle, and joint cue; 0% clipping of all dynamic bodies & SP patches).
# - View 2 (`topdown_zoom`): full tabletop metric orthographic-like view ([-0.535, +0.535]m, 2.39 mm/px; sees 100%
#   of tabletop corners, dynamic bodies, and SP patches with >= 15 px margin).
V20_CAMERAS: dict[str, dict[str, Any]] = {
    "oblique_full": {
        "loc": (0.48, -0.48, 0.44),
        "target": (0.0, 0.0, 0.05),
        "lens_mm": 36.0,
        "sensor_width_mm": 36.0,
        "res": 448,
    },
    "topdown_zoom": {
        "loc": (0.0, 0.0, 1.04),
        "target": (0.0, 0.0, 0.0),
        "lens_mm": 35.0,
        "sensor_width_mm": 36.0,
        "res": 448,
    },
}

# Strictly globally disjoint Train vs Val/Test bands across EVERY final encoded v2.0 scalar
# (including per-nuxel masses mass_p0/mass_p1, total body mass, stiffness, yield, friction, restitution, Barr D, SP, J)!
V20_BANDS: dict[str, dict[str, tuple[tuple[float, float], ...]]] = {
    "train": {
        "mass": ((0.46, 0.56), (0.82, 0.90)),
        "mass_fragile": ((0.10, 0.13),),
        "mass_lid": ((0.22, 0.26), (0.38, 0.42)),
        "mass_p0": ((0.38, 0.42), (0.84, 0.90)),
        "mass_p1": ((0.14, 0.17), (0.38, 0.42)),
        "friction": ((0.22, 0.42), (0.68, 0.88)),
        "stiffness_low": ((2000.0, 3800.0),),
        # Unified stiffness_high & yield_stiff shared identically across A1-stiff, A2, A3-lid, AND A4 -> 0 text shortcut!
        "stiffness_high": ((18000.0, 26000.0), (36000.0, 44000.0)),
        "yield_fragile": ((5.5, 7.2), (10.5, 13.0)),
        "yield_stiff": ((420.0, 500.0), (620.0, 720.0)),
        # Bimodal restitution (dead-drop clay vs bouncy elastomer) & bimodal SP mu (slick oil vs matte stain)
        # creating bimodal latent states evaluated against 6 fixed-prior baselines.
        "restitution_low": ((0.02, 0.06), (0.14, 0.18)),
        "restitution_high": ((0.40, 0.48), (0.68, 0.78)),
        "taper": ((0.12, 0.20), (0.30, 0.38)),
        "bend": ((1.80, 2.70), (3.90, 4.80)),
        "sp_mu_slick": ((0.030, 0.055), (0.105, 0.135)),
        "sp_mu_matte": ((0.360, 0.440), (0.640, 0.740)),
        "sp_r": ((0.105, 0.125), (0.150, 0.170)),
        "stroke_ratio": ((0.55, 0.70), (0.90, 1.05)),
    },
    "test": {
        "mass": ((0.62, 0.74),),
        "mass_fragile": ((0.18, 0.21),),
        "mass_lid": ((0.28, 0.34),),
        "mass_p0": ((0.64, 0.72),),
        "mass_p1": ((0.28, 0.32),),
        "friction": ((0.48, 0.62),),
        "stiffness_low": ((4600.0, 6200.0),),
        "stiffness_high": ((28000.0, 34000.0),),
        "yield_fragile": ((7.8, 9.8),),
        "yield_stiff": ((520.0, 600.0),),
        "restitution_low": ((0.08, 0.12),),
        "restitution_high": ((0.52, 0.62),),
        "taper": ((0.22, 0.28),),
        "bend": ((3.00, 3.60),),
        "sp_mu_slick": ((0.065, 0.095),),
        "sp_mu_matte": ((0.480, 0.580),),
        "sp_r": ((0.130, 0.145),),
        "stroke_ratio": ((0.75, 0.86),),
    },
}

FORBIDDEN_V20_GEOM_TERMS: tuple[str, ...] = (
    "xy=", "xyz=", "pos=", "size=", "radius=", "wall=", "taper=", "bend=",
    "kx=", "ky=", "bk=", "ba=", "pivot=", "hollow", "solid", "cup", "mug",
    "chest", "drawer", "lid", "handle", "box", "cylinder", "left", "right",
    "front", "back", "dimensions", "mm)", "cm)", "patch_xy", "patch_r",
)

V20_SYSTEM_PROMPT = (
    "Compile the calibrated physical scene directly into Nuxel v2.0 FullDecimal-Anchored format (no Blender/code).\n"
    "Multimodal views (448x448): View1 oblique_full loc=(0.48,-0.48,0.44)->(0,0,0.05) f=36mm/36mm; "
    "View2 topdown_zoom loc=(0,0,1.04)->(0,0,0) f=35mm/36mm ([-0.535,+0.535]m, 2.39mm/px). "
    "Table z=0 has 10cm checkerboard + 10cm +X crimson / +Y emerald origin cross.\n"
    "Rules: fixed table top z=0 (center z=-sz, mass=50.00, mu=0.50, k=5000, Fy=500.0, rel=0). "
    "Infer ALL 3D poses, sizes, Barr taper/bend D, hollow cavities (sign=-1, parent=1, m=0, rel_m=0), "
    "secondary solid attachments (use aux_attachment_mass ONLY if a secondary solid part is visible in RGB), "
    "oil patch SP xy/radius (use aux_surface_mu ONLY if a dark circular tabletop patch is visible in RGB), "
    "and joint type/axis/pivot J/JP from RGB (revolute lim=2.00*stroke_ratio rad, prismatic lim=0.18*stroke_ratio m). "
    "When prompt provides physics values, bind by color tag; in vision-only C0 mode, emit conservative uncertainty priors.\n"
    "Schema (<W>...</W>, SI ties-to-even, zero='0'):\n"
    "F(6)=[gx,gy,gz,L_ref,M_ref,damp]; B(3)=[regime,container(-|idx),fill];\n"
    "P(20)=[meta=(tentative<<5)|(level<<3)|(neg<<2)|q_max_idx,parent,x,y,z,qa,qb,qc,sx,sy,sz,e1,e2,m,mu,k,Fy,rel_m,rel_mu,rel_k];\n"
    "D(4)=[kx,ky,bk,ba] (after P if deformed); M(3)=[e,rel_e,rel_fy] (after P/D if e!=0.10 or rel_e>0 or rel_fy>0.10);\n"
    "SP(5..6)=[px,py,pz,mu,r[,rel_mu]] (inside host B); "
    "J(8)=[jtype(0=prism,1=rev,2=locked),ppx,ppy,ppz,axis_id(0..5),lim,sfric,damp] + optional JP(3)=[ax,ay,az] (inside child B)."
)


def _sample_bands(rng: np.random.Generator, bands: tuple[tuple[float, float], ...], decimals: int) -> float:
    lo, hi = bands[int(rng.integers(0, len(bands)))]
    val = float(rng.uniform(lo, hi))
    return float(round(val, decimals))


def _make_table_v20(rng: np.random.Generator, split: str) -> tuple[NuxelBody, dict[str, Any]]:
    # Keep table strictly inside View 1 (oblique_full) frame!
    tx = round(float(rng.uniform(0.42, 0.50)), 2)
    ty = round(float(rng.uniform(0.42, 0.50)), 2)
    if ty > tx:
        tx, ty = ty, tx
    tz = 0.02
    tb = NuxelBody(
        "table",
        "fixed",
        [
            Nuxel(
                "p0",
                [0.0, 0.0, -tz],
                [1.0, 0.0, 0.0, 0.0],
                [tx, ty, tz],
                [0.05, 0.05],
                belief=MaterialBelief(
                    mass_kg=GaussianParam(50.0, 0.0),
                    friction=GaussianParam(0.50, 0.0),
                    stiffness_npm=GaussianParam(5000.0, 0.0),
                    damping_ratio=GaussianParam(0.6, 0.05),
                    yield_force_n=GaussianParam(500.0, 0.0),
                    restitution=GaussianParam(0.10, 0.0),
                ),
            )
        ],
    )
    return tb, {"tx": tx, "ty": ty, "tz": tz}


def _belief_full(m: float, mu: float, k: float, fy: float, e: float, rel_m: float = 0.10, rel_mu: float = 0.10, rel_k: float = 0.10, rel_fy: float = 0.10, rel_e: float = 0.0) -> MaterialBelief:
    return MaterialBelief(
        mass_kg=GaussianParam(m, round(m * rel_m, 6)),
        friction=GaussianParam(mu, round(mu * rel_mu, 6)),
        stiffness_npm=GaussianParam(k, round(k * rel_k, 6)),
        damping_ratio=GaussianParam(0.6, 0.05),
        yield_force_n=GaussianParam(fy, round(fy * rel_fy, 6)),
        restitution=GaussianParam(e, round(e * rel_e, 6)),
    )


def _c0_prior_belief(m_guess: float = 0.85, mu_guess: float = 0.45, k_guess: float = 15000.0, fy_guess: float = 30.0, e_guess: float = 0.45) -> MaterialBelief:
    """Honest high-uncertainty C0 visual prior for Mode-2 active probing (zero hidden-property leakage!)."""
    return MaterialBelief(
        mass_kg=GaussianParam(m_guess, round(m_guess * 0.45, 6)),
        friction=GaussianParam(mu_guess, round(mu_guess * 0.35, 6)),
        stiffness_npm=GaussianParam(k_guess, round(k_guess * 0.45, 6)),
        damping_ratio=GaussianParam(0.6, 0.05),
        yield_force_n=GaussianParam(fy_guess, round(fy_guess * 0.35, 6)),
        restitution=GaussianParam(e_guess, round(e_guess * 0.35, 6)),
    )


def _build_a1_tapered_hollow_vessel(rng: np.random.Generator, split: str, g_mag: float) -> tuple[NuxelWorld, NuxelWorld, dict[str, Any]]:
    """A1: Barr-tapered hollow (or solid Mode-2 twin) ceramic/polymer vessel with non-default restitution M."""
    bcfg = V20_BANDS["train" if split == "train" else "test"]
    table, tmeta = _make_table_v20(rng, split)
    color = str(V20_COLORS[int(rng.integers(0, len(V20_COLORS)))])

    r = round(float(rng.uniform(0.055, 0.085)), 3)
    h = round(float(rng.uniform(0.060, 0.095)), 3)
    wall = round(float(rng.uniform(0.011, 0.016)), 3)
    kx = _sample_bands(rng, bcfg["taper"], 2)
    if rng.random() < 0.5:
        kx = -kx
    ky = kx
    x = round(float(rng.uniform(-0.20, 0.20)), 3)
    y = round(float(rng.uniform(-0.20, 0.20)), 3)

    is_fragile = bool(rng.random() < 0.5)
    is_hollow = bool(rng.random() < 0.5)  # 50/50 open-top hollow tapered cup vs solid tapered frustum (real Hollow F1!)
    m = _sample_bands(rng, bcfg["mass_fragile"] if is_fragile else bcfg["mass"], 2)
    mu = _sample_bands(rng, bcfg["friction"], 2)
    k = _sample_bands(rng, bcfg["stiffness_low"] if is_fragile else bcfg["stiffness_high"], 0)
    fy = _sample_bands(rng, bcfg["yield_fragile"] if is_fragile else bcfg["yield_stiff"], 1)
    e_val = _sample_bands(rng, bcfg["restitution_high"] if rng.random() < 0.5 else bcfg["restitution_low"], 2)
    aux_att_m = _sample_bands(rng, bcfg["mass_p1"], 2)
    aux_sp_mu = _sample_bands(rng, bcfg["sp_mu_slick"] if rng.random() < 0.5 else bcfg["sp_mu_matte"], 4)

    zc = round(h, 4)  # Flush on z=0 tabletop (zero 1mm drop impact!)
    bel = _belief_full(m, mu, k, fy, e_val)
    nuxels = [
        Nuxel("p0", [x, y, zc], [1, 0, 0, 0], [r, r, h], [0.20, 1.00], belief=bel, taper=[kx, ky]),
    ]
    if is_hollow:
        r_c = round(max(0.012, r - wall), 4)
        h_c = round(max(0.012, h - 0.5 * wall), 4)
        z_c = round(zc + wall, 4)
        bel_c = copy.deepcopy(bel)
        bel_c.mass_kg = GaussianParam(0.0, 0.0)
        nuxels.append(
            Nuxel(
                "p1", [x, y, z_c], [1, 0, 0, 0], [r_c, r_c, h_c], [0.20, 1.00],
                belief=bel_c, sign=-1, level=1, parent_pid="p0", taper=[kx, ky],
            )
        )
    body = NuxelBody("vessel", "rigid", nuxels)
    w_gt = NuxelWorld(field=PhysicsField(gravity_mps2=np.array([0.0, 0.0, -g_mag]), env_damping=V20_FIELD_DAMP), bodies=[table, body])

    # C0 vision-only world: preserves exact visual geometry with conservative yield prior (safe tactile pinch!)
    w_c0 = copy.deepcopy(w_gt)
    c0_b = w_c0.bodies[1]
    prior = _c0_prior_belief(m_guess=0.45, mu_guess=0.45, k_guess=22000.0, fy_guess=12.0, e_guess=0.45)
    c0_b.nuxels[0].belief = copy.deepcopy(prior)
    if len(c0_b.nuxels) > 1:
        c0_b.nuxels[1].tentative = True
        c0_b.nuxels[1].belief = copy.deepcopy(prior)
        c0_b.nuxels[1].belief.mass_kg = GaussianParam(0.0, 0.0)

    meta = {
        "archetype": "A1_tapered_hollow_vessel",
        "gravity": -g_mag,
        "table": tmeta,
        "objects": [{
            "id": "vessel", "color": color, "regime": "rigid", "hollow": is_hollow, "fragile": is_fragile,
            "x": x, "y": y, "z": zc, "sx": r, "sy": r, "sz": h, "wall": wall,
            "taper": [kx, ky], "bend": [0.0, 0.0],
            "mass": m, "aux_attachment_mass": aux_att_m,
            "friction": mu, "stiffness": k, "yield_f": fy, "restitution": e_val,
        }],
        "aux_surface_mu": aux_sp_mu,
        "has_joint": False,
        "has_sp": False,
    }
    return w_gt, w_c0, meta


def _build_a2_bent_handle_eccentric(rng: np.random.Generator, split: str, g_mag: float) -> tuple[NuxelWorld, NuxelWorld, dict[str, Any]]:
    """A2: Multi-nuxel rigid body (main box/cylinder + Barr-bent side handle) with eccentric mass CoM shift + M."""
    bcfg = V20_BANDS["train" if split == "train" else "test"]
    table, tmeta = _make_table_v20(rng, split)
    color = str(V20_COLORS[int(rng.integers(0, len(V20_COLORS)))])

    # Low-profile stable eccentric block (sx/sz >= 2.5 so horizontal CoM push NEVER tips!) + Barr-bent side handle!
    sx = round(float(rng.uniform(0.095, 0.120)), 3)
    sy = round(float(rng.uniform(0.068, 0.088)), 3)
    sz = round(float(rng.uniform(0.028, 0.038)), 3)
    x = round(float(rng.uniform(-0.10, 0.10)), 3)
    y = round(float(rng.uniform(-0.12, 0.12)), 3)
    zc = round(sz, 4)

    # Bent C-handle fused solidly into +X or -X wall of p0 (verified +5.8mm overlap, zero air gap, inside Barr domain!)
    side = 1.0 if rng.random() < 0.5 else -1.0
    bk = _sample_bands(rng, bcfg["bend"], 2)
    ba = 0.0 if side > 0 else 3.14
    hsx = round(float(rng.uniform(0.011, 0.015)), 3)
    hsy = round(float(rng.uniform(0.011, 0.015)), 3)
    hsz_use = round(sz * 0.72, 3)
    max_bk = min(0.85 / max(hsx, hsy, 1e-6), (math.pi - 0.25) / max(hsz_use, 1e-6))
    if bk >= max_bk:
        bk = round(max(1.50, max_bk - 0.20), 2)
    hx = round(x + side * (sx + hsx * 0.55), 4)
    hy = y
    hz = zc

    # Eccentric mass distribution sampled DIRECTLY from matched disjoint bands (0 train/test mass overlap!)
    band_idx = int(rng.integers(0, len(bcfg["mass_p0"])))
    m0 = round(float(rng.uniform(*bcfg["mass_p0"][band_idx])), 2)
    m1 = round(float(rng.uniform(*bcfg["mass_p1"][band_idx])), 2)
    mu = _sample_bands(rng, bcfg["friction"], 2)
    k = _sample_bands(rng, bcfg["stiffness_high"], 0)
    fy = _sample_bands(rng, bcfg["yield_stiff"], 1)
    e_val = _sample_bands(rng, bcfg["restitution_high"] if rng.random() < 0.5 else bcfg["restitution_low"], 2)
    aux_sp_mu = _sample_bands(rng, bcfg["sp_mu_slick"] if rng.random() < 0.5 else bcfg["sp_mu_matte"], 4)

    bel0 = _belief_full(m0, mu, k, fy, e_val)
    bel1 = _belief_full(m1, mu, k, fy, e_val)
    body = NuxelBody("mug_ecc", "rigid", [
        Nuxel("p0", [x, y, zc], [1, 0, 0, 0], [sx, sy, sz], [0.18, 0.18], belief=bel0),
        Nuxel("p1", [hx, hy, zc], [1, 0, 0, 0], [hsx, hsy, hsz_use], [0.50, 0.50], belief=bel1,
              level=1, parent_pid="p0", bend=[bk, ba]),
    ])
    w_gt = NuxelWorld(field=PhysicsField(gravity_mps2=np.array([0.0, 0.0, -g_mag]), env_damping=V20_FIELD_DAMP), bodies=[table, body])

    # C0 vision-only world: naive geometric-density mass prior (p0 heavy, p1 light handle) with honest uncertainty!
    w_c0 = copy.deepcopy(w_gt)
    p0_prior = _c0_prior_belief(m_guess=0.70, mu_guess=0.50, k_guess=40000.0, fy_guess=120.0, e_guess=0.45)
    p1_prior = _c0_prior_belief(m_guess=0.05, mu_guess=0.50, k_guess=40000.0, fy_guess=120.0, e_guess=0.45)
    w_c0.bodies[1].nuxels[0].belief = p0_prior
    w_c0.bodies[1].nuxels[1].belief = p1_prior

    com_gt = body.com_world()
    meta = {
        "archetype": "A2_bent_handle_eccentric",
        "gravity": -g_mag,
        "table": tmeta,
        "objects": [{
            "id": "mug_ecc", "color": color, "regime": "rigid", "hollow": False,
            "x": x, "y": y, "z": zc, "sx": sx, "sy": sy, "sz": sz,
            "handle_x": hx, "handle_y": hy, "handle_z": hz, "handle_side": side,
            "taper": [0.0, 0.0], "bend": [bk, ba],
            "mass_p0": m0, "mass_p1": m1, "mass": round(m0 + m1, 2),
            "aux_attachment_mass": m1,
            "com_gt": [round(float(v), 5) for v in com_gt],
            "friction": mu, "stiffness": k, "yield_f": fy, "restitution": e_val,
        }],
        "aux_surface_mu": aux_sp_mu,
        "has_joint": False,
        "has_sp": False,
    }
    return w_gt, w_c0, meta


def _build_a3_articulated_chest(rng: np.random.Generator, split: str, g_mag: float) -> tuple[NuxelWorld, NuxelWorld, dict[str, Any]]:
    """A3: 2-body articulated chest (heavy rigid hollow base + articulated lid/drawer) with inline J + JP."""
    bcfg = V20_BANDS["train" if split == "train" else "test"]
    table, tmeta = _make_table_v20(rng, split)
    c_idx = rng.choice(len(V20_COLORS), size=2, replace=False)
    col_base, col_lid = str(V20_COLORS[int(c_idx[0])]), str(V20_COLORS[int(c_idx[1])])

    bx = round(float(rng.uniform(-0.15, 0.15)), 3)
    by = round(float(rng.uniform(-0.15, 0.15)), 3)
    # Keep base root clearly separated from table root (0, 0, -0.02) for unambiguous spatial anchor!
    if math.hypot(bx, by) < 0.05:
        bx = 0.08 if bx >= 0 else -0.08
    bsx = round(float(rng.uniform(0.085, 0.115)), 3)
    bsy = round(float(rng.uniform(0.070, 0.095)), 3)
    bsz = round(float(rng.uniform(0.042, 0.058)), 3)
    wall = 0.012
    b_zc = round(bsz, 4)

    lid_h = round(float(rng.uniform(0.012, 0.016)), 3)
    lid_zc = round(2.0 * bsz + lid_h + 0.001, 4)

    jtype = "revolute" if rng.random() < 0.55 else "prismatic"
    m_lid = _sample_bands(rng, bcfg["mass_lid"], 2)
    mu = _sample_bands(rng, bcfg["friction"], 2)
    k = _sample_bands(rng, bcfg["stiffness_high"], 0)
    fy = _sample_bands(rng, bcfg["yield_stiff"], 1)
    e_val = _sample_bands(rng, bcfg["restitution_high"] if rng.random() < 0.5 else bcfg["restitution_low"], 2)
    stroke_ratio = _sample_bands(rng, bcfg["stroke_ratio"], 2)
    aux_sp_mu = _sample_bands(rng, bcfg["sp_mu_slick"] if rng.random() < 0.5 else bcfg["sp_mu_matte"], 4)

    base_bel = _belief_full(5.0, 0.65, 40000.0, 400.0, 0.10, rel_m=0.0, rel_mu=0.0, rel_k=0.0)
    cav_bel = copy.deepcopy(base_bel)
    cav_bel.mass_kg = GaussianParam(0.0, 0.0)
    # Heavy rigid resting hollow chest base (matching Bench-Interact T3 so MuJoCo tests genuine base tip stability!)
    base_body = NuxelBody("chest_base", "rigid", [
        Nuxel("p0", [bx, by, b_zc], [1, 0, 0, 0], [bsx, bsy, bsz], [0.12, 0.12], belief=base_bel),
        Nuxel("p1", [bx, by, round(b_zc + wall, 4)], [1, 0, 0, 0],
              [round(bsx - wall, 4), round(bsy - wall, 4), round(bsz - 0.5 * wall, 4)],
              [0.12, 0.12], belief=cav_bel, sign=-1, level=1, parent_pid="p0"),
    ])

    lid_bel = _belief_full(m_lid, mu, k, fy, e_val)
    lid_body = NuxelBody("chest_lid", "articulated", [
        Nuxel("p0", [bx, by, lid_zc], [1, 0, 0, 0], [bsx, bsy, lid_h], [0.12, 0.12], belief=lid_bel),
    ])

    # Identical hardware damping & static friction for BOTH revolute and prismatic -> ZERO text shortcut for joint type!
    sfric, damp = 0.08, 0.08
    if jtype == "revolute":
        lim_hi = round(2.0 * stroke_ratio, 2)
        pivot = np.array([round(bx - bsx, 4), round(by, 4), round(lid_zc - lid_h, 4)], dtype=float)
        axis = np.array([0.0, -1.0, 0.0], dtype=float)
    else:
        lim_hi = round(0.18 * stroke_ratio, 2)
        pivot = np.array([0.0, 0.0, 0.0], dtype=float)
        axis = np.array([1.0, 0.0, 0.0], dtype=float)

    j_edge = JointEdge(
        eid="e0",
        pair=("chest_base.p0", "chest_lid.p0"),
        joint_type=jtype,
        axis=axis,
        anchor=pivot,
        limits=(0.0, lim_hi),
        damping_belief=GaussianParam(damp, round(damp * 0.1, 4)),
        static_friction_belief=GaussianParam(sfric, round(sfric * 0.1, 4)),
    )
    w_gt = NuxelWorld(
        field=PhysicsField(gravity_mps2=np.array([0.0, 0.0, -g_mag]), env_damping=V20_FIELD_DAMP),
        bodies=[table, base_body, lid_body],
        interactions=[j_edge],
    )

    # C0 vision-only world: lid starts as articulated with neutral "locked" unknown-joint placeholder (J 2),
    # giving ZERO hint of revolute vs prismatic, so `joint_mode` probe discovers & patches J/JP!
    c0_joint = JointEdge(
        eid="e0",
        pair=("chest_base.p0", "chest_lid.p0"),
        joint_type="locked",
        axis=np.array([1.0, 0.0, 0.0], dtype=float),
        anchor=np.zeros(3, dtype=float),
        limits=(0.0, 0.0),
        damping_belief=GaussianParam(1.0, 0.8),
        static_friction_belief=GaussianParam(2.0, 1.5),
    )
    w_c0 = NuxelWorld(
        field=PhysicsField(gravity_mps2=np.array([0.0, 0.0, -g_mag]), env_damping=V20_FIELD_DAMP),
        bodies=[copy.deepcopy(table), copy.deepcopy(base_body), copy.deepcopy(lid_body)],
        interactions=[c0_joint],
    )
    w_c0.bodies[2].regime = "articulated"
    w_c0.bodies[2].nuxels[0].belief = _c0_prior_belief(m_guess=0.30, mu_guess=0.45, k_guess=35000.0, fy_guess=85.0, e_guess=0.45)

    meta = {
        "archetype": "A3_articulated_chest",
        "gravity": -g_mag,
        "table": tmeta,
        "objects": [
            {
                "id": "chest_base", "color": col_base, "regime": "rigid", "hollow": True,
                "x": bx, "y": by, "z": b_zc, "sx": bsx, "sy": bsy, "sz": bsz, "wall": wall,
            },
            {
                "id": "chest_lid", "color": col_lid, "regime": "articulated", "hollow": False,
                "x": bx, "y": by, "z": lid_zc, "sx": bsx, "sy": bsy, "sz": lid_h,
                "mass": m_lid, "friction": mu, "stiffness": k, "yield_f": fy, "restitution": e_val,
            },
        ],
        "aux_surface_mu": aux_sp_mu,
        "has_joint": True,
        "joint": {
            "type": jtype,
            "axis": [float(v) for v in axis],
            "pivot_world": [round(float(v), 4) for v in pivot],
            "stroke_ratio": stroke_ratio,
            "limit_hi": lim_hi,
            "sfric": sfric,
            "damp": damp,
        },
        "has_sp": False,
    }
    return w_gt, w_c0, meta


def _build_a4_oil_patch_bounce(rng: np.random.Generator, split: str, g_mag: float) -> tuple[NuxelWorld, NuxelWorld, dict[str, Any]]:
    """A4: Tabletop with 50/50 visible dark circular SP (bimodal slick oil vs matte dark stain) vs clean dry table
    + bimodal puck (dead-drop urethane vs bouncy elastomer) creating bimodal latent dynamics tested against 6 fixed-prior baselines.
    Conditional on single-object stiff prompts (`A4 + A1_stiff`), SP presence has identical text distributions."""
    bcfg = V20_BANDS["train" if split == "train" else "test"]
    table, tmeta = _make_table_v20(rng, split)
    color = str(V20_COLORS[int(rng.integers(0, len(V20_COLORS)))])

    has_sp = bool(rng.random() < 0.5)
    is_slick_sp = bool(rng.random() < 0.5)
    is_bouncy = bool(rng.random() < 0.5)
    sp_r = _sample_bands(rng, bcfg["sp_r"], 3)
    sp_mu = _sample_bands(rng, bcfg["sp_mu_slick"] if is_slick_sp else bcfg["sp_mu_matte"], 4)
    # Place oil patch well inside tabletop & View 2 [-0.36, +0.36] with safe braking margin even under Lunar gravity!
    px = round(float(rng.uniform(-0.15, 0.15)), 3)
    py = round(float(rng.uniform(-0.15, 0.15)), 3)

    # Place flat bouncy elastomer puck clearly separated from the oil patch so it starts on dry table!
    sx = round(float(rng.uniform(0.038, 0.048)), 3)
    sy = round(float(rng.uniform(0.038, 0.048)), 3)
    sz = round(float(rng.uniform(0.020, 0.026)), 3)
    for _ in range(40):
        bx = round(float(rng.uniform(-0.24, 0.24)), 3)
        by = round(float(rng.uniform(-0.24, 0.24)), 3)
        if (not has_sp) or math.hypot(bx - px, by - py) >= sp_r + max(sx, sy) + 0.045:
            break
    else:
        bx = -0.23 if px >= 0 else 0.23
        by = -0.22 if py >= 0 else 0.22

    m = _sample_bands(rng, bcfg["mass"], 2)
    mu = _sample_bands(rng, bcfg["friction"], 2)
    k = _sample_bands(rng, bcfg["stiffness_high"], 0)
    fy = _sample_bands(rng, bcfg["yield_stiff"], 1)
    e_val = _sample_bands(rng, bcfg["restitution_high"] if is_bouncy else bcfg["restitution_low"], 2)
    aux_att_m = _sample_bands(rng, bcfg["mass_p1"], 2)
    zc = round(sz, 4)

    bel = _belief_full(m, mu, k, fy, e_val)
    block = NuxelBody("bouncer", "rigid", [
        Nuxel("p0", [bx, by, zc], [1, 0, 0, 0], [sx, sy, sz], [0.16, 0.16], belief=bel),
    ])
    interactions: list[Any] = []
    if has_sp:
        interactions.append(
            SurfacePatchEdge(
                eid="e0",
                pair=("table.p0", "table.p0"),
                pos=np.array([px, py, 0.0], dtype=float),
                radius_m=sp_r,
                friction_belief=GaussianParam(sp_mu, round(sp_mu * 0.10, 6)),
            )
        )
    w_gt = NuxelWorld(
        field=PhysicsField(gravity_mps2=np.array([0.0, 0.0, -g_mag]), env_damping=V20_FIELD_DAMP),
        bodies=[table, block],
        interactions=interactions,
    )

    # C0 vision-only world: midpoint visual priors between bimodal modes (`e=0.32±0.22`, `sp_mu=0.34±0.14`;
    # full N=2,400 train-split empirical means are e=0.3415 and conditional sp_mu=0.2912 over has_sp=True)
    w_c0 = copy.deepcopy(w_gt)
    w_c0.bodies[1].nuxels[0].belief = MaterialBelief(
        mass_kg=GaussianParam(0.65, 0.30),
        friction=GaussianParam(0.55, 0.05),
        stiffness_npm=GaussianParam(28000.0, 4000.0),
        damping_ratio=GaussianParam(0.6, 0.05),
        yield_force_n=GaussianParam(540.0, 45.0),
        restitution=GaussianParam(0.32, 0.22),
    )
    if has_sp:
        w_c0.interactions[0].friction_belief = GaussianParam(0.34, 0.14)  # Centered between slick oil & matte stain!

    meta = {
        "archetype": "A4_oil_patch_bounce",
        "gravity": -g_mag,
        "table": tmeta,
        "objects": [{
            "id": "bouncer", "color": color, "regime": "rigid", "hollow": False, "is_bouncy": is_bouncy,
            "x": bx, "y": by, "z": zc, "sx": sx, "sy": sy, "sz": sz,
            "mass": m, "aux_attachment_mass": aux_att_m,
            "friction": mu, "stiffness": k, "yield_f": fy, "restitution": e_val,
        }],
        "aux_surface_mu": sp_mu,
        "has_joint": False,
        "has_sp": has_sp,
        "sp": {"px": px, "py": py, "pz": 0.0, "radius_m": sp_r, "mu": sp_mu, "is_slick": is_slick_sp} if has_sp else None,
    }
    return w_gt, w_c0, meta


def describe_v20_prompts(meta: dict[str, Any]) -> tuple[str, str]:
    """Generate BOTH zero-geometry-leakage prompts for a v2.0 world:
    1) `prompt_v20_full`: ambient gravity + uniform color-bound non-visual physics (within single-object stiff
       scenes `A4 + A1_stiff`, SP presence has identical text distributions; primary visual SP recognition is
       evaluated on `A4_only` and `A4 + A1_stiff` matched-text subsets alongside global SP F1).
    2) `prompt_v20_c0`: ambient gravity ONLY (pure vision-only C0 initialization, identical across all 4 archetypes!).
    """
    g = float(meta["gravity"])
    arch = meta["archetype"]
    aux_sp_mu = float(meta["aux_surface_mu"])
    lines_full = [
        f"Mode: full_v20 | Gravity: [0.00, 0.00, {g:.2f}] m/s^2 (L_ref=0.10, M_ref=0.50, damp={V20_FIELD_DAMP:.2f}).",
        "Infer ALL 3D poses, extents, deformations, cavities, attachments, surface patches, and joint kinematics from the two calibrated RGB views.",
        "Non-visual physical measurements (bind by color tag):",
    ]
    if arch in ("A1_tapered_hollow_vessel", "A2_bent_handle_eccentric", "A4_oil_patch_bounce"):
        o = meta["objects"][0]
        m_prim = float(o["mass_p0"]) if "mass_p0" in o else float(o["mass"])
        m_att = float(o["aux_attachment_mass"])
        lines_full.append(
            f"- {o['color']} object: primary_mass={m_prim:.2f} kg, aux_attachment_mass={m_att:.2f} kg, "
            f"mu={o['friction']:.2f}, k={o['stiffness']:.0f} N/m, Fy={o['yield_f']:.1f} N, restitution={o['restitution']:.2f}."
        )
    elif arch == "A3_articulated_chest":
        o_base, o_lid = meta["objects"][0], meta["objects"][1]
        j = meta["joint"]
        lines_full.append(
            f"- {o_base['color']} support: rigid (mass=5.00 kg, mu=0.65, k=40000 N/m, Fy=400.0 N, rel=0)."
        )
        lines_full.append(
            f"- {o_lid['color']} moving part: mass={o_lid['mass']:.2f} kg, mu={o_lid['friction']:.2f}, "
            f"k={o_lid['stiffness']:.0f} N/m, Fy={o_lid['yield_f']:.1f} N, restitution={o_lid['restitution']:.2f}; "
            f"joint_stroke_ratio={j['stroke_ratio']:.2f}, joint_sfric={j['sfric']:.2f}, joint_damp={j['damp']:.2f}."
        )
    lines_full.append(f"- aux_surface_mu={aux_sp_mu:.4f} (apply ONLY if a dark circular patch is visible on the tabletop).")
    prompt_full = "\n".join(lines_full)

    prompt_c0 = (
        f"Mode: c0_vision_only | Gravity: [0.00, 0.00, {g:.2f}] m/s^2 (L_ref=0.10, M_ref=0.50, damp={V20_FIELD_DAMP:.2f}).\n"
        "No hidden physical measurements are provided. Initialize ALL observable C0 3D geometry, deformations, "
        "tentative cavities, and surface patch extents directly from the two calibrated RGB views with honest "
        "high-uncertainty physical priors ready for safe active probing."
    )
    return prompt_full, prompt_c0


def check_v20_world_camera_clean(world: NuxelWorld, meta: dict[str, Any]) -> bool:
    """Analytical 3D vertex projection check: 0 clipping in View 1 (dyn+SP) & View 2 (table+dyn+SP)."""
    cam1, cam2 = V20_CAMERAS["oblique_full"], V20_CAMERAS["topdown_zoom"]
    for b in world.bodies:
        is_tbl = (b.id == "table") or (b.regime == "fixed" and b.nuxels and float(b.nuxels[0].pos[2]) < 0.0)
        for p in b.nuxels:
            if p.sign < 0:
                continue
            verts, _ = superquadric_mesh_arrays(p, u_res=16, v_res=10)
            uv2 = project_world_points(verts, cam2)
            if bool(np.any(uv2 < 4.0) or np.any(uv2 > cam2["res"] - 4.0)):
                return False
            if not is_tbl:
                uv1 = project_world_points(verts, cam1)
                if bool(np.any(uv1 < 4.0) or np.any(uv1 > cam1["res"] - 4.0)):
                    return False
    if meta.get("has_sp"):
        sp = meta["sp"]
        th = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
        pts = np.column_stack([
            sp["px"] + sp["radius_m"] * np.cos(th),
            sp["py"] + sp["radius_m"] * np.sin(th),
            np.zeros_like(th),
        ])
        for cam in (cam1, cam2):
            uv = project_world_points(pts, cam)
            if bool(np.any(uv < 4.0) or np.any(uv > cam["res"] - 4.0)):
                return False
    return True


def sample_one_v20_record(
    rec_id: str,
    arch_idx: int,
    split: str,
    seed: int,
    verify_mujoco: bool = True,
) -> dict[str, Any]:
    """Deterministically sample, canonicalize, codec-verify, camera-verify, and MuJoCo-verify ONE v2.0 record."""
    from .bridges.mujoco_bridge import MuJoCoVerifier

    rng = np.random.default_rng(seed)
    arch = V20_ARCHETYPES[arch_idx % len(V20_ARCHETYPES)]
    g_pool = (9.81, 3.72) if split == "train" else (9.81, 1.62, 6.50)
    verifier = MuJoCoVerifier() if verify_mujoco else None

    for _attempt in range(30):
        # Always include Earth 9.81 in test too so Mode-2 active probing spans realistic gravity!
        g_mag = float(g_pool[int(rng.integers(0, len(g_pool)))])
        if arch == "A1_tapered_hollow_vessel":
            w_gt, w_c0, meta = _build_a1_tapered_hollow_vessel(rng, split, g_mag)
        elif arch == "A2_bent_handle_eccentric":
            w_gt, w_c0, meta = _build_a2_bent_handle_eccentric(rng, split, g_mag)
        elif arch == "A3_articulated_chest":
            w_gt, w_c0, meta = _build_a3_articulated_chest(rng, split, g_mag)
        else:
            w_gt, w_c0, meta = _build_a4_oil_patch_bounce(rng, split, g_mag)

        if not check_v20_world_camera_clean(w_gt, meta):
            continue

        # Canonicalize & encode with strict 1-round idempotence check!
        try:
            tok_full = encode_world_codec(w_gt, codec="full_decimal_anchored", canonicalize=True)
            w_dec = decode_world_codec(tok_full, codec="full_decimal_anchored", strict=True)
            if encode_world_codec(w_dec, codec="full_decimal_anchored", canonicalize=True) != tok_full:
                continue

            tok_c0 = encode_world_codec(w_c0, codec="full_decimal_anchored", canonicalize=True)
            w_c0_dec = decode_world_codec(tok_c0, codec="full_decimal_anchored", strict=True)
            if encode_world_codec(w_c0_dec, codec="full_decimal_anchored", canonicalize=True) != tok_c0:
                continue
        except Exception:
            continue

        if verifier is not None:
            try:
                res = verifier.verify_rollout(w_dec, duration_s=0.30, timestep=0.002, include_floor=False)
                if not (res.get("passed") and res.get("rest_stable")):
                    continue
            except Exception:
                continue

        prompt_full, prompt_c0 = describe_v20_prompts(meta)
        # Strict zero-geometry-leakage assertion on both prompts!
        low_full = prompt_full.lower()
        low_c0 = prompt_c0.lower()
        for bad in FORBIDDEN_V20_GEOM_TERMS:
            assert bad not in low_full, f"Geom leak {bad!r} in prompt_full: {prompt_full}"
            assert bad not in low_c0, f"Geom leak {bad!r} in prompt_c0: {prompt_c0}"

        w_canon = canonicalize_world(w_gt, rename_bodies=True, rename_nuxels=True, compute_diag=False)
        nuxir_js = w_canon.to_nuxir("json", include_diagnostics=False)
        return {
            "id": rec_id,
            "split": split,
            "archetype": arch,
            "canonical_nuxir_sha256": sha256_text(nuxir_js),
            "nuxir_json": nuxir_js,
            "nuxir_c0_json": canonicalize_world(w_c0, True, True, False).to_nuxir("json", include_diagnostics=False),
            "prompt_v20_full": prompt_full,
            "prompt_v20_c0": prompt_c0,
            "targets": {
                "v20_full": tok_full,
                "v20_c0": tok_c0,
            },
            "meta": meta,
        }
    raise RuntimeError(f"Failed to generate valid v2.0 record {rec_id} ({arch})")


def render_v20_world_views_bpy(
    world: NuxelWorld,
    meta: dict[str, Any],
    out_paths: dict[str, str],
    samples: int = 12,
    u_res: int = 28,
    v_res: int = 18,
    threads: int | None = None,
    show_joint_cue: bool = True,
) -> dict[str, str]:
    """Calibrated Blender 5.0.1 Cycles CPU dual-view renderer supporting v2.0 D/SP/J/JP & true cavities."""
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
    scene.cycles.use_denoising = True
    try:
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
    except Exception:
        pass
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"

    bg_world = bpy.data.worlds.new("NuxelV20Studio")
    bg_world.use_nodes = True
    bg_node = bg_world.node_tree.nodes.get("Background")
    if bg_node:
        bg_node.inputs["Color"].default_value = (0.08, 0.09, 0.11, 1.0)
        bg_node.inputs["Strength"].default_value = 0.65
    scene.world = bg_world

    def _make_table_grid_mat():
        mat = bpy.data.materials.new("TableMetricGrid")
        mat.use_nodes = True
        nt = mat.node_tree
        bsdf = nt.nodes.get("Principled BSDF")
        bsdf.inputs["Roughness"].default_value = 0.72
        tex_coord = nt.nodes.new("ShaderNodeTexCoord")
        checker = nt.nodes.new("ShaderNodeTexChecker")
        checker.inputs["Scale"].default_value = 10.0
        checker.inputs["Color1"].default_value = (0.76, 0.78, 0.80, 1.0)
        checker.inputs["Color2"].default_value = (0.62, 0.65, 0.68, 1.0)
        nt.links.new(tex_coord.outputs["Object"], checker.inputs["Vector"])
        nt.links.new(checker.outputs["Color"], bsdf.inputs["Base Color"])
        return mat

    def _make_mat(name: str, rgba: tuple[float, float, float, float], rough: float = 0.40, metallic: float = 0.0):
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        bsdf.inputs["Base Color"].default_value = rgba
        bsdf.inputs["Roughness"].default_value = rough
        bsdf.inputs["Metallic"].default_value = metallic
        return mat

    table_mat = _make_table_grid_mat()
    color_mats = {cname: _make_mat(f"mat_{cname}", rgba) for cname, rgba in MM_COLOR_PALETTE.items()}

    # Bind object colors strictly via 3D proximity to meta["objects"] (table is fixed root at z<0)
    non_table = [b for b in world.bodies if b.id != "table" and not (b.regime == "fixed" and b.nuxels[0].pos[2] < 0.0)]
    body_color: dict[str, str] = {}
    used_o: set[int] = set()
    for b in non_table:
        p0 = next(p for p in b.nuxels if p.sign >= 0)
        best_i, best_d = 0, 1e9
        for i, o in enumerate(meta.get("objects", [])):
            if i in used_o:
                continue
            d = float(np.linalg.norm(p0.pos - np.array([o["x"], o["y"], o["z"]])))
            if d < best_d:
                best_d, best_i = d, i
        used_o.add(best_i)
        c_name = meta["objects"][best_i].get("color", "cobalt") if meta.get("objects") else "cobalt"
        body_color[b.id] = c_name

    # Build meshes with Barr taper/bend & exact Boolean Difference cavities
    for body in world.bodies:
        is_tbl = (body.id == "table") or (body.regime == "fixed" and body.nuxels[0].pos[2] < 0.0)
        mat = table_mat if is_tbl else color_mats.get(body_color.get(body.id, "cobalt"), color_mats["cobalt"])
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

    # Render v2.0 SurfacePatchEdge (SP) as a crisp dark glossy circular oil slick on table z=0.0005!
    if meta.get("has_sp"):
        sp = meta["sp"]
        bpy.ops.mesh.primitive_cylinder_add(
            vertices=40, radius=float(sp["radius_m"]), depth=0.0012,
            location=(float(sp["px"]), float(sp["py"]), 0.0007),
        )
        oil_obj = bpy.context.object
        oil_obj.name = "v20_oil_patch"
        oil_obj.data.materials.append(_make_mat("OilPatchSlick", (0.015, 0.018, 0.024, 1.0), rough=0.05, metallic=0.10))

    # Render v2.0 Joint visual cue in Mode-1 renders (omitted in Mode-2 neutral-exterior closed-loop test!)
    if show_joint_cue and meta.get("has_joint"):
        j = meta["joint"]
        o_lid = meta["objects"][1]
        if j["type"] == "revolute":
            # Vivid crimson cylindrical hinge barrel along back -X edge!
            pw = j["pivot_world"]
            bpy.ops.mesh.primitive_cylinder_add(
                vertices=24, radius=0.007, depth=float(o_lid["sy"]) * 1.92,
                location=(float(pw[0]), float(pw[1]), float(pw[2])),
                rotation=(math.pi / 2.0, 0.0, 0.0),
            )
            pin = bpy.context.object
            pin.name = "v20_hinge_pin"
            pin.data.materials.append(_make_mat("HingePinRed", (0.88, 0.08, 0.08, 1.0), rough=0.22, metallic=0.65))
        else:
            # Brushed gold front drawer pull bar along +X front face of sliding lid!
            bpy.ops.mesh.primitive_cube_add(
                size=1.0,
                location=(float(o_lid["x"] + o_lid["sx"] + 0.008), float(o_lid["y"]), float(o_lid["z"])),
            )
            bar = bpy.context.object
            bar.name = "v20_slider_handle"
            bar.scale = (0.012, float(o_lid["sy"]) * 0.90, 0.010)
            bar.data.materials.append(_make_mat("SliderHandleGold", (0.92, 0.72, 0.14, 1.0), rough=0.20, metallic=0.80))

    # 10 cm calibration origin cross at (0, 0, 0.0006)
    def _add_tick(name: str, loc, scale, rgba):
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
        bar = bpy.context.object
        bar.name = name
        bar.scale = scale
        bar.data.materials.append(_make_mat(f"tick_{name}", rgba))

    _add_tick("axis_x", (0.05, 0.0, 0.0006), (0.10, 0.008, 0.001), (0.85, 0.12, 0.12, 1.0))
    _add_tick("axis_y", (0.0, 0.05, 0.0006), (0.008, 0.10, 0.001), (0.12, 0.72, 0.22, 1.0))

    bpy.ops.object.light_add(type="SUN", location=(1.5, -1.8, 3.0))
    sun1 = bpy.context.object
    sun1.data.energy = 2.8
    sun1.rotation_euler = (mathutils.Vector((0, 0, 0)) - sun1.location).to_track_quat("-Z", "Y").to_euler()

    bpy.ops.object.light_add(type="AREA", location=(0.0, 0.0, 2.2))
    fill = bpy.context.object
    fill.data.energy = 80.0
    fill.data.size = 1.6

    bpy.ops.object.camera_add()
    cam_obj = bpy.context.object
    scene.camera = cam_obj
    rendered: dict[str, str] = {}
    for vname, out_png in out_paths.items():
        cfg = V20_CAMERAS[vname]
        loc = mathutils.Vector(cfg["loc"])
        tgt = mathutils.Vector(cfg["target"])
        cam_obj.location = loc
        direction = tgt - loc
        if abs(direction.normalized().z) > 0.999:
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


def audit_v20_corpus_phase0(
    train_recs: list[dict],
    val_recs: list[dict],
    test_recs: list[dict],
) -> dict[str, Any]:
    """Strict zero-leakage Phase-0 audit across train, val, and test splits directly on DECODED canonical worlds."""
    tr_shas = {r["canonical_nuxir_sha256"] for r in train_recs}
    va_shas = {r["canonical_nuxir_sha256"] for r in val_recs}
    te_shas = {r["canonical_nuxir_sha256"] for r in test_recs}

    fields = (
        "nuxel_mass", "body_total_mass", "friction", "stiffness", "yield_force",
        "restitution", "taper", "bend", "sp_mu", "sp_r", "rev_lim", "prism_lim",
    )

    def _collect_decoded_vals(recs: list[dict]) -> dict[str, set[float]]:
        cols: dict[str, set[float]] = {k: set() for k in fields}
        for r in recs:
            w = decode_world_codec(r["targets"]["v20_full"], codec="full_decimal_anchored", strict=True)
            for b in w.bodies:
                # Skip fixed table and constant 5.0 kg chest support base (identified by mass==5.0 & rel_m==0)
                if b.regime == "fixed":
                    continue
                p0 = b.nuxels[0]
                if abs(float(p0.belief.mass_kg.mean) - 5.0) < 1e-6 and float(p0.belief.mass_kg.std) == 0.0:
                    continue
                cols["body_total_mass"].add(round(float(b.total_mass_belief().mean), 2))
                for p in b.nuxels:
                    if p.sign < 0:
                        continue
                    cols["nuxel_mass"].add(round(float(p.belief.mass_kg.mean), 2))
                    cols["friction"].add(round(float(p.belief.friction.mean), 2))
                    cols["stiffness"].add(round(float(p.belief.stiffness_npm.mean), 0))
                    cols["yield_force"].add(round(float(p.belief.yield_force_n.mean), 1))
                    cols["restitution"].add(round(float(p.belief.restitution.mean), 2))
                    if abs(float(p.taper[0])) > 1e-6:
                        cols["taper"].add(round(abs(float(p.taper[0])), 2))
                    if abs(float(p.bend[0])) > 1e-6:
                        cols["bend"].add(round(abs(float(p.bend[0])), 2))
            for e in w.interactions:
                if isinstance(e, SurfacePatchEdge):
                    cols["sp_mu"].add(round(float(e.friction_belief.mean), 4))
                    cols["sp_r"].add(round(float(e.radius_m), 3))
                elif isinstance(e, JointEdge):
                    key = "rev_lim" if e.joint_type == "revolute" else "prism_lim"
                    cols[key].add(round(float(e.limits[1]), 2))
        return cols

    tr_vals = _collect_decoded_vals(train_recs)
    te_vals = _collect_decoded_vals(test_recs)
    va_vals = _collect_decoded_vals(val_recs)
    overlaps_test = {k: len(tr_vals[k] & te_vals[k]) for k in fields}
    overlaps_val = {k: len(tr_vals[k] & va_vals[k]) for k in fields}
    # Also check cross-overlap between train nuxel_mass/body_total_mass vs test nuxel_mass/body_total_mass!
    tr_all_m = tr_vals["nuxel_mass"] | tr_vals["body_total_mass"]
    te_all_m = te_vals["nuxel_mass"] | te_vals["body_total_mass"]
    va_all_m = va_vals["nuxel_mass"] | va_vals["body_total_mass"]
    overlaps_test["global_mass_union"] = len(tr_all_m & te_all_m)
    overlaps_val["global_mass_union"] = len(tr_all_m & va_all_m)

    # Check 1-round codec idempotence, field damping consistency, & forbidden geometry terms across every single record
    idem_fails = 0
    geom_leaks = 0
    damp_mismatches = 0
    for r in train_recs + val_recs + test_recs:
        for tkey in ("v20_full", "v20_c0"):
            tok = r["targets"][tkey]
            w_d = decode_world_codec(tok, codec="full_decimal_anchored", strict=True)
            if encode_world_codec(w_d, codec="full_decimal_anchored", canonicalize=True) != tok:
                idem_fails += 1
            if abs(float(w_d.field.env_damping) - V20_FIELD_DAMP) > 1e-6:
                damp_mismatches += 1
        for pkey in ("prompt_v20_full", "prompt_v20_c0"):
            low = r[pkey].lower()
            if any(b in low for b in FORBIDDEN_V20_GEOM_TERMS):
                geom_leaks += 1
            if f"damp={V20_FIELD_DAMP:.2f}" not in r[pkey]:
                damp_mismatches += 1

    return {
        "counts": {"train": len(train_recs), "val": len(val_recs), "test": len(test_recs)},
        "sha_overlap_train_test": len(tr_shas & te_shas),
        "sha_overlap_train_val": len(tr_shas & va_shas),
        "sha_overlap_val_test": len(va_shas & te_shas),
        "disjoint_band_overlaps_train_vs_test": overlaps_test,
        "disjoint_band_overlaps_train_vs_val": overlaps_val,
        "idempotence_failures": idem_fails,
        "forbidden_geom_term_leaks": geom_leaks,
        "field_damp_mismatches": damp_mismatches,
        "all_zero_leakage_ok": (
            len(tr_shas & te_shas) == 0
            and len(tr_shas & va_shas) == 0
            and len(va_shas & te_shas) == 0
            and all(v == 0 for v in overlaps_test.values())
            and all(v == 0 for v in overlaps_val.values())
            and idem_fails == 0
            and geom_leaks == 0
            and damp_mismatches == 0
        ),
    }
