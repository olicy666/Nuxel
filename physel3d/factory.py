"""RLVR MuJoCo-verified procedural Physel-3D corpus factory for direct LLM-to-Physel scaling."""

from __future__ import annotations

import copy
import hashlib
import math
import re
import time

import numpy as np

from .canonical import OCTAHEDRAL_GROUP, canonicalize_world
from .field import PhysicsField
from .interactions import JointEdge
from .primitives import GaussianParam, MaterialBelief, Physel, PhyselBody, quat_normalize, quat_to_rotmat, rotmat_to_quat
from .tokenizer import PhyselTokenizer, _fmt_canon_dec, encode_world_codec
from .world import PhyselWorld


GRAVITY_SPECS = {
    "earth": ("Earth", -9.81),
    "mars": ("Mars", -3.72),
    "moon": ("Moon", -1.62),
}

# Single source of truth for strictly disjoint train vs held-out test material bands
MATERIAL_BANDS = {
    "train": {
        "cup_mass": ((0.10, 0.16), (0.24, 0.30)),
        "rigid_mass": ((0.36, 0.48), (0.64, 0.88)),
        "mass_all": ((0.10, 0.16), (0.24, 0.30), (0.36, 0.48), (0.64, 0.88)),
        "friction": ((0.14, 0.26), (0.40, 0.54), (0.66, 0.78)),
        "stiffness": ((600.0, 1200.0), (1800.0, 2400.0), (2800.0, 3400.0)),
        "cup_yield": ((4.2, 6.2), (8.2, 10.5)),
        "rigid_yield": ((13.0, 18.0), (24.0, 34.0)),
        "yield_all": ((4.2, 6.2), (8.2, 10.5), (13.0, 18.0), (24.0, 34.0)),
    },
    "test": {
        "cup_mass": ((0.18, 0.22),),
        "rigid_mass": ((0.32, 0.34), (0.52, 0.60)),
        "mass_all": ((0.18, 0.22), (0.32, 0.34), (0.52, 0.60)),
        "friction": ((0.29, 0.37), (0.57, 0.63)),
        "stiffness": ((1350.0, 1650.0), (2500.0, 2700.0)),
        "cup_yield": ((6.6, 7.8),),
        "rigid_yield": ((11.0, 12.4), (19.0, 23.0)),
        "yield_all": ((6.6, 7.8), (11.0, 12.4), (19.0, 23.0)),
    },
}


def _make_belief(mass: float, friction: float, stiffness: float, yield_f: float,
                 rel_m: float = 0.05, rel_mu: float = 0.05, rel_k: float = 0.05) -> MaterialBelief:
    return MaterialBelief(
        mass_kg=GaussianParam(mass, rel_m * mass),
        friction=GaussianParam(friction, rel_mu * friction),
        stiffness_npm=GaussianParam(stiffness, rel_k * stiffness),
        damping_ratio=GaussianParam(0.6, 0.05),
        yield_force_n=GaussianParam(yield_f, 0.1 * yield_f),
    )


def _table_body(hx: float, hy: float, hz: float = 0.05) -> PhyselBody:
    return PhyselBody(
        "table",
        "fixed",
        [Physel("p0", [0.0, 0.0, -hz], [1, 0, 0, 0], [hx, hy, hz], [0.12, 0.12],
                belief=_make_belief(50.0, 0.50, 5000.0, 500.0, 0.0, 0.0, 0.0))],
    )


def make_hollow_vessel(
    body_id: str,
    regime: str,
    pos_xy: tuple[float, float],
    outer_r: float,
    half_h: float,
    wall: float,
    belief: MaterialBelief,
    is_bowl: bool = False,
) -> PhyselBody:
    """Create a physically valid hollow cup or bowl with an explicit CSG subtractive cavity (sign=-1)."""
    e1 = 0.85 if is_bowl else 0.20
    outer = Physel(
        "p0",
        [pos_xy[0], pos_xy[1], half_h + 0.001],
        [1, 0, 0, 0],
        [outer_r, outer_r, half_h],
        [e1, 1.0],
        belief=belief,
        sign=1,
        level=0,
        parent_pid=None,
    )
    cav_r = max(0.012, outer_r - wall)
    cav_h = max(0.015, half_h - 0.5 * wall)
    cav_belief = copy.deepcopy(belief)
    cav_belief.mass_kg = GaussianParam(0.0, 0.0)
    cavity = Physel(
        "p1",
        [pos_xy[0], pos_xy[1], half_h + 0.001 + wall],
        [1, 0, 0, 0],
        [cav_r, cav_r, cav_h],
        [e1, 1.0],
        belief=cav_belief,
        sign=-1,
        level=1,
        parent_pid="p0",
    )
    return PhyselBody(body_id, regime, [outer, cavity], smooth_min_k=50.0)


def randomize_world_symmetries(world: PhyselWorld, rng: np.random.Generator) -> PhyselWorld:
    """Apply exact SDF-preserving symmetry perturbations (for Non-Canonical ablation control)."""
    w = copy.deepcopy(world)
    # Shuffle body order (never breaking container/joint string IDs)
    perm_b = rng.permutation(len(w.bodies))
    w.bodies = [w.bodies[int(i)] for i in perm_b]
    for b in w.bodies:
        # Only permute physels that have no parent_pid dependency violation (keep valid list)
        if len(b.physels) > 1 and all(p.parent_pid is None for p in b.physels):
            perm_p = rng.permutation(len(b.physels))
            b.physels = [b.physels[int(i)] for i in perm_p]
        for p in b.physels:
            # Random quaternion sign flip q -> -q
            if rng.random() < 0.5:
                p.quat = -p.quat
            # Strict mathematical symmetry rotations only (exact SDF invariance, matches canonical.py)
            e1, e2 = float(p.eps[0]), float(p.eps[1])
            R = quat_to_rotmat(p.quat)
            max_xy = max(float(p.size[0]), float(p.size[1]), 1e-9)
            if abs(e1 - e2) < 1e-8:
                P, axis_perm = OCTAHEDRAL_GROUP[int(rng.integers(len(OCTAHEDRAL_GROUP)))]
                p.size = p.size[list(axis_perm)]
                p.quat = quat_normalize(rotmat_to_quat(R @ P))
            elif abs(e2 - 1.0) < 1e-8 and abs(p.size[0] - p.size[1]) / max_xy < 1e-9:
                ang = float(rng.uniform(-np.pi, np.pi))
                ca, sa = np.cos(ang), np.sin(ang)
                Rz = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]])
                p.quat = quat_normalize(rotmat_to_quat(R @ Rz))
            if rng.random() < 0.5:
                p.quat = -p.quat
    return w


def describe_world_prompt(world: PhyselWorld, meta: dict, style: int = 0) -> str:
    """Generate unambiguous natural-language physical scene prompt (with distinct train/test phrasings)."""
    g_name = meta["gravity_name"]
    g_val = float(world.field.gravity_mps2[2])
    l_ref = float(world.field.scale_ref_m)
    obj_lines = []
    for item in meta["objects"]:
        desc = (
            f"{item['kind']} ({item['regime']}) at xy=({item['x']:.2f},{item['y']:.2f})m"
            f", size=({item['sx']:.3f},{item['sy']:.3f},{item['sz']:.3f})m"
            f", mass={item['mass']:.2f}kg (unc={item['rel_m']:.2f})"
            f", friction={item['friction']:.2f}, stiffness={item['stiffness']:.0f}N/m"
            f", yield={item['yield_f']:.1f}N"
        )
        if item.get("hollow"):
            desc += f", hollow cavity wall={item['wall']:.3f}m"
        if item.get("stacked_on"):
            desc += f", stacked atop {item['stacked_on']}"
        if item.get("joint"):
            j = item["joint"]
            desc += f", prismatic +X rail limit={j['limit']:.2f}m static_fric={j['fric']:.1f}N damp={j['damp']:.1f}"
        obj_lines.append(desc)

    table_sz = meta["table_half_size"]
    if style == 0:
        return (
            f"Generate the Physel-3D world token sequence directly (no Blender).\n"
            f"Environment: {g_name} gravity (gz={g_val:.2f} m/s^2, L_ref={l_ref:.2f} m).\n"
            f"Fixed table half-size=({table_sz[0]:.2f},{table_sz[1]:.2f},{table_sz[2]:.2f})m with top at z=0.\n"
            f"Dynamic objects:\n- " + "\n- ".join(obj_lines)
        )
    if style == 1:
        return (
            f"Directly emit Physel-3D discrete tokens for this physical scene:\n"
            f"Field: {g_name} (gz={g_val:.2f}, scale_ref={l_ref:.2f}m). "
            f"Table top z=0, half-extents ({table_sz[0]:.2f},{table_sz[1]:.2f},{table_sz[2]:.2f})m.\n"
            f"Objects:\n* " + "\n* ".join(obj_lines)
        )
    # Held-out test phrasing template (style == 2)
    return (
        f"Compile the following physical world specification straight into Physel-3D tokens:\n"
        f"Planetary field={g_name} (gz={g_val:.2f} m/s^2), scale_ref={l_ref:.2f}m.\n"
        f"Support surface: fixed table half-extents ({table_sz[0]:.2f},{table_sz[1]:.2f},{table_sz[2]:.2f})m, top surface z=0.\n"
        f"Entities to instantiate:\n" + "\n".join(f"{k+1}) {line}" for k, line in enumerate(obj_lines))
    )


def _sample_disjoint_bands(rng: np.random.Generator, bands: tuple[tuple[float, float], ...], dec: int = 2) -> float:
    lo, hi = bands[int(rng.integers(len(bands)))]
    return float(np.round(rng.uniform(lo, hi), dec))


def sample_procedural_world(
    rng: np.random.Generator,
    archetype: str,
    split: str = "train",
) -> tuple[PhyselWorld, dict]:
    """Sample a physically consistent scene with STRICTLY disjoint train/test parameter bands."""
    if split == "train":
        # Strictly disjoint training intervals across ALL archetypes (union(train) ∩ union(test) == ∅ for ALL 4 params)
        b_cfg = MATERIAL_BANDS["train"]
    else:
        # Strictly disjoint held-out interpolation gaps (zero cross-archetype overlap with train!)
        b_cfg = MATERIAL_BANDS["test"]
    cup_mass_bands = b_cfg["cup_mass"]
    mass_bands = b_cfg["rigid_mass"]
    fric_bands = b_cfg["friction"]
    stiff_bands = b_cfg["stiffness"]
    cup_yield_bands = b_cfg["cup_yield"]
    rigid_yield_bands = b_cfg["rigid_yield"]

    grav_choices = ("earth", "mars", "moon")
    g_key = grav_choices[int(rng.integers(len(grav_choices)))]
    if archetype == "planetary_lift_scene":
        g_key = ("mars", "moon", "earth")[int(rng.integers(3))]
    g_name, g_val = GRAVITY_SPECS[g_key]

    tx = float(np.round(rng.uniform(0.55, 0.85), 2))
    ty = float(np.round(rng.uniform(0.50, 0.75), 2))
    tz = 0.05
    field_obj = PhysicsField(scale_ref_m=0.10, mass_ref_kg=0.50, gravity_mps2=(0.0, 0.0, g_val))
    bodies: list[PhyselBody] = [_table_body(tx, ty, tz)]
    interactions: list = []
    obj_meta: list[dict] = []

    def _u(lo, hi, dec=2):
        return float(np.round(rng.uniform(lo, hi), dec))

    if archetype == "fragile_cup_table":
        r = _u(0.038, 0.055, 3)
        h = _u(0.050, 0.075, 3)
        x, y = _u(-0.22, 0.22), _u(-0.18, 0.18)
        m = _sample_disjoint_bands(rng, cup_mass_bands, 2)
        mu = _sample_disjoint_bands(rng, fric_bands, 2)
        k = _sample_disjoint_bands(rng, stiff_bands, 0)
        yf = _sample_disjoint_bands(rng, cup_yield_bands, 1)
        rel_m = _u(0.10, 0.45)
        wall = _u(0.008, 0.012, 3)
        cup = make_hollow_vessel("cup", "elastoplastic", (x, y), r, h, wall, _make_belief(m, mu, k, yf, rel_m=rel_m))
        bodies.append(cup)
        obj_meta.append({
            "kind": "hollow_cup", "regime": "elastoplastic", "x": x, "y": y,
            "sx": r, "sy": r, "sz": h, "mass": m, "rel_m": rel_m, "friction": mu,
            "stiffness": k, "yield_f": yf, "hollow": True, "wall": wall,
        })

    elif archetype == "hollow_bowl_table":
        r = _u(0.055, 0.080, 3)
        h = _u(0.038, 0.055, 3)
        x, y = _u(-0.20, 0.20), _u(-0.18, 0.18)
        m = _sample_disjoint_bands(rng, mass_bands, 2)
        mu = _sample_disjoint_bands(rng, fric_bands, 2)
        k = _sample_disjoint_bands(rng, stiff_bands, 0)
        yf = _sample_disjoint_bands(rng, rigid_yield_bands, 1)
        rel_m = _u(0.05, 0.25)
        wall = _u(0.009, 0.014, 3)
        bowl = make_hollow_vessel("bowl", "rigid", (x, y), r, h, wall, _make_belief(m, mu, k, yf, rel_m=rel_m), is_bowl=True)
        bodies.append(bowl)
        obj_meta.append({
            "kind": "hollow_bowl", "regime": "rigid", "x": x, "y": y,
            "sx": r, "sy": r, "sz": h, "mass": m, "rel_m": rel_m, "friction": mu,
            "stiffness": k, "yield_f": yf, "hollow": True, "wall": wall,
        })

    elif archetype == "planetary_lift_scene":
        sx = _u(0.045, 0.075, 3)
        sy = _u(0.045, sx, 3)
        sz = _u(0.040, 0.065, 3)
        x, y = _u(-0.22, 0.22), _u(-0.18, 0.18)
        m = _sample_disjoint_bands(rng, mass_bands, 2)
        mu = _sample_disjoint_bands(rng, fric_bands, 2)
        k = _sample_disjoint_bands(rng, stiff_bands, 0)
        yf = _sample_disjoint_bands(rng, rigid_yield_bands, 1)
        rel_m = _u(0.05, 0.35)
        box = PhyselBody("block", "rigid", [
            Physel("p0", [x, y, sz + 0.001], [1, 0, 0, 0], [sx, sy, sz], [0.20, 0.20],
                   belief=_make_belief(m, mu, k, yf, rel_m=rel_m))
        ])
        bodies.append(box)
        obj_meta.append({
            "kind": "rigid_block", "regime": "rigid", "x": x, "y": y,
            "sx": sx, "sy": sy, "sz": sz, "mass": m, "rel_m": rel_m, "friction": mu,
            "stiffness": k, "yield_f": yf, "hollow": False,
        })

    elif archetype == "stacked_blocks":
        x, y = _u(-0.18, 0.18), _u(-0.16, 0.16)
        sx1, sy1, sz1 = _u(0.075, 0.095, 3), _u(0.065, 0.075, 3), _u(0.038, 0.052, 3)
        sx2, sy2, sz2 = _u(0.040, 0.055, 3), _u(0.035, 0.045, 3), _u(0.032, 0.045, 3)
        m1 = _sample_disjoint_bands(rng, mass_bands, 2)
        m2 = _sample_disjoint_bands(rng, cup_mass_bands, 2)
        mu1 = _sample_disjoint_bands(rng, fric_bands, 2)
        mu2 = _sample_disjoint_bands(rng, fric_bands, 2)
        k1 = _sample_disjoint_bands(rng, stiff_bands, 0)
        k2 = _sample_disjoint_bands(rng, stiff_bands, 0)
        y1 = _sample_disjoint_bands(rng, rigid_yield_bands, 1)
        y2 = _sample_disjoint_bands(rng, rigid_yield_bands, 1)
        b1 = PhyselBody("base_box", "rigid", [
            Physel("p0", [x, y, sz1 + 0.001], [1, 0, 0, 0], [sx1, sy1, sz1], [0.18, 0.18],
                   belief=_make_belief(m1, mu1, k1, y1, rel_m=0.10))
        ])
        b2 = PhyselBody("top_box", "rigid", [
            Physel("p0", [x, y, 2.0 * sz1 + sz2 + 0.002], [1, 0, 0, 0], [sx2, sy2, sz2], [0.18, 0.18],
                   belief=_make_belief(m2, mu2, k2, y2, rel_m=0.15))
        ])
        bodies.extend([b1, b2])
        obj_meta.append({
            "kind": "base_box", "regime": "rigid", "x": x, "y": y,
            "sx": sx1, "sy": sy1, "sz": sz1, "mass": m1, "rel_m": 0.10, "friction": mu1,
            "stiffness": k1, "yield_f": y1, "hollow": False,
        })
        obj_meta.append({
            "kind": "top_box", "regime": "rigid", "x": x, "y": y,
            "sx": sx2, "sy": sy2, "sz": sz2, "mass": m2, "rel_m": 0.15, "friction": mu2,
            "stiffness": k2, "yield_f": y2, "hollow": False, "stacked_on": "base_box",
        })

    elif archetype == "articulated_drawer_scene":
        sx, sy, sz = _u(0.090, 0.130, 3), _u(0.080, 0.110, 3), _u(0.042, 0.058, 3)
        x, y = _u(-0.12, 0.08), _u(-0.22, 0.22)
        m = _sample_disjoint_bands(rng, mass_bands, 2)
        mu = _sample_disjoint_bands(rng, fric_bands, 2)
        k = _sample_disjoint_bands(rng, stiff_bands, 0)
        yf = _sample_disjoint_bands(rng, rigid_yield_bands, 1)
        lim = _u(0.20, 0.40)
        j_fric = _u(1.2, 3.8, 1)
        j_damp = _u(1.0, 3.5, 1)
        drw = PhyselBody("drawer", "articulated", [
            Physel("p0", [x, y, sz + 0.06], [1, 0, 0, 0], [sx, sy, sz], [0.15, 0.15],
                   belief=_make_belief(m, mu, k, yf, rel_m=0.10))
        ])
        bodies.append(drw)
        interactions.append(
            JointEdge(
                eid="j_drawer",
                pair=("table.p0", "drawer.p0"),
                joint_type="prismatic",
                axis=np.array([1.0, 0.0, 0.0]),
                anchor=np.zeros(3),
                limits=(0.0, lim),
                damping_belief=GaussianParam(j_damp, 0.2),
                static_friction_belief=GaussianParam(j_fric, 0.2),
            )
        )
        obj_meta.append({
            "kind": "sliding_drawer", "regime": "articulated", "x": x, "y": y,
            "sx": sx, "sy": sy, "sz": sz, "mass": m, "rel_m": 0.10, "friction": mu,
            "stiffness": k, "yield_f": yf, "hollow": False,
            "joint": {"limit": lim, "fric": j_fric, "damp": j_damp},
        })

    else:  # multi_object_desk: cup + rigid block well-separated on table
        r, h = _u(0.038, 0.052, 3), _u(0.050, 0.070, 3)
        xc, yc = _u(0.14, 0.28), _u(-0.15, 0.15)
        mc = _sample_disjoint_bands(rng, cup_mass_bands, 2)
        muc = _sample_disjoint_bands(rng, fric_bands, 2)
        kc = _sample_disjoint_bands(rng, stiff_bands, 0)
        yfc = _sample_disjoint_bands(rng, cup_yield_bands, 1)
        wall = _u(0.008, 0.011, 3)
        cup = make_hollow_vessel("cup", "elastoplastic", (xc, yc), r, h, wall, _make_belief(mc, muc, kc, yfc, rel_m=0.25))
        sx, sy, sz = _u(0.055, 0.075, 3), _u(0.045, 0.060, 3), _u(0.045, 0.065, 3)
        xb, yb = _u(-0.28, -0.14), _u(-0.15, 0.15)
        mb = _sample_disjoint_bands(rng, mass_bands, 2)
        mub = _sample_disjoint_bands(rng, fric_bands, 2)
        kb = _sample_disjoint_bands(rng, stiff_bands, 0)
        yfb = _sample_disjoint_bands(rng, rigid_yield_bands, 1)
        box = PhyselBody("block", "rigid", [
            Physel("p0", [xb, yb, sz + 0.001], [1, 0, 0, 0], [sx, sy, sz], [0.20, 0.20],
                   belief=_make_belief(mb, mub, kb, yfb, rel_m=0.10))
        ])
        bodies.extend([cup, box])
        obj_meta.append({
            "kind": "hollow_cup", "regime": "elastoplastic", "x": xc, "y": yc,
            "sx": r, "sy": r, "sz": h, "mass": mc, "rel_m": 0.25, "friction": muc,
            "stiffness": kc, "yield_f": yfc, "hollow": True, "wall": wall,
        })
        obj_meta.append({
            "kind": "rigid_block", "regime": "rigid", "x": xb, "y": yb,
            "sx": sx, "sy": sy, "sz": sz, "mass": mb, "rel_m": 0.10, "friction": mub,
            "stiffness": kb, "yield_f": yfb, "hollow": False,
        })

    world = PhyselWorld(field=field_obj, bodies=bodies, interactions=interactions)
    meta = {
        "archetype": archetype,
        "gravity_key": g_key,
        "gravity_name": g_name,
        "table_half_size": [tx, ty, tz],
        "objects": obj_meta,
    }
    return world, meta


ARCHETYPES = (
    "fragile_cup_table",
    "hollow_bowl_table",
    "planetary_lift_scene",
    "stacked_blocks",
    "articulated_drawer_scene",
    "multi_object_desk",
)


def _verify_one_mujoco(world: PhyselWorld) -> bool:
    from .bridges.mujoco_bridge import MuJoCoVerifier
    return bool(MuJoCoVerifier().verify_rollout(world, duration_s=0.30)["passed"])


def generate_verified_corpus(
    n_samples: int,
    split: str = "train",
    seed: int = 0,
    n_bins: int = 256,
    verify_with_mujoco: bool = True,
    exclude_hashes: set[str] | None = None,
    n_workers: int = 1,
) -> tuple[list[dict], dict]:
    """Generate a canonicalized, deduplicated, MuJoCo-verified Physel-3D corpus."""
    from concurrent.futures import ProcessPoolExecutor

    start = time.perf_counter()
    rng = np.random.default_rng(seed)
    tokenizer = PhyselTokenizer(n_bins=n_bins)
    verifier = None
    if verify_with_mujoco:
        try:
            import mujoco  # noqa: F401
            from .bridges.mujoco_bridge import MuJoCoVerifier
            verifier = MuJoCoVerifier()
        except ImportError as exc:
            raise ImportError(
                "MuJoCo verification was requested (verify_with_mujoco=True), "
                "but 'mujoco' is not installed. Pass verify_with_mujoco=False explicitly for offline runs."
            ) from exc

    seen = set(exclude_hashes or ())
    records: list[dict] = []
    attempts = 0
    mujoco_rejected = 0
    dup_rejected = 0

    def _sample_candidate(slot_idx: int):
        arch = ARCHETYPES[slot_idx % len(ARCHETYPES)]
        raw_world, meta = sample_procedural_world(rng, arch, split=split)
        canon_world = canonicalize_world(raw_world, rename_bodies=True, rename_physels=True, compute_diag=False)
        canon_str = tokenizer.encode_to_str(canon_world, canonicalize=False)
        h = hashlib.sha256(canon_str.encode("utf-8")).hexdigest()[:16]
        return arch, raw_world, meta, canon_world, canon_str, h

    def _build_record(idx_num: int, arch, raw_world, meta, canon_world, canon_str, h):
        style = 2 if split == "test" else int(rng.integers(2))
        prompt = describe_world_prompt(canon_world, meta, style=style)
        noncanon_world = randomize_world_symmetries(raw_world, rng)
        noncanon_str = tokenizer.encode_to_str(noncanon_world, canonicalize=False)
        return {
            "id": f"{split}_{idx_num:04d}",
            "split": split,
            "hash": h,
            "archetype": arch,
            "meta": meta,
            "prompt": prompt,
            "canonical_tokens": canon_str,
            "noncanonical_tokens": noncanon_str,
            "canonical_ids": tokenizer.encode(canon_world, canonicalize=False),
        }

    if verifier is not None and int(n_workers) > 1:
        batch_sz = max(int(n_workers) * 8, 32)
        with ProcessPoolExecutor(max_workers=int(n_workers)) as pool:
            while len(records) < n_samples and attempts < n_samples * 5:
                remaining = n_samples - len(records)
                need = min(batch_sz, remaining)
                cands = []
                batch_hashes: set[str] = set()
                for k in range(need):
                    item = _sample_candidate(len(records) + k)
                    if item[5] in seen or item[5] in batch_hashes:
                        attempts += 1
                        dup_rejected += 1
                        continue
                    batch_hashes.add(item[5])
                    cands.append(item)
                if not cands:
                    continue
                passed_flags = list(pool.map(_verify_one_mujoco, [c[3] for c in cands]))
                for item, ok in zip(cands, passed_flags):
                    if len(records) >= n_samples:
                        break
                    attempts += 1
                    if not ok:
                        mujoco_rejected += 1
                        continue
                    seen.add(item[5])
                    records.append(_build_record(len(records), *item))
    else:
        while len(records) < n_samples and attempts < n_samples * 5:
            attempts += 1
            item = _sample_candidate(len(records))
            if item[5] in seen:
                dup_rejected += 1
                continue
            if verifier is not None:
                res = verifier.verify_rollout(item[3], duration_s=0.30)
                if not res["passed"]:
                    mujoco_rejected += 1
                    continue
            seen.add(item[5])
            records.append(_build_record(len(records), *item))

    elapsed = max(time.perf_counter() - start, 1e-9)
    stats = {
        "split": split,
        "requested": int(n_samples),
        "generated": len(records),
        "attempts": attempts,
        "mujoco_verified": verifier is not None,
        "mujoco_rejected": mujoco_rejected,
        "dup_rejected": dup_rejected,
        "pass_rate_pct": float(100.0 * len(records) / max(attempts - dup_rejected, 1)),
        "elapsed_s": float(elapsed),
        "scenes_per_sec": float(len(records) / elapsed),
    }
    return records, stats


# ------------------------------------------------------------------
# Physel-3D v0.3 Neutral Multi-Mode Prompts, Leakage Audit & Counterfactuals
# ------------------------------------------------------------------

def describe_world_prompt_v03(
    world: PhyselWorld,
    meta: dict,
    mode: str = "si",
    style: int = 0,
    weight_overrides: dict[int, float] | None = None,
) -> str:
    """Generate codec-neutral physical scene prompt for Bench 9A (si) and Bench 9B (derived_easy/derived_hard).

    Strictly neutral: zero mention of 'canonical', 'discrete', 'bins', 'decimal', or 'JSON'.
    In 'derived_hard', verifies exact invertibility of W/|g|, F_break/2.0, and F_comp/0.002.
    """
    g_name = meta["gravity_name"]
    g_val = float(world.field.gravity_mps2[2])
    g_mag = abs(g_val)
    l_ref = float(world.field.scale_ref_m)
    table_sz = meta["table_half_size"]

    if mode == "si":
        obj_lines = []
        for item in meta["objects"]:
            desc = (
                f"{item['kind']} ({item['regime']}) at xy=({item['x']:.2f},{item['y']:.2f})m"
                f", half-size=({item['sx']:.3f},{item['sy']:.3f},{item['sz']:.3f})m"
                f", mass={item['mass']:.2f}kg (unc={item['rel_m']:.2f})"
                f", friction={item['friction']:.2f}, stiffness={item['stiffness']:.0f}N/m"
                f", yield={item['yield_f']:.1f}N"
            )
            if item.get("hollow"):
                desc += f", hollow cavity wall={item['wall']:.3f}m"
            if item.get("stacked_on"):
                desc += f", stacked atop {item['stacked_on']}"
            if item.get("joint"):
                j = item["joint"]
                desc += f", prismatic +X rail limit={j['limit']:.2f}m static_fric={j['fric']:.1f}N damp={j['damp']:.1f}"
            obj_lines.append(desc)
        if style == 0:
            return (
                f"Generate the Physel-3D world specification directly (no Blender).\n"
                f"Environment: {g_name} gravity (gz={g_val:.2f} m/s^2, L_ref={l_ref:.2f} m).\n"
                f"Fixed table half-size=({table_sz[0]:.2f},{table_sz[1]:.2f},{table_sz[2]:.2f})m with top at z=0.\n"
                f"Dynamic objects:\n- " + "\n- ".join(obj_lines)
            )
        if style == 1:
            return (
                f"Directly emit the Physel-3D representation for this physical scene:\n"
                f"Field: {g_name} (gz={g_val:.2f}, scale_ref={l_ref:.2f}m). "
                f"Table top z=0, half-extents ({table_sz[0]:.2f},{table_sz[1]:.2f},{table_sz[2]:.2f})m.\n"
                f"Objects:\n* " + "\n* ".join(obj_lines)
            )
        return (
            f"Compile the following physical world specification straight into Physel-3D format:\n"
            f"Planetary field={g_name} (gz={g_val:.2f} m/s^2), scale_ref={l_ref:.2f}m.\n"
            f"Support surface: fixed table half-extents ({table_sz[0]:.2f},{table_sz[1]:.2f},{table_sz[2]:.2f})m, top surface z=0.\n"
            f"Entities to instantiate:\n" + "\n".join(f"{k+1}) {line}" for k, line in enumerate(obj_lines))
        )

    if mode == "derived_easy":
        obj_lines = []
        for item in meta["objects"]:
            mass_g = int(round(item["mass"] * 1000.0))
            mu_pct = int(round(item["friction"] * 100.0))
            k_kn = item["stiffness"] / 1000.0
            yf_mn = int(round(item["yield_f"] * 1000.0))
            rel_pct = int(round(item["rel_m"] * 100.0))
            desc = (
                f"{item['kind']} ({item['regime']}) at xy=({int(round(item['x']*100))},{int(round(item['y']*100))})cm"
                f", full_dims=({item['sx']*200:.1f}x{item['sy']*200:.1f}x{item['sz']*200:.1f})cm"
                f", mass={mass_g}g (unc={rel_pct}%)"
                f", friction={mu_pct}%, stiffness={k_kn:.3f}kN/m"
                f", yield={yf_mn}mN"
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
                f"Environment: {g_name} gravity (|g|={g_mag:.2f} m/s^2 downward, scale_ref={l_ref*100:.0f} cm).\n"
                f"Fixed table full_dims=({t_cm[0]:.0f}x{t_cm[1]:.0f}x{t_cm[2]:.0f})cm with top surface at z=0.\n"
                f"Dynamic objects:\n- " + "\n- ".join(obj_lines)
            )
        if style == 1:
            return (
                f"Directly emit the Physel-3D representation for this physical scene:\n"
                f"Field: {g_name} (downward |g|={g_mag:.2f} m/s^2, L_ref={l_ref*100:.0f}cm). "
                f"Table top z=0, full dimensions ({t_cm[0]:.0f}x{t_cm[1]:.0f}x{t_cm[2]:.0f})cm.\n"
                f"Objects:\n* " + "\n* ".join(obj_lines)
            )
        return (
            f"Compile the following physical world specification straight into Physel-3D format:\n"
            f"Planetary field={g_name} (downward |g|={g_mag:.2f} m/s^2), scale_ref={l_ref*100:.0f}cm.\n"
            f"Support surface: fixed table total dimensions ({t_cm[0]:.0f}x{t_cm[1]:.0f}x{t_cm[2]:.0f})cm, top surface z=0.\n"
            f"Entities to instantiate:\n" + "\n".join(f"{k+1}) {line}" for k, line in enumerate(obj_lines))
        )

    if mode == "derived_hard":
        obj_lines = []
        w_ov = weight_overrides or {}
        for idx_o, item in enumerate(meta["objects"]):
            w_n = float(w_ov[idx_o]) if idx_o in w_ov else (float(item["mass"]) * g_mag)
            w_str = f"{w_n:.4f}"
            # Verify exact invertibility to 0.01 kg under |g|
            if round(float(w_str) / g_mag, 2) != round(float(item["mass"]), 2):
                raise ValueError(
                    f"weight {w_str} N under |g|={g_mag} does not invert to mass={item['mass']}"
                )
            f_break = float(item["friction"]) * 2.0
            fb_str = f"{f_break:.3f}"
            if round(float(fb_str) / 2.0, 2) != round(float(item["friction"]), 2):
                raise ValueError(f"breakaway force {fb_str} N does not invert to mu={item['friction']}")
            f_comp = float(item["stiffness"]) * 0.002
            fc_str = f"{f_comp:.3f}"
            if round(float(fc_str) / 0.002) != round(float(item["stiffness"])):
                raise ValueError(f"compression force {fc_str} N does not invert to k={item['stiffness']}")
            yf_mn = int(round(float(item["yield_f"]) * 1000.0))
            rel_pct = int(round(float(item["rel_m"]) * 100.0))
            desc = (
                f"{item['kind']} ({item['regime']}) at xy=({int(round(item['x']*100))},{int(round(item['y']*100))})cm"
                f", full_dims=({item['sx']*200:.1f}x{item['sy']*200:.1f}x{item['sz']*200:.1f})cm"
                f", weight={w_str}N (mass_unc={rel_pct}%)"
                f", breakaway_at_2N={fb_str}N, spring_at_2mm={fc_str}N"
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
                f"Environment: {g_name} gravity (|g|={g_mag:.2f} m/s^2 downward, scale_ref={l_ref*100:.0f} cm).\n"
                f"Fixed table full_dims=({t_cm[0]:.0f}x{t_cm[1]:.0f}x{t_cm[2]:.0f})cm with top surface at z=0.\n"
                f"Measured dynamic objects:\n- " + "\n- ".join(obj_lines)
            )
        if style == 1:
            return (
                f"Directly emit the Physel-3D representation for this physical scene:\n"
                f"Field: {g_name} (downward |g|={g_mag:.2f} m/s^2, L_ref={l_ref*100:.0f}cm). "
                f"Table top z=0, full dimensions ({t_cm[0]:.0f}x{t_cm[1]:.0f}x{t_cm[2]:.0f})cm.\n"
                f"Measured objects:\n* " + "\n* ".join(obj_lines)
            )
        return (
            f"Compile the following physical world specification straight into Physel-3D format:\n"
            f"Planetary field={g_name} (downward |g|={g_mag:.2f} m/s^2), scale_ref={l_ref*100:.0f}cm.\n"
            f"Support surface: fixed table total dimensions ({t_cm[0]:.0f}x{t_cm[1]:.0f}x{t_cm[2]:.0f})cm, top surface z=0.\n"
            f"Measured entities to instantiate:\n" + "\n".join(f"{k+1}) {line}" for k, line in enumerate(obj_lines))
        )

    raise ValueError(f"unsupported v0.3 prompt mode {mode!r}")


def audit_prompt_leakage(prompt: str, meta: dict) -> dict:
    """Audit whether canonical SI target strings for derived parameters appear in a prompt.

    Separates:
      - `same_field_leaks`: target value appearing inside its own observable clause (must always be 0).
      - `leaked_count`: full numeric lexical scan across the entire prompt (including numbers adjacent to
        units or 'x' separators), capturing accidental cross-field collisions (e.g. cm dimension == yield N).
    """
    num_tokens = set(re.findall(r"-?\d+(?:\.\d+)?", prompt, flags=re.ASCII))
    clause_patterns = {
        "mass": r"(?:weight|mass)=[^,\n]+",
        "friction": r"(?:breakaway_at_[0-9.]+N|friction)=[^,\n]+",
        "stiffness": r"(?:spring_at_[0-9.]+mm|stiffness)=[^,\n]+",
        "yield_f": r"(?:crush_limit|yield)=[^,\n]+",
        "sx": r"full_dims=[^,\n]+",
        "sy": r"full_dims=[^,\n]+",
        "sz": r"full_dims=[^,\n]+",
    }
    clause_tokens = {
        k: set(re.findall(r"-?\d+(?:\.\d+)?", " ".join(re.findall(pat, prompt)), flags=re.ASCII))
        for k, pat in clause_patterns.items()
    }
    leaked: list[dict] = []
    same_field: list[dict] = []
    for idx_o, item in enumerate(meta["objects"]):
        checks = {
            "mass": _fmt_canon_dec(item["mass"], 2),
            "friction": _fmt_canon_dec(item["friction"], 2),
            "stiffness": _fmt_canon_dec(item["stiffness"], 0),
            "yield_f": _fmt_canon_dec(item["yield_f"], 1),
            "sx": _fmt_canon_dec(item["sx"], 4),
            "sy": _fmt_canon_dec(item["sy"], 4),
            "sz": _fmt_canon_dec(item["sz"], 4),
        }
        for field_name, canon_str in checks.items():
            if canon_str in clause_tokens[field_name]:
                same_field.append({"obj_idx": idx_o, "field": field_name, "value": canon_str})
            if canon_str in num_tokens:
                leaked.append({"obj_idx": idx_o, "field": field_name, "value": canon_str})
    return {
        "same_field_leaked_count": len(same_field),
        "same_field_leaked_items": same_field,
        "leaked_count": len(leaked),
        "leaked_items": leaked,
    }


def _pack_v03_record(
    rec_id: str,
    split: str,
    arch: str,
    raw_world: PhyselWorld,
    meta: dict,
    rng: np.random.Generator,
    style: int,
    weight_overrides: dict[int, float] | None = None,
    extra: dict | None = None,
) -> dict:
    canon_world = canonicalize_world(raw_world, rename_bodies=True, rename_physels=True, compute_diag=False)
    physir_json = canon_world.to_physir("json", include_diagnostics=False)
    world_hash = hashlib.sha256(physir_json.encode("utf-8")).hexdigest()[:16]
    noncanon_world = randomize_world_symmetries(raw_world, rng)
    targets = {
        "opaque_8bit": encode_world_codec(canon_world, "opaque_8bit", canonicalize=False),
        "opaque_10bit": encode_world_codec(canon_world, "opaque_10bit", canonicalize=False),
        "material_decimal": encode_world_codec(canon_world, "material_decimal", canonicalize=False),
        "full_decimal": encode_world_codec(canon_world, "full_decimal", canonicalize=False),
        "compact_json": encode_world_codec(canon_world, "compact_json", canonicalize=False),
        "full_decimal_noncanonical": encode_world_codec(noncanon_world, "full_decimal", canonicalize=False),
    }
    rec = {
        "id": rec_id,
        "split": split,
        "world_hash": world_hash,
        "archetype": arch,
        "meta": meta,
        "physir_json": physir_json,
        "prompt_si": describe_world_prompt_v03(canon_world, meta, mode="si", style=style),
        "prompt_derived_easy": describe_world_prompt_v03(canon_world, meta, mode="derived_easy", style=style),
        "prompt_derived_hard": describe_world_prompt_v03(
            canon_world, meta, mode="derived_hard", style=style, weight_overrides=weight_overrides,
        ),
        "targets": targets,
    }
    if extra:
        rec.update(extra)
    return rec


def generate_v03_corpus(
    n_samples: int,
    split: str = "train",
    seed: int = 0,
    verify_with_mujoco: bool = True,
    exclude_hashes: set[str] | None = None,
    n_workers: int = 1,
) -> tuple[list[dict], dict]:
    """Generate frozen v0.3 continuous corpus emitting all codecs directly from continuous PhyselWorld."""
    from concurrent.futures import ProcessPoolExecutor

    start = time.perf_counter()
    rng = np.random.default_rng(seed)
    verifier = None
    if verify_with_mujoco:
        try:
            import mujoco  # noqa: F401
            from .bridges.mujoco_bridge import MuJoCoVerifier
            verifier = MuJoCoVerifier()
        except ImportError as exc:
            raise ImportError(
                "MuJoCo verification was requested (verify_with_mujoco=True), "
                "but 'mujoco' is not installed."
            ) from exc

    seen = set(exclude_hashes or ())
    records: list[dict] = []
    attempts = 0
    mujoco_rejected = 0
    dup_rejected = 0

    def _sample_cand(slot_idx: int):
        arch = ARCHETYPES[slot_idx % len(ARCHETYPES)]
        raw_world, meta = sample_procedural_world(rng, arch, split=split)
        canon_world = canonicalize_world(raw_world, rename_bodies=True, rename_physels=True, compute_diag=False)
        pjson = canon_world.to_physir("json", include_diagnostics=False)
        wh = hashlib.sha256(pjson.encode("utf-8")).hexdigest()[:16]
        return arch, raw_world, meta, canon_world, wh

    if verifier is not None and int(n_workers) > 1:
        batch_sz = max(int(n_workers) * 8, 32)
        with ProcessPoolExecutor(max_workers=int(n_workers)) as pool:
            while len(records) < n_samples and attempts < n_samples * 6:
                need = min(batch_sz, n_samples - len(records))
                cands = []
                batch_h: set[str] = set()
                for k in range(need):
                    item = _sample_cand(len(records) + k)
                    if item[4] in seen or item[4] in batch_h:
                        attempts += 1
                        dup_rejected += 1
                        continue
                    batch_h.add(item[4])
                    cands.append(item)
                if not cands:
                    continue
                ok_flags = list(pool.map(_verify_one_mujoco, [c[3] for c in cands]))
                for (arch, raw_w, meta, _, wh), ok in zip(cands, ok_flags):
                    if len(records) >= n_samples:
                        break
                    attempts += 1
                    if not ok:
                        mujoco_rejected += 1
                        continue
                    seen.add(wh)
                    style = 2 if split == "test" else int(rng.integers(2))
                    records.append(_pack_v03_record(f"{split}_{len(records):04d}", split, arch, raw_w, meta, rng, style))
    else:
        while len(records) < n_samples and attempts < n_samples * 6:
            attempts += 1
            arch, raw_w, meta, canon_w, wh = _sample_cand(len(records))
            if wh in seen:
                dup_rejected += 1
                continue
            if verifier is not None:
                res = verifier.verify_rollout(canon_w, duration_s=0.30)
                if not res["passed"]:
                    mujoco_rejected += 1
                    continue
            seen.add(wh)
            style = 2 if split == "test" else int(rng.integers(2))
            records.append(_pack_v03_record(f"{split}_{len(records):04d}", split, arch, raw_w, meta, rng, style))

    elapsed = max(time.perf_counter() - start, 1e-9)
    stats = {
        "split": split,
        "requested": int(n_samples),
        "generated": len(records),
        "attempts": attempts,
        "mujoco_verified": verifier is not None,
        "mujoco_rejected": mujoco_rejected,
        "dup_rejected": dup_rejected,
        "pass_rate_pct": float(100.0 * len(records) / max(attempts - dup_rejected, 1)),
        "elapsed_s": float(elapsed),
        "scenes_per_sec": float(len(records) / elapsed),
    }
    return records, stats


def generate_counterfactual_pairs(
    n_pairs: int = 24,
    seed: int = 202699,
    verify_with_mujoco: bool = True,
) -> list[dict]:
    """Generate 24 paired counterfactual test worlds (48 records) in unseen held-out test bands:
      - 8 gravity-swap weight pairs (EXACT SAME weight string W; Earth vs Mars -> mass jumps ~2.64x)
      - 8 material-force swap pairs (identical geometry/weight; breakaway & spring forces jump across held-out bands)
      - 8 wall-thickness cavity pairs (identical outer vessel & materials; wall 8mm vs 14mm -> CSG cavity shifts)
    """
    verifier = None
    if verify_with_mujoco:
        try:
            import mujoco  # noqa: F401
            from .bridges.mujoco_bridge import MuJoCoVerifier
            verifier = MuJoCoVerifier()
        except ImportError as exc:
            raise ImportError("MuJoCo verification requested for counterfactuals, but 'mujoco' is not installed.") from exc

    rng = np.random.default_rng(seed)
    per_group = max(1, n_pairs // 3)
    b_te = MATERIAL_BANDS["test"]
    records: list[dict] = []

    def _u(lo, hi, dec=2):
        return float(np.round(rng.uniform(lo, hi), dec))

    def _pair_passes(worlds: list[PhyselWorld]) -> bool:
        if verifier is None:
            return True
        return all(
            bool(verifier.verify_rollout(canonicalize_world(w, True, True), duration_s=0.30)["passed"])
            for w in worlds
        )

    # Group 1: Gravity-swap weight pairs (exact same W string -> Earth m_A in [0.20,0.22] vs Mars m_B in [0.53,0.58])
    grav_mass_pairs = ((0.20, 0.53), (0.21, 0.55), (0.22, 0.58))
    p_idx = 0
    while p_idx < per_group:
        m_earth, m_mars = grav_mass_pairs[p_idx % len(grav_mass_pairs)]
        w_common = round(0.5 * (m_earth * 9.81 + m_mars * 3.72), 4)
        assert round(w_common / 9.81, 2) == m_earth and round(w_common / 3.72, 2) == m_mars
        tx, ty, tz = _u(0.60, 0.80, 2), _u(0.55, 0.70, 2), 0.05
        sx, sy, sz = _u(0.050, 0.070, 3), _u(0.045, 0.055, 3), _u(0.042, 0.060, 3)
        x, y = _u(-0.18, 0.18, 2), _u(-0.15, 0.15, 2)
        mu = _sample_disjoint_bands(rng, b_te["friction"], 2)
        k = _sample_disjoint_bands(rng, b_te["stiffness"], 0)
        yf = _sample_disjoint_bands(rng, b_te["rigid_yield"], 1)
        rel_m = _u(0.10, 0.25, 2)

        arm_worlds, arm_specs = [], []
        for tag, g_key, m_val in (("A", "earth", m_earth), ("B", "mars", m_mars)):
            g_name, g_val = GRAVITY_SPECS[g_key]
            w = PhyselWorld(
                field=PhysicsField(scale_ref_m=0.10, mass_ref_kg=0.50, gravity_mps2=(0.0, 0.0, g_val)),
                bodies=[
                    _table_body(tx, ty, tz),
                    PhyselBody("block", "rigid", [
                        Physel("p0", [x, y, sz + 0.001], [1, 0, 0, 0], [sx, sy, sz], [0.20, 0.20],
                               belief=_make_belief(m_val, mu, k, yf, rel_m=rel_m))
                    ]),
                ],
            )
            meta = {
                "archetype": "planetary_lift_scene",
                "gravity_key": g_key,
                "gravity_name": g_name,
                "table_half_size": [tx, ty, tz],
                "objects": [{
                    "kind": "rigid_block", "regime": "rigid", "x": x, "y": y,
                    "sx": sx, "sy": sy, "sz": sz, "mass": m_val, "rel_m": rel_m,
                    "friction": mu, "stiffness": k, "yield_f": yf, "hollow": False,
                }],
            }
            arm_worlds.append(w)
            arm_specs.append((tag, w, meta))
        if not _pair_passes(arm_worlds):
            continue
        for tag, w, meta in arm_specs:
            records.append(_pack_v03_record(
                f"cf_grav_{p_idx:02d}_{tag}", "counterfactual", "planetary_lift_scene", w, meta, rng, style=2,
                weight_overrides={0: w_common},
                extra={"cf_pair_id": f"cf_grav_{p_idx:02d}", "cf_type": "gravity_weight", "cf_arm": tag, "cf_common_weight_n": w_common},
            ))
        p_idx += 1

    # Group 2: Breakaway-force & spring-force swap pairs (low vs high held-out bands)
    p_idx = 0
    while p_idx < per_group:
        g_key = ("earth", "mars", "moon")[p_idx % 3]
        g_name, g_val = GRAVITY_SPECS[g_key]
        tx, ty, tz = _u(0.60, 0.80, 2), _u(0.55, 0.70, 2), 0.05
        sx, sy, sz = _u(0.050, 0.072, 3), _u(0.045, 0.055, 3), _u(0.042, 0.060, 3)
        x, y = _u(-0.18, 0.18, 2), _u(-0.15, 0.15, 2)
        m_val = _sample_disjoint_bands(rng, b_te["rigid_mass"], 2)
        yf = _sample_disjoint_bands(rng, b_te["rigid_yield"], 1)
        rel_m = _u(0.10, 0.25, 2)
        mu_lo = _sample_disjoint_bands(rng, (b_te["friction"][0],), 2)
        mu_hi = _sample_disjoint_bands(rng, (b_te["friction"][1],), 2)
        k_lo = _sample_disjoint_bands(rng, (b_te["stiffness"][0],), 0)
        k_hi = _sample_disjoint_bands(rng, (b_te["stiffness"][1],), 0)

        arm_worlds, arm_specs = [], []
        for tag, mu_v, k_v in (("A", mu_lo, k_lo), ("B", mu_hi, k_hi)):
            w = PhyselWorld(
                field=PhysicsField(scale_ref_m=0.10, mass_ref_kg=0.50, gravity_mps2=(0.0, 0.0, g_val)),
                bodies=[
                    _table_body(tx, ty, tz),
                    PhyselBody("block", "rigid", [
                        Physel("p0", [x, y, sz + 0.001], [1, 0, 0, 0], [sx, sy, sz], [0.20, 0.20],
                               belief=_make_belief(m_val, mu_v, k_v, yf, rel_m=rel_m))
                    ]),
                ],
            )
            meta = {
                "archetype": "planetary_lift_scene",
                "gravity_key": g_key,
                "gravity_name": g_name,
                "table_half_size": [tx, ty, tz],
                "objects": [{
                    "kind": "rigid_block", "regime": "rigid", "x": x, "y": y,
                    "sx": sx, "sy": sy, "sz": sz, "mass": m_val, "rel_m": rel_m,
                    "friction": mu_v, "stiffness": k_v, "yield_f": yf, "hollow": False,
                }],
            }
            arm_worlds.append(w)
            arm_specs.append((tag, w, meta))
        if not _pair_passes(arm_worlds):
            continue
        for tag, w, meta in arm_specs:
            records.append(_pack_v03_record(
                f"cf_mat_{p_idx:02d}_{tag}", "counterfactual", "planetary_lift_scene", w, meta, rng, style=2,
                extra={"cf_pair_id": f"cf_mat_{p_idx:02d}", "cf_type": "material_force", "cf_arm": tag},
            ))
        p_idx += 1

    # Group 3: Wall-thickness CSG cavity swap pairs (thin 8mm vs thick 14mm wall, identical outer vessel)
    p_idx = 0
    while p_idx < per_group:
        is_bowl = (p_idx % 2 == 1)
        arch = "hollow_bowl_table" if is_bowl else "fragile_cup_table"
        kind = "hollow_bowl" if is_bowl else "hollow_cup"
        regime = "rigid" if is_bowl else "elastoplastic"
        g_key = ("earth", "mars", "moon")[p_idx % 3]
        g_name, g_val = GRAVITY_SPECS[g_key]
        tx, ty, tz = _u(0.60, 0.80, 2), _u(0.55, 0.70, 2), 0.05
        r = _u(0.058, 0.074, 3) if is_bowl else _u(0.044, 0.054, 3)
        h = _u(0.042, 0.052, 3) if is_bowl else _u(0.054, 0.070, 3)
        x, y = _u(-0.16, 0.16, 2), _u(-0.14, 0.14, 2)
        m_val = _sample_disjoint_bands(rng, b_te["rigid_mass"] if is_bowl else b_te["cup_mass"], 2)
        mu = _sample_disjoint_bands(rng, b_te["friction"], 2)
        k = _sample_disjoint_bands(rng, b_te["stiffness"], 0)
        yf = _sample_disjoint_bands(rng, b_te["rigid_yield"] if is_bowl else b_te["cup_yield"], 1)
        rel_m = _u(0.10, 0.25, 2)

        arm_worlds, arm_specs = [], []
        for tag, wall_v in (("A", 0.008), ("B", 0.014)):
            vessel = make_hollow_vessel(
                "bowl" if is_bowl else "cup", regime, (x, y), r, h, wall_v,
                _make_belief(m_val, mu, k, yf, rel_m=rel_m), is_bowl=is_bowl,
            )
            w = PhyselWorld(
                field=PhysicsField(scale_ref_m=0.10, mass_ref_kg=0.50, gravity_mps2=(0.0, 0.0, g_val)),
                bodies=[_table_body(tx, ty, tz), vessel],
            )
            meta = {
                "archetype": arch,
                "gravity_key": g_key,
                "gravity_name": g_name,
                "table_half_size": [tx, ty, tz],
                "objects": [{
                    "kind": kind, "regime": regime, "x": x, "y": y,
                    "sx": r, "sy": r, "sz": h, "mass": m_val, "rel_m": rel_m,
                    "friction": mu, "stiffness": k, "yield_f": yf, "hollow": True, "wall": wall_v,
                }],
            }
            arm_worlds.append(w)
            arm_specs.append((tag, wall_v, w, meta))
        if not _pair_passes(arm_worlds):
            continue
        for tag, wall_v, w, meta in arm_specs:
            records.append(_pack_v03_record(
                f"cf_cav_{p_idx:02d}_{tag}", "counterfactual", arch, w, meta, rng, style=2,
                extra={"cf_pair_id": f"cf_cav_{p_idx:02d}", "cf_type": "cavity_wall", "cf_arm": tag, "cf_wall_m": wall_v},
            ))
        p_idx += 1

    return records


# ------------------------------------------------------------------
# Physel-3D v0.4 (Bench 10): Continuous OOD Gravity/Load Laws,
# 48 Independent 1-Factor Counterfactuals & Stratified 1:1:2 Mixed Schedule
# ------------------------------------------------------------------

V04_GRAVITY_BANDS = {
    "train": (
        ("train_lo", 150, 320),     # [1.50, 3.20] m/s^2
        ("train_hi", 650, 1020),    # [6.50, 10.20] m/s^2
    ),
    "test": (
        ("ood_interp", 380, 580),   # [3.80, 5.80] m/s^2 (interpolation gap)
        ("ood_extrap", 1080, 1220), # [10.80, 12.20] m/s^2 (extrapolation band; 1.45*0.60*12.20=10.61N < 11.0N yield)
    ),
}

V04_NORMAL_LOAD_BANDS = {
    "train": ((150, 260), (400, 520)),  # [1.50, 2.60] U [4.00, 5.20] N (0.01 N integer grid)
    "test": ((290, 370), (570, 630)),   # [2.90, 3.70] U [5.70, 6.30] N (strictly disjoint, matches CF N=10*mu)
}

V04_SPRING_DX_MM = {
    "train": (0.5, 0.8, 1.0, 1.5, 1.6, 2.5),  # mm
    "test": (1.2, 2.0),                       # mm (strictly disjoint; max F_comp=2700*0.002=5.40N < 6.6N elastic!)
}


def _sample_int_band(rng: np.random.Generator, bands: tuple[tuple[int, int], ...], scale: float) -> float:
    lo, hi = bands[int(rng.integers(len(bands)))]
    return float(int(rng.integers(lo, hi + 1)) * scale)


def sample_procedural_world_v04(
    rng: np.random.Generator,
    archetype: str,
    split: str = "train",
    gravity_band_override: str | None = None,
) -> tuple[PhyselWorld, dict]:
    """Sample a v0.4 scene with strictly disjoint continuous gravity, probe loads, and material bands."""
    b_cfg = MATERIAL_BANDS["train" if split == "train" else "test"]
    cup_mass_bands = b_cfg["cup_mass"]
    mass_bands = b_cfg["rigid_mass"]
    mass_all_bands = b_cfg["mass_all"]
    fric_bands = b_cfg["friction"]
    stiff_bands = b_cfg["stiffness"]
    cup_yield_bands = b_cfg["cup_yield"]
    rigid_yield_bands = b_cfg["rigid_yield"]

    g_specs = V04_GRAVITY_BANDS["train" if split == "train" else "test"]
    if gravity_band_override is not None:
        g_band, g_lo, g_hi = next(s for s in g_specs if s[0] == gravity_band_override)
    else:
        g_band, g_lo, g_hi = g_specs[int(rng.integers(len(g_specs)))]
    g_mag = round(int(rng.integers(g_lo, g_hi + 1)) * 0.01, 2)
    g_val = -g_mag

    n_load_bands = V04_NORMAL_LOAD_BANDS["train" if split == "train" else "test"]
    dx_choices = V04_SPRING_DX_MM["train" if split == "train" else "test"]

    def _u(lo, hi, dec=2):
        return float(np.round(rng.uniform(lo, hi), dec))

    def _probe_params(stiff: float, yf: float):
        # Strictly enforce elastic probing (k * dx < 0.90 * F_yield and N_load < 0.90 * F_yield) via exact integer arithmetic
        yf_cents = int(round(float(yf) * 100.0))
        max_n_c = (9 * yf_cents - 1) // 10
        valid_n_bands = [(lo, min(hi, max_n_c)) for lo, hi in n_load_bands if lo <= min(hi, max_n_c)]
        if valid_n_bands:
            n_ld = round(_sample_int_band(rng, tuple(valid_n_bands), 0.01), 2)
        else:
            n_ld = round(n_load_bands[0][0] * 0.01, 2)
        stiff_int = int(round(float(stiff)))
        valid_dx = [dx for dx in dx_choices if stiff_int * int(round(dx * 10.0)) * 10 < 9 * yf_cents * 100]
        dx_pool = valid_dx if valid_dx else [min(dx_choices)]
        dx_mm = float(dx_pool[int(rng.integers(len(dx_pool)))])
        return n_ld, dx_mm

    tx = _u(0.55, 0.85, 2)
    ty = _u(0.50, 0.75, 2)
    tz = 0.05
    field_obj = PhysicsField(scale_ref_m=0.10, mass_ref_kg=0.50, gravity_mps2=(0.0, 0.0, g_val))
    bodies: list[PhyselBody] = [_table_body(tx, ty, tz)]
    interactions: list = []
    obj_meta: list[dict] = []

    if archetype == "fragile_cup_table":
        r, h = _u(0.038, 0.055, 3), _u(0.050, 0.075, 3)
        x, y = _u(-0.22, 0.22), _u(-0.18, 0.18)
        m = _sample_disjoint_bands(rng, cup_mass_bands, 2)
        mu = _sample_disjoint_bands(rng, fric_bands, 2)
        k = _sample_disjoint_bands(rng, stiff_bands, 0)
        yf = _sample_disjoint_bands(rng, cup_yield_bands, 1)
        rel_m, wall = _u(0.10, 0.45), _u(0.008, 0.012, 3)
        n_ld, dx_mm = _probe_params(k, yf)
        bodies.append(make_hollow_vessel("cup", "elastoplastic", (x, y), r, h, wall, _make_belief(m, mu, k, yf, rel_m=rel_m)))
        obj_meta.append({
            "kind": "hollow_cup", "regime": "elastoplastic", "x": x, "y": y,
            "sx": r, "sy": r, "sz": h, "mass": m, "rel_m": rel_m, "friction": mu,
            "stiffness": k, "yield_f": yf, "hollow": True, "wall": wall,
            "probe_normal_n": n_ld, "probe_dx_mm": dx_mm,
        })

    elif archetype == "hollow_bowl_table":
        r, h = _u(0.055, 0.080, 3), _u(0.038, 0.055, 3)
        x, y = _u(-0.20, 0.20), _u(-0.18, 0.18)
        m = _sample_disjoint_bands(rng, mass_bands, 2)
        mu = _sample_disjoint_bands(rng, fric_bands, 2)
        k = _sample_disjoint_bands(rng, stiff_bands, 0)
        yf = _sample_disjoint_bands(rng, rigid_yield_bands, 1)
        rel_m, wall = _u(0.05, 0.25), _u(0.009, 0.014, 3)
        n_ld, dx_mm = _probe_params(k, yf)
        bodies.append(make_hollow_vessel("bowl", "rigid", (x, y), r, h, wall, _make_belief(m, mu, k, yf, rel_m=rel_m), is_bowl=True))
        obj_meta.append({
            "kind": "hollow_bowl", "regime": "rigid", "x": x, "y": y,
            "sx": r, "sy": r, "sz": h, "mass": m, "rel_m": rel_m, "friction": mu,
            "stiffness": k, "yield_f": yf, "hollow": True, "wall": wall,
            "probe_normal_n": n_ld, "probe_dx_mm": dx_mm,
        })

    elif archetype == "planetary_lift_scene":
        # Sample across mass_all in BOTH train and test so Gravity CF (cup_mass <-> rigid_mass) has 0 drift!
        sx = _u(0.045, 0.075, 3)
        sy = _u(0.045, sx, 3)
        sz = _u(0.040, 0.065, 3)
        x, y = _u(-0.22, 0.22), _u(-0.18, 0.18)
        m = _sample_disjoint_bands(rng, mass_all_bands, 2)
        mu = _sample_disjoint_bands(rng, fric_bands, 2)
        k = _sample_disjoint_bands(rng, stiff_bands, 0)
        yf = _sample_disjoint_bands(rng, rigid_yield_bands, 1)
        rel_m = _u(0.05, 0.35)
        n_ld, dx_mm = _probe_params(k, yf)
        bodies.append(PhyselBody("block", "rigid", [
            Physel("p0", [x, y, sz + 0.001], [1, 0, 0, 0], [sx, sy, sz], [0.20, 0.20],
                   belief=_make_belief(m, mu, k, yf, rel_m=rel_m))
        ]))
        obj_meta.append({
            "kind": "rigid_block", "regime": "rigid", "x": x, "y": y,
            "sx": sx, "sy": sy, "sz": sz, "mass": m, "rel_m": rel_m, "friction": mu,
            "stiffness": k, "yield_f": yf, "hollow": False,
            "probe_normal_n": n_ld, "probe_dx_mm": dx_mm,
        })

    elif archetype == "stacked_blocks":
        x, y = _u(-0.18, 0.18), _u(-0.16, 0.16)
        sx1, sy1, sz1 = _u(0.075, 0.095, 3), _u(0.065, 0.075, 3), _u(0.038, 0.052, 3)
        sx2, sy2, sz2 = _u(0.040, 0.055, 3), _u(0.035, 0.045, 3), _u(0.032, 0.045, 3)
        m1, m2 = _sample_disjoint_bands(rng, mass_bands, 2), _sample_disjoint_bands(rng, cup_mass_bands, 2)
        mu1, mu2 = _sample_disjoint_bands(rng, fric_bands, 2), _sample_disjoint_bands(rng, fric_bands, 2)
        k1, k2 = _sample_disjoint_bands(rng, stiff_bands, 0), _sample_disjoint_bands(rng, stiff_bands, 0)
        y1, y2 = _sample_disjoint_bands(rng, rigid_yield_bands, 1), _sample_disjoint_bands(rng, rigid_yield_bands, 1)
        n1, dx1 = _probe_params(k1, y1)
        n2, dx2 = _probe_params(k2, y2)
        bodies.extend([
            PhyselBody("base_box", "rigid", [
                Physel("p0", [x, y, sz1 + 0.001], [1, 0, 0, 0], [sx1, sy1, sz1], [0.18, 0.18],
                       belief=_make_belief(m1, mu1, k1, y1, rel_m=0.10))
            ]),
            PhyselBody("top_box", "rigid", [
                Physel("p0", [x, y, 2.0 * sz1 + sz2 + 0.002], [1, 0, 0, 0], [sx2, sy2, sz2], [0.18, 0.18],
                       belief=_make_belief(m2, mu2, k2, y2, rel_m=0.15))
            ]),
        ])
        obj_meta.append({
            "kind": "base_box", "regime": "rigid", "x": x, "y": y,
            "sx": sx1, "sy": sy1, "sz": sz1, "mass": m1, "rel_m": 0.10, "friction": mu1,
            "stiffness": k1, "yield_f": y1, "hollow": False,
            "probe_normal_n": n1, "probe_dx_mm": dx1,
        })
        obj_meta.append({
            "kind": "top_box", "regime": "rigid", "x": x, "y": y,
            "sx": sx2, "sy": sy2, "sz": sz2, "mass": m2, "rel_m": 0.15, "friction": mu2,
            "stiffness": k2, "yield_f": y2, "hollow": False, "stacked_on": "base_box",
            "probe_normal_n": n2, "probe_dx_mm": dx2,
        })

    elif archetype == "articulated_drawer_scene":
        sx, sy, sz = _u(0.090, 0.130, 3), _u(0.080, 0.110, 3), _u(0.042, 0.058, 3)
        x, y = _u(-0.12, 0.08), _u(-0.22, 0.22)
        m = _sample_disjoint_bands(rng, mass_bands, 2)
        mu = _sample_disjoint_bands(rng, fric_bands, 2)
        k = _sample_disjoint_bands(rng, stiff_bands, 0)
        yf = _sample_disjoint_bands(rng, rigid_yield_bands, 1)
        lim, j_fric, j_damp = _u(0.20, 0.40), _u(1.2, 3.8, 1), _u(1.0, 3.5, 1)
        n_ld, dx_mm = _probe_params(k, yf)
        bodies.append(PhyselBody("drawer", "articulated", [
            Physel("p0", [x, y, sz + 0.06], [1, 0, 0, 0], [sx, sy, sz], [0.15, 0.15],
                   belief=_make_belief(m, mu, k, yf, rel_m=0.10))
        ]))
        interactions.append(JointEdge(
            eid="j_drawer", pair=("table.p0", "drawer.p0"), joint_type="prismatic",
            axis=np.array([1.0, 0.0, 0.0]), anchor=np.zeros(3), limits=(0.0, lim),
            damping_belief=GaussianParam(j_damp, 0.2), static_friction_belief=GaussianParam(j_fric, 0.2),
        ))
        obj_meta.append({
            "kind": "sliding_drawer", "regime": "articulated", "x": x, "y": y,
            "sx": sx, "sy": sy, "sz": sz, "mass": m, "rel_m": 0.10, "friction": mu,
            "stiffness": k, "yield_f": yf, "hollow": False,
            "joint": {"limit": lim, "fric": j_fric, "damp": j_damp},
            "probe_normal_n": n_ld, "probe_dx_mm": dx_mm,
        })

    else:  # multi_object_desk
        r, h = _u(0.038, 0.052, 3), _u(0.050, 0.070, 3)
        xc, yc = _u(0.14, 0.28), _u(-0.15, 0.15)
        mc = _sample_disjoint_bands(rng, cup_mass_bands, 2)
        muc = _sample_disjoint_bands(rng, fric_bands, 2)
        kc = _sample_disjoint_bands(rng, stiff_bands, 0)
        yfc = _sample_disjoint_bands(rng, cup_yield_bands, 1)
        wall = _u(0.008, 0.011, 3)
        nc, dxc = _probe_params(kc, yfc)
        sx, sy, sz = _u(0.055, 0.075, 3), _u(0.045, 0.060, 3), _u(0.045, 0.065, 3)
        xb, yb = _u(-0.28, -0.14), _u(-0.15, 0.15)
        mb = _sample_disjoint_bands(rng, mass_bands, 2)
        mub = _sample_disjoint_bands(rng, fric_bands, 2)
        kb = _sample_disjoint_bands(rng, stiff_bands, 0)
        yfb = _sample_disjoint_bands(rng, rigid_yield_bands, 1)
        nb, dxb = _probe_params(kb, yfb)
        bodies.extend([
            make_hollow_vessel("cup", "elastoplastic", (xc, yc), r, h, wall, _make_belief(mc, muc, kc, yfc, rel_m=0.25)),
            PhyselBody("block", "rigid", [
                Physel("p0", [xb, yb, sz + 0.001], [1, 0, 0, 0], [sx, sy, sz], [0.20, 0.20],
                       belief=_make_belief(mb, mub, kb, yfb, rel_m=0.10))
            ]),
        ])
        obj_meta.append({
            "kind": "hollow_cup", "regime": "elastoplastic", "x": xc, "y": yc,
            "sx": r, "sy": r, "sz": h, "mass": mc, "rel_m": 0.25, "friction": muc,
            "stiffness": kc, "yield_f": yfc, "hollow": True, "wall": wall,
            "probe_normal_n": nc, "probe_dx_mm": dxc,
        })
        obj_meta.append({
            "kind": "rigid_block", "regime": "rigid", "x": xb, "y": yb,
            "sx": sx, "sy": sy, "sz": sz, "mass": mb, "rel_m": 0.10, "friction": mub,
            "stiffness": kb, "yield_f": yfb, "hollow": False,
            "probe_normal_n": nb, "probe_dx_mm": dxb,
        })

    world = PhyselWorld(field=field_obj, bodies=bodies, interactions=interactions)
    meta = {
        "archetype": archetype,
        "gravity_key": g_band,
        "gravity_band": g_band,
        "gravity_name": f"World(g={g_mag:.2f})",
        "gravity_z": g_val,
        "table_half_size": [tx, ty, tz],
        "objects": obj_meta,
    }
    return world, meta


def describe_world_prompt_v04(
    world: PhyselWorld,
    meta: dict,
    mode: str = "si",
    style: int = 0,
) -> str:
    """Generate v0.4 codec-neutral prompt supporting continuous gravities and arbitrary probe loads (N_load, dx_mm)."""
    g_val = float(world.field.gravity_mps2[2])
    g_mag = abs(g_val)
    l_ref = float(world.field.scale_ref_m)
    table_sz = meta["table_half_size"]

    if mode == "si":
        obj_lines = []
        for item in meta["objects"]:
            desc = (
                f"{item['kind']} ({item['regime']}) at xy=({item['x']:.2f},{item['y']:.2f})m"
                f", half-size=({item['sx']:.3f},{item['sy']:.3f},{item['sz']:.3f})m"
                f", mass={item['mass']:.2f}kg (unc={item['rel_m']:.2f})"
                f", friction={item['friction']:.2f}, stiffness={item['stiffness']:.0f}N/m"
                f", yield={item['yield_f']:.1f}N"
            )
            if item.get("hollow"):
                desc += f", hollow cavity wall={item['wall']:.3f}m"
            if item.get("stacked_on"):
                desc += f", stacked atop {item['stacked_on']}"
            if item.get("joint"):
                j = item["joint"]
                desc += f", prismatic +X rail limit={j['limit']:.2f}m static_fric={j['fric']:.1f}N damp={j['damp']:.1f}"
            obj_lines.append(desc)
        if style == 0:
            return (
                f"Generate the Physel-3D world specification directly (no Blender).\n"
                f"Environment: downward gravity gz={g_val:.2f} m/s^2, L_ref={l_ref:.2f} m.\n"
                f"Fixed table half-size=({table_sz[0]:.2f},{table_sz[1]:.2f},{table_sz[2]:.2f})m with top at z=0.\n"
                f"Dynamic objects:\n- " + "\n- ".join(obj_lines)
            )
        if style == 1:
            return (
                f"Directly emit the Physel-3D representation for this physical scene:\n"
                f"Field: gz={g_val:.2f} m/s^2, scale_ref={l_ref:.2f}m. "
                f"Table top z=0, half-extents ({table_sz[0]:.2f},{table_sz[1]:.2f},{table_sz[2]:.2f})m.\n"
                f"Objects:\n* " + "\n* ".join(obj_lines)
            )
        return (
            f"Compile the following physical world specification straight into Physel-3D format:\n"
            f"Gravity field gz={g_val:.2f} m/s^2, scale_ref={l_ref:.2f}m.\n"
            f"Support surface: fixed table half-extents ({table_sz[0]:.2f},{table_sz[1]:.2f},{table_sz[2]:.2f})m, top surface z=0.\n"
            f"Entities to instantiate:\n" + "\n".join(f"{k+1}) {line}" for k, line in enumerate(obj_lines))
        )

    if mode == "derived_easy":
        obj_lines = []
        for item in meta["objects"]:
            mass_g = int(round(item["mass"] * 1000.0))
            mu_pct = int(round(item["friction"] * 100.0))
            k_kn = item["stiffness"] / 1000.0
            yf_mn = int(round(item["yield_f"] * 1000.0))
            rel_pct = int(round(item["rel_m"] * 100.0))
            desc = (
                f"{item['kind']} ({item['regime']}) at xy=({int(round(item['x']*100))},{int(round(item['y']*100))})cm"
                f", full_dims=({item['sx']*200:.1f}x{item['sy']*200:.1f}x{item['sz']*200:.1f})cm"
                f", mass={mass_g}g (unc={rel_pct}%)"
                f", friction={mu_pct}%, stiffness={k_kn:.3f}kN/m"
                f", yield={yf_mn}mN"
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
                f"Dynamic objects:\n- " + "\n- ".join(obj_lines)
            )
        if style == 1:
            return (
                f"Directly emit the Physel-3D representation for this physical scene:\n"
                f"Field: downward |g|={g_mag:.2f} m/s^2, L_ref={l_ref*100:.0f}cm. "
                f"Table top z=0, full dimensions ({t_cm[0]:.0f}x{t_cm[1]:.0f}x{t_cm[2]:.0f})cm.\n"
                f"Objects:\n* " + "\n* ".join(obj_lines)
            )
        return (
            f"Compile the following physical world specification straight into Physel-3D format:\n"
            f"Downward gravity |g|={g_mag:.2f} m/s^2, scale_ref={l_ref*100:.0f}cm.\n"
            f"Support surface: fixed table total dimensions ({t_cm[0]:.0f}x{t_cm[1]:.0f}x{t_cm[2]:.0f})cm, top surface z=0.\n"
            f"Entities to instantiate:\n" + "\n".join(f"{k+1}) {line}" for k, line in enumerate(obj_lines))
        )

    if mode == "derived_hard":
        obj_lines = []
        for item in meta["objects"]:
            n_ld = float(item["probe_normal_n"])
            dx_mm = float(item["probe_dx_mm"])
            w_str = f"{float(item['mass']) * g_mag:.4f}"
            fb_str = f"{float(item['friction']) * n_ld:.4f}"
            fc_str = f"{float(item['stiffness']) * (dx_mm / 1000.0):.4f}"
            # Verify exact string-level invertibility on all 3 laws
            if round(float(w_str) / g_mag, 2) != round(float(item["mass"]), 2):
                raise ValueError(f"weight {w_str}/{g_mag} != {item['mass']}")
            if round(float(fb_str) / n_ld, 2) != round(float(item["friction"]), 2):
                raise ValueError(f"breakaway {fb_str}/{n_ld} != {item['friction']}")
            if round(float(fc_str) / (dx_mm / 1000.0)) != round(float(item["stiffness"])):
                raise ValueError(f"spring {fc_str}/{dx_mm}mm != {item['stiffness']}")
            yf_mn = int(round(float(item["yield_f"]) * 1000.0))
            rel_pct = int(round(float(item["rel_m"]) * 100.0))
            desc = (
                f"{item['kind']} ({item['regime']}) at xy=({int(round(item['x']*100))},{int(round(item['y']*100))})cm"
                f", full_dims=({item['sx']*200:.1f}x{item['sy']*200:.1f}x{item['sz']*200:.1f})cm"
                f", weight={w_str}N (mass_unc={rel_pct}%)"
                f", breakaway_at_{n_ld:.2f}N={fb_str}N, spring_at_{dx_mm:.1f}mm={fc_str}N"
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

    raise ValueError(f"unsupported v0.4 prompt mode {mode!r}")


def format_calc_prefix(canon_world: PhyselWorld, meta: dict, mode: str) -> str:
    """Deterministic per-body structured calculation block (<calc>...</calc>) aligned to canonical body order."""
    g_mag = abs(float(canon_world.field.gravity_mps2[2]))
    dyn_bodies = [b for b in canon_world.bodies if b.regime != "fixed"]
    # Match meta objects to canonical dynamic bodies by XY + mass/regime proximity
    used = set()
    lines = ["<calc>"]
    for b in dyn_bodies:
        p0 = next(p for p in b.physels if p.sign >= 0)
        best_i = None
        best_d = 1e9
        for i, item in enumerate(meta["objects"]):
            if i in used:
                continue
            d = (
                abs(p0.pos[0] - item["x"]) + abs(p0.pos[1] - item["y"])
                + (0.0 if b.regime == item["regime"] else 10.0)
                + abs(b.total_mass_belief().mean - item["mass"])
            )
            if d < best_d:
                best_d = d
                best_i = i
        used.add(best_i)
        item = meta["objects"][best_i]
        m_s = _fmt_canon_dec(item["mass"], 2)
        mu_s = _fmt_canon_dec(item["friction"], 2)
        k_s = _fmt_canon_dec(item["stiffness"], 0)
        y_s = _fmt_canon_dec(item["yield_f"], 1)
        if mode == "derived_hard":
            w_s = f"{item['mass'] * g_mag:.4f}"
            n_ld = float(item["probe_normal_n"])
            fb_s = f"{item['friction'] * n_ld:.4f}"
            dx_mm = float(item["probe_dx_mm"])
            fc_s = f"{item['stiffness'] * (dx_mm / 1000.0):.4f}"
            ymn = int(round(item["yield_f"] * 1000.0))
            lines.append(
                f"{b.id}: m={w_s}/{g_mag:.2f}={m_s} mu={fb_s}/{n_ld:.2f}={mu_s} "
                f"k={fc_s}/{dx_mm/1000.0:.4f}={k_s} Fy={ymn}/1000={y_s}"
            )
        elif mode == "derived_easy":
            mg = int(round(item["mass"] * 1000.0))
            mup = int(round(item["friction"] * 100.0))
            kkn = f"{item['stiffness']/1000.0:.3f}"
            ymn = int(round(item["yield_f"] * 1000.0))
            lines.append(
                f"{b.id}: m={mg}/1000={m_s} mu={mup}/100={mu_s} "
                f"k={kkn}*1000={k_s} Fy={ymn}/1000={y_s}"
            )
        else:
            lines.append(f"{b.id}: m={m_s} mu={mu_s} k={k_s} Fy={y_s}")
    lines.append("</calc>")
    return "\n".join(lines)


def strip_calc_prefix(text: str, strict: bool = True) -> tuple[str | None, str]:
    """Extract optional leading <calc>...</calc> block and return (calc_block, world_payload)."""
    s = text.strip()
    if not s.startswith("<calc>"):
        if strict:
            raise ValueError("structured calc output must start with <calc>")
        return None, s
    end = s.find("</calc>")
    if end < 0:
        raise ValueError("unclosed <calc> block")
    calc_block = s[:end + len("</calc>")]
    rest = s[end + len("</calc>"):].strip()
    if strict and ("<calc>" in rest or "</calc>" in rest):
        raise ValueError("duplicate <calc> block")
    return calc_block, rest


def _pack_v04_record(
    rec_id: str,
    split: str,
    arch: str,
    raw_world: PhyselWorld,
    meta: dict,
    rng: np.random.Generator,
    style: int,
    extra: dict | None = None,
) -> dict:
    canon_world = canonicalize_world(raw_world, rename_bodies=True, rename_physels=True, compute_diag=False, mode="closest_identity")
    physir_json = canon_world.to_physir("json", include_diagnostics=False)
    world_hash = hashlib.sha256(physir_json.encode("utf-8")).hexdigest()[:16]
    noncanon_world = randomize_world_symmetries(raw_world, rng)
    full_dec = encode_world_codec(raw_world, "full_decimal", canonicalize=True, canon_mode="closest_identity")
    targets = {
        "opaque_8bit": encode_world_codec(raw_world, "opaque_8bit", canonicalize=True, canon_mode="closest_identity"),
        "opaque_10bit": encode_world_codec(raw_world, "opaque_10bit", canonicalize=True, canon_mode="closest_identity"),
        "material_decimal": encode_world_codec(raw_world, "material_decimal", canonicalize=True, canon_mode="closest_identity"),
        "full_decimal": full_dec,
        "compact_json": encode_world_codec(raw_world, "compact_json", canonicalize=True, canon_mode="closest_identity"),
        "full_decimal_oldcanon": encode_world_codec(raw_world, "full_decimal", canonicalize=True, canon_mode="size_sorted"),
        "full_decimal_noncanonical": encode_world_codec(noncanon_world, "full_decimal", canonicalize=False),
        "full_decimal_calc_si": format_calc_prefix(canon_world, meta, "si") + "\n" + full_dec,
        "full_decimal_calc_easy": format_calc_prefix(canon_world, meta, "derived_easy") + "\n" + full_dec,
        "full_decimal_calc_hard": format_calc_prefix(canon_world, meta, "derived_hard") + "\n" + full_dec,
    }
    rec = {
        "id": rec_id,
        "split": split,
        "world_hash": world_hash,
        "archetype": arch,
        "gravity_band": meta["gravity_band"],
        "meta": meta,
        "physir_json": physir_json,
        "prompt_si": describe_world_prompt_v04(canon_world, meta, mode="si", style=style),
        "prompt_derived_easy": describe_world_prompt_v04(canon_world, meta, mode="derived_easy", style=style),
        "prompt_derived_hard": describe_world_prompt_v04(canon_world, meta, mode="derived_hard", style=style),
        "targets": targets,
    }
    if extra:
        rec.update(extra)
    return rec


def generate_v04_corpus(
    n_samples: int,
    split: str = "train",
    seed: int = 0,
    verify_with_mujoco: bool = True,
    exclude_hashes: set[str] | None = None,
    n_workers: int = 1,
) -> tuple[list[dict], dict]:
    """Generate frozen v0.4 OOD continuous-law corpus with balanced (archetype, gravity_band) strata."""
    from concurrent.futures import ProcessPoolExecutor

    start = time.perf_counter()
    rng = np.random.default_rng(seed)
    verifier = None
    if verify_with_mujoco:
        try:
            import mujoco  # noqa: F401
            from .bridges.mujoco_bridge import MuJoCoVerifier
            verifier = MuJoCoVerifier()
        except ImportError as exc:
            raise ImportError("MuJoCo verification requested, but 'mujoco' is not installed.") from exc

    g_band_names = [s[0] for s in V04_GRAVITY_BANDS["train" if split == "train" else "test"]]
    seen = set(exclude_hashes or ())
    records: list[dict] = []
    attempts = 0
    mujoco_rejected = 0
    dup_rejected = 0
    rejected_by_band: dict[str, int] = {gb: 0 for gb in g_band_names}
    rejected_by_arch: dict[str, int] = {a: 0 for a in ARCHETYPES}

    def _sample_cand(slot_idx: int):
        arch = ARCHETYPES[slot_idx % len(ARCHETYPES)]
        g_band = g_band_names[(slot_idx // len(ARCHETYPES)) % len(g_band_names)]
        raw_world, meta = sample_procedural_world_v04(rng, arch, split=split, gravity_band_override=g_band)
        canon_world = canonicalize_world(raw_world, rename_bodies=True, rename_physels=True, compute_diag=False, mode="closest_identity")
        pjson = canon_world.to_physir("json", include_diagnostics=False)
        wh = hashlib.sha256(pjson.encode("utf-8")).hexdigest()[:16]
        return arch, g_band, raw_world, meta, canon_world, wh

    if verifier is not None and int(n_workers) > 1:
        batch_sz = max(int(n_workers) * 8, 32)
        with ProcessPoolExecutor(max_workers=int(n_workers)) as pool:
            while len(records) < n_samples and attempts < n_samples * 8:
                need = min(batch_sz, n_samples - len(records))
                cands = []
                batch_h: set[str] = set()
                for k in range(need):
                    item = _sample_cand(len(records) + k)
                    if item[5] in seen or item[5] in batch_h:
                        attempts += 1
                        dup_rejected += 1
                        continue
                    batch_h.add(item[5])
                    cands.append(item)
                if not cands:
                    continue
                ok_flags = list(pool.map(_verify_one_mujoco, [c[4] for c in cands]))
                for (arch, g_band, raw_w, meta, _, wh), ok in zip(cands, ok_flags):
                    if len(records) >= n_samples:
                        break
                    attempts += 1
                    if not ok:
                        mujoco_rejected += 1
                        rejected_by_band[g_band] += 1
                        rejected_by_arch[arch] += 1
                        continue
                    seen.add(wh)
                    style = 2 if split == "test" else int(rng.integers(2))
                    records.append(_pack_v04_record(f"{split}_{len(records):04d}", split, arch, raw_w, meta, rng, style))
    else:
        while len(records) < n_samples and attempts < n_samples * 8:
            attempts += 1
            arch, g_band, raw_w, meta, canon_w, wh = _sample_cand(len(records))
            if wh in seen:
                dup_rejected += 1
                continue
            if verifier is not None:
                if not verifier.verify_rollout(canon_w, duration_s=0.30)["passed"]:
                    mujoco_rejected += 1
                    rejected_by_band[g_band] += 1
                    rejected_by_arch[arch] += 1
                    continue
            seen.add(wh)
            style = 2 if split == "test" else int(rng.integers(2))
            records.append(_pack_v04_record(f"{split}_{len(records):04d}", split, arch, raw_w, meta, rng, style))

    elapsed = max(time.perf_counter() - start, 1e-9)
    stats = {
        "split": split,
        "requested": int(n_samples),
        "generated": len(records),
        "attempts": attempts,
        "mujoco_verified": verifier is not None,
        "mujoco_rejected": mujoco_rejected,
        "rejected_by_gravity_band": rejected_by_band,
        "rejected_by_archetype": rejected_by_arch,
        "dup_rejected": dup_rejected,
        "pass_rate_pct": float(100.0 * len(records) / max(attempts - dup_rejected, 1)),
        "elapsed_s": float(elapsed),
        "scenes_per_sec": float(len(records) / elapsed),
    }
    return records, stats


def generate_v04_counterfactual_pairs(
    seed: int = 202644,
    verify_with_mujoco: bool = True,
) -> list[dict]:
    """Generate 48 strictly independent 1-factor counterfactual pairs (96 records = 6 groups x 8 pairs):
      1. cf_gravity_denom   (8): exact integer-product W = m_A*g_A = m_B*g_B; ONLY unseen |g| changes!
      2. cf_friction_num    (8): fixed unseen N_load; ONLY F_break changes (k, m, yield, geom invariant).
      3. cf_friction_denom  (8): exact F_break = 10*mu_L*mu_H; ONLY unseen N_load changes!
      4. cf_stiffness_num   (8): fixed unseen dx; ONLY F_comp changes (mu, m, yield, geom invariant).
      5. cf_stiffness_denom (8): exact F_comp = k_L*0.0020 = k_H*0.0012; ONLY unseen dx changes!
      6. cf_wall_only       (8): varied Δw ∈ {5,6,7,8} mm; ONLY hollow wall changes.
    """
    verifier = None
    if verify_with_mujoco:
        try:
            import mujoco  # noqa: F401
            from .bridges.mujoco_bridge import MuJoCoVerifier
            verifier = MuJoCoVerifier()
        except ImportError as exc:
            raise ImportError("MuJoCo verification requested for v0.4 counterfactuals, but 'mujoco' is not installed.") from exc

    rng = np.random.default_rng(seed)
    b_te = MATERIAL_BANDS["test"]
    records: list[dict] = []

    def _u(lo, hi, dec=2):
        return float(np.round(rng.uniform(lo, hi), dec))

    def _pair_passes(worlds: list[PhyselWorld]) -> bool:
        if verifier is None:
            return True
        return all(
            bool(verifier.verify_rollout(canonicalize_world(w, True, True, mode="closest_identity"), duration_s=0.30)["passed"])
            for w in worlds
        )

    def _make_block_world(g_mag: float, tx: float, ty: float, x: float, y: float, sx: float, sy: float, sz: float,
                          m: float, mu: float, k: float, yf: float, rel_m: float, n_ld: float, dx_mm: float, g_band: str):
        w = PhyselWorld(
            field=PhysicsField(scale_ref_m=0.10, mass_ref_kg=0.50, gravity_mps2=(0.0, 0.0, -g_mag)),
            bodies=[
                _table_body(tx, ty, 0.05),
                PhyselBody("block", "rigid", [
                    Physel("p0", [x, y, sz + 0.001], [1, 0, 0, 0], [sx, sy, sz], [0.20, 0.20],
                           belief=_make_belief(m, mu, k, yf, rel_m=rel_m))
                ]),
            ],
        )
        meta = {
            "archetype": "planetary_lift_scene",
            "gravity_key": g_band,
            "gravity_band": g_band,
            "gravity_name": f"World(g={g_mag:.2f})",
            "gravity_z": -g_mag,
            "table_half_size": [tx, ty, 0.05],
            "objects": [{
                "kind": "rigid_block", "regime": "rigid", "x": x, "y": y,
                "sx": sx, "sy": sy, "sz": sz, "mass": m, "rel_m": rel_m,
                "friction": mu, "stiffness": k, "yield_f": yf, "hollow": False,
                "probe_normal_n": n_ld, "probe_dx_mm": dx_mm,
            }],
        }
        return w, meta

    # 1. cf_gravity_denom (8 distinct exact integer-product pairs: mA*gA == mB*gB identically!)
    exact_grav_pairs = (
        (0.18, 11.44, 0.52, 3.96),  # W = 2.0592 N
        (0.19, 11.66, 0.53, 4.18),  # W = 2.2154 N
        (0.20, 11.88, 0.54, 4.40),  # W = 2.3760 N
        (0.20, 12.00, 0.60, 4.00),  # W = 2.4000 N
        (0.21, 11.60, 0.58, 4.20),  # W = 2.4360 N
        (0.21, 11.76, 0.56, 4.41),  # W = 2.4696 N
        (0.22, 11.40, 0.57, 4.40),  # W = 2.5080 N
        (0.22, 11.60, 0.55, 4.64),  # W = 2.5520 N
    )
    for p_idx, (m_a, g_a, m_b, g_b) in enumerate(exact_grav_pairs):
        assert round(m_a * g_a, 6) == round(m_b * g_b, 6)
        while True:
            tx, ty = _u(0.60, 0.80, 2), _u(0.55, 0.70, 2)
            sx, sy, sz = _u(0.050, 0.070, 3), _u(0.045, 0.055, 3), _u(0.042, 0.060, 3)
            x, y = _u(-0.18, 0.18, 2), _u(-0.15, 0.15, 2)
            mu = _sample_disjoint_bands(rng, b_te["friction"], 2)
            k = _sample_disjoint_bands(rng, b_te["stiffness"], 0)
            yf = _sample_disjoint_bands(rng, b_te["rigid_yield"], 1)
            rel_m = _u(0.10, 0.25, 2)
            n_ld = round(_sample_int_band(rng, V04_NORMAL_LOAD_BANDS["test"], 0.01), 2)
            dx_mm = float(V04_SPRING_DX_MM["test"][p_idx % 2])
            wa, ma_meta = _make_block_world(g_a, tx, ty, x, y, sx, sy, sz, m_a, mu, k, yf, rel_m, n_ld, dx_mm, "ood_extrap")
            wb, mb_meta = _make_block_world(g_b, tx, ty, x, y, sx, sy, sz, m_b, mu, k, yf, rel_m, n_ld, dx_mm, "ood_interp")
            if _pair_passes([wa, wb]):
                break
        for tag, w, meta in (("A", wa, ma_meta), ("B", wb, mb_meta)):
            records.append(_pack_v04_record(
                f"cf_gden_{p_idx:02d}_{tag}", "counterfactual", "planetary_lift_scene", w, meta, rng, style=2,
                extra={"cf_pair_id": f"cf_gden_{p_idx:02d}", "cf_type": "cf_gravity_denom", "cf_arm": tag},
            ))

    # 2. cf_friction_num (8 pairs: fixed unseen N_load; ONLY F_break changes -> mu jumps; k, m, yield invariant!)
    for p_idx in range(8):
        while True:
            g_band, g_lo, g_hi = V04_GRAVITY_BANDS["test"][p_idx % 2]
            g_mag = round(int(rng.integers(g_lo, g_hi + 1)) * 0.01, 2)
            tx, ty = _u(0.60, 0.80, 2), _u(0.55, 0.70, 2)
            sx, sy, sz = _u(0.050, 0.070, 3), _u(0.045, 0.055, 3), _u(0.042, 0.060, 3)
            x, y = _u(-0.18, 0.18, 2), _u(-0.15, 0.15, 2)
            m_val = _sample_disjoint_bands(rng, b_te["rigid_mass"], 2)
            k_val = _sample_disjoint_bands(rng, b_te["stiffness"], 0)
            yf = _sample_disjoint_bands(rng, b_te["rigid_yield"], 1)
            rel_m = _u(0.10, 0.25, 2)
            n_ld = round(_sample_int_band(rng, V04_NORMAL_LOAD_BANDS["test"], 0.01), 2)
            dx_mm = float(V04_SPRING_DX_MM["test"][p_idx % 2])
            mu_lo = _sample_disjoint_bands(rng, (b_te["friction"][0],), 2)
            mu_hi = _sample_disjoint_bands(rng, (b_te["friction"][1],), 2)
            wa, ma_meta = _make_block_world(g_mag, tx, ty, x, y, sx, sy, sz, m_val, mu_lo, k_val, yf, rel_m, n_ld, dx_mm, g_band)
            wb, mb_meta = _make_block_world(g_mag, tx, ty, x, y, sx, sy, sz, m_val, mu_hi, k_val, yf, rel_m, n_ld, dx_mm, g_band)
            if _pair_passes([wa, wb]):
                break
        for tag, w, meta in (("A", wa, ma_meta), ("B", wb, mb_meta)):
            records.append(_pack_v04_record(
                f"cf_fnum_{p_idx:02d}_{tag}", "counterfactual", "planetary_lift_scene", w, meta, rng, style=2,
                extra={"cf_pair_id": f"cf_fnum_{p_idx:02d}", "cf_type": "cf_friction_num", "cf_arm": tag},
            ))

    # 3. cf_friction_denom (8 distinct pairs: EXACT SAME F_break = 10*mu_L*mu_H; ONLY unseen N_load changes!)
    exact_fric_pairs = (
        (0.29, 0.57), (0.30, 0.58), (0.31, 0.59), (0.32, 0.60),
        (0.33, 0.61), (0.34, 0.62), (0.35, 0.63), (0.37, 0.59),
    )
    for p_idx, (mu_lo, mu_hi) in enumerate(exact_fric_pairs):
        n_a = round(10.0 * mu_hi, 2)  # in [5.70, 6.30] N (unseen!)
        n_b = round(10.0 * mu_lo, 2)  # in [2.90, 3.70] N (unseen!)
        assert round(mu_lo * n_a, 6) == round(mu_hi * n_b, 6)
        while True:
            g_band, g_lo, g_hi = V04_GRAVITY_BANDS["test"][p_idx % 2]
            g_mag = round(int(rng.integers(g_lo, g_hi + 1)) * 0.01, 2)
            tx, ty = _u(0.60, 0.80, 2), _u(0.55, 0.70, 2)
            sx, sy, sz = _u(0.050, 0.070, 3), _u(0.045, 0.055, 3), _u(0.042, 0.060, 3)
            x, y = _u(-0.18, 0.18, 2), _u(-0.15, 0.15, 2)
            m_val = _sample_disjoint_bands(rng, b_te["rigid_mass"], 2)
            k_val = _sample_disjoint_bands(rng, b_te["stiffness"], 0)
            yf = _sample_disjoint_bands(rng, b_te["rigid_yield"], 1)
            rel_m = _u(0.10, 0.25, 2)
            dx_mm = float(V04_SPRING_DX_MM["test"][p_idx % 2])
            wa, ma_meta = _make_block_world(g_mag, tx, ty, x, y, sx, sy, sz, m_val, mu_lo, k_val, yf, rel_m, n_a, dx_mm, g_band)
            wb, mb_meta = _make_block_world(g_mag, tx, ty, x, y, sx, sy, sz, m_val, mu_hi, k_val, yf, rel_m, n_b, dx_mm, g_band)
            if _pair_passes([wa, wb]):
                break
        for tag, w, meta in (("A", wa, ma_meta), ("B", wb, mb_meta)):
            records.append(_pack_v04_record(
                f"cf_fden_{p_idx:02d}_{tag}", "counterfactual", "planetary_lift_scene", w, meta, rng, style=2,
                extra={"cf_pair_id": f"cf_fden_{p_idx:02d}", "cf_type": "cf_friction_denom", "cf_arm": tag},
            ))

    # 4. cf_stiffness_num (8 pairs: fixed unseen dx; ONLY F_comp changes -> k jumps; mu, m, yield invariant!)
    for p_idx in range(8):
        while True:
            g_band, g_lo, g_hi = V04_GRAVITY_BANDS["test"][p_idx % 2]
            g_mag = round(int(rng.integers(g_lo, g_hi + 1)) * 0.01, 2)
            tx, ty = _u(0.60, 0.80, 2), _u(0.55, 0.70, 2)
            sx, sy, sz = _u(0.050, 0.070, 3), _u(0.045, 0.055, 3), _u(0.042, 0.060, 3)
            x, y = _u(-0.18, 0.18, 2), _u(-0.15, 0.15, 2)
            m_val = _sample_disjoint_bands(rng, b_te["rigid_mass"], 2)
            mu_val = _sample_disjoint_bands(rng, b_te["friction"], 2)
            yf = _sample_disjoint_bands(rng, b_te["rigid_yield"], 1)
            rel_m = _u(0.10, 0.25, 2)
            n_ld = round(_sample_int_band(rng, V04_NORMAL_LOAD_BANDS["test"], 0.01), 2)
            dx_mm = float(V04_SPRING_DX_MM["test"][p_idx % 2])
            k_lo = _sample_disjoint_bands(rng, (b_te["stiffness"][0],), 0)
            k_hi = _sample_disjoint_bands(rng, (b_te["stiffness"][1],), 0)
            wa, ma_meta = _make_block_world(g_mag, tx, ty, x, y, sx, sy, sz, m_val, mu_val, k_lo, yf, rel_m, n_ld, dx_mm, g_band)
            wb, mb_meta = _make_block_world(g_mag, tx, ty, x, y, sx, sy, sz, m_val, mu_val, k_hi, yf, rel_m, n_ld, dx_mm, g_band)
            if _pair_passes([wa, wb]):
                break
        for tag, w, meta in (("A", wa, ma_meta), ("B", wb, mb_meta)):
            records.append(_pack_v04_record(
                f"cf_knum_{p_idx:02d}_{tag}", "counterfactual", "planetary_lift_scene", w, meta, rng, style=2,
                extra={"cf_pair_id": f"cf_knum_{p_idx:02d}", "cf_type": "cf_stiffness_num", "cf_arm": tag},
            ))

    # 5. cf_stiffness_denom (8 distinct pairs: EXACT SAME F_comp; ONLY unseen dx changes 2.0mm -> 1.2mm!)
    exact_k_pairs = (
        (1503.0, 2505.0), (1515.0, 2525.0), (1530.0, 2550.0), (1545.0, 2575.0),
        (1560.0, 2600.0), (1575.0, 2625.0), (1590.0, 2650.0), (1614.0, 2690.0),
    )
    for p_idx, (k_lo, k_hi) in enumerate(exact_k_pairs):
        assert round(k_lo * 0.0020, 6) == round(k_hi * 0.0012, 6)
        while True:
            g_band, g_lo, g_hi = V04_GRAVITY_BANDS["test"][p_idx % 2]
            g_mag = round(int(rng.integers(g_lo, g_hi + 1)) * 0.01, 2)
            tx, ty = _u(0.60, 0.80, 2), _u(0.55, 0.70, 2)
            sx, sy, sz = _u(0.050, 0.070, 3), _u(0.045, 0.055, 3), _u(0.042, 0.060, 3)
            x, y = _u(-0.18, 0.18, 2), _u(-0.15, 0.15, 2)
            m_val = _sample_disjoint_bands(rng, b_te["rigid_mass"], 2)
            mu_val = _sample_disjoint_bands(rng, b_te["friction"], 2)
            yf = _sample_disjoint_bands(rng, b_te["rigid_yield"], 1)
            rel_m = _u(0.10, 0.25, 2)
            n_ld = round(_sample_int_band(rng, V04_NORMAL_LOAD_BANDS["test"], 0.01), 2)
            wa, ma_meta = _make_block_world(g_mag, tx, ty, x, y, sx, sy, sz, m_val, mu_val, k_lo, yf, rel_m, n_ld, 2.0, g_band)
            wb, mb_meta = _make_block_world(g_mag, tx, ty, x, y, sx, sy, sz, m_val, mu_val, k_hi, yf, rel_m, n_ld, 1.2, g_band)
            if _pair_passes([wa, wb]):
                break
        for tag, w, meta in (("A", wa, ma_meta), ("B", wb, mb_meta)):
            records.append(_pack_v04_record(
                f"cf_kden_{p_idx:02d}_{tag}", "counterfactual", "planetary_lift_scene", w, meta, rng, style=2,
                extra={"cf_pair_id": f"cf_kden_{p_idx:02d}", "cf_type": "cf_stiffness_denom", "cf_arm": tag},
            ))

    # 6. cf_wall_only (8 pairs with varied Δw ∈ {5, 6, 7, 8} mm; outer vessel & materials invariant!)
    wall_pairs = (
        (0.007, 0.013), (0.008, 0.014), (0.009, 0.015), (0.007, 0.014),
        (0.008, 0.015), (0.007, 0.015), (0.008, 0.013), (0.009, 0.014),
    )
    for p_idx, (w_lo, w_hi) in enumerate(wall_pairs):
        is_bowl = (p_idx % 2 == 1)
        arch = "hollow_bowl_table" if is_bowl else "fragile_cup_table"
        kind = "hollow_bowl" if is_bowl else "hollow_cup"
        regime = "rigid" if is_bowl else "elastoplastic"
        while True:
            g_band, g_lo, g_hi = V04_GRAVITY_BANDS["test"][p_idx % 2]
            g_mag = round(int(rng.integers(g_lo, g_hi + 1)) * 0.01, 2)
            tx, ty = _u(0.60, 0.80, 2), _u(0.55, 0.70, 2)
            r = _u(0.058, 0.074, 3) if is_bowl else _u(0.044, 0.054, 3)
            h = _u(0.042, 0.052, 3) if is_bowl else _u(0.054, 0.070, 3)
            x, y = _u(-0.16, 0.16, 2), _u(-0.14, 0.14, 2)
            m_val = _sample_disjoint_bands(rng, b_te["rigid_mass"] if is_bowl else b_te["cup_mass"], 2)
            mu = _sample_disjoint_bands(rng, b_te["friction"], 2)
            k = _sample_disjoint_bands(rng, b_te["stiffness"], 0)
            yf = _sample_disjoint_bands(rng, b_te["rigid_yield"] if is_bowl else b_te["cup_yield"], 1)
            rel_m = _u(0.10, 0.25, 2)
            n_ld = round(_sample_int_band(rng, V04_NORMAL_LOAD_BANDS["test"], 0.01), 2)
            dx_mm = float(V04_SPRING_DX_MM["test"][p_idx % 2])
            arm_worlds, arm_specs = [], []
            for tag, wall_v in (("A", w_lo), ("B", w_hi)):
                vessel = make_hollow_vessel(
                    "bowl" if is_bowl else "cup", regime, (x, y), r, h, wall_v,
                    _make_belief(m_val, mu, k, yf, rel_m=rel_m), is_bowl=is_bowl,
                )
                w = PhyselWorld(
                    field=PhysicsField(scale_ref_m=0.10, mass_ref_kg=0.50, gravity_mps2=(0.0, 0.0, -g_mag)),
                    bodies=[_table_body(tx, ty, 0.05), vessel],
                )
                meta = {
                    "archetype": arch,
                    "gravity_key": g_band,
                    "gravity_band": g_band,
                    "gravity_name": f"World(g={g_mag:.2f})",
                    "gravity_z": -g_mag,
                    "table_half_size": [tx, ty, 0.05],
                    "objects": [{
                        "kind": kind, "regime": regime, "x": x, "y": y,
                        "sx": r, "sy": r, "sz": h, "mass": m_val, "rel_m": rel_m,
                        "friction": mu, "stiffness": k, "yield_f": yf, "hollow": True, "wall": wall_v,
                        "probe_normal_n": n_ld, "probe_dx_mm": dx_mm,
                    }],
                }
                arm_worlds.append(w)
                arm_specs.append((tag, wall_v, w, meta))
            if _pair_passes(arm_worlds):
                break
        for tag, wall_v, w, meta in arm_specs:
            records.append(_pack_v04_record(
                f"cf_wall_{p_idx:02d}_{tag}", "counterfactual", arch, w, meta, rng, style=2,
                extra={"cf_pair_id": f"cf_wall_{p_idx:02d}", "cf_type": "cf_wall_only", "cf_arm": tag, "cf_wall_m": wall_v},
            ))

    return records


def build_stratified_mixed_schedule(records: list[dict], seed: int = 2026) -> list[tuple[int, str]]:
    """Build deterministic stratified SI:Easy:Hard = 1:1:2 schedule across 2 epochs (2*N presentations).

    Eliminates index%3 archetype confounding: stratifies by (archetype, gravity_band), assigns
    1:1:2 within each stratum in Epoch 1, and rotates in Epoch 2 so every world gets Hard at least once!
    """
    rng = np.random.default_rng(seed)
    strata: dict[tuple[str, str], list[int]] = {}
    for idx, r in enumerate(records):
        key = (r["archetype"], r.get("gravity_band", "default"))
        strata.setdefault(key, []).append(idx)

    ep1_modes: dict[int, str] = {}
    ep2_modes: dict[int, str] = {}
    for key in sorted(strata.keys()):
        idxs = list(strata[key])
        rng.shuffle(idxs)
        n = len(idxs)
        n_si = n // 4
        n_easy = n // 4
        # Epoch 1: first quarter SI, second quarter Easy, remaining half Hard
        # Epoch 2: first half Hard (so ALL non-Hard worlds from Ep1 get Hard in Ep2!), remaining split SI/Easy
        for k, rec_idx in enumerate(idxs):
            if k < n_si:
                ep1_modes[rec_idx] = "prompt_si"
                ep2_modes[rec_idx] = "prompt_derived_hard"
            elif k < n_si + n_easy:
                ep1_modes[rec_idx] = "prompt_derived_easy"
                ep2_modes[rec_idx] = "prompt_derived_hard"
            else:
                ep1_modes[rec_idx] = "prompt_derived_hard"
                ep2_modes[rec_idx] = "prompt_si" if (k % 2 == 0) else "prompt_derived_easy"

    ep1 = [(i, ep1_modes[i]) for i in range(len(records))]
    ep2 = [(i, ep2_modes[i]) for i in range(len(records))]
    return ep1 + ep2
