"""Deterministic canonicalization for Nuxel worlds, bodies, and superquadric poses.

Guarantees:
1. Exact geometric invariance: max |sdf(C(W)) - sdf(W)| < 1e-8 m.
2. Deterministic canonical uniqueness (up to exact continuous floating-point tie/symmetry equality)
   across body permutations, nuxel permutations, quaternion sign flips (q -> -q), chiral
   octahedral/dihedral superquadric symmetries, and axisymmetric cylinder yaw spins, and strict
   1-round idempotence under decimal codec quantization.
3. Cycle-safe support-graph topological ordering via Tarjan SCC condensation + Morton 3D key.
"""

from __future__ import annotations

import copy
import math
from itertools import permutations, product

import numpy as np

from .interactions import BondEdge, ContactEdge, JointEdge, SurfacePatchEdge
from .primitives import ComplianceMode, Nuxel, NuxelBody, quat_normalize, quat_to_rotmat, rotmat_to_quat
from .world import NuxelWorld


REGIME_ORDER = {
    "fixed": 0,
    "rigid": 1,
    "articulated": 2,
    "elastoplastic": 3,
    "granular": 4,
    "fluid": 5,
}


def _generate_chiral_octahedral_group() -> list[tuple[np.ndarray, tuple[int, int, int]]]:
    """Return all 24 right-handed signed permutation matrices P (det=+1) and axis indices."""
    group = []
    for perm in permutations((0, 1, 2)):
        for signs in product((-1.0, 1.0), repeat=3):
            P = np.zeros((3, 3), dtype=float)
            for col, (row, s) in enumerate(zip(perm, signs)):
                P[row, col] = s
            if np.linalg.det(P) > 0.5:
                group.append((P, perm))
    return group


OCTAHEDRAL_GROUP = _generate_chiral_octahedral_group()
# 8-element D4 subgroup preserving local Z axis (allows 90 deg XY swaps and 180 deg Z flips)
D4_Z_GROUP = [(P, perm) for P, perm in OCTAHEDRAL_GROUP if perm[2] == 2]
_OCT_MATS = np.stack([P for P, _ in OCTAHEDRAL_GROUP], axis=0)
_OCT_PERMS = [perm for _, perm in OCTAHEDRAL_GROUP]
_D4_MATS = np.stack([P for P, _ in D4_Z_GROUP], axis=0)
_D4_PERMS = [perm for _, perm in D4_Z_GROUP]


def canonicalize_quat(q: np.ndarray, tol: float = 1e-6) -> np.ndarray:
    """Return unique hemisphere representative of unit quaternion q."""
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if norm < 1e-15:
        raise ValueError("zero quaternion")
    inv = 1.0 / norm
    w *= inv
    x *= inv
    y *= inv
    z *= inv
    for c in (w, x, y, z):
        if abs(c) > tol:
            if c < 0.0:
                w, x, y, z = -w, -x, -y, -z
            break
    if abs(w) < 1e-12:
        w = 0.0
    if abs(x) < 1e-12:
        x = 0.0
    if abs(y) < 1e-12:
        y = 0.0
    if abs(z) < 1e-12:
        z = 0.0
    norm2 = math.sqrt(w * w + x * x + y * y + z * z)
    inv2 = 1.0 / norm2
    return np.array((w * inv2, x * inv2, y * inv2, z * inv2), dtype=float)


def _matrix_key(R: np.ndarray, decimals: int = 4) -> tuple:
    """Tolerance-rounded lexicographic key on a rotation matrix."""
    rounded = np.round(R, decimals)
    rounded = np.where(np.abs(rounded) < 10.0 ** (-decimals), 0.0, rounded)
    return tuple(float(v) for v in rounded.ravel())


def _canonicalize_axisymmetric_rot(R: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Canonicalize an axisymmetric Z-aligned frame (removing arbitrary yaw spin around local Z)."""
    z_axis = R[:, 2].copy()
    z_axis /= max(np.linalg.norm(z_axis), 1e-12)
    z_axis = np.where(np.abs(z_axis) < 1e-12, 0.0, z_axis)
    z_axis /= max(np.linalg.norm(z_axis), 1e-12)
    # Superquadric is symmetric under z -> -z: map local Z into canonical world hemisphere
    for c in z_axis:
        if abs(c) > 1e-6:
            if c < 0.0:
                z_axis = -z_axis
            break
    # Deterministic least-aligned world basis axis (tolerance guards 1-ULP ties at 0)
    abs_z = np.abs(z_axis)
    basis_idx = int(np.flatnonzero(abs_z <= abs_z.min() + 1e-9)[0])
    ref = np.zeros(3, dtype=float)
    ref[basis_idx] = 1.0
    x_axis = ref - np.dot(ref, z_axis) * z_axis
    x_axis /= max(np.linalg.norm(x_axis), 1e-12)
    y_axis = np.cross(z_axis, x_axis)
    y_axis /= max(np.linalg.norm(y_axis), 1e-12)
    R_canon = np.column_stack([x_axis, y_axis, z_axis])
    P_rel = R.T @ R_canon
    return R_canon, P_rel


def canonicalize_nuxel(nuxel: Nuxel, mode: str = "closest_identity", _copy: bool = True) -> Nuxel:
    """Canonicalize a single Nuxel's local orientation and axis ordering without changing its SDF.

    Modes:
      - 'closest_identity' (v0.4 default): size-independent closest-to-identity geodesic selection over
        OCTAHEDRAL_GROUP / D4_Z_GROUP using explicit 1e-6 trace tolerance + deterministic _matrix_key.
        Preserves upright world-aligned boxes/tables at q=[1,0,0,0] while maintaining exact O_24/D4 invariance.
      - 'size_sorted' (v0.3 legacy): sorts semi-axes sx >= sy >= sz (retained for controlled ablation).
    """
    p = nuxel.clone() if _copy else nuxel
    if p.is_deformed():
        # Barr taper/bend distinguishes local +Z and bend azimuth alpha; preserve exact frame & canonicalize q hemisphere.
        p.quat = canonicalize_quat(p.quat)
        p.pos = np.where(np.abs(p.pos) < 1e-12, 0.0, p.pos)
        return p
    R = quat_to_rotmat(p.quat)
    size = p.size.copy()
    e1, e2 = float(p.eps[0]), float(p.eps[1])

    # Exact symmetry thresholds (preserve exact SDF < 1e-9 m; never average away true anisotropy)
    is_isotropic_eps = abs(e1 - e2) < 1e-8
    is_ellipsoid = abs(e1 - 1.0) < 1e-8 and abs(e2 - 1.0) < 1e-8
    max_xy = max(float(size[0]), float(size[1]), 1e-9)
    max_all = max(float(np.max(size)), 1e-9)
    is_circular_xy = abs(e2 - 1.0) < 1e-8 and abs(size[0] - size[1]) / max_xy < 1e-9
    is_sphere_like = (
        is_ellipsoid
        and max(abs(size[0] - size[1]), abs(size[1] - size[2])) / max_all < 1e-9
    )
    # Detect spheroid (axisymmetric ellipsoid with any two equal semi-axes)
    spheroid_unique_ax = None
    if is_ellipsoid and not is_sphere_like:
        if abs(size[0] - size[1]) / max_all < 1e-9:
            spheroid_unique_ax = 2
        elif abs(size[1] - size[2]) / max_all < 1e-9:
            spheroid_unique_ax = 0
        elif abs(size[0] - size[2]) / max_all < 1e-9:
            spheroid_unique_ax = 1

    def _select_closest_identity(mats, perms):
        # Vectorized O_24 / D4 geodesic selection: exact bit-identical trace + _matrix_key tie-breaking.
        R_all = np.einsum("ij,njk->nik", R, mats)
        traces = R_all[:, 0, 0] + R_all[:, 1, 1] + R_all[:, 2, 2]
        max_tr = float(np.max(traces))
        top_idxs = np.flatnonzero(traces >= max_tr - 1e-6)
        if top_idxs.size == 1:
            idx = int(top_idxs[0])
            perm = perms[idx]
            return R_all[idx], mats[idx], np.array([size[perm[0]], size[perm[1]], size[perm[2]]], dtype=float)
        best_idx = max(top_idxs, key=lambda idx: _matrix_key(R_all[int(idx)], decimals=6))
        idx = int(best_idx)
        perm = perms[idx]
        return R_all[idx], mats[idx], np.array([size[perm[0]], size[perm[1]], size[perm[2]]], dtype=float)

    if is_sphere_like:
        # Exact sphere -> canonical identity frame without distorting radii
        R_best = np.eye(3, dtype=float)
        P_best = R.T
        size_best = size.copy()
    elif spheroid_unique_ax is not None:
        # Axisymmetric spheroid: permute unique axis to local Z via det=+1 octahedral matrix, then remove yaw spin
        P_align, perm_align = next((P, perm) for P, perm in OCTAHEDRAL_GROUP if perm[2] == spheroid_unique_ax)
        R_aligned = R @ P_align
        R_best, P_yaw = _canonicalize_axisymmetric_rot(R_aligned)
        P_best = P_align @ P_yaw
        size_best = size[list(perm_align)].copy()
    elif is_circular_xy and not is_isotropic_eps:
        # Exact cylinder / capsule symmetric around local Z
        R_best, P_best = _canonicalize_axisymmetric_rot(R)
        size_best = size.copy()
    elif is_isotropic_eps:
        if mode == "size_sorted":
            candidates = []
            for P, perm in OCTAHEDRAL_GROUP:
                s_new = size[list(perm)]
                if s_new[0] + 1e-9 >= s_new[1] and s_new[1] + 1e-9 >= s_new[2]:
                    R_new = R @ P
                    candidates.append((_matrix_key(R_new, decimals=6), R_new, P, s_new))
            candidates.sort(key=lambda item: item[0], reverse=True)
            _, R_best, P_best, size_best = candidates[0]
        else:
            R_best, P_best, size_best = _select_closest_identity(_OCT_MATS, _OCT_PERMS)
    else:
        if mode == "size_sorted":
            candidates = []
            for P, perm in D4_Z_GROUP:
                s_new = size[list(perm)]
                if s_new[0] + 1e-9 >= s_new[1]:
                    R_new = R @ P
                    candidates.append((_matrix_key(R_new, decimals=6), R_new, P, s_new))
            candidates.sort(key=lambda item: item[0], reverse=True)
            _, R_best, P_best, size_best = candidates[0]
        else:
            R_best, P_best, size_best = _select_closest_identity(_D4_MATS, _D4_PERMS)

    p.size = size_best
    p.quat = canonicalize_quat(rotmat_to_quat(R_best))
    p.pos = np.where(np.abs(p.pos) < 1e-12, 0.0, p.pos)
    # Rotate custom tuple compliance axes into the canonical local frame
    if p.compliance_modes:
        new_modes = []
        for mode_item in p.compliance_modes:
            if isinstance(mode_item.axis, tuple):
                ax = np.asarray(mode_item.axis, dtype=float) @ P_best
                ax /= max(np.linalg.norm(ax), 1e-12)
                new_modes.append(ComplianceMode(tuple(float(v) for v in ax), mode_item.gain_mpn.clone()))
            else:
                new_modes.append(mode_item.clone())
        p.compliance_modes = new_modes
    return p


def _expand_bits_10(v: int) -> int:
    v = int(v) & 0x3FF
    v = (v | (v << 16)) & 0x030000FF
    v = (v | (v << 8)) & 0x0300F00F
    v = (v | (v << 4)) & 0x030C30C3
    v = (v | (v << 2)) & 0x09249249
    return v


def morton3d(pos: np.ndarray, scale_ref: float = 0.1, bound: float = 12.0) -> int:
    """Compute a deterministic 30-bit Morton Z-order index in dimensionless coordinates."""
    inv_sr = 1.0 / max(float(scale_ref), 1e-6)
    inv_span = 1.0 / (2.0 * bound)
    u0 = (float(pos[0]) * inv_sr + bound) * inv_span
    u1 = (float(pos[1]) * inv_sr + bound) * inv_span
    u2 = (float(pos[2]) * inv_sr + bound) * inv_span
    q0 = int(math.floor((0.0 if u0 < 0.0 else (1.0 if u0 > 1.0 else u0)) * 1023.0 + 0.5))
    q1 = int(math.floor((0.0 if u1 < 0.0 else (1.0 if u1 > 1.0 else u1)) * 1023.0 + 0.5))
    q2 = int(math.floor((0.0 if u2 < 0.0 else (1.0 if u2 > 1.0 else u2)) * 1023.0 + 0.5))
    return (_expand_bits_10(q0) << 2) | (_expand_bits_10(q1) << 1) | _expand_bits_10(q2)


def canonicalize_body(
    body: NuxelBody,
    scale_ref: float = 0.1,
    rename_nuxels: bool = True,
    mode: str = "closest_identity",
    _copy: bool = True,
) -> tuple[NuxelBody, dict[str, str]]:
    """Canonicalize all nuxels within a body and sort them deterministically (coarse-to-fine)."""
    b = body.clone() if _copy else body
    canon_nuxels = [canonicalize_nuxel(p, mode=mode, _copy=False) for p in b.nuxels]

    pid_to_p = {p.pid: p for p in canon_nuxels}

    def _nuxel_base_key(p: Nuxel):
        vol = round(p.volume_estimate(), 7)
        qpos = tuple(int(np.floor((v / max(scale_ref, 1e-6)) * 200.0 + 0.5)) for v in p.pos)
        qsize = tuple(int(np.floor((v / max(scale_ref, 1e-6)) * 200.0 + 0.5)) for v in p.size)
        qeps = tuple(int(round(float(v) * 1000.0)) for v in p.eps)
        qquat = tuple(int(round(float(v) * 10000.0)) for v in p.quat)
        exact_geom = (
            tuple(round(float(v), 12) for v in p.pos),
            tuple(round(float(v), 12) for v in p.size),
            tuple(round(float(v), 12) for v in p.eps),
            tuple(round(float(v), 12) for v in p.quat),
            tuple(round(float(v), 6) for v in p.taper),
            tuple(round(float(v), 6) for v in p.bend),
        )
        mb = p.belief
        qmat = (
            round(float(mb.mass_kg.mean), 12),
            round(float(mb.mass_kg.relative_uncertainty()), 2),
            round(float(mb.mass_kg.std), 12),
            round(float(mb.friction.mean), 12),
            round(float(mb.friction.relative_uncertainty()), 2),
            round(float(mb.friction.std), 12),
            round(float(mb.stiffness_npm.mean), 12),
            round(float(mb.stiffness_npm.relative_uncertainty()), 2),
            round(float(mb.stiffness_npm.std), 12),
            round(float(mb.yield_force_n.mean), 12),
            round(float(mb.yield_force_n.std), 12),
            round(float(mb.restitution.mean), 6),
            round(float(mb.restitution.std), 6),
            1 if (p.tentative and p.sign < 0) else 0,
        )
        return (p.level, -p.sign, -vol, morton3d(p.pos, scale_ref), qpos, qsize, qeps, qquat, exact_geom, qmat)

    def _nuxel_key(p: Nuxel):
        # Resolve full structural parent lineage independent of input pid names (cycle-guarded)
        lineage = []
        seen = {p.pid}
        cur_pid = p.parent_pid
        while cur_pid is not None and cur_pid in pid_to_p and cur_pid not in seen:
            seen.add(cur_pid)
            parent_p = pid_to_p[cur_pid]
            lineage.append(_nuxel_base_key(parent_p))
            cur_pid = parent_p.parent_pid
        return (_nuxel_base_key(p), len(lineage), tuple(lineage))

    canon_nuxels.sort(key=_nuxel_key)
    pid_remap: dict[str, str] = {}
    if rename_nuxels:
        for idx, p in enumerate(canon_nuxels):
            new_pid = f"p{idx}"
            pid_remap[p.pid] = new_pid
            p.pid = new_pid
        for p in canon_nuxels:
            if p.parent_pid is not None:
                p.parent_pid = pid_remap.get(p.parent_pid, p.parent_pid)
    else:
        for p in canon_nuxels:
            pid_remap[p.pid] = p.pid
    b.nuxels = canon_nuxels
    return b, pid_remap


def _body_bounds_z(body: NuxelBody) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Conservative AABB min/max XY and Z bounds over solid nuxels (accounts for Barr taper/bend)."""
    solids = [p for p in body.nuxels if p.sign >= 0] or body.nuxels
    mins, maxs = [], []
    for p in solids:
        R = np.abs(quat_to_rotmat(p.quat))
        if p.is_deformed():
            s_eff = np.array([
                p.size[0] * (1.0 + abs(float(p.taper[0]))),
                p.size[1] * (1.0 + abs(float(p.taper[1]))),
                p.size[2],
            ], dtype=float) * (1.0 + 0.25 * min(abs(float(p.bend[0])) * float(p.size[2]), 2.0))
            ext = R @ s_eff
        else:
            ext = R @ p.size
        mins.append(p.pos - ext)
        maxs.append(p.pos + ext)
    lo = np.min(mins, axis=0)
    hi = np.max(maxs, axis=0)
    return float(lo[2]), float(hi[2]), lo[:2], hi[:2]


def _tarjan_scc(nodes: list[int], adj: dict[int, set[int]]) -> list[list[int]]:
    """Tarjan strongly connected components algorithm (returns SCCs in reverse topological order)."""
    index = 0
    indices: dict[int, int] = {}
    lowlink: dict[int, int] = {}
    stack: list[int] = []
    on_stack: set[int] = set()
    sccs: list[list[int]] = []

    def strongconnect(v: int):
        nonlocal index
        indices[v] = index
        lowlink[v] = index
        index += 1
        stack.append(v)
        on_stack.add(v)
        for w in sorted(adj.get(v, ())):
            if w not in indices:
                strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif w in on_stack:
                lowlink[v] = min(lowlink[v], indices[w])
        if lowlink[v] == indices[v]:
            comp = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                comp.append(w)
                if w == v:
                    break
            sccs.append(comp)

    for n in nodes:
        if n not in indices:
            strongconnect(n)
    return sccs


def canonicalize_world(
    world: NuxelWorld,
    rename_bodies: bool = False,
    rename_nuxels: bool = True,
    compute_diag: bool = False,
    mode: str = "closest_identity",
) -> NuxelWorld:
    """Return a strictly canonicalized deep copy of a NuxelWorld.

    Steps:
      1. Canonicalize each body's nuxels & poses (preserving SDF < 1e-8 m).
      2. Build support + container + joint dependency graph; condense cycles via Tarjan SCCs.
      3. Deterministically sort SCCs (Kahn + tie-breaking by regime, Morton 3D, volume, size, full material/uncertainty).
      4. Centrally remap all (body_id, pid) references across container_id, parent_pid, interactions.
    """
    w = world.clone()
    scale_ref = max(float(w.field.scale_ref_m), 1e-6)
    n_bodies = len(w.bodies)
    if n_bodies == 0:
        return w

    canon_bodies: list[NuxelBody] = []
    pid_maps: dict[str, dict[str, str]] = {}
    for body in w.bodies:
        cb, pmap = canonicalize_body(body, scale_ref=scale_ref, rename_nuxels=rename_nuxels, mode=mode, _copy=False)
        canon_bodies.append(cb)
        pid_maps[cb.id] = pmap

    id_to_idx = {b.id: i for i, b in enumerate(canon_bodies)}
    bounds = [_body_bounds_z(b) for b in canon_bodies]

    # Deterministic intrinsic tie-breaking key per body (covers ALL serializable fields, independent of input ID!)
    def _body_tie_key(idx: int):
        b = canon_bodies[idx]
        com = b.com_world()
        vol = round(b.net_volume_estimate(), 6)
        mass = round(b.total_mass_belief().mean, 4)
        qcom = tuple(int(np.floor((v / scale_ref) * 200.0 + 0.5)) for v in com)
        pid_rank = {p.pid: k for k, p in enumerate(b.nuxels)}
        p_sig = tuple(
            (
                p.level,
                -p.sign,
                -1 if p.parent_pid is None else pid_rank.get(p.parent_pid, -1),
                int(np.floor((p.volume_estimate() / (scale_ref**3)) * 100.0 + 0.5)),
                tuple(int(np.floor((v / scale_ref) * 200.0 + 0.5)) for v in p.pos),
                tuple(int(np.floor((v / scale_ref) * 200.0 + 0.5)) for v in p.size),
                tuple(int(round(float(v) * 1000.0)) for v in p.eps),
                tuple(int(round(float(v) * 10000.0)) for v in p.quat),
                tuple(round(float(v), 12) for v in p.pos),
                tuple(round(float(v), 12) for v in p.size),
                tuple(round(float(v), 12) for v in p.eps),
                tuple(round(float(v), 12) for v in p.quat),
                tuple(round(float(v), 6) for v in p.taper),
                tuple(round(float(v), 6) for v in p.bend),
                round(float(p.belief.mass_kg.mean), 12),
                round(float(p.belief.mass_kg.relative_uncertainty()), 2),
                round(float(p.belief.mass_kg.std), 12),
                round(float(p.belief.friction.mean), 12),
                round(float(p.belief.friction.relative_uncertainty()), 2),
                round(float(p.belief.friction.std), 12),
                round(float(p.belief.stiffness_npm.mean), 12),
                round(float(p.belief.stiffness_npm.relative_uncertainty()), 2),
                round(float(p.belief.stiffness_npm.std), 12),
                round(float(p.belief.yield_force_n.mean), 12),
                round(float(p.belief.yield_force_n.std), 12),
                round(float(p.belief.restitution.mean), 6),
                round(float(p.belief.restitution.std), 6),
                1 if (p.tentative and p.sign < 0) else 0,
            )
            for p in b.nuxels
        )
        fill_val = round(float(b.fill_ratio_belief.mean), 12) if b.fill_ratio_belief is not None else 0.0
        has_cont = 0 if b.container_id is None else 1
        sp_sig = tuple(sorted(
            (
                tuple(round(float(v), 6) for v in edge.pos),
                round(float(edge.radius_m), 6),
                round(float(edge.friction_belief.mean), 6),
                round(float(edge.friction_belief.std), 6),
            )
            for edge in w.interactions
            if isinstance(edge, SurfacePatchEdge) and edge.pair[0].split(".", 1)[0] == b.id
        ))
        return (REGIME_ORDER.get(b.regime, 9), morton3d(com, scale_ref), -vol, -mass, qcom, has_cont, fill_val, p_sig, sp_sig)

    # Directed dependency edges u -> v meaning u must precede v
    adj: dict[int, set[int]] = {i: set() for i in range(n_bodies)}
    for i, b in enumerate(canon_bodies):
        # Container precedes contained fluid
        if b.container_id is not None and b.container_id in id_to_idx:
            parent_idx = id_to_idx[b.container_id]
            if parent_idx != i:
                adj[parent_idx].add(i)

    # Joint parent precedes child
    for edge in w.interactions:
        if isinstance(edge, JointEdge):
            ba = edge.pair[0].split(".", 1)[0]
            bb = edge.pair[1].split(".", 1)[0]
            if ba in id_to_idx and bb in id_to_idx and ba != bb:
                adj[id_to_idx[ba]].add(id_to_idx[bb])

    # Vertical support: fixed or lower body A supports upper body B
    tol_z = 0.03 * scale_ref + 0.005
    for i in range(n_bodies):
        zmin_i, zmax_i, xymin_i, xymax_i = bounds[i]
        for j in range(n_bodies):
            if i == j:
                continue
            zmin_j, zmax_j, _, _ = bounds[j]
            com_j = canon_bodies[j].com_world()
            in_xy = (
                xymin_i[0] - 1e-4 <= com_j[0] <= xymax_i[0] + 1e-4
                and xymin_i[1] - 1e-4 <= com_j[1] <= xymax_i[1] + 1e-4
            )
            if in_xy and zmin_j >= zmax_i - tol_z and zmax_j > zmax_i + 1e-4:
                adj[i].add(j)

    # Fixed bodies always precede dynamic bodies unless explicitly reversed
    fixed_idxs = [i for i, b in enumerate(canon_bodies) if b.regime == "fixed"]
    dyn_idxs = [i for i, b in enumerate(canon_bodies) if b.regime != "fixed"]
    for fi in fixed_idxs:
        for di in dyn_idxs:
            adj[fi].add(di)

    # Condense cycles via Tarjan SCCs
    sccs = _tarjan_scc(list(range(n_bodies)), adj)
    # Sort members inside each SCC deterministically
    for comp in sccs:
        comp.sort(key=_body_tie_key)
    node_to_scc = {}
    for s_idx, comp in enumerate(sccs):
        for n in comp:
            node_to_scc[n] = s_idx

    scc_adj: dict[int, set[int]] = {s: set() for s in range(len(sccs))}
    indeg = {s: 0 for s in range(len(sccs))}
    for u, nbrs in adj.items():
        su = node_to_scc[u]
        for v in nbrs:
            sv = node_to_scc[v]
            if su != sv and sv not in scc_adj[su]:
                scc_adj[su].add(sv)
                indeg[sv] += 1

    scc_key = {s: _body_tie_key(comp[0]) for s, comp in enumerate(sccs)}
    ready = sorted([s for s, deg in indeg.items() if deg == 0], key=lambda s: scc_key[s])
    ordered_indices: list[int] = []
    while ready:
        cur = ready.pop(0)
        ordered_indices.extend(sccs[cur])
        for nxt in scc_adj[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                ready.append(nxt)
                ready.sort(key=lambda s: scc_key[s])

    ordered_bodies = [canon_bodies[i] for i in ordered_indices]

    # Centralized body_id & pid remapping
    body_remap: dict[str, str] = {}
    for rank, b in enumerate(ordered_bodies):
        old_id = b.id
        new_id = f"b{rank}" if rename_bodies else old_id
        body_remap[old_id] = new_id
        b.id = new_id

    for b in ordered_bodies:
        if b.container_id is not None:
            b.container_id = body_remap.get(b.container_id, b.container_id)

    body_rank = {b.id: rank for rank, b in enumerate(ordered_bodies)}

    def _remap_endpoint(ep: str) -> str:
        bid, pid = ep.split(".", 1)
        new_pid = pid_maps.get(bid, {}).get(pid, pid)
        new_bid = body_remap.get(bid, bid)
        return f"{new_bid}.{new_pid}"

    new_interactions = []
    for edge in w.interactions:
        e = copy.deepcopy(edge)
        ep_a, ep_b = _remap_endpoint(e.pair[0]), _remap_endpoint(e.pair[1])
        if isinstance(e, (ContactEdge, BondEdge)):
            ba, pa = ep_a.split(".", 1)
            bb, pb = ep_b.split(".", 1)
            if (body_rank.get(ba, 999), pa) > (body_rank.get(bb, 999), pb):
                ep_a, ep_b = ep_b, ep_a
                if isinstance(e, ContactEdge):
                    e.normal = -np.asarray(e.normal, dtype=float)
                elif isinstance(e, BondEdge):
                    e.rest_rel_pos = -np.asarray(e.rest_rel_pos, dtype=float)
        e.pair = (ep_a, ep_b)
        new_interactions.append(e)

    def _edge_sort_key(edge):
        if isinstance(edge, JointEdge):
            etype = 0
            extra = (edge.joint_type, tuple(round(float(v), 6) for v in np.asarray(edge.anchor)))
        elif isinstance(edge, BondEdge):
            etype = 1
            extra = ()
        elif isinstance(edge, SurfacePatchEdge):
            etype = 3
            extra = (tuple(round(float(v), 6) for v in np.asarray(edge.pos)), round(float(edge.radius_m), 4))
        else:
            etype = 2
            extra = ()
        ba, pa = edge.pair[0].split(".", 1)
        bb, pb = edge.pair[1].split(".", 1)
        return (etype, body_rank.get(ba, 999), pa, body_rank.get(bb, 999), pb, extra)

    new_interactions.sort(key=_edge_sort_key)
    for idx, edge in enumerate(new_interactions):
        if rename_bodies:
            edge.eid = f"e{idx}"

    w.bodies = ordered_bodies
    w.interactions = new_interactions
    if compute_diag:
        w.compute_diagnostics()
    return w
