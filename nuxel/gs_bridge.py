"""End-to-End 3D Gaussian Splatting (3DGS .ply) <-> Nuxel <-> MuJoCo Physics Bridge.

Connects photorealistic 3D Gaussian Splatting appearance directly to Nuxel's compact canonical
physical brain and MuJoCo 4.1.0 rigid/hollow-CSG simulation:
  1. Standard binary little-endian 3DGS `.ply` reader/writer (SH0..SH3, interoperable with
     Inria 3DGS, Nerfstudio, gsplat, and SuperSplat);
  2. Exact analytical real Spherical Harmonics rotation (`l = 1, 2, 3`) via fixed-direction
     orthogonal projection matching Inria 3DGS / `gsplat` basis conventions (`<1e-13` error);
  3. Direct `.ply -> NuxelWorld` physical brain extraction (`extract_nuxel_from_3dgs`) via
     floater culling + C99/OpenMP scene-level multi-part `Real2Nuxel` + analytical SDF binding
     + footprint-guided static table shadow inpainting (`inpaint_static_table_shadows`);
  4. Real-time MuJoCo 4.1.0 -> 3DGS skinning (`Bound3DGSScene.step_from_mujoco`) via C99 OpenMP
     (or NumPy fallback) CPU rigid + exact SH1/SH2/SH3 rotation (`transform_gaussians_rigid_c`);
  5. Official `gsplat` CUDA tile-based rasterizer & multi-view 3DGS trainer + pure-NumPy CPU fallback.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Any

import numpy as np

from .multipart_fast import (
    MAX_C99_CAVS,
    MAX_C99_SOLIDS,
    get_scene_native_lib,
    pack_body_solids_and_cavs_live,
)
from .primitives import NuxelBody, quat_normalize, quat_to_rotmat
from .scene_fit import SceneFitConfig, SceneFitResult, fit_cluttered_scene_to_nuxel
from .world import NuxelWorld

# Exact Inria 3DGS / gsplat real Spherical Harmonics normalization constants
SH_C0 = 0.28209479177387814
SH_C1 = 0.4886025119029199
SH_C2 = (
    1.0925484305920792,
    -1.0925484305920792,
    0.31539156525252005,
    -1.0925484305920792,
    0.5462742152960396,
)
SH_C3 = (
    -0.5900435899266435,
    2.890611442640554,
    -0.4570457994644658,
    0.3731763325901154,
    -0.4570457994644658,
    1.445305721320277,
    -0.5900435899266435,
)


def _normalize_dirs(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).reshape(-1, 3)
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)


def eval_sh_basis(dirs: np.ndarray, degree: int) -> np.ndarray:
    """Evaluate exact Inria 3DGS / `gsplat` real SH basis functions up to `degree` in {0,1,2,3}.

    Returns `(N, (degree + 1)^2)` float64 array.
    """
    d = _normalize_dirs(dirs)
    x, y, z = d[:, 0], d[:, 1], d[:, 2]
    cols = [np.full_like(x, SH_C0)]
    if degree >= 1:
        cols.extend([-SH_C1 * y, SH_C1 * z, -SH_C1 * x])
    if degree >= 2:
        xx, yy, zz = x * x, y * y, z * z
        xy, yz, xz = x * y, y * z, x * z
        cols.extend([
            SH_C2[0] * xy,
            SH_C2[1] * yz,
            SH_C2[2] * (2.0 * zz - xx - yy),
            SH_C2[3] * xz,
            SH_C2[4] * (xx - yy),
        ])
    if degree >= 3:
        xx, yy, zz = x * x, y * y, z * z
        cols.extend([
            SH_C3[0] * y * (3.0 * xx - yy),
            SH_C3[1] * x * y * z,
            SH_C3[2] * y * (4.0 * zz - xx - yy),
            SH_C3[3] * z * (2.0 * zz - 3.0 * xx - 3.0 * yy),
            SH_C3[4] * x * (4.0 * zz - xx - yy),
            SH_C3[5] * z * (xx - yy),
            SH_C3[6] * x * (xx - 3.0 * yy),
        ])
    return np.stack(cols, axis=1)


# Deterministic well-conditioned spherical probe directions for exact SH band projection (cond < 2.8)
def _build_sh_probe_cache() -> dict[int, tuple[np.ndarray, np.ndarray]]:
    cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    golden = math.pi * (3.0 - math.sqrt(5.0))
    for deg, (start, size) in [(1, (1, 3)), (2, (4, 5)), (3, (9, 7))]:
        # Sample 2*size Fibonacci directions and select size maximally well-conditioned subset via pivoted QR
        m = size * 4
        idx = np.arange(m, dtype=np.float64)
        uz = 1.0 - 2.0 * (idx + 0.5) / m
        r = np.sqrt(np.maximum(1.0 - uz * uz, 0.0))
        th = golden * idx + 0.37 * deg
        dirs_cand = np.stack([r * np.cos(th), r * np.sin(th), uz], axis=1)
        A_cand = eval_sh_basis(dirs_cand, deg)[:, start : start + size]
        # Greedy pivot selection to maximize |det(A)|
        chosen: list[int] = []
        for _ in range(size):
            best_i, best_score = 0, -1.0
            for ci in range(m):
                if ci in chosen:
                    continue
                sub = A_cand[chosen + [ci]]
                svals = np.linalg.svd(sub, compute_uv=False)
                sc = float(svals[-1])
                if sc > best_score:
                    best_score = sc
                    best_i = ci
            chosen.append(best_i)
        dirs_sel = dirs_cand[chosen]
        A_sel = A_cand[chosen]
        A_inv = np.linalg.inv(A_sel)
        cache[deg] = (dirs_sel, A_inv)
    return cache


_SH_PROBE_CACHE = _build_sh_probe_cache()


def compute_sh_rotation_matrices(
    R: np.ndarray, sh_degree: int
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Compute exact orthogonal SH rotation matrices `(M1, M2, M3)` for world rotation `R in SO(3)`.

    Guarantees `Y_l(d)^T (M_l c) == Y_l(R^T d)^T c` to `<1e-13` for all unit vectors `d in S^2`.
    """
    R = np.asarray(R, dtype=np.float64).reshape(3, 3)
    out: list[np.ndarray | None] = [None, None, None]
    for deg, (start, size) in [(1, (1, 3)), (2, (4, 5)), (3, (9, 7))]:
        if sh_degree < deg:
            continue
        dirs_sel, A_inv = _SH_PROBE_CACHE[deg]
        # d_local = R^T d_world -> row-wise: dirs_sel @ R
        dirs_rot = dirs_sel @ R
        A_rot = eval_sh_basis(dirs_rot, deg)[:, start : start + size]
        out[deg - 1] = np.ascontiguousarray(A_inv @ A_rot, dtype=np.float64)
    return out[0], out[1], out[2]


@dataclass
class GaussianSplatScene:
    """Standard 3D Gaussian Splatting scene representation (Inria / Nerfstudio / gsplat compatible)."""

    xyz: np.ndarray            # (N, 3) float32 world positions
    f_dc: np.ndarray           # (N, 3) float32 SH band-0 DC coefficients
    f_rest: np.ndarray         # (N, K, 3) float32 higher-order SH coeffs (K in {0, 3, 8, 15})
    opacity_logit: np.ndarray  # (N,) float32 logit opacity (alpha = sigmoid(opacity_logit))
    log_scale: np.ndarray      # (N, 3) float32 log Gaussian scales (scale = exp(log_scale))
    quat_wxyz: np.ndarray      # (N, 4) float32 unit quaternion (w, x, y, z)

    def __post_init__(self) -> None:
        self.xyz = np.asarray(self.xyz, dtype=np.float32)
        self.f_dc = np.asarray(self.f_dc, dtype=np.float32)
        self.f_rest = np.asarray(self.f_rest, dtype=np.float32)
        self.opacity_logit = np.asarray(self.opacity_logit, dtype=np.float32)
        self.log_scale = np.asarray(self.log_scale, dtype=np.float32)
        self.quat_wxyz = np.asarray(self.quat_wxyz, dtype=np.float32)
        if self.xyz.ndim != 2 or self.xyz.shape[1] != 3:
            raise ValueError(f"xyz must have shape (N, 3), got {self.xyz.shape}")
        n = int(self.xyz.shape[0])
        if self.f_dc.shape != (n, 3):
            raise ValueError(f"f_dc must have shape ({n}, 3), got {self.f_dc.shape}")
        if self.f_rest.ndim != 3 or self.f_rest.shape[0] != n or self.f_rest.shape[2] != 3:
            raise ValueError(f"f_rest must have shape ({n}, K, 3), got {self.f_rest.shape}")
        if int(self.f_rest.shape[1]) not in (0, 3, 8, 15):
            raise ValueError(f"f_rest band count K must be in {{0, 3, 8, 15}}, got {self.f_rest.shape[1]}")
        if self.opacity_logit.shape != (n,):
            raise ValueError(f"opacity_logit must have shape ({n},), got {self.opacity_logit.shape}")
        if self.log_scale.shape != (n, 3):
            raise ValueError(f"log_scale must have shape ({n}, 3), got {self.log_scale.shape}")
        if self.quat_wxyz.shape != (n, 4):
            raise ValueError(f"quat_wxyz must have shape ({n}, 4), got {self.quat_wxyz.shape}")
        if n > 0:
            if not np.all(np.isfinite(self.quat_wxyz)):
                raise ValueError("quat_wxyz contains non-finite (NaN/Inf) entries")
            q_norms = np.linalg.norm(self.quat_wxyz.astype(np.float64), axis=1)
            if not np.all(q_norms > 1e-8):
                raise ValueError("quat_wxyz contains degenerate zero-norm quaternion(s)")

    @property
    def n_gaussians(self) -> int:
        return int(len(self.xyz))

    @property
    def sh_degree(self) -> int:
        k = int(self.f_rest.shape[1]) if self.f_rest.ndim == 3 else 0
        if k >= 15:
            return 3
        if k >= 8:
            return 2
        if k >= 3:
            return 1
        return 0

    def copy(self) -> GaussianSplatScene:
        return GaussianSplatScene(
            xyz=self.xyz.copy(),
            f_dc=self.f_dc.copy(),
            f_rest=self.f_rest.copy(),
            opacity_logit=self.opacity_logit.copy(),
            log_scale=self.log_scale.copy(),
            quat_wxyz=self.quat_wxyz.copy(),
        )


def save_3dgs_ply(scene: GaussianSplatScene, path: str | Path) -> int:
    """Write a standard binary little-endian 3DGS `.ply` file; returns written byte count."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    n = scene.n_gaussians
    k_rest = int(scene.f_rest.shape[1]) if scene.f_rest.ndim == 3 else 0
    n_frest_scalars = k_rest * 3

    props = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"]
    props += [f"f_rest_{i}" for i in range(n_frest_scalars)]
    props += ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]

    header_lines = [
        "ply",
        "format binary_little_endian 1.0",
        f"element vertex {n}",
    ] + [f"property float {name}" for name in props] + ["end_header\n"]
    header_bytes = "\n".join(header_lines).encode("ascii")

    # Standard 3DGS stores f_rest channel-major: [R_0..R_{K-1}, G_0..G_{K-1}, B_0..B_{K-1}]
    dtype_fields = [(name, "<f4") for name in props]
    arr = np.zeros(n, dtype=np.dtype(dtype_fields))
    if n > 0:
        arr["x"] = scene.xyz[:, 0].astype(np.float32)
        arr["y"] = scene.xyz[:, 1].astype(np.float32)
        arr["z"] = scene.xyz[:, 2].astype(np.float32)
        arr["f_dc_0"] = scene.f_dc[:, 0].astype(np.float32)
        arr["f_dc_1"] = scene.f_dc[:, 1].astype(np.float32)
        arr["f_dc_2"] = scene.f_dc[:, 2].astype(np.float32)
        if k_rest > 0:
            # (N, K, 3) -> transpose (N, 3, K) -> flatten (N, 3*K)
            f_flat = np.transpose(scene.f_rest[:, :k_rest, :], (0, 2, 1)).reshape(n, n_frest_scalars)
            for idx in range(n_frest_scalars):
                arr[f"f_rest_{idx}"] = f_flat[:, idx].astype(np.float32)
        arr["opacity"] = scene.opacity_logit.astype(np.float32)
        arr["scale_0"] = scene.log_scale[:, 0].astype(np.float32)
        arr["scale_1"] = scene.log_scale[:, 1].astype(np.float32)
        arr["scale_2"] = scene.log_scale[:, 2].astype(np.float32)
        arr["rot_0"] = scene.quat_wxyz[:, 0].astype(np.float32)
        arr["rot_1"] = scene.quat_wxyz[:, 1].astype(np.float32)
        arr["rot_2"] = scene.quat_wxyz[:, 2].astype(np.float32)
        arr["rot_3"] = scene.quat_wxyz[:, 3].astype(np.float32)

    raw = header_bytes + arr.tobytes()
    p.write_bytes(raw)
    return len(raw)


def load_3dgs_ply(path: str | Path) -> GaussianSplatScene:
    """Load a standard binary little-endian 3DGS `.ply` file (SH0..SH3)."""
    raw = Path(path).read_bytes()
    marker = b"end_header\n"
    idx_end = raw.find(marker)
    if idx_end < 0:
        marker = b"end_header\r\n"
        idx_end = raw.find(marker)
    if idx_end < 0:
        raise ValueError(f"Invalid PLY file (missing end_header): {path}")

    header_txt = raw[:idx_end].decode("ascii")
    body_bytes = raw[idx_end + len(marker) :]
    header_lines = [ln.strip() for ln in header_txt.splitlines() if ln.strip()]
    if not header_lines or header_lines[0] != "ply":
        raise ValueError(f"Invalid PLY magic header in {path}")
    fmt_lines = [ln for ln in header_lines if ln.startswith("format ")]
    if not fmt_lines or fmt_lines[0] != "format binary_little_endian 1.0":
        raise ValueError(f"Unsupported PLY format (expected binary_little_endian 1.0): {fmt_lines}")

    n_verts = 0
    props: list[tuple[str, str]] = []
    in_vertex = False
    type_map = {
        "float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8",
        "uchar": "u1", "uint8": "u1", "int": "<i4", "int32": "<i4",
    }
    for line in header_lines:
        parts = line.split()
        if parts[0] == "element":
            in_vertex = (len(parts) >= 3 and parts[1] == "vertex")
            if in_vertex:
                n_verts = int(parts[2])
        elif parts[0] == "property" and in_vertex:
            if len(parts) < 3:
                raise ValueError(f"Malformed PLY property line: {line}")
            dt = type_map.get(parts[1])
            if dt is None:
                raise ValueError(f"Unsupported PLY property type: {parts[1]}")
            props.append((parts[2], dt))

    prop_names = {name for name, _ in props}
    req_props = {"x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"}
    missing = req_props - prop_names
    if missing:
        raise ValueError(f"Missing required 3DGS PLY properties: {sorted(missing)}")

    rec_dt = np.dtype(props)
    if len(body_bytes) < n_verts * rec_dt.itemsize:
        raise ValueError(f"Truncated PLY body: got {len(body_bytes)}B, expected >= {n_verts * rec_dt.itemsize}B")

    arr = np.frombuffer(body_bytes, dtype=rec_dt, count=n_verts)
    xyz = np.stack([arr["x"], arr["y"], arr["z"]], axis=1).astype(np.float32)
    f_dc = np.stack([arr["f_dc_0"], arr["f_dc_1"], arr["f_dc_2"]], axis=1).astype(np.float32)

    frest_raw = [name for name, _ in props if name.startswith("f_rest_")]
    if frest_raw:
        try:
            frest_idx = sorted(int(name.split("_")[-1]) for name in frest_raw)
        except ValueError as exc:
            raise ValueError(f"Invalid f_rest property names: {frest_raw}") from exc
        if frest_idx != list(range(len(frest_idx))) or (len(frest_idx) % 3) != 0:
            raise ValueError(f"Non-contiguous or non-RGB-multiple f_rest fields: count={len(frest_idx)}")
        k_rest = len(frest_idx) // 3
        if k_rest not in (3, 8, 15):
            raise ValueError(f"Unsupported SH rest band count K={k_rest} (expected 3, 8, or 15)")
        f_flat = np.stack([arr[f"f_rest_{i}"] for i in range(k_rest * 3)], axis=1).astype(np.float32)
        f_rest = np.transpose(f_flat.reshape(n_verts, 3, k_rest), (0, 2, 1)).copy()
    else:
        f_rest = np.zeros((n_verts, 0, 3), dtype=np.float32)

    opacity_logit = arr["opacity"].astype(np.float32).copy()
    log_scale = np.stack([arr["scale_0"], arr["scale_1"], arr["scale_2"]], axis=1).astype(np.float32)
    quat_raw = np.stack([arr["rot_0"], arr["rot_1"], arr["rot_2"], arr["rot_3"]], axis=1).astype(np.float32)
    if len(quat_raw) > 0:
        if not np.all(np.isfinite(quat_raw)):
            raise ValueError("PLY contains non-finite (NaN/Inf) quaternion values")
        q_norm = np.linalg.norm(quat_raw.astype(np.float64), axis=1, keepdims=True)
        if not np.all(q_norm[:, 0] > 1e-8):
            raise ValueError("PLY contains degenerate zero-norm quaternion(s)")
        need_norm = np.abs(q_norm[:, 0] - 1.0) > 1e-6
        quat_wxyz = quat_raw.copy()
        if np.any(need_norm):
            quat_wxyz[need_norm] = (quat_raw[need_norm] / q_norm[need_norm]).astype(np.float32)
    else:
        quat_wxyz = quat_raw.copy()
    return GaussianSplatScene(
        xyz=xyz, f_dc=f_dc, f_rest=f_rest,
        opacity_logit=opacity_logit, log_scale=log_scale, quat_wxyz=quat_wxyz,
    )


def _quat_conj(q: np.ndarray) -> np.ndarray:
    q = quat_normalize(q)
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def _quat_mul_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w = a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3]
    x = a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2]
    y = a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1]
    z = a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0]
    return quat_normalize(np.array([w, x, y, z], dtype=np.float64))


@dataclass
class Bound3DGSScene:
    """A 3DGS scene bound to dynamic `NuxelBody` objects for real-time MuJoCo physics skinning."""

    base_scene: GaussianSplatScene
    world: NuxelWorld
    dynamic_body_ids: list[str]
    body_idx: np.ndarray            # (N,) int32 in [-1, len(dynamic_body_ids)-1] (-1 = static background/table)
    xyz_local: np.ndarray           # (N, 3) float32 in owning body's initial frame (or world if -1)
    quat_local: np.ndarray          # (N, 4) float32
    sh_rest_local: np.ndarray       # (N, K, 3) float32
    init_body_pos: np.ndarray       # (B, 3) float64 reference COM/origin of each dynamic body at t=0
    init_body_quat: np.ndarray      # (B, 4) float64 reference quaternion (w,x,y,z) of each dynamic body at t=0
    bind_time_s: float
    bound_counts: dict[str, int]

    def __post_init__(self) -> None:
        n = self.base_scene.n_gaussians
        B = len(self.dynamic_body_ids)
        self.body_idx = np.asarray(self.body_idx, dtype=np.int32)
        self.xyz_local = np.asarray(self.xyz_local, dtype=np.float32)
        self.quat_local = np.asarray(self.quat_local, dtype=np.float32)
        self.sh_rest_local = np.asarray(self.sh_rest_local, dtype=np.float32)
        if self.body_idx.shape != (n,):
            raise ValueError(f"body_idx shape {self.body_idx.shape} != ({n},)")
        if self.xyz_local.shape != (n, 3) or self.quat_local.shape != (n, 4):
            raise ValueError("xyz_local / quat_local shapes mismatch base_scene")
        if self.sh_rest_local.shape != self.base_scene.f_rest.shape:
            raise ValueError("sh_rest_local shape mismatch base_scene.f_rest")
        if self.init_body_pos.shape != (B, 3) or self.init_body_quat.shape != (B, 4):
            raise ValueError("init_body_pos / init_body_quat shapes mismatch dynamic_body_ids")

    def update_from_body_poses(
        self,
        body_pos: np.ndarray,
        body_quat: np.ndarray,
    ) -> GaussianSplatScene:
        """Transform all bound Gaussians (xyz + quaternion + SH1/SH2/SH3) given live world poses `(B, 3), (B, 4)`."""
        B = len(self.dynamic_body_ids)
        pos_cur = np.asarray(body_pos, dtype=np.float64).reshape(B, 3)
        quat_cur = np.asarray(body_quat, dtype=np.float64).reshape(B, 4)

        # Compute exact delta rigid transform from t=0 body frame -> t body frame
        # For a Gaussian originally at world x_0: x_local = x_0 - p_0 (stored with init_quat = I)
        # Or in general: x_world(t) = p_t + R_rel @ (x_0 - p_0) where R_rel = R_t @ R_0^T
        rel_pos = np.zeros((B, 3), dtype=np.float64)
        rel_quat = np.zeros((B, 4), dtype=np.float64)
        rel_R = np.zeros((B, 9), dtype=np.float64)
        sh_deg = self.base_scene.sh_degree
        sh1_M = np.zeros((B, 9), dtype=np.float64) if sh_deg >= 1 else None
        sh2_M = np.zeros((B, 25), dtype=np.float64) if sh_deg >= 2 else None
        sh3_M = np.zeros((B, 49), dtype=np.float64) if sh_deg >= 3 else None

        for b in range(B):
            q0 = quat_normalize(self.init_body_quat[b])
            qt = quat_normalize(quat_cur[b])
            q_rel = _quat_mul_np(qt, _quat_conj(q0))
            R_rel = quat_to_rotmat(q_rel)
            rel_pos[b] = pos_cur[b]
            rel_quat[b] = q_rel
            rel_R[b] = R_rel.reshape(9)
            if sh_deg >= 1:
                m1, m2, m3 = compute_sh_rotation_matrices(R_rel, sh_deg)
                if sh1_M is not None and m1 is not None:
                    sh1_M[b] = m1.reshape(9)
                if sh2_M is not None and m2 is not None:
                    sh2_M[b] = m2.reshape(25)
                if sh3_M is not None and m3 is not None:
                    sh3_M[b] = m3.reshape(49)

        n = self.base_scene.n_gaussians
        k_rest = int(self.sh_rest_local.shape[1]) if self.sh_rest_local.ndim == 3 else 0
        xyz_w = np.empty((n, 3), dtype=np.float32)
        quat_w = np.empty((n, 4), dtype=np.float32)
        sh_w = np.empty((n, k_rest, 3), dtype=np.float32) if k_rest > 0 else np.zeros((n, 0, 3), dtype=np.float32)

        lib = get_scene_native_lib()
        if lib is not None and B > 0:
            c_dp = ctypes.POINTER(ctypes.c_double)
            c_fp = ctypes.POINTER(ctypes.c_float)
            c_ip = ctypes.POINTER(ctypes.c_int)
            b_idx_c = np.ascontiguousarray(self.body_idx, dtype=np.int32)
            xyz_l_c = np.ascontiguousarray(self.xyz_local, dtype=np.float32)
            quat_l_c = np.ascontiguousarray(self.quat_local, dtype=np.float32)
            sh_l_c = np.ascontiguousarray(self.sh_rest_local, dtype=np.float32)
            rc = lib.transform_gaussians_rigid_c(
                int(n),
                b_idx_c.ctypes.data_as(c_ip),
                xyz_l_c.ctypes.data_as(c_fp),
                quat_l_c.ctypes.data_as(c_fp),
                sh_l_c.ctypes.data_as(c_fp) if k_rest > 0 else c_fp(),
                int(k_rest),
                int(B),
                rel_pos.ctypes.data_as(c_dp),
                rel_quat.ctypes.data_as(c_dp),
                rel_R.ctypes.data_as(c_dp),
                sh1_M.ctypes.data_as(c_dp) if sh1_M is not None else c_dp(),
                sh2_M.ctypes.data_as(c_dp) if sh2_M is not None else c_dp(),
                sh3_M.ctypes.data_as(c_dp) if sh3_M is not None else c_dp(),
                xyz_w.ctypes.data_as(c_fp),
                quat_w.ctypes.data_as(c_fp),
                sh_w.ctypes.data_as(c_fp) if k_rest > 0 else c_fp(),
            )
            if rc == 0:
                return GaussianSplatScene(
                    xyz=xyz_w,
                    f_dc=self.base_scene.f_dc,
                    f_rest=sh_w,
                    opacity_logit=self.base_scene.opacity_logit,
                    log_scale=self.base_scene.log_scale,
                    quat_wxyz=quat_w,
                )

        # Pure-NumPy fallback
        xyz_w[:] = self.xyz_local
        quat_w[:] = self.quat_local
        if k_rest > 0:
            sh_w[:] = self.sh_rest_local
        for b in range(B):
            mask = self.body_idx == b
            if not np.any(mask):
                continue
            R = rel_R[b].reshape(3, 3)
            xyz_w[mask] = (self.xyz_local[mask].astype(np.float64) @ R.T + rel_pos[b][None, :]).astype(np.float32)
            qb = rel_quat[b]
            ql = self.quat_local[mask].astype(np.float64)
            w = qb[0] * ql[:, 0] - qb[1] * ql[:, 1] - qb[2] * ql[:, 2] - qb[3] * ql[:, 3]
            x = qb[0] * ql[:, 1] + qb[1] * ql[:, 0] + qb[2] * ql[:, 3] - qb[3] * ql[:, 2]
            y = qb[0] * ql[:, 2] - qb[1] * ql[:, 3] + qb[2] * ql[:, 0] + qb[3] * ql[:, 1]
            z = qb[0] * ql[:, 3] + qb[1] * ql[:, 2] - qb[2] * ql[:, 1] + qb[3] * ql[:, 0]
            q_out = np.stack([w, x, y, z], axis=1)
            q_out /= np.maximum(np.linalg.norm(q_out, axis=1, keepdims=True), 1e-12)
            quat_w[mask] = q_out.astype(np.float32)
            if k_rest >= 3 and sh1_M is not None:
                M1 = sh1_M[b].reshape(3, 3)
                sh_w[mask, 0:3, :] = np.einsum("ij,njc->nic", M1, self.sh_rest_local[mask, 0:3, :]).astype(np.float32)
            if k_rest >= 8 and sh2_M is not None:
                M2 = sh2_M[b].reshape(5, 5)
                sh_w[mask, 3:8, :] = np.einsum("ij,njc->nic", M2, self.sh_rest_local[mask, 3:8, :]).astype(np.float32)
            if k_rest >= 15 and sh3_M is not None:
                M3 = sh3_M[b].reshape(7, 7)
                sh_w[mask, 8:15, :] = np.einsum("ij,njc->nic", M3, self.sh_rest_local[mask, 8:15, :]).astype(np.float32)
        return GaussianSplatScene(
            xyz=xyz_w,
            f_dc=self.base_scene.f_dc,
            f_rest=sh_w,
            opacity_logit=self.base_scene.opacity_logit,
            log_scale=self.base_scene.log_scale,
            quat_wxyz=quat_w,
        )

    def sync_initial_poses_from_mujoco(
        self,
        mj_model,
        mj_data,
        body_name_map: dict[str, str] | None = None,
        *,
        strict: bool = False,
    ) -> list[str]:
        """Re-anchor reference body frames `(init_body_pos, init_body_quat)` and `xyz_local` from `mj_data` at t=0.

        Guarantees float32-precision identity (`<1e-6 m` xyz / `<1e-6` quat) on frame 0 for any MuJoCo model.
        Returns the list of missing body IDs (raises `KeyError` if `strict=True` and any body is missing).
        """
        import mujoco

        mujoco.mj_forward(mj_model, mj_data)
        g_xyz_d = self.base_scene.xyz.astype(np.float64)
        missing: list[str] = []
        for i, bid in enumerate(self.dynamic_body_ids):
            mj_name = body_name_map.get(bid, bid) if body_name_map else bid
            mid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, mj_name)
            if mid < 0:
                missing.append(bid)
                continue
            self.init_body_pos[i] = np.asarray(mj_data.xpos[mid], dtype=np.float64).copy()
            self.init_body_quat[i] = quat_normalize(np.asarray(mj_data.xquat[mid], dtype=np.float64))
            mask = self.body_idx == i
            if np.any(mask):
                self.xyz_local[mask] = (g_xyz_d[mask] - self.init_body_pos[i][None, :]).astype(np.float32)
        if strict and missing:
            raise KeyError(f"Dynamic bodies missing from MuJoCo model: {missing}")
        return missing

    def step_from_mujoco(self, mj_model, mj_data, body_name_map: dict[str, str] | None = None) -> GaussianSplatScene:
        """Read live MuJoCo `xpos` / `xquat` for every bound dynamic body and skin all Gaussians."""
        import mujoco

        B = len(self.dynamic_body_ids)
        pos_cur = np.zeros((B, 3), dtype=np.float64)
        quat_cur = np.zeros((B, 4), dtype=np.float64)
        for i, bid in enumerate(self.dynamic_body_ids):
            mj_name = body_name_map.get(bid, bid) if body_name_map else bid
            mid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, mj_name)
            if mid < 0:
                pos_cur[i] = self.init_body_pos[i]
                quat_cur[i] = self.init_body_quat[i]
            else:
                pos_cur[i] = mj_data.xpos[mid]
                quat_cur[i] = mj_data.xquat[mid]
        return self.update_from_body_poses(pos_cur, quat_cur)


def bind_3dgs_to_nuxel(
    gs_scene: GaussianSplatScene,
    world: NuxelWorld,
    *,
    table_z: float | None = 0.0,
    table_guard_m: float = 0.004,
    max_bind_dist_m: float = 0.035,
    init_body_poses: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
) -> Bound3DGSScene:
    """Bind every 3D Gaussian in `gs_scene` to its owning dynamic `NuxelBody` via C99 analytical SDFs.

    Static background/tabletop Gaussians (`z <= table_z + table_guard_m` or outside `max_bind_dist_m`)
    receive `body_idx = -1` and stay pinned cleanly while dynamic objects move, collide, and topple!
    """
    t0 = time.perf_counter()
    if not math.isfinite(float(max_bind_dist_m)):
        raise ValueError(f"max_bind_dist_m must be finite, got {max_bind_dist_m}")
    if table_z is not None and (not math.isfinite(float(table_z)) or not math.isfinite(float(table_guard_m))):
        raise ValueError("table_z and table_guard_m must be finite")
    dyn_bodies = [b for b in world.bodies if b.regime != "fixed"]
    B = len(dyn_bodies)
    n = gs_scene.n_gaussians
    if B == 0 or n == 0:
        return Bound3DGSScene(
            base_scene=gs_scene,
            world=world,
            dynamic_body_ids=[b.id for b in dyn_bodies],
            body_idx=np.full(n, -1, dtype=np.int32),
            xyz_local=gs_scene.xyz.copy(),
            quat_local=gs_scene.quat_wxyz.copy(),
            sh_rest_local=gs_scene.f_rest.copy(),
            init_body_pos=np.zeros((B, 3), dtype=np.float64),
            init_body_quat=np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (B, 1)),
            bind_time_s=time.perf_counter() - t0,
            bound_counts={},
        )

    # Check if any dynamic body requires exact v2.5 fallback (bend, shell, or >C99 stack capacity)
    need_v25_fallback = any(
        any(float(np.max(np.abs(p.bend))) > 1e-9 or float(p.shell) > 0.0 for p in b.nuxels)
        for b in dyn_bodies
    )

    s_offs, s_cnts, s_bufs = [], [], []
    c_offs, c_cnts, c_bufs, cp_bufs = [], [], [], []
    ks, hms = [], []
    so, co = 0, 0
    if not need_v25_fallback:
        for b in dyn_bodies:
            sb, cb, cp, hm = pack_body_solids_and_cavs_live(b)
            if len(sb) > MAX_C99_SOLIDS or len(cb) > MAX_C99_CAVS:
                need_v25_fallback = True
                break
            s_offs.append(so)
            s_cnts.append(len(sb))
            if len(sb) > 0:
                s_bufs.append(sb)
            so += len(sb)
            c_offs.append(co)
            c_cnts.append(len(cb))
            if len(cb) > 0:
                c_bufs.append(cb)
                cp_bufs.append(cp)
            co += len(cb)
            ks.append(float(b.smooth_min_k))
            hms.append(int(hm))

    g_xyz_d = np.ascontiguousarray(gs_scene.xyz, dtype=np.float64)
    body_idx = np.full(n, -1, dtype=np.int32)
    lib = get_scene_native_lib()
    used_c99 = False
    if (not need_v25_fallback) and lib is not None and s_bufs:
        all_s = np.ascontiguousarray(np.concatenate(s_bufs, axis=0), dtype=np.float64)
        all_c = np.ascontiguousarray(np.concatenate(c_bufs, axis=0), dtype=np.float64) if c_bufs else np.zeros((1, 19), dtype=np.float64)
        all_cp = np.ascontiguousarray(np.concatenate(cp_bufs, axis=0), dtype=np.int32) if cp_bufs else np.zeros((1,), dtype=np.int32)
        c_dp = ctypes.POINTER(ctypes.c_double)
        c_ip = ctypes.POINTER(ctypes.c_int)
        rc = lib.bind_gaussians_to_world_c(
            g_xyz_d.ctypes.data_as(c_dp),
            int(n),
            int(B),
            int(so),
            np.ascontiguousarray(s_offs, dtype=np.int32).ctypes.data_as(c_ip),
            np.ascontiguousarray(s_cnts, dtype=np.int32).ctypes.data_as(c_ip),
            all_s.ctypes.data_as(c_dp),
            int(co),
            np.ascontiguousarray(c_offs, dtype=np.int32).ctypes.data_as(c_ip),
            np.ascontiguousarray(c_cnts, dtype=np.int32).ctypes.data_as(c_ip),
            all_c.ctypes.data_as(c_dp) if co > 0 else c_dp(),
            all_cp.ctypes.data_as(c_ip) if co > 0 else c_ip(),
            np.ascontiguousarray(ks, dtype=np.float64).ctypes.data_as(c_dp),
            np.ascontiguousarray(hms, dtype=np.int32).ctypes.data_as(c_ip),
            float(max_bind_dist_m),
            body_idx.ctypes.data_as(c_ip),
            c_dp(),
        )
        used_c99 = (rc == 0)

    if not used_c99:
        from .multipart_fit import eval_body_sdf_v25
        best_key = np.full(n, 1e30, dtype=np.float64)
        best_inside = np.zeros(n, dtype=bool)
        body_idx.fill(-1)
        for bi, b in enumerate(dyn_bodies):
            d = eval_body_sdf_v25(b, g_xyz_d)
            elig = np.ones(n, dtype=bool) if max_bind_dist_m <= 0.0 else (d <= float(max_bind_dist_m))
            inside = d <= 0.0
            key = np.abs(d)
            better = elig & (
                (body_idx < 0)
                | (inside & (~best_inside))
                | ((inside == best_inside) & (key < best_key))
            )
            body_idx[better] = bi
            best_inside[better] = inside[better]
            best_key[better] = key[better]

    # Keep tabletop & floor surface Gaussians pinned as static background (`body_idx = -1`)
    if table_z is not None:
        body_idx[g_xyz_d[:, 2] <= float(table_z) + float(table_guard_m)] = -1

    # Store each bound Gaussian's position relative to its body's exact MuJoCo t=0 reference pose
    from .bridges.mujoco_bridge import _body_frame_quat, _net_com_world

    init_pos = np.zeros((B, 3), dtype=np.float64)
    init_quat = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64), (B, 1))
    xyz_local = gs_scene.xyz.copy()
    bound_counts: dict[str, int] = {}
    for bi, b in enumerate(dyn_bodies):
        if init_body_poses and b.id in init_body_poses:
            p0, q0 = init_body_poses[b.id]
            init_pos[bi] = np.asarray(p0, dtype=np.float64)
            init_quat[bi] = quat_normalize(np.asarray(q0, dtype=np.float64))
        else:
            init_pos[bi] = np.asarray(_net_com_world(b), dtype=np.float64)
            init_quat[bi] = quat_normalize(np.asarray(_body_frame_quat(b), dtype=np.float64))
        mask = body_idx == bi
        cnt = int(np.sum(mask))
        bound_counts[b.id] = cnt
        if cnt > 0:
            # Local offset relative to init_pos in world-aligned t=0 frame (delta transform applies R_rel = R_t @ R_0^T)
            xyz_local[mask] = (g_xyz_d[mask] - init_pos[bi][None, :]).astype(np.float32)

    return Bound3DGSScene(
        base_scene=gs_scene,
        world=world,
        dynamic_body_ids=[b.id for b in dyn_bodies],
        body_idx=body_idx,
        xyz_local=xyz_local,
        quat_local=gs_scene.quat_wxyz.copy(),
        sh_rest_local=gs_scene.f_rest.copy(),
        init_body_pos=init_pos,
        init_body_quat=init_quat,
        bind_time_s=time.perf_counter() - t0,
        bound_counts=bound_counts,
    )


def inpaint_static_table_shadows(
    bound: Bound3DGSScene,
    *,
    table_z: float = 0.0,
    shadow_margin_m: float = 0.038,
    k_neighbors: int = 12,
) -> int:
    """Remove baked static contact shadows / AO under dynamic Nuxel body footprints (zero retraining!).

    Uses Nuxel's exact C99 multi-part SDFs to identify static tabletop Gaussians (`body_idx == -1`)
    sitting underneath or adjacent to dynamic objects at `t=0`, and inpaints their SH color cleanly
    via inverse-distance-weighted kNN interpolation from surrounding unshadowed tabletop Gaussians.
    Returns the number of inpainted static tabletop Gaussians.
    """
    from scipy.spatial import cKDTree
    from .multipart_fast import eval_body_sdf_c99

    dyn_bodies = [b for b in bound.world.bodies if b.regime != "fixed"]
    if not dyn_bodies or bound.base_scene.n_gaussians == 0:
        return 0

    xyz = bound.base_scene.xyz.astype(np.float64)
    # Only consider static tabletop-plane Gaussians near z = table_z
    tab_mask = (bound.body_idx == -1) & (xyz[:, 2] >= table_z - 0.010) & (xyz[:, 2] <= table_z + 0.012)
    tab_idx = np.flatnonzero(tab_mask)
    if len(tab_idx) < k_neighbors * 2:
        return 0

    # Evaluate minimum analytical C99 SDF from tabletop XY footprints (lifted 12 mm into object contact zone)
    probes = xyz[tab_idx].copy()
    probes[:, 2] = table_z + 0.012
    min_sdf = np.full(len(tab_idx), 1e9, dtype=np.float64)
    for b in dyn_bodies:
        # Ignore high floating bodies (e.g. poised marble > 8 cm above table)
        solids = [p for p in b.nuxels if p.sign > 0]
        if solids and min(float(p.pos[2] - p.size[2]) for p in solids) > table_z + 0.06:
            continue
        d = eval_body_sdf_c99(b, probes)
        min_sdf = np.minimum(min_sdf, d)

    shadow_local = min_sdf < float(shadow_margin_m)
    alpha_tab = 1.0 / (1.0 + np.exp(-np.clip(bound.base_scene.opacity_logit[tab_idx].astype(np.float64), -30.0, 30.0)))
    clean_local = (min_sdf >= float(shadow_margin_m) + 0.014) & (alpha_tab >= 0.45) & (xyz[tab_idx, 2] <= table_z + 0.005)
    n_shadow = int(np.sum(shadow_local))
    n_clean = int(np.sum(clean_local))
    if n_shadow == 0 or n_clean < k_neighbors:
        return 0

    sh_idx = tab_idx[shadow_local]
    cl_idx = tab_idx[clean_local]

    k_eff = max(1, min(int(k_neighbors), n_clean))
    tree = cKDTree(xyz[cl_idx, :2])
    dists, nn = tree.query(xyz[sh_idx, :2], k=k_eff)
    dists = np.asarray(dists, dtype=np.float64).reshape(n_shadow, k_eff)
    nn = np.asarray(nn, dtype=np.intp).reshape(n_shadow, k_eff)
    w = 1.0 / np.maximum(dists, 1e-4)
    w /= np.sum(w, axis=1, keepdims=True)

    f_dc_new = bound.base_scene.f_dc.copy()
    f_dc_cl = bound.base_scene.f_dc[cl_idx]
    f_dc_interp = np.einsum("ij,ijk->ik", w, f_dc_cl[nn]).astype(np.float32)
    f_dc_new[sh_idx] = f_dc_interp
    bound.base_scene.f_dc = f_dc_new

    # Zero directional SH rest on inpainted shadow zone so dark directional shadow lobes disappear cleanly
    if bound.sh_rest_local.ndim == 3 and bound.sh_rest_local.shape[1] > 0:
        bound.sh_rest_local[sh_idx] = 0.0
        bound.base_scene.f_rest[sh_idx] = 0.0

    # Clamp any tiny stray bottom-edge object splats left in static table above table_z + 2 mm cleanly down to table
    high_spill = sh_idx[xyz[sh_idx, 2] > table_z + 0.002]
    if len(high_spill) > 0:
        bound.xyz_local[high_spill, 2] = np.float32(table_z - 0.0005)
        bound.base_scene.xyz[high_spill, 2] = np.float32(table_z - 0.0005)

    return n_shadow


def extract_nuxel_from_3dgs(
    gs_scene: GaussianSplatScene,
    *,
    min_opacity: float = 0.25,
    max_scale_m: float = 0.06,
    camera_origins: np.ndarray | None = None,
    instance_ids: np.ndarray | None = None,
    scene_config: SceneFitConfig | None = None,
    max_bind_dist_m: float = 0.035,
    table_guard_m: float = 0.004,
) -> tuple[SceneFitResult, Bound3DGSScene]:
    """Direct 3DGS `.ply` -> Canonical Multi-Part `NuxelWorld` extraction + Gaussian SDF binding.

    Culls low-opacity / oversized Gaussian floaters, extracts the compact multi-part Nuxel physical
    brain directly from Gaussian centers (zero GT mesh access), and binds all Gaussians to bodies.
    """
    alpha = 1.0 / (1.0 + np.exp(-np.clip(gs_scene.opacity_logit.astype(np.float64), -30.0, 30.0)))
    max_sc = np.exp(np.clip(gs_scene.log_scale.astype(np.float64), -12.0, 4.0)).max(axis=1)
    valid = (alpha >= float(min_opacity)) & (max_sc <= float(max_scale_m)) & np.all(np.isfinite(gs_scene.xyz), axis=1)
    pts_valid = gs_scene.xyz[valid].astype(np.float64)
    cams_valid = None if camera_origins is None else np.asarray(camera_origins, dtype=np.float64)[valid]
    ids_valid = None if instance_ids is None else np.asarray(instance_ids)[valid]

    # Cap dense Gaussian scenes cleanly to ~12k deterministic stratified centers for sub-second fitting
    if len(pts_valid) > 12000:
        rng = np.random.default_rng((scene_config.seed if scene_config else 0) + 13)
        sel = rng.choice(len(pts_valid), size=12000, replace=False)
        pts_fit = pts_valid[sel]
        cams_fit = None if cams_valid is None else cams_valid[sel]
        ids_fit = None if ids_valid is None else ids_valid[sel]
    else:
        pts_fit, cams_fit, ids_fit = pts_valid, cams_valid, ids_valid

    fit_res = fit_cluttered_scene_to_nuxel(
        pts_fit,
        camera_origins=cams_fit,
        instance_ids=ids_fit,
        config=scene_config,
    )
    bound = bind_3dgs_to_nuxel(
        gs_scene,
        fit_res.world,
        table_z=fit_res.table_plane.table_z,
        table_guard_m=table_guard_m,
        max_bind_dist_m=max_bind_dist_m,
    )
    return fit_res, bound


def look_at_viewmat(
    cam_pos: np.ndarray,
    target: np.ndarray,
    up: np.ndarray = np.array([0.0, 0.0, 1.0]),
) -> np.ndarray:
    """Build standard OpenCV (`+X right, +Y down, +Z forward`) 4x4 world-to-camera matrix."""
    eye = np.asarray(cam_pos, dtype=np.float64).reshape(3)
    tgt = np.asarray(target, dtype=np.float64).reshape(3)
    up_v = np.asarray(up, dtype=np.float64).reshape(3)
    z_ax = tgt - eye
    z_ax /= max(float(np.linalg.norm(z_ax)), 1e-12)
    x_ax = np.cross(z_ax, up_v)
    if float(np.linalg.norm(x_ax)) < 1e-8:
        x_ax = np.cross(z_ax, np.array([0.0, 1.0, 0.0]))
    x_ax /= max(float(np.linalg.norm(x_ax)), 1e-12)
    y_ax = np.cross(z_ax, x_ax)
    R = np.stack([x_ax, y_ax, z_ax], axis=0)
    t = -R @ eye
    V = np.eye(4, dtype=np.float64)
    V[:3, :3] = R
    V[:3, 3] = t
    return V


def intrinsics_from_fov(width: int, height: int, fov_y_deg: float = 45.0) -> np.ndarray:
    fy = 0.5 * float(height) / math.tan(0.5 * math.radians(fov_y_deg))
    fx = fy
    return np.array([[fx, 0.0, width * 0.5], [0.0, fy, height * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)


def render_3dgs_gsplat(
    scene: GaussianSplatScene,
    viewmat: np.ndarray,
    K: np.ndarray,
    width: int,
    height: int,
    *,
    bg_color: tuple[float, float, float] = (0.06, 0.08, 0.12),
    device: str = "cuda",
) -> np.ndarray:
    """Render `(H, W, 3)` uint8 RGB image via official `gsplat` CUDA tile-based 3DGS rasterizer."""
    import torch
    import gsplat

    dev = torch.device(device)
    means = torch.as_tensor(scene.xyz, dtype=torch.float32, device=dev)
    quats = torch.as_tensor(scene.quat_wxyz, dtype=torch.float32, device=dev)
    scales = torch.exp(torch.as_tensor(scene.log_scale, dtype=torch.float32, device=dev))
    opacities = torch.sigmoid(torch.as_tensor(scene.opacity_logit, dtype=torch.float32, device=dev))

    sh_deg = scene.sh_degree
    f_dc_t = torch.as_tensor(scene.f_dc, dtype=torch.float32, device=dev).unsqueeze(1)  # (N, 1, 3)
    if sh_deg > 0 and scene.f_rest.shape[1] > 0:
        f_rest_t = torch.as_tensor(scene.f_rest, dtype=torch.float32, device=dev)        # (N, K, 3)
        colors = torch.cat([f_dc_t, f_rest_t], dim=1)                                     # (N, 1+K, 3)
    else:
        colors = f_dc_t

    V_t = torch.as_tensor(viewmat, dtype=torch.float32, device=dev).unsqueeze(0)
    K_t = torch.as_tensor(K, dtype=torch.float32, device=dev).unsqueeze(0)
    bg_t = torch.tensor([list(bg_color)], dtype=torch.float32, device=dev)

    with torch.no_grad():
        renders, _, _ = gsplat.rasterization(
            means=means,
            quats=quats,
            scales=scales,
            opacities=opacities,
            colors=colors,
            viewmats=V_t,
            Ks=K_t,
            width=int(width),
            height=int(height),
            sh_degree=sh_deg,
            backgrounds=bg_t,
            packed=False,
        )
    img = torch.clamp(renders[0], 0.0, 1.0).mul(255.0).byte().cpu().numpy()
    return img


def render_3dgs_cpu_preview(
    scene: GaussianSplatScene,
    viewmat: np.ndarray,
    K: np.ndarray,
    width: int,
    height: int,
    *,
    bg_color: tuple[float, float, float] = (0.06, 0.08, 0.12),
) -> np.ndarray:
    """Zero-CUDA pure-NumPy painter-sorted splat preview renderer (CPU fallback for tests/macOS)."""
    img = np.zeros((height, width, 3), dtype=np.float32)
    img[:, :] = np.asarray(bg_color, dtype=np.float32)
    if scene.n_gaussians == 0:
        return (np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8)
    R = viewmat[:3, :3]
    t = viewmat[:3, 3]
    p_cam = scene.xyz.astype(np.float64) @ R.T + t[None, :]
    in_front = p_cam[:, 2] > 0.05
    if not np.any(in_front):
        return (np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8)
    pc = p_cam[in_front]
    u = (K[0, 0] * pc[:, 0] / pc[:, 2] + K[0, 2]).astype(np.int32)
    v = (K[1, 1] * pc[:, 1] / pc[:, 2] + K[1, 2]).astype(np.int32)
    rgb = np.clip(0.5 + SH_C0 * scene.f_dc[in_front].astype(np.float32), 0.0, 1.0)
    alpha = (1.0 / (1.0 + np.exp(-np.clip(scene.opacity_logit[in_front], -20.0, 20.0)))).astype(np.float32)
    valid = (u >= 0) & (u < width) & (v >= 0) & (v < height) & (alpha > 0.05)
    u, v, z, rgb, alpha = u[valid], v[valid], pc[valid, 2], rgb[valid], alpha[valid]
    order = np.argsort(z)[::-1]  # back-to-front
    for idx in order:
        px, py = int(u[idx]), int(v[idx])
        a = float(alpha[idx])
        img[py, px] = a * rgb[idx] + (1.0 - a) * img[py, px]
    return (np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8)


def train_3dgs_from_multiview(
    images_rgb: np.ndarray,
    viewmats: np.ndarray,
    Ks: np.ndarray,
    init_xyz: np.ndarray,
    init_rgb: np.ndarray,
    *,
    sh_degree: int = 3,
    n_steps: int = 3000,
    bg_color: tuple[float, float, float] = (0.06, 0.08, 0.12),
    device: str = "cuda",
    seed: int = 2026,
    max_gaussians: int = 120000,
    verbose: bool = True,
) -> tuple[GaussianSplatScene, dict[str, float]]:
    """Train a genuine 3D Gaussian Splatting scene using official `gsplat` on CUDA (L1 + SSIM + densification)."""
    import torch
    import torch.nn.functional as F
    import gsplat

    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device)

    n_views, H, W, _ = images_rgb.shape
    gt_imgs = torch.as_tensor(images_rgb, dtype=torch.float32, device=dev) / 255.0
    V_all = torch.as_tensor(viewmats, dtype=torch.float32, device=dev)
    K_all = torch.as_tensor(Ks, dtype=torch.float32, device=dev)
    bg_t = torch.tensor([list(bg_color)], dtype=torch.float32, device=dev)

    # Hold out every 8th view for honest test PSNR reporting
    test_idx = [i for i in range(n_views) if i % 8 == 7]
    train_idx = [i for i in range(n_views) if i % 8 != 7]
    if not test_idx:
        test_idx = [n_views - 1]
        train_idx = list(range(n_views - 1))

    # Initialize Gaussians from input point cloud with tight kNN initial scales
    from scipy.spatial import cKDTree
    pts0 = np.asarray(init_xyz, dtype=np.float32).reshape(-1, 3)
    rgb0 = np.clip(np.asarray(init_rgb, dtype=np.float32).reshape(-1, 3), 0.0, 1.0)
    dists, _ = cKDTree(pts0).query(pts0, k=min(4, len(pts0)))
    nn_dist = np.clip(np.mean(dists[:, 1:], axis=1) * 0.85, 0.0012, 0.012).astype(np.float32)

    k_rest = (sh_degree + 1) ** 2 - 1
    means = torch.nn.Parameter(torch.tensor(pts0, dtype=torch.float32, device=dev))
    log_scales = torch.nn.Parameter(torch.log(torch.tensor(nn_dist, device=dev)).unsqueeze(1).repeat(1, 3))
    quats = torch.nn.Parameter(torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32, device=dev).repeat(len(pts0), 1))
    opacities = torch.nn.Parameter(torch.full((len(pts0),), 1.2, dtype=torch.float32, device=dev))
    f_dc = torch.nn.Parameter(torch.tensor((rgb0 - 0.5) / SH_C0, dtype=torch.float32, device=dev))
    f_rest = torch.nn.Parameter(torch.zeros((len(pts0), k_rest, 3), dtype=torch.float32, device=dev))

    scene_extent = float(np.linalg.norm(pts0.max(axis=0) - pts0.min(axis=0)))
    base_lr_means = 1.2e-4 * max(scene_extent, 0.5)

    def _make_opt(cur_step: int = 0):
        lr_frac = 0.05 ** (cur_step / max(n_steps, 1))
        return torch.optim.Adam([
            {"params": [means], "lr": base_lr_means * lr_frac, "name": "means"},
            {"params": [log_scales], "lr": 4e-3, "name": "scales"},
            {"params": [quats], "lr": 1e-3, "name": "quats"},
            {"params": [opacities], "lr": 3e-2, "name": "opacities"},
            {"params": [f_dc], "lr": 2.5e-3, "name": "f_dc"},
            {"params": [f_rest], "lr": 2.5e-3 / 20.0, "name": "f_rest"},
        ], eps=1e-15)

    opt = _make_opt(0)

    # Exact Kerbl et al. 11x11 Gaussian-window SSIM (reflect-padded, clamped [0,1] pred -> zero boundary instability!)
    g_coords = torch.arange(11, dtype=torch.float32, device=dev) - 5.0
    g_1d = torch.exp(-(g_coords ** 2) / (2.0 * 1.5 ** 2))
    g_1d = g_1d / g_1d.sum()
    g_2d = (g_1d[:, None] * g_1d[None, :]).view(1, 1, 11, 11).repeat(3, 1, 1, 1)

    def _gblur(x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(F.pad(x, (5, 5, 5, 5), mode="reflect"), g_2d, groups=3)

    def _ssim_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        p = torch.clamp(pred, 0.0, 1.0)
        mu_x = _gblur(p)
        mu_y = _gblur(target)
        sig_x = torch.clamp(_gblur(p * p) - mu_x * mu_x, min=0.0)
        sig_y = torch.clamp(_gblur(target * target) - mu_y * mu_y, min=0.0)
        sig_xy = _gblur(p * target) - mu_x * mu_y
        c1, c2 = 0.01 ** 2, 0.03 ** 2
        ssim_map = ((2.0 * mu_x * mu_y + c1) * (2.0 * sig_xy + c2)) / (
            (mu_x * mu_x + mu_y * mu_y + c1) * (sig_x + sig_y + c2) + 1e-8
        )
        return 1.0 - torch.clamp(ssim_map, -1.0, 1.0).mean()

    grad_accum = torch.zeros(len(means), dtype=torch.float32, device=dev)
    grad_count = torch.zeros(len(means), dtype=torch.float32, device=dev)
    rng = np.random.default_rng(seed)
    densify_steps = {500, 1000, 1500, 2000, 2500}

    for step in range(1, n_steps + 1):
        vi = int(train_idx[rng.integers(0, len(train_idx))])
        active_deg = min(sh_degree, step // 600)
        colors = torch.cat([f_dc.unsqueeze(1), f_rest], dim=1) if k_rest > 0 else f_dc.unsqueeze(1)
        sc_cur_t = torch.exp(torch.clamp(log_scales, -9.5, -3.2))
        renders, _, info = gsplat.rasterization(
            means=means,
            quats=F.normalize(quats, dim=-1),
            scales=sc_cur_t,
            opacities=torch.sigmoid(opacities),
            colors=colors,
            viewmats=V_all[vi : vi + 1],
            Ks=K_all[vi : vi + 1],
            width=W,
            height=H,
            sh_degree=active_deg,
            backgrounds=bg_t,
            packed=False,
        )
        means2d = info["means2d"]
        means2d.retain_grad()
        pred = renders[0]
        gt = gt_imgs[vi]
        l1 = F.l1_loss(pred, gt)
        ssim_l = _ssim_loss(pred.permute(2, 0, 1).unsqueeze(0), gt.permute(2, 0, 1).unsqueeze(0))
        scale_reg = 0.05 * F.relu(sc_cur_t.max(dim=-1).values - 0.020).mean()
        loss = 0.8 * l1 + 0.2 * ssim_l + scale_reg

        opt.zero_grad(set_to_none=True)
        loss.backward()

        with torch.no_grad():
            if means2d.grad is not None:
                # Accumulate raw screen-space gradient magnitude for controlled top-k densification
                g2 = means2d.grad[0].norm(dim=-1)
                vis_mask = info["radii"][0].max(dim=-1).values > 0 if info["radii"].ndim == 3 else info["radii"][0] > 0
                grad_accum[vis_mask] += g2[vis_mask]
                grad_count[vis_mask] += 1.0

        opt.step()

        # Smooth exponential LR decay on means
        lr_frac = 0.05 ** (step / max(n_steps, 1))
        opt.param_groups[0]["lr"] = base_lr_means * lr_frac

        # Controlled top-10% adaptive split/clone densification + low-opacity pruning (5 clean rounds)
        if step in densify_steps and len(means) < max_gaussians:
            with torch.no_grad():
                avg_g = grad_accum / torch.clamp(grad_count, min=1.0)
                sc_cur = torch.exp(torch.clamp(log_scales, -9.5, -3.2))
                max_sc = sc_cur.max(dim=-1).values
                alpha_cur = torch.sigmoid(opacities)

                keep_mask = (alpha_cur > 0.025) & (max_sc < 0.045)
                nz_g = avg_g[keep_mask & (grad_count > 0)]
                thr_g = float(torch.quantile(nz_g, 0.88).item()) if len(nz_g) > 100 else 1e9
                high_g = keep_mask & (grad_count > 0) & (avg_g >= thr_g)
                split_mask = high_g & (max_sc > 0.0055)
                clone_mask = high_g & (~split_mask)

                step_cap = min(max_gaussians - int(keep_mask.sum().item()), max(3000, int(0.18 * len(means))))
                add_means, add_ls, add_q, add_op, add_dc, add_fr = [], [], [], [], [], []
                if split_mask.any() and step_cap > 0:
                    idx_s = torch.nonzero(split_mask, as_tuple=False).squeeze(-1)
                    if len(idx_s) > step_cap // 2:
                        top_s = torch.topk(avg_g[idx_s], k=step_cap // 2).indices
                        idx_s = idx_s[top_s]
                    if len(idx_s) > 0:
                        jitter = torch.randn((len(idx_s), 3), device=dev) * sc_cur[idx_s] * 0.35
                        new_ls_s = log_scales[idx_s] - math.log(1.6)
                        add_means.append(means[idx_s] + jitter)
                        add_ls.append(new_ls_s)
                        add_q.append(quats[idx_s])
                        add_op.append(opacities[idx_s])
                        add_dc.append(f_dc[idx_s])
                        add_fr.append(f_rest[idx_s])
                        means[idx_s] -= jitter
                        log_scales[idx_s] = new_ls_s
                        step_cap -= len(idx_s)
                if clone_mask.any() and step_cap > 0:
                    idx_c = torch.nonzero(clone_mask, as_tuple=False).squeeze(-1)
                    if len(idx_c) > step_cap:
                        top_c = torch.topk(avg_g[idx_c], k=step_cap).indices
                        idx_c = idx_c[top_c]
                    if len(idx_c) > 0:
                        add_means.append(means[idx_c] + torch.randn((len(idx_c), 3), device=dev) * sc_cur[idx_c] * 0.2)
                        add_ls.append(log_scales[idx_c] - math.log(1.25))
                        add_q.append(quats[idx_c])
                        add_op.append(opacities[idx_c])
                        add_dc.append(f_dc[idx_c])
                        add_fr.append(f_rest[idx_c])

                means = torch.nn.Parameter(torch.cat([means[keep_mask]] + add_means, dim=0))
                log_scales = torch.nn.Parameter(torch.cat([log_scales[keep_mask]] + add_ls, dim=0))
                quats = torch.nn.Parameter(torch.cat([quats[keep_mask]] + add_q, dim=0))
                opacities = torch.nn.Parameter(torch.cat([opacities[keep_mask]] + add_op, dim=0))
                f_dc = torch.nn.Parameter(torch.cat([f_dc[keep_mask]] + add_dc, dim=0))
                f_rest = torch.nn.Parameter(torch.cat([f_rest[keep_mask]] + add_fr, dim=0))
                opt = _make_opt(step)
                grad_accum = torch.zeros(len(means), dtype=torch.float32, device=dev)
                grad_count = torch.zeros(len(means), dtype=torch.float32, device=dev)

        if verbose and (step == 1 or step % 600 == 0 or step == n_steps):
            print(f"  [3DGS train] step {step:4d}/{n_steps} | loss={float(loss):.4f} | N={len(means):,}", flush=True)

    # Evaluate held-out test PSNR + training PSNR
    with torch.no_grad():
        q_unit = F.normalize(quats, dim=-1)
        ls_clamped = torch.clamp(log_scales, -9.5, -3.2)
        colors = torch.cat([f_dc.unsqueeze(1), f_rest], dim=1) if k_rest > 0 else f_dc.unsqueeze(1)
        test_psnrs, train_psnrs = [], []
        for idx_list, bucket in [(test_idx, test_psnrs), (train_idx[:8], train_psnrs)]:
            for vi in idx_list:
                r, _, _ = gsplat.rasterization(
                    means=means, quats=q_unit, scales=torch.exp(ls_clamped),
                    opacities=torch.sigmoid(opacities), colors=colors,
                    viewmats=V_all[vi : vi + 1], Ks=K_all[vi : vi + 1],
                    width=W, height=H, sh_degree=sh_degree, backgrounds=bg_t, packed=False,
                )
                mse = float(F.mse_loss(torch.clamp(r[0], 0.0, 1.0), gt_imgs[vi]).item())
                bucket.append(-10.0 * math.log10(max(mse, 1e-10)))

    scene_out = GaussianSplatScene(
        xyz=means.detach().cpu().numpy().astype(np.float32),
        f_dc=f_dc.detach().cpu().numpy().astype(np.float32),
        f_rest=f_rest.detach().cpu().numpy().astype(np.float32),
        opacity_logit=opacities.detach().cpu().numpy().astype(np.float32),
        log_scale=ls_clamped.detach().cpu().numpy().astype(np.float32),
        quat_wxyz=q_unit.detach().cpu().numpy().astype(np.float32),
    )
    metrics = {
        "n_gaussians": int(scene_out.n_gaussians),
        "train_psnr_db": float(np.mean(train_psnrs)),
        "test_psnr_db": float(np.mean(test_psnrs)),
        "n_train_views": len(train_idx),
        "n_test_views": len(test_idx),
        "train_time_s": float(time.perf_counter() - t0),
        "sh_degree": int(sh_degree),
    }
    return scene_out, metrics
