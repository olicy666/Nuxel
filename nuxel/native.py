"""Optional zero-dependency ANSI C99 native kernel loader & builder for Nuxel v2.1.

- Compiles `nuxel/_native/nuxel_fast.c` in ~0.2 s via system `cc`/`clang`/`gcc` with strict
  IEEE-754 flags (`-O3 -fno-fast-math -shared -fPIC -std=c99`).
- Automatically falls back to pure-NumPy implementation if the native library is absent or
  `NUXEL_DISABLE_NATIVE=1` is set — zero installation friction on any platform.
- CLI: `python -m nuxel.native build`
"""

from __future__ import annotations

import ctypes
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

_NATIVE_DIR = Path(__file__).resolve().parent / "_native"
_C_SOURCE = _NATIVE_DIR / "nuxel_fast.c"

_LIB = None
_LOAD_ATTEMPTED = False


def native_lib_path() -> Path:
    sys_name = platform.system().lower()
    arch = platform.machine().lower()
    ext = ".dylib" if sys_name == "darwin" else (".dll" if sys_name == "windows" else ".so")
    return _NATIVE_DIR / f"libnuxel_fast_{sys_name}_{arch}{ext}"


def build_native(force: bool = False, verbose: bool = False) -> Path | None:
    """Compile the single-file C99 kernel with strict IEEE-754 arithmetic."""
    out = native_lib_path()
    if out.exists() and not force and out.stat().st_mtime >= _C_SOURCE.stat().st_mtime:
        return out
    if not _C_SOURCE.exists():
        return None
    compiler = (
        os.environ.get("CC")
        or shutil.which("clang")
        or shutil.which("gcc")
        or shutil.which("cc")
    )
    if not compiler:
        if verbose:
            print("[nuxel.native] No C compiler found; using pure-NumPy fallback.")
        return None

    sys_name = platform.system().lower()
    base_cmd = [compiler, "-O3", "-fno-fast-math", "-std=c99", "-fPIC"]
    if sys_name == "darwin":
        cmd = base_cmd + ["-dynamiclib", str(_C_SOURCE), "-o", str(out), "-lm"]
        res = subprocess.run(cmd, capture_output=True, text=True)
    else:
        # Use -march=native on Linux x86_64 for AVX2/FMA vectorization; OpenMP triggers only for >=32k pts
        cmd_omp = base_cmd + ["-march=native", "-fopenmp", "-shared", str(_C_SOURCE), "-o", str(out), "-lm"]
        res = subprocess.run(cmd_omp, capture_output=True, text=True)
        if res.returncode != 0:
            cmd = base_cmd + ["-shared", str(_C_SOURCE), "-o", str(out), "-lm"]
            res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        if verbose:
            print(f"[nuxel.native] Build failed ({res.returncode}): {res.stderr}")
        return None
    if verbose:
        print(f"[nuxel.native] Built {out} ({out.stat().st_size} B)")
    # Reset cached handle so next load picks up newly compiled library
    global _LIB, _LOAD_ATTEMPTED
    _LIB = None
    _LOAD_ATTEMPTED = False
    return out


def get_native_lib(auto_build: bool = False):
    """Return loaded ctypes CDLL for `nuxel_fast`, or None if unavailable/disabled."""
    global _LIB, _LOAD_ATTEMPTED
    if os.environ.get("NUXEL_DISABLE_NATIVE", "").strip() in ("1", "true", "yes"):
        return None
    if _LOAD_ATTEMPTED:
        return _LIB
    _LOAD_ATTEMPTED = True
    lib_path = native_lib_path()
    if not lib_path.exists() and auto_build:
        lib_path = build_native(force=False, verbose=False) or lib_path
    if not lib_path.exists():
        _LIB = None
        return None
    try:
        lib = ctypes.CDLL(str(lib_path))
        fn = lib.nuxel_eval_body_sdf_normal
        c_dbl_p = ctypes.POINTER(ctypes.c_double)
        c_i32_p = ctypes.POINTER(ctypes.c_int32)
        fn.argtypes = [
            ctypes.c_int64,  # n_pts
            c_dbl_p,         # pts
            ctypes.c_int,    # n_pos
            c_dbl_p,         # pos_np18
            c_dbl_p,         # pos_barr4
            c_i32_p,         # pos_def
            ctypes.c_int,    # n_neg
            c_dbl_p,         # neg_np18
            c_dbl_p,         # neg_barr4
            c_i32_p,         # neg_def
            ctypes.c_double, # smooth_min_k
            c_dbl_p,         # out_dist
            c_dbl_p,         # out_norm
        ]
        fn.restype = None
        _LIB = lib
    except Exception:
        _LIB = None
    return _LIB


def is_native_available() -> bool:
    return get_native_lib(auto_build=False) is not None


def _pack_group(group, quat_to_rotmat_fn):
    n = len(group)
    if n == 0:
        return (
            np.empty((0, 18), dtype=np.float64),
            np.empty((0, 4), dtype=np.float64),
            np.empty((0,), dtype=np.int32),
        )
    np18 = np.empty((n, 18), dtype=np.float64)
    barr4 = np.empty((n, 4), dtype=np.float64)
    is_def = np.empty((n,), dtype=np.int32)
    for k, p in enumerate(group):
        R = quat_to_rotmat_fn(p.quat)
        np18[k, 0] = p.pos[0]
        np18[k, 1] = p.pos[1]
        np18[k, 2] = p.pos[2]
        np18[k, 3:12] = R.ravel()
        np18[k, 12] = p.size[0]
        np18[k, 13] = p.size[1]
        np18[k, 14] = p.size[2]
        np18[k, 15] = p.eps[0]
        np18[k, 16] = p.eps[1]
        np18[k, 17] = p.shell
        barr4[k, 0] = p.taper[0]
        barr4[k, 1] = p.taper[1]
        barr4[k, 2] = p.bend[0]
        barr4[k, 3] = p.bend[1]
        is_def[k] = 1 if p.is_deformed() else 0
    return np18, barr4, is_def


def eval_body_sdf_normal_c(
    pos_group,
    neg_group,
    points,
    smooth_min_k: float,
    quat_to_rotmat_fn,
):
    """Evaluate exact CSG body SDF + unit normals using the C99 kernel, or return None if unavailable."""
    lib = get_native_lib(auto_build=False)
    if lib is None or len(pos_group) > 64 or len(neg_group) > 64:
        return None
    pts_arr = np.ascontiguousarray(points, dtype=np.float64)
    scalar = pts_arr.ndim == 1
    pts_2d = pts_arr.reshape(-1, 3)
    n_pts = int(pts_2d.shape[0])
    if n_pts == 0:
        return np.empty((0,), dtype=np.float64), np.empty((0, 3), dtype=np.float64)

    pos_np18, pos_barr4, pos_def = _pack_group(pos_group, quat_to_rotmat_fn)
    neg_np18, neg_barr4, neg_def = _pack_group(neg_group, quat_to_rotmat_fn)

    out_dist = np.empty((n_pts,), dtype=np.float64)
    out_norm = np.empty((n_pts, 3), dtype=np.float64)

    c_dbl_p = ctypes.POINTER(ctypes.c_double)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    null_d = c_dbl_p()
    null_i = c_i32_p()

    lib.nuxel_eval_body_sdf_normal(
        n_pts,
        pts_2d.ctypes.data_as(c_dbl_p),
        len(pos_group),
        pos_np18.ctypes.data_as(c_dbl_p),
        pos_barr4.ctypes.data_as(c_dbl_p),
        pos_def.ctypes.data_as(c_i32_p),
        len(neg_group),
        neg_np18.ctypes.data_as(c_dbl_p) if len(neg_group) else null_d,
        neg_barr4.ctypes.data_as(c_dbl_p) if len(neg_group) else null_d,
        neg_def.ctypes.data_as(c_i32_p) if len(neg_group) else null_i,
        float(smooth_min_k),
        out_dist.ctypes.data_as(c_dbl_p),
        out_norm.ctypes.data_as(c_dbl_p),
    )
    if scalar:
        return float(out_dist[0]), out_norm[0]
    return out_dist, out_norm


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "build":
        p = build_native(force=("--force" in sys.argv), verbose=True)
        sys.exit(0 if p is not None else 1)
    print(f"native_lib_path={native_lib_path()} available={is_native_available()}")
