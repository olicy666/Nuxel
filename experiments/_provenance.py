"""Lightweight provenance metadata helper for reproducible benchmark JSONs."""

from __future__ import annotations

import datetime
import hashlib
import subprocess
from pathlib import Path


CORE_TRACKED_FILES = (
    "nuxel/__init__.py",
    "nuxel/primitives.py",
    "nuxel/field.py",
    "nuxel/interactions.py",
    "nuxel/factory.py",
    "nuxel/world.py",
    "nuxel/canonical.py",
    "nuxel/native.py",
    "nuxel/_native/nuxel_fast.c",
    "nuxel/tokenizer.py",
    "nuxel/real_fit.py",
    "nuxel/online_id.py",
    "nuxel/envs/manipulation.py",
    "nuxel/world_model.py",
    "nuxel/bridges/mujoco_bridge.py",
    "nuxel/bridges/blender_bridge.py",
    "experiments/_provenance.py",
)


def sha256_file(path: Path) -> str:
    """Return full 64-character lowercase hexadecimal SHA-256 digest of `path`."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_provenance(
    repo_root: Path,
    script_path: Path | None = None,
    extra_files: dict[str, Path] | None = None,
) -> dict:
    """Return git commit, dirty state, full 64-char SHA-256 digests, UTC timestamp, and package versions."""
    git_commit = "unknown"
    git_dirty = None
    try:
        git_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(repo_root), stderr=subprocess.DEVNULL, text=True,
        ).strip()
        st = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=str(repo_root), stderr=subprocess.DEVNULL, text=True,
        )
        git_dirty = bool(st.strip())
    except Exception:
        pass

    digests = {}
    for rel in CORE_TRACKED_FILES:
        p = repo_root / rel
        if p.exists():
            digests[rel] = sha256_file(p)
    if script_path is not None and script_path.exists():
        try:
            rel_s = str(script_path.resolve().relative_to(repo_root.resolve()))
        except Exception:
            rel_s = script_path.name
        digests[rel_s] = sha256_file(script_path)

    extra_digests = {}
    if extra_files:
        for k, fp in extra_files.items():
            if fp.exists():
                extra_digests[k] = sha256_file(fp)

    mj_ver = "unavailable"
    torch_ver = "unavailable"
    try:
        import mujoco
        mj_ver = str(mujoco.__version__)
    except Exception:
        pass
    try:
        import torch
        torch_ver = str(torch.__version__)
    except Exception:
        pass

    out = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "core_files_sha256": digests,
        "mujoco_version": mj_ver,
        "torch_version": torch_ver,
    }
    if extra_digests:
        out["extra_files_sha256"] = extra_digests
    return out
