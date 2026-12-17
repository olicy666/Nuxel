"""Unit tests for v1.0 Bench-Speed geometry/MuJoCo helpers and URDF vs Nuxel head-to-head audit."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from experiments.run_v10_speed_benchmark import (
    _build_coacd_hollow_cup_parts,
    _make_cluttered_6obj_world,
    _make_watertight_hollow_cup_mesh,
)
from experiments.run_v10_urdf_head2head import run_cpu_audit


def test_watertight_hollow_cup_mesh_and_coacd_parts():
    import importlib.util

    trimesh = pytest.importorskip("trimesh")
    mesh = _make_watertight_hollow_cup_mesh(center=np.array([0.0, 0.0, 0.06]), r_out=0.052, r_in=0.042, hz=0.060)
    assert mesh.is_watertight
    assert mesh.volume > 0.0
    if importlib.util.find_spec("rtree") is not None:
        # Center of open hollow cavity must be OUTSIDE the solid wall
        assert not bool(mesh.contains(np.array([[0.0, 0.0, 0.07]]))[0])
        # Point inside solid ceramic bottom must be INSIDE
        assert bool(mesh.contains(np.array([[0.0, 0.0, 0.005]]))[0])

    parts = _build_coacd_hollow_cup_parts(0.052, 0.042, 0.060, 0.012, n_parts=16)
    assert len(parts) == 17  # 1 bottom disk + 16 convex wall wedges
    for p in parts:
        assert isinstance(p, trimesh.Trimesh)
        assert p.is_volume


def test_cluttered_6obj_world_and_urdf_cpu_audit(tmp_path: Path):
    w = _make_cluttered_6obj_world()
    assert len(w.bodies) == 6
    cup = w.get_body("ceramic_cup")
    assert any(p.sign < 0 for p in cup.nuxels)

    summary = run_cpu_audit(tmp_path, limit=4)
    assert summary["n_worlds"] >= 4
    assert summary["bpe_tokens"]["urdf_xml"]["ratio"] > 2.0
    assert (tmp_path / "urdf_h2h_cpu_audit.json").exists()


def test_urdf_head2head_training_dependencies_and_signatures():
    """Verify GPU training helpers referenced by run_v10_urdf_head2head exist with expected signatures (AST-safe)."""
    import ast
    from nuxel import v07_eval

    src = Path("experiments/run_v07_scaling.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    defs = {node.name: node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}

    for fn_name in (
        "_lr_multiplier",
        "_seed_all",
        "_sup_only_loss_sum",
        "attach_and_audit_lora",
        "collate_mm_batch",
        "generate_mm_batched_fa2",
        "load_base_and_processor",
    ):
        assert fn_name in defs, f"Missing run_v07_scaling.{fn_name}"

    collate_args = [a.arg for a in defs["collate_mm_batch"].args.args]
    assert collate_args[:4] == ["processor", "recs", "sys_prompt", "codec"]
    assert hasattr(v07_eval, "evaluate_mm_world_v07")
    h2h_src = Path("experiments/run_v10_urdf_head2head.py").read_text(encoding="utf-8")
    assert 'os.environ["NUXEL_GPU_UUID"] = uuid' in h2h_src
