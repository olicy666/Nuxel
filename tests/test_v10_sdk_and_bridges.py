"""Tests for Nuxel v1.0 high-level SDK, CLI, bidirectional URDF bridge, and GLB/OBJ mesh bridge."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

import nuxel
from nuxel import (
    DEMO_SCENES,
    JointEdge,
    compile_to_urdf,
    demo_world,
    export_to_mesh,
    format_world,
    from_mesh,
    load_from_urdf,
    parse,
)
from nuxel.cli import main as cli_main


def test_sdk_demo_worlds_parse_format_and_chainable_edit():
    for name in DEMO_SCENES:
        w = demo_world(name)
        assert len(w.bodies) >= 2
        toks = format_world(w, codec="full_decimal_anchored")
        w2 = parse(toks, codec="auto", strict=True)
        assert format_world(w2, codec="full_decimal_anchored") == toks
        assert len(w2.interactions) == len(w.interactions)

    w_stack = demo_world("stack")
    w_ed = w_stack.edit("fragile_cup", friction=0.08, mass=0.45, yield_force=12.5).edit(gravity=1.62)
    assert abs(w_ed.field.gravity_mps2[2] - (-1.62)) < 1e-6
    cup = w_ed.get_body("fragile_cup")
    assert abs(cup.total_mass_belief().mean - 0.45) < 1e-6
    assert abs(cup.nuxels[0].belief.friction.mean - 0.08) < 1e-6
    assert abs(cup.nuxels[0].belief.yield_force_n.mean - 12.5) < 1e-6
    # Original world remains untouched
    assert abs(w_stack.field.gravity_mps2[2] - (-9.81)) < 1e-6


def test_urdf_bidirectional_roundtrip_with_articulated_joint():
    w = demo_world("drawer")
    urdf_xml = compile_to_urdf(w, robot_name="drawer_test")
    assert '<joint name="j_drawer" type="prismatic">' in urdf_xml
    assert "<inertial>" in urdf_xml

    w_back = load_from_urdf(urdf_xml)
    assert len(w_back.bodies) == len(w.bodies)
    jnts = [e for e in w_back.interactions if isinstance(e, JointEdge)]
    assert len(jnts) == 1
    assert jnts[0].joint_type == "prismatic"
    assert abs(jnts[0].limits[1] - 0.22) < 1e-4
    assert float(np.dot(jnts[0].axis, np.array([1.0, 0.0, 0.0]))) > 0.99


def test_mesh_glb_obj_export_and_from_mesh_fit(tmp_path: Path):
    w = demo_world("hollow_cup")
    glb_p = export_to_mesh(w, tmp_path / "scene.glb", u_res=16, v_res=12)
    obj_p = export_to_mesh(w, tmp_path / "scene.obj", u_res=16, v_res=12)
    assert glb_p.exists() and glb_p.stat().st_size > 1000
    assert obj_p.exists() and obj_p.stat().st_size > 1000

    # Fit a 2-primitive mesh back into NuxelWorld and verify total mass conservation (P1-6)
    import trimesh
    box_path = tmp_path / "unit_box.obj"
    trimesh.creation.box(extents=(0.12, 0.08, 0.06)).export(str(box_path))
    w_fit = from_mesh(box_path, body_id="fitted_box", mass_kg=1.0, n_primitives=1, n_surface_points=300, seed=42)
    assert len(w_fit.bodies) == 1
    assert abs(w_fit.bodies[0].total_mass_belief().mean - 1.0) < 1e-6
    ext = np.sort(w_fit.bodies[0].nuxels[0].size * 2.0)
    assert np.allclose(ext, np.array([0.06, 0.08, 0.12]), atol=0.015)

    w_fit2 = from_mesh(box_path, body_id="fitted_box2", mass_kg=1.0, n_primitives=2, n_surface_points=300, seed=42)
    assert abs(w_fit2.bodies[0].total_mass_belief().mean - 1.0) < 1e-6


def test_p1_5_opaque_ambiguous_auto_parse_rejected_and_urdf_com_preserved():
    w = demo_world("drawer")
    op8 = format_world(w, codec="opaque_8bit")
    with pytest.raises(ValueError, match="Ambiguous opaque"):
        parse(op8, codec="auto", strict=True)
    # Explicit codec still works cleanly
    w_op8 = parse(op8, codec="opaque_8bit", strict=True)
    assert len(w_op8.bodies) == 2

    # URDF round-trip preserves drawer CoM Z within 5 mm (P1-6 volume-weighted mass)
    w_urdf = load_from_urdf(compile_to_urdf(w))
    orig_z = float(w.get_body("drawer").com_world()[2])
    rt_z = float(w_urdf.get_body("drawer").com_world()[2])
    assert abs(orig_z - rt_z) < 0.005

    # P1: Rotated asymmetric fixed body preserves world-aligned inertial RPY in URDF
    import xml.etree.ElementTree as ET
    import math
    q45 = np.array([math.cos(math.pi / 8), 0.0, 0.0, math.sin(math.pi / 8)])
    w_rot = nuxel.NuxelWorld(
        bodies=[nuxel.NuxelBody("slab", "fixed", [nuxel.Nuxel("p0", [0, 0, 0], q45, [0.5, 0.2, 0.05], [0.12, 0.12])])],
    )
    urdf_rot = ET.fromstring(compile_to_urdf(w_rot))
    slab_orig = urdf_rot.find(".//link[@name='slab']/inertial/origin")
    rpy = [float(v) for v in slab_orig.get("rpy").split()]
    # Principal axis yaw must reflect the 45 deg (pi/4) rotation (modulo pi/2)!
    assert abs(abs(rpy[2]) - math.pi / 4) < 1e-3 or abs(abs(rpy[2]) - 3 * math.pi / 4) < 1e-3


def test_cli_demo_convert_and_inspect(tmp_path: Path, capsys):
    glb_out = tmp_path / "demo.glb"
    urdf_out = tmp_path / "demo.urdf"
    rc = cli_main(["demo", "--scene", "drawer", "--export-glb", str(glb_out), "--export-urdf", str(urdf_out)])
    assert rc == 0
    assert glb_out.exists() and urdf_out.exists()

    nux_out = tmp_path / "drawer.nuxel"
    rc2 = cli_main(["convert", str(urdf_out), "--to", "tokens", "-o", str(nux_out)])
    assert rc2 == 0 and "<W>" in nux_out.read_text(encoding="utf-8")

    mjcf_out = tmp_path / "drawer.xml"
    rc3 = cli_main(["convert", str(nux_out), "--to", "mjcf", "-o", str(mjcf_out)])
    assert rc3 == 0 and "<mujoco" in mjcf_out.read_text(encoding="utf-8")

    rc4 = cli_main(["inspect", str(nux_out)])
    assert rc4 == 0
    captured = capsys.readouterr().out
    assert '"n_bodies": 2' in captured
