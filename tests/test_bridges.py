import ast
import json

import numpy as np
import pytest

from physel3d import (
    GaussianParam,
    JointEdge,
    MaterialBelief,
    MuJoCoVerifier,
    Physel,
    PhyselBody,
    PhyselWorld,
    PhysicsCompilerLoop,
    PhysicsField,
    ScriptedTestBackend,
    bind_skin_to_body,
    build_physir_system_prompt,
    compile_to_blender_script,
    compile_to_mujoco_xml,
    parse_llm_json,
    render_with_bpy,
    superquadric_mesh_arrays,
    sync_back_to_world,
    transform_skin_world,
)


def _tabletop_world(field=None, cup_yield=8.0, cup_mass=0.25, cup_z=0.06):
    table = PhyselBody(
        "table",
        "fixed",
        [Physel("top", [0, 0, -0.05], [1, 0, 0, 0], [0.6, 0.6, 0.05], [0.1, 0.1])],
    )
    belief = MaterialBelief(
        mass_kg=GaussianParam(cup_mass, 0.10),
        friction=GaussianParam(0.45, 0.10),
        stiffness_npm=GaussianParam(1500.0, 300.0),
        damping_ratio=GaussianParam(0.8, 0.1),
        yield_force_n=GaussianParam(cup_yield, 1.0),
    )
    cup = PhyselBody(
        "cup",
        "elastoplastic",
        [Physel("wall", [0.1, 0.0, cup_z], [1, 0, 0, 0], [0.04, 0.04, 0.06], [0.2, 1.0], belief=belief)],
    )
    water = PhyselBody(
        "water",
        "fluid",
        [Physel("proxy", [0.1, 0.0, 0.03], [1, 0, 0, 0], [0.035, 0.035, 0.03], [0.2, 1.0],
                belief=MaterialBelief(mass_kg=GaussianParam(0.15, 0.08)))],
        container_id="cup",
        fill_ratio_belief=GaussianParam(0.5, 0.3),
    )
    return PhyselWorld(field=field or PhysicsField.earth(), bodies=[table, cup, water])


def test_mujoco_xml_gravity_fluid_mass_and_joint():
    w = _tabletop_world(field=PhysicsField.moon())
    xml = compile_to_mujoco_xml(w, include_floor=False)
    assert 'gravity="0 0 -1.62"' in xml
    # Container mass (0.25) + fluid mass (0.15) = 0.40 folded into cup inertial element
    assert 'mass="0.4"' in xml
    assert 'type="cylinder"' in xml

    # Articulated slide joint emitted cleanly
    drw = PhyselBody("drawer", "articulated", [Physel("box", [0, 0, 0.2], [1, 0, 0, 0], [0.1, 0.1, 0.05], [0.1, 0.1])])
    w_j = PhyselWorld(
        bodies=[drw],
        interactions=[JointEdge("j_slide", ("table.top", "drawer.box"), "prismatic",
                                np.array([1, 0, 0]), np.zeros(3), (0.0, 0.35),
                                GaussianParam(1.5, 0.2), GaussianParam(0.5, 0.1))],
    )
    xml_j = compile_to_mujoco_xml(w_j)
    assert 'name="j_slide"' in xml_j and 'type="slide"' in xml_j


def test_blender_mesh_script_and_decoupled_skin():
    world = _tabletop_world()
    vertices, faces = superquadric_mesh_arrays(world.get_physel("cup", "wall"))
    assert np.isfinite(vertices).all() and faces.shape[1] == 3 and len(faces) > 100
    script = compile_to_blender_script(world, output_png="/tmp/demo.png", output_blend="/tmp/demo.blend")
    ast.parse(script)
    assert "CYCLES" in script and "from_pydata" in script and "save_as_mainfile" in script

    cup = world.get_body("cup")
    d_before = cup.sdf([0.1, 0.0, 0.06])
    skin = bind_skin_to_body(cup, n_surfels_per_physel=32)
    pts0, colors0 = transform_skin_world(cup, skin)
    assert pts0.shape == (32, 3) and colors0.shape == (32, 3)
    assert cup.sdf([0.1, 0.0, 0.06]) == pytest.approx(d_before)
    cup.physels[0].pos += np.array([0.2, -0.1, 0.05])
    pts1, _ = transform_skin_world(cup, skin)
    assert np.allclose(pts1 - pts0, [0.2, -0.1, 0.05], atol=1e-6)


def test_llm_parser_and_compiler_loop_probe_and_self_repair():
    text = "<think>reasoning</think>\n```json\n{\"decision\": \"execute\", \"execute_action\": {\"grip_force_n\": 3.0}}\n```"
    assert parse_llm_json(text)["decision"] == "execute"
    assert "strict JSON" in build_physir_system_prompt()

    # Case A: probe -> Bayesian update -> safe execute succeeds
    w1 = _tabletop_world(cup_mass=0.15, cup_yield=10.0)
    responses_a = [
        json.dumps({"reasoning": "mass uncertain, probe first", "decision": "probe",
                    "probe_action": {"body_id": "cup", "pid": "wall", "probe_type": "micro_lift", "force_n": 3.5}}),
        json.dumps({"reasoning": "calibrated mass, lift safely", "decision": "execute",
                    "execute_action": {"grip_force_n": 4.0}}),
    ]
    loop_a = PhysicsCompilerLoop(ScriptedTestBackend(responses_a), max_rounds=3)
    true_m = 0.30
    res_a = loop_a.run(
        w1,
        "Safely lift the cup without crushing it.",
        env_probe_fn=lambda a: np.array([min(a["force_n"], true_m * 9.81), max(0.0, (a["force_n"] - true_m * 9.81) / true_m)]),
        eval_execute_fn=lambda w, a: {"passed": a["grip_force_n"] <= 8.0, "crushed": a["grip_force_n"] > 8.0,
                                      "diagnostics_text": "ok"},
    )
    assert res_a["success"] is True and res_a["probes_used"] == 1 and res_a["crushed"] is False
    assert abs(res_a["final_world"].get_physel("cup", "wall").belief.mass_kg.mean - true_m) < 0.08

    # Case B: first execute fails with crush diagnostics -> compiler loop self-repairs on round 2
    w2 = _tabletop_world(cup_yield=6.0)
    responses_b = [
        json.dumps({"reasoning": "grab hard", "decision": "execute", "execute_action": {"grip_force_n": 12.0}}),
        json.dumps({"reasoning": "reduce grip below yield_force", "decision": "execute", "execute_action": {"grip_force_n": 4.0}}),
    ]
    loop_b = PhysicsCompilerLoop(ScriptedTestBackend(responses_b), max_rounds=3, use_compiler_feedback=True)
    res_b = loop_b.run(
        w2,
        "Lift cup without exceeding yield force.",
        eval_execute_fn=lambda w, a: {
            "passed": a["grip_force_n"] <= 6.0,
            "crushed": a["grip_force_n"] > 6.0,
            "diagnostics_text": "crush=['cup']: applied 12N > yield_force 6N" if a["grip_force_n"] > 6.0 else "ok",
        },
    )
    assert res_b["success"] is True and res_b["compiler_repairs"] == 1 and res_b["rounds_used"] == 2


def test_mujoco_real_rollout_cross_gravity_crush_and_render(tmp_path):
    pytest.importorskip("mujoco")
    verifier = MuJoCoVerifier()

    # 1. Earth vs Moon free fall displacement ratio (~9.81 / 1.62 = 6.055)
    def free_drop(field):
        ball = PhyselBody("ball", "rigid", [Physel("p", [0, 0, 2.0], [1, 0, 0, 0], [0.05] * 3, [1.0, 1.0])])
        out = verifier.verify_rollout(PhyselWorld(field=field, bodies=[ball]), duration_s=0.3, include_floor=False)
        return 2.0 - out["final_poses"]["ball"]["pos"][2]

    dz_earth = free_drop(PhysicsField.earth())
    dz_moon = free_drop(PhysicsField.moon())
    assert abs(dz_earth / dz_moon - (9.81 / 1.62)) < 0.15

    # 2. Cup resting on table + real EGL render + sync_back_to_world
    w = _tabletop_world(cup_yield=20.0, cup_z=0.062)
    png_path = str(tmp_path / "mujoco_cup.png")
    res_ok = verifier.verify_rollout(w, duration_s=0.3, render_path=png_path, width=160, height=120)
    assert res_ok["passed"] is True
    assert res_ok["render_path"] == png_path
    synced = sync_back_to_world(w, res_ok["final_poses"])
    assert abs(synced.get_physel("cup", "wall").pos[2] - 0.06) < 0.01

    # 3. Excessive downward force triggers real crush diagnostic
    w_fragile = _tabletop_world(cup_yield=5.0, cup_z=0.062)
    res_crush = verifier.verify_rollout(
        w_fragile, applied_forces={"cup": np.array([0.0, 0.0, -15.0])}, duration_s=0.1
    )
    assert res_crush["passed"] is False and "cup" in res_crush["crush_events"]


def test_blender_real_headless_cycles_render(tmp_path):
    pytest.importorskip("bpy")
    w = _tabletop_world()
    png_path = str(tmp_path / "blender_cup.png")
    blend_path = str(tmp_path / "blender_cup.blend")
    out = render_with_bpy(w, output_png=png_path, output_blend=blend_path, samples=8, resolution=(160, 120))
    assert out["mesh_count"] == 3 and out["vertex_count"] > 500
    assert out["image_shape"] == (120, 160, 3)
    assert out["mean_intensity"] > 5.0
    assert (tmp_path / "blender_cup.blend").exists()
