import ast

import numpy as np

from physel3d.baselines import (
    BlenderCodeRep,
    Gaussian3DRep,
    MeshRep,
    PointCloudRep,
    StaticURDFRep,
    VoxelRep,
    evaluate_geometry_representation,
    make_bench1_geometry_scenes,
    make_bench2_counterfactual_twins,
    make_bench3_cross_physics_cases,
    make_bench4_llm_tasks,
)


def test_representations_have_real_metrics():
    scene = make_bench1_geometry_scenes()[0]
    points = scene["surface_points"]
    reps = [
        PointCloudRep.from_surface(points, scene["surface_normals"]),
        VoxelRep.from_surface(points),
        MeshRep.from_surface(points),
        Gaussian3DRep.from_observations(points, scene["surface_normals"], scene["free_space_points"], n_gaussians=120),
    ]
    for rep in reps:
        metrics = evaluate_geometry_representation(rep, scene["gt_body"], **{
            key: scene[key] for key in ("surface_points", "surface_normals", "interior_points", "exterior_points", "free_space_points")
        })
        assert metrics["primitive_count"] > 0
        assert metrics["byte_size"] > 0
        assert np.isfinite(metrics["query_fps"])
    point_metrics = evaluate_geometry_representation(reps[0], scene["gt_body"], **{key: scene[key] for key in ("surface_points", "surface_normals", "interior_points", "exterior_points", "free_space_points")})
    assert point_metrics["inside_outside_acc"] < 0.9
    assert evaluate_geometry_representation(reps[3], scene["gt_body"], **{key: scene[key] for key in ("surface_points", "surface_normals", "interior_points", "exterior_points", "free_space_points")})["floater_false_contact_rate"] > 0.0


def test_serialized_baselines():
    world = make_bench1_geometry_scenes()[0]["world"]
    urdf = StaticURDFRep.from_world(world)
    script = BlenderCodeRep.from_world(world)
    assert "yield_force_n" not in urdf.to_llm_text()
    ast.parse(script.to_llm_text())
    assert urdf.byte_size() > 0 and script.byte_size() > 0


def test_benchmark_factories():
    bench1 = make_bench1_geometry_scenes()
    assert len(bench1) == 5
    for scene in bench1:
        assert scene["world"].bodies
        assert np.all(scene["gt_body"].sdf(scene["free_space_points"]) > 0)
    bench2 = make_bench2_counterfactual_twins()
    assert len(bench2) == 16
    for left in bench2:
        if left["twin_group"] == "swap":
            continue
        for right in bench2:
            if right["twin_group"] == left["twin_group"]:
                assert left["world_prior"].to_physir("json") == right["world_prior"].to_physir("json")
    bench3 = make_bench3_cross_physics_cases()
    assert len(bench3) == 18
    assert {case["gravity_mps2"] for case in bench3[:9]} == {-9.81, -3.72, -1.62}
    bench4 = make_bench4_llm_tasks()
    assert len(bench4) == 6
    for task in bench4:
        probe = task["env_probe_fn"]({"force_n": 2.0})
        result = task["eval_execute_fn"](task["world"], {"force_z": 3.0})
        assert probe is not None and isinstance(result, dict)
