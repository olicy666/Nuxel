"""Traditional representation baselines and benchmark scene factories."""

from .representations import (
    BlenderCodeRep,
    Gaussian3DRep,
    MeshRep,
    PointCloudRep,
    StaticURDFRep,
    TwoDSceneSummaryRep,
    VoxelRep,
    evaluate_geometry_representation,
)
from .scenes import (
    make_bench1_geometry_scenes,
    make_bench2_counterfactual_twins,
    make_bench3_cross_physics_cases,
    make_bench4_llm_tasks,
)

__all__ = [
    "PointCloudRep", "VoxelRep", "MeshRep", "Gaussian3DRep",
    "StaticURDFRep", "BlenderCodeRep", "TwoDSceneSummaryRep",
    "evaluate_geometry_representation", "make_bench1_geometry_scenes",
    "make_bench2_counterfactual_twins", "make_bench3_cross_physics_cases",
    "make_bench4_llm_tasks",
]
