from .field import PhysicsField
from .primitives import (
    GaussianParam, MaterialBelief, ComplianceMode, ComplianceTensor,
    Nuxel, NuxelBody, quat_normalize, quat_to_rotmat, rotmat_to_quat,
    world_to_local, local_to_world,
)
from .interactions import ContactEdge, JointEdge, BondEdge, SurfacePatchEdge, interaction_from_dict
from .world import NuxelWorld
from .canonical import canonicalize_body, canonicalize_nuxel, canonicalize_quat, canonicalize_world, morton3d
from .dynamics import HierarchicalBayesianCalibrator, SafeActiveProber, step_world
from .interact import (
    CHANNEL_TO_CLASS,
    PROPERTY_TAXONOMY,
    FrontierItem,
    InteractionObservation,
    SafeProbePlan,
    TokenPatch,
    apply_unified_token_patch,
    epistemic_frontier,
    execute_probe_in_mujoco,
    ingest_interaction,
    plan_safe_probe,
)
from .factory import (
    ARCHETYPES,
    MATERIAL_BANDS,
    V04_GRAVITY_BANDS,
    V04_NORMAL_LOAD_BANDS,
    V04_SPRING_DX_MM,
    audit_prompt_leakage,
    build_stratified_mixed_schedule,
    describe_world_prompt,
    describe_world_prompt_v03,
    describe_world_prompt_v04,
    format_calc_prefix,
    generate_counterfactual_pairs,
    generate_v03_corpus,
    generate_v04_counterfactual_pairs,
    generate_v04_corpus,
    generate_verified_corpus,
    make_hollow_vessel,
    randomize_world_symmetries,
    sample_procedural_world,
    sample_procedural_world_v04,
    strip_calc_prefix,
)
from .fitting import (
    FitConfig,
    FitResult,
    fit_nuxel_body,
    fit_nuxel_body_adaptive,
    fit_nuxels_numpy,
    fit_nuxels_torch,
    sample_free_space_along_rays,
)
from .real_fit import (
    RealFitConfig,
    RealFitResult,
    chamfer_distance_and_fscore,
    fit_obb_baseline,
    fit_real_pointcloud_to_nuxel,
    sample_body_surface,
)
from .tokenizer import (
    SUPPORTED_CODECS,
    NuxelTokenizer,
    decode_world_codec,
    encode_world_codec,
)
from .bridges import (
    BoundVisualSkin,
    LLMBackend,
    MuJoCoVerifier,
    NuxelMuJoCoSession,
    OpenAICompatibleBackend,
    PhysicsCompilerLoop,
    ScriptedTestBackend,
    bind_skin_to_body,
    build_nuxir_system_prompt,
    build_nuxir_user_prompt,
    compile_to_blender_script,
    compile_to_mujoco_xml,
    compile_to_urdf,
    export_to_mesh,
    from_mesh,
    load_from_urdf,
    parse_llm_json,
    render_with_bpy,
    superquadric_mesh_arrays,
    sync_back_to_world,
    transform_skin_world,
    world_to_trimesh_scene,
)
from .sdk import (
    DEMO_SCENES,
    demo_world,
    edit_world,
    format_world,
    from_images,
    parse,
    simulate_world,
)
from .native import build_native, is_native_available
from .rl import NuxelBatchSimulator, NuxelVecEnv

__version__ = "2.3.0"

__all__ = [
    "__version__",
    "DEMO_SCENES", "parse", "format_world", "demo_world", "edit_world", "simulate_world", "from_images",
    "compile_to_urdf", "load_from_urdf", "export_to_mesh", "from_mesh", "world_to_trimesh_scene",
    "PhysicsField", "GaussianParam", "MaterialBelief", "ComplianceMode",
    "ComplianceTensor", "Nuxel", "NuxelBody", "NuxelWorld",
    "ContactEdge", "JointEdge", "BondEdge", "SurfacePatchEdge", "interaction_from_dict",
    "PROPERTY_TAXONOMY", "CHANNEL_TO_CLASS", "FrontierItem", "SafeProbePlan", "InteractionObservation", "TokenPatch",
    "apply_unified_token_patch", "epistemic_frontier", "plan_safe_probe", "execute_probe_in_mujoco", "ingest_interaction",
    "quat_normalize", "quat_to_rotmat", "rotmat_to_quat",
    "world_to_local", "local_to_world",
    "FitConfig", "FitResult", "fit_nuxel_body", "fit_nuxel_body_adaptive",
    "fit_nuxels_numpy", "fit_nuxels_torch", "sample_free_space_along_rays",
    "RealFitConfig", "RealFitResult", "fit_real_pointcloud_to_nuxel",
    "fit_obb_baseline", "sample_body_surface", "chamfer_distance_and_fscore",
    "canonicalize_quat", "canonicalize_nuxel", "canonicalize_body", "canonicalize_world", "morton3d",
    "NuxelTokenizer", "SUPPORTED_CODECS", "encode_world_codec", "decode_world_codec",
    "ARCHETYPES", "MATERIAL_BANDS", "V04_GRAVITY_BANDS", "V04_NORMAL_LOAD_BANDS", "V04_SPRING_DX_MM",
    "make_hollow_vessel", "randomize_world_symmetries",
    "describe_world_prompt", "describe_world_prompt_v03", "describe_world_prompt_v04",
    "audit_prompt_leakage", "format_calc_prefix", "strip_calc_prefix", "build_stratified_mixed_schedule",
    "sample_procedural_world", "sample_procedural_world_v04", "generate_verified_corpus",
    "generate_v03_corpus", "generate_counterfactual_pairs",
    "generate_v04_corpus", "generate_v04_counterfactual_pairs",
    "step_world", "HierarchicalBayesianCalibrator", "SafeActiveProber",
    "compile_to_mujoco_xml", "MuJoCoVerifier", "sync_back_to_world",
    "superquadric_mesh_arrays", "compile_to_blender_script", "render_with_bpy",
    "BoundVisualSkin", "bind_skin_to_body", "transform_skin_world",
    "parse_llm_json", "LLMBackend", "OpenAICompatibleBackend", "ScriptedTestBackend",
    "build_nuxir_system_prompt", "build_nuxir_user_prompt", "PhysicsCompilerLoop",
]
