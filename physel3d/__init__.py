from .field import PhysicsField
from .primitives import (
    GaussianParam, MaterialBelief, ComplianceMode, ComplianceTensor,
    Physel, PhyselBody, quat_normalize, quat_to_rotmat, rotmat_to_quat,
    world_to_local, local_to_world,
)
from .interactions import ContactEdge, JointEdge, BondEdge, interaction_from_dict
from .world import PhyselWorld
from .canonical import canonicalize_body, canonicalize_physel, canonicalize_quat, canonicalize_world, morton3d
from .dynamics import HierarchicalBayesianCalibrator, SafeActiveProber, step_world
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
    fit_physel_body,
    fit_physel_body_adaptive,
    fit_physels_numpy,
    fit_physels_torch,
    sample_free_space_along_rays,
)
from .tokenizer import (
    SUPPORTED_CODECS,
    PhyselTokenizer,
    decode_world_codec,
    encode_world_codec,
)
from .bridges import (
    BoundVisualSkin,
    LLMBackend,
    MuJoCoVerifier,
    OpenAICompatibleBackend,
    PhysicsCompilerLoop,
    ScriptedTestBackend,
    bind_skin_to_body,
    build_physir_system_prompt,
    build_physir_user_prompt,
    compile_to_blender_script,
    compile_to_mujoco_xml,
    parse_llm_json,
    render_with_bpy,
    superquadric_mesh_arrays,
    sync_back_to_world,
    transform_skin_world,
)

__all__ = [
    "PhysicsField", "GaussianParam", "MaterialBelief", "ComplianceMode",
    "ComplianceTensor", "Physel", "PhyselBody", "PhyselWorld",
    "ContactEdge", "JointEdge", "BondEdge", "interaction_from_dict",
    "quat_normalize", "quat_to_rotmat", "rotmat_to_quat",
    "world_to_local", "local_to_world",
    "FitConfig", "FitResult", "fit_physel_body", "fit_physel_body_adaptive",
    "fit_physels_numpy", "fit_physels_torch", "sample_free_space_along_rays",
    "canonicalize_quat", "canonicalize_physel", "canonicalize_body", "canonicalize_world", "morton3d",
    "PhyselTokenizer", "SUPPORTED_CODECS", "encode_world_codec", "decode_world_codec",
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
    "build_physir_system_prompt", "build_physir_user_prompt", "PhysicsCompilerLoop",
]
