"""Compilers and closed-loop bridges for Nuxel."""

from .blender_bridge import compile_to_blender_script, render_with_bpy, superquadric_mesh_arrays
from .llm_loop import (
    LLMBackend,
    OpenAICompatibleBackend,
    PhysicsCompilerLoop,
    ScriptedTestBackend,
    build_nuxir_system_prompt,
    build_nuxir_user_prompt,
    parse_llm_json,
)
from .mesh_bridge import export_to_mesh, from_mesh, world_to_trimesh_scene
from .mujoco_bridge import MuJoCoVerifier, NuxelMuJoCoSession, compile_to_mujoco_xml, sync_back_to_world
from .skin_bridge import BoundVisualSkin, bind_skin_to_body, transform_skin_world
from .urdf_bridge import compile_to_urdf, load_from_urdf

__all__ = [
    "compile_to_mujoco_xml",
    "MuJoCoVerifier",
    "NuxelMuJoCoSession",
    "sync_back_to_world",
    "compile_to_urdf",
    "load_from_urdf",
    "world_to_trimesh_scene",
    "export_to_mesh",
    "from_mesh",
    "superquadric_mesh_arrays",
    "compile_to_blender_script",
    "render_with_bpy",
    "BoundVisualSkin",
    "bind_skin_to_body",
    "transform_skin_world",
    "parse_llm_json",
    "LLMBackend",
    "OpenAICompatibleBackend",
    "ScriptedTestBackend",
    "build_nuxir_system_prompt",
    "build_nuxir_user_prompt",
    "PhysicsCompilerLoop",
]
