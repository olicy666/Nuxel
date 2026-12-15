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
from .mujoco_bridge import MuJoCoVerifier, compile_to_mujoco_xml, sync_back_to_world
from .skin_bridge import BoundVisualSkin, bind_skin_to_body, transform_skin_world

__all__ = [
    "compile_to_mujoco_xml",
    "MuJoCoVerifier",
    "sync_back_to_world",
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
