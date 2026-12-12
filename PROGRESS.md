# Physel-3D Implementation & Verification Progress

**Orchestrator**: Antigravity (Review, Server Sync, GPU Experiments, Commits)  
**Implementer**: OpenAI Codex CLI (`gpt-6.3-astra`)  
**Remote GPU Host**: `hznu-server` (`/media/hznu-303/sde/xfy/physel3d`, RTX 4090)

## Task Queue Status

| ID | Task | Status | Commit | Notes |
| :--- | :--- | :--- | :--- | :--- |
| T0 | Repo scaffold, design spec & server venv (`torch`+`mujoco`+`bpy`) | reviewed+committed | `8dfe2d1` | Server RTX 4090 + MuJoCo 4.1.0 + Blender 5.0.1 (`bpy`) + local Qwen3-VL verified |
| T1 | Core Physel-3D math kernel & lossless `PhysIR` (`field`, `primitives`, `interactions`, `world`) | reviewed+committed | pending | Reworked volume formula, radial isotropy, Taubin orthogonal SDF contact depth, 12/12 tests green |
| T2 | Differentiable perception fitting, forward dynamics, Bayesian online calibration & CBF active probing | at-implementer | — | Dispatched to Codex (`gpt-6.3-astra`) |
| T3 | 3-way bridges (`mujoco_bridge`, `blender_bridge`, `skin_bridge`, `llm_loop`) | queued | — | — |
| T4 | Baseline 3D representations & 4-benchmark comparative experiment suite | queued | — | — |
| T5 | Full RTX 4090 + MuJoCo + Blender + Real Frozen LLM experiments & final acceptance | queued | — | — |

## Needs Your Eyes
- (Populated during task reviews with Codex design decisions and non-blocking observations.)
