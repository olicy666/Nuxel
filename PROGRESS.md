# Physel-3D Implementation & Verification Progress

**Orchestrator**: Antigravity (Review, Server Sync, GPU Experiments, Commits)  
**Implementer**: OpenAI Codex CLI (`gpt-6.3-astra`)  
**Remote GPU Host**: `hznu-server` (`/media/hznu-303/sde/xfy/physel3d`, RTX 4090)

## Task Queue Status

| ID | Task | Status | Commit | Notes |
| :--- | :--- | :--- | :--- | :--- |
| T0 | Repo scaffold, design spec & server venv (`torch`+`mujoco`+`bpy`) | reviewed+committed | `8dfe2d1` | Server RTX 4090 + MuJoCo 4.1.0 + Blender 5.0.1 (`bpy`) + local Qwen3-VL verified |
| T1 | Core Physel-3D math kernel & lossless `PhysIR` (`field`, `primitives`, `interactions`, `world`) | reviewed+committed | `493b7a8` | Reworked volume formula, radial isotropy, Taubin orthogonal SDF contact depth, 12/12 tests green |
| T2 | Differentiable perception fitting, forward dynamics, Bayesian online calibration & CBF active probing | reviewed+committed | `84b7344` | 18/18 tests green on `hznu-server` RTX 4090 CUDA |
| T3 | 3-way bridges (`mujoco_bridge`, `blender_bridge`, `skin_bridge`, `llm_loop`) | reviewed+committed | pending | Fixed MuJoCo `solref`, regime colors, Blender framing; 23/23 tests green (0 skipped) on `hznu-server` with real MuJoCo 4.1.0 + Blender 5.0.1 |
| T4A | Baseline 3D representations & standardized benchmark scenes (`physel3d/baselines/`) | reviewed+committed | pending | Fixed zero-leakage Bench 4 priors, proper probe observation channels, real MuJoCo task checks, fair URDF & procedural BlenderCode baselines; 26/26 tests green |
| T4B | 4-benchmark experiment runners & plotting (`experiments/`) | at-implementer | — | Dispatched to Codex (`gpt-6.3-astra`) |
| T5 | Full RTX 4090 + MuJoCo + Blender + Real Frozen LLM experiments & final acceptance | queued | — | — |

## Needs Your Eyes
- (Populated during task reviews with Codex design decisions and non-blocking observations.)
