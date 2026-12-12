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
| T3 | 3-way bridges (`mujoco_bridge`, `blender_bridge`, `skin_bridge`, `llm_loop`) | reviewed+committed | `daa890c` | Fixed MuJoCo `solref`, regime colors, Blender framing; 23/23 tests green (0 skipped) on `hznu-server` with real MuJoCo 4.1.0 + Blender 5.0.1 |
| T4A | Baseline 3D representations & standardized benchmark scenes (`physel3d/baselines/`) | reviewed+committed | `bce6373` | Fixed zero-leakage Bench 4 priors, proper probe observation channels, real MuJoCo task checks, fair URDF & procedural BlenderCode baselines; 26/26 tests green |
| T4B | 4-benchmark experiment runners & plotting (`experiments/`) | reviewed+committed | pending | Codex `gpt-6.3-astra` drafted all 5 runners; orchestrator review caught & fixed 6 experimental-validity bugs (full-scene compactness scope, SWAP outlier symmetry + `enable_outlier_damping` flag, Bench 3 free-drop & Buckingham-Pi horizon/bounds + MuJoCo dynamic geom `priority=1`, Bench 4 world deep-copy & dynamic PhysIR + schema prompt, Bench 3 suite plot filter) |
| T5 | Full RTX 4090 + MuJoCo + Blender + Real Frozen LLM experiments & final acceptance | in-progress | — | Running on `hznu-server` (GPU 0: CUDA/MuJoCo/Blender; GPU 1: frozen `Qwen/Qwen3-VL-4B-Instruct`) |

## Needs Your Eyes
- T4B Codex review surfaced 6 experimental-validity issues (single-body vs 5-body compactness mismatch, missing `outlier_probe` on Physel-3D in SWAP cases, `actual=predicted` free-drop bug, in-place world mutation in skin check, stale pre-probe PhysIR text in closed loop, and MuJoCo `max` friction override on slippery bodies); all 6 were fixed and verified before running server benchmarks.
