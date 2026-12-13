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
| T4B | 4-benchmark experiment runners & plotting (`experiments/`) | reviewed+committed | `924bb56` | Codex `gpt-6.3-astra` drafted all 5 runners; orchestrator review caught & fixed 6 experimental-validity bugs (full-scene compactness scope, SWAP outlier symmetry + `enable_outlier_damping` flag, Bench 3 free-drop & Buckingham-Pi horizon/bounds + MuJoCo dynamic geom `priority=1`, Bench 4 world deep-copy & dynamic PhysIR + schema prompt, Bench 3 suite plot filter) |
| T5 | Full RTX 4090 + MuJoCo + Blender + Real Frozen LLM experiments & final acceptance | accepted+done | `69606dd` | Additional pre-acceptance audit caught Bench 4 teleportation cheat, un-wired `SafeActiveProber` diagnostic hints, and cylinder PCA symmetry-axis init (`69606dd`); 26/26 server `pytest` green; full 4-benchmark suite verified on RTX 4090 + MuJoCo 4.1.0 + Blender 5.0.1 + `Qwen/Qwen3-VL-4B-Instruct`; temporary GPU 1 LLM server stopped & VRAM released |
| V0.2-Design | Scaling-ready v0.2 spec (`docs/DESIGN_V02.md`) + Codex `gpt-6.3-astra` Design Review | accepted+done | `59d9e04` | Role-reversed workflow: Antigravity authored v0.2 spec; Codex `gpt-6.3-astra` provided 8 read-only architectural findings (7 adopted, 1 adapted) |
| V0.2-Impl | Canonicalization, CSG LOD cavities, 21-token fixed tokenizer, Auto-LOD fitter, RLVR factory + Codex Code Review | accepted+done | `59d9e04`, `64fa92e` | Antigravity implemented all v0.2 modules; Codex `gpt-6.3-astra` provided 8 read-only code review findings (6 full adopts, 2 smart partial adopts); 31/31 server `pytest` green (0 warnings) |
| V0.2-Bench5-8 | Bench 5–8 on `hznu-server` (RTX 4090 + MuJoCo 4.1.0 + Blender 5.0.1 + Single-4090 `Qwen3-VL-4B` LoRA Scaling) | accepted+done | `c3c87e5` | Bench 5: 97.9% canonical match (5/6 100%, SDF err ≤ `4.44e-16 m`); Bench 6: 7.22× compression, 100% MuJoCo pass at 8/10/12-bit (`0.33 mm` drift); Bench 7: 100% cavity/count discovery + `109.8` MuJoCo-verified scenes/sec; Bench 8: zero-Blender direct LLM generation scales `66.7% → 72.9% → 87.5% → 95.8%` real MuJoCo pass (`3.6 mm` pos err) vs `56.2%` non-canonical at matched `N=400` (+31.3 pp!). All GPUs released (`16 MiB`). |

## Needs Your Eyes
- T4B & T5 orchestrator audits surfaced and fixed 9 real issues across Codex outputs and experimental harness (all documented in `physel3d_experiment_report.md`).
- Honest limitation observed in Bench 4: on `fragile_soft_cup_uncertain` and `slippery_low_friction_push`, Physel-3D's single CBF-safe probe calibrated hidden mass (`0.14 -> 0.279 kg`, truth `0.280 kg`) and friction (`0.55 -> 0.148`, truth `0.140`) accurately, but the frozen 4B model (`Qwen3-VL-4B-Instruct`) still miscalculated Newton's law (`fz = mg` instead of `fz > mg`, and `fx = 0.2 N < 0.58 N`). On `scene_stability_patch` (after removing the hardcoded `z=0.062` hint), all 7 conditions scored 0/1 because the 4B model miscalculated `table_top_z + cup_half_height`. Non-blocking Blender 5.0 `Material.use_nodes` deprecation warning noted for Blender 6.0.
