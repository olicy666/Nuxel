# Physel-3D Repository Guide (`AGENTS.md`)

## Project Purpose
Physel-3D is a compact, differentiable, solid mechanical 3D representation built natively for Physical AI and general foundation models, paired with its lossless declarative dual form (`PhysIR`) and a three-way bridge compiler (MuJoCo, Blender/3DGS, general LLMs).

See `docs/DESIGN.md` (v0.1) and `docs/DESIGN_V02.md` (v0.2 scaling & canonicalization spec) for the full mathematical specification and benchmark protocol.

## Collaboration & Effort Standard
- All OpenAI Codex CLI delegations and reviews for this repository MUST use `--model gpt-6.3-astra --effort high`.

## Hard Engineering & Scientific Rules
1. **No fake results, no hardcoded metrics, no silent fallbacks**: Every mathematical function, fitting loop, physics rollout, baseline 3D representation, and benchmark must perform real computation. If an optional dependency (e.g., `mujoco`, `bpy`, `torch` CUDA) is missing in a minimal local environment, raise an explicit `ImportError`/`RuntimeError` in execution paths (unit tests may use `pytest.importorskip` only when genuinely optional on the local macOS dev machine; never fake pass a MuJoCo/Blender/LLM test with canned outputs).
2. **Exact physics & mathematical rigor**:
   - Analytical superquadric radial SDF $d_i(\mathbf{x})$ must strictly satisfy $d < 0$ inside, $d = 0$ on the surface, $d > 0$ outside, with finite, unit-length outward gradients checked against finite differences.
   - Smooth-min union must avoid numerical overflow/underflow (use log-sum-exp stabilization).
   - Buckingham-Pi dimensionless normalization must preserve exact physical equivalence under uniform length/mass/gravity rescaling.
   - `PhyselWorld.to_physir()` -> `PhyselWorld.from_physir()` must round-trip losslessly (within floating-point tolerance $10^{-6}$).
3. **Device portability**: All PyTorch code must accept `device="cpu"` or `"cuda"` cleanly and work identically on CPU (for fast local testing) and NVIDIA RTX 4090 CUDA (on `hznu-server`). Keep NumPy/PyTorch tensor dtypes consistent (`float64` or explicit `float32` where documented; avoid silent precision bugs in SDF/Jacobians).
4. **Code hygiene**: Clean, well-typed Python 3.11+, concise docstrings, no dead code, no unused imports, no unrelated edits outside the task scope.
5. **Commit boundary**: Implementer (Codex) must NEVER run `git add` or `git commit`. Leave changes uncommitted in the working tree for orchestrator review.

## Gate Commands
Run the local unit test command specified in each brief (using the project's active Python test runner). All tests for the module under implementation must pass cleanly before finishing.
