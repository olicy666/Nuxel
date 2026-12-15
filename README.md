# Nuxel

**Nuxel** (*NUK-sel*, from Latin *nux* "solid core" + *element*) is a compact, differentiable, solid mechanical 3D representation and canonical intermediate language (**NuxIR**) built natively for Physical AI, robotics simulation, and foundation models.

> *Note: Formerly developed under the working codename `Physel-3D` / `PhysIR` (v0.1–v0.6.1). All historical frozen benchmark archives (`results_v03`–`results_v06_1_*`) remain backward-compatible with `nuxel`.*

## Core Capabilities
- **Analytical Solid Primitives + CSG Cavities (`nuxel.primitives`)**: Represent solid and hollow mechanical objects with ~1.4 superquadric `Nuxel` primitives per object (`sign = +1 / -1`), exact smooth SDF/normals, and `2.53 mm` surface RMSE (Bench 1, `N=100`).
- **Uncertainty-Aware Material Beliefs & Safe Active Probing (`nuxel.dynamics`)**: Per-primitive Gaussian `(mean, std)` beliefs over mass, friction, stiffness, damping, and yield force, paired with CBF safe probing (`30.0% -> 2.0%` crush reduction, `100%` ultra-fragile abstention) and 2-site SWAP anomaly isolation (Bench 2, `N=100`).
- **Dimensionless Cross-Gravity / Cross-Scale Invariance (`nuxel.field`)**: Explicit `PhysicsField` with Buckingham-Pi scaling achieving `100.0%` clean cross-gravity/scale transfer vs `24.0%` Earth-hardcoded baseline (Bench 3, `N=100`).
- **Canonical Scaling & Decimal Tokenization (`nuxel.canonical`, `nuxel.tokenizer`)**: Closest-to-Identity geodesic canonicalization (`2,000/2,000` invariance, Bench 5) + `FullDecimal` codec (`314.38` Qwen3-VL BPE tokens/world, `3.42×` vs YAML, `100%` MuJoCo stability, Bench 6) resolving discrete bin-snapping (`91.7–93.0%` vs `0.0%` Opaque10 on noisy OOD arithmetic & `95.4%` CF-80, Bench 11; `84.0%` dynamic / `50.7%` full-vis RGB-to-Nuxel & `96.0%` bijective RGB-Shuffle grounding, Bench 12).
- **Three-Way Ecosystem Bridges (`nuxel.bridges`)**: Direct compilation to **MuJoCo 4.1.0 XML**, **Blender 5.0.1 Cycles Python scripts** (exact CSG Boolean meshes), decoupled visual skins, and closed-loop LLM decision protocols (Bench 4, `N=100`).

## Quick Start
```bash
pip install -e ".[dev]"
PYTHONPATH=. pytest -W error::RuntimeWarning -vv
```

```python
from nuxel import Nuxel, NuxelBody, NuxelWorld, PhysicsField, encode_world_codec

body = NuxelBody("cup", "rigid", [
    Nuxel("outer", [0, 0, 0.055], [1, 0, 0, 0], [0.045, 0.045, 0.055], [0.14, 1.0], sign=+1),
    Nuxel("cavity", [0, 0, 0.068], [1, 0, 0, 0], [0.035, 0.035, 0.056], [0.14, 1.0], sign=-1),
])
world = NuxelWorld(field=PhysicsField(gravity_mps2=(0, 0, -1.62)), bodies=[body])
print(world.to_nuxir("yaml"))
print(encode_world_codec(world, "full_decimal"))
```
