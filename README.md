<div align="center">

# Nuxel

**A Canonical, Language-Native 3D World Representation that Compiles Directly into Physics Engines**

[![License: MIT](https://img.shields.io/badge/License-MIT-0284c7.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-38bdf8.svg)](pyproject.toml)
[![MuJoCo 4.1](https://img.shields.io/badge/Physics-MuJoCo%204.1-0d9488.svg)](nuxel/bridges/mujoco_bridge.py)
[![Ecosystem](https://img.shields.io/badge/Bridges-MJCF%20%7C%20URDF%20%7C%20GLB%20%7C%20Blender-34d399.svg)](nuxel/bridges/)
[![Project Page](https://img.shields.io/badge/Project%20Page-docs%2Findex.html-f472b6.svg)](docs/index.html)
[![中文文档](https://img.shields.io/badge/%E6%96%87%E6%A1%A3-%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-fbbf24.svg)](README_CN.md)

</div>

---

**Nuxel** (*NUK-sel*, from Latin *nux* "solid core" + *element*) is a compact, canonical, language-native 3D world representation built for **Physical AI and Embodied Intelligence**. Instead of representing 3D scenes as millions of unstructured points, triangles, or visual splats that foundation models cannot edit and physics engines cannot simulate, Nuxel compiles solid geometry, CSG hollow cavities, uncertainty-aware material beliefs, and articulated joints into **~314 canonical decimal tokens**—generatable directly from RGB by VLMs and executable straight in **MuJoCo, URDF, GLB, and Blender**.

<div align="center">
  <img src="docs/assets/hero1_vision_to_physics.gif" width="96%" alt="Dual-View RGB to Nuxel Tokens to Live MuJoCo Physics" />
  <br/>
  <em>Authentic Qwen3-VL-4B (N=9.6k) dual-view RGB prediction &rarr; Canonical Nuxel tokens &rarr; Live MuJoCo 4.1.0 physics rollout.</em>
  <br/><br/>
  <img src="docs/assets/embodied_anti_collapse_stack_compare.gif" width="96%" alt="7-DoF Panda-Style Arm Anti-Collapse Mental Rollout" />
  <br/>
  <em>Custom 7-DoF Panda-style arm in MuJoCo 4.1.0: Geometry-Only heuristic collapses the stacked fragile cup (left), while Nuxel's mental MuJoCo rollout unstacks safely first (right).</em>
</div>

---

## Why Nuxel?

Traditional 3D representations were designed for rendering pixels, not for physical interaction or foundation-model reasoning:

| Physical AI Requirement | Point Cloud | Triangle Mesh | NeRF | 3DGS | **Nuxel v1.0** |
|---|:---:|:---:|:---:|:---:|:---:|
| Exact Inside / Outside Solid SDF | No | Watertight only | Density proxy | No | **Exact Analytical** |
| Hollow Interior & CSG Cavities | Surface only | Manual CAD | No | Surface blobs | **Native (`sign = -1`)** |
| Per-Object Mass / Friction / Yield Beliefs | No | No | No | No | **Gaussian `(mean, std)`** |
| Articulated Joints (Prismatic / Revolute) | No | No | No | No | **Inline Spatial-Anchor (`J`)** |
| Direct MuJoCo / URDF / GLB / Blender Bridges | No | Convex decomp | No | No | **1-Line Native Compilers** |
| Direct VLM/LLM Generation & Scaling | Too many pts | 10k+ faces | MLP weights | 100k+ splats | **~314 BPE Tokens ($R^2=0.98$)** |

---

## 3-Line Quickstart

```bash
pip install -e ".[sim,playground]"
```

### Python SDK
```python
from pathlib import Path
import nuxel

world = nuxel.demo_world("stack")                              # or world, raw = nuxel.from_images("v1.png", "v2.png", adapter_path="...")
lunar = world.edit("fragile_cup", friction=0.08).edit(gravity=1.62)
print(lunar.to_tokens(codec="full_decimal_anchored"))          # canonical v1.0 inline-anchored Nuxel tokens
lunar.export_mesh("lunar_stack.glb")                           # export to .glb / .obj / .stl
Path("lunar_stack.urdf").write_text(lunar.to_urdf())           # export to ROS / Isaac / PyBullet URDF
res = lunar.simulate(duration_s=0.8, video_path="rollout.mp4") # real MuJoCo 4.1.0 physics rollout
```

### CLI & Interactive Web Playground
```bash
# Inspect, convert, and simulate straight from the terminal
nuxel demo --scene drawer --sim --export-glb drawer.glb --export-urdf drawer.urdf
nuxel convert drawer.urdf --to mjcf -o drawer.xml
nuxel inspect drawer.urdf

# Launch the interactive Gradio Playground (live physics sliders + 7-DoF Franka Panda lab)
nuxel playground --port 7860
```

---

## Verified Highlights

### 1. 7-DoF Panda-Style Arm Closed-Loop Manipulation (`480 Real MuJoCo 4.1.0 Trials`)

Evaluated across **4 physics-critical tasks × 30 randomized seeds × 4 methods** using a custom Panda-style 7-DoF MuJoCo arm (solid palm + finger pads, `136 mm` jaw stroke, Coulomb friction cones, yield-capped clamping force bound, and live `mj_contactForce > yield_force` crush events). Alongside Exact Nuxel (`88.3%`), we evaluate **`Nuxel v1.0 (+3.9mm Synth Noise)`** (`92.5%`; synthetic Gaussian perception perturbation with `3.90 mm` mean 3D error on primary targets, `3.79 mm` across all 180 dynamic bodies—note that the difference vs Exact is non-significant, two-sided exact McNemar $p = 0.0625$, due to 5 transient contact-spike shifts). Note: Mental MuJoCo rollout is active specifically on Task 1 (`Anti-Collapse Stack Pick`); on Tasks 2–4, `No Mental Rollout` uses Nuxel materials + `JointEdge` identically to Exact, isolating material/joint value against the fixed-grip/vertical-lift `Geometry-Only` heuristic baseline:

| Task (`N = 30 seeds/task`) | Geometry-Only (Heuristic) | No Mental Rollout (Mat + Joint) | Nuxel v1.0 (Exact) | **Nuxel v1.0 (+3.9mm Synth Noise)** |
|---|---:|---:|---:|---:|
| **Anti-Collapse Stack Pick** *(Mental Rollout)* | 30.0% | 30.0% | 93.3% | **96.7%** |
| **Cross-Physics Transport** *(Lunar / Mars / Icy / High-G)* | 10.0% | 73.3% | 73.3% | **80.0%** |
| **Hollow Fragile vs Heavy Solid Grasp** *(Yield Force Bound)* | 16.7% | 93.3% | 93.3% | **96.7%** |
| **Articulated Drawer Opening** *(JointEdge + Compliance)* | 0.0% | 93.3% | 93.3% | **96.7%** |
| **Overall (120 real trials / method)** | **14.2%** *(45.0% crush)* | **72.5%** *(27.5% crush)* | **88.3%** *(11.7% crush)* | **92.5%** *(7.5% crush)* |

<div align="center">
  <img src="docs/assets/fig21_nuxel_v10_embodied_7dof.png" width="94%" alt="7-DoF Franka Panda Benchmark Summary" />
</div>

### 2. Single-GPU Scaling Law Study (`30 Checkpoints · 4 Axes · 207.8M Tokens`)

Audited across two independent adversarial rounds (zero-leakage SHA-256 verification, 100% valid sample coverage, Holm–Bonferroni FWER $\alpha = 0.05$, 5/6 pre-registered hypotheses confirmed):

| Finding | Key Evidence (`Qwen3-VL`, lossless `bfloat16`, single RTX 4090) |
|---|---|
| **Dual-View RGB &rarr; Nuxel Power Law (`H5`)** | Scaling `N = 1.2k -> 9.6k` drives `MM-Hard-100` 3D PosMAE from **`36.36 -> 2.58 mm`** ($\alpha=1.31, R^2=0.980$), visual joint success **`10% -> 100%`**, strict mm physics **`0% -> 63%`** (same 4B model architecture across all $N$). |
| **Canonicalization Multiplies Efficiency (`H1, H6`)** | Cluttered `K = 6` multi-object success: **`97.0%` Canon vs `2.0%` Non-Canon** (`+95.0 pp`). Text `Noisy15`: `95.0% vs 74.0%` (right-censored sample efficiency lower bounds: **`>5.20×`** at `90%` and **`>9.0×`** at `80%`). |
| **Decimal Tokens vs Discrete Codebook (`H2`)** | `UnseenIrregDx` OOD physics: **`93.0%` FullDecimal** (matching the `93/100` observed-quotient Bayes Oracle ceiling; raw GT `99/100`, FullDecimal GT `97/100`) vs **`0.0%` Opaque10** (OOD inverse scaling: `val_ood_nll 0.285 -> 0.473`). |
| **v1.0 Inline Spatial-Anchor Joints (`full_decimal_anchored`)** | Protocol upgrade verified by codec/idempotence tests (`K = 1..10`) replacing ordinal `EJ` indices (which caused v0.7's `K = 8` `body_pair_mismatch` cliff `97% -> 15%`) with local parent-root anchors (`J 0 px py pz ...`); GPU retraining (`v10_4B_mo_anchored_N4000`) is staged and awaiting an idle GPU (empirical K=8 retraining numbers not yet claimed). |

---

## Honest Limitations & v2 Roadmap

We deliberately report our real failure boundaries alongside our results:

1. **Synthetic Vision & Sim-Only Scope**: Visual perception weights were trained on calibrated Blender 5.0.1 Cycles renders and validated in MuJoCo 4.1.0; real-camera domain randomization and physical robot hardware deployment are v2 goals.
2. **448×448 Sub-3mm Thin-Wall Limit**: At `~2.23 mm/px`, even 8× more dual-view data reaches `0.0%` strict (`<3 mm`) wall-thickness recovery (`8 vs 13 mm`) due to the pixel Nyquist floor; high-res local crops or active tactile probing are required.
3. **4B Compute-Performance Sweet Spot vs Fixed-LR 8B**: Under a fixed 1-epoch `lr=2e-4` LoRA recipe, `8B` won strongly on hard division (`UnseenIrregDx Exact`: `80% vs 69%`), failed FWER significance on pre-registered `H4` (**`8B 49% vs 2B 38%`**, Holm $p=0.0895$), and trailed `4B` on `Noisy15 Exact` (`49% vs 57%`) and multimodal PosMAE (`9.43 vs 4.34 mm`). Per-scale LR tuning remains open.
4. **Rigid + CSG + Articulated Core & Lossy Bridges**: v1.0 targets rigid solids, CSG cavities (numerical grid-carved inertia/CoM in MuJoCo & Blender exact Booleans, while MuJoCo collision geoms remain closed outer envelopes), and axis-aligned articulated joints `(0, lim_hi)` with body-origin anchors. Deformable cloth, foliage/hair, and high-frequency surface relief are on the v2 roadmap.

---

## Repository Structure

```text
nuxel/
├── nuxel/                 # Core pip-installable SDK (primitives, field, canonical, tokenizer, sdk, cli, playground)
│   ├── bridges/           # Native compilers: MuJoCo MJCF, URDF (bidirectional), GLB/OBJ/STL Mesh, Blender 5
│   └── embodied/          # Self-contained 7-DoF Franka Panda MuJoCo arm, DLS-IK & 4-task closed-loop benchmark
├── benchmarks/nuxel_bench/# Clean Nuxel-Bench v1.0 evaluation facade
├── docs/                  # Interactive GitHub Pages showcase (docs/index.html) & design specs
├── experiments/           # Reproducible training, evaluation, and video rendering scripts
├── scripts/               # v1.0 HuggingFace release bundler & model server
├── tests/                 # Full unit & physics regression test suite (pytest)
└── app.py                 # One-click HuggingFace Spaces Gradio entrypoint
```

## Citation

```bibtex
@misc{nuxel2026,
  title  = {Nuxel: A Canonical, Language-Native 3D World Representation for Physical AI},
  author = {Nuxel Contributors},
  year   = {2026},
  note   = {v1.0 Open-Source Release}
}
```
