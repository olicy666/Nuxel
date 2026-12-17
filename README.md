<div align="center">

# Nuxel

**Appearance Belongs to 3DGS. Simulation Belongs to MuJoCo.<br/>Nuxel Is the 300-Token Physical Brain in Between.**

[![License: MIT](https://img.shields.io/badge/License-MIT-0284c7.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-38bdf8.svg)](pyproject.toml)
[![MuJoCo 4.1](https://img.shields.io/badge/Physics-MuJoCo%204.1-0d9488.svg)](nuxel/bridges/mujoco_bridge.py)
[![Bench-Speed](https://img.shields.io/badge/Speed-224%20Rollouts%2Fs%20%7C%201526x%20Smaller-14b8a6.svg)](experiments/run_v10_speed_benchmark.py)
[![Project Page](https://img.shields.io/badge/Project%20Page-docs%2Findex.html-f472b6.svg)](docs/index.html)
[![中文文档](https://img.shields.io/badge/%E6%96%87%E6%A1%A3-%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-fbbf24.svg)](README_CN.md)

</div>

---

**Why does Physical AI need a new 3D intermediate representation?**

- **3DGS / Point Clouds / Meshes** render photorealistic pixels, but carry **zero physical brain** (no mass, friction, yield limits, or joints) and cost **134×–1,526× more bytes** than an LLM can directly generate.
- **URDF / MJCF / USD** simulate accurately, but are **verbose (`2.88×` more tokens), non-canonical**, and lack native CSG hollow cavities, yield-limit fracture bounds, or uncertainty beliefs—making end-to-end `RGB → VLM → World` learning brittle.
- **Discrete 3D / VLA Bin Tokenizers** look LLM-friendly, yet our scaling law proves they suffer **OOD inverse scaling (`0.0%` held-out physics generalization)**.

**Nuxel** (*nux* "solid core" + *element*) bridges that exact gap: a **canonical, continuous-decimal ~311-token physical world IR** (100-world OOD mean) that a **4B VLM** generates directly from 2 RGB images to **`2.58 mm` MAE (`1.50 mm` median)**, queries analytical CSG contact SDFs **`311×–1,250×` faster** than Trimesh's pure-Python/Rtree BVH, runs MuJoCo `4.1.0` 7-DoF `0.5 s` rollouts at **`112×` real-time (`224` rollouts/s on 1 CPU thread)**, and exports bidirectionally to **URDF, GLB, and Blender**.

<div align="center">
  <img src="docs/assets/hero3_xray_physical_brain.gif" width="96%" alt="Photorealistic Cycles X-Ray Physical Brain and 7-DoF Anti-Collapse Demo" />
  <br/>
  <em><strong>Appearance = Photorealistic Cycles PBR Skin · Physical Brain = 441-Token Nuxel Core (476 Bytes).</strong><br/>Curated representative simulation (MuJoCo 4.1.0, seed 13): live X-Ray reveals hollow CSG cavity, mass, friction, and yield limit; Geometry-Only rips the steel base and topples the fragile terracotta mug 90.0&deg; (364.5 N impact crush, left), while Nuxel's 52 ms standalone mental rollout unstacks safely first (0.0&deg; tilt, 5.8 N peak grip &lt; 10.7 N yield, 0 crush, right).</em>
</div>

---

## The 4-Camp Showdown: Where Nuxel Uniquely Wins

Nuxel does not try to replace 3DGS for photorealistic rendering or replace full CAD engines—it is the **compact canonical physical world layer** connecting foundation models to physics simulators:

| Physical AI Requirement | 3DGS / PointCloud / Mesh | URDF / MJCF XML | Discrete 3D / VLA Bins | **Nuxel v1.0** |
|---|:---:|:---:|:---:|:---:|
| **World Payload Footprint** *(4-scene mean, `full_decimal`)* | 68.9–784.0 KiB *(134–1,526×; SH0 layout)* | 2.0–3.2 KiB *(3.8–6.3×)* | ~0.5 KiB | **526 B (`1.0×`; v1.0 anchored 528 B)** |
| **LLM Token Cost** *(Exact Qwen3-VL BPE, 100 OOD worlds)* | Cannot fit VLM context | 895 BPE *(2.88×, primitive exporter)* | ~259 BPE *(v0.6.1)* | **311 BPE (`1.0×`)** |
| **Hollow CSG Cavities + Yield + Uncertainty Beliefs** | ❌ Geometry skin only | ❌ Primitive export drops `47/47` cavities | Partial | **✅ Native (`sign=-1`, `μ±σ`, `F_yield`)** |
| **Hollow-Cup Contact SDF + Normal** *(4,096 pts, 1 CPU thread)* | 17.2 ms *(3DGS proxy 30% cav)* · **0.97–3.88 s** *(Trimesh BVH)* | ❌ No native SDF | ❌ Needs decode | **3.10 ms (`311×–1,250×` faster than Trimesh BVH; 8-iter KKT 15.0 ms)** |
| **MuJoCo 4.1.0 7-DoF 0.5 s Rollout** *(250 steps, 1 CPU thread)* | 7.76–9.48 ms *(Mesh / 17-part hollow)* | Depends on primitive vs mesh geoms | — | **4.46 ms (`112.1×` real-time · `224 rollouts/s`, `1.74×–2.13×` faster)** |
| **End-to-End `2×RGB → 3D World` via 4B VLM** | ❌ Multi-stage pipeline | ❌ Non-canonical XML | ❌ Collapses OOD (`0%`) | **✅ `2.58 mm` MAE (`1.50 mm` med, 1 forward pass)** |
| **OOD Physics Law Extrapolation** *(Unseen `g`, `m`, `μ`, `k`)* | ❌ No physics | ❌ Static hand-authored | ❌ **`0.0%`** *(inverse scaling)* | **✅ `93.0%–95.0%`** *(matches 93/100 Bayes Oracle)* |

---

## Verified Speed & Compression (`Bench-Speed` · 1 CPU Thread + MuJoCo `4.1.0`)

Measured on Linux x86\_64 (Python `3.11.16`, MuJoCo `4.1.0`, Trimesh `4.5.1`, exact Qwen3-VL-4B BPE tokenizer, `CUDA_VISIBLE_DEVICES=""`, `OMP/OPENBLAS/MKL_NUM_THREADS=1`):

<div align="center">
  <img src="docs/assets/fig22_nuxel_v10_speed_footprint.png" width="96%" alt="Nuxel v10 Bench-Speed: Footprint, Contact SDF, MuJoCo Rollout, and E2E Cold-Compile Loop" />
</div>

- **134×–1,526× Smaller Payload**: On the 4-scene suite, `full_decimal` averages **`526 B`** (`489 BPE`; v1.0 `full_decimal_anchored`: `528 B` / `491 BPE`), vs **`3.2 KiB` / `1,381 BPE` (`2.82×`)** for our URDF exporter (`2.88×` across 100 real OOD worlds in `val_mm_ood_200.jsonl`: **`894.7 vs 310.7 BPE`**, while primitive URDF export drops `47/47` hollow bodies and lacks native yield/uncertainty tags), **`68.9–270.8 KiB`** for GLB meshes, **`336.0 KiB`** for 4k point clouds, and **`784.0 KiB`** for a minimal SH0 3DGS parameter-layout estimate (`4,096 × 14` float32s/body). *(Note: simplified `BlenderCodeRep` is `261 BPE` on 100 OOD worlds only because it omits uncertainty, yield, damping, and subtractive CSG cavities.)*
- **311×–1,250× Faster Hollow Contact SDF + Normal Queries vs Trimesh BVH**: On a watertight open-top hollow ceramic cup (`4,096` stratified 3D queries), Nuxel's analytic CSG SDF runs in **`3.10 ms`** (`0.00 ms` build, `100.0%` inside/outside & cavity sign match vs analytic CSG reference)—vs **`14.96 ms`** for 8-iteration KKT Euclidean refinement, **`7.84 ms`** (`+1.16 ms` build) for 4k PointCloud `cKDTree`, **`17.24 ms`** for a 1.2k surface-sampled 3DGS density proxy (`29.7%` cavity acc), and **`965.9–3,876.4 ms`** for Trimesh's pure-Python/Rtree BVH (`on_surface + contains`, **`1,152` / `4,352`** triangles; optimized C++ BVH engines are faster than Trimesh).
- **1.69×–2.36× Faster MuJoCo `4.1.0` Rollouts (Final Equilibrium Position Diff `0.04–1.40 mm`)**:
  - **7-DoF Panda-Style Scene (`250` passive `mj_step`s = `0.5 s`)**: **`4.46 ms` (`112.1×` real-time, `224 rollouts/s` on 1 CPU thread)** vs `7.76 ms` (`1.74×` slower) for a hand-constructed 17-part hollow cup + medium meshes, `8.45 ms` (`1.89×` slower) for single-hull meshes, and `9.48 ms` (`2.13×` slower) for dense 17-part hollow meshes (`fragile_cup` & `target_block` final pos diff `0.04–0.12 mm`; note 17-part models an open hollow collision cavity while Nuxel & single-hull use closed outer envelopes).
  - **Cluttered 6-Object Tabletop (`250` steps)**: **`7.01 ms` (`71.3×` RTF)** & **`29.6 ms`** inline XML compile vs `11.88–16.52 ms` (`1.69×–2.36×` slower) & `37.6–62.1 ms` inline XML compile (`up to 2.10×` slower; binary STL compile avoids XML text parsing overhead; final pos diff `1.39–1.40 mm`).
- **Directly Measured Single-Thread E2E Cold-Compile Loop (`82.9 ms` = `12.1 Hz`)**: Timed end-to-end in a single bracket on the 6-object scene—Parse + Canonicalize + Online MuJoCo Compile + 4-Candidate MPC Force Rollout with yield-penalized argmin selection + Online Bayesian Calibration (perturbed obs) & CBF Safe Probe—running entirely on **1 CPU thread with zero GPU** (distinct from pre-compiled `224 rollouts/s` passive `mj_step` throughput).

---

## 3-Line Quickstart

```bash
pip install -e ".[sim,playground]"
```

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

```bash
# CLI: instant demo, format conversion & interactive Web Playground
nuxel demo --scene drawer --sim --export-glb drawer.glb --export-urdf drawer.urdf
nuxel convert drawer.urdf --to mjcf -o drawer.xml
nuxel playground --port 7860
```

---

## Verified Embodied & Scaling Law Benchmarks

### 1. 7-DoF Panda-Style Arm Closed-Loop Manipulation (`480 Real MuJoCo 4.1.0 Trials`)

Evaluated across **4 physics-critical tasks × 30 randomized seeds × 4 methods** using a custom Panda-style 7-DoF MuJoCo arm (solid palm + finger pads, `136 mm` jaw stroke, Coulomb friction cones, yield-capped clamping force bound, and live `mj_contactForce > yield_force` crush detection). Alongside Exact Nuxel (`88.3%`), we evaluate **`Nuxel v1.0 (+3.9mm Synth Noise)`** (`92.5%`; synthetic Gaussian perception perturbation with `3.90 mm` mean 3D error on primary targets, `3.79 mm` across all 180 dynamic bodies—difference vs Exact is non-significant, two-sided exact McNemar $p = 0.0625$):

| Task (`N = 30 seeds/task`) | Geometry-Only (Heuristic) | No Mental Rollout (Mat + Joint) | Nuxel v1.0 (Exact) | **Nuxel v1.0 (+3.9mm Synth Noise)** |
|---|---:|---:|---:|---:|
| **Anti-Collapse Stack Pick** *(Mental Rollout)* | 30.0% | 30.0% | 93.3% | **96.7%** |
| **Cross-Physics Transport** *(Lunar / Mars / Icy / High-G)* | 10.0% | 73.3% | 73.3% | **80.0%** |
| **Hollow Fragile vs Heavy Solid Grasp** *(Yield Force Bound)* | 16.7% | 93.3% | 93.3% | **96.7%** |
| **Articulated Drawer Opening** *(JointEdge + Compliance)* | 0.0% | 93.3% | 93.3% | **96.7%** |
| **Overall (120 real trials / method)** | **14.2%** *(45.0% crush)* | **72.5%** *(27.5% crush)* | **88.3%** *(11.7% crush)* | **92.5%** *(7.5% crush)* |

<div align="center">
  <img src="docs/assets/fig21_nuxel_v10_embodied_7dof.png" width="94%" alt="7-DoF Panda-Style Arm Benchmark Summary" />
</div>

### 2. Single-GPU Scaling Law Study (`30 Checkpoints · 4 Axes · 207.8M Tokens`)

Audited across independent adversarial rounds (zero-leakage SHA-256 verification, 100% valid sample coverage, Holm–Bonferroni FWER $\alpha = 0.05$, 5/6 pre-registered hypotheses confirmed):

| Finding | Key Evidence (`Qwen3-VL`, lossless `bfloat16`, single RTX 4090) |
|---|---|
| **Dual-View RGB &rarr; Nuxel Power Law (`H5`)** | Scaling `N = 1.2k -> 9.6k` drives `MM-Hard-100` 3D PosMAE from **`36.36 -> 2.58 mm`** (`1.50 mm` median, $\alpha=1.31, R^2=0.980$), visual joint success **`10% -> 100%`**, strict mm physics **`0% -> 63%`** (identical 4B architecture). |
| **Canonicalization Multiplies Efficiency (`H1, H6`)** | Cluttered `K = 6` multi-object success: **`97.0%` Canon vs `2.0%` Non-Canon** (`+95.0 pp`). Text `Noisy15`: `95.0% vs 74.0%` (right-censored sample efficiency lower bounds: **`>5.20×`** at `90%`, **`>9.0×`** at `80%`). |
| **Decimal Tokens vs Discrete Codebook (`H2`)** | `UnseenIrregDx` OOD physics: **`93.0%` FullDecimal** (matching the `93/100` observed-quotient Bayes Oracle ceiling; raw GT `99/100`, FullDecimal GT `97/100`) vs **`0.0%` Opaque10** (OOD inverse scaling: `val_ood_nll 0.285 -> 0.473`). |
| **Training Throughput vs CompactJSON** | Identical accuracy to canonical CompactJSON while training **`1.43×–1.56×` faster** (`81.1 min vs 115.7 min` at `N=10.8k`). |
| **v1.0 Inline Spatial-Anchor Joints (`full_decimal_anchored`)** | Protocol upgrade verified by codec/idempotence tests (`K = 1..10`) replacing ordinal `EJ` indices with local parent-root anchors (`J 0 px py pz ...`); GPU retraining (`run_v10_milestone1.py`) and end-to-end `RGB -> URDF vs Nuxel` training (`run_v10_urdf_head2head.py`) are staged awaiting a free GPU (no retrained GPU numbers claimed yet). |

---

## Honest Limitations & v2 Roadmap

We publish our real failure boundaries alongside our results:

1. **Synthetic Vision & Sim-Only Scope**: Visual perception weights were trained on calibrated Blender 5.0.1 Cycles renders and validated in MuJoCo 4.1.0; real-camera domain randomization and physical robot hardware deployment are v2 goals.
2. **`448×448` Sub-3mm Thin-Wall Limit**: At `~2.23 mm/px`, even 8× more dual-view data reaches `0.0%` strict (`<3 mm`) wall-thickness recovery (`8 vs 13 mm`) due to the pixel Nyquist floor; high-res local crops or active tactile probing are required.
3. **4B Sweet Spot vs Fixed-LR 8B**: Under a fixed 1-epoch `lr=2e-4` LoRA recipe, `8B` won strongly on hard division (`UnseenIrregDx Exact`: `80% vs 69%`), failed FWER significance on pre-registered `H4` (**`8B 49% vs 2B 38%`**, Holm $p=0.0895$), and trailed `4B` on `Noisy15 Exact` (`49% vs 57%`) and multimodal PosMAE (`9.43 vs 4.34 mm`). Per-scale LR tuning remains open.
4. **Rigid + CSG + Articulated Core & GPU Head-to-Head Staged**: v1.0 targets rigid solids, CSG cavities (numerical grid-carved inertia/CoM in MuJoCo & Blender exact Booleans; MuJoCo collision geoms remain closed outer envelopes), and axis-aligned articulated joints. Deformable cloth/foliage belong to v2; GPU wall-clock decode latency and `RGB -> URDF vs Nuxel` retraining are ready in [`experiments/run_v10_urdf_head2head.py`](experiments/run_v10_urdf_head2head.py) once a lab GPU is idle.

---

## Repository Structure

```text
nuxel/
├── nuxel/                 # Core pip-installable SDK (primitives, field, canonical, tokenizer, sdk, cli, playground)
│   ├── bridges/           # Native compilers: MuJoCo MJCF, URDF (bidirectional), GLB/OBJ/STL Mesh, Blender 5
│   └── embodied/          # Self-contained 7-DoF Panda-style MuJoCo arm, DLS-IK & 4-task closed-loop benchmark
├── benchmarks/nuxel_bench/# Clean Nuxel-Bench v1.0 evaluation facade
├── docs/                  # Interactive GitHub Pages showcase (docs/index.html) & H.264 showcase assets
├── experiments/           # Reproducible scaling, embodied, Bench-Speed, Cycles X-Ray & URDF head-to-head scripts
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
