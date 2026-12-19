<div align="center">

# Nuxel v2.0

**The Interaction-Native 3D World Representation for Physical AI**<br/>
*Appearance Belongs to 3DGS. Simulation Belongs to MuJoCo. Nuxel Is the 334-Byte, Active-Probing Physical Brain in Between.*

[![License: MIT](https://img.shields.io/badge/License-MIT-0284c7.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-38bdf8.svg)](pyproject.toml)
[![MuJoCo 4.1](https://img.shields.io/badge/Physics-MuJoCo%204.1-0d9488.svg)](nuxel/bridges/mujoco_bridge.py)
[![Bench-Interact v2.13](https://img.shields.io/badge/Bench--Interact-100%25%20Safe%20%7C%20334%20B%20%7C%200%20Sidecars-059669.svg)](experiments/run_v20_bench_interact.py)
[![Audit](https://img.shields.io/badge/Tests-93%2F93%20Linux%20Pass%20%7C%20Astra%20R17%20APPROVE-10b981.svg)](tests/test_v20_interaction_native.py)
[![Project Page](https://img.shields.io/badge/Project%20Page-docs%2Findex.html-f472b6.svg)](docs/index.html)
[![中文文档](https://img.shields.io/badge/%E6%96%87%E6%A1%A3-%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-fbbf24.svg)](README_CN.md)

</div>

---

**Why does Physical AI need a new 3D intermediate representation?**

- **3DGS / Point Clouds / Meshes** render photorealistic pixels, but carry **zero physical brain** (no mass, friction, yield limits, or joints) and cost **134×–1,526× more bytes** than an LLM can directly generate.
- **URDF / MJCF / USD** simulate accurately, but our URDF pipeline is **verbose (`2.76×–2.88×` more tokens, `3.65×` slower `bs=1` fixed-length decode)**, non-canonical, and our primitive URDF exporter omits CSG hollow cavities (`47/47`), yield limits, and uncertainty beliefs—in our initial `N=2,400` pipeline comparison, the URDF arm trailed Nuxel by **`-28 to -30 pp`** on the URDF-native subset *(note: URDF used a shorter system prompt; neutral-prompt re-run staged)*.
- **Discrete 3D / VLA Bin Tokenizers** look LLM-friendly, yet our scaling law proves they suffer **OOD inverse scaling (`0.0%` held-out physics generalization)**.

**Nuxel** (*nux* "solid core" + *element*) bridges that exact gap: a **canonical, continuous-decimal ~311-token physical world IR** (100-world OOD mean) that a **4B VLM** generates autoregressively from 2 RGB images to **`2.44 mm` MAE** (`v1.0.2` consolidated; `2.58 mm` v0.7 endpoint, **`100.0%` `RGB-Shuffle` tracking**), extrapolates zero-shot on **text-input `K=8` worlds to `89.0%` (`96.0%` SI)** via inline spatial-anchor joints, queries analytical CSG contact SDFs **`311×–1,250×` faster** than Trimesh's pure-Python/Rtree BVH, runs MuJoCo `4.1.0` 7-DoF `0.5 s` rollouts at **`112×` real-time (`224` rollouts/s on 1 CPU thread)**, and exports bidirectionally to **URDF, GLB, and Blender**.

<div align="center">
  <img src="docs/assets/hero3_xray_physical_brain.gif" width="96%" alt="Photorealistic Cycles X-Ray Physical Brain and 7-DoF Anti-Collapse Demo" />
  <br/>
  <em><strong>Appearance = Photorealistic Cycles PBR Skin · Physical Brain = 441-Token Nuxel Core (476 Bytes).</strong><br/>Curated representative simulation (MuJoCo 4.1.0, seed 13): live X-Ray reveals hollow CSG cavity, mass, friction, and yield limit; Geometry-Only rips the steel base and topples the fragile terracotta mug 90.0&deg; (364.5 N impact crush, left), while Nuxel's 52 ms standalone mental rollout unstacks safely first (0.0&deg; tilt, 5.8 N peak grip &lt; 10.7 N yield, 0 crush, right).</em>
</div>

---

## New in Nuxel v2.0: Interaction-Native 3D World Representation

Vision alone can never observe hidden mass distribution, internal cavities, wall stiffness, yield limits, hinge pivots, restitution, or local oil patches. **Nuxel v2.0** makes physical interaction a first-class citizen of the 3D representation itself—**with zero regression on v1.0.2 compatibility (`16/16` legacy golden scenes match byte-for-byte with `0` extra lines)**:

- **4-Class Property Observability Taxonomy (`nuxel/interact.py`)**: Explicitly separates what vision can initialize (`C0`: shape, pose, Barr taper/bend `D`, tentative hollow cavities) from what requires safe interaction (`C1`: passive tactile stiffness/cavity pinch; `C2`: dynamic/kinematic probing for eccentric CoM, mass, friction, and hinge/slider joints `JP`; `C3`: event-driven restitution `M` and local surface friction patches `SP`).
- **True-Hollow MuJoCo Collision + Barr Deformations + Elliptic Low-Friction Stability (`nuxel/bridges/mujoco_bridge.py`, `blender_bridge.py`)**: Open-top CSG vessels now compile into true multi-wall collision geoms (`__nuxel_hw*`, allowing real objects to rest *inside* tapered/bent mugs and nested hinged chests) at only **`-3.39%` throughput overhead (`61,333.3 steps/s` = `122.7×` real-time vs `63,485.8 steps/s` closed envelope)**, with explicit `cone="elliptic"`, `condim="1"` zero-friction handling, and overdamped ultra-low-friction contact stability down to $\mu = 0.0$.
- **CBF-Guarded Active Probing → Verified Replayable `TokenPatch` (`nuxel/interact.py`, `nuxel/tokenizer.py`)**: `plan_safe_probe` → `execute_probe_in_mujoco` (step-0 pre-settle + active + `2.5 s` post-push coast safety monitoring) → `ingest_interaction` → `apply_unified_token_patch` updates the canonical token stream in place (`224 B` median patch, `0` external sidecars) while **provably preserving conservative lower bounds** across encode/decode via Knaster–Tarski complete fixed-point rounding and isolated canonical `Decimal` precision (`93/93` Linux pytest PASS, **Astra High Round 17 `APPROVE` — 0 P0 / 0 P1 / 0 P2**).

<div align="center">
  <img src="docs/assets/fig25_nuxel_v20_blender_showcase.png" width="96%" alt="Nuxel v2.0 Blender 5.0.1 Cycles Showcase: Tapered Bent Hollow Mug, 2-Hop Hinged Chest, Eccentric CoM X-Ray" />
  <br/>
  <em><strong>Nuxel v2.0 Geometry &amp; Internal Structure (Blender 5.0.1 Cycles):</strong> (1) Barr-tapered, bent-handle hollow ceramic mug holding a glossy marble inside its true open cavity; (2) 2-hop nested hinged wooden chest rotating around its discovered revolute pin; (3) translucent X-Ray box exposing hidden eccentric ballast and shifted center of mass (+62 mm).</em>
</div>

### Bench-Interact v2.13 (`N = 96` Worlds/Arm × 2 Tracks = `768` Real MuJoCo `4.1.0` Episodes)

Evaluated on Linux x86\_64 (MuJoCo `4.1.0`, CPU-only, `CUDA_VISIBLE_DEVICES=""`) across four visually ambiguous physical tasks (**T1** 4-quadrant hollow/solid fragile/stiff vessels, **T2** eccentric vs symmetric CoM lift, **T3** visually identical hinged/sliding/fixed chests, **T4** SWAP local oil patch + restitution drop):

| Benchmark Track (`N = 96` worlds/arm) | Arm | Probe Safety | Param & 4Q ID | Compiled Fidelity | Pure Phys Manip | Full Bytes | Patch Bytes | Sidecars | Cycle Median |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Track A (Native System)** | `mesh_trimesh` | 93.8% | 56.2% | 47.9% | 54.2% | 43,824 B | 0 B | 0 | 38.64 ms |
| **Track A (Native System)** | `particles_3dgs` | 93.8% | 79.2% | 70.8% | 77.1% | 40,960 B | 8,192 B | 0 | 37.07 ms |
| **Track A (Native System)** | `urdf_xml` | 93.8% | 75.0% | 75.0% | 81.2% | 1,902 B | 188 B | 0 | 35.79 ms |
| **Track A (Native System)** | **`nuxel_v2`** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **334 B** | **224 B** | **0** | 46.08 ms |
| **Track B (Equal-Policy Ablation)** | `mesh_sidecar` | 100.0% | 100.0% | 100.0% | 100.0% | 43,878 B *(131.4×)* | 71 B *(T1: 1,838.5 B)* | 3 | 41.81 ms |
| **Track B (Equal-Policy Ablation)** | `particles_sidecar` | 100.0% | 100.0% | 100.0% | 100.0% | 40,960 B *(122.6×)* | 8,192 B | 3 | 40.57 ms |
| **Track B (Equal-Policy Ablation)** | `urdf_sidecar` | 100.0% | 100.0% | 100.0% | 100.0% | 1,971.5 B *(5.9×)* | 184 B | 2 | 38.42 ms |
| **Track B (Equal-Policy Ablation)** | **`nuxel_v2`** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **334 B (`1.0×`)** | **224 B** | **0** | 43.98 ms |

- **Statistical Dominance (Track A Pure Physical Manip, Holm–Bonferroni)**: `nuxel_v2` beats `urdf_xml` **`18–0`** ($p_{\text{holm}} = 7.63\times 10^{-6}$, cluster-stratified 95% CI `[13.54, 23.96]%`), `particles_3dgs` **`22–0`** ($p_{\text{holm}} = 9.54\times 10^{-7}$, CI `[17.71, 27.08]%`), and `mesh_trimesh` **`44–0`** ($p_{\text{holm}} = 3.41\times 10^{-13}$, CI `[37.50, 53.12]%`). Continuous precision: **T1 4-Quad `100.0%`**, **T2 CoM MAE `2.79 mm`**, **T3 hinge axis `0.0°` / pivot line `1.42 mm`**, **T4 oil `TPR 1.0 / FPR 0.0`** & bounce $e$ MAE **`0.033`**.
- **Track B Equal-Policy Insight & Honest Trade-Off**: Giving baselines the exact same safe prober + `2–3` external sidecars lifts them to `100.0%`, isolating Nuxel's pure representation advantage: **`5.9×–131.4×` smaller unified state (`334 B`) with `0` sidecars**. Honestly disclosed trade-off: Nuxel's canonical decimal serialization takes `3.29 ms` (vs `0.04–0.54 ms` binary/XML), making median full cycle `43.98 ms` vs `38.42–41.81 ms` (where `~33–35 ms` across all arms is real MuJoCo `MjModel` compilation).

<div align="center">
  <img src="docs/assets/fig24_nuxel_v20_interact_bench.png" width="96%" alt="Nuxel v2.0 Bench-Interact v2.13 Two-Track Benchmark Results" />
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
| **End-to-End `2×RGB → 3D World` via 4B VLM** | ❌ Multi-stage pipeline | **65%–68%** URDF-native subset* (`20.4–22.1 mm` MAE, `3.65×` slower `bs=1` fixed-len decode, `0%` `S_full_vis`) | ❌ Collapses OOD (`0%`) | **✅ `95%–96%` URDF-native subset* (`N=2.4k`) · `2.44 mm` MAE & `100%` RGB-Shuffle (`N=9.6k+1.6k`†)** |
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
| **Canonicalization Multiplies Efficiency (`H1, H6`)** | Cluttered `K = 6` multi-object success: **`97.0%` Canon vs `2.0%` Non-Canon** (`+95.0 pp`). Text `Noisy15`: `95.0% vs 74.0%` (right-censored sample efficiency lower bounds: **`>5.19×`** at `90%`, **`>9.0×`** at `80%`). |
| **Decimal Tokens vs Discrete Codebook (`H2`)** | `UnseenIrregDx` OOD physics: **`93.0%` FullDecimal** (matching the `93/100` observed-quotient Bayes Oracle ceiling; raw GT `99/100`, FullDecimal GT `97/100`) vs **`0.0%` Opaque10** (OOD inverse scaling: `val_ood_nll 0.285 -> 0.473`). |
| **Training Throughput vs CompactJSON** | Comparable accuracy to canonical CompactJSON (`95% vs 94%` on `10.8k Noisy15`) while training **`1.43×–1.56×` faster** (`81.1 min vs 115.7 min` at `N=10.8k`). |
| **v1.0.2 Single-GPU URDF Pipeline Comparison (`N=2,400`)*** | Same images/LoRA/order (`100%` syntax valid, `0` trunc): on the **URDF-native subset** (scene-mean `Pos<25mm, Ext<15mm`, all-obj `Mass<5%`, MuJoCo stable), **Nuxel `95.0% / 96.0%` vs URDF `65.0% / 68.0%`** (`+30/+28 pp`, McNemar `33–3`/`32–4`, $p < 1.95\times 10^{-6}$; without stability `97%/66%` & `99%/69%`), PosMAE **`15.30/12.94 vs 20.41/22.10 mm`** (`-25%/-41%`, Wilcoxon $p < 1.49\times 10^{-4}$), `S_full_vis` `76–77% vs 0%` *(structural: default URDF import lacks gravity/material tags; `S_strict=0%` both)*, `2.76×–2.78×` fewer gen tokens (`328 vs 908–910`), batched infer `13.9/13.4 s/w (bs=8) vs 24.1 s/w (bs=4)`, fixed-len `bs=1` decode **`16.24 s vs 59.33 s` (`3.65×`)**; wall-clock train `50.32 vs 40.82 min`, VRAM `11.63 vs 14.05 GiB`. *(Caveat: URDF arm used a shorter system prompt & legacy `"Physel-3D"` user prefix; unified prompt re-run fixed in `run_v10_urdf_head2head.py`.)* |
| **v1.0.2 Inline Spatial-Anchor Joints (Text `K=8` Zero-Shot)** | Replacing ordinal `EJ` footer pointers with inline `J anchor_xyz` (`full_decimal_anchored`, identical text `K≤6, N=4,000` train, `0` `K=8` train) lifts **text-input `K=8` `S_joint_full` from `15.0% -> 89.0%`** (**`+74.0 pp`**, McNemar `75–1`, $p=2.04\times 10^{-21}$; `96.0%` pure SI / `87.0%` pure Hard), eliminating `body_pair_mismatch` **`80/100 -> 0/100`** (`97.0%` overall across 500 worlds vs `82.2%`, $p=7.61\times 10^{-19}$). *(Scope: all `83/100` `K=8` joints share fixed-table parent `b0 (0,0,-0.05)` prismatic `+X`; multi-parent/revolute extrapolation remains future work.)* |
| **v1.0.2 Anti-Prior MM Consolidation (`17.8 min` on 1×4090)†** | Train-only consolidation on v0.7 `4B MM 9.6k` (`1,360` clean + `240` matched/mismatched-count RGB distractors = `1,600` presentations over `1,556` unique image indices) lifts **`RGB-Shuffle-100` to `100.0%` tracking (`89% -> 100%`, $p=9.8\times 10^{-4}$), `100.0%` count match (`85% -> 100%`), `99.0%` strict `<25 mm` (`82% -> 99%`, $p=7.6\times 10^{-5}$)** while improving PosMAE (`2.58/2.64 -> 2.44/2.41 mm`), Color-Perm drift (`1.90 -> 1.56 mm`), and `MM-SI` strict mm `S_full` (`57% -> 67%`), preserving `100%` Binding-Swap. *(Caveats: 50/50 count-distractor augmentation matches the `RGB-Shuffle` intervention family; initial run had `17/240` distractor color-index mismatches = `1.06%` of presentations — fixed via 3D Hungarian matching & assertions in `run_v10_milestone1.py` for clean re-run.)* |

<div align="center">
  <img src="docs/assets/fig23_nuxel_v10_gpu_showdown.png" width="96%" alt="Nuxel v1.0.2 Single-GPU Showdown: URDF Head-to-Head, K=8 Spatial Anchors, and Anti-Prior Grounding" />
</div>

---

## Honest Limitations & Roadmap

We publish our real failure boundaries alongside our results:

1. **Synthetic Vision & Sim-Only Tactile Scope**: Visual perception weights were trained on calibrated Blender 5.0.1 Cycles renders and validated in MuJoCo 4.1.0; T1 tactile stiffness probing uses compliant MuJoCo wall-spring bodies with live step-0/settle/active/coast `mj_contactForce` crush monitoring rather than FEM shell fracture. Real-camera domain randomization and physical robot tactile hardware deployment remain next-phase goals.
2. **`448×448` Sub-3mm Thin-Wall Vision Limit**: At `~2.23 mm/px`, purely passive dual-view RGB reaches `0.0%` strict (`<3 mm`) wall-thickness recovery (`8 vs 13 mm`) due to the pixel Nyquist floor; v2.0's active tactile probing solves hollow/thin-wall disambiguation in simulation (`100.0%` 4-Quad ID on T1), while training VLM weights directly on v2.0 `D`/`M`/`SP`/`JP` tokens is staged for GPU execution.
3. **4B Sweet Spot vs Fixed-LR 8B**: Under a fixed 1-epoch `lr=2e-4` LoRA recipe, `8B` won strongly on hard division (`UnseenIrregDx Exact`: `80% vs 69%`), failed FWER significance on pre-registered `H4` (**`8B 49% vs 2B 38%`**, Holm $p=0.0895$), and trailed `4B` on `Noisy15 Exact` (`49% vs 57%`) and multimodal PosMAE (`9.43 vs 4.34 mm`). Per-scale LR tuning remains open.
4. **Rigid + True-Hollow + Barr-Deformed + Articulated Scope & Staged GPU Re-Runs**: v2.0 upgrades rigid solids with Barr taper/bend (`D`), true open-top multi-wall MuJoCo hollow collision geoms (`-3.39%` speed trade-off), local friction patches (`SP`), restitution (`M`), and revolute/prismatic joint pivots (`JP`), while high-frequency cloth, foliage/hair, and fluid meshes remain outside this core IR. *(All v2.0 verification & Bench-Interact v2.13 runs were executed strictly on CPU with zero GPU usage; post-audit v1.0.2 GPU re-runs—URDF shared neutral prompt and Hungarian color binding in `mm_grounded_v1`—plus v2.0 VLM token fine-tuning are ready whenever a lab GPU is requested.)*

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
  note   = {v2.0 Interaction-Native Open-Source Release}
}
```
