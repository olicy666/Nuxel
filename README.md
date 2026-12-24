<div align="center">

# Nuxel

**The Interaction-Native, Multi-Part 3D World Representation for Physical AI**<br/>
*Appearance Belongs to 3DGS. Simulation Belongs to MuJoCo. Nuxel Is the Sub-Kilobyte, Differentiable, Active-Probing Physical Brain in Between.*

[![License: MIT](https://img.shields.io/badge/License-MIT-0284c7.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-38bdf8.svg)](pyproject.toml)
[![MuJoCo 4.1](https://img.shields.io/badge/Physics-MuJoCo%204.1-0d9488.svg)](nuxel/bridges/mujoco_bridge.py)
[![3DGS Physics](https://img.shields.io/badge/3DGS%E2%86%94Nuxel%E2%86%94MuJoCo-72%20FPS%20%7C%204.45%20KiB%20(2675%C3%97)-0ea5e9.svg)](experiments/run_v26_3dgs_physics.py)
[![Scene Showdown](https://img.shields.io/badge/Cluttered%20Scene-4.46%20mm%20%7C%2069.4%25%20Lift-0284c7.svg)](experiments/run_v26_scene_showdown.py)
[![Multi-Part Real2Nuxel](https://img.shields.io/badge/Multi--Part%20Real2Nuxel-4.40%20mm%20%7C%2010.7%C3%97%20C99%20Speedup-0284c7.svg)](experiments/run_v26_c99_24ycb_speedup.py)
[![PhysAI-Bench](https://img.shields.io/badge/PhysAI--Bench-89.4%25%20Sim--Verified%20%7C%20267%20B-0d9488.svg)](experiments/run_v24_physai_showdown.py)
[![Bench-Interact](https://img.shields.io/badge/Bench--Interact-100%25%20Safe%20%7C%20334%20B%20%7C%200%20Sidecars-059669.svg)](experiments/run_v20_bench_interact.py)
[![Tests & Audit](https://img.shields.io/badge/Tests-152%20Pass%20(17%2F17%20v2.6)%20%7C%20Astra%200%2F0%2F0-10b981.svg)](PROGRESS.md)
[![Project Page](https://img.shields.io/badge/Interactive%20Project%20Page-olicy666.github.io%2FNuxel-f472b6.svg)](https://olicy666.github.io/Nuxel/)
[![中文文档](https://img.shields.io/badge/%E6%96%87%E6%A1%A3-%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-fbbf24.svg)](README_CN.md)

<p>
  <a href="https://olicy666.github.io/Nuxel/"><strong>&#x1F310; Live Interactive Project Page (Split-Screen X-Ray Slider + Live 3D Primitive Lab)</strong></a>
</p>

</div>

---

<div align="center">
  <img src="docs/assets/hero4_scene_workbench.gif" width="96%" alt="Scene-Level 11-Body Nuxel Workbench: Photorealistic Cycles PBR to Physical Brain X-Ray Wipe + Live MuJoCo 4.1.0 Simulation" />
  <br/>
  <em><strong>Scene-Level Multi-Object Workbench — Entire 11-Body, 18-Primitive, 3-Interaction Scene in One <code>2,361-Byte</code> Canonical Token Stream (<code>2,228</code> Exact Qwen3-VL BPE Tokens · <code>10,035 steps/s</code> in Real MuJoCo 4.1.0).</strong><br/>Live interactive split-screen slider &amp; 3D Primitive Comparison Lab on the <a href="https://olicy666.github.io/Nuxel/">Project Page</a>: Barr-tapered bent-handle hollow ceramic mug holding 2 glossy marbles inside its true open CSG cavity, terracotta bowl + brass orb, 2-hop hinged wooden chest opening <code>42.4&deg;</code>, hollow birch drawer sliding <code>120.0 mm</code> out of an anodized cabinet, sandstone box with hidden tungsten ballast (<code>+48.5 mm</code> shifted CoM), and an elastomer puck bouncing <code>43.1 mm</code> onto a wet oil patch (<code>&mu;=0.05</code>).</em>
</div>

<br/>

<div align="center">
  <img src="docs/assets/fig27_nuxel_v20_scene_workbench.png" width="96%" alt="Side-by-Side Scene-Level PBR vs Pixel-Aligned Nuxel Physical Brain X-Ray" />
</div>

---

## Scene-Level C99 Engine &amp; Real `3DGS ↔ Nuxel ↔ MuJoCo 4.1.0` Interactive Physics

Does Nuxel scale cleanly from single objects to **cluttered multi-object tabletop scenes** and **genuine photorealistic 3D Gaussian Splatting (`.ply`) scenes**—giving static 3DGS splats real hollow-vessel physics, multi-body collisions, and live token-level counterfactual law editing?

**Nuxel v2.6** adds three strictly additive modules (`nuxel/_native/nuxel_scene_fast.c`, `nuxel/multipart_fast.py`, `nuxel/scene_fit.py`, `nuxel/gs_bridge.py`) with **zero modifications** to any frozen `v2.2–v2.5` source or result file, verified on Linux x86\_64 (`17/17` v2.6 GPU+CPU pytest PASS, `152` passed / `1` macOS-gated skip full repo, `68/68` SHA-256 provenance hashes verified, **Astra High Round 7 FINAL SIGN-OFF: `0 P0 / 0 P1 / 0 P2` PASS**):

### 1. Native C99 + OpenMP Fast Multi-Part Engine (`nuxel/multipart_fast.py`)

Under live same-process sequential matched-budget timing (`OMP_NUM_THREADS=1`, inclusive of wire serialization across all 24 real laser-scanned YCB scans):
- **`simple_13` Zero-Regression Parity**: **`13/13` bit-identical** to `v2.5` (`2.95 mm` Chamfer, `88.6%` F@5mm, `99.2%` F@10mm, `0/13` false splits, max C99-vs-Python SDF diff **`1.11e-16 m`**).
- **`multipart_11` Speedup**: live `v2.5 1w` **`2,908.9 ms`** → `v2.6 C99 1w` **`698.3 ms` (`4.17×`)** → `v2.6 C99 4w` **`271.0 ms` (`10.73×`)** at `6.11 mm` mean Chamfer (`64.0%` F@5mm).
- **`all_24` Speedup**: **`1,387.9 ms`** → **`370.5 ms` (`3.75×`, 1w)** → **`174.7 ms` (`7.94×`, 4w)** at **`4.40 mm`** mean Chamfer (`77.3%` F@5mm, `93.8%` F@10mm). *(Honest per-object trade-off: mean Chamfer improves `4.404 → 4.400 mm`, while 5/11 individual multi-part tools shift slightly higher due to the 384-pt C99 MDL / top-2 cavity acceleration.)*

### 2. Cluttered 12-Scene × 6-Object Tabletop Showdown (`72` Real YCB Objects, Matched 6-Thread Budget)

Reconstructing 12 cluttered 6-object tabletop scenes from noisy 4-view depth (`1.1 mm` noise, `1.2%` outliers, instance-guided masks, `scene_cache_hits=0`), tested on **full 6-object cluttered hollow marble catch** (requiring `360/360` `1°` horizontal watertight enclosure rays, `0` gaps) and **`N = 36` clutter-safe 80 mm grasp-and-lift episodes** on external CoACD ground truth (full-trajectory max neighbor displacement `< 35 mm`):

| Scene Representation (`12` Scenes × `6` Obj = `72` Obj) | Whole-Scene Chamfer / F@5mm | Fit + Wire Time *(6 threads)* | Whole-Scene UTF-8 Size | 6-Obj Sim FPS *(Geoms)* | COM Settling Drift *(mean-max / max)* | Full 6-Obj Hollow Catch (`360/360`) | Clutter-Safe 80 mm Grasp-Lift (`N=36`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Scene_OBB` | 11.25 mm / 24.6% | **0.04 s** | **2.10 KiB** | **25.7 kFPS** *(7)* | 49.63 / 299.38 mm | 0/24 (0.0%) | 7/36 *(19.4%)* |
| `Scene_Voxel_Closed` *(6 mm)* | 4.96 mm / 68.2% | 0.07 s | 226.35 KiB | 1.5 kFPS *(3,924)* | **4.75** / 9.87 mm | 0/24 (0.0%) | 8/36 *(22.2%)* |
| `Scene_Mesh_CoACD` | 6.63 mm / 38.0% | 120.00 s | 875.99 KiB | 17.1 kFPS *(121)* | 14.65 / 57.04 mm | 0/24 (0.0%) | 7/36 *(19.4%)* |
| `Scene_Nuxel_Fast` *(open-loop `SurfaceThin`)* | **4.46 mm / 75.4%** | **8.31 s** *(14.4× vs CoACD)* | **4.56 KiB** *(192× vs CoACD)* | **18.9 kFPS** *(23)* | 5.81 / **9.49 mm** | **14/24 (58.3%)** | 12/36 *(33.3%)* |
| **`Scene_Nuxel_TwinSelect` (Ours)** | **4.46 mm / 75.4%** | **8.31 s** *(+1.92 s plan)* | **4.56 KiB** *(192× vs CoACD)* | **18.9 kFPS** *(23)* | 5.81 / **9.49 mm** | **14/24 (58.3%)** | **25/36 *(69.4% · 78.0 mm lift)*** |

- **Statistically Significant Cluttered Dominance**: **`Scene_Nuxel_TwinSelect` (`25/36 = 69.4%`)** beats `Scene_Mesh_CoACD` (`21–3`, exact McNemar $p = 2.77\times 10^{-4}$, exact `2^12` scene-level sign-flip $p = 3.42\times 10^{-3}$), `Scene_Voxel_Closed` (`19–2`, McNemar $p = 2.21\times 10^{-4}$, scene sign-flip $p = 3.91\times 10^{-3}$), `Scene_OBB` (`20–2`, McNemar $p = 1.21\times 10^{-4}$, scene sign-flip $p = 1.95\times 10^{-3}$), and open-loop `Scene_Nuxel_SurfaceThin` (`18–5`, McNemar $p = 0.0106$, scene sign-flip $p = 0.0215$). All `14/14` caught hollow vessels pass `360/360` watertight enclosure (`0` open rays).

<div align="center">
  <img src="docs/assets/fig38_nuxel_scene_showdown.png" width="96%" alt="C99 OpenMP 24-YCB Speedup and 12-Scene 6-Object Cluttered Tabletop Showdown" />
</div>

### 3. Real `3DGS (.ply) ↔ Nuxel ↔ MuJoCo 4.1.0` Interactive Physics Engine (`nuxel/gs_bridge.py`)

We train a genuine **`gsplat 1.5.3` SH3 3D Gaussian Splatting `.ply`** (`49,112` splats, `11.62 MiB`, `141.4 s` train time, **`33.15 dB` train / `31.06 dB` 6-view held-out test PSNR** from 42/48 calibrated synthetic Blender 5.0.1 Cycles views initialized with noisy training-view RGB-D depth), then extract physics **unsupervised directly from the `.ply`** (zero GT mesh vertices; matched 6-thread budget; floating 8 mm marble extracted unsupervised with **`0.41 mm`** center error and zero fallback), bind all `49,112` Gaussians in **`154.2 ms`** (inpainting `4,429` baked table shadow splats), and run live coupled MuJoCo `4.1.0` + C99 exact Wigner-D SH3 skinning + `gsplat` rendering under **verified equal world-frame COM impulse** (`v_com_diff = 0.0 m/s`, `omega_diff = 5.33e-15 rad/s`):

| 3DGS-to-Physics Pipeline (`11.62 MiB .ply`) | Unsupervised Extract Time | Chamfer / F@5mm | 5-Obj Wire Size *(vs `.ply`)* | Suite-A Hollow Catch | Live MuJoCo + C99 SH3 + `gsplat` E2E FPS | Coupled Mug Catch (`Earth`) |
|---|---:|---:|---:|---:|---:|---|
| `3DGS + Voxel_Closed` *(6 mm)* | **0.66 s** | 4.90 mm / 63.3% | 371.83 KiB *(32×)* | 0/2 *(LEAKED)* | — | — |
| `3DGS + Mesh_CoACD` | 230.59 s | 7.03 mm / 34.8% | 844.31 KiB *(14×)* | 0/2 *(LEAKED)* | 67.8 FPS *(mj 1.17 ms)* | **FAIL** *(z=9.3 mm, floor)* |
| **`3DGS + Nuxel` (Ours)** | **16.45 s** *(14.0× vs CoACD)* | **4.48 mm / 72.4%** | **4.45 KiB *(2,675×)*** *(Full 7-body NuxIR: 9.09 KiB / 1,309×)* | **2/2 *(CAUGHT)*** | **72.1 FPS** *(mj 0.53 + fwd 0.05 + SH3 8.71 + gsplat 4.74 ms)* | **CAUGHT** *(z=61.6 mm, up_con=1)* |

- **Real Serialized NuxIR Counterfactual Law Editing on Live 3DGS**: Editing **`1` gravity token** (`-9.81 → -1.62` in the serialized `9.09 KiB` NuxIR) turns the exact same `.ply` into **Lunar Gravity** (`73.2 FPS` E2E, `cracker_box` launches `597.6 mm` vs Earth `69.6 mm`, marble still caught at `z=64.4 mm`); editing **`15` friction tokens** (`0.65 → 0.04`) turns the tabletop into **Icy Oil** (`71.9 FPS` E2E, `soup_can` slides `444.0 mm` & `hammer` slides `492.7 mm` vs Earth `2.9 / 0.4 mm`).

<div align="center">
  <img src="docs/assets/nuxel_3dgs_physics_showcase.gif" width="96%" alt="Real 3DGS (.ply) Driven by Nuxel + MuJoCo 4.1.0 at 72 FPS with Live Counterfactual Gravity and Friction Edits" />
</div>

<br/>

<div align="center">
  <img src="docs/assets/fig39_nuxel_3dgs_physics_proof.png" width="96%" alt="Real 3DGS-Nuxel-MuJoCo Quantitative Extraction Table, Hollow Mug Catch vs CoACD Leak, and Live Counterfactual Rollouts" />
</div>

---

## Adaptive Multi-Part `Real2Nuxel` &amp; Real-YCB 80 mm Grasp-and-Lift

Can a sub-kilobyte superquadric CSG world representation handle **real, non-convex, multi-part tools** (power drills, mugs with handles, pitchers, skillets, hammers, spatulas, padlocks, clamps, scissors) directly from noisy 3-view RealSense D435 depth scans—without regressing a single byte on simple objects?

**Nuxel's Adaptive Multi-Part `Real2Nuxel` (`nuxel/multipart_fit.py`, `nuxel/multipart_bench.py`)** automatically keeps simple bodies unchanged (`13/13` bit-identical to single-part, `0` false splits) while decomposing complex non-convex point clouds into `2–5` articulated superquadric primitives + open CSG cavities (`1.1 KiB` mean wire UTF-8) and verifying candidate grasps inside its own compiled MuJoCo twin (`TwinSelect`). Verified on Linux x86\_64 (`137/137` server pytest PASS, `900/900` independent MuJoCo `4.1.0` replays, `0/296` passing episodes exceeding `80.000 mm`, YCB meshes `CC-BY 4.0`; **Astra High Round 30 `READY TO UPDATE DOCS & PUSH` — 0 P0 / 0 P1 / 0 P2**):

### Suite M-A: 24 Real Laser-Scanned YCB Objects × 7 Representations (3-View Noisy Depth)

| Representation | `simple_13` Chamfer | `multipart_11` Chamfer / F@5mm | **`all_24` Chamfer** (`MJ` Proxy) | `all_24` F@5 / F@10 | Fit Time (`all_24`) | UTF-8 Wire Size (`all_24`) | Sim FPS (`all_24`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `OBB_SOR` | 10.42 mm | 18.76 mm / 16.0% | 14.24 mm | 21.8% / 48.1% | **18.6 ms** | **364 B** | 52.8k |
| `Raw_L2_SQ` | 4.23 mm | 18.68 mm / 26.3% | 10.85 mm | 57.4% / 73.2% | 5.75 s | 392 B | 57.1k |
| `Real2Nuxel_Single` | **2.95 mm** | 12.97 mm / 42.4% | 7.55 mm *(8.07)* | 67.4% / 84.5% | 94.9 ms | 516 B | **59.6k** |
| `ConvexHull_SOR` | 5.32 mm | 9.15 mm / 43.0% | 7.08 mm | 55.8% / 78.6% | 60.4 ms | 5.96 KiB | 50.4k |
| `Mesh_CoACD` *(5 mm MC + CoACD)* | 6.05 mm | 7.07 mm / 37.1% | 6.52 mm | 41.2% / 83.0% | 77.19 s | 157.50 KiB | 36.4k |
| `Voxel_Closed` *(6 mm)* | 4.54 mm | **5.58 mm** / 59.4% | 5.02 mm | 67.5% / 91.2% | 25.4 ms | 23.35 KiB | 12.8k |
| **`Real2Nuxel_MultiPart` (Ours)** | **2.95 mm** *(13/13 bit-exact)* | **6.12 mm** / **63.6%** *(2.12× vs Single)* | **4.40 mm** *(5.16)* | **77.1% / 94.0%** | **2.93 s** *(26.3× vs CoACD)* | **826 B** *(195.3× vs CoACD)* | **57.8k** |

- **Overall #1 Chamfer (`4.40 mm` across all 24 real YCB objects)** while keeping **`13/13` `simple_13` objects bit-identical** to `Real2Nuxel_Single` (`0` false splits), cutting `multipart_11` Chamfer **`2.12×`** (`12.97 → 6.12 mm`, F@5mm `42.4% → 63.6%`), and running **`26.3×` faster** (`2.93 s` vs `77.19 s`) at **`195.3×` smaller UTF-8 size** (`826 B` vs `157.50 KiB`) than `Mesh_CoACD`. *Honest trade-off*: on `multipart_11` alone, `Voxel_Closed` achieves `5.58 mm` Chamfer in `19.6 ms`, at the cost of `345.0` box geoms (`11.5k FPS` vs Nuxel's `45.7k FPS`), `18.51 KiB` payload, and much lower downstream grasp-lift (`30.0%`).

### Suite M-B: Zero-Circularity Real-YCB CoACD 80 mm Stable Grasp-and-Lift (`N = 90` Paired Episodes × 10 Methods)

Every episode runs in an external MuJoCo `4.1.0` ground-truth environment built from **96 real YCB CoACD convex-hull STLs** (`0` Nuxel inside GT; `6` complex multi-part objects × `15` seeds = `90` paired episodes; all p-values are two-sided, uncorrected, exact episode-level McNemar and exact DP-Wilcoxon signed-rank tests):

| Pipeline (`N = 90` Paired Real-YCB Episodes) | Stable Grasp-Lift | Mean Lift | Fit + Plan Time | UTF-8 Wire Size | Per-Object (`mug / pitcher / skillet / drill / hammer / spatula`) |
|---|---:|---:|---:|---:|---|
| `Single_Analytical` / `Single_SurfaceThin` | 1.1% *(1/90)* | 8.3 / 7.9 mm | 1.00 / 2.05 s | 454 B | `0 / 0 / 0 / 0 / 0 / 1` |
| `ConvexHull_SurfaceThin` | 21.1% *(19/90)* | 33.9 mm | 0.19 s | 4.56 KiB | `0 / 0 / 0 / 0 / 5 / 14` |
| `Voxel_Closed_SurfaceThin` | 30.0% *(27/90)* | 36.4 mm | 0.16 s | 18.61 KiB | `0 / 0 / 1 / 1 / 11 / 14` |
| `OBB_Analytical` / `OBB_SurfaceThin` | 33.3% *(30/90)* | 34.8 mm | **0.01 / 0.15 s** | **351 B** | `0 / 0 / 1 / 0 / 15 / 14` |
| `Mesh_CoACD_SurfaceThin` | 43.3% *(39/90)* | 43.3 mm | 42.04 s *(41.89+0.15)* | 147.77 KiB | `0 / 0 / 3 / 7 / 15 / 14` |
| `Nuxel_MultiPart_SurfaceThin` *(open-loop)* | 50.0% *(45/90)* | 48.4 mm | 23.12 s *(18.17+4.95)* | 1.11 KiB | `0 / 0 / 5 / 12 / 15 / 13` |
| **`Nuxel_MultiPart_TwinSelect` (Ours)** | **62.2% *(56/90)*** | **61.0 mm** | **25.45 s** *(18.17+7.28)* | **1.11 KiB** *(133.3× vs CoACD)* | **`6 / 2 / 6 / 14 / 15 / 13`** |
| *`GT_Oracle_Reference` (single-proposal GT)* | *53.3% (48/90)* | *54.6 mm* | *0.14 s* | *174.70 KiB* | *`0 / 0 / 4 / 14 / 15 / 15`* |

- **Statistically Significant Dominance via Self-Twin Verification**: **`Nuxel_MultiPart_TwinSelect` (`56/90 = 62.2%`, `61.0 mm` mean lift)** significantly beats **`Mesh_CoACD_SurfaceThin` (`39/90 = 43.3%`)** (**`21–4`**, exact McNemar $p = 9.11 \times 10^{-4}$, lift Wilcoxon $p = 1.45 \times 10^{-3}$, total time Wilcoxon $p = 2.87 \times 10^{-5}$), **`Nuxel_MultiPart_SurfaceThin` (`45/90 = 50.0%`)** (**`11–0`**, McNemar $p = 9.77 \times 10^{-4}$, lift $p = 2.56 \times 10^{-6}$; TwinSelect verifier `TP=44, FP=8, FN=12, TN=26`, `26` candidate switches yielding **`11` helped / `0` hurt**), `Voxel_Closed` (**`30–1`**, $p = 2.98 \times 10^{-8}$), `OBB` (**`27–1`**, $p = 2.16 \times 10^{-7}$), `ConvexHull` (**`38–1`**, $p = 1.46 \times 10^{-10}$), and `Single` (**`55–0`**, $p = 5.55 \times 10^{-17}$)—at **`133.3×` smaller UTF-8 wire size** (`1.11 KiB` vs `147.77 KiB`) and **`1.65×` faster total / `2.31×` faster fit time** than `Mesh_CoACD`.
- **Honest Non-Significant Disclosures**: Without TwinSelect verification, open-loop `Nuxel_MultiPart_SurfaceThin` (`50.0%`) vs `Mesh_CoACD_SurfaceThin` (`43.3%`) is **not statistically significant** (`10–4`, McNemar $p = 0.1796$, lift $p = 0.1625$, while total time is faster $p = 7.61 \times 10^{-6}$). Likewise, `TwinSelect` (`62.2%`) vs single-proposal `GT_Oracle_Reference` (`53.3%`, which executes top-1 geometric `SurfaceThin` without closed-loop twin verification) is **not statistically significant** (`14–6`, McNemar $p = 0.1153$, lift $p = 0.1287$).

<div align="center">
  <img src="docs/assets/fig36_nuxel_v25_multipart_showdown.png" width="96%" alt="Adaptive Multi-Part Real2Nuxel Suite M-A & Suite M-B 80 mm Stable Grasp-and-Lift Showdown" />
</div>

<br/>

<div align="center">
  <img src="docs/assets/fig37_nuxel_v25_multipart_visual_proof.png" width="96%" alt="Multi-Part Real2Nuxel Qualitative Reconstruction and Real MuJoCo 80 mm Grasp-and-Lift Visual Proof" />
</div>

---

## `Nuxel-PhysAI-Bench`: 6-Representation Real-YCB Showdown (`nuxel/fast_fit.py`, `physai_bench.py`)

In a zero-circularity real-YCB hollow-vessel benchmark (**14 real YCB scans in Suite A + 160 paired live-rebuilt episodes × 12 pipelines = 1,920 closed-loop MuJoCo `4.1.0` runs in Suite B** on 192 real YCB 24-hull CoACD STLs, strictly `max_ee_x <= 105.0 mm`; **Astra High Round 6 `0 P0 / 0 P1 / 0 P2`**):

- **Suite A (14 Real YCB Scans, Native C99 IRLS LM `nuxel/_native/nuxel_fit_fast.c`)**: `Real2Nuxel_Fast` leads all 6 representations in Chamfer (**`3.01 mm` all / `3.33 mm` hollow**; compiled MuJoCo proxy `3.35 / 3.62 mm`) and is the **only** method achieving **`8/8 (100%)`** strict upward-contact marble containment (`0/6` solid FP)—vs `Mesh_CoACD` (`6.03 mm`, `1/8` catch, `83.37 s` = **`679.7×` slower**, `76.4 KiB` UTF-8 / `68.5 KiB` bin = **`339.2× / 550.2×` larger** than Nuxel's **`230.5 B` UTF-8 / `127.4 B` bin**), `Voxel_Closed` (`4.49 mm`, `1/8` catch + `2/6` FP, `9.5k FPS` vs Nuxel's `71.4k FPS`), and `OBB / Hull / RawSQ` (`0/8`).
- **Suite B (`N = 160` Paired Episodes, Live Per-Episode Reconstruction + Equal-Budget `JointID` on CoACD & Voxel)**:
  - **`Nuxel_Full_JointID_MPC`** reaches **`99.4% (159/160)`** live internal cavity pass, **`89.4% (143/160)`** end-to-end `Sim-Verified` success (vs equal-budget `Mesh_CoACD_JointID` **`13.1% [21/160]`**, McNemar $p = 3.76 \times 10^{-37}$; `Voxel_Closed_JointID` **`5.0% [8/160]`**, $p = 4.59 \times 10^{-41}$), **`64.4% (103/160)`** `Sim-Verified ≤10 mm` precision (vs `8.8%` CoACD $p = 4.57 \times 10^{-23}$, `4.4%` Voxel $p = 2.52 \times 10^{-29}$), `0.0%` crush/tip, in **`258.6 ms`** (`789.5×` faster than CoACD `204.2 s`) and **`267 B`** (`329.4×` smaller than CoACD `85.9 KiB`).
  - *Honest blind-execution disclosure*: Ignoring internal twin verification, blind execution overall success shows **no statistically significant difference** between `Nuxel_Full_JointID_MPC` (`89.4%`) and equal-budget `Mesh_CoACD_JointID` (`91.9%`, $p = 0.388$) or `Voxel_Closed_JointID` (`86.2%`, $p = 0.302$), whereas on high-precision blind placement Nuxel significantly beats `Mesh_CoACD_JointID` (`64.4%` vs `52.5%` `≤10 mm`, $p = 0.0271$; mean error `9.44` vs `11.08 mm`, Wilcoxon $p = 0.0086$).

<div align="center">
  <img src="docs/assets/fig34_nuxel_v24_physai_showdown.png" width="96%" alt="Nuxel-PhysAI-Bench 6-Representation Multi-Axis Trade-Off and 160-Episode Real-YCB Showdown" />
</div>

<br/>

<div align="center">
  <img src="docs/assets/fig35_nuxel_v24_multirep_visual_proof.png" width="96%" alt="Head-to-Head Real-YCB 025_mug Physics Proof and Official Non-Oracle Suite B Episode #21 Rollout" />
</div>

---

## Differentiable `GeoWM`, Real-Depth `Real2Nuxel` &amp; Online Gradient ID

Nuxel also serves as a **differentiable geometric world model (`nuxel/world_model.py`, `nuxel/online_id.py`, `nuxel/real_fit.py`)** that identifies hidden friction, mass, eccentric CoM, and hand-eye geometry mismatch via online gradients (**Astra High Round 16 `0 P0 / 0 P1 / 0 P2`**):

<div align="center">
  <img src="docs/assets/nuxel_v22_geowm_showcase.gif" width="96%" alt="Differentiable Nuxel GeoWM + Online Gradient ID Manipulation Rollouts in MuJoCo 4.1.0" />
</div>

- **Differentiable `GeoWM` (3-Seed RTX 4090, 4 Manipulation Tasks)**: On `fragile_cup` ID, `Nuxel_GeoWM_OnlineGradID` achieves **`72.9±6.0%`** (`5.7%` crush) vs `PPO_Oracle_120k` (`22.9±3.9%`, `30.7%` crush) and `MLP_WM_OnlineGradID` (`59.4±7.1%`, `24.0%` crush); on `eccentric_box` ID **`97.4±0.7%`** / OOD **`46.9±7.6%`** (vs `PriorOnly 2.1%`, `PPO 11.5%`); on `articulated_drawer` ID **`99.0±0.7%`** / OOD **`96.9±1.3%`** (vs `PPO 23.4%`). *Honest boundary*: on `oil_patch_slide` OOD, `OnlineGradID` (`38.0±5.1%`) trails `KnownPhi` (`66.1±4.1%`) and `MLP_WM_KnownPhi` (`72.9±5.3%`).
- **Real-Depth `Real2Nuxel_Adaptive` (`N=300` ScanObjectNN + `N=24` Real YCB)**: On real noisy RGB-D **ScanObjectNN** (`150 OBJ_ONLY + 150 OBJ_BG` with `26.07%` background clutter), `Real2Nuxel_Adaptive` achieves **`84.6 mm (5.37% diag)`** on `OBJ_ONLY` and **`104.8 mm (6.60% diag)`** on `OBJ_BG` (vs `Raw_L2_SQ 114.3 / 130.3 mm`, `OBB_SOR 119.7 / 165.8 mm`) in **`189–198 B`** (`124×–130×` smaller than raw point clouds, `100%` decoded `sim_valid`). On **YCB (`N=24`)**: **`4.57 mm`** float / **`4.59 mm`** decoded (`6/6` hollow containment, `0/12` FP, `206 B` = `304×` smaller than GT mesh).
- **Zero-Shot Perceived-Geometry `Real2GeoWM` (`N=156` Paired YCB Episodes, `0%` Cup Crush)**: `GeoWM_JointGradID_Real2Nuxel` rescues `LegacyGradID` (`54.49% → 67.31%`, `105/156`, `26.41 mm` err), cuts perceived axial error **`-48.1%`** (`7.22 → 3.75 mm`), and outperforms `Joint OBB` (`52.56%`) and `MLP+Joint` (`52.56%`). *Honest disclosure*: on overall episode success rate, `JointGradID` (`105/156 = 67.31%`, `26.41 mm`) **ties** `GeoWM_PriorOnly_Real2Nuxel` (`105/156 = 67.31%`, `26.48 mm`, net `0` episodes: `10–10`).

<div align="center">
  <img src="docs/assets/fig32_nuxel_v23_real_to_nuxel.png" width="96%" alt="Real-Depth ScanObjectNN and YCB Real2Nuxel Reconstruction and Zero-Shot GeoWM Transfer" />
</div>

---

### Real MuJoCo 4.1.0 8-Phenomenon Physics Zoo &amp; RL-Ready Performance Engine

<div align="center">
  <img src="docs/assets/nuxel_mujoco_physics_zoo.gif" width="96%" alt="Real MuJoCo 4.1.0 8-Phenomenon Physics Zoo rendered directly by MuJoCo native 3D renderer" />
  <br/>
  <em><strong>100% Real MuJoCo 4.1.0 Physics Zoo (Native Contact Force Vectors, CoM Spheres &amp; Joint Axes):</strong> Every panel compiles directly from canonical Nuxel tokens (293&ndash;994 B, 8/8 lossless round-trip): rigid domino cascade (<code>106.1 N</code>, 4/4 toppled), restitution bounce (<code>7.1 / 133.4 / 311.8 mm</code>), dry friction vs. <code>SP</code> oil patch (<code>138.3 vs 667.1 mm</code>), hollow CSG envelope vs. true multi-wall capture (<code>0/3 vs 3/3</code>), eccentric CoM overhang (<code>-54.9 mm</code>), revolute/prismatic/locked joints (<code>79.3&deg; / 145.2 mm / 0.00 mm</code>), yield crush guard (<code>61.2 N &gt; 18 N</code>), and Moon/Earth/2G cross-gravity (<code>373.4 / 126.0 / 101.5 mm</code>).</em>
</div>

- **Zero-Precision-Loss RL Performance Engine (`137/137` Linux `pytest` PASS, Zero GPU)**:
  - **`NuxelMuJoCoSession.update_in_place`**: Hot-updates mass, inertia, shifted CoM, geom size/pose, friction, restitution, stiffness, joint damping/limits, `SP` oil patches, and gravity directly in `MjModel` (`+` geometry-keyed hollow-cavity inertia cache), cutting DR reset latency **`36.8×` (`35.24 ms → 0.96 ms`, `1,044 resets/s`, `<1e-11 m` float64 parity)** with automatic topology-change fallback.
  - **`NuxelBatchSimulator` &amp; `NuxelVecEnv` (GIL-Free Multi-Core RL)**: Uses MuJoCo 4.1 C-level `mj_step(m, d, nstep)` across `ThreadPoolExecutor` workers to hit **`3,751 rollouts/s` (`937,693 mj_steps/s`, `1,875×` real-time on 32 CPU threads, 0 GPU)** and **`2,352 env_steps/s`** on 32 domain-randomized Gymnasium-style RL environments with live `mj_contactForce > F_yield` crush guards.
  - **Zero-Redundancy Canonicalizer + Zero-Dependency ANSI C99 Kernels (`nuxel_fast.c`, `nuxel_fit_fast.c`)**: **`4.0×` faster** canonical encoding (`19.80 → 4.89 ms` warm / `5.55 ms` cold / `0.37 ms` no-canon, **`254/254` SHA-256 byte-exact**), plus **`4.2×` faster** Barr taper+bent CSG SDF (`12.12 → 2.86 ms`) and **`1.9×` faster** hollow-cup SDF (`2.87 → 1.49 ms`) at **`max |Δd| < 1e-16 m`** IEEE-754 parity (auto-fallback to pure NumPy when unbuilt).

<div align="center">
  <img src="docs/assets/fig29_nuxel_v21_rl_speedup.png" width="96%" alt="Nuxel RL-Ready Performance Engine Benchmark Results" />
</div>

### How a Nuxel Primitive Differs from Points, 3DGS Splats, Meshes &amp; URDF

| Primitive Element | What One Element Encodes | Inside / Outside &amp; Open Cavities | Hidden Physics, Joints &amp; Uncertainty | Per-Object Token / Byte Budget |
|---|---|---|---|---|
| **Point Cloud** (`(x,y,z,rgb)`) | Zero-volume surface sample | ❌ No watertight interior or cavity topology | ❌ None (external skin only) | ~336 KiB / 4k pts *(unreadable by LLMs)* |
| **3DGS Gaussian** (`μ,Σ,α,SH`) | Radiance ellipsoid for rendering | ❌ Soft view-dependent density (`29.7%` cavity proxy) | ❌ None (appearance only) | ~784 KiB / 4k SH0 splats *(~4.2× for SH3)* |
| **Triangle Mesh / GLB** | Soup of `(v, f)` polygons | ⚠️ Requires BVH ray-casting (`311×–1,250×` slower SDF) | ❌ Geometry only; no material/joint/belief state | 68.9–270.8 KiB *(non-canonical topology)* |
| **URDF / MJCF XML** | Hand-authored rigid link + inertial tags | ❌ Primitive export drops `47/47` CSG cavities | ⚠️ Static point values; no uncertainty, yield, or patches | `1.9–3.2 KiB` (`2.87×` longer VLM tokens) |
| **Nuxel Primitive (`P + D + M + JP + SP`)** | **1 deformed superquadric (`ε₁,ε₂,taper,bend`) + CSG `sign∈{+1,-1}` + analytical SDF + `(m,μ,k,F_yield,e)` + `±σ` belief + joints + patches** | **✅ Exact analytical `F(x)=0`, `100%` hollow CSG &amp; true multi-wall MuJoCo collision (`-3.39%` speed cost)** | **✅ Native mass, eccentric CoM, yield limit, restitution, hinge/slider `JP`, oil patches `SP` &amp; CBF `TokenPatch` diffs** | **`~110 B` / primitive · `334 B` / task · `2,361 B` for entire 11-body scene (`1.0×`)** |

---

**Why does Physical AI need a new 3D intermediate representation?**

- **3DGS / Point Clouds / Meshes** render photorealistic pixels, but carry **zero physical brain** (no mass, friction, yield limits, or joints) and cost **134×–1,526× more bytes** than an LLM can directly generate.
- **URDF / MJCF / USD** simulate accurately, but URDF XML is **verbose (`2.87×` more generated tokens, `2.73×–2.78×` slower batched inference, `1.49×` slower training)**, non-canonical, and our primitive URDF exporter omits CSG hollow cavities (`47/47`), yield limits, and uncertainty beliefs—in our shared-neutral-prefix `N=2,400` head-to-head (`100%` parse & `0` trunc on both arms), Nuxel beats URDF by **`+39 to +43 pp`** on the URDF-native joint metric (**`96.0%/97.0%` vs `57.0%/54.0%`**, exact McNemar Hard $p=3.64\times 10^{-12}$ / SI $p=2.27\times 10^{-13}$) and **`+32.1 to +33.9 pp`** even on the equal-`100%`-ceiling Solid-Only 56 subset (**`94.6%/96.4%` vs `62.5%/62.5%`**, Hard $p=7.63\times 10^{-6}$ / SI $p=3.81\times 10^{-6}$).
- **Discrete 3D / VLA Bin Tokenizers** look LLM-friendly, yet our scaling law proves they suffer **OOD inverse scaling (`0.0%` held-out physics generalization)**.

**Nuxel** (*nux* "solid core" + *element*) bridges that exact gap: a **canonical, continuous-decimal ~311-token physical world IR** (100-world OOD mean) that a **4B VLM** generates autoregressively from 2 RGB images to **`2.44 mm` MAE** (`v1.0.2` consolidated; `2.58 mm` v0.7 endpoint, **`100.0%` `RGB-Shuffle` tracking**), extrapolates zero-shot on **text-input `K=8` worlds to `89.0%` (`96.0%` SI)** via inline spatial-anchor joints, queries analytical CSG contact SDFs **`311×–1,250×` faster** than Trimesh's pure-Python/Rtree BVH, runs MuJoCo `4.1.0` 7-DoF `0.5 s` rollouts at **`112×` real-time (`224` rollouts/s on 1 CPU thread)**, and exports bidirectionally to **URDF, GLB, and Blender**.

<div align="center">
  <img src="docs/assets/hero3_xray_physical_brain.gif" width="96%" alt="Photorealistic Cycles X-Ray Physical Brain and 7-DoF Anti-Collapse Demo" />
  <br/>
  <em><strong>Appearance = Photorealistic Cycles PBR Skin · Physical Brain = 441-Token Nuxel Core (476 Bytes).</strong><br/>Curated representative simulation (MuJoCo 4.1.0, seed 13): live X-Ray reveals hollow CSG cavity, mass, friction, and yield limit; Geometry-Only rips the steel base and topples the fragile terracotta mug 90.0&deg; (364.5 N impact crush, left), while Nuxel's 52 ms standalone mental rollout unstacks safely first (0.0&deg; tilt, 5.8 N peak grip &lt; 10.7 N yield, 0 crush, right).</em>
</div>

---

## Interaction-Native Architecture &amp; Active Probing

Vision alone can never observe hidden mass distribution, internal cavities, wall stiffness, yield limits, hinge pivots, restitution, or local oil patches. **Nuxel** makes physical interaction a first-class citizen of the 3D representation itself—preserving **`16/16` legacy golden scenes byte-for-byte with `0` extra lines**:

- **4-Class Property Observability Taxonomy (`nuxel/interact.py`)**: Explicitly separates what vision can initialize (`C0`: shape, pose, Barr taper/bend `D`, tentative hollow cavities) from what requires safe interaction (`C1`: passive tactile stiffness/cavity pinch; `C2`: dynamic/kinematic probing for eccentric CoM, mass, friction, and hinge/slider joints `JP`; `C3`: event-driven restitution `M` and local surface friction patches `SP`).
- **True-Hollow MuJoCo Collision + Barr Deformations + Elliptic Low-Friction Stability (`nuxel/bridges/mujoco_bridge.py`, `blender_bridge.py`)**: Open-top CSG vessels now compile into true multi-wall collision geoms (`__nuxel_hw*`, allowing real objects to rest *inside* tapered/bent mugs and nested hinged chests) at only **`-3.39%` throughput overhead (`61,333.3 steps/s` = `122.7×` real-time vs `63,485.8 steps/s` closed envelope)**, with explicit `cone="elliptic"`, `condim="1"` zero-friction handling, and overdamped ultra-low-friction contact stability down to $\mu = 0.0$.
- **CBF-Guarded Active Probing → Verified Replayable `TokenPatch` (`nuxel/interact.py`, `nuxel/tokenizer.py`)**: `plan_safe_probe` → `execute_probe_in_mujoco` (step-0 pre-settle + active + `2.5 s` post-push coast safety monitoring) → `ingest_interaction` → `apply_unified_token_patch` updates the canonical token stream in place (`224 B` median patch, `0` external sidecars) while **provably preserving conservative lower bounds** across encode/decode via Knaster–Tarski complete fixed-point rounding and isolated canonical `Decimal` precision (`93/93` Linux pytest PASS, **Astra High Round 17 `APPROVE` — 0 P0 / 0 P1 / 0 P2**).

<div align="center">
  <img src="docs/assets/fig25_nuxel_v20_blender_showcase.png" width="96%" alt="Nuxel Blender 5.0.1 Cycles Showcase: Tapered Bent Hollow Mug, 2-Hop Hinged Chest, Eccentric CoM X-Ray" />
  <br/>
  <em><strong>Nuxel Geometry &amp; Internal Structure (Blender 5.0.1 Cycles):</strong> (1) Barr-tapered, bent-handle hollow ceramic mug holding a glossy marble inside its true open cavity; (2) 2-hop nested hinged wooden chest rotating around its discovered revolute pin; (3) translucent X-Ray box exposing hidden eccentric ballast and shifted center of mass (+62 mm).</em>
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
  <img src="docs/assets/fig24_nuxel_v20_interact_bench.png" width="96%" alt="Nuxel Bench-Interact Two-Track Benchmark Results" />
</div>

### Single-GPU Real-VLM Evaluation (`Qwen3-VL-4B` · 3 Serial 1-GPU Stages: `GPU 2 → GPU 1 → GPU 1`)

All three GPU stages ran sequentially using **strictly 1 RTX 4090 per stage** (`0` truncations across all runs, Linux x86\_64 MuJoCo `4.1.0` CPU evaluation):

1. **Stage 1 (`2B`) — 3D-Hungarian Anti-Prior Grounding (`9.6k` base + `1.6k` consolidation)**:
   - `MM-Hard-100 / MM-SI-100`: **`100.0% / 100.0%`** `S_joint_full_vis` (`[96.3, 100.0]%`), `PosMAE = 2.43 / 2.44 mm` (med `2.00 / 1.75 mm`), `Hollow F1 = 100.0%`, `Mat<5% = 100.0%`, `MuJoCo Stable = 100.0%`. Separate strict dynamics `s_joint_full` = **`71.0% / 63.0%`** (`GT-controlled rollout = 98.0% / 97.0%`, 100% reproducible on Linux x86\_64; macOS ARM64 replay gives `67%/61%` & `92%/94%` on borderline contact float sensitivity).
   - **Grounding & Vis-CF-60**: `RGB-Shuffle` **`100/100 (100.0%)`** tracks image (`100.0%` count match, `97.0%` strict `<25 mm`); `Color-Perm` `1.83 mm` drift & `48/48 (100.0%)` hollow invariance; `Binding-Swap` **`48/48 (100.0%)`** strict all-4; `Vis-CF-60` **`40/60 (66.7%)`** overall (`Hollow 20/20`, `Stacked 20/20`, honest limit: `Thin-vs-Thick Wall 0/20` strict / `8/20 [40%]` directional `>0.5 mm`).
2. **Stage 2 (`2A`) — Shared-Neutral-Prefix Equalized-Schema `URDF vs. Nuxel` H2H (`N=2,400`)**:
   - Identical Qwen3-VL-4B backbone, images, physics inputs, LoRA budget, and shared neutral task prefix, paired with format-specific schema instructions (Nuxel `1,259` chars / max `640` tok vs URDF `1,645` chars / max `1,536` tok; `100%` parse & `0` trunc on both arms; same `N=2,400` worlds, `751k` vs `2.20M` supervised tokens):
   - **Primary URDF-Native Joint (`All 100`, `MM-Hard / MM-SI`)**: Nuxel **`96.0% / 97.0%`** vs URDF **`57.0% / 54.0%`** (exact McNemar `39–0` $p=3.64\times 10^{-12}$ / `43–0` $p=2.27\times 10^{-13}$).
   - **Equal-Ceiling `Solid-Only 56` (`100%/100%` GT ceiling)**: Nuxel **`94.6% / 96.4%`** vs URDF **`62.5% / 62.5%`** (`18–0` $p=7.63\times 10^{-6}$ / `19–0` $p=3.81\times 10^{-6}$); **`GT-Feasible 92`**: **`95.7% / 96.7%`** vs **`62.0% / 58.7%`** (Hard $p=9.31\times 10^{-10}$ / SI $p=5.82\times 10^{-11}$).
   - **Expressivity & Efficiency**: Full-Physics `S_joint_full_vis` `79.0%/81.0%` vs `0.0%/0.0%` *(URDF GT round-trip ceiling is `0%` — protocol expressivity difference, not zero learning)*; **`2.87×` shorter** (`328.4 vs 942.3/941.9 tok`), **`2.73×–2.78×` faster inference** (`7.71/7.53 vs 21.03/20.93 s/w`), **`1.49×` faster training** (`27.14 vs 40.45 min`, VRAM `11.61 vs 14.43 GiB`), **`2.35×–2.38×` lower PosMAE** (`9.69/9.70 vs 22.77/23.05 mm`, two-sided Wilcoxon signed-rank $p=5.12\times 10^{-15} / 7.16\times 10^{-15}$).
3. **Stage 3 (`1`) — `Bench-V2-VLM` Scaling (`N=600, 1,200, 2,400`, single seed) + E2E Active Probing Closed-Loop**:
   - Built on `6,500` fresh OIDN-denoised Blender `5.0.1` Cycles PNGs (`0/13` held-out-band overlap train vs val/test).
   - **Mode-1 Held-Out-Band Scaling** *(material/restitution/SP-mu metrics receive physical probe text inputs)*: `Grammar Valid & MuJoCo Stable` `94.2% → 96.7%/95.8% → 100.0%`, `OOD Val NLL` `0.1149 → 0.0966 → 0.0814`, `PosMAE` `69.84 → 38.61 → 16.23 mm` (`-76.8%`, coverage `113/116/120`), `Barr Taper` `0.268 → 0.250 → 0.170`, `SP A4-only F1` **`100.0%`** (`0` FP, center `74.69 → 24.08 mm`). *Honest Mode-1 boundaries*: `Barr Bend MAE` (`0.878 → 1.013 → 1.118 m⁻¹`) and `SP Radius MAE` (`8.00 → 14.11 → 19.24 mm`) degrade on held-out bands, and `N=2,400` `Joint Type Acc` (`73.3%`) predicts Revolute on all 30 scenes (`22/22` Rev, **`0/8` Prismatic recall**).
   - **Mode-2 E2E Closed-Loop (`N=600 → 1,200 → 2,400`, `n=120` test worlds)**: VLM C0 initialization & channel selection receive **zero GT pose input**; execution is simulator-assisted (nearest-GT-body `<=80 mm` reachability, GT pinch geometry on A1, live sim pose/velocity feedback on A2). Strict Closed-Loop scales `13.3% → 18.3%` at `N=600` (`7–1`, exact McNemar $p=0.0703$, n.s.) → `32.5% → 45.0%` at `N=1,200` (`18–3`, $p=1.49\times 10^{-3}$) → **`44.2% (53/120) → 73.3% (88/120)`** at `N=2,400` (**`+29.2 pp`**, single-seed test-sampling stratified bootstrap 95% CI `[+20.83, +37.50] pp`, exact McNemar **`36–1`, $p=5.53\times 10^{-10}$**; pre-safety-gate downstream manip **`81.7% [98/120]`**; median patch **`386 B`** cumulative over `119` valid worlds / **`262 B`** per single patch over `165` patches).
   - **Per-Archetype (`N=2,400`, all `p` vs C0 Open, all `<0.05` after Holm)**: `A1 40.0% → 70.0%` ($p=3.91\times 10^{-3}$, `30/30` safe), `A2 63.3% → 96.7%` ($p=6.35\times 10^{-3}$, `30/30` safe), `A3 73.3% → 100.0%` ($p=7.81\times 10^{-3}$, `30/30` safe, joint `0% → 100%` from cue-free neutral RGB). **Honest `A4` boundary**: `0.0% (0/30)` Open → **`26.7% (8/30)` Strict Closed** ($p=7.81\times 10^{-3}$ vs Open) vs **`43.3% (13/30)` Best Fixed-Prior** (`dead_matte_e010_mu053`; scale-matched `Train Empirical Mean = 0.0%`) vs **`60.0% (18/30)` Manip-Only** (neither difference vs post-hoc Best Fixed reaches significance: `4–9` $p=0.267$ / `6–1` $p=0.125$), with **per-probe executed safety `56/75 (74.7%)`** and **world-level all-safe `9/30 (30.0%)`** alongside **`18.03 mm` C0 executed-world PosMAE** (`9.37 mm` on the 9 safe worlds vs `22.13 mm` on the 19 unsafe worlds; `29.43 mm` across all 29 valid A4 worlds).

<div align="center">
  <img src="docs/assets/fig26_nuxel_v20_gpu_scaling_closedloop.png" width="96%" alt="Nuxel Single-GPU Real-VLM Evaluation: Neutral-Prefix URDF H2H, 3D-Hungarian Grounding, Bench-V2-VLM Scaling, and E2E Closed-Loop Probing" />
</div>

---

## The 4-Camp Showdown: Where Nuxel Uniquely Wins

Nuxel does not try to replace 3DGS for photorealistic rendering or replace full CAD engines—it is the **compact canonical physical world layer** connecting foundation models to physics simulators:

| Physical AI Requirement | 3DGS / PointCloud / Mesh | URDF / MJCF XML | Discrete 3D / VLA Bins | **Nuxel** |
|---|:---:|:---:|:---:|:---:|
| **World Payload Footprint** *(4-scene mean / Bench-Interact)* | 40.9–784.0 KiB *(123–1,526×; SH0 layout)* | 1.9–3.2 KiB *(5.9–6.3×)* | ~0.5 KiB | **334–526 B (`1.0×`, `0` sidecars)** |
| **LLM Token Cost** *(Exact Qwen3-VL BPE, 100 OOD worlds)* | Cannot fit VLM context | 895 BPE *(2.88×, primitive exporter)* | ~259 BPE | **311 BPE (`1.0×`)** |
| **Hollow CSG Cavities + Barr `D` + Yield + Uncertainty** | ❌ Geometry skin only | ❌ Primitive export drops `47/47` cavities | Partial | **✅ Native (`sign=-1`, `D`, `M`, `SP`, `JP`, `μ±σ`, `F_yield`)** |
| **Real-Depth 24-YCB Fit &amp; 80 mm Grasp-Lift** | `Mesh_CoACD`: `6.52 mm` / `43.3%` (`147.8 KiB`, `42.0 s`) | ❌ Not reconstructed from depth | ❌ None | **✅ `4.40 mm` / `62.2%` TwinSelect (`p=9.11e-4`, `1.1 KiB`, `25.5 s`)** |
| **Zero-Circularity Sim-Verified Physical AI (`N=160`)** | `CoACD`: `13.1%` SV (`85.9 KiB`, `204 s`) · `Voxel`: `5.0%` | ❌ Static hand-authored | ❌ None | **✅ `89.4%` SV / `64.4%` SV-10mm (`267 B`, `259 ms`, `p ≤ 4.57e-23`)** |
| **Hollow-Cup Contact SDF + Normal** *(4,096 pts, 1 CPU thread)* | 17.2 ms *(3DGS proxy 30% cav)* · **0.97–3.88 s** *(Trimesh BVH)* | ❌ No native SDF | ❌ Needs decode | **1.49–3.10 ms (`311×–1,250×` vs Trimesh BVH; C99 `<1e-16 m`)** |
| **MuJoCo 4.1.0 Throughput** *(CPU-Only, 0 GPU)* | 7.76–9.48 ms *(Mesh / 17-part hollow)* | Depends on primitive vs mesh geoms | — | **4.46 ms (`224/s` 1T) · `3,751 rollouts/s` (32T) · `0.96 ms` DR reset** |
| **End-to-End `2×RGB → 3D World` via 4B VLM** | ❌ Multi-stage pipeline | **54%–57%** URDF-native (`62.5%` Solid-56, `22.8–23.1 mm` MAE, `2.78×` slower) | ❌ Collapses OOD (`0%`) | **✅ `96%–97%` URDF-native (`94.6%–96.4%` Solid-56) · `2.43 mm` MAE &amp; `100%` RGB-Shuffle** |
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
git clone https://github.com/olicy666/Nuxel.git
cd Nuxel
pip install -e ".[sim,playground]"
```

```python
from pathlib import Path
import numpy as np
import nuxel
from nuxel.multipart_fit import fit_real_pointcloud_to_nuxel_multipart

# 1. Edit physical laws like code & compile to MuJoCo / URDF / GLB
world = nuxel.demo_world("stack")                              # or nuxel.from_images("v1.png", "v2.png", adapter_path="...")
lunar = world.edit("fragile_cup", friction=0.08).edit(gravity=1.62)
print(lunar.to_tokens(codec="full_decimal_anchored"))          # canonical spatial-anchored Nuxel tokens
lunar.export_mesh("lunar_stack.glb")                           # export to .glb / .obj / .stl
Path("lunar_stack.urdf").write_text(lunar.to_urdf())           # export to ROS / Isaac / PyBullet URDF
res = lunar.simulate(duration_s=0.8, video_path="rollout.mp4") # real MuJoCo 4.1.0 physics rollout

# 2. Adaptive Multi-Part Real2Nuxel from noisy real depth point clouds (simple_13 bit-exact, complex -> 2-5 parts)
pts = np.random.uniform(-0.04, 0.04, size=(2048, 3))           # replace with real RGB-D point cloud (N, 3) in meters
fit = fit_real_pointcloud_to_nuxel_multipart(pts)              # returns canonical NuxelWorld + parts + wire UTF-8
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
| **v1.0.2 Initial URDF Pipeline Comparison (`N=2,400`)*** | Same images/LoRA/order (`100%` syntax valid, `0` trunc): on the **URDF-native subset**, **Nuxel `95.0% / 96.0%` vs URDF `65.0% / 68.0%`** (`+30/+28 pp`, McNemar `33–3`/`32–4`, $p < 1.95\times 10^{-6}$), PosMAE **`15.30/12.94 vs 20.41/22.10 mm`**, fixed-len `bs=1` decode **`16.24 s vs 59.33 s` (`3.65×`)**. *(Superseded by the clean shared-neutral-prefix Stage 2 (`2A`) re-run above: **`96.0%/97.0%` vs `57.0%/54.0%`**, `Solid-Only 56` `94.6%/96.4%` vs `62.5%`.)* |
| **v1.0.2 Inline Spatial-Anchor Joints (Text `K=8` Zero-Shot)** | Replacing ordinal `EJ` footer pointers with inline `J anchor_xyz` (`full_decimal_anchored`, identical text `K≤6, N=4,000` train, `0` `K=8` train) lifts **text-input `K=8` `S_joint_full` from `15.0% -> 89.0%`** (**`+74.0 pp`**, McNemar `75–1`, $p=2.04\times 10^{-21}$; `96.0%` pure SI / `87.0%` pure Hard), eliminating `body_pair_mismatch` **`80/100 -> 0/100`** (`97.0%` overall across 500 worlds vs `82.2%`, $p=7.61\times 10^{-19}$). *(Scope: all `83/100` `K=8` joints share fixed-table parent `b0 (0,0,-0.05)` prismatic `+X`; multi-parent/revolute extrapolation remains future work.)* |
| **v1.0.2 Initial Anti-Prior MM Consolidation (`17.8 min` on 1×4090)†** | Train-only consolidation on v0.7 `4B MM 9.6k` lifted **`RGB-Shuffle-100` to `100.0%` tracking (`89% -> 100%`, $p=9.8\times 10^{-4}$)** and `PosMAE 2.58/2.64 -> 2.44/2.41 mm`. *(Initial `17/240` distractor color-index bug fixed via 3D Hungarian matching & cleanly re-run in Stage 1 (`2B`) above: **`100.0%` `S_joint_full_vis`**, **`2.43/2.44 mm` PosMAE**, **`100.0%` `RGB-Shuffle`**, **`48/48` `Binding-Swap`**.)* |

<div align="center">
  <img src="docs/assets/fig23_nuxel_v10_gpu_showdown.png" width="96%" alt="Nuxel v1.0.2 Single-GPU Showdown: URDF Head-to-Head, K=8 Spatial Anchors, and Anti-Prior Grounding" />
</div>

---

## Honest Limitations & Roadmap

We publish our real failure boundaries alongside our results:

1. **Synthetic Vision & Sim-Only Tactile Scope**: Visual perception weights were trained on calibrated Blender 5.0.1 Cycles renders and validated in MuJoCo 4.1.0; T1 tactile stiffness probing uses compliant MuJoCo wall-spring bodies with live step-0/settle/active/coast `mj_contactForce` crush monitoring rather than FEM shell fracture. Real-camera domain randomization and physical robot tactile hardware deployment remain next-phase goals.
2. **`448×448` Sub-3mm Thin-Wall Vision Limit & Held-Out-Band VLM Boundaries**: At `~2.23 mm/px`, passive dual-view RGB reaches `0/20 (0%)` strict (`8/20 [40%]` directional `>0.5 mm`) wall-thickness recovery on `Vis-CF-60`; in `Bench-V2-VLM` Mode 1, `Barr Bend MAE` (`0.878 → 1.118 m⁻¹`) and `SP Radius MAE` (`8.00 → 19.24 mm`) degrade on held-out bands, and `N=2,400` Mode-1 joint classification predicts Revolute on all 30 scenes (`0/8` Prismatic recall). In Mode-2 closed-loop probing, `A4` per-probe executed safety drops to `56/75 (74.7%)` (`9/30 = 30.0%` world-level all-safe; Strict Closed `26.7%` vs `43.3%` post-hoc Best Fixed-Prior vs `60.0%` Manip-Only) under `18.03 mm` C0 executed-world localization error.
3. **Simulator-Assisted Execution & Single-Seed Scaling Scope**: In `Bench-V2-VLM` Mode 2, VLM C0 initialization and probe channel selection receive zero GT pose input, while probe execution relies on nearest-GT-body target association (`<=80 mm` reachability), GT pinch geometry on A1, and live simulator pose/velocity feedback on A2. Stage 3 scaling (`N=600, 1,200, 2,400`) is single-seed (stratified bootstrap CIs reflect test-world sampling uncertainty), and Stage 1 strict dynamics (`71%/63%` Linux x86\_64 vs `67%/61%` macOS ARM64) exhibits minor cross-platform floating-point sensitivity on borderline slide-crush rollouts.
4. **4B Sweet Spot vs Fixed-LR 8B & Non-Rigid Scope**: Under a fixed 1-epoch `lr=2e-4` LoRA recipe, `8B` won strongly on hard division (`UnseenIrregDx Exact`: `80% vs 69%`), failed FWER significance on pre-registered `H4` (`8B 49% vs 2B 38%`, Holm $p=0.0895$), and trailed `4B` on `Noisy15 Exact` (`49% vs 57%`) and multimodal PosMAE (`9.43 vs 4.34 mm`). Nuxel covers rigid, Barr-deformed (`D`), true open-top multi-wall hollow (`-3.39%` speed trade-off), adaptive multi-part non-convex tools (`2–5` primitives), local friction patch (`SP`), restitution (`M`), and articulated (`JP`) bodies; high-frequency cloth, foliage/hair, and fluid meshes remain outside this core IR.
5. **Real-Depth Multi-Part, PhysAI-Bench & Real2GeoWM Honest Statistical Boundaries**:
   - In Multi-Part `Real2Nuxel` Suite M-B (`N=90`), open-loop `Nuxel_MultiPart_SurfaceThin` (`50.0%`) vs `Mesh_CoACD_SurfaceThin` (`43.3%`) is **not significant** (`10–4`, McNemar $p=0.1796$); the significant lift gain comes specifically from closed-loop **`TwinSelect`** (`62.2%` vs `43.3%`, $p=9.11\times 10^{-4}$), while `TwinSelect` vs single-proposal `GT_Oracle_Reference` (`53.3%`) is not significant ($p=0.1153$). Complex thin-rimmed/large-handle vessels (`019_pitcher_base`: `2/15`, `025_mug`: `6/15`) remain challenging for an `80 mm` parallel jaw.
   - In `Nuxel-PhysAI-Bench` Suite B (`N=160`), blind overall execution success without internal twin verification shows no significant difference between `Nuxel_Full_JointID_MPC` (`89.4%`) and equal-budget `Mesh_CoACD_JointID` (`91.9%`, $p=0.388$) or `Voxel_Closed_JointID` (`86.2%`, $p=0.302$); Nuxel's decisive advantage is in **`Sim-Verified` fidelity (`89.4%` vs `13.1%` / `5.0%`)**, high-precision `≤10 mm` placement vs CoACD (`64.4%` vs `52.5%`, $p=0.0271$), and `329×–790×` lower size/latency.
   - In zero-shot YCB `Real2GeoWM` (`N=156`), `GeoWM_JointGradID_Real2Nuxel` cuts axial error `-48.1%` and rescues `LegacyGradID` (`+12.82 pp`), but **ties** `GeoWM_PriorOnly_Real2Nuxel` on overall task success (`105/156 = 67.31%` both, `10–10`); in `GeoWM` OOD `oil_patch_slide`, `OnlineGradID` (`38.0%`) trails `KnownPhi` (`66.1%`) and `MLP_WM_KnownPhi` (`72.9%`).
   - In `v2.6` Scene-Level & 3DGS benchmarks: the 12-scene cluttered showdown provides ground-truth instance masks (`gt_instance_masks_provided`) alongside noisy 4-view depth (`1.1 mm` noise, `1.2%` outliers), while unsupervised clustering in `nuxel/scene_fit.py` assumes spatially separated objects (physically touching clutter still requires instance segmentation). In the 3DGS `.ply` physics benchmark, multi-view training images come from 48 calibrated synthetic Blender 5.0.1 Cycles views with noisy training-view Z-buffer RGB-D initialization, `.ply` extraction uses known `table_z=0.0` + tabletop bounds + nearest-training-camera visibility rays (zero GT mesh vertices), and dynamic MuJoCo rollouts assign known per-object YCB masses (uniform `friction=0.65`) equally to both Nuxel and CoACD; real-world smartphone/COLMAP 3DGS captures and learned semantic-instance segmentation remain next-phase milestones. In the 24-YCB C99 speedup benchmark, mean Chamfer improves slightly (`4.404 → 4.400 mm`), while 5/11 individual multi-part objects show minor per-object shifts from the 384-pt C99 MDL / top-2 cavity trade-off.
   - *Dataset Attribution*: Real laser-scanned object benchmarks use the **YCB Object and Model Set** (Calli et al., `CC-BY 4.0`) and **ScanObjectNN** (Uy et al., ICCV 2019).

---

## Repository Structure

```text
nuxel/
├── nuxel/                 # Core pip-installable SDK (primitives, field, canonical, tokenizer, interact, sdk, cli, playground)
│   ├── _native/           # Zero-dependency ANSI C99 (+ OpenMP) kernels (nuxel_fast.c, nuxel_fit_fast.c, nuxel_scene_fast.c)
│   ├── bridges/           # Native compilers: MuJoCo MJCF (in-place session + VecEnv), URDF, GLB/OBJ/STL Mesh, Blender 5
│   ├── embodied/          # Self-contained 7-DoF Panda-style MuJoCo arm, DLS-IK & 4-task closed-loop benchmark
│   ├── envs/              # Differentiable manipulation environments for GeoWM & RL
│   ├── fast_fit.py        # Native C99 Real2Nuxel_Fast fitter (~123 ms/object + open CSG cavity recovery)
│   ├── gs_bridge.py       # Real 3DGS (.ply) ↔ Nuxel ↔ MuJoCo engine (unsupervised extraction, C99 Wigner-D SH3 skinning)
│   ├── multipart_fast.py  # Native C99 + OpenMP fast multi-part Real2Nuxel (10.7× faster on multipart_11, 13/13 bit-exact simple_13)
│   ├── multipart_fit.py   # Adaptive Multi-Part Real2Nuxel (bit-exact simple_13 + 2–5 part complex tool decomposition)
│   ├── multipart_bench.py # Zero-circularity real-YCB CoACD 80 mm grasp-and-lift & TwinSelect benchmark harness
│   ├── physai_bench.py    # Nuxel-PhysAI-Bench 6-representation showdown & 160-episode zero-circularity suite
│   ├── real_fit.py        # Adaptive Real2Nuxel point-cloud fitter & exact multi-part zero-isosurface sampler
│   ├── scene_fit.py       # Cluttered multi-object tabletop Real2Nuxel + exact trust-region minimax deoverlap solver
│   ├── world_model.py     # Differentiable Geometric World Model (GeoWM)
│   └── online_id.py       # Joint geometry-physics online gradient identification
├── benchmarks/nuxel_bench/# Clean Nuxel-Bench evaluation facade
├── docs/                  # Interactive GitHub Pages showcase (docs/index.html) & verified figures/MP4/GIF assets
├── experiments/           # Reproducible scaling, embodied, Bench-Speed, Bench-Interact, GeoWM, PhysAI, Multi-Part, Scene & 3DGS runners
├── scripts/               # HuggingFace release bundler & model server
├── tests/                 # Full unit, physics, RL, GeoWM, Real2Nuxel, PhysAI, Multi-Part, Scene & 3DGS suite (152 pass, 17/17 v2.6)
└── app.py                 # One-click HuggingFace Spaces Gradio entrypoint
```

## Citation

```bibtex
@misc{nuxel2026,
  title  = {Nuxel: A Canonical, Interaction-Native 3D World Representation for Physical AI},
  author = {Nuxel Contributors},
  year   = {2026},
  note   = {Unified Open-Source Release}
}
```
