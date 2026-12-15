# Physel-3D v0.6.1 — Bench 4-v2 (N=100 Stratified Zero-Leakage 9-Condition Summary, Amended Protocol)
- **Runtime**: MuJoCo `4.1.0` on `Linux-6.8.0-149-generic-x86_64-with-glibc2.35` | Model: `Qwen/Qwen3-VL-4B-Instruct` (frozen, greedy `do_sample=False`, `parse_strict_llm_json`).
- **Phase 0**: Hidden-GT Oracle=`100/100`, Structured 3-Way Manifest Round-Trip=`100/100`, 9-Cond Swap-Invariance=`900/900` (tokenized=`900/900`), Generator N=1000 AUC=`lift 0.4932 / push 0.539`, Drawer Const-Force Empty=`True`.

| Condition | Group | Overall (N=100) | Lift (25) | Push (25) | Grav (25) | Drawer (13) | Patch (12) | Crush (%) | Schema Valid (%) | Rep BPE Toks |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PointCloud_Summary | geometry_only_control | **0.0%** (0/100) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% | 130.6 |
| 3DGS_Summary | geometry_only_control | **3.0%** (3/100) | 0.0% | 0.0% | 0.0% | 23.1% | 0.0% | 0.0% | 100.0% | 97.1 |
| Static_URDF | equal_info_open_loop | **21.0%** (21/100) | 8.0% | 12.0% | 16.0% | 15.4% | 83.3% | 3.0% | 99.0% | 644.4 |
| Blender_Code | equal_info_open_loop | **24.0%** (24/100) | 16.0% | 0.0% | 44.0% | 23.1% | 50.0% | 4.0% | 99.0% | 432.0 |
| Physel3D_OpenLoop | equal_info_open_loop | **26.0%** (26/100) | 0.0% | 16.0% | 44.0% | 7.7% | 83.3% | 5.0% | 99.0% | 303.5 |
| Blender_Code_ClosedLoop_Raw | closed_loop_2x2 | **36.0%** (36/100) | 16.0% | 0.0% | 40.0% | 92.3% | 83.3% | 3.0% | 99.7% | 432.0 |
| Physel3D_ClosedLoop_Raw | closed_loop_2x2 | **36.0%** (36/100) | 4.0% | 0.0% | 52.0% | 84.6% | 91.7% | 1.0% | 100.0% | 303.5 |
| Blender_Code_ClosedLoop_Full | closed_loop_2x2 | **61.0%** (61/100) | 64.0% | 52.0% | 36.0% | 92.3% | 91.7% | 3.0% | 99.3% | 461.4 |
| Physel3D_ClosedLoop_Full | closed_loop_2x2 | **58.0%** (58/100) | 60.0% | 32.0% | 60.0% | 69.2% | 91.7% | 4.0% | 100.0% | 326.4 |

## Pre-Registered Primary Confirmatory Comparisons (Holm-Bonferroni α=0.05)

| Comparison (A - B) | Diff (pp) | Discordant (A_only, B_only) | Newcombe 95% CI | Bootstrap 95% CI | Raw p | Holm p | Sig |
|---|---:|---|---:|---:|---:|---:|---|
| Physel3D_OpenLoop − Blender_Code | +2.0 | (16, 14) | [-8.9, +12.8] | [-8.0, +12.0] | 0.8555 | 1 | False |
| Physel3D_OpenLoop − Static_URDF | +5.0 | (15, 10) | [-5.0, +14.9] | [-4.0, +14.0] | 0.4244 | 1 | False |
| Physel3D_ClosedLoop_Full − Blender_Code_ClosedLoop_Full | -3.0 | (17, 20) | [-14.8, +8.9] | [-14.0, +8.0] | 0.7428 | 1 | False |
