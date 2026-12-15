# Physel-3D v0.6 — Bench 4-v2 (N=100 Stratified Zero-Leakage 9-Condition Summary)
- **Runtime**: MuJoCo `4.1.0` on `Linux-6.8.0-149-generic-x86_64-with-glibc2.35` | Model: `Qwen/Qwen3-VL-4B-Instruct` (frozen, greedy `do_sample=False`).
- **Phase 0**: Hidden-GT Oracle=`100/100`, Manifest Round-Trip=`100/100`, Swap-Invariance=`100/100`, Prior-Dir AUC=`lift 0.5385 / push 0.1859`, Drawer Const-Force Empty=`True`.

| Condition | Group | Overall (N=100) | Lift (25) | Push (25) | Grav (25) | Drawer (13) | Patch (12) | Crush (%) | Schema Valid (%) | Rep BPE Toks |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PointCloud_Summary | geometry_only_control | **13.0%** (13/100) | 0.0% | 0.0% | 0.0% | 7.7% | 100.0% | 8.0% | 100.0% | 68.7 |
| 3DGS_Summary | geometry_only_control | **12.0%** (12/100) | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% | 0.0% | 100.0% | 76.7 |
| Static_URDF | equal_info_open_loop | **29.0%** (29/100) | 12.0% | 0.0% | 32.0% | 53.8% | 91.7% | 0.0% | 96.0% | 393.7 |
| Blender_Code | equal_info_open_loop | **34.0%** (34/100) | 8.0% | 12.0% | 44.0% | 46.2% | 100.0% | 0.0% | 96.0% | 362.5 |
| Physel3D_OpenLoop | equal_info_open_loop | **38.0%** (38/100) | 16.0% | 36.0% | 44.0% | 30.8% | 83.3% | 3.0% | 100.0% | 265.0 |
| Blender_Code_ClosedLoop_Raw | closed_loop_2x2 | **33.0%** (33/100) | 12.0% | 0.0% | 52.0% | 61.5% | 75.0% | 3.0% | 100.0% | 362.5 |
| Physel3D_ClosedLoop_Raw | closed_loop_2x2 | **37.0%** (37/100) | 0.0% | 8.0% | 52.0% | 84.6% | 91.7% | 3.0% | 99.7% | 265.0 |
| Blender_Code_ClosedLoop_Full | closed_loop_2x2 | **57.0%** (57/100) | 48.0% | 76.0% | 40.0% | 53.8% | 75.0% | 3.0% | 99.3% | 384.9 |
| Physel3D_ClosedLoop_Full | closed_loop_2x2 | **69.0%** (69/100) | 52.0% | 88.0% | 44.0% | 92.3% | 91.7% | 1.0% | 99.7% | 286.9 |

## Pre-Registered Primary Confirmatory Comparisons (Holm-Bonferroni α=0.05)

| Comparison (A - B) | Diff (pp) | Discordant (A_only, B_only) | Newcombe 95% CI | Bootstrap 95% CI | Raw p | Holm p | Sig |
|---|---:|---|---:|---:|---:|---:|---|
| Physel3D_OpenLoop − Blender_Code | +4.0 | (17, 13) | [-6.8, +14.7] | [-6.0, +14.0] | 0.5847 | 0.5847 | False |
| Physel3D_OpenLoop − Static_URDF | +9.0 | (23, 14) | [-3.0, +20.6] | [-2.0, +20.0] | 0.1877 | 0.3755 | False |
| Physel3D_ClosedLoop_Full − Blender_Code_ClosedLoop_Full | +12.0 | (24, 12) | [+0.2, +23.3] | [+1.0, +23.0] | 0.06525 | 0.1957 | False |
