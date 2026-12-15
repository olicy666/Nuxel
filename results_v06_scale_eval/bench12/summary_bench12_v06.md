# Physel-3D v0.6 — Bench 12-v2 (N=100 Stratified MM-Hard + Balanced Vis-CF-60 + Option B Grounding)
- **Runtime**: MuJoCo `4.1.0` on `Linux-6.8.0-149-generic-x86_64-with-glibc2.35` | Total predictions: `4,188`, Truncated: `0`.

| Condition | Pos MAE (mm) | Ext MAE (mm) | Hollow F1 (%) | Mat<5% (%) | S_joint_dyn_vis (%) | S_joint_full_vis (%) | Family-Macro full_vis (%) | S_joint_full_strict (%) | Vis-CF-60 (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MM_Blind_TextOnly | 188.9 | 17.5 | 39.2 | 83.3 | **0.3 ± 0.5** | **0.0 ± 0.0** | 0.0 | 0.0 ± 0.0 | **0.0 ± 0.0** |
| MM_Opaque10 | 30.5 | 9.4 | 98.3 | 0.0 | **0.0 ± 0.0** | **0.0 ± 0.0** | 0.0 | 0.0 ± 0.0 | **54.4 ± 4.4** |
| MM_FullDecimal | 14.6 | 7.6 | 98.3 | 98.0 | **84.0 ± 8.5** | **50.7 ± 10.3** | 51.2 | 2.0 ± 0.8 | **65.0 ± 0.0** |
| MM_CompactJSON | 14.2 | 7.3 | 99.0 | 99.3 | **84.3 ± 2.6** | **50.7 ± 11.6** | 50.5 | 1.3 ± 0.9 | **65.0 ± 2.4** |
| MM_FullDecimal_SingleView | 41.2 | 8.0 | 99.7 | 97.7 | **26.3 ± 1.2** | **21.0 ± 4.3** | 23.4 | 0.3 ± 0.5 | **40.6 ± 3.1** |

- **Enlarged Grounding (MM_FullDecimal, 3-Seed Mean)**: `{"rgb_shuffle_valid_n": 97.0, "rgb_shuffle_total_n": 100.0, "rgb_shuffle_valid_tracks_image_pct": 98.95, "rgb_shuffle_unconditional_tracks_image_pct": 96.0, "rgb_shuffle_count_match_pct": 97.0, "rgb_shuffle_strict_25mm_pct": 84.0, "rgb_shuffle_matched_count_tracks_pct": 98.0, "rgb_shuffle_mismatched_count_tracks_pct": 94.0, "color_perm_pos_drift_mm": 11.11, "color_perm_hollow_invariant_pct": 99.31, "color_perm_exact_str_same_n": 0.67, "color_perm_total_n": 48.0, "binding_swap_ok_n": 41.0, "binding_swap_strict_all4_n": 41.0, "binding_swap_total_n": 48.0, "binding_swap_correct_pct": 85.41, "binding_swap_strict_all4_pct": 85.41, "binding_swap_noswap_baseline_correct_pct": 22.92, "binding_swap_noswap_baseline_strict_all4_pct": 0.0}`
