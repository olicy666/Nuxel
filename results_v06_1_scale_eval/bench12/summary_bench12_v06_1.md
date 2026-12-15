# Physel-3D v0.6.1 — Bench 12-v2 (N=100 Stratified MM-Hard + Balanced Vis-CF-60 + Bijective Grounding)
- **Runtime**: MuJoCo `4.1.0` on `Linux-6.8.0-149-generic-x86_64-with-glibc2.35` | Total predictions (dynamic count): `4,188`, Truncated: `0`.
- **Audits**: Bijective RGB-Shuffle-100=`True` (100/100 unique, 0 fixed points), Color-Perm fresh hashes=`48/48`, Vis-CF-60 Qwen3-VL tokenized SHA-256=`60/60`.

| Condition | Pos MAE (mm) | Ext MAE (mm) | Hollow F1 (%) | Mat<5% (%) | S_joint_dyn_vis (%) | S_joint_full_vis (%) | Family-Macro full_vis (%) | S_joint_full_strict (%) | Vis-CF-60 (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MM_Blind_TextOnly | 188.9 | 17.5 | 39.2 | 83.3 | **0.3 ± 0.5** | **0.0 ± 0.0** | 0.0 | 0.0 ± 0.0 | **0.0 ± 0.0** |
| MM_Opaque10 | 30.5 | 9.4 | 98.3 | 0.0 | **0.0 ± 0.0** | **0.0 ± 0.0** | 0.0 | 0.0 ± 0.0 | **54.4 ± 4.4** |
| MM_FullDecimal | 14.6 | 7.6 | 98.3 | 98.0 | **84.0 ± 8.5** | **50.7 ± 10.3** | 51.2 | 2.0 ± 0.8 | **65.0 ± 0.0** |
| MM_CompactJSON | 14.2 | 7.3 | 99.0 | 99.3 | **84.3 ± 2.6** | **50.7 ± 11.6** | 50.5 | 1.3 ± 0.9 | **65.0 ± 2.4** |
| MM_FullDecimal_SingleView | 41.2 | 8.0 | 99.7 | 97.7 | **26.3 ± 1.2** | **21.0 ± 4.3** | 23.4 | 0.3 ± 0.5 | **40.6 ± 3.1** |

- **Separate Clustered 95% CIs (`S_joint_full_vis`)**: vs Blind `+50.67 pp [+43.67, +57.33]` | vs Opaque10 `+50.67 pp [+44.00, +57.33]`.
- **Bijective Grounding (Pooled Exact, MM_FullDecimal 3 Seeds)**: RGB-Shuffle unconditional centroid-tracking=`96.0%` (`288/300`), strict `<25 mm`=`83.67%` (`251/300`); Binding-Swap strict=`85.42%` (`123/144`) vs No-Swap=`0.0%` (`0/144`).
