# Physel-3D v0.6.1 — Bench 11-v2 (N=100 OOD Worlds + CF-80, 3-Seed Zero-Retrain Audited)
- **Runtime**: MuJoCo `4.1.0` on `Linux-6.8.0-149-generic-x86_64-with-glibc2.35` | Total predictions (dynamic count): `5,520`, Truncated: `0`.
- **Realized Max Serialization Noise**: Noisy1.5%-100=`1.5113%`, UnseenIrregDx-100=`1.2334%`.
- **CF Stiff-Wide-Denom Exact Constant-per-dx Bound (20 pairs)**: `5/20 = 25.0%`.

| Condition | Provenance | Clean4-100 (%) | Noisy1.5%-100 (%) | UnseenIrregDx-100 (%) | Noisy E_arith Valid (N) | Direct E_quant_all | CF-80 (%) | Wide-Stiff-Denom (20) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| FullDecimal_Direct_v05Noisy | v05_noisy_supervised | 97.7 ± 0.5 | **91.7 ± 2.6** | **91.0 ± 0.8** | 0.60% (300/300) | 0.552% | **95.4 ± 0.6** | 100.0% |
| FullDecimal_Calc_v05Noisy | v05_noisy_supervised | 98.7 ± 0.5 | **92.7 ± 0.5** | **93.0 ± 0.0** | 0.59% (300/300) | 0.552% | **95.4 ± 0.6** | 100.0% |
| Opaque10_Direct_v05Noisy | v05_noisy_supervised | 0.0 ± 0.0 | **0.0 ± 0.0** | **0.0 ± 0.0** | 32.08% (300/300) | 0.277% | **0.0 ± 0.0** | 0.0% |
| CompactJSON_Direct_v04ZeroShot | v04_historical_zeroshot | 97.3 ± 1.2 | **92.3 ± 1.2** | **92.0 ± 0.8** | 0.50% (300/300) | 0.552% | **88.8 ± 2.7** | 96.7% |
