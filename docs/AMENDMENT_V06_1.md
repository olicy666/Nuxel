# Physel-3D v0.6.1 Protocol Amendment & Audit Remediation Record

- **Baseline Pre-Registration Commit**: `a3164bf` ([docs/DESIGN_V06.md](DESIGN_V06.md))
- **Immutable v0.6 Initial Execution Snapshot**: `591c1cf` (retained unmodified in git history and `results_v06_*` directories)
- **Trigger**: Round-1 post-execution academic audit by `gpt-6.3-astra --effort high` (`REVISE AND RESUBMIT`, identifying 7 P0, 8 P1, and 6 P2 findings)
- **Remediation Commit Freeze Policy**: This amendment and all v0.6.1 code/task/validator changes are frozen and committed to git **before** any v0.6.1 CPU/GPU experiment execution. Zero model weights are retrained; all 27 frozen v0.4/v0.5 LoRA adapters remain strictly read-only with pre/post SHA-256 verification.

---

## 1. Protocol Evolution Transparency (Closes P0-C)

1. **Bench 4-v2 Confirmatory Hypotheses (Unchanged from `a3164bf`)**:
   - The 3 primary confirmatory pairwise comparisons (`Physel3D_OpenLoop vs Blender_Code`, `Physel3D_OpenLoop vs Static_URDF`, `Physel3D_ClosedLoop_Full vs Blender_Code_ClosedLoop_Full`) and step-down Holm-Bonferroni FWER control at $\alpha = 0.05$ remain strictly identical to `a3164bf`.
2. **Bench 4-v2 `uncertain_fragile_lift` Anti-Shortcut Amendment (Introduced in Phase 0 of `591c1cf`, Formally Recorded Here)**:
   - Under `a3164bf`'s one-sided `z_disp >= 0.03 m` criterion, Phase 0 revealed a 100% constant-force shortcut. Phase 0 therefore introduced an overhead-shelf two-sided gentle-lift window (`0.04 <= z_disp <= 0.36 m`, `max_z <= 0.55 m`) and adjusted prior ranges (`mass_prior` `[0.26, 0.34]`, `yield_prior` `[6.4, 7.8]`, `yield_std = 0.45`, light/heavy multipliers `[0.42, 0.56]` / `[1.36, 1.52]` with safe upper cap, 13 light / 12 heavy).
   - Accordingly, all Bench 4-v2 results are reported transparently as **evaluations on the Phase-0-amended and frozen protocol** (with immutable `tasks_sha256` and `code_sha256` bound to Phase 0 and inference logs), never as an unmodified `a3164bf` task generator.
3. **v0.6.1 Serializer, Evaluator, and Control Fixes**:
   - All v0.6.1 outputs are written to dedicated versioned directories (`results_v06_1_core/`, `results_v06_1_bench4/`, `results_v06_1_scale_eval/`) while leaving `591c1cf` (`results_v06_*`) intact for full before/after auditability.

---

## 2. Itemized Closure Plan (7 P0 + 8 P1 + 6 P2)

| Audit ID | Scope | Exact v0.6.1 Fix | Execution Cost |
|---|---|---|---|
| **P0-A** | Bench 2 SWAP | Equal 3-probe / 3-site (`site_A`, `site_B`, `site_C`) budget across ALL 20 SWAP cases (`probes_used == 3` asserted); strictly label-blind 2-site consistency requiring distinct sites, physical validity, dual anomaly trigger, identical signed friction shift direction, and `|mu_B - mu_C| <= 0.15`; explicit assertion of normalized `D^2 / chi2(2, 0.999)` inside the near-threshold band. | CPU rerun (`results_v06_1_core/`) |
| **P0-B** | Bench 4 Manifest & Serializers | Strict `yaml.safe_load`-valid PhysIR; executable `Blender_Code` (`obj` defined before `obj.scale`, verified via `ast.parse` + isolated mock-`bpy` execution); single-root connected `Static_URDF` (`world -> table` fixed joint, full `<inertial>`, structured `<physel_meta>`); geometry controls (`PointCloud`, `3DGS`) computed from real sampled surface geometry; true 3-way structured parser field-by-field roundtrip; full Round-1 9-condition `(sys, usr)` + chat-template token ID swap invariance (`900/900`). | CPU Phase 0 + 1-GPU rerun (`results_v06_1_bench4/`) |
| **P0-C** | Bench 4 Amendment | This timestamped amendment frozen before v0.6.1 inference, plus `tasks_sha256 + code_sha256` binding. | Docs + code freeze |
| **P0-D** | Bench 7 Matched Controls & Ray Audit | All 15 envelope-matched solids (8 cups + 7 bowls) cloned directly from actual hollow GT vessels with ONLY negative physels deleted (100% identical outer `eps/size/pos/quat`, asserted); independent 0.25 mm fine per-ray-ID verification across 30 stratified shapes (`14,700` matched rays: hit/miss agreement, `p50/p99/max` depth diff); explicit disclosure of depth + simulated GT SDF normals and wall-specificity trade-off. | CPU rerun (`results_v06_1_core/`) |
| **P0-E** | Bench 1 Metric & Budget Fairness | True unified Euclidean zero-level surface distance for Physel-3D (Newton-projected surface footpoints + dense zero-level `cKDTree`), reporting raw implicit radial SDF RMSE separately; evaluate BOTH equal-budget `Surface-Only` (`free_space_points=None`) AND `+FreeSpace Rays`; Newton-tighten composite GT surface sampling to `< 0.5 mm`; report `distinct_support_points` on Gaussian Proxy. | CPU rerun (`results_v06_1_core/`) |
| **P0-F** | Bench 12 RGB-Shuffle | Strict 100-element bijective fixed-point-free derangement (`28` matched singles + `24` matched two-objs + `24<->24` cross-count bijection; asserting `len(set(img)) == 100`, `set(img) == set(txt)`, `all(a != b)`). Reuse all other `3,888` verified predictions; run ONLY `300` new frozen `MM_FullDecimal` RGB-Shuffle predictions on 1 free GPU. | 1-GPU (~4 min) + CPU MuJoCo re-eval |
| **P0-G** | Bench 11 UnseenIrregDx Raw GT | Persist exact failing `world_id`s, failing sub-criteria, and MuJoCo trajectory diagnostics for Raw GT (`1/100`) and Decimal Quotient Oracle (`7/100`), check set overlap, report full `N=100` primary results PLUS `99/100` Raw-GT-valid sensitivity analysis (reusing all `5,520` raw predictions); rename `oracle_ceilings` -> `oracle_references`. | CPU re-audit (`0` GPU) |
| **P1-1** | Bench 4 Prior AUC | Add 1,000-trial fixed-ratio label permutation test for lift/push LOO & univariate AUCs AND independent `N=1,000` generator-level direction-leakage check (`~0.50`). | CPU Phase 0 |
| **P1-2** | Bench 4 Phase 0 Gates | Bind cache strictly to `tasks_sha256 + code_sha256`; assert Layer 2 probe oracle, all Layer 3 ceilings, and `N=1,000` generator check; use exact wording `best_tested_constant_force` & `evaluated_prior_mean_analytical`. | CPU Phase 0 |
| **P1-3** | Bench 4 Physics & Parser | Rotated-bbox lowest-point initial gap check; explicit `< 0.5 rad/s` final angular speed check in `MuJoCoVerifier` & Bench 4; `mj_forward` after final `mj_step`; remove analytical `micro_squeeze` from Bench 4 probes; strict single-JSON parser (`parse_strict_llm_json`) rejecting trailing text; log tokenizer & chat-template SHA-256. | CPU + 1-GPU Bench 4 |
| **P1-4** | Bench 3 Scaling & Traj | Scale strictly `[0.50, 2.00]`; strict `Fy = 25 * s^2` on `material_preserving` (`m_0 = 0.28 kg` ensuring `Fy > 2.5 * F_req` without switching to `s^3`); independent dimensionless free-fall formula; per-timestep `max_t ||x_dimless(t) - x_SI(t)||` check; noisy-15% across ALL 4 policies. | CPU rerun |
| **P1-5** | Bench 2 Naming & Cluster CI | Rename `safe_calibration_success`; use 30-twin-pair cluster bootstrap 95% CIs on twin metrics and crush rates. | CPU rerun |
| **P1-6** | Bench 5 & 6 Verification | Bench 5 strict edge-by-edge endpoint & attribute multiset equivalence; Bench 6 expanded 8 full-3D/boundary quaternion stress classes + `per_world_records` persistence. | CPU rerun |
| **P1-7** | Bench 11 CF-80 Sweep & Sign Test | Full interval-endpoint sweep over all `{0.95*k, 1.05*k}` critical values + exact `evaluate_bench11_cf40` pair criterion scoped explicitly to `cf_stiff_wide_denom` (20 pairs) constant-per-dx family (`5/20 = 25.0%`); log exact world-level sign test (`p=0.125`) on `UnseenIrregDx` Calc vs Direct. | CPU re-audit |
| **P1-8** | Tier C Overlap, Noise, RGB | Full layered overlap audit across ALL suites & fields; fix stale `Color-Perm-48` prompt hashes; verify Qwen3-VL tokenized prompt SHA-256 on all `60/60` `Vis-CF-60` pairs; report realized `1.5113%` max noise & BOTH unconditional and `<25 mm` RGB-Shuffle metrics. | CPU + 300 GPU preds |
| **P2-1..6** | Stats, Precision, Provenance | Exact Wilson / Newcombe docstrings; exact pooled Binding-Swap (`123/144 = 85.42%`); separate Blind vs Opaque CIs; `nominal +3% added outliers (7/247 = 2.83%)`; shard/dataset/adapter SHA-256 fingerprints; dynamic `total_predictions` assertions. | Code + report |
