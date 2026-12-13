# Physel-3D v0.4 Design Specification: Closest-to-Identity Canonicalization, Unseen Continuous-Law Generalization & 3-Seed Rigor (Bench 10)

**Status**: Approved (`GO after revision`) following adversarial review by `gpt-6.3-astra --effort high`  
**Baseline Commit**: `2405b67` (v0.3 + full P0 audit closure, 36/36 server tests green)

---

## 1. Key Upgrades Closing All v0.3 P1 & Astra-High Design Gaps

1. **Closest-to-Identity Geodesic Canonicalization (`physel3d/canonical.py` + `physel3d/tokenizer.py`)**:
   - Replaces v0.3 size-sorting octahedral/D4 selection (`s_new[0] >= s_new[1] >= s_new[2]`) with size-independent **closest-to-identity geodesic selection** over the full chiral octahedral (`O_24`) / dihedral (`D4_Z`) orbit:
     - Compute `max_tr = max(trace(R @ P))`, retain the explicit tolerance tie-set `trace(R @ P) >= max_tr - 1e-6`, and select the unique maximizer of `_matrix_key(R @ P, decimals=6)` (no brittle `round(trace, 6)` boundary jumps; `||R_i - R_j||_F >= 2.0` within an orbit).
     - Preserves upright world-aligned boxes & tables at `q = [1, 0, 0, 0]` regardless of `ty > tx` or `sz > sy`, closing the v0.3 `S_joint_dyn (93.8%)` vs. `S_joint_full (66.7%)` gap while keeping exact `O_24` symmetry invariance (`Bench 5 = 240/240`).
   - **Quantization-Aware Fixed-Point Check (`45°` 2-Cycle Fix)**:
     - Inside decimal smallest-3 quaternion quantization, candidate grid points `(ia, ib, ic)` must ALSO keep the decoded physel strictly inside the same canonical cell under `canonicalize_physel`, eliminating the `sin(22.5°)=0.38268 -> 0.3827 (45.002°)` 2-cycle.
   - **Complete World Tie-Break Keys**:
     - `_physel_key` and `_body_tie_key` include material uncertainty `std` (`mass`, `friction`, `stiffness`, `yield_f`), `fill_ratio`, `container_id` presence, and `parent_pid` rank so bodies differing only in uncertainty canonicalize uniquely.
   - Retains `canon_mode="size_sorted"` as an explicit toggle for direct 3-seed head-to-head ablation (`v0.3 Size-Sorted` vs. `v0.4 Closest-Identity`).

2. **Bench 10: True OOD Continuous-Law Protocol & 48 Independent Counterfactual Pairs (`physel3d/factory.py`)**:
   - **Disjoint Continuous Gravity Bands (`0.01 m/s²` grid)**:
     - Train: `|g| ∈ [1.50, 3.20] ∪ [6.50, 10.20] m/s²`.
     - Held-Out OOD Test & CF: **Interpolation gap** `[3.80, 5.80] m/s²` + **Extrapolation band** `[10.80, 12.20] m/s²` (strictly disjoint from train; upper bound `12.20` guarantees `1.45 × 0.60 × 12.20 = 10.61 N < 11.0 N` rigid yield so continuous `Original_GT` passes 100% cleanly). Interpolation vs. extrapolation subsets are reported separately.
   - **Strictly Disjoint Unseen Probe Loads & Post-Audit Protocol Record**:
     - Normal load `N_load`: Train continuous `0.01 N` grid over `[1.50, 2.60] ∪ [4.00, 5.20] N` (232 unique values in frozen Bench 10 corpus); Held-Out Test & CF `[2.90, 3.70] ∪ [5.70, 6.30] N` (strictly disjoint from train).
     - Spring indentation `dx`: Train `{0.5, 0.8, 1.0, 1.5, 1.6, 2.5} mm` (6 values); Held-Out Test & CF `{1.2, 2.0} mm` (`max F_comp = 2700 × 0.002 = 5.40 N < 6.6 N` minimum cup yield — 100% strictly linear-elastic on all OOD test & CF objects).
     - *Frozen-Corpus Audit Disclosure (H4)*: In the frozen Bench 10 training set (`1,606` dynamic objects), `28` spring probes (`k·dx > F_yield`) and `24` normal-load probes (`N_load > F_yield`) exceeded `F_yield` before the post-audit elastic cap was added to `sample_procedural_world_v04()`; **0%** of OOD Test-48 and CF-48 probes exceeded `F_yield`.
     - *Scope & Anti-Shortcut Disclosure (C1)*: Because the fixed 2-decimal parameter grid with 4-decimal exact products admits a discrete modular-suffix decoder (`MG mod 1000`) and narrow stiffness pair clusters (`[1503, 1614]` vs `[2505, 2690]`), Bench 10 establishes **high-precision, denominator-sensitive held-out numerical inversion across unseen gravities, loads, indentations, and disjoint material bands**, NOT arbitrary-precision continuous arithmetic or general symbolic physical reasoning.
     - All 4 material target bands remain strictly disjoint across train vs. test/CF (`0` raw and encoded overlap across all codecs); `planetary_lift_scene` samples across `mass_all` in both train and test/CF to eliminate archetype–mass drift.
   - **48 Independent 1-Factor Counterfactual Pairs (6 × 8, Closing the Numerator-Lookup Shortcut)**:
     1. `cf_gravity_denom` (8 pairs): **Fixed exact integer-product `W = m_A g_A = m_B g_B`**, ONLY unseen `|g|` varies (`[10.80, 12.20]` vs. `[3.80, 5.80]`).
     2. `cf_friction_num` (8 pairs): Fixed unseen `N_load`, ONLY `F_break` varies (`k`, `m`, `yield`, geom invariant).
     3. `cf_friction_denom` (8 pairs): **Fixed exact `F_break = 10 μ_L μ_H`**, ONLY unseen `N_load` varies (`N_A = 10 μ_H ∈ [5.70, 6.30]`, `N_B = 10 μ_L ∈ [2.90, 3.70]`, 8 distinct `(μ_L, μ_H)` pairs).
     4. `cf_stiffness_num` (8 pairs): Fixed unseen `dx`, ONLY `F_comp` varies (`μ`, `m`, `yield`, geom invariant).
     5. `cf_stiffness_denom` (8 pairs): **Fixed exact `F_comp = k_A × 0.0020 = k_B × 0.0012`**, ONLY unseen `dx` varies (`2.0 mm` vs. `1.2 mm`, 8 distinct pairs).
     6. `cf_wall_only` (8 pairs): ONLY hollow wall varies (`wall_A ∈ {7, 8, 9} mm` vs. `wall_B ∈ {13, 14, 15} mm`); evaluator dynamically checks exact `(Δw, Δw/2, Δw)` and absolute GT geometry.

3. **Strictly Equal-Information System Prompts, Stratified `1:1:2` Mixed Training & 3-Seed Rigor**:
   - All codecs share an identical verbatim physics & field-semantic specification (defining all 6 `F`, 3 `B`, 20 `P` including `meta`/`parent`, and 7 `EJ` slots), differing solely in exact codec serialization/quantization rules (including `RANGES`, `log10`, symmetric odd-grid `1022` vs. `1023`, and decimal ties-to-even).
   - **Stratified `SI:Easy:Hard ≈ 1:1:2` Mixed-Prompt Training**: Stratified by `(archetype, gravity_band)` to eliminate `index % 3` confounding; epoch 2 swaps Hard world assignments so every world receives Hard supervision exactly once (actual frozen-corpus counts after MuJoCo rejection sampling: Epoch 1 `295 / 295 / 610`, Epoch 2 `307 / 303 / 590`, total `602 SI : 598 Easy : 1200 Hard`). Fixed prompt schedule across all codecs and seeds. Note that `FullDecimal_Calc` matches sample count and optimizer steps (`S=150`) while adding `+28.4%` supervised target tokens (`970,219` vs `755,526`).
   - **Two-Wave 3× RTX 4090 Protocol (`seeds = 42, 123, 2026`, 1 GPU/seed, seed-isolated adapters & JSON keys)**:
     - **Wave 1 (Core Codec Matrix, 3 seeds × 3 primary codecs, `N=1200, S=150`)**: `Opaque10_Direct`, `FullDecimal_Direct`, `CompactJSON_Direct` evaluated on ALL 4 suites (`SI-48`, `Easy-48`, `OOD-Hard-48`, `CF-48` = 96 arms).
     - **Wave 2 (Controlled Ablations, 3 seeds)**:
       - `FullDecimal_Calc` (`N=1200, S=150`): identical inputs/steps, model-emitted `<calc>...</calc>` before `<W>...</W>` (no external calculator or GT injection), comparing explicit `<calc>` scratchpad vs. direct held-out parameter inversion.
       - `FullDecimal_OldCanon_N400_S100` (v0.3 size-sorted) vs. `FullDecimal_NewCanon_N400_S100` (v0.4 closest-identity) head-to-head canonicalization proof!
   - **Pre-Registered Statistics**: Primary metric = `S_joint_full` (plus `S_joint_dyn`, per-param exact/1%/3%/5% accuracy, `CF-48` joint pass, interpolation vs. extrapolation gravity breakdown, world-clustered & pair-clustered paired-difference bootstrap 95% CIs, and per-seed mean ± std across all 3 seeds).
