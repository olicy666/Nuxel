# Physel-3D v0.5 Design Specification (Revised Post-Astra-High Review): Noisy Non-Divisible Arithmetic Stress Testing (Bench 11) & Decorrelated End-to-End Multimodal RGB → Physel-3D Compilation (Bench 12)

**Status**: Revised (`GO AFTER REVISION` — 100% of `gpt-6.3-astra --effort high` P0-1..P0-7 & P1-1..P1-7 findings incorporated)  
**Baseline Commit**: `a534f45` (Physel-3D v0.4 accepted+done, 41/41 server tests green, MuJoCo `4.1.0`, Blender `5.0.1`)  
**Hardware Reality (`hznu-server`)**:
- Available GPUs: **3× RTX 4090 (GPUs 0, 1, 3)** (`16 MiB` used / `24.5 GiB` total each; GPU 2 belongs to another lab user — NEVER touch GPU 2).
- Blender `5.0.1` headless `CYCLES` CPU (`48` CPU cores, `samples=16`, `max_bounces=2`, `448×448` RGB) across 12 workers.
- `Qwen3-VL-4B-Instruct` LoRA (`micro_batch=1, grad_accum=16`, `r=16, alpha=32` targeting LLM attention/MLP + `visual.merger` + `visual.deepstack_merger_list`; ViT backbone strictly frozen).
- **Realistic 3-GPU Wall-Clock Budget**: **5–7 hours** total (`Wave 11A ~55–65 min`, `Wave 11B ~110–145 min`, `Wave 12 ~110–150 min`, `Phase 0 / Render / MuJoCo Eval ~30–40 min`).

---

## Part I — Bench 11: Noisy / Non-Divisible / Variable-Precision Numerical Inversion Stress Test

### 1.1 Scientific Goal & Claim Discipline
Close v0.4 Finding C1 by testing **noisy, non-divisible, variable-precision held-out numerical inversion & counterfactual sensitivity across unseen denominators**, rigorously eliminating both the exact 4-decimal `MG mod 1000` modular-suffix shortcut and the narrow constant-per-`dx` stiffness shortcut.

### 1.2 Elastic Repair of Frozen v0.4 Base Worlds (P0-3)
- Freeze all geometry, materials, world IDs, and physical GT of the v0.4 train (`N=1200`) and test (`N=48`) worlds.
- Deterministically repair non-elastic probes (`39` spring + `51` normal-load train objects; `1` test object `test_0023` where `N=6.21 >= 0.90 × 6.6 = 5.94`) using exact integer `< 0.90 · F_yield` bounds (`factory.py`), and remap training `dx` values onto `V05_NOISY_TRAIN_DX_MM` (`588` total train probe updates, including `512` originally elastic probes remapped to exclude `{0.5, 1.0} mm`).
- Save `probe_repair_diff.json` and evaluate ALL adapters on the repaired clean control (`Clean4-Elastic`) so probe fixes are never confounded with noise!

### 1.3 Six Adversarial Evaluation Suites (Including Format & Denominator Isolation Controls)

All noisy observations enforce **post-serialization exact integer non-divisibility (P0-1)**: for serialized 3-decimal `y_obs` (`Y = round(1000 * y_obs)`), gravity `G = round(100 * |g|)`, normal load `N_c = round(100 * N_load)`, and indentation `D = round(10 * dx_mm)`:
- `10 * Y_W % G != 0`
- `10 * Y_F % N_c != 0`
- `10 * Y_C % D != 0` (checked on BOTH arms for denominator CF pairs; noise resampled deterministically from `|δ| ∈ [0.005, 0.015]` until strictly non-divisible; rejection stats & final noise distribution logged in Phase 0!).

| Suite | Worlds / Pairs | Purpose |
|---|---:|---|
| `Clean4-Elastic` | 48 worlds | Elastic-repaired 4-decimal clean control baseline |
| `Round2` | 48 worlds | 2-decimal rounded numerators (`%.2f`), destroying 3rd/4th digits |
| `Round2-Pad4` | 48 worlds | Same 2-decimal rounded values formatted as `%.4f` (`1.5400`), isolating digit-length formatting shift vs. lost precision (P1-2) |
| `Noisy1.5%` | 48 worlds | 3-decimal non-divisible sensor noise on `W, F_break, F_comp` (pre-serialization sampling range `±[0.5%, 1.5%]`; post-3dp realized range `[0.511%, 1.506%]`) |
| `UnseenDx-Clean4` | 48 worlds | Brand-new unseen irregular `|g|, N_load` + unseen `dx ∈ {1.3, 1.7, 2.3} mm` (`< 0.90·F_yield`) with **0% noise** (4-dec), isolating unseen-denominator shift vs. sensor noise (P1-2) |
| `UnseenIrregularDx` | 48 worlds | Same brand-new unseen irregular `|g|, N_load, dx ∈ {1.3, 1.7, 2.3} mm` WITH strictly non-divisible 3-decimal sensor noise (pre-serialization sampling range `±[0.4%, 1.2%]`; post-3dp realized range `[0.390%, 1.221%]`)! |
| **`Stress-CF40-WideNoisy`** | **40 pairs (80 arms)** | 8 `cf_grav_noisy_denom` + 8 `cf_fric_noisy_denom` + **16 `cf_stiff_wide_denom`** + 8 `cf_stiff_wide_num` — ALL 3-decimal strictly non-divisible noisy readings, randomized A/B presentation order, byte-identical non-intervened fields & noise! |

**Provable `Best_Constant_Per_Dx <= 25%` Construction for `cf_stiff_wide_denom` (16 pairs, P0-2)**:
- Explicitly defines v0.5 upper extrapolation stiffness band **`[3550, 4050] N/m`** (disjoint from v0.4 train `[600, 3400]` and v0.4 test `[1350, 1650] ∪ [2500, 2700]`; CF-40 additionally spans held-out sub-bands `[1265, 1730]` and `[2462, 2728]` strictly disjoint from train).
- **8 Forward Shared-`dx_A` Pairs** (`dx_A = 2.3 mm` shared across ALL 8 pairs; 2 independent rigid scenes per tier):
  - Tier 1: `(dx_A=2.3, k_A=1265)` vs `(dx_B=1.1, k_B=2645)` (`F_clean = 2.9095 N`)
  - Tier 2: `(dx_A=2.3, k_A=1404)` vs `(dx_B=1.3, k_B=2484)` (`F_clean = 3.2292 N`)
  - Tier 3: `(dx_A=2.3, k_A=1557)` vs `(dx_B=0.9, k_B=3979)` (`F_clean = 3.5811 N`)
  - Tier 4: `(dx_A=2.3, k_A=1727)` vs `(dx_B=1.1, k_B=3611)` (`F_clean = 3.9721 N`)
  - Adjacent `k_A` ratios all exceed `1.05 / 0.95 = 1.105263`, so 5% intervals are strictly disjoint -> **any constant `k(2.3)` hits at most 2/8 = 25%!**
- **8 Reverse Shared-`dx_B` Pairs** (`dx_B = 1.1 mm` shared across ALL 8 pairs; 2 independent rigid scenes per tier; Tier 1/2 refined to `2462 / 2728 N/m` to keep clean physical GT `2462 N/m` in `opaque_10bit` bin 408 strictly separate from noisy train `2424 N/m` in bin 407, while transparently disclosing that 2 noisy CF observed-quotient arms `2434 / 2438 N/m` fall in bin 407):
  - Tier 1: `(dx_A=1.9, k_A=1425)` vs `(dx_B=1.1, k_B=2462)` (`F_clean = 2.7075 / 2.7082 N`, bin 408)
  - Tier 2: `(dx_A=2.1, k_A=1429)` vs `(dx_B=1.1, k_B=2728)` (`F_clean = 3.0009 / 3.0008 N`, bin 415; `2728/2462 = 1.1080 > 1.1053`)
  - Tier 3: `(dx_A=2.3, k_A=1699)` vs `(dx_B=1.1, k_B=3553)` (`F_clean = 3.9083 N`)
  - Tier 4: `(dx_A=2.7, k_A=1618)` vs `(dx_B=1.1, k_B=3971)` (`F_clean = 4.3681 N`, `4.37 << 19 N` rigid yield!)
  - Adjacent `k_B` ratios all exceed `1.105263` -> **any constant `k(1.1)` hits at most 2/8 = 25%!**
- Combined across all 16 pairs, **`Best_Constant_Per_Dx_Oracle <= 25.0%`** (verified exhaustively in Phase 0 Gate 03!).

### 1.4 Wave 11A & Wave 11B Matrix + Three-Error & Five-Attack Reporting
- **Wave 11A (Zero-Shot Stress Eval of 12 Saved v0.4 Adapters, 3 seeds `42/123/2026`)**:
  - `Opaque10_Direct`, `FullDecimal_Direct`, `CompactJSON_Direct`, `FullDecimal_Calc` evaluated on all 7 suites above.
- **Wave 11B (Noisy-Trained v0.5 Models, `N=1200, S=150`, 3 seeds `42/123/2026`, observed-quotient supervision)**:
  - Training `DerivedHard` mix: **20% clean 4-dec + 40% `Round2` + 40% strictly non-divisible `Noisy1.5%` 3-dec** (using training `dx ∈ {0.7, 0.8, 1.4, 1.5, 1.6, 2.2, 2.5} mm` strictly disjoint from ALL test `dx ∈ {0.9, 1.1, 1.2, 1.3, 1.7, 1.9, 2.0, 2.1, 2.3, 2.7} mm`, and avoiding `dx ∈ {0.5, 1.0}` on noisy 3-dec where integer stiffness quotients are forced!).
  - Deterministic supervision target: observed-quotient world (`FullDecimal` uses rounded `q_target`, `Opaque10_Direct_v05Noisy` uses two-stage `encode_world_codec(w_q, "opaque_10bit")`; `eval_bench11.py` reports BOTH direct per-codec `E_quant(Q_codec(q*))` and two-stage `E_quant`!). Historical Wave 11B frozen training corpus used float-division pre-rounding (17 stiffness half-integer exceptions across 16 worlds vs exact `Decimal` ties-to-even; evaluator explicitly audits both frozen and Decimal-corrected oracles).
  - Conditions (× 3 seeds): `Opaque10_Direct_v05Noisy`, `FullDecimal_Direct_v05Noisy`, `FullDecimal_Calc_v05Noisy`.
- **Mandatory Metrics & Phase 0 Attacks**:
  - **Three Errors (P1-1)**: `E_arithmetic = |q_hat - q*| / q*`, `E_physical = |q_hat - q_GT| / q_GT`, `E_quant = |Q_codec(q*) - q*| / q*`, plus `Codec-Optimal Exact`, `Noisy_Quotient_Oracle` MuJoCo ceiling, and `<calc>` operand-copy / equation / write-consistency accuracy + supervised token count!
  - **Five Diagnostic Shortcut Attacks (P0-1)**: `Suffix_Interval_Search`, `Band_Prototype`, `Candidate_Product_Match`, `Denominator_Only`, `Coarse_Reciprocal_LUT`, plus `Best_Constant_Per_Dx_Oracle` (`<= 25%`) and `CF_Numerator_Only_Oracle` (`0%` on Denom-32).
  - **Composite MuJoCo Cache Key (P1-7)**: `(suite, world_id, gt_hash, gravity, probe_cfg, mujoco_version)`.

---

## Part II — Bench 12: Decorrelated End-to-End Multimodal RGB → Physel-3D Compilation

### 2.1 Redesigning for Zero Explicit Text-Geometry Fields & Byte-Identical Visual CF (P0-4)
Reusing v0.4's fixed-archetype scenes leaked `88.9%` Hollow F1 from text alone (because `elastoplastic` was always a hollow cup and `2 rigid` was always stacked). Bench 12 therefore builds a **geometry-free-prompt multimodal dataset (`N=1200` train + `N=48` OOD test + `24` Byte-Identical-Text Visual Counterfactual pairs)** using the exact same strictly disjoint v0.4 material & gravity bands:

1. **Per-World Random Color Permutation**: Sample from 6 distinct matte colors (`crimson`, `cobalt`, `emerald`, `amber`, `violet`, `teal`) WITHOUT replacement per world, independent of regime, shape, hollowness, object role, or prompt line order.
2. **Independent Regime × Shape × Hollowness (Single-Object) & Object-Count Prior Disclosure**:
   - Single-object entities sample `regime ∈ {rigid, elastoplastic}` independently of `shape ∈ {rounded_box, solid_cylinder, hollow_cup, hollow_bowl}` (`50.0%` hollow on single-object train scenes).
   - Two-object scenes pair solid stacked boxes (`two_obj_stacked`) with mixed solid/hollow side-by-side scenes (`two_obj_side_by_side`), yielding a `24.9%` (`199/800`) train / `37.5%` (`12/32`) test per-object hollow rate on 2-object scenes (disclosed explicitly; zero explicit geometry terms appear in any prompt).
3. **Balanced 2-Object Topology (50% Stacked / 50% Side-by-Side)**:
   - 2-object scenes are balanced 50/50 between stacked and side-by-side with randomized color assignment, randomized prompt line order, and shared mass bands across upper/lower roles.
4. **6 Non-Articulated Tabletop Families (Implemented Scope)**: Bench 12 implements 6 balanced tabletop families (`single_solid_box`, `single_solid_cyl`, `single_hollow_cup`, `single_hollow_bowl`, `two_obj_stacked`, `two_obj_side_by_side`) with 6 colors (`crimson`, `cobalt`, `emerald`, `amber`, `violet`, `teal`). Articulated drawers are deferred to future work; normal scenes carry an object-count prior (50% hollow single-object vs ~25% hollow 2-object, since stacked pairs are solid boxes), while the 24 byte-identical-text Visual CF pairs enforce exact zero text difference (`SHA256(text_A) == SHA256(text_B)`).
5. **24 Byte-Identical-Text Visual Counterfactual Pairs (`SHA256(text_A) == SHA256(text_B)`, P0-4)**:
   - `vis_cf_hollow_vs_solid` (8 pairs): Identical text prompt; Arm A is hollow (`wall ∈ [8, 12] mm`), Arm B is solid of identical outer dimensions.
   - `vis_cf_stacked_vs_side` (8 pairs): Identical text prompt; Arm A has Object 2 stacked atop Object 1, Arm B has Object 2 placed side-by-side on the table.
   - `vis_cf_thin_vs_thick_wall` (8 pairs): Identical text prompt; Arm A has thin wall (`7–8 mm`), Arm B has thick wall (`15–17 mm`, `Δw >= 7 mm`).
   - **Under deterministic decoding on byte-identical text inputs without side channels, a text-only blind model is mathematically capped at `0.0%` on all 24 Visual CF pairs** (empirically verified: all `72/72` blind arm-pairs produce identical outputs across all 3 seeds).
6. **Three Inference-Only Visual Grounding Interventions (P1-5)**:
   - `RGB-Shuffle` (swap test images with a different world's images — predicted geometry must track the image!).
   - `Color-Permutation` (re-render with permuted colors & matching permuted text color tags — predicted `PhyselWorld` must remain invariant!).
   - `Binding-Swap` (keep 2-object RGB fixed, swap the physical measurements between the two color tags — predicted geometry stays fixed while materials swap between bodies!).

### 2.2 Zero-Clipping Calibrated Dual-View Blender `5.0.1` Cameras (`448×448`, P0-5)
Explicit fixed Blender camera invariants: `sensor_fit='HORIZONTAL'`, `sensor_width=36.0 mm`, `pixel_aspect=1:1`, `shift_x=shift_y=0.0`, **`448×448` RGB** (exact multiple of `32 px` for Qwen3-VL's patch-16 + merge-2 = 196 merged visual tokens/image, verified via `image_grid_thw` in Phase 0!), **physically rendered synthetic RGB** via Blender `5.0.1` `CYCLES` (`device='CPU'`, `samples=16`, `max_bounces=2`):
- **View 1 (`oblique_full.png`, `448×448`) — Full-Table Elevated Oblique Camera**:
  - `loc = (1.30, -1.30, 1.50)`, `target = (0.0, 0.0, 0.04)`, `lens = 32.0 mm` (pitch `38.4°`, distance `2.35 m` -> **0 / 1,296** table or object clipping!).
- **View 2 (`topdown_zoom.png`, `448×448`) — High-Resolution Overhead Workspace Camera**:
  - `loc = (0.0, 0.0, 0.972)`, `target = (0.0, 0.0, 0.0)`, `lens = 35.0 mm` -> exact `1.000 m` horizontal span (`[-0.50, +0.50] m`), **`2.23 mm/px`**, so `7 mm` thin walls = `3.1 px` and `16 mm` thick walls = `7.2 px` (`Δw >= 7 mm` = `>= 3.1 px`)! All dynamic objects are constrained within `[-0.30, +0.30] m` (`edge <= 0.43 m < 0.50 m` -> **0 / 1,296** dynamic clipping!).
  - Tabletop carries a deterministic procedural **10 cm metric checkerboard grid** + subtle `+X` (red) / `+Y` (green) origin ticks at `(0, 0, 0)`.
- **Phase 0 Gate 08**: Analytical 3D vertex-projection audit over ALL `1,296` worlds BEFORE rendering, logging clipping counts (`assert 0`), min/mean projected object area, and min/mean projected wall-thickness pixels!

### 2.3 Bench 12 Controlled Matrix (3 Seeds `42 / 123 / 2026`, `N=1200, S=150`, GPUs 0, 1, 3)
- LoRA `r=16, alpha=32` targeting `.*language_model.*(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)|.*merger.*linear_fc[12]` (ViT backbone strictly frozen — verified 0 trainable ViT params in Phase 0 Gate 12!), stratified `MM-SI : MM-OOD-Hard = 1 : 1`.
- **5 Controlled Conditions (× 3 seeds)**:
  1. `MM_Blind_TextOnly` (`FullDecimal`, NO images)
  2. `MM_Opaque10` (Dual-View RGB → `opaque_10bit`)
  3. `MM_FullDecimal` (Dual-View RGB → `full_decimal`)
  4. `MM_CompactJSON` (Dual-View RGB → `compact_json`)
  5. `MM_FullDecimal_SingleView` (View 1 Oblique ONLY → `full_decimal`) + inference-only `TopDown-Only` diagnostic on `MM_FullDecimal`!
- Evaluated on: `MM-SI-48`, `MM-OOD-Hard-48`, `Vis-CF-24` (48 arms), `RGB-Shuffle`, `Color-Permutation`, and `Binding-Swap`!

### 2.4 Bench 12 Metrics, Wall-Thickness Baselines & Proper Bootstrap (P0-6, P1-6)
- Preserve exact v0.4 `S_joint_dyn` & `S_joint_full` (`pos < 15 mm`, `ext < 8 mm`, `table_ext < 8 mm`, `cav < 5 mm`, `216-pt SDF >= 95%`, `eps < 0.05`, `Mat < 5%`, `GT-Rollout`).
- Report independent visual-tolerance metrics:
  - `S_joint_dyn_vis` (`pos < 25 mm`, `ext < 15 mm`, exact hollow-presence match, `Mat < 5%`, `MuJoCo Rest-Stable`) and `S_joint_full_vis` (+ `table_ext < 25 mm`), explicitly reporting `invalid_parse_pct` and `unmatched_object_pct`.
  - Continuous 3D geometry errors: dynamic `pos_mae_mm` / `pos_median_mm`, `ext_mae_mm`, `table_ext_mae_mm`, `Hollow F1 / Precision / Recall`, `wall_mae_mm`, **Wall-Region Boundary SDF Agreement** (sampled strictly in the rim/shell neighborhood, avoiding background inflation!), AND explicit diagnostic baselines: **`Fixed_10mm_Wall_Baseline`**, **`Solid_NoCavity_Baseline`**, **`Empty_Space_Baseline`**!
  - `Vis-CF-24` pass rates (`Hollow/Solid`, `Stacked/Side`, `Thin/Thick Wall` with `Δw_pred > 0` & `|Δw_pred - Δw_gt| < 3 mm`).
- **Type-Safe Clustered Bootstrap (`B=10,000`, P1-6)**:
  - Exact seed set validation `seeds == {42, 123, 2026}`.
  - Binary metrics -> paired cluster mean diffs; continuous MAE -> real float diffs; medians & Hollow F1 -> recomputed inside each resample; CF pairs -> pair-level clusters.
- **Qualitative Gallery (`fig14_v05_multimodal_gallery.png`)**: Pre-registered fixed scene IDs (`mm_test_0002..0005`, covering both successes and failures!) showing `Input View 1 | Input View 2 | Re-Rendered Predicted Physel-3D (Fixed View 1 + Novel 3rd View; object visualization colors assigned from GT metadata) | MuJoCo Metrics`.

---

## Part III — Mandatory 12-Gate Phase 0 Checklist (Before Any GPU Training)
1. **Gate 01**: 100% of Bench 11 & Bench 12 final probes strictly satisfy exact-integer `< 0.90 · F_yield`.
2. **Gate 02**: 100% of declared non-divisible noisy fields pass post-serialization integer divisibility checks (`10·Y_W % G != 0`, `10·Y_F % N_c != 0`, `10·Y_C % D != 0`).
3. **Gate 03**: `Best_Constant_Per_Dx_Oracle <= 25.0%` verified exhaustively on all 16 `cf_stiff_wide_denom` pairs.
4. **Gate 04**: All 5 shortcut attacks (`Suffix_Interval_Search`, `Band_Prototype`, `Candidate_Product_Match`, `Denominator_Only`, `Coarse_Reciprocal_LUT`) logged on `Round2`, `Noisy1.5%`, `UnseenIrregularDx`.
5. **Gate 05**: `Original_GT`, codec GTs, and `Noisy_Quotient_Oracle` run in real MuJoCo `4.1.0` to establish exact ceilings.
6. **Gate 06**: Train vs. test overlap = `0` audited separately on raw materials, observed-quotient supervision targets, and encoded tokens.
7. **Gate 07**: All 24 Bench 12 Visual CF pairs pass `SHA256(text_A) == SHA256(text_B)` with verified distinct geometric GT!
8. **Gate 08**: Full-corpus (`1,296` worlds) camera vertex-projection audit passes `0` clipping in View 1 (table+objects) and View 2 (dynamic objects) BEFORE rendering.
9. **Gate 09**: `Fixed_10mm_Wall`, `Solid_NoCavity`, and `Empty_Space` baselines logged on Bench 12 hollow metrics.
10. **Gate 10**: Strict `S_joint_dyn` / `S_joint_full` match v0.4 verbatim; visual metrics named distinctly (`S_joint_dyn_vis`, `S_joint_full_vis`).
11. **Gate 11**: Unit tests cover binary, continuous float, median, Hollow F1, and pair-clustered bootstrap + exact `{42, 123, 2026}` seed guard.
12. **Gate 12**: Remote `hznu-server` LoRA module path audit (0 ViT backbone params, exact merger + LLM match counts, `image_grid_thw` visual token count, non-zero grads, adapter reload logit identity, worst-case VRAM `< 22 GiB`, and 5-step real train + eval throughput).
