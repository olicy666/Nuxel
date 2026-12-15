# Nuxel v0.7 Design Specification (Rev 2 — Post Astra-High Pre-Execution Audit)

**Status**: Frozen Pre-Execution Specification (Rev 3 — Approved `GO AFTER REVISION` by `gpt-6.3-astra --effort high --read-only` Round-2; ALL Round-2 `R2-P0-1..3` & `R2-P1-1..5` closed before git freeze; formal Wave 1A gated by real Phase 0 `G01–G08` + pilot timing calibration)  
**Baseline Commit**: `940a594` (Nuxel / NuxIR rebrand complete; v0.6.1 Astra Round-3 `ACCEPT WITH MINOR REVISIONS`; `58/58` server tests passing on Linux x86_64 MuJoCo `4.1.0` + Blender `5.0.1`)  
**Target Directory**: `results_v07_scaling/` (strict archival isolation; all historical `results_final/`, `results_v02/`..`results_v06_1_*` remain strictly read-only)

---

## 0. Scientific Objective & Claim Boundaries

Nuxel v0.7 conducts a pre-registered, single-GPU **fixed-recipe LoRA adaptation scaling study** across **four empirical axes** (not a full orthogonal factorial design):

1. **Axis 1 — Large-Scale Data & Representation-Efficiency Scaling (`N = 1,200 → 30,000`, 25× pure single-pass span)**: Quantify empirical data scaling and representation gaps across **`Nuxel FullDecimal (Canonical)`**, **`Nuxel FullDecimal (NonCanonical)`**, **`CompactJSON (Canonical)`**, and **`Opaque10 (Canonical)`** (all supervised directly from exact observed quotients $q^*$ on identical worlds) evaluated on frozen, Astra-audited `N=100` OOD noisy-physics suites (`Clean4-Elastic-100`, `Noisy1.5%-100`, `UnseenIrregDx-100`, `Stress-CF80`).
2. **Axis 2 — Same-Family Unified-BF16 Model-Size Scaling (`Qwen3-VL-2B → 4B → 8B`, 4× parameter span)**: Evaluate joint `(Model Size M × Data Size N)` adaptation scaling across three same-family, **identical-tokenizer (`151,669` vocab), unified `bfloat16` base-weight** Qwen3-VL checkpoints cached locally on `hznu-server` (with `AdamW8bit` optimizer-state quantization shared identically across all scales).
3. **Axis 3 — Large-Scale Dual-View Multimodal RGB → Nuxel Scaling (`N = 1,200 → 9,600`, 8× pure single-pass span; `9,600` train + `200` val + `40` in-support wall diagnostic = `9,840` new worlds / `19,680` Blender Cycles PNGs)**: Evaluate dual-view RGB-to-Nuxel visual scaling on frozen v0.6.1 `MM-Hard-100`, `MM-SI-100`, `Vis-CF-60`, full bijective grounding interventions (`RGB-Shuffle-100`, `Color-Perm-48`, `Binding-Swap-48`), and an added 20-pair (`40`-arm) in-support `wall_8mm_vs_13mm` diagnostic, together with `2B / 4B / 8B` model-size anchors and an isolated `ViT-Last4-LoRA` intervention at `N = 4,800`.
4. **Axis 4 — Multi-Object Cluttered Scene-Complexity Scaling (`K ∈ {1, 2, 4, 6}` object-count ID / material-and-style OOD + `K = 8` zero-shot object-count extrapolation)**: Scale tabletop dynamic-body count by `8×` (`K = 1..8` diverse solid/hollow/stacked/articulated dynamic bodies, all MuJoCo `4.1.0` rest-stable) to compare **`FullDecimal (Canonical)`** vs **`NonCanonical`** vs **`CompactJSON (Canonical)`** under compositional scaling.

### Explicit Claim & Scope Boundaries (`P1-1`, `P1-4`, `P1-6`, `P2-1`, `P2-2`)
- **Fixed-Recipe LoRA Adaptation Scaling (`R2-P1-2`)**: All conclusions are strictly scoped to **fixed-recipe LoRA adaptation scaling** on `Qwen3-VL-{2B,4B,8B}` — not from-scratch pretraining laws and not individually hyperparameter-tuned optimal envelopes. Exact frozen recipe across all runs:
  - Base weights: unified `torch.bfloat16` (`attn_implementation="flash_attention_2"`, non-reentrant gradient checkpointing).
  - LoRA adapter: `r = 32`, `lora_alpha = 64`, `lora_dropout = 0.05`, `bias = "none"`, targeting `language_model.*(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)` + `visual.merger.linear_fc[12]` + `visual.deepstack_merger_list.\d+.linear_fc[12]` (**0 trainable `visual.blocks` parameters** on all primary frozen-ViT runs; on the single `MM_FullDecimal_ViTLast4` ablation ONLY, additionally targeting `visual.blocks.(20|21|22|23).(attn.(qkv|proj)|mlp.linear_fc[12])`).
  - Optimizer & schedule: `bnb.optim.AdamW8bit(lr=2.0e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)`, `grad_clip = 1.0`, `B_eff = 16`, linear warmup over first `8%` of steps (`max(2, int(0.08 * total_steps))`), cosine decay to `0.1 × peak = 2.0e-5`.
  - Training parameter supports (strictly disjoint from OOD test bands): `MATERIAL_BANDS["train"]`, `V04_GRAVITY_BANDS["train"]`, `V04_NORMAL_LOAD_BANDS["train"]`, `V05_NOISY_TRAIN_DX_MM`; prompt phrasing `style ∈ {0, 1}` in train vs unseen `style = 2` in OOD val/test (Axis 1/2 & Axis 4).
- **Single-Pass Online Regime Coupling**: Pure single-pass (`1.0` epoch) curves simultaneously increase unique training data $N$ and optimizer steps $S = N/16$; slopes therefore reflect coupled `(data + single-pass compute)` scaling unless explicitly decomposed via step-matched multi-epoch diagnostics (Wave 2).
- **Seed Conditioning**: Single-seed (`seed = 42`) scaling curves report world/pair-clustered `B = 10,000` bootstrap 95% CIs explicitly labeled **conditional on training seed 42 and the realized training corpus**; paired multi-seed replication (`seeds = {42, 123, 2026}`) is staged in Wave 2 on core representation comparisons.
- **Concise Equal-Information v0.7 System Prompt**: All v0.7 runs use a concise equal-information system prompt (`~180` BPE tokens) that includes an explicit, uniform mapping note across all codecs (*"Legacy user prompts referencing `Physel-3D` denote the identical `Nuxel` format"*) so frozen v0.6.1 user prompts remain 100% byte-identical (`P0-15`). Historical v0.6.1 (`N=1,200`, 2-epoch, verbose prompt) numbers are shown solely as an external reference baseline, never mixed into v0.7 fits.

---

## 1. Verified Single-GPU Hardware Reality & Pilot-Calibrated Staged Budget (`P0-16`, `P1-14`, `P2-3`)

- **Dedicated Single Free GPU (`G08`)**: `GPU 1` (`NVIDIA GeForce RTX 4090`, `24,564 MiB`, UUID `GPU-65552f7f-3b1f-31f4-83c3-f523e79e8e40`). GPUs `0, 2, 3` run unrelated user jobs and are **strictly untouched**.
  - Before any CUDA initialization, every GPU script enforces `CUDA_VISIBLE_DEVICES=GPU-65552f7f-3b1f-31f4-83c3-f523e79e8e40`, asserts `torch.cuda.device_count() == 1`, verifies live `nvidia-smi -i <UUID>` device UUID match (aborting immediately on mismatch), and runs UUID-scoped 15-second `GPUMonitor` snapshots.
  - Every CPU/Blender/MuJoCo worker sets `CUDA_VISIBLE_DEVICES=""`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, and Blender `scene.render.threads_mode = 'FIXED'; scene.render.threads = 1` across `<= 24` workers (out of 48 cores), preventing multi-process thread oversubscription (`P1-14`).
- **Locally Cached Same-Family Model Snapshots (Pinned by File & Config SHA-256 in Phase 0 Manifest, `P2-3`)**:
  - `Qwen3-VL-2B-Instruct` (`2.128B` total; `1.721B` LLM, `28` layers, `h=2048`; `ViT depth=24`, `deepstack=[5,11,17]`): `/media/hznu-303/sde/xfy/.cache/modelscope/models/Qwen--Qwen3-VL-2B-Instruct/snapshots/master`
  - `Qwen3-VL-4B-Instruct` (`~4.4B` total; `36` LLM layers, `h=2560`; `ViT depth=24`, `deepstack=[5,11,17]`): `/media/hznu-303/sde/xfy/.cache/huggingface/hub/models--Qwen--Qwen3-VL-4B-Instruct/snapshots/ebb281ec70b05090aa6165b016eac8ec08e71b17`
  - `Qwen3-VL-8B-Instruct` (`~8.8B` total; `36` LLM layers, `h=4096`; `ViT depth=27`, `deepstack=[8,16,24]`): `/media/hznu-303/sde/xfy/.cache/modelscope/models/Qwen--Qwen3-VL-8B-Instruct/snapshots/master`
  - Verified identical `151,669`-token tokenizer and chat template across all three scales (`2B == 4B == 8B`).
- **Verified Conservative Measured GPU-1 Baselines** (`bfloat16` base weights + `flash_attention_2` + `AdamW8bit` + gradient checkpointing + global-token-normalized supervised-only `lm_head`, `r=32`):
  - Text (`seq=680`): `2B (mb=8) = 491 ex/min (9.29 GiB)` · `4B (mb=8) = 218 ex/min (14.26 GiB)` · `8B (mb=4) = 148 ex/min (20.17 GiB)`
  - Dual-View MM (`2×448²`, `seq=1254`): `2B (mb=4) = 245 ex/min (7.40 GiB)` · `4B (mb=4) = 113 ex/min (12.35 GiB)` · `8B (mb=2) = 77 ex/min (19.22 GiB)`
  - Batched FA2 greedy inference (`4B, bs=32, gen=320`): `13.7 s / 32 prompts` → **`3.43 min / 460 prompts`**.
  - *Exact End-to-End Pilot Calibration (`G08`)*: Before formal training begins, Phase 0 runs a real 10-step pilot on actual generated `Axis 1`, `Axis 3`, and `Axis 4` records + a 120-world 24-worker Blender timing pilot to record actual wall-clock multipliers before Wave 1A launches.

---

## 2. Phase 0 Mandatory Hard Gates (`G01`–`G08`, Closing `P0-1`..`P0-15`)

All Phase 0 gates run BEFORE formal training and persist machine-readable verification reports to `results_v07_scaling/phase0/`:

- **G01 — Exact Multi-Split Optimization & Architecture Equivalence (`P0-11`, `R2-P0-2`)**:
  - Supervised-only `lm_head` uses exact causal shift (`hidden[:, :-1]` predicting `labels[:, 1:]`) and **global-step token normalization**: for every `B_eff = 16` optimizer step (split into `ga` microbatches of size `mb`), compute exact `S_step = sum_{b=1}^{ga} count(shift_labels_b != -100)` across ALL 16 examples in that step, accumulate `F.cross_entropy(logits_sup_b.float(), sup_labels_b, reduction="sum") / S_step`, then clip (`1.0`) and step.
  - Gate `G01` is explicitly split into **two complementary tests** on a real variable-length 16-example batch (both text AND dual-view MM, including EOS & right-padding, initialized with **non-zero LoRA A/B weights** via 1 warmup update so gradients are strictly non-trivial):
    1. **Deterministic Math-Equivalence Test (`lora_dropout = 0.0`)**: Compare `(mb=8, ga=2)`, `(mb=4, ga=4)`, and `(mb=2, ga=8)` against a chunked full-logits HF reference accumulated with the identical global token denominator `S_step` (avoiding 11 GiB full-batch FP32 logit OOM on 8B MM!), verifying: (i) scalar loss parity (`|diff| < 1e-4`), (ii) LoRA gradient parity (`max_abs < 1e-4`, and `rel < 1e-3` on entries `|g| >= 1e-5`), (iii) post-clip gradient parity, and (iv) parameter parity after 1 real `AdamW8bit` step.
    2. **Live Dropout-Path Test (`lora_dropout = 0.05`)**: Under identical microbatch split and identical seeded RNG state, verify `sup_only` matches standard HF forward+backward loss and LoRA gradients identically!
  - LoRA target audit across `2B`, `4B`, `8B`: assert **0 trainable `visual.blocks` parameters** on all frozen-ViT runs; on `MM_FullDecimal_ViTLast4` assert trainable ViT parameters exist **exclusively** in `visual.blocks.(20|21|22|23).(attn.(qkv|proj)|mlp.linear_fc[12])`.
  - Verify adapter save/reload logit identity (`< 1e-2`) after 3 optimizer steps on `4B` and `8B`, plus peak VRAM `< 22.0 GiB` on `8B` (text + MM) and `4B` (`K=6` longest batch).

- **G02 — Real Linux MuJoCo `4.1.0` Physics Validity (`P0-12`, `R2-P1-5`)**:
  - Assert `mujoco.__version__ == "4.1.0"` on Linux `x86_64`. Every newly generated world (`30,000 + 200` Text, `9,600 + 200 + 40` MM [including all 20 pairs / 40 arms of `vis_cf_wall_insupport_20`], `4,000 + 80 + 500` MultiObj) passes `verify_rollout(duration_s=0.30)` (`passed == True` and `rest_stable == True`).
  - Frozen v0.6.1 `UnseenIrregDx-100` retains its immutable `test_0067` crush failure (`99/100` raw GT valid), reported cleanly as both full `N=100` and `99`-world valid-GT sensitivity (`P0-12`).

- **G03 — Strict Representation, Canonicalization, CF, and Supervision Fairness (`P0-1`..`P0-5`, `P0-9`, `P0-12`, `R2-P0-1`, `R2-P1-3`)**:
  - **`G03-A` (Exact Symmetry-Invariant Evaluation & MuJoCo Parity — closes `P0-1`, `P0-3`, `P0-9`, `P0-12`, `R2-P1-3`)**:
    - Standalone v0.7 evaluator (`nuxel/v07_eval.py`) first runs strict raw parsing (`grammar_valid`, `precision_grid_valid`, `opaque_quat_domain_valid`, `raw_opaque_bin_exact`, `token_len`), and THEN constructs a **physically canonicalized evaluation copy** (`canonicalize_world(pred_world, rename_bodies=True, rename_nuxels=True, mode="closest_identity")`) identically for **ALL codecs** before running geometry, CSG SDF, Hungarian matching, and `MuJoCo 4.1.0` verification!
    - Eliminates BOTH the `_world_oriented_extents` rotated-cylinder `29.3 mm` inflation bug (`P0-1`) AND `MuJoCoVerifier`'s local-Z tipping-axis frame dependence (`P0-3`).
    - Single unified **pure-geometric, order-invariant Hungarian matching** (`||com_pred - com_gt||_2 + 0.25 * ||sort(size_pred) - sort(size_gt)||_2`, deterministic canonical tie-break) reused identically across geometry, material, arithmetic, and physics (`P0-9`). Verifies full per-body `regime`, hollow cavity structure, and full `JointEdge` `(type, parent, child, axis, limit, friction, damping)`.
    - **Gate `G03-A` Assertion (Legal Symmetries Only + Illegal Negative Control, `R2-P1-3`)**: On 100% of `Clean4-100`, `Noisy15-100`, `UnseenIrregDx-100`, and `Axis 4` test worlds, apply strictly **physically legal** symmetries (arbitrary Z-yaw on axisymmetric cylinders/cups/bowls & independent cavity Z-yaw; 24-element octahedral group with coupled axis permutation on boxes/tables/drawers; body/nuxel order shuffling) and run through `nuxel/v07_eval.py` with real Linux `MuJoCo 4.1.0` -> assert **`100.0%` exact per-world discrete verdict parity** (`grammar`, `geom`, `csg`, `rest_stable`, `lift`, `slide`, `joint`, `tipping`, `crush`, `S_joint_full`, including matching failure on frozen `test_0067`!) and continuous displacement / SDF parity (`< 1e-4 m`). As an explicit **illegal-rotation negative control**, rotate non-axisymmetric boxes by `45°` around Z and assert `0%` geometry pass!
  - **`G03-B` (Symmetry-Invariant, Tolerance-Consistent & Shape-Verified `CF-80` Evaluator — closes `P0-2`, `R2-P0-1`)**:
    - `evaluate_cf80_v07` strictly decodes & canonicalizes both arms (`LOW`, `HIGH`), independently verifies EACH arm against its own GT using **unified continuous tolerances compatible with both Decimal and Opaque10** (`|gz_pred - gz_gt| < 0.30 m/s²`, `gxy < 0.20 m/s²`, `pos < 5 mm`, `ext < 5 mm`, `table_pos < 5 mm`, `table_ext < 8 mm`, `table_eps < 0.05`, **`max |p.eps - gt_p.eps| < 0.05`**) plus exact discrete structure (`signs`, `regime`, `body_count`, `interactions`), and verifies **arm-to-arm geometric invariance** in canonicalized quotient space (`pos < 1e-4`, `ext < 1e-4`, `eps < 1e-3`, `|dot(q_lo_canon, q_hi_canon)| > 0.9999`, and `100%` 216-pt SDF sign agreement between the two arms!).
    - Explicitly preserves the complete material intervention criteria of `eval_bench11.py:548–580`: `< 5%` relative error on both arms, `< 8%` ratio error, strict ordering `HIGH > LOW` on the intervened parameter, and invariance on all non-intervened materials (`m/mu/k/Fy` within tolerance and `< 5%` GT).
    - **Gate `G03-B` Assertions**: (i) Randomized-symmetry `obs_oracle_full_decimal` AND direct `Opaque10` Oracle both pass **`80/80` (`100.0%`)**; (ii) Negative control #1 replacing both arms' blocks with ellipsoids `eps=(1.00, 1.00)` passes **`0/80` (`0.0%`)**; (iii) Negative control #2 copying one arm's answer to both arms passes **`0/80` (`0.0%`)**!
  - **`G03-C` (Consistent Direct-Quantization Supervision & Strict Precision-Grid Exactness — closes `P0-4`, `P0-5`)**:
    - Every Hard-Noisy training record computes exact Decimal `q* = (w_str/g, fb_str/N, fc_str/dx)` ONCE:
      - `FullDecimal_Canon`: Decimal `ROUND_HALF_EVEN` quantized world, canonicalized.
      - `FullDecimal_NonCanon`: Exact same Decimal world + deterministic `randomize_world_symmetries`.
      - `CompactJSON_Canon`: Exact same Decimal world, JSON serialized.
      - **`Opaque10_Canon`**: Quantized **DIRECTLY from unrounded `q*`** into 10-bit log-bins (NO two-stage Decimal pre-rounding!).
    - SI & Easy prompts supervise clean GT targets matching their exact un-noised inputs.
    - `CompactJSON` strict v0.7 decoding enforces exact per-field decimal grid compliance (e.g. `0.2 == 0.20` allowed; `0.20009` rejected as `precision_grid_valid = False`!). `Opaque10` strict v0.7 decoding rejects out-of-domain smallest-3 quaternion bins (no silent repair, repair count logged!). `Codec-Optimal Exact` uses **exact `Decimal` equality (0 ULP)** for Decimal/JSON codecs and **exact integer bin equality against `Q_10(q*)`** for `Opaque10`.
    - **Gate `G03-C` Assertion**: All 4 codecs' legal supervision Oracles achieve **`100/100` (`100.0%`) `Codec-Optimal Exact`** on `Noisy15-100` & `UnseenIrregDx-100`, `0.20009` JSON counterexample fails strict grid & Exact, and `Opaque10` direct Oracle achieves `100%` on `Mat<5%` and `CF-80`!

- **G04 — Exact Divisibility, Balanced Superblocks, & Zero-Curriculum Batching (`P0-10`, `P1-3`, `P1-12`)**:
  - **Axis 1/2 Text**: All single-pass grid sizes `N ∈ {1,200, 3,600, 10,800, 30,000}` are exact multiples of **both `16` (`B_eff`) and `240`** (`6 archetypes × 2 gravity bands × 5 noise slots [20% clean4 / 40% round2 / 40% non-divisible noisy1.5%] × 4 prompt slots [25% SI / 25% Easy / 50% Hard] = 240`). **0 dropped examples, 0 stratum remainder!**
  - **Axis 3 MM**: All single-pass grid sizes `N ∈ {1,200, 2,400, 4,800, 9,600}` are exact multiples of **both `16` and `24`** (`6 families × 2 gravity bands × 2 prompt modes [50% SI / 50% Hard] = 24`). **0 dropped examples, 0 stratum remainder!**
  - **Axis 4 Multi-Object**: `N = 4,000` (`1,000` each for `K ∈ {1, 2, 4, 6}`, exact multiple of `16`, `250` steps; `50% SI / 50% Hard-Clean4` exact!).
  - Noise sampler strictly enforces realized post-serialization bounds even on fallback candidates (`_strict_nondiv_noisy_str`, logging target vs realized noise distributions, `P1-12`).
  - Every `world_id` fixes its `(prompt_mode, obs_mode, noise, NonCanon_symmetry)` deterministically from `stable_seed("v07_world", world_id)` so nested prefixes `D_1200 ⊂ D_3600 ⊂ D_10800 ⊂ D_30000` share bit-identical supervision on every overlapping world.
  - **Zero-Curriculum Shared Batch Order (`P1-3`)**: Globally shuffle world-IDs per run using a shared `presentation_seed`, slice into fixed 16-world effective batches (identical batch composition across all codecs!), and optionally order ONLY *within* each 16-world batch when splitting into microbatches. Log per-decile `(archetype, K, noise, prompt)` distributions!

- **G05 — Three-Tier Leakage & Support Audit (`P0-6`, `P0-15`, `P1-11`, `R2-P1-1`)**:
  - **Tier 1 (Cross-Partition World-Level Strict Zero Overlap)**: Strictly across distinct partitions (`Train ∩ Val = Train ∩ Test = Val ∩ Test = ∅`), assert `0` overlap in canonicalized physical NuxIR SHA-256 (computed after `NuxelWorld.from_nuxir(...)` so legacy `physir_json` vs `nuxir_json` never produces false mismatches!) across `Train`, `Val`, and ALL frozen `v0.4/v0.5/v0.6.1` test/CF/grounding suites (explicitly noting that within-Test derived suites like `Clean4`/`Noisy15` intentionally share base worlds and grounding interventions intentionally reference source test worlds; explicitly reading v0.6.1 bijective `mm_gnd_rgb_shuffle_100_bijective.jsonl` [100 unique images] and `mm_gnd_color_perm_48_fixed_hashes.jsonl`).
  - **Tier 2 (Raw Parameter OOD Zero Overlap — Train vs Test/Val)**: `0` overlap between `Train` and `Val/Test/CF` in raw `{mass, friction, stiffness, yield_f}`, gravity `|g|`, `probe_normal_n`, and `probe_dx_mm`.
  - **Tier 3 (Analytical Pre-Registered Supervision-Support Guard & Validation Policy, `R2-P1-1`)**:
    - To prevent noisy observed-quotient edge collisions WITHOUT conditioning the training distribution on realized frozen test samples, construct **analytical theoretical exclusion intervals** solely from pre-registered theoretical test supports (`MATERIAL_BANDS["test"]`, `V05_EXTRA_STIFF_TEST_BAND`, `V05_STIFF_CF_*` bands expanded by max test noise `±1.55%`) partitioned strictly by **`(physical_field, codec, value_or_bin)`** across ALL Hard modes (`clean4`, `round2`, `noisy15`), and **jointly reject** any training candidate whose observed quotient `q*` enters those analytical test intervals identically across all 4 codecs!
    - Log exact rejection rate per `(archetype, noise_mode, gravity_band)` plus pre- vs post-rejection parameter mean/SD, and THEN verify **`0` empirical supervision-bin collisions** against ALL frozen v0.6.1 suites (`Clean4-100`, `Noisy15-100`, `UnseenIrregDx-100`, `Stress-CF80`) AND historical v0.5 `Stress-CF40`!
    - `val_text_ood_200` and `val_mm_ood_200` are explicitly documented as **world-disjoint OOD-band validation sets** (strictly `0` world-hash overlap with Train & Test and `0` parameter overlap with Train; scalar-grid overlap with frozen Test is expected because frozen Test already spans `17/17` standard TEST masses & `16/16` frictions, and Val is used strictly for read-only NLL logging, never test-time tuning!).
    - Axis 3 additionally runs a **text-only classifier shortcut audit** (`hollow` & `stacking` stratified by object count) alongside `audit_mm_prompt_zero_geom_leak == []` and verified tokenized `Vis-CF-60` SHA-256 equality (`P1-11`).

- **G06 — Exact Unified-Resolution Camera Projection Audit (`P0-12`, `P2-8`, `R2-P1-5`)**:
  - Analytical 3D vertex projection audit across all **`9,840` new Axis 3 worlds** (`9,600` train + `200` val + `40` in-support wall diagnostic) using **`u_res=28, v_res=18`** (exact match to `render_mm_world_views_bpy`!):
    - View 1 (`oblique_full`, `448×448`): **`0` clipped table vertices AND `0` clipped dynamic-object vertices**.
    - View 2 (`topdown_zoom`, `448×448`, `1.000 m` span): **`0` clipped dynamic-object vertices** (tabletop `1.10–1.60 m` extends beyond `[-0.50, +0.50] m` by design).
    - Log min/mean dynamic bbox pixel area, projected wall-thickness pixels, and occlusion/visibility summary.

- **G07 — Pre-Registered Single-Endpoint Confirmatory Statistics & Honest Fit Rules (`P0-13`, `P0-14`, `P1-5`, `P1-6`, `P1-9`)**:
  - **Six Unique Confirmatory Endpoints (`Holm–Bonferroni FWER α = 0.05`)** — exact two-sided McNemar test + directional sign verification + paired Newcombe & `B = 10,000` world-clustered bootstrap 95% CIs (conditional on `seed = 42` and realized corpus):
    1. **`H1` (Axis 1 Canonicalization)**: `4B Canon (10.8k)` vs `4B NonCanon (10.8k)` — **`Noisy1.5%-100` `S_joint_full`** (`100` worlds; `Canon > NonCanon`)
    2. **`H2` (Axis 1 Decimal vs Opaque10)**: `4B FullDecimal (10.8k)` vs `4B Opaque10 (10.8k)` — **`UnseenIrregDx-100` `S_joint_full`** (`100` worlds; `Decimal > Opaque10`; conclusion strictly scoped to fixed recipe & data budget, `P0-14`)
    3. **`H3` (Axis 1 Data Scaling `1.2k → 30k`)**: `4B Canon (30k)` vs `4B Canon (1.2k)` — **`Noisy1.5%-100` `Codec-Optimal Exact`** (`100` worlds; `30k > 1.2k`; unsaturated primary endpoint, `P1-5`)
    4. **`H4` (Axis 2 Model Scaling `2B → 8B`)**: `8B Canon (10.8k)` vs `2B Canon (10.8k)` — **`Noisy1.5%-100` `Codec-Optimal Exact`** (`100` worlds; `8B > 2B`)
    5. **`H5` (Axis 3 Multimodal Scaling `1.2k → 9.6k`)**: `4B MM_FullDecimal (9.6k)` vs `4B MM_FullDecimal (1.2k)` — **`MM-Hard-100` `S_joint_full_vis`** (`100` worlds; `9.6k > 1.2k`)
    6. **`H6` (Axis 4 Multi-Object Canonicalization)**: `4B MO_Canon (4k)` vs `4B MO_NonCanon (4k)` — **`K ∈ {6, 8}` equal-weighted `S_joint_full`** (`200` worlds, K-stratified bootstrap; `Canon > NonCanon`)
  - **Power Disclosure (`P1-5`)**: Under Holm's strictest first gate (`α/6 = 0.00833`), two-sided exact McNemar requires `>= 8` unidirectional discordant worlds (`p = 0.00781`); `H3/H4` therefore target unsaturated `Codec-Optimal Exact` rather than saturated `S_joint_full`.
  - **Survivor-Bias-Free Secondary Continuous Metrics (`P1-9`, `R2-P1-4`)**: For EVERY continuous metric (`E_arith`, `Pos MAE`, `Ext MAE`, `Wall MAE`), report ALL FOUR: (i) valid coverage %, (ii) uncapped valid-only mean/median, (iii) **common-valid paired difference** on worlds valid for both models, and (iv) **unconditional capped failure-penalized loss** `min(raw_err, cap)` on valid worlds and `cap` on failed/unmatched/missed-hollow worlds (so valid errors can never exceed failure penalty! Pre-registered caps: `E_arith cap = 100%`; `Pos MAE cap = 250 mm`; `Ext MAE cap = 100 mm`; `Wall MAE cap = 20 mm`).
  - **Strict Power-Law & $M_{\text{eff}}$ Discipline (`P0-14`, `P1-6`, `P2-5`, `R2-P1-4`)**:
    - 4-point single-pass curves (`4B Canon`, `2B Canon`, `4B MM`): report descriptive 2-parameter log-log slope `α ± SE` (`log(max(y, 1e-4)) = log A - α log N`) with simultaneous shared-world bootstrap (`B = 10,000`) & leave-one-N-out sensitivity (`0` free 3-parameter floor fits!).
    - 3-point curves: report local log-log increments + paired bootstrap CIs (no over-parameterized fits). 2-point comparisons: endpoint differences only.
    - NLL reports BOTH **token-micro average** and **world-macro average**, explicitly **including EOS** (`P2-5`), strictly within-codec only!
    - **$M_{\text{eff}}(y)$ Pre-Registered Targets & Censoring Rules (`R2-P1-4`)**: Pre-registered targets `y` = `S_joint_full ∈ {80%, 90%}`, `Codec-Optimal Exact ∈ {50%, 70%}`, `E_arith_capped ∈ {1.0%, 0.5%}`, `Pos MAE_capped ∈ {12 mm, 9 mm}`. Use the **first monotonic crossing** along increasing $N$ via piecewise log-linear interpolation ONLY when a curve brackets `y`; explicitly classify every outcome into `{finite, right-censored (never reaches y up to N_max), left-censored (already surpasses y at N_min), non-identifiable (non-monotonic multiple crossings)}` alongside paired-curve bootstrap proportions across all four categories!
    - `E_quant_all` is labeled strictly as **specified-encoder quantization reference error** (not universal minimum `E_arith`, `P0-14`).

- **G08 — Single-GPU Isolation, Pilot Timing Calibration & Mid-Run Resumability (`P0-16`, `P1-14`)**:
  - Live UUID check + UUID-scoped 15-second `GPUMonitor` + final GPU release proof (`<= 32 MiB / 0%`).
  - Every run records full compute accounting (`P1-7`): actual GPU wall-clock, total tokens, supervised tokens, visual patch tokens, trainable LoRA parameter count, `6MD` proxy, and peak allocated + reserved VRAM.
  - Long runs (`N >= 9,600`) save resumable mid-run checkpoints (LoRA weights + `AdamW8bit` optimizer + scheduler + RNG + step counter) every `500` steps (`P1-14`).

---

## 3. Axis 4 Multi-Object Generator & Independent Probe Specification (`P0-7`, `P0-8`, `P1-13`, `P2-10`)

- **Explicit Support-Graph World Schema (`P0-7`)**:
  - Every dynamic body record stores `(object_id, body_id, kind, regime, xyz, dims, support_id, ...)`.
  - **`K` strictly counts dynamic bodies** (a `stacked_pair` contributes `2` dynamic bodies — base + top — sharing one XY placement footprint; a standalone solid/hollow/drawer object contributes `1` dynamic body).
  - Collision-free XY clearance (`>= 3.5 cm` between AABBs, `>= 4.0 cm` from table edges) is enforced strictly across **distinct placement units** (never between a stacked top and its own base!), and any articulated drawer reserves a clear `+X` rail corridor (`limit + 4 cm`).
  - `gt_dynamic_objects_v07(rec)` reads exact GT 3D centers directly from the canonicalized GT `NuxelWorld` + `object_id` support graph (completely eliminating the legacy single-`base_top_z` bug!).
- **Independent Per-Object Probe Policy & Exact Executable Pass Criteria (`P0-8`, `R2-P0-3`)**:
  - **Zero global `is_stacked` skip!** Inheriting `eval_bench10.py:158–190, 380–418` GT-relative controlled-response principles, EVERY dynamic body receives its type-appropriate physics check independently:
    - **Standalone free body**: (a) `lift` (`fz = 1.45 m|g|`, `duration_s = 0.25`, passes iff `pred_lift_passed == gt_lift_passed` AND `||disp_pred - disp_gt||_2 < 0.035 m`), PLUS (b) `slide` (`fx/fy = (mu + 0.35) m|g|`, `duration_s = 0.15`, along a pre-verified obstacle-free cardinal axis `d ∈ {+X, -X, +Y, -Y}` stored in GT metadata; passes iff `pred_slide_passed == gt_slide_passed`, matching target tipping & crush status, AND `||disp_pred - disp_gt||_2 < 0.025 m`). **During GT corpus generation, if ANY standalone free body has no obstacle-free cardinal slide direction (or fails any probe), REJECT and regenerate the world!**
    - **Stack top body**: `lift` (`fz = 1.45 m|g|`, `duration_s = 0.25`, `pred_lift_passed == gt_lift_passed` AND `||disp_pred - disp_gt||_2 < 0.035 m`).
    - **Stack base body (`stack_base_support_check`)**: During full-scene rest rollout (`duration_s = 0.30`), passes iff base `max_final_speed < 0.05 m/s`, `max_final_angvel < 0.5 rad/s`, `|z_base_final - z_base_gt_final| < 0.005 m`, and stacked top remains supported (`|z_top_final - z_top_gt_final| < 0.008 m` and `||xy_top_final - xy_base_final||_2 < 0.015 m`).
    - **Articulated drawer**: `+X` prismatic joint probe (`fx = 8.0 N`, `duration_s = 0.25`, matching `eval_bench10.py:159`; passes iff `pred_joint_passed == gt_joint_passed` AND `||disp_pred - disp_gt||_2 < 0.035 m`!).
  - **Strict Coverage & Error Rules (`R2-P0-3`)**: Every generated Axis 4 GT world (`4,000 + 80 + 500`) is pre-verified on ALL eligible probes during generation (`100%` GT Oracle!). During model evaluation, `executed_probe_count != eligible_probe_count` (any missing probe due to unmatched body or missing joint) **automatically fails `S_joint_full`**. Any unexpected internal evaluator/MuJoCo exception **aborts the shard** (never silently counted as a model failure!). Also report per-object Hungarian pass rate `p_obj(K)` alongside the independent-error multiplicative baseline `p_obj(1)^K` (`P1-13`)!
- **Strict `K = 8` Extrapolation Isolation (`P1-13`, `P2-10`)**:
  - `val_mo_ood_80` contains ONLY `K ∈ {1, 2, 4, 6}` (`20` each); **`K = 8` (`100` OOD test worlds) is strictly held out from validation and model selection!**
  - Phase 0 checks max GT BPE target length across ALL `K = 8` worlds (Canon, NonCanon, CompactJSON, multi-hollow worst case) and sets `max_new_tokens = max(1536, ceil_64(1.35 * max_gt_bpe))` before inference!

---

## 4. Axis 3 Multimodal Wall-Thickness & Grounding Additions (`P1-8`, `P1-10`, `P1-11`)

- Keep `sample_decorrelated_mm_world` (`wall ∈ [8, 14] mm`, 6 families, 6 colors) 100% unchanged for training (`9,600` worlds) and validation (`200` worlds).
- Evaluate on frozen v0.6.1 `MM-Hard-100`, `MM-SI-100`, and `Balanced Vis-CF-60` (which tests OOD wall extrapolation `[7–8 mm vs 15–17 mm]`), reporting **THREE distinct wall metrics**:
  1. Strict absolute+diff (`< 3 mm` on both arms AND diff),
  2. Legacy diff-only (`|dw_pred - dw_gt| < 3 mm` & `dw_pred > 0`),
  3. **Pure directional accuracy** (`w_thick_pred > w_thin_pred` with `> 0.5 mm` margin, `P1-10`).
- **New In-Support Wall Diagnostic (`vis_cf_wall_insupport_20`, `P1-10`)**: `20` balanced (`10` fwd / `10` rev) byte-identical-text hollow vessel pairs (`40` PNG pairs, rendered in Phase 0) comparing **`8 mm` vs `13 mm` walls strictly inside the training `[8, 14] mm` support**, cleanly separating visual wall discrimination from OOD numeric extrapolation!
- **Matched Grounding Evaluation (`P1-8`)**: Run full bijective `RGB-Shuffle-100`, `Color-Perm-48`, and `Binding-Swap-48` on **`4B MM @ 4,800 (frozen ViT)`**, **`4B MM_ViTLast4 @ 4,800`**, AND **`4B MM @ 9,600`** so the `ViT-Last4` ablation is compared on identical data & identical grounding suites!

---

## 5. Staged Honest Compute Schedule (Single RTX 4090 `GPU 1`, `P0-16`)

All times below are calculated strictly from **measured conservative GPU-1 throughputs** (`seq=680` text / `seq=1254` MM / `3.43 min/460` infer) — never optimistic guesses — and calibrated live by Phase 0 pilot before launching:

### Stage 0 — CPU Corpus Build, Blender Render & Phase 0 Hard Gates (`~1.0–1.5 h` Pure CPU + `10 min` GPU-1 Pilot)
- Build `30,000 + 200` Text worlds (Axis 1/2), `9,600 + 200` MM worlds + `20`-pair (`40`-arm) in-support wall diagnostic (`9,840` new MM worlds / `19,680` Blender Cycles PNGs on `24` CPU workers with `threads=1`), and `4,000 + 80 + 500` Multi-Object worlds (`K=1..8`).
- Run ALL Gates `G01`–`G08` + real GPU-1 10-step throughput pilot across `2B / 4B / 8B` text, MM, `ViT-Last4`, and `K=1..6` multi-object.

### Wave 1A — Core Confirmatory Matrix (`12` Checkpoints: Proves ALL `H1–H6` First! `10.42 h` GPU + `1.1–1.7 h` Stage 0 = `~11.6–12.1 h` Conservative)

| # | Axis | Model | Representation | $N$ (1.0 ep) | Steps | Conservative Train | Eval Time | Hypotheses |
|---|---|---|---|---:|---:|---:|---:|---|
| 1–4 | Axis 1 | `4B` | `FullDecimal_Canon` | `1.2k, 3.6k, 10.8k, 30k` | `75, 225, 675, 1875` | `3.49 h` | `14 m` | `H1,H2,H3` + 4-pt curve |
| 5 | Axis 1 | `4B` | `FullDecimal_NonCanon` | `10,800` | `675` | `0.83 h` | `4 m` | **`H1`** |
| 6 | Axis 1 | `4B` | `Opaque10_Canon` (direct `Q_10(q*)`) | `10,800` | `675` | `0.83 h` | `4 m` | **`H2`** |
| 7 | Axis 2 | `2B` | `FullDecimal_Canon` | `10,800` | `675` | `0.37 h` | `3 m` | **`H4`** |
| 8 | Axis 2 | `8B` | `FullDecimal_Canon` | `10,800` | `675` | `1.22 h` | `6 m` | **`H4`** |
| 9–10 | Axis 3 | `4B` | `MM_FullDecimal` (frozen ViT) | `1,200`, `9,600` | `75, 600` | `1.59 h` | `12 m` | **`H5`** + grounding |
| 11–12 | Axis 4 | `4B` | `MO_Canon`, `MO_NonCanon` | `4,000` × 2 | `250` × 2 | `~1.07 h` *(pilot-dep.)* | `18 m` | **`H6`** (`K=1..8`) |
| **Sum** | | | **Wave 1A (`12` Checkpoints)** | | | **`9.40 h`** | **`61 m` (`1.02 h`)** | **`10.42 h` GPU (`~11.6–12.1 h` incl. Stage 0)** |

### Wave 1B — Full 4-Axis Scaling Curves & Key Ablations (`18` Checkpoints: Sequential Continuation, `8.66 h` GPU)

| # | Axis | Model | Representation | $N$ (1.0 ep) | Conservative Train | Eval Time | Scientific Role |
|---|---|---|---|---:|---:|---:|---|
| 13–14 | Axis 1 | `4B` | `FullDecimal_NonCanon` | `1,200`, `3,600` | `0.37 h` | `7 m` | Full 3-pt common support + $M_{\text{eff}}$ |
| 15–17 | Axis 1 | `4B` | `CompactJSON_Canon` | `1,200`, `3,600`, `10,800` | `1.19 h` | `11 m` | Full 3-pt JSON syntax curve |
| 18–19 | Axis 1 | `4B` | `Opaque10_Canon` | `1,200`, `3,600` | `0.37 h` | `7 m` | Full 3-pt direct-`Q_10` curve |
| 20–22 | Axis 2 | `2B` | `FullDecimal_Canon` | `1,200`, `3,600`, `30,000` | `1.18 h` | `8 m` | Full 4-pt `2B` curve (`30k`!) |
| 23–24 | Axis 2 | `8B` | `FullDecimal_Canon` | `1,200`, `3,600` | `0.54 h` | `10 m` | Full 3-pt `8B` curve |
| 25–26 | Axis 3 | `4B` | `MM_FullDecimal` (frozen ViT) | `2,400`, `4,800` | `1.06 h` | `10 m` | Full 4-pt `8×` MM curve + `4.8k` grounding |
| 27 | Axis 3 | `4B` | `MM_FullDecimal_ViTLast4` | `4,800` | `~0.75 h` *(pilot-dep.)* | `6 m` | Isolated ViT bottleneck ablation + grounding |
| 28–29 | Axis 3 | `2B`, `8B` | `MM_FullDecimal` (frozen ViT) | `4,800` × 2 | `1.37 h` | `10 m` | True `2B / 4B / 8B` MM model scaling |
| 30 | Axis 4 | `4B` | `MO_CompactJSON_Canon` | `4,000` | `~0.53 h` *(pilot-dep.)* | `9 m` | 3-way `K=1..8` syntax comparison |
| **Sum** | | | **Wave 1B (`18` Checkpoints)** | | **`7.36 h`** | **`78 m` (`1.30 h`)** | **`8.66 h` GPU (`19.08 h` GPU / `~20.2–20.7 h` total incl. Stage 0 + overhead)** |

- **Wave 1A (`12` checkpoints)** alone delivers **100% of confirmatory `H1–H6`** within `~11.6–12.1 h` conservative (`+` modest I/O, validation NLL, and final CPU MuJoCo evaluation overhead).
- **Wave 1A + 1B (`30` checkpoints)** delivers the **entire 4-axis multi-curve scaling study** in `~20.2–20.7 h` conservative (`+` overhead, calibrated live by Phase 0 pilot; faster at concise-prompt actual sequence lengths), checkpointed atomically after every single run so Wave 1A results are complete and analyzable immediately upon Wave 1A completion!
- **Optional Wave 2 (Follow-Up Diagnostics, only if requested after Wave 1A+1B)**: Paired 3-seed (`123, 2026`) on `4B Canon` vs `NonCanon` at `3.6k`; `4B Text 1.2k @ 2 ep` & `4B MM 1.2k @ 150 steps` step-matched diagnostics (`P1-2`); `4B MM_Opaque10 {1.2k, 4.8k}` & `4B MM_Blind @ 4.8k` (`P1-8`, `P1-11`); and `val_ood_200` LR sensitivity `{1e-4, 2e-4, 3e-4}` (`P1-1`).

---

## 6. Deliverables & Post-Execution Audit

- Standalone manifest-driven pipeline: `nuxel/v07_scaling.py`, `nuxel/v07_eval.py`, `experiments/build_v07_scaling.py`, `experiments/run_v07_scaling.py`, `experiments/eval_v07_scaling.py`, `experiments/plot_v07_scaling.py`, and `tests/test_v07_scaling.py`.
- Publication-grade figures: `fig17_nuxel_v07_axis1_data_codec.png`, `fig18_nuxel_v07_axis2_model_frontier.png`, `fig19_nuxel_v07_axis3_mm_scaling.png`, `fig20_nuxel_v07_axis4_multiobj_scaling.png`.
- Full **`gpt-6.3-astra --effort high --read-only`** post-execution academic audit, full `pytest` verification on `hznu-server`, verified GPU 1 release (`<= 32 MiB / 0%`), updated `nuxel_technical_doc.md`, and final `nuxel_v07_scaling_report.md` artifact.
