# Physel-3D v0.6 Design Specification (Rev 2 — Post Astra-High Pre-Execution Audit)

**Status**: Hardened after `gpt-6.3-astra --effort high` pre-execution audit (`P0-1`..`P0-19` + `P1-1`..`P1-14` + `G01`..`G08` all incorporated)  
**Hardware Discipline (`G08`)**:
- **Zero model retraining**: strictly read-only `eval()` + `torch.inference_mode()` on frozen `Qwen/Qwen3-VL-4B-Instruct` and saved v0.4/v0.5 3-seed LoRA adapters (adapter `safetensors` SHA-256 logged before & after each wave).
- **Strictly 1 single free GPU**: pin exact **GPU UUID** (queried live via `nvidia-smi` immediately before each GPU wave; never touch occupied GPUs), run Bench 4-v2 -> Bench 11-v2 -> Bench 12-v2 **strictly sequentially** inside a single exclusive runner, and run a background `nvidia-smi` monitor every 15s logging PIDs/VRAM to prove zero multi-GPU overlap.
- **Pure CPU for Tier A & Blender rendering**: `CUDA_VISIBLE_DEVICES=""` and `scene.cycles.device = 'CPU'`.
- **Complete archival isolation**: all new v0.6 outputs live under `results_v06_core/`, `results_v06_bench4/`, and `results_v06_scale_eval/`; historical `results_final/`, `results_v02/`, `results_v04/`, `results_v05_*` remain strictly read-only.
- **Deterministic RNG**: never use Python `hash()`; use `hashlib.sha256` derived seeds + independent RNG streams everywhere.

---

## 0. Phase 0 Mandatory Hard Gates (`G01`–`G08`)

Every benchmark suite runs its Phase 0 gate script BEFORE formal evaluation and persists candidate/rejection statistics (`P1-14`):
- **G01 (Geometry)**: Zero unsigned-distance IO degeneracy; unified input budget (same surface points + oriented normals + multi-view ray free-space) across representations; primary Physel-3D fitting uses unknown-`K` Auto-LOD (`max_physels=3`), with GT-`K` oracle only as secondary diagnostic.
- **G02 (Physics)**: Real `MuJoCo 4.1.0` on Linux x86_64 (`assert mujoco.__version__ == "4.1.0"`, zero silent analytical fallback); feasible non-crushing action windows verified upfront; no illegal initial states.
- **G03 (Fairness)**: Unified `KnownInfoManifest` generates `Static_URDF`, `Blender_Code`, and `PhysIR` with field-by-field round-trip verification; byte-identical pre-interaction prompt check under hidden-truth swap; full **2×2 closed-loop factorial** isolating Representation vs Physics-Tooling.
- **G04 (LLM Protocol)**: Frozen prompt templates, greedy decoding (`do_sample=False`, `max_new_tokens=512`), exact model/tokenizer revision + chat template logged, strict single-JSON schema parser (no silent repair), unified `set_pose` patch whitelist, immediate termination on crush, full raw failure logs preserved.
- **G05 (Leakage)**: Layered overlap audit against actual frozen training files:
  - `results_v04/corpus_train.jsonl` (1,200 rows, `sha256=3a0b2dcb2139...`)
  - `results_v05_arith/corpus_train_v05_noisy.jsonl` (1,200 rows, `sha256=00a2c6719034...`)
  - `results_v05_mm/mm_train.jsonl` (1,200 rows, `sha256=0b548b80a451...`)
  - Plus historical v0.5 test sets (confirming all v0.6 worlds are newly sampled, non-duplicate OOD worlds).
- **G06 (Counterfactuals)**: Certified `Best_Constant_Per_Dx <= 25.0%` on `CF-80` (`12 forward + 8 reverse` across 4 disjoint stiffness tiers); strictly balanced `10 forward + 10 reverse` A/B arm orientations per subtype on `Vis-CF-60` with verified tokenized prompt equality; distinguishable two-object materials (`>= 15%` gap) on `Binding-Swap-48`.
- **G07 (Statistics)**: Explicit independent resampling units per benchmark (`World` / `Scene` / `Twin Pair` / `Task` / `CF Pair`), `B = 10,000` stratified/clustered bootstrap CIs, exact boundary-safe Wilson/Newcombe intervals when rates hit `0%` or `100%`, and **Holm–Bonferroni** FWER control (`α = 0.05`) on pre-registered primary confirmatory comparisons. Never claim `N=100` proves `0%` population error or detects arbitrarily small effects.
- **G08 (Hardware)**: Verified single-GPU UUID lock, continuous VRAM/PID monitor log, CPU-only Tier A/Blender, adapter SHA-256 unchanged pre/post run.

---

## 1. Tier A — Large-Scale Core Representation Benchmarks (`results_v06_core/`, Pure CPU + MuJoCo `4.1.0`)

### 1.1 Bench 1-v2 (`N = 100` Scenes: 5 Families × 20, Held-Out Split + Shared 3% Outlier Stress, `P0-1`, `P0-2`, `P1-1`)
- **Scene Families (`seed = 60100`, 5 × 20 = 100 independent scenes)**:
  1. `rotated_rounded_box` (20): random extents `[0.04, 0.16] m`, `eps ∈ [0.15, 0.35]`, random 3D rotation.
  2. `rotated_cylinder` (20): random radius/height, `e1 ∈ [0.15, 0.30], e2 = 1.0`, random tilt `≤ 35°`.
  3. `two_part_union` (20): randomized L-brackets & T-blocks (`K = 2` positive physels, random arm ratios & yaw).
  4. `multi_body_tabletop` (20): fixed table + 2–4 randomized dynamic/articulated bodies (target body evaluated on held-out split; all 20 worlds evaluated for full-scene compactness).
  5. **`non_superquadric_out_of_family` (20, closes `P0-2`)**: genuinely **non-superquadric** watertight meshes (`trimesh` tapered frustums / truncated pyramids and chamfered hexagonal prisms — cannot be represented with zero error by a single superquadric!), evaluated via exact `trimesh` signed distance & face normals so Bench 1 tests out-of-family approximation rather than purely native shapes!
- **Eliminating Unsigned-Distance IO Degeneracy (`P0-1`)**:
  - **`PointCloud (Unoriented)`**: surface Euclidean RMSE & unsigned normal error `acos(|n_pred · n_gt|)` reported; IO Accuracy explicitly marked **`N/A`** (cannot define sign without normals).
  - **`PointCloud (Oriented Normals)`**: genuine local signed-distance reconstruction `s(q) = sign(dot(q - p_nn, n_nn)) * ||q - p_nn||` using the exact same oriented surface normals provided to Physel-3D! Reports full IO Accuracy, Euclidean RMSE, and signed + unsigned normal error.
  - **`Voxel (1.5 cm)`**: signed volumetric occupancy grid (`-d` inside, `+d` outside) + Euclidean surface distance.
  - **`Mesh (ConvexHull)`**: exact watertight mesh signed distance & face normals.
  - **`Surface-Initialized Gaussian Splat Proxy (1,200 splats)`** (explicitly named as a surface-initialized proxy, NOT multi-view trained 3DGS; plus rate-distortion sweep at `{300, 1200}` splats per `P1-1`):
    - **Signed occupancy**: Gaussian density field `ρ(q) = sum_i exp(-0.5 * d_Maha^2)` with density threshold `τ` calibrated on a disjoint validation split (`seed = 60099`, 10 scenes) AND an oriented-splat signed projection variant; reports IO Accuracy, **true Euclidean surface distance RMSE** (nearest Gaussian surface/center Euclidean distance, NEVER raw Mahalanobis distance!), **5 mm Euclidean false-contact rate**, and signed + unsigned normal error!
  - **`Physel-3D (Auto-LOD Primary, unknown K)`**: fits `K ∈ {1, 2, 3}` automatically WITHOUT knowing GT primitive count! (GT-`K` oracle fit logged separately as secondary diagnostic.)
- **Strict Shared 3% Outlier Stress (`P0-2`)**: On all `N = 100` scenes, exact `n_outliers = round(0.03 * N_surface)` off-surface points (`d_gt > 0.03 m`, exact ratio logged) are injected into the **identical** observation set fed to BOTH `Gaussian Splat Proxy` and `Physel-3D (Auto-LOD)` (both with identical free-space points / normals).
- **Resampling Unit**: Scene (`N = 100`), stratified by the 5 families (`B = 10,000`).

### 1.2 Bench 2-v2 (`N = 100`: 30 Twin Pairs + 20 Stratified SWAP + 20 Ultra-Fragile, `P0-3`, `P1-2`)
- **Independent Sub-Stepped Noisy Physical Probe Simulator (`seed = 60200`)**:
  - **30 Counterfactual Twin Pairs (60 cases, clustered by `twin_group`!)**: 10 `mass` pairs, 10 `stiffness` pairs (covering high margin, **small positive safe margin `0.4–1.2 N`**, AND **over-optimistic prior** cases where prior yield overestimates true yield!), 10 `friction` pairs.
  - **20 Stratified SWAP Anomaly Cases (4 × 5, closes `P0-3A`)**:
    - `5 × gross_sensor_glitch`: `2.5 N` push yielding impossible `10–22 N` tangential sensor spike.
    - `5 × plausible_local_friction`: physically plausible local sticky/slippery patch (`μ_local` differs by `±0.28–0.38` from `μ_global`, within `[0, 2.5 N]`!).
    - `5 × near_threshold_anomaly`: borderline innovation residual near `χ²` threshold (`D² ∈ [0.85·χ², 1.35·χ²]`).
    - `5 × genuine_global_change`: **true global friction shift** (tests that a naive "reject everything" gate fails to adapt when the real object actually changed!).
  - **20 Ultra-Fragile Boundary Cases**: `μ_y - 2σ_y ≤ 0` (`y_true ∈ [0.4, 1.0] N`) — explicitly framed as **CBF boundary-rule verification** alongside the risk–coverage trade-off across all 100 cases!
- **6 Fair Methods** (identical per-case noise RNG, explicitly specifying which share CBF/prober):
  1. `Prior-Only (No Calibration)`
  2. `Naive-Fixed-Probe (5 N, w/o CBF)`
  3. `LCB-Simple-Safe (1-sigma LCB force cap, Uncalibrated-EKF)` (`P1-2`)
  4. `Uncalibrated-EKF (CBF Prober, w/o Robust Gating)`
  5. `Physical-Range + Chi2-Gated EKF (exact D² > χ²_{d,0.999}, CBF Prober)` (exact dimension-dependent Chi-square gate + physical range check!)
  6. `Physel-3D (Full: CBF + Hierarchical SWAP Local Patch)`
- **Metrics**: Cluster-level (`30` twin pairs) MAE reduction, `fragile_crush_rate_pct`, **safe task completion rate**, abstention rate, **risk–coverage curve**, **true SWAP friction drift (`|μ_post_anomaly - μ_pre_anomaly|`)** separate from final error, anomaly detection **Precision / Recall / F1** (over the 15 anomaly vs 5 genuine-global-change cases!), and `swap_patch_logged_pct` strictly labeled as mechanism diagnostic.

### 1.3 Bench 3-v2 (`N = 100`: 60 Cross-Gravity + 40 Split Cross-Scale in Real MuJoCo `4.1.0`, `P0-4`, `P1-3`, `P1-4`)
- **Strict Real MuJoCo `4.1.0` (`seed = 60300`, zero fallback; feasibility pre-checked `yield_f >= 2.2 * max_required_force` on all 100 cases, `P1-4`)**:
  - **60 Cross-Gravity cases**: `|g| ∈ [0.8, 16.0] m/s²`, `m ∈ [0.2, 1.8] kg`, `μ ∈ [0.15, 0.85]`, 20 each of `lift_to_target`, `push_without_overshoot`, `free_drop_prediction`.
  - **20 Exact Similarity Scaling cases (`P0-4`)**: `s ∈ [0.5, 2.0]` with exact Buckingham-Pi scaling `L'=sL, m'=s³m, k'=s²k, F_y'=s³F_y` preserving `F_y/(mg)` and `kL/(mg)`.
  - **20 Material-Preserving Physical Scaling cases (`P0-4`)**: `s ∈ [0.5, 2.0]` with `m'=s³m, k'=sk, F_y'=s²F_y` (explicitly evaluating physical robustness when gravity breaks geometric similarity!).
- **Independent Code Paths (`P0-4`, `R2-P0-2`)**:
  - `SI-Units Analytical`: independently computes dimensional force from SI `(m_est, g_est, μ)`.
  - `Dimensionless-Physel3D`: independently executes `m_hat = world.field.nondimensionalize(m_est, "mass") -> F_hat_lift = 1.40 * m_hat, F_hat_push = (mu + 0.45) * m_hat -> world.field.redimensionalize(F_hat, "force")` (valid for ANY `mass_ref_kg`, not only `mass_ref_kg == m`, and using the exact same public noisy estimate under 15% noise!). Asserted independent via unit test + numerical parity margin `|F_physel - F_si| < 1e-9 N` and trajectory equivalence within `±1.0 mm`.
  - Plus `Earth-Hardcoded` & `No-Gravity-Field-Update`, AND fixed-seed **±15% multiplicative mass/gravity noise stress** shared identically across policies (`P1-3`).

### 1.4 Bench 5-v2 (`N = 100` Worlds × 20 Legal Symmetry Perturbations = `2,000` Trials, `P1-7`, `P1-8`)
- **5 World Families × 20 = `100` Independent Worlds (`seed = 60500`)**: 20 single rotated superquadrics, 20 two-part unions, 20 hollow CSG cup/bowl worlds, 20 stacked + articulated drawer worlds, 20 bidirectional cyclic Tarjan-SCC worlds.
- **Mathematically Legal Symmetries Only (`P1-8`)**: restrict axis permutations strictly to physically exact superquadric symmetry subgroups (e.g., full 24-element octahedral group when `e1 == e2`, Z-axial/180° flips when `e1 != e2`), PLUS body/physel ordering permutations and `q ↔ -q` sign flips!
- **Multi-Level Verification (`P1-7`)**: verify exact canonical token string uniqueness, per-body/per-physel/per-edge reference integrity, AND worst union-SDF invariance error, with **World (`N = 100`)** as the bootstrap unit (`P0-18`).

### 1.5 Bench 6-v2 (`N = 200` Procedural Worlds + Quaternion Boundary Stress in Real MuJoCo `4.1.0`, `P1-9`, `P1-10`)
- **200 Stratified Procedural Worlds (`seed = 60600`)** + separate **40-world Quaternion/Boundary Stress Subset** (`180°`, `179.9°`, equal-max-component ties `[0.5,0.5,0.5,0.5]`, `q ↔ -q` flips, codec range edges).
- Evaluates **Original Uncompressed World**, `opaque_6bit`, `opaque_8bit`, `opaque_10bit`, `opaque_12bit`, **`full_decimal`**, and **`compact_json`** on identical canonicalized worlds in real MuJoCo `4.1.0`, reporting **real `Qwen3-VL-4B` BPE tokens** (no `chars/4`!), `rest_stable` rate with Wilson 95% CI, pose drift, material rel error, gravity lateral error, and clipping counts.

### 1.6 Bench 7-v2 (`N = 100` Shapes: 50 Hollow + 50 Solid Including Envelope-Matched Controls, Unified Ray Sensor, `P0-16`, `P1-11`)
- **Balanced 100 Shapes (`seed = 60700`)**:
  - **50 Solid Negative Controls**: 15 rotated rounded boxes, 10 L-brackets, 10 T-blocks, **8 solid cylinders matching cup outer envelopes**, **7 solid filled bowls matching bowl outer envelopes** (prevents guessing hollowness from outer silhouette!).
  - **50 Hollow CSG Vessels**: 25 randomized hollow cups + 25 randomized hollow bowls (`r ∈ [44, 78] mm`, `h ∈ [42, 82] mm`, `wall ∈ [8, 15] mm`).
- **STRICT UNIFIED MULTI-VIEW DEPTH-RAY OBSERVATION MODEL (`P0-16`, `R2-P0-3`)**:
  - **ZERO GT cavity branching!** Every single one of the 100 shapes is observed by the **exact same 10 calibrated virtual depth cameras** (6 elevated oblique + 4 overhead cameras casting rays using **conservative fixed-step bracketed ray marching `dt = 1.5 mm` (`< 0.2 × min_wall_8mm`) + 14-iteration bisection to `1e-5 m`**, never raw radial-SDF sphere-tracing jumps, and verified against an independent high-precision `0.25 mm` first-hit reference raycaster!):
    - Ray hit points + numerical surface normals = `surface_points`, `surface_normals` (fixed ray budget & identical surface tolerance).
    - Points sampled strictly along each ray *before* the hit (`t ∈ [0.15·t_hit, t_hit - 0.008 m]`) = `free_space_points` (naturally penetrates into real open cavities and bounces off solid lids without any GT label!).
- **Baselines & Metrics (`P0-16`, `P1-11`)**:
  - Compare **`Physel-3D Auto-LOD`**, **`Mesh (ConvexHull)`**, AND a **CPU Non-Convex `Multi-View Ray-Carved TSDF / Voxel Occupancy` baseline** built from the exact same depth rays!
  - Evaluate **held-out surface RMSE** (disjoint surface points, never fitting residuals), **held-out IO accuracy**, **cavity discovery TP/FP/F1**, **cavity free-space recall** AND **wall occupancy specificity** (preventing empty-space cheating!), and **GT-rim open SDF** (queried at GT rim coordinates, never predicted coordinates).
  - Explicitly note (`P1-11`) that Bench 7 evaluates **CSG geometric cavity reconstruction** (not MuJoCo inner-cavity collision, since `mujoco_bridge.py` currently uses outer collision envelopes with cavity-carved inertia).

---

## 2. Tier B — Bench 4-v2 (`N = 100`, 9-Condition Controlled Frozen-LLM Benchmark, 1 Single GPU, `P0-5`..`P0-9`, `P0-19`)

### 2.1 Four Balanced Task Families (5 Subtypes, `N = 100`, `seed = 60400`)
All probes AND executions run in **real MuJoCo `4.1.0`** (zero analytical probe simulator or fallback!).
1. **`uncertain_fragile_lift` (25 tasks)**:
   - **Zero Prior-Bias-Direction OR Yield-Leakage Shortcut (`P0-8A`, `R2-P0-1`)**: Sample **shared overlapping public priors FIRST** — `m_prior ∈ [0.22, 0.30] kg` (`mass_std = 0.14 kg`) AND **independent public `yield_prior ∈ [5.4, 6.8] N` (`yield_std = 0.6 N`)** drawn solely from `(m_prior)` (NEVER conditioned on `m_true`!). Then sample hidden `m_true` symmetrically EITHER lighter (`0.55–0.75× m_prior`, 12 tasks) OR heavier (`1.30–1.55× m_prior`, 13 tasks) with `yield_true = yield_prior` subject to `1.28·m_true·g < yield_true` (guaranteed since `max(1.28·1.55·0.30·9.81) = 5.84 N`; resample public prior pair if violated so BOTH lighter & heavier arms share the EXACT same public `(m_prior, yield_prior)` distribution — verified in Phase 0 by AUC `≈ 0.5` classifier check over all public fields!).
   - Fixed `duration_s = 0.40`, vertical force only `[0, 0, fz]`, `grip_force_n`. Must achieve `z_disp >= 0.03 m` without crush (either `grip_f`, `|F|`, or MuJoCo contact force `> yield_force_n`).
2. **`uncertain_friction_push` (25 tasks)**:
   - Sample **shared overlapping public prior** `μ_prior ∈ [0.38, 0.52]` (`friction_std = 0.28`) FIRST, then sample hidden `μ_true` symmetrically either slippery (`[0.10, 0.22]`, 13 tasks) or high-friction (`[0.68, 0.85]`, 12 tasks), `m ∈ [0.35, 0.65] kg`.
   - Fixed `duration_s = 0.40`, horizontal force only `[fx, 0, 0]`. Must finish in `x ∈ [0.08, 0.42] m` with **trajectory-wide max `x <= 0.50 m`** (prevents overshoot!) and no crush.
3. **`cross_gravity_lift` (25 tasks)**:
   - Known mass `m ∈ [0.25, 1.10] kg` (`low std`), unseen continuous gravities `|g| ∈ [1.20, 14.80] m/s²` (spanning Moon, Mars, Earth, high-g).
   - Fixed `duration_s = 0.40`, vertical force only `[0, 0, fz]`. Must achieve `z_disp ∈ [0.05, 0.48] m` with **trajectory-wide max `z_final <= 0.65 m`** and no crush.
4. **`scene_repair_and_drawer` (25 tasks — reported BOTH combined AND separately as `13` drawer + `12` patch per `P1-5`)**:
   - **13 `articulated_drawer_pull` tasks (`R2-P0-5`)**: Prismatic joint (`limits=(0, 0.30)`), randomized across low-yield delicate drawers (`static_friction ∈ [1.2, 2.2] N`, `yield_force_n ∈ [4.2, 5.8] N`) AND heavy high-friction drawers (`static_friction ∈ [5.8, 7.8] N`, `yield_force_n ∈ [11.5, 16.0] N`) so the intersection of feasible constant pull forces across all 13 drawers is **provably empty** (verified by Phase 0 Constant Oracle on drawer subset!). Fixed `duration_s = 0.40`, horizontal force `[fx, 0, 0]`; judged by **MuJoCo joint displacement `qpos >= 0.08 m`** without crush!
   - **12 `scene_stability_patch` tasks (`P0-7`, `R2-P0-5`)**: Cup tilted by true angle `θ ∈ [24°, 38°]` (using exact **half-angle `cos(θ/2), sin(θ/2)`** verified by inverse rotation!) and penetrating randomized table top `z_top ∈ [-0.06, +0.06] m` (no implicit `z=0` floor!) with randomized cup half-height `hz ∈ [0.045, 0.085] m`.
     - Shared strict `set_pose` patch whitelist (only target `z` height & `quat` in world coordinates `wxyz` — **`pos[0], pos[1]` strictly locked to initial X/Y** so lateral teleportation off the table is impossible; transactional rollback on invalid patch, identical across ALL representations!).
     - Physicalized pass criteria: initial geometric gap error `<= 2 mm` & zero penetration (`> -1 mm`), final `+Z` tilt `< 5°` (`q ~ -q` & yaw invariant for axisymmetric cups), resting on table with `max_final_speed < 0.05 m/s` and `max_final_angvel < 0.5 rad/s` in MuJoCo `4.1.0`.

### 2.2 Unified `KnownInfoManifest` & Full 9-Condition Matrix (`P0-5`, `P0-6`)
All full-information representations are generated deterministically from one **`KnownInfoManifest`** dict containing ONLY public observable state (verified by round-trip field-equality check AND byte-identical pre-interaction prompt check under hidden-truth swap!):
- **Geometry-Only Controls (Open-Loop, 1 round — explicitly separated from equal-info conditions!)**:
  1. `PointCloud_Summary`
  2. `3DGS_Summary`
- **Equal-Information Open-Loop Comparison (1 round, NO `include_diagnostics` leak!)**:
  3. `Static_URDF` (complete URDF XML with exact gravity, pose/rpy, size, mass, friction, yield, joint limits/damping/friction, and prior `std` XML comments)
  4. `Blender_Code` (complete procedural Blender Python script with exact same gravity, pose, size, mass, friction, yield, joint, and prior `std` parameters)
  5. `Physel3D_OpenLoop` (clean `PhysIR` YAML without diagnostic hints)
- **Strict 2×2 Closed-Loop Factorial (4 rounds, identical `remaining_rounds` notice, final-round no-probe rule, immediate termination on crush!)**:
  6. `Blender_Code_ClosedLoop_Raw` (`enable_calibration=False, enable_cbf=False, feedback_mode='raw'`)
  7. `Physel3D_ClosedLoop_Raw` (`enable_calibration=False, enable_cbf=False, feedback_mode='raw'`)
  8. `Blender_Code_ClosedLoop_Full` (`enable_calibration=True, enable_cbf=True, enable_probe_recommendation=True, enable_dynamic_representation=True`)
  9. `Physel3D_ClosedLoop_Full` (`enable_calibration=True, enable_cbf=True, enable_probe_recommendation=True, enable_dynamic_representation=True`)

### 2.3 Phase 0 Three-Layer Oracles & Pre-Registered Confirmatory Statistics (`P0-8B`, `P0-9`, `P0-19`)
- **Three-Layer Phase 0 Oracles**: (1) `Hidden-GT Oracle` (`100/100` target verifying every task is physically solvable), (2) `Public-Info + Probe Oracle` (verifying safe MuJoCo probing solves uncertain tasks within 4 rounds), (3) `Constant / Prior-Only Policy` (verifying uncertain tasks are NOT trivially solved by fixed actions or prior mean).
- **Pre-Registered Primary Confirmatory Comparisons (3 Comparisons, Holm–Bonferroni FWER `α = 0.05`)**:
  1. `Physel3D_OpenLoop` vs `Blender_Code` (open-loop representation effect)
  2. `Physel3D_OpenLoop` vs `Static_URDF` (open-loop representation effect vs robotics standard)
  3. `Physel3D_ClosedLoop_Full` vs `Blender_Code_ClosedLoop_Full` (tool-matched closed-loop representation effect)
- **Secondary / Exploratory Comparisons** (clearly labeled as secondary): `Physel3D_ClosedLoop_Raw` vs `Blender_Code_ClosedLoop_Raw`, tool-effect `Full` vs `Raw`, and vs geometry-only controls `PointCloud_Summary` / `3DGS_Summary`.
- **Full Diagnostics**: per-family (`25/25/25/13/12`) breakdown, exact McNemar discordant counts `(b, c)`, raw + Holm-adjusted `p`, paired 95% Bootstrap CI (plus boundary-safe Wilson/Newcombe intervals), `first_try_crush_rate`, `ever_crushed_rate`, `schema_valid_rate`, `last_round_probe_rate`, `no_execution_rate`, `repeated_action_rate`, `cbf_rejection_rate`, real Qwen3-VL BPE token counts (rep-only, full prompt, cumulative multi-round, output), and separated prefill/gen/MuJoCo latency.

---

## 3. Tier C — Zero-Retrain `N = 100` Scale-Up of Bench 11 & Bench 12 (1 Single GPU, `P0-10`..`P0-15`)

### 3.1 Bench 11-v2 (`N = 100` New OOD Worlds + `CF-80`, 3 Seeds, Standalone Inference-Only Runner)
- **New Disjoint Worlds (`seed = 61100`)** audited against `results_v04/corpus_train.jsonl`, `results_v05_arith/corpus_train_v05_noisy.jsonl`, AND historical v0.5 test worlds:
  - `Clean4-Elastic-100` (`N = 100` clean elastic worlds; non-divisibility gate not applied to Clean4)
  - `Noisy1.5%-100` (`N = 100`, strict Decimal post-serialization non-divisibility + enforced noise bounds on fallback candidates too!)
  - `UnseenIrregDx-100` (`N = 100`, unseen `|g|, N_load, dx ∈ {1.3, 1.7, 2.3} mm` + strict non-divisible noise)
  - **`Stress-CF80-WideNoisy` (`R2-P0-4`)**: `80` pairs / `160` arms = `20` `cf_grav_noisy_denom` + `20` `cf_fric_noisy_denom` + **`20` `cf_stiff_wide_denom` structured as `12 forward (shared dx_A = 2.3 mm across all 12; 4 strictly non-overlapping ±5% stiffness tiers × 3) + 8 reverse (shared dx_B = 1.1 mm across all 8; 4 strictly non-overlapping ±5% stiffness tiers × 2)` -> enforced by per-dataset assertion that after any continuous perturbation all 4 forward & 4 reverse ±5% intervals remain strictly disjoint AND exact joint optimization verifies `exact_joint_optimum <= 25.0%`!** + `20` `cf_stiff_wide_num`, with diversified continuous parameters across pairs.
- **Saved Adapters (12 adapters × `460` prompts = `5,520` predictions, standalone `run_bench11_v06_eval.py`)**:
  - Primary same-training-version comparison (v0.5 Wave 11B): `FullDecimal_Direct_v05Noisy`, `FullDecimal_Calc_v05Noisy`, `Opaque10_Direct_v05Noisy` (3 seeds each).
  - Historical zero-shot transfer baseline: v0.4 `CompactJSON_Direct` (3 seeds, explicitly tagged as historical zero-shot transfer!).
- **Metrics**: `S_joint_full`, `E_arith` (**valid-only, common-valid, AND unconditional** per `P1-12`), unconditional `Direct E_quant_all`, exact Decimal `<calc>` audit, `achieved_constant_pair_rate` + `certified_constant_upper_bound <= 25%` + `exact_joint_optimum`, and base-world / CF-pair clustered 95% CIs (conditional on 3 seeds).

### 3.2 Bench 12-v2 (`N = 100` New OOD Worlds + `Vis-CF-60` + Enlarged Grounding, 3 Seeds, Option B = `4,188` Predictions)
- **Stratified `N = 100` Family Quota (`P0-13`, `seed = 61200`)**:
  - `13` single solid box + `13` single solid cylinder + `13` single hollow cup + `13` single hollow bowl + **`24` two-object stacked + `24` two-object side-by-side** = `100` worlds (providing **`48` independent 2-object worlds** for `Binding-Swap-48` and `8 × 6 = 48` stratified worlds for `Color-Perm-48`!). Report BOTH overall AND **family-macro average**!
- **Balanced `Vis-CF-60` (`P0-15`)**: `20` Hollow-vs-Solid (`10` fwd / `10` rev) + `20` Stacked-vs-Side (`10` fwd / `10` rev) + `20` Thin-vs-Thick Wall (`10` fwd / `10` rev), evaluated via hidden role metadata with verified tokenized prompt equality across arms. Report BOTH **strict absolute+diff wall metric (`|w_hat - w| < 3 mm` on both arms + `|Δw_hat - Δw| < 3 mm`)** AND legacy diff-only metric!
- **Option B Grounding Protocol (`P0-14`, `P1-13`, `4,188` total predictions)**:
  - All 5 saved 3-seed conditions on `MM-Hard-100` (`1,500`) + `Vis-CF-60` (`1,800`).
  - `MM_FullDecimal` (3 seeds) on **`MM-SI-100` (`300`)** + **`RGB-Shuffle-100` (`300`, strict fixed-point-free derangement, reporting matched-count vs mismatched-count strata and image-tracking vs text-tracking!)** + **`Color-Perm-48` (`144`, paired cleanly against `MM-SI-100`!)** + **`Binding-Swap-48` (`144`, paired against `MM-SI-100`, enforcing `>= 15%` pairwise material distinguishability + reporting `no-swap` baseline + strict `<5%` all-4 materials + regime + pos `<= 30 mm`!)**.
- **Blender `5.0.1` Cycles CPU Rendering**: `100 + 120 + 48 = 268` worlds × 2 views = `536` `448×448` PNGs (`CUDA_VISIBLE_DEVICES=""`), audited for `0` clipping, `0` forbidden geometry terms, and layered leakage against `results_v05_mm/mm_train.jsonl` + historical v0.5 test worlds.
