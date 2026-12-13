# Physel-3D v0.3 Design Specification: Hybrid Physical-Decimal Codecs & Anti-Copying Derived-Physics Generalization

**Status**: Approved after adversarial design review with `gpt-6.3-astra --effort high`  
**Baseline Commit**: `027f93b` (v0.2 + full P0/P1 audit closure, 32/32 tests green)

---

## 1. Scientific Motivation

Our v0.2 post-audit Bench 8 experiments uncovered two decisive empirical findings on strictly disjoint train/test material bands (`0/65` overlap across `mass`, `friction`, `stiffness`, `yield_f`):

1. **Geometry vs. Material Generalization Dissociation (Band-Snapping)**: Frozen-vocab `Qwen/Qwen3-VL-4B-Instruct` LoRA generalized linear spatial positions to `4.50 mm` vs. continuous GT (`0.49 mm` vs. 8-bit quantized target), yet hit **0/65** unseen test bins on log-quantized `mass`, `friction`, and `stiffness` — snapping 100% of predictions back to seen training bins (`47.8%–68.5%` relative error, driving strict `S_joint = 0.0%`).
2. **8-Bit Codec Reference Bottleneck**: Even exact 8-bit `canonical_tokens` ground truth scored only `77.1%` `S_joint` (`81.2%` rest stability) under strict MuJoCo verification due to `4.30 mm` quantization jitter.

**Core Research Question (v0.3)**:
> *On a unified canonical physical world graph, how does numerical serialization (opaque discrete bins vs. material-decimal hybrid vs. full physical-decimal vs. compact canonical JSON) govern frozen-vocab LLM compositional generalization to unseen continuous physical parameters and derived physical laws, and does that generalization translate into faithful GT-controlled MuJoCo dynamics?*

---

## 2. Unified Canonical Multi-Codec Architecture

All codecs share a **single canonicalization entry point** (`canonicalize_world`) operating strictly on **original continuous `PhyselWorld` instances** (never re-decoded from 8-bit streams):

```text
PhyselWorld (Continuous)
    │
    ▼ canonicalize_world(rename_bodies=True, rename_physels=True)
Canonical World Graph
    ├── Mode A: Opaque-10bit Discrete (`n_bins=1024`)         [Native IDs + compact bin text]
    ├── Mode B: Full-Decimal Canonical (`full_decimal`)       [Fixed 21-slot SI decimal grammar]
    ├── Mode C: Material-Decimal Hybrid (`material_decimal`)  [10-bit geometry + SI decimal materials]
    └── Mode D: Compact Canonical JSON (`compact_json`)       [Equal-info JSON control baseline]
```

### 2.1 Representation Guarantees (Honest Three-Layer Contract)
- **Layer 1 (`PhysIR` YAML/JSON)**: Lossless serialization of full continuous `PhyselWorld` (including velocities, compliance modes, arbitrary anchors, `smooth_min_k`).
- **Layer 2 (`Full-Decimal` / `Material-Decimal` / `Compact-JSON`)**: Deterministic, bounded-error, **string-idempotent** (`E(D(E(W))) == E(W)`) fixed-slot serialization of the supported generative subset.
- **Layer 3 (`Opaque-8bit` / `Opaque-10bit`)**: Controllable rate-distortion discrete token stream for native Transformer pretraining from scratch.

### 2.2 Canonical Decimal Precision Specification (Bench 9 Profile)

Exact 21-slot `P` line preserved verbatim (`P meta parent x y z qa qb qc sx sy sz e1 e2 mass mu k Fy rm rmu rk`), with `meta = (level << 3) | (neg << 2) | q_largest`:

| Field | Format | Max Rounding Error | Rationale |
|---|---|---|---|
| `x, y, z` (m) | `%.4f` | `0.05 mm` / axis (`0.087 mm` 3D) | Zero contact jitter in MuJoCo |
| `sx, sy, sz` (m) | `%.4f` | `0.05 mm` / axis | Preserves all `0.5 mm` hollow vessel cavity heights (`h - 0.5*w`) |
| `qa, qb, qc` (smallest-3) | `%.4f` | `< 0.01°` | Dominates-preserved nearest decimal grid; rejects illegal norms in strict mode |
| `e1, e2` | `%.2f` | `0.005` | Exact for all factory superquadrics |
| `mass` (kg) | `%.2f` | `0.005 kg` | `"0"` structurally enforced when `sign == -1` |
| `friction` | `%.2f` | `0.005` | Exact for `0.01` factory sampling |
| `stiffness` (N/m) | `%.0f` | `0.5 N/m` | Exact integer stiffness |
| `yield_force` (N) | `%.1f` | `0.05 N` | Exact for `0.1 N` factory sampling |
| `rel_m, rel_mu, rel_k` | `%.2f` | `0.005` | `"0"` when `sign == -1` for `rel_m` |
| `gravity` (m/s²) | `%.2f` | `0.005 m/s²` | Exact `-9.81`, `-3.72`, `-1.62`; `"0"` for lateral axes |
| `joint_limit` (m/rad) | `%.4f` | `0.05 mm` | Matches length precision |
| `joint_fric, joint_damp` | `%.1f` | `0.05` | Exact for `0.1` factory sampling |

**Strict Canonical String Rules**:
1. Any value rounding to zero serializes strictly as `"0"` (never `-0.0000` or `0.0000`).
2. Non-zero values keep exact fixed decimal width (`%.4f`, `%.2f`, `%.1f`, `%.0f`) using round-to-nearest ties-to-even.
3. Strict parser accepts only ASCII digits, `.`, and leading `-`; rejects `NaN`, `Inf`, scientific notation (`1e-3`), `+`, extra leading zeros (`00.5`), surrounding prose, or duplicate `<W>` blocks.
4. Negative cavities (`sign == -1`) strictly require `mass == 0` and `rel_m == 0`; decoder raises on conflict.
5. Smallest-3 quaternion encoder selects the nearest valid 4-decimal grid point satisfying `||r||^2 + max(r_i^2) <= 1.0` so `E(D(E(W))) == E(W)` holds identically on all edge cases (`q/-q`, 90°, 180°, `[0.5, 0.5, 0.5, 0.5]`).

---

## 3. Bench 9 Anti-Copying Protocol & Evaluation Upgrades

### 3.1 Frozen Continuous Corpus + Fresh Confirmatory Test Split
- Freeze `1,200` MuJoCo-verified training worlds + `48` brand-new **unseen confirmatory test worlds** (new seed `202609`, strictly `0` canonical-hash overlap and `0` overlap across all 4 material properties in both raw values and all codec encodings) + `24` **Counterfactual Pairs** (gravity-swap weight test, breakaway-force swap, wall-thickness cavity swap).
- Store lossless `physir_json` and codec-independent `world_hash` per record, then emit all 5 target encodings directly from each continuous world.

### 3.2 Paired Prompt Suites (Eliminating String-Copying Confounders)
1. **Bench 9A (`prompt_si`)**: Neutral direct SI specification (exact continuity with Bench 8).
2. **Bench 9B-Easy (`prompt_derived_easy`)**: Deterministic unit & geometric conversions — full dimensions in `cm` (`/ 200`), mass in `g` (`/ 1000`), stiffness in `kN/m` (`* 1000`), friction in `%` (`/ 100`), yield in `mN` (`/ 1000`), hidden `z` and hollow cavity dimensions.
3. **Bench 9B-Hard (`prompt_derived_hard`)**: Genuine physical law derivation — full dimensions in `cm`, planetary weight `W = m * |g|` (`%.4f N`, verified uniquely invertible to `0.01 kg`), horizontal breakaway force under `2.000 N` normal load (`mu = F_break / 2.0`), spring force at `2.0 mm` compression (`k = F_comp / 0.002`), yield in `mN`, and hidden resting/stack/cavity geometry. Every record is automatically audited for **zero verbatim leakage** of derived material numbers.

### 3.3 Upgraded Metrics & GT-Controlled Paired Rollouts
- **Primary Numerical Generalization Metrics** (solving the nearest-seen Oracle loophole in `S_joint_v02`):
  - `Acc_material_5pct`: Per-object simultaneous `< 5%` relative error on ALL 4 material properties (`mass`, `friction`, `stiffness`, `yield_f`).
  - `Heldout_Band_Hit_pct`: Fraction of predicted dynamic objects landing strictly inside the **true held-out test band**.
  - `Seen_Snap_Rate_pct`: Fraction snapping back into **any seen training band**.
  - `CSG_Geometry_Acc_pct`: Exact per-body cavity ownership, `(sign=-1, level=1, parent='p0')`, and cavity center/size error `< 5 mm`.
- **GT-Controlled Paired MuJoCo Rollout** (solving predicted-mass force cancellation):
  - Applies the **EXACT SAME GT-derived force** (`1.45 * m_gt * |g_gt|` lift, `(mu_gt + 0.35) * m_gt * |g_gt|` horizontal slide, `8.0 N` drawer pull) to BOTH the continuous GT world and the predicted world; measures displacement from each world's actual MuJoCo initial `xpos`; requires no crush AND matching motion within tolerance (`|disp_pred - disp_gt| <= max(0.03 m, 0.35 * |disp_gt|)`).
- **Strict `S_joint_v03`**: `strict_grammar ∧ gravity_ok ∧ strict_topo_csg ∧ pos_3d<15mm ∧ size_3d<8mm ∧ Acc_material_5pct ∧ mujoco_rest_stable ∧ gt_controlled_rollout_ok`.
- **Uncertainty & References**: Report 95% scene-level paired bootstrap CIs (`B=1000`), all 5 `Codec_GT_Reference` baselines (`Original_GT`, `Opaque8_GT`, `Opaque10_GT`, `MaterialDecimal_GT`, `FullDecimal_GT`), simple diagnostic baselines (`Train-Median`, `Nearest-Seen Oracle`), and real Qwen BPE token counts + GPU-seconds + peak VRAM.
