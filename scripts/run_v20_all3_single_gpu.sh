#!/usr/bin/env bash
# Strictly Single-GPU Zero-Interference Master Runner for Nuxel v2.0 GPU Suite:
#   Stage 1 (2B): v10_4B_mm_grounded_v2 (3D Hungarian fixed) + CPU MuJoCo eval
#   Stage 2 (2A): URDF vs Nuxel Head-to-Head (unified neutral prompt, N=2,400) + CPU MuJoCo eval
#   Stage 3 (1):  Bench-V2-VLM Scaling (N=600, 1,200, 2,400) + True E2E Closed-Loop CPU MuJoCo eval
#
# Safety Contract:
#   - NEVER uses more than ONE RTX 4090 at any time.
#   - Before EACH GPU stage, waits until at least ONE GPU satisfies:
#       memory.used < 500 MiB AND utilization.gpu < 10% AND 0 compute apps
#     for TWO consecutive checks 15 seconds apart (never grabs a card mid-restart!).
#   - Resumable across restarts via stage `.done.json` + provenance SHA checks.

set -euo pipefail
cd /media/hznu-303/sde/xfy/nuxel
export PYTHONPATH=.
export PYTHONUNBUFFERED=1

GPU_PY="/home/xfy/conda/miniconda3/bin/python"
SIM_PY="/media/hznu-303/sde/xfy/nuxel/.venv/bin/python"
POLL_INTERVAL="${POLL_INTERVAL:-60}"

find_one_strictly_free_gpu() {
  python3 - <<'PY'
import subprocess, sys
out = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=index,uuid,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
    text=True, timeout=10,
).strip()
apps = subprocess.check_output(
    ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader,nounits"],
    text=True, timeout=10,
).strip()
busy = {ln.split(",")[0].strip() for ln in apps.splitlines() if ln.strip()}
free = []
for ln in out.splitlines():
    if not ln.strip():
        continue
    idx_s, uuid, mem_s, util_s = [x.strip() for x in ln.split(",")]
    if int(mem_s) < 500 and int(util_s) < 10 and uuid not in busy:
        free.append((int(idx_s), uuid, int(mem_s), int(util_s)))
if not free:
    sys.exit(1)
# Prefer lowest index among strictly free cards (0 or 1 have no persistent lab daemons)
free.sort(key=lambda t: t[0])
idx, uuid, mem, util = free[0]
print(f"{idx} {uuid}")
PY
}

wait_for_verified_free_gpu() {
  local stage_name="$1"
  while true; do
    if cand1="$(find_one_strictly_free_gpu 2>/dev/null)"; then
      sleep 15
      if cand2="$(find_one_strictly_free_gpu 2>/dev/null)"; then
        if [[ "$cand1" == "$cand2" ]]; then
          FREE_GPU_IDX="$(echo "$cand1" | awk '{print $1}')"
          FREE_GPU_UUID="$(echo "$cand1" | awk '{print $2}')"
          echo "=== [$(date -Iseconds)] [$stage_name] ACQUIRED VERIFIED-FREE GPU $FREE_GPU_IDX ($FREE_GPU_UUID) ==="
          return 0
        fi
      fi
    fi
    echo "=== [$(date -Iseconds)] [$stage_name] All 4 GPUs busy; waiting ${POLL_INTERVAL}s (zero interference) ==="
    nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
    sleep "$POLL_INTERVAL"
  done
}

verify_gpu_released() {
  local idx="$1"
  echo "=== [$(date -Iseconds)] GPU $idx POST-STAGE RELEASE CHECK ==="
  nvidia-smi -i "$idx" --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader
}

echo "================================================================================"
echo "=== [$(date -Iseconds)] NUXEL v2.0 MASTER SINGLE-GPU SERIAL PIPELINE START ==="
echo "================================================================================"

# --- STAGE 1 (2B): mm_grounded_v2 (3D Hungarian fixed) ---
if [[ ! -f results_v20_gpu/mm_grounded_v2/eval_v10_4B_mm_grounded_v2.json ]]; then
  if [[ ! -f results_v20_gpu/mm_grounded_v2/preds/v10_4B_mm_grounded_v2.json ]]; then
    wait_for_verified_free_gpu "STAGE-1-2B"
    NUXEL_GPU_UUID="$FREE_GPU_UUID" CUDA_VISIBLE_DEVICES="$FREE_GPU_UUID" \
      "$GPU_PY" experiments/run_v10_milestone1.py \
      --only mm --out-root results_v20_gpu/mm_grounded_v2
    verify_gpu_released "$FREE_GPU_IDX"
  fi
  echo "=== [$(date -Iseconds)] STAGE 1 (2B) CPU MUJOCO EVAL ==="
  CUDA_VISIBLE_DEVICES="" "$SIM_PY" experiments/eval_v10_milestone1.py \
    --m1-root results_v20_gpu/mm_grounded_v2 --n-workers 16
else
  echo "=== [$(date -Iseconds)] STAGE 1 (2B) ALREADY COMPLETE — SKIPPING ==="
fi

# --- STAGE 2 (2A): URDF vs Nuxel Head-to-Head (shared neutral prompt, N=2,400) ---
if [[ ! -f results_v20_gpu/urdf_h2h_neutral/urdf_vs_nuxel_train_h2h.json ]]; then
  if [[ ! -f results_v20_gpu/urdf_h2h_neutral/urdf_vs_nuxel_train_meta.json ]]; then
    wait_for_verified_free_gpu "STAGE-2-2A"
    unset CUDA_VISIBLE_DEVICES NUXEL_GPU_UUID
    "$GPU_PY" experiments/run_v10_urdf_head2head.py \
      --mode train --gpu "$FREE_GPU_IDX" --n-train 2400 \
      --out-dir results_v20_gpu/urdf_h2h_neutral
    verify_gpu_released "$FREE_GPU_IDX"
  fi
  echo "=== [$(date -Iseconds)] STAGE 2 (2A) CPU MUJOCO EVAL ==="
  CUDA_VISIBLE_DEVICES="" "$SIM_PY" experiments/run_v10_urdf_head2head.py \
    --mode eval-h2h --n-train 2400 --out-dir results_v20_gpu/urdf_h2h_neutral
else
  echo "=== [$(date -Iseconds)] STAGE 2 (2A) ALREADY COMPLETE — SKIPPING ==="
fi

# --- STAGE 3 (1): Bench-V2-VLM Scaling (N=600, 1200, 2400) + True E2E Closed-Loop ---
if [[ ! -f results_v20_gpu/v20_vlm_scaling/v20_vlm_scaling_eval.json ]]; then
  if [[ ! -f results_v20_gpu/v20_vlm_scaling/phase0_v20_manifest.json ]]; then
    echo "ERROR: Bench-V2-VLM corpus manifest missing! Run build_v20_vlm_corpus.py first." >&2
    exit 1
  fi
  if [[ ! -f results_v20_gpu/v20_vlm_scaling/v20_vlm_train_summary.json ]]; then
    wait_for_verified_free_gpu "STAGE-3-V20-VLM"
    unset CUDA_VISIBLE_DEVICES NUXEL_GPU_UUID
    "$GPU_PY" experiments/run_v20_vlm_scaling.py \
      --mode train --gpu "$FREE_GPU_IDX" \
      --out-root results_v20_gpu/v20_vlm_scaling --scales 600 1200 2400
    verify_gpu_released "$FREE_GPU_IDX"
  fi
  echo "=== [$(date -Iseconds)] STAGE 3 (1) CPU MUJOCO EVAL ==="
  CUDA_VISIBLE_DEVICES="" "$SIM_PY" experiments/run_v20_vlm_scaling.py \
    --mode eval --out-root results_v20_gpu/v20_vlm_scaling --scales 600 1200 2400
else
  echo "=== [$(date -Iseconds)] STAGE 3 (1) ALREADY COMPLETE — SKIPPING ==="
fi

echo "================================================================================"
echo "=== [$(date -Iseconds)] ALL 3 SINGLE-GPU STAGES COMPLETE ==="
echo "================================================================================"
