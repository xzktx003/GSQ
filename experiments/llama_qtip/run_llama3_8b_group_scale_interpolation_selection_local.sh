#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
PYTHON="${PYTHON:-$(command -v python)}"
LLAMA_MODEL="${LLAMA_MODEL:-/data01/datasets/Meta-Llama-3-8B/LLM-Research/Meta-Llama-3-8B}"
BASE_CHECKPOINT="${BASE_CHECKPOINT:-${PROJECT_ROOT}/experiments/results/local_staged_tuning/20260821_010925_llama3_8b_full_dense_teacher_staged_group160_seed0_gpu1/checkpoint.pt}"
TUNED_CHECKPOINT="${TUNED_CHECKPOINT:-${PROJECT_ROOT}/experiments/results/local_task_group_scale_textguard_balanced/20260821_133500_llama3_8b_task_group_scale_textguard_balanced_local_gpu0/checkpoint.pt}"
CUDA_PHYSICAL_DEVICE="${CUDA_PHYSICAL_DEVICE:-0}"
MIN_FREE_MIB="${MIN_FREE_MIB:-20000}"
RESULT_ROOT="${RESULT_ROOT:-${PROJECT_ROOT}/experiments/results/local_group_scale_interpolation_selection}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)_llama3_8b_group_scale_interpolation_selection_gpu${CUDA_PHYSICAL_DEVICE}}"
RESULT_DIR="${RESULT_ROOT}/${RUN_ID}"

if [[ ! "${CUDA_PHYSICAL_DEVICE}" =~ ^[0-9]+$ ]]; then
  echo "CUDA_PHYSICAL_DEVICE must be a non-negative integer" >&2
  exit 2
fi
if [[ ! "${MIN_FREE_MIB}" =~ ^[0-9]+$ ]]; then
  echo "MIN_FREE_MIB must be a non-negative integer" >&2
  exit 2
fi
for required_path in "${PROJECT_ROOT}" "${PYTHON}" "${LLAMA_MODEL}" "${BASE_CHECKPOINT}" "${TUNED_CHECKPOINT}"; do
  if [[ ! -e "${required_path}" ]]; then
    echo "Required path does not exist: ${required_path}" >&2
    exit 2
  fi
done

FREE_MIB="$(nvidia-smi -i "${CUDA_PHYSICAL_DEVICE}" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')"
if (( FREE_MIB < MIN_FREE_MIB )); then
  echo "GPU ${CUDA_PHYSICAL_DEVICE} has ${FREE_MIB} MiB free; require ${MIN_FREE_MIB} MiB" >&2
  exit 3
fi

export CUDA_VISIBLE_DEVICES="${CUDA_PHYSICAL_DEVICE}"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
mkdir -p "${RESULT_DIR}"
cd "${PROJECT_ROOT}"

INTERPOLATIONS=(
  "alpha025:0.25"
  "alpha050:0.50"
  "alpha075:0.75"
)
for item in "${INTERPOLATIONS[@]}"; do
  label="${item%%:*}"
  alpha="${item#*:}"
  candidate_dir="${RESULT_DIR}/${label}"
  mkdir -p "${candidate_dir}"
  "${PYTHON}" -m experiments.nowag_d6.interpolate_group_scale_checkpoints \
    --base "${BASE_CHECKPOINT}" \
    --tuned "${TUNED_CHECKPOINT}" \
    --alpha "${alpha}" \
    --trusted-checkpoints \
    --output "${candidate_dir}/checkpoint.pt" \
    2>&1 | tee "${candidate_dir}/compose.log"
done

EVALUATIONS=(
  "base:${BASE_CHECKPOINT}"
  "alpha025:${RESULT_DIR}/alpha025/checkpoint.pt"
  "alpha050:${RESULT_DIR}/alpha050/checkpoint.pt"
  "alpha075:${RESULT_DIR}/alpha075/checkpoint.pt"
  "tuned:${TUNED_CHECKPOINT}"
)
for item in "${EVALUATIONS[@]}"; do
  label="${item%%:*}"
  checkpoint="${item#*:}"
  candidate_dir="${RESULT_DIR}/${label}"
  mkdir -p "${candidate_dir}"
  "${PYTHON}" -m experiments.nowag_d6.evaluate_task_training_checkpoint \
    --model "${LLAMA_MODEL}" \
    --checkpoint "${checkpoint}" \
    --trusted-checkpoint \
    --output "${candidate_dir}/task_selection.json" \
    --device cuda:0 \
    --selection-per-task 64 \
    --selection-seed 991 \
    --max-length 256 \
    2>&1 | tee "${candidate_dir}/task_selection.log"

  "${PYTHON}" -m experiments.nowag_d6.evaluate_vector_checkpoint \
    --model "${LLAMA_MODEL}" \
    --checkpoint "${checkpoint}" \
    --trusted-checkpoint \
    --output "${candidate_dir}/wikitext_validation_ppl.json" \
    --device cuda:0 \
    --ppl-seqlen 2048 \
    --ppl-batch-size 1 \
    --ppl-split validation \
    2>&1 | tee "${candidate_dir}/wikitext_validation_ppl.log"
done

echo "Completed internal interpolation selection matrix: ${RESULT_DIR}"
