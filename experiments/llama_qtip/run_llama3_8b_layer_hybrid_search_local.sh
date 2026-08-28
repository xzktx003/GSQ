#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
PYTHON="${PYTHON:-$(command -v python)}"
LLAMA_MODEL="${LLAMA_MODEL:-/data01/datasets/Meta-Llama-3-8B/LLM-Research/Meta-Llama-3-8B}"
NEW_CHECKPOINT="${NEW_CHECKPOINT:-${PROJECT_ROOT}/experiments/results/local_staged_tuning/20260821_010925_llama3_8b_full_dense_teacher_staged_group160_seed0_gpu1/checkpoint.pt}"
OLD_CHECKPOINT="${OLD_CHECKPOINT:-${PROJECT_ROOT}/experiments/results/remote_10_30_0_14/20260820_llama_vector_gsq_formal/20260820_011436_llama3_8b_d6_gptqtop128_gsqk8_s400_full32_gpu0_c7/checkpoint.pt}"
CUDA_PHYSICAL_DEVICE="${CUDA_PHYSICAL_DEVICE:-0}"
MIN_FREE_MIB="${MIN_FREE_MIB:-20000}"
RESULT_ROOT="${RESULT_ROOT:-${PROJECT_ROOT}/experiments/results/local_layer_hybrid_search}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)_llama3_8b_group160_layer_hybrid_search_local_gpu${CUDA_PHYSICAL_DEVICE}}"

if [[ ! "${CUDA_PHYSICAL_DEVICE}" =~ ^[0-9]+$ ]]; then
  echo "CUDA_PHYSICAL_DEVICE must be a non-negative integer" >&2
  exit 2
fi
if [[ ! "${MIN_FREE_MIB}" =~ ^[0-9]+$ ]]; then
  echo "MIN_FREE_MIB must be a non-negative integer" >&2
  exit 2
fi

FREE_MIB="$(nvidia-smi -i "${CUDA_PHYSICAL_DEVICE}" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')"
if (( FREE_MIB < MIN_FREE_MIB )); then
  echo "GPU ${CUDA_PHYSICAL_DEVICE} has ${FREE_MIB} MiB free; require ${MIN_FREE_MIB} MiB" >&2
  exit 3
fi

export PROJECT_ROOT PYTHON LLAMA_MODEL NEW_CHECKPOINT OLD_CHECKPOINT
export CUDA_PHYSICAL_DEVICE RESULT_ROOT RUN_ID

exec bash "${SCRIPT_DIR}/run_llama3_8b_layer_hybrid_search_remote14.sh"
