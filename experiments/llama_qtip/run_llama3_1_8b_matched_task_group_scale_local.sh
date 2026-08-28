#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
SOURCE_RUN="20260825_110807_llama3_1_8b_matched_vector_assignment_gpu2_vector_official4096_128_512"

LLAMA_MODEL="${LLAMA_MODEL:-/data01/datasets/Meta-Llama-3.1-8B-Instruct/LLM-Research/Meta-Llama-3.1-8B-Instruct}" \
SOURCE_CHECKPOINT="${SOURCE_CHECKPOINT:-${PROJECT_ROOT}/experiments/results/local_staged_tuning/${SOURCE_RUN}/checkpoint.pt}" \
TEXT_TOKEN_CACHE="${TEXT_TOKEN_CACHE:-/data01/home/xuzk/.cache/gsq/fineweb_edu/llama3_1_8b_fineweb4736_c4guard640_5376x4096.pt}" \
TEXT_GUARD_PROFILE=matched \
CALIBRATION_LAYERS="28 29 30 31" \
TASK_SPLIT_OFFSET=0 \
RUN_FORMAL_EVAL=1 \
CUDA_PHYSICAL_DEVICE="${CUDA_PHYSICAL_DEVICE:-2}" \
MIN_FREE_MIB="${MIN_FREE_MIB:-70000}" \
RESULT_ROOT="${RESULT_ROOT:-${PROJECT_ROOT}/experiments/results/local_matched_task_group_scale}" \
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)_llama3_1_8b_matched_task_group_scale_l28_31_gpu${CUDA_PHYSICAL_DEVICE:-2}}" \
exec bash "${SCRIPT_DIR}/run_llama3_8b_task_group_scale_calibration_local.sh"
