#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
LLAMA_MODEL="${LLAMA_MODEL:-/data01/datasets/Meta-Llama-3.1-8B-Instruct/LLM-Research/Meta-Llama-3.1-8B-Instruct}"
SOURCE_RUN="20260825_110807_llama3_1_8b_matched_vector_assignment_gpu2_vector_official4096_128_512"
SOURCE_CHECKPOINT="${SOURCE_CHECKPOINT:-${PROJECT_ROOT}/experiments/results/local_staged_tuning/${SOURCE_RUN}/checkpoint.pt}"
TEXT_TOKEN_CACHE="${TEXT_TOKEN_CACHE:-/data01/home/xuzk/.cache/gsq/fineweb_edu/llama3_1_8b_fineweb4736_c4guard640_5376x4096.pt}"
CUDA_PHYSICAL_DEVICE="${CUDA_PHYSICAL_DEVICE:-2}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)_llama3_1_8b_text_teacher_only_assignment_l28_31_gpu${CUDA_PHYSICAL_DEVICE}}"

# This is a method/fairness ablation, not a hyperparameter scan. It reuses the
# exact matched Vector-GSQ anchor and the original compute budget, while task
# examples are excluded from proposal gradients, optimization, projection
# selection, and the independent audit gate.
LLAMA_MODEL="${LLAMA_MODEL}" \
SOURCE_CHECKPOINT="${SOURCE_CHECKPOINT}" \
TEXT_TOKEN_CACHE="${TEXT_TOKEN_CACHE}" \
OPTIMIZATION_OBJECTIVE="text_teacher_only" \
CALIBRATION_LAYERS="28 29 30 31" \
TASK_TRAIN_PER_TASK=512 \
TASK_VALIDATION_PER_TASK=256 \
TASK_AUDIT_PER_TASK=256 \
TASK_SPLIT_OFFSET=0 \
TEXT_TRAIN_START=0 \
TEXT_TRAIN_COUNT=4096 \
TEXT_VALIDATION_START=4736 \
TEXT_VALIDATION_COUNT=128 \
TEXT_AUDIT_START=4864 \
TEXT_AUDIT_COUNT=512 \
TEXT_SEQUENCE_LENGTH=4096 \
RUN_FORMAL_EVAL=1 \
CUDA_PHYSICAL_DEVICE="${CUDA_PHYSICAL_DEVICE}" \
MIN_FREE_MIB="${MIN_FREE_MIB:-70000}" \
MIN_AVAILABLE_RAM_GIB="${MIN_AVAILABLE_RAM_GIB:-350}" \
RESULT_ROOT="${RESULT_ROOT:-${PROJECT_ROOT}/experiments/results/local_text_teacher_only_assignment}" \
RUN_ID="${RUN_ID}" \
"${SCRIPT_DIR}/run_llama3_8b_task_local_assignment_textguard_local.sh"
