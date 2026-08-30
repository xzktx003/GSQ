#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
CUDA_PHYSICAL_DEVICE="${CUDA_PHYSICAL_DEVICE:-4}"
RESULT_ROOT="${RESULT_ROOT:-${PROJECT_ROOT}/experiments/results/local_hard_scale_compensated_gain}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)_llama3_1_8b_hard_scale_compensated_gain_l28_31_gpu${CUDA_PHYSICAL_DEVICE}}"

export PROJECT_ROOT CUDA_PHYSICAL_DEVICE RESULT_ROOT RUN_ID
export HARD_SCALE_COMPENSATION=1
exec bash "${SCRIPT_DIR}/run_llama3_1_8b_text_constrained_gain_local.sh"
