#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
TEXT_TOKEN_CACHE="${TEXT_TOKEN_CACHE:-/data01/home/xuzk/.cache/gsq/fineweb_edu/llama3_8b_4736x4096.pt}"
RESULT_ROOT="${RESULT_ROOT:-${PROJECT_ROOT}/experiments/results/local_task_group_scale_textguard}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)_llama3_8b_task_group_scale_textguard_l28_31_gpu${CUDA_PHYSICAL_DEVICE:-0}}"

export PROJECT_ROOT TEXT_TOKEN_CACHE RESULT_ROOT RUN_ID
exec bash "${SCRIPT_DIR}/run_llama3_8b_task_group_scale_calibration_local.sh"
