#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TEXT_GUARD_PROFILE=balanced
RESULT_ROOT="${RESULT_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)/experiments/results/local_task_group_scale_textguard_balanced}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)_llama3_8b_task_group_scale_textguard_balanced_gpu${CUDA_PHYSICAL_DEVICE:-0}}"

export TEXT_GUARD_PROFILE RESULT_ROOT RUN_ID
exec bash "${SCRIPT_DIR}/run_llama3_8b_task_group_scale_textguard_local.sh"
