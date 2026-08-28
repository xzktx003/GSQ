#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
BASE_LAUNCHER="${SCRIPT_DIR}/run_llama3_8b_task_local_assignment_textguard_local.sh"
RESULT_ROOT="${RESULT_ROOT:-${PROJECT_ROOT}/experiments/results/local_task_local_assignment_textguard}"
CUDA_PHYSICAL_DEVICE="${CUDA_PHYSICAL_DEVICE:-2}"
SOURCE_CHECKPOINT="${SOURCE_CHECKPOINT:-${RESULT_ROOT}/20260825_070000_llama3_8b_iterative_assignment_refresh_gpu2_stage3_offset384_gpu2/checkpoint.pt}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)_llama3_8b_backward_frontier_l24_27_official4096_128_512_gpu${CUDA_PHYSICAL_DEVICE}}"

for required_path in "${PROJECT_ROOT}" "${BASE_LAUNCHER}" "${SOURCE_CHECKPOINT}"; do
  if [[ ! -e "${required_path}" ]]; then
    echo "Required path does not exist: ${required_path}" >&2
    exit 2
  fi
done
if [[ -e "${RESULT_ROOT}/${RUN_ID}" ]]; then
  echo "Refusing to overwrite existing result directory: ${RESULT_ROOT}/${RUN_ID}" >&2
  exit 2
fi

# Structure-aware backward frontier: preserve the accepted assignment states in
# layers 28--31 and expose only the immediately preceding Transformer frontier.
# FineWeb uses the same 4096/128/512 row budget and 4096-token contexts as the
# official-scale source Vector-GSQ run. Task splits use 1024 examples per task
# without touching formal validation/test examples.
SOURCE_CHECKPOINT="${SOURCE_CHECKPOINT}" \
CALIBRATION_LAYERS="24 25 26 27" \
TASK_TRAIN_PER_TASK=512 \
TASK_VALIDATION_PER_TASK=256 \
TASK_AUDIT_PER_TASK=256 \
TASK_SPLIT_OFFSET=0 \
TEXT_TRAIN_START=0 \
TEXT_TRAIN_COUNT=4096 \
TEXT_VALIDATION_START=4096 \
TEXT_VALIDATION_COUNT=128 \
TEXT_AUDIT_START=4224 \
TEXT_AUDIT_COUNT=512 \
TEXT_SEQUENCE_LENGTH=4096 \
RUN_FORMAL_EVAL=1 \
CUDA_PHYSICAL_DEVICE="${CUDA_PHYSICAL_DEVICE}" \
MIN_FREE_MIB="${MIN_FREE_MIB:-70000}" \
MIN_AVAILABLE_RAM_GIB="${MIN_AVAILABLE_RAM_GIB:-350}" \
RESULT_ROOT="${RESULT_ROOT}" \
RUN_ID="${RUN_ID}" \
"${BASE_LAUNCHER}"
