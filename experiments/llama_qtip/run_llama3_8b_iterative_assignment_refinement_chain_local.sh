#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
STAGE_LAUNCHER="${SCRIPT_DIR}/run_llama3_8b_task_local_assignment_textguard_local.sh"
CUDA_PHYSICAL_DEVICE="${CUDA_PHYSICAL_DEVICE:-2}"
MIN_FREE_MIB="${MIN_FREE_MIB:-70000}"
MIN_AVAILABLE_RAM_GIB="${MIN_AVAILABLE_RAM_GIB:-250}"
RESULT_ROOT="${RESULT_ROOT:-${PROJECT_ROOT}/experiments/results/local_task_local_assignment_textguard}"
CHAIN_ID="${CHAIN_ID:-$(date +%Y%m%d_%H%M%S)_llama3_8b_iterative_assignment_refresh_gpu${CUDA_PHYSICAL_DEVICE}}"
INITIAL_SOURCE_CHECKPOINT="${INITIAL_SOURCE_CHECKPOINT:-${RESULT_ROOT}/20260825_045000_llama3_8b_task_local_assignment_iter2_disjoint_l28_31_gpu2/checkpoint.pt}"
CHAIN_STATUS="${PROJECT_ROOT}/experiments/results/${CHAIN_ID}_chain.status"

STAGE3_ID="${CHAIN_ID}_stage3_offset384_gpu${CUDA_PHYSICAL_DEVICE}"
STAGE4_ID="${CHAIN_ID}_stage4_offset576_gpu${CUDA_PHYSICAL_DEVICE}"
STAGE5_ID="${CHAIN_ID}_stage5_offset768_gpu${CUDA_PHYSICAL_DEVICE}"
STAGE3_CHECKPOINT="${RESULT_ROOT}/${STAGE3_ID}/checkpoint.pt"
STAGE4_CHECKPOINT="${RESULT_ROOT}/${STAGE4_ID}/checkpoint.pt"

for required_path in "${PROJECT_ROOT}" "${STAGE_LAUNCHER}" "${INITIAL_SOURCE_CHECKPOINT}"; do
  if [[ ! -e "${required_path}" ]]; then
    echo "Required path does not exist: ${required_path}" >&2
    exit 2
  fi
done
for stage_id in "${STAGE3_ID}" "${STAGE4_ID}" "${STAGE5_ID}"; do
  if [[ -e "${RESULT_ROOT}/${stage_id}" ]]; then
    echo "Refusing to overwrite existing stage directory: ${RESULT_ROOT}/${stage_id}" >&2
    exit 2
  fi
done

mkdir -p "$(dirname "${CHAIN_STATUS}")"
echo "stage3_started" > "${CHAIN_STATUS}"
trap 'echo "failed" > "${CHAIN_STATUS}"' ERR

SOURCE_CHECKPOINT="${INITIAL_SOURCE_CHECKPOINT}" \
TASK_SPLIT_OFFSET=384 \
TEXT_TRAIN_START=160 \
TEXT_VALIDATION_START=4352 \
TEXT_AUDIT_START=4416 \
RUN_FORMAL_EVAL=0 \
CUDA_PHYSICAL_DEVICE="${CUDA_PHYSICAL_DEVICE}" \
MIN_FREE_MIB="${MIN_FREE_MIB}" \
MIN_AVAILABLE_RAM_GIB="${MIN_AVAILABLE_RAM_GIB}" \
RESULT_ROOT="${RESULT_ROOT}" \
RUN_ID="${STAGE3_ID}" \
"${STAGE_LAUNCHER}"

test -f "${STAGE3_CHECKPOINT}"
echo "stage4_started" > "${CHAIN_STATUS}"
SOURCE_CHECKPOINT="${STAGE3_CHECKPOINT}" \
TASK_SPLIT_OFFSET=576 \
TEXT_TRAIN_START=240 \
TEXT_VALIDATION_START=4480 \
TEXT_AUDIT_START=4544 \
RUN_FORMAL_EVAL=0 \
CUDA_PHYSICAL_DEVICE="${CUDA_PHYSICAL_DEVICE}" \
MIN_FREE_MIB="${MIN_FREE_MIB}" \
MIN_AVAILABLE_RAM_GIB="${MIN_AVAILABLE_RAM_GIB}" \
RESULT_ROOT="${RESULT_ROOT}" \
RUN_ID="${STAGE4_ID}" \
"${STAGE_LAUNCHER}"

test -f "${STAGE4_CHECKPOINT}"
echo "stage5_started" > "${CHAIN_STATUS}"
SOURCE_CHECKPOINT="${STAGE4_CHECKPOINT}" \
TASK_SPLIT_OFFSET=768 \
TEXT_TRAIN_START=320 \
TEXT_VALIDATION_START=4608 \
TEXT_AUDIT_START=4672 \
RUN_FORMAL_EVAL=1 \
CUDA_PHYSICAL_DEVICE="${CUDA_PHYSICAL_DEVICE}" \
MIN_FREE_MIB="${MIN_FREE_MIB}" \
MIN_AVAILABLE_RAM_GIB="${MIN_AVAILABLE_RAM_GIB}" \
RESULT_ROOT="${RESULT_ROOT}" \
RUN_ID="${STAGE5_ID}" \
"${STAGE_LAUNCHER}"

trap - ERR
echo "completed" > "${CHAIN_STATUS}"
echo "Completed iterative assignment refinement chain: ${CHAIN_ID}"
