#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
PYTHON="${PYTHON:-$(command -v python)}"
LLAMA_MODEL="${LLAMA_MODEL:-/data01/datasets/Meta-Llama-3.1-8B-Instruct/LLM-Research/Meta-Llama-3.1-8B-Instruct}"
REFERENCE_MODEL="${REFERENCE_MODEL:-/data01/datasets/Meta-Llama-3-8B/LLM-Research/Meta-Llama-3-8B}"
FINEWEB_CACHE="${FINEWEB_CACHE:-/data01/home/xuzk/.cache/gsq/fineweb_edu/llama3_8b_4736x4096.pt}"
PREFIX_TOKEN_CACHE="${PREFIX_TOKEN_CACHE:-/data01/home/xuzk/.cache/gsq/fineweb_edu/llama3_1_8b_fineweb4736_c4guard704_5440x4096.pt}"
TEXT_TOKEN_CACHE="${TEXT_TOKEN_CACHE:-/data01/home/xuzk/.cache/gsq/fineweb_edu/llama3_1_8b_fineweb4736_c4guard768_5504x4096.pt}"
SOURCE_RESULT_DIR="${SOURCE_RESULT_DIR:-${PROJECT_ROOT}/experiments/results/local_matched_task_group_scale/20260828_172310_llama3_1_8b_matched_task_group_scale_l28_31_gpu2}"
SOURCE_CHECKPOINT="${SOURCE_CHECKPOINT:-${SOURCE_RESULT_DIR}/checkpoint.pt}"
SOURCE_SUMMARY="${SOURCE_SUMMARY:-${SOURCE_RESULT_DIR}/calibration_summary.json}"
STAGE_LAUNCHER="${SCRIPT_DIR}/run_llama3_8b_task_local_assignment_textguard_local.sh"
CUDA_PHYSICAL_DEVICE="${CUDA_PHYSICAL_DEVICE:-2}"
MIN_FREE_MIB="${MIN_FREE_MIB:-70000}"
MIN_AVAILABLE_RAM_GIB="${MIN_AVAILABLE_RAM_GIB:-350}"
RESULT_ROOT="${RESULT_ROOT:-${PROJECT_ROOT}/experiments/results/local_scale_hard_assignment_repair}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)_llama3_1_8b_scale_hard_assignment_repair_l28_31_gpu${CUDA_PHYSICAL_DEVICE}}"
RESULT_DIR="${RESULT_ROOT}/${RUN_ID}"

for required_path in \
  "${PROJECT_ROOT}" \
  "${PYTHON}" \
  "${LLAMA_MODEL}" \
  "${REFERENCE_MODEL}" \
  "${FINEWEB_CACHE}" \
  "${PREFIX_TOKEN_CACHE}" \
  "${SOURCE_CHECKPOINT}" \
  "${SOURCE_SUMMARY}" \
  "${STAGE_LAUNCHER}"; do
  if [[ ! -e "${required_path}" ]]; then
    echo "Required hard-handoff input does not exist: ${required_path}" >&2
    exit 2
  fi
done
if [[ -e "${RESULT_DIR}" ]]; then
  echo "Refusing to overwrite existing result directory: ${RESULT_DIR}" >&2
  exit 2
fi

# The handoff source must be the independently trained, audited FP16 scale
# checkpoint.  Its assignments/codebooks remain those of the common anchor.
jq -e '
  .completed == true and
  .audit_gate_passed == true and
  .checkpoint_contract.assignments_changed == false and
  .checkpoint_contract.codebooks_changed == false and
  .checkpoint_contract.group_scale_dtype == "float16" and
  .checkpoint_contract.logical_bitrate_changed == false and
  .delta.nonzero > 0
' "${SOURCE_SUMMARY}" >/dev/null

# Extend the already observed 5440-row cache deterministically.  The builder
# refuses the output unless all prior rows remain bit-exact; only rows
# 5440--5503 are new to this method iteration.
if [[ ! -f "${TEXT_TOKEN_CACHE}" ]]; then
  "${PYTHON}" -m experiments.llama_qtip.build_matched_llama_assignment_cache \
    --reference-model "${REFERENCE_MODEL}" \
    --target-model "${LLAMA_MODEL}" \
    --fineweb-cache "${FINEWEB_CACHE}" \
    --expected-prefix-cache "${PREFIX_TOKEN_CACHE}" \
    --output "${TEXT_TOKEN_CACHE}" \
    --guard-sequences 768 \
    --sequence-length 4096 \
    --guard-seed 20260825
fi

# Scale is now a real deployment state, not a jointly trained soft variable.
# Recompute task-functional alternatives from this state and optimize only the
# assignment switches.  The 31-example task audit is the largest equal-sized,
# non-overlapping remainder because ARC-Challenge has 1119 training documents:
# train/validation [0,768), prior audits [768,1088), new audit [1088,1119).
LLAMA_MODEL="${LLAMA_MODEL}" \
TEXT_TOKEN_CACHE="${TEXT_TOKEN_CACHE}" \
SOURCE_CHECKPOINT="${SOURCE_CHECKPOINT}" \
OPTIMIZATION_OBJECTIVE=task_adapted \
TRAIN_GROUP_SCALES=0 \
CALIBRATION_LAYERS="28 29 30 31" \
TASK_TRAIN_PER_TASK=512 \
TASK_VALIDATION_PER_TASK=256 \
TASK_AUDIT_PER_TASK=31 \
TASK_SPLIT_OFFSET=0 \
TASK_AUDIT_OFFSET=1088 \
TEXT_TRAIN_START=0 \
TEXT_TRAIN_COUNT=4096 \
TEXT_VALIDATION_START=4736 \
TEXT_VALIDATION_COUNT=128 \
TEXT_AUDIT_START=5440 \
TEXT_AUDIT_COUNT=64 \
TEXT_SEQUENCE_LENGTH=4096 \
RUN_FORMAL_EVAL=1 \
CUDA_PHYSICAL_DEVICE="${CUDA_PHYSICAL_DEVICE}" \
MIN_FREE_MIB="${MIN_FREE_MIB}" \
MIN_AVAILABLE_RAM_GIB="${MIN_AVAILABLE_RAM_GIB}" \
RESULT_ROOT="${RESULT_ROOT}" \
RUN_ID="${RUN_ID}" \
"${STAGE_LAUNCHER}"

SUMMARY="${RESULT_DIR}/calibration_summary.json"
test -f "${RESULT_DIR}/checkpoint.pt"
test -f "${SUMMARY}"
test "$(<"${RESULT_DIR}/pipeline.status")" = "completed"
jq -e '
  .completed == true and
  .checkpoint_contract.codebooks_changed == false and
  .checkpoint_contract.normalizers_changed == false and
  .checkpoint_contract.group_scales_changed == false and
  .checkpoint_contract.logical_bitrate_changed == false and
  .checkpoint_contract.untouched_states_exact == true and
  .checkpoint_contract.fixed_metadata_exact == true and
  .checkpoint_contract.reconstruction_max_abs == 0 and
  all(.data_contract.split_manifest[];
      .audit_offset == 1088 and (.indices.audit | length) == 31) and
  (.data_contract.text_guard.rows.audit | length) == 64 and
  .data_contract.text_guard.rows.audit[0] == 5440 and
  .data_contract.text_guard.rows.audit[-1] == 5503
' "${SUMMARY}" >/dev/null

echo "Completed scale-hard assignment repair: ${RESULT_DIR}"
