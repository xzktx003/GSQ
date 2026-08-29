#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
PYTHON="${PYTHON:-$(command -v python)}"
LLAMA_MODEL="${LLAMA_MODEL:-/data01/datasets/Meta-Llama-3.1-8B-Instruct/LLM-Research/Meta-Llama-3.1-8B-Instruct}"
REFERENCE_MODEL="${REFERENCE_MODEL:-/data01/datasets/Meta-Llama-3-8B/LLM-Research/Meta-Llama-3-8B}"
FINEWEB_CACHE="${FINEWEB_CACHE:-/data01/home/xuzk/.cache/gsq/fineweb_edu/llama3_8b_4736x4096.pt}"
PREFIX_TOKEN_CACHE="${PREFIX_TOKEN_CACHE:-/data01/home/xuzk/.cache/gsq/fineweb_edu/llama3_1_8b_fineweb4736_c4guard768_5504x4096.pt}"
TEXT_TOKEN_CACHE="${TEXT_TOKEN_CACHE:-/data01/home/xuzk/.cache/gsq/fineweb_edu/llama3_1_8b_fineweb4736_c4guard832_5568x4096.pt}"
SOURCE_RESULT_DIR="${SOURCE_RESULT_DIR:-${PROJECT_ROOT}/experiments/results/local_matched_task_group_scale/20260828_172310_llama3_1_8b_matched_task_group_scale_l28_31_gpu2}"
SOURCE_CHECKPOINT="${SOURCE_CHECKPOINT:-${SOURCE_RESULT_DIR}/checkpoint.pt}"
SOURCE_SUMMARY="${SOURCE_SUMMARY:-${SOURCE_RESULT_DIR}/calibration_summary.json}"
STAGE_LAUNCHER="${SCRIPT_DIR}/run_llama3_8b_task_local_assignment_textguard_local.sh"
PROPOSAL_GRADIENT_SHARDS=4
TRAIN_GROUP_SCALES=0
RUN_FORMAL_EVAL="${RUN_FORMAL_EVAL:-0}"
CUDA_PHYSICAL_DEVICE="${CUDA_PHYSICAL_DEVICE:-5}"
MIN_FREE_MIB="${MIN_FREE_MIB:-70000}"
MIN_AVAILABLE_RAM_GIB="${MIN_AVAILABLE_RAM_GIB:-350}"
RESULT_ROOT="${RESULT_ROOT:-${PROJECT_ROOT}/experiments/results/local_scale_consensus_assignment}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)_llama3_1_8b_scale_consensus_assignment_l28_31_gpu${CUDA_PHYSICAL_DEVICE}}"
RESULT_DIR="${RESULT_ROOT}/${RUN_ID}"
CHECKPOINT="${RESULT_DIR}/checkpoint.pt"
TASKS="arc_challenge,arc_easy,hellaswag,lambada_openai,piqa,winogrande"

if [[ ! "${RUN_FORMAL_EVAL}" =~ ^[01]$ ]]; then
  echo "RUN_FORMAL_EVAL must be 0 or 1" >&2
  exit 2
fi
if [[ -e "${RESULT_DIR}" ]]; then
  echo "Refusing to overwrite existing result directory: ${RESULT_DIR}" >&2
  exit 2
fi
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
    echo "Required consensus input does not exist: ${required_path}" >&2
    exit 2
  fi
done

jq -e '
  .completed == true and
  .audit_gate_passed == true and
  .checkpoint_contract.assignments_changed == false and
  .checkpoint_contract.codebooks_changed == false and
  .checkpoint_contract.group_scale_dtype == "float16" and
  .checkpoint_contract.logical_bitrate_changed == false and
  .delta.nonzero > 0
' "${SOURCE_SUMMARY}" >/dev/null

# Extend only the text audit.  The 31 task examples are reused solely because
# ARC-Challenge training documents are exhausted; V10 never exposed a changed
# candidate to them.  V11 does not describe this task audit as fresh.
if [[ ! -f "${TEXT_TOKEN_CACHE}" ]]; then
  "${PYTHON}" -m experiments.llama_qtip.build_matched_llama_assignment_cache \
    --reference-model "${REFERENCE_MODEL}" \
    --target-model "${LLAMA_MODEL}" \
    --fineweb-cache "${FINEWEB_CACHE}" \
    --expected-prefix-cache "${PREFIX_TOKEN_CACHE}" \
    --output "${TEXT_TOKEN_CACHE}" \
    --guard-sequences 832 \
    --sequence-length 4096 \
    --guard-seed 20260825
fi

# The generic stage always stops after calibration here.  Only a nonzero state
# that passes validation, audit, rate, and serialization contracts can trigger
# the optional full benchmark evaluation below.
LLAMA_MODEL="${LLAMA_MODEL}" \
TEXT_TOKEN_CACHE="${TEXT_TOKEN_CACHE}" \
SOURCE_CHECKPOINT="${SOURCE_CHECKPOINT}" \
OPTIMIZATION_OBJECTIVE=task_adapted \
PROPOSAL_GRADIENT_SHARDS=4 \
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
TEXT_AUDIT_START=5504 \
TEXT_AUDIT_COUNT=64 \
TEXT_SEQUENCE_LENGTH=4096 \
RUN_FORMAL_EVAL=0 \
CUDA_PHYSICAL_DEVICE="${CUDA_PHYSICAL_DEVICE}" \
MIN_FREE_MIB="${MIN_FREE_MIB}" \
MIN_AVAILABLE_RAM_GIB="${MIN_AVAILABLE_RAM_GIB}" \
RESULT_ROOT="${RESULT_ROOT}" \
RUN_ID="${RUN_ID}" \
"${STAGE_LAUNCHER}"

SUMMARY="${RESULT_DIR}/calibration_summary.json"
test -f "${CHECKPOINT}"
test -f "${SUMMARY}"
test "$(<"${RESULT_DIR}/pipeline.status")" = "calibration_completed_no_formal_eval"
jq -e '
  .completed == true and
  .arguments.proposal_gradient_shards == 4 and
  .method.proposal == "geometric_topk_then_strict_cross_view_gradient_consensus" and
  .checkpoint_contract.group_scales_changed == false and
  .checkpoint_contract.codebooks_changed == false and
  .checkpoint_contract.normalizers_changed == false and
  .checkpoint_contract.logical_bitrate_changed == false and
  .checkpoint_contract.untouched_states_exact == true and
  .checkpoint_contract.fixed_metadata_exact == true and
  .checkpoint_contract.reconstruction_max_abs == 0 and
  all(.data_contract.split_manifest[];
      .audit_offset == 1088 and (.indices.audit | length) == 31) and
  (.data_contract.text_guard.rows.audit | length) == 64 and
  .data_contract.text_guard.rows.audit[0] == 5504 and
  .data_contract.text_guard.rows.audit[-1] == 5567
' "${SUMMARY}" >/dev/null

if ! jq -e '
  .best_epoch > 0 and
  .audit_gate_passed == true and
  .checkpoint_contract.assignments_changed == true and
  .switch.rate > 0 and .switch.rate <= .arguments.max_switch_rate
' "${SUMMARY}" >/dev/null; then
  echo "calibration_noop" > "${RESULT_DIR}/pipeline.status"
  echo "Consensus proposal produced no accepted deployment change: ${RESULT_DIR}"
  exit 0
fi

if [[ "${RUN_FORMAL_EVAL}" == "0" ]]; then
  echo "candidate_accepted_no_formal_eval" > "${RESULT_DIR}/pipeline.status"
  echo "Consensus candidate passed the internal Gate: ${RESULT_DIR}"
  exit 0
fi

export CUDA_VISIBLE_DEVICES="${CUDA_PHYSICAL_DEVICE}"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
mkdir -p "${RESULT_DIR}/lm_eval"
cd "${PROJECT_ROOT}"

echo "ppl_started" > "${RESULT_DIR}/pipeline.status"
"${PYTHON}" -m experiments.nowag_d6.evaluate_vector_checkpoint \
  --model "${LLAMA_MODEL}" \
  --checkpoint "${CHECKPOINT}" \
  --trusted-checkpoint \
  --output "${RESULT_DIR}/ppl.json" \
  --device cuda:0 \
  --ppl-seqlen 2048 \
  --ppl-batch-size 1 \
  --ppl-split test \
  2>&1 | tee "${RESULT_DIR}/ppl.log"

echo "lm_eval_started" > "${RESULT_DIR}/pipeline.status"
"${PYTHON}" -m experiments.remote_runner.evaluate_logical_checkpoint_lm_eval \
  --model "${LLAMA_MODEL}" \
  --checkpoint "${CHECKPOINT}" \
  --trusted-checkpoint \
  --output-dir "${RESULT_DIR}/lm_eval" \
  --device cuda:0 \
  --batch-size 1 \
  --tasks "${TASKS}" \
  2>&1 | tee "${RESULT_DIR}/lm_eval.log"

echo "completed" > "${RESULT_DIR}/pipeline.status"
echo "Completed scale-conditioned consensus assignment experiment: ${RESULT_DIR}"
