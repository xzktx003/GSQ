#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
PYTHON="${PYTHON:-$(command -v python)}"
LLAMA_MODEL="${LLAMA_MODEL:-/data01/datasets/Meta-Llama-3.1-8B-Instruct/LLM-Research/Meta-Llama-3.1-8B-Instruct}"
REFERENCE_MODEL="${REFERENCE_MODEL:-/data01/datasets/Meta-Llama-3-8B/LLM-Research/Meta-Llama-3-8B}"
FINEWEB_CACHE="${FINEWEB_CACHE:-/data01/home/xuzk/.cache/gsq/fineweb_edu/llama3_8b_4736x4096.pt}"
PREFIX_TOKEN_CACHE="${PREFIX_TOKEN_CACHE:-/data01/home/xuzk/.cache/gsq/fineweb_edu/llama3_1_8b_fineweb4736_c4guard832_5568x4096.pt}"
TEXT_TOKEN_CACHE="${TEXT_TOKEN_CACHE:-/data01/home/xuzk/.cache/gsq/fineweb_edu/llama3_1_8b_fineweb4736_c4guard896_5632x4096.pt}"
SOURCE_RESULT_DIR="${SOURCE_RESULT_DIR:-${PROJECT_ROOT}/experiments/results/local_matched_task_group_scale/20260828_172310_llama3_1_8b_matched_task_group_scale_l28_31_gpu2}"
SOURCE_CHECKPOINT="${SOURCE_CHECKPOINT:-${SOURCE_RESULT_DIR}/checkpoint.pt}"
SOURCE_SUMMARY="${SOURCE_SUMMARY:-${SOURCE_RESULT_DIR}/calibration_summary.json}"
CUDA_PHYSICAL_DEVICE="${CUDA_PHYSICAL_DEVICE:-5}"
MIN_FREE_MIB="${MIN_FREE_MIB:-50000}"
MIN_AVAILABLE_RAM_GIB="${MIN_AVAILABLE_RAM_GIB:-500}"
RUN_FORMAL_EVAL="${RUN_FORMAL_EVAL:-1}"
HARD_SCALE_COMPENSATION="${HARD_SCALE_COMPENSATION:-0}"
RESULT_ROOT="${RESULT_ROOT:-${PROJECT_ROOT}/experiments/results/local_text_constrained_gain}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)_llama3_1_8b_text_constrained_gain_l28_31_gpu${CUDA_PHYSICAL_DEVICE}}"
RESULT_DIR="${RESULT_ROOT}/${RUN_ID}"
SUMMARY="${RESULT_DIR}/text_constrained_summary.json"
CHECKPOINT="${RESULT_DIR}/checkpoint.pt"
TASKS="arc_challenge,arc_easy,hellaswag,lambada_openai,piqa,winogrande"

for integer_value in "${CUDA_PHYSICAL_DEVICE}" "${MIN_FREE_MIB}" "${MIN_AVAILABLE_RAM_GIB}"; do
  if [[ ! "${integer_value}" =~ ^[0-9]+$ ]]; then
    echo "GPU and resource gates must be non-negative integers" >&2
    exit 2
  fi
done
if [[ ! "${RUN_FORMAL_EVAL}" =~ ^[01]$ ]] || [[ ! "${HARD_SCALE_COMPENSATION}" =~ ^[01]$ ]]; then
  echo "RUN_FORMAL_EVAL and HARD_SCALE_COMPENSATION must be 0 or 1" >&2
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
  "${SOURCE_CHECKPOINT}" \
  "${SOURCE_SUMMARY}"; do
  if [[ ! -e "${required_path}" ]]; then
    echo "Required text-constrained input does not exist: ${required_path}" >&2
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

if [[ ! -f "${TEXT_TOKEN_CACHE}" ]]; then
  for cache_build_input in \
    "${REFERENCE_MODEL}" \
    "${FINEWEB_CACHE}" \
    "${PREFIX_TOKEN_CACHE}"; do
    if [[ ! -e "${cache_build_input}" ]]; then
      echo "Required token-cache build input does not exist: ${cache_build_input}" >&2
      exit 2
    fi
  done
  "${PYTHON}" -m experiments.llama_qtip.build_matched_llama_assignment_cache \
    --reference-model "${REFERENCE_MODEL}" \
    --target-model "${LLAMA_MODEL}" \
    --fineweb-cache "${FINEWEB_CACHE}" \
    --expected-prefix-cache "${PREFIX_TOKEN_CACHE}" \
    --output "${TEXT_TOKEN_CACHE}" \
    --guard-sequences 896 \
    --sequence-length 4096 \
    --guard-seed 20260825
fi

FREE_MIB="$(nvidia-smi -i "${CUDA_PHYSICAL_DEVICE}" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')"
if (( FREE_MIB < MIN_FREE_MIB )); then
  echo "GPU ${CUDA_PHYSICAL_DEVICE} has ${FREE_MIB} MiB free; require ${MIN_FREE_MIB} MiB" >&2
  exit 3
fi
AVAILABLE_KIB="$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)"
REQUIRED_KIB="$((MIN_AVAILABLE_RAM_GIB * 1024 * 1024))"
if (( AVAILABLE_KIB < REQUIRED_KIB )); then
  echo "Host has $((AVAILABLE_KIB / 1024 / 1024)) GiB available; require ${MIN_AVAILABLE_RAM_GIB} GiB" >&2
  exit 3
fi

export CUDA_VISIBLE_DEVICES="${CUDA_PHYSICAL_DEVICE}"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
mapfile -t TEXT_TRAIN_ROWS < <(seq 0 4095)
mapfile -t TEXT_VALIDATION_ROWS < <(seq 4736 4863)
mapfile -t TEXT_AUDIT_ROWS < <(seq 5568 5631)
mkdir -p "${RESULT_DIR}/lm_eval"
cd "${PROJECT_ROOT}"

COMPENSATION_ARGS=()
if [[ "${HARD_SCALE_COMPENSATION}" == "1" ]]; then
  COMPENSATION_ARGS+=(--hard-scale-compensation)
  STARTED_STATUS="hard_scale_compensated_gain_started"
  REJECTED_STATUS="hard_scale_compensated_gain_rejected"
  ACCEPTED_STATUS="hard_scale_compensated_gain_accepted_no_formal_eval"
  METHOD_LABEL="Hard-scale-compensated"
else
  STARTED_STATUS="text_constrained_gain_started"
  REJECTED_STATUS="text_constrained_gain_rejected"
  ACCEPTED_STATUS="text_constrained_gain_accepted_no_formal_eval"
  METHOD_LABEL="Text-constrained"
fi

echo "${STARTED_STATUS}" > "${RESULT_DIR}/pipeline.status"
"${PYTHON}" -m experiments.nowag_d6.probe_text_constrained_assignment_gain \
  --model "${LLAMA_MODEL}" \
  --checkpoint "${SOURCE_CHECKPOINT}" \
  --trusted-checkpoint \
  --output-summary "${SUMMARY}" \
  --output-checkpoint "${CHECKPOINT}" \
  --device cuda:0 \
  --layers 28 29 30 31 \
  --tasks arc_challenge arc_easy hellaswag piqa winogrande \
  --train-per-task 512 \
  --validation-per-task 256 \
  --audit-per-task 31 \
  --task-split-offset 0 \
  --task-audit-offset 1088 \
  --max-length 256 \
  --teacher-kl-weight 0.25 \
  --teacher-temperature 1.0 \
  --proposal-gradient-shards 4 \
  --local-candidates 8 \
  --candidate-chunk 65536 \
  --bundle-size 128 \
  --conditional-tolerance 0.0000001 \
  --cache-start-layer 28 \
  --cache-batch-size 4 \
  --cache-parity-examples 32 \
  --cache-parity-tolerance 0.02 \
  --text-token-cache "${TEXT_TOKEN_CACHE}" \
  --text-train-rows "${TEXT_TRAIN_ROWS[@]}" \
  --text-validation-rows "${TEXT_VALIDATION_ROWS[@]}" \
  --text-audit-rows "${TEXT_AUDIT_ROWS[@]}" \
  --text-sequence-length 4096 \
  --text-teacher-topk 32 \
  --text-guard-weight 0.25 \
  --text-train-max-relative-regression 0.0 \
  "${COMPENSATION_ARGS[@]}" \
  --text-cache-start-layer 28 \
  --text-cache-batch-size 1 \
  --text-cache-parity-examples 8 \
  --text-cache-parity-tolerance 0.001 \
  --text-lm-head-vocab-chunk 8192 \
  --text-cache-max-gib 160 \
  --text-max-relative-regression 0.005 \
  --selection-min-relative-loss-improvement 0.005 \
  --selection-max-macro-regression 0.01 \
  --selection-max-per-task-loss-regression 0.005 \
  --seed 0 \
  2>&1 | tee "${RESULT_DIR}/text_constrained.log"

jq -e '
  .completed == true and
  .arguments.bundle_size == 128 and
  .arguments.proposal_gradient_shards == 4 and
  .arguments.text_train_max_relative_regression == 0 and
  .task_cache_contract.examples == 2560 and
  .task_cache_contract.parity.passed == true and
  .text_cache_contract.start_layer == 28 and
  .text_cache_contract.examples == 4096 and
  .text_cache_contract.tokens == 16777216 and
  .text_cache_contract.hidden_bytes == 137438953472 and
  .text_cache_contract.parity.passed == true and
  .method.text_train_sequences == 4096 and
  .method.text_train_sequence_length == 4096 and
  .method.trained_parameters == 0 and
  .method.logical_bitrate_changed == false and
  (.layer_steps | length) == 4 and
  ([.layer_steps[].candidates | length] == [7, 7, 7, 7]) and
  .data_contract.formal_test_data_used == false and
  .formal_test_data_used == false
' "${SUMMARY}" >/dev/null

if ! jq -e '.audit_gate_passed == true and .checkpoint_written == true' "${SUMMARY}" >/dev/null; then
  test ! -e "${CHECKPOINT}"
  echo "${REJECTED_STATUS}" > "${RESULT_DIR}/pipeline.status"
  echo "${METHOD_LABEL} hard search produced no deployable endpoint: ${RESULT_DIR}"
  exit 0
fi

test -f "${CHECKPOINT}"
if [[ "${HARD_SCALE_COMPENSATION}" == "1" ]]; then
  jq -e '
    .arguments.hard_scale_compensation == true and
    .checkpoint_contract.assignments_changed == true and
    .checkpoint_contract.assignment_dtype == "int32" and
    .checkpoint_contract.group_scales_changed == true and
    .checkpoint_contract.group_scale_dtype == "float16" and
    .checkpoint_contract.codebooks_changed == false and
    .checkpoint_contract.normalizers_changed == false and
    .checkpoint_contract.fixed_metadata_exact == true and
    .checkpoint_contract.untouched_states_exact == true and
    .checkpoint_contract.fresh_reconstruction_exact == true and
    .checkpoint_contract.fresh_reconstruction_max_abs == 0 and
    .checkpoint_contract.logical_bitrate_changed == false
  ' "${SUMMARY}" >/dev/null
fi
if [[ "${RUN_FORMAL_EVAL}" == "0" ]]; then
  echo "${ACCEPTED_STATUS}" > "${RESULT_DIR}/pipeline.status"
  echo "${METHOD_LABEL} endpoint passed internal gates: ${RESULT_DIR}"
  exit 0
fi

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
echo "Completed text-constrained assignment endpoint: ${RESULT_DIR}"
