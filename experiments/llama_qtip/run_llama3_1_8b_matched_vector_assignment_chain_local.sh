#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
PYTHON="${PYTHON:-$(command -v python)}"
LLAMA_MODEL="${LLAMA_MODEL:-/data01/datasets/Meta-Llama-3.1-8B-Instruct/LLM-Research/Meta-Llama-3.1-8B-Instruct}"
TOKEN_CACHE="${TOKEN_CACHE:-/data01/home/xuzk/.cache/gsq/fineweb_edu/llama3_1_8b_fineweb4736_c4guard640_5376x4096.pt}"
VECTOR_LAUNCHER="${SCRIPT_DIR}/run_llama3_8b_staged_jointgroup160_official_gsq_full_local.sh"
ASSIGNMENT_LAUNCHER="${SCRIPT_DIR}/run_llama3_8b_task_local_assignment_textguard_local.sh"
CUDA_PHYSICAL_DEVICE="${CUDA_PHYSICAL_DEVICE:-2}"
MIN_FREE_MIB="${MIN_FREE_MIB:-70000}"
MIN_AVAILABLE_RAM_GIB="${MIN_AVAILABLE_RAM_GIB:-350}"
CHAIN_ID="${CHAIN_ID:-$(date +%Y%m%d_%H%M%S)_llama3_1_8b_matched_vector_assignment_gpu${CUDA_PHYSICAL_DEVICE}}"
VECTOR_RESULT_ROOT="${VECTOR_RESULT_ROOT:-${PROJECT_ROOT}/experiments/results/local_staged_tuning}"
ASSIGNMENT_RESULT_ROOT="${ASSIGNMENT_RESULT_ROOT:-${PROJECT_ROOT}/experiments/results/local_task_local_assignment_textguard}"
VECTOR_RUN_ID="${CHAIN_ID}_vector_official4096_128_512"
ASSIGNMENT_RUN_ID="${CHAIN_ID}_assignment_l28_31_official4096_128_512"
VECTOR_RESULT_DIR="${VECTOR_RESULT_ROOT}/${VECTOR_RUN_ID}"
ASSIGNMENT_RESULT_DIR="${ASSIGNMENT_RESULT_ROOT}/${ASSIGNMENT_RUN_ID}"
VECTOR_CHECKPOINT="${VECTOR_RESULT_DIR}/checkpoint.pt"
CHAIN_STATUS="${PROJECT_ROOT}/experiments/results/${CHAIN_ID}_chain.status"
DENSE_RESULT_DIR="${PROJECT_ROOT}/experiments/results/local_dense_reference/${CHAIN_ID}_fp16"
DENSE_RESULT_JSON=""
DENSE_TASKS="arc_challenge,arc_easy,hellaswag,piqa,winogrande"

if [[ ! "${CUDA_PHYSICAL_DEVICE}" =~ ^[0-9]+$ ]]; then
  echo "CUDA_PHYSICAL_DEVICE must be a non-negative integer" >&2
  exit 2
fi
for required_path in \
  "${PROJECT_ROOT}" \
  "${PYTHON}" \
  "${LLAMA_MODEL}" \
  "${TOKEN_CACHE}" \
  "${VECTOR_LAUNCHER}" \
  "${ASSIGNMENT_LAUNCHER}"; do
  if [[ ! -e "${required_path}" ]]; then
    echo "Required path does not exist: ${required_path}" >&2
    exit 2
  fi
done
for result_dir in "${VECTOR_RESULT_DIR}" "${ASSIGNMENT_RESULT_DIR}"; do
  if [[ -e "${result_dir}" ]]; then
    echo "Refusing to overwrite existing result directory: ${result_dir}" >&2
    exit 2
  fi
done

mkdir -p "$(dirname "${CHAIN_STATUS}")"
FREE_MIB="$(nvidia-smi -i "${CUDA_PHYSICAL_DEVICE}" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')"
if (( FREE_MIB < MIN_FREE_MIB )); then
  echo "GPU ${CUDA_PHYSICAL_DEVICE} has ${FREE_MIB} MiB free; require ${MIN_FREE_MIB} MiB" >&2
  exit 3
fi
export CUDA_VISIBLE_DEVICES="${CUDA_PHYSICAL_DEVICE}"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1

mkdir -p "${DENSE_RESULT_DIR}"
trap 'echo "failed" > "${CHAIN_STATUS}"' ERR

resolve_dense_result_json() {
  local dense_results=()
  mapfile -t dense_results < <(
    find "${DENSE_RESULT_DIR}" -type f -name 'results_*.json' -print | sort
  )
  if (( ${#dense_results[@]} == 0 )); then
    return 1
  fi
  if (( ${#dense_results[@]} != 1 )); then
    echo "Expected exactly one dense result JSON, found ${#dense_results[@]}" >&2
    return 2
  fi
  DENSE_RESULT_JSON="${dense_results[0]}"
  jq -e ".results" "${DENSE_RESULT_JSON}" >/dev/null
}

# Reproduce the public FP16 anchor with the same local lm-eval installation.
# If this five-task anchor differs by more than 0.5 percentage points from the
# reported 73.71, the public 68.55 result is not a valid direct comparison gate.
if resolve_dense_result_json; then
  echo "dense_reference_reused" > "${CHAIN_STATUS}"
else
  dense_resolve_status=$?
  if (( dense_resolve_status != 1 )); then
    exit "${dense_resolve_status}"
  fi
  echo "dense_reference_started" > "${CHAIN_STATUS}"
  "${PYTHON}" -m lm_eval \
    --model hf \
    --model_args "pretrained=${LLAMA_MODEL},dtype=bfloat16,trust_remote_code=True" \
    --tasks "${DENSE_TASKS}" \
    --device cuda:0 \
    --batch_size 1 \
    --output_path "${DENSE_RESULT_DIR}" \
    --trust_remote_code
  if ! resolve_dense_result_json; then
    echo "lm_eval completed without one unambiguous results JSON" >&2
    exit 2
  fi
fi

DENSE_MACRO="$(jq -r '[
  .results.arc_challenge["acc_norm,none"],
  .results.arc_easy["acc_norm,none"],
  .results.hellaswag["acc_norm,none"],
  .results.piqa["acc_norm,none"],
  .results.winogrande["acc,none"]
] | add / length' "${DENSE_RESULT_JSON}")"
if ! jq -n -e --argjson observed "${DENSE_MACRO}" \
  '$observed >= 0.7321 and $observed <= 0.7421' >/dev/null; then
  trap - ERR
  echo "dense_reference_protocol_mismatch" > "${CHAIN_STATUS}"
  echo "Dense five-task macro ${DENSE_MACRO} does not match public FP16 0.7371 within 0.005" >&2
  exit 4
fi

echo "vector_quantization_started" > "${CHAIN_STATUS}"

# Matched source quantization: same Llama-3.1-8B-Instruct model, official-scale
# 4096 train / 128 validation / 512 GPTQ rows, full 4096-token contexts, and
# exactly one locally visible GPU. Streaming dense targets prevents the known
# host-RAM peak without changing the teacher objective.
LLAMA_MODEL="${LLAMA_MODEL}" \
TOKEN_CACHE="${TOKEN_CACHE}" \
CUDA_PHYSICAL_DEVICE="${CUDA_PHYSICAL_DEVICE}" \
MIN_FREE_MIB="${MIN_FREE_MIB}" \
MIN_AVAILABLE_RAM_GIB="${MIN_AVAILABLE_RAM_GIB}" \
STREAM_DENSE_TARGETS=1 \
RESULT_ROOT="${VECTOR_RESULT_ROOT}" \
RUN_ID="${VECTOR_RUN_ID}" \
"${VECTOR_LAUNCHER}"

test -f "${VECTOR_CHECKPOINT}"
jq -e '.completed == true and (.layers | length) == 32' \
  "${VECTOR_RESULT_DIR}/quantization.json" >/dev/null
echo "assignment_calibration_started" > "${CHAIN_STATUS}"

# Structure-aware assignment refinement starts from the matched Vector-GSQ
# checkpoint. It uses the full official-scale 4096-row text training budget;
# held-out local C4 rows 4736--5375 are independent of source GSQ
# FineWeb train/validation/GPTQ.
LLAMA_MODEL="${LLAMA_MODEL}" \
TEXT_TOKEN_CACHE="${TOKEN_CACHE}" \
SOURCE_CHECKPOINT="${VECTOR_CHECKPOINT}" \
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
MIN_FREE_MIB="${MIN_FREE_MIB}" \
MIN_AVAILABLE_RAM_GIB="${MIN_AVAILABLE_RAM_GIB}" \
RESULT_ROOT="${ASSIGNMENT_RESULT_ROOT}" \
RUN_ID="${ASSIGNMENT_RUN_ID}" \
"${ASSIGNMENT_LAUNCHER}"

test -f "${ASSIGNMENT_RESULT_DIR}/checkpoint.pt"
jq -e '.completed == true' "${ASSIGNMENT_RESULT_DIR}/calibration_summary.json" >/dev/null
test "$(<"${ASSIGNMENT_RESULT_DIR}/pipeline.status")" = "completed"

trap - ERR
echo "completed" > "${CHAIN_STATUS}"
echo "Completed matched Llama-3.1 Vector-GSQ plus assignment chain: ${CHAIN_ID}"
