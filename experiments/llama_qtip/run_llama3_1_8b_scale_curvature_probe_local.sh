#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
PYTHON="${PYTHON:-$(command -v python)}"
LLAMA_MODEL="${LLAMA_MODEL:-/data01/datasets/Meta-Llama-3.1-8B-Instruct/LLM-Research/Meta-Llama-3.1-8B-Instruct}"
SOURCE_RESULT_DIR="${SOURCE_RESULT_DIR:-${PROJECT_ROOT}/experiments/results/local_matched_task_group_scale/20260828_172310_llama3_1_8b_matched_task_group_scale_l28_31_gpu2}"
SOURCE_CHECKPOINT="${SOURCE_CHECKPOINT:-${SOURCE_RESULT_DIR}/checkpoint.pt}"
SOURCE_SUMMARY="${SOURCE_SUMMARY:-${SOURCE_RESULT_DIR}/calibration_summary.json}"
TEXT_TOKEN_CACHE="${TEXT_TOKEN_CACHE:-/data01/home/xuzk/.cache/gsq/fineweb_edu/llama3_1_8b_fineweb4736_c4guard832_5568x4096.pt}"
CUDA_PHYSICAL_DEVICE="${CUDA_PHYSICAL_DEVICE:-5}"
MIN_FREE_MIB="${MIN_FREE_MIB:-70000}"
MIN_AVAILABLE_RAM_GIB="${MIN_AVAILABLE_RAM_GIB:-350}"
RUN_FORMAL_EVAL="${RUN_FORMAL_EVAL:-1}"
RESULT_ROOT="${RESULT_ROOT:-${PROJECT_ROOT}/experiments/results/local_scale_curvature_probe}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)_llama3_1_8b_scale_curvature_probe_l28_31_gpu${CUDA_PHYSICAL_DEVICE}}"
RESULT_DIR="${RESULT_ROOT}/${RUN_ID}"
SUMMARY="${RESULT_DIR}/curvature_probe_summary.json"
CHECKPOINT="${RESULT_DIR}/checkpoint.pt"
TASKS="arc_challenge,arc_easy,hellaswag,lambada_openai,piqa,winogrande"
CURVATURE_BUDGETS=(128 512 2048 8192)

for integer_value in "${CUDA_PHYSICAL_DEVICE}" "${MIN_FREE_MIB}" "${MIN_AVAILABLE_RAM_GIB}"; do
  if [[ ! "${integer_value}" =~ ^[0-9]+$ ]]; then
    echo "GPU and resource gates must be non-negative integers" >&2
    exit 2
  fi
done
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
  "${SOURCE_CHECKPOINT}" \
  "${SOURCE_SUMMARY}" \
  "${TEXT_TOKEN_CACHE}"; do
  if [[ ! -e "${required_path}" ]]; then
    echo "Required curvature-probe input does not exist: ${required_path}" >&2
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
mapfile -t TEXT_AUDIT_ROWS < <(seq 5504 5567)
mkdir -p "${RESULT_DIR}/lm_eval"
cd "${PROJECT_ROOT}"

echo "curvature_probe_started" > "${RESULT_DIR}/pipeline.status"
"${PYTHON}" -m experiments.nowag_d6.probe_scale_conditioned_assignment_curvature \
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
  --budgets-per-linear "${CURVATURE_BUDGETS[@]}" \
  --predictor-min-wins 3 \
  --predictor-loss-tolerance 0.0000001 \
  --text-token-cache "${TEXT_TOKEN_CACHE}" \
  --text-train-rows "${TEXT_TRAIN_ROWS[@]}" \
  --text-validation-rows "${TEXT_VALIDATION_ROWS[@]}" \
  --text-audit-rows "${TEXT_AUDIT_ROWS[@]}" \
  --text-sequence-length 4096 \
  --text-teacher-topk 32 \
  --text-guard-weight 0.25 \
  --text-max-relative-regression 0.005 \
  --selection-min-relative-loss-improvement 0.005 \
  --selection-max-macro-regression 0.01 \
  --selection-max-per-task-loss-regression 0.005 \
  --seed 0 \
  2>&1 | tee "${RESULT_DIR}/curvature_probe.log"

jq -e '
  .completed == true and
  .arguments.proposal_gradient_shards == 4 and
  .arguments.budgets_per_linear == [128, 512, 2048, 8192] and
  .method.trained_parameters == 0 and
  .method.curvature == "scale_conditioned_diagonal_local_activation_hessian_cost" and
  (.evaluations | length) == 12 and
  .data_contract.task_train_per_task == 512 and
  .data_contract.task_validation_per_task == 256 and
  .data_contract.task_audit_per_task == 31 and
  .data_contract.text_sequence_length == 4096 and
  .data_contract.formal_test_data_used == false
' "${SUMMARY}" >/dev/null

if ! jq -e '.predictor_gate.passed == true' "${SUMMARY}" >/dev/null; then
  test ! -e "${CHECKPOINT}"
  echo "curvature_predictor_rejected" > "${RESULT_DIR}/pipeline.status"
  echo "Curvature ranking failed the pre-training predictor gate: ${RESULT_DIR}"
  exit 0
fi

if ! jq -e '.audit_gate_passed == true and .checkpoint_written == true' "${SUMMARY}" >/dev/null; then
  test ! -e "${CHECKPOINT}"
  echo "curvature_predictor_passed_training_required" > "${RESULT_DIR}/pipeline.status"
  echo "Curvature ranking predicts hard loss but has no direct endpoint: ${RESULT_DIR}"
  exit 0
fi

test -f "${CHECKPOINT}"
if [[ "${RUN_FORMAL_EVAL}" == "0" ]]; then
  echo "curvature_direct_endpoint_accepted_no_formal_eval" > "${RESULT_DIR}/pipeline.status"
  echo "Curvature-ranked direct endpoint passed internal gates: ${RESULT_DIR}"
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
echo "Completed scale-conditioned curvature endpoint: ${RESULT_DIR}"
