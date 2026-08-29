#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
PYTHON="${PYTHON:-$(command -v python)}"
LLAMA_MODEL="${LLAMA_MODEL:-/data01/datasets/Meta-Llama-3-8B/LLM-Research/Meta-Llama-3-8B}"
SOURCE_RUN="20260821_215000_llama3_8b_full_staged_jointgroup160_officialgsq4096_128_512_seed0_gpu1"
SOURCE_CHECKPOINT="${SOURCE_CHECKPOINT:-${PROJECT_ROOT}/experiments/results/local_staged_tuning/${SOURCE_RUN}/checkpoint.pt}"
TEXT_TOKEN_CACHE="${TEXT_TOKEN_CACHE:-/data01/home/xuzk/.cache/gsq/fineweb_edu/llama3_8b_4736x4096.pt}"
TASK_SPLIT_OFFSET="${TASK_SPLIT_OFFSET:-0}"
TASK_AUDIT_OFFSET="${TASK_AUDIT_OFFSET:-}"
OPTIMIZATION_OBJECTIVE="${OPTIMIZATION_OBJECTIVE:-task_adapted}"
TRAIN_GROUP_SCALES="${TRAIN_GROUP_SCALES:-0}"
CALIBRATION_LAYERS="${CALIBRATION_LAYERS:-28 29 30 31}"
TASK_TRAIN_PER_TASK="${TASK_TRAIN_PER_TASK:-64}"
TASK_VALIDATION_PER_TASK="${TASK_VALIDATION_PER_TASK:-64}"
TASK_AUDIT_PER_TASK="${TASK_AUDIT_PER_TASK:-64}"
TEXT_TRAIN_START="${TEXT_TRAIN_START:-0}"
TEXT_TRAIN_COUNT="${TEXT_TRAIN_COUNT:-80}"
TEXT_VALIDATION_START="${TEXT_VALIDATION_START:-4096}"
TEXT_VALIDATION_COUNT="${TEXT_VALIDATION_COUNT:-64}"
TEXT_AUDIT_START="${TEXT_AUDIT_START:-4160}"
TEXT_AUDIT_COUNT="${TEXT_AUDIT_COUNT:-64}"
TEXT_SEQUENCE_LENGTH="${TEXT_SEQUENCE_LENGTH:-1024}"
PROPOSAL_GRADIENT_SHARDS="${PROPOSAL_GRADIENT_SHARDS:-1}"
RUN_FORMAL_EVAL="${RUN_FORMAL_EVAL:-1}"
CUDA_PHYSICAL_DEVICE="${CUDA_PHYSICAL_DEVICE:-2}"
MIN_FREE_MIB="${MIN_FREE_MIB:-70000}"
MIN_AVAILABLE_RAM_GIB="${MIN_AVAILABLE_RAM_GIB:-250}"
RESULT_ROOT="${RESULT_ROOT:-${PROJECT_ROOT}/experiments/results/local_task_local_assignment_textguard}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)_llama3_8b_task_local_assignment_confproj_l28_31_gpu${CUDA_PHYSICAL_DEVICE}}"
RESULT_DIR="${RESULT_ROOT}/${RUN_ID}"
CHECKPOINT="${RESULT_DIR}/checkpoint.pt"
TASKS="arc_challenge,arc_easy,hellaswag,lambada_openai,piqa,winogrande"
TASK_AUDIT_ARGS=()
JOINT_SCALE_ARGS=()

if [[ ! "${CUDA_PHYSICAL_DEVICE}" =~ ^[0-9]+$ ]]; then
  echo "CUDA_PHYSICAL_DEVICE must be a non-negative integer" >&2
  exit 2
fi
if [[ ! "${MIN_FREE_MIB}" =~ ^[0-9]+$ ]]; then
  echo "MIN_FREE_MIB must be a non-negative integer" >&2
  exit 2
fi
if [[ ! "${MIN_AVAILABLE_RAM_GIB}" =~ ^[0-9]+$ ]]; then
  echo "MIN_AVAILABLE_RAM_GIB must be a non-negative integer" >&2
  exit 2
fi
for positive_numeric_value in \
  "${TASK_TRAIN_PER_TASK}" \
  "${TASK_VALIDATION_PER_TASK}" \
  "${TASK_AUDIT_PER_TASK}" \
  "${TEXT_TRAIN_COUNT}" \
  "${TEXT_VALIDATION_COUNT}" \
  "${TEXT_AUDIT_COUNT}" \
  "${TEXT_SEQUENCE_LENGTH}" \
  "${PROPOSAL_GRADIENT_SHARDS}"; do
  if [[ ! "${positive_numeric_value}" =~ ^[1-9][0-9]*$ ]]; then
    echo "Task/text counts and text sequence length must be positive integers" >&2
    exit 2
  fi
done
for numeric_value in \
  "${TASK_SPLIT_OFFSET}" \
  "${TEXT_TRAIN_START}" \
  "${TEXT_VALIDATION_START}" \
  "${TEXT_AUDIT_START}"; do
  if [[ ! "${numeric_value}" =~ ^[0-9]+$ ]]; then
    echo "Task/text split offsets must be non-negative integers" >&2
    exit 2
  fi
done
read -r -a CALIBRATION_LAYER_IDS <<< "${CALIBRATION_LAYERS}"
if (( ${#CALIBRATION_LAYER_IDS[@]} == 0 )); then
  echo "CALIBRATION_LAYERS must contain at least one decoder layer" >&2
  exit 2
fi
for layer_id in "${CALIBRATION_LAYER_IDS[@]}"; do
  if [[ ! "${layer_id}" =~ ^[0-9]+$ ]]; then
    echo "CALIBRATION_LAYERS must contain non-negative integer layer IDs" >&2
    exit 2
  fi
done
if [[ ! "${RUN_FORMAL_EVAL}" =~ ^[01]$ ]]; then
  echo "RUN_FORMAL_EVAL must be 0 or 1" >&2
  exit 2
fi
if [[ -n "${TASK_AUDIT_OFFSET}" ]]; then
  if [[ ! "${TASK_AUDIT_OFFSET}" =~ ^[0-9]+$ ]]; then
    echo "TASK_AUDIT_OFFSET must be empty or a non-negative integer" >&2
    exit 2
  fi
  TASK_AUDIT_ARGS=(--task-audit-offset "${TASK_AUDIT_OFFSET}")
fi
if [[ ! "${TRAIN_GROUP_SCALES}" =~ ^[01]$ ]]; then
  echo "TRAIN_GROUP_SCALES must be 0 or 1" >&2
  exit 2
fi
if [[ "${TRAIN_GROUP_SCALES}" == "1" ]]; then
  if [[ "${OPTIMIZATION_OBJECTIVE}" != "task_adapted" ]]; then
    echo "Joint group-scale training requires task_adapted objective" >&2
    exit 2
  fi
  JOINT_SCALE_ARGS=(
    --train-group-scales
    --scale-learning-rate 0.002
    --scale-l2-weight 0.0001
    --max-log-scale-delta 0.08
  )
fi
if [[ "${OPTIMIZATION_OBJECTIVE}" != "task_adapted" && "${OPTIMIZATION_OBJECTIVE}" != "text_teacher_only" ]]; then
  echo "OPTIMIZATION_OBJECTIVE must be task_adapted or text_teacher_only" >&2
  exit 2
fi
for required_path in \
  "${PROJECT_ROOT}" \
  "${PYTHON}" \
  "${LLAMA_MODEL}" \
  "${SOURCE_CHECKPOINT}" \
  "${TEXT_TOKEN_CACHE}"; do
  if [[ ! -e "${required_path}" ]]; then
    echo "Required path does not exist: ${required_path}" >&2
    exit 2
  fi
done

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
mapfile -t TEXT_TRAIN_ROWS < <(seq "${TEXT_TRAIN_START}" "$((TEXT_TRAIN_START + TEXT_TRAIN_COUNT - 1))")
mapfile -t TEXT_VALIDATION_ROWS < <(seq "${TEXT_VALIDATION_START}" "$((TEXT_VALIDATION_START + TEXT_VALIDATION_COUNT - 1))")
mapfile -t TEXT_AUDIT_ROWS < <(seq "${TEXT_AUDIT_START}" "$((TEXT_AUDIT_START + TEXT_AUDIT_COUNT - 1))")
mkdir -p "${RESULT_DIR}/lm_eval"
cd "${PROJECT_ROOT}"

echo "calibration_started" > "${RESULT_DIR}/pipeline.status"
"${PYTHON}" -m experiments.nowag_d6.calibrate_task_local_assignments \
  --model "${LLAMA_MODEL}" \
  --checkpoint "${SOURCE_CHECKPOINT}" \
  --trusted-checkpoint \
  --output-checkpoint "${CHECKPOINT}" \
  --output-summary "${RESULT_DIR}/calibration_summary.json" \
  --device cuda:0 \
  --layers "${CALIBRATION_LAYER_IDS[@]}" \
  --tasks arc_challenge arc_easy hellaswag piqa winogrande \
  --optimization-objective "${OPTIMIZATION_OBJECTIVE}" \
  --train-per-task "${TASK_TRAIN_PER_TASK}" \
  --validation-per-task "${TASK_VALIDATION_PER_TASK}" \
  --audit-per-task "${TASK_AUDIT_PER_TASK}" \
  --task-split-offset "${TASK_SPLIT_OFFSET}" \
  "${TASK_AUDIT_ARGS[@]}" \
  --epochs 2 \
  --learning-rate 0.005 \
  --gradient-accumulation 4 \
  --proposal-gradient-shards "${PROPOSAL_GRADIENT_SHARDS}" \
  --teacher-kl-weight 0.25 \
  --teacher-temperature 1.0 \
  --switch-penalty 0.0001 \
  --max-switch-rate 0.05 \
  --initial-logit-margin 0.25 \
  --initial-temperature 1.0 \
  --final-temperature 0.25 \
  --initial-kappa 1.0 \
  --final-kappa 4.0 \
  --local-candidates 8 \
  --candidate-chunk 65536 \
  --expectation-chunk 65536 \
  --max-length 256 \
  --text-token-cache "${TEXT_TOKEN_CACHE}" \
  --text-train-rows "${TEXT_TRAIN_ROWS[@]}" \
  --text-validation-rows "${TEXT_VALIDATION_ROWS[@]}" \
  --text-audit-rows "${TEXT_AUDIT_ROWS[@]}" \
  --text-sequence-length "${TEXT_SEQUENCE_LENGTH}" \
  --text-teacher-topk 32 \
  --text-guard-weight 0.25 \
  --text-max-relative-regression 0.005 \
  --selection-min-relative-loss-improvement 0.005 \
  --selection-max-macro-regression 0.01 \
  --selection-max-per-task-loss-regression 0.005 \
  --projection-stages 4 \
  "${JOINT_SCALE_ARGS[@]}" \
  --seed 0 \
  2>&1 | tee "${RESULT_DIR}/calibration.log"

if [[ "${RUN_FORMAL_EVAL}" == "0" ]]; then
  echo "calibration_completed_no_formal_eval" > "${RESULT_DIR}/pipeline.status"
  echo "Completed calibration-only assignment stage: ${RESULT_DIR}"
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
echo "Completed task-local assignment calibration: ${RESULT_DIR}"
