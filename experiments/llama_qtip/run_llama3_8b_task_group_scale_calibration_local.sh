#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
PYTHON="${PYTHON:-$(command -v python)}"
LLAMA_MODEL="${LLAMA_MODEL:-/data01/datasets/Meta-Llama-3-8B/LLM-Research/Meta-Llama-3-8B}"
SOURCE_CHECKPOINT="${SOURCE_CHECKPOINT:-${PROJECT_ROOT}/experiments/results/local_staged_tuning/20260821_010925_llama3_8b_full_dense_teacher_staged_group160_seed0_gpu1/checkpoint.pt}"
CUDA_PHYSICAL_DEVICE="${CUDA_PHYSICAL_DEVICE:-0}"
MIN_FREE_MIB="${MIN_FREE_MIB:-48000}"
RESULT_ROOT="${RESULT_ROOT:-${PROJECT_ROOT}/experiments/results/local_task_group_scale_calibration}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)_llama3_8b_task_group_scale_l28_31_gpu${CUDA_PHYSICAL_DEVICE}}"
RESULT_DIR="${RESULT_ROOT}/${RUN_ID}"
CHECKPOINT="${RESULT_DIR}/checkpoint.pt"
TASKS="arc_challenge,arc_easy,hellaswag,lambada_openai,piqa,winogrande"
TEXT_TOKEN_CACHE="${TEXT_TOKEN_CACHE:-}"
TEXT_GUARD_PROFILE="${TEXT_GUARD_PROFILE:-small}"
TRAIN_PER_TASK="${TRAIN_PER_TASK:-8}"
VALIDATION_PER_TASK="${VALIDATION_PER_TASK:-4}"
AUDIT_PER_TASK="${AUDIT_PER_TASK:-4}"
TASK_SPLIT_OFFSET="${TASK_SPLIT_OFFSET:-0}"
CALIBRATION_LAYERS="${CALIBRATION_LAYERS:-28 29 30 31}"
RUN_FORMAL_EVAL="${RUN_FORMAL_EVAL:-1}"
TEXT_GUARD_ARGS=()

if [[ ! "${CUDA_PHYSICAL_DEVICE}" =~ ^[0-9]+$ ]]; then
  echo "CUDA_PHYSICAL_DEVICE must be a non-negative integer" >&2
  exit 2
fi
if [[ ! "${MIN_FREE_MIB}" =~ ^[0-9]+$ ]]; then
  echo "MIN_FREE_MIB must be a non-negative integer" >&2
  exit 2
fi
if [[ ! "${TASK_SPLIT_OFFSET}" =~ ^[0-9]+$ ]]; then
  echo "TASK_SPLIT_OFFSET must be a non-negative integer" >&2
  exit 2
fi
if [[ ! "${RUN_FORMAL_EVAL}" =~ ^[01]$ ]]; then
  echo "RUN_FORMAL_EVAL must be 0 or 1" >&2
  exit 2
fi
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
for required_path in "${PROJECT_ROOT}" "${PYTHON}" "${LLAMA_MODEL}" "${SOURCE_CHECKPOINT}"; do
  if [[ ! -e "${required_path}" ]]; then
    echo "Required path does not exist: ${required_path}" >&2
    exit 2
  fi
done
if [[ -n "${TEXT_TOKEN_CACHE}" ]]; then
  if [[ ! -f "${TEXT_TOKEN_CACHE}" ]]; then
    echo "Text token cache does not exist: ${TEXT_TOKEN_CACHE}" >&2
    exit 2
  fi
  case "${TEXT_GUARD_PROFILE}" in
    "small")
      TEXT_GUARD_ARGS=(
        --text-token-cache "${TEXT_TOKEN_CACHE}"
        --text-train-rows 4400 4401 4402 4403
        --text-validation-rows 4410 4411
        --text-audit-rows 4420 4421
        --text-sequence-length 256
        --text-teacher-topk 32
        --text-guard-weight 1.0
        --text-max-relative-regression 0.001
      )
      ;;
    "balanced")
      TRAIN_PER_TASK=32
      VALIDATION_PER_TASK=32
      AUDIT_PER_TASK=32
      TEXT_GUARD_WEIGHT=0.25
      TEXT_GUARD_ARGS=(
        --text-token-cache "${TEXT_TOKEN_CACHE}"
        --text-train-rows 4400 4401 4402 4403 4404 4405 4406 4407
        --text-validation-rows 4410 4411 4412 4413
        --text-audit-rows 4420 4421 4422 4423
        --text-sequence-length 256
        --text-teacher-topk 32
        --text-guard-weight "${TEXT_GUARD_WEIGHT}"
        --text-max-relative-regression 0.001
      )
      ;;
    "matched")
      TRAIN_PER_TASK=512
      VALIDATION_PER_TASK=256
      AUDIT_PER_TASK=256
      TEXT_TRAIN_START=0
      TEXT_TRAIN_COUNT=4096
      TEXT_VALIDATION_START=4736
      TEXT_VALIDATION_COUNT=128
      TEXT_AUDIT_START=4864
      TEXT_AUDIT_COUNT=512
      TEXT_SEQUENCE_LENGTH=4096
      mapfile -t TEXT_TRAIN_ROWS < <(seq "${TEXT_TRAIN_START}" "$((TEXT_TRAIN_START + TEXT_TRAIN_COUNT - 1))")
      mapfile -t TEXT_VALIDATION_ROWS < <(seq "${TEXT_VALIDATION_START}" "$((TEXT_VALIDATION_START + TEXT_VALIDATION_COUNT - 1))")
      mapfile -t TEXT_AUDIT_ROWS < <(seq "${TEXT_AUDIT_START}" "$((TEXT_AUDIT_START + TEXT_AUDIT_COUNT - 1))")
      TEXT_GUARD_ARGS=(
        --text-token-cache "${TEXT_TOKEN_CACHE}"
        --text-train-rows "${TEXT_TRAIN_ROWS[@]}"
        --text-validation-rows "${TEXT_VALIDATION_ROWS[@]}"
        --text-audit-rows "${TEXT_AUDIT_ROWS[@]}"
        --text-sequence-length "${TEXT_SEQUENCE_LENGTH}"
        --text-teacher-topk 32
        --text-guard-weight 0.25
        --text-max-relative-regression 0.005
      )
      ;;
    *)
      echo "TEXT_GUARD_PROFILE must be small, balanced, or matched" >&2
      exit 2
      ;;
  esac
fi

FREE_MIB="$(nvidia-smi -i "${CUDA_PHYSICAL_DEVICE}" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')"
if (( FREE_MIB < MIN_FREE_MIB )); then
  echo "GPU ${CUDA_PHYSICAL_DEVICE} has ${FREE_MIB} MiB free; require ${MIN_FREE_MIB} MiB" >&2
  exit 3
fi

export CUDA_VISIBLE_DEVICES="${CUDA_PHYSICAL_DEVICE}"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
mkdir -p "${RESULT_DIR}/lm_eval"
cd "${PROJECT_ROOT}"
trap 'echo "failed" > "${RESULT_DIR}/pipeline.status"' ERR

echo "calibration_started" > "${RESULT_DIR}/pipeline.status"
"${PYTHON}" -m experiments.nowag_d6.calibrate_task_group_scales \
  --model "${LLAMA_MODEL}" \
  --checkpoint "${SOURCE_CHECKPOINT}" \
  --trusted-checkpoint \
  --output-checkpoint "${CHECKPOINT}" \
  --output-summary "${RESULT_DIR}/calibration_summary.json" \
  --device cuda:0 \
  --layers "${CALIBRATION_LAYER_IDS[@]}" \
  --tasks arc_challenge arc_easy hellaswag piqa winogrande \
  --train-per-task "${TRAIN_PER_TASK}" \
  --validation-per-task "${VALIDATION_PER_TASK}" \
  --audit-per-task "${AUDIT_PER_TASK}" \
  --task-split-offset "${TASK_SPLIT_OFFSET}" \
  --epochs 2 \
  --learning-rate 0.002 \
  --gradient-accumulation 4 \
  --teacher-kl-weight 0.25 \
  --teacher-temperature 1.0 \
  --l2-weight 0.0001 \
  --max-log-delta 0.08 \
  --max-length 256 \
  --selection-min-relative-loss-improvement 0.005 \
  --selection-max-macro-regression 0.01 \
  --selection-max-per-task-loss-regression 0.005 \
  --seed 0 \
  "${TEXT_GUARD_ARGS[@]}" \
  2>&1 | tee "${RESULT_DIR}/calibration.log"

if [[ "${RUN_FORMAL_EVAL}" == "0" ]]; then
  trap - ERR
  echo "calibration_completed_no_formal_eval" > "${RESULT_DIR}/pipeline.status"
  echo "Completed calibration-only task group-scale stage: ${RESULT_DIR}"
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

trap - ERR
echo "completed" > "${RESULT_DIR}/pipeline.status"
echo "Completed task group-scale calibration: ${RESULT_DIR}"
