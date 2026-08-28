#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
PYTHON="${PYTHON:-$(command -v python)}"
NOWAG_REPO="${NOWAG_REPO:-/data01/home/xuzk/workspace/NoWag}"
LLAMA_MODEL="${LLAMA_MODEL:-/data01/datasets/Meta-Llama-3-8B/LLM-Research/Meta-Llama-3-8B}"
TOKEN_CACHE="${TOKEN_CACHE:-/data01/home/xuzk/.cache/gsq/fineweb_edu/llama3_8b_4736x4096.pt}"
CUDA_PHYSICAL_DEVICE="${CUDA_PHYSICAL_DEVICE:-0}"
MODE="${MODE:-gate}"
RESUME="${RESUME:-0}"
STREAM_DENSE_TARGETS="${STREAM_DENSE_TARGETS:-0}"

if [[ ! "${CUDA_PHYSICAL_DEVICE}" =~ ^[0-9]+$ ]]; then
  echo "CUDA_PHYSICAL_DEVICE must be one non-negative integer" >&2
  exit 2
fi
if [[ "${MODE}" != "gate" && "${MODE}" != "full" ]]; then
  echo "MODE must be gate or full" >&2
  exit 2
fi
if [[ "${RESUME}" != "0" && "${RESUME}" != "1" ]]; then
  echo "RESUME must be 0 or 1" >&2
  exit 2
fi
if [[ "${STREAM_DENSE_TARGETS}" != "0" && "${STREAM_DENSE_TARGETS}" != "1" ]]; then
  echo "STREAM_DENSE_TARGETS must be 0 or 1" >&2
  exit 2
fi
export CUDA_VISIBLE_DEVICES="${CUDA_PHYSICAL_DEVICE}"

for required_path in "${PROJECT_ROOT}" "${PYTHON}" "${NOWAG_REPO}" "${LLAMA_MODEL}" "${TOKEN_CACHE}"; do
  if [[ ! -e "${required_path}" ]]; then
    echo "Required path does not exist: ${required_path}" >&2
    exit 2
  fi
done

MIN_FREE_MIB="${MIN_FREE_MIB:-70000}"
FREE_MIB="$(nvidia-smi -i "${CUDA_PHYSICAL_DEVICE}" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')"
if (( FREE_MIB < MIN_FREE_MIB )); then
  echo "GPU ${CUDA_PHYSICAL_DEVICE} has ${FREE_MIB} MiB free; require ${MIN_FREE_MIB} MiB" >&2
  exit 3
fi
MIN_AVAILABLE_RAM_GIB="${MIN_AVAILABLE_RAM_GIB:-300}"
if [[ ! "${MIN_AVAILABLE_RAM_GIB}" =~ ^[1-9][0-9]*$ ]]; then
  echo "MIN_AVAILABLE_RAM_GIB must be a positive integer" >&2
  exit 2
fi
AVAILABLE_RAM_KIB="$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)"
REQUIRED_RAM_KIB="$((MIN_AVAILABLE_RAM_GIB * 1024 * 1024))"
if (( AVAILABLE_RAM_KIB < REQUIRED_RAM_KIB )); then
  echo "Host has $((AVAILABLE_RAM_KIB / 1024 / 1024)) GiB available RAM; require ${MIN_AVAILABLE_RAM_GIB} GiB" >&2
  exit 3
fi

if [[ "${MODE}" == "gate" ]]; then
  MAX_LAYERS="${MAX_LAYERS:-1}"
  PPL_DEPTHS="${PPL_DEPTHS:-1}"
else
  MAX_LAYERS="${MAX_LAYERS:-32}"
  PPL_DEPTHS="${PPL_DEPTHS:-}"
fi

GSQ_OBJECTIVE="${GSQ_OBJECTIVE:-staged}"
SEGMENT_LENGTH="${SEGMENT_LENGTH:-512}"
STAGE_STEPS_QK="${STAGE_STEPS_QK:-1280}"
STAGE_STEPS_VO="${STAGE_STEPS_VO:-1280}"
STAGE_STEPS_MLP="${STAGE_STEPS_MLP:-1280}"
STAGED_FREEZE_QK="${STAGED_FREEZE_QK:-0}"
STAGED_JOINT_GROUP_SCALES="${STAGED_JOINT_GROUP_SCALES:-0}"
STAGED_JOINT_SCALE_LR="${STAGED_JOINT_SCALE_LR:-0.001}"
SCALE_FINETUNE_LR="${SCALE_FINETUNE_LR:-0.001}"
SCALE_GROUP_SIZE="${SCALE_GROUP_SIZE:-128}"
BLOCK_POLISH_LR="${BLOCK_POLISH_LR:-0.0001}"
if [[ "${STAGED_JOINT_GROUP_SCALES}" == "1" ]]; then
  SCALE_FINETUNE_STEPS="${SCALE_FINETUNE_STEPS:-0}"
  SCALE_FINETUNE_MODE="${SCALE_FINETUNE_MODE:-group}"
  BLOCK_POLISH_STEPS="${BLOCK_POLISH_STEPS:-0}"
else
  SCALE_FINETUNE_STEPS="${SCALE_FINETUNE_STEPS:-640}"
  SCALE_FINETUNE_MODE="${SCALE_FINETUNE_MODE:-row}"
  BLOCK_POLISH_STEPS="${BLOCK_POLISH_STEPS:-320}"
fi
LOCAL_CANDIDATES="${LOCAL_CANDIDATES:-8}"
CALIB_SEQUENCES="${CALIB_SEQUENCES:-64}"
TRAIN_SEQUENCES="${TRAIN_SEQUENCES:-8}"
VALIDATION_SEQUENCES="${VALIDATION_SEQUENCES:-8}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-1}"
TRAIN_MICROBATCH_SIZE="${TRAIN_MICROBATCH_SIZE:-1}"
for budget_value in \
  "${CALIB_SEQUENCES}" \
  "${TRAIN_SEQUENCES}" \
  "${VALIDATION_SEQUENCES}" \
  "${TRAIN_BATCH_SIZE}" \
  "${TRAIN_MICROBATCH_SIZE}"; do
  if [[ ! "${budget_value}" =~ ^[1-9][0-9]*$ ]]; then
    echo "calibration/train/validation budgets and batch sizes must be positive integers" >&2
    exit 2
  fi
done
if (( TRAIN_MICROBATCH_SIZE > TRAIN_BATCH_SIZE )); then
  echo "TRAIN_MICROBATCH_SIZE cannot exceed TRAIN_BATCH_SIZE" >&2
  exit 2
fi
if (( TRAIN_BATCH_SIZE % TRAIN_MICROBATCH_SIZE != 0 )); then
  echo "TRAIN_BATCH_SIZE must be divisible by TRAIN_MICROBATCH_SIZE" >&2
  exit 2
fi
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)_llama3_8b_${MODE}_${GSQ_OBJECTIVE}_seg${SEGMENT_LENGTH}_gpu${CUDA_PHYSICAL_DEVICE}}"
RESULT_ROOT="${RESULT_ROOT:-${PROJECT_ROOT}/experiments/results/local_staged_tuning}"
RESULT_DIR="${RESULT_ROOT}/${RUN_ID}"
TASKS="arc_challenge,arc_easy,hellaswag,lambada_openai,piqa,winogrande"

STAGED_FREEZE_QK_ARGS=()
if [[ "${STAGED_FREEZE_QK}" == "1" ]]; then
  STAGED_FREEZE_QK_ARGS+=(--staged-freeze-qk)
elif [[ "${STAGED_FREEZE_QK}" != "0" ]]; then
  echo "STAGED_FREEZE_QK must be 0 or 1" >&2
  exit 2
fi

STAGED_JOINT_GROUP_SCALE_ARGS=()
if [[ "${STAGED_JOINT_GROUP_SCALES}" == "1" ]]; then
  STAGED_JOINT_GROUP_SCALE_ARGS+=(--staged-joint-group-scales)
elif [[ "${STAGED_JOINT_GROUP_SCALES}" != "0" ]]; then
  echo "STAGED_JOINT_GROUP_SCALES must be 0 or 1" >&2
  exit 2
fi

RESUME_ARGS=()
if [[ "${RESUME}" == "1" ]]; then
  RESUME_ARGS+=(--resume)
fi

STREAM_DENSE_TARGET_ARGS=()
if [[ "${STREAM_DENSE_TARGETS}" == "1" ]]; then
  STREAM_DENSE_TARGET_ARGS+=(--stream-dense-targets)
fi

TEE_ARGS=()
if [[ "${RESUME}" == "1" ]]; then
  TEE_ARGS=(-a)
fi

mkdir -p "${RESULT_DIR}/lm_eval"
cd "${PROJECT_ROOT}"

"${PYTHON}" -u -m experiments.nowag_d6.run_prefix_vector_gsq \
  --model "${LLAMA_MODEL}" \
  --token-cache "${TOKEN_CACHE}" \
  --nowag-repo "${NOWAG_REPO}" \
  --device cuda:0 \
  --output "${RESULT_DIR}/quantization.json" \
  --checkpoint "${RESULT_DIR}/checkpoint.pt" \
  "${RESUME_ARGS[@]}" \
  --stage gsq \
  --gsq-objective "${GSQ_OBJECTIVE}" \
  --seed 0 \
  --max-layers "${MAX_LAYERS}" \
  --ppl-depths "${PPL_DEPTHS}" \
  --ppl-seqlen 2048 \
  --ppl-batch-size 1 \
  --calib-sequences "${CALIB_SEQUENCES}" \
  --calib-sequence-length 4096 \
  --gptq-token-offset 4224 \
  --train-sequences "${TRAIN_SEQUENCES}" \
  --train-sequence-length 4096 \
  --train-segment-length "${SEGMENT_LENGTH}" \
  --train-batch-size "${TRAIN_BATCH_SIZE}" \
  --train-microbatch-size "${TRAIN_MICROBATCH_SIZE}" \
  --validation-sequences "${VALIDATION_SEQUENCES}" \
  --validation-token-offset 4096 \
  --validation-batch-size 1 \
  --validation-segment-length "${SEGMENT_LENGTH}" \
  --cache-microbatch-size 1 \
  --use-hidden-cache \
  "${STREAM_DENSE_TARGET_ARGS[@]}" \
  --vector-dim 6 \
  --bits-per-weight 2 \
  --lloyd-iters 1 \
  --local-candidates "${LOCAL_CANDIDATES}" \
  --candidate-chunk 4096 \
  --gptq-percdamp 0.1 \
  --gptq-row-chunk 64 \
  --gptq-candidates 128 \
  --gptq-concurrency 7 \
  --steps "${STAGE_STEPS_MLP}" \
  --stage-steps-qk "${STAGE_STEPS_QK}" \
  --stage-steps-vo "${STAGE_STEPS_VO}" \
  --stage-steps-mlp "${STAGE_STEPS_MLP}" \
  "${STAGED_FREEZE_QK_ARGS[@]}" \
  "${STAGED_JOINT_GROUP_SCALE_ARGS[@]}" \
  --staged-joint-scale-lr "${STAGED_JOINT_SCALE_LR}" \
  --scale-finetune-steps "${SCALE_FINETUNE_STEPS}" \
  --scale-finetune-lr "${SCALE_FINETUNE_LR}" \
  --scale-finetune-mode "${SCALE_FINETUNE_MODE}" \
  --scale-group-size "${SCALE_GROUP_SIZE}" \
  --block-polish-steps "${BLOCK_POLISH_STEPS}" \
  --block-polish-lr "${BLOCK_POLISH_LR}" \
  --lr 0.0001 \
  --weight-decay 1 \
  --std 0.01 \
  --strength 6 \
  --schedule original \
  2>&1 | tee "${TEE_ARGS[@]}" "${RESULT_DIR}/quantization.log"

if [[ "${MODE}" == "full" ]]; then
  "${PYTHON}" -m experiments.nowag_d6.evaluate_vector_checkpoint \
    --model "${LLAMA_MODEL}" \
    --checkpoint "${RESULT_DIR}/checkpoint.pt" \
    --trusted-checkpoint \
    --output "${RESULT_DIR}/ppl.json" \
    --device cuda:0 \
    --ppl-seqlen 2048 \
    --ppl-batch-size 1 \
    --ppl-split test \
    2>&1 | tee "${RESULT_DIR}/ppl.log"

  "${PYTHON}" -m experiments.remote_runner.evaluate_logical_checkpoint_lm_eval \
    --model "${LLAMA_MODEL}" \
    --checkpoint "${RESULT_DIR}/checkpoint.pt" \
    --trusted-checkpoint \
    --output-dir "${RESULT_DIR}/lm_eval" \
    --device cuda:0 \
    --batch-size 1 \
    --tasks "${TASKS}" \
    2>&1 | tee "${RESULT_DIR}/lm_eval.log"
fi

echo "Completed local single-GPU run: ${RESULT_DIR}"
