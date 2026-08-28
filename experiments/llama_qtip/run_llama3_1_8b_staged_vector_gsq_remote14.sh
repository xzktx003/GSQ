#!/usr/bin/env bash
set -euo pipefail

# Run only on 10.30.0.14. No credentials are embedded in this launcher.
REMOTE_ROOT="${REMOTE_ROOT:-/data01/user/xuzk/stom_remote}"
PROJECT_ROOT="${PROJECT_ROOT:-${REMOTE_ROOT}/code/GSQ_nowag_d1_20260716_015355}"
PYTHON="${PYTHON:-${REMOTE_ROOT}/venv/bin/python}"
NOWAG_REPO="${NOWAG_REPO:-${REMOTE_ROOT}/code/NoWag}"
LLAMA_MODEL="${LLAMA_MODEL:-${REMOTE_ROOT}/models/Meta-Llama-3.1-8B-Instruct}"
TOKEN_CACHE="${TOKEN_CACHE:-${REMOTE_ROOT}/data/llama3_1_8b_fineweb_edu_4736x4096.pt}"
CUDA_PHYSICAL_DEVICE="${CUDA_PHYSICAL_DEVICE:-0}"

if [[ ! "${CUDA_PHYSICAL_DEVICE}" =~ ^[0-9]+$ ]]; then
  echo "CUDA_PHYSICAL_DEVICE must be a non-negative integer" >&2
  exit 2
fi
export CUDA_VISIBLE_DEVICES="${CUDA_PHYSICAL_DEVICE}"

for required_path in "${PROJECT_ROOT}" "${PYTHON}" "${NOWAG_REPO}" "${LLAMA_MODEL}"; do
  if [[ ! -e "${required_path}" ]]; then
    echo "Required path does not exist: ${required_path}" >&2
    exit 2
  fi
done

RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)_llama3_1_8b_staged_vector_gsq_gpu${CUDA_PHYSICAL_DEVICE}}"
RESULT_ROOT="${RESULT_ROOT:-${PROJECT_ROOT}/experiments/results}"
RESULT_DIR="${RESULT_ROOT}/${RUN_ID}"
TASKS="arc_challenge,arc_easy,hellaswag,lambada_openai,piqa,winogrande"

GSQ_OBJECTIVE="${GSQ_OBJECTIVE:-staged}"
STAGE_STEPS_QK="${STAGE_STEPS_QK:-400}"
STAGE_STEPS_VO="${STAGE_STEPS_VO:-400}"
STAGE_STEPS_MLP="${STAGE_STEPS_MLP:-400}"
SCALE_FINETUNE_STEPS="${SCALE_FINETUNE_STEPS:-100}"
SCALE_FINETUNE_LR="${SCALE_FINETUNE_LR:-0.001}"

mkdir -p "${RESULT_DIR}/lm_eval" "$(dirname "${TOKEN_CACHE}")"
cd "${PROJECT_ROOT}"

if [[ ! -f "${TOKEN_CACHE}" ]]; then
  "${PYTHON}" -m experiments.llama_qtip.build_llama_token_cache \
    --model "${LLAMA_MODEL}" \
    --output "${TOKEN_CACHE}" \
    --sequences 4736 \
    --sequence-length 4096 \
    2>&1 | tee "${RESULT_DIR}/token_cache.log"
fi

"${PYTHON}" -m experiments.nowag_d6.run_prefix_vector_gsq \
  --model "${LLAMA_MODEL}" \
  --token-cache "${TOKEN_CACHE}" \
  --nowag-repo "${NOWAG_REPO}" \
  --device cuda:0 \
  --output "${RESULT_DIR}/quantization.json" \
  --checkpoint "${RESULT_DIR}/checkpoint.pt" \
  --stage gsq \
  --gsq-objective "${GSQ_OBJECTIVE}" \
  --seed 0 \
  --max-layers 32 \
  --ppl-depths "" \
  --ppl-seqlen 2048 \
  --ppl-batch-size 1 \
  --calib-sequences 64 \
  --calib-sequence-length 4096 \
  --gptq-token-offset 4224 \
  --train-sequences 8 \
  --train-sequence-length 4096 \
  --train-batch-size 1 \
  --train-microbatch-size 1 \
  --validation-sequences 8 \
  --validation-token-offset 4096 \
  --validation-batch-size 1 \
  --cache-microbatch-size 1 \
  --use-hidden-cache \
  --vector-dim 6 \
  --bits-per-weight 2 \
  --lloyd-iters 1 \
  --local-candidates 8 \
  --candidate-chunk 4096 \
  --gptq-percdamp 0.1 \
  --gptq-row-chunk 64 \
  --gptq-candidates 128 \
  --gptq-concurrency 7 \
  --steps 400 \
  --stage-steps-qk "${STAGE_STEPS_QK}" \
  --stage-steps-vo "${STAGE_STEPS_VO}" \
  --stage-steps-mlp "${STAGE_STEPS_MLP}" \
  --scale-finetune-steps "${SCALE_FINETUNE_STEPS}" \
  --scale-finetune-lr "${SCALE_FINETUNE_LR}" \
  --lr 0.0001 \
  --weight-decay 1 \
  --std 0.01 \
  --strength 6 \
  --schedule original \
  2>&1 | tee "${RESULT_DIR}/quantization.log"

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

echo "Completed staged Vector-GSQ result directory: ${RESULT_DIR}"
