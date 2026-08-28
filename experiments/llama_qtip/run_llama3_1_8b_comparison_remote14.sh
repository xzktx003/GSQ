#!/usr/bin/env bash
set -euo pipefail

# Run this script on 10.30.0.14. It intentionally contains no credentials.
REMOTE_ROOT="${REMOTE_ROOT:-/data01/user/xuzk/stom_remote}"
PROJECT_ROOT="${PROJECT_ROOT:-${REMOTE_ROOT}/code/GSQ_nowag_d1_20260716_015355}"
PYTHON="${PYTHON:-${REMOTE_ROOT}/venv/bin/python}"
QTIP_PYTHON="${QTIP_PYTHON:-${PYTHON}}"
NOWAG_REPO="${NOWAG_REPO:-${REMOTE_ROOT}/code/NoWag}"
QTIP_REPO="${QTIP_REPO:-${REMOTE_ROOT}/code/qtip}"
LLAMA_MODEL="${LLAMA_MODEL:-${REMOTE_ROOT}/models/Meta-Llama-3.1-8B-Instruct}"
QTIP_HF_PATH="${QTIP_HF_PATH:-relaxml/Llama-3.1-8b-Instruct-QTIP-2Bit}"
QTIP_EFFECTIVE_BPP="${QTIP_EFFECTIVE_BPP:-2.0}"

CUDA_PHYSICAL_DEVICE="${CUDA_PHYSICAL_DEVICE:-0}"
if [[ ! "${CUDA_PHYSICAL_DEVICE}" =~ ^[0-9]+$ ]]; then
  echo "CUDA_PHYSICAL_DEVICE must be a non-negative integer" >&2
  exit 2
fi
export CUDA_VISIBLE_DEVICES="${CUDA_PHYSICAL_DEVICE}"

for required_path in "${PROJECT_ROOT}" "${NOWAG_REPO}" "${QTIP_REPO}" "${LLAMA_MODEL}" "${PYTHON}" "${QTIP_PYTHON}"; do
  if [[ ! -e "${required_path}" ]]; then
    echo "Required path does not exist: ${required_path}" >&2
    exit 2
  fi
done

RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)_llama3_1_8b_vector_gsq_vs_qtip}"
RESULT_ROOT="${RESULT_ROOT:-${PROJECT_ROOT}/experiments/results}"
RESULT_DIR="${RESULT_ROOT}/${RUN_ID}"
REPORT_ROOT="${REPORT_ROOT:-${REMOTE_ROOT}/report}"
REPORT_PATH="${REPORT_ROOT}/${RUN_ID}_comparison_report.md"
LLAMA_TOKEN_CACHE="${LLAMA_TOKEN_CACHE:-${REMOTE_ROOT}/data/llama3_1_8b_fineweb_edu_4736x4096.pt}"
PPL_SEQLEN="${PPL_SEQLEN:-2048}"
TASKS="arc_challenge,arc_easy,hellaswag,lambada_openai,piqa,winogrande"
MAX_LAYERS="${MAX_LAYERS:-32}"
GPTQ_CONCURRENCY="${GPTQ_CONCURRENCY:-7}"
GPTQ_CANDIDATES="${GPTQ_CANDIDATES:-128}"
LOCAL_CANDIDATES="${LOCAL_CANDIDATES:-8}"
STEPS="${STEPS:-400}"
RUN_VECTOR="${RUN_VECTOR:-1}"
RUN_QTIP="${RUN_QTIP:-1}"

mkdir -p "${RESULT_DIR}/vector_lm_eval" "${RESULT_DIR}/qtip" "${REPORT_ROOT}" "$(dirname "${LLAMA_TOKEN_CACHE}")"
cd "${PROJECT_ROOT}"

if [[ "${RUN_VECTOR}" == "1" ]]; then
  "${PYTHON}" -m experiments.llama_qtip.build_llama_token_cache \
    --model "${LLAMA_MODEL}" \
    --output "${LLAMA_TOKEN_CACHE}" \
    --sequences 4736 \
    --sequence-length 4096 \
    2>&1 | tee "${RESULT_DIR}/token_cache.log"

  "${PYTHON}" -m experiments.nowag_d6.run_prefix_vector_gsq \
    --model "${LLAMA_MODEL}" \
    --token-cache "${LLAMA_TOKEN_CACHE}" \
    --nowag-repo "${NOWAG_REPO}" \
    --device cuda:0 \
    --output "${RESULT_DIR}/vector_quantization.json" \
    --checkpoint "${RESULT_DIR}/vector_checkpoint.pt" \
    --stage gsq \
    --seed 0 \
    --max-layers "${MAX_LAYERS}" \
    --ppl-depths "" \
    --ppl-seqlen "${PPL_SEQLEN}" \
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
    --local-candidates "${LOCAL_CANDIDATES}" \
    --candidate-chunk 4096 \
    --gptq-percdamp 0.1 \
    --gptq-row-chunk 128 \
    --gptq-candidates "${GPTQ_CANDIDATES}" \
    --gptq-concurrency "${GPTQ_CONCURRENCY}" \
    --steps "${STEPS}" \
    --lr 0.0001 \
    --weight-decay 1 \
    --std 0.01 \
    --strength 6 \
    --schedule original \
    2>&1 | tee "${RESULT_DIR}/vector_quantization.log"

  "${PYTHON}" -m experiments.nowag_d6.evaluate_vector_checkpoint \
    --model "${LLAMA_MODEL}" \
    --checkpoint "${RESULT_DIR}/vector_checkpoint.pt" \
    --trusted-checkpoint \
    --output "${RESULT_DIR}/vector_ppl.json" \
    --device cuda:0 \
    --ppl-seqlen "${PPL_SEQLEN}" \
    --ppl-batch-size 1 \
    --ppl-split test \
    2>&1 | tee "${RESULT_DIR}/vector_ppl.log"

  "${PYTHON}" -m experiments.remote_runner.evaluate_logical_checkpoint_lm_eval \
    --model "${LLAMA_MODEL}" \
    --checkpoint "${RESULT_DIR}/vector_checkpoint.pt" \
    --trusted-checkpoint \
    --output-dir "${RESULT_DIR}/vector_lm_eval" \
    --device cuda:0 \
    --batch-size 1 \
    --tasks "${TASKS}" \
    2>&1 | tee "${RESULT_DIR}/vector_lm_eval.log"
fi

if [[ "${RUN_QTIP}" == "1" ]]; then
  "${QTIP_PYTHON}" -m experiments.llama_qtip.evaluate_qtip_checkpoint \
    --qtip-repo "${QTIP_REPO}" \
    --hf-path "${QTIP_HF_PATH}" \
    --output-dir "${RESULT_DIR}/qtip" \
    --effective-bpp "${QTIP_EFFECTIVE_BPP}" \
    --ppl-seqlen "${PPL_SEQLEN}" \
    --ppl-batch-size 1 \
    --ppl-split test \
    --tasks "${TASKS}" \
    --batch-size 1 \
    2>&1 | tee "${RESULT_DIR}/qtip.log"
fi

"${PYTHON}" -m experiments.llama_qtip.compare_results \
  --vector-ppl "${RESULT_DIR}/vector_ppl.json" \
  --vector-lm-eval "${RESULT_DIR}/vector_lm_eval/summary.json" \
  --qtip-summary "${RESULT_DIR}/qtip/summary.json" \
  --output-json "${RESULT_DIR}/comparison.json" \
  --output-report "${REPORT_PATH}" \
  --max-bpp-gap 0.10 \
  2>&1 | tee "${RESULT_DIR}/comparison.log"

echo "Comparison JSON: ${RESULT_DIR}/comparison.json"
echo "Comparison report: ${REPORT_PATH}"
