#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
QTIP_REPO="${QTIP_REPO:-${PROJECT_ROOT}/../QTIP_official_20260828}"
QTIP_PYTHON="${QTIP_PYTHON:-python}"
PHYSICAL_GPU="${PHYSICAL_GPU:-}"
MIN_FREE_MEMORY_MIB="${MIN_FREE_MEMORY_MIB:-78000}"
MODELS="${MODELS:-llama2_7b qwen3_4b qwen3_8b qwen3_14b qwen3_32b}"
RUN_STAMP="${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}"
RUN_DIR="${RUN_DIR:-${PROJECT_ROOT}/experiments/results/local_target_qtip/${RUN_STAMP}_qtip_2bit_formal_matrix}"

QWEN3_4B_MODEL="${QWEN3_4B_MODEL:-}"
QWEN3_8B_MODEL="${QWEN3_8B_MODEL:-}"
QWEN3_14B_MODEL="${QWEN3_14B_MODEL:-}"
QWEN3_32B_MODEL="${QWEN3_32B_MODEL:-}"
CALIBRATION_TOKENIZER="${CALIBRATION_TOKENIZER:-${QWEN3_4B_MODEL}}"
LLAMA2_TOKENIZER="${LLAMA2_TOKENIZER:-}"
LLAMA2_QTIP_HF="${LLAMA2_QTIP_HF:-}"
CALIBRATION_CACHE="${CALIBRATION_CACHE:-${PROJECT_ROOT}/experiments/results/local_target_qtip/shared/qwen3_rp1t_8192_384_s4096_seed0.pt}"

TASKS="arc_challenge,arc_easy,hellaswag,lambada_openai,piqa,winogrande"
mkdir -p "${RUN_DIR}/logs"

if ! command -v "${QTIP_PYTHON}" >/dev/null 2>&1 && [[ ! -x "${QTIP_PYTHON}" ]]; then
  echo "QTIP Python executable not found: ${QTIP_PYTHON}" >&2
  exit 2
fi
if [[ ! "${PHYSICAL_GPU}" =~ ^[0-9]+$ ]]; then
  echo "Set PHYSICAL_GPU to the single physical GPU index" >&2
  exit 2
fi
if [[ ! -f "${QTIP_REPO}/lib/algo/finetune.py" ]]; then
  echo "Missing QTIP checkout: ${QTIP_REPO}" >&2
  exit 2
fi
free_mib="$(nvidia-smi --id="${PHYSICAL_GPU}" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')"
if (( free_mib < MIN_FREE_MEMORY_MIB )); then
  echo "GPU ${PHYSICAL_GPU} free memory ${free_mib} MiB < ${MIN_FREE_MEMORY_MIB} MiB" >&2
  exit 3
fi
export CUDA_VISIBLE_DEVICES="${PHYSICAL_GPU}"
export PYTHONPATH="${PROJECT_ROOT}:${QTIP_REPO}:${QTIP_REPO}/qtip-kernels${PYTHONPATH:+:${PYTHONPATH}}"

contains_model() {
  [[ " ${MODELS} " == *" $1 "* ]]
}

if [[ " ${MODELS} " == *" qwen3_"* ]]; then
  if [[ -z "${CALIBRATION_TOKENIZER}" ]]; then
    echo "Set CALIBRATION_TOKENIZER (or QWEN3_4B_MODEL) for Qwen3 calibration" >&2
    exit 4
  fi
  "${QTIP_PYTHON}" -m experiments.qwen_qtip.build_calibration_cache \
    --tokenizer-model "${CALIBRATION_TOKENIZER}" \
    --output "${CALIBRATION_CACHE}" \
    --hessian-devset-size 8192 \
    --finetune-devset-size 384 \
    --ctx-size 4096 \
    --seed 0 \
    2>&1 | tee -a "${RUN_DIR}/logs/qwen3_calibration_cache.log"
fi

run_eval() {
  local label="$1" hf_path="$2" tokenizer="$3" output="$4"
  if [[ -s "${output}/summary.json" ]]; then
    echo "EVAL_SKIP ${label} ${output}/summary.json"
    return
  fi
  "${QTIP_PYTHON}" -m experiments.llama_qtip.evaluate_qtip_checkpoint \
    --qtip-repo "${QTIP_REPO}" \
    --hf-path "${hf_path}" \
    ${tokenizer:+--tokenizer-path "${tokenizer}"} \
    --output-dir "${output}" \
    --effective-bpp 2.0 \
    --ppl-seqlen 2048 \
    --ppl-batch-size 1 \
    --ppl-split test \
    --tasks "${TASKS}" \
    --batch-size 1 \
    --max-batch-size 16 \
    --seed 0 \
    --bootstrap-iters 1000 \
    --max-mem-ratio 0.65 \
    --manifest-model
}

if contains_model llama2_7b; then
  if [[ -z "${LLAMA2_TOKENIZER}" || -z "${LLAMA2_QTIP_HF}" ]]; then
    echo "LLAMA2_TOKENIZER and LLAMA2_QTIP_HF are required for llama2_7b" >&2
    exit 4
  fi
  run_eval llama2_7b "${LLAMA2_QTIP_HF}" "${LLAMA2_TOKENIZER}" "${RUN_DIR}/llama2_7b/eval" \
    2>&1 | tee -a "${RUN_DIR}/logs/llama2_7b.log"
fi

run_qwen() {
  local label="$1" model="$2"
  if [[ -z "${model}" ]]; then
    echo "Set the model path environment variable for ${label}" >&2
    exit 4
  fi
  local root="${RUN_DIR}/${label}"
  local hess="${root}/hessians"
  local quantized="${root}/quantized"
  local hf="${root}/hf"
  mkdir -p "${root}"

  "${QTIP_PYTHON}" -m experiments.qwen_qtip.input_hessian_qwen3 \
    --qtip-repo "${QTIP_REPO}" \
    --base-model "${model}" \
    --token-cache "${CALIBRATION_CACHE}" \
    --save-path "${hess}" \
    --batch-size 2 \
    --large-batch-size 512 \
    --devset-size 8192 \
    --ctx-size 4096 \
    2>&1 | tee -a "${RUN_DIR}/logs/${label}_hessian.log"

  "${QTIP_PYTHON}" -m experiments.qwen_qtip.quantize_finetune_qwen3 \
    --qtip-repo "${QTIP_REPO}" \
    --save-path "${quantized}" \
    --in-hess-path "${hess}" \
    --base-model "${model}" \
    --token-cache "${CALIBRATION_CACHE}" \
    --codebook bitshift \
    --devset-size 384 \
    --ctx-size 4096 \
    --scale-override 0.9 \
    --ft-epochs 5 \
    --td-x 16 \
    --td-y 16 \
    --L 16 \
    --K 2 \
    --V 2 \
    --decode-mode quantlut_sym \
    --tlut-bits 9 \
    2>&1 | tee -a "${RUN_DIR}/logs/${label}_quantize.log"

  "${QTIP_PYTHON}" -m experiments.qwen_qtip.hfize_qwen3 \
    --qtip-repo "${QTIP_REPO}" \
    --quantized-path "${quantized}" \
    --hf-output-path "${hf}" \
    --base-model "${model}" \
    2>&1 | tee -a "${RUN_DIR}/logs/${label}_hfize.log"

  run_eval "${label}" "${hf}" "${model}" "${root}/eval" \
    2>&1 | tee -a "${RUN_DIR}/logs/${label}_eval.log"
}

contains_model qwen3_4b && run_qwen qwen3_4b "${QWEN3_4B_MODEL}"
contains_model qwen3_8b && run_qwen qwen3_8b "${QWEN3_8B_MODEL}"
contains_model qwen3_14b && run_qwen qwen3_14b "${QWEN3_14B_MODEL}"
contains_model qwen3_32b && run_qwen qwen3_32b "${QWEN3_32B_MODEL}"

"${QTIP_PYTHON}" - "${RUN_DIR}" <<'PY'
import json, pathlib, sys, time
root = pathlib.Path(sys.argv[1])
models = {}
for label in ("llama2_7b", "qwen3_4b", "qwen3_8b", "qwen3_14b", "qwen3_32b"):
    summary = root / label / "eval" / "summary.json"
    if summary.is_file():
        models[label] = str(summary)
result = {
    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    "experiment": "target_qtip_2bit_formal_matrix",
    "qwen_variant": "official_layerwise_qtip_without_e2e_finetune",
    "models": models,
    "completed": len(models) == 5,
}
(root / "matrix_summary.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
PY
