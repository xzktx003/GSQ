#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
RESULT_ROOT="${RESULT_ROOT:-${PROJECT_ROOT}/experiments/results/local_target_matrix}"
RUN_STAMP="${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}"
RUN_DIR="${RUN_DIR:-${RESULT_ROOT}/${RUN_STAMP}_vector_gsq_missing_formal_eval}"
PYTHON_BIN="${PYTHON_BIN:-python}"
PHYSICAL_GPU="${PHYSICAL_GPU:-}"
MIN_FREE_MEMORY_MIB="${MIN_FREE_MEMORY_MIB:-78000}"

QWEN3_4B_MODEL="${QWEN3_4B_MODEL:-}"
QWEN3_8B_MODEL="${QWEN3_8B_MODEL:-}"
QWEN3_14B_MODEL="${QWEN3_14B_MODEL:-}"
QWEN3_32B_MODEL="${QWEN3_32B_MODEL:-}"

QWEN3_4B_CHECKPOINT="${QWEN3_4B_CHECKPOINT:-}"
QWEN3_8B_CHECKPOINT="${QWEN3_8B_CHECKPOINT:-}"
QWEN3_14B_CHECKPOINT="${QWEN3_14B_CHECKPOINT:-}"
QWEN3_32B_CHECKPOINT="${QWEN3_32B_CHECKPOINT:-}"
LLAMA2_7B_SUMMARY="${LLAMA2_7B_SUMMARY:-${PROJECT_ROOT}/experiments/results/20260820_070112_llama2_7b_llama3_8b_vector_gsq_formal_summary.json}"

QWEN3_4B_EXPECTED_LAYERS=36
QWEN3_8B_EXPECTED_LAYERS=36
QWEN3_14B_EXPECTED_LAYERS=40
QWEN3_32B_EXPECTED_LAYERS=64

export CUDA_VISIBLE_DEVICES="${PHYSICAL_GPU}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1 && [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "Python executable not found: ${PYTHON_BIN}" >&2
  exit 2
fi
if [[ ! "${PHYSICAL_GPU}" =~ ^[0-9]+$ ]]; then
  echo "Set PHYSICAL_GPU to the single physical GPU index" >&2
  exit 2
fi

mkdir -p "${RUN_DIR}"
cd "${PROJECT_ROOT}"

gpu_free_mib() {
  nvidia-smi --id="${PHYSICAL_GPU}" \
    --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' '
}

require_free_gpu() {
  local free_mib
  free_mib="$(gpu_free_mib)"
  if (( free_mib < MIN_FREE_MEMORY_MIB )); then
    echo "GPU ${PHYSICAL_GPU} has ${free_mib} MiB free; require ${MIN_FREE_MEMORY_MIB} MiB" >&2
    exit 3
  fi
}

verify_model_identity() {
  local model_path="$1"
  local expected_layers="$2"
  local expected_hidden="$3"
  "${PYTHON_BIN}" - "${model_path}" "${expected_layers}" "${expected_hidden}" <<'PY'
import sys
from pathlib import Path
from transformers import AutoConfig

path = Path(sys.argv[1])
if not path.is_dir():
    raise FileNotFoundError(path)
config = AutoConfig.from_pretrained(path, local_files_only=True)
expected_layers = int(sys.argv[2])
expected_hidden = int(sys.argv[3])
actual = (config.model_type, config.num_hidden_layers, config.hidden_size)
expected = ("qwen3", expected_layers, expected_hidden)
if actual != expected:
    raise ValueError(f"Model identity mismatch for {path}: {actual} != {expected}")
weight_files = list(path.glob("*.safetensors")) + list(path.glob("*.bin"))
if not weight_files:
    raise FileNotFoundError(f"No model weight shards found under {path}")
print(f"MODEL_OK {path} layers={expected_layers} hidden={expected_hidden}")
PY
}

result_completed() {
  local path="$1"
  [[ -f "${path}" ]] && jq -e '.completed == true' "${path}" >/dev/null 2>&1
}

run_accuracy() {
  local label="$1"
  local model_path="$2"
  local checkpoint="$3"
  local expected_layers="$4"
  local expected_hidden="$5"
  local output_dir="${RUN_DIR}/${label}/lm_eval"
  local summary="${output_dir}/summary.json"
  if result_completed "${summary}"; then
    echo "SKIP completed ${label} accuracy: ${summary}"
    return
  fi
  verify_model_identity "${model_path}" "${expected_layers}" "${expected_hidden}"
  [[ -f "${checkpoint}" ]] || { echo "Checkpoint missing: ${checkpoint}" >&2; exit 2; }
  require_free_gpu
  mkdir -p "${output_dir}"
  "${PYTHON_BIN}" -m experiments.remote_runner.evaluate_logical_checkpoint_lm_eval \
    --model "${model_path}" \
    --checkpoint "${checkpoint}" \
    --output-dir "${output_dir}" \
    --device cuda:0 \
    --batch-size 1 \
    --max-batch-size 1 \
    --tasks arc_challenge,arc_easy,hellaswag,lambada_openai,piqa,winogrande \
    --seed 0 \
    --bootstrap-iters 1000 \
    --trusted-checkpoint \
    2>&1 | tee "${RUN_DIR}/${label}/lm_eval.log"
}

run_ppl() {
  local label="$1"
  local model_path="$2"
  local checkpoint="$3"
  local expected_layers="$4"
  local expected_hidden="$5"
  local output_dir="${RUN_DIR}/${label}"
  local output="${output_dir}/wikitext2_test_ppl.json"
  if result_completed "${output}"; then
    echo "SKIP completed ${label} PPL: ${output}"
    return
  fi
  verify_model_identity "${model_path}" "${expected_layers}" "${expected_hidden}"
  [[ -f "${checkpoint}" ]] || { echo "Checkpoint missing: ${checkpoint}" >&2; exit 2; }
  require_free_gpu
  mkdir -p "${output_dir}"
  "${PYTHON_BIN}" -m experiments.nowag_d6.evaluate_vector_checkpoint \
    --model "${model_path}" \
    --checkpoint "${checkpoint}" \
    --output "${output}" \
    --device cuda:0 \
    --ppl-seqlen 2048 \
    --ppl-batch-size 1 \
    --ppl-split test \
    --trusted-checkpoint \
    2>&1 | tee "${output_dir}/ppl.log"
}

# Existing LLaMA-2-7B evidence already contains full PPL and all six tasks.
if [[ ! -f "${LLAMA2_7B_SUMMARY}" ]]; then
  echo "llama2_7b formal summary missing: ${LLAMA2_7B_SUMMARY}" >&2
  exit 2
fi

# Small-to-large ordering keeps early formal results even if 32B needs recovery.
run_accuracy qwen3_8b "${QWEN3_8B_MODEL}" "${QWEN3_8B_CHECKPOINT}" "${QWEN3_8B_EXPECTED_LAYERS}" 4096
run_accuracy qwen3_14b "${QWEN3_14B_MODEL}" "${QWEN3_14B_CHECKPOINT}" "${QWEN3_14B_EXPECTED_LAYERS}" 5120
run_ppl qwen3_32b "${QWEN3_32B_MODEL}" "${QWEN3_32B_CHECKPOINT}" "${QWEN3_32B_EXPECTED_LAYERS}" 5120
run_accuracy qwen3_32b "${QWEN3_32B_MODEL}" "${QWEN3_32B_CHECKPOINT}" "${QWEN3_32B_EXPECTED_LAYERS}" 5120
run_accuracy qwen3_4b "${QWEN3_4B_MODEL}" "${QWEN3_4B_CHECKPOINT}" "${QWEN3_4B_EXPECTED_LAYERS}" 2560

"${PYTHON_BIN}" - "${RUN_DIR}" "${LLAMA2_7B_SUMMARY}" <<'PY'
import json
import sys
from pathlib import Path

run_dir = Path(sys.argv[1])
llama_summary = Path(sys.argv[2])
payload = {
    "completed": True,
    "run_dir": str(run_dir),
    "models": {
        "qwen3_4b": str(run_dir / "qwen3_4b/lm_eval/summary.json"),
        "qwen3_8b": str(run_dir / "qwen3_8b/lm_eval/summary.json"),
        "qwen3_14b": str(run_dir / "qwen3_14b/lm_eval/summary.json"),
        "qwen3_32b_ppl": str(run_dir / "qwen3_32b/wikitext2_test_ppl.json"),
        "qwen3_32b_accuracy": str(run_dir / "qwen3_32b/lm_eval/summary.json"),
        "llama2_7b": str(llama_summary),
    },
}
for path in payload["models"].values():
    if not Path(path).is_file():
        raise FileNotFoundError(path)
(run_dir / "matrix_summary.json").write_text(
    json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
)
print(json.dumps(payload, indent=2, ensure_ascii=False))
PY
