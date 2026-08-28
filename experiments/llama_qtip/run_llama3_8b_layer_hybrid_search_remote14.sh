#!/usr/bin/env bash
set -euo pipefail

# Core layer-hybrid launcher. Its defaults target 10.30.0.14, while the local
# wrapper overrides every host-specific path and selects a local physical GPU.
# No credentials are embedded in either launcher.
REMOTE_ROOT="${REMOTE_ROOT:-/data01/user/xuzk/stom_remote}"
PROJECT_ROOT="${PROJECT_ROOT:-${REMOTE_ROOT}/code/GSQ_nowag_d1_20260716_015355}"
PYTHON="${PYTHON:-${REMOTE_ROOT}/venv/bin/python}"
LLAMA_MODEL="${LLAMA_MODEL:-${REMOTE_ROOT}/models/Meta-Llama-3-8B/LLM-Research/Meta-Llama-3-8B}"
NEW_CHECKPOINT="${NEW_CHECKPOINT:-${PROJECT_ROOT}/experiments/results/local_staged_tuning/20260821_010925_llama3_8b_full_dense_teacher_staged_group160_seed0_gpu1/checkpoint.pt}"
OLD_CHECKPOINT="${OLD_CHECKPOINT:-${PROJECT_ROOT}/experiments/results/20260820_011436_llama3_8b_d6_gptqtop128_gsqk8_s400_full32_gpu0_c7/checkpoint.pt}"
CUDA_PHYSICAL_DEVICE="${CUDA_PHYSICAL_DEVICE:-1}"

if [[ ! "${CUDA_PHYSICAL_DEVICE}" =~ ^[0-9]+$ ]]; then
  echo "CUDA_PHYSICAL_DEVICE must be a non-negative integer" >&2
  exit 2
fi
export CUDA_VISIBLE_DEVICES="${CUDA_PHYSICAL_DEVICE}"

for required_path in "${PROJECT_ROOT}" "${PYTHON}" "${LLAMA_MODEL}" "${NEW_CHECKPOINT}" "${OLD_CHECKPOINT}"; do
  if [[ ! -e "${required_path}" ]]; then
    echo "Required path does not exist: ${required_path}" >&2
    exit 2
  fi
done

RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)_llama3_8b_group160_layer_hybrid_search_gpu${CUDA_PHYSICAL_DEVICE}}"
RESULT_ROOT="${RESULT_ROOT:-${PROJECT_ROOT}/experiments/results}"
RESULT_DIR="${RESULT_ROOT}/${RUN_ID}"
TASKS="arc_challenge,arc_easy,hellaswag,lambada_openai,piqa,winogrande"
CANDIDATES=(
  "early_rollback:0-3"
  "late_rollback:28-31"
  "edge_rollback:0-3,28-31"
)

mkdir -p "${RESULT_DIR}"
cd "${PROJECT_ROOT}"

for candidate in "${CANDIDATES[@]}"; do
  name="${candidate%%:*}"
  donor_layers="${candidate#*:}"
  candidate_dir="${RESULT_DIR}/${name}"
  checkpoint="${candidate_dir}/checkpoint.pt"
  mkdir -p "${candidate_dir}/lm_eval"

  "${PYTHON}" -m experiments.nowag_d6.compose_logical_checkpoints \
    --base "${NEW_CHECKPOINT}" \
    --donor "${OLD_CHECKPOINT}" \
    --donor-layers "${donor_layers}" \
    --base-label "dense_teacher_group160" \
    --donor-label "original_vector_gsq" \
    --trusted-checkpoints \
    --output "${checkpoint}" \
    2>&1 | tee "${candidate_dir}/compose.log"

  "${PYTHON}" -m experiments.nowag_d6.evaluate_vector_checkpoint \
    --model "${LLAMA_MODEL}" \
    --checkpoint "${checkpoint}" \
    --trusted-checkpoint \
    --output "${candidate_dir}/ppl.json" \
    --device cuda:0 \
    --ppl-seqlen 2048 \
    --ppl-batch-size 1 \
    --ppl-split test \
    2>&1 | tee "${candidate_dir}/ppl.log"

  "${PYTHON}" -m experiments.remote_runner.evaluate_logical_checkpoint_lm_eval \
    --model "${LLAMA_MODEL}" \
    --checkpoint "${checkpoint}" \
    --trusted-checkpoint \
    --output-dir "${candidate_dir}/lm_eval" \
    --device cuda:0 \
    --batch-size 1 \
    --tasks "${TASKS}" \
    2>&1 | tee "${candidate_dir}/lm_eval.log"
done

echo "Completed layer-hybrid search: ${RESULT_DIR}"
