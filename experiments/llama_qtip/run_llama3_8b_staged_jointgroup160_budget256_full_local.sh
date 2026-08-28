#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export MODE=full
export GSQ_OBJECTIVE=staged
export STAGED_JOINT_GROUP_SCALES=1
export SCALE_GROUP_SIZE=160
export SCALE_FINETUNE_MODE=group
export SCALE_FINETUNE_STEPS=0
export BLOCK_POLISH_STEPS=0
export STAGE_STEPS_QK=1280
export STAGE_STEPS_VO=1280
export STAGE_STEPS_MLP=1280
export CALIB_SEQUENCES=256
export TRAIN_SEQUENCES=32
export VALIDATION_SEQUENCES=32
export CUDA_PHYSICAL_DEVICE="${CUDA_PHYSICAL_DEVICE:-7}"
export MIN_FREE_MIB="${MIN_FREE_MIB:-45000}"
export RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)_llama3_8b_full_staged_jointgroup160_budget256_seed0_gpu${CUDA_PHYSICAL_DEVICE}}"

exec bash "${SCRIPT_DIR}/run_llama3_8b_staged_tuning_local.sh"
