#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Method ablation at one fixed rate.  This is deliberately not a group-size
# search: both runs use group160 (2.1207557091 logical bpp).  The first isolates
# the official-GSQ dense-teacher correction; the second adds an all-seven-Linear
# dense block refinement that jointly updates assignments and deployable scales.
export MODE=gate
export GSQ_OBJECTIVE=staged
export STAGED_JOINT_GROUP_SCALES=1
export SCALE_GROUP_SIZE=160
export SCALE_FINETUNE_MODE=group
export SCALE_FINETUNE_STEPS=0
export STAGE_STEPS_QK=1280
export STAGE_STEPS_VO=1280
export STAGE_STEPS_MLP=1280
export CUDA_PHYSICAL_DEVICE="${CUDA_PHYSICAL_DEVICE:-1}"
export MIN_FREE_MIB="${MIN_FREE_MIB:-45000}"

BASE_RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)_llama3_8b_dense_teacher_group160_seed0_gpu${CUDA_PHYSICAL_DEVICE}}"

BLOCK_POLISH_STEPS=0 \
RUN_ID="${BASE_RUN_ID}_staged" \
bash "${SCRIPT_DIR}/run_llama3_8b_staged_tuning_local.sh"

# 64 segmented training samples / epoch and 20 epochs match the original GSQ
# training horizon.  The value is fixed by that protocol, not selected by sweep.
BLOCK_POLISH_STEPS=1280 \
RUN_ID="${BASE_RUN_ID}_jointrefine20e" \
bash "${SCRIPT_DIR}/run_llama3_8b_staged_tuning_local.sh"
