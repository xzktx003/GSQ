#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Paper-scale GSQ data protocol for a one-layer feasibility and quality gate.
# The three cache ranges are disjoint and exactly consume the canonical
# 4736x4096 FineWeb-Edu token cache:
#   train [0, 4096), validation [4096, 4224), GPTQ [4224, 4736).
export MODE=gate
export GSQ_OBJECTIVE=staged
export STAGED_JOINT_GROUP_SCALES=1
export SCALE_GROUP_SIZE=160
export SCALE_FINETUNE_MODE=group
export SCALE_FINETUNE_STEPS=0
export BLOCK_POLISH_STEPS=0
export CALIB_SEQUENCES=512
export TRAIN_SEQUENCES=4096
export VALIDATION_SEQUENCES=128
export SEGMENT_LENGTH=0
export TRAIN_BATCH_SIZE=64
export TRAIN_MICROBATCH_SIZE=2
# 4096 / 64 * 10 official epochs = 640 optimizer updates per phase.
export STAGE_STEPS_QK=640
export STAGE_STEPS_VO=640
export STAGE_STEPS_MLP=640
export CUDA_PHYSICAL_DEVICE="${CUDA_PHYSICAL_DEVICE:-6}"
export MIN_FREE_MIB="${MIN_FREE_MIB:-70000}"
export RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)_llama3_8b_gate_staged_jointgroup160_officialgsq4096_128_512_seed0_gpu${CUDA_PHYSICAL_DEVICE}}"

exec bash "${SCRIPT_DIR}/run_llama3_8b_staged_tuning_local.sh"
