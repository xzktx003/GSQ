#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Resume the interrupted paper-scale run from its last atomically committed
# logical layer. Dense staged teachers are recomputed per microbatch to keep
# host memory well below the original whole-dataset target-cache peak.
export MODE=full
export RESUME=1
export STREAM_DENSE_TARGETS=1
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
export STAGE_STEPS_QK=640
export STAGE_STEPS_VO=640
export STAGE_STEPS_MLP=640
export CUDA_PHYSICAL_DEVICE="${CUDA_PHYSICAL_DEVICE:-1}"
export MIN_FREE_MIB="${MIN_FREE_MIB:-70000}"
export MIN_AVAILABLE_RAM_GIB="${MIN_AVAILABLE_RAM_GIB:-300}"
export RUN_ID="20260821_215000_llama3_8b_full_staged_jointgroup160_officialgsq4096_128_512_seed0_gpu1"

exec bash "${SCRIPT_DIR}/run_llama3_8b_staged_tuning_local.sh"
