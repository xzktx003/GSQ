from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "experiments/llama_qtip/run_llama3_8b_task_group_scale_calibration_local.sh"
TEXT_GUARD_SCRIPT = ROOT / "experiments/llama_qtip/run_llama3_8b_task_group_scale_textguard_local.sh"
MATCHED_SCRIPT = (
    ROOT
    / "experiments/llama_qtip/run_llama3_1_8b_matched_task_group_scale_local.sh"
)
JOINT_SCRIPT = (
    ROOT / "experiments/llama_qtip/run_llama3_1_8b_joint_scale_assignment_local.sh"
)


def test_local_task_group_scale_pipeline_is_rate_fixed_and_runs_full_evaluation() -> None:
    text = SCRIPT.read_text(encoding="utf-8")
    assert 'CUDA_PHYSICAL_DEVICE="${CUDA_PHYSICAL_DEVICE:-0}"' in text
    assert 'MIN_FREE_MIB="${MIN_FREE_MIB:-48000}"' in text
    assert 'nvidia-smi -i "${CUDA_PHYSICAL_DEVICE}"' in text
    assert "experiments.nowag_d6.calibrate_task_group_scales" in text
    assert 'CALIBRATION_LAYERS="${CALIBRATION_LAYERS:-28 29 30 31}"' in text
    assert '--layers "${CALIBRATION_LAYER_IDS[@]}"' in text
    assert 'TRAIN_PER_TASK="${TRAIN_PER_TASK:-8}"' in text
    assert 'VALIDATION_PER_TASK="${VALIDATION_PER_TASK:-4}"' in text
    assert 'AUDIT_PER_TASK="${AUDIT_PER_TASK:-4}"' in text
    assert "--teacher-kl-weight 0.25" in text
    assert "--max-log-delta 0.08" in text
    assert "--ppl-seqlen 2048" in text
    assert "arc_challenge,arc_easy,hellaswag,lambada_openai,piqa,winogrande" in text
    assert "experiments.remote_runner.evaluate_logical_checkpoint_lm_eval" in text


def test_text_guard_pipeline_uses_disjoint_unseen_rows_and_reuses_full_evaluation() -> None:
    core = SCRIPT.read_text(encoding="utf-8")
    wrapper = TEXT_GUARD_SCRIPT.read_text(encoding="utf-8")
    assert "--text-token-cache" in core
    assert "--text-train-rows 4400 4401 4402 4403" in core
    assert "--text-validation-rows 4410 4411" in core
    assert "--text-audit-rows 4420 4421" in core
    assert "--text-sequence-length 256" in core
    assert "--text-teacher-topk 32" in core
    assert "--text-guard-weight 1.0" in core
    assert "--text-max-relative-regression 0.001" in core
    assert "llama3_8b_4736x4096.pt" in wrapper
    assert "local_task_group_scale_textguard" in wrapper
    assert 'exec bash "${SCRIPT_DIR}/run_llama3_8b_task_group_scale_calibration_local.sh"' in wrapper


def test_balanced_text_guard_profile_expands_task_splits_and_reduces_guard_weight() -> None:
    core = SCRIPT.read_text(encoding="utf-8")
    wrapper = (
        ROOT
        / "experiments/llama_qtip/run_llama3_8b_task_group_scale_textguard_balanced_local.sh"
    ).read_text(encoding="utf-8")
    assert 'TEXT_GUARD_PROFILE="${TEXT_GUARD_PROFILE:-small}"' in core
    assert '"balanced")' in core
    assert "TRAIN_PER_TASK=32" in core
    assert "VALIDATION_PER_TASK=32" in core
    assert "AUDIT_PER_TASK=32" in core
    assert "TEXT_GUARD_WEIGHT=0.25" in core
    assert "--text-train-rows 4400 4401 4402 4403 4404 4405 4406 4407" in core
    assert "--text-validation-rows 4410 4411 4412 4413" in core
    assert "--text-audit-rows 4420 4421 4422 4423" in core
    assert "TEXT_GUARD_PROFILE=balanced" in wrapper
    assert 'exec bash "${SCRIPT_DIR}/run_llama3_8b_task_group_scale_textguard_local.sh"' in wrapper


def test_matched_llama3_1_group_scale_uses_assignment_data_and_eval_contract() -> None:
    core = SCRIPT.read_text(encoding="utf-8")
    wrapper = MATCHED_SCRIPT.read_text(encoding="utf-8")

    assert '"matched")' in core
    assert "TRAIN_PER_TASK=512" in core
    assert "VALIDATION_PER_TASK=256" in core
    assert "AUDIT_PER_TASK=256" in core
    assert "TEXT_TRAIN_START=0" in core
    assert "TEXT_TRAIN_COUNT=4096" in core
    assert "TEXT_VALIDATION_START=4736" in core
    assert "TEXT_VALIDATION_COUNT=128" in core
    assert "TEXT_AUDIT_START=4864" in core
    assert "TEXT_AUDIT_COUNT=512" in core
    assert "TEXT_SEQUENCE_LENGTH=4096" in core
    assert '--task-split-offset "${TASK_SPLIT_OFFSET}"' in core
    assert '--selection-min-relative-loss-improvement 0.005' in core
    assert '--selection-max-macro-regression 0.01' in core
    assert '--selection-max-per-task-loss-regression 0.005' in core
    assert 'echo "calibration_started" > "${RESULT_DIR}/pipeline.status"' in core
    assert 'echo "ppl_started" > "${RESULT_DIR}/pipeline.status"' in core
    assert 'echo "lm_eval_started" > "${RESULT_DIR}/pipeline.status"' in core
    assert 'echo "completed" > "${RESULT_DIR}/pipeline.status"' in core

    assert "Meta-Llama-3.1-8B-Instruct" in wrapper
    assert "llama3_1_8b_fineweb4736_c4guard640_5376x4096.pt" in wrapper
    assert "20260825_110807_llama3_1_8b_matched_vector_assignment_gpu2_vector_official4096_128_512" in wrapper
    assert "TEXT_GUARD_PROFILE=matched" in wrapper
    assert "local_matched_task_group_scale" in wrapper
    assert 'exec bash "${SCRIPT_DIR}/run_llama3_8b_task_group_scale_calibration_local.sh"' in wrapper


def test_joint_scale_assignment_uses_one_new_final_audit_and_one_gpu() -> None:
    core = (
        ROOT
        / "experiments/llama_qtip/run_llama3_8b_task_local_assignment_textguard_local.sh"
    ).read_text(encoding="utf-8")
    joint = JOINT_SCRIPT.read_text(encoding="utf-8")
    assert 'TRAIN_GROUP_SCALES="${TRAIN_GROUP_SCALES:-0}"' in core
    assert '--task-audit-offset "${TASK_AUDIT_OFFSET}"' in core
    assert "--train-group-scales" in core
    assert "--scale-learning-rate 0.002" in core
    assert "--scale-l2-weight 0.0001" in core
    assert "--max-log-scale-delta 0.08" in core
    assert "llama3_1_8b_fineweb4736_c4guard704_5440x4096.pt" in joint
    assert "TASK_TRAIN_PER_TASK=512" in joint
    assert "TASK_VALIDATION_PER_TASK=256" in joint
    assert "TASK_AUDIT_PER_TASK=64" in joint
    assert "TASK_AUDIT_OFFSET=1024" in joint
    assert "TEXT_AUDIT_START=5376" in joint
    assert "TEXT_AUDIT_COUNT=64" in joint
    assert "TRAIN_GROUP_SCALES=1" in joint
    assert 'CUDA_PHYSICAL_DEVICE="${CUDA_PHYSICAL_DEVICE:-2}"' in joint
    assert "RUN_FORMAL_EVAL=1" in joint
    assert 'exec bash "${SCRIPT_DIR}/run_llama3_8b_task_local_assignment_textguard_local.sh"' in joint
