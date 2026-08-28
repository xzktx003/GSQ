from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "experiments/llama_qtip/run_llama3_8b_group_scale_interpolation_selection_local.sh"


def test_interpolation_pipeline_uses_internal_selection_only() -> None:
    text = SCRIPT.read_text(encoding="utf-8")
    assert 'MIN_FREE_MIB="${MIN_FREE_MIB:-20000}"' in text
    assert 'nvidia-smi -i "${CUDA_PHYSICAL_DEVICE}"' in text
    assert "experiments.nowag_d6.interpolate_group_scale_checkpoints" in text
    assert '"alpha025:0.25"' in text
    assert '"alpha050:0.50"' in text
    assert '"alpha075:0.75"' in text
    assert "experiments.nowag_d6.evaluate_task_training_checkpoint" in text
    assert "--selection-per-task 64" in text
    assert "--selection-seed 991" in text
    assert "--ppl-split validation" in text
    assert "evaluate_logical_checkpoint_lm_eval" not in text
    assert "--ppl-split test" not in text
