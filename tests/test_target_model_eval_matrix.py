from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "experiments/performance/run_target_vector_gsq_eval_matrix_local.sh"


def test_target_matrix_runs_only_missing_formal_metrics_on_one_gpu() -> None:
    source = SCRIPT.read_text(encoding="utf-8")

    assert 'export CUDA_VISIBLE_DEVICES="${PHYSICAL_GPU}"' in source
    assert "CUDA_VISIBLE_DEVICES=0,1" not in source
    assert "evaluate_logical_checkpoint_lm_eval" in source
    assert "evaluate_vector_checkpoint" in source
    assert "--ppl-seqlen 2048" in source
    assert "arc_challenge,arc_easy,hellaswag,lambada_openai,piqa,winogrande" in source
    assert "--limit" not in source
    assert "--trusted-checkpoint" in source


def test_target_matrix_covers_all_requested_models_without_requantizing() -> None:
    source = SCRIPT.read_text(encoding="utf-8")

    for label in ("qwen3_4b", "qwen3_8b", "qwen3_14b", "qwen3_32b"):
        assert label in source
    assert "llama2_7b" in source
    assert "run_prefix_vector_gsq" not in source
    assert "QWEN3_4B_EXPECTED_LAYERS=36" in source
    assert "QWEN3_32B_EXPECTED_LAYERS=64" in source
    for label in ("4B", "8B", "14B", "32B"):
        assert f'QWEN3_{label}_CHECKPOINT="${{QWEN3_{label}_CHECKPOINT:-}}"' in source


def test_target_matrix_has_gpu_memory_and_model_identity_gates() -> None:
    source = SCRIPT.read_text(encoding="utf-8")

    assert "/data01/" not in source
    assert 'PYTHON_BIN="${PYTHON_BIN:-python}"' in source
    assert "Set PHYSICAL_GPU" in source
    assert "MIN_FREE_MEMORY_MIB" in source
    assert "nvidia-smi" in source
    assert "num_hidden_layers" in source
    assert "hidden_size" in source
    assert 'RUN_DIR="${RUN_DIR:-' in source
