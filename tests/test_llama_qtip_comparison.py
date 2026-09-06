from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments.llama_qtip.evaluate_qtip_checkpoint import (
    extract_summary,
    validate_quality_sanity,
)
from experiments.llama_qtip.qtip_manifest_compat import (
    kernel_to_standard_trellis_layout,
    pure_torch_hadamard_transform,
    standard_to_kernel_trellis_layout,
)
from experiments.llama_qtip.protocol import (
    DEFAULT_TASKS,
    build_comparison_summary,
    infer_model_family,
    validate_token_cache_identity,
)


def _task_summary(value: float) -> dict:
    return {
        "tasks": {
            task: {"metric": "acc,none", "value": value}
            for task in DEFAULT_TASKS
        },
        "macro_average": value,
    }


def _vector_results() -> tuple[dict, dict]:
    model = "/models/Meta-Llama-3.1-8B-Instruct"
    ppl = {
        "completed": True,
        "arguments": {
            "model": model,
            "ppl_seqlen": 2048,
            "ppl_split": "test",
        },
        "logical_effective_bpp": 2.019,
        "ppl": 7.4,
    }
    accuracy = {
        "completed": True,
        "arguments": {
            "model": model,
            "tasks": ",".join(DEFAULT_TASKS),
        },
        "evaluation": _task_summary(0.60),
    }
    return ppl, accuracy


def _qtip_results() -> dict:
    return {
        "completed": True,
        "arguments": {
            "hf_path": "relaxml/Llama-3.1-8B-Instruct-QTIP-2Bit",
            "effective_bpp": 2.10,
            "ppl_seqlen": 2048,
            "ppl_split": "test",
            "tasks": ",".join(DEFAULT_TASKS),
        },
        "model": {"base_model": "meta-llama/Meta-Llama-3.1-8B-Instruct"},
        "ppl": {"value": 7.3},
        "evaluation": _task_summary(0.61),
    }


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        (SimpleNamespace(model_type="llama", architectures=[]), "llama"),
        (
            SimpleNamespace(
                model_type="unknown",
                architectures=["LlamaForCausalLM"],
            ),
            "llama",
        ),
        (SimpleNamespace(model_type="qwen3", architectures=[]), "qwen3"),
    ],
)
def test_infer_model_family_supports_llama_and_qwen3(config, expected):
    assert infer_model_family(config) == expected


def test_qtip_evaluator_adds_native_kernel_checkout_to_import_path() -> None:
    root = Path(__file__).resolve().parents[1]
    source = (root / "experiments/llama_qtip/evaluate_qtip_checkpoint.py").read_text()
    assert 'qtip_repo / "qtip-kernels"' in source


def test_infer_model_family_rejects_unsupported_architecture():
    config = SimpleNamespace(model_type="gpt_neox", architectures=["GPTNeoXForCausalLM"])
    with pytest.raises(ValueError, match="Unsupported model architecture"):
        infer_model_family(config)


@pytest.mark.parametrize(
    "config",
    [
        SimpleNamespace(model_type="qwen3_moe", architectures=["Qwen3MoeForCausalLM"]),
        SimpleNamespace(model_type="llama4", architectures=["Llama4ForCausalLM"]),
    ],
)
def test_infer_model_family_rejects_non_dense_variants(config):
    with pytest.raises(ValueError, match="Unsupported model architecture"):
        infer_model_family(config)


def test_token_cache_identity_must_match_selected_model():
    validate_token_cache_identity(
        "sample-10BT|/models/Meta-Llama-3.1-8B-Instruct|len=4096|n=4736",
        "meta-llama/Meta-Llama-3.1-8B-Instruct",
    )
    with pytest.raises(ValueError, match="Token cache model mismatch"):
        validate_token_cache_identity(
            "sample-10BT|/models/Qwen3-0.6B|len=4096|n=4736",
            "/models/Meta-Llama-3.1-8B-Instruct",
        )


def test_comparison_summary_reports_direction_and_rate_gap():
    vector_ppl, vector_accuracy = _vector_results()
    summary = build_comparison_summary(
        vector_ppl,
        vector_accuracy,
        _qtip_results(),
        max_bpp_gap=0.10,
    )

    assert summary["protocol"]["model"] == "meta_llama_3_1_8b_instruct"
    assert summary["protocol"]["tasks"] == list(DEFAULT_TASKS)
    assert summary["rate"]["comparable"] is True
    assert summary["rate"]["absolute_bpp_gap"] == pytest.approx(0.081)
    assert summary["ppl"]["vector_gsq_minus_qtip"] == pytest.approx(0.1)
    assert summary["accuracy"]["vector_gsq_minus_qtip"] == pytest.approx(-0.01)
    assert summary["verdict"] == "qtip_better_on_both_quality_metrics"


def test_comparison_accepts_separator_only_llama2_aliases() -> None:
    vector_ppl, vector_accuracy = _vector_results()
    vector_ppl["arguments"]["model"] = "/models/llama2-7b-hf"
    vector_accuracy["arguments"]["model"] = "/models/llama2-7b-hf"
    qtip = _qtip_results()
    qtip["model"]["base_model"] = "meta-llama/Llama-2-7b-hf"

    summary = build_comparison_summary(vector_ppl, vector_accuracy, qtip)

    assert summary["protocol"]["model"] == "llama2_7b_hf"


def test_comparison_rejects_different_base_models():
    vector_ppl, vector_accuracy = _vector_results()
    qtip = _qtip_results()
    qtip["model"]["base_model"] = "meta-llama/Meta-Llama-3.1-70B-Instruct"

    with pytest.raises(ValueError, match="Base model mismatch"):
        build_comparison_summary(vector_ppl, vector_accuracy, qtip)


def test_comparison_rejects_task_protocol_mismatch():
    vector_ppl, vector_accuracy = _vector_results()
    qtip = _qtip_results()
    qtip["evaluation"]["tasks"].pop("winogrande")

    with pytest.raises(ValueError, match="Task set mismatch"):
        build_comparison_summary(vector_ppl, vector_accuracy, qtip)


def test_comparison_does_not_rank_unmatched_rates():
    vector_ppl, vector_accuracy = _vector_results()
    qtip = _qtip_results()
    qtip["arguments"]["effective_bpp"] = 2.5

    summary = build_comparison_summary(vector_ppl, vector_accuracy, qtip)

    assert summary["rate"]["comparable"] is False
    assert summary["verdict"] == "not_rate_comparable"


def test_qtip_evaluator_uses_the_same_primary_metrics():
    raw = {
        "results": {
            task: {
                ("acc,none" if task in {"lambada_openai", "winogrande"} else "acc_norm,none"): 0.5
            }
            for task in DEFAULT_TASKS
        }
    }

    summary = extract_summary(raw, list(DEFAULT_TASKS))

    assert summary["macro_average"] == pytest.approx(0.5)
    assert set(summary["tasks"]) == set(DEFAULT_TASKS)


def test_qtip_evaluator_accepts_local_tokenizer_for_gated_llama():
    source = Path(
        "experiments/llama_qtip/evaluate_qtip_checkpoint.py"
    ).read_text(encoding="utf-8")

    assert '"--tokenizer-path"' in source
    assert "args.tokenizer_path or base_model" in source


def test_manifest_hadamard_fallback_matches_known_transform_and_is_orthogonal():
    torch = pytest.importorskip("torch")
    values = torch.tensor([[1.0, 2.0, 3.0, 4.0]])

    transformed = pure_torch_hadamard_transform(values, 1.0)
    restored = pure_torch_hadamard_transform(transformed, 0.25)

    assert transformed.tolist() == [[10.0, -2.0, -4.0, 0.0]]
    torch.testing.assert_close(restored, values)


def test_qtip_kernel_trellis_layout_round_trip_is_exact():
    torch = pytest.importorskip("torch")
    output_features = 64
    input_features = 96
    bits_per_weight = 2
    standard = torch.arange(
        (output_features // 16) * (input_features // 16) * 32,
        dtype=torch.int16,
    ).reshape(-1, 32)

    kernel = standard_to_kernel_trellis_layout(
        standard,
        output_features=output_features,
        input_features=input_features,
        bits_per_weight=bits_per_weight,
    )
    restored = kernel_to_standard_trellis_layout(
        kernel,
        output_features=output_features,
        input_features=input_features,
        bits_per_weight=bits_per_weight,
    )

    assert not torch.equal(kernel, standard)
    torch.testing.assert_close(restored, standard, rtol=0, atol=0)


def test_manifest_mode_requires_qtip_cuda_decode_kernel():
    source = Path(
        "experiments/llama_qtip/evaluate_qtip_checkpoint.py"
    ).read_text(encoding="utf-8")

    assert 'runtime_compatibility["qtip_kernels"] != "native_extension"' in source
    assert 'module.mode = "train-fixW"' in source
    assert "module.has_kernel = False" not in source
    assert "install_qtip_manifest_fallbacks" in source
    assert "@torch.no_grad()\ndef evaluate_wikitext2" in source
    assert "@torch.inference_mode()\ndef evaluate_wikitext2" not in source


def test_qtip_quality_sanity_rejects_corrupted_decode():
    with pytest.raises(RuntimeError, match="implausible WikiText2 perplexity"):
        validate_quality_sanity(
            2_209_793.0,
            _task_summary(0.30),
        )


def test_qtip_quality_sanity_accepts_plausible_full_result():
    validate_quality_sanity(7.82, _task_summary(0.61))


def test_llama_qtip_launcher_covers_quantization_and_both_evaluators():
    root = Path(__file__).resolve().parents[1]
    launcher = root / "experiments/llama_qtip/run_llama3_1_8b_comparison_remote14.sh"
    script = launcher.read_text(encoding="utf-8")

    assert "experiments.nowag_d6.run_prefix_vector_gsq" in script
    assert "experiments.llama_qtip.build_llama_token_cache" in script
    assert "experiments.nowag_d6.evaluate_vector_checkpoint" in script
    assert "experiments.remote_runner.evaluate_logical_checkpoint_lm_eval" in script
    assert "experiments.llama_qtip.evaluate_qtip_checkpoint" in script
    assert "experiments.llama_qtip.compare_results" in script
    assert 'PPL_SEQLEN="${PPL_SEQLEN:-2048}"' in script
    assert ",".join(DEFAULT_TASKS) in script
    assert "QTIP_HF_PATH" in script
    assert "HF_TOKEN=" not in script


def test_llama3_8b_vector_launcher_runs_full_quantization_and_evaluation():
    root = Path(__file__).resolve().parents[1]
    launcher = root / "experiments/llama_qtip/run_llama3_8b_vector_gsq_remote14.sh"
    script = launcher.read_text(encoding="utf-8")

    assert "experiments.nowag_d6.run_prefix_vector_gsq" in script
    assert "experiments.nowag_d6.evaluate_vector_checkpoint" in script
    assert "experiments.remote_runner.evaluate_logical_checkpoint_lm_eval" in script
    assert "--max-layers 32" in script
    assert "--gptq-candidates 128" in script
    assert "--gptq-concurrency 7" in script
    assert "--ppl-seqlen 2048" in script
    assert ",".join(DEFAULT_TASKS) in script


def test_llama3_1_staged_vector_launcher_enables_structure_and_scale_phases():
    root = Path(__file__).resolve().parents[1]
    launcher = (
        root
        / "experiments/llama_qtip/run_llama3_1_8b_staged_vector_gsq_remote14.sh"
    )
    script = launcher.read_text(encoding="utf-8")

    assert "experiments.nowag_d6.run_prefix_vector_gsq" in script
    assert '--gsq-objective "${GSQ_OBJECTIVE}"' in script
    assert 'GSQ_OBJECTIVE="${GSQ_OBJECTIVE:-staged}"' in script
    assert '--stage-steps-qk "${STAGE_STEPS_QK}"' in script
    assert '--stage-steps-vo "${STAGE_STEPS_VO}"' in script
    assert '--stage-steps-mlp "${STAGE_STEPS_MLP}"' in script
    assert '--scale-finetune-steps "${SCALE_FINETUNE_STEPS}"' in script
    assert "--use-hidden-cache" in script
    assert "--ppl-seqlen 2048" in script
    assert ",".join(DEFAULT_TASKS) in script
    assert "HF_TOKEN=" not in script


def test_local_staged_tuning_launcher_is_strictly_single_gpu() -> None:
    root = Path(__file__).resolve().parents[1]
    launcher = (
        root / "experiments/llama_qtip/run_llama3_8b_staged_tuning_local.sh"
    )
    script = launcher.read_text(encoding="utf-8")

    assert 'export CUDA_VISIBLE_DEVICES="${CUDA_PHYSICAL_DEVICE}"' in script
    assert "--device cuda:0" in script
    assert '--gsq-objective "${GSQ_OBJECTIVE}"' in script
    assert '--train-segment-length "${SEGMENT_LENGTH}"' in script
    assert '--validation-segment-length "${SEGMENT_LENGTH}"' in script
    assert '--stage-steps-qk "${STAGE_STEPS_QK}"' in script
    assert '--scale-finetune-steps "${SCALE_FINETUNE_STEPS}"' in script
    assert '--block-polish-steps "${BLOCK_POLISH_STEPS}"' in script
    assert "experiments.nowag_d6.evaluate_vector_checkpoint" in script
    assert "experiments.remote_runner.evaluate_logical_checkpoint_lm_eval" in script
    assert "CUDA_VISIBLE_DEVICES=0,1" not in script
    assert "HF_TOKEN=" not in script
