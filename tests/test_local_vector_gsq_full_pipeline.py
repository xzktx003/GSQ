from pathlib import Path

import pytest

from experiments.nowag_d6.evaluate_logical_checkpoint_evalscope import (
    build_evalscope_dataset_args,
    json_default,
    parse_evalscope_datasets,
)


def test_evalscope_dataset_contract_is_zero_shot_and_covers_arc_subsets() -> None:
    datasets = parse_evalscope_datasets("arc,hellaswag,piqa,winogrande")
    dataset_args = build_evalscope_dataset_args(datasets)

    assert datasets == ["arc", "hellaswag", "piqa", "winogrande"]
    assert dataset_args["arc"] == {
        "few_shot_num": 0,
        "subset_list": ["ARC-Easy", "ARC-Challenge"],
    }
    assert all(args["few_shot_num"] == 0 for args in dataset_args.values())


def test_evalscope_dataset_contract_rejects_unsupported_lambada() -> None:
    with pytest.raises(ValueError, match="not supported by EvalScope native"):
        parse_evalscope_datasets("arc,lambada")


def test_evalscope_report_is_serialized_as_structured_data() -> None:
    class FakeReport:
        def to_dict(self) -> dict[str, object]:
            return {"dataset_name": "arc", "score": 0.5}

    assert json_default(FakeReport()) == {"dataset_name": "arc", "score": 0.5}


def test_local_full_pipeline_runs_gsq_ppl_evalscope_and_lm_eval() -> None:
    project_root = Path(__file__).resolve().parents[1]
    script = (
        project_root
        / "experiments/performance/run_vector_gsq_local_full_eval.sh"
    ).read_text(encoding="utf-8")

    assert 'GPTQ_CONCURRENCY="${GPTQ_CONCURRENCY:-7}"' in script
    assert 'GPTQ_CANDIDATES="${GPTQ_CANDIDATES:-128}"' in script
    assert '--stage gsq' in script
    assert '--gptq-concurrency "${GPTQ_CONCURRENCY}"' in script
    assert '--gptq-candidates "${GPTQ_CANDIDATES}"' in script
    assert "experiments.nowag_d6.evaluate_vector_checkpoint" in script
    assert "experiments.nowag_d6.evaluate_logical_checkpoint_evalscope" in script
    assert "experiments.remote_runner.evaluate_logical_checkpoint_lm_eval" in script
    assert '--ppl-seqlen 2048' in script
    assert '--datasets "arc,hellaswag,piqa,winogrande"' in script
    assert "arc_challenge,arc_easy,hellaswag,lambada_openai,piqa,winogrande" in script
