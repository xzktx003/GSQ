from __future__ import annotations

from pathlib import Path

import pytest
import torch

from experiments.nowag_d6.compose_logical_checkpoints import (
    compose_logical_checkpoints,
    parse_layer_spec,
)


def _state(value: int) -> dict[str, torch.Tensor | int]:
    return {
        "assignments": torch.tensor([[value]], dtype=torch.int64),
        "codebook": torch.tensor([[float(value)]], dtype=torch.float16),
        "assignment_bits": 2,
    }


def _checkpoint(offset: int) -> dict[str, object]:
    return {
        "layers": {
            str(layer): {"linear": _state(offset + layer)}
            for layer in range(4)
        },
        "source": f"checkpoint-{offset}",
    }


def test_parse_layer_spec_supports_ranges_and_deduplicates() -> None:
    assert parse_layer_spec("0-2,2,5,7-8") == {0, 1, 2, 5, 7, 8}


@pytest.mark.parametrize("spec", ["", "2-1", "-1", "1-a"])
def test_parse_layer_spec_rejects_ambiguous_values(spec: str) -> None:
    with pytest.raises(ValueError):
        parse_layer_spec(spec)


def test_compose_replaces_only_requested_layers_and_records_provenance() -> None:
    base = _checkpoint(10)
    donor = _checkpoint(20)

    composed = compose_logical_checkpoints(
        base,
        donor,
        donor_layers={0, 3},
        base_label="new-group160",
        donor_label="old-vector-gsq",
    )

    assert composed["layers"]["0"]["linear"]["assignments"].item() == 20
    assert composed["layers"]["1"]["linear"]["assignments"].item() == 11
    assert composed["layers"]["2"]["linear"]["assignments"].item() == 12
    assert composed["layers"]["3"]["linear"]["assignments"].item() == 23
    assert composed["composition"]["donor_layers"] == [0, 3]
    assert composed["composition"]["base_label"] == "new-group160"
    assert composed["composition"]["donor_label"] == "old-vector-gsq"


def test_compose_rejects_incompatible_linear_coverage() -> None:
    base = _checkpoint(10)
    donor = _checkpoint(20)
    donor["layers"]["2"] = {"different_linear": _state(22)}

    with pytest.raises(ValueError, match="Linear coverage mismatch"):
        compose_logical_checkpoints(base, donor, donor_layers={2})


def test_compose_rejects_unknown_donor_layer() -> None:
    with pytest.raises(ValueError, match="outside checkpoint coverage"):
        compose_logical_checkpoints(
            _checkpoint(10),
            _checkpoint(20),
            donor_layers={4},
        )


def test_remote_hybrid_search_preregisters_three_candidates_and_full_eval() -> None:
    project_root = Path(__file__).resolve().parents[1]
    script = (
        project_root
        / "experiments/llama_qtip/run_llama3_8b_layer_hybrid_search_remote14.sh"
    ).read_text(encoding="utf-8")

    assert 'CUDA_PHYSICAL_DEVICE="${CUDA_PHYSICAL_DEVICE:-1}"' in script
    assert '"early_rollback:0-3"' in script
    assert '"late_rollback:28-31"' in script
    assert '"edge_rollback:0-3,28-31"' in script
    assert "experiments.nowag_d6.compose_logical_checkpoints" in script
    assert "experiments.nowag_d6.evaluate_vector_checkpoint" in script
    assert "experiments.remote_runner.evaluate_logical_checkpoint_lm_eval" in script
    assert '--ppl-seqlen 2048' in script
    assert "arc_challenge,arc_easy,hellaswag,lambada_openai,piqa,winogrande" in script


def test_local_hybrid_search_checks_free_memory_and_runs_full_eval() -> None:
    project_root = Path(__file__).resolve().parents[1]
    script = (
        project_root
        / "experiments/llama_qtip/run_llama3_8b_layer_hybrid_search_local.sh"
    ).read_text(encoding="utf-8")

    assert 'CUDA_PHYSICAL_DEVICE="${CUDA_PHYSICAL_DEVICE:-0}"' in script
    assert 'MIN_FREE_MIB="${MIN_FREE_MIB:-20000}"' in script
    assert 'nvidia-smi -i "${CUDA_PHYSICAL_DEVICE}"' in script
    assert 'RESULT_ROOT="${RESULT_ROOT:-${PROJECT_ROOT}/experiments/results/local_layer_hybrid_search}"' in script
    assert 'exec bash "${SCRIPT_DIR}/run_llama3_8b_layer_hybrid_search_remote14.sh"' in script
