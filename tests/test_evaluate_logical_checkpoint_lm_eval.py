import pytest

from experiments.remote_runner.evaluate_logical_checkpoint_lm_eval import (
    extract_paired_samples,
)


def _sample(doc_id, metric, value, suffix=""):
    return {
        "doc_id": doc_id,
        "filter": "none",
        "doc_hash": f"doc-{doc_id}{suffix}",
        "prompt_hash": f"prompt-{doc_id}{suffix}",
        "target_hash": f"target-{doc_id}{suffix}",
        metric: value,
    }


def test_extract_paired_samples_keeps_stable_keys_and_primary_scores():
    raw = {
        "samples": {
            "arc_challenge": [
                _sample(1, "acc_norm", 1.0),
                _sample(0, "acc_norm", 0.0),
            ],
            "lambada_openai": [
                _sample(0, "acc", 1.0),
            ],
        }
    }

    result = extract_paired_samples(
        raw,
        ["arc_challenge", "lambada_openai"],
    )

    assert result["schema_version"] == 1
    assert result["tasks"]["arc_challenge"]["metric"] == "acc_norm"
    assert result["tasks"]["arc_challenge"]["sample_count"] == 2
    assert result["tasks"]["arc_challenge"]["samples"] == [
        {
            "doc_id": 0,
            "doc_hash": "doc-0",
            "prompt_hash": "prompt-0",
            "target_hash": "target-0",
            "score": 0.0,
        },
        {
            "doc_id": 1,
            "doc_hash": "doc-1",
            "prompt_hash": "prompt-1",
            "target_hash": "target-1",
            "score": 1.0,
        },
    ]
    assert result["tasks"]["lambada_openai"]["metric"] == "acc"


def test_extract_paired_samples_rejects_missing_task_samples():
    with pytest.raises(ValueError, match="missing task arc_easy"):
        extract_paired_samples({"samples": {}}, ["arc_easy"])


def test_extract_paired_samples_rejects_duplicate_pairing_keys():
    duplicate = _sample(0, "acc_norm", 1.0)
    raw = {"samples": {"arc_challenge": [duplicate, dict(duplicate)]}}

    with pytest.raises(ValueError, match="duplicate pairing key"):
        extract_paired_samples(raw, ["arc_challenge"])


def test_extract_paired_samples_rejects_non_binary_accuracy_score():
    raw = {
        "samples": {
            "winogrande": [_sample(0, "acc", 0.25)],
        }
    }

    with pytest.raises(ValueError, match="binary accuracy score"):
        extract_paired_samples(raw, ["winogrande"])
