"""Evaluate a logical Vector-GSQ checkpoint with lm-evaluation-harness.

The base Hugging Face model stays the source for embeddings, norms, and
``lm_head``.  Only the seven Linear modules stored for every Transformer block
are reconstructed from the logical checkpoint before zero-shot evaluation.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
import traceback
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
from lm_eval import evaluator
from lm_eval.models.huggingface import HFLM
from transformers import AutoModelForCausalLM, AutoTokenizer

from experiments.nowag_d6.diagnose_block_vector_gsq import (
    LINEAR_NAMES,
    get_linear_modules,
)
from experiments.nowag_d6.run_prefix_vector_gsq import reconstruct_logical_state


DEFAULT_TASKS = (
    "arc_challenge",
    "arc_easy",
    "hellaswag",
    "lambada_openai",
    "piqa",
    "winogrande",
)

PRIMARY_METRICS = {
    "arc_challenge": ("acc_norm,none", "acc,none"),
    "arc_easy": ("acc_norm,none", "acc,none"),
    "hellaswag": ("acc_norm,none", "acc,none"),
    "lambada_openai": ("acc,none", "acc_norm,none"),
    "piqa": ("acc_norm,none", "acc,none"),
    "winogrande": ("acc,none", "acc_norm,none"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", default="auto")
    parser.add_argument("--max-batch-size", type=int, default=16)
    parser.add_argument("--tasks", default=",".join(DEFAULT_TASKS))
    parser.add_argument("--limit", type=float)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--bootstrap-iters", type=int, default=1000)
    parser.add_argument(
        "--log-samples",
        action="store_true",
        help=(
            "Persist lm_eval per-sample outputs and a compact stable-key artifact "
            "for paired checkpoint analysis."
        ),
    )
    parser.add_argument(
        "--trusted-checkpoint",
        action="store_true",
        help=(
            "Allow weights_only=False only when an older PyTorch cannot safely "
            "decode a locally produced, checksum-verified checkpoint."
        ),
    )
    return parser.parse_args()


def json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, set):
        return sorted(value)
    return str(value)


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=json_default),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def reconstruct_checkpoint(
    model: torch.nn.Module,
    checkpoint: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    layers = checkpoint.get("layers")
    if not isinstance(layers, dict):
        raise ValueError("Logical checkpoint is missing the layers mapping")

    expected_layers = len(model.model.layers)
    layer_ids = sorted(int(key) for key in layers)
    if layer_ids != list(range(expected_layers)):
        raise ValueError(
            f"Checkpoint covers layers {layer_ids}, expected 0..{expected_layers - 1}"
        )

    total_bits = 0
    total_weights = 0
    per_linear = []
    for layer_index in layer_ids:
        layer_state = layers[str(layer_index)]
        if set(layer_state) != set(LINEAR_NAMES):
            raise ValueError(
                f"Layer {layer_index} Linear coverage mismatch: "
                f"{sorted(layer_state)}"
            )
        modules = get_linear_modules(model, layer_index)
        for name in LINEAR_NAMES:
            state = layer_state[name]
            assignments = state["assignments"].long()
            codebook_size = int(state["codebook"].shape[0])
            if int(assignments.min()) < 0 or int(assignments.max()) >= codebook_size:
                raise ValueError(
                    f"Out-of-range assignment in layer {layer_index} {name}"
                )
            metadata_keys = ["codebook", "row_norm", "col_norm"]
            if "group_scale" in state:
                metadata_keys.append("group_scale")
            if not all(
                bool(torch.isfinite(state[key].float()).all())
                for key in metadata_keys
            ):
                raise ValueError(f"Non-finite metadata in layer {layer_index} {name}")

            module = modules[name]
            weight = reconstruct_logical_state(state, device)
            module.weight.data.copy_(weight.to(module.weight.dtype))
            if not torch.equal(module.weight.detach(), weight.to(module.weight.dtype)):
                raise AssertionError(
                    f"Fresh reconstruction mismatch in layer {layer_index} {name}"
                )

            assignment_bits = int(state["assignment_bits"])
            bits = assignments.numel() * assignment_bits
            bits += state["codebook"].numel() * 16
            bits += (state["row_norm"].numel() + state["col_norm"].numel()) * 16
            if "group_scale" in state:
                bits += state["group_scale"].numel() * 16
            total_bits += bits
            total_weights += module.weight.numel()
            per_linear.append(
                {
                    "layer": layer_index,
                    "name": name,
                    "shape": list(module.weight.shape),
                    "codebook_size": codebook_size,
                    "assignment_bits": assignment_bits,
                    "used_codewords": int(torch.unique(assignments).numel()),
                    "assignment_min": int(assignments.min()),
                    "assignment_max": int(assignments.max()),
                    "group_scale_count": int(
                        state["group_scale"].numel()
                        if "group_scale" in state
                        else 0
                    ),
                    "group_size": int(state["group_size"])
                    if "group_size" in state
                    else None,
                }
            )

    return {
        "quantized_layers": expected_layers,
        "quantized_linears": len(per_linear),
        "expected_linears": expected_layers * len(LINEAR_NAMES),
        "linear_names": list(LINEAR_NAMES),
        "logical_effective_bpp": total_bits / max(total_weights, 1),
        "q_norm_k_norm_float_count": sum(
            1
            for name, _ in model.named_parameters()
            if name.endswith("q_norm.weight") or name.endswith("k_norm.weight")
        ),
        "lm_head_in_logical_checkpoint": any(
            "lm_head" in name for layer in layers.values() for name in layer
        ),
        "per_linear": per_linear,
    }


def extract_summary(
    raw_results: dict[str, Any],
    tasks: list[str],
) -> dict[str, Any]:
    result_mapping = raw_results.get("results", {})
    task_metrics = {}
    primary_values = []
    for task in tasks:
        metrics = result_mapping.get(task)
        if metrics is None:
            raise ValueError(f"lm_eval results are missing task {task}")
        primary_key = next(
            (key for key in PRIMARY_METRICS[task] if key in metrics),
            None,
        )
        if primary_key is None:
            raise ValueError(
                f"Task {task} lacks expected metrics {PRIMARY_METRICS[task]}"
            )
        value = float(metrics[primary_key])
        primary_values.append(value)
        task_metrics[task] = {
            "metric": primary_key,
            "value": value,
            "stderr": metrics.get(primary_key.replace(",none", "_stderr,none")),
        }
    return {
        "tasks": task_metrics,
        "macro_average": sum(primary_values) / max(len(primary_values), 1),
    }


def extract_paired_samples(
    raw_results: dict[str, Any],
    tasks: list[str],
) -> dict[str, Any]:
    """Build a compact, deterministic artifact for paired accuracy analysis.

    The four hashes plus ``doc_id`` identify the exact evaluation item and
    prompt contract.  Only the binary primary accuracy score is retained; full
    documents and responses remain available in ``lm_eval_results.json``.
    """

    sample_mapping = raw_results.get("samples")
    if not isinstance(sample_mapping, dict):
        raise ValueError("lm_eval results do not contain per-task samples")

    task_payloads = {}
    for task in tasks:
        samples = sample_mapping.get(task)
        if not isinstance(samples, list):
            raise ValueError(f"lm_eval samples are missing task {task}")

        metric = PRIMARY_METRICS[task][0].split(",", 1)[0]
        records = []
        seen_keys = set()
        for sample in samples:
            if sample.get("filter") != "none":
                continue
            missing = [
                key
                for key in (
                    "doc_id",
                    "doc_hash",
                    "prompt_hash",
                    "target_hash",
                    metric,
                )
                if key not in sample
            ]
            if missing:
                raise ValueError(
                    f"Task {task} sample is missing required fields {missing}"
                )
            score = float(sample[metric])
            if score not in (0.0, 1.0):
                raise ValueError(
                    f"Task {task} expected binary accuracy score, got {score}"
                )
            record = {
                "doc_id": int(sample["doc_id"]),
                "doc_hash": str(sample["doc_hash"]),
                "prompt_hash": str(sample["prompt_hash"]),
                "target_hash": str(sample["target_hash"]),
                "score": score,
            }
            pairing_key = tuple(record[key] for key in record if key != "score")
            if pairing_key in seen_keys:
                raise ValueError(f"Task {task} has duplicate pairing key {pairing_key}")
            seen_keys.add(pairing_key)
            records.append(record)

        records.sort(
            key=lambda item: (
                item["doc_id"],
                item["doc_hash"],
                item["prompt_hash"],
                item["target_hash"],
            )
        )
        task_payloads[task] = {
            "metric": metric,
            "sample_count": len(records),
            "samples": records,
        }

    return {
        "schema_version": 1,
        "pairing_key": ["doc_id", "doc_hash", "prompt_hash", "target_hash"],
        "tasks": task_payloads,
    }


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    tasks = [task.strip() for task in args.tasks.split(",") if task.strip()]
    unknown_tasks = sorted(set(tasks) - set(DEFAULT_TASKS))
    if unknown_tasks:
        raise ValueError(f"Unsupported task names: {unknown_tasks}")

    try:
        torch.manual_seed(args.seed)
        device = torch.device(args.device)
        if device.type == "cuda":
            torch.cuda.set_device(device)

        try:
            checkpoint = torch.load(
                args.checkpoint,
                map_location="cpu",
                weights_only=True,
            )
        except pickle.UnpicklingError:
            if not args.trusted_checkpoint:
                raise
            checkpoint = torch.load(
                args.checkpoint,
                map_location="cpu",
                weights_only=False,
            )
        tokenizer = AutoTokenizer.from_pretrained(
            args.model,
            trust_remote_code=True,
            local_files_only=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            local_files_only=True,
        ).to(device).eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)

        checkpoint_audit = reconstruct_checkpoint(model, checkpoint, device)
        harness_model = HFLM(
            pretrained=model,
            tokenizer=tokenizer,
            batch_size=args.batch_size,
            max_batch_size=args.max_batch_size,
            device=args.device,
            trust_remote_code=True,
        )
        raw_results = evaluator.simple_evaluate(
            model=harness_model,
            tasks=tasks,
            num_fewshot=0,
            batch_size=args.batch_size,
            max_batch_size=args.max_batch_size,
            device=args.device,
            limit=args.limit,
            bootstrap_iters=args.bootstrap_iters,
            log_samples=args.log_samples,
            random_seed=args.seed,
            numpy_random_seed=args.seed,
            torch_random_seed=args.seed,
            fewshot_random_seed=args.seed,
        )
        if raw_results is None:
            raise RuntimeError("lm_eval returned no results")

        raw_path = output_dir / "lm_eval_results.json"
        atomic_json(raw_path, raw_results)
        paired_path = None
        paired_counts = None
        if args.log_samples:
            paired_path = output_dir / "paired_samples.json"
            paired_samples = extract_paired_samples(raw_results, tasks)
            atomic_json(paired_path, paired_samples)
            paired_counts = {
                task: payload["sample_count"]
                for task, payload in paired_samples["tasks"].items()
            }
        summary = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "experiment": "logical_vector_gsq_lm_eval_zero_shot",
            "arguments": vars(args),
            "checkpoint_audit": checkpoint_audit,
            "evaluation": extract_summary(raw_results, tasks),
            "elapsed_seconds": time.time() - started,
            "gpu_peak_memory_bytes": (
                int(torch.cuda.max_memory_allocated(device))
                if device.type == "cuda"
                else 0
            ),
            "raw_results": str(raw_path),
            "paired_samples": str(paired_path) if paired_path else None,
            "paired_sample_counts": paired_counts,
            "completed": True,
        }
        atomic_json(output_dir / "summary.json", summary)
        print(json.dumps(summary, indent=2, ensure_ascii=False, default=json_default))
    except Exception as error:
        failure = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "arguments": vars(args),
            "elapsed_seconds": time.time() - started,
            "error_type": type(error).__name__,
            "error": str(error),
            "traceback": traceback.format_exc(),
            "completed": False,
        }
        atomic_json(output_dir / "failure.json", failure)
        raise


if __name__ == "__main__":
    main()
