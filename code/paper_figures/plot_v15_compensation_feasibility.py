#!/usr/bin/env python3
"""Plot V15 hard-scale compensation feasibility evidence.

The figure intentionally separates two claims:
1. Paired V14 assignment-only vs V15 hard-assignment+scale-compensation text
   regression on the 27 strictly comparable task-improving coordinates.
2. V15 task gain vs text regression for all 28 scored coordinates, showing that
   every compensated proposal still lies above the zero-regression feasibility
   boundary.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt


REPO_ROOT = Path(__file__).resolve().parents[2]
PAPER_ROOT = REPO_ROOT.parents[1]

V14_SUMMARY = (
    REPO_ROOT
    / "experiments/results/local_text_constrained_gain/"
    "20260830_154755_llama3_1_8b_text_constrained_gain_l28_31_gpu5/"
    "text_constrained_summary.json"
)
V15_SUMMARY = (
    REPO_ROOT
    / "experiments/results/local_hard_scale_compensated_gain/"
    "20260830_203543_llama3_1_8b_hard_scale_compensated_gain_l28_31_gpu4/"
    "text_constrained_summary.json"
)
PNG_OUT = PAPER_ROOT / "img/v15_compensation_feasibility.png"
PDF_OUT = PAPER_ROOT / "img/v15_compensation_feasibility.pdf"


@dataclass(frozen=True)
class Candidate:
    layer: int
    linear: str
    task_gain: float
    text_regression_pct: float

    @property
    def key(self) -> tuple[int, str]:
        return (self.layer, self.linear)

    @property
    def label(self) -> str:
        return f"L{self.layer} {self.linear.replace('self_attn.', '').replace('mlp.', '')}"


def load_candidates(path: Path) -> tuple[list[Candidate], list[tuple[int, str]]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    baseline_ce = float(data["baseline_train_text_cross_entropy"])
    candidates: list[Candidate] = []
    missing_text: list[tuple[int, str]] = []

    for layer_step in data["layer_steps"]:
        for raw in layer_step["candidates"]:
            layer = int(raw["layer"])
            linear = str(raw["linear"])
            task_gain = float(raw["conditional_task_gain"])
            text_ce = raw.get("train_text_cross_entropy")
            if text_ce is None:
                missing_text.append((layer, linear))
                continue
            candidates.append(
                Candidate(
                    layer=layer,
                    linear=linear,
                    task_gain=task_gain,
                    text_regression_pct=(float(text_ce) / baseline_ce - 1.0) * 100.0,
                )
            )
    return candidates, missing_text


def strict_pair(
    v14: list[Candidate], v15: list[Candidate]
) -> list[tuple[Candidate, Candidate]]:
    v14_by_key = {candidate.key: candidate for candidate in v14}
    v15_by_key = {candidate.key: candidate for candidate in v15}
    shared_keys = sorted(set(v14_by_key) & set(v15_by_key))
    return [(v14_by_key[key], v15_by_key[key]) for key in shared_keys]


def assert_contract(
    v14: list[Candidate],
    v14_missing: list[tuple[int, str]],
    v15: list[Candidate],
    pairs: list[tuple[Candidate, Candidate]],
) -> None:
    if len(v14) != 27:
        raise AssertionError(f"expected 27 V14 scored candidates, got {len(v14)}")
    if v14_missing != [(29, "self_attn.q_proj")]:
        raise AssertionError(f"unexpected V14 missing-text candidates: {v14_missing}")
    if len(v15) != 28:
        raise AssertionError(f"expected 28 V15 scored candidates, got {len(v15)}")
    if any(candidate.task_gain <= 0 for candidate in v14):
        raise AssertionError("all 27 V14 scored comparable candidates must be task-improving")
    if any(candidate.task_gain <= 0 for candidate in v15):
        raise AssertionError("all 28 V15 candidates must be task-improving")
    if len(pairs) != 27:
        raise AssertionError(f"expected 27 strict V14/V15 pairs, got {len(pairs)}")
    improved = sum(v15_candidate.text_regression_pct < v14_candidate.text_regression_pct for v14_candidate, v15_candidate in pairs)
    if improved != 26:
        raise AssertionError(f"expected V15 to improve 26/27 paired regressions, got {improved}/27")
    min_v15 = min(v15, key=lambda candidate: candidate.text_regression_pct)
    expected_min = ((31, "mlp.down_proj"), 0.007499921844988933)
    if min_v15.key != expected_min[0]:
        raise AssertionError(f"unexpected V15 minimum-regression candidate: {min_v15}")
    if abs(min_v15.text_regression_pct - expected_min[1]) > 1e-12:
        raise AssertionError(
            f"unexpected V15 minimum regression: {min_v15.text_regression_pct}"
        )
    if any(candidate.text_regression_pct <= 0 for candidate in v15):
        raise AssertionError("V15 feasibility boundary claim failed: a candidate is <= 0")


def main() -> None:
    v14, v14_missing = load_candidates(V14_SUMMARY)
    v15, v15_missing = load_candidates(V15_SUMMARY)
    if v15_missing:
        raise AssertionError(f"unexpected V15 missing-text candidates: {v15_missing}")
    pairs = strict_pair(v14, v15)
    assert_contract(v14, v14_missing, v15, pairs)

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "figure.dpi": 160,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8), constrained_layout=True)

    left = axes[0]
    v14_reg = [v14_candidate.text_regression_pct for v14_candidate, _ in pairs]
    v15_reg = [v15_candidate.text_regression_pct for _, v15_candidate in pairs]
    left.scatter(v14_reg, v15_reg, s=34, color="#2f6fb0", alpha=0.88, edgecolor="white", linewidth=0.5)
    limit = max(max(v14_reg), max(v15_reg)) * 1.06
    left.plot([0, limit], [0, limit], color="#777777", linestyle="--", linewidth=1.0, label="identity")
    left.set_xlim(0, limit)
    left.set_ylim(0, limit)
    left.set_xlabel("V14 assignment-only text regression (%)")
    left.set_ylabel("V15 compensated text regression (%)")
    left.set_title("Paired language regression after compensation")
    left.legend(loc="upper left", frameon=False)
    left.text(
        0.98,
        0.05,
        "26/27 lower\n0/27 feasible",
        ha="right",
        va="bottom",
        transform=left.transAxes,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#bbbbbb", "alpha": 0.92},
    )

    closest_v15 = min(v15, key=lambda candidate: candidate.text_regression_pct)
    right = axes[1]
    task_gain = [candidate.task_gain for candidate in v15]
    v15_all_reg = [candidate.text_regression_pct for candidate in v15]
    right.scatter(task_gain, v15_all_reg, s=34, color="#c44e52", alpha=0.88, edgecolor="white", linewidth=0.5)
    right.axhline(0.0, color="#333333", linestyle="--", linewidth=1.0, label="zero-regression boundary")
    right.scatter(
        [closest_v15.task_gain],
        [closest_v15.text_regression_pct],
        s=72,
        facecolor="none",
        edgecolor="#111111",
        linewidth=1.2,
        label="closest point",
    )
    right.annotate(
        f"closest: {closest_v15.label}\n+{closest_v15.text_regression_pct:.4f}% text",
        xy=(closest_v15.task_gain, closest_v15.text_regression_pct),
        xytext=(closest_v15.task_gain + 0.00028, closest_v15.text_regression_pct + 0.26),
        arrowprops={"arrowstyle": "->", "linewidth": 0.8, "color": "#333333"},
        fontsize=8.5,
    )
    right.set_xlabel("V15 conditional task gain")
    right.set_ylabel("V15 text regression (%)")
    right.set_title("Task-improving proposals remain text-infeasible")
    right.legend(loc="upper right", frameon=False)
    right.set_ylim(-0.08, max(v15_all_reg) * 1.08)

    for ax in axes:
        ax.grid(True, color="#e6e6e6", linewidth=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle("Hard-scale compensation reduces most regressions but finds no zero-text-regression action", fontsize=12)
    PNG_OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(PNG_OUT, bbox_inches="tight")
    fig.savefig(PDF_OUT, bbox_inches="tight")

    improved = sum(v15_candidate.text_regression_pct < v14_candidate.text_regression_pct for v14_candidate, v15_candidate in pairs)
    print(f"wrote {PNG_OUT}")
    print(f"wrote {PDF_OUT}")
    print(f"strict_pairs={len(pairs)} improved={improved}/27")
    print(f"v15_points={len(v15)} feasible={sum(candidate.text_regression_pct <= 0 for candidate in v15)}")
    print(
        "v15_min="
        f"{closest_v15.layer}:{closest_v15.linear}:"
        f"{closest_v15.text_regression_pct:.15f}%"
    )


if __name__ == "__main__":
    main()
