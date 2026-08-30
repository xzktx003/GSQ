"""Plot V14 task gain against exact text-train feasibility."""

import json
from pathlib import Path

import matplotlib.pyplot as plt


RESULT = Path(
    "experiments/results/local_text_constrained_gain/"
    "20260830_154755_llama3_1_8b_text_constrained_gain_l28_31_gpu5/"
    "text_constrained_summary.json"
)
COLORS = {28: "#257180", 29: "#4C78A8", 30: "#8E6C8A", 31: "#D65A31"}


def main() -> None:
    repo = Path(__file__).resolve().parents[2]
    root = Path(__file__).resolve().parents[4]
    payload = json.loads((repo / RESULT).read_text())
    baseline = payload["baseline_train_text_cross_entropy"]

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(
        1, 2, figsize=(9.6, 3.9), gridspec_kw={"width_ratios": [1.45, 0.9]}
    )
    scatter, counts = axes
    for step in payload["layer_steps"]:
        layer = step["layer"]
        xs = []
        ys = []
        for candidate in step["candidates"]:
            text_ce = candidate["train_text_cross_entropy"]
            if text_ce is None:
                continue
            xs.append(candidate["conditional_task_gain"])
            ys.append((text_ce - baseline) / baseline * 100.0)
        scatter.scatter(
            xs,
            ys,
            s=48,
            alpha=0.86,
            color=COLORS[layer],
            edgecolor="white",
            linewidth=0.5,
            label=f"Layer {layer}",
        )
    scatter.axvline(0, color="#555555", linewidth=1, linestyle=":")
    scatter.axhline(
        0,
        color="#B22222",
        linewidth=1.3,
        linestyle="--",
        label="Text non-regression boundary",
    )
    scatter.set_xlabel("Task-train conditional gain (higher is better)")
    scatter.set_ylabel("Exact text-train CE increase (%)")
    scatter.set_title("Task-improving bundles lie outside the feasible set")
    scatter.legend(fontsize=7.5, ncol=2, loc="upper left")

    labels = ["All bundles", "Task-improving", "Text-feasible", "Accepted"]
    values = [28, 27, 0, 0]
    bars = counts.bar(
        labels,
        values,
        color=["#7A7A7A", "#257180", "#D65A31", "#B22222"],
        width=0.62,
    )
    counts.bar_label(bars, padding=3, fontsize=9)
    counts.set_ylim(0, 31)
    counts.set_ylabel("Number of fixed bundles")
    counts.set_title("Zero-degradation text constraint empties the set")
    counts.tick_params(axis="x", labelrotation=18)

    fig.tight_layout()
    out = root / "img"
    out.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(out / f"v14_text_feasibility.{suffix}", dpi=240, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
