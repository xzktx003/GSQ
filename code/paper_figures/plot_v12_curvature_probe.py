"""Plot the matched-cardinality V12 curvature predictor result."""

from pathlib import Path

import matplotlib.pyplot as plt


BUDGETS = [128, 512, 2048, 8192]
RESULTS = {
    "Aggregate first-order": [0.848070, 1.138119, 1.317897, 1.561233],
    "Strict consensus": [0.848267, 1.191663, 1.370206, 1.612292],
    "Curvature normalized": [0.804163, 1.078899, 1.328956, 1.598649],
}
SOURCE_LOSS = 0.679691


def main() -> None:
    root = Path(__file__).resolve().parents[4]
    out = root / "img"
    out.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    colors = ["#526D82", "#D97757", "#257180"]
    markers = ["o", "s", "D"]
    for (label, losses), color, marker in zip(RESULTS.items(), colors, markers, strict=True):
        ax.plot(BUDGETS, losses, marker=marker, linewidth=2.2, color=color, label=label)
    ax.axhline(SOURCE_LOSS, color="#222222", linestyle="--", linewidth=1.7, label="Frozen scale source")
    ax.set_xscale("log", base=4)
    ax.set_xticks(BUDGETS, [str(x) for x in BUDGETS])
    ax.set_xlabel("Hard assignment switches per Linear")
    ax.set_ylabel("Validation balanced loss (lower is better)")
    ax.set_title("Local curvature improves ranking, but every hard set loses to source")
    ax.legend(frameon=True, fontsize=8.5)
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(out / f"v12_curvature_predictor.{suffix}", dpi=240, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
