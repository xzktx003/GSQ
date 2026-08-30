"""Plot V13 causal set-conditional gains and the held-out gate."""

from pathlib import Path

import matplotlib.pyplot as plt


OBJECTIVES = [0.3297837665, 0.3252247771, 0.3240007051, 0.3214631677, 0.3207846821]
STAGES = ["Source", "L28 K", "L29 V", "L30 Gate", "L31 V"]
HELD_OUT = {
    "Task loss": -1.091859,
    "Task macro\n(pp)": -0.390625,
    "Text CE": 0.918640,
}


def main() -> None:
    root = Path(__file__).resolve().parents[4]
    out = root / "img"
    out.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(
        1, 2, figsize=(9.4, 3.9), gridspec_kw={"width_ratios": [1.25, 1]}
    )

    left, right = axes
    left.plot(
        range(len(OBJECTIVES)), OBJECTIVES, marker="o", color="#257180", linewidth=2.3
    )
    for index, value in enumerate(OBJECTIVES):
        left.annotate(
            f"{value:.4f}",
            (index, value),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=8,
        )
    left.set_xticks(range(len(STAGES)), STAGES, rotation=18, ha="right")
    left.set_ylabel("Training combined loss")
    left.set_title("Every conditional coordinate improves training")

    labels = list(HELD_OUT)
    values = list(HELD_OUT.values())
    colors = ["#257180" if value < 0 else "#D65A31" for value in values]
    right.bar(labels, values, color=colors, width=0.62)
    right.axhline(0, color="#222222", linewidth=1)
    right.axhline(
        0.5, color="#D65A31", linestyle="--", linewidth=1.2, label="Text limit: +0.5%"
    )
    for index, value in enumerate(values):
        if value < 0:
            right.text(
                index,
                value + 0.06,
                f"{value:+.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
                color="white",
            )
        else:
            right.text(
                index,
                value + 0.05,
                f"{value:+.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    right.set_ylim(-1.25, 1.08)
    right.set_ylabel("Held-out change (%; macro uses pp)")
    right.set_title("Text preservation rejects deployment")
    right.legend(fontsize=8, loc="upper left")

    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(
            out / f"v13_conditional_gain.{suffix}", dpi=240, bbox_inches="tight"
        )
    plt.close(fig)


if __name__ == "__main__":
    main()
