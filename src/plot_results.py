
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

OUTPUT_DIR = (
    Path(__file__).resolve().parent.parent
    / "outputs"
    / "plots"
)

MODELS = ["RNN", "GRU", "LSTM"]

RESULTS = {
    32: {
        "validation_loss": [1.9281, 1.8641, 1.8915],
        "validation_accuracy": [46.39, 47.42, 46.47],
    },
    64: {
        "validation_loss": [1.9243, 1.8677, 1.8950],
        "validation_accuracy": [45.76, 47.37, 45.87],
    },
}


def plot_comparison(metric: str, title: str, ylabel: str):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    x = np.arange(len(MODELS))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))

    values_32 = RESULTS[32][metric]
    values_64 = RESULTS[64][metric]

    bars_32 = ax.bar(
        x - width / 2,
        values_32,
        width,
        label="Sequence Length 32",
    )

    bars_64 = ax.bar(
        x + width / 2,
        values_64,
        width,
        label="Sequence Length 64",
    )

    ax.set_title(title)
    ax.set_xlabel("Model")
    ax.set_ylabel(ylabel)
    ax.set_xticks(x)
    ax.set_xticklabels(MODELS)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    ax.bar_label(bars_32, fmt="%.2f")
    ax.bar_label(bars_64, fmt="%.2f")

    fig.tight_layout()

    output_path = OUTPUT_DIR / f"{metric}_comparison.png"

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Saved: {output_path}")


def main():
    plot_comparison(
        metric="validation_loss",
        title="Validation Loss Comparison",
        ylabel="Best Validation Loss",
    )

    plot_comparison(
        metric="validation_accuracy",
        title="Validation Accuracy Comparison",
        ylabel="Accuracy (%) at Epoch 10",
    )


if __name__ == "__main__":
    main()
