"""Run the examples in fresh kernels, then summarize their test results."""

from pathlib import Path

import matplotlib.pyplot as plt
import nbformat
import pandas as pd
from analysis_utils import BLUE, GREEN, GREY, INK
from matplotlib.ticker import PercentFormatter
from nbclient import NotebookClient
from traitlets.config import Config

ROOT = Path(__file__).resolve().parent


def run(path):
    notebook = nbformat.read(path, as_version=4)
    config = Config()
    config.KernelManager.transport_encryption = "auto"
    client = NotebookClient(
        notebook, timeout=300, kernel_name="python3", record_timing=False, config=config
    )
    client.execute(cwd=str(ROOT))
    nbformat.validate(notebook)
    nbformat.write(notebook, path)
    print(f"Executed {path.name}")


def summary():
    folder = ROOT / "results"
    bike = pd.read_csv(folder / "bike_test.csv", index_col=0).loc["Tie accuracy"]
    retail = pd.read_csv(folder / "retail_test.csv", index_col=0)["Tie accuracy"]
    pairs = [
        (bike["Primary only"], bike["Selected"]),
        (retail["Native trees"], retail["Dual trees"]),
    ]
    fig, ax = plt.subplots(figsize=(9, 2.95), layout="constrained")
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#E2E9F0")
    ax.tick_params(length=0, pad=7, colors=INK, labelsize=11)
    for y, (old, new) in zip([1, 0], pairs):
        ax.plot([old, new], [y, y], lw=3, color="#B7C5D4", zorder=1)
        for value, color, marker, label, sign in [
            (old, BLUE, "o", "Primary only", -1),
            (new, GREEN, "s", "Two objectives", 1),
        ]:
            ax.scatter(
                value,
                y,
                color=color,
                s=80,
                marker=marker,
                zorder=2,
                label=label if y == 1 else None,
            )
            direction = sign if new >= old else -sign
            ax.annotate(
                f"{value:.1%}",
                (value, y),
                xytext=(direction * 10, 0),
                textcoords="offset points",
                ha="left" if direction > 0 else "right",
                va="center",
                color=INK,
                fontsize=11,
            )
    ax.set_yticks([1, 0], ["Bike sharing  /  neural", "Retail  /  trees"])
    ax.set_xlim(0.50, 0.80)
    ax.set_ylim(-0.5, 1.55)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_title(
        "Accuracy on pairs tied by primary grade", loc="left", pad=12, color=INK, fontsize=15
    )
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.24),
        ncol=2,
        frameon=False,
        labelcolor=GREY,
        fontsize=11,
    )
    fig.savefig(folder / "tie_accuracy.png", dpi=160, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


if __name__ == "__main__":
    for path in sorted(ROOT.glob("[0-9]*.ipynb")):
        run(path)
    summary()
