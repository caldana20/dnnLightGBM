"""Small-list diagnostics and figure styling shared by the two tutorials."""

import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Image, display

from dnnlightgbm import ndcg_by_query

# Tabular networks use none of the optional image operators.
logging.getLogger("torch.onnx._internal.exporter._registration").addFilter(
    lambda record: (
        not record.getMessage().startswith("torchvision is not installed. Skipping torchvision::")
    )
)

BLUE, GREEN, GREY = "#2053A3", "#007568", "#66768A"
INK = "#192D47"


def daily_results(data, scores, k, *, label_col="label", label2_col="label2"):
    """One row per day. Give tied predictions half credit on eligible pairs."""
    results = ndcg_by_query(data, scores, (k,), label_col=label_col, label2_col=label2_col)
    results.columns = ["Primary", "Secondary"]
    # The example lists contain at most 60 candidates, so all pairs fit in memory.
    correct = {}
    scores = np.asarray(scores)
    for day, rows in data.groupby("query_id", sort=False).indices.items():
        query = data.iloc[rows]
        a = query[label_col].to_numpy()
        b = query[label2_col].to_numpy()
        s = scores[rows]
        high, low = np.where((a[:, None] == a) & (b[:, None] > b))
        gap = s[high] - s[low]
        correct[day] = ((gap > 0) + 0.5 * (gap == 0)).mean() if len(gap) else np.nan
    results["Tie accuracy"] = pd.Series(correct)
    return results


def panels(width=10, height=3.7, **kwargs):
    fig, axes = plt.subplots(1, 2, figsize=(width, height), layout="constrained", **kwargs)
    fig.set_facecolor("white")
    for ax in axes:
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#DFE6ED", linewidth=0.8)
        ax.tick_params(colors="#465973", length=0, pad=6)
        ax.xaxis.label.set_color(INK)
        ax.yaxis.label.set_color(INK)
        ax.title.set_color(INK)
        ax.set_facecolor("white")
        ax.margins(x=0.07, y=0.16)
    return fig, axes


def show(fig, path):
    """Show the exact exported image in the notebook, including on headless kernels."""
    fig.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)
    display(Image(filename=str(path), width=960))
