"""Evaluate a flat vector of scores from any ranking model."""

import numpy as np
import pandas as pd
import torch

from .data import RankingData, _batches, _frame_targets, _label_columns
from .objective import LambdaRank2obj


@torch.no_grad()
def ndcg_by_query(
    data: RankingData | pd.DataFrame,
    scores,
    eval_at=(1, 3, 5, 10),
    *,
    label_col: str = "label",
    label2_col: str = "label2",
    objective: LambdaRank2obj | None = None,
    batch_size=64,
    max_docs=8192,
) -> torch.Tensor | pd.DataFrame:
    """Return NDCG in original query order.

    DataFrames produce a table indexed by query_id with one column per label
    and cutoff, named from label_col and label2_col. RankingData produces a CPU tensor [query, label, cutoff].

    Supply one prediction per input document. Pass the training objective when
    using a custom gain table. Each query has equal weight in result.mean(0).
    """
    objective = objective if objective is not None else LambdaRank2obj()
    queries = None
    if isinstance(data, pd.DataFrame):
        labels = _label_columns(label_col, label2_col)
        label, label2, group, queries = _frame_targets(data, labels)
        if isinstance(scores, pd.Series) and not data.index.equals(scores.index):
            raise ValueError("score index must match the DataFrame row order")
    else:
        label, label2, group = data.label, data.label2, data.group
    if isinstance(scores, pd.Series):
        scores = scores.to_numpy(dtype="float64", na_value=float("nan"), copy=True)
    if isinstance(scores, np.ndarray) and not scores.flags.writeable:
        scores = scores.copy()
    scores = torch.as_tensor(scores, device="cpu")
    if scores.shape != label.shape or scores.is_complex():
        raise ValueError("expected one real score per document")
    result = torch.empty((len(group), 2, len(eval_at)), dtype=torch.float64)
    ends = group.cumsum(0)
    for rows, lengths in _batches(group, batch_size, max_docs):
        query_ids = torch.searchsorted(ends, rows[:, 0].contiguous(), right=True)
        result[query_ids] = objective.ndcg(
            scores[rows].double(), label[rows], label2[rows], lengths, eval_at
        )
    if queries is not None:
        columns = [f"{name}_ndcg@{k}" for name in labels for k in eval_at]
        return pd.DataFrame(result.flatten(1).numpy(), index=queries, columns=columns)
    return result
