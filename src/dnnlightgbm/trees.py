"""Optional adapter for lightgbm.train with the stock LightGBM 4.x tree learner."""

import pandas as pd
import torch

from .data import _batches, _groups
from .objective import LambdaRank2obj, _check_grades


def lightgbm_objective(label2, objective=None, *, batch_size=64, max_docs=8192):
    """Bind a secondary grade vector in the exact row order of the training dataset."""
    objective = objective if objective is not None else LambdaRank2obj()
    if isinstance(label2, pd.Series):
        label2 = label2.to_numpy(dtype="float64", na_value=float("nan"), copy=True)
    secondary = torch.as_tensor(label2, device="cpu").detach().clone()
    _check_grades(secondary, objective.label_gain.numel())

    def callback(preds, dataset):
        if dataset.get_group() is None:
            raise ValueError("a ranking dataset requires group sizes")
        if preds.ndim != 1 or preds.shape != secondary.shape:
            raise ValueError("expected one secondary grade and score per training row")
        group = _groups(dataset.get_group(), len(preds))
        primary = torch.as_tensor(dataset.get_label())
        scores = torch.as_tensor(preds)
        grad, hess = torch.empty_like(scores), torch.empty_like(scores)
        for rows, lengths in _batches(group, batch_size, max_docs):
            g, h = objective.derivatives(scores[rows], primary[rows], secondary[rows], lengths)
            valid = torch.arange(rows.size(1)) < lengths[:, None]
            idx = rows[valid]
            grad[idx], hess[idx] = g[valid], h[valid]
        weights = dataset.get_weight()
        if weights is not None:
            weights = torch.as_tensor(weights)
            grad *= weights
            hess *= weights
        return grad.float().numpy(), hess.float().numpy()

    return callback
