"""Query-local LambdaRank2obj. See LIGHTGBM_LICENSE for the reference implementation."""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _positive_int(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _check_grades(labels, size):
    if labels.is_complex() or labels.dtype == torch.bool:
        raise ValueError("labels must be integer relevance grades")
    if labels.is_floating_point() and not torch.equal(labels, labels.trunc()):
        raise ValueError("labels must be integer relevance grades")
    labels = labels.long()
    if not ((labels >= 0) & (labels < size)).all():
        raise ValueError(f"labels must be in [0, {size - 1}]")


class LambdaRank2obj(nn.Module):
    """One score per document. Each row is a query with optional right padding.

    forward returns the mean query surrogate with frozen swap weights. derivatives
    returns unaveraged score gradients and diagonal Hessians for tree boosting.
    """

    def __init__(
        self,
        weight_obj2: float = 0.3,
        lambdarank_truncation_level: int = 30,
        lambdarank_truncation_level_obj2: int = 30,
        lambdarank_norm: bool = True,
        sigmoid: float = 1.0,
        label_gain=None,
        chunk_size: int = 256,
        legacy_primary_dcg: bool = False,
    ):
        super().__init__()
        if not 0 <= weight_obj2 <= 1:
            raise ValueError("weight_obj2 must be in [0, 1]")
        if not math.isfinite(sigmoid) or sigmoid <= 0:
            raise ValueError("sigmoid must be finite and positive")
        if type(lambdarank_norm) is not bool or type(legacy_primary_dcg) is not bool:
            raise ValueError("normalization and legacy flags must be boolean")
        self.weight_obj2 = weight_obj2
        self.cutoffs = (
            _positive_int(lambdarank_truncation_level, "primary cutoff"),
            _positive_int(lambdarank_truncation_level_obj2, "secondary cutoff"),
        )
        self.chunk_size = _positive_int(chunk_size, "chunk_size")
        self.sigmoid = sigmoid
        self.lambdarank_norm = lambdarank_norm
        self.legacy_primary_dcg = legacy_primary_dcg
        if label_gain is None:
            label_gain = [2**i - 1 for i in range(31)]
        gains = torch.as_tensor(label_gain, dtype=torch.float32).detach().clone()
        if (
            gains.ndim != 1
            or not gains.numel()
            or not torch.isfinite(gains).all()
            or (gains < 0).any()
            or (gains.diff() < 0).any()
        ):
            raise ValueError("label_gain must be finite, nonnegative and nondecreasing")
        self.register_buffer("label_gain", gains)

    def _rank(self, scores, label, label2, lengths):
        if scores.ndim != 2 or not scores.numel() or not scores.is_floating_point():
            raise ValueError("scores must be a nonempty floating [queries, documents] tensor")
        if label.shape != scores.shape or label2.shape != scores.shape:
            raise ValueError("both labels must match scores")
        batch, width = scores.shape
        device = scores.device
        pos = torch.arange(width, device=device)
        if lengths is None:
            lengths = torch.full((batch,), width, device=device)
        else:
            lengths = torch.as_tensor(lengths, device=device)
            if (
                lengths.shape != (batch,)
                or lengths.is_floating_point()
                or lengths.dtype == torch.bool
                or lengths.is_complex()
            ):
                raise ValueError("lengths must contain one integer per query")
            lengths = lengths.long()
            if not ((lengths >= 1) & (lengths <= width)).all():
                raise ValueError("lengths must be integer document counts in [1, width]")
        valid = pos < lengths[:, None]
        scores = scores if scores.dtype == torch.float64 else scores.float()
        scores = scores.masked_fill(~valid, 0)
        if not torch.isfinite(scores).all():
            raise ValueError("scores must be finite")
        order = scores.masked_fill(~valid, -torch.inf).argsort(dim=1, descending=True, stable=True)
        scores = scores.gather(1, order)
        if label.dtype == torch.bool or label2.dtype == torch.bool:
            raise ValueError("labels must be integer relevance grades")
        grades = torch.stack((label.to(device), label2.to(device))).masked_fill(~valid, 0)
        _check_grades(grades, self.label_gain.numel())
        grades = grades.long().gather(2, order.expand_as(grades))
        gains = self.label_gain.to(scores)[grades].masked_fill(~valid, 0)
        discounts = (pos.to(scores.dtype) + 2).log2().reciprocal()
        return scores, grades, gains, discounts, order, lengths.long(), pos

    @torch.no_grad()
    def _compute(self, scores, label, label2, lengths, *, trees):
        s, grades, gains, discount, order, lengths, pos = self._rank(scores, label, label2, lengths)
        batch, width = s.shape
        grad = torch.zeros_like(s)
        hess = torch.zeros_like(s) if trees else None
        loss = s.new_zeros(batch)
        unequal = s[:, :1] != s.gather(1, lengths[:, None] - 1)
        for obj, weight in enumerate((1 - self.weight_obj2, self.weight_obj2)):
            if not weight or width == 1:
                continue
            k = min(width, self.cutoffs[obj])
            top = min(k, width - 1)
            gain = gains[obj]
            idcg = (gain.topk(k, dim=1).values * discount[:k]).sum(1)
            scale = (
                idcg
                if obj == 0 and self.legacy_primary_dcg
                else torch.where(idcg > 0, idcg.reciprocal(), 0.0)
            )
            g = torch.zeros_like(s)
            if trees:
                h = torch.zeros_like(s)
            mass, value = s.new_zeros(batch), s.new_zeros(batch)
            # Only the top k ranks can start a pair. Stream the other dimension
            # so neither the forward nor backward pass retains a full pair graph.
            for start in range(1, width, self.chunk_size):
                end = min(start + self.chunk_size, width)
                left, right = slice(0, min(top, end - 1)), slice(start, end)
                valid = (pos[left, None] < pos[right]) & (pos[right] < lengths[:, None, None])
                if obj == 1:
                    valid &= grades[0, :, left, None] == grades[0, :, None, right]
                gap = gain[:, left, None] - gain[:, None, right]
                direction = gap.sign()
                delta = gap.abs() * (discount[left, None] - discount[right]) * scale[:, None, None]
                margin = (s[:, left, None] - s[:, None, right]) * direction
                if self.lambdarank_norm:
                    delta /= torch.where(unequal[:, :, None], margin.abs() + 0.01, 1.0)
                delta.masked_fill_(~valid, 0)
                logit = -self.sigmoid * margin
                p = torch.sigmoid(logit)
                mag = self.sigmoid * delta * p
                pair_grad = -direction * mag
                g[:, left] += pair_grad.sum(2)
                g[:, right] -= pair_grad.sum(1)
                if trees:
                    curvature = self.sigmoid * mag * (1 - p)
                    h[:, left] += curvature.sum(2)
                    h[:, right] += curvature.sum(1)
                else:
                    value += (delta * F.softplus(logit)).sum((1, 2))
                if self.lambdarank_norm:
                    mass += 2 * mag.sum((1, 2))
            # Normalize each objective separately, before interpolating.
            factor = torch.full_like(mass, float(weight))
            if self.lambdarank_norm:
                factor *= torch.where(mass > 0, torch.log1p(mass) / (math.log(2) * mass), 1)
            grad += factor[:, None] * g
            if trees:
                hess += factor[:, None] * h
            else:
                loss += factor * value
        if trees:
            hess = torch.empty_like(s).scatter_(1, order, hess)
        return loss, torch.empty_like(s).scatter_(1, order, grad), hess

    def derivatives(self, scores: Tensor, label: Tensor, label2: Tensor, lengths=None):
        """Return (gradient, diagonal Hessian) in input order, zero on padding."""
        _, grad, hess = self._compute(scores, label, label2, lengths, trees=True)
        return grad, hess

    def forward(self, scores: Tensor, label: Tensor, label2: Tensor, lengths=None) -> Tensor:
        loss, grad, _ = self._compute(scores, label, label2, lengths, trees=False)
        # Inject the LambdaRank pseudo-gradient without differentiating ranks,
        # normalization or score-distance weights. Ignore nonfinite padding.
        s = scores.to(grad.dtype).nan_to_num()
        return (loss + ((s - s.detach()) * grad).sum(1)).mean()

    @torch.no_grad()
    def ndcg(self, scores, label, label2, lengths=None, eval_at=(1, 3, 5, 10)):
        """Return [queries, 2, cutoffs] with LightGBM's all-zero convention."""
        if not eval_at:
            raise ValueError("eval_at cannot be empty")
        _, _, gains, discount, _, _, _ = self._rank(scores, label, label2, lengths)
        indices = [min(_positive_int(k, "eval_at"), scores.size(1)) - 1 for k in eval_at]
        k = max(indices) + 1
        actual = (gains[:, :, :k] * discount[:k]).cumsum(2)
        ideal = (gains.topk(k, dim=2).values * discount[:k]).cumsum(2)
        return torch.where(ideal > 0, actual / ideal, 1.0)[:, :, indices].transpose(0, 1)
