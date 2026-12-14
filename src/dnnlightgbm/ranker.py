"""A document scorer trained on complete query lists."""

import math

import pandas as pd
import torch
from torch import nn

from .data import RankingData, _label_columns
from .inference import _feature_matrix
from .objective import LambdaRank2obj, _check_grades, _positive_int


class Ranker(nn.Module):
    """Pointwise MLP with train-only feature statistics and one ranking score."""

    def __init__(
        self, feature_names, hidden_sizes=(128, 64), *, label_col="label", label2_col="label2"
    ):
        super().__init__()
        self.feature_names = tuple(feature_names)
        self.label_col, self.label2_col = _label_columns(label_col, label2_col)
        self.hidden_sizes = tuple(hidden_sizes)
        width = _positive_int(len(self.feature_names), "feature count")
        self.register_buffer("mean", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))
        layers = []
        for size in self.hidden_sizes:
            _positive_int(size, "hidden size")
            layers.extend([nn.Linear(width, size), nn.SiLU()])
            width = size
        # A common offset to all scores cancels in every pair.
        self.network = nn.Sequential(*layers, nn.Linear(width, 1, bias=False))
        self.history = []
        self.best_epoch = 0

    def forward(self, features):
        return self.network((features - self.mean) / self.scale).squeeze(-1)

    @torch.no_grad()
    def predict(self, features, batch_size=8192):
        """Score a feature matrix. DataFrames return a Series with the original index."""
        _positive_int(batch_size, "batch_size")
        index = None
        if isinstance(features, pd.DataFrame):
            if tuple(features.columns) != self.feature_names:
                raise ValueError("DataFrame columns must match trained feature names and order")
            index = features.index
            features = _feature_matrix(features)
        elif isinstance(features, RankingData):
            self._check_schema(features)
            features = features.features
        x = torch.as_tensor(features, dtype=self.mean.dtype)
        if x.ndim != 2 or x.shape[1] != len(self.feature_names):
            raise ValueError("expected a document matrix matching the trained feature count")
        output = []
        for chunk in x.split(batch_size):
            if not torch.isfinite(chunk).all():
                raise ValueError("features must be finite")
            output.append(self(chunk.to(self.mean.device)).cpu())
        scores = torch.cat(output)
        if index is not None:
            return pd.Series(scores.numpy(), index=index, name="score")
        return scores

    def _check_schema(self, data):
        if data.feature_names != self.feature_names:
            raise ValueError("feature names and order must match training")

    @torch.no_grad()
    def evaluate(
        self,
        data,
        objective,
        eval_at=(1, 3, 5, 10),
        *,
        label_col=None,
        label2_col=None,
        batch_size=64,
        max_docs=8192,
    ):
        """Use training label names by default and weight each query equally."""
        primary, secondary = _label_columns(
            self.label_col if label_col is None else label_col,
            self.label2_col if label2_col is None else label2_col,
        )
        if isinstance(data, pd.DataFrame):
            data = RankingData.from_pandas(
                data, feature_names=self.feature_names, label_col=primary, label2_col=secondary
            )
        self._check_schema(data)
        totals = torch.zeros((2, len(eval_at)), device=self.mean.device)
        for x, a, b, lengths in data.batches(batch_size, max_docs, self.mean.device):
            totals += objective.ndcg(self(x), a, b, lengths, eval_at).sum(0)
        values = (totals / len(data.group)).tolist()
        return {
            f"{name}_ndcg@{k}": value
            for name, row in zip((primary, secondary), values)
            for k, value in zip(eval_at, row)
        }

    def export_onnx(self, path):
        """Export the float32 inference graph with feature schema and normalization."""
        from .export import export_onnx

        export_onnx(self, path)

    def save(self, path):
        """Save the scoring network, feature schema and normalization statistics."""
        torch.save(
            {
                "feature_names": self.feature_names,
                "label_col": self.label_col,
                "label2_col": self.label2_col,
                "hidden_sizes": self.hidden_sizes,
                "state": self.state_dict(),
                "best_epoch": self.best_epoch,
                "history": self.history,
            },
            path,
        )

    @classmethod
    def load(cls, path, device="cpu"):
        payload = torch.load(path, map_location="cpu", weights_only=True)
        model = cls(
            payload["feature_names"],
            payload["hidden_sizes"],
            label_col=payload.get("label_col", "label"),
            label2_col=payload.get("label2_col", "label2"),
        )
        model.load_state_dict(payload["state"])
        model.best_epoch = payload["best_epoch"]
        model.history = payload["history"]
        return model.to(device).eval()


def fit(
    train: RankingData | pd.DataFrame,
    valid: RankingData | pd.DataFrame | None = None,
    *,
    feature_names=None,
    label_col: str | None = None,
    label2_col: str | None = None,
    objective: LambdaRank2obj | None = None,
    hidden_sizes=(128, 64),
    epochs=30,
    learning_rate=1e-3,
    batch_size=32,
    max_docs=8192,
    patience=5,
    eval_at=(1, 3, 5, 10),
    device="cpu",
    seed=42,
    verbose: bool | int = False,
) -> Ranker:
    """Fit contiguous queries using two grade columns and numeric features.

    label_col and label2_col default to "label" and "label2" on DataFrames.
    Prepacked training data carries its own label names.

    Pass feature_names to select the model inputs explicitly. Validation uses the
    training feature order. RankingData inputs already carry their own schema.

    Set verbose=True to print each epoch, or a positive integer to print every
    N epochs plus the first and last. False and 0 are silent. With validation,
    progress shows both NDCGs at max(eval_at) and their weighted selection score.
    """
    if not isinstance(verbose, int) or verbose < 0:
        raise ValueError("verbose must be a boolean or a nonnegative integer")
    if label_col is None:
        label_col = train.label_col if isinstance(train, RankingData) else "label"
    if label2_col is None:
        label2_col = train.label2_col if isinstance(train, RankingData) else "label2"
    if isinstance(train, pd.DataFrame):
        train = RankingData.from_pandas(
            train, feature_names=feature_names, label_col=label_col, label2_col=label2_col
        )
    elif not isinstance(train, RankingData):
        raise TypeError("train must be a pandas DataFrame or RankingData")
    elif feature_names is not None and tuple(feature_names) != train.feature_names:
        raise ValueError("feature_names must match the supplied RankingData")
    if (label_col, label2_col) != (train.label_col, train.label2_col):
        raise ValueError("label columns must match the supplied RankingData")
    if isinstance(valid, pd.DataFrame):
        valid = RankingData.from_pandas(
            valid, feature_names=train.feature_names, label_col=label_col, label2_col=label2_col
        )
    elif valid is not None and not isinstance(valid, RankingData):
        raise TypeError("valid must be a pandas DataFrame or RankingData")

    _positive_int(epochs, "epochs")
    _positive_int(patience, "patience")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    if not eval_at:
        raise ValueError("eval_at cannot be empty")
    for k in eval_at:
        _positive_int(k, "eval_at")
    objective = objective if objective is not None else LambdaRank2obj()
    if valid is not None and train.feature_names != valid.feature_names:
        raise ValueError("validation feature names and order must match training")
    for data in (train, valid):
        if data is not None:
            _check_grades(data.label, objective.label_gain.numel())
            _check_grades(data.label2, objective.label_gain.numel())

    generator = torch.Generator().manual_seed(seed)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = Ranker(
            train.feature_names, hidden_sizes, label_col=label_col, label2_col=label2_col
        )
    std, mean = torch.std_mean(train.features, dim=0, correction=0)
    model.mean.copy_(mean)
    model.scale.copy_(torch.where(std > 0, std, 1))
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    k, w = max(eval_at), objective.weight_obj2
    best, best_state = -math.inf, None
    for epoch in range(1, epochs + 1):
        model.train()
        total = torch.zeros((), device=device)
        for x, a, b, lengths in train.batches(batch_size, max_docs, device, generator):
            optimizer.zero_grad(set_to_none=True)
            loss = objective(model(x), a, b, lengths)
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite ranking loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0, error_if_nonfinite=True)
            optimizer.step()
            total += loss.detach() * len(lengths)
        record = {"epoch": epoch, "loss": total.item() / len(train.group)}
        model.eval()
        stop = False
        if valid is None:
            model.best_epoch = epoch
        else:
            metrics = model.evaluate(
                valid, objective, eval_at, batch_size=batch_size, max_docs=max_docs
            )
            record.update(metrics)
            primary = metrics[f"{label_col}_ndcg@{k}"]
            secondary = metrics[f"{label2_col}_ndcg@{k}"]
            score = (1 - w) * primary + w * secondary
            record["validation_score"] = score
            if score > best:
                best, model.best_epoch = score, epoch
                best_state = {key: t.cpu().clone() for key, t in model.state_dict().items()}
            stop = epoch - model.best_epoch >= patience
        model.history.append(record)

        if verbose and (epoch == 1 or epoch % verbose == 0 or epoch == epochs or stop):
            line = f"Epoch {epoch}/{epochs} | train loss={record['loss']:.6f}"
            if valid is not None:
                line += (
                    f" | valid NDCG@{k} | {label_col}={primary:.5f} {label2_col}={secondary:.5f}"
                    f" | weighted={score:.5f}"
                )
                stale = epoch - model.best_epoch
                line += f" | patience {stale}/{patience}" if stale else " | best"
            print(line, flush=True)
        if stop:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
        if verbose:
            prefix = "Early stopping. " if stop and epoch < epochs else ""
            print(
                f"{prefix}Restored epoch {model.best_epoch} with weighted validation NDCG@{k}={best:.5f}",
                flush=True,
            )
    return model
