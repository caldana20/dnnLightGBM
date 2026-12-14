"""Contiguous queries on CPU, padded only for the current batch."""

import csv
from array import array

import numpy as np
import pandas as pd
import torch

from .inference import _feature_matrix
from .objective import _check_grades, _positive_int


def _label_columns(label_col, label2_col):
    names = (label_col, label2_col)
    if not all(isinstance(name, str) and name.strip() for name in names):
        raise ValueError("label_col and label2_col must be nonempty column names")
    if label_col == label2_col or "query_id" in names:
        raise ValueError("label_col, label2_col and query_id must be distinct")
    return names


def _check_columns(columns, labels):
    if len(columns) != len(set(columns)):
        raise ValueError("expected unique column names")
    missing = [name for name in ("query_id", *labels) if name not in columns]
    if missing:
        raise ValueError(f"missing ranking columns: {missing}")


def _feature_columns(columns, feature_names, labels):
    _check_columns(columns, labels)
    reserved = {"query_id", "score", *labels}
    if isinstance(feature_names, str):
        raise TypeError("feature_names must be a sequence of column names")
    names = (
        list(feature_names)
        if feature_names is not None
        else [name for name in columns if name not in reserved]
    )
    if not names or reserved.intersection(names):
        raise ValueError("expected feature columns excluding labels, query_id and score")
    if len(names) != len(set(names)):
        raise ValueError("feature names must be unique")
    missing = [name for name in names if name not in columns]
    if missing:
        raise ValueError(f"missing feature columns: {missing}")
    return names


def _frame_targets(frame, label_columns):
    """Read labels and consecutive query sizes without reordering rows."""
    _check_columns(frame.columns, label_columns)
    ids = frame["query_id"]
    if frame.empty or ids.isna().any():
        raise ValueError("expected nonempty query_id values")
    codes, queries = pd.factorize(ids, sort=False)
    if any(isinstance(q, str) and not q.strip() for q in queries):
        raise ValueError("expected nonempty query_id values")
    if (codes[1:] < codes[:-1]).any():
        raise ValueError("query_id must be contiguous. Use sort_values('query_id', kind='stable')")
    groups = torch.from_numpy(np.bincount(codes))
    labels = []
    for name in label_columns:
        series = frame[name]
        if series.dtype.kind not in "iuf":
            raise ValueError(f"{name} must contain numeric integer grades")
        grades = torch.from_numpy(series.to_numpy(dtype=np.float64, na_value=np.nan, copy=True))
        _check_grades(grades, 2**31)
        labels.append(grades.long())
    return labels[0], labels[1], groups, queries.rename("query_id")


def _groups(group, rows):
    sizes = torch.as_tensor(group, device="cpu")
    if (
        sizes.ndim != 1
        or not sizes.numel()
        or sizes.dtype == torch.bool
        or sizes.is_complex()
        or sizes.is_floating_point()
        or (sizes < 1).any()
        or sizes.sum().item() != rows
    ):
        raise ValueError("group must contain positive integer query sizes summing to row count")
    return sizes.long()


def _batches(group, batch_size, max_docs, generator=None):
    """Pack similar lengths together. Never split a query, even above max_docs."""
    _positive_int(batch_size, "batch_size")
    _positive_int(max_docs, "max_docs")
    offsets = group.cumsum(0) - group
    ids = torch.arange(len(group))
    if generator is not None:
        ids = ids[torch.randperm(len(ids), generator=generator)]
    ids = ids[group[ids].argsort(stable=True)]
    batches = []
    start = 0
    for i, size in enumerate(group[ids].tolist()):
        if i > start and (i - start >= batch_size or (i + 1 - start) * size > max_docs):
            batches.append(ids[start:i])
            start = i
    batches.append(ids[start:])
    if generator is not None:
        batches = [batches[i] for i in torch.randperm(len(batches), generator=generator)]
    for q in batches:
        lengths = group[q]
        pos = torch.arange(int(lengths.max()))
        rows = offsets[q, None] + pos
        rows.masked_fill_(pos >= lengths[:, None], 0)
        yield rows, lengths


class RankingData:
    """Flat document features, two grades and LightGBM-style group sizes."""

    def __init__(
        self,
        features,
        label,
        label2,
        group,
        *,
        feature_names=None,
        label_col="label",
        label2_col="label2",
    ):
        self.label_col, self.label2_col = _label_columns(label_col, label2_col)
        x = torch.as_tensor(features, dtype=torch.float32, device="cpu").detach()
        if x.ndim != 2 or not x.numel():
            raise ValueError("features must be a nonempty document by feature matrix")
        for chunk in x.split(16384):
            if not torch.isfinite(chunk).all():
                raise ValueError("features must be finite")
        self.features = x
        self.group = _groups(group, len(x))
        self.label = self._grades(label)
        self.label2 = self._grades(label2)
        if feature_names is None:
            feature_names = [f"f{i}" for i in range(x.size(1))]
        self.feature_names = tuple(feature_names)
        if (
            len(self.feature_names) != x.size(1)
            or len(set(self.feature_names)) != x.size(1)
            or not all(isinstance(name, str) and name for name in self.feature_names)
        ):
            raise ValueError("each feature needs a unique nonempty name")

    def _grades(self, values):
        grades = torch.as_tensor(values, device="cpu")
        if grades.shape != (len(self.features),):
            raise ValueError("each document needs one grade per objective")
        _check_grades(grades, 2**31)
        return grades.long()

    @classmethod
    def from_pandas(
        cls, frame: pd.DataFrame, *, feature_names=None, label_col="label", label2_col="label2"
    ):
        """Pack contiguous queries with two named grade columns and numeric features."""
        if not isinstance(frame, pd.DataFrame):
            raise TypeError("expected a pandas DataFrame or RankingData")
        labels = _label_columns(label_col, label2_col)
        names = _feature_columns(frame.columns, feature_names, labels)
        label, label2, group, _ = _frame_targets(frame, labels)
        return cls(
            _feature_matrix(frame[names]),
            label,
            label2,
            group,
            feature_names=names,
            label_col=label_col,
            label2_col=label2_col,
        )

    @classmethod
    def from_csv(cls, path, *, feature_names=None, label_col="label", label2_col="label2"):
        """Read the headered, query-contiguous format from gen_data.ipynb."""
        labels = _label_columns(label_col, label2_col)
        features = array("f")
        primary, secondary, group = [], [], []
        seen = set()
        previous = None
        with open(path, newline="", encoding="utf-8-sig") as f:
            reader = csv.reader(f)
            header = next(reader, [])
            names = _feature_columns(header, feature_names, labels)
            indices = [header.index(name) for name in names]
            q, a, b = map(header.index, ("query_id", *labels))
            for line, row in enumerate(reader, 2):
                if len(row) != len(header) or not row[q].strip():
                    raise ValueError(f"invalid row or empty query_id on line {line}")
                if row[q] != previous:
                    if row[q] in seen:
                        raise ValueError(f"query_id must be contiguous (line {line})")
                    seen.add(row[q])
                    previous = row[q]
                    group.append(0)
                group[-1] += 1
                try:
                    primary.append(int(row[a]))
                    secondary.append(int(row[b]))
                    features.extend(float(row[i]) for i in indices)
                except (ValueError, OverflowError) as exc:
                    raise ValueError(f"invalid numeric data on line {line}") from exc
        if not group:
            raise ValueError("no documents in CSV")
        x = torch.frombuffer(features, dtype=torch.float32).reshape(-1, len(names))
        return cls(
            x,
            primary,
            secondary,
            group,
            feature_names=names,
            label_col=label_col,
            label2_col=label2_col,
        )

    def batches(self, batch_size, max_docs, device, generator=None):
        for rows, lengths in _batches(self.group, batch_size, max_docs, generator):
            yield (
                self.features[rows].to(device),
                self.label[rows].to(device),
                self.label2[rows].to(device),
                lengths.to(device),
            )
