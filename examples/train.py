"""Run a self-contained demo or train on two CSVs from gen_data.ipynb."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from dnnlightgbm import LambdaRank2obj, Ranker, fit


def synthetic(queries, seed, label_col, label2_col):
    """Each row is a candidate. All rows in a query share the same ID."""
    rng = np.random.default_rng(seed)
    sizes = rng.integers(8, 32, size=queries)
    frame = pd.DataFrame(rng.normal(size=(sizes.sum(), 6)), columns=[f"f{i}" for i in range(6)])
    frame["query_id"] = np.repeat(np.arange(queries), sizes)
    frame[label_col] = np.digitize(frame["f0"], [-0.5, 0.5])
    frame[label2_col] = np.digitize(frame["f1"], [-0.5, 0.5])
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train")
    parser.add_argument("--valid")
    parser.add_argument("--label-col", default="label", help="Primary grade column")
    parser.add_argument("--label2-col", default="label2", help="Secondary grade column")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--weight-obj2", type=float, default=0.3)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument(
        "--verbose",
        nargs="?",
        const=1,
        default=0,
        type=int,
        metavar="N",
        help="Print progress each epoch or every N epochs",
    )
    parser.add_argument("--output", default="ranker.pt")
    parser.add_argument("--onnx", help="Also export a portable ONNX model to this path")
    args = parser.parse_args()
    if args.onnx and Path(args.onnx).resolve() == Path(args.output).resolve():
        parser.error("the ONNX graph and the PyTorch checkpoint need different paths")
    if bool(args.train) != bool(args.valid):
        parser.error("provide both --train and --valid or neither for synthetic data")
    if args.train:
        train = pd.read_csv(args.train, dtype={"query_id": str})
        valid = pd.read_csv(args.valid, dtype={"query_id": str})
    else:
        train = synthetic(256, 9, args.label_col, args.label2_col)
        valid = synthetic(64, 10, args.label_col, args.label2_col)

    objective = LambdaRank2obj(weight_obj2=args.weight_obj2)
    model = fit(
        train,
        valid,
        label_col=args.label_col,
        label2_col=args.label2_col,
        objective=objective,
        epochs=args.epochs,
        verbose=args.verbose,
        device=args.device,
    )
    model.save(args.output)
    print(f"Saved epoch {model.best_epoch} to {args.output}")
    restored = Ranker.load(args.output, device=args.device)
    if args.onnx:
        restored.export_onnx(args.onnx)
        print(f"Exported ONNX scorer to {args.onnx}")
    print(restored.evaluate(valid, objective))
    scored = valid[["query_id", args.label_col, args.label2_col]].copy()
    score_name = "prediction"
    while score_name in scored:
        score_name = "_" + score_name
    scored[score_name] = restored.predict(valid[list(restored.feature_names)])
    first = scored[scored["query_id"] == scored["query_id"].iloc[0]]
    print(first.nlargest(5, score_name))


if __name__ == "__main__":
    main()
