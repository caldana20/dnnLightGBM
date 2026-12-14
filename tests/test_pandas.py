import pandas as pd
import pytest
import torch

from dnnlightgbm import LambdaRank2obj, Ranker, RankingData, fit, ndcg_by_query


@pytest.fixture
def frame():
    return pd.DataFrame(
        {
            "query_id": ["b", "b", "b", "a", "a"],
            "label": [1, 0, 2, 1, 1],
            "label2": [0, 2, 1, 1, 2],
            "price": [2.0, 0.0, 3.0, 1.0, 2.0],
            "clicks": [1, 1, 3, 2, 4],
            "score": [99.0] * 5,
        },
        index=[44, 7, 18, 1, 2],
    )


def test_frame_roundtrip(frame, tmp_path):
    frame["clicks"] = frame.clicks.astype("Int64")
    frame["label"] = frame.label.astype("Int32")
    untouched = frame.copy()
    data = RankingData.from_pandas(frame)
    assert data.group.tolist() == [3, 2]
    assert data.feature_names == ("price", "clicks")
    assert data.label.tolist() == frame.label.tolist()
    assert data.label2.tolist() == frame.label2.tolist()
    features = list(data.feature_names)
    val = frame[frame.columns[::-1]]
    model = fit(frame, val, epochs=2)
    expected = fit(data, data, epochs=2)
    scores = model.predict(frame[features], batch_size=2)
    pd.testing.assert_index_equal(scores.index, frame.index)
    assert scores.name == "score"
    torch.testing.assert_close(torch.tensor(scores.to_numpy()), expected.predict(data))
    assert model.evaluate(val, LambdaRank2obj()) == expected.evaluate(data, LambdaRank2obj())
    assert model.history == expected.history
    model.save(tmp_path / "ranker.pt")
    restored = Ranker.load(tmp_path / "ranker.pt")
    pd.testing.assert_series_equal(scores, restored.predict(frame[features]), check_exact=False)
    pd.testing.assert_frame_equal(frame, untouched)


def test_frame_metric_order_and_alignment(frame):
    labels = frame[["query_id", "label", "label2"]]
    metrics = ndcg_by_query(labels, frame.price, eval_at=(1, 3))
    assert metrics.index.tolist() == ["b", "a"]
    assert metrics.index.name == "query_id"
    assert metrics.columns.tolist() == [
        "label_ndcg@1",
        "label_ndcg@3",
        "label2_ndcg@1",
        "label2_ndcg@3",
    ]
    expected = ndcg_by_query(RankingData.from_pandas(frame), frame.price.to_numpy(), (1, 3))
    torch.testing.assert_close(torch.tensor(metrics.to_numpy()), expected.flatten(1))
    with pytest.raises(ValueError, match="index"):
        ndcg_by_query(frame, frame.price[::-1])


def test_explicit_features_and_schema(frame):
    frame["product"] = ["a", "b", "c", "a", "d"]
    model = fit(frame, feature_names=["clicks", "price"], epochs=1)
    assert model.feature_names == ("clicks", "price")
    with pytest.raises(ValueError, match="order"):
        model.predict(frame[["price", "clicks"]])
    with pytest.raises(ValueError, match="missing feature"):
        model.evaluate(frame.drop(columns="price"), LambdaRank2obj())
    with pytest.raises(ValueError, match="numeric"):
        fit(frame)
    for name in ["query_id", "label", "label2", "score"]:
        with pytest.raises(ValueError, match="excluding"):
            fit(frame, feature_names=[name])


@pytest.mark.parametrize(
    "ids", [["a", "b", "a", "b", "b"], ["a", "", "b", "b", "c"], ["a", None, "b", "b", "c"]]
)
def test_bad_groups(frame, ids):
    with pytest.raises(ValueError, match="query_id"):
        fit(frame.assign(query_id=ids))


def test_invalid_values(frame):
    for bad in (
        frame.assign(label=0.25),
        frame.assign(label2=float("nan")),
        frame.assign(price=float("inf")),
        frame.drop(columns="label"),
        frame.rename(columns={"price": "clicks"}),
    ):
        with pytest.raises(ValueError):
            fit(bad)


def test_custom_label_names_preserve_training_and_evaluation(frame, tmp_path):
    names = {"label_col": "order grade", "label2_col": "revenue_grade"}
    custom = frame.rename(columns={"label": "order grade", "label2": "revenue_grade"})
    custom = custom[["query_id", "revenue_grade", "clicks", "order grade", "price", "score"]]
    features = ["price", "clicks"]
    objective = LambdaRank2obj(0.4)
    kwargs = {"epochs": 3, "objective": objective, "eval_at": (1, 3), "feature_names": features}
    original = fit(frame, frame, **kwargs)
    trained = fit(custom, custom, **names, **kwargs)
    scores = trained.predict(custom[features])
    pd.testing.assert_series_equal(scores, original.predict(frame[features]))
    assert trained.best_epoch == original.best_epoch
    assert "order grade_ndcg@3" in trained.history[0]
    assert "revenue_grade_ndcg@1" in trained.history[0]
    assert trained.feature_names == tuple(features)

    path = tmp_path / "custom.pt"
    trained.save(path)
    restored = Ranker.load(path)
    assert restored.label_col == "order grade"
    assert restored.label2_col == "revenue_grade"
    metrics = restored.evaluate(custom, objective, eval_at=(3,))
    daily = ndcg_by_query(custom, scores, eval_at=(3,), **names)
    assert list(daily) == ["order grade_ndcg@3", "revenue_grade_ndcg@3"]
    assert metrics == pytest.approx(daily.mean().to_dict())
    assert restored.evaluate(
        frame, objective, label_col="label", label2_col="label2"
    ) == original.evaluate(frame, objective)


def test_custom_label_loaders_and_auto_features(frame, tmp_path):
    names = {"label_col": "orders", "label2_col": "sales"}
    custom = frame.rename(columns={"label": "orders", "label2": "sales"})
    path = tmp_path / "train.csv"
    custom.to_csv(path, index=False)
    for data in (RankingData.from_pandas(custom, **names), RankingData.from_csv(path, **names)):
        assert data.feature_names == ("price", "clicks")
        assert data.label.tolist() == custom.orders.tolist()
        assert data.label2.tolist() == custom.sales.tolist()
        model = fit(data, custom, epochs=1)
        assert (model.label_col, model.label2_col) == ("orders", "sales")
    assert fit(custom, epochs=1, **names).feature_names == ("price", "clicks")
    swapped = RankingData.from_pandas(frame, label_col="label2", label2_col="label")
    assert swapped.label.tolist() == frame.label2.tolist()
    assert swapped.label2.tolist() == frame.label.tolist()


@pytest.mark.parametrize("name", ["label", "label2"])
def test_override_one_label(frame, name):
    custom = frame.rename(columns={name: "grade"})
    model = fit(custom, custom, epochs=1, **{f"{name}_col": "grade"})
    assert "grade_ndcg@1" in model.history[0]
    assert model.feature_names == ("price", "clicks")


def test_label_name_validation(frame):
    for name in ["", " ", "query_id", "label2", "missing", 12]:
        with pytest.raises(ValueError):
            fit(frame, label_col=name)
    custom = frame.rename(columns={"label": "orders"})
    with pytest.raises(ValueError, match="excluding"):
        fit(custom, label_col="orders", feature_names=["orders", "price"])
    with pytest.raises(ValueError, match="orders"):
        fit(custom, frame, label_col="orders")


def test_load_checkpoint_without_column_metadata(frame, tmp_path):
    path = tmp_path / "legacy.pt"
    model = fit(frame, epochs=1)
    model.save(path)
    payload = torch.load(path, weights_only=True)
    del payload["label_col"], payload["label2_col"]
    torch.save(payload, path)
    restored = Ranker.load(path)
    assert restored.evaluate(frame, LambdaRank2obj()) == model.evaluate(frame, LambdaRank2obj())
