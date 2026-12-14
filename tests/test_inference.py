import numpy as np
import pandas as pd
import pytest
import torch

from dnnlightgbm import OnnxRanker, RankingData, fit

onnx = pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
pytest.importorskip("onnxscript")


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    path = tmp_path_factory.mktemp("export") / "ranker.onnx"
    rng = torch.Generator().manual_seed(357)
    x = torch.randn(72, 3, generator=rng) * 4 + 25
    x[:, 1] = 7
    data = RankingData(
        x,
        torch.arange(72) % 3,
        torch.arange(72) % 4,
        [6] * 12,
        feature_names=["price", "constant", "popularity"],
    )
    model = fit(data, epochs=3, hidden_sizes=(8,))
    model.train()
    model.export_onnx(path)
    assert model.training
    assert list(path.parent.iterdir()) == [path]
    return model, x.numpy(), path


def test_onnx_scores_and_schema(exported):
    model, x, path = exported
    runtime = OnnxRanker.load(path)
    assert runtime.feature_names == model.feature_names
    for n in [0, 1, 7, 72]:
        actual = runtime.predict(x[:n], feature_names=model.feature_names, batch_size=5)
        np.testing.assert_allclose(actual, model.predict(x[:n]).numpy(), rtol=1e-5, atol=1e-5)
    with pytest.raises(ValueError, match="order"):
        runtime.predict(x, feature_names=model.feature_names[::-1])
    with pytest.raises(ValueError, match="matrix"):
        runtime.predict(x[:, :-1])
    with pytest.raises(ValueError, match="finite"):
        runtime.predict(np.full_like(x, np.nan))
    with pytest.raises(ValueError, match="batch_size"):
        runtime.predict(x, batch_size=0)


def test_reject_unknown_onnx_artifact(exported, tmp_path):
    graph = onnx.load(exported[2])
    onnx.helper.set_model_props(graph, {"format": "unknown"})
    path = tmp_path / "other.onnx"
    onnx.save_model(graph, path)
    with pytest.raises(ValueError, match="format"):
        OnnxRanker.load(path)


def test_failed_export_keeps_existing_file(exported, tmp_path):
    import copy

    model = copy.deepcopy(exported[0])
    model.scale.zero_()
    path = tmp_path / "current.onnx"
    path.write_bytes(b"old model")
    with pytest.raises(ValueError, match="statistics"):
        model.export_onnx(path)
    assert path.read_bytes() == b"old model"


def test_serving_and_training_accept_same_dataframe(exported):
    model, x, path = exported
    runtime = OnnxRanker.load(path)
    frame = pd.DataFrame(x, columns=model.feature_names)
    frame["constant"] = frame["constant"].astype("Int64")
    frame["popularity"] = frame["popularity"] > 24
    np.testing.assert_allclose(runtime.predict(frame), model.predict(frame), atol=1e-5)
    with pytest.raises(ValueError, match="order"):
        runtime.predict(frame.iloc[:, ::-1])
    frame.loc[0, "constant"] = pd.NA
    with pytest.raises(ValueError, match="finite"):
        runtime.predict(frame)
