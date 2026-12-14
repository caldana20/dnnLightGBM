import pytest
import torch

from dnnlightgbm import LambdaRank2obj, Ranker, RankingData, fit
from dnnlightgbm.data import _batches


def test_query_packing_and_doc_budget():
    group = torch.tensor([3, 1, 8, 2, 2, 17, 2, 3])
    seen = []
    for rows, lengths in _batches(group, 3, 8, torch.Generator().manual_seed(8)):
        assert len(rows) <= 3
        assert rows.numel() <= 8 or len(rows) == 1
        for row, length in zip(rows, lengths):
            seen.append(row[:length].tolist())
    expected = torch.arange(group.sum()).split(group.tolist())
    assert sorted(seen) == [q.tolist() for q in expected]


def test_csv_ignores_score_and_checks_contiguous_queries(tmp_path):
    path = tmp_path / "train.txt"
    path.write_text("label,label2,query_id,f2,f1,score\n1,2,a,1,4,99\n0,0,a,2,5,7\n2,1,b,3,6,8\n")
    data = RankingData.from_csv(path)
    assert data.feature_names == ("f2", "f1")
    assert data.group.tolist() == [2, 1]
    reordered = RankingData.from_csv(path, feature_names=["f1", "f2"])
    assert reordered.features[0].tolist() == [4, 1]
    with pytest.raises(ValueError, match="excluding"):
        RankingData.from_csv(path, feature_names=["label2"])
    path.write_text(path.read_text() + "1,2,a,1,4,99\n")
    with pytest.raises(ValueError, match="contiguous"):
        RankingData.from_csv(path)


@pytest.mark.parametrize("group", [[0, 3], [], [1, 1], [1.5, 1.5]])
def test_invalid_groups(group):
    with pytest.raises(ValueError, match="group"):
        RankingData(torch.ones(3, 1), [1] * 3, [2] * 3, group)


def test_training_improves_and_inference_roundtrip(tmp_path):
    def data(seed):
        x = torch.randn(320, 3, generator=torch.Generator().manual_seed(seed))
        x[:, 2] = 1
        return RankingData(x, (x[:, 0] > 0).int(), (x[:, 1] > 0).int(), [8] * 40)

    train, valid = data(1), data(2)
    obj = LambdaRank2obj(0.35)
    model = fit(
        train,
        valid,
        objective=obj,
        hidden_sizes=(16,),
        epochs=14,
        learning_rate=0.02,
        patience=6,
        batch_size=8,
        eval_at=(1, 3),
    )
    metrics = model.evaluate(valid, obj, eval_at=(1, 3), batch_size=7)
    assert metrics["label_ndcg@3"] > 0.9
    assert metrics["label2_ndcg@3"] > 0.65
    best = model.history[model.best_epoch - 1]
    for key in metrics:
        assert metrics[key] == pytest.approx(best[key])
    torch.testing.assert_close(model.mean, train.features.mean(0))
    assert model.scale[-1] == 1
    path = tmp_path / "model.pt"
    model.save(path)
    restored = Ranker.load(path)
    assert restored.history == model.history
    torch.testing.assert_close(model.predict(valid), restored.predict(valid.features, batch_size=7))
    with pytest.raises(ValueError, match="feature"):
        restored.predict(RankingData(torch.ones(1, 2), [0], [1], [1]))


def test_early_stopping_and_reproducibility():
    data = RankingData(torch.ones(4, 2), [1, 2, 1, 0], [0] * 4, [2, 2])
    model = fit(data, data, patience=2, epochs=8)
    assert model.best_epoch == 1 and len(model.history) == 3
    single = fit(data, epochs=1)
    torch.testing.assert_close(model.predict(data), single.predict(data))


@pytest.mark.parametrize("device", ["mps", "cuda"])
def test_accelerator(device):
    if not getattr(torch.backends, device).is_built() or not getattr(torch, device).is_available():
        pytest.skip(f"{device} unavailable")
    data = RankingData(torch.randn(9, 3), torch.arange(9) % 2, torch.arange(9) % 3, [5, 4])
    model = fit(data, data, device=device, epochs=1, objective=LambdaRank2obj().to(device))
    assert torch.isfinite(model.predict(data)).all()


def test_verbose_matches_history_and_silent_training(capsys):
    data = RankingData(
        torch.arange(12).reshape(6, 2),
        [0, 2, 2, 1, 1, 0],
        [1, 0, 2, 1, 0, 2],
        [3, 3],
        label_col="orders",
        label2_col="sales",
    )
    objective = LambdaRank2obj(weight_obj2=0.3)
    quiet = fit(data, data, objective=objective, eval_at=(3, 1), epochs=3)
    assert not capsys.readouterr().out
    model = fit(data, data, objective=objective, eval_at=(3, 1), epochs=3, verbose=True)
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 4
    for record, line in zip(model.history, lines):
        assert f"Epoch {record['epoch']}/3" in line
        assert f"train loss={record['loss']:.6f}" in line
        primary, secondary = record["orders_ndcg@3"], record["sales_ndcg@3"]
        assert f"valid NDCG@3 | orders={primary:.5f} sales={secondary:.5f}" in line
        assert record["validation_score"] == pytest.approx(0.7 * primary + 0.3 * secondary)
        assert f"weighted={record['validation_score']:.5f}" in line
    assert f"Restored epoch {model.best_epoch}" in lines[-1]
    assert model.history == quiet.history
    torch.testing.assert_close(model.predict(data), quiet.predict(data))


def test_verbose_interval_reports_early_stopping(capsys):
    data = RankingData(torch.ones(4, 2), [1, 2, 1, 0], [0] * 4, [2, 2])
    fit(data, data, patience=4, epochs=10, verbose=3)
    first, third, last, summary = capsys.readouterr().out.splitlines()
    assert first.startswith("Epoch 1/10") and "best" in first
    assert third.startswith("Epoch 3/10") and "patience 2/4" in third
    assert last.startswith("Epoch 5/10") and "patience 4/4" in last
    assert "Early stopping" in summary and "Restored epoch 1" in summary


def test_verbose_without_validation(capsys):
    data = RankingData(torch.ones(2, 1), [1, 2], [1, 1], [2])
    fit(data, epochs=2, verbose=0)
    assert not capsys.readouterr().out
    model = fit(data, epochs=5, verbose=2)
    assert capsys.readouterr().out.splitlines() == [
        f"Epoch {epoch}/5 | train loss={model.history[epoch - 1]['loss']:.6f}"
        for epoch in (1, 2, 4, 5)
    ]


@pytest.mark.parametrize("verbose", [-1, 0.5, "yes", None])
def test_invalid_verbose(verbose):
    data = RankingData(torch.ones(2, 1), [1, 2], [1, 1], [2])
    with pytest.raises(ValueError, match="verbose"):
        fit(data, verbose=verbose)
