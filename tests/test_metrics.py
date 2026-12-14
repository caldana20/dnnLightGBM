import pytest
import torch

from dnnlightgbm import LambdaRank2obj, RankingData, ndcg_by_query


def test_ndcg_by_query_preserves_order_and_custom_gains():
    group = [4, 1, 2, 3, 2]
    data = RankingData(torch.ones(12, 1), torch.arange(12) % 3, torch.arange(12) % 2, group)
    scores = torch.arange(12).flip(0)
    obj = LambdaRank2obj(label_gain=[0, 1, 2])
    actual = ndcg_by_query(data, scores.numpy(), (3, 1), objective=obj, max_docs=4)
    expected = []
    for s, a, b in zip(*(t.split(group) for t in (scores.double(), data.label, data.label2))):
        expected.append(obj.ndcg(s[None], a[None], b[None], eval_at=(3, 1)))
    torch.testing.assert_close(actual, torch.cat(expected))


def test_ndcg_by_query_rejects_missing_scores():
    data = RankingData(torch.ones(2, 1), [1, 0], [0, 1], [2])
    with pytest.raises(ValueError, match="score"):
        ndcg_by_query(data, [0.1])
