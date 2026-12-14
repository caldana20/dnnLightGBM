import math

import pytest
import torch

from dnnlightgbm import LambdaRank2obj


@pytest.mark.parametrize(
    "legacy,expected",
    [
        (
            True,
            [
                [-1.166960835, -1.076736808, 0.4379578233, 1.489437342, 0.3163023591],
                [1.247719169, 0.5734852552, 0.2822265327, 0.8086012006, 0.1968826503],
            ],
        ),
        (
            False,
            [
                [0.02568358742, -0.7220636606, 0.1359296888, 0.4622790515, 0.09817128628],
                [0.5811941624, 0.3719311059, 0.08759512007, 0.2509668767, 0.06110678986],
            ],
        ),
    ],
)
def test_cpp_reference(legacy, expected):
    # caldana20/LightGBM 53b4c71 GetGradients, with and without the missing
    # primary reciprocal restored. C++ uses a 2^20-bin sigmoid lookup table.
    obj = LambdaRank2obj(0.3, 3, 2, legacy_primary_dcg=legacy)
    g, h = obj.derivatives(
        torch.tensor([[0.5, 0.5, -0.1, 0.4, 0.0]], dtype=torch.double),
        torch.tensor([[2, 2, 0, 1, 1]]),
        torch.tensor([[0, 2, 3, 1, 0]]),
    )
    torch.testing.assert_close(
        torch.cat((g, h)), torch.tensor(expected, dtype=torch.double), atol=3e-5, rtol=5e-5
    )


def test_two_document_closed_form_and_stable_ties():
    obj = LambdaRank2obj(0, lambdarank_norm=False, sigmoid=1.5)
    scores = torch.zeros(1, 2, requires_grad=True)
    a, b = torch.tensor([[0, 3]]), torch.tensor([[2, 0]])
    delta = 1 - 1 / math.log2(3)
    loss = obj(scores, a, b)
    loss.backward()
    assert loss.item() == pytest.approx(delta * math.log(2))
    grad, hess = obj.derivatives(scores, a, b)
    torch.testing.assert_close(grad, torch.tensor([[1.0, -1.0]]) * (0.75 * delta))
    torch.testing.assert_close(hess, torch.full_like(scores, 0.25 * 1.5**2 * delta))
    torch.testing.assert_close(grad, scores.grad)


def test_secondary_only_compares_equal_primary_labels():
    scores = torch.tensor([[1.0, 0.0, -1.0]])
    a, b = torch.tensor([[2, 1, 1]]), torch.tensor([[0, 1, 3]])
    obj = LambdaRank2obj(1, lambdarank_truncation_level_obj2=2)
    g, h = obj.derivatives(scores, a, b)
    assert g[0, 0] == h[0, 0] == 0
    assert g[0, 1] > 0 and g[0, 2] == -g[0, 1]
    assert LambdaRank2obj(1, lambdarank_truncation_level_obj2=1)(scores, a, b) == 0
    assert LambdaRank2obj(0, lambdarank_truncation_level=1)(scores, a, b) > 0


@pytest.mark.parametrize("norm", [True, False])
def test_query_isolation_chunks_interpolation_and_padding(norm):
    rng = torch.Generator().manual_seed(12)
    scores = torch.randn(4, 27, generator=rng, dtype=torch.double)
    a, b = torch.randint(4, (2, 4, 27), generator=rng)
    lengths = [27, 13, 1, 9]
    for i, n in enumerate(lengths):
        scores[i, n:], a[i, n:], b[i, n:] = torch.nan, -1, -1
    scores.requires_grad_()
    obj = LambdaRank2obj(0.4, 4, 9, norm, chunk_size=3)
    g, h = obj.derivatives(scores, a, b, lengths)
    obj(scores, a, b, lengths).backward()
    torch.testing.assert_close(scores.grad, g / len(lengths))
    assert (h >= 0).all()
    torch.testing.assert_close(g.sum(1), torch.zeros(4, dtype=g.dtype))
    for i, n in enumerate(lengths):
        args = [t[i : i + 1, :n] for t in (scores, a, b)]
        p = LambdaRank2obj(0, 4, 9, norm).derivatives(*args)
        s = LambdaRank2obj(1, 4, 9, norm).derivatives(*args)
        for actual, first, second in zip((g, h), p, s):
            torch.testing.assert_close(actual[i : i + 1, :n], 0.6 * first + 0.4 * second)
            assert not actual[i, n:].count_nonzero()


def test_ndcg_custom_gain_and_no_pairs():
    obj = LambdaRank2obj(label_gain=[0, 1, 2])
    scores = torch.zeros(2, 3, requires_grad=True)
    a = torch.tensor([[0, 2, 1], [0, 0, 0]])
    b = torch.tensor([[2, 1, 0], [0, 0, 0]])
    ndcg = obj.ndcg(scores, a, b, [3, 1], (1, 2, 10))
    expected = 2 / math.log2(3) / (2 + 1 / math.log2(3))
    assert ndcg[0, 0, 0] == 0
    assert ndcg[0, 0, 1].item() == pytest.approx(expected)
    assert (ndcg[0, 1] == 1).all() and (ndcg[1] == 1).all()
    loss = obj(scores, a * 0, b * 0)
    loss.backward()
    assert loss == 0 and not scores.grad.count_nonzero()


def test_long_query_with_extreme_margins():
    n = 10001
    scores = torch.linspace(-10000, 10000, n).unsqueeze(0).requires_grad_()
    labels = torch.arange(n).unsqueeze(0)
    loss = LambdaRank2obj(0.4, 5, 3, chunk_size=128)(scores, labels % 4, labels % 3)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(scores.grad).all()


@pytest.mark.parametrize(
    "params",
    [
        {"weight_obj2": -0.1},
        {"weight_obj2": 1.1},
        {"sigmoid": float("nan")},
        {"lambdarank_truncation_level": 0},
        {"lambdarank_truncation_level_obj2": -1},
        {"label_gain": [0, 2, 1]},
        {"label_gain": []},
        {"chunk_size": 0},
    ],
)
def test_invalid_config(params):
    with pytest.raises(ValueError):
        LambdaRank2obj(**params)


@pytest.mark.parametrize("grade", [-1, 1.5, 31, float("nan")])
def test_invalid_grades(grade):
    with pytest.raises(ValueError, match="labels"):
        LambdaRank2obj()(torch.zeros(1, 2), torch.tensor([[0, grade]]), torch.zeros(1, 2))
