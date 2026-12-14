import numpy as np
import pytest

from dnnlightgbm import LambdaRank2obj, lightgbm_objective


def test_lightgbm_native_parity_and_secondary_signal():
    lgb = pytest.importorskip("lightgbm")
    x = np.random.default_rng(392).normal(size=(500, 3))
    y = np.clip(np.round(x[:, 0] + 2), 0, 4)
    z = np.clip(np.round(x[:, 1] + 2), 0, 4)
    data = lgb.Dataset(x, label=y, group=[10] * 50)

    def train(objective):
        params = {
            "objective": objective,
            "num_threads": 2,
            "verbosity": -1,
            "num_leaves": 5,
            "force_col_wise": True,
        }
        return lgb.train(params, data, num_boost_round=3).predict(x)

    native = train("lambdarank")
    primary = train(lightgbm_objective(z, LambdaRank2obj(0)))
    np.testing.assert_allclose(primary, native, atol=3e-5)
    secondary = train(lightgbm_objective(z, LambdaRank2obj(1)))
    assert np.corrcoef(secondary, z)[0, 1] > 0.8


def test_tree_callback_preserves_row_order_and_applies_weights():
    class Dataset:
        def get_group(self):
            return [3, 2, 1]

        def get_label(self):
            return np.array([2, 0, 1, 1, 1, 1])

        def get_weight(self):
            return np.array([2.0, 1.0, 0.0, 1.0, 1.0, 1.0])

    callback = lightgbm_objective([1, 0, 0, 2, 0, 1])
    grad, hess = callback(np.zeros(6), Dataset())
    assert grad[0] < 0 < grad[1] and grad[3] < 0 < grad[4]
    assert grad[2] == hess[2] == grad[5] == hess[5] == 0
    assert grad[3] == -grad[4]
