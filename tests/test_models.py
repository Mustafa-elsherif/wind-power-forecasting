import json

import numpy as np

from windpower.models import GradientBoosting, Ridge


def data(n=6000, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 5))
    return X, 3 * X[:, 0] + np.sin(2 * X[:, 1]) + rng.normal(0, 0.1, n)


def test_ridge_finds_the_weights_of_a_line():
    X, _ = data()
    y = 7 + 2 * X[:, 0] - 5 * X[:, 3]
    model = Ridge(1e-6).fit(X, y)
    assert np.allclose(model.predict(X), y, atol=1e-6)


def test_boosting_learns_what_a_line_cannot():
    X, y = data()
    X_new, y_new = data(seed=1)
    boosted = GradientBoosting(150, 3).fit(X, y).predict(X_new)
    line = Ridge(0.1).fit(X, y).predict(X_new)
    assert np.abs(y_new - boosted).mean() < 0.6 * np.abs(y_new - line).mean()


def test_no_leaf_is_smaller_than_the_minimum():
    X, y = data(400)
    model = GradientBoosting(1, 3, min_leaf=60).fit(X, y)
    leaves = np.unique(model.tree_predict(model.trees[0], model.to_bins(X)), return_counts=True)[1]
    assert leaves.min() >= 60


def test_a_constant_target_gives_a_constant_forecast():
    X, _ = data(300)
    assert np.allclose(GradientBoosting(5).fit(X, np.full(300, 4.0)).predict(X), 4)


def test_a_saved_model_gives_the_same_numbers():
    X, y = data()
    model = GradientBoosting(20, 3).fit(X, y)
    again = GradientBoosting.from_dict(json.loads(json.dumps(model.to_dict())))
    assert np.array_equal(model.predict(X), again.predict(X))
