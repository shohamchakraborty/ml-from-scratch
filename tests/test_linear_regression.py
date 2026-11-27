"""Tests for mlscratch.LinearRegression.

Suggested order:
    1. pytest tests/test_linear_regression.py -v -k "gradients"     # your _gradients
    2. pytest tests/test_linear_regression.py -v -k "closed_form"   # your _closed_form
    3. pytest tests/test_linear_regression.py -v                    # everything
"""

import numpy as np
import pytest
from sklearn.datasets import make_regression
from sklearn.linear_model import LinearRegression as SklearnLinearRegression

from mlscratch import LinearRegression, NotFittedError


@pytest.fixture
def regression_data():
    """200 samples, 5 features (each roughly standard normal), noisy linear target."""
    X, y = make_regression(n_samples=200, n_features=5, noise=10.0, bias=4.0, random_state=0)
    return X, y


def _numerical_gradients(X, y, w, b, eps=1e-6):
    """Estimate the gradient by nudging each parameter a tiny bit up and down.

    Slow, but it needs no calculus, so it is an independent check of _gradients.
    """

    def loss(w, b):
        return np.mean((X @ w + b - y) ** 2)

    dw = np.zeros_like(w)
    for j in range(len(w)):
        step = np.zeros_like(w)
        step[j] = eps
        dw[j] = (loss(w + step, b) - loss(w - step, b)) / (2 * eps)
    db = (loss(w, b + eps) - loss(w, b - eps)) / (2 * eps)
    return dw, db


# --------------------------------------------------------------------------- #
# _gradients (yours)
# --------------------------------------------------------------------------- #


def test_gradients_hand_computed_example():
    # w = 0, b = 0, so y_hat = [0, 0] and e = y_hat - y = [-1, -2].
    # dw = (2/2) * (1*(-1) + 2*(-2)) = -5
    # db = (2/2) * (-1 + -2)         = -3
    X = np.array([[1.0], [2.0]])
    y = np.array([1.0, 2.0])
    dw, db = LinearRegression()._gradients(X, y, np.zeros(1), 0.0)
    np.testing.assert_allclose(dw, [-5.0])
    assert db == pytest.approx(-3.0)


def test_gradients_shapes():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 4))
    y = rng.normal(size=30)
    dw, db = LinearRegression()._gradients(X, y, np.zeros(4), 0.0)
    assert np.shape(dw) == (4,)
    assert np.ndim(db) == 0, "db should be a single number, not an array"


def test_gradients_match_numerical_estimate():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(50, 3))
    y = rng.normal(size=50)
    w = rng.normal(size=3)
    b = 0.7
    dw, db = LinearRegression()._gradients(X, y, w, b)
    dw_num, db_num = _numerical_gradients(X, y, w, b)
    np.testing.assert_allclose(dw, dw_num, rtol=1e-5, atol=1e-8)
    assert db == pytest.approx(db_num, rel=1e-5)


def test_gradients_are_zero_at_the_best_fit(regression_data):
    X, y = regression_data
    best = SklearnLinearRegression().fit(X, y)
    dw, db = LinearRegression()._gradients(X, y, best.coef_, best.intercept_)
    np.testing.assert_allclose(dw, 0.0, atol=1e-8)
    assert db == pytest.approx(0.0, abs=1e-8)


# --------------------------------------------------------------------------- #
# _closed_form (yours)
# --------------------------------------------------------------------------- #


def test_closed_form_hand_computed_example():
    # First column is the ones column. y = 1 + 2x exactly, so theta = [1, 2].
    X = np.array([[1.0, 1.0], [1.0, 2.0], [1.0, 3.0]])
    y = np.array([3.0, 5.0, 7.0])
    np.testing.assert_allclose(LinearRegression()._closed_form(X, y), [1.0, 2.0])


def test_closed_form_shape():
    rng = np.random.default_rng(0)
    theta = LinearRegression()._closed_form(rng.normal(size=(40, 6)), rng.normal(size=40))
    assert theta.shape == (6,)


def test_closed_form_recovers_exact_coefficients_without_noise():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(100, 2))
    y = 3.0 * X[:, 0] - 2.0 * X[:, 1] + 5.0
    model = LinearRegression(method="closed_form").fit(X, y)
    np.testing.assert_allclose(model.coef_, [3.0, -2.0], atol=1e-10)
    assert model.intercept_ == pytest.approx(5.0)


def test_closed_form_handles_duplicate_feature(regression_data):
    # Feature 0 appears twice, so X.T @ X has no inverse. Many weight
    # combinations fit equally well; predictions must still be the best fit.
    X, y = regression_data
    X_dup = np.column_stack([X, X[:, 0]])
    ours = LinearRegression(method="closed_form").fit(X_dup, y)
    theirs = SklearnLinearRegression().fit(X_dup, y)
    assert np.all(np.isfinite(ours.coef_))
    np.testing.assert_allclose(ours.predict(X_dup), theirs.predict(X_dup), atol=1e-6)


# --------------------------------------------------------------------------- #
# Gradient descent training loop (needs your _gradients)
# --------------------------------------------------------------------------- #


def test_gradient_descent_loss_history(regression_data):
    X, y = regression_data
    model = LinearRegression(method="gradient_descent", learning_rate=0.05, n_iters=300).fit(X, y)
    history = np.array(model.loss_history_)
    assert len(history) == 300
    # Starting at w = 0, b = 0, every prediction is 0, so the first loss is mean(y^2).
    assert history[0] == pytest.approx(np.mean(y**2))
    # With a small enough learning rate, the loss goes down at every step.
    assert np.all(np.diff(history) <= 1e-9)


def test_gradient_descent_matches_closed_form(regression_data):
    X, y = regression_data
    gd = LinearRegression(method="gradient_descent", learning_rate=0.05, n_iters=2000).fit(X, y)
    cf = LinearRegression(method="closed_form").fit(X, y)
    np.testing.assert_allclose(gd.coef_, cf.coef_, atol=1e-4)
    assert gd.intercept_ == pytest.approx(cf.intercept_, abs=1e-4)


def test_gradient_descent_diverges_on_unscaled_features():
    # One feature is ~100x larger, so the default learning rate overshoots
    # further every step. fit() must stop with a clear message, not return nan.
    rng = np.random.default_rng(0)
    X = np.column_stack([rng.normal(size=100), 100 * rng.normal(size=100)])
    y = X @ np.array([1.0, 0.01])
    model = LinearRegression(method="gradient_descent", learning_rate=0.01, n_iters=1000)
    with np.errstate(all="ignore"), pytest.raises(ValueError, match="diverged"):
        model.fit(X, y)


def test_closed_form_has_empty_loss_history(regression_data):
    X, y = regression_data
    assert LinearRegression(method="closed_form").fit(X, y).loss_history_ == []


# --------------------------------------------------------------------------- #
# Comparison with scikit-learn
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "params, atol",
    [
        ({"method": "closed_form"}, 1e-8),
        ({"method": "gradient_descent", "learning_rate": 0.05, "n_iters": 2000}, 1e-4),
    ],
)
@pytest.mark.parametrize("fit_intercept", [True, False])
def test_matches_sklearn(regression_data, params, atol, fit_intercept):
    X, y = regression_data
    ours = LinearRegression(fit_intercept=fit_intercept, **params).fit(X, y)
    theirs = SklearnLinearRegression(fit_intercept=fit_intercept).fit(X, y)
    np.testing.assert_allclose(ours.coef_, theirs.coef_, atol=atol)
    assert ours.intercept_ == pytest.approx(theirs.intercept_, abs=atol)
    np.testing.assert_allclose(ours.predict(X), theirs.predict(X), atol=10 * atol)


def test_no_intercept_means_intercept_is_zero(regression_data):
    X, y = regression_data
    for method in ("closed_form", "gradient_descent"):
        model = LinearRegression(method=method, fit_intercept=False).fit(X, y)
        assert model.intercept_ == 0.0


def test_score_matches_sklearn(regression_data):
    X, y = regression_data
    ours = LinearRegression().fit(X, y)
    theirs = SklearnLinearRegression().fit(X, y)
    assert ours.score(X, y) == pytest.approx(theirs.score(X, y))


# --------------------------------------------------------------------------- #
# API and input validation
# --------------------------------------------------------------------------- #


def test_fit_returns_self_and_sets_attributes(regression_data):
    X, y = regression_data
    model = LinearRegression()
    assert model.fit(X, y) is model
    assert model.coef_.shape == (5,)
    assert isinstance(model.intercept_, float)
    assert model.n_features_in_ == 5


def test_accepts_python_lists():
    model = LinearRegression().fit([[0], [1], [2]], [1, 3, 5])
    np.testing.assert_allclose(model.predict([[3]]), [7.0])


def test_predict_before_fit_raises():
    with pytest.raises(NotFittedError):
        LinearRegression().predict([[1.0]])


def test_predict_with_wrong_number_of_features_raises(regression_data):
    X, y = regression_data
    model = LinearRegression().fit(X, y)
    with pytest.raises(ValueError, match="features"):
        model.predict(np.zeros((3, 2)))


@pytest.mark.parametrize(
    "params, message",
    [
        ({"method": "normal_equation"}, "method"),
        ({"learning_rate": 0.0}, "learning_rate"),
        ({"n_iters": 0}, "n_iters"),
    ],
)
def test_invalid_params_raise(params, message):
    with pytest.raises(ValueError, match=message):
        LinearRegression(**params).fit([[0.0], [1.0]], [0.0, 1.0])


def test_column_vector_y_raises():
    with pytest.raises(ValueError, match="1D"):
        LinearRegression().fit([[0.0], [1.0]], [[0.0], [1.0]])


def test_mismatched_lengths_raise():
    with pytest.raises(ValueError, match="different numbers of samples"):
        LinearRegression().fit([[0.0], [1.0], [2.0]], [0.0, 1.0])
