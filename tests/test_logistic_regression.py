"""Tests for mlscratch.LogisticRegression.

Suggested order:
    1. pytest tests/test_logistic_regression.py -v -k "sigmoid"     # your _sigmoid
    2. pytest tests/test_logistic_regression.py -v -k "gradients"   # your _gradients
    3. pytest tests/test_logistic_regression.py -v                  # everything
"""

import warnings

import numpy as np
import pytest
from scipy.special import expit  # scipy's sigmoid; scipy comes with scikit-learn
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression as SklearnLogisticRegression

from mlscratch import LogisticRegression, NotFittedError


@pytest.fixture
def binary_data():
    """300 samples, 4 features, two overlapping classes labelled 0 and 1.

    The classes overlap, so no line separates them perfectly and the
    unregularised log loss has a finite best solution to compare against.
    """
    X, y = make_classification(
        n_samples=300, n_features=4, n_informative=3, n_redundant=0,
        class_sep=0.8, random_state=0,
    )
    return X, y


def _sklearn_unregularised(fit_intercept=True):
    # C=np.inf means no regularisation (C is the inverse of the penalty strength).
    return SklearnLogisticRegression(C=np.inf, fit_intercept=fit_intercept, tol=1e-10, max_iter=10_000)


def _numerical_gradients(X, y, w, b, eps=1e-6):
    """Finite-difference estimate of the log loss gradient (an independent check)."""
    loss = LogisticRegression._loss
    dw = np.zeros_like(w)
    for j in range(len(w)):
        step = np.zeros_like(w)
        step[j] = eps
        dw[j] = (loss(X, y, w + step, b) - loss(X, y, w - step, b)) / (2 * eps)
    db = (loss(X, y, w, b + eps) - loss(X, y, w, b - eps)) / (2 * eps)
    return dw, db


# --------------------------------------------------------------------------- #
# _sigmoid (yours)
# --------------------------------------------------------------------------- #


def test_sigmoid_known_values():
    z = np.array([0.0, np.log(3.0), -np.log(3.0)])
    # sigmoid(log 3) = 1 / (1 + 1/3) = 0.75
    np.testing.assert_allclose(LogisticRegression._sigmoid(z), [0.5, 0.75, 0.25])


def test_sigmoid_matches_scipy():
    z = np.linspace(-30, 30, 121)
    np.testing.assert_allclose(LogisticRegression._sigmoid(z), expit(z), rtol=1e-12, atol=1e-15)


def test_sigmoid_keeps_shape():
    z = np.zeros((3, 4))
    assert LogisticRegression._sigmoid(z).shape == (3, 4)


def test_sigmoid_is_symmetric():
    z = np.linspace(-10, 10, 41)
    s = LogisticRegression._sigmoid
    np.testing.assert_allclose(s(-z), 1.0 - s(z), atol=1e-12)


def test_sigmoid_extreme_values_without_overflow():
    z = np.array([-1000.0, -50.0, 50.0, 1000.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # an overflow warning fails this test
        p = LogisticRegression._sigmoid(z)
    assert np.all(np.isfinite(p))
    assert np.all((p >= 0.0) & (p <= 1.0))
    np.testing.assert_allclose(p, [0.0, 0.0, 1.0, 1.0], atol=1e-20)


# --------------------------------------------------------------------------- #
# _gradients (yours)
# --------------------------------------------------------------------------- #


def test_gradients_hand_computed_example():
    # w = 0, b = 0, so every p = sigmoid(0) = 0.5 and e = p - y = [-0.5, 0.5].
    # dw = (1/2) * (2*(-0.5) + 4*0.5) = 0.5
    # db = (1/2) * (-0.5 + 0.5)       = 0.0
    X = np.array([[2.0], [4.0]])
    y = np.array([1.0, 0.0])
    dw, db = LogisticRegression()._gradients(X, y, np.zeros(1), 0.0)
    np.testing.assert_allclose(dw, [0.5])
    assert db == pytest.approx(0.0)


def test_gradients_shapes():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 4))
    y = (rng.random(30) > 0.5).astype(float)
    dw, db = LogisticRegression()._gradients(X, y, np.zeros(4), 0.0)
    assert np.shape(dw) == (4,)
    assert np.ndim(db) == 0, "db should be a single number, not an array"


def test_gradients_match_numerical_estimate():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(50, 3))
    y = (rng.random(50) > 0.5).astype(float)
    w = rng.normal(size=3)
    b = -0.3
    dw, db = LogisticRegression()._gradients(X, y, w, b)
    dw_num, db_num = _numerical_gradients(X, y, w, b)
    np.testing.assert_allclose(dw, dw_num, rtol=1e-5, atol=1e-8)
    assert db == pytest.approx(db_num, rel=1e-5, abs=1e-8)


def test_gradients_are_zero_at_the_best_fit(binary_data):
    X, y = binary_data
    best = _sklearn_unregularised().fit(X, y)
    dw, db = LogisticRegression()._gradients(X, y.astype(float), best.coef_[0], best.intercept_[0])
    np.testing.assert_allclose(dw, 0.0, atol=1e-6)
    assert db == pytest.approx(0.0, abs=1e-6)


# --------------------------------------------------------------------------- #
# Training loop (needs both of your methods)
# --------------------------------------------------------------------------- #


def test_loss_history(binary_data):
    X, y = binary_data
    model = LogisticRegression(learning_rate=0.1, n_iters=200).fit(X, y)
    history = np.array(model.loss_history_)
    assert len(history) == 200
    # At w = 0, b = 0 every p is 0.5, so the loss is -log(0.5) = log(2).
    assert history[0] == pytest.approx(np.log(2.0))
    assert np.all(np.diff(history) <= 1e-12)


def test_separable_data_stays_finite():
    # Perfectly separable: the weights keep growing forever, and p reaches
    # 0 or 1 exactly. Nothing may overflow or turn into nan.
    X = np.array([[-3.0], [-2.0], [-1.0], [1.0], [2.0], [3.0]])
    y = np.array([0, 0, 0, 1, 1, 1])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = LogisticRegression(learning_rate=10.0, n_iters=2000).fit(X, y)
    assert np.all(np.isfinite(model.loss_history_))
    assert np.all(np.isfinite(model.coef_))
    np.testing.assert_array_equal(model.predict(X), y)


# --------------------------------------------------------------------------- #
# Comparison with scikit-learn
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("fit_intercept", [True, False])
def test_matches_sklearn(binary_data, fit_intercept):
    X, y = binary_data
    ours = LogisticRegression(learning_rate=0.5, n_iters=5000, fit_intercept=fit_intercept).fit(X, y)
    theirs = _sklearn_unregularised(fit_intercept).fit(X, y)

    np.testing.assert_allclose(ours.coef_, theirs.coef_[0], atol=1e-3)
    assert ours.intercept_ == pytest.approx(float(theirs.intercept_[0]), abs=1e-3)
    np.testing.assert_allclose(ours.predict_proba(X), theirs.predict_proba(X), atol=1e-3)
    # Points within a hair of the boundary could flip, so allow 1 disagreement.
    assert np.sum(ours.predict(X) != theirs.predict(X)) <= 1


def test_score_matches_sklearn(binary_data):
    X, y = binary_data
    ours = LogisticRegression(learning_rate=0.5, n_iters=5000).fit(X, y)
    theirs = _sklearn_unregularised().fit(X, y)
    assert ours.score(X, y) == pytest.approx(theirs.score(X, y), abs=1 / len(y))


# --------------------------------------------------------------------------- #
# predict_proba / predict / labels
# --------------------------------------------------------------------------- #


def test_predict_proba_shape_and_rows_sum_to_one(binary_data):
    X, y = binary_data
    proba = LogisticRegression().fit(X, y).predict_proba(X)
    assert proba.shape == (300, 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    assert np.all((proba >= 0) & (proba <= 1))


def test_predict_proba_is_sigmoid_of_decision_function(binary_data):
    X, y = binary_data
    model = LogisticRegression().fit(X, y)
    np.testing.assert_allclose(model.predict_proba(X)[:, 1], expit(model.decision_function(X)))


def test_string_labels():
    X = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    y = np.array(["ham", "ham", "spam", "spam"])
    model = LogisticRegression(n_iters=500).fit(X, y)
    np.testing.assert_array_equal(model.classes_, ["ham", "spam"])
    np.testing.assert_array_equal(model.predict(X), ["ham", "ham", "spam", "spam"])


def test_minus_one_plus_one_labels(binary_data):
    X, y = binary_data
    y_pm = np.where(y == 1, 1, -1)
    model = LogisticRegression().fit(X, y_pm)
    np.testing.assert_array_equal(model.classes_, [-1, 1])
    assert set(np.unique(model.predict(X))) <= {-1, 1}


def test_higher_threshold_predicts_fewer_positives(binary_data):
    X, y = binary_data
    default = LogisticRegression(threshold=0.5).fit(X, y)
    strict = LogisticRegression(threshold=0.9).fit(X, y)
    assert np.sum(strict.predict(X) == 1) < np.sum(default.predict(X) == 1)


# --------------------------------------------------------------------------- #
# API and input validation
# --------------------------------------------------------------------------- #


def test_fit_returns_self_and_sets_attributes(binary_data):
    X, y = binary_data
    model = LogisticRegression()
    assert model.fit(X, y) is model
    assert model.coef_.shape == (4,)
    assert isinstance(model.intercept_, float)
    assert model.n_features_in_ == 4
    assert len(model.loss_history_) == model.n_iters


def test_predict_before_fit_raises():
    with pytest.raises(NotFittedError):
        LogisticRegression().predict([[1.0]])


def test_predict_with_wrong_number_of_features_raises(binary_data):
    X, y = binary_data
    model = LogisticRegression().fit(X, y)
    with pytest.raises(ValueError, match="features"):
        model.predict(np.zeros((3, 2)))


@pytest.mark.parametrize("y", [[0, 0, 0], [0, 1, 2]])
def test_non_binary_labels_raise(y):
    with pytest.raises(ValueError, match="exactly 2 classes"):
        LogisticRegression().fit([[0.0], [1.0], [2.0]], y)


@pytest.mark.parametrize(
    "params, message",
    [
        ({"learning_rate": 0.0}, "learning_rate"),
        ({"n_iters": 0}, "n_iters"),
        ({"threshold": 1.0}, "threshold"),
    ],
)
def test_invalid_params_raise(params, message):
    with pytest.raises(ValueError, match=message):
        LogisticRegression(**params).fit([[0.0], [1.0]], [0, 1])
