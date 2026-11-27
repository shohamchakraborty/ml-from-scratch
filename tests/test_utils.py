"""Tests for mlscratch.base (input validation) and mlscratch.utils (split + metrics)."""

import numpy as np
import pytest
from sklearn import metrics as skm

from mlscratch.base import (
    NotFittedError,
    check_array,
    check_is_fitted,
    check_n_features,
    check_X_y,
)
from mlscratch.utils import accuracy_score, mean_squared_error, r2_score, train_test_split

# --------------------------------------------------------------------------- #
# check_array
# --------------------------------------------------------------------------- #


def test_check_array_converts_list_to_2d_float_array():
    X = check_array([[1, 2], [3, 4], [5, 6]])
    assert isinstance(X, np.ndarray)
    assert X.dtype == float
    assert X.shape == (3, 2)


def test_check_array_rejects_1d_input():
    with pytest.raises(ValueError, match="2D"):
        check_array([1, 2, 3])


def test_check_array_rejects_3d_input():
    with pytest.raises(ValueError, match="2D"):
        check_array(np.zeros((2, 2, 2)))


def test_check_array_rejects_empty_input():
    with pytest.raises(ValueError, match="at least one"):
        check_array(np.empty((0, 3)))


def test_check_array_rejects_nan_and_inf():
    with pytest.raises(ValueError, match="NaN"):
        check_array([[1.0, np.nan]])
    with pytest.raises(ValueError, match="NaN or infinite"):
        check_array([[1.0, np.inf]])


# --------------------------------------------------------------------------- #
# check_X_y
# --------------------------------------------------------------------------- #


def test_check_X_y_returns_arrays():
    X, y = check_X_y([[1], [2], [3]], [0, 1, 0])
    assert X.shape == (3, 1)
    assert y.shape == (3,)


def test_check_X_y_rejects_column_vector_y():
    with pytest.raises(ValueError, match="1D"):
        check_X_y([[1], [2]], [[1], [2]])


def test_check_X_y_rejects_length_mismatch():
    with pytest.raises(ValueError, match="different numbers of samples"):
        check_X_y([[1], [2], [3]], [0, 1])


def test_check_X_y_keeps_string_labels():
    _, y = check_X_y([[1], [2]], ["cat", "dog"])
    assert list(y) == ["cat", "dog"]


# --------------------------------------------------------------------------- #
# check_is_fitted / check_n_features
# --------------------------------------------------------------------------- #


class _DummyModel:
    """Stand-in for a model; fit() would normally set coef_."""


def test_check_is_fitted_raises_before_fit():
    with pytest.raises(NotFittedError, match="_DummyModel"):
        check_is_fitted(_DummyModel(), "coef_")


def test_check_is_fitted_passes_after_fit():
    model = _DummyModel()
    model.coef_ = np.zeros(2)
    check_is_fitted(model, "coef_")  # must not raise


def test_check_n_features():
    check_n_features(np.zeros((5, 3)), expected=3)  # must not raise
    with pytest.raises(ValueError, match="fitted with 3 features"):
        check_n_features(np.zeros((5, 2)), expected=3)


# --------------------------------------------------------------------------- #
# train_test_split
# --------------------------------------------------------------------------- #


@pytest.fixture
def paired_data():
    """20 samples where row i of X is [2i, 2i+1] and its label is i.

    That makes it easy to check rows and labels stay paired after shuffling.
    """
    X = np.arange(40).reshape(20, 2)
    y = np.arange(20)
    return X, y


def test_split_shapes(paired_data):
    X, y = paired_data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)
    assert X_train.shape == (15, 2)
    assert X_test.shape == (5, 2)
    assert y_train.shape == (15,)
    assert y_test.shape == (5,)


def test_split_rounds_test_size_up_like_sklearn():
    X, y = np.zeros((10, 1)), np.zeros(10)
    _, X_test, _, _ = train_test_split(X, y, test_size=0.25, random_state=0)
    assert X_test.shape[0] == 3  # ceil(2.5)


def test_split_keeps_rows_paired_and_disjoint(paired_data):
    X, y = paired_data
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)
    np.testing.assert_array_equal(X_train[:, 0], 2 * y_train)
    np.testing.assert_array_equal(X_test[:, 0], 2 * y_test)
    # Every sample ends up in exactly one of the two sets.
    np.testing.assert_array_equal(np.sort(np.concatenate([y_train, y_test])), np.arange(20))


def test_split_is_reproducible_with_random_state(paired_data):
    X, y = paired_data
    first = train_test_split(X, y, random_state=42)
    second = train_test_split(X, y, random_state=42)
    for a, b in zip(first, second):
        np.testing.assert_array_equal(a, b)


def test_split_without_shuffle_keeps_order(paired_data):
    X, y = paired_data
    _, _, y_train, y_test = train_test_split(X, y, test_size=0.25, shuffle=False)
    np.testing.assert_array_equal(y_train, np.arange(15))
    np.testing.assert_array_equal(y_test, np.arange(15, 20))


@pytest.mark.parametrize("bad_size", [0, 1, -0.1, 1.5])
def test_split_rejects_bad_test_size(paired_data, bad_size):
    X, y = paired_data
    with pytest.raises(ValueError, match="test_size"):
        train_test_split(X, y, test_size=bad_size)


# --------------------------------------------------------------------------- #
# Metrics, compared against scikit-learn
# --------------------------------------------------------------------------- #


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def test_accuracy_matches_sklearn(rng):
    y_true = rng.integers(0, 3, size=100)
    y_pred = rng.integers(0, 3, size=100)
    assert accuracy_score(y_true, y_pred) == pytest.approx(skm.accuracy_score(y_true, y_pred))


def test_accuracy_with_string_labels():
    assert accuracy_score(["a", "b", "a", "c"], ["a", "b", "c", "c"]) == pytest.approx(0.75)


def test_mse_matches_sklearn(rng):
    y_true = rng.normal(size=100)
    y_pred = y_true + rng.normal(scale=0.5, size=100)
    assert mean_squared_error(y_true, y_pred) == pytest.approx(
        skm.mean_squared_error(y_true, y_pred)
    )


def test_r2_matches_sklearn(rng):
    y_true = rng.normal(size=100)
    y_pred = y_true + rng.normal(scale=0.5, size=100)
    assert r2_score(y_true, y_pred) == pytest.approx(skm.r2_score(y_true, y_pred))


def test_r2_perfect_and_mean_predictions():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    assert r2_score(y, y) == pytest.approx(1.0)
    assert r2_score(y, np.full_like(y, y.mean())) == pytest.approx(0.0)


def test_r2_constant_target_matches_sklearn():
    y_true = np.array([5.0, 5.0, 5.0])
    assert r2_score(y_true, y_true) == skm.r2_score(y_true, y_true)
    assert r2_score(y_true, [4.0, 5.0, 6.0]) == skm.r2_score(y_true, [4.0, 5.0, 6.0])


@pytest.mark.parametrize("metric", [accuracy_score, mean_squared_error, r2_score])
def test_metrics_reject_length_mismatch(metric):
    with pytest.raises(ValueError, match="different lengths"):
        metric([1, 2, 3], [1, 2])


@pytest.mark.parametrize("metric", [accuracy_score, mean_squared_error, r2_score])
def test_metrics_reject_2d_input(metric):
    with pytest.raises(ValueError, match="1D"):
        metric([[1], [2]], [[1], [2]])
