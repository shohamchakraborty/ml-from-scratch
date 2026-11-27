"""Helpers used around the models: splitting data and scoring predictions."""

import numpy as np
from numpy.typing import ArrayLike

from mlscratch.base import check_X_y


def train_test_split(
    X: ArrayLike,
    y: ArrayLike,
    test_size: float = 0.25,
    shuffle: bool = True,
    random_state: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split X and y into a training part and a test part.

    Rows of X and y stay paired: the same index array selects from both.

    Args:
        X: Features, shape (n_samples, n_features).
        y: Targets, shape (n_samples,).
        test_size: Fraction of samples to put in the test set, between 0 and 1.
        shuffle: Shuffle rows before splitting. If False, the last rows become the test set.
        random_state: Seed for the shuffle, so the same seed gives the same split.

    Returns:
        X_train, X_test, y_train, y_test (same order as scikit-learn).

    Raises:
        ValueError: If test_size is not in (0, 1) or leaves no training samples.
    """
    X, y = check_X_y(X, y)
    if not 0 < test_size < 1:
        raise ValueError(f"test_size must be between 0 and 1 (exclusive), got {test_size}.")

    n_samples = X.shape[0]
    # Round the test set size up, as scikit-learn does: 0.25 * 10 = 2.5 -> 3.
    n_test = int(np.ceil(test_size * n_samples))
    n_train = n_samples - n_test
    if n_train == 0:
        raise ValueError(
            f"test_size={test_size} with {n_samples} samples leaves no training samples."
        )

    if shuffle:
        # default_rng is NumPy's modern random generator.
        # rng.permutation(5) -> e.g. array([3, 0, 4, 1, 2]): the numbers 0..4 in random order.
        rng = np.random.default_rng(random_state)
        indices = rng.permutation(n_samples)
    else:
        indices = np.arange(n_samples)  # array([0, 1, ..., n_samples - 1])

    train_idx = indices[:n_train]
    test_idx = indices[n_train:]
    # Indexing with an integer array picks those rows: X[[2, 0]] is row 2 then row 0.
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def _check_targets(y_true: ArrayLike, y_pred: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """Convert both inputs to 1D arrays of equal, non-zero length."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_true.ndim != 1 or y_pred.ndim != 1:
        raise ValueError(
            f"y_true and y_pred must be 1D, got shapes {y_true.shape} and {y_pred.shape}."
        )
    if y_true.shape[0] != y_pred.shape[0]:
        raise ValueError(
            f"y_true and y_pred have different lengths: {y_true.shape[0]} and {y_pred.shape[0]}."
        )
    if y_true.shape[0] == 0:
        raise ValueError("y_true and y_pred are empty.")
    return y_true, y_pred


def accuracy_score(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Fraction of predictions that exactly match the true labels.

    Args:
        y_true: True labels, shape (n_samples,).
        y_pred: Predicted labels, shape (n_samples,).

    Returns:
        A float between 0.0 and 1.0.
    """
    y_true, y_pred = _check_targets(y_true, y_pred)
    # y_true == y_pred gives a boolean array like [True, False, True].
    # The mean of booleans is the fraction of Trues (True counts as 1, False as 0).
    return float(np.mean(y_true == y_pred))


def mean_squared_error(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Average of the squared differences between targets and predictions.

    MSE = (1/n) * sum((y_true - y_pred)^2)

    Args:
        y_true: True values, shape (n_samples,).
        y_pred: Predicted values, shape (n_samples,).

    Returns:
        A float >= 0. Zero means perfect predictions.
    """
    y_true, y_pred = _check_targets(y_true, y_pred)
    errors = y_true.astype(float) - y_pred.astype(float)
    return float(np.mean(errors**2))


def r2_score(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Coefficient of determination R^2.

    R^2 = 1 - SS_res / SS_tot, where
        SS_res = sum((y_true - y_pred)^2)        error of the model
        SS_tot = sum((y_true - mean(y_true))^2)  error of always predicting the mean

    1.0 is perfect, 0.0 is no better than predicting the mean, and it can be
    negative for a model worse than the mean.

    Args:
        y_true: True values, shape (n_samples,).
        y_pred: Predicted values, shape (n_samples,).

    Returns:
        The R^2 score as a float.
    """
    y_true, y_pred = _check_targets(y_true, y_pred)
    y_true = y_true.astype(float)
    y_pred = y_pred.astype(float)

    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)

    # If y_true is constant, SS_tot is 0 and the formula divides by zero.
    # scikit-learn returns 1.0 for a perfect fit and 0.0 otherwise; we do the same.
    if ss_tot == 0:
        return 1.0 if ss_res == 0 else 0.0
    return float(1.0 - ss_res / ss_tot)
