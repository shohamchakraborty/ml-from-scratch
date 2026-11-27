"""Input validation shared by every model in mlscratch.

Every model's fit() and predict() starts by calling these functions, so bad
input fails immediately with a clear message instead of a confusing NumPy
error ten lines later.

Naming convention (same as scikit-learn):
- X is a 2D array of shape (n_samples, n_features): one row per example.
- y is a 1D array of shape (n_samples,): one target per row of X.
- Attributes learned during fit() end with an underscore (coef_,
  cluster_centers_, ...) and do not exist until fit() has run.
"""

import numpy as np
from numpy.typing import ArrayLike


class NotFittedError(Exception):
    """Raised when predict() (or similar) is called before fit()."""


def check_array(X: ArrayLike, name: str = "X") -> np.ndarray:
    """Convert X to a 2D float array of shape (n_samples, n_features).

    Args:
        X: Anything NumPy can turn into an array (list of lists, ndarray, ...).
        name: Name used in error messages.

    Returns:
        X as a float ndarray with exactly two dimensions.

    Raises:
        ValueError: If X is not 2D, has no rows or columns, or contains NaN/inf.
    """
    # np.asarray converts lists to arrays; it does not copy if X is already a float array.
    X = np.asarray(X, dtype=float)

    # .ndim is the number of dimensions: 1 for [1, 2, 3], 2 for [[1, 2], [3, 4]].
    if X.ndim != 2:
        raise ValueError(
            f"{name} must be 2D with shape (n_samples, n_features), but got "
            f"{X.ndim}D with shape {X.shape}. For a single feature use X.reshape(-1, 1)."
        )
    if X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError(
            f"{name} must have at least one sample and one feature, got shape {X.shape}."
        )
    # np.isfinite is False for NaN, inf and -inf; np.all checks every element.
    if not np.all(np.isfinite(X)):
        raise ValueError(f"{name} contains NaN or infinite values.")
    return X


def check_X_y(X: ArrayLike, y: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """Validate a feature matrix and its targets together.

    X goes through check_array. y is converted to an array but its dtype is
    kept, so class labels such as ["cat", "dog"] still work.

    Args:
        X: Features, shape (n_samples, n_features).
        y: Targets, shape (n_samples,).

    Returns:
        (X, y) as ndarrays.

    Raises:
        ValueError: If y is not 1D or X and y have different numbers of rows.
    """
    X = check_array(X)
    y = np.asarray(y)

    if y.ndim != 1:
        raise ValueError(
            f"y must be 1D with shape (n_samples,), but got shape {y.shape}. "
            f"If y is a column vector, use y.ravel()."
        )
    if y.shape[0] != X.shape[0]:
        raise ValueError(
            f"X and y have different numbers of samples: "
            f"X has {X.shape[0]}, y has {y.shape[0]}."
        )
    return X, y


def check_is_fitted(model: object, attribute: str) -> None:
    """Raise NotFittedError unless fit() has created `attribute` on `model`.

    Args:
        model: The model instance (usually `self`).
        attribute: An attribute that fit() sets, e.g. "coef_".

    Raises:
        NotFittedError: If the attribute does not exist yet.
    """
    # hasattr(obj, "name") is True if obj.name exists.
    if not hasattr(model, attribute):
        raise NotFittedError(
            f"This {type(model).__name__} instance is not fitted yet. "
            f"Call fit() before using this method."
        )


def check_n_features(X: np.ndarray, expected: int) -> None:
    """Check that X has as many columns as the data the model was fitted on.

    Args:
        X: A 2D array that has already been through check_array.
        expected: Number of features seen during fit().

    Raises:
        ValueError: If the column counts differ.
    """
    if X.shape[1] != expected:
        raise ValueError(
            f"X has {X.shape[1]} features, but the model was fitted with "
            f"{expected} features."
        )
