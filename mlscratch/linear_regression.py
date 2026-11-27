"""Linear regression, fitted with the normal equation or with gradient descent."""

import numpy as np
from numpy.typing import ArrayLike

from mlscratch.base import check_array, check_is_fitted, check_n_features, check_X_y
from mlscratch.utils import r2_score

VALID_METHODS = ("closed_form", "gradient_descent")


class LinearRegression:
    """Ordinary least squares linear regression.

    Model:  y_hat = X @ coef_ + intercept_
    Loss:   mean squared error, MSE = mean((y_hat - y) ** 2)

    Two ways to find the coefficients:
      - "closed_form": solve the least-squares problem directly (the normal
        equation). Exact, with nothing to tune, but the cost grows quickly with
        the number of features.
      - "gradient_descent": start at zero and repeatedly take a small step
        against the gradient of the MSE. Needs a learning rate and enough
        iterations, and works best when all features are on similar scales.

    Args:
        method: "closed_form" or "gradient_descent".
        fit_intercept: Learn an intercept. If False, the fitted line passes through the origin.
        learning_rate: Step size for gradient descent.
        n_iters: Number of gradient descent steps.

    Attributes (created by fit):
        coef_: Weights, shape (n_features,).
        intercept_: Intercept (0.0 if fit_intercept is False).
        loss_history_: MSE before each gradient descent step, length n_iters.
            Empty for closed_form, which has no steps.
        n_features_in_: Number of features seen during fit.
    """

    def __init__(
        self,
        method: str = "closed_form",
        fit_intercept: bool = True,
        learning_rate: float = 0.01,
        n_iters: int = 1000,
    ) -> None:
        self.method = method
        self.fit_intercept = fit_intercept
        self.learning_rate = learning_rate
        self.n_iters = n_iters

    # ----------------------------------------------------------------------- #
    # Public API
    # ----------------------------------------------------------------------- #

    def fit(self, X: ArrayLike, y: ArrayLike) -> "LinearRegression":
        """Learn coef_ and intercept_ from training data.

        Args:
            X: Features, shape (n_samples, n_features).
            y: Numeric targets, shape (n_samples,).

        Returns:
            self.

        Raises:
            ValueError: If a parameter is invalid, the shapes are wrong, or
                gradient descent diverges.
        """
        self._validate_params()
        X, y = check_X_y(X, y)
        y = y.astype(float)

        if self.method == "closed_form":
            self._fit_closed_form(X, y)
        else:
            self._fit_gradient_descent(X, y)

        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X: ArrayLike) -> np.ndarray:
        """Predict targets for X.

        Args:
            X: Features, shape (n_samples, n_features).

        Returns:
            Predictions, shape (n_samples,).

        Raises:
            NotFittedError: If fit() has not been called.
            ValueError: If X has a different number of features than during fit.
        """
        check_is_fitted(self, "coef_")
        X = check_array(X)
        check_n_features(X, self.n_features_in_)
        return X @ self.coef_ + self.intercept_

    def score(self, X: ArrayLike, y: ArrayLike) -> float:
        """Return the R^2 score of the predictions on X against y.

        Args:
            X: Features, shape (n_samples, n_features).
            y: True targets, shape (n_samples,).

        Returns:
            R^2: 1.0 is perfect, 0.0 is no better than predicting the mean of y.
        """
        X, y = check_X_y(X, y)
        return r2_score(y, self.predict(X))

    # ----------------------------------------------------------------------- #
    # Helpers (written for you)
    # ----------------------------------------------------------------------- #

    def _validate_params(self) -> None:
        """Raise ValueError if any setting is invalid."""
        if self.method not in VALID_METHODS:
            raise ValueError(f"method must be one of {VALID_METHODS}, got {self.method!r}.")
        if self.learning_rate <= 0:
            raise ValueError(f"learning_rate must be > 0, got {self.learning_rate}.")
        if self.n_iters < 1:
            raise ValueError(f"n_iters must be >= 1, got {self.n_iters}.")

    @staticmethod
    def _add_bias_column(X: np.ndarray) -> np.ndarray:
        """Put a column of ones in front of X: shape (n, d) -> (n, d + 1).

        With this column, the intercept is just one more weight: the weight
        on a feature that is always 1. That lets one solve find both.
        """
        # np.column_stack glues 1D/2D arrays together side by side as columns.
        return np.column_stack([np.ones(X.shape[0]), X])

    def _fit_closed_form(self, X: np.ndarray, y: np.ndarray) -> None:
        """Set coef_ and intercept_ with one least-squares solve."""
        if self.fit_intercept:
            theta = self._closed_form(self._add_bias_column(X), y)
            self.intercept_ = float(theta[0])  # weight on the ones column
            self.coef_ = theta[1:]             # weights on the real features
        else:
            self.coef_ = self._closed_form(X, y)
            self.intercept_ = 0.0
        self.loss_history_ = []

    def _fit_gradient_descent(self, X: np.ndarray, y: np.ndarray) -> None:
        """Set coef_ and intercept_ by n_iters steps of gradient descent."""
        # MSE is convex (bowl-shaped), so any start works. Zeros is simplest.
        w = np.zeros(X.shape[1])
        b = 0.0
        self.loss_history_ = []

        for _ in range(self.n_iters):
            loss = self._loss(X, y, w, b)
            if not np.isfinite(loss):
                raise ValueError(
                    "Gradient descent diverged: the loss became inf or nan. "
                    "Use a smaller learning_rate, or scale the features to similar ranges."
                )
            self.loss_history_.append(loss)

            dw, db = self._gradients(X, y, w, b)
            # Step downhill: the gradient points uphill, so subtract it.
            w = w - self.learning_rate * dw
            if self.fit_intercept:
                b = b - self.learning_rate * db

        self.coef_ = w
        self.intercept_ = float(b)

    @staticmethod
    def _loss(X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float) -> float:
        """Mean squared error of the predictions X @ w + b."""
        return float(np.mean((X @ w + b - y) ** 2))

    # ======================================================================= #
    # YOUR TURN: implement _gradients and _closed_form
    # ======================================================================= #

    # _gradients: the gradient of the MSE loss with respect to w and b.
    #
    # Input:
    #   X  shape (n_samples, n_features)
    #   y  shape (n_samples,)
    #   w  shape (n_features,)   current weights
    #   b  float                 current intercept
    # Return:
    #   (dw, db): dw has shape (n_features,), db is a single float.
    #
    # The maths. With predictions y_hat = X @ w + b and errors e = y_hat - y:
    #   loss = (1/n) * sum(e_i ** 2)
    #   dw   = (2/n) * X.T @ e        one number per feature
    #   db   = (2/n) * sum(e)
    # Why: by the chain rule, d(e_i ** 2)/dw = 2 * e_i * x_i (because
    # de_i/dw = x_i) and d(e_i ** 2)/db = 2 * e_i (because de_i/db = 1).
    # Average those over the n samples.
    #
    # No Python loops: X.T @ e computes sum_i(e_i * x_i) for all features at once.
    #
    # Helpful NumPy:
    #   @ is matrix multiplication. An (n, d) matrix @ a (d,) vector gives (n,):
    #     np.array([[1, 2], [3, 4]]) @ np.array([10, 1])     -> array([12, 34])
    #   .T transposes (swaps rows and columns), so (n, d) becomes (d, n):
    #     np.zeros((5, 2)).T.shape                            -> (2, 5)
    #   np.sum / np.mean reduce a whole array to one number:
    #     np.sum(np.array([1.0, 2.0, 3.0]))                   -> 6.0
    #   X.shape[0] is the number of samples n.
    def _gradients(
        self, X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float
    ) -> tuple[np.ndarray, float]:
        """Return (dw, db), the gradient of the MSE with respect to w and b."""
        
        n = X.shape[0]
        error = X @ w + b - y
        dw = (2 / n) * (X.T @ error)
        db = (2 / n) * np.sum(error)
        return dw, float(db)

    # _closed_form: solve the least-squares problem in one go.
    #
    # Input:
    #   X  shape (n_samples, n_columns). If fit_intercept is True, fit() has
    #      already put a column of ones in front, so the first value you
    #      return becomes the intercept. You don't need to handle that here.
    #   y  shape (n_samples,)
    # Return:
    #   theta  shape (n_columns,): the vector that makes sum((X @ theta - y) ** 2)
    #          as small as possible.
    #
    # The maths. Set the gradient of the loss to zero and you get the "normal equation":
    #   X.T @ X @ theta = X.T @ y,   so   theta = inverse(X.T @ X) @ X.T @ y
    #
    # Don't use np.linalg.inv. If one feature is a copy (or a combination) of
    # others, X.T @ X has no inverse. Even when it does, inverting is slower
    # and less accurate than solving. A least-squares solver handles both
    # cases. One test uses a duplicated feature to check this.
    #
    # Helpful NumPy:
    #   np.linalg.lstsq(A, b, rcond=None) finds the x that minimises
    #   sum((A @ x - b) ** 2). It returns a tuple of 4 items
    #   (solution, residuals, rank, singular_values); you need item [0].
    #     np.linalg.lstsq(np.array([[1.0, 0], [0, 2.0]]), np.array([3.0, 4.0]), rcond=None)[0]
    #                                                              -> array([3., 2.])
    #   np.linalg.solve(A, b) solves a square system A @ x = b exactly, but
    #   fails when A has no inverse:
    #     np.linalg.solve(np.array([[2.0, 0], [0, 4.0]]), np.array([2.0, 8.0]))
    #                                                              -> array([1., 2.])
    def _closed_form(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Return the least-squares solution theta of X @ theta ≈ y."""
        theta, *_ = np.linalg.lstsq(X, y, rcond=None)
        return theta
