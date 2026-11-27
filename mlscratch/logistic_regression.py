"""Binary logistic regression trained with gradient descent."""

import numpy as np
from numpy.typing import ArrayLike

from mlscratch.base import check_array, check_is_fitted, check_n_features, check_X_y
from mlscratch.utils import accuracy_score


class LogisticRegression:
    """Binary logistic regression (no regularisation), fitted by gradient descent.

    Model:  p = sigmoid(X @ coef_ + intercept_), the probability of the positive class.
    Loss:   binary cross-entropy (log loss),
            -mean(y * log(p) + (1 - y) * log(1 - p)), with y in {0, 1}.

    Labels can be any two values (0/1, -1/1, "ham"/"spam"). They are sorted,
    and the second one, classes_[1], is treated as the positive class.

    Args:
        learning_rate: Step size for gradient descent.
        n_iters: Number of gradient descent steps.
        fit_intercept: Learn an intercept. If False, the decision boundary passes through the origin.
        threshold: predict() returns the positive class when its probability is above this.

    Attributes (created by fit):
        classes_: The two labels, sorted, shape (2,).
        coef_: Weights, shape (n_features,).
        intercept_: Intercept (0.0 if fit_intercept is False).
        loss_history_: Log loss before each gradient descent step, length n_iters.
        n_features_in_: Number of features seen during fit.
    """

    def __init__(
        self,
        learning_rate: float = 0.1,
        n_iters: int = 1000,
        fit_intercept: bool = True,
        threshold: float = 0.5,
    ) -> None:
        self.learning_rate = learning_rate
        self.n_iters = n_iters
        self.fit_intercept = fit_intercept
        self.threshold = threshold

    # ----------------------------------------------------------------------- #
    # Public API
    # ----------------------------------------------------------------------- #

    def fit(self, X: ArrayLike, y: ArrayLike) -> "LogisticRegression":
        """Learn coef_ and intercept_ by gradient descent on the log loss.

        Args:
            X: Features, shape (n_samples, n_features).
            y: Labels with exactly two distinct values, shape (n_samples,).

        Returns:
            self.

        Raises:
            ValueError: If a parameter is invalid, the shapes are wrong, or y
                does not contain exactly two classes.
        """
        self._validate_params()
        X, y = check_X_y(X, y)

        # np.unique returns the distinct values, sorted: np.unique([1, 0, 1]) -> array([0, 1]).
        self.classes_ = np.unique(y)
        if len(self.classes_) != 2:
            raise ValueError(
                f"LogisticRegression is binary: y must contain exactly 2 classes, "
                f"got {len(self.classes_)}: {self.classes_}."
            )
        # Turn the labels into 0.0 / 1.0, where 1.0 means "the positive class, classes_[1]".
        y01 = (y == self.classes_[1]).astype(float)

        w = np.zeros(X.shape[1])
        b = 0.0
        self.loss_history_ = []
        for _ in range(self.n_iters):
            self.loss_history_.append(self._loss(X, y01, w, b))
            dw, db = self._gradients(X, y01, w, b)
            w = w - self.learning_rate * dw
            if self.fit_intercept:
                b = b - self.learning_rate * db

        self.coef_ = w
        self.intercept_ = float(b)
        self.n_features_in_ = X.shape[1]
        return self

    def decision_function(self, X: ArrayLike) -> np.ndarray:
        """Return the raw score z = X @ coef_ + intercept_ (the log-odds).

        z > 0 means the positive class is more likely than not.

        Args:
            X: Features, shape (n_samples, n_features).

        Returns:
            Scores, shape (n_samples,).

        Raises:
            NotFittedError: If fit() has not been called.
            ValueError: If X has a different number of features than during fit.
        """
        check_is_fitted(self, "coef_")
        X = check_array(X)
        check_n_features(X, self.n_features_in_)
        return X @ self.coef_ + self.intercept_

    def predict_proba(self, X: ArrayLike) -> np.ndarray:
        """Return the probability of each class, in the same order as classes_.

        Args:
            X: Features, shape (n_samples, n_features).

        Returns:
            Shape (n_samples, 2). Column 0 is P(classes_[0]), column 1 is
            P(classes_[1]), and each row sums to 1 (same layout as scikit-learn).
        """
        p_positive = self._sigmoid(self.decision_function(X))
        return np.column_stack([1.0 - p_positive, p_positive])

    def predict(self, X: ArrayLike) -> np.ndarray:
        """Predict a class label for each row of X.

        Args:
            X: Features, shape (n_samples, n_features).

        Returns:
            Labels taken from classes_, shape (n_samples,).
        """
        p_positive = self.predict_proba(X)[:, 1]
        # (p > threshold) is a boolean array; as integers it is 0 or 1, which
        # is exactly the position of the label to return in classes_.
        return self.classes_[(p_positive > self.threshold).astype(int)]

    def score(self, X: ArrayLike, y: ArrayLike) -> float:
        """Return the accuracy of predict(X) against y.

        Args:
            X: Features, shape (n_samples, n_features).
            y: True labels, shape (n_samples,).

        Returns:
            Fraction of correct predictions, between 0.0 and 1.0.
        """
        X, y = check_X_y(X, y)
        return accuracy_score(y, self.predict(X))

    # ----------------------------------------------------------------------- #
    # Helpers (written for you)
    # ----------------------------------------------------------------------- #

    def _validate_params(self) -> None:
        """Raise ValueError if any setting is invalid."""
        if self.learning_rate <= 0:
            raise ValueError(f"learning_rate must be > 0, got {self.learning_rate}.")
        if self.n_iters < 1:
            raise ValueError(f"n_iters must be >= 1, got {self.n_iters}.")
        if not 0 < self.threshold < 1:
            raise ValueError(f"threshold must be between 0 and 1 (exclusive), got {self.threshold}.")

    @staticmethod
    def _loss(X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float) -> float:
        """Mean log loss for 0/1 labels y, computed without overflow.

        Plugging p = sigmoid(z) into -[y*log(p) + (1-y)*log(1-p)] and
        simplifying gives log(1 + e^z) - y*z. That form never takes log(0),
        which the direct formula would when p rounds to exactly 0 or 1.
        """
        z = X @ w + b
        # np.logaddexp(0, z) = log(e^0 + e^z) = log(1 + e^z), computed so e^z never overflows.
        return float(np.mean(np.logaddexp(0.0, z) - y * z))

    # ======================================================================= #
    # YOUR TURN: implement _sigmoid and _gradients
    # ======================================================================= #

    # _sigmoid: squash any real number into a probability between 0 and 1.
    #
    #   sigmoid(z) = 1 / (1 + e^(-z))
    #
    # Input:  z, an array of any shape.
    # Return: an array of the same shape, every value in [0, 1].
    #         sigmoid(0) = 0.5, large positive z -> close to 1, large negative z -> close to 0.
    #
    # The trap: for z = -1000, e^(-z) = e^1000, which is too big for a float.
    # NumPy returns inf with an "overflow" RuntimeWarning. A test turns that
    # warning into an error, so you need a version that never overflows.
    # Two common fixes:
    #   (a) Clip z first. sigmoid(-500) is about 1e-217, already 0 for any practical
    #       purpose, and e^500 still fits in a float.
    #   (b) Use e^(-|z|), which is always between 0 and 1, with a different formula
    #       for z >= 0 and z < 0. For z < 0, multiply the top and bottom of
    #       1 / (1 + e^(-z)) by e^z to get e^z / (1 + e^z).
    #
    # Helpful NumPy:
    #   np.exp works element by element:
    #     np.exp(np.array([0.0, 1.0]))                          -> array([1.        , 2.71828183])
    #   np.clip limits values to a range:
    #     np.clip(np.array([-900, 3, 900]), -500, 500)          -> array([-500,    3,  500])
    #   np.abs is the absolute value:
    #     np.abs(np.array([-2.0, 3.0]))                         -> array([2., 3.])
    #   np.where(condition, a, b) picks from a where condition is True, else from b:
    #     np.where(np.array([True, False]), np.array([1, 2]), np.array([8, 9]))  -> array([1, 9])
    #   Arithmetic with arrays works element by element, so 1 / (1 + arr) is fine.
    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        """Return 1 / (1 + exp(-z)) element-wise, without overflow."""
        e = np.exp(-np.abs(z))
        return np.where(z >= 0, 1 / (1 + e), e / (1 + e))

    # _gradients: the gradient of the mean log loss with respect to w and b.
    #
    # Input:
    #   X  shape (n_samples, n_features)
    #   y  shape (n_samples,), values 0.0 or 1.0 (fit() has already converted the labels)
    #   w  shape (n_features,)   current weights
    #   b  float                 current intercept
    # Return:
    #   (dw, db): dw has shape (n_features,), db is a single float.
    #
    # The maths. With p = sigmoid(X @ w + b) and errors e = p - y:
    #   dw = (1/n) * X.T @ e
    #   db = (1/n) * sum(e)
    # Compare with LinearRegression: the same shape of formula, except the
    # prediction goes through the sigmoid and there is no factor of 2. That
    # is not a coincidence. sigmoid'(z) = p * (1 - p), and it cancels with the
    # 1 / (p * (1 - p)) that comes from differentiating the log terms.
    #
    # Use self._sigmoid. No Python loops.
    #
    # Helpful NumPy (same tools as LinearRegression):
    #   X @ w          (n, d) @ (d,) -> (n,)     one score per sample
    #   X.T @ e        (d, n) @ (n,) -> (d,)     one number per feature
    #   np.mean(e)     average of all elements -> a single number
    def _gradients(
        self, X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float
    ) -> tuple[np.ndarray, float]:
        """Return (dw, db), the gradient of the mean log loss with respect to w and b."""
        n = X.shape[0]
        error = self._sigmoid(X @ w + b) - y
        dw = (X.T @ error) / n
        db = np.mean(error)
        return dw, float(db)
