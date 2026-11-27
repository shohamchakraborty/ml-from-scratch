"""k-nearest neighbours classifier with Euclidean distance and majority vote."""

import numpy as np
from numpy.typing import ArrayLike

from mlscratch.base import check_array, check_is_fitted, check_n_features, check_X_y
from mlscratch.utils import accuracy_score


class KNNClassifier:
    """k-nearest neighbours classification.

    There is no training step: fit() just stores the data. To predict a
    point, find the k training points closest to it (Euclidean distance) and
    return the most common label among them.

    Because it relies on distances, features with large ranges dominate.
    Scale features to similar ranges before using it.

    Args:
        n_neighbors: k, the number of neighbours that vote.

    Attributes (created by fit):
        X_train_: The stored training features, shape (n_samples, n_features).
        classes_: The distinct labels, sorted, shape (n_classes,).
        n_features_in_: Number of features seen during fit.
    """

    def __init__(self, n_neighbors: int = 5) -> None:
        self.n_neighbors = n_neighbors

    # ----------------------------------------------------------------------- #
    # Public API
    # ----------------------------------------------------------------------- #

    def fit(self, X: ArrayLike, y: ArrayLike) -> "KNNClassifier":
        """Store the training data.

        Args:
            X: Features, shape (n_samples, n_features).
            y: Labels, shape (n_samples,). Any values: ints, strings, ...

        Returns:
            self.

        Raises:
            ValueError: If n_neighbors is not a positive integer no larger than n_samples.
        """
        X, y = check_X_y(X, y)
        if not isinstance(self.n_neighbors, (int, np.integer)) or self.n_neighbors < 1:
            raise ValueError(f"n_neighbors must be a positive integer, got {self.n_neighbors!r}.")
        if self.n_neighbors > X.shape[0]:
            raise ValueError(
                f"n_neighbors={self.n_neighbors} is larger than the number of "
                f"training samples ({X.shape[0]})."
            )

        self.X_train_ = X
        # return_inverse=True also gives each label's position in classes_, so labels
        # become 0..n_classes-1 integers that are easy to count:
        #   np.unique(["b", "a", "b"], return_inverse=True) -> (array(['a', 'b']), array([1, 0, 1]))
        self.classes_, self._y_encoded = np.unique(y, return_inverse=True)
        self.n_features_in_ = X.shape[1]
        return self

    def kneighbors(self, X: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
        """Find the n_neighbors nearest training points for each row of X.

        Args:
            X: Query points, shape (n_queries, n_features).

        Returns:
            (distances, indices), both shape (n_queries, n_neighbors), sorted
            nearest first. indices[i, j] is a row number in X_train_.

        Raises:
            NotFittedError: If fit() has not been called.
            ValueError: If X has a different number of features than during fit.
        """
        check_is_fitted(self, "X_train_")
        X = check_array(X)
        check_n_features(X, self.n_features_in_)

        distances = self._euclidean_distances(X, self.X_train_)  # (n_queries, n_train)
        # argsort along each row gives the column order from nearest to farthest.
        # "stable" keeps equally distant points in training order, so results are repeatable.
        # (For big data, np.argpartition finds the k smallest without sorting the whole row.)
        indices = np.argsort(distances, axis=1, kind="stable")[:, : self.n_neighbors]
        # take_along_axis picks, row by row, the distances at those column indices.
        nearest = np.take_along_axis(distances, indices, axis=1)
        return nearest, indices

    def predict_proba(self, X: ArrayLike) -> np.ndarray:
        """Fraction of the k neighbours that belong to each class.

        Args:
            X: Query points, shape (n_queries, n_features).

        Returns:
            Shape (n_queries, n_classes), columns in the order of classes_.
            Each row sums to 1.
        """
        _, indices = self.kneighbors(X)
        # Fancy indexing with a 2D index array gives a 2D result:
        # neighbor_labels[i, j] = encoded label of the j-th neighbour of query i.
        neighbor_labels = self._y_encoded[indices]  # (n_queries, n_neighbors)

        n_classes = len(self.classes_)
        votes = np.zeros((indices.shape[0], n_classes))
        # Loop over classes (few), not over training points or queries.
        for c in range(n_classes):
            votes[:, c] = np.sum(neighbor_labels == c, axis=1)
        return votes / self.n_neighbors

    def predict(self, X: ArrayLike) -> np.ndarray:
        """Predict the majority label among the k nearest neighbours.

        Ties go to the class that comes first in classes_ (scikit-learn does the same).

        Args:
            X: Query points, shape (n_queries, n_features).

        Returns:
            Labels taken from classes_, shape (n_queries,).
        """
        # Call predict_proba first: it runs the "is fitted?" check before we touch classes_.
        proba = self.predict_proba(X)
        # argmax returns the first position of the largest value, which gives the tie rule.
        return self.classes_[np.argmax(proba, axis=1)]

    def score(self, X: ArrayLike, y: ArrayLike) -> float:
        """Return the accuracy of predict(X) against y.

        Args:
            X: Query points, shape (n_queries, n_features).
            y: True labels, shape (n_queries,).

        Returns:
            Fraction of correct predictions, between 0.0 and 1.0.
        """
        X, y = check_X_y(X, y)
        return accuracy_score(y, self.predict(X))

    # ======================================================================= #
    # YOUR TURN: implement _euclidean_distances
    # ======================================================================= #

    # _euclidean_distances: every distance between the rows of A and the rows of B.
    #
    # Input:
    #   A  shape (n_a, n_features)   e.g. the query points
    #   B  shape (n_b, n_features)   e.g. the training points
    # Return:
    #   D  shape (n_a, n_b), where D[i, j] = sqrt(sum((A[i] - B[j]) ** 2)).
    #      Not squared: kneighbors returns real distances, like scikit-learn.
    #
    # Rules:
    #   - No Python loops at all.
    #   - Don't build the (n_a, n_b, n_features) array of differences you used in
    #     KMeans._assign. With 10,000 queries, 100,000 training points and 100
    #     features, that array is 10^11 floats (800 GB). A test checks peak memory.
    #
    # The trick: expand the square, the same way as (a - b)^2 = a^2 - 2ab + b^2:
    #   ||a - b||^2 = ||a||^2 - 2 * (a . b) + ||b||^2
    # Each of the three terms can be computed for all pairs without a 3D array:
    #   ||a||^2 for every row of A     -> shape (n_a,)
    #   a . b   for every pair (i, j)  -> shape (n_a, n_b)   one matrix multiplication
    #   ||b||^2 for every row of B     -> shape (n_b,)
    # Then broadcast them together into (n_a, n_b).
    #
    # Rounding trap: for a point and itself, the three terms cancel to about
    # 0, but rounding can make the result slightly negative, e.g. -1e-12.
    # np.sqrt of a negative number is nan. Clamp at 0 before the sqrt.
    #
    # Helpful NumPy:
    #   np.sum(A ** 2, axis=1): squared length of each row:
    #     np.sum(np.array([[3.0, 4.0], [1.0, 0.0]]) ** 2, axis=1)   -> array([25.,  1.])
    #   A @ B.T: every row of A dotted with every row of B:
    #     (np.zeros((4, 3)) @ np.zeros((6, 3)).T).shape              -> (4, 6)
    #   [:, None] turns shape (n,) into a column (n, 1); [None, :] into a row (1, n).
    #   A (4, 1) column plus a (1, 6) row broadcasts to (4, 6):
    #     (np.zeros((4, 1)) + np.zeros((1, 6))).shape                -> (4, 6)
    #   np.maximum(x, 0.0): element-wise max, turns negatives into 0:
    #     np.maximum(np.array([-1e-12, 2.0]), 0.0)                   -> array([0., 2.])
    #   np.sqrt: element-wise square root.
    @staticmethod
    def _euclidean_distances(A: np.ndarray, B: np.ndarray) -> np.ndarray:
        """Return the (n_a, n_b) matrix of Euclidean distances between rows of A and rows of B."""
        a_sq = np.sum(A ** 2, axis=1)[:, None]    # (n_a, 1)
        b_sq = np.sum(B ** 2, axis=1)[None, :]    # (1, n_b)
        sq = a_sq - 2 * (A @ B.T) + b_sq          # (n_a, n_b)
        return np.sqrt(np.maximum(sq, 0.0))
