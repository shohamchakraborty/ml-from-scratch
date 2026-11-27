"""K-means clustering (Lloyd's algorithm) with random and k-means++ initialisation."""

import numpy as np
from numpy.typing import ArrayLike

from mlscratch.base import check_array, check_is_fitted, check_n_features

VALID_INITS = ("k-means++", "random")


class KMeans:
    """K-means clustering.

    Splits the data into n_clusters groups by repeating two steps until the
    centroids stop moving:
        1. Assign: give each point the label of its nearest centroid.
        2. Update: move each centroid to the mean of the points assigned to it.

    The quantity being minimised is the inertia: the sum of squared distances
    from each point to its assigned centroid.

    Args:
        n_clusters: Number of clusters k.
        init: "k-means++" (spread-out starting centroids), "random" (k random
            rows of X), or an array of shape (n_clusters, n_features) to use as
            the starting centroids.
        n_init: How many times to run the algorithm from different starting
            centroids. The run with the lowest inertia is kept. If init is an
            array there is only one possible start, so only one run is done.
        max_iter: Maximum number of assign/update iterations per run.
        tol: Stop a run when the total squared centroid movement in one
            iteration is at most tol * (average variance of the features).
        random_state: Seed for reproducible results.

    Attributes (created by fit):
        cluster_centers_: Final centroids, shape (n_clusters, n_features).
        labels_: Cluster index of each training point, shape (n_samples,).
        inertia_: Sum of squared distances from points to their centroid.
        n_iter_: Number of iterations the best run used.
        n_features_in_: Number of features seen during fit.
    """

    def __init__(
        self,
        n_clusters: int = 8,
        init: str | ArrayLike = "k-means++",
        n_init: int = 10,
        max_iter: int = 300,
        tol: float = 1e-4,
        random_state: int | None = None,
    ) -> None:
        # scikit-learn convention: __init__ only stores the settings.
        # All checking and all learning happen in fit().
        self.n_clusters = n_clusters
        self.init = init
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    # ----------------------------------------------------------------------- #
    # Public API
    # ----------------------------------------------------------------------- #

    def fit(self, X: ArrayLike) -> "KMeans":
        """Cluster X and store the best of n_init runs.

        Args:
            X: Data, shape (n_samples, n_features).

        Returns:
            self, so calls can be chained: KMeans(3).fit(X).labels_

        Raises:
            ValueError: If a parameter is invalid or X has fewer rows than n_clusters.
        """
        X = check_array(X)
        self._validate_params(X)

        # One generator for all runs: each run continues the random sequence,
        # so every run starts from different centroids, yet the whole fit is
        # reproducible for a given random_state.
        rng = np.random.default_rng(self.random_state)
        n_runs = 1 if self._init_is_array() else self.n_init

        best_inertia = np.inf
        for run in range(n_runs):
            centers, labels, inertia, n_iter = self._run_once(X, rng)
            # Keep this run if it is the first one or beats the best so far.
            if run == 0 or inertia < best_inertia:
                best_inertia = inertia
                self.cluster_centers_ = centers
                self.labels_ = labels
                self.inertia_ = inertia
                self.n_iter_ = n_iter

        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X: ArrayLike) -> np.ndarray:
        """Return the index of the nearest learned centroid for each row of X.

        Args:
            X: Data, shape (n_samples, n_features).

        Returns:
            Cluster labels, shape (n_samples,).

        Raises:
            NotFittedError: If fit() has not been called.
            ValueError: If X has a different number of features than during fit.
        """
        check_is_fitted(self, "cluster_centers_")
        X = check_array(X)
        check_n_features(X, self.n_features_in_)
        return self._assign(X, self.cluster_centers_)

    def fit_predict(self, X: ArrayLike) -> np.ndarray:
        """Fit on X and return the training labels (same as fit(X).labels_).

        Args:
            X: Data, shape (n_samples, n_features).

        Returns:
            Cluster labels, shape (n_samples,).
        """
        return self.fit(X).labels_

    def score(self, X: ArrayLike) -> float:
        """Return minus the inertia of X under the learned centroids.

        Higher is better, which is why it is negated (scikit-learn does the same).

        Args:
            X: Data, shape (n_samples, n_features).

        Returns:
            -(sum of squared distances from each row of X to its nearest centroid).
        """
        labels = self.predict(X)
        X = check_array(X)
        return -self._inertia(X, self.cluster_centers_, labels)

    # ----------------------------------------------------------------------- #
    # Helpers (written for you)
    # ----------------------------------------------------------------------- #

    def _init_is_array(self) -> bool:
        """True if the user passed starting centroids instead of a strategy name."""
        return not isinstance(self.init, str)

    def _validate_params(self, X: np.ndarray) -> None:
        """Raise ValueError if any setting is invalid for this X."""
        if not isinstance(self.n_clusters, (int, np.integer)) or self.n_clusters < 1:
            raise ValueError(f"n_clusters must be a positive integer, got {self.n_clusters!r}.")
        if X.shape[0] < self.n_clusters:
            raise ValueError(
                f"n_samples={X.shape[0]} must be >= n_clusters={self.n_clusters}."
            )
        if self._init_is_array():
            init = check_array(self.init, name="init")
            expected = (self.n_clusters, X.shape[1])
            if init.shape != expected:
                raise ValueError(
                    f"init array must have shape (n_clusters, n_features) = {expected}, "
                    f"got {init.shape}."
                )
        elif self.init not in VALID_INITS:
            raise ValueError(f"init must be one of {VALID_INITS} or an array, got {self.init!r}.")
        if self.n_init < 1:
            raise ValueError(f"n_init must be >= 1, got {self.n_init}.")
        if self.max_iter < 1:
            raise ValueError(f"max_iter must be >= 1, got {self.max_iter}.")
        if self.tol < 0:
            raise ValueError(f"tol must be >= 0, got {self.tol}.")

    def _init_centroids(self, X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Return starting centroids, shape (n_clusters, n_features)."""
        if self._init_is_array():
            # .copy() so the algorithm never changes the array the user passed in.
            return check_array(self.init, name="init").copy()
        if self.init == "random":
            return self._init_random(X, rng)
        return self._init_kmeans_plus_plus(X, rng)

    def _init_random(self, X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Pick n_clusters different rows of X at random."""
        # rng.choice(10, size=3, replace=False) -> e.g. array([7, 2, 5]): 3 distinct indices.
        indices = rng.choice(X.shape[0], size=self.n_clusters, replace=False)
        return X[indices].copy()

    def _init_kmeans_plus_plus(self, X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """k-means++: pick centroids that are spread out.

        The first centroid is a random row of X. Each next centroid is a row
        of X chosen with probability proportional to its squared distance to
        the nearest centroid picked so far, so far-away points are likely to
        be picked and points next to an existing centroid almost never are.
        """
        n_samples, n_features = X.shape
        centers = np.empty((self.n_clusters, n_features))

        centers[0] = X[rng.integers(n_samples)]
        # closest_sq[i] = squared distance from X[i] to its nearest chosen centroid.
        # X - centers[0] broadcasts one row against every row of X: shape (n_samples, n_features).
        closest_sq = np.sum((X - centers[0]) ** 2, axis=1)

        for c in range(1, self.n_clusters):
            total = closest_sq.sum()
            if total == 0:
                # Every point sits on a chosen centroid (duplicate points); any row will do.
                index = rng.integers(n_samples)
            else:
                # p= gives each index a probability; the probabilities must sum to 1.
                index = rng.choice(n_samples, p=closest_sq / total)
            centers[c] = X[index]
            # Only the new centroid can make a point's nearest distance smaller.
            dist_to_new = np.sum((X - centers[c]) ** 2, axis=1)
            closest_sq = np.minimum(closest_sq, dist_to_new)

        return centers

    def _run_once(
        self, X: np.ndarray, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray, float, int]:
        """One full k-means run from fresh starting centroids.

        Returns:
            (centers, labels, inertia, n_iter) for this run.
        """
        centers = self._init_centroids(X, rng)
        # Scale tol by the data's spread so it means the same thing whether
        # features are in millimetres or kilometres (scikit-learn does this too).
        tol = self.tol * np.mean(np.var(X, axis=0))

        n_iter = 0
        for n_iter in range(1, self.max_iter + 1):
            labels = self._assign(X, centers)
            new_centers = self._update(X, labels, centers)
            shift = np.sum((new_centers - centers) ** 2)
            centers = new_centers
            if shift <= tol:
                break

        # Re-assign once more so labels match the final centroids exactly.
        labels = self._assign(X, centers)
        return centers, labels, self._inertia(X, centers, labels), n_iter

    @staticmethod
    def _inertia(X: np.ndarray, centers: np.ndarray, labels: np.ndarray) -> float:
        """Sum of squared distances from each row of X to its assigned centroid."""
        # centers[labels] picks one centroid per sample: shape (n_samples, n_features).
        return float(np.sum((X - centers[labels]) ** 2))

    # ======================================================================= #
    # YOUR TURN: implement _assign and _update
    # ======================================================================= #

    # _assign is the "assignment" step.
    #
    # Input:
    #   X        shape (n_samples, n_features)   the data
    #   centers  shape (n_clusters, n_features)  current centroids
    # Return:
    #   labels   shape (n_samples,), integer dtype. labels[i] is the index
    #            (0 .. n_clusters-1) of the centroid closest to X[i].
    #
    # Don't use a Python loop over samples. Use broadcasting to compute all
    # n_samples x n_clusters squared distances at once.
    #
    # Helpful NumPy:
    #   Add a size-1 axis with None (same as np.newaxis):
    #     np.zeros((5, 2))[:, None, :].shape                   -> (5, 1, 2)
    #   Broadcasting: size-1 axes stretch to match the other array:
    #     (np.zeros((5, 1, 2)) - np.zeros((1, 3, 2))).shape    -> (5, 3, 2)
    #   np.sum(a, axis=k) adds along axis k and removes it:
    #     np.sum(np.ones((5, 3, 2)), axis=2).shape             -> (5, 3)
    #   np.argmin(a, axis=1) gives the position of the smallest value in each row:
    #     np.argmin(np.array([[3, 1, 2], [0, 5, 4]]), axis=1)  -> array([1, 0])
    #
    # Tip: skip np.sqrt. The nearest centroid by squared distance is also the
    # nearest by distance, and squaring is cheaper than a square root.
    def _assign(self, X: np.ndarray, centers: np.ndarray) -> np.ndarray:
        """Return the index of the nearest centroid for every row of X."""
        diff = X[:, None, :] - centers[None, :, :]   # (n_samples, n_clusters, n_features)
        sq_dist = np.sum(diff ** 2, axis=2)          # (n_samples, n_clusters)
        return np.argmin(sq_dist, axis=1)            # (n_samples,)

    # _update is the "update" step.
    #
    # Input:
    #   X        shape (n_samples, n_features)
    #   labels   shape (n_samples,)              the output of _assign
    #   centers  shape (n_clusters, n_features)  centroids before this step
    # Return:
    #   new_centers  shape (n_clusters, n_features). Row j is the mean of the
    #                rows of X whose label is j.
    #
    # Edge case, an "empty cluster": if no point has label j, there is no mean
    # (NumPy would return nan and print a warning). Keep the old centroid
    # centers[j] for that cluster instead.
    #
    # Return a new array; don't change `centers` itself.
    # A Python loop over the clusters is fine here, because n_clusters is small.
    #
    # Helpful NumPy:
    #   Comparing an array with a number gives a boolean "mask":
    #     np.array([0, 1, 0]) == 0                    -> array([ True, False,  True])
    #   Indexing with a mask keeps the rows where it is True:
    #     X[np.array([True, False, True])]            -> rows 0 and 2 of X
    #   .mean(axis=0) averages the rows, giving one value per column:
    #     np.array([[1, 2], [3, 4]]).mean(axis=0)     -> array([2., 3.])
    #   np.any(mask) is True if at least one element is True:
    #     np.any(np.array([False, False]))            -> False
    #   .copy() makes an independent array; changing it leaves the original alone:
    #     new_centers = centers.copy()
    def _update(self, X: np.ndarray, labels: np.ndarray, centers: np.ndarray) -> np.ndarray:
        """Return new centroids: the mean of each cluster's points."""
        new_centers = centers.copy()
        for j in range(len(centers)):
            mask = labels == j
            if np.any(mask):
                new_centers[j] = X[mask].mean(axis=0)
        return new_centers