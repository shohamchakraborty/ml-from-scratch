"""Decision tree classifier (CART) using Gini impurity."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from mlscratch.base import check_array, check_is_fitted, check_n_features, check_X_y
from mlscratch.utils import accuracy_score


@dataclass
class Node:
    """One node of the tree.

    Every node stores what the training samples that reached it looked like.
    An internal node also stores a question, "is X[feature] <= threshold?",
    and two children: left for yes, right for no. A leaf has no children,
    and its proba is the prediction.

    (@dataclass writes __init__ for us from the fields listed below.)
    """

    proba: np.ndarray  # class probabilities of the samples at this node, shape (n_classes,)
    n_samples: int  # how many training samples reached this node
    impurity: float  # Gini impurity of those samples
    feature: int | None = None  # internal nodes: which column the question looks at
    threshold: float | None = None  # internal nodes: go left if X[feature] <= threshold
    left: "Node | None" = None
    right: "Node | None" = None

    @property
    def is_leaf(self) -> bool:
        """True if this node has no children."""
        return self.left is None


class DecisionTreeClassifier:
    """Decision tree for classification, grown greedily with Gini impurity.

    Starting with all the data at the root, repeatedly pick the single
    question "is feature j <= t?" that makes the two resulting groups as pure
    as possible, then do the same inside each group (recursion). Stop when a
    node is pure, too small, or deep enough.

    Args:
        max_depth: Maximum depth of the tree (root has depth 0). None means no limit.
        min_samples_split: A node with fewer samples than this becomes a leaf.

    Attributes (created by fit):
        tree_: The root Node.
        classes_: The distinct labels, sorted, shape (n_classes,).
        n_features_in_: Number of features seen during fit.
    """

    def __init__(self, max_depth: int | None = None, min_samples_split: int = 2) -> None:
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split

    # ----------------------------------------------------------------------- #
    # Public API
    # ----------------------------------------------------------------------- #

    def fit(self, X: ArrayLike, y: ArrayLike) -> "DecisionTreeClassifier":
        """Grow the tree on the training data.

        Args:
            X: Features, shape (n_samples, n_features).
            y: Labels, shape (n_samples,). Any values: ints, strings, ...

        Returns:
            self.

        Raises:
            ValueError: If a parameter is invalid or the shapes are wrong.
        """
        self._validate_params()
        X, y = check_X_y(X, y)
        # Encode labels as 0..n_classes-1 so they can be counted with np.bincount.
        self.classes_, y_encoded = np.unique(y, return_inverse=True)
        self.n_features_in_ = X.shape[1]
        self.tree_ = self._build(X, y_encoded, depth=0)
        return self

    def predict_proba(self, X: ArrayLike) -> np.ndarray:
        """Class probabilities: the class mix of the training samples in each row's leaf.

        Args:
            X: Features, shape (n_samples, n_features).

        Returns:
            Shape (n_samples, n_classes), columns in the order of classes_.

        Raises:
            NotFittedError: If fit() has not been called.
            ValueError: If X has a different number of features than during fit.
        """
        check_is_fitted(self, "tree_")
        X = check_array(X)
        check_n_features(X, self.n_features_in_)
        # Each row follows its own path down the tree, so a loop over rows is natural here.
        return np.array([self._leaf_for(x).proba for x in X])

    def predict(self, X: ArrayLike) -> np.ndarray:
        """Predict the most common training class in each row's leaf.

        Args:
            X: Features, shape (n_samples, n_features).

        Returns:
            Labels taken from classes_, shape (n_samples,).
        """
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]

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

    def get_depth(self) -> int:
        """Return the depth of the fitted tree (a single leaf has depth 0)."""
        check_is_fitted(self, "tree_")
        return self._depth(self.tree_)

    def get_n_leaves(self) -> int:
        """Return the number of leaves of the fitted tree."""
        check_is_fitted(self, "tree_")
        return self._n_leaves(self.tree_)

    # ----------------------------------------------------------------------- #
    # Helpers (written for you)
    # ----------------------------------------------------------------------- #

    def _validate_params(self) -> None:
        """Raise ValueError if any setting is invalid."""
        if self.max_depth is not None and (
            not isinstance(self.max_depth, (int, np.integer)) or self.max_depth < 1
        ):
            raise ValueError(f"max_depth must be None or an integer >= 1, got {self.max_depth!r}.")
        if not isinstance(self.min_samples_split, (int, np.integer)) or self.min_samples_split < 2:
            raise ValueError(
                f"min_samples_split must be an integer >= 2, got {self.min_samples_split!r}."
            )

    def _build(self, X: np.ndarray, y: np.ndarray, depth: int) -> Node:
        """Recursively grow the subtree for the samples (X, y) at the given depth."""
        # np.bincount counts each label; minlength makes sure every class gets a slot,
        # even classes that no sample at this node has.
        counts = np.bincount(y, minlength=len(self.classes_))
        node = Node(proba=counts / len(y), n_samples=len(y), impurity=self._gini(y))

        # Stopping rules: this node stays a leaf if...
        if node.impurity == 0.0:  # ...it is pure (nothing left to separate),
            return node
        if self.max_depth is not None and depth >= self.max_depth:  # ...it is deep enough,
            return node
        if len(y) < self.min_samples_split:  # ...or it has too few samples to split.
            return node

        split = self._best_split(X, y)
        if split is None:  # every feature is constant here, so no question can separate the samples
            return node

        feature, threshold = split
        goes_left = X[:, feature] <= threshold  # boolean mask; ~goes_left is its opposite
        node.feature = feature
        node.threshold = threshold
        node.left = self._build(X[goes_left], y[goes_left], depth + 1)
        node.right = self._build(X[~goes_left], y[~goes_left], depth + 1)
        return node

    def _leaf_for(self, x: np.ndarray) -> Node:
        """Walk from the root to the leaf that sample x (shape (n_features,)) lands in."""
        node = self.tree_
        while not node.is_leaf:
            node = node.left if x[node.feature] <= node.threshold else node.right
        return node

    def _depth(self, node: Node) -> int:
        """Depth of the subtree below node (0 for a leaf)."""
        if node.is_leaf:
            return 0
        return 1 + max(self._depth(node.left), self._depth(node.right))

    def _n_leaves(self, node: Node) -> int:
        """Number of leaves in the subtree below node."""
        if node.is_leaf:
            return 1
        return self._n_leaves(node.left) + self._n_leaves(node.right)

    # ======================================================================= #
    # YOUR TURN: implement _gini and _best_split
    # ======================================================================= #

    # _gini: the Gini impurity of a group of labels.
    #
    #   gini = 1 - sum over classes k of p_k ** 2
    #   where p_k is the fraction of the labels that are class k.
    #
    # Meaning: pick two labels at random (with replacement); gini is the chance
    # that they differ. 0.0 means pure (one class only). With 2 classes the
    # maximum is 0.5 (a 50/50 mix); with K classes it is 1 - 1/K.
    #
    # Input:  y, shape (n,), integers 0, 1, 2, ... (fit() already encoded the labels).
    # Return: a float. If y is empty, return 0.0 (there is nothing impure about nothing).
    #
    # Helpful NumPy:
    #   np.bincount counts how many times each integer 0, 1, 2, ... appears:
    #     np.bincount(np.array([0, 2, 2]))           -> array([1, 0, 2])
    #   Dividing an array by a number divides every element:
    #     np.array([1, 0, 2]) / 3                    -> array([0.333, 0.   , 0.667])
    #   np.sum(p ** 2) adds up the squares.
    #   len(y) is the number of labels.
    @staticmethod
    def _gini(y: np.ndarray) -> float:
        """Return the Gini impurity of the integer labels y."""
        if len(y) == 0:
            return 0.0
        p = np.bincount(y) / len(y)
        return float(1.0 - np.sum(p ** 2))

    # _best_split: find the best question "is X[:, feature] <= threshold?" for this node.
    #
    # Input:
    #   X  shape (n_samples, n_features)  the samples that reached this node
    #   y  shape (n_samples,)             their labels, integers 0..n_classes-1
    # Return:
    #   (feature, threshold) for the split with the LOWEST weighted Gini of the children:
    #       weighted = (n_left / n) * gini(y_left) + (n_right / n) * gini(y_right)
    #   where "left" means the rows with X[:, feature] <= threshold and "right" the rest.
    #   Return None if there is no possible split (every feature is constant here).
    #   feature is a plain int, threshold a plain float.
    #
    # Candidate thresholds. For each feature, take its distinct values in
    # sorted order and use the midpoints between neighbours:
    #   column [5, 1, 2, 2]  -> distinct sorted [1, 2, 5]  -> thresholds [1.5, 3.5]
    # Midpoints guarantee both children are non-empty, and they are what
    # scikit-learn uses, so the tests can compare trees.
    #
    # Ties. Loop features in order 0, 1, 2, ... and thresholds from small to
    # large, and only replace the best so far when the new one is strictly
    # lower (<, not <=). Then the first best split wins.
    #
    # Loops over features and over thresholds are fine here. Use NumPy inside
    # the loop (masks, _gini), not a loop over samples. (The simple version is
    # O(n^2) per feature. Sorting once and updating class counts as the
    # threshold moves makes it O(n log n). Be ready to explain how.)
    #
    # Helpful NumPy:
    #   np.unique gives the distinct values, sorted:
    #     np.unique(np.array([5.0, 1.0, 2.0, 2.0]))      -> array([1., 2., 5.])
    #   Midpoints of neighbours with slicing (v[:-1] = all but last, v[1:] = all but first):
    #     v = np.array([1.0, 2.0, 5.0]); (v[:-1] + v[1:]) / 2   -> array([1.5, 3.5])
    #   A column of X: X[:, j]. A mask: X[:, j] <= t. Its opposite: ~mask.
    #   y[mask] keeps the labels where mask is True; np.sum(mask) counts the Trues.
    #   self._gini(labels) gives the impurity of a group.
    #   int(...) and float(...) turn NumPy scalars into plain Python numbers.
    def _best_split(self, X: np.ndarray, y: np.ndarray) -> tuple[int, float] | None:
        """Return (feature, threshold) of the split with the lowest weighted Gini, or None."""
        n_samples, n_features = X.shape
        best_score = np.inf
        best = None

        for f in range(n_features):
            values = np.unique(X[:, f])
            thresholds = (values[:-1] + values[1:]) / 2
            thresholds = np.where(thresholds == values[1:], values[:-1], thresholds)
            for t in thresholds:
                left = X[:, f] <= t
                y_left, y_right = y[left], y[~left]
                score = (len(y_left) * self._gini(y_left)
                         + len(y_right) * self._gini(y_right)) / n_samples
                if score < best_score:
                    best_score = score
                    best = (int(f), float(t))

        return best