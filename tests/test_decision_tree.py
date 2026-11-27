"""Tests for mlscratch.DecisionTreeClassifier.

Suggested order:
    1. pytest tests/test_decision_tree.py -v -k "gini"         # your _gini
    2. pytest tests/test_decision_tree.py -v -k "best_split"   # your _best_split
    3. pytest tests/test_decision_tree.py -v                   # everything
"""

import numpy as np
import pytest
from sklearn.datasets import load_iris, make_classification
from sklearn.tree import DecisionTreeClassifier as SklearnDecisionTree

from mlscratch import DecisionTreeClassifier, NotFittedError, train_test_split
from mlscratch.decision_tree import Node

gini = DecisionTreeClassifier._gini


@pytest.fixture
def tree_data():
    """300 samples, 5 continuous features, 3 classes.

    scikit-learn stores features as float32 internally. Rounding our data to
    float32 first means both implementations see exactly the same numbers,
    so their trees can be compared split by split.
    """
    X, y = make_classification(
        n_samples=300, n_features=5, n_informative=3, n_redundant=0,
        n_classes=3, n_clusters_per_class=1, random_state=3,
    )
    return X.astype(np.float32).astype(np.float64), y


def _all_nodes(node):
    """Every node in the tree, root first."""
    if node.is_leaf:
        return [node]
    return [node] + _all_nodes(node.left) + _all_nodes(node.right)


# --------------------------------------------------------------------------- #
# _gini (yours)
# --------------------------------------------------------------------------- #


def test_gini_pure_is_zero():
    assert gini(np.array([1, 1, 1, 1])) == pytest.approx(0.0)


def test_gini_fifty_fifty_is_half():
    assert gini(np.array([0, 1, 0, 1])) == pytest.approx(0.5)


def test_gini_three_equal_classes():
    assert gini(np.array([0, 1, 2])) == pytest.approx(2 / 3)


def test_gini_hand_computed_mix():
    # p = [3/4, 1/4] -> 1 - (9/16 + 1/16) = 6/16
    assert gini(np.array([0, 0, 0, 1])) == pytest.approx(0.375)


def test_gini_ignores_missing_class_numbers():
    # Class 1 has no samples here. Its p is 0 and must not change the result.
    assert gini(np.array([0, 0, 2, 2])) == pytest.approx(0.5)


def test_gini_empty_is_zero():
    assert gini(np.array([], dtype=int)) == pytest.approx(0.0)


def test_gini_returns_a_number():
    assert np.ndim(gini(np.array([0, 1]))) == 0


# --------------------------------------------------------------------------- #
# _best_split (yours)
# --------------------------------------------------------------------------- #


def test_best_split_hand_computed_example():
    X = np.array([[1.0], [2.0], [3.0], [4.0]])
    y = np.array([0, 0, 1, 1])
    assert DecisionTreeClassifier()._best_split(X, y) == (0, pytest.approx(2.5))


def test_best_split_uses_midpoint_between_distinct_values():
    X = np.array([[1.0], [1.0], [3.0], [3.0]])
    y = np.array([0, 0, 1, 1])
    assert DecisionTreeClassifier()._best_split(X, y) == (0, pytest.approx(2.0))


def test_best_split_picks_the_informative_feature():
    # Feature 0 is noise; feature 1 separates the classes perfectly.
    X = np.array([[5.0, 0.0], [1.0, 1.0], [4.0, 10.0], [2.0, 11.0]])
    y = np.array([0, 0, 1, 1])
    feature, threshold = DecisionTreeClassifier()._best_split(X, y)
    assert feature == 1
    assert 1.0 < threshold < 10.0


def test_best_split_ties_go_to_first_feature():
    # Two identical columns: both give the same split, so feature 0 must win.
    X = np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]])
    y = np.array([0, 0, 1, 1])
    assert DecisionTreeClassifier()._best_split(X, y) == (0, pytest.approx(2.5))


def test_best_split_ties_go_to_smallest_threshold():
    # y = [0, 1, 0, 1]: thresholds 1.5 and 3.5 both give weighted Gini 1/3.
    X = np.array([[1.0], [2.0], [3.0], [4.0]])
    y = np.array([0, 1, 0, 1])
    assert DecisionTreeClassifier()._best_split(X, y) == (0, pytest.approx(1.5))


def test_best_split_returns_none_when_all_features_are_constant():
    X = np.array([[3.0, 7.0], [3.0, 7.0], [3.0, 7.0]])
    y = np.array([0, 1, 1])
    assert DecisionTreeClassifier()._best_split(X, y) is None


def test_best_split_returns_plain_python_types():
    X = np.array([[1.0], [2.0], [3.0], [4.0]])
    y = np.array([0, 0, 1, 1])
    feature, threshold = DecisionTreeClassifier()._best_split(X, y)
    assert type(feature) is int
    assert type(threshold) is float


def test_best_split_matches_sklearn_stump(tree_data):
    # A depth-1 scikit-learn tree makes exactly one split: the best one.
    X, y = tree_data
    stump = SklearnDecisionTree(max_depth=1, random_state=0).fit(X, y)
    feature, threshold = DecisionTreeClassifier()._best_split(X, y)
    assert feature == stump.tree_.feature[0]
    assert threshold == pytest.approx(stump.tree_.threshold[0], abs=1e-6)


# --------------------------------------------------------------------------- #
# Growing the tree (needs both of your methods)
# --------------------------------------------------------------------------- #


def test_pure_data_gives_a_single_leaf():
    model = DecisionTreeClassifier().fit([[1.0], [2.0], [3.0]], [7, 7, 7])
    assert model.tree_.is_leaf
    assert model.get_depth() == 0
    assert model.get_n_leaves() == 1


def test_unlimited_depth_fits_training_data_perfectly(tree_data):
    X, y = tree_data
    model = DecisionTreeClassifier().fit(X, y)
    assert model.score(X, y) == pytest.approx(1.0)
    assert all(leaf.impurity == 0.0 for leaf in _all_nodes(model.tree_) if leaf.is_leaf)


@pytest.mark.parametrize("max_depth", [1, 2, 3])
def test_max_depth_is_respected(tree_data, max_depth):
    X, y = tree_data
    model = DecisionTreeClassifier(max_depth=max_depth).fit(X, y)
    assert model.get_depth() <= max_depth
    assert model.get_n_leaves() <= 2**max_depth


def test_min_samples_split_is_respected(tree_data):
    X, y = tree_data
    model = DecisionTreeClassifier(min_samples_split=40).fit(X, y)
    for node in _all_nodes(model.tree_):
        if not node.is_leaf:
            assert node.n_samples >= 40


def test_children_samples_add_up(tree_data):
    X, y = tree_data
    model = DecisionTreeClassifier(max_depth=4).fit(X, y)
    for node in _all_nodes(model.tree_):
        if not node.is_leaf:
            assert node.left.n_samples + node.right.n_samples == node.n_samples
            assert node.left.n_samples > 0 and node.right.n_samples > 0


def test_identical_points_with_different_labels_become_a_leaf():
    # No question can separate these samples. The tree must stop, not recurse forever.
    model = DecisionTreeClassifier().fit([[1.0], [1.0], [1.0]], [0, 1, 1])
    assert model.tree_.is_leaf
    np.testing.assert_allclose(model.predict_proba([[1.0]]), [[1 / 3, 2 / 3]])
    np.testing.assert_array_equal(model.predict([[1.0]]), [1])


def test_predict_proba_rows_sum_to_one(tree_data):
    X, y = tree_data
    proba = DecisionTreeClassifier(max_depth=3).fit(X, y).predict_proba(X)
    assert proba.shape == (300, 3)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)


def test_string_labels():
    X = np.array([[1.0], [2.0], [10.0], [11.0]])
    y = np.array(["small", "small", "big", "big"])
    model = DecisionTreeClassifier().fit(X, y)
    np.testing.assert_array_equal(model.classes_, ["big", "small"])
    np.testing.assert_array_equal(model.predict([[0.0], [20.0]]), ["small", "big"])


def test_iris_test_accuracy():
    X, y = load_iris(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0)
    model = DecisionTreeClassifier(max_depth=4).fit(X_train, y_train)
    assert model.score(X_test, y_test) >= 0.9


# --------------------------------------------------------------------------- #
# Comparison with scikit-learn
# --------------------------------------------------------------------------- #


# These settings never reach nodes so small that two splits tie exactly
# (checked against 30 different scikit-learn random_states), so the two
# trees must be identical split for split.
@pytest.mark.parametrize(
    "params",
    [
        {"max_depth": 1},
        {"max_depth": 3},
        {"min_samples_split": 20},
        {"max_depth": 5, "min_samples_split": 20},
    ],
)
def test_matches_sklearn(tree_data, params):
    X, y = tree_data
    X_train, X_test, y_train, _ = train_test_split(X, y, random_state=0)
    ours = DecisionTreeClassifier(**params).fit(X_train, y_train)
    theirs = SklearnDecisionTree(random_state=0, **params).fit(X_train, y_train)

    assert ours.get_depth() == theirs.get_depth()
    assert ours.get_n_leaves() == theirs.get_n_leaves()
    assert ours.tree_.feature == theirs.tree_.feature[0]
    assert ours.tree_.threshold == pytest.approx(theirs.tree_.threshold[0], abs=1e-6)
    np.testing.assert_array_equal(ours.predict(X_test), theirs.predict(X_test))
    np.testing.assert_allclose(ours.predict_proba(X_test), theirs.predict_proba(X_test))


def test_full_depth_tree_matches_sklearn_shape(tree_data):
    # Grown to full depth, the tree reaches tiny nodes (e.g. 2 samples of
    # different classes) where every feature separates them equally well.
    # scikit-learn breaks such ties at random (its own predictions on new
    # data change with random_state); we take the first feature. So compare
    # the shape of the tree and the training fit, not predictions on new points.
    X, y = tree_data
    X_train, _, y_train, _ = train_test_split(X, y, random_state=0)
    ours = DecisionTreeClassifier().fit(X_train, y_train)
    theirs = SklearnDecisionTree(random_state=0).fit(X_train, y_train)

    assert ours.get_depth() == theirs.get_depth()
    assert ours.get_n_leaves() == theirs.get_n_leaves()
    assert ours.tree_.feature == theirs.tree_.feature[0]
    np.testing.assert_array_equal(ours.predict(X_train), theirs.predict(X_train))


# --------------------------------------------------------------------------- #
# API and input validation
# --------------------------------------------------------------------------- #


def test_fit_returns_self_and_sets_attributes(tree_data):
    X, y = tree_data
    model = DecisionTreeClassifier(max_depth=2)
    assert model.fit(X, y) is model
    assert isinstance(model.tree_, Node)
    np.testing.assert_array_equal(model.classes_, [0, 1, 2])
    assert model.n_features_in_ == 5


def test_predict_before_fit_raises():
    with pytest.raises(NotFittedError):
        DecisionTreeClassifier().predict([[1.0]])


def test_get_depth_before_fit_raises():
    with pytest.raises(NotFittedError):
        DecisionTreeClassifier().get_depth()


def test_predict_with_wrong_number_of_features_raises(tree_data):
    X, y = tree_data
    model = DecisionTreeClassifier(max_depth=2).fit(X, y)
    with pytest.raises(ValueError, match="features"):
        model.predict(np.zeros((3, 2)))


@pytest.mark.parametrize(
    "params, message",
    [
        ({"max_depth": 0}, "max_depth"),
        ({"max_depth": 2.5}, "max_depth"),
        ({"min_samples_split": 1}, "min_samples_split"),
    ],
)
def test_invalid_params_raise(params, message):
    with pytest.raises(ValueError, match=message):
        DecisionTreeClassifier(**params).fit([[0.0], [1.0]], [0, 1])
