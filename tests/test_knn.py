"""Tests for mlscratch.KNNClassifier.

Suggested order:
    1. pytest tests/test_knn.py -v -k "distances"   # your _euclidean_distances
    2. pytest tests/test_knn.py -v                  # everything
"""

import tracemalloc

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.metrics.pairwise import euclidean_distances as sklearn_euclidean_distances
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors

from mlscratch import KNNClassifier, NotFittedError, train_test_split

distances = KNNClassifier._euclidean_distances


@pytest.fixture
def three_class_data():
    """200 points, 4 continuous features, 3 classes.

    Continuous random features, so no two distances are exactly equal and
    neighbour order is the same for us and for scikit-learn.
    """
    X, y = make_classification(
        n_samples=200, n_features=4, n_informative=3, n_redundant=0,
        n_classes=3, n_clusters_per_class=1, random_state=1,
    )
    return X, y


# --------------------------------------------------------------------------- #
# _euclidean_distances (yours)
# --------------------------------------------------------------------------- #


def test_distances_hand_computed_example():
    A = np.array([[0.0, 0.0], [1.0, 1.0]])
    B = np.array([[3.0, 4.0], [0.0, 0.0], [1.0, 0.0]])
    expected = [
        [5.0, 0.0, 1.0],                      # from (0, 0)
        [np.sqrt(13.0), np.sqrt(2.0), 1.0],   # from (1, 1): sqrt(4 + 9), sqrt(1 + 1), sqrt(0 + 1)
    ]
    np.testing.assert_allclose(distances(A, B), expected, atol=1e-12)


def test_distances_shape():
    rng = np.random.default_rng(0)
    assert distances(rng.normal(size=(7, 3)), rng.normal(size=(11, 3))).shape == (7, 11)


def test_distances_match_sklearn():
    rng = np.random.default_rng(1)
    A = rng.normal(size=(30, 5))
    B = rng.normal(size=(40, 5))
    np.testing.assert_allclose(distances(A, B), sklearn_euclidean_distances(A, B), rtol=1e-7, atol=1e-7)


def test_distances_to_self_are_zero_not_nan():
    rng = np.random.default_rng(2)
    A = rng.normal(size=(50, 3))
    D = distances(A, A)
    assert not np.any(np.isnan(D)), "got nan: clamp negative rounding errors to 0 before np.sqrt"
    assert np.all(D >= 0)
    np.testing.assert_allclose(np.diag(D), 0.0, atol=1e-6)


def test_distances_with_large_values_are_never_nan():
    # Big numbers make rounding errors bigger: the classic way to get sqrt(negative).
    rng = np.random.default_rng(3)
    A = rng.normal(size=(50, 3)) + 1e6
    D = distances(A, A)
    assert not np.any(np.isnan(D))
    assert np.all(D >= 0)


def test_distances_do_not_build_a_3d_array():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(200, 100))
    B = rng.normal(size=(500, 100))
    tracemalloc.start()  # records every memory allocation, including NumPy's
    try:
        distances(A, B)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    # The answer is 200 * 500 floats = 0.8 MB. A (200, 500, 100) array of
    # differences would be 80 MB. Allow 20 MB for temporary arrays.
    assert peak_bytes < 20e6, (
        f"peak memory {peak_bytes / 1e6:.0f} MB: use ||a||^2 - 2 a.b + ||b||^2 "
        f"instead of building an (n_a, n_b, n_features) array"
    )


# --------------------------------------------------------------------------- #
# kneighbors
# --------------------------------------------------------------------------- #


def test_kneighbors_shapes_and_sorted(three_class_data):
    X, y = three_class_data
    dist, idx = KNNClassifier(n_neighbors=4).fit(X, y).kneighbors(X[:10])
    assert dist.shape == (10, 4) and idx.shape == (10, 4)
    assert np.all(np.diff(dist, axis=1) >= 0), "each row must be sorted nearest first"


def test_kneighbors_nearest_training_point_is_itself(three_class_data):
    X, y = three_class_data
    dist, idx = KNNClassifier(n_neighbors=3).fit(X, y).kneighbors(X)
    np.testing.assert_array_equal(idx[:, 0], np.arange(len(X)))
    np.testing.assert_allclose(dist[:, 0], 0.0, atol=1e-6)


def test_kneighbors_matches_sklearn(three_class_data):
    X, y = three_class_data
    X_train, X_test, y_train, _ = train_test_split(X, y, random_state=0)
    ours_dist, ours_idx = KNNClassifier(n_neighbors=5).fit(X_train, y_train).kneighbors(X_test)
    theirs_dist, theirs_idx = NearestNeighbors(n_neighbors=5).fit(X_train).kneighbors(X_test)
    np.testing.assert_array_equal(ours_idx, theirs_idx)
    np.testing.assert_allclose(ours_dist, theirs_dist, atol=1e-7)


# --------------------------------------------------------------------------- #
# Voting / predictions, compared with scikit-learn
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("k", [1, 3, 5, 15])
def test_predict_and_proba_match_sklearn(three_class_data, k):
    X, y = three_class_data
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)
    ours = KNNClassifier(n_neighbors=k).fit(X_train, y_train)
    theirs = KNeighborsClassifier(n_neighbors=k).fit(X_train, y_train)
    np.testing.assert_array_equal(ours.predict(X_test), theirs.predict(X_test))
    np.testing.assert_allclose(ours.predict_proba(X_test), theirs.predict_proba(X_test))
    assert ours.score(X_test, y_test) == pytest.approx(theirs.score(X_test, y_test))


def test_k1_on_training_data_is_perfect(three_class_data):
    X, y = three_class_data
    model = KNNClassifier(n_neighbors=1).fit(X, y)
    np.testing.assert_array_equal(model.predict(X), y)


def test_predict_proba_rows_sum_to_one(three_class_data):
    X, y = three_class_data
    proba = KNNClassifier(n_neighbors=5).fit(X, y).predict_proba(X)
    assert proba.shape == (200, 3)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    # With k = 5, every probability is a multiple of 1/5.
    np.testing.assert_allclose(proba * 5, np.round(proba * 5))


def test_tie_goes_to_first_class():
    # One neighbour of each class at equal distance: a 1-1 tie.
    X = np.array([[0.0], [1.0]])
    y = np.array([1, 0])
    model = KNNClassifier(n_neighbors=2).fit(X, y)
    np.testing.assert_array_equal(model.predict([[0.5]]), [0])


def test_string_labels():
    X = np.array([[0.0], [0.1], [5.0], [5.1]])
    y = np.array(["cat", "cat", "dog", "dog"])
    model = KNNClassifier(n_neighbors=1).fit(X, y)
    np.testing.assert_array_equal(model.classes_, ["cat", "dog"])
    np.testing.assert_array_equal(model.predict([[0.2], [4.9]]), ["cat", "dog"])


# --------------------------------------------------------------------------- #
# API and input validation
# --------------------------------------------------------------------------- #


def test_fit_returns_self_and_sets_attributes(three_class_data):
    X, y = three_class_data
    model = KNNClassifier(n_neighbors=3)
    assert model.fit(X, y) is model
    assert model.X_train_.shape == (200, 4)
    np.testing.assert_array_equal(model.classes_, [0, 1, 2])
    assert model.n_features_in_ == 4


def test_predict_before_fit_raises():
    with pytest.raises(NotFittedError):
        KNNClassifier().predict([[1.0]])


def test_predict_with_wrong_number_of_features_raises(three_class_data):
    X, y = three_class_data
    model = KNNClassifier().fit(X, y)
    with pytest.raises(ValueError, match="features"):
        model.predict(np.zeros((3, 2)))


@pytest.mark.parametrize("k", [0, -1, 2.5])
def test_invalid_n_neighbors_raises(k):
    with pytest.raises(ValueError, match="n_neighbors"):
        KNNClassifier(n_neighbors=k).fit([[0.0], [1.0], [2.0]], [0, 1, 0])


def test_n_neighbors_larger_than_training_set_raises():
    with pytest.raises(ValueError, match="larger than the number of training samples"):
        KNNClassifier(n_neighbors=4).fit([[0.0], [1.0], [2.0]], [0, 1, 0])
