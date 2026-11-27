"""Tests for mlscratch.KMeans.

Suggested order:
    1. pytest tests/test_kmeans.py -v -k "assign"   # your _assign on tiny examples
    2. pytest tests/test_kmeans.py -v -k "update"   # your _update on tiny examples
    3. pytest tests/test_kmeans.py -v               # everything, incl. sklearn comparison
"""

import warnings

import numpy as np
import pytest
from sklearn.cluster import KMeans as SklearnKMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score

from mlscratch import KMeans, NotFittedError

# Four points: two near (0, 0) and two near (10, 10).
X_TINY = np.array([[0.0, 0.0], [1.0, 0.0], [10.0, 10.0], [11.0, 10.0]])


@pytest.fixture
def blobs():
    """300 points in 3 well-separated clusters, plus the true cluster of each point."""
    X, y = make_blobs(n_samples=300, centers=3, cluster_std=0.8, random_state=42)
    return X, y


# --------------------------------------------------------------------------- #
# _assign (yours)
# --------------------------------------------------------------------------- #


def test_assign_picks_nearest_center():
    centers = np.array([[0.0, 0.0], [10.0, 10.0]])
    labels = KMeans(n_clusters=2)._assign(X_TINY, centers)
    np.testing.assert_array_equal(labels, [0, 0, 1, 1])


def test_assign_label_is_position_in_centers():
    # Same centers in the opposite order -> labels flip.
    centers = np.array([[10.0, 10.0], [0.0, 0.0]])
    labels = KMeans(n_clusters=2)._assign(X_TINY, centers)
    np.testing.assert_array_equal(labels, [1, 1, 0, 0])


def test_assign_uses_every_feature():
    # Looking at feature 0 alone, center 0 would win. Using both features, center 1 is closer.
    X = np.array([[0.0, 10.0]])
    centers = np.array([[0.0, 0.0], [1.0, 10.0]])
    np.testing.assert_array_equal(KMeans(n_clusters=2)._assign(X, centers), [1])


def test_assign_shape_and_dtype():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 4))
    centers = rng.normal(size=(5, 4))
    labels = KMeans(n_clusters=5)._assign(X, centers)
    assert labels.shape == (50,)
    assert np.issubdtype(labels.dtype, np.integer)
    assert labels.min() >= 0 and labels.max() < 5


def test_assign_matches_slow_loop_version():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(100, 3))
    centers = rng.normal(size=(6, 3))
    # The definition, written as plain loops. Your version must give the same answer.
    expected = [np.argmin([np.sum((x - c) ** 2) for c in centers]) for x in X]
    np.testing.assert_array_equal(KMeans(n_clusters=6)._assign(X, centers), expected)


# --------------------------------------------------------------------------- #
# _update (yours)
# --------------------------------------------------------------------------- #


def test_update_moves_centers_to_cluster_means():
    labels = np.array([0, 0, 1, 1])
    old_centers = np.zeros((2, 2))
    new_centers = KMeans(n_clusters=2)._update(X_TINY, labels, old_centers)
    np.testing.assert_allclose(new_centers, [[0.5, 0.0], [10.5, 10.0]])


def test_update_shape():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 4))
    labels = np.arange(50) % 5  # every cluster gets 10 points
    new_centers = KMeans(n_clusters=5)._update(X, labels, np.zeros((5, 4)))
    assert new_centers.shape == (5, 4)


def test_update_keeps_old_center_for_empty_cluster():
    labels = np.array([0, 0, 0, 0])  # nobody is in cluster 1
    old_centers = np.array([[1.0, 1.0], [7.0, 7.0]])
    with warnings.catch_warnings():
        # Turn warnings into errors: taking the mean of an empty selection must not happen.
        warnings.simplefilter("error")
        new_centers = KMeans(n_clusters=2)._update(X_TINY, labels, old_centers)
    np.testing.assert_allclose(new_centers[0], X_TINY.mean(axis=0))
    np.testing.assert_allclose(new_centers[1], [7.0, 7.0])


def test_update_does_not_modify_input_centers():
    old_centers = np.array([[1.0, 1.0], [7.0, 7.0]])
    before = old_centers.copy()
    KMeans(n_clusters=2)._update(X_TINY, np.array([0, 0, 1, 1]), old_centers)
    np.testing.assert_array_equal(old_centers, before)


# --------------------------------------------------------------------------- #
# Initialisation (written for you; these pass already)
# --------------------------------------------------------------------------- #


def _is_row_of(X, row):
    return bool(np.any(np.all(X == row, axis=1)))


@pytest.mark.parametrize("init", ["random", "k-means++"])
def test_init_picks_distinct_rows_of_X(blobs, init):
    X, _ = blobs
    centers = KMeans(n_clusters=5, init=init)._init_centroids(X, np.random.default_rng(0))
    assert centers.shape == (5, 2)
    assert all(_is_row_of(X, c) for c in centers)
    assert len(np.unique(centers, axis=0)) == 5


def test_kmeans_plus_plus_picks_one_center_per_far_apart_blob():
    X, y = make_blobs(
        n_samples=300, centers=[[0, 0], [100, 0], [0, 100]], cluster_std=1.0, random_state=0
    )
    model = KMeans(n_clusters=3, init="k-means++")
    for seed in range(20):
        centers = model._init_centroids(X, np.random.default_rng(seed))
        blob_of_each_center = [y[np.all(X == c, axis=1)][0] for c in centers]
        assert sorted(blob_of_each_center) == [0, 1, 2]


def test_init_array_is_used_as_given_and_copied():
    init = np.array([[0.0, 0.0], [5.0, 5.0]])
    centers = KMeans(n_clusters=2, init=init)._init_centroids(X_TINY, np.random.default_rng(0))
    np.testing.assert_array_equal(centers, init)
    assert centers is not init


# --------------------------------------------------------------------------- #
# Input validation (pass already)
# --------------------------------------------------------------------------- #


def test_predict_before_fit_raises():
    with pytest.raises(NotFittedError):
        KMeans(n_clusters=2).predict(X_TINY)


def test_more_clusters_than_samples_raises():
    with pytest.raises(ValueError, match="n_clusters"):
        KMeans(n_clusters=5).fit(X_TINY)


@pytest.mark.parametrize(
    "params, message",
    [
        ({"n_clusters": 0}, "n_clusters"),
        ({"init": "kmeans"}, "init"),
        ({"init": np.zeros((3, 2))}, "init array"),
        ({"n_init": 0}, "n_init"),
        ({"max_iter": 0}, "max_iter"),
        ({"tol": -1.0}, "tol"),
    ],
)
def test_invalid_params_raise(params, message):
    settings = {"n_clusters": 2, **params}
    with pytest.raises(ValueError, match=message):
        KMeans(**settings).fit(X_TINY)


def test_1d_input_raises():
    with pytest.raises(ValueError, match="2D"):
        KMeans(n_clusters=2).fit([1.0, 2.0, 3.0])


# --------------------------------------------------------------------------- #
# Full fit / predict (need your _assign and _update)
# --------------------------------------------------------------------------- #


def test_fit_returns_self_and_sets_attributes(blobs):
    X, _ = blobs
    model = KMeans(n_clusters=3, random_state=0)
    assert model.fit(X) is model
    assert model.cluster_centers_.shape == (3, 2)
    assert model.labels_.shape == (300,)
    assert isinstance(model.inertia_, float)
    assert 1 <= model.n_iter_ <= model.max_iter
    assert model.n_features_in_ == 2


def test_finds_the_true_clusters(blobs):
    X, y = blobs
    model = KMeans(n_clusters=3, random_state=0).fit(X)
    # Label numbers are arbitrary (cluster "0" might be true cluster "2"), so
    # compare groupings with the adjusted Rand index: 1.0 means identical groupings.
    assert adjusted_rand_score(y, model.labels_) == pytest.approx(1.0)


def test_predict_on_training_data_equals_labels(blobs):
    X, _ = blobs
    model = KMeans(n_clusters=3, random_state=0).fit(X)
    np.testing.assert_array_equal(model.predict(X), model.labels_)


def test_fit_predict_equals_labels(blobs):
    X, _ = blobs
    model = KMeans(n_clusters=3, random_state=0)
    labels = model.fit_predict(X)
    np.testing.assert_array_equal(labels, model.labels_)


def test_inertia_is_sum_of_squared_distances(blobs):
    X, _ = blobs
    model = KMeans(n_clusters=3, random_state=0).fit(X)
    expected = sum(np.sum((x - model.cluster_centers_[k]) ** 2) for x, k in zip(X, model.labels_))
    assert model.inertia_ == pytest.approx(expected)


def test_score_is_negative_inertia(blobs):
    X, _ = blobs
    model = KMeans(n_clusters=3, random_state=0).fit(X)
    assert model.score(X) == pytest.approx(-model.inertia_)


def test_single_cluster_center_is_the_mean(blobs):
    X, _ = blobs
    model = KMeans(n_clusters=1, random_state=0).fit(X)
    np.testing.assert_allclose(model.cluster_centers_[0], X.mean(axis=0))


def test_same_random_state_gives_same_result(blobs):
    X, _ = blobs
    a = KMeans(n_clusters=4, init="random", n_init=3, random_state=7).fit(X)
    b = KMeans(n_clusters=4, init="random", n_init=3, random_state=7).fit(X)
    np.testing.assert_array_equal(a.cluster_centers_, b.cluster_centers_)
    np.testing.assert_array_equal(a.labels_, b.labels_)


def test_more_restarts_never_increase_inertia(blobs):
    X, _ = blobs
    # With the same seed, run 1 of n_init=10 is identical to the only run of
    # n_init=1, and fit keeps the best run, so inertia can only stay or drop.
    one = KMeans(n_clusters=6, init="random", n_init=1, random_state=3).fit(X)
    ten = KMeans(n_clusters=6, init="random", n_init=10, random_state=3).fit(X)
    assert ten.inertia_ <= one.inertia_


def test_identical_points_do_not_produce_nan():
    # All points equal: some clusters must end up empty. Centers must stay finite.
    X = np.ones((10, 2))
    model = KMeans(n_clusters=3, random_state=0).fit(X)
    assert np.all(np.isfinite(model.cluster_centers_))
    assert model.inertia_ == pytest.approx(0.0)


def test_predict_with_wrong_number_of_features_raises(blobs):
    X, _ = blobs
    model = KMeans(n_clusters=3, random_state=0).fit(X)
    with pytest.raises(ValueError, match="features"):
        model.predict(np.zeros((5, 3)))


# --------------------------------------------------------------------------- #
# Comparison with scikit-learn
# --------------------------------------------------------------------------- #


def test_matches_sklearn_from_the_same_starting_centers():
    # Overlapping clusters, so it takes several iterations to converge.
    X, _ = make_blobs(n_samples=500, centers=4, cluster_std=2.5, random_state=7)
    init = X[:4].copy()

    # Lloyd's algorithm has no randomness once the start is fixed, so the two
    # implementations must end at exactly the same place.
    ours = KMeans(n_clusters=4, init=init, tol=0.0).fit(X)
    theirs = SklearnKMeans(n_clusters=4, init=init, n_init=1, tol=0.0, algorithm="lloyd").fit(X)

    np.testing.assert_allclose(ours.cluster_centers_, theirs.cluster_centers_, atol=1e-6)
    np.testing.assert_array_equal(ours.labels_, theirs.labels_)
    assert ours.inertia_ == pytest.approx(theirs.inertia_, rel=1e-6)


def test_matches_sklearn_with_kmeans_plus_plus(blobs):
    X, _ = blobs
    ours = KMeans(n_clusters=3, random_state=0).fit(X)
    theirs = SklearnKMeans(n_clusters=3, n_init=10, random_state=0).fit(X)

    # Different random numbers, so cluster numbering may differ, but the
    # grouping, the inertia and the set of centers should be the same.
    assert adjusted_rand_score(theirs.labels_, ours.labels_) == pytest.approx(1.0)
    assert ours.inertia_ == pytest.approx(theirs.inertia_, rel=1e-6)

    def sort_by_x(centers):
        return centers[np.argsort(centers[:, 0])]

    np.testing.assert_allclose(
        sort_by_x(ours.cluster_centers_), sort_by_x(theirs.cluster_centers_), atol=1e-6
    )
