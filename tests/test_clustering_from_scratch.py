import numpy as np
import pytest
from sklearn import cluster
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score

from benchmark_datasets import load_benchmarks
from clustering_from_scratch import DBSCAN, KMeans, SingleLinkage

BENCHMARKS = load_benchmarks()
DBSCAN_PARAMS = {"moons": (0.25, 6), "circles": (0.18, 6), "blobs_outliers": (0.28, 8)}


def test_kmeans_recovers_separated_blobs():
    X, y = make_blobs(n_samples=300, centers=[(-8, -8), (0, 8), (8, -8)],
                      cluster_std=0.5, random_state=0)
    model = KMeans(n_clusters=3, random_state=0).fit(X)
    assert adjusted_rand_score(y, model.labels_) == 1.0
    np.testing.assert_array_equal(model.predict(X), model.labels_)


@pytest.mark.parametrize("name", BENCHMARKS)
def test_kmeans_matches_sklearn(name):
    X, _ = BENCHMARKS[name]
    k = 3 if name == "blobs_outliers" else 2
    ours = KMeans(n_clusters=k, n_init=20, random_state=42).fit(X)
    ref = cluster.KMeans(n_clusters=k, n_init=20, random_state=42).fit(X)
    assert adjusted_rand_score(ref.labels_, ours.labels_) > 0.97
    assert ours.inertia_ <= ref.inertia_ * 1.001


def test_kmeans_handles_duplicate_points():
    X = np.zeros((5, 2))
    assert KMeans(n_clusters=2, random_state=0).fit(X).inertia_ == 0


@pytest.mark.parametrize("name", BENCHMARKS)
def test_dbscan_matches_sklearn_exactly(name):
    X, _ = BENCHMARKS[name]
    eps, min_samples = DBSCAN_PARAMS[name]
    ours = DBSCAN(eps, min_samples).fit(X)
    ref = cluster.DBSCAN(eps=eps, min_samples=min_samples).fit(X)
    np.testing.assert_array_equal(ours.core_sample_indices_, ref.core_sample_indices_)
    np.testing.assert_array_equal(ours.labels_, ref.labels_)


def test_dbscan_labels_noise():
    X = np.array([[0, 0], [0, 0.1], [0.1, 0], [10, 10]])
    np.testing.assert_array_equal(DBSCAN(0.5, 3).fit_predict(X), [0, 0, 0, -1])


def test_dbscan_border_point_follows_row_order():
    left = [-0.3, -0.2, -0.1, 0.0]
    right = [2.0, 2.1, 2.2, 2.3]
    # 1.0 is within eps of one core point on each side but is not core itself.
    first = DBSCAN(1.0, 4).fit_predict(np.array(left + [1.0] + right)[:, None])
    swapped = DBSCAN(1.0, 4).fit_predict(np.array(right + [1.0] + left)[:, None])
    assert first[4] == first[0]
    assert swapped[4] == swapped[0]


@pytest.mark.parametrize("name", BENCHMARKS)
@pytest.mark.parametrize("k", [2, 3, 5])
def test_single_linkage_matches_sklearn(name, k):
    X, _ = BENCHMARKS[name]
    ref = cluster.AgglomerativeClustering(n_clusters=k, linkage="single").fit_predict(X)
    assert adjusted_rand_score(ref, SingleLinkage(k).fit_predict(X)) == 1.0


@pytest.mark.parametrize("model", [KMeans(n_clusters=4), SingleLinkage(n_clusters=4)])
def test_rejects_more_clusters_than_samples(model):
    with pytest.raises(ValueError):
        model.fit(np.zeros((3, 2)))
