"""CoilClusterer.assign_batch gives, row by row, what predict_with_confidence gives."""
import numpy as np
import pytest

from flatness_clustering.clustering.coil_clusterer import (
    CoilClusterer, _soft_assignment, _soft_assignment_rows,
)


def _blobs(seed=0, n_per=30, dim=8):
    rng = np.random.default_rng(seed)
    centres = rng.normal(0.0, 6.0, size=(3, dim))
    return np.concatenate([c + rng.normal(0.0, 1.0, size=(n_per, dim)) for c in centres])


@pytest.mark.parametrize("method", ["kmeans", "minibatch_kmeans", "gmm", "agglomerative",
                                    "spectral", "hdbscan"])
@pytest.mark.parametrize("outlier_method", ["percentile", "mahalanobis"])
@pytest.mark.parametrize("distance_metric", ["euclidean", "cosine"])
def test_assign_batch_equals_predict_with_confidence(method, outlier_method, distance_metric):
    X = _blobs()
    clusterer = CoilClusterer(method=method, n_clusters=3, random_state=0,
                              outlier_method=outlier_method,
                              distance_metric=distance_metric).fit(X)
    new = np.concatenate([_blobs(seed=1), np.full((1, X.shape[1]), 40.0)])  # one far away
    batch = clusterer.assign_batch(new)
    one_by_one = [clusterer.predict_with_confidence(row) for row in new]

    assert batch["cluster_id"].dtype == np.int64
    assert batch["confidence"].dtype == np.float64
    assert batch["is_outlier"].dtype == bool
    np.testing.assert_array_equal(batch["cluster_id"], [r["cluster_id"] for r in one_by_one])
    np.testing.assert_array_equal(batch["confidence"], [r["confidence"] for r in one_by_one])
    np.testing.assert_array_equal(batch["is_outlier"], [r["is_outlier"] for r in one_by_one])


def test_assign_batch_wants_a_matrix():
    clusterer = CoilClusterer(n_clusters=3).fit(_blobs())
    with pytest.raises(ValueError, match=r"shape \(N, F\)"):
        clusterer.assign_batch(_blobs()[0])


def test_distances_by_block_equal_one_pass():
    X = _blobs(n_per=250)                           # 750 rows: three blocks of 256 or fewer
    clusterer = CoilClusterer(n_clusters=3, random_state=0).fit(X)
    Z = clusterer._scaler.transform(X)
    one_pass = np.sqrt(((Z[:, None, :] - clusterer.centroids_[None, :, :]) ** 2).sum(axis=2))
    assert len(Z) > 2 * clusterer._DISTANCE_BLOCK
    np.testing.assert_array_equal(clusterer._distances_to_all_centroids(Z), one_pass)


def test_soft_assignment_rows_equal_the_one_row_function():
    rng = np.random.default_rng(3)
    D = np.abs(rng.normal(0.0, 5.0, size=(40, 6)))
    D[7] = 1e200                                    # every kernel underflows: uniform row
    with np.errstate(over="ignore"):
        rows = _soft_assignment_rows(D, alpha=1.0)
        expected = np.stack([_soft_assignment(d, alpha=1.0) for d in D])
    np.testing.assert_array_equal(rows, expected)
    np.testing.assert_array_equal(rows[7], np.full(6, np.float32(1.0) / 6))
