"""A failure in the flatness computations shows in the results or raises; it used to
become a perfect Davies-Bouldin score, or the identity in place of a covariance."""
from __future__ import annotations

import numpy as np
import pytest

from flatness_clustering.clustering import metrics


def _blobs(n=40, seed=0):
    rng = np.random.default_rng(seed)
    return np.vstack([rng.normal(c, 0.3, size=(n // 2, 3)) for c in (0.0, 4.0)])


def test_a_k_the_data_cannot_support_is_nan_with_its_error():
    table = metrics.compare_algorithms(_blobs()[:5], k_range=(3, 6), random_state=0)
    failed = table[table["k"] == 6]
    assert len(failed) == 4 and failed["error"].notna().all()
    assert failed[["silhouette", "davies_bouldin", "calinski_harabasz"]].isna().all().all()
    assert table[table["k"] == 3]["error"].isna().all()


def test_a_mahalanobis_fit_that_fails_raises():
    from flatness_clustering.clustering.coil_clusterer import CoilClusterer

    clusterer = CoilClusterer.__new__(CoilClusterer)
    X = _blobs()
    clusterer.centroids_ = np.array([X[:20].mean(0), X[20:].mean(0)])
    clusterer.cluster_labels_ = np.repeat([0, 1], 20)
    X[5, 0] = np.nan
    with pytest.raises(ValueError):
        clusterer._fit_mahalanobis(X)
