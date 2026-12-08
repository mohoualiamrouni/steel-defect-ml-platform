"""A failure in P2's computations shows in its results or raises; it used to become a
plausible value: a perfect Davies-Bouldin score, no outlier, a Euclidean distance in place
of the Mahalanobis one, a skeleton of length 0, or data generated without its families."""
from __future__ import annotations

import sys

import numpy as np
import pytest

from defect_clustering.clustering import metrics
from defect_clustering.clustering.outlier_detection import detect_outliers_per_cluster


def _blobs(n=40, seed=0):
    rng = np.random.default_rng(seed)
    return np.vstack([rng.normal(c, 0.3, size=(n // 2, 3)) for c in (0.0, 4.0)]).astype(np.float32)


def test_a_k_the_data_cannot_support_is_nan_with_its_error():
    # 5 points: k = 6 is more clusters than points. It scored 0.0 everywhere, which made
    # it the best Davies-Bouldin of the table.
    features = _blobs()[:5]
    table = metrics.compare_algorithms(features, k_range=(3, 6), random_state=0, n_jobs=1)
    failed = table[table["k"] == 6]
    assert len(failed) == 4 and failed["error"].notna().all()
    assert failed[["silhouette", "davies_bouldin", "calinski_harabasz"]].isna().all().all()
    fitted = table[table["k"] == 3]
    assert fitted["error"].isna().all() and fitted["silhouette"].notna().all()


def test_an_unknown_method_raises():
    with pytest.raises(ValueError, match="Unknown method"):
        metrics._compare_single("kmedoids", 3, _blobs(), 0)


def test_an_unknown_consensus_algorithm_raises():
    # It added no run, without a word: the consensus came from the other algorithms.
    with pytest.raises(ValueError, match="Unknown consensus algorithms"):
        metrics.consensus_clustering(_blobs(), n_clusters=2, algorithms=["kmeans", "gmms"],
                                     n_runs=2, n_jobs=1)


def test_a_consensus_with_no_run_left_raises():
    with pytest.raises(ValueError, match="all 2 runs failed"):
        metrics.consensus_clustering(_blobs()[:4], n_clusters=6, algorithms=["gmm"],
                                     n_runs=2, n_jobs=1)


def test_outlier_detection_on_bad_features_raises():
    # Both detectors were wrapped: features with a NaN gave "no outlier" in every cluster.
    features = _blobs()
    features[3, 1] = np.nan
    labels = np.repeat([0, 1], 20)
    with pytest.raises(ValueError):
        detect_outliers_per_cluster(features, labels, min_cluster_size=10)


def test_a_mahalanobis_fit_that_fails_raises():
    # LedoitWolf was wrapped: a failed fit swapped in the identity, another distance.
    from defect_clustering.clustering.clusterer import DefectClusterer

    clusterer = DefectClusterer.__new__(DefectClusterer)
    X = _blobs()
    clusterer.centroids_ = np.array([X[:20].mean(0), X[20:].mean(0)])
    clusterer.cluster_labels_ = np.repeat([0, 1], 20)
    X[5, 0] = np.nan
    with pytest.raises(ValueError):
        clusterer._fit_mahalanobis(X)


def test_a_skeleton_that_cannot_be_computed_raises(monkeypatch):
    # The skeleton features were wrapped: an error stored a length and a branch count of 0.
    import skimage.morphology

    from defect_clustering.data.defect_dataset import _extract_seg_features_from_mask

    def broken(mask):
        raise RuntimeError("skeletonize failed")

    monkeypatch.setattr(skimage.morphology, "skeletonize", broken)
    mask = np.zeros((32, 32), np.uint8)
    mask[8:20, 10:14] = 1
    with pytest.raises(RuntimeError, match="skeletonize failed"):
        _extract_seg_features_from_mask(mask)


def test_the_generator_needs_the_families(monkeypatch, tmp_path):
    # A failed import left every group its own family: the data came out without the
    # same-family overlap the H2 calibration rests on.
    from defect_clustering.data.generate_synthetic_data import generate_synthetic_defect_data

    monkeypatch.setitem(sys.modules, "defect_clustering.analysis.regrouping_proposal", None)
    with pytest.raises(ImportError):
        generate_synthetic_defect_data(output_dir=str(tmp_path), n_total=200, n_groups=4,
                                       cnn_dim=8, mask_size=32, random_state=0)
