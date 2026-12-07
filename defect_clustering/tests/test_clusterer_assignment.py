"""DefectClusterer assigns new points with the rule its clusters were fitted with."""
import numpy as np
import pytest

from defect_clustering.clustering.clusterer import DefectClusterer


@pytest.fixture(scope="module")
def features():
    # Blobs of different spreads and scales, so that the k-means centres of the unit
    # rows have different norms: there, cosine and Euclidean rank them differently.
    rng = np.random.default_rng(0)
    centres = rng.normal(size=(5, 12)) * rng.uniform(0.5, 3.0, size=(5, 1))
    rows = [c + rng.normal(scale=s, size=(80, 12)) for c, s in zip(centres, (0.3, 0.6, 1.0, 1.5, 2.0))]
    return np.vstack(rows).astype(np.float32)


@pytest.mark.parametrize("metric", ["cosine", "euclidean"])
@pytest.mark.parametrize("method", ["kmeans", "minibatch_kmeans"])
def test_predict_returns_the_fitted_labels(features, method, metric):
    clusterer = DefectClusterer(method=method, n_clusters=5, random_state=0,
                                distance_metric=metric).fit(features)
    np.testing.assert_array_equal(clusterer.predict(features), clusterer.cluster_labels_)


def test_a_gmm_predicts_with_its_own_rule(features):
    clusterer = DefectClusterer(method="gmm", n_clusters=5, random_state=0,
                                distance_metric="cosine").fit(features)
    labels = clusterer.predict(features)
    np.testing.assert_array_equal(labels, clusterer.cluster_labels_)
    confident = [clusterer.predict_with_confidence(f)["cluster_id"] for f in features[:40]]
    np.testing.assert_array_equal(confident, labels[:40])


def test_the_fitted_space_has_unit_rows_under_the_cosine_metric(features):
    clusterer = DefectClusterer(method="kmeans", n_clusters=5, random_state=0,
                                distance_metric="cosine").fit(features)
    np.testing.assert_allclose(np.linalg.norm(clusterer.transform(features), axis=1), 1.0)
    d = clusterer.distance_to_all_clusters(features[0])
    assert d.argmin() == clusterer.cluster_labels_[0]
