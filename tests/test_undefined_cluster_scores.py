"""The silhouette, Davies-Bouldin and Calinski-Harabasz scores of P2 and flatness where they
are undefined: fewer than two clusters, or as many clusters as items.

The helpers returned 0.0 there: a perfect Davies-Bouldin score, and a silhouette and a
Calinski-Harabasz that read as measured. They return NaN; the training pipelines say the
silhouette is undefined instead of grading it, cluster_metrics.json holds null, and the
flatness report writes "undefined".
"""
import json
import math

import numpy as np
import pytest
from matplotlib.backends.backend_pdf import PdfPages
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score

from defect_clustering.clustering import metrics as p2
from flatness_clustering.clustering import metrics as flatness

MODULES = [pytest.param(p2, id="p2"), pytest.param(flatness, id="flatness")]
SCORES = ("compute_silhouette", "compute_davies_bouldin", "compute_calinski_harabasz")


def _blobs(n=60, seed=0):
    rng = np.random.default_rng(seed)
    y = np.arange(n) % 3
    return (rng.normal(0.0, 3.0, (3, 4))[y] + rng.normal(0.0, 1.0, (n, 4))).astype(np.float32), y


@pytest.mark.parametrize("module", MODULES)
@pytest.mark.parametrize("case", ["one_cluster", "all_noise", "one_cluster_and_noise",
                                  "one_item_per_cluster", "no_item"])
def test_an_undefined_score_is_nan(module, case):
    X, y = _blobs()
    labels = {"one_cluster": np.zeros(60, dtype=int),
              "all_noise": np.full(60, -1),
              "one_cluster_and_noise": np.where(y == 0, 0, -1),
              "one_item_per_cluster": np.arange(60),
              "no_item": np.zeros(0, dtype=int)}[case]
    if case == "no_item":
        X = X[:0]
    for name in SCORES:
        assert math.isnan(getattr(module, name)(X, labels)), name


@pytest.mark.parametrize("module", MODULES)
def test_a_defined_score_is_scikit_learns_without_the_noise(module):
    X, y = _blobs()
    labels = y.copy()
    labels[:6] = -1
    kept = labels >= 0
    assert module.compute_silhouette(X, labels) == pytest.approx(
        silhouette_score(X[kept], labels[kept]), rel=1e-6)
    assert module.compute_davies_bouldin(X, labels) == pytest.approx(
        davies_bouldin_score(X[kept], labels[kept]), rel=1e-6)
    assert module.compute_calinski_harabasz(X, labels) == pytest.approx(
        calinski_harabasz_score(X[kept], labels[kept]), rel=1e-6)
    # Two clusters, and one item fewer than the clusters' items: still defined.
    two = np.where(y == 0, 0, 1)
    assert math.isfinite(module.compute_silhouette(X, two))
    assert math.isfinite(module.compute_davies_bouldin(X[:3], np.array([0, 1, 1])))


def test_a_p2_subsample_left_with_one_cluster_has_no_silhouette():
    # 199 items in cluster 0 and one in cluster 1; a subsample of 10 that misses the one.
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 3)).astype(np.float32)
    y = np.zeros(200, dtype=int)
    y[0] = 1
    seed = next(s for s in range(100)
                if 0 not in np.random.RandomState(s).choice(200, size=10, replace=False))
    assert math.isnan(p2.compute_silhouette(X, y, max_samples=10, random_state=seed))
    assert math.isfinite(p2.compute_silhouette(X, y, max_samples=200, random_state=seed))


@pytest.mark.parametrize("module", MODULES)
def test_an_undefined_score_is_written_as_null(module):
    record = {"silhouette_score": float("nan"), "calinski_harabasz": np.float32(12.5),
              "n_clusters": np.int64(1), "flag": np.bool_(True),
              "anchor_silhouettes": {"3": np.float64("nan"), "4": 0.25},
              "ci": [float("inf"), -0.5]}
    text = json.dumps(module.json_safe(record), allow_nan=False)
    assert json.loads(text) == {"silhouette_score": None, "calinski_harabasz": 12.5,
                                "n_clusters": 1, "flag": True,
                                "anchor_silhouettes": {"3": None, "4": 0.25},
                                "ci": [None, -0.5]}


def test_the_flatness_report_pages_take_undefined_scores(tmp_path):
    # The quality page set its Davies-Bouldin axis from the score: a NaN limit raises.
    import pandas as pd

    from flatness_clustering.clustering import report

    X, _ = _blobs()
    labels = np.zeros(60, dtype=int)
    nan = float("nan")
    metadata = pd.DataFrame({"coil_id": [f"c{i}" for i in range(60)]})
    with PdfPages(tmp_path / "report.pdf") as pdf:
        report._page_cover(pdf, X, labels, metadata, 1, nan, nan, nan, "run")
        report._page_quality_metrics(pdf, X, labels, nan, nan, nan, None, 1)
    assert (tmp_path / "report.pdf").stat().st_size > 0
    assert report._score(nan, ".4f") == "undefined" and report._score(0.25, ".2f") == "0.25"
