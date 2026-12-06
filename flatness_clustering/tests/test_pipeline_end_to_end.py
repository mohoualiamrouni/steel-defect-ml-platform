"""The flatness training pipeline runs end to end, from generated profiles to its report."""
from __future__ import annotations

import contextlib
import io
import json

import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler

from flatness_clustering.clustering.coil_clusterer import gaussian_mixture
from flatness_clustering.clustering.metrics import consensus_clustering


def test_the_consensus_fits_its_gaussian_mixtures_on_float32_features():
    # A full covariance has no full-rank estimate with 15 points per component in 1,105
    # dimensions; on float32 features the fit raised, and the pipeline skipped the
    # consensus comparison on every run.
    X = StandardScaler().fit_transform(
        np.random.default_rng(0).standard_normal((60, 1105)).astype(np.float32))
    with contextlib.redirect_stdout(io.StringIO()):
        labels, co_association = consensus_clustering(X, n_clusters=4, algorithms=["gmm"],
                                                      n_runs=2, random_state=0)
    assert labels.shape == (60,) and co_association.shape == (60, 60)
    assert gaussian_mixture(4, 0).covariance_type == "diag"


@pytest.mark.e2e
def test_training_runs_end_to_end(tmp_path):
    from flatness_clustering.data.generate_flatness_data import generate_flatness_dataset
    from flatness_clustering.pipeline.train_pipeline import run_training

    data, out = tmp_path / "profiles", tmp_path / "out"
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        generate_flatness_dataset(output_dir=str(data), n_per_class=4, width=40, length=300,
                                  seed=0)
        summary = run_training(data_dir=str(data), output_dir=str(out), n_clusters=14,
                               random_state=0)

    assert (summary["n_coils"], summary["n_features"], summary["n_clusters"]) == (56, 1105, 14)
    metrics = json.loads((out / "cluster_metrics.json").read_text())
    assert -1.0 <= metrics["silhouette_score"] <= 1.0 and 0.0 <= metrics["nmi"] <= 1.0
    for name in ("feature_matrix.npz", "clusterer.joblib", "spatial_pca.joblib",
                 "cluster_assignments.csv", "cluster_summary.csv", "algorithm_comparison.csv",
                 "reports/clustering_report.pdf"):
        assert (out / name).stat().st_size > 0, name
    assert "Consensus silhouette" in log.getvalue()
    # No optional step failed: a broken figure or comparison would be listed here.
    assert summary["failed_steps"] == []
    assert json.loads((out / "failed_steps.json").read_text()) == []
