"""
Databricks Script 2 — Clustering Training
=========================================

Fits a ``CoilClusterer`` on the feature table written by ``01_feature_extraction.py``,
registers it as a new version of the flatness model, and appends the training coils'
assignments, tagged with that version. The table contract is defined in
``flatness_clustering/serving.py``.

Input:
    steeldefect_flatness.coil_features. Rows with an ``extraction_error`` are left out, and
    counted.

Output:
    * A new version of the registered model (default ``steeldefect_flatness_clusterer``; on
      Unity Catalog, the full ``catalog.schema.model`` name and ``registry_uri =
      'databricks-uc'``). The model carries a signature (the 1,105 named features in, a
      cluster id out), as Unity Catalog requires.
    * steeldefect_flatness.cluster_assignments, appended: one row per training coil, with
      ``source = 'training'``, the model name and the new version. Rows of earlier versions
      are kept: cluster ids of two versions are unrelated, and each row says which version
      it belongs to.
    * An MLflow run: parameters ``n_clusters``, ``method``, ``random_state``, ``n_coils``,
      ``n_excluded``; metrics ``silhouette_score`` (in the standardised space the model is
      fitted in), ``n_clusters_found`` and, for k-means, ``kmeans_inertia``.

The job never moves the registry alias that ``03_online_assignment.py`` serves
(``@champion``): a new clustering renumbers the clusters, so serving it is a decision taken
after reading its run, by setting the alias by hand (docs/deploy-runbook.md).

Entry point: ``main(spark, ...)``, called by ``steeldefect_platform/run_task.py`` as the
``flatness_train`` task of the bundle.
"""

from __future__ import annotations

import os
import sys
from typing import Optional

FEATURE_TABLE = "steeldefect_flatness.coil_features"
ASSIGNMENT_TABLE = "steeldefect_flatness.cluster_assignments"
MODEL_NAME = "steeldefect_flatness_clusterer"   # steeldefect_platform.mlflow_registry.FLATNESS_CLUSTERER


def _repo_root() -> str:
    """``STEELDEFECT_WORKSPACE_ROOT`` when set (as ``jobs._load_script`` reads it), else the
    checkout that holds this script."""
    return (os.environ.get("STEELDEFECT_WORKSPACE_ROOT")
            or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def _bootstrap_path() -> None:
    root = _repo_root()
    if root not in sys.path:
        sys.path.insert(0, root)


def main(spark, feature_table: str = FEATURE_TABLE, assignment_table: str = ASSIGNMENT_TABLE,
         model_name: str = MODEL_NAME, n_clusters=14, method: str = "kmeans",
         random_state=42, mlflow_experiment: Optional[str] = None,
         registry_uri: Optional[str] = None) -> dict:
    """Fit, register and record one clustering of the coils of ``feature_table``.

    ``n_clusters`` defaults to 14, the number of pattern classes of the synthetic generator
    and the default of the flatness pipeline. Returns the run's summary, with the registered
    ``model_version``.
    """
    _bootstrap_path()
    import mlflow
    import numpy as np
    import pandas as pd

    from flatness_clustering import serving
    from flatness_clustering.clustering.coil_clusterer import CoilClusterer
    from flatness_clustering.clustering.metrics import compute_silhouette
    from flatness_clustering.features.statistical_features import feature_names
    from steeldefect_platform.mlflow_registry import use_registry

    n_clusters = serving.as_int(n_clusters, "n_clusters", minimum=2)
    random_state = serving.as_int(random_state, "random_state", minimum=0)
    if registry_uri:
        use_registry(registry_uri)

    names = feature_names()
    table = spark.table(feature_table).toPandas()
    usable = table["extraction_error"].isna().to_numpy()
    train = table[usable].reset_index(drop=True)
    n_excluded = int((~usable).sum())
    if len(train) <= n_clusters:
        raise ValueError(f"{len(train)} usable coils in {feature_table} for {n_clusters} "
                         f"clusters ({n_excluded} left out for their extraction_error)")
    X = train[names].to_numpy(np.float64)
    print(f"[clustering_training] {len(train)} coils ({n_excluded} left out) | "
          f"{X.shape[1]} features | {method}, k = {n_clusters}")

    clusterer = CoilClusterer(method=method, n_clusters=n_clusters,
                              random_state=random_state).fit(X)
    clusterer.rocket_variant = serving.FEATURE_VARIANT
    labels = clusterer.cluster_labels_
    silhouette = compute_silhouette(clusterer._scaler.transform(X), labels)
    n_found = len(set(labels.tolist()) - {-1})
    print(f"[clustering_training] silhouette {silhouette:.4f}, {n_found} clusters")

    if mlflow_experiment:
        mlflow.set_experiment(mlflow_experiment)
    with mlflow.start_run(run_name=f"flatness_clustering_{method}_k{n_clusters}") as run:
        mlflow.log_params({"n_clusters": n_clusters, "method": method,
                           "random_state": random_state, "n_coils": len(train),
                           "n_excluded": n_excluded, "feature_table": feature_table})
        metrics = {"silhouette_score": float(silhouette), "n_clusters_found": n_found}
        if method == "kmeans":
            metrics["kmeans_inertia"] = float(clusterer._model.inertia_)
        mlflow.log_metrics(metrics)
        model_uri, version = serving.log_clusterer(clusterer, train[names].head(2), model_name)
        run_id = run.info.run_id
    print(f"[clustering_training] registered {model_name} v{version} (run {run_id})")

    assigned_at = pd.Timestamp.now(tz="UTC").floor("us")
    rows = serving.assign_features(train, X, clusterer, model_name, version, assigned_at)
    (spark.createDataFrame(rows, schema=serving.ddl(serving.ASSIGNMENT_COLUMNS))
     .write.format("delta").mode("append").saveAsTable(assignment_table))
    print(f"[clustering_training] {len(rows)} training assignments -> {assignment_table}")

    return {"n_coils": len(train), "n_excluded": n_excluded, "n_clusters": n_clusters,
            "method": method, "silhouette_score": float(silhouette),
            "model_name": model_name, "model_version": version, "model_uri": model_uri,
            "run_id": run_id, "assignment_table": assignment_table}
