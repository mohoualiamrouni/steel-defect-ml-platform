"""
Databricks Script 2 — Regrouping Training
=========================================

Fits the defect regrouping on the OBT, registers it as a new version of the regrouping
model, and appends the training rows' assignments, tagged with that version. The contract
(input rows, table, model) is defined in ``defect_clustering/serving.py``.

Steps:
    1. ``01_feature_read.read_training_rows``: the assignable OBT rows, a sample stratified on
       the expert group of about ``subsample_n``. Rows whose features are missing or invalid
       are left out, and counted.
    2. The fusion of ``defect_clustering`` (each block scaled, then a PCA to
       ``pca_components``) and a ``DefectClusterer`` (``method``, ``distance_metric``,
       ``target_k`` clusters). The defaults are those of ``DefectClusteringConfig``: the job
       trains the model the local pipeline trains. It used to fit scikit-learn's KMeans with
       Euclidean distances on a fusion it did not keep.
    3. The run's H2 measures: the NMI against the expert groups of the CNN embedding alone
       and of the fusion, and the fusion's ARI, from ``run_ablation``'s own k-means
       clusterings (5 seeds, no interval), not from the registered model. They are written on
       the training rows. The registered model's own NMI is logged as ``nmi_model``.
    4. The regrouping proposal of the training clustering (``propose_regrouping``), logged to
       the run under ``proposal/`` and kept in the model. It used to be written to the local
       disk of the driver.
    5. A new version of the registered model: a ``serving.RegroupModel`` holding the fitted
       fusion, the clusterer and the proposal, so that ``03_online_regroup.py`` transforms a
       new row as the training rows were. Its signature names the 960 CNN values and the 24
       descriptors, as Unity Catalog requires. Only the clustering used to be registered.
    6. ``steeldefect.defect_regrouping``, appended: one row per training row, with
       ``source = 'training'``, its cluster, confidence and outlier flag as the model assigns
       them, the model name and the new version. Every row used to say confidence 1.0 and no
       outlier, values nothing had computed.

The job never moves the registry alias that ``03_online_regroup.py`` serves (``@champion``):
a new clustering renumbers the clusters, so serving it is a decision taken after reading its
run, by setting the alias by hand (docs/deploy-runbook.md).

Entry point: ``main(spark, run_id, ...)``, called by ``steeldefect_platform/run_task.py`` as
the ``defect_regroup_train`` task of the bundle.
"""

from __future__ import annotations

import os
import sys
from typing import Optional

OBT_TABLE = "steeldefect.obt_segmentations"
REGROUP_TABLE = "steeldefect.defect_regrouping"
MODEL_NAME = "steeldefect_defect_clusterer"   # steeldefect_platform.mlflow_registry.DEFECT_CLUSTERER


def _repo_root() -> str:
    """``STEELDEFECT_WORKSPACE_ROOT`` when set (as ``jobs._load_script`` reads it), else the
    checkout that holds this script."""
    return (os.environ.get("STEELDEFECT_WORKSPACE_ROOT")
            or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def _bootstrap_path() -> None:
    root = _repo_root()
    if root not in sys.path:
        sys.path.insert(0, root)


def now_utc():
    """The run's ``created_ts``: now, in UTC, to the microsecond Delta stores."""
    import pandas as pd
    return pd.Timestamp.now(tz="UTC").floor("us")


def main(spark, run_id: str, target_k=28, method: str = "minibatch_kmeans",
         distance_metric: str = "cosine", pca_components=50, random_state=42,
         subsample_n=8000, obt_table: str = OBT_TABLE, regroup_table: str = REGROUP_TABLE,
         model_name: str = MODEL_NAME, mlflow_experiment: Optional[str] = None,
         registry_uri: Optional[str] = None) -> dict:
    """Fit, register and record one regrouping of the OBT's defects.

    ``run_id`` names the release (e.g. ``2026-05``): it is the training rows' ``run_id``, the
    table's partition. Returns the run's summary, with the registered ``model_version``.
    """
    _bootstrap_path()
    import mlflow
    import numpy as np
    from sklearn.metrics import normalized_mutual_info_score

    from defect_clustering import serving
    from defect_clustering.analysis.group_analysis import run_ablation
    from defect_clustering.analysis.regrouping_proposal import propose_regrouping
    from defect_clustering.clustering.clusterer import DefectClusterer
    from defect_clustering.clustering.metrics import compute_silhouette
    from defect_clustering.features.feature_fusion import fuse_features
    from steeldefect_platform.mlflow_registry import use_registry

    target_k = serving.as_int(target_k, "target_k", minimum=2)
    pca_components = serving.as_int(pca_components, "pca_components", minimum=1)
    random_state = serving.as_int(random_state, "random_state", minimum=0)
    subsample_n = serving.as_int(subsample_n, "subsample_n", minimum=0)
    if registry_uri:
        use_registry(registry_uri)

    rows = _load_sibling("01_feature_read.py").read_training_rows(
        spark, obt_table, subsample_n, random_state=random_state)
    cnn, morpho, errors = serving.feature_blocks(rows)
    usable = np.array([e is None for e in errors], dtype=bool)
    n_excluded = int((~usable).sum())
    train = rows[usable].reset_index(drop=True)
    cnn, morpho = cnn[usable], morpho[usable]
    if len(train) <= target_k:
        raise ValueError(f"{len(train)} usable rows in {obt_table} for {target_k} clusters "
                         f"({n_excluded} left out for missing or invalid features)")
    print(f"[regroup_train] {len(train)} rows ({n_excluded} left out) | "
          f"{method}, {distance_metric}, k = {target_k}")

    seg = serving.segmentation_block(morpho)
    fused, fusion_info = fuse_features(cnn.astype(np.float32), seg,
                                       method=serving.FUSION_METHOD,
                                       pca_components=pca_components,
                                       random_state=random_state)
    clusterer = DefectClusterer(method=method, n_clusters=target_k, random_state=random_state,
                                distance_metric=distance_metric).fit(fused)
    labels = clusterer.cluster_labels_
    expert = train["expert_group"].to_numpy()
    silhouette = compute_silhouette(clusterer.transform(fused), labels)
    n_found = len(set(labels.tolist()) - {-1})

    ablation = run_ablation(cnn, seg, expert, k=target_k, random_state=random_state,
                            n_seeds=5, n_bootstrap=0).set_index("feature_set")
    h2 = {"nmi_cnn_only": float(ablation.loc["cnn_only", "nmi"]),
          "nmi_fusion": float(ablation.loc["fusion_block_pca", "nmi"]),
          "ari": float(ablation.loc["fusion_block_pca", "ari"])}
    proposal = propose_regrouping(labels, train, expert_group_col="expert_group")
    model = serving.RegroupModel(fusion_info, clusterer, proposal["group_map"])
    print(f"[regroup_train] silhouette {silhouette:.4f}, {n_found} clusters; NMI cnn_only "
          f"{h2['nmi_cnn_only']:.4f}, fusion {h2['nmi_fusion']:.4f}; proposal "
          f"{proposal['n_merges']} merges, {proposal['n_splits']} splits")

    if mlflow_experiment:
        mlflow.set_experiment(mlflow_experiment)
    with mlflow.start_run(run_name=f"defect_regroup_{run_id}") as run:
        mlflow.log_params({"run_id": run_id, "target_k": target_k, "method": method,
                           "distance_metric": distance_metric,
                           "fusion_method": serving.FUSION_METHOD,
                           "pca_components": pca_components, "random_state": random_state,
                           "subsample_n": subsample_n, "n_rows": len(train),
                           "n_excluded": n_excluded, "obt_table": obt_table})
        mlflow.log_metrics({"silhouette_score": float(silhouette),
                            "n_clusters_found": n_found,
                            "nmi_model": float(normalized_mutual_info_score(expert, labels)),
                            **h2,
                            "proposal_nmi_before": float(proposal["nmi_before"]),
                            "proposal_nmi_after": float(proposal["nmi_after"]),
                            "proposal_n_merges": int(proposal["n_merges"]),
                            "proposal_n_splits": int(proposal["n_splits"])})
        mlflow.log_dict({"group_map": model.group_map, "family_ids": model.family_ids,
                         "k_proposed": int(proposal["k_proposed"])}, "proposal/remap.json")
        mlflow.log_text(proposal["proposal_df"].to_csv(index=False), "proposal/proposal.csv")
        model_uri, version = serving.log_regroup_model(
            model, serving.example_frame(cnn[:2], morpho[:2]), model_name)
        mlflow_run_id = run.info.run_id
    print(f"[regroup_train] registered {model_name} v{version} (run {mlflow_run_id})")

    out = serving.assignment_frame(train, model.assign_batch(cnn, morpho), [None] * len(train),
                                   model, model_name, version, "training", now_utc(), run_id,
                                   h2)
    (spark.createDataFrame(out, schema=serving.regroup_schema())
     .write.format("delta").mode("append").saveAsTable(regroup_table))
    print(f"[regroup_train] {len(out)} training rows -> {regroup_table}")

    return {"n_rows": len(train), "n_excluded": n_excluded, "target_k": target_k,
            "method": method, "silhouette_score": float(silhouette), **h2,
            "k_proposed": int(proposal["k_proposed"]), "model_name": model_name,
            "model_version": version, "model_uri": model_uri, "mlflow_run_id": mlflow_run_id,
            "regroup_table": regroup_table}


def _load_sibling(filename: str):
    import importlib.util
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), filename)
    spec = importlib.util.spec_from_file_location(filename.replace(".py", ""), path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
