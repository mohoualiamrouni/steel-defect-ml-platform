"""Databricks Jobs orchestration for the SteelDefect platform.

``JOBS_DAG`` declares the task dependency graph; the ``job_*`` functions are the
entrypoints each Databricks task calls.  The heavy lifting lives in the
per-subject ``databricks/`` modules (created under each pipeline package); these
wrappers exist so the DAG is declared in one place and the platform owns the
schedule.

DAG (see report appendix ``app:mlops``)::

    ingest (stream/availableNow)
      ├─ al_pool_build (weekly) ─ [expert label] ─ MERGE is_labeled
      │     └─ segmenter_train ─ ab_decision ─(promote_B, @champion still A?)─ @champion -> B
      ├─ defect_regroup_train (per release) ─ register(steeldefect_defect_clusterer)
      │     └─ [@champion set by hand] ─ online_regroup (hourly)
      └─ severity_score (per-coil µbatch) ─ upsert severity ─ cutting_plan
    drift_monitor (on demand, once per campaign pair) ─ a row of steeldefect.drift_checks;
      an alarm triggers nothing: a person reads it
    flatness_features ─ flatness_train ─ [@champion set by hand] ─ flatness_assign (hourly)

No Spark import at module load.
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional

#: task -> list of upstream task names it depends on.
JOBS_DAG: Dict[str, List[str]] = {
    "ingest": [],
    "al_pool_build": ["ingest"],
    "segmenter_train": ["al_pool_build"],
    "ab_decision": ["segmenter_train"],
    "defect_regroup_train": ["ingest"],
    "online_regroup": ["defect_regroup_train"],
    "severity_score": ["ingest"],
    "cutting_plan": ["severity_score"],
    "drift_monitor": ["ingest"],
    "optimize_obt": ["ingest"],  # periodic OPTIMIZE ... ZORDER maintenance
    # P4 self-supervised perception (release-triggered, off the daily cron):
    "ssl_pretrain": ["ingest"],          # SSL foundation encoder on the unlabeled stream
    "embedding_refresh": ["ssl_pretrain"],  # re-embed OBT + probe uplift
    "openset_score": ["ingest"],         # stream novelty scoring -> steeldefect.novelty_candidates
    # Flatness clustering, fed by the mill's profile tables rather than the OBT. A trained
    # version is served once someone sets @champion on it, by hand: no task does.
    "flatness_features": [],
    "flatness_train": ["flatness_features"],
    "flatness_assign": ["flatness_train"],
}


def _spark():
    from pyspark.sql import SparkSession
    return SparkSession.builder.getOrCreate()


def _load_script(rel_path: str):
    """Import a numeric-prefixed Databricks job script by file path.

    Job scripts (e.g. ``01_al_pool_build.py``) follow the flatness pilot naming
    and are not importable as ``module.name``; in Databricks a Job task points
    at the notebook path directly.  Here we load them via importlib so the
    orchestrator can call their ``main()`` uniformly.
    """
    import importlib.util
    root = os.environ.get("STEELDEFECT_WORKSPACE_ROOT",
                          os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    path = os.path.join(root, rel_path)
    spec = importlib.util.spec_from_file_location(
        rel_path.replace("/", ".").replace(".py", ""), path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def job_ingest(**kw) -> None:
    from .ingestion import ingest_steeldefect_stream
    ingest_steeldefect_stream(_spark(), **kw)


def job_al_pool_build(cycle_start: str, budget: int = 200, **kw) -> None:
    m = _load_script("steeldefect_active_learning/databricks/01_al_pool_build.py")
    m.main(_spark(), cycle_start=cycle_start, budget=budget, **kw)


def job_ab_decision(eval_dataset_id: str, model_a_version, model_b_version,
                    promote=True, config_path: Optional[str] = None,
                    model_name: Optional[str] = None,
                    registry_uri: Optional[str] = None) -> Optional[str]:
    """Decide on challenger ``model_b_version`` against champion ``model_a_version``.

    The versions are registry versions of ``model_name`` (default: the job's
    ``steeldefect_segmenter``; on Unity Catalog, the full catalog.schema.model name), and
    job parameters may pass them, and ``promote``, as strings. Returns the URI of the
    version promoted, else None.
    """
    m = _load_script("steeldefect_active_learning/databricks/02_ab_decision.py")
    return m.main(_spark(), eval_dataset_id, model_a_version, model_b_version,
                  model_name=m.MODEL_NAME if model_name is None else model_name,
                  promote=promote,
                  config_path=config_path, registry_uri=registry_uri)


# The regrouping entrypoints, like the flatness ones below, repeat their scripts'
# parameters, defaults included (steeldefect_platform/tests/test_bundle.py checks it).

def job_defect_regroup(run_id: str, target_k=28, method: str = "minibatch_kmeans",
                       distance_metric: str = "cosine", pca_components=50, random_state=42,
                       subsample_n=8000, obt_table: str = "steeldefect.obt_segmentations",
                       regroup_table: str = "steeldefect.defect_regrouping",
                       model_name: str = "steeldefect_defect_clusterer",
                       mlflow_experiment: Optional[str] = None,
                       registry_uri: Optional[str] = None) -> Dict:
    m = _load_script("defect_clustering/databricks/02_regroup_train.py")
    return m.main(_spark(), run_id=run_id, target_k=target_k, method=method,
                  distance_metric=distance_metric, pca_components=pca_components,
                  random_state=random_state, subsample_n=subsample_n, obt_table=obt_table,
                  regroup_table=regroup_table, model_name=model_name,
                  mlflow_experiment=mlflow_experiment, registry_uri=registry_uri)


def job_online_regroup(obt_table: str = "steeldefect.obt_segmentations",
                       regroup_table: str = "steeldefect.defect_regrouping",
                       model_name: str = "steeldefect_defect_clusterer",
                       alias: str = "champion", mode: str = "batch",
                       checkpoint_path: Optional[str] = None,
                       registry_uri: Optional[str] = None,
                       max_failure_fraction=0.01, run_id: str = "online") -> Dict:
    m = _load_script("defect_clustering/databricks/03_online_regroup.py")
    return m.main(_spark(), obt_table=obt_table, regroup_table=regroup_table,
                  model_name=model_name, alias=alias, mode=mode,
                  checkpoint_path=checkpoint_path, registry_uri=registry_uri,
                  max_failure_fraction=max_failure_fraction, run_id=run_id)


def job_severity(since: str = "2026-01-01") -> None:
    m = _load_script("datamining/databricks/01_severity_score.py")
    m.main(_spark(), since=since)


def job_cutting(since: str = "2026-01-01") -> None:
    m = _load_script("datamining/databricks/02_cutting_plan.py")
    m.main(_spark(), since=since)


def job_drift_monitor(reference_campaign: str, current_campaign: str, run_id: str,
                      embedding_model_uri: Optional[str] = None, alpha=0.05,
                      permutations=1999, max_coils=200, max_rows_per_coil=5,
                      dry_run=False) -> Dict:
    """Check ``current_campaign`` against ``reference_campaign`` with the calibrated test, which
    permutes whole coils, and record the check in ``steeldefect.drift_checks``: one check per
    campaign pair (steeldefect_monitoring/databricks/01_drift_check.py says what an alarm
    means). Returns the check's row, or with ``dry_run`` what it would compare."""
    m = _load_script("steeldefect_monitoring/databricks/01_drift_check.py")
    return m.main(_spark(), reference_campaign=reference_campaign,
                  current_campaign=current_campaign, run_id=run_id,
                  embedding_model_uri=embedding_model_uri, alpha=alpha,
                  permutations=permutations, max_coils=max_coils,
                  max_rows_per_coil=max_rows_per_coil, dry_run=dry_run)


def job_optimize_obt(table: str = "steeldefect.obt_segmentations") -> None:
    """Periodic file-compaction + Z-ORDER maintenance pass on the OBT."""
    from .obt_schema import optimize_obt
    optimize_obt(_spark(), table=table)


def job_ssl_pretrain(run_id: str, epochs: int = 20, **kw) -> None:
    m = _load_script("steeldefect_ssl/databricks/01_ssl_pretrain.py")
    m.main(_spark(), run_id=run_id, epochs=epochs, **kw)


def job_ssl_refresh(run_id: str, **kw) -> None:
    m = _load_script("steeldefect_ssl/databricks/02_embedding_refresh.py")
    m.main(_spark(), run_id=run_id, **kw)


def job_ssl_openset(since: str = "2026-01-01", run_id: str = "ssl-latest", **kw) -> Dict:
    m = _load_script("steeldefect_ssl/databricks/03_openset_score.py")
    return m.main(_spark(), since=since, run_id=run_id, **kw)


# The flatness entrypoints repeat their scripts' parameters, defaults included, so that the
# bundle's arguments are checked against them (steeldefect_platform/tests/test_bundle.py
# also checks that the two signatures stay equal).

def job_flatness_features(input_table: str = "steeldefect_flatness.raw_profiles",
                          output_table: str = "steeldefect_flatness.coil_features",
                          max_failure_fraction=0.01,
                          mlflow_experiment: Optional[str] = None) -> Dict:
    m = _load_script("flatness_clustering/databricks/01_feature_extraction.py")
    return m.main(_spark(), input_table=input_table, output_table=output_table,
                  max_failure_fraction=max_failure_fraction,
                  mlflow_experiment=mlflow_experiment)


def job_flatness_train(feature_table: str = "steeldefect_flatness.coil_features",
                       assignment_table: str = "steeldefect_flatness.cluster_assignments",
                       model_name: str = "steeldefect_flatness_clusterer", n_clusters=14,
                       method: str = "kmeans", random_state=42,
                       mlflow_experiment: Optional[str] = None,
                       registry_uri: Optional[str] = None) -> Dict:
    m = _load_script("flatness_clustering/databricks/02_clustering_training.py")
    return m.main(_spark(), feature_table=feature_table, assignment_table=assignment_table,
                  model_name=model_name, n_clusters=n_clusters, method=method,
                  random_state=random_state, mlflow_experiment=mlflow_experiment,
                  registry_uri=registry_uri)


def job_flatness_assign(incoming_table: str = "steeldefect_flatness.incoming_profiles",
                        assignment_table: str = "steeldefect_flatness.cluster_assignments",
                        model_name: str = "steeldefect_flatness_clusterer",
                        alias: str = "champion", mode: str = "batch",
                        checkpoint_path: Optional[str] = None,
                        registry_uri: Optional[str] = None,
                        max_failure_fraction=0.01) -> Dict:
    m = _load_script("flatness_clustering/databricks/03_online_assignment.py")
    return m.main(_spark(), incoming_table=incoming_table, assignment_table=assignment_table,
                  model_name=model_name, alias=alias, mode=mode,
                  checkpoint_path=checkpoint_path, registry_uri=registry_uri,
                  max_failure_fraction=max_failure_fraction)


def topological_order() -> List[str]:
    """Return a valid execution order of JOBS_DAG (Kahn's algorithm)."""
    indeg = {k: len(v) for k, v in JOBS_DAG.items()}
    order: List[str] = []
    ready = [k for k, d in indeg.items() if d == 0]
    while ready:
        n = ready.pop()
        order.append(n)
        for m, deps in JOBS_DAG.items():
            if n in deps:
                indeg[m] -= 1
                if indeg[m] == 0:
                    ready.append(m)
    return order
