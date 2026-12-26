"""
Databricks Script 3 — Online Cluster Assignment
===============================================

Assigns new coils to the clusters of the served flatness model and appends the assignments.
The table contract is defined in ``flatness_clustering/serving.py``.

Input:
    * steeldefect_flatness.incoming_profiles, an append-only table with the columns of
      raw_profiles (see ``01_feature_extraction.py``).
    * The served model: the version that the registry alias (default ``@champion``) of the
      flatness model points at when the run starts. Training never sets that alias (see
      ``02_clustering_training.py``); without it the run stops before reading any coil.

Output:
    steeldefect_flatness.cluster_assignments, appended: one row per coil with
    ``source = 'online'``, the model name and the version that assigned it. A coil whose
    profile fails to decode or extract keeps its row, without a cluster and with its
    ``error``. When more than ``max_failure_fraction`` of the run's coils fail, the run fails
    after its rows are written.

Modes:
    * ``batch``: every row of the input table, once.
    * ``incremental``: the rows that arrived since the last run, read as a Delta stream with
      ``trigger(availableNow=True)``: the run processes what is there, then stops. It is
      meant to be scheduled; it is not a continuous stream. ``checkpoint_path`` remembers
      what was processed. Each micro-batch is written with Delta's idempotent-write options
      (``txnAppId``, ``txnVersion``), so a micro-batch replayed after a failure is not
      appended twice.

The model is loaded once, on the driver, and travels to the workers inside the
``mapInPandas`` function; each task assigns its rows batch by batch, with one call of
``CoilClusterer.assign_batch`` per batch.

Entry point: ``main(spark, ...)``, called by ``steeldefect_platform/run_task.py`` as the
``flatness_assign`` task of the bundle.
"""

from __future__ import annotations

import hashlib
import os
import sys
from typing import Optional

INCOMING_TABLE = "steeldefect_flatness.incoming_profiles"
ASSIGNMENT_TABLE = "steeldefect_flatness.cluster_assignments"
MODEL_NAME = "steeldefect_flatness_clusterer"   # steeldefect_platform.mlflow_registry.FLATNESS_CLUSTERER
RAW_COLUMNS = ("coil_id", "grade", "customer", "timestamp", "profile_blob",
               "profile_width", "profile_length")
MODES = ("batch", "incremental")


def _repo_root() -> str:
    """``STEELDEFECT_WORKSPACE_ROOT`` when set (as ``jobs._load_script`` reads it), else the
    checkout that holds this script."""
    return (os.environ.get("STEELDEFECT_WORKSPACE_ROOT")
            or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def _bootstrap_path() -> None:
    root = _repo_root()
    if root not in sys.path:
        sys.path.insert(0, root)


def load_served_model(model_name: str, alias: str):
    """(version, model) of the version that ``@alias`` of ``model_name`` points at."""
    import mlflow

    from steeldefect_platform.mlflow_registry import alias_version

    version = alias_version(model_name, alias)
    if version is None:
        raise RuntimeError(
            f"@{alias} of {model_name} is not set: no version is served. Train with "
            f"02_clustering_training.py, read the run, then set the alias on the version "
            f"to serve (docs/deploy-runbook.md).")
    return version, mlflow.sklearn.load_model(f"models:/{model_name}/{version}")


def now_utc():
    """The run's ``assigned_at``: now, in UTC, to the microsecond Delta stores."""
    import pandas as pd
    return pd.Timestamp.now(tz="UTC").floor("us")


def assign(df, clusterer, model_name: str, version: int, assigned_at):
    """The assignments of the coils of ``df``, a DataFrame with the raw_profiles columns."""
    from flatness_clustering import serving
    return df.select(*RAW_COLUMNS).mapInPandas(
        serving.profile_assigner(clusterer, model_name, version, assigned_at),
        schema=serving.ddl(serving.ASSIGNMENT_COLUMNS))


def check_failures(spark, assignment_table: str, model_name: str, version: int,
                   assigned_at, max_failure_fraction: float) -> dict:
    """Count the rows that one run (or micro-batch) appended, and fail on too many errors."""
    from pyspark.sql import functions as F

    rows = (spark.table(assignment_table)
            .filter((F.col("source") == "online") & (F.col("model_name") == model_name)
                    & (F.col("model_version") == int(version))
                    & (F.col("assigned_at") == F.lit(assigned_at.to_pydatetime())))
            .agg(F.count(F.lit(1)).alias("n"), F.count("error").alias("n_failed"))
            .collect()[0])
    n, n_failed = int(rows["n"]), int(rows["n_failed"])
    print(f"[online_assignment] {n} coils assigned by v{version}, {n_failed} failed")
    if n_failed > max_failure_fraction * n:
        raise RuntimeError(
            f"{n_failed} of {n} coils could not be assigned, more than "
            f"{max_failure_fraction:.1%}: see the error column of {assignment_table} for "
            f"assigned_at = {assigned_at.isoformat()}")
    return {"n_coils": n, "n_failed": n_failed}


def main(spark, incoming_table: str = INCOMING_TABLE,
         assignment_table: str = ASSIGNMENT_TABLE, model_name: str = MODEL_NAME,
         alias: str = "champion", mode: str = "batch",
         checkpoint_path: Optional[str] = None, registry_uri: Optional[str] = None,
         max_failure_fraction=0.01) -> dict:
    """Assign the coils of ``incoming_table`` with the version ``@alias`` serves.

    ``incremental`` mode needs ``checkpoint_path``, a location that persists between runs
    (a Unity Catalog volume, for instance). Returns the served version and, in batch mode,
    the counts of the run.
    """
    _bootstrap_path()
    from flatness_clustering import serving
    from steeldefect_platform.mlflow_registry import use_registry

    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    if mode == "incremental" and not checkpoint_path:
        raise ValueError("incremental mode needs a checkpoint_path that persists between runs")
    max_failure_fraction = serving.as_fraction(max_failure_fraction, "max_failure_fraction")
    if registry_uri:
        use_registry(registry_uri)
    version, clusterer = load_served_model(model_name, alias)
    serving.limit_arrow_batches(spark)
    print(f"[online_assignment] serving {model_name} v{version} (@{alias}), {mode} mode")

    if mode == "batch":
        assigned_at = now_utc()
        (assign(spark.table(incoming_table), clusterer, model_name, version, assigned_at)
         .write.format("delta").mode("append").saveAsTable(assignment_table))
        counts = check_failures(spark, assignment_table, model_name, version, assigned_at,
                                max_failure_fraction)
        return {"model_name": model_name, "model_version": version, "mode": mode, **counts}

    # A fixed id per (checkpoint, table) pair: Delta skips a (txnAppId, txnVersion) pair it
    # has already committed, so a replayed micro-batch is not appended twice.
    app_id = "flatness_assign_" + hashlib.sha256(
        f"{checkpoint_path}|{assignment_table}".encode("utf-8")).hexdigest()[:16]

    def write_batch(batch_df, batch_id: int) -> None:
        assigned_at = now_utc()
        (assign(batch_df, clusterer, model_name, version, assigned_at)
         .write.format("delta").mode("append")
         .option("txnAppId", app_id).option("txnVersion", int(batch_id))
         .saveAsTable(assignment_table))
        check_failures(batch_df.sparkSession, assignment_table, model_name, version,
                       assigned_at, max_failure_fraction)

    query = (spark.readStream.table(incoming_table).writeStream
             .option("checkpointLocation", checkpoint_path)
             .foreachBatch(write_batch)
             .trigger(availableNow=True)
             .start())
    query.awaitTermination()
    print("[online_assignment] incremental run done: every available row processed")
    return {"model_name": model_name, "model_version": version, "mode": mode}
