"""
Databricks Script 3 — Online Regrouping
=======================================

Assigns OBT rows to the clusters of the served regrouping model and appends the
assignments. The contract is defined in ``defect_clustering/serving.py``.

Input:
    * steeldefect.obt_segmentations: the defects with a CNN vector (``serving.ASSIGNABLE``).
    * The served model: the version that the registry alias (default ``@champion``) of the
      regrouping model points at when the run starts. Training never sets that alias (see
      ``02_regroup_train.py``); without it the run stops before reading any row. The job
      used to load the deprecated ``Production`` stage when no alias was set.

Output:
    steeldefect.defect_regrouping, appended: one row per OBT row with ``source = 'online'``,
    the model name and the version that assigned it. Each row goes through the fusion fitted
    on the version's training rows; the job used to fit a new fusion on every batch, which
    put a batch's rows in another space than the clusters'. A row whose features are
    missing or invalid keeps its row, without a cluster and with its ``error``. When more
    than ``max_failure_fraction`` of the run's rows fail, the run fails after its rows are
    written.

Modes:
    * ``batch``: every assignable row of the OBT, once: a backfill.
    * ``incremental``: the rows that arrived since the last run, read as a Delta stream with
      ``trigger(availableNow=True)``: the run processes what is there, then stops; it is
      meant to be scheduled. ``checkpoint_path`` remembers what was processed; the first run
      processes every row already there. The OBT also receives commits that rewrite rows (the
      severity write-back, the labelling of the active-learning pool), on which a Delta
      stream fails: the stream skips them (``skipChangeCommits``) and sees the ingestion's
      inserts, which add rows without rewriting any. A row that arrives without a CNN vector
      is therefore not assigned, then or later. Each micro-batch is written with Delta's
      idempotent-write options (``txnAppId``, ``txnVersion``), so a micro-batch replayed
      after a failure is not appended twice.

The model is loaded once, on the driver, and travels to the workers inside the
``mapInPandas`` function; each task assigns its rows batch by batch. The job used to collect
each batch on the driver.

Entry point: ``main(spark, ...)``, called by ``steeldefect_platform/run_task.py`` as the
``online_regroup`` task of the bundle.
"""

from __future__ import annotations

import hashlib
import os
import sys
from typing import Optional

OBT_TABLE = "steeldefect.obt_segmentations"
REGROUP_TABLE = "steeldefect.defect_regrouping"
MODEL_NAME = "steeldefect_defect_clusterer"   # steeldefect_platform.mlflow_registry.DEFECT_CLUSTERER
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
            f"02_regroup_train.py, read the run, then set the alias on the version to serve "
            f"(docs/deploy-runbook.md).")
    return version, mlflow.sklearn.load_model(f"models:/{model_name}/{version}")


def now_utc():
    """The run's ``created_ts``: now, in UTC, to the microsecond Delta stores."""
    import pandas as pd
    return pd.Timestamp.now(tz="UTC").floor("us")


def assign(df, model, model_name: str, version: int, created_ts, run_id: str):
    """The assignments of the OBT rows of ``df``."""
    from defect_clustering import serving
    return df.select(*serving.INPUT_COLUMNS).mapInPandas(
        serving.regroup_assigner(model, model_name, version, created_ts, run_id),
        schema=serving.regroup_schema())


def check_failures(spark, regroup_table: str, model_name: str, version: int, created_ts,
                   max_failure_fraction: float) -> dict:
    """Count the rows that one run (or micro-batch) appended, and fail on too many errors."""
    from pyspark.sql import functions as F

    rows = (spark.table(regroup_table)
            .filter((F.col("source") == "online") & (F.col("model_name") == model_name)
                    & (F.col("model_version") == int(version))
                    & (F.col("created_ts") == F.lit(created_ts.to_pydatetime())))
            .agg(F.count(F.lit(1)).alias("n"), F.count("error").alias("n_failed"))
            .collect()[0])
    n, n_failed = int(rows["n"]), int(rows["n_failed"])
    print(f"[online_regroup] {n} rows assigned by v{version}, {n_failed} failed")
    if n_failed > max_failure_fraction * n:
        raise RuntimeError(
            f"{n_failed} of {n} rows could not be assigned, more than "
            f"{max_failure_fraction:.1%}: see the error column of {regroup_table} for "
            f"created_ts = {created_ts.isoformat()}")
    return {"n_rows": n, "n_failed": n_failed}


def main(spark, obt_table: str = OBT_TABLE, regroup_table: str = REGROUP_TABLE,
         model_name: str = MODEL_NAME, alias: str = "champion", mode: str = "batch",
         checkpoint_path: Optional[str] = None, registry_uri: Optional[str] = None,
         max_failure_fraction=0.01, run_id: str = "online") -> dict:
    """Assign the defects of ``obt_table`` with the version ``@alias`` serves.

    ``incremental`` mode needs ``checkpoint_path``, a location that persists between runs (a
    Unity Catalog volume, for instance). ``run_id`` is the rows' ``run_id``, the table's
    partition. Returns the served version and, in batch mode, the counts of the run.
    """
    _bootstrap_path()
    from defect_clustering import serving
    from steeldefect_platform.mlflow_registry import use_registry

    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    if mode == "incremental" and not checkpoint_path:
        raise ValueError("incremental mode needs a checkpoint_path that persists between runs")
    max_failure_fraction = serving.as_fraction(max_failure_fraction, "max_failure_fraction")
    if registry_uri:
        use_registry(registry_uri)
    version, model = load_served_model(model_name, alias)
    print(f"[online_regroup] serving {model_name} v{version} (@{alias}), {mode} mode")

    if mode == "batch":
        created_ts = now_utc()
        rows = spark.table(obt_table).where(serving.ASSIGNABLE)
        (assign(rows, model, model_name, version, created_ts, run_id)
         .write.format("delta").mode("append").saveAsTable(regroup_table))
        counts = check_failures(spark, regroup_table, model_name, version, created_ts,
                                max_failure_fraction)
        return {"model_name": model_name, "model_version": version, "mode": mode, **counts}

    # A fixed id per (checkpoint, table) pair: Delta skips a (txnAppId, txnVersion) pair it
    # has already committed, so a replayed micro-batch is not appended twice.
    app_id = "online_regroup_" + hashlib.sha256(
        f"{checkpoint_path}|{regroup_table}".encode("utf-8")).hexdigest()[:16]

    def write_batch(batch_df, batch_id: int) -> None:
        created_ts = now_utc()
        (assign(batch_df, model, model_name, version, created_ts, run_id)
         .write.format("delta").mode("append")
         .option("txnAppId", app_id).option("txnVersion", int(batch_id))
         .saveAsTable(regroup_table))
        check_failures(batch_df.sparkSession, regroup_table, model_name, version, created_ts,
                       max_failure_fraction)

    stream = (spark.readStream.option("skipChangeCommits", "true").table(obt_table)
              .where(serving.ASSIGNABLE))
    query = (stream.writeStream
             .option("checkpointLocation", checkpoint_path)
             .foreachBatch(write_batch)
             .trigger(availableNow=True)
             .start())
    query.awaitTermination()
    print("[online_regroup] incremental run done: every available row processed")
    return {"model_name": model_name, "model_version": version, "mode": mode}
