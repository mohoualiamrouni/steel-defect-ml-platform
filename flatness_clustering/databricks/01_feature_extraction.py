"""
Databricks Script 1 — Feature Extraction
========================================

Reads the raw flatness profiles, extracts the 1,105 features of every coil, and rewrites the
feature table. The table contract (columns, types, error rows) is defined in
``flatness_clustering/serving.py``.

Input:
    steeldefect_flatness.raw_profiles
        coil_id         STRING
        grade           STRING
        customer        STRING
        timestamp       TIMESTAMP
        profile_blob    BINARY   -- raw little-endian float32, width x length values,
                                    row-major, no header, no compression
        profile_width   INT
        profile_length  INT

Output:
    steeldefect_flatness.coil_features (overwritten at each run)
        coil_id, grade, customer, timestamp, extraction_error (STRING, null when the
        extraction succeeded) and the 1,105 feature columns (DOUBLE, null when it failed).

A coil whose profile fails to decode or extract keeps its row, marked by
``extraction_error``: it is never turned into a vector of zeros that would be clustered as
a real coil. When more than ``max_failure_fraction`` of the coils fail, the job fails after
writing the table, so that the rows can be inspected; the table's previous version stays in
the Delta history.

MLflow (when ``mlflow_experiment`` is given): a run with the table names and the counts of
coils, failed coils and features.

Entry point: ``main(spark, ...)``, called by ``steeldefect_platform/run_task.py`` as the
``flatness_features`` task of the bundle.
"""

from __future__ import annotations

import os
import sys
from typing import Optional

RAW_TABLE = "steeldefect_flatness.raw_profiles"
FEATURE_TABLE = "steeldefect_flatness.coil_features"


def _repo_root() -> str:
    """``STEELDEFECT_WORKSPACE_ROOT`` when set (as ``jobs._load_script`` reads it), else the
    checkout that holds this script."""
    return (os.environ.get("STEELDEFECT_WORKSPACE_ROOT")
            or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def _bootstrap_path() -> None:
    root = _repo_root()
    if root not in sys.path:
        sys.path.insert(0, root)


def main(spark, input_table: str = RAW_TABLE, output_table: str = FEATURE_TABLE,
         max_failure_fraction=0.01, mlflow_experiment: Optional[str] = None) -> dict:
    """Extract the features of every coil of ``input_table`` into ``output_table``.

    Returns the counts: coils, failed coils, features.
    """
    _bootstrap_path()
    from flatness_clustering import serving
    from flatness_clustering.features.statistical_features import feature_names

    max_failure_fraction = serving.as_fraction(max_failure_fraction, "max_failure_fraction")
    serving.limit_arrow_batches(spark)
    columns = serving.feature_columns()
    features = (spark.table(input_table)
                .select("coil_id", "grade", "customer", "timestamp", "profile_blob",
                        "profile_width", "profile_length")
                .mapInPandas(serving.feature_extractor(), schema=serving.ddl(columns)))
    (features.write.format("delta").mode("overwrite").option("overwriteSchema", "true")
     .saveAsTable(output_table))

    written = spark.table(output_table)
    n_coils = written.count()
    n_failed = written.filter("extraction_error IS NOT NULL").count()
    summary = {"input_table": input_table, "output_table": output_table, "n_coils": n_coils,
               "n_failed": n_failed, "n_features": len(feature_names())}
    print(f"[feature_extraction] {n_coils} coils, {n_failed} failed -> {output_table}")

    if mlflow_experiment:
        import mlflow
        mlflow.set_experiment(mlflow_experiment)
        with mlflow.start_run(run_name="flatness_feature_extraction"):
            mlflow.log_params({"input_table": input_table, "output_table": output_table,
                               "max_failure_fraction": max_failure_fraction})
            mlflow.log_metrics({"n_coils": n_coils, "n_failed": n_failed,
                                "n_features": summary["n_features"]})

    if n_failed > max_failure_fraction * n_coils:
        raise RuntimeError(
            f"{n_failed} of {n_coils} coils failed to extract, more than "
            f"{max_failure_fraction:.1%}: see extraction_error in {output_table}")
    return summary
