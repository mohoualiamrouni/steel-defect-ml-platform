"""The two defect-regrouping jobs on a local Spark session with Delta Lake.

The CI's ``spark`` job runs this module (Spark 3.5 and Delta 3.2, as on the bundle's 15.4
runtime, with Java 17). It is skipped where pyspark, delta-spark or Java is missing, which
includes the ``test`` job; with ``STEELDEFECT_REQUIRE_SPARK=1``, as in the ``spark`` job, a
missing piece fails the module instead, so that the job cannot pass without running it.

The OBT is created with ``obt_schema.create_table`` and filled with ``seed_obt``'s rows, and
its severity is written back with ``ingestion.upsert_severity``, a MERGE that rewrites rows:
the production path.
"""
from __future__ import annotations

import importlib
import os
import shutil

import numpy as np
import pytest

REQUIRED = os.environ.get("STEELDEFECT_REQUIRE_SPARK") == "1"


def _needed(module: str):
    return importlib.import_module(module) if REQUIRED else pytest.importorskip(module)


_needed("pyspark")
_needed("delta")
mlflow = _needed("mlflow")
if shutil.which("java") is None and not os.environ.get("JAVA_HOME"):
    if REQUIRED:
        raise RuntimeError("STEELDEFECT_REQUIRE_SPARK is set, but Java is missing")
    pytest.skip("Spark needs Java", allow_module_level=True)

from defect_clustering import serving  # noqa: E402
from steeldefect_platform import obt_schema, seed_obt  # noqa: E402
from steeldefect_platform.ingestion import upsert_severity  # noqa: E402

pytestmark = pytest.mark.spark

training = importlib.import_module("defect_clustering.databricks.02_regroup_train")
online = importlib.import_module("defect_clustering.databricks.03_online_regroup")

OBT = obt_schema.OBT_TABLE
TABLE = serving.REGROUP_TABLE


@pytest.fixture(scope="module")
def spark(tmp_path_factory):
    from delta import configure_spark_with_delta_pip
    from pyspark.sql import SparkSession

    builder = (SparkSession.builder.master("local[2]").appName("regroup-jobs")
               .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
               .config("spark.sql.catalog.spark_catalog",
                       "org.apache.spark.sql.delta.catalog.DeltaCatalog")
               .config("spark.sql.warehouse.dir", str(tmp_path_factory.mktemp("warehouse")))
               .config("spark.sql.shuffle.partitions", "2")
               .config("spark.sql.session.timeZone", "UTC")
               .config("spark.sql.execution.arrow.pyspark.enabled", "true")
               .config("spark.ui.enabled", "false"))
    session = configure_spark_with_delta_pip(builder).getOrCreate()
    session.sql("CREATE DATABASE IF NOT EXISTS steeldefect")
    obt_schema.create_table(session)          # the OBT and its companions, from their DDL
    yield session
    session.stop()


@pytest.fixture(scope="module")
def registry(tmp_path_factory):
    root = tmp_path_factory.mktemp("mlflow")
    original = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(f"sqlite:///{(root / 'mlflow.db').as_posix()}")
    mlflow.create_experiment("regroup-spark", artifact_location=(root / "artifacts").as_uri())
    yield mlflow.tracking.MlflowClient()
    mlflow.set_tracking_uri(original)


def seed_rows(n_coils: int, seed: int, prefix: str):
    rows = seed_obt._generate_rows(n_coils, seed)
    for row in rows:                        # distinct ids across the batches of a test
        row["segmentation_id"] = f"{prefix}-{row['segmentation_id']}"
    return rows


def append(spark, rows) -> None:
    seed_obt._to_obt_df(spark, rows).write.format("delta").mode("append").saveAsTable(OBT)


def spark_types(spark, table: str):
    return [(f.name, f.dataType.simpleString()) for f in spark.table(table).schema.fields]


def declared(columns):
    return [(name, kind.lower()) for name, kind in columns]


def test_the_two_jobs_end_to_end(spark, registry, tmp_path, monkeypatch):
    # --- 1. Training on the OBT: version 1, its rows under the declared schema ----------
    first = seed_rows(5, seed=7, prefix="A")
    append(spark, first)
    summary = training.main(spark, run_id="2026-05", target_k="8", pca_components="20",
                            subsample_n="0", mlflow_experiment="regroup-spark")
    assert (summary["model_version"], summary["n_rows"], summary["n_excluded"]) == (
        1, len(first), 0)
    # The table was created from its DDL: the rows must fit it exactly (the job used to
    # write a string into the TIMESTAMP column and a bigint into the INT one).
    assert spark_types(spark, TABLE) == declared(serving.REGROUP_COLUMNS)
    rows = spark.table(TABLE).toPandas()
    assert len(rows) == len(first) and set(rows["source"]) == {"training"}
    assert set(rows["model_version"]) == {1} and rows["error"].isna().all()
    assert rows["confidence"].between(0, 1).all() and rows["confidence"].nunique() > 1
    assert rows[["nmi_cnn_only", "nmi_fusion", "ari"]].notna().all().all()
    run = registry.get_run(summary["mlflow_run_id"])
    artifacts = {a.path for a in registry.list_artifacts(run.info.run_id, "proposal")}
    assert artifacts == {"proposal/proposal.csv", "proposal/remap.json"}

    # --- 2. Nothing is served before someone sets the alias -----------------------------
    with pytest.raises(RuntimeError,
                       match="@champion of steeldefect_defect_clusterer is not set"):
        online.main(spark)
    registry.set_registered_model_alias(training.MODEL_NAME, "champion", 1)

    # --- 3. Batch: every assignable row, bad rows marked --------------------------------
    bad = seed_rows(1, seed=8, prefix="B")[:4]
    bad[0]["cnn_vector"] = bad[0]["cnn_vector"][:-1]            # 959 values
    bad[1]["area"] = None                                       # a missing descriptor
    append(spark, bad)
    loads = []
    load_model = mlflow.sklearn.load_model
    monkeypatch.setattr(mlflow.sklearn, "load_model",
                        lambda uri: loads.append(uri) or load_model(uri))
    summary = online.main(spark, max_failure_fraction=0.05)
    assert loads == [f"models:/{training.MODEL_NAME}/1"]       # once, on the driver
    n_obt = len(first) + len(bad)
    assert (summary["n_rows"], summary["n_failed"]) == (n_obt, 2)
    assert spark_types(spark, TABLE) == declared(serving.REGROUP_COLUMNS)
    served = (spark.table(TABLE).filter("source = 'online'").toPandas()
              .set_index("segmentation_id"))
    assert served.loc[bad[0]["segmentation_id"], "error"].startswith(
        "ValueError: cnn_vector has 959 values")
    assert pd_isna(served.loc[bad[1]["segmentation_id"], "cluster_id"])
    assert served[["nmi_cnn_only", "nmi_fusion", "ari"]].isna().all().all()
    # The rows of the training data get the clusters they were trained with.
    trained = spark.table(TABLE).filter("source = 'training'").toPandas().set_index(
        "segmentation_id")
    ids = [r["segmentation_id"] for r in first]
    np.testing.assert_array_equal(served.loc[ids, "cluster_id"].to_numpy(int),
                                  trained.loc[ids, "cluster_id"].to_numpy(int))

    # --- 4. Too many failures: the run fails, after writing its rows ---------------------
    with pytest.raises(RuntimeError, match=f"2 of {n_obt} rows could not be assigned"):
        online.main(spark, max_failure_fraction=0.001)
    assert spark.table(TABLE).filter("source = 'online'").count() == 2 * n_obt

    # --- 5. Incremental runs: each insert once, through a severity write-back -----------
    checkpoint = str(tmp_path / "checkpoint")
    before = spark.table(TABLE).count()
    online.main(spark, mode="incremental", checkpoint_path=checkpoint,
                max_failure_fraction=0.05)
    assert spark.table(TABLE).count() == before + n_obt          # every row already there
    # The MERGE that writes severity back rewrites rows; a Delta stream fails on such a
    # commit unless it skips it.
    assert upsert_severity(spark, seed_obt._severity_updates_df(spark, first), OBT) > 0
    later = seed_rows(1, seed=9, prefix="C")
    append(spark, later)
    online.main(spark, mode="incremental", checkpoint_path=checkpoint)
    assert spark.table(TABLE).count() == before + n_obt + len(later)   # the inserts only
    streamed = spark.table(TABLE).filter("segmentation_id LIKE 'C-%'").toPandas()
    assert sorted(streamed["segmentation_id"]) == sorted(r["segmentation_id"] for r in later)

    # --- 6. A second version, served once the alias moves --------------------------------
    summary = training.main(spark, run_id="2026-06", target_k=8, pca_components=20,
                            random_state=7, subsample_n=0, mlflow_experiment="regroup-spark")
    assert summary["model_version"] == 2
    registry.set_registered_model_alias(training.MODEL_NAME, "champion", 2)
    assert online.main(spark, max_failure_fraction=0.05)["model_version"] == 2
    versions = (spark.table(TABLE).groupBy("source", "model_version").count().toPandas()
                .set_index(["source", "model_version"])["count"].to_dict())
    n_now = n_obt + len(later)
    assert versions == {("training", 1): len(first), ("online", 1): 3 * n_obt + len(later),
                        ("training", 2): n_now - 2, ("online", 2): n_now}


FORMER_DDL = ("run_id STRING, segmentation_id STRING, expert_group STRING, cluster_id INT,"
              " proposed_group_id INT, confidence DOUBLE, is_outlier BOOLEAN,"
              " nmi_cnn_only DOUBLE, nmi_fusion DOUBLE, ari DOUBLE, fusion_method STRING,"
              " model_uri STRING, created_ts TIMESTAMP")


@pytest.mark.parametrize("column", ["created_ts", "cluster_id"])
def test_the_former_rows_did_not_fit_the_declared_table(spark, column):
    # 02_regroup_train wrote created_ts as an ISO string and the cluster ids as int64; the
    # table, created from its DDL, declares TIMESTAMP and INT. Each mismatch on its own:
    import pandas as pd
    from pyspark.sql.utils import AnalysisException

    name = f"steeldefect.former_regroup_{column}"
    spark.sql(f"CREATE TABLE IF NOT EXISTS {name} ({FORMER_DDL}) USING DELTA")
    row = {"run_id": "r", "segmentation_id": "s", "expert_group": "g", "cluster_id": 1,
           "proposed_group_id": 0, "confidence": 1.0, "is_outlier": False,
           "nmi_cnn_only": 0.5, "nmi_fusion": 0.6, "ari": 0.4, "fusion_method": "f",
           "model_uri": "runs:/x/model", "created_ts": pd.Timestamp("2026-05-01")}
    schema = FORMER_DDL
    if column == "created_ts":
        row["created_ts"] = "2026-05-01T00:00:00"
        schema = schema.replace("created_ts TIMESTAMP", "created_ts STRING")
    else:
        schema = schema.replace("cluster_id INT", "cluster_id BIGINT")
    with pytest.raises(AnalysisException):
        spark.createDataFrame(pd.DataFrame([row]), schema=schema) \
            .write.format("delta").mode("append").saveAsTable(name)


def pd_isna(value) -> bool:
    import pandas as pd
    return bool(pd.isna(value))
