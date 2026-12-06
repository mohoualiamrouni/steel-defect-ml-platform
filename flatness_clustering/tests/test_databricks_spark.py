"""The three flatness jobs on a local Spark session with Delta Lake.

The CI's ``spark`` job runs this module (Spark 3.5 and Delta 3.2, as on the bundle's 15.4
runtime, with Java 17). It is skipped where pyspark, delta-spark or Java is missing, which
includes the ``test`` job; with ``STEELDEFECT_REQUIRE_SPARK=1``, as in the ``spark`` job, a
missing piece fails the module instead, so that the job cannot pass without running it.
"""
from __future__ import annotations

import importlib
import os
import shutil

import numpy as np
import pandas as pd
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

from flatness_clustering import serving  # noqa: E402
from flatness_clustering.data.generate_flatness_data import GENERATORS  # noqa: E402
from flatness_clustering.features.statistical_features import (  # noqa: E402
    extract_statistical_features, feature_names,
)

pytestmark = pytest.mark.spark

extraction = importlib.import_module("flatness_clustering.databricks.01_feature_extraction")
training = importlib.import_module("flatness_clustering.databricks.02_clustering_training")
assignment = importlib.import_module("flatness_clustering.databricks.03_online_assignment")

RAW_DDL = ("coil_id STRING, grade STRING, customer STRING, timestamp TIMESTAMP, "
           "profile_blob BINARY, profile_width INT, profile_length INT")
CLASSES = ("center_wave", "edge_wave", "flat")
INCOMING = "steeldefect_flatness.incoming_profiles"


@pytest.fixture(scope="module")
def spark(tmp_path_factory):
    from delta import configure_spark_with_delta_pip
    from pyspark.sql import SparkSession

    builder = (SparkSession.builder.master("local[2]").appName("flatness-jobs")
               .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
               .config("spark.sql.catalog.spark_catalog",
                       "org.apache.spark.sql.delta.catalog.DeltaCatalog")
               .config("spark.sql.warehouse.dir", str(tmp_path_factory.mktemp("warehouse")))
               .config("spark.sql.shuffle.partitions", "2")
               .config("spark.sql.session.timeZone", "UTC")
               # Databricks converts pandas frames with Arrow; open-source Spark does not
               # by default. test_training_rows_convert_with_and_without_arrow covers both.
               .config("spark.sql.execution.arrow.pyspark.enabled", "true")
               .config("spark.ui.enabled", "false"))
    session = configure_spark_with_delta_pip(builder).getOrCreate()
    session.sql("CREATE DATABASE IF NOT EXISTS steeldefect_flatness")
    yield session
    session.stop()


@pytest.fixture(scope="module")
def registry(tmp_path_factory):
    root = tmp_path_factory.mktemp("mlflow")
    original = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(f"sqlite:///{(root / 'mlflow.db').as_posix()}")
    mlflow.create_experiment("flatness-spark", artifact_location=(root / "artifacts").as_uri())
    yield mlflow.tracking.MlflowClient()
    mlflow.set_tracking_uri(original)


def raw_rows(n_per_class: int, seed: int, prefix: str, corrupt=()) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for name in CLASSES:
        for _ in range(n_per_class):
            profile = GENERATORS[name](rng, width=150, length=2000)
            rows.append({"coil_id": f"{prefix}{len(rows):03d}", "grade": "DC04",
                         "customer": "OEM_A",
                         "timestamp": pd.Timestamp("2026-06-01 06:00")
                         + pd.Timedelta(minutes=30 * len(rows)),
                         "profile_blob": serving.encode_profile(profile),
                         "profile_width": 150, "profile_length": 2000})
    for i in corrupt:                       # one float32 short of the declared size
        rows[i]["profile_blob"] = rows[i]["profile_blob"][:-4]
    return pd.DataFrame(rows)


def write_raw(spark, pdf: pd.DataFrame, table: str, mode: str = "overwrite") -> None:
    spark.createDataFrame(pdf, schema=RAW_DDL).write.format("delta").mode(mode).saveAsTable(table)


def spark_types(spark, table: str):
    return [(f.name, f.dataType.simpleString()) for f in spark.table(table).schema.fields]


def declared(columns):
    return [(name, kind.lower()) for name, kind in columns]


def test_the_three_jobs_end_to_end(spark, registry, tmp_path, monkeypatch):
    # --- 1. Features: 18 coils, one of whose blobs is a value short ---------------------
    raw = raw_rows(6, seed=0, prefix="T", corrupt=[4])
    write_raw(spark, raw, extraction.RAW_TABLE)
    summary = extraction.main(spark, max_failure_fraction=0.1)
    assert (summary["n_coils"], summary["n_failed"]) == (18, 1)
    assert spark_types(spark, extraction.FEATURE_TABLE) == declared(serving.feature_columns())
    features = spark.table(extraction.FEATURE_TABLE).toPandas().set_index("coil_id")
    names = feature_names()
    assert features.loc["T004", "extraction_error"].startswith("ValueError: profile_blob")
    assert features.loc["T004", names].isna().all()
    local = extract_statistical_features(serving.decode_profile(
        raw.loc[0, "profile_blob"], 150, 2000))
    np.testing.assert_array_equal(features.loc["T000", names].to_numpy(np.float32), local)

    # --- 2. Training: version 1, its 17 training rows, and no alias ---------------------
    summary = training.main(spark, n_clusters="3", mlflow_experiment="flatness-spark")
    assert (summary["model_version"], summary["n_coils"], summary["n_excluded"]) == (1, 17, 1)
    table = training.ASSIGNMENT_TABLE
    assert spark_types(spark, table) == declared(serving.ASSIGNMENT_COLUMNS)
    rows = spark.table(table).toPandas()
    assert len(rows) == 17 and set(rows["source"]) == {"training"}
    assert set(rows["model_version"]) == {1} and rows["error"].isna().all()

    # --- 3. Nothing is served before someone sets the alias ------------------------------
    incoming = raw_rows(2, seed=1, prefix="N", corrupt=[0])
    write_raw(spark, incoming, INCOMING)
    with pytest.raises(RuntimeError, match="@champion of steeldefect_flatness_clusterer is not set"):
        assignment.main(spark)
    registry.set_registered_model_alias(training.MODEL_NAME, "champion", 1)

    # --- 4. Batch assignment, appended to the table training wrote ----------------------
    loads = []
    load_model = mlflow.sklearn.load_model
    monkeypatch.setattr(mlflow.sklearn, "load_model",
                        lambda uri: loads.append(uri) or load_model(uri))
    summary = assignment.main(spark, max_failure_fraction=0.2)
    assert loads == [f"models:/{training.MODEL_NAME}/1"]          # once, on the driver
    assert (summary["model_version"], summary["n_coils"], summary["n_failed"]) == (1, 6, 1)
    assert spark_types(spark, table) == declared(serving.ASSIGNMENT_COLUMNS)
    online = spark.table(table).filter("source = 'online'").toPandas().set_index("coil_id")
    assert len(online) == 6
    assert online.loc["N000", "error"].startswith("ValueError: profile_blob")
    assert pd.isna(online.loc["N000", "cluster_id"])
    model = load_model(f"models:/{training.MODEL_NAME}/1")
    good = incoming.iloc[1:]
    expected = model.assign_batch(np.stack([
        extract_statistical_features(serving.decode_profile(b, 150, 2000))
        for b in good["profile_blob"]]))
    np.testing.assert_array_equal(
        online.loc[good["coil_id"], "cluster_id"].to_numpy(int), expected["cluster_id"])
    np.testing.assert_array_equal(online.loc[good["coil_id"], "confidence"].to_numpy(),
                                  expected["confidence"])

    # --- 5. Too many failures: the run fails, after writing its rows ---------------------
    with pytest.raises(RuntimeError, match="1 of 6 coils could not be assigned"):
        assignment.main(spark)
    assert spark.table(table).filter("source = 'online'").count() == 12

    # --- 6. Incremental runs process each arrival once ----------------------------------
    stream_table = "steeldefect_flatness.incoming_stream"
    checkpoint = str(tmp_path / "checkpoint")
    write_raw(spark, raw_rows(1, seed=2, prefix="S"), stream_table)
    before = spark.table(table).count()
    assignment.main(spark, incoming_table=stream_table, mode="incremental",
                    checkpoint_path=checkpoint)
    assert spark.table(table).count() == before + 3
    write_raw(spark, raw_rows(1, seed=3, prefix="U").iloc[:2], stream_table, mode="append")
    assignment.main(spark, incoming_table=stream_table, mode="incremental",
                    checkpoint_path=checkpoint)
    assert spark.table(table).count() == before + 5                # the 2 new rows only
    streamed = spark.table(table).filter("coil_id LIKE 'S%' OR coil_id LIKE 'U%'").toPandas()
    assert sorted(streamed["coil_id"]) == ["S000", "S001", "S002", "U000", "U001"]

    # --- 7. A second version, served once the alias moves --------------------------------
    summary = training.main(spark, n_clusters=3, random_state=7,
                            mlflow_experiment="flatness-spark")
    assert summary["model_version"] == 2
    registry.set_registered_model_alias(training.MODEL_NAME, "champion", 2)
    write_raw(spark, raw_rows(1, seed=4, prefix="V"), INCOMING)
    assert assignment.main(spark)["model_version"] == 2
    versions = (spark.table(table).groupBy("source", "model_version").count().toPandas()
                .set_index(["source", "model_version"])["count"].to_dict())
    assert versions == {("training", 1): 17, ("online", 1): 12 + 5, ("training", 2): 17,
                        ("online", 2): 3}


def test_too_many_failed_extractions_fail_the_job(spark):
    raw = raw_rows(1, seed=5, prefix="F", corrupt=[0, 1])
    write_raw(spark, raw, "steeldefect_flatness.raw_failing")
    with pytest.raises(RuntimeError, match="2 of 3 coils failed to extract"):
        extraction.main(spark, input_table="steeldefect_flatness.raw_failing",
                        output_table="steeldefect_flatness.features_failing")
    # The rows stay, for inspection.
    assert spark.table("steeldefect_flatness.features_failing").count() == 3


@pytest.mark.parametrize("arrow", ["true", "false"])
def test_training_rows_convert_with_and_without_arrow(spark, arrow):
    from flatness_clustering.clustering.coil_clusterer import CoilClusterer

    rng = np.random.default_rng(0)
    X = np.concatenate([rng.normal(c, 1.0, size=(10, 6)) for c in (-5.0, 5.0)])
    clusterer = CoilClusterer(n_clusters=2, random_state=0).fit(X)
    meta = pd.DataFrame({"coil_id": [f"c{i}" for i in range(20)], "grade": "g",
                         "customer": "k", "timestamp": pd.Timestamp("2026-06-01")})
    when = pd.Timestamp("2026-12-06 10:00:00.123456", tz="UTC")
    rows = serving.assign_features(meta, X, clusterer, "m", 4, when)
    spark.conf.set("spark.sql.execution.arrow.pyspark.enabled", arrow)
    try:
        back = spark.createDataFrame(rows, schema=serving.ddl(serving.ASSIGNMENT_COLUMNS))
        got = back.toPandas()
    finally:
        spark.conf.set("spark.sql.execution.arrow.pyspark.enabled", "true")
    assert [(f.name, f.dataType.simpleString()) for f in back.schema.fields] == declared(
        serving.ASSIGNMENT_COLUMNS)
    np.testing.assert_array_equal(got["cluster_id"].to_numpy(int),
                                  rows["cluster_id"].to_numpy(int))
    np.testing.assert_array_equal(got["confidence"].to_numpy(), rows["confidence"].to_numpy())
    assert (pd.to_datetime(got["assigned_at"]).dt.tz_localize(None)
            == when.tz_localize(None)).all()


def test_delta_refuses_an_append_with_another_schema(spark):
    # The two scripts used to write the assignment table with different columns and types;
    # Delta's schema enforcement refuses such an append, as on Databricks.
    from pyspark.sql.utils import AnalysisException

    name = "steeldefect_flatness.schema_check"
    spark.createDataFrame(pd.DataFrame({"coil_id": ["a"], "cluster_id": [1]}),
                          schema="coil_id STRING, cluster_id INT") \
        .write.format("delta").mode("overwrite").saveAsTable(name)
    other = spark.createDataFrame(pd.DataFrame({"coil_id": ["b"], "cluster_id": ["1"],
                                                "confidence": [0.5]}),
                                  schema="coil_id STRING, cluster_id STRING, confidence DOUBLE")
    with pytest.raises(AnalysisException):
        other.write.format("delta").mode("append").saveAsTable(name)
