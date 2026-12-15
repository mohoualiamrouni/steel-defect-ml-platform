"""The active-learning pool-build job on a local Spark session with Delta Lake.

The CI's ``spark`` job runs this module (Spark 3.5 and Delta 3.2, as on the bundle's 15.4
runtime, with Java 17). It is skipped where pyspark, delta-spark or Java is missing, which
includes the ``test`` job; with ``STEELDEFECT_REQUIRE_SPARK=1``, as in the ``spark`` job, a
missing piece fails the module instead.

The OBT and ``steeldefect.al_candidates`` are created from their DDL, as the seed creates
them, and the OBT is filled with ``seed_obt``'s rows. The job used to stop on a TypeError
before its write, and its write carried the date as text and its integers as BIGINT.
"""
from __future__ import annotations

import datetime as dt
import importlib
import os
import shutil

import pytest

REQUIRED = os.environ.get("STEELDEFECT_REQUIRE_SPARK") == "1"


def _needed(module: str):
    return importlib.import_module(module) if REQUIRED else pytest.importorskip(module)


_needed("pyspark")
_needed("delta")
if shutil.which("java") is None and not os.environ.get("JAVA_HOME"):
    if REQUIRED:
        raise RuntimeError("STEELDEFECT_REQUIRE_SPARK is set, but Java is missing")
    pytest.skip("Spark needs Java", allow_module_level=True)

from steeldefect_platform import obt_schema, seed_obt  # noqa: E402

pytestmark = pytest.mark.spark

job = importlib.import_module("steeldefect_active_learning.databricks.01_al_pool_build")
OBT = obt_schema.OBT_TABLE
TABLE = job.CANDIDATES_TABLE


@pytest.fixture(scope="module")
def spark(tmp_path_factory):
    from delta import configure_spark_with_delta_pip
    from pyspark.sql import SparkSession

    builder = (SparkSession.builder.master("local[2]").appName("al-pool-build")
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


def _types(spark, table):
    return [(f.name, f.dataType.simpleString()) for f in spark.table(table).schema.fields]


def test_an_append_with_inferred_types_is_refused_by_the_table(spark):
    # What the job used to write: the date as text, Python integers. The columns are in
    # the table's order, so the types are the only difference.
    row = {"segmentation_id": "s", "image_id": "i", "al_cycle": 0, "strategy": "typiclust",
           "score_uncertainty": 0.5, "score_diversity": 0.0, "score_anomaly": 0.0,
           "score_total": 0.5, "rank": 0, "selected": True, "model_uri": "m",
           "created_ts": dt.datetime.now(dt.timezone.utc).isoformat()}
    names = [name for name, _ in obt_schema.ddl_columns(TABLE)]
    inferred = spark.createDataFrame([tuple(row[name] for name in names)], names)
    kinds = {f.name: f.dataType.simpleString() for f in inferred.schema.fields}
    assert (kinds["al_cycle"], kinds["rank"], kinds["created_ts"]) == ("bigint", "bigint",
                                                                       "string")
    with pytest.raises(Exception, match="(?i)type|schema|merge|cast"):
        inferred.write.format("delta").mode("append").saveAsTable(TABLE)
    assert spark.table(TABLE).count() == 0


def test_the_job_writes_one_cycle_of_candidates_with_the_table_types(spark):
    rows = seed_obt._generate_rows(6, 3)
    pool = [r for r in rows if r["defect_kind"] == "local" and not r["is_labeled"]]
    no_confidence = {r["segmentation_id"] for r in pool[:3]}
    for r in pool[:3]:
        r["steeldefect_class_conf"] = None
    seed_obt._to_obt_df(spark, rows).write.format("delta").mode("append").saveAsTable(OBT)

    assert job.unscored_count(spark, "2020-01-01") == 3
    expected = job.resolve_strategy("auto", 10, job.labeled_counts(spark))
    assert job.main(spark, cycle_start="2020-01-01", budget=10, al_cycle=4) == 10

    assert _types(spark, TABLE) == [(n, k.lower()) for n, k in obt_schema.ddl_columns(TABLE)]
    out = spark.table(TABLE).where("al_cycle = 4").toPandas()
    assert len(out) == 10 and out["segmentation_id"].is_unique
    assert set(out["strategy"]) == {expected} and sorted(out["rank"]) == list(range(10))
    assert not set(out["segmentation_id"]) & no_confidence
    assert set(out["segmentation_id"]) <= {r["segmentation_id"] for r in pool}
    assert out[["score_diversity", "score_anomaly", "score_total"]].isna().all().all()
    assert out["score_uncertainty"].between(0, 1).all()
    assert set(out["model_uri"]) == {"models:/steeldefect_segmenter@champion"}
    created = out["created_ts"].iloc[0]
    assert abs(created.timestamp() - dt.datetime.now(dt.timezone.utc).timestamp()) < 600
