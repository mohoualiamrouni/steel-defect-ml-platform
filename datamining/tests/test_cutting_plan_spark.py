"""The cutting-plan job on a local Spark session with Delta Lake.

The CI's ``spark`` job runs this module (Spark 3.5 and Delta 3.2, as on the bundle's 15.4
runtime, with Java 17). It is skipped where pyspark, delta-spark or Java is missing, which
includes the ``test`` job; with ``STEELDEFECT_REQUIRE_SPARK=1``, as in the ``spark`` job, a
missing piece fails the module instead.

The OBT and the two plan tables are created from their DDL, the OBT is filled with
``seed_obt``'s rows and their severity written back with ``ingestion.upsert_severity``, the
MERGE of the production path. The job's write used to carry the date as text and its
integers as BIGINT, and a second run appended the same plans again.
"""
from __future__ import annotations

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
from steeldefect_platform.ingestion import upsert_severity  # noqa: E402

pytestmark = pytest.mark.spark

job = importlib.import_module("datamining.databricks.02_cutting_plan")
OBT = obt_schema.OBT_TABLE


@pytest.fixture(scope="module")
def spark(tmp_path_factory):
    from delta import configure_spark_with_delta_pip
    from pyspark.sql import SparkSession

    builder = (SparkSession.builder.master("local[2]").appName("cutting-plan")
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


def test_a_severity_comes_with_its_model_and_leaves_nothing_of_the_one_before(spark):
    """A row does not keep the interval, or the model's name, of the severity that it had; an OBT
    from before the model's name is written without it."""
    kinds = "segmentation_id STRING, severity FLOAT, severity_lo FLOAT, severity_hi FLOAT"
    whole = spark.createDataFrame([("a", 0.5, 0.25, 0.75)], kinds)
    alone = spark.createDataFrame([("a", 0.5)], "segmentation_id STRING, severity FLOAT")
    for table, more, name in (("steeldefect.obt_now", ", severity_model_version STRING",
                               ", 'models:/severity/3'"), ("steeldefect.obt_before", "", "")):
        for frame, model, now in (
                (whole, "models:/severity/4", (0.5, 0.25, 0.75, "models:/severity/4")),
                (alone, "models:/severity/4", (0.5, None, None, "models:/severity/4")),
                (alone, None, (0.5, None, None, None))):
            spark.sql(f"DROP TABLE IF EXISTS {table}")
            spark.sql(f"CREATE TABLE {table} ({kinds}{more}) USING DELTA")
            spark.sql(f"INSERT INTO {table} VALUES ('a', 0.125, 0.0, 0.25{name}),"
                      f" ('b', 1.0, 0.875, 1.0{name})")
            assert upsert_severity(spark, frame, table, model) == 1
            rows = {row[0]: tuple(row)[1:] for row in spark.table(table).collect()}
            had = (1.0, 0.875, 1.0, "models:/severity/3")
            width = 4 if more else 3
            assert rows == {"a": now[:width], "b": had[:width]}


def test_the_job_plans_the_scored_coils_once_with_the_table_types(spark):
    rows = seed_obt._generate_rows(4, 5)
    seed_obt._to_obt_df(spark, rows).write.format("delta").mode("append").saveAsTable(OBT)
    upsert_severity(spark, seed_obt._severity_updates_df(spark, rows), OBT, "models:/severity/4")
    local = [r for r in rows if r["defect_kind"] == "local"]
    unscored = local[0]["coil_id"]
    spark.sql(f"UPDATE {OBT} SET severity = NULL "
              f"WHERE segmentation_id = '{local[0]['segmentation_id']}'")
    coils = sorted({r["coil_id"] for r in local} - {unscored})

    assert job.main(spark, since="2020-01-01") == len(coils)
    for table in (job.PLANS_TABLE, job.PIECES_TABLE):
        assert _types(spark, table) == [(n, k.lower()) for n, k in obt_schema.ddl_columns(table)]
    plans = spark.table(job.PLANS_TABLE).toPandas()
    pieces = spark.table(job.PIECES_TABLE).toPandas()
    assert sorted(plans["coil_id"]) == coils and plans["plan_id"].is_unique
    assert unscored not in set(pieces["coil_id"])
    assert (plans.set_index("plan_id")["n_pieces"]
            == pieces.groupby("plan_id").size().reindex(plans["plan_id"])).all()
    assert plans[["n_uncertain_pieces", "cqr_coverage"]].isna().all().all()
    assert pieces[["sev_lo", "sev_hi", "grade_uncertain"]].isna().all().all()
    assert pieces["max_severity"].between(0, 1).all()
    assert set(plans["severity_model_version"]) == {"models:/severity/4"} == set(plans["model_uri"])

    # A second run replaces the plans it computes again, rather than adding them twice.
    assert job.main(spark, since="2020-01-01") == len(coils)
    assert spark.table(job.PLANS_TABLE).count() == len(plans)
    assert spark.table(job.PIECES_TABLE).count() == len(pieces)

    # A coil that is now left out loses its plan, which ignored one of its defects; the others
    # keep theirs, and a run that plans no coil still withdraws the plans.
    misplaced = next(r for r in local if r["coil_id"] == coils[0])["segmentation_id"]
    spark.sql(f"UPDATE {OBT} SET pos_x_m = coil_length_m + 1 "
              f"WHERE segmentation_id = '{misplaced}'")
    assert job.main(spark, since="2020-01-01") == len(coils) - 1
    for table in (job.PLANS_TABLE, job.PIECES_TABLE):
        assert sorted(spark.table(table).toPandas()["coil_id"].unique()) == coils[1:]
    spark.sql(f"UPDATE {OBT} SET severity = NULL WHERE defect_kind = 'local'")
    assert job.main(spark, since="2020-01-01") == 0
    assert spark.table(job.PLANS_TABLE).count() == spark.table(job.PIECES_TABLE).count() == 0
