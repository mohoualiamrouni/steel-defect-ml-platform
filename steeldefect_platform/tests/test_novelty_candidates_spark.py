"""The novelty-candidate write of P4's 03_openset_score on a local Spark session with
Delta Lake: the rows of a companion table, under its DDL.

The CI's ``spark`` job runs this module (Spark 3.5 and Delta 3.2, as on the bundle's 15.4
runtime, with Java 17). It is skipped where pyspark, delta-spark or Java is missing, which
includes the ``test`` job; with ``STEELDEFECT_REQUIRE_SPARK=1``, as in the ``spark`` job, a
missing piece fails the module instead. That job installs no torch, which the scoring
needs: the rows are made by ``candidate_frame``, as the task makes them, and the module
sits with the platform's tests, since the P4 tests' conftest imports torch.
"""
from __future__ import annotations

import datetime as dt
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
if shutil.which("java") is None and not os.environ.get("JAVA_HOME"):
    if REQUIRED:
        raise RuntimeError("STEELDEFECT_REQUIRE_SPARK is set, but Java is missing")
    pytest.skip("Spark needs Java", allow_module_level=True)

import pandas as pd  # noqa: E402

from steeldefect_platform.jobs import _load_script  # noqa: E402
from steeldefect_platform.obt_schema import COMPANION_DDL, ddl_columns  # noqa: E402

pytestmark = pytest.mark.spark

openset = _load_script("steeldefect_ssl/databricks/03_openset_score.py")
TABLE = openset.NOVELTY_TABLE


@pytest.fixture(scope="module")
def spark(tmp_path_factory):
    from delta import configure_spark_with_delta_pip
    from pyspark.sql import SparkSession

    builder = (SparkSession.builder.master("local[2]").appName("novelty-write")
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
    yield session
    session.stop()


def test_the_candidates_land_with_the_types_and_partitioning_of_the_ddl(spark):
    when = pd.Timestamp("2026-12-07 10:00:00.123456", tz="UTC")
    frame = openset.candidate_frame(["a.png", "b.png", "c.png"], np.array([0.1, 0.7, 0.9]),
                                    np.array([False, True, True]), "enc.pt", "mahalanobis",
                                    "ssl-1", "synthetic-cal-v1", when)
    openset.write_candidates(spark, frame)
    openset.write_candidates(spark, frame.assign(run_id="ssl-2"))

    types = [(f.name, f.dataType.simpleString()) for f in spark.table(TABLE).schema.fields]
    assert types == [(name, kind.lower()) for name, kind in ddl_columns(TABLE)]
    detail = spark.sql(f"DESCRIBE DETAIL {TABLE}").collect()[0]
    assert list(detail["partitionColumns"]) == ["run_id"]
    rows = spark.table(TABLE).where("run_id = 'ssl-1'").orderBy("segmentation_id").toPandas()
    assert rows["segmentation_id"].tolist() == ["a.png", "b.png", "c.png"]
    assert rows["is_novel_flag"].tolist() == [False, True, True]
    assert (rows["proposed_family_id"] == -1).all()
    stored = pd.to_datetime(rows["created_ts"])
    stored = stored.dt.tz_localize("UTC") if stored.dt.tz is None else stored.dt.tz_convert("UTC")
    assert (stored == when).all()
    assert spark.table(TABLE).count() == 6


def test_the_former_write_was_refused_by_the_declared_table(spark):
    # The task let Spark infer the types: proposed_family_id became a bigint, which the
    # INT column refuses, and the refusal was printed as "Delta write skipped".
    from pyspark.sql.utils import AnalysisException

    spark.sql(COMPANION_DDL[TABLE])
    cols = ["segmentation_id", "image_id", "encoder_uri", "scorer", "novelty_score",
            "is_novel_flag", "proposed_family_id", "run_id", "source_version", "created_ts"]
    row = ("a.png", "a.png", "enc.pt", "mahalanobis", 0.5, True, -1, "ssl-0",
           "synthetic-cal-v1", dt.datetime(2026, 12, 7, 10, 0))
    with pytest.raises(AnalysisException):
        spark.createDataFrame([row], cols).write.format("delta").mode("append") \
            .saveAsTable(TABLE)
