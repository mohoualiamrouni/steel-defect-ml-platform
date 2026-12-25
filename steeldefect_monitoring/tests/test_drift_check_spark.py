"""The drift check on a local Spark session with Delta Lake, through the store the Databricks job
uses: the row and its types, the one-check rule, an older table evolved, and the same check as
on SQLite.

The CI's ``spark`` job runs this module (Spark 3.5 and Delta 3.2, with Java 17). It is skipped
where pyspark, delta-spark or Java is missing, which includes the ``test`` job; with
``STEELDEFECT_REQUIRE_SPARK=1``, as in the ``spark`` job, a missing piece fails the module.
"""
from __future__ import annotations

import importlib
import json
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
if shutil.which("java") is None and not os.environ.get("JAVA_HOME"):
    if REQUIRED:
        raise RuntimeError("STEELDEFECT_REQUIRE_SPARK is set, but Java is missing")
    pytest.skip("Spark needs Java", allow_module_level=True)

from steeldefect_monitoring.tests.drift_line import MODEL, add_defect, write_line  # noqa: E402
from steeldefect_platform import contract  # noqa: E402
from steeldefect_platform.contract import (  # noqa: E402
    DRIFT_COILS_TABLE, DRIFT_ROWS_TABLE, DRIFT_TABLE,
)
from steeldefect_platform.jobs import _load_script  # noqa: E402
from steeldefect_platform.obt_schema import (  # noqa: E402
    COMPANION_DDL, OBT_TABLE, ddl_columns,
)
from steeldefect_platform.storage import SQLiteStore, SparkStore  # noqa: E402

pytestmark = pytest.mark.spark

check = _load_script("steeldefect_monitoring/databricks/01_drift_check.py")


@pytest.fixture(scope="module")
def spark(tmp_path_factory):
    from delta import configure_spark_with_delta_pip
    from pyspark.sql import SparkSession

    builder = (SparkSession.builder.master("local[2]").appName("drift-check")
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


def _fresh(spark):
    """The module's tests share one session and its warehouse: each starts from none of the
    contract's tables."""
    for table in (OBT_TABLE, *COMPANION_DDL):
        spark.sql(f"DROP TABLE IF EXISTS {table}")
    return SparkStore(spark)


def _types(spark, table):
    return [(f.name, f.dataType.simpleString()) for f in spark.table(table).schema.fields]


def _sorted(frame: pd.DataFrame) -> list:
    """A table's rows as plain values, sorted: booleans as bool (0/1 on SQLite)."""
    rows = []
    for record in frame.to_dict("records"):
        rows.append(tuple((k, bool(v) if k in ("complete", "drift") else v)
                          for k, v in sorted(record.items())))
    return sorted(rows)


def test_the_check_on_delta_records_what_it_records_on_sqlite(spark, tmp_path):
    delta = _fresh(spark)
    lite = SQLiteStore(tmp_path / "store")
    for store in (delta, lite):
        coils = write_line(store, {"Q1": 9, "Q2": [5, 7, 6, 8, 6, 6, 9, 4], "Q3": 2}, seed=21,
                           shift={"Q2": 0.8})
        # Incomplete coils, excluded alike: a row declaring the model without a vector (on
        # Delta, cnn_vector IS NULL; on SQLite, no Parquet row), a row in another campaign.
        add_defect(store, coils["Q2"][0], "novector", "Q2", MODEL, None)
        add_defect(store, coils["Q2"][1], "other", "Q3", MODEL, np.zeros(8))
    on_delta = check.main(delta, "Q1", "Q2", "run-1")
    on_lite = check.main(lite, "Q1", "Q2", "run-1")
    assert on_delta["n_current_coils"] == 6
    assert on_delta["before_the_draws"]["current"]["excluded"] == {
        "coils_with_rows_outside_the_campaign": 1, "coils_with_rows_of_another_model_or_none": 0,
        "coils_with_rows_without_a_vector": 1}
    for key in set(on_delta) - {"checked_ts"}:
        assert on_delta[key] == on_lite[key], key
    for table in (DRIFT_TABLE, DRIFT_COILS_TABLE, DRIFT_ROWS_TABLE):
        assert _types(spark, table) == [(n, k.lower()) for n, k in ddl_columns(table)]
        found = {name: s.query(f"SELECT * FROM {table}") for name, s in (("delta", delta),
                                                                           ("lite", lite))}
        if table == DRIFT_TABLE:
            found = {k: v.drop(columns=["checked_ts"]) for k, v in found.items()}
        assert _sorted(found["delta"]) == _sorted(found["lite"]), table
    details = json.loads(on_delta["job_json"])
    assert details["context"]["reference"]["first_event_utc"] == "2026-03-02T06:00:00"
    assert contract.violations(delta) == []


def test_the_one_check_rule_holds_on_delta(spark):
    store = _fresh(spark)
    write_line(store, {"Q1": 8, "Q2": 9}, seed=22)
    check.main(store, "Q1", "Q2", "run-1")
    with pytest.raises(check.Refused, match="already checked by run run-1"):
        check.main(store, "Q2", "Q1", "run-2")
    assert len(store.query(f"SELECT * FROM {DRIFT_TABLE}")) == 1


def test_an_older_drift_checks_table_on_delta_gets_the_new_columns(spark):
    store = _fresh(spark)
    write_line(store, {"Q1": 8, "Q2": 9}, seed=23)
    old = ddl_columns(DRIFT_TABLE)[:13]
    spark.sql(f"CREATE TABLE {DRIFT_TABLE} ({', '.join(f'{n} {k}' for n, k in old)})"
              f" USING DELTA")
    out = check.main(store, "Q1", "Q2", "run-1")
    assert _types(spark, DRIFT_TABLE) == [(n, k.lower()) for n, k in ddl_columns(DRIFT_TABLE)]
    [row] = store.query(f"SELECT permutations, n_current_coils FROM {DRIFT_TABLE}"
                        ).to_dict("records")
    assert (row["permutations"], row["n_current_coils"]) == (1999, out["n_current_coils"])
    assert np.isfinite(out["p_value"])
