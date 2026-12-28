"""The Spark store on a local Spark session with Delta Lake, and the data contract's run on it.

The CI's ``spark`` job runs this module (Spark 3.5 and Delta 3.2, as on the bundle's 15.4
runtime, with Java 17). It is skipped where pyspark, delta-spark or Java is missing, which
includes the ``test`` job; with ``STEELDEFECT_REQUIRE_SPARK=1``, as in the ``spark`` job, a
missing piece fails the module instead.

The same fixture and the same decision job run on SQLite in the ``test`` job
(``test_contract.py``, ``test_ab_decision_local.py``): here they run on Delta, through the
store the Databricks jobs use.
"""
from __future__ import annotations

import datetime as dt
import importlib
import importlib.util
import os
import shutil
import sys
from pathlib import Path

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

from steeldefect_platform import contract  # noqa: E402
from steeldefect_platform.fixture import FIXTURE_BACKBONE, build_fixture  # noqa: E402
from steeldefect_platform.obt_schema import (  # noqa: E402
    COMPANION_DDL, OBT_TABLE, obt_struct_type, table_columns,
)
from steeldefect_platform.storage import SparkStore  # noqa: E402

pytestmark = pytest.mark.spark

JOB = Path(__file__).resolve().parents[2] / "steeldefect_active_learning" / "databricks" / \
    "02_ab_decision.py"
COILS = "steeldefect.coils"


@pytest.fixture(scope="module")
def spark(tmp_path_factory):
    from delta import configure_spark_with_delta_pip
    from pyspark.sql import SparkSession

    builder = (SparkSession.builder.master("local[2]").appName("storage")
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


def test_the_obt_struct_type_and_its_ddl_name_the_same_columns():
    # date_key is the one difference of type: text in the StructType, DATE in the DDL (the
    # store casts it, as seed_obt does).
    struct = [(f.name, f.dataType.simpleString()) for f in obt_struct_type().fields]
    ddl = [(n, k.lower()) for n, k in table_columns(OBT_TABLE)]
    assert [n for n, _ in struct] == [n for n, _ in ddl]
    assert [(s, d) for s, d in zip(struct, ddl) if s[1] != d[1]] == [
        (("date_key", "string"), ("date_key", "date"))]


def _drop_contract_tables(spark):
    """The module's tests share one session and its warehouse: each starts from none of
    the contract's tables."""
    for table in (OBT_TABLE, *COMPANION_DDL):
        spark.sql(f"DROP TABLE IF EXISTS {table}")


def test_the_spark_store_creates_appends_merges_and_queries(spark):
    _drop_contract_tables(spark)
    store = SparkStore(spark)
    store.create_table(COILS)
    assert store.has_table(COILS) and store.columns(COILS) == [n for n, _ in table_columns(COILS)]
    now = dt.datetime(2026, 12, 16, 9, 30, tzinfo=dt.timezone.utc)
    store.append(COILS, [{"coil_id": "c1", "length_m": 1.0, "created_ts": now},
                         {"coil_id": "c2", "length_m": 2.0}])
    store.merge(COILS, [{"coil_id": "c2", "length_m": 20.0}, {"coil_id": "c3", "length_m": 3.0}],
                keys=["coil_id"])
    rows = store.query(f"SELECT coil_id, length_m FROM {COILS} WHERE length_m >= :least"
                       f" ORDER BY coil_id", {"least": 2.0})
    assert rows.values.tolist() == [["c2", 20.0], ["c3", 3.0]]
    store.temp_view("chosen", [("c1",), ("c3",)], "coil_id STRING")
    joined = store.query(f"SELECT c.coil_id FROM {COILS} c JOIN chosen s ON s.coil_id = c.coil_id"
                         f" ORDER BY c.coil_id")
    assert joined["coil_id"].tolist() == ["c1", "c3"]
    store.add_columns(COILS, [("note", "STRING")])
    assert store.columns(COILS)[-1] == "note"


def test_a_whole_is_replaced_in_one_commit_and_an_older_table_loses_no_column(spark):
    _drop_contract_tables(spark)
    store, table, keys = SparkStore(spark), "steeldefect.cutting_plan_pieces", ["plan_id",
                                                                               "piece_idx"]
    store.create_table(table)

    def pieces(plan, *grades):
        return [{"plan_id": plan, "piece_idx": k, "grade": g} for k, g in enumerate(grades)]

    def held():
        return store.query(f"SELECT plan_id, piece_idx, grade FROM {table}"
                           f" ORDER BY plan_id, piece_idx").values.tolist()

    store.append(table, pieces("p1", "A", "B", "C") + pieces("p2", "A", "B") + pieces("p3", "A"))
    commits = spark.sql(f"DESCRIBE HISTORY {table}").count()
    store.replace(table, "plan_id", ["p1", "p2", "p4"], pieces("p1", "B") + pieces("p4", "C"), keys)
    assert held() == [["p1", 0, "B"], ["p3", 0, "A"], ["p4", 0, "C"]]
    assert spark.sql(f"DESCRIBE HISTORY {table}").count() == commits + 1
    # a key that the table held twice is held once, as on SQLite
    store.append(table, pieces("p1", "C"))
    store.replace(table, "plan_id", ["p1"], pieces("p1", "B", "A"), keys)
    assert held() == [["p1", 0, "B"], ["p1", 1, "A"], ["p3", 0, "A"], ["p4", 0, "C"]]
    store.replace(table, "plan_id", ["p1", "p3"], [], keys)
    assert held() == [["p4", 0, "C"]]
    # A table that has kept a column that its DDL gave up: it is written all the same, and what the
    # column held of a row that is written again goes.
    store.add_columns(table, [("mean_severity", "DOUBLE")])
    spark.sql(f"UPDATE {table} SET mean_severity = 0.5")
    store.append(table, pieces("p5", "A"))
    store.replace(table, "plan_id", ["p5"], pieces("p5", "B"), keys)
    store.merge(table, [*pieces("p4", "A"), *pieces("p6", "C")], keys)
    assert held() == [["p4", 0, "A"], ["p5", 0, "B"], ["p6", 0, "C"]]
    assert store.query(f"SELECT COUNT(mean_severity) AS n FROM {table}")["n"].iloc[0] == 0
    store.merge(table, [{"plan_id": "p6", "piece_idx": 0, "area_m2": 7}], keys)
    assert store.query(f"SELECT area_m2 FROM {table} WHERE plan_id = 'p6'").iloc[0, 0] == 7.0
    # A table written before its DDL had a column: a merge would drop the column's values.
    spark.sql(f"DROP TABLE {COILS}") if store.has_table(COILS) else None
    spark.sql(f"CREATE TABLE {COILS} (coil_id STRING, length_m DOUBLE) USING DELTA")
    row = {"coil_id": "c1", "length_m": 1.0, "source_version": "ci-fixture"}
    with pytest.raises(ValueError, match="add_columns"):
        store.merge(COILS, [row], keys=["coil_id"])
    store.append(COILS, [{**row, "source_version": None}])
    contract.ensure_table(store, COILS)
    store.merge(COILS, [row], keys=["coil_id"])
    assert store.query(f"SELECT coil_id, source_version FROM {COILS}").values.tolist() == [
        ["c1", "ci-fixture"]]


def test_an_update_sets_its_columns_and_keeps_the_vector_on_delta(spark):
    # On Delta a vector is a column of its OBT row: a merge of the row would empty it.
    _drop_contract_tables(spark)
    store = SparkStore(spark)
    store.create_table(OBT_TABLE)
    now = dt.datetime(2026, 12, 16, 9, 30, tzinfo=dt.timezone.utc)
    store.append(OBT_TABLE, [{"segmentation_id": "s1", "coil_id": "c1", "line_id": "L1",
                              "image_id": "i1", "event_ts": now, "date_key": now.date(),
                              "defect_kind": "local", "source_version": "ci-fixture"}])
    store.write_embeddings("m", ["s1"], np.array([[0.6, 0.8]], np.float32))
    store.update(OBT_TABLE, [{"segmentation_id": "s1", "defect_type": "scratches",
                              "steeldefect_class_conf": np.float64(0.9), "al_cycle": np.int64(2),
                              "is_labeled": np.bool_(True)}], keys=["segmentation_id"])
    got = store.query(f"SELECT defect_type, al_cycle, is_labeled, coil_id, cnn_dim, cnn_model_uri"
                      f" FROM {OBT_TABLE}").iloc[0]
    assert (got["defect_type"], int(got["al_cycle"]), bool(got["is_labeled"])) == (
        "scratches", 2, True)
    assert (got["coil_id"], int(got["cnn_dim"]), got["cnn_model_uri"]) == ("c1", 2, "m")
    ids, vectors, _ = store.read_embeddings("m")
    assert ids == ["s1"] and np.allclose(vectors, [[0.6, 0.8]])
    with pytest.raises(KeyError, match="no row"):
        store.update(OBT_TABLE, [{"segmentation_id": "s9", "defect_type": "x"}],
                     keys=["segmentation_id"])
    # A vector whose row names no model or dimension: no read selects it, the contract sees it.
    assert contract.provenance_violations(store) == []
    spark.sql(f"UPDATE {OBT_TABLE} SET cnn_model_uri = NULL, cnn_dim = NULL")
    assert contract.provenance_violations(store) == [
        "provenance: 1 defect(s) hold a vector without its model or dimension"]


def test_the_fixture_and_the_decision_job_keep_the_contract_on_delta(spark, monkeypatch):
    import steeldefect_platform.mlflow_registry as registry

    def refuse(*args, **kwargs):
        raise AssertionError("a run without promote reached the model registry")
    for name in ("alias_version", "promote", "promote_if_champion", "use_registry"):
        monkeypatch.setattr(registry, name, refuse)

    _drop_contract_tables(spark)      # the coils of the previous test have no provenance
    store = SparkStore(spark)
    fixture = build_fixture(store, seed=0)
    assert contract.violations(store) == []
    ids, vectors, uri = store.read_embeddings()
    assert uri == FIXTURE_BACKBONE and vectors.shape == (fixture["rows"][OBT_TABLE], 16)
    assert vectors.dtype == np.float32

    monkeypatch.setattr(sys, "path", list(sys.path))
    spec = importlib.util.spec_from_file_location("ab_decision_spark", JOB)
    job = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(job)
    job.main(spark, fixture["eval_dataset_id"], fixture["model_a_version"],
             fixture["model_b_version"], model_name=fixture["model_name"], promote=False)
    decisions = store.query("SELECT event, decision, n_images FROM steeldefect.ab_decisions")
    assert decisions.values.tolist() == [
        ["decision", "keep_A", fixture["rows"]["steeldefect.ab_eval_slices"]]]
    assert contract.violations(store) == []
    sums = contract.checksums(store)
    assert sums["steeldefect.ab_decisions"]["rows"] == 1
    assert sums[f"embeddings:{FIXTURE_BACKBONE}"]["rows"] == fixture["rows"][OBT_TABLE]
