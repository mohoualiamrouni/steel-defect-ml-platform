"""The decision step on Delta: the run of ``test_step.py``, through the store the Databricks jobs
use, beside a plan that P3's job wrote before the step existed. The CI's ``spark`` job runs this
module; elsewhere it is skipped unless ``STEELDEFECT_REQUIRE_SPARK=1``, as in
``steeldefect_platform/tests/test_storage_spark.py``.
"""
from __future__ import annotations

import importlib
import json
import os
import shutil

import pytest

REQUIRED = os.environ.get("STEELDEFECT_REQUIRE_SPARK") == "1"


def _needed(module: str):
    return importlib.import_module(module) if REQUIRED else pytest.importorskip(module)


_needed("pyspark")
_needed("delta")
_needed("mlflow")
_needed("xgboost")
if shutil.which("java") is None and not os.environ.get("JAVA_HOME"):
    if REQUIRED:
        raise RuntimeError("STEELDEFECT_REQUIRE_SPARK is set, but Java is missing")
    pytest.skip("Spark needs Java", allow_module_level=True)

from steeldefect_decision import campaign, case, case_facts, evaluation, step  # noqa: E402
from steeldefect_decision.tests.listed import by_hand, without_rows  # noqa: E402
from steeldefect_loop import ci_embeddings, loop  # noqa: E402
from steeldefect_loop.oracle import Oracle  # noqa: E402
from steeldefect_loop.scoring import segmentation_id  # noqa: E402
from steeldefect_loop.world import from_manifest  # noqa: E402
from steeldefect_platform import contract  # noqa: E402
from steeldefect_platform.obt_schema import COMPANION_DDL, OBT_TABLE, table_columns  # noqa: E402
from steeldefect_platform.storage import SparkStore  # noqa: E402
from steeldefect_simulator import coils as sim  # noqa: E402
from steeldefect_simulator import manifest  # noqa: E402

pytestmark = pytest.mark.spark
PLANS, PIECES, DEFECTS = STEP_TABLES = (contract.PLANS_TABLE, contract.PLAN_PIECES_TABLE,
                                        contract.PLAN_DEFECTS_TABLE)
#: The columns of the plans and of their pieces before the decision step: the first ones.
OLDER = {PLANS: 14, PIECES: 14}


@pytest.fixture(scope="module")
def spark(tmp_path_factory):
    from delta import configure_spark_with_delta_pip
    from pyspark.sql import SparkSession

    builder = (SparkSession.builder.master("local[2]").appName("decision")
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


def _write_an_older_plan(store, world):
    """The two tables as they were, with one plan: a coil of the pool left whole, as scrap."""
    coil = world.coil_of[world.ids("pool")[0]]
    length, width = world.coil_size[coil]
    rows = {PLANS: [{"plan_id": "older", "coil_id": coil, "n_pieces": 1,
                     "total_value": 0.05 * length * width, "solver": "guillotine_dp_v1"}],
            PIECES: [{"plan_id": "older", "coil_id": coil, "piece_idx": 0, "x0_m": 0.0,
                      "x1_m": length, "y0_m": 0.0, "y1_m": width, "area_m2": length * width,
                      "grade": "scrap", "piece_value": 0.05 * length * width}]}
    for table, kept in OLDER.items():
        columns = table_columns(table)
        assert columns[kept - 1][0] in ("created_ts", "grade_uncertain")
        store.spark.sql(f"CREATE TABLE {table} ("
                        + ", ".join(f"{name} {kind}" for name, kind in columns[:kept])
                        + ") USING DELTA")
        store.append(table, rows[table])


def _content(store, run_id):
    """The plans of a run, their pieces and their defects, without what names the run."""
    out = []
    for table in STEP_TABLES:
        rows = store.query(f"SELECT t.* FROM {table} t JOIN {PLANS} p ON p.plan_id = t.plan_id"
                           f" WHERE p.run_id = :run_id", {"run_id": run_id})
        rows = rows.sort_values(list(contract.KEYS[table]), ignore_index=True)
        rows["plan_id"] = rows["plan_id"].str.removeprefix(run_id)
        out.append(rows.drop(columns=["run_id", "created_ts"], errors="ignore"))
    return out


def test_the_step_plans_on_delta_beside_the_plans_of_an_older_schema(spark, tmp_path, monkeypatch):
    for table in (OBT_TABLE, *COMPANION_DDL):
        spark.sql(f"DROP TABLE IF EXISTS {table}")
    frames = manifest.read()
    world = from_manifest(frames, ci_embeddings.synthetic_vectors(frames),
                          ci_embeddings.CI_BACKBONE, ci_embeddings.CI_SOURCE)
    images = frames["images"]
    areas = {segmentation_id(i): a for i, a in zip(images["image_id"], images["defect_area"])}
    config = step.DecisionConfig(cut_cost=20.0, grid=(50, 10), model_name=ci_embeddings.CI_MODEL,
                                 severity_name="steeldefect_severity_ci")
    store = SparkStore(spark)
    manifest.write_layout(store, frames, world.alpha)
    _write_an_older_plan(store, world)
    replace = store.replace

    def stops_at_the_pieces(table, *args):
        if table == PIECES:
            raise OSError("the cluster is gone")
        replace(table, *args)

    with loop.local_registry(tmp_path / "registry") as experiment_id:
        loop.run(store, world, Oracle.from_manifest(frames),
                 loop.LoopConfig(cycles=0, initial_per_class=8, model_name=config.model_name),
                 experiment_id)
        version = campaign.teach(store, world, frames, config.severity_name, experiment_id)
        summary = step.decide(store, areas, "whole", version, config)
        with monkeypatch.context() as patched:
            patched.setattr(store, "replace", stops_at_the_pieces)
            with pytest.raises(OSError):
                step.decide(store, areas, "stopped", version, config)
        assert contract.plan_violations(store) == [
            f"plans: {summary['plans']} plan(s) do not have the pieces they count, or are not "
            f"worth their sum",
            f"plans: {summary['defects']} defect(s) of a coil are missing from its plan"]
        step.decide(store, areas, "stopped", version, config)            # the same call repairs it

    for table in STEP_TABLES:
        assert store.columns(table) == [name for name, _ in table_columns(table)]
        found = [(f.name, f.dataType.simpleString()) for f in spark.table(table).schema.fields]
        assert found == [(name, kind.lower()) for name, kind in table_columns(table)]
    whole, stopped = _content(store, "whole"), _content(store, "stopped")
    assert [len(rows) for rows in whole] == [summary[n] for n in ("plans", "pieces", "defects")]
    for mine, expected in zip(stopped, whole):
        assert mine.equals(expected)
    older = store.query(f"SELECT * FROM {PLANS} WHERE plan_id = 'older'").iloc[0]
    assert (older["policy"], older["n_cuts"], older["cut_cost"], older["net_value"]) == (
        "point", 0, 0.0, older["total_value"])
    assert older["source_version"] == f"{ci_embeddings.CI_SOURCE} + {sim.SOURCE_VERSION}"

    means = evaluation.value_plans(store, frames, "stopped")
    assert sum(of["plans"] for of in means.values()) == summary["plans"]
    severities = store.query(f"SELECT COUNT(*) AS n FROM {OBT_TABLE} WHERE severity IS NOT NULL"
                             f" AND severity_model_version = 'models:/{config.severity_name}/1'")
    assert severities["n"].iloc[0] == summary["severities_written"] == summary["defects"]
    assert contract.violations(store) == []

    # the case file of a complaint, on the coil that the older plan is of, with its look-alikes
    image = world.ids("pool")[0]
    coil, place = world.coil_of[image], world.position[image]
    found = case_facts.case_file(store, case_facts.Complaint(
        "whole", coil, *place, tolerance_m=0.01), n_alike=3, defect_id=segmentation_id(image))
    listed = without_rows(found["D3"]["look_alikes"])
    assert listed == by_hand(store, "whole", segmentation_id(image), 3)
    assert listed["of_the_coil"] and len(listed["of_other_coils"]) == 3
    assert "### Where a defect looks like this one" in case.render(found)
    assert image in {d["place"]["image_id"] for d in found["D2"]["defects_at_the_place"]}
    assert found["D4"]["plan"]["created_ts"].endswith("+00:00")
    assert found["D4"]["other_plans_of_the_coil"] == ["older", f"stopped-{coil}"]
    assert found["D4"]["champion_on_record_at_the_plan"]["champion_after"] == 1
    assert sum(s["pieces"] for s in found["D3"]["sold_in_the_run"]) == \
        (whole[1]["grade"] != "scrap").sum()
    assert 0 < sum(s["pieces"] for s in found["D3"]["sold_to_the_customer"])
    assert not any(d["judged_the_promotion"] for d in found["D2"]["defects_at_the_place"])
    assert f"`models:/{config.severity_name}/1`" in case.render(found)
    assert json.loads(case.as_json(found))["D2"]["coil"]["key"] == {"coil_id": coil}
