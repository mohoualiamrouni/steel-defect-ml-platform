"""The loop on Delta, in two simulated campaigns, through the store the Databricks jobs use.

On Delta a vector is a column of its OBT row (``cnn_vector``), and each scoring updates the
row's other columns: the vectors read back at the end must be those written at the start, and at
the arrival of the second campaign. The drift check reads the two campaigns from Delta, and
alarms. The gate promotes the challenger, so the promotion's rows are written there too. The CI's
``spark`` job runs this module; elsewhere it is skipped unless ``STEELDEFECT_REQUIRE_SPARK=1``,
as in ``steeldefect_platform/tests/test_storage_spark.py``.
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
_needed("mlflow")
if shutil.which("java") is None and not os.environ.get("JAVA_HOME"):
    if REQUIRED:
        raise RuntimeError("STEELDEFECT_REQUIRE_SPARK is set, but Java is missing")
    pytest.skip("Spark needs Java", allow_module_level=True)

from steeldefect_loop import ci_embeddings, loop  # noqa: E402
from steeldefect_loop.oracle import Oracle  # noqa: E402
from steeldefect_loop.scoring import segmentation_id  # noqa: E402
from steeldefect_loop.world import from_manifest, in_campaigns  # noqa: E402
from steeldefect_platform import contract  # noqa: E402
from steeldefect_platform.obt_schema import COMPANION_DDL, OBT_TABLE  # noqa: E402
from steeldefect_platform.storage import SparkStore  # noqa: E402
from steeldefect_simulator import manifest  # noqa: E402

pytestmark = pytest.mark.spark


@pytest.fixture(scope="module")
def spark(tmp_path_factory):
    from delta import configure_spark_with_delta_pip
    from pyspark.sql import SparkSession

    builder = (SparkSession.builder.master("local[2]").appName("loop")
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


def test_the_loop_runs_on_delta_and_keeps_its_vectors(spark, tmp_path):
    for table in (OBT_TABLE, *COMPANION_DDL):
        spark.sql(f"DROP TABLE IF EXISTS {table}")
    frames = manifest.read()
    world = from_manifest(frames, ci_embeddings.synthetic_vectors(frames),
                          ci_embeddings.CI_BACKBONE, ci_embeddings.CI_SOURCE)
    world = in_campaigns(world, *ci_embeddings.two_campaigns(frames, world.alpha,
                                                             "pitted_surface"))
    store = SparkStore(spark)
    manifest.write_layout(store, frames, world.alpha)     # the simulator's rows, on Delta
    config = loop.LoopConfig(strategy="typiclust", seed=0, cycles=1, batch=50,
                             model_name=ci_embeddings.CI_MODEL)
    with loop.local_registry(tmp_path / "registry") as experiment_id:
        summary = loop.run(store, world, Oracle.from_manifest(frames), config, experiment_id)
    assert contract.violations(store) == []
    assert [c["labels"] for c in summary["cycles"]] == [5, 55]       # one class still unseen
    # the p-value that the same command gives on SQLite
    assert summary["cycles"][1]["check"] == {
        "campaign": "sim-campaign-2", "reference": "sim-campaign-1", "p_value": 0.0235,
        "alarm": True}
    picks = store.query("SELECT DISTINCT o.campaign_id, c.strategy FROM steeldefect.al_candidates c"
                        f" JOIN {OBT_TABLE} o ON o.segmentation_id = c.segmentation_id")
    assert picks.values.tolist() == [["sim-campaign-2", "typiclust+alarm"]]
    decisions = store.query(f"SELECT event, eval_dataset_id, n_images FROM"
                            f" {contract.DECISIONS_TABLE} ORDER BY event")
    assert decisions["event"].tolist() == ["decision", "promotion"]
    assert decisions[["eval_dataset_id", "n_images"]].values.tolist()[0] == [
        f"{summary['run_id']}-c1", len(world.scored)]
    assert summary["cycles"][1]["promoted"] and summary["champion"] == 2
    obt = store.query(f"SELECT image_id, classifier_model_version FROM {OBT_TABLE}"
                      f" WHERE classifier_model_version IS NOT NULL")
    assert set(obt["classifier_model_version"]) == {
        f"models:/{config.model_name}/{summary['champion']}"}
    ids, vectors, uri = store.read_embeddings(model_uri=world.backbone_uri)
    assert uri == ci_embeddings.CI_BACKBONE
    assert sorted(ids) == sorted(segmentation_id(i) for i in world.image_ids
                                 if world.subset[i] != "test")
    order = world.rows_of([i[: -len("-s0")] for i in ids])
    assert (vectors == world.vectors[order]).all()
