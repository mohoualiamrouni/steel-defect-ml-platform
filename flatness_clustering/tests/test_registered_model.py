"""The flatness training job registers the full CoilClusterer as a new version, records the
training coils' assignments under that version, and never moves the served alias.

Spark is replaced by an in-memory stand-in for the two calls the job makes: reading a table
into pandas, and appending a pandas frame. flatness_clustering/tests/test_databricks_spark.py
runs the three jobs on a real Spark session with Delta Lake.
"""
from __future__ import annotations

import importlib

import numpy as np
import pandas as pd
import pytest

mlflow = pytest.importorskip("mlflow")

from flatness_clustering import serving  # noqa: E402
from flatness_clustering.clustering.coil_clusterer import CoilClusterer  # noqa: E402
from flatness_clustering.features.statistical_features import feature_names  # noqa: E402
from steeldefect_platform.mlflow_registry import alias_version  # noqa: E402

job = importlib.import_module("flatness_clustering.databricks.02_clustering_training")


class _Writer:
    def __init__(self, spark, pdf):
        self.spark, self.pdf, self.save_mode = spark, pdf, None

    def format(self, source):
        assert source == "delta"
        return self

    def mode(self, save_mode):
        self.save_mode = save_mode
        return self

    def option(self, *_args):
        return self

    def saveAsTable(self, name):
        self.spark.writes.append((name, self.save_mode))
        old = self.spark.tables.get(name)
        if self.save_mode == "append" and old is not None:
            self.spark.tables[name] = pd.concat([old, self.pdf], ignore_index=True)
        else:
            self.spark.tables[name] = self.pdf


class _Frame:
    def __init__(self, spark, pdf):
        self._spark, self._pdf = spark, pdf

    def toPandas(self) -> pd.DataFrame:
        return self._pdf.copy()

    @property
    def write(self) -> _Writer:
        return _Writer(self._spark, self._pdf)


class _FakeSpark:
    """The two Spark calls the training job makes, served from memory."""

    def __init__(self, tables):
        self.tables, self.writes, self.schemas = dict(tables), [], []

    def table(self, name: str) -> _Frame:
        return _Frame(self, self.tables[name])

    def createDataFrame(self, pdf: pd.DataFrame, schema=None) -> _Frame:
        self.schemas.append(schema)
        return _Frame(self, pdf)


def _feature_table(n_per_cluster: int = 20, seed: int = 0) -> pd.DataFrame:
    names = feature_names()
    rng = np.random.default_rng(seed)
    centers = rng.normal(0.0, 5.0, size=(3, len(names)))
    blobs = [c + rng.normal(0.0, 1.0, size=(n_per_cluster, len(names))) for c in centers]
    # Raw features sit far from the standardised space the estimator is fitted in.
    raw = np.concatenate(blobs) * 50.0 + 1000.0
    table = pd.DataFrame(raw, columns=names)
    table.insert(0, "extraction_error", None)
    table.insert(0, "timestamp", pd.Timestamp("2026-01-01"))
    table.insert(0, "customer", "k1")
    table.insert(0, "grade", "g1")
    table.insert(0, "coil_id", [f"coil_{i}" for i in range(len(table))])
    # One coil whose extraction failed: null features, never trained on.
    table.loc[len(table)] = ["coil_bad", "g1", "k1", pd.Timestamp("2026-01-01"),
                             "ValueError: profile_blob holds 3 bytes"] + [np.nan] * len(names)
    return table


@pytest.fixture
def registry(tmp_path):
    original = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    mlflow.create_experiment("flatness-test", artifact_location=(tmp_path / "artifacts").as_uri())
    try:
        yield
    finally:
        mlflow.set_tracking_uri(original)


@pytest.mark.parametrize("method", ["kmeans", "hdbscan"])
def test_training_registers_a_version_and_records_its_assignments(registry, method):
    table = _feature_table()
    spark = _FakeSpark({job.FEATURE_TABLE: table})
    summary = job.main(spark, n_clusters="3", method=method, mlflow_experiment="flatness-test")

    assert summary["model_version"] == 1 and summary["n_excluded"] == 1
    assert summary["n_coils"] == len(table) - 1
    # The registry holds the full CoilClusterer, which works on raw features.
    registered = mlflow.sklearn.load_model(f"models:/{job.MODEL_NAME}/1")
    assert isinstance(registered, CoilClusterer)
    assert registered.rocket_variant == serving.FEATURE_VARIANT
    usable = table[table["extraction_error"].isna()]
    raw = usable[feature_names()].to_numpy(np.float64)
    reference = CoilClusterer(method=method, n_clusters=3, random_state=42).fit(raw)
    np.testing.assert_array_equal(registered.predict(raw), reference.predict(raw))

    # The training coils' rows, under the new version; the failed coil has none.
    assert spark.writes == [(job.ASSIGNMENT_TABLE, "append")]
    assert spark.schemas == [serving.ddl(serving.ASSIGNMENT_COLUMNS)]
    rows = spark.tables[job.ASSIGNMENT_TABLE]
    assert list(rows.columns) == [name for name, _ in serving.ASSIGNMENT_COLUMNS]
    assert rows["coil_id"].tolist() == usable["coil_id"].tolist()
    assert set(rows["source"]) == {"training"} and set(rows["model_version"]) == {1}
    np.testing.assert_array_equal(rows["cluster_id"].to_numpy(int), registered.predict(raw))
    assert rows["error"].isna().all()

    # Training never serves: the alias the assignment job reads is still unset.
    assert alias_version(job.MODEL_NAME, "champion") is None


def test_a_second_training_adds_a_version_and_keeps_the_first_rows(registry):
    spark = _FakeSpark({job.FEATURE_TABLE: _feature_table()})
    job.main(spark, n_clusters=3, mlflow_experiment="flatness-test")
    job.main(spark, n_clusters=3, random_state=7, mlflow_experiment="flatness-test")
    rows = spark.tables[job.ASSIGNMENT_TABLE]
    assert rows.groupby("model_version").size().to_dict() == {1: 60, 2: 60}


def test_too_few_usable_coils_stop_the_job(registry):
    table = _feature_table(n_per_cluster=1)                  # 3 usable coils
    with pytest.raises(ValueError, match="3 usable coils .* for 3 clusters"):
        job.main(_FakeSpark({job.FEATURE_TABLE: table}), n_clusters=3,
                 mlflow_experiment="flatness-test")
