"""The severity job, without Spark: what it asks to write in the OBT, and the model that it names.

The write itself, a MERGE, is tested on Delta in test_cutting_plan_spark.py.
"""
import importlib
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from steeldefect_platform import ingestion, mlflow_registry
from steeldefect_platform.obt_schema import MORPHO_NAMES

job = importlib.import_module("datamining.databricks.01_severity_score")


class Spark:
    """As much of a session as the job uses: it reads one table, through a filter."""

    def __init__(self, rows):
        self.rows, self.asked = rows, None

    def table(self, name):
        assert name == job.OBT_TABLE
        return self

    def where(self, condition):
        self.asked = condition
        return self

    def select(self, *columns):
        return SimpleNamespace(toPandas=lambda: self.rows[list(columns)])

    def createDataFrame(self, frame):
        return frame


class Encoder:
    """The groups that the model was taught, one column each."""

    def transform(self, frame):
        return np.stack([frame["expert_group"] == g for g in ("a", "b")], axis=1).astype(float)


def _defects(n=5):
    rows = pd.DataFrame(np.arange(n * len(MORPHO_NAMES)).reshape(n, -1) / 100.0,
                        columns=MORPHO_NAMES)
    return rows.assign(segmentation_id=[f"s{k}" for k in range(n)], expert_group=["a", "b"] * 2
                       + ["a"], severity=0.9)


@pytest.fixture
def written(monkeypatch):
    """What the job hands to the MERGE; the registry holds the bundle at @champion, version 3."""
    calls = []

    def upsert(spark, frame, table, model_uri=None):
        calls.append((frame, table, model_uri))
        return len(frame)

    bundle = SimpleNamespace(
        model=SimpleNamespace(predict=lambda X: X[:, -2] - 0.25 * X[:, -1] + X[:, 0]),
        group_encoder=Encoder(),
        cqr=SimpleNamespace(predict_interval=lambda X: (X[:, 0] - 0.1, X[:, 0] + 0.1)))
    monkeypatch.setattr(ingestion, "upsert_severity", upsert)
    monkeypatch.setattr(mlflow_registry, "alias_version", lambda name: 3)
    monkeypatch.setattr(mlflow_registry, "load_production", lambda name: bundle)
    return calls


def test_the_job_writes_what_the_model_says_and_the_version_that_said_it(written):
    spark = Spark(_defects())
    assert job.main(spark, since="2026-12-01") == 5
    assert spark.asked == "defect_kind='local' AND date_key >= '2026-12-01'"
    [(frame, table, model_uri)] = written
    assert table == job.OBT_TABLE and model_uri == "models:/steeldefect_severity_xgb/3"
    assert frame.columns.tolist() == ["segmentation_id", "severity", "severity_lo", "severity_hi"]
    assert frame["segmentation_id"].tolist() == [f"s{k}" for k in range(5)]
    first = _defects()[MORPHO_NAMES[0]].to_numpy()
    assert np.allclose(frame["severity"], np.clip([1, -0.25, 1, -0.25, 1] + first, 0, 1))
    assert np.allclose(frame["severity_lo"], first - 0.1)
    assert np.allclose(frame["severity_hi"], first + 0.1)


def test_without_an_interval_or_an_alias_the_job_gives_none(written, monkeypatch):
    """The MERGE then empties the interval that a row had, and the name of its former model."""
    monkeypatch.setattr(mlflow_registry, "alias_version", lambda name: None)
    assert job.main(Spark(_defects()), model_name="other", use_cqr=False) == 5
    [(frame, _, model_uri)] = written
    assert model_uri is None and frame.columns.tolist() == ["segmentation_id", "severity"]


def test_nothing_is_written_when_no_defect_is_to_be_scored(written):
    assert job.main(Spark(_defects().iloc[:0])) == 0 and written == []
