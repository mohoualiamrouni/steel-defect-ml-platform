"""The P4 Databricks tasks: a registration or a write they were asked for either happens or
fails the task. Both used to be best-effort, printed as "skipped" in a task that ended as
a success. The training and the scoring are stood in for; the Spark write itself runs in
steeldefect_platform/tests/test_novelty_candidates_spark.py."""
from __future__ import annotations

import sys
from contextlib import contextmanager
from types import ModuleType, SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from steeldefect_platform.jobs import _load_script
from steeldefect_platform.obt_schema import COMPANION_DDL, ddl_columns, ddl_schema

pretrain = _load_script("steeldefect_ssl/databricks/01_ssl_pretrain.py")
openset = _load_script("steeldefect_ssl/databricks/03_openset_score.py")


# --- 01_ssl_pretrain ----------------------------------------------------------

class _Bundle:
    def __init__(self, final_loss):
        self.history = {} if final_loss is None else {"final_loss": final_loss}

    def save(self, path):
        pass

    def build(self, device):
        return "encoder"


@pytest.fixture
def trained(monkeypatch):
    """Stand-ins for the config, the pools and the training; returns a setter for the
    final loss the training reports."""
    import steeldefect_ssl.config as config
    import steeldefect_ssl.data.pool_builder as pool_builder
    import steeldefect_ssl.ssl.trainer as trainer

    cfg = SimpleNamespace(ssl=SimpleNamespace(epochs=0, compare=True, checkpoint="enc.pt",
                                              method="simclr"),
                          encoder=SimpleNamespace(embed_dim=128),
                          runtime=SimpleNamespace(device="cpu"), data=None)
    state = {"final_loss": 1.25}
    monkeypatch.setattr(config, "load_config", lambda path: cfg)
    monkeypatch.setattr(pool_builder, "build_pools",
                        lambda data: {"unlabeled": pd.DataFrame({"path": ["a.png"]})})
    monkeypatch.setattr(trainer, "train_encoder",
                        lambda cfg, paths, device, log: _Bundle(state["final_loss"]))
    return state


def _fake_mlflow(monkeypatch, log_model_error=None):
    """Install a stand-in for mlflow and mlflow.pytorch; return its call log."""
    calls = []

    @contextmanager
    def start_run(run_name):
        calls.append(("start_run", run_name))
        yield

    def log_model(model, name, registered_model_name):
        calls.append(("log_model", registered_model_name))
        if log_model_error is not None:
            raise log_model_error

    pytorch = ModuleType("mlflow.pytorch")
    pytorch.log_model = log_model
    mlflow = ModuleType("mlflow")
    mlflow.start_run = start_run
    mlflow.log_params = lambda params: calls.append(("log_params", params["run_id"]))
    mlflow.log_metric = lambda key, value: calls.append(("log_metric", key, value))
    mlflow.pytorch = pytorch
    monkeypatch.setitem(sys.modules, "mlflow", mlflow)
    monkeypatch.setitem(sys.modules, "mlflow.pytorch", pytorch)
    return calls


def test_a_failed_registration_fails_the_task(trained, monkeypatch):
    _fake_mlflow(monkeypatch, log_model_error=RuntimeError("registry refused the model"))
    with pytest.raises(RuntimeError, match="registry refused the model"):
        pretrain.main(spark=object(), run_id="ssl-1")


def test_on_databricks_the_encoder_is_registered(trained, monkeypatch):
    calls = _fake_mlflow(monkeypatch)
    out = pretrain.main(spark=object(), run_id="ssl-1")
    assert out["registered"] is True and out["final_loss"] == 1.25
    assert ("log_model", "steeldefect_ssl_encoder") in calls
    assert ("log_metric", "final_loss", 1.25) in calls


def test_a_missing_loss_is_not_logged_as_zero(trained, monkeypatch):
    trained["final_loss"] = None
    calls = _fake_mlflow(monkeypatch)
    pretrain.main(spark=object(), run_id="ssl-1")
    assert not [c for c in calls if c[0] == "log_metric"]


def test_without_spark_nothing_is_registered_unless_asked(trained, monkeypatch):
    calls = _fake_mlflow(monkeypatch)
    assert pretrain.main(spark=None)["registered"] is False and calls == []
    assert pretrain.main(spark=None, register=True)["registered"] is True
    assert ("log_model", "steeldefect_ssl_encoder") in calls


# --- 03_openset_score ---------------------------------------------------------

WHEN = pd.Timestamp("2026-12-07 10:00:00", tz="UTC")


def _frame(n=3):
    return openset.candidate_frame([f"img_{i}.png" for i in range(n)], np.linspace(0, 1, n),
                                   [False, True, True][:n], "enc.pt", "mahalanobis", "ssl-1",
                                   "synthetic-cal-v1", WHEN)


def test_the_candidate_rows_have_the_columns_and_types_of_the_ddl():
    frame = _frame()
    assert list(frame.columns) == [name for name, _ in ddl_columns(openset.NOVELTY_TABLE)]
    assert frame["proposed_family_id"].dtype == np.int32           # INT, not a bigint
    assert (frame["proposed_family_id"] == -1).all()
    assert str(frame["created_ts"].dtype) == "datetime64[ns, UTC]"
    assert (frame["created_ts"] == WHEN).all()
    assert frame["is_novel_flag"].tolist() == [False, True, True]


def test_a_naive_timestamp_is_refused():
    with pytest.raises(ValueError, match="timezone-aware"):
        openset.candidate_frame(["a"], [0.5], [True], "enc", "knn", "r", "s",
                                pd.Timestamp("2026-12-07"))


def test_the_write_creates_the_table_from_its_ddl_and_fails_loudly():
    events = []

    class Writer:
        def format(self, fmt):
            return self

        def mode(self, mode):
            return self

        def saveAsTable(self, table):
            events.append(("saveAsTable", table))
            raise RuntimeError("DELTA_FAILED_TO_MERGE_FIELDS")

    spark = SimpleNamespace(
        sql=lambda query: events.append(("sql", query)),
        createDataFrame=lambda frame, schema: (events.append(("createDataFrame", schema))
                                               or SimpleNamespace(write=Writer())))
    with pytest.raises(RuntimeError, match="DELTA_FAILED_TO_MERGE_FIELDS"):
        openset.write_candidates(spark, _frame())
    table = openset.NOVELTY_TABLE
    assert events == [("sql", COMPANION_DDL[table]),
                      ("createDataFrame", ddl_schema(table)),
                      ("saveAsTable", table)]
