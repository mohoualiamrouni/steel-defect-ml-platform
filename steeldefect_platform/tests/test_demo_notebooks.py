"""The A/B cells of the Databricks demo notebooks run, split by coil, and decide nothing.

They only run on Databricks, so nothing ran them: one used a variable, REPO, that no cell
defines, and its MLflow step was always skipped. Here each cell runs as written, on a fake
Spark session and a recording stand-in for mlflow; scikit-learn and numpy are real.
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")

NOTEBOOKS = Path(__file__).resolve().parents[1] / "notebooks"
USER = "someone@example.com"


def _ab_cell(name: str) -> str:
    cells = (NOTEBOOKS / name).read_text(encoding="utf-8").split("# COMMAND ----------")
    [cell] = [c for c in cells if "steeldefect_ab_demo" in c and "start_run" in c]
    return cell


def _seeded_table() -> pd.DataFrame:
    """10 coils of 20 defects in 3 groups, with embeddings that cluster by group."""
    rng = np.random.default_rng(0)
    centres = rng.normal(0, 1, (3, 8))
    groups = rng.integers(0, 3, 200)
    return pd.DataFrame({
        "coil_id": [f"C{j // 20:04d}" for j in range(200)],
        "cnn_vector": [list(centres[g] + rng.normal(0, 0.3, 8)) for g in groups],
        "expert_group_id": groups,
    })


class _Spark:
    def __init__(self, table: pd.DataFrame):
        self._table = table

    def table(self, name):
        assert name == "steeldefect.obt_segmentations"
        frame = self._table
        return types.SimpleNamespace(
            select=lambda *cols: types.SimpleNamespace(toPandas=lambda: frame[list(cols)].copy()))

    def sql(self, query):
        assert query == "select current_user()"
        return types.SimpleNamespace(collect=lambda: [[USER]])


class _Mlflow(types.ModuleType):
    """Records what the cell logs, run by run."""

    def __init__(self):
        super().__init__("mlflow")
        self.experiment, self.runs = None, []

    def set_experiment(self, path):
        self.experiment = path

    def start_run(self, run_name):
        run = {"name": run_name, "params": {}, "metrics": {}, "tags": {}}
        self.runs.append(run)
        outer = self

        class _Run:
            def __enter__(self):
                return run

            def __exit__(self, *exc):
                return False
        outer.current = run
        return _Run()

    def log_param(self, key, value):
        self.current["params"][key] = value

    def log_metric(self, key, value):
        self.current["metrics"][key] = value

    def set_tag(self, key, value):
        self.current["tags"][key] = value


@pytest.mark.parametrize("notebook", ["00_demo_databricks.py", "00_demo_selfcontained.py"])
def test_the_ab_cell_measures_on_held_out_coils_and_decides_nothing(notebook, monkeypatch,
                                                                    capsys):
    mlflow = _Mlflow()
    monkeypatch.setitem(sys.modules, "mlflow", mlflow)
    namespace = {"spark": _Spark(_seeded_table()), "np": np, "pd": pd}
    exec(compile(_ab_cell(notebook), notebook, "exec"), namespace)
    out = capsys.readouterr().out
    assert "skipped" not in out and "A/B measured, no decision" in out
    assert mlflow.experiment == f"/Users/{USER}/steeldefect_ab_demo"
    pdf, tr, te = namespace["pdf"], namespace["tr"], namespace["te"]
    assert not set(pdf["coil_id"].iloc[tr]) & set(pdf["coil_id"].iloc[te])
    assert len(set(pdf["coil_id"].iloc[te])) == 3                 # 30 % of 10 coils
    assert [r["name"] for r in mlflow.runs] == ["segmenter_A", "segmenter_B", "ab_measurements"]
    assert all("decision" not in r["tags"] for r in mlflow.runs)
    assert "gate" in mlflow.runs[-1]["tags"]["promotion_decision"]


def test_the_standalone_ab_cell_decides_nothing(monkeypatch, capsys):
    mlflow = _Mlflow()
    monkeypatch.setitem(sys.modules, "mlflow", mlflow)
    namespace = {}
    exec(compile(_ab_cell("01_ab_mlflow_standalone.py"), "01_ab_mlflow_standalone.py", "exec"),
         namespace)
    assert "A/B measured, no decision" in capsys.readouterr().out
    assert mlflow.experiment == "/Shared/steeldefect_ab_demo"     # no dbutils outside Databricks
    assert [r["name"] for r in mlflow.runs] == ["segmenter_A", "segmenter_B", "ab_measurements"]
    assert all("decision" not in r["tags"] for r in mlflow.runs)
