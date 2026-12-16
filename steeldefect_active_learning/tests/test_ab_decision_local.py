"""The A/B decision job on the local store: the CI fixture's slice and manifests in SQLite,
the job's own SQL run there, and the data contract after the run.

test_ab_decision_job.py checks the job's logic on a fake Spark session. This module runs
the same entry point on the store the loop uses on a laptop and in the CI, which is the
data contract's criterion: the decision job runs on the local store in the CI.
"""
import importlib.util
import sys
from pathlib import Path

import pytest

from steeldefect_platform import contract
from steeldefect_platform.contract import DECISION_IMAGES_TABLE, DECISIONS_TABLE
from steeldefect_platform.fixture import build_fixture
from steeldefect_platform.obt_schema import ddl_columns
from steeldefect_platform.storage import SQLiteStore

JOB = Path(__file__).resolve().parents[1] / "databricks" / "02_ab_decision.py"


@pytest.fixture
def job(monkeypatch):
    monkeypatch.setattr(sys, "path", list(sys.path))      # main() prepends the checkout
    spec = importlib.util.spec_from_file_location("ab_decision_local", JOB)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(autouse=True)
def no_registry(monkeypatch):
    """promote=False: the job decides and records, and never reaches the registry."""
    import steeldefect_platform.mlflow_registry as registry

    def refuse(*args, **kwargs):
        raise AssertionError("a run without promote reached the model registry")
    for name in ("alias_version", "promote", "promote_if_champion", "use_registry"):
        monkeypatch.setattr(registry, name, refuse)


def _run(job, root, seed=0):
    store = SQLiteStore(root)
    fixture = build_fixture(store, seed=seed)
    result = job.main(store, fixture["eval_dataset_id"], fixture["model_a_version"],
                      fixture["model_b_version"], model_name=fixture["model_name"],
                      promote=False)
    return store, fixture, result


def test_the_job_decides_on_the_local_store_and_the_contract_holds(job, tmp_path):
    store, fixture, result = _run(job, tmp_path / "run")
    try:
        assert result is None                            # nothing promoted
        for table in (DECISIONS_TABLE, DECISION_IMAGES_TABLE):
            assert store.columns(table) == [name for name, _ in ddl_columns(table)]
        decisions = store.query(f"SELECT * FROM {DECISIONS_TABLE}")
        assert decisions["event"].tolist() == ["decision"]
        row = decisions.iloc[0]
        n_slice = fixture["rows"]["steeldefect.ab_eval_slices"]
        assert (row["model_name"], row["model_a_version"], row["model_b_version"]) == (
            fixture["model_name"], fixture["model_a_version"], fixture["model_b_version"])
        assert row["n_images"] == n_slice and row["decision"] == "keep_A"
        assert row["promotion_status"] == "not_applicable"
        images = store.query(f"SELECT * FROM {DECISION_IMAGES_TABLE}")
        assert len(images) == n_slice and set(images["decision_id"]) == {row["decision_id"]}
        assert contract.violations(store) == []
    finally:
        store.close()


def test_a_second_decision_on_the_same_slice_is_refused_and_writes_nothing(job, tmp_path):
    store, fixture, _ = _run(job, tmp_path / "run")
    try:
        before = contract.checksums(store)
        with pytest.raises(RuntimeError, match="one decision per challenger per slice"):
            job.main(store, fixture["eval_dataset_id"], fixture["model_a_version"],
                     fixture["model_b_version"], model_name=fixture["model_name"],
                     promote=False)
        assert contract.checksums(store) == before
    finally:
        store.close()


def test_a_slice_a_model_was_trained_on_is_invalid_input(job, tmp_path):
    store = SQLiteStore(tmp_path / "run")
    try:
        fixture = build_fixture(store, seed=0)
        held = store.query("SELECT image_id, coil_id FROM steeldefect.ab_eval_slices LIMIT 1")
        store.append("steeldefect.model_training_images", [{
            "model_name": fixture["model_name"], "model_version": fixture["model_b_version"],
            "image_id": held["image_id"].iloc[0], "coil_id": held["coil_id"].iloc[0]}])
        job.main(store, fixture["eval_dataset_id"], fixture["model_a_version"],
                 fixture["model_b_version"], model_name=fixture["model_name"], promote=False)
        row = store.query(f"SELECT conclusion, decision FROM {DECISIONS_TABLE}").iloc[0]
        assert (row["conclusion"], row["decision"]) == ("invalid_input", "keep_A")
        assert store.query(f"SELECT COUNT(*) AS n FROM {DECISION_IMAGES_TABLE}")["n"].iloc[0] == 0
        assert contract.leakage_violations(store) != []
    finally:
        store.close()


def test_two_runs_with_the_same_seed_leave_the_same_tables(job, tmp_path):
    first, _, _ = _run(job, tmp_path / "first")
    second, _, _ = _run(job, tmp_path / "second")
    try:
        a, b = contract.checksums(first), contract.checksums(second)
        assert a == b and DECISIONS_TABLE in a and a[DECISIONS_TABLE]["rows"] == 1
    finally:
        first.close()
        second.close()
