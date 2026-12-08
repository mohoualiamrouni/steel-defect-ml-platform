"""The seeder's A/B demo: the promotion gate decides, on a slice it accepts, and the
registry follows its verdict on a demo model of the seeder's own."""
from __future__ import annotations

from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

pytest.importorskip("mlflow")
pytest.importorskip("sklearn")

from steeldefect_platform import mlflow_registry, seed_obt  # noqa: E402


@pytest.fixture(scope="module")
def rows():
    # The generator reads the OBT's column names from a pyspark StructType, to start each
    # row with every column at None; the rows set every column they use, so an empty name
    # list stands in for Spark here.
    no_spark = SimpleNamespace(fieldNames=lambda: [])
    with mock.patch.object(seed_obt, "obt_struct_type", lambda: no_spark):
        return seed_obt._generate_rows(40, 7)


class _Always:
    """A model that predicts one group for every row."""

    def __init__(self, k: int):
        self.k = k

    def predict(self, X):
        return np.full(len(X), self.k)

    def predict_proba(self, X):
        p = np.zeros((len(X), seed_obt.N_EXPERT_GROUPS))
        p[:, self.k] = 1.0
        return p


def test_the_split_is_by_coil(rows):
    # The rows used to be split at random: rows of one coil fell on both sides.
    train, held_out = seed_obt._coil_split(rows)
    assert not train & held_out and train | held_out == {r["coil_id"] for r in rows}
    assert (len(train), len(held_out)) == (28, 12)          # round(0.7 * 40) training coils


def test_the_slice_holds_one_row_per_held_out_coil(rows):
    _, held_out = seed_obt._coil_split(rows)
    df = seed_obt._ab_slice(rows, held_out, _Always(0), _Always(1))
    assert sorted(df["coil_id"]) == sorted(held_out) and df["image_id"].is_unique
    first = {c: min(r["segmentation_id"] for r in rows if r["coil_id"] == c) for c in held_out}
    assert dict(zip(df["coil_id"], df["image_id"])) == first
    assert (df["pred_a"] == 0).all() and (df["pred_b"] == 1).all()
    assert (df["confidence_a"] == 1.0).all()


@pytest.fixture
def local_mlflow(tmp_path, monkeypatch):
    """A local SQLite tracking store and registry for this test only. An earlier test can
    leave MLflow's module-level settings behind (a tracking URI set with set_tracking_uri
    overrides the environment; an active experiment from another store breaks start_run),
    so those are patched too, and restored afterwards."""
    import mlflow.tracking._model_registry.utils as registry_utils
    import mlflow.tracking._tracking_service.utils as tracking_utils
    import mlflow.tracking.fluent as fluent

    monkeypatch.chdir(tmp_path)                       # the default artifact root is ./mlruns
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    for name in ("MLFLOW_TRACKING_URI", "MLFLOW_REGISTRY_URI"):
        monkeypatch.setenv(name, uri)
    for name in ("MLFLOW_EXPERIMENT_ID", "MLFLOW_EXPERIMENT_NAME"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(tracking_utils, "_tracking_uri", uri)
    monkeypatch.setattr(registry_utils, "_registry_uri", uri)
    monkeypatch.setattr(fluent, "_active_experiment_id", None)
    return uri


def test_the_ab_run_logs_the_gates_verdict(rows, local_mlflow):
    # It used to log "promote_B" whenever B's accuracy beat A's by 0.02, and to move the
    # oldest version of steeldefect_segmenter, the model the decision job promotes, to the
    # Production stage.
    import mlflow
    from mlflow.tracking import MlflowClient

    from steeldefect_active_learning.ab_testing.promotion import VERDICT_SCHEMA

    uri = local_mlflow
    assert seed_obt._seed_ab_mlflow(None, rows) is True

    client = MlflowClient(tracking_uri=uri, registry_uri=uri)
    runs = {r.info.run_name: r for r in client.search_runs(["0"])}
    assert set(runs) == {"segmenter_A", "segmenter_B", "ab_decision"}
    run = runs["ab_decision"]
    verdict = mlflow.artifacts.load_dict(f"runs:/{run.info.run_id}/ab_decision.json")
    tags = run.data.tags
    assert (tags["decision"], tags["conclusion"]) == (verdict["decision"], verdict["conclusion"])
    assert tags["gate_version"] == verdict["schema"] == VERDICT_SCHEMA
    assert tags["decided_by"].endswith("promotion.decide_promotion")
    # The gate accepts the slice (one image per coil, labels, unique ids) and keeps A:
    # 12 images are far below the size it plans for.
    [valid] = [r for r in verdict["reasons"] if r["criterion"] == "valid_input"]
    assert valid["passed"] is True and verdict["n_images"] == run.data.metrics["n_images"] == 12
    assert verdict["decision"] == "keep_A" and "sample_size" in tags["failing_criteria"]
    assert tags["promotion_status"] == "not_applicable"
    # Both versions sit on the seeder's own model, @champion on A, and no stage is set.
    assert [m.name for m in client.search_registered_models()] == [seed_obt.SEED_DEMO_MODEL]
    versions = client.search_model_versions(f"name='{seed_obt.SEED_DEMO_MODEL}'")
    assert sorted(int(v.version) for v in versions) == [1, 2]
    assert {v.current_stage for v in versions} == {"None"}
    assert mlflow_registry.alias_version(seed_obt.SEED_DEMO_MODEL, client=client) == 1
    # As in the decision job, the decision is recorded before any registry write, and each
    # version carries a signature, which Unity Catalog requires to register a model.
    assert run.info.end_time <= min(v.creation_timestamp for v in versions)
    for v in versions:
        info = mlflow.models.get_model_info(f"models:/{seed_obt.SEED_DEMO_MODEL}/{v.version}")
        assert info.signature is not None


def test_a_registry_failure_keeps_the_logged_verdict(rows, local_mlflow, monkeypatch):
    # The verdict used to be logged after both registrations, so a registry that refused
    # a model (Unity Catalog refuses one without a signature) lost the decision too.
    import mlflow
    from mlflow.tracking import MlflowClient

    def refuse(*args, **kwargs):
        raise RuntimeError("registry refused the model")

    monkeypatch.setattr(mlflow, "register_model", refuse)
    assert seed_obt._seed_ab_mlflow(None, rows) is True
    client = MlflowClient(tracking_uri=local_mlflow, registry_uri=local_mlflow)
    runs = {r.info.run_name: r for r in client.search_runs(["0"])}
    assert runs["ab_decision"].data.tags["decision"] == "keep_A"
    assert "promotion_status" not in runs["ab_decision"].data.tags
    assert client.search_registered_models() == []


def test_a_failure_before_the_verdict_raises(rows, local_mlflow, monkeypatch):
    # The step was asked for (with_mlflow); any failure, a bug of the gate included, was
    # printed as "MLflow A/B step skipped" and the seed went on.
    def broken(slice_df):
        raise KeyError("decision")

    monkeypatch.setattr(seed_obt, "_gate_verdict", broken)
    with pytest.raises(KeyError, match="decision"):
        seed_obt._seed_ab_mlflow(None, rows)


def test_no_seeded_row_claims_a_model_drew_its_vector(rows):
    # Each row named models:/steeldefect_segmenter/Production as the source of its
    # synthetic embedding.
    assert {r["cnn_model_uri"] for r in rows} == {None}
    assert {r["source_version"] for r in rows} == {"synthetic-cal-v1"}
