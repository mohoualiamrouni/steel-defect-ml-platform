"""Unit tests for the SteelDefect platform layer (no Spark / no MLflow required).

Covers the parts that are pure-Python and previously untested: the Jobs DAG
(topological validity), the dispatcher↔DAG contract, OBT row validation, the
registry model set + failure contract, and the drift detectors.
"""

import os
import sys

import numpy as np
import pytest

# repo root on path so `steeldefect_platform` imports when pytest runs from anywhere
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from steeldefect_platform import drift, jobs, mlflow_registry, obt_schema, run_task  # noqa: E402


# --- Jobs DAG ---------------------------------------------------------------

def test_topological_order_is_valid():
    order = jobs.topological_order()
    assert set(order) == set(jobs.JOBS_DAG), "topo order must cover every DAG node"
    assert len(order) == len(jobs.JOBS_DAG), "no node repeated/dropped (acyclic)"
    pos = {n: i for i, n in enumerate(order)}
    for node, deps in jobs.JOBS_DAG.items():
        for d in deps:
            assert pos[d] < pos[node], f"{d} must precede {node}"


def test_dispatcher_matches_dag():
    # every schedulable task maps to a real DAG node
    for task in run_task.TASKS:
        assert task in jobs.JOBS_DAG, f"dispatcher task {task} absent from JOBS_DAG"
    # the conceptual node is in the DAG but intentionally NOT schedulable (external GPU
    # training); online_regroup now runs as a scheduled, availableNow task
    assert "segmenter_train" in jobs.JOBS_DAG
    assert "segmenter_train" not in run_task.TASKS
    assert "online_regroup" in run_task.TASKS


def test_dispatcher_keeps_each_param_one_string():
    # Spliced into a JSON template, this id closed its string and added a key (promote).
    hostile = 'eval-1", "promote": "true'
    task, kwargs = run_task.parse(["ab_decision", "--param", f"eval_dataset_id={hostile}",
                                   "--param", "model_a_version=6", "--param", "note=a=b"])
    assert task == "ab_decision"
    assert kwargs == {"eval_dataset_id": hostile, "model_a_version": "6", "note": "a=b"}
    _, kwargs = run_task.parse(["ab_decision", "--params", '{"promote": false}',
                                "--param", "model_b_version=7"])
    assert kwargs == {"promote": False, "model_b_version": "7"}


@pytest.mark.parametrize("argv", [
    ["--param", "promote"],                                        # no "="
    ["--param", "=true"],                                          # no key
    ["--param", "promote=true", "--param", "promote=false"],       # a key twice
    ["--params", '{"promote": true}', "--param", "promote=false"],  # a --params key again
    ["--params", '["promote"]'],                                   # not a JSON object
], ids=["no equals sign", "no key", "a key twice", "a key of --params", "a JSON list"])
def test_dispatcher_rejects_parameters_it_cannot_read_one_way(argv):
    with pytest.raises(SystemExit):
        run_task.parse(["ab_decision", *argv])


# --- OBT schema constants + row validation ----------------------------------

def test_obt_constants():
    assert obt_schema.CNN_DIM == 960
    assert obt_schema.N_MORPHO == 24 == len(obt_schema.MORPHO_NAMES)
    assert obt_schema.N_EXPERT_GROUPS == 28


def test_validate_row_accepts_valid():
    obt_schema.validate_row({"defect_kind": "local", "pos_x_m": 0.1, "pos_y_m": 0.2})
    obt_schema.validate_row({"defect_kind": "group", "density_per_m2": 3.0})
    obt_schema.validate_row({
        "defect_kind": "local", "pos_x_m": 0.0, "pos_y_m": 0.0,
        "cnn_vector": [0.0] * 960, "cnn_dim": 960, "expert_group_id": 0,
    })


@pytest.mark.parametrize("row", [
    {"defect_kind": "spurious"},                                  # bad kind
    {"defect_kind": "local"},                                     # local w/o position
    {"defect_kind": "group"},                                     # group w/o density
    {"defect_kind": "local", "pos_x_m": 0, "pos_y_m": 0, "cnn_vector": [0.0] * 10},
    {"defect_kind": "local", "pos_x_m": 0, "pos_y_m": 0, "expert_group_id": 99},
])
def test_validate_row_rejects(row):
    with pytest.raises(ValueError):
        obt_schema.validate_row(row)


# --- MLflow registry --------------------------------------------------------

def test_registry_model_set():
    assert len(mlflow_registry.ALL_MODELS) == 5
    assert mlflow_registry.SSL_ENCODER in mlflow_registry.ALL_MODELS
    assert len(set(mlflow_registry.ALL_MODELS)) == 5  # unique


def test_load_production_raises_without_mlflow(monkeypatch):
    def _boom():
        raise ImportError("mlflow not installed")
    monkeypatch.setattr(mlflow_registry, "_mlflow", _boom)
    with pytest.raises(RuntimeError):
        mlflow_registry.load_production("steeldefect_segmenter")


# --- Drift detectors --------------------------------------------------------

def test_mmd_separates_identical_from_shifted():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, size=(120, 8))
    b = rng.normal(0, 1, size=(120, 8))      # same distribution
    c = rng.normal(3, 1, size=(120, 8))      # shifted distribution
    _, p_same = drift.mmd_drift(a, b, n_permutations=100)
    _, p_shift = drift.mmd_drift(a, c, n_permutations=100)
    assert p_same > 0.05, "no drift expected between same-distribution cohorts"
    assert p_shift < 0.05, "drift expected against a shifted cohort"


def test_adwin_detects_level_shift():
    stream = [0.5] * 40 + [0.95] * 40
    state = drift.ADWINState()
    assert any(state.update(v) for v in stream), "ADWIN should flag the level shift"


# --- OBT morphology backfill --------------------------------------------------

def _two_blobs():
    mask = np.zeros((40, 40), dtype=np.uint8)
    mask[2:8, 2:8] = 255        # 36 px
    mask[20:35, 15:35] = 255    # 300 px
    return mask


def _npy_loader(mask):
    """A mask loader that serves ``mask`` as the bytes of a ``.npy`` file."""
    import io

    buf = io.BytesIO()
    np.save(buf, mask)
    return lambda uri: buf.getvalue()


def _backfill(monkeypatch, loader, uri="m.npy", **row):
    """Run the ingestion UDF on one valid landing row whose mask ``loader`` serves."""
    from types import SimpleNamespace

    import pandas as pd

    from steeldefect_platform import ingestion

    cols = ["segmentation_id", "mask_uri", *obt_schema.MORPHO_NAMES, "_dq_valid", "_dq_reason"]
    monkeypatch.setattr(ingestion, "_udf_struct_type",
                        lambda: SimpleNamespace(fields=[SimpleNamespace(name=c) for c in cols]))
    monkeypatch.setattr(sys, "path", list(sys.path))   # the UDF prepends a workspace root
    landing = {"segmentation_id": "s1", "mask_uri": uri, "defect_kind": "group",
               "density_per_m2": 1.0, **row}
    return ingestion._segmentation_to_obt_udf(pd.DataFrame([landing]), mask_loader=loader)


def test_backfill_stores_the_mean_over_the_mask_components(monkeypatch):
    out = _backfill(monkeypatch, _npy_loader(_two_blobs()))
    assert out.loc[0, "area"] == 168.0 and bool(out.loc[0, "_dq_valid"])


def test_backfill_leaves_an_empty_mask_null(monkeypatch):
    out = _backfill(monkeypatch, _npy_loader(np.zeros((40, 40), dtype=np.uint8)))
    assert out[list(obt_schema.MORPHO_NAMES)].isna().to_numpy().all()
    assert bool(out.loc[0, "_dq_valid"])


def test_backfill_runs_when_the_area_is_missing(monkeypatch):
    # pandas 3 reads this None as NaN, which the guard must treat as missing.
    assert _backfill(monkeypatch, _npy_loader(_two_blobs()), area=None).loc[0, "area"] == 168.0


def test_backfill_decodes_a_png_mask(monkeypatch):
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(_two_blobs()).save(buf, format="PNG")
    out = _backfill(monkeypatch, lambda uri: buf.getvalue(), uri="m.png")
    assert out.loc[0, "area"] == 168.0


def test_without_a_loader_no_backfill_is_attempted(monkeypatch):
    # The job called the decoder without a loader, which returned None for every mask:
    # the backfill never ran, and a try around it hid that.
    from steeldefect_platform import io_utils

    def no_call(*args, **kwargs):
        raise AssertionError("no loader, no decoding")

    monkeypatch.setattr(io_utils, "decode_mask_uri", no_call)
    out = _backfill(monkeypatch, None)
    assert out[list(obt_schema.MORPHO_NAMES)].isna().to_numpy().all()
    assert bool(out.loc[0, "_dq_valid"])


def _missing_file(uri):
    raise FileNotFoundError(uri)


@pytest.mark.parametrize("loader", [
    _missing_file,                  # the store has no such file
    lambda uri: None,               # the loader found no bytes
    lambda uri: b"not a mask",      # bytes that decode to nothing
], ids=["loader raises", "no bytes", "undecodable"])
def test_a_mask_that_cannot_be_read_dead_letters_its_row(monkeypatch, loader):
    # Any failure used to leave the morphology null on a row tagged valid.
    out = _backfill(monkeypatch, loader)
    assert not bool(out.loc[0, "_dq_valid"])
    assert out.loc[0, "_dq_reason"].startswith("morphology backfill from m.npy failed: ")
    assert out[list(obt_schema.MORPHO_NAMES)].isna().to_numpy().all()


def test_a_failed_backfill_and_an_invalid_row_give_both_reasons(monkeypatch):
    out = _backfill(monkeypatch, lambda uri: None, defect_kind="local")   # no position
    assert not bool(out.loc[0, "_dq_valid"])
    reason = out.loc[0, "_dq_reason"]
    assert "morphology backfill" in reason and "requires pos_x_m and pos_y_m" in reason


# --- OBT write --------------------------------------------------------------

class _FakeDeltaTable:
    """Stands in for delta.tables.DeltaTable: records the MERGE, or fails it."""

    calls = []
    fail = False

    @classmethod
    def forName(cls, spark, name):
        return cls()

    def alias(self, name):
        return self

    def merge(self, source, condition):
        _FakeDeltaTable.calls.append(("merge", condition))
        return self

    def whenNotMatchedInsertAll(self):
        return self

    def execute(self):
        if _FakeDeltaTable.fail:
            raise RuntimeError("ConcurrentAppendException: files were added by a concurrent update")


def _write(monkeypatch, exists: bool, fail: bool):
    from types import ModuleType, SimpleNamespace

    from steeldefect_platform import ingestion

    tables = ModuleType("delta.tables")
    tables.DeltaTable = _FakeDeltaTable
    monkeypatch.setitem(sys.modules, "delta", ModuleType("delta"))
    monkeypatch.setitem(sys.modules, "delta.tables", tables)
    monkeypatch.setattr(_FakeDeltaTable, "calls", [])
    monkeypatch.setattr(_FakeDeltaTable, "fail", fail)
    appended = []
    writer = SimpleNamespace()
    writer.format = lambda fmt: writer
    writer.mode = lambda mode: writer
    writer.saveAsTable = lambda table: appended.append(table)
    batch = SimpleNamespace(write=writer, alias=lambda name: batch)
    spark = SimpleNamespace(catalog=SimpleNamespace(tableExists=lambda table: exists))
    ingestion._write_obt(spark, batch, "steeldefect.obt_segmentations")
    return _FakeDeltaTable.calls, appended


def test_the_obt_write_merges_into_an_existing_table(monkeypatch):
    merges, appended = _write(monkeypatch, exists=True, fail=False)
    assert merges == [("merge", "t.segmentation_id = s.segmentation_id")] and appended == []


def test_the_first_load_creates_the_table_with_an_append(monkeypatch):
    merges, appended = _write(monkeypatch, exists=False, fail=False)
    assert merges == [] and appended == ["steeldefect.obt_segmentations"]


def test_a_failed_merge_fails_the_batch_instead_of_appending(monkeypatch):
    # It fell through to an append, which wrote again every row the MERGE skips.
    with pytest.raises(RuntimeError, match="ConcurrentAppendException"):
        _write(monkeypatch, exists=True, fail=True)
