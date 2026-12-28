"""``python -m steeldefect_decision FOLDER`` plans the coils of a finished run of the CI's loop, and
refuses, before it writes, a folder that holds none and settings that it cannot plan with."""
import json

import pytest

pytest.importorskip("mlflow")
pytest.importorskip("xgboost")

from steeldefect_decision import campaign, step  # noqa: E402
from steeldefect_decision.__main__ import CI_SEVERITY, main  # noqa: E402
from steeldefect_loop.__main__ import main as run_the_loop  # noqa: E402
from steeldefect_platform import contract  # noqa: E402
from steeldefect_platform.storage import SQLiteStore  # noqa: E402

COST_AND_GRID = ["--cut-cost", "25", "--grid", "50", "10"]


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    """A finished run of the CI's loop. One cycle: a champion, and the head that it replaced."""
    folder = tmp_path_factory.mktemp("decision") / "run"
    assert run_the_loop([str(folder), "--cycles", "1", "--batch", "100"]) == 0
    return folder


def _taught(folder):
    """The versions of the severity model that the run's store names the training images of."""
    store = SQLiteStore(folder / "store")
    try:
        return step.declared_versions(store, CI_SEVERITY)
    finally:
        store.close()


def _refused(arguments, capsys):
    """What the command says when it refuses its arguments."""
    with pytest.raises(SystemExit) as stop:
        main([str(a) for a in arguments])
    assert stop.value.code == 2
    return capsys.readouterr().err


@pytest.mark.e2e
def test_what_cannot_be_planned_with_is_refused_before_a_model_is_taught(folder, capsys):
    before = _taught(folder)
    for arguments, says in ((["--cut-cost", -1, "--grid", 50, 10], "a cut costs -1.0"),
                            (["--cut-cost", 25, "--grid", 0, 10], "two whole numbers, 1 or more"),
                            ([*COST_AND_GRID, "--head-version", 9], "holds the versions [1, 2]")):
        assert says in _refused([folder, *arguments], capsys)
    assert _taught(folder) == before


@pytest.mark.e2e
def test_the_command_plans_the_coils_of_a_finished_run(folder, monkeypatch, capsys):
    monkeypatch.chdir(folder.parent)                             # a relative folder will do
    # The first severity model is registered, and the disk is full before the store says which
    # images taught it: no plan names that one. The next call teaches another.
    with monkeypatch.context() as patched:
        patched.setattr(campaign, "write_manifest", _full_disk)
        with pytest.raises(OSError):
            main(["run", *COST_AND_GRID])
    capsys.readouterr()
    summaries = {}
    for run_id, more in (("decision", []), ("second", ["--policy", "point"]),
                         ("third", ["--head-version", "1"])):
        named = ["--run-id", run_id] if more else []
        assert main(["run", *COST_AND_GRID, *more, *named]) == 0
        out = capsys.readouterr().out
        summaries[run_id] = json.loads(out[out.rindex("\n{\n") + 1:] if "\n{\n" in out else out)
    assert _taught(folder) == {2}                                # and is itself taught only once
    head = "models:/steeldefect_perception_ci/{}"
    assert [(s["run_id"], s["policy"], s["classifier_model_version"]) for s in summaries.values()
            ] == [("decision", "expected", head.format(2)), ("second", "point", head.format(2)),
                  ("third", "expected", head.format(1))]
    for summary in summaries.values():
        assert (summary["cut_cost"], summary["grid"]) == (25.0, [50, 10])
        assert summary["severity_model_version"] == f"models:/{CI_SEVERITY}/2"
        assert summary["vectors"].startswith("synthetic")
        means = summary["under_the_simulator"]
        assert sorted(means) == ["ab_slice", "pool"]
        assert sum(of["plans"] for of in means.values()) == summary["plans"]
    store = SQLiteStore(folder / "store")
    try:
        assert contract.violations(store) == []
        plans = store.query(f"SELECT run_id, policy, classifier_model_version, cut_cost,"
                            f" COUNT(*) AS n FROM {contract.PLANS_TABLE} GROUP BY run_id, policy,"
                            f" classifier_model_version, cut_cost ORDER BY run_id")
        values = store.query(f"SELECT * FROM {contract.SIM_PLAN_VALUES_TABLE}")
        assert len(values) == plans["n"].sum()
    finally:
        store.close()
    assert plans.values.tolist() == [
        [run_id, s["policy"], s["classifier_model_version"], 25.0, s["plans"]]
        for run_id, s in summaries.items()]
    # another price is another run, and the command says how to name it
    said = _refused(["run", "--cut-cost", "30", "--grid", "50", "10"], capsys)
    assert "'decision' has plans made with another cut_cost" in said and "--run-id" in said


def _full_disk(*args):
    raise OSError("the disk is full")


def test_the_command_needs_a_finished_run_a_cost_and_a_grid(tmp_path, capsys):
    for arguments, says in (([tmp_path, *COST_AND_GRID], "run python -m steeldefect_loop"),
                            ([tmp_path, "--grid", "50", "10"], "--cut-cost"),
                            ([tmp_path, "--cut-cost", "25"], "--grid")):
        assert says in _refused(arguments, capsys)
    assert list(tmp_path.iterdir()) == []                                 # and it made no store
