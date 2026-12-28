"""The looks at H9's pilot after its run (experiments/neu/run_regret_pilot_after_neu.py), on small
pseudo-tests and invented heads: what they read of a plan is what the package values, what they
change is what the pilot changed, and they stop if the pilot's package or folds are not at hand,
or if a file that they rest on changes during the run."""
import argparse
import json
from types import SimpleNamespace

import numpy as np
import pytest

import registered_run
import run_regret_pilot_after_neu as after
from steeldefect_decision import inference, pilot, planning, regret, study, truth
from steeldefect_simulator import coils as sim

runner = after.runner
pytestmark = pytest.mark.usefixtures("few_splits")


def test_its_layouts_are_none_of_the_pilot_s(folds, monkeypatch):
    used = {d for f in range(pilot.FOLDS) for d in pilot.dispositions(f, study.LAYOUTS)}
    used |= {d for f in range(pilot.FOLDS) for n in range(pilot.DATASETS)
             for d in pilot.dataset_dispositions(f, n, study.LAYOUTS)}
    seen = []
    monkeypatch.setattr(pilot, "layouts",
                        lambda images, setting, numbers: seen.append(list(numbers)) or [])
    for fold in folds:
        after.coils_of(fold, after.RUN_LAYOUTS)
        after.coils_of(fold, after.SIDE_LAYOUTS)
    assert [len(numbers) for numbers in seen] == [40, 20] * 3
    assert all(seen[2 * f + 1] == seen[2 * f][:20] for f in range(3))
    mine = {d for numbers in seen for d in numbers}
    assert len(mine) == 120 and not mine & used


# -- what is read of a plan ----------------------------------------------------------------------

def test_a_plan_is_read_piece_by_piece(monkeypatch):
    """Three pieces: one of 10 m² promised B with a chance of 0.9, one of 20 m² without a defect,
    one of 30 m² that is promised scrap."""
    planner = SimpleNamespace(
        areas=lambda plan: np.array([10.0, 20.0, 30.0]),
        inside=lambda plan: np.array([[True, False], [False, False], [False, True]]),
        piece_chances=lambda plan, real: np.array([[0.2, 0.9, 0.95, 1.0], [1.0] * 4,
                                                   [0.1, 0.2, 0.3, 1.0]]),
        expected_piece_values=lambda plan, real: np.array([6.0, 20.0, 3.0]))
    monkeypatch.setattr(planning, "promised_grades", lambda *_: np.array([1, 0, 3]))
    monkeypatch.setattr(regret, "band_hits", lambda *_: np.array([0.5, 0.0, 0.2]))
    monkeypatch.setattr(after, "n_cuts", lambda plan: 2)
    out = after.read_plan(SimpleNamespace(x=None), planner, "abc", None, None,
                          study.Setting().constraints)
    assert dict(zip(after.READ, out)) == pytest.approx({
        "cuts": 2, "area_of_the_pieces_with_a_defect": 40, "area_that_a_band_hits": 11,
        "lost_to_a_band": 5.5 * 0.5 + 1.5 * 0.2, "short_without_the_bands": 1.0,
        "short": 10 * (1 - 0.9 * (1 - sim.SCRAP_BAND_P * 0.5)),
        "promised_A": 0, "promised_B": 10, "promised_C": 0, "promised_scrap": 30})


@pytest.mark.parametrize("cost", after.COSTS)
def test_what_is_read_of_the_plans_is_what_the_package_values(folds, monkeypatch, cost):
    monkeypatch.setattr(after, "SIDE_LAYOUTS", 2)
    fold, setting = folds[1], study.Setting(cost=cost)
    out = after.plans(fold, cost)
    known = {**study.first_and_last(fold), "17 labels": fold.heads[:, 1]}
    assert set(out) == set(known)
    beliefs = {name: fold.world.model.grade_chances(p, fold.images.area, study.THRESHOLDS)
               for name, p in known.items()}
    found = study.worths(after.coils_of(fold, 2, setting), beliefs, fold.world.chances, setting)
    for name, of in found.items():
        mine = out[name]
        assert mine["short"] == pytest.approx(of.failing.mean())
        assert mine["lost_to_a_band"] == pytest.approx((of.without_band - of.with_band).mean())
        assert sum(mine[f"promised_{g}"] for g in ("A", "B", "C", "scrap")) == pytest.approx(
            mine["area_of_the_pieces_with_a_defect"])
        assert 0 < mine["short_without_the_bands"] < mine["short"]


# -- what is changed -----------------------------------------------------------------------------

@pytest.mark.parametrize("how", [("declared",), ("measured", 60, 3), ("area", "unknown"),
                                 ("area", "misread")])
def test_what_it_changes_is_what_the_pilot_changed(folds, monkeypatch, how):
    """On the pilot's own coils, its gain and its loss come back."""
    fold = folds[2]
    monkeypatch.setattr(pilot, "SIDE_LAYOUTS", 2)
    monkeypatch.setattr(after, "coils_of", lambda of, n, setting=study.Setting(): study.flat(
        pilot.layouts(of.images, setting, pilot.dispositions(of.number, 2))))
    gain, loss = pilot.TASKS[how[0]](fold, *how[1:])
    worth = after.given(fold, *how)
    assert worth["last"] - worth["first"] == pytest.approx(gain.mean())
    assert worth["true"] - worth["first"] == pytest.approx(loss.mean())


def test_each_look_takes_the_layouts_and_the_cost_that_it_says(folds, monkeypatch):
    seen, layouts, worths = [], pilot.layouts, study.worths

    def few(images, setting, numbers):
        seen.append((numbers[0], len(numbers)))
        return layouts(images, setting, numbers[:1])

    def priced(coils, beliefs, chances, setting):
        seen.append(setting.cost)
        return worths(coils, beliefs, chances, setting)

    monkeypatch.setattr(pilot, "layouts", few)
    monkeypatch.setattr(study, "worths", priced)
    after.runs(folds[1])
    after.given(folds[1], "declared")
    after.first_layouts(folds[1])
    first_of_pilot = pilot.dispositions(1, 20)[0]
    assert seen == [(91_100, 40), 10.0, (91_100, 20), 10.0, (first_of_pilot, 20), 10.0]


def test_each_run_has_one_last_champion(folds, monkeypatch):
    monkeypatch.setattr(after, "RUN_LAYOUTS", 2)
    gain = np.array(after.runs(folds[0]))
    assert gain.shape == (pilot.RUNS,) and gain.mean() > 0
    assert np.flatnonzero(gain == 0).tolist() == [study.LAST_LABELS.index(6)]


def test_the_coverage_is_that_of_each_class_and_of_classes_of_one_weight(folds, monkeypatch):
    fold = folds[0]
    assert len(set(np.bincount(fold.images.classes))) > 1
    chances = np.tile(fold.images.classes / 10, (2, 1))
    monkeypatch.setattr(study, "coverage", lambda of: {"last": {"integrated": chances,
                                                                "drawn": None}})
    assert after.coverage(fold) == {"last": {
        "equal_classes": pytest.approx(0.25),
        "by_class": pytest.approx({c: k / 10 for k, c in enumerate(truth.CLASSES)})}}


def test_the_first_layouts_are_the_pilot_s_and_read_as_it_reads_them(folds, monkeypatch):
    monkeypatch.setattr(after, "SIDE_LAYOUTS", 2)
    fold = folds[0]
    out = after.first_layouts(fold)
    # the package reads a mean with its error, for which these coils are too few
    monkeypatch.setattr(inference, "error_of_mean", lambda values, design: values.mean())
    monkeypatch.setattr(inference, "error_of_ratio", lambda values, over, design: None)
    of_study = study.read(fold, "pool", pilot.dispositions(0, 2), study.COST, study.ALPHA,
                          pilot.warm_temperature([fold]), study.shares())
    assert out == pytest.approx({**{name: of_study[name] for name in (
        "gain", "gain_without_band", "gain_with_band", "gain_over_a_warm_first")},
        **of_study["policies"]})
    assert set(out) >= {planning.POINT, planning.UPPER} and len(set(out.values())) == 6


# -- the whole -----------------------------------------------------------------------------------

def _invented(task):
    """A result for each task: at the declared setting the plans are worth 100, 102 and 103."""
    name, fold, *arguments = task
    if name == "runs":
        return [1.0] * 18 + [0.0, fold - 1.0]
    if name == "plans":
        return {"cost": arguments[0] + fold}
    if name != "given":
        return {"fold": fold}
    what, *how = arguments
    lost = {"declared": 0.0, "area": 1.0 + (how == ["unknown"])}.get(what)
    if what == "measured":
        lost = 60.0 / how[0] + 0.1 * how[1]
    return {"first": 100.0 - lost, "last": 102.0 - 2 * lost, "true": 103.0 - lost}


def test_what_is_lost_is_counted_from_the_declared_setting():
    tasks = after.tasks()
    assert len(set(tasks)) == len(tasks) == 3 * 31 + 1
    out = after.read({task: _invented(task) for task in tasks})
    assert {k: out["runs"][k] for k in ("above_0", "at_0", "below_0")} == {
        "above_0": 55, "at_0": 4, "below_0": 1}
    assert out["gain_on_these_coils"] == {"mean": 2.0, "folds": [2.0] * 3}
    lost = out["lost_when"]
    assert set(lost) == {"60 measured defects", "120 measured defects", "240 measured defects",
                         "area unknown", "area misread"}
    assert (lost["area unknown"]["last"]["mean"], lost["area misread"]["last"]["mean"]) == (4, 2)
    assert lost["area unknown"]["first"]["folds"] == [2.0] * 3
    few = lost["60 measured defects"]
    assert few["last_by_draw"] == pytest.approx([2 + 0.2 * d for d in range(8)])
    assert few["last"]["mean"] == pytest.approx(2.7) and few["true"]["mean"] == pytest.approx(1.35)
    assert [lost[f"{n} measured defects"]["last"]["mean"] for n in pilot.MEASURED] == pytest.approx(
        [2.7, 1.7, 1.2])
    assert out["plans"] == {"cost 10": {"cost": {"mean": 11.0, "folds": [10.0, 11.0, 12.0]}},
                            "cost 20": {"cost": {"mean": 21.0, "folds": [20.0, 21.0, 22.0]}}}
    assert out["coverage"] == {"fold": {"mean": 1.0, "folds": [0, 1, 2]}}
    assert out["first_layouts"] == {"fold": 0}


@pytest.fixture
def wired(folds, monkeypatch, tmp_path):
    """The script given these folds for the pilot's; its tasks are done here, by an invented
    result, and what it writes goes to ``tmp_path``."""
    of_pilot = {"code": {"files": runner.PLAN.digests()["code"]},
                "heads": {"file": "heads.npz", "sha256": "0" * 64},
                "folds": runner.described_folds(folds)}
    read_json, path_of = runner.read_json, registered_run.path_of
    monkeypatch.setattr(runner, "read_json", lambda name: (
        of_pilot if name == runner.SUMMARY_FILE else read_json(name)))
    monkeypatch.setattr(registered_run, "path_of", lambda name: (
        str(tmp_path / "looks.json") if name == after.SUMMARY_FILE else path_of(name)))
    monkeypatch.setattr(registered_run, "check_environment", lambda names: {"numpy": "locked"})
    monkeypatch.setattr(runner.h6pilot, "load_pool", lambda root, folder: (None,) * 5)
    monkeypatch.setattr(runner, "load_stored", lambda recorded: ("loaded", recorded))

    def make_folds(pool, stored, frames):
        assert stored == ("loaded", of_pilot["heads"])
        return folds

    monkeypatch.setattr(runner, "make_folds", make_folds)

    def do_all(do, tasks, processes, give, given, say):
        assert do is after.do and give is after.give and given is folds and processes == 2
        return {task: _invented(task) for task in tasks}

    monkeypatch.setattr(registered_run, "do_all", do_all)
    return {"pilot": of_pilot, "written": tmp_path / "looks.json",
            "args": argparse.Namespace(neu_root=None, manifest=None, processes=2)}


def test_the_summary_says_what_it_is(wired):
    after.run(wired["args"])
    written = json.loads(wired["written"].read_text("utf-8"))
    assert written["exploratory"] is True and "in no protocol" in written["status"]
    name = "experiments/neu/run_regret_pilot_after_neu.py"
    assert written["code"]["files"] == {name: registered_run.sha256_file(
        registered_run.path_of(name))}
    assert written["pilot"] == {"file": runner.SUMMARY_FILE, "sha256": registered_run.sha256_file(
        registered_run.path_of(runner.SUMMARY_FILE))}
    assert written["layouts"] == {"first": 91_000, "of_each_fold": 20}
    assert written["runs"]["layouts"] == 40 and written["lost_when"]["area unknown"]
    assert written["processes"] == 2 and written["environment_locked"] == {"numpy": "locked"}


@pytest.mark.parametrize("changed, message", [("code", "the package is not"),
                                              ("folds", "the folds or their severity models")])
def test_another_package_or_other_folds_stop_it(wired, changed, message):
    if changed == "code":
        wired["pilot"]["code"]["files"]["steeldefect_decision/regret.py"] = "0" * 64
    else:
        wired["pilot"]["folds"][1]["severity_model_sha256"] = "0" * 64
    with pytest.raises(registered_run.Stop, match=message):
        after.run(wired["args"])
    assert not wired["written"].exists()


@pytest.mark.parametrize("changed", ["experiments/neu/run_regret_pilot_after_neu.py",
                                     "steeldefect_decision/regret.py", runner.SUMMARY_FILE])
def test_a_file_that_changes_during_the_run_stops_it(wired, monkeypatch, changed):
    sha256_file, do_all = registered_run.sha256_file, registered_run.do_all

    def meanwhile(*args):
        monkeypatch.setattr(registered_run, "sha256_file", lambda path: (
            "0" * 64 if path == registered_run.path_of(changed) else sha256_file(path)))
        return do_all(*args)

    monkeypatch.setattr(registered_run, "do_all", meanwhile)
    with pytest.raises(registered_run.Stop, match="changed during the run"):
        after.run(wired["args"])
    assert not wired["written"].exists()


def test_a_task_works_on_the_fold_that_it_names(folds, monkeypatch):
    monkeypatch.setitem(after.TASKS, "plans", lambda fold, cost: (fold.number, cost))
    after.give(folds)
    try:
        assert after.do(("plans", 2, 20.0)) == (2, 20.0)
    finally:
        after.give([])
    assert {name for name, *_ in after.tasks()} == set(after.TASKS)


def test_the_tracked_looks_are_those_of_this_script_at_this_pilot():
    written = runner.read_json(after.SUMMARY_FILE)
    assert written["exploratory"] is True
    assert written["pilot"]["file"] == runner.SUMMARY_FILE
    assert set(written["code"]["files"]) == {"experiments/neu/run_regret_pilot_after_neu.py"}
    for name, digest in {runner.SUMMARY_FILE: written["pilot"]["sha256"],
                         **written["code"]["files"]}.items():
        assert registered_run.sha256_file(registered_run.path_of(name)) == digest, name
    for name, of in written["lost_when"].items():
        assert set(of) >= {"first", "last", "true"}, name
    assert [len(of) for of in written["runs"]["gain_by_run"]] == [pilot.RUNS] * pilot.FOLDS
