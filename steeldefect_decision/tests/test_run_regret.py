"""The runner of H9 (experiments/neu/run_regret_neu.py) without H6's stored predictions: its checks,
and a run on invented ones. What a setting computes is tested in test_study.py, and what is read
of it in test_h9.py."""
import argparse
import copy
import dataclasses
import hashlib
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest
from scipy import stats

import registered_run
import run_regret_neu as runner
from steeldefect_decision import h9, inference, study, truth
from steeldefect_loop import h6
from steeldefect_platform import provenance
from steeldefect_simulator import coils, manifest

K = len(truth.CLASSES)
PILOT = {
    "datasets": {f"alpha {a:g}": {"gain": {"inflation": 1.0 + a / 100}, "share": {"inflation": 1.5}}
                 for a in (1.0, 0.1, 10.0)},
    "rules": {"gain": {"prediction": {"low": 1.0, "high": 3.0}},
              "share": {"prediction": {"low": 0.7, "high": 0.9}}, "h9_can_be_registered": True},
    "warm_temperature": {"folds": [0.4, 0.5, 0.6], "all": 0.5},
    "code": {"files": {name: registered_run.sha256_file(registered_run.path_of(name))
                       for name in runner.pilot_run.PLAN.code}}}


@pytest.fixture(scope="module")
def frames():
    return manifest.read()


@pytest.fixture(scope="module")
def stored(frames):
    """What H6's run would have stored, in another order than the manifest's."""
    images, rng = truth.images_of(frames, "test"), np.random.default_rng(0)
    order = rng.permutation(len(images))
    guess = rng.integers(0, K, (20, 5, len(images)))
    probs = 0.05 + 0.7 * np.eye(K)[guess]
    return {"image_id": images.image_id[order].astype(str), "y": images.classes[order],
            "seeds": np.arange(20), "typiclust_probs": probs}


@pytest.fixture
def wired(frames, stored, monkeypatch, tmp_path):
    """The runner reading these predictions and this pilot; the protocol is said to be pushed, and
    what is written goes to ``tmp_path``."""
    np.savez(tmp_path / "stored.npz", **stored)
    digest = hashlib.sha256((tmp_path / "stored.npz").read_bytes()).hexdigest()
    h6_summary = copy.deepcopy(runner.pilot_run.read_json(runner.pilot_run.H6_FILE))
    h6_summary["test_read"]["predictions"] = {"file": "stored.npz", "sha256": digest}
    for name, value in (("pilot.json", PILOT), ("h6.json", h6_summary)):
        (tmp_path / name).write_text(json.dumps(value), "utf-8")
    path_of = registered_run.path_of
    monkeypatch.setattr(registered_run, "path_of", lambda name: (
        path_of(name) if "/" in name or name == "requirements-lock.txt" else str(tmp_path / name)))
    of = runner.pilot_run
    here = {of.SUMMARY_FILE: "pilot.json", of.H6_FILE: "h6.json"}
    monkeypatch.setattr(runner, "PROTOCOL", dataclasses.replace(
        runner.PROTOCOL, code=tuple(here.get(name, name) for name in runner.PROTOCOL.code)))
    monkeypatch.setattr(runner, "SUMMARY_FILE", "summary.json")
    monkeypatch.setattr(runner.pilot_run, "SUMMARY_FILE", "pilot.json")
    monkeypatch.setattr(runner.pilot_run, "H6_FILE", "h6.json")
    monkeypatch.setattr(runner, "check_filled", lambda: None)
    monkeypatch.setattr(registered_run, "check_environment", lambda names: {"numpy": "locked"})
    monkeypatch.setattr(registered_run.Registration, "committed_and_pushed",
                        lambda self: {"commit": "abc"})
    monkeypatch.setattr(h9, "INFLATION", {a: {"gain": 1.0 + a / 100, "share": 1.5}
                                          for a in (1.0, 0.1, 10.0)})
    monkeypatch.setattr(h9, "EXPECTED", {"gain": (1.0, 3.0), "share": (0.7, 0.9)})
    monkeypatch.setattr(h9, "WARM", 0.5)
    monkeypatch.setattr(study, "SPLITS", (0,))
    done = []

    def do_all(do, tasks, processes, give, of, say):
        assert (do, give) == (h9.do, h9.give)
        done.append((of, tasks, processes))
        return {task: None for task in tasks}

    monkeypatch.setattr(registered_run, "do_all", do_all)
    monkeypatch.setattr(h9, "read", lambda results, of: {"h9": {"holds": True},
                                                         "settings": len(results)})
    return {"done": done, "folder": tmp_path, "h6": h6_summary,
            "args": argparse.Namespace(manifest=None, processes=2, check=False)}


def test_a_run_reads_the_heads_in_the_manifest_s_order_and_says_what_it_read(frames, stored, wired):
    runner.run(wired["args"])
    ((of, tasks, processes),) = wired["done"]
    assert processes == 2 and tasks == study.settings()
    images = truth.images_of(frames, "test")
    assert np.array_equal(of.images.image_id, images.image_id)
    for k in (0, 100, 359):
        at = list(stored["image_id"]).index(str(images.image_id[k]))
        assert np.array_equal(of.heads[:, :, k], stored["typiclust_probs"][:, :, at])
    written = json.loads((wired["folder"] / "summary.json").read_text("utf-8"))
    assert written["h9"] == {"holds": True} and written["settings"] == 6
    assert written["protocol"]["sha256"] == runner.PROTOCOL.protocol_sha256()
    assert set(written["code"]["files"]) == set(runner.PROTOCOL.code)
    assert set(written["modules"]) >= {
        "steeldefect_decision/h9.py", "steeldefect_decision/study.py", "steeldefect_loop/h6.py",
        "datamining/data/generate_synthetic_coils.py", "experiments/neu/run_regret_neu.py"}
    assert written["design"]["images"] == 360 and written["design"]["units"] == 208
    assert written["design"]["teaching_images"] == 1067 and written["design"]["layouts"] == 200
    assert written["design"]["dispositions"] == [1, 200]
    assert written["manifest_source_version"] == "neu-det-v1+sim-coil-v1"
    assert written["manifest_files"] == {name: digest for name, digest in
                                         wired["h6"]["manifest_files"].items()
                                         if name.endswith(".csv")}
    with pytest.raises(registered_run.Stop, match="an earlier run left it"):
        runner.run(wired["args"])


def test_check_mode_opens_no_prediction_and_writes_nothing(wired, monkeypatch):
    monkeypatch.setattr(registered_run.Registration, "committed_and_pushed",
                        lambda self: pytest.fail("asked git"))
    monkeypatch.setattr(np, "load", lambda *_, **__: pytest.fail("opened the predictions"))
    wired["args"].check = True
    assert runner.run(wired["args"])["checked"] is True
    assert wired["done"] == [] and not (wired["folder"] / "summary.json").exists()


@pytest.fixture
def unread(monkeypatch):
    """The predictions may not be opened."""
    monkeypatch.setattr(runner.pilot_run, "load_stored",
                        lambda recorded: pytest.fail("read the predictions"))


@pytest.mark.parametrize("check", [False, True])
def test_other_predictions_than_h6_s_stop_the_run(wired, unread, check):
    path, wired["args"].check = wired["folder"] / "stored.npz", check
    path.write_bytes(path.read_bytes() + b"0")
    with pytest.raises(runner.Stop, match="not the file that H6's run wrote"):
        runner.run(wired["args"])
    path.unlink()
    with pytest.raises(runner.Stop, match="stored.npz is absent"):
        runner.run(wired["args"])


@pytest.mark.parametrize("check", [False, True])
@pytest.mark.parametrize("path, value, message", [
    (("code", "files", "datamining/cutting/guillotine_optimizer.py"), "another", "since the pilot"),
    (("code", "files", "steeldefect_simulator/coils.py"), "another", "since the pilot"),
    (("warm_temperature", "all"), 0.4, "WARM")])
def test_a_pilot_that_says_something_else_stops_the_run(wired, unread, check, path, value, message):
    said = of = copy.deepcopy(PILOT)
    for key in path[:-1]:
        of = of[key]
    of[path[-1]] = value
    (wired["folder"] / "pilot.json").write_text(json.dumps(said), "utf-8")
    wired["args"].check = check
    with pytest.raises(runner.Stop, match=message):
        runner.run(wired["args"])


def test_the_lock_and_git_are_asked_before_the_read(wired, unread, monkeypatch):
    def not_pushed(self):
        raise runner.Stop("not pushed")

    def not_the_lock_s(names):
        assert names == runner.pilot_run.LOCKED
        raise runner.Stop("another version")

    monkeypatch.setattr(registered_run.Registration, "committed_and_pushed", not_pushed)
    with pytest.raises(runner.Stop, match="not pushed"):
        runner.run(wired["args"])
    monkeypatch.setattr(registered_run, "check_environment", not_the_lock_s)
    with pytest.raises(runner.Stop, match="another version"):
        runner.run(wired["args"])


@pytest.fixture
def own_manifest(wired):
    """A copy of the manifest's folder, which the run is told to read."""
    folder = wired["folder"] / "manifest"
    shutil.copytree(manifest.MANIFEST_DIR, folder)
    wired["args"].manifest = str(folder)
    return folder


def test_another_manifest_than_h6_s_stops_the_run(wired, unread, own_manifest):
    """One that is whole by its own record: a first noise is changed, and its digest with it."""
    table, record = own_manifest / "neu_images.csv", own_manifest / "neu_manifest.json"
    table.write_bytes(table.read_bytes().replace(b",0.0,", b",0.1,", 1))
    said = json.loads(record.read_text("utf-8"))
    said["files"]["neu_images.csv"] = hashlib.sha256(table.read_bytes()).hexdigest()
    record.write_text(json.dumps(said), "utf-8")
    with pytest.raises(runner.Stop, match="is not the manifest that H6 read"):
        runner.run(wired["args"])


def _one_renamed(ids):
    """The sixth image has another name, which comes at the same rank."""
    return np.array([f"{i}x" if n == 5 else i for n, i in enumerate(ids.astype(str))])


@pytest.mark.parametrize("name, change, message", [
    ("image_id", _one_renamed, "not of the manifest's test images"),
    ("y", lambda y: y[::-1], "not of the manifest's test images"),
    ("seeds", lambda seeds: seeds + 1, "of the seeds")])
def test_predictions_of_other_images_or_seeds_stop_the_run(frames, stored, monkeypatch, name, change,
                                                          message):
    changed = {**stored, name: change(stored[name])}
    monkeypatch.setattr(runner.pilot_run, "load_stored", lambda recorded: changed)
    with pytest.raises(runner.Stop, match=message):
        runner.heads_on_the_test(frames, {})


def test_a_number_that_the_protocol_still_lacks_stops_the_run(monkeypatch, tmp_path):
    protocol = tmp_path / "protocol.md"
    monkeypatch.setattr(registered_run, "path_of", lambda name: str(protocol))
    text = "k = 1.10 with TypiClust on NEU-DET (H6, 17 LABELS)." + runner.PROTOCOL.mark
    protocol.write_text(text + "K_LATER", "utf-8")
    runner.check_filled()
    protocol.write_text(text.replace("1.10", "K_GAIN"), "utf-8")
    with pytest.raises(runner.Stop, match="still lacks .'K_GAIN'"):
        runner.check_filled()


def test_a_run_checks_that_the_protocol_lacks_nothing(wired, monkeypatch):
    def lacks():
        raise runner.Stop("a number is missing")

    monkeypatch.setattr(runner, "check_filled", lacks)
    wired["args"].check = True
    with pytest.raises(runner.Stop, match="a number is missing"):
        runner.run(wired["args"])


def test_what_the_module_copies_is_what_the_summaries_say(wired, monkeypatch):
    runner.check_copied(PILOT, wired["h6"])
    for path, value in ((("datasets", "alpha 0.1", "gain", "inflation"), 1.2),
                        (("rules", "share", "prediction", "low"), 0.6),
                        (("warm_temperature", "all"), 0.4),
                        (("rules", "h9_can_be_registered"), False)):
        said = copy.deepcopy(PILOT)
        of = said
        for key in path[:-1]:
            of = of[key]
        of[path[-1]] = value
        with pytest.raises(runner.Stop):
            runner.check_copied(said, wired["h6"])
    monkeypatch.setattr(study, "LAST_LABELS", (17,) * 20)
    with pytest.raises(runner.Stop, match="LAST_LABELS"):
        runner.check_copied(PILOT, wired["h6"])


def test_an_alpha_without_its_k_stops_the_run(wired, monkeypatch):
    monkeypatch.setattr(h9, "INFLATION", {a: k for a, k in h9.INFLATION.items() if a != 0.1})
    with pytest.raises(runner.Stop, match="INFLATION"):
        runner.check_copied(PILOT, wired["h6"])


def test_the_study_must_be_the_one_that_the_pilot_ran():
    files = PILOT["code"]["files"]
    runner.check_same_study(PILOT)
    # the pilot's own runner is not the study
    runner.check_same_study({"code": {"files": {
        **files, "experiments/neu/run_regret_pilot_neu.py": "another"}}})
    for name in ("steeldefect_decision/inference.py", "requirements-lock.txt"):
        for other in ({**files, name: "another"}, {n: d for n, d in files.items() if n != name}):
            with pytest.raises(runner.Stop, match=f"changed since the pilot ran: .'{name}'"):
                runner.check_same_study({"code": {"files": other}})
    # a module that the pilot ran and that its runner no longer names
    with pytest.raises(runner.Stop, match="steeldefect_decision/gone.py"):
        runner.check_same_study({"code": {"files": {**files, "steeldefect_decision/gone.py": "a"}}})


def test_the_protocol_freezes_every_module_that_a_run_executes():
    """In another process: the runner imports all that the settings need, a layout's modules too."""
    assert len(set(runner.PROTOCOL.code)) == len(runner.PROTOCOL.code)
    code = ("import sys; sys.path[:0] = ['.', 'experiments/neu']\n"
            "import registered_run, run_regret_neu\n"
            "from steeldefect_decision import regret, study, truth\n"
            "from steeldefect_simulator import manifest\n"
            "images = truth.images_of(manifest.read(), 'test')\n"
            "before = registered_run.loaded_modules()\n"
            "study.layouts(images, 'test', study.Setting(), [90_000])\n"
            "assert registered_run.loaded_modules() == before\n"
            "print(*before, sep='\\n')")
    done = subprocess.run([sys.executable, "-c", code], cwd=registered_run.HERE, check=True,
                          capture_output=True, text=True,
                          env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    executed = {name for name in done.stdout.split() if not name.endswith("__init__.py")}
    assert {"steeldefect_decision/h9.py", "steeldefect_loop/h6.py"} <= executed
    assert executed <= set(runner.PROTOCOL.code), sorted(executed - set(runner.PROTOCOL.code))


def test_the_summaries_that_a_run_reads_must_be_committed_too():
    of = runner.pilot_run
    assert {of.SUMMARY_FILE, of.H6_FILE, *of.PLAN.code} < set(runner.PROTOCOL.code)


@pytest.mark.parametrize("changed", ["stored.npz", "pilot.json", "h6.json",
                                     "manifest/neu_layouts.csv", "the protocol"])
def test_a_change_during_the_run_voids_it(wired, own_manifest, monkeypatch, changed):
    def do_all(*_):
        if changed == "the protocol":
            monkeypatch.setattr(registered_run.Registration, "protocol_sha256", lambda self: "b")
        else:
            path = wired["folder"] / changed
            path.write_bytes(path.read_bytes() + b"\n")
        return {}

    monkeypatch.setattr(registered_run, "do_all", do_all)
    with pytest.raises(SystemExit, match="changed during the run: it is void"):
        runner.main(["--manifest", str(own_manifest)])
    assert not (wired["folder"] / "summary.json").exists()


def test_nothing_of_the_result_is_printed_before_the_summary_is_written(wired, monkeypatch, capsys):
    monkeypatch.setattr(h9, "read", lambda results, of: {"h9": {"holds": "the result"}})
    runner.run(wired["args"])
    assert (wired["folder"] / "summary.json").exists()
    assert "the result" not in capsys.readouterr().out


def test_no_process_at_all_is_refused_before_anything_is_read(monkeypatch):
    monkeypatch.setattr(runner, "run", lambda args: pytest.fail("ran"))
    with pytest.raises(SystemExit):
        runner.main(["--processes", "0"])


def test_the_budgets_and_the_seeds_are_those_of_h6():
    assert h6.BUDGETS == study.BUDGETS and len(h6.SEEDS) == h9.RUNS == len(study.LAST_LABELS)


def test_the_module_copies_the_pilot_s_own_summary():
    of = runner.pilot_run
    runner.check_copied(of.read_json(of.SUMMARY_FILE), of.read_json(of.H6_FILE))


def test_the_protocol_gives_the_numbers_that_the_module_copies():
    runner.check_filled()
    with open(registered_run.path_of(runner.PROTOCOL.protocol), encoding="utf-8") as fh:
        text = " ".join(fh.read().split(runner.PROTOCOL.mark)[0].split()).replace("−", "-")
    k, (low, high), (least, most) = h9.INFLATION, h9.EXPECTED["gain"], h9.EXPECTED["share"]
    for said in (f"k = {k[1.0]['gain']:.2f}, by the pilot's first rule",
                 f"(k = {k[1.0]['share']:.2f})", f"{low:.2f} to {high:.2f} m²",
                 f"{100 * least:.0f} to {100 * most:.0f}%", f"temperature {h9.WARM:.2f}",
                 *(f"{k[a]['gain']:.2f} and {k[a]['share']:.2f} at α = {a:g}"
                   for a in study.ALPHAS)):
        assert said in text, said


#: The code whose results the tracked summary holds: changing it needs a new run.
FROZEN = ("experiments/neu/run_regret_neu.py",
          *(f"steeldefect_decision/{name}.py" for name in (
              "h9", "study", "inference", "regret", "planning", "severity", "truth")))


@pytest.fixture(scope="module")
def tracked():
    return runner.pilot_run.read_json(runner.SUMMARY_FILE)


def test_the_tracked_summary_follows_the_protocol_and_the_frozen_code(tracked):
    assert tracked["protocol"] == {"file": runner.PROTOCOL.protocol,
                                   "sha256": runner.PROTOCOL.protocol_sha256()}
    for name in FROZEN:
        key, digest = provenance.lookup(tracked["code"]["files"], name)
        assert digest == provenance.expected_digest(key), f"{name} changed since the run"


def test_the_run_read_the_predictions_and_the_manifest_of_h6(tracked):
    of_h6 = runner.pilot_run.read_json(runner.pilot_run.H6_FILE)
    assert tracked["predictions"]["sha256"] == of_h6["test_read"]["predictions"]["sha256"]
    assert len(tracked["manifest_files"]) == 4
    assert tracked["manifest_files"].items() <= of_h6["manifest_files"].items()


def _said(value, decimals=2):
    return f"{value:.{decimals}f}".replace("-", "−")


def _with_interval(of, half=None, by=1):
    """An estimate and its interval, as the notes write them."""
    low, high = (of["low"], of["high"]) if half is None else (of["mean"] - half, of["mean"] + half)
    low, high = (_said(by * v, 2 if abs(by * v) >= 0.005 else 3) for v in (low, high))
    return f"{_said(by * of['mean'])} [{low}, {high}]"


def test_the_notes_of_the_protocol_give_the_tracked_values(tracked):
    with open(registered_run.path_of(runner.PROTOCOL.protocol), encoding="utf-8") as fh:
        notes = fh.read().split("## Notes after the run")[1]
    rows = [tuple(cell.strip() for cell in line.strip("|").split("|"))
            for line in notes.splitlines() if line.startswith("| ")]
    for cost, alpha in study.settings():
        of = tracked["studies"][study.name(cost, alpha)]
        here, worth, short = (f"{cost:g}", f"{alpha:g}"), of["worth"], of["failing_m2"]
        for row in (
                here + tuple(_with_interval(of[k]) for k in ("gain", "share"))
                + (_said(100 * of["relative_gain"]["mean"]),)
                + tuple(_with_interval(of[k]) for k in ("gain_without_band", "gain_with_band",
                                                        "gain_drawn", "gain_over_a_warm_first")),
                here + tuple(_said(worth[k] - worth["6"]) for k in (
                    "unknown", "17", "28", "39", "50", "last", "true", "rule")),
                here + tuple(_said(short[k], 1) for k in ("first", "last", "true"))):
            assert rows.count(row) == 1, row
    main = study.name(*study.settings()[0])
    test, pilot = tracked["studies"][main], runner.pilot_run.read_json(
        runner.pilot_run.SUMMARY_FILE)["studies"][main]
    t = stats.t.ppf(0.975, h9.RUNS - 1)
    for label, name, by in (
            ("Δ", "gain", 1), ("ρ", "share", 1), ("Δ, % of W(first)", "relative_gain", 100),
            ("Δ, no coil a band", "gain_without_band", 1),
            ("Δ, every coil a band", "gain_with_band", 1),
            ("Δ, severities drawn once", "gain_drawn", 1),
            ("Δ over a surer first champion", "gain_over_a_warm_first", 1)):
        row = (label, _with_interval(test[name], by=by),
               _with_interval(pilot[name], t * pilot[name]["se"], by))
        assert rows.count(row) == 1, row
    text = " ".join(notes.split())
    assert f"Δ̂ = {_with_interval(test['gain'])}, which is " in text
    assert f"ρ̂ = {_with_interval(test['share'])}. " in text


def _estimates(found):
    """The readings of a setting with the estimates that they were described from."""
    if not isinstance(found, dict):
        return found
    if "se" in found:
        of = [found[f"se_{part}"] ** 2 for part in study.PARTS]
        return inference.ErrorOfMean(found["mean"], *of, dof=h9.RUNS - 1)
    return {name: _estimates(value) for name, value in found.items()}


def _leaves(value, path=""):
    if not isinstance(value, (dict, list)):
        return {path: value}
    of = value.items() if isinstance(value, dict) else enumerate(value)
    return {p: v for name, one in of for p, v in _leaves(one, f"{path}/{name}").items()}


def test_the_tracked_readings_are_the_protocol_s_for_the_tracked_estimates(tracked, monkeypatch):
    monkeypatch.setattr(study, "coverage", lambda of: None)
    monkeypatch.setattr(h9, "severity_criterion", lambda coverage: tracked["severity_intervals"])
    studies = {s: _estimates(tracked["studies"][study.name(*s)]) for s in study.settings()}
    again = h9.read(studies, None)
    again, said = _leaves(again), _leaves({name: tracked[name] for name in again})
    assert again.keys() == said.keys()
    for path, value in again.items():
        if isinstance(value, float):
            value = pytest.approx(value, rel=1e-9, abs=1e-15)
        assert said[path] == value, path
    low, high = study.COVERAGE
    for of in tracked["severity_intervals"].values():
        assert of["passed"] == (low <= of["drawn"] <= high)


def test_the_tracked_estimates_agree_with_one_another(tracked):
    never = [labels == study.BUDGETS[0] for labels in tracked["design"]["last_labels"]]
    assert sum(never) == 1 and len(tracked["studies"]) == len(list(study.settings()))
    for name, of in tracked["studies"].items():
        worth, gain = of["worth"], of["gain"]["mean"]
        budgets = [worth[str(b)] for b in study.BUDGETS]
        assert gain == pytest.approx(worth["last"] - worth["6"]), name
        assert of["share"]["mean"] == pytest.approx(gain / (worth["true"] - worth["6"])), name
        assert of["relative_gain"]["mean"] == pytest.approx(gain / worth["6"]), name
        steps = [step["mean"] for step in of["steps"].values()]
        assert steps == pytest.approx(list(np.diff(budgets))), name
        band = coils.SCRAP_BAND_P
        assert gain == pytest.approx((1 - band) * of["gain_without_band"]["mean"]
                                     + band * of["gain_with_band"]["mean"]), name
        assert gain == pytest.approx(np.mean(of["gain_by_run"])), name
        assert [run == 0 for run in of["gain_by_run"]] == never, name
        assert of["loss_of_the_class_unknown"]["mean"] == pytest.approx(
            worth["true"] - worth["unknown"]), name
