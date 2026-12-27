"""The runner of H9's pilot (experiments/neu/run_regret_pilot_neu.py) without NEU-DET: its checks
and a run whose heads read synthetic vectors, laid on the manifest's pool. What the tasks compute
is tested in test_pilot.py."""
import argparse
import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

import registered_run
import run_regret_pilot_neu as runner
from steeldefect_decision import pilot, study, truth
from steeldefect_loop import ci_embeddings
from steeldefect_perception.head import PerceptionHead
from steeldefect_simulator import manifest

SEEDS = (1000, 1001)


@pytest.fixture(scope="module")
def inputs():
    """The pool with synthetic vectors, and what H6's pilot would have stored: the folds, labeled
    sets and the classes that heads fitted on them give."""
    frames = manifest.read()
    vectors, images = ci_embeddings.synthetic_vectors(frames), truth.images_of(frames, "pool")
    pool = {"X": np.stack([vectors[i] for i in images.image_id]), "y": images.classes,
            "groups": images.group, "image_id": images.image_id}
    folds = runner.h6pilot.pilot.group_folds(pool["groups"], pool["y"])
    stored = {"folds": folds, "image_id": pool["image_id"].astype(str)}
    rng = np.random.default_rng(0)
    for f in range(pilot.FOLDS):
        test, train = np.flatnonzero(folds == f), np.flatnonzero(folds != f)
        for seed in SEEDS:
            first = [rng.choice(train[pool["y"][train] == k]) for k in range(6)]
            order = np.concatenate([first, rng.permutation(np.setdiff1d(train, first))])
            key, classes = f"f{f}_s{seed}_typiclust", []
            for c, n in enumerate(study.BUDGETS):
                stored[f"{key}_labeled_c{c}"] = order[:n]
                head = PerceptionHead(6, "pilot", seed=seed).fit(pool["X"][order[:n]],
                                                                 pool["y"][order[:n]])
                classes.append(head.predict_proba(pool["X"][test]).argmax(axis=1))
            stored[f"{key}_pred"] = np.stack(classes)
    return {"frames": frames, "pool": pool, "stored": stored}


@pytest.fixture
def wired(inputs, monkeypatch, tmp_path):
    """The runner reading these inputs, for two runs and one task a fold, done in this process;
    the plan is said to be pushed, and what is written goes to ``tmp_path``."""
    np.savez(tmp_path / "stored.npz", **inputs["stored"])
    digest = hashlib.sha256((tmp_path / "stored.npz").read_bytes()).hexdigest()
    path_of, read_json, read = registered_run.path_of, runner.read_json, {"cache": "synthetic"}
    monkeypatch.setattr(registered_run, "path_of", lambda name: (
        str(tmp_path / name) if "/" not in name and name.endswith((".npz", ".json"))
        else path_of(name)))
    monkeypatch.setattr(runner, "SUMMARY_FILE", "summary.json")
    monkeypatch.setattr(runner, "SEEDS", SEEDS)
    monkeypatch.setattr(runner, "read_json", lambda name: (
        {"predictions": {"file": "stored.npz", "sha256": digest}} if name == runner.H6_PILOT_FILE
        else read_json(name)))
    monkeypatch.setattr(registered_run, "check_environment", lambda names: {"numpy": "locked"})
    monkeypatch.setattr(runner.h6pilot, "load_pool", lambda root, folder: (
        list(truth.CLASSES), inputs["pool"], None, inputs["frames"], read))
    monkeypatch.setattr(registered_run.Registration, "committed_and_pushed",
                        lambda self: {"commit": "abc"})
    done = []

    def do_all(do, tasks, processes, give, folds, say):
        assert (do, give) == (pilot.do, pilot.give)
        done.append((folds, tasks, processes))
        return {task: len(folds[task[1]].images) for task in tasks}

    monkeypatch.setattr(registered_run, "do_all", do_all)
    monkeypatch.setattr(study, "SPLITS", (0,))
    monkeypatch.setattr(pilot, "tasks", lambda: [("main", f) for f in range(3)])
    monkeypatch.setattr(pilot, "read", lambda results, folds: {
        "images": sum(results.values()), "rules": {"h9_can_be_registered": float("nan")}})
    return {"done": done, "summary": tmp_path / "summary.json", "stored": tmp_path / "stored.npz",
            "args": argparse.Namespace(neu_root=None, manifest=None, processes=2, check=False)}


def test_a_run_fits_the_heads_again_and_says_what_it_read(inputs, wired):
    runner.run(wired["args"])
    ((folds, tasks, processes),) = wired["done"]
    assert processes == 2 and tasks == [("main", 0), ("main", 1), ("main", 2)]
    assert [f.heads.shape for f in folds] == [(2, 5, 278, 6)] * 3
    for f, fold in enumerate(folds):
        assert np.array_equal(fold.heads[1, 2].argmax(axis=1),
                              inputs["stored"][f"f{f}_s1001_typiclust_pred"][2])
        assert (fold.temperatures[:, 0] == 1.0).all()                # six labels: not calibrated
        of_fold = set(fold.images.image_id)
        assert of_fold == set(inputs["pool"]["image_id"][inputs["stored"]["folds"] == f])
        assert not of_fold & set(fold.taught.image_id)
    # 1,080 images without the fold's 278 and the 13 of the scrap bands, some of which are in it
    assert [len(f.taught) for f in folds] == [796, 789, 795]
    written = json.loads(wired["summary"].read_text("utf-8"),
                         parse_constant=lambda c: pytest.fail(f"non-finite {c}"))
    assert written["images"] == 3 * 278 and written["rules"] == {"h9_can_be_registered": None}
    assert written["plan"]["sha256"] == runner.PLAN.protocol_sha256()
    assert set(written["code"]["files"]) == set(runner.PLAN.code) and written["code"]["commit"]
    assert {"steeldefect_decision/pilot.py", "steeldefect_decision/study.py",
            "experiments/neu/run_regret_pilot_neu.py"} <= set(written["modules"])
    assert set(written["modules"]) & {n for n in runner.PLAN.code} >= {
        n for n in runner.PLAN.code if n.endswith(".py")}
    assert written["design"]["layouts"] == 200 and written["design"]["last_labels"][0] == 17
    assert [f["units_per_class"] for f in written["folds"]] == [
        [39, 33, 51, 17, 44, 10], [40, 32, 50, 18, 45, 9], [40, 33, 50, 18, 44, 9]]
    # a second run refuses to start
    with pytest.raises(registered_run.Stop, match="an earlier run left it"):
        runner.run(wired["args"])


def test_check_mode_computes_no_task_and_writes_nothing(wired, monkeypatch):
    monkeypatch.setattr(registered_run.Registration, "committed_and_pushed",
                        lambda self: pytest.fail("asked git"))
    wired["args"].check = True
    out = runner.run(wired["args"])
    assert out["checked"] is True and len(out["folds"]) == 3
    assert wired["done"] == [] and not wired["summary"].exists()


def test_a_change_during_the_run_voids_it(wired, monkeypatch):
    answers = iter([{"protocol": "a", "code": {}}, {"protocol": "b", "code": {}}])
    monkeypatch.setattr(registered_run.Registration, "digests", lambda self: next(answers))
    with pytest.raises(SystemExit, match="changed during the run: it is void"):
        runner.main([])
    assert len(wired["done"]) == 1 and not wired["summary"].exists()


@pytest.mark.parametrize("changed", ["stored", "manifest", "h6"])
def test_an_input_that_changes_during_the_run_voids_it(wired, monkeypatch, tmp_path, changed):
    folder = tmp_path / "manifest"
    shutil.copytree(registered_run.path_of("steeldefect_simulator/manifest"), folder)
    shutil.copy(registered_run.path_of(runner.H6_FILE), tmp_path / "h6.json")
    monkeypatch.setattr(runner, "H6_FILE", "h6.json")
    wired["args"].manifest = str(folder)
    file = {"stored": wired["stored"], "manifest": sorted(folder.glob("*.csv"))[0],
            "h6": tmp_path / "h6.json"}[changed]

    def do_all(*_):
        file.write_bytes(file.read_bytes() + b"\n")
        return {}

    monkeypatch.setattr(registered_run, "do_all", do_all)
    with pytest.raises(registered_run.Stop, match="changed during the run: it is void"):
        runner.run(wired["args"])
    assert not wired["summary"].exists()


def test_the_heads_keep_their_own_temperatures(inputs, wired):
    runner.run(wired["args"])
    ((folds, _, _),) = wired["done"]
    stored, pool = inputs["stored"], inputs["pool"]
    for c in (1, 4):
        labeled = stored[f"f1_s1001_typiclust_labeled_c{c}"]
        head = PerceptionHead(6, "pilot", seed=1001).fit(pool["X"][labeled], pool["y"][labeled])
        assert folds[1].temperatures[1, c] == head.temperature
        assert folds[1].heads[1, c] == pytest.approx(
            head.predict_proba(pool["X"][stored["folds"] == 1]), abs=1e-6)


def test_a_head_that_gives_another_class_stops_the_run(inputs, wired, monkeypatch):
    stored = copy.deepcopy(inputs["stored"])
    stored["f2_s1001_typiclust_pred"][4, 0] = (stored["f2_s1001_typiclust_pred"][4, 0] + 1) % 6
    monkeypatch.setattr(runner, "load_stored", lambda recorded: stored)
    with pytest.raises(runner.Stop, match="fold 2, seed 1001, 50 labels: .* other classes"):
        runner.run(wired["args"])
    test = np.flatnonzero(stored["folds"] == 0)[0]
    for labels in (stored["f0_s1000_typiclust_labeled_c0"][:5],                    # one too few
                   np.append(stored["f0_s1000_typiclust_labeled_c0"][:5], test)):   # of the test
        monkeypatch.setattr(runner, "load_stored",
                            lambda recorded: {**stored, "f0_s1000_typiclust_labeled_c0": labels})
        with pytest.raises(runner.Stop, match="fold 0, seed 1000, cycle 0"):
            runner.run(wired["args"])
    assert wired["done"] == []


def test_inputs_that_do_not_name_the_same_images_stop_the_run(inputs, wired, monkeypatch):
    stored = {**inputs["stored"], "image_id": inputs["stored"]["image_id"][::-1]}
    monkeypatch.setattr(runner, "load_stored", lambda recorded: stored)
    with pytest.raises(runner.Stop, match="do not name the same images"):
        runner.run(wired["args"])


def test_the_stored_file_is_the_one_that_h6_s_pilot_wrote(wired):
    wired["stored"].write_bytes(wired["stored"].read_bytes() + b"0")
    with pytest.raises(runner.Stop, match="not the file that H6's pilot wrote"):
        runner.run(wired["args"])
    with pytest.raises(runner.Stop, match="absent"):
        runner.load_stored({"file": "nothing.npz", "sha256": ""})


def test_what_the_plan_copies_is_what_the_records_say(inputs, monkeypatch):
    h6 = runner.read_json(runner.H6_FILE)
    assert runner.last_labels(h6) == study.LAST_LABELS
    runner.check_copied(inputs["frames"], h6)
    runs = h6["runs"]["typiclust"]
    moved = copy.deepcopy(h6)
    for cycle in moved["runs"]["typiclust"][next(iter(runs))]["cycles"]:
        cycle["promoted"] = False
    with pytest.raises(runner.Stop, match="last champions"):
        runner.check_copied(inputs["frames"], moved)
    assert [sum(n * size for size, n in of.items()) for of in pilot.TEST_UNITS] == [60] * 6
    monkeypatch.setattr(pilot, "TEST_UNITS", ({1: 32, 2: 7, 3: 3, 4: 1}, *pilot.TEST_UNITS[1:]))
    with pytest.raises(runner.Stop, match="units of each class"):
        runner.check_copied(inputs["frames"], h6)


def test_the_plan_freezes_every_module_that_a_task_executes():
    """In another process: the modules that place the defects are imported by the first layout."""
    assert len(set(runner.PLAN.code)) == len(runner.PLAN.code) == len(runner.PLAN.digests()["code"])
    code = ("import sys; sys.path[:0] = ['.', 'experiments/neu']\n"
            "import registered_run\n"
            "from steeldefect_decision import pilot, regret, study, truth\n"
            "from steeldefect_simulator import manifest\n"
            "images = truth.images_of(manifest.read(), 'pool')\n"
            "pilot.layouts(images, study.Setting(), [90_000])\n"
            "print(*registered_run.loaded_modules(), sep='\\n')")
    done = subprocess.run([sys.executable, "-c", code], cwd=registered_run.HERE, check=True,
                          capture_output=True, text=True,
                          env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    executed = {name for name in done.stdout.split() if not name.endswith("__init__.py")}
    assert "datamining/data/generate_synthetic_coils.py" in executed
    assert executed <= set(runner.PLAN.code), sorted(executed - set(runner.PLAN.code))


@pytest.mark.skipif(not os.path.exists(registered_run.path_of(runner.SUMMARY_FILE)),
                    reason="the pilot has not run yet")
def test_the_tracked_summary_follows_the_plan():
    plan = runner.read_json(runner.SUMMARY_FILE)["plan"]
    assert plan == {"file": runner.PLAN.protocol, "sha256": runner.PLAN.protocol_sha256()}
