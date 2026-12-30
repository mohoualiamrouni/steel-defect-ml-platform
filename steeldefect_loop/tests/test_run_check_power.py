"""The runner of the drift check's measure (experiments/neu/run_check_power_neu.py) without NEU-DET:
a small run on synthetic vectors laid on the manifest's pool. What a case computes is tested in
test_appearance.py."""
import argparse
import csv
import json
import os
import subprocess
import sys
from collections import Counter, defaultdict

import numpy as np
import pytest

import registered_run
import run_check_power_neu as runner
from steeldefect_loop import appearance, ci_embeddings
from steeldefect_simulator import manifest

CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]


def read_again(summary):
    """What the module's ``read`` makes of the cases that a summary keeps."""
    found = {tuple(int(part) if part.isdigit() else part for part in task.split("/")): cases
             for task, cases in summary["cases"].items()}
    return json.loads(json.dumps(appearance.read(found, summary["classes"])))


def counted_places():
    """For each class, how many places of the pool hold mostly images of it, and how many of its
    images they hold: from the two lists, row by row."""
    of = {}
    for name in (runner.IMAGES, "steeldefect_simulator/manifest/neu_images.csv"):
        with open(registered_run.path_of(name), encoding="utf-8", newline="") as fh:
            of[name] = {r["file"]: r for r in csv.DictReader(fh)}
    places, split = of.values()
    holds = defaultdict(Counter)
    for file, r in split.items():
        if r["subset"] == "pool":
            holds[places[file]["place"]][r["class_name"]] += 1
    first = [max(sorted(its), key=its.get) for its in holds.values()]
    return (dict(Counter(first)),
            {c: sum(its[c] for k, its in zip(first, holds.values()) if k == c) for c in CLASSES})


@pytest.fixture(scope="module")
def rows():
    """The manifest's pool with synthetic vectors, as ``run_loop_pilot_neu.keep_pool`` gives it."""
    frames = manifest.read()
    images = frames["images"][frames["images"]["subset"] == "pool"].sort_values("image_id")
    vectors = ci_embeddings.synthetic_vectors(frames)
    return {"X": np.stack([vectors[i] for i in images["image_id"]]),
            "y": np.array([CLASSES.index(c) for c in images["class_name"]]),
            "image_id": images["image_id"].to_numpy()}


@pytest.fixture
def wired(rows, monkeypatch, tmp_path):
    """The runner reading these rows, for one case of each cell done in this process with 19
    permutations; the plan is said to be pushed, and what is written goes to ``tmp_path``."""
    path_of = registered_run.path_of
    monkeypatch.setattr(registered_run, "path_of", lambda name: (
        str(tmp_path / name) if name == "summary.json" else path_of(name)))
    monkeypatch.setattr(runner, "SUMMARY_FILE", "summary.json")
    monkeypatch.setattr(registered_run, "check_environment",
                        lambda names: {name: "locked" for name in names})
    monkeypatch.setattr(runner.h6pilot, "load_pool", lambda root, folder: (
        CLASSES, rows, None, manifest.read(), {"cache": "synthetic"}))
    monkeypatch.setattr(registered_run.Registration, "committed_and_pushed",
                        lambda self: {"commit": "abc"})
    monkeypatch.setattr(appearance, "CASES", 1)
    monkeypatch.setattr(appearance, "BLOCK", 1)
    monkeypatch.setattr(appearance, "SIZES", (6, 8))
    monkeypatch.setitem(appearance.JOB.DEFAULTS, "permutations", 19)
    asked = []

    def do_all(do, tasks, processes, give, pool, say):
        asked.append((tasks, processes, pool))
        give(pool)
        return {task: do(task) for task in tasks}

    monkeypatch.setattr(registered_run, "do_all", do_all)
    return {"asked": asked, "summary": tmp_path / "summary.json",
            "args": argparse.Namespace(neu_root=None, manifest=None, processes=2, check=False)}


def test_a_small_run_reports_every_cell_and_what_it_read(rows, wired):
    runner.run(wired["args"])
    ((tasks, processes, pool),) = wired["asked"]
    assert processes == 2 and len(tasks) == 6 * 2 + 6
    units, images = counted_places()
    assert pool.X is rows["X"] and [len(u) for u in pool.units] == [units[c] for c in CLASSES]
    written = json.loads(wired["summary"].read_text("utf-8"),
                         parse_constant=lambda c: pytest.fail(f"non-finite {c}"))
    assert set(written["alarms"]) == {"6", "8"}
    for of_size in written["alarms"].values():
        assert set(of_size) == {"none", "spread", "in a run"} and of_size["none"]["cases"] == 6
        assert list(of_size["spread"]) == ["0.05", "0.1", "0.2", "0.3"]
        assert list(of_size["none"]["by_class"]) == CLASSES
    assert set(written["next_labels"]) == {"the first labels", "one more batch"}
    # CI's vectors are six blobs far apart: at 20% of the images, TypiClust sees the new one
    assert written["next_labels"]["one more batch"]["0.2"]["typiclust"]["count"] == 6
    # every case is kept: what is reported can be computed again from the summary alone
    assert len(written["cases"]) == written["tasks"] == len(tasks)
    again = read_again(written)
    assert set(again) == {"alarms", "next_labels", "alarms_of_the_label_cases", "control"}
    assert again == {key: written[key] for key in again}
    assert written["pool"]["images"] == 1080
    assert written["manifest_files"] == manifest.read()["record"]["files"]
    assert set(written["environment_locked"]) == {"numpy", "scipy", "scikit-learn", "pandas",
                                                  "threadpoolctl"}
    assert written["pool"]["images_when_new"] == images and images["crazing"] == 180
    assert written["plan"] == {"file": runner.PLAN.protocol,
                               "sha256": runner.PLAN.protocol_sha256()}
    assert set(written["code"]["files"]) == set(runner.PLAN.code) and written["code"]["commit"]
    assert written["design"]["check"]["alpha"] == 0.05 and written["design"]["cases"] == 1
    assert {"steeldefect_loop/appearance.py", "steeldefect_monitoring/drift.py",
            "steeldefect_monitoring/databricks/01_drift_check.py"} <= set(written["modules"])
    with pytest.raises(registered_run.Stop, match="an earlier run left it"):
        runner.run(wired["args"])


def test_check_mode_computes_nothing_and_writes_nothing(wired, monkeypatch):
    monkeypatch.setattr(registered_run.Registration, "committed_and_pushed",
                        lambda self: pytest.fail("asked git"))
    wired["args"].check = True
    out = runner.run(wired["args"])
    assert out["checked"] is True and out["pool"]["units"] == counted_places()[0]
    assert wired["asked"] == [] and not wired["summary"].exists()


def test_a_change_during_the_run_voids_it(wired, monkeypatch):
    answers = iter([{"protocol": "a", "code": {}}, {"protocol": "b", "code": {}}])
    monkeypatch.setattr(registered_run.Registration, "digests", lambda self: next(answers))
    with pytest.raises(SystemExit, match="changed during the run: it is void"):
        runner.main([])
    assert len(wired["asked"]) == 1 and not wired["summary"].exists()


def test_the_plan_freezes_what_a_case_executes():
    assert len(set(runner.PLAN.code)) == len(runner.PLAN.code) == len(runner.PLAN.digests()["code"])
    assert runner.IMAGES in runner.PLAN.code                 # the units come from this list
    code = ("import sys; sys.path[:0] = ['.', 'experiments/neu']\n"
            "import registered_run\n"
            "import numpy as np\n"
            "from steeldefect_loop import appearance\n"
            "units = [[np.array([10 * k + j]) for j in range(10)] for k in range(4)]\n"
            "pool = appearance.Pool(np.random.default_rng(0).normal(size=(40, 3)),\n"
            "                       np.repeat(range(4), 10), units)\n"
            "appearance.SHARES = (0.05, 0.1)\n"
            "appearance.alarms_case(pool, 6, 0, 0)\n"
            "print(*registered_run.loaded_modules(), sep='\\n')")
    done = subprocess.run([sys.executable, "-c", code], cwd=registered_run.HERE, check=True,
                          capture_output=True, text=True,
                          env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    executed = {name for name in done.stdout.split() if not name.endswith("__init__.py")}
    assert "steeldefect_monitoring/databricks/01_drift_check.py" in executed
    assert executed <= set(runner.PLAN.code), sorted(executed - set(runner.PLAN.code))


@pytest.mark.skipif(not os.path.exists(registered_run.path_of(runner.SUMMARY_FILE)),
                    reason="the measure has not run yet")
def test_the_tracked_summary_follows_the_plan():
    with open(registered_run.path_of(runner.SUMMARY_FILE), encoding="utf-8") as fh:
        summary = json.load(fh)
    assert summary["plan"] == {"file": runner.PLAN.protocol,
                               "sha256": runner.PLAN.protocol_sha256()}
    again = read_again(summary)
    assert again == {key: summary[key] for key in again}
