"""The runner that reads H5-G and H6 again by place (experiments/neu/run_by_place_neu.py): on the
tracked lists and summaries, and on invented predictions."""
import functools
import json
import os
import re

import numpy as np
import pandas as pd
import pytest

import registered_run
import run_by_place_neu as runner
from registered_run import Stop
from steeldefect_loop import h6
from steeldefect_perception import by_place


@pytest.fixture(scope="module")
def neu_root(tmp_path_factory):
    """NEU-DET's folder with empty files: the runner reads their names alone."""
    root = tmp_path_factory.mktemp("neu")
    for file in runner.h5g.read_manifest()["images"]["file"]:
        (root / file).parent.mkdir(exist_ok=True)
        (root / file).touch()
    return str(root)


@pytest.fixture(scope="module")
def images(neu_root):
    return runner.images_of(neu_root)


@pytest.fixture(scope="module")
def published():
    out = {}
    for key, path in (("h5g", runner.h5g.SUMMARY), ("h6", runner.h6run.SUMMARY)):
        with open(path, encoding="utf-8") as fh:
            out[key] = json.load(fh)
    return out


def _named(images, right, seed, rows=20):
    """Predictions on the test, a share ``right`` of them right."""
    y = np.unique(images.of_the_test(images.class_of), return_inverse=True)[1]
    rng = np.random.default_rng(seed)
    return np.where(rng.random((rows, len(y))) < right, y, rng.integers(0, 6, (rows, len(y))))


@pytest.fixture
def saved(images, published, tmp_path, monkeypatch):
    """The two files of predictions, invented, each in an order of its own, and the summaries that
    their runs would have written."""
    rng, test = np.random.default_rng(0), images.test
    files = {"h5g": tmp_path / "h5g.npz", "h6": tmp_path / "h6.npz"}
    told = {"h5g": {name: _named(images, right, k) for k, (name, right) in enumerate(
        zip(runner.h5g.PRIMARY, (0.9, 0.85)))}}
    order = rng.permutation(len(test))
    position = {image: k for k, image in enumerate(images.read)}
    np.savez(files["h5g"], test=np.array([position[i] for i in test[order]]),
             **{f"{name}_predictions": of[:, order] for name, of in told["h5g"].items()})
    cycles = {arm: np.stack([_named(images, right + c / 50, 10 * k + c) for c in range(5)], axis=1)
              for k, (arm, right) in enumerate(zip(h6.STRATEGIES, (0.8, 0.7)))}
    order = rng.permutation(len(test))
    np.savez(files["h6"], image_id=test[order],
             **{f"{arm}_pred": of[:, :, order] for arm, of in cycles.items()})
    for budget in runner.BUDGETS:
        told[f"h6_{budget}"] = {arm: of[:, h6.cycle_of(budget)] for arm, of in cycles.items()}
    monkeypatch.setattr(runner.h5g, "SCORES", str(files["h5g"]))
    monkeypatch.setattr(runner.h6run, "PREDICTIONS", str(files["h6"]))
    monkeypatch.setattr(runner.groups, "two_way_bootstrap_by_group", functools.partial(
        runner.groups.two_way_bootstrap_by_group, B=60))
    y = np.unique(images.of_the_test(images.class_of), return_inverse=True)[1]
    now = {key: runner.groups.two_way_bootstrap_by_group(
        *arms.values(), y, 6, images.of_the_test(images.unit)) for key, arms in told.items()}
    digest = {key: registered_run.sha256_file(str(path)) for key, path in files.items()}
    summaries = {
        "h5g": {**published["h5g"], "primary": now["h5g"], "scores": {"sha256": digest["h5g"]}},
        "h6": {**published["h6"], "test_read": {"predictions": {"sha256": digest["h6"]}},
               "results": {"primary": now["h6_17"], "secondary_budgets": [
                   {"budget": b, **now[f"h6_{b}"]} for b in h6.SECONDARY_BUDGETS]}}}
    return told, summaries, y


def test_the_labelled_sets_are_those_of_the_two_runs(images, published):
    sets = runner.labelled_sets(published)
    assert list(sets) == ["h5g", "h6_17", "h6_28", "h6_39", "h6_50"]
    assert [len(of) for of in sets["h5g"]["both"]] == [50] * 20
    for budget in runner.BUDGETS:
        assert list(sets[f"h6_{budget}"]) == ["typiclust", "random"]
        for of in sets[f"h6_{budget}"].values():
            assert [len(set(one)) for one in of] == [budget] * 20
            assert not {i for one in of for i in one} & set(images.test)
        # each arm has its own: of the lists that its run recorded, the one of this length
        assert sets[f"h6_{budget}"] == {
            arm: [next(one for one in cycles if len(one) == budget) for cycles in of.values()]
            for arm, of in published["h6"]["acquired"].items()}
    # the runs' cumulative lists: 17 labels are the first of the 28
    for few, more in zip(sets["h6_17"]["random"], sets["h6_28"]["random"]):
        assert set(few) < set(more)


def test_the_images_are_in_the_order_of_the_runs_with_their_places(images, neu_root):
    listed = pd.read_csv(registered_run.path_of(runner.IMAGES)).set_index("file")
    frame = runner.h5g.read_manifest()["images"].set_index("image_id")
    assert len(images.read) == 1800 and len(images.test) == 360
    assert [frame.loc[i, "subset"] for i in images.test] == ["test"] * 360
    for i in images.read[::97]:
        assert images.place[i] == listed.loc[frame.loc[i, "file"], "place"]
        assert (images.unit[i], images.class_of[i]) == (frame.loc[i, "group"],
                                                        frame.loc[i, "class_name"])


def test_what_the_labels_of_either_arm_show_is_left_out(images):
    place = images.place
    test, pool = images.test, [i for i in images.read if i not in set(images.test)]
    first, second = (next(i for i in pool if place[i] == p) for p in list(dict.fromkeys(
        place[t] for t in test if any(place[i] == place[t] for i in pool)))[:2])
    far = next(i for i in pool if place[i] not in {place[t] for t in test})
    seen, left = runner.exposure(images, {"one": [[first, far], [far]], "two": [[second], [far]]})
    shown = [np.array([place[t] == place[i] for t in test]) for i in (first, second)]
    assert seen["one"][0].tolist() == shown[0].tolist() and not seen["one"][1].any()
    assert seen["two"][0].tolist() == shown[1].tolist()
    out = int((shown[0] | shown[1]).sum())
    assert out > 1 and left["images_left"] == {"least": 360 - out, "mean": 360 - out / 2}
    assert left["test_images_of_a_labelled_place"]["one"] == shown[0].mean() / 2
    classes, places = images.of_the_test(images.class_of), images.of_the_test(images.place)
    gone = {place[first], place[second]}
    for name, of in left["places_left_by_class"].items():
        there = set(places[classes == name])
        assert of == {"of": len(there), "least": len(there - gone)}


def test_the_plan_gives_the_counts_of_the_lists(images, published):
    with open(registered_run.path_of(runner.PLAN.protocol), encoding="utf-8") as fh:
        plan = fh.read().split(runner.PLAN.mark)[0]         # the results have tables of their own
    rows = [line.strip("| ").split(" | ") for line in plan.splitlines() if line.startswith("| H")]
    sets = runner.labelled_sets(published)
    assert len(rows) == len(sets) == 5
    for (key, of), (name, labels, shown, least) in zip(sets.items(), rows):
        left = runner.exposure(images, of)[1]
        shares = [f"{share:.0%}" for share in left["test_images_of_a_labelled_place"].values()]
        assert name.startswith("H5-G" if key == "h5g" else "H6")
        assert (labels, shown, least) == ("50" if key == "h5g" else key[3:],
                                          " and ".join(shares),
                                          str(left["images_left"]["least"])), key


def test_the_predictions_are_put_in_one_order(saved, images):
    told, summaries, _ = saved
    found = runner.saved_predictions(images, summaries)
    assert {key: list(arms) for key, arms in found.items()} == {
        key: list(arms) for key, arms in told.items()}
    for key, arms in told.items():
        for arm, of in arms.items():
            assert np.array_equal(found[key][arm], of), (key, arm)


@pytest.mark.parametrize("key", ["h5g", "h6"])
def test_a_file_that_is_not_the_published_run_s_stops_the_run(saved, images, monkeypatch, key):
    _, summaries, _ = saved
    of = summaries[key]
    of = of["scores"] if key == "h5g" else of["test_read"]["predictions"]
    monkeypatch.setitem(of, "sha256", "0" * 64)
    with pytest.raises(Stop, match=f"{key}.npz is not there, or not the file"):
        runner.saved_predictions(images, summaries)


def test_the_published_numbers_must_come_back(saved, images):
    told, summaries, y = saved
    runner.check_published(told, images, y, summaries)
    for of in (summaries["h5g"]["primary"], summaries["h6"]["results"]["primary"],
               summaries["h6"]["results"]["secondary_budgets"][1]):
        for name in ("estimate", "ci_low", "ci_high"):
            was = of[name]
            of[name] = np.nextafter(was, 1)
            with pytest.raises(Stop, match=f"{name} is .* from the saved predictions"):
                runner.check_published(told, images, y, summaries)
            of[name] = was


def test_the_whole_run_writes_what_the_plan_reads(saved, images, neu_root, tmp_path, monkeypatch,
                                                  capsys):
    told, summaries, y = saved
    for key, (module, path) in {"h5g": (runner.h5g, tmp_path / "h5g.json"),
                                "h6": (runner.h6run, tmp_path / "h6.json")}.items():
        path.write_text(json.dumps(summaries[key]), encoding="utf-8")
        monkeypatch.setattr(module, "SUMMARY", str(path))
    monkeypatch.setattr(runner.registered, "check_environment", lambda names: {"numpy": "locked"})
    monkeypatch.setattr(type(runner.PLAN), "committed_and_pushed", lambda self: {"commit": "c0"})
    monkeypatch.setattr(type(runner.PLAN), "digests", lambda self: {"protocol": "p", "code": {}})
    monkeypatch.setattr(runner, "SUMMARY_FILE", "results/by_place.json")
    (tmp_path / "results").mkdir()
    monkeypatch.setattr(runner.registered, "path_of", functools.partial(
        lambda real, name: str(tmp_path / name) if name == runner.SUMMARY_FILE else real(name),
        registered_run.path_of))

    # the checks alone open no prediction
    with monkeypatch.context() as closed:
        closed.setattr(runner.np, "load", lambda *_: pytest.fail("a prediction was opened"))
        assert runner.main(["--neu-root", neu_root, "--check"]) == 0
    checked = json.loads(capsys.readouterr().out)
    assert checked["checked"] and checked["test_images"] == 360
    assert list(checked["exposure"]) == list(told)

    assert runner.main(["--neu-root", neu_root]) == 0
    written = json.loads((tmp_path / "results" / "by_place.json").read_text("utf-8"))
    assert written["code"]["commit"] == "c0" and written["published_numbers_given_back"] is True
    places, sets = images.of_the_test(images.place), runner.labelled_sets(summaries)
    for key, arms in told.items():
        of = written["readings"][key]
        assert of["arms"] == list(arms) and of["exposure"] == checked["exposure"][key]
        seen = {arm: by_place.shows(s, images.test, images.place) for arm, s in sets[key].items()}
        either = np.any(list(seen.values()), axis=0)
        for name, kept in (("by_place", np.ones_like(either)),
                           ("on_places_that_no_label_shows", ~either)):
            assert of[name] == by_place.difference(*arms.values(), y, places, kept, 6), (key, name)
        heads = [by_place.Heads(pred == y, seen.get(arm, either)) for arm, pred in arms.items()]
        # the two sides are compared where they learn from the same sets
        assert of["worth_of_a_seen_place"] == {
            **{arm: by_place.worth_of_a_seen_place(h, y, places) for arm, h in zip(arms, heads)},
            **({"first_less_second": by_place.worth_of_a_seen_place(heads[0], y, places, heads[1])}
               if key == "h5g" else {})}
    with pytest.raises(SystemExit, match="an earlier run left it"):
        runner.main(["--neu-root", neu_root])
    (tmp_path / "results" / "by_place.json").unlink()

    # a plan that changes under the run, and numbers that do not come back, leave no summary
    digests = iter([{"protocol": "p", "code": {}}, {"protocol": "p2", "code": {}}])
    with monkeypatch.context() as changed:
        changed.setattr(type(runner.PLAN), "digests", lambda self: next(digests))
        with pytest.raises(SystemExit, match="the plan or the code changed during the run"):
            runner.main(["--neu-root", neu_root])
    summaries["h5g"]["primary"]["ci_low"] += 1e-9
    (tmp_path / "h5g.json").write_text(json.dumps(summaries["h5g"]), encoding="utf-8")
    with pytest.raises(SystemExit, match="ci_low is .* from the saved predictions"):
        runner.main(["--neu-root", neu_root])
    assert not (tmp_path / "results" / "by_place.json").exists()


def test_what_the_run_reads_and_executes_is_registered():
    """Every file of the repository that the runner's own modules import, and what it reads."""
    code = set(runner.PLAN.code)
    assert len(code) == len(runner.PLAN.code)
    for name in code:
        assert (registered_run.path_of(name) and open(registered_run.path_of(name), "rb").read(1))
    source = open(registered_run.path_of("experiments/neu/run_by_place_neu.py"),
                  encoding="utf-8").read()
    named = set(re.findall(r"^import (run_\w+|registered_run)", source, flags=re.M))
    assert {f"experiments/neu/{name}.py" for name in named} <= code
    read = (registered_run.path_of(runner.IMAGES), runner.h5g.SUMMARY, runner.h6run.SUMMARY)
    assert {os.path.normpath(path) for path in read} <= {
        os.path.normpath(registered_run.path_of(name)) for name in code}
