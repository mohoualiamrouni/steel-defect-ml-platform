"""The runner that reads H5-G and H6 again by place (experiments/neu/run_by_place_neu.py): on the
tracked lists and summaries, and on invented predictions."""
import functools
import json
import os
import re
from decimal import ROUND_HALF_UP, Decimal

import numpy as np
import pandas as pd
import pytest

import registered_run
import run_by_place_neu as runner
from registered_run import Stop
from steeldefect_loop import h6
from steeldefect_perception import by_place, protocol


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


# -- the pages, after the run ----------------------------------------------------------------------

@pytest.fixture(scope="module")
def summary():
    with open(registered_run.path_of(runner.SUMMARY_FILE), encoding="utf-8") as fh:
        return json.load(fh)


def text(name):
    """A page on one line, its minus signs as in the README."""
    with open(registered_run.path_of(name), encoding="utf-8") as fh:
        return " ".join(fh.read().split()).replace("\u2212", "-")


def num(x):
    return f"{x:+.{4 if abs(x) >= 0.00005 else 6}f}"


def span(of):
    return f"{num(of['ci_low'])} to {num(of['ci_high'])}"


def the_two_readings(of):
    return of["by_place"], of["on_places_that_no_label_shows"]


def test_the_pages_give_the_numbers_of_the_summary(summary):
    assert summary["protocol"]["sha256"] == runner.PLAN.protocol_sha256()
    assert summary["published_numbers_given_back"] is True
    readme, found = text("README.md"), summary["readings"]
    results = text(runner.PLAN.protocol).split("## Results")[1]
    shown = {}
    for key, of in found.items():
        name, n = ("H5-G", 50) if key == "h5g" else ("H6", int(key[3:]))
        place, left = the_two_readings(of)
        rows = re.findall(re.escape(f"| {name} | {n} | {num(place['estimate'])} | ")
                          + r"[^|]+ \| ([^|]+) \| [\d.]+ \| ([^|]+) \| ([^|]+) \|", results)
        assert rows == [(span(place), num(left["estimate"]), span(left))], (key, rows)
        assert span(place) in readme, key
        assert f"{num(left['estimate'])} ({span(left)})" in readme, key
        assert str(left["images_kept"]["least"]) in readme, key
        for side, worth in of["worth_of_a_seen_place"].items():
            assert f"| {num(worth['estimate'])} | {span(worth)} |" in results, (key, side)
        shown[key] = [r["ci_low"] > 0 for r in (place, left)]
    # where an interval of H6 holds 0, the README says that the gain is not shown there
    bullets = {key: re.search(re.escape(opening) + r".*?(?= - )", readme).group() for key, opening in
               (("h6_17", "**H6 holds.**"), ("others", "The gain shrinks as labels accumulate"))}
    assert ("the gain is not shown" in bullets["h6_17"]) is not all(shown["h6_17"])
    assert ("the gain is not shown" in bullets["others"]) is not all(
        all(shown[f"h6_{b}"]) for b in h6.SECONDARY_BUDGETS)
    for k, where in enumerate(("by place", "on the images left")):
        missed = [str(b) for b in h6.SECONDARY_BUDGETS if not shown[f"h6_{b}"][k]]
        said = re.findall(rf"at ([\d, and]+) labels the gain is not shown {where}", bullets["others"])
        assert [re.findall(r"\d+", one) for one in said] == ([missed] if missed else []), where


def test_the_plan_gives_the_scores_and_the_places_left(summary):
    results, found = text(runner.PLAN.protocol).split("## Results")[1], summary["readings"]
    for key, of in found.items():
        exposed = of["exposure"]
        share, images = exposed["test_images_of_a_labelled_place"], exposed["images_left"]
        mean = Decimal(str(images["mean"])).quantize(Decimal("0.1"), ROUND_HALF_UP)
        for arm, letter in zip(of["arms"], "ab"):
            on_360, on_the_left = (r[f"macro_f1_{letter}"] for r in the_two_readings(of))
            assert (f" | {100 * share.get(arm, share.get('both')):.1f}% | {images['least']}, {mean}"
                    f" | {on_360:.4f} | {on_the_left:.4f} |") in results, (key, arm)
    by_class = [of["exposure"]["places_left_by_class"] for of in found.values()]
    for name, first in by_class[0].items():
        least = " | ".join(str(of[name]["least"]) for of in by_class)
        assert f"| {name} | {first['of']} | {least} |" in results, name


def test_the_places_left_by_class_come_from_several_sets(images, published, summary):
    """The plan's page says that no labelled set leaves as few places in every class."""
    for key, sets in runner.labelled_sets(published).items():
        seen, _ = runner.exposure(images, sets)
        left, places = ~np.any(list(seen.values()), axis=0), images.of_the_test(images.place)
        fewest = min(len(set(places[of])) for of in left)
        by_class = summary["readings"][key]["exposure"]["places_left_by_class"]
        assert sum(of["least"] for of in by_class.values()) < fewest, key


def test_every_page_gives_the_widths_and_the_two_readings(published, summary):
    """The published intervals and how much wider those by place are; then, where the README and
    the notes of H5-G and H6 say it, the interval by place, and the images left with their gain."""
    found, h6_run = summary["readings"], published["h6"]["results"]
    was = {"h5g": published["h5g"]["primary"], "h6_17": h6_run["primary"],
           **{f"h6_{r['budget']}": r for r in h6_run["secondary_budgets"]}}
    readme, results = text("README.md"), text(runner.PLAN.protocol).split("## Results")[1]
    wide = {key: "{:.2f}".format((of["by_place"]["ci_high"] - of["by_place"]["ci_low"])
                                 / (was[key]["ci_high"] - was[key]["ci_low"]))
            for key, of in found.items()}
    for key, of in found.items():
        assert f"| {span(was[key])} | {span(of['by_place'])} | {wide[key]} |" in results, key
    said = ("H5-G's is {} times as wide as the registered one, and H6's {}, {}, {} and {} times at "
            "17, 28, 39 and 50 labels").format(*wide.values())
    assert said in readme and said in text("docs/neu-photographs.md")
    for key, row, bullet, note in (
            ("h5g", "| H5-G: ", "- **H5-G does not hold.**", "h5g-perception-by-group.md"),
            ("h6_17", "| H6: ", "- **H6 holds.**", "h6-inspection-loop.md")):
        place, left = the_two_readings(found[key])
        line = readme.split(row)[1].split("](docs/protocols/")[0]
        assert f"; by place, exploratory: {span(place)} |" in line, key
        for where in (readme.split(bullet)[1].split(" - ")[0],
                      text(f"docs/protocols/{note}").split("by place (added on")[1]):
            assert f" runs from {span(place)}. On the test images whose place " in where, key
            assert f", at least {left['images_kept']['least']} for each " in where, key
            assert f" is {num(left['estimate'])} ({span(left)})." in where, key
    others = [the_two_readings(found[f"h6_{b}"]) for b in h6.SECONDARY_BUDGETS]
    assert ("the three intervals run from {} at 28 labels, {} at 39 and {} at 50; on the images "
            "left, at least {}, {} and {} for each seed, the gains are {}, {} and {}.").format(
        *(span(place) for place, _ in others),
        *(left["images_kept"]["least"] for _, left in others),
        *(f"{num(left['estimate'])} ({span(left)})" for _, left in others)) in readme


def test_the_pages_say_which_intervals_hold_0(summary):
    found = summary["readings"]
    by_place_too, on_the_images_left = (
        [key for key, of in found.items() if the_two_readings(of)[k]["ci_low"] <= 0]
        for k in (0, 1))
    assert (by_place_too, on_the_images_left) == (["h5g"], ["h5g", "h6_50"])
    assert all(of["ci_high"] > 0 for v in found.values() for of in the_two_readings(v))
    results = text(runner.PLAN.protocol).split("## Results")[1]
    everywhere = "interval lies above 0 at 17, 28, 39 and 50 labels"
    but_at_50 = ("lies above 0 at 17, 28 and 39 labels and holds 0 at 50, where the gain is not "
                 "shown")
    assert f"By place, H6's {everywhere}. H5-G's holds 0, as the registered one does." in results
    assert f"On the images left, H6's interval {but_at_50}." in results
    assert (f"| no reading changes; by place, H6's {everywhere} and H5-G's holds 0; on the places "
            f"that no label shows, H6's {but_at_50}, and H5-G's holds 0 |"
            ) in text("docs/protocols/README.md")
    of_h5g = text("README.md").split("- **H5-G does not hold.**")[1].split(" - ")[0]
    assert f"({span(the_two_readings(found['h5g'])[1])}). Both intervals hold 0." in of_h5g
    worth = {(key, side): of for key, v in found.items()
             for side, of in v["worth_of_a_seen_place"].items() if side != "first_less_second"}
    above = [at for at, of in worth.items() if of["ci_low"] > 0]
    assert above == [("h5g", "dinov2_vits14"), ("h6_28", "random")] and len(worth) == 10
    assert all(of["ci_high"] > 0 for of in worth.values())
    assert ("The interval lies above 0 for DINOv2's heads in H5-G and for those of the uniform "
            "draws at 28 labels. It holds 0 for the heads of the eight other sides,") in results


def test_the_bounds_that_the_noise_of_the_draws_could_move(summary):
    """The standard error of a bound at 2.5% over 2,000 draws is 0.06 SD of the draws, if they are
    normal. On the images left, the bounds of H6 at 39 and 50 labels are nearer to 0 than that, and
    no other: the pages say so."""
    density = np.exp(-1.96 ** 2 / 2) / np.sqrt(2 * np.pi)
    near = {}
    for budget in runner.BUDGETS:
        for of in the_two_readings(summary["readings"][f"h6_{budget}"]):
            sd = (of["ci_high"] - of["ci_low"]) / (2 * 1.96)
            noise = sd * np.sqrt(0.025 * 0.975 / protocol.BOOTSTRAP_B) / density
            if abs(of["ci_low"]) < noise:
                near[budget] = num(of["ci_low"]), noise
    assert list(near) == [39, 50]
    assert max(noise for _, noise in near.values()) == pytest.approx(0.0008, abs=5e-5)
    said = ("the bounds at 39 and 50 labels, {} and {}, are nearer to 0 than the noise of the "
            "2,000 draws, about 0.0008 by the width of these intervals").format(
        *(low for low, _ in near.values()))
    for page in ("README.md", runner.PLAN.protocol):
        assert said in text(page).replace("The bounds", "the bounds"), page
