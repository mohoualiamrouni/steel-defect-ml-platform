"""The measure of the look-alike list (experiments/neu/run_look_alikes_neu.py) on vectors made by
hand: the stored ones are read by its run alone, after its plan was pushed."""
import argparse
import csv
import json
import os

import numpy as np
import pandas as pd
import pytest

import registered_run
import run_look_alikes_neu as runner
from steeldefect_simulator import manifest

CLASSES = ["a", "b", "c", "d", "e", "f"]
#: Places, and the angle of each of their images: the images of 0 and 2 have nearer strangers.
PLACES = np.array([0, 0, 1, 2, 2, 3, 3])
ANGLES = np.array([0, 30, 10, 20, 90, 180, 181])


def _cosine(angles):
    return np.cos(np.radians(np.subtract.outer(angles, angles)))


def _pairs(places):
    """Every two images of a place."""
    return (places[:, None] == places[None, :]) & ~np.eye(len(places), dtype=bool)


def _table(n, *pairs):
    """These pairs of ``n`` images, in both orders, as a table of yes and no."""
    out = np.zeros((n, n), dtype=bool)
    for a, b in pairs:
        out[a, b] = out[b, a] = True
    return out


# -- the readings ----------------------------------------------------------------------------------

def test_the_pairs_are_read_from_the_two_lists():
    """Five crops of the photograph p_1, the fourth of them turned, and three of another one. The
    links: a half in common, a little less, one photograph beside another one, a turned crop, and a
    crop that is not among these images. The marks in common: on two steels, on one, on a turned
    crop, and on a crop that is not among them."""
    images = pd.DataFrame(
        [("p/p_1.jpg", "p_1", 0, 0, 0), ("p/p_2.jpg", "p_1", 0, 100, 0),
         ("p/p_3.jpg", "p_1", 0, 0, 101), ("p/p_4.jpg", "p_1", 1, 300, 0),
         ("p/p_5.jpg", "p_1", 0, 100, 200), ("q/q_1.jpg", "q_1", 0, 0, 0),
         ("q/q_2.jpg", "q_1", 0, 199, 199), ("q/q_3.jpg", "q_1", 0, 0, 200)],
        columns=["file", "photograph", "quarter_turns", "row", "column"])
    links = pd.DataFrame(
        [("p_1", "p_2", 0, 100, 0), ("p_1", "p_3", 0, 0, 101), ("p_2", "q_1", 0, -50, 60),
         ("p_1", "p_4", 1, 0, 0), ("q_1", "r_9", 0, 0, 0), ("q_1", "q_2", 0, 199, 199)],
        columns=["first", "second", "quarter_turns", "rows", "columns"])
    marks = [{"first": a, "second": b, "quarter_turns": turns, "of_one_place": one}
             for a, b, turns, one in (("p_3", "q_3", 0, False), ("p_5", "q_1", 0, True),
                                      ("p_4", "q_2", 1, False), ("p_2", "r_9", 0, False),
                                      ("r_9", "q_2", 0, False))]
    found = runner.pairs_of(images, links, marks)
    assert {kind: np.argwhere(np.triu(pairs)).tolist() for kind, pairs in found.items()} == {
        "half": [[0, 1], [1, 5]], "two_lights": [[1, 5]], "less": [[0, 2], [5, 6]],
        "nothing": [[0, 4], [1, 4], [5, 7]], "marks": [[2, 7]]}
    assert all((pairs == pairs.T).all() for pairs in found.values())


@pytest.mark.parametrize("lines, found", [
    (1, [0, 0, 0, 0, 0, 1, 1]), (2, [0, 0, 0, 0, 1, 1, 1]), (3, [1, 1, 0, 1, 1, 1, 1])])
def test_an_image_is_shown_at_the_line_counted_by_hand(monkeypatch, lines, found):
    # the image at 90 has 30 (place 0) nearer than its own at 20, and not the one at 10
    monkeypatch.setattr(runner, "LINES", lines)
    shown = runner.shown(_cosine(ANGLES), PLACES) & _pairs(PLACES)
    assert shown.any(axis=1).tolist() == [bool(k) for k in found]
    order = np.array([5, 2, 0, 6, 4, 1, 3])
    again = runner.shown(_cosine(ANGLES[order]), PLACES[order]) & _pairs(PLACES[order])
    assert again.tolist() == shown[np.ix_(order, order)].tolist()


def test_a_tie_counts_against_the_crop(monkeypatch):
    monkeypatch.setattr(runner, "LINES", 1)
    cosine = np.array([[1.0, 0.5, 0.5], [0.5, 1.0, 0.0], [0.5, 0.0, 1.0]])
    assert runner.shown(cosine, np.array([0, 0, 1]))[:2, :2].tolist() == [[1, 0], [1, 1]]


def test_the_other_images_of_the_place_are_no_rivals_and_no_help(monkeypatch):
    # one at 5 degrees and one at 30, and a stranger between them, or beyond both
    monkeypatch.setattr(runner, "LINES", 1)
    places = np.array([0, 0, 0, 1])
    between = runner.shown(_cosine([0, 30, 5, 10]), places)
    assert between[0, [1, 2]].tolist() == [False, True]
    assert runner.shown(_cosine([0, 30, 5, 40]), places)[0, [1, 2]].tolist() == [True, True]


def test_the_mean_is_taken_over_the_crops_then_the_images_then_the_places():
    asked = np.zeros((6, 6), dtype=bool)
    asked[[0, 0, 1, 3, 4], [1, 2, 0, 4, 3]] = True                  # 2 and 5 ask for none
    value = np.full((6, 6), 9.0)                                    # what is not asked for
    value[[0, 0, 1, 3, 4], [1, 2, 0, 4, 3]] = [1, 0, 0, 1, 0.5]
    places = np.array([4, 4, 4, 1, 1, 0])
    assert runner.by_place(value, asked, places).tolist() == [0.75, 0.25]


def test_the_order_is_taken_over_the_couples_then_the_images_then_the_places():
    """Four crops of one place, of which 0 asks for two near ones and two far ones; a tie does not
    count for the near one. Two other places have one image each that asks for both kinds."""
    near, far = _table(9, (0, 1), (0, 2), (4, 5), (7, 8)), _table(9, (0, 3), (1, 3), (0, 6), (4, 6))
    cosine = np.zeros((9, 9))
    cosine[0, [1, 2, 3, 6]] = [0.9, 0.5, 0.5, 0.3]                   # 3 couples of 4
    cosine[1, [0, 3]], cosine[4, [5, 6]] = [0.1, 0.2], [0.8, 0.7]    # 0 of 1, 1 of 1
    places = np.array([2, 2, 2, 2, 1, 1, 0, 0, 0])
    assert runner.comes_first(cosine, near, far, places).tolist() == [1.0, 0.375]


def test_the_images_are_exchanged_inside_each_class():
    rng = np.random.default_rng(0)
    classes = rng.integers(0, 3, 300)
    mixed = runner.shuffled(classes, rng)
    assert (mixed != np.arange(300)).mean() > 0.9 and sorted(mixed) == list(range(300))
    assert (classes[mixed] == classes).all()


def test_the_count_is_the_one_made_by_hand():
    elsewhere = np.array([0.9, 0.8, 0.7, 0.6, 0.95, 0.5])
    places, classes = np.array(["Q", "Q", "B", "C", "B", "Q"]), np.array([0, 1, 0, 0, 1, 1])

    def count(asked, *other):
        return runner.count(elsewhere, places, classes, 0, asked, *other)

    assert [count(a) for a in (0.65, 0.7, 0.71, 0.6)] == [1 / 2, 1 / 2, 0, 1]
    assert count(0.65, 5) == 1 / 2 and count(0.71, 5) == 0          # a crop of another class
    classes[5] = 0
    assert count(0.65, 5) == 2 / 3 and count(0.71, 5) == 1 / 3      # and one of the same


def test_a_count_at_five_percent_is_rare_whatever_the_mean_of_its_place():
    """Two pairs of the place 1, asked for by each of their images, and one of the place 0."""
    asked, shares = _table(6, (0, 1), (2, 3), (4, 5)), np.zeros((6, 6))
    shares[[0, 1, 2, 3], [1, 0, 3, 2]], shares[4, 5], shares[5, 4] = [.05, .051, .9, .9], .01, .02
    found = runner.read(shares, asked, np.array([1, 1, 1, 1, 0, 0]))
    assert found == {"median": pytest.approx((0.015 + 0.47525) / 2), "rare": (1 + 1 / 4) / 2}


def _made_up(own, seed=0):
    """120 places of three images, and 60 images alone, of six classes: what an image has of its
    class, of its place (``own``) and by itself. The first two images of a place have half of their
    pixels in common, under two lights in one place out of ten; the second and the third, less; the
    first and the third, nothing. Twelve of the images alone have marks in common, two by two."""
    rng = np.random.default_rng(seed)
    places = np.concatenate([np.repeat(np.arange(120), 3), np.arange(120, 180)])
    classes = places % 6

    def directions(n):
        return rng.normal(size=(n, 64)) / 8.0

    X = (directions(6)[classes] + own * directions(180)[places]
         + (1 - own) * directions(len(places)))
    of = range(0, 360, 3)
    pairs = {"half": _table(len(X), *((k, k + 1) for k in of)),
             "two_lights": _table(len(X), *((k, k + 1) for k in of[::10])),
             "less": _table(len(X), *((k + 1, k + 2) for k in of)),
             "nothing": _table(len(X), *((k, k + 2) for k in of)),
             "marks": _table(len(X), *((k, k + 6) for k in range(360, 366)))}
    groups = np.where((places >= 126) & (places < 132), places - 6, places)
    return {"X": X, "places": places * 7 + 3, "groups": groups * 5, "classes": classes,
            "pairs": pairs}


@pytest.fixture
def fewer(monkeypatch):
    """Forty exchanges of the images, enough for a test."""
    monkeypatch.setattr(runner, "SHUFFLES", 40)


def _uneven(seed):
    """Places of one to five images, of three classes of which the first is tight; one place holds
    two classes, whose images look alike. Two images of a place make a pair of any kind, or of
    none; the first two of that place have half of their pixels in common. The places of a class
    make groups of two, but the last ones, and half of the pairs of images between the two places
    have marks in common."""
    rng, other = np.random.default_rng(seed), np.random.default_rng(100 + seed)
    sizes = np.concatenate([rng.permutation(np.repeat([2, 3, 5], [12, 6, 3])), np.ones(24, int)])
    places = np.repeat(np.arange(len(sizes)), sizes)
    classes = places % 3
    spread = np.array([0.3, 0.8, 1.2])[classes][:, None]
    X = (2 * rng.normal(size=(3, 12))[classes]
         + spread * (rng.normal(size=(len(sizes), 12))[places]
                     + 0.7 * rng.normal(size=(len(places), 12))))
    mixed = np.flatnonzero(places == 20)[0]
    classes[mixed] = (classes[mixed] + 1) % 3
    kinds = {kind: [] for kind in ("half", "two_lights", "less", "nothing", "none")}
    groups, marks = np.where(places < 30, places // 6 * 3 + places % 3, places), []
    for i, j in zip(*np.triu_indices(len(X), 1)):
        if places[i] == places[j]:
            kind = rng.choice(list(kinds), p=[.4, .2, .15, .2, .05])
            kind = "half" if (i, j) == (mixed, mixed + 1) else kind
            kinds[kind].append((i, j))
            kinds["half"] += [(i, j)] * (kind == "two_lights")
        elif groups[i] == groups[j] and other.random() < 0.5:
            marks.append((i, j))
    return {"X": X, "places": places * 7 + 3, "groups": groups * 5, "classes": classes,
            "pairs": {kind: _table(len(X), *pairs)
                      for kind, pairs in {**kinds, "marks": marks}.items()}}


def _in_the_plans_words(X, places, groups, classes, pairs, names):
    """The readings of the plan, one number at a time."""
    n, unit = range(len(X)), X / np.sqrt((X ** 2).sum(axis=1))[:, None]
    cosine = [[round(float(unit[i] @ unit[j]), 6) for j in n] for i in n]
    elsewhere = [max(cosine[i][k] for k in n if places[k] != places[i]) for i in n]

    def is_found(i, j, of=n, units=places):
        """Whether j, alone left of its place or of its group, is among the first lines of i."""
        before = {units[k] for k in n if units[k] != units[i]
                  and cosine[of[i]][of[k]] >= cosine[of[i]][of[j]]}
        return len(before) < runner.LINES

    def share(i, asked, own=()):
        others = [elsewhere[k] >= asked for k in n if places[k] != places[i]
                  and classes[k] == classes[i]] + [True for j in own if classes[j] == classes[i]]
        return sum(others) / len(others)

    def by_place(value, kind, of=n, units=places):
        out = {}
        for i in of:
            crops = [j for j in n if pairs[kind][i][j]]
            if crops:
                out.setdefault(units[i], []).append(np.mean([value(i, j) for j in crops]))
        return {p: np.mean(values) for p, values in out.items()}

    def interval(values):
        rows = np.random.default_rng(runner.SEED).integers(
            0, len(values), (runner.DRAWS, len(values)))
        means = [np.mean([values[k] for k in row]) for row in rows]
        return [np.percentile(means, q) for q in (2.5, 97.5)]

    def again(kind, units=places, called="places"):
        found = [f for _, f in sorted(by_place(
            lambda i, j: is_found(i, j, units=units), kind, units=units).items())]
        asked = [(i, j) for i in n for j in range(i) if pairs[kind][i][j]]
        return {"pairs": len(asked), "images": len({i for pair in asked for i in pair}),
                called: len(found), "found": np.mean(found), "interval": interval(found)}

    def beside(i, j):
        return share(i, cosine[i][j], [j])

    def counts(of=n):
        return {f"count_beside_the_{name}": {
            "median": np.median(list(by_place(value, "half", of).values())),
            "rare": np.mean(list(by_place(
                lambda i, j: value(i, j) <= 0.05, "half", of).values()))}
            for name, value in (("other_crop", beside),
                                ("first_line_without_it", lambda i, j: share(i, elsewhere[i])))}

    def in_order():
        """In one photograph, how often a crop with half in common is before one with nothing."""
        out = {}
        for i in n:
            near = [j for j in n if pairs["half"][i][j] and not pairs["two_lights"][i][j]]
            couples = [(j, k) for j in near for k in n if pairs["nothing"][i][k]]
            if couples:
                out.setdefault(places[i], []).append(
                    np.mean([cosine[i][j] > cosine[i][k] for j, k in couples]))
        first = [np.mean(values) for values in out.values()]
        return {"images": sum(map(len, out.values())), "places": len(first),
                "half_in_common_comes_first": np.mean(first), "interval": interval(first)}

    rng = np.random.default_rng(runner.SEED)
    chance = [np.mean(list(by_place(
        lambda i, j, of=runner.shuffled(classes, rng): is_found(i, j, of), "half").values()))
        for _ in range(runner.SHUFFLES)]
    by_class, each = {}, []
    for c, name in enumerate(names):
        mine = [i for i in n if classes[i] == c]
        found, its = (by_place(value, "half", mine) for value in (is_found, beside))
        by_class[name] = {"places": len(found), "found": np.mean(list(found.values())),
                          **counts(mine)}
        each += [{"place": str(p), "class": name, "found": found[p], "count": its[p],
                  "images": sum(any(pairs["half"][i][j] for j in n) for i in mine
                                if places[i] == p)} for p in found]
    return {**again("half"), "nothing_in_common": again("nothing"),
            "two_lights": again("two_lights"), "less_than_half_in_common": again("less"),
            "marks_on_two_steels": again("marks", groups, "groups"),
            "within_one_photograph": in_order(),
            "by_chance": {"mean": np.mean(chance), "95th_percentile": np.percentile(chance, 95)},
            **counts(), "by_class": by_class, "each_place": each}


def _approx(part):
    """The same, to the rounding of the summary's numbers."""
    if isinstance(part, dict):
        return {name: _approx(held) for name, held in part.items()}
    if isinstance(part, list):
        return [_approx(held) for held in part]
    return part if isinstance(part, (str, int)) else pytest.approx(float(part), abs=1e-6)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_measure_is_what_the_plan_says(monkeypatch, seed):
    monkeypatch.setattr(runner, "SHUFFLES", 7)
    monkeypatch.setattr(runner, "DRAWS", 200)
    monkeypatch.setattr(runner, "LINES", 2)
    of = _uneven(seed)
    found = runner.measure(**of, names=CLASSES[:3])
    assert found == _approx(_in_the_plans_words(**of, names=CLASSES[:3]))
    assert 0 < found["found"] < 1 and found["interval"][0] < found["interval"][1]
    assert len({of["found"] for of in found["by_class"].values()}) == 3
    assert len(found["each_place"]) == found["places"] + 1                # one is of two classes
    order = found["within_one_photograph"]
    assert 2 < order["places"] < min(found["places"], found["nothing_in_common"]["places"])
    assert 0 < order["half_in_common_comes_first"] < 1 and order["images"] > order["places"]
    marks = found["marks_on_two_steels"]
    assert 0 < marks["found"] < 1 and marks["images"] > marks["groups"] > 5


def test_what_the_images_share_beyond_their_class_decides_the_result(fewer):
    much, some, nothing = (runner.measure(**_made_up(own), names=CLASSES) for own in (0.8, 0.4, 0))
    assert (much["pairs"], much["images"], much["places"]) == (120, 240, 120)
    assert much["found"] == 1.0 and much["interval"] == [1.0, 1.0]
    beside, usual = (much[f"count_beside_the_{k}"] for k in ("other_crop", "first_line_without_it"))
    assert beside["median"] < 0.05 and beside["rare"] > 0.95 and 0.4 < usual["median"] < 0.6
    assert 0.45 < some["found"] < 0.8
    assert 0.08 < some["interval"][1] - some["interval"][0] < 0.25
    chance = nothing["by_chance"]
    assert abs(nothing["found"] - chance["mean"]) < 0.06
    assert abs(some["by_chance"]["mean"] - chance["mean"]) < 0.03


def test_the_crops_that_have_less_than_half_in_common_are_read_apart(fewer):
    of = _made_up(0.8)
    of["X"][2:360:3] = np.random.default_rng(5).normal(size=(120, 64))     # the third images
    found = runner.measure(**of, names=CLASSES)
    apart = found["less_than_half_in_common"]
    assert found["found"] == 1.0 and apart["found"] < 0.2
    assert (apart["pairs"], apart["images"], apart["places"]) == (120, 240, 120)


def test_the_marks_in_common_on_two_steels_are_read_apart(fewer):
    """The rest of the group is left out, as the rest of a place is. The rule does not read it."""
    of = _made_up(0.8)
    found = runner.measure(**of, names=CLASSES)
    few = found["marks_on_two_steels"]
    assert (few["pairs"], few["images"], few["groups"]) == (6, 12, 6) and few["found"] < 0.5
    of["X"][366:372] = of["X"][360:366] + 0.1 * of["X"][:6]
    again = runner.measure(**of, names=CLASSES)
    assert again["marks_on_two_steels"]["found"] == 1.0 and again["found"] == found["found"]
    assert runner.to_be_merged(again) is runner.to_be_merged(found)


def test_a_list_that_finds_the_photograph_and_not_the_place_is_seen(fewer):
    # the third image of a place shares no pixel with the first one, and is as near as the second
    of = _made_up(0.8)
    found = runner.measure(**of, names=CLASSES)
    order = found["within_one_photograph"]
    assert found["found"] == found["nothing_in_common"]["found"] == 1.0
    assert order["interval"][0] < 0.5 < order["interval"][1] and not runner.to_be_merged(found)
    # the second image is now a little nearer: both are still found, and the order says it
    X = of["X"]
    X[1:360:3] += 0.3 * (X[0:360:3] - X[1:360:3])
    found = runner.measure(**of, names=CLASSES)
    assert found["found"] == found["nothing_in_common"]["found"] == 1.0
    assert found["within_one_photograph"]["interval"][0] > 0.6 and runner.to_be_merged(found)


def test_the_order_is_read_where_one_photograph_holds_both_kinds(fewer):
    of = _made_up(0.8)
    pairs = of["pairs"]
    pairs["half"][:90], pairs["half"][:, :90] = False, False              # 30 places without
    pairs["two_lights"][:90], pairs["two_lights"][:, :90] = False, False
    pairs["nothing"][300:], pairs["nothing"][:, 300:] = False, False      # 20 others without
    found = runner.measure(**of, names=CLASSES)
    assert found["places"] == 90 and found["nothing_in_common"]["places"] == 100
    order = found["within_one_photograph"]                    # 7 of the 70 are under two lights
    assert (order["places"], order["images"]) == (63, 63)


def test_two_cosines_equal_to_six_decimals_are_a_tie(fewer, monkeypatch):
    # a stranger is as far from the first image as the second is, but for a billionth
    monkeypatch.setattr(runner, "LINES", 1)
    angles = np.radians([0, 30, 90, -30.0000001])
    pairs = {"half": _table(4, (0, 1), (0, 2)), "two_lights": _table(4, (0, 2)),
             "less": _table(4, (1, 2)), "nothing": _table(4, (1, 2)), "marks": _table(4, (0, 3))}
    found = runner.measure(np.stack([np.cos(angles), np.sin(angles)], axis=1), np.array(
        [5, 5, 5, 8]), np.ones(4, int), np.zeros(4, int), pairs, ["a"])
    assert found["each_place"] == [
        {"place": "5", "class": "a", "images": 3, "found": 0.666667, "count": 1.0}]


def test_the_length_of_a_vector_changes_nothing(fewer):
    of = _made_up(0.4)
    lengths = np.random.default_rng(1).uniform(0.1, 9.0, (len(of["X"]), 1))
    assert runner.measure(**{**of, "X": of["X"] * lengths}, names=CLASSES) == \
        runner.measure(**of, names=CLASSES)


# -- the run ---------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def frames():
    return manifest.read()


@pytest.fixture(scope="module")
def pool(frames):
    """The pool of the manifest, with vectors drawn for this test: that of an image is for the most
    part that of its place, and a little that of where it lies there."""
    images = frames["images"]
    images = images[images["subset"] == "pool"].sort_values("image_id")
    listed = runner.listed(frames, images["image_id"])
    rng = np.random.default_rng(3)
    unit = np.unique(listed["place"], return_inverse=True)[1]
    where = np.floor(listed[["row", "column"]].to_numpy() / 200) + 9 * unit[:, None]
    where = np.unique(where, axis=0, return_inverse=True)[1].ravel()
    X = (rng.normal(size=(unit.max() + 1, 32))[unit] + rng.normal(size=(where.max() + 1, 32))[where]
         + 0.1 * rng.normal(size=(len(images), 32)))
    return {"X": X.astype(np.float32), "y": np.unique(images["class_name"], return_inverse=True)[1],
            "groups": images["group"].to_numpy(), "image_id": images["image_id"].to_numpy()}


@pytest.fixture(scope="module")
def pairs(frames, pool):
    with open(registered_run.path_of(runner.MARKS), encoding="utf-8") as fh:
        marks = json.load(fh)["marks_alone"]["pairs"]
    return runner.pairs_of(runner.listed(frames, pool["image_id"]),
                           pd.read_csv(registered_run.path_of(runner.LINKS)), marks)


#: What the pilot of H6 says that it read, with the same keys.
READ = {"cache": {"file": "invented"}, "images": {"count": 1800, "sha256": "of the folder"},
        "manifest_source_version": "invented"}


@pytest.fixture
def wired(frames, pool, monkeypatch, tmp_path):
    """The runner reading these vectors; the plan is said to be pushed, and what is written goes to
    ``tmp_path``."""
    path_of = registered_run.path_of
    monkeypatch.setattr(registered_run, "path_of", lambda name: (
        str(tmp_path / name) if name == "summary.json" else path_of(name)))
    monkeypatch.setattr(runner, "SUMMARY_FILE", "summary.json")
    monkeypatch.setattr(runner, "LISTS", {
        name: registered_run.sha256_file(path_of(name)) for name in runner.LISTS})
    monkeypatch.setattr(registered_run, "check_environment", lambda names: {n: "1" for n in names})
    monkeypatch.setattr(registered_run.Registration, "committed_and_pushed",
                        lambda self: {"commit": "abc"})
    monkeypatch.setattr(runner.h6pilot, "load_pool", lambda root: (
        CLASSES, pool, None, frames, dict(READ)))
    return tmp_path / "summary.json"


def _args(check=False):
    return argparse.Namespace(neu_root=None, check=check)


def test_a_run_writes_what_it_read_and_what_the_rule_says(wired, fewer, frames, pool, pairs):
    runner.run(_args())
    written = json.loads(wired.read_text("utf-8"))
    found = written["measure"]
    places, groups = (runner.listed(frames, pool["image_id"])[k].to_numpy()
                      for k in ("place", "group"))
    assert found == json.loads(json.dumps(
        runner.measure(pool["X"], places, groups, pool["y"], pairs, CLASSES)))
    assert found["found"] > 0.9 and written["the_option_is_merged"] is True
    folder = os.path.join(runner.HERE, "steeldefect_simulator", "manifest")
    assert written["read"] == {**READ, "manifest_files": {
        name: registered_run.sha256_file(os.path.join(folder, name))
        for name in os.listdir(folder) if name.endswith(".csv")}}
    assert written["protocol"] == {"file": runner.PLAN.protocol,
                                   "sha256": runner.PLAN.protocol_sha256()}
    assert written["environment_locked"] == {
        n: "1" for n in ("numpy", "scipy", "scikit-learn", "pandas", "threadpoolctl")}
    assert {runner.IMAGES, runner.LINKS, runner.MARKS, "steeldefect_decision/alike.py",
            "experiments/neu/run_look_alikes_neu.py"} <= set(runner.PLAN.code)
    assert set(written["code"]["files"]) == set(runner.PLAN.code) <= {
        *written["modules"], "requirements-lock.txt", *runner.LISTS}
    with pytest.raises(registered_run.Stop, match="an earlier run left it"):
        runner.run(_args())


def _found(share, least=0.6):
    """What the rule reads of a measure."""
    return {"found": share, "within_one_photograph": {"interval": [least, 0.9]}}


@pytest.mark.parametrize("found, merged", [
    (_found(0.7999), False), (_found(0.80), True), (_found(0.99, 0.5), False),
    (_found(0.99, 0.49), False), (_found(0.80, 0.501), True)])
def test_the_option_is_merged_from_80_percent_on_if_the_place_counts(
        wired, monkeypatch, found, merged):
    monkeypatch.setattr(runner, "measure", lambda *_: found)
    assert runner.run(_args())["the_option_is_merged"] is merged


def test_the_command_leaves_the_places_to_the_summary(wired, monkeypatch, capsys):
    found = {**_found(0.9), "each_place": [1, 2]}
    monkeypatch.setattr(runner, "measure", lambda *_: found)
    assert runner.main([]) == 0 and json.loads(capsys.readouterr().out) == _found(0.9)
    assert json.loads(wired.read_text("utf-8"))["measure"] == found
    assert runner.main(["--check"]) == 0
    assert json.loads(capsys.readouterr().out)["pool_images"] == 1080


def test_the_checks_compare_no_vector(wired, monkeypatch, pairs):
    monkeypatch.setattr(runner, "measure", lambda *_: pytest.fail("compared the vectors"))
    monkeypatch.setattr(registered_run.Registration, "committed_and_pushed",
                        lambda self: pytest.fail("asked git"))
    checked = runner.run(_args(check=True))
    assert checked["pool_images"] == 1080 and checked["images"] == READ["images"]
    assert checked["pairs"] == {kind: int(np.triu(asked).sum()) for kind, asked in pairs.items()}
    assert not wired.exists()


def test_nothing_is_compared_before_the_plan_is_pushed(wired, monkeypatch):
    def refuse(self):
        raise registered_run.Stop("push the commit before the run")

    monkeypatch.setattr(registered_run.Registration, "committed_and_pushed", refuse)
    monkeypatch.setattr(runner, "measure", lambda *_: pytest.fail("compared the vectors"))
    with pytest.raises(SystemExit, match="stopped: push the commit before the run"):
        runner.main([])
    assert not wired.exists()


@pytest.mark.parametrize("name", [runner.IMAGES, runner.LINKS, runner.MARKS])
def test_other_lists_than_those_of_the_plan_stop_the_run(wired, monkeypatch, name):
    monkeypatch.setitem(runner.LISTS, name, "another digest")
    monkeypatch.setattr(runner, "measure", lambda *_: pytest.fail("compared the vectors"))
    for asked in ([], ["--check"]):
        with pytest.raises(SystemExit, match="the lists are not those whose numbers the plan"):
            runner.main(asked)
    assert not wired.exists()


@pytest.mark.parametrize("of, name", [
    (registered_run.Registration, "protocol_sha256"), (registered_run, "sha256_file")])
def test_a_change_during_the_run_voids_it(wired, monkeypatch, of, name):
    def measure(*_):
        monkeypatch.setattr(of, name, lambda _: "b")
        return _found(1.0)

    monkeypatch.setattr(runner, "measure", measure)
    with pytest.raises(SystemExit, match="changed during the run: it is void"):
        runner.main([])
    assert not wired.exists()


def test_each_image_is_read_with_its_own_place(frames, pool):
    images = pool["image_id"][::-7]
    rows = runner.listed(frames, images)
    files = dict(zip(frames["images"]["image_id"], frames["images"]["file"]))
    assert rows["file"].tolist() == [files[name] for name in images]
    with open(registered_run.path_of(runner.IMAGES), encoding="utf-8", newline="") as fh:
        place = {row["file"]: row["place"] for row in csv.DictReader(fh)}
    assert rows["place"].tolist() == [place[file] for file in rows["file"]]


def _links_of_all_the_images():
    """Every link of the second list: its two images, whether they have half of their pixels in
    common, and whether one is turned."""
    links = pd.read_csv(registered_run.path_of(runner.LINKS))
    half = (1 - links["rows"].abs() / 200) * (1 - links["columns"].abs() / 200) >= 0.5
    return list(zip(links["first"], links["second"], half, links["quarter_turns"] != 0))


def _what_the_limits_quote(frames, listed, pairs):
    """The numbers that the plan gives on images outside the pool, and on the simulated coils."""
    images = frames["images"]
    stem = [os.path.splitext(os.path.basename(name))[0] for name in images["file"]]
    subset, of_class = dict(zip(stem, images["subset"])), dict(zip(stem, images["class_name"]))
    links = _links_of_all_the_images()
    turned = [of_class[a] for a, b, half, is_so in links
              if is_so and half and subset[a] == subset[b] == "pool"]
    # the places that hold together without the images outside the pool
    label = {name: name for name in stem}
    for a, b, _, _ in links:
        if subset[a] == subset[b] == "pool" and label[a] != label[b]:
            old, new = label[a], label[b]
            label.update({name: new for name, of in label.items() if of == old})
    parts = {}
    for file, place in zip(listed["file"], listed["place"]):
        parts.setdefault(place, set()).add(label[os.path.splitext(os.path.basename(file))[0]])
    layout = frames["layouts"]
    layout = layout[layout["layout_alpha"] == 1].set_index("image_id")["coil_id"]
    coil = {name: layout[i] for name, i, of in zip(stem, images["image_id"], images["subset"])
            if of != "test"}
    away = [(a, b) for a, b, _, _ in links if a in coil and b in coil and coil[a] != coil[b]]
    at = {os.path.splitext(os.path.basename(name))[0]: k for k, name in enumerate(listed["file"])}
    lights = [pairs["two_lights"][at[a], at[b]] for a, b in away
              if a in at and b in at and pairs["half"][at[a], at[b]]]
    return {"turned": turned, "through_others": sum(len(of) > 1 for of in parts.values()),
            "of_one_class": sum(half and of_class[a] == of_class[b] for a, b, half, _ in links),
            "defects": len(coil), "seen_elsewhere": len({name for pair in away for name in pair}),
            "on_two_coils_under_two_lights": lights}


def test_the_plan_holds_the_numbers_of_the_code_and_of_the_lists(frames, pool, pairs):
    if any(registered_run.sha256_file(registered_run.path_of(name)) != digest
           for name, digest in runner.LISTS.items()):
        pytest.skip("the lists were corrected since: the plan gives the numbers of its own")
    with open(registered_run.path_of(runner.PLAN.protocol), encoding="utf-8") as fh:
        plan = " ".join(fh.read().split(runner.PLAN.mark)[0].split())
    assert (runner.LINES, runner.LEAST, runner.HALF, runner.RARE) == (5, 0.80, 0.5, 0.05)
    assert (runner.SHUFFLES, runner.DRAWS, runner.SEED) == (200, 2000, 2026)
    listed = runner.listed(frames, pool["image_id"])
    place, name = listed["place"].to_numpy(), listed["name"].to_numpy()
    size = np.unique(place, return_counts=True)[1]
    asks = {kind: asked.any(axis=1) for kind, asked in pairs.items()}
    of = np.unique(place[asks["half"]], return_counts=True)[1]
    several, many = of[(of > 2) & (of < 24)], of[of >= 24]
    order = (pairs["half"] & ~pairs["two_lights"]).any(axis=1) & asks["nothing"]
    ordered = len(set(place[order]))
    quoted = _what_the_limits_quote(frames, listed, pairs)
    lit = runner.by_place(~pairs["two_lights"], pairs["half"], np.unique(
        place, return_inverse=True)[1])
    assert quoted["on_two_coils_under_two_lights"] and all(quoted["on_two_coils_under_two_lights"])
    with open(registered_run.path_of("results/strips/outputs_strip_sets_summary.json"),
              encoding="utf-8") as fh:
        roll = json.load(fh)["sets"]["x_sdd"]["names"]["finishing roll printing"]
    by_class = {c: len(set(place[asks["half"] & (name == c)])) for c in set(name)}
    number = dict(enumerate(
        "none one two three four five six seven eight nine ten eleven twelve".split()))

    def told(kind):
        return (f"{int(np.triu(pairs[kind]).sum()):,} pairs, of {asks[kind].sum()} images in "
                f"{len(set(place[asks[kind]]))} places")

    rarest = sorted(by_class, key=lambda c: (by_class[c], c))[:2]
    turned = " and ".join(f"{quoted['turned'].count(c)} of {c}" for c in sorted(
        set(quoted["turned"]), key=quoted["turned"].count, reverse=True))
    two_lights = int(np.triu(pairs["two_lights"]).sum())
    several_lights = number[len(set(place[asks["two_lights"]]))]
    less = told("less").replace(" pairs, of", " linked pairs with less than half in common, of")
    marks, of_marks = int(np.triu(pairs["marks"]).sum()), listed[asks["marks"]]
    assert (of_marks["group"].value_counts() > 1).all() and marks > of_marks["group"].nunique()
    for says in (
            f"the pool's {len(listed):,} images", f"`{runner.IMAGES}` and `{runner.LINKS}`",
            f"the summary of the search that made them, `{runner.MARKS}`",
            f"made from all 1,800 images, and {quoted['through_others']} of the {len(size)} places "
            f"are joined only through images outside the pool",
            f"The pool shows {len(size)} places, {(size == 1).sum()} of them in one image and the "
            f"others in up to {size.max()}.",
            f"under a camera: {told('half')}. {(of == 2).sum()} of these places hold two such "
            f"images, {len(several)} from 3 to {several.max()}, and {number[len(many)]} from "
            f"{many.min()} to {many.max()}.",
            "Crazing is in {crazing} of them,".format(**by_class),
            *(f"{c} in {n}" for c, n in by_class.items() if c != "crazing"),
            f"In {two_lights} of the pairs, in {several_lights} places, the two crops come from "
            f"two photographs", f"Each of the {asks['half'].sum()} images asks for each crop",
            f"The {len(quoted['turned'])} turned pairs with as much in common, {turned}, are left "
            f"out.", f"hold {quoted['of_one_class']} pairs of one class with at least half in",
            "among the first five lines", f"averaged over the {len(of)} places",
            f"{runner.DRAWS:,} draws of the {len(of)} places", f"{runner.SHUFFLES} exchanges",
            f"that share no pixel: {told('nothing')}.",
            f"for each of the {order.sum()} images that ask for both kinds there",
            f"then over the {ordered} places, with its 95% interval by {runner.DRAWS:,} draws of "
            f"these {ordered} places",
            f"The same share for the {two_lights} pairs that come from two photographs",
            f"{several_lights} places prove little", f"For the {less}.", "at 5% or less",
            f"In the pool they are {marks}, of {len(of_marks)} images of "
            f"{' and '.join(sorted(set(of_marks['name'])))}.",
            f"for the {marks} pairs with marks in common on two steels: there the rest of the "
            f"group is left out, a line is a group, and the average is over "
            f"{number[of_marks['group'].nunique()]} groups",
            f"the {marks} pairs with marks on two steels are too few",
            f"the median over the {len(of)} places", "the first number is 80% or more;",
            f"over the {ordered} places of the order, the crop with at least half in common comes "
            f"first more often than not: the interval of that share is above one half.",
            f"({rarest[0]} and {rarest[1]} are {by_class[rarest[0]] + by_class[rarest[1]]} of the "
            f"{len(of)} places)",
            f"In {(lit == 1).sum()} of the {len(of)} places every pair is in one light",
            f"none of the {two_lights} pairs under two lights would have a first number of "
            f"{100 * lit.mean():.0f}%", f"the share of these {two_lights} goes beside it",
            f"X-SDD holds a nearer test, {roll['pairs_with_one_mark']:,} pairs of files",
            f"here the {len(size) - 1} other places compete",
            f"compares {quoted['defects']:,} defects, against {len(listed):,} images here, and "
            f"{quoted['seen_elsewhere']} of them show steel",
            f"the {len(of)} places are not spread evenly",
            f"There is one run, and its draws come from the seed {runner.SEED}."):
        assert says in plan, says


# -- the one run -----------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def tracked():
    with open(registered_run.path_of(runner.SUMMARY_FILE), encoding="utf-8") as fh:
        return json.load(fh)


def _text(name):
    with open(registered_run.path_of(name), encoding="utf-8") as fh:
        return " ".join(fh.read().split())


def _pct(share):
    return f"{100 * share:.1f}%"


def test_the_one_run_follows_the_plan_and_the_code_that_is_kept(tracked):
    assert tracked["protocol"] == {"file": runner.PLAN.protocol,
                                   "sha256": runner.PLAN.protocol_sha256()}
    for name in ("experiments/neu/run_look_alikes_neu.py", "steeldefect_decision/alike.py"):
        now = registered_run.sha256_file(registered_run.path_of(name))
        assert tracked["code"]["files"][name] == now, f"{name} changed since the run"
    assert tracked["the_option_is_merged"] is runner.to_be_merged(tracked["measure"]) is False


def test_the_results_of_the_plan_are_those_of_the_summary(tracked):
    def counts(of):
        return [_pct(of[f"count_beside_the_{which}"][k])
                for which in ("other_crop", "first_line_without_it") for k in ("median", "rare")]

    found, results = tracked["measure"], _text(runner.PLAN.protocol).split("## Results")[1]
    for title, of, key, over in (
            ("Found again", found, "found", "averaged over the {places} places; "
             f"{_pct(found['two_lights']['found'])} for the pairs under two lights (4)."),
            ("The photograph alone", found["nothing_in_common"], "found", "over {places} places"),
            ("The order", found["within_one_photograph"], "half_in_common_comes_first",
             "averaged over {places} places"),
            ("Two lights", found["two_lights"], "found",
             "for the {pairs} pairs of two photographs, averaged over {places} places"),
            ("Less in common", found["less_than_half_in_common"], "found",
             "averaged over {places} places"),
            ("Marks on two steels", found["marks_on_two_steels"], "found",
             "for {pairs} pairs, averaged over {groups} groups")):
        low, high = of["interval"]
        said = f"**{title}: {_pct(of[key])}** [{_pct(low)}, {_pct(high)}]"
        assert results.count(said) == 1, said
        assert over.format(**of) in results.split(said)[1].split("**")[0], title
    chance = found["by_chance"]
    assert (f"**By chance: {_pct(chance['mean'])}** on average over the {runner.SHUFFLES} "
            f"exchanges, {_pct(chance['95th_percentile'])} at their 95th percentile.") in results
    median, rare, usual, usually_rare = counts(found)
    assert (f"Beside the other crop, c / M is {median} at the median, and at 5% or less {rare} of "
            f"the time. Beside the first line without it, {usual} at the median, and at 5% or less "
            f"{usually_rare} of the time.") in results
    for name, of in (("all", found), *found["by_class"].items()):
        assert " | ".join([f"| {name}", str(of["places"]), _pct(of["found"]), *counts(of)]
                          ) + " |" in results, name
    assert f"at commit `{tracked['code']['commit'][:7]}`" in results
    assert f"**The rule.** {_pct(found['found'])} is below 80%" in results
    low, high = found["interval"]
    assert low < runner.LEAST < high and "The interval of the first number holds 80%" in results
    assert found["within_one_photograph"]["interval"][0] > 0.5
    assert ("and the interval of the order is above one half. Both were asked for: the option is "
            "not merged.") in results


def test_the_pages_that_name_the_list_say_what_the_run_found(tracked):
    found = tracked["measure"]
    lights, chance = found["two_lights"], found["by_chance"]["mean"]
    places = {7: "seven"}[lights["places"]]
    for page, says in (
            ("README.md",
             f"Asked about one of two crops that share at least half of their pixels, it had the "
             f"other among its first five lines {_pct(found['found'])} of the time, averaged over "
             f"{found['places']} places ({_pct(lights['found'])} under two lights, over {places} "
             f"places). Its rule, set before the run, asked for {100 * runner.LEAST:.0f}%"),
            ("docs/inspection-loop.md",
             f"Of two crops that share at least half of their pixels, had one lain on another "
             f"coil, the list would have shown it among its first five lines "
             f"{_pct(found['found'])} of the time, averaged over {found['places']} places, against "
             f"{_pct(chance)} when the images of a class are exchanged at random. The "
             f"{lights['pairs']} pairs taken under two lights are the nearest to the case of two "
             f"coils: their share, averaged over {places} places, is {_pct(lights['found'])}. The "
             f"rule, set before the run, asked for {100 * runner.LEAST:.0f}%: the option was left "
             f"out."),
            ("docs/protocols/README.md",
             "the plan's rule is not met: the list is left out of the case file")):
        assert says in _text(page), page
