"""The experiment on outside images (experiments/strips/run_outside_names.py): the units from small
lists, the readings on tables made by hand, the pilot on small worlds, and the whole run on small
sets of images made here, with the backbone of the CI."""
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd
import pytest
from PIL import Image

import run_outside_names as runner
from steeldefect_perception import invented, outside, photographs, strips
from steeldefect_perception.backbones import FakeBackbone
from steeldefect_perception.outside import D
from steeldefect_perception.strips import Box

SCALE, SCRATCH, SLAG, LINEAR, INCLUSIONS, PITS = (cell.unseen for cell in runner.CELLS)
NAMED, NO_LABEL = runner.NAMED, outside.NO_LABEL


# -- the units -------------------------------------------------------------------------------------

def test_the_first_file_of_each_group_stands_for_it():
    rows = [{"file": f, "name": n, "group": g} for f, n, g in (
        ("a1", "a", "1"), ("a2", "a", "1"), ("a3", "a", "2"), ("b1", "b", "2"), ("b2", "b", "3"))]
    assert [r["file"] for r in runner.first_of_each(rows, "group", lambda r: True)] == ["a1", "b2"]
    # the names of a group are those of all its files, taken or not
    assert [r["file"] for r in runner.first_of_each(
        rows, "group", lambda r: r["file"] not in ("a1", "b1"))] == ["a2", "b2"]
    asked = []
    runner.first_of_each(rows, "group", lambda r: asked.append(r["file"]) or r["file"] != "a1")
    assert asked == ["a1", "a2", "a3", "b2"]          # no file is read once its group has its unit


def test_no_image_of_the_test_is_a_unit():
    rows = [{"file": f, "name": "pits", "group": g} for f, g in (
        ("1", "x"), ("2", "x"), ("3", "y"), ("4", "z"))]
    split = [{"file": f, "subset": s} for f, s in (("1", "test"), ("2", "pool"), ("3", "ab_slice"),
                                                   ("4", "test"))]
    assert runner.neu_units(rows, split) == [runner.Unit("neu_det", "pits", "2", "x"),
                                             runner.Unit("neu_det", "pits", "3", "y")]


def test_ten_numbers_are_a_block_and_a_group_joins_two():
    """The numbers 8 and 31 show one place: their tens go together, with the units of both."""
    files = [("ash", n, g) for n, g in ((1, 1), (8, 8), (9, 9), (12, 12), (31, 8), (35, 35),
                                        (40, 40))] + [("rust", 3, 103), ("rust", 33, 133)]
    rows = [{"file": f"{name}/{n}.jpg", "name": name, "group": str(g)} for name, n, g in files]
    of = {u.file: u.block for u in runner.x_sdd_units(rows)}
    assert of == {"ash/1.jpg": "ash 0", "ash/8.jpg": "ash 0", "ash/9.jpg": "ash 0",
                  "ash/12.jpg": "ash 10", "ash/35.jpg": "ash 0", "ash/40.jpg": "ash 40",
                  "rust/3.jpg": "rust 0", "rust/33.jpg": "rust 30"}


def _box(name, x0, x1, y0=0.0, y1=10.0):
    return Box(name, x0, y0, x1, y1)


@pytest.mark.parametrize("boxes, dark, column", [
    ([_box("pits", 200, 210)], (), 81),                                      # around its middle
    ([_box("pits", 10, 20)], (), 0), ([_box("pits", 380, 390)], (), 152),    # inside the image
    ([_box("pits", 10, 20)], range(30), 30),                                 # and inside the strip
    ([_box("pits", 380, 390)], range(370, 400), 122),
    ([_box("pits", 10, 20), _box("pits", 200, 212)], (), 82),                # the largest one
    ([_box("pits", 200, 210), _box("dents", 0, 9)], (), -1),                 # one name alone
    ([_box("dents", 200, 210)], (), -1), ([], (), -1),
    ([_box("pits", 200, 210)], range(152), 152), ([_box("pits", 200, 210)], range(153), -1),
    ([_box("pits", 200, 210)], range(400), -1)])
def test_the_window_is_around_the_largest_box_and_inside_the_strip(boxes, dark, column):
    grey = np.full((128, 400), 120, np.uint8)
    grey[:, list(dark)] = 0
    assert runner.window(grey, boxes, "pits") == column
    if column >= 0:
        assert (grey[:, column:column + runner.WINDOW] > 0).all()


def test_the_first_file_that_gives_a_window_stands_for_its_group(tmp_path):
    """Files of CR7-DET, whose real rows are the last ones: what is on the others does not count."""
    (tmp_path / "image").mkdir()
    (tmp_path / "label").mkdir()

    def file(number, name, group, dark=0, others=(), rows=128):
        """A box of ``name`` at the middle of the real rows; of ``others``, (name, row)."""
        grey = np.full((400, 400), 120, np.uint8)
        grey[:, :dark] = 0
        Image.fromarray(grey).save(tmp_path / "image" / f"{number}.png")
        boxes = [(name, 336), *others]
        (tmp_path / "label" / f"{number}.txt").write_text("".join(
            f"{strips.CR7_DET.names.index(of)} 0.5 {row / 400} 0.1 0.05\n" for of, row in boxes))
        return {"file": f"image/{number}.png", "name": name, "group": group,
                "first_real_row": str(400 - rows), "real_rows": str(rows)}

    rows = [file(1, "pits", "a", rows=100), file(2, "pits", "a", others=[("inclusions", 300)]),
            file(3, "pits", "a", dark=153), file(4, "pits", "a", others=[("inclusions", 100)]),
            file(5, "pits", "a"), file(6, "linear", "b", dark=200), file(7, "dents", "c"),
            file(8, "macular", "d", dark=100)]
    assert runner.cr7_det_units(rows, tmp_path) == [
        runner.Unit("cr7_det", "pits", "image/4.png", "a", "76"),
        runner.Unit("cr7_det", "macular", "image/8.png", "d", "100")]


def test_a_half_must_hold_four_blocks_of_the_unseen_defect():
    units = [runner.Unit(cell.line, cell.unseen, f"{i}", f"{i // 2}")
             for cell in runner.CELLS for i in range(16)]
    runner.enough_blocks(units)
    with pytest.raises(runner.Stop, match=f"{SCRATCH}: 3 blocks in a half, 4 are asked for"):
        runner.enough_blocks([u for u in units if (u.name, u.block) != (SCRATCH, "7")])


def test_the_committed_list_is_the_one_of_the_sets_lists():
    """But for the units of CR7-DET, whose windows need the images: the run compares them."""
    units = runner.listed_units()
    runner.enough_blocks(units)
    neu = runner.neu_units(runner.read_list(f"{runner.LISTS}/neu_det.csv"),
                           runner.read_list(runner.SPLIT))
    x_sdd = [u for u in runner.x_sdd_units(runner.read_list(f"{runner.LISTS}/x_sdd.csv"))
             if u.name not in runner.LEFT_OUT["x_sdd"]]
    assert units[:len(neu) + len(x_sdd)] == neu + x_sdd
    rows = {r["file"]: r for r in runner.read_list(f"{runner.LISTS}/cr7_det.csv")}
    rest = units[len(neu) + len(x_sdd):]
    assert {u.set for u in rest} == {"cr7_det"} and len({u.block for u in rest}) == len(rest)
    for u in rest:
        assert (rows[u.file]["name"], rows[u.file]["group"], rows[u.file]["real_rows"]) == (
            u.name, u.block, "128") and 0 <= int(u.column) <= 400 - runner.WINDOW


def test_every_name_that_a_strip_set_shares_is_asked_of_every_set_that_bears_it():
    """The names of one defect, by set: each strip set is the line for all of its own."""
    one = [{"neu_det": "rolled-in_scale", "x_sdd": SCALE},
           {"neu_det": "scratches", "x_sdd": SCRATCH, "cr7_det": LINEAR},
           {"neu_det": "inclusion", "x_sdd": SLAG, "cr7_det": INCLUSIONS},
           {"neu_det": "pitted_surface", "cr7_det": PITS}]
    asked = [(line, names[line], {of: name for of, name in names.items() if of != line})
             for line in ("x_sdd", "cr7_det") for names in one if line in names]
    assert [(cell.line, cell.unseen, dict(cell.others)) for cell in runner.CELLS] == asked


# -- photographs that two sets share ---------------------------------------------------------------

def test_a_photograph_that_two_sets_hold_is_found():
    """An image of the second set is a part of one of the first, turned, and another is the whole of
    one at another size. Two of one set that show one place are not listed."""
    from scipy.ndimage import gaussian_filter

    noise = np.random.default_rng(0).normal(size=(4, 120, 120))
    steel = [120 + 60 * gaussian_filter(n, 0.8) + 200 * gaussian_filter(n, 4) for n in noise]
    crops = [steel[0][:80, :80], steel[1][:80, :80], np.rot90(steel[0][10:90, 20:100]),
             np.asarray(Image.fromarray(steel[1][:80, :80].astype(np.float32)).resize((50, 50))),
             steel[2][:80, :80], steel[2][5:85, :80]]
    units = [runner.Unit(of, "ash", file, file) for of, file in (
        ("neu_det", "a"), ("neu_det", "b"), ("x_sdd", "c"), ("x_sdd", "d"), ("x_sdd", "e"),
        ("x_sdd", "f"))]
    images = [np.clip(np.rint(c), 0, 255).astype(np.uint8) for c in crops]
    of = runner.between(units, images)
    assert of["pairs"] == 2 * 4 and of["from"] == {"100": 1, "150": 1, "200": 1}
    (pair,) = of["listed"]
    assert pair["files"] == ["neu_det: a", "x_sdd: c"] and pair["symmetry"] == "rot270"
    assert (pair["rows"], pair["columns"]) == (10, 20) and pair["lead"] > 500
    of = runner.whole_images(units, images)
    assert of["files"] == ["neu_det: b", "x_sdd: d"] and of["symmetry"] == "identity"
    assert of["correlation"] > 0.95
    # at an odd shift, the search sees the photograph from the next one
    images[2] = np.clip(np.rint(np.rot90(steel[0][11:91, 21:101])), 0, 255).astype(np.uint8)
    (pair,) = runner.between(units, images)["listed"]
    assert pair["lead"] > 150 and (abs(pair["rows"] - 11), abs(pair["columns"] - 21)) == (1, 1)
    # two pairs: the one that leads by more comes first, whatever the names of the files
    images[2], images[4] = (np.clip(np.rint(steel[0][k:k + 80, k:k + 80]), 0, 255).astype(np.uint8)
                            for k in (36, 8))
    of = runner.between(units, images)["listed"]
    assert [k["files"] for k in of] == [["neu_det: a", "x_sdd: e"], ["neu_det: a", "x_sdd: c"]]
    assert of[0]["lead"] > 2 * of[1]["lead"] > 200
    images[3] = np.fliplr(images[3])
    assert runner.whole_images(units, images)["symmetry"] == "flip_columns"
    assert runner.whole_images(units[:3], images[:3])["correlation"] < 0.8


def test_a_reduced_image_has_no_light():
    """A light that changes from side to side, or from top to bottom, is no sign of a photograph."""
    image = np.random.default_rng(0).normal(120, 20, (200, 200))
    light = np.linspace(-60, 60, 200)
    plain, lit = runner.reduced(image), runner.reduced(image + light - 0.5 * light[:, None])
    assert plain.shape == (32, 32) and np.linalg.norm(plain) == pytest.approx(1)
    assert np.allclose(plain, lit, atol=1e-5)


# -- a cell ----------------------------------------------------------------------------------------

def _units():
    out = []
    for of, name, n in (("neu_det", "rolled-in_scale", 4), ("neu_det", "scratches", 5),
                        ("neu_det", "crazing", 6), ("x_sdd", SCALE, 7), ("x_sdd", SCRATCH, 8),
                        ("x_sdd", "red iron", 9), ("cr7_det", LINEAR, 4), ("cr7_det", "pits", 5)):
        out += [runner.Unit(of, name, f"{name}/{i}", f"{i // 2}") for i in range(n)]
    return out


def test_a_cell_gives_the_unseen_defect_one_name_in_every_set():
    units = _units()
    vectors = np.random.default_rng(0).normal(size=(len(units), 3)) * 5 + 2
    at = {(u.set, u.name): [i for i, v in enumerate(units) if v[:2] == u[:2]] for u in units}
    names = {"x_sdd": {SCALE: SCALE, SCRATCH: D, "red iron": "red iron"},
             "neu_det": {"rolled-in_scale": "rolled-in_scale", "scratches": D,
                         "crazing": "crazing"},
             "cr7_det": {LINEAR: D, "pits": "pits"}}
    line, sets = runner.given(runner.CELLS[1], units, vectors)
    assert set(line) == set(names["x_sdd"].values()) and list(sets) == ["neu_det", "cr7_det"]
    for name, called in names["x_sdd"].items():
        assert np.array_equal(line[called].vectors, vectors[at["x_sdd", name]])
        assert line[called].blocks.tolist() == [i // 2 for i in range(len(line[called].blocks))]
    for of in sets:
        usual = [vectors[at[of, name]] for name, called in names[of].items() if called != D]
        see = outside.seen_from(usual)
        assert set(sets[of]) == set(names[of].values())
        for name, called in names[of].items():
            assert np.allclose(sets[of][called], see(vectors[at[of, name]]))
    assert set(runner.given(runner.CELLS[0], units, vectors)[1]) == {"neu_det"}


def test_each_task_has_streams_of_its_own(monkeypatch):
    drawn = []
    monkeypatch.setattr(outside, "one_cut", lambda line, sets, rng, every: drawn.append(
        ("cut", line, every, rng.random())))
    monkeypatch.setattr(outside, "drawn_again", lambda line, sets, rng: drawn.append(
        ("again", line, rng.random())))
    runner.give([(c, "sets") for c in range(6)])
    for task in runner.tasks():
        assert len(runner.do(task)) == (1 if task[0] == "cut" else runner.BLOCK)
    count = Counter(of[:-1] for of in drawn)
    assert count == {**{("cut", c, True): 10 for c in range(6)},
                     **{("again", c): 1000 for c in range(6)}}
    assert len({of[-1] for of in drawn}) == len(drawn) == 6060


# -- the readings ----------------------------------------------------------------------------------

def _table(named, apart, none=0.8, own=0.95, **more):
    """A table: the share named and the AUROC of the outside head, the AUROC of its two rivals, then
    the share that other heads name."""
    rows = {outside.OUTSIDE: (apart, named), "own 1": (own, 0.9), NO_LABEL: (none, 0.2),
            "softmax": (0.999, 0.1)}
    rows.update({head.replace("_", " "): (0.6, share) for head, share in more.items()})
    return pd.DataFrame.from_dict(rows, orient="index", columns=["told apart", D])


def test_what_is_read_in_a_table():
    assert runner.figures(_table(0.7, 0.90)) == {
        "named": 0.7, NO_LABEL: pytest.approx(0.1), "own 1": pytest.approx(-0.05)}


def test_a_figure_comes_with_the_sd_of_its_repetitions():
    again = [_table(0.8 + d, 0.90 + d / 10, 0.80 - d / 10, 0.95 + d / 10) for d in (0.0, 0.1, 0.2)]
    of = runner.with_sd(_table(0.6, 0.90), again)
    assert of == {NAMED: {"estimate": 0.6, "sd": pytest.approx(0.1)},
                  NO_LABEL: {"estimate": pytest.approx(0.1), "sd": pytest.approx(0.02)},
                  "own 1": {"estimate": pytest.approx(-0.05), "sd": pytest.approx(0, abs=1e-9)}}


@pytest.mark.parametrize("what, estimate, low, high, said", [
    ("named", 0.79, 0.49, 1.09, "not shown"), ("named", 0.81, 0.51, 1.11, "above"),
    ("named", 0.21, -0.09, 0.51, "not shown"), ("named", 0.19, -0.11, 0.49, "below"),
    (NO_LABEL, 0.31, 0.01, 0.61, "above"), ("own 1", 0.29, -0.01, 0.59, "not shown"),
    (NO_LABEL, -0.29, -0.59, 0.01, "not shown"), ("own 1", -0.31, -0.61, -0.01, "below")])
def test_a_figure_is_read_against_its_bar(what, estimate, low, high, said):
    """Three SDs of 0.1 on each side: against one half for the share named, and 0 for the others."""
    assert runner.read(what, {"estimate": estimate, "sd": 0.1}, 3.0) == {
        "estimate": estimate, "sd": 0.1, "width": 3.0, "low": pytest.approx(low),
        "high": pytest.approx(high), "reading": said}


@pytest.mark.parametrize("estimate", [0.5, 0.0])
def test_an_interval_that_touches_the_bar_shows_nothing(estimate):
    of = {"estimate": estimate, "sd": 0.0}
    assert runner.read(NAMED if estimate else NO_LABEL, of, 1.0)["reading"] == "not shown"


def test_the_errors_of_the_primary_readings_are_shared_between_the_cells():
    assert len(runner.CELLS) * (1 - runner.PRIMARY) == pytest.approx(0.05)
    assert runner.SECONDARY == 0.95


@pytest.mark.parametrize("more, said", [
    ({}, []), ({"crazing_of_neu": 0.69, "pits_of_neu": 0.7, "ash_of_x": 0.8},
               ["pits of neu", "ash of x"]),
    # its own name does better alone, and that is what the others are held to
    ({"neu_alone": 0.3, "x_alone": 0.75, "pits_of_neu": 0.7, "ash_of_x": 0.75}, ["ash of x"]),
    ({"outside_and_own_3": 0.9, "pits_of_neu": 0.8}, ["pits of neu"])])
def test_another_name_that_does_as_well_as_the_right_one(more, said):
    assert runner.as_good(_table(0.7, 0.9, **more)) == said


@pytest.mark.parametrize("named, others, beside, load", [
    ("above", [], "above", True), ("above", [], "not shown", True), ("above", [], "below", False),
    ("above", ["pits of neu"], "above", False), ("not shown", [], "above", False),
    ("below", [], "above", False)])
def test_when_a_line_should_load_the_outside_images(named, others, beside, load):
    readings = {NAMED: {"reading": named}, NO_LABEL: {"reading": beside},
                "own 1": {"reading": "below"}}
    assert runner.would_load(readings, others) is load


def test_the_readings_of_a_cell():
    again = [_table(0.8 + d, 0.90 + d / 10) for d in (-0.05, 0, 0.05)]
    width = {NAMED: 5.0, NO_LABEL: 2.0, "own 1": 4.0}
    of = runner.read_cell(_table(0.8, 0.90, pits_of_neu=0.1), again, width)
    assert {what: (r["width"], r["reading"]) for what, r in of["readings"].items()} == {
        NAMED: (5.0, "above"), NO_LABEL: (2.0, "above"), "own 1": (4.0, "below")}
    assert of["readings"][NAMED]["low"] == pytest.approx(0.8 - 5 * 0.05)
    assert (of["load"], of["other_names_as_good"], of["too_good"]) == (True, [], [])
    assert of["heads"]["own 1"] == {"told apart": 0.95, D: 0.9}
    # another name does as well
    once = _table(0.8, 0.995, own=0.999, neu_alone=0.7, x_alone=0.7, pits_of_neu=0.8,
                  outside_and_own_3=0.9)
    # the heads that the right name has taught, alone or not, may be too good; no other
    once.loc[["neu alone", "x alone", "pits of neu", "outside and own 3"], "told apart"] = [
        0.996, 0.994, 0.999, 0.997]
    of = runner.read_cell(once, again, width)
    assert (of["load"], of["other_names_as_good"]) == (False, ["pits of neu"])
    assert of["too_good"] == [outside.OUTSIDE, "neu alone", "outside and own 3"]


def test_the_nearest_vectors_of_the_defect_and_of_its_name_outside(monkeypatch):
    units = [runner.Unit(of, name, f"{of} {i}", "0") for i, (of, name) in enumerate((
        ("x_sdd", SCRATCH), ("x_sdd", SCRATCH), ("x_sdd", "red iron"), ("neu_det", "scratches"),
        ("neu_det", "crazing"), ("cr7_det", LINEAR), ("cr7_det", PITS)))]
    angles = np.radians([0, 50, 10, 12, 0, 45, 1])
    vectors = np.c_[np.cos(angles), np.sin(angles)] * np.arange(1, 8)[:, None]
    monkeypatch.setattr(runner, "PAIRS", 3)
    of = runner.closest(runner.CELLS[1], units, vectors)
    assert [k["files"] for k in of] == [["x_sdd: x_sdd 1", "cr7_det: cr7_det 5"],
                                       ["x_sdd: x_sdd 0", "neu_det: neu_det 3"],
                                       ["x_sdd: x_sdd 1", "neu_det: neu_det 3"]]
    assert [k["cosine"] for k in of] == pytest.approx(np.cos(np.radians([5, 12, 38])).tolist())


# -- the pilot -------------------------------------------------------------------------------------

@pytest.fixture
def small_pilot(monkeypatch):
    """Small sets, and few of everything."""
    units = [runner.Unit(of, name, f"{name}/{i}", f"{i // 2}") for of, names in (
        ("neu_det", ("rolled-in_scale", "scratches", "inclusion", "pitted_surface")),
        ("x_sdd", (SCALE, SCRATCH, SLAG)), ("cr7_det", (LINEAR, INCLUSIONS, PITS)))
             for name in names for i in range(24)]
    for name, value in (("WORLDS", 2), ("PILOT_REPETITIONS", 3), ("NEW_LINES", 3), ("CUTS", 2),
                        ("FRAMES", 4), ("BLOCK", 2), ("MIDDLE", (0.0, 1.0))):
        monkeypatch.setattr(runner, name, value)
    monkeypatch.setattr(outside, "DRAWS", 1)
    monkeypatch.setattr(invented, "SIZE", 12)
    monkeypatch.setattr(runner, "used_units", lambda: units)
    runner.give(units)
    return units


def test_the_worlds_have_the_sizes_and_the_blocks_of_the_run(small_pilot):
    a_line, sets = runner.an_invented(1, 1, np.random.default_rng(0))
    line = a_line()
    assert {name: len(of.vectors) for name, of in line.items()} == {SCALE: 24, D: 24, SLAG: 24}
    for of in line.values():
        assert (of.blocks[::2] == of.blocks[1::2]).all() and len(set(of.blocks)) == 12
    assert {of: set(its) for of, its in sets.items()} == {
        "neu_det": {"rolled-in_scale", D, "inclusion", "pitted_surface"},
        "cr7_det": {D, INCLUSIONS, PITS}}
    assert not np.array_equal(line[D].vectors, a_line()[D].vectors)           # a new line each time


def test_a_world_is_the_procedure_of_the_run_and_its_truth(small_pilot, monkeypatch):
    """The estimate: the cuts of one line, with every head. The truth: a cut of each new line."""
    real, seen, drawn_again, lines = outside.one_cut, [], outside.drawn_again, []

    def one_cut(line, sets, rng, own=outside.OWN, draws=None, every=False):
        found = real(line, sets, rng, own, 1, every)
        seen.append((line[D].vectors[0, 0], own, every, runner.figures(found)))
        return found

    monkeypatch.setattr(outside, "one_cut", one_cut)
    monkeypatch.setattr(outside, "drawn_again", lambda line, *asked: (
        lines.append(line[D].vectors[0, 0]), drawn_again(line, *asked))[1])
    of = runner.do_pilot(("world", 1, 1, 0))
    cuts, again, new = seen[:2], seen[2:5], seen[5:]
    assert len(new) == 3 and [k[2] for k in seen] == [True] * 2 + [False] * 6
    assert {k[1] for k in seen} == {(1, 3, 10)}
    assert cuts[0][0] == cuts[1][0] and len({k[0] for k in new} | {cuts[0][0]}) == 4
    assert lines == [cuts[0][0]] * 3                  # a repetition draws the blocks of the line
    assert set(of["figures"]) == {NAMED, NO_LABEL, "own 1", "own 3", "own 10"}
    for what, its in of["figures"].items():
        assert its["estimate"] == pytest.approx(np.mean([k[3][what] for k in cuts]))
        assert its["sd"] == pytest.approx(np.std([k[3][what] for k in again], ddof=1))
        assert its["truth"] == pytest.approx(np.mean([k[3][what] for k in new]))
    assert set(of["others"]) <= {f"{name} of {key}" for key, names in (
        ("neu_det", ("rolled-in_scale", "inclusion", "pitted_surface")),
        ("cr7_det", (INCLUSIONS, PITS))) for name in names}


def test_each_world_is_that_of_its_setting_and_case_and_has_streams_of_its_own(small_pilot,
                                                                               monkeypatch):
    """The keys 2 and 3 are those of the draft, whose worlds were read before."""
    tasks, kinds = runner.pilot_tasks(), {"world": 4, "frame": 5}
    assert Counter(task[0] for task in tasks) == {"world": 8 * 6 * 2, "frame": 2 * 6 * 2}
    assert {runner.SETTINGS[s][1] for kind, s, _, _ in tasks if kind == "frame"} == {0.0}
    first = {task: runner._rng(kinds[task[0]], *task[1:]).random() for task in tasks}
    assert len(set(first.values())) == len(tasks) == len(set(tasks))
    real, asked = runner._rng, []
    monkeypatch.setattr(runner, "_rng", lambda *keys: (asked.append(keys), real(*keys))[1])
    world, made = invented.World, []
    monkeypatch.setattr(invented, "World", lambda sizes, rng, *of: (
        made.append((set(sizes), *of)), world(sizes, rng, *of))[1])
    pits, scale = {"cr7_det", "neu_det"}, {"x_sdd", "neu_det"}
    for task, given in ((("world", 7, 5, 0), (pits, 1.0, True, 0.2)),
                        (("world", 1, 0, 0), (scale, 0.5, False, 0.5)),
                        (("frame", 4, 5, 1), (pits, 0.0, False, 0.2))):
        made.clear()
        once, twice = runner.do_pilot(task), runner.do_pilot(task)
        assert json.dumps(once) == json.dumps(twice)
        assert asked[-2:] == [(kinds[task[0]], *task[1:])] * 2
        assert made and all(of == given for of in made)


def test_in_the_frame_every_outside_image_is_the_unseen_defect(small_pilot, monkeypatch):
    taught = []
    real = outside.one_cut

    def one_cut(line, sets, *asked):
        taught.append({of: {name: len(v) for name, v in its.items()} for of, its in sets.items()})
        return real(line, sets, *asked)

    monkeypatch.setattr(outside, "one_cut", one_cut)
    found = runner.do_pilot(("frame", 0, 1, 0))
    assert taught == [{"neu_det": {D: 96}, "cr7_det": {D: 72}}] * 2
    assert len(set(found)) == 2 and all(0 < x < 1 for x in found)


def _world(z, truth=0.5, sd=0.1, others=(), **more):
    """A world whose estimates are ``z`` SDs above the truth."""
    of = {NAMED: (z, truth), NO_LABEL: (more.get("beside", 0.0), 0.0)}
    return {"figures": {what: {"estimate": t + k * sd, "sd": sd, "truth": t}
                        for what, (k, t) in of.items()}, "others": list(others)}


def test_the_worlds_where_the_share_named_is_judged():
    truths = [0.1, 0.9, 0.0999, 0.901, 0.5]
    assert [t for t in truths if runner.is_judged(NAMED, {"truth": t})] == [0.1, 0.9, 0.5]
    assert all(runner.is_judged(NO_LABEL, {"truth": t}) for t in truths)


def test_the_width_of_an_interval_is_that_which_holds_the_truth_often_enough():
    """Cells 0 and 2 have X-SDD as their line, and cell 3 has CR7-DET."""
    of = {0: [_world(3.0), _world(9.0, truth=0.95), _world(9.0, 0.05)],
          2: [_world(-1.0), _world(0.0, sd=0.0)], 3: [_world(0.5), _world(-0.4)]}
    found = runner.widths(NAMED, of)
    # nearer to 0 or 1 than a tenth, the share named is not judged; without an SD, nothing is
    assert found["x_sdd"]["spread"] == pytest.approx(5 ** 0.5)
    assert found["cr7_det"]["spread"] == 1.0                                # and not 0.45
    # four errors: 3 and 1 over the spread of their line, then 0.5 and 0.4; the largest is taken
    assert found["x_sdd"]["width"] == pytest.approx(3.0)
    assert found["cr7_det"]["width"] == pytest.approx(3 / 5 ** 0.5)


@pytest.mark.parametrize("what, n, rank", [
    # the least rank that holds the share asked for, of one error more than there are
    (NAMED, 360, 358), (NAMED, 359, 357), (NAMED, 119, 119), (NAMED, 60, 60),
    (NO_LABEL, 359, 342), (NO_LABEL, 360, 343), (NO_LABEL, 19, 19), (NO_LABEL, 18, 18)])
def test_the_rank_of_the_error_that_gives_the_width(what, n, rank):
    errors = np.arange(1, n + 1) / n                          # below 1: the spread is 1
    its = [_world(e, beside=e) for e in np.random.default_rng(0).permutation(errors)]
    of = runner.widths(what, {0: its[::2], 3: its[1::2]})
    assert of == {line: {"spread": 1.0, "width": pytest.approx(rank / n)}
                  for line in ("x_sdd", "cr7_det")}


def test_a_world_is_read_with_the_widths_of_the_other_half():
    """The worlds of rank 0 and 2 in a cell are one half, those of rank 1 and 3 the other."""
    of = {0: [_world(2.0), _world(3.0), _world(-2.0), _world(-3.0)],
          3: [_world(0.1), _world(0.2), _world(0.1), _world(0.2)]}
    found = runner.tried(of)
    assert [r[NAMED]["width"] for r in found[0]] == pytest.approx([3, 2, 3, 2])
    assert [r[NAMED]["width"] for r in found[3]] == pytest.approx([1, 1, 1, 1])
    assert [r[NAMED]["estimate"] for r in found[0]] == pytest.approx([0.7, 0.8, 0.3, 0.2])
    assert [r[NAMED]["estimate"] for r in found[3]] == pytest.approx([0.51, 0.52, 0.51, 0.52])
    assert all(set(r) == {NAMED, NO_LABEL} for its in found.values() for r in its)


@pytest.mark.parametrize("reading, truth, said", [
    ("above", 0.501, "right"), ("above", 0.5, "wrong"), ("above", 0.4, "wrong"),
    ("below", 0.499, "right"), ("below", 0.5, "wrong"), ("below", 0.6, "wrong"),
    ("not shown", 0.2, "not shown"), ("not shown", 0.5, "not shown")])
def test_what_is_said_of_a_share_may_be_wrong(reading, truth, said):
    assert runner.side({"reading": reading, "truth": truth}) == said


def test_the_pilot_is_read_by_cell_and_setting(monkeypatch):
    """Two settings of four worlds, and two cells, whose lines are X-SDD and CR7-DET."""
    for name, value in (("SETTINGS", (("harder", 0.0, False), ("harder", 1.0, True))),
                        ("WORLDS", 4), ("FRAMES", 4), ("BLOCK", 2),
                        ("CELLS", (runner.CELLS[0], runner.CELLS[3]))):
        monkeypatch.setattr(runner, name, value)
    small = {"sd": 0.01}
    nothing = [_world(1, 0.2), _world(1.5, 0.3, others=["x"]), _world(-1, 0.7, **small),
               _world(-1.5, 0.05, others=["x"])]
    carried = [_world(9, 0.45, **small), _world(1.5, 0.8, **small), _world(1, 0.7, others=["x"]),
               _world(-1.5, 0.8, beside=-9)]
    found = {("world", s, 0, w): of for s, its in enumerate((nothing, carried))
             for w, of in enumerate(its)}
    found.update({("world", s, 1, w): _world(0.5) for s in range(2) for w in range(4)})
    found.update({("frame", 0, 0, 0): [0.4, 0.5], ("frame", 0, 0, 1): [0.6, 0.7],
                  ("frame", 0, 1, 0): [0.2, 0.2], ("frame", 0, 1, 1): [0.4, 0.4]})
    cells = runner.read_pilot(found)
    assert list(cells) == [f"{SCALE} at x_sdd", f"{LINEAR} at cr7_det"]
    of, other = cells.values()
    # the errors of the first line; that of the world whose truth is 0.05 is not judged
    spread = np.sqrt(np.mean(np.square([1, 1.5, 1, 9, 1.5, 1, 1.5])))
    assert of["spreads"] == pytest.approx({NAMED: spread, NO_LABEL: 9 / 8 ** 0.5})
    assert of["widths"] == pytest.approx({NAMED: 9, NO_LABEL: 9})
    assert other["spreads"] == {NAMED: 1.0, NO_LABEL: 1.0}
    assert (of["errors"], other["errors"]) == (
        pytest.approx(of["spreads"]), pytest.approx({NAMED: 0.5, NO_LABEL: 0.0}))
    assert other["widths"] == pytest.approx({NAMED: 9 / spread, NO_LABEL: 8 ** 0.5})
    # nine SDs are out: the other half has errors of 1.5 SD at most
    assert of["intervals"] == {NAMED: {"worlds": 7, "hold_the_truth": 6},
                               NO_LABEL: {"worlds": 8, "hold_the_truth": 7}}
    assert other["intervals"][NAMED] == {"worlds": 8, "hold_the_truth": 8}
    assert (of["near_0_or_1"], other["near_0_or_1"]) == (
        {"worlds": 1, "hold_the_truth": 1}, {"worlds": 0, "hold_the_truth": 0})
    first, second = of["settings"]["harder, 0 carried"], of["settings"][
        "harder, 1 carried, same kinds"]
    assert first["frame"] == pytest.approx(0.55) and "frame" not in second
    assert other["settings"]["harder, 0 carried"]["frame"] == pytest.approx(0.3)
    assert (first["carried"], first["worlds"], second["carried"]) == (0.0, 4, 1.0)
    # the fifth world is said to be above the bar, and lies below; another name does as well as the
    # right one in the seventh, which is not loaded
    assert first["said"] == {"below": 1, "above": 1, "not shown": 2}
    assert second["said"] == {"above": 3, "not shown": 1}
    assert of["sides"] == {"right": 4, "wrong": 1, "not shown": 3}
    assert other["sides"] == {"right": 0, "wrong": 0, "not shown": 8}
    # 0.2, 0.05, 0.8 and 0.8 are far from the bar; the second and the last are read with nine SDs
    assert of["far_from_the_bar"] == {"worlds": 4, "right": 2}
    assert other["far_from_the_bar"] == {"worlds": 0, "right": 0}
    assert (first["load"], second["load"]) == (1, 2)
    assert second["truth"] == {"least": 0.45, "mean": pytest.approx(0.6875), "most": 0.8}


def test_the_errors_of_a_case_are_its_own_and_the_widths_are_those_of_its_line(monkeypatch):
    """Two cells of X-SDD, whose errors are of three SDs and of half an SD."""
    for name, value in (("SETTINGS", (("harder", 1.0, True),)), ("WORLDS", 2),
                        ("CELLS", runner.CELLS[:2])):
        monkeypatch.setattr(runner, name, value)
    found = {("world", 0, c, w): _world(z, beside=z / 2) for c, z in enumerate((3.0, 0.5))
             for w in range(2)}
    first, second = runner.read_pilot(found).values()
    assert first["errors"] == pytest.approx({NAMED: 3.0, NO_LABEL: 1.5})
    assert second["errors"] == pytest.approx({NAMED: 0.5, NO_LABEL: 0.25})
    line = ((3 ** 2 + 0.5 ** 2) / 2) ** 0.5
    assert first["spreads"] == second["spreads"] == pytest.approx({NAMED: line, NO_LABEL: line / 2})


def _pilot(named=(40, 40), beside=(100, 100), far=(50, 50), load=(0, 0), frame=0.5,
           errors=(1.0, 1.0)):
    """Two cells: the intervals of the second and how many hold the truth, its shares that are far
    from the bar and how many are said on their side, its frame, its errors, and the worlds of each
    cell that end with "load" where nothing is carried."""
    def cell(named, beside, far, load, frame, errors):
        return {"intervals": {what: dict(zip(("worlds", "hold_the_truth"), its))
                              for what, its in ((NAMED, named), (NO_LABEL, beside))},
                "errors": {**dict(zip((NAMED, NO_LABEL), errors)), "own 3": 9.0},
                "far_from_the_bar": dict(zip(("worlds", "right"), far)),
                "settings": {"as on NEU-DET, 0 carried": {
                    "carried": 0.0, "worlds": 20, "load": load, "frame": frame},
                    "harder, 1 carried": {"carried": 1.0, "worlds": 20, "load": 20}}}

    return {"one": cell((400, 400), (400, 400), (400, 400), load[0], 0.5, (0.0, 0.0)),
            "two": cell(named, beside, far, load[1], frame, errors)}


@pytest.mark.parametrize("pilot, said", [
    # the last that are met
    ({"named": (40, 34), "beside": (100, 85), "far": (50, 45), "load": (1, 1), "frame": 0.45}, []),
    ({"frame": 0.55, "named": (0, 0), "errors": (2.5, 2.5)}, []),
    # each cell answers for itself, whatever the other gives
    ({"errors": (2.51, 0.0)}, ["two, named: errors of 2.51 SDs"]),
    ({"errors": (0.0, 2.51)}, ["two, no label: errors of 2.51 SDs"]),
    ({"named": (40, 33)}, ["two, named: 33 of 40 intervals hold the truth"]),
    ({"beside": (100, 84)}, ["two, no label: 84 of 100 intervals hold the truth"]),
    ({"far": (50, 44)}, ["two: 44 of 50 shares far from the bar are said on their side"]),
    ({"load": (1, 2)}, ["loaded in 3 of 40 worlds where the name carries nothing"]),
    ({"frame": 0.449}, ["two, as on NEU-DET, 0 carried: an AUROC of 0.449 in the frame"]),
    ({"frame": 0.551}, ["two, as on NEU-DET, 0 carried: an AUROC of 0.551 in the frame"])])
def test_the_rules_of_the_pilot(pilot, said):
    assert runner.not_met(_pilot(**pilot)) == said


@pytest.fixture
def written(tmp_path, monkeypatch):
    """A list of three units, and what writes a summary that says it read this list, and that this
    code made it."""
    monkeypatch.setattr(runner.registered, "path_of", lambda name: str(tmp_path / Path(name).name))
    monkeypatch.setattr(runner, "digests", lambda: {"a.py": "1"})
    units = [runner.Unit("neu_det", "inclusion", "a.jpg", "1"),
             runner.Unit("x_sdd", SLAG, "b.jpg", "2"), runner.Unit("x_sdd", SLAG, "a.jpg", "3")]
    listed = tmp_path / Path(runner.UNITS).name
    listed.write_bytes(runner.as_csv([u._asdict() for u in units]))
    digest = hashlib.sha256(listed.read_bytes()).hexdigest()

    def write(name, **its):
        Path(runner.registered.path_of(name)).write_text(
            json.dumps({"units_sha256": digest, "code": {"a.py": "1"}, **its}), encoding="utf-8")

    return units, write


@pytest.mark.parametrize("change, said", [
    ({}, None), (None, "the pilot runs first"),
    ({"not_met": ["named: 9 of 160"]}, "not meet its rules: named: 9 of 160"),
    ({"units_sha256": "0"}, "of other units"), ({"design": {}}, "of another design"),
    ({"code": {"a.py": "2"}}, "of other code")])
def test_the_run_needs_a_pilot_that_met_its_rules(written, change, said):
    write = written[1]
    write(runner.SHARED, between={})
    if change is not None:
        write(runner.PILOT, **{"design": runner.described(), "not_met": [],
                               "shared_sha256": runner.sha256_of(runner.SHARED), **change})
    if said is None:
        assert runner.allowed()["not_met"] == []
        write(runner.SHARED, between={"others": {"listed": []}})       # as many units, not the same
        said = "after another search"
    with pytest.raises(runner.Stop, match=said):
        runner.allowed()


def test_the_units_that_two_sets_share_are_not_used(written):
    """The two of each pair whose lead is that of the audit, 150, or more."""
    units, write = written
    with pytest.raises(runner.Stop, match="the search for shared photographs runs first"):
        runner.used_units()
    pairs = [{"lead": 149.9, "files": ["neu_det: a.jpg", "x_sdd: a.jpg"]}]
    write(runner.SHARED, between={"neu_det and x_sdd": {"listed": pairs}, "others": {"listed": []}})
    assert runner.used_units() == units == runner.listed_units()
    pairs.append({"lead": 150.0, "files": ["neu_det: a.jpg", "x_sdd: b.jpg"]})
    write(runner.SHARED, between={"others": {"listed": []}, "neu_det and x_sdd": {"listed": pairs}})
    assert runner.used_units() == units[2:]                       # "a.jpg" of X-SDD is another file
    for key, said in (("units_sha256", "of other units"), ("code", "of other code")):
        write(runner.SHARED, between={}, **{key: "0"})
        with pytest.raises(runner.Stop, match=said):
            runner.used_units()


def test_the_design_says_every_choice_of_the_run():
    of = runner.described()
    assert [cell["unseen"] for cell in of.pop("cells")] == [cell.unseen for cell in runner.CELLS]
    assert of == {"seed": 2026, "cuts": 10, "repetitions": 1000, "bar": 0.5,
                  "primary": pytest.approx(1 - 0.05 / 6), "secondary": 0.95, "ten": 10,
                  "rows": 128, "window": 248, "fewest": 4, "too_good": 0.995, "pairs": 20,
                  "own": (1, 3, 10), "draws": 5, "mistakes": 0.10, "least": 10}


def test_the_pilot_and_the_run_have_their_code_in_common():
    found = runner.digests()
    assert {"steeldefect_perception/outside.py", "steeldefect_perception/invented.py",
            "experiments/strips/run_outside_names.py"} <= set(found)
    assert found["steeldefect_perception/outside.py"] == hashlib.sha256(
        Path(outside.__file__).read_bytes()).hexdigest()
    assert all(name.endswith(".py") for name in found)


@pytest.mark.parametrize("torch, said", [("2.0.1+cpu", None), ("2.0.2+cpu", "torch")])
def test_the_libraries_of_the_vectors_are_the_locks(monkeypatch, torch, said):
    asked = {}

    def check(names, installed):
        asked.update(installed)
        if installed["torch"] != "2.0.1":
            raise runner.Stop("torch")

    versions = {"pillow": "1", "torch": torch, "timm": "3"}
    monkeypatch.setattr(runner.metadata, "version", versions.__getitem__)
    monkeypatch.setattr(runner.registered, "check_environment", check)
    if said is None:
        assert runner.installed_for_vectors() == versions
        assert asked == {**versions, "torch": "2.0.1"}
    else:
        with pytest.raises(runner.Stop, match=said):
            runner.installed_for_vectors()


@pytest.mark.parametrize("changed", [False, True])
def test_the_pilot_writes_what_let_it_run(small_pilot, monkeypatch, tmp_path, changed):
    code = iter([{"a.py": "1"}, {"a.py": "2" if changed else "1"}])
    monkeypatch.setattr(runner, "digests", lambda: next(code))
    monkeypatch.setattr(runner, "CELLS", runner.CELLS[:2])
    monkeypatch.setattr(runner, "SETTINGS", runner.SETTINGS[:2])
    monkeypatch.setattr(runner.registered, "do_all", lambda do, tasks, processes, give, given, say:
                        (give(given), {task: do(task) for task in tasks})[1])
    monkeypatch.setattr(runner.registered, "check_environment", lambda names: {})
    monkeypatch.setattr(runner.registered, "path_of", lambda name: str(tmp_path / Path(name).name))
    for name in (runner.UNITS, runner.SHARED):
        (tmp_path / Path(name).name).write_text(name, encoding="utf-8")
    if changed:
        monkeypatch.setattr(runner, "read_pilot", lambda found: {})
        monkeypatch.setattr(runner, "not_met", lambda cells: [])
        with pytest.raises(runner.Stop, match="the code changed on the way"):
            runner.run_pilot(1)
        return
    of = runner.run_pilot(1)
    json.dumps(of)
    assert list(of["cells"]) == [f"{cell.unseen} at {cell.line}" for cell in runner.CELLS]
    assert all(list(its["settings"]) == ["as on NEU-DET, 0 carried", "as on NEU-DET, 0.5 carried"]
               for its in of["cells"].values())
    assert of["not_met"] == runner.not_met(of["cells"]) and of["code"] == {"a.py": "1"}
    assert of["design"] == runner.described()
    assert of["pilot"] == {
        "settings": runner.SETTINGS, "worlds": runner.WORLDS, "frames": runner.FRAMES,
        "repetitions": runner.PILOT_REPETITIONS, "new_lines": runner.NEW_LINES,
        "middle": runner.MIDDLE, "errors_at_most": 2.5, "far": 0.30, "told": 0.90, "held": 0.85,
        "loaded_at_most": 0.05, "frame": (0.45, 0.55)}
    assert of["units"] == runner.counted(small_pilot)
    assert (of["units_sha256"], of["shared_sha256"]) == tuple(
        hashlib.sha256(name.encode()).hexdigest() for name in (runner.UNITS, runner.SHARED))


# -- the whole run ---------------------------------------------------------------------------------

@pytest.fixture
def sets(tmp_path, monkeypatch):
    """Twenty-four units a name, each a shade of its own under noise; the lists are written as the
    audits write them. Nothing is computed by other processes."""
    rng, roots = np.random.default_rng(0), {}
    names = {"neu_det": ("rolled-in_scale", "scratches", "inclusion", "pitted_surface"),
             "x_sdd": (SCALE, SCRATCH, SLAG, "finishing roll printing"),
             "cr7_det": (LINEAR, INCLUSIONS, PITS, "punching")}
    lists = {}
    for of, its in names.items():
        roots[of], lists[of] = tmp_path / of, []
        for k, name in enumerate(its):
            for i in range(24):
                file = {"neu_det": f"{name}/{name}_{i}.jpg", "x_sdd": f"{name}/{10 * i}.jpg",
                        "cr7_det": f"image/{name}{i}.jpg"}[of]
                side = 400 if of == "cr7_det" else 64
                grey = np.clip(90 + 30 * k + rng.normal(0, 20, (side, side)), 45, 255)
                path = roots[of] / file
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(grey.astype(np.uint8)).save(path, quality=95)
                row = {"file": file, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                       "name": name, "group": file}
                if of == "cr7_det":
                    row.update(first_real_row="136", real_rows="128")
                    label = roots[of] / "label" / f"{name}{i}.txt"
                    label.parent.mkdir(exist_ok=True)
                    label.write_text(f"{strips.CR7_DET.names.index(name)} 0.5 0.5 0.1 0.1\n")
                lists[of].append(row)
    tables = {f"{runner.LISTS}/{of}.csv": rows for of, rows in lists.items()}
    tables[runner.SPLIT] = [{"file": r["file"], "subset": "test" if r["file"].endswith("_0.jpg")
                             else "pool"} for r in lists["neu_det"]]
    files = tmp_path / "repo"
    for name, rows in tables.items():
        (files / name).parent.mkdir(parents=True, exist_ok=True)
        with open(files / name, "w", encoding="utf-8", newline="") as fh:
            out = csv.DictWriter(fh, list(rows[0]))
            out.writeheader()
            out.writerows(rows)
    (files / runner.SUMMARY).parent.mkdir(parents=True)
    real = runner.registered.path_of
    monkeypatch.setattr(runner.registered, "path_of", lambda name: str(files / name) if name in (
        *tables, runner.UNITS, runner.SUMMARY, runner.PILOT, runner.SHARED) else real(name))
    monkeypatch.setattr(runner.registered, "check_environment", lambda names: {"numpy": "x"})
    monkeypatch.setattr(runner, "installed_for_vectors", lambda: {"torch": "y"})
    monkeypatch.setattr(runner.registered.Registration, "committed_and_pushed",
                        lambda self: {"commit": "c"})
    monkeypatch.setattr(runner.registered.Registration, "digests",
                        lambda self: {"protocol": "p", "code": {}})
    monkeypatch.setattr(runner.registered, "do_all", lambda do, tasks, processes, give, given, say:
                        (give(given), {task: do(task) for task in tasks})[1])
    for name, value in (("CUTS", 2), ("REPETITIONS", 4), ("BLOCK", 2)):
        monkeypatch.setattr(runner, name, value)
    monkeypatch.setattr(outside, "DRAWS", 1)
    import steeldefect_perception.backbones as backbones
    monkeypatch.setattr(backbones, "Dinov2Backbone", FakeBackbone)
    return files, [f"--{of.replace('_', '-')}={root}" for of, root in roots.items()], roots


def test_the_run_from_the_images_to_the_summary(sets, monkeypatch, capsys):
    files, folders, roots = sets
    # a second run reads what the first one computed
    do_all, found = runner.registered.do_all, {}
    monkeypatch.setattr(runner.registered, "do_all", lambda *asked: found or found.update(
        do_all(*asked)) or found)
    assert runner.main([*folders, "--units"]) == 0
    units = runner.listed_units()
    count = Counter((u.set, u.name) for u in units)
    assert set(count.values()) == {23, 24} and len(count) == 10               # one is in the test
    assert {of for (of, _), n in count.items() if n == 23} == {"neu_det"}
    assert {u.column for u in units if u.set == "cr7_det"} == {"76"}
    with pytest.raises(SystemExit, match="the search for shared photographs runs first"):
        runner.main([*folders, "--check"])
    made = {"units_sha256": hashlib.sha256((files / runner.UNITS).read_bytes()).hexdigest(),
            "code": runner.digests()}

    def leave(*pairs):
        """What the search found: the two units of each pair leave their sets."""
        (files / runner.SHARED).write_text(json.dumps({**made, "between": {"neu_det and x_sdd": {
            "listed": [{"lead": 300.0, "files": pair} for pair in pairs]}}}), encoding="utf-8")

    named = {of: [f"{u.set}: {u.file}" for u in units if u.name == of] for of in ("inclusion",
                                                                                 SCRATCH)}
    leave(*zip(named["inclusion"], named[SCRATCH][:17]))
    for asked in ([*folders, "--check"], ["--pilot"]):
        with pytest.raises(SystemExit, match=f"{SCRATCH}: 3 blocks in a half"):
            runner.main(asked)
    both = [next(f"{u.set}: {u.file}" for u in units if u.set == of) for of in ("neu_det", "x_sdd")]
    leave(both)
    used = [u for u in units if f"{u.set}: {u.file}" not in both]
    with pytest.raises(SystemExit, match="the pilot runs first"):
        runner.main([*folders, "--check"])
    cases = {f"{cell.unseen} at {cell.line}": cell for cell in runner.CELLS}
    width = {case: {what: 1 + k + 10 * c for k, what in enumerate(
        (NAMED, NO_LABEL, "own 1", "own 3", "own 10"))} for c, case in enumerate(cases)}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(runner, "run_pilot", lambda processes: {
            **made, "design": runner.described(), "not_met": [], "processes": processes,
            "shared_sha256": runner.sha256_of(runner.SHARED),
            "cells": {case: {"widths": its} for case, its in width.items()}})
        assert runner.main(["--pilot", "--processes", "3"]) == 0
    assert json.loads((files / runner.PILOT).read_text("utf-8"))["processes"] == 3
    assert runner.main([*folders, "--check"]) == 0
    assert not (files / runner.SUMMARY).exists()
    assert runner.main([*folders, "--processes", "1"]) == 0
    of = json.loads((files / runner.SUMMARY).read_text("utf-8"))
    assert list(of["cells"]) == list(cases)
    # each case, computed again beside the run: its own line, sets, streams, widths and pairs
    vectors = FakeBackbone().embed(runner.images_of(used, roots)).astype(np.float64)
    for c, (case, cell) in enumerate(cases.items()):
        its, given = of["cells"][case], runner.given(cell, used, vectors)
        once = runner.mean_of([outside.one_cut(*given, runner._rng(c, 0, k), every=True)
                               for k in range(2)])
        again = [outside.drawn_again(*given, runner._rng(c, 1, r)) for r in range(4)]
        assert its == json.loads(json.dumps({**runner.read_cell(once, again, width[case]),
                                             "closest": runner.closest(cell, used, vectors)}))
        assert len(its["closest"]) == runner.PAIRS and isinstance(its["load"], bool)
    assert of["model"] == FakeBackbone().model_uri and of["tasks"] == 6 * (2 + 2)
    assert of["units"] == runner.counted(used) != runner.counted(units)
    assert "inclusion of neu_det" in of["cells"][f"{SCALE} at x_sdd"]["heads"]
    assert of["environment_locked"] == {"numpy": "x", "torch": "y"}
    capsys.readouterr()
    with pytest.raises(SystemExit, match="an earlier run left it"):
        runner.main(folders)
    # a plan that changes on the way
    (files / runner.SUMMARY).unlink()
    with pytest.MonkeyPatch.context() as patch:
        plans = iter("pq")
        patch.setattr(runner.registered.Registration, "digests",
                      lambda self: {"protocol": next(plans), "code": {}})
        with pytest.raises(SystemExit, match="the plan or the code changed during the run"):
            runner.main([*folders, "--processes", "1"])
    assert not (files / runner.SUMMARY).exists()
    # a file that changed, then a list that is not the one of the images
    path = roots["x_sdd"] / units[-1].file if units[-1].set == "x_sdd" else (
        roots[units[-1].set] / units[-1].file)
    before = path.read_bytes()
    path.write_bytes(before + b" ")
    with pytest.raises(SystemExit, match="1 files are not there, or not as published"):
        runner.main([*folders, "--check"])
    path.write_bytes(before)
    listed = files / runner.UNITS
    listed.write_bytes(listed.read_bytes().replace(b",76\n", b",77\n", 1))
    with pytest.raises(SystemExit, match="is not the list that the sets' lists and the boxes give"):
        runner.main([*folders, "--check"])


def test_the_sets_are_searched_for_a_photograph_that_two_of_them_hold(sets):
    files, folders, roots = sets
    runner.main([*folders, "--units"])
    assert runner.main([*folders, "--shared"]) == 0
    of = json.loads((files / runner.SHARED).read_text("utf-8"))
    assert {k: v["pairs"] for k, v in of["between"].items()} == {
        "neu_det and x_sdd": 92 * 72, "neu_det and cr7_det": 92 * 72, "x_sdd and cr7_det": 72 * 72}
    assert all(v["listed"] == [] and set(v["from"].values()) == {0} for v in of["between"].values())
    assert of["code"] == runner.digests() and of["units_sha256"] == runner.sha256_of(runner.UNITS)
    assert [k for k, v in of["between"].items() if "whole_images" in v] == ["neu_det and x_sdd"]
    # what is compared: the whole images, NEU-DET's lifted, and the real rows of CR7-DET's
    units = runner.listed_units()
    for u, image in zip(units, runner.as_searched(units, roots)):
        grey = np.asarray(Image.open(roots[u.set] / u.file)).astype(int)
        assert np.array_equal(image, {"neu_det": grey + 100, "x_sdd": grey,
                                      "cr7_det": grey[136:264]}[u.set])


def test_a_window_of_a_file_is_what_the_backbone_reads(sets):
    files, folders, roots = sets
    runner.main([*folders, "--units"])
    unit = next(u for u in runner.listed_units() if u.set == "cr7_det")
    (image,) = runner.images_of([unit], roots)
    whole = np.asarray(Image.open(Path(roots["cr7_det"]) / unit.file))
    assert np.array_equal(np.asarray(image), whole[136:264, 76:76 + 248])


# -- the plan --------------------------------------------------------------------------------------

SETS = {runner.NEU: "NEU-DET", runner.X_SDD: "X-SDD", runner.CR7_DET: "CR7-DET"}


def page(name):
    return (runner.HERE / name).read_text("utf-8")


def rows_of(text):
    """The rows of a text's tables, their heads included, in order."""
    return [" ".join(line.split()) for line in text.split("\n")
            if line.startswith("|") and not line.startswith("|---")]


def row(*cells):
    return f"| {' | '.join(map(str, cells))} |"


def listed(names):
    *first, last = names
    return f"{', '.join(first)} and {last}" if first else last


@pytest.fixture(scope="module")
def plan():
    return page(runner.PLAN.protocol).split(runner.PLAN.mark)[0]


@pytest.fixture(scope="module")
def used():
    """The units of the run, by the search as it was made: its code may change once the run is
    done."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(runner, "digests", lambda: json.loads(page(runner.SHARED))["code"])
        return runner.used_units()


def _tables_of_the_sets(used):
    count = runner.counted(used)
    largest = Counter((u.set, u.name, u.block) for u in used)
    cases = [row("Case", "The line", "The new defect", "Its name in the outside sets",
                 "The usual defects of the line"),
             *(row(c, SETS[cell.line], cell.unseen,
                   listed([f"{SETS[of]}'s {name}" for of, name in cell.others.items()]),
                   listed([name for name in count[cell.line] if name != cell.unseen]))
               for c, cell in enumerate(runner.CELLS, 1))]
    return cases + [row("Set", "Name", "Units", "Blocks", "Units of the largest block")] + [
        row(SETS[of], name, n["units"], *((n["blocks"], max(
            many for key, many in largest.items() if key[:2] == (of, name))) if of == "x_sdd"
            else ("-", "-"))) for of, names in count.items() for name, n in names.items()]


def _tables_of_the_pilot(cells):
    def held(*its):
        return " of ".join(str(sum(of[key] for of in its)) for key in ("hold_the_truth", "worlds"))

    tables = [row(
        "Case", "S: its errors, in SDs", "*k*", "Its intervals that hold the truth",
        "The same, nearer to 0 or 1",
        f"S at {runner.FAR:.2f} or more from {runner.BAR:.2f}, said on its side",
        "All the S: said on their side", "On the other", "Not shown")], [row(
            "Case", 'Beside "no label": the errors, in SDs', "*k*", "Intervals that hold the truth",
            "Beside own labels: largest *k*", "Intervals that hold the truth", "Frame")], [row(
                "Case", "The name carries nothing", "Half of the mean", "All of it",
                "Its kinds too")]
    for c, of in enumerate(cells.values(), 1):
        width, its = of["widths"], of["intervals"]
        far, sides, settings = of["far_from_the_bar"], of["sides"], list(of["settings"].values())
        own = [what for what in width if what.startswith("own ")]
        tables[0].append(row(
            c, f"{of['errors'][NAMED]:.2f}", f"{width[NAMED]:.2f}", held(its[NAMED]),
            held(of["near_0_or_1"]),
            f"{far['right']} of {far['worlds']}", *map(sides.get, ("right", "wrong", "not shown"))))
        tables[1].append(row(
            c, f"{of['errors'][NO_LABEL]:.2f}", f"{width[NO_LABEL]:.2f}", held(its[NO_LABEL]),
            f"{max(width[k] for k in own):.2f}", held(*(its[k] for k in own)),
            " and ".join(f"{s['frame']:.2f}" for s in settings if s["carried"] == 0)))
        # each column holds a setting of the defects as far apart as on NEU-DET, then a closer one
        tables[2].append(row(c, *(f"{a['load'] + b['load']} of {a['worlds'] + b['worlds']}"
                                   for a, b in zip(settings[:4], settings[4:]))))
    return [line for table in tables for line in table]


def test_every_row_of_the_plan_is_that_of_the_lists_and_of_the_pilot(plan, used):
    pilot = json.loads(page(runner.PILOT))
    assert list(pilot["cells"]) == [f"{cell.unseen} at {cell.line}" for cell in runner.CELLS]
    assert list(pilot["cells"].values())[0]["settings"].keys() == {
        f"{apart}, {carried:g} carried{', same kinds' if same else ''}"
        for apart, carried, same in runner.SETTINGS}
    assert rows_of(plan) == _tables_of_the_sets(used) + _tables_of_the_pilot(pilot["cells"])
    # what the text says of the errors on both lines
    assert all(of["spreads"][what] > 1 for of in pilot["cells"].values()
               for what in (NAMED, NO_LABEL))


def test_the_text_of_the_plan_gives_the_numbers_of_the_code_and_of_the_search(plan, used):
    text, count = " ".join(plan.split()), runner.counted(used)
    search = json.loads(page(runner.SHARED))["between"]
    pairs = {frozenset(k["files"]) for of in search.values() for k in of["listed"]
             if k["lead"] >= strips.LEAD}
    assert (len(pairs), len(runner.listed_units()) - len(used)) == (2, 4)
    halves = [count[cell.line][cell.unseen]["blocks"] // 2 for cell in runner.CELLS]
    primary, secondary = (NormalDist().inv_cdf((1 + level) / 2)
                          for level in (runner.PRIMARY, runner.SECONDARY))
    assert (strips.STEP, len(photographs.SYMMETRIES)) == (2, 8)
    assert (runner.TEN, outside.DRAWS, outside.JOINED, runner.FEWEST) == (10, 5, 3, 4)
    assert (runner.CUTS, outside.LEAST, outside.MISTAKES, outside.OWN) == (10, 10, 0.1, (1, 3, 10))
    assert (runner.BAR, runner.SECONDARY, len(runner.SETTINGS)) == (0.5, 0.95, 8)
    for says in (
            f"{sum(of['pairs'] for of in search.values()):,} pairs, at every second shift along "
            "the rows and the columns and under the eight symmetries of the square",
            f"that leads by {strips.LEAD:.0f} or more, the level at which the audit joins two "
            "files, leave their sets: two pairs did, which took out four units. Looked at side by "
            "side, none of the "
            f"{sum(len(of['listed']) for of in search.values())} pairs that lead by "
            f"{runner.LEADS[0]:.0f} or more is one photograph",
            f"a correlation of {search['neu_det and x_sdd']['whole_images']['correlation']:.2f}:",
            f"has {runner.ROWS} real rows", f"at least {runner.WINDOW} columns wide",
            f"{runner.WINDOW} columns around the largest box", "a block is ten numbers of a name",
            "for n = 1, 3 and 10:", "At most five draws a half", "defect by defect, ten times",
            f"a figure is the mean of {2 * runner.CUTS}.",
            "fewer than ten units of a defect", "names at most one in ten of the usual units",
            "the interval of S lies above 0.50: the outside images would have named the defect; - "
            "it lies below 0.50: they would not; - it holds 0.50: not shown.",
            "if the interval of S lies above 0.50, if no other name does as well",
            f"that of {runner.REPETITIONS:,} repetitions",
            "so that the six cases share an error of 5%",
            f"*k* would be {primary:.2f} and {secondary:.2f}.",
            f"(class token, {invented.SIZE} numbers)", f"It is near {runner.BAR:.2f} if each set",
            f"in {100 * runner.PRIMARY:.2f}% of the worlds for S",
            "in 95% for each of the others", "a truth between {:.2f} and {:.2f}".format(
                *runner.MIDDLE), "together with three labels of the line's own",
            f"the {runner.PAIRS} pairs of a unit",
            f"and {runner.PILOT_REPETITIONS} repetitions in the place of {runner.REPETITIONS:,}.",
            f"For each of these eight settings and each case, {runner.WORLDS} worlds are drawn",
            f"on {runner.NEW_LINES} new lines", f"over {runner.FRAMES} other worlds",
            f'those beside "no label", are at most {runner.ERRORS} of their SDs',
            f"at least {100 * runner.HELD:.0f}% of the intervals of each figure",
            f"lies {runner.FAR:.2f} or more from 0.50 is said on its side in at least "
            f"{100 * runner.TOLD:.0f}% of the worlds",
            "the frame is between {:.2f} and {:.2f} at both".format(*runner.FRAME),
            f"at most {100 * runner.LOADED:.0f}% of the worlds where the name carries nothing",
            f"fewer than four blocks of the new defect (it holds {listed(map(str, halves))})",
            f"if one of {listed([*runner.LOCKED, *runner.FOR_VECTORS])} is not at the version",
            f"An AUROC of {runner.TOO_GOOD} or more"):
        assert says in text, says


def test_the_text_of_the_plan_gives_the_counts_of_the_lists(plan, used):
    text, lists = " ".join(plan.split()), {
        of: runner.read_list(f"{runner.LISTS}/{of}.csv") for of in SETS}

    def groups_of(of, used=lambda r: True):
        out = {}
        for r in lists[of]:
            out.setdefault(r["group"], []).append(r)
        return {g: rows for g, rows in out.items() if any(map(used, rows))}

    def several_names(groups):
        return {g for g, rows in groups.items() if len({r["name"] for r in rows}) > 1}

    assert len(several_names(groups_of("neu_det"))) == 2 and not several_names(groups_of("x_sdd"))
    assert "Two groups have two names." in text
    test = Counter(r["subset"] for r in runner.read_list(runner.SPLIT))["test"]
    assert f"that is not among the {test} that the coil simulator keeps for its test" in text
    # CR7-DET: why a group gives no unit; what its boxes and its images say is not in the lists
    groups = groups_of("cr7_det", lambda r: r["name"] not in runner.LEFT_OUT["cr7_det"])
    units = {u.block for u in runner.listed_units() if u.set == "cr7_det"}
    two = several_names(groups)
    short = {g for g, rows in groups.items() if g not in two | units
             and all(int(r["real_rows"]) != runner.ROWS for r in rows)}
    said = re.search(r"Some groups give no unit: (\d+) have no file of 128 real rows, (\d+) have "
                     r"two names, (\d+) show a strip narrower than the window and seven hold", text)
    assert list(map(int, said.groups())) == [len(short), len(two),
                                             len(groups) - len(units | two | short) - 7]
    # X-SDD: the longest chain of tens, and what the largest block of scratches weighs
    of_a_file = {u.file: u.block for u in runner.listed_units() if u.set == "x_sdd"}
    of_a_group = {r["group"]: of_a_file[r["file"]] for r in lists["x_sdd"]
                  if r["file"] in of_a_file}
    tens = {(of_a_group[r["group"]], r["name"], strips.number(Path(r["file"])) // runner.TEN)
            for r in lists["x_sdd"] if r["group"] in of_a_group}
    assert max(Counter(block for block, _, _ in tens).values()) == 8
    assert "up to eight tens make one block" in text
    largest = max(Counter(u.block for u in used if u.name == SCRATCH).values())
    assert f"In case 2, one block of {largest} units makes a third of S." in text


def test_the_text_of_the_plan_gives_what_was_published_and_what_follows(plan):
    text = " ".join(plan.split())
    rows = [line.strip(" |").split(" | ")
            for line in page("docs/protocols/h7-monitoring.md").splitlines()]
    (nearest, softmax), (its_nearest, its_softmax) = (
        [float(x) for x in of[1:3]] for name in ("rolled-in_scale", "scratches")
        for of in rows if of[0] == name and len(of) == 5)
    assert (f"with an AUROC of {softmax:.3f}, and scratches with {its_softmax:.3f}; the distance "
            f"to the nearest labelled image did with {nearest:.3f} and {its_nearest:.3f}.") in text
    right = [0.8 * share / (0.8 * share + outside.MISTAKES * (1 - share))
             for share in (1 / 7, 0.01)]
    assert (f"a head that names 80% of a defect is right {100 * right[0]:.0f}% of the time when "
            f"the defect is one image in seven, and {100 * right[1]:.0f}% when it is one in a "
            "hundred.") in text
    same = [{(cell.line, cell.unseen), *cell.others.items()} for cell in runner.CELLS]
    pairs = [(i, j) for i in range(6) for j in range(i) if same[i] == same[j]]
    assert pairs == [(3, 1), (4, 2)]
    assert "Cases 2 and 4 use the same images" in text and "so do cases 3 and 5." in text


# -- the pages, after the run ----------------------------------------------------------------------

SAYS = {"above": "would have named it", "below": "would not have named it",
        "not shown": "not shown"}
MINUS = "\u2212"


def a_share(x):
    """At two decimals, or at four where these would hide on which side of the bar it lies."""
    return f"{x:.{2 if abs(x - runner.BAR) >= 0.005 else 4}f}"


def of_a_share(r):
    """The interval of a share, inside 0 to 1."""
    return " to ".join(a_share(min(1.0, max(0.0, r[end]))) for end in ("low", "high"))


def a_gain(r):
    """A difference and its interval, at three decimals, or at five near 0."""
    said = [f"{r[k]:+.{3 if abs(r[k]) >= 0.0005 else 5}f}" if r[k] else "0"
            for k in ("estimate", "low", "high")]
    return said[0], f"{said[1]} to {said[2]}"


def called(head):
    """A head of the summary, as the page names it."""
    if " of " in head:
        name, its = head.rsplit(" of ", 1)
        return f"{SETS[its]}'s {name}"
    return "all its sets" if head == outside.OUTSIDE else f"{SETS[head[:-len(' alone')]]} alone"


@pytest.fixture(scope="module")
def ran():
    summary = json.loads(page(runner.SUMMARY))
    assert summary["protocol"] == {"file": runner.PLAN.protocol,
                                   "sha256": runner.PLAN.protocol_sha256()}
    cells = [summary["cells"][f"{cell.unseen} at {cell.line}"] for cell in runner.CELLS]
    for its in cells:
        s = its["readings"][NAMED]
        assert (s["low"] > runner.BAR, s["high"] < runner.BAR) == (
            s["reading"] == "above", s["reading"] == "below")
        assert its["load"] == runner.would_load(its["readings"], its["other_names_as_good"])
    return summary, cells


def test_the_search_the_pilot_and_the_run_had_the_same_code_units_and_design(ran):
    """What let the run start, by the digests that each of the three wrote."""
    of, search, pilot = ran[0], *(json.loads(page(name)) for name in (runner.SHARED, runner.PILOT))
    files = of["code"]["files"]
    assert search["code"] == pilot["code"] == {
        name: digest for name, digest in files.items() if name.endswith(".py")}
    assert search["units_sha256"] == pilot["units_sha256"] == files[runner.UNITS]
    assert pilot["shared_sha256"] == files[runner.SHARED] == runner.sha256_of(runner.SHARED)
    assert files[runner.PILOT] == runner.sha256_of(runner.PILOT)
    assert (pilot["not_met"], pilot["design"], pilot["units"]) == ([], of["design"], of["units"])


def test_the_tables_of_the_results_give_what_the_run_gave(ran):
    summary, cells = ran
    own = [f"own {n}" for n in runner.OWN]
    first = [row("Case", "The line", "The new defect", "S", "Its interval", "Reading")]
    worth = [row("Case", "AUROC of the outside head", "less no label",
                 *(f"less {n} label{'s' * (n > 1)} of its own" for n in runner.OWN))]
    names = [row("Case", "The right name, at its best", "The best of the other names",
                 "That do as well")]
    usual = [row("Case", "The usual defect that the outside head names most", "Its share",
                 "The nearest of the pairs, cosine", "Its files")]
    for c, (cell, its) in enumerate(zip(runner.CELLS, cells), 1):
        heads, s = its["heads"], its["readings"][NAMED]
        first.append(row(c, SETS[cell.line], cell.unseen, a_share(s["estimate"]), of_a_share(s),
                         SAYS[s["reading"]]))
        gains = [a_gain(its["readings"][rival]) for rival in (NO_LABEL, *own)]
        worth.append(row(c, f"{heads[outside.OUTSIDE]['told apart']:.3f}",
                         *(f"{gain} ({span})".replace("-", MINUS) for gain, span in gains)))
        right = [h for h in heads if h == outside.OUTSIDE or h.endswith(" alone")]
        others = [h for h in heads if " of " in h]
        a, b = (max(some, key=lambda h: heads[h][D]) for some in (right, others))
        names.append(row(c, *(f"{a_share(heads[h][D])} ({called(h)})" for h in (a, b)),
                         f"{sum(heads[h][D] >= heads[a][D] for h in others) or 'none'} of "
                         f"{len(others)}"))
        mistakes = {k: v for k, v in heads[outside.OUTSIDE].items() if k not in (D, "told apart")}
        most, pair = max(mistakes, key=mistakes.get), its["closest"][0]
        usual.append(row(c, most, f"{mistakes[most]:.2f}", f"{pair['cosine']:.3f}",
                         " and ".join(f"`{file}`" for file in pair["files"])))
    every = [row("Taught by", *(f"Case {c}" for c in range(1, 7)))]
    for head, words in ((outside.OUTSIDE, "Outside, all its sets"),
                        *((f"{key} alone", f"Outside, {said} alone") for key, said in SETS.items()),
                        ("outside and own 3", "Outside, with 3 labels of its own"),
                        *((f"own {n}", f"{n} label{'s' * (n > 1)} of its own") for n in runner.OWN),
                        ("softmax", "No label: the softmax"),
                        ("nearest", "No label: the nearest image"),
                        (NO_LABEL, "No label: the two together")):
        every.append(row(words, *(
            f"{its['heads'][head][D]:.2f} / {its['heads'][head]['told apart']:.3f}"
            if head in its["heads"] else "-" for its in cells)))
    results = page(runner.PLAN.protocol).split(runner.PLAN.mark)[1]
    assert rows_of(results) == [*first, *worth, *names, *every, *usual]
    assert (f"at commit `{summary['code']['commit'][:7]}`, in {summary['seconds'] / 60:.0f} "
            "minutes.") in " ".join(results.split())


def of_h10():
    return page("docs/strip-sets.md").split("\n## H10: ")[1]


def test_the_page_of_the_sets_gives_the_six_cases(ran):
    rows = [row("Case", "The line", "The new defect", "Its name elsewhere", "S, its interval",
                "Reading", "AUROC, less that of the novelty score")]
    for c, (cell, its) in enumerate(zip(runner.CELLS, ran[1]), 1):
        s = its["readings"][NAMED]
        rows.append(row(c, SETS[cell.line], cell.unseen,
                        " and ".join(f"{SETS[k]}'s {name}" for k, name in cell.others.items()),
                        f"{a_share(s['estimate'])}, {of_a_share(s)}", SAYS[s["reading"]],
                        ", ".join(a_gain(its["readings"][NO_LABEL]))))
    assert rows_of(of_h10()) == rows
    assert f"]({runner.PLAN.protocol.removeprefix('docs/')})" in of_h10()


def in_cases(numbers):
    *first, last = map(str, numbers)
    return f"in cases {', '.join(first)} and {last}" if first else f"in case {last}"


def cases(cells, what, reading):
    """The cases, from 1, where a figure has a reading."""
    return [c for c, its in enumerate(cells, 1) if its["readings"][what]["reading"] == reading]


def flat(text):
    return " ".join(text.split())


def missing(said, text):
    """The sentences that a text does not hold."""
    return [sentence for sentence in said if sentence not in text]


def test_the_sentences_of_the_results_follow_the_run(ran):
    summary, cells = ran
    text = flat(page(runner.PLAN.protocol).split(runner.PLAN.mark)[1])
    s = [its["readings"][NAMED] for its in cells]
    above, below, neither = (cases(cells, NAMED, reading) for reading in SAYS)
    low, high = runner.MIDDLE
    beyond = [c for c, r in enumerate(s, 1) if not low <= r["estimate"] <= high]
    assert beyond == [c for c, r in enumerate(s, 1) if r["low"] < 0 or r["high"] > 1]
    of_an_sd = (2 * (runner.REPETITIONS - 1)) ** -0.5       # the error of an SD, as a share of it
    k, sd = s[0]["width"], s[0]["sd"]
    judged = sum(its["intervals"][NAMED]["worlds"]
                 for its in json.loads(page(runner.PILOT))["cells"].values())
    larger = judged - np.ceil(runner.PRIMARY * (judged + 1))
    assert larger == 2                                      # k rests on the third largest error
    said = [f"the {runner.PAIRS} nearest pairs of each case.",
            f"Differences of AUROC, each interval at {runner.SECONDARY:.0%} and taken by itself.",
            f"The interval lies above {runner.BAR:.2f} {in_cases(above)}: the outside images would "
            f"have named the defect; it lies below {runner.BAR:.2f} {in_cases(below)}: they would "
            f"not; it holds {runner.BAR:.2f} {in_cases(neither)}, where nothing is shown.",
            f"The six intervals of S share an error of {(1 - runner.PRIMARY) * 6:.0%} where S lies "
            f"between {low:.2f} and {high:.2f}. Nearer to 0 or 1, {in_cases(beyond)}, an interval "
            f"says the side of {runner.BAR:.2f} more surely than the value, and an end that would "
            "lie below 0 or above 1 is written 0 or 1.",
            f"In case 1 the lower end, {s[0]['low']:.4f}, is close to the bar. The SD of "
            f"{runner.REPETITIONS:,} repetitions is known to about {of_an_sd:.0%}, and this alone "
            f"moves the end by {k * sd * of_an_sd:.3f}. *k* is known less well: it rests on the "
            f"third largest of the pilot's {judged} errors, and "
            f"{(s[0]['estimate'] - runner.BAR) / sd / k - 1:.1%} more would bring the end to "
            f"{runner.BAR:.2f}."]
    for rival, words in ((NO_LABEL, '"no label"'), ("own 1", "one label of the line's own"),
                         ("own 3", "three labels of the line's own"),
                         ("own 10", "10 labels of the line's own")):
        better, worse, nothing = (cases(cells, rival, reading) for reading in SAYS)
        parts = [f"{way} {in_cases(which)}" for way, which in (
            ("better", better), ("worse", worse), ("nothing is shown", nothing)) if which]
        said.append(f"Beside {words}, the outside head tells the new defect {'; '.join(parts)}.")
    alone, rest = ([c for c, its in enumerate(cells, 1) if bool(its["other_names_as_good"]) == b]
                   for b in (False, True))
    names = [sum(" of " in head for head in cells[c - 1]["heads"]) for c in alone]
    loads, holds = ([c for c, its in enumerate(cells, 1) if its["load"] == b]
                    for b in (True, False))
    said += [f"I{in_cases(alone)[1:]}, no other name does as well as the right one, out of "
             f"{' and '.join(map(str, names))}. I{in_cases(rest)[1:]}, another name does: nothing "
             "shows there that the right one matters.",
             f"A line would load the outside images before the first coil {in_cases(loads)}. "
             f"I{in_cases(holds)[1:]}: hold the coils, label, and fit again.",
             "the rule is read after the fact, from labels of the new defect that a line does not "
             "have before the first coil."]
    assert missing(said, text) == []


def test_what_is_said_of_a_high_auroc_and_beside_the_expectations(ran):
    cells, text = ran[1], flat(page(runner.PLAN.protocol).split(runner.PLAN.mark)[1])
    high = [c for c, its in enumerate(cells, 1) if its["too_good"]]
    assert {head for its in cells for head in its["too_good"]} == {"outside and own 3"}
    assert (len(high), runner.PAIRS) == (2, 20)
    own = [f"{cells[c - 1]['heads']['own 3']['told apart']:.3f}" for c in high]
    s = [its["readings"][NAMED]["estimate"] for its in cells]
    scratch, inclusion = cells[1]["heads"], [cells[c]["heads"][outside.OUTSIDE] for c in (2, 4)]
    apart = [i["told apart"] for i in inclusion]
    assert np.argmax(s) == 1 and max(apart) < 0.5 and scratch["neu_det alone"][D] > runner.BAR
    assert cells[0]["other_names_as_good"] == AS_GOOD
    assert cases(cells, NAMED, "above") == [1, 2] and cases(cells, NAMED, "below") == [3, 5, 6]
    said = [f"An AUROC of {runner.TOO_GOOD} or more was reached {in_cases(high)}, by the outside "
            "images together with three labels of the line's own; these three labels alone reach "
            f"{' and '.join(own)}. The twenty nearest pairs of each of these two cases were looked "
            "at, side by side: none is one photograph.",
            f"Scratch at X-SDD does best, as expected: S is {s[1]:.2f}. CR7-DET alone gives "
            f"{scratch['cr7_det alone'][D]:.2f} there. NEU-DET alone was expected to fail there,",
            f"It does not: it gives {scratch['neu_det alone'][D]:.2f}, for which no interval was "
            f"planned. Pits were expected to fail, and they do: S is {s[5]:.2f}, and its interval "
            f"lies below {runner.BAR:.2f}. Scale and inclusion were open. Scale is named, S being "
            f"{s[0]:.2f}, but two other names of NEU-DET do as well. Inclusion is not, on either "
            f"line: S is {s[2]:.2f} and {s[4]:.2f}, and the AUROC {apart[0]:.3f} and "
            f"{apart[1]:.3f}. A head taught by the inclusions of the other sets ranks a usual "
            "image above one of the line's inclusions more often than below. \"No label\" was "
            "expected to be hard to beat: the outside head is shown better than it "
            f"{in_cases(cases(cells, NO_LABEL, 'above'))} only."]
    assert missing(said, text) == []


#: The names of NEU-DET that name the scale of X-SDD at least as often as its rolled-in scale does.
AS_GOOD = ["crazing of neu_det", "pitted_surface of neu_det"]


def test_what_the_page_of_the_sets_says_of_the_six_cases(ran):
    summary, cells = ran
    text = flat(of_h10())
    s = [its["readings"][NAMED] for its in cells]
    assert [its["load"] for its in cells] == [False, True, False, False, False, False]
    assert [cases(cells, NAMED, reading) for reading in SAYS] == [[1, 2], [3, 5, 6], [4]]
    assert [cases(cells, NO_LABEL, reading) for reading in SAYS] == [[2], [3, 5, 6], [1, 4]]
    assert [c for c, its in enumerate(cells, 1) if not its["other_names_as_good"]] == [2, 4]
    assert cells[0]["other_names_as_good"] == AS_GOOD and outside.MISTAKES == 0.10
    assert cases(cells, "own 10", "below") == [1, 2, 3, 4, 5, 6]
    others = sum(" of " in head for head in cells[1]["heads"])
    rests_on = summary["units"]["x_sdd"][runner.CELLS[1].unseen]
    assert (others, rests_on["blocks"]) == (9, 8)           # in words below
    mistakes = {k: v for k, v in cells[1]["heads"][outside.OUTSIDE].items()
                if k not in (D, "told apart")}
    assert max(mistakes, key=mistakes.get) == "slag inclusion"
    named, (low, high) = s[1]["estimate"], runner.MIDDLE
    right = [named * n / (named * n + outside.MISTAKES * (1 - n)) for n in (1 / 7, 1 / 100)]
    beyond = [c for c, r in enumerate(s, 1) if not low <= r["estimate"] <= high]
    said = ["**For the scratches of X-SDD, yes. For its scale, yes too, but two other names do as "
            "well. For inclusions and pits, no. For the linear defects of CR7-DET, it is not "
            "shown.**",
            "to one image in ten of the usual defects, on average over these defects. The images "
            f"*would have named* the defect if the interval of *S* lies above {runner.BAR:.2f}, "
            f"and would not if it lies below; if it holds {runner.BAR:.2f}, this is *not shown*.",
            "**By the plan's rule, a line would load the outside images, before a first coil "
            "shows the defect, in one case of six**: the scratches of X-SDD (case 2). They are "
            "named, none of the nine other names of these sets does as well, and the images tell "
            "them better than the novelty score does. Even so, this head also calls "
            f"{mistakes['slag inclusion']:.0%} of the slag inclusions scratches. The case rests "
            f"on {rests_on['units']} images in eight blocks, each of which may be one coil.",
            f"In case 1, the interval of *S* barely lies above {runner.BAR:.2f}: it starts at "
            f"{s[0]['low']:.3f}. NEU-DET's crazing and its pitted surface name this scale at least "
            "as often as its rolled-in scale does, so nothing shows that the right name matters.",
            "The inclusions of the other sets name neither X-SDD's nor CR7-DET's (cases 3 and 5), "
            "and NEU-DET's pitted surface does not name CR7-DET's pits (case 6): *S* is "
            f"{s[2]['estimate']:.2f}, {s[4]['estimate']:.2f} and {s[5]['estimate']:.2f}. In these "
            "three cases the novelty score does better. In case 4, *S* is not shown to lie above "
            f"{runner.BAR:.2f}, though no other name does as well.",
            "Ten labels of the line's own tell the new defect better than the outside images in "
            f"each case, three do {in_cases(cases(cells, 'own 3', 'below'))}, and a single one "
            f"{in_cases(cases(cells, 'own 1', 'below'))}.",
            f"in case 2, {right[0]:.0%} if the new defect is one image in seven, and "
            f"{right[1]:.0%} if it is one in a hundred. The bar of one in ten was set on the "
            "tested images themselves.",
            f"The six intervals of *S* share an error of {(1 - runner.PRIMARY) * 6:.0%} where *S* "
            f"lies between {low:.2f} and {high:.2f}; nearer to 0 or 1, {in_cases(beyond)}, an "
            f"interval tells the side of {runner.BAR:.2f} more surely than the value. The other "
            f"intervals are at {runner.SECONDARY:.0%}, each taken by itself."]
    assert missing(said, text) == []


def test_the_list_of_the_protocols_gives_the_reading_of_h10(ran):
    cells = ran[1]
    given = "; ".join(f"{said} {in_cases(cases(cells, NAMED, reading))}"
                      for reading, said in SAYS.items())
    loads = [c for c, its in enumerate(cells, 1) if its["load"]]
    line, = (x for x in page("docs/protocols/README.md").splitlines()
             if x.startswith("| [H10](h10-outside-names.md) |"))
    assert f"| {given}; a line would load the images {in_cases(loads)} |" in line
    named = cases(cells, NAMED, "above")
    assert set(named) <= set(cases(cells, "own 3", "below"))
    assert cells[0]["other_names_as_good"] == AS_GOOD
    assert (f"| no such rule; in case 1, two other names do as well as the right one; "
            f"{in_cases(named)}, three labels of the line's own tell the defect better; its "
            "section says both |") in line


def test_the_pages_of_the_sets_say_what_h10_read(ran):
    """It reads the units of three sets, and scores those of the two that play the line."""
    assert {cell.line for cell in runner.CELLS} == {"x_sdd", "cr7_det"}
    told = flat(page("docs/strip-sets.md"))
    assert (f"looked for one, on the {len(runner.listed_units()):,} images that it takes from the "
            "three sets, and found no photograph that two of them hold.") in told
    assert ("every score on real images in this repository, but those of "
            "[H10](protocols/h10-outside-names.md), comes from NEU-DET") in flat(
                page("docs/neu-photographs.md"))
