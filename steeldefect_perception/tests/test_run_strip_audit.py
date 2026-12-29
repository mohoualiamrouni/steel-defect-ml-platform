"""The audit of the two public strip sets (experiments/strips/run_strip_audit.py) and its figure
(draw_strip_cut.py): on a small set drawn here and coded in JPEG as theirs are, and the tracked
lists against the tracked counts."""
import csv
import dataclasses
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import draw_strip_cut
import run_strip_audit as runner
from steeldefect_perception import strips
from steeldefect_perception.tests.test_strips import (_coded, _label, _mirrored, _scratched,
                                                      _strip, _window)


def _save(path, grey):
    path.parent.mkdir(parents=True, exist_ok=True)
    options = {} if path.suffix == ".png" else {"quality": 75}
    Image.fromarray(grey).save(path, **options)


@pytest.fixture
def small(tmp_path, monkeypatch):
    """Eight files of CR7-DET's kind: three windows of a strip, the second filed under another name;
    a strip that ends at column 100; one image twice; and two windows of a photograph of 700 rows.
    Five images of X-SDD's kind: one image twice, which is its own mirror copy, two photographs
    that follow each other, and one of another size."""
    one, pit, photograph = _strip(0), _window(_strip(3), 0), _strip(2, 700, 700)
    images = {"dents1": _mirrored(_window(one, 0)), "linear4": _mirrored(_window(one, 100)),
              "dents2": _mirrored(_window(one, 400)), "pits2": _mirrored(pit),
              "pits3": _mirrored(pit), "pits1": _mirrored(_window(_strip(1, 100), 0)),
              "punching1": photograph[:400, :400], "punching2": photograph[200:600, 100:500]}
    noise = np.random.default_rng(9).normal(0, 5, (400, 400))    # on the copies of one file alone
    noise[136:264] = 0
    images["dents2"] = np.clip(images["dents2"] + noise, 0, 255).astype(np.uint8)
    # a dent on the columns that the first two windows share, drawn on the real rows and on their
    # upper copy, a line in the second; a line on those of the last two, drawn on the upper copy too
    # in the third; a dent there, in one alone
    boxes = {"dents1": [(1, 300, 150, 340, 170), (1, 300, 102, 340, 122)],
             "linear4": [(5, 201, 150, 241, 170), (5, 320, 200, 380, 210)],
             "dents2": [(1, 50, 230, 90, 250), (5, 21, 200, 81, 211), (5, 21, 61, 81, 72)],
             "pits1": [(3, 10, 140, 20, 150)],
             "pits2": [(3, 10, 140, 30, 160), (6, 200, 140, 390, 260)],
             "pits3": [(3, 12, 140, 36, 160), (6, 300, 140, 398, 260)],
             "punching1": [(4, 150, 250, 190, 290)], "punching2": [(4, 51, 50, 91, 90)]}
    cr7, xsdd = tmp_path / "lengzha", tmp_path / "datas"
    (cr7 / "label").mkdir(parents=True)
    for stem, grey in images.items():
        _save(cr7 / "image" / f"{stem}.jpg", grey)
        _label(cr7 / "label" / f"{stem}.txt", *boxes[stem])
    along, half = _strip(7, 128, 232), _strip(5, 64)
    twice = np.hstack([half, half[:, ::-1]])
    for file, grey in (("red iron/1.jpg", twice), ("red iron/2.jpg", twice),
                       ("finishing roll printing/3.png", _strip(6, 122)),
                       ("slag inclusion/4.jpg", along[:128]),
                       ("slag inclusion/5.jpg", along[104:])):
        _save(xsdd / file, grey)
    monkeypatch.setattr(strips, "CR7_DET", dataclasses.replace(strips.CR7_DET, images=8))
    monkeypatch.setattr(strips, "X_SDD", dataclasses.replace(strips.X_SDD, images=5))
    monkeypatch.setattr(runner, "HERE", tmp_path)
    monkeypatch.setattr(runner, "MANIFESTS", tmp_path / "manifest")
    monkeypatch.setattr(runner, "SUMMARY", tmp_path / "results" / "summary.json")
    return ["--cr7-det", str(cr7), "--x-sdd", str(xsdd)], tmp_path


def _rows(path):
    with open(path, encoding="utf-8", newline="") as fh:
        return {r["file"]: r for r in csv.DictReader(fh)}


def _counted(folder, key="cr7_det"):
    return json.loads((folder / "results" / "summary.json").read_text("utf-8"))["sets"][key]


def test_the_counts_of_a_small_set(small):
    arguments, folder = small
    assert runner.main(arguments) == 0
    of = _counted(folder)
    assert of["real_rows"] == {"0 to 399": 2, "136 to 263": 6}
    mirror = {f.path.stem: float(strips.mirrors(strips.read_grey(f.path))[1].max())
              for f in strips.list_images(strips.CR7_DET, arguments[1])}
    others = [mirror.pop(stem) for stem in ("punching1", "punching2")]
    assert mirror["dents1"] > 0.95 > mirror["dents2"] > 0.5 > 0.4 > max(others) > min(others)
    assert of["mirror"] == {"weakest_of_the_mirrored": round(mirror["dents2"], 3),
                            "strongest_of_the_others": round(max(others), 3)}
    along, both = of["same_pixels"]["mirrored"], of["same_pixels"]["others"]
    assert (along["pairs"], along["same_image"], along["moved_by_multiples_of_4"],
            along["moved_otherwise"]) == (3, 1, 2, 0)
    assert along["commonest_moves"] == [[0, 100, 1], [0, 300, 1]]
    assert (both["pairs"], both["same_image"], both["commonest_moves"]) == (1, 0, [[200, 100, 1]])
    for links in (along, both):
        assert strips.SAME < links["weakest_correlation"] < 0.98
        assert 0.3 < links["largest_gap"] < strips.NEAR
    assert of["pieces"] == {
        "all": 4, "files_seen_again_in_a_split_by_file": 0.768, "files_in_a_piece_of_several": 7,
        "by_files": {"1": 1, "2": 2, "3": 1},
        "under_several_names": [["dents1", "dents2", "linear4"]]}
    # 800 columns of 128 rows, twice 400, and two squares of 400 less their 200 x 300 in common
    real = 128 * 400 * 6 + 2 * 400 ** 2
    assert of["pixels"] == {
        "real": round(real / (8 * 400 ** 2), 3), "distinct_of_the_real": round(
            (128 * 1600 + 2 * 400 ** 2 - 200 * 300) / real, 3)}
    # two boxes are copies; the line, the pit and the hole that two files show are one defect each;
    # the dent of the first two windows bears a name in each, and stays two; the two boxes of
    # macular overlap by 90 columns of 198, the two of the pit by 18 of 26, and one of macular
    # reaches the file's edge
    assert of["boxes"] == {
        "in_the_files": 14, "on_real_rows": 12, "defects": 9,
        "of_another_name_than_the_file": 4, "files_with_a_box_of_another_name": 3,
        "defects_at_another_overlap": {"any": 8, "0.7": 10}, "cut_at_the_left_or_the_right": 1,
        "cut_at_the_first_or_the_last_real_row": 0, "cut": 1}
    assert of["names"] == {name: dict(zip(
        ("files", "mirrored", "pieces", "groups_by_marks", "reach_beyond_the_strip",
         "photographs_that_follow_each_other", "boxes", "boxes_on_real_rows", "defects"), counts))
        for name, counts in {
        "dents": (2, 2, 1, 1, 0, 0, 3, 2, 2), "linear": (1, 1, 1, 1, 0, 0, 4, 3, 2),
        "pits": (3, 3, 2, 2, 1, 0, 3, 3, 2), "punching": (2, 0, 1, 1, 0, 0, 2, 2, 1)}.items()}
    assert of["list_sha256"] == hashlib.sha256(
        (folder / "manifest" / "cr7_det.csv").read_bytes()).hexdigest()


def _with_the_next_photograph(folder, noise, first="linear7", then="linear8"):
    """Three files more: a window of a photograph, and two of the one taken 114 rows further on."""
    cr7, strip = folder / "lengzha", _strip(8, 700, 242)
    second = strip[114:] + np.random.default_rng(3).normal(0, noise, (128, 700))
    second = np.clip(second, 0, 255).astype(np.uint8)
    for stem, photograph, start in ((first, strip[:128], 0), (then, second, 0),
                                    ("dents9", second, 88)):
        _save(cr7 / "image" / f"{stem}.jpg", _mirrored(_window(photograph, start)))
        _label(cr7 / "label" / f"{stem}.txt", (5, 10, 150, 60, 170))
    strips.CR7_DET = dataclasses.replace(strips.CR7_DET, images=11)


def test_the_photograph_that_follows_is_another_piece_of_the_same_group(small):
    """Two photographs 114 rows apart share 14 rows, whose grain agrees in part: too little for the
    lead of a mark, and enough where the second one is expected. The mirrored files that hold them
    show one place, and not the same photograph. A dent, and all that is filed with it, joins the
    group of the other dents."""
    arguments, folder = small
    _with_the_next_photograph(folder, noise=32)
    assert runner.main(arguments) == 0
    of, rows = _counted(folder), _rows(folder / "manifest" / "cr7_det.csv")
    assert {n: (rows[f"image/{n}.jpg"]["piece"], rows[f"image/{n}.jpg"]["group"])
            for n in ("linear7", "linear8", "dents9", "dents1", "pits3")} == {
        "linear7": ("linear7", "dents1"), "linear8": ("dents9", "dents1"),
        "dents9": ("dents9", "dents1"), "dents1": ("dents1", "dents1"),
        "pits3": ("pits2", "pits2")}
    marks = of["one_mark"]
    assert marks["between_two_pieces"] == {
        "pairs": 2, "pairs_of_pieces": 1, "by_name": {"linear": 1}}
    # linear7 and linear8 are numbered as they follow each other; dents9 has another name
    assert marks["photographs_that_follow_each_other"] == {
        "pairs": 2, "under_the_lead_of_a_mark": 2, "rows_on": {"least": 114, "most": 114},
        "columns_aside": {"median": 88, "most": 88}, "by_rows": {"114": 2}, "numbered": {
            "100": {"later": 1, "earlier": 0}, "50": {"later": 1, "earlier": 0}}}
    assert {n: k["photographs_that_follow_each_other"] for n, k in of["names"].items()} == {
        "dents": 0, "linear": 1, "pits": 0, "punching": 0}
    assert of["beside_chance"]["photographs_that_follow_each_other"] == {
        "images": 2, "left_to_right": 0, "upside_down": 0, "both": 0}
    # by their marks they are two groups; the name of one print makes them one
    assert (of["pieces"]["all"], marks["groups_by_marks"], marks["groups"]) == (6, 5, 4)
    assert of["names"]["dents"]["groups_by_marks"] == 2
    assert of["same_pixels"]["mirrored"]["pairs"] == 4
    # 2 test files in 11: 8 files share pixels with one other, linear4 with two; two more marks, of
    # two pieces, make linear7, linear8 and dents9 files of two pairs
    assert of["pieces"]["files_seen_again_in_a_split_by_file"] == round((8 * 0.9 + 1) / 11, 3)
    assert marks["files_seen_again_in_a_split_by_file"] == round((6 * 0.9 + 4) / 11, 3)


@pytest.mark.parametrize("lead, way, pairs", [
    (100.0, "later", 2), (99.9, "later", 1), (50.0, "later", 1), (49.9, "later", 0),
    (100.0, "earlier", 2), (99.9, "earlier", 0)])
def test_less_is_enough_when_the_numbers_follow_too(small, monkeypatch, lead, way, pairs):
    """linear8 comes just after linear7, or just before. dents9, which is as far from it, has
    another name. What the numbers say is counted for the pairs that are not kept too."""
    arguments, folder = small
    stems = ("linear7", "linear8") if way == "later" else ("linear8", "linear7")
    _with_the_next_photograph(folder, 32, *stems)
    search = strips.same_marks

    def with_this_lead(images, least, *how, **step):
        return [k for k in (k._replace(lead=lead) if abs(k.rows) == 114 else k
                            for k in search(images, least, *how, **step)) if k.lead >= least]

    monkeypatch.setattr(strips, "same_marks", with_this_lead)
    assert runner.main(arguments) == 0
    of = _counted(folder)["one_mark"]
    follow = of["photographs_that_follow_each_other"]
    assert follow["pairs"] == of["between_two_pieces"]["pairs"] == pairs
    assert follow["numbered"] == {str(level): {"later": 0, "earlier": 0, way: int(lead >= level)}
                                  for level in (100, 50)}


def test_a_faithful_second_photograph_is_another_piece_all_the_same(small):
    """The rows that both show pass the two levels of the same pixels. But a mirrored file holds all
    the rows of its photograph: a window 114 rows further on was cut from another one."""
    arguments, folder = small
    _with_the_next_photograph(folder, noise=3)
    real = [strips.read_grey(folder / "lengzha" / "image" / f"{n}.jpg")[136:264]
            for n in ("linear7", "linear8")]
    ((_, _, rows, _, alike, gap),) = strips.same_pixels(real, strips.same_marks(real, strips.LEAD))
    assert rows == 114 and alike >= strips.SAME and gap < strips.NEAR
    assert runner.main(arguments) == 0
    listed = _rows(folder / "manifest" / "cr7_det.csv")
    assert {n: listed[f"image/{n}.jpg"]["piece"] for n in ("linear7", "linear8", "dents9")} == {
        "linear7": "linear7", "linear8": "dents9", "dents9": "dents9"}
    with pytest.raises(ValueError, match="linear7, linear8 do not show one piece"):
        draw_strip_cut.windows(folder / "lengzha", ("linear7", "linear8"))


def test_the_controls_read_what_the_search_reads(small, monkeypatch):
    """The turned copies are those of the images that were searched, from the same lead and with the
    same names; and the windows that are cut again are searched from the lead of a mark, as two
    files of one name."""
    asked, search = [], strips.same_marks

    def noted(images, least, names=None, turned=None):
        asked.append((len(images), sorted({i.shape for i in images}), least,
                      names and tuple(names), turned))
        return search(images, least, names, turned)

    monkeypatch.setattr(strips, "same_marks", noted)
    assert runner.main(small[0]) == 0
    both = [(128, 400), (400, 400)]                       # the real rows, not the files
    names = ("dents",) * 2 + ("linear",) + ("pits",) * 3 + ("punching",) * 2
    assert [k[1:] for k in asked if k[0] == 8] == [
        (both, 50, names, turned)
        for turned in (None, np.fliplr, np.flipud, runner.turned_both_ways)]
    small_ones = [(128, 122), (128, 128)]
    names = ("finishing roll printing",) + ("red iron",) * 2 + ("slag inclusion",) * 2
    assert [k[1:] for k in asked if k[0] == 5] == [
        (small_ones, 100, names, turned)
        for turned in (None, np.fliplr, np.flipud, runner.turned_both_ways)]
    again = [k for k in asked if k[1][0][1] == 296]
    assert len(again) == 8 and {k[2:] for k in again} == {(strips.LEAD, None, None)}
    assert sorted(k[1][0][0] for k in again) == [128] * 6 + [400] * 2
    after = [k for k in asked if k[0] == 2 and k not in again]
    assert after and {k[2:] for k in after} == {(100, None, None)}
    image = np.arange(6).reshape(2, 3)
    assert runner.turned_both_ways(image).tolist() == [[5, 4, 3], [2, 1, 0]]


def _marks(*pairs):
    return [strips.Mark(a, b, 0, 0, lead) for a, b, lead in pairs]


def _apart(_):
    """The rule of files that no photograph follows."""
    return False


def test_the_files_that_show_one_mark_are_counted():
    files = _files("pits", "pits", "linear", "pits", "linear", "dents", "dents")
    found = _marks((0, 1, 300.0), (0, 2, 149.9), (3, 4, 150.0), (1, 2, 100.0))
    marks = runner.marks_of(found, _apart)
    assert marks == [found[0], found[2]]
    group, of = runner.one_mark(strips.CR7_DET, files, marks, _apart)
    assert group.tolist() == [0, 0, 2, 3, 3, 5, 5]              # the dents are one print
    assert of == {
        "pairs_compared": 21, "pairs_with_one_mark": 2, "under_two_names": 1, "groups_by_marks": 5,
        "groups": 4, "files_in_a_group_of_several": 6,
        "files_seen_again_in_a_split_by_file": pytest.approx(4 / 7),
        "photographs_that_follow_each_other": {"pairs": 0, "under_the_lead_of_a_mark": 0}}


def test_the_pairs_of_two_pieces_are_counted_beside_what_chance_gives(monkeypatch):
    """Those of one tool apart, and those of photographs that would follow each other; and the pairs
    of one piece not at all, turned or not."""
    asked = []

    def marks(images, least, names, turned):
        asked.append((len(images), least, names, turned))
        return _marks((0, 1, 900.0), (0, 2, 149.94), (3, 4, 240.0), (5, 6, 100.0), (4, 5, 120.0),
                      (2, 7, 99.9))

    monkeypatch.setattr(strips, "same_marks", marks)
    files = _files("pits", "pits", "linear", "punching", "punching", "dents", "dents", "linear",
                   "linear")
    found = _marks((0, 1, 900.0), (0, 2, 200.0), (1, 2, 300.0), (3, 4, 199.9), (4, 5, 250.0),
                   (5, 6, 150.0), (2, 7, 99.9), (2, 8, 60.0), (7, 8, 99.9))
    piece = np.array([0, 0, 2, 3, 4, 5, 6, 7, 8])
    after = {(0, 1), (1, 2), (5, 6), (2, 8)}
    of = runner.beside_chance(strips.CR7_DET, files, [None] * 9, found, piece,
                              lambda k: (k.a, k.b) in after, 50)
    # a hole and a dent are of two tools: they are with the others
    copies = {"left_to_right": np.fliplr, "upside_down": np.flipud,
              "both": runner.turned_both_ways}
    assert asked == [(9, 50, [f.name for f in files], turned) for turned in copies.values()]
    named = "the_others_of_one_name_that_do_not_follow_each_other"
    assert of.pop(named) == {"images": {}, **dict.fromkeys(copies, {})}
    assert of.pop("the_others_with_one_mark_at_the_same_rows") == 3  # (0, 2), (1, 2) and (4, 5)
    more = _marks((2, 7, 100.0), (2, 8, 100.0), (7, 8, 400.0), (0, 1, 500.0), (3, 4, 500.0))
    assert runner.beside_chance(strips.CR7_DET, files, [None] * 9, more, piece,
                                lambda k: (k.a, k.b) in after, 50)[named] == {
        "images": {"linear": 2}, **dict.fromkeys(copies, {})}

    def beside(**by_level):            # the pairs of the images, then those that each copy gives
        return {level[1:]: {"images": images, **dict.fromkeys(copies, turned)}
                for level, (images, turned) in by_level.items()}

    assert of == {
        "pairs_compared": 35, "strongest_of_the_others": dict.fromkeys(copies, 149.9),
        "photographs_that_follow_each_other": {"images": 3, **dict.fromkeys(copies, 1)},
        "pairs_from": {
            "dents": beside(_100=(1, 1), _150=(1, 0), _200=(0, 0), _250=(0, 0), _300=(0, 0)),
            "punching": beside(_100=(1, 1), _150=(1, 1), _200=(0, 1), _250=(0, 0), _300=(0, 0)),
            "the_others": beside(_100=(3, 2), _150=(3, 0), _200=(3, 0), _250=(2, 0), _300=(1, 0))}}
    # X-SDD has other tools
    asked.clear()
    names = ["red iron"] * 8
    of = runner.beside_chance(strips.X_SDD, _files(*names), [None] * 8, [], piece[:8], _apart, 100)
    assert asked == [(8, 100, names, turned) for turned in copies.values()]
    assert of["strongest_of_the_others"] == dict.fromkeys(copies, 240.0)
    assert list(of["pairs_from"]) == ["finishing roll printing", "the_others"]


def test_what_a_camera_s_own_pattern_would_link_is_counted(monkeypatch):
    """Two photographs at the same rows, from the lead of a mark on, and no two prints of a tool."""
    monkeypatch.setattr(strips, "same_marks", lambda *_: [strips.Mark(0, 1, 0, 0, 900.0)])
    found = [strips.Mark(0, 1, rows, columns, lead) for rows, columns, lead in (
        (0, 0, 150.0), (2, -200, 300.0), (-2, 40, 150.0), (3, 0, 900.0), (-3, 0, 900.0),
        (0, 0, 149.9))]
    for names, counted in ((("pits", "pits"), 3), (("dents", "pits"), 3), (("dents", "dents"), 0)):
        of = runner.beside_chance(strips.CR7_DET, _files(*names), [None] * 2, found,
                                  np.arange(2), _apart, 50)
        assert of["the_others_with_one_mark_at_the_same_rows"] == counted


def _files(*names):
    """Files numbered from 0 on, under these names."""
    return [strips.ImageFile(str(i), name, Path(f"{i}.jpg")) for i, name in enumerate(names)]


def test_photographs_whose_numbers_follow_are_linked_from_less():
    """X-SDD's files are numbered along the strip: a later one that starts 90 rows further down is
    expected to overlap. The print of a roll, which comes back anywhere, says nothing of it."""
    files = _files(*["red iron"] * 11, "slag inclusion", *["finishing roll printing"] * 3)
    after = [strips.Mark(0, 1, 90, -40, 130.0), strips.Mark(0, 9, 104, 0, 130.0),
             strips.Mark(2, 3, 100, 0, 240.0)]
    apart = [strips.Mark(7, 8, 20, 60, 150.0)]
    other = [strips.Mark(0, 2, 89, 0, 149.0), strips.Mark(0, 10, 104, 0, 130.0),
             strips.Mark(10, 11, 104, 0, 130.0), strips.Mark(4, 5, -90, 0, 126.0),
             strips.Mark(5, 6, -89, 0, 126.0), strips.Mark(12, 13, 104, 0, 130.0),
             strips.Mark(13, 14, -104, 0, 130.0)]
    found = after + apart + other

    def way(k):
        return runner.along_x_sdd(k, files) * runner.order(k, files, runner.NEXT)

    assert [way(k) for k in found] == [1, 1, 1, 0, 0, 0, 0, -1, 0, 0, 0]
    assert runner.numbered(found, files, runner.NEXT, [126, 130, 240]) == {
        "126": {"later": 6, "earlier": 3}, "130": {"later": 6, "earlier": 1},
        "240": {"later": 1, "earlier": 0}}

    def next_to(k):
        return way(k) == 1

    marks = runner.marks_of(found, next_to)
    assert marks == after + apart
    group, of = runner.one_mark(strips.X_SDD, files, marks, next_to)
    assert group.tolist() == [0, 0, 2, 2, 4, 5, 6, 7, 7, 0, 10, 11, 12, 12, 12]
    assert of["photographs_that_follow_each_other"] == {
        "pairs": 3, "under_the_lead_of_a_mark": 2, "rows_on": {"least": 90, "most": 104},
        "columns_aside": {"median": 0, "most": 40}}


def test_a_photograph_that_follows_is_known_by_its_place_and_its_number():
    """In X-SDD by both. In CR7-DET the place is enough from a lead of 100 on."""
    files = [strips.ImageFile(str(n), name, Path(f"{name}{n}.jpg")) for name, n in (
        ("pits", 20), ("pits", 29), ("pits", 30), ("pits", 32), ("pits", 33), ("dents", 21))]
    for b, rows, lead, x_sdd, cr7_det in (
            (1, 114, 120.0, True, True), (2, 114, 120.0, False, True),
            (5, 114, 120.0, False, True), (1, -114, 120.0, False, True),
            (1, 89, 120.0, False, False), (1, 0, 900.0, False, False),
            (1, 114, 99.9, True, True), (3, 114, 99.9, False, True), (4, 114, 99.9, False, False),
            (1, -114, 99.9, False, False), (5, 114, 99.9, False, False)):
        k = strips.Mark(0, b, rows, 0, lead)
        assert runner.next_in_x_sdd(k, files) is x_sdd, k
        assert runner.next_in_cr7_det(k, files, [128] * 6) is cr7_det, k
        assert not runner.next_in_cr7_det(k, files, [400] * 6)


def test_the_photographs_of_cr7_det_follow_each_other_every_111_to_120_rows():
    """Either way; one of 244 rows, or of 400, has no known step."""
    heights = [128, 128, 244, 400, 400]
    assert [rows for rows in range(-130, 131)
            if runner.along_cr7_det(strips.Mark(0, 1, rows, 60, 100.0), heights)] == [
        *range(-120, -110), *range(111, 121)]
    assert not any(runner.along_cr7_det(strips.Mark(a, b, 114, 0, 100.0), heights)
                   for a, b in ((0, 2), (2, 1), (1, 3), (3, 4)))


def test_the_later_number_is_that_of_the_photograph_further_down():
    files = [strips.ImageFile(str(n), name, Path(f"{name}{n}.jpg")) for name, n in (
        ("pits", 20), ("pits", 32), ("pits", 33), ("dents", 21))]
    for a, b, rows, found in ((0, 1, 114, 1), (1, 0, -114, 1), (0, 1, -114, -1), (1, 0, 114, -1),
                              (1, 2, 8, 1), (0, 2, 114, 0), (0, 3, 114, 0), (0, 1, 0, 0),
                              (0, 0, 114, 0)):
        assert runner.order(strips.Mark(a, b, rows, 0, 60.0), files, 12) == found, (a, b, rows)


def test_two_photographs_numbered_the_other_way_round_are_counted(small):
    """The second one before the first: no order along the strip links them, their lead does."""
    arguments, folder = small
    along = _strip(12, 128, 232)
    for file, rows in (("6.jpg", 104), ("7.jpg", 0)):
        _save(folder / "datas" / "surface scratch" / file, along[rows:rows + 128])
    strips.X_SDD = dataclasses.replace(strips.X_SDD, images=7)
    assert runner.main(arguments) == 0
    of = _counted(folder, "x_sdd")
    assert of["names"]["surface scratch"]["pairs_with_one_mark"] == 1
    follow = of["one_mark"]["photographs_that_follow_each_other"]
    assert follow["pairs"] == 1 and follow["numbered"] == {"100": {"later": 1, "earlier": 1}}


def test_a_split_by_file_leaves_this_share_of_its_test_files_seen():
    pairs = [strips.Mark(a, b, 0, 0, 1.0) for a, b in ((0, 1), (1, 2), (0, 1))]
    # 10 files, 2 for the test: a file of one pair is seen again unless the other one is the
    # second test file (1 in 9); a file of two pairs always is
    assert runner.seen_again(10, pairs) == pytest.approx((2 * 8 / 9 + 1) / 10)
    assert runner.seen_again(10, []) == 0
    # the same by drawing the splits
    rng, seen = np.random.default_rng(0), []
    pairs = [strips.Mark(int(a), int(b), 0, 0, 1.0)
             for a, b in rng.integers(0, 40, (30, 2)) if a != b]
    for _ in range(4000):
        test = set(rng.permutation(40)[:8].tolist())
        seen.append(len({f for k in pairs for f, g in ((k.a, k.b), (k.b, k.a))
                         if f in test and g not in test}) / 8)
    assert runner.seen_again(40, pairs) == pytest.approx(np.mean(seen), abs=0.01)


def test_a_box_at_an_edge_of_what_the_file_shows_is_cut():
    inside = strips.Box("pits", 2.1, 2.1, 397.9, 125.9)
    boxes = [[inside, inside._replace(x0=2), inside._replace(x1=398), inside._replace(y0=2)],
             [inside._replace(y1=126), inside._replace(y1=126, x0=0), inside._replace(y1=242),
              inside._replace(x0=0, y0=0)]]
    assert runner.cut_boxes(boxes, [128, 244]) == {
        "cut_at_the_left_or_the_right": 4, "cut_at_the_first_or_the_last_real_row": 3, "cut": 6}
    assert runner.cut_boxes([[], []], [128, 244]) == {
        "cut_at_the_left_or_the_right": 0, "cut_at_the_first_or_the_last_real_row": 0, "cut": 0}


def test_the_list_gives_the_place_of_each_file_in_its_piece(small):
    arguments, folder = small
    runner.main(arguments)
    rows = _rows(folder / "manifest" / "cr7_det.csv")
    assert {n: (r["piece"], r["row_in_piece"], r["column_in_piece"]) for n, r in rows.items()} == {
        "image/dents1.jpg": ("dents1", "0", "0"), "image/linear4.jpg": ("dents1", "0", "100"),
        "image/dents2.jpg": ("dents1", "0", "400"), "image/pits1.jpg": ("pits1", "0", "0"),
        "image/pits2.jpg": ("pits2", "0", "0"), "image/pits3.jpg": ("pits2", "0", "0"),
        "image/punching1.jpg": ("punching1", "0", "0"),
        "image/punching2.jpg": ("punching1", "200", "100")}
    assert {n: (r["first_real_row"], r["real_rows"], r["columns_beyond_strip"], r["boxes"])
            for n, r in rows.items() if "s1" in n or "g1" in n} == {
        "image/dents1.jpg": ("136", "128", "0", "1"), "image/pits1.jpg": ("136", "128", "300", "1"),
        "image/punching1.jpg": ("0", "400", "0", "1")}


def test_windows_cut_again_from_the_files_are_found(small):
    """The file whose strip ends at column 100 shows none on the columns that are compared."""
    arguments, folder = small
    runner.main(arguments)
    again = _counted(folder)["cut_again"]
    assert (again["files"], again["without_strip_there"], again["found"]) == (7, 1, 7)
    assert strips.SAME < again["weakest_correlation"] < 0.98
    assert again["columns_of_strip_in_common_of_the_others"] == {}


def test_windows_with_too_little_strip_in_common_are_said_to_be_missed(tmp_path):
    """The strip ends 12 columns after the second window's first one."""
    files = []
    for stem, ends in (("pits1", 400), ("pits2", 114)):
        _save(tmp_path / "image" / f"{stem}.jpg", _mirrored(_window(_strip(1, ends), 0)))
        files.append(strips.ImageFile(stem, "pits", tmp_path / "image" / f"{stem}.jpg"))
    again = runner.cut_again(files, [(136, 264)] * 2)
    assert (again["files"], again["without_strip_there"], again["found"]) == (2, 0, 1)
    assert list(again["columns_of_strip_in_common_of_the_others"]) == ["pits2"]
    assert 11 <= again["columns_of_strip_in_common_of_the_others"]["pits2"] <= 13


def test_what_two_files_say_of_the_pixels_that_they_share(small):
    arguments, folder = small
    runner.main(arguments)
    twice = _counted(folder)["drawn_twice"]
    # the first dent is there twice, 1 pixel apart, under two names; the line, the pit and the
    # hole twice, under one; the last window's dent once; the two boxes of macular touch
    assert (twice["pairs_of_files"], twice["pairs"], twice["one_name"]) == (4, 4, 3)
    assert twice["distinct_boxes"] == 11
    assert twice["all"]["boxes"] == 11
    assert (twice["all"]["drawn_in_both"], twice["all"]["drawn_in_both_at_all"]) == (0.727, 0.909)
    of = twice["all"]["by_name"]
    assert of["macular"] == {"boxes": 2, "drawn_in_both": 0.0, "drawn_in_both_at_all": 1.0}
    assert of["dents"] == {"boxes": 2, "drawn_in_both": 0.5, "drawn_in_both_at_all": 0.5}
    assert of["linear"] == {"boxes": 3, "drawn_in_both": 1.0, "drawn_in_both_at_all": 1.0}
    assert twice["wholly_inside"]["boxes"] == 11


def test_a_box_that_the_window_cuts_is_not_wholly_inside():
    links = [strips.Link(0, 1, 0, 200, 1.0, 0.0)]
    boxes = [[strips.Box("linear", 150, 0, 260, 20), strips.Box("pits", 300, 60, 320, 80),
              strips.Box("macular", 150, 90, 260, 120)],
             [strips.Box("linear", 0, 0, 60, 20), strips.Box("pits", 30, 0, 40, 8)]]
    twice = runner.drawn_twice(links, boxes, [128, 128])
    assert twice["all"]["boxes"] == 5 and twice["all"]["drawn_in_both"] == 0.4
    assert twice["wholly_inside"]["boxes"] == 2 and twice["wholly_inside"]["drawn_in_both"] == 0


def test_a_box_that_two_pairs_show_counts_in_each_and_is_one_box():
    links = [strips.Link(0, 1, 0, 100, 1.0, 0.0), strips.Link(1, 2, 0, 100, 1.0, 0.0)]
    pit = strips.Box("pits", 220, 10, 240, 30)
    twice = runner.drawn_twice(links, [[pit], [pit._replace(x0=120, x1=140)], []], [128] * 3)
    assert (twice["all"]["boxes"], twice["distinct_boxes"]) == (3, 2)
    assert twice["all"]["drawn_in_both"] == pytest.approx(2 / 3)


def test_the_pixels_that_several_windows_show_count_once():
    assert runner.shown([(0, 0)], [128]) == 128 * 400
    assert runner.shown([(0, 0), (0, 0), (0, 368)], [128] * 3) == 128 * 768
    assert runner.shown([(0, 100), (200, 0)], [400] * 2) == 2 * 400 ** 2 - 200 * 300
    assert runner.shown([(0, 0), (0, 200)], [244, 128]) == 244 * 400 + 128 * 200


def test_a_window_moved_by_a_multiple_of_4_moved_so_both_ways():
    moves = [(0, 0), (0, 100), (4, -8), (0, 102), (2, 2), (3, 100)]
    of = runner._shifts([strips.Link(0, 1, *moved, 0.9, 1.0) for moved in moves])
    assert (of["pairs"], of["same_image"]) == (6, 1)
    assert (of["moved_by_multiples_of_4"], of["moved_otherwise"]) == (2, 3)


def test_x_sdd_s_copies_and_photographs_that_follow_each_other(small):
    arguments, folder = small
    runner.main(arguments)
    of = _counted(folder, "x_sdd")
    assert of["size"] == [128, 128]
    assert of["files_of_another_size"] == {"finishing roll printing/3.png": [128, 122]}
    alone = {"images": 1, "png": 1, "pairs_with_one_mark": 0, "copies": 0,
             "windows_of_one_photograph": 0, "photographs_that_follow_each_other": None,
             "groups_by_marks": 1, "largest_group": 1, "images_in_a_group_of_several": 0}
    pair = {"images": 2, "png": 0, "pairs_with_one_mark": 1, "windows_of_one_photograph": 0,
            "groups_by_marks": 1, "largest_group": 2, "images_in_a_group_of_several": 2}
    assert of["names"] == {
        "finishing roll printing": alone,
        "red iron": {**pair, "copies": 1, "photographs_that_follow_each_other": 0},
        "slag inclusion": {**pair, "copies": 0, "photographs_that_follow_each_other": 1}}
    marks = of["one_mark"]
    assert (marks["pairs_compared"], marks["pairs_with_one_mark"], marks["under_two_names"],
            marks["groups"], marks["files_in_a_group_of_several"]) == (10, 2, 0, 3, 4)
    assert marks["photographs_that_follow_each_other"] == {
        "pairs": 1, "under_the_lead_of_a_mark": 0, "numbered": {"100": {"later": 1, "earlier": 0}},
        "rows_on": {"least": 104, "most": 104}, "columns_aside": {"median": 0, "most": 0}}
    assert marks["the_others"] == {"pairs": 0, "of_one_place": 0}
    # the two copies are one piece: a mark that is its own mirror copy says nothing of chance there
    grey = strips.read_grey(folder / "datas" / "red iron" / "1.jpg")
    assert strips.same_marks([grey, grey], 1000, None, np.fliplr)
    chance = of["beside_chance"]
    assert chance["pairs_compared"] == 9
    assert max(chance["strongest_of_the_others"].values()) < 100
    assert chance["pairs_from"]["the_others"]["300"] == {
        "images": 1, "left_to_right": 0, "upside_down": 0, "both": 0}
    # made from so few images, a next photograph shows its first one at another place too: all of
    # it for the copies, its first rows for the second of the two that follow each other
    assert of["next_photograph"]["rows_in_common"] == 24 and of["next_photograph"]["images"] == 4
    assert of["next_photograph"]["by_columns_aside"]["0"] == {
        "found": 1, "found_if_the_numbers_follow": 1}
    rows = _rows(folder / "manifest" / "x_sdd.csv")
    assert {n: r["group"] for n, r in rows.items()} == {
        "finishing roll printing/3.png": "finishing roll printing/3.png",
        "red iron/1.jpg": "red iron/1.jpg", "red iron/2.jpg": "red iron/1.jpg",
        "slag inclusion/4.jpg": "slag inclusion/4.jpg",
        "slag inclusion/5.jpg": "slag inclusion/4.jpg"}


def test_two_windows_of_one_photograph_of_x_sdd_are_one_piece(small):
    """They were moved by 30 columns and no row: they share pixels, and count as such, beside the
    copies and the photographs that follow each other."""
    arguments, folder = small
    photograph = _strip(12, 158)
    for file, first in (("6.jpg", 0), ("7.jpg", 30)):
        _save(folder / "datas" / "surface scratch" / file, photograph[:, first:first + 128])
    strips.X_SDD = dataclasses.replace(strips.X_SDD, images=7)
    assert runner.main(arguments) == 0
    of = _counted(folder, "x_sdd")
    counted = {name: tuple(n[key] for key in (
        "copies", "windows_of_one_photograph", "photographs_that_follow_each_other",
        "pairs_with_one_mark")) for name, n in of["names"].items()}
    assert counted == {"finishing roll printing": (0, 0, None, 0), "red iron": (1, 0, 0, 1),
                       "slag inclusion": (0, 0, 1, 1), "surface scratch": (0, 1, 0, 1)}
    # the copies and the windows are of one piece: no chance to be read beside them
    assert of["beside_chance"]["pairs_compared"] == 21 - 2
    assert of["one_mark"]["the_others"] == {"pairs": 0, "of_one_place": 0}


@pytest.mark.parametrize("name, counted", [("surface scratch", (3, 2)),
                                           ("finishing roll printing", (0, 0))])
def test_one_place_photographed_twice_is_told_from_a_texture_that_comes_back(small, name, counted):
    """Three pairs that are neither copies, nor windows, nor photographs that follow each other: one
    place under the same light, one under a stronger light, and a texture under other marks. Those
    of the name of a roll's print are not counted."""
    arguments, folder = small
    rng, place, other = np.random.default_rng(4), _strip(12, 158, 140), _strip(13, 158, 140)
    texture, *own = (rng.normal(0, 1, (128, 128)) for _ in range(3))
    again = [np.clip(120 + 14 * texture + 15 * mine, 0, 255).astype(np.uint8) for mine in own]
    grey = {"20.jpg": place[:128, :128], "40.jpg": place[12:, 30:] + 9, "60.jpg": again[0],
            "80.jpg": again[1], "100.jpg": other[:128, :128], "120.jpg": other[12:, 30:]}
    for file, image in grey.items():
        _save(folder / "datas" / name / file, image)
    strips.X_SDD = dataclasses.replace(strips.X_SDD, images=11)
    assert runner.main(arguments) == 0
    of = _counted(folder, "x_sdd")
    assert of["names"][name]["pairs_with_one_mark"] == 3
    assert of["one_mark"]["the_others"] == dict(zip(("pairs", "of_one_place"), counted))


def test_the_files_of_the_name_of_one_print_are_one_group(small):
    """Whatever their marks: a second print of a roll, on another steel and of another shape."""
    arguments, folder = small
    _save(folder / "datas" / "finishing roll printing" / "9.jpg", _strip(9, 128))
    strips.X_SDD = dataclasses.replace(strips.X_SDD, images=6)
    assert runner.main(arguments) == 0
    of = _counted(folder, "x_sdd")
    assert (of["one_mark"]["groups_by_marks"], of["one_mark"]["groups"]) == (4, 3)
    assert of["names"]["finishing roll printing"]["groups_by_marks"] == 2
    assert {r["group"] for r in _rows(folder / "manifest" / "x_sdd.csv").values()
            if r["name"] == "finishing roll printing"} == {"finishing roll printing/3.png"}


def test_a_next_photograph_is_found_by_the_search_or_missed(tmp_path, monkeypatch):
    """One of three images has no grain on its last rows; and 24 rows of 28 columns in common are a
    sliver, which the search passes over."""
    images, files = [_strip(seed, 128) for seed in (0, 1, 2)], []
    images[0][104:] = 90
    for n, grey in enumerate(images):
        _save(tmp_path / f"{n}.jpg", grey)
        files.append(strips.ImageFile(f"{n}.jpg", "red iron", tmp_path / f"{n}.jpg"))

    def found():
        of = runner.next_photograph(files, images, aside=(0, 80, 100))
        assert (of["rows_in_common"], of["images"]) == (24, 3)
        return {columns: tuple(count.values()) for columns, count in of["by_columns_aside"].items()}

    assert found() == {"0": (2, 2), "80": (2, 2), "100": (0, 0)}
    monkeypatch.setattr(strips, "LEAD", 1e4)                                    # no pair has it
    assert found() == {"0": (0, 2), "80": (0, 2), "100": (0, 0)}


def test_the_images_of_the_two_controls_are_coded_as_the_files_are(tmp_path, monkeypatch):
    """At quality 90 here, as X-SDD's files are: Pillow's own is 75."""
    files, searched, search = [], [], strips.same_marks
    for n in range(2):
        Image.fromarray(_strip(n, 400)).save(tmp_path / f"{n}.jpg", quality=90)
        files.append(strips.ImageFile(f"{n}.jpg", "pits", tmp_path / f"{n}.jpg"))
    monkeypatch.setattr(strips, "same_marks",
                        lambda images, *how: searched.append(images) or search(images, *how))
    grey = [strips.read_grey(f.path) for f in files]
    runner.next_photograph(files, grey, aside=(0,))
    assert np.array_equal(searched[0][1], _coded(np.vstack([grey[0][104:], grey[1][24:]]), 90))
    searched.clear()
    runner.cut_again(files, [(0, 128)] * 2)
    assert all(np.array_equal(window, _coded(grey[0][:, start:start + 296], 90))
               for window, start in zip(searched[0], (2, 102)))


def test_two_of_the_scratches_are_looked_for_in_a_whole_piece():
    """In one file, or in two at their places in the piece, whatever their order. One scratch is not
    enough, nor are two of two pieces, and 244 rows are not a photograph of the kind that shows
    them, whatever is seen there."""
    both, one = _scratched(0, (30, -5), (170, -2)), _scratched(1, (200, 9))
    steel = _scratched(2, (30, -5), (554, 5.5), columns=900)
    left, right = steel[:, :400], steel[:, 400:800]
    higher = np.repeat(both, 2, axis=0)[6:-6]
    assert len(higher) == 244 and strips.show_two(strips.long_lines(higher), [(30, -5), (170, -2)])
    images = [one, both, right, left, right, left, higher, both]
    piece = [0, 1, 2, 2, 4, 5, 6, 1]             # two files of piece 1 show both: it counts once
    place = {i: (0, 400 * (i in (2, 4))) for i in range(8)}
    assert runner.with_scratches(images, piece, place) == ({1, 2}, 1, 0.0)
    # the piece is as wide as its files are apart
    assert runner.with_scratches(images, piece, {**place, 2: (0, 390)}) == ({1}, 1, 0.0)


def test_chance_is_the_same_rule_at_other_distances():
    """Two lines as slanted as the first two scratches are, 160 columns apart and not 140. That is
    one of the 14 distances tried for these two: 15 to 60 columns more or less, but those within 14
    columns of the 181 of the last two."""
    images = [_scratched(0, (30, -5), (190, -2)), _scratched(1, (30, 5), (190, 2))]
    read, in_one_file, by_chance = runner.with_scratches(images, [0, 1], {0: (0, 0), 1: (0, 0)})
    assert (read, in_one_file) == (set(), 0) and by_chance == pytest.approx(1 / 14)
    assert list(runner.MOVED) == list(range(15, 61, 5))


def test_the_files_that_show_two_of_the_scratches_are_one_group(small):
    """On four steels: two show both in one file, one in two files, one by its name alone. A fifth
    one shows a single scratch. What shares pixels with a file comes with it."""
    arguments, folder = small
    steel = _scratched(21, (30, -5), (170, -2), columns=600)
    wide = _scratched(25, (30, -5), (554, 5.5), columns=700)
    for stem, band in (("linear20", steel[:, :400]), ("linear21", steel[:, 200:]),
                       ("linear22", _scratched(22, (8, -2), (392, 5.5))),
                       ("linear23", _scratched(23, (200, 9))), ("linear366", _strip(24, 400)),
                       ("linear24", wide[:, :400]), ("linear25", wide[:, 300:])):
        _save(folder / "lengzha" / "image" / f"{stem}.jpg", _mirrored(band))
        _label(folder / "lengzha" / "label" / f"{stem}.txt", (5, 10, 150, 60, 170),
               (0, 300, 150, 340, 170))
    strips.CR7_DET = dataclasses.replace(strips.CR7_DET, images=15)
    assert runner.main(arguments) == 0
    of, rows = _counted(folder), _rows(folder / "manifest" / "cr7_det.csv")
    assert of["long_scratches"] == {
        "pieces": 4, "by_eye_alone": 1, "both_in_one_file": 2, "pieces_at_other_distances": 0.0,
        "files": {"linear": 6}, "groups_without_them": 4, "defects_of_linear": 6}
    assert {n: rows[f"image/linear{n}.jpg"]["group"] for n in (*range(20, 26), 366, 4)} == {
        **dict.fromkeys((20, 21, 22, 24, 25, 366), "linear20"), 23: "linear23", 4: "dents1"}
    assert of["one_mark"]["groups"] == of["one_mark"]["groups_by_marks"] - 3


def test_check_compares_and_writes_nothing(small, capsys):
    arguments, folder = small
    assert runner.main([*arguments, "--check"]) == 1 and not (folder / "manifest").exists()
    runner.main(arguments)
    capsys.readouterr()
    assert runner.main([*arguments, "--check"]) == 0
    assert capsys.readouterr().out == "as tracked\n"
    # the version of a library is no difference by itself
    summary = json.loads(runner.SUMMARY.read_text("utf-8"))
    assert set(summary["read_with"]) == {"numpy", "scipy", "pillow", "libjpeg"}
    assert all(summary["read_with"].values())
    summary["read_with"]["scipy"] = "1.0"
    runner.SUMMARY.write_text(json.dumps(summary), "utf-8")
    assert runner.main([*arguments, "--check"]) == 0
    assert capsys.readouterr().out == "as tracked\n"
    label = folder / "lengzha" / "label" / "pits2.txt"
    label.write_text(label.read_text("utf-8").splitlines()[0], "utf-8")
    before = (folder / "manifest" / "cr7_det.csv").read_bytes()
    assert runner.main([*arguments, "--check"]) == 1
    said = capsys.readouterr().out.splitlines()
    # the list, and each count that moved, with both its values
    assert said[:2] == ["differs from what is tracked:", "cr7_det.csv: another list"]
    assert "sets/cr7_det/boxes/in_the_files: 14 is tracked, the images give 13" in said
    # where something differs, the version may be the reason, and is said
    assert said[-1].startswith("read_with/scipy: 1.0 is tracked")
    assert not any("x_sdd" in line for line in said)
    assert (folder / "manifest" / "cr7_det.csv").read_bytes() == before


def test_a_level_that_was_changed_is_seen(small, capsys, monkeypatch):
    arguments, _ = small
    runner.main(arguments)
    capsys.readouterr()
    monkeypatch.setattr(strips, "NEAR", 3.9)
    monkeypatch.setattr(strips, "LEAD", 149.0)
    assert runner.main([*arguments, "--check"]) == 1
    said = capsys.readouterr().out
    assert "rules/near: 4.0 is tracked, the images give 3.9" in said
    assert "rules/lead: 150.0 is tracked, the images give 149.0" in said


@pytest.mark.parametrize("there, other", [("--x-sdd", "CR7-DET"), ("--cr7-det", "X-SDD")])
def test_one_set_alone_can_be_checked_and_not_written(small, capsys, monkeypatch, there, other):
    arguments, _ = small
    runner.main(arguments)
    capsys.readouterr()
    for of in (strips.X_SDD, strips.CR7_DET):
        monkeypatch.delenv(of.env, raising=False)
    alone = arguments[arguments.index(there):][:2]
    assert runner.main([*alone, "--check"]) == 0
    first, second = capsys.readouterr().out.splitlines()
    assert first.startswith(f"not checked: {other} is not in this repository")
    assert second == "as tracked"
    with pytest.raises(SystemExit, match=f"{other} is not in this repository"):
        runner.main(alone)
    with pytest.raises(SystemExit, match="X-SDD is not in this .*; CR7-DET is not in this"):
        runner.main(["--check"])


def test_what_is_wrong_in_a_set_is_said_before_the_search(small, monkeypatch):
    arguments, folder = small
    monkeypatch.setattr(strips, "same_marks", lambda *_, **__: pytest.fail("the search began"))
    label = folder / "lengzha" / "label" / "punching2.txt"
    kept = label.read_bytes()
    label.write_text("9 .5 .5 .1 .1", "utf-8")
    with pytest.raises(SystemExit, match="punching2.txt: '9 .5 .5 .1 .1' is not a class number"):
        runner.main(arguments)
    label.unlink()
    with pytest.raises(SystemExit, match="punching2.txt"):
        runner.main(arguments)
    label.write_bytes(kept)
    (folder / "datas" / "red iron").rename(folder / "datas" / "red ion")
    with pytest.raises(SystemExit, match="'red ion' is not a name of X-SDD"):
        runner.main(arguments)


def test_the_figure_lays_each_file_at_its_place_on_the_strip(small, monkeypatch):
    _, folder = small
    set_folder, out = folder / "lengzha", folder / "figure.jpg"
    cut = draw_strip_cut.windows(set_folder, ("dents2", "dents1", "linear4"))
    assert [(w.stem, w.first) for w in cut] == [("dents1", 0), ("linear4", 100), ("dents2", 400)]
    fig = draw_strip_cut.figure(cut)
    assert [t.get_text() for t in fig.texts] == [draw_strip_cut.CREDIT]       # asked by CC BY
    *published, strip = fig.axes
    assert [ax.get_title(loc="left") for ax in published] == [
        "dents1.jpg, as published", "linear4.jpg, as published", "dents2.jpg, as published"]
    assert {(p.get_y(), p.get_height()) for ax in published for p in ax.patches} == {
        (-0.5, 136), (263.5, 136)}                                            # the copies
    assert [tuple(i.get_extent()) for i in strip.images] == [
        (0, 400, 128, 0), (100, 500, 274, 146), (400, 800, 420, 292)]
    assert {i.get_array().shape for i in strip.images} == {(128, 400)}
    drawn = [[round(v) for v in (p.get_x(), p.get_y(), p.get_width(), p.get_height())]
             for p in strip.patches]
    assert sorted(drawn) == [[300, 14, 40, 20], [301, 160, 40, 20], [420, 210, 60, 10],
                             [421, 356, 60, 11], [450, 386, 40, 20]]
    with pytest.raises(ValueError, match="dents1, pits2 do not show one piece"):
        draw_strip_cut.windows(set_folder, ("dents1", "pits2"))
    monkeypatch.setattr(draw_strip_cut, "FILES", ("dents1", "linear4", "dents2"))
    assert draw_strip_cut.main(["--cr7-det", str(set_folder), "--out", str(out)]) == 0
    with Image.open(out) as image:
        assert image.size == (1320, 1110)


# -- what is tracked ----------------------------------------------------------------------------

@pytest.fixture(scope="module")
def tracked():
    return json.loads(runner.SUMMARY.read_text("utf-8"))["sets"]


def test_the_tracked_levels_are_those_of_the_code():
    """A level changed without a new audit would leave lists that no code gives."""
    summary = json.loads(runner.SUMMARY.read_text("utf-8"))
    assert summary["rules"] == runner.rules()
    for of in (strips.X_SDD, strips.CR7_DET):
        kept = summary["sets"][of.key]
        assert (kept["one_print"], kept["scratches"], kept["scratched"]) == (
            list(of.one_print), [list(line) for line in of.scratches], list(of.scratched))


@pytest.mark.parametrize("key, images", [("x_sdd", 1360), ("cr7_det", 4140)])
def test_the_tracked_list_is_the_one_that_was_counted(tracked, key, images):
    path = runner.HERE / tracked[key]["list"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == tracked[key]["list_sha256"]
    rows = _rows(path)
    assert len(rows) == images == tracked[key]["images"]
    named = {name: sum(r["name"] == name for r in rows.values()) for name in tracked[key]["names"]}
    assert named == {name: of.get("images", of.get("files"))
                     for name, of in tracked[key]["names"].items()}


def test_the_tracked_pieces_and_boxes_are_the_counted_ones(tracked):
    of = tracked["cr7_det"]
    rows = _rows(runner.HERE / of["list"])
    mirrored = [r for r in rows.values() if r["real_rows"] != "400"]
    assert len(mirrored) == 3805 == sum(n for name, n in of["real_rows"].items()
                                        if name != "0 to 399")
    assert len({r["piece"] for r in rows.values()}) == of["pieces"]["all"]
    assert sum(int(r["boxes"]) for r in rows.values()) == of["boxes"]["on_real_rows"]
    # a piece is named after its first file, and is inside one group
    for r in rows.values():
        first = rows[f"image/{r['piece']}.jpg"]
        assert (first["piece"], first["group"]) == (r["piece"], r["group"])
    assert sum(int(n) * k for n, k in of["pieces"]["by_files"].items()) == 4140


def test_the_lead_of_a_mark_is_the_first_level_with_few_false_pairs(tracked):
    """No turned copy, in either set, gives more than one pair where the images give twenty. At the
    level before, one does. Two images of what one tool did are left out."""
    def few(level):
        pairs = [tracked[key]["beside_chance"]["pairs_from"]["the_others"][str(level)]
                 for key in ("x_sdd", "cr7_det")]
        assert all(list(of) == ["images", *runner.TURNED] for of in pairs)
        return all(20 * of[turned] <= of["images"] for of in pairs for turned in runner.TURNED)

    assert strips.LEAD == 150 and few(150) and not few(100)


def test_the_tracked_scratches_are_in_one_group(tracked):
    """Chance alone would give a piece at most."""
    of, rows = tracked["cr7_det"]["long_scratches"], _rows(runner.MANIFESTS / "cr7_det.csv")
    assert of["pieces"] > of["both_in_one_file"] > 40 > 40 * of["pieces_at_other_distances"]
    assert of["by_eye_alone"] == len(strips.CR7_DET.scratched) == 2
    (group,) = {rows[f"image/{stem}.jpg"]["group"] for stem in strips.CR7_DET.scratched}
    of_it = [r for r in rows.values() if r["group"] == group]
    assert len(of_it) >= of["files"]["linear"] and {r["name"] for r in of_it} == {"linear"}
    assert len({r["piece"] for r in of_it}) >= of["pieces"] > of["groups_without_them"]


@pytest.mark.parametrize("key, path", [("x_sdd", "{}"), ("cr7_det", "image/{}.jpg")])
def test_the_tracked_groups_are_the_counted_ones(tracked, key, path):
    of = tracked[key]
    rows = _rows(runner.HERE / of["list"])
    assert len({r["group"] for r in rows.values()}) == of["one_mark"]["groups"]
    for r in rows.values():
        assert rows[path.format(r["group"])]["group"] == r["group"]
    for name in of["one_print"]:
        assert len({r["group"] for r in rows.values() if r["name"] == name}) == 1


def test_the_page_and_the_readme_give_the_tracked_counts(tracked):
    """The tables of the page, row by row, and what the README repeats: a new audit would leave them
    as they were."""
    def row(*cells):
        return f"| {' | '.join(f'{c:,}' if isinstance(c, int) else c for c in cells)} |"

    cr7, xsdd = tracked["cr7_det"], tracked["x_sdd"]
    rows = [row(title, of["images"], of["one_mark"]["groups"],
                of["one_mark"]["files_in_a_group_of_several"])
            for title, of in (("CR7-DET", cr7), ("X-SDD", xsdd))]
    rows += [row(name, *(of[k] for k in ("files", "pieces", "boxes", "boxes_on_real_rows",
                                         "defects"))) for name, of in cr7["names"].items()]
    rows += [row("all", cr7["images"], cr7["pieces"]["all"], *(
        cr7["boxes"][k] for k in ("in_the_files", "on_real_rows", "defects")))]
    rows += [row(name, *(of[k] for k in ("images", "groups_by_marks", "largest_group")), *(
        "not counted" if of[k] is None else of[k] or "-"
        for k in ("copies", "windows_of_one_photograph", "photographs_that_follow_each_other")))
             for name, of in xsdd["names"].items()]
    for level in runner.LEVELS:
        cells = [f"**{n}**" if level == strips.LEAD else n
                 for key in ("x_sdd", "cr7_det") for n in tracked[key][
                     "beside_chance"]["pairs_from"]["the_others"][str(level)].values()]
        rows.append(row(level, *cells))
    page = (runner.HERE / "docs" / "strip-sets.md").read_text("utf-8").splitlines()
    assert len(rows) == 2 + 7 + 1 + 7 + 5 and [r for r in rows if r not in page] == []
    readme = " ".join((runner.HERE / "README.md").read_text("utf-8").split())
    for said in (f"{cr7['one_mark']['groups']:,} groups in CR7-DET and "
                 f"{xsdd['one_mark']['groups']:,} in X-SDD",
                 f"{cr7['pieces']['files_in_a_piece_of_several']:,} files",
                 f"{cr7['pieces']['all']:,} pieces of strip",
                 f"The {cr7['boxes']['in_the_files']:,} boxes are {cr7['boxes']['defects']:,} "
                 "defects",
                 f"{xsdd['one_mark']['photographs_that_follow_each_other']['pairs']} pairs of "
                 "photographs follow each other"):
        assert said in readme


def test_the_shares_and_the_counts_of_the_text_are_the_tracked_ones(tracked):
    cr7, xsdd = tracked["cr7_det"], tracked["x_sdd"]
    page, readme = (" ".join((runner.HERE / name).read_text("utf-8").split())
                    for name in ("docs/strip-sets.md", "README.md"))
    marks, share = xsdd["one_mark"], "files_seen_again_in_a_split_by_file"
    others, after = marks["the_others"], "photographs_that_follow_each_other"
    windows = sum(of["windows_of_one_photograph"] for of in xsdd["names"].values())
    for said in (f"{cr7['pieces'][share]:.0%} of CR7-DET's test files",
                 f"{marks[share]:.0%} of X-SDD's show a mark"):
        assert said in page and said in readme, said
    assert f"{windows + others['pairs']} other pairs show one place or one texture" in readme
    first, second = (" | ".join(f"{lead:.0f}" for lead in of["beside_chance"][
        "strongest_of_the_others"].values()) for of in (xsdd, cr7))
    apart, boxes, four = cr7["one_mark"]["between_two_pieces"], cr7["boxes"], cr7["long_scratches"]
    for said in (f"{apart['pairs']} pairs of files, windows of {apart['pairs_of_pieces']} pairs",
                 f"{cr7['one_mark'][after]['pairs']} pairs of files show it",
                 f"In {marks[after]['pairs']} pairs, the last rows",
                 f"{others['pairs']} pairs more show one mark", f"In {others['of_one_place']} the",
                 f"| the strongest | | {first} | | {second} |",
                 f"{boxes['of_another_name_than_the_file']} boxes, in "
                 f"{boxes['files_with_a_box_of_another_name']} files, bear another name",
                 f"{four['pieces'] - four['by_eye_alone']} pieces show two such lines",
                 f"{four['pieces']} pieces with {four['files']['linear']} files",
                 f"the marks alone left in {four['groups_without_them']} groups",
                 f"{four['defects_of_linear']} of the {cr7['names']['linear']['defects']} "
                 "defects that bear this name"):
        assert said in page, said
