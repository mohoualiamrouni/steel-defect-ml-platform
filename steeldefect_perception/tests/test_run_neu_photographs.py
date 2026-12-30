"""The photographs behind NEU-DET (experiments/neu/run_neu_photographs.py) and their figure
(draw_neu_photographs.py): on a small set made here and coded in JPEG, and the tracked lists against
the tracked counts and the simulator's manifest."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import draw_neu_photographs as drawing
import run_neu_photographs as runner
from steeldefect_perception import photographs, strips
from steeldefect_perception.photographs import Link, Pose
from steeldefect_perception.tests.test_photographs import cut, printed, steel

IMAGE = ("image_id", "file", "sha256", "class_name", "subset", "group")


@pytest.fixture
def small(tmp_path, monkeypatch):
    """Eight images of two names. Three crops of one photograph, the last one turned and apart from
    the first; a crop of the same steel under another light, filed under the other name; two crops
    of a second photograph; two images of two steels that bear one print. The manifest lists them in
    another order."""
    one, two = steel(1), steel(2)
    relit = 0.7 * one + np.linspace(60, -20, one.shape[0])[:, None]
    images = {"crazing_1": (cut(one, 0, 0), "pool", "a"),
              "crazing_2": (cut(one, 60, 90), "test", "b"),
              "crazing_10": (cut(one, 205, 100, 1), "pool", "a"),
              "scratches_1": (cut(relit, 30, 20), "ab_slice", "c"),
              "scratches_2": (cut(two, 0, 0), "test", "d"),
              "scratches_3": (cut(two, 100, 150), "test", "d"),
              "crazing_3": (cut(printed(0, 1, 1), 10, 10), "pool", "e"),
              "scratches_4": (cut(printed(0, 2, 1), 50, 30), "test", "f")}
    rows = []
    for i, (stem, (crop, subset, group)) in enumerate(images.items()):
        name = stem.split("_")[0]
        path = tmp_path / "raw" / name / f"{stem}.jpg"
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(crop).save(path, quality=95)
        rows.append(dict(zip(IMAGE, (f"neu-{i}", f"{name}/{stem}.jpg",
                                     hashlib.sha256(path.read_bytes()).hexdigest(), name, subset,
                                     group))))
    file = {r["file"].split("/")[1][:-4]: r["file"] for r in rows}
    pairs = [("crazing_2", "crazing_1", "identity", -60, -90), ("scratches_2", "scratches_3",
             "identity", 100, 100), ("crazing_3", "scratches_4", "identity", 0, 0),
             ("crazing_10", "crazing_2", "rot270", *photographs.moved(-145, -10, -1)),
             ("crazing_2", "crazing_10", "rot180", 145, 10)]
    coils = {"0.1": "xyzzuvxw", "1.0": "xxzzuuxw"}
    tables = {"neu_images.csv": rows[::-1],
              "neu_near_duplicates.csv": [
                  {"file_a": file[a], "file_b": file[b], "symmetry": s, "shift_y": str(y),
                   "shift_x": str(x)} for a, b, s, y, x in pairs],
              "neu_layouts.csv": [{"layout_alpha": alpha, "image_id": f"neu-{i}", "coil_id": coil}
                                  for alpha, of in coils.items() for i, coil in enumerate(of)]}
    monkeypatch.setattr(runner, "read_table", tables.__getitem__)
    monkeypatch.setattr(runner, "labeled_sets", lambda rows: {        # by their places in ``rows``
        "h5": [([0, 6, 7], [3]), ([0, 6, 7], [2]), ([0, 6, 7], [1, 5])]})
    for name in ("IMAGES", "LINKS", "SUMMARY"):
        monkeypatch.setattr(runner, name, tmp_path / getattr(runner, name).name)
    monkeypatch.setattr(runner, "HERE", tmp_path)
    return tmp_path


def _csv(data):
    return list(csv.DictReader(data.decode("utf-8").splitlines()))


def test_a_small_set_gives_the_counts_that_a_hand_gives(small):
    lists, of = runner.build(small / "raw")
    images, links = (_csv(lists[path]) for path in (runner.IMAGES, runner.LINKS))
    assert [r["group"] for r in images] == [
        *2 * ["crazing_1"], "crazing_3", *2 * ["crazing_1"], *2 * ["scratches_2"], "crazing_3"]
    assert [(Path(r["file"]).stem, r["name"], r["photograph"], r["place"], r["quarter_turns"],
             r["row"], r["column"]) for r in images] == [
        ("crazing_1", "crazing", "crazing_1", "crazing_1", "0", "0", "0"),
        ("crazing_2", "crazing", "crazing_1", "crazing_1", "0", "60", "90"),
        ("crazing_3", "crazing", "crazing_3", "crazing_3", "0", "0", "0"),
        ("crazing_10", "crazing", "crazing_1", "crazing_1", "1", "205", "100"),
        ("scratches_1", "scratches", "scratches_1", "crazing_1", "0", "0", "0"),
        ("scratches_2", "scratches", "scratches_2", "scratches_2", "0", "0", "0"),
        ("scratches_3", "scratches", "scratches_2", "scratches_2", "0", "100", "150"),
        ("scratches_4", "scratches", "scratches_4", "scratches_4", "0", "0", "0")]
    assert all(r["sha256"] == hashlib.sha256((small / "raw" / r["file"]).read_bytes()).hexdigest()
               for r in images)
    assert [tuple(r.values())[:5] for r in links] == [
        ("crazing_1", "crazing_2", "0", "60", "90"), ("crazing_1", "scratches_1", "0", "30", "20"),
        ("crazing_2", "crazing_10", "1", "145", "10"),
        ("crazing_2", "scratches_1", "0", "-30", "-70"),
        ("crazing_10", "scratches_1", "3", *map(str, photographs.moved(-175, -80, -1))),
        ("scratches_2", "scratches_3", "0", "100", "150")]
    assert all(float(r["grain"]) >= 0.5 and float(r["lead"]) >= 200 for r in links)
    (alone,), between = of["marks_alone"].values()
    assert 0.2 < alone.pop("grain") < 0.45 and 0.5 < alone.pop("marks") < 1
    assert alone.pop("light") > 1 and alone == {
        "first": "crazing_3", "second": "scratches_4", "quarter_turns": 0, "rows": 40,
        "columns": 20, "of_one_place": False, "pixels_from_the_links": None}
    assert between == {"links": 1, "pairs_of_photographs": 1, "with_several_links": 0,
                       "turned_two_ways": 0, "within_2_pixels": 0, "widest_of_these": 0,
                       "at_two_places": [], "with_a_quarter_in_common": {"pairs": 1, "linked": 1}}
    assert [float(r["light"]) < 0.5 for r in links] == [True, False, True, False, False, True]
    assert (of["images"], of["pairs_compared"]) == (8, 28)
    light = of["links"].pop("light")
    assert 0 < light["widest_under_one"] < 0.2 and light["least_under_two"] > 10
    assert of["links"] == {"all": 6, "of_one_photograph": 3, "under_two_lights": 3,
                           "the_only_way_between_two_crops_of_these": 3,
                           "by_quarter_turns": {"0": 4, "1": 1, "3": 1}, "of_two_names": 3}
    assert of["photographs"] == {"all": 5, "of_one_image": 3, "images_in_the_largest": 3}
    assert of["places"] == {"all": 4, "of_one_image": 2, "images_in_the_largest": 4}
    assert of["groups"] == {"all": 3, "of_one_image": 0, "images_in_the_largest": 4}
    assert of["names"]["scratches"] == {
        "images": 4, "photographs": {"all": 3, "of_one_image": 2, "images_in_the_largest": 2},
        "places": {"all": 3, "of_one_image": 2, "images_in_the_largest": 2},
        "groups": {"all": 3, "of_one_image": 2, "images_in_the_largest": 2}}
    assert of["under_several_names"] == {
        "photographs": [], "places": [["crazing_1", "crazing_2", "crazing_10", "scratches_1"]]}
    assert of["between_photographs"] == {
        "links": 3, "pairs_of_photographs": 1, "with_several_links": 1, "turned_two_ways": 0,
        "within_2_pixels": 1, "widest_of_these": 0, "at_two_places": [],
        "with_a_quarter_in_common": {"pairs": 2, "linked": 2}}
    assert 0 < of["crops_that_overlap"]["widest_mean_difference"] < 2
    assert of["crops_that_overlap"]["by_share_in_common"] == {
        "0% to 5%": {"pairs": 0, "linked": 0}, "5% to 10%": {"pairs": 0, "linked": 0},
        "10% to 25%": {"pairs": 1, "linked": 1}, "25% to 50%": {"pairs": 2, "linked": 2},
        "50% to 100%": {"pairs": 0, "linked": 0}}
    assert of["published_pairs"] == {
        "pairs": 5, "linked_there": 2, "linked_elsewhere": 2, "not_linked": 1,
        "not_linked_of_two_places": 1, "missed": {
            "beyond_its_shifts": 0, "under_two_lights": 3, "under_its_threshold": 0}}
    assert of["links_between_two_simulated_coils"] == {
        "0.1": {"pool": 0, "ab_slice": 0, "test": 1}, "1.0": {"pool": 0, "ab_slice": 0, "test": 0}}
    chance = of["beside_chance"]
    assert set(chance["pairs_from"]) == set(photographs.TURNED + photographs.MIRRORED)
    assert [chance["pairs_from"][s]["200"] for s in photographs.TURNED] == [5, 1, 0, 1]
    assert all(set(chance["pairs_from"][s].values()) == {0} for s in photographs.MIRRORED)
    assert chance["strongest_mirrored"] == 0.0
    agree = of["defects_under_two_lights"]
    assert (agree["pairs"], agree["mirrored_as_well_as_the_link"]) == (3, 0)
    assert agree["linked"]["a_twentieth_is_under"] > 0.9 > 0.5 > agree["mirrored"]["median"]
    split = of["published_split"]
    # crazing_2 shares 140 x 110 pixels with one image of the pool and 55 x 190 others with the
    # second; scratches_1, 170 x 180 and 25 x 120
    shown, relit = (140 * 110 + 55 * 190) / 40000, (170 * 180 + 25 * 120) / 40000
    assert {k: v for k, v in split["test"].items() if k != "by_name"} == {
        "images": 4, "linked_to_a_pool_image": 1, "of_a_photograph_of_the_pool": 1,
        "overlap_one_without_a_link": {"images": 0, "pixels_at_most": 0},
        "of_a_place_of_the_pool": 1, "share_of_the_pixels_that_pool_images_show": {
            "mean": round(shown / 4, 3), "median_of_the_linked": round(shown, 3),
            "images_from": {"10%": 1, "25%": 1, "50%": 1}}}
    assert split["test"]["by_name"]["scratches"] == {
        "images": 3, "linked_to_a_pool_image": 0, "of_a_photograph_of_the_pool": 0,
        "of_a_place_of_the_pool": 0, "share_of_the_pixels_that_pool_images_show": {
            "mean": 0.0, "median_of_the_linked": 0, "images_from": {
                "10%": 0, "25%": 0, "50%": 0}}}
    assert split["ab_slice"]["by_name"]["scratches"] == {
        "images": 1, "linked_to_a_pool_image": 1, "of_a_photograph_of_the_pool": 0,
        "of_a_place_of_the_pool": 1, "share_of_the_pixels_that_pool_images_show": {
            "mean": relit, "median_of_the_linked": relit, "images_from": {
                "10%": 1, "25%": 1, "50%": 1}}}
    assert {key: tuple(of.values()) for key, of in split["units"].items()} == {
        "pool": (2, 2, 2, 2), "ab_slice": (1, 1, 1, 0), "test": (3, 3, 3, 2),
        "pool_and_ab_slice": (3, 3, 2, 3), "h5_test": (3, 3, 3, 0)}
    assert list(split["units"]["test"]) == [
        "groups_published", "photographs", "places", "images_of_a_place_of_several"]
    # crazing_1 is of the place of crazing_10, and linked to crazing_2; scratches_3 to scratches_2
    assert of["published_labels"] == {
        "h5": {"sets": 3, "images_in_a_set": {"mean": 1.333, "least": 1, "most": 2},
               "scored_on": 3,
               "linked_to_one": {"mean": 0.667, "least": 0, "most": 2},
               "of_a_place_of_one": {"mean": 1.0, "least": 0, "most": 2}},
        # the second set and the third have none of the published group of crazing_1
        "h5_cases_taken_for_unlinked": {"all": 7, "linked_to_a_labeled_image": 1,
                                        "of_a_place_of_a_labeled_image": 1,
                                        "by_name": {"crazing": 1}}}
    linked = (4 + 2 * (1 - 1 / 7)) / 8                        # two images of the eight are the test
    assert of["images_seen_again_in_a_split_by_file"] == {
        "linked_to_a_training_image": round(linked, 3),
        "of_a_place_of_the_training_images": round(linked, 3)}


def test_the_command_writes_then_checks_and_says_what_differs(small, capsys):
    root = ["--neu-root", str(small / "raw")]
    assert runner.main([*root, "--check"]) == 1                       # nothing is tracked yet
    assert not any(path.exists() for path in (runner.IMAGES, runner.LINKS, runner.SUMMARY))
    assert runner.main(root) == 0
    before = {path: path.read_bytes() for path in (runner.IMAGES, runner.LINKS, runner.SUMMARY)}
    capsys.readouterr()
    assert runner.main([*root, "--check"]) == 0
    assert capsys.readouterr().out.splitlines()[-1] == "as tracked"
    tracked = json.loads(runner.SUMMARY.read_text("utf-8"))
    tracked["read_with"]["numpy"] = "0"                             # another version is no matter
    runner.SUMMARY.write_text(json.dumps(tracked), encoding="utf-8")
    assert runner.main([*root, "--check"]) == 0
    tracked["links"]["all"] = 5
    runner.SUMMARY.write_text(json.dumps(tracked), encoding="utf-8")
    runner.LINKS.write_bytes(before[runner.LINKS][:-1])
    capsys.readouterr()
    assert runner.main([*root, "--check"]) == 1
    *said, version = capsys.readouterr().out.splitlines()[-4:]
    assert said == ["differs from what is tracked:", f"{runner.LINKS.name}: another list",
                    "links/all: 5 is tracked, the images give 6"]
    assert version.startswith("read_with/numpy: 0 is tracked")       # it may be the reason


@pytest.mark.parametrize("off", [0, 1])
def test_a_link_inside_a_photograph_is_one_of_its_links_whatever_its_light(small, monkeypatch, off):
    """Other links join its two crops already: it is one link more, if it puts them there too."""
    search = runner.search

    def one_more(crops, names):
        links, others, found = search(crops, names)
        return [*links, links[0]._replace(light=0.9, rows=links[0].rows + off)], others, found

    monkeypatch.setattr(runner, "search", one_more)
    if off:
        with pytest.raises(ValueError, match="at two places of its photograph"):
            runner.build(small / "raw")
    else:
        links = runner.build(small / "raw")[1]["links"]
        assert (links["of_one_photograph"], links["under_two_lights"]) == (4, 3)


@pytest.mark.parametrize("missing", [True, False])
def test_an_image_that_is_not_the_published_one_is_named(small, missing):
    path = small / "raw" / "scratches" / "scratches_2.jpg"
    path.unlink() if missing else path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(SystemExit, match=r"1 of NEU-DET's 8 images .*scratches/scratches_2.jpg"):
        runner.main(["--neu-root", str(small / "raw")])


def _link(a, b, turns=0, rows=0, columns=0, light=9.0, alike=0.9):
    return Link(a, b, turns, rows, columns, alike, light, 500.0)


def test_how_far_the_links_of_two_photographs_disagree():
    poses = [Pose(0, 0, 0), Pose(0, 50, 0), Pose(0, 0, 0), Pose(1, 0, 30), Pose(0, 0, 0)]
    photo = np.array([0, 0, 2, 2, 4])
    same = [_link(0, 2, 0, 10, 20), _link(1, 2, 0, -40, 20), _link(1, 3, 1, -40, 50)]
    of = runner.between_photographs([*same, _link(0, 1, 0, 50, 0), _link(0, 4)], poses, photo)
    assert of == {"links": 4, "pairs_of_photographs": 2, "with_several_links": 1,
                  "turned_two_ways": 0, "within_2_pixels": 1, "widest_of_these": 0,
                  "at_two_places": [],                         # no link says that 0-3 and 1-4 agree
                  "with_a_quarter_in_common": {"pairs": 6, "linked": 4}}
    backwards = [photographs.back(same[0]), _link(1, 3, 1, -37, 48), same[1]]
    of = runner.between_photographs(backwards, poses, photo)
    assert (of["within_2_pixels"], of["widest_of_these"], of["at_two_places"]) == (0, 0, [3])
    # at both places, once each: the third link is at the place of the first
    assert of["with_a_quarter_in_common"] == {"pairs": 8, "linked": 6}
    far = [_link(0, 4), _link(1, 4, 0, 50, 0)]
    of = runner.between_photographs([*far, *backwards], poses, photo)
    assert of["at_two_places"] == [3, 100]                              # from the nearest on
    nearly = [same[0], same[1]._replace(columns=22)]
    of = runner.between_photographs(nearly, poses, photo)
    assert (of["within_2_pixels"], of["widest_of_these"], of["at_two_places"]) == (1, 2, [])
    assert of["with_a_quarter_in_common"] == {"pairs": 4, "linked": 2}  # 2 pixels: one place
    of = runner.between_photographs([same[0], _link(1, 2, 1, -40, 20)], poses, photo)
    assert (of["with_several_links"], of["turned_two_ways"], of["at_two_places"]) == (1, 1, [])


def test_the_pairs_between_two_photographs_that_share_a_quarter_of_their_pixels():
    """The second photograph has made a quarter turn: its crops are moved with it. The first link
    says that its first crop shows 200 x 60 pixels of the first photograph, and its second one,
    which is 120 rows further there, 80 x 60, less than a quarter."""
    poses, photo = [Pose(0, 0, 0), Pose(0, 0, 0), Pose(0, 0, 120)], np.array([0, 1, 1])
    of = runner.between_photographs([_link(0, 1, 3, 0, 140)], poses, photo)
    assert photographs.moved(0, 120, 3) == (120, 0)
    assert of["with_a_quarter_in_common"] == {"pairs": 1, "linked": 1}
    of = runner.between_photographs([_link(0, 1, 3, 0, 151)], poses, photo)
    assert of["with_a_quarter_in_common"] == {"pairs": 0, "linked": 0}         # 200 x 49


def test_what_the_first_search_missed(monkeypatch):
    """It tried shifts of 100 pixels at most. The pairs of its own that are not linked are of two
    places, or of one."""
    rows = [{"file": f"{i}.jpg"} for i in range(6)]
    its = [("1", "0", 0, -100), ("2", "3", 0, 0), ("5", "4", 0, 0)]
    monkeypatch.setattr(runner, "read_table", lambda name: [
        {"file_a": f"{a}.jpg", "file_b": f"{b}.jpg", "symmetry": "identity", "shift_y": str(y),
         "shift_x": str(x)} for a, b, y, x in its])
    links = [_link(0, 1, 0, 0, 100, light=0.0), _link(0, 2, 0, 0, 100, light=0.0),
             _link(0, 3, 0, 101, 0, light=0.0), _link(1, 2, 0, 9, -101, light=0.0),
             _link(1, 3, 0, 0, 150)]
    assert runner.published_pairs(rows, links, np.array([0, 0, 0, 0, 4, 5])) == {
        "pairs": 3, "linked_there": 1, "linked_elsewhere": 0, "not_linked": 2,
        "not_linked_of_two_places": 1, "missed": {
            "beyond_its_shifts": 2, "under_two_lights": 1, "under_its_threshold": 1}}


def test_the_overlaps_are_counted_by_what_two_crops_have_in_common():
    """Crops of one photograph moved along its rows: 200 x (200 - move) pixels in common."""
    rows = (0, 190, 200, 0, 0, 100, 150, 0)
    poses, photo = [Pose(0, row, 0) for row in rows], np.array([0, 0, 0, 3, 3, 3, 3, 7])
    links = [_link(0, 1), _link(3, 4), _link(4, 6)]
    steel_of = {0: steel(0, (400, 200)), 3: steel(1, (400, 200)), 7: steel(2, (400, 200))}
    crops = [np.rint(steel_of[p][row:row + 200]) for p, row in zip(photo.tolist(), rows)]
    of = runner.overlaps(crops, links, poses, photo)
    # 0-1: 5%, 1-2: 95%, 0-2: none; 3-4: 100%, 3-5 and 4-5: 50%, 3-6 and 4-6: 25%, 5-6: 75%
    assert of == {"widest_mean_difference": 0.0, "by_share_in_common": {
        "0% to 5%": {"pairs": 0, "linked": 0}, "5% to 10%": {"pairs": 1, "linked": 1},
        "10% to 25%": {"pairs": 0, "linked": 0}, "25% to 50%": {"pairs": 2, "linked": 1},
        "50% to 100%": {"pairs": 5, "linked": 1}}}


def test_a_crop_that_is_not_where_its_photograph_says_is_seen():
    """Three crops of one photograph, the last one turned; the first and the last share 2,000 pixels
    and have no link. A pixel off, or turned the other way, they do not agree."""
    one, photo = np.rint(steel(3)), np.zeros(3, int)
    crops = [one[:200, :200], one[100:300, 60:260], np.rot90(one[190:390, :200], -1)]
    poses = [Pose(0, 0, 0), Pose(0, 100, 60), Pose(1, 190, 0)]
    links = [_link(0, 1, 0, 100, 60), _link(1, 2, 1, 90, -60)]

    def widest(last):
        return runner.overlaps(crops, links, [*poses[:2], last], photo)["widest_mean_difference"]

    assert widest(poses[2]) == 0.0
    assert min(map(widest, (Pose(1, 191, 0), Pose(1, 190, 1), Pose(3, 190, 0)))) > 5
    crops[0] = crops[0] + 7                    # the pair of the two others, which agree, comes last
    assert widest(poses[2]) == 7


def test_an_image_that_overlaps_one_of_the_pool_without_a_link_is_counted_apart():
    """The first two images are of the pool. The third is linked to one of them; the fourth, on
    their photograph too, shares 10 x 200 and 10 x 50 pixels with them; the fifth touches them; the
    sixth lies at the same place of another photograph."""
    rows = [{"subset": s, "class_name": "pits", "group": str(i)} for i, s in enumerate(
        ("pool", "pool", "test", "test", "test", "ab_slice"))]
    poses = [Pose(0, *at) for at in ((0, 0), (0, 150), (100, 0), (190, 0), (200, 0), (0, 0))]
    of = runner.published_split(rows, [_link(0, 2, 0, 100, 0, light=0.0)], poses,
                                np.array([0, 0, 0, 0, 0, 5]), np.array([0, 0, 0, 0, 0, 5]))
    assert of["test"]["linked_to_a_pool_image"] == 1 and of["test"]["of_a_place_of_the_pool"] == 3
    assert of["test"]["overlap_one_without_a_link"] == {"images": 1, "pixels_at_most": 2000}
    assert of["ab_slice"]["overlap_one_without_a_link"] == {"images": 0, "pixels_at_most": 0}


def test_an_image_is_counted_from_the_share_that_it_reaches():
    """Of the 200 rows of an image of the pool, three images of the test show 20, 50 and 100."""
    rows = [{"subset": s, "class_name": "pits"} for s in ("pool", "test", "test", "test",
                                                          "ab_slice")]
    down = (0, 180, 150, 100, 200)
    links = [_link(0, i, 0, down[i], 0, light=0.0) for i in (1, 2, 3)]
    of = runner.published_split(rows, links, [Pose(0, row, 0) for row in down],
                                np.zeros(5, int), np.zeros(5, int))
    assert of["test"]["share_of_the_pixels_that_pool_images_show"] == {
        "mean": pytest.approx(0.85 / 3), "median_of_the_linked": 0.25,
        "images_from": {"10%": 3, "25%": 2, "50%": 1}}


def test_the_search_starts_from_the_first_level(monkeypatch):
    asked = []
    monkeypatch.setattr(photographs, "agreeing", lambda crops, names, symmetry, least: (
        asked.append((symmetry, least)) or []))
    every = photographs.TURNED + photographs.MIRRORED
    assert runner.search([], []) == ([], [], {symmetry: [] for symmetry in every})
    assert asked == [(symmetry, 100) for symmetry in every]


def test_the_pairs_of_another_grain_are_no_links(monkeypatch):
    two_grains = _link(0, 3, alike=0.499)
    of = [[_link(1, 2), two_grains], [_link(0, 1, 1)], [], [_link(0, 2, 3, alike=0.5)]]
    monkeypatch.setattr(photographs, "agreeing", lambda crops, names, symmetry, least: symmetry)
    monkeypatch.setattr(photographs, "leading", lambda crops, marks, turns: (
        of[turns] if marks == photographs.TURNED[turns] else None))
    links, others, _ = runner.search([], [])
    assert links == [_link(0, 1, 1), _link(0, 2, 3, alike=0.5), _link(1, 2)]
    assert others == [two_grains]


def test_a_link_that_is_the_only_way_between_two_crops_is_counted():
    """A ring of four, a link that hangs from it, another photograph of two crops."""
    ring = [_link(0, 1), _link(1, 2), _link(2, 3), _link(0, 3)]
    assert runner.only_ways(ring) == 0
    assert runner.only_ways([*ring, _link(3, 4), _link(5, 6)]) == 2
    assert runner.only_ways(ring[:3]) == 3 and runner.only_ways([]) == 0


def test_the_pairs_of_a_place():
    assert [(k.a, k.b) for k in runner.pairs_within(np.array([0, 1, 0, 1, 4, 0]))] == [
        (0, 2), (0, 5), (2, 5), (1, 3)]


def test_the_pairs_are_counted_from_each_level_on():
    def marks(*leads):
        return [strips.Mark(0, 1, 0, 0, lead) for lead in leads]

    found = {s: marks() for s in photographs.TURNED + photographs.MIRRORED}
    found.update(identity=marks(100.0, 150.0, 199.9, 200.0, 299.0, 300.0), rot90=marks(260.0),
                 transpose=marks(177.14), flip_rows=marks(120.0))
    of = runner.beside_chance(found)
    assert of["pairs_from"]["identity"] == {"100": 6, "150": 5, "200": 3, "250": 2, "300": 1}
    assert of["pairs_from"]["transpose"] == {"100": 1, "150": 1, "200": 0, "250": 0, "300": 0}
    assert of["strongest_mirrored"] == 177.1


def test_the_pairs_that_have_marks_alone_in_common():
    """Two photographs of one place, two crops of each; two others, that no link joins. The first
    pair is where the links put it, but for a pixel; the second one is in one photograph, 3 pixels
    away; two others put the last photograph at two places of the first, 100 rows apart; the last
    one is a pixel away too, and its second crop is turned."""
    one = steel(5)
    crops = [cut(one, 0, 0), cut(one, 30, 40), cut(one, 60, 0, 1), cut(one, 90, 10), cut(one, 0, 9)]
    poses = [Pose(0, 0, 0), Pose(0, 30, 40), Pose(1, 0, 0), Pose(0, 30, 10), Pose(0, 0, 0)]
    photo, place = np.array([0, 0, 2, 2, 4]), np.array([0, 0, 0, 0, 4])
    links = [_link(0, 1, 0, 30, 40, light=0.0), _link(0, 2, 1, 60, 0), _link(1, 3, 0, 60, -30)]
    others = [_link(0, 3, 0, 90, 11, 7.0, 0.3), _link(0, 1, 0, 33, 40, 0.1, 0.0),
              _link(0, 4, 0, 0, 9, 8.0, 0.1), _link(1, 4, 0, 70, -31, 8.0, 0.2),
              _link(1, 2, 1, 30, -39, 7.0, 0.4)]
    of = runner.marks_alone(crops, list("abcde"), links, others, poses, photo, place)
    assert [(k["first"], k["second"], k["of_one_place"], k["pixels_from_the_links"], k["grain"],
             k["light"]) for k in of["pairs"]] == [
        ("a", "d", True, 1, 0.3, 7.0), ("a", "b", True, 3, 0.0, 0.1),
        ("a", "e", False, None, 0.1, 8.0), ("b", "e", False, None, 0.2, 8.0),
        ("b", "c", True, 1, 0.4, 7.0)]
    assert [(k["quarter_turns"], k["rows"], k["columns"]) for k in of["pairs"]] == [
        k[2:5] for k in others]
    assert [k["marks"] > 0.9 for k in of["pairs"]] == [True, False, True, False, True]
    assert of["between_two_places"] == {
        "links": 2, "pairs_of_photographs": 1, "with_several_links": 1, "turned_two_ways": 0,
        "within_2_pixels": 0, "widest_of_these": 0, "at_two_places": [100],
        "with_a_quarter_in_common": {"pairs": 4, "linked": 4}}


def test_a_turned_photograph_is_compared_with_the_links_that_turn_it():
    """The links put it at two places, one of them a half turn away: the pair is near that one."""
    poses, photo = [Pose(0, 0, 0)] * 2, np.array([0, 1])
    links = [_link(0, 1, 0, 5, 5), _link(0, 1, 2, 50, 50)]
    for turns, off in ((0, 4), (2, 41), (1, None)):
        (k,) = runner.marks_alone([steel(6)[:200, :200]] * 2, "ab", links, [_link(
            0, 1, turns, 9, 9, alike=0.1)], poses, photo, np.zeros(2, int))["pairs"]
        assert k["pixels_from_the_links"] == off


def test_the_light_is_given_on_both_sides_of_its_level():
    links = [_link(0, 1, light=light) for light in (0.1, 0.3, 0.2, 5.0, 3.0, 4.0)]
    assert runner.lights(links) == {"widest_under_one": 0.3, "least_under_two": 3.0}
    assert runner.lights(links[:3]) == {"widest_under_one": 0.3, "least_under_two": None}
    assert runner.lights(links[3:]) == {"widest_under_one": None, "least_under_two": 3.0}


def test_the_defects_are_compared_where_the_link_says():
    """One crop, turned and moved; and its copy upside down, which does better than itself."""
    one = steel(11)
    crops = [cut(one, 10, 20), cut(one, 60, 50, 1), cut(one, 10, 20)[::-1]]
    lit = _link(0, 1, 1, 50, 30, light=photographs.LIGHT)
    of = runner.defects_agree(crops, [lit, lit._replace(light=0.49)])
    assert (of["pairs"], of["mirrored_as_well_as_the_link"]) == (1, 0)
    assert of["linked"]["median"] > 0.95
    upside_down = runner.defects_agree(crops, [_link(0, 2)])
    assert upside_down["mirrored_as_well_as_the_link"] == 1
    assert upside_down["mirrored"]["median"] == pytest.approx(1)
    # each copy is compared with its own link, and one that does as well counts
    half = crops[2] / 2 + cut(steel(12), 0, 0) / 2
    even = crops[0] / 2 + crops[0][::-1] / 2
    weak = runner.defects_agree([*crops, half], [lit, _link(0, 3)])
    assert weak["mirrored"]["a_twentieth_is_over"] < weak["linked"]["a_twentieth_is_over"]
    assert weak["mirrored_as_well_as_the_link"] == 1
    assert runner.defects_agree([even] * 2, [_link(0, 1)])["mirrored_as_well_as_the_link"] == 1
    assert runner.defects_agree(crops, []) == {"pairs": 0, "mirrored_as_well_as_the_link": 0}
    both, (low, high) = runner.defects_agree(crops, [lit, _link(0, 2)]), sorted(
        k["linked"]["median"] for k in (of, upside_down))
    assert [both["linked"][f"a_twentieth_is_{side}"] for side in ("under", "over")] == (
        pytest.approx([0.95 * low + 0.05 * high, 0.05 * low + 0.95 * high]))
    parts = strips.shared(photographs.coarser(crops[0]),
                          np.rot90(photographs.coarser(crops[1])), 50, 30)
    assert of["linked"]["median"] == pytest.approx(np.corrcoef(*map(np.ravel, parts))[0, 1])
    turned = np.rot90(photographs.coarser(crops[1]))
    best = max(np.corrcoef(parts[0].ravel(), strips.shared(crops[0], copy, 50, 30)[1].ravel())[0, 1]
               for copy in (turned[::-1], turned[:, ::-1], turned[::-1, ::-1]))
    assert of["mirrored"]["median"] == pytest.approx(best)


def test_the_figure_shows_the_photograph_that_both_sides_of_the_split_share_most(
        tmp_path, monkeypatch):
    """Of the photographs of a name, the one with the most images among those that have some in the
    pool and some in the test; and each image where it was cut."""
    images = [("pits", "a", 0, 0, "pool"), ("pits", "a", 50, 100, "test"),        # both sides
              ("pits", "b", 0, 0, "pool"), ("pits", "b", 40, 150, "test"),
              ("pits", "b", 100, 0, "ab_slice"), ("pits", "b", 60, 20, "pool"),   # and two more
              ("pits", "e", 0, 0, "pool"), ("pits", "e", 9, 9, "test"),
              *(("pits", "c", 10 * k, 0, "pool") for k in range(5)),              # one side alone
              ("dents", "d", 0, 0, "test"), ("dents", "d", 7, 0, "pool")]
    for path, columns in (("IMAGES", ("name", "photograph", "row", "column")),
                          ("SPLIT", ("subset",))):
        with open(tmp_path / path, "w", encoding="utf-8", newline="") as fh:
            out = csv.DictWriter(fh, ("file", *columns))
            out.writeheader()
            for i, of in enumerate(images):
                of = dict(zip(("name", "photograph", "row", "column", "subset"), of))
                out.writerow({"file": f"{i}.jpg", **{c: of[c] for c in columns}})
        monkeypatch.setattr(drawing, path, tmp_path / path)
    dents, pits = drawing.shown()
    assert [c.row for c in dents] == [0, 7] and [(c.subset, c.row, c.column) for c in pits] == [
        ("pool", 0, 0), ("test", 40, 150), ("ab_slice", 100, 0), ("pool", 60, 20)]
    lines, height = drawing.panel(pits, 10, 20)
    assert height == pytest.approx(drawing.TITLE + 0.24 * 300)
    assert "4 images, 1 of the test" in lines[1]
    assert 'width="84.0" height="72.0" class="photo"' in lines[2]                # 350 x 300 pixels
    assert [line.split('"')[1] for line in lines[3:]] == [
        "M10.0 56.0h48v48h-48zM14.8 70.4h48v48h-48z", "M10.0 80.0h48v48h-48z",
        "M46.0 65.6h48v48h-48z"]


# -- what is tracked ----------------------------------------------------------------------------

@pytest.fixture(scope="module")
def tracked():
    of = json.loads(runner.SUMMARY.read_text("utf-8"))
    return of, _csv(runner.IMAGES.read_bytes()), _csv(runner.LINKS.read_bytes())


def test_the_tracked_lists_are_those_of_the_summary(tracked):
    of, images, links = tracked
    assert of["lists"] == {path.relative_to(runner.HERE).as_posix():
                           hashlib.sha256(path.read_bytes()).hexdigest()
                           for path in (runner.IMAGES, runner.LINKS)}
    assert of["rules"] == json.loads(json.dumps(runner.rules()))
    listed = {r["file"]: (r["sha256"], r["class_name"])
              for r in runner.read_table("neu_images.csv")}
    assert {r["file"]: (r["sha256"], r["name"]) for r in images} == listed and len(images) == 1800


def test_the_tracked_links_give_the_tracked_lists_and_counts(tracked, monkeypatch):
    """By the runner, all but what needs the images: the lists to the byte, and the counts. The
    numbers of a pair are given a little under those of the list, which rounds them."""
    of, images, links = tracked
    listed = {r["file"]: r for r in runner.read_table("neu_images.csv")}
    at = {Path(r["file"]).stem: i for i, r in enumerate(images)}
    alone = of["marks_alone"]["pairs"]
    links, others = ([Link(at[k["first"]], at[k["second"]], *(int(k[c]) for c in (
        "quarter_turns", "rows", "columns")), *(abs(float(k.get(c, 200)) - less) for c, less in (
            ("grain", 0.0004), ("light", 0.0004), ("lead", 0.4)))) for k in its]
        for its in (links, alone))
    made = {"images_of": [listed[r["file"]] for r in images], "search": (links, others, {}),
            "lights": 0, "beside_chance": 0, "defects_agree": 0, "overlaps": 0}
    monkeypatch.setattr(photographs, "marks_alike", lambda *_: 0)
    for name, value in made.items():
        monkeypatch.setattr(runner, name, lambda *_, value=value: value)
    monkeypatch.setattr(strips, "read_grey", lambda path: None)
    monkeypatch.setattr(photographs, "lifted", lambda grey: np.zeros((2, 2)))
    lists, again = runner.build(Path())
    assert lists == {path: path.read_bytes() for path in lists}
    for pair in again["marks_alone"]["pairs"]:
        assert pair.pop("marks") == 0
    alone = [{c: v for c, v in pair.items() if c != "marks"} for pair in alone]
    assert again == {**of, "links": {**of["links"], "light": 0}, "beside_chance": 0,
                     "marks_alone": {**of["marks_alone"], "pairs": alone},
                     "defects_under_two_lights": 0, "crops_that_overlap": 0,
                     "read_with": again["read_with"]}


def test_the_tracked_pairs_of_two_grains(tracked):
    """The pairs that have the lead of a link are the links and these."""
    of, images, links = tracked
    pairs, found = of["marks_alone"]["pairs"], of["beside_chance"]["pairs_from"]
    assert all(float(k["grain"]) >= 0.5 for k in links) and all(k["grain"] < 0.5 for k in pairs)
    assert len(links) + len(pairs) == sum(found[s]["200"] for s in photographs.TURNED)
    ends = [{(k["first"], k["second"]) for k in its} for its in (links, pairs)]
    assert ends[0].isdisjoint(ends[1]) and (len(ends[0]), len(ends[1])) == (len(links), len(pairs))
    row = {Path(r["file"]).stem: r for r in images}
    for k in pairs:
        first, second = row[k["first"]], row[k["second"]]
        assert k["of_one_place"] == (first["place"] == second["place"])
        assert first["group"] == second["group"]


def test_the_labeled_images_are_those_of_the_published_runs(tracked):
    """H5's are drawn again: they give, with the pairs of the first search, the counts that its
    summary has. The others are images of the pool, and the head in service learned from 17."""
    listed = {r["file"]: r for r in runner.read_table("neu_images.csv")}
    rows = [listed[r["file"]] for r in tracked[1]]
    at, paired = {r["file"]: i for i, r in enumerate(rows)}, {i: set() for i in range(len(rows))}
    for r in runner.read_table("neu_near_duplicates.csv"):
        a, b = at[r["file_a"]], at[r["file_b"]]
        paired[a].add(b), paired[b].add(a)
    sets = runner.labeled_sets(rows)
    first = json.loads((runner.RESULTS / "outputs_simulator_neu_summary.json").read_text("utf-8"))[
        "h5_test_overlap"]
    for run, counts in (("h5_whole_pool", [first["with_a_near_duplicate_in_the_pool"]]),
                        ("h5", first["with_a_near_duplicate_among_the_50_labeled"]["per_set"])):
        assert [sum(not paired[i].isdisjoint(its) for i in test)
                for test, its in sets.pop(run)] == counts
    subset = np.array([r["subset"] for r in rows])
    assert all((subset[its] == "pool").all() for of in sets.values() for _, its in of)
    name, h7 = np.array([r["class_name"] for r in rows]), sets.pop("h7")
    folds = json.loads((runner.RESULTS / "outputs_monitoring_neu_summary.json").read_text("utf-8"))[
        "novelty"]["h7"]["per_fold"]
    assert [len(its) for _, its in h7] == [fold["training_images"] for fold in folds]
    for out, (known, its) in zip(sorted(set(name)), h7):    # a name that the head never learned
        assert known == np.flatnonzero((subset == "ab_slice") & (name != out)).tolist()
        assert set(name[its]) == set(name) - {out}
    pilots, pool = sets.pop("pilots_whole_pools"), set(np.flatnonzero(subset == "pool").tolist())
    dealt = json.loads((runner.RESULTS / "outputs_loop_pilot_neu_summary.json").read_text("utf-8"))[
        "pool"]["folds"][1:]                                # the first is what no test holds
    assert [np.unique(name[test], return_counts=True)[1].tolist() for test, _ in pilots] == [
        fold["per_class"] for fold in dealt]
    assert all(set(its) == pool - set(test) for test, its in pilots)
    assert {tuple(test) for of in sets.values() for test, _ in of} == {
        tuple(np.flatnonzero(subset == "test"))}
    assert {run: {len(its) for _, its in of} for run, of in sets.items()} == {
        "h5g": {50}, "in_service": {17}, **{f"h6_{strategy}_{n}": {n} for n in (6, 17, 28, 39, 50)
                                            for strategy in ("random", "typiclust")}}
    assert sets["in_service"] == sets["h6_typiclust_17"][:1]
    assert [len(of) for of in sets.values()] == 11 * [20] + [1]


def test_the_tracked_photographs_places_and_groups_of_each_name(tracked):
    of, images, _ = tracked
    for name, its in of["names"].items():
        for column in ("photograph", "place", "group"):
            count = Counter(r[column] for r in images if r["name"] == name)
            assert its[f"{column}s"] == {"all": len(count), "of_one_image": list(
                count.values()).count(1), "images_in_the_largest": max(count.values())}


def test_the_tracked_photographs_places_and_groups_are_those_of_the_pairs(tracked):
    """Joined again here, one image after the other, and named after the first of them."""
    of, images, links = tracked
    stem = [Path(r["file"]).stem for r in images]
    for column, joins in (("place", links), ("group", links + of["marks_alone"]["pairs"]), (
            "photograph", [k for k in links if float(k["light"]) < photographs.LIGHT])):
        with_it = {s: {s} for s in stem}
        for k in joins:
            both = with_it[k["first"]] | with_it[k["second"]]
            for s in both:
                with_it[s] = both
        assert {s: min(with_it[s], key=stem.index) for s in stem} == {
            s: r[column] for s, r in zip(stem, images)}
        sizes = Counter(r[column] for r in images)
        assert of[f"{column}s"] == {"all": len(sizes), "images_in_the_largest": max(sizes.values()),
                                    "of_one_image": sum(n == 1 for n in sizes.values())}
    assert of["links"]["all"] == len(links)


def test_the_tracked_poses_are_those_of_the_links(tracked):
    of, images, links = tracked
    pose = {Path(r["file"]).stem: Pose(*(int(r[c]) for c in ("quarter_turns", "row", "column")))
            for r in images}
    photo = {Path(r["file"]).stem: r["photograph"] for r in images}
    inside = [k for k in links if photo[k["first"]] == photo[k["second"]]]
    assert len(inside) == of["links"]["of_one_photograph"]
    for k in inside:
        moved = (int(k[c]) for c in ("quarter_turns", "rows", "columns"))
        assert photographs.beside(Link(0, 1, *moved, 0.0, 0.0, 0.0), pose[k["first"]]) == pose[
            k["second"]]


def _share_shown(image, pool, links):
    """The share of an image that the pool images linked to it show, by the corners of the parts."""
    parts = []
    for k in links:
        turns, rows, columns = (int(k[c]) for c in ("quarter_turns", "rows", "columns"))
        if k["second"] == image and k["first"] in pool:      # seen from the second image: unturned
            rows, columns = photographs.moved(-rows, -columns, -turns)
        elif not (k["first"] == image and k["second"] in pool):
            continue
        parts.append((max(rows, 0), min(rows, 0) + 200, max(columns, 0), min(columns, 0) + 200))
    ys, xs = (sorted({edge for p in parts for edge in p[i:i + 2]}) for i in (0, 2))
    return sum((y1 - y0) * (x1 - x0) for y0, y1 in zip(ys, ys[1:]) for x0, x1 in zip(xs, xs[1:])
               if any(p[0] <= y0 and y1 <= p[1] and p[2] <= x0 and x1 <= p[3] for p in parts)
               ) / 40000


def test_the_tracked_split_is_counted_again(tracked):
    """The images of the test and of the A/B slice that the pool shows, by sets of names, and the
    share of each that the pool images linked to it show."""
    of, images, links = tracked
    listed = {Path(r["file"]).stem: r for r in runner.read_table("neu_images.csv")}
    row = {Path(r["file"]).stem: r for r in images}
    for key in ("test", "ab_slice"):
        here = {s for s, r in listed.items() if r["subset"] == key}
        pool = {s for s, r in listed.items() if r["subset"] == "pool"}
        ends = [(k["first"], k["second"]) for k in links]
        direct = {a for a, b in ends + [(b, a) for a, b in ends] if a in here and b in pool}
        shown = {column: sum(row[s][column] in {row[p][column] for p in pool} for s in here)
                 for column in ("photograph", "place")}
        split = of["published_split"]
        share = {s: _share_shown(s, pool, links) for s in here}
        in_common = [max((max(200 - abs(int(row[s]["row"]) - int(row[p]["row"])), 0)
                          * max(200 - abs(int(row[s]["column"]) - int(row[p]["column"])), 0)
                          for p in pool if row[p]["photograph"] == row[s]["photograph"]), default=0)
                     for s in here - direct]
        assert {k: v for k, v in split[key].items() if k != "by_name"} == {
            "images": len(here), "linked_to_a_pool_image": len(direct),
            "overlap_one_without_a_link": {"images": sum(c > 0 for c in in_common),
                                           "pixels_at_most": max(in_common)},
            "of_a_photograph_of_the_pool": shown["photograph"],
            "of_a_place_of_the_pool": shown["place"],
            "share_of_the_pixels_that_pool_images_show": {
                "mean": round(sum(share.values()) / len(here), 3),
                "median_of_the_linked": round(float(np.median([share[s] for s in direct])), 3),
                "images_from": {level: sum(v >= float(level[:-1]) / 100 for v in share.values())
                                for level in ("10%", "25%", "50%")}}}
        places = Counter(row[s]["place"] for s in here)
        assert split["units"][key] == {
            "groups_published": len({listed[s]["group"] for s in here}),
            "photographs": len({row[s]["photograph"] for s in here}), "places": len(places),
            "images_of_a_place_of_several": sum(n for n in places.values() if n > 1)}
        by_name, counts = split[key]["by_name"].values(), (
            "images", "linked_to_a_pool_image", "of_a_photograph_of_the_pool",
            "of_a_place_of_the_pool")
        assert [sum(v[k] for v in by_name) for k in counts] == [split[key][k] for k in counts]


def test_the_tracked_figure_is_drawn_from_the_tracked_lists():
    assert drawing.FIGURE.read_bytes() == drawing.draw().encode("utf-8")
    assert len(drawing.shown()) == 6


def test_the_tables_of_the_page_give_the_tracked_counts(tracked):
    """Row by row: a new search would leave them as they were."""
    def row(*cells):
        return f"| {' | '.join(f'{c:,}' if isinstance(c, int) else c for c in cells)} |"

    of, images, _ = tracked
    split = {r["file"]: r["subset"] for r in runner.read_table("neu_images.csv")}
    places = Counter((name, "test") for name, place in {
        (r["name"], r["place"]) for r in images if split[r["file"]] == "test"})
    rows = [row(name, v["images"], v["photographs"]["all"], v["places"]["all"], v["groups"]["all"],
                v["groups"]["images_in_the_largest"]) for name, v in of["names"].items()]
    found = of["beside_chance"]["pairs_from"]
    rows += [row(level, *(sum(found[s][level] for s in kinds) for kinds in (
        photographs.TURNED, photographs.MIRRORED))) for level in map(str, runner.LEVELS)]
    rows += [row(share, v["pairs"], v["linked"])
             for share, v in of["crops_that_overlap"]["by_share_in_common"].items()]
    test = of["published_split"]["test"]
    rows += [row(name, v["images"], at, v["linked_to_a_pool_image"], v["of_a_place_of_the_pool"],
                 f"{v['share_of_the_pixels_that_pool_images_show']['mean']:.0%}")
             for name, v, at in (*((name, v, places[name, "test"])
                                   for name, v in test["by_name"].items()),
                                 ("all", test, of["published_split"]["units"]["test"]["places"]))]
    page = (runner.HERE / "docs" / "neu-photographs.md").read_text("utf-8").splitlines()
    assert len(rows) == 6 + 5 + 5 + 7 and [r for r in rows if r not in page] == []


def test_the_pages_repeat_the_tracked_counts(tracked):
    """What the texts say of the photographs, the notes under the protocols included."""
    def places(key):
        return f"{units[key]['groups_published']} {{}} {units[key]['places']} places"

    def shown(run, value="mean", what="of_a_place_of_one"):
        return f"{labels[run][what][value]:.0f}"

    def steel(run, value="mean"):
        return shown(run, value, "linked_to_one")

    of, images, pairs = tracked
    links, split, labels = of["links"], of["published_split"], of["published_labels"]
    test, units, its = split["test"], split["units"], of["published_pairs"]
    missed, between, light = its["missed"], of["between_photographs"], links["light"]
    had = its["linked_there"] + its["linked_elsewhere"]
    cases, over = labels["h5_cases_taken_for_unlinked"], of["crops_that_overlap"]
    share, defects = test["share_of_the_pixels_that_pool_images_show"], of[
        "defects_under_two_lights"]
    alone = links["the_only_way_between_two_crops_of_these"]
    marks, apart = of["marks_alone"]["pairs"], of["marks_alone"]["between_two_places"]
    quarter, theirs = (k["with_a_quarter_in_common"] for k in (between, apart))
    at, ends = {Path(r["file"]).stem: i for i, r in enumerate(images)}, [
        (float(k["grain"]), k["first"], k["second"]) for k in [*pairs, *marks]]
    from_a_level = [len(set(strips.groups(len(images), [
        (at[a], at[b]) for grain, a, b in ends if grain >= level]).tolist()))
        for level in (0.4, 0.7)]
    largest = Counter(r["group"] for r in images).most_common(2)
    listed = {r["file"]: r for r in runner.read_table("neu_images.csv")}
    once = [r["place"] for r in images if listed[r["file"]]["group"] == "neu-0023"]
    few = {name: Counter(r["place"] for r in images if r["name"] == name and listed[
        r["file"]]["subset"] == "test") for name in of["names"]}
    twice = (f"{of['photographs']['all']} photographs at most, which show {of['places']['all']} "
             "places")
    linked = (f"{test['linked_to_a_pool_image']} of the 360 images of the test show steel that an "
              "image of the pool shows")
    all_but = f"had missed {links['all'] - had:,} of {links['all']:,} pairs"
    three = ("h5g", "h6_random_17", "h6_typiclust_17")
    at_least = "At least {}, {} and {} of these, on average, share steel".format(*map(steel, three))
    h7 = (f"learned from {shown('h7', 'least', 'images_in_a_set')} to "
          f"{shown('h7', 'most', 'images_in_a_set')} images of {{}} pool, which show the places of "
          f"{shown('h7', 'least')} to {shown('h7', 'most')} of the {labels['h7']['scored_on']}")
    pilots = (f"{places('pool').format('units are')}, and at least "
              f"{steel('pilots_whole_pools', 'least')} to {steel('pilots_whole_pools', 'most')} "
              f"of the {labels['pilots_whole_pools']['scored_on']} images")
    again = of["images_seen_again_in_a_split_by_file"]
    said = {
        "docs/neu-photographs.md": (
            twice, f"There are {of['groups']['all']} at most",
            f"the largest groups hold {largest[0][1]} images and {largest[1][1]}",
            f"The {links['all']:,} pairs that show one steel",
            f"the strongest one leads by {of['beside_chance']['strongest_mirrored']:.0f}.",
            f"Of the {links['all'] + len(marks):,} pairs that meet the first condition, "
            f"{links['all']:,} do",
            f"from 0.4 to 0.7 would give {from_a_level[0]} to {from_a_level[1]} places",
            f"The {len(marks)} pairs left are not chance",
            f"In {len(marks) - apart['links']} pairs, the light has changed the grain",
            f"In the {apart['links']} others, some marks agree",
            f"{apart['pairs_of_photographs']} pairs of photographs. If these showed one steel, "
            f"{theirs['pairs']} pairs of their crops would share a quarter of their pixels or "
            f"more; {theirs['linked']} of them have the lead of a link",
            f"all such pairs have it, {quarter['pairs']} of {quarter['pairs']}.",
            f"No count of this page takes these {apart['links']} pairs for one steel",
            *(f"at two places of one photograph, {rows} rows apart"
              for rows in apart["at_two_places"]),
            f"{again['linked_to_a_training_image']:.0%} of the test images then show steel",
            f"and {again['of_a_place_of_the_training_images']:.0%} are of a place that the others",
            f"It is {light['widest_under_one']:.2f} at most for the "
            f"{links['of_one_photograph']:,} pairs of one light",
            f"and {light['least_under_two']:.2f} at least for the {links['under_two_lights']} "
            "others",
            f"{links['of_one_photograph'] - alone:,} of the {links['of_one_photograph']:,} of one",
            f"{sum(v['pairs'] for v in over['by_share_in_common'].values()):,} pairs of crops "
            "share pixels",
            f"differ by {over['widest_mean_difference']:.1f} on average at most",
            f"{between['links']} links join {between['pairs_of_photographs']} pairs of "
            f"photographs, of which {between['with_several_links']} have several links. In each",
            f"each of the {defects['pairs']} links between two lights",
            f"correlates at {defects['linked']['median']:.2f} at the median, and at less than "
            f"{defects['linked']['a_twentieth_is_under']:.2f} in one link",
            f"correlates at {defects['mirrored']['median']:.2f} at the median, and at "
            f"{defects['mirrored']['a_twentieth_is_over']:.2f} or more in one link",
            f"It did not have {links['all'] - had:,} of the {links['all']:,} pairs: "
            f"{missed['beyond_its_shifts']:,} of one photograph",
            f"{missed['under_two_lights']} under two lights, and {missed['under_its_threshold']} "
            "that share",
            f"Of its own {its['pairs']:,} pairs, {its['linked_there']:,} are linked here at the "
            f"same shift and {its['linked_elsewhere']} at another one. {its['not_linked']} are not "
            f"linked. {its['not_linked_of_two_places']} of these join two places, all in its "
            f"largest group, `neu-0023`, whose {len(once)} images show {len(set(once))} places",
            f"The {its['not_linked'] - its['not_linked_of_two_places']} others are of one place",
            f"{len(few['pitted_surface'])} for pitted_surface, {len(few['scratches'])} for "
            f"scratches and {len(few['inclusion'])} for inclusion, of which one holds "
            f"{max(few['inclusion'].values())} of the 60 images",
            linked, f"over {share['median_of_the_linked']:.0%} of their pixels at the median; "
            f"{share['images_from']['25%']} of them over a quarter or more, "
            f"{share['images_from']['50%']} over half or more",
            f"at least {split['ab_slice']['linked_to_a_pool_image']} of 360 do",
            f"{test['overlap_one_without_a_link']['images']} more overlap an image of the pool",
            places("test").format("groups are"),
            f"slice's {units['ab_slice']['groups_published']} are {units['ab_slice']['places']}, "
            f"and the {units['pool_and_ab_slice']['groups_published']} of the images outside the "
            f"test are {units['pool_and_ab_slice']['places']}",
            f"show the places of {shown('h5g')} of the 360 images on average "
            f"({shown('h5g', 'least')} to {shown('h5g', 'most')}), and H6's sets of 17 those of "
            f"{shown('h6_random_17')} with uniform draws and {shown('h6_typiclust_17')} with",
            at_least, h7.format("the"),
            f"α = 1, {of['links_between_two_simulated_coils']['1.0']['pool']} linked pairs"),
        "docs/results-neu.md": (
            twice, f"links {links['all']:,} pairs, of which the first had {had:,}",
            f"{test['linked_to_a_pool_image']} show steel that an image of its pool shows, "
            f"and {test['of_a_place_of_the_pool']} are of a place of the pool",
            places("test").format("units are"),
            f"{1800 - of['places']['of_one_image']:,} images show a place that another one shows",
            f"{labels['h5_whole_pool']['linked_to_one']['mean']:.0f} of the 360 test images share",
            f"({labels['h5']['linked_to_one']['mean']:.1f} on average)",
            f"{cases['of_a_place_of_a_labeled_image']:,} of the {cases['all']:,} unlinked cases",
            f"and {cases['linked_to_a_labeled_image']} share steel with one", h7.format("the"),
            f"of {shown('h5g')} on average for H5-G's sets of 50, and for H6's sets of 17, of "
            f"{shown('h6_random_17')} with uniform draws and {shown('h6_typiclust_17')} with",
            at_least, f"resampling the {units['h5_test']['groups_published']} units that the",
            f"(these 274 units are {units['h5_test']['places']} places)",
            f"{units['h5_test']['images_of_a_place_of_several']} of them show a place that another",
            *(f"holds {of['names'][few]['places']['all']} ({few}) to "
              f"{of['names'][many]['places']['all']} ({many}) places"
              for few, many in [("scratches", "rolled-in_scale")])),
        "docs/model-card.md": (
            f"{shown('in_service')} of its 360 images are of a place that one of these 17 shows, "
            f"and {steel('in_service')} of them",),
        "docs/inspection-loop.md": (places("ab_slice").format("groups are"),),
        "docs/monitoring.md": (places("pool_and_ab_slice").format("units are"),),
        "docs/simulator.md": (
            f"links {links['all']:,} pairs of images. This one had linked {had:,} of them",
            places("pool").format("groups are"),
            f"{its['not_linked_of_two_places']} of these join"),
        "docs/protocols/h5g-perception-by-group.md": (
            linked, all_but, places("test").format("groups that the interval counts are"),
            f"places of {shown('h5g', 'least')} to {shown('h5g', 'most')} of them, and share steel "
            f"with at least {steel('h5g', 'least')} to {steel('h5g', 'most')}",
            f"shows, {cases['linked_to_a_labeled_image']} of them linked to one of its images"),
        "docs/protocols/h6-inspection-loop.md": (
            linked, all_but, places("test").format("units that the intervals count are"),
            f"places of {shown('h6_random_17')} of them on average with uniform draws, and of "
            f"{shown('h6_typiclust_17')} with TypiClust; they share steel with at least "
            f"{steel('h6_random_17')} and {steel('h6_typiclust_17')}"),
        "docs/protocols/h6-pilot.md": (all_but, pilots),
        "docs/protocols/h9-pilot.md": (all_but, pilots),
        "docs/protocols/h7-monitoring.md": (all_but, places("ab_slice").format("units are"),
                                            h7.format("that")),
        "docs/protocols/h8-clustering-dinov2.md": (all_but, places("pool_and_ab_slice").format(
            "units that H8's NMI counts once each, and that its bootstrap draws, are")),
        "docs/protocols/h9-cutting-regret.md": (
            linked, all_but, places("test").format("units that the interval counts are"))}
    for path, phrases in said.items():
        text = " ".join((runner.HERE / path).read_text("utf-8").split())
        assert [phrase for phrase in phrases if phrase not in text] == [], path


def test_no_mirrored_pair_reaches_the_lead_of_a_link(tracked):
    """The lead of a link is the first multiple of 50 that no mirrored pair reaches."""
    of = tracked[0]["beside_chance"]
    assert photographs.LEAD - 50 <= of["strongest_mirrored"] < photographs.LEAD
    assert all(of["pairs_from"][s]["200"] == 0 for s in photographs.MIRRORED)
