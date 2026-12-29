"""The photographs that crops come from: photographs are made here, cut, turned and lit again."""
import io
import itertools

import numpy as np
import pytest
from PIL import Image
from scipy.ndimage import gaussian_filter

from steeldefect_perception import photographs, strips
from steeldefect_perception.photographs import Link, Pose

SIDE = photographs.SIDE


def steel(seed, shape=(420, 460)):
    """A photograph of a surface: grain, darker spots and a slow change of the light."""
    rng = np.random.default_rng(seed)
    grain = gaussian_filter(rng.normal(size=shape), 0.8)
    spots = gaussian_filter(rng.normal(size=shape), 4.0)
    light = np.linspace(-20, 20, shape[1])
    return 120 + 12 * grain / grain.std() - 18 * (spots / spots.std() > 1.5) + light


def cut(photograph, row, column, turns=0):
    """The crop at a place of a photograph, as it was filed: ``turns`` quarter turns put it back."""
    crop = photograph[row:row + SIDE, column:column + SIDE]
    return np.rot90(np.clip(np.rint(crop), 0, 255).astype(np.uint8), -turns)


def link(a, b, turns, rows, columns, lead=1000.0):
    return Link(a, b, turns, rows, columns, 0.9, 0.0, lead)


def agreeing(crops, symmetry, names=None):
    return photographs.agreeing(crops, names or ["pits"] * len(crops), symmetry, 100.0)


def found(crops, turns=0, names=None):
    lifted = [photographs.lifted(c) for c in crops]
    return photographs.leading(lifted, agreeing(lifted, photographs.TURNED[turns], names), turns)


@pytest.mark.parametrize("turns", range(4))
def test_two_crops_of_one_photograph_are_linked_where_they_were_cut(turns):
    one, other = steel(1), steel(2)
    crops = [cut(one, 20, 30), cut(other, 0, 0), cut(one, 95, 157, turns), cut(other, 210, 10)]
    for names in (None, ["pits", "pits", "scratches", "scratches"]):
        (k,) = found(crops, turns, names)
        assert (k.a, k.b, k.turns, k.rows, k.columns) == (0, 2, turns, 75, 127)
        assert k.alike > 0.99 and k.light < 0.01 and k.lead > photographs.LEAD
        assert k.one_steel and k.one_photograph
        assert all(found(crops, way, names) == [] for way in range(4) if way != turns)


def test_a_turned_pair_is_found_whichever_crop_comes_first():
    one = steel(3)
    upright, turned = cut(one, 0, 0), cut(one, 60, 40, 1)
    (k,), (back,) = found([upright, turned], 1), found([turned, upright], 3)
    assert (k.rows, k.columns) == (60, 40)
    assert photographs.back(k)[2:5] == back[2:5]


def test_one_place_under_two_lights_is_linked_and_is_not_one_photograph():
    one, rng = steel(4), np.random.default_rng(0)
    again = 0.7 * one + np.linspace(60, -20, one.shape[0])[:, None] + rng.normal(0, 4, one.shape)
    (k,) = found([cut(one, 10, 10), cut(again, 50, 30)])
    assert (k.turns, k.rows, k.columns) == (0, 40, 20)
    assert k.one_steel and k.light > 10 and not k.one_photograph


def coded(crop, quality=75):
    """The crop after it was coded in JPEG, and read again."""
    file = io.BytesIO()
    Image.fromarray(crop).save(file, "JPEG", quality=quality)
    return strips.read_grey(file)


def test_the_light_tells_what_the_mean_difference_does_not():
    """A photograph taken a grey level lighter is another one, though its crops differ by less than
    two crops of the first that were coded one by one."""
    one = steel(13)
    first, second = cut(one, 10, 10), cut(one, 50, 30)
    (same,), (lighter,) = found([coded(first), coded(second)]), found([first, second + 1])
    assert same[2:5] == lighter[2:5] == (0, 40, 20)
    gap = [np.abs(np.subtract(*(p.astype(int) for p in strips.shared(a, b, 40, 20)))).mean()
           for a, b in ((coded(first), coded(second)), (first, second + 1))]
    assert gap[0] > 2 * gap[1] and same.one_photograph and not lighter.one_photograph
    assert same.light < 0.3 and lighter.light == pytest.approx(1)


def test_the_light_is_compared_where_both_crops_show_the_steel():
    """The widest difference, light or dark, of what is left once the fine part is gone."""
    field = np.zeros((40, 60), dtype=np.uint8) + 100
    darker = np.where(np.arange(60) < 30, 100, 97).astype(np.uint8) * np.ones((40, 1), np.uint8)
    assert photographs.light_between(field, field) == 0
    assert photographs.light_between(field, darker) == photographs.light_between(darker, field)
    assert 2.5 < photographs.light_between(field, darker) < 3
    noise = np.random.default_rng(0).integers(-9, 10, field.shape)
    assert photographs.light_between(field, field + noise) < photographs.LIGHT


def printed(seed, steel_of, pits):
    """A photograph of one steel among several that bear one print: a fine and faint pattern, and
    pits, those of the print or others."""
    def noise(of, blur):
        x = gaussian_filter(np.random.default_rng(of).normal(size=(420, 460)), blur)
        return x / x.std()

    pattern = noise([seed, 0], 0.8) - gaussian_filter(noise([seed, 0], 0.8), 1.5)
    return (120 + 8 * noise([seed, steel_of], 0.8) + 9 * pattern
            - 30 * (noise([seed, 9, pits], 4.0) > 1.5))


@pytest.mark.parametrize("pits", [1, 2])
def test_marks_in_common_are_no_proof_of_one_steel(pits):
    """What a roll printed on two steels, its pits or a faint pattern alone, gives the lead of a
    link at the exact shift."""
    for seed in range(3):
        (k,) = found([cut(printed(seed, 1, 1), 10, 10), cut(printed(seed, 2, pits), 50, 30)])
        assert k[:5] == (0, 1, 0, 40, 20) and k.lead > photographs.LEAD
        assert 0.2 < k.alike < 0.45 and not k.one_steel and not k.one_photograph, seed


@pytest.mark.parametrize("grain, light, steel_too, photograph", [
    (0.5, 0.49, True, True), (0.5, 0.5, True, False), (0.499, 0.49, False, False)])
def test_what_the_grain_and_the_light_say_of_a_pair(grain, light, steel_too, photograph):
    k = Link(0, 1, 0, 0, 0, grain, light, 500.0)
    assert (k.one_steel, k.one_photograph) == (steel_too, photograph)


def test_the_marks_are_compared_where_both_crops_show_the_steel():
    """The correlation of what is coarser than the grain, as numpy gives it: a crop's own mean and
    contrast do not count."""
    one = steel(15)
    a, b = cut(one, 30, 0), 0.5 * cut(one, 0, 40) + np.linspace(0, 30, SIDE)
    for rows, columns in ((-30, 40), (-28, 41), (60, -70)):
        parts = strips.shared(photographs.coarser(a), photographs.coarser(b), rows, columns)
        assert photographs.marks_alike(a, b, rows, columns) == pytest.approx(
            np.corrcoef(*map(np.ravel, parts))[0, 1], abs=1e-5)
    assert photographs.marks_alike(a, b, -30, 40) > 0.9


@pytest.mark.parametrize("mirror", photographs.MIRRORED)
def test_a_mirrored_copy_would_be_seen_by_the_control(mirror):
    one = steel(8)
    crops = [photographs.lifted(c) for c in (
        cut(one, 0, 0), photographs.SYMMETRIES[mirror](cut(one, 40, 60)), cut(steel(9), 0, 0))]
    (k,) = agreeing(crops, mirror)
    assert (k.a, k.b, k.rows, k.columns) == (0, 1, 40, 60)
    assert all(agreeing(crops, other) == []
               for other in photographs.TURNED + photographs.MIRRORED if other != mirror)


def test_the_crops_of_one_name_come_together():
    """The second crop of a pair is the one that is turned: a pair listed the wrong way round would
    have its place wrong."""
    one = steel(3)
    crops = [photographs.lifted(c) for c in (cut(one, 0, 0), cut(one, 60, 40, 1), cut(one, 9, 9))]
    (k,) = agreeing(crops, "rot90", ["pits", "scratches", "scratches"])
    assert (k.a, k.b, k.rows, k.columns) == (0, 1, 60, 40)
    with pytest.raises(ValueError, match="do not follow each other"):
        agreeing(crops, "rot90", ["pits", "scratches", "pits"])


def test_the_names_and_the_least_lead_are_those_of_the_search():
    """Two crops of one name are compared at every shift, two of different names at every second
    one: the exact shift is found later."""
    one = steel(10)
    crops = [photographs.lifted(cut(one, 20, 30)), photographs.lifted(cut(one, 95, 157))]
    (same,), (two,) = agreeing(crops, "identity"), agreeing(crops, "identity", ["pits", "dents"])
    assert (same.rows, same.columns) == (75, 127)
    assert two.rows in (74, 76) and two.columns in (126, 128)
    assert photographs.agreeing(crops, ["pits"] * 2, "identity", same.lead - 1) == [same]
    assert photographs.agreeing(crops, ["pits"] * 2, "identity", same.lead + 1) == []


def test_what_is_coarser_leaves_the_grain_out():
    """Of a wave of 6 pixels a hundredth is left, and of one of 30 pixels a third."""
    at = np.arange(SIDE)
    fine, coarse = (np.tile(100 * np.sin(2 * np.pi * at / period), (SIDE, 1)) for period in (6, 30))
    left = [np.abs(photographs.coarser(wave)[:, 30:-30]).max() for wave in (fine, coarse)]
    assert left[0] < 1 and left[1] == pytest.approx(36.7, abs=0.5)


def test_every_symmetry_of_the_square_is_a_turn_or_a_mirror():
    assert sorted(photographs.TURNED + photographs.MIRRORED) == sorted(photographs.SYMMETRIES)
    x = np.arange(12.0).reshape(3, 4)
    for turns, name in enumerate(photographs.TURNED):
        assert np.array_equal(photographs.SYMMETRIES[name](x), np.rot90(x, turns))


def test_a_pair_is_taken_from_the_lead_on_at_the_exact_shift(monkeypatch):
    """Whatever the grain says; and its light is that of the second crop as it was turned."""
    monkeypatch.setattr(strips, "same_pixels", lambda images, pairs, near, same: [
        strips.Link(k.a, k.b, k.rows + 1, k.columns, 0.1, 9.0) for k in pairs
        if (near, same) == (np.inf, -1.0)])
    crops = [np.zeros((SIDE, SIDE)), np.eye(SIDE)[:, ::-1] * np.arange(SIDE), np.ones((SIDE, SIDE))]
    marks = [strips.Mark(0, 1, 2, 4, 200.0), strips.Mark(0, 2, 6, 8, 199.9),
             strips.Mark(1, 2, 0, 0, 300.0)]
    k, other = photographs.leading(crops, marks, 3)
    assert (other.a, other.b, other.lead) == (1, 2, 300.0)                 # each has its own lead
    assert k == Link(0, 1, 3, 3, 4, 0.1, photographs.light_between(
        *strips.shared(crops[0], np.rot90(crops[1], 3), 3, 4)), 200.0)
    assert k.light != photographs.light_between(*strips.shared(crops[0], crops[1], 3, 4))


def test_a_dark_crop_is_steel_like_the_others():
    dark = [np.clip(cut(steel(10), 0, c).astype(int) - 105, 0, 255).astype(np.uint8)
            for c in (0, 90)]
    assert np.median(dark[0]) < strips.EMPTY
    (k,) = found(dark)
    assert (k.rows, k.columns) == (0, 90)


@pytest.mark.parametrize("shape", [(200, 199), (128, 128)])
def test_a_crop_of_another_size_is_refused(shape):
    with pytest.raises(ValueError, match=f"{shape[1]} x {shape[0]} pixels, not 200 x 200"):
        photographs.lifted(np.zeros(shape, dtype=np.uint8))


# -- where each crop was cut --------------------------------------------------------------------

def test_a_move_turns_with_the_photograph():
    """Pixel by pixel, on an array: numpy says where a square goes."""
    for turns, (row, column) in itertools.product(range(-3, 5), [(1, 4), (0, 2), (5, 5)]):
        field = np.zeros((9, 9))
        field[3, 3], field[(3 + row) % 9, (3 + column) % 9] = 1, 2
        if max(3 + row, 3 + column) > 8:
            continue
        turned = np.rot90(field, turns)
        (r0, c0), (r1, c1) = (np.argwhere(turned == v)[0] for v in (1, 2))
        assert photographs.moved(row, column, turns) == (r1 - r0, c1 - c0)


def scattered(seed, n=9):
    """Crops of one photograph, cut anywhere and filed turned: the crops and their true poses."""
    rng = np.random.default_rng(seed)
    one = rng.integers(0, 256, (400, 400))
    poses = [Pose(int(rng.integers(4)), int(rng.integers(190)), int(rng.integers(190)))
             for _ in range(n)]
    return [np.rot90(one[p.row:p.row + SIDE, p.column:p.column + SIDE], -p.turns)
            for p in poses], poses


def true_link(a, b, poses, lead):
    """What the search would say of two crops of one photograph."""
    p, q = poses[a], poses[b]
    rows, columns = photographs.moved(q.row - p.row, q.column - p.column, -p.turns)
    return link(a, b, (q.turns - p.turns) % 4, rows, columns, lead)


@pytest.mark.parametrize("seed", range(4))
def test_the_crops_rebuild_their_photograph(seed):
    crops, truth = scattered(seed)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(crops)).tolist()       # a crop may be the second of several links
    pairs = [sorted((order[i], order[rng.integers(i)])) for i in range(1, len(crops))]
    links = [true_link(a, b, truth, lead) for lead, (a, b) in enumerate(pairs, 200)]
    for k in links:                                    # each link is right, and so is its reverse
        for of in (k, photographs.back(k)):
            a, b = strips.shared(crops[of.a], np.rot90(crops[of.b], of.turns), of.rows, of.columns)
            assert np.array_equal(a, b)
        assert photographs.back(photographs.back(k)) == k
    # in any order: a link may join two parts of the photograph that are turned otherwise
    poses = photographs.laid_out(len(crops), [links[i] for i in rng.permutation(len(links))])
    assert poses[0].turns == 0
    assert (min(p.row for p in poses), min(p.column for p in poses)) == (0, 0)
    canvas = np.full((800, 800), -1)
    for crop, p in zip(crops, poses):
        there = canvas[p.row:p.row + SIDE, p.column:p.column + SIDE]
        upright = np.rot90(crop, p.turns)
        assert np.array_equal(there[there >= 0], upright[there >= 0])
        there[:] = upright
    for a, b in itertools.combinations(range(len(crops)), 2):
        both = strips.shared(crops[a], crops[b], truth[b].row - truth[a].row,
                             truth[b].column - truth[a].column)[0]
        assert photographs.in_common(poses[a], poses[b]) == both.size > 0


def test_photographs_are_laid_out_apart():
    links = [link(1, 3, 0, -10, 20), link(2, 4, 1, 5, -7)]
    assert photographs.laid_out(6, links) == [
        Pose(0, 0, 0), Pose(0, 10, 0), Pose(0, 0, 7), Pose(0, 0, 20), Pose(1, 5, 0), Pose(0, 0, 0)]
    assert photographs.laid_out(2, []) == [Pose(0, 0, 0)] * 2


@pytest.mark.parametrize("third", [(0, 10, 31), (0, 10, 29), (0, 11, 30), (0, 9, 30), (1, 10, 30)])
def test_a_crop_at_two_places_is_an_error(third):
    """Three crops, and three links that must close to the pixel."""
    links = [link(0, 1, 0, 10, 0), link(1, 2, 0, 0, 30)]
    assert photographs.laid_out(3, [*links, link(0, 2, 0, 10, 30)]) == [
        Pose(0, 0, 0), Pose(0, 10, 0), Pose(0, 10, 30)]
    for of in itertools.permutations([*links, link(0, 2, *third)]):
        with pytest.raises(ValueError, match="would be at two places of its photograph"):
            photographs.laid_out(3, of)


@pytest.mark.parametrize("rows, columns, part", [
    (0, 0, (0, 200, 0, 200)), (30, -50, (30, 200, 0, 150)), (-199, 199, (0, 1, 199, 200))])
def test_the_part_of_a_crop_that_the_other_shows(rows, columns, part):
    a, b = photographs.shown(link(0, 1, 2, rows, columns))
    assert (a.start, a.stop, b.start, b.stop) == part


def test_what_two_crops_have_in_common():
    assert photographs.in_common(Pose(0, 0, 0), Pose(2, 0, 0)) == 40000
    assert photographs.in_common(Pose(0, 30, 0), Pose(0, 0, 150)) == 170 * 50
    assert photographs.in_common(Pose(0, 0, 0), Pose(0, 200, 10)) == 0
    assert photographs.in_common(Pose(0, 250, 0), Pose(0, 0, 250)) == 0
