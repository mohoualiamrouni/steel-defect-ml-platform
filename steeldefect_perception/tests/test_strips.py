"""The reading of the two public strip sets (steeldefect_perception/strips.py) on drawn images: a
strip photographed once, cut by a moving window, coded in JPEG, then mirrored as CR7-DET's files
are. Where the real files are at hand, experiments/strips/run_strip_audit.py --check counts them
again."""
import io
import threading
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from steeldefect_perception import strips
from steeldefect_perception.strips import CR7_DET, LEAD, SIDE, X_SDD, Box, Link, Mark


def _links(images, least=LEAD):
    return strips.same_pixels(images, strips.same_marks(images, least))


def _strip(seed, columns=800, rows=128):
    """Rolled steel, roughly: a grain, a light that varies across the strip."""
    from scipy.ndimage import gaussian_filter

    rng = np.random.default_rng(seed)
    light = 90 + 40 * np.sin(np.linspace(0, 3, columns))
    marks = 25 * gaussian_filter(rng.normal(size=(rows, columns)), 1.0)
    return np.clip(light + marks, 0, 255).astype(np.uint8)


def _window(strip, start, side=SIDE):
    """400 columns of the strip from ``start``, black past its end."""
    out = np.zeros((strip.shape[0], side), dtype=np.uint8)
    part = strip[:, start:start + side]
    out[:, :part.shape[1]] = part
    return out


def _mirrored(band, above=136):
    return np.pad(band, ((above, SIDE - above - len(band)), (0, 0)), mode="symmetric")


def _coded(grey, quality=75):
    """The image after it was coded in JPEG, as each file of the set was, and read again."""
    file = io.BytesIO()
    Image.fromarray(grey).save(file, "JPEG", quality=quality)
    return strips.read_grey(file)


# -- the grain ----------------------------------------------------------------------------------

def test_a_grain_has_neither_the_light_nor_the_size_of_the_marks():
    rows = _strip(0, SIDE)
    x = strips.grain(rows)
    assert np.ptp(rows.mean(axis=0)) > 30 and np.ptp(x.mean(axis=0)[8:-8]) < 0.8
    assert x.dtype == np.float32 and x.min() == -1 and x.max() == 1 and 0.6 < x.std() < 0.9
    # the same marks twice as strong, under another light
    other = 60 + 2 * (rows.astype(float) - rows.mean(axis=0)) + 1.2 * rows.mean(axis=0)
    assert strips.alike(x, strips.grain(np.clip(other, 0, 255))) > 0.99
    # a line 100 grey levels above the rest weighs no more than any other mark
    cut = rows.copy()
    cut[60:62] = 250
    assert np.abs(strips.grain(cut)[59:63]).max() == 1
    assert strips.alike(x, strips.grain(cut)) > 0.8


def test_what_shows_no_strip_has_no_grain():
    rows = _window(_strip(0, 520), 200)                       # its last 80 columns are black
    x = strips.grain(rows)
    # nor have the 8 columns beside them: the edge of the strip is no mark of the steel
    assert (x[:, 312:] == 0).all() and (np.abs(x[:, :312]).sum(axis=0) > 0).all()
    assert strips.dark_columns(rows).sum() == 80 and strips.dark_columns(rows)[320:].all()
    assert strips.on_strip(rows).tolist() == [True] * 312 + [False] * 88
    assert [strips.beyond_strip(of) for of in (rows, rows[:, ::-1], rows[:, :320], rows[:, 320:])
            ] == [80, 80, 0, 80]
    rows[:70, 50] = 39                                        # more than half of the column
    assert np.flatnonzero(strips.dark_columns(rows))[0] == 50
    assert np.flatnonzero(~strips.on_strip(rows))[:17].tolist() == list(range(42, 59))
    # a dark column inside the strip is not beyond it
    assert strips.beyond_strip(rows) == 80
    assert strips.beyond_strip(np.pad(rows, ((0, 0), (7, 0)))) == 87
    rows[:70, 50] = 40
    assert not strips.dark_columns(rows)[:320].any()
    # the usual size of the marks is that of the strip, were most of the image black
    full = _window(_strip(0), 0)
    part = full.copy()
    part[:, 120:] = 0
    left = strips.grain(part)[:, :100]
    assert np.abs(left - strips.grain(full)[:, :100]).max() < 0.1
    # a pixel shows strip from a grey level of 30 on
    full[10, 50], full[20, 50] = 29, 30
    assert strips.grain(full)[[10, 20], 50].tolist() == [0, -1]
    black, flat = np.zeros((128, SIDE), np.uint8), np.full((128, SIDE), 90, np.uint8)
    for image in (black, flat):
        assert (strips.grain(image) == 0).all()
        assert strips.alike(strips.grain(image), x) == 0


# -- the real rows ------------------------------------------------------------------------------

@pytest.mark.parametrize("above, height", [(136, 128), (78, 244), (100, 200), (0, 250), (150, 250)])
def test_the_real_rows_of_a_mirrored_image_come_back(above, height):
    band = _strip(0, SIDE, height)
    grey = _mirrored(band, above)
    assert grey.shape == (SIDE, SIDE)
    first, end = strips.real_rows(grey)
    assert (first, end) == (above, above + height) and np.array_equal(grey[first:end], band)
    # the file's coding does not hide them, on its grid of 8 rows or off it
    assert strips.real_rows(_coded(grey)) == (above, above + height)


def test_an_image_that_is_not_mirrored_is_real_from_end_to_end():
    whole = _strip(1, SIDE, SIDE)
    assert strips.real_rows(whole) == (0, SIDE) and strips.mirrors(whole)[1].max() < 0.2
    # a line across the strip is its own mirror copy; the rows around it are not
    whole[198:202] = 220
    assert strips.real_rows(whole) == (0, SIDE)
    # and lines along it are their own copy about every row: most of what this one shows
    lines = np.random.default_rng(3).normal(0, 25, SIDE) + _strip(3, SIDE, SIDE) / 4 + 90
    lines[:, :-40] = 20
    lined = np.clip(lines, 0, 255).astype(np.uint8)
    x = strips.grain(lined)
    assert strips.alike(x[:200], x[200:][::-1]) > strips.SAME
    assert strips.real_rows(lined) == (0, SIDE) and strips.mirrors(lined)[1].max() < 0.4
    assert strips.real_rows(np.full((SIDE, SIDE), 90, np.uint8)) == (0, SIDE)
    # an axis nearer to the edge than 8% of the rows is not looked for
    assert strips.mirrors(whole)[0].tolist() == list(range(32, 369))
    assert strips.real_rows(_mirrored(_strip(2, SIDE, 368), 32)) == (32, SIDE)
    assert strips.real_rows(_mirrored(_strip(2, SIDE, 369), 31)) == (0, SIDE)


# -- the images that show the same pixels -------------------------------------------------------

def _found(links):
    return {(k.a, k.b, k.rows, k.columns) for k in links}


def test_the_windows_of_one_photograph_are_one_piece_at_any_step():
    one, two = _strip(0, 1000), _strip(1)
    images = [_window(one, 200), _window(two, 0), _window(one, 0), _window(two, 337),
              _window(one, 568)]
    links = _links(images)
    assert _found(links) == {(0, 2, 0, -200), (0, 4, 0, 368), (1, 3, 0, 337)}
    assert all(k.alike > 0.999 and k.gap == 0 for k in links)
    assert strips.joined(5, links).tolist() == [0, 1, 0, 1, 0]
    assert strips.places(links, [0, 2, 4]) == {0: (0, 200), 2: (0, 0), 4: (0, 568)}
    assert strips.places(links, [1, 3]) == {1: (0, 0), 3: (0, 337)}
    assert strips.places(links, [1]) == {1: (0, 0)}


def test_windows_coded_one_by_one_are_still_one_photograph():
    """At a multiple of 8 columns the two codings cut the photograph into the same blocks, and the
    shared pixels are equal but at the edge; at any other shift each has its own losses."""
    strip = _strip(0)
    first, eight, four = (_coded(_window(strip, start)) for start in (0, 200, 100))
    ((_, _, _, columns, alike, gap),) = _links([first, eight])
    assert columns == 200 and alike > 0.98 and gap < 0.1
    ((_, _, _, columns, alike, gap),) = _links([first, four])
    assert columns == 100 and strips.SAME < alike < 0.98 and 0.5 < gap < strips.NEAR


def test_neither_a_mirrored_window_nor_another_strip_nor_a_sliver_is_a_link():
    """Six columns of a window in common are under the 1,000 pixels that a mark covers."""
    strip = _strip(0)
    first = _window(strip, 0)
    for other in (_window(strip, 200)[:, ::-1], _window(strip, 200)[::-1], _window(_strip(1), 200),
                  _window(strip, 394)):
        assert _links([first, other]) == []
    assert _found(_links([first, _window(strip, 392)])) == {(0, 1, 0, 392)}


def test_the_exact_shift_is_where_the_shared_parts_agree_best():
    """Two windows share nine columns, and a scratch along them. By the grains of the whole windows,
    whose blur stops at an edge where the other window goes on, the best shift is a column off."""
    photograph = _strip(7, 300).astype(int)
    photograph[:, 120:127] -= 40
    windows = [np.clip(photograph[:, start:start + 128], 0, 255).astype(np.uint8)
               for start in (0, 119)]
    whole = [strips.grain(w) for w in windows]
    off, exact = (strips.alike(*strips.shared(*whole, 0, columns)) for columns in (118, 119))
    assert off > exact + 0.1
    ((*_, rows, columns, _),) = marks = strips.same_marks(windows, LEAD / 2)
    assert max(abs(rows), abs(columns - 119)) <= 1
    for mark in (*marks, Mark(0, 1, 1, 118, LEAD), Mark(0, 1, -1, 120, LEAD)):
        ((_, _, *place, alike, gap),) = strips.same_pixels(windows, [mark])
        assert place == [0, 119] and alike > 0.999 and gap == 0


def test_the_grain_and_the_grey_levels_must_both_agree():
    strip = _strip(0)
    first, second = _window(strip, 0), _window(strip, 200)
    # the same marks under a light 5 grey levels stronger are not the same pixels, 3 may be
    assert _links([first, second + 5]) == []
    ((_, _, _, columns, alike, gap),) = _links([first, second + 3])
    assert columns == 200 and alike > 0.99 and gap == pytest.approx(3)
    # they are one place, for who asks for no more
    marks = strips.same_marks([first, second + 5], LEAD)
    ((_, _, _, columns, alike, gap),) = strips.same_pixels([first, second + 5], marks, near=np.inf)
    assert columns == 200 and alike > 0.99 and gap == pytest.approx(5)
    # nor is the same light over another grain, within a grey level or two
    light = np.tile(np.linspace(40, 230, SIDE), (128, 1))
    rng = np.random.default_rng(0)
    images = [np.clip(light + rng.normal(0, 1.5, light.shape), 0, 255).astype(np.uint8)
              for _ in range(2)]
    assert np.abs(images[0].astype(int) - images[1]).mean() < 2
    assert _links(images) == []
    # two images with less than half of their marks in common show one mark, not the same pixels
    common, *own = (rng.normal(0, 1, light.shape) for _ in range(3))
    images = [np.clip(light + 1.4 * common + 1.5 * mine, 0, 255).astype(np.uint8) for mine in own]
    marks = strips.same_marks(images, LEAD)
    assert _found(marks) == {(0, 1, 0, 0)}
    assert strips.alike(*map(strips.grain, images)) < strips.SAME
    assert strips.same_pixels(images, marks) == strips.same_pixels(images, marks, np.inf) == []


def test_columns_without_strip_link_nothing_by_themselves():
    """Past the end of a strip the window is black: two strips that end at one column, or two
    windows that are half black, show no mark in common."""
    ends = [_window(_strip(seed, 520), 200) for seed in (0, 1)]
    past = [_window(_strip(seed, 400), 200) for seed in (2, 3)] + [np.zeros((128, SIDE), np.uint8)]
    assert strips.same_marks([*ends, *past], 15.0) == []
    # what is left of the strip beside the black still links, and its gap is counted there alone
    strip = _strip(4, 520)
    ((a, b, _, columns, _, gap),) = _links([_window(strip, 150), _window(strip + 2, 200)])
    assert (a, b, columns) == (0, 1, 50) and gap == pytest.approx(2)


def _strongest(a, b, aside=strips.ASIDE, step=strips.STEP):
    """The strongest mark of two images by the words of ``same_marks``: the shifts are tried one by
    one, on the blocks that show strip in both images. Its evidence, its place and its lead."""
    blocks = []
    for image in (a, b):
        rows, columns = (range(0, side - 1, step) for side in image.shape)
        x, strip = strips.without_lines(image), strips.on_strip(image)
        shown = [strip[c] and strip[c + 1] for c in columns]
        blocks.append((np.array([[x[r:r + 2, c:c + 2].mean() for c in columns] for r in rows]),
                       np.array([shown] * len(rows))))
    (x, on_x), (y, on_y) = blocks
    sure = {(0, 0): 0.0}
    for r in range(1 - len(y), len(x)):
        for c in range(1 - y.shape[1], x.shape[1]):
            u, v = strips.shared(x, y, r, c)
            both = np.logical_and(*strips.shared(on_x, on_y, r, c))
            area = both.sum() * step ** 2 / 4                  # in blocks that do not overlap
            if area >= strips.SLIVER:
                sure[step * r, step * c] = float(
                    strips.evidence(strips.alike(u[both], v[both]), area))
    best = max(sure, key=sure.get)
    others = [value for at, value in sure.items()
              if max(abs(at[0] - best[0]), abs(at[1] - best[1])) > aside]
    return sure[best], *best, sure[best] - max(others, default=0.0)


def _turned(*axes):
    return lambda image: np.flip(image, axes)


def test_the_search_gives_what_each_shift_gives_in_turn():
    """Pairs that share a part of their strip or nothing at all, of three sizes, black from an even
    column or an odd one on, on the left, on the right or in the middle. No two bear one name."""
    strip = _strip(0, 200, 90)
    images = [strip[:40, :90].copy(), strip[14:54, 30:120].copy(), strip[4:44, 61:151].copy(),
              strip[20:71, 40:101].copy(), _strip(1, 90, 40), strip[30:63, 20:141].copy(),
              _strip(2, 90, 40)]
    images[1][:, 71:], images[2][:, :18], images[4][:, 40:47] = 0, 0, 0
    images[5][:, 100:] = 0
    found = {(k.a, k.b): k for k in strips.same_marks(images, 1e-6, "abcdefg")}
    assert len(found) == 21
    for (a, b), k in found.items():
        sure, rows, columns, lead = _strongest(images[a], images[b])
        assert (k.rows, k.columns) == (rows, columns), (a, b)
        assert k.lead == pytest.approx(lead, rel=1e-3, abs=1e-3 * sure), (a, b)
        # it is kept from its own lead on, whichever part of the images the black hides
        pair = [images[a], images[b]]
        assert len(strips.same_marks(pair, max(k.lead - 0.1, 0), "ab")) == 1
        assert strips.same_marks(pair, k.lead + 0.1, "ab") == []
    # and so among the others
    level = sorted(k.lead for k in found.values())[10]
    assert {(k.a, k.b) for k in strips.same_marks(images, level * 0.999, "abcdefg")} == {
        pair for pair, k in found.items() if k.lead >= level}
    # the same with the mirror copies, those of an odd width being cut on the other side
    for axes in ((1,), (0,), (0, 1)):
        turned = {(k.a, k.b): k.lead for k in strips.same_marks(
            images, 1e-6, "abcdefg", _turned(*axes))}
        for a, b in ((0, 1), (0, 2), (1, 2), (1, 4), (2, 4)):
            sure, *_, lead = _strongest(images[a], np.flip(images[b], axes))
            assert turned[a, b] == pytest.approx(lead, rel=1e-3, abs=1e-3 * sure)


def test_two_files_of_one_name_are_compared_at_every_shift():
    """Two windows 11 rows and 21 columns apart, one of them black from column 47 on, where the
    other shows strip, and another steel. The place is exact, and what an odd shift hides from two
    files of two names comes back."""
    strip = _strip(0, 120, 60)
    images = [strip[:48, :86].copy(), strip[11:59, 21:107].copy(), _strip(1, 86, 48)]
    images[1][:, 47:] = 0
    one_name, two_names = ({(k.a, k.b): k for k in strips.same_marks(images, 1e-6, names)}
                           for names in (None, ("pits", "dents", "pits")))
    assert (one_name[0, 1].rows, one_name[0, 1].columns) == (11, 21)
    assert one_name[0, 1].lead > 1.5 * two_names[0, 1].lead
    for (a, b), k, step in ((pair, of[pair], step) for of, step in ((one_name, 1), (two_names, 2))
                            for pair in of if step == 1 or 1 in pair):
        sure, rows, columns, lead = _strongest(images[a], images[b], step=step)
        assert (k.rows, k.columns) == (rows, columns)
        assert k.lead == pytest.approx(lead, rel=1e-3, abs=1e-3 * sure)
    # the two that bear one name
    assert two_names[0, 2].lead == pytest.approx(one_name[0, 2].lead, rel=1e-5)
    for names, step in ((None, 1), ("ab", 2)):
        ((*_, turned),) = strips.same_marks(images[:2], 1e-6, names, _turned(0, 1))
        sure, *_, lead = _strongest(images[0], images[1][::-1, ::-1], step=step)
        assert turned == pytest.approx(lead, rel=1e-3, abs=1e-3 * sure)
    # the same evidence for both where the shift is even: the area is counted once
    pair = [strip[:, :100], strip[10:, 20:]]
    ((*place, one),), ((*same, two),) = (strips.same_marks(pair, LEAD, k) for k in ("aa", "ab"))
    assert place == same == [0, 1, 10, 20] and one == pytest.approx(two, rel=0.03)


def test_each_pair_is_compared_once_whatever_the_order_of_the_names():
    """Six windows of one strip under three names, of two sizes, listed in no order."""
    strip = _strip(0, 260, 60)
    images = [strip[:, 12 * k:12 * k + 80 + 20 * (k == 4)] for k in range(6)]
    marks = strips.same_marks(images, 1.0, ("pits", "dents", "pits", "linear", "dents", "pits"))
    assert [(k.a, k.b, k.rows, k.columns) for k in marks] == [
        (a, b, 0, 12 * (b - a)) for a in range(6) for b in range(a + 1, 6)]


def test_a_mark_is_weighed_on_the_strip_that_both_images_show():
    """The same lead whether the black beside the strip is in the image or cut off, on either
    side, and in one image or in both."""
    one, other = (_strip(seed, 300).astype(float) for seed in (0, 1))
    images = [np.clip(one + mine, 0, 255).astype(np.uint8) for mine in (0, other - 90)]
    ((_, _, *place, sure),) = strips.same_marks([i[:, 8:-8] for i in images], LEAD)
    for before, after in ((50, 0), (0, 60), (30, 40)):
        black = [np.pad(i, ((0, 0), (before, after))) for i in images]
        for a, b, moved in ((*black, 0), (black[0], images[1][:, 8:-8], before + 8)):
            ((_, _, rows, columns, found),) = strips.same_marks([a, b], LEAD)
            assert (rows, columns) == (place[0], place[1] + moved)
            assert found == pytest.approx(sure, rel=0.05)
    # nine columns of strip beside the black are one column of grain: too little for any mark
    thin = np.pad(_strip(2, 9), ((0, 0), (0, 200)))
    assert strips.same_marks([thin, thin], 1e-3) == []


def test_the_same_image_is_linked_once_and_an_image_without_grain_never():
    image = _window(_strip(0), 0)
    ((a, b, rows, columns, _, gap),) = _links([image, image.copy()])
    assert (a, b, rows, columns, gap) == (0, 1, 0, 0, 0)
    flat = np.full((128, SIDE), 90, np.uint8)
    assert _links([flat, flat.copy()]) == []
    assert strips.same_marks([], LEAD) == [] and strips.same_marks([image], LEAD) == []


def test_the_pairs_of_one_name_can_be_left_out():
    photograph = _strip(0, 400, 64)
    images = [photograph[:, c:c + 64] for c in (0, 20, 41, 200, 222)] + [photograph[:, 210:280]]
    names = ["a", "a", "b", "a", "b", "c"]
    for turned in (None, np.flipud):            # one image in two is filed upside down for it
        several = [np.flipud(i) if turned and k % 2 else i for k, i in enumerate(images)]
        every, across = (strips.same_marks(several, 50.0, names, turned, across=only)
                         for only in (False, True))
        assert across == [k for k in every if names[k.a] != names[k.b]] != every
    assert strips.same_marks(images[:2], 50.0, ["a", "a"], across=True) == []


def test_every_pair_is_found_whatever_the_blocks(monkeypatch):
    """More images than are made ready together (56) or compared at once (7), of one photograph and
    in no order."""
    monkeypatch.setattr(strips, "BLOCK", 2 ** 19)
    monkeypatch.setattr(strips, "BATCH", 2 ** 16)
    photograph = _strip(0, 48 + 6 * 140, 48)
    order = np.random.default_rng(0).permutation(140).tolist()
    images = [photograph[:, 6 * k:6 * k + 48] for k in order]
    marks = strips.same_marks(images, LEAD)
    assert _found(marks) == {(a, b, 0, 6 * (order[b] - order[a]))
                             for a in range(140) for b in range(a + 1, 140)
                             if abs(order[b] - order[a]) * 6 <= 26}
    assert marks == sorted(marks)
    # an image of another size is compared with those of every block, listed first or last
    start = 6 * order[139]
    wide = photograph[:, start:start + 60]
    beside = {(a, 6 * order[a] - start) for a in range(140)
              if min(6 * order[a] + 48, start + 60) - max(6 * order[a], start) >= 24}
    assert {a >= 56 for a, _ in beside} == {True, False}
    last, first = (strips.same_marks(of, LEAD) for of in ([*images, wide], [wide, *images]))
    assert _found(last) - _found(marks) == {(a, 140, 0, -moved) for a, moved in beside}
    assert {k for k in _found(first) if k[0] == 0} == {(0, a + 1, 0, moved) for a, moved in beside}
    # one of the last block that shows less strip than the others gives what it gives alone
    images[139] = np.where(np.arange(48) < 40, images[139], 0).astype(np.uint8)
    found = [k for k in strips.same_marks(images, LEAD) if k.b == 139]
    assert len(found) == 5
    for a, _, *place, lead in found:
        ((*_, rows, columns, alone),) = strips.same_marks([images[a], images[139]], LEAD)
        assert [rows, columns] == place and alone == pytest.approx(lead, rel=1e-3)


def test_windows_moved_both_ways_are_found_at_every_shift():
    photograph = _strip(0, 700, 700)
    at = [(100, 200), (300, 100), (0, 0), (223, 300), (101, 199)]
    images = [_coded(photograph[r:r + SIDE, c:c + SIDE]) for r, c in at] + [_strip(1, SIDE, SIDE)]
    links = _links(images)
    assert _found(links) == {(a, b, at[b][0] - at[a][0], at[b][1] - at[a][1])
                             for a in range(5) for b in range(a + 1, 5)}
    assert strips.places(links, range(5)) == {i: place for i, place in enumerate(at)}


def test_windows_of_several_sizes_are_compared():
    """One photograph cut at 400, 244 and 128 rows, and at other widths, in no order of size."""
    photograph = _strip(0, 700, 700)
    cut = [(40, 300, 244, 400), (0, 0, 400, 400), (150, 100, 128, 400), (240, 260, 130, 122),
           (156, 330, 128, 200)]
    images = [photograph[r:r + h, c:c + w] for r, c, h, w in cut]
    links = _links(images)
    assert _found(links) == {(a, b, cut[b][0] - cut[a][0], cut[b][1] - cut[a][1])
                             for a in range(5) for b in range(a + 1, 5)}
    assert strips.places(links, range(5)) == {i: c[:2] for i, c in enumerate(cut)}
    # the two parts that the images give have one size, and the same pixels
    for a, b, rows, columns, *_ in links:
        one, two = strips.shared(images[a], images[b], rows, columns)
        assert one.shape == two.shape and np.array_equal(one, two)


# -- the images that show one mark --------------------------------------------------------------

def _stamped(seed, row, column, stamp):
    """Another steel, with the same print of a roll at this place."""
    image = _strip(seed, 128).astype(float)
    image[row:row + len(stamp), column:column + stamp.shape[1]] += stamp
    return _coded(np.clip(image, 0, 255).astype(np.uint8), 90)


def test_the_threads_find_the_plans_of_their_transforms_made(monkeypatch):
    """SciPy keeps the last ten plans of each kind of transform and of each precision, and a single
    line has its own. In SciPy 1.18 on Windows, two threads that add one at once can crash."""
    from scipy import fft

    kept, lock, by_threads = defaultdict(list), threading.Lock(), {"found": 0, "added": 0}

    def ask(x, kind, length):
        """What the store does when a transform of ``x`` asks for this plan."""
        with lock:
            store = kept[kind, x.dtype in (np.float32, np.complex64)]
            if threading.current_thread() is not threading.main_thread():
                by_threads["found" if length in store else "added"] += 1
            store[:] = [k for k in store if k != length][-9:] + [length]

    def spy(name):
        make = getattr(fft, name)

        def call(x, size=None):
            *rows, columns = np.atleast_1d(x.shape if size is None else size)
            ask(x, "real", (columns, x.ndim == 1))
            for length in rows[-1:] if name.endswith("2") else ():
                ask(x, "complex", length)
            return make(x, size)
        monkeypatch.setattr(fft, name, call)

    for name in ("rfft", "irfft", "rfft2", "irfft2"):
        spy(name)
    photograph = _strip(0, 160, 160)
    images = [photograph[:64 + 9 * k, :60 + 13 * k] for k in range(8)]
    assert _found(strips.same_marks(images, 100.0)) == {
        (a, b, 0, 0) for a in range(8) for b in range(a + 1, 8)}
    assert len(kept) == 3 and all(len(store) == 10 for store in kept.values())     # each was full
    assert by_threads["found"] > 100 and by_threads["added"] == 0


def test_photographs_that_follow_each_other_show_one_mark():
    """24 rows in common, another light on each: neither the grey levels nor the area would do."""
    photograph = _strip(0, 128, 400).astype(float)
    images = [_coded((light * photograph[r:r + 128] + 30).astype(np.uint8), 90)
              for r, light in ((0, 1.0), (104, 0.7), (208, 0.9))] + [_strip(1, 128)]
    marks = strips.same_marks(images, LEAD)
    assert _found(marks) == {(0, 1, 104, 0), (1, 2, 104, 0)}
    assert strips.joined(4, marks).tolist() == [0, 0, 0, 3]
    assert strips.same_pixels(images, marks) == []
    # a pair is kept from its own lead on, and no further
    least = min(k.lead for k in marks)
    assert len(strips.same_marks(images, least - 1)) == 2
    assert len(strips.same_marks(images, least + 1)) == 1


def test_the_print_of_one_roll_is_one_mark_on_another_steel():
    stamp = 60.0 * (_strip(9, 60, 60) > np.median(_strip(9, 60, 60)))
    images = [_stamped(1, 10, 20, stamp), _stamped(2, 40, 60, stamp), _stamped(3, 64, 0, stamp),
              _strip(4, 128)]
    marks = strips.same_marks(images, LEAD)
    assert _found(marks) == {(0, 1, -30, -40), (0, 2, -54, 20), (1, 2, -24, 60)}
    assert strips.same_pixels(images, marks) == []


def _lined(seed, first, columns, slant, end=128, side=128):
    """Another steel, with dark lines at these columns after the first one, down to the row
    ``end``: they move by ``slant`` columns from one end of the image to the other."""
    image = _strip(seed, side, side).astype(float)
    for r in range(end):
        for c in columns:
            image[r, first + c + slant * r // side:][:4] -= 80
    return np.clip(image, 0, 255).astype(np.uint8)


def test_slanted_lines_agree_all_along_themselves_and_are_no_mark():
    """The evidence for the best shift is four times the lead of a mark, and another shift along the
    lines has nearly as much. So it is in a copy that was turned both ways, and in no other."""
    one, other = (_lined(seed, first, (0, 14), slant=20) for seed, first in ((1, 10), (2, 60)))
    evidence, _, columns, lead = _strongest(one, other)
    assert evidence > 4 * LEAD and lead < LEAD / 2 and abs(columns + 50) <= 2
    assert strips.same_marks([one, other], LEAD / 2) == []
    evidence, _, _, lead = _strongest(one, np.flip(other, (0, 1)))
    assert evidence > 3 * LEAD and lead < LEAD / 2
    for axes in (0, 1):
        assert _strongest(one, np.flip(other, axes))[0] < LEAD / 3
    # the limit of the rule: a shift along the lines loses a part of their length, and that of four
    # strong ones, nearly straight, is worth the lead of a mark
    one, other = (_lined(seed, first, (0, 14, 28, 42), slant=12)
                  for seed, first in ((1, 10), (2, 30)))
    assert _strongest(one, other)[-1] > 2 * LEAD


def test_the_lead_is_over_the_shifts_more_than_8_pixels_away():
    """Lines that end at one row have a place, and nearly agree a little further on."""
    one, other = (_lined(seed, first, (0, 14, 37, 65), slant=12, end=70)
                  for seed, first in ((1, 10), (2, 30)))
    other = other[::-1]
    nearer, lead, further = (_strongest(one, other, aside)[-1] for aside in (6, 8, 10))
    assert nearer + 10 < lead < further - 10
    ((*_, found),) = strips.same_marks([one, other], 1.0, "ab")
    assert found == pytest.approx(lead, rel=1e-3)
    # these are pixels at every shift too, along the rows and along the columns
    one, other = (_lined(seed, first, (0, 9, 23), slant=9, end=50, side=64)
                  for seed, first in ((1, 6), (2, 14)))
    nearer, lead, further = (_strongest(one, other, aside, step=1)[-1] for aside in (6, 8, 10))
    assert nearer + 10 < lead < further - 10
    for pair in ([one, other], [one.T, other.T]):
        ((*_, found),) = strips.same_marks(pair, 1.0)
        assert found == pytest.approx(lead, rel=1e-3)


def test_lines_that_every_photograph_has_are_no_mark():
    lines = np.zeros((128, 128))
    lines[:, 30:33], lines[:, 90:92], lines[60:62] = 70, 50, 60
    images = [np.clip(_strip(seed, 128) + lines, 0, 255).astype(np.uint8) for seed in range(6)]
    assert strips.same_marks(images, LEAD) == []
    x = strips.without_lines(images[0])
    assert np.abs(x.mean(axis=1)).max() < 1e-6
    assert np.abs(x[:, 31]).mean() < 0.5 * np.abs(strips.grain(images[0])[:, 31]).mean()
    # the means are those of the strip, and what is beyond it stays at 0
    beside = np.pad(images[0], ((0, 0), (0, 100)))
    x = strips.without_lines(beside)
    assert (x[:, 120:] == 0).all() and np.abs(x[:, :120].mean(axis=1)).max() < 1e-6


def test_the_evidence_weighs_a_correlation_by_its_area():
    area = np.array([100, 100, 1000, 100, 100])
    found = strips.evidence(np.array([0.0, 0.5, 0.5, -0.9, 1.0]), area)
    assert found.tolist() == pytest.approx([0, 100 * np.log(4 / 3), 1000 * np.log(4 / 3), 0,
                                            -100 * np.log(1 - 0.9995 ** 2)])


def test_a_sliver_in_common_is_no_mark():
    """The last columns of one image are the first ones of another. Blocks that overlap count for
    the pixels that they add, so eight columns are enough for two files of two names, and nine for
    two of one name. With eight, these can be found by the next shift, which gives them nine."""
    first, second = _strip(0, 128), _strip(1, 128)
    for names, wide, at in ((None, 7, None), (None, 8, 119), (None, 9, 119), ("ab", 6, None),
                            ("ab", 8, 120)):
        beside = second.copy()
        beside[:, :wide] = first[:, -wide:]
        marks = strips.same_marks([first, beside], LEAD, names)
        assert _found(marks) == ({(0, 1, 0, at)} if at else set()), (names, wide)
        assert _found(strips.same_pixels([first, beside], marks)) == (
            {(0, 1, 0, 128 - wide)} if at else set())


def test_a_mark_is_where_the_evidence_is_the_strongest_not_the_correlation():
    """Two images share two thirds of their marks from end to end, and all of them on 8 columns."""
    first, own = _strip(0, 128).astype(float), _strip(1, 128).astype(float)
    second = first + own - 90 - 40 * np.sin(np.linspace(0, 3, 128))
    second[:, :8] = first[:, -8:]
    images = [np.clip(i, 0, 255).astype(np.uint8) for i in (first, second)]
    x = [strips.in_blocks(strips.without_lines(i), 2) for i in images]
    assert strips.alike(*strips.shared(*x, 0, 60)) > 0.9 > 0.7 > strips.alike(*x)
    assert _found(strips.same_marks(images, LEAD)) == {(0, 1, 0, 0)}


def test_turned_copies_say_what_chance_gives():
    photograph = _strip(0, 128, 232)
    images = [photograph[:128], photograph[104:]]
    # each image is compared with a turned copy of those after it: a copy that was turned already
    # is turned back, the black beside it too
    beside = np.pad(images[1], ((0, 0), (0, 60)))
    for axes in ((1,), (0,), (0, 1)):
        for names in (None, "ab"):
            assert strips.same_marks(images, LEAD, names, _turned(*axes)) == []
            for copy in (images[1], beside):
                assert _found(strips.same_marks([images[0], np.flip(copy, axes)], LEAD, names,
                                                _turned(*axes))) == {(0, 1, 104, 0)}


def test_an_odd_last_row_or_column_is_left_out_of_the_blocks():
    image = np.arange(35.0).reshape(5, 7)
    assert strips.in_blocks(image, 2).tolist() == [[4, 6, 8], [18, 20, 22]]
    assert strips.in_blocks(image, 1).tolist() == [
        [4 + column + 7 * row for column in range(6)] for row in range(4)]
    images = [_strip(0, 129, 131), _strip(0, 129, 131)]
    assert _found(strips.same_marks(images, LEAD)) == {(0, 1, 0, 0)}


def test_the_files_of_a_group_are_linked_or_bear_the_name_of_one_print():
    files = [strips.ImageFile(str(i), name, None) for i, name in enumerate(
        ("dents", "pits", "linear", "dents", "pits", "linear", "dents"))]
    marks = [Mark(1, 2, 0, 0, 300.0), Mark(3, 5, 0, 0, 300.0)]
    assert strips.group_of(files, marks, ()).tolist() == [0, 1, 1, 3, 4, 3, 6]
    assert strips.group_of(files, marks, ("dents",)).tolist() == [0, 1, 1, 0, 4, 0, 0]
    assert strips.group_of(files, [], ("dents", "pits")).tolist() == [0, 1, 2, 0, 1, 5, 0]
    assert strips.group_of([], [], ("dents",)).tolist() == []
    # or are put together, with what is linked to each
    assert strips.group_of(files, marks, (), [4, 2, 6]).tolist() == [0, 1, 1, 3, 1, 3, 1]
    assert strips.group_of(files, marks, ("dents",), [4]).tolist() == [0, 1, 1, 0, 4, 0, 0]


# -- the long scratches -------------------------------------------------------------------------

def _scratched(seed, *lines, rows=slice(None), columns=SIDE, depth=40):
    """128 rows of steel with dark lines of four pixels: the column of each at the middle row, and
    the columns by which it moves from the first row to the last."""
    image = _strip(seed, columns).astype(float)
    for column, slant in lines:
        for r in range(128)[rows]:
            at = column + slant * (r / 127 - 0.5)
            image[r, round(at - 1.5):round(at + 2.5)] -= depth
    return np.clip(image, 0, 255).astype(np.uint8)


def test_a_long_scratch_is_found_with_its_slant():
    lines = [(30, -5), (170, -2), (240, 0), (300, 5.5), (360, 12)]
    image = _coded(_scratched(0, *lines))
    # a copy turned one way has the other slants, and one turned both ways the same ones
    for copy, column_of, way in ((image, lambda c: c, 1), (image[::-1], lambda c: c, -1),
                                 (image[:, ::-1], lambda c: SIDE - 1 - c, -1),
                                 (image[::-1, ::-1], lambda c: SIDE - 1 - c, 1)):
        found = np.array(strips.long_lines(copy))
        there = np.array(sorted((column_of(column), way * slant) for column, slant in lines))
        assert found.shape == (5, 2) and (np.abs(found - there) <= (1, 1)).all()
    assert strips.long_lines(_strip(0, SIDE)) == []


def test_a_long_scratch_is_dark_on_60_rows_in_100():
    for rows, lines in ((slice(0, 72), 0), (slice(0, 82), 1), (slice(46, None), 1)):
        assert len(strips.long_lines(_scratched(0, (200, 3), rows=rows))) == lines, rows
    # nor is one that slants more than 12 columns, one paler than the steel, or a wide shadow
    assert strips.long_lines(_scratched(0, (200, 24))) == []
    pale = 255 - _scratched(0, (200, 3))
    assert strips.long_lines(pale) == [] and len(strips.long_lines(255 - pale)) == 1
    shadow = _strip(0, SIDE).astype(float)
    shadow[:, 180:240] -= 40
    assert all(abs(column - 210) > 20 for column, _ in strips.long_lines(
        np.clip(shadow, 0, 255).astype(np.uint8)))


def test_a_long_scratch_is_darker_than_the_steel_by_twice_the_usual_difference():
    for seed in range(6):
        for depth, lines in ((18, 1), (14, 0)):
            found = strips.long_lines(_scratched(seed, (200, 3), depth=depth))
            assert len(found) == lines, (seed, depth)
        # twelve columns are a shadow, and no line
        shadow = _strip(seed, SIDE).astype(float)
        shadow[:, 194:206] -= 23
        assert strips.long_lines(np.clip(shadow, 0, 255).astype(np.uint8)) == [], seed


def test_two_scratches_are_told_apart_from_9_columns_on():
    for beside, found in ((6, 1), (12, 2)):
        assert len(strips.long_lines(_scratched(0, (200, 0), (200 + beside, 0)))) == found, beside


def test_the_scratches_are_given_from_left_to_right():
    """Whichever is dark on the most rows: the distance between two of them depends on it."""
    most, least = _scratched(0, (300, 0)), _scratched(0, (100, 0), rows=slice(0, 100))
    image = np.minimum(most, least)
    for copy, columns in ((image, (100, 300)), (image[:, ::-1], (99, 299))):
        found = [column for column, _ in strips.long_lines(copy)]
        assert len(found) == 2 and np.allclose(found, columns, atol=1), found


def test_no_scratch_is_read_beside_what_shows_no_strip():
    image = _scratched(0, (100, 0), (290, 0))
    image[:, 296:] = 0
    ((column, _),) = strips.long_lines(image)
    assert abs(column - 100) < 1
    # the usual difference is that of the steel, however little of the image it fills
    image[:, 160:] = 0
    ((column, _),) = strips.long_lines(image)
    assert abs(column - 100) < 1
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for grey in (0, 90):
            assert strips.long_lines(np.full((128, SIDE), grey, np.uint8)) == []


def test_two_scratches_as_far_apart_and_as_slanted_are_known():
    known = ((0, -5), (140, -2), (524, 5.5))
    for lines, two in (
            ([(20, -5), (160, -2)], True), ([(20, -5)], False), ([], False),
            ([(20, -5), (163, -2)], True), ([(20, -5), (157, -2)], True),
            ([(20, -5), (163.1, -2)], False), ([(20, -5), (156.9, -2)], False),
            ([(20, -7), (160, 0)], True), ([(20, -7.1), (160, -2)], False),
            ([(20, -5), (160, 0.1)], False), ([(20, -2.9), (160, -2)], False),
            ([(20, -5), (90, 3), (160, -2)], True), ([(9, -2), (393, 5)], True),
            ([(0, -5), (524, 5)], True), ([(20, 5), (160, 2)], False),
            ([(20, 2), (160, 5)], False)):
        assert strips.show_two(lines, known) is two, lines
    assert not strips.show_two([(20, -5), (160, -2)], ())


def test_the_shift_of_the_mark_stands_where_the_grain_says_nothing():
    """And no pair is left out by it if the grain is not asked for."""
    flat = np.full((2, 128, SIDE), 120, np.uint8)
    marks = [Mark(0, 1, 7, -30, 200.0)]
    assert strips.same_pixels(flat, marks) == []
    assert strips.same_pixels(flat, marks, same=-1.0) == [Link(0, 1, 7, -30, 0.0, 0.0)]


def test_two_files_of_a_whole_photograph_each_are_not_some_rows_apart():
    """They hold all its rows: the window moved along the columns alone. A file that holds a part of
    them may be anywhere."""
    links = [Link(a, b, rows, 100, 0.9, 1.0) for a, b, rows in ((0, 1, 0), (0, 1, 2), (0, 2, 2),
                                                                (2, 3, -200), (1, 0, -2))]
    assert strips.of_one_photograph(links, [True, True, False, False]) == [
        links[0], links[2], links[3]]
    assert strips.of_one_photograph(links, [False] * 4) == links


def test_an_image_at_two_places_of_one_piece_is_an_error():
    def moved(a, b, rows, columns):
        return Link(a, b, rows, columns, 1.0, 0.0)

    links = [moved(1, 0, 8, -200), moved(1, 2, 0, 200), moved(2, 3, 0, 0), moved(4, 5, 1, 1)]
    assert strips.places(links, [0, 1, 2, 3]) == {0: (8, 0), 1: (0, 200), 2: (0, 400), 3: (0, 400)}
    for rows, columns in ((0, 401), (1, 400)):
        with pytest.raises(ValueError, match="two places"):
            strips.places([*links, moved(0, 3, rows - 8, columns)], [0, 1, 2, 3])
    assert strips.places([*links, moved(0, 3, -8, 400)], [0, 1, 2, 3])[3] == (0, 400)


# -- the boxes ----------------------------------------------------------------------------------

BAND, WHOLE = (136, 264), (0, SIDE)


def _label(path, *boxes):
    """A label file from boxes in pixels, (class number, x0, y0, x1, y1)."""
    path.write_text("".join(
        f"{n} {(x0 + x1) / 2 / SIDE} {(y0 + y1) / 2 / SIDE} {(x1 - x0) / SIDE} {(y1 - y0) / SIDE}\n"
        for n, x0, y0, x1, y1 in boxes) + "\n", "utf-8")
    return path


def test_a_label_file_gives_boxes_in_pixels_with_the_authors_names(tmp_path):
    boxes = strips.read_boxes(_label(tmp_path / "a.txt", (0, 10, 20, 50, 100), (5, 0, 0, 400, 8)))
    assert [b.name for b in boxes] == ["inclusions", "linear"]
    assert boxes[0][1:] == pytest.approx((10, 20, 50, 100))
    for x0, x1 in ((10, 10), (20, 10), (float("nan"), 10), (0, float("inf"))):
        with pytest.raises(ValueError, match="b.txt: .* is no box"):
            strips.read_boxes(_label(tmp_path / "b.txt", (0, x0, 20, x1, 100)))
    for line in ("-1 .5 .5 .1 .1", "7 .5 .5 .1 .1", "0 .5 .5 .1", "0 .5 .5 .1 .1 .9",
                 "x .5 .5 1 1"):
        (tmp_path / "c.txt").write_text("6 .5 .5 .1 .1\n" + line, "utf-8")
        with pytest.raises(ValueError, match="c.txt: '" + line + "' is not a class number"):
            strips.read_boxes(tmp_path / "c.txt")


def test_a_defect_drawn_on_the_real_rows_and_on_their_copies_counts_once():
    band = Box("pits", 30, 150, 60, 170)
    above, below = band._replace(y0=102, y1=122), band._replace(y0=358, y1=378)
    assert strips.on_real_rows([above, band, below], BAND) == [band._replace(y0=14, y1=34)]
    # the largest one is kept
    larger = band._replace(x1=62)
    assert strips.on_real_rows([band, larger], BAND) == [larger._replace(y0=14, y1=34)]
    # a file that is not mirrored has three defects there, and none is moved
    assert sorted(strips.on_real_rows([above, band, below], WHOLE)) == [above, band, below]


def test_a_box_across_the_edge_is_cut_and_the_two_that_it_gives_count_once():
    """A defect at the first real rows: drawn once with its reflection, once without."""
    across, inside = Box("dents", 100, 118, 160, 154), Box("dents", 101, 136, 160, 155)
    ((name, x0, y0, x1, y1),) = strips.on_real_rows([across, inside], BAND)
    assert (name, y0) == ("dents", 0) and (x0, x1, y1) in ((100, 160, 18), (101, 160, 19))
    ((_, _, y0, _, y1),) = strips.on_real_rows([Box("dents", 100, 250, 160, 278)], BAND)
    assert (y0, y1) == (114, 128)
    # two names at one place are two boxes, and less than three real rows is no box
    assert len(strips.on_real_rows([across, inside._replace(name="linear")], BAND)) == 2
    assert strips.on_real_rows([Box("dents", 100, 100, 160, 138.9)], BAND) == []
    assert len(strips.on_real_rows([Box("dents", 100, 100, 160, 139)], BAND)) == 1


MOVED, SAME = Link(0, 1, 0, 200, 1.0, 0.0), Link(0, 1, 0, 0, 1.0, 0.0)


def test_the_boxes_on_the_shared_pixels_are_counted_from_the_first_of_them():
    inside, across, other = (Box("linear", 210, 0, 230, 90), Box("linear", 150, 0, 260, 20),
                             Box("linear", 20, 0, 203, 40))
    boxes = [[other, inside, across], [across, inside]]
    a, b = strips.on_shared_pixels(MOVED, boxes, [128] * 2)
    assert a == [(1, inside._replace(x0=10, x1=30), True), (2, across._replace(x0=0, x1=60), False)]
    assert b == [(0, across._replace(x0=150, x1=200), False)]
    # seen from the other file, the same
    back = Link(1, 0, 0, -200, 1.0, 0.0)
    assert strips.on_shared_pixels(back, boxes, [128] * 2) == (b, a)
    # the same image twice shares all its columns
    a, b = strips.on_shared_pixels(SAME, [[inside], [across]], [128] * 2)
    assert (a, b) == ([(0, inside, True)], [(0, across, True)])
    ((_, _, whole),), _ = strips.on_shared_pixels(MOVED, [[Box("pits", 200, 5, 400, 9)], []],
                                                  [128] * 2)
    assert whole


def test_the_shared_rows_are_cut_too():
    """The second window is 100 rows below the first one and 50 columns before it."""
    link = Link(0, 1, 100, -50, 1.0, 0.0)
    low, high = Box("pits", 10, 90, 30, 140), Box("pits", 10, 50, 30, 103)
    late = Box("pits", 40, 280, 70, 330)
    a, b = strips.on_shared_pixels(link, [[low, high], [late]], [400] * 2)
    assert a == [(0, Box("pits", 10, 0, 30, 40), False)]        # three rows are left of the other
    assert b == [(0, Box("pits", 0, 280, 20, 300), False)]
    a, _ = strips.on_shared_pixels(link, [[low._replace(y0=100)], [late]], [400] * 2)
    assert a == [(0, Box("pits", 10, 0, 30, 40), True)]


def test_each_file_has_its_own_number_of_real_rows():
    """A window of 244 real rows and one of 128 of the same photograph, 20 rows further down."""
    link, deep = Link(0, 1, 20, 0, 1.0, 0.0), Box("pits", 10, 100, 30, 200)
    a, b = strips.on_shared_pixels(link, [[deep], [deep._replace(y0=80, y1=128)]], [244, 128])
    assert a == [(0, Box("pits", 10, 80, 30, 128), False)] and b == [
        (0, Box("pits", 10, 80, 30, 128), True)]
    back = Link(1, 0, -20, 0, 1.0, 0.0)
    assert strips.on_shared_pixels(back, [[deep], [deep._replace(y0=80, y1=128)]],
                                   [244, 128]) == (b, a)
    assert strips.count_defects([link], [[deep], [deep._replace(y0=80, y1=128)]], [244, 128]) == 1


def test_a_defect_that_several_files_show_counts_once():
    """Three windows of one strip. A pit on the columns that the first two share, drawn 2 pixels
    apart; another in the second and the third; the first one again, under another name; and a
    third pit that one file alone shows."""
    links, heights = [MOVED, Link(1, 2, 0, 200, 1.0, 0.0)], [128] * 3
    boxes = [[Box("pits", 250, 10, 270, 30)],
             [Box("pits", 52, 10, 72, 30), Box("pits", 300, 60, 330, 90)],
             [Box("pits", 100, 60, 130, 90), Box("pits", 300, 0, 310, 9)]]
    assert strips.count_defects([], boxes, heights) == 5
    assert strips.count_defects(links, boxes, heights) == 3
    renamed = [[boxes[0][0]._replace(name="dents")], *boxes[1:]]
    assert strips.count_defects(links, renamed, heights) == 4
    # a line along the strip that all three show is one defect
    line = Box("linear", 0, 50, 400, 60)
    assert strips.count_defects(links, [[line]] * 3, heights) == 1
    assert strips.count_defects([SAME], [[line], [line, boxes[0][0]]], [128] * 2) == 2
    assert strips.count_defects(links, [[], [], []], heights) == 0
    # a box is matched with those of its name: another one, closer to it, does not take it away
    one, two = Box("linear", 100, 10, 200, 30), Box("inclusions", 100, 10, 200, 31)
    assert strips.count_defects([SAME], [[one], [two, one._replace(y1=34)]], [128] * 2) == 2
    # the rows of each pair of files are its own
    low = Box("pits", 250, 300, 270, 330)
    two = [[], [], [low], [low._replace(x0=50, x1=70)]]
    assert strips.count_defects([Link(2, 3, 0, 200, 1.0, 0.0)], two, [128, 128, 400, 400]) == 1


def test_two_annotations_of_one_place_are_matched_one_to_one_the_best_first():
    a = [Box("pits", 0, 0, 10, 10), Box("pits", 100, 0, 110, 10)]
    b = [Box("dents", 101, 0, 111, 10), Box("pits", 1, 0, 11, 10), Box("pits", 0, 0, 10, 10)]
    assert strips.overlap(a[0], b[1]) == pytest.approx(9 / 11)
    assert strips.overlap(a[0], a[1]) == 0
    assert strips.matched(a, b) == [(0, 2), (1, 0)]            # whatever the names
    assert strips.matched(a, b, level=0.9) == [(0, 2)]
    assert strips.matched([], b) == []


# -- the files of a set -------------------------------------------------------------------------

def _set_of(monkeypatch, of, images):
    import dataclasses
    few = dataclasses.replace(of, images=images)
    monkeypatch.setattr(strips, "CR7_DET" if of is CR7_DET else "X_SDD", few)
    return few


def test_the_files_come_by_name_and_by_number(tmp_path, monkeypatch):
    few = _set_of(monkeypatch, CR7_DET, 4)
    (tmp_path / "image").mkdir()
    for stem in ("pits10", "pits9", "oil spots2", "dents1"):
        Image.fromarray(_strip(0, 8, 8)).save(tmp_path / "image" / f"{stem}.jpg")
    files = strips.list_images(few, tmp_path)
    assert [(f.file, f.name) for f in files] == [
        ("image/dents1.jpg", "dents"), ("image/oil spots2.jpg", "oil spots"),
        ("image/pits9.jpg", "pits"), ("image/pits10.jpg", "pits")]
    (tmp_path / "image" / "dents1.jpg").rename(tmp_path / "image" / "rust1.jpg")
    with pytest.raises(ValueError, match="'rust' is not a name of CR7-DET"):
        strips.list_images(few, tmp_path)
    (tmp_path / "image" / "rust1.jpg").unlink()
    with pytest.raises(ValueError, match="3 images of CR7-DET .* not the 4 published"):
        strips.list_images(few, tmp_path)


def test_a_file_s_number_ends_its_name():
    assert [strips.number(Path(p)) for p in ("a1/pits10.jpg", "2/3.png", "roll 4, 52.jpg")] == [
        10, 3, 52]
    with pytest.raises(ValueError, match="pits.jpg bears no number"):
        strips.number(Path("1/pits.jpg"))


def test_x_sdd_s_names_are_its_folders(tmp_path, monkeypatch):
    few = _set_of(monkeypatch, X_SDD, 2)
    for name, file in (("red iron", "20.jpg"), ("finishing roll printing", "3.png")):
        (tmp_path / name).mkdir()
        Image.fromarray(_strip(0, 8, 8)).save(tmp_path / name / file)
    assert [(f.file, f.name) for f in strips.list_images(few, tmp_path)] == [
        ("finishing roll printing/3.png", "finishing roll printing"),
        ("red iron/20.jpg", "red iron")]


def test_a_set_that_is_not_there_says_where_to_find_it(tmp_path, monkeypatch):
    monkeypatch.delenv(CR7_DET.env, raising=False)
    with pytest.raises(FileNotFoundError, match="zenodo.14263276.*STEELDEFECT_CR7_DET"):
        strips.list_images(CR7_DET)
    monkeypatch.setenv(CR7_DET.env, str(tmp_path / "nowhere"))
    with pytest.raises(FileNotFoundError, match="nowhere"):
        strips.list_images(CR7_DET)
    monkeypatch.setenv(CR7_DET.env, str(tmp_path))
    assert strips.folder_of(CR7_DET) == tmp_path
    (tmp_path / "given").mkdir()
    assert strips.folder_of(CR7_DET, tmp_path / "given") == tmp_path / "given"


def test_a_colour_image_is_read_as_grey_and_keeps_its_levels(tmp_path):
    grey = _strip(0, 16, 16)
    Image.fromarray(np.repeat(grey[..., None], 3, axis=2)).save(tmp_path / "a.png")
    assert np.array_equal(strips.read_grey(tmp_path / "a.png"), grey)
