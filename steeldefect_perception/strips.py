"""Two public sets of strip images, read to the pixel before a model sees them.

:data:`X_SDD` (hot-rolled strip) and :data:`CR7_DET` (cold-rolled strip) are photographs of
real steel, with the names that their authors gave to the defects. This module says what their
files hold; ``docs/strip-sets.md`` gives the counts, and ``experiments/strips/run_strip_audit.py``
makes them. There is no model here and no score.

Five facts about CR7-DET change how it may be counted and split:

- in most of its files, 128 rows of 400 are real and the others are their mirror copy
  (:func:`real_rows`);
- its files are windows cut from larger photographs, and the windows overlap. Files that show the
  same pixels (:func:`same_pixels`), directly or through others, are one *piece* of strip
  (:func:`joined`), sometimes filed under two names;
- some of its photographs show a place that another one shows, or the print of one tool;
- four long scratches come back on many of them, at the same distances (:func:`long_lines`);
- its boxes were drawn window by window, on the mirror copies too: a defect is counted up to three
  times in a file and again in each window that shows it (:func:`on_real_rows`,
  :func:`count_defects`).

X-SDD's files repeat themselves too: copies, windows of one photograph, photographs that overlap,
and the print of one roll that comes back along the strip.

One search reads all of it (:func:`same_marks`): every pair of files, at every shift of the rows and
of the columns, or at every second one when the two files bear different names. It works on the
*grain* of the steel (:func:`grain`), which two windows of one photograph share and two photographs
of different places do not, and it links two files when they agree at one shift much better than at
any other. Files that it links, directly or through others, are a *group*: they must stay on one
side of a split. A long line agrees with itself all along, and says nothing of a place: the four
scratches are read by themselves.

The images are not in this repository. Each set's folder is named by an environment variable.
"""
from __future__ import annotations

import os
import re
from concurrent.futures import Executor, ThreadPoolExecutor
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Callable, Dict, Iterator, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from steeldefect_simulator.neardup import groups


@dataclass(frozen=True)
class StripSet:
    """A published set: where it comes from, and its names in its authors' words."""
    key: str
    title: str
    product: str
    source: str
    licence: str
    archive_sha256: str
    env: str
    layout: str
    names: Tuple[str, ...]
    images: int
    #: The names whose files all show the print of one tool, or of a few rolls: one group each.
    one_print: Tuple[str, ...]
    #: Long scratches that many of its photographs show, two at least (:func:`show_two`): the column
    #: of each, counted from the first one, and its slant. Their files are one group too.
    scratches: Tuple[Tuple[float, float], ...] = ()
    #: The files that show two of them by eye alone: one is a bundle of strands there, and no line.
    scratched: Tuple[str, ...] = ()


X_SDD = StripSet(
    key="x_sdd", title="X-SDD", product="hot-rolled steel strip",
    source="https://github.com/Fighter20092392/X-SDD-A-New-benchmark, commit adf8808",
    licence="Apache-2.0",
    archive_sha256="7ddbb1168e406a03aace6e62558026b89da214dce15aa714af5fbc1a06fd7e07",
    env="STEELDEFECT_X_SDD", layout="the folder `datas`, which holds one folder for each name",
    names=("finishing roll printing", "iron sheet ash", "oxide scale of plate system",
           "oxide scale of temperature system", "red iron", "slag inclusion", "surface scratch"),
    images=1360, one_print=("finishing roll printing",))
#: The names are in the order of the class numbers that its boxes bear.
CR7_DET = StripSet(
    key="cr7_det", title="CR7-DET", product="cold-rolled steel strip",
    source="https://doi.org/10.5281/zenodo.14263276",
    licence="CC BY 4.0",
    archive_sha256="34500cc56ae4eadf7696b6197b504ed18c25349bc3c0564490ab63d95c3c3201",
    env="STEELDEFECT_CR7_DET", layout="the folder `lengzha`, which holds `image` and `label`",
    names=("inclusions", "dents", "oil spots", "pits", "punching", "linear", "macular"),
    images=4140, one_print=("dents",), scratches=((0, -5), (140, -2), (524, 5.5), (705, 9)),
    scratched=("linear366", "linear369"))

SIDE = 400                      #: CR7-DET's images are SIDE x SIDE
DARK = 30                       #: a pixel under this grey level shows no strip
#: Nor does a column whose median is under EMPTY: beyond the strip, some photographs are as light as
#: 38. The EDGE columns beside it are left out of the grain too.
EMPTY, EDGE = 40, 8
LEAST = 0.08                    #: share of the rows that an axis of a mirror has on each side
#: Two images show one mark when the evidence for their best shift leads by this or more that for
#: every other one (:func:`same_marks`): the first multiple of 50 from which no turned copy, in
#: either set, gives more than one pair where the images give twenty (``docs/strip-sets.md``). Two
#: slanted lines that are strong enough pass it too, by the area that a shift along them loses.
LEAD = 150.0
SLIVER = 250                    #: a mark covers this many blocks of 2 x 2 pixels at least
ASIDE = 8                       #: from more pixels away along a side, a shift is another one
STEP = 2                        #: pixels from a shift to the next one, for two files of two names
#: Two windows show the same pixels when their grains correlate at SAME or more and their grey
#: levels differ by less than NEAR on average: the coding of the files changes both a little.
SAME, NEAR = 0.5, 4.0
#: A line is a long one when it is dark on LONG of the rows of an image: darker than what is beside
#: it by DARKER times the usual difference. From the first row to the last, it moves by SLANT
#: columns at most.
DARKER, LONG, SLANT = 2, 0.6, 12
#: Two lines are two of the known scratches when they are as far apart, within APART columns, and
#: each as slanted, within SLANTED.
APART, SLANTED = 3, 2
SAME_BOX = 0.5                  #: intersection over union from which two boxes are one defect
#: What is left of a box counts from BOX_ROWS rows on where the real rows cut it, and from BOX_SIDE
#: pixels on, both ways, where the pixels that two files share do.
BOX_ROWS, BOX_SIDE = 3.0, 4.0
#: The points that the search transforms at once: as many images as they hold are made ready
#: together, and compared a few at a time.
BLOCK, BATCH = 2 ** 23, 2 ** 18


#: What makes a turned copy of an image.
Turn = Callable[[np.ndarray], np.ndarray]


class ImageFile(NamedTuple):
    """A file of a set: its path inside the set, with ``/``, and the name it is filed under."""
    file: str
    name: str
    path: Path


class Link(NamedTuple):
    """Two images that show the same pixels: row ``r`` and column ``c`` of ``b`` are row
    ``r + rows`` and column ``c + columns`` of ``a``. ``alike`` is the correlation of their grains
    there and ``gap`` the mean difference of their grey levels."""
    a: int
    b: int
    rows: int
    columns: int
    alike: float
    gap: float


class Mark(NamedTuple):
    """Two images that agree at one place: row ``r`` and column ``c`` of ``b`` are row ``r + rows``
    and column ``c + columns`` of ``a``, within a pixel or two. ``lead`` is how far the evidence for
    this shift is above that for any other (:func:`same_marks`)."""
    a: int
    b: int
    rows: int
    columns: int
    lead: float


class Box(NamedTuple):
    """A drawn defect, in pixels: columns ``x0`` to ``x1`` and rows ``y0`` to ``y1``."""
    name: str
    x0: float
    y0: float
    x1: float
    y1: float


class Shared(NamedTuple):
    """A box on the pixels that its file shares with another: its place in the file's list, what
    those pixels hold of it, and whether that is all of it."""
    at: int
    box: Box
    whole: bool


def folder_of(strip_set: StripSet, folder: Optional[os.PathLike] = None) -> Path:
    """The folder of a set: ``folder``, or the one that its environment variable names."""
    found = folder or os.environ.get(strip_set.env)
    if not found:
        raise FileNotFoundError(f"{strip_set.title} is not in this repository "
                                f"({strip_set.source}): set {strip_set.env} to {strip_set.layout}")
    if not Path(found).is_dir():
        raise FileNotFoundError(f"no folder at {found}: {strip_set.env} must be {strip_set.layout}")
    return Path(found)


def number(path: Path) -> int:
    """The number of a file, which ends its name."""
    digits = re.findall(r"\d+", path.stem)
    if not digits:
        raise ValueError(f"{path} bears no number")
    return int(digits[-1])


def list_images(strip_set: StripSet, folder: Optional[os.PathLike] = None) -> List[ImageFile]:
    """Every image of a set, sorted by name and then by the number of the file. A name that the
    set does not have, or a total that is not the published one, is an error."""
    root = folder_of(strip_set, folder)
    found: List[ImageFile] = []
    if strip_set is CR7_DET:
        paths = sorted((root / "image").glob("*.jpg"))
        named = [(re.sub(r"\d+$", "", p.stem).strip(), p) for p in paths]
    else:
        paths = sorted(p for p in root.glob("*/*") if p.suffix.lower() in (".jpg", ".png"))
        named = [(p.parent.name, p) for p in paths]
    for name, path in named:
        if name not in strip_set.names:
            raise ValueError(f"{path}: {name!r} is not a name of {strip_set.title}")
        found.append(ImageFile(path.relative_to(root).as_posix(), name, path))
    if len(found) != strip_set.images:
        raise ValueError(f"{len(found)} images of {strip_set.title} in {root}, "
                         f"not the {strip_set.images} published")
    return sorted(found, key=lambda f: (f.name, number(f.path), f.file))


def read_grey(path: os.PathLike) -> np.ndarray:
    """The image's grey levels, ``(rows, columns)`` of 0 to 255."""
    from PIL import Image

    with Image.open(path) as image:
        return np.asarray(image.convert("L"))


# -- the grain ----------------------------------------------------------------------------------

def grain(grey: np.ndarray) -> np.ndarray:
    """The fine marks of the steel: a blur of 1 pixel less a blur of 3, in units of their usual
    size, cut at -1 and 1 so that a line or an edge weighs no more than the rest, and 0 where there
    is no strip."""
    from scipy.ndimage import gaussian_filter

    x = grey.astype(np.float32)
    strip = (x >= DARK) & on_strip(grey)
    fine = gaussian_filter(x, 1.0) - gaussian_filter(x, 3.0)
    size = 1.4826 * np.median(np.abs(fine[strip])) if strip.any() else 0.0
    if size < 1e-3:                                       # a flat image has none
        return np.zeros_like(fine)
    return np.where(strip, np.clip(fine / size, -1, 1), 0).astype(np.float32)


def alike(a: np.ndarray, b: np.ndarray) -> float:
    """The correlation of two grains, 0 when one is flat."""
    size = float(np.sum(a * a)) * float(np.sum(b * b))
    return float(np.sum(a * b)) / size ** 0.5 if size > 0 else 0.0


def dark_columns(rows: np.ndarray) -> np.ndarray:
    """The columns that show no strip: its edge has been passed, or the photograph's. A dark defect
    as high as the image is taken for one too."""
    return np.median(rows, axis=0) < EMPTY


def beyond_strip(rows: np.ndarray) -> int:
    """How many columns show no strip at the sides of an image: the dark ones that follow each other
    from the first on, and from the last one back."""
    dark = dark_columns(rows)
    return len(dark) if dark.all() else int(dark.argmin() + dark[::-1].argmin())


def on_strip(rows: np.ndarray) -> np.ndarray:
    """The columns whose grain is read: none is dark (:func:`dark_columns`) or within
    :data:`EDGE` of one that is."""
    from scipy.ndimage import binary_dilation

    dark = dark_columns(rows)
    return ~binary_dilation(dark, iterations=EDGE) if dark.any() else ~dark


def without_lines(image: np.ndarray) -> np.ndarray:
    """The grain of an image less the mean of each column and then of each row, over the strip:
    lines along the strip or across it weigh nothing. One photograph shares them with any other,
    and a line along the strip is its own mirror copy about every row."""
    x, strip = grain(image), on_strip(image)
    if strip.any():
        y = x[:, strip] - x[:, strip].mean(axis=0)
        x[:, strip] = y - y.mean(axis=1, keepdims=True)
    return x


def mirrors(grey: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Every row that could be the axis of a mirror, and how far the image is its own copy about
    it: the correlation of the rows from it on with the rows before it, taken backwards, as far as
    the image goes, on the grain without its lines. An axis has :data:`LEAST` of the rows on each
    side at least. Under about 28 columns of strip this proves nothing: a mirror can be missed there
    and another one seen."""
    from scipy import fft

    x, height = without_lines(grey), len(grey)
    least = int(np.ceil(LEAST * height))
    axis = np.arange(least, height - least + 1)
    x = x[:, ::4]                                                 # one column in 4 is enough
    spectrum = fft.rfft(x, 2 * height, axis=0)
    sums = fft.irfft((spectrum ** 2).sum(axis=1), 2 * height)     # at i + j: row i times row j
    energy = np.concatenate([[0.0], np.cumsum((x ** 2).sum(axis=1), dtype=np.float64)])
    reach = np.minimum(axis, height - axis)
    return axis, sums[2 * axis - 1] / np.maximum(energy[axis + reach] - energy[axis - reach], 1.0)


def real_rows(grey: np.ndarray) -> Tuple[int, int]:
    """The rows that a camera took, the first one and one past the last. An image that was padded
    with its reflection is its own mirror copy about two rows, one on each side of the middle, and
    the real rows are between them; with no such row, every row is real."""
    axis, value = mirrors(grey)
    upper = axis <= len(grey) // 2
    first, end = (np.where(half, value, -1.0) for half in (upper, ~upper))
    return (int(axis[first.argmax()]) if first.max() >= SAME else 0,
            int(axis[end.argmax()]) if end.max() >= SAME else len(grey))


# -- the images that show one mark --------------------------------------------------------------

def shared(a: np.ndarray, b: np.ndarray, rows: int, columns: int
           ) -> Tuple[np.ndarray, np.ndarray]:
    """The part of each image that both show, when the first pixel of ``b`` is at row ``rows`` and
    column ``columns`` of ``a`` (negative: before the first of ``a``)."""
    top, left = max(rows, 0), max(columns, 0)
    bottom, right = min(a.shape[0], rows + b.shape[0]), min(a.shape[1], columns + b.shape[1])
    return (a[top:bottom, left:right],
            b[top - rows:bottom - rows, left - columns:right - columns])


def in_blocks(image: np.ndarray, step: int) -> np.ndarray:
    """The means of the blocks of 2 x 2 pixels that start every ``step`` pixels, along the rows and
    along the columns."""
    blocks = np.lib.stride_tricks.sliding_window_view(image, (2, 2))
    return blocks[::step, ::step].mean(axis=(2, 3))


def evidence(correlation: np.ndarray, area: np.ndarray) -> np.ndarray:
    """How sure it is that two images agree over an area: -area x log(1 - correlation²), 0 for a
    negative correlation. It is the statistic of a likelihood ratio test if the pixels are
    independent, and the difference of two of them compares two shifts. The pixels are not, so its
    scale comes from pairs that share nothing."""
    return -area * np.log1p(-np.square(np.clip(correlation, 0.0, 0.9995)))


class _Stack(NamedTuple):
    """The images of one size: their places in the caller's list, their grains without lines in
    blocks of 2 x 2 pixels, one every ``step`` pixels, and the columns of blocks that show strip.
    The grain of the others is 0."""
    at: List[int]
    grain: np.ndarray
    strip: np.ndarray
    step: int


def _stack(pool: Executor, images: Sequence[np.ndarray], at: List[int], step: int,
           turned: Optional[Turn] = None) -> _Stack:
    """The images at these places, which have one size, or a turned copy of each. The threads of
    ``pool`` take one image each, here and below."""
    def ready(i: int) -> Tuple[np.ndarray, np.ndarray]:
        image = turned(images[i]) if turned else images[i]
        there = on_strip(image)
        return (in_blocks(without_lines(image), step).astype(np.float32),
                (there[:-1] & there[1:])[::step])

    grains, strip = map(np.stack, zip(*pool.map(ready, at)))
    return _Stack(at, grains * strip[:, None], strip, step)


def _shifts(a: int, b: int, size: int) -> Tuple[np.ndarray, np.ndarray]:
    """Along one side of two images, ``a`` and ``b`` long, in the order of a transform of ``size``
    points (0, 1, 2... and then the negative ones): how far the first pixel of ``b`` is from the
    first of ``a``, and the length that both show."""
    shift = np.arange(size)
    shift = np.where(shift < a, shift, np.maximum(shift - size, -b))
    return shift, np.maximum(np.minimum(a, shift + b) - np.maximum(shift, 0), 0)


class _Side(NamedTuple):
    """Some images of a stack, ready to be compared with those of another one: the transforms of
    their grains, of the squares of the grain summed column by column over the rows that the other
    image covers at each shift, and of their columns of strip; the root of the sum of these squares
    where the other image shows strip from side to side; and whether each does so itself."""
    grain: np.ndarray
    squares: np.ndarray
    strip: np.ndarray
    root: np.ndarray
    full: np.ndarray


def _side(pool: Executor, of: _Stack, at: slice, size: Tuple[int, int], rows: np.ndarray,
          other: Tuple[int, int], turned: bool) -> _Side:
    """``rows``: how far the first row of the other image, as large as ``other``, is from the first
    of these ones, at each shift. ``turned`` for the second image of a pair: a product of its
    transforms with those of a first one then gives the sums at every shift."""
    from scipy import fft

    def ready(x: np.ndarray, strip: np.ndarray) -> List[np.ndarray]:
        total = np.pad(np.square(x, dtype=np.float64).cumsum(axis=0), ((1, 0), (0, 0)))
        first, end = (np.clip(rows + n, 0, len(x)) for n in (0, other[0]))
        waves = [fft.rfft2(x, size), fft.rfft(total[end] - total[first], size[1]),
                 fft.rfft(strip.astype(float), size[1]),
                 fft.rfft(np.ones(other[1]), size[1]).conj()]
        if turned:
            waves = [wave.conj() for wave in waves]
        root = np.sqrt(np.maximum(fft.irfft(waves[1] * waves[3], size[1]), 1.0))
        return [*(wave.astype(np.complex64) for wave in waves[:3]), root.astype(np.float32)]

    strip = of.strip[at]
    return _Side(*map(np.stack, zip(*pool.map(ready, of.grain[at], strip))), strip.all(axis=1))


def _make_plans(size: Tuple[int, int]) -> None:
    """One transform of each kind that :func:`_marks` makes at this size, before its threads start.
    SciPy 1.18 keeps its last plans in a store that its builds for Windows on x86-64 do not lock
    (scipy/scipy#26967, corrected in 2.0): two threads that add a plan at once can crash."""
    from scipy import fft

    fft.rfft2(np.zeros(size, np.float32))
    for shape in (size, size[1:]):              # a single line has a plan of its own
        fft.rfft(np.zeros(shape))


def _marks(pool: Executor, p: _Stack, q: _Stack, least: float) -> Iterator[Mark]:
    """The marks that an image of ``p`` and one of ``q`` share, from a lead of ``least`` on; a stack
    with itself gives each pair once, the first image before the second."""
    from scipy import fft

    itself, sides, step = p.at is q.at, (p.grain.shape[1:], q.grain.shape[1:]), p.step
    size = tuple(fft.next_fast_len(i + j, real=True) for i, j in zip(*sides))
    _make_plans(size)
    (rows, high), (columns, wide) = (_shifts(i, j, n) for i, j, n in zip(*sides, size))
    points = size[0] * size[1]
    block, batch = max(1, BLOCK // points), max(1, BATCH // points)
    share = step ** 2 / 4       # blocks that overlap count for the pixels that they add
    area = share * high[:, None] * wide
    # no lead is above the evidence: the correlation that gives an evidence of `least`, where the
    # area is no sliver and can give it
    need = np.sqrt(-np.expm1(-least / np.maximum(area, 1.0)))
    need = np.where((area >= SLIVER) & (need <= 0.9995), need, np.inf).astype(np.float32)

    def of_one(a: int) -> List[Mark]:
        found = []
        for k in range(a + 1 if itself and at_a == at_b else 0, len(two.full), batch):
            of = slice(k, k + batch)
            both = fft.irfft2(one.grain[a] * two.grain[of], size)
            if one.full[a] and two.full[of].all():
                n, root = area[None], one.root[a] * two.root[of]
                close = both >= need * root
            else:                                       # over the columns of strip of both alone
                n, a_there, b_there = (fft.irfft(u * v, size[1]) for u, v in (
                    (one.strip[a], two.strip[of]), (one.squares[a], two.strip[of, None]),
                    (one.strip[a], two.squares[of])))
                n = share * high[:, None].astype(np.float32) * np.rint(n)[:, None]
                root = np.maximum(a_there, 1.0, out=a_there)
                root *= np.maximum(b_there, 1.0, out=b_there)
                # -log(1 - x) is under x / (1 - x): a pair under the evidence by that is under it
                bound = np.square(both)
                bound *= n + least
                bound -= least * root
                close = (bound >= 0) & (both > 0) & (n >= SLIVER)
                root = np.sqrt(root) if close.any() else root
            for i in np.flatnonzero(close.any(axis=(1, 2))):
                there = n[min(int(i), len(n) - 1)]
                sure = np.where(there >= SLIVER, evidence(both[i] / root[i], there), 0.0)
                r, c = np.unravel_index(sure.argmax(), sure.shape)
                aside = ((step * np.abs(rows - rows[r]) > ASIDE)[:, None]
                         | (step * np.abs(columns - columns[c]) > ASIDE))
                lead = float(sure[r, c] - sure.max(where=aside, initial=0.0))
                if lead >= least:
                    found.append(Mark(p.at[at_a + a], q.at[at_b + k + int(i)],
                                      int(step * rows[r]), int(step * columns[c]), lead))
        return found

    for at_a in range(0, len(p.at), block):
        one = _side(pool, p, slice(at_a, at_a + block), size, rows, sides[1], turned=False)
        for at_b in range(at_a if itself else 0, len(q.at), block):
            two = _side(pool, q, slice(at_b, at_b + block), size, -rows, sides[0], turned=True)
            for found in pool.map(of_one, range(len(one.full))):
                yield from found


def same_marks(images: Sequence[np.ndarray], least: float, names: Optional[Sequence[str]] = None,
               turned: Optional[Turn] = None, across: bool = False) -> List[Mark]:
    """Every pair of images that show one mark: the same place of the strip, or the print of one
    roll or tool at two places. Their light may differ, and the shift may leave little in common,
    so the correlation alone does not decide: over a small area it is high by chance. Each shift is
    weighed by :func:`evidence`, over blocks of 2 x 2 pixels that show strip in both images
    (:data:`SLIVER` of them at least).

    Two images of one name are compared at every shift, along the rows and along the columns. Two of
    different ``names`` are at every second one, which is several times faster and sees less of a
    mark whose shift is odd. Without names, every image is of one. With ``across``, the pairs of one
    name are left out.

    Nor does the evidence alone. Two slanted lines agree all along each other: that is strong
    evidence for a line in both images, and for no place. So a pair is kept from a *lead* of
    ``least``: the evidence for its best shift, less the best one more than :data:`ASIDE` pixels
    away.

    With ``turned``, one image of each pair is replaced by the copy that it makes: upside down, left
    to right or both. Two photographs of different places share no mark that way, and say what
    chance gives. A line keeps its slant in the last of these copies alone, and the two others lay
    it on one that slants the other way."""
    of: Dict[str, Dict[Tuple[int, ...], List[int]]] = {}
    for i, image in enumerate(images):
        of.setdefault(names[i] if names else "", {}).setdefault(image.shape, []).append(i)
    marks: List[Mark] = []
    before: List[_Stack] = []
    with ThreadPoolExecutor(os.cpu_count() or 1) as pool:
        def stacks(at_each_size: Dict, step: int, turned: Optional[Turn] = None) -> List[_Stack]:
            return [_stack(pool, images, at, step, turned) for at in at_each_size.values()]

        for sizes in of.values():
            if not across:
                mine = stacks(sizes, 1)
                copies = stacks(sizes, 1, turned) if turned else mine
                for i, p in enumerate(mine):
                    for q in copies[i:]:
                        marks += _marks(pool, p, q, least)
            if len(of) > 1:                             # with the images of the names before
                copies = stacks(sizes, STEP, turned)
                for p in before:
                    for q in copies:
                        marks += _marks(pool, p, q, least)
                before += stacks(sizes, STEP) if turned else copies
    return sorted(k if k.a < k.b else Mark(k.b, k.a, -k.rows, -k.columns, k.lead) for k in marks)


def same_pixels(images: Sequence[np.ndarray], marks: Sequence[Mark], near: float = NEAR,
                same: float = SAME) -> List[Link]:
    """The pairs, of those that show one mark, that show the same pixels there. The shift is made
    exact: a pixel around that of the mark, where the grains of the parts that both show are most
    alike; if their grain says nothing, that of the mark stands. How much they are alike, and their
    grey levels, are then compared with ``same`` and ``near``.
    With no bound to the difference of the grey levels, the pairs that show one place under two
    lights are kept too.

    The grain is that of the parts, and not of the images: at the edge of an image its blur has
    nothing to read further on, where the other image does."""
    links = []
    for mark in marks:
        pair = images[mark.a], images[mark.b]
        value, _, rows, columns = max(
            (alike(*map(grain, shared(*pair, r, c))), (r, c) == (mark.rows, mark.columns), r, c)
            for r in range(mark.rows - 1, mark.rows + 2)
            for c in range(mark.columns - 1, mark.columns + 2))
        if value >= same:
            parts = shared(*pair, rows, columns)
            strip = np.logical_and(*((part >= DARK) & on_strip(part) for part in parts))
            a, b = (part.astype(np.float32) for part in parts)
            gap = float(np.abs(a - b)[strip].mean())
            if gap < near:
                links.append(Link(mark.a, mark.b, rows, columns, value, gap))
    return links


def of_one_photograph(links: Sequence[Link], band: Sequence[bool]) -> List[Link]:
    """The pairs of files that show the same pixels of one photograph. ``band``: for each file,
    whether it holds every row of its photograph. The window that cut such files moved along the
    columns alone: two of them that are some rows apart are two photographs of one place, however
    alike."""
    return [k for k in links if k.rows == 0 or not (band[k.a] and band[k.b])]


def joined(n: int, links: Sequence) -> np.ndarray:
    """The piece or the group of each of ``n`` images: the smallest index among the images that are
    linked to it (by a :class:`Link` or a :class:`Mark`), directly or through others."""
    return groups(n, [(k.a, k.b) for k in links])


def group_of(files: Sequence[ImageFile], marks: Sequence[Mark], one_print: Sequence[str],
             together: Sequence[int] = ()) -> np.ndarray:
    """The group of each file, the smallest index in it: the files that must stay on one side of a
    split. Those that show one mark, directly or through others, are together, and so are all the
    files of a name of ``one_print``, and those whose indexes are in ``together``."""
    first: Dict[str, int] = {}
    pairs = [(k.a, k.b) for k in marks]
    pairs += [(first.setdefault(f.name, i), i) for i, f in enumerate(files) if f.name in one_print]
    pairs += [(together[0], i) for i in together]
    return groups(len(files), pairs)


def places(links: Sequence[Link], members: Sequence[int]) -> Dict[int, Tuple[int, int]]:
    """The first row and the first column of each image of one piece in what they show together."""
    inside = {int(m) for m in members}
    beside: Dict[int, List[Tuple[int, int, int]]] = {m: [] for m in inside}
    for k in links:
        if k.a in inside and k.b in inside:
            beside[k.a].append((k.b, k.rows, k.columns))
            beside[k.b].append((k.a, -k.rows, -k.columns))
    start = min(inside)
    place, waiting = {start: (0, 0)}, [start]
    while waiting:
        at = waiting.pop()
        for other, rows, columns in beside[at]:
            there = (place[at][0] + rows, place[at][1] + columns)
            if other not in place:
                place[other] = there
                waiting.append(other)
            elif place[other] != there:
                raise ValueError(f"image {other} would be at two places of one piece")
    top, left = (min(p[i] for p in place.values()) for i in (0, 1))
    return {m: (r - top, c - left) for m, (r, c) in sorted(place.items())}


# -- the long scratches -------------------------------------------------------------------------

def long_lines(image: np.ndarray) -> List[Tuple[float, float]]:
    """The dark lines that run along the strip over an image, from left to right: the column of each
    at the middle row, and its slant, the columns by which it moves from the first row to the last.
    A pixel is dark when a blur of 1 pixel along its row is under a blur of 6, by :data:`DARKER`
    times the usual difference. The line that is dark on the most rows comes first, and none is
    looked for within :data:`ASIDE` columns of it. Lines beside it that are dark nearly as often are
    the same one: their mean is taken."""
    from scipy.ndimage import gaussian_filter1d

    x, strip, (rows, columns) = image.astype(np.float32), on_strip(image), image.shape
    if not strip.any():
        return []
    fine = gaussian_filter1d(x, 1.0, axis=1) - gaussian_filter1d(x, 6.0, axis=1)
    dark = (fine < -DARKER * 1.4826 * np.median(np.abs(fine[:, strip]))) & strip
    slants, row = np.arange(-SLANT, SLANT + 1), np.arange(rows)[:, None]
    dark = np.pad(dark, ((0, 0), (SLANT, SLANT)))
    moved = np.rint(np.multiply.outer(slants, row / (rows - 1) - 0.5)).astype(int)
    share = np.stack([dark[row, SLANT + by + np.arange(columns)].mean(axis=0) for by in moved])
    lines = []
    while share.max() >= LONG:
        best, at = share.max(), int(share.max(axis=0).argmax())
        first = max(at - 3, 0)
        slant, column = np.nonzero(share[:, first:at + 4] >= best - 0.02)
        lines.append((float(first + column.mean()), float(slants[slant].mean())))
        share[:, max(at - ASIDE, 0):at + ASIDE + 1] = 0
    return sorted(lines)


def show_two(lines: Sequence[Tuple[float, float]], known: Sequence[Tuple[float, float]]) -> bool:
    """Whether two of the long ``lines`` of an image, or of a piece, from left to right, are two of
    the ``known`` ones, by the distance between them and by their slants. One alone could be any
    line."""
    return any(abs((d - c) - (y - x)) <= APART and max(abs(s - k), abs(t - m)) <= SLANTED
               for (c, s), (d, t) in combinations(lines, 2)
               for (x, k), (y, m) in combinations(known, 2))


# -- the boxes ----------------------------------------------------------------------------------

def read_boxes(path: os.PathLike) -> List[Box]:
    """The boxes of a CR7-DET label file: a class number, then the centre, the width and the
    height, as shares of the image's side."""
    out = []
    for line in filter(str.strip, Path(path).read_text(encoding="utf-8").splitlines()):
        fields = line.split()
        if len(fields) != 5 or fields[0] not in map(str, range(len(CR7_DET.names))):
            raise ValueError(f"{path}: {line!r} is not a class number and four shares")
        x, y, w, h = (float(v) * SIDE for v in fields[1:])
        if not (np.isfinite([x, y, w, h]).all() and w > 0 and h > 0):
            raise ValueError(f"{path}: {line!r} is no box")
        out.append(Box(CR7_DET.names[int(fields[0])], x - w / 2, y - h / 2, x + w / 2, y + h / 2))
    return out


def overlap(a: Box, b: Box) -> float:
    """The intersection of two boxes over their union, whatever their names."""
    w = min(a.x1, b.x1) - max(a.x0, b.x0)
    h = min(a.y1, b.y1) - max(a.y0, b.y0)
    if w <= 0 or h <= 0:
        return 0.0
    both = w * h
    return both / ((a.x1 - a.x0) * (a.y1 - a.y0) + (b.x1 - b.x0) * (b.y1 - b.y0) - both)


def _once(boxes: Sequence[Box]) -> List[Box]:
    """The boxes, largest first, without those that repeat a larger one of the same name."""
    kept: List[Box] = []
    for box in sorted(boxes, key=lambda b: (-(b.x1 - b.x0) * (b.y1 - b.y0), b)):
        if not any(box.name == k.name and overlap(box, k) >= SAME_BOX for k in kept):
            kept.append(box)
    return kept


def on_real_rows(boxes: Sequence[Box], rows: Tuple[int, int]) -> List[Box]:
    """The boxes of a file on its real rows (:func:`real_rows`), each defect once. A box is cut at
    the first and at the last of them (:data:`BOX_ROWS`) and its rows are counted from the first;
    one that repeats a larger one, drawn on a copy that crosses the edge, is dropped."""
    first, end = rows
    cut = [b._replace(y0=max(b.y0, first) - first, y1=min(b.y1, end) - first) for b in boxes]
    return _once([b for b in cut if b.y1 - b.y0 >= BOX_ROWS])


def on_shared_pixels(link: Link, boxes: Sequence[Sequence[Box]], heights: Sequence[int]
                     ) -> Tuple[List[Shared], List[Shared]]:
    """What the two files of a link say of the pixels that both show (:data:`BOX_SIDE`): the boxes
    of each, their rows and columns counted from the first shared one. ``boxes``: file by file,
    those of :func:`on_real_rows`; ``heights``: the number of real rows of each file."""
    def cut(file: int, other: int, rows: int, columns: int) -> List[Shared]:
        top, left = max(rows, 0), max(columns, 0)
        bottom, right = min(heights[file], rows + heights[other]), SIDE + min(columns, 0)
        out = []
        for at, b in enumerate(boxes[file]):
            x0, y0, x1, y1 = (max(b.x0, left), max(b.y0, top), min(b.x1, right),
                              min(b.y1, bottom))
            if min(x1 - x0, y1 - y0) >= BOX_SIDE:
                whole = (x0, y0, x1, y1) == (b.x0, b.y0, b.x1, b.y1)
                out.append(Shared(at, Box(b.name, x0 - left, y0 - top, x1 - left, y1 - top), whole))
        return out

    return (cut(link.a, link.b, link.rows, link.columns),
            cut(link.b, link.a, -link.rows, -link.columns))


def matched(a: Sequence[Box], b: Sequence[Box], level: float = SAME_BOX) -> List[Tuple[int, int]]:
    """The boxes of ``a`` and ``b`` that show one defect, one to one, the best overlap first and
    whatever their names."""
    ranked = sorted(((overlap(p, q), i, j) for i, p in enumerate(a) for j, q in enumerate(b)),
                    key=lambda t: (-t[0], t[1], t[2]))
    pairs: List[Tuple[int, int]] = []
    for value, i, j in ranked:
        if value < level:
            break
        if all(i != p and j != q for p, q in pairs):
            pairs.append((i, j))
    return pairs


def count_defects(links: Sequence[Link], boxes: Sequence[Sequence[Box]], heights: Sequence[int],
                  level: float = SAME_BOX) -> int:
    """The drawn defects of a set, one that several files show being counted once: two boxes of
    linked files are one defect when they bear one name and match on the shared pixels, with an
    intersection over union of ``level``. ``heights``: the number of real rows of each file."""
    first = np.cumsum([0, *(len(of) for of in boxes)])
    same = []
    for link in links:
        a, b = on_shared_pixels(link, boxes, heights)
        for name in {s.box.name for s in a}:
            mine, theirs = ([s for s in side if s.box.name == name] for side in (a, b))
            same += [(first[link.a] + mine[i].at, first[link.b] + theirs[j].at)
                     for i, j in matched([s.box for s in mine], [s.box for s in theirs], level)]
    return len(np.unique(groups(int(first[-1]), same)))
