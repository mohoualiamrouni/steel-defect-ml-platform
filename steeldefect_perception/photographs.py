"""The photographs that NEU-DET's images were cut from, and the places of steel that they show.

NEU-DET is 1,800 images, 300 for each of six names of defects. They are crops of larger
photographs, and the set does not say which: many share pixels, some once they are turned, and some
show one place under another light. This module finds out, from the pixels alone.
``docs/neu-photographs.md`` gives the counts, and ``experiments/neu/run_neu_photographs.py`` makes
them. There is no model here and no score.

The search is that of the strip sets (:mod:`steeldefect_perception.strips`): it tries every pair of
crops, the second one as it is or turned, at every shift, or at every second one if the two bear
different names (:func:`agreeing`). It keeps the pairs whose evidence for the best shift leads by
:data:`LEAD` (:func:`leading`). Chance does not give that much: no crop has it with the mirrored
copy of another one. The grain, the finest texture of the steel, then tells two kinds apart:

- the grains correlate at :data:`steeldefect_perception.strips.SAME` or more: both crops show one
  steel, and they are linked. The crops that are linked, directly or through others, show one
  *place*. Those that show it under one light too (:func:`light_between`) come from one
  *photograph*, and the links say where each of them was cut (:func:`laid_out`);
- they do not: the crops have marks in common, on a grain that is not the same. That is no proof of
  one steel: the print of a roll comes back along a strip.

Both kinds make the *groups* of crops that must stay on one side of a split.
"""
from __future__ import annotations

from typing import List, NamedTuple, Sequence, Tuple

import numpy as np

from steeldefect_perception import strips
from steeldefect_simulator.neardup import SIDE, SYMMETRIES

#: The first multiple of 50 that no pair with a mirrored copy reaches.
LEAD = 200.0
#: What the search tries: a crop as it is and after one, two or three quarter turns, as
#: ``numpy.rot90`` makes them; and its mirrored copies, which say what chance gives.
TURNED = ("identity", "rot90", "rot180", "rot270")
MIRRORED = ("flip_rows", "flip_columns", "transpose", "antitranspose")
#: Two crops of one photograph differ by the coding of their files, and a blur of BLUR pixels leaves
#: a fifth of a grey level of that at most. Under two lights it leaves more than a whole one. LIGHT
#: is between the two.
BLUR, LIGHT = 15, 0.5
#: Grey levels added to a crop: the search takes a dark pixel for the end of the strip, and every
#: pixel here is steel.
LIFT = 100


class Link(NamedTuple):
    """Two crops that agree at one shift: once crop ``b`` has made ``turns`` quarter turns, its row
    ``r`` and column ``c`` are row ``r + rows`` and column ``c + columns`` of crop ``a``. ``alike``
    is the correlation of their grains there, ``light`` how far their light differs
    (:func:`light_between`) and ``lead`` that of the search."""
    a: int
    b: int
    turns: int
    rows: int
    columns: int
    alike: float
    light: float
    lead: float

    @property
    def one_steel(self) -> bool:
        """Whether both show the same steel, and not only marks that they have in common."""
        return self.alike >= strips.SAME

    @property
    def one_photograph(self) -> bool:
        """Whether both show the same pixels, and not one place under two lights."""
        return self.one_steel and self.light < LIGHT


class Pose(NamedTuple):
    """Where a crop is in its photograph: once it has made ``turns`` quarter turns, its first pixel
    is at row ``row`` and column ``column``."""
    turns: int
    row: int
    column: int


def lifted(grey: np.ndarray) -> np.ndarray:
    """A crop as the search wants it (:data:`LIFT`)."""
    if grey.shape != (SIDE, SIDE):
        raise ValueError(f"a crop of {grey.shape[1]} x {grey.shape[0]} pixels, not {SIDE} x {SIDE}")
    return grey.astype(np.int16) + LIFT


def agreeing(crops: Sequence[np.ndarray], names: Sequence[str], symmetry: str, least: float
             ) -> List[strips.Mark]:
    """The pairs of crops that agree at one shift much better than at any other, from a lead of
    ``least`` on. The second crop of each pair, the later one, is under one of the symmetries of the
    square: tried with a turn and with the opposite one, a pair has been tried in both orders. The
    crops of one name must follow each other, or a pair of two names could be the wrong way
    round."""
    if len(set(names)) != 1 + sum(a != b for a, b in zip(names, names[1:])):
        raise ValueError("the crops of one name do not follow each other")
    return strips.same_marks(crops, least, names, SYMMETRIES[symmetry])


def light_between(a: np.ndarray, b: np.ndarray) -> float:
    """How far the light of two crops differs on the part that both show: the widest difference of
    their grey levels, once a blur of :data:`BLUR` pixels has taken out what the coding of the files
    changed. The mean difference would not tell: two photographs under nearly one light differ by
    less than two coded copies of a rough surface."""
    from scipy.ndimage import gaussian_filter

    return float(np.abs(gaussian_filter(a.astype(np.float32) - b, BLUR)).max())


def leading(crops: Sequence[np.ndarray], marks: Sequence[strips.Mark], turns: int) -> List[Link]:
    """The pairs from a lead of :data:`LEAD` on, of those that agree with the second crop turned by
    ``turns`` quarter turns, at the exact shift."""
    n, sure = len(crops), {(k.a, k.b): k.lead for k in marks if k.lead >= LEAD}
    pairs = [k._replace(b=n + k.b) for k in marks if (k.a, k.b) in sure]
    both = [*crops, *(np.rot90(c, turns) for c in crops)]
    return [Link(k.a, k.b - n, turns, k.rows, k.columns, k.alike,
                 light_between(*strips.shared(both[k.a], both[k.b], k.rows, k.columns)),
                 sure[k.a, k.b - n])
            for k in strips.same_pixels(both, pairs, near=np.inf, same=-1.0)]


def coarser(crop: np.ndarray) -> np.ndarray:
    """What a crop shows at the size of pits and scratches, which is coarser than the grain that the
    search compares: a blur of 3 pixels less a blur of 6."""
    from scipy.ndimage import gaussian_filter

    x = crop.astype(np.float32)
    return gaussian_filter(x, 3.0) - gaussian_filter(x, 6.0)


def marks_alike(a: np.ndarray, b: np.ndarray, rows: int, columns: int) -> float:
    """The correlation of what is :func:`coarser` than the grain, on the part that both show."""
    return strips.alike(*(part - part.mean() for part in strips.shared(
        coarser(a), coarser(b), rows, columns)))


def moved(rows: int, columns: int, turns: int) -> Tuple[int, int]:
    """A move of some rows and columns, once everything has made ``turns`` quarter turns."""
    for _ in range(turns % 4):
        rows, columns = -columns, rows
    return rows, columns


def beside(link: Link, pose: Pose) -> Pose:
    """Where the second crop of a link is, from where the first one is."""
    rows, columns = moved(link.rows, link.columns, pose.turns)
    return Pose((pose.turns + link.turns) % 4, pose.row + rows, pose.column + columns)


def back(link: Link) -> Link:
    """The same link, seen from its second crop."""
    rows, columns = moved(-link.rows, -link.columns, -link.turns)
    return link._replace(a=link.b, b=link.a, turns=-link.turns % 4, rows=rows, columns=columns)


def carried(pose: Pose, here: Pose, there: Pose) -> Pose:
    """Where a crop goes when its photograph is moved as a whole, so that another of its crops goes
    from ``here`` to ``there``."""
    turns = there.turns - here.turns
    rows, columns = moved(pose.row - here.row, pose.column - here.column, turns)
    return Pose((pose.turns + turns) % 4, there.row + rows, there.column + columns)


def laid_out(n: int, links: Sequence[Link]) -> List[Pose]:
    """Where each of ``n`` crops is in its photograph, which the links of one photograph rebuild.
    The first crop of each stands as it is, and row 0 and column 0 are the first that a crop shows.
    A link that does not put a crop exactly where the others do is an error: nothing in the search
    makes the links agree, so that they do is a proof of them."""
    pose = [Pose(0, 0, 0)] * n
    beside_it = [[i] for i in range(n)]              # the crops of a photograph share one list
    for k in links:
        here, there, others = pose[k.b], beside(k, pose[k.a]), beside_it[k.b]
        if others is not beside_it[k.a]:
            for i in others:
                pose[i], beside_it[i] = carried(pose[i], here, there), beside_it[k.a]
            beside_it[k.a] += others
        elif here != there:
            raise ValueError(f"crop {k.b} would be at two places of its photograph: "
                             f"{here}, {there}")
    for first, crops in enumerate(beside_it):
        if first == min(crops):
            as_it_is = [carried(pose[i], pose[first], Pose(0, 0, 0)) for i in crops]
            top, left = min(p.row for p in as_it_is), min(p.column for p in as_it_is)
            for i, p in zip(crops, as_it_is):
                pose[i] = p._replace(row=p.row - top, column=p.column - left)
    return pose


def shown(link: Link) -> Tuple[slice, slice]:
    """The rows and the columns of the first crop of a link that the second one shows too."""
    rows, columns = (slice(max(move, 0), SIDE + min(move, 0))
                     for move in (link.rows, link.columns))
    return rows, columns


def in_common(p: Pose, q: Pose) -> int:
    """The pixels that two crops of one photograph share."""
    return max(SIDE - abs(p.row - q.row), 0) * max(SIDE - abs(p.column - q.column), 0)
