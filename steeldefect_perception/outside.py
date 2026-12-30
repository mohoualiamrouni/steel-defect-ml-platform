"""What the images that other public sets hold under a defect's name would have told a line that
has never labelled this defect. Arrays only: no file, no image and no backbone, so that the same
code runs on real vectors and on invented ones.

A *line* is a set of images under the names of its defects: the usual ones, and :data:`D`, the one
that appears on a coil. The *outside* sets hold images under the name of ``D`` too, beside other
defects. An image stands for a unit: what was photographed twice is taken once. The units that may
come from one coil are a block, which is cut, and drawn again, as one.

- :func:`seen_from`: a set seen from its usual defects, their mean at zero, on one scale.
- :func:`taught`: a head that answers "D" or "not D".
- :func:`like_none`: the scores that need no image of ``D``.
- :func:`shares_named`, :func:`told_apart`: what a score is worth on the units that are tested.
- :func:`one_cut`: the line cut in two, each half teaching while the other is tested.
- :func:`drawn_again`: the same on a line whose blocks are drawn again, for the intervals.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Iterator, List, Mapping, Sequence

import numpy as np
import pandas as pd

from steeldefect_monitoring import novelty
from steeldefect_perception import protocol

#: The name, here, of the defect that the line has never labelled, in its set and in the others.
D = "d"
#: The share of the usual units that may be named by mistake when the share of ``D`` is read.
MISTAKES = 0.10
#: How many labels of ``D`` of its own the line is given, and how many draws of them at most.
OWN, DRAWS = (1, 3, 10), 5
#: The number of its own labels that are joined to the outside images.
JOINED = 3
#: The fewest units of a defect that a half may hold: a cut that leaves less is made again.
LEAST = 10
#: The head taught by the other sets, and the score that needs no image of ``D``.
OUTSIDE, NO_LABEL = "outside", "no label"

Vectors = Mapping[str, np.ndarray]


class NoCut(ValueError):
    """The blocks of a line leave no cut in two with enough units of each defect on each side."""


@dataclass(frozen=True)
class Units:
    """The units of one defect of the line, in the order of their files, and the block of each."""
    vectors: np.ndarray
    blocks: np.ndarray


# -- the heads and the scores ----------------------------------------------------------------------

def seen_from(usual: Sequence[np.ndarray]) -> Callable[[np.ndarray], np.ndarray]:
    """How to see the vectors of a set from its usual defects: their mean is at zero, and the
    variances of the coordinates sum to the number of coordinates, each defect weighing the same.
    ``D`` takes no part."""
    centre = np.mean([v.mean(axis=0) for v in usual], axis=0)
    variance = np.mean([((v - centre) ** 2).sum(axis=1).mean() for v in usual])
    scale = np.sqrt(len(centre) / variance)
    return lambda vectors: (vectors - centre) * scale


def taught(yes: Sequence[np.ndarray],
           no: Sequence[Sequence[np.ndarray]]) -> Callable[[np.ndarray], np.ndarray]:
    """A head that names ``D``: the logistic regression whose ``|w|^2 / 2 + sum(s x loss)`` is the
    least. ``yes`` holds the images named ``D``, a set at a time; ``no`` the others, a set at a
    time and a defect at a time. The weights ``s`` sum to 1: half for each answer, shared alike by
    its sets, then by the defects of a set, then by the images of a defect."""
    from sklearn.linear_model import LogisticRegression

    parts = [(1, v, 0.5 / len(yes)) for v in yes]
    parts += [(0, v, 0.5 / len(no) / len(of)) for of in no for v in of]
    images = np.vstack([v for _, v, _ in parts])
    answers = np.concatenate([np.full(len(v), answer) for answer, v, _ in parts])
    weights = np.concatenate([np.full(len(v), share / len(v)) for _, v, share in parts])
    head = LogisticRegression(tol=1e-6, max_iter=5000)      # C = 1 (alpha = 1) is its default
    return head.fit(images, answers, sample_weight=weights).decision_function


def like_none(usual: Sequence[np.ndarray], images: np.ndarray) -> Dict[str, np.ndarray]:
    """Two scores of H7, higher for an image that is like none of the usual defects: ``softmax``,
    how little the loop's head is sure of the likeliest, and ``nearest``, the distance to their
    nearest image. Both read the vectors as the backbone gives them."""
    known = np.vstack(usual)
    head = protocol.fit_head(known, np.repeat(np.arange(len(usual)), [len(v) for v in usual]))
    return {"softmax": novelty.msp_from_logits(protocol.class_logits(head, images, len(usual))),
            "nearest": novelty.knn(known, images, 1)}


# -- what a score is worth -------------------------------------------------------------------------

def _weights(names: np.ndarray) -> np.ndarray:
    """The weight of each unit among the usual ones: a usual defect weighs as much as another, and
    ``D`` nothing."""
    defects, at, count = np.unique(names, return_inverse=True, return_counts=True)
    return np.where(names == D, 0.0, 1.0 / count[at] / (len(defects) - 1))


def _above(scores: np.ndarray, names: np.ndarray, or_equal: bool = False) -> np.ndarray:
    """The share of the usual units that score above each unit, or as much."""
    order = np.argsort(scores, kind="stable")
    below = np.r_[0.0, np.cumsum(_weights(names)[order])]
    side = "left" if or_equal else "right"
    return below[-1] - below[np.searchsorted(scores[order], scores, side=side)]


def level(scores: np.ndarray, names: np.ndarray) -> np.ndarray:
    """The share of the usual units that score below each unit, a tie counting half."""
    return 1.0 - (_above(scores, names) + _above(scores, names, or_equal=True)) / 2


def shares_named(scores: np.ndarray, names: np.ndarray) -> Dict[str, float]:
    """The share of the units of each defect that score above the bar: the lowest that names at
    most :data:`MISTAKES` of the usual units."""
    allowed = (names != D) & (_above(scores, names) <= MISTAKES + 1e-12)
    bar = scores[allowed].min()
    return {str(name): float(np.mean(scores[names == name] > bar)) for name in np.unique(names)}


def told_apart(scores: np.ndarray, names: np.ndarray) -> float:
    """The chance that a unit of ``D`` scores above a unit of a usual defect, a tie counting half,
    averaged over the usual defects."""
    return float(np.mean([novelty.auroc(scores[names == D], scores[names == name])
                          for name in np.unique(names) if name != D]))


# -- the line, cut in two --------------------------------------------------------------------------

def in_a_row(units: int, n: int, draws: int, rng: np.random.Generator) -> List[slice]:
    """At most ``draws`` runs of ``n`` units that follow each other, no unit in two of them."""
    return [slice(n * k, n * (k + 1)) for k in rng.permutation(units // n)[:draws]]


def halves(line: Mapping[str, Units], rng: np.random.Generator,
           tries: int = 100) -> Dict[str, np.ndarray]:
    """For each defect, True for the units of one half of its blocks, taken at random. A cut that
    leaves fewer than :data:`LEAST` units of a defect on a side is made again; raise
    :class:`NoCut` when ``tries`` cuts did."""
    for _ in range(tries):
        side = {}
        for name, units in line.items():
            blocks = np.unique(units.blocks)
            side[name] = np.isin(units.blocks, rng.permutation(blocks)[:len(blocks) // 2])
        if all(LEAST <= of.sum() <= len(of) - LEAST for of in side.values()):
            return side
    raise NoCut(f"no cut of {tries} leaves {LEAST} units of each defect on each side")


def _heads(teach: Vectors, outside: Mapping[str, Vectors], rng: np.random.Generator,
           own: Sequence[int], draws: int, every: bool) -> Iterator:
    """The heads that are taught, by name, from the half that teaches and from the outside sets:
    the images that each answer is taught from. A name comes back once a draw."""
    usual = [v for name, v in teach.items() if name != D]
    others = {of: [v for name, v in images.items() if name != D] for of, images in outside.items()}
    theirs, no = [images[D] for images in outside.values()], [usual, *filter(None, others.values())]
    yield OUTSIDE, theirs, no
    for n in own:
        for run in in_a_row(len(teach[D]), n, draws, rng):
            yield f"own {n}", [teach[D][run]], [usual]
            if every and n == JOINED:
                yield f"outside and own {n}", [*theirs, teach[D][run]], no
    if not every:
        return
    for of, images in outside.items() if len(outside) > 1 else ():
        yield f"{of} alone", [images[D]], [usual, others[of]]
    for of, images in outside.items():       # another name of the outside sets, in the place of D's
        for name in images:
            if name != D:
                left = {**others, of: [v for c, v in images.items() if c not in (D, name)]}
                yield f"{name} of {of}", [images[name]], [usual, *filter(None, left.values())]


def _one_half(teach: Vectors, test: Vectors, outside: Mapping[str, Vectors],
              rng: np.random.Generator, *asked) -> pd.DataFrame:
    """A row for each head: how well it tells ``D`` apart, and the share of each defect that it
    names, averaged over its draws."""
    usual = [name for name in teach if name != D]
    see = seen_from([teach[name] for name in usual])
    images = np.vstack(list(test.values()))
    names = np.repeat(list(test), [len(v) for v in test.values()])
    scores = [(head, taught(yes, no)(see(images))) for head, yes, no in _heads(
        {name: see(v) for name, v in teach.items()}, outside, rng, *asked)]
    alone = like_none([teach[name] for name in usual], images)
    scores += [(NO_LABEL, sum(level(of, names) for of in alone.values()) / 2), *alone.items()]
    rows = pd.DataFrame([{"head": head, "told apart": told_apart(of, names),
                          **shares_named(of, names)} for head, of in scores])
    return rows.groupby("head", sort=False).mean()


def one_cut(line: Mapping[str, Units], outside: Mapping[str, Vectors], rng: np.random.Generator,
            own: Sequence[int] = OWN, draws: int = DRAWS, every: bool = False) -> pd.DataFrame:
    """The line cut in two by blocks: each half teaches while the other is tested, and the rows of
    the two are averaged. ``outside``: the other sets, each seen from its usual defects.
    ``every``: with the heads that are only printed: each outside set alone, the outside images
    joined to :data:`JOINED` of the line's own, and every other name of the outside sets taught in
    the place of ``D``'s."""
    side = halves(line, rng)
    both = [_one_half({name: units.vectors[side[name] == teaches] for name, units in line.items()},
                      {name: units.vectors[side[name] != teaches] for name, units in line.items()},
                      outside, rng, own, draws, every) for teaches in (True, False)]
    return sum(both) / 2


def drawn_again(line: Mapping[str, Units], outside: Mapping[str, Vectors],
                rng: np.random.Generator, own: Sequence[int] = OWN,
                draws: int = DRAWS) -> pd.DataFrame:
    """:func:`one_cut` of a line whose blocks are drawn again within each defect, as many as there
    are. The copies of a block stay together, on one side of the cut. A line that cannot be cut is
    drawn again."""
    while True:
        again = {}
        for name, units in line.items():
            blocks = np.unique(units.blocks)
            drawn = np.sort(rng.choice(blocks, len(blocks)))
            at = np.concatenate([np.flatnonzero(units.blocks == block) for block in drawn])
            again[name] = Units(units.vectors[at], units.blocks[at])
        try:
            return one_cut(again, outside, rng, own, draws)
        except NoCut:
            continue
