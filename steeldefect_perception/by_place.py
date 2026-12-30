"""The differences that H5-G and H6 published on NEU-DET, read again by place of steel
(``docs/protocols/by-place.md``).

Both took for units the groups of a search that had missed most of the pairs of overlapping images
(``docs/neu-photographs.md``). Several of these groups can show one place, and a labelled image can
show the place of a test image. Nothing is fitted here: the same predictions are read on the test
images whose place no labelled image shows (:func:`difference`), and image by image, with and
without their place among the labels (:func:`worth_of_a_seen_place`).

As in :mod:`steeldefect_perception.groups`, all of it works on arrays: ``D`` labelled sets, ``N``
test images, and the place of each.
"""
from __future__ import annotations

from typing import Dict, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from steeldefect_perception import groups, protocol


class Heads(NamedTuple):
    """What the heads fitted on some labelled sets say of the test images, one row a set: whether
    the name is the right one, and whether a labelled image of the set shows the place of the
    image."""
    right: np.ndarray
    seen: np.ndarray


def _codes(places: Sequence) -> Tuple[np.ndarray, int]:
    """The place of each image as a number, in the order of ``groups.group_members``."""
    members = groups.group_members(places)
    code = np.empty(len(places), dtype=int)
    for k, of in enumerate(members):
        code[of] = k
    return code, len(members)


def drawn(D: int, G: int, B: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """How many times each of ``B`` replicates draws each labelled set and each place, from the
    draws of ``groups.two_way_bootstrap_by_group``."""
    rng = np.random.default_rng(seed)
    sets, places = np.empty((B, D)), np.empty((B, G))
    for b in range(B):
        sets[b] = np.bincount(rng.integers(0, D, D), minlength=D)
        places[b] = np.bincount(rng.integers(0, G, G), minlength=G)
    return sets, places


def bounds(replicates: np.ndarray, alpha: float) -> Dict[str, float]:
    if not np.isfinite(replicates).all():
        raise ValueError("a replicate has no value: it draws no image whose place some sets show "
                         "and others do not")
    low, high = np.quantile(replicates, [alpha / 2, 1 - alpha / 2], method="weibull")
    return {"ci_low": float(low), "ci_high": float(high)}


def _macro_f1(pred: np.ndarray, y: np.ndarray, kept: np.ndarray, code: np.ndarray,
              times: np.ndarray, n_classes: int) -> np.ndarray:
    """The macro-F1 of each labelled set, a column, in each replicate, a row: over the images that
    are ``kept`` for the set, each counted as often as its place is drawn (``times``: replicates x
    places). A class that is neither there nor named counts 0, as in ``protocol.macro_f1_rows``."""
    of_place = np.eye(times.shape[1])[code]                             # images x places

    def total(which: np.ndarray) -> np.ndarray:
        return times @ ((which & kept) @ of_place).T

    f1 = []
    for k in range(n_classes):
        both = total((pred == k) & (y == k))
        either = total(pred == k) + total(np.broadcast_to(y == k, pred.shape))
        f1.append(np.where(either > 0, 2 * both / np.maximum(either, 1), 0.0))
    return np.mean(f1, axis=0)


def difference(pred_a: np.ndarray, pred_b: np.ndarray, y: np.ndarray, places: Sequence,
               kept: np.ndarray, n_classes: int, B: int = protocol.BOOTSTRAP_B,
               seed: int = protocol.BOOTSTRAP_SEED, alpha: float = 0.05) -> Dict[str, object]:
    """The mean over the labelled sets of macro-F1(A) - macro-F1(B), each set being scored on the
    images that are ``kept`` for it (``D x N``), and its interval: each replicate draws the sets and
    the places again. With every image kept, this is ``groups.two_way_bootstrap_by_group``."""
    pred_a, pred_b, y, kept = (np.asarray(v) for v in (pred_a, pred_b, y, kept))
    code, G = _codes(places)
    once = [_macro_f1(p, y, kept, code, np.ones((1, G)), n_classes)[0] for p in (pred_a, pred_b)]
    sets, times = drawn(len(pred_a), G, B, seed)
    again = (_macro_f1(pred_a, y, kept, code, times, n_classes)
             - _macro_f1(pred_b, y, kept, code, times, n_classes))
    return {"macro_f1_a": float(once[0].mean()), "macro_f1_b": float(once[1].mean()),
            "estimate": float((once[0] - once[1]).mean()),
            **bounds((sets * again).sum(axis=1) / len(pred_a), alpha),
            "images_kept": {"least": int(kept.sum(axis=1).min()),
                            "mean": float(kept.sum(axis=1).mean())}}


def _slope(heads: Heads, y: np.ndarray, times: np.ndarray) -> np.ndarray:
    """For each replicate, the coefficient of ``seen`` in the least squares of ``right`` on
    ``seen``, on a constant for each image and on a constant for each labelled set and class (``y``:
    the class of each image). ``times``: how often the replicate draws each image. A replicate that
    draws no image whose place some sets show and others do not has no value."""
    right, seen = (np.asarray(v, dtype=float) for v in heads)

    def together(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        total = np.zeros(len(times))
        for k in np.unique(y):
            # each image about its mean over the sets, then each set about its mean on the class
            t, (u, v) = times[:, y == k], (
                w[:, y == k] - w[:, y == k].mean(axis=0) for w in (a, b))
            total += (t @ (u * v).sum(axis=0)
                      - ((t @ u.T) * (t @ v.T)).sum(axis=1) / np.maximum(t.sum(axis=1), 1))
        return total

    with np.errstate(divide="ignore", invalid="ignore"):
        return together(seen, right) / together(seen, seen)


def worth_of_a_seen_place(heads: Heads, y: np.ndarray, places: Sequence,
                          beside: Optional[Heads] = None, B: int = protocol.BOOTSTRAP_B,
                          seed: int = protocol.BOOTSTRAP_SEED, alpha: float = 0.05
                          ) -> Dict[str, float]:
    """What it is worth to a head that a labelled image shows the place of the image that it names,
    in share of right names: each test image is compared with itself, from the sets that show its
    place to those that do not, and whatever a set brings to a whole class is taken off
    (:func:`_slope`). The interval draws the places again and keeps the sets as they are. With
    ``beside``, the worth to these heads less the worth to those, which were fitted on the same
    sets."""
    code, G = _codes(places)
    _, times = drawn(len(heads.right), G, B, seed)

    def slopes(times: np.ndarray) -> np.ndarray:
        one = _slope(heads, y, times[:, code])
        return one - _slope(beside, y, times[:, code]) if beside else one

    return {"estimate": float(slopes(np.ones((1, G)))[0]), **bounds(slopes(times), alpha)}


def shows(labelled: Sequence[Sequence[str]], test: Sequence[str], of: Dict[str, str]) -> np.ndarray:
    """For each labelled set, a row, and each test image: whether an image of the set has the same
    value ``of`` (its place) as the test image has."""
    theirs = np.array([of[i] for i in test])
    return np.array([np.isin(theirs, [of[i] for i in one]) for one in labelled])

