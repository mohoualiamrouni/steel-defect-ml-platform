"""The frozen split of NEU-DET for the inspection loop: the pool, the A/B slice, the test.

Most NEU-DET images overlap another (``SIMULATOR.md``, Amendment 1): crops of one region of a
strip image are not independent, and one in the pool with another in the test would let the
test score what training saw. So the split assigns near-duplicate groups, not images
(:func:`group_split`): a group never spans two subsets. The groups are taken from the
largest down, ties in a random order; each goes to a subset where none of its classes
exceeds its target (:data:`PER_SUBSET` images per class), drawn with a probability
proportional to the room the subset has left for the group's images; a group that fits
nowhere goes where it exceeds the targets least (ties in the order of :data:`SUBSETS`). The
counts can differ from the targets when groups are large; they are reported.

The first rule (the perception's split, with every image that has a near-duplicate moved to
the pool) is kept as :func:`frozen_split` for the record: on NEU-DET it cannot hold, a class
having more such images than pool places.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

from steeldefect_perception.protocol import PER_CLASS, SPLIT_SEED, neu_split

POOL, AB_SLICE, TEST = "pool", "ab_slice", "test"
SUBSETS = (POOL, AB_SLICE, TEST)
#: The perception split's names for the same subsets.
FROM_PERCEPTION = {"pool": POOL, "validation": AB_SLICE, "test": TEST}
#: Target images per class in each subset.
PER_SUBSET = {FROM_PERCEPTION[name]: n for name, n in PER_CLASS.items()}
SWAP_SEED = 2026
GROUP_SEED = 2026


def group_split(labels: Sequence[int], groups: Sequence[int],
                per_class: Dict[str, int] = None, seed: int = GROUP_SEED
                ) -> Tuple[np.ndarray, Dict[str, object]]:
    """The subset of each image, its group's, and a report: the counts per subset and
    class, and the groups that fit no subset.

    ``groups`` labels each image's near-duplicate group (an image alone is its own group).
    """
    labels, groups = np.asarray(labels), np.asarray(groups)
    if len(labels) != len(groups):
        raise ValueError(f"{len(groups)} group labels for {len(labels)} images")
    per_class = per_class or PER_SUBSET
    classes = np.unique(labels)
    units = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    vectors = [np.array([(labels[u] == c).sum() for c in classes]) for u in units]
    rng = np.random.default_rng(seed)
    tie = rng.permutation(len(units))
    order = sorted(range(len(units)), key=lambda k: (-len(units[k]), tie[k]))
    target = np.array([[per_class[s]] * len(classes) for s in SUBSETS])
    count = np.zeros_like(target)
    subset = np.empty(len(labels), dtype=object)
    misfits = []
    for k in order:
        v = vectors[k]
        mine = v > 0                     # only the group's own classes decide where it fits
        fits = [s for s in range(len(SUBSETS))
                if (count[s][mine] + v[mine] <= target[s][mine]).all()]
        if fits:
            room = np.array([float((v * (target[s] - count[s])).sum()) for s in fits])
            s = fits[int(rng.choice(len(fits), p=room / room.sum()))]
        else:
            # the overflow the group would add, in its own classes
            over = [int((np.maximum(count[s] + v - target[s], 0)
                         - np.maximum(count[s] - target[s], 0))[mine].sum())
                    for s in range(len(SUBSETS))]
            s = int(np.argmin(over))
            misfits.append({"images": int(v.sum()), "to": SUBSETS[s], "exceeds_by": over[s]})
        subset[units[k]] = SUBSETS[s]
        count[s] += v
    report = {"counts": {SUBSETS[s]: {int(c): int(count[s][i]) for i, c in enumerate(classes)}
                         for s in range(len(SUBSETS))},
              "groups": len(units), "groups_that_fit_nowhere": misfits}
    return subset, report


def check_split(labels: Sequence[int], subset: Sequence[str], group: Sequence[int],
                per_class: Dict[str, int] = None) -> List[str]:
    """What is wrong with a split (an empty list when nothing is): unknown subsets, groups
    that span subsets, and, when ``per_class`` is given, counts that differ from it."""
    labels, subset, group = np.asarray(labels), np.asarray(subset), np.asarray(group)
    problems = []
    unknown = sorted(set(subset.tolist()) - set(SUBSETS))
    if unknown:
        problems.append(f"unknown subsets {unknown}")
    for root in np.unique(group):
        members = np.flatnonzero(group == root)
        if len(set(subset[members].tolist())) > 1:
            problems.append(f"near-duplicate group of image {int(root)} spans "
                            f"{sorted(set(subset[members].tolist()))}")
    if per_class is not None:
        for c in np.unique(labels):
            for name in SUBSETS:
                n = int(((labels == c) & (subset == name)).sum())
                if n != per_class[name]:
                    problems.append(f"class {c}: {n} images in {name}, not {per_class[name]}")
    return problems


def perception_subsets(labels: Sequence[int], seed: int = SPLIT_SEED,
                       per_class: Dict[str, int] = None) -> np.ndarray:
    """The subset of each image in the perception's split, under this module's names
    (``per_class`` in this module's names; default :data:`PER_SUBSET`)."""
    labels = np.asarray(labels)
    per_class = per_class or PER_SUBSET
    to_perception = {v: k for k, v in FROM_PERCEPTION.items()}
    out = np.empty(len(labels), dtype=object)
    split = neu_split(labels, seed=seed,
                      per_class={to_perception[name]: per_class[name] for name in SUBSETS})
    for name, idx in split.items():
        out[idx] = FROM_PERCEPTION[name]
    return out


def frozen_split(labels: Sequence[int], has_near_duplicate: Sequence[bool],
                 seed: int = SPLIT_SEED, swap_seed: int = SWAP_SEED,
                 per_class: Dict[str, int] = None
                 ) -> Tuple[np.ndarray, List[Dict[str, object]]]:
    """The first, declared rule, which failed on NEU-DET (kept for the record): the
    perception's split, with each image outside the pool that has a near-duplicate swapped
    with a pool image of its class that has none. A class with more images that have a
    near-duplicate than pool places is an error."""
    labels = np.asarray(labels)
    dup = np.asarray(has_near_duplicate, dtype=bool)
    if len(dup) != len(labels):
        raise ValueError(f"{len(dup)} near-duplicate flags for {len(labels)} images")
    subset = perception_subsets(labels, seed, per_class)
    for c in np.unique(labels):
        in_class = labels == c
        if dup[in_class].sum() > (subset[in_class] == POOL).sum():
            raise ValueError(f"class {c} has {int(dup[in_class].sum())} images with a "
                             f"near-duplicate and {int((subset[in_class] == POOL).sum())} "
                             f"pool places")
    rng = np.random.default_rng(swap_seed)
    swapped = np.zeros(len(labels), dtype=bool)
    swaps: List[Dict[str, object]] = []
    for i in np.flatnonzero(dup & (subset != POOL)):
        free = np.flatnonzero((labels == labels[i]) & (subset == POOL) & ~dup & ~swapped)
        j = int(free[rng.integers(len(free))])
        swaps.append({"moved": int(i), "from": str(subset[i]), "replaced_by": j})
        subset[j], subset[i] = subset[i], POOL
        swapped[i] = swapped[j] = True
    return subset, swaps
