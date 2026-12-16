"""The frozen split of NEU-DET for the inspection loop: the pool, the A/B slice, the test.

It starts from the perception's split (:func:`steeldefect_perception.protocol.neu_split`,
seed 2026: per class 180 images to the pool, 60 to validation, 60 to test), so that the
numbers of H5 keep their meaning; its validation images, which H5 did not use, become the
slice of the A/B gate. Then every image that has a near-duplicate (:mod:`neardup`) goes to
the pool: the A/B gate and the final test count their images as independent units, and an
image with a near-duplicate is not independent of it. Each image moved to the pool takes
the place of a pool image of its class that has no near-duplicate, drawn at random with
:data:`SWAP_SEED`, which goes where the moved image was. The counts per class and subset do
not change, and near-duplicates never sit in two subsets (they all sit in the pool).
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

from steeldefect_perception.protocol import PER_CLASS, SPLIT_SEED, neu_split

POOL, AB_SLICE, TEST = "pool", "ab_slice", "test"
SUBSETS = (POOL, AB_SLICE, TEST)
#: The perception split's names for the same subsets.
FROM_PERCEPTION = {"pool": POOL, "validation": AB_SLICE, "test": TEST}
#: Images per class in each subset.
PER_SUBSET = {FROM_PERCEPTION[name]: n for name, n in PER_CLASS.items()}
SWAP_SEED = 2026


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
    """The subset of each image, and the swaps that moved images with a near-duplicate to
    the pool: ``[{"moved": i, "from": subset, "replaced_by": j}, ...]``.

    The images are taken in their order; for each one outside the pool that has a
    near-duplicate, the pool image of its class that replaces it is drawn among those
    without a near-duplicate that no swap has moved yet. A class with more images that
    have a near-duplicate than pool places is an error: they could not all be in the pool.
    """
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


def check_split(labels: Sequence[int], subset: Sequence[str], group: Sequence[int],
                per_class: Dict[str, int]) -> List[str]:
    """What is wrong with a split (an empty list when nothing is): counts per class and
    subset, and near-duplicate groups that span subsets or leave the pool."""
    labels, subset, group = np.asarray(labels), np.asarray(subset), np.asarray(group)
    problems = []
    unknown = sorted(set(subset.tolist()) - set(SUBSETS))
    if unknown:
        problems.append(f"unknown subsets {unknown}")
    for c in np.unique(labels):
        for name in SUBSETS:
            n = int(((labels == c) & (subset == name)).sum())
            if n != per_class[name]:
                problems.append(f"class {c}: {n} images in {name}, not {per_class[name]}")
    for root in np.unique(group):
        members = np.flatnonzero(group == root)
        if len(members) > 1 and set(subset[members].tolist()) != {POOL}:
            problems.append(f"near-duplicate group of image {int(root)} sits in "
                            f"{sorted(set(subset[members].tolist()))}")
    return problems
