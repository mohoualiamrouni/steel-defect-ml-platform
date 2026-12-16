"""The frozen split: the perception's split, with every image that has a near-duplicate moved
to the pool, the counts per class kept."""
import numpy as np
import pytest

from steeldefect_perception import protocol
from steeldefect_simulator import neardup, split
from steeldefect_simulator.tests.conftest import PER_CLASS


def test_without_near_duplicates_it_is_the_perception_split():
    labels = np.repeat(np.arange(6), 300)
    subset, swaps = split.frozen_split(labels, np.zeros(1800, dtype=bool))
    assert swaps == []
    ref = protocol.neu_split(labels)
    for name, idx in ref.items():
        assert set(subset[idx]) == {split.FROM_PERCEPTION[name]}
    assert split.PER_SUBSET == {"pool": 180, "ab_slice": 60, "test": 60}


def test_images_with_a_near_duplicate_go_to_the_pool_and_counts_stay(dataset):
    labels, groups = dataset["labels"], dataset["groups"]
    dup = np.bincount(groups, minlength=len(groups))[groups] > 1
    before = split.perception_subsets(labels, per_class=PER_CLASS)
    subset, swaps = split.frozen_split(labels, dup, per_class=PER_CLASS)
    assert split.check_split(labels, subset, groups, PER_CLASS) == []
    assert set(subset[dup]) == {split.POOL}
    moved = {s["moved"] for s in swaps}
    assert moved == set(np.flatnonzero(dup & (before != split.POOL)).tolist())
    for s in swaps:
        j = s["replaced_by"]
        assert labels[j] == labels[s["moved"]] and not dup[j]
        assert before[j] == split.POOL and subset[j] == s["from"]
    changed = set(np.flatnonzero(subset != before).tolist())
    assert changed == moved | {s["replaced_by"] for s in swaps}
    again, again_swaps = split.frozen_split(labels, dup, per_class=PER_CLASS)
    assert np.array_equal(again, subset) and again_swaps == swaps
    other, _ = split.frozen_split(labels, dup, per_class=PER_CLASS, swap_seed=1)
    assert split.check_split(labels, other, groups, PER_CLASS) == []


def test_a_class_with_more_near_duplicates_than_pool_places_is_refused():
    labels = np.repeat(np.arange(2), 50)
    dup = np.zeros(100, dtype=bool)
    dup[:31] = True
    with pytest.raises(ValueError, match="pool places"):
        split.frozen_split(labels, dup, per_class=PER_CLASS)


def test_check_split_names_what_is_wrong(dataset):
    labels, groups = dataset["labels"], dataset["groups"]
    dup = np.bincount(groups, minlength=len(groups))[groups] > 1
    subset, _ = split.frozen_split(labels, dup, per_class=PER_CLASS)
    bad = subset.copy()
    bad[0], bad[np.flatnonzero((labels == 0) & (subset == split.TEST))[0]] = split.TEST, split.POOL
    problems = split.check_split(labels, bad, groups, PER_CLASS)
    assert any("near-duplicate group" in p for p in problems)
    bad = subset.copy()
    bad[np.flatnonzero((labels == 1) & (subset == split.POOL) & ~dup)[0]] = split.TEST
    assert any("images in test" in p for p in split.check_split(labels, bad, groups, PER_CLASS))
    assert neardup.group_members(groups)
