"""The frozen split: near-duplicate groups, not images, go to the pool, the A/B slice and the
test; the first, declared rule is kept and refuses what it cannot do."""
import numpy as np
import pytest

from steeldefect_perception import protocol
from steeldefect_simulator import split
from steeldefect_simulator.tests.conftest import PER_CLASS


def test_groups_stay_whole_and_the_counts_are_met(dataset):
    labels, groups = dataset["labels"], dataset["groups"]
    subset, report = split.group_split(labels, groups, PER_CLASS)
    assert split.check_split(labels, subset, groups, PER_CLASS) == []
    assert report["groups_that_fit_nowhere"] == []
    assert report["counts"] == {s: {c: PER_CLASS[s] for c in range(6)} for s in split.SUBSETS}
    assert report["groups"] == len(np.unique(groups))
    again, again_report = split.group_split(labels, groups, PER_CLASS)
    assert np.array_equal(again, subset) and again_report == report
    other, _ = split.group_split(labels, groups, PER_CLASS, seed=1)
    assert not np.array_equal(other, subset)
    assert split.check_split(labels, other, groups, PER_CLASS) == []


def test_a_group_too_large_for_any_subset_goes_where_it_exceeds_least():
    labels = np.repeat(np.arange(2), 50)
    groups = np.arange(100)
    groups[:35] = 0                       # 35 images of class 0, more than the pool's 30
    subset, report = split.group_split(labels, groups, PER_CLASS)
    assert set(subset[:35]) == {split.POOL}
    assert report["groups_that_fit_nowhere"] == [{"images": 35, "to": "pool", "exceeds_by": 5}]
    assert report["counts"]["pool"][0] == 35
    assert sum(report["counts"][s][0] for s in split.SUBSETS) == 50
    assert split.check_split(labels, subset, groups) == []
    assert any("images in pool" in p for p in split.check_split(labels, subset, groups,
                                                                 PER_CLASS))


def test_check_split_names_a_group_across_subsets(dataset):
    labels, groups = dataset["labels"], dataset["groups"]
    subset, _ = split.group_split(labels, groups, PER_CLASS)
    bad = subset.copy()
    bad[1] = split.TEST if subset[1] != split.TEST else split.POOL   # 0, 1 and 7: one group
    assert any("spans" in p for p in split.check_split(labels, bad, groups))


def test_the_first_rule_is_the_perception_split_and_cannot_hold_with_many_copies():
    labels = np.repeat(np.arange(6), 300)
    subset, swaps = split.frozen_split(labels, np.zeros(1800, dtype=bool))
    assert swaps == []
    for name, idx in protocol.neu_split(labels).items():
        assert set(subset[idx]) == {split.FROM_PERCEPTION[name]}
    assert split.PER_SUBSET == {"pool": 180, "ab_slice": 60, "test": 60}
    dup = np.zeros(1800, dtype=bool)
    dup[:181] = True                      # 181 crazing images with a near-duplicate
    with pytest.raises(ValueError, match="pool places"):
        split.frozen_split(labels, dup)
