"""TypiClust as the paper runs it, round after round, and nested uniform draws."""
import numpy as np
import pytest

from steeldefect_loop import selection


def _blobs(sizes, centres, scale=0.3, seed=0):
    rng = np.random.default_rng(seed)
    X = np.vstack([np.asarray(c, float) + rng.normal(0.0, scale, (n, 2))
                   for n, c in zip(sizes, centres)])
    blob = np.repeat(np.arange(len(sizes)), sizes)
    return X, blob


def test_typicality_is_the_inverse_mean_distance_to_the_nearest_rows():
    X = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 2.0], [3.0, 0.0]])
    # n = 4: K = min(20, 4 // 2) = 2 nearest other rows
    # (1, 0) is at 1, 2 and sqrt(5) from the others; (0, 2) at 2, sqrt(5) and sqrt(13)
    expected = [1 / np.mean([1.0, 2.0]), 1 / np.mean([1.0, 2.0]),
                1 / np.mean([2.0, np.sqrt(5)]), 1 / np.mean([2.0, 3.0])]
    assert np.allclose(selection.typicality(X), expected)
    assert selection.typicality(X[:1]).tolist() == [1.0]
    # K never exceeds 20: with 100 rows on a line, the middle row's 20 nearest are at 1..10
    line = np.arange(100.0)[:, None]
    assert np.isclose(selection.typicality(line)[50], 1 / np.mean(np.repeat(np.arange(1, 11), 2)))


def test_the_clusters_without_labels_come_first_and_give_their_most_typical_row():
    X, blob = _blobs([40, 30, 20], [(0, 0), (10, 0), (0, 10)])
    labeled = np.zeros(len(X), bool)
    labeled[0] = True                                   # one label in the largest blob
    picked, scores = selection.typiclust(X, labeled, budget=2, seed=0)
    assert [int(blob[i]) for i in picked] == [1, 2]     # the two uncovered blobs, larger first
    for i, s, b in zip(picked, scores, (1, 2)):
        members = np.flatnonzero(blob == b)
        t = selection.typicality(X[members])
        assert i == members[np.argmax(t)] and np.isclose(s, t.max())


def test_small_clusters_are_left_out_and_the_picks_go_round_robin():
    X, blob = _blobs([50, 3], [(0, 0), (20, 20)])
    picked, _ = selection.typiclust(X, np.zeros(len(X), bool), budget=2, seed=0)
    assert set(blob[picked]) == {0}                     # the cluster of 3 rows is left out
    members = np.flatnonzero(blob == 0)
    first = members[np.argmax(selection.typicality(X[members]))]
    rest = members[members != first]
    second = rest[np.argmax(selection.typicality(X[rest]))]
    assert picked.tolist() == [first, second]           # the same cluster again, without it


def test_picks_are_new_unlabeled_rows_and_follow_the_seed_and_round():
    X, _ = _blobs([30, 30, 30, 30], [(0, 0), (6, 0), (0, 6), (6, 6)], scale=1.5)
    labeled = np.zeros(len(X), bool)
    labeled[[3, 40, 77]] = True
    a, _ = selection.typiclust(X, labeled, budget=9, seed=4, round_=2)
    b, _ = selection.typiclust(X, labeled, budget=9, seed=4, round_=2)
    assert a.tolist() == b.tolist()
    assert len(set(a.tolist())) == 9 and not labeled[a].any()
    rounds = {tuple(selection.typiclust(X, labeled, budget=9, seed=s, round_=r)[0])
              for s, r in ((4, 2), (4, 3), (5, 2))}
    assert len(rounds) >= 2                             # other K-means draws, other picks


def test_typiclust_refuses_what_it_cannot_do():
    X, _ = _blobs([10, 10], [(0, 0), (9, 9)])
    with pytest.raises(ValueError, match="budget"):
        selection.typiclust(X, np.ones(len(X), bool), budget=1, seed=0)
    with pytest.raises(ValueError, match="shape"):
        selection.typiclust(X, np.zeros(5, bool), budget=1, seed=0)


def test_when_the_clusters_kept_run_out_the_picks_go_on_in_those_left_out():
    X, blob = _blobs([8, 3], [(0, 0), (20, 20)])
    labeled = np.zeros(len(X), bool)
    labeled[:6] = True                      # two unlabeled rows left in the cluster kept
    picked, _ = selection.typiclust(X, labeled, budget=3, seed=0, max_clusters=2)
    assert blob[picked].tolist() == [0, 0, 1]
    assert not labeled[picked].any() and len(set(picked.tolist())) == 3
    # no cluster of more than five rows: every pick comes from the clusters left out
    small, _ = selection.typiclust(X[:8], np.zeros(8, bool), budget=3, seed=0)
    assert len(set(small.tolist())) == 3


def test_uniform_draws_are_nested_and_never_labeled():
    labeled = np.zeros(100, bool)
    labeled[[1, 2, 3]] = True
    whole = selection.uniform(labeled, 30, seed=7)
    first = selection.uniform(labeled, 12, seed=7)
    after = labeled.copy()
    after[first] = True
    second = selection.uniform(after, 18, seed=7)
    assert first.tolist() + second.tolist() == whole.tolist()
    assert not labeled[whole].any() and len(set(whole.tolist())) == 30
    assert selection.uniform(labeled, 30, seed=8).tolist() != whole.tolist()
    with pytest.raises(ValueError, match="budget"):
        selection.uniform(labeled, 98, seed=7)
