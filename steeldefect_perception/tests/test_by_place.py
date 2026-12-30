"""The differences read by place (steeldefect_perception/by_place.py), on invented predictions."""
import numpy as np
import pytest

from steeldefect_perception import by_place, groups, protocol
from steeldefect_perception.by_place import Heads

K = 3


def _world(seed, D=5, N=60, G=17):
    """Two arms that name three classes in one, D sets; the places have several images each."""
    rng = np.random.default_rng(seed)
    y, places = rng.integers(0, K, N), rng.integers(0, G, N)
    a, b = (np.where(rng.random((D, N)) < right, y, rng.integers(0, K, (D, N)))
            for right in (0.7, 0.5))
    return a, b, y, np.array([f"place-{99 - p}" for p in places]), rng


def _slowly(a, b, y, places, kept, B, seed):
    """The definition, one replicate after the other."""
    members, rng, out = groups.group_members(places), np.random.default_rng(seed), []
    D, G = len(a), len(members)
    for _ in range(B):
        rows, picked = rng.integers(0, D, D), rng.integers(0, G, G)
        cols, each = np.concatenate([members[k] for k in picked]), []
        for d in rows:
            of = cols[kept[d, cols]]
            each.append(float(protocol.macro_f1_rows(a[d, of], y[of], K)[0]
                              - protocol.macro_f1_rows(b[d, of], y[of], K)[0]))
        out.append(np.mean(each))
    return np.quantile(out, [0.05, 0.95], method="weibull")


@pytest.mark.parametrize("seed", [0, 1])
def test_with_every_image_the_difference_is_the_published_analysis(seed):
    a, b, y, places, _ = _world(seed)
    then = groups.two_way_bootstrap_by_group(a, b, y, K, places, B=200, seed=5)
    now = by_place.difference(a, b, y, places, np.ones(a.shape, bool), K, B=200, seed=5)
    for name in ("estimate", "ci_low", "ci_high"):
        assert now[name] == pytest.approx(then[name], abs=1e-12)
    assert then["ci_low"] < then["estimate"] < then["ci_high"]
    assert now["macro_f1_a"] == pytest.approx(protocol.macro_f1_rows(a, y, K).mean())
    assert now["macro_f1_b"] == pytest.approx(protocol.macro_f1_rows(b, y, K).mean())
    assert now["images_kept"] == {"least": 60, "mean": 60.0}


def test_each_set_is_scored_on_the_images_that_are_kept_for_it():
    a, b, y, places, rng = _world(2)
    kept = rng.random(a.shape) < np.array([0.8, 0.4, 0.9, 0.5, 0.7])[:, None]
    kept[0, y == 1] = False                                 # a class that a set has no image of
    kept[1, (y == 1) | (a[1] == 1) | (b[1] == 1)] = False   # one that its heads do not name either
    assert kept.sum(axis=1).argmin() == 1                   # neither the first set nor the last
    now = by_place.difference(a, b, y, places, kept, K, B=150, seed=3, alpha=0.1)
    one, two = ([protocol.macro_f1_rows(p[d, k], y[k], K)[0] for d, k in enumerate(kept)]
                for p in (a, b))
    assert now["estimate"] == pytest.approx(np.mean(one) - np.mean(two), abs=1e-12)
    low, high = _slowly(a, b, y, places, kept, 150, 3)
    assert (now["ci_low"], now["ci_high"]) == pytest.approx((low, high), abs=1e-12)
    assert now["images_kept"] == {"least": int(kept.sum(axis=1).min()),
                                  "mean": float(kept.sum(axis=1).mean())}


def _by_least_squares(heads, y, times):
    """The same coefficient from the whole table: a row for each set and image drawn, a column for
    each image and one for each set and class."""
    rows, out = [], []
    for d in range(len(heads.right)):
        for i, n in enumerate(times):
            for _ in range(int(n)):
                image, in_set = np.zeros(len(times)), np.zeros((len(heads.right), K))
                image[i] = in_set[d, y[i]] = 1
                rows.append([heads.seen[d, i], *image, *in_set.ravel()])
                out.append(heads.right[d, i])
    rows, out = (np.array(v, dtype=float) for v in (rows, out))
    return np.linalg.lstsq(rows, out, rcond=None)[0][0]


def _heads(rng, y, D, worth):
    """Heads that are right more often when a labelled image shows the place of the image, by
    ``worth``. They learn each class at its own pace, along a curve: a set with more labels of a
    class shows more of its places, and is right more often on all of it."""
    labels = rng.integers(1, 12, (D, K))
    seen = rng.random((D, len(y))) < (1 - 0.9 ** labels)[:, y]
    learned = np.array([0.6, 0.3, 0.05]) * (1 - np.exp(-labels / np.array([3.0, 6.0, 1.0])))
    chance = rng.uniform(0.0, 0.1, len(y)) + learned[:, y] + worth * seen
    return Heads(rng.random((D, len(y))) < chance, seen)


def test_the_worth_of_a_seen_place_is_that_of_the_least_squares():
    rng = np.random.default_rng(4)
    y, places = np.arange(12) % K, [f"p{i // 2}" for i in range(12)]
    heads, times = _heads(rng, y, 7, 0.3), rng.integers(0, 3, (4, 12))
    found = by_place._slope(heads, y, times)
    assert found == pytest.approx([_by_least_squares(heads, y, t) for t in times])
    whole = by_place.worth_of_a_seen_place(heads, y, places, B=20)
    assert whole["estimate"] == pytest.approx(_by_least_squares(heads, y, np.ones(12)))


def test_the_worth_of_a_seen_place_is_told_from_that_of_more_labels():
    """Twenty invented tests where a seen place is worth 0.25, and as many where it is worth
    nothing: the estimates are right on average, and the 95% intervals nearly always hold it."""
    found, by_set = {0.25: [], 0.0: []}, []
    for seed in range(20):
        rng = np.random.default_rng(seed)
        y, places = rng.integers(0, K, 300), rng.integers(0, 100, 300)
        heads, none = (_heads(rng, y, 40, worth) for worth in found)
        for worth, of in zip(found, (heads, none)):
            found[worth].append(by_place.worth_of_a_seen_place(of, y, places, B=200))
        # one constant for each set, whatever the class, would take labels for a place
        by_set.append(by_place._slope(none, np.zeros_like(y), np.ones((1, 300)))[0])
    for worth, of in found.items():
        assert np.mean([k["estimate"] for k in of]) == pytest.approx(worth, abs=0.006)
        assert sum(k["ci_low"] < worth < k["ci_high"] for k in of) >= 17
        assert all(0.01 < k["ci_high"] - k["ci_low"] < 0.06 for k in of)
    assert np.mean(by_set) > 0.025
    # one less the other, with the same draws
    less = by_place.worth_of_a_seen_place(heads, y, places, none, B=200)
    assert less["estimate"] == pytest.approx(found[0.25][-1]["estimate"]
                                             - found[0.0][-1]["estimate"])
    assert 0.2 < less["ci_low"] < less["estimate"] < less["ci_high"] < 0.3


def test_the_interval_of_the_worth_draws_the_places_alone():
    rng = np.random.default_rng(6)
    y, places = np.arange(40) % K, rng.integers(0, 15, 40)
    heads = _heads(rng, y, 9, 0.2)
    code, G = by_place._codes(places)
    again = [_by_least_squares(heads, y, times[code]) for times in by_place.drawn(9, G, 60, 3)[1]]
    of = by_place.worth_of_a_seen_place(heads, y, places, B=60, seed=3, alpha=0.1)
    assert (of["ci_low"], of["ci_high"]) == pytest.approx(
        np.quantile(again, [0.05, 0.95], method="weibull"))
    # less the worth to other heads, a replicate drawing the same places for both
    others = _heads(rng, y, 9, 0.0)
    less = [one - _by_least_squares(others, y, times[code])
            for one, times in zip(again, by_place.drawn(9, G, 60, 3)[1])]
    of = by_place.worth_of_a_seen_place(heads, y, places, others, B=60, seed=3, alpha=0.1)
    assert (of["ci_low"], of["ci_high"]) == pytest.approx(
        np.quantile(less, [0.05, 0.95], method="weibull"))


def test_a_replicate_without_an_image_to_compare_is_an_error():
    """Six images of six places, one of which a set shows: some replicates do not draw it."""
    seen = np.zeros((4, 6), bool)
    seen[0, 0] = True
    heads = Heads(np.arange(24).reshape(4, 6) % 3 > 0, seen)
    with pytest.raises(ValueError, match="a replicate has no value"):
        by_place.worth_of_a_seen_place(heads, np.zeros(6, int), list("abcdef"), B=50)


def test_the_sets_and_the_places_are_drawn_as_the_published_analysis_draws_them():
    sets, places = by_place.drawn(4, 7, 3, seed=9)
    rng = np.random.default_rng(9)
    for b in range(3):
        rows, picked = rng.integers(0, 4, 4), rng.integers(0, 7, 7)
        assert sets[b].tolist() == [np.sum(rows == d) for d in range(4)]
        assert places[b].tolist() == [np.sum(picked == g) for g in range(7)]
    code, G = by_place._codes(["b", "a", "b", "c"])         # by their first image, as the groups
    assert (code.tolist(), G) == ([0, 1, 0, 2], 3)


def test_what_a_labelled_set_shows_of_the_test_images():
    place = {"i1": "p", "i2": "p", "i3": "q", "t1": "p", "t2": "r", "t3": "q"}
    sets, test = [["i1", "i3"], ["i1", "i2"]], ["t1", "t2", "t3"]
    assert by_place.shows(sets, test, place).tolist() == [[True, False, True], [True, False, False]]
