"""What outside images are worth to a line: each figure against the words of the plan, written a
second time with loops, on small invented sets."""
import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression

from steeldefect_perception import outside
from steeldefect_perception.outside import D, Units

#: The units of each defect of a small line, and of two other sets.
LINE = {"rust": 26, D: 30, "ash": 41, "slag": 23}
OTHERS = {"one": {"pits": 12, D: 17, "patches": 21}, "two": {D: 9, "oil": 14, "holes": 8, "dents": 6}}
SIZE = 5


def _some(sizes, rng):
    """Defects that lie apart from each other, on coordinates of unequal sizes, off the centre."""
    lie = np.arange(1, SIZE + 1)
    return {name: 3 + lie * (rng.normal(size=SIZE) + rng.normal(size=(n, SIZE)))
            for name, n in sizes.items()}


@pytest.fixture(scope="module")
def world():
    rng = np.random.default_rng(3)
    line = {name: Units(v, np.arange(len(v)) // 2) for name, v in _some(LINE, rng).items()}
    others = {of: _some(sizes, rng) for of, sizes in OTHERS.items()}
    seen = {of: {name: outside.seen_from([v for c, v in its.items() if c != D])(vectors)
                 for name, vectors in its.items()} for of, its in others.items()}
    return line, others, seen


# -- the same figures by the words of the plan -----------------------------------------------------

def _frame(of):
    """The centre and the scale of a set, from its defects other than D, each weighing the same."""
    usual = [v for name, v in of.items() if name != D]
    centre = sum(sum(v) / len(v) for v in usual) / len(usual)
    around = sum(sum(((x - centre) ** 2).sum() for x in v) / len(v) for v in usual) / len(usual)
    return centre, (SIZE / around) ** 0.5


def _head(yes, no):
    """The least of |w|^2 / 2 + sum(s x loss), by a general method. ``yes``, ``no``: (image, s)."""
    X = np.array([x for x, _ in (*yes, *no)])
    s = np.array([s for _, s in (*yes, *no)])
    sign = np.r_[np.ones(len(yes)), -np.ones(len(no))]
    assert s.sum() == pytest.approx(1) and s[:len(yes)].sum() == pytest.approx(0.5)

    def objective(v):
        return v[:-1] @ v[:-1] / 2 + s @ np.logaddexp(0, -sign * (X @ v[:-1] + v[-1]))

    v = minimize(objective, np.zeros(SIZE + 1), method="BFGS", options={"gtol": 1e-9}).x
    return lambda x: x @ v[:-1] + v[-1]


def _figures(score, test):
    """The line of a head: ``score`` gives the score of a unit of the tested half by its defect and
    its number."""
    usual = [name for name in test if name != D]
    by = {name: [score(name, k) for k in range(len(test[name]))] for name in test}
    apart = np.mean([np.mean([(a > b) + (a == b) / 2 for a in by[D] for b in by[name]])
                     for name in usual])
    bars = sorted(x for name in usual for x in by[name])
    bar = next(x for x in bars
               if np.mean([np.mean([y > x for y in by[name]]) for name in usual]) <= 0.10 + 1e-12)
    return {"told apart": apart, **{name: np.mean([x > bar for x in by[name]]) for name in test}}


def by_words(teach, test, others, every):
    """What :func:`outside._one_half` gives when every run of its own labels is drawn."""
    usual = [name for name in teach if name != D]
    centre, scale = _frame(teach)
    here = {name: (v - centre) * scale for name, v in teach.items()}
    tested = {name: (v - centre) * scale for name, v in test.items()}
    there = {}
    for of, its in others.items():
        its_centre, its_scale = _frame(its)
        there[of] = {name: (v - its_centre) * its_scale for name, v in its.items()}

    def spread(sets):
        """Sets, then defects, then images: each image and its weight, for one answer."""
        return [(x, 0.5 / len(sets) / len(defects) / len(v))
                for defects in sets for v in defects for x in v]

    def head(yes, no):
        f = _head(spread(yes), spread(no))
        return _figures(lambda name, k: f(tested[name][k]), test)

    mine = [here[name] for name in usual]
    other = {of: [v for name, v in its.items() if name != D] for of, its in there.items()}
    named = [[its[D]] for its in there.values()]
    rows = {"outside": head(named, [mine, *other.values()])}
    for n in (1, 3):
        runs = [here[D][n * k:n * k + n] for k in range(len(here[D]) // n)]
        rows[f"own {n}"] = pd.DataFrame([head([[run]], [mine]) for run in runs]).mean().to_dict()
        if every and n == 3:
            rows["outside and own 3"] = pd.DataFrame(
                [head([*named, [run]], [mine, *other.values()]) for run in runs]).mean().to_dict()
    if every:
        for of, its in there.items():
            rows[f"{of} alone"] = head([[its[D]]], [mine, other[of]])
            for name in its:
                if name != D:
                    left = [[v for c, v in there[o].items() if c != D and (o, c) != (of, name)]
                            for o in there]
                    rows[f"{name} of {of}"] = head([[its[name]]], [mine, *left])

    X = np.vstack([teach[name] for name in usual])
    y = [name for name in usual for _ in teach[name]]
    middle, size = X.mean(axis=0), X.std(axis=0)
    sure = LogisticRegression(max_iter=5000).fit((X - middle) / size, y)
    unit = X / np.linalg.norm(X, axis=1, keepdims=True)
    alone = {
        "softmax": {name: 1 - sure.predict_proba((v - middle) / size).max(axis=1)
                    for name, v in test.items()},
        "nearest": {name: [min(np.linalg.norm(x / np.linalg.norm(x) - u) for u in unit) for x in v]
                    for name, v in test.items()}}

    def level(scores, name, k):
        x = scores[name][k]
        return np.mean([np.mean([(b < x) + (b == x) / 2 for b in scores[c]]) for c in usual])

    rows["no label"] = _figures(
        lambda name, k: sum(level(of, name, k) for of in alone.values()) / 2, test)
    for score, of in alone.items():
        rows[score] = _figures(lambda name, k, of=of: of[name][k], test)
    return pd.DataFrame(rows).T


@pytest.mark.parametrize("every", [False, True])
def test_a_half_gives_what_the_plan_says(world, every):
    line, others, seen = world
    first = {name: units.blocks % 2 == 0 for name, units in line.items()}
    teach = {name: units.vectors[first[name]] for name, units in line.items()}
    test = {name: units.vectors[~first[name]] for name, units in line.items()}
    found = outside._one_half(teach, test, seen, np.random.default_rng(0), (1, 3), 1000, every)
    expected = by_words(teach, test, others, every)
    assert set(found.index) == set(expected.index)
    assert found.index[0] == outside.OUTSIDE and outside.NO_LABEL in found.index
    expected = expected.loc[found.index, found.columns]
    np.testing.assert_allclose(found, expected, atol=1e-9)
    assert expected.to_numpy().std() > 0.1 and (expected[D] < 1).any()


# -- the heads -------------------------------------------------------------------------------------

def test_a_set_is_seen_from_its_usual_defects_each_weighing_the_same():
    few, many = np.random.default_rng(0).normal(size=(2, 90, SIZE)) * 4 + 7
    few = few[:3] - 5
    see = outside.seen_from([few, many])
    a, b = see(few), see(many)
    assert np.allclose((a.mean(axis=0) + b.mean(axis=0)) / 2, 0)
    assert ((a ** 2).sum(axis=1).mean() + (b ** 2).sum(axis=1).mean()) / 2 == pytest.approx(SIZE)
    ratio = (see(np.eye(SIZE)) - see(np.zeros((SIZE, SIZE))))
    assert np.allclose(ratio, np.eye(SIZE) * ratio[0, 0])                 # one scale for all


def test_neither_the_label_free_scores_nor_the_outside_head_read_the_lines_own_images(world):
    line, _, seen = world
    side = {name: units.blocks % 2 == 0 for name, units in line.items()}
    teach = {name: units.vectors[side[name]] for name, units in line.items()}
    test = {name: units.vectors[~side[name]] for name, units in line.items()}
    asked = seen, np.random.default_rng(0), (3,), 2, False
    before = outside._one_half(teach, test, *asked)
    after = outside._one_half({**teach, D: teach[D] + 100}, test, *asked)
    same = ["outside", "no label", "softmax", "nearest"]
    pd.testing.assert_frame_equal(before.loc[same], after.loc[same])
    assert not before.loc["own 3"].equals(after.loc["own 3"])


def test_a_tie_counts_half_and_the_bar_names_at_most_one_usual_unit_in_ten():
    names = np.array([D] * 4 + ["a"] * 10 + ["b"] * 2)
    scores = np.r_[[9, 5, 5, 1], np.arange(10), [5, 0]].astype(float)
    # a unit of a weighs 1/20, one of b 1/4: above 7 there are two of a, above 6 three
    assert outside.shares_named(scores, names) == {D: 0.25, "a": 0.2, "b": 0.0}
    of_a = np.mean([(x > y) + (x == y) / 2 for x in scores[:4] for y in scores[4:14]])
    of_b = np.mean([(x > y) + (x == y) / 2 for x in scores[:4] for y in scores[14:]])
    assert outside.told_apart(scores, names) == pytest.approx((of_a + of_b) / 2)
    assert outside.level(scores, names)[1] == pytest.approx((5.5 / 10 + 1.5 / 2) / 2)
    level = outside.level(np.zeros(16), names)
    assert np.allclose(level, 0.5) and outside.told_apart(np.zeros(16), names) == 0.5
    assert set(outside.shares_named(np.zeros(16), names).values()) == {0.0}


# -- the cuts --------------------------------------------------------------------------------------

def test_the_runs_of_labels_follow_each_other_and_share_no_unit():
    rng = np.random.default_rng(0)
    runs = outside.in_a_row(32, 3, 10, rng)
    units = [list(range(32))[run] for run in runs]
    assert len(runs) == 10 and all(b - a == 1 for of in units for a, b in zip(of, of[1:]))
    assert all(len(of) == 3 for of in units) and len({u for of in units for u in of}) == 30
    assert len(outside.in_a_row(32, 3, 4, rng)) == 4 and outside.in_a_row(2, 3, 4, rng) == []
    first = {outside.in_a_row(32, 3, 1, rng)[0].start for _ in range(200)}
    assert first == set(range(0, 30, 3))


def test_a_cut_splits_no_block_and_leaves_enough_on_each_side():
    line = {D: Units(np.zeros((40, 1)), np.repeat([5, 7, 9, 11], 10)),
            "a": Units(np.zeros((45, 1)), np.repeat([1, 2, 3], [30, 9, 6]))}
    rng, seen = np.random.default_rng(0), set()
    for _ in range(50):
        side = outside.halves(line, rng)
        for name, units in line.items():
            taken = set(units.blocks[side[name]])
            assert taken.isdisjoint(units.blocks[~side[name]])
            seen.add((name, *sorted(taken)))
    # one block of three is taken: the one of 30, since 9 and 6 leave too few
    assert {of for of in seen if of[0] == "a"} == {("a", 1)}
    assert len({of for of in seen if of[0] == D}) == 6
    with pytest.raises(outside.NoCut, match="no cut of 100 leaves 10 units"):
        outside.halves({**line, "a": Units(np.zeros((39, 1)), np.repeat([1, 2], [30, 9]))}, rng)


def _numbered():
    """A line whose vectors are the numbers of its units."""
    sizes = {D: 60, "a": 50, "b": 44}
    return {name: Units(1000.0 * k + np.arange(n)[:, None], np.arange(n) // 4)
            for k, (name, n) in enumerate(sizes.items())}


def test_each_half_teaches_while_the_other_is_tested(monkeypatch):
    line, seen = _numbered(), []

    def one_half(teach, test, outside_sets, rng, *asked):
        seen.append((teach, test, outside_sets, asked))
        return pd.DataFrame({"told apart": [float(len(seen))]}, index=["x"])

    monkeypatch.setattr(outside, "_one_half", one_half)
    found = outside.one_cut(line, "the sets", np.random.default_rng(0), (1, 2), 7, True)
    assert found.loc["x", "told apart"] == 1.5
    (teach, test, *asked), (then, tested, *too) = seen
    assert asked == too == ["the sets", ((1, 2), 7, True)]
    for name, units in line.items():
        assert (then[name] == test[name]).all() and (tested[name] == teach[name]).all()
        both = np.concatenate([teach[name], test[name]])
        assert sorted(both[:, 0]) == list(units.vectors[:, 0])
        assert not set(teach[name][:, 0] // 4) & set(test[name][:, 0] // 4)


def test_the_blocks_are_drawn_again_within_each_defect(monkeypatch):
    line, seen = _numbered(), []

    def one_cut(again, outside_sets, rng, own, draws):
        seen.append(again)
        if len(seen) % 2:
            raise outside.NoCut("drawn again")
        return outside_sets, own, draws

    monkeypatch.setattr(outside, "one_cut", one_cut)
    rng = np.random.default_rng(0)
    assert outside.drawn_again(line, "the sets", rng, (2,), 5) == ("the sets", (2,), 5)
    assert len(seen) == 2
    for _ in range(20):
        outside.drawn_again(line, "the sets", rng)
    times = {name: [] for name in line}
    for again in seen:
        assert list(again) == list(line)
        for name, units in again.items():
            of = {b: line[name].vectors[line[name].blocks == b, 0] for b in set(units.blocks)}
            copies = {b: (units.blocks == b).sum() / len(of[b]) for b in of}
            assert sum(copies.values()) == len(set(line[name].blocks))
            for b, n in copies.items():
                assert (units.vectors[units.blocks == b, 0] == np.tile(of[b], int(n))).all()
            times[name].append(max(copies.values()))
    assert all(max(of) >= 3 for of in times.values())
    assert not (seen[0][D].blocks[:12] == seen[1][D].blocks[:12]).all()


def test_an_error_of_a_head_is_not_a_cut_to_draw_again(monkeypatch, world):
    line, _, seen = world

    def one_cut(*_):
        raise ValueError("the head did not converge")

    monkeypatch.setattr(outside, "one_cut", one_cut)
    with pytest.raises(ValueError, match="did not converge"):
        outside.drawn_again(line, seen, np.random.default_rng(0))
