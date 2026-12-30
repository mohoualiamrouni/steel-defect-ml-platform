"""A class of defect that appears with a new campaign (``steeldefect_loop/appearance.py``): the coils
against the simulator's own, the check against the platform's job, and the next labels."""
import json

import numpy as np
import pytest

from steeldefect_loop import appearance, selection
from steeldefect_monitoring.tests.drift_line import MODEL, write_line
from steeldefect_platform.contract import DRIFT_TABLE
from steeldefect_platform.storage import SQLiteStore
from steeldefect_simulator import coils

CLASSES = ("crazing", "patches", "scratches")


@pytest.fixture(scope="module")
def images():
    """240 images of three classes, in places of 1 to 4 images; one of each
    class but the first holds an image of another class."""
    rng = np.random.default_rng(3)
    names, groups, unit = [], [], 0
    for c in CLASSES:
        while names.count(c) < 80:
            size = min(int(rng.integers(1, 5)), 80 - names.count(c))
            names += [c] * size
            groups += [f"u{unit:03d}"] * size
            unit += 1
    names, groups = np.array(names), np.array(groups)
    for c in CLASSES[1:]:
        big = next(g for g in np.unique(groups[names == c]) if (groups == g).sum() >= 3)
        names[np.flatnonzero(groups == big)[0]] = CLASSES[0]
    order = rng.permutation(len(names))
    return names[order], groups[order]


def simulated(names, groups, disposition):
    """The simulator's own layout of these images, and the generator that filled its coils."""
    placed = coils.layout([str(i) for i in range(len(names))], names, groups, "pool", 1.0,
                          np.zeros(len(names)), disposition=disposition, classes=CLASSES)
    keys = (coils.SUBSET_CODES["pool"], disposition, coils._alpha_key(1.0))
    return ([np.array(sorted(map(int, c["image_ids"]))) for c in placed["coils"]],
            coils._rng(coils.SEED, coils._LAYOUT, *keys))


def whole_units(names, groups):
    """The units as the simulator counts them, their images of another class included."""
    found = [[] for _ in CLASSES]
    for g in np.unique(groups):
        rows = np.flatnonzero(groups == g)
        found[int(np.argmax([(names[rows] == c).sum() for c in CLASSES]))].append(rows)
    return found


# -- the coils ---------------------------------------------------------------------------------

def test_a_unit_counts_under_its_class_and_leaves_the_others_images(images):
    names, groups = images
    units = appearance.units_by_class(names, groups, CLASSES)
    whole = whole_units(names, groups)
    assert [len(u) for u in units] == [len(u) for u in whole]
    for k, c in enumerate(CLASSES):
        assert (names[np.concatenate(units[k])] == c).all()
        for mine, its in zip(units[k], whole[k]):
            assert set(mine) == {r for r in its if names[r] == c}
    assert sum(len(np.concatenate(u)) for u in units) == len(names) - 2


@pytest.mark.parametrize("disposition", range(4))
def test_a_coil_is_filled_as_the_simulator_fills_its_first_one(images, disposition):
    names, groups = images
    its, rng = simulated(names, groups, disposition)
    [mine] = appearance.filled(whole_units(names, groups), 1, rng)
    assert sorted(mine) == its[0].tolist() and len(mine) >= coils.IMAGES_PER_COIL


def test_the_coils_of_a_campaign_are_drawn_apart_from_each_other(images):
    names, groups = images
    found = appearance.filled(whole_units(names, groups), 60, np.random.default_rng(1))
    assert all(len(set(c)) == len(c) >= coils.IMAGES_PER_COIL for c in found)
    # 60 coils of 20 images and more from 240 images: a unit serves on several
    assert len(np.unique(np.concatenate(found))) < sum(map(len, found)) / 4


@pytest.mark.parametrize("disposition", range(3))
def test_a_pool_placed_once_is_the_simulator_s_layout_cut_in_two_at_random(images, disposition):
    names, groups = images
    its, rng = simulated(names, groups, disposition)
    first, second = appearance.once(whole_units(names, groups), rng)
    assert sorted(sorted(c) for c in first + second) == sorted(c.tolist() for c in its)
    assert 0 <= len(second) - len(first) <= 1
    place = {tuple(c.tolist()): q for q, c in enumerate(its)}
    halves = [[place[tuple(sorted(c.tolist()))] for c in half] for half in (first, second)]
    assert max(halves[0]) > min(halves[1])            # not the first coils against the last


# -- the new class -----------------------------------------------------------------------------

@pytest.mark.parametrize("share", [0.05, 0.1, 0.2, 0.3])
def test_the_new_class_makes_up_its_share_of_the_images(share):
    known = [np.arange(q * 20, (q + 1) * 20) for q in range(9)]
    units = [np.arange(1000 + 100 * u, 1000 + 100 * u + size)
             for u, size in enumerate([1, 2, 1, 9, 1, 3, 1, 1, 60, 1] * 4)]
    rng = np.random.default_rng(2)
    order = rng.integers(0, len(units), 400)
    where = appearance.places(len(known), len(order), rng, "spread")
    found = appearance.with_new_class(known, units, order, where, share)
    new = np.concatenate(found) >= 1000
    assert new.sum() == round(share / (1 - share) * 180)
    assert new.mean() == pytest.approx(share, abs=0.003)
    for q, (before, after) in enumerate(zip(known, found)):
        assert after[:len(before)].tolist() == before.tolist()
        added = after[len(before):]
        assert (added >= 1000).all() and len(set(added)) == len(added)
        # the units added are whole, and drawn for this coil
        for u in np.unique(added // 100) - 10:
            assert set(units[u]) <= set(added) and u in order[where == q]


def test_too_few_units_of_the_new_class_are_refused():
    known = [np.arange(20), np.arange(20, 40)]
    units = [np.array([50]), np.array([51])]
    with pytest.raises(ValueError, match="2 images of the new class, 10 are wanted"):
        appearance.with_new_class(known, units, [0, 1], [0, 1], 0.2)
    # the same unit drawn again for the same coil does not count twice
    with pytest.raises(ValueError, match="3 images of the new class, 10 are wanted"):
        appearance.with_new_class(known, units, [0, 1, 0, 1, 0], [0, 1, 0, 1, 1], 0.2)


def test_an_order_that_cannot_give_the_images_wanted_is_drawn_again():
    units = [np.arange(3), np.arange(4), np.arange(5)]
    orders = {tuple(appearance.fitting(units, 7, np.random.default_rng(s))) for s in range(40)}
    # 3 + 4 make 7; from 5, nothing more fits
    assert orders == {(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0)}
    with pytest.raises(ValueError, match="no order of the 3 units gives 6 images"):
        appearance.fitting(units, 6, np.random.default_rng(0), tries=50)


def test_a_class_that_comes_in_a_run_is_on_a_quarter_of_the_coils():
    rng = np.random.default_rng(5)
    run = [set(appearance.places(20, 400, rng, "in a run")) for _ in range(30)]
    assert {len(of) for of in run} == {5} and len(set.union(*run)) == 20
    assert len(set(appearance.places(20, 400, rng, "spread"))) == 20
    assert set(appearance.places(3, 50, rng, "in a run")) < {0, 1, 2}


# -- the check ---------------------------------------------------------------------------------

@pytest.mark.parametrize("shift", [0.0, 0.8])
def test_the_check_is_the_platform_s(tmp_path, shift):
    store = SQLiteStore(tmp_path)
    sizes = {"Q1": [6, 5, 7, 9, 6, 6, 4, 8, 6, 5, 6, 7], "Q2": [4, 6, 8, 6, 6, 9, 7, 6, 5, 6]}
    names = write_line(store, sizes, seed=1, shift={"Q2": shift})
    appearance.JOB.main(store, "Q1", "Q2", "run")
    [row] = store.query(f"SELECT * FROM {DRIFT_TABLE}").to_dict("records")
    ids = [f"{coil}-s{k}" for c in ("Q1", "Q2") for coil, n in zip(names[c], sizes[c])
           for k in range(n)]
    X = store.read_embeddings(MODEL, ids)[1]
    of_coil = np.split(np.arange(len(ids)), np.cumsum(sizes["Q1"] + sizes["Q2"])[:-1])
    seed = json.loads(row["job_json"])["seed"]
    assert appearance.p_value(X, of_coil[:12], of_coil[12:], seed) == row["p_value"]
    assert appearance.p_value(X, of_coil[:12], of_coil[12:], seed + 1) != row["p_value"]


# -- the next labels ---------------------------------------------------------------------------

def _blobs(rng, classes):
    return rng.normal(0, 1, (len(classes), 6)) + 9 * np.eye(6)[classes]


def test_the_first_labels_are_one_of_each_class_of_the_first_campaign():
    classes = np.array([0, 1, 2] * 40 + [3] * 25)
    seen = {tuple(appearance.initial(classes, np.arange(120), np.random.default_rng(s)))
            for s in range(5)}
    assert len(seen) > 1
    for labels in seen:
        assert sorted(classes[list(labels)]) == [0, 1, 2] and max(labels) < 120


def test_the_next_labels_come_from_where_each_way_looks():
    """Three known classes, 40 images each in the first campaign and 30 in the second, where 25 of
    a fourth one come in."""
    rng = np.random.default_rng(8)
    classes = np.array([0, 1, 2] * 40 + [0, 1, 2] * 30 + [3] * 25)
    X, first, second = _blobs(rng, classes), np.arange(120), rng.permutation(np.arange(120, 235))
    labels = appearance.initial(classes, first, np.random.default_rng(1))
    found = appearance.next_labels(X, first, second, labels, 4, np.random.default_rng(2))
    assert tuple(found) == appearance.WAYS
    again = appearance.next_labels(X, first, second, labels, 4, np.random.default_rng(3))
    for way, rows in found.items():
        assert len(set(rows)) == appearance.BATCH and not set(rows) & set(labels)
        assert max(rows) >= 120 and (min(rows) >= 120) == way.endswith("_new")
        assert (set(rows) == set(again[way])) == way.startswith("typiclust")     # or it is a draw
    # the loop's own rules, on the rows in their order: told of the labels, but after an alarm
    for name, rows, told in (("typiclust", np.arange(235), labels),
                             ("typiclust_new", np.arange(120, 235), [])):
        again, _ = selection.typiclust(X[rows], np.isin(rows, told), appearance.BATCH, 4, 2)
        assert found[name].tolist() == rows[again].tolist()
    assert (classes[found["typiclust_new"]] == 3).any()


# -- the cases, the tasks and what the run reports ---------------------------------------------

@pytest.fixture(scope="module")
def pool(images):
    names, groups = images
    classes = np.array([CLASSES.index(c) for c in names])
    return appearance.Pool(_blobs(np.random.default_rng(0), classes), classes,
                           tuple(appearance.units_by_class(names, groups, CLASSES)))


@pytest.fixture
def seen(monkeypatch):
    """The campaigns that the check is given, in place of its p-value (their number)."""
    given = []

    def p_value(X, first, second, seed):
        given.append((first, second, seed))
        return len(given) / 100

    monkeypatch.setattr(appearance, "p_value", p_value)
    return given


def test_every_case_has_a_stream_of_its_own(pool, monkeypatch):
    class Asked(Exception):
        pass

    def rng(*keys):
        raise Asked(keys)

    monkeypatch.setattr(appearance, "_rng", rng)
    given = []
    for kind, *of, block in appearance.tasks(6):
        case_of = {"alarms": appearance.alarms_case, "labels": appearance.labels_case}[kind]
        for case in range(block * appearance.BLOCK, (block + 1) * appearance.BLOCK):
            with pytest.raises(Asked) as asked:
                case_of(pool, *of, case)
            given.append(asked.value.args[0])
    assert len(set(given)) == len(given) == 4 * 6 * 50


def test_the_cells_of_a_case_differ_by_the_new_class_s_images_alone(pool, seen, monkeypatch):
    added_as, with_new_class = [], appearance.with_new_class

    def kept(coils, units, order, where, share):
        added_as.append((list(order), list(where), share))
        return with_new_class(coils, units, order, where, share)

    monkeypatch.setattr(appearance, "with_new_class", kept)
    out = appearance.alarms_case(pool, 12, 1, 0)
    assert out == {"none": 0.01, "spread": [0.02, 0.03, 0.04, 0.05],
                   "in a run": [0.06, 0.07, 0.08, 0.09]}
    first, second, _ = seen[0]
    assert len(first) == len(second) == 12 and len({seed for *_, seed in seen}) == 9
    assert [c.tolist() for c in first] != [c.tolist() for c in second]       # two draws of one law
    assert (pool.classes[np.concatenate(first + second)] != 1).all()
    for j, (reference, current, _) in enumerate(seen[1:]):
        assert all(a is b for a, b in zip(reference, first))
        assert all(c[:len(k)].tolist() == k.tolist() for c, k in zip(current, second))
        added = [c[len(k):] for c, k in zip(current, second)]
        assert (pool.classes[np.concatenate(added)] == 1).all()
        share = appearance.SHARES[j % 4]
        assert (pool.classes[np.concatenate(current)] == 1).mean() == pytest.approx(share, abs=.003)
        assert sum(len(a) > 0 for a in added) <= (12 if j < 4 else 3)
    # the units come in one order, each on one coil, whatever the share
    assert [share for *_, share in added_as] == [*appearance.SHARES] * 2
    assert all(order == added_as[0][0] for order, *_ in added_as)
    assert all(where == added_as[j // 4 * 4][1] for j, (_, where, _) in enumerate(added_as))
    # they are drawn with replacement, again for each case
    order, n_units = added_as[0][0], len(pool.units[1])
    assert len(set(order[:n_units])) < n_units <= len(order) and max(order) == n_units - 1
    again = appearance.alarms_case(pool, 12, 1, 1)
    assert again["none"] == 0.10 and seen[9][0][0].tolist() != first[0].tolist()
    assert added_as[8][0][:20] != order[:20]


def test_the_next_labels_are_counted_on_a_pool_placed_once(pool, seen, monkeypatch):
    asked, batches, next_labels = [], [], appearance.next_labels

    def kept(X, first, second, labels, seed, rng):
        asked.append((first, second, labels, seed))
        batches.append(next_labels(X, first, second, labels, seed, rng))
        return batches[-1]

    monkeypatch.setattr(appearance, "next_labels", kept)
    out = appearance.labels_case(pool, 2, 0)
    assert out["spread"] == [0.01, 0.03, 0.05] and out["in a run"] == [0.02, 0.04, 0.06]
    assert [len(out[name]) for name in appearance.HELD] == [3, 3]
    for j, (first, second, labels, seed) in enumerate(asked):
        every = np.concatenate([first, second])
        assert len(set(every)) == len(every)                     # each image once
        assert (pool.classes[first] != 2).all()
        share = appearance.LABEL_SHARES[j // 2]
        assert (pool.classes[second] == 2).mean() == pytest.approx(share, abs=0.006)
        assert len(labels) == (2 if j % 2 == 0 else 2 + appearance.BATCH)
        assert set(labels) <= set(first) and seed == asked[0][3]
        assert out[appearance.HELD[j % 2]][j // 2] == {
            way: (pool.classes[batches[j][way]] == 2).sum() for way in appearance.WAYS}
    assert max(max(batch.values()) for name in appearance.HELD for batch in out[name]) > 1
    # one batch more is TypiClust's, in the first campaign
    first, _, labels, seed = asked[0]
    more = [*labels, *appearance.picked(pool.X, first, labels, seed, 1)]
    assert all(asked[j][2].tolist() == more for j in (1, 3, 5))
    # the check compares the campaigns whose images are searched, the same in both placements
    assert len({seed for *_, seed in seen}) == len(seen) == 6
    for j, (reference, current, _) in enumerate(seen):
        assert np.concatenate(reference).tolist() == first.tolist()
        assert sorted(np.concatenate(current)) == sorted(asked[j // 2 * 2][1])
    marked = [sum((pool.classes[c] == 2).any() for c in current) for _, current, _ in seen]
    assert marked[1::2] == [1, 1, 1] and max(marked[::2]) > 1    # a run: a quarter of 4 coils


def test_every_case_is_done_once(pool, monkeypatch):
    tasks = appearance.tasks(6)
    assert len(set(tasks)) == len(tasks) == 4 * 6 * 5
    monkeypatch.setattr(appearance, "alarms_case", lambda *given: given)
    monkeypatch.setattr(appearance, "labels_case", lambda *given: given)
    appearance.give(pool)
    done = [case for task in tasks for case in appearance.do(task)]
    assert all(given is pool for given, *_ in done)
    assert sorted(c[1:] for c in done if len(c) == 4) == [
        (n, k, c) for n in appearance.SIZES for k in range(6) for c in range(50)]
    assert sorted(c[1:] for c in done if len(c) == 3) == [(k, c) for k in range(6)
                                                          for c in range(50)]


def test_a_count_with_its_exact_interval():
    hits = np.zeros((2, 10), bool)
    hits[0, :3] = True
    found = appearance.counted(hits, ("a", "b"))
    assert (found["cases"], found["count"], found["share"]) == (20, 3, 0.15)
    assert found["by_class"] == {"a": 3, "b": 0}
    assert (found["low"], found["high"]) == pytest.approx((0.0321, 0.3789), abs=1e-4)
    assert appearance.counted(np.zeros((1, 5)), ("a",))["low"] == 0.0
    assert appearance.counted(np.ones((1, 5)), ("a",))["high"] == 1.0


def _invented(size=50, alarms=28):
    """Cases of two classes. Without a new class the check alarms for the first cases of the first
    one: as many as ``alarms`` with ``size`` coils a side, 15 with the other sizes. At a share, it
    alarms for the cases below ten times the number of the share. TypiClust sees the class from the
    second share on; among the new campaign's images, from the first one on, but for the first five
    cases."""
    found = {}
    for task in appearance.tasks(2):
        kind, *of, new, block = task
        rows = []
        for c in range(block * 10, block * 10 + 10):
            p = [0.05 if c < 10 * (j + 1) else 0.0505 for j in range(4)]
            if kind == "alarms":
                none = 0.05 if new == 0 and c < (alarms if of == [size] else 15) else 0.9
                rows.append({"none": none, "spread": p, "in a run": [0.9] * 4})
            else:
                batch = [{"typiclust": 0, "uniform": c % 2, "typiclust_new": int(c >= 5),
                          "uniform_new": 0},
                         *[{"typiclust": 3, "uniform": 0, "typiclust_new": 5,
                            "uniform_new": 2}] * 2]
                rows.append({"spread": p[:3], "in a run": [0.9] * 3, "the first labels": batch,
                             "one more batch": batch[::-1]})
        found[task] = rows
    return found


def test_what_the_run_reports():
    out = appearance.read(_invented(), ("a", "b"))
    assert out["alarms"]["50"]["none"]["count"] == 28 and out["control"]["passed"]
    assert out["alarms"]["50"]["none"]["by_class"] == {"a": 28, "b": 0}
    assert out["control"]["alarms"] == {"20": 15, "50": 28, "100": 15}
    assert [out["alarms"]["100"]["spread"][s]["count"] for s in ("0.05", "0.1", "0.2", "0.3")] \
        == [20, 40, 60, 80]
    assert out["alarms"]["20"]["in a run"]["0.3"]["count"] == 0
    first, more = (out["next_labels"][name] for name in appearance.HELD)
    assert first["0.05"]["typiclust"]["count"] == 0 and first["0.05"]["typiclust"]["images"] == 0
    assert first["0.1"]["typiclust"]["count"] == 100
    assert first["0.1"]["typiclust_new"]["images"] == 5
    assert first["0.05"]["uniform"]["count"] == 50 and more["0.05"]["typiclust"]["count"] == 100
    assert first["0.05"]["uniform"]["images"] == 0.5             # over every batch, not the hits
    assert first["0.05"]["uniform_new"]["count"] == 0 and first["0.1"]["uniform_new"]["images"] == 2
    # the check alarms in 20 of the 100 cases where the loop's batch misses the class; in 10 of
    # them the batch picked in the new campaign misses it too
    missed, found = "typiclust_misses_and_the_check_alarms", "and_typiclust_new_holds_it"
    assert [first["0.05"][k]["spread"]["count"] for k in (missed, found)] == [20, 10]
    assert [first["0.05"][k]["in a run"]["count"] for k in (missed, found)] == [0, 0]
    assert [first["0.1"][k]["spread"]["count"] for k in (missed, found)] == [0, 0]
    assert [more["0.2"][k]["spread"]["count"] for k in (missed, found)] == [60, 50]
    # what an alarm could bring at most: the misses that the new campaign's batch makes good, in
    # all the cases but the first five of each class
    without = "typiclust_misses_and_typiclust_new_holds_it"
    assert [c[without]["count"] for c in (first["0.05"], first["0.1"], more["0.2"])] == [90, 0, 90]
    assert out["alarms_of_the_label_cases"]["spread"]["0.2"]["count"] == 60
    json.dumps(out, allow_nan=False)


@pytest.mark.parametrize("size", appearance.SIZES)
@pytest.mark.parametrize("alarms, passed", [(0, False), (4, False), (5, True), (28, True),
                                            (29, False)])
def test_at_any_size_too_few_or_too_many_alarms_without_a_new_class_void_the_run(size, alarms,
                                                                                 passed):
    assert appearance.read(_invented(size, alarms), ("a", "b"))["control"]["passed"] is passed
