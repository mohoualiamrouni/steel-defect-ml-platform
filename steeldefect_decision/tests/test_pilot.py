"""The pilot of H9: its pieces on numbers known by hand, and a small run on invented heads."""
import json
import math
from collections import Counter
from dataclasses import dataclass, replace
from typing import Tuple

import numpy as np
import pytest
from scipy import stats

import registered_run
from steeldefect_decision import inference, pilot, planning, regret, study, truth

K = len(truth.CLASSES)
pytestmark = pytest.mark.usefixtures("few_splits")


# -- the layouts and the gains ------------------------------------------------------------------

def test_no_two_studies_share_a_layout():
    used = [d for f in range(pilot.FOLDS) for d in pilot.dispositions(f, study.LAYOUTS)]
    used += [d for f in range(pilot.FOLDS) for n in range(pilot.DATASETS)
             for d in pilot.dataset_dispositions(f, n, study.LAYOUTS)]
    assert len(set(used)) == len(used) and min(used) > 0


def test_a_fold_is_studied_on_layouts_of_the_pool_and_with_h6_s_shares(folds, monkeypatch):
    monkeypatch.setattr(study, "read", lambda *given: given)
    fold = folds[2]
    of, subset, layouts, cost, alpha, warm, last = pilot.main_task(fold, 5.0, 0.1)
    assert of is fold and subset == "pool" and (cost, alpha) == (5.0, 0.1)
    assert layouts == pilot.dispositions(2, 200)
    assert warm == np.median(fold.temperatures[:, 1])               # the heads on 17 labels
    assert np.array_equal(last, study.shares())


def test_the_gain_and_the_loss_are_counted_from_the_first_champion(folds):
    fold, setting = folds[0], study.Setting()
    coils = study.flat(pilot.layouts(fold.images, setting, [1, 2]))
    model, area, chances = fold.world.model, fold.images.area, fold.world.chances
    known = study.first_and_last(fold)
    gain, loss = pilot.gains(coils, known, model, area, chances, setting)
    worth = {name: regret.values(coils, model.grade_chances(p, area, study.THRESHOLDS), chances,
                                 setting.constraints, setting.grid).expected
             for name, p in known.items()}
    assert gain == pytest.approx(worth["last"] - worth["first"]) and gain.mean() > 0
    assert loss == pytest.approx(worth["true"] - worth["first"]) and loss.mean() > gain.mean()


# -- reading a study ---------------------------------------------------------------------------

def test_the_folds_are_put_together():
    one = inference.ErrorOfMean(1.0, 0.04, 0.03, 0.02, 0.01, 19)
    two = inference.ErrorOfMean(3.0, 0.16, 0.0, 0.0, 0.0, 19)
    out = pilot.over_folds([{"gain": one, "coils": 10, "runs": [1, 2]},
                            {"gain": two, "coils": 20, "runs": [3, 4]}])
    assert out["gain"]["mean"] == 2.0
    assert out["gain"]["se"] == pytest.approx(math.sqrt(0.09 + 0.16) / 2)
    of_one = out["gain"]["folds"][0]
    assert (of_one["se_images"], of_one["se_noise"]) == pytest.approx((math.sqrt(0.03), 0.1))
    assert out["coils"] == {"mean": 15.0, "folds": [10, 20]}
    assert out["runs"] == {"folds": [[1, 2], [3, 4]]}


# -- the synthetic datasets --------------------------------------------------------------------

def test_a_loss_that_no_class_makes_has_no_share():
    gain, loss = np.array([[1.0, 2.0], [3.0, 2.0]]), np.array([[4.0, 4.0], [0.0, 0.0]])
    assert pilot.read_gains((gain, loss)) == {"gain": 2.0, "loss": 2.0, "share": 1.0}
    assert pilot.read_gains((gain, loss), 1) == {"gain": 1.5, "loss": 4.0, "share": 0.375}
    assert math.isnan(pilot.read_gains((gain, 0 * loss))["share"])


def test_the_units_of_a_synthetic_test_are_as_many_and_as_large_as_the_test_s(folds):
    images = folds[1].images
    unit, times = regret.units_of(images), 200
    of_unit, own = regret.class_of_units(unit, images.classes), np.bincount(unit)
    rng, held, drawn = np.random.default_rng(5), np.zeros(K), np.zeros(len(own))
    images_of_a_test, left_out, as_many = set(), set(), np.array([43, 22, 54, 34, 40, 15])
    for _ in range(times):
        units = pilot.units_like_the_test_s(images, rng)
        assert all(len(set(unit[rows])) == 1 for rows in units)
        of, size = unit[[rows[0] for rows in units]], np.array([len(rows) for rows in units])
        classes = of_unit[of]
        assert np.bincount(classes).tolist() == as_many.tolist()
        # in each class, no unit is given a smaller size than one that is smaller in the fold
        smaller = (classes[:, None] == classes) & (own[of][:, None] < own[of])
        assert smaller.any() and (size[:, None] <= size)[smaller].all()
        np.add.at(drawn, of, 1)
        for k, rows in zip(classes, units):
            assert len(rows) in pilot.TEST_UNITS[k]
            mine = np.flatnonzero(unit == unit[rows[0]])
            taken = [int((rows == i).sum()) for i in mine]
            assert max(taken) - min(taken) <= 1                 # all its images, as often as needed
            left_out.update([taken.index(0)] if 0 in taken else [])
            held[k] += len(rows)
        images_of_a_test.add(sum(map(len, units)))
    assert 0 in left_out and len(images_of_a_test) > 10         # its images and the sizes are drawn
    # sixty images a class, whatever the sizes of the fold's units, which are drawn alike
    assert held / times == pytest.approx([60] * K, rel=0.06)
    assert drawn == pytest.approx((times * as_many / np.bincount(of_unit))[of_unit], rel=0.35)


def _named(fold):
    """The fold, its heads' probabilities replaced by the run, the number of labels and the image
    that they are for."""
    heads = np.zeros(fold.heads.shape)
    for part, number in enumerate(np.ogrid[tuple(map(slice, fold.heads.shape[:3]))]):
        heads[..., part] = number
    return replace(fold, heads=heads)


def test_a_dataset_is_a_synthetic_test_placed_on_its_own_coils(folds, monkeypatch):
    seen = {}

    def gains(coils, known, model, area, chances, setting):
        seen.update(coils=coils, known=known, area=area, chances=chances, given=(model, setting))
        rng = np.random.default_rng(0)
        return rng.normal(2, 1, (len(coils), pilot.RUNS)), np.full((len(coils), pilot.RUNS), 4.0)

    monkeypatch.setattr(pilot, "gains", gains)
    monkeypatch.setattr(study, "LAYOUTS", 60)
    fold, setting = _named(folds[1]), study.Setting()
    first = pilot.dataset(fold, setting, 3)
    assert first["share"].mean == pytest.approx(first["gain"].mean / 4)
    assert seen["given"] == (fold.world.model, setting)
    # every array has a row for each image of the synthetic test, and the same image in a row
    known = seen["known"]
    of = known["first"][0, :, 2].astype(int)
    assert all((known[name][:, :, 2] == of).all() for name in ("first", "last"))
    images = fold.images.take(of)
    assert np.array_equal(known["true"][0], np.eye(K)[images.classes])
    assert np.array_equal(seen["area"], images.area)
    assert np.array_equal(seen["chances"], fold.world.chances[of])
    # each unit of the synthetic test is a unit of the coils, though two may have the same images
    held = {}
    for coil in seen["coils"]:
        for unit, row in zip(coil.unit, coil.defects):
            held.setdefault(unit, set()).add(row)
    assert sorted(row for rows in held.values() for row in rows) == list(range(len(of)))
    groups = [set(images.group[list(rows)]) for rows in held.values()]
    assert len(groups) == 208 and all(len(g) == 1 for g in groups)
    # a run's two champions are its own, the runs are drawn again, and the labels are H6's, dealt:
    # labels drawn with replacement have H6's numbers in one dataset in 170, the first one read here
    dealt = []
    for number, same in ((3, True), (4, False)):
        assert (pilot.dataset(fold, setting, number) == first) is same
        runs, last = seen["known"]["first"][:, 0], seen["known"]["last"][:, 0]
        assert (runs[:, 1] == 0).all() and np.array_equal(last[:, 0], runs[:, 0])
        assert len(set(runs[:, 0])) < pilot.RUNS
        dealt.append([study.BUDGETS[int(b)] for b in last[:, 1]])
        assert Counter(dealt[-1]) == Counter(study.LAST_LABELS)
    assert dealt[0] != dealt[1] and list(study.LAST_LABELS) not in dealt


def test_the_spread_of_z_is_the_error_s_own_when_it_is_right():
    rng = np.random.default_rng(0)
    errors = rng.uniform(0.5, 2, (3, 4000))
    estimates = np.array([[1.0], [5.0], [-2.0]]) + 1.3 * errors * rng.normal(0, 1, errors.shape)
    assert pilot.spread_of_z(estimates, errors) == pytest.approx(1.3, rel=0.03)
    # two datasets a fold: one degree of freedom each
    assert pilot.spread_of_z(np.array([[0.0, 2.0]]), np.ones((1, 2))) == pytest.approx(math.sqrt(2))


def test_the_calibration_counts_the_intervals_that_hold_their_fold_s_mean():
    def found(mean, se):
        return inference.ErrorOfMean(mean, 0.5 * se ** 2, 0.3 * se ** 2, 0.2 * se ** 2, 7.0, 19)

    read = pilot.calibration([[found(0.0, 1.0), found(4.0, 1.0)],
                              [found(10.0, 0.1), found(11.0, 1.0)]])
    # means 2 and 10.5; half-widths 2.09, 2.09, 0.21 and 2.09
    assert read["covered"] == 0.75 and read["datasets"] == 4
    assert read["mean_by_fold"] == [2.0, 10.5]
    assert read["sd"] == pytest.approx(math.sqrt((8 + 0.5) / 2))
    assert read["announced_se"] == pytest.approx(math.sqrt((3 + 0.01) / 4))
    assert read["announced_variance"] == pytest.approx(
        {"runs": 0.5 * 3.01 / 4, "images": 0.3 * 3.01 / 4, "layouts": 0.2 * 3.01 / 4, "noise": 7.0})
    assert read["inflation"] == read["sd_of_z"] > 1
    close = pilot.calibration([[found(0.0, 1.0), found(0.1, 1.0)]])
    assert close["sd_of_z"] < 1.0 == close["inflation"]


# -- the rules ---------------------------------------------------------------------------------

def test_the_power_is_that_of_the_student_interval():
    rng = np.random.default_rng(0)
    draws = rng.normal(0.0, 0.4 * math.sqrt(20), (40_000, 20))         # a standard error of 0.4
    means, errors = draws.mean(axis=1), draws.std(axis=1, ddof=1) / math.sqrt(20)
    for k, spread in ((1.0, 1.0), (1.3, 1.0), (1.0, 1.3), (1.3, 1.3)):
        lower = 1.0 + spread * means - k * stats.t.ppf(0.975, 19) * errors
        assert pilot.power(1.0, spread * 0.4, 0.4, k) == pytest.approx((lower > 0).mean(), abs=0.01)


def test_the_prediction_adds_its_four_parts():
    read = pilot.prediction({"mean_by_fold": [1.0, 2.0, 3.0], "sd": 0.3}, 0.2, 0.1)
    assert read["mean"] == 2.0
    assert read["sd"] == pytest.approx(math.sqrt(0.09 + 0.04 + 0.02))
    assert read["high"] - read["mean"] == pytest.approx(1.959964 * read["sd"])


def _found(spread=0.9, null=0.05, gain=2.0):
    def calibrated(mean):
        return {"sd_of_z": spread, "inflation": max(1.0, spread), "sd": 0.4, "announced_se": 0.5,
                "mean_by_fold": [mean] * 3}

    draw = [{"gain": {"folds": [gain + d, gain - d, gain]}, "share": {"folds": [0.7, 0.7, 0.7]}}
            for d in (-0.1, 0.1)]
    return {"datasets": {"alpha 1": {"gain": calibrated(gain), "share": calibrated(0.7)}},
            "studies": {"cost 10, alpha 1": {"gain": {"se": 0.3}, "share": {"se": 0.05}}},
            "resampled": draw, "equal_bases": {"gain": {"mean": null}}}


def test_the_rules():
    read = pilot.rules(_found())
    assert read["h9_can_be_registered"] and read["gain"]["inflation"] == 1.0
    # the draws of a fold differ by 0.2 in two folds of three: a variance of 0.02 in each
    assert read["gain"]["severity_model_sd"] == pytest.approx(math.sqrt(0.04 / 3))
    assert read["gain"]["power"] == pytest.approx(pilot.power(2.0, 0.4, 0.5, 1.0))
    assert read["gain"]["cautious_power"] == pytest.approx(pilot.power(1.7, 0.4, 0.5, 1.0))
    assert read["gain"]["expected_to_hold"]
    assert not pilot.rules(_found(gain=1.0))["gain"]["expected_to_hold"]
    wrong = pilot.rules(_found(spread=1.6))
    assert not wrong["formula_holds"] and not wrong["h9_can_be_registered"]
    assert wrong["gain"]["inflation"] == 1.6
    for null in (-0.3, 0.3):
        assert not pilot.rules(_found(null=null))["h9_can_be_registered"]


def test_each_prediction_adds_the_parts_of_its_own_quantity():
    read = pilot.rules(_found())
    assert read["gain"]["prediction"]["sd"] == pytest.approx(
        math.sqrt(0.4 ** 2 + 0.3 ** 2 + 2 * 0.04 / 3))
    assert read["share"]["prediction"]["sd"] == pytest.approx(math.sqrt(0.4 ** 2 + 0.05 ** 2))


# -- the controls ------------------------------------------------------------------------------

def test_the_other_orders_deal_the_same_bases():
    declared = [truth.sim.BASE_SEVERITY[c] for c in truth.CLASSES]
    orders = pilot.orders_of_bases()
    dealt = {tuple(o[c] for c in truth.CLASSES) for o in orders}
    assert len(dealt) == pilot.ORDERS == 50 and tuple(declared) not in dealt
    assert all(sorted(o) == sorted(declared) for o in dealt)
    assert orders == pilot.orders_of_bases()
    assert set(pilot.equal_bases().values()) == {np.mean(declared)}


def test_the_measured_defects_are_of_distinct_units(folds):
    taught = folds[0].taught
    few = pilot.measured(taught, 60, np.random.default_rng(1))
    assert len(few) == len(set(few.group)) == 60 and set(few.image_id) <= set(taught.image_id)


def test_a_resample_draws_whole_units(folds):
    taught = folds[0].taught
    again = pilot.resampled(taught, np.random.default_rng(1))
    size, count = Counter(taught.group), Counter(again.group)
    times = {g: count[g] / size[g] for g in count}
    assert all(t == int(t) for t in times.values())
    assert sum(times.values()) == len(size) and max(times.values()) > 1


def test_misread_areas_are_right_on_average():
    area = np.full(200_000, 0.1)
    read = pilot.misread(area, np.random.default_rng(0)) / area
    assert (read.mean(), read.std()) == pytest.approx((1.0, 0.4), rel=0.02)
    assert pilot.misread(np.full(1000, 0.9), np.random.default_rng(0)).max() == 1.0


def test_each_control_changes_what_it_says_and_nothing_else(folds, monkeypatch):
    """What each task gives to :func:`pilot.gains`: the severity model and the areas that the plans
    are made with, the chances that value them, and the setting."""
    fold, calls = folds[0], []
    monkeypatch.setattr(study, "SPLITS", (0,))
    monkeypatch.setattr(pilot, "gains", lambda coils, known, model, area, chances, setting: (
        calls.append((model.sha256, area, chances, setting)) or (0, 0)))

    def of(task, *arguments):
        calls.clear()
        task(fold, *arguments)
        return list(calls)

    ((declared, area, chances, setting),) = of(pilot.declared_task)
    assert declared == fold.world.model.sha256 and setting == study.Setting()
    assert np.array_equal(area, fold.images.area) and chances is fold.world.chances

    def rule(base):
        return fold.images.grade_chances(study.THRESHOLDS, base)

    ((model, area, chances, _),) = of(pilot.equal_task)
    assert model != declared and np.array_equal(chances, rule(pilot.equal_bases()))
    taught, stale = of(pilot.order_task, 3)
    assert taught[0] != declared == stale[0]
    assert np.array_equal(taught[2], rule(pilot.orders_of_bases()[3]))
    assert np.array_equal(stale[2], taught[2])
    for task, arguments in ((pilot.measured_task, (60, 0)), (pilot.resampled_task, (0,))):
        ((model, area, chances, _),) = of(task, *arguments)
        assert model != declared and np.array_equal(area, fold.images.area)
        assert chances is fold.world.chances
    for how in ("unknown", "misread"):
        ((model, area, chances, _),) = of(pilot.area_task, how)
        assert model != declared and (area != fold.images.area).mean() > 0.9
        assert chances is fold.world.chances                 # the true areas value the plans
        assert (len(set(area)) == 1) == (how == "unknown")
    for name, change in (("whole width", {"min_width": 10.0}), ("fine grid", {"grid": (200, 40)})):
        ((model, _, _, setting),) = of(pilot.shape_task, name)
        assert model == declared and setting == replace(study.Setting(), **change)


# -- the severity intervals --------------------------------------------------------------------

def test_the_coverage_of_a_fold_and_how_often_the_criterion_would_fail(folds, monkeypatch):
    held = {"drawn": np.array([[True, False], [True, True]]),
            "integrated": np.array([[0.9, 0.8], [0.7, 0.6]])}
    monkeypatch.setattr(study, "coverage", lambda of: {"first": held})
    monkeypatch.setattr(pilot, "criterion_fails", lambda chances, classes: chances[0])
    assert pilot.intervals(folds[0]) == {
        "first": {"drawn": 0.75, "integrated": pytest.approx(0.75),
                  "criterion_fails": pytest.approx(0.8)}}


def test_how_often_the_criterion_on_the_coverage_fails():
    chances, classes = np.full(12, 0.9), np.repeat(np.arange(K), 2)
    low, high = stats.binom.cdf([313, 334], 360, 0.9)       # 0.87 x 360 = 313.2, 0.93 x 360 = 334.8
    assert pilot.criterion_fails(chances, classes) == pytest.approx(low + 1 - high, abs=0.01)


# -- the whole pilot, in small -----------------------------------------------------------------

def test_every_task_runs_once_a_fold():
    tasks = pilot.tasks()
    assert len(set(tasks)) == len(tasks)
    of_fold = [sorted(map(str, ((t[0], *t[2:]) for t in tasks if t[1] == f))) for f in range(3)]
    assert of_fold[0] == of_fold[1] == of_fold[2]
    count = Counter(t[0] for t in tasks)
    assert count == {"main": 18, "dataset": 120, "declared": 3, "equal": 3, "order": 150,
                     "measured": 72, "resampled": 24, "area": 6, "shape": 6}


def _smaller(fold, per_class=4, runs=4):
    """The first units of each class of a fold, and its first runs."""
    unit = regret.units_of(fold.images)
    of_unit = regret.class_of_units(unit, fold.images.classes)
    kept = np.concatenate([np.flatnonzero(of_unit == k)[:per_class] for k in range(K)])
    mine = np.isin(unit, kept)
    return replace(fold, images=fold.images.take(mine), heads=fold.heads[:runs, :, mine],
                   temperatures=fold.temperatures[:runs],
                   world=replace(fold.world, chances=fold.world.chances[mine]))


def test_a_small_pilot_gives_every_item_of_the_plan(folds, monkeypatch):
    """Four runs, tests of four units a class, one split and a coarse grid. Forty layouts, for coils
    that tell 24 units apart: a layout of so few images has only two or three coils."""
    @dataclass(frozen=True)
    class Setting(study.Setting):
        grid: Tuple[int, int] = (40, 8)

    for module, changed in (
            (study, dict(LAYOUTS=40, COSTS=(20.0,), ALPHAS=(10.0,), SPLITS=(0,),
                         LAST_LABELS=(17, 6, 28, 50), Setting=Setting)),
            (pilot, dict(SIDE_LAYOUTS=2, GRID_LAYOUTS=1, ORDER_LAYOUTS=1, DATASETS=2,
                         SIDE_DATASETS=2, ORDERS=2, MEASURED=(60,), DRAWS=2,
                         TEST_UNITS=({1: 3, 2: 1},) * 6, FINE_GRID=(80, 16)))):
        for name, value in changed.items():
            monkeypatch.setattr(module, name, value)
    folds = [_smaller(f) for f in folds]
    pilot.give(folds)
    found = pilot.read({task: pilot.do(task) for task in pilot.tasks()}, folds)
    text = json.dumps(registered_run.finite(found), allow_nan=False)
    assert len(text) > 1000
    assert set(found["studies"]) == {"cost 10, alpha 1", "cost 20, alpha 1", "cost 10, alpha 10"}
    main = found["studies"]["cost 10, alpha 1"]
    assert set(main["policies"]) == {planning.POINT, planning.UPPER}
    assert main["gain"]["mean"] > 0 and 0 < main["share"]["mean"] < 1.2
    worth = {name: v["mean"] for name, v in main["worth"].items()}
    assert worth["6"] < worth["50"] and worth["unknown"] < worth["true"]
    assert len(found["orders"]["each"]) == 2 == found["orders"]["stale"]["gain"]["values"]
    assert len(found["measured"]["60"]) == 2
    at_17 = [fold.temperatures[:, 1] for fold in folds]
    assert found["warm_temperature"] == {"folds": [np.median(t) for t in at_17],
                                         "all": np.median(np.concatenate(at_17))}
    expected = found["rules"]["gain"]["prediction"]
    assert expected["low"] < expected["mean"] < expected["high"]
