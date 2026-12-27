"""The severity model: its splits, the chance of each grade, and the classes it is asked for."""
import copy
import dataclasses

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

pytest.importorskip("xgboost")

from datamining.cutting.constraints import CuttingConstraints, severity_grades  # noqa: E402
from steeldefect_decision import severity, truth  # noqa: E402
from steeldefect_simulator import coils as sim  # noqa: E402
from steeldefect_simulator import manifest  # noqa: E402

THRESHOLDS = CuttingConstraints().quality_thresholds
CLASSES = tuple(sorted(sim.BASE_SEVERITY))


class _Regression:
    """A regression whose median is the class's position times 0.1 plus the area, and a shift."""

    def __init__(self, shift=0.0):
        self.shift = shift

    def predict_mean(self, X):
        return X[:, :-1].argmax(axis=1) * 0.1 + X[:, -1] + self.shift

    def predict_interval(self, X):
        return self.predict_mean(X) - 0.05, self.predict_mean(X) + 0.05


def _model(errors, *shifts):
    """A model of three classes, one split per shift (default: one split, no shift)."""
    errors = np.sort(np.asarray(errors, dtype=float))
    return severity.SeverityModel(tuple("abc"), tuple(
        severity.Split(_Regression(shift), errors) for shift in shifts or (0.0,)))


@pytest.fixture(scope="module")
def defects():
    """Defects drawn by the simulator's rule: class, area, severity, near-duplicate group."""
    rng = np.random.default_rng(5)
    n = 600
    classes, area = rng.integers(0, 6, n), rng.uniform(0.05, 0.9, n)
    draws = sim.severity_draws(n, seed=5)
    true = sim.severity_rule([CLASSES[k] for k in classes], area, draws["noise"],
                             draws["outlier"])
    return classes, area, true, rng.integers(0, 250, n)


@pytest.fixture(scope="module")
def fitted(defects):
    return severity.fit(*defects, CLASSES)


def test_the_chance_of_a_grade_is_the_share_of_the_errors_that_lead_to_it():
    model = _model([-0.1, 0.0, 0.0, 0.16])
    # class a, area 0.15: median 0.15; severities 0.05, 0.15, 0.15, 0.31: three A, one B
    # class b: median 0.25; severities 0.15, 0.25, 0.25, 0.41: one A, two B, one C
    # class c: median 0.35; severities 0.25, 0.35, 0.35, 0.51: three B, one C
    given = model.grades_given_class([0.15], THRESHOLDS)[0]
    assert given.tolist() == [[0.75, 0.25, 0, 0], [0.25, 0.5, 0.25, 0], [0, 0.75, 0.25, 0]]


def test_a_severity_on_a_threshold_is_of_the_worse_grade():
    model = _model([0.0])
    on = model.grades_given_class([0.5], (0.2, 0.5, 0.6))[0, 0]
    assert on.tolist() == np.eye(4)[severity_grades([0.5], (0.2, 0.5, 0.6))[0]].tolist()


def test_the_chances_are_the_mean_of_the_splits():
    errors, area = [-0.1, 0.0, 0.0, 0.15], [0.05, 0.15, 0.3, 0.42]
    of_split = [_model(errors, shift).grades_given_class(area, THRESHOLDS) for shift in (0.0, 0.2)]
    assert np.abs(of_split[0] - of_split[1]).max() > 0.5
    both = _model(errors, 0.0, 0.2).grades_given_class(area, THRESHOLDS)
    assert both.shape == (4, 3, 4) and np.allclose(both, np.mean(of_split, axis=0))


def test_a_severity_out_of_the_interval_is_missed_by_most_splits():
    shifts = np.random.default_rng(2).normal(0, 0.1, 7)
    median, low, high = _model([0.0], *shifts).severity([0, 1, 2], [0.3, 0.3, 0.3])
    assert np.allclose(median, [0.3, 0.4, 0.5] + np.median(shifts))
    assert np.allclose(low, median - 0.05) and np.allclose(high, median + 0.05)
    for true in np.linspace(0.0, 0.8, 161):
        covering = (np.abs(true - 0.3 - shifts) <= 0.05).sum()
        assert covering <= 3 or low[0] <= true <= high[0]


def test_a_head_mixes_the_classes_by_its_probabilities():
    model = _model([-0.1, 0.0, 0.0, 0.15])
    given = model.grades_given_class([0.15, 0.3], THRESHOLDS)
    p = np.array([[[1.0, 0, 0], [0, 0, 1.0]], [[0.5, 0.25, 0.25], [0.2, 0.3, 0.5]]])
    mixed = model.grade_chances(p, [0.15, 0.3], THRESHOLDS)
    assert mixed.shape == (2, 2, 4)
    assert mixed[0, 0].tolist() == given[0, 0].tolist()
    assert mixed[0, 1].tolist() == given[1, 2].tolist()
    by_hand = 0.2 * given[1, 0] + 0.3 * given[1, 1] + 0.5 * given[1, 2]
    assert mixed[1, 1] == pytest.approx(by_hand)
    # probabilities stored with a few decimals: the chances still sum to one, as a planner asks
    rounded = model.grade_chances(p[1] * [1.0, 1.0002, 1.0], [0.15, 0.3], THRESHOLDS)
    assert np.abs(rounded.sum(axis=-1) - 1).max() < 1e-12


@pytest.mark.parametrize("p, message", [
    (np.full((2, 3), 1 / 3), "for 1 defects"), ([[0.5, 0.3, 0.1]], "sum to 1"),
    ([[1.2, -0.2, 0.0]], "not negative")])
def test_class_probabilities_that_are_not_are_refused(p, message):
    with pytest.raises(ValueError, match=message):
        _model([0.0]).grade_chances(p, [0.15], THRESHOLDS)


def test_one_class_one_area_one_severity_and_one_group_per_defect(defects):
    classes, area, true, groups = defects
    with pytest.raises(ValueError, match="per defect are needed"):
        severity.fit(classes, area[1:], true, groups, CLASSES, [0])


def test_a_near_duplicate_group_is_fitted_or_calibrates_never_both():
    groups = np.repeat(np.arange(50), 3)
    held = severity.calibration_groups(groups, seed=1)
    assert len(held) == 20 and held < set(range(50))
    assert held != severity.calibration_groups(groups, seed=2)
    with pytest.raises(ValueError, match="cannot be shared"):
        severity.calibration_groups([4, 4, 4], seed=1)


def test_each_split_s_errors_come_from_its_calibration_groups_only(defects, fitted):
    classes, area, true, groups = defects
    assert len(fitted.splits) == len(severity.SPLIT_SEEDS) == 11
    for seed, split in zip(severity.SPLIT_SEEDS, fitted.splits):
        held = np.isin(groups, list(severity.calibration_groups(groups, seed)))
        assert split.regression.random_state == seed
        X = severity.features(classes[held], area[held], 6)
        errors = true[held] - split.regression.predict_mean(X)
        assert np.sort(errors) == pytest.approx(split.errors)
        # split conformal: at least 90% of the calibration defects are in their interval, one of
        # them on its very end, to a rounding
        assert split.regression.empirical_coverage(X, true[held]) >= 0.9 - 1 / held.sum()


def test_the_chances_are_near_the_simulator_s_own(fitted):
    """Defects of each class, at three areas: the shares of the grades that the rule draws."""
    k, area = np.repeat(np.arange(6), 3), np.tile([0.2, 0.45, 0.7], 6)
    n = 20_000
    draws = sim.severity_draws(n, seed=9)
    drawn = np.array([severity_grades(sim.severity_rule(
        [CLASSES[c]] * n, np.full(n, a), draws["noise"], draws["outlier"]), THRESHOLDS)
        for c, a in zip(k, area)])
    rule = (drawn[..., None] == np.arange(4)).mean(axis=1)
    apart = np.abs(fitted.grade_chances(np.eye(6)[k], area, THRESHOLDS) - rule).sum(axis=1)
    marginal = np.abs(rule.mean(axis=0) - rule).sum(axis=1)
    assert apart.mean() < 0.35 * marginal.mean()


def test_the_interval_covers_nine_severities_in_ten_of_other_groups():
    """A model that two thirds of the pool's groups teach: the chance that the rule draws a
    severity inside the interval, on average over the images of the other groups."""
    taught = truth.taught_images(manifest.read(), 1.0)
    held = np.isin(taught.group, list(severity.calibration_groups(taught.group, 99, 1 / 3)))
    fitted, others = taught.take(~held), taught.take(held)
    model = severity.fit(fitted.classes, fitted.area, fitted.severity(), fitted.group, CLASSES)
    _, low, high = model.severity(others.classes, others.area)
    mean = sim.severity_rule(others.class_name, others.area, 0.0 * others.noise,
                             0.0 * others.outlier)
    # a severity is clipped to [0, 1]: an interval that reaches an end holds all that is beyond
    under = np.where(low > 0, truth.severity_below(low, mean), 0.0)
    up_to = np.where(high < 1, truth.severity_below(high, mean), 1.0)
    assert len(others) > 300 and 0.88 < (up_to - under).mean() < 0.94


def test_the_model_does_not_depend_on_the_number_of_threads(defects):
    """XGBoost samples its rows by thread: with two threads it would fit other trees than with
    one, and a model that a protocol names could not be fitted again with another number."""
    digests = set()
    for threads in (1, 3):
        with threadpool_limits(limits=threads):
            digests.add(severity.fit(*defects, CLASSES, [0]).sha256)
    assert len(digests) == 1


def test_the_digest_names_what_the_model_predicts_from(defects):
    fitted, again, other = (severity.fit(*defects, CLASSES, seeds)
                            for seeds in ([0, 1], [0, 1], [0, 2]))
    assert again.sha256 == fitted.sha256
    first = fitted.splits[0]
    wider = copy.deepcopy(first.regression)
    wider._conformity_quantile += 0.01
    others = [other,
              dataclasses.replace(fitted, class_names=CLASSES[::-1]),
              dataclasses.replace(fitted, splits=fitted.splits[1:])]
    others += [dataclasses.replace(fitted, splits=(changed, *fitted.splits[1:]))
               for changed in (dataclasses.replace(first, errors=first.errors + 0.01),
                               dataclasses.replace(first, regression=wider))]
    assert len({model.sha256 for model in (fitted, *others)}) == 1 + len(others)
