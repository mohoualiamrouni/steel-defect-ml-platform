"""What each policy believes of a coil's defects, and the plans it makes of it."""
import numpy as np
import pytest

from datamining.cutting.constraints import CuttingConstraints
from steeldefect_decision import planning

THRESHOLDS = CuttingConstraints().quality_thresholds


class _Model:
    """A severity model of two classes: medians 0.1 and 0.5 plus the area, intervals of -0.05 to
    +0.1."""
    class_names = ("a", "b")

    def severity(self, classes, area):
        median = np.where(np.asarray(classes) == 0, 0.1, 0.5) + area
        return median, median - 0.05, median + 0.1

    def grade_chances(self, p, area, thresholds):
        return np.stack([p[..., 0], 0 * p[..., 0], p[..., 1], 0 * p[..., 0]], axis=-1)


@pytest.mark.parametrize("policy, expected", [
    (planning.EXPECTED, [[[0.9, 0, 0.1, 0], [0.4, 0, 0.6, 0]],
                         [[0.3, 0, 0.7, 0], [0.8, 0, 0.2, 0]]]),
    # the first head: medians 0.15 and 0.75, upper ends 0.25 and 0.85; the second: 0.55 and
    # 0.35, 0.65 and 0.45
    (planning.POINT, [[0, 3], [2, 1]]), (planning.UPPER, [[1, 3], [3, 2]])])
def test_each_policy_believes_what_it_says_of_each_head(policy, expected):
    heads = np.array([[[0.9, 0.1], [0.4, 0.6]], [[0.3, 0.7], [0.8, 0.2]]])
    believed = planning.believed_grades(policy, _Model(), heads, np.array([0.05, 0.25]),
                                        THRESHOLDS)
    assert believed.tolist() == expected


def test_an_unknown_policy_is_refused():
    with pytest.raises(ValueError, match="not one of"):
        planning.believed_grades("best", None, np.ones((1, 1, 1)), np.ones(1), THRESHOLDS)


def test_a_likely_bad_defect_is_isolated_by_the_policy_that_weighs_it():
    """A defect that is scrap with a chance of 40%, and costs a cut on each side to isolate: the
    likeliest grade says to leave it, the expected value to cut it out."""
    coil = planning.Coil("coil", 100.0, 1.0, np.array([0]), np.array([50.0]), np.array([0.5]))
    planner = coil.planner(CuttingConstraints(cut_cost=5.0), (100, 10))
    chances = np.array([[[0.6, 0.0, 0.0, 0.4]]])
    (whole,), (cut,) = planning.plans(planner, np.array([[0]])), planning.plans(planner, chances)
    assert len(whole) == 1 and len(cut) == 3
    assert planner.expected_value(cut, chances[0]) > planner.expected_value(whole, chances[0])


def test_a_piece_is_promised_the_best_grade_it_is_likely_enough_to_hold():
    """Four pieces: two defects that are A together at 0.95 x 0.95 = 0.9025, two at 0.8836, one
    defect that may be scrap, and none."""
    x = np.array([5.0, 15.0, 25.0, 35.0, 45.0])
    coil = planning.Coil("coil", 80.0, 1.0, np.arange(5), x, np.full(5, 0.5))
    planner = coil.planner(CuttingConstraints(), (8, 2))
    plan = [(0, 2, 0, 2), (2, 4, 0, 2), (4, 5, 0, 2), (5, 8, 0, 2)]
    a = np.array([0.95, 0.95, 0.94, 0.94, 0.85])
    believed = np.column_stack([a, 1 - a, np.zeros((5, 2))])
    believed[4] = [0.85, 0.0, 0.04, 0.11]
    assert planning.promised_grades(planner, plan, believed).tolist() == [0, 1, 3, 0]
    # with grades taken as certain, the worst defect's
    assert planning.promised_grades(planner, plan, np.array([0, 2, 1, 0, 3])).tolist() == [
        2, 1, 3, 0]
