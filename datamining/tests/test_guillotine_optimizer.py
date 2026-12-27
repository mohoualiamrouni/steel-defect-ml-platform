"""The cutting optimiser: its plans are the best of their grid, whatever a cut costs."""
from __future__ import annotations

import itertools
import tracemalloc

import numpy as np
import pandas as pd
import pytest

from datamining.cutting import guillotine_optimizer
from datamining.cutting.constraints import CuttingConstraints, severity_grades
from datamining.cutting.guillotine_optimizer import (
    CoilPlanner, compute_cutting_plan, grid_cells, n_cuts, on_coil,
)
from datamining.tests import reference_guillotine

VALUES = CuttingConstraints().grade_values


def _defects(rng, n, length, width):
    return pd.DataFrame({"x": rng.uniform(0, length, n), "y": rng.uniform(0, width, n),
                         "severity": rng.uniform(0, 1, n)})


def _partitions(n_bins, smallest):
    """Every way to cut ``n_bins`` bins into runs of ``smallest`` or more, as bounds."""
    for k in range(n_bins):
        for inner in itertools.combinations(range(1, n_bins), k):
            bounds = (0, *inner, n_bins)
            if all(b - a >= smallest for a, b in zip(bounds, bounds[1:])):
                yield bounds


def _exhaustive(cells, grades, size, bins, smallest, cost):
    """The highest value of a two-stage plan and the fewest cuts that reach it, by trying every
    plan of the grid; nothing is shared with the optimiser."""
    (length, width), (nl, nw), (ml, mw) = size, bins, smallest

    def piece(a, b, y0, y1):
        worst = max([g for (x, y), g in zip(cells, grades) if a <= x < b and y0 <= y < y1],
                    default=0)
        return (b - a) * length / nl * (y1 - y0) * width / nw * VALUES[worst]

    def sheet(a, b):
        return max((round(sum(piece(a, b, y0, y1) for y0, y1 in zip(ys, ys[1:]))
                          - cost * (len(ys) - 2), 9), -(len(ys) - 2))
                   for ys in _partitions(nw, mw))

    best = None
    for xs in _partitions(nl, ml):
        sheets = [sheet(a, b) for a, b in zip(xs, xs[1:])]
        cuts = len(xs) - 2 - sum(s[1] for s in sheets)
        found = (round(sum(s[0] for s in sheets) - cost * (len(xs) - 2), 7), -cuts)
        best = found if best is None else max(best, found)
    return best[0], -best[1]


@pytest.mark.parametrize("cost, some_cuts", [(0.0, True), (0.4, True), (3.0, True), (90.0, False)])
def test_no_two_stage_plan_of_the_grid_is_worth_more(cost, some_cuts):
    # Every plan of a 7 x 5 grid is tried: 2^6 ways to cut the length, 2^4 the width.
    rng = np.random.default_rng(int(10 * cost))
    several = 0
    for trial in range(12):
        length, width = rng.uniform(30, 60), rng.uniform(1, 2)
        nl, nw = 7, 5
        smallest = (int(rng.integers(1, 3)), int(rng.integers(1, 3)))
        limits = CuttingConstraints(min_piece_length=(smallest[0] - 0.5) * length / nl,
                                    min_piece_width=(smallest[1] - 0.5) * width / nw,
                                    cut_cost=cost)
        n = int(rng.integers(0, 7))
        x, y = rng.uniform(0, length, n), rng.uniform(0, width, n)
        grades = rng.integers(0, 4, n)
        planner = CoilPlanner(x, y, length, width, limits, nl, nw)
        plan = planner.plans(grades[None, :])[0]
        cells = list(zip((x // (length / nl)).astype(int), (y // (width / nw)).astype(int)))
        value, cuts = _exhaustive(cells, grades, (length, width), (nl, nw), smallest, cost)
        assert planner.value(plan, grades) == pytest.approx(value, abs=1e-6)
        assert n_cuts(plan) == cuts
        several += cuts > 0
    assert (several >= 6) is some_cuts and (several == 0) is not some_cuts


def test_free_cuts_give_the_value_the_first_version_found():
    # Same grid, same free cuts: the first optimiser, a loop over pandas filters.
    rng = np.random.default_rng(5)
    for n_length_bins, n_width_bins in ((9, 5), (11, 4), (6, 8)):
        for n in (0, 4, 12):
            length, width = rng.uniform(500, 1500), rng.uniform(1, 2)
            defects = _defects(rng, n, length, width)
            plan = compute_cutting_plan(defects, CuttingConstraints(), length, width,
                                        n_length_bins=n_length_bins, n_width_bins=n_width_bins)
            first = reference_guillotine.best_value(defects, CuttingConstraints(), length, width,
                                                    n_length_bins, n_width_bins)
            assert plan.total_value == pytest.approx(first, rel=1e-12)


@pytest.mark.parametrize("cost", [0.0, 12.0])
def test_the_pieces_cover_the_coil_once_and_none_is_too_small(cost):
    rng = np.random.default_rng(2)
    length, width = 1234.5, 1.37
    defects = _defects(rng, 30, length, width)
    limits = CuttingConstraints(cut_cost=cost)
    plan = compute_cutting_plan(defects, limits, length, width)      # the default grid
    assert sum(p.area for p in plan.pieces) == pytest.approx(length * width)
    assert min(p.length for p in plan.pieces) >= 5.0 - 1e-9
    assert min(p.width for p in plan.pieces) >= 0.3 - 1e-9
    points = np.column_stack([rng.uniform(0, length, 500), rng.uniform(0, width, 500)])
    holds = [sum(p.x_start <= x < p.x_end and p.y_start <= y < p.y_end for p in plan.pieces)
             for x, y in points]
    assert holds == [1] * 500
    # its numbers are those of its pieces and cuts
    assert plan.n_pieces == len(plan.pieces) > 1
    assert plan.n_cuts == (len(plan.transversal_cuts)
                           + sum(len(c) for c in plan.longitudinal_cuts.values()))
    assert plan.n_cuts == plan.n_pieces - 1
    assert plan.total_value == pytest.approx(sum(p.area * VALUES[p.grade] for p in plan.pieces))
    assert plan.cutting_cost == cost * plan.n_cuts
    assert plan.net_value == plan.total_value - plan.cutting_cost
    assert sum(p.n_defects for p in plan.pieces) == 30
    for p in plan.pieces:
        held = defects[(defects["x"] >= p.x_start) & (defects["x"] < p.x_end)
                       & (defects["y"] >= p.y_start) & (defects["y"] < p.y_end)]
        assert p.n_defects == len(held)
        assert p.max_severity == (held["severity"].max() if len(held) else 0.0)
        assert p.grade == severity_grades(p.max_severity, limits.quality_thresholds)


def test_a_defect_on_the_far_edges_is_in_the_last_pieces():
    # Pieces hold [start, end): a defect clipped to the coil's full width or length, as the
    # generators clip theirs, was in no piece, and the plan graded the coil without it.
    corner = pd.DataFrame({"x": [1000.0], "y": [1.5], "severity": [0.9]})
    plan = compute_cutting_plan(corner, CuttingConstraints(cut_cost=1e6), 1000.0, 1.5)
    assert plan.n_pieces == 1 and plan.pieces[0].grade_name == "scrap"
    free = compute_cutting_plan(corner, CuttingConstraints(), 1000.0, 1.5)
    scrap = [p for p in free.pieces if p.grade_name == "scrap"]
    assert [(p.x_end, p.y_end, p.n_defects) for p in scrap] == [(1000.0, 1.5, 1)]
    assert grid_cells([0.0, 999.999, 1000.0], 1000.0, 200).tolist() == [0, 199, 199]


def test_a_defect_that_rounding_puts_past_an_edge_is_on_it():
    # The generator rounds a coil's length to the centimetre, its width to the millimetre and
    # its defects' positions to a tenth of one: a run of the pipeline holds defects 0.4 mm past
    # their coil's width.
    past = pd.DataFrame({"x": [1000.003, -0.003], "y": [1.4374, -0.0004], "severity": [0.9, 0.9]})
    plan = compute_cutting_plan(past, CuttingConstraints(), 1000.0, 1.437)
    assert [(p.x_start, p.y_start, p.x_end, p.y_end) for p in plan.pieces if p.n_defects] == [
        (0.0, 0.0, 5.0, pytest.approx(0.32333, abs=1e-5)),
        (995.0, pytest.approx(1.11367, abs=1e-5), 1000.0, 1.437)]
    for size in (0.3, 1000.0):                    # as wide on a narrow strip as on a long coil
        assert on_coil([np.nan, -0.011, -0.009, size / 2, size + 0.009, size + 0.011], size
                       ).tolist() == [False, False, True, True, True, False]


@pytest.mark.parametrize("column, value", [("x", np.nan), ("x", 1000.1), ("x", -0.1),
                                           ("y", 1.52), ("y", -0.02), ("severity", np.nan)])
def test_a_defect_the_plan_cannot_place_or_grade_is_refused(column, value):
    # A comparison with NaN is false: such a defect was in no piece, and nothing said so.
    defects = _defects(np.random.default_rng(0), 5, 1000.0, 1.5)
    defects.loc[2, column] = value
    with pytest.raises(ValueError, match="1 defect"):
        compute_cutting_plan(defects, CuttingConstraints(), 1000.0, 1.5)


def test_a_piece_of_exactly_the_smallest_size_is_allowed():
    # 0.4 / (1.2 / 6) is 2.0000000000000004 in floating point: its ceiling asked for 3 bins.
    limits = CuttingConstraints(min_piece_length=1.0, min_piece_width=0.4)
    defect = pd.DataFrame({"x": [0.5], "y": [0.0], "severity": [0.9]})
    plan = compute_cutting_plan(defect, limits, 1.0, 1.2, n_length_bins=1, n_width_bins=6)
    assert [round(p.width, 9) for p in plan.pieces] == [0.4, 0.8]


@pytest.mark.parametrize("length, width, pieces", [
    (4.0, 0.2, [(4.0, 0.2, "C")]),
    (1000.0, 0.2, [(5.0, 0.2, "C"), (995.0, 0.2, "A")]),
    (4.0, 1.5, [(4.0, 0.3, "C"), (4.0, 1.2, "A")])])
def test_a_coil_is_not_cut_along_a_side_shorter_than_the_smallest_piece(length, width, pieces):
    defects = pd.DataFrame({"x": [1.0], "y": [0.1], "severity": [0.5]})
    plan = compute_cutting_plan(defects, CuttingConstraints(), length, width)
    assert [(round(p.length, 9), round(p.width, 9), p.grade_name) for p in plan.pieces] == pieces


def test_cutting_a_piece_in_two_never_lowers_its_value_when_cuts_are_free():
    # Each part holds some of the piece's defects: its worst is no worse than the piece's.
    rng = np.random.default_rng(8)
    planner = CoilPlanner(rng.uniform(0, 900, 25), rng.uniform(0, 1.6, 25), 900.0, 1.6,
                          CuttingConstraints(), 60, 16)
    for _ in range(200):
        grades = rng.integers(0, 4, 25)
        a, y0 = int(rng.integers(0, 50)), int(rng.integers(0, 12))
        b, y1 = int(rng.integers(a + 2, 61)), int(rng.integers(y0 + 2, 17))
        middle, across = int(rng.integers(a + 1, b)), int(rng.integers(y0 + 1, y1))
        whole = planner.value(((a, b, y0, y1),), grades)
        assert planner.value(((a, middle, y0, y1), (middle, b, y0, y1)), grades) >= whole - 1e-9
        assert planner.value(((a, b, y0, across), (a, b, across, y1)), grades) >= whole - 1e-9


def test_isolating_every_defect_is_almost_the_best_plan_only_when_cuts_are_free():
    # The plan that takes every defect for scrap reads no severity. On a fine grid and with free
    # cuts it is worth almost what the best plan is, which knows them all; with a cost per cut
    # it is not.
    rng = np.random.default_rng(4)
    share = {}
    for cost in (0.0, 20.0):
        lost = best = 0.0
        for _ in range(10):
            length, width = rng.uniform(500, 1500), rng.uniform(1, 2)
            planner = CoilPlanner(rng.uniform(0, length, 15), rng.uniform(0, width, 15), length,
                                  width, CuttingConstraints(cut_cost=cost))
            grades = rng.choice(4, size=15, p=[0.15, 0.60, 0.18, 0.07])
            informed, blind = planner.plans(np.stack([grades, np.full(15, 3)]))
            best += planner.value(informed, grades)
            lost += planner.value(informed, grades) - planner.value(blind, grades)
        share[cost] = lost / best
    assert 0.0 <= share[0.0] < 0.001 and share[20.0] > 0.03


def test_a_plan_trusts_the_grades_it_is_given_even_when_cuts_are_free():
    # A defect given grade A is not isolated, since that would gain nothing. It turns out to be
    # of grade B, and the whole coil with it. A doubt of 1% is enough for the plan of the
    # highest expected value to isolate it.
    planner = CoilPlanner([500.0], [0.7], 1000.0, 1.5, CuttingConstraints())
    trusting = planner.plans([[0]])[0]
    doubting = planner.expected_plans([[[0.99, 0.01, 0.0, 0.0]]])[0]
    best = planner.value(planner.plans([[1]])[0], [1])
    assert len(trusting) == 1 and planner.value(trusting, [1]) == pytest.approx(1050.0)
    assert planner.value(doubting, [1]) == pytest.approx(best) and best > 1499.0


@pytest.mark.parametrize("shift", [-1.0, -2.0])
def test_plans_do_not_depend_on_where_the_values_start_from(shift):
    # A constant added to every value adds the same amount to every plan of a coil: grades may
    # be valued by what they lose from the best one. Among plans of equal value, the one with
    # the fewest cuts is still the one kept.
    rng = np.random.default_rng(17)
    shifted = tuple(v + shift for v in VALUES)
    for cost in [0.0] * 40 + [10.0] * 5:
        length, width = rng.uniform(500, 1500), rng.uniform(1, 2)
        x, y, grades = rng.uniform(0, length, 25), rng.uniform(0, width, 25), rng.integers(0, 4, 25)
        usual, other = (
            CoilPlanner(x, y, length, width,
                        CuttingConstraints(cut_cost=cost, grade_values=values), 20, 5)
            for values in (VALUES, shifted))
        plan, same = usual.plans(grades[None])[0], other.plans(grades[None])[0]
        assert usual.value(same, grades) == pytest.approx(usual.value(plan, grades), rel=1e-12)
        assert n_cuts(same) == n_cuts(plan)


@pytest.mark.parametrize("value", [0.0, 0.5])
def test_a_coil_whose_grades_are_all_worth_the_same_is_left_whole(value):
    planner = CoilPlanner([200.0, 700.0], [0.3, 1.1], 1000.0, 1.5,
                          CuttingConstraints(grade_values=(value,) * 4))
    assert planner.plans([[1, 3]]) == [((0, 200, 0, 40),)]


def test_a_dearer_cut_never_makes_more_cuts():
    rng = np.random.default_rng(3)
    x, y, grades = rng.uniform(0, 1000, 25), rng.uniform(0, 1.5, 25), rng.integers(0, 4, 25)
    cuts, values = [], []
    for cost in (0.0, 0.5, 2.0, 5.0, 10.0, 20.0, 50.0, 1000.0):
        planner = CoilPlanner(x, y, 1000.0, 1.5, CuttingConstraints(cut_cost=cost))
        plan = planner.plans(grades[None, :])[0]
        cuts.append(n_cuts(plan))
        values.append(planner.value(plan, grades))
    assert cuts == sorted(cuts, reverse=True) and cuts[0] > cuts[3] > cuts[-1] == 0
    assert values == sorted(values, reverse=True)


def test_plans_for_many_grades_are_those_of_each_alone():
    rng = np.random.default_rng(6)
    x, y = rng.uniform(0, 700, 18), rng.uniform(0, 1.2, 18)
    grades = rng.integers(0, 4, (30, 18))
    planner = CoilPlanner(x, y, 700.0, 1.2, CuttingConstraints(cut_cost=3.0), 80, 20)
    together = planner.plans(grades)
    assert together == [planner.plans(row[None, :])[0] for row in grades]
    assert len(set(together)) > 20
    # and each is worth the most to its own grades
    own = [planner.value(plan, row) for plan, row in zip(together, grades)]
    assert all(planner.value(plan, grades[0]) <= own[0] + 1e-6 for plan in together)


def test_a_change_point_settles_a_tie_and_is_in_no_value():
    # A coil without a defect is worth the same whole or cut: the hint alone decides.
    none = pd.DataFrame({"x": [], "y": [], "severity": []})
    whole = compute_cutting_plan(none, CuttingConstraints(), 100.0, 1.0, n_length_bins=20,
                                 n_width_bins=5)
    hinted = compute_cutting_plan(none, CuttingConstraints(), 100.0, 1.0, n_length_bins=20,
                                  n_width_bins=5, change_point_hints=[7, 12])
    assert whole.transversal_cuts == [] and hinted.transversal_cuts == [35.0, 60.0]
    assert hinted.total_value == pytest.approx(whole.total_value) == pytest.approx(100.0)
    for cost in (0.005, 0.5):                     # a hint is worth no real cost, however small
        costly = compute_cutting_plan(none, CuttingConstraints(cut_cost=cost), 100.0, 1.0,
                                      n_length_bins=20, n_width_bins=5,
                                      change_point_hints=[7, 12])
        assert costly.transversal_cuts == []


@pytest.mark.parametrize("wrong", [
    {"quality_thresholds": (0.4, 0.2, 0.6)}, {"quality_thresholds": (0.2, 0.2, 0.6)},
    {"quality_thresholds": (0.2, 0.4)}, {"grade_names": ("A", "B", "scrap")},
    {"grade_values": (1.0, 0.4, 0.7, 0.05)}, {"cut_cost": -1.0}, {"cut_cost": float("nan")},
    {"cut_cost": float("inf")}])
def test_constraints_that_make_no_sense_are_refused(wrong):
    with pytest.raises(ValueError):
        CuttingConstraints(**wrong)


def test_a_single_grade_leaves_nothing_to_cut_for():
    limits = CuttingConstraints(quality_thresholds=(), grade_values=(2.0,), grade_names=("A",))
    planner = CoilPlanner([10.0, 60.0], [0.2, 0.9], 100.0, 1.0, limits, 20, 10)
    whole = ((0, 20, 0, 10),)
    assert planner.plans([[0, 0]]) == planner.expected_plans([[[1.0], [1.0]]]) == [whole]
    assert planner.expected_value(whole, [[1.0], [1.0]]) == planner.value(whole, [0, 0]) == 200.0


def test_two_grades_may_be_worth_the_same():
    limits = CuttingConstraints(grade_values=(1.0, 0.7, 0.7, 0.05), cut_cost=0.5)
    planner = CoilPlanner([10.0, 60.0], [0.2, 0.9], 100.0, 1.0, limits, 20, 10)
    b, c = (planner.plans(np.array([[1, grade]]))[0] for grade in (1, 2))
    assert b == c and planner.value(b, [1, 1]) == planner.value(c, [1, 2])


def test_grades_that_do_not_fit_the_coil_are_refused():
    planner = CoilPlanner([10.0, 20.0], [0.5, 0.6], 100.0, 1.0, CuttingConstraints(), 20, 5)
    for grades in ([[0, 1, 2]], [0, 1], [[2]], [[0, 4]], [[0, -1]], [[256, 0]], [[0, 1.5]],
                   [[np.nan, 0]]):
        with pytest.raises(ValueError):
            planner.plans(np.array(grades))
    with pytest.raises(ValueError):
        CoilPlanner([10.0, 20.0], [0.5], 100.0, 1.0, CuttingConstraints(), 20, 5)


@pytest.mark.parametrize("grades", [[2], [-1, -1], [0, 4], [np.nan, np.nan], [0, 1.5]])
def test_a_plan_is_worth_nothing_that_was_not_graded(grades):
    # NaN and -1 counted as grade A, and one grade for two defects as the grade of both.
    planner = CoilPlanner([10.0, 20.0], [0.5, 0.6], 100.0, 1.0, CuttingConstraints(), 20, 5)
    with pytest.raises(ValueError, match="grade"):
        planner.value(((0, 20, 0, 5),), grades)


def test_a_severity_on_a_threshold_takes_the_worse_grade():
    assert severity_grades([0.0, 0.19999, 0.2, 0.4, 0.59999, 0.6, 1.0], (0.2, 0.4, 0.6)
                           ).tolist() == [0, 0, 1, 2, 2, 3, 3]


def _all_plans(n_length_bins, n_width_bins, smallest):
    """Every two-stage plan of a grid."""
    for xs in _partitions(n_length_bins, smallest[0]):
        for strips in itertools.product(list(_partitions(n_width_bins, smallest[1])),
                                        repeat=len(xs) - 1):
            yield tuple((a, b, y0, y1) for (a, b), ys in zip(zip(xs, xs[1:]), strips)
                        for y0, y1 in zip(ys, ys[1:]))


@pytest.mark.parametrize("cost", [0.0, 1.0, 6.0])
def test_no_plan_has_a_higher_expected_value(cost):
    # Each plan of a 4 x 4 grid, its value averaged over every combination of four defects'
    # grades weighted by its chance: nothing of the optimiser but its reading of one plan.
    rng = np.random.default_rng(int(cost) + 20)
    cut = 0
    for _ in range(3):
        limits = CuttingConstraints(min_piece_length=1.0, min_piece_width=0.1, cut_cost=cost)
        planner = CoilPlanner(rng.uniform(0, 30, 4), rng.uniform(0, 1.5, 4), 30.0, 1.5, limits,
                              4, 4)
        chances = rng.dirichlet([0.5] * 4, size=4)
        combinations = np.array(list(itertools.product(range(4), repeat=4)))
        weights = np.prod(chances[np.arange(4), combinations], axis=1)
        plans = list(_all_plans(4, 4, (1, 1)))
        assert len(plans) == 8 * (1 + 8) ** 3 and weights.sum() == pytest.approx(1.0)
        expected = [planner.expected_value(plan, chances) for plan in plans]
        chosen = planner.expected_plans(chances[None])[0]
        by_hand = weights @ [planner.value(chosen, grades) for grades in combinations]
        assert planner.expected_value(chosen, chances) == pytest.approx(by_hand)
        assert by_hand == pytest.approx(max(expected), abs=1e-6)
        fewest = min(n_cuts(p) for p, v in zip(plans, expected) if v > max(expected) - 1e-6)
        assert n_cuts(chosen) == fewest
        cut += n_cuts(chosen) > 0
    assert cut > 0


@pytest.mark.parametrize("x", [(1.0, 2.0), (1.0, 6.0)])       # in one length bin, or in two
def test_the_chances_of_two_defects_multiply(x):
    # Two defects, each scrap with chance 0.3 and of grade A otherwise, in the first half of a
    # coil that can only be cut in its middle: the half is of grade A with chance 0.7 x 0.7, and
    # cutting it off saves the other half's 10 m2 x 0.95 x 0.51 = 4.845.
    chances = np.array([[[0.7, 0.0, 0.0, 0.3]] * 2])
    cuts = []
    for cost in (4.8, 4.9):
        limits = CuttingConstraints(min_piece_length=10.0, cut_cost=cost)
        planner = CoilPlanner(x, [0.5, 0.5], 20.0, 1.0, limits, 4, 1)
        plan = planner.expected_plans(chances)[0]
        cuts.append(n_cuts(plan))
        assert planner.expected_value(((0, 4, 0, 1),), chances[0]) == pytest.approx(20 * 0.5155)
        assert planner.expected_value(((0, 2, 0, 1), (2, 4, 0, 1)), chances[0]) == pytest.approx(
            10 * 0.5155 + 10 - cost)
    assert cuts == [1, 0]


def test_each_piece_of_a_plan_has_its_area_its_chances_and_its_worth():
    # Two defects in the first sheet, one in a strip of the second, none in its other strip.
    planner = CoilPlanner([5.0, 15.0, 25.0], [0.2, 0.7, 0.2], 40.0, 1.0,
                          CuttingConstraints(cut_cost=2.0), 4, 2)
    plan = ((0, 2, 0, 2), (2, 4, 0, 1), (2, 4, 1, 2))
    chances = np.array([[0.9, 0.1, 0.0, 0.0], [0.8, 0.0, 0.2, 0.0], [0.0, 0.5, 0.0, 0.5]])
    assert planner.areas(plan) == pytest.approx([20.0, 10.0, 10.0])
    # of grade A, of B or better, of C or better, of any grade
    assert planner.piece_chances(plan, chances) == pytest.approx(np.array([
        [0.72, 0.8, 1.0, 1.0], [0.0, 0.5, 0.5, 1.0], [1.0, 1.0, 1.0, 1.0]]))
    a, b, c, scrap = VALUES
    worth = [20 * (0.72 * a + 0.08 * b + 0.2 * c), 10 * (0.5 * b + 0.5 * scrap), 10 * a]
    assert planner.expected_piece_values(plan, chances) == pytest.approx(worth)
    assert planner.expected_value(plan, chances) == pytest.approx(sum(worth) - 2 * 2.0)
    assert planner.value(plan, [0, 2, 3]) == pytest.approx(20 * c + 10 * scrap + 10 * a - 2 * 2.0)


def test_certain_grades_give_the_plan_of_those_grades():
    rng = np.random.default_rng(12)
    planner = CoilPlanner(rng.uniform(0, 900, 20), rng.uniform(0, 1.8, 20), 900.0, 1.8,
                          CuttingConstraints(cut_cost=8.0), 90, 18)
    grades = rng.integers(0, 4, (5, 20))
    certain = planner.expected_plans(np.eye(4)[grades])
    for row, plan, known in zip(grades, certain, planner.plans(grades)):
        assert planner.value(plan, row) == pytest.approx(planner.value(known, row), abs=1e-6)
        assert n_cuts(plan) == n_cuts(known)


@pytest.mark.parametrize("wrong", [
    np.full((1, 2, 3), 1 / 3), np.full((2, 4), 0.25), np.full((1, 2, 4), 0.3),
    np.full((1, 2, 4), 0.250002), np.full((1, 2, 4), np.nan),
    np.array([[[1.2, -0.2, 0.0, 0.0], [0.25, 0.25, 0.25, 0.25]]])])
def test_chances_that_are_not_probabilities_are_refused(wrong):
    planner = CoilPlanner([10.0, 20.0], [0.5, 0.6], 100.0, 1.0, CuttingConstraints(), 20, 5)
    with pytest.raises(ValueError):
        planner.expected_plans(wrong)
    if wrong.ndim == 3:
        with pytest.raises(ValueError):
            planner.expected_value(((0, 20, 0, 5),), wrong[0])


def test_chances_that_rounding_puts_above_one_count_as_one():
    # 200 defects of grade C, their chances a hair above 1, as a softmax in single precision
    # gives them: their product would make the coil worth more than its area of grade C.
    rng = np.random.default_rng(1)
    planner = CoilPlanner(rng.uniform(0, 100, 200), rng.uniform(0, 1, 200), 100.0, 1.0,
                          CuttingConstraints(cut_cost=1000.0), 20, 5)
    chances = np.tile([0.0, 0.0, 1.0 + 5e-7, 0.0], (200, 1))
    whole = planner.expected_plans(chances[None])[0]
    assert whole == ((0, 20, 0, 5),)
    assert planner.expected_value(whole, chances) == pytest.approx(40.0, rel=1e-12)


def test_the_rows_are_solved_in_blocks_that_bound_the_memory(monkeypatch):
    # Rows are independent, and what one needs grows with the square of its defects: 40 rows of
    # 150 defects took gigabytes when they were solved together.
    rng = np.random.default_rng(15)
    planner = CoilPlanner(rng.uniform(0, 1000, 60), rng.uniform(0, 1.5, 60), 1000.0, 1.5,
                          CuttingConstraints(cut_cost=5.0))
    chances, grades = rng.dirichlet([0.5] * 4, size=(10, 60)), rng.integers(0, 4, (10, 60))

    def solved(method, rows):
        tracemalloc.start()
        try:
            return method(rows), tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()

    for method, rows in ((planner.expected_plans, chances), (planner.plans, grades)):
        together, much = solved(method, rows)
        monkeypatch.setattr(guillotine_optimizer, "_BLOCK", 1)          # one row at a time
        alone, little = solved(method, rows)
        _, one = solved(method, rows[:1])
        monkeypatch.undo()
        assert alone == together and len(alone) == 10
        assert little < 1.2 * one and much > 2.0 * one


def test_the_strips_are_those_of_each_sheet_whatever_is_solved_together(monkeypatch):
    rng = np.random.default_rng(16)
    planner = CoilPlanner(rng.uniform(0, 1000, 30), rng.uniform(0, 1.5, 30), 1000.0, 1.5,
                          CuttingConstraints(cut_cost=5.0))
    chances = rng.dirichlet([0.5] * 4, size=(10, 30))
    together = planner.expected_plans(chances)
    strips = [sum(piece[0] == a for piece in plan) for plan in together
              for a in sorted({piece[0] for piece in plan})]
    assert len(strips) > 50 and set(strips) >= {1, 2, 3}
    monkeypatch.setattr(guillotine_optimizer, "_STRIPS", 7 * 41 ** 2)         # seven sheets
    assert planner.expected_plans(chances) == together
    # what the strips take does not grow with the sheets
    sheets = np.zeros((2000, 40), dtype=int), np.full(2000, 2, dtype=np.uint16)
    tracemalloc.start()
    try:
        assert len(planner._strips(*sheets)) == 2000
        assert tracemalloc.get_traced_memory()[1] < 2e6
    finally:
        tracemalloc.stop()


def test_a_tie_does_not_depend_on_how_many_sheets_are_solved_together(monkeypatch):
    """Defects that are alike make many plans equal: the same one is chosen every time."""
    rng = np.random.default_rng(17)
    planner = CoilPlanner(rng.uniform(0, 1000, 20), rng.uniform(0, 1.5, 20), 1000.0, 1.5,
                          CuttingConstraints(), 100, 20)
    kinds = rng.dirichlet([0.5] * 4, size=(30, 2))
    chances = np.stack([of[rng.integers(0, 2, 20)] for of in kinds])
    together = planner.expected_plans(chances)
    assert [planner.expected_plans(row[None])[0] for row in chances] == together
    monkeypatch.setattr(guillotine_optimizer, "_STRIPS", 1)                   # one sheet at a time
    assert planner.expected_plans(chances) == together


def test_a_block_takes_the_rows_that_fit_in_its_bound():
    # 150 defects, one a length bin: 150 x 151 / 2 runs of them and the empty one, each valued
    # for 201 lengths. Three rows of these are 6.8 million values, four are above the bound.
    planner = CoilPlanner(5.0 * np.arange(150) + 2.5, np.full(150, 0.7), 1000.0, 1.5,
                          CuttingConstraints())
    rows = np.random.default_rng(18).integers(0, 4, (40, 150))
    blocks = list(planner._blocks(rows, 2))
    assert 3 * 11_326 * 201 < guillotine_optimizer._BLOCK < 4 * 11_326 * 201
    assert [len(block) for block in blocks] == [3] * 13 + [1]
    assert np.array_equal(np.concatenate(blocks), rows)


def test_a_plan_of_expected_value_beats_the_plan_of_the_likeliest_grades():
    # Severities known to within a noise: planning on the likeliest grade leaves in a large
    # piece the defects that lie just under a threshold, and one in a few is above it.
    rng = np.random.default_rng(21)
    gain = []
    for _ in range(12):
        length, width = rng.uniform(500, 1500), rng.uniform(1, 2)
        planner = CoilPlanner(rng.uniform(0, length, 12), rng.uniform(0, width, 12), length,
                              width, CuttingConstraints(cut_cost=10.0), 100, 20)
        chances = rng.dirichlet([0.6, 1.2, 0.5, 0.2], size=12)
        point = planner.plans(chances.argmax(axis=1)[None])[0]
        expected = planner.expected_plans(chances[None])[0]
        truths = np.array([[rng.choice(4, p=p) for p in chances] for _ in range(40)])
        gain.append(np.mean([planner.value(expected, t) - planner.value(point, t)
                             for t in truths]))
        assert planner.expected_value(expected, chances) >= planner.expected_value(
            point, chances) - 1e-6
    assert np.mean(gain) > 0
