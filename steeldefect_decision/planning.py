"""The cutting plans of a coil, one for each way of deciding what its defects' grades are.

A policy turns what is known of a coil's defects (a head's class probabilities, the severity
model) into a plan; :class:`datamining.cutting.guillotine_optimizer.CoilPlanner` finds the best
plan for what the policy believes. :data:`EXPECTED` plans for the highest expected value under the
chance of each grade. The two others take one grade per defect as certain:

* :data:`POINT`: that of the severity predicted at the defect's likeliest class;
* :data:`UPPER`: that of the upper end of the severity's interval, at the same class.

None of them allows for the coil simulator's scrap bands, which the severity model has not learned.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np

from datamining.cutting.constraints import CuttingConstraints, severity_grades
from datamining.cutting.guillotine_optimizer import CoilPlanner, GridPlan

EXPECTED, POINT, UPPER = "expected", "point", "upper"
POLICIES = (EXPECTED, POINT, UPPER)
#: The chance a piece must have, for the plan that makes it, of holding the grade it is promised.
PROMISE = 0.9


@dataclass(frozen=True)
class Coil:
    """A coil and the defects on it: ``defects`` are their positions in the caller's arrays
    (one row per defect), ``x`` and ``y`` where they lie (metres)."""
    coil_id: str
    length_m: float
    width_m: float
    defects: np.ndarray
    x: np.ndarray
    y: np.ndarray

    def planner(self, constraints: CuttingConstraints, grid: Tuple[int, int]) -> CoilPlanner:
        return CoilPlanner(self.x, self.y, self.length_m, self.width_m, constraints, *grid)


def believed_grades(policy: str, model, class_probabilities, area,
                    thresholds: Sequence[float]) -> np.ndarray:
    """What ``policy`` believes of defects of these areas: the chance of each of their grades
    (rows, defects, grades) for :data:`EXPECTED`, one grade each (rows, defects) for the
    others. ``class_probabilities`` is (rows, defects, classes), ``model`` a
    :class:`steeldefect_decision.severity.SeverityModel`."""
    p = np.asarray(class_probabilities, dtype=float)
    if policy == EXPECTED:
        return model.grade_chances(p, area, thresholds)
    if policy not in POLICIES:
        raise ValueError(f"policy {policy!r} is not one of {POLICIES}")
    rows, n, _ = p.shape
    median, _, high = model.severity(p.argmax(axis=2).ravel(), np.tile(area, rows))
    severity = (median if policy == POINT else high).reshape(rows, n)
    return severity_grades(severity, thresholds)


def plans(planner: CoilPlanner, believed: np.ndarray) -> List[GridPlan]:
    """The best plan of a coil for each row of what a policy believes of its defects."""
    return planner.expected_plans(believed) if believed.ndim == 3 else planner.plans(believed)


def promised_grades(planner: CoilPlanner, plan: GridPlan, believed: np.ndarray) -> np.ndarray:
    """The grade each piece of a plan can be sold as, for what its policy ``believed`` of the
    coil's defects, (defects, grades) or (defects,): the best grade that the piece holds, or
    beats, with a believed chance of at least :data:`PROMISE`; with grades taken as certain, its
    worst defect's."""
    if believed.ndim == 1:
        return planner.piece_grades(plan, believed)
    return (planner.piece_chances(plan, believed) >= PROMISE).argmax(axis=1)
