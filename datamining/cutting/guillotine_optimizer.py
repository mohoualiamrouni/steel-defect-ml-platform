"""2D guillotine cutting optimiser using dynamic programming.

A plan cuts a coil in two stages: transversal cuts make sheets of it, then longitudinal cuts
make strips of each sheet. A piece is graded by the worst defect it holds (its highest
severity: a single critical defect downgrades the whole piece), and a plan is worth the sum
over its pieces of area x value of the grade, minus ``cut_cost`` for each cut. Grading on the
defects themselves, not on a heatmap, aligns the prediction with the decision (cf. Schiffer et
al. 2026, arXiv:2601.10583).

**The search is exact on its grid.** Cuts fall on a grid of positions
(``n_length_bins`` x ``n_width_bins``), and :class:`CoilPlanner` finds a plan of the highest
value among all the two-stage plans of that grid. A sheet's strips depend on the sheet through
its length and through the defects it holds, and the sheets of a coil hold few distinct sets of
defects: one for each run of consecutive length bins with a defect. For each such set, a first
dynamic programme over the width gives the best strips for each number of strips; a second one
over the length then takes the best sheets. The tests compare it with an exhaustive search, and
with the first version of this module, which solved the width again for each of the grid's
sheets and filtered the defects again for each of their strips.

**A defect is a point** in one cell of the grid; the coil's far edges belong to its last cells,
and a defect that rounding puts just past an edge is on it (:func:`on_coil`).

**When cuts are free** (``cut_cost`` 0, the default), cutting a piece in two never lowers a
plan's value: each part keeps the piece's grade or takes a better one. A plan that reads no
severity can then be worth almost as much as the best one: on a fine grid, the plan that takes
every defect for scrap, and isolates each in as small a piece as it can. A cost per cut is what
makes severities worth predicting.

**When the grades are uncertain**, a plan made with one grade per defect trusts it, free cuts or
not: a defect given the best grade is left in a large piece, since isolating it would gain
nothing, and if it is worse than predicted the whole piece is downgraded.
:meth:`CoilPlanner.expected_plans` takes the probability of each grade for each defect instead,
and gives the plan of the highest expected value.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .constraints import CuttingConstraints, severity_grades

#: Among plans of equal value the one with the fewest cuts is kept: a cut costs at least this
#: share of the coil's value.
TIE_COST = 1e-10
#: The bonus of a cut at a change-point hint, as a share of the coil's value: above the tie cost
#: of a cut across hundreds of strips, and below any difference that counts. It is in no
#: reported value.
HINT_BONUS = 1e-7
#: A coil's size and its defects' positions are rounded apart, to the centimetre at most: a
#: defect past an edge by this many metres or less is on the edge.
EDGE_TOLERANCE = 0.01
#: The sets of defects whose strips are solved together: bounds that step's memory.
_CHUNK = 1024
#: The most sheet values (rows x sets of defects x lengths) held at once: rows beyond it are
#: solved in several blocks. A value takes about 20 bytes: some 160 MB in all.
_BLOCK = 2 ** 23
#: The most strip values (sheets x width bins x width bins) held at once when the strips of the
#: chosen sheets are cut: some 25 MB in all.
_STRIPS = 2 ** 20

#: A plan on the grid: one ``(length bins from, to, width bins from, to)`` per piece.
GridPlan = Tuple[Tuple[int, int, int, int], ...]


# ---------------------------------------------------------------------------
# Data classes for results
# ---------------------------------------------------------------------------


@dataclass
class Piece:
    """A single rectangular piece produced by cutting."""

    x_start: float  # metres (along length)
    x_end: float
    y_start: float  # metres (along width)
    y_end: float
    grade: int
    grade_name: str
    value: float
    max_severity: float
    n_defects: int = 0

    @property
    def length(self) -> float:
        return self.x_end - self.x_start

    @property
    def width(self) -> float:
        return self.y_end - self.y_start

    @property
    def area(self) -> float:
        return self.length * self.width


@dataclass
class CuttingPlan:
    """Complete cutting plan for one coil.

    ``total_value`` is the value of the pieces and ``yield_pct`` its share of a coil of the
    best grade; ``cutting_cost`` is what the plan's ``n_cuts`` cuts cost, and ``net_value``
    the difference, which the optimiser maximises.
    """

    pieces: List[Piece] = field(default_factory=list)
    total_value: float = 0.0
    max_possible_value: float = 0.0
    yield_pct: float = 0.0
    n_pieces: int = 0
    grade_distribution: Dict[str, int] = field(default_factory=dict)
    # AREA (m²) per grade — H3 thresholds are about material, not piece counts,
    # so the grade fractions reported for H3 are area-weighted from this.
    area_by_grade: Dict[str, float] = field(default_factory=dict)
    transversal_cuts: List[float] = field(default_factory=list)
    longitudinal_cuts: Dict[int, List[float]] = field(default_factory=dict)
    n_cuts: int = 0
    cutting_cost: float = 0.0

    @property
    def net_value(self) -> float:
        return self.total_value - self.cutting_cost

    def grade_area_fractions(self) -> Dict[str, float]:
        """Return ``{grade_name: area_fraction}`` (area-weighted, sums to ~1)."""
        total = sum(self.area_by_grade.values()) or 1.0
        return {g: a / total for g, a in self.area_by_grade.items()}


# ---------------------------------------------------------------------------
# The grid
# ---------------------------------------------------------------------------


def on_coil(positions, size: float) -> np.ndarray:
    """Whether each position is on an axis of ``size`` metres, to :data:`EDGE_TOLERANCE`; False
    for a missing one."""
    positions = np.asarray(positions, dtype=float)
    return (positions >= -EDGE_TOLERANCE) & (positions <= size + EDGE_TOLERANCE)


def grid_cells(positions, size: float, n_bins: int, axis: str = "position") -> np.ndarray:
    """The cell of each position on an axis of ``size`` metres cut in ``n_bins``: cell k holds
    ``[k, k + 1) x size / n_bins``, and the last one its end too. A position that is not
    :func:`on_coil` raises: no piece could hold its defect."""
    positions = np.asarray(positions, dtype=float)
    outside = ~on_coil(positions, size)
    if outside.any():
        raise ValueError(f"{int(outside.sum())} defect(s) have no {axis} on the coil "
                         f"(0 to {size:g} m), e.g. {positions[outside][0]}")
    edges = np.arange(n_bins + 1) * (size / n_bins)
    return np.clip(np.searchsorted(edges, positions, side="right") - 1, 0, n_bins - 1)


def _smallest(minimum: float, step: float, n_bins: int) -> int:
    """The fewest bins of ``step`` metres that make a piece of ``minimum`` metres, at most the
    whole axis: a coil smaller than the smallest piece is not cut."""
    return min(n_bins, max(1, math.ceil(minimum / step - 1e-9)))


# ---------------------------------------------------------------------------
# The planner
# ---------------------------------------------------------------------------


class CoilPlanner:
    """The best plans of one coil, for one or many sets of its defects' grades.

    Parameters
    ----------
    x, y : the defects' positions along the length and the width (metres).
    coil_length, coil_width : the coil's size (metres).
    constraints : the smallest piece, the grades' values and the cost of a cut.
    n_length_bins, n_width_bins : the grid of cut positions.
    change_point_hints : length bins at which a cut is preferred to an equal one elsewhere, or
        to none when it costs nothing.
    """

    def __init__(self, x, y, coil_length: float, coil_width: float,
                 constraints: CuttingConstraints, n_length_bins: int = 200,
                 n_width_bins: int = 40, change_point_hints: Sequence[int] = ()):
        self.coil_length, self.coil_width = float(coil_length), float(coil_width)
        self.n_length_bins, self.n_width_bins = int(n_length_bins), int(n_width_bins)
        self.bin_length = coil_length / self.n_length_bins
        self.bin_width = coil_width / self.n_width_bins
        self.values = np.asarray(constraints.grade_values, dtype=float)
        self.cut_cost = float(constraints.cut_cost)
        self.x_cell = grid_cells(x, coil_length, self.n_length_bins, "position along the length")
        self.y_cell = grid_cells(y, coil_width, self.n_width_bins, "position along the width")
        if len(self.x_cell) != len(self.y_cell):
            raise ValueError(f"{len(self.x_cell)} positions along the length and "
                             f"{len(self.y_cell)} along the width")
        self._min_length = _smallest(constraints.min_piece_length, self.bin_length,
                                     self.n_length_bins)
        self._min_width = _smallest(constraints.min_piece_width, self.bin_width,
                                    self.n_width_bins)
        self._max_strips = self.n_width_bins // self._min_width
        # Values may count losses from the best grade, which is then worth 0.
        coil_value = coil_length * coil_width * np.abs(self.values).max()
        self._price = self.cut_cost + TIE_COST * coil_value
        self._bonus = np.zeros(self.n_length_bins + 1)
        for hint in change_point_hints:
            if 0 < hint <= self.n_length_bins:
                self._bonus[int(hint)] = HINT_BONUS * coil_value
        # The sheet [a, b) holds the defects of the length bins runs[p:q], p = first[a] and
        # q = first[b]: set number _set[p, q], and number 0 when p = q (no defect).
        self._runs, self._run_of = np.unique(self.x_cell, return_inverse=True)
        n = len(self._runs)
        self._first = np.searchsorted(self._runs, np.arange(self.n_length_bins + 1), side="left")
        self._set = np.zeros((n + 1, n + 1), dtype=int)
        self._set[np.triu_indices(n + 1, k=1)] = 1 + np.arange(n * (n + 1) // 2)

    # -- what is known of the defects ---------------------------------------------------------

    def _checked_grades(self, grades) -> np.ndarray:
        """(..., defects): one grade for each defect, 0 the best."""
        grades = np.asarray(grades)
        if grades.shape[-1:] != self.x_cell.shape:
            raise ValueError(f"grades of shape {grades.shape} for {len(self.x_cell)} defect(s): "
                             f"one grade per defect is needed")
        known = (grades >= 0) & (grades < len(self.values)) & (grades == np.floor(grades))
        if not known.all():
            raise ValueError(f"{int((~known).sum())} defect(s) have no grade among 0 to "
                             f"{len(self.values) - 1}, e.g. {grades[~known][0]}")
        return grades.astype(np.uint8)

    def _chances_within(self, probabilities) -> np.ndarray:
        """(..., defects, grades - 1): the chance that each defect is of grade g or better, for
        every grade but the last, from the chance of each grade."""
        chance = np.asarray(probabilities, dtype=float)
        if chance.shape[-2:] != (len(self.x_cell), len(self.values)):
            raise ValueError(f"probabilities of shape {chance.shape}: one row per defect "
                             f"({len(self.x_cell)}) and one chance per grade "
                             f"({len(self.values)}) are needed")
        if not ((chance >= 0).all()
                and np.allclose(chance.sum(axis=-1), 1.0, rtol=0.0, atol=1e-6)):
            raise ValueError("a defect's chances are not negative and sum to 1")
        return np.minimum(np.cumsum(chance, axis=-1)[..., :-1], 1.0)

    # -- the profiles: what each set of defects does to each width bin ------------------------

    def _profiles(self, by_defect: np.ndarray, combine: np.ufunc, none) -> np.ndarray:
        """(rows, sets of defects, width bins, ...): ``by_defect`` (rows, defects, ...) combined
        over the defects of each set and width bin; ``none`` where there is no defect."""
        rows, n, rest = len(by_defect), len(self._runs), by_defect.shape[2:]
        cells = np.full((rows, n, self.n_width_bins, *rest), none, dtype=by_defect.dtype)
        for d, (run, y) in enumerate(zip(self._run_of, self.y_cell)):
            cells[:, run, y] = combine(cells[:, run, y], by_defect[:, d])
        out = np.full((rows, 1 + n * (n + 1) // 2, self.n_width_bins, *rest), none,
                      dtype=by_defect.dtype)
        for p in range(n):
            out[:, self._set[p, p + 1:]] = combine.accumulate(cells[:, p:], axis=1)
        return out

    def _rates(self, profiles: np.ndarray, left: int) -> np.ndarray:
        """What a square metre of the strip [left, right) is worth, for each right > left:
        (right - left - 1, profiles). ``profiles`` is (width bins, profiles), the worst grade of
        each bin, or (width bins, profiles, grades - 1), the chances that a bin's defects are
        all of grade g or better. A matrix product would round each sum in a way that changes
        with the number of profiles, and so choose now one, now the other of two equal plans."""
        if profiles.ndim == 2:
            return self.values[np.maximum.accumulate(profiles[left:], axis=0)]
        within = np.multiply.accumulate(profiles[left:], axis=0)
        rates = np.full(within.shape[:-1], self.values[-1])
        for grade, step in enumerate(self.values[:-1] - self.values[1:]):
            rates += within[..., grade] * step
        return rates

    # -- the strips of each profile ----------------------------------------------------------

    def _strip_values(self, profiles: np.ndarray) -> np.ndarray:
        """(profiles, strips - 1): the highest sum of width x value over the ways to make
        exactly that many strips of each profile."""
        n_bins, smallest = self.n_width_bins, self._min_width
        out = np.empty((len(profiles), self._max_strips))
        for start in range(0, len(profiles), _CHUNK):
            chunk = profiles[start:start + _CHUNK].swapaxes(0, 1)
            best = np.full((self._max_strips + 1, n_bins + 1, chunk.shape[1]), -np.inf)
            best[0, 0] = 0.0
            for left in range(n_bins - smallest + 1):
                made = min(left // smallest, self._max_strips - 1)      # strips on its left
                if left and not made:
                    continue
                before = best[int(left > 0):made + 1, left]
                rates = self._rates(chunk, left)[smallest - 1:]
                for right, rate in enumerate(rates, start=left + smallest):
                    after = best[int(left > 0) + 1:made + 2, right]
                    np.maximum(after, before + (right - left) * self.bin_width * rate, out=after)
            out[start:start + _CHUNK] = best[1:, n_bins].T
        return out

    def _strips(self, profiles: np.ndarray, n_strips: np.ndarray) -> List[List[int]]:
        """For each profile, the width bins at which its best ``n_strips`` strips are cut, from
        0 to the full width."""
        n_bins, smallest = self.n_width_bins, self._min_width
        out, together = [], max(1, _STRIPS // (n_bins + 1) ** 2)
        for start in range(0, len(profiles), together):
            chunk = profiles[start:start + together].swapaxes(0, 1)
            wanted = n_strips[start:start + together]
            gain = np.full((n_bins + 1, n_bins + 1, len(wanted)), -np.inf)     # [left, right)
            for left in range(n_bins - smallest + 1):
                width = np.arange(smallest, n_bins - left + 1) * self.bin_width
                gain[left, left + smallest:] = width[:, None] * self._rates(chunk, left)[
                    smallest - 1:]
            best, came_from = gain[0], []
            for _ in range(wanted.max() - 1):
                total = best[:, None] + gain
                came_from.append(total.argmax(axis=0))
                best = total.max(axis=0)
            for p, n in enumerate(wanted):
                cuts = [n_bins]
                for parents in reversed(came_from[:n - 1]):
                    cuts.append(int(parents[cuts[-1], p]))
                out.append([0] + cuts[::-1])
        return out

    # -- the plans ---------------------------------------------------------------------------

    def _blocks(self, known: np.ndarray, ndim: int):
        """What is known of the defects, a block of rows at a time (:data:`_BLOCK`)."""
        if known.ndim != ndim:
            raise ValueError(f"an array of shape {known.shape}: one row per plan is needed")
        rows = max(1, _BLOCK // ((int(self._set.max()) + 1) * (self.n_length_bins + 1)))
        return (known[k:k + rows] for k in range(0, len(known), rows))

    def plans(self, grades) -> List[GridPlan]:
        """For each row of ``grades`` (one grade per defect, 0 the best), a plan of the highest
        value; among equals, one with the fewest cuts."""
        out: List[GridPlan] = []
        for block in self._blocks(self._checked_grades(grades), 2):
            worst = self._profiles(block, np.maximum, 0)
            profiles, profile_of = np.unique(worst.reshape(-1, self.n_width_bins), axis=0,
                                             return_inverse=True)
            out += self._best(profiles, profile_of.reshape(worst.shape[:2]))
        return out

    def expected_plans(self, probabilities) -> List[GridPlan]:
        """For each row of ``probabilities`` (rows, defects, grades: the chance of each grade,
        best grade first), a plan of the highest expected value; among equals, one with the
        fewest cuts. The defects' grades are taken as independent: a piece is of grade g or
        better with the product of its defects' chances to be."""
        out: List[GridPlan] = []
        for block in self._blocks(self._chances_within(probabilities), 3):
            within = self._profiles(block, np.multiply, 1.0)
            rows, sets, *rest = within.shape
            out += self._best(within.reshape(rows * sets, *rest),
                              np.arange(rows * sets).reshape(rows, sets))
        return out

    def _best(self, profiles: np.ndarray, profile_of: np.ndarray) -> List[GridPlan]:
        """The best plan of each row; ``profile_of[row, set of defects]`` is the profile that
        the sheets holding these defects have in that row."""
        # What a sheet of each profile and length is worth, and with how many strips. A plan has
        # one piece more than it has cuts, so a price per piece charges its cuts, and the same
        # price once more to every plan.
        lengths = np.arange(self.n_length_bins + 1) * self.bin_length
        sheet = np.full((len(profiles), len(lengths)), -np.inf)
        n_strips = np.zeros(sheet.shape, dtype=np.uint16)
        for n, values in enumerate(self._strip_values(profiles).T, start=1):
            worth = values[:, None] * lengths - n * self._price
            better = worth > sheet
            np.copyto(sheet, worth, where=better)
            n_strips[better] = n
        sheets = [(row, a, b) for row, bounds in enumerate(self._length_cuts(sheet, profile_of))
                  for a, b in zip(bounds, bounds[1:])]
        rows, starts, ends = np.array(sheets).T
        k = profile_of[rows, self._set[self._first[starts], self._first[ends]]]
        out: List[List[Tuple[int, int, int, int]]] = [[] for _ in profile_of]
        for (row, a, b), ys in zip(sheets, self._strips(profiles[k], n_strips[k, ends - starts])):
            out[row] += [(a, b, y0, y1) for y0, y1 in zip(ys, ys[1:])]
        return [tuple(pieces) for pieces in out]

    def _length_cuts(self, sheet: np.ndarray, profile_of: np.ndarray) -> List[List[int]]:
        """For each set of grades, the length bins at which its best sheets are cut, from 0 to
        the full length; ``sheet[profile, length in bins]`` is what a sheet is worth."""
        rows = np.arange(len(profile_of))
        n_bins, smallest = self.n_length_bins, self._min_length
        best = np.full((len(rows), n_bins + 1), -np.inf)
        best[:, 0] = 0.0
        came_from = np.zeros((len(rows), n_bins + 1), dtype=int)
        for b in range(smallest, n_bins + 1):
            a = np.arange(b - smallest + 1)
            k = profile_of[:, self._set[self._first[a], self._first[b]]]
            total = best[:, a] + sheet[k, b - a]
            came_from[:, b] = total.argmax(axis=1)
            best[:, b] = total[rows, came_from[:, b]] + self._bonus[b]
        out = []
        for row in rows:
            bounds = [n_bins]
            while bounds[-1] > 0:
                bounds.append(int(came_from[row, bounds[-1]]))
            out.append(bounds[::-1])
        return out

    # -- what a plan is worth ----------------------------------------------------------------

    def inside(self, plan: GridPlan) -> np.ndarray:
        """(pieces, defects): whether each piece of a plan holds each defect."""
        a, b, y0, y1 = np.asarray(plan, dtype=int).reshape(-1, 4).T[:, :, None]
        return ((a <= self.x_cell) & (self.x_cell < b)
                & (y0 <= self.y_cell) & (self.y_cell < y1))

    def areas(self, plan: GridPlan) -> np.ndarray:
        """The area of each piece of a plan (m²)."""
        a, b, y0, y1 = np.asarray(plan, dtype=int).reshape(-1, 4).T
        return (b - a) * self.bin_length * (y1 - y0) * self.bin_width

    def piece_grades(self, plan: GridPlan, grades) -> np.ndarray:
        """The grade of each piece of a plan when its defects have ``grades``."""
        return np.where(self.inside(plan), self._checked_grades(grades), 0).max(
            axis=1, initial=0)

    def value(self, plan: GridPlan, grades) -> float:
        """A plan's value when its defects have ``grades``, which need not be those it was made
        with: its pieces' values minus the cost of its cuts."""
        return float(self.areas(plan) @ self.values[self.piece_grades(plan, grades)]
                     - self.cut_cost * n_cuts(plan))

    def piece_chances(self, plan: GridPlan, probabilities) -> np.ndarray:
        """(pieces, grades): the chance that each piece is of grade g or better when its defects'
        grades are independent, with these ``probabilities`` (defects, grades). It is 1 for the
        last grade."""
        within = self._chances_within(probabilities)
        chance = np.where(self.inside(plan)[:, :, None], within, 1.0).prod(axis=1)
        return np.column_stack([chance, np.ones(len(chance))])

    def expected_piece_values(self, plan: GridPlan, probabilities) -> np.ndarray:
        """What each piece of a plan is worth on average, with the same chances."""
        steps = np.append(self.values[:-1] - self.values[1:], self.values[-1])
        return self.areas(plan) * (self.piece_chances(plan, probabilities) @ steps)

    def expected_value(self, plan: GridPlan, probabilities) -> float:
        """A plan's expected value, with the same chances: its pieces' minus its cuts'."""
        return float(self.expected_piece_values(plan, probabilities).sum()
                     - self.cut_cost * n_cuts(plan))


def n_cuts(plan: GridPlan) -> int:
    """The cuts of a plan: one between two sheets, and one between two strips of a sheet."""
    return len(plan) - 1


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def compute_cutting_plan(
    defects_df: pd.DataFrame,
    constraints: CuttingConstraints,
    coil_length: float,
    coil_width: float,
    quality_heatmap: Optional[np.ndarray] = None,
    change_point_hints: Optional[List[int]] = None,
    n_length_bins: int = 200,
    n_width_bins: int = 40,
    severity_col: str = "severity",
) -> CuttingPlan:
    """Compute an optimal 2D guillotine cutting plan.

    Stage 1: transversal cuts along the coil length.
    Stage 2: longitudinal cuts per sheet along the width.

    Grading is **defect-driven**: each candidate piece is graded by the
    maximum severity of defects within its bounds (not the heatmap).

    Parameters
    ----------
    defects_df : DataFrame
        Defects with columns ``x``, ``y``, and *severity_col*. A defect that is not on the
        coil, or has no severity, raises: a plan that ignored it would be wrong.
    constraints : CuttingConstraints
        Customer quality requirements and economic parameters.
    coil_length, coil_width : float
        Physical coil dimensions (metres).
    quality_heatmap : np.ndarray, optional
        Kept for visualisation; not used for grading.
    change_point_hints : list of int, optional
        Change-point indices from change-point detection.
    n_length_bins, n_width_bins : int
        Resolution of the candidate cut grid.
    severity_col : str
        Column with predicted severity in [0, 1].

    Returns
    -------
    CuttingPlan
        Optimised plan with pieces, cuts, value, and yield metrics.
    """
    severity = defects_df[severity_col].to_numpy(dtype=float)
    grades = severity_grades(severity, constraints.quality_thresholds)
    planner = CoilPlanner(defects_df["x"], defects_df["y"], coil_length, coil_width, constraints,
                          n_length_bins, n_width_bins, change_point_hints or ())
    plan = planner.plans(grades[None, :])[0]
    return describe(planner, plan, planner.piece_grades(plan, grades), severity, constraints)


def describe(planner: CoilPlanner, plan: GridPlan, piece_grades, severity,
             constraints: CuttingConstraints) -> CuttingPlan:
    """A plan of the grid in metres. ``piece_grades`` holds the grade of each piece, 0 the best,
    and ``severity`` that of each defect: a piece states its worst defect's."""
    severity = np.asarray(severity, dtype=float)
    coil_length, coil_width = planner.coil_length, planner.coil_width

    def metres(k: int, step: float, n_bins: int, size: float) -> float:
        return size if k == n_bins else k * step

    pieces: List[Piece] = []
    longitudinal: Dict[int, List[float]] = {}
    sheets = sorted({(a, b) for a, b, _, _ in plan})
    for (a, b, y0, y1), grade, held in zip(plan, piece_grades, planner.inside(plan)):
        x_s, x_e = (metres(k, planner.bin_length, planner.n_length_bins, coil_length)
                    for k in (a, b))
        y_s, y_e = (metres(k, planner.bin_width, planner.n_width_bins, coil_width)
                    for k in (y0, y1))
        cuts = longitudinal.setdefault(sheets.index((a, b)), [])
        if y0:
            cuts.append(y_s)
        pieces.append(Piece(
            x_start=x_s, x_end=x_e, y_start=y_s, y_end=y_e,
            grade=int(grade), grade_name=constraints.grade_names[grade],
            value=(x_e - x_s) * (y_e - y_s) * constraints.grade_values[grade],
            max_severity=float(severity[held].max(initial=0.0)),
            n_defects=int(held.sum()),
        ))

    total_value = sum(p.value for p in pieces)
    max_value = coil_length * coil_width * constraints.grade_values[0]
    by_name = {name: [p for p in pieces if p.grade_name == name]
               for name in constraints.grade_names}
    return CuttingPlan(
        pieces=pieces,
        total_value=total_value,
        max_possible_value=max_value,
        yield_pct=(total_value / max_value * 100.0) if max_value > 0 else 0.0,
        n_pieces=len(pieces),
        grade_distribution={name: len(held) for name, held in by_name.items()},
        area_by_grade={name: float(sum(p.area for p in held)) for name, held in by_name.items()},
        transversal_cuts=[p.x_start for p in pieces if p.x_start > 0 and p.y_start == 0],
        longitudinal_cuts=longitudinal,
        n_cuts=n_cuts(plan),
        cutting_cost=constraints.cut_cost * n_cuts(plan),
    )
