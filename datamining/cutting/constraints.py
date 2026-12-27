"""What the cutting optimiser is given: the smallest piece, the grades and their values, and the
cost of a cut.

A piece's grade is that of the **worst defect** (highest severity) it holds: a single critical
defect downgrades the whole piece.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass
class CuttingConstraints:
    """Customer quality requirements for cutting optimisation.

    Attributes
    ----------
    min_piece_length : float
        Minimum acceptable piece length in metres.
    min_piece_width : float
        Minimum acceptable piece width in metres.
    quality_thresholds : tuple of float
        Ascending severity boundaries between grades.
        Applied to the **maximum defect severity** within a piece.
    grade_values : tuple of float
        Economic value (EUR/m²) for each grade, best grade first; no grade is worth more
        than a better one.
    grade_names : tuple of str
        Human-readable grade labels.
    cut_cost : float
        What each cut costs (EUR), transversal or longitudinal: with ``grade_values`` as
        they are (1.0 for grade A), the square metres of grade A it is worth. 0, the
        default, makes cuts free: a plan then makes every cut that raises its pieces' value,
        however little.
    """

    min_piece_length: float = 5.0
    min_piece_width: float = 0.3
    quality_thresholds: Tuple[float, ...] = (0.20, 0.40, 0.60)
    grade_values: Tuple[float, ...] = (1.0, 0.7, 0.4, 0.05)
    grade_names: Tuple[str, ...] = ("A", "B", "C", "scrap")
    cut_cost: float = 0.0

    def __post_init__(self) -> None:
        if not (len(self.grade_values) == len(self.grade_names)
                == len(self.quality_thresholds) + 1):
            raise ValueError(f"{len(self.quality_thresholds)} thresholds separate "
                             f"{len(self.quality_thresholds) + 1} grades, not "
                             f"{len(self.grade_values)} values and {len(self.grade_names)} names")
        if any(a >= b for a, b in zip(self.quality_thresholds, self.quality_thresholds[1:])):
            raise ValueError(f"the thresholds {self.quality_thresholds} do not ascend")
        if any(a < b for a, b in zip(self.grade_values, self.grade_values[1:])):
            raise ValueError(f"the values {self.grade_values} rise from a grade to a worse one")
        if not 0 <= self.cut_cost < math.inf:
            raise ValueError(f"a cut costs {self.cut_cost}: the cost must be finite, and not "
                             f"negative")


def severity_grades(severity, thresholds: Tuple[float, ...]) -> np.ndarray:
    """The grade of each severity, 0 (best) to ``len(thresholds)`` (scrap): the number of
    thresholds it reaches."""
    severity = np.asarray(severity, dtype=float)
    if np.isnan(severity).any():
        raise ValueError(f"{int(np.isnan(severity).sum())} defect(s) have no severity: a plan "
                         f"cannot grade them")
    return np.searchsorted(np.asarray(thresholds, dtype=float), severity, side="right")
