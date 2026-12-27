"""The cutting optimiser as it was first written, kept to check the one that replaced it.

It solves the width again for each sheet of the grid, and filters the defects again for each
strip: about a second a coil on the 20 x 5 grid of the pipeline, and a time that grows with the
square of each side of the grid. Cuts are free. A defect on the coil's far edges is in none of
its pieces.
"""
from __future__ import annotations

import numpy as np


def _piece_value(defects, x_start, x_end, y_start, y_end, constraints) -> float:
    mask = ((defects["x"] >= x_start) & (defects["x"] < x_end)
            & (defects["y"] >= y_start) & (defects["y"] < y_end))
    inside = defects.loc[mask, "severity"]
    grade = 0
    if not inside.empty:
        worst = float(inside.max())
        grade = sum(worst >= t for t in constraints.quality_thresholds)
    return (x_end - x_start) * (y_end - y_start) * constraints.grade_values[grade]


def _sheet_value(defects, x_start, x_end, coil_width, constraints, n_width_bins) -> float:
    bin_width = coil_width / n_width_bins
    min_bins = max(1, int(np.ceil(constraints.min_piece_width / bin_width)))
    sheet = defects[(defects["x"] >= x_start) & (defects["x"] < x_end)]
    dp = np.full(n_width_bins + 1, -np.inf)
    dp[0] = 0.0
    for j in range(min_bins, n_width_bins + 1):
        for k in range(0, j - min_bins + 1):
            if dp[k] > -np.inf:
                dp[j] = max(dp[j], dp[k] + _piece_value(sheet, x_start, x_end, k * bin_width,
                                                        j * bin_width, constraints))
    return float(dp[n_width_bins])


def best_value(defects, constraints, coil_length, coil_width, n_length_bins,
               n_width_bins) -> float:
    """The value of the best plan of free cuts; ``defects`` has columns x, y and severity."""
    bin_length = coil_length / n_length_bins
    min_bins = max(1, int(np.ceil(constraints.min_piece_length / bin_length)))
    dp = np.full(n_length_bins + 1, -np.inf)
    dp[0] = 0.0
    for i in range(min_bins, n_length_bins + 1):
        for j in range(0, i - min_bins + 1):
            if dp[j] > -np.inf:
                dp[i] = max(dp[i], dp[j] + _sheet_value(defects, j * bin_length, i * bin_length,
                                                        coil_width, constraints, n_width_bins))
    return float(dp[n_length_bins])
