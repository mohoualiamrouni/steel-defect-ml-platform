"""Which pairs of the pixel search are near-duplicates: thresholds set by target and decoy.

The search (:mod:`neardup`) correlates every pair as it is, and every same-class pair under
the seven other symmetries of the square. NEU-DET holds turned copies but no mirrored one,
so the mirror symmetries serve as decoys: what they find is chance between two real
textures of one class. For each family of targets (:data:`FAMILIES`: crops that overlap,
turned copies), the threshold is the smallest hundredth at which the estimated false
discovery rate (Elias and Gygi, Nature Methods 2007) is at most :data:`FDR_LEVEL`
(``docs/simulator.md``, Amendment 2).

The thresholds live here, apart from the search, so that the search's caches, keyed on its
code, stay valid.
"""
from __future__ import annotations

from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np

FAMILIES: Dict[str, Tuple[str, ...]] = {
    "identity": ("identity",),
    "rotations": ("rot90", "rot180", "rot270"),
}
DECOYS: Tuple[str, ...] = ("flip_rows", "flip_columns", "transpose", "antitranspose")
FDR_LEVEL = 0.05
#: The thresholds tried, in hundredths.
GRID = tuple(k / 100 for k in range(90, 101))


def fdr_table(same_class: Mapping[str, np.ndarray], family: Sequence[str],
              decoys: Sequence[str] = DECOYS, grid: Sequence[float] = GRID) -> List[Dict]:
    """For each threshold of ``grid``: the family's same-class links at or above it, the
    mean count of each decoy, and the estimated false discovery rate (the mean decoy count
    times the number of symmetries of the family, over the links; 0 without link).

    ``same_class`` maps a symmetry to the peaks of the same-class pairs under it (NaN where
    not searched, ignored)."""
    out = []
    for t in grid:
        links = int(sum(np.sum(np.nan_to_num(same_class[s], nan=-1.0) >= t) for s in family))
        per_decoy = [int(np.sum(np.nan_to_num(same_class[d], nan=-1.0) >= t)) for d in decoys]
        expected = float(np.mean(per_decoy)) * len(family)
        out.append({"threshold": round(float(t), 2), "links": links,
                    "decoys": dict(zip(decoys, per_decoy)),
                    "expected_false": round(expected, 2),
                    "fdr": round(expected / links, 4) if links else 0.0})
    return out


def family_threshold(table: Sequence[Dict], level: float = FDR_LEVEL) -> float:
    """The smallest threshold of the table whose estimated false discovery rate is at most
    ``level`` (the largest of the grid if none is)."""
    for row in table:
        if row["fdr"] <= level:
            return row["threshold"]
    return table[-1]["threshold"]


def thresholds(same_class: Mapping[str, np.ndarray], level: float = FDR_LEVEL
               ) -> Tuple[Dict[str, float], Dict[str, List[Dict]]]:
    """The threshold of each family, and the table it was read from."""
    tables = {name: fdr_table(same_class, members) for name, members in FAMILIES.items()}
    return {name: family_threshold(t, level) for name, t in tables.items()}, tables


def links(results: Mapping[str, np.ndarray], tau: Mapping[str, float]
          ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """The near-duplicate links: ``(pairs (m, 2), peak, shift (m, 2), symmetry)``, one row per
    pair and target symmetry at or above its family's threshold, sorted.

    ``results`` maps a symmetry to its ``(n, n, 3)`` array (peak, dy, dx; NaN where not
    searched); decoys never make a link."""
    rows = []
    for family, members in FAMILIES.items():
        for symmetry in members:
            arr = results[symmetry]
            peak = np.nan_to_num(arr[:, :, 0], nan=-1.0)
            for i, j in np.argwhere(peak >= tau[family]):
                rows.append((int(i), int(j), symmetry, float(arr[i, j, 0]), int(arr[i, j, 1]),
                             int(arr[i, j, 2])))
    rows.sort(key=lambda r: (r[0], r[1], r[2]))
    if not rows:
        return np.zeros((0, 2), int), np.zeros(0), np.zeros((0, 2), int), []
    return (np.array([(r[0], r[1]) for r in rows]), np.array([r[3] for r in rows]),
            np.array([(r[4], r[5]) for r in rows]), [r[2] for r in rows])
