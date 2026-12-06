"""Distinct colours for categories: clusters, classes, groups.

Several plots resampled tab10 (or Set2) to k colours, which gives at most 10 (or 8)
distinct colours: the flatness pipeline's 14 clusters shared 10 colours. Others switched
to tab20 past 10 categories, and repeated colours past 20.
"""
from __future__ import annotations

import numpy as np


def categorical_colors(n: int) -> np.ndarray:
    """``n`` distinct RGBA colours, shape (n, 4).

    tab10 up to 10 categories, tab20 up to 20, tab20 + tab20b + tab20c up to 60, then
    ``n`` evenly spaced hues.
    """
    import matplotlib
    from matplotlib.colors import to_rgba_array

    if n <= 0:
        return np.empty((0, 4))
    if n <= 10:
        base = list(matplotlib.colormaps["tab10"].colors)
    elif n <= 20:
        base = list(matplotlib.colormaps["tab20"].colors)
    elif n <= 60:
        base = [c for name in ("tab20", "tab20b", "tab20c")
                for c in matplotlib.colormaps[name].colors]
    else:
        return matplotlib.colormaps["hsv"](np.linspace(0.0, 1.0, n, endpoint=False))
    return to_rgba_array(base[:n])
