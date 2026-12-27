"""The error of a mean over simulated coils, when the runs of the loop and the images are samples.

A gain is measured on every coil of many layouts of the same images, for several runs of the loop.
Its mean over the coils would be another with other runs, with other images, or with other layouts
of the same images; only the last part shrinks as layouts are added. Rebuilding the coils from
resampled images, a layout or two at a time, gives the error of a mean over that many layouts, not
of the mean that is reported. :func:`error_of_mean` reads each part off the coils already planned:

* **runs**: the variance of the runs' means, over their number;
* **images**: the effect of each unit, a group of near-duplicate images, on the coil that holds it
  is fitted by least squares (a coil's gain on an intercept, its area and the units it holds). A
  unit drawn once more adds its effect ``b`` and a part ``n`` of a coil (:func:`coils_added`): it
  moves the mean by ``b - (mean - a) x n``, over the coils of a layout, with ``a`` the intercept.
  The variance follows, as in a bootstrap that draws the units of each class again, minus what the
  noise of the fit adds to it;
* **layouts**: the variance of the layouts' means, over their number.

This is the infinitesimal jackknife, corrected for its Monte Carlo noise (Wager, Hastie and Efron,
2014). How a unit's effect changes from run to run counts in the first two parts: twice. The
severity model is taken as given: what another campaign would have taught it is not in this error.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
from scipy import stats

#: With fewer coils the images' part is mostly noise: it can be 0, or many times too large. With
#: three a unit it is still known to about half its value only: a study takes more layouts.
LEAST_COILS_PER_UNIT = 3


@dataclass(frozen=True)
class Design:
    """The coils a mean is taken over: the layout and the area (m²) of each, which units each
    holds (coils, units), and of each unit its images and its stratum. A layout places every unit
    once, and no unit fills a coil alone. The strata are the classes: the images' error is that of
    a sample with these numbers of units of each class."""
    layout: np.ndarray
    area: np.ndarray
    holds: np.ndarray
    size: np.ndarray
    stratum: np.ndarray

    def __post_init__(self):
        layouts = np.unique(self.layout)
        if not all((self.holds[self.layout == k].sum(axis=0) == 1).all() for k in layouts):
            raise ValueError("a layout places every unit on one coil")
        if self.size.max() >= self.images_per_coil:
            raise ValueError(f"a unit of {self.size.max()} images fills a coil alone")
        if np.unique(self.stratum, return_counts=True)[1].min() < 2:
            raise ValueError("a stratum of one unit has no variance")

    @property
    def images_per_coil(self) -> float:
        return float(self.size.sum() * len(np.unique(self.layout)) / len(self.layout))


@dataclass(frozen=True)
class ErrorOfMean:
    """A mean over coils and its variance, part by part. ``noise`` is what the noise of the fit
    had added to the images' part, already taken off it: more layouts are needed where it is the
    larger of the two. ``dof`` are the degrees of freedom of the runs' part or of the layouts',
    the fewer; an images' part that a few units make has fewer still, and the interval is then
    too narrow."""
    mean: float
    runs: float
    images: float
    layouts: float
    noise: float
    dof: int

    @property
    def se(self) -> float:
        return float(np.sqrt(self.runs + self.images + self.layouts))

    def interval(self, inflation: float = 1.0, level: float = 0.95) -> Tuple[float, float]:
        """The Student interval of the mean, with its standard error times ``inflation``."""
        half = stats.t.ppf(0.5 + level / 2, self.dof) * self.se * inflation
        return self.mean - half, self.mean + half


def coils_added(design: Design) -> np.ndarray:
    """How many coils one more copy of each unit adds to a layout, to first order.

    A coil is closed once it holds enough images, so its last unit overshoots, a large one by more
    than a small one: with units of ``s`` images in a random order, a coil holds a constant plus
    ``sum(s^2) / 2 sum(s)`` images on average (the overshoot of a renewal process). One more unit
    adds its images to the layout, and lengthens the coils if it is larger than most."""
    size, per_coil = design.size.astype(float), design.images_per_coil
    overshoot = (size ** 2).sum() / (2 * size.sum())
    return size / per_coil * (1 + overshoot / per_coil) - size ** 2 / (2 * per_coil ** 2)


def unit_influences(gain: np.ndarray, design: Design) -> Tuple[np.ndarray, np.ndarray]:
    """How much each unit drawn once more moves the mean ``gain`` of the coils, times the coils of
    a layout and centred in its stratum; and the variance that the coils' noise gives it. A coil's
    noise grows with what it holds, so each is given its own, from its residual (HC2; MacKinnon
    and White, 1985): one noise for all would take too little off the images' part."""
    units = len(design.size)
    if len(gain) < LEAST_COILS_PER_UNIT * units:
        raise ValueError(f"{len(gain)} coils for {units} units: {LEAST_COILS_PER_UNIT} a unit are "
                         f"needed to tell their effects from the noise, so more layouts")
    X = np.column_stack([np.ones(len(gain)), design.area / design.area.mean() - 1.0, design.holds])
    fit = np.linalg.pinv(X.T @ X, hermitian=True) @ X.T             # (coefficients, coils)
    noise = (gain - X @ (fit @ gain)) ** 2 / (1.0 - np.einsum("ij,ji->i", X, fit))
    of = np.column_stack([coils_added(design), np.zeros(units), np.eye(units)])
    for s in np.unique(design.stratum):
        mine = design.stratum == s
        of[mine] -= of[mine].mean(axis=0)
    moves = of @ fit                                                # (units, coils)
    if not np.allclose(moves @ X, of):
        raise ValueError("these layouts do not tell the units apart: too few different layouts, "
                         "or units that always share a coil")
    return moves @ gain - gain.mean() * of[:, 0], moves ** 2 @ noise


def error_of_mean(gains: np.ndarray, design: Design) -> ErrorOfMean:
    """The mean of ``gains`` (coils, runs), and its error."""
    gains = np.asarray(gains, dtype=float)
    n_coils, n_runs = gains.shape
    of_coil = gains.mean(axis=1)
    moved, noise = unit_influences(of_coil, design)
    _, at = np.unique(design.layout, return_inverse=True)
    of_layout = np.bincount(at, of_coil) / np.bincount(at)
    _, of, units = np.unique(design.stratum, return_inverse=True, return_counts=True)
    weight = units[of] / (units[of] - 1) / (n_coils / len(of_layout)) ** 2
    seen, noise = float(weight @ moved ** 2), float(weight @ noise)
    return ErrorOfMean(float(gains.mean()), float(gains.mean(axis=0).var(ddof=1) / n_runs),
                       max(seen - noise, 0.0), float(of_layout.var(ddof=1) / len(of_layout)),
                       noise, min(n_runs, len(of_layout)) - 1)


def error_of_ratio(top: np.ndarray, bottom: np.ndarray, design: Design) -> ErrorOfMean:
    """The ratio of the means of ``top`` and ``bottom`` (coils, runs), and its error: that of the
    mean of ``top - ratio x bottom``, over the mean of ``bottom`` (the delta method)."""
    top, bottom = np.asarray(top, dtype=float), np.asarray(bottom, dtype=float)
    ratio = top.mean() / bottom.mean()
    error = error_of_mean(top - ratio * bottom, design)
    scale = bottom.mean() ** 2
    return ErrorOfMean(float(ratio), error.runs / scale, error.images / scale,
                       error.layouts / scale, error.noise / scale, error.dof)
