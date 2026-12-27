"""What the coil simulator's rule makes of the images: the severity it drew for each, and the
chance of each quality grade before it draws.

The simulator (``steeldefect_simulator.coils``) gives an image the severity of its class's base
times ``0.5 + 0.8 x area``, plus a Gaussian noise and, for some images, an outlier's shift. The
draw is the simulator's, not the image's: two models are compared with it integrated out, exactly,
rather than for the one draw that the manifest froze. A scrap band, which raises the severity of
every defect of a stretch of the coil, is no property of a defect: it is left to the valuation of
a plan (:mod:`steeldefect_decision.regret`).

This is the answer key. An evaluation reads it (:mod:`steeldefect_decision.regret`), and the
images that teach the severity model come from it, with the severities that a campaign would have
measured; nothing that makes a plan for a coil may.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import norm

from steeldefect_simulator import coils as sim

#: The simulator's classes, in the order of a head's probabilities.
CLASSES: Tuple[str, ...] = tuple(sorted(sim.BASE_SEVERITY))


def _integral_of_cdf(z: np.ndarray) -> np.ndarray:
    """An antiderivative of the standard normal's distribution function."""
    return z * norm.cdf(z) + norm.pdf(z)


def severity_below(threshold: float, mean: np.ndarray) -> np.ndarray:
    """The chance that the rule's severity is under ``threshold``, for its value ``mean`` without
    noise: a normal, shifted with probability ``OUTLIER_P`` by a uniform draw."""
    sd, (low, high) = sim.SEVERITY_NOISE_SD, sim.OUTLIER_SHIFT
    z = (threshold - np.asarray(mean, dtype=float)) / sd
    shifted = sd / (high - low) * (_integral_of_cdf(z - low / sd) - _integral_of_cdf(z - high / sd))
    return (1.0 - sim.OUTLIER_P) * norm.cdf(z) + sim.OUTLIER_P * shifted


def grade_chances(class_names: Sequence[str], area: Sequence[float], thresholds: Sequence[float],
                  base: Optional[Mapping[str, float]] = None) -> np.ndarray:
    """(defects, grades): the chance of each grade, best first, of defects of these classes and
    areas, out of a scrap band. ``base`` replaces the classes' base severities.

    Thresholds lie in (0, 1): the rule's clipping to [0, 1] moves no severity across one."""
    thresholds = np.asarray(thresholds, dtype=float)
    if not ((thresholds > 0) & (thresholds < 1)).all():
        raise ValueError(f"thresholds {thresholds.tolist()}: a severity is clipped to [0, 1]")
    base = base or sim.BASE_SEVERITY
    mean = np.array([base[c] for c in class_names], dtype=float) * (
        0.5 + 0.8 * np.asarray(area, dtype=float))
    below = [severity_below(t, mean) for t in thresholds]
    chances = np.diff(np.column_stack([np.zeros(len(mean)), *below, np.ones(len(mean))]), axis=1)
    return np.maximum(chances, 0.0)                 # a grade out of reach: 0, to a rounding


@dataclass(frozen=True)
class Images:
    """Images as the rule sees them, one defect each: the class, the annotated area (the share of
    the image its boxes cover), the near-duplicate group, and the rule's two draws."""
    image_id: np.ndarray
    class_name: np.ndarray
    area: np.ndarray
    group: np.ndarray
    noise: np.ndarray
    outlier: np.ndarray

    def __len__(self) -> int:
        return len(self.image_id)

    def take(self, rows) -> "Images":
        return Images(*(getattr(self, f.name)[rows] for f in fields(self)))

    @property
    def classes(self) -> np.ndarray:
        """The position of each image's class in :data:`CLASSES`."""
        return np.searchsorted(CLASSES, self.class_name)

    def severity(self, base: Optional[Mapping[str, float]] = None) -> np.ndarray:
        """The severity the rule drew for each image, out of a scrap band. With another ``base``,
        the noise and the outliers stay those that were drawn."""
        return sim.severity_rule(self.class_name, self.area, self.noise, self.outlier, base)

    def grade_chances(self, thresholds: Sequence[float],
                      base: Optional[Mapping[str, float]] = None) -> np.ndarray:
        """(images, grades): the chance of each grade before the rule draws."""
        return grade_chances(self.class_name, self.area, thresholds, base)


def images_of(frames: Mapping, subset: str) -> Images:
    """The images of one subset (``pool``, ``ab_slice`` or ``test``) of the simulator's manifest
    (``steeldefect_simulator.manifest.read``), in the order of their ids."""
    of = frames["images"]
    of = of[of["subset"] == subset].sort_values("image_id", kind="stable")
    if of.empty:
        raise ValueError(f"the manifest has no image in the subset {subset!r}")
    columns = ("image_id", "class_name", "defect_area", "group", "severity_noise",
               "severity_outlier")
    return Images(*(of[c].to_numpy() for c in columns))


def in_scrap_band(frames: Mapping, images: Images, alpha: float) -> np.ndarray:
    """Whether a scrap band covers each image on the manifest's stored layout ``alpha``."""
    layout = frames["layouts"]
    layout = layout[layout["layout_alpha"] == alpha].set_index("image_id")
    if layout.empty:
        raise ValueError(f"the manifest has no layout of alpha {alpha}")
    return layout.loc[images.image_id, "in_scrap_band"].to_numpy(dtype=bool)


def taught_images(frames: Mapping, alpha: float) -> Images:
    """The images that teach the severity model: the simulator's pool, without those a scrap
    band covers on the stored layout ``alpha``. A band raises the severity of all it covers: what
    it does to a coil is no property of the defects it falls on, and a model that learned from
    them would give every defect a chance of scrap that is the band's.

    The model knows the class and the severity of nearly all the pool's images, when a head knows
    a few labels: a severity model comes from an earlier campaign. It is the same for every head,
    so it favours none."""
    pool = images_of(frames, "pool")
    return pool.take(~in_scrap_band(frames, pool, alpha))
