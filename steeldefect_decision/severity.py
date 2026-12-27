"""The severity model: a defect's severity from its class and its area, and the chance of each
grade when the class itself is only known by a head's probabilities.

``image -> P(class) -> P(grade)``. A defect's severity depends on its class and on its annotated
area (the area is taken as measured: only the class is predicted). The model is P3's conformal
quantile regression (:class:`datamining.features.severity_intervals.ConformalSeverity`) on
(one-hot class, area), fitted on defects whose severity was measured, and calibrated on
near-duplicate groups that took no part in the fit.

**The chance of each grade given a class** is that of the median head's severity plus an error
drawn among the calibration errors (true minus predicted): a split conformal predictive
distribution. The errors are taken as the same for every class and area. **Given a head**, it is
the mixture of these over the classes, with the head's probabilities.

**Which groups fit and which calibrate is a draw**, and a plan should not hang on it: the model
averages :data:`SPLIT_SEEDS` splits. The chance of a grade is the mean of the splits', the
severity the median of theirs, and its interval goes from the median of their lower ends to the
median of their upper ends. A severity outside that interval is missed by more than half of the
splits. If each of them misses with a probability of at most ``ALPHA``, that happens with a
probability of at most ``2 x ALPHA``, however the splits depend on each other (Markov's
inequality): 80% is guaranteed where one split guarantees 90%. In practice it covers what one
split does or a little more: about nine severities in ten of the simulator's pool, on groups that
took no part in the fit (a test measures it).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Sequence, Tuple

import numpy as np

from datamining.features.severity_intervals import ConformalSeverity

#: The nominal miscoverage of each split's severity intervals (90% intervals).
ALPHA = 0.1
#: The share of the near-duplicate groups that calibrates a split instead of fitting it.
CALIBRATION_SHARE = 0.4
#: One split of the groups per seed: an odd number, so that a majority of them is defined.
SPLIT_SEEDS = tuple(range(11))


@dataclass(frozen=True)
class Split:
    """One split: the quantile regressions fitted on some groups, and the sorted errors (true
    minus predicted) of their median head on the others."""
    regression: ConformalSeverity
    errors: np.ndarray


@dataclass(frozen=True)
class SeverityModel:
    """A fitted severity model: the classes in the order of a head's probabilities, and the
    splits it averages."""
    class_names: Tuple[str, ...]
    splits: Tuple[Split, ...]

    def severity(self, classes, area) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The severity of defects of these classes (their positions in :attr:`class_names`)
        and areas: the median, and the two ends of its interval."""
        X = features(classes, area, len(self.class_names))
        of_split = [(s.regression.predict_mean(X), *s.regression.predict_interval(X))
                    for s in self.splits]
        return tuple(np.median(np.array(of_split), axis=0))

    def grades_given_class(self, area, thresholds: Sequence[float]) -> np.ndarray:
        """(defects, classes, grades): the chance of each grade, best first, of defects of these
        areas, were they of each class."""
        area = np.asarray(area, dtype=float)
        k, n = len(self.class_names), len(area)
        X = features(np.repeat(np.arange(k), n), np.tile(area, k), k)
        under = np.zeros((k * n, len(thresholds)))                 # the chance of a severity below
        for split in self.splits:
            median = split.regression.predict_mean(X)
            under += np.column_stack([np.searchsorted(split.errors, t - median, side="left")
                                      / len(split.errors) for t in thresholds])
        under /= len(self.splits)
        edges = np.column_stack([np.zeros(k * n), under, np.ones(k * n)])
        return np.diff(edges, axis=1).reshape(k, n, -1).swapaxes(0, 1)

    def grade_chances(self, class_probabilities, area, thresholds: Sequence[float]) -> np.ndarray:
        """(..., defects, grades): the chance of each grade of defects of these areas, with the
        chance ``class_probabilities`` (..., defects, classes) of each class."""
        p = np.asarray(class_probabilities, dtype=float)
        if p.shape[-2:] != (len(area), len(self.class_names)):
            raise ValueError(f"class probabilities of shape {p.shape} for {len(area)} defects "
                             f"and {len(self.class_names)} classes")
        if not (p >= 0).all() or not np.allclose(p.sum(axis=-1), 1.0, atol=1e-4):
            raise ValueError("a defect's class probabilities are not negative and sum to 1")
        given = self.grades_given_class(area, thresholds)
        return np.einsum("...nk,nkg->...ng", p / p.sum(axis=-1, keepdims=True), given)

    @property
    def sha256(self) -> str:
        """A digest of what the model predicts from: of each split, its regressions, its
        interval's inflation and its errors."""
        digest = hashlib.sha256("\n".join(self.class_names).encode("utf-8"))
        for split in self.splits:
            regression = split.regression
            for head in (regression.q_lo, regression.q_med, regression.q_hi):
                digest.update(bytes(head.get_booster().save_raw(raw_format="json")))
            digest.update(np.float64(regression._conformity_quantile).tobytes())
            digest.update(split.errors.astype("<f8").tobytes())
        return digest.hexdigest()


def features(classes: Sequence[int], area: Sequence[float], n_classes: int) -> np.ndarray:
    """What the regressions read of each defect: its one-hot class, then its area."""
    return np.column_stack([np.eye(n_classes)[np.asarray(classes, dtype=int)],
                            np.asarray(area, dtype=float)])


def calibration_groups(groups: Sequence, seed: int, share: float = CALIBRATION_SHARE) -> set:
    """The near-duplicate groups that calibrate a split: a share of them, drawn at random."""
    names = np.unique(np.asarray(groups))
    n = int(round(share * len(names)))
    if not 0 < n < len(names):
        raise ValueError(f"{len(names)} near-duplicate group(s) cannot be shared between a fit "
                         f"and a calibration")
    return set(np.random.default_rng(seed).permutation(names)[:n].tolist())


def fit(classes: Sequence[int], area: Sequence[float], severity: Sequence[float],
        groups: Sequence, class_names: Sequence[str],
        seeds: Sequence[int] = SPLIT_SEEDS) -> SeverityModel:
    """The severity model of defects of these ``classes`` (positions in ``class_names``), areas
    and measured severities. ``groups`` names each defect's near-duplicate group: the crops of
    one region are fitted together or calibrate together. ``seeds`` draw the splits."""
    area, severity = np.asarray(area, dtype=float), np.asarray(severity, dtype=float)
    if not len(classes) == len(area) == len(severity) == len(groups):
        raise ValueError("one class, one area, one severity and one group per defect are needed")
    X = features(classes, area, len(class_names))
    splits = []
    for seed in seeds:
        held = calibration_groups(groups, seed)
        calibrates = np.array([g in held for g in np.asarray(groups).tolist()])
        regression = ConformalSeverity(alpha=ALPHA, random_state=seed, n_jobs=1)
        regression.fit(X[~calibrates], severity[~calibrates], X[calibrates], severity[calibrates])
        errors = np.sort(severity[calibrates] - regression.predict_mean(X[calibrates]))
        splits.append(Split(regression, errors.astype(float)))
    return SeverityModel(tuple(class_names), tuple(splits))
