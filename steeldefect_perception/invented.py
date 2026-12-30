"""Invented sets of vectors, to try :mod:`steeldefect_perception.outside` before it reads real ones.

A vector is the sum of where its set lies, of the mean of its defect, of one of the three kinds of
its defect, of what the units that follow it share with it, and of a part of its own. Its 384
coordinates have the spectrum that the README gives for DINOv2's vectors of NEU-DET (50 components
hold 86% of the variance, 118 hold 95%), and :data:`APART` was set on two figures that it gives too:
the loop's learning curve, and the AUROC of a defect that the head never saw. It is a world where
the size of an effect is known, never a forecast of what the real images give.
"""
from __future__ import annotations

from typing import Dict, Mapping, Sequence

import numpy as np

from steeldefect_perception.outside import D, Units, seen_from

SIZE = 384
#: The variance of the means of the defects, for a variance of 1 within a defect: as on NEU-DET, and
#: when the defects are harder to tell apart.
APART = {"as on NEU-DET": 0.5, "harder": 0.2}
#: Of the variance within a defect, the share that lies between its three kinds; of the rest, the
#: share that the units of a run have in common; and the units in a run.
KINDS, SHARED, RUN = 0.4, 0.3, 9
#: The share of the images that are under the name of another defect of their set.
ODD = 0.015


class World:
    """Sets of images whose vectors are drawn at will. ``sizes``: the units of each defect of each
    set, ``D`` among them. ``carried``: the share of the mean of ``D`` that is the same in every
    set; at 0, its name carries nothing from a set to another. ``same_kinds``: its three kinds are
    the same too, and nothing but the place of the sets tells an outside image from the line's."""

    def __init__(self, sizes: Mapping[str, Mapping[str, int]], rng: np.random.Generator,
                 carried: float, same_kinds: bool = False, apart: float = APART["as on NEU-DET"]):
        self.sizes, self.rng = sizes, rng
        spread = (np.arange(SIZE) + 14.0) ** -2.19
        self._spread = np.sqrt(spread / spread.sum())
        self._turn = np.linalg.qr(rng.normal(size=(SIZE, SIZE)))[0]
        common, kinds = self._some(1) * apart ** 0.5, self._some(3) * KINDS ** 0.5
        self._at, self._means, self._kinds = {}, {}, {}
        for of, defects in sizes.items():
            self._at[of] = self._some(1)
            for name in defects:
                mean, its = self._some(1) * apart ** 0.5, self._some(3) * KINDS ** 0.5
                if name == D:
                    mean = carried ** 0.5 * common + (1 - carried) ** 0.5 * mean
                    its = kinds if same_kinds else its
                self._means[of, name], self._kinds[of, name] = mean, its

    def _some(self, n: int) -> np.ndarray:
        return self.rng.normal(size=(n, SIZE)) * self._spread

    def draw(self, of: str, name: str, n: int) -> np.ndarray:
        """``n`` new units of a defect of a set, those of a run one after the other."""
        defects, out = list(self.sizes[of]), np.empty((n, SIZE))
        shown = np.where(self.rng.random(n) < ODD, self.rng.integers(0, len(defects), n),
                         defects.index(name))
        kind, run = self.rng.integers(0, 3, n), np.arange(n) // RUN
        for k, defect in enumerate(defects):
            is_it = shown == k
            out[is_it] = self._means[of, defect] + self._kinds[of, defect][kind[is_it]]
        rest = 1 - KINDS
        out += self._some(run[-1] + 1)[run] * (rest * SHARED) ** 0.5
        out += self._some(n) * (rest * (1 - SHARED)) ** 0.5
        return (self._at[of] + out) @ self._turn

    def line(self, of: str, blocks: Mapping[str, Sequence[int]]) -> Dict[str, Units]:
        """A line of the set ``of``: as many units of each defect as it has blocks for."""
        return {name: Units(self.draw(of, name, len(its)), np.asarray(its))
                for name, its in blocks.items()}

    def outside(self, sets: Sequence[str]) -> Dict[str, Dict[str, np.ndarray]]:
        """The other sets, each seen from its usual defects."""
        drawn = {of: {name: self.draw(of, name, n) for name, n in self.sizes[of].items()}
                 for of in sets}
        return {of: {name: seen_from([v for c, v in its.items() if c != D])(vectors)
                     for name, vectors in its.items()} for of, its in drawn.items()}
