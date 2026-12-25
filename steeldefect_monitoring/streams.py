"""Reference and current cohorts drawn from a population of images grouped in near-duplicate
units (NEU-DET's overlapping crops, ``steeldefect_simulator.manifest``'s ``group``).

The permutation test of :mod:`.drift` is exact when the pooled cohorts are exchangeable. Images
drawn at random from a finite population are, near-duplicates or not: which of them is reference
and which current is a random split (:func:`draw_images`). A monitor does not see such cohorts:
a time window holds every crop of the coils that passed in it, so its cohort is made of whole
units (:func:`draw_whole_units`), and of whole coils (:func:`draw_coils`). Crops of one unit are
more alike than images of different units, and a coil's images share its class mixture; units
and coils then stay together in the observed split while the permutations break them apart: the
test compares images where the units or the coils are what varies, and it raises false alarms.
:func:`draw` takes distinct units for the two cohorts and one image per unit, uniformly within
the unit, which makes cohorts of random units exchangeable again; it does not remove the coils'
differences. Permuting whole coils (``mmd_test``'s groups) is exact when the coils are drawn at
random, and a monitor knows the coils (the OBT's ``coil_id``), not the near-duplicate units.

A class-prior drift (``prior=(c, lam)``) draws ``round(lam * n)`` of the current cohort's units
among the units that hold an image of class ``c`` (and that image), the rest as usual.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np


class Population:
    """The images (rows of the embedding matrices), their unit and their class."""

    def __init__(self, unit_of, class_of=None):
        self.unit_of = np.asarray(unit_of)
        self.class_of = None if class_of is None else np.asarray(class_of)
        if self.class_of is not None and len(self.class_of) != len(self.unit_of):
            raise ValueError("one class per image")
        self.units, inverse = np.unique(self.unit_of, return_inverse=True)
        self._members = [np.flatnonzero(inverse == k) for k in range(len(self.units))]

    def __len__(self) -> int:
        return len(self.unit_of)

    @property
    def n_units(self) -> int:
        return len(self.units)

    def members(self, unit: int) -> np.ndarray:
        """The image rows of unit number ``unit`` (an index into :attr:`units`)."""
        return self._members[unit]


def _one_per_unit(population: Population, units, rng: np.random.Generator,
                  among=None) -> np.ndarray:
    rows = []
    for u in units:
        members = population.members(u)
        if among is not None:
            members = members[np.isin(members, among)]
        rows.append(members[rng.integers(len(members))])
    return np.asarray(rows, dtype=int)


def draw(population: Population, m: int, n: int, rng: np.random.Generator,
         prior: Optional[Tuple[object, float]] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Rows of a reference cohort of ``m`` units and a current one of ``n`` other units, one
    image per unit."""
    if m + n > population.n_units:
        raise ValueError(f"{m} + {n} units from a population of {population.n_units}")
    order = rng.permutation(population.n_units)
    reference_units = order[:m]
    rest = order[m:]
    if prior is None:
        current_units, current_rows = rest[:n], None
    else:
        if population.class_of is None:
            raise ValueError("a class-prior drift needs the images' classes")
        target, lam = prior
        if not 0 <= lam <= 1:
            raise ValueError(f"lambda {lam}")
        k = int(round(lam * n))
        of_class = np.flatnonzero(population.class_of == target)
        holding = np.array([u for u in rest if np.isin(population.members(u), of_class).any()],
                           dtype=int)
        if len(holding) < k:
            raise ValueError(f"{len(holding)} units of class {target!r} left for {k}")
        chosen = rng.permutation(holding)[:k]
        others = np.array([u for u in rest if u not in set(chosen.tolist())], dtype=int)
        filler = rng.permutation(others)[:n - k]
        current_rows = np.r_[_one_per_unit(population, chosen, rng, among=of_class),
                             _one_per_unit(population, filler, rng)]
        current_units = np.r_[chosen, filler]
    reference_rows = _one_per_unit(population, reference_units, rng)
    if current_rows is None:
        current_rows = _one_per_unit(population, current_units, rng)
    return reference_rows, current_rows


def draw_images(population: Population, m: int, n: int,
                rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """Rows of two disjoint cohorts of ``m`` and ``n`` images drawn uniformly, units ignored."""
    if m + n > len(population):
        raise ValueError(f"{m} + {n} images from {len(population)}")
    order = rng.permutation(len(population))
    return order[:m], order[m:m + n]


def draw_whole_units(population: Population, m_units: int, n_units: int,
                     rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """Rows of every image of ``m_units`` units (reference) and of ``n_units`` other units
    (current): cohorts as a time window gives them."""
    if m_units + n_units > population.n_units:
        raise ValueError(f"{m_units} + {n_units} units from a population of {population.n_units}")
    order = rng.permutation(population.n_units)
    rows = [np.concatenate([population.members(u) for u in units])
            for units in (order[:m_units], order[m_units:m_units + n_units])]
    return rows[0], rows[1]


def draw_coils(coil_of, rows, reference_coils: int, current_coils: int,
               rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``reference_coils`` and ``current_coils`` distinct coils drawn at random among the coils
    of ``rows`` (``coil_of[row]``): the rows of every image of each cohort's coils, and the coil
    of each row. A fixed number of coils per cohort keeps the coils exchangeable (a rule that
    stops at a number of images does not)."""
    rows = np.asarray(rows)
    coil_of = np.asarray(coil_of)
    coils = np.unique(coil_of[rows])
    if reference_coils + current_coils > len(coils):
        raise ValueError(f"{reference_coils} + {current_coils} coils from {len(coils)}")
    order = rng.permutation(len(coils))
    picked = (coils[order[:reference_coils]],
              coils[order[reference_coils:reference_coils + current_coils]])
    out = [rows[np.isin(coil_of[rows], chosen)] for chosen in picked]
    return out[0], out[1], coil_of[out[0]], coil_of[out[1]]


def one_per_unit(rows, unit_of, rng: np.random.Generator) -> np.ndarray:
    """One of ``rows`` per unit of ``unit_of`` (uniformly within the unit), in the order of the
    units' first rows."""
    rows = np.asarray(rows)
    units = np.asarray(unit_of)[rows]
    _, first = np.unique(units, return_index=True)
    kept = []
    for unit in units[np.sort(first)]:
        members = rows[units == unit]
        kept.append(members[rng.integers(len(members))])
    return np.asarray(kept, dtype=int)
