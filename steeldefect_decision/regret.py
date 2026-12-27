"""What a coil is worth when it is cut by a plan made from a model's predictions, on average over
the coil simulator's own draws.

The images of one subset are placed on simulated coils, many times, each on other coils: a layout
(:func:`layout`). On each coil, what a policy believes of the defects
(:func:`steeldefect_decision.planning.believed_grades`) gives a plan, and the plan is valued under
the simulator's rule (:func:`values`), in m² of grade A.

The regret of a model on a coil is what the best plan is worth, had the severities been known,
minus what the plan made from the model's predictions is worth. Most of it is no model's fault: the
rule's noise, and the scrap band that some coils have, cannot be foreseen, and a model that names
every defect right has a regret too. What a model's errors cost is the loss against the plan made
with the true classes, and two models are compared by the difference of their regrets. In both the
best plan cancels, and what is left is a difference of plans' values, from which the rule's draws
are integrated out, exactly. The rule draws the severity of an image once, for every layout: left
in, that one draw would hide what separates two models, however many the layouts.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Mapping, Optional, Sequence, Tuple

import numpy as np

from datamining.cutting.constraints import CuttingConstraints, severity_grades
from datamining.cutting.guillotine_optimizer import CoilPlanner, GridPlan, n_cuts
from steeldefect_decision import planning, severity, truth
from steeldefect_decision.inference import Design
from steeldefect_simulator import coils as sim


@dataclass(frozen=True)
class World:
    """One rule of the simulator, for images to plan for: its classes' ``base`` severities, the
    severity model that the severities it draws taught, and the chance (images, grades) that it
    gives to each grade. A model that another rule taught would be wrong of the severities, and a
    better head could then make worse plans."""
    base: Mapping[str, float]
    model: severity.SeverityModel
    chances: np.ndarray


def world(taught: truth.Images, planned: truth.Images, thresholds: Sequence[float],
          base: Optional[Mapping[str, float]] = None,
          seeds: Sequence[int] = severity.SPLIT_SEEDS) -> World:
    """The rule with the ``base`` severities (default: the simulator's): what it teaches with the
    images ``taught``, and the chances it gives to the images ``planned``. No near-duplicate group
    is in both: a model that has learned the severities of the images it plans for would flatter
    its plans where these severities value them (:attr:`Worth.drawn`, :attr:`Worth.regret`)."""
    both = np.intersect1d(taught.group, planned.group)
    if both.size:
        raise ValueError(f"{both.size} near-duplicate group(s) teach the severity model and are "
                         f"planned")
    base = dict(base or sim.BASE_SEVERITY)
    return World(base, taught_model(taught, base, seeds), planned.grade_chances(thresholds, base))


def taught_model(images: truth.Images, base: Optional[Mapping[str, float]] = None,
                 seeds: Sequence[int] = severity.SPLIT_SEEDS) -> severity.SeverityModel:
    """The severity model that these images teach, by the severity that the rule drew for each.
    With another ``base`` the rule is another one, and so are the severities."""
    return severity.fit(images.classes, images.area, images.severity(base), images.group,
                        truth.CLASSES, seeds)


@dataclass(frozen=True)
class Placed(planning.Coil):
    """A simulated coil. Of each defect: the unit it was drawn with (see :func:`layout`), whether
    the scrap band that the layout drew covers it, and its severity: the one that the rule drew
    for the image, the same on every layout, raised where the band covers it."""
    unit: np.ndarray
    in_band: np.ndarray
    severity: np.ndarray


def units_of(images: truth.Images) -> np.ndarray:
    """The number of each image's near-duplicate group, among the sorted groups."""
    return np.unique(images.group, return_inverse=True)[1]


def class_of_units(unit: np.ndarray, classes: np.ndarray) -> np.ndarray:
    """(units,): the class that each unit is counted under, as the simulator does: the most
    frequent among its images, the first on a tie. ``unit`` and ``classes`` say those of each
    image."""
    counts = np.zeros((unit.max() + 1, len(truth.CLASSES)), dtype=int)
    np.add.at(counts, (unit, classes), 1)
    return counts.argmax(axis=1)


def layout(images: truth.Images, subset: str, alpha: float, disposition: int,
           units: Optional[Sequence[int]] = None,
           base: Optional[Mapping[str, float]] = None) -> List[Placed]:
    """The coils of one layout of the images, by near-duplicate group, on the simulator's streams
    of ``subset``. ``units``, a resample of the groups' numbers, replaces them all: a group drawn
    twice is two units, placed apart. ``base`` is that of the :class:`World` the severities are
    drawn in (default: the simulator's)."""
    unit = units_of(images)
    if units is None:
        rows = np.arange(len(images))
    else:
        members = [np.flatnonzero(unit == u) for u in units]
        rows = np.concatenate(members)
        unit = np.repeat(np.arange(len(units)), [len(m) for m in members])
    drawn = sim.layout(list(range(len(rows))), images.class_name[rows], unit, subset, alpha,
                       images.severity(base)[rows], disposition=disposition,
                       classes=list(truth.CLASSES))
    out = []
    for coil in drawn["coils"]:
        mine = np.array(coil["image_ids"])
        here = [drawn["images"][k] for k in mine]
        x, y, severities = (np.array([im[name] for im in here], dtype=float)
                            for name in ("pos_x_m", "pos_y_m", "severity_true"))
        out.append(Placed(coil["coil_id"], coil["length_m"], coil["width_m"], rows[mine], x, y,
                          unit[mine], np.array([im["in_scrap_band"] for im in here]), severities))
    return out


def design(images: truth.Images, layouts: Sequence[Sequence[Placed]]) -> Design:
    """What the error of a mean over the coils of these layouts is read from: the units that
    each coil holds, their images and their class. The layouts place the same units."""
    coils = [coil for of_layout in layouts for coil in of_layout]
    placed = [np.unique(np.hstack([[coil.unit, coil.defects] for coil in of_layout]), axis=1)
              for of_layout in layouts]
    if not all(np.array_equal(of_layout, placed[0]) for of_layout in placed):
        raise ValueError("the layouts do not place the same units")
    unit, defects = placed[0]
    holds = np.zeros((len(coils), unit.max() + 1))
    for c, coil in enumerate(coils):
        holds[c, coil.unit] = 1.0
    return Design(np.repeat(np.arange(len(layouts)), [len(of_layout) for of_layout in layouts]),
                  np.array([coil.length_m * coil.width_m for coil in coils]), holds,
                  np.bincount(unit), class_of_units(unit, images.classes[defects]))


@dataclass(frozen=True)
class Worth:
    """What coils are worth when they are cut by plans: (coils, plans) arrays, in m² of grade A.

    ``without_band`` and ``with_band`` are averages over the rule's noise, for the coil without a
    scrap band and for the same coil with one, wherever it falls. ``drawn`` is the value for the
    severities of the coil (:class:`Placed`), and ``best`` (coils,) that of the best plan for them,
    had they been known. ``failing`` is the area (m²) expected to be of a worse grade than the one
    its piece was promised."""
    without_band: np.ndarray
    with_band: np.ndarray
    drawn: np.ndarray
    best: np.ndarray
    failing: np.ndarray

    @property
    def expected(self) -> np.ndarray:
        """The average over the noise and over the band, present with the simulator's chance."""
        return (1.0 - sim.SCRAP_BAND_P) * self.without_band + sim.SCRAP_BAND_P * self.with_band

    @property
    def regret(self) -> np.ndarray:
        """What each plan loses to the best one, for the severities of the coil."""
        return self.best[:, None] - self.drawn


def band_hits(planner: CoilPlanner, plan: GridPlan, x: np.ndarray) -> np.ndarray:
    """(pieces,): the chance that the scrap band of a coil that has one covers a defect of each
    piece. The simulator centres the band on one of the coil's defects, each as likely, and draws
    its length uniformly: a piece is hit when half that length reaches, from the centre, the
    nearest of its defects. ``x`` holds the defects' positions along the coil."""
    shortest, longest = (v / 2.0 for v in sim.SCRAP_BAND_LENGTH_M)
    apart = np.abs(x[:, None] - x[None, :])                                 # (defects, centres)
    held = planner.inside(plan)                                             # (pieces, defects)
    nearest = np.where(held[:, :, None], apart, np.inf).min(axis=1)         # (pieces, centres)
    return np.clip((longest - nearest) / (longest - shortest), 0.0, 1.0).mean(axis=1)


def values(coils: Sequence[Placed], believed: np.ndarray, chances: np.ndarray,
           constraints: CuttingConstraints, grid: Tuple[int, int]) -> Worth:
    """What each coil is worth when it is cut by the plan of each row of ``believed`` (rows,
    images[, grades]). ``chances`` (images, grades) is what the rule gives to each grade.

    In a scrap band every severity is scrap (checked against the thresholds): a piece the band
    hits is worth scrap, and the others keep their expected value."""
    thresholds = constraints.quality_thresholds
    if sim.SCRAP_BAND_SEVERITY[0] < thresholds[-1]:
        raise ValueError(f"a scrap band's severities start at {sim.SCRAP_BAND_SEVERITY[0]}, under "
                         f"the scrap threshold {thresholds[-1]}: they are not scrap for certain")
    without_band, with_band, of_draw, failing = np.empty((4, len(coils), len(believed)))
    best, scrap = np.empty(len(coils)), constraints.grade_values[-1]
    for c, coil in enumerate(coils):
        planner = coil.planner(constraints, grid)
        mine = believed[:, coil.defects]
        real, drawn = chances[coil.defects], severity_grades(coil.severity, thresholds)
        best[c] = planner.value(planner.plans(drawn[None])[0], drawn)
        known = {}                                      # many rows make the same plan of a coil
        for r, plan in enumerate(planning.plans(planner, mine)):
            if plan not in known:
                area, hits = planner.areas(plan), band_hits(planner, plan, coil.x)
                worth = planner.expected_piece_values(plan, real)
                net = worth.sum() - constraints.cut_cost * n_cuts(plan)
                known[plan] = (area, hits, planner.piece_chances(plan, real), net,
                               net - ((worth - scrap * area) * hits).sum(),
                               planner.value(plan, drawn))
            area, hits, within, *of_plan = known[plan]
            without_band[c, r], with_band[c, r], of_draw[c, r] = of_plan
            promised = planning.promised_grades(planner, plan, mine[r])
            kept = np.where(promised == len(constraints.grade_values) - 1, 1.0,
                            within[np.arange(len(plan)), promised]
                            * (1.0 - sim.SCRAP_BAND_P * hits))
            failing[c, r] = (area * (1.0 - kept)).sum()
    return Worth(without_band, with_band, of_draw, best, failing)
