"""What the plans of the loop's heads are worth on simulated coils, and how the numbers are read:
what H9, on the simulator's test, and its pilot, on the pool, do alike.

The simulator places the images of a study on coils again and again. For each run of the loop, a
head at each number of labels gives their class probabilities, a plan is made for every coil from
each head, and the plans are valued under the simulator's rule. The first champion of a run is its
head on 6 labels. Its last champion is one of its heads: which one, H6's gate decided.

The functions take arrays and give numbers. They read and write no file.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from datamining.cutting.constraints import CuttingConstraints
from steeldefect_decision import inference, planning, regret, severity, truth

BUDGETS = (6, 17, 28, 39, 50)
#: The labels of the last champion of H6's 20 TypiClust runs, seeds 0 to 19 (its summary).
LAST_LABELS = (17, 28, 17, 28, 28, 17, 28, 17, 39, 50, 6, 17, 17, 17, 39, 50, 39, 17, 17, 28)

COST, COSTS = 10.0, (5.0, 20.0, 40.0)
ALPHA, ALPHAS = 1.0, (0.1, 10.0)
GRID = (100, 20)
#: The layouts of the pilot's studies and of its synthetic datasets are as many as H9's: the error
#: of a mean depends on their number.
LAYOUTS = 200
NEAREST_AREAS = 50
#: The integration design's criterion on the coverage of the severity intervals.
COVERAGE = (0.87, 0.93)

#: The parts of an announced variance, and the noise that was taken off the images' part.
PARTS = ("runs", "images", "layouts", "noise")
THRESHOLDS = CuttingConstraints().quality_thresholds
#: The splits that every severity model averages.
SPLITS = severity.SPLIT_SEEDS
ONE_HOT = np.eye(len(truth.CLASSES))


@dataclass(frozen=True)
class Setting:
    """What the coils and the plans are made with."""
    cost: float = COST
    alpha: float = ALPHA
    grid: Tuple[int, int] = GRID
    min_width: float = CuttingConstraints.min_piece_width

    @property
    def constraints(self) -> CuttingConstraints:
        return CuttingConstraints(cut_cost=self.cost, min_piece_width=self.min_width)


def settings() -> List[Tuple[float, float]]:
    """The costs and the α that are studied, the declared setting first."""
    return [(COST, ALPHA), *((c, ALPHA) for c in COSTS), *((COST, a) for a in ALPHAS)]


def name(cost: float, alpha: float) -> str:
    return f"cost {cost:g}, alpha {alpha:g}"


@dataclass(frozen=True)
class Study:
    """The images that are placed on coils, the class probabilities (runs, budgets, images,
    classes) that the loop's heads give to them, the images that teach the severity model, and the
    rule as the simulator declares it."""
    images: truth.Images
    heads: np.ndarray
    taught: truth.Images
    world: regret.World


# -- the runs' first and last champions --------------------------------------------------------

def shares() -> np.ndarray:
    """(budgets,): the share of H6's runs whose last champion has each number of labels."""
    count = Counter(LAST_LABELS)
    return np.array([count[b] for b in BUDGETS]) / len(LAST_LABELS)


def own() -> np.ndarray:
    """(runs, budgets): 1 at the labels of the last champion of each of H6's runs, 0 elsewhere."""
    return (np.array(LAST_LABELS)[:, None] == np.array(BUDGETS)).astype(float)


def last_heads(heads: np.ndarray, labels: Optional[Sequence[int]] = None) -> np.ndarray:
    """(runs, images, classes): the last champion of each run, its head on this many ``labels``
    (default: :data:`LAST_LABELS`)."""
    labels = LAST_LABELS if labels is None else labels
    return heads[np.arange(len(heads)), [BUDGETS.index(b) for b in labels]]


def at_temperature(probabilities: np.ndarray, temperature: float) -> np.ndarray:
    """What a head whose temperature is 1 gives at another one."""
    p = np.power(probabilities, 1.0 / temperature)
    return p / p.sum(axis=-1, keepdims=True)


def first_and_last(study: Study, labels: Optional[Sequence[int]] = None) -> Dict[str, np.ndarray]:
    """(rows, images, classes): the class probabilities of each run's first champion and of its
    last (:func:`last_heads`), and the true classes."""
    return {"first": study.heads[:, 0], "last": last_heads(study.heads, labels),
            "true": ONE_HOT[study.images.classes][None]}


# -- what each belief is worth -----------------------------------------------------------------

def class_shares_by_area(taught: truth.Images, area: np.ndarray,
                         nearest: int = NEAREST_AREAS) -> np.ndarray:
    """(defects, classes): the shares of the classes among the images of the nearest areas."""
    near = np.argsort(np.abs(taught.area[None, :] - np.asarray(area)[:, None]), axis=1,
                      kind="stable")[:, :nearest]
    return ONE_HOT[taught.classes[near]].mean(axis=1)


def layouts(images: truth.Images, subset: str, setting: Setting, dispositions: Sequence[int]
            ) -> List[List[regret.Placed]]:
    """These layouts of the images, on the simulator's streams of ``subset``."""
    return [regret.layout(images, subset, setting.alpha, d) for d in dispositions]


def flat(drawn: Sequence[Sequence[regret.Placed]]) -> List[regret.Placed]:
    return [coil for of_layout in drawn for coil in of_layout]


def worths(coils: Sequence[regret.Placed], beliefs: Mapping[str, np.ndarray],
           chances: np.ndarray, setting: Setting) -> Dict[str, regret.Worth]:
    """What the plans of each belief, (rows, images[, grades]), are worth on these coils."""
    out = {}
    for ndim in (2, 3):
        names = [name for name, b in beliefs.items() if b.ndim == ndim]
        if names:
            found = regret.values(coils, np.concatenate([beliefs[n] for n in names]), chances,
                                  setting.constraints, setting.grid)
            ends = np.cumsum([len(beliefs[n]) for n in names])
            out.update({name: found.plans(slice(end - len(beliefs[name]), end))
                        for name, end in zip(names, ends)})
    return out


def main_beliefs(study: Study, warm: float, policies: Sequence[str] = ()) -> Dict[str, np.ndarray]:
    """What each run's five heads believe (rows: runs x budgets), then the references: the true
    classes, the class unknown, the rule's own chances, and the first champions at the temperature
    ``warm``; and the same heads under the other ``policies``."""
    runs, budgets, n, k = study.heads.shape
    model, area = study.world.model, study.images.area
    heads = study.heads.reshape(runs * budgets, n, k)
    known = {"heads": heads, "true": ONE_HOT[study.images.classes][None],
             "unknown": class_shares_by_area(study.taught, area)[None],
             "warm": at_temperature(study.heads[:, 0], warm)}
    out = {name: model.grade_chances(p, area, THRESHOLDS) for name, p in known.items()}
    out["rule"] = study.world.chances[None]
    out.update({policy: planning.believed_grades(policy, model, heads, area, THRESHOLDS)
                for policy in policies})
    return out


# -- reading a study ---------------------------------------------------------------------------

def read_main(found: Mapping[str, regret.Worth], design: inference.Design,
              last: np.ndarray) -> Dict:
    """The gain of the last champions over the first, and what goes with it, from what
    :func:`main_beliefs` is worth on the coils of ``design``.

    ``last`` holds the weights of a run's heads in its last champion, one row for all the runs
    (:func:`shares`) or one row each (:func:`own`). Where the last champion is still the first, on
    6 labels, it gains nothing, over a more confident first champion either."""
    error, ratio = inference.error_of_mean, inference.error_of_ratio

    def by_budget(name: str, value: str = "expected") -> np.ndarray:
        of = getattr(found[name], value)
        return of.reshape(len(of), -1, len(BUDGETS))

    def gain(name: str, value: str = "expected") -> np.ndarray:
        of = by_budget(name, value)
        return (of * last).sum(axis=2) - of[:, :, 0]

    worth, true, delta = by_budget("heads"), found["true"].expected, gain("heads")
    first, warm = worth[:, :, 0], found["warm"].expected
    every_run = np.ones((1, worth.shape[1]))
    failing = by_budget("heads", "failing")
    return {"coils": len(design.layout), "area_m2": float(design.area.mean()),
            "gain": error(delta, design), "share": ratio(delta, true - first, design),
            "relative_gain": ratio(delta, first, design),
            "gain_without_band": error(gain("heads", "without_band"), design),
            "gain_with_band": error(gain("heads", "with_band"), design),
            "gain_drawn": error(gain("heads", "drawn"), design),
            "gain_over_a_warm_first": error(delta + (1.0 - last[..., 0]) * (first - warm), design),
            "worth": {**{str(b): float(worth[:, :, j].mean()) for j, b in enumerate(BUDGETS)},
                      "last": float((first + delta).mean()),
                      **{name: float(found[name].expected.mean())
                         for name in ("true", "unknown", "rule", "warm")}},
            "steps": {f"{a} to {b}": error(worth[:, :, j + 1] - worth[:, :, j], design)
                      for j, (a, b) in enumerate(zip(BUDGETS, BUDGETS[1:]))},
            "loss_of_the_class_unknown": error((true - found["unknown"].expected) * every_run,
                                               design),
            "failing_m2": {"first": float(failing[:, :, 0].mean()),
                           "last": float((failing * last).sum(axis=2).mean()),
                           "true": float(found["true"].failing.mean())},
            "gain_by_run": delta.mean(axis=0).tolist(),
            "policies": {name: error(gain(name), design)
                         for name in (planning.POINT, planning.UPPER) if name in found}}


def read(study: Study, subset: str, dispositions: Sequence[int], cost: float, alpha: float,
         warm: float, last: np.ndarray) -> Dict:
    """The study's images on these layouts of the simulator's ``subset``: every head's plans, what
    they are worth, and :func:`read_main`. The other policies are planned at the declared setting
    only."""
    setting = Setting(cost=cost, alpha=alpha)
    policies = (planning.POINT, planning.UPPER) if setting == Setting() else ()
    drawn = layouts(study.images, subset, setting, dispositions)
    found = worths(flat(drawn), main_beliefs(study, warm, policies), study.world.chances, setting)
    return read_main(found, regret.design(study.images, drawn), last)


def described(found: inference.ErrorOfMean, inflation: float = 1.0) -> Dict[str, float]:
    """An estimate, its standard error with its parts, and its 95% interval, whose half-width is
    multiplied by ``inflation``."""
    low, high = map(float, found.interval(inflation))
    return {"mean": found.mean, "se": found.se, "low": low, "high": high,
            **{f"se_{part}": float(np.sqrt(getattr(found, part))) for part in PARTS}}


# -- the severity intervals --------------------------------------------------------------------

def chances_of_cover(images: truth.Images, model: severity.SeverityModel,
                     classes: np.ndarray) -> np.ndarray:
    """(images,): the chance that the rule draws a severity inside the interval that the model
    gives to each image, taken for one of ``classes``. The rule's clipping to [0, 1] counts."""
    _, low, high = model.severity(classes, images.area)
    mean = truth.sim.severity_rule(images.class_name, images.area, 0.0, 0.0)
    under = np.where(low <= 0, 0.0, truth.severity_below(low, mean))
    return np.where(high >= 1, 1.0, truth.severity_below(high, mean)) - under


def covers(images: truth.Images, model: severity.SeverityModel, classes: np.ndarray) -> np.ndarray:
    """(images,): whether the interval holds the severity that the rule drew."""
    _, low, high = model.severity(classes, images.area)
    drawn = images.severity()
    return (low <= drawn) & (drawn <= high)


def coverage(study: Study) -> Dict[str, Dict[str, np.ndarray]]:
    """(rows, images): whether the severity intervals of the study's images hold the severity that
    was ``drawn``, and the chance that they hold it before it is drawn (``integrated``), with the
    true classes and with those that the first and the last champions name."""
    images, model = study.images, study.world.model
    return {name: {"drawn": np.array([covers(images, model, c) for c in p.argmax(axis=2)]),
                   "integrated": np.array([chances_of_cover(images, model, c)
                                           for c in p.argmax(axis=2)])}
            for name, p in first_and_last(study).items()}
