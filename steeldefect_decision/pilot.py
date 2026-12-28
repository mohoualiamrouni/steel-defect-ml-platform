"""The pilot of H9 (``docs/protocols/h9-pilot.md``): what the loop's labels are worth to a cutting
plan, on the simulator's pool alone.

Each of the three folds of H6's pilot is a pseudo-test, whose images the simulator places on coils
again and again. The rest of the pool teaches the severity model. A run of the loop is a seed: its
first champion is its head on 6 labels, its last champion one of its heads, in the shares that
H6's gate left (:data:`steeldefect_decision.study.LAST_LABELS`).

What a study computes and how it is read is in :mod:`steeldefect_decision.study`, which H9 uses as
it is. Here: the folds, the synthetic datasets, the controls, and the plan's rules. The functions
take arrays and give numbers. ``experiments/neu/run_regret_pilot_neu.py`` reads the inputs, checks
them, spreads the tasks over processes and writes the summary.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

from steeldefect_decision import inference, regret, severity, study, truth

#: The pilot's random streams are ``[SEED, STREAM, ...]``; the simulator's, ``[SEED, 1 to 4, ...]``.
SEED, STREAM = 2026, 9
FOLDS, RUNS = 3, 20
#: The test's near-duplicate units, class by class: how many hold 1 image, 2 images... (the
#: simulator's manifest). Each class has 60 images.
TEST_UNITS = ({1: 31, 2: 8, 3: 3, 4: 1}, {1: 14, 3: 2, 4: 4, 11: 1, 13: 1}, {1: 49, 2: 4, 3: 1},
              {1: 19, 2: 11, 3: 1, 4: 2, 8: 1}, {1: 30, 2: 5, 3: 3, 4: 1, 7: 1},
              {1: 3, 2: 1, 3: 3, 4: 2, 5: 2, 6: 2, 7: 1, 9: 1})

FINE_GRID = (200, 40)
#: Wider than any coil: the sheets are never slit.
WHOLE_WIDTH_M = 10.0

#: The layouts of items 9 to 11: too few for an interval.
SIDE_LAYOUTS, GRID_LAYOUTS, ORDER_LAYOUTS = 20, 10, 5
DATASETS, SIDE_DATASETS = 20, 10
ORDERS = 50
MEASURED, DRAWS = (60, 120, 240), 8
AREA_ERROR = 0.4
#: Rule 1: an SD of z above this stops the registration of H9.
LARGEST_SPREAD = 1.5
#: Rule 4: so does a larger gain (m²) where the class says nothing.
LARGEST_NULL_GAIN = 0.2


@dataclass(frozen=True)
class Fold(study.Study):
    """One pseudo-test, with its number and the temperatures (runs, budgets) of its heads."""
    number: int
    temperatures: np.ndarray

    def world_of(self, base: Mapping[str, float]) -> regret.World:
        """The rule with other base severities, and the severity model that it teaches."""
        return regret.world(self.taught, self.images, study.THRESHOLDS, base, study.SPLITS)


def fold(number: int, images: truth.Images, heads: np.ndarray, temperatures: np.ndarray,
         taught: truth.Images) -> Fold:
    world = regret.world(taught, images, study.THRESHOLDS, seeds=study.SPLITS)
    return Fold(images, heads, taught, world, number, temperatures)


def _rng(*keys: int) -> np.random.Generator:
    """A random stream of the pilot. NumPy reads a short seed as if zeros followed it: without
    :data:`STREAM`, ``[SEED, 1, 0, 0]`` would be ``[SEED, 1]``, which draws the simulator's
    noise."""
    return np.random.default_rng([SEED, STREAM, *keys])


def warm_temperature(folds: Sequence[Fold]) -> float:
    """The median temperature of the 17-label heads of these folds: what item 5 gives to first
    champions, whose own cannot be cross-validated on 6 labels and stays at 1."""
    at = study.BUDGETS.index(17)
    return float(np.median(np.concatenate([fold.temperatures[:, at] for fold in folds])))


# -- the layouts ------------------------------------------------------------------------------

def dispositions(fold: int, n: int) -> range:
    """The first ``n`` layouts of a fold: no two folds share one, and none is the layout that the
    manifest stores (disposition 0)."""
    return range(1 + 1000 * fold, 1 + 1000 * fold + n)


def dataset_dispositions(fold: int, number: int, n: int) -> range:
    """The ``n`` layouts of a synthetic dataset: no other dataset or study has one of them."""
    start = 100_000 * (1 + fold) + 1000 * number
    return range(start, start + n)


def layouts(images: truth.Images, setting: study.Setting, numbers: Sequence[int]
            ) -> List[List[regret.Placed]]:
    return study.layouts(images, "pool", setting, numbers)


# -- reading a fold, and the three together ------------------------------------------------------

def gains(coils: Sequence[regret.Placed], known: Mapping[str, np.ndarray],
          model: severity.SeverityModel, area: np.ndarray, chances: np.ndarray,
          setting: study.Setting) -> Tuple[np.ndarray, np.ndarray]:
    """(coils, runs), twice: what the last champion's plans gain over the first's, and what the
    first's lose to the plan made with the true classes. ``known`` holds the class probabilities
    of ``first``, ``last`` and ``true``; ``model`` and ``area`` are what the plans are made with,
    ``chances`` the rule that values them."""
    beliefs = {name: model.grade_chances(p, area, study.THRESHOLDS) for name, p in known.items()}
    found = study.worths(coils, beliefs, chances, setting)
    first = found["first"].expected
    return found["last"].expected - first, found["true"].expected - first


def read_gains(found: Tuple[np.ndarray, np.ndarray], coils: Optional[int] = None
               ) -> Dict[str, float]:
    """The mean gain over the first ``coils``, the loss due to the first champion's classes, and
    the share of it that the gain takes away, if there is a loss."""
    gain, loss = (float(values[:coils].mean()) for values in found)
    return {"gain": gain, "loss": loss, "share": gain / loss if loss > 0 else float("nan")}


def over_folds(found: Sequence) -> Dict:
    """The same reading of each fold, put together: an estimate's mean over the folds and its
    error (the folds taken as independent), a number's mean, and what each fold gives."""
    first = found[0]
    if isinstance(first, inference.ErrorOfMean):
        return {"mean": float(np.mean([f.mean for f in found])),
                "se": float(np.sqrt(sum(f.se ** 2 for f in found)) / len(found)),
                "folds": [study.described(f) for f in found]}
    if isinstance(first, Mapping):
        return {name: over_folds([f[name] for f in found]) for name in first}
    if isinstance(first, list):
        return {"folds": list(found)}
    return {"mean": float(np.mean(found)), "folds": list(found)}


# -- the synthetic datasets --------------------------------------------------------------------

def units_like_the_test_s(images: truth.Images, rng: np.random.Generator) -> List[np.ndarray]:
    """The rows of ``images`` in each unit of a synthetic test: for each class, as many units as
    the test has. A rank in [0, 1) is drawn for each: its unit is the one at this share of those
    of ``images``, from the smallest to the largest, and it is given the size at the same share of
    the test's units, for those of a fold are smaller. Its images are left out, or taken again,
    to reach this size."""
    unit = regret.units_of(images)
    of_unit, held = regret.class_of_units(unit, images.classes), np.bincount(unit)
    out = []
    for k, of_the_test in enumerate(TEST_UNITS):
        sizes = np.repeat(list(of_the_test), list(of_the_test.values()))
        mine = np.flatnonzero(of_unit == k)
        own = np.sort(held[mine])
        for rank in rng.random(len(sizes)):
            u = rng.choice(mine[held[mine] == own[int(rank * len(own))]])     # equal ones alike
            rows = rng.permutation(np.flatnonzero(unit == u))
            out.append(np.resize(rows, sizes[int(rank * len(sizes))]))
    return out


def synthetic(fold: Fold, rng: np.random.Generator) -> Fold:
    """A test of the real one's size made from a fold: its runs, drawn with replacement, and
    :func:`units_like_the_test_s`. A unit drawn twice is two units, placed apart."""
    runs = rng.integers(0, len(fold.heads), len(study.LAST_LABELS))
    units = units_like_the_test_s(fold.images, rng)
    rows = np.concatenate(units)
    images = replace(fold.images.take(rows),
                     group=np.repeat(np.arange(len(units)), [len(u) for u in units]))
    return replace(fold, images=images, heads=fold.heads[runs][:, :, rows],
                   temperatures=fold.temperatures[runs],
                   world=replace(fold.world, chances=fold.world.chances[rows]))


def dataset(fold: Fold, setting: study.Setting, number: int) -> Dict[str, inference.ErrorOfMean]:
    """The gain and the share of the loss taken away on one :func:`synthetic` test, whose last
    champions have the labels of H6's, dealt to the runs at random."""
    rng = _rng(1, fold.number, number)
    test, labels = synthetic(fold, rng), rng.permutation(study.LAST_LABELS)
    drawn = layouts(test.images, setting,
                    dataset_dispositions(fold.number, number, study.LAYOUTS))
    gain, lost = gains(study.flat(drawn), study.first_and_last(test, labels), test.world.model,
                       test.images.area, test.world.chances, setting)
    design = regret.design(test.images, drawn)
    return {"gain": inference.error_of_mean(gain, design),
            "share": inference.error_of_ratio(gain, lost, design)}


def spread_of_z(estimates: np.ndarray, errors: np.ndarray) -> float:
    """The SD of z over (folds, datasets) estimates: an estimate minus the mean of its fold's,
    over its announced error. The folds' means take one degree of freedom each."""
    z = (estimates - estimates.mean(axis=1, keepdims=True)) / errors
    return float(np.sqrt((z ** 2).sum() / (z.size - len(z))))


def calibration(found: Sequence[Sequence[inference.ErrorOfMean]]) -> Dict:
    """What the datasets of each fold say of the announced error: the SD of z, what H9 multiplies
    its standard error by (rule 1), the share of the intervals that hold their fold's mean, and
    the mean of each part of the announced variance."""
    estimates = np.array([[f.mean for f in of_fold] for of_fold in found])
    errors = np.array([[f.se for f in of_fold] for of_fold in found])
    ends = np.array([[f.interval() for f in of_fold] for of_fold in found])
    middle = estimates.mean(axis=1, keepdims=True)
    within = (estimates - middle) / np.sqrt(1 - 1 / estimates.shape[1])
    spread = spread_of_z(estimates, errors)
    return {"datasets": int(estimates.size), "sd_of_z": spread, "inflation": max(1.0, spread),
            "covered": float(((ends[..., 0] <= middle) & (middle <= ends[..., 1])).mean()),
            "mean_by_fold": middle[:, 0].tolist(),
            "sd": float(np.sqrt((within ** 2).mean())),
            "announced_se": float(np.sqrt((errors ** 2).mean())),
            "announced_variance": {
                part: float(np.mean([getattr(f, part) for of_fold in found for f in of_fold]))
                for part in study.PARTS},
            "estimates": estimates.tolist(), "errors": errors.tolist()}


# -- the rules ---------------------------------------------------------------------------------

def prediction(calibrated: Mapping, pilot_se: float, model_sd: float) -> Dict[str, float]:
    """Rule 2: the 95% interval in which H9's estimate is expected, from the synthetic datasets.
    The severity model's own part counts twice, for the pilot's model and for the test's."""
    middle = float(np.mean(calibrated["mean_by_fold"]))
    sd = float(np.sqrt(calibrated["sd"] ** 2 + pilot_se ** 2 + 2 * model_sd ** 2))
    half = float(stats.norm.ppf(0.975)) * sd
    return {"mean": middle, "sd": sd, "low": middle - half, "high": middle + half}


def power(gain: float, sd: float, se: float, k: float, runs: int = RUNS) -> float:
    """The chance that a 95% interval lies above 0 when the true gain is ``gain``: the estimates
    spread by ``sd``, and the interval is made from an announced standard error ``se``, times
    ``k``."""
    dof = runs - 1
    return float(stats.nct.sf(k * stats.t.ppf(0.975, dof) * se / sd, dof, gain / sd))


# -- the settings of the simulator and of the severity model that the controls change ----------

def orders_of_bases() -> List[Dict[str, float]]:
    """:data:`ORDERS` other ways to deal the simulator's six base severities to the classes, no
    two alike."""
    declared = tuple(truth.sim.BASE_SEVERITY[c] for c in truth.CLASSES)
    rng, seen = _rng(2), {declared}
    out = []
    while len(out) < ORDERS:
        dealt = tuple(float(v) for v in rng.permutation(declared))
        if dealt not in seen:
            seen.add(dealt)
            out.append(dict(zip(truth.CLASSES, dealt)))
    return out


def equal_bases() -> Dict[str, float]:
    """Every class at the mean of the declared bases: the class says nothing of the severity."""
    mean = float(np.mean([truth.sim.BASE_SEVERITY[c] for c in truth.CLASSES]))
    return dict.fromkeys(truth.CLASSES, mean)


def measured(taught: truth.Images, n: int, rng: np.random.Generator) -> truth.Images:
    """``n`` measured defects, each of another near-duplicate unit."""
    unit = regret.units_of(taught)
    units = rng.choice(unit.max() + 1, n, replace=False)
    return taught.take(np.array([rng.choice(np.flatnonzero(unit == u)) for u in units]))


def resampled(taught: truth.Images, rng: np.random.Generator) -> truth.Images:
    """As many units as those that teach, drawn with replacement: a unit drawn twice counts
    twice, on the same side of each split."""
    unit = regret.units_of(taught)
    units = rng.integers(0, unit.max() + 1, unit.max() + 1)
    return taught.take(np.concatenate([np.flatnonzero(unit == u) for u in units]))


def misread(area: np.ndarray, rng: np.random.Generator, error: float = AREA_ERROR) -> np.ndarray:
    """The areas read with this relative error, right on average before they are cut at 1."""
    sd = np.sqrt(np.log1p(error ** 2))
    return np.minimum(area * np.exp(rng.normal(-sd ** 2 / 2, sd, len(area))), 1.0)


def fit_with_areas(taught: truth.Images, area: np.ndarray) -> severity.SeverityModel:
    """The severity model taught by the severities that the rule drew, and by other areas than
    those that made them."""
    return severity.fit(taught.classes, area, taught.severity(), taught.group, truth.CLASSES,
                        study.SPLITS)


# -- the severity intervals --------------------------------------------------------------------

def intervals(fold: Fold) -> Dict:
    """Item 8: how often the severity intervals of a fold hold the severity, and how often the
    design's criterion on them would fail at the test's size."""
    return {name: {**{how: float(held.mean()) for how, held in found.items()},
                   "criterion_fails": float(np.mean([criterion_fails(c, fold.images.classes)
                                                     for c in found["integrated"]]))}
            for name, found in study.coverage(fold).items()}


def criterion_fails(chances: np.ndarray, classes: np.ndarray, per_class: int = 60,
                    draws: int = 20_000) -> float:
    """How often the design's criterion on the coverage would fail on a test of ``per_class``
    images of each class, each covered with a chance drawn among its class's ``chances``."""
    rng = _rng(3)
    covered = np.zeros(draws)
    for k in range(len(truth.CLASSES)):
        drawn = rng.choice(chances[classes == k], (draws, per_class))
        covered += (rng.random(drawn.shape) < drawn).sum(axis=1)
    share = covered / (per_class * len(truth.CLASSES))
    return float(((share < study.COVERAGE[0]) | (share > study.COVERAGE[1])).mean())


# -- the tasks: what each process computes, on the folds that it was given -----------------------

def main_task(fold: Fold, cost: float, alpha: float) -> Dict:
    """Items 2 to 7: the study of one fold."""
    return study.read(fold, "pool", dispositions(fold.number, study.LAYOUTS), cost, alpha,
                      warm_temperature([fold]), study.shares())


def dataset_task(fold: Fold, alpha: float, number: int) -> Dict[str, inference.ErrorOfMean]:
    """Item 1: one synthetic dataset."""
    return dataset(fold, study.Setting(alpha=alpha), number)


def _side(fold: Fold, n_layouts: int, world: Optional[regret.World] = None,
          model: Optional[severity.SeverityModel] = None, area: Optional[np.ndarray] = None,
          setting: Optional[study.Setting] = None) -> Tuple[np.ndarray, np.ndarray]:
    """The gains on the fold's first ``n_layouts`` layouts, when one thing is changed."""
    world, setting = world or fold.world, setting or study.Setting()
    coils = study.flat(layouts(fold.images, setting, dispositions(fold.number, n_layouts)))
    return gains(coils, study.first_and_last(fold), model or world.model,
                 fold.images.area if area is None else area, world.chances, setting)


def declared_task(fold: Fold) -> Tuple[np.ndarray, np.ndarray]:
    """What items 9 to 11 are compared with: nothing is changed."""
    return _side(fold, SIDE_LAYOUTS)


def equal_task(fold: Fold) -> Tuple[np.ndarray, np.ndarray]:
    """Item 9: the class says nothing of the severity."""
    return _side(fold, SIDE_LAYOUTS, fold.world_of(equal_bases()))


def order_task(fold: Fold, number: int) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Item 9: another order of the bases, with the severity model that it teaches, and with the
    one that the declared order taught."""
    world = fold.world_of(orders_of_bases()[number])
    return {"taught": _side(fold, ORDER_LAYOUTS, world),
            "stale": _side(fold, ORDER_LAYOUTS, world, model=fold.world.model)}


def measured_task(fold: Fold, n: int, draw: int) -> Tuple[np.ndarray, np.ndarray]:
    """Item 10: ``n`` measured defects teach the severity model."""
    taught = measured(fold.taught, n, _rng(4, fold.number, n, draw))
    return _side(fold, SIDE_LAYOUTS, model=regret.taught_model(taught, seeds=study.SPLITS))


def resampled_task(fold: Fold, draw: int) -> Tuple[np.ndarray, np.ndarray]:
    """Item 10: a resample of the units that teach the severity model."""
    taught = resampled(fold.taught, _rng(5, fold.number, draw))
    return _side(fold, SIDE_LAYOUTS, model=regret.taught_model(taught, seeds=study.SPLITS))


def area_task(fold: Fold, how: str) -> Tuple[np.ndarray, np.ndarray]:
    """Item 10: the areas that teach the severity model and those that the plans read are all
    ``unknown``, or all ``misread``."""
    if how == "unknown":
        taught, planned = (np.full(len(of), fold.taught.area.mean())
                           for of in (fold.taught, fold.images))
    else:
        rng = _rng(6, fold.number)
        taught, planned = (misread(of.area, rng) for of in (fold.taught, fold.images))
    return _side(fold, SIDE_LAYOUTS, model=fit_with_areas(fold.taught, taught), area=planned)


def shape_task(fold: Fold, name: str) -> Tuple[np.ndarray, np.ndarray]:
    """Item 11: sheets that are never slit, or a finer grid."""
    if name == "whole width":
        return _side(fold, SIDE_LAYOUTS, setting=study.Setting(min_width=WHOLE_WIDTH_M))
    return _side(fold, GRID_LAYOUTS, setting=study.Setting(grid=FINE_GRID))


TASKS = {f.__name__[:-len("_task")]: f for f in (
    main_task, dataset_task, declared_task, equal_task, order_task, measured_task, resampled_task,
    area_task, shape_task)}
AREAS, SHAPES = ("unknown", "misread"), ("whole width", "fine grid")


def tasks() -> List[Tuple]:
    """Every task of the pilot, ``(name, fold, its arguments...)``, the longest first."""
    per_fold = [*(("main", *s) for s in study.settings()),
                *(("dataset", study.ALPHA, d) for d in range(DATASETS)),
                *(("dataset", a, d) for a in study.ALPHAS for d in range(SIDE_DATASETS)),
                *(("shape", name) for name in SHAPES), ("declared",), ("equal",),
                *(("measured", n, d) for n in MEASURED for d in range(DRAWS)),
                *(("resampled", d) for d in range(DRAWS)), *(("area", how) for how in AREAS),
                *(("order", j) for j in range(ORDERS))]
    return [(name, f, *arguments) for name, *arguments in per_fold for f in range(FOLDS)]


_FOLDS: List[Fold] = []


def give(folds: Sequence[Fold]) -> None:
    """The folds that :func:`do` works on, in this process."""
    _FOLDS[:] = folds


def do(task: Tuple):
    name, number, *arguments = task
    return TASKS[name](_FOLDS[number], *arguments)


# -- the summary: every item of the plan, then its rules -----------------------------------------

def standing(others: Sequence[float], declared: float) -> Dict:
    """Where the declared setting stands among others: their lowest value, their quartiles, their
    highest, and how many of them are below it. Where no class makes a loss there is no share
    (:func:`read_gains`): such a value is not counted."""
    known = np.array([v for v in others if np.isfinite(v)])
    ends = np.quantile(known, [0, 0.25, 0.5, 0.75, 1]).tolist() if known.size else []
    return {"values": int(known.size), "min_quartiles_max": ends,
            "below_the_declared": int((known < declared).sum())}


def read(results: Mapping[Tuple, object], folds: Sequence[Fold]) -> Dict:
    """What the plan reports, from the result of each of :func:`tasks`."""
    def of_folds(name: str, *arguments) -> List:
        return [results[(name, f, *arguments)] for f in range(FOLDS)]

    declared = of_folds("declared")

    def beside(changed: Sequence) -> Dict:
        """The declared setting on the coils of ``changed``, one reading a fold."""
        return over_folds([read_gains(d, len(c[0])) for c, d in zip(changed, declared)])

    def side(name: str, *arguments) -> Dict:
        """One thing changed, beside the declared setting on the same coils."""
        changed = of_folds(name, *arguments)
        return {**over_folds([read_gains(c) for c in changed]), "declared": beside(changed)}

    def orders() -> Dict:
        """The other orders of the bases, each with the severity model that it teaches and with a
        stale one, and where the declared order, on the same coils, stands among them."""
        found = [of_folds("order", j) for j in range(ORDERS)]
        each = {how: [over_folds([read_gains(f[how]) for f in of]) for of in found]
                for how in ("taught", "stale")}
        same = beside([f["taught"] for f in found[0]])
        return {"declared": same,
                **{how: {what: standing([o[what]["mean"] for o in of], same[what]["mean"])
                         for what in ("gain", "share")} for how, of in each.items()},
                "each": [{"bases": bases, "taught": taught, "stale": stale}
                         for bases, taught, stale in zip(orders_of_bases(), *each.values())]}

    def datasets(alpha: float, n: int) -> Dict:
        found = [[results[("dataset", f, alpha, d)] for d in range(n)] for f in range(FOLDS)]
        return {what: calibration([[d[what] for d in of_fold] for of_fold in found])
                for what in ("gain", "share")}

    out = {
        "datasets": {f"alpha {a:g}": datasets(a, n) for a, n in
                     [(study.ALPHA, DATASETS), *((a, SIDE_DATASETS) for a in study.ALPHAS)]},
        "studies": {study.name(*s): over_folds(of_folds("main", *s)) for s in study.settings()},
        "warm_temperature": {"folds": [warm_temperature([fold]) for fold in folds],
                             "all": warm_temperature(folds)},
        "intervals": over_folds([intervals(fold) for fold in folds]),
        "equal_bases": side("equal"),
        "orders": orders(),
        "measured": {str(n): [side("measured", n, d) for d in range(DRAWS)] for n in MEASURED},
        "resampled": [side("resampled", d) for d in range(DRAWS)],
        "area": {how: side("area", how) for how in AREAS},
        "shape": {name: side("shape", name) for name in SHAPES}}
    return {**out, "rules": rules(out)}


def rules(found: Mapping) -> Dict:
    """What the plan's rules make of the numbers."""
    datasets = found["datasets"][f"alpha {study.ALPHA:g}"]
    main = found["studies"][study.name(study.COST, study.ALPHA)]
    out = {}
    for what in ("gain", "share"):
        by_draw = np.array([r[what]["folds"] for r in found["resampled"]])       # (draws, folds)
        model_sd = float(np.sqrt(by_draw.var(axis=0, ddof=1).mean()))
        k, of = datasets[what]["inflation"], datasets[what]
        expected = prediction(of, main[what]["se"], model_sd)
        out[what] = {"inflation": k, "severity_model_sd": model_sd, "prediction": expected}
        if what == "gain":
            at, cautious = (power(gain, of["sd"], of["announced_se"], k) for gain in (
                expected["mean"], expected["mean"] - main[what]["se"]))
            out[what].update(power=at, cautious_power=cautious, expected_to_hold=cautious >= 0.5)
    formula = all(datasets[what]["sd_of_z"] <= LARGEST_SPREAD for what in ("gain", "share"))
    null = abs(found["equal_bases"]["gain"]["mean"]) <= LARGEST_NULL_GAIN
    return {**out, "formula_holds": formula, "no_gain_from_nothing": null,
            "h9_can_be_registered": formula and null}
