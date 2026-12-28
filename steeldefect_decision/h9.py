"""H9 (``docs/protocols/h9-cutting-regret.md``): what the loop's labels are worth to a cutting plan,
on the simulator's test.

The study is the pilot's (:mod:`steeldefect_decision.study`), on the test's images: the class
probabilities that H6's heads gave them, the simulator's streams for the test, and a severity
model taught by the whole pool. What H9 takes from the pilot's summary is copied below, and a test
compares the two.
"""
from __future__ import annotations

from typing import Any, Dict, Iterator, List, Mapping, Tuple

import numpy as np
from scipy import stats

from steeldefect_decision import inference, regret, study, truth
from steeldefect_loop.h6 import holm

SUBSET, RUNS = "test", 20
#: Disposition 0 is the layout that the manifest stores.
DISPOSITIONS = range(1, 1 + study.LAYOUTS)

#: The pilot's first rule: what multiplies the standard errors, by α.
INFLATION = {1.0: {"gain": 1.0, "share": 1.0},
             0.1: {"gain": 1.0, "share": 1.0},
             10.0: {"gain": 1.0, "share": 1.0}}
#: Its second rule: the 95% interval in which each estimate is expected.
EXPECTED = {"gain": (1.0605532657254697, 2.3210799545703984),
            "share": (0.6818389939748944, 0.9242679825260899)}
#: Its item 5: the temperature given to first champions, to separate their confidence from their
#: errors.
WARM = 0.6179616806375321
#: The secondary costs are tested only if H9 holds, together at this two-sided level.
LEVEL = 0.05
#: The classes for which the severity intervals are judged: the true ones, and those that the last
#: champions name.
JUDGED = ("true", "last")


def study_of_the_test(frames: Mapping, heads: np.ndarray) -> study.Study:
    """The test's images, the class probabilities (runs, budgets, images, classes) that ``heads``
    gives them, and the severity model that the pool teaches."""
    images, taught = truth.images_of(frames, SUBSET), truth.taught_images(frames, study.ALPHA)
    if heads.shape != (RUNS, len(study.BUDGETS), len(images), len(truth.CLASSES)):
        raise ValueError(f"the heads' probabilities have the shape {heads.shape}")
    return study.Study(images, heads, taught,
                       regret.world(taught, images, study.THRESHOLDS, seeds=study.SPLITS))


# -- the tasks: one a setting ------------------------------------------------------------------

_STUDY: List[study.Study] = []


def give(of: study.Study) -> None:
    """The study that :func:`do` works on, in this process."""
    _STUDY[:] = [of]


def do(setting: Tuple[float, float]) -> Dict:
    """The study at one cost and one α: each run counts with its own last champion."""
    return study.read(_STUDY[0], SUBSET, DISPOSITIONS, *setting, WARM, study.own())


# -- what the protocol reports -----------------------------------------------------------------

def described(found: Any, alpha: float, name: str = "") -> Any:
    """A reading with every estimate described, its interval widened by the pilot's rule."""
    if isinstance(found, inference.ErrorOfMean):
        return study.described(found, INFLATION[alpha]["share" if name == "share" else "gain"])
    if isinstance(found, Mapping):
        return {n: described(value, alpha, n) for n, value in found.items()}
    return found


def p_value(found: inference.ErrorOfMean, inflation: float) -> float:
    """Two-sided: 1 minus the level of the interval, widened alike, that ends at 0."""
    return float(2 * stats.t.sf(abs(found.mean) / (inflation * found.se), found.dof))


def costs(found: Mapping[Tuple[float, float], Dict], holds: bool) -> Dict:
    """The other costs: their p-values with Holm's adjustment, and what each shows, a gain or a
    loss. None shows anything unless H9 holds."""
    gains = {cost: found[cost, study.ALPHA]["gain"] for cost in study.COSTS}
    p = {cost: p_value(gain, INFLATION[study.ALPHA]["gain"]) for cost, gain in gains.items()}
    adjusted, out = holm(p), {}
    for cost, gain in gains.items():
        side = "gain" if gain.mean > 0 else "loss"
        out[f"{cost:g}"] = {"p": p[cost], "adjusted": adjusted[cost],
                            "shows": side if holds and adjusted[cost] <= LEVEL else "nothing"}
    return out


def place(estimate: float, low: float, high: float) -> str:
    """Where an estimate lies against the interval in which it was expected, bounds included."""
    return "below" if estimate < low else "above" if estimate > high else "inside"


def secondary_gains(studies: Mapping[str, Mapping]) -> Iterator[Tuple[str, Mapping[str, float]]]:
    """Every gain of the studies but H9's own, with its name."""
    for setting, found in studies.items():
        for name, value in found.items():
            if name in ("steps", "policies"):
                yield from ((f"{setting}: {name}, {n}", v) for n, v in value.items())
            elif name.startswith("gain") and isinstance(value, Mapping):
                if (setting, name) != (study.name(study.COST, study.ALPHA), "gain"):
                    yield f"{setting}: {name}", value


def against(studies: Mapping[str, Mapping], gain: float) -> List[str]:
    """The secondary gains whose interval lies wholly on the other side of 0 from H9's estimate:
    the report gives them beside it."""
    return [name for name, of in secondary_gains(studies)
            if (of["high"] < 0 < gain) or (gain < 0 < of["low"])]


def severity_criterion(coverage: Mapping[str, Mapping[str, np.ndarray]]) -> Dict:
    """The integration design's criterion on the severity intervals: how many of the severities
    drawn for the test they hold. The share with the noise integrated is not judged."""
    low, high = study.COVERAGE
    out = {}
    for name in JUDGED:
        drawn = float(coverage[name]["drawn"].mean())
        out[name] = {"drawn": drawn, "passed": low <= drawn <= high,
                     "integrated": float(coverage[name]["integrated"].mean())}
    return out


def read(found: Mapping[Tuple[float, float], Dict], of: study.Study) -> Dict:
    """What the protocol reports, from the result of each setting."""
    studies = {study.name(*s): described(found[s], s[1]) for s in study.settings()}
    primary = studies[study.name(study.COST, study.ALPHA)]
    gain, share = primary["gain"], primary["share"]
    holds = gain["low"] > 0
    reading = "holds" if holds else "worse" if gain["high"] < 0 else "not shown"
    return {
        "h9": {"holds": holds, "reading": reading, "gain": gain, "share": share,
               "p": p_value(found[study.COST, study.ALPHA]["gain"],
                            INFLATION[study.ALPHA]["gain"]),
               "against_the_pilot": {name: place(primary[name]["mean"], *EXPECTED[name])
                                     for name in EXPECTED},
               "gains_on_the_other_side_of_0": against(studies, gain["mean"])},
        "other_costs": costs(found, holds),
        "severity_intervals": severity_criterion(study.coverage(of)), "studies": studies}
