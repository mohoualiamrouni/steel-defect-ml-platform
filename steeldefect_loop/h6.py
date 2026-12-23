"""H6, the inspection loop's experiment on NEU-DET (``PROTOCOL_H6.md``): TypiClust against
uniform draws, run by the loop's machinery, at the label budget the owner chose on the pilot.

The registered run (``run_loop_h6_neu.py``) runs the loop once per strategy and seed
(:data:`STRATEGIES` x :data:`SEEDS`), each run in a store and a registry of its own, and only
then reads the test, once: each run's registered heads, one per cycle, predict the 360 test
images. This module holds the design's constants and the analysis of those predictions: the
primary difference at :data:`PRIMARY_BUDGET` labels with the registered interval, its
reading and the spread of its bounds under other generators, the other budgets with Holm's
adjustment (tested only if H6 holds), one image per group, the interval by image, calibration,
the gate's decisions, the runs' last champions, and the labels each strategy acquired.
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np

STRATEGIES = ("typiclust", "random")
#: The registered run's seeds; the pilot used 1000 to 1019.
SEEDS = tuple(range(20))
INITIAL_PER_CLASS, BATCH, CYCLES = 1, 11, 4
#: The labels a run holds after each cycle: 6, 17, 28, 39 and 50.
BUDGETS = tuple(6 * INITIAL_PER_CLASS + BATCH * c for c in range(CYCLES + 1))
#: The owner's decision on the pilot's recommendation (``PILOT.md``, Results).
PRIMARY_BUDGET = 17
#: The other candidate budgets of the pilot, among them the design document's 50.
SECONDARY_BUDGETS = (28, 39, 50)
#: The one-sided level of the primary criterion and of Holm's family: the lower bound of a
#: two-sided 95% interval.
FAMILY_ALPHA = 0.025
#: The registered interval's replicates and generator (``protocol.BOOTSTRAP_B``, ``_SEED``).
BOOTSTRAP_B, BOOTSTRAP_SEED = 2000, 2026
#: Other generators, for the bounds' Monte Carlo spread, which decides nothing.
SPREAD_SEEDS = tuple(range(2027, 2037))
N_CLASSES = 6
#: The three readings of the primary interval, fixed before the run.
READINGS = {
    "holds": "H6 holds: at 17 labels TypiClust's heads give a higher test macro-F1 than "
             "uniform draws' heads (the lower bound of the 95% interval is above 0)",
    "not_shown": "the gain is not shown on the test's 208 units (the 95% interval holds 0); "
                 "this does not make the two strategies equal",
    "uniform_better": "uniform draws do better at 17 labels (the upper bound of the 95% "
                      "interval is below 0)",
}


def reading(ci_low: float, ci_high: float) -> str:
    """The key of :data:`READINGS` that an interval gives, on its unrounded bounds."""
    if ci_low > 0:
        return "holds"
    if ci_high < 0:
        return "uniform_better"
    return "not_shown"


def cycle_of(budget: int) -> int:
    """The cycle after which a run holds ``budget`` labels."""
    if budget not in BUDGETS:
        raise ValueError(f"{budget} labels is not a budget of the schedule {BUDGETS}")
    return BUDGETS.index(budget)


def one_sided_p(replicates: np.ndarray) -> float:
    """The bootstrap's one-sided p-value of "no gain": (1 + replicates at or below 0) / (B + 1)."""
    replicates = np.asarray(replicates, dtype=float)
    return float((1 + np.count_nonzero(replicates <= 0)) / (len(replicates) + 1))


def holm(p_values: Mapping[Any, float]) -> Dict[Any, float]:
    """Holm's step-down adjusted p-values: the i-th smallest of m is multiplied by m - i + 1,
    then made non-decreasing in that order and capped at 1."""
    order = sorted(p_values, key=lambda k: (p_values[k], str(k)))
    m, running, out = len(order), 0.0, {}
    for i, key in enumerate(order):
        running = max(running, min(1.0, (m - i) * float(p_values[key])))
        out[key] = running
    return out


def difference(pred_a: np.ndarray, pred_b: np.ndarray, y: np.ndarray, groups: Sequence,
               B: Optional[int] = None, seed: Optional[int] = None) -> Dict[str, Any]:
    """Δ̄ (TypiClust minus uniform draws, seeds paired by row) and its registered interval:
    ``groups.two_way_bootstrap_by_group``, seeds x the test's units, with :data:`BOOTSTRAP_B`
    replicates from :data:`BOOTSTRAP_SEED` unless given. Also the one-sided p-value of its
    replicates, drawn again by ``pilot.fold_replicates`` (the same draws: the bounds must
    agree)."""
    from steeldefect_loop import pilot
    from steeldefect_perception import groups as group_tools

    B = BOOTSTRAP_B if B is None else B
    seed = BOOTSTRAP_SEED if seed is None else seed

    out = group_tools.two_way_bootstrap_by_group(pred_a, pred_b, y, N_CLASSES, groups, B=B,
                                                 seed=seed)
    reps = pilot.fold_replicates({0: (np.asarray(pred_a), np.asarray(pred_b))}, np.asarray(y),
                                 groups, N_CLASSES, B, seed)[:, 0]
    low, high = np.quantile(reps, [0.025, 0.975], method="weibull")
    if (float(low), float(high)) != (out["ci_low"], out["ci_high"]):
        raise RuntimeError("the replicates drawn again are not the registered interval's")
    return {"estimate": out["estimate"], "ci_low": out["ci_low"], "ci_high": out["ci_high"],
            "p_one_sided": one_sided_p(reps), "per_seed": out["per_set"], "B": B,
            "seed": seed, "units": out["groups"]}


def _macro_f1(pred: np.ndarray, y: np.ndarray) -> np.ndarray:
    from steeldefect_perception import protocol

    return protocol.macro_f1_rows(pred, y, N_CLASSES)


def _class_imbalance(labels: np.ndarray) -> float:
    shares = np.bincount(labels, minlength=N_CLASSES) / len(labels)
    return float(0.5 * np.abs(shares - 1.0 / N_CLASSES).sum())


def acquisition(acquired: Mapping[str, Mapping[int, Sequence[Sequence[str]]]],
                class_of: Mapping[str, int], group_of: Mapping[str, Any]) -> List[Dict]:
    """For each budget and strategy, over the seeds: the class balance of the labels (the
    total-variation distance from equal shares), the units they cover, and the share of
    labels that share a group with another label. ``acquired[strategy][seed][cycle]`` is
    the training images of that cycle's head."""
    out = []
    for c, budget in enumerate(BUDGETS):
        row: Dict[str, Any] = {"budget": budget}
        for s in STRATEGIES:
            tv, units, shared = [], [], []
            for seed in sorted(acquired[s]):
                ids = list(acquired[s][seed][c])
                if len(ids) != budget:
                    raise ValueError(f"{s} seed {seed} holds {len(ids)} labels at cycle {c}, "
                                     f"not {budget}")
                tv.append(_class_imbalance(np.asarray([class_of[i] for i in ids])))
                names, counts = np.unique([str(group_of[i]) for i in ids], return_counts=True)
                units.append(len(names))
                shared.append(float(counts[counts > 1].sum() / len(ids)))
            row[s] = {"class_imbalance": float(np.mean(tv)), "units": float(np.mean(units)),
                      "labels_sharing_a_group": float(np.mean(shared))}
        out.append(row)
    return out


def gate_decisions(runs: Mapping[str, Mapping[int, Mapping[str, Any]]]) -> List[Dict]:
    """For each cycle and strategy, over the seeds: how many challengers the gate promoted,
    the decisions and conclusions it wrote, and how often each criterion failed."""
    out = []
    for c in range(1, CYCLES + 1):
        row: Dict[str, Any] = {"cycle": c, "budget": BUDGETS[c]}
        for s in STRATEGIES:
            decisions: Dict[str, int] = {}
            conclusions: Dict[str, int] = {}
            failing: Dict[str, int] = {}
            promoted = 0
            for seed in sorted(runs[s]):
                record = runs[s][seed]["cycles"][c]
                if record["cycle"] != c:
                    raise ValueError(f"{s} seed {seed}: cycle {record['cycle']} where {c} was "
                                     f"expected")
                promoted += bool(record["promoted"])
                for table, key in ((decisions, "decision"), (conclusions, "conclusion")):
                    table[str(record[key])] = table.get(str(record[key]), 0) + 1
                for criterion in filter(None, str(record["failing_criteria"] or "").split(",")):
                    failing[criterion.strip()] = failing.get(criterion.strip(), 0) + 1
            row[s] = {"promoted": promoted, "decisions": decisions,
                      "conclusions": conclusions, "failing_criteria": failing}
        out.append(row)
    return out


def last_champions(runs: Mapping[str, Mapping[int, Mapping[str, Any]]],
                   predictions: Mapping[str, np.ndarray], y: np.ndarray,
                   seeds: Optional[Sequence[int]] = None) -> Dict[str, Any]:
    """The head each run left at ``@champion``, by cycle, and its test macro-F1 (the mean
    over the seeds per strategy): what the gate would ship, which the primary does not use.
    ``predictions[strategy]`` holds the seeds in the order of ``seeds``."""
    seeds = SEEDS if seeds is None else seeds
    out: Dict[str, Any] = {}
    for s in STRATEGIES:
        cycles, scores = [], []
        for k, seed in enumerate(seeds):
            run = runs[s][seed]
            version_cycle = {int(r["challenger"]): int(r["cycle"]) for r in run["cycles"]}
            c = version_cycle[int(run["champion"])]
            cycles.append(c)
            scores.append(float(_macro_f1(predictions[s][k, c][None], y)[0]))
        out[s] = {"cycles": cycles, "macro_f1_mean": float(np.mean(scores)),
                  "budgets": [BUDGETS[c] for c in cycles]}
    return out


def analyse(predictions: Mapping[str, np.ndarray], probabilities: Mapping[str, np.ndarray],
            y: np.ndarray, groups: Sequence, image_ids: Sequence[str],
            runs: Mapping[str, Mapping[int, Mapping[str, Any]]],
            acquired: Mapping[str, Mapping[int, Sequence[Sequence[str]]]],
            class_of: Mapping[str, int], group_of: Mapping[str, Any],
            seeds: Optional[Sequence[int]] = None) -> Dict[str, Any]:
    """H6's numbers from the test's single read.

    ``predictions[strategy]`` is seeds x (CYCLES + 1) x test images (the class of highest
    probability), ``probabilities[strategy]`` the same with the classes' probabilities, the
    seeds in the order of ``seeds`` and the images in the order of ``image_ids`` (with their
    classes ``y`` and units ``groups``)."""
    from steeldefect_perception import groups as group_tools
    from steeldefect_perception import protocol

    seeds = SEEDS if seeds is None else seeds
    y, groups = np.asarray(y), np.asarray(groups)
    if len(image_ids) != len(y) or len(groups) != len(y):
        raise ValueError(f"{len(image_ids)} image ids and {len(groups)} groups for {len(y)} "
                         f"test images")
    shape = (len(seeds), CYCLES + 1, len(y))
    for s in STRATEGIES:
        if predictions[s].shape != shape or probabilities[s].shape != shape + (N_CLASSES,):
            raise ValueError(f"{s}: predictions {predictions[s].shape} and probabilities "
                             f"{probabilities[s].shape}, not {shape}")
        if sorted(runs[s]) != sorted(seeds) or sorted(acquired[s]) != sorted(seeds):
            raise ValueError(f"{s}: the runs are not those of the seeds {list(seeds)}")
    curves = []
    for c, budget in enumerate(BUDGETS):
        row: Dict[str, Any] = {"budget": budget}
        for s in STRATEGIES:
            f1 = _macro_f1(predictions[s][:, c, :], y)
            row[s] = {"macro_f1_mean": float(f1.mean()), "macro_f1_sd": float(f1.std(ddof=1))
                      if len(f1) > 1 else None}
        curves.append(row)
    same_start = bool(np.array_equal(predictions["typiclust"][:, 0, :],
                                     predictions["random"][:, 0, :]))
    at = {b: (predictions["typiclust"][:, cycle_of(b), :], predictions["random"][:, cycle_of(b), :])
          for b in (PRIMARY_BUDGET,) + SECONDARY_BUDGETS}
    primary = difference(*at[PRIMARY_BUDGET], y, groups)
    primary["reading"] = reading(primary["ci_low"], primary["ci_high"])
    primary["reading_text"] = READINGS[primary["reading"]]
    spread = [group_tools.two_way_bootstrap_by_group(*at[PRIMARY_BUDGET], y, N_CLASSES, groups,
                                                     B=BOOTSTRAP_B, seed=s)
              for s in SPREAD_SEEDS]
    primary["bounds_spread"] = {
        "seeds": list(SPREAD_SEEDS),
        "ci_low": [min(r["ci_low"] for r in spread), max(r["ci_low"] for r in spread)],
        "ci_high": [min(r["ci_high"] for r in spread), max(r["ci_high"] for r in spread)]}
    secondary = {b: difference(*at[b], y, groups) for b in SECONDARY_BUDGETS}
    adjusted = holm({b: secondary[b]["p_one_sided"] for b in SECONDARY_BUDGETS})
    for b in SECONDARY_BUDGETS:
        # tested only after H6: if H6 does not hold, none is said to hold
        secondary[b]["p_holm"] = adjusted[b]
        secondary[b]["holds_after_holm"] = bool(primary["reading"] == "holds"
                                                and adjusted[b] < FAMILY_ALPHA)
    first = group_tools.representatives(image_ids, groups)
    pa, pb = at[PRIMARY_BUDGET]
    by_group_one = protocol.two_way_bootstrap(pa[:, first], pb[:, first], y[first], N_CLASSES,
                                              B=BOOTSTRAP_B, seed=BOOTSTRAP_SEED)
    by_image = protocol.two_way_bootstrap(pa, pb, y, N_CLASSES, B=BOOTSTRAP_B,
                                          seed=BOOTSTRAP_SEED)
    calibration = {}
    c = cycle_of(PRIMARY_BUDGET)
    for s in STRATEGIES:
        probs = probabilities[s][:, c, :, :].astype(float)
        calibration[s] = {
            "ece_mean": float(np.mean([protocol.expected_calibration_error(p, y) for p in probs])),
            "brier_mean": float(np.mean([protocol.brier_score(p, y) for p in probs]))}
    return {
        "primary_budget": PRIMARY_BUDGET, "primary": primary,
        "secondary_budgets": [{"budget": b, **secondary[b]} for b in SECONDARY_BUDGETS],
        "same_heads_at_6_labels": same_start,
        "learning_curves": curves,
        "one_image_per_group": {"images": int(len(first)),
                                **{k: by_group_one[k] for k in ("estimate", "ci_low", "ci_high")}},
        "interval_by_image": {k: by_image[k] for k in ("estimate", "ci_low", "ci_high")},
        "calibration_at_primary_budget": calibration,
        "gate": gate_decisions(runs),
        "last_champions": last_champions(runs, predictions, y, seeds),
        "acquisition": acquisition(acquired, class_of, group_of),
    }
