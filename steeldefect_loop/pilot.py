"""The pilot of the loop's experiment: TypiClust against uniform draws, on the pool alone.

``PILOT.md`` gives the plan; this module is its code. Before the protocol of H6 is written,
the pilot measures, inside the pool, how far TypiClust's macro-F1 lies from uniform draws' at
each label budget of the loop's schedule, how much that difference varies, and what power the
registered test would have at each budget. It reads no image of the A/B subset or of the test.

The pool's near-duplicate groups are dealt into folds that no group crosses
(:func:`group_folds`). Each fold in turn is the pseudo-test, and the other folds the
pseudo-pool, on which the loop's schedule runs (:func:`run_schedule`): a class-stratified
initial set, then cycles of TypiClust picks or uniform draws
(:mod:`steeldefect_loop.selection`), each followed by the loop's head
(:class:`steeldefect_perception.head.PerceptionHead`). Both strategies start from the same
initial set for a fold and a seed. :func:`analyse` turns the pseudo-test predictions into the
differences, their variance components, the power of the registered test at each budget,
the pilot's own uncertainty (:func:`fold_replicates`), the recommendation of the rule fixed in
``PILOT.md``, and the descriptive measures.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from steeldefect_loop import selection

N_FOLDS = 3
FOLD_SEED = 2026
#: Twenty seeds that the registered run will not use (it uses 0 to 19).
PILOT_SEEDS = tuple(range(1000, 1020))
INITIAL_PER_CLASS, BATCH, CYCLES = 1, 11, 8
STRATEGIES = ("typiclust", "random")
#: The budgets among which the rule recommends H6's.
CANDIDATE_BUDGETS = (17, 28, 39, 50)
#: The registered test's largest unit (a near-duplicate group): larger units of the pool never
#: enter a pseudo-test, which is built like the test (H5-G's summary, split.largest_test_group).
LARGEST_TEST_UNIT = 13
POWER_SEEDS = (10, 20)
#: H6's seeds per strategy: the rule ranks the budgets by the power for that many.
RULE_SEEDS = 20
#: Below this power at the recommended budget, computed at Δ̄ minus the pilot's own SE, the
#: protocol of H6 says beforehand that its test is not expected to hold.
EXPECTATION_FLOOR = 0.5
GROUP_BOOTSTRAP_B, BOOTSTRAP_SEED = 1000, 2026
#: The replicates of the pilot's own uncertainty, which also give each fold's interval; fold
#: f's generator is seeded ``BOOTSTRAP_SEED + f``, so that the folds are drawn independently.
PILOT_BOOTSTRAP_B = 2000
#: The oracle's random stream of a seed's initial set (steeldefect_loop.oracle).
INITIAL_STREAM = 3
Z_975, Z_80 = 1.959963984540054, 0.8416212335729143


def group_folds(groups: Sequence, y: Sequence[int], n_folds: int = N_FOLDS,
                seed: int = FOLD_SEED, largest: int = LARGEST_TEST_UNIT) -> np.ndarray:
    """Each image's fold, 0 to ``n_folds`` - 1, no group in two folds; -1 for the images of a
    group larger than ``largest``, which stay in every pseudo-pool.

    Groups are dealt largest first, ties in an order drawn from ``seed``, each to the fold
    that holds the fewest images of the group's class (its images' most frequent class, the
    lowest on a tie), then the fewest images, then the lowest fold; a fold counts each of the
    group's images under the image's own class."""
    groups, y = np.asarray(groups), np.asarray(y, dtype=int)
    names, inverse = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inverse == g) for g in range(len(names))]
    sizes = np.array([len(m) for m in members])
    n_classes = int(y.max()) + 1
    group_class = [int(np.bincount(y[m], minlength=n_classes).argmax()) for m in members]
    tiebreak = np.random.default_rng(seed).permutation(len(names))
    order = sorted((g for g in range(len(names)) if sizes[g] <= largest),
                   key=lambda g: (-sizes[g], tiebreak[g]))
    counts = np.zeros((n_folds, n_classes), dtype=int)
    totals = np.zeros(n_folds, dtype=int)
    fold = np.full(len(y), -1, dtype=int)
    for g in order:
        c = group_class[g]
        f = min(range(n_folds), key=lambda k: (counts[k, c], totals[k], k))
        fold[members[g]] = f
        counts[f] += np.bincount(y[members[g]], minlength=n_classes)
        totals[f] += sizes[g]
    return fold


def effective_units(sizes: Sequence[int]) -> float:
    """(sum of the units' sizes)^2 / sum of their squares: the number of equal units whose
    mean varies as much as the mean of these, when a unit's images behave alike."""
    sizes = np.asarray(sizes, dtype=float)
    return float(sizes.sum() ** 2 / (sizes ** 2).sum())


def fold_structure(folds: np.ndarray, y: np.ndarray, groups: np.ndarray,
                   n_classes: int) -> List[Dict[str, Any]]:
    """Each fold's images, units, effective units and images per class; fold -1 is the
    groups that stay in every pseudo-pool."""
    out = []
    for f in sorted(set(int(v) for v in folds)):
        mine = folds == f
        _, sizes = np.unique(groups[mine], return_counts=True)
        out.append({"fold": f, "images": int(mine.sum()), "units": int(len(sizes)),
                    "effective_units": effective_units(sizes),
                    "per_class": np.bincount(y[mine], minlength=n_classes).tolist()})
    return out


def initial_set(y: np.ndarray, candidates: np.ndarray, per_class: int, seed: int,
                n_classes: int) -> np.ndarray:
    """``per_class`` of ``candidates`` (indices) of each class, drawn from the oracle's stream
    of ``seed``, classes in order: the oracle's draw over indices instead of image ids."""
    rng = np.random.default_rng([seed, INITIAL_STREAM])
    picked: List[int] = []
    for k in range(n_classes):
        members = np.sort(candidates[y[candidates] == k])
        if len(members) < per_class:
            raise ValueError(f"class {k} has {len(members)} candidates")
        picked += rng.choice(members, size=per_class, replace=False).tolist()
    return np.sort(np.asarray(picked, dtype=int))


def run_schedule(X: np.ndarray, y: np.ndarray, train: Sequence[int], test: Sequence[int],
                 strategy: str, seed: int, n_classes: int,
                 per_class: int = INITIAL_PER_CLASS, batch: int = BATCH,
                 cycles: int = CYCLES) -> List[Dict[str, Any]]:
    """The loop's schedule on the pseudo-pool ``train`` (indices of ``X``): for the initial
    set (cycle 0) and each later cycle, the budget, the labeled indices and the predictions
    on ``test`` of the head fitted on every label so far."""
    from steeldefect_perception.head import PerceptionHead

    train, test = np.sort(np.asarray(train, dtype=int)), np.asarray(test, dtype=int)
    if np.intersect1d(train, test).size:
        raise ValueError("the pseudo-pool and the pseudo-test share images")
    if strategy not in STRATEGIES:
        raise ValueError(f"strategy {strategy!r} is not one of {STRATEGIES}")
    X_train = X[train]
    labeled = np.isin(train, initial_set(y, train, per_class, seed, n_classes))
    out = []
    for cycle in range(cycles + 1):
        if cycle:
            if strategy == "typiclust":
                picks, _ = selection.typiclust(X_train, labeled, batch, seed, cycle)
            else:
                picks = selection.uniform(labeled, batch, seed)
            labeled[picks] = True
        chosen = train[labeled]
        head = PerceptionHead(n_classes, "pilot", seed=seed).fit(X[chosen], y[chosen])
        out.append({"cycle": cycle, "budget": int(labeled.sum()), "labeled": chosen.copy(),
                    "test": test, "pred": head.predict(X[test]).astype(np.int8)})
    return out


def power(delta: float, se: float) -> float:
    """The probability that the lower bound of a two-sided 95% interval lies above 0, for a
    normal estimate of mean ``delta`` and standard error ``se``."""
    if se <= 0:
        return float(delta > 0)
    return 0.5 * math.erfc(-(delta / se - Z_975) / math.sqrt(2.0))


def recommend(powers: Mapping[int, float], candidates: Sequence[int] = CANDIDATE_BUDGETS) -> int:
    """The rule of ``PILOT.md``: the candidate budget with the highest power, the smaller on a
    tie. The pilot reads the pool alone, so the choice can change H6's power, not its error
    rate: no budget is imposed when every power is low."""
    return int(max(candidates, key=lambda n: (powers[n], -n)))


def expected_to_hold(power_at_delta_minus_pilot_se: float) -> bool:
    """The rule's expectation for H6's test at a budget: its power for RULE_SEEDS seeds, at Δ̄
    minus the pilot's own SE, reaches EXPECTATION_FLOOR."""
    return bool(power_at_delta_minus_pilot_se >= EXPECTATION_FLOOR)


def _macro_f1(pred: np.ndarray, y: np.ndarray, n_classes: int) -> np.ndarray:
    from steeldefect_perception import protocol

    return protocol.macro_f1_rows(pred, y, n_classes)


def group_resample(pred_a: np.ndarray, pred_b: np.ndarray, y: np.ndarray,
                   groups: Sequence, n_classes: int, B: int, seed: int) -> Tuple[float, float]:
    """When the test's groups are drawn again with replacement, the seeds kept: the mean
    variance of one seed's difference of macro-F1, and the mean covariance of two seeds'.
    The variance of the mean of S seeds is then ``c + (v - c) / S``."""
    from steeldefect_perception import groups as group_tools

    members = group_tools.group_members(groups)
    rng = np.random.default_rng(seed)
    D = np.empty((B, pred_a.shape[0]))
    for b in range(B):
        cols = np.concatenate([members[g] for g in rng.integers(0, len(members), len(members))])
        D[b] = (_macro_f1(pred_a[:, cols], y[cols], n_classes)
                - _macro_f1(pred_b[:, cols], y[cols], n_classes))
    S = D.shape[1]
    v = float(D.var(axis=0, ddof=1).mean())
    mean_var = float(D.mean(axis=1).var(ddof=1))
    c = (S * mean_var - v) / (S - 1) if S > 1 else 0.0
    return v, float(c)


def fold_replicates(preds: Mapping[int, Tuple[np.ndarray, np.ndarray]], y: np.ndarray,
                    groups: Sequence, n_classes: int, B: int, seed: int) -> np.ndarray:
    """B replicates of a fold's Δ̄ at each budget of ``preds`` (budget: TypiClust's and uniform
    draws' predictions, D seeds x N images each), one column per budget in that order.

    Each replicate draws, from one generator, the D seeds and then the units with replacement,
    as :func:`steeldefect_perception.groups.two_way_bootstrap_by_group` draws them, and applies
    that draw to every budget: with the same B and seed, a budget's column is that function's
    replicates, and the budgets' columns are paired."""
    from steeldefect_perception import groups as group_tools

    members = group_tools.group_members(groups)
    budgets = list(preds)
    D, G = preds[budgets[0]][0].shape[0], len(members)
    rng = np.random.default_rng(seed)
    out = np.empty((B, len(budgets)))
    for b in range(B):
        rows, picked = rng.integers(0, D, D), rng.integers(0, G, G)
        cols = np.concatenate([members[k] for k in picked])
        for j, n in enumerate(budgets):
            pred_a, pred_b = preds[n]
            out[b, j] = np.mean(_macro_f1(pred_a[rows][:, cols], y[cols], n_classes)
                                - _macro_f1(pred_b[rows][:, cols], y[cols], n_classes))
    return out


def _class_imbalance(labels: np.ndarray, n_classes: int) -> float:
    shares = np.bincount(labels, minlength=n_classes) / len(labels)
    return float(0.5 * np.abs(shares - 1.0 / n_classes).sum())


def analyse(runs: Mapping[Tuple[int, int, str], List[Dict[str, Any]]], y: np.ndarray,
            groups: Sequence, folds: np.ndarray, n_classes: int,
            test_unit_sizes: Sequence[int], seeds: Sequence[int] = PILOT_SEEDS
            ) -> Dict[str, Any]:
    """The pilot's numbers from its runs: ``runs[(fold, seed, strategy)]`` is the output of
    :func:`run_schedule` with that fold as pseudo-test; ``test_unit_sizes`` the sizes of the
    registered test's units, to which the test's part of the variance is scaled."""
    y, groups, folds = np.asarray(y), np.asarray(groups), np.asarray(folds)
    fold_ids = sorted(set(int(f) for f in folds) - {-1})
    test_effective = effective_units(test_unit_sizes)
    test_units = len(test_unit_sizes)
    budgets = [c["budget"] for c in runs[(fold_ids[0], seeds[0], STRATEGIES[0])]]
    candidates = [n for n in CANDIDATE_BUDGETS if n in budgets]
    if not candidates:
        raise ValueError(f"no budget of {CANDIDATE_BUDGETS} was reached")
    tests = {f: np.flatnonzero(folds == f) for f in fold_ids}
    preds: Dict[Tuple[int, int], Dict[str, np.ndarray]] = {}
    for f in fold_ids:
        for seed in seeds:
            for s in STRATEGIES:
                cycles = runs[(f, seed, s)]
                if [run["budget"] for run in cycles] != budgets or not all(
                        np.array_equal(run["test"], tests[f]) for run in cycles):
                    raise ValueError(f"run {(f, seed, s)} is not fold {f}'s, on budgets "
                                     f"{budgets}")
        for c in range(len(budgets)):
            preds[(f, c)] = {s: np.stack([runs[(f, seed, s)][c]["pred"] for seed in seeds])
                             for s in STRATEGIES}
    per_budget = []
    for c, budget in enumerate(budgets):
        deltas, f1, fold_rows = [], {s: [] for s in STRATEGIES}, []
        for f in fold_ids:
            test, p = tests[f], preds[(f, c)]
            scores = {s: _macro_f1(p[s], y[test], n_classes) for s in STRATEGIES}
            d = scores["typiclust"] - scores["random"]
            deltas.append(d)
            for s in STRATEGIES:
                f1[s].append(scores[s])
            _, sizes = np.unique(groups[test], return_counts=True)
            v, cov = group_resample(p["typiclust"], p["random"], y[test], groups[test],
                                    n_classes, GROUP_BOOTSTRAP_B, BOOTSTRAP_SEED)
            fold_rows.append({"fold": f, "delta": float(d.mean()),
                              "sigma_seed": float(d.std(ddof=1)),
                              "test_var_one_seed": v, "test_cov_two_seeds": cov,
                              "units": int(len(sizes)),
                              "effective_units": effective_units(sizes)})
        delta = float(np.mean(np.concatenate(deltas)))
        sigma_seed = float(math.sqrt(np.mean([r["sigma_seed"] ** 2 for r in fold_rows])))
        row = {"budget": budget, "macro_f1": {s: float(np.mean(np.concatenate(f1[s])))
                                              for s in STRATEGIES},
               "delta": delta, "sigma_seed": sigma_seed, "folds": fold_rows,
               "seeds_ahead": int(sum((d > 0).sum() for d in deltas)),
               "seeds_behind": int(sum((d < 0).sum() for d in deltas)),
               "runs": int(sum(len(d) for d in deltas))}
        for S in POWER_SEEDS:
            # the test's part for the mean of S seeds, in each fold, scaled to the test by the
            # effective number of units (by the count of units, as a sensitivity), averaged
            # over the folds as a variance
            by_effective, by_count = [], []
            for r in fold_rows:
                var_s = r["test_cov_two_seeds"] + (r["test_var_one_seed"]
                                                   - r["test_cov_two_seeds"]) / S
                by_effective.append(var_s * r["effective_units"] / test_effective)
                by_count.append(var_s * r["units"] / test_units)
            for name, parts in (("", by_effective), ("_by_unit_count", by_count)):
                se = math.sqrt(sigma_seed ** 2 / S + max(float(np.mean(parts)), 0.0))
                row[f"se_{S}_seeds{name}"] = se
                row[f"power_{S}_seeds{name}"] = power(delta, se)
                row[f"detectable_{S}_seeds{name}"] = (Z_975 + Z_80) * se
        # as the seeds grow without limit, only the covariance of two seeds' differences stays
        se = math.sqrt(max(float(np.mean([r["test_cov_two_seeds"] * r["effective_units"]
                                          / test_effective for r in fold_rows])), 0.0))
        row["se_unlimited_seeds"], row["power_unlimited_seeds"] = se, power(delta, se)
        per_budget.append(row)
    rows = {r["budget"]: r for r in per_budget}
    fold_intervals, replicates = _pilot_uncertainty(preds, rows, y, groups, tests, budgets,
                                                    candidates, n_classes, len(seeds))
    powers = {n: rows[n][f"power_{RULE_SEEDS}_seeds"] for n in candidates}
    best = recommend(powers, candidates)
    adjusted = rows[best][f"power_{RULE_SEEDS}_seeds_at_delta_minus_pilot_se"]
    return {"per_budget": per_budget, "fold_intervals": fold_intervals,
            "recommendation": {
                "budget": best, "candidates": candidates, "seeds": RULE_SEEDS,
                "power": powers[best], "power_at_delta_minus_pilot_se": adjusted,
                "power_unlimited_seeds": rows[best]["power_unlimited_seeds"],
                "share_first": rows[best]["share_first"],
                "expected_to_hold": rows[best]["expected_to_hold"],
                "reason": f"the candidate with the highest estimated power for {RULE_SEEDS} "
                          f"seeds"},
            "pilot_replicates": replicates,
            "test_effective_units": test_effective,
            "gate_planning": _gate_planning(runs, y, folds, fold_ids, seeds, budgets),
            "acquisition": _acquisition(runs, y, groups, fold_ids, seeds, budgets, n_classes)}


def _pilot_uncertainty(preds, rows, y, groups, tests, budgets, candidates, n_classes,
                       n_seeds) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """At the candidate budgets: each fold's replicates (:func:`fold_replicates`), its
    interval, and the ratio of the interval's half-width to the approximation's at the fold's
    own size; the pilot's own SE of Δ̄ from the folds' components, and the power for RULE_SEEDS
    seeds at Δ̄ minus that SE; over the replicates of Δ̄ (the mean over the folds), their SD
    (wider: the two-way bootstrap counts the seed x unit interaction three times) and the share
    of replicates in which each budget has the highest power, each budget's SE held at its
    estimate. Written into ``rows``."""
    reps, intervals = [], {n: [] for n in candidates}
    for f, test in tests.items():
        fold_preds = {n: (preds[(f, budgets.index(n))]["typiclust"],
                          preds[(f, budgets.index(n))]["random"]) for n in candidates}
        r = fold_replicates(fold_preds, y[test], groups[test], n_classes, PILOT_BOOTSTRAP_B,
                            BOOTSTRAP_SEED + f)
        reps.append(r)
        for j, n in enumerate(candidates):
            fr = next(x for x in rows[n]["folds"] if x["fold"] == f)
            low, high = np.quantile(r[:, j], [0.025, 0.975], method="weibull")
            se_f = math.sqrt(max(fr["sigma_seed"] ** 2 / n_seeds + fr["test_cov_two_seeds"]
                                 + (fr["test_var_one_seed"] - fr["test_cov_two_seeds"])
                                 / n_seeds, 0.0))
            intervals[n].append({"fold": f, "units": fr["units"], "estimate": fr["delta"],
                                 "ci_low": float(low), "ci_high": float(high),
                                 "half_width_ratio": (float((high - low) / 2 / (Z_975 * se_f))
                                                      if se_f > 0 else None)})
    mean = np.mean(reps, axis=0)
    ses = np.array([rows[n][f"se_{RULE_SEEDS}_seeds"] for n in candidates])
    wins = np.zeros(len(candidates))
    for b in range(mean.shape[0]):
        first = recommend({n: power(mean[b, j], ses[j]) for j, n in enumerate(candidates)},
                          candidates)
        wins[candidates.index(first)] += 1
    for j, n in enumerate(candidates):
        # a fold's Δ̄ varies over seeds and units as σ_s² / S + c: σ_s² holds the seed x unit
        # interaction once, c the units' own part; the folds are independent
        parts = [fr["sigma_seed"] ** 2 / n_seeds + fr["test_cov_two_seeds"]
                 for fr in rows[n]["folds"]]
        pilot_se = math.sqrt(max(float(np.sum(parts)), 0.0)) / len(parts)
        rows[n]["pilot_se"] = pilot_se
        rows[n]["replicates_sd"] = float(mean[:, j].std(ddof=1))
        adjusted = power(rows[n]["delta"] - pilot_se, ses[j])
        rows[n][f"power_{RULE_SEEDS}_seeds_at_delta_minus_pilot_se"] = adjusted
        rows[n]["expected_to_hold"] = expected_to_hold(adjusted)
        rows[n]["share_first"] = float(wins[j] / mean.shape[0])
    sd = mean.std(axis=0)
    corr = [[float(np.corrcoef(mean[:, i], mean[:, j])[0, 1]) if sd[i] > 0 and sd[j] > 0
             else None for j in range(len(candidates))] for i in range(len(candidates))]
    return ([{"budget": n, "folds": intervals[n]} for n in candidates],
            {"B": int(mean.shape[0]), "seeds": [BOOTSTRAP_SEED + f for f in tests],
             "budgets": candidates, "correlation": corr})


def _gate_planning(runs, y, folds, fold_ids, seeds, budgets) -> List[Dict[str, Any]]:
    """For each cycle, between the head of the previous cycle and this one, on the
    pseudo-test: the share of images on which exactly one is right, and the gain of
    accuracy; medians over folds and seeds, per strategy."""
    out = []
    for c in range(1, len(budgets)):
        row = {"budget": budgets[c]}
        for s in STRATEGIES:
            discordance, gain = [], []
            for f in fold_ids:
                truth = y[folds == f]
                for seed in seeds:
                    before = runs[(f, seed, s)][c - 1]["pred"] == truth
                    after = runs[(f, seed, s)][c]["pred"] == truth
                    discordance.append(float(np.mean(before != after)))
                    gain.append(float(np.mean(after) - np.mean(before)))
            row[s] = {"discordance_median": float(np.median(discordance)),
                      "gain_median": float(np.median(gain))}
        out.append(row)
    return out


def _acquisition(runs, y, groups, fold_ids, seeds, budgets, n_classes) -> List[Dict[str, Any]]:
    """Of the labels each strategy has acquired at each budget: the class balance (total
    variation distance from equal shares), the units covered, and the share of labels that
    share a group with another label; means over folds and seeds."""
    out = []
    for c, budget in enumerate(budgets):
        row = {"budget": budget}
        for s in STRATEGIES:
            tv, units, shared = [], [], []
            for f in fold_ids:
                for seed in seeds:
                    chosen = runs[(f, seed, s)][c]["labeled"]
                    tv.append(_class_imbalance(y[chosen], n_classes))
                    names, counts = np.unique(groups[chosen], return_counts=True)
                    units.append(len(names))
                    shared.append(float(counts[counts > 1].sum() / len(chosen)))
            row[s] = {"class_imbalance": float(np.mean(tv)), "units": float(np.mean(units)),
                      "labels_sharing_a_group": float(np.mean(shared))}
        out.append(row)
    return out
