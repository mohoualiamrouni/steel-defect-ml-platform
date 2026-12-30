"""A class of defect that a line did not make appears with a new campaign: what the platform's drift
check sees of it, and whether the loop's next labels hold it anyway. A measure without a hypothesis:
``docs/protocols/check-power.md`` declares it.

Both campaigns hold the classes that the line knows, on coils that the simulator's rule fills. Units
of the new class are then added to the coils of the second one, until they make up a share of its
images: but for these images, the two campaigns follow one law. A unit is a place of steel, with all
the images that show it (``docs/neu-photographs.md``).
"""
from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from steeldefect_loop import selection
from steeldefect_monitoring.drift import BANDWIDTHS, mmd_test
from steeldefect_simulator.coils import IMAGES_PER_COIL

#: The platform's drift check: its draws of coils and rows, and its parameters.
JOB = import_module("steeldefect_monitoring.databricks.01_drift_check")
#: The seed, and the first key of this module's random streams.
SEED, STREAM = 2026, 13
#: How many coils a campaign has, and the shares of the new class in the images of the second one.
SIZES, SHARES = (20, 50, 100), (0.05, 0.1, 0.2, 0.3)
#: The new class is on coils drawn among all those of the campaign, or among a quarter of them.
PLACEMENTS, RUN = ("spread", "in a run"), 0.25
#: The shares at which the next labels are drawn: the pool has too few images for 30%.
LABEL_SHARES = SHARES[:3]
#: The labels of a batch, as in the loop's cycles, and what the loop holds before this one.
BATCH, HELD = 11, ("the first labels", "one more batch")
#: How the next batch is picked: by TypiClust or by uniform draws, among all the images that have
#: arrived or among the new campaign's alone. ``typiclust`` is the loop's cycle, and
#: ``typiclust_new`` what it does after an alarm: there it is not told of the labels held.
WAYS = ("typiclust", "uniform", "typiclust_new", "uniform_new")
#: The cases of each new class in a cell, and those that one task does.
CASES, BLOCK = 50, 10
#: At a share of 0 the check alarms once in twenty. A size with fewer or more alarms than these on
#: its 300 cases voids the run: a right check gives one of the three sizes such a count four times
#: in a thousand.
SMALLEST_CONTROL, LARGEST_CONTROL = 5, 28

Coils = List[np.ndarray]                  # the rows of the images of each coil


@dataclass(frozen=True)
class Pool:
    """The images: their embeddings, their class numbers, and the units of each class."""
    X: np.ndarray
    classes: np.ndarray
    units: Tuple[Coils, ...]

    def known(self, new: int) -> List[Coils]:
        return [of_class for k, of_class in enumerate(self.units) if k != new]


def units_by_class(class_names: Sequence, places: Sequence, classes: Sequence) -> List[Coils]:
    """The rows of each place, class by class. A place counts under its most frequent class, as a
    group does in the simulator; its images of another class are left out, so that the images of a
    new class are all of it."""
    names, places = np.asarray(class_names), np.asarray(places)
    out: List[Coils] = [[] for _ in classes]
    for place in np.unique(places):
        rows = np.flatnonzero(places == place)
        k = int(np.argmax([(names[rows] == c).sum() for c in classes]))
        out[k].append(rows[names[rows] == classes[k]])
    return out


# -- the campaigns -----------------------------------------------------------------------------

def _shuffled(units: Sequence[Coils], rng: np.random.Generator) -> List[List[int]]:
    return [list(rng.permutation(len(of_class))) for of_class in units]


def _coil(units: Sequence[Coils], left: List[List[int]], rng: np.random.Generator) -> np.ndarray:
    """One coil as the simulator fills it at alpha = 1: a mixture of the classes, then whole units
    among those that are ``left``, until it holds 20 images or none is left."""
    mixture, rows = rng.dirichlet(np.ones(len(units))), []
    while len(rows) < IMAGES_PER_COIL and any(left):
        here = [k for k, stack in enumerate(left) if stack]
        k = here[int(rng.choice(len(here), p=mixture[here] / mixture[here].sum()))]
        rows.extend(units[k][left[k].pop()])
    return np.array(rows)


def filled(units: Sequence[Coils], n: int, rng: np.random.Generator) -> Coils:
    """``n`` coils drawn apart from each other, each like the first one of a simulator's layout. A
    unit may be on several coils, never twice on one."""
    return [_coil(units, _shuffled(units, rng), rng) for _ in range(n)]


def once(units: Sequence[Coils], rng: np.random.Generator) -> Tuple[Coils, Coils]:
    """The two campaigns of a pool whose images are placed once: a simulator's layout, whose coils
    are split at random in two halves."""
    left, coils = _shuffled(units, rng), []
    while any(left):
        coils.append(_coil(units, left, rng))
    order = rng.permutation(len(coils))
    half = len(coils) // 2
    return [coils[q] for q in order[:half]], [coils[q] for q in order[half:]]


def places(n: int, among: int, rng: np.random.Generator, placement: str) -> np.ndarray:
    """The coils, of ``n``, on which ``among`` units of the new class go, one after the other."""
    where = np.arange(n) if placement == "spread" else rng.permutation(n)[:max(1, round(RUN * n))]
    return where[rng.integers(0, len(where), among)]


def wanted_images(coils: Coils, share: float) -> int:
    """How many images of the new class make up ``share`` of the images of ``coils`` with them."""
    return round(share / (1 - share) * sum(map(len, coils)))


def fitting(units: Coils, wanted: int, rng: np.random.Generator, tries: int = 10_000) -> np.ndarray:
    """An order of the units, each once, such that those taken in this order, without the ones that
    would go past ``wanted`` images, hold exactly as many. Other orders are drawn again."""
    size = [len(u) for u in units]
    for _ in range(tries):
        order, placed = rng.permutation(len(units)), 0
        for u in order:
            placed += size[u] if placed + size[u] <= wanted else 0
        if placed == wanted:
            return order
    raise ValueError(f"no order of the {len(units)} units gives {wanted} images")


def with_new_class(coils: Coils, units: Coils, order: Sequence[int], where: Sequence[int],
                   share: float) -> Coils:
    """``coils`` with units of the new class, taken in ``order``, unit j on the coil ``where[j]``,
    until they make up ``share`` of the images. A unit that would go past it is left out, and so is
    one that its coil already holds."""
    wanted = wanted_images(coils, share)
    out, placed, held = [list(c) for c in coils], 0, set()
    for u, q in zip(order, where):
        if placed + len(units[u]) <= wanted and (u, q) not in held:
            out[q].extend(units[u].tolist())
            placed += len(units[u])
            held.add((u, q))
        if placed == wanted:
            return [np.array(c) for c in out]
    raise ValueError(f"the units give {placed} images of the new class, {wanted} are wanted")


# -- the check ---------------------------------------------------------------------------------

def p_value(X: np.ndarray, first: Coils, second: Coils, seed: int) -> float:
    """The p-value of the platform's check of the campaign ``second`` against ``first``: its draws
    of coils and of rows, its test and its parameters, without its store."""
    parameters, (draws, permutations) = JOB.DEFAULTS, JOB.streams(seed)
    names = [{f"{campaign}-{q:04d}": rows.tolist() for q, rows in enumerate(coils)}
             for campaign, coils in enumerate((first, second), 1)]
    kept = [JOB.draw_coils(list(coils), parameters["max_coils"], draws) for coils in names]
    drawn = [JOB.draw_rows({q: coils[q] for q in which}, parameters["max_rows_per_coil"], draws)
             for coils, which in zip(names, kept)]
    rows = [np.concatenate([of[q] for q in of]) for of in drawn]
    groups = [np.repeat(list(of), [len(r) for r in of.values()]) for of in drawn]
    return mmd_test(X[rows[0]], X[rows[1]], parameters["permutations"], permutations, *groups,
                    bandwidths=BANDWIDTHS).p_value


# -- the next labels ---------------------------------------------------------------------------

def initial(classes: np.ndarray, first: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One labeled image of each class that the rows ``first`` hold."""
    rows = np.sort(first)
    return np.array([rng.choice(rows[classes[rows] == c]) for c in np.unique(classes[rows])])


def picked(X: np.ndarray, among: np.ndarray, labels: np.ndarray, seed: int,
           round_: int) -> np.ndarray:
    """The rows that TypiClust labels next among ``among``, told of the images labeled so far."""
    rows = np.union1d(among, labels)
    chosen, _ = selection.typiclust(X[rows], np.isin(rows, labels), BATCH, seed, round_)
    return rows[chosen]


def next_labels(X: np.ndarray, first: np.ndarray, second: np.ndarray, labels: np.ndarray,
                seed: int, rng: np.random.Generator) -> Dict[str, np.ndarray]:
    """The next batch once the second campaign has arrived, picked in each of the :data:`WAYS`."""
    out, every = {}, np.union1d(first, second)
    for where, among, told in (("", every, labels), ("_new", second, labels[:0])):
        out["typiclust" + where] = picked(X, among, told, seed, 2)
        out["uniform" + where] = rng.permutation(np.setdiff1d(among, labels))[:BATCH]
    return out


# -- the cases ---------------------------------------------------------------------------------

def _rng(*keys: int) -> np.random.Generator:
    return np.random.default_rng([SEED, STREAM, *keys])


def _seed(rng: np.random.Generator) -> int:
    return int(rng.integers(2 ** 31))


def alarms_case(pool: Pool, n: int, new: int, case: int) -> Dict[str, Any]:
    """The p-values of the check, for one draw of ``n`` known coils a side, without the new class
    and with each share of it, spread and in a run."""
    rng = _rng(1, n, new, case)
    first, second = filled(pool.known(new), n, rng), filled(pool.known(new), n, rng)
    units = pool.units[new]
    order = rng.integers(0, len(units), 5 * wanted_images(second, SHARES[-1]))
    out = {"none": p_value(pool.X, first, second, _seed(rng))}
    for placement in PLACEMENTS:
        where = places(n, len(order), rng, placement)
        out[placement] = [p_value(pool.X, first, with_new_class(second, units, order, where, s),
                                  _seed(rng)) for s in SHARES]
    return out


def labels_case(pool: Pool, new: int, case: int) -> Dict[str, Any]:
    """For each share of the new class on a pool placed once: the p-values of the check, and how
    many images of the class each next batch holds, from each set of labels held before it."""
    rng = _rng(2, new, case)
    first, second = once(pool.known(new), rng)
    units, seed, old = pool.units[new], _seed(rng), np.concatenate(first)
    held = [initial(pool.classes, old, rng)]
    held.append(np.concatenate([held[0], picked(pool.X, old, held[0], seed, 1)]))
    out: Dict[str, Any] = {**{p: [] for p in PLACEMENTS}, **{name: [] for name in HELD}}
    for share in LABEL_SHARES:
        order = fitting(units, wanted_images(second, share), rng)
        for placement in PLACEMENTS:
            where = places(len(second), len(order), rng, placement)
            coils = with_new_class(second, units, order, where, share)
            out[placement].append(p_value(pool.X, first, coils, _seed(rng)))
        rows = np.concatenate(coils)                  # the same images in both placements
        for name, labels in zip(HELD, held):
            batch = next_labels(pool.X, old, rows, labels, seed, rng)
            out[name].append({way: int((pool.classes[batch[way]] == new).sum()) for way in WAYS})
    return out


# -- the tasks ---------------------------------------------------------------------------------

def tasks(n_classes: int) -> List[Tuple]:
    """Every task, ``(kind, its arguments...)``, the longest first."""
    blocks = [(new, block) for new in range(n_classes) for block in range(CASES // BLOCK)]
    return [*(("alarms", n, *b) for n in sorted(SIZES, reverse=True) for b in blocks),
            *(("labels", *b) for b in blocks)]


_POOL: List[Pool] = []


def give(pool: Pool) -> None:
    """The pool that :func:`do` works on, in this process."""
    _POOL[:] = [pool]


def do(task: Tuple) -> List[Dict[str, Any]]:
    """The cases of a task."""
    kind, *of, block = task
    case = {"alarms": alarms_case, "labels": labels_case}[kind]
    return [case(_POOL[0], *of, c) for c in range(block * BLOCK, (block + 1) * BLOCK)]


# -- what the run reports ----------------------------------------------------------------------

def counted(hits: np.ndarray, classes: Sequence[str]) -> Dict[str, Any]:
    """How often something happens over (classes, cases): the count, the share with its exact 95%
    interval, and the count for each new class."""
    from scipy.stats import beta

    hits = np.asarray(hits, dtype=bool)
    k, n = int(hits.sum()), hits.size
    return {"cases": n, "count": k, "share": k / n,
            "low": float(beta.ppf(0.025, k, n - k + 1)) if k else 0.0,
            "high": float(beta.ppf(0.975, k + 1, n - k)) if k < n else 1.0,
            "by_class": dict(zip(classes, hits.sum(axis=1).tolist()))}


def read(found: Mapping[Tuple, List[Dict]], classes: Sequence[str]) -> Dict[str, Any]:
    """What the plan reports, from the cases of each task."""
    level = JOB.DEFAULTS["alpha"]

    def cases(kind: str, *of) -> List[List[Dict]]:
        return [[c for block in range(CASES // BLOCK) for c in found[(kind, *of, new, block)]]
                for new in range(len(classes))]

    def of(rows: List[List[Dict]], pick) -> np.ndarray:
        return np.array([[pick(c) for c in of_class] for of_class in rows])

    alarms, labels = {}, {}
    for n in SIZES:
        rows = cases("alarms", n)
        alarms[str(n)] = {
            "none": counted(of(rows, lambda c: c["none"] <= level), classes),
            **{p: {f"{s:g}": counted(of(rows, lambda c: c[p][j] <= level), classes)
               for j, s in enumerate(SHARES)} for p in PLACEMENTS}}
    rows = cases("labels")
    for name in HELD:
        labels[name] = {}
        for j, s in enumerate(LABEL_SHARES):
            images = {w: of(rows, lambda c: c[name][j][w]) for w in WAYS}
            missed, brought = images["typiclust"] == 0, images["typiclust_new"] > 0
            alarm = {p: of(rows, lambda c: c[p][j] <= level) for p in PLACEMENTS}
            labels[name][f"{s:g}"] = {
                **{w: {**counted(images[w] > 0, classes), "images": float(images[w].mean())}
                   for w in WAYS},
                "typiclust_misses_and_typiclust_new_holds_it": counted(missed & brought, classes),
                "typiclust_misses_and_the_check_alarms": {
                    p: counted(missed & alarm[p], classes) for p in PLACEMENTS},
                "and_typiclust_new_holds_it": {
                    p: counted(missed & alarm[p] & brought, classes) for p in PLACEMENTS}}
    control = {n: of_size["none"]["count"] for n, of_size in alarms.items()}
    return {"alarms": alarms, "next_labels": labels,
            "alarms_of_the_label_cases": {
                p: {f"{s:g}": counted(of(rows, lambda c: c[p][j] <= level), classes)
                    for j, s in enumerate(LABEL_SHARES)} for p in PLACEMENTS},
            "control": {"alarms": control, "smallest": SMALLEST_CONTROL, "largest": LARGEST_CONTROL,
                        "passed": all(SMALLEST_CONTROL <= k <= LARGEST_CONTROL
                                      for k in control.values())}}
