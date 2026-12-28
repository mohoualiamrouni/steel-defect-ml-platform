"""H9's pilot looked at again, after its run. Exploratory.

These looks are in no protocol. They were added after the run, to say where some of the pilot's
numbers come from, and the Results of ``docs/protocols/h9-pilot.md`` mark each use of them. They
test nothing and decide nothing: no rule of the plan reads them, and H9 takes no setting from them.

    python experiments/neu/run_regret_pilot_after_neu.py [--neu-root FOLDER] [--manifest FOLDER]

The folds, the heads, the severity models and the package are the pilot's: the script stops if
they are not those that the pilot's summary describes, or if a file that it rests on changes while
it runs. The layouts are others, but for the last item:

* ``runs``: what each run gains when its last champion is one head, as in H9, where the pilot
  averages each run over five numbers of labels;
* ``plans``: what the plans of the first and of the last champions hold, what a scrap band meets
  in them, the grades that they promise to the pieces that hold a defect, and the area that falls
  short of its promise;
* ``lost_when``: what the plans lose when fewer measured defects teach the severity model, or when
  the areas of the defects are unknown or misread;
* ``coverage``: what the severity intervals hold of each class's severities, and on a test of as
  many images of each class;
* ``first_layouts``: the policies on the pilot's first 20 layouts of fold 0, where the explorations
  before the plan had used a draft of the package.

Summary: ``results/neu/outputs_regret_pilot_after_neu_summary.json``. Half an hour or so on one
process, with the versions of ``requirements-lock.txt``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from typing import Dict, List, Mapping, Sequence, Tuple

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [HERE, os.path.dirname(os.path.abspath(__file__))]

import run_regret_pilot_neu as runner  # noqa: E402  (first: it keeps the libraries on one thread)
import numpy as np  # noqa: E402

import registered_run as registered  # noqa: E402
from datamining.cutting.constraints import CuttingConstraints  # noqa: E402
from datamining.cutting.guillotine_optimizer import n_cuts  # noqa: E402
from registered_run import Stop  # noqa: E402
from steeldefect_decision import pilot, planning, regret, study, truth  # noqa: E402
from steeldefect_simulator import coils as sim  # noqa: E402

SUMMARY_FILE = "results/neu/outputs_regret_pilot_after_neu_summary.json"
#: No study and no dataset of the pilot has the layouts from this one on, 100 for each fold.
START = 91_000
RUN_LAYOUTS, SIDE_LAYOUTS = 40, pilot.SIDE_LAYOUTS
#: The declared price of a cut, and that of most of the explorations.
COSTS = (study.COST, 20.0)
#: What :func:`read_plan` gives: numbers of cuts, then areas in m², and in m² of grade A for what
#: a band takes away.
READ = ("cuts", "area_of_the_pieces_with_a_defect", "area_that_a_band_hits", "lost_to_a_band",
        "short_without_the_bands", "short", *(f"promised_{g}" for g in ("A", "B", "C", "scrap")))


def coils_of(fold: pilot.Fold, n_layouts: int, setting: study.Setting = study.Setting()
             ) -> List[regret.Placed]:
    """The coils of the first ``n_layouts`` of a fold's layouts here."""
    start = START + 100 * fold.number
    return study.flat(pilot.layouts(fold.images, setting, range(start, start + n_layouts)))


def runs(fold: pilot.Fold) -> List[float]:
    """What each run gains, m² of grade A a coil: its last champion has as many labels as that of
    H6's run of the same rank."""
    gain, _ = pilot.gains(coils_of(fold, RUN_LAYOUTS), study.first_and_last(fold),
                          fold.world.model, fold.images.area, fold.world.chances, study.Setting())
    return gain.mean(axis=0).tolist()


def read_plan(coil: regret.Placed, planner, plan, believed: np.ndarray, real: np.ndarray,
              limits: CuttingConstraints) -> List[float]:
    """:data:`READ` of one plan of a coil. ``believed`` and ``real`` (defects, grades): the chances
    of each grade for who made the plan, and under the simulator's rule."""
    area, hits = planner.areas(plan), regret.band_hits(planner, plan, coil.x)
    holds = planner.inside(plan).any(axis=1)
    promised = planning.promised_grades(planner, plan, believed)
    scrap = len(limits.grade_values) - 1
    kept = planner.piece_chances(plan, real)[np.arange(len(plan)), promised]
    may_fall = promised != scrap                                     # nothing is worse than scrap
    worth = planner.expected_piece_values(plan, real)
    return [n_cuts(plan), area[holds].sum(), (area * hits).sum(),
            ((worth - limits.grade_values[scrap] * area) * hits).sum(),
            (area * (1 - kept))[may_fall].sum(),
            (area * (1 - kept * (1 - sim.SCRAP_BAND_P * hits)))[may_fall].sum(),
            *(area[holds & (promised == grade)].sum() for grade in range(scrap + 1))]


def plans(fold: pilot.Fold, cost: float) -> Dict[str, Dict[str, float]]:
    """:data:`READ`, on average over the coils and the runs, for the plans of the first champions,
    of the heads on 17 labels, of the last champions and of the true classes."""
    setting = study.Setting(cost=cost)
    limits, coils = setting.constraints, coils_of(fold, SIDE_LAYOUTS, setting)
    known = {**study.first_and_last(fold), "17 labels": fold.heads[:, study.BUDGETS.index(17)]}
    believed = {name: fold.world.model.grade_chances(p, fold.images.area, study.THRESHOLDS)
                for name, p in known.items()}
    found: Dict[str, List] = {name: [] for name in known}
    for coil in coils:
        planner, real = coil.planner(limits, setting.grid), fold.world.chances[coil.defects]
        for name, of in believed.items():
            mine = of[:, coil.defects]
            found[name] += [read_plan(coil, planner, plan, mine[k], real, limits)
                            for k, plan in enumerate(planning.plans(planner, mine))]
    return {name: dict(zip(READ, np.mean(rows, axis=0).tolist())) for name, rows in found.items()}


def given(fold: pilot.Fold, what: str, *how) -> Dict[str, float]:
    """What the plans of the first champions, of the last and of the true classes are worth, when
    the severity model and the areas are the ``declared`` ones, or what item 10 of the plan makes
    of them: so many ``measured`` defects (their number, and which of the pilot's draws), or the
    ``area`` of every defect unknown or misread, for the model and for the plans."""
    model, area = fold.world.model, fold.images.area
    if what == "measured":
        n, draw = how
        taught = pilot.measured(fold.taught, n, pilot._rng(4, fold.number, n, draw))
        model = regret.taught_model(taught, seeds=study.SPLITS)
    elif what == "area":
        if how == ("unknown",):
            of_taught, area = (np.full(len(of), fold.taught.area.mean())
                               for of in (fold.taught, fold.images))
        else:
            rng = pilot._rng(6, fold.number)
            of_taught, area = (pilot.misread(of.area, rng) for of in (fold.taught, fold.images))
        model = pilot.fit_with_areas(fold.taught, of_taught)
    beliefs = {name: model.grade_chances(p, area, study.THRESHOLDS)
               for name, p in study.first_and_last(fold).items()}
    found = study.worths(coils_of(fold, SIDE_LAYOUTS), beliefs, fold.world.chances, study.Setting())
    return {name: float(found[name].expected.mean()) for name in beliefs}


def coverage(fold: pilot.Fold) -> Dict[str, Dict]:
    """The share of the severities that the intervals hold, with the noise integrated: class by
    class, and when each class weighs the same, as on a test like the one on which the plan's item 8
    counts how often the design's criterion fails."""
    out = {}
    for name, of in study.coverage(fold).items():
        held = {c: float(of["integrated"][:, fold.images.classes == k].mean())
                for k, c in enumerate(truth.CLASSES)}
        out[name] = {"equal_classes": float(np.mean(list(held.values()))), "by_class": held}
    return out


def first_layouts(fold: pilot.Fold) -> Dict[str, float]:
    """The gains that the plan's "Known when this was written" quotes from a draft, on the same
    layouts, found with the package. One is not the same quantity: ``gain_over_a_warm_first`` is at
    the temperature of the plan's item 5 (0.51 on this fold), where the draft's 1.6 was at 0.6.
    These are means: so few coils give no error."""
    coils = study.flat(pilot.layouts(fold.images, study.Setting(),
                                     pilot.dispositions(fold.number, SIDE_LAYOUTS)))
    policies, last = (planning.POINT, planning.UPPER), study.shares()
    beliefs = study.main_beliefs(fold, pilot.warm_temperature([fold]), policies)
    found = study.worths(coils, beliefs, fold.world.chances, study.Setting())

    def gain(name: str, value: str = "expected") -> float:
        of = getattr(found[name], value).reshape(len(coils), -1, len(study.BUDGETS))
        return float((of @ last - of[:, :, 0]).mean())

    first = found["heads"].expected[:, ::len(study.BUDGETS)]
    kept = float((first - found["warm"].expected).mean())
    return {"gain": gain("heads"), "gain_without_band": gain("heads", "without_band"),
            "gain_with_band": gain("heads", "with_band"),
            "gain_over_a_warm_first": gain("heads") + (1.0 - float(last[0])) * kept,
            **{policy: gain(policy) for policy in policies}}


TASKS = {f.__name__: f for f in (runs, plans, given, coverage, first_layouts)}
_FOLDS: List[pilot.Fold] = []


def give(folds: Sequence[pilot.Fold]) -> None:
    """The folds that :func:`do` works on, in this process."""
    _FOLDS[:] = folds


def do(task: Tuple):
    name, number, *arguments = task
    return TASKS[name](_FOLDS[number], *arguments)


def tasks() -> List[Tuple]:
    """Every task, ``(name, fold, its arguments...)``."""
    per_fold = [("runs",), *(("plans", cost) for cost in COSTS), ("coverage",),
                ("given", "declared"), *(("given", "area", how) for how in pilot.AREAS),
                *(("given", "measured", n, d) for n in pilot.MEASURED
                  for d in range(pilot.DRAWS))]
    return [*((name, f, *arguments) for name, *arguments in per_fold for f in range(pilot.FOLDS)),
            ("first_layouts", 0)]


def read(results: Mapping[Tuple, object]) -> Dict:
    """What the script reports, from the result of each of :func:`tasks`."""
    def of_folds(name: str, *arguments) -> List:
        return [results[(name, f, *arguments)] for f in range(pilot.FOLDS)]

    declared, gains = of_folds("given", "declared"), np.array(of_folds("runs"))

    def lost(changed: Sequence[Mapping[str, float]]) -> Dict:
        """What the plans lose to those of the declared setting, on the same coils."""
        return pilot.over_folds([{name: d[name] - c[name] for name in d}
                                 for c, d in zip(changed, declared)])

    def fewer(n: int) -> Dict:
        by_draw = [of_folds("given", "measured", n, d) for d in range(pilot.DRAWS)]
        mean = [{name: float(np.mean([draw[f][name] for draw in by_draw])) for name in declared[f]}
                for f in range(pilot.FOLDS)]
        return {**lost(mean), "last_by_draw": [lost(draw)["last"]["mean"] for draw in by_draw]}

    return {
        "runs": {"layouts": RUN_LAYOUTS, "above_0": int((gains > 0).sum()),
                 "at_0": int((gains == 0).sum()), "below_0": int((gains < 0).sum()),
                 "gain_by_run": gains.tolist()},
        "plans": {f"cost {cost:g}": pilot.over_folds(of_folds("plans", cost)) for cost in COSTS},
        "gain_on_these_coils": pilot.over_folds([d["last"] - d["first"] for d in declared]),
        "lost_when": {**{f"{n} measured defects": fewer(n) for n in pilot.MEASURED},
                      **{f"area {how}": lost(of_folds("given", "area", how))
                         for how in pilot.AREAS}},
        "coverage": pilot.over_folds(of_folds("coverage")),
        "first_layouts": results[("first_layouts", 0)]}


def run(args) -> dict:
    installed = registered.check_environment(runner.LOCKED)
    started, this = time.time(), "experiments/neu/" + os.path.basename(__file__)

    def say(message: str) -> None:
        print(f"{message} ({time.time() - started:.0f} s)", flush=True)

    def digests() -> dict:
        return {"package": runner.PLAN.digests()["code"],
                **{name: registered.sha256_file(registered.path_of(name))
                   for name in (this, runner.SUMMARY_FILE)}}

    before, of_pilot = digests(), runner.read_json(runner.SUMMARY_FILE)
    if before["package"] != of_pilot["code"]["files"]:
        raise Stop("the package is not the one that the pilot ran")
    _, pool, _, frames, _ = runner.h6pilot.load_pool(args.neu_root, args.manifest)
    with runner.neu.one_thread(), warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="'C' was deprecated", category=FutureWarning)
        folds = runner.make_folds(pool, runner.load_stored(of_pilot["heads"]), frames)
    if runner.described_folds(folds) != of_pilot["folds"]:
        raise Stop("the folds or their severity models are not the pilot's")
    say("the folds are the pilot's")
    found = read(registered.do_all(do, tasks(), args.processes, give, folds, say))
    if digests() != before:
        raise Stop("the script, the package or the pilot's summary changed during the run")
    summary = {
        "source_version": runner.h5g.SRC,
        "dataset": "NEU-DET (public): the pool alone, on simulated coils", "exploratory": True,
        "status": "in no protocol: added after the run of H9's pilot; it tests nothing and "
                  "decides nothing",
        "pilot": {"file": runner.SUMMARY_FILE, "sha256": before[runner.SUMMARY_FILE]},
        "code": {"files": {this: before[this]}},
        "layouts": {"first": START, "of_each_fold": SIDE_LAYOUTS}, **found,
        "processes": args.processes, "seconds": round(time.time() - started, 1),
        "environment": runner.neu.environment(), "environment_locked": installed}
    registered.write_summary(summary, registered.path_of(SUMMARY_FILE))
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="H9's pilot looked at again (exploratory).")
    parser.add_argument("--neu-root", default=runner.neu.NEU_ROOT)
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--processes", type=int, default=runner.PROCESSES)
    args = parser.parse_args(argv)
    try:
        summary = run(args)
    except (Stop, runner.h6pilot.Stop, runner.h5g.Stop) as exc:
        sys.exit(f"stopped: {exc}")
    print(json.dumps({name: summary[name] for name in ("lost_when", "coverage", "first_layouts")},
                     indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
