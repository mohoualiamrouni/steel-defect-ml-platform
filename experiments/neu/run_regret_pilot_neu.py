"""The pilot of H9, on NEU-DET's pool alone (``docs/protocols/h9-pilot.md``).

    python experiments/neu/run_regret_pilot_neu.py             # about three hours and a half
    python experiments/neu/run_regret_pilot_neu.py --check     # the checks only: writes nothing

1. The checks: the libraries are the lock's; the embeddings are those that H6's pilot read, of
   which the pool's rows alone are kept (``run_loop_pilot_neu.load_pool``); the manifest and H6's
   summary say what the plan copies from them. Unless ``--check``: the plan and the code are
   committed and pushed, and no summary of an earlier run exists.
2. The heads of H6's pilot fitted again, on one thread, on the labeled sets that it stored: the
   classes they give to each pseudo-test must be the stored ones, image by image.
3. The tasks (``steeldefect_decision.pilot.tasks``), over :data:`PROCESSES` processes of one
   thread each. Each has its own random streams: the order in which they end changes nothing.
4. The plan, the code and the inputs have the digests that they had before the first task, or the
   run is void. The summary (``results/neu/outputs_regret_pilot_neu_summary.json``) is written
   whatever it says.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import time
import warnings
from collections import Counter

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"          # read when the libraries load, here and in each process

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [HERE, os.path.dirname(os.path.abspath(__file__))]

import registered_run as registered  # noqa: E402
import run_loop_pilot_neu as h6pilot  # noqa: E402
import run_neu_p1p2 as neu  # noqa: E402
import run_perception_neu_groups as h5g  # noqa: E402
from registered_run import Stop  # noqa: E402
from steeldefect_decision import pilot, regret, study, truth  # noqa: E402

# The first layout imports it, in the processes that do the tasks: here too, the summary names it.
importlib.import_module("datamining.data.generate_synthetic_coils")

PLAN = registered.Registration(
    protocol="docs/protocols/h9-pilot.md", mark="\n## Results\n",
    code=("experiments/neu/run_regret_pilot_neu.py", "experiments/neu/registered_run.py",
          "steeldefect_decision/pilot.py", "steeldefect_decision/study.py",
          "steeldefect_decision/truth.py", "steeldefect_decision/severity.py",
          "steeldefect_decision/planning.py", "steeldefect_decision/regret.py",
          "steeldefect_decision/inference.py",
          "datamining/cutting/constraints.py", "datamining/cutting/guillotine_optimizer.py",
          "datamining/features/severity_intervals.py",
          "datamining/data/generate_synthetic_coils.py",
          "defect_clustering/data/generate_synthetic_data.py",
          "defect_clustering/features/segmentation_features.py",
          "flatness_clustering/data/generate_flatness_data.py", "steeldefect_simulator/coils.py",
          "steeldefect_simulator/manifest.py", "steeldefect_simulator/split.py",
          "steeldefect_perception/head.py", "steeldefect_perception/protocol.py",
          "steeldefect_perception/groups.py", "steeldefect_loop/pilot.py",
          "steeldefect_loop/selection.py",
          "experiments/neu/run_loop_pilot_neu.py", "experiments/neu/run_neu_p1p2.py",
          "experiments/neu/run_perception_neu_groups.py", "requirements-lock.txt"))
SUMMARY_FILE = "results/neu/outputs_regret_pilot_neu_summary.json"
H6_PILOT_FILE = "results/neu/outputs_loop_pilot_neu_summary.json"
H6_FILE = "results/neu/outputs_loop_h6_neu_summary.json"
#: The libraries whose versions the run must share with requirements-lock.txt.
LOCKED = ("numpy", "scipy", "scikit-learn", "pandas", "xgboost", "threadpoolctl")
STRATEGY, SEEDS = "typiclust", h6pilot.pilot.PILOT_SEEDS
PROCESSES = 3


def read_json(name: str) -> dict:
    with open(registered.path_of(name), encoding="utf-8") as fh:
        return json.load(fh)


def last_labels(h6: dict) -> tuple:
    """The labels of the last champion of each of H6's runs, in the order of the seeds: those of
    the last cycle whose challenger was promoted, or of the first head."""
    runs = sorted(h6["runs"][STRATEGY].values(), key=lambda run: run["seed"])
    return tuple([c["labels"] for c in run["cycles"] if c["cycle"] == 0 or c["promoted"]][-1]
                 for run in runs)


def units_by_size(images: truth.Images) -> tuple:
    """For each class, how many near-duplicate units hold 1 image, 2 images, and so on."""
    unit = regret.units_of(images)
    of_unit, size = regret.class_of_units(unit, images.classes), np.bincount(unit)
    return tuple(dict(sorted(Counter(size[of_unit == k].tolist()).items()))
                 for k in range(len(truth.CLASSES)))


def check_copied(frames, h6: dict) -> None:
    """The plan and the code copy two facts: they must be what the records say."""
    if last_labels(h6) != study.LAST_LABELS:
        raise Stop(f"H6's last champions have {last_labels(h6)} labels, not {study.LAST_LABELS}")
    units = units_by_size(truth.images_of(frames, "test"))
    if units != pilot.TEST_UNITS:
        raise Stop(f"the test's units of each class, by size, are {units}, not {pilot.TEST_UNITS}")


def load_stored(recorded: dict) -> dict:
    """The folds, the labeled sets and the predictions that H6's pilot stored."""
    path = registered.path_of(recorded["file"])
    if not os.path.exists(path):
        raise Stop(f"{recorded['file']} is absent: run experiments/neu/run_loop_pilot_neu.py")
    if registered.sha256_file(path) != recorded["sha256"]:
        raise Stop(f"{recorded['file']} is not the file that H6's pilot wrote")
    with np.load(path, allow_pickle=False) as saved:
        return {name: saved[name] for name in saved.files}


def refitted(pool: dict, stored: dict) -> list:
    """For each fold, the class probabilities (runs, budgets, images, classes) of the heads on
    the stored labeled sets, and their temperatures (runs, budgets)."""
    from steeldefect_perception.head import PerceptionHead

    out, n_classes = [], len(truth.CLASSES)
    for f in range(pilot.FOLDS):
        test = np.flatnonzero(stored["folds"] == f)
        probabilities = np.empty((len(SEEDS), len(study.BUDGETS), len(test), n_classes))
        temperatures = np.empty(probabilities.shape[:2])
        for s, seed in enumerate(SEEDS):
            for c, budget in enumerate(study.BUDGETS):
                labeled = stored[f"f{f}_s{seed}_{STRATEGY}_labeled_c{c}"]
                if len(labeled) != budget or np.isin(labeled, test).any():
                    raise Stop(f"fold {f}, seed {seed}, cycle {c}: {len(labeled)} labels, not "
                               f"{budget} of the pseudo-pool")
                head = PerceptionHead(n_classes, "pilot", seed=seed).fit(pool["X"][labeled],
                                                                         pool["y"][labeled])
                p = head.predict_proba(pool["X"][test])
                if (p.argmax(axis=1) != stored[f"f{f}_s{seed}_{STRATEGY}_pred"][c]).any():
                    raise Stop(f"fold {f}, seed {seed}, {budget} labels: the head fitted again "
                               f"gives other classes than the stored ones")
                probabilities[s, c], temperatures[s, c] = p, head.temperature
        out.append((probabilities, temperatures))
    return out


def make_folds(pool: dict, stored: dict, frames) -> list:
    """The pilot's folds: the images as the simulator's rule sees them, in the order of the
    embeddings' rows, and the heads."""
    images = truth.images_of(frames, "pool")
    same = (np.array_equal(images.image_id.astype(str), pool["image_id"].astype(str))
            and np.array_equal(images.classes, pool["y"])
            and np.array_equal(stored["image_id"].astype(str), pool["image_id"].astype(str)))
    if not same:
        raise Stop("the manifest, the embeddings and the stored folds do not name the same images")
    in_band = truth.in_scrap_band(frames, images, study.ALPHA)
    return [pilot.fold(f, images.take(stored["folds"] == f), *heads,
                       images.take((stored["folds"] != f) & ~in_band))
            for f, heads in enumerate(refitted(pool, stored))]


def described_folds(folds: list) -> list:
    return [{"images": len(f.images), "units": int(regret.units_of(f.images).max() + 1),
             "units_per_class": np.bincount(regret.class_of_units(
                 regret.units_of(f.images), f.images.classes),
                 minlength=len(truth.CLASSES)).tolist(),
             "teaching_images": len(f.taught),
             "severity_model_sha256": f.world.model.sha256} for f in folds]


def design() -> dict:
    names = {study: ("BUDGETS", "LAST_LABELS", "COST", "COSTS", "ALPHA", "ALPHAS", "GRID",
                     "LAYOUTS", "NEAREST_AREAS", "COVERAGE", "SPLITS"),
             pilot: ("SEED", "STREAM", "FOLDS", "RUNS", "TEST_UNITS", "FINE_GRID", "SIDE_LAYOUTS",
                     "GRID_LAYOUTS", "ORDER_LAYOUTS", "DATASETS", "SIDE_DATASETS", "ORDERS",
                     "MEASURED", "DRAWS", "AREA_ERROR", "LARGEST_SPREAD", "LARGEST_NULL_GAIN")}
    return {name.lower(): getattr(of, name) for of, its in names.items() for name in its}


def run(args) -> dict:
    installed = registered.check_environment(LOCKED)
    started = time.time()

    def say(message: str) -> None:
        print(f"{message} ({time.time() - started:.0f} s)", flush=True)

    classes, pool, _, frames, read = h6pilot.load_pool(args.neu_root, args.manifest)
    if tuple(classes) != truth.CLASSES:
        raise Stop(f"the classes are {classes}, not {truth.CLASSES}")
    check_copied(frames, read_json(H6_FILE))
    recorded = read_json(H6_PILOT_FILE)["predictions"]
    commit = None
    if not args.check:
        commit = PLAN.committed_and_pushed()
        if os.path.exists(registered.path_of(SUMMARY_FILE)):
            raise Stop(f"{SUMMARY_FILE} exists: an earlier run left it")

    def digests() -> dict:
        folder = str(args.manifest or os.path.join(HERE, "steeldefect_simulator", "manifest"))
        names = sorted(name for name in os.listdir(folder) if name in frames["record"]["files"])
        return {**PLAN.digests(), "h6_summary": registered.sha256_file(registered.path_of(H6_FILE)),
                "stored": registered.sha256_file(registered.path_of(recorded["file"])),
                "manifest": {n: registered.sha256_file(os.path.join(folder, n)) for n in names}}

    before = digests()
    with neu.one_thread(), warnings.catch_warnings():
        # scikit-learn 1.10 renames C, which the frozen head still passes: 300 fits would say so
        warnings.filterwarnings("ignore", message="'C' was deprecated", category=FutureWarning)
        folds = make_folds(pool, load_stored(recorded), frames)
    say("the heads give the stored classes")
    if args.check:
        return {"checked": True, "folds": described_folds(folds), "environment_locked": installed}
    results = registered.do_all(pilot.do, pilot.tasks(), args.processes, pilot.give, folds, say)
    found = pilot.read(results, folds)
    if digests() != before:
        raise Stop("the plan, the code or an input changed during the run: it is void")
    summary = {
        "source_version": h5g.SRC,
        "dataset": "NEU-DET (public): the pool alone, on simulated coils",
        "classes": classes, "plan": {"file": PLAN.protocol, "sha256": before["protocol"]},
        "code": {**commit, "files": before["code"]}, "manifest_files": before["manifest"], **read,
        "heads": {**recorded, "strategy": STRATEGY, "seeds": list(SEEDS)},
        "h6_summary_sha256": before["h6_summary"], "design": design(),
        "folds": described_folds(folds), **found, "tasks": len(results),
        "processes": args.processes, "seconds": round(time.time() - started, 1),
        "modules": registered.loaded_modules(), "environment": neu.environment(),
        "environment_locked": installed}
    registered.write_summary(summary, registered.path_of(SUMMARY_FILE))
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="The pilot of H9.")
    parser.add_argument("--neu-root", default=neu.NEU_ROOT)
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--processes", type=int, default=PROCESSES)
    parser.add_argument("--check", action="store_true", help="the checks only")
    args = parser.parse_args(argv)
    try:
        summary = run(args)
    except (Stop, h6pilot.Stop, h5g.Stop) as exc:
        sys.exit(f"stopped: {exc}")
    print(json.dumps(summary["folds"] if args.check else summary["rules"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
