"""How often the platform's drift check alarms when a class of defect appears, on NEU-DET's pool
alone (``docs/protocols/check-power.md``: a measure, no hypothesis).

    python experiments/neu/run_check_power_neu.py             # about an hour and a half
    python experiments/neu/run_check_power_neu.py --check     # the checks only: writes nothing

The embeddings are those that H6's pilot read, of which the pool's rows alone are kept, and a unit
is a place of steel, with all the pool's images that show it (``docs/neu-photographs.md``). Unless
``--check``, the plan and the code are committed and pushed, and no summary of an earlier run exists.
The cases (``steeldefect_loop.appearance.tasks``) are done by :data:`PROCESSES` processes of one
thread each, from random streams of their own. The plan and the code must have the same digests at
the end, or the run is void. The inputs are read once, at the start, and checked against their
recorded digests. The summary keeps every case, and is written whatever it says.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"          # read when the libraries load, here and in each process

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [HERE, os.path.dirname(os.path.abspath(__file__))]

import registered_run as registered  # noqa: E402
import run_loop_pilot_neu as h6pilot  # noqa: E402
import run_neu_p1p2 as neu  # noqa: E402
import run_perception_neu_groups as h5g  # noqa: E402
from registered_run import Stop  # noqa: E402
from steeldefect_loop import appearance  # noqa: E402

#: NEU-DET's images, with the place that each one shows.
IMAGES = "steeldefect_perception/manifest/neu_det.csv"
PLAN = registered.Registration(
    protocol="docs/protocols/check-power.md", mark="\n## Results\n",
    code=("experiments/neu/run_check_power_neu.py", "experiments/neu/registered_run.py",
          "steeldefect_loop/appearance.py", "steeldefect_loop/selection.py",
          "steeldefect_monitoring/databricks/01_drift_check.py",
          "steeldefect_monitoring/drift.py", "steeldefect_simulator/coils.py",
          "flatness_clustering/data/generate_flatness_data.py",
          "experiments/neu/run_loop_pilot_neu.py", "experiments/neu/run_neu_p1p2.py",
          "experiments/neu/run_perception_neu_groups.py", IMAGES, "requirements-lock.txt"))
SUMMARY_FILE = "results/neu/outputs_check_power_neu_summary.json"
#: The libraries whose versions the run must share with requirements-lock.txt.
LOCKED = ("numpy", "scipy", "scikit-learn", "pandas", "threadpoolctl")
PROCESSES = 3


def places_of(image_ids, images: pd.DataFrame) -> np.ndarray:
    """The place that each image shows. ``images``: the simulator's manifest, which names the
    images."""
    place = pd.read_csv(registered.path_of(IMAGES)).set_index("file")["place"]
    return place.loc[images.set_index("image_id")["file"].loc[image_ids]].to_numpy()


def make_pool(pool: dict, images: pd.DataFrame, classes) -> appearance.Pool:
    """The pool's embeddings, classes and places, as the cases take them."""
    names, places = np.array(classes)[pool["y"]], places_of(pool["image_id"], images)
    return appearance.Pool(pool["X"], pool["y"],
                           tuple(appearance.units_by_class(names, places, classes)))


def described(pool: appearance.Pool, classes) -> dict:
    return {"images": len(pool.classes),
            "units": {c: len(units) for c, units in zip(classes, pool.units)},
            "images_when_new": {c: sum(map(len, units)) for c, units in zip(classes, pool.units)}}


def design() -> dict:
    names = ("SEED", "STREAM", "SIZES", "SHARES", "PLACEMENTS", "RUN", "LABEL_SHARES", "BATCH",
             "HELD", "WAYS", "CASES", "SMALLEST_CONTROL", "LARGEST_CONTROL")
    return {**{name.lower(): getattr(appearance, name) for name in names},
            "check": appearance.JOB.DEFAULTS}


def run(args) -> dict:
    installed = registered.check_environment(LOCKED)
    started = time.time()

    def say(message: str) -> None:
        print(f"{message} ({time.time() - started:.0f} s)", flush=True)

    classes, rows, _, frames, inputs = h6pilot.load_pool(args.neu_root, args.manifest)
    pool = make_pool(rows, frames["images"], classes)
    if args.check:
        return {"checked": True, "pool": described(pool, classes),
                "environment_locked": installed}
    commit = PLAN.committed_and_pushed()
    if os.path.exists(registered.path_of(SUMMARY_FILE)):
        raise Stop(f"{SUMMARY_FILE} exists: an earlier run left it")
    before = PLAN.digests()
    with neu.one_thread():
        found = registered.do_all(appearance.do, appearance.tasks(len(classes)), args.processes,
                                  appearance.give, pool, say)
    results = appearance.read(found, classes)
    if PLAN.digests() != before:
        raise Stop("the plan or the code changed during the run: it is void")
    summary = {
        "source_version": h5g.SRC,
        "dataset": "NEU-DET (public): the pool alone, on simulated coils",
        "classes": classes, "plan": {"file": PLAN.protocol, "sha256": before["protocol"]},
        "code": {**commit, "files": before["code"]}, **inputs,
        "manifest_files": frames["record"]["files"], "design": design(),
        "pool": described(pool, classes), **results, "tasks": len(found),
        "cases": {"/".join(map(str, task)): found[task] for task in appearance.tasks(len(classes))},
        "processes": args.processes, "seconds": round(time.time() - started, 1),
        "modules": registered.loaded_modules(), "environment": neu.environment(),
        "environment_locked": installed}
    registered.write_summary(summary, registered.path_of(SUMMARY_FILE))
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="The drift check when a class appears.")
    parser.add_argument("--neu-root", default=neu.NEU_ROOT)
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--processes", type=int, default=PROCESSES)
    parser.add_argument("--check", action="store_true", help="the checks only")
    args = parser.parse_args(argv)
    try:
        summary = run(args)
    except (Stop, h6pilot.Stop, h5g.Stop) as exc:
        sys.exit(f"stopped: {exc}")
    print(json.dumps(summary["pool"] if args.check else summary["control"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
