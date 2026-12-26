"""The pilot of the loop's experiment, on NEU-DET's pool alone (``docs/protocols/h6-pilot.md``).

    python experiments/neu/run_loop_pilot_neu.py             # about five minutes, on one thread
    python experiments/neu/run_loop_pilot_neu.py --check     # the inputs' checks only

It reads the DINOv2 ViT-S/14 embeddings that H5-G read, from their cache, whose SHA-256 is
fixed below (H5-G's summary records the same); matches their rows to the simulator's manifest
through NEU-DET's folder, as H5-G did; keeps the pool's rows, sorted by image_id as the loop
sorts them, and drops the others before anything is computed. Before the first fit it checks
that the plan and the code are committed, unchanged and pushed, that the libraries are the
lock's, and it takes the digests of the plan, the code and the manifest, taken again before
the summary is written. It writes ``results/neu/outputs_loop_pilot_neu_summary.json`` and, untracked, the
pseudo-tests' predictions and the labeled sets.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from importlib import metadata

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, HERE)

import run_neu_p1p2 as neu  # noqa: E402
import run_perception_neu_groups as h5g  # noqa: E402
from steeldefect_loop import pilot  # noqa: E402

PLAN = os.path.join(HERE, "docs", "protocols", "h6-pilot.md")
PLAN_FILE = "docs/protocols/h6-pilot.md"
RESULTS_MARK = "\n## Results\n"
SUMMARY = os.path.join(HERE, "results/neu/outputs_loop_pilot_neu_summary.json")
PREDICTIONS = os.path.join(HERE, "steeldefect_loop", "outputs", "neu_pilot_predictions.npz")
CACHE = h5g.CACHES["dinov2_vits14"]
#: The SHA-256 of the DINOv2 cache H5-G read (its summary, embeddings.dinov2_vits14).
CACHE_SHA256 = "414dae7b791a491a800373a31c3c09a4dabc14cfcb30c44ff40ef2474b78460c"
CODE = ("steeldefect_loop/pilot.py", "steeldefect_loop/selection.py", "experiments/neu/run_loop_pilot_neu.py",
        "steeldefect_perception/head.py", "steeldefect_perception/protocol.py",
        "steeldefect_perception/groups.py", "steeldefect_simulator/manifest.py",
        "experiments/neu/run_neu_p1p2.py", "experiments/neu/run_perception_neu_groups.py", "requirements-lock.txt")
#: The libraries whose versions the run must share with requirements-lock.txt.
LOCKED = ("numpy", "scipy", "scikit-learn", "pandas", "threadpoolctl")
POOL_SIZE, POOL_PER_CLASS = 1080, 180


class Stop(Exception):
    """A check failed before the pilot computed anything, or its inputs changed during it."""


def plan_sha256(path: str = PLAN) -> str:
    """The SHA-256 of the plan: the text of ``PILOT.md`` above its results."""
    with open(path, "rb") as fh:
        text = fh.read()
    parts = text.split(RESULTS_MARK.encode("utf-8"))
    if len(parts) != 2:
        raise Stop(f"{PLAN_FILE} must hold its results heading exactly once")
    return hashlib.sha256(parts[0]).hexdigest()


def locked_versions(lock: str = os.path.join(HERE, "requirements-lock.txt")) -> dict:
    with open(lock, encoding="utf-8") as fh:
        pins = dict(line.strip().split("==", 1) for line in fh
                    if "==" in line and not line.lstrip().startswith("#"))
    return {name: pins[name] for name in LOCKED}


def check_environment(installed=None) -> dict:
    """The versions of the libraries of :data:`LOCKED`; any that differs from the lock
    stops the run."""
    installed = installed or {name: metadata.version(name) for name in LOCKED}
    wanted = locked_versions()
    wrong = {name: (installed[name], wanted[name]) for name in LOCKED
             if installed[name] != wanted[name]}
    if wrong:
        raise Stop(f"the libraries are not the lock's: {wrong} (installed, locked): run it "
                   f"in an environment built from requirements-lock.txt")
    return installed


def digests(frames, folder) -> dict:
    """The SHA-256 of the plan, of each file of the code, and of the manifest's files as they
    are on disk: its record, and the tables that ``manifest.read`` checked against it."""
    from steeldefect_simulator import manifest

    names = sorted(frames["record"]["files"]) + [manifest.MANIFEST_JSON]
    return {"plan": plan_sha256(),
            "code": {name: h5g.sha256_file(os.path.join(HERE, *name.split("/")))
                     for name in CODE},
            "manifest": {name: h5g.sha256_file(os.path.join(folder, name)) for name in names}}


def _git(*args) -> str:
    return subprocess.run(["git", *args], cwd=HERE, capture_output=True, text=True,
                          check=True).stdout


def _ask(*args) -> str:
    try:
        return _git(*args)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise Stop(f"git could not tell whether the plan was committed and pushed: {exc}")


def check_committed_and_pushed() -> dict:
    """The plan and the code must be tracked, unchanged, and in a commit a remote branch
    holds: the plan was pushed before the run."""
    files = [PLAN_FILE, *CODE]
    untracked = [f for f in files if not _ask("ls-files", "--", f).strip()]
    changed = _ask("status", "--porcelain", "--", *files).strip()
    if untracked or changed:
        raise Stop(f"commit the plan and the code before the run: untracked {untracked}, "
                   f"changed {changed.splitlines()[:5]}")
    commit = _ask("rev-parse", "HEAD").strip()
    remotes = _ask("branch", "-r", "--contains", "HEAD").split()
    branch = _ask("rev-parse", "--abbrev-ref", "HEAD").strip()
    plan_blob = _ask("rev-parse", f"HEAD:{PLAN_FILE}").strip()
    if not remotes:
        raise Stop("push the commit before the run: no remote branch holds it")
    return {"commit": commit, "branch": branch, "remote_branches": remotes,
            "plan_blob": plan_blob}


def keep_pool(matched, X: np.ndarray, y: np.ndarray, n_classes: int):
    """The pool's rows of the embeddings, their classes, groups and ids, sorted by image_id
    as the loop sorts its pool; no other row."""
    pool = np.flatnonzero(matched["subset"] == "pool")
    if len(pool) != POOL_SIZE or np.bincount(y[pool], minlength=n_classes).tolist() != \
            [POOL_PER_CLASS] * n_classes:
        raise Stop(f"the pool holds {len(pool)} images, not {POOL_PER_CLASS} of each class")
    pool = pool[np.argsort(matched["image_id"][pool], kind="stable")]
    return {"X": np.ascontiguousarray(X[pool]), "y": y[pool].copy(),
            "groups": matched["group"][pool].copy(), "image_id": matched["image_id"][pool].copy()}


def check_test_structure(test_units) -> None:
    """The folds keep out of the pseudo-tests every unit larger than the test's largest,
    :data:`pilot.LARGEST_TEST_UNIT`: the manifest's test must have that largest unit."""
    if max(test_units) != pilot.LARGEST_TEST_UNIT:
        raise Stop(f"the test's largest unit holds {max(test_units)} images, not "
                   f"{pilot.LARGEST_TEST_UNIT}: the folds would not be built like the test")


def test_unit_sizes(frames) -> list:
    """The images of each unit of the test, from the manifest's group column: a structure,
    without a label, a pixel or a score."""
    images = frames["images"]
    return sorted(images.loc[images["subset"] == "test"].groupby("group").size().tolist())


def load_pool(neu_root: str, manifest_dir=None):
    """The pool's embeddings and labels, the test's unit sizes, and what was read."""
    classes, paths, y_all = neu.list_data(neu_root)
    files = h5g.relative_names(paths, neu_root)
    images = {"count": len(paths), "sha256": neu.images_fingerprint(neu_root, paths)}
    frames = h5g.read_manifest(manifest_dir)
    if frames["record"]["images"] != images:
        raise Stop("the manifest was built from other images than this folder holds")
    matched = h5g.match_manifest(files, [classes[c] for c in y_all], frames["images"])
    if not os.path.exists(CACHE):
        raise Stop(f"{os.path.relpath(CACHE, HERE)} is absent: run experiments/neu/run_perception_neu.py")
    found = h5g.sha256_file(CACHE)
    if found != CACHE_SHA256:
        raise Stop(f"the DINOv2 cache is not the one H5-G read (SHA-256 {found[:12]})")
    X, origin = neu.cached(CACHE, lambda: None, images)
    pool = keep_pool(matched, X, y_all, len(classes))
    del X, y_all, matched                     # nothing of the A/B subset or the test is kept
    read = {"cache": {"file": os.path.relpath(CACHE, HERE).replace(os.sep, "/"),
                      "array_sha256": found, "origin": origin["origin"]},
            "images": images, "manifest_source_version": frames["record"]["source_version"]}
    return classes, pool, test_unit_sizes(frames), frames, read


def run(args) -> dict:
    installed = check_environment()
    from steeldefect_simulator import manifest

    classes, pool, test_units, frames, read = load_pool(args.neu_root, args.manifest)
    check_test_structure(test_units)
    n_classes = len(classes)
    folder = str(args.manifest or manifest.MANIFEST_DIR)
    before = digests(frames, folder)
    folds = pilot.group_folds(pool["groups"], pool["y"])
    fold_info = pilot.fold_structure(folds, pool["y"], pool["groups"], n_classes)
    print(json.dumps({"folds": fold_info}))
    if args.check:
        return {"checked": True, "folds": fold_info, "environment_locked": installed, **read}
    git = check_committed_and_pushed()
    runs, started = {}, time.time()
    with neu.one_thread():
        for f in range(pilot.N_FOLDS):
            train, test = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
            for seed in pilot.PILOT_SEEDS:
                for strategy in pilot.STRATEGIES:
                    runs[(f, seed, strategy)] = pilot.run_schedule(
                        pool["X"], pool["y"], train, test, strategy, seed, n_classes)
            print(f"fold {f} done after {time.time() - started:.0f} s", flush=True)
        selection_seconds = time.time() - started
        results = pilot.analyse(runs, pool["y"], pool["groups"], folds, n_classes,
                                test_unit_sizes=test_units)
        env = neu.environment()
    seconds = time.time() - started
    after = digests(frames, folder)
    if after != before:
        raise Stop("the plan, the code or the manifest changed during the run: it is void")
    os.makedirs(os.path.dirname(PREDICTIONS), exist_ok=True)
    arrays = {}
    for (f, seed, s), cycles in runs.items():
        key = f"f{f}_s{seed}_{s}"
        arrays[f"{key}_pred"] = np.stack([c["pred"] for c in cycles])
        for c in cycles:
            arrays[f"{key}_labeled_c{c['cycle']}"] = c["labeled"]
    np.savez_compressed(PREDICTIONS, folds=folds, y=pool["y"], image_id=pool["image_id"],
                        groups=pool["groups"], **arrays)
    summary = {
        "source_version": h5g.SRC, "dataset": "NEU-DET (public): the pool alone",
        "classes": classes,
        "plan": {"file": PLAN_FILE, "sha256": before["plan"]},
        "code": {**git, "files": before["code"]},
        "manifest_files": before["manifest"],
        **read,
        "design": {"folds": pilot.N_FOLDS, "fold_seed": pilot.FOLD_SEED,
                   "largest_test_unit": pilot.LARGEST_TEST_UNIT,
                   "seeds": list(pilot.PILOT_SEEDS), "initial_per_class": pilot.INITIAL_PER_CLASS,
                   "batch": pilot.BATCH, "cycles": pilot.CYCLES,
                   "strategies": list(pilot.STRATEGIES),
                   "candidate_budgets": list(pilot.CANDIDATE_BUDGETS),
                   "power_seeds": list(pilot.POWER_SEEDS), "rule_seeds": pilot.RULE_SEEDS,
                   "expectation_floor": pilot.EXPECTATION_FLOOR,
                   "group_bootstrap_B": pilot.GROUP_BOOTSTRAP_B,
                   "pilot_bootstrap_B": pilot.PILOT_BOOTSTRAP_B,
                   "bootstrap_seed": pilot.BOOTSTRAP_SEED},
        "pool": {"images": int(len(pool["y"])), "units": int(len(set(pool["groups"]))),
                 "folds": fold_info},
        "test_structure": {"units": len(test_units), "largest_unit": max(test_units),
                           "effective_units": pilot.effective_units(test_units)},
        **results,
        "predictions": {"file": os.path.relpath(PREDICTIONS, HERE).replace(os.sep, "/"),
                        "tracked": False, "sha256": h5g.sha256_file(PREDICTIONS)},
        "seconds": round(seconds, 1), "selection_seconds": round(selection_seconds, 1),
        "environment": env, "environment_locked": installed,
    }
    with open(SUMMARY, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(summary, fh, indent=2, allow_nan=False)
        fh.write("\n")
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="The pilot of the loop's experiment.")
    parser.add_argument("--neu-root", default=neu.NEU_ROOT)
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--check", action="store_true", help="the inputs' checks only")
    args = parser.parse_args(argv)
    try:
        summary = run(args)
    except (Stop, h5g.Stop, ValueError) as exc:
        sys.exit(f"stopped: {exc}")
    if not args.check:
        for row in summary["per_budget"]:
            line = (f"{row['budget']:3d} labels: delta {row['delta']:+.4f}, power with "
                    f"{pilot.RULE_SEEDS} seeds {row[f'power_{pilot.RULE_SEEDS}_seeds']:.2f}")
            if "pilot_se" in row:
                line += (f", at delta minus the pilot's SE "
                         f"{row[f'power_{pilot.RULE_SEEDS}_seeds_at_delta_minus_pilot_se']:.2f}"
                         f", first in {row['share_first']:.0%} of the replicates")
            print(line)
        print(f"recommendation: {summary['recommendation']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
