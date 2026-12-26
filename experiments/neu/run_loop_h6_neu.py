"""H6, the inspection loop's experiment on NEU-DET (``docs/protocols/h6-inspection-loop.md``).

    python experiments/neu/run_loop_h6_neu.py                  # about 45 minutes, on one thread
    python experiments/neu/run_loop_h6_neu.py --check          # the inputs' checks only
    python experiments/neu/run_loop_h6_neu.py --analyse-only   # after a stop once the test was read

It runs the loop once per strategy and seed (``steeldefect_loop.h6``), each run in a store and
an MLflow registry of its own under ``steeldefect_loop/outputs/h6/`` (git ignores it), on the
DINOv2 ViT-S/14 embeddings that H5-G read; the loop scores the pool and the A/B subset, and no
test image. When every run has finished, its records are checked and saved, the digests and
the checkout are checked again, and only then is the test read, once: each run's registered
heads, one per cycle, predict the 360 test images. The predictions are saved, and the analysis
(``h6.analyse``) reads them back from that file. Before the first run the script checks that
the protocol and the code are committed and pushed, that no tracked file differs from the
commit, and that the libraries are the lock's; it takes the digests of the protocol, the code,
the gate's configuration and the manifest's files, before the first run, before the read and
before the summary is written.

``--analyse-only`` is for a stop after the read began: it reads the test predictions and the
runs' records the stopped run saved, checks them against the digests it wrote, and computes the
registered analysis from them; the test is not read again (``PROTOCOL_H6.md``, *The runs*).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from importlib import metadata

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, HERE)

import run_neu_p1p2 as neu  # noqa: E402
import run_perception_neu_groups as h5g  # noqa: E402
from steeldefect_loop import h6  # noqa: E402

PROTOCOL = os.path.join(HERE, "docs", "protocols", "h6-inspection-loop.md")
PROTOCOL_FILE = "docs/protocols/h6-inspection-loop.md"
NOTES_MARK = "\n## Notes after the run\n"
SUMMARY = os.path.join(HERE, "results/neu/outputs_loop_h6_neu_summary.json")
OUTPUTS = os.path.join(HERE, "steeldefect_loop", "outputs")
RUNS = os.path.join(OUTPUTS, "h6")
#: The runs' records, saved before the test is read (untracked).
RECORDS = os.path.join(OUTPUTS, "h6_runs.json")
#: The test's predictions (untracked) and the digests of both files, written after the read.
PREDICTIONS = os.path.join(OUTPUTS, "h6_test_predictions.npz")
READ_RECORD = os.path.join(OUTPUTS, "h6_read.json")
GATE_FILE = "steeldefect_loop/gate_neu.yaml"
GATE = os.path.join(HERE, *GATE_FILE.split("/"))
CACHE = h5g.CACHES["dinov2_vits14"]
#: The SHA-256 of the DINOv2 cache H5-G read (its summary, embeddings.dinov2_vits14).
CACHE_SHA256 = "414dae7b791a491a800373a31c3c09a4dabc14cfcb30c44ff40ef2474b78460c"
CODE = ("steeldefect_loop/h6.py", "experiments/neu/run_loop_h6_neu.py", GATE_FILE,
        "steeldefect_loop/loop.py", "steeldefect_loop/selection.py",
        "steeldefect_loop/training.py", "steeldefect_loop/scoring.py",
        "steeldefect_loop/slices.py", "steeldefect_loop/champion.py",
        "steeldefect_loop/oracle.py", "steeldefect_loop/world.py", "steeldefect_loop/pilot.py",
        "steeldefect_perception/head.py", "steeldefect_perception/protocol.py",
        "steeldefect_perception/groups.py", "steeldefect_perception/backbones.py",
        "steeldefect_platform/storage.py", "steeldefect_platform/contract.py",
        "steeldefect_platform/obt_schema.py", "steeldefect_platform/jobs.py",
        "steeldefect_platform/mlflow_registry.py",
        "steeldefect_active_learning/databricks/02_ab_decision.py",
        "steeldefect_active_learning/ab_testing/paired.py",
        "steeldefect_active_learning/ab_testing/promotion.py",
        "steeldefect_active_learning/ab_testing/metrics.py",
        "steeldefect_active_learning/config.py",
        "steeldefect_simulator/manifest.py", "experiments/neu/run_neu_p1p2.py", "experiments/neu/run_perception_neu_groups.py",
        "requirements-lock.txt")
#: Committed with the protocol, not run by it: they must be tracked and unchanged too.
ARTEFACTS = ("steeldefect_loop/tests/test_h6.py", "steeldefect_loop/h6_check.py",
             "steeldefect_loop/tests/test_h6_check.py", "results/neu/checks/outputs_loop_h6_check.json")
#: The libraries whose versions the run must share with requirements-lock.txt.
LOCKED = ("numpy", "scipy", "scikit-learn", "pandas", "threadpoolctl", "mlflow")
#: The registered model of the runs' heads, each run in a registry of its own.
MODEL_NAME = "steeldefect_perception"
TEST_UNITS, LARGEST_TEST_UNIT = 208, 13
MIN_FREE_BYTES = 1_000_000_000


class Stop(Exception):
    """A check failed: before the first run, or before the read, or the inputs changed."""


def protocol_sha256(path=None) -> str:
    """The SHA-256 of the protocol: the text of ``PROTOCOL_H6.md`` above its notes after the
    run."""
    with open(path or PROTOCOL, "rb") as fh:
        text = fh.read()
    parts = text.split(NOTES_MARK.encode("utf-8"))
    if len(parts) != 2:
        raise Stop(f"{PROTOCOL_FILE} must hold its heading of notes after the run exactly once")
    return hashlib.sha256(parts[0]).hexdigest()


def locked_versions(lock: str = os.path.join(HERE, "requirements-lock.txt")) -> dict:
    with open(lock, encoding="utf-8") as fh:
        pins = dict(line.strip().split("==", 1) for line in fh
                    if "==" in line and not line.lstrip().startswith("#"))
    return {name: pins[name] for name in LOCKED}


def check_environment(installed=None) -> dict:
    """The versions of the libraries of :data:`LOCKED`; any that differs from the lock stops
    the run, and so does ``STEELDEFECT_WORKSPACE_ROOT``, which would load the decision job
    from another checkout."""
    if os.environ.get("STEELDEFECT_WORKSPACE_ROOT"):
        raise Stop("STEELDEFECT_WORKSPACE_ROOT is set: the decision job would come from "
                   "another checkout")
    installed = installed or {name: metadata.version(name) for name in LOCKED}
    wanted = locked_versions()
    wrong = {name: (installed[name], wanted[name]) for name in LOCKED
             if installed[name] != wanted[name]}
    if wrong:
        raise Stop(f"the libraries are not the lock's: {wrong} (installed, locked): run it in "
                   f"an environment built from requirements-lock.txt")
    return installed


def sha256_file(path: str) -> str:
    return h5g.sha256_file(path)


def digests(frames, folder) -> dict:
    """The SHA-256 of the protocol, of each file of the code (the gate's configuration among
    them), and of the manifest's files as they are on disk."""
    from steeldefect_simulator import manifest

    names = sorted(frames["record"]["files"]) + [manifest.MANIFEST_JSON]
    return {"protocol": protocol_sha256(),
            "code": {name: sha256_file(os.path.join(HERE, *name.split("/"))) for name in CODE},
            "manifest": {name: sha256_file(os.path.join(folder, name)) for name in names}}


def loaded_modules() -> dict:
    """The SHA-256 of every module of the repository that this process imported: the modules
    whose file is an absolute path under the checkout (a module named by a relative path, as
    some libraries name theirs, is left out). It never raises: it runs after the test's read."""
    out = {}
    for module in list(sys.modules.values()):
        path = getattr(module, "__file__", None)
        if not (isinstance(path, str) and os.path.isabs(path) and path.endswith(".py")):
            continue
        if not os.path.normcase(path).startswith(os.path.normcase(HERE + os.sep)):
            continue
        try:
            out[os.path.relpath(path, HERE).replace(os.sep, "/")] = sha256_file(path)
        except OSError:
            continue
    return dict(sorted(out.items()))


def _git(*args) -> str:
    return subprocess.run(["git", *args], cwd=HERE, capture_output=True, text=True,
                          check=True).stdout


def _ask(*args) -> str:
    try:
        return _git(*args)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise Stop(f"git could not tell whether the protocol was committed and pushed: {exc}")


def check_committed_and_pushed() -> dict:
    """The protocol, the code and the artefacts committed with them must be tracked; no
    tracked file of the checkout may differ from the commit; a remote branch must hold the
    commit: the protocol was pushed before the run."""
    files = [PROTOCOL_FILE, *CODE, *ARTEFACTS]
    untracked = [f for f in files if not _ask("ls-files", "--", f).strip()]
    changed = _ask("status", "--porcelain", "--untracked-files=no").strip()
    if untracked or changed:
        raise Stop(f"commit the protocol and the code before the run: untracked {untracked}, "
                   f"changed {changed.splitlines()[:5]}")
    commit = _ask("rev-parse", "HEAD").strip()
    remotes = _ask("branch", "-r", "--contains", "HEAD").split()
    branch = _ask("rev-parse", "--abbrev-ref", "HEAD").strip()
    if not remotes:
        raise Stop("push the commit before the run: no remote branch holds it")
    return {"commit": commit, "branch": branch, "remote_branches": remotes,
            "protocol_blob": _ask("rev-parse", f"HEAD:{PROTOCOL_FILE}").strip()}


def dinov2_uri() -> str:
    """The backbone's ``model_uri`` (``backbones.Dinov2Backbone.model_uri``), without loading
    its weights: the embeddings' model in the runs' stores."""
    from steeldefect_perception.backbones import DINOV2, Dinov2Backbone

    return (f"{Dinov2Backbone.name}:{DINOV2['repo']}@{DINOV2['revision'][:12]}"
            f"#sha256={DINOV2['sha256'][:16]}")


def check_folder(runs=None) -> None:
    """Nothing of an earlier run may exist: the runs' folder, their records, the test's
    predictions, the read's record, the summary. Each run needs a store and a registry of its
    own, and the test is read once."""
    for path in (runs or RUNS, RECORDS, PREDICTIONS, READ_RECORD, SUMMARY):
        if os.path.exists(path):
            raise Stop(f"{os.path.relpath(path, HERE)} exists: an earlier run left it (move "
                       f"it away; if it is the test's predictions, the test was read)")


def check_disk(path=None, minimum=None) -> int:
    minimum = MIN_FREE_BYTES if minimum is None else minimum
    free = shutil.disk_usage(path or HERE).free
    if free < minimum:
        raise Stop(f"{free / 1e9:.1f} GB free: the runs need at least {minimum / 1e9:.1f} GB")
    return free


def test_images(matched):
    """The test's images in the order ``run_neu_p1p2.list_data`` reads them (class folders,
    then file names, sorted as strings), as H5-G took them: positions, ids, units."""
    where = np.flatnonzero(matched["subset"] == "test")
    groups = matched["group"][where]
    names, sizes = np.unique(groups, return_counts=True)
    if len(names) != TEST_UNITS or sizes.max() != LARGEST_TEST_UNIT:
        raise Stop(f"the test holds {len(names)} units, the largest of {sizes.max()} images, "
                   f"not {TEST_UNITS} and {LARGEST_TEST_UNIT}")
    return where, matched["image_id"][where].astype(str), groups.astype(str)


def check_test_classes(frames, test_ids, y_test) -> None:
    """The folder's classes of the test images must be the manifest's."""
    images = frames["images"].set_index("image_id")
    names = sorted(frames["images"]["class_name"].unique())
    expected = [names.index(images.loc[i, "class_name"]) for i in test_ids]
    if list(map(int, y_test)) != expected:
        raise Stop("the test images' classes differ between the folder and the manifest")


def load_inputs(neu_root: str, manifest_dir=None):
    """The manifest, NEU-DET's rows matched to it, the DINOv2 embeddings of the 1,800
    images (read from the cache H5-G read), and what was read."""
    classes, paths, y_all = neu.list_data(neu_root)
    files = h5g.relative_names(paths, neu_root)
    images = {"count": len(paths), "sha256": neu.images_fingerprint(neu_root, paths)}
    frames = h5g.read_manifest(manifest_dir)
    if frames["record"]["images"] != images:
        raise Stop("the manifest was built from other images than this folder holds")
    matched = h5g.match_manifest(files, [classes[c] for c in y_all], frames["images"])
    if not os.path.exists(CACHE):
        raise Stop(f"{os.path.relpath(CACHE, HERE)} is absent: run experiments/neu/run_perception_neu.py")
    found = sha256_file(CACHE)
    if found != CACHE_SHA256:
        raise Stop(f"the DINOv2 cache is not the one H5-G read (SHA-256 {found[:12]})")
    X, origin = neu.cached(CACHE, lambda: None, images)
    read = {"cache": {"file": os.path.relpath(CACHE, HERE).replace(os.sep, "/"),
                      "array_sha256": found, "origin": origin["origin"]},
            "images": images, "manifest_source_version": frames["record"]["source_version"]}
    return classes, np.asarray(y_all), frames, matched, X, read


def run_loops(world, oracle, frames, folder: str, seeds, model_name: str, gate: str) -> tuple:
    """The loop once per strategy and seed, each run in ``folder/<strategy>-s<seed>`` with a
    store and a registry of its own; per run, its summary and time, and the training images of
    each cycle's head. No test image is scored."""
    from steeldefect_loop import loop
    from steeldefect_platform.contract import MANIFEST_TABLE
    from steeldefect_platform.storage import SQLiteStore
    from steeldefect_simulator import manifest

    runs, acquired = {s: {} for s in h6.STRATEGIES}, {s: {} for s in h6.STRATEGIES}
    for strategy in h6.STRATEGIES:
        for seed in seeds:
            here = os.path.join(folder, f"{strategy}-s{seed:02d}")
            started = time.time()
            config = loop.LoopConfig(strategy=strategy, seed=seed,
                                     initial_per_class=h6.INITIAL_PER_CLASS, batch=h6.BATCH,
                                     cycles=h6.CYCLES, model_name=model_name, gate_config=gate)
            store = SQLiteStore(os.path.join(here, "store"))
            try:
                manifest.write_layout(store, frames, world.alpha)
                with loop.local_registry(os.path.join(here, "registry")) as experiment_id:
                    summary = loop.run(store, world, oracle, config, experiment_id)
                trained = store.query(f"SELECT model_version, image_id FROM {MANIFEST_TABLE}")
            finally:
                store.close()
            cycle_of = {int(r["challenger"]): int(r["cycle"]) for r in summary["cycles"]}
            per_cycle = [[] for _ in range(h6.CYCLES + 1)]
            for version, image_id in zip(trained["model_version"], trained["image_id"]):
                per_cycle[cycle_of[int(version)]].append(str(image_id))
            runs[strategy][seed] = {**summary, "seconds": round(time.time() - started, 1)}
            acquired[strategy][seed] = [sorted(ids) for ids in per_cycle]
            print(f"{strategy} seed {seed}: {len(summary['cycles']) - 1} cycles, champion "
                  f"v{summary['champion']}, {runs[strategy][seed]['seconds']} s", flush=True)
    return runs, acquired


def check_runs(runs, acquired, seeds) -> None:
    """Every run whole before the test is read: its strategy and seed, its cycles 0 to
    ``h6.CYCLES`` with the schedule's labels, one registered head each, and the training images
    of each head."""
    for s in h6.STRATEGIES:
        if sorted(runs[s]) != sorted(seeds) or sorted(acquired[s]) != sorted(seeds):
            raise Stop(f"{s}: the runs are not those of the seeds {list(seeds)}")
        for seed in seeds:
            run = runs[s][seed]
            if run["strategy"] != s or int(run["seed"]) != int(seed):
                raise Stop(f"the run filed as {s} seed {seed} is {run['strategy']} seed "
                           f"{run['seed']}")
            cycles = run["cycles"]
            if [int(r["cycle"]) for r in cycles] != list(range(h6.CYCLES + 1)) or \
                    [int(r["labels"]) for r in cycles] != list(h6.BUDGETS):
                raise Stop(f"{s} seed {seed}: cycles {[r['cycle'] for r in cycles]} with "
                           f"{[r['labels'] for r in cycles]} labels, not the schedule's")
            versions = [int(r["challenger"]) for r in cycles]
            if len(set(versions)) != len(versions) or min(versions) < 1:
                raise Stop(f"{s} seed {seed}: registered versions {versions}")
            if [len(ids) for ids in acquired[s][seed]] != list(h6.BUDGETS):
                raise Stop(f"{s} seed {seed}: training images "
                           f"{[len(ids) for ids in acquired[s][seed]]}, not {list(h6.BUDGETS)}")


def read_test(folder: str, runs, X_test: np.ndarray, seeds, model_name: str) -> tuple:
    """The test's single read: each run's registered heads, one per cycle, loaded from its
    registry, predict the test images. Per strategy: the classes of highest probability and
    the probabilities (seeds x cycles x images), and the versions read."""
    import mlflow

    from steeldefect_loop import loop

    shape = (len(seeds), h6.CYCLES + 1, len(X_test))
    pred = {s: np.full(shape, -1, dtype=np.int8) for s in h6.STRATEGIES}
    probs = {s: np.full(shape + (h6.N_CLASSES,), np.nan) for s in h6.STRATEGIES}
    versions = {s: np.zeros(shape[:2], dtype=np.int64) for s in h6.STRATEGIES}
    for s in h6.STRATEGIES:
        for k, seed in enumerate(seeds):
            registry = os.path.join(folder, f"{s}-s{seed:02d}", "registry")
            if not os.path.exists(os.path.join(registry, "mlflow.db")):
                raise RuntimeError(f"{registry} holds no registry")
            with loop.local_registry(registry):
                for record in runs[s][seed]["cycles"]:
                    c, version = int(record["cycle"]), int(record["challenger"])
                    head = mlflow.sklearn.load_model(f"models:/{model_name}/{version}")
                    if head.n_labeled != h6.BUDGETS[c]:
                        raise RuntimeError(f"{s} seed {seed} v{version} holds {head.n_labeled} "
                                           f"labels, not {h6.BUDGETS[c]}")
                    p = head.predict_proba(X_test)
                    probs[s][k, c], pred[s][k, c] = p, p.argmax(axis=1)
                    versions[s][k, c] = version
    for s in h6.STRATEGIES:
        if (pred[s] < 0).any() or not np.isfinite(probs[s]).all():
            raise RuntimeError(f"{s}: a head of the read is missing")
    return pred, probs, versions


def _json_bytes(value) -> bytes:
    return (json.dumps(value, indent=2, allow_nan=False) + "\n").encode("utf-8")


def save_records(runs, acquired, path=None) -> str:
    """The runs' records, written before the test is read; their SHA-256."""
    record = {s: {str(seed): {"run": runs[s][seed], "acquired": acquired[s][seed]}
                  for seed in runs[s]} for s in h6.STRATEGIES}
    data = _json_bytes(record)
    path = path or RECORDS
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(data)
    return hashlib.sha256(data).hexdigest()


def load_records(path=None) -> tuple:
    with open(path or RECORDS, "rb") as fh:
        record = json.loads(fh.read())
    runs = {s: {int(k): v["run"] for k, v in record[s].items()} for s in h6.STRATEGIES}
    acquired = {s: {int(k): v["acquired"] for k, v in record[s].items()} for s in h6.STRATEGIES}
    return runs, acquired


def load_predictions(path=None) -> dict:
    with np.load(path or PREDICTIONS) as saved:
        return {key: saved[key] for key in saved.files}


def analyse_saved(frames, predictions_file: str, runs, acquired, seeds) -> dict:
    """H6's numbers, computed from the saved test predictions (and the runs' records)."""
    saved = load_predictions(predictions_file)
    if list(saved["seeds"]) != list(seeds):
        raise RuntimeError(f"the saved predictions are of the seeds {list(saved['seeds'])}")
    images = frames["images"]
    pool = images[images["subset"] == "pool"]
    names = sorted(images["class_name"].unique())
    class_of = {str(i): names.index(c) for i, c in zip(pool["image_id"], pool["class_name"])}
    group_of = {str(i): str(g) for i, g in zip(pool["image_id"], pool["group"])}
    return h6.analyse({s: saved[f"{s}_pred"] for s in h6.STRATEGIES},
                      {s: saved[f"{s}_probs"] for s in h6.STRATEGIES},
                      saved["y"], saved["groups"], [str(i) for i in saved["image_id"]], runs,
                      {s: {seed: acquired[s][seed] for seed in seeds} for s in h6.STRATEGIES},
                      class_of, group_of, seeds)


def execute(world, oracle, frames, test_ids, y_test, groups_test, folder: str,
            predictions_file: str, records_file: str, read_record: str, seeds=None,
            model_name=None, gate=None, before_read=None) -> dict:
    """The runs; their records checked and saved; ``before_read()`` (the digests and the
    checkout checked again); the test's single read, saved with the digests of both files;
    the analysis of the saved predictions."""
    seeds = h6.SEEDS if seeds is None else tuple(seeds)
    model_name, gate = model_name or MODEL_NAME, gate or GATE
    started = time.time()
    runs, acquired = run_loops(world, oracle, frames, folder, seeds, model_name, gate)
    loops_seconds = time.time() - started
    check_runs(runs, acquired, seeds)
    records_sha256 = save_records(runs, acquired, records_file)
    if before_read is not None:
        before_read()
    X_test = world.vectors[world.rows_of(test_ids)]
    pred, probs, versions = read_test(folder, runs, X_test, seeds, model_name)
    os.makedirs(os.path.dirname(predictions_file), exist_ok=True)
    np.savez_compressed(predictions_file, image_id=np.asarray(test_ids).astype(str),
                        y=np.asarray(y_test).astype(np.int64),
                        groups=np.asarray(groups_test).astype(str),
                        seeds=np.asarray(seeds, dtype=np.int64),
                        **{f"{s}_pred": pred[s] for s in h6.STRATEGIES},
                        **{f"{s}_probs": probs[s] for s in h6.STRATEGIES},
                        **{f"{s}_versions": versions[s] for s in h6.STRATEGIES})
    read = {"predictions_sha256": sha256_file(predictions_file),
            "records_sha256": records_sha256}
    with open(read_record, "wb") as fh:
        fh.write(_json_bytes(read))
    saved = load_predictions(predictions_file)
    for s in h6.STRATEGIES:
        if not (np.array_equal(saved[f"{s}_pred"], pred[s])
                and np.array_equal(saved[f"{s}_probs"], probs[s])):
            raise RuntimeError("the saved predictions differ from the read's")
    results = analyse_saved(frames, predictions_file, runs, acquired, seeds)
    return {"runs": runs, "acquired": acquired,
            "test_read": {"images": int(len(test_ids)),
                          "units": int(len(set(map(str, groups_test)))),
                          "heads": int(sum(v.size for v in versions.values())),
                          "predictions": {"file": _relative(predictions_file), "tracked": False,
                                          "sha256": read["predictions_sha256"]},
                          "records": {"file": _relative(records_file), "tracked": False,
                                      "sha256": records_sha256}},
            "results": results, "loops_seconds": round(loops_seconds, 1),
            "seconds": round(time.time() - started, 1)}


def _relative(path: str) -> str:
    return os.path.relpath(path, HERE).replace(os.sep, "/")


def _design(before) -> dict:
    return {"strategies": list(h6.STRATEGIES), "seeds": list(h6.SEEDS),
            "initial_per_class": h6.INITIAL_PER_CLASS, "batch": h6.BATCH,
            "cycles": h6.CYCLES, "budgets": list(h6.BUDGETS),
            "primary_budget": h6.PRIMARY_BUDGET, "secondary_budgets": list(h6.SECONDARY_BUDGETS),
            "bootstrap_B": h6.BOOTSTRAP_B, "bootstrap_seed": h6.BOOTSTRAP_SEED,
            "spread_seeds": list(h6.SPREAD_SEEDS), "model_name": MODEL_NAME,
            "backbone_uri": dinov2_uri(),
            "gate_config": {"file": GATE_FILE, "sha256": before["code"][GATE_FILE]}}


def write_summary(summary: dict, path=None) -> None:
    data = _json_bytes(summary)              # serialised whole before the file is opened
    with open(path or SUMMARY, "wb") as fh:
        fh.write(data)


def run(args) -> dict:
    from steeldefect_loop.oracle import Oracle
    from steeldefect_loop.world import from_manifest
    from steeldefect_simulator import manifest

    installed = check_environment()
    free = check_disk()
    classes, y_all, frames, matched, X, read = load_inputs(args.neu_root, args.manifest)
    where, test_ids, groups_test = test_images(matched)
    check_test_classes(frames, test_ids, y_all[where])
    folder = str(args.manifest or manifest.MANIFEST_DIR)
    before = digests(frames, folder)
    vectors = {str(i): X[k] for k, i in enumerate(matched["image_id"])}
    world = from_manifest(frames, vectors, dinov2_uri(), h5g.SRC)
    oracle = Oracle.from_manifest(frames)
    if tuple(oracle.class_names) != tuple(classes):
        raise Stop(f"the manifest's classes {oracle.class_names} are not the folder's {classes}")
    if args.check:
        return {"checked": True, "test_images": int(len(test_ids)),
                "test_units": int(len(set(groups_test))), "free_bytes": free,
                "environment_locked": installed, **read}
    base = {"source_version": h5g.SRC, "dataset": "NEU-DET (public)", "classes": classes,
            "hypothesis": "H6: with the loop's machinery, in the DINOv2 ViT-S/14 space, "
                          "TypiClust's heads give a higher test macro-F1 than uniform draws' "
                          "heads at 17 labels",
            "protocol": {"file": PROTOCOL_FILE, "sha256": before["protocol"]},
            "manifest_files": before["manifest"], **read, "design": _design(before)}
    if args.analyse_only:
        return analyse_only(frames, base, before)
    git = check_committed_and_pushed()
    check_folder()

    def before_read():
        if digests(frames, folder) != before:
            raise Stop("the protocol, the code or the manifest changed during the runs: the "
                       "test was not read")
        check_committed_and_pushed()

    with neu.one_thread():
        out = execute(world, oracle, frames, test_ids, y_all[where], groups_test, RUNS,
                      PREDICTIONS, RECORDS, READ_RECORD, before_read=before_read)
        env = neu.environment()
    after = digests(frames, folder)
    summary = {**base, "code": {**git, "files": before["code"]}, **out,
               "modules": loaded_modules(), "environment": env,
               "environment_locked": installed}
    if after != before:
        summary["void"] = ("the protocol, the code or the manifest changed after the test was "
                           "read: this run is void")
    write_summary(summary)
    if after != before:
        raise Stop(summary["void"])
    return summary


def analyse_only(frames, base, before) -> dict:
    """The registered analysis of the test predictions and runs' records a stopped run saved,
    checked against the digests it wrote; the test is not read again."""
    for path in (PREDICTIONS, RECORDS, READ_RECORD):
        if not os.path.exists(path):
            raise Stop(f"{_relative(path)} is absent: nothing to analyse (if the predictions are "
                       f"absent, the test was not read)")
    if os.path.exists(SUMMARY):
        raise Stop(f"{_relative(SUMMARY)} exists: the run was analysed already")
    with open(READ_RECORD, "rb") as fh:
        read = json.loads(fh.read())
    if sha256_file(PREDICTIONS) != read["predictions_sha256"] or \
            sha256_file(RECORDS) != read["records_sha256"]:
        raise Stop("the saved predictions or records are not the ones the run wrote")
    runs, acquired = load_records()
    seeds = h6.SEEDS
    check_runs(runs, acquired, seeds)
    git = {"commit": _ask("rev-parse", "HEAD").strip(),
           "status": _ask("status", "--porcelain", "--untracked-files=no").strip()}
    with neu.one_thread():
        results = analyse_saved(frames, PREDICTIONS, runs, acquired, seeds)
        env = neu.environment()
    summary = {**base, "code": {**git, "files": before["code"]}, "runs": runs,
               "acquired": acquired, "analysed_only": True,
               "test_read": {"predictions": {"file": _relative(PREDICTIONS), "tracked": False,
                                             "sha256": read["predictions_sha256"]},
                             "records": {"file": _relative(RECORDS), "tracked": False,
                                         "sha256": read["records_sha256"]}},
               "results": results, "modules": loaded_modules(), "environment": env}
    write_summary(summary)
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="H6, the loop's experiment on NEU-DET.")
    parser.add_argument("--neu-root", default=neu.NEU_ROOT)
    parser.add_argument("--manifest", default=None)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="the inputs' checks only")
    mode.add_argument("--analyse-only", action="store_true",
                      help="analyse the saved predictions of a run that stopped after the read")
    args = parser.parse_args(argv)
    try:
        summary = run(args)
    except (Stop, h5g.Stop) as exc:
        sys.exit(f"stopped: {exc}")
    if args.check:
        print(json.dumps(summary, indent=2))
    else:
        primary = summary["results"]["primary"]
        print(f"H6 at {h6.PRIMARY_BUDGET} labels: {primary['estimate']:+.4f} "
              f"[{primary['ci_low']:+.4f}; {primary['ci_high']:+.4f}]: {primary['reading']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
