"""The served model packaged from NEU-DET, and its parity (``docs/protocols/serving.md``).

    python experiments/neu/run_serving_neu.py            # about 15 minutes
    python experiments/neu/run_serving_neu.py --check    # the inputs' checks only

1. The checks before anything runs: the libraries are the lock's; the protocol, the code and
   their tests are committed and pushed, and no tracked file differs from the commit; the DINOv2
   cache is the one H6 read; the DINOv2 weights are the pinned ones; nothing of an earlier run
   exists.
2. The head: H6's run "TypiClust, seed 0" run again (``rebuild``) in a store and a registry of its
   own under ``steeldefect_serving/outputs/neu/`` (git ignores it), on the pool and the A/B
   subset; its training images, decisions and champion must be H6's. When H6's registry is
   present, a copy of its database gives H6's champion, whose arrays must equal the rebuilt
   head's; H6's database must not change.
3. The package: ``steeldefect_serving.export.package`` (the backbone exported, the head's graph,
   the reference images, ``model.json``, the licence and notice of the DINOv2 weights).
4. Parity on the 1,080 pool images (criteria 1, 2a, 2b, 3 of the protocol) through
   ``ServedModel``, PyTorch's reference in one thread as the cache was computed.
5. The champion described from H6's saved test predictions; no test image is read.

The summary (``results/neu/outputs_serving_neu_summary.json``) is written whatever the criteria give; the
exit status is 1 if one fails.
"""
from __future__ import annotations

import argparse
import hashlib
import io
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

import run_loop_h6_neu as h6run  # noqa: E402
import run_neu_p1p2 as neu  # noqa: E402
import run_perception_neu_groups as h5g  # noqa: E402
from steeldefect_loop import h6  # noqa: E402

PROTOCOL_FILE = "docs/protocols/serving.md"
PROTOCOL = os.path.join(HERE, *PROTOCOL_FILE.split("/"))
NOTES_MARK = "\n## Notes after the run\n"
SUMMARY = os.path.join(HERE, "results/neu/outputs_serving_neu_summary.json")
OUTPUTS = os.path.join(HERE, "steeldefect_serving", "outputs", "neu")
H6_SUMMARY = os.path.join(HERE, "results/neu/outputs_loop_h6_neu_summary.json")
H6_REGISTRY = os.path.join(h6run.RUNS, "typiclust-s00", "registry")
STRATEGY, SEED = "typiclust", 0
#: The champion H6's summary records for that run, and its budget.
H6_CHAMPION, CHAMPION_LABELS = 2, 17
CHUNK = 32
#: The protocol's criteria.
EMBEDDING_CRITERION = 1e-4
HEAD_CRITERION = 1e-6
MARGIN = 1e-3
CODE = ("experiments/neu/run_serving_neu.py", "steeldefect_serving/__init__.py", "steeldefect_serving/images.py",
        "steeldefect_serving/runtime.py", "steeldefect_serving/export.py",
        "steeldefect_serving/licenses/Apache-2.0.txt", "experiments/neu/run_loop_h6_neu.py",
        "steeldefect_loop/h6.py", "steeldefect_loop/gate_neu.yaml", "steeldefect_loop/loop.py",
        "steeldefect_loop/selection.py", "steeldefect_loop/training.py",
        "steeldefect_loop/scoring.py", "steeldefect_loop/slices.py",
        "steeldefect_loop/champion.py", "steeldefect_loop/oracle.py", "steeldefect_loop/world.py",
        "steeldefect_perception/head.py", "steeldefect_perception/protocol.py",
        "steeldefect_perception/backbones.py", "steeldefect_platform/storage.py",
        "steeldefect_platform/contract.py", "steeldefect_platform/mlflow_registry.py",
        "steeldefect_platform/obt_schema.py", "steeldefect_platform/jobs.py",
        "steeldefect_active_learning/databricks/02_ab_decision.py",
        "steeldefect_active_learning/ab_testing/paired.py",
        "steeldefect_active_learning/ab_testing/promotion.py",
        "steeldefect_active_learning/ab_testing/metrics.py",
        "steeldefect_active_learning/config.py",
        "steeldefect_simulator/manifest.py", "experiments/neu/run_neu_p1p2.py", "experiments/neu/run_perception_neu_groups.py",
        "results/neu/outputs_loop_h6_neu_summary.json", "requirements-lock.txt")
#: Committed with the protocol, not run by it: they must be tracked and unchanged too (and no
#: file under steeldefect_serving/ may be untracked).
ARTEFACTS = ("experiments/neu/run_serving_latency.py", "steeldefect_serving/app.py",
             "steeldefect_serving/batch.py", "steeldefect_serving/smoke.py",
             "steeldefect_serving/__main__.py", "steeldefect_serving/tests/test_run_serving.py")
#: Files of this run's code that this pull request changed since H6 ran: H6's digests of them
#: are not compared (the lock gained lines; the versions the rebuild uses are checked).
CHANGED_SINCE_H6 = ("requirements-lock.txt",)
#: The libraries whose versions the run must share with requirements-lock.txt.
LOCKED = ("numpy", "scipy", "scikit-learn", "pandas", "threadpoolctl", "mlflow", "torch",
          "timm", "pillow", "onnx", "onnxruntime", "onnxscript")


class Stop(Exception):
    """A check failed before or during the run."""


def sha256_file(path: str) -> str:
    return h5g.sha256_file(path)


def protocol_sha256(path=None) -> str:
    """The SHA-256 of the protocol: the text above its notes after the run."""
    with open(path or PROTOCOL, "rb") as fh:
        parts = fh.read().split(NOTES_MARK.encode("utf-8"))
    if len(parts) != 2:
        raise Stop(f"{PROTOCOL_FILE} must hold its heading of notes after the run exactly once")
    return hashlib.sha256(parts[0]).hexdigest()


def _public(version: str) -> str:
    """A version without its local label ("2.15.0+cpu" -> "2.15.0")."""
    return version.split("+", 1)[0]


def locked_versions(lock=None) -> dict:
    with open(lock or os.path.join(HERE, "requirements-lock.txt"), encoding="utf-8") as fh:
        pins = {line.split("==")[0].strip().lower(): line.split("==")[1].strip()
                for line in fh if "==" in line and not line.lstrip().startswith("#")}
    return {name: pins[name] for name in LOCKED}


def check_environment(installed=None) -> dict:
    """The versions of :data:`LOCKED` (torch's "+cpu" label aside); any that differs from the
    lock stops the run, and so does ``STEELDEFECT_WORKSPACE_ROOT`` (the loop's decision job
    would come from another checkout)."""
    if os.environ.get("STEELDEFECT_WORKSPACE_ROOT"):
        raise Stop("STEELDEFECT_WORKSPACE_ROOT is set: the decision job would come from "
                   "another checkout")
    installed = installed or {name: metadata.version(name) for name in LOCKED}
    wanted = locked_versions()
    wrong = {name: (installed[name], wanted[name]) for name in LOCKED
             if _public(installed[name]) != _public(wanted[name])}
    if wrong:
        raise Stop(f"the libraries are not the lock's: {wrong} (installed, locked)")
    return installed


def _git(*args) -> str:
    try:
        return subprocess.run(["git", *args], cwd=HERE, capture_output=True, text=True,
                              check=True).stdout
    except (OSError, subprocess.CalledProcessError) as exc:
        raise Stop(f"git could not tell whether the protocol was committed and pushed: {exc}")


def check_committed_and_pushed() -> dict:
    """The protocol, the code and the artefacts tracked; no tracked file changed; the commit on a
    remote branch."""
    files = [PROTOCOL_FILE, *CODE, *ARTEFACTS]
    untracked = [f for f in files if not _git("ls-files", "--", f).strip()]
    untracked += _git("ls-files", "--others", "--exclude-standard", "--",
                      "steeldefect_serving").split()
    changed = _git("status", "--porcelain", "--untracked-files=no").strip()
    if untracked or changed:
        raise Stop(f"commit the protocol and the code before the run: untracked {untracked}, "
                   f"changed {changed.splitlines()[:5]}")
    if not _git("branch", "-r", "--contains", "HEAD").split():
        raise Stop("push the commit before the run: no remote branch holds it")
    return {"commit": _git("rev-parse", "HEAD").strip(),
            "branch": _git("rev-parse", "--abbrev-ref", "HEAD").strip(),
            "protocol_blob": _git("rev-parse", f"HEAD:{PROTOCOL_FILE}").strip()}


def digests() -> dict:
    return {"protocol": protocol_sha256(),
            "code": {name: sha256_file(os.path.join(HERE, *name.split("/"))) for name in CODE}}


def check_folder(outputs=None, summary=None) -> None:
    for path in (outputs or OUTPUTS, summary or SUMMARY):
        if os.path.exists(path):
            raise Stop(f"{os.path.relpath(path, HERE)} exists: an earlier run left it (move it "
                       f"away)")


def check_against_h6(h6_summary) -> dict:
    """The code the rebuild runs is the code H6 ran: every module H6's process loaded, and every
    file of :data:`CODE` that H6's summary digested (but :data:`CHANGED_SINCE_H6`), has the
    SHA-256 H6 recorded; the gate's configuration too."""
    recorded = {**h6_summary["modules"], **{k: v for k, v in h6_summary["code"]["files"].items()
                                           if k in CODE and k not in CHANGED_SINCE_H6}}
    differ = sorted(name for name, digest in recorded.items()
                    if not os.path.exists(os.path.join(HERE, *name.split("/")))
                    or sha256_file(os.path.join(HERE, *name.split("/"))) != digest)
    gate = sha256_file(h6run.GATE)
    if differ or gate != h6_summary["design"]["gate_config"]["sha256"]:
        raise Stop(f"the code or the gate differs from what H6 ran: {differ[:5]}, gate "
                   f"{gate[:12]}")
    return {"files_compared": len(recorded), "gate_sha256": gate}


def weights_path() -> str:
    """The pinned DINOv2 weights, from the local cache (no download)."""
    from steeldefect_perception.backbones import fetch_dinov2_weights

    try:
        return str(fetch_dinov2_weights(download=False))
    except (FileNotFoundError, ValueError) as exc:
        raise Stop(f"the DINOv2 weights: {exc}") from None


def load_h6_summary(path=None) -> dict:
    with open(path or H6_SUMMARY, "rb") as fh:
        return json.loads(fh.read())


def pool_images(frames, neu_root: str) -> list:
    """The pool's (image_id, bytes) in the order of their ids, each file's SHA-256 checked
    against the manifest."""
    images = frames["images"]
    pool = images[images["subset"] == "pool"].sort_values("image_id", kind="mergesort")
    out = []
    for image_id, name, digest in zip(pool["image_id"], pool["file"], pool["sha256"]):
        with open(os.path.join(neu_root, *str(name).split("/")), "rb") as fh:
            data = fh.read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise Stop(f"{name} is not the file the manifest records")
        out.append((str(image_id), data))
    return out


# The head ------------------------------------------------------------------------------------

def rebuild(world, oracle, frames, folder: str) -> tuple:
    """H6's run "TypiClust, seed 0" again, in ``folder``: its summary and the training images of
    each cycle's head."""
    from steeldefect_loop import loop
    from steeldefect_platform.contract import MANIFEST_TABLE
    from steeldefect_platform.storage import SQLiteStore
    from steeldefect_simulator import manifest

    config = loop.LoopConfig(strategy=STRATEGY, seed=SEED, initial_per_class=h6.INITIAL_PER_CLASS,
                             batch=h6.BATCH, cycles=h6.CYCLES, model_name=h6run.MODEL_NAME,
                             gate_config=h6run.GATE)
    store = SQLiteStore(os.path.join(folder, "store"))
    try:
        manifest.write_layout(store, frames, world.alpha)
        with loop.local_registry(os.path.join(folder, "registry")) as experiment_id:
            summary = loop.run(store, world, oracle, config, experiment_id)
        trained = store.query(f"SELECT model_version, image_id FROM {MANIFEST_TABLE}")
    finally:
        store.close()
    cycle_of = {int(r["challenger"]): int(r["cycle"]) for r in summary["cycles"]}
    per_cycle = [[] for _ in range(h6.CYCLES + 1)]
    for version, image_id in zip(trained["model_version"], trained["image_id"]):
        per_cycle[cycle_of[int(version)]].append(str(image_id))
    return summary, [sorted(ids) for ids in per_cycle]


def check_rebuild(summary, acquired, h6_summary) -> dict:
    """The rebuilt run against H6's records of the same run."""
    record = h6_summary["runs"][STRATEGY][str(SEED)]
    want = h6_summary["acquired"][STRATEGY][str(SEED)]
    decisions = [c.get("decision") for c in summary["cycles"]]
    want_decisions = [c.get("decision") for c in record["cycles"]]
    versions = [int(c["challenger"]) for c in summary["cycles"]]
    want_versions = [int(c["challenger"]) for c in record["cycles"]]
    same = {"training_images": acquired == want, "decisions": decisions == want_decisions,
            "versions": versions == want_versions,
            "champion": int(summary["champion"]) == int(record["champion"]) == H6_CHAMPION}
    if not all(same.values()):
        raise Stop(f"the rebuilt run is not H6's: {same}")
    return {**same, "decisions_by_cycle": decisions, "champion_version": H6_CHAMPION}


def champion_head(registry: str):
    """The head at ``@champion`` in ``registry``, its version and MLflow run id."""
    import mlflow

    from steeldefect_loop import loop

    with loop.local_registry(registry):
        found = mlflow.tracking.MlflowClient().get_model_version_by_alias(h6run.MODEL_NAME,
                                                                          "champion")
        head = mlflow.sklearn.load_model(f"models:/{h6run.MODEL_NAME}/{found.version}")
    return head, int(found.version), str(found.run_id)


def head_state(head) -> dict:
    """What a head computes with: the scaler's and the regression's arrays, the temperature."""
    scaler, regression = head.pipeline.steps[0][1], head.pipeline.steps[-1][1]
    return {"mean": scaler.mean_, "scale": scaler.scale_, "coef": regression.coef_,
            "intercept": regression.intercept_, "classes": regression.classes_,
            "temperature": np.asarray(head.temperature), "n_labeled": np.asarray(head.n_labeled),
            "n_classes": np.asarray(head.n_classes), "C": np.asarray(head.C)}


def same_head(a, b) -> bool:
    sa, sb = head_state(a), head_state(b)
    return a.backbone_uri == b.backbone_uri and all(
        np.array_equal(np.asarray(sa[k]), np.asarray(sb[k])) for k in sa)


def compare_with_h6_registry(head, folder: str, registry=None) -> dict:
    """H6's champion from a copy of H6's registry database, against ``head``; H6's database
    unchanged."""
    import mlflow

    from steeldefect_loop import loop

    database = os.path.join(registry or H6_REGISTRY, "mlflow.db")
    if not os.path.exists(database):
        return {"present": False}
    before = sha256_file(database)
    copy = os.path.join(folder, "h6_registry_copy")
    os.makedirs(copy)
    shutil.copy2(database, os.path.join(copy, "mlflow.db"))
    with loop.local_registry(copy):
        theirs = mlflow.sklearn.load_model(f"models:/{h6run.MODEL_NAME}/{H6_CHAMPION}")
    after = sha256_file(database)
    out = {"present": True, "identical": same_head(head, theirs), "database_sha256": before,
           "database_unchanged": before == after}
    if not (out["identical"] and out["database_unchanged"]):
        raise Stop(f"H6's registry: {out}")
    return out


def check_class_names(oracle, classes, head, vectors, training_ids, class_of) -> dict:
    """NEU_CLASSES are the oracle's and the folder's, and the head, applied to its own training
    images' embeddings, names each with the manifest's class (``class_of``: image id -> class
    name): served names permuted against the training labels would fail. The labels table is
    not read (``steeldefect_platform.contract.LABEL_READERS``)."""
    from steeldefect_loop.world import NEU_CLASSES

    if tuple(oracle.class_names) != NEU_CLASSES or tuple(classes) != NEU_CLASSES:
        raise Stop(f"class names: oracle {oracle.class_names}, folder {classes}, loop "
                   f"{NEU_CLASSES}")
    predicted = head.predict(np.stack([vectors[i] for i in training_ids]))
    wrong = [(i, NEU_CLASSES[int(k)], class_of[i]) for i, k in zip(training_ids, predicted)
             if NEU_CLASSES[int(k)] != class_of[i]]
    if wrong:
        raise Stop(f"the head names {len(wrong)} of its {len(training_ids)} training images "
                   f"otherwise than the manifest: {wrong[:3]}")
    return {"class_names": list(NEU_CLASSES), "training_images_named_as_the_manifest":
            int(len(training_ids))}


# The package ---------------------------------------------------------------------------------

def notice(weights: dict) -> str:
    return (
        "backbone.onnx is a modified form of the DINOv2 ViT-S/14 weights\n"
        f"({weights['repo']} at revision {weights['revision']}, file {weights['file']},\n"
        f"SHA-256 {weights['sha256']}), released under the Apache License 2.0\n"
        "(LICENSE-DINOv2.txt), Copyright (c) Meta Platforms, Inc. and affiliates.\n\n"
        "Changes: the position embedding resampled from 37 x 37 to 16 x 16 patches (bicubic,\n"
        "as DINOv2's interpolate_pos_encoding does), the classifier left out (the class token\n"
        "after the final norm is the output), an L2 normalisation appended, and the whole\n"
        "converted to ONNX (torch's dynamo exporter, opset 18) by steeldefect_serving.\n\n"
        "head.onnx is fitted on labels of NEU-DET; it is not redistributed.\n")


def card(manifest_head: dict, champion: dict) -> str:
    f1 = champion.get("macro_f1")
    ties = champion.get("ties", 0)
    quality = (f"its test macro-F1 in H6's single read is {f1:.4f} (rank {champion['rank']} of "
               f"20 TypiClust runs' last champions"
               + (f", tied with {ties} other run{'s' if ties > 1 else ''}" if ties else "")
               + ")" if f1 is not None else
               "H6's saved test predictions were not available here")
    return (
        "# steeldefect perception model (NEU-DET)\n\n"
        "Inputs: grey steel-surface images like NEU-DET's (200 x 200), BMP, PNG or JPEG, 8-bit.\n"
        "Classes: crazing, inclusion, patches, pitted_surface, rolled-in_scale, scratches.\n\n"
        f"Head: version {manifest_head['version']} of H6's run TypiClust, seed 0 (the champion\n"
        f"the loop's A/B gate left in service), {manifest_head['n_labeled']} labels, temperature\n"
        f"{manifest_head['temperature']:.4g} fitted by 5-fold cross-validation within those\n"
        f"labels; {quality}. Its own calibration was not measured.\n\n"
        "No out-of-distribution detection: an image that is not a steel surface still gets a\n"
        "class. See results/neu/outputs_serving_neu_summary.json and PROTOCOL_SERVING.md in the repository.\n\n"
        "Licences: NOTICE.txt and LICENSE-DINOv2.txt (the backbone); the head is fitted on\n"
        "NEU-DET's labels and stays with this folder.\n")


# Parity --------------------------------------------------------------------------------------

def embeddings(served, backbone, pool) -> dict:
    """For every pool image: ONNX Runtime's embedding on the runtime's preprocessing, PyTorch's
    on the same tensors (one thread, as the cache), and whether the runtime's preprocessing
    equals ``Dinov2Backbone.preprocess``."""
    import torch
    from PIL import Image

    from steeldefect_serving import export, images

    ort_rows, torch_rows, identical = [], [], 0
    threads = torch.get_num_threads()
    with neu.one_thread():
        torch.set_num_threads(1)
        try:
            for start in range(0, len(pool), CHUNK):
                batch = []
                for _, data in pool[start:start + CHUNK]:
                    x = images.load(data)
                    with Image.open(io.BytesIO(data)) as im:
                        identical += bool(np.array_equal(
                            x, backbone.preprocess(im.copy()).numpy()))
                    batch.append(x)
                batch = np.stack(batch)
                torch_rows.append(export.torch_embeddings(backbone.model, batch))
                ort_rows.append(served.embed(batch))
        finally:
            torch.set_num_threads(threads)
    return {"ort": np.concatenate(ort_rows), "torch": np.concatenate(torch_rows),
            "preprocess_identical": identical}


def margins(p: np.ndarray) -> np.ndarray:
    from steeldefect_serving.runtime import top_two_margin

    return top_two_margin(p)


def parity(served, head, e_ort, e_torch, cache_rows, preprocess_identical: int) -> dict:
    """The protocol's criteria from the embeddings."""
    n = len(e_ort)
    cosine = 1 - np.sum(e_ort * e_torch, axis=1) / (np.linalg.norm(e_ort, axis=1)
                                                    * np.linalg.norm(e_torch, axis=1))
    c1 = {"max_abs": float(np.abs(e_ort - e_torch).max()),
          "mean_abs": float(np.abs(e_ort - e_torch).mean()),
          "max_cosine_distance": float(cosine.max()),
          "preprocess_identical": int(preprocess_identical), "images": n}
    c1["passed"] = bool(c1["max_abs"] < EMBEDDING_CRITERION and preprocess_identical == n)
    p_torch = head.predict_proba(e_torch)
    c2a = {"max_abs": float(np.abs(served.probabilities(e_torch) - p_torch).max())}
    c2a["passed"] = bool(c2a["max_abs"] < HEAD_CRITERION)
    p_ort = served.probabilities(e_ort)
    differ = p_ort.argmax(1) != p_torch.argmax(1)
    c2b = {"max_abs": float(np.abs(p_ort - p_torch).max()),
           "classes_agree": int((~differ).sum()), "images": n,
           "disagreement_margins": [float(m) for m in margins(p_torch)[differ]]}
    c2b["passed"] = bool((margins(p_torch)[differ] < MARGIN).all())
    p_cache = head.predict_proba(cache_rows)
    decided = margins(p_cache) >= MARGIN
    c3 = {"max_abs": float(np.abs(e_ort - cache_rows).max()),
          "classes_agree": int((p_ort.argmax(1) == p_cache.argmax(1)).sum()),
          "undecided_rows": int((~decided).sum()), "images": n}
    c3["passed"] = bool(c3["max_abs"] < EMBEDDING_CRITERION and
                        (p_ort.argmax(1) == p_cache.argmax(1))[decided].all())
    provenance = {"torch_now_vs_cache_max_abs": float(np.abs(e_torch - cache_rows).max()),
                  "torch_now_equals_cache": bool(np.array_equal(e_torch, cache_rows))}
    return {"criterion_1": c1, "criterion_2a": c2a, "criterion_2b": c2b, "criterion_3": c3,
            "provenance": provenance,
            "passed": bool(c1["passed"] and c2a["passed"] and c2b["passed"] and c3["passed"])}


# The champion, from H6's saved predictions ---------------------------------------------------

def describe_champion(h6_summary, predictions=None) -> dict:
    """The served head's test macro-F1, its rank among the 20 TypiClust last champions, and the
    challengers the gate kept out, from H6's saved test predictions (no test image is read)."""
    from steeldefect_perception.protocol import macro_f1_rows

    path = predictions or h6run.PREDICTIONS
    if not os.path.exists(path):
        return {"available": False}
    if sha256_file(path) != h6_summary["test_read"]["predictions"]["sha256"]:
        raise Stop("H6's saved test predictions are not the ones its summary records")
    with np.load(path) as saved:
        pred, y, seeds = saved[f"{STRATEGY}_pred"], saved["y"], list(saved["seeds"])
    cycles = h6_summary["results"]["last_champions"][STRATEGY]["cycles"]
    f1 = np.stack([macro_f1_rows(pred[k], y, h6.N_CLASSES) for k in range(len(seeds))])
    last = np.asarray([f1[k, c] for k, c in enumerate(cycles)])
    k = seeds.index(SEED)
    if cycles[k] != h6.BUDGETS.index(CHAMPION_LABELS):
        raise Stop(f"H6's summary puts seed {SEED}'s last champion at cycle {cycles[k]}")
    return {"available": True, "macro_f1": float(last[k]),
            "rank": int(1 + (last > last[k]).sum()), "of": int(len(last)),
            "ties": int((last == last[k]).sum() - 1),
            "last_champions_macro_f1": [float(v) for v in last],
            "challengers_kept_out": {f"v{c + 1}": float(f1[k, c])
                                     for c in range(cycles[k] + 1, h6.CYCLES + 1)},
            "read": "H6's saved predictions; no test image was read"}


# The run -------------------------------------------------------------------------------------

def _json_bytes(value) -> bytes:
    return (json.dumps(value, indent=2, allow_nan=False) + "\n").encode("utf-8")


def write_summary(summary: dict, path=None) -> None:
    data = _json_bytes(summary)
    with open(path or SUMMARY, "wb") as fh:
        fh.write(data)


def run(args) -> dict:
    from steeldefect_loop.oracle import Oracle
    from steeldefect_loop.world import NEU_CLASSES, from_manifest

    installed = check_environment()
    classes, y_all, frames, matched, X, read = h6run.load_inputs(args.neu_root, args.manifest)
    weights = weights_path()
    h6_summary = load_h6_summary()
    pool = pool_images(frames, args.neu_root)
    if args.check:
        return {"checked": True, "pool_images": len(pool), "weights": os.path.basename(weights),
                "environment_locked": installed, **read}
    git = check_committed_and_pushed()
    check_folder()
    same_code = check_against_h6(h6_summary)
    before = digests()
    started = time.time()
    vectors = {str(i): X[k] for k, i in enumerate(matched["image_id"])}
    world = from_manifest(frames, vectors, h6run.dinov2_uri(), h5g.SRC)
    oracle = Oracle.from_manifest(frames)
    folder = os.path.join(OUTPUTS, "rebuild", f"{STRATEGY}-s{SEED:02d}")
    with neu.one_thread():
        summary, acquired = rebuild(world, oracle, frames, folder)
    rebuilt = {**check_rebuild(summary, acquired, h6_summary), "h6_code": same_code}
    head, version, run_id = champion_head(os.path.join(folder, "registry"))
    if version != H6_CHAMPION or head.n_labeled != CHAMPION_LABELS:
        raise Stop(f"the rebuilt champion is v{version} with {head.n_labeled} labels")
    rebuilt["h6_registry"] = compare_with_h6_registry(head, OUTPUTS)
    images = frames["images"]
    class_of = {str(i): str(c) for i, c in zip(images["image_id"], images["class_name"])}
    names = check_class_names(oracle, classes, head, vectors,
                              acquired[h6.BUDGETS.index(CHAMPION_LABELS)], class_of)
    champion = describe_champion(h6_summary)

    from steeldefect_perception.backbones import DINOV2, Dinov2Backbone
    from steeldefect_serving import export
    from steeldefect_serving.runtime import SessionConfig

    backbone = Dinov2Backbone(weights)
    config = SessionConfig.from_environment()
    head_info = {"registered_model": h6run.MODEL_NAME, "version": version, "alias": "champion",
                 "mlflow_run_id": run_id, "cycle": h6.BUDGETS.index(CHAMPION_LABELS),
                 "source": f"steeldefect_loop, H6's run {STRATEGY} seed {SEED}, rebuilt by "
                           f"experiments/neu/run_serving_neu.py"}
    with open(os.path.join(HERE, "steeldefect_serving", "licenses", "Apache-2.0.txt"),
              encoding="utf-8") as fh:
        apache = fh.read()
    weights_info = {k: DINOV2[k] for k in ("repo", "revision", "file", "size", "sha256")}
    model_dir = os.path.join(OUTPUTS, "model")
    packaged_at = time.time()
    served = export.package(
        model_dir, backbone.model, backbone.model_uri, head, NEU_CLASSES,
        backbone_info={"weights": weights_info, "licence": "Apache-2.0",
                       "position_embedding": "resampled from 37 x 37 to 16 x 16 patches "
                                             "(official_position_embedding)"},
        head_info=head_info, source_version=h5g.SRC,
        licence={"LICENSE-DINOv2.txt": apache, "NOTICE.txt": notice(weights_info)},
        card=card({**head_info, "n_labeled": head.n_labeled, "temperature": head.temperature},
                  champion),
        config=config)
    print(f"packaged in {time.time() - packaged_at:.0f} s", flush=True)
    found = embeddings(served, backbone, pool)
    ids = [image_id for image_id, _ in pool]
    cache_rows = np.stack([vectors[i] for i in ids]).astype(np.float32)
    results = parity(served, head, found["ort"], found["torch"], cache_rows,
                     found["preprocess_identical"])
    with open(os.path.join(OUTPUTS, "pool_images.json"), "wb") as fh:
        fh.write(_json_bytes({"image_ids": ids}))
    after = digests()
    out = {
        "source_version": h5g.SRC, "dataset": "NEU-DET (public)",
        "protocol": {"file": PROTOCOL_FILE, "sha256": before["protocol"]},
        "code": {**git, "files": before["code"]}, **read,
        "rebuild": rebuilt, "class_names": names,
        "head": {"version": version, "mlflow_run_id": run_id, "n_labeled": int(head.n_labeled),
                 "temperature": float(head.temperature),
                 "classes_seen": served.classes_seen},
        "package": {"model_id": served.model_id, "files": served.manifest["files"],
                    "references": served.reference_check,
                    "session": config.as_dict(), "folder": "steeldefect_serving/outputs/neu/model",
                    "tracked": False},
        "parity": results, "champion": champion,
        "modules": h6run.loaded_modules(), "environment": neu.environment(),
        "environment_locked": installed}
    print(f"run in {time.time() - started:.0f} s", flush=True)
    if after != before:
        out["void"] = "the protocol or the code changed during the run: this run is void"
    write_summary(out)
    if after != before:
        raise Stop(out["void"])
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="The served model from NEU-DET: package and "
                                                 "parity.")
    parser.add_argument("--neu-root", default=neu.NEU_ROOT)
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--check", action="store_true", help="the inputs' checks only")
    args = parser.parse_args(argv)
    try:
        summary = run(args)
    except (Stop, h6run.Stop, h5g.Stop) as exc:
        sys.exit(f"stopped: {exc}")
    if args.check:
        print(json.dumps(summary, indent=2))
        return 0
    p = summary["parity"]
    for name in ("criterion_1", "criterion_2a", "criterion_2b", "criterion_3"):
        print(f"{name}: max abs {p[name]['max_abs']:.3e}, "
              f"{'passed' if p[name]['passed'] else 'FAILED'}")
    print(f"model {summary['package']['model_id']}: parity "
          f"{'passed' if p['passed'] else 'FAILED'}")
    return 0 if p["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
