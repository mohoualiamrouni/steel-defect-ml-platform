"""Monitoring on NEU-DET (``docs/protocols/h7-monitoring.md``).

    python experiments/neu/run_monitoring_neu.py            # about an hour
    python experiments/neu/run_monitoring_neu.py --check    # the inputs' checks only

1. The checks before anything runs: the libraries are the lock's; the protocol, the code and
   their tests are committed and pushed, and no tracked file differs from the commit, no file
   under steeldefect_monitoring/ is untracked; the DINOv2 cache is the one H6 read; the served
   model is the one the serving run packaged; no summary of an earlier run exists.
2. The test images' rows of the DINOv2 cache are set to NaN before anything reads it: no test
   image is used, and a use would show as NaN.
3. Drift: the served model (ONNX Runtime) embeds the 1,440 non-test images, uncorrupted and under
   each corruption of the protocol (each condition saved under
   steeldefect_monitoring/outputs/neu/embeddings/ with a record, and reused by a rerun only if
   the record matches); the uncorrupted embeddings must be within 1e-4 of the cache's. Then D1,
   D2, D3 and D4.
4. Novelty: the pilot on the pool picks k; the folds score the A/B slice; H7 and the exploratory
   analyses.

The summary (``results/neu/outputs_monitoring_neu_summary.json``) is written whatever H7 and D1 give.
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

import run_loop_h6_neu as h6run  # noqa: E402
import run_neu_p1p2 as neu  # noqa: E402
import run_perception_neu_groups as h5g  # noqa: E402

PROTOCOL_FILE = "docs/protocols/h7-monitoring.md"
PROTOCOL = os.path.join(HERE, *PROTOCOL_FILE.split("/"))
NOTES_MARK = "\n## Notes after the run\n"
SUMMARY = os.path.join(HERE, "results/neu/outputs_monitoring_neu_summary.json")
OUTPUTS = os.path.join(HERE, "steeldefect_monitoring", "outputs", "neu")
EMBEDDINGS = os.path.join(OUTPUTS, "embeddings")
SERVING_SUMMARY = os.path.join(HERE, "results/neu/outputs_serving_neu_summary.json")
MODEL_DIR = os.path.join(HERE, "steeldefect_serving", "outputs", "neu", "model")
#: The parity tolerance of the uncorrupted embeddings against the cache (PR 57's criterion 3).
EMBEDDING_TOLERANCE = 1e-4
CODE = ("experiments/neu/run_monitoring_neu.py", "steeldefect_monitoring/__init__.py",
        "steeldefect_monitoring/drift.py", "steeldefect_monitoring/streams.py",
        "steeldefect_monitoring/corruptions.py", "steeldefect_monitoring/novelty.py",
        "steeldefect_monitoring/protocol.py", "steeldefect_monitoring/analysis.py",
        "steeldefect_serving/images.py", "steeldefect_serving/runtime.py",
        "steeldefect_perception/head.py", "steeldefect_perception/protocol.py",
        "steeldefect_loop/world.py", "experiments/neu/run_loop_h6_neu.py", "experiments/neu/run_neu_p1p2.py",
        "experiments/neu/run_perception_neu_groups.py", "steeldefect_simulator/manifest.py",
        "requirements-lock.txt")
#: Committed with the protocol, not run by it: tracked and unchanged too.
ARTEFACTS = ("steeldefect_monitoring/check.py", "results/neu/checks/outputs_monitoring_check.json",
             "steeldefect_monitoring/tests/test_run_monitoring.py")
#: The libraries whose versions the run must share with requirements-lock.txt.
LOCKED = ("numpy", "scipy", "scikit-learn", "pandas", "threadpoolctl", "onnxruntime", "pillow")
#: What makes an embeddings file reusable: the corruptions' and the preprocessing's code.
EMBEDDING_CODE = ("steeldefect_monitoring/corruptions.py", "steeldefect_serving/images.py")


class Stop(Exception):
    """A check failed."""


def sha256_file(path: str) -> str:
    return h5g.sha256_file(path)


def protocol_sha256(path=None) -> str:
    """The SHA-256 of the protocol: the text above its notes after the run."""
    with open(path or PROTOCOL, "rb") as fh:
        parts = fh.read().split(NOTES_MARK.encode("utf-8"))
    if len(parts) != 2:
        raise Stop(f"{PROTOCOL_FILE} must hold its heading of notes after the run exactly once")
    return hashlib.sha256(parts[0]).hexdigest()


def locked_versions(lock=None) -> dict:
    with open(lock or os.path.join(HERE, "requirements-lock.txt"), encoding="utf-8") as fh:
        pins = {line.split("==")[0].strip().lower(): line.split("==")[1].strip()
                for line in fh if "==" in line and not line.lstrip().startswith("#")}
    return {name: pins[name] for name in LOCKED}


def check_environment(installed=None) -> dict:
    installed = installed or {name: metadata.version(name) for name in LOCKED}
    wanted = locked_versions()
    wrong = {name: (installed[name], wanted[name]) for name in LOCKED
             if installed[name].split("+", 1)[0] != wanted[name]}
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
    files = [PROTOCOL_FILE, *CODE, *ARTEFACTS]
    untracked = [f for f in files if not _git("ls-files", "--", f).strip()]
    untracked += _git("ls-files", "--others", "--exclude-standard", "--",
                      "steeldefect_monitoring").split()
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


def check_folder(summary=None) -> None:
    if os.path.exists(summary or SUMMARY):
        raise Stop(f"{os.path.relpath(summary or SUMMARY, HERE)} exists: an earlier run left it")


def served_model(model_dir=None, serving_summary=None):
    """The served model, which must be the one the serving run packaged."""
    from steeldefect_serving.runtime import ServedModel, SessionConfig

    with open(serving_summary or SERVING_SUMMARY, encoding="utf-8") as fh:
        packaged = json.load(fh)["package"]["model_id"]
    model = ServedModel.load(model_dir or MODEL_DIR, SessionConfig.from_environment())
    if model.model_id != packaged:
        raise Stop(f"the model folder holds {model.model_id}, the serving run packaged "
                   f"{packaged}")
    return model


def non_test_table(frames):
    """The non-test images in the order of their ids: id, file, digest, subset, unit, class
    number, and each layout's coil."""
    from steeldefect_loop.world import NEU_CLASSES
    from steeldefect_monitoring import protocol as P

    images = frames["images"]
    table = images[images["subset"] != "test"].sort_values("image_id", kind="mergesort")
    table = table[["image_id", "file", "sha256", "subset", "group", "class_name"]].copy()
    table["class_index"] = [NEU_CLASSES.index(c) for c in table["class_name"]]
    layouts = frames["layouts"]
    for alpha in P.LAYOUTS:
        coils = layouts.loc[layouts["layout_alpha"] == alpha, ["image_id", "coil_id"]]
        table = table.merge(coils.rename(columns={"coil_id": f"coil_{alpha:g}"}), on="image_id",
                            how="left")
        if table[f"coil_{alpha:g}"].isna().any():
            raise Stop(f"the layout {alpha:g} does not place every non-test image")
    return table.reset_index(drop=True)


def mask_test_rows(x: np.ndarray, matched) -> np.ndarray:
    """The cache with its test rows set to NaN."""
    out = np.array(x, dtype=np.float32, copy=True)
    out[np.asarray(matched["subset"]) == "test"] = np.nan
    return out


def cache_rows(x: np.ndarray, matched, image_ids) -> np.ndarray:
    """The cache's rows of ``image_ids``; refused if one is not finite (a test row)."""
    where = {str(i): k for k, i in enumerate(matched["image_id"])}
    rows = x[[where[str(i)] for i in image_ids]]
    if not np.isfinite(rows).all():
        raise Stop("a row the analysis reads is not finite (a test image's?)")
    return rows


def conditions() -> list:
    """(key, kind, amplitude index, amplitude): the uncorrupted images, then each corruption."""
    from steeldefect_monitoring import analysis
    from steeldefect_monitoring import protocol as P

    out = [("identity", None, None, None)]
    for kind, amplitudes in P.CORRUPTIONS.items():
        for k, a in enumerate(amplitudes):
            out.append((analysis.condition_key(kind, a), kind, k, a))
    return out


def _record(table, key: str, model_id: str) -> dict:
    from steeldefect_monitoring import protocol as P

    ids = "\n".join(table["image_id"]).encode("utf-8")
    return {"condition": key, "model_id": model_id, "noise_seed": P.NOISE_SEED,
            "image_ids_sha256": hashlib.sha256(ids).hexdigest(),
            "code": {name: sha256_file(os.path.join(HERE, *name.split("/")))
                     for name in EMBEDDING_CODE}}


def _saved(path: str, record: dict):
    """The saved embeddings at ``path`` and their record if the record matches, else None (an
    unreadable record counts as absent)."""
    try:
        with open(path + ".json", encoding="utf-8") as fh:
            saved = json.load(fh)
        if saved.get("record") == record and saved.get("sha256") == sha256_file(path):
            return np.load(path), saved
    except (OSError, ValueError):
        pass
    return None


def embed_conditions(model, table, neu_root: str, folder=None, check_identity=None) -> tuple:
    """The served model's embeddings of the non-test images under each condition, each saved
    as it is done, and reused when its record matches; ``check_identity(array)`` runs on the
    uncorrupted embeddings before any corruption is embedded. Every array must be finite."""
    from steeldefect_monitoring import corruptions

    folder = folder or EMBEDDINGS
    os.makedirs(folder, exist_ok=True)
    datas = []
    for name, digest in zip(table["file"], table["sha256"]):
        with open(os.path.join(neu_root, *str(name).split("/")), "rb") as fh:
            data = fh.read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise Stop(f"{name} is not the file the manifest records")
        datas.append(data)
    out, records = {}, {}
    for key, kind, k, amplitude in conditions():
        path = os.path.join(folder, key.replace(":", "_") + ".npy")
        record = _record(table, key, model.model_id)
        found = _saved(path, record) if os.path.exists(path) else None
        if found is not None:
            array, saved = found
            origin = "reused"
        else:
            started = time.time()
            rows = []
            for start in range(0, len(datas), 32):
                try:
                    batch = [corruptions.prepare(datas[row], kind, k, amplitude, row)
                             for row in range(start, min(start + 32, len(datas)))]
                except ValueError as exc:
                    raise Stop(f"{table['file'].iloc[start]}..: {exc}") from None
                rows.append(model.embed(np.stack(batch)))
            array = np.concatenate(rows).astype(np.float32)
            np.save(path, array)
            saved = {"record": record, "sha256": sha256_file(path),
                     "seconds": round(time.time() - started, 1)}
            with open(path + ".json", "w", encoding="utf-8") as fh:
                json.dump(saved, fh, indent=2)
            origin = "computed"
            print(f"embedded {key} in {saved['seconds']} s", flush=True)
        if array.shape[0] != len(table) or not np.isfinite(array).all():
            raise Stop(f"the embeddings of {key} are not one finite row per image")
        out[key], records[key] = array, {**saved, "origin": origin}
        if key == "identity" and check_identity is not None:
            check_identity(array)
    return out, records


def parity_check(array: np.ndarray, cache: np.ndarray) -> float:
    """The largest absolute difference between the served model's uncorrupted embeddings and
    the cache's; Stop unless below EMBEDDING_TOLERANCE (a NaN does not pass)."""
    parity = float(np.abs(np.asarray(array, np.float64) - cache).max())
    if not parity < EMBEDDING_TOLERANCE:
        raise Stop(f"the served model's embeddings are {parity:.2e} from the cache's")
    return parity


def _json_bytes(value) -> bytes:
    return (json.dumps(value, indent=2, allow_nan=False) + "\n").encode("utf-8")


def write_summary(summary: dict, path=None) -> None:
    data = _json_bytes(summary)
    with open(path or SUMMARY, "wb") as fh:
        fh.write(data)


def run(args) -> dict:
    from steeldefect_monitoring import analysis, streams
    from steeldefect_monitoring import protocol as P

    installed = check_environment()
    classes, y_all, frames, matched, x, read = h6run.load_inputs(args.neu_root, args.manifest)
    model = served_model()
    table = non_test_table(frames)
    if args.check:
        return {"checked": True, "non_test_images": int(len(table)),
                "units": int(table["group"].nunique()), "model_id": model.model_id,
                "environment_locked": installed, **read}
    git = check_committed_and_pushed()
    check_folder()
    before = digests()
    started = time.time()
    x = mask_test_rows(x, matched)
    cache = cache_rows(x, matched, table["image_id"])
    found = {}

    def check_identity(array):
        found["parity"] = parity_check(array, cache)

    embeddings, records = embed_conditions(model, table, args.neu_root,
                                           check_identity=check_identity)
    parity = found["parity"]
    population = streams.Population(table["group"].to_numpy(), table["class_name"].to_numpy())
    pool_rows = np.flatnonzero(table["subset"].to_numpy() == "pool")
    coils = {alpha: table[f"coil_{alpha:g}"].to_numpy() for alpha in P.LAYOUTS}
    unit_of = table["group"].to_numpy()
    print("D1", flush=True)
    d1 = analysis.d1_level(embeddings, population)
    print("D2", flush=True)
    d2 = analysis.d2_power(embeddings, population)
    print("D3", flush=True)
    d3 = analysis.d3_coil_nulls(embeddings, unit_of, coils, pool_rows)
    d1_coils = analysis.d1_coil_level(d3)
    print("D4", flush=True)
    d4 = analysis.d4_coil_power(embeddings, coils[P.POWER_LAYOUT], pool_rows)
    pool, ab = table[table["subset"] == "pool"], table[table["subset"] == "ab_slice"]
    x_pool, x_ab = cache_rows(x, matched, pool["image_id"]), cache_rows(x, matched,
                                                                        ab["image_id"])
    y_pool, y_ab = pool["class_index"].to_numpy(), ab["class_index"].to_numpy()
    u_pool, u_ab = pool["group"].to_numpy(), ab["group"].to_numpy()
    print("H7", flush=True)
    with neu.one_thread():
        pilot = analysis.pilot(x_pool, y_pool, u_pool)
        folds = analysis.fold_scores(x_pool, y_pool, u_pool, x_ab, pilot["k"])
        h7 = analysis.h7(folds, y_ab, u_ab)
        explore = analysis.budgets(x_pool, y_pool, u_pool, x_ab, y_ab, pilot["k"])
    after = digests()
    summary = {
        "source_version": h5g.SRC, "dataset": "NEU-DET (public)",
        "protocol": {"file": PROTOCOL_FILE, "sha256": before["protocol"]},
        "code": {**git, "files": before["code"]}, **read,
        "test_rows": "set to NaN before any read; no test image is used",
        "model_id": model.model_id, "session": model.config.as_dict(),
        "embeddings": {"parity_max_abs_against_cache": parity, "conditions": records,
                       "images": int(len(table)), "units": int(population.n_units)},
        "drift": {"d1_level": d1, "d1_coil_level": d1_coils, "d2_power": d2,
                  "d3_coil_nulls": d3, "d4_coil_power": d4},
        "novelty": {"pilot": pilot, "h7": h7, "exploratory_budgets": explore},
        "modules": h6run.loaded_modules(), "environment": neu.environment(),
        "environment_locked": installed}
    print(f"run in {time.time() - started:.0f} s", flush=True)
    if after != before:
        summary["void"] = "the protocol or the code changed during the run: this run is void"
    write_summary(summary)
    if after != before:
        raise Stop(summary["void"])
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Monitoring on NEU-DET: drift and novelty.")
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
    d1, h7 = summary["drift"]["d1_level"], summary["novelty"]["h7"]
    d1c = summary["drift"]["d1_coil_level"]
    print(f"D1: {d1['rate']:.3f} false alarms, band {d1['band']}: "
          f"{'passed' if d1['passed'] else 'FAILED'}; coils permuted: {d1c['rate']:.3f}, band "
          f"{d1c['band']}: {'passed' if d1c['passed'] else 'FAILED'}")
    print(f"H7: {h7['estimate']:+.4f} [{h7['ci_low']:+.4f}; {h7['ci_high']:+.4f}]: "
          f"{h7['reading']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
