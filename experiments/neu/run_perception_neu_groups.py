"""H5-G on the public NEU-DET dataset: H5 repeated on the split that no near-duplicate group
crosses, and the audit of H5's leaks, as pre-registered in
``docs/protocols/h5g-perception-by-group.md`` (committed and pushed before this script first
fitted a head on that split).

    python experiments/neu/run_perception_neu_groups.py [--neu-root FOLDER] [--manifest FOLDER] [--check]
    python experiments/neu/run_perception_neu_groups.py --write-pairs

One run does everything, in this order: the frozen files are checked against their digests;
the manifest is matched to the images; H5 is computed again on its own split and must give
its published numbers exactly; only then are heads fitted on the split by group; the summary
``results/neu/outputs_perception_neu_groups_summary.json`` (tracked) is written once, at the end.
``--check`` stops after the recomputation of H5. The embeddings are read from the caches of
``experiments/neu/run_perception_neu.py`` and never computed here. Run it with the versions of
``requirements-lock.txt``; the numerical libraries are put on one thread.

``--write-pairs`` rebuilds ``steeldefect_perception/neu_pairs_below_threshold.csv`` (tracked,
written before any result) from the coil simulator's search caches: the pool-test pairs that
correlate at 0.90 or more without reaching the near-duplicate thresholds.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, HERE)

import run_neu_p1p2 as neu  # noqa: E402
from steeldefect_perception import groups, protocol  # noqa: E402

SRC = "neu-det-v1"
PRIMARY = ("dinov2_vits14", "efficientnet_b0")
SUMMARY = os.path.join(HERE, "results/neu/outputs_perception_neu_groups_summary.json")
H5_SUMMARY = os.path.join(HERE, "results/neu/outputs_perception_neu_summary.json")
CACHES = {"dinov2_vits14": os.path.join(HERE, "steeldefect_perception", "outputs",
                                        "neu_dinov2_vits14.npy"),
          "efficientnet_b0": os.path.join(neu.DC_OUT, "neu_cnn.npy")}
SCORES = os.path.join(HERE, "steeldefect_perception", "outputs", "neu_groups_scores.npz")
PAIRS_BELOW = os.path.join(HERE, "steeldefect_perception", "neu_pairs_below_threshold.csv")
#: The lowest peak correlation of a pair left out by the sensitivity analysis: the lowest
#: threshold of the grid of SIMULATOR.md, Amendment 2.
SENSITIVITY_FLOOR = 0.90
#: SHA-256 of the 20 labeled sets (each set's files in reading order joined by ",", the sets
#: joined by a line feed) and of the pairs below the thresholds, fixed with the protocol.
LABELED_SETS_SHA256 = "9265be74331edd09abcd0be76f91cbf3e44a621646c20796d200a5aa30309c3f"
PAIRS_BELOW_SHA256 = "edd90179bcfb6e1dfb78f4d916088ac3a285c30100ae5613cbe09a3e43756da0"


class Stop(Exception):
    """A check failed before any head was fitted on the split by group."""


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def relative_names(paths, root, path_module=os.path):
    """Each image's path under ``root``, written with "/" whatever the platform: the
    manifest's ``file`` column."""
    return [path_module.relpath(p, root).replace(path_module.sep, "/") for p in paths]


def check_frozen(manifest_dir=None) -> dict:
    """The digests of the frozen files; a file that differs stops the run."""
    found = {}
    for name, expected in groups.FROZEN.items():
        path = H5_SUMMARY if name == "outputs_perception_neu_summary.json" else os.path.join(HERE, *name.split("/"))
        if manifest_dir and name.startswith("steeldefect_simulator/manifest/"):
            path = os.path.join(manifest_dir, name.rsplit("/", 1)[1])
        found[name] = sha256_file(path)
        if found[name] != expected:
            raise Stop(f"{name} is not the file the protocol was written for "
                       f"(SHA-256 {found[name][:12]}, expected {expected[:12]})")
    return found


def match_manifest(files, class_names, images_frame):
    """The manifest's subset, group and image_id of each image, in the order of ``files``
    (the reading order of the embeddings' rows): matched by the ``file`` column, one to
    one, the folder's class being the manifest's."""
    by_file = {f: k for k, f in enumerate(images_frame["file"])}
    if len(by_file) != len(images_frame):
        raise Stop("the manifest lists a file twice")
    missing = [f for f in files if f not in by_file]
    extra = sorted(set(by_file) - set(files))
    if missing or extra or len(set(files)) != len(files):
        raise Stop(f"the images and the manifest do not match one to one: "
                   f"{len(missing)} image(s) not in the manifest (e.g. {missing[:2]}), "
                   f"{len(extra)} manifest file(s) without image (e.g. {extra[:2]})")
    rows = [by_file[f] for f in files]
    manifest_class = images_frame["class_name"].to_numpy()[rows]
    wrong = [f for f, c, m in zip(files, class_names, manifest_class) if c != m]
    if wrong:
        raise Stop(f"{len(wrong)} image(s) sit in another class folder than the manifest "
                   f"says, e.g. {wrong[:2]}")
    return {"subset": images_frame["subset"].to_numpy()[rows].astype(str),
            "group": images_frame["group"].to_numpy()[rows].astype(str),
            "image_id": images_frame["image_id"].to_numpy()[rows].astype(str)}


def pair_positions(pairs_frame, position, columns=("image_id_a", "image_id_b")):
    """The pairs of a manifest file as image positions (rows of the embeddings)."""
    return [(position[a], position[b]) for a, b in zip(pairs_frame[columns[0]],
                                                       pairs_frame[columns[1]])]


def check_split(matched, pairs) -> None:
    """No near-duplicate pair and no group crosses the pool and the test."""
    subset, group = matched["subset"], matched["group"]
    crossing = sum({subset[i], subset[j]} == {"pool", "test"} for i, j in pairs)
    shared = set(group[subset == "pool"]) & set(group[subset == "test"])
    if crossing or shared:
        raise Stop(f"the split leaks: {crossing} near-duplicate pair(s) and {len(shared)} "
                   f"group(s) cross the pool and the test")


def labeled_sets_digest(draws, files) -> str:
    text = "\n".join(",".join(files[i] for i in d) for d in draws)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_embeddings(images) -> tuple:
    """Both embeddings from their caches (never computed here), with their records and the
    SHA-256 of each cache file."""
    def absent(path):
        def stop():
            raise Stop(f"{os.path.relpath(path, HERE)} is absent: run experiments/neu/run_perception_neu.py, "
                       f"which computes and caches both embeddings")
        return stop

    X, origins = {}, {}
    for name, path in CACHES.items():
        if not os.path.exists(path):
            absent(path)()
        X[name], origin = neu.cached(path, absent(path), images)
        origins[name] = {**origin, "array_sha256": sha256_file(path),
                         "shape": list(X[name].shape)}
    return X, origins


def reproduce_h5(X, y, n_classes, published) -> tuple:
    """H5 computed again on its own split and labeled sets: ``(result, report)``. The 40
    macro-F1 values, the estimate and its bounds and the McNemar counts must equal the
    published ones exactly, the calibration numbers within 1e-9."""
    split = protocol.neu_split(y)
    draws = protocol.labeled_draws(split["pool"])
    result = protocol.evaluate(X, y, split, draws, n_classes=n_classes, primary=PRIMARY)
    macro_equal = all(result["per_embedding"][name]["macro_f1"]
                      == published["per_embedding"][name]["macro_f1"] for name in PRIMARY)
    interval_equal = all(result["primary"][k] == published["primary"][k]
                         for k in ("estimate", "ci_low", "ci_high"))
    mcnemar_equal = all(result["mcnemar"][k] == published["mcnemar"][k]
                        for k in ("sets_favouring_a", "sets_favouring_b"))
    gaps = []
    for name in PRIMARY:
        now, then = result["per_embedding"][name], published["per_embedding"][name]
        for key in ("ece", "ece_scaled", "brier", "brier_scaled", "temperature"):
            gaps.append(float(np.max(np.abs(np.asarray(now[key]) - np.asarray(then[key])))))
        for key in ("estimate", "ci_low", "ci_high"):
            gaps.append(abs(now["ece_scaled_interval"][key] - then["ece_scaled_interval"][key]))
    report = {"macro_f1_equal": bool(macro_equal), "interval_equal": bool(interval_equal),
              "mcnemar_equal": bool(mcnemar_equal),
              "calibration_max_abs_difference": float(max(gaps))}
    if not (macro_equal and interval_equal and mcnemar_equal and max(gaps) <= 1e-9):
        raise Stop(f"H5 is not reproduced from these caches in this environment: {report}")
    return (split, draws, result), report


def git_state() -> dict:
    """The commit the run starts from, and whether the tracked files are unchanged."""
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=HERE, capture_output=True,
                                text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                               cwd=HERE, capture_output=True, text=True, check=True).stdout
        return {"commit": commit, "tracked_files_unchanged": not dirty.strip()}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "tracked_files_unchanged": None}


def read_manifest(folder=None):
    from steeldefect_simulator import manifest

    return manifest.read(folder or manifest.MANIFEST_DIR)


def pairs_below_threshold(matched, classes_of, search) -> list:
    """The pool-test pairs with a peak correlation of at least SENSITIVITY_FLOOR as they are
    (any two classes) or turned (one class): rows (test id, pool id, symmetry, peak), sorted.
    ``search`` maps a symmetry to its (n, n, 3) array of the simulator's pixel search."""
    from steeldefect_simulator import linking

    subset, ids = matched["subset"], matched["image_id"]
    rows = []
    for members in linking.FAMILIES.values():
        for symmetry in members:
            peak = np.nan_to_num(search[symmetry][:, :, 0], nan=-1.0)
            for i, j in np.argwhere(peak >= SENSITIVITY_FLOOR):
                if {subset[i], subset[j]} != {"pool", "test"}:
                    continue
                t, p = (i, j) if subset[i] == "test" else (j, i)
                if symmetry != "identity" and classes_of[t] != classes_of[p]:
                    raise Stop("a turned pair of two classes: the search does not make any")
                rows.append((ids[t], ids[p], symmetry, round(float(peak[i, j]), 6)))
    return sorted(rows)


def write_pairs(args) -> None:
    import run_simulator_neu as simulator

    classes, paths, y = neu.list_data(args.neu_root)
    images = {"count": len(paths), "sha256": neu.images_fingerprint(args.neu_root, paths)}
    frames = read_manifest(args.manifest)
    matched = match_manifest(relative_names(paths, args.neu_root), [classes[c] for c in y],
                             frames["images"])
    search, _, _, _ = simulator.pair_search(paths, y, images)
    rows = pairs_below_threshold(matched, y, search)
    with open(PAIRS_BELOW, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("image_id_test,image_id_pool,symmetry,peak_correlation\n")
        for row in rows:
            fh.write(",".join(str(v) for v in row) + "\n")
    print(f"{len(rows)} pairs -> steeldefect_perception/neu_pairs_below_threshold.csv "
          f"(SHA-256 {sha256_file(PAIRS_BELOW)})")


def read_pairs_below(position) -> list:
    """The committed pairs below the thresholds as (test position, pool position)."""
    if sha256_file(PAIRS_BELOW) != PAIRS_BELOW_SHA256:
        raise Stop("neu_pairs_below_threshold.csv is not the file fixed with the protocol")
    out = []
    with open(PAIRS_BELOW, encoding="utf-8") as fh:
        next(fh)
        for line in fh:
            t, p, _, _ = line.rstrip("\n").split(",")
            out.append((position[t], position[p]))
    return out


def run(args) -> dict:
    frozen = check_frozen(args.manifest)
    classes, paths, y = neu.list_data(args.neu_root)
    n_classes = len(classes)
    files = relative_names(paths, args.neu_root)
    images = {"count": len(paths), "sha256": neu.images_fingerprint(args.neu_root, paths)}
    frames = read_manifest(args.manifest)
    record = frames["record"]
    if record["images"] != images:
        raise Stop("the manifest was built from other images than this folder holds")
    matched = match_manifest(files, [classes[c] for c in y], frames["images"])
    position = {image_id: k for k, image_id in enumerate(matched["image_id"])}
    pairs = pair_positions(frames["pairs"], position)
    check_split(matched, pairs)
    pool = np.flatnonzero(matched["subset"] == "pool")
    test = np.flatnonzero(matched["subset"] == "test")
    draws = protocol.labeled_draws(pool)
    sets_digest = labeled_sets_digest(draws, files)
    if sets_digest != LABELED_SETS_SHA256:
        raise Stop("the labeled sets are not the ones fixed with the protocol")
    below = read_pairs_below(position)
    with open(H5_SUMMARY, encoding="utf-8") as fh:
        published = json.load(fh)
    if published["images"] != images:
        raise Stop("H5's summary was computed from other images")

    with neu.one_thread():
        X, origins = load_embeddings(images)
        (h5_split, h5_draws, h5), reproduced = reproduce_h5(X, y, n_classes, published)
        print("H5 is reproduced from the caches: "
              f"{json.dumps(reproduced)}")
        if args.check:
            return {"checked": True, "h5_reproduced": reproduced}
        state = git_state()
        scores = groups.fit_and_score(X, y, draws, test, n_classes)
        analysis = groups.analyse(scores, y[test], matched["group"][test],
                                  matched["image_id"][test], n_classes, PRIMARY)
        sensitivity = groups.without_partners(
            scores[PRIMARY[0]]["predictions"], scores[PRIMARY[1]]["predictions"], y[test],
            test, draws, below, n_classes)
        parts = groups.audit_parts(h5_split["test"], h5_draws, pairs, matched["group"])
        audit = groups.audit(h5["predictions"], y[h5_split["test"]], parts, n_classes, classes,
                             PRIMARY)
        env = neu.environment()

    os.makedirs(os.path.dirname(SCORES), exist_ok=True)
    np.savez_compressed(
        SCORES, test=test, h5_test=h5_split["test"],
        **{f"{name}_predictions": scores[name]["predictions"] for name in PRIMARY},
        **{f"{name}_scaled_probs": scores[name]["scaled_probs"] for name in PRIMARY},
        **{f"h5_{name}_predictions": h5["predictions"][name] for name in PRIMARY})

    test_groups = matched["group"][test]
    members = groups.group_members(test_groups)
    group_class = [int(y[test][m[0]]) for m in members]
    in_sets = [matched["group"][d] for d in draws]
    summary = {
        "source_version": SRC, "dataset": "NEU-DET (public)", "classes": classes,
        "protocol": {"file": "docs/protocols/h5g-perception-by-group.md",
                     "sha256": sha256_file(os.path.join(HERE, "docs", "protocols",
                                                        "h5g-perception-by-group.md"))},
        "hypothesis": "H5-G: on a split that no near-duplicate group crosses, frozen DINOv2 "
                      "ViT-S/14 beats frozen ImageNet EfficientNet-B0, same head, 50 labels",
        "code": {**state, "files": {
            name: sha256_file(os.path.join(HERE, *name.split("/")))
            for name in ("steeldefect_perception/groups.py", "steeldefect_perception/protocol.py",
                         "experiments/neu/run_perception_neu_groups.py", "requirements-lock.txt")}},
        "frozen": frozen,
        "manifest": {"source_version": record["source_version"],
                     "tau": record["near_duplicates"]["tau"], "images": record["images"]},
        "h5": {"summary": "results/neu/outputs_perception_neu_summary.json", "reproduced": reproduced},
        "split": {"pool": int(len(pool)), "test": int(len(test)),
                  "ab_slice_unused": int((matched["subset"] == "ab_slice").sum()),
                  "test_per_class": {c: int((y[test] == k).sum())
                                     for k, c in enumerate(classes)},
                  "test_groups": len(members),
                  "test_groups_of_several_images": int(sum(len(m) > 1 for m in members)),
                  "largest_test_group": int(max(len(m) for m in members)),
                  "test_groups_per_class": {c: int(sum(g == k for g in group_class))
                                            for k, c in enumerate(classes)},
                  "order": "the images as run_neu_p1p2.list_data reads them; the groups "
                           "numbered by their first image"},
        "labeled_sets": {"n": protocol.N_LABELED, "sets": len(draws),
                         "seeds": list(range(len(draws))), "sha256": sets_digest,
                         "image_ids": [matched["image_id"][d].tolist() for d in draws],
                         "groups_per_set": [int(len(set(g.tolist()))) for g in in_sets],
                         "images_sharing_a_group_per_set": [
                             int(sum(np.sum(g == name) for name in set(g.tolist())
                                     if np.sum(g == name) > 1)) for g in in_sets]},
        "head": {"C": protocol.HEAD_C, "temperature_folds": protocol.TEMPERATURE_FOLDS,
                 "temperature_folds_by_group": False},
        **analysis,
        "below_the_thresholds": {
            "floor": SENSITIVITY_FLOOR, "pairs_file": "steeldefect_perception/"
            "neu_pairs_below_threshold.csv", "pairs": len(below), **sensitivity},
        "h5_beside_h5_g": {
            "h5": {"split": "by image", "interval_unit": "image",
                   **{name: published["per_embedding"][name]["macro_f1_mean"]
                      for name in PRIMARY},
                   **{k: published["primary"][k] for k in ("estimate", "ci_low", "ci_high")}},
            "h5_g": {"split": "by near-duplicate group", "interval_unit": "group",
                     **{name: analysis["per_embedding"][name]["macro_f1_mean"]
                        for name in PRIMARY},
                     **{k: analysis["primary"][k] for k in ("estimate", "ci_low", "ci_high")}}},
        "audit_of_h5": {**audit, "h5_estimate": published["primary"]["estimate"]},
        "scores": {"file": "steeldefect_perception/outputs/neu_groups_scores.npz (untracked)",
                   "sha256": sha256_file(SCORES)},
        "embeddings": origins, "images": images, "environment": env,
        "seeds": {"manifest_split": record["split"]["seed"],
                  "labeled_sets": [0, len(draws) - 1], "temperature_folds": [0, len(draws) - 1],
                  "bootstrap": protocol.BOOTSTRAP_SEED},
    }
    neu._write_json(SUMMARY, json.loads(json.dumps(summary, allow_nan=False)))
    primary = analysis["primary"]
    print(f"\n{primary['reading']}: mean macro-F1 difference {primary['estimate']:+.4f} "
          f"(95% interval by group {primary['ci_low']:+.4f} to {primary['ci_high']:+.4f}); "
          f"DINOv2 {analysis['per_embedding'][PRIMARY[0]]['macro_f1_mean']:.4f}, "
          f"EfficientNet-B0 {analysis['per_embedding'][PRIMARY[1]]['macro_f1_mean']:.4f}")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description="H5-G: H5 on the split by near-duplicate group.")
    parser.add_argument("--neu-root", default=neu.NEU_ROOT,
                        help="folder that holds the six NEU-DET class folders")
    parser.add_argument("--manifest", default=None,
                        help="folder of the simulator's manifest (default: the tracked one)")
    parser.add_argument("--check", action="store_true",
                        help="stop after the checks and the recomputation of H5")
    parser.add_argument("--write-pairs", action="store_true",
                        help="rebuild neu_pairs_below_threshold.csv from the search's caches")
    args = parser.parse_args(argv)
    try:
        if args.write_pairs:
            return write_pairs(args)
        return run(args)
    except Stop as stop:
        sys.exit(f"stopped before any head was fitted on the split by group: {stop}")


if __name__ == "__main__":
    main()
