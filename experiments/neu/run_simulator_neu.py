"""The coil simulator on the public NEU-DET dataset: the near-duplicate search, the frozen
split, each image's defect area and severity, and the coil layouts for each alpha, as
declared in ``docs/simulator.md`` (committed before the manifest was first
built).

    python experiments/neu/run_simulator_neu.py [--neu-root FOLDER] [--annotations FOLDER]
                                [--recompute-features] [--search-only]

Writes the manifest, ``steeldefect_simulator/manifest/neu_images.csv`` and
``neu_manifest.json`` (tracked: image file names, subsets, areas and severities, no pixel),
and ``results/neu/outputs_simulator_neu_summary.json`` (tracked). The pixel search, about 30 minutes on
the laptop of the README, is cached under ``steeldefect_simulator/outputs`` with the record
of the images and of the search code it ran with.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, HERE)

import run_neu_p1p2 as neu  # noqa: E402
from steeldefect_perception import protocol  # noqa: E402
from steeldefect_simulator import (  # noqa: E402
    annotations, coils, linking, manifest, neardup, split,
)

OUT = os.path.join(HERE, "steeldefect_simulator", "outputs")
SUMMARY = os.path.join(HERE, "results/neu/outputs_simulator_neu_summary.json")


def _cached_search(name, compute, images, recompute):
    """A search result cached with its record; refused when the search's code has changed
    (``neardup.code_digest``: its code, not its docstrings)."""
    digest = neardup.code_digest()
    X, origin = neu.cached(os.path.join(OUT, name), compute, images, recompute,
                           lambda: {"search_code_digest": digest})
    if origin.get("search_code_digest") != digest:
        raise ValueError(f"{name} was computed by another version of neardup.py: "
                         f"pass --recompute-features")
    return X, origin


NULL_SEED = 2026


def pair_search(paths, y, images, recompute=False):
    """Every result of the pixel search, as arrays with one row per image (the caches keep
    them so): for each symmetry, ``(n, n, 3)`` = peak, shift dy, shift dx of the pair
    (i, j), j under the symmetry (NaN where not searched: the identity covers every pair,
    the seven others the pairs of one class); the surrogate null ``(n, n)`` (NaN off the
    same-class pairs i < j); and the calibration of true overlaps ``(n,)``."""
    grey = None

    def load():
        nonlocal grey
        if grey is None:
            grey = neardup.load_grey(paths)
        return grey

    n = len(paths)
    same = neardup.same_class_pairs(y)

    def searched(symmetry):
        def compute():
            pairs = None if symmetry == "identity" else same
            P, peak, shift = neardup.peak_correlations(load(), pairs, symmetry=symmetry)
            out = np.full((n, n, 3), np.nan, dtype=np.float32)
            out[P[:, 0], P[:, 1], 0] = peak
            out[P[:, 0], P[:, 1], 1:] = shift
            return out
        return compute

    def null():
        out = np.full((n, n), np.nan, dtype=np.float32)
        P, peaks = neardup.surrogate_null(load(), y, NULL_SEED)
        out[P[:, 0], P[:, 1]] = peaks
        return out

    results, origins = {}, {}
    for symmetry in neardup.SYMMETRIES:
        results[symmetry], origins[symmetry] = _cached_search(
            f"neu_pairs_{symmetry}.npy", searched(symmetry), images, recompute)
    surrogate, origins["surrogate_null"] = _cached_search(
        "neu_pairs_surrogate_null.npy", null, images, recompute)
    calibration, origins["overlap_calibration"] = _cached_search(
        "neu_overlap_calibration.npy", lambda: neardup.overlap_calibration(paths), images,
        recompute)
    return results, surrogate, calibration, origins


#: What the first, declared rule gave on NEU-DET (SIMULATOR.md, Amendment 1): its search
#: (overlaps of 50 x 200 pixels and more, the 180-degree null) ran once, before the rule failed.
DECLARED_RULE_OUTCOME = {
    "null": "same-class pairs, the second image turned by 180 degrees",
    "null_largest_peak": 0.9954, "threshold": 1.0, "pairs": 23,
    "why_it_failed": "inclusion_1 to inclusion_10 are copies of one another turned by 180 "
                     "degrees: the null held copies",
}


def amendment_1_outcome(results, null_peaks, calibration, y):
    """What the rule of Amendment 1 gave: tau = min(tau_null, tau_power) over every
    symmetry, its links, its largest group and the split it led to."""
    tau, tau_null, tau_power = neardup.threshold(null_peaks, calibration, y)
    edges = set()
    for arr in results.values():
        for i, j in np.argwhere(np.nan_to_num(arr[:, :, 0], nan=-1.0) >= tau):
            edges.add((int(i), int(j)))
    n = len(y)
    groups = neardup.groups(n, sorted(edges))
    members = neardup.group_members(groups)
    _, report = split.group_split(y, groups)
    return {"tau": tau, "tau_null": tau_null, "tau_power": tau_power, "pairs": len(edges),
            "pairs_across_classes": int(sum(y[i] != y[j] for i, j in edges)),
            "largest_group": int(max((len(m) for m in members), default=1)),
            "split_counts": report["counts"],
            "groups_that_fit_nowhere": report["groups_that_fit_nowhere"]}


def build(neu_root=neu.NEU_ROOT, annotations_folder=None, recompute=False,
          search_only=False):
    """Everything the manifest holds, without writing it: ``(frames, info, extras)``
    (``frames`` is None with ``search_only``)."""
    os.makedirs(OUT, exist_ok=True)
    classes, paths, y = neu.list_data(neu_root)
    print(f"NEU-DET: {len(paths)} images, {len(classes)} classes {classes}")
    images = {"count": len(paths), "sha256": neu.images_fingerprint(neu_root, paths)}
    results, surrogate, calibration, origins = pair_search(paths, y, images, recompute)
    n = len(paths)
    iu = np.triu_indices(n, 1)
    same = (y[:, None] == y[None, :])[iu]
    null_peaks = surrogate[iu][same]
    same_class = {s: arr[:, :, 0][iu][same] for s, arr in results.items()}
    tau, tables = linking.thresholds(same_class)
    found, peaks, shifts, symmetries = linking.links(results, tau)
    pairs = np.unique(found, axis=0) if len(found) else found
    print(f"target-decoy thresholds {tau}: {len(pairs)} pairs")
    amendment_1 = amendment_1_outcome(results, null_peaks, calibration, y)
    if search_only:
        return None, {"tau": tau, "pairs": int(len(pairs)), "amendment_1": amendment_1}, {}

    files = [os.path.relpath(p, neu_root).replace(os.sep, "/") for p in paths]
    digests = []
    for p in paths:
        with open(p, "rb") as fh:
            digests.append(hashlib.sha256(fh.read()).hexdigest())
    class_names = [classes[c] for c in y]
    folder = annotations_folder or annotations.annotations_dir()
    boxes = annotations.boxes_for(paths, class_names, folder)
    groups = neardup.groups(n, pairs)
    members = neardup.group_members(groups)
    subset, report = split.group_split(y, groups)
    problems = split.check_split(y, subset, groups)
    if problems:
        raise RuntimeError(f"the split breaks its rules: {problems}")

    frames = manifest.build(files, digests, class_names, boxes, groups.tolist(),
                            subset.tolist())
    frames["pairs"] = manifest.pairs_frame(files, digests, found, peaks, shifts, symmetries)
    rebuilt = manifest.build(files, digests, class_names, boxes, groups.tolist(),
                             subset.tolist())
    same_twice = all(manifest.csv_bytes(frames[k]) == manifest.csv_bytes(rebuilt[k])
                     for k in ("images", "coils", "layouts"))
    problems = manifest.check(frames)
    if problems or not same_twice:
        raise RuntimeError(f"the manifest breaks its rules: {problems}; "
                           f"same bytes twice: {same_twice}")

    ids = manifest.opaque_ids(files, digests)
    class_of = dict(zip(ids, class_names))
    concentration = {}
    for alpha in coils.ALPHAS:
        cl = frames["coils"][frames["coils"]["layout_alpha"] == alpha]
        lay = frames["layouts"][frames["layouts"]["layout_alpha"] == alpha]
        by_coil = lay.groupby("coil_id")["image_id"].apply(list).to_dict()
        concentration[f"{alpha:g}"] = {
            s: {**coils.concentration([{"n_images": len(by_coil[c]), "image_ids": by_coil[c]}
                                       for c in cl.loc[cl["subset"] == s, "coil_id"]],
                                      class_of),
                "coils_in_subset": int((cl["subset"] == s).sum()),
                "images_per_coil_min": int(cl.loc[cl["subset"] == s, "n_images"].min()),
                "images_per_coil_max": int(cl.loc[cl["subset"] == s, "n_images"].max())}
            for s in (split.POOL, split.TEST)}

    sizes = np.bincount([len(m) for m in members]) if members else np.zeros(0, int)
    in_group = np.bincount(groups, minlength=n)[groups] > 1
    units_per_class = {}
    for i, c in enumerate(classes):
        units_per_class[c] = int(len({g for g, k in zip(groups, y) if k == i}))
    power = {}
    for i, c in enumerate(classes):
        v = calibration[y == i]
        power[c] = {"lowest": round(float(v.min()), 4),
                    "quantile_0.01": round(neardup.power_quantile(v), 4),
                    "median": round(float(np.median(v)), 4),
                    "share_at_or_above_tau": round(float((v >= tau["identity"]).mean()), 4)}
    images_frame = frames["images"]
    counts = {s: {c: int(((images_frame["subset"] == s)
                          & (images_frame["class_name"] == c)).sum()) for c in classes}
              for s in split.SUBSETS}
    near = {
        "rule": "peak Pearson correlation of the grey levels over the shifts that leave at "
                f"least {neardup.MIN_OVERLAP_SIDE} x {neardup.MIN_OVERLAP_SIDE} pixels, the "
                "second image as it is or under a symmetry of the square; links by target "
                "and decoy (SIMULATOR.md, Amendment 2)",
        "declared_rule_outcome": DECLARED_RULE_OUTCOME, "amendment_1_outcome": amendment_1,
        "symmetries_searched": list(neardup.SYMMETRIES),
        "families": {k: list(v) for k, v in linking.FAMILIES.items()},
        "decoys": list(linking.DECOYS), "fdr_level": linking.FDR_LEVEL,
        "pairs_searched": {s: int(np.isfinite(results[s][:, :, 0][iu]).sum())
                           for s in results},
        "tau": tau, "fdr_tables": tables, "power": power,
        "surrogate_null": {"seed": NULL_SEED, "pairs": int(len(null_peaks)),
                           "largest_peak": round(float(null_peaks.max()), 6),
                           "quantiles": {q: round(float(np.quantile(null_peaks, float(q))), 4)
                                         for q in ("0.5", "0.99", "0.999")}},
        "pairs": int(len(pairs)),
        "links_per_symmetry": {s: int(sum(x == s for x in symmetries))
                               for members in linking.FAMILIES.values() for s in members},
        "pairs_across_classes": int(sum(y[i] != y[j] for i, j in pairs)),
        "pairs_of_identical_files": int(sum(digests[i] == digests[j] for i, j in pairs)),
        "lowest_peak_kept": round(float(peaks.min()), 6) if len(peaks) else None,
        "groups": len(members), "images_in_groups": int(in_group.sum()),
        "largest_group": int(max((len(m) for m in members), default=1)),
        "group_sizes": {str(k): int(v) for k, v in enumerate(sizes) if k > 1 and v},
        "images_in_groups_per_class": {c: int(in_group[y == i].sum())
                                       for i, c in enumerate(classes)},
        "groups_and_lone_images_per_class": units_per_class,
    }
    ab = images_frame[images_frame["subset"] == split.AB_SLICE]
    info = {
        "source_version": coils.SOURCE_VERSION,
        "flatness_source_version": coils.FLATNESS_SOURCE_VERSION,
        "declared_in": "steeldefect_simulator/SIMULATOR.md", "seed": coils.SEED,
        "parameters": coils.parameters(), "near_duplicates": near,
        "split": {"rule": "near-duplicate groups, largest first (SIMULATOR.md, Amendment 1)",
                  "seed": split.GROUP_SEED, "targets_per_class": split.PER_SUBSET,
                  "counts": counts,
                  "groups_that_fit_nowhere": report["groups_that_fit_nowhere"],
                  "ab_slice_scored_images": int(ab["slice_image"].sum()),
                  "ab_slice_scored_per_class": {c: int(((ab["class_name"] == c)
                                                        & ab["slice_image"]).sum())
                                                for c in classes}},
        "h5_test_overlap": h5_overlap(y, pairs),
        "annotations": {"boxes": int(sum(b.n_boxes for b in boxes)),
                        "boxes_other_class": int(sum(b.n_other_class for b in boxes)),
                        "images_with_other_class_boxes": int(sum(b.n_other_class > 0
                                                                 for b in boxes)),
                        "area_mean_per_class": {c: round(float(np.mean(
                            [b.area for b, k in zip(boxes, y) if k == i])), 4)
                            for i, c in enumerate(classes)}},
        "concentration": concentration, "contract": store_checks(frames),
        "images": images,
    }
    extras = {"classes": classes, "same_manifest_twice": same_twice, "search": origins}
    return frames, info, extras


def main(argv=None):
    parser = argparse.ArgumentParser(description="The coil simulator on NEU-DET.")
    parser.add_argument("--neu-root", default=neu.NEU_ROOT,
                        help="folder that holds the six NEU-DET class folders")
    parser.add_argument("--annotations", default=None,
                        help="folder of NEU-DET's VOC files (default: "
                             f"${annotations.ANNOTATIONS_ENV}, else "
                             "steeldefect_ssl/data/neu_det/annotations)")
    parser.add_argument("--recompute-features", action="store_true",
                        help="run the pixel search again instead of reading its cache")
    parser.add_argument("--search-only", action="store_true",
                        help="stop after the near-duplicate search")
    args = parser.parse_args(argv)
    frames, info, extras = build(args.neu_root, args.annotations, args.recompute_features,
                                 args.search_only)
    if frames is None:
        return info
    record = manifest.write(frames, info)
    summary = {"dataset": "NEU-DET (public)", "classes": extras["classes"], **info,
               "manifest_files": record["files"],
               "same_manifest_twice": extras["same_manifest_twice"],
               "search": extras["search"], "environment": neu.environment()}
    neu._write_json(SUMMARY, summary)
    near = info["near_duplicates"]
    print(f"near-duplicates: {near['pairs']} pairs, {near['groups']} groups, "
          f"{near['images_in_groups']} images in groups, the largest of "
          f"{near['largest_group']}")
    print(f"manifest -> {manifest.MANIFEST_DIR}")
    return summary


def h5_overlap(y, pairs):
    """How many of H5's 360 test images share pixels with an image H5 could train on: any
    image of its pool, and the 50 images of each of its 20 labeled sets."""
    ref = protocol.neu_split(y)
    draws = protocol.labeled_draws(ref["pool"])
    partners = {}
    for i, j in pairs:
        partners.setdefault(int(i), set()).add(int(j))
        partners.setdefault(int(j), set()).add(int(i))
    test = [int(i) for i in ref["test"]]
    pool = set(int(i) for i in ref["pool"])
    per_set = [sum(bool(partners.get(i, set()) & set(d.tolist())) for i in test)
               for d in draws]
    return {"test_images": len(test),
            "with_a_near_duplicate_in_the_pool": sum(bool(partners.get(i, set()) & pool)
                                                     for i in test),
            "with_a_near_duplicate_in_the_test": sum(bool(partners.get(i, set()) & set(test))
                                                     for i in test),
            "with_a_near_duplicate_among_the_50_labeled": {
                "per_set": per_set, "min": min(per_set), "max": max(per_set),
                "mean": round(float(np.mean(per_set)), 2)}}


def store_checks(frames):
    """Each layout written twice to a fresh SQLite store: the contract's violations and the
    checksums of the simulator's tables (the same both times)."""
    import tempfile

    from steeldefect_platform import contract
    from steeldefect_platform.storage import SQLiteStore

    out = {}
    for alpha in coils.ALPHAS:
        digests = []
        for _ in range(2):
            with tempfile.TemporaryDirectory() as tmp:
                store = SQLiteStore(tmp)
                try:
                    coils.write_store(store, manifest.store_rows(frames, alpha))
                    problems = contract.violations(store)
                    if problems:
                        raise RuntimeError(f"layout {alpha}: the contract does not hold: "
                                           f"{problems}")
                    digests.append(contract.checksums(store))
                finally:
                    store.close()
        if digests[0] != digests[1]:
            raise RuntimeError(f"layout {alpha}: two writes gave other checksums")
        out[f"{alpha:g}"] = digests[0]
    return out


if __name__ == "__main__":
    main()
