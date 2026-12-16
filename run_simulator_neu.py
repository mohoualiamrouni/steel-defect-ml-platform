"""The coil simulator on the public NEU-DET dataset: the near-duplicate search, the frozen
split, each image's defect area and severity, and the coil layouts for each alpha, as
declared in ``steeldefect_simulator/SIMULATOR.md`` (committed before the manifest was first
built).

    python run_simulator_neu.py [--neu-root FOLDER] [--annotations FOLDER]
                                [--recompute-features] [--search-only]

Writes the manifest, ``steeldefect_simulator/manifest/neu_images.csv`` and
``neu_manifest.json`` (tracked: image file names, subsets, areas and severities, no pixel),
and ``outputs_simulator_neu_summary.json`` (tracked). The pixel search, about 30 minutes on
the laptop of the README, is cached under ``steeldefect_simulator/outputs`` with the record
of the images and of the search code it ran with.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import run_neu_p1p2 as neu  # noqa: E402
from steeldefect_perception import protocol  # noqa: E402
from steeldefect_simulator import annotations, coils, manifest, neardup, split  # noqa: E402

OUT = os.path.join(HERE, "steeldefect_simulator", "outputs")
SUMMARY = os.path.join(HERE, "outputs_simulator_neu_summary.json")


def _code_digest(module) -> str:
    with open(module.__file__, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def _cached_search(name, compute, images, recompute):
    """A search result cached with its record; refused when the search code has changed."""
    digest = _code_digest(neardup)
    X, origin = neu.cached(os.path.join(OUT, name), compute, images, recompute,
                           lambda: {"search_code_sha256": digest})
    if origin.get("search_code_sha256") != digest:
        raise ValueError(f"{name} was computed by another version of neardup.py: "
                         f"pass --recompute-features")
    return X, origin


def pair_search(paths, y, images, recompute=False):
    """The peak correlation and its shift for every pair, and the null of every same-class
    pair, as (n, n) arrays (the cache keeps one row per image)."""
    grey = None

    def load():
        nonlocal grey
        if grey is None:
            grey = neardup.load_grey(paths)
        return grey

    n = len(paths)

    def all_pairs():
        P, peak, shift = neardup.peak_correlations(load())
        M = np.zeros((n, n), dtype=np.float32)
        S = np.zeros((n, n, 2), dtype=np.int16)
        M[P[:, 0], P[:, 1]] = M[P[:, 1], P[:, 0]] = peak
        S[P[:, 0], P[:, 1]] = shift
        S[P[:, 1], P[:, 0]] = -shift
        return np.concatenate([M[:, :, None], S.astype(np.float32)], axis=2)

    def null_pairs():
        classes = np.asarray(y)
        pairs = [(i, int(j)) for i in range(n) for j in np.flatnonzero(classes == classes[i])
                 if j > i]
        P, peak, _ = neardup.peak_correlations(load(), pairs, turn_second=True)
        M = np.full((n, n), np.nan, dtype=np.float32)
        M[P[:, 0], P[:, 1]] = peak
        return M

    search, search_origin = _cached_search("neu_pair_search.npy", all_pairs, images, recompute)
    null, null_origin = _cached_search("neu_pair_null.npy", null_pairs, images, recompute)
    return search, null, {"pairs": search_origin, "null": null_origin}


def build(neu_root=neu.NEU_ROOT, annotations_folder=None, recompute=False,
          search_only=False):
    """Everything the manifest holds, without writing it: ``(frames, info, extras)``
    (``frames`` is None with ``search_only``)."""
    os.makedirs(OUT, exist_ok=True)
    classes, paths, y = neu.list_data(neu_root)
    print(f"NEU-DET: {len(paths)} images, {len(classes)} classes {classes}")
    images = {"count": len(paths), "sha256": neu.images_fingerprint(neu_root, paths)}
    search, null, origins = pair_search(paths, y, images, recompute)
    n = len(paths)
    iu = np.triu_indices(n, 1)
    same = (y[:, None] == y[None, :])[iu]
    null_peaks = null[iu][same]
    tau = neardup.threshold_from_null(null_peaks)
    peak = search[:, :, 0][iu]
    hit = peak >= tau
    pairs = np.column_stack([iu[0][hit], iu[1][hit]])
    print(f"null: largest of {len(null_peaks)} same-class peaks {null_peaks.max():.4f} -> "
          f"threshold {tau:.2f}; pairs at or above it: {len(pairs)} "
          f"({int((hit & ~same).sum())} across classes)")
    if search_only:
        return None, {"threshold": tau, "pairs": int(len(pairs))}, {}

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
    dup = np.bincount(groups, minlength=n)[groups] > 1
    subset, swaps = split.frozen_split(y, dup)
    problems = split.check_split(y, subset, groups, split.PER_SUBSET)
    if problems:
        raise RuntimeError(f"the split breaks its rules: {problems}")

    frames = manifest.build(files, digests, class_names, boxes, groups, subset.tolist())
    shifts = search[:, :, 1:].astype(int)[pairs[:, 0], pairs[:, 1]]
    frames["pairs"] = manifest.pairs_frame(files, digests, pairs, peak[hit], shifts)
    rebuilt = manifest.build(files, digests, class_names, boxes, groups, subset.tolist())
    same_twice = all(manifest.csv_bytes(frames[k]) == manifest.csv_bytes(rebuilt[k])
                     for k in ("images", "coils", "layouts"))
    problems = manifest.check(frames, split.PER_SUBSET)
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
            s: coils.concentration([{"n_images": len(by_coil[c]), "image_ids": by_coil[c]}
                                    for c in cl.loc[cl["subset"] == s, "coil_id"]], class_of)
            for s in (split.POOL, split.TEST)}

    sizes = np.bincount([len(m) for m in members]) if members else np.zeros(0, int)
    swaps_named = [{"moved": ids[s["moved"]], "moved_file": files[s["moved"]],
                    "from": s["from"], "replaced_by": ids[s["replaced_by"]],
                    "replaced_by_file": files[s["replaced_by"]]} for s in swaps]
    near = {
        "rule": "peak Pearson correlation of the grey levels over the shifts that leave an "
                f"overlap of at least {neardup.MIN_OVERLAP_AREA} pixels, each side at least "
                f"{neardup.MIN_OVERLAP_SIDE}",
        "pairs_searched": int(len(peak)), "null_pairs": int(len(null_peaks)),
        "null_largest_peak": round(float(null_peaks.max()), 6),
        "null_quantiles": {q: round(float(np.quantile(null_peaks, float(q))), 4)
                           for q in ("0.5", "0.99", "0.999")},
        "threshold": tau, "pairs": int(len(pairs)),
        "pairs_across_classes": int((hit & ~same).sum()),
        "pairs_identical_files": int(sum(digests[i] == digests[j] for i, j in pairs)),
        "lowest_peak_kept": round(float(peak[hit].min()), 6) if len(pairs) else None,
        "groups": len(members), "images_in_groups": int(dup.sum()),
        "group_sizes": {str(k): int(v) for k, v in enumerate(sizes) if k > 1 and v},
        "images_in_groups_per_class": {c: int(dup[y == i].sum())
                                       for i, c in enumerate(classes)},
    }
    info = {
        "source_version": coils.SOURCE_VERSION,
        "flatness_source_version": coils.FLATNESS_SOURCE_VERSION,
        "declared_in": "steeldefect_simulator/SIMULATOR.md", "seed": coils.SEED,
        "parameters": coils.parameters(), "near_duplicates": near,
        "split": {"from": "steeldefect_perception.protocol.neu_split, seed 2026",
                  "per_class": split.PER_SUBSET, "swap_seed": split.SWAP_SEED,
                  "swaps": swaps_named},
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
    extras = {"classes": classes, "same_manifest_twice": same_twice, "search": origins,
              "swaps": len(swaps)}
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
          f"{near['images_in_groups']} images; {extras['swaps']} swaps")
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
