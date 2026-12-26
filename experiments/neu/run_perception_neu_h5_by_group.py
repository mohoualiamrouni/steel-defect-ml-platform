"""H5's interval on NEU-DET when its test images are resampled by near-duplicate group.

Exploratory. This analysis is in no protocol: it was added after the run of H5-G (see the
notes at the end of ``docs/protocols/h5g-perception-by-group.md``); it tests nothing and
decides nothing. H5 ran on a split by image and its interval resamples its 360 test images.
The coil simulator later found that many of them are crops of one region: this script gives
the interval when the near-duplicate groups of those images are resampled instead. It allows
for crops of one region among the test images, not for the pixels they share with the pool.

    python experiments/neu/run_perception_neu_h5_by_group.py [--neu-root FOLDER] [--manifest FOLDER]

It fits no head and scores no image. It reads H5's predictions as
``experiments/neu/run_perception_neu_groups.py`` computed them again and stored them
(``steeldefect_perception/outputs/neu_groups_scores.npz``, untracked: that script writes it,
together with its own summary, which is then to be restored from git), checks that they give
H5's published interval exactly when resampled by image, then resamples the 20 labeled sets
and the groups with ``groups.two_way_bootstrap_by_group``, the bootstrap of H5-G, with its
seed and its number of replicates. Summary:
``results/neu/outputs_perception_neu_h5_by_group_summary.json`` (tracked). Run it with the versions of
``requirements-lock.txt``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, HERE)

import run_neu_p1p2 as neu  # noqa: E402
import run_perception_neu_groups as registered  # noqa: E402
from steeldefect_perception import groups, protocol  # noqa: E402

SUMMARY = os.path.join(HERE, "results/neu/outputs_perception_neu_h5_by_group_summary.json")
BOUNDS = ("estimate", "ci_low", "ci_high")
#: The arrays read from the stored predictions: H5's test images and the two heads'
#: predictions for them.
ARRAYS = ("h5_test",) + tuple(f"h5_{name}_predictions" for name in registered.PRIMARY)
#: The files whose SHA-256 the summary records: this script, the two analysis modules and the
#: lock. The script also calls experiments/neu/run_perception_neu_groups.py (the checks, the matching of the
#: manifest), whose digest the summary of H5-G records, and experiments/neu/run_neu_p1p2.py (the reading
#: order, which the images' fingerprint fixes).
CODE = ("experiments/neu/run_perception_neu_h5_by_group.py", "steeldefect_perception/groups.py",
        "steeldefect_perception/protocol.py", "requirements-lock.txt")


def stored_predictions(y) -> tuple:
    """H5's test images and the two heads' predictions for them, 20 x 360 each, as the run
    of H5-G stored them."""
    if not os.path.exists(registered.SCORES):
        raise registered.Stop("the stored predictions are absent: run "
                              "experiments/neu/run_perception_neu_groups.py, which writes them")
    with np.load(registered.SCORES) as scores:
        absent = [key for key in ARRAYS if key not in scores.files]
        if absent:
            raise registered.Stop(f"the stored predictions hold no {', '.join(absent)}: "
                                  "experiments/neu/run_perception_neu_groups.py did not write this file")
        test, *predictions = [scores[key] for key in ARRAYS]
    if not np.array_equal(test, protocol.neu_split(y)["test"]):
        raise registered.Stop("the stored predictions are not for H5's test images")
    return test, predictions


def resample(pred_a, pred_b, y_test, test_groups, n_classes, published) -> dict:
    """H5's gain with its two intervals: by image, which must be the published one exactly,
    and by group. ``published`` is the primary result of H5's summary."""
    by_image = protocol.two_way_bootstrap(pred_a, pred_b, y_test, n_classes)
    if any(by_image[k] != published[k] for k in BOUNDS):
        raise registered.Stop("resampled by image, the stored predictions do not give H5's "
                              "published interval in this environment (run it with the "
                              "versions of requirements-lock.txt)")
    by_group = groups.two_way_bootstrap_by_group(pred_a, pred_b, y_test, n_classes, test_groups)
    sizes = [len(m) for m in groups.group_members(test_groups)]
    return {"summary": "results/neu/outputs_perception_neu_summary.json", "split": "by image",
            "test": {"images": int(len(y_test)), "groups": len(sizes),
                     "groups_of_several_images": int(sum(s > 1 for s in sizes)),
                     "images_in_groups_of_several": int(sum(s for s in sizes if s > 1)),
                     "largest_group": int(max(sizes))},
            "interval_by_image": {**{k: by_image[k] for k in BOUNDS}, "unit": "image",
                                  "B": by_image["B"], "seed": by_image["seed"],
                                  "alpha": by_image["alpha"],
                                  "equal_to_the_published_one": True},
            "interval_by_group": by_group}


def run(args) -> dict:
    frozen = registered.check_frozen(args.manifest)
    classes, paths, y = neu.list_data(args.neu_root)
    images = {"count": len(paths), "sha256": neu.images_fingerprint(args.neu_root, paths)}
    frames = registered.read_manifest(args.manifest)
    with open(registered.H5_SUMMARY, encoding="utf-8") as fh:
        published = json.load(fh)
    if frames["record"]["images"] != images or published["images"] != images:
        raise registered.Stop("the manifest or H5's summary was computed from other images "
                              "than this folder holds")
    matched = registered.match_manifest(registered.relative_names(paths, args.neu_root),
                                        [classes[c] for c in y], frames["images"])
    test, (pred_a, pred_b) = stored_predictions(y)
    with neu.one_thread():
        h5 = resample(pred_a, pred_b, y[test], matched["group"][test], len(classes),
                      published["primary"])
        env = neu.environment()
    summary = {
        "source_version": registered.SRC, "dataset": "NEU-DET (public)",
        "exploratory": True,
        "status": "in no protocol: added after the run of H5-G; it tests nothing and decides "
                  "nothing",
        "predictions": {"file": "steeldefect_perception/outputs/neu_groups_scores.npz",
                        "tracked": False, "written_by": "experiments/neu/run_perception_neu_groups.py",
                        "arrays": list(ARRAYS),
                        "sha256": registered.sha256_file(registered.SCORES)},
        "code": {"files": {name: registered.sha256_file(os.path.join(HERE, *name.split("/")))
                           for name in CODE}},
        "frozen": frozen,
        "h5": h5,
        "images": images, "environment": env,
        "seeds": {"bootstrap": protocol.BOOTSTRAP_SEED},
    }
    neu._write_json(SUMMARY, json.loads(json.dumps(summary, allow_nan=False)))
    by_image, by_group = h5["interval_by_image"], h5["interval_by_group"]
    print(f"H5's gain {by_group['estimate']:+.4f}: 95% interval by image "
          f"{by_image['ci_low']:+.4f} to {by_image['ci_high']:+.4f}, by group "
          f"({by_group['groups']} groups) {by_group['ci_low']:+.4f} to "
          f"{by_group['ci_high']:+.4f}")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Exploratory: H5's interval, its test images resampled by group.")
    parser.add_argument("--neu-root", default=neu.NEU_ROOT,
                        help="folder that holds the six NEU-DET class folders")
    parser.add_argument("--manifest", default=None,
                        help="folder of the simulator's manifest (default: the tracked one)")
    args = parser.parse_args(argv)
    try:
        return run(args)
    except registered.Stop as stop:
        sys.exit(f"stopped: {stop}")


if __name__ == "__main__":
    main()
