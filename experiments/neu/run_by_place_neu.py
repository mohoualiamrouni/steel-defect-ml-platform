"""The differences that H5-G and H6 published on NEU-DET, read again by place of steel: exploratory
(``docs/protocols/by-place.md``).

    python experiments/neu/run_by_place_neu.py             # a few seconds
    python experiments/neu/run_by_place_neu.py --check     # the checks only: opens no prediction

The plan says what is read and what will be said of it: it is committed and pushed before the run,
which the script checks. No head is fitted. The predictions are the ones that the two runs saved
(untracked: ``run_perception_neu_groups.py`` and ``run_loop_h6_neu.py`` write them), and they must
give the published numbers back before anything else is computed. The summary
(``results/neu/outputs_by_place_neu_summary.json``) is written whatever it says.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, Mapping, NamedTuple, Sequence, Tuple

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"          # read when the libraries load

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [HERE, os.path.dirname(os.path.abspath(__file__))]

import registered_run as registered  # noqa: E402
import run_loop_h6_neu as h6run  # noqa: E402
import run_neu_p1p2 as neu  # noqa: E402
import run_perception_neu_groups as h5g  # noqa: E402
from registered_run import Stop  # noqa: E402
from steeldefect_loop import h6  # noqa: E402
from steeldefect_perception import by_place, groups  # noqa: E402
from steeldefect_perception.by_place import Heads  # noqa: E402

#: The images of NEU-DET with their places (``docs/neu-photographs.md``).
IMAGES = "steeldefect_perception/manifest/neu_det.csv"
PLAN = registered.Registration(
    protocol="docs/protocols/by-place.md", mark="\n## Results\n",
    code=("experiments/neu/run_by_place_neu.py", "experiments/neu/registered_run.py",
          "experiments/neu/run_loop_h6_neu.py", "experiments/neu/run_neu_p1p2.py",
          "experiments/neu/run_perception_neu_groups.py", "steeldefect_perception/by_place.py",
          "steeldefect_perception/groups.py", "steeldefect_perception/protocol.py",
          "steeldefect_loop/h6.py", "steeldefect_simulator/manifest.py", IMAGES,
          "results/neu/outputs_perception_neu_groups_summary.json",
          "results/neu/outputs_loop_h6_neu_summary.json", "requirements-lock.txt"))
SUMMARY_FILE = "results/neu/outputs_by_place_neu_summary.json"
LOCKED = ("numpy", "scipy", "scikit-learn", "pandas")
BUDGETS = (h6.PRIMARY_BUDGET, *h6.SECONDARY_BUDGETS)


class Images(NamedTuple):
    """What the lists say of the images: their numbers in the order that the runs read them, the
    test's, and the unit, the place and the class of each."""
    read: np.ndarray
    test: np.ndarray
    unit: Dict[str, str]
    place: Dict[str, str]
    class_of: Dict[str, str]

    def of_the_test(self, what: Mapping[str, str]) -> np.ndarray:
        return np.array([what[i] for i in self.test])


def images_of(neu_root: str) -> Images:
    """The images as the two runs read them, with the places of :data:`IMAGES`."""
    classes, paths, y = neu.list_data(neu_root)
    frame, files = h5g.read_manifest()["images"], h5g.relative_names(paths, neu_root)
    matched = h5g.match_manifest(files, [classes[c] for c in y], frame)
    place = pd.read_csv(registered.path_of(IMAGES)).set_index("file")["place"]
    of = frame.set_index("image_id")
    return Images(matched["image_id"], matched["image_id"][matched["subset"] == "test"],
                  of["group"].to_dict(), place.loc[of["file"]].set_axis(of.index).to_dict(),
                  of["class_name"].to_dict())


def labelled_sets(published: Mapping[str, Any]) -> Dict[str, Dict[str, Sequence[Sequence[str]]]]:
    """The images that each head learned from: for H5-G, whose two embeddings share them, and for
    each budget of H6, arm by arm, seed by seed."""
    sets = {"h5g": {"both": published["h5g"]["labeled_sets"]["image_ids"]}}
    acquired = published["h6"]["acquired"]
    for budget in BUDGETS:
        at = h6.cycle_of(budget)
        sets[f"h6_{budget}"] = {arm: [acquired[arm][str(seed)][at] for seed in h6.SEEDS]
                                for arm in h6.STRATEGIES}
    return sets


def exposure(images: Images, sets: Mapping[str, Sequence[Sequence[str]]]) -> Tuple[Dict, Dict]:
    """For each arm, whether a labelled image shows the place of each test image; and what is left
    of the test when neither arm's labels do."""
    seen = {arm: by_place.shows(of, images.test, images.place) for arm, of in sets.items()}
    left = ~np.any(list(seen.values()), axis=0)
    places, classes = images.of_the_test(images.place), images.of_the_test(images.class_of)
    return seen, {
        "test_images_of_a_labelled_place": {arm: float(of.mean()) for arm, of in seen.items()},
        "images_left": {"least": int(left.sum(axis=1).min()),
                        "mean": float(left.sum(axis=1).mean())},
        "places_left_by_class": {str(name): {
            "of": len(set(places[classes == name])),
            "least": min(len(set(places[(classes == name) & of])) for of in left)}
            for name in np.unique(classes)}}


def saved_predictions(images: Images, published: Mapping[str, Any]) -> Dict[str, Dict]:
    """The predictions of the two runs, by comparison and arm, on the test images in the order of
    ``images.test``. A file that is not the one whose digest the run's summary holds stops the
    run."""
    digests = {h5g.SCORES: published["h5g"]["scores"]["sha256"],
               h6run.PREDICTIONS: published["h6"]["test_read"]["predictions"]["sha256"]}
    for path, digest in digests.items():
        if not os.path.exists(path) or registered.sha256_file(path) != digest:
            raise Stop(f"{os.path.relpath(path, HERE)} is not there, or not the file whose digest "
                       f"the summary of its run holds")
    with np.load(h5g.SCORES) as saved:
        order = images.read[saved["test"]].tolist()
        rows = [order.index(i) for i in images.test]
        out = {"h5g": {name: saved[f"{name}_predictions"][:, rows] for name in h5g.PRIMARY}}
    with np.load(h6run.PREDICTIONS) as saved:
        order = saved["image_id"].tolist()
        rows = [order.index(i) for i in images.test]
        for budget in BUDGETS:
            out[f"h6_{budget}"] = {arm: saved[f"{arm}_pred"][:, h6.cycle_of(budget)][:, rows]
                                   for arm in h6.STRATEGIES}
    return out


def check_published(predictions: Mapping[str, Mapping[str, np.ndarray]], images: Images,
                    y: np.ndarray, published: Mapping[str, Any]) -> None:
    """The predictions, with the published units, must give back each published difference and its
    bounds, to the last digit."""
    unit, was = images.of_the_test(images.unit), published["h6"]["results"]
    then = {"h5g": published["h5g"]["primary"], f"h6_{h6.PRIMARY_BUDGET}": was["primary"],
            **{f"h6_{row['budget']}": row for row in was["secondary_budgets"]}}
    for key, arms in predictions.items():
        now = groups.two_way_bootstrap_by_group(*arms.values(), y, h6.N_CLASSES, unit)
        for name in ("estimate", "ci_low", "ci_high"):
            if now[name] != then[key][name]:
                raise Stop(f"{key}: {name} is {now[name]} from the saved predictions, and "
                           f"{then[key][name]} was published")


def measure(predictions: Mapping[str, Mapping[str, np.ndarray]], images: Images, y: np.ndarray,
            sets: Mapping[str, Mapping[str, Sequence[Sequence[str]]]]) -> Dict[str, Any]:
    """The three readings of the plan, for each comparison."""
    places, out = images.of_the_test(images.place), {}
    for key, arms in predictions.items():
        seen, left = exposure(images, sets[key])
        whole = np.ones((len(next(iter(seen.values()))), len(y)), dtype=bool)
        kept = ~np.any(list(seen.values()), axis=0)
        heads = [Heads(pred == y, seen[arm if arm in seen else "both"])
                 for arm, pred in arms.items()]
        worth = {arm: by_place.worth_of_a_seen_place(of, y, places)
                 for arm, of in zip(arms, heads)}
        if "both" in seen:          # else the sets of the two sides show other images
            worth["first_less_second"] = by_place.worth_of_a_seen_place(
                heads[0], y, places, beside=heads[1])
        out[key] = {
            "arms": list(arms), "exposure": left,
            "by_place": by_place.difference(*arms.values(), y, places, whole, h6.N_CLASSES),
            "on_places_that_no_label_shows": by_place.difference(
                *arms.values(), y, places, kept, h6.N_CLASSES),
            "worth_of_a_seen_place": worth}
    return out


def run(args) -> Dict[str, Any]:
    installed, started = registered.check_environment(LOCKED), time.time()
    before, published = PLAN.digests(), {}
    for key, path in (("h5g", h5g.SUMMARY), ("h6", h6run.SUMMARY)):
        with open(path, encoding="utf-8") as fh:
            published[key] = json.load(fh)
    images, sets = images_of(args.neu_root), labelled_sets(published)
    if args.check:
        return {"checked": True, "test_images": len(images.test),
                "test_places": len(set(images.of_the_test(images.place))),
                "exposure": {key: exposure(images, of)[1] for key, of in sets.items()},
                "environment_locked": installed}
    commit = PLAN.committed_and_pushed()
    if os.path.exists(registered.path_of(SUMMARY_FILE)):
        raise Stop(f"{SUMMARY_FILE} exists: an earlier run left it")
    y = np.unique(images.of_the_test(images.class_of), return_inverse=True)[1]
    predictions = saved_predictions(images, published)
    check_published(predictions, images, y, published)
    found = measure(predictions, images, y, sets)
    if PLAN.digests() != before:
        raise Stop("the plan or the code changed during the run: it is void")
    summary = {
        "source_version": neu.SRC, "dataset": "NEU-DET (public): the test of H5-G and H6",
        "exploratory": "the published differences of H5-G and H6 with the places of steel as "
                       "units, and on the test images whose place no labelled image shows; no "
                       "reading changes",
        "protocol": {"file": PLAN.protocol, "sha256": before["protocol"]},
        "code": {**commit, "files": before["code"]},
        "published_numbers_given_back": True, "readings": found,
        "seconds": round(time.time() - started, 1), "modules": registered.loaded_modules(),
        "environment": neu.environment(), "environment_locked": installed}
    registered.write_summary(summary, registered.path_of(SUMMARY_FILE))
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="H5-G and H6, read again by place of steel.")
    parser.add_argument("--neu-root", default=neu.NEU_ROOT)
    parser.add_argument("--check", action="store_true", help="the checks only")
    args = parser.parse_args(argv)
    try:
        summary = run(args)
    except (Stop, h5g.Stop) as exc:
        sys.exit(f"stopped: {exc}")
    print(json.dumps(summary if args.check else summary["readings"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
