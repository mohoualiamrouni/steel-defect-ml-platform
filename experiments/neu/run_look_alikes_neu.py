"""Does the look-alike list find a place that was seen twice? A measure on NEU-DET's pool,
exploratory (``docs/protocols/look-alikes.md``).

    python experiments/neu/run_look_alikes_neu.py             # a few seconds
    python experiments/neu/run_look_alikes_neu.py --check     # the checks only: compares no vector

The plan says what is measured, and the rule that the result meets: it is committed and pushed
before the run, which the script checks. The vectors are those that the pilot of H6 read, from the
same file; only the pool's are kept. Which images show one place comes from the lists of
``docs/neu-photographs.md``. The summary (``results/neu/outputs_look_alikes_neu_summary.json``) is
written whatever it says.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"          # read when the libraries load

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [HERE, os.path.dirname(os.path.abspath(__file__))]

import registered_run as registered  # noqa: E402
import run_loop_pilot_neu as h6pilot  # noqa: E402
import run_neu_p1p2 as neu  # noqa: E402
import run_perception_neu_groups as h5g  # noqa: E402
from registered_run import Stop  # noqa: E402
from steeldefect_decision import alike  # noqa: E402
from steeldefect_simulator.neardup import SIDE  # noqa: E402

#: The images of NEU-DET with their photographs, places and groups, the pairs that show one steel,
#: and the summary that holds the pairs with marks in common on two steels.
IMAGES = "steeldefect_perception/manifest/neu_det.csv"
LINKS = "steeldefect_perception/manifest/neu_det_links.csv"
MARKS = "results/neu/outputs_neu_photographs_summary.json"
#: The three files whose numbers the plan gives, by their SHA-256.
LISTS = {
    IMAGES: "37f2b3fadca5cea1263e926128337346577f3ea0268fe922bc441c325cd274e3",
    LINKS: "48b6c16c0009d29a70f3a727528754752d5afee903cffd696b60226a8de8e652",
    MARKS: "1bcab630884fba0dee048e0185347d2f8f3a902974694e2dd3404df9f584f327"}
PLAN = registered.Registration(
    protocol="docs/protocols/look-alikes.md", mark="\n## Results\n",
    code=("experiments/neu/run_look_alikes_neu.py", "experiments/neu/registered_run.py",
          "experiments/neu/run_loop_pilot_neu.py", "experiments/neu/run_neu_p1p2.py",
          "experiments/neu/run_perception_neu_groups.py", "steeldefect_decision/alike.py",
          "steeldefect_simulator/manifest.py", "steeldefect_simulator/neardup.py",
          IMAGES, LINKS, MARKS, "requirements-lock.txt"))
SUMMARY_FILE = "results/neu/outputs_look_alikes_neu_summary.json"
LOCKED = ("numpy", "scipy", "scikit-learn", "pandas", "threadpoolctl")
#: The lines of a list; the least share found again for the option to be merged; the part of their
#: pixels that two crops of one place have in common, at least.
LINES, LEAST, HALF = 5, 0.80, 0.5
SHUFFLES, DRAWS, SEED = 200, 2000, 2026
#: A likeness is called rare when at most this share of the defects of its class have one as alike.
RARE = 0.05


def pairs_of(images: pd.DataFrame, links: pd.DataFrame, marks: Sequence[Mapping[str, Any]]
             ) -> Dict[str, np.ndarray]:
    """The pairs of images that the plan reads, as tables of yes and no. No crop is turned against
    the other: a strip does not turn under the camera. ``half``: linked, with at least
    :data:`HALF` of their pixels in common; ``two_lights``: those of them that come from two
    photographs of the place; ``less``: linked, with less in common; ``nothing``: two crops of one
    photograph that share no pixel; ``marks``: marks in common, on two steels."""
    at = {os.path.splitext(os.path.basename(name))[0]: k for k, name in enumerate(images["file"])}
    common, two_steels = np.zeros((len(at), len(at))), np.zeros((len(at), len(at)), dtype=bool)
    for k in marks:
        if (not k["of_one_place"] and k["quarter_turns"] == 0
                and k["first"] in at and k["second"] in at):
            a, b = at[k["first"]], at[k["second"]]
            two_steels[a, b] = two_steels[b, a] = True
    for k in links[links["quarter_turns"] == 0].itertuples():
        if k.first in at and k.second in at:
            a, b = at[k.first], at[k.second]
            common[a, b] = common[b, a] = (1 - abs(k.rows) / SIDE) * (1 - abs(k.columns) / SIDE)

    def alike_in(column: str) -> np.ndarray:
        return images[column].to_numpy()[:, None] == images[column].to_numpy()

    apart = np.maximum(*(np.abs(np.subtract.outer(of, of)) for of in (
        images["row"].to_numpy(), images["column"].to_numpy())))
    half, one = common >= HALF, alike_in("photograph")
    return {"half": half, "two_lights": half & ~one, "less": (common > 0) & ~half,
            "nothing": one & alike_in("quarter_turns") & (apart >= SIDE), "marks": two_steels}


def shown(cosine: np.ndarray, places: np.ndarray) -> np.ndarray:
    """Whether the list of an image (row) shows another image of its place (column), were this one
    alone left of it: fewer than :data:`LINES` other places, each by its image most alike to the
    one that asks, are at least as alike. ``places``: 0 to n - 1."""
    order = np.argsort(places, kind="stable")
    starts = np.flatnonzero(np.diff(places[order], prepend=-1))
    lines = np.maximum.reduceat(cosine[:, order], starts, axis=1)
    lines[np.arange(len(lines)), places] = -np.inf                  # its own is not a rival
    return cosine > -np.partition(-lines, LINES - 1, axis=1)[:, LINES - 1:LINES]


def over_places(of_image: np.ndarray, places: np.ndarray) -> np.ndarray:
    """The mean of a number of some images over the images of each place, in the places' order."""
    of = np.unique(places, return_inverse=True)[1]
    return np.bincount(of, weights=of_image) / np.bincount(of)


def by_place(value: np.ndarray, asked: np.ndarray, places: np.ndarray) -> np.ndarray:
    """The mean of a value of pairs: over the images that an image (row) asks for (``asked``), then
    over the images of a place. One number for each place with a pair."""
    asks = asked.any(axis=1)
    of_image = np.where(asked, value, 0.0).sum(axis=1)[asks] / asked.sum(axis=1)[asks]
    return over_places(of_image, places[asks])


def comes_first(cosine: np.ndarray, near: np.ndarray, far: np.ndarray, places: np.ndarray
                ) -> np.ndarray:
    """For the images (rows) that ask for crops of both kinds, how often one of ``near`` is more
    alike than one of ``far``, over the couples of the two; then the mean over the images of a
    place. One number for each place with such an image."""
    asks = np.flatnonzero(near.any(axis=1) & far.any(axis=1))
    of_image = [np.greater.outer(cosine[i, near[i]], cosine[i, far[i]]).mean() for i in asks]
    return over_places(np.array(of_image), places[asks])


def shuffled(classes: np.ndarray, rng) -> np.ndarray:
    """The images of each class in another order. Put where the first ones were, they keep the sizes
    and the pairs of the places, and two of a pair have in common their class alone."""
    out = np.arange(len(classes))
    for c in np.unique(classes):
        rows = np.flatnonzero(classes == c)
        out[rows] = rng.permutation(rows)
    return out


def count(elsewhere: np.ndarray, places: np.ndarray, classes: np.ndarray, image: int,
          asked: float, other: Optional[int] = None) -> float:
    """What the file prints beside a likeness ``asked`` to an image, ``c of M``, as c / M, were each
    place on a coil of its own: M is the images of the other places that are of its class, and c
    those of them that have one at least this alike at a place that is not theirs (``elsewhere``).
    ``other``: the image of its place that is this alike, counted as if it lay on another coil."""
    of_class = (places != places[image]) & (classes == classes[image])
    added = other is not None and classes[other] == classes[image]
    return float((elsewhere[of_class] >= asked).sum() + added) / float(of_class.sum() + added)


def read(shares: np.ndarray, asked: np.ndarray, places: np.ndarray) -> Dict[str, float]:
    """The counts of some pairs (:func:`by_place`): their median over the places, and how often the
    file calls one rare."""
    return {"median": float(np.median(by_place(shares, asked, places))),
            "rare": float(by_place(shares <= RARE, asked, places).mean())}


def interval(found: np.ndarray) -> List[float]:
    """The 95% interval of the mean of these places, drawn again with replacement."""
    drawn = np.random.default_rng(SEED).integers(0, len(found), (DRAWS, len(found)))
    return np.quantile(found[drawn].mean(axis=1), [0.025, 0.975]).tolist()


def measure(X: np.ndarray, places: np.ndarray, groups: np.ndarray, classes: np.ndarray,
            pairs: Mapping[str, np.ndarray], names: Sequence[str]) -> Dict[str, Any]:
    """The readings of the plan. ``classes`` are numbers, and ``names`` their names; ``pairs`` is
    what :func:`pairs_of` gives. Two images with marks in common are of one of the ``groups``, and
    of two places."""
    ids, places = np.unique(places, return_inverse=True)
    groups = np.unique(groups, return_inverse=True)[1]
    vectors = np.asarray(X, dtype=np.float64)
    vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    cosine = np.round(vectors @ vectors.T, alike.DECIMALS)
    half, nothing, seen = pairs["half"], pairs["nothing"], shown(cosine, places)

    def found_again(asked: np.ndarray, units: str = "places", of: np.ndarray = places
                    ) -> Dict[str, Any]:
        found = by_place(shown(cosine, of), asked, of)
        return {"pairs": int(asked.sum()) // 2, "images": int(asked.any(axis=1).sum()),
                units: len(found), "found": float(found.mean()), "interval": interval(found)}

    rng, chance = np.random.default_rng(SEED), []
    for _ in range(SHUFFLES):
        mixed = shuffled(classes, rng)
        chance.append(by_place(shown(cosine[np.ix_(mixed, mixed)], places), half, places).mean())

    near = half & ~pairs["two_lights"]
    first = comes_first(cosine, near, nothing, places)

    elsewhere = alike.nearest_elsewhere(vectors, places)
    beside, usual = np.zeros_like(cosine), np.zeros_like(cosine)
    for i, j in np.argwhere(half):
        beside[i, j] = count(elsewhere, places, classes, i, cosine[i, j], j)
        usual[i, j] = count(elsewhere, places, classes, i, elsewhere[i])

    def counts(asked: np.ndarray) -> Dict[str, Any]:
        return {name: read(value, asked, places) for name, value in (
            ("count_beside_the_other_crop", beside),
            ("count_beside_the_first_line_without_it", usual))}

    each, by_class = [], {}
    for c, name in enumerate(names):
        asked = half & (classes == c)[:, None]
        of = places[asked.any(axis=1)]
        found, its_count = (by_place(v, asked, places) for v in (seen, beside))
        by_class[name] = {"places": len(found), "found": float(found.mean()), **counts(asked)}
        each += [{"place": str(ids[k]), "class": name, "images": int((of == k).sum()),
                  "found": round(float(f), 6), "count": round(float(n), 6)}
                 for k, f, n in zip(np.unique(of), found, its_count)]
    return {
        **found_again(half),
        "by_chance": {"mean": float(np.mean(chance)),
                      "95th_percentile": float(np.quantile(chance, 0.95))},
        "nothing_in_common": found_again(nothing),
        "within_one_photograph": {
            "images": int((near.any(axis=1) & nothing.any(axis=1)).sum()), "places": len(first),
            "half_in_common_comes_first": float(first.mean()), "interval": interval(first)},
        "two_lights": found_again(pairs["two_lights"]),
        "less_than_half_in_common": found_again(pairs["less"]),
        "marks_on_two_steels": found_again(pairs["marks"], "groups", groups),
        **counts(half),
        "by_class": by_class, "each_place": each}


def to_be_merged(found: Mapping[str, Any]) -> bool:
    """The rule of the plan: both of its conditions hold."""
    return found["found"] >= LEAST and found["within_one_photograph"]["interval"][0] > 0.5


def listed(frames: Mapping[str, Any], image_id: np.ndarray) -> pd.DataFrame:
    """The rows of :data:`IMAGES` of these images, in their order."""
    file = frames["images"].set_index("image_id")["file"].loc[image_id]
    rows = pd.read_csv(registered.path_of(IMAGES)).set_index("file", drop=False)
    return rows.loc[file].reset_index(drop=True)


def run(args) -> Dict[str, Any]:
    installed, started = registered.check_environment(LOCKED), time.time()
    before = PLAN.digests()
    if any(before["code"][name] != digest for name, digest in LISTS.items()):
        raise Stop("the lists are not those whose numbers the plan gives")
    names, pool, _, frames, read = h6pilot.load_pool(args.neu_root)
    images = listed(frames, pool["image_id"])
    with open(registered.path_of(MARKS), encoding="utf-8") as fh:
        marks = json.load(fh)["marks_alone"]["pairs"]
    pairs = pairs_of(images, pd.read_csv(registered.path_of(LINKS)), marks)
    if args.check:
        return {"checked": True, "pool_images": len(images), **read,
                "pairs": {kind: int(asked.sum()) // 2 for kind, asked in pairs.items()},
                "environment_locked": installed}
    commit = PLAN.committed_and_pushed()
    if os.path.exists(registered.path_of(SUMMARY_FILE)):
        raise Stop(f"{SUMMARY_FILE} exists: an earlier run left it")
    found = measure(pool["X"], images["place"].to_numpy(), images["group"].to_numpy(), pool["y"],
                    pairs, names)
    if PLAN.digests() != before:
        raise Stop("the plan or the code changed during the run: it is void")
    summary = {
        "source_version": neu.SRC, "dataset": "NEU-DET (public): the pool's stored vectors",
        "exploratory": "whether the look-alike list of a case file finds a place again, seen twice "
                       "in two crops, were one of them on another coil",
        "protocol": {"file": PLAN.protocol, "sha256": before["protocol"]},
        "code": {**commit, "files": before["code"]},
        "read": {**read, "manifest_files": frames["record"]["files"]},
        "design": {"lines": LINES, "least": LEAST, "in_common": HALF, "shuffles": SHUFFLES,
                   "draws": DRAWS, "seed": SEED, "rare": RARE},
        "measure": found, "the_option_is_merged": to_be_merged(found),
        "seconds": round(time.time() - started, 1), "modules": registered.loaded_modules(),
        "environment": neu.environment(), "environment_locked": installed}
    registered.write_summary(summary, registered.path_of(SUMMARY_FILE))
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="The look-alike list, on NEU-DET's pool.")
    parser.add_argument("--neu-root", default=neu.NEU_ROOT)
    parser.add_argument("--check", action="store_true", help="the checks only")
    args = parser.parse_args(argv)
    try:
        summary = run(args)
    except (Stop, h6pilot.Stop, h5g.Stop) as exc:
        sys.exit(f"stopped: {exc}")
    if not args.check:
        summary = {k: v for k, v in summary["measure"].items() if k != "each_place"}
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
