"""The photographs that NEU-DET's images were cut from (``docs/neu-photographs.md``): which images
share pixels or show one place, what a split of the images by file lets through, what the split of
the coil simulator let through, and what the labeled images of the published runs show of their
tests.

    python experiments/neu/run_neu_photographs.py [--neu-root FOLDER] [--check]

Every pair of the 1,800 images is tried at every shift, or at every second one if the two bear
different names, the second one as it is, turned three ways and mirrored four ways, which takes
about eight minutes. Writes the list of the images and that of the pairs
(``steeldefect_perception/manifest/``: names, digests and numbers, no pixel) and the counts
(``results/neu/outputs_neu_photographs_summary.json``). With ``--check`` nothing is written: what
the images give is compared with what is tracked.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(HERE), str(HERE / "experiments" / "strips")]

from run_strip_audit import (as_csv, differences, read_with, rounded, seen_again,  # noqa: E402
                             sha256)
from steeldefect_loop.pilot import group_folds  # noqa: E402
from steeldefect_monitoring.analysis import training_rows  # noqa: E402
from steeldefect_perception import photographs, protocol, strips  # noqa: E402
from steeldefect_perception.photographs import Link, Pose  # noqa: E402
from steeldefect_simulator import manifest as simulator, neardup  # noqa: E402

NEU_ROOT = HERE / "steeldefect_ssl" / "data" / "neu_det" / "raw"
MANIFESTS = HERE / "steeldefect_perception" / "manifest"
IMAGES, LINKS = MANIFESTS / "neu_det.csv", MANIFESTS / "neu_det_links.csv"
RESULTS = HERE / "results" / "neu"
SUMMARY = RESULTS / "outputs_neu_photographs_summary.json"
#: The leads from which pairs are counted, on both sides of that of a link.
LEVELS = range(100, 301, 50)
#: Shares of the pixels of a crop that another crop of its photograph shows too.
IN_COMMON = (0.0, 0.05, 0.1, 0.25, 0.5, 1.0)
#: Shares of its pixels from which an image of the test is counted as shown by the pool.
SHOWN = (0.1, 0.25, 0.5)
#: Two crops that have this many pixels in common share a quarter of theirs.
QUARTER = photographs.SIDE ** 2 // 4
SUBSETS = ("pool", "ab_slice", "test")


def rules() -> Dict:
    """The levels on which the counts depend."""
    return {"lead": photographs.LEAD, "same": strips.SAME, "blur": photographs.BLUR,
            "light": photographs.LIGHT, "aside": strips.ASIDE, "sliver": strips.SLIVER,
            "step": strips.STEP, "lift": photographs.LIFT}


def read_table(name: str) -> List[Dict[str, str]]:
    """A table of the coil simulator's manifest."""
    with open(simulator.MANIFEST_DIR / name, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def images_of(root: Path) -> List[Dict[str, str]]:
    """The images as the simulator's manifest lists them, by name and by number. One that is not in
    ``root`` with the bytes that were listed is an error."""
    rows = sorted(read_table(simulator.IMAGES_CSV),
                  key=lambda r: (r["class_name"], strips.number(Path(r["file"]))))
    wrong = [r["file"] for r in rows
             if not (root / r["file"]).is_file() or sha256(root / r["file"]) != r["sha256"]]
    if wrong:
        raise FileNotFoundError(f"{len(wrong)} of NEU-DET's {len(rows)} images are not in {root}, "
                                f"or not as published: {', '.join(wrong[:3])}...")
    return rows


def search(crops: Sequence[np.ndarray], names: Sequence[str]
           ) -> Tuple[List[Link], List[Link], Dict[str, List[strips.Mark]]]:
    """The links, sorted; the pairs with the lead of a link and another grain, sorted too; and every
    pair from the first of :data:`LEVELS` on under each symmetry."""
    found, sure = {}, []
    for symmetry in (*photographs.TURNED, *photographs.MIRRORED):
        found[symmetry] = photographs.agreeing(crops, names, symmetry, LEVELS[0])
        print(f"{symmetry}: {len(found[symmetry])} pairs from a lead of {LEVELS[0]}", flush=True)
    for turns, symmetry in enumerate(photographs.TURNED):
        sure += photographs.leading(crops, found[symmetry], turns)
    sure.sort()
    return [k for k in sure if k.one_steel], [k for k in sure if not k.one_steel], found


def beside_chance(found: Mapping[str, Sequence[strips.Mark]]) -> Dict:
    """How sure a lead is: the pairs from each of :data:`LEVELS` on, beside those of a crop and the
    mirrored copy of another, where chance alone decides."""
    leads = {symmetry: [k.lead for k in marks] for symmetry, marks in found.items()}
    return {
        "pairs_from": {symmetry: {str(level): sum(lead >= level for lead in of)
                                  for level in LEVELS} for symmetry, of in leads.items()},
        "strongest_mirrored": round(max((lead for symmetry in photographs.MIRRORED
                                         for lead in leads[symmetry]), default=0.0), 1)}


def pixels_in_common(link: Link) -> int:
    """The pixels of the first crop of a link that the second one shows too."""
    return photographs.in_common(Pose(0, 0, 0), Pose(0, link.rows, link.columns))


def defects_agree(crops: Sequence[np.ndarray], links: Sequence[Link]) -> Dict:
    """Do the pits and the scratches come at the same places too? The search looks at the grain.
    Here is the correlation of what is coarser, at the shift of each link between two lights; and
    the best of three copies of the second image there, upside down, turned left to right and both.
    That is what chance gives, but for a line that runs down the image, its own copy upside
    down."""
    linked, mirrored = [], []
    for k in links:
        if not k.one_photograph:
            first, second, *shift = crops[k.a], np.rot90(crops[k.b], k.turns), k.rows, k.columns
            linked.append(photographs.marks_alike(first, second, *shift))
            mirrored.append(max(photographs.marks_alike(first, np.flip(second, axes), *shift)
                                for axes in ((0,), (1,), (0, 1))))
    return {"pairs": len(linked),
            "mirrored_as_well_as_the_link": sum(
                copy >= link for copy, link in zip(mirrored, linked)),
            **{kind: {"median": float(np.median(values)),
                      "a_twentieth_is_under": float(np.quantile(values, 0.05)),
                      "a_twentieth_is_over": float(np.quantile(values, 0.95))}
               for kind, values in (("linked", linked), ("mirrored", mirrored)) if values}}


def lights(links: Sequence[Link]) -> Dict:
    """How far the light differs between the crops of a link, on both sides of
    :data:`steeldefect_perception.photographs.LIGHT`."""
    one, two = ([k.light for k in links if k.one_photograph == is_so] for is_so in (True, False))
    return {"widest_under_one": max(one, default=None), "least_under_two": min(two, default=None)}


def sizes(label: np.ndarray) -> Dict:
    """How many photographs or places there are, and how many crops they hold."""
    count = np.unique(label, return_counts=True)[1]
    return {"all": len(count), "of_one_image": int((count == 1).sum()),
            "images_in_the_largest": int(count.max())}


def by_name(names: np.ndarray, **labels: np.ndarray) -> Dict:
    return {name: {"images": int((names == name).sum()),
                   **{key: sizes(of[names == name]) for key, of in labels.items()}}
            for name in sorted(set(names.tolist()))}


def several_names(files: Sequence[str], names: np.ndarray, label: np.ndarray) -> List[List[str]]:
    """The photographs or the places that are filed under two names or more: their images."""
    of = defaultdict(list)
    for i, k in enumerate(label.tolist()):
        of[k].append(i)
    return [[Path(files[i]).stem for i in at] for at in of.values() if len(set(names[at])) > 1]


def moves(links: Sequence[Link], poses: Sequence[Pose], photo: np.ndarray
          ) -> Dict[Tuple[int, int], List[Pose]]:
    """Where a photograph is in another one, by each link between their crops; or in itself, where
    it should not have moved."""
    out = defaultdict(list)
    for k in links:
        k = k if photo[k.a] <= photo[k.b] else photographs.back(k)
        out[int(photo[k.a]), int(photo[k.b])].append(photographs.carried(
            Pose(0, 0, 0), poses[k.b], photographs.beside(k, poses[k.a])))
    return out


def apart(move: Pose, other: Pose) -> int:
    """How many pixels there are between two places of a photograph."""
    return max(abs(move.row - other.row), abs(move.column - other.column))


def between_photographs(links: Sequence[Link], poses: Sequence[Pose], photo: np.ndarray) -> Dict:
    """How well do the links agree? Two photographs of one place are moved, one from the other, and
    each link between their crops says by how much: the widest difference between the links of one
    pair of photographs, in pixels. Marks in common can put one photograph at two places of the
    other: one of the two at least is then false. The links of one photograph agree to the pixel, or
    :func:`steeldefect_perception.photographs.laid_out` would have said so. The moves say too which
    crops of the two share a quarter of their pixels or more: how many of these pairs are linked?"""
    said = moves([k for k in links if photo[k.a] != photo[k.b]], poses, photo)
    pairs, wide = {frozenset((k.a, k.b)) for k in links}, Counter()
    for (p, q), of in said.items():
        for n, move in enumerate(of):
            if any(apart(move, m) <= 2 for m in of[:n]):
                continue                                            # the place of an earlier link
            for i, j in itertools.product(*(np.flatnonzero(photo == k).tolist() for k in (p, q))):
                there = photographs.carried(poses[j], Pose(0, 0, 0), move)
                if photographs.in_common(poses[i], there) >= QUARTER:
                    wide[frozenset((i, j)) in pairs] += 1
    several = [of for of in said.values() if len(of) > 1]
    one_way = [of for of in several if len({move.turns for move in of}) == 1]
    widest = [max(apart(a, b) for a, b in itertools.combinations(of, 2)) for of in one_way]
    return {"links": sum(map(len, said.values())), "pairs_of_photographs": len(said),
            "with_several_links": len(several), "turned_two_ways": len(several) - len(one_way),
            "within_2_pixels": sum(w <= 2 for w in widest),
            "widest_of_these": max((w for w in widest if w <= 2), default=0),
            "at_two_places": sorted(w for w in widest if w > 2),
            "with_a_quarter_in_common": {"pairs": wide[True] + wide[False], "linked": wide[True]}}


def marks_alone(crops: Sequence[np.ndarray], stem: Sequence[str], links: Sequence[Link],
                others: Sequence[Link], poses: Sequence[Pose], photo: np.ndarray,
                place: np.ndarray) -> Dict:
    """The pairs that have the lead of a link, and grains that are not alike enough to be one. If
    links join their two photographs, how many pixels away do they put the second crop? And what do
    the others, which join two places, say of the two photographs, as if they were links?"""
    said, out = moves(links, poses, photo), []
    for k in others:
        (ends, (here,)), = moves([k], poses, photo).items()
        out.append({
            "first": stem[k.a], "second": stem[k.b], "quarter_turns": k.turns, "rows": k.rows,
            "columns": k.columns, "grain": k.alike, "marks": photographs.marks_alike(
                crops[k.a], np.rot90(crops[k.b], k.turns), k.rows, k.columns),
            "light": k.light, "of_one_place": bool(place[k.a] == place[k.b]),
            "pixels_from_the_links": min((apart(here, m) for m in said.get(ends, ())
                                          if m.turns == here.turns), default=None)})
    return {"pairs": out, "between_two_places": between_photographs(
        [k for k in others if place[k.a] != place[k.b]], poses, photo)}


def overlaps(crops: Sequence[np.ndarray], links: Sequence[Link], poses: Sequence[Pose],
             photo: np.ndarray) -> Dict:
    """The photographs say which of their crops overlap, through the others. How many of these pairs
    are linked, by the share of its pixels that a crop has in common with the other? This is what
    the search misses, where that can be known. And do the two show the same pixels there, linked or
    not? The widest mean difference of their grey levels says so."""
    pairs, widest = {(k.a, k.b) for k in links}, 0.0
    upright = [np.rot90(crop, pose.turns).astype(np.float32) for crop, pose in zip(crops, poses)]
    out = {f"{low:.0%} to {high:.0%}": {"pairs": 0, "linked": 0}
           for low, high in zip(IN_COMMON, IN_COMMON[1:])}
    for of in np.unique(photo):
        at = np.flatnonzero(photo == of)
        for n, i in enumerate(at.tolist()):
            for j in at[n + 1:].tolist():
                share = photographs.in_common(poses[i], poses[j]) / photographs.SIDE ** 2
                if share > 0:
                    k = min(int(np.searchsorted(IN_COMMON, share, "right")), len(IN_COMMON) - 1)
                    count = out[f"{IN_COMMON[k - 1]:.0%} to {IN_COMMON[k]:.0%}"]
                    count["pairs"] += 1
                    count["linked"] += (i, j) in pairs
                    a, b = strips.shared(upright[i], upright[j], poses[j].row - poses[i].row,
                                         poses[j].column - poses[i].column)
                    widest = max(widest, float(np.abs(a - b).mean()))
    return {"by_share_in_common": out, "widest_mean_difference": widest}


def only_ways(links: Sequence[Link]) -> int:
    """How many links are the only way from one crop to another? Nothing else says whether these
    are right, where the others are confirmed by the links around them."""
    beside = defaultdict(set)
    for k in links:
        beside[k.a].add(k.b)
        beside[k.b].add(k.a)
    count = 0
    for k in links:
        seen, ahead = {k.a}, [k.a]
        while ahead and k.b not in seen:
            i = ahead.pop()
            on = {j for j in beside[i] - seen if {i, j} != {k.a, k.b}}
            seen |= on
            ahead += on
        count += k.b not in seen
    return count


def published_pairs(rows: Sequence[Mapping[str, str]], links: Sequence[Link],
                    place: np.ndarray) -> Dict:
    """The pairs that the simulator's search had linked: which of them show one place, and where it
    said? It stopped at shifts of 100 pixels and compared the grey levels, light included: which
    links did it miss?"""
    at = {r["file"]: i for i, r in enumerate(rows)}
    of = {**{(k.a, k.b): k for k in links}, **{(k.b, k.a): photographs.back(k) for k in links}}
    count, had = Counter(), set()
    for r in (table := read_table(simulator.PAIRS_CSV)):
        ends = at[r["file_a"]], at[r["file_b"]]
        k = of.get(ends)
        had.add((min(ends), max(ends)))
        count["not_linked_of_two_places"] += int(place[ends[0]] != place[ends[1]])
        there = k and (photographs.TURNED[k.turns] == r["symmetry"]
                       and max(abs(k.rows - int(r["shift_y"])),
                               abs(k.columns - int(r["shift_x"]))) <= 2)
        count["linked_there" if there else "linked_elsewhere" if k else "not_linked"] += 1
    missed = Counter("under_two_lights" if not k.one_photograph else "beyond_its_shifts" if max(
        abs(k.rows), abs(k.columns)) > neardup.MAX_SHIFT else "under_its_threshold"
        for k in links if (k.a, k.b) not in had)
    return {"pairs": len(table), **{key: count[key] for key in (
        "linked_there", "linked_elsewhere", "not_linked", "not_linked_of_two_places")},
        "missed": {key: missed[key] for key in (
            "beyond_its_shifts", "under_two_lights", "under_its_threshold")}}


def published_split(rows: Sequence[Mapping[str, str]], links: Sequence[Link],
                    poses: Sequence[Pose], photo: np.ndarray, place: np.ndarray) -> Dict:
    """What the simulator's split let through: the images of the test, and those of the A/B slice,
    that a pool image is linked to, and how much of them it shows; those that no pool image is
    linked to and that one overlaps all the same, by where both are in their photograph."""
    subset = np.array([r["subset"] for r in rows])
    names = np.array([r["class_name"] for r in rows])
    pool = subset == "pool"
    pixels = np.zeros((len(rows), photographs.SIDE, photographs.SIDE), dtype=bool)
    for link in links:
        for k in (link, photographs.back(link)):
            if pool[k.b]:
                pixels[k.a][photographs.shown(k)] = True
    share = pixels.mean(axis=(1, 2))

    def overlapped(where: np.ndarray) -> Dict:
        common = [max((photographs.in_common(poses[i], poses[j])
                       for j in np.flatnonzero(pool & (photo == photo[i])).tolist()), default=0)
                  for i in np.flatnonzero(where & (share == 0)).tolist()]
        return {"images": sum(c > 0 for c in common), "pixels_at_most": max(common, default=0)}

    def seen(where: np.ndarray) -> Dict:
        linked = where & (share > 0)
        return {"images": int(where.sum()), "linked_to_a_pool_image": int(linked.sum()),
                "of_a_photograph_of_the_pool": int(np.isin(photo[where], photo[pool]).sum()),
                "of_a_place_of_the_pool": int(np.isin(place[where], place[pool]).sum()),
                "share_of_the_pixels_that_pool_images_show": {
                    "mean": float(share[where].mean()),
                    "median_of_the_linked": float(np.median(share[linked])) if linked.any() else 0,
                    "images_from": {f"{least:.0%}": int((share[where] >= least).sum())
                                    for least in SHOWN}}}

    return {key: {**seen(subset == key), "overlap_one_without_a_link": overlapped(
        subset == key), "by_name": {
        name: seen((subset == key) & (names == name))
        for name in sorted(set(names[subset == key].tolist()))}} for key in ("test", "ab_slice")}


def units(rows: Sequence[Mapping[str, str]], photo: np.ndarray, place: np.ndarray) -> Dict:
    """What the published intervals took for independent, the groups of the simulator's search,
    beside the photographs and the places of the same images, and the images of a place that another
    one of them shows: in each subset, in the two that H8 took together, and in the test of H5,
    which had a split of its own."""
    subset, group = (np.array([r[k] for r in rows]) for k in ("subset", "group"))
    h5_test = np.isin(np.arange(len(rows)), labeled_sets(rows)["h5"][0][0])
    out = {}
    for key, where in (*((key, subset == key) for key in SUBSETS),
                       ("pool_and_ab_slice", subset != "test"), ("h5_test", h5_test)):
        size = np.unique(place[where], return_counts=True)[1]
        out[key] = {"groups_published": len(set(group[where].tolist())),
                    "photographs": len(set(photo[where].tolist())), "places": len(size),
                    "images_of_a_place_of_several": int(size[size > 1].sum())}
    return out


def on_two_coils(rows: Sequence[Mapping[str, str]], links: Sequence[Link]) -> Dict:
    """The linked images of one subset that the simulator puts on two coils, in each of its layouts.
    It keeps a published group on one coil, and each subset on coils of its own."""
    coil: Dict[str, Dict[str, str]] = defaultdict(dict)
    for r in read_table(simulator.LAYOUTS_CSV):
        coil[r["layout_alpha"]][r["image_id"]] = r["coil_id"]
    pairs = [(rows[k.a], rows[k.b]) for k in links if rows[k.a]["subset"] == rows[k.b]["subset"]]
    return {alpha: {key: sum(a["subset"] == key and of[a["image_id"]] != of[b["image_id"]]
                             for a, b in pairs) for key in SUBSETS} for alpha, of in coil.items()}


def labeled_sets(rows: Sequence[Mapping[str, str]]
                 ) -> Dict[str, List[Tuple[Sequence[int], Sequence[int]]]]:
    """For each published result, the images that its heads were scored on and each set of images
    that one learned from, by their places in ``rows``. H5 had a split of its own, by image: it and
    the sets are drawn again, and its whole pool is a set too. The summaries of H5-G and of H6 list
    theirs, H6's for each strategy and each number of labels. The head in service is one of H6's.
    H7 held each name out in turn: a head learned from the rest of the pool, and the images of the
    A/B slice that it should know are those of the other names. The pilots of H6 and H9 had three
    tests inside the pool: what they could label for each, the rest of the pool, is a set."""
    def published(run: str) -> Dict:
        return json.loads((RESULTS / f"outputs_{run}_summary.json").read_text("utf-8"))

    order = sorted(range(len(rows)), key=lambda i: Path(rows[i]["file"]).parts)
    split = protocol.neu_split([rows[i]["class_name"] for i in order])
    drawn = {"h5_whole_pool": [split["pool"]], "h5": protocol.labeled_draws(split["pool"])}
    h6 = published("loop_h6_neu")
    of, budgets = h6["acquired"], h6["design"]["budgets"]
    in_service = budgets.index(published("serving_neu")["head"]["n_labeled"])
    listed = {"h5g": published("perception_neu_groups")["labeled_sets"]["image_ids"],
              **{f"h6_{strategy}_{n}": [labels[k] for labels in of[strategy].values()]
                 for strategy in sorted(of) for k, n in enumerate(budgets)},
              "in_service": [of["typiclust"]["0"][in_service]]}
    at = {r["image_id"]: i for i, r in enumerate(rows)}
    name, group, subset = (np.array([r[k] for r in rows])
                           for k in ("class_name", "group", "subset"))
    test, pool = (np.flatnonzero(subset == k) for k in ("test", "pool"))
    fold = group_folds(group[pool], np.unique(name[pool], return_inverse=True)[1])
    return {**{run: [([order[i] for i in split["test"]], [order[i] for i in s]) for s in sets]
               for run, sets in drawn.items()},
            **{run: [(test.tolist(), [at[i] for i in s]) for s in sets]
               for run, sets in listed.items()},
            "h7": [(np.flatnonzero((subset == "ab_slice") & (name != out)).tolist(),
                    pool[training_rows(name[pool], group[pool], out)].tolist())
                   for out in sorted(set(name.tolist()))],
            "pilots_whole_pools": [(pool[fold == k].tolist(), pool[fold != k].tolist())
                                   for k in range(fold.max() + 1)]}


def shown_by_the_labels(rows: Sequence[Mapping[str, str]], links: Sequence[Link],
                        place: np.ndarray) -> Dict:
    """How much of what it was scored on had a head seen? For each published result, over its sets:
    the images that are linked to one of the set, and those of a place that one shows. The audit of
    H5's leaks had only the first search to go by: of the cases that it took for unlinked, a set and
    an image of the test in no group of that set, how many are linked to an image of the set, and
    how many are of a place that it shows?"""
    beside_it = defaultdict(set)
    for k in links:
        beside_it[k.a].add(k.b)
        beside_it[k.b].add(k.a)
    group, sets_of = [r["group"] for r in rows], labeled_sets(rows)

    def of_one(test: Sequence[int], its: Sequence[int], of: Sequence) -> List[int]:
        known = {of[i] for i in its}
        return [i for i in test if of[i] in known]

    def spread(counts: List[int]) -> Dict:
        return {"mean": float(np.mean(counts)), "least": min(counts), "most": max(counts)}

    unlinked = [(i, its) for test, its in sets_of["h5"]
                for i in sorted(set(test) - set(of_one(test, its, group)))]
    missed = Counter(rows[i]["class_name"] for i, its in unlinked if of_one([i], its, place))
    return {
        **{run: {"sets": len(sets), "images_in_a_set": spread([len(its) for _, its in sets]),
                 "scored_on": len(sets[0][0]),
                 "linked_to_one": spread([sum(not beside_it[i].isdisjoint(its) for i in test)
                                          for test, its in sets]),
                 "of_a_place_of_one": spread([len(of_one(test, its, place))
                                              for test, its in sets])}
           for run, sets in sets_of.items()},
        "h5_cases_taken_for_unlinked": {
            "all": len(unlinked), "linked_to_a_labeled_image": sum(
                not beside_it[i].isdisjoint(its) for i, its in unlinked),
            "of_a_place_of_a_labeled_image": sum(missed.values()),
            "by_name": dict(sorted(missed.items()))}}


def pairs_within(label: np.ndarray) -> List[strips.Mark]:
    """Every pair of images of one place."""
    return [strips.Mark(int(i), int(j), 0, 0, 0.0) for of in np.unique(label)
            for at in [np.flatnonzero(label == of)] for n, i in enumerate(at) for j in at[n + 1:]]


def of_the_lists(rows: Sequence[Mapping[str, str]], links: Sequence[Link], poses: Sequence[Pose],
                 photo: np.ndarray, place: np.ndarray, group: np.ndarray) -> Dict:
    """The counts that the two lists give without the images."""
    names, files = np.array([r["class_name"] for r in rows]), [r["file"] for r in rows]
    return {
        "photographs": sizes(photo), "places": sizes(place), "groups": sizes(group),
        "names": by_name(names, photographs=photo, places=place, groups=group),
        "under_several_names": {"photographs": several_names(files, names, photo),
                                "places": several_names(files, names, place)},
        "between_photographs": between_photographs(links, poses, photo),
        "images_seen_again_in_a_split_by_file": {
            "linked_to_a_training_image": seen_again(len(rows), links),
            "of_a_place_of_the_training_images": seen_again(len(rows), pairs_within(place))},
        "published_pairs": published_pairs(rows, links, place),
        "published_split": {**published_split(rows, links, poses, photo, place),
                            "units": units(rows, photo, place)},
        "published_labels": shown_by_the_labels(rows, links, place),
        "links_between_two_simulated_coils": on_two_coils(rows, links)}


def build(root: Path) -> Tuple[Dict[Path, bytes], Dict]:
    """The bytes of the two lists, by their paths, and the summary."""
    rows = images_of(root)
    names = [r["class_name"] for r in rows]
    crops = [photographs.lifted(strips.read_grey(root / r["file"])) for r in rows]
    links, others, found = search(crops, names)
    photo = strips.joined(len(rows), [k for k in links if k.one_photograph])
    place, group = strips.joined(len(rows), links), strips.joined(len(rows), links + others)
    inside = [k for k in links if photo[k.a] == photo[k.b]]
    poses = photographs.laid_out(len(rows), inside)
    stem = [Path(r["file"]).stem for r in rows]
    lists = {
        IMAGES: as_csv([{"file": r["file"], "sha256": r["sha256"], "name": r["class_name"],
                         "photograph": stem[photo[i]], "quarter_turns": poses[i].turns,
                         "row": poses[i].row, "column": poses[i].column, "place": stem[place[i]],
                         "group": stem[group[i]]} for i, r in enumerate(rows)]),
        LINKS: as_csv([{"first": stem[k.a], "second": stem[k.b], "quarter_turns": k.turns,
                        "rows": k.rows, "columns": k.columns, "grain": f"{k.alike:.3f}",
                        "light": f"{k.light:.2f}", "lead": f"{k.lead:.0f}"}
                       for k in links])}
    summary = {
        "what": "the photographs behind NEU-DET's images: no model, no score", "rules": rules(),
        "images": len(rows), "pairs_compared": len(rows) * (len(rows) - 1) // 2,
        "lists": {path.relative_to(HERE).as_posix(): hashlib.sha256(data).hexdigest()
                  for path, data in lists.items()},
        "links": {"all": len(links), "of_one_photograph": len(inside),
                  "the_only_way_between_two_crops_of_these": only_ways(inside),
                  "under_two_lights": len(links) - len(inside), "light": lights(links),
                  "by_quarter_turns": dict(sorted(Counter(str(k.turns) for k in links).items())),
                  "of_two_names": sum(rows[k.a]["class_name"] != rows[k.b]["class_name"]
                                      for k in links)},
        "beside_chance": beside_chance(found),
        "marks_alone": marks_alone(crops, stem, links, others, poses, photo, place),
        "defects_under_two_lights": defects_agree(crops, links),
        "crops_that_overlap": overlaps(crops, links, poses, photo),
        **of_the_lists(rows, links, poses, photo, place, group), "read_with": read_with()}
    return lists, json.loads(json.dumps(rounded(summary)))


def check(lists: Mapping[Path, bytes], summary: Mapping) -> List[str]:
    """What is tracked and differs from what the images give. The versions of the libraries are
    given if there is a difference, which they may explain."""
    out = [f"{path.name}: another list" for path, data in lists.items()
           if not path.exists() or path.read_bytes() != data]
    tracked = json.loads(SUMMARY.read_text("utf-8")) if SUMMARY.exists() else {}
    out += differences(*({k: v for k, v in of.items() if k != "read_with"}
                         for of in (tracked, summary)))
    return out + (out and differences(*({"read_with": of.get("read_with")}
                                        for of in (tracked, summary))))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--neu-root", type=Path, default=NEU_ROOT,
                        help="the folder of NEU-DET's images, with one folder for each name")
    parser.add_argument("--check", action="store_true", help="compare, and write nothing")
    args = parser.parse_args(argv)
    try:
        lists, summary = build(args.neu_root)
    except FileNotFoundError as exc:
        sys.exit(str(exc))
    if args.check:
        wrong = check(lists, summary)
        print("\n".join(["differs from what is tracked:", *wrong]) if wrong else "as tracked")
        return int(bool(wrong))
    for path, data in {**lists, SUMMARY: (json.dumps(summary, indent=2) + "\n").encode()}.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        print("wrote", path.relative_to(HERE).as_posix())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
