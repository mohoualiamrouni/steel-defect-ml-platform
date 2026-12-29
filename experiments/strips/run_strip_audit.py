"""What the files of two public sets of strip images hold (``docs/strip-sets.md``): the rows that a
camera took, the files that show the same pixels or one mark, the defects that the boxes count.
Every pair of files is compared, at every shift, or at every second one if the two bear different
names, which takes hours (``docs/strip-sets.md``).

    python experiments/strips/run_strip_audit.py --x-sdd FOLDER --cr7-det FOLDER [--check]

The environment variables STEELDEFECT_X_SDD and STEELDEFECT_CR7_DET may name the folders instead.
Writes a list of each set's files (``steeldefect_perception/manifest/``: names, digests and
numbers, no pixel) and the counts (``results/strips/outputs_strip_sets_summary.json``). With
``--check`` nothing is written: what the images give is compared with what is tracked, for one set
if the other is not there.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
from collections import Counter, defaultdict
from dataclasses import asdict
from functools import partial
from importlib import metadata
from itertools import combinations
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Mapping, Sequence, Set, Tuple

import numpy as np

HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE))

from steeldefect_perception import strips  # noqa: E402

MANIFESTS = HERE / "steeldefect_perception" / "manifest"
SUMMARY = HERE / "results" / "strips" / "outputs_strip_sets_summary.json"
WHOLE = (0, strips.SIDE)        #: the real rows of a file that is not mirrored
#: Two photographs that follow each other along a strip overlap. They are expected to, so a smaller
#: lead is enough, CLOSE. In X-SDD the second one bears the same name and one of the NEXT numbers
#: after, and starts from FOLLOWS rows on after the first. In CR7-DET the photographs of BAND rows
#: were taken every 111 to 120 rows (EVERY). There the numbers follow for a part of the pairs: when
#: the second one bears the same name and one of the LATER numbers after, CLOSER is enough.
FOLLOWS, NEXT, CLOSE = 90, 9, 100
BAND, EVERY, LATER, CLOSER = 128, (111, 120), 12, 50
#: The leads from which pairs are counted, on both sides of that of a mark.
LEVELS = range(CLOSE, 301, 50)
#: What chance gives for the known scratches: two lines as slanted as two of them, but farther apart
#: or nearer by these numbers of columns.
MOVED = range(15, 61, 5)


def turned_both_ways(image: np.ndarray) -> np.ndarray:
    return image[::-1, ::-1]


#: What chance alone gives: each image is compared with copies of the others, turned in these ways
#: (:func:`steeldefect_perception.strips.same_marks`).
TURNED = {"left_to_right": np.fliplr, "upside_down": np.flipud, "both": turned_both_ways}
#: The names that show the work of a tool or of a roll. Two punched holes are alike wherever they
#: are, and a hole is its own copy when it is turned: these pairs are counted apart.
TOOLS = {"x_sdd": ("finishing roll printing",), "cr7_det": ("dents", "punching")}
#: Whether the two photographs of a pair follow each other along the strip.
Rule = Callable[[strips.Mark], bool]


def rules() -> Dict:
    """The levels on which the counts depend."""
    return {**{name.lower(): getattr(strips, name) for name in (
        "DARK", "EMPTY", "EDGE", "LEAST", "LEAD", "SLIVER", "ASIDE", "STEP", "SAME", "NEAR",
        "SAME_BOX", "BOX_ROWS", "BOX_SIDE", "DARKER", "LONG", "SLANT", "APART", "SLANTED")},
        "follows": FOLLOWS, "next": NEXT, "close": CLOSE, "band": BAND, "every": list(EVERY),
        "later": LATER, "closer": CLOSER}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def order(k: strips.Mark, files: Sequence[strips.ImageFile], most: int) -> int:
    """What the numbers of two files of one name say of their places along the strip: 1 if the one
    that starts further down comes 1 to ``most`` numbers after the other, -1 if it comes as much
    before, 0 if neither."""
    a, b = files[k.a], files[k.b]
    after = strips.number(b.path) - strips.number(a.path)
    if a.name != b.name or not 0 < abs(after) <= most:
        return 0
    return int(np.sign(k.rows * after))


def along_x_sdd(k: strips.Mark, files: Sequence[strips.ImageFile]) -> bool:
    """Whether two photographs of X-SDD are as far apart as two that follow each other
    (:data:`FOLLOWS`). The print of a roll comes back at any place, and says nothing of this."""
    return abs(k.rows) >= FOLLOWS and files[k.a].name not in strips.X_SDD.one_print


def along_cr7_det(k: strips.Mark, heights: Sequence[int]) -> bool:
    """The same for CR7-DET (:data:`EVERY`). ``heights``: the number of real rows of each file."""
    return heights[k.a] == heights[k.b] == BAND and EVERY[0] <= abs(k.rows) <= EVERY[1]


def next_in_x_sdd(k: strips.Mark, files: Sequence[strips.ImageFile]) -> bool:
    """Whether the second photograph of a pair is one that follows the first: it is as far down the
    strip, and its number says so."""
    return along_x_sdd(k, files) and order(k, files, NEXT) == 1


def next_in_cr7_det(k: strips.Mark, files: Sequence[strips.ImageFile], heights: Sequence[int]
                    ) -> bool:
    """The same for CR7-DET, where the place is enough from a lead of :data:`CLOSE` on."""
    return along_cr7_det(k, heights) and (k.lead >= CLOSE or order(k, files, LATER) == 1)


def numbered(along: Sequence[strips.Mark], files: Sequence[strips.ImageFile], most: int,
             levels: Sequence[int]) -> Dict:
    """The pairs that are as far apart as two photographs that follow each other are, from each lead
    on: how many bear numbers that say so (:func:`order`), and how many the contrary."""
    says = [(k.lead, order(k, files, most)) for k in along]
    return {str(level): {which: sum(lead >= level and way == sign for lead, way in says)
                         for which, sign in (("later", 1), ("earlier", -1))} for level in levels}


def marks_of(found: Sequence[strips.Mark], next_to: Rule) -> List[strips.Mark]:
    """The pairs that show one mark, of those that were found."""
    return [k for k in found if k.lead >= strips.LEAD or next_to(k)]


def one_mark(strip_set: strips.StripSet, files: Sequence[strips.ImageFile],
             marks: Sequence[strips.Mark], next_to: Rule, together: Sequence[int] = ()
             ) -> Tuple[np.ndarray, Dict]:
    """The group of each file, and the counts of the marks. ``together``: files of one group,
    whatever their marks."""
    group = strips.group_of(files, marks, strip_set.one_print, together)
    n, sizes = len(files), np.unique(group, return_counts=True)[1]
    after = [k for k in marks if next_to(k)]
    rows, aside = sorted(abs(k.rows) for k in after), sorted(abs(k.columns) for k in after)
    return group, {
        "pairs_compared": n * (n - 1) // 2, "pairs_with_one_mark": len(marks),
        "under_two_names": sum(files[k.a].name != files[k.b].name for k in marks),
        "groups_by_marks": len(set(strips.joined(n, marks).tolist())), "groups": len(sizes),
        "files_in_a_group_of_several": int(sizes[sizes > 1].sum()),
        "files_seen_again_in_a_split_by_file": seen_again(n, marks),
        "photographs_that_follow_each_other": {
            "pairs": len(after),
            "under_the_lead_of_a_mark": sum(k.lead < strips.LEAD for k in after),
            **({"rows_on": {"least": rows[0], "most": rows[-1]},
                "columns_aside": {"median": aside[len(aside) // 2], "most": aside[-1]}}
               if after else {})}}


def beside_chance(strip_set: strips.StripSet, files: Sequence[strips.ImageFile],
                  images: Sequence[np.ndarray], found: Sequence[strips.Mark], piece: np.ndarray,
                  next_to: Rule, least: float) -> Dict:
    """How sure the lead of a mark is. The pairs of files that share no pixel (they are of two
    pieces), from each of :data:`LEVELS` on, beside those that turned copies of the images give,
    where chance alone decides: two files of one of the :data:`TOOLS`, and the others. Of these, by
    name, the pairs of one name, from :data:`CLOSE` on, that do not follow each other. And the
    pairs, of any name, that would be photographs that follow each other. The search begins at
    ``least``, for the copies as for the images.

    A turned copy says nothing of a pattern that a camera leaves in all its photographs. It would be
    at the same rows of two of them: the others that show one mark there are counted."""
    tools, names = TOOLS[strip_set.key], [f.name for f in files]
    pairs: Dict[str, Dict] = {kind: {str(level): {} for level in LEVELS}
                              for kind in (*tools, "the_others")}
    strongest, after, by_name, same_rows = {}, {}, {}, 0
    for of, turned in {"images": None, **TURNED}.items():
        leads = defaultdict(list)
        apart = [k for k in (strips.same_marks(images, least, names, turned) if turned else found)
                 if piece[k.a] != piece[k.b]]
        for k in apart:
            name = names[k.a]
            kind = name if name in tools and name == names[k.b] else "the_others"
            leads[kind].append(k.lead)
            same_rows += (not turned and kind == "the_others" and k.lead >= strips.LEAD
                          and abs(k.rows) <= 2)
        after[of] = sum(map(next_to, apart))
        by_name[of] = dict(sorted(Counter(
            names[k.a] for k in apart if k.lead >= CLOSE and not next_to(k)
            and names[k.a] == names[k.b] and names[k.a] not in tools).items()))
        for kind, by_level in pairs.items():
            for level in LEVELS:
                by_level[str(level)][of] = sum(lead >= level for lead in leads[kind])
        if turned:
            strongest[of] = round(max(leads["the_others"], default=0.0), 1)
    sizes = np.unique(piece, return_counts=True)[1]
    return {"pairs_compared": len(files) * (len(files) - 1) // 2
            - int((sizes * (sizes - 1) // 2).sum()),
            "strongest_of_the_others": strongest, "pairs_from": pairs,
            "the_others_of_one_name_that_do_not_follow_each_other": by_name,
            "the_others_with_one_mark_at_the_same_rows": same_rows,
            "photographs_that_follow_each_other": after}


def seen_again(n: int, pairs: Sequence, test: float = 0.2) -> float:
    """Split ``n`` files at random, ``test`` of them on the test side: the share of the test files
    that make one of ``pairs`` with a file of the other side, on average over every such split."""
    beside: Dict[int, set] = defaultdict(set)
    for k in pairs:
        beside[k.a].add(k.b)
        beside[k.b].add(k.a)
    chosen = round(test * n)
    alone = [np.prod([(chosen - 1 - i) / (n - 1 - i) for i in range(len(of))])
             for of in beside.values()]                       # all its pairs on the test side
    return float(sum(1 - p for p in alone) / n)


def audit_x_sdd(files: Sequence[strips.ImageFile]) -> Tuple[List[Dict], Dict]:
    """The rows of the set's list, and its counts."""
    grey = [strips.read_grey(f.path) for f in files]
    ((usual, _),) = Counter(g.shape for g in grey).most_common(1)
    found = strips.same_marks(grey, CLOSE, [f.name for f in files])
    next_to = partial(next_in_x_sdd, files=files)
    marks = marks_of(found, next_to)
    group, counts = one_mark(strips.X_SDD, files, marks, next_to)
    counts["photographs_that_follow_each_other"]["numbered"] = numbered(
        [k for k in found if along_x_sdd(k, files)], files, NEXT, [CLOSE])
    alone = strips.joined(len(files), marks)
    links = strips.of_one_photograph(strips.same_pixels(grey, marks), [True] * len(files))
    copies = {(k.a, k.b) for k in links if np.array_equal(grey[k.a], grey[k.b])}
    known, roll = {(k.a, k.b) for k in links}, strips.X_SDD.one_print
    left = [k for k in marks if (k.a, k.b) not in known and not next_to(k)
            and not files[k.a].name == files[k.b].name in roll]
    # one place photographed twice, or a texture that comes back, which agrees less
    counts["the_others"] = {"pairs": len(left), "of_one_place": len(
        strips.same_pixels(grey, left, near=np.inf))}
    rows = [{"file": f.file, "sha256": sha256(f.path), "name": f.name,
             "height": g.shape[0], "width": g.shape[1], "group": files[group[i]].file}
            for i, (f, g) in enumerate(zip(files, grey))]
    names = {}
    for name in sorted({f.name for f in files}):
        at = [i for i, f in enumerate(files) if f.name == name]
        mine = [k for k in marks if files[k.a].name == files[k.b].name == name]
        sizes = Counter(alone[at].tolist())
        names[name] = {
            "images": len(at), "png": sum(files[i].path.suffix == ".png" for i in at),
            "pairs_with_one_mark": len(mine),
            "copies": sum((k.a, k.b) in copies for k in mine),
            "windows_of_one_photograph": sum(
                files[k.a].name == name and (k.a, k.b) not in copies for k in links),
            # the print of a roll comes back at any row: nothing tells them apart there
            "photographs_that_follow_each_other": None if name in roll else sum(map(next_to, mine)),
            "groups_by_marks": len(sizes), "largest_group": max(sizes.values()),
            "images_in_a_group_of_several": sum(n for n in sizes.values() if n > 1)}
    return rows, {
        "names": names, "size": list(usual),
        "files_of_another_size": {r["file"]: [r["height"], r["width"]] for r in rows
                                  if (r["height"], r["width"]) != usual},
        "one_mark": counts,
        "beside_chance": beside_chance(strips.X_SDD, files, grey, found,
                                       strips.joined(len(files), links), next_to, CLOSE),
        "next_photograph": next_photograph(
            [f for f, g in zip(files, grey) if g.shape == usual],
            [g for g in grey if g.shape == usual])}


def next_photograph(files: Sequence[strips.ImageFile], grey: Sequence[np.ndarray],
                    moved: int = 104, aside: Sequence[int] = (0, 48, 80)) -> Dict:
    """Would photographs that follow each other have been missed? After each image a next one is
    made, ``moved`` rows further on and some columns ``aside``: the image where the two overlap,
    another one of its name elsewhere, coded as the set's JPEG files are. How many of these pairs
    are found there with the lead of a mark, and with that from which two photographs are linked
    when their numbers follow."""
    from PIL import Image

    first, end = {}, {}
    for i, f in enumerate(files):
        first.setdefault(f.name, i)
        end[f.name] = i + 1
    coding = next(coding_of(f.path) for f in files if f.path.suffix != ".png")
    found = {columns: {"found": 0, "found_if_the_numbers_follow": 0} for columns in aside}
    for i, f in enumerate(files):
        n = end[f.name] - first[f.name]
        other = grey[first[f.name] + (i - first[f.name] + n // 2) % n]
        for columns, count in found.items():
            made = np.array(other)
            made[:len(made) - moved, :made.shape[1] - columns] = grey[i][moved:, columns:]
            coded = io.BytesIO()
            Image.fromarray(np.stack([made] * 3, axis=2)).save(coded, "JPEG", **coding)
            pair = [grey[i], strips.read_grey(coded)]
            for k in strips.same_marks(pair, CLOSE):
                there = max(abs(k.rows - moved), abs(k.columns - columns)) <= 2
                count["found"] += there and k.lead >= strips.LEAD
                count["found_if_the_numbers_follow"] += there
    return {"rows_in_common": len(grey[0]) - moved, "images": len(files),
            "by_columns_aside": {str(columns): count for columns, count in found.items()}}


def coding_of(path: Path) -> Dict:
    """What a JPEG file was coded with, for another to be coded alike."""
    from PIL import Image, JpegImagePlugin

    with Image.open(path) as image:
        return {"qtables": image.quantization, "subsampling": JpegImagePlugin.get_sampling(image)}


def _shifts(links: Sequence[strips.Link]) -> Dict:
    """How the windows were moved, and how sure the links are. The shifts that are no multiple of
    4 pixels are the control: nothing in the search tells them from the others."""
    moves = Counter((abs(k.rows), abs(k.columns)) for k in links)
    return {"pairs": len(links), "same_image": moves[0, 0],
            "moved_by_multiples_of_4": sum(n for (r, c), n in moves.items()
                                           if (r, c) != (0, 0) and r % 4 == c % 4 == 0),
            "moved_otherwise": sum(n for (r, c), n in moves.items() if r % 4 or c % 4),
            "commonest_moves": [[r, c, n] for (r, c), n in sorted(
                moves.items(), key=lambda t: (-t[1], t[0])) if (r, c) != (0, 0)][:6],
            "weakest_correlation": min((k.alike for k in links), default=None),
            "largest_gap": max((k.gap for k in links), default=None)}


def audit_cr7_det(files: Sequence[strips.ImageFile]) -> Tuple[List[Dict], Dict]:
    """The rows of the set's list, and its counts."""
    grey = [strips.read_grey(f.path) for f in files]
    rows = [strips.real_rows(g) for g in grey]
    real = [g[first:end] for g, (first, end) in zip(grey, rows)]
    mirrored, heights = [r != WHOLE for r in rows], [len(r) for r in real]
    found = strips.same_marks(real, CLOSER, [f.name for f in files])
    next_to = partial(next_in_cr7_det, files=files, heights=heights)
    marks = marks_of(found, next_to)
    # a mirrored file holds the rows of its photograph from the first one on
    links = strips.of_one_photograph(strips.same_pixels(real, marks), mirrored)
    piece = strips.joined(len(files), links)
    members = defaultdict(list)
    for i, k in enumerate(piece):
        members[int(k)].append(i)
    place = {i: p for of in members.values() for i, p in strips.places(links, of).items()}
    read, in_one_file, by_chance = with_scratches(real, piece, place)
    of_scratches = read | {int(piece[i]) for i, f in enumerate(files)
                           if f.path.stem in strips.CR7_DET.scratched}
    scratched = [i for i, k in enumerate(piece) if k in of_scratches]
    group, counts = one_mark(strips.CR7_DET, files, marks, next_to, scratched)
    counts["photographs_that_follow_each_other"].update({
        "by_rows": {str(rows): n for rows, n in sorted(Counter(
            abs(k.rows) for k in marks if next_to(k)).items())},
        "numbered": numbered([k for k in found if along_cr7_det(k, heights)], files, LATER,
                             [CLOSE, CLOSER])})
    drawn = [strips.read_boxes(label_of(f)) for f in files]
    boxes = [strips.on_real_rows(of, r) for of, r in zip(drawn, rows)]
    listed = [{"file": f.file, "sha256": sha256(f.path), "name": f.name,
               "first_real_row": rows[i][0], "real_rows": heights[i],
               "piece": files[piece[i]].path.stem, "row_in_piece": place[i][0],
               "column_in_piece": place[i][1], "group": files[group[i]].path.stem,
               "columns_beyond_strip": strips.beyond_strip(real[i]), "boxes": len(boxes[i])}
              for i, f in enumerate(files)]
    alone, again = strips.joined(len(files), marks), [k for k in marks if piece[k.a] != piece[k.b]]
    names = {}
    for name in sorted({f.name for f in files}):
        at = [i for i, f in enumerate(files) if f.name == name]
        mine = [[b for b in kept if b.name == name] for kept in boxes]
        names[name] = {
            "files": len(at), "mirrored": sum(mirrored[i] for i in at),
            "pieces": len(set(piece[at].tolist())), "groups_by_marks": len(set(alone[at].tolist())),
            "reach_beyond_the_strip": sum(listed[i]["columns_beyond_strip"] > 0 for i in at),
            "photographs_that_follow_each_other": sum(
                next_to(k) and files[k.a].name == files[k.b].name == name for k in marks),
            "boxes": sum(b.name == name for kept in drawn for b in kept),
            "boxes_on_real_rows": sum(map(len, mine)),
            "defects": strips.count_defects(links, mine, heights)}
    best = [float(strips.mirrors(g)[1].max()) for g in grey]
    return listed, {
        "names": names,
        "real_rows": {f"{first} to {end - 1}": n for (first, end), n in
                      sorted(Counter(rows).items())},
        "mirror": {"weakest_of_the_mirrored": min(v for v, m in zip(best, mirrored) if m),
                   "strongest_of_the_others": max(v for v, m in zip(best, mirrored) if not m)},
        "one_mark": {**counts, "between_two_pieces": {
            "pairs": len(again),
            "pairs_of_pieces": len({frozenset(piece[[k.a, k.b]].tolist()) for k in again}),
            "by_name": dict(sorted(Counter(files[k.a].name for k in again
                                           if files[k.a].name == files[k.b].name).items()))}},
        "long_scratches": {
            "pieces": len(of_scratches), "by_eye_alone": len(of_scratches) - len(read),
            "both_in_one_file": in_one_file, "pieces_at_other_distances": by_chance,
            "files": dict(sorted(Counter(files[i].name for i in scratched).items())),
            "groups_without_them": len(set(strips.group_of(
                files, marks, strips.CR7_DET.one_print)[scratched].tolist())),
            "defects_of_linear": strips.count_defects(
                links, [[b for b in kept if b.name == "linear"] if k in of_scratches else []
                        for k, kept in zip(piece, boxes)], heights)},
        "beside_chance": beside_chance(strips.CR7_DET, files, real, found, piece, next_to, CLOSER),
        "same_pixels": {kind: _shifts([k for k in links
                                       if (mirrored[k.a] and mirrored[k.b]) == is_so])
                        for kind, is_so in (("mirrored", True), ("others", False))},
        "cut_again": cut_again(files, rows),
        "pieces": {
            "all": len(members),
            "files_seen_again_in_a_split_by_file": seen_again(len(files), links),
            "files_in_a_piece_of_several": sum(len(m) for m in members.values() if len(m) > 1),
            "by_files": {str(k): n for k, n in
                         sorted(Counter(map(len, members.values())).items())},
            "under_several_names": several_names(files, piece)},
        "pixels": {
            "real": sum(heights) / (len(files) * strips.SIDE),
            "distinct_of_the_real": sum(
                shown([place[i] for i in m], [heights[i] for i in m]) for m in members.values()
            ) / (sum(heights) * strips.SIDE)},
        "boxes": {
            "in_the_files": sum(map(len, drawn)), "on_real_rows": sum(map(len, boxes)),
            "of_another_name_than_the_file": sum(
                b.name != f.name for f, of in zip(files, drawn) for b in of),
            "files_with_a_box_of_another_name": sum(
                any(b.name != f.name for b in of) for f, of in zip(files, drawn)),
            "defects": strips.count_defects(links, boxes, heights),
            "defects_at_another_overlap": {
                name: strips.count_defects(links, boxes, heights, level)
                for name, level in (("any", 1e-9), ("0.7", 0.7))},
            **cut_boxes(boxes, heights)},
        "drawn_twice": drawn_twice(links, boxes, heights)}


def with_scratches(real: Sequence[np.ndarray], piece: Sequence[int],
                   place: Mapping[int, Tuple[int, int]]) -> Tuple[Set[int], int, float]:
    """The pieces that show two of the known scratches of CR7-DET, in one of their files or each in
    another one, by its column in the piece; how many show both in one file; and how many pieces
    would by chance, at other distances (:data:`MOVED`), on average. A slant is told on photographs
    of :data:`BAND` rows. The slants grow from left to right along a photograph: in a copy turned
    upside down they fall, and it would say nothing of chance."""
    known, inside = strips.CR7_DET.scratches, defaultdict(list)
    lines = {i: strips.long_lines(image) for i, image in enumerate(real) if len(image) == BAND}
    for i, of in lines.items():
        inside[int(piece[i])] += [(place[i][1] + column, slant) for column, slant in of]

    def showing(two: Sequence[Tuple[float, float]]) -> Set[int]:
        return {k for k, of in inside.items() if strips.show_two(sorted(of), two)}

    pairs, by_chance = [(y - x, s, t) for (x, s), (y, t) in combinations(known, 2)], 0.0
    for apart, s, t in pairs:
        others = [apart + way * by for way in (-1, 1) for by in MOVED if all(
            abs(apart + way * by - other) >= min(MOVED) for other, _, _ in pairs)]
        by_chance += np.mean([len(showing([(0, s), (other, t)])) for other in others])
    in_one_file = {int(piece[i]) for i, of in lines.items() if strips.show_two(of, known)}
    return showing(known), len(in_one_file), float(by_chance)


def cut_boxes(boxes: Sequence[Sequence[strips.Box]], heights: Sequence[int], near: float = 2.0
              ) -> Dict:
    """The boxes on the real rows that come within ``near`` pixels of an edge of what the file
    shows: it has cut the defect, and says nothing of its size."""
    sides = [(b.x0 <= near or b.x1 >= strips.SIDE - near, b.y0 <= near or b.y1 >= height - near)
             for of, height in zip(boxes, heights) for b in of]
    return {"cut_at_the_left_or_the_right": sum(side for side, _ in sides),
            "cut_at_the_first_or_the_last_real_row": sum(row for _, row in sides),
            "cut": sum(side or row for side, row in sides)}


def label_of(file: strips.ImageFile) -> Path:
    """The label file of an image of CR7-DET."""
    return file.path.parents[1] / "label" / f"{file.path.stem}.txt"


def several_names(files: Sequence[strips.ImageFile], label: np.ndarray) -> List[List[str]]:
    """The pieces that are filed under two names or more: their files."""
    members = defaultdict(list)
    for f, k in zip(files, label.tolist()):
        members[k].append(f)
    return sorted([f.path.stem for f in of] for of in members.values()
                  if len({f.name for f in of}) > 1)


def cut_again(files: Sequence[strips.ImageFile], rows: Sequence[Tuple[int, int]]) -> Dict:
    """Would a pair have been missed? Two windows are cut from each file, 100 columns apart and off
    the 8 x 8 blocks of its coding, each is coded as the file was, and they are searched as two
    files of one name are: how many are found to show the same pixels, of those that show strip
    there."""
    from PIL import Image

    values, missed, empty = [], {}, 0
    for f, (first, end) in zip(files, rows):
        with Image.open(f.path) as image:
            pixels = np.asarray(image)
        coding, windows = coding_of(f.path), []
        for start in (2, 102):
            coded = io.BytesIO()
            Image.fromarray(pixels[:, start:start + 296]).save(coded, "JPEG", **coding)
            windows.append(strips.read_grey(coded)[first:end])
        there = int((~strips.dark_columns(strips.shared(*windows, 0, 100)[0])).sum())
        links = strips.same_pixels(windows, strips.same_marks(windows, strips.LEAD))
        if any((k.rows, k.columns) == (0, 100) for k in links):
            values.append(links[0].alike)
        elif there:
            missed[f.path.stem] = there
        else:
            empty += 1
    return {"files": len(values) + len(missed), "without_strip_there": empty, "found": len(values),
            "weakest_correlation": min(values),
            "columns_of_strip_in_common_of_the_others": dict(sorted(missed.items()))}


def shown(places: Sequence[Tuple[int, int]], heights: Sequence[int]) -> int:
    """The pixels that windows of these numbers of real rows show at these places, each counted
    once."""
    seen = np.zeros((max(p[0] + h for p, h in zip(places, heights)),
                     max(p[1] for p in places) + strips.SIDE), dtype=bool)
    for (row, column), height in zip(places, heights):
        seen[row:row + height, column:column + strips.SIDE] = True
    return int(seen.sum())


def drawn_twice(links: Sequence[strips.Link], boxes: Sequence[Sequence[strips.Box]],
                heights: Sequence[int]) -> Dict:
    """The pixels that two files share were annotated in each: how often do the two agree? Of the
    boxes that either file has there, the share that the other has too, with an intersection over
    union of 0.5 or more and with any at all, whatever the name; the same for the boxes that lie
    wholly inside the shared pixels; and how often two boxes of one place bear one name. A box
    counts once for each pair of files that shows it."""
    found: Dict[str, Counter] = {"all": Counter(), "wholly_inside": Counter()}
    named, distinct = Counter(), set()
    for link in links:
        a, b = strips.on_shared_pixels(link, boxes, heights)
        distinct |= {(file, s.at) for file, side in ((link.a, a), (link.b, b)) for s in side}
        pairs = strips.matched([s.box for s in a], [s.box for s in b], level=1e-9)
        for i, j in pairs:
            close = strips.overlap(a[i].box, b[j].box) >= strips.SAME_BOX
            named["pairs"] += close
            named["one_name"] += close and a[i].box.name == b[j].box.name
            for key in ("all", "wholly_inside")[:1 + (a[i].whole and b[j].whole)]:
                for s in (a[i], b[j]):
                    found[key][s.box.name, "close" if close else "touching"] += 1
        for side, used in ((a, {i for i, _ in pairs}), (b, {j for _, j in pairs})):
            for n, s in enumerate(side):
                if n not in used:
                    for key in ("all", "wholly_inside")[:1 + s.whole]:
                        found[key][s.box.name, "alone"] += 1

    def share(of: Counter, name=None) -> Dict:
        count = {how: sum(n for (named, h), n in of.items() if h == how and name in (None, named))
                 for how in ("close", "touching", "alone")}
        total = sum(count.values())
        return {"boxes": total, "drawn_in_both": count["close"] / max(total, 1),
                "drawn_in_both_at_all": (count["close"] + count["touching"]) / max(total, 1)}

    return {"pairs_of_files": len(links), "distinct_boxes": len(distinct), **named,
            **{key: {**share(of), "by_name": {name: share(of, name)
                                              for name in sorted({name for name, _ in of})}}
               for key, of in found.items()}}


def as_csv(rows: Sequence[Mapping]) -> bytes:
    out = io.StringIO()
    writer = csv.DictWriter(out, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode("utf-8")


def rounded(value):
    if isinstance(value, Mapping):
        return {k: rounded(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [rounded(v) for v in value]
    return round(value, 3) if isinstance(value, float) else value


def read_with() -> Dict[str, str]:
    """The libraries that read the images and compare them, with their versions."""
    from PIL import features

    return {**{name: metadata.version(name) for name in ("numpy", "scipy", "pillow")},
            "libjpeg": features.version("libjpeg_turbo") or features.version("jpg")}


def ready(folders: Mapping[str, object], check: bool
          ) -> Iterator[Tuple[strips.StripSet, List[strips.ImageFile]]]:
    """Each set with its files. What is missing is said here, before any long search: with
    ``check``, a set that is not there is passed over if the other one is."""
    missing = []
    for strip_set in (strips.X_SDD, strips.CR7_DET):
        try:
            files = strips.list_images(strip_set, folders.get(strip_set.key))
        except FileNotFoundError as exc:
            missing.append(str(exc))
            continue
        if strip_set is strips.CR7_DET:
            for f in files:
                strips.read_boxes(label_of(f))
        yield strip_set, files
    if len(missing) > check:
        raise FileNotFoundError("; ".join(missing))
    for what in missing:
        print("not checked:", what)


def build(sets: Sequence[Tuple[strips.StripSet, List[strips.ImageFile]]]
          ) -> Tuple[Dict[Path, bytes], Dict]:
    """The bytes of each set's list, by its path, and the summary."""
    lists: Dict[Path, bytes] = {}
    summary = {"what": "the files of two public sets of strip images: no model, no score",
               "rules": rules(), "sets": {}}
    for strip_set, files in sets:
        audit = audit_x_sdd if strip_set is strips.X_SDD else audit_cr7_det
        rows, counts = audit(files)
        path = MANIFESTS / f"{strip_set.key}.csv"
        lists[path] = as_csv(rows)
        of = asdict(strip_set)
        summary["sets"][strip_set.key] = {
            **{k: of[k] for k in ("title", "product", "source", "licence", "archive_sha256",
                                  "images", "one_print", "scratches", "scratched")},
            "list": path.relative_to(HERE).as_posix(),
            "list_sha256": hashlib.sha256(lists[path]).hexdigest(), **rounded(counts)}
    summary["read_with"] = read_with()
    return lists, json.loads(json.dumps(summary))


def differences(tracked: object, now: object, at: str = "") -> List[str]:
    """Where two summaries differ, with what is tracked and what the images give."""
    if isinstance(tracked, Mapping) and isinstance(now, Mapping):
        return [line for key in dict.fromkeys([*tracked, *now]) for line in differences(
            tracked.get(key), now.get(key), f"{at}/{key}")]
    return [] if tracked == now else [f"{at[1:]}: {tracked} is tracked, the images give {now}"]


def check(lists: Mapping[Path, bytes], summary: Mapping) -> List[str]:
    """What is tracked and differs from what the images give. A set that was not read is left out.
    The versions of the libraries are given if there is a difference, which they may explain."""
    out = [f"{path.name}: another list" for path, data in lists.items()
           if not path.exists() or path.read_bytes() != data]
    tracked = json.loads(SUMMARY.read_text("utf-8")) if SUMMARY.exists() else {}
    tracked["sets"] = {k: of for k, of in tracked.get("sets", {}).items() if k in summary["sets"]}
    out += differences(*({k: of.get(k) for k in ("what", "rules", "sets")}
                         for of in (tracked, summary)))
    return out + (out and differences(*({"read_with": of.get("read_with")}
                                        for of in (tracked, summary))))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--x-sdd", dest="x_sdd", default=None, help=strips.X_SDD.layout)
    parser.add_argument("--cr7-det", dest="cr7_det", default=None, help=strips.CR7_DET.layout)
    parser.add_argument("--check", action="store_true", help="compare, and write nothing")
    args = parser.parse_args(argv)
    try:
        sets = list(ready({"x_sdd": args.x_sdd, "cr7_det": args.cr7_det}, args.check))
    except (FileNotFoundError, ValueError) as exc:
        sys.exit(str(exc))
    lists, summary = build(sets)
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
