"""Would the images that other public sets hold under a defect's name have named this defect, for a
line that has never labelled it? (``docs/protocols/h10-outside-names.md``)

    python experiments/strips/run_outside_names.py --units     # writes the list of the units
    python experiments/strips/run_outside_names.py --shared    # photographs that two sets share
    python experiments/strips/run_outside_names.py --pilot     # invented vectors: no image is read
    python experiments/strips/run_outside_names.py --check     # the units and their files: no model
    python experiments/strips/run_outside_names.py             # the run, once the plan is pushed

Three sets take part: NEU-DET, X-SDD and CR7-DET. In each of the :data:`CELLS`, one of the two strip
sets is the line, one of its defects is the one that the line has never labelled, and other sets
hold images under its name. A unit is one image of a group of the lists that say which images show
one steel or one mark (``steeldefect_perception/manifest/``): ``--units`` picks them, and the four
other commands read the list that it writes. The pilot and the run leave out the units that
``--shared`` found in two sets. The run embeds the others with the loop's backbone.

What a head is, how the line is cut and what is measured is in
:mod:`steeldefect_perception.outside`; the invented vectors are those of
:mod:`steeldefect_perception.invented`.
"""
from __future__ import annotations

import argparse
import csv
import functools
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from importlib import metadata
from itertools import combinations
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, NamedTuple, Sequence, Tuple

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"          # read when the libraries load, here and in each process

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(HERE), str(HERE / "experiments" / "neu"), str(HERE / "experiments" / "strips")]

import registered_run as registered  # noqa: E402
from registered_run import Stop  # noqa: E402
from run_strip_audit import as_csv, read_with, rounded  # noqa: E402
from steeldefect_perception import invented, outside, photographs, strips  # noqa: E402
from steeldefect_perception.outside import D, NO_LABEL, OUTSIDE, OWN, Units  # noqa: E402
from steeldefect_simulator.neardup import groups  # noqa: E402

LISTS = "steeldefect_perception/manifest"
UNITS = f"{LISTS}/outside_units.csv"
SPLIT = "steeldefect_simulator/manifest/neu_images.csv"
SUMMARY = "results/strips/outputs_outside_names_summary.json"
PILOT = "results/strips/outputs_outside_names_pilot_summary.json"
SHARED = "results/strips/outputs_outside_names_shared_summary.json"
NEU, X_SDD, CR7_DET = "neu_det", strips.X_SDD.key, strips.CR7_DET.key
NEU_ROOT = HERE / "steeldefect_ssl" / "data" / "neu_det" / "raw"
#: The images of these names show the print of a roll or of a tool, a hole, or a scale that its
#: authors describe as damage: they are used nowhere.
LEFT_OUT = {NEU: (), X_SDD: ("finishing roll printing", "oxide scale of plate system"),
            CR7_DET: ("dents", "punching")}


class Cell(NamedTuple):
    """A line, the defect that it has never labelled, and its name in the other sets."""
    line: str
    unseen: str
    others: Mapping[str, str]

    def called(self, of: str, name: str) -> str:
        """A name of a set, or :data:`outside.D` if it is that of the unseen defect."""
        return D if name == {**self.others, self.line: self.unseen}[of] else name


#: Every name that a strip set has in common with another set, seen from this strip set.
CELLS = (Cell(X_SDD, "oxide scale of temperature system", {NEU: "rolled-in_scale"}),
         Cell(X_SDD, "surface scratch", {NEU: "scratches", CR7_DET: "linear"}),
         Cell(X_SDD, "slag inclusion", {NEU: "inclusion", CR7_DET: "inclusions"}),
         Cell(CR7_DET, "linear", {NEU: "scratches", X_SDD: "surface scratch"}),
         Cell(CR7_DET, "inclusions", {NEU: "inclusion", X_SDD: "slag inclusion"}),
         Cell(CR7_DET, "pits", {NEU: "pitted_surface"}))
#: Ten photographs of X-SDD whose numbers follow each other may be of one coil.
TEN = 10
#: What is taken in a file of CR7-DET: its real rows, and WINDOW columns. It is a square of steel if
#: the punched holes of the set are round.
ROWS, WINDOW = 128, 248
#: The fewest blocks of the unseen defect in a half: what the surface scratches of X-SDD leave.
FEWEST = 4

#: The seed, the cuts of a line, the repetitions of the whole procedure, and those that a task does.
SEED, CUTS, REPETITIONS, BLOCK = 2026, 10, 1000, 25
#: The bar of the primary reading. How often an interval must hold the truth: the primary readings
#: share an error of 5% between the cells, and each of the others is taken by itself. The pilot
#: finds how many SDs this takes.
BAR, PRIMARY, SECONDARY = 0.50, 1 - 0.05 / len(CELLS), 0.95
#: From this AUROC on, the images that a head taught from outside may have seen are looked at: the
#: PAIRS of the unseen defect and of an outside image whose vectors are the nearest.
TOO_GOOD, PAIRS = 0.995, 20
#: The search for photographs that two sets share: the leads that are counted, a pair being listed
#: from the first; and the side to which whole images are reduced, for those that a set would have
#: taken from another at another size.
LEADS, REDUCED = (100.0, 150.0, 200.0), 32
#: The pilot: how far apart the defects lie, what the name carries from a set to another, and if the
#: kinds of the defect are the same too; then the worlds of each, an even number, the repetitions in
#: one, and the new lines that give the truth there.
SETTINGS = tuple((apart, carried, same) for apart in invented.APART for carried, same in (
    (0.0, False), (0.5, False), (1.0, False), (1.0, True)))
WORLDS, PILOT_REPETITIONS, NEW_LINES = 20, 60, 20
#: The worlds, for each cell and distance, that show whether a set is seen in a frame of its own.
FRAMES = 400
#: Where the truth of the primary reading must lie for its interval to be judged: nearer to 0 or 1,
#: every repetition may give the same share, and the interval has no width.
MIDDLE = (0.10, 0.90)
#: What the pilot must show for the run to start. In each cell: how many of their SDs the errors of
#: the share named, and those of what it adds to "no label", may be at the most, as their root mean
#: square; of the worlds where the share named lies FAR from the bar or farther, the least share
#: where it is said to lie on its side; and the least share of the intervals of each figure that
#: hold the truth.
ERRORS, FAR, TOLD, HELD = 2.5, 0.30, 0.90, 0.85
#: Where the name carries nothing: the most worlds that end with "load the outside images", as a
#: share of those of all the cells; and in each cell, where the AUROC lies on average when, besides,
#: every outside image teaches "the unseen defect".
LOADED, FRAME = 0.05, (0.45, 0.55)
LOCKED = ("numpy", "scipy", "scikit-learn", "pandas")
#: The libraries that read the images and compute their vectors: the run needs them too.
FOR_VECTORS = ("pillow", "torch", "timm")
PROCESSES = 6

PLAN = registered.Registration(
    protocol="docs/protocols/h10-outside-names.md", mark="\n## Results\n",
    code=("experiments/strips/run_outside_names.py", "experiments/strips/run_strip_audit.py",
          "experiments/neu/registered_run.py", "steeldefect_perception/outside.py",
          "steeldefect_perception/invented.py", "steeldefect_perception/strips.py",
          "steeldefect_perception/photographs.py", "steeldefect_perception/backbones.py",
          "steeldefect_perception/protocol.py",
          "steeldefect_monitoring/novelty.py", "steeldefect_simulator/neardup.py", SPLIT, UNITS,
          *(f"{LISTS}/{key}.csv" for key in (NEU, X_SDD, CR7_DET)), PILOT, SHARED,
          "requirements-lock.txt"))


# -- the summaries that are made before the run ----------------------------------------------------

def sha256_of(name: str) -> str:
    return registered.sha256_file(registered.path_of(name))


def digests() -> Dict[str, str]:
    """The SHA-256 of the code that the search, the pilot and the run have in common."""
    return {name: sha256_of(name) for name in PLAN.code if name.endswith(".py")}


def with_its_code(make: Callable[..., Dict[str, Any]]) -> Callable[..., Dict[str, Any]]:
    """The summary that ``make`` gives, with the SHA-256 of the code, which must be the same at the
    end."""
    @functools.wraps(make)
    def summary(*given) -> Dict[str, Any]:
        before = digests()
        found = make(*given)
        if digests() != before:
            raise Stop("the code changed on the way: what it gave is void")
        return {**found, "units_sha256": sha256_of(UNITS), "code": before}
    return summary


def made_for_these(name: str, what: str) -> Dict[str, Any]:
    """The summary of the search for shared photographs, or of the pilot: it must be there, and have
    been made by this code from the list of the units as it is."""
    path = Path(registered.path_of(name))
    if not path.exists():
        raise Stop(f"{name} is not there: {what} runs first")
    found = json.loads(path.read_text("utf-8"))
    if found["units_sha256"] != sha256_of(UNITS):
        raise Stop(f"{name} is that of other units")
    if found["code"] != digests():
        raise Stop(f"{name} is that of other code")
    return found


# -- the units -------------------------------------------------------------------------------------

class Unit(NamedTuple):
    """An image that stands for its group. The units of one ``block`` may come from one coil.
    ``column``: the first one of the window that is taken in a file of CR7-DET."""
    set: str
    name: str
    file: str
    block: str
    column: str = ""


def read_list(name: str) -> List[Dict[str, str]]:
    with open(registered.path_of(name), encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def first_of_each(rows: Iterable[Mapping[str, str]], key: str,
                  taken: Callable[[Mapping[str, str]], bool]) -> List[Mapping[str, str]]:
    """The first file that may be ``taken`` in each group of ``key``. A group of several names is
    left out."""
    names, first = defaultdict(set), {}
    for r in rows:
        names[r[key]].add(r["name"])
        if r[key] not in first and taken(r):
            first[r[key]] = r
    return [r for group, r in first.items() if len(names[group]) == 1]


def neu_units(rows: Sequence[Mapping[str, str]], split: Iterable[Mapping[str, str]]) -> List[Unit]:
    """An image of each group. Those that the simulator keeps for its test are left out."""
    test = {r["file"] for r in split if r["subset"] == "test"}
    return [Unit(NEU, r["name"], r["file"], r["group"])
            for r in first_of_each(rows, "group", lambda r: r["file"] not in test)]


def x_sdd_units(rows: Sequence[Mapping[str, str]]) -> List[Unit]:
    """A block is ten numbers of a name that follow each other, joined to ten others when a group
    has files among both."""
    def ten(r: Mapping[str, str]) -> Tuple[str, int]:
        return r["name"], strips.number(Path(r["file"])) // TEN

    first = {r["group"]: r for r in first_of_each(rows, "group", lambda r: True)}
    tens = {of: i for i, of in enumerate(sorted({ten(r) for r in rows}))}
    block = groups(len(tens), [(tens[ten(first[r["group"]])], tens[ten(r)])
                               for r in rows if r["group"] in first])
    named = {i: f"{name} {number * TEN}" for (name, number), i in tens.items()}
    return [Unit(X_SDD, r["name"], r["file"], named[int(block[tens[ten(r)]])])
            for r in first.values()]


def window(grey: np.ndarray, boxes: Sequence[strips.Box], name: str) -> int:
    """The first column of the window around the largest box, as if a detector had been right, and
    inside the strip. -1 if there is none: no box, or a box of another name than ``name``; or a
    strip narrower than the window, for the black beside it would tell the name."""
    strip = np.flatnonzero(~strips.dark_columns(grey))
    if {b.name for b in boxes} != {name} or not len(strip) or strip[-1] + 1 - strip[0] < WINDOW:
        return -1
    box = max(boxes, key=lambda b: (b.x1 - b.x0) * (b.y1 - b.y0))
    return int(np.clip(round((box.x0 + box.x1 - WINDOW) / 2), strip[0], strip[-1] + 1 - WINDOW))


def cr7_det_units(rows: Sequence[Mapping[str, str]], root: Path) -> List[Unit]:
    """The first file of each group that gives a window. A block is a group: the files of CR7-DET
    bear no number that says more."""
    columns = {}

    def taken(r: Mapping[str, str]) -> bool:
        if r["name"] in LEFT_OUT[CR7_DET] or int(r["real_rows"]) != ROWS:
            return False
        first = int(r["first_real_row"])
        boxes = strips.read_boxes(root / "label" / f"{Path(r['file']).stem}.txt")
        columns[r["file"]] = window(strips.read_grey(root / r["file"])[first:first + ROWS],
                                    strips.on_real_rows(boxes, (first, first + ROWS)), r["name"])
        return columns[r["file"]] >= 0

    return [Unit(CR7_DET, r["name"], r["file"], r["group"], str(columns[r["file"]]))
            for r in first_of_each(rows, "group", taken)]


def units_of(cr7_det: Path) -> List[Unit]:
    """The units of the three sets, from the lists. CR7-DET's need its images and its boxes."""
    found = [*neu_units(read_list(f"{LISTS}/{NEU}.csv"), read_list(SPLIT)),
             *x_sdd_units(read_list(f"{LISTS}/{X_SDD}.csv")),
             *cr7_det_units(read_list(f"{LISTS}/{CR7_DET}.csv"), cr7_det)]
    return [u for u in found if u.name not in LEFT_OUT[u.set]]


def counted(units: Sequence[Unit]) -> Dict[str, Dict[str, Dict[str, int]]]:
    """How many units and blocks there are of each name of each set."""
    n = Counter((u.set, u.name) for u in units)
    blocks = Counter((of, name) for of, name, _ in {(u.set, u.name, u.block) for u in units})
    return {of: {name: {"units": n[of, name], "blocks": blocks[of, name]}
                 for s, name in sorted(n) if s == of} for of in (NEU, X_SDD, CR7_DET)}


def enough_blocks(units: Sequence[Unit]) -> None:
    """A half of a line must hold :data:`FEWEST` blocks of the unseen defect."""
    count = counted(units)
    for cell in CELLS:
        found = count[cell.line][cell.unseen]["blocks"] // 2
        if found < FEWEST:
            raise Stop(f"{cell.unseen}: {found} blocks in a half, {FEWEST} are asked for")


def listed_units() -> List[Unit]:
    return [Unit(**r) for r in read_list(UNITS)]


def used_units() -> List[Unit]:
    """The units of the list, but for the two of each pair that the search found in two sets, with
    a lead of :data:`strips.LEAD` or more: the level at which the audit joins two files."""
    found = made_for_these(SHARED, "the search for shared photographs")["between"].values()
    both = {file for of in found for pair in of["listed"] if pair["lead"] >= strips.LEAD
            for file in pair["files"]}
    return [u for u in listed_units() if f"{u.set}: {u.file}" not in both]


# -- the images ------------------------------------------------------------------------------------

def check_files(units: Sequence[Unit], roots: Mapping[str, Path]) -> None:
    """The file of each unit must be there, with the bytes that its set's list gives."""
    digests = {(key, r["file"]): r["sha256"] for key in roots for r in read_list(
        f"{LISTS}/{key}.csv")}
    wrong = [f"{u.set}: {u.file}" for u in units if not (roots[u.set] / u.file).is_file()
             or registered.sha256_file(str(roots[u.set] / u.file)) != digests[u.set, u.file]]
    if wrong:
        raise Stop(f"{len(wrong)} files are not there, or not as published: {wrong[:3]}...")


def images_of(units: Sequence[Unit], roots: Mapping[str, Path]) -> List:
    """What the backbone reads of each unit: the whole image, or the window of a file of CR7-DET."""
    from PIL import Image

    first = {r["file"]: int(r["first_real_row"]) for r in read_list(f"{LISTS}/{CR7_DET}.csv")}
    out = []
    for u in units:
        grey = strips.read_grey(roots[u.set] / u.file)
        if u.set == CR7_DET:
            top, left = first[u.file], int(u.column)
            grey = grey[top:top + ROWS, left:left + WINDOW]
        out.append(Image.fromarray(grey))
    return out


# -- photographs that two sets share ---------------------------------------------------------------

def as_searched(units: Sequence[Unit], roots: Mapping[str, Path]) -> List[np.ndarray]:
    """What the search compares of each unit: the real rows of a file of CR7-DET, the whole image of
    the others. NEU-DET's are lifted, for they show steel everywhere, dark or not."""
    first = {r["file"]: int(r["first_real_row"]) for r in read_list(f"{LISTS}/{CR7_DET}.csv")}
    out = []
    for u in units:
        grey = strips.read_grey(roots[u.set] / u.file)
        if u.set == CR7_DET:
            grey = grey[first[u.file]:first[u.file] + ROWS]
        out.append(grey.astype(np.int16) + photographs.LIFT if u.set == NEU else grey)
    return out


def reduced(image: np.ndarray) -> np.ndarray:
    """A whole image at REDUCED x REDUCED pixels, without the means of its rows and columns, which
    hold its light, and at unit length."""
    from PIL import Image

    small = np.asarray(Image.fromarray(image.astype(np.float32)).resize(
        (REDUCED, REDUCED), Image.Resampling.BOX), dtype=np.float64)
    small = small - small.mean(axis=0) - small.mean(axis=1, keepdims=True) + small.mean()
    return small / np.linalg.norm(small)


def between(units: Sequence[Unit], images: Sequence[np.ndarray]) -> Dict[str, Any]:
    """What two sets have in common, at every second shift along the rows and the columns and under
    the eight symmetries of the square, the second image being the one that is turned. The names of
    the defects are not read."""
    marks = []
    for name, turned in photographs.SYMMETRIES.items():
        marks += [{"lead": round(k.lead, 1), "symmetry": name,
                   "files": [f"{units[i].set}: {units[i].file}" for i in (k.a, k.b)],
                   "rows": k.rows, "columns": k.columns}
                  for k in strips.same_marks(images, LEADS[0], [u.set for u in units], turned,
                                             across=True)]
    marks.sort(key=lambda k: (-k["lead"], k["files"]))
    count = Counter(u.set for u in units)
    return {"pairs": count.most_common()[0][1] * count.most_common()[1][1],
            "from": {f"{least:g}": sum(k["lead"] >= least for k in marks) for least in LEADS},
            "listed": marks}


def whole_images(units: Sequence[Unit], images: Sequence[np.ndarray]) -> Dict[str, Any]:
    """The two whole images of two sets that are the most alike, once reduced to one size."""
    of = {key: [i for i, u in enumerate(units) if u.set == key] for key in {u.set for u in units}}
    (a, first), (b, second) = sorted(of.items())
    small = np.stack([reduced(images[i]).ravel() for i in first])
    best = []
    for name, turned in photographs.SYMMETRIES.items():
        r = small @ np.stack([turned(reduced(images[i])).ravel() for i in second]).T
        i, j = np.unravel_index(r.argmax(), r.shape)
        best.append((float(r[i, j]), name, first[i], second[j]))
    r, name, i, j = max(best)
    return {"correlation": round(r, 3), "symmetry": name,
            "files": [f"{units[k].set}: {units[k].file}" for k in (i, j)]}


@with_its_code
def run_shared(roots: Mapping[str, Path]) -> Dict[str, Any]:
    """The signs that two of the three sets hold one photograph."""
    started, units = time.time(), listed_units()
    say = say_from(started)
    check_files(units, roots)
    images, found = as_searched(units, roots), {}
    for a, b in combinations((NEU, X_SDD, CR7_DET), 2):
        at = [i for i, u in enumerate(units) if u.set in (a, b)]
        of = [units[i] for i in at], [images[i] for i in at]
        found[f"{a} and {b}"] = between(*of)
        if CR7_DET not in (a, b):               # the two sets whose images are whole and square
            found[f"{a} and {b}"]["whole_images"] = whole_images(*of)
        say(f"{a} and {b} searched")
    return {"what": "photographs that two sets share: the names of the defects are not read",
            "units": counted(units), "between": found,
            "seconds": round(time.time() - started, 1), "read_with": read_with()}


# -- a cell ----------------------------------------------------------------------------------------

def blocks_of(cell: Cell, units: Sequence[Unit]) -> Dict[str, np.ndarray]:
    """The block of each unit of the line, by defect."""
    of = defaultdict(list)
    for u in units:
        if u.set == cell.line:
            of[cell.called(u.set, u.name)].append(u.block)
    return {name: np.unique(its, return_inverse=True)[1] for name, its in of.items()}


def given(cell: Cell, units: Sequence[Unit], vectors: np.ndarray) -> Tuple[Dict, Dict]:
    """The line and the outside sets of a cell, each of these seen from its usual defects."""
    of: Dict[str, Dict[str, List[int]]] = defaultdict(lambda: defaultdict(list))
    for i, u in enumerate(units):
        if u.set == cell.line or u.set in cell.others:
            of[u.set][cell.called(u.set, u.name)].append(i)
    blocks = blocks_of(cell, units)
    line = {name: Units(vectors[at], blocks[name]) for name, at in of[cell.line].items()}
    sets = {}
    for key in cell.others:
        its = {name: vectors[at] for name, at in of[key].items()}
        see = outside.seen_from([v for name, v in its.items() if name != D])
        sets[key] = {name: see(v) for name, v in its.items()}
    return line, sets


def mean_of(tables: Sequence[pd.DataFrame]) -> pd.DataFrame:
    return sum(tables) / len(tables)


def _rng(*keys: int) -> np.random.Generator:
    return np.random.default_rng([SEED, *keys])


_GIVEN: List[Any] = []


def give(what: Any) -> None:
    """What the tasks of this process work on."""
    _GIVEN[:] = [what]


def tasks() -> List[Tuple]:
    """The repetitions of each cell, by blocks, then its cuts."""
    return [*(("again", c, k) for c in range(len(CELLS)) for k in range(REPETITIONS // BLOCK)),
            *(("cut", c, k) for c in range(len(CELLS)) for k in range(CUTS))]


def do(task: Tuple) -> List[pd.DataFrame]:
    kind, c, k = task
    line, sets = _GIVEN[0][c]
    if kind == "cut":
        return [outside.one_cut(line, sets, _rng(c, 0, k), every=True)]
    return [outside.drawn_again(line, sets, _rng(c, 1, r)) for r in range(k * BLOCK,
                                                                         (k + 1) * BLOCK)]


# -- the readings ----------------------------------------------------------------------------------

#: The primary reading. The others bear the name of the rival of the outside head.
NAMED = "named"


def figures(table: pd.DataFrame) -> Dict[str, float]:
    """What is read in a table: the share of the unseen defect's units that the outside head names;
    then how much better it tells this defect apart than each rival, no label at all or a few labels
    of the line's own."""
    apart = table["told apart"]
    rivals = [NO_LABEL, *(head for head in table.index if head.startswith("own "))]
    return {NAMED: float(table.at[OUTSIDE, D]),
            **{rival: float(apart[OUTSIDE] - apart[rival]) for rival in rivals}}


def with_sd(once: pd.DataFrame, again: Sequence[pd.DataFrame]) -> Dict[str, Dict[str, float]]:
    """The figures of a line, each with the SD of its repetitions."""
    repeated = pd.DataFrame([figures(table) for table in again])
    return {what: {"estimate": value, "sd": float(repeated[what].std(ddof=1))}
            for what, value in figures(once).items()}


def read(what: str, of: Mapping[str, float], width: float) -> Dict[str, Any]:
    """A figure, its interval, which goes ``width`` SDs on each side, and what is said of it."""
    bar = BAR if what == NAMED else 0.0
    low, high = (of["estimate"] + side * width * of["sd"] for side in (-1, 1))
    return {**of, "width": width, "low": low, "high": high,
            "reading": "above" if low > bar else "below" if high < bar else "not shown"}


def as_good(once: pd.DataFrame) -> List[str]:
    """The other names of the outside sets that name as much of the unseen defect as its own name
    does, whether all its sets teach it or the best of them alone."""
    best = max(once.at[head, D] for head in once.index
               if head == OUTSIDE or head.endswith(" alone"))
    return [head for head in once.index if " of " in head and once.at[head, D] >= best]


def would_load(readings: Mapping[str, Mapping[str, Any]], others: Sequence[str]) -> bool:
    """If a line should load the outside images: they named the defect, no other name did as well,
    and they are not shown worse than no label at all."""
    return (readings[NAMED]["reading"] == "above" and not others
            and readings[NO_LABEL]["reading"] != "below")


def read_cell(once: pd.DataFrame, again: Sequence[pd.DataFrame],
              width: Mapping[str, float]) -> Dict[str, Any]:
    """The readings of the plan for one cell, from the mean of its cuts, the repetitions, and the
    ``width`` that the pilot found for each figure."""
    readings = {what: read(what, of, width[what]) for what, of in with_sd(once, again).items()}
    others = as_good(once)
    right = [head for head in once.index if head.startswith(OUTSIDE) or head.endswith(" alone")]
    return {"readings": readings, "other_names_as_good": others,
            "load": would_load(readings, others), "too_good": [
                head for head in right if once.at[head, "told apart"] >= TOO_GOOD],
            "heads": once.to_dict("index")}


def closest(cell: Cell, units: Sequence[Unit], vectors: np.ndarray) -> List[Dict[str, Any]]:
    """The :data:`PAIRS` of a unit of the unseen defect and of an outside one under its name whose
    vectors are the nearest: one photograph would be among them."""
    mine = [i for i, u in enumerate(units) if (u.set, u.name) == (cell.line, cell.unseen)]
    theirs = [i for i, u in enumerate(units) if cell.others.get(u.set) == u.name]
    unit = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    cosines = unit[mine] @ unit[theirs].T
    first = np.argsort(-cosines, axis=None, kind="stable")[:PAIRS]
    return [{"cosine": float(cosines[i, j]), "files": [f"{units[k].set}: {units[k].file}"
                                                       for k in (mine[i], theirs[j])]}
            for i, j in zip(*np.unravel_index(first, cosines.shape))]


# -- the pilot -------------------------------------------------------------------------------------

def pilot_tasks() -> List[Tuple]:
    """The worlds of each setting and cell; then, by blocks, those of the frame, which are read
    where the name carries nothing."""
    nothing = [s for s, (_, carried, _) in enumerate(SETTINGS) if carried == 0]
    return [*(("world", s, c, w) for w in range(WORLDS) for s in range(len(SETTINGS))
              for c in range(len(CELLS))),
            *(("frame", s, c, k) for k in range(FRAMES // BLOCK) for s in nothing
              for c in range(len(CELLS)))]


def an_invented(s: int, c: int, rng: np.random.Generator) -> Tuple[Callable, Dict]:
    """An invented world of a setting and a cell, with the units and the blocks of the run: what
    draws a line of it, and its outside sets."""
    (apart, carried, same), cell, units, sizes = SETTINGS[s], CELLS[c], _GIVEN[0], {}
    for u in units:
        if u.set == cell.line or u.set in cell.others:
            sizes.setdefault(u.set, Counter())[cell.called(u.set, u.name)] += 1
    world = invented.World(sizes, rng, carried, same, invented.APART[apart])
    blocks = blocks_of(cell, units)
    return lambda: world.line(cell.line, blocks), world.outside(list(cell.others))


def do_pilot(task: Tuple) -> Any:
    kind, s, c, k = task
    return (do_world if kind == "world" else do_frames)(s, c, k)


def do_world(s: int, c: int, w: int) -> Dict[str, Any]:
    """The procedure of the run on one line, but for the number of its repetitions; and the truth,
    which is what a cut gives on average on new lines of this world, with the same outside
    images."""
    rng = _rng(4, s, c, w)
    a_line, sets = an_invented(s, c, rng)
    line = a_line()
    once = mean_of([outside.one_cut(line, sets, rng, every=True) for _ in range(CUTS)])
    again = [outside.drawn_again(line, sets, rng) for _ in range(PILOT_REPETITIONS)]
    truth = figures(mean_of([outside.one_cut(a_line(), sets, rng) for _ in range(NEW_LINES)]))
    return {"figures": {what: {**of, "truth": truth[what]}
                        for what, of in with_sd(once, again).items()}, "others": as_good(once)}


def do_frames(s: int, c: int, k: int) -> List[float]:
    """In each world, how well a head tells the unseen defect apart when every outside image,
    whatever its name, has taught it."""
    rng, out = _rng(5, s, c, k), []
    for _ in range(BLOCK):
        a_line, sets = an_invented(s, c, rng)
        every_image = {key: {D: np.vstack(list(its.values()))} for key, its in sets.items()}
        out.append(float(outside.one_cut(a_line(), every_image, rng, (), 0).at[
            OUTSIDE, "told apart"]))
    return out


def is_judged(what: str, of: Mapping[str, float]) -> bool:
    """If the interval of a figure is judged in a world (:data:`MIDDLE`)."""
    return what != NAMED or MIDDLE[0] <= of["truth"] <= MIDDLE[1]


#: The worlds of each cell, by its place in :data:`CELLS`.
Worlds = Mapping[int, Sequence[Mapping[str, Any]]]


def in_sds(what: str, its: Iterable[Mapping[str, Any]]) -> List[float]:
    """The errors of a figure in these worlds, each counted in its SDs."""
    return [abs(of["estimate"] - of["truth"]) / of["sd"]
            for of in (world["figures"][what] for world in its)
            if of["sd"] and is_judged(what, of)]


def root_mean_square(errors: Sequence[float]) -> float:
    return float(np.sqrt(np.mean(np.square(errors)))) if errors else 0.0


def widths(what: str, worlds: Worlds) -> Dict[str, Dict[str, float]]:
    """For each line, how many SDs an interval takes on each side to hold the truth as often as it
    must. The errors of the line's worlds, each counted in its SDs, are divided by their *spread*,
    which is their root mean square, and 1 at the least. The lines are then put together, and the
    width is the spread times the error whose rank gives the share that is asked for."""
    errors: Dict[str, List[float]] = defaultdict(list)
    for c, its in worlds.items():
        errors[CELLS[c].line] += in_sds(what, its)
    spread = {line: max(1.0, root_mean_square(its)) for line, its in errors.items()}
    ranked = sorted(error / spread[line] for line, its in errors.items() for error in its)
    rank = math.ceil((PRIMARY if what == NAMED else SECONDARY) * (len(ranked) + 1))
    error = ranked[min(rank, len(ranked)) - 1]
    return {line: {"spread": of, "width": of * error} for line, of in spread.items()}


def tried(worlds: Worlds) -> Dict[int, List[Dict[str, Any]]]:
    """Each world read with the widths that the other half gives: one world in two of each cell."""
    out: Dict[int, List[Dict[str, Any]]] = {c: [{} for _ in its] for c, its in worlds.items()}
    for what in worlds[0][0]["figures"]:
        for half in (0, 1):
            of = widths(what, {c: its[1 - half::2] for c, its in worlds.items()})
            for c, its in worlds.items():
                for i in range(half, len(its), 2):
                    out[c][i][what] = read(what, its[i]["figures"][what],
                                           of[CELLS[c].line]["width"])
    return out


def holding(of: Sequence[Mapping[str, float]]) -> Dict[str, int]:
    """How many of these intervals hold the truth."""
    return {"worlds": len(of), "hold_the_truth": sum(
        r["low"] <= r["truth"] <= r["high"] for r in of)}


def side(of: Mapping[str, Any]) -> str:
    """If a share lies where it is said to, above the bar or below it."""
    if of["reading"] == "not shown":
        return "not shown"
    right = of["truth"] > BAR if of["reading"] == "above" else of["truth"] < BAR
    return "right" if right else "wrong"


def read_pilot(found: Mapping[Tuple, Any]) -> Dict[str, Any]:
    """For each cell: the widths, and the spreads behind them, which are those of its line; and the
    root mean square of its own errors, in their SDs. Then, each world being read with the widths of
    other worlds: how many intervals hold the truth, those of the share named that are not
    judged being counted apart; how often this share lies on the side of the bar where it is said
    to, and how often it does when it is far from the bar; how many worlds end with "load the
    outside images"; and the frame."""
    of_a_cell = {c: [found["world", s, c, w] for s in range(len(SETTINGS)) for w in range(WORLDS)]
                 for c in range(len(CELLS))}
    all_readings = tried(of_a_cell)
    by_line = {what: widths(what, of_a_cell) for what in all_readings[0][0]}
    out = {}
    for c, cell in enumerate(CELLS):
        worlds, readings = of_a_cell[c], all_readings[c]
        load = [would_load(of, world["others"]) for of, world in zip(readings, worlds)]
        named = [of[NAMED] for of in readings]
        sides = [side(of) for of in named]
        far = [said for said, of in zip(sides, named) if abs(of["truth"] - BAR) >= FAR]
        its: Dict[str, Any] = {
            "widths": {what: of[cell.line]["width"] for what, of in by_line.items()},
            "spreads": {what: of[cell.line]["spread"] for what, of in by_line.items()},
            "errors": {what: root_mean_square(in_sds(what, worlds)) for what in by_line},
            "intervals": {what: holding([of[what] for of in readings if is_judged(what, of[what])])
                          for what in by_line},
            "near_0_or_1": holding([of for of in named if not is_judged(NAMED, of)]),
            "sides": {said: sides.count(said) for said in ("right", "wrong", "not shown")},
            "far_from_the_bar": {"worlds": len(far), "right": far.count("right")}, "settings": {}}
        for s, (apart, carried, same) in enumerate(SETTINGS):
            at = slice(s * WORLDS, (s + 1) * WORLDS)
            truth = [world["figures"][NAMED]["truth"] for world in worlds[at]]
            its["settings"][f"{apart}, {carried:g} carried{', same kinds' if same else ''}"] = {
                "carried": carried, "worlds": WORLDS, "load": sum(load[at]),
                "said": Counter(of[NAMED]["reading"] for of in readings[at]),
                "truth": {"least": min(truth), "mean": float(np.mean(truth)), "most": max(truth)}}
            if carried == 0:
                apart_by = [x for k in range(FRAMES // BLOCK) for x in found["frame", s, c, k]]
                its["settings"][f"{apart}, 0 carried"]["frame"] = float(np.mean(apart_by))
        out[f"{cell.unseen} at {cell.line}"] = its
    return out


def not_met(cells: Mapping[str, Mapping[str, Any]]) -> List[str]:
    """The rules that the pilot does not meet: :data:`ERRORS`, :data:`TOLD`, :data:`HELD` and
    :data:`FRAME` in each cell, :data:`LOADED` over them all. That the intervals hold the truth as
    often as they say, over all the cells, is no rule: the widths are found so, whatever an estimate
    and its SD are worth. The errors themselves are held to :data:`ERRORS`."""
    out = []
    for cell, of in cells.items():
        out += [f"{cell}, {what}: errors of {of['errors'][what]:.2f} SDs"
                for what in (NAMED, NO_LABEL) if of["errors"][what] > ERRORS]
        out += [f"{cell}, {what}: {its['hold_the_truth']} of {its['worlds']} intervals hold the "
                "truth" for what, its in of["intervals"].items()
                if its["hold_the_truth"] < HELD * its["worlds"]]
        right, far = (of["far_from_the_bar"][key] for key in ("right", "worlds"))
        if right < TOLD * far:
            out.append(f"{cell}: {right} of {far} shares far from the bar are said on their side")
    nothing = [(cell, setting, its) for cell, of in cells.items()
               for setting, its in of["settings"].items() if its["carried"] == 0]
    worlds, loaded = (sum(its[key] for _, _, its in nothing) for key in ("worlds", "load"))
    if loaded > LOADED * worlds:
        out.append(f"loaded in {loaded} of {worlds} worlds where the name carries nothing")
    return out + [f"{cell}, {setting}: an AUROC of {its['frame']:.3f} in the frame"
                  for cell, setting, its in nothing if not FRAME[0] <= its["frame"] <= FRAME[1]]


def allowed() -> Dict[str, Any]:
    """The pilot, which must be of the run's own code, units and design, and have met its rules."""
    pilot = made_for_these(PILOT, "the pilot")
    if pilot["shared_sha256"] != sha256_of(SHARED):
        raise Stop(f"{PILOT} was made after another search for shared photographs")
    if pilot["design"] != json.loads(json.dumps(described())):
        raise Stop(f"{PILOT} is that of another design")
    if pilot["not_met"]:
        raise Stop(f"the pilot does not meet its rules: {'; '.join(pilot['not_met'])}")
    return pilot


# -- the commands ----------------------------------------------------------------------------------

def say_from(started: float) -> Callable[[str], None]:
    return lambda what: print(f"{what} ({time.time() - started:.0f} s)", flush=True)


def described() -> Dict[str, Any]:
    names = ("SEED", "CUTS", "REPETITIONS", "BAR", "PRIMARY", "SECONDARY", "TEN", "ROWS", "WINDOW",
             "FEWEST", "TOO_GOOD", "PAIRS")
    return {**{name.lower(): globals()[name] for name in names}, "own": OWN,
            "draws": outside.DRAWS, "mistakes": outside.MISTAKES, "least": outside.LEAST,
            "cells": [cell._asdict() for cell in CELLS]}


@with_its_code
def run_pilot(processes: int) -> Dict[str, Any]:
    installed, started, units = registered.check_environment(LOCKED), time.time(), used_units()
    enough_blocks(units)
    found = registered.do_all(do_pilot, pilot_tasks(), processes, give, units, say_from(started))
    cells = rounded(read_pilot(found))
    return {"what": "invented vectors, with the units and the blocks of the run: no image is read",
            "units": counted(units), "shared_sha256": sha256_of(SHARED), "design": described(),
            "pilot": {"settings": SETTINGS, "worlds": WORLDS, "repetitions": PILOT_REPETITIONS,
                      "new_lines": NEW_LINES, "frames": FRAMES, "middle": MIDDLE,
                      "errors_at_most": ERRORS, "far": FAR, "told": TOLD, "held": HELD,
                      "loaded_at_most": LOADED, "frame": FRAME},
            "not_met": not_met(cells),
            "cells": cells, "seconds": round(time.time() - started, 1),
            "environment_locked": installed}


def installed_for_vectors() -> Dict[str, str]:
    """The versions of :data:`FOR_VECTORS`, which must be the lock's. That of torch bears the label
    of its build ("+cpu"), which the lock does not name."""
    found = {name: metadata.version(name) for name in FOR_VECTORS}
    registered.check_environment(FOR_VECTORS, {k: v.split("+")[0] for k, v in found.items()})
    return found


def run(roots: Mapping[str, Path], check: bool, processes: int, backbone=None) -> Dict[str, Any]:
    installed = {**registered.check_environment(LOCKED), **installed_for_vectors()}
    started, units = time.time(), listed_units()
    say = say_from(started)
    if [*map(tuple, units)] != [*map(tuple, units_of(roots[CR7_DET]))]:
        raise Stop(f"{UNITS} is not the list that the sets' lists and the boxes give")
    units = used_units()
    enough_blocks(units)
    check_files(units, roots)
    pilot = allowed()
    if check:
        return {"checked": True, "units": counted(units), "environment_locked": installed}
    commit, before = PLAN.committed_and_pushed(), PLAN.digests()
    if os.path.exists(registered.path_of(SUMMARY)):
        raise Stop(f"{SUMMARY} exists: an earlier run left it")
    if backbone is None:
        from steeldefect_perception.backbones import Dinov2Backbone
        backbone = Dinov2Backbone()
    vectors = backbone.embed(images_of(units, roots)).astype(np.float64)
    say(f"{len(vectors)} units embedded")
    found = registered.do_all(do, tasks(), processes, give,
                              [given(cell, units, vectors) for cell in CELLS], say)
    cells = {}
    for c, cell in enumerate(CELLS):
        parts = {kind: [table for task, of in sorted(found.items()) if task[:2] == (kind, c)
                        for table in of] for kind in ("cut", "again")}
        name = f"{cell.unseen} at {cell.line}"
        cells[name] = {**read_cell(mean_of(parts["cut"]), parts["again"],
                                   pilot["cells"][name]["widths"]),
                       "closest": closest(cell, units, vectors)}
    if PLAN.digests() != before:
        raise Stop("the plan or the code changed during the run: it is void")
    return {"dataset": "NEU-DET, X-SDD and CR7-DET (public)", "design": described(),
            "protocol": {"file": PLAN.protocol, "sha256": before["protocol"]},
            "code": {**commit, "files": before["code"]}, "model": backbone.model_uri,
            "units": counted(units), "cells": cells, "tasks": len(found), "processes": processes,
            "seconds": round(time.time() - started, 1), "modules": registered.loaded_modules(),
            "read_with": read_with(), "environment_locked": installed}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Outside images for a defect never labelled.")
    for key, what in ((NEU, "the folder of NEU-DET's images"), (X_SDD, strips.X_SDD.layout),
                      (CR7_DET, strips.CR7_DET.layout)):
        parser.add_argument(f"--{key.replace('_', '-')}", dest=key, type=Path, help=what,
                            default=NEU_ROOT if key == NEU else None)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--units", action="store_true", help="write the list of the units")
    mode.add_argument("--shared", action="store_true", help="look for photographs two sets share")
    mode.add_argument("--pilot", action="store_true", help="the pilot, on invented vectors")
    mode.add_argument("--check", action="store_true", help="the checks only")
    parser.add_argument("--processes", type=int, default=PROCESSES)
    args = parser.parse_args(argv)
    try:
        if args.pilot:
            summary, path = run_pilot(args.processes), PILOT
        else:
            roots = {NEU: args.neu_det, X_SDD: strips.folder_of(strips.X_SDD, args.x_sdd),
                     CR7_DET: strips.folder_of(strips.CR7_DET, args.cr7_det)}
            if args.units:
                units = units_of(roots[CR7_DET])
                Path(registered.path_of(UNITS)).write_bytes(as_csv([u._asdict() for u in units]))
                print(json.dumps(counted(units), indent=2))
                return 0
            summary, path = (run_shared(roots), SHARED) if args.shared else (
                run(roots, args.check, args.processes), SUMMARY)
    except (Stop, FileNotFoundError) as exc:
        sys.exit(f"stopped: {exc}")
    if not args.check:
        registered.write_summary(summary, registered.path_of(path))
    print(json.dumps(summary["units"] if args.check else summary["between"] if args.shared
                     else summary["cells"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
