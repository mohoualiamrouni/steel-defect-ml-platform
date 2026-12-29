"""Draws ``docs/neu-photographs.svg``: where the images of the coil simulator's split were cut, in
six photographs of NEU-DET: for each name, the one with the most images of those that have some in
the pool and some in the test. Rectangles alone, from the tracked lists: no pixel of an image.

    python experiments/neu/draw_neu_photographs.py
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, NamedTuple, Tuple

HERE = Path(__file__).resolve().parents[2]
FIGURE = HERE / "docs" / "neu-photographs.svg"
IMAGES = HERE / "steeldefect_perception" / "manifest" / "neu_det.csv"
SPLIT = HERE / "steeldefect_simulator" / "manifest" / "neu_images.csv"
#: The subsets in the order in which they are drawn, with their colours and their names.
SUBSETS = {"pool": ("#257de0", "pool, which the loop learns from"),
           "ab_slice": ("#00b894", "A/B slice"), "test": ("#f47230", "test")}
SIDE = 200                                        # of an image, in pixels
SCALE, ACROSS, CELL = 0.24, 3, 236                # units a pixel, panels a row, their width
GAP, LEGEND, TITLE = 20, 34, 36                   # margins, in units


class Crop(NamedTuple):
    name: str
    subset: str
    row: int
    column: int


def read(path: Path) -> List[Dict[str, str]]:
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def shown() -> List[List[Crop]]:
    """The images of the photographs to draw, name by name."""
    subset = {r["file"]: r["subset"] for r in read(SPLIT)}
    photograph: Dict[str, List[Crop]] = defaultdict(list)
    for r in read(IMAGES):
        photograph[r["photograph"]].append(
            Crop(r["name"], subset[r["file"]], int(r["row"]), int(r["column"])))
    largest: Dict[str, List[Crop]] = {}
    for crops in photograph.values():
        if {"pool", "test"} <= {c.subset for c in crops}:
            if len(crops) > len(largest.get(crops[0].name, [])):
                largest[crops[0].name] = crops
    return [largest[name] for name in sorted(largest)]


def panel(crops: List[Crop], left: float, top: float) -> Tuple[List[str], float]:
    """The drawing of one photograph, its corner at ``left`` and ``top``, and its height."""
    side = SIDE * SCALE
    height, width = (SCALE * max(of) + side for of in (
        [c.row for c in crops], [c.column for c in crops]))
    test, y = sum(c.subset == "test" for c in crops), top + TITLE
    out = [f'<text x="{left}" y="{top + 12}" class="name">{crops[0].name}</text>',
           f'<text x="{left}" y="{top + 28}">{len(crops)} images, {test} of the test</text>',
           f'<rect x="{left}" y="{y}" width="{width:.1f}" height="{height:.1f}" class="photo"/>']
    for subset, (colour, _) in SUBSETS.items():
        path = "".join(f"M{left + SCALE * c.column:.1f} {y + SCALE * c.row:.1f}"
                       f"h{side:.0f}v{side:.0f}h-{side:.0f}z" for c in crops if c.subset == subset)
        if path:
            out.append(f'<path d="{path}" fill="{colour}" stroke="{colour}" class="{subset}"/>')
    return out, TITLE + height


def draw() -> str:
    body, x = [], GAP
    for colour, words in SUBSETS.values():
        body += [f'<rect x="{x}" y="10" width="12" height="12" fill="{colour}"/>',
                 f'<text x="{x + 17}" y="20">{words}</text>']
        x += 44 + 6 * len(words)
    photographs, top = shown(), LEGEND
    for start in range(0, len(photographs), ACROSS):
        drawn = [panel(crops, GAP + i * (CELL + GAP), top)
                 for i, crops in enumerate(photographs[start:start + ACROSS])]
        body += [line for lines, _ in drawn for line in lines]
        top += max(height for _, height in drawn) + GAP
    style = ("text{font:12px system-ui,sans-serif;fill:#1f2328}.name{font-weight:600}"
             ".photo{fill:#f3f4f6;stroke:#8c959f}"
             "path{fill-opacity:.15;stroke-opacity:.7}"
             ".test{fill-opacity:.3;stroke-opacity:1;stroke-width:1.6}")
    size = f'width="{GAP + ACROSS * (CELL + GAP)}" height="{top:.0f}"'
    return "\n".join([
        f'<svg xmlns="http://www.w3.org/2000/svg" {size} role="img">',
        "<title>Where the images of six photographs of NEU-DET were cut</title>",
        f"<style>{style}</style>", '<rect width="100%" height="100%" fill="#fff"/>', *body,
        "</svg>"]) + "\n"


if __name__ == "__main__":
    FIGURE.write_bytes(draw().encode("utf-8"))
    print("wrote", FIGURE.relative_to(HERE).as_posix())
