"""The figure of ``docs/strip-sets.md``: three files of CR7-DET as they are published, then the real
rows of each at their place on the strip, with the boxes that were drawn in it.

    python experiments/strips/draw_strip_cut.py [--cr7-det FOLDER] [--out FILE]

The environment variable STEELDEFECT_CR7_DET may name the folder instead. The photographs are
CR7-DET's (CC BY 4.0): the figure bears their credit.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, NamedTuple, Sequence, Tuple

import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE))

from steeldefect_perception import strips  # noqa: E402

FIGURE = HERE / "docs" / "strip-sets.jpg"
FILES = ("linear600", "linear384", "linear18")
APART = 146                     #: rows of the figure from one file's real rows to the next one's
EVERY = 200                     #: columns of the strip from one mark of the scale to the next
BOX, INK, QUIET, GUIDE = "#ffd21f", "#191919", "#666666", "#c4c4c4"
CREDIT = ("Photographs: CR7-DET, Jiang, Wang and Chen, 2024, doi.org/10.5281/zenodo.14263276, "
          "CC BY 4.0 (creativecommons.org/licenses/by/4.0); cropped and annotated here.")


class Window(NamedTuple):
    """A file of a piece: its image, its real rows (the first, one past the last), its first column
    on the strip, the boxes on its real rows."""
    stem: str
    grey: np.ndarray
    rows: Tuple[int, int]
    first: int
    boxes: List[strips.Box]


def windows(folder: Path, stems: Sequence[str]) -> List[Window]:
    """The files of one piece, in the order of their columns; files of several pieces are an
    error."""
    grey = [strips.read_grey(folder / "image" / f"{s}.jpg") for s in stems]
    rows = [strips.real_rows(g) for g in grey]
    real = [g[first:end] for g, (first, end) in zip(grey, rows)]
    links = strips.of_one_photograph(
        strips.same_pixels(real, strips.same_marks(real, strips.LEAD)),
        [r != (0, strips.SIDE) for r in rows])
    if len(set(strips.joined(len(stems), links))) > 1:
        raise ValueError(f"{', '.join(stems)} do not show one piece of strip")
    place = strips.places(links, range(len(stems)))
    boxes = [strips.on_real_rows(strips.read_boxes(folder / "label" / f"{s}.txt"), r)
             for s, r in zip(stems, rows)]
    return sorted((Window(s, grey[i], rows[i], place[i][1], boxes[i])
                   for i, s in enumerate(stems)), key=lambda w: w.first)


def _as_published(ax, w: Window) -> None:
    """The file, its mirrored rows lightened."""
    ax.imshow(w.grey, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    ax.set_axis_off()
    ax.set_title(f"{w.stem}.jpg, as published", fontsize=8.5, color=INK, loc="left", pad=3)
    first, end = w.rows
    for top, rows in ((0, first), (end, strips.SIDE - end)):
        ax.add_patch(Rectangle((-0.5, top - 0.5), strips.SIDE, rows, facecolor="white",
                               alpha=0.5, edgecolor="none"))
        ax.text(strips.SIDE / 2, top + rows / 2, "mirror copy", ha="center", va="center",
                fontsize=8.5, color=INK, bbox={"facecolor": "white", "alpha": 0.75, "pad": 1.5,
                                               "edgecolor": "none"})


def figure(cut: Sequence[Window]) -> Figure:
    """The windows as published, side by side; below, one row for each, on the strip's columns."""
    fig = Figure(figsize=(8.8, 7.4), facecolor="white")
    for n, w in enumerate(cut):
        _as_published(fig.add_axes([0.045 + 0.313 * n, 0.62, 0.29, 0.345]), w)
    ax = fig.add_axes([0.045, 0.075, 0.916, 0.5])
    height, total = cut[0].rows[1] - cut[0].rows[0], cut[-1].first + strips.SIDE
    for n, w in enumerate(cut):
        top, end = n * APART, w.first + strips.SIDE
        ax.imshow(w.grey[slice(*w.rows)], cmap="gray", vmin=0, vmax=255, zorder=2,
                  interpolation="nearest", extent=(w.first, end, top + height, top))
        for b in w.boxes:
            ax.add_patch(Rectangle((w.first + b.x0, top + b.y0), b.x1 - b.x0, b.y1 - b.y0,
                                   lw=1.5, edgecolor=BOX, facecolor="none", zorder=3))
        right = end < total
        ax.text(end + 8 if right else w.first - 8, top + height / 2,
                f"{w.stem}.jpg\nits real rows", ha="left" if right else "right", va="center",
                fontsize=8.5, color=INK)
    for x in range(EVERY, total, EVERY):
        ax.axvline(x, color=GUIDE, lw=0.8, zorder=1)
    ax.set(xlim=(0, total), ylim=(len(cut) * APART - (APART - height), 0), aspect="equal",
           yticks=[], xticks=range(0, total + 1, EVERY))
    ax.set_xlabel("column of the strip", fontsize=8, color=QUIET, labelpad=2)
    ax.tick_params(length=3, color=GUIDE, labelsize=8, labelcolor=QUIET)
    ax.spines[:].set_visible(False)
    fig.text(0.045, 0.012, CREDIT, fontsize=6.3, color=QUIET)
    return fig


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cr7-det", dest="cr7_det", default=None, help=strips.CR7_DET.layout)
    parser.add_argument("--out", type=Path, default=FIGURE)
    args = parser.parse_args(argv)
    try:
        folder = strips.folder_of(strips.CR7_DET, args.cr7_det)
    except FileNotFoundError as exc:
        sys.exit(str(exc))
    figure(windows(folder, FILES)).savefig(args.out, dpi=150, pil_kwargs={"quality": 88})
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
