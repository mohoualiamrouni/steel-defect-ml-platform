"""The images behind the lines of a case file, side by side on one sheet.

The store holds the digest of an image, not the image. :func:`by_digest` finds the files in a folder
that the caller names, and only reads them. A caption gives the number of the look-alike, how common
such a likeness is, the coil, the piece and the defect, never the name of a file: NEU-DET's names
say the class. The sheet may be passed on without its case file, so it carries the file's warnings.

An image of more than 8 bits is spread over its own range, or it would be drawn all white: the
brightness of two such images does not compare.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, NamedTuple, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

#: The side of an image, the space between two, and the height of a line of text (pixels).
SIDE, GAP, LINE = 200, 12, 14
#: The height of a caption: three lines, a little below their image.
BELOW = 4
CAPTION = BELOW + 3 * LINE
#: The endings of the files that are looked at.
IMAGES = (".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff")
#: The notes of the file that the sheet repeats.
NOTES = ("sources", "lead", "common", "likeness", "customers")


class Cell(NamedTuple):
    """An image of the sheet: what is said of it, line by line, and the digest by which the store
    names it, if it does."""
    caption: Tuple[str, ...]
    image_uri: Optional[str]


def by_digest(folder: Any, wanted: Iterable[str]) -> Dict[str, Path]:
    """The images of a folder, and of those in it, whose SHA-256 is wanted (``sha256:<digest>``).
    A folder is passed over, and so is a file that cannot be opened."""
    left, out = set(wanted), {}
    for path in sorted(Path(folder).rglob("*")):
        if not left:
            break
        if path.suffix.lower() in IMAGES:
            try:
                uri = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
            except OSError:
                continue
            if uri in left:
                left.remove(uri)
                out[uri] = path
    return out


def cells(case: Mapping[str, Any]) -> List[Cell]:
    """The complaint's defect, then the lines of the file, with their numbers."""
    found = case["D3"]["look_alikes"]

    def cell(name: str, coil_id: str, of: Mapping[str, Any]) -> Cell:
        known = of["known"]
        return Cell((name, f"{coil_id}, piece {known['piece_idx']}", known["segmentation_id"]),
                    of["image"]["image_uri"])

    lines = [*found["of_the_coil"], *found["of_other_coils"]]
    return [cell("the defect compared", case["D2"]["coil"]["coil_id"], found["compared"]),
            *(cell(f"look-alike {k}, {of['common']} of {found['common_of']} ({of['cosine']:.3f})",
                   of["coil"]["coil_id"], of) for k, of in enumerate(lines, 1))]


def _drawn(path: Path) -> Optional[Image.Image]:
    """The image of a file, no larger than a cell; None if it cannot be read as one."""
    try:
        with Image.open(path) as image:
            if image.mode[0] in "IF":
                of = np.asarray(image, dtype=float)
                image = Image.fromarray(np.uint8(255.0 * (of - of.min()) / (np.ptp(of) or 1.0)))
            image = image.convert("RGB")
            image.thumbnail((SIDE, SIDE))
            return image
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):
        return None


def _fitted(draw: ImageDraw.ImageDraw, text: str, width: int) -> str:
    """The text, without its middle if it is wider than this."""
    kept, out = len(text), text
    while draw.textlength(out) > width:
        kept -= 1
        out = f"{text[:kept - kept // 2]}..{text[len(text) - kept // 2:]}"
    return out


def _wrapped(draw: ImageDraw.ImageDraw, text: str, width: int) -> List[str]:
    """The text on lines no wider than this."""
    lines: List[str] = []
    for word in text.split():
        longer = f"{lines[-1]} {word}" if lines else word
        if lines and draw.textlength(longer) <= width:
            lines[-1] = longer
        else:
            lines.append(word)
    return lines


def sheet(case: Mapping[str, Any], folder: Any, across: int = 6) -> Tuple[Image.Image, List[str]]:
    """The sheet, and the digests of the images that are not in the folder, or not as a file that
    can be read: their place says so."""
    shown, missing = cells(case), []
    where = by_digest(folder, {c.image_uri for c in shown} - {None})
    width = across * (SIDE + GAP) + GAP
    top = math.ceil(len(shown) / across) * (SIDE + CAPTION + GAP) + GAP
    on_paper = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    texts = [f"The numbers of the pieces are those of the plans of the run "
             f"`{case['complaint']['run_id']}`. The other pieces of the complaint's coil come "
             f"first, then those of the other coils: the numbers do not rank them all.",
             *(case["notes"][name] for name in NOTES)]
    said = [line for text in texts if text
            for line in (*_wrapped(on_paper, text, width - 2 * GAP), "")]
    out = Image.new("RGB", (width, top + len(said) * LINE), "white")
    draw = ImageDraw.Draw(out)
    for k, cell in enumerate(shown):
        x, y = GAP + k % across * (SIDE + GAP), GAP + k // across * (SIDE + CAPTION + GAP)
        image = _drawn(where[cell.image_uri]) if cell.image_uri in where else None
        if image is None:
            missing.append(cell.image_uri or "one without an address")
            draw.rectangle((x, y, x + SIDE - 1, y + SIDE - 1), outline="black")
            draw.text((x + 8, y + 8), "not in the folder,", fill="black")
            draw.text((x + 8, y + 8 + LINE), "or not readable", fill="black")
        else:
            out.paste(image, (x, y))
        for i, line in enumerate(cell.caption):
            draw.text((x, y + SIDE + BELOW + i * LINE), _fitted(draw, line, SIDE), fill="black")
    for i, line in enumerate(said):
        draw.text((GAP, top + i * LINE), line, fill="black")
    return out, missing
