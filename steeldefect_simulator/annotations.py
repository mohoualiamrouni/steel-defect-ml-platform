"""NEU-DET's annotations: the boxes drawn on each image, and the defect area they cover.

The official archive keeps one Pascal VOC file per image, ``<image name>.xml``, in its
``ANNOTATIONS/`` folder; other copies split them into ``train/annotations`` and
``validation/annotations``. The folder is searched recursively, by file name: point
:data:`ANNOTATIONS_ENV` at it, or copy it to ``steeldefect_ssl/data/neu_det/annotations``
(ignored by git: NEU-DET is not redistributed here).

A box ``(xmin, ymin, xmax, ymax)`` covers the pixels xmin..xmax and ymin..ymax, counted from 1
with both ends included (the VOC convention). An image's defect area is the union of its
boxes over the image's area: boxes overlap, and their sum would count the overlaps twice.
Some boxes name another class than the image's folder (123 images of NEU-DET, 188 boxes:
an image of crazing with a box of patches, say); they are drawn defects all the same, so
they count in the area, and :class:`ImageBoxes` reports how many there are.
"""
from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

ANNOTATIONS_ENV = "STEELDEFECT_NEU_ANNOTATIONS"
DEFAULT_DIR = (Path(__file__).resolve().parents[1]
               / "steeldefect_ssl" / "data" / "neu_det" / "annotations")

Box = Tuple[str, int, int, int, int]


@dataclass(frozen=True)
class ImageBoxes:
    """What an image's annotation says: its boxes, those of another class, the defect area."""
    n_boxes: int
    n_other_class: int
    area: float


def annotations_dir() -> Path:
    """The folder of the VOC files: :data:`ANNOTATIONS_ENV`, else :data:`DEFAULT_DIR`."""
    return Path(os.environ.get(ANNOTATIONS_ENV) or DEFAULT_DIR)


def annotation_index(folder) -> Dict[str, Path]:
    """``{image name without extension: VOC file}`` for every ``.xml`` under ``folder``."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"no annotation folder at {folder}: set {ANNOTATIONS_ENV} to "
                                f"the folder of NEU-DET's VOC files")
    out: Dict[str, Path] = {}
    for path in sorted(folder.rglob("*.xml")):
        if path.stem in out:
            raise ValueError(f"two annotation files for {path.stem}: {out[path.stem]} and {path}")
        out[path.stem] = path
    return out


def read_boxes(path) -> Tuple[int, int, List[Box]]:
    """The image size and the boxes ``(name, xmin, ymin, xmax, ymax)`` of a VOC file.

    A box outside the image, or with an end before its start, is an error: the area would
    otherwise be computed on what the file does not say.
    """
    root = ET.parse(path).getroot()
    width = int(root.findtext("size/width"))
    height = int(root.findtext("size/height"))
    boxes: List[Box] = []
    for obj in root.findall("object"):
        b = obj.find("bndbox")
        x0, y0, x1, y1 = (int(round(float(b.findtext(t))))
                          for t in ("xmin", "ymin", "xmax", "ymax"))
        if not (1 <= x0 <= x1 <= width and 1 <= y0 <= y1 <= height):
            raise ValueError(f"{path}: box ({x0}, {y0}, {x1}, {y1}) is not inside the "
                             f"{width} x {height} image")
        boxes.append((obj.findtext("name"), x0, y0, x1, y1))
    return width, height, boxes


def union_area(width: int, height: int, boxes: Sequence[Box]) -> float:
    """The fraction of the image's pixels that some box covers."""
    mask = np.zeros((height, width), dtype=bool)
    for _, x0, y0, x1, y1 in boxes:
        mask[y0 - 1:y1, x0 - 1:x1] = True
    return float(mask.mean())


def image_boxes(path, class_name: str) -> ImageBoxes:
    """The boxes of one image whose folder is ``class_name``."""
    width, height, boxes = read_boxes(path)
    if not boxes:
        raise ValueError(f"{path}: no box")
    return ImageBoxes(n_boxes=len(boxes),
                      n_other_class=sum(name != class_name for name, *_ in boxes),
                      area=union_area(width, height, boxes))


def boxes_for(image_paths: Sequence, class_names: Sequence[str], folder=None) -> List[ImageBoxes]:
    """The boxes of each image, found by its file name; every image must have its file."""
    index = annotation_index(folder if folder is not None else annotations_dir())
    stems = [Path(p).stem for p in image_paths]
    missing = [s for s in stems if s not in index]
    if missing:
        raise FileNotFoundError(f"{len(missing)} image(s) have no annotation file, e.g. "
                                f"{missing[:3]}")
    return [image_boxes(index[s], c) for s, c in zip(stems, class_names)]
