"""The batch mode: every image of a folder scored once, one CSV row per image.

    python -m steeldefect_serving predict --model DIR --input IMAGES --output predictions.csv

The images are the files of ``IMAGES`` (not its subfolders) whose extension is .bmp, .png, .jpg
or .jpeg, in sorted order. Each is decoded and checked as the API does (:func:`.images.decode`),
without the API's limit on the bytes of a file; an image refused, or a file that cannot be read,
gets a row with the reason in ``error`` and no probabilities. Columns: ``file`` (the name, without
the folder), ``class``, ``confidence``, ``p_<class>`` for each class, ``error``, ``model_id``.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict

import numpy as np

from steeldefect_serving import images
from steeldefect_serving.runtime import MAX_BATCH, ServedModel

EXTENSIONS = (".bmp", ".png", ".jpg", ".jpeg")


def image_files(folder) -> list:
    folder = Path(folder)
    if not folder.is_dir():
        raise NotADirectoryError(f"{folder} is not a folder")
    return sorted(p for p in folder.iterdir()
                  if p.is_file() and p.suffix.lower() in EXTENSIONS)


def predict_folder(model: ServedModel, folder, output) -> Dict[str, int]:
    """Score the images of ``folder`` into the CSV file ``output``; the counts of rows scored
    and refused."""
    files = image_files(folder)
    columns = ["file", "class", "confidence", *[f"p_{name}" for name in model.class_names],
               "error", "model_id"]
    counts = {"scored": 0, "refused": 0}
    with open(output, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        for start in range(0, len(files), MAX_BATCH):
            chunk, ready = files[start:start + MAX_BATCH], []
            rows = []
            for path in chunk:
                row = {"file": path.name, "error": "", "model_id": model.model_id}
                try:
                    ready.append(images.load(path.read_bytes()))
                    row["_scored"] = True
                except images.ImageRefused as refused:
                    row["error"] = f"{refused.status}: {refused.reason}"
                except OSError as exc:
                    row["error"] = f"unreadable file ({type(exc).__name__})"
                rows.append(row)
            if ready:
                _, probabilities = model.predict_arrays(np.stack(ready))
                records = iter(model.predictions(probabilities))
                for row in rows:
                    if row.pop("_scored", False):
                        record = next(records)
                        row.update({"class": record["class"],
                                    "confidence": repr(record["confidence"]),
                                    **{f"p_{name}": repr(p)
                                       for name, p in record["probabilities"].items()}})
            for row in rows:
                counts["refused" if row["error"] else "scored"] += 1
                writer.writerow(row)
    return counts
