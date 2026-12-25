"""A small inspection line written into a store, for the drift check's tests: coils, one image
per defect, defects with their campaign, and one embedding per defect. Every row carries
``source_version = "ci-fixture"`` unless told otherwise; the vectors come from no backbone.

Each coil has its own effect, drawn once (``coil_sd``), and each of its defects that effect plus
noise (``row_sd``), plus the campaign's ``shift``: coils differ from one another as on a line,
and a campaign drifts only when it is shifted."""
from __future__ import annotations

import datetime as _dt
from typing import Dict, Iterable, List, Optional, Sequence, Union

import numpy as np

from steeldefect_platform.contract import COILS_TABLE, IMAGES_TABLE, SOURCE_CI_FIXTURE
from steeldefect_platform.obt_schema import OBT_TABLE

MODEL = "ci-drift-backbone"
START = _dt.datetime(2026, 3, 2, 6, 0, tzinfo=_dt.timezone.utc)


def write_line(store, campaigns: Dict[str, Union[int, Sequence[int]]], seed: int = 0,
               dim: int = 8, coil_sd: float = 1.0, row_sd: float = 0.5,
               shift: Optional[Dict[str, float]] = None, model: str = MODEL,
               source_version: str = SOURCE_CI_FIXTURE,
               grades: Iterable[str] = ("A", "B")) -> Dict[str, List[str]]:
    """Write the coils of each campaign (a number of coils of 6 defects each, or the number of
    defects of each coil) and return each campaign's coil ids."""
    rng = np.random.default_rng(seed)
    shift = shift or {}
    grades = list(grades)
    coils, images, defects, vectors, out = [], [], [], [], {}
    for c_index, (campaign, spec) in enumerate(campaigns.items()):
        sizes = [6] * spec if isinstance(spec, int) else list(spec)
        out[campaign] = []
        for j, size in enumerate(sizes):
            coil_id = f"{campaign}-coil{j:03d}"
            out[campaign].append(coil_id)
            coils.append({"coil_id": coil_id, "line_id": f"L{1 + j % 2}",
                          "grade": grades[j % len(grades)], "source_version": source_version,
                          "run_id": "ci-drift-line"})
            effect = rng.normal(0.0, coil_sd, dim) + shift.get(campaign, 0.0)
            for k in range(size):
                image_id = f"{coil_id}-i{k}"
                seen = START + _dt.timedelta(days=7 * c_index, minutes=10 * (6 * j + k))
                images.append({"image_id": image_id, "coil_id": coil_id,
                               "source_version": source_version, "run_id": "ci-drift-line"})
                defects.append({"segmentation_id": f"{coil_id}-s{k}", "coil_id": coil_id,
                                "line_id": f"L{1 + j % 2}", "image_id": image_id,
                                "event_ts": seen, "date_key": seen.date(),
                                "grade": grades[j % len(grades)], "campaign_id": campaign,
                                "defect_kind": "local", "cnn_dim": dim, "cnn_model_uri": model,
                                "source_version": source_version, "run_id": "ci-drift-line"})
                vectors.append(effect + rng.normal(0.0, row_sd, dim))
    for table, rows in ((COILS_TABLE, coils), (IMAGES_TABLE, images), (OBT_TABLE, defects)):
        store.create_table(table)
        store.append(table, rows)
    store.write_embeddings(model, [d["segmentation_id"] for d in defects],
                           np.asarray(vectors, dtype=np.float32))
    return out


def add_defect(store, coil_id: str, name: str, campaign: Optional[str], model: Optional[str],
               vector: Optional[np.ndarray], source_version: str = SOURCE_CI_FIXTURE) -> str:
    """One more defect (and its image) on ``coil_id``: in ``campaign`` (None: no campaign), with
    an embedding of ``model`` when ``vector`` is given, or declaring ``model`` without one."""
    image_id = f"{coil_id}-{name}"
    store.append(IMAGES_TABLE, [{"image_id": image_id, "coil_id": coil_id,
                                 "source_version": source_version, "run_id": "ci-drift-line"}])
    seg = f"{coil_id}-{name}-s"
    row = {"segmentation_id": seg, "coil_id": coil_id, "line_id": "L1", "image_id": image_id,
           "event_ts": START, "date_key": START.date(), "campaign_id": campaign,
           "defect_kind": "local", "cnn_model_uri": model,
           "cnn_dim": None if vector is None and model is None else 8,
           "source_version": source_version, "run_id": "ci-drift-line"}
    store.append(OBT_TABLE, [row])
    if vector is not None:
        store.write_embeddings(model, [seg], np.asarray([vector], dtype=np.float32))
    return seg
