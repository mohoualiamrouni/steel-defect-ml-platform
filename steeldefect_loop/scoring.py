"""The perception step of the loop: one OBT row per image, its embedding, and the champion's
prediction.

NEU-DET's images each show one defect, so an image is one defect row of the OBT, segmentation
``<image_id>-s0``. :func:`prepare` writes the rows and stores the backbone's vectors through
the contract (a Parquet file on the local store, the OBT's ``cnn_vector`` on Delta); every
later step reads them back from the store. :func:`score` sets, in the rows of the images
scored, and in no other column, the class the champion predicts (``defect_type``), its
confidence, the champion's registry version (``classifier_model_version``; ``cnn_model_uri``
names the backbone), and whether the image is labeled with the cycle it was labeled at
(``is_labeled``, ``al_cycle``: NULL for an image not labeled). It empties the severity
(:data:`OF_THE_CLASS`): the decision step (:mod:`steeldefect_decision.step`) wrote there the
severity of the class that the row named.

The simulator has no clock. A row's ``event_ts`` is :data:`EPOCH`, plus, for each coil before
its own in the order of the coil ids, as many whole minutes as the longest coil takes to pass
at :data:`LINE_SPEED_M_S`, plus the image's distance from the head of its coil at that speed:
the same in every run, and in coil order along one line. The coils of a second campaign pass
after all the others.
"""
from __future__ import annotations

import datetime as _dt
import math
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from steeldefect_platform.contract import (
    CHAMPION_MOVES_TABLE, DECISION_IMAGES_TABLE, DECISIONS_TABLE, DRIFT_COILS_TABLE,
    DRIFT_ROWS_TABLE, DRIFT_TABLE, IMAGES_TABLE, MANIFEST_TABLE, SLICES_TABLE,
)
from steeldefect_platform.obt_schema import OBT_TABLE

LINE_ID = "sim-line-1"
EPOCH = _dt.datetime(2026, 1, 1, tzinfo=_dt.timezone.utc)
LINE_SPEED_M_S = 2.0
SEGMENTATION_SUFFIX = "-s0"
#: The OBT's columns that hold a severity of the class that the row names, and its model.
OF_THE_CLASS = ("severity", "severity_lo", "severity_hi", "severity_model_version")
CANDIDATES_TABLE = "steeldefect.al_candidates"
#: The tables a run writes, besides the labels, which only the oracle reads: a store that holds
#: rows in one of them holds another run.
RUN_TABLES = (OBT_TABLE, CANDIDATES_TABLE, MANIFEST_TABLE, SLICES_TABLE, DECISIONS_TABLE,
              DECISION_IMAGES_TABLE, CHAMPION_MOVES_TABLE, DRIFT_TABLE, DRIFT_COILS_TABLE,
              DRIFT_ROWS_TABLE)


def segmentation_id(image_id: str) -> str:
    return f"{image_id}{SEGMENTATION_SUFFIX}"


def _event_ts(world, image_id: str, coil_rank: Mapping[str, int],
              minutes_per_coil: int) -> _dt.datetime:
    coil = world.coil_of[image_id]
    return (EPOCH + _dt.timedelta(minutes=minutes_per_coil * coil_rank[coil])
            + _dt.timedelta(seconds=round(world.position[image_id][0] / LINE_SPEED_M_S, 3)))


def minutes_per_coil(world) -> int:
    """The whole minutes the longest coil of the world takes to pass at the line's speed."""
    longest = max(length for length, _ in world.coil_size.values())
    return max(1, math.ceil(longest / LINE_SPEED_M_S / 60.0))


def _rows(world, run_id: str, image_ids: Sequence[str], now: _dt.datetime) -> List[Dict]:
    late = world.campaigns[-1][1] if world.campaigns else frozenset()
    order = sorted(world.coil_size, key=lambda coil: (coil in late, coil))
    coil_rank = {c: k for k, c in enumerate(order)}
    spacing = minutes_per_coil(world)
    dim = int(world.vectors.shape[1])
    out = []
    for i in image_ids:
        coil = world.coil_of[i]
        seen = _event_ts(world, i, coil_rank, spacing)
        out.append({
            "segmentation_id": segmentation_id(i), "coil_id": coil, "line_id": LINE_ID,
            "image_id": i, "event_ts": seen, "date_key": seen.date(), "defect_kind": "local",
            "cnn_dim": dim, "cnn_model_uri": world.backbone_uri,
            "pos_x_m": world.position[i][0], "pos_y_m": world.position[i][1],
            "coil_length_m": world.coil_size[coil][0], "coil_width_m": world.coil_size[coil][1],
            "campaign_id": world.campaign_of(i),
            "is_labeled": False, "ingest_ts": now, "source_version": world.source_version,
            "run_id": run_id})
    return out


def inspect(store, world, run_id: str, image_ids: Sequence[str],
            now: Optional[_dt.datetime] = None) -> int:
    """The inspection of ``image_ids`` reaches the store: one OBT row each, then their vectors
    (on Delta a vector is a column of a row that must exist). The number of images."""
    ids, now = list(image_ids), now or _dt.datetime.now(_dt.timezone.utc)
    store.append(OBT_TABLE, _rows(world, run_id, ids, now))
    store.write_embeddings(world.backbone_uri, [segmentation_id(i) for i in ids],
                           world.vectors[world.rows_of(ids)])
    return len(ids)


def prepare(store, world, run_id: str, now: Optional[_dt.datetime] = None) -> int:
    """The inspection that a run starts from (``world.inspected_first``: every image, or those
    there before the second campaign), written by :func:`inspect`; the number of images.

    The store must hold the world's layout (``steeldefect_simulator.manifest.write_layout``):
    the world's images, each on its coil, and no row of the tables a run writes
    (:data:`RUN_TABLES`). A run starts on a store of its own.
    """
    if not store.has_table(IMAGES_TABLE):
        raise ValueError("the store holds no images: write the simulator's layout first")
    placed = store.query(f"SELECT image_id, coil_id FROM {IMAGES_TABLE}")
    if dict(zip(placed["image_id"], placed["coil_id"])) != dict(world.coil_of) or \
            len(placed) != len(world.image_ids):
        raise ValueError("the store's images are not the world's, on the world's coils")
    held = [t for t in RUN_TABLES
            if store.has_table(t) and len(store.query(f"SELECT 1 AS one FROM {t} LIMIT 1"))]
    if held:
        raise ValueError(f"the store already holds rows of {', '.join(held)}: a loop run needs "
                         f"a store of its own")
    store.create_table(OBT_TABLE)
    return inspect(store, world, run_id, world.inspected_first(), now)


def embeddings(store, world, image_ids: Sequence[str]) -> np.ndarray:
    """The stored vectors of ``image_ids``, row for row, read through the contract."""
    _, vectors, _ = store.read_embeddings(model_uri=world.backbone_uri,
                                          segmentation_ids=[segmentation_id(i) for i in image_ids])
    return vectors


def score(store, world, head, classifier_version: str, image_ids: Sequence[str],
          labeled: Mapping[str, int]) -> Dict[str, Tuple[str, float]]:
    """Set in the OBT rows of ``image_ids`` the class ``head`` predicts, its confidence,
    ``classifier_version``, and the labeled images' cycles (``labeled``: image_id -> the
    cycle it was labeled at), and no severity. Returns image_id -> (class, confidence)."""
    ids = list(image_ids)
    probs = head.predict_proba(embeddings(store, world, ids))
    pred = probs.argmax(axis=1)
    predictions = {i: (world.class_names[int(k)], float(probs[n, k]))
                   for n, (i, k) in enumerate(zip(ids, pred))}
    rows = [{"segmentation_id": segmentation_id(i), "defect_type": predictions[i][0],
             "steeldefect_class_conf": predictions[i][1],
             "classifier_model_version": classifier_version, "is_labeled": i in labeled,
             "al_cycle": None if i not in labeled else int(labeled[i]),
             **dict.fromkeys(OF_THE_CLASS)} for i in ids]
    store.update(OBT_TABLE, rows, keys=("segmentation_id",))
    return predictions
