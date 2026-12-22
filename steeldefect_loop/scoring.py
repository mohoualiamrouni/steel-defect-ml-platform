"""The perception step of the loop: one OBT row per image, its embedding, and the champion's
prediction.

NEU-DET's images each show one defect, so an image is one defect row of the OBT, segmentation
``<image_id>-s0``. :func:`prepare` writes the rows and stores the backbone's vectors through
the contract (a Parquet file on the local store, the OBT's ``cnn_vector`` on Delta); every
later step reads them back from the store. :func:`score` sets, in the rows of the images
scored, and in no other column, the class the champion predicts (``defect_type``), its
confidence, the champion's registry version (``classifier_model_version``; ``cnn_model_uri``
names the backbone), and whether the image is labeled with the cycle it was labeled at
(``is_labeled``, ``al_cycle``: NULL for an image not labeled).

The simulator has no clock. A row's ``event_ts`` is :data:`EPOCH`, plus ten minutes per coil
in the order of the coil ids, plus the image's distance from the head of its coil at
:data:`LINE_SPEED_M_S`: the same in every run, and in coil order along one line.
"""
from __future__ import annotations

import datetime as _dt
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from steeldefect_platform.contract import IMAGES_TABLE
from steeldefect_platform.obt_schema import OBT_TABLE

LINE_ID = "sim-line-1"
EPOCH = _dt.datetime(2026, 1, 1, tzinfo=_dt.timezone.utc)
LINE_SPEED_M_S = 2.0
MINUTES_PER_COIL = 10
SEGMENTATION_SUFFIX = "-s0"


def segmentation_id(image_id: str) -> str:
    return f"{image_id}{SEGMENTATION_SUFFIX}"


def _event_ts(world, image_id: str, coil_rank: Mapping[str, int]) -> _dt.datetime:
    coil = world.coil_of[image_id]
    return (EPOCH + _dt.timedelta(minutes=MINUTES_PER_COIL * coil_rank[coil])
            + _dt.timedelta(seconds=round(world.position[image_id][0] / LINE_SPEED_M_S, 3)))


def _rows(world, run_id: str, now: _dt.datetime) -> List[Dict]:
    coil_rank = {c: k for k, c in enumerate(sorted(world.coil_size))}
    dim = int(world.vectors.shape[1])
    out = []
    for i in world.image_ids:
        coil = world.coil_of[i]
        seen = _event_ts(world, i, coil_rank)
        out.append({
            "segmentation_id": segmentation_id(i), "coil_id": coil, "line_id": LINE_ID,
            "image_id": i, "event_ts": seen, "date_key": seen.date(), "defect_kind": "local",
            "cnn_dim": dim, "cnn_model_uri": world.backbone_uri,
            "pos_x_m": world.position[i][0], "pos_y_m": world.position[i][1],
            "coil_length_m": world.coil_size[coil][0], "coil_width_m": world.coil_size[coil][1],
            "is_labeled": False, "ingest_ts": now, "source_version": world.source_version,
            "run_id": run_id})
    return out


def prepare(store, world, run_id: str, now: Optional[_dt.datetime] = None) -> int:
    """One OBT row per image, and the images' vectors; the number of images.

    The store must hold the world's layout (``steeldefect_simulator.manifest.write_layout``):
    the world's images, each on its coil, and no defect yet. A run starts on a store of its
    own.
    """
    if not store.has_table(IMAGES_TABLE):
        raise ValueError("the store holds no images: write the simulator's layout first")
    placed = store.query(f"SELECT image_id, coil_id FROM {IMAGES_TABLE}")
    if dict(zip(placed["image_id"], placed["coil_id"])) != dict(world.coil_of) or \
            len(placed) != len(world.image_ids):
        raise ValueError("the store's images are not the world's, on the world's coils")
    if store.has_table(OBT_TABLE) and len(store.query(f"SELECT segmentation_id FROM {OBT_TABLE}"
                                                      f" LIMIT 1")):
        raise ValueError("the store already holds defects: a loop run needs a store of its own")
    now = now or _dt.datetime.now(_dt.timezone.utc)
    store.create_table(OBT_TABLE)
    store.append(OBT_TABLE, _rows(world, run_id, now))
    store.write_embeddings(world.backbone_uri, [segmentation_id(i) for i in world.image_ids],
                           world.vectors)
    return len(world.image_ids)


def embeddings(store, world, image_ids: Sequence[str]) -> np.ndarray:
    """The stored vectors of ``image_ids``, row for row, read through the contract."""
    _, vectors, _ = store.read_embeddings(model_uri=world.backbone_uri,
                                          segmentation_ids=[segmentation_id(i) for i in image_ids])
    return vectors


def score(store, world, head, classifier_version: str, image_ids: Sequence[str],
          labeled: Mapping[str, int]) -> Dict[str, Tuple[str, float]]:
    """Set in the OBT rows of ``image_ids`` the class ``head`` predicts, its confidence,
    ``classifier_version``, and the labeled images' cycles (``labeled``: image_id -> the
    cycle it was labeled at). Returns image_id -> (class, confidence)."""
    ids = list(image_ids)
    probs = head.predict_proba(embeddings(store, world, ids))
    pred = probs.argmax(axis=1)
    predictions = {i: (world.class_names[int(k)], float(probs[n, k]))
                   for n, (i, k) in enumerate(zip(ids, pred))}
    rows = [{"segmentation_id": segmentation_id(i), "defect_type": predictions[i][0],
             "steeldefect_class_conf": predictions[i][1],
             "classifier_model_version": classifier_version, "is_labeled": i in labeled,
             "al_cycle": None if i not in labeled else int(labeled[i])} for i in ids]
    store.update(OBT_TABLE, rows, keys=("segmentation_id",))
    return predictions
