"""The A/B slice of one decision: the champion and a challenger scored on the frozen scored
images of the A/B subset.

The slice holds the scored images of the simulator's A/B subset: one image per near-duplicate
group, drawn when the manifest was built, each group on a coil of its own, so that the gate's
unit of independence, the coil, holds one scored image (a coil of the A/B subset holds 1 to 21
images; the others are scored by no one). The labels come from the oracle, which gives
these images' labels and no other. Each challenger gets its own ``eval_dataset_id``: the
decision job takes one decision per challenger and slice.
"""
from __future__ import annotations

import datetime as _dt
from typing import Optional

from steeldefect_platform.contract import KEYS, SLICES_TABLE

SAMPLING_FRAME = ("the A/B subset of the simulator's manifest: one image per near-duplicate "
                  "group, each on a coil of its own")


def eval_dataset_id(run_id: str, cycle: int) -> str:
    return f"{run_id}-c{cycle}"


def write_slice(store, world, oracle, champion, challenger, champion_version: int,
                challenger_version: int, dataset_id: str,
                now: Optional[_dt.datetime] = None) -> int:
    """Score the slice with both heads and write its rows under ``dataset_id``; the number
    of images."""
    from steeldefect_loop.scoring import embeddings

    ids = sorted(world.scored)
    X = embeddings(store, world, ids)
    truth = oracle.evaluation_labels(ids)
    now = now or _dt.datetime.now(_dt.timezone.utc)
    pa, pb = champion.predict_proba(X), challenger.predict_proba(X)
    rows = []
    for n, i in enumerate(ids):
        a, b = int(pa[n].argmax()), int(pb[n].argmax())
        rows.append({"eval_dataset_id": dataset_id, "image_id": i, "coil_id": world.coil_of[i],
                     "sampling_frame": SAMPLING_FRAME, "label": truth[i],
                     "label_name": world.class_names[truth[i]],
                     "model_a_version": int(champion_version), "pred_a": a,
                     "confidence_a": float(pa[n, a]),
                     "model_b_version": int(challenger_version), "pred_b": b,
                     "confidence_b": float(pb[n, b]), "scored_ts": now})
    store.create_table(SLICES_TABLE)
    store.merge(SLICES_TABLE, rows, keys=KEYS[SLICES_TABLE])
    return len(rows)
