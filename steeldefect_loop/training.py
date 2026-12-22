"""The training node of the loop: a head on every label acquired so far, registered with the
images it was trained on.

It reads the labels its run acquired in ``steeldefect.labels`` (it is one of the contract's
label readers) and the stored embeddings, fits :class:`steeldefect_perception.head.PerceptionHead`, registers it in MLflow
under the loop's model name (:func:`steeldefect_perception.head.register_head`; registering
does not move ``@champion``), and writes its manifest to ``steeldefect.model_training_images``:
one row per training image with its coil, which the A/B decision job checks the slice against.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

from steeldefect_platform.contract import KEYS, LABELS_TABLE, MANIFEST_TABLE

#: The registered model of the loop's heads (``steeldefect_perception.head.REGISTERED_MODEL``).
MODEL_NAME = "steeldefect_perception"


def acquired_labels(store, run_id: str, pool: Iterable[str]) -> Tuple[List[str], np.ndarray]:
    """Every image the run ``run_id`` labeled so far, sorted, and its label. A label of an
    image outside ``pool`` raises: no test or A/B image is trained on."""
    rows = store.query(f"SELECT image_id, label FROM {LABELS_TABLE} WHERE run_id = :run_id"
                       f" ORDER BY image_id", {"run_id": run_id})
    if rows["image_id"].duplicated().any():
        raise ValueError("an image has two labels")
    ids = [str(i) for i in rows["image_id"]]
    outside = sorted(set(ids) - set(pool))
    if outside:
        raise ValueError(f"{len(outside)} labeled image(s) are not in the pool, e.g. "
                         f"{outside[:3]}: a head is trained on pool images only")
    return ids, rows["label"].to_numpy(dtype=int)


def fit(store, world, seed: int, run_id: str):
    """The head on every label the run acquired so far, and its training images (sorted)."""
    from steeldefect_loop.scoring import embeddings
    from steeldefect_perception.head import PerceptionHead

    ids, y = acquired_labels(store, run_id, world.ids("pool"))
    if not ids:
        raise ValueError("no image is labeled yet")
    head = PerceptionHead(len(world.class_names), world.backbone_uri, seed=seed)
    return head.fit(embeddings(store, world, ids), y), ids


def register(head, example: np.ndarray, model_name: str = MODEL_NAME,
             tags: Optional[Dict[str, str]] = None, experiment_id: Optional[str] = None) -> int:
    """Log and register ``head`` in an MLflow run of its own, in ``experiment_id`` (else the
    active experiment); its registry version."""
    import mlflow

    from steeldefect_perception.head import register_head

    with mlflow.start_run(experiment_id=experiment_id, run_name=(tags or {}).get("loop_step")):
        if tags:
            mlflow.set_tags(tags)
        _, version = register_head(head, example, registered_model_name=model_name)
    return int(version)


def write_manifest(store, world, model_name: str, version: int, image_ids: List[str]) -> int:
    """The training manifest of ``version``: its images and their coils."""
    rows = [{"model_name": model_name, "model_version": int(version), "image_id": i,
             "coil_id": world.coil_of[i]} for i in image_ids]
    store.create_table(MANIFEST_TABLE)
    store.merge(MANIFEST_TABLE, rows, keys=KEYS[MANIFEST_TABLE])
    return len(rows)
