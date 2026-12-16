"""A small seeded run of the data contract, for the CI: coils, images, defects with their
embeddings, the oracle's labels, two training manifests and an evaluation slice.

Every row carries ``source_version = "ci-fixture"``: the fixture tests the plumbing and the
contract, not a model. Its embeddings come from no backbone: each image's vector is its
class centroid plus noise, under the model URI :data:`FIXTURE_BACKBONE`. The coils are split
into training, validation and test coils; the slice holds one image per test coil, and the
manifests only training images, so the slice is independent of both models.

    store = SQLiteStore(tmp_path); run = build_fixture(store, seed=0)
"""
from __future__ import annotations

import datetime as _dt
from typing import Any, Dict, List

import numpy as np

from steeldefect_platform.contract import (
    COILS_TABLE, IMAGES_TABLE, LABELS_TABLE, MANIFEST_TABLE, SLICES_TABLE, SOURCE_CI_FIXTURE,
)
from steeldefect_platform.obt_schema import OBT_TABLE

FIXTURE_BACKBONE = "ci-fixture-backbone"
FIXTURE_MODEL = "fixture_classifier"
EVAL_DATASET_ID = "ci-fixture-eval"
MODEL_A_VERSION, MODEL_B_VERSION = 1, 2


def build_fixture(store, seed: int = 0, n_coils: int = 30, images_per_coil: int = 3,
                  n_classes: int = 4, dim: int = 16, accuracy_a: float = 0.6,
                  accuracy_b: float = 0.75) -> Dict[str, Any]:
    """Write a consistent run into ``store`` and describe it.

    Coils are split 60 / 20 / 20 % into training, validation and test coils. Model A was
    trained on the images of half the training coils, B on all of them; on the slice, A's
    prediction is right with probability ``accuracy_a`` and B's with ``accuracy_b``. All
    draws come from ``seed``, the times of the defects included; only the times the rows
    are written at, which the checksums leave out, differ between two runs.
    """
    if n_coils < 5:
        raise ValueError("the fixture needs at least 5 coils, for three subsets")
    rng = np.random.default_rng(seed)
    run_id = f"ci-fixture-{seed}"
    now = _dt.datetime.now(_dt.timezone.utc)       # when the rows are written: volatile
    day = _dt.date(2026, 1, 1)
    start = _dt.datetime(2026, 1, 1, 6, 0, tzinfo=_dt.timezone.utc)
    src = {"source_version": SOURCE_CI_FIXTURE, "run_id": run_id}

    coil_ids = [f"fx{seed}-c{j:03d}" for j in range(n_coils)]
    order = rng.permutation(n_coils)
    n_train, n_val = int(0.6 * n_coils), int(0.2 * n_coils)
    split = {coil_ids[j]: ("train" if r < n_train else "val" if r < n_train + n_val else "test")
             for r, j in enumerate(order)}
    coils = [{"coil_id": c, "line_id": f"L{1 + j % 2}",
              "length_m": float(np.round(rng.uniform(800, 1500), 3)),
              "width_m": float(np.round(rng.uniform(1.0, 1.6), 3)),
              "grade": str(rng.choice(["A", "B", "C"])),
              "customer": str(rng.choice(["AUTO", "ENERGY"])), "created_ts": now, **src}
             for j, c in enumerate(coil_ids)]

    images, defects, truth = [], [], {}
    for coil in coils:
        for k in range(images_per_coil):
            image_id = f"{coil['coil_id']}-i{k}"
            x = float(np.round(rng.uniform(0, coil["length_m"]), 3))
            y = float(np.round(rng.uniform(0, coil["width_m"]), 3))
            truth[image_id] = int(rng.integers(n_classes))
            seen = start + _dt.timedelta(seconds=int(rng.integers(0, 12 * 3600)))
            images.append({"image_id": image_id, "coil_id": coil["coil_id"], "pos_x_m": x,
                           "pos_y_m": y, "image_uri": f"fixture://{image_id}.png",
                           "dataset": SOURCE_CI_FIXTURE, "split": split[coil["coil_id"]],
                           "created_ts": now, **src})
            defects.append({"segmentation_id": f"{image_id}-s0", "coil_id": coil["coil_id"],
                            "line_id": coil["line_id"], "image_id": image_id,
                            "event_ts": seen, "date_key": day, "defect_kind": "local",
                            "pos_x_m": x, "pos_y_m": y, "coil_length_m": coil["length_m"],
                            "coil_width_m": coil["width_m"], "cnn_dim": dim,
                            "cnn_model_uri": FIXTURE_BACKBONE,
                            "is_labeled": split[coil["coil_id"]] == "train", "al_cycle": 0,
                            "ingest_ts": now, **src})

    centroids = rng.normal(0.0, 1.0, size=(n_classes, dim))
    vectors = np.stack([centroids[truth[d["image_id"]]] + rng.normal(0.0, 0.5, dim)
                        for d in defects]).astype(np.float32)

    train_images = [i for i in images if i["split"] == "train"]
    labels = [{"image_id": i["image_id"], "al_cycle": 0, "label": truth[i["image_id"]],
               "label_name": f"class_{truth[i['image_id']]}", "labeler": "oracle:ci-fixture",
               "labeled_ts": now, **src} for i in train_images]
    train_coils = sorted({i["coil_id"] for i in train_images})
    half = set(train_coils[: len(train_coils) // 2])
    manifests = ([{"model_name": FIXTURE_MODEL, "model_version": MODEL_A_VERSION,
                   "image_id": i["image_id"], "coil_id": i["coil_id"]}
                  for i in train_images if i["coil_id"] in half]
                 + [{"model_name": FIXTURE_MODEL, "model_version": MODEL_B_VERSION,
                     "image_id": i["image_id"], "coil_id": i["coil_id"]}
                    for i in train_images])

    slice_rows: List[Dict[str, Any]] = []
    for coil_id in sorted(c for c in coil_ids if split[c] == "test"):
        image_id = f"{coil_id}-i0"
        label = truth[image_id]
        row = {"eval_dataset_id": EVAL_DATASET_ID, "image_id": image_id, "coil_id": coil_id,
               "sampling_frame": "one image per test coil, ci-fixture", "label": label,
               "label_name": f"class_{label}", "scored_ts": now}
        for tag, version, accuracy in (("a", MODEL_A_VERSION, accuracy_a),
                                       ("b", MODEL_B_VERSION, accuracy_b)):
            right = rng.random() < accuracy
            row[f"model_{tag}_version"] = version
            row[f"pred_{tag}"] = label if right else int((label + 1 + rng.integers(n_classes - 1))
                                                         % n_classes)
            row[f"confidence_{tag}"] = float(np.round(rng.uniform(0.5, 1.0), 6))
        slice_rows.append(row)

    for table, rows in ((COILS_TABLE, coils), (IMAGES_TABLE, images), (OBT_TABLE, defects),
                        (LABELS_TABLE, labels), (MANIFEST_TABLE, manifests),
                        (SLICES_TABLE, slice_rows)):
        store.create_table(table)
        store.append(table, rows)
    store.write_embeddings(FIXTURE_BACKBONE, [d["segmentation_id"] for d in defects], vectors)
    return {"run_id": run_id, "model_name": FIXTURE_MODEL, "eval_dataset_id": EVAL_DATASET_ID,
            "model_a_version": MODEL_A_VERSION, "model_b_version": MODEL_B_VERSION,
            "rows": {COILS_TABLE: len(coils), IMAGES_TABLE: len(images),
                     OBT_TABLE: len(defects), LABELS_TABLE: len(labels),
                     MANIFEST_TABLE: len(manifests), SLICES_TABLE: len(slice_rows)}}
