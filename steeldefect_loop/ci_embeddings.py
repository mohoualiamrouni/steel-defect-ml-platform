"""The CI's stand-in for the backbone: one synthetic vector per image of the simulator's
manifest, drawn from the image's class and its near-duplicate group.

NEU-DET's pixels are not redistributed and DINOv2's weights are not downloaded in the CI, so
the CI runs the loop on the manifest's split, near-duplicate groups and simulated coils, with
these vectors in place of DINOv2's. A vector is its class's centre, plus its group's offset (the
crops of one region lie close together: in DINOv2's space an image and its crop shifted by 8
pixels have a median cosine of 0.967, above the 0.923 of an image's nearest other image,
``docs/simulator.md``), plus noise, scaled to unit length.

They test the plumbing and the contract, not a model. The OBT rows and the champion moves the
loop derives from them carry ``source_version = "ci-fixture"``; the candidates, manifests,
slices and decisions have no such column, and name heads registered as :data:`CI_MODEL`, never
under the real head's name. This module reads the manifest's classes to draw the vectors; no
module of the loop does.
"""
from __future__ import annotations

from typing import Dict, Mapping

import numpy as np

from steeldefect_platform.contract import SOURCE_CI_FIXTURE

CI_BACKBONE = "ci-loop-synthetic-384"
CI_SOURCE = SOURCE_CI_FIXTURE
#: The registered model of the heads trained on these vectors.
CI_MODEL = "steeldefect_perception_ci"
DIM = 384
#: Spreads, per dimension, of the class centres, the group offsets and the noise. With these,
#: a head trained on the oracle's initial set of 1, 3, 8 or 30 images of each class is right on
#: about 46%, 74%, 92% and 98% of the A/B slice's 188 scored images (means over 20 seeds): a
#: learning curve, so that the gate has something to decide on in the CI.
CLASS_SPREAD, GROUP_SPREAD, NOISE = 0.3, 0.5, 1.0


def synthetic_vectors(frames: Mapping, dim: int = DIM, seed: int = 0,
                      class_spread: float = CLASS_SPREAD, group_spread: float = GROUP_SPREAD,
                      noise: float = NOISE) -> Dict[str, np.ndarray]:
    """image_id -> a unit vector of ``dim`` float32, for every image of ``frames``
    (``steeldefect_simulator.manifest.read``); the same for the same seed."""
    images = frames["images"].sort_values("image_id", kind="mergesort")
    rng = np.random.default_rng([seed, 11])
    centres = {c: rng.normal(0.0, class_spread, dim) for c in sorted(images["class_name"].unique())}
    offsets = {g: rng.normal(0.0, group_spread, dim) for g in sorted(images["group"].unique())}
    out: Dict[str, np.ndarray] = {}
    for image_id, cls, group in zip(images["image_id"], images["class_name"], images["group"]):
        v = centres[cls] + offsets[group] + rng.normal(0.0, noise, dim)
        out[str(image_id)] = (v / np.linalg.norm(v)).astype(np.float32)
    return out
