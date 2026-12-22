"""The CI's stand-in for the backbone: one synthetic vector per image of the simulator's
manifest, drawn from the image's class and its near-duplicate group.

NEU-DET's pixels are not redistributed and DINOv2's weights are not downloaded in the CI, so
the CI runs the loop on the manifest's real split, groups and coils, with these vectors in
place of DINOv2's. A vector is its class's centre, plus its group's offset (the crops of one
region lie close together, as they do in DINOv2's space), plus noise, scaled to unit length.
The rows the loop derives from them carry ``source_version = "ci-fixture"``: they test the
plumbing and the contract, not a model. This module reads the manifest's classes to draw the
vectors; no module of the loop does.
"""
from __future__ import annotations

from typing import Dict, Mapping

import numpy as np

from steeldefect_platform.contract import SOURCE_CI_FIXTURE

CI_BACKBONE = "ci-loop-synthetic-384"
CI_SOURCE = SOURCE_CI_FIXTURE
DIM = 384
#: Spreads, per dimension, of the class centres, the group offsets and the noise. With these,
#: a head trained on 1, 3, 8 and 30 labels of each class is right on about 45%, 76%, 93% and
#: 98% of the A/B slice's scored images: a learning curve, so that the gate has something to
#: decide on in the CI.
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
