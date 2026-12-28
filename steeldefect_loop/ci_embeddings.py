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
under the real head's name. This module reads the manifest's classes, to draw the vectors and to
compose two campaigns of which one may lack a class (:func:`two_campaigns`); no module of the
loop does.
"""
from __future__ import annotations

from typing import Dict, Mapping, Optional, Tuple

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
#: The campaigns of :func:`two_campaigns`: their names do not say which class appears.
CAMPAIGNS = ("sim-campaign-1", "sim-campaign-2")


def two_campaigns(frames: Mapping, alpha: float, new_class: Optional[str] = None, seed: int = 0
                  ) -> Tuple[Tuple[str, Tuple[str, ...]], Tuple[str, Tuple[str, ...]]]:
    """Two campaigns of the pool's coils on the layout ``alpha``, for ``world.in_campaigns``. The
    first is half of the coils; with ``new_class``, as many of those that hold no image of this
    class, or all of them if they are fewer. The second is the rest.

    The first is drawn at random, because the coils are not alike from the first to the last: the
    simulator fills them one after the other, without replacement, and the last ones hold what is
    left. Two halves taken in the order of the ids differ by a class: the first holds every image
    of scratches."""
    images, layout = frames["images"], frames["layouts"]
    if new_class is not None and new_class not in set(images["class_name"]):
        raise ValueError(f"no image of the manifest shows {new_class!r}")
    coil_of = layout[layout["layout_alpha"] == alpha].set_index("image_id")["coil_id"]
    pool = images[images["subset"] == "pool"]
    coil = coil_of.loc[pool["image_id"]].astype(str).to_numpy()
    coils = set(coil)
    without = sorted(coils - set(coil[(pool["class_name"] == new_class).to_numpy()]))
    drawn = np.random.default_rng([seed, 12]).permutation(without)[:len(coils) // 2]
    first = tuple(sorted(drawn.tolist()))
    return (CAMPAIGNS[0], first), (CAMPAIGNS[1], tuple(sorted(coils - set(first))))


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
