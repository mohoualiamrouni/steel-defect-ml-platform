"""A small NEU-like dataset for the simulator's tests: six classes of 50 images, their files,
digests, boxes and a few near-duplicate groups. No pixel: the simulator needs none past the
near-duplicate search, which has its own tests."""
import hashlib

import numpy as np
import pytest

from steeldefect_simulator.annotations import ImageBoxes

CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]
PER_CLASS = {"pool": 30, "ab_slice": 10, "test": 10}
N_PER_CLASS = sum(PER_CLASS.values())
#: Near-duplicate groups, by index: within classes, chains and a pair of identical files.
GROUP_EDGES = [(0, 1), (1, 7), (60, 99), (120, 121), (122, 123), (250, 251), (251, 290)]


@pytest.fixture
def dataset():
    from steeldefect_simulator import neardup

    rng = np.random.default_rng(7)
    labels = np.repeat(np.arange(len(CLASSES)), N_PER_CLASS)
    files = [f"{CLASSES[c]}/{CLASSES[c]}_{k}.jpg" for c in range(len(CLASSES))
             for k in range(N_PER_CLASS)]
    digests = [hashlib.sha256(f.encode()).hexdigest() for f in files]
    digests[121] = digests[120]                      # two identical files, as in NEU-DET
    boxes = [ImageBoxes(n_boxes=int(rng.integers(1, 5)), n_other_class=int(rng.integers(0, 2)),
                        area=float(rng.uniform(0.02, 1.0))) for _ in files]
    groups = neardup.groups(len(files), GROUP_EDGES)
    return {"labels": labels, "class_names": [CLASSES[c] for c in labels], "files": files,
            "digests": digests, "boxes": boxes, "groups": groups}
