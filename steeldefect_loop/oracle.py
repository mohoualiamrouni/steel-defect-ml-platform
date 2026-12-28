"""The annotator of the simulation: it holds the labels and gives out only what an annotator
would.

Asked for pool images, it writes their labels to ``steeldefect.labels`` with the cycle that
asked, once per image. Asked by the gate, it gives the labels of the A/B slice's scored images,
which the slice table carries. It gives nothing else: no test image, no pool image twice, no
image outside the pool and the slice. The initial labeled set is its own draw (a few images of
each class, as an annotation campaign that starts from examples of every known defect), so that
no other module needs the classes to make it.

With NEU-DET the labels are the dataset's real ones, read from the simulator's manifest; the
annotator is simulated (``labeler`` says so on every row).
"""
from __future__ import annotations

import datetime as _dt
from typing import Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np

from steeldefect_platform.contract import KEYS, LABELS_TABLE

#: The labeler of the rows this oracle writes from NEU-DET's labels.
NEU_LABELER = "oracle-neu"
#: The source of the labels: NEU-DET's own (the images are real, so are their labels).
NEU_SOURCE = "neu-det-v1"
#: The random stream of a seed's initial set.
INITIAL_STREAM = 3


class Oracle:
    """The labels of ``truth`` (image_id -> class index into ``class_names``), given out for
    the pool images (``pool_ids``) and the slice's scored images (``evaluation_ids``)."""

    def __init__(self, truth: Mapping[str, int], class_names: Sequence[str],
                 pool_ids: Iterable[str], evaluation_ids: Iterable[str],
                 labeler: str = NEU_LABELER, source_version: str = NEU_SOURCE):
        self._truth = dict(truth)
        self.class_names = tuple(class_names)
        self.pool_ids = frozenset(pool_ids)
        self.evaluation_ids = frozenset(evaluation_ids)
        if self.pool_ids & self.evaluation_ids:
            raise ValueError("an image is both in the pool and in the evaluation slice")
        missing = (self.pool_ids | self.evaluation_ids) - set(self._truth)
        if missing:
            raise ValueError(f"{len(missing)} image(s) have no label, e.g. {sorted(missing)[:3]}")
        if any(not 0 <= k < len(self.class_names) for k in self._truth.values()):
            raise ValueError("a label lies outside the class names")
        self.labeler, self.source_version = labeler, source_version

    @classmethod
    def from_manifest(cls, frames: Mapping, labeler: str = NEU_LABELER,
                      source_version: str = NEU_SOURCE) -> "Oracle":
        """The oracle of the simulator's manifest (``steeldefect_simulator.manifest.read``):
        the classes in sorted order, the pool, and the A/B slice's scored images."""
        images = frames["images"]
        class_names = sorted(images["class_name"].unique())
        index = {name: k for k, name in enumerate(class_names)}
        truth = {i: index[c] for i, c in zip(images["image_id"], images["class_name"])}
        pool = images.loc[images["subset"] == "pool", "image_id"]
        scored = images.loc[(images["subset"] == "ab_slice")
                            & images["slice_image"].astype(bool), "image_id"]
        return cls(truth, class_names, pool, scored, labeler, source_version)

    def initial_set(self, per_class: int, seed: int,
                    among: Optional[Iterable[str]] = None) -> List[str]:
        """``per_class`` pool images of each class, drawn at random from the seed's stream,
        classes in order; the image ids, sorted. ``among``: the images inspected so far, to
        draw from these alone; a class that none of them shows has no example yet, and is
        left out."""
        if per_class < 1:
            raise ValueError("the initial set needs at least one image per class")
        rng = np.random.default_rng([seed, INITIAL_STREAM])
        there = self.pool_ids if among is None else self.pool_ids.intersection(among)
        out: List[str] = []
        for k in range(len(self.class_names)):
            members = sorted(i for i in there if self._truth[i] == k)
            if among is not None and not members:
                continue
            if len(members) < per_class:
                where = "in the pool" if among is None else "among those inspected so far"
                raise ValueError(f"class {self.class_names[k]} has {len(members)} images {where}")
            out += rng.choice(members, size=per_class, replace=False).tolist()
        return sorted(out)

    def labels_in(self, store) -> int:
        """How many labels the store holds already, from any run."""
        if not store.has_table(LABELS_TABLE):
            return 0
        return int(store.query(f"SELECT COUNT(*) AS n FROM {LABELS_TABLE}")["n"].iloc[0])

    def label(self, store, image_ids: Sequence[str], al_cycle: int, run_id: str,
              now: Optional[_dt.datetime] = None) -> int:
        """Write the labels of ``image_ids`` to the labels table at ``al_cycle``; the number
        written. Refuses an image outside the pool, one asked twice, one labeled before."""
        ids = [str(i) for i in image_ids]
        if len(set(ids)) != len(ids):
            raise ValueError("an image is asked for twice")
        outside = sorted(set(ids) - self.pool_ids)
        if outside:
            raise ValueError(f"{len(outside)} image(s) are not in the pool, e.g. {outside[:3]}: "
                             f"the oracle labels pool images only")
        store.create_table(LABELS_TABLE)
        store.temp_view("oracle_asked", [(i,) for i in ids], "image_id STRING")
        before = store.query(f"SELECT DISTINCT l.image_id AS image_id FROM {LABELS_TABLE} l"
                             f" JOIN oracle_asked a ON a.image_id = l.image_id")
        if len(before):
            raise ValueError(f"{len(before)} image(s) were labeled before, e.g. "
                             f"{sorted(before['image_id'])[:3]}")
        now = now or _dt.datetime.now(_dt.timezone.utc)
        rows = [{"image_id": i, "al_cycle": int(al_cycle), "label": self._truth[i],
                 "label_name": self.class_names[self._truth[i]], "labeler": self.labeler,
                 "labeled_ts": now, "source_version": self.source_version, "run_id": run_id}
                for i in ids]
        if rows:
            store.merge(LABELS_TABLE, rows, keys=KEYS[LABELS_TABLE])
        return len(rows)

    def evaluation_labels(self, image_ids: Sequence[str]) -> Dict[str, int]:
        """The labels of scored slice images, for the slice table; refuses any other image."""
        outside = sorted(set(map(str, image_ids)) - self.evaluation_ids)
        if outside:
            raise ValueError(f"{len(outside)} image(s) are not scored images of the A/B slice, "
                             f"e.g. {outside[:3]}")
        return {str(i): self._truth[str(i)] for i in image_ids}
