"""What a loop run works on, without a label: the images of the simulator's manifest on one of
its stored coil layouts, and one embedding of each image.

The world reads, of the manifest, each image's id, subset and whether the gate scores it, and
the layout's coils and positions; nothing that tells a class (the class, the file name, the
draws of the severity rule, the true severities). The classes' names are the taxonomy
(:data:`NEU_CLASSES`, the names of ``steeldefect_simulator.coils.BASE_SEVERITY``), not a label:
which image holds which class, only the oracle knows. The layout's rows reach the store through
the simulator (``steeldefect_simulator.manifest.write_layout``), before the loop starts.

The pool's coils may come in two simulated production campaigns (:func:`in_campaigns`), one after
the other on the line. What arrives with the second is its inspection, the rows and the vectors of
its images: the layout, which says where every coil's defects lie, is in the store from the start.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import FrozenSet, Iterable, List, Mapping, Optional, Tuple

import numpy as np

#: NEU-DET's classes, in the order of their label (sorted names, as the oracle numbers them).
NEU_CLASSES: Tuple[str, ...] = (
    "crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches")
#: The coil layout of a loop run: the middle of the simulator's three class mixings.
LAYOUT_ALPHA = 1.0
#: How the name of a simulated production campaign starts, as those of the simulated coils and line
#: do: the rows of NEU-DET's images carry the dataset's own source_version, which does not say it.
CAMPAIGN_PREFIX = "sim-"


@dataclass(frozen=True)
class LoopWorld:
    """The images of a run (``image_ids``, sorted), each one's subset (``pool``,
    ``ab_slice`` or ``test``), coil and position on the layout ``alpha``; the A/B slice's
    scored images (one per near-duplicate group, each on a coil of its own); the vectors, row
    for row, of the backbone ``backbone_uri``; the source of the rows derived from them; the
    simulated production campaigns of the pool, none or two, as (name, coils) in their order."""
    image_ids: Tuple[str, ...]
    subset: Mapping[str, str]
    scored: FrozenSet[str]
    coil_of: Mapping[str, str]
    position: Mapping[str, Tuple[float, float]]
    coil_size: Mapping[str, Tuple[float, float]]
    vectors: np.ndarray
    backbone_uri: str
    source_version: str
    class_names: Tuple[str, ...]
    alpha: float
    campaigns: Tuple[Tuple[str, FrozenSet[str]], ...] = ()

    def ids(self, subset: str) -> List[str]:
        """The images of one subset, sorted."""
        return [i for i in self.image_ids if self.subset[i] == subset]

    def campaign_of(self, image_id: str) -> Optional[str]:
        """The campaign of the image's coil; None out of the pool, or without campaigns."""
        coil = self.coil_of[image_id]
        return next((name for name, coils in self.campaigns if coil in coils), None)

    def of_campaign(self, name: str) -> List[str]:
        """The images of a campaign, sorted."""
        return [i for i in self.image_ids if self.campaign_of(i) == name]

    def inspected_first(self) -> List[str]:
        """The images whose inspection is in the store when a run starts, sorted: all of them,
        or, in campaigns, those of the first one and of the A/B subset, which is the gate's and
        belongs to no campaign. No test image is inspected in campaigns."""
        if not self.campaigns:
            return list(self.image_ids)
        first, _ = self.campaigns[0]
        return sorted(self.ids("ab_slice") + self.of_campaign(first))

    def rows_of(self, image_ids) -> np.ndarray:
        """The positions of ``image_ids`` in :attr:`image_ids` (and in :attr:`vectors`)."""
        where = {i: k for k, i in enumerate(self.image_ids)}
        return np.asarray([where[i] for i in image_ids], dtype=int)


def in_campaigns(world: LoopWorld, first: Tuple[str, Iterable[str]],
                 second: Tuple[str, Iterable[str]]) -> LoopWorld:
    """``world`` with the pool's coils in two simulated production campaigns, each a name and
    its coils. The first has been inspected when a run starts; the second arrives when its first
    cycle opens. Every coil of the pool is in one of them, and no other coil."""
    (a, coils_a), (b, coils_b) = campaigns = tuple(
        (str(name), frozenset(map(str, coils))) for name, coils in (first, second))
    if a == b or not (a.startswith(CAMPAIGN_PREFIX) and b.startswith(CAMPAIGN_PREFIX)):
        raise ValueError(f"the campaigns {a!r} and {b!r} need two names that start with "
                         f"{CAMPAIGN_PREFIX!r}: they are simulated")
    pool = {world.coil_of[i] for i in world.ids("pool")}
    twice, other, lost = coils_a & coils_b, (coils_a | coils_b) - pool, pool - coils_a - coils_b
    if twice or other or lost:
        raise ValueError(f"each coil of the pool belongs to one campaign, and no other coil: "
                         f"{len(twice)} in both, {len(other)} not of the pool, {len(lost)} in none")
    return dataclasses.replace(world, campaigns=campaigns)


def from_manifest(frames: Mapping, vectors: Mapping[str, np.ndarray], backbone_uri: str,
                  source_version: str, alpha: float = LAYOUT_ALPHA,
                  class_names: Tuple[str, ...] = NEU_CLASSES) -> LoopWorld:
    """The world of the manifest ``frames`` (``steeldefect_simulator.manifest.read``) on its
    stored layout ``alpha``, with ``vectors`` (image_id -> embedding) of ``backbone_uri``.

    ``source_version`` is that of the rows the loop derives from these vectors (the OBT's).
    """
    images = frames["images"][["image_id", "subset", "slice_image"]].sort_values(
        "image_id", kind="mergesort")
    layout = frames["layouts"]
    layout = layout.loc[layout["layout_alpha"] == alpha, ["image_id", "coil_id", "pos_x_m",
                                                         "pos_y_m"]]
    coils = frames["coils"]
    coils = coils.loc[coils["layout_alpha"] == alpha, ["coil_id", "length_m", "width_m"]]
    if layout.empty:
        raise ValueError(f"the manifest has no layout for alpha {alpha}")
    ids = tuple(str(i) for i in images["image_id"])
    placed = {str(r.image_id): r for r in layout.itertuples(index=False)}
    if set(placed) != set(ids):
        raise ValueError("the layout does not place every image of the manifest once")
    missing = [i for i in ids if i not in vectors]
    if missing:
        raise ValueError(f"{len(missing)} image(s) have no vector, e.g. {missing[:3]}")
    matrix = np.stack([np.asarray(vectors[i], dtype=np.float32) for i in ids])
    if matrix.ndim != 2 or not np.isfinite(matrix).all():
        raise ValueError("the vectors must be finite and of one dimension")
    scored = images.loc[(images["subset"] == "ab_slice") & images["slice_image"].astype(bool),
                        "image_id"]
    return LoopWorld(
        image_ids=ids, subset={str(i): str(s) for i, s in zip(images["image_id"],
                                                              images["subset"])},
        scored=frozenset(str(i) for i in scored),
        coil_of={i: str(placed[i].coil_id) for i in ids},
        position={i: (float(placed[i].pos_x_m), float(placed[i].pos_y_m)) for i in ids},
        coil_size={str(r.coil_id): (float(r.length_m), float(r.width_m))
                   for r in coils.itertuples(index=False)},
        vectors=matrix, backbone_uri=backbone_uri, source_version=source_version,
        class_names=tuple(class_names), alpha=float(alpha))
