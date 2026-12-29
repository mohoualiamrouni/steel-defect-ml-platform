"""The sold pieces that hold a defect like the complaint's, as the vectors of a run see it.

:func:`look_alikes` compares one recorded defect with the others that the same run planned, by the
cosine of the vectors that the store holds of them. It names the sold pieces that hold the nearest:
the other pieces of its coil, then the ``n`` nearest of the other coils, one line a piece. It says
that two images are alike to an embedding model: never that two defects are the same, nor that they
have one cause. It reads no label and nothing of the simulator's truth.

There is always a nearest, and a cosine alone does not say what it is worth: the images of some
classes are all alike. Each line therefore carries ``common``, out of ``common_of``. The second
counts the defects of the other coils whose likeliest class is the one of the complaint's; the
first, those of them that have a defect at least this alike on a coil that is not their own. A few:
such a likeness is rare for the class. Half of them: it is the usual one.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from steeldefect_platform.contract import PLAN_DEFECTS_TABLE, PLAN_PIECES_TABLE, PLANS_TABLE
from steeldefect_platform.obt_schema import OBT_TABLE

#: The decimals of a cosine that is compared: beyond them, two ways to compute it may differ.
DECIMALS = 6
SCRAP = "scrap"


def likeliest(class_probabilities: str) -> Tuple[str, float]:
    """The class that the plan's classifier found the likeliest, and its probability."""
    return max(json.loads(class_probabilities).items(), key=lambda of: of[1])


def recorded_defects(store, run_id: str) -> pd.DataFrame:
    """The defects recorded on the coils that the run planned, by id: their coil, its plan, the
    model of their vector, and what the plan holds of them, their class probabilities, their piece
    and its quality. These are NULL for a defect that its plan does not hold, because the run was
    stopped on its way or the coil inspected again since. A defect of a coil that the run did not
    plan, such as those of the test, has a vector too, and is not here."""
    return store.query(
        f"SELECT o.segmentation_id, p.coil_id, p.plan_id, o.cnn_model_uri, d.class_probabilities,"
        f" d.piece_idx, k.grade"
        f" FROM {PLANS_TABLE} p JOIN {OBT_TABLE} o ON o.coil_id = p.coil_id"
        f" LEFT JOIN {PLAN_DEFECTS_TABLE} d ON d.plan_id = p.plan_id"
        f" AND d.segmentation_id = o.segmentation_id"
        f" LEFT JOIN {PLAN_PIECES_TABLE} k ON k.plan_id = d.plan_id AND k.piece_idx = d.piece_idx"
        f" WHERE p.run_id = :run AND o.defect_kind = 'local' ORDER BY o.segmentation_id",
        {"run": run_id})


def coils_not_planned(store, run_id: str) -> int:
    """How many coils with a recorded defect have no plan in the run: they are not compared."""
    found = store.query(
        f"SELECT COUNT(DISTINCT o.coil_id) AS n FROM {OBT_TABLE} o LEFT JOIN {PLANS_TABLE} p"
        f" ON p.coil_id = o.coil_id AND p.run_id = :run"
        f" WHERE p.plan_id IS NULL AND o.defect_kind = 'local'", {"run": run_id})
    return int(found["n"].iloc[0])


def defects_lost(store, run_id: str) -> int:
    """How many defects the plans of the run hold and the OBT does not: they are not compared."""
    found = store.query(
        f"SELECT COUNT(*) AS n FROM {PLANS_TABLE} p JOIN {PLAN_DEFECTS_TABLE} d"
        f" ON d.plan_id = p.plan_id LEFT JOIN {OBT_TABLE} o"
        f" ON o.segmentation_id = d.segmentation_id"
        f" WHERE p.run_id = :run AND o.segmentation_id IS NULL", {"run": run_id})
    return int(found["n"].iloc[0])


def unit_vectors(store, defects: pd.DataFrame) -> Tuple[np.ndarray, str]:
    """The vectors of these defects, row for row, at length 1, and the one model that made them.
    Raise ValueError if the rows do not name one model, and LookupError if the store lacks the
    vector of one of them."""
    named = defects["cnn_model_uri"]
    models = sorted(set(named.dropna()))
    if len(models) != 1 or named.isna().any():
        raise ValueError(f"the run's defects name {len(models)} embedding models {models}, and "
                         f"{int(named.isna().sum())} name none: they cannot be compared")
    try:
        _, vectors, uri = store.read_embeddings(models[0], defects["segmentation_id"].tolist())
    except KeyError as exc:
        raise LookupError(exc.args[0]) from exc
    vectors = np.asarray(vectors, dtype=np.float64)
    length = np.linalg.norm(vectors, axis=1)
    if not (np.isfinite(length) & (length > 0)).all():
        raise ValueError(f"a vector of {uri} has no direction")
    return vectors / length[:, None], uri


def nearest_elsewhere(vectors: np.ndarray, coils: Sequence[str], block: int = 256) -> np.ndarray:
    """The cosine of each defect to the most alike defect of another coil; -1 if there is none."""
    coils = np.unique(np.asarray(coils, dtype=str), return_inverse=True)[1]
    out = np.empty(len(vectors))
    for start in range(0, len(vectors), block):
        rows = slice(start, start + block)
        cosine = vectors[rows] @ vectors.T
        cosine[coils[rows][:, None] == coils[None, :]] = -1.0
        out[rows] = cosine.max(axis=1)
    return np.round(out, DECIMALS)


def look_alikes(store, run_id: str, defect_id: str, n: int) -> Dict[str, Any]:
    """The sold pieces of the run whose defects are the most alike to ``defect_id``, one line a
    piece, by its nearest defect. The piece that holds ``defect_id`` is no line.

    ``of_the_coil`` holds every other sold piece of its coil with a recorded defect,
    ``of_other_coils`` the ``n`` nearest of the other coils, and ``next`` the one that comes after,
    or None. A line names its defect, coil, plan and piece, with its ``cosine`` and its ``common``
    (see the module).

    What is left out is counted. The pieces cut out as scrap that hold a defect, with the nearest:
    all those of the coil, and those of the other coils that are at least as alike as the last line,
    or all of them if there is no line. ``in_no_piece``: the defects that no plan holds (see
    :func:`recorded_defects`). ``lost``: those that a plan holds and the OBT does not.
    ``coils_not_planned``: the coils that the run did not plan."""
    if n < 1:
        raise ValueError(f"a list has one line or more, not {n}")
    recorded = recorded_defects(store, run_id)
    held = recorded[["class_probabilities", "grade"]].notna().all(axis=1)
    found = recorded[held].reset_index(drop=True)
    at = np.flatnonzero(found["segmentation_id"] == defect_id)
    if len(at) != 1:
        raise LookupError(f"the run {run_id!r} planned {len(at)} defects {defect_id!r}, not one")
    vectors, model = unit_vectors(store, found)
    mine = found.iloc[at[0]]
    away = (found["coil_id"] != mine["coil_id"]).to_numpy()
    classes = np.array([likeliest(of)[0] for of in found["class_probabilities"]])
    of_class = away & (classes == classes[at[0]])
    elsewhere = nearest_elsewhere(vectors, found["coil_id"])[of_class]
    pieces = (found.assign(cosine=np.round(vectors @ vectors[at[0]], DECIMALS), away=away)
              .sort_values(["cosine", "segmentation_id"], ascending=[False, True], kind="mergesort")
              .drop_duplicates(["plan_id", "piece_idx"]))
    pieces = pieces[(pieces["plan_id"] != mine["plan_id"])
                    | (pieces["piece_idx"] != mine["piece_idx"])]
    scrapped = pieces["grade"] == SCRAP
    others, scrap = pieces[pieces["away"] & ~scrapped], pieces[pieces["away"] & scrapped]
    shown = others.iloc[:n]
    if len(shown):
        scrap = scrap[scrap["cosine"] >= shown["cosine"].min()]

    def lines(chosen: pd.DataFrame) -> List[Dict[str, Any]]:
        return [{"segmentation_id": r.segmentation_id, "coil_id": r.coil_id, "plan_id": r.plan_id,
                 "piece_idx": int(r.piece_idx), "cosine": float(r.cosine),
                 "common": int((elsewhere >= r.cosine).sum())}
                for r in chosen.itertuples(index=False)]

    def first(chosen: pd.DataFrame) -> Optional[Dict[str, Any]]:
        return (lines(chosen.iloc[:1]) or [None])[0]

    own_scrap = pieces[~pieces["away"] & scrapped]
    return {"defect": defect_id, "model": model, "likeliest_class": str(classes[at[0]]),
            "common_of": int(of_class.sum()),
            "of_the_coil": lines(pieces[~pieces["away"] & ~scrapped]),
            "of_other_coils": lines(shown), "next": first(others.iloc[n:]),
            "scrap_of_the_coil": {"pieces": len(own_scrap), "nearest": first(own_scrap)},
            "scrap_of_other_coils": {"pieces": len(scrap), "nearest": first(scrap)},
            "in_no_piece": int((~held).sum()), "lost": defects_lost(store, run_id),
            "coils_not_planned": coils_not_planned(store, run_id)}
