"""The data contract of the inspection loop: its tables, how their rows tie together, and
the invariants a run keeps.

The pipelines exchange rows, not files: coils, images, defects (the OBT), labels, and the
tables of the promotion gate and of the monitors. Each table has a key; each derived row
names where it comes from (``source_version``) and the run that wrote it (``run_id``). Five
invariants hold after every run, and :func:`violations` lists the ones that do not:

1. **Keys.** No two rows share a key; an image belongs to a coil of the store, a defect to
   an image (and to that image's coil), a label to an image.
2. **One embedding space per read.** The vectors of one read come from one model and have
   that model's dimension (:func:`steeldefect_platform.storage.one_embedding_space`); every
   stored vector belongs to a defect of the OBT.
3. **Provenance.** Every row of a table that has ``source_version`` fills it, and outside a
   production store no row carries the production prefix.
4. **No label leakage.** No image, and no coil, of an evaluation slice is in a training
   manifest, and no image of a held-out split (:data:`HELD_OUT_SPLITS`: the test, the A/B
   subset). Only the modules of :data:`LABEL_READERS` read ``steeldefect.labels``, and
   only those of :data:`TRUTH_READERS` the coil simulator's truth (:data:`TRUTH_TABLES`)
   (``tests/test_contract_readers.py`` checks the code).
5. **Determinism.** :func:`checksums` digests each table without its volatile columns
   (:data:`VOLATILE`: times, random ids): two runs with the same seed give the same digests.

Schema evolution adds columns and never removes or renames one (``Store.add_columns``).
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from steeldefect_platform.obt_schema import COMPANION_DDL, OBT_TABLE, SOURCE_PROD_PREFIX

COILS_TABLE = "steeldefect.coils"
IMAGES_TABLE = "steeldefect.images"
LABELS_TABLE = "steeldefect.labels"
DRIFT_TABLE = "steeldefect.drift_checks"
DRIFT_COILS_TABLE = "steeldefect.drift_check_coils"
DRIFT_ROWS_TABLE = "steeldefect.drift_check_rows"
SLICES_TABLE = "steeldefect.ab_eval_slices"
MANIFEST_TABLE = "steeldefect.model_training_images"
DECISIONS_TABLE = "steeldefect.ab_decisions"
DECISION_IMAGES_TABLE = "steeldefect.ab_decision_images"
CHAMPION_MOVES_TABLE = "steeldefect.champion_moves"
SIM_COILS_TABLE = "steeldefect.sim_coils"
SIM_IMAGES_TABLE = "steeldefect.sim_images"
SIM_FLATNESS_TABLE = "steeldefect.sim_flatness"
#: The coil simulator's truth: what the coils are made of, the true severities, the
#: flatness profiles. Read only by the modules of TRUTH_READERS.
TRUTH_TABLES: Tuple[str, ...] = (SIM_COILS_TABLE, SIM_IMAGES_TABLE, SIM_FLATNESS_TABLE)

#: The source_version of rows a CI fixture writes: never a production prefix.
SOURCE_CI_FIXTURE = "ci-fixture"
#: The splits of steeldefect.images whose images no training manifest may hold: the test,
#: and the A/B subset (the coil simulator's), scored by the gate or kept out of everything.
HELD_OUT_SPLITS: Tuple[str, ...] = ("test", "ab_slice")

#: Each table's key: no two rows share it, and no row leaves part of it NULL.
KEYS: Dict[str, Tuple[str, ...]] = {
    COILS_TABLE: ("coil_id",),
    IMAGES_TABLE: ("image_id",),
    OBT_TABLE: ("segmentation_id",),
    LABELS_TABLE: ("image_id", "al_cycle"),
    DRIFT_TABLE: ("run_id", "cohort"),
    DRIFT_COILS_TABLE: ("run_id", "cohort", "role", "coil_id"),
    DRIFT_ROWS_TABLE: ("run_id", "cohort", "segmentation_id"),
    SLICES_TABLE: ("eval_dataset_id", "image_id"),
    MANIFEST_TABLE: ("model_name", "model_version", "image_id"),
    DECISION_IMAGES_TABLE: ("decision_id", "image_id"),
    CHAMPION_MOVES_TABLE: ("move_id",),
    "steeldefect.al_candidates": ("al_cycle", "segmentation_id"),
    "steeldefect.cutting_plans": ("plan_id",),
    "steeldefect.cutting_plan_pieces": ("plan_id", "piece_idx"),
    SIM_COILS_TABLE: ("coil_id",),
    SIM_IMAGES_TABLE: ("image_id",),
    SIM_FLATNESS_TABLE: ("coil_id",),
}

#: (table, column) -> (table, column): every non-NULL value of the first is in the second.
REFERENCES: Tuple[Tuple[str, str, str, str], ...] = (
    (IMAGES_TABLE, "coil_id", COILS_TABLE, "coil_id"),
    (OBT_TABLE, "image_id", IMAGES_TABLE, "image_id"),
    (OBT_TABLE, "coil_id", COILS_TABLE, "coil_id"),
    (LABELS_TABLE, "image_id", IMAGES_TABLE, "image_id"),
    (SIM_COILS_TABLE, "coil_id", COILS_TABLE, "coil_id"),
    (SIM_IMAGES_TABLE, "image_id", IMAGES_TABLE, "image_id"),
    (SIM_IMAGES_TABLE, "coil_id", COILS_TABLE, "coil_id"),
    (SIM_FLATNESS_TABLE, "coil_id", COILS_TABLE, "coil_id"),
    (DRIFT_COILS_TABLE, "coil_id", COILS_TABLE, "coil_id"),
    (DRIFT_ROWS_TABLE, "segmentation_id", OBT_TABLE, "segmentation_id"),
)

#: Columns that differ between two runs with the same seed: left out of the checksums.
VOLATILE: Dict[str, Tuple[str, ...]] = {
    COILS_TABLE: ("created_ts",),
    IMAGES_TABLE: ("created_ts",),
    OBT_TABLE: ("ingest_ts",),
    LABELS_TABLE: ("labeled_ts",),
    DRIFT_TABLE: ("checked_ts",),
    SLICES_TABLE: ("scored_ts",),
    DECISIONS_TABLE: ("decision_id", "event_ts"),
    DECISION_IMAGES_TABLE: ("decision_id",),
    CHAMPION_MOVES_TABLE: ("moved_ts",),
    "steeldefect.al_candidates": ("created_ts",),
    "steeldefect.cutting_plans": ("created_ts",),
    "steeldefect.novelty_candidates": ("created_ts",),
    "steeldefect.defect_regrouping": ("created_ts",),
    SIM_COILS_TABLE: ("created_ts",),
    SIM_IMAGES_TABLE: ("created_ts",),
    SIM_FLATNESS_TABLE: ("created_ts",),
}

#: The tables :func:`checksums` digests by default.
CHECKSUM_TABLES: Tuple[str, ...] = (
    COILS_TABLE, IMAGES_TABLE, OBT_TABLE, LABELS_TABLE, DRIFT_TABLE, DRIFT_COILS_TABLE,
    DRIFT_ROWS_TABLE, SLICES_TABLE, MANIFEST_TABLE, DECISIONS_TABLE, DECISION_IMAGES_TABLE,
    CHAMPION_MOVES_TABLE, *TRUTH_TABLES,
)

#: The only modules that read steeldefect.labels: the contract itself, the CI fixture, which
#: writes the labels of its synthetic run, and the loop's annotation oracle and training node.
LABEL_READERS: Tuple[str, ...] = (
    "steeldefect_platform/contract.py",
    "steeldefect_platform/fixture.py",
    "steeldefect_loop/oracle.py",
    "steeldefect_loop/training.py",
)

#: The only modules that read the simulator's truth, in TRUTH_TABLES, in its manifest or through
#: steeldefect_decision.truth: the contract, the simulator, which writes it, and what scores
#: against it, the cutting regret.
TRUTH_READERS: Tuple[str, ...] = (
    "steeldefect_platform/contract.py",
    "steeldefect_simulator/coils.py",
    "steeldefect_simulator/manifest.py",
    "steeldefect_decision/truth.py",
    "steeldefect_decision/regret.py",
    "steeldefect_decision/study.py",
    "steeldefect_decision/pilot.py",
    "steeldefect_decision/h9.py",
    "experiments/neu/run_regret_pilot_neu.py",
    "experiments/neu/run_regret_pilot_after_neu.py",
    "experiments/neu/run_regret_neu.py",
)


def _count(store, sql: str, params: Dict[str, Any] = None) -> int:
    return int(store.query(sql, params or {}).iloc[0, 0])


def key_violations(store) -> List[str]:
    """Keys held by more than one row, or left partly NULL."""
    out = []
    for table, keys in KEYS.items():
        if not store.has_table(table):
            continue
        cols = ", ".join(keys)
        dup = store.query(f"SELECT {cols}, COUNT(*) AS n FROM {table} GROUP BY {cols}"
                          f" HAVING COUNT(*) > 1")
        if len(dup):
            first = dict(dup.iloc[0][list(keys)])
            out.append(f"keys: {len(dup)} key(s) ({cols}) of {table} are held by more than "
                       f"one row, e.g. {first}")
        nulls = _count(store, f"SELECT COUNT(*) FROM {table} WHERE "
                       + " OR ".join(f"{k} IS NULL" for k in keys))
        if nulls:
            out.append(f"keys: {nulls} row(s) of {table} leave part of the key ({cols}) NULL")
    return out


def reference_violations(store) -> List[str]:
    """Rows that point at a coil or an image the store does not hold, and defects whose
    coil is not their image's."""
    out = []
    for child, column, parent, parent_column in REFERENCES:
        if not store.has_table(child):
            continue
        if not store.has_table(parent):
            n = _count(store, f"SELECT COUNT(*) FROM {child} WHERE {column} IS NOT NULL")
            if n:
                out.append(f"keys: {n} row(s) of {child} name a {column}, and {parent} "
                           f"does not exist")
            continue
        n = _count(store, f"SELECT COUNT(*) FROM {child} c LEFT JOIN {parent} p"
                          f" ON c.{column} = p.{parent_column}"
                          f" WHERE c.{column} IS NOT NULL AND p.{parent_column} IS NULL")
        if n:
            out.append(f"keys: {n} row(s) of {child} name a {column} that {parent} does "
                       f"not hold")
    if store.has_table(OBT_TABLE):
        n = _count(store, f"SELECT COUNT(*) FROM {OBT_TABLE} WHERE image_id IS NULL")
        if n:
            out.append(f"keys: {n} defect(s) of {OBT_TABLE} name no image")
        if store.has_table(IMAGES_TABLE):
            n = _count(store, f"SELECT COUNT(*) FROM {OBT_TABLE} o JOIN {IMAGES_TABLE} i"
                              f" ON o.image_id = i.image_id WHERE o.coil_id <> i.coil_id")
            if n:
                out.append(f"keys: {n} defect(s) name a coil that is not their image's")
    if store.has_table(SIM_IMAGES_TABLE) and store.has_table(IMAGES_TABLE):
        n = _count(store, f"SELECT COUNT(*) FROM {SIM_IMAGES_TABLE} s JOIN {IMAGES_TABLE} i"
                          f" ON s.image_id = i.image_id"
                          f" WHERE s.coil_id IS NULL OR s.coil_id <> i.coil_id")
        if n:
            out.append(f"keys: {n} simulated image(s) name a coil that is not their image's")
    return out


def provenance_violations(store, production: bool = False) -> List[str]:
    """Rows without a source_version, and, outside production, rows with the production
    prefix; OBT rows that declare an embedding without its model."""
    out = []
    for table in (OBT_TABLE, *COMPANION_DDL):
        if not store.has_table(table) or "source_version" not in store.columns(table):
            continue
        n = _count(store, f"SELECT COUNT(*) FROM {table}"
                          f" WHERE source_version IS NULL OR source_version = ''")
        if n:
            out.append(f"provenance: {n} row(s) of {table} have no source_version")
        if not production:
            n = _count(store, f"SELECT COUNT(*) FROM {table} WHERE source_version LIKE :p",
                       {"p": SOURCE_PROD_PREFIX + "%"})
            if n:
                out.append(f"provenance: {n} row(s) of {table} carry the production prefix "
                           f"{SOURCE_PROD_PREFIX!r} in a store that is not production")
    if store.has_table(OBT_TABLE):
        n = _count(store, f"SELECT COUNT(*) FROM {OBT_TABLE}"
                          f" WHERE cnn_dim IS NOT NULL AND cnn_model_uri IS NULL")
        if n:
            out.append(f"provenance: {n} defect(s) declare an embedding without its model")
        # On Delta a vector is a column of its defect's row, and a read selects vectors by
        # their model: a vector whose row names no model, or no dimension, no read would see.
        if "cnn_vector" in store.columns(OBT_TABLE):
            n = _count(store, f"SELECT COUNT(*) FROM {OBT_TABLE} WHERE cnn_vector IS NOT NULL"
                              f" AND (cnn_model_uri IS NULL OR cnn_dim IS NULL)")
            if n:
                out.append(f"provenance: {n} defect(s) hold a vector without its model or "
                           f"dimension")
    return out


def leakage_violations(store) -> List[str]:
    """Images, and coils, of an evaluation slice that a training manifest holds; images of
    a held-out split that a training manifest holds."""
    if not store.has_table(MANIFEST_TABLE):
        return []
    out = []
    if store.has_table(SLICES_TABLE):
        for column, what in (("image_id", "image"), ("coil_id", "coil")):
            n = _count(store, f"SELECT COUNT(DISTINCT s.{column}) FROM {SLICES_TABLE} s"
                              f" JOIN {MANIFEST_TABLE} m ON m.{column} = s.{column}")
            if n:
                out.append(f"leakage: {n} {what}(s) of an evaluation slice are in a training "
                           f"manifest")
    if store.has_table(IMAGES_TABLE):
        held = {f"held_{k}": s for k, s in enumerate(HELD_OUT_SPLITS)}
        n = _count(store, f"SELECT COUNT(DISTINCT m.image_id) FROM {MANIFEST_TABLE} m"
                          f" JOIN {IMAGES_TABLE} i ON i.image_id = m.image_id"
                          f" WHERE i.split IN ({', '.join(':' + k for k in held)})", held)
        if n:
            out.append(f"leakage: {n} image(s) of a held-out split "
                       f"({', '.join(HELD_OUT_SPLITS)}) are in a training manifest")
    return out


def embedding_violations(store) -> List[str]:
    """Models whose embeddings mix dimensions or belong to no defect of the OBT."""
    out = []
    for uri in store.embedding_models():
        try:
            ids, vectors, _ = store.read_embeddings(model_uri=uri)
        except (ValueError, KeyError) as exc:
            out.append(f"embeddings: {uri}: {exc}")
            continue
        if not store.has_table(OBT_TABLE):
            out.append(f"embeddings: {len(ids)} vector(s) of {uri}, and no OBT")
            continue
        store.temp_view("contract_embedding_ids", [(i,) for i in ids], "segmentation_id STRING")
        n = _count(store, f"SELECT COUNT(*) FROM contract_embedding_ids e"
                          f" LEFT JOIN {OBT_TABLE} o ON o.segmentation_id = e.segmentation_id"
                          f" WHERE o.segmentation_id IS NULL")
        if n:
            out.append(f"embeddings: {n} vector(s) of {uri} belong to no defect of the OBT")
        if "cnn_dim" in store.columns(OBT_TABLE):
            # NULL is not another value to <>: a defect that declares no model, or no
            # dimension, for its stored vector is counted too
            n = _count(store, f"SELECT COUNT(*) FROM {OBT_TABLE} o JOIN contract_embedding_ids e"
                              f" ON o.segmentation_id = e.segmentation_id"
                              f" WHERE o.cnn_model_uri IS NULL OR o.cnn_dim IS NULL"
                              f" OR o.cnn_model_uri <> :uri OR o.cnn_dim <> :dim",
                       {"uri": uri, "dim": int(vectors.shape[1])})
            if n:
                out.append(f"embeddings: {n} defect(s) with a {uri} vector declare another "
                           f"model or dimension, or none")
    return out


def violations(store, production: bool = False) -> List[str]:
    """Every broken invariant of the store (an empty list when the contract holds)."""
    return (key_violations(store) + reference_violations(store)
            + provenance_violations(store, production) + leakage_violations(store)
            + embedding_violations(store))


def _canonical(value: Any) -> Any:
    """A value as the checksums see it: NULL and NaN alike, numbers by value."""
    if value is None:
        return None
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        if math.isnan(value):
            return None
        return int(value) if value.is_integer() else repr(value)
    if isinstance(value, (bool, int)):
        return int(value)
    return str(value)


def checksums(store, tables: Sequence[str] = CHECKSUM_TABLES) -> Dict[str, Dict[str, Any]]:
    """``{table: {"rows": n, "sha256": digest}}`` of each existing table, without its
    volatile columns, and ``{"embeddings:<model>": ...}`` of each model's vectors.

    The rows are digested in sorted order, so that the digest does not depend on the order
    a store returns them in.
    """
    out: Dict[str, Dict[str, Any]] = {}
    for table in tables:
        if not store.has_table(table):
            continue
        cols = [c for c in store.columns(table) if c not in VOLATILE.get(table, ())
                and c != "cnn_vector"]
        frame = store.query(f"SELECT {', '.join(cols)} FROM {table}")
        lines = sorted(json.dumps([_canonical(v) for v in row], separators=(",", ":"))
                       for row in frame.itertuples(index=False, name=None))
        out[table] = {"rows": len(lines),
                      "sha256": hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()}
    for uri in store.embedding_models():
        ids, vectors, _ = store.read_embeddings(model_uri=uri)
        order = np.argsort(np.asarray(ids, dtype=object))
        digest = hashlib.sha256()
        for j in order:
            digest.update(ids[j].encode("utf-8") + b"\0" + vectors[j].astype("<f4").tobytes())
        out[f"embeddings:{uri}"] = {"rows": len(ids), "sha256": digest.hexdigest()}
    return out
