"""The data contract of the inspection loop: its tables, how their rows tie together, and
the invariants a run keeps.

The pipelines exchange rows, not files: coils, images, defects (the OBT), labels, cutting
plans, and the tables of the promotion gate and of the monitors. Each table has a key; each
derived row names where it comes from (``source_version``) and the run that wrote it
(``run_id``). Six invariants hold after every run, and :func:`violations` lists the ones that do
not:

1. **Keys.** No two rows share a key; an image belongs to a coil of the store, a defect to
   an image (and to that image's coil), a label to an image, a plan to a coil, a piece to a plan.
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
6. **Plans.** A coil has at most one plan in a run. The pieces of a cutting plan tile its coil,
   and its value and its shares of the grades are theirs; every defect of a coil that the decision
   step planned lies in the piece that its row names, and a piece states the worst severity of its
   defects; the store says which images taught that step's severity model; no coil of the test is
   planned.

Schema evolution adds columns and never removes or renames one (:func:`ensure_table`).
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np

from steeldefect_platform.obt_schema import (
    COMPANION_DDL, OBT_TABLE, SOURCE_PROD_PREFIX, table_columns,
)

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
PLANS_TABLE = "steeldefect.cutting_plans"
PLAN_PIECES_TABLE = "steeldefect.cutting_plan_pieces"
PLAN_DEFECTS_TABLE = "steeldefect.cutting_plan_defects"
SIM_COILS_TABLE = "steeldefect.sim_coils"
SIM_IMAGES_TABLE = "steeldefect.sim_images"
SIM_FLATNESS_TABLE = "steeldefect.sim_flatness"
SIM_PLAN_VALUES_TABLE = "steeldefect.sim_plan_values"
#: The coil simulator's truth: what the coils are made of, the true severities, the
#: flatness profiles, what the plans are worth. Read only by the modules of TRUTH_READERS.
TRUTH_TABLES: Tuple[str, ...] = (SIM_COILS_TABLE, SIM_IMAGES_TABLE, SIM_FLATNESS_TABLE,
                                 SIM_PLAN_VALUES_TABLE)

#: The source_version of rows a CI fixture writes: never a production prefix.
SOURCE_CI_FIXTURE = "ci-fixture"
#: The splits of steeldefect.images whose images no training manifest may hold: the test,
#: and the A/B subset (the coil simulator's), scored by the gate or kept out of everything.
HELD_OUT_SPLITS: Tuple[str, ...] = ("test", "ab_slice")
#: The split of steeldefect.images whose coils no plan of the store is made for: only a
#: registered evaluation reads the test.
TEST_SPLIT = "test"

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
    PLANS_TABLE: ("plan_id",),
    PLAN_PIECES_TABLE: ("plan_id", "piece_idx"),
    PLAN_DEFECTS_TABLE: ("plan_id", "segmentation_id"),
    SIM_COILS_TABLE: ("coil_id",),
    SIM_IMAGES_TABLE: ("image_id",),
    SIM_FLATNESS_TABLE: ("coil_id",),
    SIM_PLAN_VALUES_TABLE: ("plan_id",),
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
    (PLANS_TABLE, "coil_id", COILS_TABLE, "coil_id"),
    (PLAN_PIECES_TABLE, "plan_id", PLANS_TABLE, "plan_id"),
    (PLAN_DEFECTS_TABLE, "plan_id", PLANS_TABLE, "plan_id"),
    (PLAN_DEFECTS_TABLE, "segmentation_id", OBT_TABLE, "segmentation_id"),
    (SIM_PLAN_VALUES_TABLE, "plan_id", PLANS_TABLE, "plan_id"),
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
    PLANS_TABLE: ("created_ts",),
    "steeldefect.novelty_candidates": ("created_ts",),
    "steeldefect.defect_regrouping": ("created_ts",),
    SIM_COILS_TABLE: ("created_ts",),
    SIM_IMAGES_TABLE: ("created_ts",),
    SIM_FLATNESS_TABLE: ("created_ts",),
    SIM_PLAN_VALUES_TABLE: ("created_ts",),
}

#: The tables :func:`checksums` digests by default.
CHECKSUM_TABLES: Tuple[str, ...] = (
    COILS_TABLE, IMAGES_TABLE, OBT_TABLE, LABELS_TABLE, DRIFT_TABLE, DRIFT_COILS_TABLE,
    DRIFT_ROWS_TABLE, SLICES_TABLE, MANIFEST_TABLE, DECISIONS_TABLE, DECISION_IMAGES_TABLE,
    CHAMPION_MOVES_TABLE, PLANS_TABLE, PLAN_PIECES_TABLE, PLAN_DEFECTS_TABLE, *TRUTH_TABLES,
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
#: steeldefect_decision.truth: the contract, the simulator, which writes it, the campaign that
#: teaches the severity model with it, and what scores against it: the cutting regret, the
#: evaluation of the stored plans, and the command that prints it.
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
    "steeldefect_decision/campaign.py",
    "steeldefect_decision/evaluation.py",
    "steeldefect_decision/__main__.py",
)


def ensure_table(store, table: str) -> None:
    """Create ``table`` when it is absent, and add to an older one the columns it lacks (its rows
    keep NULL there)."""
    store.create_table(table)
    have = {c.lower() for c in store.columns(table)}
    missing = [(name, kind) for name, kind in table_columns(table) if name.lower() not in have]
    if missing:
        store.add_columns(table, missing)


#: How far out of its piece a defect's position may lie (m): the optimiser takes a defect up to a
#: centimetre off its coil for one on the edge.
_PLACE_M = 0.010001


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


def _plan_checks() -> List[Tuple[str, Tuple[str, ...], str]]:
    """What must not be found among the plans: what to say of it, the tables it is read from, and
    the query that finds it, one row each time, with the ``plan_id`` of the plan at fault (NULL for
    a row of the OBT, which is of no plan in particular). An older plan states no cost, and P3's
    plans name no head and no defect: a NULL counts only where the decision step always writes a
    value. ``:eps`` allows for the rounding of a sum."""
    plans, pieces, defects = PLANS_TABLE, PLAN_PIECES_TABLE, PLAN_DEFECTS_TABLE
    share = "SUM(CASE WHEN grade = '{}' THEN area_m2 ELSE 0.0 END) AS {}"
    of_pieces = (f"(SELECT plan_id, COUNT(*) AS n, SUM(area_m2) AS area, SUM(piece_value) AS value,"
                 f" {share.format('A', 'in_a')}, {share.format('B', 'in_b')},"
                 f" {share.format('C', 'in_c')}, {share.format('scrap', 'in_scrap')}"
                 f" FROM {pieces} GROUP BY plan_id)")
    return [
        ("plan(s) do not have the pieces they count, or are not worth their sum",
         (plans, pieces),
         f"SELECT p.plan_id FROM {plans} p LEFT JOIN {of_pieces} k ON k.plan_id = p.plan_id"
         f" WHERE k.n IS NULL OR k.n <> p.n_pieces"
         f" OR ABS(k.value - p.total_value) > :eps * (1.0 + ABS(p.total_value))"),
        ("plan(s) state shares of the grades that are not their pieces'", (plans, pieces),
         f"SELECT p.plan_id FROM {plans} p JOIN {of_pieces} k ON k.plan_id = p.plan_id"
         f" WHERE ABS(k.in_a - p.grade_A_frac * k.area) > :eps * k.area"
         f" OR ABS(k.in_b - p.grade_B_frac * k.area) > :eps * k.area"
         f" OR ABS(k.in_c - p.grade_C_frac * k.area) > :eps * k.area"
         f" OR ABS(k.in_scrap - p.scrap_frac * k.area) > :eps * k.area"),
        # the three that follow say that the pieces tile the coil: rectangles in it, of which no
        # two overlap, and which cover its area
        ("plan(s) have pieces that do not cover their coil", (plans, pieces, COILS_TABLE),
         f"SELECT p.plan_id FROM {plans} p JOIN {of_pieces} k ON k.plan_id = p.plan_id"
         f" JOIN {COILS_TABLE} c ON c.coil_id = p.coil_id"
         f" WHERE ABS(k.area - c.length_m * c.width_m) > :eps * c.length_m * c.width_m"),
        ("piece(s) are not a rectangle of their plan's coil, or not of the area they state",
         (plans, pieces, COILS_TABLE),
         f"SELECT p.plan_id FROM {pieces} k JOIN {plans} p ON p.plan_id = k.plan_id"
         f" JOIN {COILS_TABLE} c ON c.coil_id = p.coil_id"
         f" WHERE k.coil_id IS NULL OR k.coil_id <> p.coil_id OR k.x0_m IS NULL OR k.x1_m IS NULL"
         f" OR k.y0_m IS NULL OR k.y1_m IS NULL OR k.area_m2 IS NULL"
         f" OR k.x0_m < 0.0 OR k.x1_m <= k.x0_m OR k.x1_m > c.length_m + :eps"
         f" OR k.y0_m < 0.0 OR k.y1_m <= k.y0_m OR k.y1_m > c.width_m + :eps"
         f" OR ABS((k.x1_m - k.x0_m) * (k.y1_m - k.y0_m) - k.area_m2) > :eps * (1.0 + k.area_m2)"),
        ("pair(s) of pieces of one plan overlap", (pieces,),
         f"SELECT a.plan_id FROM {pieces} a JOIN {pieces} b ON b.plan_id = a.plan_id"
         f" AND b.piece_idx > a.piece_idx"
         f" WHERE a.x0_m < b.x1_m - :eps AND b.x0_m < a.x1_m - :eps"
         f" AND a.y0_m < b.y1_m - :eps AND b.y0_m < a.y1_m - :eps"),
        ("plan(s) state cuts or a net value that do not follow from their pieces", (plans,),
         f"SELECT plan_id FROM {plans} WHERE n_cuts <> n_pieces - 1"
         f" OR ABS(net_value - total_value + cut_cost * n_cuts) > :eps * (1.0 + ABS(total_value))"),
        # a row held twice too: whatever joins the plans of the run counts the coil twice
        ("plan(s) share their coil and their run with another", (plans,),
         f"SELECT p.plan_id FROM {plans} p JOIN (SELECT run_id, coil_id FROM {plans}"
         f" GROUP BY run_id, coil_id HAVING COUNT(*) > 1) q"
         f" ON q.run_id = p.run_id AND q.coil_id = p.coil_id"),
        ("plan(s) are made for a coil of the test", (plans, IMAGES_TABLE),
         f"SELECT DISTINCT p.plan_id FROM {plans} p JOIN {IMAGES_TABLE} i"
         f" ON i.coil_id = p.coil_id WHERE i.split = '{TEST_SPLIT}'"),
        ("defect(s) of a coil are missing from its plan", (plans, defects, OBT_TABLE),
         f"SELECT p.plan_id FROM {plans} p JOIN {OBT_TABLE} o ON o.coil_id = p.coil_id"
         f" LEFT JOIN {defects} d ON d.plan_id = p.plan_id"
         f" AND d.segmentation_id = o.segmentation_id"
         f" WHERE p.classifier_model_version IS NOT NULL AND o.defect_kind = 'local'"
         f" AND d.segmentation_id IS NULL"),
        ("defect(s) do not lie in the piece that their row names",
         (plans, pieces, defects, OBT_TABLE),
         f"SELECT d.plan_id FROM {defects} d JOIN {plans} p ON p.plan_id = d.plan_id"
         f" JOIN {OBT_TABLE} o ON o.segmentation_id = d.segmentation_id"
         f" LEFT JOIN {pieces} k ON k.plan_id = d.plan_id AND k.piece_idx = d.piece_idx"
         f" WHERE k.plan_id IS NULL OR o.coil_id <> p.coil_id"
         f" OR o.pos_x_m < k.x0_m - {_PLACE_M} OR o.pos_x_m > k.x1_m + {_PLACE_M}"
         f" OR o.pos_y_m < k.y0_m - {_PLACE_M} OR o.pos_y_m > k.y1_m + {_PLACE_M}"),
        # a run made again with other areas, and stopped before its defects, leaves those of its
        # first call; it is not seen if no worst severity has changed
        ("piece(s) do not state the worst severities of their defects", (pieces, defects),
         f"SELECT k.plan_id FROM {pieces} k JOIN (SELECT plan_id, piece_idx,"
         f" MAX(severity) AS worst, MAX(severity_lo) AS worst_lo, MAX(severity_hi) AS worst_hi"
         f" FROM {defects} GROUP BY plan_id, piece_idx) d"
         f" ON d.plan_id = k.plan_id AND d.piece_idx = k.piece_idx"
         f" WHERE k.max_severity IS NULL OR k.sev_lo IS NULL OR k.sev_hi IS NULL"
         f" OR ABS(k.max_severity - d.worst) > :eps OR ABS(k.sev_lo - d.worst_lo) > :eps"
         f" OR ABS(k.sev_hi - d.worst_hi) > :eps"),
        ("plan(s) of the decision step lack a value that it always writes", (plans,),
         f"SELECT plan_id FROM {plans} WHERE classifier_model_version IS NOT NULL"
         f" AND (severity_model_version IS NULL OR n_pieces IS NULL OR total_value IS NULL"
         f" OR n_cuts IS NULL OR cut_cost IS NULL OR net_value IS NULL OR expected_value IS NULL"
         f" OR policy IS NULL OR config_json IS NULL OR config_sha256 IS NULL OR run_id IS NULL)"),
        ("plan(s) name a severity model, and no row says which images taught it",
         (plans, MANIFEST_TABLE),
         f"SELECT p.plan_id FROM {plans} p LEFT JOIN (SELECT DISTINCT"
         f" 'models:/' || model_name || '/' || model_version AS uri FROM {MANIFEST_TABLE}) m"
         f" ON m.uri = p.severity_model_version"
         f" WHERE p.classifier_model_version IS NOT NULL AND m.uri IS NULL"),
        ("defect(s) of a plan lack a value that the decision step always writes", (defects,),
         f"SELECT plan_id FROM {defects} WHERE area_frac IS NULL OR class_probabilities IS NULL"
         f" OR severity IS NULL OR severity_lo IS NULL OR severity_hi IS NULL"
         f" OR p_grade_a IS NULL OR p_grade_b IS NULL OR p_grade_c IS NULL OR p_scrap IS NULL"),
        ("defect(s) have chances of the grades that are negative, or do not sum to 1", (defects,),
         f"SELECT plan_id FROM {defects}"
         f" WHERE p_grade_a < -:eps OR p_grade_b < -:eps OR p_grade_c < -:eps OR p_scrap < -:eps"
         f" OR ABS(p_grade_a + p_grade_b + p_grade_c + p_scrap - 1.0) > :eps"),
        # two runs of the same two models may measure the areas again: the OBT holds the severity
        # of one of them
        ("defect(s) of the OBT hold a severity that no plan of the same two models gives",
         (plans, defects, OBT_TABLE),
         f"SELECT CAST(NULL AS STRING) AS plan_id FROM {defects} d"
         f" JOIN {plans} p ON p.plan_id = d.plan_id"
         f" JOIN {OBT_TABLE} o ON o.segmentation_id = d.segmentation_id"
         f" WHERE o.classifier_model_version = p.classifier_model_version"
         f" AND o.severity_model_version = p.severity_model_version"
         f" GROUP BY o.segmentation_id HAVING MIN(ABS(o.severity - d.severity)) > :eps"),
        ("plan(s) are worth more than the best one", (SIM_PLAN_VALUES_TABLE,),
         f"SELECT plan_id FROM {SIM_PLAN_VALUES_TABLE}"
         f" WHERE value_without_band > oracle_value_without_band + :eps"
         f" OR drawn_value > best_drawn_value + :eps"),
        ("value(s) are older than their plan", (SIM_PLAN_VALUES_TABLE, plans),
         f"SELECT v.plan_id FROM {SIM_PLAN_VALUES_TABLE} v JOIN {plans} p ON p.plan_id = v.plan_id"
         f" WHERE v.created_ts < p.created_ts"),
    ]


#: The tables that a plan cannot do without: what to say when plans exist and the table does not,
#: and which plans need it.
_PLANS_NEED: Tuple[Tuple[str, str, str], ...] = (
    (PLAN_PIECES_TABLE, "pieces", ""),
    (PLAN_DEFECTS_TABLE, "defects", " WHERE classifier_model_version IS NOT NULL"),
    (MANIFEST_TABLE, "record of the images that taught their severity model",
     " WHERE classifier_model_version IS NOT NULL"),
)


def plan_violations(store) -> List[str]:
    """Plans whose pieces, defects and numbers do not agree, second plans of a coil in one run,
    plans of the test's coils, and plans that the simulator's truth values above the best one. A
    plans table from before the decision step is not checked: :func:`ensure_table` gives it the
    columns."""
    if not store.has_table(PLANS_TABLE) or \
            {name for name, _ in table_columns(PLANS_TABLE)} - set(store.columns(PLANS_TABLE)):
        return []
    out = []
    for table, what, which in _PLANS_NEED:
        n = 0 if store.has_table(table) else _count(store, f"SELECT COUNT(*) FROM {PLANS_TABLE}"
                                                           f"{which}")
        if n:
            out.append(f"plans: {n} plan(s) have no {what}: {table} does not exist")
    for what, tables, sql in _plan_checks():
        if all(store.has_table(t) for t in tables):
            n = _count(store, f"SELECT COUNT(*) FROM ({sql}) f", _rounding(sql))
            if n:
                out.append(f"plans: {n} {what}")
    return out


def _rounding(sql: str) -> Dict[str, float]:
    return {"eps": 1e-6} if ":eps" in sql else {}


def plan_faults(store, run_id: str, tables: Iterable[str]) -> Dict[str, List[str]]:
    """What :func:`plan_violations` says of the plans of one run, by their ``plan_id``, from the
    checks that read no other table than these ``tables``. A plan in which they find nothing is not
    there."""
    read, out = set(tables), {}
    for what, needed, sql in _plan_checks():
        if read.issuperset(needed) and all(store.has_table(t) for t in needed):
            found = store.query(f"SELECT f.plan_id, COUNT(*) AS n FROM ({sql}) f WHERE f.plan_id IN"
                                f" (SELECT plan_id FROM {PLANS_TABLE} WHERE run_id = :run)"
                                f" GROUP BY f.plan_id", {"run": run_id, **_rounding(sql)})
            for plan_id, n in zip(found["plan_id"], found["n"]):
                out.setdefault(plan_id, []).append(f"{n} {what}")
    return dict(sorted(out.items()))


def violations(store, production: bool = False) -> List[str]:
    """Every broken invariant of the store (an empty list when the contract holds)."""
    return (key_violations(store) + reference_violations(store)
            + provenance_violations(store, production) + leakage_violations(store)
            + embedding_violations(store) + plan_violations(store))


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
