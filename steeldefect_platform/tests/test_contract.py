"""The data contract's invariants: the CI fixture keeps them, and each one fails when a row
breaks it.

The store is the local one (SQLite and Parquet); the checks are the same queries on Delta.
"""
import datetime as dt

import numpy as np
import pytest

from steeldefect_platform import contract
from steeldefect_platform.contract import (
    COILS_TABLE, IMAGES_TABLE, LABELS_TABLE, MANIFEST_TABLE, PLAN_DEFECTS_TABLE, PLAN_PIECES_TABLE,
    PLANS_TABLE, SIM_PLAN_VALUES_TABLE, SLICES_TABLE,
)
from steeldefect_platform.fixture import FIXTURE_BACKBONE, build_fixture
from steeldefect_platform.obt_schema import OBT_TABLE, SOURCE_PROD_PREFIX
from steeldefect_platform.storage import SQLiteStore

NOW = dt.datetime(2026, 12, 16, tzinfo=dt.timezone.utc)


@pytest.fixture
def store(tmp_path):
    s = SQLiteStore(tmp_path / "store")
    build_fixture(s, seed=0)
    yield s
    s.close()


def _one(store, table, **where):
    """One row of ``table`` (matching ``where``), as a dict."""
    clause = " AND ".join(f"{k} = :{k}" for k in where) or "1 = 1"
    row = store.query(f"SELECT * FROM {table} WHERE {clause} LIMIT 1", where).iloc[0]
    return {k: (None if (isinstance(v, float) and np.isnan(v)) else v) for k, v in row.items()}


def test_the_fixture_keeps_the_contract(store):
    assert contract.violations(store) == []
    counts = {t: v["rows"] for t, v in contract.checksums(store).items()}
    assert counts[COILS_TABLE] == 30 and counts[IMAGES_TABLE] == counts[OBT_TABLE] == 90
    assert counts[f"embeddings:{FIXTURE_BACKBONE}"] == 90
    split = store.query(f"SELECT COUNT(DISTINCT split) AS n FROM {IMAGES_TABLE}")["n"].iloc[0]
    assert split == 3
    # A coil's images share its subset: no coil in two subsets.
    assert store.query(f"SELECT coil_id FROM {IMAGES_TABLE} GROUP BY coil_id"
                       f" HAVING COUNT(DISTINCT split) > 1").empty


def test_a_duplicated_key_is_found(store):
    store.db.execute(f"INSERT INTO {COILS_TABLE} (coil_id, source_version) "
                     f"SELECT coil_id, source_version FROM {COILS_TABLE} LIMIT 1")
    found = contract.key_violations(store)
    assert len(found) == 1 and "steeldefect.coils" in found[0] and "more than one row" in found[0]


def test_a_partly_null_key_is_found(store):
    store.append(LABELS_TABLE, [{"image_id": "fx0-c000-i0", "source_version": "ci-fixture"}])
    assert any("NULL" in v and LABELS_TABLE in v for v in contract.key_violations(store))


@pytest.mark.parametrize("table, row, expected", [
    (IMAGES_TABLE, {"image_id": "orphan", "coil_id": "no-such-coil"}, "coil_id that steeldefect.coils"),
    (LABELS_TABLE, {"image_id": "no-such-image", "al_cycle": 0}, "image_id that steeldefect.images"),
])
def test_a_row_that_points_nowhere_is_found(store, table, row, expected):
    store.append(table, [{**row, "source_version": "ci-fixture"}])
    found = contract.reference_violations(store)
    assert len(found) == 1 and expected in found[0]


def test_a_defect_on_another_coil_than_its_image_is_found(store):
    defect = _one(store, OBT_TABLE)
    other = store.query(f"SELECT coil_id FROM {COILS_TABLE} WHERE coil_id <> :c LIMIT 1",
                        {"c": defect["coil_id"]})["coil_id"].iloc[0]
    store.db.execute(f"UPDATE {OBT_TABLE} SET coil_id = ? WHERE segmentation_id = ?",
                     (other, defect["segmentation_id"]))
    assert contract.reference_violations(store) == [
        "keys: 1 defect(s) name a coil that is not their image's"]


def test_a_defect_without_an_image_is_found(store):
    store.db.execute(f"UPDATE {OBT_TABLE} SET image_id = NULL WHERE rowid = 1")
    assert contract.reference_violations(store) == [
        f"keys: 1 defect(s) of {OBT_TABLE} name no image"]


def test_rows_without_provenance_or_with_a_production_prefix_are_found(store):
    store.db.execute(f"UPDATE {IMAGES_TABLE} SET source_version = NULL WHERE rowid = 1")
    store.db.execute(f"UPDATE {COILS_TABLE} SET source_version = ? WHERE rowid = 1",
                     (SOURCE_PROD_PREFIX + "line1",))
    found = contract.provenance_violations(store)
    assert len(found) == 2
    assert any("no source_version" in v and IMAGES_TABLE in v for v in found)
    assert any("production prefix" in v and COILS_TABLE in v for v in found)
    # A production store may hold production rows; it still needs a source_version.
    assert contract.provenance_violations(store, production=True) == [
        v for v in found if "no source_version" in v]


def test_an_embedding_without_its_model_is_found(store):
    store.db.execute(f"UPDATE {OBT_TABLE} SET cnn_model_uri = NULL WHERE rowid = 1")
    assert contract.provenance_violations(store) == [
        "provenance: 1 defect(s) declare an embedding without its model"]


@pytest.mark.parametrize("column", ["image_id", "coil_id"])
def test_an_evaluation_image_or_coil_in_a_training_manifest_is_found(store, column):
    held = _one(store, SLICES_TABLE)
    row = {"model_name": "fixture_classifier", "model_version": 1,
           "image_id": held["image_id"] if column == "image_id" else "another-image",
           "coil_id": held["coil_id"]}
    store.append(MANIFEST_TABLE, [row])
    found = contract.leakage_violations(store)
    expected = ["leakage: 1 coil(s) of an evaluation slice are in a training manifest"]
    if column == "image_id":      # the slice's image is also an image of the test split
        expected.insert(0, "leakage: 1 image(s) of an evaluation slice are in a training manifest")
        expected.append("leakage: 1 image(s) of a held-out split (test, ab_slice) are in a "
                        "training manifest")
    assert found == expected


def test_embeddings_of_another_dimension_or_of_no_defect_are_found(store):
    assert contract.embedding_violations(store) == []
    store.write_embeddings("stray@1", ["no-such-segmentation"], np.zeros((1, 4)))
    found = contract.embedding_violations(store)
    assert found == ["embeddings: 1 vector(s) of stray@1 belong to no defect of the OBT"]
    defect = _one(store, OBT_TABLE)
    store.db.execute(f"UPDATE {OBT_TABLE} SET cnn_dim = 99 WHERE segmentation_id = ?",
                     (defect["segmentation_id"],))
    assert (f"embeddings: 1 defect(s) with a {FIXTURE_BACKBONE} vector declare another model "
            f"or dimension, or none") in contract.embedding_violations(store)


@pytest.mark.parametrize("column", ["cnn_model_uri", "cnn_dim"])
def test_a_stored_vector_whose_defect_declares_no_model_is_found(store, column):
    # A merge that rewrites a defect's row without its embedding columns leaves them NULL,
    # and NULL <> x counts nothing: the check names NULL itself.
    defect = _one(store, OBT_TABLE)
    store.db.execute(f"UPDATE {OBT_TABLE} SET {column} = NULL WHERE segmentation_id = ?",
                     (defect["segmentation_id"],))
    assert contract.embedding_violations(store) == [
        f"embeddings: 1 defect(s) with a {FIXTURE_BACKBONE} vector declare another model or "
        f"dimension, or none"]


@pytest.mark.parametrize("split", ["test", "ab_slice"])
def test_an_image_of_a_held_out_split_in_a_training_manifest_is_found(store, split):
    image = store.query(f"SELECT image_id, coil_id FROM {IMAGES_TABLE} WHERE split = 'test'"
                        f" LIMIT 1").iloc[0]
    store.db.execute(f"UPDATE {IMAGES_TABLE} SET split = ? WHERE image_id = ?",
                     (split, image["image_id"]))
    store.append(MANIFEST_TABLE, [{"model_name": "fixture_classifier", "model_version": 1,
                                   "image_id": image["image_id"], "coil_id": "another-coil"}])
    found = contract.leakage_violations(store)
    expected = "leakage: 1 image(s) of a held-out split (test, ab_slice) are in a training manifest"
    assert expected in found
    assert contract.HELD_OUT_SPLITS == ("test", "ab_slice")


# --- the cutting plans ----------------------------------------------------------------------------
HEAD, SEVERITY = "models:/head/1", "models:/severity/1"


@pytest.fixture
def planned(store):
    """The fixture's store with a plan of the decision step for a training coil, cut in two at the
    middle of its length (grades A and B), the images that taught its severity model, and what the
    plan is worth; with the names that the tests need."""
    coil = _one(store, COILS_TABLE, coil_id=_one(store, IMAGES_TABLE, split="train")["coil_id"])
    length, width, name = coil["length_m"], coil["width_m"], coil["coil_id"]
    mine = store.query(f"SELECT segmentation_id, pos_x_m FROM {OBT_TABLE} WHERE coil_id = :c"
                       f" ORDER BY pos_x_m", {"c": name})
    half, value = length / 2, 0.85 * length * width
    assert mine["pos_x_m"].iloc[0] < half < mine["pos_x_m"].iloc[-1]          # one in each piece
    known = {"classifier_model_version": HEAD, "severity_model_version": SEVERITY}
    taught = _one(store, IMAGES_TABLE, split="train")
    rows = {
        PLANS_TABLE: [{"plan_id": "p", "coil_id": name, "n_pieces": 2, "total_value": value,
                       "grade_A_frac": 0.5, "grade_B_frac": 0.5, "grade_C_frac": 0.0,
                       "scrap_frac": 0.0, "n_cuts": 1, "cut_cost": 10.0, "net_value": value - 10.0,
                       "expected_value": 1.0, "policy": "expected", "config_json": "{}",
                       "config_sha256": "0", "run_id": "r", "source_version": "ci-fixture",
                       "created_ts": NOW, **known}],
        PLAN_PIECES_TABLE: [{"plan_id": "p", "coil_id": name, "piece_idx": k, "x0_m": k * half,
                             "x1_m": (k + 1) * half, "y0_m": 0.0, "y1_m": width,
                             "area_m2": half * width, "grade": grade,
                             "piece_value": worth * half * width, "max_severity": 0.3,
                             "sev_lo": 0.1, "sev_hi": 0.5}
                            for k, (grade, worth) in enumerate((("A", 1.0), ("B", 0.7)))],
        PLAN_DEFECTS_TABLE: [{"plan_id": "p", "segmentation_id": s, "piece_idx": int(x > half),
                              "area_frac": 0.1, "class_probabilities": "{}", "severity": 0.3,
                              "severity_lo": 0.1, "severity_hi": 0.5, "p_grade_a": 0.5,
                              "p_grade_b": 0.25, "p_grade_c": 0.125, "p_scrap": 0.125}
                             for s, x in zip(mine["segmentation_id"], mine["pos_x_m"])],
        MANIFEST_TABLE: [{"model_name": "severity", "model_version": 1,
                          "image_id": taught["image_id"], "coil_id": taught["coil_id"]}],
        SIM_PLAN_VALUES_TABLE: [{"plan_id": "p", "coil_id": name, "value": 2.0, "oracle_value": 1.0,
                                 "value_without_band": 1.0, "oracle_value_without_band": 1.0,
                                 "drawn_value": 1.0, "best_drawn_value": 1.0,
                                 "source_version": "ci-fixture", "created_ts": NOW}]}
    for table, its_rows in rows.items():
        store.create_table(table)
        store.append(table, its_rows)
    store.update(OBT_TABLE, [{"segmentation_id": s, "severity": 0.3, **known}
                             for s in mine["segmentation_id"]], keys=("segmentation_id",))
    assert contract.violations(store) == []
    other = _one(store, OBT_TABLE, coil_id=next(
        c for c in store.query(f"SELECT coil_id FROM {COILS_TABLE}")["coil_id"] if c != name))
    return store, {"first": mine["segmentation_id"].iloc[0], "coil": name, "half": half,
                   "last": mine["segmentation_id"].iloc[-1], "elsewhere": other["segmentation_id"]}


def _changed(planned, change):
    """The store after the statements of ``change``, separated by a semicolon."""
    store, names = planned
    for statement in change.format(
            plans=PLANS_TABLE, pieces=PLAN_PIECES_TABLE, defects=PLAN_DEFECTS_TABLE,
            obt=OBT_TABLE, images=IMAGES_TABLE, values=SIM_PLAN_VALUES_TABLE,
            taught=MANIFEST_TABLE, **names).split(";"):
        store.db.execute(statement)
    return store


PIECES_COUNTED = "plan(s) do not have the pieces they count, or are not worth their sum"
SHARES = "plan(s) state shares of the grades that are not their pieces'"
COVERED = "plan(s) have pieces that do not cover their coil"
RECTANGLE = "piece(s) are not a rectangle of their plan's coil, or not of the area they state"
OVERLAP = "pair(s) of pieces of one plan overlap"
CUTS = "plan(s) state cuts or a net value that do not follow from their pieces"
MISSING = "defect(s) of a coil are missing from its plan"
IN_ITS_PIECE = "defect(s) do not lie in the piece that their row names"
WORST = "piece(s) do not state the worst severities of their defects"
TAUGHT = "plan(s) name a severity model, and no row says which images taught it"
CHANCES = "defect(s) have chances of the grades that are negative, or do not sum to 1"
PLAN_UNSTATED = "plan(s) of the decision step lack a value that it always writes"
UNSTATED = "defect(s) of a plan lack a value that the decision step always writes"
SAME_SEVERITY = "defect(s) of the OBT hold a severity that no plan of the same two models gives"
ONE_PLAN = "plan(s) share their coil and their run with another"
BEST = "plan(s) are worth more than the best one"
OLDER = "value(s) are older than their plan"


@pytest.mark.parametrize("change, expected", [
    ("UPDATE {plans} SET n_pieces = 3, n_cuts = 2, net_value = total_value - 20.0",
     [(1, PIECES_COUNTED)]),
    ("UPDATE {plans} SET total_value = total_value + 1.0, net_value = net_value + 1.0",
     [(1, PIECES_COUNTED)]),
    ("DELETE FROM {pieces}", [(1, PIECES_COUNTED), (3, IN_ITS_PIECE)]),
    ("UPDATE {pieces} SET area_m2 = area_m2 / 2.0 WHERE piece_idx = 0",
     [(1, SHARES), (1, COVERED), (1, RECTANGLE)]),
    *((f"UPDATE {{plans}} SET {share} = {share} + 0.1", [(1, SHARES)])
      for share in ("grade_A_frac", "grade_B_frac", "grade_C_frac", "scrap_frac")),
    ("UPDATE {plans} SET grade_A_frac = 0.0, scrap_frac = 0.5;"
     " UPDATE {pieces} SET grade = 'C' WHERE piece_idx = 0", [(1, SHARES)]),
    # the pieces add up to the coil's area, and yet they do not tile it: the second is the first
    ("UPDATE {pieces} SET x0_m = 0.0, x1_m = {half} WHERE piece_idx = 1",
     [(1, OVERLAP), (1, IN_ITS_PIECE)]),
    ("UPDATE {pieces} SET x0_m = x0_m + 9e3, x1_m = x1_m + 9e3 WHERE piece_idx = 1",
     [(1, RECTANGLE), (1, IN_ITS_PIECE)]),
    ("UPDATE {pieces} SET x0_m = x0_m - 0.5, x1_m = x1_m - 0.5 WHERE piece_idx = 0",
     [(1, RECTANGLE)]),
    ("UPDATE {pieces} SET y0_m = y0_m + 0.005, y1_m = y1_m + 0.005", [(2, RECTANGLE)]),
    ("UPDATE {pieces} SET y0_m = y0_m - 0.005, y1_m = y1_m - 0.005", [(2, RECTANGLE)]),
    ("UPDATE {pieces} SET x1_m = x1_m + 0.5 WHERE piece_idx = 0", [(1, RECTANGLE), (1, OVERLAP)]),
    # turned over, a rectangle has two negative sides and the area that it states
    ("UPDATE {pieces} SET x0_m = x1_m, x1_m = x0_m, y0_m = y1_m, y1_m = y0_m WHERE piece_idx = 1",
     [(1, RECTANGLE), (1, IN_ITS_PIECE)]),
    # a third piece of no length, or of no width, and of the area that it states
    *(("UPDATE {plans} SET n_pieces = 3, n_cuts = 2, net_value = total_value - 20.0;"
       " INSERT INTO {pieces} (plan_id, coil_id, piece_idx, x0_m, x1_m, y0_m, y1_m, area_m2, grade,"
       f" piece_value) SELECT plan_id, coil_id, 2, x0_m, {x1}, y0_m, {y1}, 0.0, grade, 0.0"
       " FROM {pieces} WHERE piece_idx = 0", [(1, RECTANGLE)])
      for x1, y1 in (("x0_m", "y1_m"), ("x1_m", "y0_m"))),
    *((f"UPDATE {{pieces}} SET {column} = NULL WHERE piece_idx = 0", [(1, RECTANGLE)])
      for column in ("coil_id", "x0_m", "x1_m", "y0_m", "y1_m")),
    ("UPDATE {pieces} SET coil_id = 'another' WHERE piece_idx = 1", [(1, RECTANGLE)]),
    ("UPDATE {plans} SET n_cuts = 0, net_value = total_value", [(1, CUTS)]),
    ("UPDATE {plans} SET net_value = total_value", [(1, CUTS)]),
    ("INSERT INTO {plans} SELECT * FROM {plans}", [(2, ONE_PLAN)]),        # its row held twice
    ("UPDATE {images} SET split = 'test' WHERE coil_id = '{coil}'",
     [(1, "plan(s) are made for a coil of the test")]),
    ("DELETE FROM {defects} WHERE segmentation_id = '{first}'", [(1, MISSING)]),
    ("UPDATE {defects} SET piece_idx = 1 WHERE segmentation_id = '{first}'", [(1, IN_ITS_PIECE)]),
    ("UPDATE {defects} SET piece_idx = 0 WHERE segmentation_id = '{last}'", [(1, IN_ITS_PIECE)]),
    ("UPDATE {defects} SET piece_idx = 7 WHERE segmentation_id = '{first}'", [(1, IN_ITS_PIECE)]),
    # a defect of another coil, where the first piece of this one is
    ("UPDATE {obt} SET pos_x_m = 1.0, pos_y_m = 0.5 WHERE segmentation_id = '{elsewhere}';"
     " UPDATE {defects} SET segmentation_id = '{elsewhere}' WHERE segmentation_id = '{first}'",
     [(1, MISSING), (1, IN_ITS_PIECE)]),
    ("UPDATE {obt} SET pos_y_m = -0.02 WHERE segmentation_id = '{first}'", [(1, IN_ITS_PIECE)]),
    ("UPDATE {obt} SET pos_y_m = 9.0 WHERE segmentation_id = '{first}'", [(1, IN_ITS_PIECE)]),
    *((f"UPDATE {{pieces}} SET {column} = {other} WHERE piece_idx = 0", [(1, WORST)])
      for column in ("max_severity", "sev_lo", "sev_hi")
      for other in (f"{column} + 0.01", f"{column} - 0.01", "NULL")),
    ("UPDATE {defects} SET severity_hi = 0.6", [(2, WORST)]),
    ("DELETE FROM {taught}", [(1, TAUGHT)]),
    ("UPDATE {taught} SET model_version = 2", [(1, TAUGHT)]),
    ("UPDATE {taught} SET model_name = 'head'", [(1, TAUGHT)]),
    ("UPDATE {plans} SET expected_value = NULL", [(1, PLAN_UNSTATED)]),
    ("UPDATE {defects} SET area_frac = NULL WHERE segmentation_id = '{first}'", [(1, UNSTATED)]),
    ("UPDATE {defects} SET p_scrap = 0.2 WHERE segmentation_id = '{first}'", [(1, CHANCES)]),
    # one chance is negative, and the four sum to 1
    *((f"UPDATE {{defects}} SET p_grade_a = 0.35, p_grade_b = 0.35, p_grade_c = 0.35,"
       f" p_scrap = 0.35, {chance} = -0.05 WHERE segmentation_id = '{{first}}'", [(1, CHANCES)])
      for chance in ("p_grade_a", "p_grade_b", "p_grade_c", "p_scrap")),
    ("UPDATE {obt} SET severity = 0.4 WHERE segmentation_id = '{first}'", [(1, SAME_SEVERITY)]),
    ("UPDATE {values} SET value_without_band = 1.1", [(1, BEST)]),
    ("UPDATE {values} SET drawn_value = 1.1", [(1, BEST)]),
    ("UPDATE {plans} SET created_ts = '2099-01-01T00:00:00+00:00'", [(1, OLDER)]),
])
def test_a_plan_whose_rows_do_not_agree_is_found(planned, change, expected):
    store = _changed(planned, change)
    found = [f"plans: {n} {what}" for n, what in expected]
    assert contract.plan_violations(store) == found
    assert set(found) <= set(contract.violations(store))
    # the same, of the plan where it is found: a severity of the OBT is that of no plan
    of_the_plan = [f"{n} {what}" for n, what in expected if what != SAME_SEVERITY]
    assert contract.plan_faults(store, "r", contract.KEYS) == (
        {"p": of_the_plan} if of_the_plan else {})
    assert contract.plan_faults(store, "another", contract.KEYS) == {}


def test_a_plan_without_a_key_does_not_hide_a_coil_of_the_test(planned):
    store = _changed(planned, "UPDATE {images} SET split = 'test' WHERE coil_id = '{coil}';"
                              " UPDATE {plans} SET plan_id = NULL")
    found = contract.violations(store)
    assert "plans: 1 plan(s) are made for a coil of the test" in found
    assert f"keys: 1 row(s) of {PLANS_TABLE} leave part of the key (plan_id) NULL" in found
    assert contract.plan_faults(store, "r", contract.KEYS) == {}        # no plan to name


def _emptied(store, table, column):
    """The violations of the plans once a column of a table is emptied; the table as it was after."""
    held = store.query(f"SELECT rowid AS r, {column} AS v FROM {table}")
    store.db.execute(f"UPDATE {table} SET {column} = NULL")
    found = contract.plan_violations(store)
    store.db.executemany(f"UPDATE {table} SET {column} = ? WHERE rowid = ?",
                         [(v, int(r)) for r, v in zip(held["r"], held["v"].tolist())])
    assert contract.plan_violations(store) == []
    return found


def test_a_plan_of_the_decision_step_states_all_that_the_step_writes(planned):
    store, _ = planned
    for column in ("severity_model_version", "n_pieces", "total_value", "n_cuts", "cut_cost",
                   "net_value", "expected_value", "policy", "config_json", "config_sha256",
                   "run_id"):
        assert f"plans: 1 {PLAN_UNSTATED}" in _emptied(store, PLANS_TABLE, column), column
    n = len(store.query(f"SELECT 1 FROM {PLAN_DEFECTS_TABLE}"))
    for column in ("area_frac", "class_probabilities", "severity", "severity_lo", "severity_hi",
                   "p_grade_a", "p_grade_b", "p_grade_c", "p_scrap"):
        assert f"plans: {n} {UNSTATED}" in _emptied(store, PLAN_DEFECTS_TABLE, column), column


@pytest.mark.parametrize("table, lacks", [
    (PLAN_PIECES_TABLE, "pieces"), (PLAN_DEFECTS_TABLE, "defects"),
    (MANIFEST_TABLE, "record of the images that taught their severity model")])
def test_a_plan_without_a_table_that_it_needs_is_found(planned, table, lacks):
    store, _ = planned
    store.db.execute(f"DROP TABLE {table}")
    assert contract.plan_violations(store) == [
        f"plans: 1 plan(s) have no {lacks}: {table} does not exist"]


def _planned_again(store, run_id, severity=0.3):
    """The plan ``q``: the rows of ``p`` once more, of the run ``run_id``."""
    for table, changed in ((PLANS_TABLE, {"run_id": run_id}),
                           (PLAN_PIECES_TABLE, {"max_severity": severity}),
                           (PLAN_DEFECTS_TABLE, {"severity": severity})):
        columns = store.columns(table)
        store.db.execute(
            f"INSERT INTO {table} ({', '.join(columns)}) SELECT "
            + ", ".join({"plan_id": "'q'", **{c: repr(v) for c, v in changed.items()}}.get(c, c)
                        for c in columns) + f" FROM {table}")


def test_a_run_has_one_plan_of_a_coil(planned):
    store, _ = planned
    _planned_again(store, "again")
    assert contract.violations(store) == []
    store.db.execute(f"UPDATE {PLANS_TABLE} SET run_id = 'r'")
    assert contract.violations(store) == [f"plans: 2 {ONE_PLAN}"]
    assert contract.plan_faults(store, "r", contract.KEYS) == {"p": [f"1 {ONE_PLAN}"],
                                                               "q": [f"1 {ONE_PLAN}"]}
    # plans that name no run are of no run in common
    store.db.execute(f"UPDATE {PLANS_TABLE} SET run_id = NULL, classifier_model_version = NULL")
    assert contract.violations(store) == []


def test_the_plans_at_fault_are_in_the_order_of_their_names(planned):
    """Also when an earlier check finds the second one only."""
    store, _ = planned
    _planned_again(store, "r")
    store.db.execute(f"UPDATE {PLANS_TABLE} SET n_cuts = 0, net_value = total_value"
                     f" WHERE plan_id = 'q'")
    assert list(contract.plan_faults(store, "r", contract.KEYS).items()) == [
        ("p", [f"1 {ONE_PLAN}"]), ("q", [f"1 {CUTS}", f"1 {ONE_PLAN}"])]


def test_the_faults_of_a_run_are_those_of_its_own_plans(planned):
    store, names = planned
    _planned_again(store, "again")
    store.db.execute(f"UPDATE {PLAN_PIECES_TABLE} SET y0_m = y0_m + 0.005, y1_m = y1_m + 0.005"
                     f" WHERE plan_id = 'q'")
    store.db.execute(f"UPDATE {PLAN_DEFECTS_TABLE} SET piece_idx = 1 WHERE plan_id = 'q'"
                     f" AND segmentation_id = '{names['first']}'")
    store.db.execute(f"DELETE FROM {MANIFEST_TABLE}")
    assert contract.plan_violations(store) == [
        f"plans: 2 {RECTANGLE}", f"plans: 1 {IN_ITS_PIECE}", f"plans: 2 {TAUGHT}"]
    assert contract.plan_faults(store, "r", contract.KEYS) == {"p": [f"1 {TAUGHT}"]}
    assert contract.plan_faults(store, "again", contract.KEYS) == {
        "q": [f"2 {RECTANGLE}", f"1 {IN_ITS_PIECE}", f"1 {TAUGHT}"]}
    # only the checks that read no other table than those named, and that the store allows
    of_the_pieces = [PLANS_TABLE, PLAN_PIECES_TABLE, COILS_TABLE]
    assert contract.plan_faults(store, "r", of_the_pieces) == {}
    assert contract.plan_faults(store, "again", of_the_pieces) == {"q": [f"2 {RECTANGLE}"]}
    store.db.execute(f"DROP TABLE {MANIFEST_TABLE}")
    assert contract.plan_faults(store, "r", contract.KEYS) == {}


def test_the_obt_holds_the_severity_of_one_of_the_plans_of_its_two_models(planned):
    """A second run of the same two models, for which the areas were measured again."""
    store, names = planned
    _planned_again(store, "again", severity=0.4)
    assert contract.violations(store) == []                               # the first run's
    store.db.execute(f"UPDATE {OBT_TABLE} SET severity = 0.4"
                     f" WHERE segmentation_id = '{names['first']}'")
    assert contract.violations(store) == []                               # the second's
    store.db.execute(f"UPDATE {OBT_TABLE} SET severity = 0.35"
                     f" WHERE segmentation_id = '{names['first']}'")
    assert contract.plan_violations(store) == [f"plans: 1 {SAME_SEVERITY}"]


@pytest.mark.parametrize("change", [
    # P3's plan names no head and no defect; an older one states no cost of a cut
    "UPDATE {plans} SET classifier_model_version = NULL, severity_model_version = NULL,"
    " expected_value = NULL; DELETE FROM {defects}; DELETE FROM {taught}",
    "UPDATE {plans} SET classifier_model_version = NULL; DROP TABLE {defects}; DROP TABLE {taught}",
    "UPDATE {plans} SET classifier_model_version = NULL, cut_cost = NULL, net_value = NULL,"
    " config_json = NULL, config_sha256 = NULL, run_id = NULL, created_ts = NULL,"
    " grade_A_frac = NULL",
    # a cluster of defects is no single defect to plan around
    "UPDATE {obt} SET defect_kind = 'group' WHERE segmentation_id = '{first}';"
    " DELETE FROM {defects} WHERE segmentation_id = '{first}'",
    # the optimiser takes a defect up to a centimetre off its coil for one on the edge
    "UPDATE {obt} SET pos_x_m = -0.01, pos_y_m = -0.01 WHERE segmentation_id = '{first}'",
    # another model gave this severity, or another head this class
    "UPDATE {obt} SET severity = 0.4, severity_model_version = 'models:/severity/2'"
    " WHERE segmentation_id = '{first}'",
    "UPDATE {obt} SET severity = 0.4, classifier_model_version = 'models:/head/2'"
    " WHERE segmentation_id = '{first}'",
    "DROP TABLE {values}",
    # a table from before the decision step: ensure_table has not been run on it
    "UPDATE {plans} SET n_pieces = 3; ALTER TABLE {plans} DROP COLUMN policy",
])
def test_what_a_plan_may_leave_out_is_no_violation(planned, change):
    assert contract.plan_violations(_changed(planned, change)) == []


def test_the_same_seed_gives_the_same_checksums_and_another_seed_others(tmp_path, store):
    again = SQLiteStore(tmp_path / "again")
    other = SQLiteStore(tmp_path / "other")
    try:
        build_fixture(again, seed=0)
        build_fixture(other, seed=1)
        first = contract.checksums(store)
        assert contract.checksums(again) == first
        assert all(first[t] != v for t, v in contract.checksums(other).items())
    finally:
        again.close()
        other.close()


def test_the_checksums_leave_out_the_volatile_columns_only(store):
    before = contract.checksums(store)
    store.db.execute(f"UPDATE {COILS_TABLE} SET created_ts = ?", (NOW.isoformat(),))
    assert contract.checksums(store) == before
    store.db.execute(f"UPDATE {COILS_TABLE} SET length_m = length_m + 1e-9 WHERE rowid = 1")
    after = contract.checksums(store)
    assert after[COILS_TABLE] != before[COILS_TABLE]
    assert {t: v for t, v in after.items() if t != COILS_TABLE} == {
        t: v for t, v in before.items() if t != COILS_TABLE}


def test_a_changed_vector_changes_its_checksum(store):
    before = contract.checksums(store)[f"embeddings:{FIXTURE_BACKBONE}"]
    ids, vectors, _ = store.read_embeddings()
    vectors[0, 0] = np.nextafter(vectors[0, 0], np.float32(np.inf))
    store.write_embeddings(FIXTURE_BACKBONE, ids[:1], vectors[:1])
    assert contract.checksums(store)[f"embeddings:{FIXTURE_BACKBONE}"] != before


def test_the_fixture_refuses_too_few_coils(tmp_path):
    few = SQLiteStore(tmp_path / "few")
    try:
        with pytest.raises(ValueError, match="5 coils"):
            build_fixture(few, n_coils=4)
    finally:
        few.close()
