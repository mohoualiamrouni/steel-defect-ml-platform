"""The data contract's invariants: the CI fixture keeps them, and each one fails when a row
breaks it.

The store is the local one (SQLite and Parquet); the checks are the same queries on Delta.
"""
import datetime as dt

import numpy as np
import pytest

from steeldefect_platform import contract
from steeldefect_platform.contract import (
    COILS_TABLE, IMAGES_TABLE, LABELS_TABLE, MANIFEST_TABLE, SLICES_TABLE,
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
