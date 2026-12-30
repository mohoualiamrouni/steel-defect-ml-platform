"""The storage interface: SQLite and Parquet as the contract's local store, and the calls the
Spark store makes (``test_storage_spark.py`` runs it on Spark and Delta, in the CI's spark
job).

The SQLite store checks each value against its column's type, as Spark checks a DataFrame
against its schema, so that a job that passes locally does not fail on Delta for a type.
"""
import datetime as dt
import sqlite3
from pathlib import PurePosixPath, PureWindowsPath
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from steeldefect_platform import contract
from steeldefect_platform.obt_schema import (
    COMPANION_DDL, OBT_DDL, OBT_TABLE, ddl_schema, not_null_columns, table_columns,
)
from steeldefect_platform.storage import (
    SparkStore, SQLiteStore, _spark_value, as_store, in_utc, one_embedding_space,
    read_only_address, time_zone,
)

COILS = "steeldefect.coils"
UTC = dt.timezone.utc
NOW = dt.datetime(2026, 12, 16, 9, 30, tzinfo=UTC)


@pytest.fixture
def store(tmp_path):
    s = SQLiteStore(tmp_path / "store")
    yield s
    s.close()


@pytest.mark.parametrize("table", [OBT_TABLE, *COMPANION_DDL])
def test_every_contract_table_is_created_from_its_ddl(store, table):
    store.create_table(table)
    store.create_table(table)                       # IF NOT EXISTS
    expected = [n for n, k in table_columns(table) if not k.upper().startswith("ARRAY")]
    assert store.has_table(table) and store.columns(table) == expected


def test_the_obt_keeps_its_not_null_columns_and_leaves_its_embedding_to_parquet(store):
    store.create_table(OBT_TABLE)
    assert "cnn_vector" not in store.columns(OBT_TABLE)
    assert not_null_columns(OBT_TABLE) == ["segmentation_id", "coil_id", "line_id", "event_ts",
                                           "date_key", "defect_kind"]
    with pytest.raises(sqlite3.IntegrityError):
        store.append(OBT_TABLE, [{"segmentation_id": "s", "line_id": "L1", "event_ts": NOW,
                                  "date_key": dt.date(2026, 12, 16), "defect_kind": "local"}])
    with pytest.raises(ValueError, match="write_embeddings"):
        store.append(OBT_TABLE, [{"segmentation_id": "s", "cnn_vector": [0.1, 0.2]}])


@pytest.mark.parametrize("column, value, error", [
    ("coil_id", 7, TypeError),                       # STRING takes a string
    ("length_m", "10", TypeError),                   # DOUBLE takes a number
    ("length_m", True, TypeError),
    ("created_ts", "2026-12-16T09:30:00", TypeError),     # TIMESTAMP takes a datetime
    ("created_ts", dt.datetime(2026, 12, 16), ValueError),  # with its time zone
    ("nope", 1, ValueError),                         # a column the table does not have
])
def test_a_value_spark_would_refuse_is_refused(store, column, value, error):
    store.create_table(COILS)
    with pytest.raises(error):
        store.append(COILS, [{"coil_id": "c1", column: value}])
    assert store.query(f"SELECT COUNT(*) AS n FROM {COILS}")["n"].iloc[0] == 0


def test_values_come_back_as_written(store):
    store.create_table("steeldefect.labels")
    store.create_table("steeldefect.drift_checks")
    paris = dt.timezone(dt.timedelta(hours=1))
    store.append("steeldefect.labels", [{"image_id": "i1", "al_cycle": np.int64(2), "label": 3,
                                         "labeled_ts": NOW.astimezone(paris),
                                         "source_version": "ci-fixture"}])
    store.append("steeldefect.drift_checks", [{"run_id": "r", "cohort": "c", "value": np.float32(0.5),
                                               "p_value": float("nan"), "drift": np.bool_(True)}])
    label = store.query("SELECT * FROM steeldefect.labels").iloc[0]
    assert (label["al_cycle"], label["label"]) == (2, 3)
    assert label["labeled_ts"] == "2026-12-16T09:30:00+00:00"      # the instant, in UTC
    check = store.query("SELECT * FROM steeldefect.drift_checks").iloc[0]
    assert check["value"] == 0.5 and pd.isna(check["p_value"]) and check["drift"] == 1


def test_a_store_opened_to_be_read_is_not_changed(store, tmp_path):
    store.create_table(COILS)
    store.append(COILS, [{"coil_id": "c1", "length_m": 9.5}])
    (tmp_path / "store" / "embeddings").rmdir()
    read = SQLiteStore(tmp_path / "store", read_only=True)
    assert read.query(f"SELECT length_m FROM {COILS}")["length_m"].tolist() == [9.5]
    assert read.has_table(COILS) and "length_m" in read.columns(COILS)
    read.temp_view("asked", [("c1",), ("c2",)], "coil_id STRING")        # held beside the store
    assert len(read.query(f"SELECT c.coil_id FROM {COILS} c JOIN asked USING (coil_id)")) == 1
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        read.append(COILS, [{"coil_id": "c2"}])
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        read.create_table(contract.IMAGES_TABLE)
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        read.write_embeddings("models:/m/1", ["s1"], np.ones((1, 3)))
    read.close()
    assert [p.name for p in (tmp_path / "store").iterdir()] == ["steeldefect.sqlite"]
    assert store.query(f"SELECT coil_id FROM {COILS}")["coil_id"].tolist() == ["c1"]


@pytest.mark.parametrize("path, address", [
    (PurePosixPath("/runs/a #1/x"), "file:///runs/a%20%231/x?mode=ro"),
    (PureWindowsPath("C:/runs/50%/x"), "file:///C:/runs/50%25/x?mode=ro"),
    (PureWindowsPath("//server/share/a #1/x"), "file:////server/share/a%20%231/x?mode=ro")])
def test_the_address_of_a_store_to_be_read_names_no_server(path, address):
    assert read_only_address(path) == address


@pytest.mark.parametrize("name", ["store", "a #1 50% run", "%41", "é & b=c"])
def test_a_store_is_read_whatever_its_folder_is_called(tmp_path, monkeypatch, name):
    held = SQLiteStore(tmp_path / name)
    held.create_table(COILS)
    held.append(COILS, [{"coil_id": "c1"}])
    held.close()
    monkeypatch.chdir(tmp_path)
    for folder in (tmp_path / name, name):                  # a relative folder too
        read = SQLiteStore(folder, read_only=True)
        assert read.query(f"SELECT coil_id FROM {COILS}")["coil_id"].tolist() == ["c1"]
        read.close()


def test_a_store_that_is_not_there_is_not_made_by_reading_it(tmp_path):
    with pytest.raises(sqlite3.OperationalError, match="unable to open"):
        SQLiteStore(tmp_path / "nowhere", read_only=True)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("value, zone, utc", [
    ("2026-03-02T07:00:00+01:00", None, "2026-03-02T06:00:00+00:00"),              # SQLite
    (pd.Timestamp("2026-03-02 07:00:00"), "Europe/Paris", "2026-03-02T06:00:00+00:00"),   # Spark
    (pd.Timestamp("2026-07-02 08:00:00"), "Europe/Paris", "2026-07-02T06:00:00+00:00"),
    (pd.Timestamp("2026-03-02 06:00:00"), None, "2026-03-02T06:00:00+00:00"),
    # the hour that the end of summer time repeats: the first of the two, unless the text says
    (pd.Timestamp("2026-10-25 01:59:59"), "Europe/Paris", "2026-10-24T23:59:59+00:00"),
    (pd.Timestamp("2026-10-25 02:30:00"), "Europe/Paris", "2026-10-25T00:30:00+00:00"),
    (pd.Timestamp("2026-10-25 03:00:00"), "Europe/Paris", "2026-10-25T02:00:00+00:00"),
    ("2026-10-25T02:30:00+01:00", "Europe/Paris", "2026-10-25T01:30:00+00:00"),
    (None, None, None), (pd.NaT, "Europe/Paris", None), (float("nan"), None, None)])
def test_a_time_of_either_store_is_read_in_utc(value, zone, utc):
    read = in_utc(value, zone)
    assert (read if read is None else read.isoformat()) == utc


def test_a_time_that_no_clock_of_its_zone_showed_is_refused():
    """Spark cannot give one: the zone is not that of the session, or the time was made up."""
    with pytest.raises(Exception, match="2026-03-29 02:30:00"):     # pytz's own, or a ValueError
        in_utc(pd.Timestamp("2026-03-29 02:30:00"), "Europe/Paris")


def test_the_time_zone_of_a_store_is_that_of_its_spark_session(store):
    session = SimpleNamespace(conf={"spark.sql.session.timeZone": "Europe/Paris"})
    assert time_zone(SparkStore(session)) == "Europe/Paris" and time_zone(store) is None


def test_an_older_table_takes_new_columns_only_once_they_are_added(store):
    store.db.execute(f"CREATE TABLE {COILS} (coil_id TEXT)")
    with pytest.raises(ValueError, match="add_columns"):
        store.append(COILS, [{"coil_id": "c1", "source_version": "ci-fixture"}])
    store.append(COILS, [{"coil_id": "c0"}])
    store.add_columns(COILS, [("source_version", "STRING"), ("length_m", "DOUBLE")])
    store.append(COILS, [{"coil_id": "c1", "source_version": "ci-fixture"}])
    rows = store.query(f"SELECT coil_id, source_version FROM {COILS} ORDER BY coil_id")
    assert rows["coil_id"].tolist() == ["c0", "c1"]
    assert pd.isna(rows["source_version"].iloc[0]) and rows["source_version"].iloc[1] == "ci-fixture"


def test_a_merge_replaces_rows_by_key_and_is_all_or_nothing(store):
    store.create_table(COILS)
    store.append(COILS, [{"coil_id": "c1", "length_m": 1.0}, {"coil_id": "c2", "length_m": 2.0}])
    store.merge(COILS, [{"coil_id": "c2", "length_m": 20.0}, {"coil_id": "c3", "length_m": 3.0}],
                keys=["coil_id"])
    got = store.query(f"SELECT coil_id, length_m FROM {COILS} ORDER BY coil_id")
    assert got.values.tolist() == [["c1", 1.0], ["c2", 20.0], ["c3", 3.0]]
    with pytest.raises(TypeError):                 # the second row is wrong: nothing changes
        store.merge(COILS, [{"coil_id": "c1", "length_m": 9.0}, {"coil_id": "c4", "length_m": "x"}],
                    keys=["coil_id"])
    with pytest.raises(ValueError, match="share a key"):
        store.merge(COILS, [{"coil_id": "c1"}, {"coil_id": "c1"}], keys=["coil_id"])
    with pytest.raises(ValueError, match="no value for the key"):
        store.merge(COILS, [{"length_m": 1.0}], keys=["coil_id"])
    assert store.query(f"SELECT coil_id, length_m FROM {COILS} ORDER BY coil_id").equals(got)


def test_a_whole_is_replaced_at_once_whatever_the_number_of_its_rows(store):
    table, keys = "steeldefect.cutting_plan_pieces", ["plan_id", "piece_idx"]
    store.create_table(table)

    def pieces(plan, *grades):
        return [{"plan_id": plan, "piece_idx": k, "grade": g} for k, g in enumerate(grades)]

    def held():
        return store.query(f"SELECT plan_id, piece_idx, grade FROM {table}"
                           f" ORDER BY plan_id, piece_idx").values.tolist()

    store.append(table, pieces("p1", "A", "B", "C") + pieces("p2", "A", "B") + pieces("p3", "A"))
    # p1 has now one piece, p2 none, p4 comes, and p3, which is not named, stays
    store.replace(table, "plan_id", ["p1", "p2", "p4"], pieces("p1", "B") + pieces("p4", "C"), keys)
    after = [["p1", 0, "B"], ["p3", 0, "A"], ["p4", 0, "C"]]
    assert held() == after
    for rows, error, message in (
            (pieces("p1", "A", 7), TypeError, "STRING"),       # the second row is wrong
            (pieces("p1", "A") + pieces("p3", "B"), ValueError, "'p3'"),
            (2 * pieces("p1", "A"), ValueError, "share a key"),
            ([{"plan_id": "p1", "grade": "A"}], ValueError, "no value for the key")):
        with pytest.raises(error, match=message):
            store.replace(table, "plan_id", ["p1"], rows, keys)
        assert held() == after                                 # nothing was taken away
    # by a column outside the key, a row that stays could have the key of a new one
    with pytest.raises(ValueError, match="grade is not part of the key"):
        store.replace(table, "grade", ["B"], [{"plan_id": "p3", "piece_idx": 0, "grade": "B"}],
                      keys)
    # the disk fills up between the two halves of the replacement: the old rows are still there
    store.db.execute("CREATE TRIGGER steeldefect.full BEFORE INSERT ON cutting_plan_pieces"
                     " WHEN NEW.piece_idx = 1 BEGIN SELECT RAISE(ABORT, 'the disk is full'); END")
    with pytest.raises(sqlite3.IntegrityError, match="the disk is full"):
        store.replace(table, "plan_id", ["p1"], pieces("p1", "A", "A"), keys)
    store.db.execute("DROP TRIGGER steeldefect.full")
    assert held() == after
    # a key that the table held twice is held once
    store.append(table, pieces("p1", "C"))
    store.replace(table, "plan_id", ["p1"], pieces("p1", "B"), keys)
    assert held() == after
    store.replace(table, "plan_id", ["p1", "p3"], [], keys)
    assert held() == [["p4", 0, "C"]]


def test_an_older_table_is_brought_to_the_columns_of_its_ddl(store):
    """The OBT's vector is not a column here: it is neither missing nor added."""
    store.db.execute(f"CREATE TABLE {OBT_TABLE} (segmentation_id TEXT)")
    contract.ensure_table(store, OBT_TABLE)
    whole = [name for name, _ in table_columns(OBT_TABLE) if name != "cnn_vector"]
    assert store.columns(OBT_TABLE) == whole
    contract.ensure_table(store, OBT_TABLE)
    assert store.columns(OBT_TABLE) == whole


@pytest.mark.parametrize("value, kind, taken", [
    (5, "DOUBLE", 5.0), (np.int64(5), "FLOAT", 5.0), (np.float32(0.5), "DOUBLE", 0.5),
    (np.int64(5), "INT", 5), (5, "BIGINT", 5), (True, "DOUBLE", True), (None, "DOUBLE", None),
    ("5", "DOUBLE", "5")])
def test_what_the_two_stores_take_alike_is_what_spark_checks(value, kind, taken):
    """Spark's check of a schema refuses an int for a DOUBLE, and a numpy scalar; a bool and a text
    stay as they are for it to refuse."""
    found = _spark_value(value, kind)
    assert found == taken and type(found) is type(taken)


def test_an_update_sets_the_columns_it_carries_and_no_other(store):
    store.create_table(COILS)
    store.append(COILS, [{"coil_id": "c1", "length_m": 1.0, "grade": "A", "created_ts": NOW},
                         {"coil_id": "c2", "length_m": 2.0, "grade": "B"}])
    store.update(COILS, [{"coil_id": "c2", "grade": "Z"}, {"coil_id": "c1", "grade": None}],
                 keys=["coil_id"])
    got = store.query(f"SELECT coil_id, length_m, grade, created_ts FROM {COILS} ORDER BY coil_id")
    # NULL reads back as None under pandas 2 and as NaN under pandas 3: pd.isna takes both
    row = got.set_index("coil_id").to_dict("index")
    assert (row["c1"]["length_m"], row["c1"]["created_ts"]) == (1.0, "2026-12-16T09:30:00+00:00")
    assert pd.isna(row["c1"]["grade"])
    assert (row["c2"]["length_m"], row["c2"]["grade"]) == (2.0, "Z") and pd.isna(
        row["c2"]["created_ts"])
    with pytest.raises(KeyError, match="1 row"):          # c9 is not there: nothing changes
        store.update(COILS, [{"coil_id": "c1", "grade": "Y"}, {"coil_id": "c9", "grade": "Y"}],
                     keys=["coil_id"])
    with pytest.raises(TypeError):
        store.update(COILS, [{"coil_id": "c1", "length_m": "long"}], keys=["coil_id"])
    for rows, message in (([{"coil_id": "c1", "grade": "Y"}, {"coil_id": "c2"}], "same columns"),
                          ([{"grade": "Y"}], "no value for the key"),
                          ([{"coil_id": "c1"}], "at least one column"),
                          ([{"coil_id": "c1", "grade": "Y"}, {"coil_id": "c1", "grade": "X"}],
                           "share a key")):
        with pytest.raises(ValueError, match=message):
            store.update(COILS, rows, keys=["coil_id"])
    assert store.query(f"SELECT coil_id, length_m, grade, created_ts FROM {COILS}"
                       f" ORDER BY coil_id").equals(got)
    # A key held by two rows (the key invariant broken) cannot hide a missing one.
    store.append(COILS, [{"coil_id": "c1", "length_m": 3.0}])
    with pytest.raises(KeyError, match="1 row"):
        store.update(COILS, [{"coil_id": "c1", "grade": "Y"}, {"coil_id": "c9", "grade": "Y"}],
                     keys=["coil_id"])
    with pytest.raises(ValueError, match="several rows"):
        store.update(COILS, [{"coil_id": "c1", "grade": "Y"}], keys=["coil_id"])


def test_an_update_of_a_defect_keeps_its_other_columns_and_its_vector(store):
    store.create_table(OBT_TABLE)
    row = {"segmentation_id": "s1", "coil_id": "c1", "line_id": "L1", "image_id": "i1",
           "event_ts": NOW, "date_key": NOW.date(), "defect_kind": "local", "cnn_dim": 2,
           "cnn_model_uri": "m"}
    store.append(OBT_TABLE, [row])
    store.write_embeddings("m", ["s1"], np.array([[0.6, 0.8]], np.float32))
    store.update(OBT_TABLE, [{"segmentation_id": "s1", "defect_type": "scratches",
                              "steeldefect_class_conf": np.float64(0.9), "al_cycle": np.int64(2),
                              "is_labeled": np.bool_(True)}], keys=["segmentation_id"])
    got = store.query(f"SELECT * FROM {OBT_TABLE}").iloc[0]
    assert (got["defect_type"], got["al_cycle"], got["is_labeled"]) == ("scratches", 2, 1)
    assert (got["coil_id"], got["cnn_dim"], got["cnn_model_uri"]) == ("c1", 2, "m")
    assert np.isclose(got["steeldefect_class_conf"], 0.9)
    assert store.read_embeddings("m")[1].tolist() == [[np.float32(0.6), np.float32(0.8)]]
    with pytest.raises(ValueError, match="not stored in SQLite"):
        store.update(OBT_TABLE, [{"segmentation_id": "s1", "cnn_vector": [0.0, 1.0]}],
                     keys=["segmentation_id"])


def test_queries_take_named_parameters_and_temporary_relations(store):
    store.create_table(COILS)
    store.append(COILS, [{"coil_id": f"c{j}", "length_m": float(j)} for j in range(5)])
    store.temp_view("chosen", [("c1",), ("c3",), ("c9",)], "coil_id STRING")
    got = store.query(f"SELECT c.coil_id FROM {COILS} c JOIN chosen s ON s.coil_id = c.coil_id"
                      f" WHERE c.length_m >= :least ORDER BY c.coil_id", {"least": 2})
    assert got["coil_id"].tolist() == ["c3"]
    store.temp_view("chosen", [("c0",)], "coil_id STRING")          # replaced, not appended
    assert store.query("SELECT COUNT(*) AS n FROM chosen")["n"].iloc[0] == 1


def test_embeddings_are_read_one_model_at_a_time(store):
    store.write_embeddings("m@1", ["a", "b"], np.eye(2, 3))
    store.write_embeddings("m@1", ["b", "c"], np.full((2, 3), 2.0))   # b replaced
    ids, vectors, uri = store.read_embeddings(segmentation_ids=["c", "a", "b"])
    assert (ids, uri) == (["c", "a", "b"], "m@1") and vectors.dtype == np.float32
    np.testing.assert_array_equal(vectors, [[2, 2, 2], [1, 0, 0], [2, 2, 2]])
    with pytest.raises(ValueError, match="dimension"):
        store.write_embeddings("m@1", ["d"], np.zeros((1, 4)))
    with pytest.raises(KeyError):
        store.read_embeddings(model_uri="m@1", segmentation_ids=["z"])
    store.write_embeddings("other@2", ["a"], np.zeros((1, 5)))
    assert store.embedding_models() == ["m@1", "other@2"]
    with pytest.raises(ValueError, match="one embedding space per read"):
        store.read_embeddings()
    assert store.read_embeddings(model_uri="other@2")[1].shape == (1, 5)


@pytest.mark.parametrize("uris, dims, lengths, message", [
    (["a", "b"], [3, 3], [3, 3], "one embedding space"),
    (["a", None], [3, 3], [3, 3], "no model URI"),
    (["a", "a"], [3, 4], [3, 4], "declare dimensions"),
    (["a", "a"], [3, float("nan")], [3, 3], "no dimension"),
    (["a", "a"], [3, 3], [3, 4], "have lengths"),
])
def test_one_embedding_space_refuses_mixed_vectors(uris, dims, lengths, message):
    with pytest.raises(ValueError, match=message):
        one_embedding_space(uris, dims, lengths)
    assert one_embedding_space(["a", "a"], [3, 3], [3, 3]) == "a"


class _Recorder:
    """The calls a SparkStore makes to its session, whose tables have the columns of their DDL
    but those ``lacking``."""

    def __init__(self, lacking=()):
        self.calls, self.lacking = [], lacking

    def sql(self, statement, args=None):
        self.calls.append(("sql", statement, args))
        return type("Frame", (), {"toPandas": lambda _: pd.DataFrame({"n": [1]})})()

    def table(self, name):
        columns = [n for n, _ in table_columns(name) if n not in self.lacking]
        return type("Table", (), {"columns": columns})()

    def createDataFrame(self, data, schema):
        self.calls.append(("frame", list(data), schema))
        calls = self.calls

        class Frame:
            def createOrReplaceTempView(self, name):
                calls.append(("view", name))

            @property
            def write(self):
                class Writer:
                    def format(self, kind):
                        calls.append(("format", kind))
                        return self

                    def mode(self, mode):
                        calls.append(("mode", mode))
                        return self

                    def saveAsTable(self, name):
                        calls.append(("save", name))
                return Writer()
        return Frame()


def test_the_spark_store_makes_the_calls_the_jobs_made():
    spark = _Recorder()
    store = as_store(spark)
    assert isinstance(store, SparkStore) and as_store(store) is store
    store.create_table(COILS)
    store.create_table(OBT_TABLE)
    store.add_columns(COILS, [("a", "STRING"), ("b", "INT")])
    store.query("SELECT 1 WHERE x = :x", {"x": 1})
    store.append(COILS, [{"coil_id": "c1", "created_ts": NOW}])
    store.temp_view("v", [("c1",)], "coil_id STRING")
    assert spark.calls[:4] == [
        ("sql", COMPANION_DDL[COILS], None), ("sql", OBT_DDL, None),
        ("sql", f"ALTER TABLE {COILS} ADD COLUMNS (a STRING, b INT)", None),
        ("sql", "SELECT 1 WHERE x = :x", {"x": 1})]
    names = [n for n, _ in table_columns(COILS)]
    row = tuple(NOW if n == "created_ts" else "c1" if n == "coil_id" else None for n in names)
    assert spark.calls[4:9] == [("frame", [row], ddl_schema(COILS)), ("format", "delta"),
                                ("mode", "append"), ("save", COILS),
                                ("frame", [("c1",)], "coil_id STRING")]
    assert spark.calls[9] == ("view", "v")
    with pytest.raises(ValueError, match="no column"):
        store.append(COILS, [{"nope": 1}])
    with pytest.raises(KeyError):
        store.create_table("steeldefect.unknown")


def test_the_spark_store_loses_no_column_that_an_older_table_lacks():
    # A merge on Delta drops, without a word, the columns that its target has not.
    spark = _Recorder(lacking=("source_version", "run_id"))
    store = SparkStore(spark)
    row = {"coil_id": "c1", "source_version": "ci-fixture"}
    with pytest.raises(ValueError, match="add_columns"):
        store.append(COILS, [row])
    assert spark.calls == []
    store.append(COILS, [{"coil_id": "c1", "source_version": None}])       # nothing is lost
    [(_, [values], schema)] = [c for c in spark.calls if c[0] == "frame"]
    assert "source_version" not in schema and "run_id" not in schema and values[0] == "c1"
    assert len(values) == len(schema.split(", ")) == len(table_columns(COILS)) - 2


def test_the_spark_store_refuses_rows_without_a_key_of_their_own():
    # On Delta a merge would insert both of two new rows that share a key.
    spark, table, keys = _Recorder(), "steeldefect.cutting_plan_pieces", ["plan_id", "piece_idx"]
    store, piece = SparkStore(spark), {"plan_id": "p1", "piece_idx": 0}
    for write in (lambda rows: store.merge(table, rows, keys),
                  lambda rows: store.replace(table, "plan_id", ["p1"], rows, keys)):
        for rows, message in (([piece, piece], "share a key"),
                              ([{"plan_id": "p1"}], "no value for the key")):
            with pytest.raises(ValueError, match=message):
                write(rows)
    with pytest.raises(ValueError, match="'p1'"):
        store.replace(table, "plan_id", ["p2"], [piece], keys)
    assert spark.calls == []


def test_a_sqlite_store_is_its_own_store(tmp_path):
    s = SQLiteStore(tmp_path / "s")
    try:
        assert as_store(s) is s
        assert not s.has_table(COILS)
        with pytest.raises(KeyError):
            s.columns(COILS)
        with pytest.raises(ValueError, match="schema"):
            s.columns("other.coils")
        with pytest.raises(KeyError):
            s.create_table("steeldefect.unknown")
    finally:
        s.close()
