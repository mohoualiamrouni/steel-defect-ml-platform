"""The cutting-plan job, without Spark: what each column holds, the coils it leaves out, and its
run on a local store.

The job wrote the piece's maximum severity into a column named mean_severity, 0.0 and False
into the columns of an interval-aware grading that nothing computes, and the date as text.
Its run on Delta is tested in test_cutting_plan_spark.py.
"""
import dataclasses
import datetime as dt
import importlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from datamining.cutting import plan_rows
from datamining.cutting.constraints import CuttingConstraints
from steeldefect_platform import contract
from steeldefect_platform.obt_schema import OBT_TABLE, ddl_columns
from steeldefect_platform.storage import SQLiteStore

job = importlib.import_module("datamining.databricks.02_cutting_plan")
NOW = dt.datetime(2026, 12, 15, 12, 0, tzinfo=dt.timezone.utc)


def _defects(coils=("coil-1", "coil-2"), per_coil=12, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for coil in coils:
        for _ in range(per_coil):
            rows.append({"coil_id": coil, "pos_x_m": rng.uniform(0, 60),
                         "pos_y_m": rng.uniform(0, 1.5), "severity": rng.uniform(0, 1),
                         "coil_length_m": 60.0, "coil_width_m": 1.5,
                         "source_version": "ci-fixture"})
    return pd.DataFrame(rows)


def test_each_coil_gets_a_plan_and_its_pieces_keyed_as_the_tables_declare():
    plans, pieces, left_out = job.plan_coils(_defects(), "2026-12-01", "models:/m@champion", NOW)
    assert left_out == [] and [p["coil_id"] for p in plans] == ["coil-1", "coil-2"]
    assert [p["plan_id"] for p in plans] == ["coil-1_2026-12-01", "coil-2_2026-12-01"]
    plan_columns = [name for name, _ in ddl_columns(job.PLANS_TABLE)]
    piece_columns = [name for name, _ in ddl_columns(job.PIECES_TABLE)]
    assert all(sorted(p) == sorted(plan_columns) for p in plans)
    assert all(sorted(p) == sorted(piece_columns) for p in pieces)
    for plan in plans:
        mine = [p for p in pieces if p["plan_id"] == plan["plan_id"]]
        assert plan["n_pieces"] == len(mine) and type(plan["n_pieces"]) is int
        whole = sum(p["area_m2"] for p in mine)
        assert whole == pytest.approx(60.0 * 1.5)
        shares = {grade: sum(p["area_m2"] for p in mine if p["grade"] == grade) / whole
                  for grade in ("A", "B", "C", "scrap")}
        assert len(set(shares.values())) == 4                  # none can stand for another
        for column, grade in (("grade_A_frac", "A"), ("grade_B_frac", "B"), ("grade_C_frac", "C"),
                              ("scrap_frac", "scrap")):
            assert plan[column] == pytest.approx(shares[grade]), column
        assert plan["yield_frac"] == pytest.approx(plan["total_value"] / whole) and whole > 1
        assert plan["created_ts"] == NOW and plan["solver"] == plan_rows.SOLVER
        assert (plan["run_id"], plan["source_version"]) == ("cutting-plan-2026-12-01", "ci-fixture")
        assert plan["n_cuts"] == len(mine) - 1 and plan["net_value"] == plan["total_value"]


def test_a_plan_says_all_that_it_was_made_with():
    plans, _, _ = job.plan_coils(_defects(), "2026-12-01", "m", NOW)
    constraints, grid, policy, promise = plan_rows.settings_of(plans[0]["config_json"])
    assert constraints == CuttingConstraints() and grid == (20, 5)      # DataminingConfig's
    assert (policy, promise) == (plans[0]["policy"], None) == ("point", None)
    dear = plan_rows.config_of(CuttingConstraints(cut_cost=3.0), (20, 5), "point")
    assert dear["cut_cost"] == 3.0 and plans[0]["cut_cost"] == 0.0
    assert len({p["config_sha256"] for p in [*plans, dear]}) == 2
    assert plan_rows.settings_of(dear["config_json"])[0] == CuttingConstraints(cut_cost=3.0)
    # a number is one setting, whatever its caller's type
    same = plan_rows.config_of(CuttingConstraints(cut_cost=3), (np.int64(20), 5), "point")
    assert same == dear and plan_rows.config_of(CuttingConstraints(), (20, 5), "point", 1) == (
        plan_rows.config_of(CuttingConstraints(), (20, 5), "point", 1.0))


def test_nothing_that_was_not_computed_is_reported():
    plans, pieces, _ = job.plan_coils(_defects(), "2026-12-01", "m", NOW)
    unknown = ("n_uncertain_pieces", "cqr_coverage", "expected_value", "classifier_model_version",
               "severity_model_version")
    assert all(p[name] is None for p in plans for name in unknown)
    assert all(p[name] is None for p in pieces for name in (
        "sev_lo", "sev_hi", "grade_uncertain", "grade_chance", "expected_value"))


def test_a_piece_reports_the_worst_severity_of_its_defects():
    defects = _defects(coils=("coil-1",), per_coil=20)
    _, pieces, _ = job.plan_coils(defects, "2026-12-01", "m", NOW)
    for piece in pieces:
        inside = defects[(defects["pos_x_m"] >= piece["x0_m"])
                         & (defects["pos_x_m"] < piece["x1_m"])
                         & (defects["pos_y_m"] >= piece["y0_m"])
                         & (defects["pos_y_m"] < piece["y1_m"])]
        if len(inside):
            assert piece["max_severity"] >= inside["severity"].max() - 1e-9


def test_the_configured_cost_of_a_cut_counts(monkeypatch):
    import datamining.config as config

    default = config.DataminingConfig()
    monkeypatch.setattr(config, "DataminingConfig",
                        lambda: dataclasses.replace(default, cut_cost=1000.0))
    plans, _, _ = job.plan_coils(_defects(), "2026-12-01", "m", NOW)
    assert [p["n_pieces"] for p in plans] == [1, 1]          # a coil is worth 90 at most
    assert {p["cut_cost"] for p in plans} == {1000.0}


def test_a_defect_on_the_far_edges_is_planned_with_its_coil():
    # The generators clip a position to the coil's size, and round the two apart.
    defects = _defects(coils=("coil-1",), per_coil=1)
    defects[["pos_x_m", "pos_y_m", "severity"]] = [[60.004, 1.5004, 0.9]]
    plans, pieces, left_out = job.plan_coils(defects, "2026-12-01", "m", NOW)
    assert left_out == [] and len(plans) == 1
    scrap = [p for p in pieces if p["grade"] == "scrap"]
    assert [(p["x1_m"], p["y1_m"], p["max_severity"]) for p in scrap] == [(60.0, 1.5, 0.9)]


@pytest.mark.parametrize("column, value", [("severity", np.nan), ("pos_x_m", np.nan),
                                           ("pos_y_m", np.nan), ("pos_x_m", 60.1),
                                           ("pos_y_m", -0.1)])
def test_a_coil_with_a_defect_to_score_or_to_place_gets_no_plan(column, value):
    # A defect without a position on its coil was in no piece, and the plan ignored it. The
    # coils around it keep their plans.
    defects = _defects(coils=("coil-1", "coil-2", "coil-3"))
    defects.loc[defects.index[defects["coil_id"] == "coil-2"][0], column] = value
    plans, pieces, left_out = job.plan_coils(defects, "2026-12-01", "m", NOW)
    assert left_out == ["coil-2"]
    assert [p["coil_id"] for p in plans] == ["coil-1", "coil-3"]
    assert {p["coil_id"] for p in pieces} == {"coil-1", "coil-3"}


def test_a_plan_names_the_model_that_gave_its_severities():
    defects = _defects(coils=("coil-1", "coil-2", "coil-3", "coil-4"))
    first = ~defects["coil_id"].duplicated()                    # one defect of each coil
    defects["severity_model_version"] = "models:/severity/4"
    defects.loc[defects["coil_id"] == "coil-2", "severity_model_version"] = None
    defects.loc[first & (defects["coil_id"] == "coil-3"), "severity_model_version"] = "another"
    defects.loc[first & (defects["coil_id"] == "coil-4"), "severity_model_version"] = None
    plans, pieces, left_out = job.plan_coils(defects, "2026-12-01", "models:/m@champion", NOW)
    named = [(p["coil_id"], p["severity_model_version"], p["model_uri"]) for p in plans]
    assert named == [("coil-1", "models:/severity/4", "models:/severity/4"),
                     ("coil-2", None, "models:/m@champion")]
    # severities of two models, or of one that is named and one that is not, make no plan
    assert left_out == ["coil-3", "coil-4"]
    assert {p["coil_id"] for p in pieces} == {"coil-1", "coil-2"}


def test_a_plan_s_source_is_that_of_its_defects_and_of_their_coil():
    defects = _defects()
    defects.loc[0, "source_version"] = None
    defects.loc[defects["coil_id"] == "coil-2", "source_version"] = None
    plans, _, _ = job.plan_coils(defects, "2026-12-01", "m", NOW,
                                 {"coil-1": "sim-coil", "coil-2": "sim-coil"})
    # no defect of the second one states its source: that of its coil is not the plan's
    assert [p["source_version"] for p in plans] == ["ci-fixture + sim-coil", None]
    assert plan_rows.source_of(["b", "a", "b"]) == "a + b" == plan_rows.source_of(["a"], "b")
    assert plan_rows.source_of(["a"], "a") == "a" and plan_rows.source_of([], None) is None


@pytest.fixture
def store(tmp_path):
    """The OBT of three coils seen on two days, on a local store."""
    s = SQLiteStore(tmp_path / "store")
    s.create_table(OBT_TABLE)
    rows = _defects(coils=("coil-1", "coil-2", "coil-3")).to_dict("records")
    days = {"coil-1": 1, "coil-2": 14, "coil-3": 15}
    s.append(OBT_TABLE, [
        {**row, "segmentation_id": f"s{k}", "line_id": "L1", "defect_kind": "local",
         "event_ts": NOW, "date_key": dt.date(2026, 12, days[row["coil_id"]])}
        for k, row in enumerate(rows)])
    yield s
    s.close()


def _coils(store, table):
    return store.query(f"SELECT DISTINCT coil_id FROM {table} ORDER BY coil_id")[
        "coil_id"].tolist()


def test_the_job_runs_on_a_local_store_and_replaces_what_it_plans_again(store):
    # coil-1 was seen before the start date, but for one defect: all its defects count
    store.db.execute(f"UPDATE {OBT_TABLE} SET date_key = '2026-12-20' WHERE segmentation_id = 's0'")
    store.append(OBT_TABLE, [{
        "segmentation_id": "old", "coil_id": "coil-0", "line_id": "L1", "defect_kind": "local",
        "event_ts": NOW, "date_key": dt.date(2026, 12, 1), "pos_x_m": 1.0, "pos_y_m": 1.0,
        "severity": 0.5, "coil_length_m": 60.0, "coil_width_m": 1.5}])
    assert job.main(store, since="2026-12-14") == 3
    assert _coils(store, job.PLANS_TABLE) == ["coil-1", "coil-2", "coil-3"]
    before = contract.checksums(store, (job.PLANS_TABLE, job.PIECES_TABLE))
    assert contract.plan_violations(store) == [] == contract.key_violations(store)
    assert job.main(store, since="2026-12-14") == 3                  # the same rows, once
    assert contract.checksums(store, (job.PLANS_TABLE, job.PIECES_TABLE)) == before

    # A coil left out loses its plan, one planned again its old pieces; the others keep theirs.
    store.db.execute(f"UPDATE {OBT_TABLE} SET severity = 0.0 WHERE coil_id = 'coil-1'")
    store.db.execute(f"UPDATE {OBT_TABLE} SET severity = NULL WHERE coil_id = 'coil-2'")
    assert job.main(store, since="2026-12-14") == 2
    for table in (job.PLANS_TABLE, job.PIECES_TABLE):
        assert _coils(store, table) == ["coil-1", "coil-3"]
    pieces = store.query(f"SELECT grade FROM {job.PIECES_TABLE} WHERE coil_id = 'coil-1'")
    assert pieces["grade"].tolist() == ["A"]
    assert contract.plan_violations(store) == []
    store.db.execute(f"UPDATE {OBT_TABLE} SET severity = NULL")
    assert job.main(store, since="2026-12-14") == 0
    assert _coils(store, job.PLANS_TABLE) == [] == _coils(store, job.PIECES_TABLE)


def test_the_job_reads_the_severity_s_model_from_an_obt_that_names_it(store):
    store.db.execute(f"UPDATE {OBT_TABLE} SET severity_model_version = 'models:/severity/4'"
                     f" WHERE coil_id = 'coil-1'")
    assert job.main(store, since="2026-12-01", model_uri="models:/m@champion") == 3
    model = f"SELECT severity_model_version AS v, model_uri AS uri FROM {job.PLANS_TABLE}"
    model = store.query(model + " ORDER BY coil_id")
    assert model["uri"].tolist() == ["models:/severity/4"] + 2 * ["models:/m@champion"]
    assert model["v"][0] == "models:/severity/4" and model["v"][1:].isna().all()
    # an OBT from before the column still gets its plans
    store.db.execute(f"ALTER TABLE {OBT_TABLE} DROP COLUMN severity_model_version")
    assert job.main(store, since="2026-12-01", model_uri="models:/m@champion") == 3
    assert set(store.query(f"SELECT model_uri FROM {job.PLANS_TABLE}")["model_uri"]) == {
        "models:/m@champion"}


def test_a_coil_of_the_test_has_no_plan_and_loses_the_one_it_had(store, capsys):
    assert job.main(store, since="2026-12-01") == 3
    store.create_table(contract.IMAGES_TABLE)
    store.append(contract.IMAGES_TABLE, [
        {"image_id": f"i{k}", "coil_id": f"coil-{k}", "split": split, "created_ts": NOW}
        for k, split in ((1, "pool"), (2, contract.TEST_SPLIT), (3, "ab_slice"))])
    assert job.main(store, since="2026-12-01") == 2
    for table in (job.PLANS_TABLE, job.PIECES_TABLE):
        assert _coils(store, table) == ["coil-1", "coil-3"]
    assert "1 coils are the test's, and get no plan" in capsys.readouterr().out
    # nor when it is the only one to plan
    store.db.execute(f"UPDATE {contract.IMAGES_TABLE} SET split = '{contract.TEST_SPLIT}'")
    assert job.main(store, since="2026-12-01") == 0
    assert _coils(store, job.PLANS_TABLE) == [] == _coils(store, job.PIECES_TABLE)


def test_the_plan_of_a_simulated_coil_says_so(store):
    store.create_table(contract.COILS_TABLE)
    store.append(contract.COILS_TABLE, [
        {"coil_id": "coil-1", "length_m": 60.0, "width_m": 1.5, "source_version": "sim-coil"},
        {"coil_id": "coil-2", "length_m": 60.0, "width_m": 1.5}])
    assert plan_rows.coil_sources(store) == {"coil-1": "sim-coil"}
    assert job.main(store, since="2026-12-01") == 3
    source = f"SELECT source_version AS v FROM {job.PLANS_TABLE} ORDER BY coil_id"
    made = store.query(source)["v"].tolist()
    assert made == ["ci-fixture + sim-coil", "ci-fixture", "ci-fixture"]
    # and the plans from before the column get the same
    store.db.execute(f"UPDATE {job.PLANS_TABLE} SET policy = NULL, source_version = NULL")
    assert plan_rows.bring_up_to_date(store) == 3
    assert store.query(source)["v"].tolist() == made


def test_the_job_writes_to_a_table_that_holds_a_plan_twice_or_a_plan_without_its_key(store):
    """Runs from before the replacement, and an older table without ``plan_id``, left such rows: no
    key names one of them. They stop no run, and the plans made again are held once."""
    assert job.main(store, since="2026-12-01") == 3
    tables = (job.PLANS_TABLE, job.PIECES_TABLE)
    before = contract.checksums(store, tables)
    store.db.execute(f"INSERT INTO {job.PLANS_TABLE} SELECT * FROM {job.PLANS_TABLE}")
    store.db.execute(f"INSERT INTO {job.PLANS_TABLE} (coil_id, solver) VALUES ('coil-8', 'lines')")
    store.db.execute(f"UPDATE {job.PLANS_TABLE} SET policy = NULL")
    assert plan_rows.bring_up_to_date(store) == 0
    found = contract.key_violations(store)
    for _ in range(2):
        assert job.main(store, since="2026-12-01") == 3
    assert len(found) == 2 and len(contract.key_violations(store)) == 1      # the row without a key
    store.db.execute(f"DELETE FROM {job.PLANS_TABLE} WHERE plan_id IS NULL")
    assert contract.checksums(store, tables) == before


def test_the_plans_of_an_older_schema_get_what_is_known_of_them(store):
    older = [(n, k) for n, k in ddl_columns(job.PLANS_TABLE)][:14]
    assert older[-1][0] == "created_ts"
    kinds = {"STRING": "TEXT", "INT": "INTEGER", "DOUBLE": "REAL", "TIMESTAMP": "TEXT"}
    store.db.execute(f"CREATE TABLE {job.PLANS_TABLE} ("
                     + ", ".join(f"{n} {kinds[k]}" for n, k in older) + ")")
    store.db.executemany(
        f"INSERT INTO {job.PLANS_TABLE} (plan_id, coil_id, n_pieces, total_value, solver)"
        f" VALUES (?, ?, ?, ?, ?)",
        [("first", "coil-1", 3, 80.0, "guillotine_dp_v1"),
         ("second", "coil-2", 2, 85.0, "guillotine_dp_v2"),
         ("lost", "coil-9", 1, 90.0, "guillotine_dp_v1"),
         ("uncounted", "coil-9", None, 70.0, "guillotine_dp_v1"),
         ("unvalued", "coil-9", 4, None, "guillotine_dp_v1")])
    store.db.execute(f"UPDATE {OBT_TABLE} SET source_version = 'other'"
                     f" WHERE segmentation_id = 's0'")
    assert contract.plan_violations(store) == []             # an older table: nothing to compare
    given, update = [], store.update
    store.update = lambda table, rows, keys: (given.extend(rows), update(table, rows, keys))
    assert plan_rows.bring_up_to_date(store) == 5
    # SQLite makes NULL of a NaN, and Spark keeps it
    assert {row["plan_id"]: row["net_value"] for row in given} == {
        "first": 80.0, "second": None, "lost": 90.0, "uncounted": 70.0, "unvalued": None}
    assert store.columns(job.PLANS_TABLE) == [n for n, _ in ddl_columns(job.PLANS_TABLE)]
    got = store.query(f"SELECT plan_id, policy, n_cuts, cut_cost, net_value, source_version,"
                      f" config_json FROM {job.PLANS_TABLE}").set_index("plan_id")
    known = got.astype(object).where(got.notna(), None).to_dict("index")
    assert known["first"] == {"policy": "point", "n_cuts": 2, "cut_cost": 0.0, "net_value": 80.0,
                              "source_version": "ci-fixture + other", "config_json": None}
    # the second solver's cost is not on record, nor is the source of a coil the OBT lost
    assert known["second"] == {"policy": "point", "n_cuts": 1, "cut_cost": None, "net_value": None,
                               "source_version": "ci-fixture", "config_json": None}
    assert known["lost"]["source_version"] is None and known["lost"]["net_value"] == 90.0
    # what follows from a number that its row does not hold stays unknown, and stops nothing
    of = {name: tuple(known[name][c] for c in ("policy", "n_cuts", "cut_cost", "net_value"))
          for name in ("uncounted", "unvalued")}
    assert of == {"uncounted": ("point", None, 0.0, 70.0), "unvalued": ("point", 3, 0.0, None)}
    assert plan_rows.bring_up_to_date(store) == 0


def test_the_demo_notebook_reads_the_plans_of_the_run_that_it_makes():
    notebook = Path(job.__file__).resolve().parents[2] / (
        "steeldefect_platform/notebooks/00_demo_databricks.py")
    code = notebook.read_text(encoding="utf-8")
    assert 'job_cutting(since="2026-01-01")' in code
    assert code.count("FROM steeldefect.cutting_plans") == code.count(
        f"WHERE run_id = '{job.run_id('2026-01-01')}'") == 2
