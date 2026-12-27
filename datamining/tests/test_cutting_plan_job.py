"""The cutting-plan job's rows, without Spark: what each column holds, and the coils it
leaves out.

The job wrote the piece's maximum severity into a column named mean_severity, 0.0 and False
into the columns of an interval-aware grading that nothing computes, and the date as text.
Its Spark write is tested in test_cutting_plan_spark.py.
"""
import dataclasses
import datetime as dt
import importlib

import numpy as np
import pandas as pd
import pytest

from steeldefect_platform.obt_schema import ddl_columns

job = importlib.import_module("datamining.databricks.02_cutting_plan")
NOW = dt.datetime(2026, 12, 15, 12, 0, tzinfo=dt.timezone.utc)


def _defects(coils=("coil-1", "coil-2"), per_coil=12, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for coil in coils:
        for _ in range(per_coil):
            rows.append({"coil_id": coil, "pos_x_m": rng.uniform(0, 60),
                         "pos_y_m": rng.uniform(0, 1.5), "severity": rng.uniform(0, 1),
                         "coil_length_m": 60.0, "coil_width_m": 1.5})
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
        fractions = [plan[f"grade_{g}_frac"] for g in "ABC"] + [plan["scrap_frac"]]
        assert abs(sum(fractions) - 1.0) < 1e-9
        assert plan["created_ts"] == NOW and plan["solver"] == job.SOLVER


def test_nothing_that_was_not_computed_is_reported():
    plans, pieces, _ = job.plan_coils(_defects(), "2026-12-01", "m", NOW)
    assert all(p["n_uncertain_pieces"] is None and p["cqr_coverage"] is None for p in plans)
    assert all(p["sev_lo"] is None and p["sev_hi"] is None and p["grade_uncertain"] is None
               for p in pieces)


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
