"""The case file of a complaint, its facts and its text, on a small store written by hand: one coil
planned by three runs, its five defects, and the moves of ``@champion``. No model is fitted."""
import dataclasses
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pandas as pd
import pytest

from datamining.cutting.constraints import CuttingConstraints
from datamining.cutting.plan_rows import config_of
from steeldefect_decision import case, case_facts, planning
from steeldefect_platform import contract
from steeldefect_platform.obt_schema import OBT_TABLE, not_null_columns
from steeldefect_platform.storage import SQLiteStore

START = dt.datetime(2026, 1, 1, 6, tzinfo=dt.timezone.utc)
SIMULATED, FIXTURE = "neu-det-v1+sim-coil-v1", "ci-fixture"
HEAD, SEVERITY = "models:/head", "models:/severity"
#: The coils: their length, width, steel grade and customer.
COILS = {"C1": (100.5, 1.2, "DP600", "OEM_X"), "C2": (50.0, 1.0, "S235", "OEM_Y")}
#: The defects: their coil, their place, their piece, their area, their severity and its interval,
#: and the chances of A, B, C and scrap.
DEFECTS = {"i1": ("C1", 45.0, 0.5, 1, 0.11, (0.51, 0.42, 0.63), (0.0, 0.25, 0.70, 0.05)),
           "i2": ("C1", 45.6, 0.4, 1, 0.12, (0.33, 0.21, 0.45), (0.1, 0.5, 0.4, 0.0)),
           "i3": ("C1", 55.0, 0.2, 1, 0.13, (0.22, 0.12, 0.37), (0.2, 0.6, 0.2, 0.0)),
           "i4": ("C1", 70.0, 0.8, 3, 0.14, (0.58, 0.44, 0.71), (0.0, 0.1, 0.6, 0.3)),
           "i5": ("C1", 95.0, 0.3, 4, 0.15, (0.31, 0.24, 0.39), (0.02, 0.96, 0.02, 0.0)),
           "j1": ("C2", 10.0, 0.5, 0, 0.16, (0.55, 0.43, 0.59), (0.0, 0.0, 0.97, 0.03)),
           "j2": ("C2", 35.0, 0.5, 1, 0.17, (0.30, 0.23, 0.38), (0.0, 0.99, 0.01, 0.0))}
#: What the second head said of every defect, and the first one of i1.
SURE, WRONG = {"crazing": 0.02, "scratches": 0.98}, {"crazing": 0.7, "scratches": 0.3}
#: The pieces of a coil: from, to, along it and across it, their quality, and the chance that they
#: hold it. The pieces 1 and 2 of C1 lie side by side.
CUT = {"C1": ((0.0, 40.0, 0.0, 1.2, "A", 1.0), (40.0, 60.0, 0.0, 0.7, "C", 0.95),
              (40.0, 60.0, 0.7, 1.2, "A", 1.0), (60.0, 90.0, 0.0, 1.2, "scrap", 1.0),
              (90.0, 100.5, 0.0, 1.2, "B", 0.98)),
       "C2": ((0.0, 30.0, 0.0, 1.0, "C", 0.97), (30.0, 50.0, 0.0, 1.0, "B", 0.99))}
WORTH = {"A": 1.0, "B": 0.7, "C": 0.4, "scrap": 0.0}
#: The runs: the coils, the versions of the head and of the severity model, when (hours), and more.
RUNS = {"second": (("C1", "C2"), 2, 1, 3.5, {}), "first": (("C1",), 1, 1, 4.5, {}),
        "old": (("C1",), 2, 9, 0.0, {"policy": planning.POINT, "stated": False})}
GRADES = ("p_grade_a", "p_grade_b", "p_grade_c", "p_scrap")


def _after(hours):
    return START + dt.timedelta(hours=hours)


def _worst(coil, piece):
    """The severity that a piece states, with its interval: the worst of its defects'."""
    held = [of[5] for of in DEFECTS.values() if of[0] == coil and of[3] == piece]
    return dict(zip(("max_severity", "sev_lo", "sev_hi"), map(max, zip((0.0,) * 3, *held))))


def _plan(run, coil, head, severity, hours, policy=planning.EXPECTED, stated=True):
    """The rows of a plan: its own, its pieces', its defects'."""
    plan_id = f"{run}-{coil}"
    cut = [{"plan_id": plan_id, "coil_id": coil, "piece_idx": k, "x0_m": x0, "x1_m": x1,
            "y0_m": y0, "y1_m": y1, "area_m2": (x1 - x0) * (y1 - y0), "grade": grade,
            "piece_value": (x1 - x0) * (y1 - y0) * WORTH[grade],
            "grade_chance": chance if stated else None, **_worst(coil, k)}
           for k, (x0, x1, y0, y1, grade, chance) in enumerate(CUT[coil])]
    known = [{"plan_id": plan_id, "segmentation_id": f"{i}-s0", "piece_idx": piece,
              "area_frac": area, "severity": severities[0], "severity_lo": severities[1],
              "severity_hi": severities[2], **dict(zip(GRADES, p)),
              "class_probabilities": json.dumps(WRONG if head == 1 and i == "i1" else SURE)}
             for i, (its_coil, _, _, piece, area, severities, p) in DEFECTS.items()
             if its_coil == coil]
    total = sum(p["piece_value"] for p in cut)
    promise = planning.PROMISE if policy == planning.EXPECTED else None
    return {"plan_id": plan_id, "coil_id": coil, "run_id": run, "n_pieces": len(cut),
            "total_value": total, "n_cuts": len(cut) - 1, "net_value": total - (len(cut) - 1),
            "expected_value": total, "classifier_model_version": f"{HEAD}/{head}",
            "severity_model_version": f"{SEVERITY}/{severity}",
            "source_version": f"{FIXTURE} + {SIMULATED}", "created_ts": _after(hours),
            **config_of(CuttingConstraints(cut_cost=1.0), (100, 20), policy, promise)}, cut, known


def _decided(number, event, status, detail, after, hours, model="head", compared=(1, 2)):
    return {"decision_id": number, "event": event, "model_name": model, "promotion_status": status,
            "promotion_detail": detail, "champion_after": after, "event_ts": _after(hours),
            "model_a_version": compared[0], "model_b_version": compared[1]}


def _moved(kind, status, detail, after, hours, model="head", reason=None):
    return {"move_id": f"m{hours}", "model_name": model, "kind": kind, "status": status,
            "detail": detail, "champion_after": after, "source_version": FIXTURE,
            "moved_ts": _after(hours), "reason": reason}


@pytest.fixture
def store(tmp_path):
    """The runs ``second`` (the coils C1 and C2, by the second head), ``first`` (C1, by the head
    that it had replaced) and ``old`` (C1, the policy ``point``, no chance on record, another
    severity model, before any champion). The second head was the last to score: the OBT holds its
    classes."""
    out = SQLiteStore(tmp_path / "store")
    made = [_plan(run, coil, head, severity, hours, **more)
            for run, (coils, head, severity, hours, more) in RUNS.items() for coil in coils]
    for table, its_rows in {
            contract.COILS_TABLE: [
                {"coil_id": c, "length_m": length, "width_m": width, "grade": grade,
                 "customer": customer, "source_version": SIMULATED}
                for c, (length, width, grade, customer) in COILS.items()],
            contract.IMAGES_TABLE: [
                {"image_id": i, "coil_id": of[0], "split": "pool", "image_uri": f"neu/{i}.jpg",
                 "source_version": SIMULATED} for i, of in DEFECTS.items()],
            OBT_TABLE: [
                {"segmentation_id": f"{i}-s0", "coil_id": of[0], "line_id": "L", "image_id": i,
                 "event_ts": START + dt.timedelta(seconds=of[1]), "date_key": START.date(),
                 "defect_kind": "local", "defect_type": "scratches",
                 "classifier_model_version": f"{HEAD}/2", "is_labeled": True, "pos_x_m": of[1],
                 "pos_y_m": of[2], "source_version": FIXTURE} for i, of in DEFECTS.items()],
            contract.PLANS_TABLE: [plan for plan, _, _ in made],
            contract.PLAN_PIECES_TABLE: [p for _, cut, _ in made for p in cut],
            contract.PLAN_DEFECTS_TABLE: [d for _, _, known in made for d in known],
            contract.MANIFEST_TABLE: [
                {"model_name": name, "model_version": version, "image_id": i, "coil_id": "C1"}
                for name, version, i in (("head", 1, "i1"), ("head", 2, "i1"), ("head", 2, "i3"),
                                         ("severity", 1, "i2"), ("severity", 9, "i3"))],
            contract.DECISIONS_TABLE: [
                _decided("d1", "decision", "pending", "promote v2", None, 2),
                _decided("d1", "promotion", "failed", "registry error", 1, 2.5),
                _decided("d1", "promotion", "applied", "head: v1 -> v2", 2, 3),
                _decided("d2", "decision", "not_applicable", "keep_A", None, 4.8, compared=(2, 3)),
                _decided("d3", "decision", "pending", "promote v3", None, 4.9, compared=(1, 3)),
                _decided("d3", "promotion", "refused", "head is v2", 2, 5, compared=(1, 3)),
                _decided("d4", "promotion", "applied", "another: v1 -> v7", 7, 3.2, "another")],
            contract.DECISION_IMAGES_TABLE: [
                {"decision_id": number, "image_id": i, "coil_id": "C2"}
                for number, i in (("d1", "j1"), ("d3", "j2"), ("d4", "j2"))],
            contract.CHAMPION_MOVES_TABLE: [
                _moved("rollback", "applied", "head: v2 -> v1", 1, 6, reason="complaints"),
                _moved("rollback", "failed", "registry error", 2, 4),
                _moved("rollback", "applied", "another: v7 -> v1", 1, 3.3, "another"),
                _moved("first_champion", "applied", "head: unset -> v1", 1, 1)]}.items():
        out.create_table(table)
        out.append(table, its_rows)
    yield out
    out.close()


def _file(store, run="second", x=45.2, y=0.5, coil="C1", **more):
    return case_facts.case_file(store, case_facts.Complaint(run, coil, x, y, **more))


def _text(store, *args, **more):
    return case.render(_file(store, *args, **more))


def _ids(defects):
    return [d["known"]["segmentation_id"] for d in defects]


def _numbers(pieces):
    return [p["piece"]["piece_idx"] for p in pieces]


def test_the_store_of_these_tests_keeps_the_contract(store):
    assert contract.violations(store) == []


# -- the whole file --------------------------------------------------------------------------------

TEXT = """\
# Case file: coil C1, at 45.2 m along and 0.5 m across

SOURCES The rows quoted here come from `ci-fixture`, `ci-fixture + neu-det-v1+sim-coil-v1`, \
`neu-det-v1+sim-coil-v1`.

## D1, the team

To be written by the quality team.

## D2, the problem

PLACE

- In the customer's words: it cracks
- The coil: 100.5 m by 1.2 m, steel grade DP600, customer OEM_X. `coils` (coil_id=C1)
- The inspection recorded 5 defects on it, on `L`, from 2026-01-01T06:00:45+00:00 to \
2026-01-01T06:01:35+00:00.
- Piece 1 holds the place: 40.00 to 60.00 m along, 0.00 to 0.70 m across, 14.0 m², sold as C. \
`cutting_plan_pieces` (plan_id=second-C1, piece_idx=1)
- Piece 2 is 0.20 m from the place: 40.00 to 60.00 m along, 0.70 to 1.20 m across, 10.0 m², sold \
as A. `cutting_plan_pieces` (plan_id=second-C1, piece_idx=2)
- PIECES
- Recorded within 1 m of the place: 2 of the coil's defects (`cutting_plan_defects`, \
plan_id=second-C1; their places and images: `obt_segmentations`).

HEADER
| i1-s0 | 45.00, 0.50 | 0.20 | 1, C | scratches (0.98) | 0.51 (0.42 to 0.63) | 0.050 | i1 | yes \
| no | no |
| i2-s0 | 45.60, 0.40 | 0.41 | 1, C | scratches (0.98) | 0.33 (0.21 to 0.45) | 0.000 | i2 | no \
| no | yes |

Elsewhere on the pieces above (`cutting_plan_defects`, plan_id=second-C1; their places and images: \
`obt_segmentations`):

HEADER
| i3-s0 | 55.00, 0.20 | 9.80 | 1, C | scratches (0.98) | 0.22 (0.12 to 0.37) | 0.000 | i3 | yes \
| no | no |

TAUGHT

## D3, what else was sold

SOLD

Sold from this coil, besides the pieces above (`cutting_plan_pieces`, plan_id=second-C1):

| piece | along (m) | across (m) | area (m²) | sold as | recorded defects | chance that it holds \
that quality |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.00 to 40.00 | 0.00 to 1.20 | 48.0 | A | 0 | not asked |
| 4 | 90.00 to 100.50 | 0.00 to 1.20 | 12.6 | B | 1 | 0.980 |

Sold from all the coils of OEM_X in the run `second`, this one included:

| sold as | pieces | area (m²) | with a recorded defect | of these, expected to be worse |
| --- | --- | --- | --- | --- |
| A | 2 | 58.0 | 0 | not asked |
| B | 1 | 12.6 | 1 | 0.02 |
| C | 1 | 14.0 | 1 | 0.05 |

Sold from all the coils of the run `second`:

| sold as | pieces | area (m²) | with a recorded defect | of these, expected to be worse |
| --- | --- | --- | --- | --- |
| A | 2 | 58.0 | 0 | not asked |
| B | 2 | 32.6 | 2 | 0.03 |
| C | 2 | 44.0 | 2 | 0.08 |

What is expected comes from the chances of the plan, whose limits D4 gives.

## D4, why the inspection promised this quality

- The run `second` wrote the plan on 2026-01-01T09:30:00+00:00. `cutting_plans` (plan_id=second-C1)
- Its policy is `expected`: a piece is sold as the best quality that it has a chance of at least \
0.9 to hold, and is scrapped if there is none. A piece on which no defect was recorded is sold as \
A. The qualities by severity: A below 0.2, B below 0.4, C below 0.6, and scrap from there on.

| piece | in the plan | recorded defects | chance of A | of B or better | of C or better |
| --- | --- | --- | --- | --- | --- |
| 1 | C | 3 | 0.000 | 0.120 | 0.950 |
| 2 | A | 0 | not asked | not asked | not asked |

CHANCES

- The classifier: `models:/head/2`. The severity model: `models:/severity/1`.
- The last record of `@champion` from before the plan has it at version 2. `ab_decisions` \
(decision_id=d1, event=promotion, event_ts=2026-01-01T09:00:00+00:00)
- Move of `@champion` on 2026-01-01T07:00:00+00:00 (first_champion, applied): `head: unset -> v1`. \
`champion_moves` (move_id=m1)
- Move of `@champion` on 2026-01-01T09:00:00+00:00 (promotion, applied): `head: v1 -> v2`. \
`ab_decisions` (decision_id=d1, event=promotion, event_ts=2026-01-01T09:00:00+00:00)
- Move of `@champion` on 2026-01-01T12:00:00+00:00, after the plan (rollback, applied): \
`head: v2 -> v1`, for the reason `complaints`. `champion_moves` (move_id=m6)
- MOVES
- The store also holds other plans of this coil, `first-C1`, `old-C1`. PLANS
- The inspection gives this coil no campaign, and no drift check looked at it.
- DRIFT
- CAUSE

## D5 to D8

To be written by the quality team.

## How to check this file

COMPUTED
"""
HEADER = """\
| defect | place (m) | distance (m) | piece | likeliest class (its probability) | severity if of \
that class (nominal 90% interval) | chance of scrap | image | taught the classifier | judged its \
promotion | taught the severity model |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"""


def test_the_whole_text_of_a_file(store):
    found = _file(store, words="it cracks")
    expected = TEXT.replace("HEADER", HEADER)
    for name, said in found["notes"].items():
        assert expected.count(name.upper()) == (
            name not in ("missed", "scrapped", "faults")), name
        expected = expected.replace(name.upper(), said)
    assert case.render(found).split("\n") == expected.split("\n")


# -- where the facts come from -------------------------------------------------------------------

@pytest.mark.parametrize("value, kind, zone, held", [
    (None, "DOUBLE", None, None), (float("nan"), "INT", None, None),
    (pd.NaT, "TIMESTAMP", None, None), (1, "BOOLEAN", None, True), (2.0, "INT", None, 2),
    (3, "DOUBLE", None, 3.0), ("a", "STRING", None, "a"),
    ("2026-01-01T06:00:00+00:00", "TIMESTAMP", None, "2026-01-01T06:00:00+00:00"),   # SQLite
    (pd.Timestamp("2026-01-01 06:00:00"), "TIMESTAMP", "UTC", "2026-01-01T06:00:00+00:00"),
    (pd.Timestamp("2026-01-01 07:00:00"), "TIMESTAMP", "Europe/Paris",
     "2026-01-01T06:00:00+00:00")])
def test_a_value_is_written_alike_whatever_the_store_gives(value, kind, zone, held):
    plain = case_facts._plain(value, kind, zone)
    assert plain == held and type(plain) is type(held)


def test_every_value_is_the_one_that_its_table_holds_at_its_key(store):
    _check(store, "Q2", "Q1", "current", False)
    quoted = list(case_facts._every_row(_file(store)))
    for row in quoted:
        where = " AND ".join(f"{name} = :{name}" for name in row.key)
        [held] = store.query(f"SELECT {', '.join(row.values)} FROM {row.table} WHERE {where}",
                             dict(row.key)).to_dict("records")
        for name, value in row.values.items():
            assert (held[name] == value) if value is not None else held[name] is None, (row, name)
    # the columns are written out: one that goes missing would not be seen above
    assert {row.table: {*row.key, *row.values} for row in quoted} == {
        contract.COILS_TABLE: {"coil_id", "customer", "grade", "length_m", "width_m",
                               "source_version"},
        contract.PLANS_TABLE: {"plan_id", "run_id", "coil_id", "n_pieces", "policy", "cut_cost",
                               "config_json", "classifier_model_version", "severity_model_version",
                               "source_version", "created_ts"},
        contract.PLAN_PIECES_TABLE: {"plan_id", "piece_idx", "x0_m", "x1_m", "y0_m", "y1_m",
                                     "area_m2", "grade", "grade_chance"},
        contract.PLAN_DEFECTS_TABLE: {"plan_id", "segmentation_id", "piece_idx", "area_frac",
                                      "class_probabilities", "severity", "severity_lo",
                                      "severity_hi", *GRADES},
        OBT_TABLE: {"segmentation_id", "image_id", "line_id", "event_ts", "campaign_id", "pos_x_m",
                    "pos_y_m", "source_version"},
        contract.IMAGES_TABLE: {"image_id", "image_uri", "source_version"},
        contract.CHAMPION_MOVES_TABLE: {"move_id", "kind", "status", "detail", "reason",
                                        "champion_after", "moved_ts"},
        contract.DECISIONS_TABLE: {"decision_id", "event", "event_ts", "promotion_status",
                                   "promotion_detail", "champion_after"},
        contract.DRIFT_COILS_TABLE: {"run_id", "cohort", "role", "coil_id", "n_drawn"},
        contract.DRIFT_TABLE: {"run_id", "cohort", "reference_cohort", "embedding_model_uri",
                               "p_value", "alpha", "drift", "checked_ts"}}


def _empty(table, column):
    return f"UPDATE {table} SET {column} = NULL"


#: The values that a file cannot do without and that the store lets be NULL. They are written out:
#: read in the module, one that it forgets would be forgotten here too.
NEEDED = {
    contract.PLAN_PIECES_TABLE: ("x0_m", "x1_m", "y0_m", "y1_m", "area_m2", "grade"),
    contract.PLAN_DEFECTS_TABLE: ("piece_idx", "area_frac", "class_probabilities", "severity",
                                  "severity_lo", "severity_hi", *GRADES),
    OBT_TABLE: ("image_id", "pos_x_m", "pos_y_m"),
    contract.CHAMPION_MOVES_TABLE: ("kind", "status", "moved_ts"),
    contract.DRIFT_COILS_TABLE: ("n_drawn",),
    contract.DRIFT_TABLE: ("reference_cohort", "drift")}
WHOLE_PLAN = ("n_pieces", "policy", "config_json", "classifier_model_version",
              "severity_model_version", "created_ts")


def test_the_values_that_a_file_needs_are_the_ones_written_here():
    held = {table: tuple(c for c in needed if c not in not_null_columns(table))
            for table, (needed, _) in case_facts.QUOTED.items()}
    assert {table: needed for table, needed in held.items() if needed} == NEEDED


@pytest.mark.parametrize("table, column", [
    (table, column) for table, needed in NEEDED.items() for column in needed])
def test_a_row_without_a_value_that_the_file_needs_is_refused(store, table, column):
    """The contract says nothing of such a row, and the file would make "no alarm" of it."""
    _check(store, "Q2", "Q1", "current", True)
    store.db.execute(_empty(table, column))
    with pytest.raises(LookupError, match=rf"^`{table.split('.')[-1]}` \(.*\) does not give its "
                                          rf"{column}$"):
        _file(store)


@pytest.mark.parametrize("table, column", [
    (table, column) for table, (_, optional) in case_facts.QUOTED.items() for column in optional
    if table != contract.PLANS_TABLE])
def test_a_value_that_is_not_there_is_not_made_up(store, table, column):
    _check(store, "Q2", "Q1", "current", True)
    store.db.execute(_empty(table, column))
    text = _text(store)
    assert not any(word in text for word in ("None", "nan", "NaT", "null"))


@pytest.mark.parametrize("column", WHOLE_PLAN)
def test_a_plan_whose_row_is_not_whole_is_refused(store, column):
    """The plans of P3's job name no model: a file of one would say that no defect is recorded."""
    store.db.execute(_empty(contract.PLANS_TABLE, column))
    with pytest.raises(LookupError, match=rf"'second-C1' is not one of the decision step: its row "
                                          rf"does not give its {column}$"):
        _file(store)


def test_the_times_of_a_spark_session_are_read_in_its_zone(store):
    """Spark gives naive times, in the zone of its session."""
    class Spark:
        spark = SimpleNamespace(conf={"spark.sql.session.timeZone": "Europe/Paris"})

        def __getattr__(self, name):
            return getattr(store, name)

        def query(self, sql, params=None):
            found = store.query(sql, params)
            for column in found.columns.intersection(["created_ts", "event_ts", "moved_ts"]):
                found[column] = pd.to_datetime(found[column], format="ISO8601").dt.tz_convert(
                    "Europe/Paris").dt.tz_localize(None)
            return found

    assert _text(Spark()) == _text(store)


def test_the_rows_are_read_in_order_whatever_order_they_are_held_in(store):
    pieces = contract.PLAN_PIECES_TABLE
    store.db.execute(f"CREATE TEMP TABLE held AS SELECT * FROM {pieces}")
    store.db.execute(f"DELETE FROM {pieces}")
    store.db.execute(f"INSERT INTO {pieces} SELECT * FROM held ORDER BY piece_idx DESC")
    assert _numbers(_file(store)["D3"]["other_pieces_of_the_coil"]) == [0, 4]


def test_a_file_follows_the_run_that_planned_and_not_the_last_head(store):
    of = {run: _file(store, run)["D2"]["defects_at_the_place"][0] for run in ("second", "first")}
    assert json.loads(of["second"]["known"]["class_probabilities"]) == SURE
    assert json.loads(of["first"]["known"]["class_probabilities"]) == WRONG
    assert _file(store, "first")["D4"]["plan"]["classifier_model_version"] == f"{HEAD}/1"
    assert "| crazing (0.70) |" in _text(store, "first")


def test_what_taught_a_model_is_read_in_the_manifest_of_its_version(store):
    def taught(run):
        found = _file(store, run)["D2"]
        every = found["defects_at_the_place"] + found["other_defects_of_the_pieces"]
        return {d["place"]["image_id"]: (d["taught"]["classifier"], d["taught"]["severity_model"])
                for d in every}

    # every image is marked as labeled in the OBT: that is not what is asked
    assert taught("second") == {"i1": (True, False), "i2": (False, True), "i3": (True, False)}
    assert taught("first") == {"i1": (True, False), "i2": (False, True), "i3": (False, False)}
    assert taught("old") == {"i1": (True, False), "i2": (False, False), "i3": (True, True)}
    # stores that break the contract: what taught the model is not known, and the file says so
    store.db.execute(f"DELETE FROM {contract.MANIFEST_TABLE} WHERE model_version = 9")
    assert taught("old") == {"i1": (True, None), "i2": (False, None), "i3": (True, None)}
    assert "| yes | no | no manifest |" in _text(store, "old")
    store.db.execute(f"DROP TABLE {contract.MANIFEST_TABLE}")
    assert set(taught("second").values()) == {(None, None)}


def test_the_images_that_judged_its_promotion_are_those_of_the_decisions_on_its_version(store):
    def judged():
        found = _file(store, coil="C2", x=10.0, tolerance_m=30.0)["D2"]["defects_at_the_place"]
        return {d["place"]["image_id"]: d["judged_the_promotion"] for d in found}

    # j2 judged the promotion of version 3, and that of version 2 of another model
    assert judged() == {"j1": True, "j2": False}
    assert "| j1 | no | yes | no |" in _text(store, coil="C2", x=10.0)
    store.append(contract.DECISION_IMAGES_TABLE, [
        {"decision_id": "d2", "image_id": "j2", "coil_id": "C2"}])     # as the champion of the time
    assert judged() == {"j1": True, "j2": False}
    store.append(contract.DECISION_IMAGES_TABLE, [
        {"decision_id": "d1", "image_id": "j2", "coil_id": "C2"}])
    assert judged() == {"j1": True, "j2": True}
    store.db.execute(f"DROP TABLE {contract.DECISION_IMAGES_TABLE}")
    assert judged() == {"j1": False, "j2": False}


def test_the_image_of_a_defect_is_read_by_its_name(store):
    store.db.execute(f"UPDATE {contract.IMAGES_TABLE} SET coil_id = NULL WHERE image_id = 'i1'")
    assert _file(store)["D2"]["defects_at_the_place"][0]["image"]["image_uri"] == "neu/i1.jpg"


# -- the place: its pieces and its defects --------------------------------------------------------

def test_the_defects_are_those_of_the_place_then_those_of_its_pieces(store):
    found = _file(store)["D2"]
    assert _ids(found["defects_at_the_place"]) == ["i1-s0", "i2-s0"]
    assert [d["distance_m"] for d in found["defects_at_the_place"]] == pytest.approx(
        [0.2, (0.4 ** 2 + 0.1 ** 2) ** 0.5])
    assert _ids(found["other_defects_of_the_pieces"]) == ["i3-s0"]
    # both sides of the tolerance; and i4, on another piece, once the tolerance reaches it
    assert _ids(_file(store, tolerance_m=0.3)["D2"]["defects_at_the_place"]) == ["i1-s0"]
    wide = _file(store, tolerance_m=30.0)["D2"]
    assert _ids(wide["defects_at_the_place"]) == ["i1-s0", "i2-s0", "i3-s0", "i4-s0"]
    assert [d["piece"]["piece_idx"] for d in wide["defects_at_the_place"]] == [1, 1, 1, 3]
    assert wide["other_defects_of_the_pieces"] == []
    # a defect at the very place, and those of every piece that is reached
    at = _file(store, x=45.0, y=0.5, tolerance_m=0.0)["D2"]
    assert _ids(at["defects_at_the_place"]) == ["i1-s0"]
    assert _ids(at["other_defects_of_the_pieces"]) == ["i2-s0", "i3-s0"]
    between = _file(store, x=89.9, y=0.2, tolerance_m=0.5)["D2"]
    assert _numbers(between["pieces"]) == [3, 4]
    assert _ids(between["other_defects_of_the_pieces"]) == ["i5-s0", "i4-s0"]
    assert "- Recorded within 0.3 m of the place: 1 of the coil" in _text(store, tolerance_m=0.3)


def test_the_inspection_is_that_of_all_the_defects_of_the_coil(store):
    seen = _file(store, x=95.0, y=0.3)["D2"]["inspection"]       # by distance, the last one first
    assert (seen["first_ts"], seen["last_ts"]) == ("2026-01-01T06:00:45+00:00",
                                                   "2026-01-01T06:01:35+00:00")
    store.update(OBT_TABLE, [{"segmentation_id": "i5-s0", "line_id": "M"}],
                 keys=("segmentation_id",))
    assert "recorded 5 defects on it, on `L`, `M`, from" in _text(store)


def test_the_groups_of_defects_are_counted_apart(store):
    """They have a density and no place, and the decision step does not plan with them."""
    assert "groups of defects" not in _text(store)
    store.append(OBT_TABLE, [{
        "segmentation_id": "g1", "coil_id": "C1", "line_id": "L", "image_id": "i1",
        "event_ts": START, "date_key": START.date(), "defect_kind": "group", "is_labeled": False,
        "source_version": FIXTURE}])
    assert "- The inspection recorded 5 defects on it, on `L`, from 2026-01-01T06:00:45+00:00 to " \
           "2026-01-01T06:01:35+00:00. It recorded groups of defects too, which have no place " \
           "and which the plan does not use: 1.\n" in _text(store)


def test_a_place_without_a_recorded_defect_names_the_nearest_one(store):
    found = _file(store, x=50.0, y=0.4)
    assert found["D2"]["defects_at_the_place"] == []
    assert _ids(found["D2"]["other_defects_of_the_pieces"]) == ["i2-s0", "i1-s0", "i3-s0"]
    text = case.render(found)
    assert "- No defect is recorded within 1 m of the place. The store cannot tell" in text
    assert "defect of the coil is 4.40 m away, on piece 1 (C). `cutting_plan_defects` (" \
           "plan_id=second-C1, segmentation_id=i2-s0)" in text
    assert "Elsewhere on the pieces above (`cutting_plan_defects`" in text
    # the nearest is named although it lies on a piece that the tolerance does not reach
    far = _file(store, x=59.0, y=1.0, tolerance_m=0.1)["D2"]
    assert _numbers(far["pieces"]) == [2] and far["nearest_defect"]["place"]["image_id"] == "i3"
    empty = _text(store, x=10.0)
    assert "is 35.00 m away, on piece 1 (C)" in empty and "Elsewhere" not in empty
    assert "nearest recorded" not in _text(store)


def test_a_coil_with_one_defect_is_not_said_to_have_several(store):
    for table in (OBT_TABLE, contract.PLAN_DEFECTS_TABLE):
        store.db.execute(f"DELETE FROM {table} WHERE segmentation_id = 'j2-s0'")
    assert "- The inspection recorded 1 defect on it, on `L`" in _text(store, coil="C2", x=10.0)


def a_coil_without_a_defect(store):
    """The coil C3, planned by the run ``second`` in one piece."""
    store.append(contract.COILS_TABLE, [
        {"coil_id": "C3", "length_m": 10.0, "width_m": 1.0, "source_version": SIMULATED}])
    plan, _, _ = _plan("second", "C2", 2, 1, 3.5)
    whole = {"plan_id": "second-C3", "coil_id": "C3", "piece_idx": 0, "x0_m": 0.0, "x1_m": 10.0,
             "y0_m": 0.0, "y1_m": 1.0, "area_m2": 10.0, "grade": "A", "piece_value": 10.0,
             "grade_chance": 1.0}
    store.append(contract.PLANS_TABLE, [
        {**plan, "plan_id": "second-C3", "coil_id": "C3", "n_pieces": 1, "n_cuts": 0,
         **{value: 10.0 for value in ("total_value", "net_value", "expected_value")}}])
    store.append(contract.PLAN_PIECES_TABLE, [whole])
    assert contract.violations(store) == []


def test_a_coil_without_a_recorded_defect_is_said_to_have_none(store):
    a_coil_without_a_defect(store)
    found = _file(store, coil="C3", x=5.0)
    assert found["D2"]["nearest_defect"] is None and found["D2"]["inspection"]["first_ts"] is None
    assert found["D3"]["plans_at_fault"] == []
    text = case.render(found)
    assert "- The inspection recorded 0 defects on it.\n" in text
    assert "- No defect is recorded within 1 m of the place." in text
    assert "| defect | place" not in text and "nearest recorded" not in text


@pytest.mark.parametrize("x, y, tolerance, reached, holding", [
    (45.2, 0.2, 0.1, [1], 1), (45.2, 1.0, 0.1, [2], 1), (45.2, 0.7, 0.0, [1, 2], 2),
    (45.2, 0.6, 0.2, [1, 2], 1), (45.2, 0.8, 0.2, [2, 1], 1),
    (39.9, 0.2, 0.05, [0], 1), (39.9, 0.2, 0.2, [0, 1], 1), (40.0, 0.2, 0.0, [0, 1], 2),
    (40.0, 0.7, 0.0, [0, 1, 2], 3), (40.1, 0.2, 0.2, [1, 0], 1), (0.0, 0.0, 0.0, [0], 1),
    # a cut as the file prints it, to the centimetre, and a place beside it
    (39.995, 0.2, 0.0, [0, 1], 2), (45.2, 0.705, 0.0, [2, 1], 2), (39.98, 0.2, 0.0, [0], 1),
    (100.5, 1.2, 0.0, [4], 1), (75.0, 0.5, 15.0, [3, 1, 4], 1),
    # beside the coil and past its end, by less than the tolerance
    (45.2, 1.3, 0.2, [2], 0), (100.6, 0.5, 0.2, [4], 0), (-0.1, 0.5, 0.2, [0], 0)])
def test_the_pieces_are_those_that_the_tolerance_reaches(store, x, y, tolerance, reached, holding):
    found = _file(store, x=x, y=y, tolerance_m=tolerance)
    assert _numbers(found["D2"]["pieces"]) == reached
    text = case.render(found)
    assert (case_facts.NOTES["pieces"] in text) == (len(reached) > 1)
    assert text.count(" holds the place:") == holding


def test_the_distance_to_a_piece_counts_both_of_its_sides():
    piece = case_facts.Row("pieces", {}, {"x0_m": 10.0, "x1_m": 20.0, "y0_m": 1.0, "y1_m": 2.0})
    places = {(15.0, 1.5): 0.0, (10.0, 2.0): 0.0, (7.0, 1.5): 3.0, (24.0, 1.5): 4.0,
              (15.0, 0.5): 0.5, (15.0, 2.25): 0.25, (7.0, 6.0): 5.0, (23.0, -3.0): 5.0}
    assert {at: case_facts.how_far(piece, *at) for at in places} == pytest.approx(places)


def test_a_scrapped_piece_is_not_said_to_be_sold(store):
    text = _text(store, x=70.0, y=0.8)
    assert "- Piece 3 holds the place: 60.00 to 90.00 m along, 0.00 to 1.20 m across, 36.0 m², " \
           "scrapped. `cutting_plan_pieces` (plan_id=second-C1, piece_idx=3)" in text
    assert case_facts.NOTES["scrapped"] in text and "sold as scrap" not in text
    assert "| 3 | scrap | 1 | 0.000 | 0.100 | 0.700 |" in text
    beside = _file(store, x=59.9, y=0.2, tolerance_m=0.3)       # the scrap is the farther piece
    assert _numbers(beside["D2"]["pieces"]) == [1, 3]
    assert case_facts.NOTES["scrapped"] in case.render(beside)


@pytest.mark.parametrize("value, digits, limits, printed", [
    (0.89966, 3, (0.9,), "0.8997"), (0.90034, 3, (0.9,), "0.9003"), (0.9, 3, (0.9,), "0.900"),
    (0.95, 3, (0.9,), "0.950"), (0.89966, 3, (), "0.900"), (0.89966, 3, (None,), "0.900"),
    (0.19996, 2, (0.2, 0.4), "0.19996"), (0.40004, 2, (0.2, 0.4), "0.40004"),
    (0.7 - 0.5, 2, (0.2,), "0.20"),                     # 0.19999999999999996: no figure of it
    (float("inf"), 2, (0.2,), "inf"), (None, 2, (0.2,), "not stated")])
def test_a_figure_is_not_rounded_across_the_limit_beside_it(value, digits, limits, printed):
    assert case.figure(value, digits, *limits) == printed


def test_the_figures_of_a_file_stay_on_their_side_of_its_limits(store):
    def known(number, **values):
        store.update(contract.PLAN_DEFECTS_TABLE, [
            {"plan_id": "second-C1", "segmentation_id": number, **values}],
            keys=("plan_id", "segmentation_id"))

    def piece(number, **values):
        store.update(contract.PLAN_PIECES_TABLE, [
            {"plan_id": "second-C1", "piece_idx": number, **values}],
            keys=("plan_id", "piece_idx"))

    known("i1-s0", severity=0.59996, severity_lo=0.39996, severity_hi=0.60004)
    piece(1, max_severity=0.59996, sev_lo=0.39996, sev_hi=0.60004)
    known("i4-s0", p_grade_a=0.0, p_grade_b=0.89966, p_grade_c=0.1, p_scrap=0.00034)
    assert "| 0.59996 (0.39996 to 0.60004) |" in _text(store)
    assert "| 3 | scrap | 1 | 0.000 | 0.8997 | 1.000 |" in _text(store, x=70.0)
    # i3 is 9.80459 m from the place
    for tolerance, where, printed in ((9.804, "other_defects_of_the_pieces", "9.805"),
                                      (9.805, "defects_at_the_place", "9.80")):
        found = _file(store, tolerance_m=tolerance)
        assert "i3-s0" in _ids(found["D2"][where])
        assert f"| i3-s0 | 55.00, 0.20 | {printed} |" in case.render(found)
    # beside the place, the nearest defect is at 1.0044 m, and the other piece at 0.996 m
    text = _text(store, x=60.996, y=0.2)
    assert "- Piece 1 is 0.996 m from the place: " in text
    text = _text(store, x=95.0, y=1.3044)
    assert "nearest recorded defect of the coil is 1.004 m away, on piece 4 (B)" in text
    piece(4, grade_chance=0.90004)
    assert "| B | 1 | 0.90004 |" in _text(store)


def test_what_the_store_does_not_hold_is_refused(store):
    with pytest.raises(LookupError, match="no coil 'C9'"):
        _file(store, coil="C9")
    with pytest.raises(LookupError, match="0 plans of the coil 'C2' from the run 'first', not "
                                          "one; the runs that planned it: second$"):
        _file(store, "first", coil="C2")
    store.append(contract.COILS_TABLE, [{"coil_id": "C3", "source_version": SIMULATED}])
    with pytest.raises(LookupError, match="planned it: none. It holds no recorded defect of this "
                                          "coil, and the decision step plans no such coil$"):
        _file(store, coil="C3")
    store.append(contract.PLANS_TABLE, [
        {"plan_id": "p3-C3", "coil_id": "C3", "run_id": "p3", "source_version": SIMULATED}])
    with pytest.raises(LookupError, match="that planned it: p3$"):        # no defect, but a plan
        _file(store, coil="C3")
    store.db.execute(f"UPDATE {contract.PLANS_TABLE} SET coil_id = 'C1', run_id = NULL"
                     f" WHERE plan_id = 'second-C2'")
    with pytest.raises(LookupError, match="0 plans of the coil 'C2' .* planned it: none$"):
        _file(store, coil="C2")
    with pytest.raises(LookupError, match="that planned it: first, old, second, one without a "
                                          "name$"):
        _file(store, "third")
    for x, y in ((102.0, 0.5), (-1.1, 0.5), (50.0, 2.3), (50.0, -1.1), (float("nan"), 0.5)):
        with pytest.raises(ValueError, match="is not on the coil 'C1', which is 100.5 m long and "
                                             "1.2 m wide"):
            _file(store, x=x, y=y)
    for tolerance in (-0.1, float("nan"), float("inf")):       # none of them finds "no defect"
        with pytest.raises(ValueError, match="the tolerance is a distance in metres"):
            _file(store, tolerance_m=tolerance)


def test_a_plan_of_p3_s_job_is_refused_and_does_not_get_in_the_way(store):
    store.db.execute(f"DELETE FROM {contract.PLAN_DEFECTS_TABLE} WHERE plan_id = 'old-C1'")
    store.db.execute(f"UPDATE {contract.PLANS_TABLE} SET classifier_model_version = NULL,"
                     f" severity_model_version = NULL WHERE plan_id = 'old-C1'")
    assert contract.violations(store) == []
    with pytest.raises(LookupError, match="'old-C1' is not one of the decision step: its row does "
                                          "not give its classifier_model_version, "
                                          "severity_model_version$"):
        _file(store, "old")
    assert _file(store)["D4"]["other_plans_of_the_coil"] == ["first-C1", "old-C1"]


@pytest.mark.parametrize("lost, message", [
    (f"DELETE FROM {contract.PLAN_DEFECTS_TABLE} WHERE segmentation_id = 'i4-s0'",
     "5 of its 5 pieces and 4 defects, and its coil has 5"),
    (f"DELETE FROM {OBT_TABLE} WHERE segmentation_id = 'i4-s0'",
     "5 defects, and its coil has 4: its run did not finish, the store lost rows or holds one "
     "twice, or the coil was inspected again since$"),
    (f"INSERT INTO {contract.PLAN_DEFECTS_TABLE} SELECT * FROM {contract.PLAN_DEFECTS_TABLE}"
     f" WHERE plan_id = 'second-C1' AND piece_idx = 4",
     "5 of its 5 pieces and 6 defects, and its coil has 5"),
    # one lost and another held twice: as many rows as the coil has defects
    (f"UPDATE {contract.PLAN_DEFECTS_TABLE} SET segmentation_id = 'i1-s0'"
     f" WHERE plan_id = 'second-C1' AND segmentation_id = 'i4-s0'",
     "5 of its 5 pieces and 5 defects, and its coil has 5: its run did not finish"),
    (f"DROP TABLE {contract.PLAN_DEFECTS_TABLE}", "5 of its 5 pieces and 0 defects"),
    (f"DELETE FROM {contract.PLAN_PIECES_TABLE} WHERE piece_idx = 4", "4 of its 5 pieces"),
    (f"DROP TABLE {contract.PLAN_PIECES_TABLE}", "0 of its 5 pieces"),
    (f"ALTER TABLE {contract.PLANS_TABLE} DROP COLUMN run_id",
     "has no column run_id: this store is from before the decision step")])
def test_a_plan_that_has_lost_rows_or_holds_one_twice_is_refused(store, lost, message):
    """Its file would say that nothing is recorded where a defect is, or count one twice."""
    store.db.execute(lost)
    with pytest.raises(LookupError, match=message):
        _file(store)


# -- what else was sold ---------------------------------------------------------------------------

def test_the_other_pieces_of_the_coil_are_listed_without_the_scrap(store):
    others = _file(store)["D3"]["other_pieces_of_the_coil"]
    assert _numbers(others) == [0, 4]              # 1 and 2 are the complaint's, 3 is scrap
    assert [p["recorded_defects"] for p in others] == [0, 1]
    assert _numbers(_file(store, x=10.0)["D3"]["other_pieces_of_the_coil"]) == [1, 2, 4]
    text = _text(store, x=30.0, coil="C2")
    assert "\nNo other piece of this coil was sold.\n" in text
    assert "Sold from this coil" not in text


def test_a_chance_that_is_not_on_record_is_not_made_up(store):
    found = _file(store, "old", x=10.0)
    worse = {s["quality"]: s["expected_worse"] for s in found["D3"]["sold_in_the_run"]}
    assert worse == {"A": None, "B": None, "C": None}
    text = case.render(found)
    assert "| C | 1 | 14.0 | 1 | not stated |" in text and "| C | 3 | not stated |" in text
    assert "| A | 2 | 58.0 | 0 | not asked |" in text
    # one chance missing among others: their sum would be too small
    store.update(contract.PLAN_PIECES_TABLE,
                 [{"plan_id": "second-C2", "piece_idx": 0, "grade_chance": None}],
                 keys=("plan_id", "piece_idx"))
    worse = {s["quality"]: s["expected_worse"] for s in _file(store)["D3"]["sold_in_the_run"]}
    assert worse == {"A": None, "B": pytest.approx(0.03), "C": None}
    # but that of a piece without a recorded defect counts for nothing, on record or not
    store.update(contract.PLAN_PIECES_TABLE,
                 [{"plan_id": "second-C1", "piece_idx": 0, "grade": "B", "grade_chance": None}],
                 keys=("plan_id", "piece_idx"))
    [b] = [s for s in _file(store)["D3"]["sold_in_the_run"] if s["quality"] == "B"]
    assert (b["pieces"], b["expected_worse"]) == (3, pytest.approx(0.03))


def test_what_the_customer_was_sold_is_that_of_all_their_coils_in_the_run(store):
    def sold(**more):
        found = _file(store, **more)["D3"]
        return [found[of] and {s["quality"]: s["pieces"] for s in found[of]}
                for of in ("sold_to_the_customer", "sold_in_the_run")]

    everything = {"A": 2, "B": 2, "C": 2}
    assert sold() == [{"A": 2, "B": 1, "C": 1}, everything]
    assert sold(coil="C2", x=10.0) == [{"B": 1, "C": 1}, everything]
    store.db.execute(f"UPDATE {contract.COILS_TABLE} SET customer = 'OEM_X'")
    assert sold() == [everything, everything]
    assert sold(run="first") == [{"A": 2, "B": 1, "C": 1}] * 2      # the coils of that run only
    store.db.execute(_empty(contract.COILS_TABLE, "customer"))
    assert sold() == [None, everything]
    assert _text(store).count("Sold from all the coils of ") == 1


def test_a_run_is_not_mixed_with_one_whose_name_it_begins(store):
    for table, its_rows in zip((contract.PLANS_TABLE, contract.PLAN_PIECES_TABLE,
                                contract.PLAN_DEFECTS_TABLE), _plan("second-b", "C2", 2, 1, 7)):
        store.append(table, [its_rows] if isinstance(its_rows, dict) else its_rows)
    assert [s["pieces"] for s in _file(store)["D3"]["sold_in_the_run"]] == [2, 2, 2]


PIECES, KNOWN = contract.PLAN_PIECES_TABLE, contract.PLAN_DEFECTS_TABLE
_OF_C2 = "WHERE plan_id = 'second-C2'"
#: What the contract says of a plan.
COUNTED = "plan(s) do not have the pieces they count, or are not worth their sum"
SHARES = "plan(s) state shares of the grades that are not their pieces'"
COVERED = "plan(s) have pieces that do not cover their coil"
RECTANGLE = "piece(s) are not a rectangle of their plan's coil, or not of the area they state"
ONE_PLAN = "plan(s) share their coil and their run with another"
MISSING = "defect(s) of a coil are missing from its plan"
IN_ITS_PIECE = "defect(s) do not lie in the piece that their row names"
WORST = "piece(s) do not state the worst severities of their defects"
UNSTATED = "plan(s) of the decision step lack a value that it always writes"
A_VALUE = "defect(s) of a plan lack a value that the decision step always writes"


def _done(store, change):
    for statement in change.split(";"):
        store.db.execute(statement.format(plans=contract.PLANS_TABLE, pieces=PIECES, known=KNOWN,
                                          obt=OBT_TABLE, images=contract.IMAGES_TABLE,
                                          of_c2=_OF_C2))


def _said_of(plan, *found):
    """What a file says of the plan of a coil of another customer."""
    return {"plan_id": plan, "coil_id": plan.split("-")[-1], "of_the_customer": False,
            "found": [f"{n} {what}" for n, what in found]}


@pytest.mark.parametrize("change, found, pieces, with_defects", [
    # the plan of C2 has two pieces, a C and a B, with a defect on each
    ("DELETE FROM {pieces} {of_c2} AND piece_idx = 1",
     [(1, COUNTED), (1, COVERED), (1, IN_ITS_PIECE)], (2, 1, 2), (0, 1, 2)),
    ("DELETE FROM {pieces} {of_c2}", [(1, COUNTED), (2, IN_ITS_PIECE)], (2, 1, 1), (0, 1, 1)),
    ("DELETE FROM {known} {of_c2} AND piece_idx = 0", [(1, MISSING)], (2, 2, 2), (0, 2, 1)),
    ("DELETE FROM {known} {of_c2}", [(2, MISSING)], (2, 2, 2), (0, 1, 1)),
    ("UPDATE {known} SET piece_idx = NULL {of_c2} AND piece_idx = 0", [(1, IN_ITS_PIECE)],
     (2, 2, 2), (0, 2, 1)),
    ("UPDATE {pieces} SET area_m2 = NULL {of_c2} AND piece_idx = 1",
     [(1, COVERED), (1, RECTANGLE)], (2, 2, 2), (0, 2, 2)),
    # the decision step states the share of each quality
    ("UPDATE {plans} SET grade_B_frac = 0.4 {of_c2};"
     " UPDATE {pieces} SET grade = NULL {of_c2} AND piece_idx = 1", [(1, SHARES)],
     (2, 1, 2), (0, 1, 2)),
    ("UPDATE {plans} SET n_pieces = NULL {of_c2}", [(1, UNSTATED)], (2, 2, 2), (0, 2, 2)),
    ("UPDATE {known} SET area_frac = NULL {of_c2} AND piece_idx = 0", [(1, A_VALUE)], (2, 2, 2),
     (0, 2, 2)),
    # a table without keys may hold a row twice
    ("INSERT INTO {pieces} SELECT * FROM {pieces} {of_c2} AND piece_idx = 1",
     [(1, COUNTED), (1, COVERED)], (2, 3, 2), (0, 3, 2)),
    ("INSERT INTO {plans} SELECT * FROM {plans} {of_c2}", [(2, ONE_PLAN)], (2, 3, 3), (0, 3, 3)),
    # a run made again with other areas: stopped before its pieces, it leaves those of the first
    # call; stopped before its defects, those of the first call on the pieces of the second,
    # whether a cut has moved past one of them or not
    ("UPDATE {plans} SET total_value = total_value + 1, net_value = net_value + 1 {of_c2}",
     [(1, COUNTED)], (2, 2, 2), (0, 2, 2)),
    ("UPDATE {pieces} SET x1_m = 36, area_m2 = 36, piece_value = 14.4 {of_c2} AND piece_idx = 0;"
     " UPDATE {pieces} SET x0_m = 36, area_m2 = 14, piece_value = 9.8 {of_c2} AND piece_idx = 1;"
     " UPDATE {plans} SET total_value = 24.2, net_value = 23.2 {of_c2}", [(1, IN_ITS_PIECE)],
     (2, 2, 2), (0, 2, 2)),
    ("UPDATE {pieces} SET max_severity = 0.56, sev_lo = 0.44, sev_hi = 0.6 {of_c2}"
     " AND piece_idx = 0", [(1, WORST)], (2, 2, 2), (0, 2, 2)),
    # its coil inspected again since: a defect of which its plan knew nothing
    ("INSERT INTO {obt} (segmentation_id, coil_id, line_id, image_id, event_ts, date_key,"
     " defect_kind, defect_type, source_version, pos_x_m, pos_y_m) SELECT 'j3-s0', coil_id,"
     " line_id, image_id, event_ts, date_key, defect_kind, defect_type, source_version, 20.0, 0.5"
     " FROM {obt} WHERE segmentation_id = 'j2-s0'", [(1, MISSING)], (2, 2, 2), (0, 2, 2)),
    # the totals are right all the same, and nothing is said: the store has lost a defect's place
    ("DELETE FROM {obt} WHERE segmentation_id = 'j2-s0'", [], (2, 2, 2), (0, 2, 2)),
    # nor of the plan of a coil of the test, whose rows agree as those of another
    ("UPDATE {images} SET split = 'test' WHERE coil_id = 'C2'", [], (2, 2, 2), (0, 2, 2)),
    # the plans of the other runs are not looked at
    ("DELETE FROM {pieces} WHERE plan_id IN ('first-C1', 'old-C1')", [], (2, 2, 2), (0, 2, 2))])
def test_a_plan_of_another_coil_whose_rows_do_not_agree_is_counted_and_named(
        store, change, found, pieces, with_defects):
    """The totals follow the rows that the store holds: without a word they would seem to be those
    of the run."""
    _done(store, change)
    others = _file(store)["D3"]
    assert others["plans_at_fault"] == ([_said_of("second-C2", *found)] if found else [])
    sold = others["sold_in_the_run"]
    assert tuple(s["pieces"] for s in sold) == pieces
    assert tuple(s["with_a_recorded_defect"] for s in sold) == with_defects


@pytest.mark.parametrize("change, found", [
    ("INSERT INTO {pieces} SELECT * FROM {pieces} WHERE plan_id = 'second-C1' AND piece_idx = 0",
     [(1, COUNTED), (1, COVERED)]),
    ("UPDATE {plans} SET total_value = total_value + 1, net_value = net_value + 1"
     " WHERE plan_id = 'second-C1'", [(1, COUNTED)]),
    ("UPDATE {known} SET piece_idx = 2 WHERE plan_id = 'second-C1' AND segmentation_id = 'i1-s0'",
     [(1, IN_ITS_PIECE), (2, WORST)]),
    # of a piece that is scrapped too: the file gives the chances that made it scrap
    ("UPDATE {pieces} SET sev_hi = 0.72 WHERE plan_id = 'second-C1' AND piece_idx = 3",
     [(1, WORST)])])
def test_the_complaint_s_own_plan_is_refused_if_its_rows_do_not_agree(store, change, found):
    """Its file would tell of a piece what is true of another. A file on another coil names it."""
    _done(store, change)
    said = _said_of("second-C1", *found)
    with pytest.raises(LookupError) as refusal:
        _file(store)
    assert str(refusal.value) == ("the rows of the plan 'second-C1' do not agree: "
                                  + "; ".join(said["found"]))
    assert _file(store, coil="C2", x=10.0)["D3"]["plans_at_fault"] == [said]
    assert _file(store, "first")["D3"]["plans_at_fault"] == []


def test_the_plans_at_fault_are_told_before_the_totals(store):
    head = "| plan | a coil of this customer | found |\n| --- | --- | --- |\n"
    text = _text(store)
    assert head not in text and case_facts.NOTES["faults"] not in text
    # a run stopped after the plans of its last coils: they have a row, and no piece. The store has
    # lost the row of the coil C3
    store.append(contract.COILS_TABLE, [{"coil_id": "C4", "customer": "OEM_X"}])
    for coil in ("C4", "C3"):
        plan, _, _ = _plan("second", "C2", 2, 1, 3.5)
        store.append(contract.PLANS_TABLE, [{**plan, "plan_id": f"second-{coil}", "coil_id": coil}])
    _done(store, "DELETE FROM {pieces} {of_c2} AND piece_idx = 1")
    text = _text(store)
    assert "\nThe contract of the tables finds a fault in these plans of the run `second`. " \
           f"{case_facts.NOTES['faults']}\n\n{head}" \
           f"| second-C2 | no | 1 {COUNTED}; 1 {COVERED}; 1 {IN_ITS_PIECE} |\n" \
           f"| second-C3 | not stated | 1 {COUNTED} |\n" \
           f"| second-C4 | yes | 1 {COUNTED} |\n\n" \
           "Sold from all the coils of OEM_X in the run `second`, this one included:\n" in text
    told = case.as_json(_file(store))
    assert [(p["coil_id"], p["of_the_customer"], len(p["found"]))
            for p in json.loads(told)["D3"]["plans_at_fault"]] == [
        ("C2", False, 3), ("C3", None, 1), ("C4", True, 1)]
    assert "OEM_Y" not in text + told               # the file goes to one customer
    # and in the file of a coil whose customer is not known, before those of the run
    store.db.execute(f"UPDATE {contract.COILS_TABLE} SET customer = NULL WHERE coil_id = 'C1'")
    text = _text(store)
    assert text.index(head) < text.index("Sold from all the coils of the run `second`:")
    assert text.count("| not stated | 1 ") == 3 and "OEM_" not in text


def test_an_area_that_a_piece_does_not_state_is_not_left_out_of_a_sum(store):
    """The area of the others would seem to be that of all."""
    _done(store, "UPDATE {pieces} SET area_m2 = NULL {of_c2} AND piece_idx = 1")
    found = _file(store)
    assert "| B | 2 | not stated | 2 | 0.03 |" in case.render(found)
    areas = {s["quality"]: s["area_m2"]
             for s in json.loads(case.as_json(found))["D3"]["sold_in_the_run"]}
    assert areas == {"A": 58.0, "B": None, "C": 44.0}
    # nor is that of the only one of its quality
    _done(store, "UPDATE {pieces} SET grade = 'D' {of_c2} AND piece_idx = 1")
    assert "| D | 1 | not stated | 1 | 0.01 |" in _text(store)


# -- the promise ----------------------------------------------------------------------------------

def test_the_chances_of_a_piece_are_those_of_all_its_defects(store):
    piece = _file(store)["D2"]["pieces"][0]
    assert piece["recorded_defects"] == 3
    assert piece["chances"] == {"A": 0.0, "B": pytest.approx(0.25 * 0.6 * 0.8),
                                "C": pytest.approx(piece["piece"]["grade_chance"])}


def test_no_model_vouches_for_a_piece_without_a_recorded_defect(store):
    """The plan writes a chance of 1 for it: a product of nothing."""
    found = _file(store, x=10.0)
    [piece] = found["D2"]["pieces"]
    assert piece["piece"]["grade_chance"] == 1.0 and piece["recorded_defects"] == 0
    assert piece["chances"] is None
    text = case.render(found)
    assert "| 0 | A | 0 | not asked | not asked | not asked |" in text and "1.000" not in text


def test_the_rule_is_that_of_the_plan(store):
    def rule(policy, promise, **settings):
        store.update(contract.PLANS_TABLE, [{"plan_id": "second-C1", **config_of(
            CuttingConstraints(cut_cost=1.0, **settings), (100, 20), policy, promise)}],
            keys=("plan_id",))
        [line] = [line for line in _text(store).split("\n") if line.startswith("- Its policy is ")]
        return line

    assert set(case.RULES) == set(planning.POLICIES)
    assert rule(planning.EXPECTED, 0.8, quality_thresholds=(0.1, 0.3, 0.5)) == (
        "- Its policy is `expected`: a piece is sold as the best quality that it has a chance of "
        "at least 0.8 to hold, and is scrapped if there is none. A piece on which no defect was "
        "recorded is sold as A. The qualities by severity: A below 0.1, B below 0.3, C below 0.5, "
        "and scrap from there on.")
    then = "a piece has that of its worst defect, and no chance is asked for. A piece on which no "
    assert ("`point`: each defect has the quality of its severity at its likeliest class, " + then
            ) in rule(planning.POINT, None)
    assert ("`upper`: each defect has the quality of the upper end of its severity's interval at "
            "its likeliest class, " + then) in rule(planning.UPPER, None)


# -- the champion and the drift checks ------------------------------------------------------------

def _on_record(store, *args):
    """What a text says of the last record of ``@champion`` from before the plan."""
    [said] = [line.split(" from before the plan ")[1] for line in _text(store, *args).split("\n")
              if line.startswith("- The last record of `@champion`")]
    return said.split(". `")[0]


def test_the_champion_on_record_is_that_of_the_time_of_the_plan(store):
    # the run "first" planned with version 1 after version 2 had replaced it
    then = {run: _file(store, run)["D4"]["champion_on_record_at_the_plan"] for run in RUNS}
    assert [then[run] and then[run].key for run in RUNS] == [
        {"decision_id": "d1", "event": "promotion", "event_ts": _after(3).isoformat()},
        {"move_id": "m4"}, None]
    assert _on_record(store) == _on_record(store, "first") == "has it at version 2"
    assert "wrote the plan on 2026-01-01T10:30:00+00:00" in _text(store, "first")
    assert "- The store has no record of `@champion` from before the plan.\n" in _text(store, "old")


def test_a_move_recorded_at_the_very_time_of_the_plan_is_not_after_it(store):
    store.append(contract.CHAMPION_MOVES_TABLE, [
        _moved("rollback", "applied", "back to v1", 1, RUNS["second"][3])])
    assert _on_record(store) == "has it at version 1"
    assert "09:30:00+00:00 (rollback, applied): `back to v1`" in _text(store)


def test_a_move_that_was_made_by_hand_shows_in_what_the_next_one_read(store):
    """A rollback by hand (docs/deploy-runbook.md) is in no table: the next promotion is refused,
    and its row says what it found."""
    refused = "model_b_uri does not name the version to promote"          # the alias was not read
    store.append(contract.DECISIONS_TABLE, [
        _decided("d7", "decision", "refused", refused, None, 3.4)])
    assert _on_record(store) == "has it at version 2"
    store.append(contract.DECISIONS_TABLE, [
        _decided("d8", "promotion", "refused", "is v1", 1, 3.41)])
    assert _on_record(store) == "has it at version 1"
    assert "is v1" not in _text(store)                                    # it moved nothing
    store.append(contract.DECISIONS_TABLE, [
        _decided("d9", "promotion", "refused", "is unset", None, 3.415)])
    assert _on_record(store) == "has it unset"
    store.append(contract.CHAMPION_MOVES_TABLE, [
        _moved("rollback", "failed", "@champion reads unset", None, 3.42)])
    assert _on_record(store) == "has it unset"
    store.append(contract.CHAMPION_MOVES_TABLE, [
        _moved("rollback", "applied", "a row that has lost its version", None, 3.43)])
    assert _on_record(store) == "is of a move whose outcome it does not give"


def test_a_decision_settled_after_the_plan_was_open_when_it_was_made(store):
    """A run killed between the registry and its row: the next one finds the alias in place. The
    record at the time of the plan is the decision; the list gives its outcome, once."""
    waiting = _decided("d5", "decision", "pending", "promote v3", None, 3.4)
    store.append(contract.DECISIONS_TABLE, [waiting])
    assert _on_record(store) == "is of a move whose outcome it does not give"
    assert "09:24:00+00:00 (decision, pending): `promote v3`" in _text(store)
    store.append(contract.DECISIONS_TABLE, [
        _decided("d5", "promotion", "applied", "already at v3: nothing written", 3, 3.6)])
    text = _text(store)
    assert _on_record(store) == "is of a move whose outcome it does not give"
    assert "`ab_decisions` (decision_id=d5, event=decision, event_ts=2026-01-01T09:24:00" in text
    assert "(decision, pending)" not in text
    assert "09:36:00+00:00, after the plan (promotion, applied): `already at v3" in text
    store.db.execute(f"UPDATE {contract.PLANS_TABLE} SET created_ts = '{_after(3.7).isoformat()}'")
    assert _on_record(store) == "has it at version 3"


def test_a_move_is_told_as_the_platform_wrote_it(store):
    """After an error the row of a move has no champion before it, and a promotion that is taken
    up again finds the alias where it should be: the file must not tell a move that was not."""
    store.append(contract.CHAMPION_MOVES_TABLE, [
        _moved("rollback", "applied", "registry error:\n[SQL: lost]; @champion reads v2", 2, 3.2,
               reason="the press\n\nstopped"),
        _moved("rollback", "unknown", "registry error; it could not be read back", None, 7)])
    store.append(contract.DECISIONS_TABLE, [
        _decided("d5", "decision", "pending", "promote v3", None, 7.5),
        _decided("d5", "promotion", "unknown", "registry error", None, 8),
        _decided("d5", "promotion", "applied", "already at v3: nothing written", 3, 9),
        _decided("d6", "decision", "pending", "promote v4", None, 10)])
    text = _text(store)
    assert [line.split(". `")[0] for line in text.split("\n") if line.startswith("- Move of")] == [
        f"- Move of `@champion` on 2026-01-01T{at}:00+00:00{said}`" for at, said in (
            ("07:00", " (first_champion, applied): `head: unset -> v1"),
            ("09:00", " (promotion, applied): `head: v1 -> v2"),
            ("09:12", " (rollback, applied): `registry error: [SQL: lost]; @champion reads v2`, "
                      "for the reason `the press stopped"),
            ("12:00", ", after the plan (rollback, applied): `head: v2 -> v1`, for the reason "
                      "`complaints"),
            ("13:00", ", after the plan (rollback, unknown): `registry error; it could not be "
                      "read back"),
            ("14:00", ", after the plan (promotion, unknown): `registry error"),
            ("15:00", ", after the plan (promotion, applied): `already at v3: nothing written"),
            ("16:00", ", after the plan (decision, pending): `promote v4"))]
    assert case_facts.NOTES["moves"] in text
    store.db.execute(f"UPDATE {contract.PLANS_TABLE} SET created_ts = '{_after(8.5).isoformat()}'")
    assert _on_record(store) == "is of a move whose outcome it does not give"


def _check(store, cohort, reference, role, drift, run="r", p=None, alpha=0.05):
    """A drift check of a campaign, which looked at C1 in this role."""
    for table in (contract.DRIFT_TABLE, contract.DRIFT_COILS_TABLE):
        store.create_table(table)
    store.append(contract.DRIFT_TABLE, [
        {"run_id": run, "cohort": cohort, "reference_cohort": reference, "alpha": alpha,
         "drift": drift, "p_value": p or (0.02 if drift else 0.4), "source_version": FIXTURE,
         "embedding_model_uri": "models:/backbone/1", "checked_ts": _after(2)}])
    store.append(contract.DRIFT_COILS_TABLE, [
        {"run_id": run, "cohort": cohort, "role": role, "coil_id": "C1", "n_drawn": 5},
        {"run_id": run, "cohort": cohort, "role": role, "coil_id": "C8", "n_drawn": 4}])


def test_what_the_drift_checks_said_of_a_coil_s_campaign(store):
    assert "gives this coil no campaign, and no drift check looked at it" in _text(store)
    store.db.execute(f"UPDATE {OBT_TABLE} SET campaign_id = 'Q2' WHERE coil_id = 'C1'")
    assert _file(store)["D2"]["inspection"]["campaigns"] == ["Q2"]
    assert "- Its campaign `Q2` was not checked for drift.\n" in _text(store)
    assert "gives this coil no campaign" in _text(store, coil="C2", x=10.0)
    _check(store, "Q2", "Q1", "current", False)
    assert "- Its campaign `Q2` was checked for drift against `Q1` on 2026-01-01T08:00:00+00:00: " \
           "no alarm (p = 0.4000, level 0.05), with 5 images of this coil. `drift_checks` " \
           "(run_id=r, cohort=Q2)\n" in _text(store)
    _check(store, "Q3", "Q2", "reference", True)
    text = _text(store)
    assert "- Its campaign `Q2` was the reference that `Q3` was checked against on 2026-01-01T08:" \
           "00:00+00:00: an alarm (p = 0.0200, level 0.05), with 5 images of this coil." in text
    assert "was not checked for drift" not in text
    assert "gives this coil no campaign" in _text(store, coil="C2", x=10.0)
    # its last defect was recorded in another campaign, which no check looked at
    store.db.execute(f"UPDATE {OBT_TABLE} SET campaign_id = 'Q7' WHERE segmentation_id = 'i5-s0'")
    assert _file(store)["D2"]["inspection"]["campaigns"] == ["Q2", "Q7"]
    text = _text(store)
    assert text.count("- Its campaign `Q2` was ") == 2
    assert text.count("was not checked for drift") == text.count(
        "- Its campaign `Q7` was not checked for drift.") == 1


def test_two_checks_of_one_campaign_keep_their_own_runs(store):
    _check(store, "Q2", "Q1", "current", False, run="r1", p=0.0255, alpha=0.025)
    _check(store, "Q2", "Q1", "current", True, run="r2", p=0.001)
    checks = _file(store)["D4"]["drift_checks"]
    assert [(c["coil"]["run_id"], c["check"]["run_id"], c["check"]["p_value"]) for c in checks] == [
        ("r1", "r1", 0.0255), ("r2", "r2", 0.001)]
    assert "no alarm (p = 0.0255, level 0.025)" in _text(store)


def test_two_campaigns_checked_in_one_run_keep_their_own_checks(store):
    _check(store, "Q2", "Q1", "current", False)
    _check(store, "Q3", "Q1", "current", True, p=0.04996)
    text = _text(store)
    assert text.count("- Its campaign ") == 2
    assert "`Q2` was checked for drift against `Q1` on 2026-01-01T08:00:00+00:00: no alarm" in text
    assert "`Q3` was checked for drift against `Q1` on 2026-01-01T08:00:00+00:00: an alarm (p = " \
           "0.04996, level 0.05)" in text


# -- what the file says of itself ------------------------------------------------------------------

def test_the_sources_are_those_of_the_rows_that_are_quoted(store):
    def sources(table, where, version):
        store.db.execute(f"UPDATE {table} SET source_version = '{version}' WHERE {where}")

    sources(contract.COILS_TABLE, "coil_id = 'C1'", "of-the-coil")
    sources(contract.PLANS_TABLE, "coil_id = 'C1'", "of-the-plan")
    sources(contract.IMAGES_TABLE, "image_id = 'i2'", "of-an-image")
    sources(OBT_TABLE, "image_id = 'i3'", "of-a-defect")
    sources(OBT_TABLE, "image_id = 'i4'", "of-a-defect-elsewhere")
    assert _file(store)["sources"] == [
        FIXTURE, SIMULATED, "of-a-defect", "of-an-image", "of-the-coil", "of-the-plan"]


def test_the_file_says_what_is_real_and_what_is_simulated(store):
    said = _file(store)["notes"]["sources"]
    for words in ("The complaint is simulated.", "real and public (NEU-DET)",
                  "The coil, its customer", "severities that taught the severity model",
                  "The vectors that the classifier read are synthetic"):
        assert words in said
    for table in (OBT_TABLE, contract.PLANS_TABLE):
        store.db.execute(f"UPDATE {table} SET source_version = '{SIMULATED}'")
    assert "synthetic" not in _text(store) and "are simulated" in _text(store)


def test_what_the_store_cannot_tell_is_in_the_json_too(store):
    notes = json.loads(case.as_json(_file(store)))["notes"]
    assert {name: notes[name] for name in case_facts.NOTES} == case_facts.NOTES and len(notes) == \
        len(case_facts.NOTES) + 1


def test_the_place_and_the_coil_are_said_as_they_are_held(store):
    store.db.execute(f"UPDATE {contract.COILS_TABLE} SET length_m = 100.5004, grade = NULL,"
                     f" customer = NULL, width_m = NULL WHERE coil_id = 'C1'")
    text = _text(store, x=45.2000401)
    assert text.startswith("# Case file: coil C1, at 45.2000401 m along and 0.5 m across\n")
    assert "- The coil: 100.5004 m by not stated m, steel grade not stated, customer not stated." \
        in text


def test_the_customer_s_words_are_kept_and_change_nothing_else(store):
    words = "cracks at the press\n\n## D4\n| found on 3 blanks"
    said, silent = _file(store, words=words), _file(store)
    assert said["complaint"]["words"] == words
    text = case.render(said)
    assert "- In the customer's words: cracks at the press ## D4 | found on 3 blanks\n" in text
    assert "- In the customer's words: (none given)\n" in case.render(silent)
    assert [line for line in text.split("\n") if "words:" not in line] == \
           [line for line in case.render(silent).split("\n") if "words:" not in line]


def test_the_json_holds_every_row_with_its_table_and_its_key(store):
    found = _file(store)
    read = json.loads(case.as_json(found))
    assert read["D2"]["coil"] == dataclasses.asdict(found["D2"]["coil"])
    assert read["D2"]["defects_at_the_place"][0]["known"]["key"] == {
        "plan_id": "second-C1", "segmentation_id": "i1-s0"}
    assert read["D4"]["plan"]["table"] == contract.PLANS_TABLE


def test_an_interval_without_an_end_is_strict_json(store):
    """The contract takes one, although the severity model stops its intervals at 0 and 1."""
    store.update(contract.PLAN_DEFECTS_TABLE, [{"plan_id": "second-C1", "segmentation_id": "i1-s0",
                                                "severity_hi": float("inf")}],
                 keys=("plan_id", "segmentation_id"))
    store.update(contract.PLAN_PIECES_TABLE, [{"plan_id": "second-C1", "piece_idx": 1,
                                               "sev_hi": float("inf")}],
                 keys=("plan_id", "piece_idx"))
    assert contract.violations(store) == []
    found = _file(store)
    read = json.loads(case.as_json(found), parse_constant=pytest.fail)
    assert read["D2"]["defects_at_the_place"][0]["known"]["values"]["severity_hi"] == "inf"
    assert "0.51 (0.42 to inf)" in case.render(found)
    with pytest.raises(ValueError, match="not JSON compliant"):
        case.as_json({"distance_m": float("nan")})


# -- the command -----------------------------------------------------------------------------------

ASKED = {"--run": "second", "--coil": "C1", "--x": "45.2", "--y": "0.5"}


def _main(folder, *more, **changed):
    asked = {**ASKED, **{f"--{name}": value for name, value in changed.items()}}
    return case.main([str(folder), *(part for pair in asked.items() for part in pair), *more])


def test_the_command_reads_the_store_and_changes_nothing(store, tmp_path, capsys):
    shutil.rmtree(tmp_path / "store" / "embeddings")
    held = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    texts = []
    for _ in range(2):
        assert _main(tmp_path) == 0
        texts.append(capsys.readouterr().out)
    assert texts[0] == texts[1] == _text(store)
    assert _main(tmp_path, "--json", tolerance="0.3", words="it cracks") == 0
    assert capsys.readouterr().out == case.as_json(_file(store, tolerance_m=0.3, words="it cracks"))
    assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == held
    assert [p.name for p in (tmp_path / "store").iterdir()] == ["steeldefect.sqlite"]


def test_the_command_writes_utf_8_whatever_the_console_speaks(store, tmp_path):
    words = "pęknięcie ≥ 3 mm"
    done = subprocess.run(
        [sys.executable, "-m", "steeldefect_decision.case", str(tmp_path), "--words", words,
         *(part for pair in ASKED.items() for part in pair)],
        env={**os.environ, "PYTHONIOENCODING": "cp1252"}, capture_output=True, check=True)
    text = done.stdout.decode("utf-8")
    assert f"- In the customer's words: {words}" in text.splitlines() and "14.0 m²" in text


def test_the_command_writes_the_file_that_it_is_asked_for(store, tmp_path, capsys):
    """Windows PowerShell reads a program's output in the console's own code page: its ``>`` would
    not keep the text."""
    for more, said in (((), _text(store, words="pęknięcie")),
                       (("--json",), case.as_json(_file(store, words="pęknięcie")))):
        assert _main(tmp_path, "--output", str(tmp_path / "file"), *more, words="pęknięcie") == 0
        assert (tmp_path / "file").read_bytes() == said.encode("utf-8")
    assert capsys.readouterr().out == ""
    with pytest.raises(SystemExit) as stopped:
        _main(tmp_path, "--output", str(tmp_path / "nowhere" / "file"))
    assert stopped.value.code == 2 and "file cannot be written: " in capsys.readouterr().err


@pytest.mark.parametrize("asked, message", [
    ({"coil": "C9"}, "the store has no coil 'C9'"), ({"x": "500"}, "is not on the coil"),
    ({"tolerance": "-1"}, "the tolerance is a distance")])
def test_the_command_says_what_it_does_not_find(store, tmp_path, capsys, asked, message):
    with pytest.raises(SystemExit) as stopped:
        _main(tmp_path, **asked)
    assert stopped.value.code == 2 and message in capsys.readouterr().err


def test_the_command_says_why_a_store_cannot_be_read(store, tmp_path, capsys):
    store.db.execute(f"DELETE FROM {contract.IMAGES_TABLE} WHERE image_id = 'i1'")
    store.db.commit()
    with pytest.raises(SystemExit):
        _main(tmp_path)
    assert "a row of the store names 'i1', which the store does not hold" in capsys.readouterr().err
    store.close()
    (tmp_path / "store" / "steeldefect.sqlite").write_bytes(b"not a database, " * 100)
    with pytest.raises(SystemExit):
        _main(tmp_path)
    said = capsys.readouterr().err
    assert "cannot be read: " in said and "Another program" not in said


def test_the_command_does_not_read_a_store_that_is_half_written(store, tmp_path, capsys):
    """A writer killed in the middle of a change leaves a part of it in the file."""
    store.close()
    killed = """
import os, sqlite3, sys
db = sqlite3.connect(sys.argv[1], isolation_level=None)
db.execute("CREATE TABLE more AS WITH RECURSIVE n(k) AS (SELECT 1 UNION ALL SELECT k + 1 FROM n"
           " WHERE k < 9000) SELECT k, hex(randomblob(50)) AS v FROM n")
db.execute("PRAGMA cache_size = 5")
db.execute("BEGIN")
db.execute("UPDATE cutting_plan_pieces SET grade = 'B'")
db.execute("UPDATE more SET v = hex(randomblob(50))")
os._exit(7)
"""
    file = tmp_path / "store" / "steeldefect.sqlite"
    assert subprocess.run([sys.executable, "-c", killed, str(file)]).returncode == 7
    assert file.with_name("steeldefect.sqlite-journal").exists()
    with pytest.raises(SystemExit):
        _main(tmp_path)
    said = capsys.readouterr().err
    assert "cannot be read: " in said
    assert "Another program is writing to the store, or was stopped while it did" in said


def test_the_command_does_not_make_a_store(tmp_path, capsys):
    with pytest.raises(SystemExit):
        _main(tmp_path / "nothing")
    assert "has no store/steeldefect.sqlite" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []
