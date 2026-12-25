"""The platform's drift check (``steeldefect_monitoring/databricks/01_drift_check.py``) on
SQLite: what it records, what it refuses, the coils it excludes, and its level end to end with
its draws."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from steeldefect_monitoring import drift
from steeldefect_monitoring.tests.drift_line import MODEL, add_defect, write_line
from steeldefect_platform import contract
from steeldefect_platform.contract import (
    DRIFT_COILS_TABLE, DRIFT_ROWS_TABLE, DRIFT_TABLE, SOURCE_CI_FIXTURE,
)
from steeldefect_platform.jobs import _load_script
from steeldefect_platform.obt_schema import OBT_TABLE, SOURCE_PROD_PREFIX, table_columns
from steeldefect_platform.storage import SQLITE_TYPES, SQLiteStore

ROOT = Path(__file__).resolve().parents[2]
check = _load_script("steeldefect_monitoring/databricks/01_drift_check.py")


def _store(tmp_path, name="store"):
    return SQLiteStore(tmp_path / name)


def _rows(store, table):
    return store.query(f"SELECT * FROM {table}") if store.has_table(table) else pd.DataFrame()


def _nothing_written(store):
    return all(_rows(store, t).empty for t in (DRIFT_TABLE, DRIFT_COILS_TABLE, DRIFT_ROWS_TABLE))


# -- the refusal rule and the seed -----------------------------------------------------------

def test_the_alarm_threshold_is_the_monitor_s_comparison():
    assert check.alarm_threshold(0.05, 99) == 4 and check.alarm_threshold(0.05, 1999) == 99
    assert check.alarm_threshold(0.05, 500) == 24 and check.alarm_threshold(0.005, 99) == -1
    for alpha, b in ((0.05, 99), (0.05, 500), (0.01, 999), (0.1, 19)):
        k = check.alarm_threshold(alpha, b)
        assert (1 + k) / (b + 1) <= alpha < (2 + k) / (b + 1)


@pytest.mark.parametrize("permutations, splits", [(99, 77), (500, 34), (999, 29), (1999, 26)])
def test_the_ceiling_power_needs_these_many_splits(permutations, splits):
    # With one tie class (m != n), p_min = 1 / C: the smallest C whose most extreme split
    # alarms with probability 0.99.
    def power(c):
        k_max = check.alarm_threshold(0.05, permutations)
        p = 1 / c
        return sum(math.comb(permutations, k) * p ** k * (1 - p) ** (permutations - k)
                   for k in range(k_max + 1))

    assert power(splits) >= check.CEILING_POWER > power(splits - 1)


def test_balanced_cohorts_tie_with_their_complement():
    # 3 coils against 3: C(6, 3) = 20 splits, but each split ties with its complement, so the
    # smallest exact p-value is 0.1 and no data can alarm at 0.05; 3 against 4 can.
    p_min, power = check.ceiling_power(3, 3, 1999, 0.05)
    assert p_min == 0.1 and power < 1e-12
    assert check.ceiling_power(2, 5, 1999, 0.05)[1] < check.CEILING_POWER
    assert check.ceiling_power(2, 6, 1999, 0.05)[1] >= check.CEILING_POWER
    assert check.ceiling_power(3, 4, 1999, 0.05)[1] >= check.CEILING_POWER
    assert check.ceiling_power(200, 200, 1999, 0.05) == (pytest.approx(0.0, abs=1e-100), 1.0)
    # The monitor on the most extreme data: 3 + 3 coils never reaches p <= 0.05.
    rng = np.random.default_rng(4)
    ref = rng.normal(0, 1, (18, 4))
    cur = rng.normal(25, 1, (18, 4))
    result = drift.mmd_test(ref, cur, 1999, rng, np.repeat([0, 1, 2], 6),
                            np.repeat([3, 4, 5], 6), drift.BANDWIDTHS)
    assert 0.07 < result.p_value < 0.13


def test_the_seed_comes_from_the_pair_the_model_and_the_parameters_not_the_run():
    base = check.parameters("Q1", "Q2", "run-a")
    other_run = check.parameters("Q1", "Q2", "run-b")
    assert check.check_seed(base, MODEL) == check.check_seed(other_run, MODEL)
    seeds = {check.check_seed(base, MODEL), check.check_seed(base, "other-model"),
             check.check_seed(check.parameters("Q2", "Q1", "run-a"), MODEL),
             check.check_seed(check.parameters("Q1", "Q2", "r", permutations=999), MODEL),
             check.check_seed(check.parameters("Q1", "Q2", "r", max_rows_per_coil=4), MODEL)}
    assert len(seeds) == 5
    draws, perms = check.streams(7)
    again_draws, _ = check.streams(7)
    assert draws.integers(1 << 30) == again_draws.integers(1 << 30)
    assert check.streams(7)[0].integers(1 << 30, size=4).tolist() != \
        perms.integers(1 << 30, size=4).tolist()


def test_the_parameters_are_checked_one_by_one_and_together():
    p = check.parameters("Q1", "Q2", "123", embedding_model_uri="  ", alpha="0.05",
                         permutations="1999", max_coils="200", max_rows_per_coil="5",
                         dry_run="TRUE")
    assert (p["embedding_model_uri"], p["alpha"], p["permutations"], p["dry_run"]) == (
        None, 0.05, 1999, True)
    bad = [dict(reference_campaign="Q2"), dict(current_campaign=" Q2"),
           dict(current_campaign="Q\n2"), dict(run_id=""), dict(alpha="0"), dict(alpha="nan"),
           dict(alpha=True), dict(permutations="1e3"), dict(permutations=0),
           dict(max_coils=1), dict(max_rows_per_coil="-1"), dict(dry_run="yes"),
           # the test could never alarm, or the cohorts could not fit in memory
           dict(alpha=0.005, permutations=99), dict(max_coils=500, max_rows_per_coil=10),
           # even max_coils against max_coils could not alarm: 3 + 3 tie with their complement;
           # 5 + 5 could, but their smallest exact p-value, 2/252, is above alpha / 20
           dict(max_coils=3), dict(max_coils=5)]
    for change in bad:
        args = {"reference_campaign": "Q1", "current_campaign": "Q2", "run_id": "r", **change}
        with pytest.raises(check.Refused):
            check.parameters(**args)
    assert check.parameters("Q1", "Q2", "r", max_coils=6)["max_coils"] == 6


def test_feasibility_needs_a_margin_on_the_smallest_p_value():
    # 6 against 6: 2 / C(12, 6) = 0.0022 <= 0.05 / 20; 5 against 6: 1/462 = 0.0022 too; 5 against
    # 5 (0.0079) and 3 against 4 (0.0286) can alarm but are refused: an uncounted tie class
    # would move their p-values by up to that much.
    assert check.feasible(6, 6, 1999, 0.05)[0] and check.feasible(5, 6, 1999, 0.05)[0]
    assert not check.feasible(5, 5, 1999, 0.05)[0] and not check.feasible(3, 4, 1999, 0.05)[0]
    # One coil against 500 passes the margin (1/501), but the monitor needs two groups a side.
    assert check.ceiling_power(1, 500, 1999, 0.05)[0] <= 0.05 / check.P_MIN_MARGIN
    assert not check.feasible(1, 500, 1999, 0.05)[0]


def test_times_are_written_in_utc_from_either_store():
    assert check._utc_text("2026-03-02T07:00:00+01:00") == "2026-03-02T06:00:00"
    assert check._utc_text(pd.Timestamp("2026-03-02 07:00:00"), "Europe/Luxembourg") == \
        "2026-03-02T06:00:00"
    assert check._utc_text(pd.Timestamp("2026-07-02 08:00:00"), "Europe/Luxembourg") == \
        "2026-07-02T06:00:00"
    assert check._utc_text(pd.Timestamp("2026-03-02 06:00:00")) == "2026-03-02T06:00:00"
    assert check._utc_text(None) is None and check._utc_text(float("nan")) is None


# -- a check ---------------------------------------------------------------------------------

def test_a_check_records_its_row_its_coils_and_the_rows_it_compared(tmp_path, capsys):
    store = _store(tmp_path)
    coils = write_line(store, {"Q1": 12, "Q2": [4, 6, 8, 6, 6, 9, 7, 6, 5, 6]}, seed=1)
    out = check.main(store, "Q1", "Q2", "run-1")
    json.dumps(out, allow_nan=False)                           # what run_task prints
    [row] = _rows(store, DRIFT_TABLE).to_dict("records")
    assert list(_rows(store, DRIFT_TABLE).columns) == [n for n, _ in table_columns(DRIFT_TABLE)]
    assert (row["run_id"], row["cohort"], row["reference_cohort"]) == ("run-1", "Q2", "Q1")
    assert row["embedding_model_uri"] == MODEL and row["source_version"] == SOURCE_CI_FIXTURE
    assert row["statistic"] == drift.STATISTIC + ";permuted=coils"
    assert (row["n_reference_coils"], row["n_current_coils"], row["permutations"]) == (12, 10,
                                                                                        1999)
    assert row["n_reference"] == 12 * 5
    assert row["n_current"] == sum(min(n, 5) for n in [4, 6, 8, 6, 6, 9, 7, 6, 5, 6])
    assert 0 < row["p_value"] <= 1 and bool(row["drift"]) == (row["p_value"] <= 0.05)
    assert out["p_value"] == row["p_value"] and out["drift"] is bool(row["drift"])
    details = json.loads(row["job_json"])
    assert details["cohorts_sha256"] == row["cohorts_sha256"] == out["cohorts_sha256"]
    assert details["parameters"] == {"alpha": 0.05, "permutations": 1999, "max_coils": 200,
                                     "max_rows_per_coil": 5}
    assert details["ceiling_power"] == pytest.approx(1.0) and details["seed"] == check.check_seed(
        check.parameters("Q1", "Q2", "x"), MODEL)
    assert details["before_the_draws"]["current"]["complete_coils"] == 10
    assert details["drawn"] == {"reference": {"coils": 12, "rows": row["n_reference"]},
                                "current": {"coils": 10, "rows": row["n_current"]}}
    assert details["source_versions"] == {"reference": [SOURCE_CI_FIXTURE],
                                          "current": [SOURCE_CI_FIXTURE]}
    assert details["context"]["current"]["coils_by_grade"] == {"A": 5, "B": 5}
    assert details["context"]["reference"]["first_event_utc"] == "2026-03-02T06:00:00"
    assert len(details["effect"]["mmd2"]) == len(drift.BANDWIDTHS)
    for name, path in (("drift_py_sha256", ROOT / "steeldefect_monitoring" / "drift.py"),
                       ("drift_check_py_sha256", ROOT / "steeldefect_monitoring" / "databricks"
                        / "01_drift_check.py")):
        assert details["code"][name] == hashlib.sha256(path.read_bytes()).hexdigest()

    recorded = _rows(store, DRIFT_COILS_TABLE)
    assert len(recorded) == 22 and recorded["complete"].astype(bool).all()
    assert sorted(recorded.loc[recorded["role"] == "current", "coil_id"]) == coils["Q2"]
    compared = _rows(store, DRIFT_ROWS_TABLE)
    assert len(compared) == row["n_reference"] + row["n_current"]
    drawn = {role: {} for role in ("reference", "current")}
    for r in compared.to_dict("records"):
        drawn[r["role"]].setdefault(r["coil_id"], []).append(r["segmentation_id"])
    assert check.cohorts_sha256(MODEL, drawn) == row["cohorts_sha256"]
    vectors, groups = {}, {}
    for role in ("reference", "current"):
        ids = [s for coil in sorted(drawn[role]) for s in sorted(drawn[role][coil])]
        groups[role] = [coil for coil in sorted(drawn[role]) for _ in drawn[role][coil]]
        vectors[role] = store.read_embeddings(MODEL, ids)[1]
        assert details["vectors_sha256"][role] == check.vectors_sha256(vectors[role])
    # The check is recomputed from its records: the rows and coils compared, and the seed.
    _, perms = check.streams(details["seed"])
    again = drift.mmd_test(vectors["reference"], vectors["current"], 1999, perms,
                           groups["reference"], groups["current"], drift.BANDWIDTHS)
    assert (again.statistic, again.p_value) == (row["value"], row["p_value"])
    per_coil = recorded.set_index(["role", "coil_id"])["n_drawn"]
    for role, by_coil in drawn.items():
        for coil, rows in by_coil.items():
            assert per_coil[(role, coil)] == len(rows) <= 5
    assert contract.violations(store) == []
    printed = capsys.readouterr().out
    assert printed.count("[drift_check]") == 1 and "run run-1" in printed


def test_a_drift_is_detected_and_coil_effects_alone_are_not(tmp_path):
    shifted = _store(tmp_path, "shifted")
    write_line(shifted, {"Q1": 15, "Q2": 15}, seed=2, shift={"Q2": 1.5})
    assert check.main(shifted, "Q1", "Q2", "r")["drift"] is True
    # Strong coil effects, the same population of coils in both campaigns: the coils differ,
    # the campaigns do not. The check permutes coils and does not alarm; a test permuting
    # the same rows one by one does.
    same = _store(tmp_path, "same")
    write_line(same, {"Q1": 15, "Q2": 15}, seed=3, coil_sd=3.0, row_sd=0.3)
    out = check.main(same, "Q1", "Q2", "r")
    assert out["drift"] is False
    compared = _rows(same, DRIFT_ROWS_TABLE).sort_values(["role", "coil_id", "segmentation_id"])
    vectors = {}
    for role in ("reference", "current"):
        ids = compared.loc[compared["role"] == role, "segmentation_id"].tolist()
        vectors[role] = same.read_embeddings(MODEL, ids)[1]
    images = drift.mmd_test(vectors["reference"], vectors["current"], 999,
                            np.random.default_rng(0), bandwidths=drift.BANDWIDTHS)
    assert images.p_value < 0.01


def test_the_level_holds_end_to_end_with_the_caps_binding():
    # The job's draws (at most 10 coils per campaign, at most 3 rows per coil) feeding the
    # coil-permuted test, on campaigns of 30 coils of 6 to 12 rows with strong coil effects
    # and no drift: the false-alarm rate lies in the exact test's 99% band, while permuting
    # the same rows one by one alarms most of the time.
    streams, alarms, image_alarms = 300, 0, 0
    for s in range(streams):
        rng = np.random.default_rng([2026, s])
        campaign = {}
        for role in ("reference", "current"):
            campaign[role] = {}
            for j in range(30):
                effect = rng.normal(0, 2.0, 4)
                campaign[role][f"{role}-{j}"] = effect + rng.normal(0, 0.5,
                                                                    (int(rng.integers(6, 13)), 4))
        draws, perms = check.streams(s)
        vectors, groups = {}, {}
        for role in ("reference", "current"):
            coils = check.draw_coils(list(campaign[role]), 10, draws)
            rows = check.draw_rows({c: [f"{k:02d}" for k in range(len(campaign[role][c]))]
                                    for c in coils}, 3, draws)
            vectors[role] = np.vstack([campaign[role][c][[int(k) for k in rows[c]]]
                                       for c in sorted(rows)])
            groups[role] = [c for c in sorted(rows) for _ in rows[c]]
        coil = drift.mmd_test(vectors["reference"], vectors["current"], 99, perms,
                              groups["reference"], groups["current"], drift.BANDWIDTHS)
        image = drift.mmd_test(vectors["reference"], vectors["current"], 99, perms,
                               bandwidths=drift.BANDWIDTHS)
        alarms += coil.p_value <= 0.05
        image_alarms += image.p_value <= 0.05
    half = 2.5758 * math.sqrt(0.05 * 0.95 / streams)
    assert 0.05 - half <= alarms / streams <= 0.05 + half
    assert image_alarms / streams > 0.5


def test_the_check_does_not_depend_on_the_run_id(tmp_path):
    rows = []
    for name, run in (("a", "run-a"), ("b", "run-b")):
        store = _store(tmp_path, name)
        write_line(store, {"Q1": 8, "Q2": 9}, seed=5)
        rows.append(check.main(store, "Q1", "Q2", run))
    keep = ("value", "p_value", "drift", "cohorts_sha256", "job_json", "n_reference", "n_current")
    assert {k: rows[0][k] for k in keep} == {k: rows[1][k] for k in keep}


def test_incomplete_coils_are_excluded_before_the_draws_and_counted(tmp_path):
    store = _store(tmp_path)
    coils = write_line(store, {"Q1": 8, "Q2": 9, "Q3": 2}, seed=6)
    vector = np.zeros(8)
    add_defect(store, coils["Q2"][0], "outside", None, MODEL, vector)       # no campaign
    add_defect(store, coils["Q2"][1], "other", "Q3", MODEL, vector)         # another campaign
    add_defect(store, coils["Q2"][2], "model", "Q2", "other-backbone", vector)
    add_defect(store, coils["Q2"][3], "novector", "Q2", MODEL, None)        # declared, absent
    out = check.main(store, "Q1", "Q2", "r", embedding_model_uri=MODEL)
    assert out["n_current_coils"] == 5 and out["before_the_draws"]["current"] == {
        "coils": 9, "complete_coils": 5, "rows_with_the_model": 9 * 6 + 1,
        "excluded": {"coils_with_rows_outside_the_campaign": 2,
                     "coils_with_rows_of_another_model_or_none": 1,
                     "coils_with_rows_without_a_vector": 1}}
    recorded = _rows(store, DRIFT_COILS_TABLE).set_index("coil_id")
    for coil in coils["Q2"][:4]:
        assert not bool(recorded.loc[coil, "complete"]) and recorded.loc[coil, "n_drawn"] == 0
    assert set(_rows(store, DRIFT_ROWS_TABLE)["coil_id"]).isdisjoint(coils["Q2"][:4])


def test_a_dry_run_reports_and_writes_nothing(tmp_path, capsys):
    store = _store(tmp_path)
    write_line(store, {"Q1": 8, "Q2": 9}, seed=7)
    report = check.main(store, "Q1", "Q2", "r", dry_run="true")
    assert report["dry_run"] is True and report["drawn"]["current"]["coils"] == 9
    assert "p_value" not in report and "nothing written" in capsys.readouterr().out
    assert not store.has_table(DRIFT_TABLE)
    assert check.main(store, "Q1", "Q2", "r")["cohorts_sha256"] == report["cohorts_sha256"]


def test_an_older_drift_checks_table_gets_the_new_columns(tmp_path):
    store = _store(tmp_path)
    write_line(store, {"Q1": 8, "Q2": 9}, seed=8)
    old = [n for n, _ in table_columns(DRIFT_TABLE)][:13]
    kinds = dict(table_columns(DRIFT_TABLE))
    with store.db:
        store.db.execute(f"CREATE TABLE {DRIFT_TABLE} ("
                         + ", ".join(f"{n} {SQLITE_TYPES[kinds[n]]}" for n in old) + ")")
    store.append(DRIFT_TABLE, [{"run_id": "old", "cohort": "Q0", "reference_cohort": "Q-1"}])
    check.main(store, "Q1", "Q2", "new")
    found = _rows(store, DRIFT_TABLE).set_index("run_id")
    assert list(found.reset_index().columns) == [n for n, _ in table_columns(DRIFT_TABLE)]
    assert pd.isna(found.loc["old", "job_json"]) and found.loc["new", "permutations"] == 1999


# -- what the check refuses ----------------------------------------------------------------

def test_one_check_per_campaign_pair_in_either_order_and_each_coil_once_as_current(tmp_path):
    store = _store(tmp_path)
    coils = write_line(store, {"Q1": 8, "Q2": 9, "Q4": 7}, seed=9)
    first = check.main(store, "Q1", "Q2", "run-1")
    before = {t: len(_rows(store, t)) for t in (DRIFT_TABLE, DRIFT_COILS_TABLE, DRIFT_ROWS_TABLE)}
    for args in (("Q1", "Q2", "run-2"), ("Q2", "Q1", "run-2"), ("Q4", "Q2", "run-1")):
        with pytest.raises(check.Refused, match="already checked by run run-1"):
            check.main(store, *args)
    # The same coils under another campaign name: refused by the coils' rule.
    store.update(OBT_TABLE, [{"segmentation_id": s, "campaign_id": "Q2-renamed"}
                             for s in store.query(f"SELECT segmentation_id FROM {OBT_TABLE}"
                                                  f" WHERE campaign_id = 'Q2'")["segmentation_id"]],
                 keys=["segmentation_id"])
    with pytest.raises(check.Refused, match="were current coils, drawn or not, of a recorded"):
        check.main(store, "Q1", "Q2-renamed", "run-3")
    assert {t: len(_rows(store, t)) for t in before} == before
    # A reference may serve another check, of other coils.
    assert check.main(store, "Q1", "Q4", "run-4")["reference_cohort"] == "Q1"
    assert first["cohort"] == "Q2" and len(coils["Q4"]) == 7


def test_too_few_complete_coils_are_refused_before_anything_is_written(tmp_path):
    balanced = _store(tmp_path, "balanced")
    write_line(balanced, {"Q1": 3, "Q2": 3}, seed=10, shift={"Q2": 30.0})
    with pytest.raises(check.Refused, match="3 complete reference coil"):
        check.main(balanced, "Q1", "Q2", "r")
    assert _nothing_written(balanced)
    # 3 against 4 and 5 against 5 could alarm, but within the tie tolerance's margin: refused.
    for name, sizes in (("3v4", (3, 4)), ("5v5", (5, 5))):
        store = _store(tmp_path, name)
        write_line(store, {"Q1": sizes[0], "Q2": sizes[1]}, seed=10, shift={"Q2": 30.0})
        with pytest.raises(check.Refused, match=f"{sizes[0]} complete reference coil"):
            check.main(store, "Q1", "Q2", "r")
        assert _nothing_written(store)
    enough = _store(tmp_path, "5v6")
    write_line(enough, {"Q1": 5, "Q2": 6}, seed=10, shift={"Q2": 30.0})
    assert check.main(enough, "Q1", "Q2", "r")["drift"] is True


def test_the_embedding_model_and_the_campaigns_must_be_unambiguous(tmp_path):
    store = _store(tmp_path)
    coils = write_line(store, {"Q1": 8, "Q2": 9}, seed=11)
    add_defect(store, coils["Q2"][0], "other", "Q2", "other-backbone", np.zeros(8))
    with pytest.raises(check.Refused, match="declare 2 embedding models"):
        check.main(store, "Q1", "Q2", "r")
    with pytest.raises(check.Refused, match="has no row with an embedding of 'other-backbone'"):
        check.main(store, "Q1", "Q2", "r", embedding_model_uri="other-backbone")
    with pytest.raises(check.Refused, match="has no row in the OBT"):
        check.main(store, "Q1", "Q9", "r")
    assert _nothing_written(store)
    assert check.main(store, "Q1", "Q2", "r", embedding_model_uri=MODEL)["n_current_coils"] == 8


@pytest.mark.parametrize("versions, message", [
    ({"Q2": SOURCE_PROD_PREFIX + "line7"}, "production rows"),
    ({"Q2": "a+b"}, "holds '\\+'"),
])
def test_the_provenance_of_the_rows_compared_is_checked(tmp_path, versions, message):
    store = _store(tmp_path)
    write_line(store, {"Q1": 8}, seed=12)
    write_line(store, {"Q2": 9}, seed=13, source_version=versions["Q2"])
    with pytest.raises(check.Refused, match=message):
        check.main(store, "Q1", "Q2", "r")
    assert _nothing_written(store)


def test_a_row_without_a_source_version_is_refused(tmp_path):
    store = _store(tmp_path)
    write_line(store, {"Q1": 8, "Q2": 9}, seed=14)
    with store.db:
        store.db.execute(f"UPDATE {OBT_TABLE} SET source_version = NULL WHERE campaign_id = 'Q2'")
    with pytest.raises(check.Refused, match="have no source_version"):
        check.main(store, "Q1", "Q2", "r")
    assert _nothing_written(store)



def test_the_same_coils_compared_the_other_way_round_under_new_names_are_refused(tmp_path):
    store = _store(tmp_path)
    write_line(store, {"Q1": 8, "Q2": 9}, seed=18)
    check.main(store, "Q1", "Q2", "run-1")
    q1 = store.query(f"SELECT segmentation_id FROM {OBT_TABLE} WHERE campaign_id = 'Q1'")
    store.update(OBT_TABLE, [{"segmentation_id": s, "campaign_id": "Q1-renamed"}
                             for s in q1["segmentation_id"]], keys=["segmentation_id"])
    with pytest.raises(check.Refused, match="run run-1 already compared these coils the other"):
        check.main(store, "Q2", "Q1-renamed", "run-2")
    assert len(_rows(store, DRIFT_TABLE)) == 1


def test_coil_records_of_an_attempt_without_a_check_row_count_for_nothing(tmp_path):
    store = _store(tmp_path)
    coils = write_line(store, {"Q1": 8, "Q2": 9}, seed=15)
    check.ensure_tables(store)
    # An attempt that failed after writing its coils, before its check row.
    store.merge(DRIFT_COILS_TABLE, [{"run_id": "crashed", "cohort": "Q2", "role": "current",
                                     "coil_id": c, "n_rows": 6, "complete": True, "n_drawn": 5}
                                    for c in coils["Q2"]],
                keys=["run_id", "cohort", "role", "coil_id"])
    assert check.main(store, "Q1", "Q2", "run-1")["n_current_coils"] == 9


def test_a_coil_excluded_as_incomplete_was_not_checked(tmp_path):
    store = _store(tmp_path)
    coils = write_line(store, {"Q1": 8, "Q2": 9, "Q6": 6}, seed=17)
    seg = add_defect(store, coils["Q2"][0], "novector", "Q2", MODEL, None)
    first = check.main(store, "Q1", "Q2", "run-1")
    assert first["n_current_coils"] == 8
    # The coil gets its vector and moves to Q6: it was not checked, so Q6 may be.
    store.write_embeddings(MODEL, [seg], np.zeros((1, 8), dtype=np.float32))
    rows = store.query(f"SELECT segmentation_id FROM {OBT_TABLE} WHERE coil_id = :coil",
                       {"coil": coils["Q2"][0]})
    store.update(OBT_TABLE, [{"segmentation_id": s, "campaign_id": "Q6"}
                             for s in rows["segmentation_id"]], keys=["segmentation_id"])
    assert check.main(store, "Q1", "Q6", "run-2")["n_current_coils"] == 7


def test_an_attempt_that_failed_before_its_row_is_repaired_only_on_the_same_data(tmp_path,
                                                                                  monkeypatch):
    store = _store(tmp_path)
    coils = write_line(store, {"Q1": 8, "Q2": 9, "Q3": 2}, seed=16)
    real_append = store.append

    def failing_append(table, rows):
        if table == DRIFT_TABLE:
            raise RuntimeError("the driver went away")
        return real_append(table, rows)

    monkeypatch.setattr(store, "append", failing_append)
    with pytest.raises(RuntimeError, match="went away"):
        check.main(store, "Q1", "Q2", "run-1")
    monkeypatch.setattr(store, "append", real_append)
    assert _rows(store, DRIFT_TABLE).empty and len(_rows(store, DRIFT_COILS_TABLE)) == 17
    # The data change before the repair: the repair would record other coils, so it is refused,
    # and a new run goes on (the failed attempt's records join no check).
    add_defect(store, coils["Q2"][4], "late", "Q3", MODEL, np.zeros(8))
    with pytest.raises(check.Refused, match="an earlier attempt of run run-1"):
        check.main(store, "Q1", "Q2", "run-1")
    out = check.main(store, "Q1", "Q2", "run-2")
    assert out["run_id"] == "run-2" and out["n_current_coils"] == 8


def test_a_repair_on_the_same_data_writes_the_check_once(tmp_path, monkeypatch):
    store = _store(tmp_path)
    write_line(store, {"Q1": 8, "Q2": 9}, seed=19)
    real_merge = store.merge
    calls = []

    def failing_merge(table, rows, keys):
        calls.append(table)
        if table == DRIFT_ROWS_TABLE and len(calls) == 2:
            raise RuntimeError("the cluster went away")
        return real_merge(table, rows, keys)

    monkeypatch.setattr(store, "merge", failing_merge)
    with pytest.raises(RuntimeError, match="went away"):
        check.main(store, "Q1", "Q2", "run-1")
    assert _rows(store, DRIFT_TABLE).empty
    out = check.main(store, "Q1", "Q2", "run-1")            # a repair keeps the job's run id
    assert out["run_id"] == "run-1" and len(_rows(store, DRIFT_TABLE)) == 1
    assert len(_rows(store, DRIFT_COILS_TABLE)) == 17
    assert len(_rows(store, DRIFT_ROWS_TABLE)) == out["n_reference"] + out["n_current"]


def test_a_campaign_that_changes_while_it_is_read_is_refused(tmp_path, monkeypatch):
    store = _store(tmp_path)
    write_line(store, {"Q1": 8, "Q2": 9}, seed=20)
    real = check.drawn_rows

    def one_row_short(store_, campaign, model_uri, coils):
        got = real(store_, campaign, model_uri, coils)
        if campaign == "Q2":
            got["by_coil"][coils[0]] = got["by_coil"][coils[0]][1:]
        return got

    monkeypatch.setattr(check, "drawn_rows", one_row_short)
    with pytest.raises(check.Refused, match="changed while it was read"):
        check.main(store, "Q1", "Q2", "r")
    assert _nothing_written(store)
