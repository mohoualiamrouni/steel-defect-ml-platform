"""The decision step, from the loop's store to its plans and what they are worth, on the CI's world:
heads trained on synthetic vectors, the simulator's manifest and coils, on SQLite and a local MLflow
registry. It tests the plumbing and the contract, not a model."""
import dataclasses
import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("mlflow")
pytest.importorskip("xgboost")

from datamining.cutting.constraints import CuttingConstraints, severity_grades  # noqa: E402
from datamining.cutting.guillotine_optimizer import n_cuts  # noqa: E402
from steeldefect_decision import (  # noqa: E402
    alike, campaign, case, case_facts, evaluation, planning, regret, severity, step, truth,
)
from steeldefect_decision.tests.beside import agrees_with_the_file  # noqa: E402
from steeldefect_decision.tests.listed import by_hand  # noqa: E402
from steeldefect_loop import ci_embeddings, loop  # noqa: E402
from steeldefect_loop import world as world_module  # noqa: E402
from steeldefect_loop.oracle import Oracle  # noqa: E402
from steeldefect_loop.scoring import segmentation_id  # noqa: E402
from steeldefect_loop.training import write_manifest  # noqa: E402
from steeldefect_platform import contract  # noqa: E402
from steeldefect_platform.obt_schema import OBT_TABLE, table_columns  # noqa: E402
from steeldefect_platform.storage import SQLiteStore  # noqa: E402
from steeldefect_simulator import coils as sim  # noqa: E402
from steeldefect_simulator import manifest  # noqa: E402

pytestmark = pytest.mark.e2e
MODEL, SEVERITY = ci_embeddings.CI_MODEL, "steeldefect_severity_ci"
PLANS, PIECES, DEFECTS = STEP_TABLES = (contract.PLANS_TABLE, contract.PLAN_PIECES_TABLE,
                                        contract.PLAN_DEFECTS_TABLE)
VALUES = contract.SIM_PLAN_VALUES_TABLE
CONFIG = step.DecisionConfig(cut_cost=20.0, grid=(100, 20), model_name=MODEL,
                             severity_name=SEVERITY)
#: The loop's champion after one cycle, the head that it replaced, and the run that most tests
#: read; what a run that a test makes for itself plans instead: fewer coils, on a coarser grid.
CHAMPION, FIRST, RUN = 2, 1, "champion"
SMALL = {"splits": ("ab_slice",), "grid": (50, 10)}
#: Where a plan comes from: the vectors are the fixture's, the coils and the places the simulator's.
SOURCES = f"{ci_embeddings.CI_SOURCE} + {sim.SOURCE_VERSION}"
#: The chance of each grade, best first, as the tables spell it.
CHANCES = ["p_grade_a", "p_grade_b", "p_grade_c", "p_scrap"]


@pytest.fixture(scope="module")
def frames():
    return manifest.read()


@pytest.fixture(scope="module")
def world(frames):
    return world_module.from_manifest(frames, ci_embeddings.synthetic_vectors(frames),
                                      ci_embeddings.CI_BACKBONE, ci_embeddings.CI_SOURCE)


@pytest.fixture(scope="module")
def areas(frames):
    images = frames["images"]
    return {segmentation_id(i): a for i, a in zip(images["image_id"], images["defect_area"])}


@dataclasses.dataclass
class Loop:
    """A finished loop: its store, its registry's experiment, the severity model's version, and
    the summary of the decision step's run :data:`RUN`."""
    store: SQLiteStore
    areas: dict
    experiment_id: str
    severity_version: int = 0
    summary: dict = None

    def decide(self, run_id, head_version=None, areas=None, **changes):
        return step.decide(self.store, self.areas if areas is None else areas, run_id,
                           self.severity_version, dataclasses.replace(CONFIG, **changes),
                           head_version)

    def rows(self, table, run_id=RUN):
        """The rows of one table that belong to the plans of a run, sorted by their key."""
        found = self.store.query(f"SELECT t.* FROM {table} t JOIN {PLANS} p"
                                 f" ON p.plan_id = t.plan_id WHERE p.run_id = :run_id",
                                 {"run_id": run_id})
        return found.sort_values(list(contract.KEYS[table]), ignore_index=True)

    def forget(self, run_id):
        """Take a test's plans out of the store."""
        for table in (VALUES, DEFECTS, PIECES, PLANS):
            if self.store.has_table(table):
                self.store.db.execute(f"DELETE FROM {table} WHERE plan_id LIKE '{run_id}-%'")
        assert contract.violations(self.store) == []


@pytest.fixture(scope="module")
def looped(tmp_path_factory, frames, world, areas):
    """A loop whose second head took the champion's place, the severity model that the pool
    taught, and the plans that the champion makes."""
    folder = tmp_path_factory.mktemp("decision")
    store = SQLiteStore(folder / "store")
    try:
        manifest.write_layout(store, frames, world.alpha)
        with loop.local_registry(folder / "registry") as experiment_id:
            cycles = loop.run(store, world, Oracle.from_manifest(frames),
                              loop.LoopConfig(cycles=1, batch=100, model_name=MODEL),
                              experiment_id)
            assert cycles["champion"] == CHAMPION
            made = Loop(store, areas, experiment_id)
            made.severity_version = campaign.teach(store, world, frames, SEVERITY, experiment_id)
            made.summary = made.decide(RUN)
            yield made
    finally:
        store.close()


def _head(version):
    import mlflow

    return mlflow.sklearn.load_model(f"models:/{MODEL}/{version}")


def _model(looped):
    import mlflow

    return mlflow.sklearn.load_model(f"models:/{SEVERITY}/{looped.severity_version}")


def _obt(store):
    return store.query(f"SELECT * FROM {OBT_TABLE}").set_index("segmentation_id")


def _images(defects):
    return [s[: -len("-s0")] for s in defects["segmentation_id"]]


def test_the_step_keeps_the_contract_and_counts_what_it_wrote(looped):
    store, summary = looped.store, looped.summary
    assert contract.violations(store) == []
    counts = {name: len(looped.rows(table)) for name, table in
              (("plans", PLANS), ("pieces", PIECES), ("defects", DEFECTS))}
    assert counts == {name: summary[name] for name in counts}
    assert summary["severities_written"] == summary["defects"]         # the champion's own rows
    assert summary["coils_without_a_defect"] == 0                      # each image is a defect
    plans = looped.rows(PLANS)
    assert summary["expected_value_per_coil"] == pytest.approx(plans["expected_value"].mean())
    json.dumps(summary)


def test_every_coil_of_the_splits_gets_one_plan_with_the_versions_that_made_it(looped, world):
    plans = looped.rows(PLANS)
    coils = {world.coil_of[i] for i in world.image_ids if world.subset[i] in CONFIG.splits}
    assert len(coils) > 20 and sorted(plans["coil_id"]) == sorted(coils)
    assert (plans["plan_id"] == RUN + "-" + plans["coil_id"]).all()
    assert set(plans["classifier_model_version"]) == {f"models:/{MODEL}/{CHAMPION}"}
    assert set(plans["severity_model_version"]) == set(plans["model_uri"]) == {
        f"models:/{SEVERITY}/1"}
    assert set(plans["source_version"]) == {SOURCES}
    assert set(plans["policy"]) == {planning.EXPECTED} and set(plans["cut_cost"]) == {20.0}
    [config] = set(plans["config_json"])
    constraints = json.loads(json.dumps(dataclasses.asdict(CuttingConstraints(cut_cost=20.0))))
    assert json.loads(config) == {"constraints": constraints, "grid": [100, 20],
                                  "policy": planning.EXPECTED, "promise": planning.PROMISE}
    assert (plans["n_cuts"] == plans["n_pieces"] - 1).all() and plans["n_cuts"].max() > 0


def test_the_pieces_tile_their_coil(looped, world):
    for coil, mine in looped.rows(PIECES).groupby("coil_id"):
        length, width = world.coil_size[coil]
        assert mine["area_m2"].sum() == pytest.approx(length * width)
        assert (mine["x0_m"].min(), mine["x1_m"].max()) == (0.0, length)
        assert (mine["y0_m"].min(), mine["y1_m"].max()) == (0.0, width)
        sides = mine[["x0_m", "x1_m", "y0_m", "y1_m"]].to_numpy()
        for k, (x0, x1, y0, y1) in enumerate(sides):
            for a0, a1, b0, b1 in sides[k + 1:]:                            # no two overlap
                assert min(x1, a1) - max(x0, a0) < 1e-9 or min(y1, b1) - max(y0, b0) < 1e-9


def test_a_defect_s_row_holds_what_the_two_models_say_of_it(looped, world):
    defects = looped.rows(DEFECTS)
    ids = _images(defects)
    assert sorted(ids) == [i for i in world.image_ids if world.subset[i] in CONFIG.splits]
    p = _head(CHAMPION).predict_proba(world.vectors[world.rows_of(ids)])
    stored = [json.loads(c) for c in defects["class_probabilities"]]
    assert [tuple(s) for s in stored] == [world.class_names] * len(ids)
    assert np.array_equal([list(s.values()) for s in stored], p)
    area = np.array([looped.areas[s] for s in defects["segmentation_id"]])
    assert np.array_equal(defects["area_frac"], area)
    model, thresholds = _model(looped), CONFIG.constraints.quality_thresholds
    assert np.allclose(defects[CHANCES], model.grade_chances(p, area, thresholds), rtol=0,
                       atol=1e-12)
    for column, expected in zip(("severity", "severity_lo", "severity_hi"),
                                model.severity(p.argmax(axis=1), area)):
        assert np.allclose(defects[column], expected, rtol=0, atol=1e-12)


def test_a_piece_s_row_follows_from_its_defects(looped, world):
    """Its interval is the worst of its defects'; its grade the best that it holds, or beats, with
    the promised chance; and its expected value sums over the grades."""
    defects = looped.rows(DEFECTS)
    x, y = np.array([world.position[i] for i in _images(defects)]).T
    pieces = looped.rows(PIECES).set_index(["plan_id", "piece_idx"])
    side = pieces.loc[pd.MultiIndex.from_frame(defects[["plan_id", "piece_idx"]])]
    assert ((side["x0_m"].to_numpy() - 1e-9 <= x) & (x <= side["x1_m"].to_numpy() + 1e-9)).all()
    assert ((side["y0_m"].to_numpy() - 1e-9 <= y) & (y <= side["y1_m"].to_numpy() + 1e-9)).all()
    thresholds, worth = CONFIG.constraints.quality_thresholds, CONFIG.constraints.grade_values
    held = dict(list(defects.groupby(["plan_id", "piece_idx"])))
    assert 0 < len(held) < len(pieces)                                 # some pieces hold none
    unsure = 0
    for key, piece in pieces.iterrows():
        mine = held.get(key, defects.iloc[:0])
        for column, of in (("max_severity", "severity"), ("sev_lo", "severity_lo"),
                           ("sev_hi", "severity_hi")):
            assert piece[column] == pytest.approx(mine[of].max() if len(mine) else 0.0)
        low, high = severity_grades([piece["sev_lo"], piece["sev_hi"]], thresholds)
        assert bool(piece["grade_uncertain"]) == (low != high)
        unsure += low != high
        within = np.cumsum(mine[CHANCES].to_numpy(), axis=1).prod(axis=0)
        promised = int(np.argmax(within >= planning.PROMISE))
        assert piece["grade"] == CONFIG.constraints.grade_names[promised]
        assert piece["grade_chance"] == pytest.approx(within[promised])
        assert piece["piece_value"] == pytest.approx(worth[promised] * piece["area_m2"])
        assert piece["expected_value"] == pytest.approx(
            piece["area_m2"] * np.dot(np.diff(within, prepend=0.0), worth))
    plans = looped.rows(PLANS).set_index("plan_id")
    assert 0 < unsure == plans["n_uncertain_pieces"].sum()
    of_plan = pieces.groupby("plan_id")["expected_value"].sum() - 20.0 * plans["n_cuts"]
    assert np.allclose(plans["expected_value"], of_plan.loc[plans.index])


def test_a_complaint_at_a_defect_finds_its_piece_and_what_taught_the_models(looped, world):
    """The case file of a run of the loop, asked for at the places of its defects, and the draft of
    D2 to D4 that is written from it, there and within the usual tolerance."""
    defects, pieces = looped.rows(DEFECTS), looped.rows(PIECES)
    manifest, decided, of_a_decision, coils = (
        looped.store.query(f"SELECT * FROM {table}") for table in (
            contract.MANIFEST_TABLE, contract.DECISIONS_TABLE, contract.DECISION_IMAGES_TABLE,
            contract.COILS_TABLE))
    taught = manifest.groupby(["model_name", "model_version"])["image_id"].agg(set)
    promoted = decided[decided["model_b_version"] == CHAMPION]["decision_id"]
    judged = set(of_a_decision[of_a_decision["decision_id"].isin(promoted)]["image_id"])
    seen = set()
    for d in defects.iloc[::25].itertuples():
        image = d.segmentation_id[: -len("-s0")]
        coil, place = world.coil_of[image], world.position[image]
        found = case_facts.case_file(looped.store, case_facts.Complaint(
            RUN, coil, *place, tolerance_m=0.01))
        assert found["D3"]["plans_at_fault"] == []
        for within in (found, case_facts.case_file(looped.store, case_facts.Complaint(
                RUN, coil, *place))):
            agrees_with_the_file(within)
        near = {e["known"]["segmentation_id"]: e for e in found["D2"]["defects_at_the_place"]}
        mine = near[d.segmentation_id]
        assert mine["distance_m"] == pytest.approx(0, abs=1e-3)
        assert mine["place"]["image_id"] == image and mine["known"]["piece_idx"] == d.piece_idx
        assert found["D2"]["nearest_defect"]["distance_m"] <= mine["distance_m"]
        its_piece = {p["piece"]["piece_idx"]: p for p in found["D2"]["pieces"]}[d.piece_idx]
        assert its_piece["distance_m"] == pytest.approx(0, abs=1e-3)
        assert mine["taught"] == {
            "classifier": image in taught[MODEL, CHAMPION],
            "severity_model": image in taught[SEVERITY, looped.severity_version]}
        assert mine["judged_the_promotion"] == (image in judged)
        seen.add((*mine["taught"].values(), mine["judged_the_promotion"]))
        assert found["D4"]["drift_checks"] == []
        assert [m["champion_after"] for m in found["D4"]["champion_moves"]] == [FIRST, CHAMPION]
        assert found["D4"]["champion_on_record_at_the_plan"]["champion_after"] == CHAMPION
    assert seen == {(True, True, False), (False, True, False), (False, False, True),
                    (False, False, False)}
    assert f"severity if of that class (nominal {1 - severity.ALPHA:.0%} interval)" in \
        case.render(found)
    marked = pieces.merge(defects.groupby(["plan_id", "piece_idx"]).size().rename("n"),
                          on=["plan_id", "piece_idx"], how="left")
    sold = marked[marked["grade"] != "scrap"].merge(coils[["coil_id", "customer"]], on="coil_id")
    theirs = sold[sold["customer"] == found["D2"]["coil"]["customer"]]
    assert 0 < len(theirs) < len(sold)
    for told, of in (("sold_in_the_run", sold), ("sold_to_the_customer", theirs)):
        assert {s["quality"]: (s["pieces"], s["with_a_recorded_defect"], s["expected_worse"])
                for s in found["D3"][told]} == {
            grade: (len(p), p["n"].count(), pytest.approx((1 - p["grade_chance"]).sum())
                    if p["n"].count() else None)
            for grade, p in of.groupby("grade")}


@pytest.mark.parametrize("n", [1, 5, 40])
def test_the_look_alikes_of_a_defect_are_those_of_the_rows(looped, world, n):
    """On a run of 1,440 defects, whose vectors are the fixture's."""
    of_the_test = len({world.coil_of[i] for i in world.ids("test")})
    for defect_id in looped.rows(DEFECTS)["segmentation_id"].iloc[n::360]:
        found = alike.look_alikes(looped.store, RUN, defect_id, n)
        assert found == by_hand(looped.store, RUN, defect_id, n)
        assert len(found["of_other_coils"]) == n and found["common_of"] > 100
        assert found["in_no_piece"] == 0 and found["coils_not_planned"] == of_the_test


def test_a_case_file_gives_the_chances_that_the_plan_was_made_with(looped):
    """For every piece of the run with a recorded defect; and the plan's 1 for the others is no
    chance that a model gave."""
    defects = looped.rows(DEFECTS)
    of_piece = {key: [case_facts.Row(DEFECTS, {}, d) for d in its.to_dict("records")]
                for key, its in defects.groupby(["plan_id", "piece_idx"])}
    told = 0
    for p in looped.rows(PIECES).itertuples():
        chances = case_facts.chances(of_piece.get((p.plan_id, p.piece_idx), []))
        if chances is None:
            assert (p.grade, p.grade_chance) == ("A", 1.0)
        elif p.grade != "scrap":
            assert chances[p.grade] == pytest.approx(p.grade_chance, abs=1e-12)
            better = [chances[q] for q in "ABC" if q < p.grade]
            assert all(c < planning.PROMISE <= chances[p.grade] for c in better)
            told += 1
        else:
            assert chances["C"] < planning.PROMISE
    assert told > 100


def test_the_obt_holds_the_severity_of_the_class_that_its_row_names(looped, world):
    obt, defects = _obt(looped.store), looped.rows(DEFECTS).set_index("segmentation_id")
    planned = obt.loc[defects.index]
    for column in ("severity", "severity_lo", "severity_hi"):
        assert np.allclose(planned[column].astype(float), defects[column], rtol=0, atol=1e-6)
    assert set(planned["severity_model_version"]) == {f"models:/{SEVERITY}/1"}
    area = [looped.areas[s] for s in defects.index]
    classes = [world.class_names.index(c) for c in planned["defect_type"]]
    assert np.allclose(planned["severity"].astype(float), _model(looped).severity(classes, area)[0],
                       rtol=0, atol=1e-6)
    test = obt.loc[[segmentation_id(i) for i in world.ids("test")]]
    assert len(test) and test[["severity", "severity_model_version"]].isna().all(axis=None)


def test_another_head_plans_without_touching_the_severities_of_the_champion_s_rows(looped, world):
    before = _obt(looped.store)
    summary = looped.decide("first", head_version=FIRST)
    assert summary["classifier_model_version"] == f"models:/{MODEL}/{FIRST}"
    assert summary["severities_written"] == 0
    pd.testing.assert_frame_equal(_obt(looped.store), before)
    defects = looped.rows(DEFECTS, "first")
    p = _head(FIRST).predict_proba(world.vectors[world.rows_of(_images(defects))])
    stored = np.array([list(json.loads(c).values()) for c in defects["class_probabilities"]])
    assert np.array_equal(stored, p)
    sides = ["x0_m", "x1_m", "y0_m", "y1_m"]
    mine, champion_s = (looped.rows(PIECES, run)[["coil_id", *sides]] for run in ("first", RUN))
    assert not mine.equals(champion_s)                          # another head, other cuts
    assert contract.violations(looped.store) == []
    looped.forget("first")


@pytest.mark.parametrize("policy, column", [(planning.POINT, "severity"),
                                            (planning.UPPER, "severity_hi")])
def test_a_policy_that_takes_one_grade_for_certain_promises_it(looped, frames, policy, column):
    looped.decide(policy, policy=policy, **SMALL)
    defects, pieces = looped.rows(DEFECTS, policy), looped.rows(PIECES, policy)
    worst = defects.groupby(["plan_id", "piece_idx"])[column].max()
    mine = pieces.set_index(["plan_id", "piece_idx"])["grade"].loc[worst.index]
    names = np.array(CONFIG.constraints.grade_names)
    grades = severity_grades(worst, CONFIG.constraints.quality_thresholds)
    assert mine.tolist() == names[grades].tolist() and len(set(grades)) > 2
    [config] = set(looped.rows(PLANS, policy)["config_json"])     # it asks for no chance of a grade
    assert (json.loads(config)["policy"], json.loads(config)["promise"]) == (policy, None)
    [(split, means)] = evaluation.value_plans(looped.store, frames, policy).items()
    assert split == "ab_slice" and means["plans"] == pieces["plan_id"].nunique()
    assert contract.violations(looped.store) == []             # none is worth more than the oracle
    looped.forget(policy)


def _content(looped, run_id):
    """The plans of a run, their pieces and their defects, without what names the run."""
    out = []
    for table in STEP_TABLES:
        rows = looped.rows(table, run_id)
        rows["plan_id"] = rows["plan_id"].str.removeprefix(run_id)
        out.append(rows.drop(columns=["run_id", "created_ts"], errors="ignore"))
    return out


def test_a_step_that_stopped_on_its_way_is_completed_by_the_next_call(looped, monkeypatch):
    """It stopped with other areas, which made other pieces: the next call leaves none of them."""
    store, misread = looped.store, dict.fromkeys(looped.areas, 1.0)
    looped.decide("whole", **SMALL)
    whole, obt = _content(looped, "whole"), _obt(store)
    assert min(len(rows) for rows in whole) > 100
    for stops_at in (*STEP_TABLES, OBT_TABLE):
        run_id = f"stopped-{stops_at.split('.')[1]}"
        store.db.execute(f"UPDATE {OBT_TABLE} SET severity = NULL")
        with monkeypatch.context() as patched:
            for name in ("replace", "update"):
                patched.setattr(store, name, _stops(getattr(store, name), stops_at))
            with pytest.raises(OSError, match="disk is full"):
                looped.decide(run_id, areas=misread, **SMALL)
        if stops_at == OBT_TABLE:                              # a coil had more pieces than it has
            had, has = (rows.groupby("coil_id").size() for rows in
                        (looped.rows(PIECES, run_id), whole[1]))
            assert (had > has).any()
        # nothing is left without its plan, and the contract says of a plan what it lacks
        assert contract.reference_violations(store) == []
        assert bool(contract.plan_violations(store)) == (stops_at in (PIECES, DEFECTS))
        looped.decide(run_id, **SMALL)
        for mine, expected in zip(_content(looped, run_id), whole):
            pd.testing.assert_frame_equal(mine, expected)
        again = _obt(store)
        planned = again.index.isin(looped.rows(DEFECTS, run_id)["segmentation_id"])
        pd.testing.assert_frame_equal(again[planned], obt[planned])
        looped.forget(run_id)
    looped.forget("whole")
    looped.decide(RUN)                                         # its severities are back in the OBT
    pd.testing.assert_frame_equal(_obt(store), obt)


def test_two_runs_may_be_given_other_areas(looped):
    """The OBT holds the severities of the last one, and the contract asks no more of it."""
    larger, found = {s: min(1.0, 1.2 * a) for s, a in looped.areas.items()}, []
    for run_id, areas in (("larger", larger), ("as-before", looped.areas)):
        looped.decide(run_id, areas=areas, **SMALL)
        mine = looped.rows(DEFECTS, run_id).set_index("segmentation_id")["severity"]
        held = _obt(looped.store).loc[mine.index, "severity"].astype(float)
        assert np.allclose(held, mine, rtol=0, atol=1e-6)
        assert contract.violations(looped.store) == []
        found.append(mine)
    assert (found[0] - found[1]).abs().max() > 0.01
    for run_id in ("larger", "as-before"):
        looped.forget(run_id)


def test_a_row_that_the_loop_scored_again_meanwhile_gets_no_severity(looped, monkeypatch):
    """It names another head by then: the last write finds no such row, and writes nothing."""
    store, before = looped.store, _obt(looped.store)
    name = step.defects_to_plan(store, SMALL["splits"])["segmentation_id"][0]
    scored = (f"UPDATE {OBT_TABLE} SET classifier_model_version = 'models:/{MODEL}/{{}}'"
              f" WHERE segmentation_id = '{name}'")
    replace = store.replace

    def scored_meanwhile(table, *args):
        replace(table, *args)
        store.db.execute(scored.format(FIRST))

    with monkeypatch.context() as patched:
        patched.setattr(store, "replace", scored_meanwhile)
        with pytest.raises(KeyError, match="1 row"):
            looped.decide("late", areas=dict.fromkeys(looped.areas, 0.5), **SMALL)
    store.db.execute(scored.format(CHAMPION))
    pd.testing.assert_frame_equal(_obt(store), before)
    looped.forget("late")


def _stops(write, stops_at):
    """A store's ``write`` that fails on one table."""
    def written(table, *args, **kwargs):
        if table == stops_at:
            raise OSError("the disk is full")
        return write(table, *args, **kwargs)
    return written


def test_a_run_s_name_is_not_given_to_other_plans(looped):
    store, before = looped.store, contract.checksums(looped.store)
    for other, made in (("classifier_model_version", {"head_version": FIRST}),
                        ("cut_cost", {"cut_cost": 10.0}),
                        ("policy, promise", {"policy": planning.POINT}),
                        ("cut_cost, grid", {"cut_cost": 10.0, "grid": (50, 20)}),
                        ("severity_model_version", {"severity_name": "another"})):
        with pytest.raises(ValueError, match=f"made with another {other}: planning with these"):
            looped.decide(RUN, **made)
    # 20 is the price of 20.0
    assert step.open_run(store, RUN, dataclasses.replace(CONFIG, cut_cost=20)) == (
        f"models:/{MODEL}/{CHAMPION}")
    assert contract.checksums(store) == before
    # plans that do not say what they were made with
    store.db.execute(f"INSERT INTO {PLANS} (plan_id, run_id, policy) VALUES ('older-1', 'older',"
                     f" 'point')")
    with pytest.raises(ValueError, match="another classifier_model_version, config_json: "):
        step.open_run(store, "older", CONFIG)
    looped.forget("older")


def test_the_step_refuses_what_it_cannot_plan_with_before_it_writes(looped, world, monkeypatch):
    from mlflow.tracking import MlflowClient

    store = looped.store
    before = contract.checksums(store)
    with pytest.raises(ValueError, match="has no @champion: name the version"):
        looped.decide("refused", model_name=SEVERITY)              # registered, without an alias
    with pytest.raises(ValueError, match="the registry holds no version of nothing"):
        looped.decide("refused", model_name="nothing")
    with pytest.raises(ValueError, match=rf"holds the versions \[1, 2\] of {MODEL}, and no 9"):
        looped.decide("refused", head_version=9)
    first = next(iter(looped.areas))
    lost = {s: a for s, a in looped.areas.items() if s != first}
    for areas in (lost, *({**lost, first: a} for a in (np.nan, 0.0, -0.1, 12.0))):
        with pytest.raises(ValueError, match=r"1 defect\(s\) have no area that is a share of "
                                             rf"their image, e.g. \['{first}'\]"):
            looped.decide("refused", areas=areas)
    with pytest.raises(ValueError, match="no defect of the splits"):
        looped.decide("refused", splits=("elsewhere",))
    model = _model(looped)
    renamed = dataclasses.replace(model, class_names=model.class_names[::-1])
    monkeypatch.setattr(looped, "severity_version", campaign.register(
        renamed, SEVERITY, looped.experiment_id))
    with pytest.raises(ValueError, match=f"does not say which images taught models:/{SEVERITY}/2"):
        looped.decide("refused")
    write_manifest(store, world, SEVERITY, looped.severity_version, world.ids("pool")[:1])
    with pytest.raises(ValueError, match="are not the ones that .* gives in the order"):
        looped.decide("refused")
    store.db.execute(f"DELETE FROM {contract.MANIFEST_TABLE} WHERE model_name = '{SEVERITY}'"
                     f" AND model_version = {looped.severity_version}")
    MlflowClient().delete_model_version(SEVERITY, str(looped.severity_version))
    assert contract.checksums(store) == before


def test_a_coil_that_holds_an_image_of_another_split_is_refused(looped, world):
    store = looped.store
    moved = world.ids("pool")[0]
    coil = world.coil_of[moved]
    store.db.execute(f"UPDATE {contract.IMAGES_TABLE} SET split = 'ab_slice'"
                     f" WHERE image_id = '{moved}'")
    with pytest.raises(ValueError, match=rf"1 coil\(s\) also hold .*\['{coil}'\]"):
        step.defects_to_plan(store, ("pool",))
    assert len(step.defects_to_plan(store, CONFIG.splits)) == looped.summary["defects"]
    store.db.execute(f"UPDATE {contract.IMAGES_TABLE} SET split = 'pool'"
                     f" WHERE image_id = '{moved}'")
    # nor is a coil planned without a defect of which the store does not hold the image
    image = f"UPDATE {OBT_TABLE} SET image_id = '{{}}' WHERE image_id = '{{}}'"
    store.db.execute(image.format("lost", moved))
    with pytest.raises(ValueError, match=rf"a defect whose image is unknown, e.g. \['{coil}'\]"):
        step.defects_to_plan(store, CONFIG.splits)
    store.db.execute(image.format(moved, "lost"))


def test_a_cluster_of_defects_is_not_planned_as_one(looped):
    store, name = looped.store, next(iter(looped.areas))
    kind = f"UPDATE {OBT_TABLE} SET defect_kind = '{{}}' WHERE segmentation_id = '{name}'"
    assert name in set(step.defects_to_plan(store, CONFIG.splits)["segmentation_id"])
    store.db.execute(kind.format("group"))
    assert name not in set(step.defects_to_plan(store, CONFIG.splits)["segmentation_id"])
    store.db.execute(kind.format("local"))


def test_a_coil_without_a_defect_gets_no_plan_and_is_counted(looped, world):
    coils = sorted({world.coil_of[i] for i in world.ids("ab_slice")})
    kind = f"UPDATE {OBT_TABLE} SET defect_kind = '{{}}' WHERE coil_id = '{coils[0]}'"
    looped.store.db.execute(kind.format("group"))
    summary = looped.decide("bare", **SMALL)
    assert (summary["plans"], summary["coils_without_a_defect"]) == (len(coils) - 1, 1)
    assert sorted(looped.rows(PLANS, "bare")["coil_id"]) == coils[1:]
    looped.store.db.execute(kind.format("local"))
    looped.forget("bare")


def test_a_coil_states_one_size():
    defects = pd.DataFrame({"coil_id": ["b", "a", "b"], "coil_length_m": [500.0, 600.0, 500.0],
                            "coil_width_m": [1.5, 1.2, 1.5], "pos_x_m": [1.0, 2.0, 3.0],
                            "pos_y_m": [0.1, 0.2, 0.3]})
    a, b = step.coils_of(defects)
    assert (a.coil_id, a.length_m, a.width_m, a.defects.tolist()) == ("a", 600.0, 1.2, [1])
    assert (b.coil_id, b.defects.tolist(), b.x.tolist(), b.y.tolist()) == (
        "b", [0, 2], [1.0, 3.0], [0.1, 0.3])
    for column, value in (("coil_length_m", 501.0), ("coil_width_m", np.nan)):
        broken = defects.copy()
        broken.loc[2, column] = value
        with pytest.raises(ValueError, match="coil b do not state one size"):
            step.coils_of(broken)


def test_a_configuration_that_cannot_plan_is_refused():
    for change, says in (({"splits": ("pool", contract.TEST_SPLIT)}, "no coil of the test is pla"),
                         ({"cut_cost": -1.0}, "a cut costs -1.0"),
                         ({"cut_cost": float("inf")}, "a cut costs inf"),
                         ({"grid": (0, 5)}, "two whole numbers, 1 or more"),
                         ({"grid": (5,)}, "two whole numbers, 1 or more"),
                         ({"policy": "best"}, "'best' is not one of the policies")):
        with pytest.raises(ValueError, match=says):
            dataclasses.replace(CONFIG, **change)
    with pytest.raises(TypeError):
        step.DecisionConfig()                       # the cost and the grid are to be chosen


def test_the_severity_model_is_registered_with_the_images_that_taught_it(looped, world, frames):
    from mlflow.tracking import MlflowClient

    taught = looped.store.query(f"SELECT * FROM {contract.MANIFEST_TABLE}"
                                f" WHERE model_name = '{SEVERITY}'")
    band = frames["layouts"]
    band = band[(band["layout_alpha"] == world.alpha) & band["in_scrap_band"].astype(bool)]
    assert sorted(taught["image_id"]) == sorted(set(world.ids("pool")) - set(band["image_id"]))
    assert set(taught["model_version"]) == {1}
    assert (taught["coil_id"] == taught["image_id"].map(world.coil_of)).all()
    client = MlflowClient()
    run = client.get_run(client.get_model_version(SEVERITY, "1").run_id)
    model = _model(looped)
    assert run.data.tags["severity_model_sha256"] == model.sha256
    assert run.data.tags["source_version"] == sim.SOURCE_VERSION         # drawn, not measured
    assert step.declared_versions(looped.store, SEVERITY) == {1}
    assert step.declared_versions(looped.store, "another") == set()
    again = regret.taught_model(truth.taught_images(frames, world.alpha))
    assert again.sha256 == model.sha256


# --- what the stored plans are worth --------------------------------------------------------------
@pytest.fixture(scope="module")
def values(looped, frames):
    """What the champion's plans are worth, by plan."""
    evaluation.value_plans(looped.store, frames, RUN)
    return looped.rows(VALUES).set_index("plan_id")


def test_a_plan_s_value_is_the_sum_that_its_pieces_give_under_the_rule(looped, frames, values):
    """Computed here from the stored pieces, without the optimiser: a piece is worth its area times
    the value of its worst defect's grade, on average over the rule's draws and for those drawn. A
    scrap band, which one coil in so many has, is centred on one of the coil's defects: the piece
    that it reaches is scrap. What falls under the grade that a piece was given is failing."""
    images = frames["images"].set_index("image_id")
    drawn = looped.store.query(f"SELECT * FROM {contract.SIM_IMAGES_TABLE}").set_index("image_id")
    worth = np.array(CONFIG.constraints.grade_values)
    thresholds = CONFIG.constraints.quality_thresholds
    defects = looped.rows(DEFECTS)
    named = images.loc[_images(defects)]
    chances = truth.grade_chances(named["class_name"], named["defect_area"], thresholds)
    severity = drawn.loc[_images(defects), "severity_true"].to_numpy()
    x = _obt(looped.store).loc[defects["segmentation_id"], "pos_x_m"].to_numpy(dtype=float)
    short, long = (length / 2 for length in sim.SCRAP_BAND_LENGTH_M)
    plans = looped.rows(PLANS).set_index("plan_id")
    for plan_id, pieces in looped.rows(PIECES).groupby("plan_id"):
        on_average = for_the_draw = -20.0 * plans.loc[plan_id, "n_cuts"]
        to_a_band = failing = 0.0
        of_coil = (defects["plan_id"] == plan_id).to_numpy()
        for piece in pieces.itertuples():
            mine = of_coil & (defects["piece_idx"] == piece.piece_idx).to_numpy()
            within = np.cumsum(chances[mine], axis=1).prod(axis=0)
            its = piece.area_m2 * np.dot(np.diff(within, prepend=0.0), worth)
            on_average += its
            for_the_draw += piece.area_m2 * worth[severity_grades(
                severity[mine].max(initial=0.0), thresholds)]
            hit = 0.0
            if mine.any():
                nearest = np.abs(x[mine][:, None] - x[of_coil]).min(axis=0)     # of each centre
                hit = np.clip((long - nearest) / (long - short), 0, 1).mean()
            to_a_band += sim.SCRAP_BAND_P * hit * (its - worth[-1] * piece.area_m2)
            if piece.grade != "scrap":
                kept = within[CONFIG.constraints.grade_names.index(piece.grade)]
                failing += piece.area_m2 * (1 - kept * (1 - sim.SCRAP_BAND_P * hit))
        mine = values.loc[plan_id]
        assert mine["value_without_band"] == pytest.approx(on_average)
        assert mine["value"] == pytest.approx(on_average - to_a_band)
        assert mine["drawn_value"] == pytest.approx(for_the_draw)
        assert mine["failing_area_m2"] == pytest.approx(failing)
    assert (values["value"] < values["value_without_band"]).all()              # a band costs


def test_the_oracle_plans_with_the_rule_s_chances_and_the_best_plan_with_its_draws(looped, frames,
                                                                                   values):
    found, constraints = step.defects_to_plan(looped.store, CONFIG.splits), CONFIG.constraints
    ids = _images(found)
    named = frames["images"].set_index("image_id").loc[ids]
    chances = truth.grade_chances(named["class_name"], named["defect_area"],
                                  constraints.quality_thresholds)
    drawn = looped.store.query(f"SELECT * FROM {contract.SIM_IMAGES_TABLE}").set_index("image_id")
    grades = severity_grades(drawn.loc[ids, "severity_true"].astype(float),
                             constraints.quality_thresholds)
    for coil in step.coils_of(found)[::10]:
        planner, real = coil.planner(constraints, CONFIG.grid), chances[coil.defects]
        [plan] = planning.plans(planner, real[None])
        worth = planner.expected_piece_values(plan, real)
        taken = worth - constraints.grade_values[-1] * planner.areas(plan)
        net = worth.sum() - 20.0 * n_cuts(plan)
        mine = values.loc[f"{RUN}-{coil.coil_id}"]
        assert mine["oracle_value_without_band"] == pytest.approx(net)
        assert mine["oracle_value"] == pytest.approx(
            net - sim.SCRAP_BAND_P * (taken * regret.band_hits(planner, plan, coil.x)).sum())
        real = grades[coil.defects]
        assert mine["best_drawn_value"] == pytest.approx(
            planner.value(planner.plans(real[None])[0], real))


def test_the_oracle_and_the_best_plan_are_worth_no_less(values):
    for mine, best in (("value_without_band", "oracle_value_without_band"),
                       ("drawn_value", "best_drawn_value")):
        assert (values[mine] <= values[best] + 1e-9).all() and (values[mine] < values[best]).any()
    assert values["failing_area_m2"].gt(0).any() and values["failing_area_m2"].ge(0).all()


def test_the_values_name_their_run_and_the_share_of_severities_covered(looped, frames, world,
                                                                       values):
    assert set(values["run_id"]) == {RUN}
    assert set(values["source_version"]) == {SOURCES}
    drawn = looped.store.query(f"SELECT * FROM {contract.SIM_IMAGES_TABLE}").set_index("image_id")
    defects = looped.rows(DEFECTS)
    rule = drawn.loc[_images(defects), "severity_rule"].to_numpy()
    covered = (defects["severity_lo"] <= rule) & (rule <= defects["severity_hi"])
    assert np.allclose(values["severities_covered"],
                       covered.groupby(defects["plan_id"]).mean().loc[values.index])
    means = evaluation.value_plans(looped.store, frames, RUN)              # valued again: the same
    pd.testing.assert_frame_equal(
        looped.rows(VALUES).set_index("plan_id").drop(columns="created_ts"),
        values.drop(columns="created_ts"))
    split = values["coil_id"].map({world.coil_of[i]: world.subset[i] for i in world.image_ids})
    assert sorted(means) == ["ab_slice", "pool"]
    for name, mine in values.groupby(split):
        assert means[name]["plans"] == len(mine)
        assert means[name]["value"] == pytest.approx(mine["value"].mean())
        assert means[name]["oracle_value"] == pytest.approx(mine["oracle_value"].mean())
        # the share is that of the split's defects, not the mean of its coils' shares
        share = covered[[world.subset[i] == name for i in _images(defects)]].mean()
        assert means[name]["severities_covered"] == pytest.approx(share)
        assert abs(share - mine["severities_covered"].mean()) > 1e-4


def test_plans_that_their_rows_do_not_make_are_not_valued(looped, frames, values):
    store = looped.store
    # P3's job plans on one severity a defect: its plans say nothing of how they were chosen
    store.db.execute(f"INSERT INTO {PLANS} (plan_id, run_id, config_json) VALUES ('p3', 'p3', '')")
    for run_id in ("nothing", "p3"):
        with pytest.raises(ValueError, match=f"has made no plan in the run '{run_id}'"):
            evaluation.value_plans(store, frames, run_id)
    store.db.execute(f"DELETE FROM {PLANS} WHERE plan_id = 'p3'")
    looped.decide("moved", **SMALL)
    last = looped.rows(PLANS, "moved").sort_values("n_pieces").iloc[-1]["plan_id"]
    for change in (f"UPDATE {PIECES} SET x1_m = x1_m + 1.0 WHERE plan_id = '{last}'"
                   f" AND piece_idx = 0",
                   f"DELETE FROM {PIECES} WHERE plan_id = '{last}'"):
        store.db.execute(change)
        with pytest.raises(ValueError, match=f"pieces of the plan {last} are not those"):
            evaluation.value_plans(store, frames, "moved")
    store.db.execute(f"DELETE FROM {DEFECTS} WHERE plan_id = '{last}'")
    with pytest.raises(ValueError, match="have lost their defects"):
        evaluation.value_plans(store, frames, "moved")
    assert looped.rows(VALUES, "moved").empty
    looped.forget("moved")


def test_an_older_plans_table_gets_the_columns_and_keeps_its_plans(looped, frames, values):
    """The step runs on a store whose plans were written before it existed."""
    store = looped.store
    store.db.execute(f"ALTER TABLE {PIECES} DROP COLUMN grade_chance")
    looped.decide("older", **SMALL)
    assert store.columns(PIECES)[-1] == "grade_chance"
    assert set(store.columns(PIECES)) == {name for name, _ in table_columns(PIECES)}
    assert looped.rows(PIECES, "older")["grade_chance"].notna().all()
    assert looped.rows(PIECES)["grade_chance"].isna().all()
    looped.forget("older")
    looped.decide(RUN)                                              # writes its chances again
    assert looped.rows(PIECES)["grade_chance"].notna().all()
    # the plans were made again: what they are worth is to be found again too
    assert contract.violations(store) == [
        f"plans: {len(values)} value(s) are older than their plan"]
    evaluation.value_plans(store, frames, RUN)
    assert contract.violations(store) == []
