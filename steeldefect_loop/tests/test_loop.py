"""The loop end to end on the CI's world: the manifest's split, near-duplicate groups and
simulated coils, with synthetic vectors in place of DINOv2's (``steeldefect_loop.ci_embeddings``),
on SQLite and a local MLflow registry. It tests the plumbing and the contract, not a model."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("mlflow")

from steeldefect_loop import champion, ci_embeddings, loop, selection, training  # noqa: E402
from steeldefect_loop import world as world_module  # noqa: E402
from steeldefect_loop.oracle import Oracle  # noqa: E402
from steeldefect_loop.scoring import segmentation_id  # noqa: E402
from steeldefect_platform import contract  # noqa: E402
from steeldefect_platform.mlflow_registry import alias_version, promote_if_champion  # noqa: E402
from steeldefect_platform.obt_schema import OBT_TABLE  # noqa: E402
from steeldefect_platform.storage import SQLiteStore  # noqa: E402
from steeldefect_simulator import coils as sim  # noqa: E402
from steeldefect_simulator import manifest  # noqa: E402

pytestmark = pytest.mark.e2e
PACKAGE = Path(__file__).resolve().parents[1]
CYCLES, BATCH = 2, 100
MODEL = ci_embeddings.CI_MODEL
#: 6 labels, then 106 at cycle 1: the challenger is right on about 98% of the slice against
#: the champion's 47%, and the gate promotes it, its weakest class far from the margin.
CONFIG = loop.LoopConfig(strategy="typiclust", seed=0, cycles=CYCLES, batch=BATCH,
                         model_name=MODEL)
CANDIDATES = "steeldefect.al_candidates"


@pytest.fixture(scope="module")
def frames():
    return manifest.read()


@pytest.fixture(scope="module")
def world(frames):
    return world_module.from_manifest(frames, ci_embeddings.synthetic_vectors(frames),
                                      ci_embeddings.CI_BACKBONE, ci_embeddings.CI_SOURCE)


@pytest.fixture(scope="module")
def oracle(frames):
    return Oracle.from_manifest(frames)


def _run(folder, frames, world, oracle, config):
    store = SQLiteStore(folder / "store")
    try:
        manifest.write_layout(store, frames, world.alpha)
        with loop.local_registry(folder / "registry") as experiment_id:
            summary = loop.run(store, world, oracle, config, experiment_id)
            summary["alias"] = alias_version(config.model_name)
    except BaseException:
        store.close()
        raise
    return store, summary


@pytest.fixture(scope="module")
def run(tmp_path_factory, frames, world, oracle):
    folder, asked, typiclust = tmp_path_factory.mktemp("loop"), [], selection.typiclust

    def recorded(X, labeled, *rest):
        asked.append((X, labeled, rest))
        return typiclust(X, labeled, *rest)

    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(selection, "typiclust", recorded)
        store, summary = _run(folder, frames, world, oracle, CONFIG)
    summary["folder"], summary["asked"] = folder, asked
    yield store, summary
    store.close()


def _labels(store):
    return store.query(f"SELECT image_id, al_cycle, label FROM {contract.LABELS_TABLE}")


def test_the_run_keeps_the_contract(run, frames):
    store, summary = run
    assert contract.violations(store) == []
    assert [c["cycle"] for c in summary["cycles"]] == list(range(CYCLES + 1))
    # the layout's own tables are those the manifest records, untouched by the loop
    recorded = frames["record"]["contract"][f"{world_module.LAYOUT_ALPHA:g}"]
    found = contract.checksums(store, tuple(recorded))     # and the store's embeddings
    assert {t: v for t, v in found.items() if t in recorded} == recorded


def test_each_cycle_labels_its_batch_of_pool_images(run, world, frames):
    store, summary = run
    labels = _labels(store)
    assert labels.groupby("al_cycle").size().to_dict() == {0: 6, **{c: BATCH for c in
                                                                  range(1, CYCLES + 1)}}
    assert {world.subset[i] for i in labels["image_id"]} == {"pool"}
    first = labels.loc[labels["al_cycle"] == 0, "image_id"]
    truth = frames["images"].set_index("image_id")["class_name"]
    assert sorted(truth[first]) == sorted(world.class_names)   # one image of each class
    assert [c["labels"] for c in summary["cycles"]] == [6 + BATCH * c for c in range(CYCLES + 1)]
    assert summary["labels"] == 6 + BATCH * CYCLES


def test_the_strategy_is_handed_the_whole_pool_and_its_labels(run, world):
    """What H6's TypiClust arm was handed: the pool's vectors in the order of the ids, the
    images labeled before the cycle, the batch, the seed and the cycle."""
    store, summary = run
    pool, cycle_of = world.ids("pool"), _labels(store).set_index("image_id")["al_cycle"]
    assert [rest for _, _, rest in summary["asked"]] == [(BATCH, CONFIG.seed, c)
                                                         for c in range(1, CYCLES + 1)]
    for X, labeled, (_, _, cycle) in summary["asked"]:
        assert (X == world.vectors[world.rows_of(pool)]).all()
        assert labeled.tolist() == [cycle_of.get(i, CYCLES + 1) < cycle for i in pool]


def test_each_head_is_registered_with_its_training_images(run, world):
    store, summary = run
    labels = _labels(store)
    manifests = store.query(f"SELECT * FROM {contract.MANIFEST_TABLE}")
    assert set(manifests["model_name"]) == {MODEL}
    for record in summary["cycles"]:
        mine = manifests[manifests["model_version"] == record["challenger"]]
        expected = labels.loc[labels["al_cycle"] <= record["cycle"], "image_id"]
        assert sorted(mine["image_id"]) == sorted(expected)
        assert (mine["coil_id"] == mine["image_id"].map(world.coil_of)).all()
    assert contract.leakage_violations(store) == []


def test_each_challenger_gets_one_decision_on_the_frozen_slice(run, world):
    store, summary = run
    decisions = store.query(f"SELECT * FROM {contract.DECISIONS_TABLE} WHERE event = 'decision'")
    assert sorted(decisions["eval_dataset_id"]) == [f"{summary['run_id']}-c{c}"
                                                    for c in range(1, CYCLES + 1)]
    slices = store.query(f"SELECT * FROM {contract.SLICES_TABLE}")
    for record in summary["cycles"][1:]:
        rows = slices[slices["eval_dataset_id"] == f"{summary['run_id']}-c{record['cycle']}"]
        assert sorted(rows["image_id"]) == sorted(world.scored)
        assert set(rows["model_a_version"]) == {record["champion_before"]}
        assert set(rows["model_b_version"]) == {record["challenger"]}
        decided = decisions[decisions["model_b_version"] == record["challenger"]].iloc[0]
        assert (decided["decision"], decided["conclusion"]) == (record["decision"],
                                                                 record["conclusion"])
        failing = decided["failing_criteria"]
        assert record["failing_criteria"] == (None if pd.isna(failing) else failing)
        assert decided["n_images"] == len(world.scored)
        job = json.loads(decided["job_json"])          # the gate's file, from the checkout
        assert job["config_path"] == "steeldefect_loop/gate_ci.yaml"


def test_the_gate_promotes_and_the_champion_moves_only_by_the_gate_and_the_first_move(run):
    store, summary = run
    first = summary["cycles"][1]
    assert first["decision"] == "promote_B" and first["promoted"]
    assert first["champion"] == first["challenger"] == 2
    moves = store.query(f"SELECT * FROM {contract.CHAMPION_MOVES_TABLE}")
    assert moves[["kind", "requested_version", "status"]].values.tolist() == [
        [champion.FIRST_CHAMPION, 1, champion.APPLIED]]
    promotions = store.query(f"SELECT model_b_version, promotion_status FROM "
                             f"{contract.DECISIONS_TABLE} WHERE event = 'promotion'")
    promoted = [c["challenger"] for c in summary["cycles"][1:] if c["promoted"]]
    assert sorted(promotions["model_b_version"]) == promoted
    assert set(promotions["promotion_status"]) == {"applied"}
    assert summary["champion"] == summary["alias"] == promoted[-1]
    for before, after in zip(summary["cycles"][1:], summary["cycles"][2:]):
        assert after["champion_before"] == before["champion"]


def test_the_obt_holds_the_vectors_and_the_last_champion_s_predictions(run, world):
    store, summary = run
    obt = store.query(f"SELECT * FROM {OBT_TABLE}").set_index("image_id")
    assert len(obt) == len(world.image_ids)
    scored = [i for i in world.image_ids if world.subset[i] in CONFIG.scored]
    champion_uri = f"models:/{MODEL}/{summary['champion']}"
    assert summary["champion"] != 1                        # a promoted head, not the first
    assert set(obt.loc[scored, "classifier_model_version"]) == {champion_uri}
    assert set(obt.loc[scored, "defect_type"]) <= set(world.class_names)
    assert obt.loc[scored, "steeldefect_class_conf"].between(0, 1).all()
    assert obt.loc[world.ids("test"), "classifier_model_version"].isna().all()
    labels = _labels(store).set_index("image_id")["al_cycle"]
    assert sorted(obt.index[obt["is_labeled"] == 1]) == sorted(labels.index)
    assert (obt.loc[labels.index, "al_cycle"] == labels).all()
    assert obt.loc[obt["is_labeled"] == 0, "al_cycle"].isna().all()
    times = obt.assign(coil=obt["coil_id"]).sort_values("coil")
    by_coil = times.groupby("coil")["event_ts"].agg(["min", "max"]).sort_index()
    assert (by_coil["max"].shift(1).dropna() < by_coil["min"].iloc[1:]).all()   # coil order
    # every vector is still the one written at the start
    ids, vectors, uri = store.read_embeddings(model_uri=world.backbone_uri)
    assert uri == ci_embeddings.CI_BACKBONE
    assert sorted(ids) == sorted(segmentation_id(i) for i in world.image_ids)
    order = world.rows_of([i[: -len("-s0")] for i in ids])
    assert (vectors == world.vectors[order]).all()


def test_each_registered_head_records_its_run_its_code_and_its_configuration(run):
    import mlflow

    _, summary = run
    with loop.local_registry(summary["folder"] / "registry") as experiment_id:
        runs = mlflow.search_runs(experiment_ids=[experiment_id])
    assert len(runs) == CYCLES + 1
    assert set(runs["tags.loop_run_id"]) == {summary["run_id"]}
    assert sorted(runs["tags.loop_cycle"].astype(int)) == list(range(CYCLES + 1))
    assert runs["tags.git_sha"].str.fullmatch(r"[0-9a-f]{40}(\+dirty)?|unknown").all()
    settings = json.loads(runs["tags.loop_config"].iloc[0])
    assert (settings["gate_config"], settings["seed"], settings["batch"]) == (
        "gate_ci.yaml", 0, BATCH)                  # the file's name: no path of this machine


def test_each_pick_is_recorded_with_its_typicality(run):
    store, _ = run
    picks = store.query(f"SELECT * FROM {CANDIDATES}")
    assert picks.groupby("al_cycle").size().to_dict() == {c: BATCH for c in range(1, CYCLES + 1)}
    assert set(picks["strategy"]) == {"typiclust"} and picks["selected"].astype(bool).all()
    assert (picks["score_total"] > 0).all()
    for _, ranks in picks.groupby("al_cycle")["rank"]:
        assert sorted(ranks) == list(range(BATCH))
    labels = _labels(store)
    assert sorted(picks["image_id"]) == sorted(labels.loc[labels["al_cycle"] > 0, "image_id"])


def test_the_same_seed_gives_the_same_checksums(run, tmp_path, frames, world, oracle):
    store, _ = run
    again, _ = _run(tmp_path, frames, world, oracle, CONFIG)
    tables = (*contract.CHECKSUM_TABLES, CANDIDATES)
    try:
        assert contract.checksums(again, tables) == contract.checksums(store, tables)
    finally:
        again.close()


def test_a_rollback_goes_back_to_a_former_champion_and_is_checked(tmp_path, frames, world,
                                                                    oracle):
    config = loop.LoopConfig(strategy="random", seed=1, batch=300, cycles=2, model_name=MODEL,
                             run_id="loop-rollback")
    store = SQLiteStore(tmp_path / "store")
    try:
        manifest.write_layout(store, frames, world.alpha)
        with loop.local_registry(tmp_path / "registry") as experiment_id:
            run = loop.Loop(store, world, oracle, config, experiment_id)
            run.start()
            first = run.cycle(1)
            assert first["promoted"] and first["champion"] == 2   # 306 labels against 6
            for target in (2, 7):        # the champion itself; a version that never held it
                with pytest.raises(loop.Refused):
                    run.rollback(target, "refused before anything is written")
            moved = run.rollback(1, "scripted: v2 misbehaves on the line")
            assert alias_version(MODEL) == 1 and run.champion == 1
            assert (moved["champion_before"], moved["champion_after"], moved["status"]) == (
                2, 1, champion.APPLIED)
            second = run.cycle(2)                  # the refusals left the run going
            assert second["champion_before"] == 1
            # Someone moves the alias outside the run, to a former champion: asked to roll
            # back to that very version, the run sees the move, records nothing, and stops.
            target = [v for v in run.champions if v != run.champion][0]
            promote_if_champion(MODEL, target, expected_champion=run.champion)
            with pytest.raises(RuntimeError, match="moved outside the run"):
                run.rollback(target, "after an outside move")
            with pytest.raises(RuntimeError, match="an earlier step failed"):
                run.cycle(3)
            fresh = SQLiteStore(tmp_path / "fresh")   # a registry per run, before any write
            try:
                manifest.write_layout(fresh, frames, world.alpha)
                with pytest.raises(ValueError, match="registry already holds"):
                    loop.Loop(fresh, world, oracle, config, experiment_id).start()
                assert not fresh.has_table(OBT_TABLE)
            finally:
                fresh.close()
        moves = store.query(f"SELECT kind, requested_version, status FROM "
                            f"{contract.CHAMPION_MOVES_TABLE} ORDER BY move_id")
        assert moves.values.tolist() == [[champion.FIRST_CHAMPION, 1, champion.APPLIED],
                                         [champion.ROLLBACK, 1, champion.APPLIED]]
        slices = store.query(f"SELECT DISTINCT model_a_version FROM {contract.SLICES_TABLE}"
                             f" WHERE eval_dataset_id = 'loop-rollback-c2'")
        assert slices["model_a_version"].tolist() == [1]
        assert contract.violations(store) == []
    finally:
        store.close()


def test_a_failed_step_ends_the_run(tmp_path, frames, world, oracle, monkeypatch):
    from steeldefect_loop import slices

    config = loop.LoopConfig(strategy="random", seed=2, batch=5, cycles=2, model_name=MODEL)
    store = SQLiteStore(tmp_path / "store")
    try:
        manifest.write_layout(store, frames, world.alpha)
        with loop.local_registry(tmp_path / "registry") as experiment_id:
            run = loop.Loop(store, world, oracle, config, experiment_id)
            run.start()
            with monkeypatch.context() as patched:
                patched.setattr(slices, "write_slice", _raises)
                with pytest.raises(OSError, match="disk full"):
                    run.cycle(1)
            with pytest.raises(RuntimeError, match="an earlier step failed .*disk full"):
                run.cycle(1)                       # its labels are in: not labeled twice
        assert _labels(store).groupby("al_cycle").size().to_dict() == {0: 6, 1: 5}
    finally:
        store.close()


def _raises(*args, **kwargs):
    raise OSError("disk full")


def test_a_cycle_refuses_a_champion_moved_outside_the_run(tmp_path, frames, world, oracle):
    config = loop.LoopConfig(strategy="random", seed=3, batch=5, cycles=2, model_name=MODEL)
    store = SQLiteStore(tmp_path / "store")
    try:
        manifest.write_layout(store, frames, world.alpha)
        with loop.local_registry(tmp_path / "registry") as experiment_id:
            run = loop.Loop(store, world, oracle, config, experiment_id)
            run.start()
            run.cycle(1)                                   # versions 1 and 2 exist now
            elsewhere = 1 if run.champion == 2 else 2
            promote_if_champion(MODEL, elsewhere, expected_champion=run.champion)
            with pytest.raises(RuntimeError, match="moved outside the run"):
                run.cycle(2)
        assert _labels(store)["al_cycle"].max() == 1       # refused before it labeled
    finally:
        store.close()


def test_a_run_needs_the_world_s_layout_and_a_store_of_its_own(tmp_path, frames, world, oracle):
    from steeldefect_loop import scoring

    empty, other, used = (SQLiteStore(tmp_path / n) for n in ("empty", "other", "used"))
    try:
        with pytest.raises(ValueError, match="layout first"):
            scoring.prepare(empty, world, "r")
        manifest.write_layout(other, frames, 0.1)                 # another layout's coils
        with pytest.raises(ValueError, match="not the world's"):
            scoring.prepare(other, world, "r")
        manifest.write_layout(used, frames, world.alpha)
        scoring.prepare(used, world, "r")
        with pytest.raises(ValueError, match="already holds rows of steeldefect.obt"):
            scoring.prepare(used, world, "r")
    finally:
        for s in (empty, other, used):
            s.close()


def test_a_scored_row_loses_the_severity_of_the_class_it_named(tmp_path, frames, world):
    from types import SimpleNamespace

    from steeldefect_loop import scoring

    head = SimpleNamespace(predict_proba=lambda X: np.eye(6)[np.full(len(X), 2)])
    store = SQLiteStore(tmp_path / "store")
    try:
        manifest.write_layout(store, frames, world.alpha)
        scoring.prepare(store, world, "r")
        store.db.execute(f"UPDATE {OBT_TABLE} SET severity = 0.5, severity_lo = 0.4,"
                         f" severity_hi = 0.6, severity_model_version = 'models:/severity/1'")
        scored = world.ids("ab_slice")
        scoring.score(store, world, head, "models:/head/2", scored, {})
        obt = store.query(f"SELECT * FROM {OBT_TABLE}").set_index("image_id")
    finally:
        store.close()
    assert set(obt.loc[scored, "defect_type"]) == {world.class_names[2]}
    severity = obt[list(scoring.OF_THE_CLASS)]
    assert severity.loc[scored].isna().all(axis=None)
    assert severity.drop(index=scored).notna().all(axis=None)          # the rows not scored


def test_a_run_refuses_a_store_that_holds_labels(tmp_path, frames, world, oracle):
    store = SQLiteStore(tmp_path / "store")
    try:
        manifest.write_layout(store, frames, world.alpha)
        oracle.label(store, oracle.initial_set(1, seed=9), 0, "an-earlier-run")
        with loop.local_registry(tmp_path / "registry") as experiment_id:
            with pytest.raises(ValueError, match="already holds labels"):
                loop.Loop(store, world, oracle, CONFIG, experiment_id).start()
        assert not store.has_table(OBT_TABLE)
    finally:
        store.close()


def test_a_head_is_trained_on_its_run_s_pool_labels_only(tmp_path, frames, world):
    store = SQLiteStore(tmp_path)
    try:
        manifest.write_layout(store, frames, world.alpha)
        store.create_table(contract.LABELS_TABLE)
        pool, test = world.ids("pool"), world.ids("test")
        row = {"al_cycle": 0, "label": 1, "label_name": "inclusion", "labeler": "t",
               "source_version": "ci-fixture"}
        store.append(contract.LABELS_TABLE, [{**row, "image_id": pool[0], "run_id": "mine"},
                                             {**row, "image_id": pool[1], "run_id": "other"}])
        assert training.acquired_labels(store, "mine", pool)[0] == [pool[0]]
        store.append(contract.LABELS_TABLE, [{**row, "image_id": test[0], "run_id": "mine"}])
        with pytest.raises(ValueError, match="not in the pool"):
            training.acquired_labels(store, "mine", pool)
    finally:
        store.close()


def test_the_registry_and_its_environment_are_put_back(tmp_path, monkeypatch):
    import mlflow

    monkeypatch.setenv("MLFLOW_REGISTRY_URI", "sqlite:///elsewhere-registry.db")
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    before = (mlflow.get_tracking_uri(), mlflow.get_registry_uri())
    with loop.local_registry(tmp_path / "registry"):
        local = f"sqlite:///{(tmp_path / 'registry' / 'mlflow.db').as_posix()}"
        assert mlflow.get_tracking_uri() == mlflow.get_registry_uri() == local
    assert os.environ["MLFLOW_REGISTRY_URI"] == "sqlite:///elsewhere-registry.db"
    assert "MLFLOW_TRACKING_URI" not in os.environ
    assert (mlflow.get_tracking_uri(), mlflow.get_registry_uri()) == before


def test_the_registry_s_folder_may_be_a_relative_path(tmp_path, monkeypatch):
    import mlflow

    monkeypatch.chdir(tmp_path)
    with loop.local_registry("here") as experiment_id:
        where = mlflow.get_experiment(experiment_id).artifact_location
    assert where == (tmp_path / "here" / "artifacts").resolve().as_uri()


def test_a_config_is_checked(world, oracle):
    with pytest.raises(ValueError, match="strategy"):
        loop.Loop(None, world, oracle, loop.LoopConfig(strategy="entropy"))
    with pytest.raises(ValueError, match="at least one image"):
        loop.Loop(None, world, oracle, loop.LoopConfig(batch=0))
    with pytest.raises(ValueError, match="the pool holds 1080"):
        loop.Loop(None, world, oracle, loop.LoopConfig(batch=300, cycles=4))
    renamed = Oracle({i: 0 for i in oracle.pool_ids | oracle.evaluation_ids},
                     ["a", "b", "c", "d", "e", "f"], oracle.pool_ids, oracle.evaluation_ids)
    with pytest.raises(ValueError, match="numbers the classes"):
        loop.Loop(None, world, renamed, CONFIG)


def test_the_taxonomy_is_the_simulator_s():
    assert world_module.NEU_CLASSES == tuple(sorted(sim.BASE_SEVERITY))


def test_the_world_reads_no_column_that_tells_a_class(frames, world):
    # Built from the columns it may read and nothing else, the world is the same.
    reduced = {
        "images": frames["images"][["image_id", "subset", "slice_image"]],
        "layouts": frames["layouts"][["layout_alpha", "image_id", "coil_id", "pos_x_m",
                                      "pos_y_m"]],
        "coils": frames["coils"][["layout_alpha", "coil_id", "length_m", "width_m"]],
    }
    vectors = dict(zip(world.image_ids, world.vectors))
    again = world_module.from_manifest(reduced, vectors, world.backbone_uri,
                                       world.source_version)
    for field in ("image_ids", "subset", "scored", "coil_of", "position", "coil_size",
                  "backbone_uri", "source_version", "class_names", "alpha", "campaigns"):
        assert getattr(again, field) == getattr(world, field), field
    assert (again.vectors == world.vectors).all()
