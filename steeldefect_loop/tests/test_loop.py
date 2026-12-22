"""The loop end to end on the CI's world: the manifest's real split, groups and coils, with
synthetic vectors in place of DINOv2's (``steeldefect_loop.ci_embeddings``), on SQLite and a
local MLflow registry. It tests the plumbing and the contract, not a model."""
import json
import re
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("mlflow")

from steeldefect_loop import champion, ci_embeddings, loop  # noqa: E402
from steeldefect_loop import world as world_module  # noqa: E402
from steeldefect_loop.oracle import Oracle  # noqa: E402
from steeldefect_loop.scoring import segmentation_id  # noqa: E402
from steeldefect_platform import contract  # noqa: E402
from steeldefect_platform.mlflow_registry import alias_version  # noqa: E402
from steeldefect_platform.obt_schema import OBT_TABLE  # noqa: E402
from steeldefect_platform.storage import SQLiteStore  # noqa: E402
from steeldefect_simulator import coils as sim  # noqa: E402
from steeldefect_simulator import manifest  # noqa: E402

pytestmark = pytest.mark.e2e
PACKAGE = Path(__file__).resolve().parents[1]
CYCLES, BATCH = 2, 11
CONFIG = loop.LoopConfig(strategy="typiclust", seed=0, cycles=CYCLES, batch=BATCH)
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
    manifest.write_layout(store, frames, world.alpha)
    with loop.local_registry(folder / "registry") as experiment_id:
        summary = loop.run(store, world, oracle, config, experiment_id)
        summary["alias"] = alias_version(config.model_name)
    return store, summary


@pytest.fixture(scope="module")
def run(tmp_path_factory, frames, world, oracle):
    folder = tmp_path_factory.mktemp("loop")
    store, summary = _run(folder, frames, world, oracle, CONFIG)
    summary["folder"] = folder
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


def test_each_head_is_registered_with_its_training_images(run, world):
    store, summary = run
    labels = _labels(store)
    manifests = store.query(f"SELECT * FROM {contract.MANIFEST_TABLE}")
    assert set(manifests["model_name"]) == {CONFIG.model_name}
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


def test_the_champion_moves_only_by_the_gate_and_the_first_move(run):
    store, summary = run
    moves = store.query(f"SELECT * FROM {contract.CHAMPION_MOVES_TABLE}")
    assert moves[["kind", "requested_version", "applied"]].values.tolist() == [
        [champion.FIRST_CHAMPION, 1, 1]]
    promotions = store.query(f"SELECT model_b_version, promotion_status FROM "
                             f"{contract.DECISIONS_TABLE} WHERE event = 'promotion'")
    promoted = [c["challenger"] for c in summary["cycles"][1:] if c["promoted"]]
    assert sorted(promotions["model_b_version"]) == promoted
    assert set(promotions["promotion_status"]) <= {"applied"}
    assert summary["champion"] == summary["alias"] == (promoted[-1] if promoted else 1)
    for before, after in zip(summary["cycles"][1:], summary["cycles"][2:]):
        assert after["champion_before"] == before["champion"]


def test_the_obt_holds_the_vectors_and_the_champion_s_predictions(run, world):
    store, summary = run
    obt = store.query(f"SELECT * FROM {OBT_TABLE}").set_index("image_id")
    assert len(obt) == len(world.image_ids)
    scored = [i for i in world.image_ids if world.subset[i] in CONFIG.scored]
    champion_uri = f"models:/{CONFIG.model_name}/{summary['champion']}"
    assert set(obt.loc[scored, "classifier_model_version"]) == {champion_uri}
    assert set(obt.loc[scored, "defect_type"]) <= set(world.class_names)
    assert obt.loc[scored, "steeldefect_class_conf"].between(0, 1).all()
    assert obt.loc[world.ids("test"), "classifier_model_version"].isna().all()
    labels = _labels(store).set_index("image_id")["al_cycle"]
    assert sorted(obt.index[obt["is_labeled"] == 1]) == sorted(labels.index)
    assert (obt.loc[labels.index, "al_cycle"] == labels).all()
    assert obt.loc[obt["is_labeled"] == 0, "al_cycle"].isna().all()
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


def test_a_rollback_moves_the_champion_back_and_the_next_decision_compares_with_it(
        tmp_path, frames, world, oracle):
    config = loop.LoopConfig(strategy="random", seed=1, batch=60, cycles=2,
                             run_id="loop-rollback")
    store = SQLiteStore(tmp_path / "store")
    try:
        manifest.write_layout(store, frames, world.alpha)
        with loop.local_registry(tmp_path / "registry") as experiment_id:
            run = loop.Loop(store, world, oracle, config, experiment_id)
            run.start()
            first = run.cycle(1)
            assert first["promoted"] and first["champion"] == 2   # 66 labels against 6
            moved = run.rollback(1, "scripted: v2 misbehaves on the line")
            assert alias_version(config.model_name) == 1
            assert (moved["champion_before"], moved["champion_after"], moved["applied"]) == \
                (2, 1, True)
            second = run.cycle(2)
            assert second["champion_before"] == 1
            with pytest.raises(RuntimeError, match="refused"):
                champion.rollback(store, config.model_name, 2, expected_champion=99,
                                  reason="stale", run_id=run.run_id,
                                  source_version=world.source_version, sequence=9)
            # A registry per run: a fresh store, ready, is refused for this registry alone,
            # before anything is written to it.
            fresh = SQLiteStore(tmp_path / "fresh")
            try:
                manifest.write_layout(fresh, frames, world.alpha)
                with pytest.raises(ValueError, match="registry already holds"):
                    loop.Loop(fresh, world, oracle, config, experiment_id).start()
                assert not fresh.has_table(OBT_TABLE)
            finally:
                fresh.close()
        moves = store.query(f"SELECT kind, requested_version, applied FROM "
                            f"{contract.CHAMPION_MOVES_TABLE} ORDER BY move_id")
        assert moves.values.tolist() == [[champion.FIRST_CHAMPION, 1, 1],
                                         [champion.ROLLBACK, 1, 1], [champion.ROLLBACK, 2, 0]]
        slices = store.query(f"SELECT DISTINCT model_a_version FROM {contract.SLICES_TABLE}"
                             f" WHERE eval_dataset_id = 'loop-rollback-c2'")
        assert slices["model_a_version"].tolist() == [1]
        assert contract.violations(store) == []
    finally:
        store.close()


def test_a_run_needs_the_world_s_layout_and_a_store_of_its_own(tmp_path, frames, world, oracle):
    from steeldefect_loop import scoring

    empty = SQLiteStore(tmp_path / "empty")
    other = SQLiteStore(tmp_path / "other")
    used = SQLiteStore(tmp_path / "used")
    try:
        with pytest.raises(ValueError, match="layout first"):
            scoring.prepare(empty, world, "r")
        manifest.write_layout(other, frames, 0.1)                 # another layout's coils
        with pytest.raises(ValueError, match="not the world's"):
            scoring.prepare(other, world, "r")
        manifest.write_layout(used, frames, world.alpha)
        scoring.prepare(used, world, "r")
        with pytest.raises(ValueError, match="already holds defects"):
            scoring.prepare(used, world, "r")
    finally:
        for s in (empty, other, used):
            s.close()


def test_a_config_is_checked(world, oracle):
    with pytest.raises(ValueError, match="strategy"):
        loop.Loop(None, world, oracle, loop.LoopConfig(strategy="entropy"))
    with pytest.raises(ValueError, match="at least one image"):
        loop.Loop(None, world, oracle, loop.LoopConfig(batch=0))


def test_the_taxonomy_is_the_simulator_s():
    assert world_module.NEU_CLASSES == tuple(sorted(sim.BASE_SEVERITY))


def test_no_module_of_the_loop_but_the_oracle_reads_what_tells_a_class():
    # The CI's stand-in for the backbone draws its vectors from the classes: it is not the
    # loop's. The world reads ids, subsets, coils and positions only.
    tells = re.compile(r"\bclass_name\b|\[\s*[\"']file[\"']\s*\]|\bseverity_(rule|noise|outlier|"
                       r"true)\b|\bdefect_area\b|\bin_scrap_band\b")
    naming = sorted(p.name for p in PACKAGE.glob("*.py")
                    if tells.search(p.read_text(encoding="utf-8")))
    assert naming == ["ci_embeddings.py", "oracle.py"]
