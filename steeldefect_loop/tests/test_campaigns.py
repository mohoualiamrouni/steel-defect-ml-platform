"""The loop when the pool comes in two simulated production campaigns: the second arrives at the
first cycle, the platform's drift check compares it with the first, and an alarm sends the cycle's
batch to it. On the CI's world, with synthetic vectors: the parts work together, and nothing is
said of what a check is worth on real images. The numbers that docs/inspection-loop.md gives are
asserted here."""
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import sklearn

pytest.importorskip("mlflow")

from steeldefect_loop import ci_embeddings, loop, scoring, selection  # noqa: E402
from steeldefect_loop.oracle import Oracle  # noqa: E402
from steeldefect_loop.world import from_manifest, in_campaigns  # noqa: E402
from steeldefect_platform import contract  # noqa: E402
from steeldefect_platform.obt_schema import OBT_TABLE  # noqa: E402
from steeldefect_platform.storage import SQLiteStore  # noqa: E402
from steeldefect_simulator import manifest  # noqa: E402

pytestmark = pytest.mark.e2e
LOCK = Path(__file__).resolve().parents[2] / "requirements-lock.txt"
FIRST, SECOND = ci_embeddings.CAMPAIGNS
#: What ``python -m steeldefect_loop FOLDER`` runs: four cycles of eleven images.
CONFIG = loop.LoopConfig(model_name=ci_embeddings.CI_MODEL)
DRIFT_TABLES = (contract.DRIFT_TABLE, contract.DRIFT_COILS_TABLE, contract.DRIFT_ROWS_TABLE)


@pytest.fixture(scope="module")
def frames():
    return manifest.read()


@pytest.fixture(scope="module")
def plain(frames):
    return from_manifest(frames, ci_embeddings.synthetic_vectors(frames),
                         ci_embeddings.CI_BACKBONE, ci_embeddings.CI_SOURCE)


@pytest.fixture(scope="module")
def class_of(frames):
    return dict(zip(frames["images"]["image_id"], frames["images"]["class_name"]))


@pytest.fixture(scope="module")
def oracle(frames):
    return Oracle.from_manifest(frames)


def _campaigns(frames, plain, new_class=None):
    return in_campaigns(plain, *ci_embeddings.two_campaigns(frames, plain.alpha, new_class))


def _run(folder, frames, world, oracle, config):
    """A whole run, with what its strategy was handed at each cycle: the rows and the labeled
    ones among them."""
    asked, typiclust = [], selection.typiclust
    where = {v.tobytes(): i for i, v in zip(world.image_ids, world.vectors)}

    def recorded(X, labeled, *rest):
        asked.append(([where[x.tobytes()] for x in X], labeled.tolist()))
        return typiclust(X, labeled, *rest)

    store = SQLiteStore(folder / "store")
    manifest.write_layout(store, frames, world.alpha)
    with pytest.MonkeyPatch.context() as patched, \
            loop.local_registry(folder / "registry") as experiment_id:
        patched.setattr(selection, "typiclust", recorded)
        summary = loop.run(store, world, oracle, config, experiment_id)
    return store, summary, asked


@pytest.fixture(scope="module")
def alarmed(tmp_path_factory, frames, plain, oracle):
    world = _campaigns(frames, plain, "scratches")
    store, summary, asked = _run(tmp_path_factory.mktemp("alarmed"), frames, world, oracle, CONFIG)
    yield world, store, summary, asked
    store.close()


def _labels(store):
    found = store.query(f"SELECT image_id, al_cycle FROM {contract.LABELS_TABLE}")
    return dict(zip(found["image_id"], found["al_cycle"]))


def _labels_of(labels, cycle):
    return [i for i, c in labels.items() if c == cycle]


# -- the campaigns ------------------------------------------------------------------------------

@pytest.mark.parametrize("new_class, coils", [("scratches", 22), ("patches", 8), (None, 22)])
def test_the_second_campaign_may_bring_a_class(frames, plain, class_of, new_class, coils):
    world = _campaigns(frames, plain, new_class)
    (_, first), (_, second) = world.campaigns
    assert (len(first), len(first) + len(second)) == (coils, 44) and not first & second
    assert {class_of[i] for i in world.of_campaign(FIRST)} == set(world.class_names) - {new_class}
    assert {class_of[i] for i in world.of_campaign(SECOND)} == set(world.class_names)
    # drawn, not taken in the order of the ids, and the same for the same seed
    again, other = (ci_embeddings.two_campaigns(frames, plain.alpha, new_class, seed)
                    for seed in (0, 1))
    assert (frozenset(again[0][1]), frozenset(again[1][1])) == (first, second)
    if coils == 22:
        assert set(other[0][1]) != first
        assert first != set(sorted(first | second)[:22])


def test_the_coils_are_not_alike_from_the_first_to_the_last(plain, class_of):
    """Why the campaigns are drawn: half of the coils, in their order, hold every image of a
    class."""
    early = sorted({plain.coil_of[i] for i in plain.ids("pool")})[:22]
    held = Counter(class_of[i] for i in plain.ids("pool") if plain.coil_of[i] in early)
    assert (held["scratches"], held["pitted_surface"]) == (180, 177)


def test_a_class_that_no_image_shows_cannot_appear(frames, plain):
    with pytest.raises(ValueError, match="no image of the manifest shows 'rust'"):
        ci_embeddings.two_campaigns(frames, plain.alpha, "rust")


def test_a_world_in_campaigns_is_inspected_in_two_parts(frames, plain):
    world = _campaigns(frames, plain, "scratches")
    assert plain.inspected_first() == list(plain.image_ids)
    assert {plain.campaign_of(i) for i in plain.image_ids} == {None}
    assert world.inspected_first() == sorted(world.of_campaign(FIRST) + world.ids("ab_slice"))
    assert sorted(world.of_campaign(FIRST) + world.of_campaign(SECOND)) == world.ids("pool")
    assert {world.campaign_of(i) for s in ("ab_slice", "test") for i in world.ids(s)} == {None}


def test_the_campaigns_are_checked(plain):
    pool = sorted({plain.coil_of[i] for i in plain.ids("pool")})
    other = plain.coil_of[plain.ids("ab_slice")[0]]
    a, b = pool[:20], pool[20:]
    assert in_campaigns(plain, ("sim-a", a), ("sim-b", b)).campaigns == (
        ("sim-a", frozenset(a)), ("sim-b", frozenset(b)))
    for names in (("sim-a", "sim-a"), ("a", "sim-b"), ("sim-a", "b")):
        with pytest.raises(ValueError, match="they are simulated"):
            in_campaigns(plain, (names[0], a), (names[1], b))
    for first, second, said in ((a, b[1:], "1 in none"), (a, [*b, a[0]], "1 in both"),
                                (a, [*b, other], "1 not of the pool")):
        with pytest.raises(ValueError, match=said):
            in_campaigns(plain, ("sim-a", first), ("sim-b", second))


def test_a_run_that_could_not_check_its_campaigns_is_refused_at_once(frames, plain, oracle):
    world = _campaigns(frames, plain)
    with pytest.raises(ValueError, match="arrives at the first cycle: the run has none"):
        loop.Loop(None, world, oracle, loop.LoopConfig(cycles=0))
    new = len(world.of_campaign(SECOND))
    with pytest.raises(ValueError, match=f"holds {new}"):
        loop.Loop(None, world, oracle, loop.LoopConfig(cycles=1, batch=new + 1))
    loop.Loop(None, world, oracle, loop.LoopConfig(cycles=1, batch=new))
    pool = sorted({plain.coil_of[i] for i in plain.ids("pool")})
    one, two = (in_campaigns(plain, ("sim-a", pool[:few]), ("sim-b", pool[few:]))
                for few in (1, 2))
    with pytest.raises(ValueError, match="refuses 1 coils against 43"):
        loop.Loop(None, one, oracle, loop.LoopConfig(cycles=1))
    loop.Loop(None, two, oracle, loop.LoopConfig(cycles=1))        # 946 splits: enough
    with pytest.raises(ValueError, match="no test image is inspected in campaigns"):
        loop.Loop(None, world, oracle, loop.LoopConfig(cycles=1, scored=("pool", "test")))
    with pytest.raises(ValueError, match="without surrounding spaces"):
        loop.Loop(None, in_campaigns(plain, ("sim-a", pool[:9]), ("sim-b ", pool[9:])), oracle)


@pytest.mark.parametrize("lacking, per_class, said", [
    (("scratches", "pitted_surface"), 1, r"4 labels, of 4 class\(es\)"),
    (("scratches", "pitted_surface"), 2, None), ((), 100, "among those inspected so far")])
def test_a_first_campaign_that_cannot_teach_a_head_is_refused_at_once(plain, oracle, class_of,
                                                                      lacking, per_class, said):
    held = {}
    for i in plain.ids("pool"):
        held.setdefault(plain.coil_of[i], set()).add(class_of[i])
    first = sorted(c for c, classes in held.items() if not classes & set(lacking))[:20]
    world = in_campaigns(plain, ("sim-a", first), ("sim-b", sorted(set(held) - set(first))))
    config = loop.LoopConfig(cycles=1, initial_per_class=per_class)
    if said is None:
        assert loop.Loop(None, world, oracle, config).labeled == {}
    else:
        with pytest.raises(ValueError, match=said):
            loop.Loop(None, world, oracle, config)


def test_a_first_campaign_of_one_class_is_refused_at_once(frames, plain, oracle):
    world = _campaigns(frames, plain)
    seen = set(world.of_campaign(FIRST))
    alike = Oracle({i: int(i not in seen) for i in plain.image_ids}, oracle.class_names,
                   oracle.pool_ids, oracle.evaluation_ids)
    with pytest.raises(ValueError, match=r"5 labels, of 1 class\(es\)"):
        loop.Loop(None, world, alike, loop.LoopConfig(cycles=1, initial_per_class=5))


# -- a run whose check alarms -------------------------------------------------------------------

def test_the_first_labels_are_of_the_first_campaign(alarmed, class_of):
    world, store, summary, _ = alarmed
    first = _labels_of(_labels(store), 0)
    assert sorted(class_of[i] for i in first) == sorted(set(world.class_names) - {"scratches"})
    assert {world.campaign_of(i) for i in first} == {FIRST}
    assert [c["labels"] for c in summary["cycles"]] == [5, 16, 27, 38, 49]


def test_the_alarm_sends_one_batch_to_the_new_campaign(alarmed, class_of):
    world, store, summary, asked = alarmed
    records, labels = summary["cycles"], _labels(store)
    assert records[1]["check"] == {"campaign": SECOND, "reference": FIRST, "p_value": 0.0025,
                                   "alarm": True}
    assert [c["cycle"] for c in records if "check" in c] == [1]
    # the new campaign alone: the strategy is not told of the labels of the first
    new = world.of_campaign(SECOND)
    assert asked[0] == (new, [False] * len(new)) and set(_labels_of(labels, 0)).isdisjoint(new)
    # one batch: the next cycle looks at the whole pool again
    assert asked[1] == (world.ids("pool"), [labels.get(i, 9) < 2 for i in world.ids("pool")])
    assert [len(rows) for rows, _ in asked[2:]] == [1080, 1080]
    picks = store.query(f"SELECT image_id, al_cycle, strategy FROM {scoring.CANDIDATES_TABLE}")
    assert picks.groupby("al_cycle")["strategy"].agg(set).to_dict() == {
        1: {"typiclust+alarm"}, 2: {"typiclust"}, 3: {"typiclust"}, 4: {"typiclust"}}
    batch = picks.loc[picks["al_cycle"] == 1, "image_id"].tolist()
    assert len(batch) == 11 and {world.campaign_of(i) for i in batch} == {SECOND}
    assert "scratches" in {class_of[i] for i in batch}


def test_the_numbers_that_the_page_gives_of_this_run(alarmed):
    """docs/inspection-loop.md, "Two production campaigns"."""
    _, store, summary, _ = alarmed
    rows = store.query(f"SELECT eval_dataset_id, label, label_name, pred_a, pred_b"
                       f" FROM {contract.SLICES_TABLE}")
    slices = [g for _, g in rows.groupby("eval_dataset_id")]
    champion, challenger = ([(g[p] == g["label"]).groupby(g["label_name"]).sum() for g in slices]
                            for p in ("pred_a", "pred_b"))
    shown = slices[3]["label_name"].value_counts()
    assert [len(g) for g in slices] == [188] * 4
    assert (shown["scratches"], shown["pitted_surface"]) == (17, 22)
    # the first head has no label of the class that appears: it never answers it
    code = slices[0].loc[slices[0]["label_name"] == "scratches", "label"].iloc[0]
    assert code not in set(slices[0]["pred_a"])
    assert challenger[3].sum() > champion[0].sum()
    # K-means and the head may move with their library: the page's counts are those of the lock
    if f"\nscikit-learn=={sklearn.__version__}\n" in LOCK.read_text(encoding="utf-8"):
        assert (champion[0].sum(), challenger[3].sum()) == (84, 174)
        assert (champion[3]["pitted_surface"], challenger[3]["pitted_surface"]) == (14, 10)
        assert [c["promoted"] for c in summary["cycles"]] == [None, False, False, False, False]
        assert summary["cycles"][4]["failing_criteria"] == "no_class_regression"


def test_the_store_says_which_campaign_each_row_is_of(alarmed):
    world, store, summary, _ = alarmed
    obt = store.query(f"SELECT image_id, campaign_id, classifier_model_version, run_id"
                      f" FROM {OBT_TABLE}")
    assert set(obt["run_id"]) == {summary["run_id"]}
    found = dict(zip(obt["image_id"], obt["campaign_id"].astype(object).where(
        obt["campaign_id"].notna(), None)))
    assert found == {i: world.campaign_of(i) for i in world.image_ids if world.subset[i] != "test"}
    assert obt["classifier_model_version"].notna().all()              # the last champion's
    ids, vectors, _ = store.read_embeddings(model_uri=world.backbone_uri)
    images = [i[: -len(scoring.SEGMENTATION_SUFFIX)] for i in ids]
    assert sorted(images) == sorted(found)
    assert (vectors == world.vectors[world.rows_of(images)]).all()


def test_the_check_is_the_platform_s_and_is_recorded(alarmed):
    world, store, summary, _ = alarmed
    checks = store.query(f"SELECT * FROM {contract.DRIFT_TABLE}")
    assert len(checks) == 1
    row = checks.iloc[0]
    assert (row["run_id"], row["reference_cohort"], row["cohort"]) == (summary["run_id"], FIRST,
                                                                       SECOND)
    assert (row["embedding_model_uri"], row["source_version"]) == (world.backbone_uri, "ci-fixture")
    assert (row["n_reference_coils"], row["n_current_coils"], bool(row["drift"])) == (22, 22, True)
    coils = store.query(f"SELECT coil_id, complete FROM {contract.DRIFT_COILS_TABLE}")
    assert len(coils) == 44 and coils["complete"].astype(bool).all()
    context = json.loads(row["job_json"])["context"]       # one campaign after the other
    assert context["reference"]["last_event_utc"] < context["current"]["first_event_utc"]
    assert contract.violations(store) == []


def test_the_check_is_the_one_that_the_task_would_make(alarmed, frames, tmp_path, monkeypatch):
    """The platform's task, on a store that holds the same two campaigns, records the same check
    under its own run id: neither the loop's seed nor its strategy weighs on it."""
    from steeldefect_platform import jobs

    world, store, _, _ = alarmed
    by_hand = SQLiteStore(tmp_path)
    try:
        manifest.write_layout(by_hand, frames, world.alpha)
        scoring.prepare(by_hand, world, "by-hand")
        scoring.inspect(by_hand, world, "by-hand", world.of_campaign(SECOND))
        monkeypatch.setattr(jobs, "_spark", lambda: by_hand)
        jobs.job_drift_monitor(FIRST, SECOND, "by-hand")
        columns = "p_value, value, n_reference, n_current, permutations, alpha, cohorts_sha256"
        [ours], [theirs] = (s.query(f"SELECT {columns} FROM {contract.DRIFT_TABLE}").to_dict(
            "records") for s in (store, by_hand))
        assert ours == theirs and (ours["permutations"], ours["alpha"]) == (1999, 0.05)
    finally:
        by_hand.close()


def _command(folder, capsys, *arguments):
    """The command's run in ``folder``: its summary, the JSON after the jobs' lines."""
    from steeldefect_loop.__main__ import main

    assert main([str(folder), *arguments]) == 0
    out = capsys.readouterr().out
    return json.loads(out[out.rindex("\n{\n") + 1:])


def test_the_command_gives_the_same_run(alarmed, tmp_path, capsys):
    from steeldefect_loop.__main__ import main

    _, store, summary, _ = alarmed
    folder = tmp_path / "again"
    assert _command(folder, capsys, "--campaigns", "scratches") == summary
    again = SQLiteStore(folder / "store")
    tables = (*contract.CHECKSUM_TABLES, scoring.CANDIDATES_TABLE, *DRIFT_TABLES)
    try:
        assert contract.checksums(again, tables) == contract.checksums(store, tables)
    finally:
        again.close()
    # refused before a file is written: the folder can be used again
    for arguments, said in ((("rust",), "invalid choice: 'rust'"),
                            (("scratches", "--cycles", "0"), "the run has none"),
                            (("scratches", "--cycles", "1", "--batch", "900"), "' holds 6")):
        with pytest.raises(SystemExit) as stopped:
            main([str(tmp_path / "other"), "--campaigns", *arguments])
        assert stopped.value.code == 2 and said in capsys.readouterr().err
        assert not (tmp_path / "other").exists()


def test_the_alarm_directs_the_uniform_draws_too(tmp_path, frames, plain, oracle):
    world = _campaigns(frames, plain, "scratches")
    config = loop.LoopConfig(strategy="random", cycles=1, batch=40,
                             model_name=ci_embeddings.CI_MODEL)
    store, _, _ = _run(tmp_path, frames, world, oracle, config)
    try:
        picks = store.query(f"SELECT image_id, strategy FROM {scoring.CANDIDATES_TABLE}")
        assert set(picks["strategy"]) == {"random+alarm"} and len(picks) == 40
        assert {world.campaign_of(i) for i in picks["image_id"]} == {SECOND}
    finally:
        store.close()


def test_the_registry_says_that_a_head_comes_from_a_run_in_campaigns(frames, plain, oracle):
    world = _campaigns(frames, plain, "patches")
    assert json.loads(loop.Loop(None, world, oracle)._tags["loop_campaigns"]) == {FIRST: 8,
                                                                                  SECOND: 36}
    assert "loop_campaigns" not in loop.Loop(None, plain, oracle)._tags


# -- a run whose check does not alarm -----------------------------------------------------------

def test_without_an_alarm_the_batch_is_picked_in_the_whole_pool(tmp_path, frames, plain, oracle):
    """The coils split at random: nothing sets the two campaigns apart."""
    world = _campaigns(frames, plain)
    config = loop.LoopConfig(cycles=1, model_name=ci_embeddings.CI_MODEL)
    store, summary, asked = _run(tmp_path, frames, world, oracle, config)
    try:
        check, labels = summary["cycles"][1]["check"], _labels(store)
        assert check["alarm"] is False and check["p_value"] == pytest.approx(0.287)
        assert asked == [(world.ids("pool"), [labels.get(i) == 0 for i in world.ids("pool")])]
        picks = store.query(f"SELECT strategy FROM {scoring.CANDIDATES_TABLE}")
        assert picks["strategy"].tolist() == ["typiclust"] * config.batch
    finally:
        store.close()


# -- a run that stops ---------------------------------------------------------------------------

def _stops(world, frames, oracle, folder, patch):
    """A run whose first cycle fails under ``patch(run)``, given with its store."""
    config = loop.LoopConfig(strategy="random", cycles=2, model_name=ci_embeddings.CI_MODEL)
    store = SQLiteStore(folder / "store")
    manifest.write_layout(store, frames, world.alpha)
    with loop.local_registry(folder / "registry") as experiment_id:
        run = loop.Loop(store, world, oracle, config, experiment_id)
        run.start()
        yield run
        patch(run)
        with pytest.raises((OSError, ValueError)) as failure:
            run.cycle(1)
        with pytest.raises(RuntimeError, match="an earlier step failed"):
            run.cycle(1)
    yield failure.value


def _count(store, table):
    return len(store.query(f"SELECT 1 AS one FROM {table}")) if store.has_table(table) else 0


def test_before_the_arrival_the_store_holds_the_first_campaign_alone(tmp_path, frames, plain,
                                                                     oracle):
    from steeldefect_decision import step

    world = _campaigns(frames, plain)

    def no_vectors(run):
        def fails(*args):
            raise OSError("disk full")
        run.store.write_embeddings = fails

    steps = _stops(world, frames, oracle, tmp_path, no_vectors)
    run = next(steps)
    try:
        rows = run.store.query(f"SELECT image_id FROM {OBT_TABLE}")["image_id"]
        ids, _, _ = run.store.read_embeddings(model_uri=world.backbone_uri)
        assert sorted(rows) == world.inspected_first()
        assert sorted(ids) == [scoring.segmentation_id(i) for i in world.inspected_first()]
        planned = set(step.defects_to_plan(run.store, ("pool",))["coil_id"])
        assert planned == set(world.campaigns[0][1])         # no plan of a coil not inspected
        # the rows of the second campaign are in, their vectors are not: no check, no label
        assert "disk full" in str(next(steps))
        assert _count(run.store, OBT_TABLE) == len(world.inspected_first()) + len(
            world.of_campaign(SECOND))
        assert _count(run.store, contract.DRIFT_TABLE) == 0
        assert set(_labels(run.store).values()) == {0}
    finally:
        run.store.close()


def test_a_check_that_the_job_refuses_ends_the_run(tmp_path, frames, plain, oracle):
    """Not checked is not "no alarm": the job's refusal is not one that the loop recovers from."""
    world = _campaigns(frames, plain)

    def checked_before(run):
        job = run._script(loop.DRIFT_JOB)
        row = {"run_id": "another", "cohort": SECOND, "reference_cohort": FIRST}
        job.ensure_tables(run.store)
        run.store.append(contract.DRIFT_TABLE, [row])

    steps = _stops(world, frames, oracle, tmp_path, checked_before)
    run = next(steps)
    try:
        refusal = next(steps)
        assert "already checked by run another" in str(refusal)
        assert type(refusal).__name__ == "Refused" and not isinstance(refusal, loop.Refused)
        assert set(_labels(run.store).values()) == {0}
        assert _count(run.store, scoring.CANDIDATES_TABLE) == 0
    finally:
        run.store.close()


@pytest.mark.parametrize("table", DRIFT_TABLES)
def test_a_run_needs_a_store_without_an_earlier_check(tmp_path, frames, plain, table):
    world = _campaigns(frames, plain)
    store = SQLiteStore(tmp_path)
    try:
        manifest.write_layout(store, frames, world.alpha)
        store.create_table(table)
        assert scoring.prepare(store, world, "r") == len(world.inspected_first())
        store.db.execute(f"DELETE FROM {OBT_TABLE}")
        store.append(table, [dict.fromkeys(contract.KEYS[table], "another")])
        with pytest.raises(ValueError, match=f"already holds rows of {table}"):
            scoring.prepare(store, world, "r")
    finally:
        store.close()


def test_the_vectors_tell_the_images_apart(plain):
    """What ``_run`` relies on to name the rows that the strategy was handed."""
    assert len(np.unique(plain.vectors, axis=0)) == len(plain.image_ids)
