"""The oracle gives out what an annotator would: pool labels once each, the slice's labels to
the gate, a class-stratified initial set; nothing of the test."""
import datetime as dt

import pytest

from steeldefect_loop.oracle import Oracle
from steeldefect_platform.contract import LABELS_TABLE, violations
from steeldefect_platform.storage import SQLiteStore
from steeldefect_simulator import manifest


@pytest.fixture(scope="module")
def frames():
    return manifest.read()


@pytest.fixture
def oracle(frames):
    return Oracle.from_manifest(frames)


def _subset(frames, name, scored=None):
    im = frames["images"]
    keep = im["subset"] == name
    if scored is not None:
        keep &= im["slice_image"].astype(bool) == scored
    return sorted(im.loc[keep, "image_id"])


def test_it_knows_the_pool_and_the_slice_s_scored_images_only(frames, oracle):
    assert oracle.class_names == ("crazing", "inclusion", "patches", "pitted_surface",
                                  "rolled-in_scale", "scratches")
    assert sorted(oracle.pool_ids) == _subset(frames, "pool")
    assert sorted(oracle.evaluation_ids) == _subset(frames, "ab_slice", scored=True)
    assert (len(oracle.pool_ids), len(oracle.evaluation_ids)) == (1080, 188)


def test_the_initial_set_has_its_count_of_each_class_and_follows_the_seed(frames, oracle):
    im = frames["images"].set_index("image_id")
    first = oracle.initial_set(2, seed=0)
    assert first == oracle.initial_set(2, seed=0) == sorted(first)
    assert set(first) <= oracle.pool_ids
    assert sorted(im.loc[first, "class_name"].value_counts().tolist()) == [2] * 6
    assert oracle.initial_set(2, seed=1) != first
    with pytest.raises(ValueError, match="at least one"):
        oracle.initial_set(0, seed=0)


def test_the_initial_set_is_drawn_among_the_images_inspected_so_far(frames, oracle):
    im = frames["images"].set_index("image_id")
    pool = _subset(frames, "pool")
    assert oracle.initial_set(2, seed=3, among=pool) == oracle.initial_set(2, seed=3)
    # the images of the A/B subset have been inspected too: none is in the initial set
    assert oracle.initial_set(2, 3, pool + _subset(frames, "ab_slice")) == oracle.initial_set(2, 3)
    of = {name: [i for i in pool if im.loc[i, "class_name"] == name] for name in
          oracle.class_names}
    seen = [*of["crazing"][:4], *of["patches"][:2], *of["scratches"][:9]]
    first = oracle.initial_set(2, seed=3, among=seen)
    assert set(first) <= set(seen)                       # a class not seen yet has no example
    assert im.loc[first, "class_name"].value_counts().to_dict() == {
        "crazing": 2, "patches": 2, "scratches": 2}
    with pytest.raises(ValueError, match="class patches has 2 images among those inspected so far"):
        oracle.initial_set(3, seed=3, among=seen)


def test_a_class_that_the_pool_lacks_stops_the_draw():
    """With the whole pool there, an empty class is an error, not a class still to come."""
    lacking = Oracle({"a": 0}, ("crazing", "inclusion"), ["a"], [])
    with pytest.raises(ValueError, match="class inclusion has 0 images in the pool"):
        lacking.initial_set(1, seed=0)
    assert lacking.initial_set(1, seed=0, among=["a"]) == ["a"]


def test_labels_are_written_once_with_their_cycle(tmp_path, frames, oracle):
    store = SQLiteStore(tmp_path)
    try:
        ids = oracle.initial_set(1, seed=0)
        now = dt.datetime(2026, 1, 1, tzinfo=dt.timezone.utc)
        assert oracle.label(store, ids, 0, "run-a", now=now) == 6
        rows = store.query(f"SELECT * FROM {LABELS_TABLE} ORDER BY image_id")
        names = frames["images"].set_index("image_id").loc[ids, "class_name"].tolist()
        assert rows["image_id"].tolist() == ids and rows["label_name"].tolist() == names
        assert rows["label"].tolist() == [oracle.class_names.index(n) for n in names]
        assert set(rows["al_cycle"]) == {0} and set(rows["labeler"]) == {"oracle-neu"}
        assert set(rows["source_version"]) == {"neu-det-v1"} and set(rows["run_id"]) == {"run-a"}
        with pytest.raises(ValueError, match="labeled before"):
            oracle.label(store, ids[:1], 1, "run-a")
        more = sorted(oracle.pool_ids - set(ids))[:3]
        assert oracle.label(store, more, 1, "run-a") == 3
        assert len(store.query(f"SELECT * FROM {LABELS_TABLE}")) == 9
    finally:
        store.close()


@pytest.mark.parametrize("subset, scored", [("test", None), ("ab_slice", True),
                                            ("ab_slice", False)])
def test_it_labels_pool_images_only(tmp_path, frames, oracle, subset, scored):
    store = SQLiteStore(tmp_path)
    try:
        image = _subset(frames, subset, scored)[0]
        with pytest.raises(ValueError, match="not in the pool"):
            oracle.label(store, [image], 0, "run-a")
        with pytest.raises(ValueError, match="twice"):
            oracle.label(store, [sorted(oracle.pool_ids)[0]] * 2, 0, "run-a")
        assert not store.has_table(LABELS_TABLE) or not len(
            store.query(f"SELECT * FROM {LABELS_TABLE}"))
    finally:
        store.close()


def test_the_gate_gets_the_slice_s_labels_and_nothing_else(frames, oracle):
    scored = _subset(frames, "ab_slice", scored=True)
    labels = oracle.evaluation_labels(scored[:5])
    im = frames["images"].set_index("image_id")
    assert [oracle.class_names[labels[i]] for i in scored[:5]] == \
        im.loc[scored[:5], "class_name"].tolist()
    for other in (_subset(frames, "test")[0], _subset(frames, "ab_slice", scored=False)[0],
                  sorted(oracle.pool_ids)[0]):
        with pytest.raises(ValueError, match="not scored images"):
            oracle.evaluation_labels([other])


def test_an_oracle_refuses_inconsistent_inputs():
    with pytest.raises(ValueError, match="both in the pool"):
        Oracle({"a": 0}, ["x"], ["a"], ["a"])
    with pytest.raises(ValueError, match="no label"):
        Oracle({"a": 0}, ["x"], ["a", "b"], [])
    with pytest.raises(ValueError, match="outside"):
        Oracle({"a": 3}, ["x"], ["a"], [])


def test_labels_keep_the_contract(tmp_path, frames, oracle):
    store = SQLiteStore(tmp_path)
    try:
        manifest.write_layout(store, frames, 1.0)
        oracle.label(store, oracle.initial_set(1, seed=3), 0, "run-a")
        assert violations(store) == []
    finally:
        store.close()
