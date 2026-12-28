"""The loop's world when the pool comes in two simulated production campaigns, and what the store
holds before the second arrives. The numbers that docs/inspection-loop.md gives are asserted
here."""
from collections import Counter

import pytest

from steeldefect_loop import ci_embeddings, scoring
from steeldefect_loop.world import from_manifest, in_campaigns
from steeldefect_platform import contract
from steeldefect_platform.obt_schema import OBT_TABLE
from steeldefect_platform.storage import SQLiteStore
from steeldefect_simulator import manifest

FIRST, SECOND = ci_embeddings.CAMPAIGNS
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


def _campaigns(frames, plain, new_class=None):
    return in_campaigns(plain, *ci_embeddings.two_campaigns(frames, plain.alpha, new_class))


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
