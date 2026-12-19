"""The frozen manifest: built twice the same, read back only as written, checked, and turned
into contract rows that keep the five invariants on SQLite."""
import json

import numpy as np
import pandas as pd
import pytest

from steeldefect_platform import contract
from steeldefect_platform.storage import SQLiteStore
from steeldefect_simulator import coils as sim
from steeldefect_simulator import manifest, split
from steeldefect_simulator.tests.conftest import PER_CLASS


def _frames(dataset, seed=sim.SEED):
    labels, groups = dataset["labels"], dataset["groups"]
    subset, _ = split.group_split(labels, groups, PER_CLASS)
    frames = manifest.build(dataset["files"], dataset["digests"], dataset["class_names"],
                            dataset["boxes"], groups.tolist(), subset.tolist(), seed=seed)
    pairs = np.array([[0, 1], [120, 121]])
    frames["pairs"] = manifest.pairs_frame(dataset["files"], dataset["digests"], pairs,
                                           np.array([0.99, 1.0]), np.array([[3, -4], [0, 0]]),
                                           ["identity", "rot180"])
    return frames


def test_ids_are_ranks_of_the_digests_and_tell_nothing_of_the_class(dataset):
    ids = manifest.opaque_ids(dataset["files"], dataset["digests"])
    assert sorted(ids) == [f"neu-{k:04d}" for k in range(len(ids))]
    # the two identical files share a digest and get two ids, in the order of their names
    assert ids[120] != ids[121] and int(ids[121][4:]) == int(ids[120][4:]) + 1
    first_class = [i for i, c in zip(ids, dataset["class_names"]) if c == "crazing"]
    assert max(int(i[4:]) for i in first_class) > 100       # not the first 50 ranks


def test_a_manifest_is_built_the_same_twice_and_checks_clean(dataset, tmp_path):
    frames = _frames(dataset)
    assert manifest.check(frames, PER_CLASS) == []
    a = manifest.write(frames, {"seed": sim.SEED}, tmp_path / "a")
    b = manifest.write(_frames(dataset), {"seed": sim.SEED}, tmp_path / "b")
    assert a["files"] == b["files"]
    other = manifest.write(_frames(dataset, seed=1), {"seed": 1}, tmp_path / "c")
    assert other["files"][manifest.LAYOUTS_CSV] != a["files"][manifest.LAYOUTS_CSV]
    back = manifest.read(tmp_path / "a")
    assert back["record"]["seed"] == sim.SEED
    for key in ("images", "coils", "layouts", "pairs"):
        pd.testing.assert_frame_equal(back[key], frames[key], check_dtype=False)
    assert manifest.check(back, PER_CLASS) == []
    assert (tmp_path / "a" / manifest.IMAGES_CSV).read_bytes().count(b"\r") == 0


def test_a_hand_edited_manifest_is_refused(dataset, tmp_path):
    manifest.write(_frames(dataset), {}, tmp_path)
    path = tmp_path / manifest.LAYOUTS_CSV
    path.write_bytes(path.read_bytes().replace(b",False,", b",True,", 1))
    with pytest.raises(ValueError, match="digest"):
        manifest.read(tmp_path)


def test_groups_stay_together_and_the_gate_scores_one_image_per_ab_group(dataset):
    frames = _frames(dataset)
    images, coils_frame, layouts = frames["images"], frames["coils"], frames["layouts"]
    assert sorted(layouts["layout_alpha"].unique()) == list(sim.ALPHAS)
    # the fixture's groups: {0, 1, 7}, {60, 99}, {120, 121}, {122, 123}, {250, 251, 290}
    sizes = images.groupby("group").size()
    assert sorted(sizes[sizes > 1].tolist()) == [2, 2, 2, 3, 3]
    assert images.groupby("group")["subset"].nunique().max() == 1
    ab = images[images["subset"] == "ab_slice"]
    scored = ab[ab["slice_image"]]
    assert sorted(scored["group"]) == sorted(set(ab["group"]))
    assert not images.loc[images["subset"] != "ab_slice", "slice_image"].any()
    subset_of = dict(zip(images["image_id"], images["subset"]))
    group_of = dict(zip(images["image_id"], images["group"]))
    for alpha, lay in layouts.groupby("layout_alpha"):
        assert lay.assign(s=lay["image_id"].map(subset_of)).groupby("coil_id")["s"] \
            .nunique().max() == 1
        assert lay.assign(g=lay["image_id"].map(group_of)).groupby("g")["coil_id"] \
            .nunique().max() == 1
        here = coils_frame[coils_frame["layout_alpha"] == alpha]
        assert (here.groupby("subset").size().to_dict()
                == {"ab_slice": ab["group"].nunique(), "pool": 9, "test": 3})
    ab_layout = layouts[layouts["image_id"].map(subset_of) == "ab_slice"]
    first = ab_layout[ab_layout["layout_alpha"] == sim.ALPHAS[0]].drop(columns="layout_alpha")
    for _, g in ab_layout.groupby("layout_alpha"):
        assert g.drop(columns="layout_alpha").reset_index(drop=True).equals(
            first.reset_index(drop=True))


def _test_image_on_a_pool_coil(f):
    lay = f["layouts"]
    lay.loc[lay.index[lay["coil_id"] == "sim-test-0000"][0], "coil_id"] = "sim-pool-0000"


def _group_across_subsets(f):
    im = f["images"]
    k = im.index[im["group"].duplicated(keep=False)][0]
    im.loc[k, "subset"] = "test" if im.loc[k, "subset"] != "test" else "pool"


def _two_scored_images(f):
    im = f["images"]
    k = im.index[(im["subset"] == "ab_slice") & ~im["slice_image"]]
    if len(k):
        im.loc[k[0], "slice_image"] = True
    else:
        im.loc[im.index[im["subset"] == "pool"][0], "slice_image"] = True


def _severity_lowered(f):
    f["layouts"]["severity_true"] -= 0.5


def _off_the_coil(f):
    f["layouts"]["pos_x_m"] += 2000.0


def _group_on_two_coils(f):
    lay, im = f["layouts"], f["images"]
    grouped = im.loc[im["group"].duplicated(keep=False) & (im["subset"] == "pool"), "image_id"]
    k = lay.index[lay["image_id"] == grouped.iloc[0]][0]
    lay.loc[k, "coil_id"] = "sim-pool-0008" if lay.loc[k, "coil_id"] != "sim-pool-0008" \
        else "sim-pool-0007"


@pytest.mark.parametrize("mutate, message", [
    (_test_image_on_a_pool_coil, "two subsets"), (_group_across_subsets, "span two subsets"),
    (_two_scored_images, "scor"), (_severity_lowered, "lowered"),
    (_off_the_coil, "outside its coil"), (_group_on_two_coils, "on two coils"),
])
def test_check_finds_each_kind_of_fault(dataset, mutate, message):
    frames = _frames(dataset)
    mutate(frames)
    assert any(message in p for p in manifest.check(frames, PER_CLASS))


def test_a_stored_layout_keeps_the_contract_and_its_checksums(dataset, tmp_path):
    frames = _frames(dataset)
    n_coils = None
    digests = {}
    for name, alpha in (("a", 1.0), ("b", 1.0), ("c", 0.1)):
        store = SQLiteStore(tmp_path / name)
        counts = sim.write_store(store, manifest.store_rows(frames, alpha))
        assert counts[contract.IMAGES_TABLE] == len(dataset["files"])
        n_coils = counts[contract.COILS_TABLE]
        assert contract.violations(store) == []
        digests[name] = contract.checksums(store)
        store.close()
    assert n_coils == frames["coils"].query("layout_alpha == 0.1").shape[0]
    assert digests["a"] == digests["b"]
    assert digests["a"][contract.SIM_COILS_TABLE] != digests["c"][contract.SIM_COILS_TABLE]
    store = SQLiteStore(tmp_path / "a")
    images = store.query(f"SELECT * FROM {contract.IMAGES_TABLE}")
    sim_images = store.query(f"SELECT * FROM {contract.SIM_IMAGES_TABLE}")
    flat = store.query(f"SELECT * FROM {contract.SIM_FLATNESS_TABLE}")
    mix = store.query(f"SELECT class_mixture FROM {contract.SIM_COILS_TABLE}"
                      f" WHERE coil_id = 'sim-pool-0000'").iloc[0, 0]
    store.close()
    assert set(images["source_version"]) == {sim.SOURCE_VERSION}
    assert images["image_uri"].str.fullmatch(r"sha256:[0-9a-f]{64}").all()
    assert not images["image_id"].str.contains("|".join(sim.BASE_SEVERITY)).any()
    assert set(flat["source_version"]) == {sim.FLATNESS_SOURCE_VERSION}
    assert len(json.loads(mix)) == 6
    groups = dict(zip(frames["images"]["image_id"], frames["images"]["group"]))
    assert (sim_images["near_duplicate_group"] == sim_images["image_id"].map(groups)).all()


def test_the_contract_sees_a_simulated_image_on_the_wrong_coil(dataset, tmp_path):
    rows = manifest.store_rows(_frames(dataset), 1.0)
    first = rows[contract.SIM_IMAGES_TABLE][0]
    first["coil_id"] = "sim-test-0001" if first["coil_id"] != "sim-test-0001" else "sim-test-0002"
    store = SQLiteStore(tmp_path)
    sim.write_store(store, rows)
    problems = contract.violations(store)
    store.close()
    assert any("simulated image" in p for p in problems)


def test_a_layout_the_manifest_lacks_is_refused(dataset):
    with pytest.raises(ValueError, match="no layout"):
        manifest.store_rows(_frames(dataset), 2.0)
