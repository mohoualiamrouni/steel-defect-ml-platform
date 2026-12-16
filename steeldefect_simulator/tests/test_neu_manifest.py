"""The committed NEU-DET manifest: it reads back as recorded, keeps the rules of
SIMULATOR.md, holds the code's parameters, departs from the perception's split only by the
recorded swaps, and each of its layouts writes the contract rows it records (on any machine:
the layouts are stored, not drawn again).

The last test builds the manifest again from NEU-DET and its annotations, and compares the
bytes; it runs where the images, the annotation files and the pixel search's cache are."""
import json
import os
from pathlib import Path

import numpy as np
import pytest

from steeldefect_perception import protocol
from steeldefect_platform import contract
from steeldefect_platform.storage import SQLiteStore
from steeldefect_simulator import annotations, coils as sim, manifest, split

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.skipif(not (manifest.MANIFEST_DIR / manifest.MANIFEST_JSON).exists(),
                                reason="the NEU-DET manifest is not built yet")


@pytest.fixture(scope="module")
def neu():
    return manifest.read()


def test_it_reads_back_as_recorded_and_keeps_its_rules(neu):
    assert len(neu["images"]) == 1800
    assert manifest.check(neu, split.PER_SUBSET) == []
    assert neu["record"]["source_version"] == sim.SOURCE_VERSION
    near = neu["record"]["near_duplicates"]
    assert near["null_largest_peak"] < near["threshold"]
    assert near["lowest_peak_kept"] >= near["threshold"]
    assert near["pairs"] == len(neu["pairs"])
    assert (neu["pairs"]["peak_correlation"] >= near["threshold"]).all()


def test_its_parameters_are_the_code_s(neu):
    assert neu["record"]["parameters"] == json.loads(json.dumps(sim.parameters()))
    assert neu["record"]["seed"] == sim.SEED


def test_it_departs_from_the_perception_split_only_by_the_recorded_swaps(neu):
    images = neu["images"]
    # the order run_neu_p1p2.list_data reads: class folders, then file names, sorted
    order = sorted(range(len(images)), key=lambda k: tuple(images["file"][k].split("/")))
    classes = sorted(images["class_name"].unique())
    labels = np.array([classes.index(images["class_name"][k]) for k in order])
    before = split.perception_subsets(labels)
    after = images["subset"].to_numpy()[order]
    moved = {s["moved"] for s in neu["record"]["split"]["swaps"]}
    replaced = {s["replaced_by"] for s in neu["record"]["split"]["swaps"]}
    ids = images["image_id"].to_numpy()[order]
    changed = set(ids[before != after].tolist())
    assert changed == moved | replaced
    grouped = set(images.loc[images["near_duplicate_of"] != "", "image_id"])
    assert moved <= grouped and not (replaced & grouped)
    assert {split.FROM_PERCEPTION[k]: v for k, v in protocol.PER_CLASS.items()} \
        == split.PER_SUBSET


def test_each_layout_writes_the_rows_it_records(neu, tmp_path):
    for alpha in sim.ALPHAS:
        store = SQLiteStore(tmp_path / f"{alpha:g}")
        try:
            sim.write_store(store, manifest.store_rows(neu, alpha))
            assert contract.violations(store) == []
            assert contract.checksums(store) == neu["record"]["contract"][f"{alpha:g}"]
        finally:
            store.close()


def test_no_image_or_uri_tells_the_class(neu):
    names = "|".join(sim.BASE_SEVERITY)
    assert not neu["images"]["image_id"].str.contains(names).any()
    assert neu["images"]["sha256"].str.fullmatch(r"[0-9a-f]{64}").all()


def _rebuild_inputs():
    import run_neu_p1p2 as neu_script

    cache = ROOT / "steeldefect_simulator" / "outputs"
    ready = (Path(neu_script.NEU_ROOT).is_dir() and (cache / "neu_pair_search.npy").exists()
             and (cache / "neu_pair_null.npy").exists())
    try:
        annotations.annotation_index(annotations.annotations_dir())
    except (FileNotFoundError, ValueError):
        ready = False
    return ready


@pytest.mark.skipif(not _rebuild_inputs(),
                    reason="NEU-DET, its annotation files or the pixel search's cache are absent")
def test_building_it_again_from_neu_det_gives_the_same_bytes(neu):
    import run_simulator_neu

    frames, info, _ = run_simulator_neu.build()
    for key, name in (("images", manifest.IMAGES_CSV), ("coils", manifest.COILS_CSV),
                      ("layouts", manifest.LAYOUTS_CSV), ("pairs", manifest.PAIRS_CSV)):
        assert manifest.csv_bytes(frames[key]) == (manifest.MANIFEST_DIR / name).read_bytes()
    assert info["contract"] == neu["record"]["contract"]
    assert os.path.exists(manifest.MANIFEST_DIR / manifest.MANIFEST_JSON)
