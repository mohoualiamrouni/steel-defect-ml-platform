"""The committed NEU-DET manifest: it reads back as recorded, keeps the rules of
docs/simulator.md (Amendment 1), holds the code's parameters, and each of its layouts writes the
contract rows it records (on any machine: the layouts are stored, not drawn again).

The last test builds the manifest again from NEU-DET and its annotations, and compares the
bytes; it runs where the images, the annotation files and the pixel search's cache are."""
import json
import os
from pathlib import Path

import pytest

from steeldefect_platform import contract
from steeldefect_platform.storage import SQLiteStore
from steeldefect_simulator import annotations, coils as sim, linking, manifest, split

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.skipif(not (manifest.MANIFEST_DIR / manifest.MANIFEST_JSON).exists(),
                                reason="the NEU-DET manifest is not built yet")


@pytest.fixture(scope="module")
def neu():
    return manifest.read()


def test_it_reads_back_as_recorded_and_keeps_its_rules(neu):
    images = neu["images"]
    assert len(images) == 1800
    assert manifest.check(neu) == []
    assert neu["record"]["source_version"] == sim.SOURCE_VERSION
    near = neu["record"]["near_duplicates"]
    family_of = {s: f for f, members in linking.FAMILIES.items() for s in members}
    tau = neu["pairs"]["symmetry"].map(lambda s: near["tau"][family_of[s]])
    assert (neu["pairs"]["peak_correlation"] >= tau).all()
    assert not set(neu["pairs"]["symmetry"]) & set(linking.DECOYS)
    assert near["pairs"] == len(neu["pairs"][["image_id_a", "image_id_b"]].drop_duplicates())
    for family, table in near["fdr_tables"].items():
        row = next(r for r in table if r["threshold"] == near["tau"][family])
        assert row["fdr"] <= near["fdr_level"]
        below = [r for r in table if r["threshold"] < near["tau"][family]]
        assert all(r["fdr"] > near["fdr_level"] for r in below)
    counts = neu["record"]["split"]["counts"]
    for (subset, cls), n in images.groupby(["subset", "class_name"]).size().items():
        assert counts[subset][cls] == n


def test_its_parameters_are_the_code_s(neu):
    assert neu["record"]["parameters"] == json.loads(json.dumps(sim.parameters()))
    assert neu["record"]["seed"] == sim.SEED
    assert neu["record"]["split"]["seed"] == split.GROUP_SEED
    assert neu["record"]["split"]["targets_per_class"] == split.PER_SUBSET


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

    from steeldefect_simulator import neardup

    cache = ROOT / "steeldefect_simulator" / "outputs"
    names = [f"neu_pairs_{s}.npy" for s in neardup.SYMMETRIES]
    names += ["neu_pairs_surrogate_null.npy", "neu_overlap_calibration.npy"]
    ready = Path(neu_script.NEU_ROOT).is_dir() and all((cache / f).exists() for f in names)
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
