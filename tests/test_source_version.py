"""Every generator of synthetic data tags the rows it writes with the same source_version,
and no reader takes the tag for a feature.

The tag is how the repository keeps generated data apart from plant data, which would
carry another value. It used to be written by the OBT seeders and the P4 pools only: the
P1 images had it in their long-tail mode only, and the P2, P3 and flatness generators,
and the demo predictions of P1's A/B step, did not write it.
"""
import contextlib
import io
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import steeldefect_ssl
from datamining.data import generate_synthetic_coils as p3_generator
from datamining.pipeline.run_pipeline import morphology_columns
from defect_clustering.data import generate_synthetic_data as p2_generator
from defect_clustering.features.segmentation_features import BASE_FEATURE_NAMES
from flatness_clustering.data import generate_flatness_data as flatness_generator
from flatness_clustering.data.flatness_dataset import FlatnessDataset
from steeldefect_active_learning.data import generate_sample_data as p1_generator
from steeldefect_platform.obt_schema import SOURCE_SYNTHETIC

ROOT = Path(__file__).resolve().parents[1]


def _quiet(function, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


def _tagged(frame: pd.DataFrame) -> bool:
    return "source_version" in frame.columns and (frame["source_version"] == SOURCE_SYNTHETIC).all()


def test_every_generator_writes_the_platform_value():
    assert SOURCE_SYNTHETIC == "synthetic-cal-v1"
    for value in (p1_generator.SOURCE_VERSION, p2_generator.SOURCE_VERSION,
                  p3_generator.SOURCE_VERSION, flatness_generator.SOURCE_VERSION,
                  steeldefect_ssl.SOURCE_SYNTHETIC):
        assert value == SOURCE_SYNTHETIC


def test_no_tracked_script_writes_another_synthetic_tag():
    # The Databricks seeders of the OBT (databricks/notebooks/: nb_common.py, seed_notebook.py; the demo
    # notebooks) write the tag as a literal of their own.
    try:
        files = subprocess.run(["git", "-C", str(ROOT), "ls-files", "*.py"], capture_output=True,
                               text=True, check=True).stdout.split()
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    found = {}
    for name in files:
        for tag in re.findall(r"synthetic-cal-v\d+", (ROOT / name).read_text(encoding="utf-8")):
            found.setdefault(tag, set()).add(name)
    assert set(found) == {SOURCE_SYNTHETIC}, found
    assert {"databricks/notebooks/nb_common.py", "databricks/notebooks/seed_notebook.py",
            "steeldefect_platform/notebooks/00_demo_selfcontained.py"} <= found[SOURCE_SYNTHETIC]


@pytest.mark.parametrize("long_tail", [False, True])
def test_the_p1_images_are_tagged_in_both_modes(tmp_path, long_tail):
    # The balanced mode, the one the command line runs, wrote no tag.
    extra = (dict(prior=p1_generator.STEELDEFECT_CLASS_PRIOR, n_total=11, min_per_class=1)
             if long_tail else {})
    frame = _quiet(p1_generator.generate_dataset, output_dir=str(tmp_path), n_per_class=1,
                   image_size=p1_generator.MIN_IMAGE_SIZE, seed=0, **extra)
    assert _tagged(frame) and _tagged(pd.read_csv(tmp_path / "metadata.csv"))
    assert ("sampling_prior" in frame.columns) == long_tail


@pytest.fixture(scope="module")
def p1_images(tmp_path_factory):
    """Two P1 images per class: the smallest set that MixUp and copy-paste work on."""
    root = tmp_path_factory.mktemp("p1")
    _quiet(p1_generator.generate_dataset, output_dir=str(root), n_per_class=2,
           image_size=p1_generator.MIN_IMAGE_SIZE, seed=0)
    return root


def test_the_demo_predictions_are_tagged(p1_images, tmp_path):
    frame = _quiet(p1_generator.generate_demo_ab_data,
                   metadata_path=str(p1_images / "metadata.csv"),
                   output_path=str(tmp_path / "demo.csv"), seed=0)
    assert _tagged(frame) and _tagged(pd.read_csv(tmp_path / "demo.csv"))


def test_the_tracked_demo_predictions_are_tagged():
    # The copy that the A/B step and its tests read, generated in June 2026; the tag was
    # added to it without changing another value.
    frame = pd.read_csv(ROOT / "steeldefect_active_learning" / "data" / "demo_ab_predictions.csv")
    assert len(frame) == 1100 and _tagged(frame)


def test_augmented_images_carry_the_tag_of_their_sources(p1_images, tmp_path):
    frame = _quiet(p1_generator.generate_augmented_dataset, str(p1_images),
                   str(tmp_path / "tagged"), n_augmented_per_class=2, seed=0)
    assert (frame["aug_type"] != "original").sum() > 0 and _tagged(frame)


def test_augmented_images_of_untagged_sources_are_not_tagged(p1_images, tmp_path):
    # Images of another origin, real ones for instance, must not come out as synthetic.
    source = tmp_path / "untagged"
    source.mkdir()
    pd.read_csv(p1_images / "metadata.csv").drop(columns="source_version").to_csv(
        source / "metadata.csv", index=False)
    frame = _quiet(p1_generator.generate_augmented_dataset, str(source),
                   str(tmp_path / "out"), n_augmented_per_class=2, seed=0)
    augmented = frame[frame["aug_type"] != "original"]
    assert len(augmented) > 0 and augmented["source_version"].isna().all()


def test_each_augmented_image_is_tagged_from_its_own_sources(p1_images, tmp_path):
    # Scratches tagged as plant images, pits with no tag, the other classes synthetic.
    # A blend is generated data: it is synthetic when all its sources are, untagged
    # otherwise, and never a plant image.
    meta = pd.read_csv(p1_images / "metadata.csv")
    meta.loc[meta["class_name"] == "scratch", "source_version"] = "steeldefect-prod-test"
    meta.loc[meta["class_name"] == "pit", "source_version"] = np.nan
    source = tmp_path / "mixed"
    source.mkdir()
    meta.to_csv(source / "metadata.csv", index=False)
    frame = _quiet(p1_generator.generate_augmented_dataset, str(source),
                   str(tmp_path / "out"), n_augmented_per_class=2, seed=0)
    augmented = frame[frame["aug_type"] != "original"]
    other = augmented[~augmented["class_name"].isin(["scratch", "pit"])]
    assert len(other) > 0 and _tagged(other)
    assert augmented.loc[augmented["class_name"].isin(["scratch", "pit"]),
                         "source_version"].isna().all()
    assert not (augmented["source_version"] == "steeldefect-prod-test").any()


def test_the_p2_metadata_is_tagged(tmp_path):
    info = p2_generator.generate_synthetic_defect_data(
        output_dir=str(tmp_path), n_total=60, n_groups=2, cnn_dim=8, mask_size=32,
        random_state=0)
    assert _tagged(pd.read_csv(info["metadata_path"]))


def test_the_p3_tables_are_tagged_and_the_tag_is_no_descriptor(tmp_path):
    info = p3_generator.generate_synthetic_coils(output_dir=str(tmp_path), n_coils=2,
                                                 defects_per_coil_range=(2, 4), random_state=0)
    tables = {key: pd.read_csv(info[key]) for key in ("coils_csv", "defects_csv",
                                                      "requirements_csv")}
    assert all(_tagged(frame) for frame in tables.values())
    # The severity model reads every float column of defects.csv that is not metadata.
    assert sorted(morphology_columns(tables["defects_csv"])) == sorted(BASE_FEATURE_NAMES)


def test_the_tag_is_no_descriptor_even_as_a_float():
    # A table where the tag came back as a number (a misread file) still keeps it out.
    frame = pd.DataFrame({"coil_id": ["c"], "severity_gt": [0.5], "area": [3.0],
                          "source_version": [1.0]})
    assert morphology_columns(frame) == ["area"]


def test_the_flatness_metadata_is_tagged(tmp_path):
    frame = _quiet(flatness_generator.generate_flatness_dataset, output_dir=str(tmp_path),
                   n_per_class=1, width=40, length=300, seed=0)
    assert _tagged(frame) and _tagged(pd.read_csv(tmp_path / "metadata.csv"))


def test_the_flatness_profiles_keep_the_tag_without_their_metadata(tmp_path):
    # metadata.csv holds absolute paths, so a copied folder may come without it: the
    # metadata rebuilt from the profile files keeps the tag, and claims none for a
    # profile written before the tag was.
    _quiet(flatness_generator.generate_flatness_dataset, output_dir=str(tmp_path),
           n_per_class=1, width=40, length=300, seed=0)
    (tmp_path / "metadata.csv").unlink()
    assert _tagged(FlatnessDataset(str(tmp_path)).metadata)
    old = sorted(tmp_path.rglob("*.npz"))[0]
    with np.load(old) as data:
        arrays = {key: data[key] for key in data.files if key != "source_version"}
    np.savez_compressed(old, **arrays)
    rebuilt = FlatnessDataset(str(tmp_path)).metadata.set_index("filepath")["source_version"]
    assert rebuilt.isna().sum() == 1 and pd.isna(rebuilt[str(old.resolve())])
