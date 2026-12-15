"""The training reads the data it is pointed at, or the synthetic set generated with
the configured parameters; never data it made up."""
import json

import pandas as pd
import pytest

from defect_clustering.data import generate_synthetic_data
from defect_clustering.data.defect_dataset import DefectDataset
from defect_clustering.data.generate_synthetic_data import ensure_synthetic_data
from defect_clustering.tests.synthetic_set import small_config


def test_the_synthetic_set_is_generated_again_only_for_other_parameters(tmp_path):
    syn = tmp_path / "synthetic"
    config = small_config(syn)
    assert ensure_synthetic_data(config) is True
    assert ensure_synthetic_data(config) is False           # same parameters: reused
    first = pd.read_csv(syn / "metadata.csv")

    config.synthetic_n_total = 600
    assert ensure_synthetic_data(config) is True
    assert json.loads((syn / "generation_params.json").read_text())["n_total"] == 600
    assert len(pd.read_csv(syn / "metadata.csv")) > len(first)


def test_the_record_names_the_code_and_the_environment_that_drew_the_set(tmp_path):
    import numpy
    import platform

    syn = tmp_path / "synthetic"
    assert ensure_synthetic_data(small_config(syn)) is True
    record = json.loads((syn / "generation_params.json").read_text())
    assert record["source_version"] == "synthetic-cal-v1" and len(record["code"]) == 24
    environment = record["environment"]
    assert set(environment) == {"python", "platform", *generate_synthetic_data.DRAWING_MODULES}
    assert environment["numpy"] == numpy.__version__
    assert environment["python"] == platform.python_version()


def test_a_set_written_outside_the_pipeline_loses_its_record(tmp_path):
    # The command line writes into the same folder: the record of the set it replaces
    # would have made the next run reuse files of other parameters.
    syn = tmp_path / "synthetic"
    assert ensure_synthetic_data(small_config(syn)) is True
    generate_synthetic_data.generate_synthetic_defect_data(
        output_dir=str(syn), n_total=60, n_groups=2, cnn_dim=8, mask_size=32, random_state=0)
    assert not (syn / "generation_params.json").exists()
    assert ensure_synthetic_data(small_config(syn)) is True


@pytest.mark.parametrize("change", ["code_fingerprint", "drawing_environment"])
def test_other_code_or_versions_generate_the_set_again(tmp_path, monkeypatch, change):
    # A set drawn by other code, or by another NumPy, was reused as long as the
    # parameters matched.
    syn = tmp_path / "synthetic"
    config = small_config(syn)
    assert ensure_synthetic_data(config) is True
    monkeypatch.setattr(generate_synthetic_data, change, lambda *args: "other")
    assert ensure_synthetic_data(config) is True
    assert ensure_synthetic_data(config) is False


def test_other_data_is_never_replaced_by_the_synthetic_set(tmp_path):
    syn = tmp_path / "synthetic"
    with pytest.raises(FileNotFoundError):
        ensure_synthetic_data(small_config(syn, cnn_features_pickle=str(tmp_path / "real.pkl")))
    with pytest.raises(ValueError):
        ensure_synthetic_data(small_config(syn, metadata_csv=str(tmp_path / "labels.csv")))
    assert not syn.exists()


def test_missing_inputs_are_errors(small_synthetic_set, tmp_path):
    syn = small_synthetic_set
    with pytest.raises(FileNotFoundError):
        DefectDataset(small_config(syn, cnn_features_pickle=str(tmp_path / "x.pkl"))).load()
    with pytest.raises(FileNotFoundError):
        DefectDataset(small_config(syn, metadata_csv=str(tmp_path / "x.csv"))).load()
    with pytest.raises(ValueError):
        DefectDataset(small_config(syn, metadata_csv=None)).load()
