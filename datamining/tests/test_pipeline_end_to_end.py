"""The datamining pipeline: its synthetic-data cache, and a run end to end on held-out coils."""
from __future__ import annotations

import contextlib
import io
import json

import pandas as pd
import pytest

from datamining.config import DataminingConfig
from datamining.pipeline.run_pipeline import ensure_synthetic_data, run_pipeline
from defect_clustering.data import generate_synthetic_data


def test_the_synthetic_data_is_regenerated_when_its_parameters_change(tmp_path):
    # The cache was reused whenever defects.csv existed, whatever n_coils asked for.
    config = DataminingConfig(synthetic_output_dir=str(tmp_path), n_coils=3,
                              defects_per_coil_range=(2, 4))
    with contextlib.redirect_stdout(io.StringIO()):
        assert ensure_synthetic_data(config) is True
        assert ensure_synthetic_data(config) is False
        config.n_coils = 4
        assert ensure_synthetic_data(config) is True
    assert pd.read_csv(tmp_path / "coils_metadata.csv")["coil_id"].nunique() == 4
    assert json.loads((tmp_path / "generation_params.json").read_text())["n_coils"] == 4


@pytest.mark.parametrize("change", ["code_fingerprint", "drawing_environment"])
def test_the_synthetic_data_is_regenerated_by_other_code_or_versions(tmp_path, monkeypatch,
                                                                    change):
    # The coils were reused whenever the parameters matched, whoever drew them.
    config = DataminingConfig(synthetic_output_dir=str(tmp_path), n_coils=3,
                              defects_per_coil_range=(2, 4))
    with contextlib.redirect_stdout(io.StringIO()):
        assert ensure_synthetic_data(config) is True
        monkeypatch.setattr(generate_synthetic_data, change, lambda *args: "other")
        assert ensure_synthetic_data(config) is True
        assert ensure_synthetic_data(config) is False
    record = json.loads((tmp_path / "generation_params.json").read_text())
    assert record[{"code_fingerprint": "code", "drawing_environment": "environment"}[change]] \
        == "other"


def test_an_unreadable_record_regenerates_instead_of_failing(tmp_path):
    # It raised JSONDecodeError on every later run, until the file was deleted by hand.
    config = DataminingConfig(synthetic_output_dir=str(tmp_path), n_coils=3,
                              defects_per_coil_range=(2, 4))
    with contextlib.redirect_stdout(io.StringIO()):
        assert ensure_synthetic_data(config) is True
        (tmp_path / "generation_params.json").write_text('{"n_coils": ', encoding="utf-8")
        assert ensure_synthetic_data(config) is True
        assert ensure_synthetic_data(config) is False


def test_numpy_integers_are_recorded_as_numbers(tmp_path):
    # A sweep over np.arange passed np.int64, which json.dump refused halfway through
    # the file, leaving it unreadable.
    import numpy as np

    config = DataminingConfig(synthetic_output_dir=str(tmp_path), n_coils=np.int64(3),
                              defects_per_coil_range=(np.int64(2), np.int64(4)))
    with contextlib.redirect_stdout(io.StringIO()):
        assert ensure_synthetic_data(config) is True
        assert ensure_synthetic_data(config) is False
    assert json.loads((tmp_path / "generation_params.json").read_text())["n_coils"] == 3


def test_coils_written_outside_the_pipeline_lose_their_record(tmp_path):
    from datamining.data.generate_synthetic_coils import generate_synthetic_coils

    config = DataminingConfig(synthetic_output_dir=str(tmp_path), n_coils=3,
                              defects_per_coil_range=(2, 4))
    with contextlib.redirect_stdout(io.StringIO()):
        assert ensure_synthetic_data(config) is True
        generate_synthetic_coils(output_dir=str(tmp_path), n_coils=5,
                                 defects_per_coil_range=(2, 4))
        assert not (tmp_path / "generation_params.json").exists()
        assert ensure_synthetic_data(config) is True
    assert pd.read_csv(tmp_path / "coils_metadata.csv")["coil_id"].nunique() == 3


def test_a_failed_generation_is_not_reused(tmp_path, monkeypatch):
    config = DataminingConfig(synthetic_output_dir=str(tmp_path), n_coils=3,
                              defects_per_coil_range=(2, 4))
    with contextlib.redirect_stdout(io.StringIO()):
        assert ensure_synthetic_data(config) is True
        config.n_coils = 4

        def crash(**kwargs):
            raise OSError("disk full")

        import datamining.data.generate_synthetic_coils as coils
        monkeypatch.setattr(coils, "generate_synthetic_coils", crash)
        with pytest.raises(OSError):
            ensure_synthetic_data(config)
    # The record of the 3-coil data is gone: going back to 3 coils generates again.
    assert not (tmp_path / "generation_params.json").exists()


@pytest.mark.parametrize("setting", [{"grade_by": "interval"}, {"test_coil_fraction": 1.0},
                                     {"cut_cost": -1.0},
                                     {"quality_thresholds": (0.4, 0.2, 0.6)}])
def test_unsupported_settings_are_refused_before_anything_is_written(tmp_path, setting):
    # The cutting settings were read after the training: a wrong one stopped the run there, with
    # a new model in the output folder beside the plans of the run before.
    with pytest.raises(ValueError):
        run_pipeline(**setting, n_coils=3, defects_per_coil_range=(2, 4),
                     synthetic_output_dir=str(tmp_path / "data"),
                     output_dir=str(tmp_path / "out"))
    assert list(tmp_path.iterdir()) == []


def test_the_command_line_passes_its_options_on(monkeypatch):
    import datamining.pipeline.run_pipeline as pipeline

    seen = {}
    monkeypatch.setattr(pipeline, "run_pipeline", lambda **options: seen.update(options))
    pipeline.main(["--cut-cost", "7.5", "--n-coils", "3"])
    assert seen["cut_cost"] == 7.5 and seen["n_coils"] == 3
    assert set(seen) <= set(DataminingConfig.__dataclass_fields__)
    pipeline.main([])
    assert seen["cut_cost"] == DataminingConfig().cut_cost == 0.0


@pytest.mark.e2e
def test_the_pipeline_scores_its_model_on_coils_it_never_saw(tmp_path):
    with contextlib.redirect_stdout(io.StringIO()):
        summary = run_pipeline(n_coils=12, defects_per_coil_range=(10, 40), optuna_n_trials=3,
                               shap_n_samples=100, synthetic_output_dir=str(tmp_path / "data"),
                               output_dir=str(tmp_path / "out"), cut_cost=2.0)
    evaluation = summary["evaluation"]
    assert evaluation["split"] == "coil-disjoint"
    assert evaluation["n_train_coils"] + evaluation["n_test_coils"] == 12
    intervals = summary["severity_intervals"]
    assert intervals["n_test_coils"] == evaluation["n_test_coils"]
    assert intervals["n_fit_coils"] + intervals["n_calibration_coils"] == evaluation["n_train_coils"]
    assert 0.0 <= intervals["test_coverage"] <= 1.0 and intervals["test_mean_width"] > 0.0
    assert json.loads((tmp_path / "out" / "model_metrics.json").read_text()) == json.loads(
        json.dumps(summary))
    plans = pd.read_csv(tmp_path / "out" / "cutting_results.csv")
    assert len(plans) == 12 and summary["cut_cost"] == 2.0
    assert (plans["n_cuts"] == plans["n_pieces"] - 1).all() and plans["n_cuts"].sum() > 0
    assert (plans["net_value"] - plans["total_value"] + 2.0 * plans["n_cuts"]).abs().max() < 1e-6
    assert (tmp_path / "out" / "reports" / "cutting_report.pdf").stat().st_size > 0
