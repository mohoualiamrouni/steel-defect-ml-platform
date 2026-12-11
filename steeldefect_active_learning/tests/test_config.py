"""Unit tests for config loader and YAML schema validation."""
from __future__ import annotations

import inspect
import os
import textwrap
from pathlib import Path

import pytest
import yaml

from steeldefect_active_learning.ab_testing.promotion import decide_promotion
from steeldefect_active_learning.config import SHIPPED_CONFIG_PATH, load_config


def _write(tmp_path: Path, body: str) -> Path:
    p = tmp_path / "cfg.yaml"
    p.write_text(textwrap.dedent(body), encoding="utf-8")
    return p


def test_loads_minimal_yaml(tmp_path):
    cfg_path = _write(tmp_path, """
        data:
          image_dir: "imgs"
        ab_testing:
          alpha: 0.05
        runtime:
          seed: 7
    """)
    cfg = load_config(str(cfg_path))
    assert cfg.runtime.seed == 7
    assert cfg.ab_testing.alpha == 0.05


def test_unknown_key_raises(tmp_path):
    cfg_path = _write(tmp_path, """
        ab_testing:
          alpaha: 0.05  # typo
    """)
    with pytest.raises(ValueError, match="Unknown YAML key"):
        load_config(str(cfg_path))


def test_unknown_top_level_raises(tmp_path):
    cfg_path = _write(tmp_path, """
        nonsense:
          x: 1
    """)
    with pytest.raises(ValueError, match="top-level"):
        load_config(str(cfg_path))


def test_alpha_out_of_range_raises(tmp_path):
    cfg_path = _write(tmp_path, """
        ab_testing:
          alpha: 5.0
    """)
    with pytest.raises(ValueError, match="alpha"):
        load_config(str(cfg_path))


def test_invalid_correction_raises(tmp_path):
    cfg_path = _write(tmp_path, """
        ab_testing:
          multiple_testing_correction: "xyz"
    """)
    with pytest.raises(ValueError, match="multiple_testing_correction"):
        load_config(str(cfg_path))


def test_invalid_sequential_raises(tmp_path):
    cfg_path = _write(tmp_path, """
        ab_testing:
          sequential: "bogus"
    """)
    with pytest.raises(ValueError, match="sequential"):
        load_config(str(cfg_path))


def test_log_level_validated(tmp_path):
    cfg_path = _write(tmp_path, """
        runtime:
          log_level: "VERBOSE"
    """)
    with pytest.raises(ValueError, match="log_level"):
        load_config(str(cfg_path))


def test_known_extra_section_does_not_raise(tmp_path):
    """flatness_clustering is consumed elsewhere — shouldn't trip the schema."""
    cfg_path = _write(tmp_path, """
        flatness_clustering:
          rocket_n_kernels: 100
    """)
    cfg = load_config(str(cfg_path))
    assert cfg is not None


_SHIPPED = Path(__file__).resolve().parents[1] / "config" / "pipeline_config.yaml"


def test_shipped_default_config_loads():
    """The YAML shipped with the package must load through its own schema."""
    cfg = load_config(str(_SHIPPED))
    assert cfg.anomaly.detector == "patchcore"
    assert cfg.anomaly.per_class_fpr is True
    pr = cfg.ab_testing.promotion
    assert pr.expected_classes == list(range(11))
    assert pr.class_margins == {3: 0.03, 5: 0.03, 8: 0.03}
    assert pr.class_false_alarm_margins == {3: 0.002, 5: 0.002, 8: 0.002}
    assert (pr.noninferiority_margin, pr.false_alarm_margin, pr.min_gain) == (0.05, 0.005, 0.0)
    assert (pr.min_detectable_gain, pr.planning_discordance, pr.power) == (0.02, 0.10, 0.80)
    assert pr.require_no_class_regression is True
    # The decision job's default is this file. Compared as files, not strings: on Windows
    # the drive letter's case follows the working directory that `python -m pytest` puts
    # first on sys.path, while Path.resolve() returns the canonical 'C:'.
    assert os.path.isabs(SHIPPED_CONFIG_PATH)
    assert os.path.samefile(SHIPPED_CONFIG_PATH, _SHIPPED)


def test_shipped_prior_is_the_generator_prior():
    from steeldefect_active_learning.data.generate_sample_data import (
        CLASS_IDS, STEELDEFECT_CLASS_PRIOR,
    )
    prior = load_config(str(_SHIPPED)).ab_testing.promotion.class_prior
    assert prior == {CLASS_IDS[name]: share for name, share in STEELDEFECT_CLASS_PRIOR.items()}


def test_gate_kwargs_are_the_gate_parameters():
    params = inspect.signature(decide_promotion).parameters
    keyword_only = {n for n, p in params.items() if p.kind is inspect.Parameter.KEYWORD_ONLY}
    assert set(load_config(str(_SHIPPED)).ab_testing.gate_kwargs()) == keyword_only


def test_minimal_yaml_leaves_the_gate_unconfigured(tmp_path):
    cfg = load_config(str(_write(tmp_path, "ab_testing:\n  alpha: 0.05\n")))
    kwargs = cfg.ab_testing.gate_kwargs()
    assert kwargs["expected_classes"] is None and kwargs["class_prior"] is None


def test_retired_keys_raise_with_their_replacement(tmp_path):
    cfg_path = _write(tmp_path, """
        ab_testing:
          power: 0.8
          mde: 0.05
          promotion:
            min_cohens_d: 0.2
            bayesian_threshold: 0.95
            no_class_regression: true
    """)
    with pytest.raises(ValueError) as err:
        load_config(str(cfg_path))
    message = str(err.value)
    for key, replacement in [
        ("ab_testing.power", "promotion.power"),
        ("ab_testing.mde", "promotion.min_detectable_gain"),
        ("ab_testing.promotion.min_cohens_d", "removed"),
        ("ab_testing.promotion.bayesian_threshold", "removed"),
        ("ab_testing.promotion.no_class_regression", "require_no_class_regression"),
    ]:
        assert f"{key}: " in message and replacement in message


def test_unknown_promotion_key_raises(tmp_path):
    cfg_path = _write(tmp_path, """
        ab_testing:
          promotion:
            min_cohen_d: 0.2  # typo
    """)
    with pytest.raises(ValueError, match="min_cohen_d"):
        load_config(str(cfg_path))


@pytest.mark.parametrize("promotion, key", [
    ({"min_gain": -0.01}, "min_gain"),
    ({"noninferiority_margin": 0}, "noninferiority_margin"),
    ({"class_margins": {3: 1.5}}, "class_margins"),
    ({"expected_classes": []}, "expected_classes"),
    ({"expected_classes": [0, 1], "class_prior": {0: 0.5}}, "class_prior"),
    ({"class_prior": {0: 1.0}}, "class_prior"),
    ({"false_alarm_margin": 1.0}, "false_alarm_margin"),
    ({"min_detectable_gain": 0.0}, "min_detectable_gain"),
    ({"planning_discordance": 0.01}, "planning_discordance"),
    ({"planning_discordance": 1.5}, "planning_discordance"),
    ({"power": 0.3}, "power"),
    ({"power": 1.0}, "power"),
    ({"expected_classes": list(range(11)), "class_prior": {k: 0.0 for k in range(11)}},
     "class_prior"),
    ({"expected_classes": [0, "1"]}, "expected_classes"),
    ({"expected_classes": list(range(11)), "class_prior": {k: 10 ** 308 for k in range(11)}},
     "class_prior"),
    ({"require_no_class_regression": 1}, "require_no_class_regression"),
])
def test_promotion_ranges(tmp_path, promotion, key):
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump({"ab_testing": {"promotion": promotion}}), encoding="utf-8")
    with pytest.raises(ValueError, match=rf"promotion\.{key}"):
        load_config(str(cfg_path))


@pytest.mark.parametrize("alpha", [0.5, 0.02, 0.01])
def test_alpha_must_lie_in_the_checked_range(tmp_path, alpha):
    # The exact size of the superiority clause exceeds alpha at 0.02 and at 0.01 (1.001 and
    # 1.12 alpha); 0.025 keeps a margin above the first exceedance found.
    with pytest.raises(ValueError, match=r"ab_testing\.alpha must be a number in \[0\.025, 0\.5\)"):
        load_config(str(_write(tmp_path, f"ab_testing:\n  alpha: {alpha}\n")))


def test_alpha_at_the_bottom_of_the_range_loads(tmp_path):
    assert load_config(str(_write(tmp_path, "ab_testing:\n  alpha: 0.025\n"))).ab_testing.alpha == 0.025


def test_invalid_anomaly_detector_raises(tmp_path):
    cfg_path = _write(tmp_path, """
        anomaly:
          detector: "isolation_forest"
    """)
    with pytest.raises(ValueError, match=r"anomaly\.detector must be one of"):
        load_config(str(cfg_path))


# ---------------------------------------------------------------------------
# The methods the configuration names: each one runs, or is refused here
# ---------------------------------------------------------------------------

def _load(tmp_path, body: str):
    return load_config(str(_write(tmp_path, body)))


def test_the_selection_method_is_a_field_and_stratified_its_default(tmp_path):
    assert _load(tmp_path, "data:\n  image_dir: imgs\n").active_learning.selection_method == "stratified"
    cfg = _load(tmp_path, "active_learning:\n  selection_method: typiclust\n")
    assert cfg.active_learning.selection_method == "typiclust"


@pytest.mark.parametrize("method, what_to_do", [
    ("ddu", "fit_ddu_model"),
    ("ensemble", "compute_ensemble_uncertainty"),
    ("badge", "selection_method to 'badge'"),
])
def test_an_uncertainty_method_the_pipeline_cannot_feed_is_refused_with_what_to_do(
        tmp_path, method, what_to_do):
    with pytest.raises(ValueError, match=what_to_do):
        _load(tmp_path, f"active_learning:\n  uncertainty_method: {method}\n")


@pytest.mark.parametrize("method", ["cal", "similar"])
def test_a_selection_method_that_needs_a_labeled_set_is_refused(tmp_path, method):
    with pytest.raises(ValueError, match="of a labeled set"):
        _load(tmp_path, f"active_learning:\n  selection_method: {method}\n")


def test_an_unknown_method_is_refused_with_the_names_that_run(tmp_path):
    with pytest.raises(ValueError, match="uncertainty_method must be one of entropy, margin"):
        _load(tmp_path, "active_learning:\n  uncertainty_method: entropie\n")
    with pytest.raises(ValueError, match="selection_method must be one of stratified, coreset"):
        _load(tmp_path, "active_learning:\n  selection_method: random\n")


@pytest.mark.parametrize("body", [
    "active_learning:\n  uncertainty_method: bald\n",
    "active_learning:\n  uncertainty_method: mc_entropy\n",
    "active_learning:\n  selection_method: batchbald\n",
])
def test_the_mc_dropout_methods_need_a_model_with_dropout(tmp_path, body):
    with pytest.raises(ValueError, match=r"MC dropout is needed .* model_a\.dropout is above 0"):
        _load(tmp_path, body)
    assert _load(tmp_path, body + "model_a:\n  dropout: 0.3\n").model_a.dropout == 0.3


def test_dropout_and_the_number_of_passes_are_checked(tmp_path):
    for value in ("1.0", "-0.1", "true", "'x'"):
        with pytest.raises(ValueError, match=r"model_a\.dropout must be a number in \[0, 1\)"):
            _load(tmp_path, f"model_a:\n  dropout: {value}\n")
    with pytest.raises(ValueError, match="classification architectures only"):
        _load(tmp_path, "model_a:\n  task: segmentation\n  dropout: 0.2\n")
    for value in ("1", "2.5", "true"):
        with pytest.raises(ValueError, match="mc_passes must be an integer of 2 or more"):
            _load(tmp_path, f"active_learning:\n  mc_passes: {value}\n")


@pytest.mark.parametrize("body", [
    "active_learning:\n  uncertainty_method: cam_contradiction\n",
    "active_learning:\n  selection_method: badge\n",
])
def test_the_methods_on_class_logits_need_a_classifier(tmp_path, body):
    assert _load(tmp_path, body) is not None
    with pytest.raises(ValueError, match="class logits of a classifier are needed"):
        _load(tmp_path, body + "model_a:\n  task: segmentation\n")


def test_the_stages_of_the_pipeline_learner_are_checked_too(tmp_path):
    stage = "pipeline_al:\n  stages:\n    - uncertainty_method: {method}\n      dropout: {dropout}\n"
    with pytest.raises(ValueError, match=r"stages\[0\]\.uncertainty_method must be one of entropy"):
        _load(tmp_path, stage.format(method="cam_contradiction", dropout=0.0))
    with pytest.raises(ValueError, match=r"set pipeline_al\.stages\[0\]\.dropout above 0"):
        _load(tmp_path, stage.format(method="bald", dropout=0.0))
    assert _load(tmp_path, stage.format(method="bald", dropout=0.2)).pipeline_al.stages[0].dropout == 0.2


def test_the_keys_that_nothing_read_are_gone(tmp_path):
    for key in ("target_per_class: [1, 2]", "online_calibration: true"):
        with pytest.raises(ValueError, match="Unknown YAML key"):
            _load(tmp_path, f"active_learning:\n  {key}\n")


def test_an_enabled_calibration_needs_its_labeled_images(tmp_path):
    with pytest.raises(ValueError, match=r"calibration\.enabled needs calibration\.val_labels_csv"):
        _load(tmp_path, "calibration:\n  enabled: true\n")
    assert _load(tmp_path, "calibration:\n  enabled: true\n  val_labels_csv: val.csv\n").calibration.enabled
    with pytest.raises(ValueError, match="n_bins must be an integer of 1 or more"):
        _load(tmp_path, "calibration:\n  n_bins: 0\n")


def test_the_shipped_configuration_names_methods_that_run():
    from steeldefect_active_learning.config import (
        PIPELINE_UNCERTAINTY_METHODS,
        SELECTION_METHODS,
    )
    cfg = load_config(SHIPPED_CONFIG_PATH)
    assert cfg.active_learning.uncertainty_method in PIPELINE_UNCERTAINTY_METHODS
    assert cfg.active_learning.selection_method in SELECTION_METHODS
    assert cfg.model_a.dropout == 0.0 and cfg.active_learning.mc_passes == 10
