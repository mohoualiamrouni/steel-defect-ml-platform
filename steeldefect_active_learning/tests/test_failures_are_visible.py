"""A failure in P1 shows in its results or raises; it used to become an anomaly score of
0.0, a missing annotation, or a layer counted as normalized."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch.nn as nn
from PIL import Image

from steeldefect_active_learning.ab_testing.metrics import binned_kl_divergence, kl_annotation
from steeldefect_active_learning.pipeline import main_pipeline as mp


# --- anomaly scoring ----------------------------------------------------------

def _images(tmp_path, names):
    paths = []
    for name in names:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.full((8, 8, 3), 100, np.uint8)).save(path)
        paths.append(str(path))
    return paths


class _Detector:
    def __init__(self):
        self.calls = []

    def score(self, images):
        self.calls.append(len(images))
        return [float(i + 1) for i in range(len(images))]


def test_the_normal_class_is_the_images_folder(tmp_path):
    # The loop read a "metadata" attribute the dataset's items lack: it found no image.
    clean, scratch = _images(tmp_path, ["clean/clean_0000.png", "scratch/scratch_0000.png"])
    assert (mp._image_class(clean), mp._image_class(scratch)) == ("clean", "scratch")


def test_an_unreadable_image_gets_no_score(tmp_path):
    # It got 0.0, below any threshold: unreadable images read as normal ones.
    good = _images(tmp_path, ["a.png", "b.png"])
    broken = tmp_path / "broken.png"
    broken.write_bytes(b"not a png")
    paths = [good[0], str(broken), good[1], str(tmp_path / "missing.png")]
    detector = _Detector()
    scores = mp._anomaly_scores(detector, paths)
    assert detector.calls == [2]                       # the readable images, in one call
    assert scores[0] == 1.0 and scores[2] == 2.0
    assert np.isnan(scores[1]) and np.isnan(scores[3])
    flags = mp._anomaly_flags(scores, threshold=1.5)
    assert flags.isna().tolist() == [False, True, False, True]       # no score, no flag
    assert flags.fillna(False).tolist() == [False, False, True, False]


def test_a_detector_error_raises(tmp_path):
    # A scoring error gave the image 0.0: a broken detector reported no anomaly.
    class Broken:
        def score(self, images):
            raise RuntimeError("memory bank not fitted")

    with pytest.raises(RuntimeError, match="memory bank"):
        mp._anomaly_scores(Broken(), _images(tmp_path, ["a.png"]))


def test_the_command_line_fails_when_a_figure_failed(monkeypatch):
    monkeypatch.setattr(mp, "load_config", lambda path: object())
    monkeypatch.setattr(mp, "run_pipeline",
                        lambda cfg: {"failed_steps": [{"step": "Selection diversity plot",
                                                       "error": "ValueError: x"}]})
    with pytest.raises(SystemExit) as exit_:
        mp.main([])
    assert exit_.value.code == 1


# --- KL annotation -------------------------------------------------------------

def _former_kl(a, b):
    """The computation the two figures ran inline."""
    a, b = pd.Series(a).dropna(), pd.Series(b).dropna()
    edges = np.linspace(pd.concat([a, b]).min(), pd.concat([a, b]).max(), 51)
    ha = np.histogram(a, bins=edges, density=True)[0] + 1e-10
    hb = np.histogram(b, bins=edges, density=True)[0] + 1e-10
    ha, hb = ha / ha.sum(), hb / hb.sum()
    return float(np.sum(ha * np.log(ha / hb)))


def test_the_kl_value_is_the_figures_former_one():
    rng = np.random.default_rng(0)
    a, b = rng.gamma(2.0, 0.3, 500), rng.gamma(2.5, 0.3, 400)
    assert binned_kl_divergence(a, b) == pytest.approx(_former_kl(a, b), rel=1e-12)


def test_the_cases_the_try_hid_are_named():
    # One side without a value, or every value the same: the try left the annotation out.
    assert binned_kl_divergence([np.nan, np.nan], [0.2, 0.3]) is None
    assert binned_kl_divergence([0.5, 0.5], [0.5]) == 0.0
    assert kl_annotation(None, "Similar", "Different")[0] == "D_KL(A||B) not computed"
    assert kl_annotation(0.0, "Similar", "Different")[1] == "Similar"


# --- spectral normalization ------------------------------------------------------

def test_the_skipped_classifier_is_the_last_linear_in_module_order():
    from steeldefect_active_learning.active_learning.uncertainty import (
        apply_spectral_normalization,
    )

    # Eleven Linear layers named "0" to "10": the largest name as a string is "9".
    model = nn.Sequential(*[nn.Linear(4, 4) for _ in range(11)])
    apply_spectral_normalization(model)
    assert not hasattr(model[10], "weight_orig")         # the classifier head is skipped
    assert all(hasattr(model[i], "weight_orig") for i in range(10))


def test_a_layer_already_normalized_is_counted_and_another_error_raises(monkeypatch, capsys):
    import torch.nn.utils as nn_utils

    from steeldefect_active_learning.active_learning.uncertainty import (
        apply_spectral_normalization,
    )

    model = nn.Sequential(nn.Conv2d(3, 4, 3), nn.Linear(4, 2))
    nn_utils.spectral_norm(model[0])
    apply_spectral_normalization(model)
    assert "0 layers (1 already normalized)" in capsys.readouterr().out

    def broken(module, name="weight"):
        raise RuntimeError("weight is not a parameter")

    monkeypatch.setattr(nn_utils, "spectral_norm", broken)
    with pytest.raises(RuntimeError, match="not a parameter"):
        apply_spectral_normalization(nn.Sequential(nn.Conv2d(3, 4, 3), nn.Linear(4, 2)))
