"""The command-line pipeline runs the methods its configuration names.

The steps of the active-learning block run on a small classifier and a few images: every
uncertainty score, every selection method with the input it works on, and the temperature
fit. The whole pipeline then runs once per kind of selection input.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader

from steeldefect_active_learning.config import (
    PIPELINE_UNCERTAINTY_METHODS,
    SELECTION_METHODS,
    SHIPPED_CONFIG_PATH,
    load_config,
)
from steeldefect_active_learning.pipeline import main_pipeline


# ---------------------------------------------------------------------------
# A small classifier, a few images, a configuration
# ---------------------------------------------------------------------------

class TinyNet(nn.Module):
    """A convolution, a pooled feature vector, dropout and a linear head: 3 classes."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3, padding=1)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(0.5)
        self.fc = nn.Linear(4, 3)

    def forward(self, x):
        z = self.avgpool(torch.relu(self.conv(x))).flatten(1)
        return self.fc(self.drop(z))


N_IMAGES = 12


@pytest.fixture
def tiny():
    torch.manual_seed(0)
    model = TinyNet().eval()
    paths = [f"img{i:02d}" for i in range(N_IMAGES)]
    loader = DataLoader([(torch.randn(3, 8, 8), p) for p in paths], batch_size=5)
    return model, loader, paths


def config(**active_learning):
    """The shipped configuration with the given active-learning fields and seed 3."""
    cfg = load_config(SHIPPED_CONFIG_PATH)
    cfg.runtime.seed = 3
    for key, value in active_learning.items():
        assert hasattr(cfg.active_learning, key), key
        setattr(cfg.active_learning, key, value)
    return cfg


def rgb_images(folder, n, seed=0, size=24):
    """Write ``n`` random RGB images and return their paths."""
    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for i in range(n):
        path = folder / f"image_{i:03d}.png"
        Image.fromarray(rng.integers(0, 256, size=(size, size, 3), dtype=np.uint8)).save(path)
        paths.append(str(path))
    return paths


# ---------------------------------------------------------------------------
# The uncertainty score
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("method", PIPELINE_UNCERTAINTY_METHODS)
def test_every_uncertainty_method_of_the_configuration_scores_every_image(method, tiny):
    model, loader, paths = tiny
    scores = main_pipeline._uncertainty_scores(
        config(uncertainty_method=method, mc_passes=4), model, loader, "cpu")
    assert list(scores) == paths
    values = np.array(list(scores.values()))
    assert np.isfinite(values).all()
    if method == "cam_contradiction":
        assert values.min() >= 0.0 and values.max() <= 1.0 + 1e-6
    if method == "bald":
        assert values.max() > 1e-4          # the passes differ: the model has dropout


def test_the_passes_and_the_temperature_reach_the_score(monkeypatch, tiny):
    model, loader, _ = tiny
    seen = {}
    monkeypatch.setattr(main_pipeline, "compute_uncertainty", lambda **kw: seen.update(kw) or {})
    main_pipeline._uncertainty_scores(config(uncertainty_method="bald", mc_passes=7),
                                      model, loader, "cpu", temperature=1.7)
    assert (seen["method"], seen["n_mc_passes"], seen["temperature"]) == ("bald", 7, 1.7)


# ---------------------------------------------------------------------------
# The selection
# ---------------------------------------------------------------------------

def selection_inputs(tiny, method, budget=4):
    model, loader, paths = tiny
    cfg = config(selection_method=method, labeling_budget=budget, mc_passes=4)
    scores = main_pipeline._uncertainty_scores(cfg, model, loader, "cpu")
    rng = np.random.default_rng(1)
    embeddings = {p: rng.normal(size=6).astype(np.float32) for p in paths}
    clusters = {p: i % 3 for i, p in enumerate(paths)}
    return cfg, model, loader, scores, clusters, embeddings


@pytest.mark.parametrize("method", SELECTION_METHODS)
def test_every_selection_method_of_the_configuration_fills_the_budget(method, tiny):
    cfg, model, loader, scores, clusters, embeddings = selection_inputs(tiny, method)
    picked = main_pipeline._select_candidates(cfg, model, loader, "cpu", scores, clusters,
                                              embeddings)
    assert len(picked) == 4 and len(set(picked)) == 4 and set(picked) <= set(scores)
    again = main_pipeline._select_candidates(cfg, model, loader, "cpu", scores, clusters,
                                             embeddings)
    assert picked == again                    # the seed of the configuration


def test_each_method_gets_the_input_it_works_on(monkeypatch, tiny):
    given, cnn_embeddings = {}, {}

    def record(**kwargs):
        given[kwargs["method"]] = kwargs
        return []

    monkeypatch.setattr(main_pipeline, "select_candidates", record)
    for method in SELECTION_METHODS:
        cfg, model, loader, scores, clusters, embeddings = selection_inputs(tiny, method)
        cnn_embeddings[method] = embeddings
        main_pipeline._select_candidates(cfg, model, loader, "cpu", scores, clusters, embeddings)

    assert set(given) == set(SELECTION_METHODS)
    for method in ("stratified", "powerbald"):
        assert "embeddings_dict" not in given[method] and "mc_probs" not in given[method]
    for method in ("coreset", "sensitivity", "typiclust", "similar_submodular"):
        assert given[method]["embeddings_dict"] is cnn_embeddings[method]
    badge = given["badge"]["embeddings_dict"]                   # K·d = 3 classes × 4 features
    assert set(badge) == set(scores) and all(g.shape == (12,) for g in badge.values())
    mc_probs = given["batchbald"]["mc_probs"]                   # (passes, classes) per image
    assert set(mc_probs) == set(scores) and all(p.shape == (4, 3) for p in mc_probs.values())
    assert all(kwargs["random_state"] == 3 and kwargs["labeling_budget"] == 4
               for kwargs in given.values())


def test_batchbald_says_what_a_large_budget_means(tiny, capsys):
    cfg, model, loader, scores, clusters, embeddings = selection_inputs(tiny, "batchbald",
                                                                        budget=41)
    picked = main_pipeline._select_candidates(cfg, model, loader, "cpu", scores, clusters,
                                              embeddings)
    assert len(picked) == N_IMAGES                    # the whole pool: fewer images than budget
    printed = capsys.readouterr().out
    assert "BatchBALD with a budget of 41" in printed and "log(4) = 1.39 nats" in printed


def test_a_null_seed_draws_one_and_says_which(tiny, capsys):
    cfg, model, loader, scores, clusters, embeddings = selection_inputs(tiny, "powerbald")
    cfg.runtime.seed = None
    picked = main_pipeline._select_candidates(cfg, model, loader, "cpu", scores, clusters,
                                              embeddings)
    assert len(set(picked)) == 4
    assert "runtime.seed is null: selection seed " in capsys.readouterr().out


# ---------------------------------------------------------------------------
# The temperature fit
# ---------------------------------------------------------------------------

def calibration_config(tmp_path, csv):
    cfg = config()
    cfg.data.image_size, cfg.data.batch_size = [16, 16], 4
    cfg.calibration.val_labels_csv = str(csv)
    cfg.calibration.temperature_path = str(tmp_path / "out" / "temperature.json")
    cfg.calibration.n_bins = 5
    cfg.output.plots_dir = str(tmp_path / "plots")
    (tmp_path / "plots").mkdir()
    return cfg


def test_the_temperature_is_fitted_on_the_labeled_validation_images(tmp_path, tiny):
    # The loop read batch["image"] from a loader of (tensor, path) pairs: a TypeError as
    # soon as calibration was enabled.
    model = tiny[0]
    paths = rgb_images(tmp_path / "val", 9)
    csv = tmp_path / "val.csv"
    pd.DataFrame({"path": paths, "label": [i % 3 for i in range(9)]}).to_csv(csv, index=False)
    cfg = calibration_config(tmp_path, csv)

    scaler = main_pipeline._fit_temperature(cfg, model, "cpu")
    assert 0.05 <= scaler.temperature_ <= 20.0
    saved = json.loads((tmp_path / "out" / "temperature.json").read_text(encoding="utf-8"))
    assert saved == {"temperature": scaler.temperature_}
    assert (tmp_path / "plots" / "calibration_reliability.png").stat().st_size > 0


def test_a_missing_validation_file_stops_the_run(tmp_path, tiny):
    cfg = calibration_config(tmp_path, tmp_path / "absent.csv")
    with pytest.raises(FileNotFoundError, match="calibration.val_labels_csv not found"):
        main_pipeline._fit_temperature(cfg, tiny[0], "cpu")


# ---------------------------------------------------------------------------
# The whole pipeline
# ---------------------------------------------------------------------------

@pytest.mark.e2e
@pytest.mark.parametrize("uncertainty, selection", [
    ("entropy", "stratified"),            # the scores and the clusters
    ("cam_contradiction", "typiclust"),   # the CNN embeddings
    ("entropy", "badge"),                 # the gradient embeddings
    ("bald", "batchbald"),                # the MC-dropout probabilities
])
def test_the_pipeline_selects_with_the_configured_methods(tmp_path, monkeypatch, uncertainty,
                                                          selection):
    for name in ("scratch", "clean"):
        rgb_images(tmp_path / "images" / name, 7, seed=len(name), size=32)
    cfg = config(uncertainty_method=uncertainty, selection_method=selection,
                 labeling_budget=4, mc_passes=3, n_clusters=2)
    cfg.data.image_dir, cfg.data.image_size, cfg.data.batch_size = str(tmp_path / "images"), [32, 32], 8
    cfg.model_a.num_classes, cfg.model_a.dropout = 3, 0.3
    cfg.ab_testing.enabled = False
    cfg.output.dir, cfg.output.plots_dir = str(tmp_path / "out"), str(tmp_path / "out" / "plots")
    # The UMAP figure is an optional step with its own tests; it needs more images than these.
    monkeypatch.setattr(main_pipeline, "_plot_selection_diversity", lambda **kwargs: None)

    result = main_pipeline.run_pipeline(cfg)

    assert result == {"failed_steps": []}
    candidates = pd.read_csv(tmp_path / "out" / "candidates.csv")
    assert len(candidates) == 4 and candidates["path"].nunique() == 4
    assert set(candidates["selection_method"]) == {selection}
