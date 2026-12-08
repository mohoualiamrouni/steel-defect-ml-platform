"""One labeling cycle per run: the state carries β, the certainty and the picks from one
run to the next, and β moves only after the stages were retrained.

The command line used to loop over n_cycles without retraining anything: the certainty
never changed, β never moved, every cycle picked the same images, and after three cycles
it reported that β had converged."""
from __future__ import annotations

import json

import pandas as pd
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from steeldefect_active_learning.active_learning.pipeline_al import (
    STATE_VERSION, PipelineActiveLearner, checkpoint_fingerprint, run_cycle,
)


class _Images(Dataset):
    """Tiny (tensor, path) dataset: the batch format compute_uncertainty expects."""

    def __init__(self, n=20):
        self.x = torch.randn(n, 3, 8, 8, generator=torch.Generator().manual_seed(0))
        self.paths = [f"img_{i:02d}.png" for i in range(n)]

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.x[i], self.paths[i]


def _models(sharpen_classifier=1.0):
    """A detection stage and a classification stage; sharpening the classifier's logits
    stands in for retraining it: its certainty rises."""
    torch.manual_seed(0)
    models = [nn.Sequential(nn.Flatten(), nn.Linear(3 * 8 * 8, 2)),
              nn.Sequential(nn.Flatten(), nn.Linear(3 * 8 * 8, 5))]
    with torch.no_grad():
        models[1][1].weight.mul_(sharpen_classifier)
    return models


def _cycle(state_path, fingerprints, models=None, budget=4):
    learner = PipelineActiveLearner(models=models or _models(), update_rate=0.3)
    result = run_cycle(learner, DataLoader(_Images(), batch_size=8), budget,
                       str(state_path), fingerprints)
    return learner, result


def test_the_first_cycle_records_the_baseline(tmp_path):
    learner, result = _cycle(tmp_path / "state.json", ["a", "b"])
    assert result["cycle"] == 1 and len(result["picks"]) == 4
    assert result["measured"] and not result["beta_updated"]
    assert learner.cycles_run() == 1 and learner.beta.tolist() == [1.0, 0.0]
    state = json.loads((tmp_path / "state.json").read_text())
    assert state["version"] == STATE_VERSION and state["picked"] == result["picks"]
    assert not list(tmp_path.glob("*.partial"))


def test_unchanged_checkpoints_leave_beta_and_pick_other_images(tmp_path):
    _, first = _cycle(tmp_path / "state.json", ["a", "b"])
    learner, second = _cycle(tmp_path / "state.json", ["a", "b"])
    assert not second["measured"] and "previous cycle" in second["reason"]
    assert learner.beta.tolist() == [1.0, 0.0] and learner.cycles_run() == 1
    assert len(second["picks"]) == 4 and not set(first["picks"]) & set(second["picks"])
    state = json.loads((tmp_path / "state.json").read_text())
    assert state["cycle"] == 2 and state["picked"] == first["picks"] + second["picks"]


def test_retrained_stages_move_beta(tmp_path):
    _cycle(tmp_path / "state.json", ["a", "b"])
    learner, second = _cycle(tmp_path / "state.json", ["a2", "b2"],
                             models=_models(sharpen_classifier=5.0))
    assert second["measured"] and second["beta_updated"]
    # The classifier's certainty rose more than the detector's: weight moves to it.
    assert learner.beta[1] > 0 and learner.beta.sum() == pytest.approx(1.0)
    assert learner.cycles_run() == 2 and len(learner.beta_history) == 2


def test_random_weights_never_move_beta(tmp_path):
    _cycle(tmp_path / "state.json", [None, None])
    learner, second = _cycle(tmp_path / "state.json", [None, None],
                             models=_models(sharpen_classifier=5.0))
    assert not second["measured"] and "no checkpoint" in second["reason"]
    assert learner.beta.tolist() == [1.0, 0.0]


def test_a_state_for_other_stages_or_another_version_is_refused(tmp_path):
    path = tmp_path / "state.json"
    _cycle(path, ["a", "b"])
    one_stage = PipelineActiveLearner(models=_models()[:1])
    with pytest.raises(ValueError, match="2 stages"):
        run_cycle(one_stage, DataLoader(_Images(), batch_size=8), 4, str(path), ["a"])
    state = json.loads(path.read_text())
    path.write_text(json.dumps({**state, "version": 99}))
    with pytest.raises(ValueError, match="state version 99"):
        _cycle(path, ["a", "b"])


def test_the_pool_runs_out(tmp_path):
    for _ in range(5):                                  # 20 images, 4 per cycle
        _, result = _cycle(tmp_path / "state.json", ["a", "b"])
    assert len(result["picks"]) == 4
    _, empty = _cycle(tmp_path / "state.json", ["a", "b"])
    assert empty["picks"] == []


def test_a_checkpoint_fingerprint_follows_its_bytes(tmp_path):
    assert checkpoint_fingerprint(None) is None
    path = tmp_path / "stage.pt"
    path.write_bytes(b"weights v1")
    first = checkpoint_fingerprint(str(path))
    path.write_bytes(b"weights v2")
    assert checkpoint_fingerprint(str(path)) != first


def test_the_command_line_runs_one_cycle_per_run(tmp_path, monkeypatch):
    from steeldefect_active_learning.config import PipelineALStageConfig, PipelineConfig
    from steeldefect_active_learning.pipeline import main_pipeline as mp

    models = iter(_models() + _models())
    monkeypatch.setattr(mp, "load_model", lambda **kwargs: next(models))
    cfg = PipelineConfig()
    cfg.pipeline_al.stages = [PipelineALStageConfig(num_classes=2, label="detection"),
                              PipelineALStageConfig(num_classes=5, label="classification")]
    cfg.pipeline_al.budget_per_cycle = 3
    cfg.pipeline_al.state_path = str(tmp_path / "state" / "pipeline_al_state.json")
    cfg.output.dir = str(tmp_path / "out")
    cfg.output.plots_dir = str(tmp_path / "out" / "plots")
    (tmp_path / "out" / "plots").mkdir(parents=True)
    loader = DataLoader(_Images(), batch_size=8)

    mp._run_pipeline_al(cfg, loader, "cpu")
    first = pd.read_csv(tmp_path / "out" / "pipeline_al_candidates.csv")["path"].tolist()
    mp._run_pipeline_al(cfg, loader, "cpu")
    second = pd.read_csv(tmp_path / "out" / "pipeline_al_candidates.csv")["path"].tolist()
    assert len(first) == len(second) == 3 and not set(first) & set(second)
    state = json.loads((tmp_path / "state" / "pipeline_al_state.json").read_text())
    assert state["cycle"] == 2 and state["fingerprints"] == [None, None]
    assert (tmp_path / "out" / "reports" / "pipeline_al_report.pdf").stat().st_size > 0
