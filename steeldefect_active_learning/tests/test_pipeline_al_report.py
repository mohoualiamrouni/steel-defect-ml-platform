"""PipelineActiveLearner renders its PDF report and beta-history figure, and counts its cycles."""

import json

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from steeldefect_active_learning.active_learning.pipeline_al import PipelineActiveLearner


class _Images(Dataset):
    """Tiny (tensor, path) dataset: the batch format compute_uncertainty expects."""

    def __init__(self, n=12):
        self.x = torch.randn(n, 3, 8, 8, generator=torch.Generator().manual_seed(0))
        self.paths = [f"img_{i:02d}.png" for i in range(n)]

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.x[i], self.paths[i]


def _learner(n_stages):
    torch.manual_seed(0)
    models = [nn.Sequential(nn.Flatten(), nn.Linear(3 * 8 * 8, 3 + d)) for d in range(n_stages)]
    return PipelineActiveLearner(models=models)


def _run_cycles(learner, n_cycles):
    loader = DataLoader(_Images(), batch_size=4)
    for c in range(n_cycles):
        learner.select_candidates(loader, budget=2)
        with torch.no_grad():  # stand-in for retraining: rescale logits so certainty moves
            for model in learner.models:
                model[1].weight.mul_(0.5 + 0.2 * c)
        learner.step(loader)


@pytest.mark.parametrize("n_stages, n_cycles", [(1, 0), (2, 3)])
def test_generate_report_writes_a_pdf(tmp_path, n_stages, n_cycles):
    learner = _learner(n_stages)
    _run_cycles(learner, n_cycles)
    out = tmp_path / "pipeline_al_report.pdf"
    learner.generate_report(str(out))
    assert out.stat().st_size > 0


def test_beta_history_plot_renders(tmp_path):
    learner = _learner(2)
    _run_cycles(learner, 3)
    out = tmp_path / "beta_history.png"
    learner.plot_beta_history(output_path=str(out))
    assert out.stat().st_size > 0


def test_history_by_cycle_lines_up_beta_certainty_and_selections():
    learner = _learner(2)
    _run_cycles(learner, 3)                     # a selection, then a step, three times
    learner.select_candidates(DataLoader(_Images(), batch_size=4), budget=2)
    history = learner.history_by_cycle()

    assert history["cycle"].tolist() == [0, 1, 2, 3]
    # Every certainty, the last one included, at the cycle that measured it.
    np.testing.assert_array_equal(history.loc[1:, ["U_0", "U_1"]].to_numpy(),
                                  np.array(learner.U_history))
    assert history.loc[0, ["U_0", "U_1"]].isna().all()
    # The first step only records U: the weights after 0 and 1 cycles are the initial ones.
    np.testing.assert_array_equal(history[["beta_0", "beta_1"]].to_numpy(),
                                  np.array([learner.beta_history[0], *learner.beta_history]))
    np.testing.assert_array_equal(history.loc[2:, ["delta_0", "delta_1"]].to_numpy(),
                                  np.array(learner.delta_history))
    # Each selection sits at the number of cycles that came before it.
    assert [s["after_cycles"] for s in learner.score_history] == [0, 1, 2, 3]
    assert history["selection_mean"].tolist() == [s["mean"] for s in learner.score_history]


def test_the_exported_history_keeps_the_last_certainty(tmp_path):
    learner = _learner(2)
    _run_cycles(learner, 3)
    learner.save_history(str(tmp_path / "history.csv"))
    table = pd.read_csv(tmp_path / "history.csv")
    last = table[table["cycle"] == 3].sort_values("stage")
    np.testing.assert_allclose(last["certainty_U"], learner.U_history[-1])
    np.testing.assert_allclose(last["beta"], learner.beta)


def test_the_report_fits_many_stages(tmp_path):
    learner = _learner(12)
    _run_cycles(learner, 2)
    out = tmp_path / "many_stages.pdf"
    learner.generate_report(str(out))
    assert out.stat().st_size > 0


@pytest.mark.parametrize("n", [1, 3, 10, 11, 20, 21, 30])
def test_stage_colours_are_distinct(n):
    from steeldefect_active_learning.active_learning.pipeline_al import _stage_colors

    colours = [tuple(np.round(c[:3], 6)) for c in _stage_colors(n)]
    assert len(colours) == n == len(set(colours))


@pytest.mark.parametrize("n_cycles", [0, 1, 3])
def test_cycles_run_counts_every_labeling_cycle(tmp_path, n_cycles):
    learner = _learner(2)
    _run_cycles(learner, n_cycles)
    assert learner.cycles_run() == n_cycles
    # The initial β, then one update per cycle after the first.
    assert len(learner.beta_history) == max(n_cycles, 1)
    learner.save_history(str(tmp_path / "history.csv"))
    assert json.loads((tmp_path / "history_summary.json").read_text())["cycles_run"] == n_cycles
