"""The A/B report's calibration table and violin plot show the data, nothing else."""
import matplotlib.axes
import numpy as np
import pandas as pd
import pytest

from steeldefect_active_learning.ab_testing import metrics
from steeldefect_active_learning.ab_testing.metrics import (
    _plot_violin_per_class, binned_ece, calibration_by_entropy_quartile,
    expected_calibration_error,
)


def test_binned_ece_is_the_ece_of_the_probabilities():
    rng = np.random.default_rng(0)
    probs = rng.dirichlet(np.ones(5), size=400)
    labels = rng.integers(0, 5, size=400)
    correct = probs.argmax(axis=1) == labels
    assert binned_ece(probs.max(axis=1), correct) == pytest.approx(
        expected_calibration_error(probs, labels))


def test_a_calibrated_group_has_an_ece_of_zero():
    # 70 % confidence, right 70 % of the time: calibrated. The former per-image formula,
    # the mean of |correct - confidence|, gave 0.3 x 0.7 + 0.7 x 0.3 = 0.42.
    confidence = np.full(100, 0.7)
    correct = np.arange(100) < 70
    assert binned_ece(confidence, correct) == pytest.approx(0.0)


def test_each_entropy_quartile_gets_its_own_binned_ece():
    rng = np.random.default_rng(1)
    n = 400
    entropy = rng.uniform(0, 1, n)
    confidence = rng.uniform(0.3, 1.0, n)
    label = rng.integers(0, 3, n)
    right = rng.uniform(0, 1, n) < confidence            # calibrated in expectation
    pred = np.where(right, label, (label + 1) % 3)
    df = pd.DataFrame({"entropy_a": entropy, "confidence_a": confidence, "pred_a": pred,
                       "label": label})
    table = calibration_by_entropy_quartile(df, n_quartiles=4, n_bins=10)
    assert table["n_samples"].sum() == n and len(table) == 4
    edges = np.quantile(entropy, np.linspace(0, 1, 5))
    for q, row in table.iterrows():
        lo, hi = edges[q], edges[q + 1]
        mask = (entropy >= lo) & ((entropy <= hi) if q == 3 else (entropy < hi))
        assert row["ece"] == pytest.approx(binned_ece(confidence[mask], right[mask], 10))
        assert row["accuracy"] == pytest.approx(right[mask].mean())


def test_the_quartile_table_needs_its_columns():
    df = pd.DataFrame({"entropy_a": [0.1, 0.2], "confidence_a": [0.5, 0.6]})
    assert calibration_by_entropy_quartile(df).empty
    assert metrics.calibration_under_shift is calibration_by_entropy_quartile


def test_the_violin_plot_draws_no_invented_values(tmp_path, monkeypatch):
    drawn = []
    violinplot = matplotlib.axes.Axes.violinplot

    def spy(self, dataset, *args, **kwargs):
        drawn.extend(np.asarray(d, dtype=float) for d in dataset)
        return violinplot(self, dataset, *args, **kwargs)

    monkeypatch.setattr(matplotlib.axes.Axes, "violinplot", spy)
    df = pd.DataFrame({
        "pred_a":       [0,    1,    1,    1,    2,    2,    2],
        "confidence_a": [0.91, 0.40, 0.40, 0.40, 0.52, 0.66, 0.73],
        "confidence_b": [0.88, 0.35, 0.35, 0.35, 0.61, 0.58, 0.70],
        "agrees":       [1,    0,    1,    1,    1,    0,    1],
    })
    _plot_violin_per_class(df, str(tmp_path), "ab", "A", "B")
    assert (tmp_path / "ab_violin_per_class.png").stat().st_size > 0
    # Only class 2, with distinct confidences, gets violins: one for A, one for B.
    assert [d.tolist() for d in drawn] == [[0.52, 0.66, 0.73], [0.61, 0.58, 0.70]]
