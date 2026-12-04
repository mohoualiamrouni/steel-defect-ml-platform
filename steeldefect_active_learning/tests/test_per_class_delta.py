"""The paired bootstrap of the per-class accuracy delta, and the figure that draws it."""
import numpy as np
import pandas as pd
import pytest

from steeldefect_active_learning.ab_testing.metrics import (
    _class_label,
    _plot_per_class_accuracy_delta,
    bootstrap_per_class_delta,
)


def _frame():
    """Three classes of 60, 40 and 1 images; B is right more often than A."""
    rng = np.random.default_rng(0)
    label = np.repeat([0, 1, 2], [60, 40, 1])
    pred_a = np.where(rng.random(101) < 0.7, label, (label + 1) % 3)
    pred_b = np.where(rng.random(101) < 0.8, label, (label + 1) % 3)
    return pd.DataFrame({"label": label, "pred_a": pred_a, "pred_b": pred_b})


def _row(out, c):
    return out[out["class_name"] == _class_label(c)].iloc[0]


def test_the_delta_is_the_one_observed():
    # It was the mean of the resampled deltas, which only approximates it.
    df = _frame()
    out = bootstrap_per_class_delta(df, n_bootstrap=200)
    for c in (0, 1, 2):
        sub = df[df["label"] == c]
        observed = (sub["pred_b"] == c).mean() - (sub["pred_a"] == c).mean()
        assert _row(out, c)["delta_mean"] == pytest.approx(observed, abs=1e-12)


def test_the_bounds_are_the_b_plus_one_p_th_resampled_deltas():
    # The same draws by hand: each class's images resampled with both predictions.
    df = _frame()
    out = bootstrap_per_class_delta(df, n_bootstrap=300, random_state=5)
    rng = np.random.default_rng(5)
    for c in (0, 1):  # the one-image class draws nothing
        sub = df[df["label"] == c]
        a = (sub["pred_a"] == c).to_numpy(dtype=float)
        b = (sub["pred_b"] == c).to_numpy(dtype=float)
        idx = rng.integers(0, len(sub), size=(300, len(sub)))
        low, high = np.quantile(b[idx].mean(axis=1) - a[idx].mean(axis=1), [0.025, 0.975],
                                method="weibull")
        row = _row(out, c)
        assert (row["ci_low"], row["ci_high"]) == pytest.approx((low, high), abs=1e-12)


def test_a_class_of_one_image_has_no_interval():
    # It reported a delta of 0 with the interval [0, 0].
    row = _row(bootstrap_per_class_delta(_frame(), n_bootstrap=50), 2)
    assert row["n_samples"] == 1
    assert np.isnan(row["ci_low"]) and np.isnan(row["ci_high"])


def test_the_figure_draws_a_class_without_an_interval(tmp_path):
    _plot_per_class_accuracy_delta(_frame(), str(tmp_path), "ab", "A", "B")
    assert len(list(tmp_path.glob("*.png"))) == 1
