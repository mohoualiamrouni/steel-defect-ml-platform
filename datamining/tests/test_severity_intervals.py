"""Conformalized quantile regression of the severity: the conformal quantile and the coverage."""
from __future__ import annotations

import math

import numpy as np
import pytest

from datamining.features.severity_intervals import ConformalSeverity, conformal_quantile


@pytest.mark.parametrize("n, alpha, k", [(99, 0.1, 90), (100, 0.1, 91), (19, 0.05, 19), (9, 0.1, 9)])
def test_the_conformal_quantile_is_the_kth_smallest_score(n, alpha, k):
    # k = ceil((n + 1)(1 - alpha)); (n + 1)(1 - alpha) = 90.00000000000001 in floating
    # point for n = 99, which must not round k up to 91.
    scores = np.random.default_rng(n).permutation(np.arange(1, n + 1, dtype=float))
    assert conformal_quantile(scores, alpha) == k


def test_too_few_scores_give_an_unbounded_interval():
    # 8 scores at alpha = 0.1: k = ceil(9 * 0.9) = 9 > 8, so no score gives the guarantee;
    # np.quantile returned the largest.
    assert conformal_quantile(np.arange(8.0), 0.1) == math.inf


def test_no_score_is_refused():
    with pytest.raises(ValueError):
        conformal_quantile(np.array([]), 0.1)


def test_new_points_are_covered_at_the_nominal_rate():
    # Heteroscedastic data, 20 independent fit / calibration / test draws: the average
    # coverage of fresh points lies between 1 - alpha and 1 - alpha + 1 / (n_cal + 1),
    # up to simulation error. The intervals are clipped to [0, 1], the range of a
    # severity, so the targets stay in it (outside it, clipped bounds miss them).
    rng = np.random.default_rng(0)
    params = {"n_estimators": 30, "max_depth": 3, "learning_rate": 0.1}
    coverage = []
    for _ in range(20):
        x = rng.uniform(0.0, 1.0, (1400, 2))
        y = np.clip(0.25 + 0.5 * x[:, 0] + rng.normal(0.0, 0.03 + 0.07 * x[:, 1]), 0.0, 1.0)
        model = ConformalSeverity(alpha=0.1, base_params=params).fit(
            x[:200], y[:200], x[200:400], y[200:400])
        coverage.append(model.empirical_coverage(x[400:], y[400:]))
    assert 0.89 <= float(np.mean(coverage)) <= 0.92


@pytest.mark.parametrize("given, threads", [
    ({}, None), ({"n_jobs": 1}, 1),
    ({"n_jobs": 1, "base_params": {"n_estimators": 5, "n_jobs": 2}}, 2)])
def test_every_quantile_is_fitted_with_the_threads_asked_for(given, threads):
    x = np.random.default_rng(0).uniform(0.0, 1.0, (40, 2))
    model = ConformalSeverity(**given).fit(x[:20], x[:20, 0], x[20:], x[20:, 0])
    assert [head.n_jobs for head in (model.q_lo, model.q_med, model.q_hi)] == [threads] * 3
