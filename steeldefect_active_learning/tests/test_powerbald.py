"""PowerBALD draws with the power rule of Kirsch et al. (2023), p ∝ score ** (1 / temperature).

The draws are compared with the probabilities they should have; the tolerances are about six
standard errors of the frequencies, and the seeds are fixed.
"""
from __future__ import annotations

from collections import Counter

import numpy as np
import pytest
import torch

import steeldefect_active_learning.active_learning.uncertainty_batch as ub
from steeldefect_active_learning.active_learning.candidate_selector import select_candidates

N_DRAWS = 20_000


def frequencies(scores, k, temperature, n=N_DRAWS, seed=0):
    rng = np.random.default_rng(seed)
    counts = Counter()
    for _ in range(n):
        counts.update(ub._power_acquisition(np.asarray(scores), k, temperature, rng).tolist())
    return np.array([counts[i] / n for i in range(len(scores))])


def test_one_draw_follows_the_power_rule_not_the_softmax():
    scores = np.array([1.0, 2.0, 4.0, 0.5])
    power = scores / scores.sum()                       # β = 1: 0.133, 0.267, 0.533, 0.067
    softmax = np.exp(scores) / np.exp(scores).sum()     # what the former weights gave: 0.84 on index 2
    freq = frequencies(scores, k=1, temperature=1.0)
    assert np.abs(freq - power).max() < 0.02
    assert np.abs(freq - softmax).max() > 0.25


def test_beta_is_the_inverse_temperature():
    scores = np.array([1.0, 2.0, 4.0])
    expected = scores ** 2 / (scores ** 2).sum()        # temperature 0.5 → β = 2
    assert np.abs(frequencies(scores, k=1, temperature=0.5) - expected).max() < 0.02


def test_two_draws_without_replacement_are_successive_draws():
    # Gumbel-top-k gives the order of successive draws: P(i then j) = p_i p_j / (1 - p_i).
    scores = np.array([1.0, 2.0, 3.0])
    p = scores / scores.sum()
    rng = np.random.default_rng(1)
    pairs = Counter(tuple(ub._power_acquisition(scores, 2, 1.0, rng).tolist())
                    for _ in range(N_DRAWS))
    for (i, j), count in pairs.items():
        assert i != j
        assert abs(count / N_DRAWS - p[i] * p[j] / (1 - p[i])) < 0.02
    assert len(pairs) == 6


def test_temperature_near_zero_gives_the_top_k():
    scores = np.array([0.30, 0.90, 0.10, 0.85, 0.50, 0.05])
    rng = np.random.default_rng(2)
    for _ in range(200):
        picked = ub._power_acquisition(scores, 3, 1e-3, rng)
        assert picked.tolist() == [1, 3, 4]


def test_large_temperature_draws_uniformly_among_positive_scores():
    scores = np.array([0.9, 0.1, 0.0, 0.5])
    freq = frequencies(scores, k=1, temperature=1e3)
    assert freq[2] == 0.0
    assert np.abs(freq[[0, 1, 3]] - 1 / 3).max() < 0.02


def test_zero_scores_are_drawn_last_and_uniformly():
    scores = np.array([0.5, 0.0, 0.0, 0.2])
    rng = np.random.default_rng(3)
    third = Counter()
    for _ in range(4_000):
        picked = ub._power_acquisition(scores, 3, 1.0, rng).tolist()
        assert sorted(picked[:2]) == [0, 3]
        third[picked[2]] += 1
    assert set(third) == {1, 2}
    assert abs(third[1] / 4_000 - 0.5) < 0.05


def test_rounding_below_zero_counts_as_zero_and_real_negatives_raise():
    rng = np.random.default_rng(4)
    assert ub._power_acquisition(np.array([-1e-9, 0.3]), 1, 1.0, rng).tolist() == [1]
    with pytest.raises(ValueError, match="non-negative"):
        ub._power_acquisition(np.array([-0.1, 0.3]), 1, 1.0, rng)
    with pytest.raises(ValueError, match="finite"):
        ub._power_acquisition(np.array([np.nan, 0.3]), 1, 1.0, rng)
    with pytest.raises(ValueError, match="temperature"):
        ub._power_acquisition(np.array([0.2, 0.3]), 1, 0.0, rng)


def test_select_candidates_returns_distinct_paths_with_the_power_rule():
    scores = {"a": 1.0, "b": 2.0, "c": 4.0, "d": 0.5}
    counts = Counter()
    for seed in range(4_000):
        picked = select_candidates(scores, {}, labeling_budget=1, method="powerbald",
                                   random_state=seed)
        counts.update(picked)
    for path, s in scores.items():
        assert abs(counts[path] / 4_000 - s / 7.5) < 0.05
    two = select_candidates(scores, {}, labeling_budget=2, method="powerbald", random_state=0)
    assert len(set(two)) == 2


def test_compute_powerbald_scores_draws_with_the_bald_scores(monkeypatch):
    # Two classes, eight posterior samples: image 0 has the highest BALD, image 2 none.
    T = 8
    probs = torch.zeros(3, T, 2)
    for t in range(T):
        a = 0.95 if t < 4 else 0.05
        b = 0.9 if t % 2 == 0 else 0.1
        probs[0, t] = torch.tensor([a, 1 - a])
        probs[1, t] = torch.tensor([b, 1 - b])
        probs[2, t] = torch.tensor([0.5, 0.5])
    monkeypatch.setattr(ub, "_mc_probability_tensor", lambda *a, **k: (probs, ["0", "1", "2"]))
    bald = ub._individual_bald(probs).numpy()
    expected = np.clip(bald, 0, None) / np.clip(bald, 0, None).sum()
    counts = Counter()
    for seed in range(2_000):
        counts.update(ub.compute_powerbald_scores(None, None, batch_size=1, random_state=seed))
    assert counts["2"] == 0
    assert abs(counts["0"] / 2_000 - expected[0]) < 0.07
