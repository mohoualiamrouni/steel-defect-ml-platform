"""The silhouette's confidence interval in P2 and flatness: a delete-d jackknife over subsets."""
import numpy as np
import pytest
from scipy.stats import norm
from sklearn.metrics import silhouette_score

from defect_clustering.clustering import metrics as p2
from flatness_clustering.clustering import metrics as flatness

MODULES = [pytest.param(p2, id="p2"), pytest.param(flatness, id="flatness")]


def _blobs(n=200, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 3, n)
    return (rng.normal(0.0, 2.0, (3, 4))[y] + rng.normal(0.0, 1.0, (n, 4))).astype(np.float32), y


@pytest.mark.parametrize("module", MODULES)
def test_the_spread_of_the_subsets_is_widened_to_the_sample(module):
    # sd(subset scores) * sqrt((1/n) / (1/k - 1/n)): twice the spread with 80% subsets.
    X, y = _blobs()
    out = module.bootstrap_silhouette(X, y, n_bootstrap=40, sample_frac=0.8, random_state=3)
    n, k = 200, 160
    se = np.std(out["scores_list"], ddof=1) * np.sqrt((1 / n) / (1 / k - 1 / n))
    assert np.sqrt((1 / n) / (1 / k - 1 / n)) == pytest.approx(2.0)
    assert out["se"] == pytest.approx(se, rel=1e-12)
    assert out["estimate"] == pytest.approx(silhouette_score(X, y), rel=1e-6)
    z = norm.ppf(0.975)
    assert (out["ci_low"], out["ci_high"]) == pytest.approx(
        (out["estimate"] - z * se, out["estimate"] + z * se), rel=1e-12)
    assert out["n_subsets"] == 40 and out["std"] == pytest.approx(np.std(out["scores_list"], ddof=1))


def test_a_p2_subset_is_a_random_draw_of_k_items():
    X, y = _blobs()
    out = p2.bootstrap_silhouette(X, y, n_bootstrap=5, random_state=11, n_jobs=1)
    idx = np.random.default_rng(11).choice(200, size=160, replace=False)
    assert out["scores_list"][0] == pytest.approx(silhouette_score(X[idx], y[idx]), rel=1e-6)


def test_a_capped_score_widens_the_spread_less():
    # n = 200 items, a score on m = 100 of them and subsets of k = 100: the factor is
    # sqrt((1/100) / (1/100 - 1/200)) = sqrt(2).
    X, y = _blobs()
    out = p2.bootstrap_silhouette(X, y, n_bootstrap=30, max_samples=100, random_state=1, n_jobs=1)
    assert out["se"] == pytest.approx(np.std(out["scores_list"], ddof=1) * np.sqrt(2.0), rel=1e-12)
    assert out["estimate"] == pytest.approx(p2.compute_silhouette(X, y, max_samples=100,
                                                                  random_state=1))


@pytest.mark.parametrize("module", MODULES)
def test_noise_is_left_out(module):
    # 40 noise items (label -1): n is the 160 clustered items, the subsets have 128.
    X, y = _blobs()
    y = y.copy()
    y[:40] = -1
    out = module.bootstrap_silhouette(X, y, n_bootstrap=10, random_state=2)
    assert out["estimate"] == pytest.approx(silhouette_score(X[40:], y[40:]), rel=1e-6)
    assert out["se"] == pytest.approx(
        np.std(out["scores_list"], ddof=1) * np.sqrt((1 / 160) / (1 / 128 - 1 / 160)), rel=1e-12)


@pytest.mark.parametrize("module", MODULES)
@pytest.mark.parametrize("case", ["one_cluster", "whole_sample"])
def test_no_interval_when_it_cannot_be_measured(module, case):
    X, y = _blobs()
    if case == "one_cluster":
        out = module.bootstrap_silhouette(X, np.zeros(200, dtype=int), n_bootstrap=5)
    else:  # subsets of all the items do not vary
        out = module.bootstrap_silhouette(X, y, n_bootstrap=5, sample_frac=1.0)
    assert np.isnan(out["ci_low"]) and np.isnan(out["ci_high"]) and np.isnan(out["se"])
