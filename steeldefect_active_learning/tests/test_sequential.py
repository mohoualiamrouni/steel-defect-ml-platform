"""Tests of the sequential tests: the mSPRT and the O'Brien-Fleming boundaries."""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import integrate, stats

from steeldefect_active_learning.ab_testing.sequential import (
    MSPRT,
    OBF_MAX_LOOKS,
    obrien_fleming_boundary,
    obrien_fleming_constant,
    obrien_fleming_decide,
)

ALPHA = 0.05


def _log_bf_prefixes(d, g, sigma_sq=None, plug_in=False):
    """log Lambda_n of H0: theta = 0 after every prefix of each row of ``d``: the closed
    forms of MSPRT, vectorised to simulate a look after every difference (-inf where the
    test has nothing to say: n = 1 without a known variance)."""
    n = np.arange(1, d.shape[-1] + 1, dtype=float)
    s1 = np.cumsum(d, axis=-1)
    mean = s1 / n
    with np.errstate(divide="ignore", invalid="ignore"):
        var = (np.cumsum(d * d, axis=-1) - s1 * mean) / (n - 1.0)
        if sigma_sq is not None or plug_in:
            z2 = n * mean ** 2 / (var if plug_in else sigma_sq)
            log_bf = -0.5 * np.log1p(n * g) + 0.5 * z2 * n * g / (1.0 + n * g)
        else:
            t2 = n * mean ** 2 / var
            nu = n - 1.0
            log_bf = -0.5 * np.log1p(n * g) + 0.5 * n * (
                np.log1p(t2 / nu) - np.log1p(t2 / (nu * (1.0 + n * g))))
    return np.where(np.isfinite(log_bf), log_bf, -np.inf)


def _monitored_rejection_rate(draw, g, runs=2_000, n_max=1_000, seed=0, **kwargs):
    """Fraction of runs under H0 in which the test rejects at some look."""
    d = draw(np.random.default_rng(seed), (runs, n_max))
    return float((_log_bf_prefixes(d, g, **kwargs) >= math.log(1.0 / ALPHA)).any(axis=1).mean())


def _with_t(t, n):
    """n differences whose one-sample t statistic is exactly t."""
    e = np.random.default_rng(n).normal(size=n)
    e = (e - e.mean()) / e.std(ddof=1)
    return e + t / math.sqrt(n)


class TestMSPRTFormulas:
    def test_known_variance_is_the_mixture_of_johari_et_al(self, rng):
        sigma_sq, g = 0.04, 0.3
        d = rng.normal(0.05, 0.2, 40)
        test = MSPRT(mixing_var=g, sigma_sq=sigma_sq)
        test.update_batch(d)
        tau_sq, n = g * sigma_sq, 40
        for theta0 in (0.0, 0.05, -0.1):
            expected = (0.5 * math.log(sigma_sq / (sigma_sq + n * tau_sq))
                        + n ** 2 * tau_sq * (d.mean() - theta0) ** 2
                        / (2 * sigma_sq * (sigma_sq + n * tau_sq)))
            assert test.log_bayes_factor(theta0) == pytest.approx(expected, rel=1e-12)

    @pytest.mark.parametrize("n", [2, 3, 10, 100])
    @pytest.mark.parametrize("g", [0.01, 1.0])
    def test_the_t_mixture_is_a_likelihood_ratio(self, n, g):
        # Under H0, t has Student's law with n - 1 degrees of freedom whatever sigma: a
        # likelihood ratio of t integrates to 1 against it, which makes Lambda_n a
        # martingale with mean 1, the premise of Ville's inequality.
        def weighted(t):
            test = MSPRT(mixing_var=g)
            test.update_batch(_with_t(t, n))
            return math.exp(test.log_bayes_factor()) * stats.t.pdf(t, n - 1)

        total, _ = integrate.quad(weighted, -np.inf, np.inf, limit=400)
        assert total == pytest.approx(1.0, abs=1e-6)

    def test_the_t_mixture_tends_to_the_known_variance_form(self):
        n, g, t = 1_000_000, 0.01, 4.0
        d = _with_t(t, n)
        unknown, known = MSPRT(mixing_var=g), MSPRT(mixing_var=g, sigma_sq=float(d.var(ddof=1)))
        unknown.update_batch(d)
        known.update_batch(d)
        assert unknown.log_bayes_factor() == pytest.approx(known.log_bayes_factor(), rel=1e-4)

    def test_the_vectorised_forms_used_below_are_the_class(self, rng):
        d = rng.normal(0.1, 1.0, 60)
        for kwargs in ({}, {"sigma_sq": 0.9}):
            reference = _log_bf_prefixes(d, 0.05, **kwargs)
            for n in (1, 2, 3, 10, 60):
                test = MSPRT(mixing_var=0.05, **kwargs)
                test.update_batch(d[:n])
                if n == 1 and not kwargs:
                    assert test.log_bayes_factor() == 0.0 and reference[0] == -np.inf
                else:
                    assert test.log_bayes_factor() == pytest.approx(reference[n - 1], rel=1e-10)

    @pytest.mark.parametrize("sigma_sq", [None, 0.04])
    @pytest.mark.parametrize("n", [27, 40, 500, 5_000])
    def test_the_interval_is_the_set_the_test_does_not_reject(self, rng, sigma_sq, n):
        test = MSPRT(sigma_sq=sigma_sq)
        test.update_batch(rng.normal(0.02, 0.2, n))
        low, high = test.interval()
        for edge in (low, high):
            assert test.log_bayes_factor(edge) == pytest.approx(math.log(1 / ALPHA), abs=1e-9)
        assert test.log_bayes_factor(test.mean) < math.log(1 / ALPHA)

    def test_the_interval_was_never_unbounded_at_large_n(self, rng):
        # The old interval added +1/2 log(sigma^2 / (sigma^2 + n tau^2)) where the
        # inversion subtracts it, and returned (-inf, inf) from about n = 20 on.
        test = MSPRT()
        test.update_batch(rng.normal(0.02, 0.2, 2_000))
        assert -0.02 < test.ci_low < 0.02 < test.ci_high < 0.06

    def test_scale_invariance(self, rng):
        d = rng.normal(0.03, 0.1, 300)
        small, large = MSPRT(), MSPRT()
        small.update_batch(d)
        large.update_batch(7.5 * d)
        assert large.p_value == pytest.approx(small.p_value, rel=1e-10)
        assert large.ci_low == pytest.approx(7.5 * small.ci_low, rel=1e-10)
        assert large.ci_high == pytest.approx(7.5 * small.ci_high, rel=1e-10)

    def test_it_cannot_reject_before_27_differences(self):
        # At g = 0.01, Lambda_n is at most (1 + n g)^((n - 1)/2) (t infinite): 18.0 at
        # n = 26 and 22.4 at n = 27, against 1 / alpha = 20.
        for n, rejects in ((26, False), (27, True)):
            test = MSPRT()
            look = test.update_batch(np.full(n, 0.25))
            assert look["rejects_h0"] is rejects
            assert (look["ci_low"], look["ci_high"]) == ((0.25, 0.25) if rejects
                                                          else (-math.inf, math.inf))

    def test_one_difference_says_nothing_without_a_known_variance(self):
        look = MSPRT().update(5.0)
        assert look["p_value"] == 1.0 and look["ci_low"] == -math.inf and look["ci_high"] == math.inf

    def test_all_differences_zero(self):
        look = MSPRT().update_batch(np.zeros(100))
        assert look["p_value"] == 1.0 and not look["rejects_h0"]

    def test_looks_keep_the_running_minimum_and_the_intersection(self, rng):
        test, looks = MSPRT(), []
        for size in (40, 10, 200, 3, 500, 50):
            looks.append(test.update_batch(rng.normal(0.15, 1.0, size)))
            low, high = test.interval()
            assert test.p_value <= math.exp(-max(0.0, test.log_bayes_factor())) + 1e-15
            assert test.ci_low >= low and test.ci_high <= high
        assert test.history == looks
        p, lows, highs = ([look[k] for look in looks] for k in ("p_value", "ci_low", "ci_high"))
        assert p == sorted(p, reverse=True) and lows == sorted(lows) and highs == sorted(highs, reverse=True)
        for look in looks:
            assert look["rejects_h0"] is (look["p_value"] <= ALPHA)
            assert look["rejects_h0"] is not (look["ci_low"] < 0.0 < look["ci_high"])
        assert not looks[0]["rejects_h0"] and looks[-1]["rejects_h0"]

    def test_batches_give_the_statistics_of_one_batch(self, rng):
        d = rng.normal(0.4, 2.0, 1_000)
        one, many = MSPRT(), MSPRT()
        one.update_batch(d)
        for chunk in np.array_split(d, [1, 2, 10, 333, 334, 900]):
            many.update_batch(chunk)
        assert many.n == one.n == 1_000
        assert many.mean == pytest.approx(d.mean(), rel=1e-12)
        assert many.variance == pytest.approx(d.var(ddof=1), rel=1e-10)
        assert many.log_bayes_factor() == pytest.approx(one.log_bayes_factor(), rel=1e-9)

    def test_a_large_effect_is_detected(self, rng):
        assert MSPRT().update_batch(rng.normal(0.2, 1.0, 1_000))["rejects_h0"]

    @pytest.mark.parametrize("kwargs", [
        {"alpha": 0.0}, {"alpha": 1.0}, {"mixing_var": 0.0}, {"mixing_var": -1.0},
        {"mixing_var": math.inf}, {"mixing_var": math.nan}, {"sigma_sq": 0.0},
        {"sigma_sq": -0.5}, {"sigma_sq": math.nan},
    ])
    def test_invalid_parameters_raise(self, kwargs):
        with pytest.raises(ValueError):
            MSPRT(**kwargs)

    @pytest.mark.parametrize("batch", [[], [0.1, math.nan], [math.inf]])
    def test_invalid_differences_raise(self, batch):
        with pytest.raises(ValueError):
            MSPRT().update_batch(batch)


class TestMSPRTErrorRates:
    @pytest.mark.parametrize("g", [0.01, 1.0])
    @pytest.mark.parametrize("sigma_sq", [None, 0.01])
    def test_a_look_after_every_difference_keeps_the_type_one_error(self, g, sigma_sq):
        rate = _monitored_rejection_rate(lambda rng, size: rng.normal(0.0, 0.1, size), g,
                                         sigma_sq=sigma_sq)
        assert rate <= ALPHA

    def test_bounded_confidence_differences(self):
        # Differences of two Beta(8, 3) confidences: bounded and not Gaussian.
        rate = _monitored_rejection_rate(
            lambda rng, size: rng.beta(8, 3, size) - rng.beta(8, 3, size), 0.01)
        assert rate <= ALPHA

    def test_the_running_variance_does_not_replace_a_known_one(self):
        # The plug-in ratio the module used to compute: not a martingale.
        rate = _monitored_rejection_rate(lambda rng, size: rng.normal(0.0, 0.1, size), 1.0,
                                         plug_in=True)
        assert rate > 3 * ALPHA

    def test_skewed_differences_are_the_documented_limit(self):
        # Exact for Gaussian differences only: centred exponential differences break the
        # level when the mixture allows rejections after a few differences (g = 1), not
        # at the default g = 0.01, which cannot reject before 27.
        def draw(rng, size):
            return rng.exponential(1.0, size) - 1.0

        assert _monitored_rejection_rate(draw, 1.0) > 2 * ALPHA
        assert _monitored_rejection_rate(draw, 0.01) <= ALPHA


class TestOBrienFleming:
    @pytest.mark.parametrize("n_looks, published", [
        (2, 1.977), (3, 2.004), (4, 2.024), (5, 2.040), (10, 2.087),
    ])
    def test_constants_match_the_published_values(self, n_looks, published):
        # c(K, 0.05) of O'Brien & Fleming's test (Jennison & Turnbull 2000, chapter 2).
        assert obrien_fleming_constant(n_looks, 0.05) == pytest.approx(published, abs=5e-4)

    def test_a_single_look_is_the_fixed_sample_test(self):
        assert obrien_fleming_constant(1, 0.05) == pytest.approx(stats.norm.isf(0.025), rel=1e-15)
        assert obrien_fleming_boundary(1, 1) == obrien_fleming_constant(1)

    @pytest.mark.parametrize("n_looks, alpha, runs", [
        (5, 0.05, 400_000), (3, 0.01, 400_000), (20, 0.05, 200_000),
    ])
    def test_the_looks_together_have_type_one_error_alpha(self, n_looks, alpha, runs):
        z = np.cumsum(np.random.default_rng(7).standard_normal((runs, n_looks)), axis=1) \
            / np.sqrt(np.arange(1, n_looks + 1))
        bounds = [obrien_fleming_boundary(k, n_looks, alpha) for k in range(1, n_looks + 1)]
        rate = (np.abs(z) >= bounds).any(axis=1).mean()
        assert abs(rate - alpha) < 5 * math.sqrt(alpha * (1 - alpha) / runs)

    def test_the_uncalibrated_boundary_exceeds_alpha(self):
        # z_{alpha/2} sqrt(K / k), the boundary this module used to return: 6 % at K = 5.
        runs, n_looks = 400_000, 5
        z = np.cumsum(np.random.default_rng(7).standard_normal((runs, n_looks)), axis=1) \
            / np.sqrt(np.arange(1, n_looks + 1))
        naive = stats.norm.isf(0.025) * np.sqrt(n_looks / np.arange(1, n_looks + 1))
        assert (np.abs(z) >= naive).any(axis=1).mean() > 0.058

    def test_the_boundary_is_strict_early(self):
        bounds = [obrien_fleming_boundary(k, 4) for k in range(1, 5)]
        assert bounds == sorted(bounds, reverse=True)
        assert bounds[0] == pytest.approx(2 * bounds[-1], rel=1e-12)
        assert bounds[-1] == obrien_fleming_constant(4) > stats.norm.isf(0.025)

    @pytest.mark.parametrize("look, n_looks", [
        (0, 4), (5, 4), (1.5, 4), (True, 4), (1, 0), (1, OBF_MAX_LOOKS + 1), (1, 2.0),
    ])
    def test_invalid_looks_raise(self, look, n_looks):
        with pytest.raises(ValueError):
            obrien_fleming_boundary(look, n_looks)

    @pytest.mark.parametrize("alpha", [0.0, 1.0, -0.1])
    def test_invalid_alpha_raises(self, alpha):
        with pytest.raises(ValueError):
            obrien_fleming_constant(3, alpha)

    def test_decide(self):
        early = obrien_fleming_decide(z_observed=2.5, look=1, n_looks=4)
        final = obrien_fleming_decide(z_observed=-2.1, look=4, n_looks=4)
        assert early["rejects_h0"] is False and early["z_critical"] > 4.0
        assert final["rejects_h0"] is True and "decision" not in final
        assert obrien_fleming_decide(math.inf, 1, 1)["rejects_h0"] is True
        with pytest.raises(ValueError):
            obrien_fleming_decide(math.nan, 1, 1)
