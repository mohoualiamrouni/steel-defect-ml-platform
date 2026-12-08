"""
Sequential tests: looking at an A/B comparison more than once.

A fixed-sample p-value is valid when the sample size is fixed in advance and the data are
tested once. Testing again as images accumulate, and stopping at the first p < alpha, makes
the type-I error exceed alpha. This module provides two ways of looking more than once. Both
are diagnostics: the promotion gate (``promotion.decide_promotion``) reads neither.

1. The mixture sequential probability ratio test (mSPRT; Robbins 1970) on the mean theta of
   paired differences d_i = y_B,i - y_A,i, one per image seen by both models. For Gaussian
   differences its p-value and confidence sequence hold at every n at once: under H0,
   P(p_n <= alpha for some n) <= alpha, whatever the number of looks and the rule for
   stopping (:class:`MSPRT` gives simulated rates for other differences). It mixes the
   likelihood ratio over a normal prior N(0, mixing_var) on the standardised effect
   theta / sigma:
     - known variance (``sigma_sq``): the Gaussian mixture of Johari, Pekelis & Walsh (2015);
     - unknown variance (the default): the scale-invariant mixture of Lai (1976), a function
       of the one-sample t statistic.
2. O'Brien & Fleming (1979) boundaries for K equally spaced looks, with the constant
   c(K, alpha) computed so that the K looks together have type-I error alpha.

API:
    MSPRT(alpha=0.05, mixing_var=0.01, sigma_sq=None)
        .update(d), .update_batch(ds)   add differences; each call is one look, and returns
                                        {"n", "mean_diff", "p_value", "ci_low", "ci_high",
                                         "rejects_h0"}, also kept in .history
        .p_value                        always-valid p-value: the minimum over the looks
        .ci_low, .ci_high               (1 - alpha) confidence sequence for theta: the
                                        intersection of the looks' intervals
        .log_bayes_factor(theta0)       log of the mixture likelihood ratio at the last look
        .interval()                     the last look's interval alone
    obrien_fleming_constant(n_looks, alpha)        c(K, alpha)
    obrien_fleming_boundary(look, n_looks, alpha)  c(K, alpha) * sqrt(K / look)
    obrien_fleming_decide(z_observed, look, n_looks, alpha)

References:
    Robbins (1970) "Statistical methods related to the law of the iterated logarithm",
        Ann. Math. Statist. 41(5).
    Lai (1976) "On confidence sequences", Ann. Statist. 4(2): the t statistic's
        boundary-crossing probabilities.
    Johari, Pekelis & Walsh (2015) "Always valid inference: bringing sequential analysis
        to A/B testing", arXiv:1512.04922; published as Johari, Koomen, Pekelis & Walsh
        (2022) "Always valid inference: continuous monitoring of A/B tests", Operations
        Research 70(3):1806-1821.
    Perez-Ortiz, Lardy, de Heide & Grunwald (2024) "E-statistics, group invariance and
        anytime-valid testing", Ann. Statist. 52(4):1410-1432.
    O'Brien & Fleming (1979) "A multiple testing procedure for clinical trials",
        Biometrics 35(3).
    Armitage, McPherson & Rowe (1969) "Repeated significance tests on accumulating data",
        J. R. Statist. Soc. A 132(2).
    Jennison & Turnbull (2000) "Group Sequential Methods with Applications to Clinical
        Trials", Chapman & Hall/CRC, chapter 2.
"""
from __future__ import annotations

import functools
import math
from numbers import Integral
from typing import Dict, List, Optional, Tuple

import numpy as np


def _check_alpha(alpha: float) -> float:
    alpha = float(alpha)
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    return alpha


# ---------------------------------------------------------------------------
# mSPRT: always-valid p-value and confidence sequence for paired differences
# ---------------------------------------------------------------------------

class MSPRT:
    """Mixture SPRT for the mean theta of paired differences d_i = y_B,i - y_A,i.

    The test of H0: theta = theta0 is the likelihood ratio Lambda_n mixed over the
    standardised effect delta = (theta - theta0) / sigma ~ N(0, mixing_var), written
    g below. Under H0, Lambda_n is a nonnegative martingale with mean 1, so by Ville's
    inequality P(Lambda_n >= 1 / alpha for some n) <= alpha: the p-value
    min(1, 1 / Lambda_n), and its running minimum over the looks, can be watched at every
    n. Its interval {theta0 : Lambda_n(theta0) < 1 / alpha} is a confidence sequence:
    with probability at least 1 - alpha it holds theta at every n at once, so the
    intersection of the looks' intervals does too.

    - Known variance sigma^2 (Johari et al. 2015, with their tau^2 = g * sigma^2), where
      z = sqrt(n) (mean - theta0) / sigma:
          log Lambda_n = -1/2 log(1 + n g) + n g / (1 + n g) * z^2 / 2.
    - Unknown variance (Lai 1976): the Bayes factor of the same mixture with the right
      Haar prior d(sigma)/sigma on the scale. It depends on the data through the
      one-sample t statistic t = sqrt(n) (mean - theta0) / s only, with nu = n - 1:
          log Lambda_n = -1/2 log(1 + n g)
                         + (nu + 1)/2 * [log(1 + t^2/nu) - log(1 + t^2 / (nu (1 + n g)))].
      It is the likelihood ratio of the scale-invariant part of the data, a test
      martingale under H0 whatever sigma (Perez-Ortiz et al. 2024), and tends to the
      known-variance form as n grows. With g = 0.01 and alpha = 0.05 it rejects nothing
      before 27 differences.

    The variance must not be replaced by the running sample variance in the known-variance
    form: that plug-in ratio is not a martingale, and under continuous monitoring it
    rejects a true H0 far more often than alpha.

    Validity is exact for Gaussian differences and approximate otherwise: at small n the t
    statistic of skewed differences is far from its Gaussian law. In 4,000 simulated runs
    under H0, with a look after each of 2,000 differences, the test rejected in 2.4 % of
    the runs for Gaussian differences, 2.7 % for differences of two Beta(8, 3)
    confidences and 3.5 % for centred exponential ones at g = 0.01, but 8.7 % and 12.8 %
    for the exponential at g = 0.1 and g = 1, where it can reject after a few differences.

    g sets which effects the test detects fastest, not its validity. The default 0.01, a
    standardised effect of about 0.1, is the scale of the effects that a fixed-sample test
    resolves at n of the order of 1,000.

    Args:
        alpha:      level of the test and of the confidence sequence, fixed in advance.
        mixing_var: g, the variance of the normal mixture on the standardised effect.
        sigma_sq:   known variance of the differences; None (default) for the
                    unknown-variance test.
    """

    def __init__(self, alpha: float = 0.05, mixing_var: float = 0.01,
                 sigma_sq: Optional[float] = None) -> None:
        self.alpha = _check_alpha(alpha)
        mixing_var = float(mixing_var)
        if not (math.isfinite(mixing_var) and mixing_var > 0.0):
            raise ValueError(f"mixing_var must be a positive number, got {mixing_var!r}")
        self.mixing_var = mixing_var
        if sigma_sq is not None:
            sigma_sq = float(sigma_sq)
            if not (math.isfinite(sigma_sq) and sigma_sq > 0.0):
                raise ValueError(f"sigma_sq must be a positive number or None, got {sigma_sq!r}")
        self.sigma_sq = sigma_sq
        self.n = 0
        self.mean = 0.0
        self._m2 = 0.0                   # sum of squared deviations from the mean
        self.p_value = 1.0
        self.ci_low = -math.inf
        self.ci_high = math.inf
        self.history: List[Dict] = []

    @property
    def variance(self) -> float:
        """Sample variance of the differences (NaN below two)."""
        return self._m2 / (self.n - 1) if self.n >= 2 else math.nan

    def update(self, d: float) -> Dict:
        """Add one difference and look: see :meth:`update_batch`."""
        return self.update_batch([d])

    def update_batch(self, ds) -> Dict:
        """Add the differences ``ds`` (y_B - y_A, one per image), then look once.

        Returns the look: n, mean_diff (the mean of all differences so far), p_value and
        the interval (ci_low, ci_high), both running over the looks, and rejects_h0
        (p_value <= alpha, equivalently 0 outside the interval).
        """
        ds = np.asarray(ds, dtype=float).ravel()
        if ds.size == 0:
            raise ValueError("update_batch needs at least one difference")
        if not np.isfinite(ds).all():
            raise ValueError("differences must be finite numbers")
        n_new, mean_new = ds.size, float(ds.mean())
        m2_new = float(np.sum((ds - mean_new) ** 2))
        n = self.n + n_new
        shift = mean_new - self.mean
        self.mean += shift * n_new / n
        self._m2 += m2_new + shift * shift * self.n * n_new / n
        self.n = n
        self.p_value = min(self.p_value, math.exp(-max(0.0, self.log_bayes_factor())))
        low, high = self.interval()
        self.ci_low, self.ci_high = max(self.ci_low, low), min(self.ci_high, high)
        look = {"n": self.n, "mean_diff": self.mean, "p_value": self.p_value,
                "ci_low": self.ci_low, "ci_high": self.ci_high,
                "rejects_h0": self.p_value <= self.alpha}
        self.history.append(dict(look))
        return look

    def log_bayes_factor(self, theta0: float = 0.0) -> float:
        """log Lambda_n of H0: theta = theta0 against the mixture, at the last look."""
        n, ng = self.n, self.n * self.mixing_var
        if n == 0:
            return 0.0
        dev = self.mean - float(theta0)
        if self.sigma_sq is not None:
            z2 = n * dev * dev / self.sigma_sq
            return -0.5 * math.log1p(ng) + 0.5 * z2 * ng / (1.0 + ng)
        if n < 2:
            return 0.0                   # one difference says nothing scale-free
        nu = n - 1
        if self._m2 <= 0.0:              # all differences equal
            if dev != 0.0:               # t is infinite: the limit of the ratio
                return 0.5 * nu * math.log1p(ng)
            t2 = 0.0
        else:
            t2 = n * dev * dev / (self._m2 / nu)
        return -0.5 * math.log1p(ng) + 0.5 * (nu + 1) * (
            math.log1p(t2 / nu) - math.log1p(t2 / (nu * (1.0 + ng))))

    def interval(self) -> Tuple[float, float]:
        """The last look's (1 - alpha) interval {theta0 : Lambda_n(theta0) < 1 / alpha}.

        Unbounded while the mixture cannot reach 1 / alpha (small n in the
        unknown-variance test).
        """
        n, ng = self.n, self.n * self.mixing_var
        if n == 0:
            return (-math.inf, math.inf)
        log_k = math.log(1.0 / self.alpha) + 0.5 * math.log1p(ng)
        if self.sigma_sq is not None:
            half = math.sqrt(2.0 * self.sigma_sq / n * (1.0 + ng) / ng * log_k)
            return (self.mean - half, self.mean + half)
        if n < 2:
            return (-math.inf, math.inf)
        nu = n - 1
        # Lambda_n >= 1/alpha  <=>  (1 + u) / (1 + u / (1 + ng)) >= 1 + k, with u = t^2/nu
        # and 1 + k = exp(2 log_k / (nu + 1)); the left side increases to 1 + ng.
        k = math.expm1(2.0 * log_k / (nu + 1))
        if k >= ng:
            return (-math.inf, math.inf)
        u = k * (1.0 + ng) / (ng - k)
        half = math.sqrt(nu * u) * math.sqrt(self._m2 / nu / n)
        return (self.mean - half, self.mean + half)


# ---------------------------------------------------------------------------
# O'Brien-Fleming group-sequential boundaries
# ---------------------------------------------------------------------------

#: Largest number of looks: beyond it the comparison is monitored continuously (MSPRT).
OBF_MAX_LOOKS = 100
#: Step of the integration grid on the score scale (Simpson's rule; the constant is then
#: exact to about 1e-7).
_OBF_STEP = 0.05


def _check_looks(n_looks) -> int:
    if isinstance(n_looks, bool) or not isinstance(n_looks, Integral):
        raise ValueError(f"n_looks must be an integer, got {n_looks!r}")
    if not 1 <= n_looks <= OBF_MAX_LOOKS:
        raise ValueError(f"n_looks must be in [1, {OBF_MAX_LOOKS}], got {n_looks}")
    return int(n_looks)


def _obf_crossing_probability(c: float, n_looks: int) -> float:
    """Probability under H0 that |Z_k| >= c * sqrt(K / k) at some look k <= K.

    The score S_k = sqrt(k) Z_k is a Gaussian random walk with N(0, 1) steps, and the
    boundary is the constant band |S_k| >= c sqrt(K). The density of S_k on the paths that
    stayed inside the band is integrated look by look (Armitage, McPherson & Rowe 1969).
    """
    from scipy.stats import norm
    b = c * math.sqrt(n_looks)
    m = max(101, 2 * math.ceil(b / _OBF_STEP) + 1)        # odd, for Simpson's rule
    s = np.linspace(-b, b, m)
    w = np.full(m, 2.0)
    w[1:-1:2] = 4.0
    w[0] = w[-1] = 1.0
    w *= (s[1] - s[0]) / 3.0
    kernel = norm.pdf(s[:, None] - s[None, :]) * w[None, :]
    density = norm.pdf(s)                                  # S_1, inside the band
    for _ in range(n_looks - 1):
        density = kernel @ density
    return 1.0 - float(w @ density)


@functools.lru_cache(maxsize=256)
def _obf_constant(n_looks: int, alpha: float) -> float:
    from scipy.optimize import brentq
    from scipy.stats import norm
    single = float(norm.isf(alpha / 2.0))
    if n_looks == 1:
        return single
    # The last look alone has type-I error alpha at c = z_{alpha/2}, and Bonferroni over
    # the K looks bounds it by alpha at z_{alpha/(2K)}: the root lies between.
    return float(brentq(lambda c: _obf_crossing_probability(c, n_looks) - alpha,
                        single, float(norm.isf(alpha / (2.0 * n_looks))), xtol=1e-10))


def obrien_fleming_constant(n_looks: int, alpha: float = 0.05) -> float:
    """O'Brien-Fleming constant c(K, alpha) for K equally spaced looks.

    The two-sided boundary at look k is c * sqrt(K / k), and c solves
    P_H0(|Z_k| >= c sqrt(K / k) for some k <= K) = alpha. c(1, alpha) = z_{alpha/2};
    at alpha = 0.05, c = 1.977, 2.004, 2.024, 2.040 and 2.087 for K = 2, 3, 4, 5 and 10.
    """
    return _obf_constant(_check_looks(n_looks), _check_alpha(alpha))


def obrien_fleming_boundary(look: int, n_looks: int, alpha: float = 0.05) -> float:
    """Two-sided O'Brien-Fleming critical z-value at look ``look`` of ``n_looks``.

    c(K, alpha) * sqrt(K / k) (:func:`obrien_fleming_constant`): strict at early looks,
    and above z_{alpha/2} at the last, which pays for the earlier looks. The looks must be
    equally spaced in information (the same number of new images each time).

    Args:
        look:    1-indexed look number (1 <= look <= n_looks).
        n_looks: total number of planned looks.
        alpha:   type-I error of the K looks together.
    """
    n_looks = _check_looks(n_looks)
    if isinstance(look, bool) or not isinstance(look, Integral) or not 1 <= look <= n_looks:
        raise ValueError(f"look must be an integer in [1, {n_looks}], got {look!r}")
    return obrien_fleming_constant(n_looks, alpha) * math.sqrt(n_looks / int(look))


def obrien_fleming_decide(
    z_observed: float,
    look: int,
    n_looks: int,
    alpha: float = 0.05,
) -> Dict:
    """One O'Brien-Fleming look: does |z_observed| reach the boundary?

    Returns look, n_looks, z_observed, z_critical, alpha and rejects_h0
    (|z_observed| >= z_critical: reject H0 and stop; otherwise go on to the next look).
    """
    z = float(z_observed)
    if math.isnan(z):
        raise ValueError("z_observed is NaN")
    z_crit = obrien_fleming_boundary(look, n_looks, alpha)
    return {
        "look":       int(look),
        "n_looks":    int(n_looks),
        "z_observed": z,
        "z_critical": z_crit,
        "alpha":      float(alpha),
        "rejects_h0": bool(abs(z) >= z_crit),
    }
