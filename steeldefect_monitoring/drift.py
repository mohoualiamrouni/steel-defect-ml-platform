"""A kernel two-sample test between a reference cohort of embeddings and a current one.

The statistic is the unbiased estimate of the squared maximum mean discrepancy (Gretton et al.,
2012),

    MMD^2 = sum_{i != j in R} k_ij / (m (m - 1)) + sum_{i != j in C} k_ij / (n (n - 1))
            - 2 sum_{i in R, j in C} k_ij / (m n),

under the Gaussian kernel k_ij = exp(-|x_i - x_j|^2 / (c * med)), where med is the median of
the squared distances between the pairs i < j of the two cohorts pooled. With several bandwidth
multipliers c, each bandwidth's statistic is standardised by the mean and the standard deviation
of its values over the observed split and the permuted ones, and the statistic is their maximum
(an aggregated test in the spirit of Schrab et al., 2023): no single bandwidth has to be chosen,
and a drift that one scale of the embedding shows (the median heuristic gave up most of the power
on blur in the design review) is not lost. The p-value is that of a permutation test:
p = (1 + #{permuted statistic >= observed}) / (B + 1).

The kernels depend on the pooled set only, the same permutations score every bandwidth, and the
standardisation treats the observed split like the permuted ones, so the test is exact at any
level when the pooled points are exchangeable (their order says nothing about them). Cohorts made
of whole near-duplicate units or whole coils, as a time window gives them, are not
(:mod:`.streams`): pass the units or the coils (``reference_groups``, ``current_groups``), and
the permutations then move whole groups between the cohorts, which is exact when the groups are
exchangeable.

The kernel matrix of the pooled set is computed once per bandwidth; each permutation's statistic
is then a quadratic form in an indicator vector, and B permutations a product of the kernel
matrix with a matrix of B indicator columns. ``steeldefect_platform.drift.mmd_drift``, which
recomputes the kernels at each permutation, is left as it is for the OBT's CNN cohorts.
"""
from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np

#: Permutations scored per matrix product (memory: n x CHUNK floats per bandwidth).
CHUNK = 128
#: A permuted statistic within TIE of the observed one counts as reaching it. A permutation that
#: reproduces the observed split gives the same statistic up to the rounding of a product over
#: other columns (about 1e-17 here); uncounted, such ties made the p-value of a grouped test with
#: ten possible splits 1/4001 where it is 1/10. Distinct splits differ by far more.
TIE = 1e-12
#: The monitor's bandwidth multipliers c (kernel exp(-d^2 / (c med))): from a sixteenth of the
#: median squared distance to twice it.
BANDWIDTHS: Tuple[float, ...] = (1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0, 2.0)


def squared_distances(z: np.ndarray) -> np.ndarray:
    """The pairwise squared Euclidean distances between the rows of ``z`` (float64)."""
    z = np.asarray(z, np.float64)
    norms = np.einsum("ij,ij->i", z, z)
    d2 = norms[:, None] + norms[None, :] - 2.0 * (z @ z.T)
    np.maximum(d2, 0.0, out=d2)
    np.fill_diagonal(d2, 0.0)
    return d2


def median_squared_distance(d2: np.ndarray) -> float:
    """The median of the squared distances between the pairs i < j."""
    median = float(np.median(d2[np.triu_indices(len(d2), k=1)]))
    if not median > 0:
        raise ValueError("the pooled cohorts have no two distinct points")
    return median


def median_gamma(d2: np.ndarray) -> float:
    """1 / the median squared distance (the median heuristic, multiplier 1)."""
    return 1.0 / median_squared_distance(d2)


def _statistics(kernel0: np.ndarray, row_sums: np.ndarray, total: float,
                indicators: np.ndarray) -> np.ndarray:
    """Unbiased MMD^2 for each column of ``indicators`` (1 = reference), from the kernel matrix
    with a zero diagonal, its row sums and its total. The cohorts' sizes may differ from one
    column to the next (whole groups moved)."""
    a = indicators.astype(np.float64)
    m = a.sum(axis=0)
    n = len(a) - m
    within_ref = np.einsum("ij,ij->j", a, kernel0 @ a)
    ref_rows = row_sums @ a
    cross = ref_rows - within_ref
    within_cur = total - 2.0 * ref_rows + within_ref
    return within_ref / (m * (m - 1)) + within_cur / (n * (n - 1)) - 2.0 * cross / (m * n)


def _grouping(reference_groups, current_groups, m: int, n: int):
    """The pooled rows' group numbers, the reference's number of groups and the number of
    groups, or None without groups."""
    if reference_groups is None and current_groups is None:
        return None
    if reference_groups is None or current_groups is None:
        raise ValueError("give the groups of both cohorts or of neither")
    ref_g, cur_g = np.asarray(reference_groups), np.asarray(current_groups)
    if len(ref_g) != m or len(cur_g) != n:
        raise ValueError("one group per row")
    if set(ref_g.tolist()) & set(cur_g.tolist()):
        raise ValueError("a group may not be in both cohorts: its rows would be split")
    groups, pooled = np.unique(np.r_[ref_g, cur_g], return_inverse=True)
    m_groups = len(np.unique(ref_g))
    if m_groups < 2 or len(groups) - m_groups < 2:
        raise ValueError("each cohort needs at least two groups")
    return pooled, m_groups, len(groups)


@dataclass(frozen=True)
class MMDResult:
    """``statistic``: the MMD^2 with one bandwidth, the largest standardised MMD^2 with several;
    ``mmd2``: the observed MMD^2 at each bandwidth multiplier of ``bandwidths``."""
    statistic: float
    p_value: float
    median_squared_distance: float
    bandwidths: Tuple[float, ...]
    mmd2: Tuple[float, ...]
    permutations: int
    n_reference: int
    n_current: int
    grouped: bool = False

    @property
    def gamma(self) -> float:
        """The kernel's 1 / (c med) with one bandwidth."""
        if len(self.bandwidths) != 1:
            raise ValueError("several bandwidths")
        return 1.0 / (self.bandwidths[0] * self.median_squared_distance)

    def drift(self, alpha: float) -> bool:
        return self.p_value <= alpha


def mmd_test(reference: np.ndarray, current: np.ndarray, permutations: int = 500,
             rng: Optional[np.random.Generator] = None, reference_groups=None,
             current_groups=None, bandwidths: Sequence[float] = (1.0,)) -> MMDResult:
    """The permutation MMD test of ``reference`` (m x d) against ``current`` (n x d). With the
    rows' groups (near-duplicate units, coils), each permutation moves whole groups: as many to
    the reference as it holds. With several bandwidth multipliers, the aggregated statistic."""
    reference, current = np.asarray(reference, np.float64), np.asarray(current, np.float64)
    m, n = len(reference), len(current)
    if m < 2 or n < 2 or reference.shape[1:] != current.shape[1:]:
        raise ValueError(f"cohorts of {reference.shape} and {current.shape}: at least two rows "
                         f"of one dimension each")
    if permutations < 1:
        raise ValueError("at least one permutation")
    bandwidths = tuple(float(c) for c in bandwidths)
    if not bandwidths or min(bandwidths) <= 0 or len(set(bandwidths)) != len(bandwidths):
        raise ValueError(f"bandwidth multipliers {bandwidths}: distinct and positive")
    grouping = _grouping(reference_groups, current_groups, m, n)
    rng = rng if rng is not None else np.random.default_rng()
    d2 = squared_distances(np.vstack([reference, current]))
    median = median_squared_distance(d2)
    kernels = []
    for c in bandwidths:
        kernel0 = np.exp(-d2 / (c * median))
        np.fill_diagonal(kernel0, 0.0)
        row_sums = kernel0.sum(axis=1)
        kernels.append((kernel0, row_sums, float(row_sums.sum())))
    labels = np.r_[np.ones(m, dtype=bool), np.zeros(n, dtype=bool)]
    observed = np.array([_statistics(k, r, t, labels[:, None])[0] for k, r, t in kernels])

    def permuted() -> np.ndarray:
        if grouping is None:
            return rng.permutation(labels)
        pooled, m_groups, n_groups = grouping
        chosen = np.zeros(n_groups, dtype=bool)
        chosen[rng.permutation(n_groups)[:m_groups]] = True
        return chosen[pooled]

    values = np.empty((len(bandwidths), permutations))
    for start in range(0, permutations, CHUNK):
        size = min(CHUNK, permutations - start)
        columns = np.stack([permuted() for _ in range(size)], axis=1)
        for j, (k, r, t) in enumerate(kernels):
            values[j, start:start + size] = _statistics(k, r, t, columns)
    if len(bandwidths) == 1:
        statistic, null = float(observed[0]), values[0]
    else:
        every = np.concatenate([observed[:, None], values], axis=1)
        spread = every.std(axis=1)
        spread[spread == 0] = 1.0
        standard = (every - every.mean(axis=1, keepdims=True)) / spread[:, None]
        best = standard.max(axis=0)
        statistic, null = float(best[0]), best[1:]
    exceed = int((null >= statistic - TIE).sum())
    return MMDResult(statistic=statistic, p_value=(1 + exceed) / (permutations + 1),
                     median_squared_distance=median, bandwidths=bandwidths,
                     mmd2=tuple(float(v) for v in observed), permutations=int(permutations),
                     n_reference=m, n_current=n, grouped=grouping is not None)


#: The statistic's name in ``steeldefect.drift_checks``; the row appends what was permuted.
STATISTIC = "mmd2_unbiased_gaussian_max_standardised_over_bandwidths"


class DriftMonitor:
    """A reference cohort's embeddings, and the check of a current cohort against it, as a row
    of ``steeldefect.drift_checks`` (returned, not written). A monitored line's cohorts are
    windows of whole coils, and the monitor permutes whole coils: it needs the coil of every
    reference and current row. Permuting single images (``permute="images"``) is right only for
    exchangeable cohorts, such as one image per near-duplicate unit drawn at random; on windows
    of coils it raises false alarms (``PROTOCOL_MONITORING.md``, D3). The bandwidths are
    :data:`BANDWIDTHS`."""

    def __init__(self, reference: np.ndarray, embedding_model_uri: str, reference_cohort: str,
                 alpha: float = 0.05, permutations: int = 500, reference_groups=None,
                 bandwidths: Sequence[float] = BANDWIDTHS, permute: str = "coils"):
        if not 0 < alpha < 1:
            raise ValueError(f"alpha {alpha}")
        if permute not in ("coils", "images"):
            raise ValueError(f"permute {permute!r}: 'coils' or 'images'")
        if permute == "coils" and reference_groups is None:
            raise ValueError("permuting coils needs the reference rows' coils")
        if permute == "images" and reference_groups is not None:
            raise ValueError("coils given, but permute='images'")
        self.reference = np.asarray(reference, np.float64)
        self.embedding_model_uri, self.reference_cohort = embedding_model_uri, reference_cohort
        self.alpha, self.permutations = float(alpha), int(permutations)
        self.reference_groups, self.bandwidths = reference_groups, tuple(bandwidths)
        self.permute = permute

    def check(self, current: np.ndarray, cohort: str, rng: np.random.Generator,
              current_groups=None, run_id: Optional[str] = None,
              source_version: Optional[str] = None) -> dict:
        """The test's result as a row of ``steeldefect.drift_checks``."""
        if (self.permute == "coils") != (current_groups is not None):
            raise ValueError(f"permute={self.permute!r}: the current rows' coils "
                             f"{'are needed' if self.permute == 'coils' else 'are not used'}")
        result = mmd_test(self.reference, current, self.permutations, rng,
                          self.reference_groups, current_groups, self.bandwidths)
        return {"run_id": run_id, "cohort": cohort, "reference_cohort": self.reference_cohort,
                "embedding_model_uri": self.embedding_model_uri,
                "statistic": f"{STATISTIC};permuted={self.permute}",
                "value": result.statistic, "p_value": result.p_value, "alpha": self.alpha,
                "drift": bool(result.drift(self.alpha)), "n_reference": result.n_reference,
                "n_current": result.n_current, "source_version": source_version,
                "checked_ts": _dt.datetime.now(_dt.timezone.utc)}
