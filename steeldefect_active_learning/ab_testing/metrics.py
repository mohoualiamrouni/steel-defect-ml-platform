"""
A/B testing metrics, statistical tests and visualisation.

``compute_all_metrics`` first builds the validated paired counts
(``paired.paired_counts``), the only input of the promotion gate
(``promotion.decide_promotion``). Every other block is a diagnostic that the gate does
not read: Shapiro-Wilk then Welch t or Mann-Whitney U on the confidences, the two-sided
McNemar test overall and per class with a Bonferroni, Holm or Benjamini-Hochberg
correction across the 11 P1 classes, Cohen's d with Hedges' correction, SRM (frames with
an 'arm' column only), power, a paired bootstrap and the sequential tests of the confidence
differences, Bayesian blocks, and CUPED (frames with an 'arm' column only).

Classic metrics:
    derive_summary_columns    — agrees and confidence_delta, recomputed from the columns
                                they summarise (read by the cascade and the PDF report)
    disagreement_rate         — % of images where Model A and Model B disagree
    confidence_delta_summary  — mean / std / p90 of |conf_a - conf_b|
    per_class_agreement       — agreement rate broken down by predicted class

Advanced metrics:
    entropy_comparison        — mean/std of prediction entropy per model
    margin_comparison         — mean margin score (top-1 minus top-2 softmax prob)
    disagreement_by_entropy_quartile — disagreement rate per entropy quartile

Statistical testing (diagnostics):
    statistical_significance_test — Welch's t-test or Mann-Whitney U on the confidences,
                                    with Cohen's d (+ Hedges) and the signed normal score z
    statistic_label               — 'Welch t = ...' or 'Mann-Whitney U = ...'
    mcnemar_test                  — two-sided paired-classifier McNemar (Yates / exact)
    per_class_mcnemar             — per-class McNemar suite with multiple-testing correction
    srm_check                     — sample-ratio-mismatch χ² check (traffic splits only)
    correct_pvalues               — Bonferroni / Holm / Benjamini-Hochberg
    bootstrap_ci                  — paired bootstrap CI (percentile or BCa) of B − A
    apply_cuped, cuped_difference — CUPED adjustment, and the adjusted B − A of a traffic
                                    split
    required_sample_size          — n needed for target power/effect
    power_analysis                — power at the observed effect

Summary:
    compute_all_metrics       — single call returning all metrics as one dict

Visualisation:
    plot_comparison             — 3 standard diagnostic PNGs: disagreement_rate,
                                  confidence_delta_dist, per_class_agreement
    plot_advanced_comparison    — 4 more: calibration_curve, entropy_distribution,
                                  confidence_bands, per_class_accuracy_delta
    plot_advanced_comparison_v2 — 4 more: kde_heatmap, violin_per_class, mcnemar_test,
                                  disagreement_decomposition

References:
    Quin & Weyns (2023) "Automating Pipelines of A/B Tests with Population
        Split Using Self-Adaptation and Machine Learning", IEEE.
    McNemar (1947) "Note on the sampling error of the difference between
        correlated proportions or percentages", Psychometrika 12(2).
    Hedges (1981) "Distribution theory for Glass's estimator of effect size".
    Benjamini & Hochberg (1995) "Controlling the false discovery rate", JRSS-B.
    Holm (1979) "A simple sequentially rejective multiple test procedure".
    Efron (1987) "Better bootstrap confidence intervals", JASA 82(397).
    Lakens (2013) "Calculating and reporting effect sizes to facilitate cumulative
        science: a practical primer for t-tests and ANOVAs", Front. Psychol. 4:863.
    Deng, Xu, Kohavi & Walker (2013) "Improving the sensitivity of online controlled
        experiments by utilizing pre-experiment data", WSDM.
"""

from __future__ import annotations

import logging
import math
import os
from typing import Dict, List, Optional, Sequence, Tuple

# The backend is the caller's choice (the CLI and the tests pick Agg; a notebook keeps
# its inline backend): a library that switched it at import hid every later figure.
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .paired import class_cells, mcnemar_two_sided, paired_counts, resolve_correctness

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Classic scalar metrics
# ---------------------------------------------------------------------------

def disagreement_rate(df: pd.DataFrame) -> float:
    """Fraction of images where A and B predictions disagree."""
    return 1.0 - float(df["agrees"].mean())


def confidence_delta_summary(df: pd.DataFrame) -> Dict[str, float]:
    """Summary statistics of |confidence_a - confidence_b|."""
    delta = df["confidence_delta"]
    return {
        "mean":   float(delta.mean()),
        "median": float(delta.median()),
        "std":    float(delta.std()),
        "max":    float(delta.max()),
        "p90":    float(delta.quantile(0.9)),
        "p75":    float(delta.quantile(0.75)),
    }


def per_class_agreement(df: pd.DataFrame) -> pd.DataFrame:
    """Agreement rate and count per predicted class (Model A)."""
    if "pred_a" not in df.columns:
        raise ValueError("per_class_agreement requires 'pred_a' column.")
    return (
        df.groupby("pred_a")["agrees"]
        .agg(agreement_rate="mean", count="count")
        .reset_index()
        .rename(columns={"pred_a": "class_id"})
        .sort_values("class_id")
    )


def per_class_iou_comparison(df: pd.DataFrame) -> pd.DataFrame:
    """IoU statistics per image (segmentation only)."""
    if "iou" not in df.columns:
        raise ValueError("per_class_iou_comparison requires 'iou' column.")
    return df[["image_path", "iou", "agrees"]].describe()


# ---------------------------------------------------------------------------
# Advanced metrics
# ---------------------------------------------------------------------------

def entropy_comparison(df: pd.DataFrame) -> Dict[str, float]:
    """Compare prediction entropy between models.

    Requires 'entropy_a' and 'entropy_b' columns (added by ab_pipeline.py
    when run in classification mode).

    Returns:
        Dict with mean/std entropy per model, the entropy delta and
        ``lower_mean_entropy`` (see :func:`_which_model`): which model is the more
        certain on average. A description, not a verdict: a model can be confidently
        wrong.
    """
    out: Dict[str, float] = {}
    for m in ("a", "b"):
        col = f"entropy_{m}"
        if col in df.columns:
            out[f"mean_entropy_{m}"]   = float(df[col].mean())
            out[f"std_entropy_{m}"]    = float(df[col].std())
            out[f"median_entropy_{m}"] = float(df[col].median())
    if "entropy_a" in df.columns and "entropy_b" in df.columns:
        delta = df["entropy_a"] - df["entropy_b"]
        out["mean_entropy_delta"] = float(delta.mean())
        out["lower_mean_entropy"] = _which_model(-out["mean_entropy_a"], -out["mean_entropy_b"])
    return out


def _which_model(value_a: float, value_b: float) -> Optional[str]:
    """'a' or 'b', whichever value is the larger; 'equal' on a tie; None when either is
    undefined (NaN). Callers negate a quantity to name the smaller one."""
    if math.isnan(value_a) or math.isnan(value_b):
        return None
    if value_a == value_b:
        return "equal"
    return "a" if value_a > value_b else "b"


def margin_comparison(df: pd.DataFrame) -> Dict[str, float]:
    """Compare margin scores between models.

    Margin = softmax_top1 - softmax_top2.  Higher margin = more confident.
    Requires 'margin_a' and 'margin_b' columns. ``higher_mean_margin`` (see
    :func:`_which_model`) names the more confident model on average, which says
    nothing about which one is right.
    """
    out: Dict[str, float] = {}
    for m in ("a", "b"):
        col = f"margin_{m}"
        if col in df.columns:
            out[f"mean_margin_{m}"]   = float(df[col].mean())
            out[f"std_margin_{m}"]    = float(df[col].std())
    if "margin_a" in df.columns and "margin_b" in df.columns:
        out["higher_mean_margin"] = _which_model(out["mean_margin_a"], out["mean_margin_b"])
    return out


def disagreement_by_entropy_quartile(df: pd.DataFrame) -> pd.DataFrame:
    """Disagreement rate within entropy quartiles of Model A.

    High disagreement in low-entropy (confident) images signals a
    systematic behavioural difference — not just noise.

    Returns:
        DataFrame with columns: quartile, entropy_threshold, n, disagreement_rate.
    """
    if "entropy_a" not in df.columns:
        return pd.DataFrame()
    df2 = df.copy()
    df2["quartile"] = pd.qcut(df2["entropy_a"], q=4, labels=["Q1 (low)", "Q2", "Q3", "Q4 (high)"])
    return (
        df2.groupby("quartile", observed=True)["agrees"]
        .agg(n="count", disagreement_rate=lambda x: 1 - x.mean())
        .reset_index()
    )


# ---------------------------------------------------------------------------
# CUPED variance reduction (Deng et al. 2013)
# ---------------------------------------------------------------------------

#: Columns that the compared models produce on the evaluated images: in a traffic split a
#: model's output exists after the assignment, so none of them is a CUPED covariate.
MODEL_OUTPUT_COLUMNS = frozenset({
    "pred_a", "pred_b", "pred_name_a", "pred_name_b", "confidence_a", "confidence_b",
    "probs_a", "probs_b", "entropy_a", "entropy_b", "margin_a", "margin_b", "ece_a", "ece_b",
    "mask_defect_fraction_a", "mask_defect_fraction_b", "correct_a", "correct_b", "agrees",
    "confidence_delta", "iou", "dice",
})


def _refuse_model_output(covariate_col: str) -> None:
    if covariate_col in MODEL_OUTPUT_COLUMNS:
        raise ValueError(f"{covariate_col!r} is an output of a compared model, measured after "
                         "the assignment: not a pre-experiment covariate")


def apply_cuped(
    df: pd.DataFrame,
    metric_col: str,
    covariate_col: str,
) -> pd.DataFrame:
    """Adjust a metric by a pre-experiment covariate (CUPED; Deng et al. 2013).

    Adds ``{metric_col}_cuped`` = Y − θ · (X − mean(X)), with θ = Cov(Y, X) / Var(X) over
    all the rows. Over a traffic split, the difference of the arms' means of the
    adjusted metric estimates the same effect as the raw difference when X is unaffected
    by the assignment, with a variance smaller by a factor close to 1 − ρ²: 25 % smaller
    at ρ = 0.5, a minimum detectable effect 13 % smaller. :func:`cuped_difference`
    computes both differences with their standard errors.

    The reduction is for a difference between arms. A single mean, and the mean of paired
    differences, are unchanged: centred on its own sample mean, the adjustment sums to
    zero.

    X must be measured before the experiment and unaffected by it (for example the
    incumbent's confidence on the same image in an earlier run); a covariate that the
    treatment changes biases the estimate.

    Args:
        df:             A/B comparison DataFrame.
        metric_col:     Name of the response column.
        covariate_col:  Name of the pre-experiment covariate column.

    Returns:
        A copy of ``df`` with ``{metric_col}_cuped``. Its attrs hold θ
        (``{metric_col}_cuped_theta``), ρ (``..._rho``) and 1 − ρ²
        (``..._variance_ratio``): the variance ratio of the adjusted values, not of an
        estimator.

    References:
        Deng, Xu, Kohavi, Walker (2013) "Improving the Sensitivity of Online
        Controlled Experiments by Utilizing Pre-Experiment Data", WSDM.
    """
    if metric_col not in df.columns:
        raise ValueError(f"metric column {metric_col!r} not found in DataFrame")
    if covariate_col not in df.columns:
        raise ValueError(f"covariate column {covariate_col!r} not found in DataFrame")

    y = df[metric_col].astype(float).values
    x = df[covariate_col].astype(float).values
    var_x = float(np.var(x, ddof=1))
    if var_x < 1e-12:
        # Degenerate covariate (constant) — CUPED is a no-op.
        theta = 0.0
    else:
        theta = float(np.cov(y, x, ddof=1)[0, 1] / var_x)

    out = df.copy()
    out[f"{metric_col}_cuped"] = y - theta * (x - x.mean())
    out.attrs[f"{metric_col}_cuped_theta"] = theta
    rho = 0.0
    if var_x > 1e-12 and np.var(y, ddof=1) > 1e-12:
        rho = float(np.corrcoef(y, x)[0, 1])
    out.attrs[f"{metric_col}_cuped_rho"] = rho
    out.attrs[f"{metric_col}_cuped_variance_ratio"] = float(1.0 - rho ** 2)
    return out


def cuped_difference(df: pd.DataFrame, covariate_col: str, alpha: float = 0.05) -> Dict:
    """CUPED estimate of B − A on a traffic split (Deng et al. 2013).

    Each row is an image that the 'arm' column ('a' or 'b') routed to one model, and its
    outcome is that model's confidence (confidence_a or confidence_b). The raw estimate
    is the difference of the arms' mean outcomes; CUPED subtracts θ · (mean X_b −
    mean X_a), θ pooled over both arms (:func:`apply_cuped`). Both come with Welch
    standard errors and normal (1 − alpha) intervals, and variance_ratio is the ratio of
    the squared standard errors: the reduction measured on the data.

    Raises:
        ValueError: the covariate is an output of a compared model (MODEL_OUTPUT_COLUMNS),
        missing, not numeric or not finite; there is no 'arm' column, an arm other than
        'a' or 'b', or an arm with fewer than two images; alpha is outside (0, 1).
    """
    from scipy.stats import norm
    if not 0.0 < float(alpha) < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    _refuse_model_output(covariate_col)
    if covariate_col not in df.columns:
        raise ValueError(f"covariate column {covariate_col!r} not found in DataFrame")
    if "arm" not in df.columns:
        raise ValueError("CUPED compares two arms: the frame has no 'arm' column")
    arm = df["arm"]
    if arm.isna().any() or not set(arm.unique()) <= {"a", "b"}:
        raise ValueError("'arm' values must be exactly 'a' or 'b', none missing")
    is_b = arm.eq("b").to_numpy()
    if min(int(is_b.sum()), int((~is_b).sum())) < 2:
        raise ValueError("each arm needs at least two images")
    y = np.where(is_b, df["confidence_b"].astype(float), df["confidence_a"].astype(float))
    x = pd.to_numeric(df[covariate_col], errors="raise").astype(float).to_numpy()
    if not (np.isfinite(y).all() and np.isfinite(x).all()):
        raise ValueError("the served model's confidence and the covariate must be finite")
    adjusted = apply_cuped(pd.DataFrame({"y": y, "x": x}), "y", "x")
    z = float(norm.isf(alpha / 2))

    def difference(values: np.ndarray) -> Tuple[float, float]:
        b_side, a_side = values[is_b], values[~is_b]
        se = math.sqrt(b_side.var(ddof=1) / b_side.size + a_side.var(ddof=1) / a_side.size)
        return float(b_side.mean() - a_side.mean()), float(se)

    raw, raw_se = difference(y)
    cv, cv_se = difference(adjusted["y_cuped"].to_numpy())
    return {
        "applicable": True, "covariate": covariate_col,
        "outcome": "confidence of the model the image was routed to",
        "n_a": int((~is_b).sum()), "n_b": int(is_b.sum()),
        "theta": float(adjusted.attrs["y_cuped_theta"]),
        "difference": raw, "se": raw_se,
        "ci_low": raw - z * raw_se, "ci_high": raw + z * raw_se,
        "difference_cuped": cv, "se_cuped": cv_se,
        "ci_low_cuped": cv - z * cv_se, "ci_high_cuped": cv + z * cv_se,
        "variance_ratio": (cv_se / raw_se) ** 2 if raw_se > 0 else float("nan"),
    }


# ---------------------------------------------------------------------------
# Paired bootstrap CIs (percentile + BCa) of B − A
# ---------------------------------------------------------------------------

#: Statistics of the paired differences d = b − a that bootstrap_ci knows.
BOOTSTRAP_STATISTICS = ("mean_diff", "d_z")
#: Resampled indices drawn per block: bounds the memory of a bootstrap at about 16 MB.
_BOOTSTRAP_BLOCK = 2_000_000


def _paired_statistic(statistic: str, s, q, m):
    """mean_diff or d_z of m differences from their sum s and sum of squares q."""
    mean = s / m
    if statistic == "mean_diff":
        return mean
    with np.errstate(divide="ignore", invalid="ignore"):
        return mean / np.sqrt(np.maximum(q - s * mean, 0.0) / (m - 1))


def _jackknife(statistic: str, s, q, m) -> np.ndarray:
    """The statistic with each resampling unit left out, from the units' sums s, q, m."""
    return _paired_statistic(statistic, s.sum() - s, q.sum() - q, m.sum() - m)


def bootstrap_ci(
    a: np.ndarray,
    b: np.ndarray,
    statistic: str = "mean_diff",
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    method: str = "bca",
    seed: Optional[int] = 0,
    clusters: Optional[Sequence] = None,
) -> Dict:
    """Paired bootstrap confidence interval for a statistic of d = b − a (B − A).

    ``a[i]`` and ``b[i]`` are the two models' measures of the same image, so an image is
    resampled with both: the pairs, not two independent samples. With ``clusters`` (for
    example the coil of each image), whole clusters are resampled, which keeps the
    correlation of the images of one coil.

    Statistics (Lakens 2013 for d_z):
        "mean_diff": mean(d), the mean gain of B over A;
        "d_z":       mean(d) / sd(d), the standardised effect of the paired t-test.
    Methods (Efron 1987): "percentile", or "bca" (bias-corrected and accelerated). The
    BCa bias correction counts half the resamples equal to the estimate, as SciPy does;
    its acceleration is the jackknife over the resampling units, from running sums.

    Args:
        a, b:        measures of A and B, one pair per image, all finite.
        statistic:   one of BOOTSTRAP_STATISTICS.
        n_resamples: number of bootstrap resamples (default 10_000).
        alpha:       the interval's level is 1 − alpha.
        method:      "percentile" or "bca".
        seed:        RNG seed.
        clusters:    one cluster label per pair; None resamples the pairs.

    Returns:
        Dict with: statistic, estimate, ci_low, ci_high, alpha, method, n_resamples,
        unit ("image" or "cluster") and n_units. The bounds are NaN when the interval is
        undefined: fewer than two units, a statistic undefined on the sample, or every
        resample on one side of the estimate (BCa).
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.ndim != 1 or a.shape != b.shape:
        raise ValueError(f"a and b must be 1-D with one pair per image, got shapes "
                         f"{a.shape} and {b.shape}")
    if statistic not in BOOTSTRAP_STATISTICS:
        raise ValueError(f"unknown statistic {statistic!r}: one of {BOOTSTRAP_STATISTICS}")
    if method not in ("percentile", "bca"):
        raise ValueError(f"method must be 'percentile' or 'bca', got {method!r}")
    if not 0.0 < float(alpha) < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    if isinstance(n_resamples, bool) or int(n_resamples) != n_resamples or n_resamples < 1:
        raise ValueError(f"n_resamples must be a positive integer, got {n_resamples!r}")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("a and b must be finite: drop the incomplete pairs first")
    d = b - a
    if clusters is None:
        unit, s, q, m = "image", d, d * d, np.ones_like(d)
    else:
        codes, _ = pd.factorize(pd.Series(list(clusters), dtype=object))
        if len(codes) != len(d):
            raise ValueError(f"{len(codes)} cluster labels for {len(d)} pairs")
        if (codes < 0).any():
            raise ValueError("a cluster label is missing")
        unit = "cluster"
        s = np.bincount(codes, weights=d)
        q = np.bincount(codes, weights=d * d)
        m = np.bincount(codes).astype(float)
    n_units = len(s)
    nan = float("nan")
    out = {"statistic": statistic, "estimate": nan, "ci_low": nan, "ci_high": nan,
           "alpha": float(alpha), "method": method, "n_resamples": 0, "unit": unit,
           "n_units": int(n_units)}
    if n_units < 2:
        return out
    estimate = float(_paired_statistic(statistic, s.sum(), q.sum(), m.sum()))
    out["estimate"] = estimate
    if not np.isfinite(estimate):
        return out

    n_resamples = int(n_resamples)
    rng = np.random.default_rng(seed)
    boot = np.empty(n_resamples, dtype=float)
    block = max(1, _BOOTSTRAP_BLOCK // n_units)
    for start in range(0, n_resamples, block):
        idx = rng.integers(0, n_units, size=(min(block, n_resamples - start), n_units))
        boot[start:start + len(idx)] = _paired_statistic(
            statistic, s[idx].sum(axis=1), q[idx].sum(axis=1), m[idx].sum(axis=1))
    out["n_resamples"] = n_resamples
    if np.isnan(boot).any():
        return out

    from scipy.stats import norm
    if method == "percentile":
        levels = [alpha / 2, 1 - alpha / 2]
    else:
        z0 = float(norm.ppf((np.count_nonzero(boot < estimate)
                             + np.count_nonzero(boot <= estimate)) / (2.0 * n_resamples)))
        jack = _jackknife(statistic, s, q, m)
        dev = jack.mean() - jack
        spread = float(np.sum(dev ** 2))       # NaN when a leave-one-out value is undefined
        accel = 0.0 if spread == 0.0 else float(np.sum(dev ** 3) / (6.0 * spread ** 1.5))
        levels = []
        for z in (norm.ppf(alpha / 2), norm.ppf(1 - alpha / 2)):
            denom = 1.0 - accel * (z0 + z)
            levels.append(float(norm.cdf(z0 + (z0 + z) / denom)) if denom > 0 else nan)
        if not (np.isfinite(z0) and np.isfinite(accel) and np.isfinite(levels).all()):
            return out
    out["ci_low"], out["ci_high"] = (float(v) for v in np.quantile(boot, levels))
    return out


# ---------------------------------------------------------------------------
# Multiple-testing correction (Bonferroni | Holm | Benjamini-Hochberg)
# ---------------------------------------------------------------------------

_VALID_CORRECTIONS = {"bonferroni", "holm", "benjamini-hochberg", "bh", "fdr_bh", "none", None}


def correct_pvalues(
    pvals: Sequence[float],
    method: Optional[str] = "benjamini-hochberg",
    alpha: float = 0.05,
) -> Dict[str, np.ndarray]:
    """Apply a family-wise / FDR correction to a list of p-values.

    Args:
        pvals:  Sequence of raw p-values (per-class or per-subgroup tests).
        method: One of {"bonferroni", "holm", "benjamini-hochberg", "none"}.
                Aliases "bh" and "fdr_bh" map to Benjamini-Hochberg.
        alpha:  Significance level for the corrected reject decision.

    Returns:
        Dict with three np.ndarray of shape (k,):
            "p_corrected" — adjusted p-values.
            "reject"      — boolean mask of corrected rejections at level alpha.
            "method"      — canonical name of the method used.

    Notes:
        Uses statsmodels.stats.multitest.multipletests when available (preferred),
        and falls back to a hand-rolled implementation if statsmodels is missing.
        Hand-rolled BH and Holm are exact; hand-rolled Bonferroni is trivial.
    """
    if method not in _VALID_CORRECTIONS:
        raise ValueError(
            f"correction method must be one of {_VALID_CORRECTIONS}, got {method!r}"
        )

    raw = np.asarray(list(pvals), dtype=float)
    k = len(raw)
    if k == 0:
        return {"p_corrected": raw, "reject": np.zeros(0, dtype=bool), "method": str(method)}

    canonical = {"bh": "benjamini-hochberg", "fdr_bh": "benjamini-hochberg"}.get(method, method)
    if canonical is None:
        canonical = "none"

    if canonical == "none":
        return {"p_corrected": raw.copy(), "reject": raw < alpha, "method": "none"}

    try:
        from statsmodels.stats.multitest import multipletests
        sm_method = {
            "bonferroni":         "bonferroni",
            "holm":               "holm",
            "benjamini-hochberg": "fdr_bh",
        }[canonical]
        reject, p_corr, _, _ = multipletests(raw, alpha=alpha, method=sm_method)
        return {"p_corrected": p_corr, "reject": reject, "method": canonical}
    except ImportError:
        logger.debug("statsmodels not available; using hand-rolled %s correction.", canonical)

    # Fallback implementations
    if canonical == "bonferroni":
        p_corr = np.minimum(raw * k, 1.0)
        reject = p_corr < alpha
    elif canonical == "holm":
        order = np.argsort(raw)
        ranked = raw[order]
        p_sorted_adj = np.empty(k)
        prev = 0.0
        for i in range(k):
            prev = max(prev, (k - i) * ranked[i])
            p_sorted_adj[i] = min(prev, 1.0)
        p_corr = np.empty(k)
        p_corr[order] = p_sorted_adj
        reject = p_corr < alpha
    else:  # benjamini-hochberg
        order = np.argsort(raw)
        ranked = raw[order]
        ranks = np.arange(1, k + 1)
        bh = ranked * k / ranks
        # enforce monotonicity from the right
        bh = np.minimum.accumulate(bh[::-1])[::-1]
        bh = np.minimum(bh, 1.0)
        p_corr = np.empty(k)
        p_corr[order] = bh
        reject = p_corr < alpha

    return {"p_corrected": p_corr, "reject": reject, "method": canonical}


# ---------------------------------------------------------------------------
# Sample-ratio-mismatch (SRM) gate
# ---------------------------------------------------------------------------

def srm_check(
    n_a: int,
    n_b: int,
    expected_ratio: float = 0.5,
    threshold: float = 1e-3,
) -> Dict:
    """χ² goodness-of-fit test for sample ratio mismatch.

    SRM is the single most common silent A/B failure mode: a bug in the
    randomiser produces unequal arm sizes, which invalidates downstream
    inference even when the test statistic looks fine. Industry default is
    to refuse to interpret an experiment when SRM p < 1e-3.

    Args:
        n_a, n_b:        Observed sample sizes for arm A and arm B.
        expected_ratio:  Expected fraction in arm A (default 0.5 = 50/50).
        threshold:       p-value cutoff below which SRM is flagged.

    Returns:
        Dict with: applicable, n_a, n_b, expected_ratio, observed_ratio_a, chi2,
        p_value, and srm_detected (True when the observed split departs from
        expected_ratio; a diagnostic, nothing refuses results on it). Without any
        row the check is not applicable: srm_detected is None and the numbers NaN.
    """
    from scipy import stats
    n = n_a + n_b
    if n == 0:
        return _srm_not_applicable("no rows", expected_ratio)
    observed = np.array([n_a, n_b], dtype=float)
    expected = np.array([n * expected_ratio, n * (1 - expected_ratio)], dtype=float)
    chi2, p_value = stats.chisquare(observed, f_exp=expected)
    return {
        "applicable":       True,
        "n_a":              int(n_a),
        "n_b":              int(n_b),
        "expected_ratio":   float(expected_ratio),
        "observed_ratio_a": float(n_a / n),
        "chi2":             float(chi2),
        "p_value":          float(p_value),
        "srm_detected":     bool(p_value < threshold),
    }


def _srm_not_applicable(reason: str, expected_ratio: float) -> Dict:
    nan = float("nan")
    return {"applicable": False, "reason": reason, "srm_detected": None, "n_a": nan,
            "n_b": nan, "expected_ratio": float(expected_ratio), "observed_ratio_a": nan,
            "chi2": nan, "p_value": nan}


def _srm_block(df: pd.DataFrame, expected_ratio: float, threshold: float) -> Dict:
    """SRM from an 'arm' column; not applicable to a paired evaluation, which has none."""
    if "arm" not in df.columns:
        return _srm_not_applicable("paired evaluation: no 'arm' column", expected_ratio)
    arms = df["arm"]
    if arms.isna().any() or not set(arms.unique()) <= {"a", "b"}:
        found = sorted(map(str, arms.dropna().unique()))[:5]
        return _srm_not_applicable(f"'arm' values must be exactly 'a' or 'b', none missing; "
                                   f"found {found} and {int(arms.isna().sum())} missing",
                                   expected_ratio)
    n_a = int(arms.eq("a").sum())
    return srm_check(n_a, len(df) - n_a, expected_ratio=expected_ratio, threshold=threshold)


# ---------------------------------------------------------------------------
# Hedges' small-sample correction for Cohen's d
# ---------------------------------------------------------------------------

def hedges_correction(d: float, n_a: int, n_b: int) -> float:
    """Multiply Cohen's d by Hedges' J(ν) = 1 − 3 / (4ν − 1).

    Removes positive bias in d for small samples (ν = n_a + n_b − 2).
    For n ≳ 50 the correction is negligible; for n ≲ 20 it matters.
    """
    nu = n_a + n_b - 2
    if nu < 2:
        return float("nan")
    j = 1.0 - 3.0 / (4.0 * nu - 1.0)
    return float(d * j)


# ---------------------------------------------------------------------------
# McNemar's test for paired classifiers
# ---------------------------------------------------------------------------

def mcnemar_test(df: pd.DataFrame, exact_threshold: int = 25) -> Dict:
    """Two-sided McNemar test on the paired correctness of two classifiers (a diagnostic).

    Correctness comes from validated ('pred_a', 'pred_b', 'label') or ('correct_a',
    'correct_b') columns, read by position (``paired.resolve_correctness``): a missing or
    mistyped value makes the test not applicable instead of counting as an error.
    Yates' continuity correction from ``exact_threshold`` discordant pairs (b + c), an
    exact binomial test below. The promotion gate uses its own one-sided test.

    Returns:
        Dict with: applicable, b (A correct, B wrong), c (A wrong, B correct), statistic,
        p_value, test_used ('mcnemar_yates' | 'mcnemar_exact' | 'mcnemar_degenerate'),
        n_discordant, n_concordant, alternative; or applicable False and the reason.
    """
    correct_a, correct_b, errors, _ = resolve_correctness(df)
    if correct_a is None:
        return {"applicable": False, "reason": "; ".join(errors)}
    b = int(np.sum(correct_a & ~correct_b))
    c = int(np.sum(~correct_a & correct_b))
    out = mcnemar_two_sided(b, c, exact_threshold)
    return {"applicable": True, **out, "n_concordant": int(len(correct_a)) - b - c}


_PER_CLASS_MCNEMAR_COLUMNS = [
    "class_id", "n", "b", "c", "statistic", "p_value", "p_corrected", "reject",
    "test_used", "alternative",
]


def _per_class_mcnemar_table(rows: Sequence[Dict], correction: Optional[str],
                             alpha: float) -> pd.DataFrame:
    """Two-sided McNemar per class from per-class cells, with a correction across classes."""
    records = []
    for row in rows:
        res = mcnemar_two_sided(row["only_a_correct"], row["only_b_correct"])
        records.append({
            "class_id": row["class"], "n": row["n"], "b": res["b"], "c": res["c"],
            "statistic": res["statistic"], "p_value": res["p_value"],
            "test_used": res["test_used"], "alternative": res["alternative"],
        })
    out = pd.DataFrame(records)
    corr = correct_pvalues(out["p_value"].values, method=correction, alpha=alpha)
    out["p_corrected"] = corr["p_corrected"]
    out["reject"] = corr["reject"]
    out = out[_PER_CLASS_MCNEMAR_COLUMNS]
    out.attrs["correction_method"] = corr["method"]
    return out


def per_class_mcnemar(
    df: pd.DataFrame,
    correction: Optional[str] = "benjamini-hochberg",
    alpha: float = 0.05,
    *,
    class_col: str = "label",
) -> pd.DataFrame:
    """Two-sided McNemar per true class, with a multiple-testing correction (a diagnostic).

    Rows are grouped by position on validated labels and correctness
    (``paired.class_cells``), so a sorted, shuffled, filtered or concatenated frame gives
    the same table. Every class present gets a row, including classes where A and B never
    disagree (p = 1).

    Returns a DataFrame with one row per class:
        class_id, n, b, c, statistic, p_value, p_corrected, reject, test_used, alternative.
    Empty, with the reason in ``attrs['reason']``, when the frame has no rows or the
    labels or the correctness are missing or invalid.
    """
    rows, errors = class_cells(df, class_col=class_col)
    if errors or not rows:
        out = pd.DataFrame(columns=_PER_CLASS_MCNEMAR_COLUMNS)
        out.attrs["reason"] = "; ".join(errors) if errors else "no rows"
        return out
    return _per_class_mcnemar_table(rows, correction, alpha)


# ---------------------------------------------------------------------------
# Statistical significance testing (Quin & Weyns 2023)
# ---------------------------------------------------------------------------

def statistic_label(stat: Dict) -> str:
    """'Welch t = 2.31' or 'Mann-Whitney U = 691179', from statistical_significance_test."""
    if stat.get("test_used") == "mann_whitney_u":
        return f"Mann-Whitney U = {stat['u_stat']:.0f}"
    return f"Welch t = {stat['t_stat']:.2f}"


def statistical_significance_test(
    df: pd.DataFrame,
    alpha: float = 0.05,
) -> Dict:
    """Welch's t-test or Mann-Whitney U comparing the confidences of A and B (a diagnostic).

    Implements the hypothesis test framework from Quin & Weyns (2023):
    - H0: μ_A = μ_B  (no difference between models)
    - H1: μ_A ≠ μ_B  (two-tailed)

    Uses Welch's t-test (unequal variance) which is more robust than
    Student's t-test when sample variances differ between groups.

    Effect size is Cohen's d:
        d = (μ_A − μ_B) / σ_pooled
        where σ_pooled = √((σ²_A + σ²_B) / 2)

    Cohen's d interpretation:
        |d| < 0.2  → negligible
        0.2 ≤ |d| < 0.5 → small
        0.5 ≤ |d| < 0.8 → medium
        |d| ≥ 0.8  → large

    Args:
        df:    A/B comparison DataFrame with 'confidence_a', 'confidence_b'.
        alpha: Significance level (default 0.05).

    Shapiro-Wilk decides the test: Welch's t when both confidence samples look normal,
    Mann-Whitney U otherwise (the usual case for confidences, bounded in [0, 1]).

    Returns:
        Dict with keys:
            t_stat (Welch only, NaN under Mann-Whitney), u_stat (Mann-Whitney only, NaN
            under Welch), z (the signed normal score of the two-sided p-value: the sign
            of t, or of U - n_a*n_b/2), test_used, p_value, significant, cohens_d,
            effect_magnitude, mean_a, mean_b, std_a, std_b, n,
            confidence_interval_95 (tuple: (lower, upper) of μ_A - μ_B; NaN under
            Mann-Whitney)
    """
    from scipy import stats

    a = df["confidence_a"].dropna().values.astype(float)
    b = df["confidence_b"].dropna().values.astype(float)
    n_a, n_b = len(a), len(b)

    # Normality check (Shapiro-Wilk, capped at 5000 samples)
    n_sw = min(n_a, n_b, 5000)
    _, p_norm_a = stats.shapiro(a[:n_sw])
    _, p_norm_b = stats.shapiro(b[:n_sw])
    use_parametric = (p_norm_a >= 0.05 and p_norm_b >= 0.05)

    if use_parametric:
        t_stat, p_value = stats.ttest_ind(a, b, equal_var=False)
        u_stat = float("nan")
        test_used = "welch_t"
    else:
        u_stat, p_value = stats.mannwhitneyu(a, b, alternative="two-sided")
        t_stat = float("nan")      # a U statistic is not a t statistic
        test_used = "mann_whitney_u"

    # Cohen's d (always computed — meaningful regardless of test)
    pooled_std = math.sqrt((np.var(a, ddof=1) + np.var(b, ddof=1)) / 2.0)
    # Degenerate-variance guard: with near-constant confidences the pooled standard
    # deviation collapses, and Cohen's d (and Welch's t, when it runs) become
    # meaningless. Flag it so that callers can say so.
    degenerate_variance = bool(pooled_std < 1e-3)
    cohens_d = (np.mean(a) - np.mean(b)) / (pooled_std + 1e-12)

    abs_d = abs(cohens_d)
    if abs_d < 0.2:
        magnitude = "negligible"
    elif abs_d < 0.5:
        magnitude = "small"
    elif abs_d < 0.8:
        magnitude = "medium"
    else:
        magnitude = "large"

    # 95% confidence interval for (μ_A - μ_B) using Welch-Satterthwaite df
    diff = np.mean(a) - np.mean(b)
    # The signed normal score of the two-sided p-value: comparable across both tests, and
    # what a normal-boundary rule (O'Brien-Fleming) reads. Its sign is the direction the
    # test measures: t's under Welch, U - n_a*n_b/2 under Mann-Whitney (positive when A's
    # confidences tend to be the higher), which can differ from the sign of mean_a - mean_b.
    direction = np.sign(t_stat) if use_parametric else np.sign(u_stat - n_a * n_b / 2.0)
    z = float(direction * stats.norm.isf(float(p_value) / 2.0))
    if use_parametric:
        se = math.sqrt(np.var(a, ddof=1) / n_a + np.var(b, ddof=1) / n_b)
        df_welch = (
            (np.var(a, ddof=1) / n_a + np.var(b, ddof=1) / n_b) ** 2
            / (
                (np.var(a, ddof=1) / n_a) ** 2 / (n_a - 1)
                + (np.var(b, ddof=1) / n_b) ** 2 / (n_b - 1)
            )
        )
        t_crit = stats.t.ppf(1 - alpha / 2, df=df_welch)
        ci = (diff - t_crit * se, diff + t_crit * se)
    else:
        ci = (float("nan"), float("nan"))  # CI not applicable for Mann-Whitney

    return {
        "t_stat":                 float(t_stat),
        "u_stat":                 float(u_stat),
        "z":                      z,
        "p_value":                float(p_value),
        "significant":            bool(p_value < alpha),
        "cohens_d":               float(cohens_d),
        "cohens_d_hedges":        hedges_correction(float(cohens_d), n_a, n_b),
        "effect_magnitude":       magnitude,
        "test_used":              test_used,
        "degenerate_variance":    degenerate_variance,
        "shapiro_p_a":            float(p_norm_a),
        "shapiro_p_b":            float(p_norm_b),
        "mean_a":                 float(np.mean(a)),
        "mean_b":                 float(np.mean(b)),
        "std_a":                  float(np.std(a, ddof=1)),
        "std_b":                  float(np.std(b, ddof=1)),
        "n":                      int(min(n_a, n_b)),
        "confidence_interval_95": (float(ci[0]), float(ci[1])),
    }


def required_sample_size(
    effect_size: float,
    sigma: float = 0.15,
    alpha: float = 0.05,
    power: float = 0.80,
) -> int:
    """Minimum sample size to detect a given effect at target power.

    Formula (two-sample, two-tailed):
        n = 2 * (z_{α/2} + z_{β})² * σ² / Δ²

    Args:
        effect_size: Desired detectable mean difference (e.g. 0.05).
        sigma:       Expected standard deviation per group (default 0.15).
        alpha:       Significance level (default 0.05).
        power:       Desired statistical power (default 0.80).

    Returns:
        Required sample size per group (int).
    """
    from scipy.stats import norm
    z_alpha = norm.ppf(1 - alpha / 2)
    z_beta  = norm.ppf(power)
    if effect_size <= 0:
        return int(1e6)
    n = 2 * ((z_alpha + z_beta) ** 2) * (sigma ** 2) / (effect_size ** 2)
    return max(2, math.ceil(n))


def power_analysis(df: pd.DataFrame, alpha: float = 0.05) -> Dict:
    """Compute achieved statistical power given the current A/B data.

    Args:
        df:    A/B comparison DataFrame.
        alpha: Significance level.

    Returns:
        Dict with: achieved_power (NaN when it cannot be computed), observed_effect, n,
                   required_n_for_80pct, sigma, adequately_powered.
    """
    from scipy.stats import norm

    a = df["confidence_a"].dropna().values.astype(float)
    b = df["confidence_b"].dropna().values.astype(float)

    n = min(len(a), len(b))
    observed_effect = abs(np.mean(a) - np.mean(b))
    sigma = math.sqrt((np.var(a, ddof=1) + np.var(b, ddof=1)) / 2.0)

    z_alpha = norm.ppf(1 - alpha / 2)
    se  = sigma * math.sqrt(2.0 / n) if n > 0 else 1.0
    ncp = observed_effect / (se + 1e-12)
    achieved_power = float(norm.cdf(ncp - z_alpha) + norm.cdf(-ncp - z_alpha))
    # min(1.0, nan) is 1.0: clamp only a finite value, and never call NaN adequate.
    if math.isfinite(achieved_power):
        achieved_power = max(0.0, min(1.0, achieved_power))
    else:
        achieved_power = float("nan")

    req_n = required_sample_size(
        effect_size=observed_effect, sigma=sigma, alpha=alpha, power=0.80
    ) if observed_effect > 1e-6 else int(1e6)

    return {
        "achieved_power":       achieved_power,
        "observed_effect":      float(observed_effect),
        "sigma":                float(sigma),
        "n":                    n,
        "required_n_for_80pct": req_n,
        "adequately_powered":   achieved_power >= 0.80,
    }


# ---------------------------------------------------------------------------
# Paired confidence differences
# ---------------------------------------------------------------------------

def _paired_confidences(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The confidences of A and B on the images where both are finite, and that mask."""
    a = df["confidence_a"].astype(float).to_numpy()
    b = df["confidence_b"].astype(float).to_numpy()
    keep = np.isfinite(a) & np.isfinite(b)
    return a[keep], b[keep], keep


def _paired_z(d: np.ndarray) -> float:
    """Normal score of the paired t-test of mean(d) = 0 at the same one-sided tail
    probability, signed by t; infinite when every difference equals a nonzero mean."""
    from scipy import stats
    if d.size < 2:
        raise ValueError(f"a paired z needs at least two differences, got {d.size}")
    mean, sd = float(d.mean()), float(d.std(ddof=1))
    if sd == 0.0:
        return 0.0 if mean == 0.0 else math.copysign(math.inf, mean)
    t = mean / (sd / math.sqrt(d.size))
    return math.copysign(float(stats.norm.isf(stats.t.sf(abs(t), d.size - 1))), t)


# ---------------------------------------------------------------------------
# Unified summary
# ---------------------------------------------------------------------------

def compute_all_metrics(
    df: pd.DataFrame,
    task: str = "classification",
    alpha: float = 0.05,
    correction: Optional[str] = "benjamini-hochberg",
    srm_threshold: float = 1e-3,
    expected_ratio: float = 0.5,
    cuped_covariate: Optional[str] = None,
    bootstrap_n: int = 0,
    bayesian: bool = False,
    bayesian_decision_threshold: float = 0.95,
    sequential: Optional[str] = None,
    *,
    class_col: str = "label",
    id_col: Optional[str] = None,
    cluster_col: Optional[str] = None,
) -> Dict:
    """Compute the A/B cascade in a single call.

    The first block, ``paired_counts``, holds the validated paired counts that the
    promotion gate reads. Every other block is a diagnostic, computed on its own: a
    block that fails is left out and its error recorded in ``diagnostic_errors``,
    instead of aborting the cascade. ``agrees`` and ``confidence_delta`` are recomputed
    from the columns they summarise; a supplied column that differs is reported there.

    Args:
        df:              A/B comparison DataFrame, one row per image.
        task:            "classification" or "segmentation".
        alpha:           Level of the diagnostic tests (default 0.05).
        correction:      Multiple-testing correction across the per-class McNemar
                         suite. One of {"bonferroni", "holm", "benjamini-hochberg",
                         "none"}. Reads from cfg.ab_testing.multiple_testing_correction.
        srm_threshold:   p-value below which the SRM check flags a mismatch.
        expected_ratio:  Expected fraction of arm A in the SRM check. Default 0.5.
        cuped_covariate: Pre-experiment covariate of the CUPED block, computed on a traffic
                         split ('arm' column) only; None: no block.
        bootstrap_n:     Resamples of the paired bootstrap block; 0: no block.
        sequential:      "msprt" or "obrien_fleming": the sequential block, on the paired
                         differences confidence_b − confidence_a; None: no block.
        class_col, id_col, cluster_col: columns of the paired-counts contract
                         (``paired.paired_counts``); the bootstrap block resamples the
                         clusters of ``cluster_col`` when it is given.

    Returns:
        Nested dict:
            "paired_counts":     validated 2x2 counts, overall and per class (gate input)
            "diagnostic_errors": [{"block", "error"}] for the blocks that failed
            "srm":               sample-ratio-mismatch χ² check, applicable only with an
                                 'arm' column (a traffic split, which the gate refuses)
            "disagreement":      disagreement rate + n
            "delta":             confidence-delta summary
            "statistical":       Welch / Mann-Whitney + Cohen's d (+ Hedges)
            "power":             achieved power + required n at 80%
            "mcnemar":           two-sided McNemar (when paired_counts is valid)
            "per_class_mcnemar": per-class McNemar with the correction (idem)
            "sequential":        when requested, on the paired confidence differences: the
                                 mSPRT's always-valid p-value and confidence sequence, or
                                 O'Brien-Fleming at one look; rejects_h0 says whether the
                                 test rejects mean(conf_b − conf_a) = 0
            "bootstrap":         when requested: paired bootstrap CIs of the mean and of
                                 d_z of conf_b − conf_a (``bootstrap_ci``)
            "cuped":             with a covariate: ``cuped_difference`` on a traffic split;
                                 on a paired evaluation, applicable False and the reason
            "bayesian":          when requested
            "entropy", "margin": when their columns are present
            "segmentation":      IoU / Dice metrics (if task='segmentation')
            "per_class":         per-class agreement breakdown
    """
    df = df.reset_index(drop=True).copy()
    out: Dict = {
        "paired_counts": paired_counts(df, class_col=class_col, id_col=id_col,
                                       cluster_col=cluster_col),
        "diagnostic_errors": [],
    }
    errors = out["diagnostic_errors"]
    try:
        df, issues = derive_summary_columns(df)
        errors.extend({"block": "input", "error": issue} for issue in issues)
    except Exception as exc:  # noqa: BLE001 — the gate's block is already built
        logger.warning("A/B summary columns not derived: %s", exc)
        errors.append({"block": "input", "error": f"{type(exc).__name__}: {exc}"})

    def run(name: str, compute) -> None:
        try:
            value = compute()
        except Exception as exc:  # noqa: BLE001 — a failed diagnostic is recorded, never fatal
            logger.warning("A/B diagnostic '%s' skipped: %s", name, exc)
            errors.append({"block": name, "error": f"{type(exc).__name__}: {exc}"})
            return
        out[name] = value

    run("srm", lambda: _srm_block(df, expected_ratio, srm_threshold))
    run("disagreement", lambda: {"rate": disagreement_rate(df), "n": len(df)})
    run("delta", lambda: confidence_delta_summary(df))
    run("statistical", lambda: statistical_significance_test(df, alpha=alpha))
    run("power", lambda: power_analysis(df, alpha=alpha))

    # CUPED adjusts a difference between arms: a traffic split only.
    def cuped() -> Dict:
        _refuse_model_output(cuped_covariate)
        if "arm" not in df.columns:
            return {"applicable": False, "covariate": cuped_covariate,
                    "reason": "paired evaluation: each image is its own control, and the "
                              "covariate adjustment, centred on its sample mean, leaves the "
                              "mean paired difference unchanged"}
        return cuped_difference(df, cuped_covariate, alpha=alpha)

    if cuped_covariate:
        run("cuped", cuped)

    # Paired bootstrap of the confidence differences B − A: by image, or by cluster.
    def bootstrap() -> Dict:
        a, b, keep = _paired_confidences(df)
        clusters = None if cluster_col is None else df[cluster_col].to_numpy()[keep]
        block = {"difference": "confidence_b - confidence_a",
                 "resampling_unit": "image" if cluster_col is None else cluster_col,
                 "n_dropped": int((~keep).sum())}
        for statistic in BOOTSTRAP_STATISTICS:
            block[statistic] = bootstrap_ci(a, b, statistic, n_resamples=bootstrap_n,
                                            alpha=alpha, clusters=clusters)
        return block

    if bootstrap_n > 0 and "confidence_a" in df.columns and "confidence_b" in df.columns:
        run("bootstrap", bootstrap)

    # Bayesian blocks: Beta-Binomial on agreement, paired Dirichlet on accuracy, Normal on
    # confidence.
    def bayesian_block() -> Dict:
        from .bayesian import bayesian_summary
        return bayesian_summary(df, decision_threshold=bayesian_decision_threshold,
                                cred_level=1.0 - alpha, counts=out["paired_counts"])

    if bayesian:
        run("bayesian", bayesian_block)

    # Sequential tests on the paired differences d = conf_b - conf_a, one per image.
    def sequential_block() -> Dict:
        from .sequential import MSPRT, obrien_fleming_decide
        a, b, keep = _paired_confidences(df)
        d = b - a
        head = {"method": sequential, "difference": "confidence_b - confidence_a",
                "n": int(d.size), "n_dropped": int((~keep).sum()),
                "mean_diff": float(d.mean()) if d.size else float("nan")}
        if sequential == "msprt":
            test = MSPRT(alpha=alpha)
            look = test.update_batch(d)
            return {**head, "variance": "unknown (t mixture)", "mixing_var": test.mixing_var,
                    "p_av": look["p_value"], "cs_low": look["ci_low"],
                    "cs_high": look["ci_high"], "rejects_h0": look["rejects_h0"]}
        # O'Brien-Fleming at the single look of this run, whose boundary is the
        # fixed-sample z_{alpha/2}; a plan of K looks calls obrien_fleming_decide itself.
        return {**head, **obrien_fleming_decide(_paired_z(d), look=1, n_looks=1,
                                                alpha=alpha)}

    if sequential in ("msprt", "obrien_fleming") \
            and "confidence_a" in df.columns and "confidence_b" in df.columns:
        run("sequential", sequential_block)

    # McNemar, overall and per class, from the validated counts: one source of truth
    # with the gate, and nothing when the slice breaks the contract.
    pc = out["paired_counts"]

    def per_class_mcnemar_block() -> Dict:
        table = _per_class_mcnemar_table(pc["per_class"], correction, alpha)
        return {"method": table.attrs["correction_method"], "alpha": alpha,
                "rows": table.to_dict(orient="records")}

    if pc["valid"]:
        n10, n01 = pc["only_a_correct"], pc["only_b_correct"]
        run("mcnemar", lambda: {"applicable": True, **mcnemar_two_sided(n10, n01),
                                "n_concordant": pc["n"] - n10 - n01})
        run("per_class_mcnemar", per_class_mcnemar_block)

    if "entropy_a" in df.columns:
        run("entropy", lambda: entropy_comparison(df))
    if "margin_a" in df.columns:
        run("margin", lambda: margin_comparison(df))

    def segmentation() -> Dict:
        seg: Dict = {}
        if "iou" in df.columns:
            seg["mean_iou"]    = float(df["iou"].mean())
            seg["median_iou"]  = float(df["iou"].median())
            seg["pct_high_iou"]= float((df["iou"] >= 0.75).mean())
        if "dice" in df.columns:
            seg["mean_dice"]   = float(df["dice"].mean())
        if "boundary_iou" in df.columns:
            seg["mean_boundary_iou"] = float(df["boundary_iou"].mean())
        return seg

    if task == "segmentation":
        run("segmentation", segmentation)

    if "pred_a" in df.columns:
        run("per_class", lambda: per_class_agreement(df).to_dict(orient="records"))

    return out


def derive_summary_columns(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """A copy of ``df`` whose ``agrees`` and ``confidence_delta`` are recomputed.

    ``agrees`` is ``pred_a == pred_b`` and ``confidence_delta`` is
    ``|confidence_a - confidence_b|``, whenever those columns exist; a supplied column is
    replaced. The tolerance on ``confidence_delta`` (1e-5) accepts values rounded to 6
    decimals, as in the demo CSV. compute_all_metrics and generate_ab_report both read
    the derived columns, so that the metrics, the figures and the report agree.

    Returns:
        (frame, issues): the copy, and one message per supplied column that disagreed.
    """
    out, issues = df.copy(), []
    cols = set(out.columns)
    if {"pred_a", "pred_b"} <= cols:
        # As objects: pandas refuses to compare categoricals whose categories differ.
        derived = (out["pred_a"].astype(object) == out["pred_b"].astype(object)).astype(int)
        if "agrees" in cols:
            k = int((pd.to_numeric(out["agrees"], errors="coerce") != derived).sum())
            if k:
                issues.append(f"agrees disagrees with pred_a == pred_b on {k} row(s); "
                              f"derived values used")
        out["agrees"] = derived
    if {"confidence_a", "confidence_b"} <= cols:
        derived = (pd.to_numeric(out["confidence_a"], errors="coerce")
                   - pd.to_numeric(out["confidence_b"], errors="coerce")).abs()
        if "confidence_delta" in cols:
            supplied = pd.to_numeric(out["confidence_delta"], errors="coerce")
            k = int((~np.isclose(supplied, derived, rtol=0.0, atol=1e-5, equal_nan=True)).sum())
            if k:
                issues.append(f"confidence_delta disagrees with |confidence_a - confidence_b| "
                              f"on {k} row(s); derived values used")
        out["confidence_delta"] = derived
    return out, issues


# ---------------------------------------------------------------------------
# Visualisation — standard plots
# ---------------------------------------------------------------------------

def _whitegrid():
    """Seaborn's whitegrid theme for the figures drawn inside the block only.

    sns.set_theme would rewrite matplotlib's global rcParams for every later
    figure in the process, including its Arial-first font list, which lacks
    glyphs that other figures draw (the subscripts of the McNemar plot).
    """
    return plt.rc_context({**sns.axes_style("whitegrid"), **sns.plotting_context("notebook"),
                           "axes.prop_cycle": plt.cycler(color=sns.color_palette("deep"))})


def plot_comparison(
    df: pd.DataFrame,
    output_dir: str = "outputs/plots",
    task: str = "classification",
    prefix: str = "ab",
) -> None:
    """Generate and save the 3 standard A/B diagnostic PNGs.

    The third is per_class_agreement for classification, iou_distribution for
    segmentation. Saved files:
        {prefix}_disagreement_rate.png
        {prefix}_confidence_delta_dist.png
        {prefix}_per_class_agreement.png   (classification only)
        {prefix}_iou_distribution.png      (segmentation only)
    """
    os.makedirs(output_dir, exist_ok=True)
    with _whitegrid():
        _plot_disagreement_rate(df, output_dir, prefix)
        _plot_confidence_delta(df, output_dir, prefix)

        if task == "classification" and "pred_a" in df.columns:
            _plot_per_class_agreement(df, output_dir, prefix)
        if task == "segmentation" and "iou" in df.columns:
            _plot_iou_distribution(df, output_dir, prefix)

    plt.close("all")


def plot_advanced_comparison(
    df: pd.DataFrame,
    output_dir: str = "outputs/plots",
    prefix: str = "ab",
    model_a_name: str = "Model A",
    model_b_name: str = "Model B",
) -> None:
    """Generate 4 advanced A/B diagnostic PNGs.

    Saved files:
        {prefix}_calibration_curve.png            — reliability diagram
        {prefix}_entropy_distribution.png         — prediction entropy A vs B + KL divergence
        {prefix}_confidence_bands.png             — disagreement rate by conf band
        {prefix}_per_class_accuracy_delta.png     — acc(B) − acc(A) per class
    """
    os.makedirs(output_dir, exist_ok=True)
    with _whitegrid():
        _plot_calibration_curve(df, output_dir, prefix, model_a_name, model_b_name)

        if "entropy_a" in df.columns:
            _plot_entropy_distribution(df, output_dir, prefix, model_a_name, model_b_name)
            _plot_confidence_bands(df, output_dir, prefix)

        if "pred_a" in df.columns:
            _plot_per_class_accuracy_delta(df, output_dir, prefix, model_a_name, model_b_name)

    plt.close("all")


# ---------------------------------------------------------------------------
# Standard plot helpers
# ---------------------------------------------------------------------------

# Agreement and disagreement: neutral colours, since agreement says nothing about which
# model is right.
_AGREE_COLOUR = "#90A4AE"
_DISAGREE_COLOUR = "#3F51B5"


def _plot_disagreement_rate(df, output_dir, prefix):
    stat = statistical_significance_test(df)
    agree    = int(df["agrees"].sum())
    disagree = len(df) - agree

    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(["Agree", "Disagree"], [agree, disagree],
                  color=[_AGREE_COLOUR, _DISAGREE_COLOUR], edgecolor="white", linewidth=1.5)
    for bar, count in zip(bars, [agree, disagree]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + len(df) * 0.01,
                f"{count}\n({count/len(df):.1%})", ha="center", va="bottom", fontsize=10)

    p_str  = f"p={stat['p_value']:.4f}" if stat["p_value"] >= 0.0001 else "p<0.0001"
    d_str  = f"d={stat['cohens_d']:.3f} ({stat['effect_magnitude']})"
    ax.set_title(f"A/B Agreement  |  disagreement={disagree/len(df):.1%}\n"
                 f"confidence test: {p_str}  {d_str}", fontsize=9)
    ax.set_ylabel("Number of images")
    ax.set_ylim(0, max(agree, disagree) * 1.2)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, f"{prefix}_disagreement_rate.png"), dpi=150)
    plt.close(fig)


def _plot_confidence_delta(df, output_dir, prefix):
    stat = statistical_significance_test(df)
    pwr  = power_analysis(df)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(df["confidence_delta"], bins=40, color="#2196F3", edgecolor="white", alpha=0.85)
    ax.axvline(df["confidence_delta"].mean(), color="red", linestyle="--",
               label=f"mean={df['confidence_delta'].mean():.3f}")
    ax.axvline(df["confidence_delta"].quantile(0.9), color="#FF9800", linestyle=":",
               label=f"p90={df['confidence_delta'].quantile(0.9):.3f}")

    p_str = f"p={stat['p_value']:.4f}" if stat["p_value"] >= 0.0001 else "p<0.0001"
    box = (f"{statistic_label(stat)}, {p_str}\n"
           f"Cohen's d={stat['cohens_d']:.3f} ({stat['effect_magnitude']})\n"
           f"Power={pwr['achieved_power']:.1%}  n={pwr['n']}")
    ax.text(0.98, 0.95, box, transform=ax.transAxes, va="top", ha="right",
            fontsize=8, bbox=dict(boxstyle="round,pad=0.4", alpha=0.1, edgecolor="#607D8B"))
    ax.set_xlabel("|confidence_a − confidence_b|")
    ax.set_ylabel("Count")
    ax.set_title("Confidence Delta Distribution — A/B Testing (Quin & Weyns 2023)")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, f"{prefix}_confidence_delta_dist.png"), dpi=150)
    plt.close(fig)


_STEELDEFECT_CLASS_NAMES = [
    "scratch", "pit", "roll_mark", "edge_crack", "inclusion",
    "coil_break", "scale", "streak", "sliver", "orange_peel", "clean",
]

def _class_label(class_id: int) -> str:
    try:
        return _STEELDEFECT_CLASS_NAMES[int(class_id)]
    except (IndexError, ValueError, TypeError):
        return str(class_id)


def _plot_per_class_agreement(df, output_dir, prefix):
    stats = per_class_agreement(df)
    fig, ax = plt.subplots(figsize=(max(8, len(stats) * 1.1), 5))
    x_labels = [_class_label(c) for c in stats["class_id"]]
    # One colour and no cut-off: agreement says nothing about which model is right.
    ax.bar(x_labels, stats["agreement_rate"],
           color="#2196F3", edgecolor="white", linewidth=1.2)
    ax.set_ylim(0, 1.15)
    ax.set_xlabel("Defect class (predicted by Model A)")
    ax.set_ylabel("Agreement rate")
    ax.set_title("Per-class Agreement Rate — A vs B")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right", fontsize=9)
    for i, (r, n) in enumerate(zip(stats["agreement_rate"], stats["count"])):
        ax.text(i, r + 0.02, f"n={n}", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, f"{prefix}_per_class_agreement.png"), dpi=150)
    plt.close(fig)


def _plot_iou_distribution(df, output_dir, prefix):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(df["iou"], bins=40, color="#9C27B0", edgecolor="white", alpha=0.85)
    axes[0].axvline(df["iou"].mean(), color="red", linestyle="--",
                    label=f"mean IoU={df['iou'].mean():.3f}")
    if "dice" in df.columns:
        axes[0].axvline(df["dice"].mean(), color="#FF9800", linestyle=":",
                        label=f"mean Dice={df['dice'].mean():.3f}")
    axes[0].set_xlabel("Score (A vs B)")
    axes[0].set_ylabel("Count")
    axes[0].set_title("Mask IoU / Dice Distribution")
    axes[0].legend(fontsize=9)

    if "mask_defect_fraction_a" in df.columns and "mask_defect_fraction_b" in df.columns:
        axes[1].scatter(df["mask_defect_fraction_a"], df["mask_defect_fraction_b"],
                        alpha=0.4, s=10, color="#FF5722")
        lim = max(df["mask_defect_fraction_a"].max(), df["mask_defect_fraction_b"].max()) * 1.05
        axes[1].plot([0, lim], [0, lim], "k--", alpha=0.5, label="perfect agreement")
        axes[1].set_xlabel("Defect fraction — Model A")
        axes[1].set_ylabel("Defect fraction — Model B")
        axes[1].set_title("Defect Coverage: A vs B")
        axes[1].legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, f"{prefix}_iou_distribution.png"), dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Advanced plot helpers
# ---------------------------------------------------------------------------

def _plot_calibration_curve(df, output_dir, prefix, name_a, name_b):
    """Reliability diagram: mean confidence vs fraction correct per confidence bin.

    Only works when a 'label' column (ground truth) is present.
    Falls back to a confidence distribution comparison otherwise.
    """
    has_gt = "label" in df.columns and "pred_a" in df.columns

    fig, ax = plt.subplots(figsize=(6, 5))

    if has_gt:
        n_bins = 10
        bins = np.linspace(0.0, 1.0, n_bins + 1)
        for model, color, name in [("a", "#2196F3", name_a), ("b", "#FF9800", name_b)]:
            conf_col = f"confidence_{model}"
            pred_col = f"pred_{model}"
            confs  = df[conf_col].values
            correct = (df[pred_col].values == df["label"].values).astype(float)
            bin_confs, bin_accs = [], []
            for lo, hi in zip(bins[:-1], bins[1:]):
                mask = (confs > lo) & (confs <= hi)
                if mask.sum() > 0:
                    bin_confs.append(float(confs[mask].mean()))
                    bin_accs.append(float(correct[mask].mean()))
            ax.plot(bin_confs, bin_accs, "o-", color=color, label=name, markersize=5)
        ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Perfect calibration")
        ax.set_xlabel("Mean confidence (per bin)")
        ax.set_ylabel("Fraction correct")
        ax.set_title("Reliability Diagram (Calibration Curve)")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    else:
        # No labels: compare confidence distributions, zoomed to actual data range
        all_conf = pd.concat([df["confidence_a"], df["confidence_b"]])
        x_lo = max(0.0, float(all_conf.quantile(0.01)) - 0.05)
        x_hi = min(1.0, float(all_conf.quantile(0.999)) + 0.02)
        bins = np.linspace(x_lo, x_hi, 35)
        ax.hist(df["confidence_a"], bins=bins, alpha=0.6, color="#2196F3",
                label=f"{name_a}  μ={df['confidence_a'].mean():.3f}", density=True)
        ax.hist(df["confidence_b"], bins=bins, alpha=0.6, color="#FF9800",
                label=f"{name_b}  μ={df['confidence_b'].mean():.3f}", density=True)
        ax.set_xlim(x_lo, x_hi)
        ax.set_xlabel("Confidence score")
        ax.set_ylabel("Density")
        ax.set_title("Confidence Distribution — A vs B\n(no ground-truth labels; zoomed to data range)")

    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, f"{prefix}_calibration_curve.png"), dpi=150)
    plt.close(fig)


def _plot_entropy_distribution(df, output_dir, prefix, name_a, name_b):
    """Overlay histogram of prediction entropy for both models."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    # Histogram overlay
    bins = 35
    axes[0].hist(df["entropy_a"], bins=bins, alpha=0.65, color="#2196F3",
                 label=f"{name_a}  μ={df['entropy_a'].mean():.3f}", density=True)
    axes[0].hist(df["entropy_b"], bins=bins, alpha=0.65, color="#FF9800",
                 label=f"{name_b}  μ={df['entropy_b'].mean():.3f}", density=True)
    axes[0].set_xlabel("Prediction entropy (nats)")
    axes[0].set_ylabel("Density")
    axes[0].set_title("Prediction Entropy Distribution")
    axes[0].legend(fontsize=9)
    axes[0].grid(axis="y", alpha=0.3)

    # KL divergence annotation (Kullback & Leibler 1951)
    try:
        all_ent = pd.concat([df["entropy_a"].dropna(), df["entropy_b"].dropna()])
        bin_edges = np.linspace(all_ent.min(), all_ent.max(), 51)
        hist_a, _ = np.histogram(df["entropy_a"].dropna(), bins=bin_edges, density=True)
        hist_b, _ = np.histogram(df["entropy_b"].dropna(), bins=bin_edges, density=True)
        eps = 1e-10
        ha = hist_a + eps; hb = hist_b + eps
        ha = ha / ha.sum(); hb = hb / hb.sum()
        kl_ab = float(np.sum(ha * np.log(ha / hb)))
        if not np.isfinite(kl_ab) or kl_ab > 50:
            kl_text = r"D_KL(A||B) $\gg$ 0"
            kl_interp = "Non-overlapping distributions"
        elif kl_ab < 0.05:
            kl_text = f"D_KL(A||B) = {kl_ab:.4f}"
            kl_interp = "Similar uncertainty"
        else:
            kl_text = f"D_KL(A||B) = {kl_ab:.4f}"
            kl_interp = "Different uncertainty profiles"
        axes[0].text(0.97, 0.97,
                     f"{kl_text}\n{kl_interp}",
                     transform=axes[0].transAxes, va="top", ha="right",
                     fontsize=8, bbox=dict(boxstyle="round,pad=0.3",
                                           facecolor="white", alpha=0.85,
                                           edgecolor="#607D8B"))
    except Exception:
        pass  # graceful fallback

    # Entropy scatter: A vs B per image, coloured by agreement
    agrees_mask = df["agrees"] == 1
    axes[1].scatter(df.loc[agrees_mask, "entropy_a"],
                    df.loc[agrees_mask, "entropy_b"],
                    alpha=0.25, s=8, color=_AGREE_COLOUR, label="Agree")
    axes[1].scatter(df.loc[~agrees_mask, "entropy_a"],
                    df.loc[~agrees_mask, "entropy_b"],
                    alpha=0.5, s=8, color=_DISAGREE_COLOUR, label="Disagree")
    lim = max(df["entropy_a"].max(), df["entropy_b"].max()) * 1.05
    axes[1].plot([0, lim], [0, lim], "k--", alpha=0.3, lw=1)
    axes[1].set_xlabel(f"Entropy — {name_a}")
    axes[1].set_ylabel(f"Entropy — {name_b}")
    axes[1].set_title("Entropy Scatter: A vs B (by agreement)")
    axes[1].legend(fontsize=9, markerscale=2)
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, f"{prefix}_entropy_distribution.png"), dpi=150)
    plt.close(fig)


def _plot_confidence_bands(df, output_dir, prefix):
    """Disagreement rate per confidence band of Model A."""
    from steeldefect_active_learning.ab_testing.ab_pipeline import confidence_by_band
    band_df = confidence_by_band(df, n_bands=5)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    # Disagreement rate per band: one colour and no cut-off (it decides nothing)
    bars = axes[0].bar(band_df["band"], band_df["disagreement_rate"],
                       color="#2196F3", edgecolor="white", linewidth=1.2)
    for bar, row in zip(bars, band_df.itertuples()):
        axes[0].text(bar.get_x() + bar.get_width() / 2,
                     bar.get_height() + 0.005,
                     f"n={row.n}", ha="center", fontsize=8)
    axes[0].set_ylim(0, 1.0)
    axes[0].set_xlabel("Confidence band (Model A)")
    axes[0].set_ylabel("Disagreement rate")
    axes[0].set_title("Disagreement Rate by Confidence Band\n"
                      "High disagreement at high confidence = systematic difference")
    axes[0].grid(axis="y", alpha=0.3)

    # Entropy per band (if available)
    if "mean_entropy_a" in band_df.columns:
        axes[1].bar(band_df["band"], band_df["mean_entropy_a"],
                    color="#2196F3", alpha=0.7, label="Model A", edgecolor="white")
        if "mean_entropy_b" in band_df.columns:
            axes[1].bar(band_df["band"], band_df["mean_entropy_b"],
                        color="#FF9800", alpha=0.6, label="Model B", edgecolor="white")
        axes[1].set_xlabel("Confidence band (Model A)")
        axes[1].set_ylabel("Mean prediction entropy (nats)")
        axes[1].set_title("Mean Entropy by Confidence Band")
        axes[1].legend(fontsize=9)
        axes[1].grid(axis="y", alpha=0.3)
    else:
        axes[1].axis("off")
        axes[1].text(0.5, 0.5, "entropy not available\n(run with classification task)",
                     ha="center", va="center", transform=axes[1].transAxes,
                     fontsize=10, color="#607D8B")

    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, f"{prefix}_confidence_bands.png"), dpi=150)
    plt.close(fig)


def _plot_per_class_accuracy_delta(df, output_dir, prefix, name_a, name_b):
    """Per-class accuracy delta: acc(B) − acc(A) for each class.

    Green bars: Δ ≥ 0, red bars: Δ < 0, both point estimates with bootstrap intervals.
    The gate's no_class_regression clause decides on per-class lower bounds, not here.

    Requires: pred_a, pred_b, label columns.
    Falls back gracefully if 'label' column is missing.
    """
    n_classes = len(df["label"].unique()) if "label" in df.columns else 5
    fig_h = max(5, 0.5 * n_classes + 2)
    fig, ax = plt.subplots(figsize=(12, fig_h))
    fig.subplots_adjust(top=0.88, bottom=0.12, left=0.18)

    if "label" not in df.columns or "pred_a" not in df.columns or "pred_b" not in df.columns:
        ax.text(0.5, 0.5, "Per-class accuracy delta requires\npred_a, pred_b, label columns",
                ha="center", va="center", fontsize=11, color="#607D8B",
                transform=ax.transAxes)
        ax.axis("off")
        fig.suptitle("Per-class Accuracy Delta — data unavailable", fontsize=10)
        fig.savefig(os.path.join(output_dir, f"{prefix}_per_class_accuracy_delta.png"), dpi=150)
        plt.close(fig)
        return

    classes = sorted(df["label"].unique())
    deltas = []
    acc_a_list = []
    acc_b_list = []
    for c in classes:
        mask = df["label"] == c
        acc_a = float((df.loc[mask, "pred_a"] == c).mean())
        acc_b = float((df.loc[mask, "pred_b"] == c).mean())
        acc_a_list.append(acc_a)
        acc_b_list.append(acc_b)
        deltas.append(acc_b - acc_a)

    # --- C1: Multiple testing correction (Benjamini-Hochberg) ---
    sig_df = per_class_significance_test(df, alpha=0.05, correction="benjamini-hochberg")
    sig_map = {}  # class_name → (p_adj, significant)
    if not sig_df.empty:
        for _, row in sig_df.iterrows():
            sig_map[row["class_name"]] = (row["p_value_adjusted"], row["significant"])

    # --- C2: Bootstrap CIs for per-class accuracy delta ---
    boot_df = bootstrap_per_class_delta(df, n_bootstrap=1000, ci=0.95)
    ci_map = {}  # class_name → (ci_low, ci_high)
    if not boot_df.empty:
        for _, row in boot_df.iterrows():
            ci_map[row["class_name"]] = (row["ci_low"], row["ci_high"])

    x_labels = [_class_label(c) for c in classes]
    bar_colors = ["#4CAF50" if d >= 0 else "#F44336" for d in deltas]

    # Draw bars with bootstrap error bars
    ci_errors_low = []
    ci_errors_high = []
    for i, lbl in enumerate(x_labels):
        if lbl in ci_map:
            ci_low, ci_high = ci_map[lbl]
            ci_errors_low.append(deltas[i] - ci_low)
            ci_errors_high.append(ci_high - deltas[i])
        else:
            ci_errors_low.append(0)
            ci_errors_high.append(0)

    bars = ax.barh(range(len(classes)), deltas, color=bar_colors,
                   edgecolor="white", height=0.6,
                   xerr=[ci_errors_low, ci_errors_high],
                   error_kw=dict(capsize=3, capthick=1, ecolor="#555555", lw=1))
    ax.axvline(0, color="#212121", lw=1.2)

    # Annotate with actual accuracies + significance stars
    x_min = min(deltas) if deltas else -0.1
    x_max = max(deltas) if deltas else 0.1
    x_range = max(abs(x_min), abs(x_max), 0.05)

    for i, (d, a_a, a_b) in enumerate(zip(deltas, acc_a_list, acc_b_list)):
        n_cls = int((df["label"] == classes[i]).sum())
        label = f"A:{a_a:.0%}\u2192B:{a_b:.0%} (n={n_cls})"
        # Add significance stars (BH-corrected)
        lbl = x_labels[i]
        if lbl in sig_map:
            p_adj, is_sig = sig_map[lbl]
            if p_adj < 0.001:
                label += " ***"
            elif p_adj < 0.01:
                label += " **"
            elif p_adj < 0.05:
                label += " *"
        # Adaptive label placement: inside bar if bar is long
        bar_fraction = abs(d) / x_range if x_range > 0 else 0
        if bar_fraction > 0.6 and abs(d) > 0.08:
            x_pos = d * 0.5
            ha = "center"
            txt_color = "white"
            fw = "bold"
        else:
            x_pos = d + (0.005 if d >= 0 else -0.005)
            ha = "left" if d >= 0 else "right"
            txt_color = "#212121"
            fw = "normal"
        ax.text(x_pos, i, label, ha=ha, va="center", fontsize=7,
                color=txt_color, fontweight=fw)

    ax.set_yticks(range(len(classes)))
    ax.set_yticklabels(x_labels, fontsize=9)
    ax.set_xlabel("Accuracy delta  (acc_B − acc_A)")
    ax.set_title("Per-class Accuracy Delta  (BH-corrected, 95% bootstrap CI)\n"
                 "green: Δ ≥ 0  ·  red: Δ < 0  (point estimates)  ·  "
                 "* p<.05  ** p<.01  *** p<.001", fontsize=9)
    ax.grid(axis="x", alpha=0.3)
    ax.invert_yaxis()

    fig.suptitle(f"Per-class Accuracy: {name_b} vs {name_a}",
                 fontsize=11, fontweight="bold", y=0.98)
    fig.savefig(os.path.join(output_dir, f"{prefix}_per_class_accuracy_delta.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Advanced visualisation v2: KDE heatmap, violin, entropy CDF, decomposition
# ---------------------------------------------------------------------------

def plot_advanced_comparison_v2(
    df: pd.DataFrame,
    output_dir: str = "outputs/plots",
    prefix: str = "ab",
    model_a_name: str = "Model A",
    model_b_name: str = "Model B",
) -> None:
    """Generate 4 deeper A/B diagnostic PNGs.

    Saved files:
        {prefix}_kde_heatmap.png            — 2D KDE density of conf_a vs conf_b
        {prefix}_violin_per_class.png       — confidence violin per class (A vs B)
        {prefix}_mcnemar_test.png           — McNemar's two-sided paired test (a diagnostic)
        {prefix}_disagreement_decomposition.png — systematic/borderline/random split
    """
    os.makedirs(output_dir, exist_ok=True)

    _plot_kde_heatmap(df, output_dir, prefix, model_a_name, model_b_name)

    if "pred_a" in df.columns:
        _plot_violin_per_class(df, output_dir, prefix, model_a_name, model_b_name)

    if "pred_a" in df.columns:
        _plot_mcnemar_test(df, output_dir, prefix, model_a_name, model_b_name)

    if "margin_a" in df.columns:
        _plot_disagreement_decomposition(df, output_dir, prefix)

    plt.close("all")


def _plot_kde_heatmap(df, output_dir, prefix, name_a, name_b):
    """2D KDE density contour: confidence_a vs confidence_b."""
    from scipy.stats import gaussian_kde

    fig, ax = plt.subplots(figsize=(6, 5.5))
    fig.subplots_adjust(top=0.88, bottom=0.12, left=0.12, right=0.95)

    ca = df["confidence_a"].values.astype(float)
    cb = df["confidence_b"].values.astype(float)

    # KDE on a grid
    grid_res = 80
    xi = np.linspace(0, 1, grid_res)
    yi = np.linspace(0, 1, grid_res)
    XX, YY = np.meshgrid(xi, yi)
    positions = np.vstack([XX.ravel(), YY.ravel()])
    try:
        kde = gaussian_kde(np.vstack([ca, cb]), bw_method="silverman")
        ZZ = kde(positions).reshape(grid_res, grid_res)
        ax.contourf(XX, YY, ZZ, levels=14, cmap="YlOrRd", alpha=0.85)
        ax.contour(XX, YY, ZZ, levels=6, colors="white", linewidths=0.5, alpha=0.5)
    except Exception:
        print("[metrics] WARNING: KDE contour failed — showing scatter only")

    # Scatter overlay coloured by agreement
    agrees = df["agrees"].values
    ax.scatter(ca[agrees == 1], cb[agrees == 1],
               s=6, alpha=0.25, color=_AGREE_COLOUR, label="Agree")
    ax.scatter(ca[agrees == 0], cb[agrees == 0],
               s=6, alpha=0.45, color=_DISAGREE_COLOUR, label="Disagree")

    # Auto-zoom to where data actually is (with a small margin)
    margin = 0.04
    x_lo = max(0.0, float(np.percentile(ca, 0.5)) - margin)
    x_hi = min(1.0, float(np.percentile(ca, 99.5)) + margin)
    y_lo = max(0.0, float(np.percentile(cb, 0.5)) - margin)
    y_hi = min(1.0, float(np.percentile(cb, 99.5)) + margin)
    ax.plot([x_lo, x_hi], [x_lo, x_hi], "w--", alpha=0.6, lw=1.2, label="Equal confidence")
    ax.set_xlim(x_lo, x_hi); ax.set_ylim(y_lo, y_hi)
    ax.set_xlabel(f"Confidence — {name_a}", fontsize=9)
    ax.set_ylabel(f"Confidence — {name_b}", fontsize=9)
    ax.set_title(
        "2D KDE Density — Confidence Space\n"
        "Hotspots show where most images fall; scatter = agreement/disagreement",
        fontsize=9,
    )
    ax.legend(fontsize=8, markerscale=2)

    fig.savefig(os.path.join(output_dir, f"{prefix}_kde_heatmap.png"), dpi=150)
    plt.close(fig)


def _plot_violin_per_class(df, output_dir, prefix, name_a, name_b):
    """Violin plot of confidence per predicted class (A vs B side-by-side)."""
    classes = sorted(df["pred_a"].unique())
    k = len(classes)

    fig, ax = plt.subplots(figsize=(max(7, k * 1.6), 5))
    fig.subplots_adjust(top=0.86, bottom=0.15)

    width = 0.35
    offsets = {"a": -width / 2, "b": width / 2}
    colors  = {"a": "#2196F3", "b": "#FF9800"}
    labels  = {"a": name_a,    "b": name_b}

    for side, col in [("a", "confidence_a"), ("b", "confidence_b")]:
        data = [df.loc[df["pred_a"] == c, col].values for c in classes]
        data = [d if len(d) > 1 else np.array([0.5, 0.5]) for d in data]
        positions = [i + offsets[side] for i in range(k)]
        parts = ax.violinplot(data, positions=positions,
                              widths=width * 0.9,
                              showmedians=True, showextrema=False)
        for pc in parts["bodies"]:
            pc.set_facecolor(colors[side])
            pc.set_alpha(0.65)
        parts["cmedians"].set_color("#212121")
        parts["cmedians"].set_linewidth(1.5)

    # Agreement rate annotation per class
    for i, c in enumerate(classes):
        sub = df[df["pred_a"] == c]
        ag  = sub["agrees"].mean() if len(sub) > 0 else 0
        n   = len(sub)
        ax.text(i, 1.04, f"n={n}\n{ag:.0%}", ha="center",
                fontsize=7.5, color="#546E7A", va="bottom")

    ax.set_xticks(range(k))
    ax.set_xticklabels([_class_label(c) for c in classes], fontsize=9, rotation=30, ha="right")
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("Confidence score")
    ax.set_title(
        "Confidence Distribution per Class — A vs B\n"
        "Width = density  ·  Bar = median  ·  n / agreement rate shown above",
        fontsize=9,
    )
    legend_patches = [
        mpatches.Patch(color=colors["a"], alpha=0.7, label=name_a),
        mpatches.Patch(color=colors["b"], alpha=0.7, label=name_b),
    ]
    ax.legend(handles=legend_patches, fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    fig.savefig(os.path.join(output_dir, f"{prefix}_violin_per_class.png"), dpi=150)
    plt.close(fig)


def _plot_mcnemar_test(df, output_dir, prefix, name_a, name_b):
    """McNemar's paired classifier test (McNemar 1947), a diagnostic.

    Two-panel figure:
        Left:  2×2 contingency heatmap (A-correct/B-correct counts).
        Right: the two-sided test's results.

    Reads the counts that paired.paired_counts validated and tests them with
    paired.mcnemar_two_sided, as compute_all_metrics does; on a slice that breaks the
    paired contract (no labels, a repeated or missing image id, an 'arm' column), it
    lists why instead.
    """
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    fig.subplots_adjust(top=0.85, bottom=0.12, wspace=0.35)

    pc = paired_counts(df)
    if not pc["valid"]:
        for ax in axes:
            ax.axis("off")
        axes[0].text(0.0, 0.5, "No McNemar test: the slice is not a valid paired evaluation\n\n"
                     + "\n".join(e[:90] for e in pc["errors"][:4]),
                     ha="left", va="center", fontsize=9, color="#607D8B",
                     transform=axes[0].transAxes)
        fig.suptitle("McNemar's Paired Classifier Test — data unavailable", fontsize=10)
        fig.savefig(os.path.join(output_dir, f"{prefix}_mcnemar_test.png"), dpi=150)
        plt.close(fig)
        return

    # paired.py's names: n11 both right, n10 only A right, n01 only B right, n00 both wrong.
    n11, n10 = pc["both_correct"], pc["only_a_correct"]
    n01, n00 = pc["only_b_correct"], pc["both_wrong"]
    n_total = pc["n"]
    discordant = n10 + n01
    result = mcnemar_two_sided(n10, n01)
    p_value = result["p_value"]
    chi2 = result["statistic"] if result["test_used"] == "mcnemar_yates" else float("nan")
    test_type = {"mcnemar_yates": "χ² (continuity-corrected)",
                 "mcnemar_exact": "Exact binomial",
                 "mcnemar_degenerate": "No discordant pairs"}[result["test_used"]]

    # Left panel: 2×2 heatmap (rows: A right / wrong; columns: B right / wrong)
    table = np.array([[n11, n10], [n01, n00]])
    ax = axes[0]
    im = ax.imshow(table, cmap="RdYlGn", vmin=0, vmax=max(n_total // 2, 1))
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"{name_b}\ncorrect", f"{name_b}\nwrong"], fontsize=9)
    ax.set_yticks([0, 1])
    ax.set_yticklabels([f"{name_a}\ncorrect", f"{name_a}\nwrong"], fontsize=9)
    for i in range(2):
        for j in range(2):
            pct = table[i, j] / max(n_total, 1) * 100
            ax.text(j, i, f"{table[i, j]}\n({pct:.1f}%)",
                    ha="center", va="center", fontsize=12, fontweight="bold",
                    color="white" if table[i, j] > n_total * 0.3 else "black")
    ax.set_title("McNemar Contingency Table\n(rows = A, cols = B)", fontsize=9)

    # Right panel: the test's results, and no verdict (the promotion gate decides)
    ax2 = axes[1]
    ax2.axis("off")

    lines = [
        ("Test type:", test_type),
        {"mcnemar_yates": ("χ² statistic:", f"{chi2:.4f}"),
         "mcnemar_exact": ("χ² statistic:", "N/A (exact test)"),
         "mcnemar_degenerate": ("χ² statistic:", "no test: no discordant pairs")}[
            result["test_used"]],
        ("p-value:", f"{p_value:.6f}  (two-sided)"),
        ("", ""),
        ("Discordant pairs:", f"{discordant}  (n₁₀={n10} only A, n₀₁={n01} only B)"),
        ("Concordant pairs:", f"{n11 + n00}  (n₁₁={n11} both, n₀₀={n00} neither)"),
        ("", ""),
        ("Accuracy A:", f"{(n11 + n10) / max(n_total, 1):.1%}"),
        ("Accuracy B:", f"{(n11 + n01) / max(n_total, 1):.1%}"),
        ("", ""),
        ("Note:", "a diagnostic: the promotion gate decides"),
    ]
    y = 0.92
    for key, val in lines:
        if key:
            ax2.text(0.05, y, key, fontsize=9, color="#607D8B",
                     transform=ax2.transAxes, fontstyle="italic")
            ax2.text(0.40, y, val, fontsize=9, color="#212121",
                     transform=ax2.transAxes)
        y -= 0.08

    fig.suptitle("McNemar's Paired Classifier Test (McNemar 1947)\n"
                 "H₀: both models have the same error rate  ·  "
                 "Uses only discordant pairs (n₁₀ vs n₀₁)",
                 fontsize=10, fontweight="bold", y=0.98)

    fig.savefig(os.path.join(output_dir, f"{prefix}_mcnemar_test.png"), dpi=150)
    plt.close(fig)


def _plot_disagreement_decomposition(df, output_dir, prefix):
    """Stacked bar decomposing disagreement into systematic / borderline / random."""
    # Use percentile-based thresholds so the split is meaningful on any data distribution
    all_margins = pd.concat([df["margin_a"], df["margin_b"]])
    margin_threshold_high = float(np.percentile(all_margins, 75))  # top quartile = confident
    margin_threshold_low  = float(np.percentile(all_margins, 25))  # bottom quartile = uncertain

    disagree = df[df["agrees"] == 0].copy()

    if len(disagree) == 0:
        # All agree — show a single bar labeled "0% disagreement"
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.bar(["Disagreement"], [0], color=_AGREE_COLOUR)
        ax.set_ylim(0, 1)
        ax.set_title("Disagreement Decomposition\n(0% disagreement — models fully agree)")
        fig.tight_layout()
        fig.savefig(os.path.join(output_dir, f"{prefix}_disagreement_decomposition.png"), dpi=150)
        plt.close(fig)
        return

    systematic = ((disagree["margin_a"] >= margin_threshold_high) &
                  (disagree["margin_b"] >= margin_threshold_high))
    borderline = ((disagree["margin_a"] < margin_threshold_low) |
                  (disagree["margin_b"] < margin_threshold_low))
    random_dis = ~systematic & ~borderline

    n_total = len(df)
    counts = {
        "Systematic\n(both confident,\ndifferent answer)": systematic.sum(),
        "Borderline\n(at least one\nlow-margin)":          borderline.sum(),
        "Random\n(mid-confidence\ndisagreement)":          random_dis.sum(),
    }

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    fig.subplots_adjust(top=0.87, bottom=0.14, wspace=0.38)

    # Left: absolute counts
    bar_colors = ["#C62828", "#FF9800", "#607D8B"]
    bars = axes[0].bar(list(counts.keys()), list(counts.values()),
                       color=bar_colors, edgecolor="white", linewidth=1.2)
    for bar, count in zip(bars, counts.values()):
        axes[0].text(bar.get_x() + bar.get_width() / 2,
                     bar.get_height() + n_total * 0.005,
                     f"{count}\n({count/n_total:.1%})",
                     ha="center", va="bottom", fontsize=8.5)
    axes[0].set_ylabel("Count")
    axes[0].set_title("Disagreement Decomposition\n(absolute counts)", fontsize=9)
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].set_ylim(0, max(counts.values()) * 1.25)

    # Right: stacked bar (agree + 3 disagree types)
    agree_count = int(df["agrees"].sum())
    all_counts = [agree_count] + list(counts.values())
    all_labels = ["Agree"] + list(counts.keys())
    all_colors = [_AGREE_COLOUR] + bar_colors
    bottom = 0
    for label, count, color in zip(all_labels, all_counts, all_colors):
        axes[1].bar(["All images"], [count], bottom=bottom,
                    color=color, edgecolor="white", linewidth=0.8,
                    label=f"{label.split(chr(10))[0]} ({count/n_total:.0%})")
        bottom += count
    axes[1].set_ylim(0, n_total * 1.05)
    axes[1].set_ylabel("Cumulative count")
    axes[1].set_title("Composition of All Predictions\n(agree + disagree breakdown)", fontsize=9)
    axes[1].legend(loc="upper left", fontsize=7.5, bbox_to_anchor=(1.02, 1))

    fig.suptitle(
        "Disagreement Decomposition\n"
        f"Systematic = both top-quartile margin (>{margin_threshold_high:.2f}, p75) but disagree  "
        f"·  Borderline = bottom-quartile (<{margin_threshold_low:.2f}, p25)",
        fontsize=9, y=1.01,
    )

    fig.savefig(os.path.join(output_dir, f"{prefix}_disagreement_decomposition.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Calibration metrics  (Guo et al. 2017, Ovadia et al. 2019)
# ---------------------------------------------------------------------------

def expected_calibration_error(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 15,
) -> float:
    """Expected Calibration Error (Guo et al. 2017).

    ECE = Σ_{m=1}^{M} (|B_m| / n) · |acc(B_m) - conf(B_m)|

    Args:
        probs:  Predicted probabilities, shape (N, C) or (N,).
        labels: True class indices, shape (N,).
        n_bins: Equal-width confidence bins (default 15).

    Returns:
        ECE in [0, 1]. Lower is better.
    """
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    if probs.ndim == 2:
        confidences = probs.max(axis=1)
        predictions = probs.argmax(axis=1)
    else:
        confidences = probs
        predictions = (probs >= 0.5).astype(np.int64)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(labels)
    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        mask = (confidences > lo) & (confidences <= hi)
        if not mask.any():
            continue
        acc = float(np.mean(predictions[mask] == labels[mask]))
        conf = float(np.mean(confidences[mask]))
        ece += (mask.sum() / n) * abs(acc - conf)
    return float(ece)


def maximum_calibration_error(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 15,
) -> float:
    """Maximum Calibration Error (Guo et al. 2017).

    MCE = max_m |acc(B_m) - conf(B_m)|

    Args:
        probs:  Predicted probabilities, shape (N, C) or (N,).
        labels: True class indices, shape (N,).
        n_bins: Equal-width confidence bins (default 15).

    Returns:
        MCE in [0, 1]. Lower is better.
    """
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    if probs.ndim == 2:
        confidences = probs.max(axis=1)
        predictions = probs.argmax(axis=1)
    else:
        confidences = probs
        predictions = (probs >= 0.5).astype(np.int64)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    mce = 0.0
    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        mask = (confidences > lo) & (confidences <= hi)
        if not mask.any():
            continue
        acc = float(np.mean(predictions[mask] == labels[mask]))
        conf = float(np.mean(confidences[mask]))
        mce = max(mce, abs(acc - conf))
    return float(mce)


def calibration_under_shift(
    df: pd.DataFrame,
    n_quartiles: int = 4,
    n_bins: int = 15,
) -> pd.DataFrame:
    """Calibration by entropy quartile — reveals degradation under shift (Ovadia 2019).

    Ovadia et al. 2019 showed that calibration degrades for high-entropy
    (uncertain) predictions under covariate shift.  This function groups
    predictions by their entropy quartile and reports ECE / accuracy per group.

    Requires columns:
        'probs_a'   — numpy array or list of softmax probs for Model A
        'labels'    — true class indices
        'entropy_a' — prediction entropy of Model A

    Returns:
        DataFrame with columns: quartile, entropy_range, ece, accuracy,
        mean_confidence, n_samples.
    """
    if "entropy_a" not in df.columns or "label" not in df.columns:
        return pd.DataFrame()

    entropy = df["entropy_a"].values
    q_edges = np.quantile(entropy, np.linspace(0, 1, n_quartiles + 1))
    rows = []

    for q in range(n_quartiles):
        lo, hi = q_edges[q], q_edges[q + 1]
        if q == n_quartiles - 1:
            mask = (entropy >= lo) & (entropy <= hi)
        else:
            mask = (entropy >= lo) & (entropy < hi)

        if mask.sum() < 2:
            continue

        labels_q = df.loc[mask, "label"].values.astype(np.int64)
        conf_q = df.loc[mask, "confidence_a"].values.astype(np.float64)
        pred_q = df.loc[mask, "pred_a"].values.astype(np.int64) if "pred_a" in df.columns else None

        if pred_q is not None:
            acc = float(np.mean(pred_q == labels_q))
        else:
            acc = float("nan")

        # ECE on this group using confidence column
        probs_1d = conf_q
        if pred_q is not None:
            ece_q = float(
                np.sum(
                    np.abs(
                        (pred_q == labels_q).astype(float) - conf_q
                    )
                ) / len(labels_q)
            )
        else:
            ece_q = float("nan")

        rows.append({
            "quartile": q + 1,
            "entropy_range": f"[{lo:.3f}, {hi:.3f}]",
            "ece": ece_q,
            "accuracy": acc,
            "mean_confidence": float(conf_q.mean()),
            "n_samples": int(mask.sum()),
        })

    return pd.DataFrame(rows)


def aleatoric_epistemic_report(df: pd.DataFrame) -> pd.DataFrame:
    """Per-class aleatoric vs. epistemic uncertainty report (Kendall & Gal 2017).

    Requires BALD scores computed with compute_uncertainty_bald_full().
    Expects columns: 'pred_a', 'bald_epistemic', 'bald_aleatoric'.

    High aleatoric per class  → inherently ambiguous (label noise, overlapping appearance).
    High epistemic per class  → model needs more labeled data for that class.

    Returns:
        DataFrame with columns: class_id, mean_aleatoric, mean_epistemic,
        epistemic_fraction, n_samples.
    """
    required = {"pred_a", "bald_epistemic", "bald_aleatoric"}
    if not required.issubset(df.columns):
        return pd.DataFrame()

    rows = []
    for class_id, grp in df.groupby("pred_a"):
        mean_al = float(grp["bald_aleatoric"].mean())
        mean_ep = float(grp["bald_epistemic"].mean())
        total = mean_al + mean_ep + 1e-12
        rows.append({
            "class_id": int(class_id),
            "mean_aleatoric": mean_al,
            "mean_epistemic": mean_ep,
            "epistemic_fraction": mean_ep / total,
            "n_samples": len(grp),
        })

    return pd.DataFrame(rows).sort_values("epistemic_fraction", ascending=False)


# ---------------------------------------------------------------------------
# Multiple testing correction (Benjamini-Hochberg)  — C1
# ---------------------------------------------------------------------------

def per_class_significance_test(
    df: pd.DataFrame,
    alpha: float = 0.05,
    correction: str = "benjamini-hochberg",
) -> pd.DataFrame:
    """Per-class accuracy comparison with multiple testing correction.

    For each class c:
        1. Compute acc_A(c) and acc_B(c)
        2. McNemar's test on the 2x2 contingency (A-correct/B-correct)
        3. Collect all raw p-values
        4. Apply correction to control family-wise or FDR error rate

    Corrections:
        bonferroni:          p_adj = p * n_tests.  Controls FWER.  Conservative.
        benjamini-hochberg:  Rank p-values, p_adj(i) = p * m / rank.  Controls FDR.
        holm:                Step-down Bonferroni.  Less conservative than Bonferroni.

    With 11 defect classes at alpha=0.05, uncorrected FWER = 1-(0.95)^11 = 43%.
    BH controls FDR at 5%.

    Args:
        df:         A/B DataFrame with pred_a, pred_b, label columns.
        alpha:      Significance level.
        correction: Multiple testing correction method.

    Returns:
        DataFrame with: class_name, acc_a, acc_b, delta, n_samples,
        p_value_raw, p_value_adjusted, significant.
    """
    from scipy import stats as sp_stats

    required = {"pred_a", "pred_b", "label"}
    if not required.issubset(df.columns):
        return pd.DataFrame()

    classes = sorted(df["label"].unique())
    rows = []

    for c in classes:
        mask = df["label"] == c
        sub = df.loc[mask]
        n = int(mask.sum())
        if n == 0:
            continue

        a_correct = (sub["pred_a"] == c)
        b_correct = (sub["pred_b"] == c)
        acc_a = float(a_correct.mean())
        acc_b = float(b_correct.mean())

        # McNemar contingency on discordant pairs
        n01 = int((a_correct & ~b_correct).sum())   # A right, B wrong
        n10 = int((~a_correct & b_correct).sum())   # B right, A wrong
        discordant = n01 + n10

        if discordant == 0:
            p_raw = 1.0
        elif discordant >= 25:
            chi2 = (abs(n01 - n10) - 1) ** 2 / discordant
            p_raw = float(sp_stats.chi2.sf(chi2, df=1))
        else:
            p_raw = float(sp_stats.binomtest(n01, discordant, 0.5).pvalue)

        rows.append({
            "class_name": _class_label(c),
            "acc_a": acc_a,
            "acc_b": acc_b,
            "delta": acc_b - acc_a,
            "n_samples": n,
            "p_value_raw": p_raw,
        })

    if not rows:
        return pd.DataFrame()

    result = pd.DataFrame(rows)
    m = len(result)
    raw_p = result["p_value_raw"].values.copy()

    if correction == "bonferroni":
        adj_p = np.minimum(raw_p * m, 1.0)

    elif correction == "holm":
        order = np.argsort(raw_p)
        adj_p = np.zeros(m)
        for rank_idx, orig_idx in enumerate(order):
            adj_p[orig_idx] = raw_p[orig_idx] * (m - rank_idx)
        # Enforce monotonicity (step-down)
        running_max = 0.0
        for orig_idx in order:
            running_max = max(running_max, adj_p[orig_idx])
            adj_p[orig_idx] = min(running_max, 1.0)

    else:  # benjamini-hochberg (default)
        order = np.argsort(raw_p)
        adj_p = np.zeros(m)
        for rank_idx, orig_idx in enumerate(order):
            adj_p[orig_idx] = raw_p[orig_idx] * m / (rank_idx + 1)
        # Enforce monotonicity (step-up): walk backwards
        for i in range(m - 2, -1, -1):
            orig_idx = order[i]
            next_idx = order[i + 1]
            adj_p[orig_idx] = min(adj_p[orig_idx], adj_p[next_idx])
        adj_p = np.minimum(adj_p, 1.0)

    result["p_value_adjusted"] = adj_p
    result["significant"] = adj_p < alpha
    return result.sort_values("delta", ascending=True)


# ---------------------------------------------------------------------------
# Bootstrap CIs for per-class accuracy delta  — C2
# ---------------------------------------------------------------------------

def bootstrap_per_class_delta(
    df: pd.DataFrame,
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    random_state: int = 42,
) -> pd.DataFrame:
    """Bootstrap confidence intervals for per-class accuracy delta (B − A).

    For each class c:
        1. Select rows where label == c
        2. Resample with replacement n_bootstrap times
        3. Compute delta = acc_B − acc_A on each resample
        4. Return percentile CI

    Args:
        df:           A/B DataFrame with pred_a, pred_b, label.
        n_bootstrap:  Number of resamples (default 1000).
        ci:           Confidence level (default 0.95).
        random_state: Seed for reproducibility.

    Returns:
        DataFrame: class_name, delta_mean, ci_low, ci_high, n_samples.
    """
    required = {"pred_a", "pred_b", "label"}
    if not required.issubset(df.columns):
        return pd.DataFrame()

    rng = np.random.default_rng(random_state)
    alpha = (1 - ci) / 2
    classes = sorted(df["label"].unique())
    rows = []

    for c in classes:
        mask = df["label"] == c
        sub = df.loc[mask]
        n = int(mask.sum())
        if n < 2:
            rows.append({
                "class_name": _class_label(c),
                "delta_mean": 0.0,
                "ci_low": 0.0,
                "ci_high": 0.0,
                "n_samples": n,
            })
            continue

        a_correct = (sub["pred_a"] == c).values
        b_correct = (sub["pred_b"] == c).values

        boot_deltas = np.empty(n_bootstrap, dtype=np.float64)
        for b in range(n_bootstrap):
            idx = rng.integers(0, n, size=n)
            acc_a = a_correct[idx].mean()
            acc_b = b_correct[idx].mean()
            boot_deltas[b] = acc_b - acc_a

        rows.append({
            "class_name": _class_label(c),
            "delta_mean": float(boot_deltas.mean()),
            "ci_low": float(np.percentile(boot_deltas, alpha * 100)),
            "ci_high": float(np.percentile(boot_deltas, (1 - alpha) * 100)),
            "n_samples": n,
        })

    return pd.DataFrame(rows)
