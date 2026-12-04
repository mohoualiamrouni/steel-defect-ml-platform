"""Unit tests for the A/B testing cascade in `ab_testing/metrics.py`."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from steeldefect_active_learning.ab_testing.metrics import (
    BOOTSTRAP_STATISTICS,
    _jackknife,
    apply_cuped,
    bootstrap_ci,
    compute_all_metrics,
    correct_pvalues,
    cuped_difference,
    mcnemar_test,
    per_class_mcnemar,
    per_class_significance_test,
    power_analysis,
    required_sample_size,
    srm_check,
    statistical_significance_test,
    statistic_label,
)


# ---------------------------------------------------------------------------
# Multiple-testing correction
# ---------------------------------------------------------------------------

class TestCorrectPvalues:
    def test_bonferroni_matches_known(self):
        # All p = 0.04, k = 5 → corrected = 0.20.
        out = correct_pvalues([0.04] * 5, method="bonferroni", alpha=0.05)
        np.testing.assert_allclose(out["p_corrected"], [0.20] * 5)
        assert not out["reject"].any()

    def test_holm_monotonic(self):
        ps = [0.001, 0.01, 0.03, 0.06, 0.5]
        out = correct_pvalues(ps, method="holm", alpha=0.05)
        # Holm-corrected p-values must be monotone non-decreasing in the original order.
        ranks = np.argsort(ps)
        adjusted_in_rank_order = out["p_corrected"][ranks]
        assert np.all(np.diff(adjusted_in_rank_order) >= -1e-12)

    def test_bh_smaller_than_bonferroni(self):
        ps = [0.001, 0.01, 0.04, 0.06, 0.5]
        bh   = correct_pvalues(ps, method="benjamini-hochberg")
        bonf = correct_pvalues(ps, method="bonferroni")
        assert (bh["p_corrected"] <= bonf["p_corrected"] + 1e-12).all()

    def test_none_passthrough(self):
        out = correct_pvalues([0.001, 0.5], method="none", alpha=0.05)
        np.testing.assert_allclose(out["p_corrected"], [0.001, 0.5])
        assert out["reject"].tolist() == [True, False]

    def test_empty_input(self):
        out = correct_pvalues([], method="benjamini-hochberg")
        assert len(out["p_corrected"]) == 0

    def test_invalid_method_raises(self):
        with pytest.raises(ValueError):
            correct_pvalues([0.05], method="xyz")

    def test_bh_relaxes_at_the_boundary(self):
        # Raw p = 0.03 rejects alone; BH multiplies it by 3 / 1 and rejects nothing.
        out = correct_pvalues([0.03, 0.5, 0.6], method="benjamini-hochberg", alpha=0.05)
        np.testing.assert_allclose(out["p_corrected"], [0.09, 0.6, 0.6])
        assert not out["reject"].any()

    @pytest.mark.parametrize("method, sm_method", [
        ("bonferroni", "bonferroni"), ("holm", "holm"), ("benjamini-hochberg", "fdr_bh"),
    ])
    def test_the_built_in_correction_is_statsmodels(self, monkeypatch, method, sm_method):
        # It runs only without statsmodels, which CI always has: it was never tested, and
        # it rejected on adjusted p < alpha where statsmodels rejects on p <= its threshold.
        import sys
        from statsmodels.stats.multitest import multipletests
        rng = np.random.default_rng(0)
        cases = [rng.uniform(0.0, 1.0, k) for k in (1, 2, 5, 11, 40)] + [
            rng.uniform(0.0, 0.1, 11), np.full(6, 0.01), np.array([0.05]),
            np.array([0.025, 0.05]),                           # Holm's thresholds, met exactly
            np.array([0.01, 0.0125, 0.0167, 0.025, 0.05]),     # BH's last threshold, met
            np.array([0.05 / 11] * 3 + [0.5] * 8), np.array([0.0, 1.0, 0.3, 0.3, 0.3]),
        ]
        expected = [multipletests(p, alpha=0.05, method=sm_method)[:2] for p in cases]
        monkeypatch.setitem(sys.modules, "statsmodels.stats.multitest", None)
        for p, (reject, p_corrected) in zip(cases, expected):
            out = correct_pvalues(p, method=method, alpha=0.05)
            np.testing.assert_array_equal(out["reject"], reject)
            np.testing.assert_array_equal(out["p_corrected"], p_corrected)
        assert correct_pvalues([0.05], method=method, alpha=0.05)["reject"].tolist() == [True]

    def test_none_rejects_at_alpha(self):
        assert correct_pvalues([0.05, 0.0500001], method="none")["reject"].tolist() == [True, False]

    def test_the_per_class_figure_uses_the_same_correction(self, ab_df_classification):
        table = per_class_significance_test(ab_df_classification, correction="holm")
        expected = correct_pvalues(table["p_value_raw"].to_numpy(), method="holm")
        np.testing.assert_array_equal(table["p_value_adjusted"], expected["p_corrected"])
        np.testing.assert_array_equal(table["significant"], expected["reject"])


# ---------------------------------------------------------------------------
# SRM
# ---------------------------------------------------------------------------

class TestSRM:
    def test_balanced_passes(self):
        out = srm_check(500, 500, expected_ratio=0.5)
        assert out["srm_detected"] is False
        assert out["p_value"] > 0.99

    def test_imbalanced_flags(self):
        # 600/400 split is roughly 7σ off 50/50 — SRM should fire.
        out = srm_check(600, 400, expected_ratio=0.5)
        assert out["srm_detected"] is True
        assert out["p_value"] < 1e-3

    def test_zero_n(self):
        out = srm_check(0, 0)
        assert out["applicable"] is False and out["srm_detected"] is None
        assert np.isnan(out["p_value"])


# ---------------------------------------------------------------------------
# McNemar
# ---------------------------------------------------------------------------

class TestMcNemar:
    def test_no_ground_truth_returns_not_applicable(self):
        df = pd.DataFrame({"pred_a": [0, 1], "pred_b": [0, 1]})  # no label column
        out = mcnemar_test(df)
        assert out["applicable"] is False

    def test_paired_correctness_yates(self, rng):
        # Construct discordant pairs > 25 to trigger Yates branch.
        n = 200
        correct_a = rng.random(n) < 0.7
        correct_b = correct_a.copy()
        flip_idx = rng.integers(0, n, size=60)
        correct_b[flip_idx] = ~correct_b[flip_idx]
        df = pd.DataFrame({
            "correct_a": correct_a.astype(int),
            "correct_b": correct_b.astype(int),
        })
        out = mcnemar_test(df)
        assert out["applicable"] is True
        assert out["test_used"] == "mcnemar_yates"
        assert 0.0 <= out["p_value"] <= 1.0

    def test_exact_branch_triggers_for_small_discordant(self):
        df = pd.DataFrame({
            "correct_a": [1, 0, 1, 1, 1, 0, 1, 0, 1, 1],
            "correct_b": [1, 1, 1, 0, 1, 0, 1, 0, 1, 0],
        })
        out = mcnemar_test(df)
        # 3 discordant pairs → exact branch
        assert out["test_used"] == "mcnemar_exact"

    def test_per_class_mcnemar_returns_corrected_pvalues(self, ab_df_classification):
        out = per_class_mcnemar(
            ab_df_classification, correction="benjamini-hochberg", alpha=0.05,
        )
        assert len(out) == 11
        assert "p_corrected" in out.columns
        assert "reject" in out.columns
        # BH-corrected p-values should be ≥ raw p-values.
        assert (out["p_corrected"].values >= out["p_value"].values - 1e-12).all()

    @pytest.mark.parametrize("b, c, test_used, p_value", [
        (5, 14, "mcnemar_exact", 0.063568115234375),   # 2 P(X <= 5), X ~ Bin(19, 1/2)
        (12, 24, "mcnemar_yates", 0.0667535),          # chi2 = 121 / 36
    ])
    def test_reference_two_sided(self, b, c, test_used, p_value):
        df = pd.DataFrame({"correct_a": [1] * b + [0] * c + [1] * 10,
                           "correct_b": [0] * b + [1] * c + [1] * 10})
        out = mcnemar_test(df)
        assert (out["b"], out["c"], out["test_used"]) == (b, c, test_used)
        assert out["p_value"] == pytest.approx(p_value, rel=1e-5)
        assert out["n_concordant"] == 10

    def test_yates_does_not_underflow(self):
        df = pd.DataFrame({"correct_a": [0] * 80, "correct_b": [1] * 80})
        # abs=0: pytest.approx would otherwise accept 0.0 within its default 1e-12.
        assert mcnemar_test(df)["p_value"] == pytest.approx(1.0239e-18, rel=1e-4, abs=0)

    def test_invalid_correctness_is_not_applicable(self):
        # A missing outcome used to count as correct (NaN is truthy).
        df = pd.DataFrame({"correct_a": [1.0, 0.0, 1.0], "correct_b": [1.0, np.nan, 0.0]})
        out = mcnemar_test(df)
        assert out["applicable"] is False
        assert "missing value" in out["reason"]

    def test_per_class_mcnemar_reads_rows_by_position(self, ab_df_classification):
        df = ab_df_classification
        ref = per_class_mcnemar(df)
        frames = [
            df.sort_values("confidence_a"),
            df.sample(frac=1.0, random_state=7),
            pd.concat([df.iloc[:250], df.iloc[250:]]),
            df.set_index("image_path"),
        ]
        for frame in frames:
            pd.testing.assert_frame_equal(per_class_mcnemar(frame), ref)
        subset = df[df["label"] != 3]
        pd.testing.assert_frame_equal(per_class_mcnemar(subset),
                                      per_class_mcnemar(subset.reset_index(drop=True)))

    def test_per_class_mcnemar_without_labels_is_empty_with_a_reason(self):
        df = pd.DataFrame({"correct_a": [1, 0], "correct_b": [1, 1]})
        out = per_class_mcnemar(df)
        assert out.empty and "class column 'label' is missing" in out.attrs["reason"]

    def test_per_class_mcnemar_on_a_frame_without_rows(self, ab_df_classification):
        out = per_class_mcnemar(ab_df_classification.iloc[:0])
        assert out.empty and out.attrs["reason"] == "no rows"
        assert list(out.columns) == ["class_id", "n", "b", "c", "statistic", "p_value",
                                     "p_corrected", "reject", "test_used", "alternative"]

    @pytest.mark.parametrize("b, c, test_used, p_value", [
        (10, 14, "mcnemar_exact", 0.5412561893463135),    # 24 discordant pairs: exact
        (10, 15, "mcnemar_yates", 0.4237107971667936),    # 25: Yates from the threshold
    ])
    def test_exact_below_25_discordant_pairs(self, b, c, test_used, p_value):
        df = pd.DataFrame({"correct_a": [1] * b + [0] * c, "correct_b": [0] * b + [1] * c})
        out = mcnemar_test(df)
        assert out["test_used"] == test_used
        assert out["p_value"] == pytest.approx(p_value, rel=1e-12, abs=0)


# ---------------------------------------------------------------------------
# CUPED
# ---------------------------------------------------------------------------

class TestCUPED:
    def test_reduces_variance_when_correlated(self, rng):
        n = 1000
        x = rng.normal(0.0, 1.0, size=n)
        y = 2.0 * x + rng.normal(0.0, 1.0, size=n)
        df = pd.DataFrame({"y": y, "x": x})
        adj = apply_cuped(df, "y", "x")
        var_y = float(np.var(y, ddof=1))
        var_y_cuped = float(np.var(adj["y_cuped"].values, ddof=1))
        # Theoretical reduction: 1 - rho^2 ≈ 4/5 → var should drop ~80%.
        assert var_y_cuped < var_y * 0.5

    def test_constant_covariate_is_noop(self, rng):
        # When the covariate has zero variance, theta=0 and y_cuped == y.
        n = 100
        df = pd.DataFrame({"y": rng.normal(size=n), "x": np.zeros(n)})
        adj = apply_cuped(df, "y", "x")
        np.testing.assert_allclose(adj["y_cuped"].values, adj["y"].values, atol=1e-9)
        assert adj.attrs["y_cuped_theta"] == 0.0

    def test_missing_columns_raise(self):
        df = pd.DataFrame({"y": [1, 2, 3]})
        with pytest.raises(ValueError):
            apply_cuped(df, "y", "missing")
        with pytest.raises(ValueError):
            apply_cuped(df, "missing", "y")

    def test_a_single_mean_does_not_move(self, rng):
        # Why the paired evaluation has no CUPED: the adjustment of one sample, centred
        # on its own mean, sums to zero, however much it narrows the spread of the values.
        x = rng.normal(size=500)
        df = pd.DataFrame({"y": 0.8 * x + rng.normal(0.0, 0.3, 500), "x": x})
        adj = apply_cuped(df, "y", "x")
        assert adj["y_cuped"].mean() == pytest.approx(df["y"].mean(), abs=1e-12)
        assert adj["y_cuped"].std() < 0.5 * df["y"].std()

    @staticmethod
    def _traffic_split(n=4_000, effect=0.02, seed=9):
        # Each image is routed to one model at random. Its served confidence follows a
        # difficulty that the incumbent's confidence in an earlier run also measures.
        rng = np.random.default_rng(seed)
        difficulty = rng.normal(0.0, 0.10, n)
        arm = np.where(rng.random(n) < 0.5, "a", "b")
        conf_a = 0.70 + difficulty + rng.normal(0.0, 0.05, n)
        conf_b = 0.70 + effect + difficulty + rng.normal(0.0, 0.05, n)
        prior = 0.70 + difficulty + rng.normal(0.0, 0.03, n)
        return pd.DataFrame({"arm": arm, "confidence_a": conf_a, "confidence_b": conf_b,
                             "prior_confidence": prior})

    def test_cuped_narrows_the_difference_between_arms(self):
        df = self._traffic_split()
        out = cuped_difference(df, "prior_confidence")
        served = np.where(df["arm"] == "b", df["confidence_b"], df["confidence_a"])
        assert out["difference"] == pytest.approx(
            served[df["arm"] == "b"].mean() - served[df["arm"] == "a"].mean(), rel=1e-12)
        # rho^2 is about 0.01 / (0.01 + 0.0009) * 0.01 / (0.01 + 0.0025) = 0.73.
        assert 0.2 < out["variance_ratio"] < 0.35 and out["se_cuped"] < out["se"]
        assert out["ci_low_cuped"] < 0.02 < out["ci_high_cuped"]
        assert out["ci_high_cuped"] - out["ci_low_cuped"] < 0.6 * (out["ci_high"] - out["ci_low"])
        assert (out["n_a"] + out["n_b"], out["applicable"]) == (4_000, True)

    @pytest.mark.parametrize("change, message", [
        (lambda df: df, "output of a compared model"),
        (lambda df: df.drop(columns="arm"), "no 'arm' column"),
        (lambda df: df.assign(arm="a"), "at least two images"),
        (lambda df: df.assign(arm=df["arm"].replace({"b": "B"})), "exactly 'a' or 'b'"),
    ])
    def test_cuped_difference_refuses(self, change, message):
        df = self._traffic_split(n=100)
        covariate = "entropy_a" if message.startswith("output") else "prior_confidence"
        with pytest.raises(ValueError, match=message):
            cuped_difference(change(df.assign(entropy_a=0.5)), covariate)

    @pytest.mark.parametrize("alpha", [0.0, 1.0])
    def test_cuped_difference_refuses_a_level_outside_0_1(self, alpha):
        with pytest.raises(ValueError, match="alpha"):
            cuped_difference(self._traffic_split(n=100), "prior_confidence", alpha=alpha)


# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------

class TestBootstrap:
    @staticmethod
    def _pairs(n=300, shift=0.02, seed=5):
        # The confidences spread widely across images; B's exceeds A's by a steady 0.02.
        rng = np.random.default_rng(seed)
        a = rng.uniform(0.30, 0.95, n)
        return a, a + shift + rng.normal(0.0, 0.02, n)

    def test_each_image_is_resampled_with_both_confidences(self):
        a, b = self._pairs()
        out = bootstrap_ci(a, b, "mean_diff", n_resamples=2_000)
        # Paired half-width about 1.96 * 0.02 / sqrt(300) = 0.0023. Resampling A and B
        # apart, as this function did, gives about 1.96 * sqrt(2 * 0.19^2 / 300) = 0.03,
        # an interval that holds 0.
        assert 0.015 < out["ci_low"] < out["estimate"] < out["ci_high"] < 0.025
        assert out["estimate"] == pytest.approx(np.mean(b - a), rel=1e-12)
        assert (out["unit"], out["n_units"], out["n_resamples"]) == ("image", 300, 2_000)

    def test_the_difference_is_b_minus_a(self):
        a, b = self._pairs()
        swapped = bootstrap_ci(b, a, "mean_diff", n_resamples=500)
        assert swapped["estimate"] < 0 and swapped["ci_high"] < 0

    def test_d_z_is_the_standardised_paired_effect(self):
        a, b = self._pairs()
        d = b - a
        out = bootstrap_ci(a, b, "d_z", n_resamples=500)
        assert out["estimate"] == pytest.approx(d.mean() / d.std(ddof=1), rel=1e-10)
        assert out["ci_low"] < out["estimate"] < out["ci_high"]

    @pytest.mark.parametrize("statistic", BOOTSTRAP_STATISTICS)
    @pytest.mark.parametrize("clustered", [False, True])
    def test_the_jackknife_leaves_one_unit_out(self, statistic, clustered):
        # From running sums, in O(n); the old loop rebuilt the pooled sample n times.
        d = np.random.default_rng(2).normal(0.1, 1.0, 60)
        units = np.repeat(np.arange(20), 3) if clustered else np.arange(60)
        sums = [np.bincount(units, weights=d), np.bincount(units, weights=d * d),
                np.bincount(units).astype(float)]

        def statistic_of(x):
            return x.mean() if statistic == "mean_diff" else x.mean() / x.std(ddof=1)

        np.testing.assert_allclose(_jackknife(statistic, *sums),
                                   [statistic_of(d[units != u]) for u in range(len(sums[0]))],
                                   rtol=1e-10)

    def test_bca_step_by_step(self):
        a, b = self._pairs(n=50)
        d = b - a
        out = bootstrap_ci(a, b, "mean_diff", n_resamples=999, seed=11)
        boot = d[np.random.default_rng(11).integers(0, 50, size=(999, 50))].mean(axis=1)
        z0 = stats.norm.ppf((np.sum(boot < d.mean()) + np.sum(boot <= d.mean())) / (2 * 999))
        jack = np.array([np.delete(d, i).mean() for i in range(50)])
        dev = jack.mean() - jack
        accel = np.sum(dev ** 3) / (6 * np.sum(dev ** 2) ** 1.5)
        levels = [stats.norm.cdf(z0 + (z0 + z) / (1 - accel * (z0 + z)))
                  for z in stats.norm.ppf([0.025, 0.975])]
        # The (B + 1) p-th resampled values: the default interpolation sits one inside.
        np.testing.assert_allclose([out["ci_low"], out["ci_high"]],
                                   np.quantile(boot, levels, method="weibull"), rtol=1e-10)

    def test_blocks_of_resamples_change_nothing(self, monkeypatch):
        from steeldefect_active_learning.ab_testing import metrics
        a, b = self._pairs(n=40)
        whole = bootstrap_ci(a, b, "d_z", n_resamples=300, seed=4)
        monkeypatch.setattr(metrics, "_BOOTSTRAP_BLOCK", 7 * 40)       # 7 resamples a block
        assert bootstrap_ci(a, b, "d_z", n_resamples=300, seed=4) == whole

    def test_clusters_are_resampled_whole(self):
        # Ten coils of 30 images whose differences share a coil effect: resampling the
        # images takes 300 correlated differences for independent ones.
        rng = np.random.default_rng(8)
        coil = np.repeat(np.arange(10), 30)
        a = rng.uniform(0.3, 0.9, 300)
        b = a + 0.02 + rng.normal(0.0, 0.03, 10)[coil] + rng.normal(0.0, 0.005, 300)
        by_image = bootstrap_ci(a, b, n_resamples=2_000)
        by_coil = bootstrap_ci(a, b, n_resamples=2_000, clusters=coil)
        assert (by_coil["unit"], by_coil["n_units"]) == ("cluster", 10)
        assert by_coil["estimate"] == pytest.approx(by_image["estimate"], rel=1e-12)
        assert (by_coil["ci_high"] - by_coil["ci_low"]) > 3 * (by_image["ci_high"] - by_image["ci_low"])

    def test_bca_covers_a_skewed_mean(self):
        # 400 samples of 40 centred exponential differences: the 90 % interval of the
        # mean holds 0 in 86 % of them, SciPy's BCa in 85.5 % on the same samples (a
        # skewed mean at n = 40 is the bootstrap's known weak spot). Coverage is too
        # blunt to see the acceleration's sign; test_bca_step_by_step checks the formula.
        rng = np.random.default_rng(12)
        covered = 0
        for k in range(400):
            d = rng.exponential(1.0, 40) - 1.0
            out = bootstrap_ci(np.zeros(40), d, n_resamples=1_000, alpha=0.1, seed=k)
            covered += out["ci_low"] <= 0.0 <= out["ci_high"]
        assert 0.84 <= covered / 400 <= 0.95

    def test_degenerate_samples(self):
        single = bootstrap_ci([0.5], [0.6], n_resamples=10)
        assert np.isnan(single["ci_low"]) and single["n_resamples"] == 0
        steady = bootstrap_ci(np.zeros(30), np.full(30, 0.25), n_resamples=50)
        assert (steady["ci_low"], steady["estimate"], steady["ci_high"]) == (0.25, 0.25, 0.25)
        undefined = bootstrap_ci(np.zeros(30), np.full(30, 0.25), "d_z", n_resamples=50)
        assert np.isinf(undefined["estimate"]) and np.isnan(undefined["ci_low"])

    @pytest.mark.parametrize("kwargs", [
        {"statistic": "cohens_d"}, {"method": "basic"}, {"alpha": 0.0}, {"n_resamples": 0},
        {"n_resamples": 2.5}, {"b": np.zeros(4)}, {"b": np.array([0.1, np.nan, 0.2, 0.3, 0.4])},
        {"clusters": [1, 2, None, 3, 3]}, {"clusters": [1, 2]},
    ])
    def test_invalid_arguments_raise(self, kwargs):
        with pytest.raises(ValueError):
            bootstrap_ci(**{"a": np.zeros(5), "b": np.full(5, 0.1), **kwargs})


# ---------------------------------------------------------------------------
# Statistical significance test
# ---------------------------------------------------------------------------

class TestStatisticalSignificance:
    @staticmethod
    def _pairs(n=300, shift=0.0, noise=0.05, seed=1):
        # Confidences that spread widely across images; B's is A's plus a shift and noise.
        rng = np.random.default_rng(seed)
        a = rng.uniform(0.30, 0.95, n)
        return pd.DataFrame({"confidence_a": a, "confidence_b": a + shift + rng.normal(0.0, noise, n)})

    def test_the_paired_tests_are_scipys(self):
        df = self._pairs(shift=0.01)
        stat = statistical_significance_test(df)
        ref = stats.ttest_rel(df["confidence_b"], df["confidence_a"])
        ci = ref.confidence_interval(0.95)
        assert stat["t_stat"] == pytest.approx(ref.statistic, rel=1e-12) and stat["df"] == 299
        assert stat["p_value"] == pytest.approx(ref.pvalue, rel=1e-9)
        assert (stat["ci_low"], stat["ci_high"]) == pytest.approx((ci.low, ci.high), rel=1e-9)
        wilcoxon = stats.wilcoxon(df["confidence_b"] - df["confidence_a"])
        assert stat["wilcoxon_stat"] == wilcoxon.statistic
        assert stat["wilcoxon_p"] == pytest.approx(wilcoxon.pvalue, rel=1e-9)
        assert statistic_label(stat) == f"paired t = {ref.statistic:.2f}"

    def test_the_pairing_sees_a_steady_shift_that_two_sample_tests_miss(self):
        # B = A + 0.01 on every image, give or take 0.005: the spread of the confidences
        # across images (sd 0.19) swamps Welch's t, which this block used to run.
        df = self._pairs(n=400, shift=0.01, noise=0.005, seed=3)
        stat = statistical_significance_test(df)
        assert stat["p_value"] < 1e-50 and stat["wilcoxon_p"] < 1e-50
        assert 0.009 < stat["ci_low"] < 0.01 < stat["ci_high"] < 0.011
        assert stat["correlation"] > 0.99
        assert stats.ttest_ind(df["confidence_b"], df["confidence_a"], equal_var=False).pvalue > 0.3

    def test_a_null_shift_is_not_significant(self, ab_df_balanced):
        assert statistical_significance_test(ab_df_balanced)["p_value"] > 0.01

    def test_effect_sizes(self):
        df = self._pairs(shift=0.02, seed=4)
        stat = statistical_significance_test(df)
        d = df["confidence_b"] - df["confidence_a"]
        assert stat["d_z"] == pytest.approx(d.mean() / d.std(), rel=1e-12)
        assert stat["d_z_hedges"] == pytest.approx(stat["d_z"] * (1 - 3 / (4 * 299 - 1)), rel=1e-12)
        sd_av = (df["confidence_a"].std() + df["confidence_b"].std()) / 2
        assert stat["d_av"] == pytest.approx(d.mean() / sd_av, rel=1e-12)
        assert stat["effect_magnitude"] == "negligible"           # |d_av| about 0.1

    def test_no_normality_pre_test_picks_the_test(self):
        # Uniform confidences failed Shapiro-Wilk and switched the block to Mann-Whitney U,
        # normal ones kept Welch's t; both now get the same two paired tests.
        rng = np.random.default_rng(1)
        for a, b in [(rng.uniform(0.5, 1.0, 300), rng.uniform(0.5, 1.0, 300)),
                     (rng.normal(0.70, 0.05, 200), rng.normal(0.68, 0.05, 200))]:
            stat = statistical_significance_test(pd.DataFrame({"confidence_a": a, "confidence_b": b}))
            assert {"t_stat", "wilcoxon_p"} <= set(stat)
            assert not {"test_used", "u_stat", "shapiro_p_a", "cohens_d"} & set(stat)

    def test_incomplete_pairs_are_dropped_together(self):
        df = self._pairs(n=50)
        df.loc[[1, 2], "confidence_a"] = np.nan
        df.loc[[2, 9], "confidence_b"] = np.nan
        stat = statistical_significance_test(df)
        kept = df.dropna()
        assert (stat["n"], stat["n_dropped"]) == (47, 3)
        assert stat["mean_diff"] == pytest.approx((kept["confidence_b"] - kept["confidence_a"]).mean())

    @pytest.mark.parametrize("shift, t_stat, p_value", [(0.0, 0.0, 1.0), (0.25, math.inf, 0.0)])
    def test_identical_differences(self, shift, t_stat, p_value):
        a = np.arange(20) / 64.0                               # exact in binary
        stat = statistical_significance_test(pd.DataFrame({"confidence_a": a,
                                                           "confidence_b": a + shift}))
        assert (stat["t_stat"], stat["p_value"], stat["ci_low"], stat["ci_high"]) == (
            t_stat, p_value, shift, shift)
        expected = 1.0 if shift == 0 else stats.wilcoxon(np.full(20, shift)).pvalue
        assert stat["wilcoxon_p"] == pytest.approx(expected, rel=1e-12)

    def test_one_pair_has_no_test(self):
        stat = statistical_significance_test(pd.DataFrame({"confidence_a": [0.5, np.nan],
                                                           "confidence_b": [0.6, 0.7]}))
        assert (stat["n"], stat["n_dropped"], stat["significant"]) == (1, 1, False)
        assert math.isnan(stat["p_value"]) and math.isnan(stat["d_z"])

    def test_obrien_fleming_reads_the_paired_normal_score(self):
        # Independent confidences: the paired t-test of d = conf_b - conf_a, as a z with
        # the same tail probability, against z_{alpha/2} at the run's single look.
        rng = np.random.default_rng(1)
        df = pd.DataFrame({"confidence_a": rng.uniform(0.5, 1.0, 300),
                           "confidence_b": rng.uniform(0.5, 1.0, 300)})
        block = compute_all_metrics(df, sequential="obrien_fleming")["sequential"]
        paired = stats.ttest_rel(df["confidence_b"], df["confidence_a"])
        assert block["z_observed"] == pytest.approx(
            np.sign(paired.statistic) * stats.norm.isf(paired.pvalue / 2), rel=1e-9)
        assert block["z_critical"] == pytest.approx(stats.norm.isf(0.025), rel=1e-12)
        assert (block["look"], block["n_looks"], block["n"]) == (1, 1, 300)
        assert block["rejects_h0"] is False and "decision" not in block

    def test_obrien_fleming_rejects_when_every_difference_is_the_same(self):
        # B's confidence is A's plus 0.25 on every image: t is infinite.
        a = np.linspace(0.10, 0.40, 200)
        df = pd.DataFrame({"confidence_a": a, "confidence_b": a + 0.25})
        block = compute_all_metrics(df, sequential="obrien_fleming")["sequential"]
        assert block["z_observed"] > 1e6 and block["rejects_h0"] is True


class TestSequentialBlock:
    @staticmethod
    def _shifted(n=400, shift=0.01, seed=3):
        # B = A + 0.01 + small noise on the same images: a sure paired gain that the
        # spread of the confidences across images hides from two-sample tests.
        rng = np.random.default_rng(seed)
        a = rng.uniform(0.30, 0.95, n)
        return pd.DataFrame({"confidence_a": a,
                             "confidence_b": a + shift + rng.normal(0.0, 0.005, n)})

    def test_msprt_reads_the_pairs(self):
        df = self._shifted()
        out = compute_all_metrics(df, sequential="msprt")
        block = out["sequential"]
        assert block["method"] == "msprt" and block["difference"] == "confidence_b - confidence_a"
        assert block["rejects_h0"] is True and 0.0 < block["cs_low"] < 0.01 < block["cs_high"] < 0.02
        assert block["mean_diff"] == pytest.approx((df["confidence_b"] - df["confidence_a"]).mean())
        assert out["statistical"]["p_value"] < 1e-50     # the paired t-test sees it too
        assert "decision" not in block

    def test_msprt_is_the_sequential_module_on_the_differences(self):
        from steeldefect_active_learning.ab_testing.sequential import MSPRT
        df = self._shifted(n=120, shift=0.0)
        block = compute_all_metrics(df, sequential="msprt", alpha=0.1)["sequential"]
        test = MSPRT(alpha=0.1)
        look = test.update_batch((df["confidence_b"] - df["confidence_a"]).to_numpy())
        assert (block["p_av"], block["cs_low"], block["cs_high"], block["rejects_h0"]) == (
            look["p_value"], look["ci_low"], look["ci_high"], look["rejects_h0"])
        assert block["mixing_var"] == test.mixing_var

    def test_incomplete_pairs_are_dropped_not_misaligned(self):
        df = self._shifted(n=100)
        df.loc[[3, 50], "confidence_a"] = np.nan
        df.loc[[7], "confidence_b"] = np.nan
        block = compute_all_metrics(df, sequential="msprt")["sequential"]
        kept = df.dropna(subset=["confidence_a", "confidence_b"])
        assert (block["n"], block["n_dropped"]) == (97, 3)
        assert block["mean_diff"] == pytest.approx((kept["confidence_b"] - kept["confidence_a"]).mean())


class TestPower:
    def test_the_detectable_shift_is_the_paired_sensitivity(self):
        df = TestStatisticalSignificance._pairs(n=400, seed=2)
        out = power_analysis(df, alpha=0.05, power=0.8)
        sd = (df["confidence_b"] - df["confidence_a"]).std()
        z = stats.norm.isf(0.025) + stats.norm.ppf(0.8)
        assert out["detectable_shift"] == pytest.approx(z * sd / 20.0, rel=1e-12)
        assert out == {"n": 400, "sd_diff": pytest.approx(sd, rel=1e-12), "alpha": 0.05,
                       "power": 0.8, "detectable_shift": out["detectable_shift"]}

    def test_the_paired_test_detects_that_shift_with_the_stated_power(self):
        # 4,000 simulated samples of 200 differences at the detectable shift: the paired
        # t-test at alpha = 0.05 rejects in about 80 % of them (the shift uses z, not t).
        n, sd = 200, 0.05
        shift = (stats.norm.isf(0.025) + stats.norm.ppf(0.8)) * sd / math.sqrt(n)
        d = np.random.default_rng(5).normal(shift, sd, (4_000, n))
        t = d.mean(axis=1) / (d.std(axis=1, ddof=1) / math.sqrt(n))
        assert 0.77 < (2 * stats.t.sf(np.abs(t), n - 1) <= 0.05).mean() < 0.83

    def test_power_needs_two_pairs(self):
        # Post hoc power at the observed effect, which this block returned, is gone.
        out = power_analysis(pd.DataFrame({"confidence_a": [np.nan, 0.5],
                                           "confidence_b": [0.4, np.nan]}))
        assert out["n"] == 0 and math.isnan(out["detectable_shift"])
        assert "achieved_power" not in out

    def test_required_sample_size_counts_paired_images(self):
        # (1.96 + 0.84)^2 * 0.15^2 / 0.05^2 = 70.6: 71 images; the two-sample formula this
        # function used said 142 per group.
        assert required_sample_size(0.05, sigma=0.15) == 71
        with pytest.raises(ValueError):
            required_sample_size(0.0)


# ---------------------------------------------------------------------------
# compute_all_metrics integration
# ---------------------------------------------------------------------------

class TestComputeAllMetrics:
    def test_srm_is_not_applicable_to_a_paired_evaluation(self, ab_df_classification):
        # It used to run on a fabricated n // 2 split, which always passed.
        srm = compute_all_metrics(ab_df_classification)["srm"]
        assert srm["applicable"] is False and srm["srm_detected"] is None
        assert "'arm'" in srm["reason"]

    def test_srm_with_a_valid_arm_column(self, ab_df_classification):
        arms = np.where(np.arange(len(ab_df_classification)) < 300, "a", "b")   # 300 / 200
        srm = compute_all_metrics(ab_df_classification.assign(arm=arms))["srm"]
        assert srm["applicable"] is True and (srm["n_a"], srm["n_b"]) == (300, 200)
        assert srm["srm_detected"] is True       # p = 7.7e-6 against 50/50

    def test_srm_rejects_unknown_arm_values(self, ab_df_classification):
        arms = np.where(np.arange(len(ab_df_classification)) < 250, "A", "B")
        srm = compute_all_metrics(ab_df_classification.assign(arm=arms))["srm"]
        assert srm["applicable"] is False and "'a' or 'b'" in srm["reason"]

    def test_per_class_mcnemar_with_correction(self, ab_df_classification):
        out = compute_all_metrics(
            ab_df_classification,
            correction="benjamini-hochberg",
        )
        assert out["per_class_mcnemar"]["method"] == "benjamini-hochberg"
        assert len(out["per_class_mcnemar"]["rows"]) == 11

    def test_paired_counts_block(self):
        df = pd.DataFrame({
            "image_id": ["i1", "i2", "i3", "i4", "i5", "i6"],
            "label":    [0, 0, 0, 1, 1, 1],
            "pred_a":   [0, 0, 1, 1, 0, 1],
            "pred_b":   [0, 1, 0, 0, 0, 2],
        })
        pc = compute_all_metrics(df)["paired_counts"]
        assert pc["valid"] is True and pc["id_col"] == "image_id"
        # i1 both, i2 only A, i3 only B, i4 only A, i5 neither, i6 only A
        assert [pc[c] for c in ("both_correct", "only_a_correct", "only_b_correct",
                                "both_wrong")] == [1, 3, 1, 1]
        assert [(r["class"], r["only_a_correct"], r["only_b_correct"])
                for r in pc["per_class"]] == [(0, 1, 1), (1, 2, 0)]

    def test_mcnemar_blocks_match_counts(self, ab_df_classification):
        out = compute_all_metrics(ab_df_classification)
        pc = out["paired_counts"]
        assert (out["mcnemar"]["b"], out["mcnemar"]["c"]) == (pc["only_a_correct"], pc["only_b_correct"])
        assert out["mcnemar"]["n_concordant"] == pc["both_correct"] + pc["both_wrong"]
        assert out["mcnemar"]["alternative"] == "two-sided"
        rows = out["per_class_mcnemar"]["rows"]
        assert [(r["class_id"], r["b"], r["c"]) for r in rows] == [
            (r["class"], r["only_a_correct"], r["only_b_correct"]) for r in pc["per_class"]]

    def test_invalid_slice_omits_mcnemar_blocks(self, ab_df_classification):
        doubled = pd.concat([ab_df_classification] * 2)
        out = compute_all_metrics(doubled)
        assert out["paired_counts"]["valid"] is False
        assert any("duplicated row(s)" in e for e in out["paired_counts"]["errors"])
        assert "mcnemar" not in out and "per_class_mcnemar" not in out
        assert "statistical" in out and "disagreement" in out   # diagnostics still run

    def test_documented_job_schema_runs(self, ab_df_classification):
        # The decision job's slice has no 'agrees' / 'confidence_delta': both are derived.
        df = ab_df_classification.drop(columns=["agrees", "confidence_delta"])
        out = compute_all_metrics(df)
        assert out["diagnostic_errors"] == []
        expected = float((df["pred_a"] != df["pred_b"]).mean())
        assert out["disagreement"]["rate"] == pytest.approx(expected)
        assert out["delta"]["mean"] == pytest.approx(
            float((df["confidence_a"] - df["confidence_b"]).abs().mean()))

    def test_stale_agrees_is_replaced(self, ab_df_classification):
        df = ab_df_classification.copy()
        df.loc[df.index[:7], "agrees"] = 1 - df.loc[df.index[:7], "agrees"]
        out = compute_all_metrics(df)
        assert out["diagnostic_errors"] == [{
            "block": "input",
            "error": "agrees disagrees with pred_a == pred_b on 7 row(s); derived values used"}]
        assert out["disagreement"]["rate"] == pytest.approx(float((df["pred_a"] != df["pred_b"]).mean()))

    def test_stale_confidence_delta_is_replaced(self, ab_df_classification):
        df = ab_df_classification.copy()
        df.loc[df.index[:5], "confidence_delta"] += 0.01
        out = compute_all_metrics(df)
        assert out["diagnostic_errors"] == [{
            "block": "input",
            "error": "confidence_delta disagrees with |confidence_a - confidence_b| on 5 row(s); "
                     "derived values used"}]

    def test_a_missing_arm_makes_srm_not_applicable(self, ab_df_classification):
        arms = np.where(np.arange(len(ab_df_classification)) < 250, "a", "b").astype(object)
        arms[3] = None
        srm = compute_all_metrics(ab_df_classification.assign(arm=arms))["srm"]
        assert srm["applicable"] is False and "1 missing" in srm["reason"]

    @pytest.mark.filterwarnings("ignore:The default of observed=False:FutureWarning")
    def test_categorical_predictions_with_different_categories(self, ab_df_classification):
        # B predicts a class A never does: pandas refuses to compare the two categoricals.
        df = ab_df_classification.assign(**{c: "c" + ab_df_classification[c].astype(str)
                                            for c in ("label", "pred_a", "pred_b")})
        df["pred_a"] = df["pred_a"].replace("c4", "c5")
        cat = df.astype({c: "category" for c in ("label", "pred_a", "pred_b")})
        assert set(cat["pred_a"].cat.categories) != set(cat["pred_b"].cat.categories)
        out = compute_all_metrics(cat)
        assert out["paired_counts"] == compute_all_metrics(df)["paired_counts"]
        assert out["paired_counts"]["valid"] is True
        assert out["disagreement"]["rate"] == pytest.approx(float((df["pred_a"] != df["pred_b"]).mean()))

    def test_unknown_correction_fails_only_its_block(self, ab_df_classification):
        out = compute_all_metrics(ab_df_classification, correction="sidak")
        assert [e["block"] for e in out["diagnostic_errors"]] == ["per_class_mcnemar"]
        assert "per_class_mcnemar" not in out and "mcnemar" in out
        assert out["paired_counts"]["valid"] is True

    def test_repeated_columns_give_an_invalid_block(self, ab_df_classification):
        df = pd.concat([ab_df_classification, ab_df_classification[["label"]]], axis=1)
        out = compute_all_metrics(df)
        assert out["paired_counts"]["errors"] == ["repeated column names: ['label']"]
        assert "mcnemar" not in out

    @pytest.mark.filterwarnings("ignore::RuntimeWarning")
    def test_failed_diagnostic_is_recorded_not_raised(self, ab_df_classification):
        df = ab_df_classification.assign(confidence_a="high")
        out = compute_all_metrics(df)
        failed = {e["block"] for e in out["diagnostic_errors"]}
        assert {"statistical", "power"} <= failed
        assert "statistical" not in out and "power" not in out
        assert out["paired_counts"]["valid"] is True and "mcnemar" in out

    def test_cuped_only_when_covariate(self, ab_df_classification):
        out = compute_all_metrics(ab_df_classification, cuped_covariate=None)
        assert "cuped" not in out

    def test_cuped_does_not_apply_to_a_paired_evaluation(self, ab_df_classification):
        # The block used to adjust |conf_a - conf_b| by entropy_a, an output of model A,
        # and report 1 - rho^2 as a variance reduction that no estimator had.
        df = ab_df_classification.assign(prior_confidence=0.5)
        block = compute_all_metrics(df, cuped_covariate="prior_confidence")["cuped"]
        assert block["applicable"] is False and "paired evaluation" in block["reason"]

    def test_cuped_refuses_a_model_output(self, ab_df_classification):
        out = compute_all_metrics(ab_df_classification, cuped_covariate="entropy_a")
        assert "cuped" not in out
        assert any(e["block"] == "cuped" and "output of a compared model" in e["error"]
                   for e in out["diagnostic_errors"])

    def test_cuped_on_a_traffic_split(self, ab_df_classification, rng):
        n = len(ab_df_classification)
        df = ab_df_classification.assign(arm=np.where(np.arange(n) % 2, "b", "a"),
                                         prior_confidence=rng.uniform(0.4, 0.9, n))
        block = compute_all_metrics(df, cuped_covariate="prior_confidence")["cuped"]
        assert block["applicable"] is True and (block["n_a"], block["n_b"]) == (250, 250)
        assert block == cuped_difference(df, "prior_confidence")

    def test_bootstrap_only_when_requested(self, ab_df_classification):
        out = compute_all_metrics(ab_df_classification, bootstrap_n=0)
        assert "bootstrap" not in out
        out2 = compute_all_metrics(ab_df_classification, bootstrap_n=200)
        assert "bootstrap" in out2

    def test_the_bootstrap_block_is_paired(self, ab_df_classification):
        block = compute_all_metrics(ab_df_classification, bootstrap_n=300)["bootstrap"]
        d = ab_df_classification["confidence_b"] - ab_df_classification["confidence_a"]
        assert set(block) == {"difference", "resampling_unit", "n_dropped", "mean_diff", "d_z"}
        assert (block["difference"], block["resampling_unit"], block["n_dropped"]) == (
            "confidence_b - confidence_a", "image", 0)
        assert block["mean_diff"]["estimate"] == pytest.approx(d.mean(), rel=1e-12)
        assert block["d_z"]["estimate"] == pytest.approx(d.mean() / d.std(), rel=1e-10)

    def test_the_bootstrap_block_resamples_the_clusters(self, ab_df_classification):
        df = ab_df_classification.assign(coil_id=np.arange(len(ab_df_classification)) // 5)
        block = compute_all_metrics(df, bootstrap_n=200, cluster_col="coil_id")["bootstrap"]
        assert block["resampling_unit"] == "coil_id"
        assert (block["mean_diff"]["unit"], block["mean_diff"]["n_units"]) == ("cluster", 100)
