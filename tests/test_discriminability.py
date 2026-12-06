"""The discriminability figures' ANOVA F: Fisher's F, clusters of one coil included."""
import warnings

import numpy as np
import pytest
from scipy.stats import f_oneway

from defect_clustering.clustering import advanced_viz as defect_viz
from flatness_clustering.clustering import advanced_viz as flatness_viz

MODULES = pytest.mark.parametrize("viz", [flatness_viz, defect_viz], ids=["flatness", "defect"])


@MODULES
def test_anova_f_equals_scipy(viz):
    rng = np.random.default_rng(0)
    labels = np.repeat(np.arange(4), [5, 7, 3, 9])
    X = rng.normal(size=(24, 6)) + labels[:, None] * np.arange(6) * 0.3
    expected = [f_oneway(*[X[labels == c, j] for c in range(4)]).statistic for j in range(6)]
    np.testing.assert_allclose(viz.anova_f(X, labels), expected, rtol=1e-10)


@MODULES
def test_a_cluster_of_one_coil_no_longer_zeroes_every_f(viz):
    rng = np.random.default_rng(1)
    labels = np.array([0] * 8 + [1] * 8 + [2])            # cluster 2 holds one coil
    X = rng.normal(size=(17, 3)) + labels[:, None]
    f = viz.anova_f(X, labels)
    assert np.isfinite(f).all() and (f > 0).all()
    # Fisher's F with the single coil as a group of its own.
    k, n = 3, 17
    means = np.stack([X[labels == c].mean(axis=0) for c in range(k)])
    between = sum((labels == c).sum() * (means[c] - X.mean(axis=0)) ** 2 for c in range(k))
    within = sum(((X[labels == c] - means[c]) ** 2).sum(axis=0) for c in range(k))
    np.testing.assert_allclose(f, (between / (k - 1)) / (within / (n - k)))


@MODULES
def test_undefined_f_values_are_marked(viz):
    labels = np.array([0, 0, 1, 1])
    X = np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 2.0], [1.0, 2.0]])
    f = viz.anova_f(X, labels)
    assert np.isnan(f[0])          # no spread at all
    assert np.isinf(f[1])          # varies between the clusters only
    assert np.isnan(viz.anova_f(X, np.zeros(4))).all()       # a single cluster


@MODULES
def test_degenerate_cases_do_not_depend_on_rounding(viz):
    # 0.1 is not a binary fraction: the sums of squares come out near 1e-30 instead of 0,
    # and their ratio used to be returned as F (12 for the first column, 5e31 for the
    # second). scipy's f_oneway says NaN and inf.
    labels = np.repeat([0, 1, 2], 3)
    X = np.column_stack([np.full(9, 0.1), np.repeat([0.1, 0.2, 0.7], 3), np.arange(9) * 0.1])
    f = viz.anova_f(X, labels)
    assert np.isnan(f[0]) and f[1] == np.inf
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")            # scipy's ConstantInputWarning
        expected = f_oneway(*[X[labels == c, :2] for c in range(3)]).statistic
    assert np.isnan(expected[0]) and expected[1] == np.inf
    np.testing.assert_allclose(f[2], f_oneway(*[X[labels == c, 2] for c in range(3)]).statistic)


def test_between_cluster_sums_of_squares_split_the_total():
    from sklearn.preprocessing import StandardScaler

    from flatness_clustering.clustering.report import _between_cluster_ss

    rng = np.random.default_rng(3)
    labels = np.repeat(np.arange(5), [4, 9, 1, 6, 10])
    Z = StandardScaler().fit_transform(rng.normal(size=(30, 8)) + labels[:, None] * 0.7)
    between = _between_cluster_ss(Z, labels)
    within = sum(((Z[labels == c] - Z[labels == c].mean(axis=0)) ** 2).sum(axis=0)
                 for c in range(5))
    # A standardised feature has a total sum of squares of N = 30.
    np.testing.assert_allclose(between + within, np.full(8, 30.0))
    assert (between >= 0).all()


@MODULES
def test_the_figure_draws_with_a_cluster_of_one_coil(viz, tmp_path):
    rng = np.random.default_rng(2)
    n_features = 1105 if viz is flatness_viz else 1008
    labels = np.array([0] * 10 + [1] * 10 + [2])
    X = rng.normal(size=(21, n_features)) + labels[:, None] * 0.5
    out = tmp_path / "f.png"
    viz.plot_feature_discriminability(X, labels, str(out))
    assert out.stat().st_size > 0
