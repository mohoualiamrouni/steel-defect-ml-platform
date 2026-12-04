"""The comparison of clustering representations behind the H2 and H4-A rules."""

import numpy as np
import pytest
from sklearn.cluster import KMeans
from sklearn.metrics import normalized_mutual_info_score, silhouette_score

from defect_clustering.analysis.group_analysis import compare_representations


def _data(seed, n=150, noise=(1.0, 1.6)):
    """Three classes in 4-D; ``b`` is noisier than ``a`` by default."""
    rng = np.random.default_rng(seed)
    y = np.repeat(np.arange(3), n // 3)
    centers = rng.normal(0.0, 1.5, (3, 4))
    return y, {"a": centers[y] + rng.normal(0.0, noise[0], (n, 4)),
               "b": centers[y] + rng.normal(0.0, noise[1], (n, 4))}


def _kmeans(X, seed):
    return KMeans(n_clusters=3, random_state=seed, n_init=10).fit_predict(X.astype(np.float32))


def test_each_score_is_a_mean_over_the_seeds():
    y, reps = _data(0)
    table = compare_representations(y, reps, 3, baseline="a", n_seeds=3, n_bootstrap=0,
                                    random_state=5).set_index("representation")
    for name, X in reps.items():
        preds = [_kmeans(X, 5 + s) for s in range(3)]
        nmi = [normalized_mutual_info_score(y, p) for p in preds]
        row = table.loc[name]
        assert row["nmi"] == pytest.approx(np.mean(nmi), abs=1e-12)
        assert (row["nmi_seed_min"], row["nmi_seed_max"]) == (min(nmi), max(nmi))
        sil = np.mean([silhouette_score(X.astype(np.float32), p) for p in preds])
        assert row["silhouette"] == pytest.approx(sil, abs=1e-5)
    assert table.loc["b", "delta_nmi"] == pytest.approx(table.loc["b", "nmi"] - table.loc["a", "nmi"])
    assert table[["delta_ci_low", "delta_ci_high"]].isna().all().all()  # no bootstrap, no interval


def test_the_interval_is_the_basic_interval_of_the_refitted_resamples():
    # The resamples recomputed by hand: the same draws of images and seeds, both
    # clusterings fitted again on each, then 2 * gain minus the upper and lower quantiles,
    # taken at the (B + 1) p-th of the B gains.
    y, reps = _data(2, n=60)
    n_boot, seed = 40, 9
    table = compare_representations(y, reps, 3, baseline="a", n_seeds=2, n_bootstrap=n_boot,
                                    random_state=seed).set_index("representation")
    _, bootstrap_seq = np.random.SeedSequence(seed).spawn(2)
    rng = np.random.default_rng(bootstrap_seq)
    gains = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        s = int(rng.integers(0, 2**31 - 1))
        gains.append(normalized_mutual_info_score(y[idx], _kmeans(reps["b"][idx], s))
                     - normalized_mutual_info_score(y[idx], _kmeans(reps["a"][idx], s)))
    gain = table.loc["b", "delta_nmi"]
    # The (B + 1) p-th gains: the default interpolation would sit one gain inside.
    q_low, q_high = np.quantile(gains, [0.025, 0.975], method="weibull")
    assert table.loc["b", "delta_ci_low"] == pytest.approx(2 * gain - q_high, abs=1e-12)
    assert table.loc["b", "delta_ci_high"] == pytest.approx(2 * gain - q_low, abs=1e-12)


def test_a_representation_compared_with_itself_has_a_zero_width_interval():
    # Each resample fits both on the same images with the same seed: the gain is 0 in all.
    y, reps = _data(1)
    reps["a_copy"] = reps["a"].copy()
    table = compare_representations(y, reps, 3, baseline="a", n_seeds=2, n_bootstrap=25,
                                    compare=["a_copy"]).set_index("representation")
    assert table.loc["a_copy", ["delta_nmi", "delta_ci_low", "delta_ci_high"]].tolist() == [0.0] * 3


def test_only_the_compared_representations_get_an_interval():
    y, reps = _data(3)
    reps["c"] = 2.0 * reps["a"]
    table = compare_representations(y, reps, 3, baseline="a", n_seeds=1, n_bootstrap=20,
                                    compare=["b"]).set_index("representation")
    assert np.isfinite(table.loc["b", ["delta_ci_low", "delta_ci_high"]].astype(float)).all()
    assert table.loc[["a", "c"], ["delta_ci_low", "delta_ci_high"]].isna().all().all()


def test_a_clear_gain_has_an_interval_above_zero():
    y, reps = _data(4, n=240, noise=(1.6, 0.6))  # b far less noisy than a
    row = compare_representations(y, reps, 3, baseline="a", n_seeds=2,
                                  n_bootstrap=60).set_index("representation").loc["b"]
    assert row["delta_nmi"] > 0.1 and row["delta_ci_low"] > 0


def test_the_same_random_state_gives_the_same_table():
    y, reps = _data(5)
    first = compare_representations(y, reps, 3, baseline="a", n_seeds=2, n_bootstrap=15, random_state=1)
    second = compare_representations(y, reps, 3, baseline="a", n_seeds=2, n_bootstrap=15, random_state=1)
    assert first.equals(second)


def test_the_silhouette_can_use_a_subsample():
    y, reps = _data(6)
    full = compare_representations(y, reps, 3, baseline="a", n_seeds=1, n_bootstrap=0)
    sub = compare_representations(y, reps, 3, baseline="a", n_seeds=1, n_bootstrap=0,
                                  silhouette_sample=60)
    assert np.isfinite(sub["silhouette"]).all()
    assert sub["nmi"].equals(full["nmi"])  # only the silhouette changes


@pytest.mark.parametrize("kwargs", [dict(baseline="c"), dict(baseline="a", n_seeds=0),
                                    dict(baseline="a", n_bootstrap=-1),
                                    dict(baseline="a", alpha=0.0),
                                    dict(baseline="a", compare=["a"]),
                                    dict(baseline="a", compare=["c"])])
def test_invalid_arguments_are_refused(kwargs):
    y, reps = _data(7)
    with pytest.raises(ValueError):
        compare_representations(y, reps, 3, **kwargs)


def test_a_representation_with_the_wrong_number_of_rows_is_refused():
    y, reps = _data(8)
    reps["b"] = reps["b"][:-1]
    with pytest.raises(ValueError, match="rows"):
        compare_representations(y, reps, 3, baseline="a", n_seeds=1, n_bootstrap=0)
