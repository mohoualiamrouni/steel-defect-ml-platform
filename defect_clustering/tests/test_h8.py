"""H8's statistics (``defect_clustering/analysis/h8.py``): the unit-weighted NMI, the unit
bootstrap and its draws, the intervals and the readings. Synthetic data only; every exact
comparison runs k-means on one thread, where it is deterministic."""
import math

import numpy as np
import pytest
from sklearn.metrics import normalized_mutual_info_score
from threadpoolctl import threadpool_limits

from defect_clustering.analysis import h8
from defect_clustering.analysis.group_analysis import compare_representations


def _blobs(n_units=60, per_unit=(1, 3), k=3, dim=5, sep=4.0, seed=0):
    rng = np.random.default_rng(seed)
    sizes = rng.integers(per_unit[0], per_unit[1] + 1, n_units)
    centres = rng.standard_normal((k, dim)) * sep
    X, y, units, start = [], [], [], 0
    for u, s in enumerate(sizes):
        c = u % k
        effect = rng.standard_normal(dim)
        X.append(centres[c] + effect + 0.3 * rng.standard_normal((s, dim)))
        y += [c] * s
        units.append(np.arange(start, start + s))
        start += s
    return np.vstack(X).astype(np.float32), np.array(y), units


def test_the_weighted_nmi_is_sklearns_with_unit_weights_and_counts_a_weight_as_copies():
    rng = np.random.default_rng(1)
    for _ in range(20):
        a, b = rng.integers(0, 4, 50), rng.integers(0, 5, 50)
        assert h8.weighted_nmi(a, b) == pytest.approx(normalized_mutual_info_score(a, b), abs=1e-12)
        w = rng.integers(1, 4, 50)
        copies = np.repeat(np.arange(50), w)
        assert h8.weighted_nmi(a, b, w) == pytest.approx(
            normalized_mutual_info_score(a[copies], b[copies]), abs=1e-12)
    assert h8.weighted_nmi([0, 0, 0], [1, 1, 1]) == 1.0
    assert h8.weighted_nmi([0, 1, 0, 1], [0, 0, 0, 0]) == 0.0
    with pytest.raises(ValueError):
        h8.weighted_nmi([0, 1], [0, 1], [1, -1])


def test_each_unit_weighs_one():
    units = [np.array([0, 3]), np.array([1]), np.array([2, 4, 5])]
    w = h8.unit_weights(units, 6)
    assert w.tolist() == [0.5, 1.0, 1 / 3, 0.5, 1 / 3, 1 / 3]
    assert sum(w[u].sum() for u in units) == pytest.approx(3.0)
    with pytest.raises(ValueError, match="cover"):
        h8.unit_weights([np.array([0])], 2)


def test_with_single_image_units_the_bootstrap_is_compare_representations_draw_for_draw():
    # compare_representations keeps only the basic bounds of its 15 gains; with alpha = j / 8 the
    # (B + 1) p quantiles fall on order statistics 0-6 and 8-14: 14 of the 15 gains are compared.
    X, y, _ = _blobs(n_units=40, per_unit=(1, 1), sep=1.5, seed=2)
    reps = {"a": X[:, :3], "b": X}
    singles = [np.array([i]) for i in range(len(y))]
    with threadpool_limits(1):
        boot = h8.unit_bootstrap(reps, y, singles, ["a", "b"], B_=15, random_state=7, weighted=False)
        gains = boot["nmi"][:, 1] - boot["nmi"][:, 0]
        for j in range(1, 8):
            table = compare_representations(y, reps, k=h8.K, baseline="a", n_seeds=1,
                                            n_bootstrap=15, alpha=j / 8, random_state=7,
                                            compare=["b"])
            delta = float(table.loc[1, "delta_nmi"])
            low, high = h8.interval(delta, gains, "basic", alpha=j / 8)
            assert low == pytest.approx(float(table.loc[1, "delta_ci_low"]), abs=1e-12)
            assert high == pytest.approx(float(table.loc[1, "delta_ci_high"]), abs=1e-12)
    assert len(np.unique(gains)) > 2


def test_identical_representations_give_no_gain_and_a_zero_interval():
    X, y, units = _blobs(seed=3)
    w = h8.unit_weights(units, len(y))
    reps = {"a": X, "b": X.copy()}
    with threadpool_limits(1):
        scores = {arm: h8.seed_scores(Z, y, w, [1, 2, 3]) for arm, Z in reps.items()}
        boot = h8.unit_bootstrap(reps, y, units, ["a", "b"], B_=20, random_state=5)
    result = h8.compare(scores, boot, "a", "b")
    assert result["estimate"] == 0.0
    assert result["intervals"] == {m: [0.0, 0.0] for m in h8.INTERVALS}


def test_separated_blobs_are_found_and_a_resample_holds_whole_units():
    X, y, units = _blobs(seed=4, sep=10.0, k=h8.K)
    w = h8.unit_weights(units, len(y))
    with threadpool_limits(1):
        scores = h8.seed_scores(X, y, w, [0, 1])
    assert scores["nmi_weighted"] == [1.0, 1.0] and scores["nmi_images"] == [1.0, 1.0]
    sizes = np.array([len(u) for u in units])
    for picked, seed in h8.resample_units(len(units), 5, random_state=11):
        assert picked.shape == (len(units),) and 0 <= seed < 2**31 - 1
    boot = h8.unit_bootstrap({"a": X}, y, units, ["a"], B_=5, random_state=11)
    expected = [int(sizes[p].sum()) for p, _ in h8.resample_units(len(units), 5, random_state=11)]
    assert boot["rows"].tolist() == expected


def test_a_unit_drawn_twice_weighs_two():
    # Two copies of a unit with weight 1/s each are two units' worth: the weighted NMI of a
    # resample equals that of its rows with weights counts / size.
    X, y, units = _blobs(n_units=12, per_unit=(2, 4), seed=6, sep=0.8)
    picked = np.array([0, 0, 1, 2, 3, 3, 3, 4, 5, 6, 7, 8])
    rows = np.concatenate([units[k] for k in picked])
    w = np.concatenate([np.full(len(units[k]), 1 / len(units[k])) for k in picked])
    labels = np.arange(len(rows)) % 3
    counts = np.bincount(picked, minlength=len(units))
    unique_rows = np.concatenate([units[k] for k in range(len(units)) if counts[k]])
    unique_w = np.concatenate([np.full(len(units[k]), counts[k] / len(units[k]))
                               for k in range(len(units)) if counts[k]])
    position = {r: i for i, r in enumerate(rows)}
    unique_labels = labels[[position[r] for r in unique_rows]]
    assert h8.weighted_nmi(y[rows], labels, w) == pytest.approx(
        h8.weighted_nmi(y[unique_rows], unique_labels, unique_w), abs=1e-12)


def test_the_intervals():
    from scipy.stats import norm

    gains = np.linspace(-0.01, 0.03, 199)
    q = np.quantile(gains, [0.025, 0.975], method="weibull")
    assert h8.interval(0.01, gains, "percentile") == pytest.approx(list(q))
    assert h8.interval(0.01, gains, "basic") == pytest.approx([0.02 - q[1], 0.02 - q[0]])
    # bias-corrected: an estimate at the gains' median makes z0 = 0, the percentile interval
    middle = np.arange(-99, 100) / 1000.0
    assert h8.interval(0.0, middle, "bc") == pytest.approx(
        h8.interval(0.0, middle, "percentile"), abs=1e-12)
    # an estimate below most gains: z0 < 0 moves both levels down (Efron's BC, a = 0)
    share = np.mean(gains < 0.0)
    z0, z = norm.ppf(share), norm.ppf(0.975)
    levels = [norm.cdf(2 * z0 - z), norm.cdf(2 * z0 + z)]
    assert h8.bc_levels(0.0, gains) == pytest.approx(levels, abs=1e-12)
    assert h8.interval(0.0, gains, "bc") == pytest.approx(
        list(np.quantile(gains, levels, method="weibull")), abs=1e-15)
    # ties count half; a share of 0 or 1 is kept 1 / (2B) from the ends
    assert h8.bc_levels(0.0, np.zeros(10)) == pytest.approx([0.025, 0.975])
    assert h8.bc_levels(-1.0, gains)[1] == pytest.approx(norm.cdf(2 * norm.ppf(0.5 / 199) + z))
    with pytest.raises(ValueError):
        h8.interval(0.0, gains, "bca")
    assert h8.INTERVALS == ("percentile", "basic", "bc")


@pytest.mark.parametrize("delta, low, high, expected", [
    (0.04, 0.001, 0.08, h8.HOLDS),
    (0.03, 0.0001, 0.06, h8.HOLDS),
    (0.02999, 0.001, 0.05, h8.BELOW),
    (0.01, 0.002, 0.02, h8.BELOW),
    (-0.02, -0.04, -0.001, h8.LOWERS),
    (0.005, -0.01, 0.025, h8.EXCLUDED),
    (0.02, -0.01, 0.05, h8.INCONCLUSIVE),
    (0.04, 0.0, 0.08, h8.INCONCLUSIVE),
    (float("nan"), 0.0, 0.1, h8.VOID),
    (0.04, 0.01, math.inf, h8.VOID),
    (-0.01, -0.02, 0.0, h8.EXCLUDED),          # an upper bound of 0 does not lower
    (0.01, -0.01, 0.03, h8.INCONCLUSIVE),      # an upper bound of 0.03 does not exclude 0.03
])
def test_the_readings_on_unrounded_numbers(delta, low, high, expected):
    assert h8.reading(delta, low, high) == expected


def test_k_means_and_the_scores_use_the_weights_where_they_should():
    X, y, units = _blobs(seed=9, sep=2.0, k=h8.K)
    w = h8.unit_weights(units, len(y))
    assert w.min() < 1.0
    with threadpool_limits(1):
        once, twice = h8.kmeans_fit(X, 3), h8.kmeans_fit(X, 3, np.full(len(y), 2.0))
        assert np.array_equal(once.labels_, twice.labels_)
        assert twice.inertia_ == pytest.approx(2.0 * once.inertia_, rel=1e-9)
        scores = h8.seed_scores(X, y, w, [5])
        labels = h8.kmeans_fit(X, 5, w).labels_
    assert scores["nmi_images"][0] == pytest.approx(normalized_mutual_info_score(y, labels), abs=1e-12)
    assert scores["nmi_weighted"][0] == pytest.approx(h8.weighted_nmi(y, labels, w), abs=1e-15)


def test_a_resample_is_its_units_images_weighted_and_scored_as_written():
    X, y, units = _blobs(n_units=50, per_unit=(1, 4), seed=10, sep=1.0, k=h8.K)
    with threadpool_limits(1):
        boot = h8.unit_bootstrap({"a": X}, y, units, ["a"], B_=1, random_state=13)
        picked, seed = next(h8.resample_units(len(units), 1, random_state=13))
        rows = np.concatenate([units[k] for k in picked])
        w = np.concatenate([np.full(len(units[k]), 1.0 / len(units[k])) for k in picked])
        labels = h8.kmeans_fit(X[rows], seed, w).labels_
    assert boot["nmi"][0, 0] == h8.weighted_nmi(y[rows], labels, w)
    assert boot["rows"][0] == len(rows)


def test_the_gain_is_the_compared_arm_minus_the_baseline():
    scores = {"a": {"nmi_weighted": [0.5, 0.5]}, "b": {"nmi_weighted": [0.7, 0.7]}}
    boot = {"arms": ["a", "b"], "nmi": np.array([[0.5, 0.6], [0.5, 0.8], [0.4, 0.7]])}
    result = h8.compare(scores, boot, "a", "b")
    assert result["estimate"] == pytest.approx(0.2)
    assert result["gains"] == pytest.approx([0.1, 0.3, 0.3])


def test_the_representations_are_built_by_one_function_at_95_percent():
    rng = np.random.default_rng(8)
    emb = rng.standard_normal((120, 30)) @ rng.standard_normal((30, 64))
    morph = rng.standard_normal((120, 6))
    effnet = rng.standard_normal((120, 70))
    reps = h8.build_representations(emb, morph, effnet)
    assert set(reps) == {"dinov2_95", "fusion_95", "dinov2_pca50_h2", "effnet_95",
                         "effnet_pca50_h2", "effnet_fusion_95"}
    for name in ("dinov2_95", "fusion_95", "effnet_95", "effnet_fusion_95"):
        assert reps[name]["explained_variance"] >= 0.95 and reps[name]["solver"] == "full"
        assert reps[name]["X"].dtype == np.float32 and reps[name]["X"].flags["C_CONTIGUOUS"]
    assert reps["fusion_95"]["n_components"] >= reps["dinov2_95"]["n_components"]
    assert reps["dinov2_pca50_h2"]["n_components"] == 50 and reps["dinov2_pca50_h2"]["X"].shape == (120, 50)
