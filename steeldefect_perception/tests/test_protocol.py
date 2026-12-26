"""The pre-registered analysis of docs/protocols/h5-perception.md, on synthetic embeddings: the
split, the labeled sets, the metrics against scikit-learn and SciPy, and the intervals on cases
whose answer is known."""
import numpy as np
import pytest
from scipy.stats import binomtest
from sklearn.metrics import f1_score

from steeldefect_perception import protocol

N_CLASSES = 6


def _labels():
    return np.repeat(np.arange(N_CLASSES), 300)


def test_the_split_cuts_each_class_into_180_60_60_once_and_for_all():
    y = _labels()
    split = protocol.neu_split(y)
    assert {k: len(v) for k, v in split.items()} == {"pool": 1080, "validation": 360, "test": 360}
    for name, idx in split.items():
        counts = np.bincount(y[idx], minlength=N_CLASSES)
        assert counts.tolist() == [protocol.PER_CLASS[name]] * N_CLASSES
    every = np.concatenate(list(split.values()))
    assert sorted(every.tolist()) == list(range(1800))
    again = protocol.neu_split(y)
    assert all(np.array_equal(split[k], again[k]) for k in split)
    other = protocol.neu_split(y, seed=1)
    assert not np.array_equal(split["test"], other["test"])
    with pytest.raises(ValueError, match="class"):
        protocol.neu_split(np.repeat(np.arange(2), 299))


def test_the_labeled_sets_are_20_fixed_samples_of_50_pool_images():
    pool = protocol.neu_split(_labels())["pool"]
    draws = protocol.labeled_draws(pool)
    assert len(draws) == 20 and all(len(d) == 50 and len(set(d)) == 50 for d in draws)
    assert all(set(d) <= set(pool) for d in draws)
    assert all(np.array_equal(a, b) for a, b in zip(draws, protocol.labeled_draws(pool)))
    assert len({tuple(d) for d in draws}) == 20


def test_macro_f1_is_scikit_learns_with_every_class_counted():
    rng = np.random.default_rng(0)
    y = rng.integers(0, N_CLASSES, 200)
    pred = rng.integers(0, N_CLASSES - 1, (7, 200))          # class 5 never predicted
    ours = protocol.macro_f1_rows(pred, y, N_CLASSES)
    theirs = [f1_score(y, p, average="macro", labels=list(range(N_CLASSES)), zero_division=0)
              for p in pred]
    np.testing.assert_allclose(ours, theirs, rtol=0, atol=1e-12)


def test_the_head_gives_a_logit_for_every_class_and_none_for_unseen_ones():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(40, 5))
    y = np.repeat([0, 2, 3, 4], 10)                          # classes 1 and 5 unseen
    head = protocol.fit_head(X + y[:, None], y)
    logits = protocol.class_logits(head, X[:3] + 2, N_CLASSES)
    assert logits.shape == (3, N_CLASSES)
    assert np.isneginf(logits[:, [1, 5]]).all() and np.isfinite(logits[:, [0, 2, 3, 4]]).all()
    probs = protocol.softmax(logits)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0)
    assert (probs[:, [1, 5]] == 0).all()
    two = protocol.fit_head(X[:20] + y[:20, None], y[:20])   # two classes: a 1-d decision
    p2 = protocol.softmax(protocol.class_logits(two, X[:5], N_CLASSES))
    np.testing.assert_allclose(p2[:, [0, 2]], two.predict_proba(X[:5]), atol=1e-12)


def test_the_two_way_interval_is_zero_for_equal_predictions_and_moves_with_a_better_one():
    rng = np.random.default_rng(2)
    y = rng.integers(0, N_CLASSES, 120)
    base = np.where(rng.random((8, 120)) < 0.7, y, (y + 1) % N_CLASSES)
    same = protocol.two_way_bootstrap(base, base, y, N_CLASSES, B=200)
    assert same["estimate"] == same["ci_low"] == same["ci_high"] == 0.0
    better = np.where(rng.random((8, 120)) < 0.5, y, base)    # fixes about half of base's errors
    out = protocol.two_way_bootstrap(better, base, y, N_CLASSES, B=400)
    assert out["estimate"] > 0 and out["ci_low"] > 0 and out["ci_low"] < out["estimate"] < out["ci_high"]
    worse = protocol.two_way_bootstrap(base, better, y, N_CLASSES, B=400)
    assert worse["estimate"] == pytest.approx(-out["estimate"]) and worse["ci_high"] < 0


def test_the_two_way_bootstrap_resamples_sets_and_images_with_the_weibull_quantiles():
    rng = np.random.default_rng(3)
    y = rng.integers(0, N_CLASSES, 60)
    a = np.where(rng.random((5, 60)) < 0.8, y, 0)
    b = np.where(rng.random((5, 60)) < 0.6, y, 0)
    out = protocol.two_way_bootstrap(a, b, y, N_CLASSES, B=50, seed=7)
    draw = np.random.default_rng(7)
    reps = []
    for _ in range(50):
        rows, cols = draw.integers(0, 5, 5), draw.integers(0, 60, 60)
        reps.append(np.mean(protocol.macro_f1_rows(a[rows][:, cols], y[cols], N_CLASSES)
                            - protocol.macro_f1_rows(b[rows][:, cols], y[cols], N_CLASSES)))
    low, high = np.quantile(reps, [0.025, 0.975], method="weibull")
    assert (out["ci_low"], out["ci_high"]) == (pytest.approx(low), pytest.approx(high))


@pytest.mark.parametrize("only_a, only_b", [(10, 2), (0, 0), (3, 3), (0, 9)])
def test_mcnemar_is_the_exact_binomial_test_on_the_discordant_images(only_a, only_b):
    both = 20
    correct_a = np.array([True] * only_a + [False] * only_b + [True] * both)
    correct_b = np.array([False] * only_a + [True] * only_b + [True] * both)
    out = protocol.mcnemar_exact(correct_a, correct_b)
    expected = 1.0 if only_a + only_b == 0 else binomtest(only_a, only_a + only_b, 0.5).pvalue
    assert (out["only_a"], out["only_b"]) == (only_a, only_b)
    assert out["p_value"] == pytest.approx(expected)
    if (only_a, only_b) == (10, 2):
        assert out["p_value"] == pytest.approx(2 * (1 + 12 + 66) / 4096)


def test_ece_and_brier_on_cases_whose_values_are_known():
    probs = np.array([[0.9, 0.1], [0.9, 0.1], [0.6, 0.4], [0.6, 0.4]])
    y = np.array([0, 1, 0, 0])
    # Bin of 0.9: accuracy 0.5 against 0.9; bin of 0.6: accuracy 1.0 against 0.6.
    assert protocol.expected_calibration_error(probs, y, n_bins=10) == pytest.approx(0.5 * 0.4 + 0.5 * 0.4)
    assert protocol.brier_score(probs, y) == pytest.approx(
        np.mean([0.02, 1.62, 0.32, 0.32]))


def test_the_temperature_softens_an_overconfident_head():
    rng = np.random.default_rng(4)
    n, k = 600, 4
    y = rng.integers(0, k, n)
    true_logits = rng.normal(size=(n, k))
    true_logits[np.arange(n), y] += 1.5
    p = protocol.softmax(true_logits)
    y = np.array([rng.choice(k, p=row) for row in p])       # labels drawn from the model
    overconfident = 3.0 * true_logits
    t = protocol.fit_temperature(overconfident, y)
    assert t == pytest.approx(3.0, rel=0.25)
    before = protocol.expected_calibration_error(protocol.softmax(overconfident), y)
    after = protocol.expected_calibration_error(protocol.softmax(overconfident, t), y)
    assert after < before / 2


def test_the_cross_validated_temperature_stays_within_the_labeled_images():
    rng = np.random.default_rng(5)
    y = np.repeat(np.arange(N_CLASSES), 9)[:50]
    X = rng.normal(size=(50, 8)) + 2.0 * np.eye(N_CLASSES)[y] @ rng.normal(size=(N_CLASSES, 8))
    t = protocol.cross_validated_temperature(X, y, N_CLASSES, seed=0)
    assert 0.05 <= t <= 20.0
    assert protocol.cross_validated_temperature(X[:8], y[:8], N_CLASSES, seed=0) == 1.0


def test_evaluate_runs_the_whole_protocol_on_two_embeddings():
    rng = np.random.default_rng(6)
    y = _labels()
    centres = rng.normal(size=(N_CLASSES, 12))
    good = centres[y] + rng.normal(scale=1.0, size=(1800, 12))
    poor = centres[y] + rng.normal(scale=3.0, size=(1800, 12))
    split = protocol.neu_split(y)
    draws = protocol.labeled_draws(split["pool"], n_draws=4)
    out = protocol.evaluate({"good": good, "poor": poor}, y, split, draws, N_CLASSES,
                            primary=("good", "poor"))
    primary = out["primary"]
    assert primary["estimate"] > 0 and primary["passed"] == (primary["ci_low"] > 0)
    assert len(primary["per_set"]) == 4 and out["predictions"]["good"].shape == (4, 360)
    for name in ("good", "poor"):
        r = out["per_embedding"][name]
        assert len(r["macro_f1"]) == 4 and len(r["temperature"]) == 4
        interval = r["ece_scaled_interval"]
        assert interval["estimate"] == pytest.approx(r["ece_scaled_mean"])
        assert interval["ci_low"] < interval["ci_high"]
    assert out["mcnemar"]["sets_favouring_a"] + out["mcnemar"]["sets_favouring_b"] <= 4


def test_the_ece_interval_is_the_basic_bootstrap_interval():
    # The resampled ECEs sit above the estimate (binning adds noise): the basic interval,
    # 2 estimate - q, moves down to correct for it.
    rng = np.random.default_rng(8)
    y = rng.integers(0, 3, 90)
    probs = rng.dirichlet(np.ones(3), size=(4, 90))
    out = protocol.two_way_bootstrap_ece(probs, y, B=60, seed=9)
    draw = np.random.default_rng(9)
    reps = []
    for _ in range(60):
        rows, cols = draw.integers(0, 4, 4), draw.integers(0, 90, 90)
        reps.append(np.mean([protocol.expected_calibration_error(probs[r][cols], y[cols])
                             for r in rows]))
    q_low, q_high = np.quantile(reps, [0.025, 0.975], method="weibull")
    estimate = np.mean([protocol.expected_calibration_error(probs[d], y) for d in range(4)])
    assert out["estimate"] == pytest.approx(estimate)
    assert (out["ci_low"], out["ci_high"]) == (pytest.approx(2 * estimate - q_high),
                                               pytest.approx(2 * estimate - q_low))
    assert out["replicates_mean"] > out["estimate"]


def test_evaluate_scales_each_set_by_its_cross_validated_temperature():
    rng = np.random.default_rng(10)
    y = _labels()
    X = rng.normal(size=(N_CLASSES, 10))[y] + rng.normal(scale=1.5, size=(1800, 10))
    split = protocol.neu_split(y)
    draws = protocol.labeled_draws(split["pool"], n_draws=2)
    out = protocol.evaluate({"x": X, "z": X[::-1]}, y, split, draws, N_CLASSES, primary=("x", "z"))
    test = split["test"]
    for d, labeled in enumerate(draws):
        head = protocol.fit_head(X[labeled], y[labeled])
        logits = protocol.class_logits(head, X[test], N_CLASSES)
        t = protocol.cross_validated_temperature(X[labeled], y[labeled], N_CLASSES, seed=d)
        r = out["per_embedding"]["x"]
        assert r["temperature"][d] == pytest.approx(t) and t != pytest.approx(1.0)
        assert r["ece_scaled"][d] == pytest.approx(
            protocol.expected_calibration_error(protocol.softmax(logits, t), y[test]))
        assert r["ece"][d] == pytest.approx(
            protocol.expected_calibration_error(protocol.softmax(logits), y[test]))
