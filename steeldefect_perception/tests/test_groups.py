"""The analysis of docs/protocols/h5g-perception-by-group.md (H5-G), on synthetic predictions
and embeddings: the bootstraps by group against H5's and against a reference written here, the
scores against ``protocol.evaluate``, one image per group, the verdict, and the audit's parts."""
import json
import warnings

import numpy as np
import pytest
from sklearn.metrics import f1_score

from steeldefect_perception import groups, protocol

K = 6


def _predictions(seed=0, D=5, N=60, right_a=0.85, right_b=0.7, n_classes=K):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, n_classes, N)

    def noisy(p):
        wrong = (y[None, :] + rng.integers(1, n_classes, (D, N))) % n_classes
        return np.where(rng.random((D, N)) < p, y[None, :], wrong)

    return noisy(right_a), noisy(right_b), y


def _probabilities(seed, D, N, y, n_classes=K):
    rng = np.random.default_rng(seed)
    probs = rng.dirichlet(np.full(n_classes, 0.3), size=(D, N))
    boost = np.zeros((D, N, n_classes))
    boost[:, np.arange(N), y] = rng.random((D, N))
    probs = probs + boost
    return probs / probs.sum(axis=2, keepdims=True)


def _reference(pred_a, pred_b, y, group_names, n_classes, B, seed):
    """The registered bootstrap, written apart from groups.py: groups numbered by their
    first image, the sets drawn then the groups from one generator, every image of a group,
    scikit-learn's macro-F1, the (B + 1)p-th replicates."""
    order = []
    for name in group_names:
        if name not in order:
            order.append(name)
    members = [np.array([i for i, g in enumerate(group_names) if g == name]) for name in order]
    D = len(pred_a)
    rng = np.random.default_rng(seed)
    labels = list(range(n_classes))

    def f1(p, t):
        return f1_score(t, p, average="macro", labels=labels, zero_division=0)

    reps, sizes = [], []
    for _ in range(B):
        rows = rng.integers(0, D, D)
        picked = rng.integers(0, len(members), len(members))
        cols = np.concatenate([members[k] for k in picked])
        reps.append(np.mean([f1(pred_a[r][cols], y[cols]) - f1(pred_b[r][cols], y[cols])
                             for r in rows]))
        sizes.append(len(cols))
    low, high = np.quantile(reps, [0.025, 0.975], method="weibull")
    return float(low), float(high), min(sizes), max(sizes)


def test_groups_are_numbered_by_their_first_image_whatever_their_names():
    members = groups.group_members(["z", "a", "z", "m", "a", "b"])
    assert [m.tolist() for m in members] == [[0, 2], [1, 4], [3], [5]]
    with pytest.raises(ValueError, match="1-D"):
        groups.group_members(np.zeros((2, 3)))


@pytest.mark.parametrize("names", ["index", "permuted", "strings"])
def test_groups_of_one_image_give_h5_s_bootstrap_whatever_their_names(names):
    pred_a, pred_b, y = _predictions(seed=1, D=7, N=150)
    N = len(y)
    rng = np.random.default_rng(3)
    group_names = {"index": np.arange(N), "permuted": rng.permutation(N),
                   "strings": np.array([f"neu-{k:04d}" for k in rng.permutation(N)])}[names]
    image = protocol.two_way_bootstrap(pred_a, pred_b, y, K, B=300, seed=7)
    group = groups.two_way_bootstrap_by_group(pred_a, pred_b, y, K, group_names, B=300, seed=7)
    assert all(group[key] == image[key] for key in image)
    assert group["groups"] == N and group["unit"] == "group"
    assert group["replicate_images_min"] == group["replicate_images_max"] == N
    probs = _probabilities(2, 7, N, y)
    image_ece = protocol.two_way_bootstrap_ece(probs, y, B=100, seed=7)
    group_ece = groups.two_way_bootstrap_ece_by_group(probs, y, group_names, B=100, seed=7)
    assert all(group_ece[key] == image_ece[key] for key in image_ece)


def test_copies_of_an_image_count_once():
    pred_a, pred_b, y = _predictions(seed=4, D=5, N=40)
    copies = np.repeat(np.arange(40), 3)
    image = protocol.two_way_bootstrap(pred_a, pred_b, y, K, B=300, seed=5)
    group = groups.two_way_bootstrap_by_group(pred_a[:, copies], pred_b[:, copies], y[copies],
                                              K, copies, B=300, seed=5)
    assert (group["estimate"], group["ci_low"], group["ci_high"]) == \
        (image["estimate"], image["ci_low"], image["ci_high"])
    as_images = protocol.two_way_bootstrap(pred_a[:, copies], pred_b[:, copies], y[copies], K,
                                           B=300, seed=5)
    assert (as_images["ci_high"] - as_images["ci_low"]) < 0.8 * (image["ci_high"]
                                                                 - image["ci_low"])
    probs = _probabilities(6, 5, 40, y)
    image_ece = protocol.two_way_bootstrap_ece(probs, y, B=100, seed=5)
    group_ece = groups.two_way_bootstrap_ece_by_group(probs[:, copies], y[copies], copies,
                                                      B=100, seed=5)
    for key in ("estimate", "ci_low", "ci_high"):
        assert group_ece[key] == pytest.approx(image_ece[key], abs=1e-12)


def test_a_replicate_draws_the_sets_then_the_groups_and_takes_every_image_of_a_group():
    sizes = [1, 9, 1, 2, 5, 3, 1, 1, 2, 3, 1, 5]
    names = np.repeat([f"g{k:02d}" for k in (7, 3, 11, 0, 9, 5, 1, 8, 2, 10, 4, 6)], sizes)
    rng = np.random.default_rng(8)
    scatter = rng.permutation(len(names))             # a group's images are not contiguous
    names = names[scatter]
    pred_a, pred_b, y = _predictions(seed=9, D=6, N=len(names))
    got = groups.two_way_bootstrap_by_group(pred_a, pred_b, y, K, names, B=200, seed=11)
    low, high, smallest, largest = _reference(pred_a, pred_b, y, names.tolist(), K, 200, 11)
    assert got["ci_low"] == pytest.approx(low, abs=1e-12)
    assert got["ci_high"] == pytest.approx(high, abs=1e-12)
    assert (got["replicate_images_min"], got["replicate_images_max"]) == (smallest, largest)
    assert got["groups"] == len(sizes) and smallest < len(names) < largest


def test_the_ece_interval_by_group_is_the_basic_one_of_the_same_draws():
    names = np.repeat(np.arange(15), [1, 4, 2, 1, 6, 1, 3, 2, 1, 1, 5, 2, 1, 3, 2])
    N, D = len(names), 4
    rng = np.random.default_rng(12)
    y = rng.integers(0, K, N)
    probs = _probabilities(13, D, N, y)
    got = groups.two_way_bootstrap_ece_by_group(probs, y, names, B=150, seed=14)
    members = [np.flatnonzero(names == g) for g in range(15)]
    draw = np.random.default_rng(14)
    reps = []
    for _ in range(150):
        rows, picked = draw.integers(0, D, D), draw.integers(0, 15, 15)
        cols = np.concatenate([members[k] for k in picked])
        reps.append(np.mean([protocol.expected_calibration_error(probs[r][cols], y[cols])
                             for r in rows]))
    q_low, q_high = np.quantile(reps, [0.025, 0.975], method="weibull")
    estimate = np.mean([protocol.expected_calibration_error(probs[d], y) for d in range(D)])
    assert got["estimate"] == pytest.approx(estimate, abs=1e-15)
    assert got["ci_low"] == pytest.approx(2 * estimate - q_high, abs=1e-12)
    assert got["ci_high"] == pytest.approx(2 * estimate - q_low, abs=1e-12)


def test_one_set_and_one_group_leave_nothing_to_resample():
    pred_a, pred_b, y = _predictions(seed=15, D=1, N=30)
    got = groups.two_way_bootstrap_by_group(pred_a, pred_b, y, K, np.zeros(30, int), B=50)
    assert got["ci_low"] == got["ci_high"] == got["estimate"]


def test_errors_shared_inside_groups_widen_the_interval():
    rng = np.random.default_rng(16)
    n_groups, size, n_classes = 30, 8, 3
    names = np.repeat(np.arange(n_groups), size)
    y = np.repeat(rng.integers(0, n_classes, n_groups), size)
    whole = np.repeat(rng.random(n_groups) < 0.7, size)          # A: right or wrong by group
    pred_a = np.where(whole, y, (y + 1) % n_classes)[None, :]
    pred_b = np.where(rng.random(len(y)) < 0.7, y, (y + 1) % n_classes)[None, :]
    image = protocol.two_way_bootstrap(pred_a, pred_b, y, n_classes, B=400, seed=1)
    group = groups.two_way_bootstrap_by_group(pred_a, pred_b, y, n_classes, names, B=400,
                                              seed=1)
    assert group["estimate"] == image["estimate"] and group["per_set"] == image["per_set"]
    assert (group["ci_high"] - group["ci_low"]) > 1.5 * (image["ci_high"] - image["ci_low"])


def test_renaming_the_groups_changes_nothing():
    names = np.repeat(np.arange(12), [3, 1, 2, 5, 1, 1, 4, 2, 1, 3, 2, 1])
    pred_a, pred_b, y = _predictions(seed=17, D=4, N=len(names))
    first = groups.two_way_bootstrap_by_group(pred_a, pred_b, y, K, names, B=200, seed=2)
    renamed = np.array([f"n{99 - g:02d}" for g in names])          # reverses the sorted order
    second = groups.two_way_bootstrap_by_group(pred_a, pred_b, y, K, renamed, B=200, seed=2)
    assert first == second


def test_a_class_absent_from_a_replicate_counts_zero_for_both():
    names = np.repeat(np.arange(20), 4)
    y = np.repeat(np.r_[np.zeros(19, int), 5], 4)                  # class 5: one group only
    rng = np.random.default_rng(18)
    pred_a = np.where(rng.random((3, 80)) < 0.9, y, 0)
    pred_b = np.where(rng.random((3, 80)) < 0.6, y, 5)
    with warnings.catch_warnings(), np.errstate(all="raise"):
        warnings.simplefilter("error")
        got = groups.two_way_bootstrap_by_group(pred_a, pred_b, y, K, names, B=200, seed=3)
    low, high, _, _ = _reference(pred_a, pred_b, y, names.tolist(), K, 200, 3)
    assert got["ci_low"] == pytest.approx(low, abs=1e-12)
    assert got["ci_high"] == pytest.approx(high, abs=1e-12)


def test_group_names_must_be_one_per_test_image():
    pred_a, pred_b, y = _predictions(seed=19, D=2, N=20)
    with pytest.raises(ValueError, match="group names"):
        groups.two_way_bootstrap_by_group(pred_a, pred_b, y, K, np.arange(21))
    with pytest.raises(ValueError, match="group names"):
        groups.two_way_bootstrap_by_group(pred_a, pred_b, y, K, np.zeros((20, 1)))
    with pytest.raises(ValueError, match="group names"):
        groups.two_way_bootstrap_ece_by_group(np.zeros((2, 20, K)), y, np.arange(19))


def _embeddings(seed=0, per_class=60, n_classes=3, dims=(12, 20), noise=(0.8, 2.5)):
    rng = np.random.default_rng(seed)
    y = np.repeat(np.arange(n_classes), per_class)
    out = {}
    for name, dim, sd in zip(("good", "poor"), dims, noise):
        centres = rng.normal(size=(n_classes, dim))
        out[name] = centres[y] + rng.normal(scale=sd, size=(len(y), dim))
    return out, y


def test_the_scores_are_what_evaluate_computes_kept_whole():
    X, y = _embeddings()
    rng = np.random.default_rng(1)
    order = rng.permutation(len(y))
    pool, test = np.sort(order[:120]), np.sort(order[120:])
    draws = protocol.labeled_draws(pool, n=30, n_draws=3)
    reference = protocol.evaluate(X, y, {"test": test}, draws, n_classes=3,
                                  primary=("good", "poor"))
    scores = groups.fit_and_score(X, y, draws, test, 3)
    for name in X:
        assert np.array_equal(scores[name]["predictions"], reference["predictions"][name])
        for key in ("macro_f1", "temperature", "ece", "ece_scaled", "brier", "brier_scaled"):
            assert scores[name][key] == reference["per_embedding"][name][key]
        assert scores[name]["scaled_probs"].shape == (3, len(test), 3)
        assert np.allclose(scores[name]["scaled_probs"].sum(axis=2), 1.0)
        assert np.array_equal(scores[name]["scaled_probs"].argmax(axis=2),
                              scores[name]["predictions"])


def test_one_image_per_group_is_the_smallest_image_id():
    names = np.array(["g1", "g2", "g1", "g3", "g2", "g1"])
    ids = np.array(["neu-0009", "neu-0002", "neu-0001", "neu-0005", "neu-0007", "neu-0004"])
    assert groups.representatives(ids, names).tolist() == [1, 2, 3]
    with pytest.raises(ValueError, match="one image_id"):
        groups.representatives(ids[:-1], names)


def _grouped_case():
    """24 groups of 15 images, 3 classes, 4 identical sets: B is wrong on three whole groups
    and A on one, so the images overstate what 24 regions can show."""
    n_groups, size, n_classes = 24, 15, 3
    names = np.repeat([f"g{k:02d}" for k in range(n_groups)], size)
    ids = np.array([f"neu-{k:04d}" for k in range(n_groups * size)])
    y = np.repeat(np.arange(n_groups) % n_classes, size)
    wrong_a = np.isin(names, ["g05"])
    wrong_b = np.isin(names, ["g02", "g10", "g21"])               # one group of each class
    pred_a = np.tile(np.where(wrong_a, (y + 1) % n_classes, y), (4, 1))
    pred_b = np.tile(np.where(wrong_b, (y + 1) % n_classes, y), (4, 1))
    probs = np.full((4, len(y), n_classes), 0.1)
    probs[:, np.arange(len(y)), pred_a[0]] = 0.8
    scores = {"a": {"predictions": pred_a, "scaled_probs": probs, "temperature": [1.0] * 4,
                    "macro_f1": protocol.macro_f1_rows(pred_a, y, n_classes).tolist(),
                    "ece": [0.1] * 4, "ece_scaled": [0.04] * 4, "brier": [0.2] * 4,
                    "brier_scaled": [0.1] * 4},
              "b": {"predictions": pred_b, "scaled_probs": probs, "temperature": [0.05] * 4,
                    "macro_f1": protocol.macro_f1_rows(pred_b, y, n_classes).tolist(),
                    "ece": [0.1] * 4, "ece_scaled": [0.06] * 4, "brier": [0.2] * 4,
                    "brier_scaled": [0.1] * 4}}
    return scores, y, names, ids, n_classes


def test_the_verdict_is_the_group_interval_s():
    scores, y, names, ids, n_classes = _grouped_case()
    result = groups.analyse(scores, y, names, ids, n_classes, ("a", "b"))
    primary, by_image = result["primary"], result["interval_by_image"]
    assert by_image["ci_low"] > 0 > primary["ci_low"]             # the images would conclude
    assert primary["passed"] is False and primary["reading"] == groups.NOT_SHOWN
    assert primary["unit"] == "group" and primary["groups"] == 24
    direct = groups.two_way_bootstrap_by_group(scores["a"]["predictions"],
                                               scores["b"]["predictions"], y, n_classes, names)
    assert (primary["ci_low"], primary["ci_high"]) == (direct["ci_low"], direct["ci_high"])
    assert primary["estimate"] == by_image["estimate"]
    assert primary["sets_where_b_is_better"] == 0 and primary["largest_deficit"] == 0.0
    ece = groups.two_way_bootstrap_ece_by_group(scores["a"]["scaled_probs"], y, names)
    assert result["per_embedding"]["a"]["ece_scaled_interval"] == ece
    assert result["per_embedding"]["a"]["ece_target_met"] is True
    assert result["per_embedding"]["b"]["ece_target_met"] is False
    assert result["per_embedding"]["b"]["temperatures_at_lower_bound"] == 4
    assert result["per_embedding"]["a"]["temperatures_below_1"] == 0
    json.dumps(result, allow_nan=False)


def test_mcnemar_and_the_second_estimate_read_one_image_per_group():
    scores, y, names, ids, n_classes = _grouped_case()
    result = groups.analyse(scores, y, names, ids, n_classes, ("a", "b"))
    rep = groups.representatives(ids, names)
    assert result["one_image_per_group"]["images"] == result["mcnemar"]["images"] == 24
    for test in result["mcnemar"]["per_set"]:
        assert (test["only_a"], test["only_b"]) == (3, 1)          # groups, not 45 and 15
    one = protocol.two_way_bootstrap(scores["a"]["predictions"][:, rep],
                                     scores["b"]["predictions"][:, rep], y[rep], n_classes)
    assert result["one_image_per_group"]["estimate"] == one["estimate"]
    assert result["one_image_per_group"]["ci_low"] == one["ci_low"]
    assert result["one_image_per_group"]["unit"] == "image"
    assert result["mcnemar"]["sets_favouring_a"] == result["mcnemar"]["sets_favouring_b"] == 0


def test_the_three_readings_are_fixed():
    assert groups.reading(0.001, 0.05) == groups.HOLDS
    assert groups.reading(0.0, 0.05) == groups.NOT_SHOWN
    assert groups.reading(-0.01, 0.0) == groups.NOT_SHOWN
    assert groups.reading(-0.05, -0.001) == groups.REVERSED


def test_partners_of_a_set_s_images_are_left_out_of_that_set_only():
    y_test = np.array([0, 1, 2, 0, 1, 2])
    test = np.array([10, 11, 12, 13, 14, 15])
    pred_a = np.tile(y_test, (2, 1))
    pred_b = np.array([[0, 1, 2, 0, 1, 0], [1, 1, 2, 0, 1, 2]])   # wrong on 15, then on 10
    draws = [np.array([0, 1]), np.array([2, 3])]
    pairs = [(15, 0), (10, 3), (12, 7)]                           # (test image, pool image)
    got = groups.without_partners(pred_a, pred_b, y_test, test, draws, pairs, 3)
    assert got["left_out_per_set"] == [1, 1]
    assert got["per_set"] == [0.0, 0.0]                           # each error was left out
    kept = groups.without_partners(pred_a, pred_b, y_test, test, draws, [(12, 7)], 3)
    assert kept["left_out_per_set"] == [0, 0] and min(kept["per_set"]) > 0
    with pytest.raises(ValueError, match="not a test image"):
        groups.without_partners(pred_a, pred_b, y_test, test, draws, [(3, 0)], 3)


def test_a_leak_is_a_pair_in_either_direction_and_a_group_is_another_part():
    # positions 0..3 are labeled or not; 4..7 are the test images
    group_names = np.array(["x", "p", "q", "r", "x", "p", "q", "s"])
    test = np.array([4, 5, 6, 7])
    draws = [np.array([0, 1]), np.array([2, 3])]
    pairs = [(4, 0), (1, 5), (6, 9)]            # written both ways; 9 is in no labeled set
    parts = groups.audit_parts(test, draws, pairs, group_names)
    assert parts.tolist() == [["a", "a", "c", "c"],      # 4-0 and 1-5 are pairs of set 0
                              ["c", "c", "b", "c"]]      # 6 shares group q with labeled 2
    assert groups.audit_parts(test, [np.array([0])], [], group_names).tolist() == \
        [["b", "c", "c", "c"]]


def test_pooled_accuracy_sums_over_the_sets():
    y_test = np.array([0, 0, 1, 1, 1, 0, 1, 0, 1, 0])
    parts = np.array([["a"] + ["c"] * 9, ["a"] * 9 + ["c"]])
    right = np.ones((2, 10), dtype=bool)
    right[0, 0] = False                                   # the one leaked image of set 0
    pred = np.where(right, y_test, 1 - y_test)
    got = groups.audit({"a": pred, "b": pred}, y_test, parts, 2, ["zero", "one"], ("a", "b"))
    leaked = got["accuracy"]["a"]["a"]
    assert (leaked["right"], leaked["images"]) == (9, 10)
    assert leaked["accuracy"] == 0.9                      # not the mean of 0 and 1
    assert got["counts"]["a"]["per_set"] == [1, 9] and got["counts"]["a"]["cases"] == 10
    assert got["counts"]["a"]["per_class"] == {"zero": 5, "one": 5}
    assert got["accuracy"]["a"]["b"] == {"right": 0, "images": 0, "accuracy": None,
                                         "per_class": {"zero": {"right": 0, "images": 0,
                                                                "accuracy": None},
                                                       "one": {"right": 0, "images": 0,
                                                               "accuracy": None}}}
    assert got["difference_on_c"]["estimate"] == 0.0 and got["exploratory"] is True
    json.dumps(got, allow_nan=False)
