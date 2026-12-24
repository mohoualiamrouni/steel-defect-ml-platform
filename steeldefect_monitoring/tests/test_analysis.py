"""The protocol's analyses on synthetic populations, with few streams: their structure, their
seeds, the novelty folds' rule for mixed units, the H7 statistic and its readings."""
import numpy as np
import pytest

from steeldefect_monitoring import analysis, streams
from steeldefect_monitoring import protocol as P

NAMES = np.array(["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale",
                  "scratches"])


@pytest.fixture(scope="module")
def world():
    rng = np.random.default_rng(0)
    units = np.repeat(np.arange(800), rng.integers(1, 4, 800))
    classes = rng.integers(0, 6, 800)[units]
    centres = rng.normal(size=(6, 16)) * 2
    identity = centres[classes] + rng.normal(size=(len(units), 16))
    embeddings = {"identity": identity}
    for kind, amplitudes in P.CORRUPTIONS.items():
        for a in amplitudes:
            shift = (1.0 - a) if kind == "contrast" else a / 10
            embeddings[analysis.condition_key(kind, a)] = identity + shift
    return units, classes, embeddings, streams.Population(units, NAMES[classes])


def test_condition_keys():
    assert analysis.condition_key("noise", 2.0) == "noise:2"
    assert analysis.condition_key("contrast", 0.9) == "contrast:0.9"


def test_d1_reports_the_band(world):
    _, _, embeddings, population = world
    out = analysis.d1_level(embeddings, population, streams_count=6)
    assert out["streams"] == 6 and len(out["p_values"]) == 6
    assert out["band"] == list(P.D1_BAND)
    assert out["passed"] == (P.D1_BAND[0] <= out["rate"] <= P.D1_BAND[1])
    again = analysis.d1_level(embeddings, population, streams_count=6)
    assert again["p_values"] == out["p_values"]                  # seeded


def test_d2_cells_and_common_random_numbers(world):
    _, _, embeddings, population = world
    out = analysis.d2_power(embeddings, population, streams_count=2)
    assert set(out["corruption"]) == {analysis.condition_key(k, a)
                                      for k, amps in P.CORRUPTIONS.items() for a in amps}
    assert len(out["class_prior"]) == len(P.PRIOR_CLASSES) * len(P.PRIOR_LAMBDAS)
    assert {k: v["amplitude"] for k, v in out["partial"].items()} == {
        "contrast": 0.5, "blur": 3.0, "noise": 6.0}
    # a shift of the whole current cohort (as the fixture's corruptions are) is detected
    assert out["corruption"]["blur:3"]["rate"] == 1.0


def test_d3_and_d4_on_coil_windows(world):
    units, _, embeddings, _ = world
    rows = np.arange(len(units))
    coils = {alpha: units // 18 for alpha in P.LAYOUTS}
    d3 = analysis.d3_coil_nulls(embeddings, units, coils, rows, streams_count=2)
    assert set(d3) == {f"{a:g}" for a in P.LAYOUTS}
    assert set(d3["1"]["monitors"]) == {"images", "one_image_per_unit", "coils_permuted"}
    d4 = analysis.d4_coil_power(embeddings, coils[1.0], rows, streams_count=2)
    assert len(d4) == sum(len(a) for a in P.CORRUPTIONS.values())


def test_training_rows_leave_out_mixed_units():
    classes = np.array([0, 0, 1, 1, 2, 2, 1])
    units = np.array([10, 10, 11, 11, 12, 12, 10])     # unit 10 holds classes 0 and 1
    rows = analysis.training_rows(classes, units, held_out=1)
    assert rows.tolist() == [4, 5]                      # unit 10 out: it holds class 1
    assert analysis.training_rows(classes, units, held_out=2).tolist() == [0, 1, 2, 3, 6]


def test_pilot_picks_the_best_k_and_the_smallest_on_ties(world, monkeypatch):
    from steeldefect_monitoring import novelty

    units, classes, embeddings, _ = world
    x = embeddings["identity"]
    monkeypatch.setattr(P, "PILOT_SPLITS", 1)
    out = analysis.pilot(x, classes, units)
    means = {int(k): v for k, v in out["knn_auroc_mean"].items()}
    best = max(means.values())
    assert out["k"] == min(k for k, v in means.items() if v == best)
    assert out["expected_delta"] == pytest.approx(means[out["k"]] - out["msp_auroc_mean"])
    assert len(out["per_fold"]) == 6
    # every k scores the same: the smallest k wins the tie
    monkeypatch.setattr(novelty, "knn", lambda train, test, k: np.linalg.norm(test, axis=1))
    tied = analysis.pilot(x, classes, units)
    assert len(set(tied["knn_auroc_mean"].values())) == 1 and tied["k"] == min(P.K_GRID)


def _h7_folds(classes, rng, gap):
    out = []
    for held_out in range(6):
        novel = (classes == held_out).astype(float)
        out.append({"held_out": held_out, "cv_temperature": 1.0, "training_images": 10,
                    "scores": {"knn": novel * (1 + gap) + rng.normal(size=len(classes)),
                               "msp": novel + rng.normal(size=len(classes))}})
    return out


def test_h7_readings_on_each_side():
    rng = np.random.default_rng(1)
    units = np.repeat(np.arange(120), 2)
    classes = np.repeat(rng.integers(0, 6, 120), 2)
    strong = analysis.h7(_h7_folds(classes, rng, 2.0), classes, units, bootstrap=300)
    assert strong["reading"] == "holds" and strong["ci_low"] > 0
    assert strong["folds_with_positive_delta"] == 6
    assert strong["estimate"] == pytest.approx(np.mean([f["delta"] for f in strong["per_fold"]]))
    for fold in strong["per_fold"]:
        assert fold["delta_ci"][0] < fold["delta_ci"][1]
        assert set(fold["measures"]["knn"]) == {"auroc", "auroc_unit_weighted", "fpr_at_95_tpr"}
    reverse = analysis.h7(_h7_folds(classes, rng, -0.9), classes, units, bootstrap=300)
    assert reverse["reading"] == "MSP better" and reverse["ci_high"] < 0
    rng = np.random.default_rng(2)                       # a small gain the data cannot show
    classes = np.repeat(rng.integers(0, 6, 120), 2)
    small = analysis.h7(_h7_folds(classes, rng, 0.06), classes, units, bootstrap=300)
    assert small["estimate"] > 0 and small["ci_low"] < 0 < small["ci_high"]
    assert small["reading"] == "not shown"


def test_h7_weights_each_image_by_the_inverse_of_its_unit_size():
    from steeldefect_monitoring import novelty

    rng = np.random.default_rng(3)
    units = np.repeat(np.arange(60), rng.integers(1, 5, 60))
    classes = rng.integers(0, 6, 60)[units]
    folds = _h7_folds(classes, rng, 1.0)
    out = analysis.h7(folds, classes, units, bootstrap=20)
    sizes = np.bincount(units)[units]
    for fold, f in zip(out["per_fold"], folds):
        novel, known = classes == f["held_out"], classes != f["held_out"]
        s = f["scores"]["knn"]
        assert fold["measures"]["knn"]["auroc_unit_weighted"] == pytest.approx(
            novelty.weighted_auroc(s[novel], s[known], 1.0 / sizes[novel], 1.0 / sizes[known]))


def test_h7_interval_is_the_unit_bootstrap_brute_force():
    """On eight units, h7's interval equals the one computed by duplicating whole units of the
    same resamples and taking plain AUROCs."""
    from steeldefect_monitoring import novelty

    rng = np.random.default_rng(4)
    units = np.repeat(np.arange(12), 2)
    classes = np.repeat(np.arange(12) % 6, 2)
    folds = _h7_folds(classes, rng, 1.0)
    out = analysis.h7(folds, classes, units, bootstrap=200)
    draws = np.random.default_rng(P.BOOTSTRAP_SEED)
    unit_ids, inverse = np.unique(units, return_inverse=True)
    means = []
    while len(means) < 200:
        picked = draws.integers(len(unit_ids), size=len(unit_ids))
        counts = np.bincount(picked, minlength=len(unit_ids))
        w = counts[inverse]
        if not all(0 < w[classes == f["held_out"]].sum() < w.sum() for f in folds):
            continue
        rows = np.concatenate([np.flatnonzero(units == unit_ids[u]) for u in picked])
        deltas = []
        for f in folds:
            y, knn_s, msp_s = classes[rows], f["scores"]["knn"][rows], f["scores"]["msp"][rows]
            novel, known = y == f["held_out"], y != f["held_out"]
            deltas.append(novelty.auroc(knn_s[novel], knn_s[known])
                          - novelty.auroc(msp_s[novel], msp_s[known]))
        means.append(np.mean(deltas))
    low, high = np.quantile(means, [0.025, 0.975], method="weibull")
    assert out["ci_low"] == pytest.approx(low) and out["ci_high"] == pytest.approx(high)


def test_unit_weighted_auroc_counts_each_unit_once():
    units = np.array([0, 0, 0, 1, 2, 3])
    classes = np.array([0, 0, 0, 0, 1, 1])
    scores = {"knn": np.array([5.0, 5.0, 5.0, 0.0, 1.0, 1.0]),
              "msp": np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0])}
    weights = 1.0 / np.bincount(units)[units]                 # 1/3, 1/3, 1/3, 1, 1, 1
    fold = analysis._fold_measures(scores, classes, 0, weights)
    # novel = class 0: unit 0 (three images, weight 1/3 each) above, unit 1 below the knowns
    assert fold["measures"]["knn"]["auroc"] == pytest.approx(0.75)
    assert fold["measures"]["knn"]["auroc_unit_weighted"] == pytest.approx(0.5)


class _Recorder:
    """A stand-in for analysis._test that records what each call receives."""

    def __init__(self):
        self.calls = []

    def __call__(self, reference, current, rng, reference_groups=None, current_groups=None):
        self.calls.append((np.asarray(reference), np.asarray(current), reference_groups,
                           current_groups))
        return 0.5


def _coded_world():
    """Embeddings whose column 0 is the row and column 1 the condition's code."""
    rng = np.random.default_rng(5)
    units = np.repeat(np.arange(800), rng.integers(1, 3, 800))
    classes = rng.integers(0, 6, 800)[units]
    keys = ["identity"] + [analysis.condition_key(k, a) for k, amps in P.CORRUPTIONS.items()
                           for a in amps]
    embeddings = {key: np.c_[np.arange(len(units)), np.full(len(units), code)].astype(float)
                  for code, key in enumerate(keys)}
    return units, classes, embeddings, keys, streams.Population(units, NAMES[classes])


def test_d2_uses_common_cohorts_the_strongest_partial_and_the_prior(monkeypatch):
    _, classes, embeddings, keys, population = _coded_world()
    recorder = _Recorder()
    monkeypatch.setattr(analysis, "_test", recorder)
    analysis.d2_power(embeddings, population, streams_count=2)
    cells, partial = len(keys) - 1, len(P.CORRUPTIONS)
    per_stream = cells + partial
    for s in range(2):
        calls = recorder.calls[s * per_stream:(s + 1) * per_stream]
        references = {tuple(c[0][:, 0]) for c in calls}
        currents = {tuple(c[1][:, 0]) for c in calls}
        assert len(references) == 1 and len(currents) == 1          # common random numbers
        assert all(np.all(c[0][:, 1] == 0) for c in calls)          # reference uncorrupted
        codes = [int(c[1][0, 1]) for c in calls[:cells]]
        assert codes == list(range(1, len(keys)))                   # each cell its condition
        share = int(round(P.PARTIAL_SHARE * P.CURRENT_UNITS))
        for c, kind in zip(calls[cells:], P.CORRUPTIONS):
            strongest = analysis.condition_key(kind, min(P.CORRUPTIONS[kind]) if
                                               kind == "contrast" else max(P.CORRUPTIONS[kind]))
            assert np.all(c[1][:share, 1] == keys.index(strongest))
            assert np.all(c[1][share:, 1] == 0)
    prior_calls = recorder.calls[2 * per_stream:]
    assert len(prior_calls) == len(P.PRIOR_CLASSES) * len(P.PRIOR_LAMBDAS) * 2
    k = 0
    for name in P.PRIOR_CLASSES:
        for lam in P.PRIOR_LAMBDAS:
            for _ in range(2):
                current_rows = prior_calls[k][1][:, 0].astype(int)
                first = int(round(lam * P.CURRENT_UNITS))
                assert np.all(NAMES[classes[current_rows[:first]]] == name)
                k += 1


def test_d3_gives_the_coils_to_the_coil_monitor_only(monkeypatch):
    units, classes, embeddings, keys, population = _coded_world()
    recorder = _Recorder()
    monkeypatch.setattr(analysis, "_test", recorder)
    coils = {alpha: units // 18 for alpha in P.LAYOUTS}
    out = analysis.d3_coil_nulls(embeddings, units, coils, np.arange(len(units)),
                                 streams_count=2)
    groups = [(c[2] is not None, c[3] is not None) for c in recorder.calls]
    assert groups == [(False, False), (False, False), (True, True)] * (2 * len(P.LAYOUTS))
    for c in recorder.calls[2::3]:
        assert np.array_equal(c[2], coils[0.1][c[0][:, 0].astype(int)]) or \
            np.array_equal(c[2], coils[1.0][c[0][:, 0].astype(int)])
    assert out["1"]["band"] == list(P.D3_BAND)
    pooled = analysis.d1_coil_level(out)
    assert pooled["streams"] == 2 * len(P.LAYOUTS) and pooled["band"] == list(P.D1_COIL_BAND)


def test_fold_scores_train_on_the_known_untainted_rows(monkeypatch):
    from steeldefect_monitoring import novelty

    rng = np.random.default_rng(6)
    units = np.repeat(np.arange(300), 2)
    classes = np.repeat(rng.integers(0, 6, 300), 2)
    classes[1] = (classes[0] + 1) % 6                   # unit 0 holds two classes
    x = rng.normal(size=(600, 8))
    x_ab = rng.normal(size=(30, 8))
    seen = {"fit": [], "knn": []}
    real_fit, real_knn = analysis.fit_head, novelty.knn

    def fit(xx, yy):
        seen["fit"].append(xx)
        return real_fit(xx, yy)

    def knn(train, test, k):
        seen["knn"].append(np.asarray(train))
        return real_knn(train, test, k)

    monkeypatch.setattr(analysis, "fit_head", fit)
    monkeypatch.setattr(novelty, "knn", knn)
    folds = analysis.fold_scores(x, classes, units, x_ab, k_star=5)
    row_of = {tuple(np.round(r, 12)): i for i, r in enumerate(x)}
    for fold in folds:
        h = fold["held_out"]
        expected = set(analysis.training_rows(classes, units, h).tolist())
        assert fold["training_images"] == len(expected)
        assert h not in classes[sorted(expected)]
        assert not set(np.flatnonzero(np.isin(units, units[classes == h]))) & expected
    for train in seen["fit"] + seen["knn"]:
        rows = {row_of[tuple(np.round(r, 12))] for r in train}
        assert any(rows <= set(analysis.training_rows(classes, units, h).tolist())
                   for h in range(6))
    z = folds[0]["scores"]
    assert not np.array_equal(z["msp"], z["msp_cv_temperature"]) or \
        folds[0]["cv_temperature"] == 1.0


def test_budgets_draw_one_image_per_unit_with_every_known_class(monkeypatch):
    rng = np.random.default_rng(7)
    units = np.repeat(np.arange(400), 2)
    unit_classes = rng.integers(0, 5, 400)
    unit_classes[:3] = 5                                  # class 5: only three units
    classes = np.repeat(unit_classes, 2)
    x = rng.normal(size=(800, 8)) + classes[:, None]
    x_ab, y_ab = rng.normal(size=(60, 8)), rng.integers(0, 6, 60)
    labeled = []
    real_fit = analysis.fit_head

    def fit(xx, yy):
        labeled.append(np.asarray(yy))
        return real_fit(xx, yy)

    monkeypatch.setattr(analysis, "fit_head", fit)
    monkeypatch.setattr(P, "EXPLORATORY_DRAWS", 1)
    out = analysis.budgets(x, classes, units, x_ab, y_ab, k_star=20)
    assert out["17"]["k"] == 17 and out["50"]["k"] == 20
    sizes = [len(y) for y in labeled]
    assert sizes == [17] * 6 + [50] * 6
    assert all(len(np.unique(y)) == 5 for y in labeled)


def test_pilot_separates_fit_and_known_units(monkeypatch):
    rng = np.random.default_rng(8)
    units = np.repeat(np.arange(200), 2)
    classes = np.repeat(rng.integers(0, 6, 200), 2)
    x = rng.normal(size=(400, 8)) + classes[:, None]
    fits = []
    real_fit = analysis.fit_head

    def fit(xx, yy):
        fits.append(np.asarray(xx))
        return real_fit(xx, yy)

    from steeldefect_monitoring import novelty

    scored = []
    real_knn = novelty.knn

    def knn(train, test, k):
        scored.append((np.asarray(train), np.asarray(test)))
        return real_knn(train, test, k)

    monkeypatch.setattr(analysis, "fit_head", fit)
    monkeypatch.setattr(novelty, "knn", knn)
    monkeypatch.setattr(P, "PILOT_SPLITS", 1)
    out = analysis.pilot(x, classes, units)
    row_of = {tuple(r): i for i, r in enumerate(x)}
    for h, fitted in zip(range(6), fits):
        rows = np.array([row_of[tuple(r)] for r in fitted])
        train = analysis.training_rows(classes, units, h)
        assert set(rows) < set(train)                       # a strict part: 20% kept known
        share = len(np.unique(units[rows])) / len(np.unique(units[train]))
        assert share == pytest.approx(P.PILOT_TRAIN_SHARE, abs=0.02)
    for h in range(6):
        train, test = scored[h * len(P.K_GRID)]
        fit_rows = {row_of[tuple(r)] for r in train}
        test_rows = [row_of[tuple(r)] for r in test]
        novel = list(np.flatnonzero(classes == h))
        assert test_rows[:len(novel)] == novel              # the held-out class's pool images
        known = test_rows[len(novel):]
        assert known and not set(units[known]) & set(units[sorted(fit_rows)])
    assert set(out["delta_by_k"]) == {str(k) for k in P.K_GRID}
    assert out["delta_by_k"][str(out["k"])] == pytest.approx(out["expected_delta"])
