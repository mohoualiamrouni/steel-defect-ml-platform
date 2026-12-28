"""A study of the loop's heads on simulated coils: its pieces, on numbers known by hand."""
from collections import Counter

import numpy as np
import pytest

from steeldefect_decision import inference, planning, regret, study, truth

K = len(truth.CLASSES)
pytestmark = pytest.mark.usefixtures("few_splits")


# -- the settings and the runs -----------------------------------------------------------------

def test_the_declared_setting_is_studied_first():
    assert study.settings() == [(10.0, 1.0), (5.0, 1.0), (20.0, 1.0), (40.0, 1.0), (10.0, 0.1),
                                (10.0, 10.0)]
    first = study.Setting(*study.settings()[0])
    assert first == study.Setting() and first.constraints.cut_cost == 10.0
    assert len({study.name(*s) for s in study.settings()}) == 6
    assert study.name(10.0, 0.1) == "cost 10, alpha 0.1"


def test_the_last_champions_are_those_that_h6_s_gate_left():
    assert Counter(study.LAST_LABELS) == {17: 9, 28: 5, 39: 3, 50: 2, 6: 1}
    assert study.shares() == pytest.approx([0.05, 0.45, 0.25, 0.15, 0.1])
    own = study.own()
    assert own.shape == (20, 5) and (own.sum(axis=1) == 1).all()
    assert tuple(own @ np.array(study.BUDGETS)) == study.LAST_LABELS


def test_the_last_champion_of_a_run_is_its_head_on_that_many_labels():
    heads = np.arange(3 * 5 * 2 * 1).reshape(3, 5, 2, 1)
    last = study.last_heads(heads, (17, 6, 50))
    assert last[..., 0].tolist() == [[2, 3], [10, 11], [28, 29]]


def test_a_head_at_another_temperature():
    logits = np.random.default_rng(0).normal(0, 3, (5, K))

    def softmax(z):
        return np.exp(z) / np.exp(z).sum(axis=-1, keepdims=True)

    assert study.at_temperature(softmax(logits), 0.4) == pytest.approx(softmax(logits / 0.4))


# -- the beliefs and what they are worth -------------------------------------------------------

def test_the_shares_of_the_classes_among_the_nearest_areas(folds):
    taught = folds[0].taught.take(slice(0, 6))
    taught = truth.Images(taught.image_id, np.array(truth.CLASSES)[[0, 0, 1, 2, 2, 5]],
                          np.array([0.1, 0.2, 0.3, 0.6, 0.7, 0.9]), taught.group, taught.noise,
                          taught.outlier)
    shares = study.class_shares_by_area(taught, np.array([0.12, 0.72]), nearest=3)
    assert shares * 3 == pytest.approx(np.array([[2, 1, 0, 0, 0, 0], [0, 0, 2, 0, 0, 1]]))


def test_the_layouts_are_the_simulator_s_for_that_subset(folds):
    images, setting = folds[0].images, study.Setting(alpha=0.1)
    drawn = study.layouts(images, "test", setting, [3, 4])
    for of_layout, disposition in zip(drawn, (3, 4)):
        expected = regret.layout(images, "test", 0.1, disposition)
        assert [c.coil_id for c in of_layout] == [c.coil_id for c in expected]
        assert all(np.array_equal(a.x, b.x) for a, b in zip(of_layout, expected))
    pool = study.layouts(images, "pool", setting, [3])
    assert not np.array_equal(pool[0][0].x, drawn[0][0].x)
    assert len(study.flat(drawn)) == len(drawn[0]) + len(drawn[1])


def test_each_belief_is_valued_as_if_it_were_alone(folds):
    fold, setting = folds[0], study.Setting()
    coils = study.flat(study.layouts(fold.images, "pool", setting, [1]))
    beliefs = {"a": fold.world.chances[None], "b": np.zeros((2, len(fold.images)), dtype=int),
               "c": np.stack([fold.world.chances[::-1]] * 3)}
    together = study.worths(coils, beliefs, fold.world.chances, setting)
    assert {name: w.expected.shape for name, w in together.items()} == {
        "a": (len(coils), 1), "b": (len(coils), 2), "c": (len(coils), 3)}
    for name, belief in beliefs.items():
        alone = study.worths(coils, {name: belief}, fold.world.chances, setting)[name]
        assert np.array_equal(alone.expected, together[name].expected)


def test_the_first_champions_are_planned_for_at_another_temperature_too(folds):
    fold = folds[0]
    beliefs = study.main_beliefs(fold, warm=0.4)
    warm = fold.heads[:, 0] ** (1 / 0.4)
    expected = fold.world.model.grade_chances(warm / warm.sum(axis=2, keepdims=True),
                                              fold.images.area, study.THRESHOLDS)
    assert beliefs["warm"] == pytest.approx(expected)
    assert np.abs(beliefs["warm"] - beliefs["heads"][::5]).max() > 0.05     # not as they were
    more = study.main_beliefs(fold, 0.4, (planning.POINT,))
    assert more[planning.POINT].shape == more["heads"].shape[:2]
    assert set(more) - set(beliefs) == {planning.POINT}


def test_what_the_references_believe(folds):
    fold = folds[0]
    images, chances = fold.images, fold.world.model.grade_chances
    beliefs = study.main_beliefs(fold, warm=0.4)
    assert set(beliefs) == {"heads", "true", "unknown", "warm", "rule"}
    of_area = study.class_shares_by_area(fold.taught, images.area)
    assert np.array_equal(beliefs["true"][0],
                          chances(np.eye(K)[images.classes], images.area, study.THRESHOLDS))
    assert np.array_equal(beliefs["unknown"][0], chances(of_area, images.area, study.THRESHOLDS))
    assert np.array_equal(beliefs["rule"][0], images.grade_chances(study.THRESHOLDS))
    runs, budgets, *_ = fold.heads.shape
    assert np.array_equal(beliefs["heads"][2 * budgets + 3],
                          chances(fold.heads[2, 3], images.area, study.THRESHOLDS))
    assert len(beliefs["heads"]) == runs * budgets


# -- reading a study ---------------------------------------------------------------------------

RUNS = 20
#: What a coil is worth on average when it is worth 1 without a band and 3 with one.
EXPECTED = 0.85 + 0.15 * 3


@pytest.fixture
def by_hand():
    """Plans worth 100 + the head's number of labels on a coil without a band, three times that
    with one and twice that for the severities drawn; the references' worth; and the plans of the
    other policies, worth a half and a quarter of the heads'."""
    n, budgets = 60, len(study.BUDGETS)
    heads = np.broadcast_to(100.0 + np.array(study.BUDGETS), (n, RUNS, budgets)).reshape(n, -1)

    def worth(values):
        return regret.Worth(values, 3 * values, 2 * values, 500 * np.ones(n), 0.01 * values)

    one = np.ones((n, 1))
    found = {"heads": worth(heads), "true": worth(180 * one), "unknown": worth(90 * one),
             "rule": worth(181 * one), "warm": worth(107 * np.ones((n, RUNS))),
             planning.POINT: worth(heads / 2), planning.UPPER: worth(heads / 4)}
    pairs = [np.eye(20)[order].reshape(10, 2, 20).sum(axis=1)
             for order in np.random.default_rng(0).permuted(np.tile(np.arange(20), (6, 1)), axis=1)]
    return found, inference.Design(np.repeat(np.arange(6), 10), np.linspace(1000, 2000, n),
                                   np.concatenate(pairs), np.ones(20, int), np.repeat([0, 1], 10))


def test_the_gain_of_a_run_is_averaged_over_h6_s_shares(by_hand):
    found, design = by_hand
    read = study.read_main(found, design, study.shares())
    last = 6 * 0.05 + 17 * 0.45 + 28 * 0.25 + 39 * 0.15 + 50 * 0.1
    assert read["gain"].mean == pytest.approx(EXPECTED * (last - 6))
    assert read["gain_without_band"].mean == pytest.approx(last - 6)
    assert read["gain_with_band"].mean == pytest.approx(3 * (last - 6))
    assert read["gain_drawn"].mean == pytest.approx(2 * (last - 6))
    assert read["share"].mean == pytest.approx((last - 6) / (180 - 106))
    assert read["relative_gain"].mean == pytest.approx((last - 6) / 106)
    assert read["loss_of_the_class_unknown"].mean == pytest.approx(EXPECTED * 90)
    assert read["steps"]["17 to 28"].mean == pytest.approx(EXPECTED * 11)
    assert read["worth"]["last"] == pytest.approx(EXPECTED * (100 + last))
    assert read["worth"]["rule"] == pytest.approx(EXPECTED * 181)
    assert read["failing_m2"]["last"] == pytest.approx(0.01 * (100 + last))
    assert read["gain_by_run"] == pytest.approx([EXPECTED * (last - 6)] * RUNS)
    assert {name: found.mean for name, found in read["policies"].items()} == pytest.approx(
        {planning.POINT: EXPECTED * (last - 6) / 2, planning.UPPER: EXPECTED * (last - 6) / 4})
    declared = {name: of for name, of in found.items() if name not in read["policies"]}
    assert study.read_main(declared, design, study.shares())["policies"] == {}


def test_the_gain_of_a_run_can_be_that_of_its_own_last_champion(by_hand):
    found, design = by_hand
    read = study.read_main(found, design, study.own())
    of_run = EXPECTED * (np.array(study.LAST_LABELS) - 6)
    assert read["gain_by_run"] == pytest.approx(of_run.tolist())
    assert read["gain"].mean == pytest.approx(of_run.mean())
    assert read["gain"].runs == pytest.approx(of_run.var(ddof=1) / RUNS)
    assert read["failing_m2"]["last"] == pytest.approx(0.01 * (100 + np.mean(study.LAST_LABELS)))


def test_a_run_that_never_promoted_gains_nothing_over_a_warm_first_champion(by_hand):
    """The warm first champions are worth 107 where the others are worth 106."""
    found, design = by_hand
    over_warm = [EXPECTED * (labels - 7) if labels > 6 else 0 for labels in study.LAST_LABELS]
    for last in (study.own(), study.shares()):
        read = study.read_main(found, design, last)["gain_over_a_warm_first"]
        assert read.mean == pytest.approx(np.mean(over_warm))
        assert read.runs == pytest.approx(
            np.var(over_warm, ddof=1) / RUNS if last.ndim == 2 else 0, abs=1e-12)


def test_a_study_plans_with_the_other_policies_at_the_declared_setting_only(folds, monkeypatch):
    asked = []
    monkeypatch.setattr(study, "layouts", lambda images, subset, setting, dispositions: (
        asked.append((subset, setting, list(dispositions))) or [["a coil"], ["another"]]))
    monkeypatch.setattr(study, "main_beliefs", lambda of, warm, policies: (warm, policies))
    monkeypatch.setattr(study, "worths", lambda coils, beliefs, chances, setting: (
        coils, beliefs, chances is folds[0].world.chances, setting))
    monkeypatch.setattr(regret, "design", lambda images, drawn: (images, drawn))
    monkeypatch.setattr(study, "read_main", lambda found, design, last: (found, design, last))
    found, design, last = study.read(folds[0], "test", range(1, 3), 10.0, 1.0, 0.5, "the weights")
    assert asked == [("test", study.Setting(), [1, 2])] and last == "the weights"
    coils, (warm, policies), chances, setting = found
    assert coils == ["a coil", "another"] and warm == 0.5 and chances
    assert set(policies) == {planning.POINT, planning.UPPER} and setting == study.Setting()
    assert design == (folds[0].images, [["a coil"], ["another"]])
    for cost, alpha in study.settings()[1:]:
        (_, (_, policies), _, setting), *_ = study.read(folds[0], "test", [1], cost, alpha, 0.5, 0)
        assert policies == () and (setting.cost, setting.alpha) == (cost, alpha)


def test_an_estimate_is_described_with_its_parts_and_its_widened_interval():
    found = inference.ErrorOfMean(2.0, 0.04, 0.03, 0.02, 0.01, 19)
    plain, wider = study.described(found), study.described(found, 1.5)
    assert plain["se"] == pytest.approx(0.3) == wider["se"]
    assert (plain["se_runs"], plain["se_noise"]) == pytest.approx((0.2, 0.1))
    assert plain["high"] - 2.0 == pytest.approx(2.093024 * 0.3) == 2.0 - plain["low"]
    assert wider["high"] - 2.0 == pytest.approx(1.5 * (plain["high"] - 2.0))


# -- the severity intervals --------------------------------------------------------------------

def test_the_chance_of_cover_is_the_rule_s(folds):
    fold, rng = folds[0], np.random.default_rng(0)
    images, model = fold.images.take(slice(0, 8)), fold.world.model
    chances = study.chances_of_cover(images, model, images.classes)
    _, low, high = model.severity(images.classes, images.area)
    sim, n = truth.sim, 60_000
    noise = rng.normal(0, sim.SEVERITY_NOISE_SD, (n, 8))
    shift = np.where(rng.random((n, 8)) < sim.OUTLIER_P, rng.uniform(*sim.OUTLIER_SHIFT, (n, 8)), 0)
    drawn = np.array([sim.severity_rule(images.class_name, images.area, noise[k], shift[k])
                      for k in range(n)])
    assert chances == pytest.approx(((low <= drawn) & (drawn <= high)).mean(axis=0), abs=0.008)


def test_the_coverage_is_read_with_the_classes_that_each_champion_names(folds):
    fold = folds[0]
    found = study.coverage(fold)
    images, model = fold.images, fold.world.model
    assert {name: f["drawn"].shape for name, f in found.items()} == {
        "true": (1, len(images)), "first": (20, len(images)), "last": (20, len(images))}
    labels = study.BUDGETS.index(study.LAST_LABELS[3])
    for name, classes, row in (("true", images.classes, 0),
                               ("first", fold.heads[3, 0].argmax(axis=1), 3),
                               ("last", fold.heads[3, labels].argmax(axis=1), 3)):
        _, low, high = model.severity(classes, images.area)
        drawn = images.severity()
        assert np.array_equal(found[name]["drawn"][row], (low <= drawn) & (drawn <= high))
        assert np.array_equal(found[name]["integrated"][row],
                              study.chances_of_cover(images, model, classes))
    # a wrong class gives the interval of another severity
    assert found["first"]["integrated"].mean() < found["true"]["integrated"].mean() - 0.1
