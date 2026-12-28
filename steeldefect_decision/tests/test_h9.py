"""H9's reading: what it takes from the pilot, how it reads each setting, and what it says of it.
The study itself is tested in test_study.py."""
import json

import numpy as np
import pytest
from scipy import stats

import registered_run
from steeldefect_decision import h9, inference, regret, study, truth

K = len(truth.CLASSES)


@pytest.fixture(autouse=True)
def pilot_said(monkeypatch):
    """Numbers in the place of the pilot's."""
    monkeypatch.setattr(h9, "INFLATION", {1.0: {"gain": 1.2, "share": 1.1},
                                          0.1: {"gain": 1.3, "share": 1.0},
                                          10.0: {"gain": 1.0, "share": 1.4}})
    monkeypatch.setattr(h9, "EXPECTED", {"gain": (1.0, 3.0), "share": (0.7, 0.9)})
    monkeypatch.setattr(h9, "WARM", 0.5)


def _error(mean, se=0.5):
    return inference.ErrorOfMean(mean, se ** 2, 0.0, 0.0, 0.0, 19)


def _found(gain=2.0, share=0.8, others=(1.0, 3.0, 5.0)):
    """What each setting gives: estimates, a number and a list."""
    one = {"gain": _error(gain), "share": _error(share, 0.05), "coils": 3600,
           "gain_with_band": _error(0.0), "relative_gain": _error(-9.0), "gain_by_run": [1.0, 2.0],
           "steps": {"6 to 17": _error(1.0)}, "policies": {}}
    out = {setting: dict(one) for setting in study.settings()}
    for cost, mean in zip(study.COSTS, others):
        out[cost, study.ALPHA]["gain"] = _error(mean)
    return out


@pytest.fixture(scope="module")
def of(frames):
    images = truth.images_of(frames, "test")
    heads = np.full((20, 5, len(images), K), 1 / K)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(study, "SPLITS", (0,))
        return h9.study_of_the_test(frames, heads)


def test_the_study_is_that_of_the_test_and_the_pool_teaches(frames, of):
    assert (len(of.images), len(set(of.images.group)), len(of.taught)) == (360, 208, 1067)
    assert set(of.images.image_id) == set(
        frames["images"].query("subset == 'test'")["image_id"])
    assert not set(of.images.group) & set(of.taught.group)
    assert np.array_equal(of.world.chances, of.images.grade_chances(study.THRESHOLDS))
    with pytest.raises(ValueError, match="shape"):
        h9.study_of_the_test(frames, of.heads[:19])


def test_a_setting_is_read_on_the_test_s_own_layouts(of, monkeypatch):
    monkeypatch.setattr(study, "read", lambda *given: given)
    h9.give(of)
    given, subset, layouts, cost, alpha, warm, last = h9.do((20.0, 0.1))
    assert given is of and subset == "test" and (cost, alpha, warm) == (20.0, 0.1, 0.5)
    assert list(layouts) == list(range(1, 201))              # 0 is the manifest's own layout
    assert np.array_equal(last, study.own())


def test_each_interval_is_widened_as_the_pilot_says():
    found = _found()[10.0, 1.0]
    half = stats.t.ppf(0.975, 19)
    for alpha, k, k_share in ((1.0, 1.2, 1.1), (10.0, 1.0, 1.4)):
        read = h9.described(found, alpha)
        assert read["gain"]["low"] == pytest.approx(2.0 - k * half * 0.5)
        assert read["share"]["high"] == pytest.approx(0.8 + k_share * half * 0.05)
        assert read["steps"]["6 to 17"]["low"] == pytest.approx(1.0 - k * half * 0.5)
        assert read["coils"] == 3600 and read["gain_by_run"] == [1.0, 2.0]


def test_each_study_is_its_own_setting_s_with_the_k_of_its_alpha(of, monkeypatch):
    monkeypatch.setattr(h9, "severity_criterion", lambda coverage: {})
    monkeypatch.setattr(study, "coverage", lambda of: {})
    found = {s: {"gain": _error(1.0 + n), "share": _error(0.8, 0.05),
                 "relative_gain": _error(0.5, 0.1)} for n, s in enumerate(study.settings())}
    read, half = h9.read(found, of), stats.t.ppf(0.975, 19)
    for n, (cost, alpha) in enumerate(study.settings()):
        one, k = read["studies"][study.name(cost, alpha)], h9.INFLATION[alpha]
        assert one["gain"]["mean"] == 1.0 + n
        assert one["gain"]["high"] == pytest.approx(1.0 + n + k["gain"] * half * 0.5)
        assert one["share"]["high"] == pytest.approx(0.8 + k["share"] * half * 0.05)
        assert one["relative_gain"]["high"] == pytest.approx(0.5 + k["gain"] * half * 0.1)
    of_h9 = found[study.COST, study.ALPHA]["gain"].mean
    assert read["h9"]["p"] == pytest.approx(2 * stats.t.sf(of_h9 / (1.2 * 0.5), 19))


def test_the_p_value_is_where_the_interval_stops_holding_zero():
    for mean in (1.3, -1.3):
        found = _error(mean)
        p = h9.p_value(found, 1.2)
        low, high = found.interval(1.2, level=1 - p)
        assert min(abs(low), abs(high)) == pytest.approx(0, abs=1e-9)


@pytest.mark.parametrize("gain, reading, place", [
    (2.0, "holds", "inside"), (1.2, "not shown", "inside"), (0.4, "not shown", "below"),
    (3.5, "holds", "above"), (-1.2, "not shown", "below"), (-2.0, "worse", "below")])
def test_the_reading_is_that_of_the_lower_bound(of, monkeypatch, gain, reading, place):
    """The half-width is 1.2 x 2.093 x 0.5 = 1.256."""
    monkeypatch.setattr(h9, "severity_criterion", lambda coverage: {})
    monkeypatch.setattr(study, "coverage", lambda of: {})
    read = h9.read(_found(gain=gain, share=0.95), of)
    assert read["h9"]["reading"] == reading and read["h9"]["holds"] == (reading == "holds")
    assert read["h9"]["against_the_pilot"] == {"gain": place, "share": "above"}
    assert set(read["studies"]) == {study.name(*s) for s in study.settings()}
    assert read["studies"]["cost 10, alpha 1"]["gain"] == read["h9"]["gain"]
    json.dumps(registered_run.finite(read), allow_nan=False)


def test_an_estimate_at_a_bound_is_inside():
    assert [h9.place(x, 1.0, 3.0) for x in (0.999, 1.0, 2.0, 3.0, 3.001)] == [
        "below", "inside", "inside", "inside", "above"]


def test_the_secondary_gains_on_the_other_side_of_zero_are_named(of, monkeypatch):
    """Half-widths: 1.256 at α = 1, 1.36 at α = 0.1. A share or a relative gain is no gain."""
    monkeypatch.setattr(h9, "severity_criterion", lambda coverage: {})
    monkeypatch.setattr(study, "coverage", lambda of: {})
    found = _found(others=(-1.0, 3.0, -5.0))
    assert h9.read(_found(), of)["h9"]["gains_on_the_other_side_of_0"] == []
    found[10.0, 1.0]["gain_with_band"] = _error(-2.0)
    found[10.0, 1.0]["steps"] = {"6 to 17": _error(2.0), "17 to 28": _error(-1.2)}
    found[10.0, 1.0]["policies"] = {"point": _error(-1.3), "upper": _error(1.3)}
    found[10.0, 0.1]["gain"] = _error(-1.3)
    found[10.0, 0.1]["steps"] = {"28 to 39": _error(-1.5)}
    named = ["cost 10, alpha 1: gain_with_band", "cost 10, alpha 1: policies, point",
             "cost 40, alpha 1: gain", "cost 10, alpha 0.1: steps, 28 to 39"]
    assert sorted(h9.read(found, of)["h9"]["gains_on_the_other_side_of_0"]) == sorted(named)
    # for a loss, the gains above 0 are those of the other side
    found[10.0, 1.0]["gain"] = _error(-3.0)
    read = h9.read(found, of)["h9"]["gains_on_the_other_side_of_0"]
    assert "cost 10, alpha 1: policies, upper" in read and "cost 20, alpha 1: gain" in read
    assert not set(named) & set(read) and "cost 10, alpha 1: gain" not in read


def test_the_other_costs_are_tested_together_and_only_if_h9_holds():
    found = _found(others=(1.0, -3.0, 5.0))
    read = h9.costs(found, holds=True)
    p = [h9.p_value(_error(m), 1.2) for m in (1.0, -3.0, 5.0)]
    assert [read[c]["p"] for c in ("5", "20", "40")] == pytest.approx(p)
    assert [read[c]["adjusted"] for c in ("5", "20", "40")] == pytest.approx(
        [p[0], 2 * p[1], 3 * p[2]])
    # below the level, a gain under 0 shows a loss
    assert read["20"]["adjusted"] < 0.05 < read["5"]["adjusted"]
    assert [read[c]["shows"] for c in ("5", "20", "40")] == ["nothing", "loss", "gain"]
    # two p-values under the level by themselves, not once they are adjusted
    close = h9.costs(_found(others=(1.35, 1.4, 5.0)), holds=True)
    assert close["5"]["p"] < 0.05 and close["20"]["p"] < 0.05
    assert [close[c]["shows"] for c in ("5", "20", "40")] == ["nothing", "nothing", "gain"]
    without = h9.costs(found, holds=False)
    assert {v["shows"] for v in without.values()} == {"nothing"}
    assert [v["p"] for v in without.values()] == [v["p"] for v in read.values()]


def test_the_design_s_criterion_is_read_on_the_drawn_severities():
    """The mean of the runs' shares: 0.9 and 0.82 give 0.86, under the 0.87 of the design."""
    drawn = np.zeros((2, 100), dtype=bool)
    drawn[:, :90] = True
    low = drawn.copy()
    low[1, 82:] = False
    held = {"true": {"drawn": drawn[:1], "integrated": np.full((1, 100), 0.95)},
            "first": {"drawn": low, "integrated": np.full((2, 100), 0.7)},
            "last": {"drawn": low, "integrated": np.full((2, 100), 0.9)}}
    assert h9.severity_criterion(held) == {
        "true": {"drawn": 0.9, "integrated": pytest.approx(0.95), "passed": True},
        "last": {"drawn": 0.86, "integrated": pytest.approx(0.9), "passed": False}}
    for share, passed in ((0.86, False), (0.87, True), (0.93, True), (0.94, False)):
        one = {"drawn": np.arange(100)[None] < round(100 * share), "integrated": np.ones((1, 1))}
        assert h9.severity_criterion({"true": one, "last": one})["last"]["passed"] is passed


def test_a_small_run_gives_every_item_of_the_protocol(frames, monkeypatch):
    """Four units a class of the test, four runs, 40 layouts and a coarse grid."""
    from dataclasses import dataclass
    from typing import Tuple

    @dataclass(frozen=True)
    class Setting(study.Setting):
        grid: Tuple[int, int] = (40, 8)

    for name, value in dict(SPLITS=(0,), Setting=Setting, COSTS=(20.0,), ALPHAS=(10.0,),
                            LAST_LABELS=(17, 6, 28, 50)).items():
        monkeypatch.setattr(study, name, value)
    monkeypatch.setattr(h9, "DISPOSITIONS", range(90_001, 90_041))      # none of the study's own
    monkeypatch.setattr(h9, "RUNS", 4)
    images = truth.images_of(frames, "test")
    unit = regret.units_of(images)
    of_unit = regret.class_of_units(unit, images.classes)
    kept = np.isin(unit, np.concatenate([np.flatnonzero(of_unit == k)[:4] for k in range(K)]))
    monkeypatch.setattr(truth, "images_of", _only(truth.images_of, kept))
    rng = np.random.default_rng(0)
    right = rng.random((4, 5, kept.sum())) < np.array([0.4, 0.9, 0.95, 0.97, 1.0])[:, None]
    guess = np.where(right, images.classes[kept], rng.integers(0, K, right.shape))
    of = h9.study_of_the_test(frames, 0.05 + 0.7 * np.eye(K)[guess])
    h9.give(of)
    read = h9.read({s: h9.do(s) for s in study.settings()}, of)
    text = json.dumps(registered_run.finite(read), allow_nan=False)
    assert len(text) > 1000 and read["h9"]["gain"]["mean"] > 0
    assert read["studies"]["cost 10, alpha 1"]["gain_by_run"][1] == 0.0      # never promoted
    assert set(read["severity_intervals"]) == {"true", "last"}
    assert set(read["other_costs"]) == {"20"}
    assert len(dict(h9.secondary_gains(read["studies"]))) == 3 * 8 + 2 + 2


def _only(images_of, kept):
    def of(frames, subset):
        images = images_of(frames, subset)
        return images.take(kept) if subset == "test" else images
    return of
