"""The synthetic check of the pilot (pilot_check.py): its model draws what it says, a small run
goes through the pilot's real analysis, the same seed gives the same numbers, and the tracked
summary is marked synthetic."""
import json
from pathlib import Path

import numpy as np
import pytest

from steeldefect_loop import pilot, pilot_check
from steeldefect_platform.obt_schema import SOURCE_SYNTHETIC

ROOT = Path(__file__).resolve().parents[2]
SUMMARY = ROOT / "outputs_loop_pilot_check.json"


def test_the_model_s_accuracy_shift_and_partners():
    # with the seed x image term alone, of variance 1, uniform draws' head is right with the
    # class's accuracy and TypiClust's with the accuracy shifted by SHIFT on the latent
    from statistics import NormalDist

    rng = np.random.default_rng(0)
    y = np.repeat(np.arange(6), 4000)
    alone = {"difficulty": 0.0, "interaction": 1.0, "seed": 0.0, "unit_effect": 0.0, "rho": 0.0}
    typiclust, uniform = pilot_check.draw(y, np.arange(len(y)), 1, rng, alone)
    for k, accuracy in enumerate(pilot_check.ACCURACY):
        mine = y == k
        assert np.mean(uniform[0, mine] == k) == pytest.approx(accuracy, abs=0.015)
        shifted = NormalDist().cdf(NormalDist().inv_cdf(accuracy) + pilot_check.SHIFT)
        assert np.mean(typiclust[0, mine] == k) == pytest.approx(shifted, abs=0.015)
    wrong = uniform[0] != y
    to_partner = np.mean(uniform[0, wrong] == np.asarray(pilot_check.PARTNER)[y[wrong]])
    assert to_partner == pytest.approx(0.6 + 0.4 / 5, abs=0.04)   # partner, or drawn among 5
    # a unit's images share a term in proportion rho: with rho = 1, a unit is right or wrong
    # as a whole
    whole = {**alone, "rho": 1.0}
    groups = np.repeat(np.arange(len(y) // 4), 4)
    _, uniform = pilot_check.draw(y, groups, 1, rng, whole)
    right = (uniform[0] == y).reshape(-1, 4)
    assert np.all(right.all(axis=1) | ~right.any(axis=1))


SMALL = dict(settings=("interaction",), datasets=4, interval_datasets=2, B=20, n_pilots=2,
             n_pilots_five=1, n_reference=5)


def test_a_small_run_goes_through_the_pilot_s_analysis(monkeypatch):
    monkeypatch.setattr(pilot, "GROUP_BOOTSTRAP_B", 20)
    monkeypatch.setattr(pilot, "PILOT_BOOTSTRAP_B", 20)
    out = pilot_check.run(**SMALL)
    r = out["results"]["interaction"]
    assert r["three_folds"]["pilots"] == 2 and r["five_folds"]["pilots"] == 1
    assert r["reference"]["pilots"] == 5
    assert set(r["truth"]) == {"seeds_10", "seeds_20"}
    assert 0.0 <= r["truth"]["seeds_20"]["registered_power"] <= 1.0
    digest = pilot_check._digest(r)
    assert all(np.isfinite(v) for v in digest.values() if v is not None)
    json.dumps(out, allow_nan=False)
    assert out["parameters"]["group_bootstrap_B"] == 20
    again = pilot_check.run(**SMALL)
    assert again["results"] == out["results"]                       # the same draws


@pytest.mark.skipif(not SUMMARY.exists(), reason="the check has not run yet")
def test_the_tracked_summary_is_synthetic_and_complete():
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    assert summary["source_version"] == SOURCE_SYNTHETIC
    assert set(summary["results"]) == set(pilot_check.SETTINGS)
    assert summary["settings"] == pilot_check.SETTINGS
    params = summary["parameters"]
    assert (params["datasets"], params["interval_datasets"], params["interval_B"]) == (
        pilot_check.DATASETS, pilot_check.INTERVAL_DATASETS, pilot_check.INTERVAL_B)
    assert (params["pilots"], params["pilots_five_folds"], params["reference_pilots"]) == (
        pilot_check.PILOTS, pilot_check.PILOTS_FIVE_FOLDS, pilot_check.REFERENCE_PILOTS)
    assert (params["group_bootstrap_B"], params["pilot_bootstrap_B"]) == (
        pilot.GROUP_BOOTSTRAP_B, pilot.PILOT_BOOTSTRAP_B)
    for name, r in summary["results"].items():
        assert summary["digest"][name] == pytest.approx(pilot_check._digest(r))
