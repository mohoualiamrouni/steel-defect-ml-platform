"""The synthetic check of H6's criterion (h6_check.py): its strategies are exchangeable, a small
run goes through the registered draws, the same seed gives the same numbers, and the tracked
summary is marked synthetic."""
import json
from pathlib import Path

import numpy as np
import pytest

from steeldefect_loop import h6_check, pilot_check
from steeldefect_platform.obt_schema import SOURCE_SYNTHETIC

ROOT = Path(__file__).resolve().parents[2]
SUMMARY = ROOT / "outputs_loop_h6_check.json"


def test_the_settings_and_their_exchangeable_strategies():
    assert set(h6_check.SETTINGS) == set(pilot_check.SETTINGS) | {"seed_dominated"}
    assert h6_check.SETTINGS["seed_dominated"]["seed"] > max(
        s["seed"] for s in pilot_check.SETTINGS.values())
    for name, setting in h6_check.SETTINGS.items():
        null = h6_check.exchangeable(setting)
        assert null["unit_effect"] == 0.0
        assert {k: v for k, v in null.items() if k != "unit_effect"} == \
            {k: v for k, v in setting.items() if k != "unit_effect"}
    # with the shift and TypiClust's unit effect at 0, both strategies draw alike: over many
    # seeds their accuracies agree
    _, data = pilot_check.structure()
    y, groups = data["test"]
    null = h6_check.exchangeable(pilot_check.SETTINGS["interaction"])
    a, b = pilot_check.draw(y, groups, 400, np.random.default_rng(0), null, shift=0.0)
    assert np.mean(a == y) == pytest.approx(np.mean(b == y), abs=0.01)


def test_a_small_run_and_its_seed():
    out = h6_check.run(settings=("interaction", "seed_dominated"), datasets=3, B=20,
                       share_datasets=3)
    r = out["results"]["interaction"]
    assert (r["datasets"], r["B"], r["seeds"]) == (3, 20, 20)
    assert 0.0 <= r["lower_bound_above_0"] <= 1.0 and 0.0 <= r["upper_bound_below_0"] <= 1.0
    assert r["seed_share"]["datasets"] == 3 and r["seed_share"]["share_mean"] <= 1.0
    # each seed's own effect holds more of the seeds' spread in the seed-dominated setting
    assert out["results"]["seed_dominated"]["seed_share"]["share_mean"] > \
        r["seed_share"]["share_mean"]
    assert out["settings"]["interaction"]["unit_effect"] == 0.0 and out["model"]["shift"] == 0.0
    json.dumps(out, allow_nan=False)
    again = h6_check.run(settings=("interaction", "seed_dominated"), datasets=3, B=20,
                         share_datasets=3)
    assert again["results"] == out["results"]
    # a setting's level does not depend on the settings run before it
    alone = h6_check.run(settings=("interaction",), datasets=3, B=20, share_datasets=3)
    assert alone["results"]["interaction"] == r


@pytest.mark.skipif(not SUMMARY.exists(), reason="the check has not run yet")
def test_the_tracked_summary_is_synthetic_and_complete():
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    assert summary["source_version"] == SOURCE_SYNTHETIC
    assert set(summary["results"]) == set(h6_check.SETTINGS)
    assert summary["parameters"] == {"datasets": h6_check.DATASETS, "B": h6_check.B,
                                     "seeds": h6_check.SEEDS, "seed": h6_check.CHECK_SEED,
                                     "share_datasets": h6_check.SHARE_DATASETS,
                                     "share_B": h6_check.SHARE_B}
    for name, r in summary["results"].items():
        assert summary["settings"][name] == h6_check.exchangeable(h6_check.SETTINGS[name])
        assert r["datasets"] == h6_check.DATASETS and r["lower_bound_above_0"] < 0.05
        assert r["seed_share"]["datasets"] == h6_check.SHARE_DATASETS
    assert summary["environment"]["thread_pools"][0]["num_threads"] == 1
