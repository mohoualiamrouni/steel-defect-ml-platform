"""The synthetic check of H6's criterion, whose numbers ``docs/protocols/h6-inspection-loop.md`` cites.

    python -m steeldefect_loop.h6_check      # about 30 minutes, on one thread

With the pilot check's latent model (:func:`steeldefect_loop.pilot_check.draw`) on the test's
208 real units and classes, and 20 seeds paired by index (the model has no shared initial set),
it measures how often the registered interval's lower bound lies above 0, and its upper bound
below 0, when the two strategies are exchangeable: TypiClust's shift and unit effect at 0, the
other variances of each setting kept. A lower bound above 0 there is a false "H6 holds"; its
rate is the criterion's level, 2.5% by design. The settings are the pilot check's three and one
where each seed's own effect dominates the seeds' spread, as it did in the pilot at 17 labels;
for each, the share of the seeds' spread of Δ that the seeds' own effect holds,
1 - (v - c) / σ_s² (``pilot.group_resample``), is measured on draws of their own. No embedding,
prediction or outcome of NEU-DET is read; the summary
(``results/neu/checks/outputs_loop_h6_check.json``) carries the synthetic ``source_version``.

Each dataset's interval has the registered draws (:func:`steeldefect_loop.pilot.fold_replicates`,
the draws of ``groups.two_way_bootstrap_by_group``) with 400 replicates instead of 2,000.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Any, Dict, Mapping, Sequence

import numpy as np

from steeldefect_loop import pilot, pilot_check

DATASETS, B, SEEDS = 1000, 400, 20
CHECK_SEED = 2026
#: The pilot check's settings, and one where each seed's own effect carries the seeds' spread.
SETTINGS = {**pilot_check.SETTINGS,
            "seed_dominated": {"difficulty": 0.5, "interaction": 0.4, "seed": 0.25,
                               "unit_effect": 0.0, "rho": 0.6}}
#: The draws on which each setting's share is measured, and their unit resampling.
SHARE_DATASETS, SHARE_B = 100, 200
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUMMARY = os.path.join(ROOT, "results", "neu", "checks", "outputs_loop_h6_check.json")
#: The NEU runners' folder, for :func:`main`'s import of ``run_neu_p1p2``.
RUNNERS = os.path.join(ROOT, "experiments", "neu")


def exchangeable(setting: Mapping[str, float]) -> Dict[str, float]:
    """The setting with TypiClust's unit effect at 0: with the shift at 0 too, both strategies
    draw from one distribution."""
    return {**setting, "unit_effect": 0.0}


def level(setting, y, groups, rng, datasets: int = DATASETS, B: int = B,
          seeds: int = SEEDS) -> Dict[str, Any]:
    """Over ``datasets`` draws with exchangeable strategies: the share of intervals whose lower
    bound lies above 0, and whose upper bound lies below 0, with their Monte Carlo SE."""
    above = below = 0
    for _ in range(datasets):
        pred_a, pred_b = pilot_check.draw(y, groups, seeds, rng, exchangeable(setting),
                                          shift=0.0)
        reps = pilot.fold_replicates({0: (pred_a, pred_b)}, y, groups, pilot_check.N_CLASSES,
                                     B, int(rng.integers(2 ** 31)))[:, 0]
        low, high = np.quantile(reps, [0.025, 0.975], method="weibull")
        above += bool(low > 0)
        below += bool(high < 0)
    rate = above / datasets
    return {"datasets": datasets, "B": B, "seeds": seeds,
            "lower_bound_above_0": rate, "upper_bound_below_0": below / datasets,
            "mcse": math.sqrt(rate * (1 - rate) / datasets) if 0 < rate < 1 else
            math.sqrt(0.025 * 0.975 / datasets)}


def seed_share(setting, y, groups, rng, datasets: int = SHARE_DATASETS, B: int = SHARE_B,
               seeds: int = SEEDS) -> Dict[str, Any]:
    """The share of the seeds' spread of Δ that each seed's own effect holds,
    1 - (v - c) / σ_s², averaged over ``datasets`` draws with exchangeable strategies (v and c
    as the pilot measures them, the units drawn again with the seeds kept)."""
    from steeldefect_perception import protocol

    shares = []
    for _ in range(datasets):
        pred_a, pred_b = pilot_check.draw(y, groups, seeds, rng, exchangeable(setting),
                                          shift=0.0)
        d = (protocol.macro_f1_rows(pred_a, y, pilot_check.N_CLASSES)
             - protocol.macro_f1_rows(pred_b, y, pilot_check.N_CLASSES))
        v, c = pilot.group_resample(pred_a, pred_b, y, groups, pilot_check.N_CLASSES, B,
                                    int(rng.integers(2 ** 31)))
        shares.append(1.0 - (v - c) / d.var(ddof=1))
    return {"datasets": datasets, "B": B, "share_mean": float(np.mean(shares)),
            "share_range": [float(np.min(shares)), float(np.max(shares))]}


def run(settings: Sequence[str] = tuple(SETTINGS), datasets: int = DATASETS,
        B: int = B, seed: int = CHECK_SEED, manifest_dir=None,
        share_datasets: int = SHARE_DATASETS) -> Dict[str, Any]:
    _, data = pilot_check.structure(manifest_dir)
    y, groups = data["test"]
    started, results = time.time(), {}
    for k, name in enumerate(settings):
        results[name] = level(SETTINGS[name], y, groups, np.random.default_rng([seed, k]),
                              datasets, B)
        results[name]["seed_share"] = seed_share(SETTINGS[name], y, groups,
                                                 np.random.default_rng([seed, k, 1]),
                                                 share_datasets)
        print(json.dumps({name: results[name]}), flush=True)
    return {"settings": {n: exchangeable(SETTINGS[n]) for n in settings},
            "model": {"accuracy": list(pilot_check.ACCURACY), "partner": list(pilot_check.PARTNER),
                      "to_partner": pilot_check.TO_PARTNER, "shift": 0.0},
            "parameters": {"datasets": datasets, "B": B, "seeds": SEEDS, "seed": seed,
                           "share_datasets": share_datasets, "share_B": SHARE_B},
            "results": results, "seconds": round(time.time() - started, 1)}


def main(argv=None) -> int:
    if RUNNERS not in sys.path:
        sys.path.append(RUNNERS)
    from run_neu_p1p2 import environment, one_thread
    from steeldefect_platform.obt_schema import SOURCE_SYNTHETIC

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=SUMMARY)
    args = parser.parse_args(argv)
    with one_thread():
        summary = run()
        env = environment()
    summary = {"source_version": SOURCE_SYNTHETIC,
               "dataset": "synthetic predictions on the structure of NEU-DET's manifest "
                          "(no NEU-DET outcome)", **summary, "environment": env}
    with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(summary, fh, indent=2, allow_nan=False)
        fh.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
