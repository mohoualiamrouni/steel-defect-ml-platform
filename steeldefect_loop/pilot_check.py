"""The synthetic check of the pilot's approximations, whose numbers ``docs/protocols/h6-pilot.md`` cites.

    python -m steeldefect_loop.pilot_check      # about 75 minutes, on one thread

Two strategies' predictions are drawn from a latent model on the manifest's real units: the
pool's, dealt into the pilot's folds, and the test's 208 units with their classes. No
embedding, prediction or outcome of NEU-DET is read; the numbers are synthetic, and the
summary (``results/neu/checks/outputs_loop_pilot_check.json``) carries the synthetic
``source_version``.

The model: an image's prediction is right where its latent is above 0. The latent adds a level
per class (uniform draws' accuracy per class, :data:`ACCURACY`), a difficulty shared by both
strategies (its unit's part, then the image's own), a unit effect of TypiClust alone, a seed
effect per strategy, and seed x unit and seed x image terms per strategy; TypiClust's latent is
shifted by :data:`SHIFT`. ``rho`` is the share of a term that the images of a unit share. A
wrong prediction goes to the class's partner (:data:`PARTNER`) six times in ten, else to
another class at random. Three settings (:data:`SETTINGS`): the interaction dominant, the same
with more alike units, and the units' own effect dominant.

For each setting:

- the truth, on the test's design, for 10 and 20 seeds: over 1,000 datasets, the mean and SD of
  H6's estimate and σ_s on the test; over 200 datasets, the registered interval (the draws of
  ``groups.two_way_bootstrap_by_group``, 400 replicates): the mean SD of its replicates, and its
  power, the share of lower bounds above 0;
- 60 pilots with the plan's three folds, through :func:`pilot.analyse` and its constants: the
  SE and power for 20 seeds, σ_s, SE_p, the replicates' SD, the flag of the rule;
- 40 pilots with five folds: the SE for 20 seeds;
- the SD of Δ̄ over 400 pilots with three folds, a reference for SE_p.

The model and its settings are the ones a review of the plan used; the numbers here come from
this module's own draws.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from statistics import NormalDist
from typing import Any, Dict, Mapping, Sequence

import numpy as np

from steeldefect_loop import pilot

#: Uniform draws' accuracy per class (crazing, inclusion, patches, pitted_surface,
#: rolled-in_scale, scratches) when every term is at 0.
ACCURACY = (0.92, 0.88, 0.97, 0.90, 0.93, 0.97)
#: The class a wrong prediction goes to six times in ten.
PARTNER = (4, 3, 5, 1, 0, 2)
TO_PARTNER = 0.6
#: TypiClust's shift of the latent.
SHIFT = 0.45
#: The variances of the shared difficulty, the seed x unit and seed x image terms, the seed
#: effect, TypiClust's unit effect, and the share of a term that a unit's images share.
SETTINGS = {
    "interaction": {"difficulty": 0.5, "interaction": 0.4, "seed": 0.05, "unit_effect": 0.05,
                    "rho": 0.6},
    "interaction_alike_units": {"difficulty": 0.5, "interaction": 0.4, "seed": 0.05,
                                "unit_effect": 0.05, "rho": 0.9},
    "units_main_effect": {"difficulty": 0.4, "interaction": 0.2, "seed": 0.05,
                          "unit_effect": 0.35, "rho": 0.6},
}
DATASETS, INTERVAL_DATASETS, INTERVAL_B = 1000, 200, 400
PILOTS, PILOTS_FIVE_FOLDS, REFERENCE_PILOTS = 60, 40, 400
CHECK_SEED = 2026
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUMMARY = os.path.join(ROOT, "results", "neu", "checks", "outputs_loop_pilot_check.json")
#: The NEU runners' folder, for :func:`main`'s import of ``run_neu_p1p2``.
RUNNERS = os.path.join(ROOT, "experiments", "neu")
N_CLASSES = 6


def draw(y: np.ndarray, groups: np.ndarray, n_seeds: int, rng: np.random.Generator,
         setting: Mapping[str, float], shift: float = SHIFT):
    """TypiClust's and uniform draws' predictions, ``n_seeds`` x N each, for images of
    classes ``y`` in units ``groups``."""
    y = np.asarray(y)
    n = len(y)
    _, unit = np.unique(groups, return_inverse=True)
    units = int(unit.max()) + 1
    rho = setting["rho"]
    scale = math.sqrt(setting["difficulty"] + setting["seed"] + setting["interaction"])
    level = np.array([NormalDist().inv_cdf(a) for a in ACCURACY])[y] * scale
    difficulty = math.sqrt(setting["difficulty"]) * (
        math.sqrt(rho) * rng.standard_normal(units)[unit]
        + math.sqrt(1 - rho) * rng.standard_normal(n))
    unit_effect = math.sqrt(setting["unit_effect"]) * rng.standard_normal(units)[unit]
    partner = np.asarray(PARTNER)[y]
    out = []
    for strategy in (0, 1):
        seed_effect = math.sqrt(setting["seed"]) * rng.standard_normal((n_seeds, 1))
        interaction = math.sqrt(setting["interaction"]) * (
            math.sqrt(rho) * rng.standard_normal((n_seeds, units))[:, unit]
            + math.sqrt(1 - rho) * rng.standard_normal((n_seeds, n)))
        latent = level + difficulty + seed_effect + interaction
        if strategy == 0:
            latent = latent + shift + unit_effect
        wrong = np.where(rng.random((n_seeds, n)) < TO_PARTNER, partner[None, :],
                         (y[None, :] + rng.integers(1, N_CLASSES, (n_seeds, n))) % N_CLASSES)
        out.append(np.where(latent > 0, y[None, :], wrong).astype(np.int8))
    return out


def _delta(pred_a: np.ndarray, pred_b: np.ndarray, y: np.ndarray) -> np.ndarray:
    from steeldefect_perception import protocol

    return (protocol.macro_f1_rows(pred_a, y, N_CLASSES)
            - protocol.macro_f1_rows(pred_b, y, N_CLASSES))


def truth(setting, y_test, g_test, n_seeds: int, rng, datasets: int = DATASETS,
          interval_datasets: int = INTERVAL_DATASETS, B: int = INTERVAL_B) -> Dict[str, float]:
    """H6's estimate and its registered interval on the test's design, for ``n_seeds``."""
    estimates, within = [], []
    for _ in range(datasets):
        d = _delta(*draw(y_test, g_test, n_seeds, rng, setting), y_test)
        estimates.append(d.mean())
        within.append(d.var(ddof=1))
    lows, ses = [], []
    for _ in range(interval_datasets):
        pred_a, pred_b = draw(y_test, g_test, n_seeds, rng, setting)
        reps = pilot.fold_replicates({0: (pred_a, pred_b)}, y_test, g_test, N_CLASSES, B,
                                     int(rng.integers(2 ** 31)))[:, 0]
        lows.append(float(np.quantile(reps, 0.025, method="weibull")))
        ses.append(float(reps.std(ddof=1)))
    held = float(np.mean(np.asarray(lows) > 0))
    return {"delta": float(np.mean(estimates)), "estimate_sd": float(np.std(estimates, ddof=1)),
            "sigma_seed": float(math.sqrt(np.mean(within))),
            "registered_se": float(np.mean(ses)), "registered_power": held,
            "registered_power_mcse": float(math.sqrt(held * (1 - held) / interval_datasets))}


def pilot_runs(setting, y, groups, folds, rng, seeds: Sequence[int] = pilot.PILOT_SEEDS,
               budget: int = 17) -> Dict:
    """One synthetic pilot, in the form of :func:`pilot.run_schedule`'s output, at one
    budget: each fold's pseudo-test predicted by every seed's two heads."""
    runs = {}
    for f in sorted(set(int(v) for v in folds) - {-1}):
        test = np.flatnonzero(folds == f)
        pred_a, pred_b = draw(y[test], groups[test], len(seeds), rng, setting)
        for k, seed in enumerate(seeds):
            for strategy, pred in (("typiclust", pred_a[k]), ("random", pred_b[k])):
                runs[(f, seed, strategy)] = [{"cycle": 0, "budget": budget,
                                              "labeled": np.arange(budget), "test": test,
                                              "pred": pred}]
    return runs


def pilots(setting, y, groups, folds, test_units, true_delta: float, n_pilots: int,
           rng) -> Dict[str, Any]:
    """``n_pilots`` synthetic pilots through :func:`pilot.analyse`: the means (and SDs over the
    pilots) of what the rule reads."""
    keys = ("delta", "sigma_seed", "se_20", "power_20", "power_20_at_true_delta", "pilot_se",
            "replicates_sd", "power_20_at_delta_minus_pilot_se", "expected_to_hold")
    rows = {k: [] for k in keys}
    for _ in range(n_pilots):
        out = pilot.analyse(pilot_runs(setting, y, groups, folds, rng), y, groups, folds,
                            N_CLASSES, test_unit_sizes=test_units)
        r = out["per_budget"][0]
        values = (r["delta"], r["sigma_seed"], r["se_20_seeds"], r["power_20_seeds"],
                  pilot.power(true_delta, r["se_20_seeds"]), r["pilot_se"], r["replicates_sd"],
                  r["power_20_seeds_at_delta_minus_pilot_se"],
                  float(out["recommendation"]["expected_to_hold"]))
        for k, v in zip(keys, values):
            rows[k].append(v)
    return {"pilots": n_pilots,
            **{k: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if n_pilots > 1
                   else None} for k, v in rows.items()}}


def reference_sd(setting, y, groups, folds, n_pilots: int, rng) -> Dict[str, Any]:
    """The SD of Δ̄ over ``n_pilots`` pilots, and a 95% interval for it from resampling them."""
    fold_ids = sorted(set(int(v) for v in folds) - {-1})
    deltas = []
    for _ in range(n_pilots):
        per_fold = []
        for f in fold_ids:
            test = np.flatnonzero(folds == f)
            per_fold.append(_delta(*draw(y[test], groups[test], len(pilot.PILOT_SEEDS), rng,
                                         setting), y[test]))
        deltas.append(float(np.mean(np.concatenate(per_fold))))
    deltas = np.asarray(deltas)
    resampled = [deltas[rng.integers(0, n_pilots, n_pilots)].std(ddof=1) for _ in range(2000)]
    return {"pilots": n_pilots, "delta_mean": float(deltas.mean()),
            "delta_sd": float(deltas.std(ddof=1)),
            "delta_sd_interval": [float(np.quantile(resampled, 0.025)),
                                  float(np.quantile(resampled, 0.975))]}


def structure(manifest_dir=None):
    """The pool's classes and units, sorted by image_id as the loop sorts them, and the
    test's classes and units: the manifest's columns, without an outcome."""
    from steeldefect_simulator import manifest

    images = (manifest.read() if manifest_dir is None else manifest.read(manifest_dir))["images"]
    classes = sorted(images["class_name"].unique())
    code = {c: k for k, c in enumerate(classes)}
    out = {}
    for subset in ("pool", "test"):
        rows = images[images["subset"] == subset].sort_values("image_id")
        out[subset] = (rows["class_name"].map(code).to_numpy(), rows["group"].to_numpy())
    return classes, out


def run(settings: Sequence[str] = tuple(SETTINGS), datasets: int = DATASETS,
        interval_datasets: int = INTERVAL_DATASETS, B: int = INTERVAL_B,
        n_pilots: int = PILOTS, n_pilots_five: int = PILOTS_FIVE_FOLDS,
        n_reference: int = REFERENCE_PILOTS, seed: int = CHECK_SEED,
        manifest_dir=None) -> Dict[str, Any]:
    classes, data = structure(manifest_dir)
    (y_pool, g_pool), (y_test, g_test) = data["pool"], data["test"]
    test_units = sorted(np.unique(g_test, return_counts=True)[1].tolist())
    three = pilot.group_folds(g_pool, y_pool)
    five = pilot.group_folds(g_pool, y_pool, n_folds=5)
    results, started = {}, time.time()
    for k, name in enumerate(settings):
        setting = SETTINGS[name]
        streams = [np.random.default_rng([seed, k, part]) for part in range(5)]
        h6 = {f"seeds_{S}": truth(setting, y_test, g_test, S, streams[i], datasets,
                                  interval_datasets, B) for i, S in enumerate((10, 20))}
        true_delta = h6["seeds_20"]["delta"]
        results[name] = {
            "truth": h6,
            "three_folds": pilots(setting, y_pool, g_pool, three, test_units, true_delta,
                                  n_pilots, streams[2]),
            "five_folds": pilots(setting, y_pool, g_pool, five, test_units, true_delta,
                                 n_pilots_five, streams[3]),
            "reference": reference_sd(setting, y_pool, g_pool, three, n_reference, streams[4])}
        print(json.dumps({name: _digest(results[name])}), flush=True)
    return {"classes": classes, "settings": {n: SETTINGS[n] for n in settings},
            "model": {"accuracy": list(ACCURACY), "partner": list(PARTNER),
                      "to_partner": TO_PARTNER, "shift": SHIFT},
            "parameters": {"datasets": datasets, "interval_datasets": interval_datasets,
                           "interval_B": B, "pilots": n_pilots, "pilots_five_folds": n_pilots_five,
                           "reference_pilots": n_reference, "seed": seed,
                           "group_bootstrap_B": pilot.GROUP_BOOTSTRAP_B,
                           "pilot_bootstrap_B": pilot.PILOT_BOOTSTRAP_B},
            "results": results, "seconds": round(time.time() - started, 1)}


def _digest(r: Mapping[str, Any]) -> Dict[str, float]:
    """The ratios ``docs/protocols/h6-pilot.md`` quotes, for one setting."""
    t, three, five, ref = r["truth"]["seeds_20"], r["three_folds"], r["five_folds"], r["reference"]
    return {"se_ratio_three": three["se_20"]["mean"] / t["registered_se"],
            "se_ratio_five": five["se_20"]["mean"] / t["registered_se"],
            "registered_over_estimate_sd": t["registered_se"] / t["estimate_sd"],
            "sigma_seed_excess": three["sigma_seed"]["mean"] / t["sigma_seed"] - 1,
            "power_at_true_delta": three["power_20_at_true_delta"]["mean"],
            "registered_power": t["registered_power"],
            "power_sd": three["power_20"]["sd"],
            "delta_excess": ref["delta_mean"] / t["delta"] - 1,
            "pilot_se_ratio": three["pilot_se"]["mean"] / ref["delta_sd"],
            "replicates_sd_ratio": three["replicates_sd"]["mean"] / ref["delta_sd"],
            "not_expected_to_hold": 1 - three["expected_to_hold"]["mean"]}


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
    summary = {"source_version": SOURCE_SYNTHETIC,
               "dataset": "synthetic predictions on the structure of NEU-DET's manifest "
                          "(no NEU-DET outcome)",
               **summary, "digest": {n: _digest(r) for n, r in summary["results"].items()},
               "environment": environment()}
    with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(summary, fh, indent=2, allow_nan=False)
        fh.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
