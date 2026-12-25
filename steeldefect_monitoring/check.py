"""Checks of the protocol's statistics before the run, on synthetic numbers:

    python -m steeldefect_monitoring.check     # writes outputs_monitoring_check.json

- D1's bands: the probability that an exact test at ALPHA, with B permutations (an alarm
  probability of floor(ALPHA (B + 1)) / (B + 1) per stream), lands outside the band, for D1's
  two parts (1,000 streams; the coil-permuted monitor's 1,500 streams pooled over D3's layouts)
  and for D3's band of one layout (500 streams): the chance that a correct implementation fails.
- H7's interval: under an exact null (two scores of the same distribution given the class, with
  their own unit effects), how often the bootstrap's lower bound is above 0, on the A/B slice's
  own structure of units and classes (from the manifest: no image, no embedding, no score).
  Nominal: 2.5%. Two settings: a class shift of 1 with effects drawn per fold (AUROC about
  0.69), and a shift of 4 with each image's and unit's effects shared by the six folds (AUROC
  about 0.98, the folds correlated as the real ones are: an image is known in five of them).

The output records the SHA-256 of the code it was computed with, and a test refuses an output
whose code has changed since.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

from steeldefect_monitoring import protocol as P

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT = os.path.join(HERE, "outputs_monitoring_check.json")
#: The synthetic null replicates and the bootstrap draws each uses.
REPLICATES, REPLICATE_B = 400, 1000
CHECK_SEED = 2710
#: The files whose code the check's numbers depend on.
CHECKED_CODE = ("steeldefect_monitoring/check.py", "steeldefect_monitoring/analysis.py",
                "steeldefect_monitoring/novelty.py", "steeldefect_monitoring/protocol.py")


def failure_probability(streams: int, band) -> dict:
    """P(an exact test's false-alarm rate over ``streams`` streams falls outside ``band``)."""
    from scipy.stats import binom

    per_stream = np.floor(P.ALPHA * (P.PERMUTATIONS + 1) + 1e-9) / (P.PERMUTATIONS + 1)
    low, high = band
    lowest = int(np.ceil(low * streams - 1e-9))
    highest = int(np.floor(high * streams + 1e-9))
    inside = binom.cdf(highest, streams, per_stream) - binom.cdf(lowest - 1, streams,
                                                                 per_stream)
    return {"streams": int(streams), "alarm_probability_per_stream": float(per_stream),
            "band_alarms": [lowest, highest], "band_rate": [low, high],
            "failure_probability": float(1 - inside)}


def d1_failure_probability() -> dict:
    """D1's first part (1,000 streams)."""
    return failure_probability(P.NULL_STREAMS, P.D1_BAND)


def bands() -> dict:
    """D1's two parts and D3's band of one layout."""
    return {"d1_images": d1_failure_probability(),
            "d1_coils_pooled": failure_probability(P.COIL_NULL_STREAMS * len(P.LAYOUTS),
                                                   P.D1_COIL_BAND),
            "d3_one_layout": failure_probability(P.COIL_NULL_STREAMS, P.D3_BAND)}


def h7_calibration(units: np.ndarray, classes: np.ndarray, replicates: int = REPLICATES,
                   bootstrap: int = REPLICATE_B, seed: int = CHECK_SEED, shift: float = 1.0,
                   shared: bool = False) -> dict:
    """The share of exact-null replicates whose bootstrap lower bound of the mean delta AUROC is
    above 0. Each replicate draws, per score, a unit effect (sd 1) and an image noise (sd 1) on
    top of a class shift of the held-out class (``shift`` for both scores): the two scores have
    the same AUROC in expectation, and their errors are clustered by unit as near-duplicates
    are. ``shared``: each score's effects drawn once per replicate and used by every fold."""
    from scipy.stats import beta

    from steeldefect_monitoring import analysis

    units, classes = np.asarray(units), np.asarray(classes)
    unit_ids, inverse = np.unique(units, return_inverse=True)
    rng = np.random.default_rng(seed)
    above, below, estimates = 0, 0, []

    def effects():
        return rng.normal(size=len(unit_ids))[inverse] + rng.normal(size=len(units))

    for _ in range(replicates):
        common = {name: effects() for name in ("knn", "msp")} if shared else None
        folds = []
        for held_out in range(analysis.N_CLASSES):
            scores = {name: shift * (classes == held_out)
                      + (common[name] if shared else effects()) for name in ("knn", "msp")}
            folds.append({"held_out": held_out, "scores": scores, "cv_temperature": 1.0,
                          "training_images": 0})
        result = analysis.h7(folds, classes, units, bootstrap=bootstrap)
        above += result["ci_low"] > 0
        below += result["ci_high"] < 0
        estimates.append(result["estimate"])
    rate = above / replicates
    interval = [float(beta.ppf(0.025, above, replicates - above + 1)) if above else 0.0,
                float(beta.ppf(0.975, above + 1, replicates - above)) if above < replicates
                else 1.0]
    return {"replicates": replicates, "bootstrap_B": bootstrap, "units": int(len(unit_ids)),
            "shift": shift, "effects_shared_by_folds": shared,
            "lower_bound_above_zero": rate, "clopper_pearson_95": interval,
            "upper_bound_below_zero": below / replicates, "nominal": P.H7_ALPHA / 2,
            "monte_carlo_se": float(np.sqrt(rate * (1 - rate) / replicates)),
            "estimate_mean": float(np.mean(estimates)), "estimate_sd": float(np.std(estimates))}


def code_digests() -> dict:
    import hashlib

    out = {}
    for name in CHECKED_CODE:
        with open(os.path.join(HERE, *name.split("/")), "rb") as fh:
            out[name] = hashlib.sha256(fh.read()).hexdigest()
    return out


def ab_structure():
    """The A/B slice's units and class numbers, from the manifest."""
    sys.path.insert(0, HERE)
    import run_perception_neu_groups as h5g
    from steeldefect_loop.world import NEU_CLASSES

    images = h5g.read_manifest(None)["images"]
    ab = images[images["subset"] == "ab_slice"].sort_values("image_id", kind="mergesort")
    return ab["group"].astype(str).to_numpy(), np.array([NEU_CLASSES.index(c)
                                                         for c in ab["class_name"]])


def main() -> int:
    units, classes = ab_structure()
    out = {"d1": d1_failure_probability(), "bands": bands(),
           "h7_interval": h7_calibration(units, classes),
           "h7_interval_high_auroc_shared": h7_calibration(units, classes, shift=4.0,
                                                           shared=True),
           "seed": CHECK_SEED, "code": code_digests()}
    data = (json.dumps(out, indent=2) + "\n").encode("utf-8")
    with open(OUTPUT, "wb") as fh:
        fh.write(data)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
