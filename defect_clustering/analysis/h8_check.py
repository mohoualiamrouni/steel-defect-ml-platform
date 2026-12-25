"""H8's pre-run check: how often each candidate interval of the unit bootstrap misses the truth, on
synthetic data with NEU-DET's unit structure, before any score is computed on DINOv2
(``defect_clustering/PROTOCOL_H8.md``).

Each synthetic dataset has the 1,440 non-test images of the manifest, their classes and their
near-duplicate units (777, one of 107 images with two classes). An "embedding" E (384 columns) is a
class centre plus a unit effect plus image noise, under a decaying spectrum; a "morphology" block M
(48 columns) is a class centre plus a unit effect plus heavy-tailed noise, under a steeper spectrum.
The fixed part (the bases, the spectra, the centres and two directions) is drawn once; the unit
effects, the noise and the blocks are drawn again for each dataset. Two regimes, three settings:

- **Regime A**, six separated classes, in which the two arms give nearly the same partitions:
  1. ``exact_null``: fuse(E, M1) against fuse(E, M2), M1 and M2 two independent draws of the same
     block: the two procedures are exchangeable, and the truth is 0;
  2. ``class_free_block``: H8's pair, fuse(E) against fuse(E, M0), M0 without class signal: the
     truth is the mean estimate over the datasets.
- **Regime B**, a switch. Classes 0 and 1 lie close in E and class 5 has two sub-modes, so k-means
  with k = 6 merges one of the two; on E alone it merges the pair, and a morphology that separates
  the pair makes it merge elsewhere. Both arms are stable from seed to seed and their partitions
  differ, as the real DINOv2 arms' do without the classes (an ARI of 0.763 at the same seed):
  3. ``switch``: fuse(E) against fuse(E, M), M with that signal: the truth is the mean estimate.

Each dataset runs H8's procedure (20 seeds, the unit-weighted NMI, the unit bootstrap) with B
resamples and records the three intervals of ``h8.INTERVALS``. The rule, fixed with this code
before it ran: an interval passes if, in each setting, its lower bound lay above the truth in at
most 2.5% + 2 SE of the datasets and its upper bound below the truth likewise (SE the binomial
standard error at 2.5%); of the intervals that pass, H8 uses the one whose largest such share is
the smallest, ties going to the basic interval, then to the percentile; if none passes, H8 does not
run. The code's SHA-256 are taken before and after the datasets run, and must agree.

    python -m defect_clustering.analysis.h8_check [--replicates R] [--resamples B] [--workers W]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from typing import Dict, List, Sequence

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUTPUT = os.path.join(HERE, "outputs_clustering_h8_check.json")
#: The code the datasets run: H8's statistics, this check, and the shared modules they call.
CHECKED_CODE = ("defect_clustering/analysis/h8.py", "defect_clustering/analysis/h8_check.py",
                "defect_clustering/features/feature_fusion.py",
                "steeldefect_perception/groups.py", "steeldefect_simulator/manifest.py")

SEED = 2708
SETTINGS = ("exact_null", "class_free_block", "switch")
DIM_E, DIM_M = 384, 48
#: The generator's constants, tuned on synthetic data only, to label-free facts of the non-test
#: caches: the morphology's spectrum (22 components keep 95% of its variance, the first 31%), the
#: stability of unit-weighted k-means from seed to seed (an ARI of 0.993 or more on the real
#: arms), and, for regime B, the real arms' disagreement at the same seed.
SPECTRUM_DECAY = 1.25
UNIT_SD = 1.0
IMAGE_SD = 1.0
MORPH_UNIT_SD = 1.0
MORPH_TAIL_DF = 3
MORPH_DECAY = 1.6
REGIMES = {
    "A": {"separation": 1.4, "pair_closeness": 1.0, "mode_separation": 0.0},
    "B": {"separation": 1.6, "pair_closeness": 0.3, "mode_separation": 2.0},
}
#: Per setting: the regime, and each arm's morphology block (None: E alone), as (class signal,
#: pair signal) for one draw; the exact null draws its two blocks independently.
ARMS = {"exact_null": ("A", (0.6, 0.0), (0.6, 0.0)),
        "class_free_block": ("A", None, (0.0, 0.0)),
        "switch": ("B", None, (0.6, 2.0))}
NOMINAL = 0.025


def manifest_units():
    """The non-test images' classes (indices) and units (positions), from the tracked manifest,
    in the order of the runner's rows (NEU-DET's reading order: class folder, file name)."""
    from steeldefect_perception.groups import group_members
    from steeldefect_simulator import manifest

    images = manifest.read()["images"]
    images = images[images["subset"] != "test"]
    order = sorted(range(len(images)), key=lambda i: tuple(images["file"].iloc[i].split("/")))
    images = images.iloc[order].reset_index(drop=True)
    classes = sorted(images["class_name"].unique())
    y = np.array([classes.index(c) for c in images["class_name"]])
    return y, group_members(images["group"].to_numpy())


def _unit_vectors(rng: np.random.Generator, k: int, dim: int) -> np.ndarray:
    c = rng.standard_normal((k, dim))
    return c / np.linalg.norm(c, axis=1, keepdims=True)


def generator_state(seed: int = SEED) -> dict:
    """The fixed part of every dataset: the spectra's bases and scales, the class centres, the
    direction of class 5's sub-modes in E and the direction that separates classes 0 and 1 in M."""
    rng = np.random.default_rng([seed, 0])
    basis, _ = np.linalg.qr(rng.standard_normal((DIM_E, DIM_E)))
    basis_m, _ = np.linalg.qr(rng.standard_normal((DIM_M, DIM_M)))
    scales = np.arange(1, DIM_E + 1) ** (-SPECTRUM_DECAY / 2.0)
    scales = scales / np.sqrt(np.mean(scales ** 2))
    scales_m = np.arange(1, DIM_M + 1) ** (-MORPH_DECAY / 2.0)
    scales_m = scales_m / np.sqrt(np.mean(scales_m ** 2))
    centres_e = _unit_vectors(rng, 6, DIM_E) * math.sqrt(DIM_E)
    mode_dir = _unit_vectors(rng, 1, DIM_E)[0] * math.sqrt(DIM_E)
    centres_m = _unit_vectors(rng, 6, DIM_M) * math.sqrt(DIM_M)
    pair_dir = _unit_vectors(rng, 1, DIM_M)[0] * math.sqrt(DIM_M)
    return {"basis": basis, "scales": scales, "basis_m": basis_m, "scales_m": scales_m,
            "centres_e": centres_e, "mode_dir": mode_dir, "centres_m": centres_m,
            "pair_dir": pair_dir}


def dataset(y: np.ndarray, units: Sequence[np.ndarray], state: dict, setting: str,
            rng: np.random.Generator) -> Dict[str, np.ndarray]:
    """One synthetic dataset of a setting: E, and each arm's morphology block (or None)."""
    regime_name, *blocks = ARMS[setting]
    regime = REGIMES[regime_name]
    n, n_units = len(y), len(units)
    unit_of = np.empty(n, dtype=int)
    for k, members in enumerate(units):
        unit_of[members] = k
    mode = np.where(rng.random(n_units) < 0.5, -1.0, 1.0)[unit_of] * (y == 5)
    centres = state["centres_e"].copy()
    mid = (centres[0] + centres[1]) / 2.0
    for c in (0, 1):
        centres[c] = mid + regime["pair_closeness"] * (centres[c] - mid)

    def spectral(shape, sd):
        return (rng.standard_normal(shape) * state["scales"] * sd) @ state["basis"].T

    signal = regime["separation"] * (
        (centres[y] + 0.5 * regime["mode_separation"] * mode[:, None] * state["mode_dir"])
        * state["scales"]) @ state["basis"].T
    E = signal + spectral((n_units, DIM_E), UNIT_SD)[unit_of] + spectral((n, DIM_E), IMAGE_SD)
    pair = np.where(y == 0, -1.0, np.where(y == 1, 1.0, 0.0))

    def block(spec):
        if spec is None:
            return None
        class_signal, pair_signal = spec
        noise = (rng.standard_t(MORPH_TAIL_DF, (n, DIM_M)) * state["scales_m"]) @ state["basis_m"].T
        unit = (rng.standard_normal((n_units, DIM_M)) * state["scales_m"]) @ state["basis_m"].T
        M = (class_signal * state["centres_m"][y] + pair_signal * pair[:, None] * state["pair_dir"]
             + MORPH_UNIT_SD * unit[unit_of] + noise)
        return M.astype(np.float32)

    return {"E": E.astype(np.float32), "a": block(blocks[0]), "b": block(blocks[1])}


def _fused(cnn: np.ndarray, seg) -> np.ndarray:
    from defect_clustering.analysis import h8
    from defect_clustering.features.feature_fusion import fuse_features

    X, _ = fuse_features(cnn, seg, method="cnn_only" if seg is None else "concat_scale",
                         pca_components=None, pca_variance=h8.PCA_VARIANCE,
                         random_state=h8.RANDOM_STATE)
    return np.ascontiguousarray(X, dtype=np.float32)


def replicate(task) -> dict:
    """H8's procedure on one synthetic dataset: the gain of b over a and the three intervals,
    with the arms' components and their agreement at the first seed (ARI, no class used)."""
    setting, r, resamples, seed = task
    from sklearn.metrics import adjusted_rand_score
    from threadpoolctl import threadpool_limits

    from defect_clustering.analysis import h8

    with threadpool_limits(1):
        y, units = manifest_units()
        data = dataset(y, units, generator_state(seed), setting,
                       np.random.default_rng([seed, 1 + SETTINGS.index(setting), r]))
        reps = {"a": _fused(data["E"], data["a"]), "b": _fused(data["E"], data["b"])}
        w = h8.unit_weights(units, len(y))
        seeds = [h8.RANDOM_STATE + s for s in range(h8.N_SEEDS)]
        scores = {arm: h8.seed_scores(X, y, w, seeds) for arm, X in reps.items()}
        boot = h8.unit_bootstrap(reps, y, units, ["a", "b"], resamples,
                                 random_state=seed * 10000 + SETTINGS.index(setting) * 1000 + r)
        result = h8.compare(scores, boot, "a", "b")
        agreement = adjusted_rand_score(h8.kmeans_fit(reps["a"], seeds[0], w).labels_,
                                        h8.kmeans_fit(reps["b"], seeds[0], w).labels_)
    return {"setting": setting, "replicate": r, "estimate": result["estimate"],
            "intervals": result["intervals"], "replicates_sd": result["replicates_sd"],
            "nmi_a": float(np.mean(scores["a"]["nmi_weighted"])),
            "nmi_b": float(np.mean(scores["b"]["nmi_weighted"])),
            "arm_ari": float(agreement),
            "components": {arm: int(X.shape[1]) for arm, X in reps.items()}}


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> List[float]:
    from scipy.stats import beta

    low = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    high = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return [low, high]


def summarise(rows: List[dict]) -> dict:
    """Per setting and interval: how often each bound misses the truth (0 in the exact null, the
    mean estimate elsewhere), the mean width, and how often the lower bound is above 0 and H8
    would hold; with the setting's facts (NMI, components, the arms' agreement)."""
    from defect_clustering.analysis import h8

    out = {}
    for setting in SETTINGS:
        part = [r for r in rows if r["setting"] == setting]
        if not part:
            continue
        estimates = np.array([r["estimate"] for r in part])
        truth = 0.0 if setting == "exact_null" else float(estimates.mean())
        agreement = np.array([r["arm_ari"] for r in part])
        entry = {"datasets": len(part), "truth": truth, "estimate_mean": float(estimates.mean()),
                 "estimate_sd": float(estimates.std(ddof=1)) if len(part) > 1 else None,
                 "replicates_sd_mean": float(np.mean([r["replicates_sd"] for r in part])),
                 "nmi_a_mean": float(np.mean([r["nmi_a"] for r in part])),
                 "nmi_b_mean": float(np.mean([r["nmi_b"] for r in part])),
                 "components_mean": {arm: float(np.mean([r["components"][arm] for r in part]))
                                     for arm in ("a", "b")},
                 "arm_ari": {"mean": float(agreement.mean()), "min": float(agreement.min()),
                             "max": float(agreement.max())},
                 "intervals": {}}
        for method in h8.INTERVALS:
            lows = np.array([r["intervals"][method][0] for r in part])
            highs = np.array([r["intervals"][method][1] for r in part])
            n = len(part)
            above, below = int((lows > truth).sum()), int((highs < truth).sum())
            entry["intervals"][method] = {
                "lower_above_truth": above / n, "lower_above_truth_ci": clopper_pearson(above, n),
                "upper_below_truth": below / n, "upper_below_truth_ci": clopper_pearson(below, n),
                "width_mean": float(np.mean(highs - lows)),
                "lower_above_0": float(np.mean(lows > 0)),
                "holds": float(np.mean((lows > 0) & (estimates >= h8.MIN_GAIN)))}
        out[setting] = entry
    return out


def decide(summary: dict) -> dict:
    """The interval H8 uses, by the rule of the module's docstring."""
    from defect_clustering.analysis import h8

    passing, largest = {}, {}
    for method in h8.INTERVALS:
        ok, shares = True, []
        for setting in SETTINGS:
            if setting not in summary:
                ok = False
                continue
            n = summary[setting]["datasets"]
            limit = NOMINAL + 2 * math.sqrt(NOMINAL * (1 - NOMINAL) / n)
            stats = summary[setting]["intervals"][method]
            pair = (stats["lower_above_truth"], stats["upper_below_truth"])
            shares += pair
            ok = ok and max(pair) <= limit
        passing[method], largest[method] = ok, (max(shares) if shares else None)
    order = ("basic", "percentile", "bc")
    candidates = [m for m in order if passing.get(m)]
    chosen = min(candidates, key=lambda m: (largest[m], order.index(m))) if candidates else None
    return {"passing": passing, "largest_share": largest, "interval": chosen,
            "rule": "of the intervals that pass in every setting, the one whose largest share of "
                    "misses is the smallest, ties to basic then percentile; none: H8 does not run"}


def code_digests() -> Dict[str, str]:
    out = {}
    for name in CHECKED_CODE:
        with open(os.path.join(HERE, *name.split("/")), "rb") as fh:
            out[name] = hashlib.sha256(fh.read()).hexdigest()
    return out


def run(replicates: int, resamples: int, workers: int, seed: int = SEED) -> dict:
    from defect_clustering.analysis import h8

    before = code_digests()
    tasks = [(s, r, resamples, seed) for s in SETTINGS for r in range(replicates)]
    if workers > 1:
        import multiprocessing as mp

        with mp.get_context("spawn").Pool(workers) as pool:
            rows = pool.map(replicate, tasks, chunksize=1)
    else:
        rows = [replicate(t) for t in tasks]
    if code_digests() != before:
        raise RuntimeError("the checked code changed while the check ran: nothing is written")
    summary = summarise(rows)
    return {"check": "H8 unit bootstrap calibration on synthetic data", "seed": seed,
            "replicates": replicates, "resamples": resamples, "seeds_per_dataset": h8.N_SEEDS,
            "nominal": NOMINAL,
            "generator": {"dim_e": DIM_E, "dim_m": DIM_M, "spectrum_decay": SPECTRUM_DECAY,
                          "unit_sd": UNIT_SD, "image_sd": IMAGE_SD,
                          "morph_unit_sd": MORPH_UNIT_SD, "morph_tail_df": MORPH_TAIL_DF,
                          "morph_decay": MORPH_DECAY, "regimes": REGIMES,
                          "arms": {s: list(v) for s, v in ARMS.items()}},
            "summary": summary, "decision": decide(summary), "code": before, "rows": rows}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--replicates", type=int, default=200)
    parser.add_argument("--resamples", type=int, default=500)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", default=OUTPUT)
    args = parser.parse_args(argv)
    out = run(args.replicates, args.resamples, args.workers)
    with open(args.output, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, indent=1, allow_nan=False)
        fh.write("\n")
    print(json.dumps({k: out[k] for k in ("summary", "decision")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
