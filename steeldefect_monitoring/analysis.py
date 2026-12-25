"""The analyses of ``PROTOCOL_MONITORING.md``, on arrays the runner gives: no file is read here.

Drift (D1 to D4) works on embeddings of the non-test images, uncorrupted (``"identity"``) and
corrupted (``"<kind>:<amplitude>"``), row for row with a :class:`~.streams.Population` of their
near-duplicate units and classes, and on the coil of each pool image in each layout.

Novelty (H7) works on the DINOv2 embeddings of the pool (training) and of the A/B slice
(evaluation), their classes and their units. Each fold holds one class out: the head and the kNN
reference are fitted on the pool's images of the other classes, from the units that hold no image
of the held-out class; the A/B slice's images of the held-out class are the novel ones.
"""
from __future__ import annotations

from typing import Dict, List, Mapping, Sequence

import numpy as np

from steeldefect_monitoring import novelty, streams
from steeldefect_monitoring import protocol as P
from steeldefect_monitoring.drift import mmd_test

N_CLASSES = 6


def condition_key(kind: str, amplitude: float) -> str:
    return f"{kind}:{amplitude:g}"


def _rate(p_values: Sequence[float], alpha: float = P.ALPHA) -> dict:
    p = np.asarray(p_values, np.float64)
    alarms = int((p <= alpha).sum())
    rate = alarms / len(p)
    return {"streams": int(len(p)), "alarms": alarms, "rate": rate,
            "monte_carlo_se": float(np.sqrt(rate * (1 - rate) / len(p))),
            "p_values": [float(v) for v in p]}


def _test(reference, current, rng, reference_groups=None, current_groups=None) -> float:
    return mmd_test(reference, current, P.PERMUTATIONS, rng, reference_groups, current_groups,
                    P.MONITOR_BANDWIDTHS).p_value


# Drift ---------------------------------------------------------------------------------------

def d1_level(embeddings: Mapping[str, np.ndarray], population: streams.Population,
             streams_count: int = P.NULL_STREAMS) -> dict:
    """D1: the test's level on exchangeable cohorts (one image per unit, units at random)."""
    e = embeddings["identity"]
    p = []
    for s in range(streams_count):
        rng = np.random.default_rng([P.STREAM_SEED, 1, s])
        reference, current = streams.draw(population, P.REFERENCE_UNITS, P.CURRENT_UNITS, rng)
        p.append(_test(e[reference], e[current], rng))
    out = _rate(p)
    low, high = P.D1_BAND
    out.update({"band": [low, high], "passed": bool(low <= out["rate"] <= high)})
    return out


def d2_power(embeddings: Mapping[str, np.ndarray], population: streams.Population,
             streams_count: int = P.STREAMS_PER_CELL) -> dict:
    """D2: power on exchangeable cohorts. Each stream's cohorts are drawn once and scored at
    every amplitude (common random numbers): the corrupted current cohort against the
    uncorrupted reference; the class-prior drifts per class; the partial corruptions."""
    identity = embeddings["identity"]
    corruption = {condition_key(k, a): [] for k, amps in P.CORRUPTIONS.items() for a in amps}
    strongest = {kind: max(amps, key=_severity(kind)) for kind, amps in P.CORRUPTIONS.items()}
    partial = {k: [] for k in P.CORRUPTIONS}
    for s in range(streams_count):
        rng = np.random.default_rng([P.STREAM_SEED, 2, s])
        reference, current = streams.draw(population, P.REFERENCE_UNITS, P.CURRENT_UNITS, rng)
        for index, key in enumerate(corruption):
            test_rng = np.random.default_rng([P.STREAM_SEED, 3, s, index])
            corruption[key].append(_test(identity[reference], embeddings[key][current],
                                         test_rng))
        share = int(round(P.PARTIAL_SHARE * len(current)))
        for index, kind in enumerate(P.CORRUPTIONS):
            key = condition_key(kind, strongest[kind])
            mixed = identity[current].copy()
            mixed[:share] = embeddings[key][current[:share]]
            test_rng = np.random.default_rng([P.STREAM_SEED, 4, s, index])
            partial[kind].append(_test(identity[reference], mixed, test_rng))
    prior = {}
    for c_index, name in enumerate(P.PRIOR_CLASSES):
        for lam in P.PRIOR_LAMBDAS:
            p = []
            for s in range(streams_count):
                rng = np.random.default_rng([P.STREAM_SEED, 5, c_index, s])
                reference, current = streams.draw(population, P.REFERENCE_UNITS,
                                                  P.CURRENT_UNITS, rng, prior=(name, lam))
                p.append(_test(identity[reference], identity[current], rng))
            prior[f"{name}:{lam:g}"] = _rate(p)
    return {"corruption": {k: _rate(v) for k, v in corruption.items()},
            "class_prior": prior,
            "partial": {k: {**_rate(v), "share": P.PARTIAL_SHARE, "amplitude": strongest[k]}
                        for k, v in partial.items()}}


def _severity(kind: str):
    """A key that orders a kind's amplitudes from the mildest to the strongest corruption."""
    return (lambda a: -a) if kind == "contrast" else (lambda a: a)


def d3_coil_nulls(embeddings: Mapping[str, np.ndarray], unit_of: np.ndarray,
                  coil_of_by_layout: Mapping[float, np.ndarray], rows: np.ndarray,
                  streams_count: int = P.COIL_NULL_STREAMS) -> dict:
    """D3: false alarms when cohorts are windows of whole coils, drawn at random from the same
    layout (no drift): the test image by image on every image, image by image on one image per
    near-duplicate unit, and with whole coils permuted."""
    e = embeddings["identity"]
    out = {}
    for l_index, alpha in enumerate(P.LAYOUTS):
        coil_of = coil_of_by_layout[alpha]
        p = {"images": [], "one_image_per_unit": [], "coils_permuted": []}
        sizes = []
        for s in range(streams_count):
            rng = np.random.default_rng([P.STREAM_SEED, 6, l_index, s])
            reference, current, ref_coils, cur_coils = streams.draw_coils(
                coil_of, rows, P.REFERENCE_COILS, P.CURRENT_COILS, rng)
            sizes.append((len(reference), len(current)))
            p["images"].append(_test(e[reference], e[current], rng))
            r1 = streams.one_per_unit(reference, unit_of, rng)
            c1 = streams.one_per_unit(current, unit_of, rng)
            p["one_image_per_unit"].append(_test(e[r1], e[c1], rng))
            p["coils_permuted"].append(_test(e[reference], e[current], rng, ref_coils,
                                             cur_coils))
        sizes = np.asarray(sizes)
        monitors = {k: _rate(v) for k, v in p.items()}
        low, high = P.D3_BAND
        coil_rate = monitors["coils_permuted"]["rate"]
        out[f"{alpha:g}"] = {
            "monitors": monitors, "band": [low, high],
            "coils_permuted_in_band": bool(low <= coil_rate <= high),
            "images_above_band": bool(monitors["images"]["rate"] > high),
            "one_image_per_unit_above_band": bool(monitors["one_image_per_unit"]["rate"] > high),
            "images_per_window_mean": [float(sizes[:, 0].mean()), float(sizes[:, 1].mean())]}
    return out


def d1_coil_level(d3: Mapping[str, dict]) -> dict:
    """D1's second part: the coil-permuted monitor's alarms pooled over D3's layouts, against
    the band of an exact test over as many streams."""
    alarms = sum(v["monitors"]["coils_permuted"]["alarms"] for v in d3.values())
    total = sum(v["monitors"]["coils_permuted"]["streams"] for v in d3.values())
    rate = alarms / total
    low, high = P.D1_COIL_BAND
    return {"streams": int(total), "alarms": int(alarms), "rate": rate, "band": [low, high],
            "passed": bool(low <= rate <= high)}


def d4_coil_power(embeddings: Mapping[str, np.ndarray], coil_of: np.ndarray, rows: np.ndarray,
                  streams_count: int = P.COIL_STREAMS_PER_CELL) -> dict:
    """D4: power of the coil-permutation monitor on windows of whole coils, every image of the
    current coils corrupted; each stream's windows are drawn once (common random numbers)."""
    identity = embeddings["identity"]
    keys = [condition_key(k, a) for k, amps in P.CORRUPTIONS.items() for a in amps]
    p = {key: [] for key in keys}
    for s in range(streams_count):
        rng = np.random.default_rng([P.STREAM_SEED, 7, s])
        reference, current, ref_coils, cur_coils = streams.draw_coils(
            coil_of, rows, P.REFERENCE_COILS, P.CURRENT_COILS, rng)
        for index, key in enumerate(keys):
            test_rng = np.random.default_rng([P.STREAM_SEED, 8, s, index])
            p[key].append(_test(identity[reference], embeddings[key][current], test_rng,
                                ref_coils, cur_coils))
    return {key: _rate(v) for key, v in p.items()}


# Novelty -------------------------------------------------------------------------------------

def training_rows(classes: np.ndarray, units: np.ndarray, held_out: int) -> np.ndarray:
    """The pool rows a fold trains on: of a known class, in a unit that holds no image of the
    held-out class (one pool unit holds two classes)."""
    classes, units = np.asarray(classes), np.asarray(units)
    tainted = np.unique(units[classes == held_out])
    return np.flatnonzero((classes != held_out) & ~np.isin(units, tainted))


def fit_head(x: np.ndarray, y: np.ndarray):
    """A PerceptionHead over the six classes (C = 1, temperature by 5-fold cross-validation)."""
    from steeldefect_perception.head import PerceptionHead

    return PerceptionHead(N_CLASSES, "dinov2-embedding").fit(x, y)


def logits(head, x: np.ndarray) -> np.ndarray:
    from steeldefect_perception.protocol import class_logits

    return class_logits(head.pipeline, np.asarray(x, np.float64), N_CLASSES)


def pilot(x: np.ndarray, y: np.ndarray, units: np.ndarray) -> dict:
    """The choice of k on the pool alone. Per fold and split, the fold's training units are
    split 80/20; kNN (each k of K_GRID) and MSP at T = 1 score the held-out class's pool images
    (novel) against the 20% (known). k = the largest mean kNN AUROC over folds and splits, the
    smallest k on a tie."""
    knn_auroc = {k: [] for k in P.K_GRID}
    msp_auroc = []
    per_fold = []
    for held_out in range(N_CLASSES):
        train = training_rows(y, units, held_out)
        novel = np.flatnonzero(y == held_out)
        fold = {"held_out": held_out, "knn": {k: [] for k in P.K_GRID}, "msp": []}
        for split in range(P.PILOT_SPLITS):
            rng = np.random.default_rng([P.PILOT_SEED, held_out, split])
            pool_units = np.unique(units[train])
            chosen = rng.permutation(pool_units)[:int(round(P.PILOT_TRAIN_SHARE
                                                             * len(pool_units)))]
            fit_rows = train[np.isin(units[train], chosen)]
            known = train[~np.isin(units[train], chosen)]
            head = fit_head(x[fit_rows], y[fit_rows])
            score = novelty.msp_from_logits(logits(head, x[np.r_[novel, known]]), 1.0)
            value = novelty.auroc(score[:len(novel)], score[len(novel):])
            msp_auroc.append(value)
            fold["msp"].append(value)
            for k in P.K_GRID:
                distances = novelty.knn(x[fit_rows], x[np.r_[novel, known]], k)
                value = novelty.auroc(distances[:len(novel)], distances[len(novel):])
                knn_auroc[k].append(value)
                fold["knn"][k].append(value)
        per_fold.append({"held_out": held_out,
                         "knn_mean": {str(k): float(np.mean(v)) for k, v in fold["knn"].items()},
                         "msp_mean": float(np.mean(fold["msp"]))})
    means = {k: float(np.mean(v)) for k, v in knn_auroc.items()}
    best = max(means.values())
    k_star = min(k for k, v in means.items() if v == best)
    msp_mean = float(np.mean(msp_auroc))
    return {"k": int(k_star), "knn_auroc_mean": {str(k): v for k, v in means.items()},
            "msp_auroc_mean": msp_mean,
            "delta_by_k": {str(k): v - msp_mean for k, v in means.items()},
            "expected_delta": float(means[k_star] - msp_mean),
            "expected_delta_note": "the gain at the k the pilot selected, on the data that "
                                   "selected it: optimistic",
            "per_fold": per_fold}


def fold_scores(x_pool: np.ndarray, y_pool: np.ndarray, u_pool: np.ndarray, x_ab: np.ndarray,
                k_star: int) -> List[dict]:
    """Per fold, every score of the A/B slice's images (higher = more novel)."""
    out = []
    for held_out in range(N_CLASSES):
        train = training_rows(y_pool, u_pool, held_out)
        head = fit_head(x_pool[train], y_pool[train])
        z = logits(head, x_ab)
        rng = np.random.default_rng([P.PILOT_SEED, 99, held_out])
        reference = streams.one_per_unit(train, u_pool, rng)
        scores = {"knn": novelty.knn(x_pool[train], x_ab, k_star),
                  "msp": novelty.msp_from_logits(z, 1.0),
                  "msp_cv_temperature": novelty.msp_from_logits(z, head.temperature),
                  "mahalanobis": novelty.mahalanobis(x_pool[train], y_pool[train], x_ab),
                  "knn_one_image_per_unit": novelty.knn(x_pool[reference], x_ab,
                                                        min(k_star, len(reference)))}
        for k in P.K_GRID:
            scores[f"knn_k{k}"] = novelty.knn(x_pool[train], x_ab, k)
        out.append({"held_out": held_out, "training_images": int(len(train)),
                    "cv_temperature": float(head.temperature), "scores": scores})
    return out


def _fold_measures(scores: Mapping[str, np.ndarray], y_ab: np.ndarray, held_out: int,
                   weights: np.ndarray) -> dict:
    novel, known = y_ab == held_out, y_ab != held_out
    out = {}
    for name, s in scores.items():
        out[name] = {"auroc": novelty.auroc(s[novel], s[known]),
                     "auroc_unit_weighted": novelty.weighted_auroc(s[novel], s[known],
                                                                   weights[novel],
                                                                   weights[known]),
                     "fpr_at_95_tpr": novelty.fpr_at_tpr(s[novel], s[known])}
    ties = {name: int(len(s) - len(np.unique(s))) for name, s in scores.items()}
    return {"measures": out, "tied_scores": ties, "novel_images": int(novel.sum()),
            "known_images": int(known.sum())}


def h7(folds: List[dict], y_ab: np.ndarray, u_ab: np.ndarray,
       bootstrap: int = P.BOOTSTRAP_B) -> dict:
    """H7: the mean over folds of AUROC(kNN) - AUROC(MSP at T = 1), with a percentile interval
    from a bootstrap over the A/B slice's units (all images of a drawn unit; one resample for
    every fold and score; a resample without a novel or a known image in some fold is drawn
    again, and counted)."""
    y_ab, u_ab = np.asarray(y_ab), np.asarray(u_ab)
    units, inverse = np.unique(u_ab, return_inverse=True)
    sizes = np.bincount(inverse)
    weights = 1.0 / sizes[inverse]
    per_fold = [_fold_measures(f["scores"], y_ab, f["held_out"], weights) for f in folds]
    deltas = np.array([f["measures"]["knn"]["auroc"] - f["measures"]["msp"]["auroc"]
                       for f in per_fold])
    rng = np.random.default_rng(P.BOOTSTRAP_SEED)
    boot = np.empty((bootstrap, len(folds)))
    redrawn = 0
    for b in range(bootstrap):
        while True:          # a resample must hold novel and known images in every fold
            counts = np.bincount(rng.integers(len(units), size=len(units)),
                                 minlength=len(units))
            w = counts[inverse].astype(np.float64)
            if all(0 < w[y_ab == f["held_out"]].sum() < w.sum() for f in folds):
                break
            redrawn += 1
        for j, f in enumerate(folds):
            novel, known = y_ab == f["held_out"], y_ab != f["held_out"]
            knn_s, msp_s = f["scores"]["knn"], f["scores"]["msp"]
            boot[b, j] = (novelty.weighted_auroc(knn_s[novel], knn_s[known], w[novel], w[known])
                          - novelty.weighted_auroc(msp_s[novel], msp_s[known], w[novel],
                                                   w[known]))
    mean_boot = boot.mean(axis=1)
    q = [P.H7_ALPHA / 2, 1 - P.H7_ALPHA / 2]
    low, high = np.quantile(mean_boot, q, method="weibull")
    estimate = float(deltas.mean())
    reading = "holds" if low > 0 else "MSP better" if high < 0 else "not shown"
    fold_ci = np.quantile(boot, q, axis=0, method="weibull")
    for j, f in enumerate(per_fold):
        f["delta"] = float(deltas[j])
        f["delta_ci"] = [float(fold_ci[0, j]), float(fold_ci[1, j])]
        f["held_out"] = int(folds[j]["held_out"])
        f["cv_temperature"] = folds[j]["cv_temperature"]
        f["training_images"] = folds[j]["training_images"]
    return {"estimate": estimate, "ci_low": float(low), "ci_high": float(high),
            "reading": reading, "folds_with_positive_delta": int((deltas > 0).sum()),
            "bootstrap": {"B": bootstrap, "seed": P.BOOTSTRAP_SEED, "units": int(len(units)),
                          "quantile_method": "weibull", "resamples_redrawn": redrawn},
            "per_fold": per_fold}


def budgets(x_pool: np.ndarray, y_pool: np.ndarray, u_pool: np.ndarray, x_ab: np.ndarray,
            y_ab: np.ndarray, k_star: int) -> Dict[str, dict]:
    """Exploratory: heads and kNN references of 17 and 50 labeled pool images (one image per
    unit, every known class present), as the loop's heads are; AUROC of kNN and MSP at T = 1."""
    out = {}
    for budget in P.EXPLORATORY_BUDGETS:
        knn_values, msp_values = [], []
        for held_out in range(N_CLASSES):
            train = training_rows(y_pool, u_pool, held_out)
            novel, known = y_ab == held_out, y_ab != held_out
            for draw in range(P.EXPLORATORY_DRAWS):
                rng = np.random.default_rng([P.BUDGET_SEED, budget, held_out, draw])
                for _ in range(100):
                    rows = streams.one_per_unit(train, u_pool, rng)
                    labeled = rng.permutation(rows)[:budget]
                    if len(np.unique(y_pool[labeled])) == N_CLASSES - 1:
                        break
                else:
                    raise RuntimeError("no labeled set holds every known class")
                head = fit_head(x_pool[labeled], y_pool[labeled])
                msp_s = novelty.msp_from_logits(logits(head, x_ab), 1.0)
                knn_s = novelty.knn(x_pool[labeled], x_ab, min(k_star, budget))
                knn_values.append(novelty.auroc(knn_s[novel], knn_s[known]))
                msp_values.append(novelty.auroc(msp_s[novel], msp_s[known]))
        out[str(budget)] = {"knn_auroc_mean": float(np.mean(knn_values)),
                            "msp_auroc_mean": float(np.mean(msp_values)),
                            "draws": P.EXPLORATORY_DRAWS, "folds": N_CLASSES,
                            "k": int(min(k_star, budget))}
    return out
