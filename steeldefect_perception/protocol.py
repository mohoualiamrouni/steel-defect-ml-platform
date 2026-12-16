"""The pre-registered analysis of ``PROTOCOL.md``: the NEU-DET split, the labeled sets, the
head, the metrics and their intervals.

Everything here works on embeddings and labels as arrays. It never sees an image or a
backbone, so the same code analyses any pair of embeddings, and its tests run without
NEU-DET.
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Sequence

import numpy as np

SPLIT_SEED = 2026
#: Images per class in each subset: 180 / 60 / 60 of NEU-DET's 300.
PER_CLASS = {"pool": 180, "validation": 60, "test": 60}
N_LABELED, N_DRAWS = 50, 20
BOOTSTRAP_B, BOOTSTRAP_SEED = 2000, 2026
HEAD_C = 1.0
ECE_BINS = 15
TEMPERATURE_FOLDS = 5
#: Fewer usable out-of-fold images than this, and the temperature stays 1.
MIN_TEMPERATURE_IMAGES = 10


def neu_split(labels: Sequence[int], seed: int = SPLIT_SEED,
              per_class: Mapping[str, int] = PER_CLASS) -> Dict[str, np.ndarray]:
    """The indices of the pool, validation and test images.

    Each class's images, in the order given, are permuted and cut into the counts of
    ``per_class``. The classes are taken in sorted order, so that the split depends only on
    the labels and the seed.
    """
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    out: Dict[str, List[int]] = {name: [] for name in per_class}
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        if len(idx) != sum(per_class.values()):
            raise ValueError(f"class {c} has {len(idx)} images, not {sum(per_class.values())}")
        permuted = idx[rng.permutation(len(idx))]
        start = 0
        for name, n in per_class.items():
            out[name].extend(permuted[start:start + n].tolist())
            start += n
    return {name: np.sort(np.asarray(v, dtype=int)) for name, v in out.items()}


def labeled_draws(pool: Sequence[int], n: int = N_LABELED,
                  n_draws: int = N_DRAWS) -> List[np.ndarray]:
    """``n_draws`` simple random samples of ``n`` pool images, draw ``d`` with seed ``d``."""
    pool = np.asarray(pool)
    return [np.sort(np.random.default_rng(d).choice(pool, size=n, replace=False))
            for d in range(n_draws)]


def fit_head(X: np.ndarray, y: np.ndarray, C: float = HEAD_C):
    """The head: StandardScaler, then a multinomial logistic regression (lbfgs)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000)).fit(X, y)


def class_logits(head, X: np.ndarray, n_classes: int) -> np.ndarray:
    """The head's logits over classes 0..n_classes-1; -inf for a class it never saw."""
    raw = np.asarray(head.decision_function(X), dtype=float)
    seen = np.asarray(head.classes_, dtype=int)
    if raw.ndim == 1:                     # two classes seen: P(second) = sigmoid(raw)
        raw = np.column_stack([np.zeros_like(raw), raw])
    logits = np.full((len(X), n_classes), -np.inf)
    logits[:, seen] = raw
    return logits


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = logits / temperature
    z = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(z)                         # exp(-inf) = 0: an unseen class has probability 0
    return e / e.sum(axis=1, keepdims=True)


def macro_f1_rows(pred: np.ndarray, y: np.ndarray, n_classes: int) -> np.ndarray:
    """Macro-F1 of each row of ``pred`` (shape D x N) against ``y`` (N): the mean over all
    ``n_classes`` classes of 2 TP / (2 TP + FP + FN), 0 where that is 0 / 0 (scikit-learn's
    ``f1_score(average="macro", labels=range(n_classes), zero_division=0)``)."""
    pred = np.atleast_2d(np.asarray(pred))
    y = np.asarray(y)
    f1 = np.zeros((pred.shape[0], n_classes))
    for k in range(n_classes):
        p, t = pred == k, (y == k)[None, :]
        tp = (p & t).sum(axis=1)
        denominator = 2 * tp + (p & ~t).sum(axis=1) + (~p & t).sum(axis=1)
        f1[:, k] = np.where(denominator > 0, 2 * tp / np.maximum(denominator, 1), 0.0)
    return f1.mean(axis=1)


def two_way_bootstrap(pred_a: np.ndarray, pred_b: np.ndarray, y: np.ndarray, n_classes: int,
                      B: int = BOOTSTRAP_B, seed: int = BOOTSTRAP_SEED,
                      alpha: float = 0.05) -> Dict[str, Any]:
    """Δ̄, the mean over labeled sets of macro-F1(A) − macro-F1(B), and its interval.

    ``pred_a`` and ``pred_b`` are D x N: the predictions of each embedding's head for D
    labeled sets and N test images. Each replicate resamples the sets and the images with
    replacement; the bounds are the (B + 1)p-th of the B replicates ("weibull").
    """
    pred_a, pred_b, y = np.asarray(pred_a), np.asarray(pred_b), np.asarray(y)
    if pred_a.shape != pred_b.shape or pred_a.shape[1] != len(y):
        raise ValueError(f"predictions {pred_a.shape} and {pred_b.shape} for {len(y)} images")
    D, N = pred_a.shape
    delta = macro_f1_rows(pred_a, y, n_classes) - macro_f1_rows(pred_b, y, n_classes)
    rng = np.random.default_rng(seed)
    replicates = np.empty(B)
    for b in range(B):
        rows, cols = rng.integers(0, D, D), rng.integers(0, N, N)
        replicates[b] = np.mean(macro_f1_rows(pred_a[rows][:, cols], y[cols], n_classes)
                                - macro_f1_rows(pred_b[rows][:, cols], y[cols], n_classes))
    low, high = np.quantile(replicates, [alpha / 2, 1 - alpha / 2], method="weibull")
    return {"estimate": float(delta.mean()), "ci_low": float(low), "ci_high": float(high),
            "per_set": delta.tolist(), "B": B, "seed": seed, "alpha": alpha}


def mcnemar_exact(correct_a: np.ndarray, correct_b: np.ndarray) -> Dict[str, Any]:
    """The exact McNemar test: the images that one classifies right and the other wrong."""
    from scipy.stats import binomtest

    correct_a, correct_b = np.asarray(correct_a, bool), np.asarray(correct_b, bool)
    only_a, only_b = int((correct_a & ~correct_b).sum()), int((~correct_a & correct_b).sum())
    n = only_a + only_b
    p = 1.0 if n == 0 else float(binomtest(only_a, n, 0.5).pvalue)
    return {"only_a": only_a, "only_b": only_b, "p_value": p}


def expected_calibration_error(probs: np.ndarray, y: np.ndarray, n_bins: int = ECE_BINS) -> float:
    """ECE over ``n_bins`` equal-width bins of the top probability: the weighted mean gap
    between each bin's accuracy and its mean top probability."""
    probs, y = np.asarray(probs), np.asarray(y)
    top = probs.max(axis=1)
    right = probs.argmax(axis=1) == y
    bins = np.minimum((top * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for k in range(n_bins):
        inside = bins == k
        if inside.any():
            ece += inside.mean() * abs(right[inside].mean() - top[inside].mean())
    return float(ece)


def two_way_bootstrap_ece(probs: np.ndarray, y: np.ndarray, n_bins: int = ECE_BINS,
                          B: int = BOOTSTRAP_B, seed: int = BOOTSTRAP_SEED,
                          alpha: float = 0.05) -> Dict[str, Any]:
    """The mean ECE over labeled sets and its two-way interval; ``probs`` is D x N x K.

    The ECE of a finite sample is biased upward (each bin's gap adds its noise), and the
    resampled ECEs more so: their percentile interval can leave the estimate out. The
    interval is therefore the basic one, 2 estimate - q, with q the (B + 1)p-th replicates,
    as for the NMI gain of P2.
    """
    probs, y = np.asarray(probs), np.asarray(y)
    D, N = probs.shape[:2]
    rng = np.random.default_rng(seed)
    replicates = np.empty(B)
    for b in range(B):
        rows, cols = rng.integers(0, D, D), rng.integers(0, N, N)
        replicates[b] = np.mean([expected_calibration_error(probs[r][cols], y[cols], n_bins)
                                 for r in rows])
    q_low, q_high = np.quantile(replicates, [alpha / 2, 1 - alpha / 2], method="weibull")
    estimate = float(np.mean([expected_calibration_error(probs[d], y, n_bins) for d in range(D)]))
    return {"estimate": estimate, "ci_low": float(2 * estimate - q_high),
            "ci_high": float(2 * estimate - q_low), "replicates_mean": float(replicates.mean()),
            "B": B, "seed": seed, "alpha": alpha}


def brier_score(probs: np.ndarray, y: np.ndarray) -> float:
    """The multiclass Brier score: the mean over images of the squared distance between the
    probabilities and the one-hot label."""
    probs, y = np.asarray(probs), np.asarray(y)
    onehot = np.zeros_like(probs)
    onehot[np.arange(len(y)), y] = 1.0
    return float(((probs - onehot) ** 2).sum(axis=1).mean())


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """The temperature that minimises the negative log-likelihood of ``logits`` (searched on
    log T in [log 0.05, log 20])."""
    from scipy.optimize import minimize_scalar

    logits, y = np.asarray(logits), np.asarray(y)

    def nll(log_t: float) -> float:
        probs = softmax(logits, float(np.exp(log_t)))
        return float(-np.mean(np.log(np.clip(probs[np.arange(len(y)), y], 1e-300, None))))

    found = minimize_scalar(nll, bounds=(np.log(0.05), np.log(20.0)), method="bounded")
    return float(np.exp(found.x))


def cross_validated_temperature(X: np.ndarray, y: np.ndarray, n_classes: int,
                                folds: int = TEMPERATURE_FOLDS, seed: int = 0) -> float:
    """The temperature fitted on out-of-fold logits within the labeled images.

    An image whose class is absent from its training fold is left out: its logit for that
    class does not exist. With fewer than :data:`MIN_TEMPERATURE_IMAGES` usable images the
    temperature is 1.
    """
    from sklearn.model_selection import KFold

    X, y = np.asarray(X), np.asarray(y)
    oof, kept = [], []
    for train, held in KFold(folds, shuffle=True, random_state=seed).split(X):
        if len(np.unique(y[train])) < 2:
            continue
        head = fit_head(X[train], y[train])
        logits = class_logits(head, X[held], n_classes)
        usable = np.isin(y[held], head.classes_)
        oof.append(logits[usable])
        kept.append(y[held][usable])
    if not kept or sum(len(k) for k in kept) < MIN_TEMPERATURE_IMAGES:
        return 1.0
    return fit_temperature(np.vstack(oof), np.concatenate(kept))


def evaluate(embeddings: Mapping[str, np.ndarray], y: np.ndarray, split: Mapping[str, np.ndarray],
             draws: Sequence[np.ndarray], n_classes: int, primary: Sequence[str]) -> Dict[str, Any]:
    """The protocol's analyses on ``embeddings`` (name -> N x d array, rows in the order of
    ``y``): per embedding and labeled set, the head's test predictions, macro-F1 and
    calibration; then the primary comparison ``primary = (A, B)`` and the McNemar counts."""
    y = np.asarray(y)
    test = np.asarray(split["test"])
    y_test = y[test]
    per: Dict[str, Dict[str, Any]] = {}
    for name, X in embeddings.items():
        X = np.asarray(X, dtype=np.float64)
        preds, scaled_probs, ece_raw, ece_t, brier_raw, brier_t, temps = [], [], [], [], [], [], []
        for d, labeled in enumerate(draws):
            head = fit_head(X[labeled], y[labeled])
            logits = class_logits(head, X[test], n_classes)
            temperature = cross_validated_temperature(X[labeled], y[labeled], n_classes, seed=d)
            raw, scaled = softmax(logits), softmax(logits, temperature)
            preds.append(raw.argmax(axis=1))
            scaled_probs.append(scaled)
            ece_raw.append(expected_calibration_error(raw, y_test))
            ece_t.append(expected_calibration_error(scaled, y_test))
            brier_raw.append(brier_score(raw, y_test))
            brier_t.append(brier_score(scaled, y_test))
            temps.append(temperature)
        preds = np.vstack(preds)
        f1 = macro_f1_rows(preds, y_test, n_classes)
        calibration = two_way_bootstrap_ece(np.stack(scaled_probs), y_test)
        per[name] = {"predictions": preds, "macro_f1": f1.tolist(),
                     "ece_scaled_interval": calibration,
                     "ece_target_met": calibration["estimate"] < 0.05,
                     "macro_f1_mean": float(f1.mean()), "temperature": temps,
                     "ece": ece_raw, "ece_mean": float(np.mean(ece_raw)),
                     "ece_scaled": ece_t, "ece_scaled_mean": float(np.mean(ece_t)),
                     "brier": brier_raw, "brier_mean": float(np.mean(brier_raw)),
                     "brier_scaled": brier_t, "brier_scaled_mean": float(np.mean(brier_t))}
    a, b = primary
    comparison = two_way_bootstrap(per[a]["predictions"], per[b]["predictions"], y_test,
                                   n_classes)
    tests = [mcnemar_exact(per[a]["predictions"][d] == y_test,
                           per[b]["predictions"][d] == y_test) for d in range(len(draws))]
    return {
        "per_embedding": {name: {k: v for k, v in r.items() if k != "predictions"}
                          for name, r in per.items()},
        "primary": {"a": a, "b": b, **comparison,
                    "passed": comparison["ci_low"] > 0.0},
        "mcnemar": {"per_set": tests,
                    "sets_favouring_a": sum(t["p_value"] < 0.05 and t["only_a"] > t["only_b"]
                                            for t in tests),
                    "sets_favouring_b": sum(t["p_value"] < 0.05 and t["only_b"] > t["only_a"]
                                            for t in tests)},
        "predictions": {name: r["predictions"] for name, r in per.items()},
    }
