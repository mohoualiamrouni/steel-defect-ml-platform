"""H8: in DINOv2's space, do the morphology descriptors make k-means regroup NEU-DET's defects
better? The statistics of ``defect_clustering/PROTOCOL_H8.md``.

Two representations built by one function, :func:`defect_clustering.features.feature_fusion.fuse_features`,
each kept to 95% of its variance: DINOv2 alone, and DINOv2 with the 48 morphology descriptors.
They differ only by the descriptors. k-means (k = 6, ten restarts) is fitted with 20 seeds, and
each partition is scored against the classes by an NMI that weights every near-duplicate unit
equally: each image of a unit of s images weighs 1 / s. A unit drawn twice by the bootstrap then
weighs 2, and the statistic is not dominated by the few large units (one holds 107 images).

The interval comes from a bootstrap that draws whole units with replacement, refits every
k-means with one seed per resample (the same seed for every representation) and takes
quantiles of the resampled gains at (B + 1) p ("weibull"): the percentile, basic or
bias-corrected interval, whichever the pre-run calibration (``h8_check``) chooses; the runner
holds the choice. The representations' transforms are fitted once on all the images and kept:
the interval is conditional on them.
"""
from __future__ import annotations

import math
from statistics import NormalDist
from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np

#: The design of H8, fixed with the protocol.
K = 6
N_SEEDS = 20
RANDOM_STATE = 42
N_INIT = 10
PCA_VARIANCE = 0.95
B = 2000
ALPHA = 0.05
MIN_GAIN = 0.03
BASELINE, COMPARED = "dinov2_95", "fusion_95"
#: The intervals the calibration compares; it picks one before the run.
INTERVALS = ("percentile", "basic", "bc")

#: The readings, decided on the unrounded estimate and bounds.
HOLDS = "H8 holds: the lower bound is above 0 and the estimated gain is 0.03 or more"
BELOW = "a gain below the threshold: the lower bound is above 0, the estimated gain below 0.03"
LOWERS = "the fusion lowers the NMI: the upper bound is below 0"
EXCLUDED = "a gain of 0.03 is excluded: the upper bound is below 0.03"
INCONCLUSIVE = "inconclusive: the interval holds 0 and 0.03"
VOID = "void: a non-finite estimate or bound"
READINGS = (HOLDS, BELOW, LOWERS, EXCLUDED, INCONCLUSIVE, VOID)


def reading(delta: float, low: float, high: float, min_gain: float = MIN_GAIN) -> str:
    """H8's reading of the unrounded gain and bounds."""
    if not all(math.isfinite(v) for v in (delta, low, high)):
        return VOID
    if low > 0 and delta >= min_gain:
        return HOLDS
    if low > 0:
        return BELOW
    if high < 0:
        return LOWERS
    if high < min_gain:
        return EXCLUDED
    return INCONCLUSIVE


def unit_weights(units: Sequence[np.ndarray], n: int) -> np.ndarray:
    """Each image's weight, 1 / the size of its unit (``units``: the positions of each unit's
    images, a partition of range(n))."""
    w = np.full(n, np.nan)
    for members in units:
        w[members] = 1.0 / len(members)
    if np.isnan(w).any():
        raise ValueError("the units do not cover every image")
    return w


def weighted_nmi(labels_true: np.ndarray, labels_pred: np.ndarray,
                 weights: Optional[np.ndarray] = None) -> float:
    """The NMI (arithmetic normalisation, as scikit-learn's default) of the contingency table
    whose cells sum the rows' weights. With weights of 1 it is scikit-learn's NMI."""
    labels_true, labels_pred = np.asarray(labels_true), np.asarray(labels_pred)
    w = np.ones(len(labels_true)) if weights is None else np.asarray(weights, np.float64)
    if not (len(labels_true) == len(labels_pred) == len(w)) or (w < 0).any():
        raise ValueError("one non-negative weight per row is needed")
    classes, ci = np.unique(labels_true, return_inverse=True)
    clusters, ki = np.unique(labels_pred, return_inverse=True)
    if classes.size == clusters.size == 1 or classes.size == clusters.size == 0:
        return 1.0
    table = np.zeros((classes.size, clusters.size))
    np.add.at(table, (ci, ki), w)
    total = table.sum()
    p = table / total
    a, b = p.sum(axis=1), p.sum(axis=0)
    nz = p > 0
    mi = float(np.sum(p[nz] * (np.log(p[nz]) - np.log(np.outer(a, b)[nz]))))
    if mi <= 0:
        return 0.0
    h_true = -float(np.sum(a[a > 0] * np.log(a[a > 0])))
    h_pred = -float(np.sum(b[b > 0] * np.log(b[b > 0])))
    return float(mi / ((h_true + h_pred) / 2.0))


def kmeans_fit(X: np.ndarray, seed: int, sample_weight: Optional[np.ndarray] = None,
               k: int = K):
    """k-means with ``N_INIT`` restarts on float32 rows (as H2's clusterings)."""
    from sklearn.cluster import KMeans

    X = np.ascontiguousarray(X, dtype=np.float32)
    return KMeans(n_clusters=k, random_state=seed, n_init=N_INIT).fit(X, sample_weight=sample_weight)


def build_representations(dinov2: np.ndarray, morph: np.ndarray,
                          effnet: Optional[np.ndarray] = None) -> Dict[str, dict]:
    """Every representation of the protocol, with its facts: ``{name: {"X", "n_components",
    "explained_variance", "solver"}}``. The primary pair and the secondary arms at 95% come from
    ``fuse_features``; the arms at 50 components are H2's exact path (a randomized SVD's
    ``fit_transform``), kept for continuity with H2."""
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    from defect_clustering.features.feature_fusion import fuse_features

    def fused(cnn, seg):
        X, info = fuse_features(cnn, seg, method="cnn_only" if seg is None else "concat_scale",
                                pca_components=None, pca_variance=PCA_VARIANCE,
                                cnn_weight=1.0, seg_weight=1.0, random_state=RANDOM_STATE)
        pca = info["pca"]
        return {"X": np.ascontiguousarray(X, dtype=np.float32), "n_components": int(X.shape[1]),
                "explained_variance": float(info["pca_variance_explained"]),
                "solver": str(pca._fit_svd_solver)}

    def h2_pca50(cnn):
        pca = PCA(n_components=50, random_state=RANDOM_STATE)
        X = pca.fit_transform(StandardScaler().fit_transform(cnn))
        return {"X": np.ascontiguousarray(X, dtype=np.float32), "n_components": 50,
                "explained_variance": float(np.sum(pca.explained_variance_ratio_)),
                "solver": str(pca._fit_svd_solver)}

    reps = {"dinov2_95": fused(dinov2, None), "fusion_95": fused(dinov2, morph),
            "dinov2_pca50_h2": h2_pca50(dinov2)}
    if effnet is not None:
        reps["effnet_95"] = fused(effnet, None)
        reps["effnet_pca50_h2"] = h2_pca50(effnet)
        reps["effnet_fusion_95"] = fused(effnet, morph)
    return reps


def seed_scores(X: np.ndarray, y: np.ndarray, weights: np.ndarray,
                seeds: Sequence[int]) -> dict:
    """Per seed: the unit-weighted NMI, the image-level NMI, the ARI and the inertia."""
    from sklearn.metrics import adjusted_rand_score

    out = {"nmi_weighted": [], "nmi_images": [], "ari": [], "inertia": []}
    for s in seeds:
        fit = kmeans_fit(X, s, weights)
        out["nmi_weighted"].append(weighted_nmi(y, fit.labels_, weights))
        out["nmi_images"].append(weighted_nmi(y, fit.labels_))
        out["ari"].append(float(adjusted_rand_score(y, fit.labels_)))
        out["inertia"].append(float(fit.inertia_))
    return out


def resample_units(n_units: int, B_: int, random_state: int = RANDOM_STATE):
    """The draws of the unit bootstrap: from ``SeedSequence(random_state).spawn(2)[1]``, per
    resample the unit indices (``integers(0, U, U)``), then the k-means seed shared by every
    representation (``integers(0, 2**31 - 1)``), as ``compare_representations`` draws."""
    rng = np.random.default_rng(np.random.SeedSequence(random_state).spawn(2)[1])
    for _ in range(B_):
        picked = rng.integers(0, n_units, n_units)
        seed = int(rng.integers(0, 2**31 - 1))
        yield picked, seed


def unit_bootstrap(reps: Mapping[str, np.ndarray], y: np.ndarray, units: Sequence[np.ndarray],
                   arms: Sequence[str], B_: int = B, random_state: int = RANDOM_STATE,
                   weighted: bool = True) -> dict:
    """The NMI of every arm in each of ``B_`` unit resamples: the images of the units drawn, in
    the order drawn, each unit's images ascending; with ``weighted``, each image weighs 1 / its
    unit's size (a unit drawn twice weighs 2), else 1 and k-means takes no weight."""
    nmi = np.empty((B_, len(arms)))
    rows_per_resample = np.empty(B_, dtype=int)
    for b, (picked, seed) in enumerate(resample_units(len(units), B_, random_state)):
        rows = np.concatenate([units[k] for k in picked])
        w = (np.concatenate([np.full(len(units[k]), 1.0 / len(units[k])) for k in picked])
             if weighted else None)
        rows_per_resample[b] = len(rows)
        for j, arm in enumerate(arms):
            labels = kmeans_fit(reps[arm][rows], seed, w).labels_
            nmi[b, j] = weighted_nmi(y[rows], labels, w)
    return {"arms": list(arms), "nmi": nmi, "rows": rows_per_resample}


def bc_levels(delta: float, gains: np.ndarray, alpha: float = ALPHA) -> List[float]:
    """The bias-corrected interval's quantile levels (Efron and Tibshirani 1993, ch. 14, the
    acceleration 0): Phi(2 z0 -+ z), z0 = Phi^-1 of the share of resampled gains below the
    estimate, ties counted half, the share kept within [1 / (2B), 1 - 1 / (2B)]."""
    g = np.asarray(gains, dtype=np.float64)
    share = (np.sum(g < delta) + 0.5 * np.sum(g == delta)) / len(g)
    share = min(max(share, 0.5 / len(g)), 1.0 - 0.5 / len(g))
    normal = NormalDist()
    z0, z = normal.inv_cdf(share), normal.inv_cdf(1.0 - alpha / 2.0)
    return [normal.cdf(2.0 * z0 - z), normal.cdf(2.0 * z0 + z)]


def interval(delta: float, gains: np.ndarray, method: str, alpha: float = ALPHA) -> List[float]:
    """The bootstrap interval of a gain, from quantiles of the resampled gains at (B + 1) p:
    percentile (the quantiles at alpha / 2 and 1 - alpha / 2), basic (2 delta minus them) or
    bias-corrected (``bc``: the quantiles at :func:`bc_levels`)."""
    gains = np.asarray(gains, dtype=np.float64)
    if method == "bc":
        levels = bc_levels(delta, gains, alpha)
    elif method in ("percentile", "basic"):
        levels = [alpha / 2.0, 1.0 - alpha / 2.0]
    else:
        raise ValueError(f"interval {method!r}: one of {INTERVALS}")
    q_low, q_high = np.quantile(gains, levels, method="weibull")
    if method == "basic":
        return [float(2.0 * delta - q_high), float(2.0 * delta - q_low)]
    return [float(q_low), float(q_high)]


def compare(scores: Mapping[str, dict], boot: dict, baseline: str, compared: str,
            key: str = "nmi_weighted") -> dict:
    """The gain of ``compared`` over ``baseline`` (means over the seeds), its replicates and both
    intervals."""
    delta = float(np.mean(scores[compared][key]) - np.mean(scores[baseline][key]))
    j_base, j_comp = boot["arms"].index(baseline), boot["arms"].index(compared)
    gains = boot["nmi"][:, j_comp] - boot["nmi"][:, j_base]
    return {"baseline": baseline, "compared": compared, "estimate": delta,
            "intervals": {m: interval(delta, gains, m) for m in INTERVALS},
            "replicates_mean": float(gains.mean()), "replicates_sd": float(gains.std(ddof=1)),
            "gains": gains.tolist()}
