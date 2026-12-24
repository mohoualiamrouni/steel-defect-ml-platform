"""Novelty scores for an image of a class the head never saw (higher = more novel), and how well
a score separates such images from the known classes' images.

- :func:`msp`: 1 minus the head's maximum softmax probability (Hendrycks and Gimpel, 2017);
  :func:`msp_from_logits`: the same ranking from the logits, -log of the maximum probability,
  computed in log space. From probabilities, a confident image's maximum rounds to 1.0 once the
  tempered logit gap passes about 37, and every such image ties at 0 (16% of the pool's images at
  the cross-validated temperature in the design review).
- :func:`knn`: the distance from an image's L2-normalised embedding to its k-th nearest
  neighbour among the training embeddings (Sun et al., 2022).
- :func:`mahalanobis`: the smallest Mahalanobis distance to a known class's mean, with one
  covariance shared by the classes, shrunk by Ledoit and Wolf (Lee et al., 2018).
- :func:`auroc`: the probability that a novel image scores above a known one, ties counted
  half (the Mann-Whitney statistic); :func:`fpr_at_tpr`: the share of known images flagged when
  95% of the novel ones are.
"""
from __future__ import annotations

import numpy as np


def _l2(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def msp(probabilities: np.ndarray) -> np.ndarray:
    return 1.0 - np.asarray(probabilities, np.float64).max(axis=1)


def msp_from_logits(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """log sum_{j != k} exp((z_j - z_k) / T), k the largest logit: the log-odds of the other
    classes against the top one. -log of the maximum probability is log(1 + exp(this)), an
    increasing function of it, so it ranks images as 1 - MSP does; computed this way it neither
    rounds to 1 nor underflows to a tie. A logit of -inf (a class the head never saw) adds
    nothing; the head must have seen two classes."""
    from scipy.special import logsumexp

    if not temperature > 0:
        raise ValueError(f"temperature {temperature}")
    z = np.asarray(logits, np.float64) / temperature
    rows = np.arange(len(z))
    top = z.argmax(axis=1)
    others = z - z[rows, top][:, None]
    others[rows, top] = -np.inf
    out = logsumexp(others, axis=1)
    if not np.isfinite(out).all():
        raise ValueError("a row has fewer than two classes of finite logit")
    return out


def knn(train: np.ndarray, test: np.ndarray, k: int) -> np.ndarray:
    """The Euclidean distance between L2-normalised embeddings to the k-th nearest training
    embedding."""
    train, test = _l2(train), _l2(test)
    if not 1 <= k <= len(train):
        raise ValueError(f"k = {k} for {len(train)} training embeddings")
    d2 = np.maximum(2.0 - 2.0 * (test @ train.T), 0.0)       # |a - b|^2 for unit vectors
    return np.sqrt(np.partition(d2, k - 1, axis=1)[:, k - 1])


def mahalanobis(train: np.ndarray, labels: np.ndarray, test: np.ndarray) -> np.ndarray:
    """The smallest Mahalanobis distance from each test embedding to a class mean of the
    training embeddings, with their shared within-class covariance (Ledoit-Wolf)."""
    from sklearn.covariance import LedoitWolf

    train, test, labels = _l2(train), _l2(test), np.asarray(labels)
    classes = np.unique(labels)
    means = np.stack([train[labels == c].mean(axis=0) for c in classes])
    centred = train - means[np.searchsorted(classes, labels)]
    precision = LedoitWolf().fit(centred).precision_
    diff = test[:, None, :] - means[None, :, :]
    d2 = np.einsum("ncd,de,nce->nc", diff, precision, diff)
    return np.sqrt(np.maximum(d2.min(axis=1), 0.0))


def auroc(novel: np.ndarray, known: np.ndarray) -> float:
    """P(score of a novel image > score of a known image) + P(equal) / 2."""
    novel, known = np.asarray(novel, np.float64), np.asarray(known, np.float64)
    if not len(novel) or not len(known):
        raise ValueError("both groups need at least one score")
    from scipy.stats import rankdata

    ranks = rankdata(np.r_[novel, known])
    u = ranks[:len(novel)].sum() - len(novel) * (len(novel) + 1) / 2
    return float(u / (len(novel) * len(known)))


def weighted_auroc(novel: np.ndarray, known: np.ndarray, w_novel: np.ndarray,
                   w_known: np.ndarray) -> float:
    """The AUROC with each pair weighted by the product of its images' weights (with weights
    1 / unit size, each near-duplicate unit counts once)."""
    novel, known = np.asarray(novel, np.float64), np.asarray(known, np.float64)
    w_novel, w_known = np.asarray(w_novel, np.float64), np.asarray(w_known, np.float64)
    if not len(novel) or not len(known):
        raise ValueError("both groups need at least one score")
    order = np.argsort(known, kind="mergesort")
    known, w_known = known[order], w_known[order]
    cumulative = np.r_[0.0, np.cumsum(w_known)]
    below = cumulative[np.searchsorted(known, novel, side="left")]
    equal = cumulative[np.searchsorted(known, novel, side="right")] - below
    return float(np.sum(w_novel * (below + 0.5 * equal)) / (w_novel.sum() * w_known.sum()))


def fpr_at_tpr(novel: np.ndarray, known: np.ndarray, tpr: float = 0.95) -> float:
    """The share of known images at or above the threshold that flags ``tpr`` of the novel."""
    novel, known = np.asarray(novel, np.float64), np.asarray(known, np.float64)
    flagged = int(np.ceil(tpr * len(novel) - 1e-9))     # novel images the threshold must flag
    if not 1 <= flagged <= len(novel):
        raise ValueError(f"tpr {tpr} with {len(novel)} novel images")
    threshold = np.sort(novel)[len(novel) - flagged]    # the highest threshold that flags them
    return float(np.mean(known >= threshold))
