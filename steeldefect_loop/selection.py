"""Which pool images the oracle labels next: TypiClust, or uniform draws.

TypiClust is the algorithm of Hacohen, Dekel and Weinshall, "Active learning on a budget:
opposite strategies suit high and low budgets" (ICML 2022): at each round the labeled and
unlabeled images are clustered again into |L| + B clusters, and the most typical unlabeled
image is taken from each of the B largest clusters that hold the fewest labeled images
(Section 3.2 and Appendix F.1; their Algorithm 1 is the first round, from no label). The
repository's earlier versions (``steeldefect_active_learning.active_learning``:
``candidate_selector.typiclust`` and the budget curve's) do the first round only; P1's
published curve depends on them, and they stay.

Where this follows the paper, and where its official code (avihu111/TypiClust,
``deep-al/pycls/al/typiclust.py``) differs:

* clusters: K-means into min(|L| + B, ``max_clusters``) clusters of the rows given, the labeled
  and unlabeled pool, with scikit-learn's ``KMeans`` and ``n_init`` runs drawn from the round's
  seed. Appendix F.1 uses ``KMeans`` up to 50 clusters and ``MiniBatchKMeans`` above; the
  official code does too, unseeded, in batches of 5,000, and fits them on every training
  feature (validation rows included) before it keeps L and U;
* clusters of at most ``min_cluster_size`` (5) rows are left out, as in the official code
  (Appendix F.1 says both "less than 5 samples" and "of size larger than 5");
* order: the clusters with the fewest labeled rows first, the largest first among those,
  sorted once; the picks go round-robin over that order (the official code). Appendix F.1
  chooses again before each pick: the two orders differ once B exceeds the uncovered clusters
  kept;
* typicality: the inverse of the mean Euclidean distance from an unlabeled row to its K
  nearest unlabeled rows of the cluster (the paper's equation 4 names K nearest neighbours and
  the Euclidean distance; the cluster's unlabeled rows are the official code's, which averages
  squared distances, plus 1e-5), with K = min(20, n // 2) for n such rows (the official code;
  Appendix F.1 says min(20, cluster size));
* a row picked leaves its cluster's unlabeled rows before the next pick there;
* when the clusters kept have no unlabeled row left, the picks go on, round-robin in the same
  order, in the clusters left out (the official code fails there: on no cluster kept, or on a
  cluster with no unlabeled row). With 1,080 pool images, the mean cluster holds five images
  or fewer once |L| + B reaches 216.

Uniform draws take the pool in one random order, fixed by the seed, and each round the first
rows of that order not labeled yet: draws without replacement, nested from one round to the
next, and the same whatever the rounds' sizes.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np

K_NEIGHBOURS = 20
MIN_CLUSTER_SIZE = 5
MAX_CLUSTERS = 500
N_INIT = 10
#: The random streams of a seed: the uniform order, and each TypiClust round's K-means.
UNIFORM_STREAM, TYPICLUST_STREAM = 1, 2


def _round_seed(seed: int, round_: int) -> int:
    return int(np.random.SeedSequence([seed, TYPICLUST_STREAM, round_]).generate_state(1)[0])


def typicality(X: np.ndarray, k_neighbours: int = K_NEIGHBOURS) -> np.ndarray:
    """Each row's typicality among the rows of ``X``: 1 / the mean Euclidean distance to its
    min(``k_neighbours``, n // 2) nearest other rows; 1 for a row alone."""
    X = np.asarray(X, dtype=np.float64)
    n = len(X)
    if n == 1:
        return np.ones(1)
    k = max(1, min(k_neighbours, n // 2))
    squared = (X * X).sum(axis=1)
    d2 = np.maximum(squared[:, None] + squared[None, :] - 2.0 * X @ X.T, 0.0)
    np.fill_diagonal(d2, np.inf)
    nearest = np.sqrt(np.partition(d2, k - 1, axis=1)[:, :k])
    mean = nearest.mean(axis=1)
    return 1.0 / np.maximum(mean, np.finfo(float).tiny)


def typiclust(X: np.ndarray, labeled: np.ndarray, budget: int, seed: int, round_: int = 0, *,
              k_neighbours: int = K_NEIGHBOURS, min_cluster_size: int = MIN_CLUSTER_SIZE,
              max_clusters: int = MAX_CLUSTERS, n_init: int = N_INIT
              ) -> Tuple[np.ndarray, np.ndarray]:
    """``budget`` unlabeled rows of ``X`` (indices, in the order picked) and their
    typicality, for round ``round_`` of seed ``seed``.

    ``labeled`` marks the rows labeled so far. Raises ValueError when the budget exceeds the
    unlabeled rows.
    """
    from sklearn.cluster import KMeans

    X = np.asarray(X, dtype=np.float64)
    labeled = np.asarray(labeled, dtype=bool)
    if labeled.shape != (len(X),):
        raise ValueError(f"labeled has shape {labeled.shape}, not ({len(X)},)")
    n_unlabeled = int((~labeled).sum())
    if not 1 <= budget <= n_unlabeled:
        raise ValueError(f"budget {budget} for {n_unlabeled} unlabeled rows")
    n_clusters = min(int(labeled.sum()) + budget, max_clusters, len(X))
    clusters = KMeans(n_clusters=n_clusters, n_init=n_init,
                      random_state=_round_seed(seed, round_)).fit(X).labels_
    sizes = np.bincount(clusters, minlength=n_clusters)
    with_labels = np.bincount(clusters[labeled], minlength=n_clusters)
    ranked = sorted(range(n_clusters), key=lambda c: (with_labels[c], -sizes[c], c))
    tiers = [[c for c in ranked if sizes[c] > min_cluster_size],     # the clusters kept
             [c for c in ranked if 0 < sizes[c] <= min_cluster_size]]  # then those left out
    available = ~labeled
    picked, scores = [], []
    for order in tiers:
        turn, idle = 0, 0
        while len(picked) < budget and order and idle < len(order):
            cluster = order[turn % len(order)]
            turn += 1
            members = np.flatnonzero((clusters == cluster) & available)
            if len(members) == 0:
                idle += 1
                continue
            idle = 0
            t = typicality(X[members], k_neighbours)
            best = int(np.argmax(t))
            picked.append(int(members[best]))
            scores.append(float(t[best]))
            available[members[best]] = False
    if len(picked) < budget:        # cannot happen: every unlabeled row is in a cluster
        raise RuntimeError(f"{len(picked)} of {budget} picks")
    return np.asarray(picked, dtype=int), np.asarray(scores)


def uniform(labeled: np.ndarray, budget: int, seed: int) -> np.ndarray:
    """``budget`` unlabeled rows (indices, in the order drawn): the first rows not labeled
    yet in the seed's random order of all rows."""
    labeled = np.asarray(labeled, dtype=bool)
    n_unlabeled = int((~labeled).sum())
    if not 1 <= budget <= n_unlabeled:
        raise ValueError(f"budget {budget} for {n_unlabeled} unlabeled rows")
    order = np.random.default_rng([seed, UNIFORM_STREAM]).permutation(len(labeled))
    return order[~labeled[order]][:budget].astype(int)
