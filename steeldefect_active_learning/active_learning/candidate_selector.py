"""
Stratified candidate selector combining uncertainty + diversity.

Selection strategies:

stratified (default)
    1. Group images by cluster (diversity from clustering.py).
    2. Within each cluster sort by uncertainty score (descending).
    3. Pick top-K images per cluster where K = budget // n_clusters.
    4. Distribute any remainder to the clusters with the highest
       average uncertainty.
    5. A cluster smaller than its share hands the rest on to the clusters
       that still have images, in the same way, until the budget or the
       pool is spent.

coreset (Sener & Savarese ICLR 2018)
    Greedy k-center: iteratively select the unlabeled point farthest
    from the current labeled set.  Minimizes the covering radius
    δ(S) = max_{x∉S} min_{s∈S} d(x,s), which bounds the core-set loss
    (their Theorem 1), not the generalization error.
    Requires `embeddings_dict` to be provided.

sensitivity (after Axiotis et al. 2024)
    Clustering-based sensitivity sampling, with the classic sensitivity
    bound of k-means:
        s(x_i) = d(x_i, μ_{C(i)})² / Φ_k  +  1 / |C(i)|
    Draws the batch without replacement with weights s(x_i) and returns no
    importance weights: a subset biased towards outlying points and small
    clusters. Axiotis et al.'s guarantee, claimed here before, holds for
    their weighted sample, drawn with the loss at the cluster centres: see
    clustering.sensitivity_sample.
    Requires `embeddings_dict` to be provided.

badge (Ash et al. 2020)
    Gradient embedding diversity via k-means++ seeding.
    Uses per-image gradient embeddings (∇_{θ_last} CE) computed by
    compute_badge_embeddings() in uncertainty.py.
    Selects a batch that spans the gradient space — combines uncertainty
    (gradient magnitude) with diversity (k-means++ spacing).
    Requires `embeddings_dict` to contain BADGE gradient embeddings.

typiclust (Hacohen et al. 2022, ICML)
    Meant for low budgets: Hacohen et al. find typical examples best when few
    labels are available and atypical ones when many are, with a transition
    that depends on the task (their §5).
    Clusters the unlabeled pool into K = budget clusters and selects the most
    *typical* point of each: the one of highest k-NN density in its cluster.
    Does NOT require precomputed uncertainty scores.
    Requires `embeddings_dict` to be provided.

cal (Margatina et al. 2021, EMNLP, Contrastive Active Learning)
    Selects points that are close to labeled examples in feature space
    but have divergent predictions — contrastive border cases.
    score(x_p) = max_{x_i in KNN_labeled(x_p)} KL(p(y|x_i) || p(y|x_p))
    The paper scores with the mean of these KL (their Algorithm 1); the
    max is a variant their §5 reports to perform similarly.
    Requires `embeddings_dict` and `label_probs_dict` (softmax probs for
    both labeled and unlabeled images).

similar (named after SIMILAR, Kothawade et al. 2021, NeurIPS; not their method)
    SIMILAR greedily maximises a submodular information measure. For rare
    classes it maximises the mutual information I_f(A; R) between the batch A
    and a small held-out set R of rare-class examples (their §3.2), with a
    cosine similarity between gradient embeddings (their §3). This method
    computes no set function: it applies per-item inverse-frequency class
    weights to the uncertainty score, an imbalance heuristic that is fast but
    has no guarantee:
        w_c = 1 / (count_c + 1)
        score(x) = Σ_c w_c · p_c(x) · uncertainty(x)
    Requires `label_probs_dict` and `class_counts`.

similar_submodular
    Greedy facility location over the pool (see `_similar_submodular_select`):
    the standard active-learning case of Kothawade et al.'s framework (their
    §3.1), not their rare-class criterion.
    Requires `embeddings_dict` to be provided.

batchbald (Kirsch, van Amersfoort & Gal 2019, NeurIPS)
    The batch that greedily maximises the mutual information between its
    labels and the model parameters (uncertainty_batch.batchbald_from_probs).
    Requires `mc_probs`: each image's (K, C) class probabilities under K
    MC-dropout passes that share their masks across the pool.

powerbald (Kirsch et al. 2023, TMLR)
    Draws without replacement with probabilities proportional to the
    uncertainty score, their power acquisition with β = 1.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Literal, Optional

import numpy as np
import pandas as pd


SelectionMethod = Literal[
    "stratified", "coreset", "sensitivity", "badge", "typiclust", "cal", "similar",
    "similar_submodular", "batchbald", "powerbald",
]


def _auto_budget_strategy(
    budget: int,
    n_labeled: int,
    class_counts: Optional[Dict[int, int]] = None,
    n_classes: int = 11,
    target_per_class: Optional[List[int]] = None,
) -> str:
    """Phase-aware AL strategy selection, after Hacohen et al. (2022).

    Their finding: typical examples are best for low budgets and atypical
    (uncertain) examples for high budgets, with a transition between the two
    (their §2, Theorem 1, and §5, where they say that the transition depends on
    the task and leave finding it for future work). The three phases below,
    their thresholds and the BADGE and SIMILAR phases are this module's own
    heuristic, not the paper's.

    Phases (thresholds scale with n_classes):
        1. Cold-start (n_labeled < 2 * n_classes): TypiClust
           - Need representative coverage of all classes.
        2. Exploration (n_labeled < 10 * n_classes): BADGE
           - Balance uncertainty (gradient magnitude) + diversity (spacing).
        3. Exploitation (n_labeled >= 10 * n_classes):
           - If imbalanced (ratio > 3): 'similar' (class-weighted
             uncertainty, named after SIMILAR, Kothawade et al. 2021)
           - Else: Stratified (uncertainty-focused per cluster)

    Family-adaptive thresholds (closes report limitation L7):
        When ``target_per_class`` is provided, the global thresholds (2C, 10C)
        are replaced by *per-class* checks: phase 1 ends when every class c
        has reached 2 * target_per_class[c]; phase 2 ends when every class
        has reached 10 * target_per_class[c]. This lets rare defect classes
        (coil_break, weld_defect, lamination — < 10 instances/month) demand
        more annotation per class than the majority (clean, scratch).

    Args:
        budget:           Number of images to label this cycle.
        n_labeled:        Current size of labeled set.
        class_counts:     Dict {class_id: count} for labeled set. Required when
                          ``target_per_class`` is provided.
        n_classes:        Number of classes in the problem (default 11 for the plant taxonomy).
        target_per_class: Optional per-class target counts. If given, must be a
                          list/array of length n_classes. Rare classes can be
                          assigned 3× the target of majority classes.

    Returns:
        Recommended method string.

    References:
        Hacohen, Dekel & Weinshall (2022) "Active Learning on a Budget: Opposite
            Strategies Suit High and Low Budgets", ICML — arXiv:2202.02794.
        Kothawade, Beck, Killamsetty & Iyer (2021) "SIMILAR: Submodular
            Information Measures Based Active Learning In Realistic Scenarios",
            NeurIPS — arXiv:2107.00717.
        Ash et al. (2020) "Deep Batch Active Learning by Diverse, Uncertain
            Gradient Lower Bounds" (BADGE), ICLR — arXiv:1906.03671.
    """
    # Family-adaptive path: per-class thresholds.
    if target_per_class is not None and class_counts is not None:
        targets = list(target_per_class)
        if len(targets) != n_classes:
            raise ValueError(
                f"target_per_class length {len(targets)} != n_classes {n_classes}"
            )
        # Phase 1 ends when every class has been seen at least 2x its target.
        cold_done = all(class_counts.get(c, 0) >= 2 * targets[c] for c in range(n_classes))
        if not cold_done:
            return "typiclust"
        # Phase 2 ends when every class has reached 10x its target.
        exploration_done = all(
            class_counts.get(c, 0) >= 10 * targets[c] for c in range(n_classes)
        )
        if not exploration_done:
            return "badge"
        # Phase 3: still imbalance-aware.
        counts = np.array(
            [class_counts.get(c, 0) for c in range(n_classes)], dtype=float
        )
        if counts.max() / (counts.min() + 1e-9) > 3.0:
            return "similar"
        return "stratified"

    # Legacy uniform-threshold path (backward compatible).
    cold_start_threshold = 2 * n_classes
    if n_labeled < cold_start_threshold:
        return "typiclust"
    exploration_threshold = 10 * n_classes
    if n_labeled < exploration_threshold:
        return "badge"
    if class_counts is not None and len(class_counts) > 1:
        counts = np.array(list(class_counts.values()), dtype=float)
        imbalance_ratio = counts.max() / (counts.min() + 1e-9)
        if imbalance_ratio > 3.0:
            return "similar"
    return "stratified"


def select_candidates(
    uncertainty_scores: Dict[str, float],
    cluster_assignments: Dict[str, int],
    labeling_budget: int = 200,
    method: SelectionMethod = "stratified",
    embeddings_dict: Optional[Dict[str, np.ndarray]] = None,
    already_labeled: Optional[List[str]] = None,
    random_state: int = 42,
    # CAL / SIMILAR extras
    label_probs_dict: Optional[Dict[str, np.ndarray]] = None,
    class_counts: Optional[Dict[int, int]] = None,
    cal_k_neighbors: int = 10,
    # BatchBALD extras
    mc_probs: Optional[Dict[str, np.ndarray]] = None,
    n_joint_samples: int = 10_000,
) -> List[str]:
    """Select the most informative and diverse candidates for labeling.

    Args:
        uncertainty_scores:  Dict {path: uncertainty_score}. Higher = more uncertain.
        cluster_assignments: Dict {path: cluster_id}.
        labeling_budget:     Total number of images to select.
        method:              One of: stratified | coreset | sensitivity | badge |
                             typiclust | cal | similar | similar_submodular |
                             batchbald | powerbald.
        embeddings_dict:     Required for coreset / sensitivity / badge / typiclust / cal.
                             Dict {path: embedding_vector (1-D np.ndarray)}.
        already_labeled:     Paths already labeled (used as initial centers for coreset).
        random_state:        Random seed (sensitivity / badge / typiclust / batchbald /
                             powerbald).
        label_probs_dict:    Dict {path: softmax_probs (np.ndarray shape [n_classes])}.
                             Required for 'cal' and 'similar' methods. Must cover both
                             labeled (already_labeled) and unlabeled candidates.
        class_counts:        Dict {class_id: count} of the labeled set. Used by 'similar'.
        cal_k_neighbors:     Number of labeled neighbors to use in CAL scoring.
        mc_probs:            Required for 'batchbald': Dict {path: (K, C) class
                             probabilities under K MC-dropout passes with the same
                             masks for every image}, e.g. dict(zip(paths, probs)) from
                             uncertainty_batch.mc_probabilities(..., consistent=True).
                             Its paths are the pool.
        n_joint_samples:     'batchbald': see uncertainty_batch.batchbald_from_probs.

    Returns:
        List of selected image paths (length ≤ labeling_budget).
    """
    if labeling_budget <= 0:
        return []

    if method == "stratified":
        return _stratified_select(
            uncertainty_scores, cluster_assignments, labeling_budget
        )

    elif method == "coreset":
        if embeddings_dict is None:
            raise ValueError("'coreset' method requires embeddings_dict")
        from steeldefect_active_learning.active_learning.clustering import greedy_k_center
        return greedy_k_center(embeddings_dict, labeling_budget, already_labeled)

    elif method == "sensitivity":
        if embeddings_dict is None:
            raise ValueError("'sensitivity' method requires embeddings_dict")
        from steeldefect_active_learning.active_learning.clustering import sensitivity_sample
        n_clusters = max(2, len(set(cluster_assignments.values())))
        return sensitivity_sample(
            embeddings_dict, n_clusters, labeling_budget, random_state
        )

    elif method == "badge":
        if embeddings_dict is None:
            raise ValueError("'badge' method requires embeddings_dict (BADGE gradient embeddings)")
        return _badge_select(embeddings_dict, labeling_budget, random_state)

    elif method == "typiclust":
        if embeddings_dict is None:
            raise ValueError("'typiclust' method requires embeddings_dict")
        return _typiclust_select(embeddings_dict, labeling_budget, random_state)

    elif method == "cal":
        if embeddings_dict is None:
            raise ValueError("'cal' method requires embeddings_dict")
        if label_probs_dict is None:
            raise ValueError("'cal' method requires label_probs_dict")
        if already_labeled is None or len(already_labeled) == 0:
            # Fall back to uncertainty when no labeled set available yet
            return _top_uncertainty_select(uncertainty_scores, labeling_budget)
        return _cal_select(
            embeddings_dict,
            label_probs_dict,
            already_labeled,
            uncertainty_scores,
            labeling_budget,
            cal_k_neighbors,
        )

    elif method == "similar":
        if label_probs_dict is None:
            raise ValueError("'similar' method requires label_probs_dict")
        return _similar_select(
            uncertainty_scores, label_probs_dict, class_counts, labeling_budget
        )

    elif method == "similar_submodular":
        # Greedy facility location over the pool: the standard active-learning
        # case of Kothawade et al.'s (2021) framework, not their rare-class
        # criterion; _similar_submodular_select states its guarantee. The
        # default "similar" is a class-rarity heuristic with none.
        if embeddings_dict is None:
            raise ValueError("'similar_submodular' method requires embeddings_dict")
        return _similar_submodular_select(embeddings_dict, labeling_budget)

    elif method == "batchbald":
        # BatchBALD from the MC probabilities; it used to return the top of the
        # uncertainty scores under this name.
        if mc_probs is None:
            raise ValueError(
                "'batchbald' needs mc_probs: {path: (K, C) class probabilities under K "
                "MC-dropout passes with the same masks for every image}, from "
                "uncertainty_batch.mc_probabilities(..., consistent=True)"
            )
        from steeldefect_active_learning.active_learning.uncertainty_batch import (
            batchbald_from_probs,
        )
        pool = list(mc_probs)
        if not pool:
            return []
        indices, _ = batchbald_from_probs(
            np.stack([mc_probs[p] for p in pool]), labeling_budget,
            n_joint_samples=n_joint_samples, random_state=random_state,
        )
        return [pool[i] for i in indices]

    elif method == "powerbald":
        # PowerBALD: power acquisition, p ∝ score ** β with β = 1, drawn without
        # replacement over the existing uncertainty scores (Kirsch et al. 2023,
        # TMLR; arXiv:2106.12059). No MC passes beyond those that produced
        # uncertainty_scores.
        from steeldefect_active_learning.active_learning.uncertainty_batch import (
            powerbald_select_from_scores,
        )
        return powerbald_select_from_scores(
            uncertainty_scores,
            labeling_budget,
            temperature=1.0,
            random_state=random_state,
        )

    else:
        raise ValueError(
            f"Unknown method '{method}'. Choose: "
            "stratified | coreset | sensitivity | badge | typiclust | cal | similar | "
            "similar_submodular | batchbald | powerbald"
        )


# ---------------------------------------------------------------------------
# Private strategy implementations
# ---------------------------------------------------------------------------

def _stratified_select(
    uncertainty_scores: Dict[str, float],
    cluster_assignments: Dict[str, int],
    labeling_budget: int,
) -> List[str]:
    """Stratified uncertainty + diversity selection: the budget is shared evenly among the
    clusters, the remainder going to those of highest mean uncertainty, and each cluster
    gives its most uncertain images.

    A cluster smaller than its share gives all it has, and the shortfall is shared again,
    the same way, among the clusters that still have images, until the budget or the pool
    is spent. It used to be dropped: with a cluster of 1 image and another of 10, a budget
    of 6 returned 4 images. When no cluster falls short, the selection is unchanged.
    """
    paths = list(uncertainty_scores.keys())
    df = pd.DataFrame({
        "path": paths,
        "uncertainty": [uncertainty_scores[p] for p in paths],
        "cluster": [cluster_assignments.get(p, -1) for p in paths],
    })
    df = df.sort_values("uncertainty", ascending=False)

    clusters = sorted(df["cluster"].unique())
    if len(clusters) == 0:
        return []

    sizes = df.groupby("cluster").size()
    by_mean_uncertainty = (
        df.groupby("cluster")["uncertainty"].mean()
        .sort_values(ascending=False).index.tolist()
    )
    quota = {c: 0 for c in clusters}
    remaining = min(int(labeling_budget), len(df))
    open_clusters = list(clusters)
    while remaining > 0 and open_clusters:
        share, extra = divmod(remaining, len(open_clusters))
        gets_extra = set([c for c in by_mean_uncertainty if c in open_clusters][:extra])
        for c in open_clusters:
            take = min(share + (c in gets_extra), int(sizes[c]) - quota[c])
            quota[c] += take
            remaining -= take
        open_clusters = [c for c in open_clusters if quota[c] < sizes[c]]

    selected: List[str] = []
    for cluster_id in clusters:
        cluster_df = df[df["cluster"] == cluster_id]
        selected.extend(cluster_df.head(quota[cluster_id])["path"].tolist())

    return selected


def _top_uncertainty_select(
    uncertainty_scores: Dict[str, float],
    labeling_budget: int,
) -> List[str]:
    """Simple top-k by uncertainty (fallback)."""
    sorted_paths = sorted(
        uncertainty_scores.keys(),
        key=lambda p: uncertainty_scores[p],
        reverse=True,
    )
    return sorted_paths[:labeling_budget]


def _badge_select(
    badge_embeddings: Dict[str, np.ndarray],
    labeling_budget: int,
    random_state: int = 42,
) -> List[str]:
    """BADGE's batch: k-means++ seeding on the gradient embeddings (Ash et al. 2020).

    The seeding of k-means++ (Arthur & Vassilvitskii 2007) as BADGE uses it (their
    Algorithm 1, step 5; Algorithm 2 in their Appendix A): the first centre is drawn
    uniformly at random, each next one with probability proportional to its squared
    distance to the nearest centre already chosen. A confident prediction has a short
    gradient embedding (``uncertainty.compute_badge_embeddings``), close to those of
    the other confident images: once one of them is a centre, the others are unlikely.
    Uncertain images have long embeddings that lie far apart, and are likely. One pass
    thus combines uncertainty and diversity.

    The first centre used to be drawn in proportion to its squared norm. When every
    remaining image coincides with a centre (identical embeddings), the rest of the
    batch is drawn uniformly among them; the loop used to stop one image later, short
    of the budget.

    Args:
        badge_embeddings: Dict {path: gradient_embedding (1-D np.ndarray)}.
        labeling_budget:  Number of points to select.
        random_state:     Random seed.

    Returns:
        List of selected paths, in the order of the draws.
    """
    rng = np.random.default_rng(random_state)
    paths = list(badge_embeddings.keys())
    if len(paths) <= labeling_budget:
        return paths

    G = np.stack([badge_embeddings[p] for p in paths])  # (N, K·d)
    N = len(paths)

    def squared_distances_to(index: int) -> np.ndarray:
        diff = G - G[index]
        return np.einsum("ij,ij->i", diff, diff, dtype=np.float64)

    selected = [int(rng.integers(N))]
    D_sq = squared_distances_to(selected[0])     # to the nearest centre chosen so far
    while len(selected) < labeling_budget:
        total = D_sq.sum()
        if not total > 0.0:
            rest = np.setdiff1d(np.arange(N), selected)
            fill = rng.choice(rest, size=labeling_budget - len(selected), replace=False)
            selected.extend(int(i) for i in fill)
            break
        centre = int(rng.choice(N, p=D_sq / total))
        selected.append(centre)
        D_sq = np.minimum(D_sq, squared_distances_to(centre))

    return [paths[i] for i in selected]


def _typiclust_select(
    embeddings_dict: Dict[str, np.ndarray],
    labeling_budget: int,
    random_state: int = 42,
) -> List[str]:
    """TypiClust: select the most typical (densest) point per cluster.

    Algorithm (Hacohen et al. 2022, ICML, §3.2):
      1. Cluster the unlabeled pool into K = labeling_budget clusters
         with k-means (the paper's first round, with no labelled point; it
         uses |L| + B clusters afterwards).
      2. For each cluster, compute typicality via k-NN density:
         typical(x) = 1 / (1 + mean_{x' ∈ kNN(x)} ||x - x'||)
      3. Pick argmax typicality within each cluster.

    Typicality is the paper's eq. (4), §3.1, the inverse of the mean distance to
    the K = 20 nearest neighbours; the 1 + in the denominator guards against a
    zero distance and ranks the points the same way. It is a k-NN density, NOT
    distance to the centroid. Centroid-distance picks the point nearest the mean,
    which is only a density proxy under spherical Gaussian clusters and breaks
    down for elongated or multimodal clusters.

    Args:
        embeddings_dict:  Dict {path: embedding (1-D np.ndarray)}.
        labeling_budget:  K = number of clusters = number of points selected.
        random_state:     Random seed for k-means.

    Returns:
        List of selected paths (one per cluster).
    """
    try:
        from sklearn.cluster import KMeans
        from sklearn.neighbors import NearestNeighbors
    except ImportError as e:
        raise ImportError("TypiClust requires scikit-learn: pip install scikit-learn") from e

    paths = list(embeddings_dict.keys())
    if len(paths) <= labeling_budget:
        return paths

    X = np.stack([embeddings_dict[p] for p in paths])  # (N, d)
    K = min(labeling_budget, len(paths))

    km = KMeans(n_clusters=K, random_state=random_state, n_init=10)
    labels = km.fit_predict(X)

    selected = []
    for k in range(K):
        mask = labels == k
        if not mask.any():
            continue
        cluster_paths = [paths[i] for i in range(len(paths)) if mask[i]]
        cluster_X = X[mask]

        # k-NN density within the cluster (Hacohen 2022, eq. (4))
        # k_nn is the neighbourhood size: 20 in the paper (footnote 1), fewer in a
        # cluster too small for it.
        n_in_cluster = len(cluster_X)
        k_nn = min(20, n_in_cluster - 1)
        if k_nn < 1:
            # Singleton cluster: typicality is meaningless, pick the sole point
            selected.append(cluster_paths[0])
            continue

        nn = NearestNeighbors(n_neighbors=k_nn + 1).fit(cluster_X)
        # First neighbour is the point itself (distance 0), drop it
        dists, _ = nn.kneighbors(cluster_X)
        mean_knn_dist = dists[:, 1:].mean(axis=1)
        typicality = 1.0 / (1.0 + mean_knn_dist)
        best_local = int(np.argmax(typicality))
        selected.append(cluster_paths[best_local])

    return selected


def _cal_select(
    embeddings_dict: Dict[str, np.ndarray],
    label_probs_dict: Dict[str, np.ndarray],
    labeled_paths: List[str],
    uncertainty_scores: Dict[str, float],
    labeling_budget: int,
    k_neighbors: int = 10,
) -> List[str]:
    """CAL: Contrastive Active Learning (Margatina et al. 2021).

    Selects unlabeled points that are:
      - Close to labeled examples in embedding space (contrastive)
      - But have very different predictions (high KL divergence)

    score(x_p) = max_{x_i in KNN_labeled(x_p, k)} KL(p(y|x_i) || p(y|x_p))

    with the model's predictions on the labeled neighbours, found by cosine
    similarity. Margatina et al. score with the mean of these KL (their
    Algorithm 1, line 6) over Euclidean neighbours; the max is a variant
    their §5 reports to perform similarly.

    This targets the decision boundary from the labeled side, finding
    the most confusing examples near already-labeled regions.

    Args:
        embeddings_dict:   Dict {path: embedding} for ALL images.
        label_probs_dict:  Dict {path: softmax_probs} for ALL images.
        labeled_paths:     Paths in the current labeled set.
        uncertainty_scores: Fallback uncertainty scores for unlabeled paths.
        labeling_budget:   Number of images to select.
        k_neighbors:       Number of labeled neighbors to consider (default 10).

    Returns:
        List of selected paths.
    """
    unlabeled = [p for p in embeddings_dict if p not in set(labeled_paths)]
    if len(unlabeled) == 0:
        return []

    # Filter labeled_paths to those with embeddings
    labeled_valid = [p for p in labeled_paths if p in embeddings_dict]
    if len(labeled_valid) == 0:
        return _top_uncertainty_select(uncertainty_scores, labeling_budget)

    k = min(k_neighbors, len(labeled_valid))

    # Build labeled embedding matrix
    L_paths = labeled_valid
    L_emb = np.stack([embeddings_dict[p] for p in L_paths])  # (|L|, d)
    L_emb_norm = L_emb / (np.linalg.norm(L_emb, axis=1, keepdims=True) + 1e-12)

    cal_scores: Dict[str, float] = {}

    for p_u in unlabeled:
        if p_u not in label_probs_dict:
            cal_scores[p_u] = uncertainty_scores.get(p_u, 0.0)
            continue

        e_u = embeddings_dict[p_u]
        e_u_norm = e_u / (np.linalg.norm(e_u) + 1e-12)

        # Cosine distance to each labeled point
        cos_sims = L_emb_norm @ e_u_norm  # (|L|,)
        knn_indices = np.argpartition(-cos_sims, min(k, len(cos_sims) - 1))[:k]

        # KL( p_labeled || p_unlabeled ) — "how much does the neighbor disagree?"
        p_u_probs = label_probs_dict[p_u].astype(np.float64)
        p_u_probs = np.clip(p_u_probs, 1e-12, 1.0)

        max_kl = 0.0
        for idx in knn_indices:
            p_i_probs = label_probs_dict[L_paths[idx]].astype(np.float64)
            p_i_probs = np.clip(p_i_probs, 1e-12, 1.0)
            # KL(p_i || p_u) = Σ p_i * log(p_i / p_u)
            kl = float(np.sum(p_i_probs * (np.log(p_i_probs) - np.log(p_u_probs))))
            if kl > max_kl:
                max_kl = kl

        cal_scores[p_u] = max_kl

    # Select top-budget by CAL score
    sorted_unlabeled = sorted(unlabeled, key=lambda p: cal_scores.get(p, 0.0), reverse=True)
    return sorted_unlabeled[:labeling_budget]


def _similar_select(
    uncertainty_scores: Dict[str, float],
    label_probs_dict: Dict[str, np.ndarray],
    class_counts: Optional[Dict[int, int]],
    labeling_budget: int,
) -> List[str]:
    """Inverse-frequency class weighting of the uncertainty (named after SIMILAR,
    Kothawade et al. 2021, whose criterion it does not compute).

    Computes a class-reweighted uncertainty score that upweights predictions
    on rare classes, helping to fix class imbalance during active learning.

    score(x) = Σ_c w_c · p_c(x) · uncertainty(x)
    where w_c = 1 / (count_c + 1)   (inverse frequency weight)

    When class_counts is None, falls back to plain uncertainty.

    Args:
        uncertainty_scores: Dict {path: uncertainty (e.g. entropy)}.
        label_probs_dict:   Dict {path: softmax_probs (np.ndarray)}.
        class_counts:       Dict {class_id: count} of the labeled set.
                            If None, uniform weights are used.
        labeling_budget:    Number of images to select.

    Returns:
        List of selected paths.
    """
    if not label_probs_dict:
        return _top_uncertainty_select(uncertainty_scores, labeling_budget)

    # Build inverse-frequency class weights
    if class_counts is not None and len(class_counts) > 0:
        n_classes = max(class_counts.keys()) + 1
        class_weights = np.ones(n_classes, dtype=np.float64)
        for c, cnt in class_counts.items():
            if 0 <= c < n_classes:
                class_weights[c] = 1.0 / (cnt + 1.0)
        # Normalize so weights sum to n_classes (preserve scale)
        class_weights = class_weights / class_weights.mean()
    else:
        class_weights = None

    similar_scores: Dict[str, float] = {}
    for path, base_unc in uncertainty_scores.items():
        if path not in label_probs_dict or class_weights is None:
            similar_scores[path] = base_unc
            continue

        probs = label_probs_dict[path].astype(np.float64)
        n_c = len(probs)
        w = class_weights[:n_c] if n_c <= len(class_weights) else class_weights
        if len(w) < n_c:
            w = np.concatenate([w, np.ones(n_c - len(w))])
        # Weighted sum over classes: high weight → rare class contribution amplified
        weighted = float(np.dot(w, probs))
        similar_scores[path] = base_unc * weighted

    sorted_paths = sorted(
        uncertainty_scores.keys(),
        key=lambda p: similar_scores.get(p, 0.0),
        reverse=True,
    )
    return sorted_paths[:labeling_budget]


def _similar_submodular_select(
    embeddings_dict: Dict[str, np.ndarray],
    labeling_budget: int,
) -> List[str]:
    """Greedy facility-location selection over the pool.

    Greedy maximisation of the facility-location function

        f(A) = Σ_{v ∈ V} max_{a ∈ A} sim(v, a)

    with cosine similarity as sim. Kothawade et al. (2021) obtain the plain
    submodular function as the standard active-learning case of their
    framework (their §3.1: the query set is the unlabeled pool and the
    conditioning set is empty); for rare classes they maximise instead the
    mutual information with a small held-out set of rare-class examples
    (their §3.2), which this function does not do. Their similarity is the
    cosine between gradient embeddings (their §3); here it is the cosine
    between the embeddings passed in.

    Greedy reaches (1 − 1/e) of the optimum of a monotone submodular function
    that is zero on the empty set, under a cardinality constraint (Nemhauser,
    Wolsey & Fisher 1978). Cosine similarities lie in [−1, 1]: each step below
    is a greedy step for the similarities shifted to 1 + sim ≥ 0, for which
    the bound holds; for f itself it gives f(A) ≥ (1 − 1/e) max f − N/e, with
    N = |V|.

    Args:
        embeddings_dict:  Dict {path: embedding (1-D np.ndarray)}. The pool V.
        labeling_budget:  Number of items to pick (greedy iterations).

    Returns:
        List of selected paths, ordered by selection step.
    """
    paths = list(embeddings_dict.keys())
    if len(paths) <= labeling_budget:
        return paths

    X = np.stack([embeddings_dict[p] for p in paths]).astype(np.float32)
    # Cosine similarity = normalised dot product
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms = np.where(norms < 1e-12, 1.0, norms)
    Xn = X / norms
    sim = Xn @ Xn.T  # (N, N) in [-1, 1]

    N = sim.shape[0]
    max_sim_to_A = np.full(N, -np.inf, dtype=np.float32)  # current max_{a∈A} sim(v,a)
    selected: List[int] = []

    for _ in range(min(labeling_budget, N)):
        # Marginal gain of adding candidate i: Σ_v max(max_sim_to_A[v], sim[v,i]) - sum max_sim_to_A
        # Equivalent to: Σ_v max(0, sim[v,i] - max_sim_to_A[v])
        # For the first pick where max_sim_to_A is all -inf, use column sum.
        if not selected:
            gains = sim.sum(axis=0)
        else:
            gains = np.maximum(sim - max_sim_to_A[:, None], 0.0).sum(axis=0)
            gains[selected] = -np.inf  # exclude already-picked
        best = int(np.argmax(gains))
        selected.append(best)
        max_sim_to_A = np.maximum(max_sim_to_A, sim[:, best])

    return [paths[i] for i in selected]


# ---------------------------------------------------------------------------
# Reporting helper
# ---------------------------------------------------------------------------

def candidates_to_dataframe(
    candidates: List[str],
    uncertainty_scores: Dict[str, float],
    cluster_assignments: Dict[str, int],
    sensitivity_scores: Optional[Dict[str, float]] = None,
    selection_method: str = "stratified",
) -> pd.DataFrame:
    """Build a DataFrame of selected candidates for export.

    Columns: path, uncertainty, cluster, rank_in_cluster,
             sensitivity_score, selection_method
    """
    rows = []
    cluster_ranks: Dict[int, int] = defaultdict(int)

    for path in candidates:
        cid = cluster_assignments.get(path, -1)
        cluster_ranks[cid] += 1
        rows.append({
            "path": path,
            "uncertainty": uncertainty_scores.get(path, float("nan")),
            "cluster": cid,
            "rank_in_cluster": cluster_ranks[cid],
            "sensitivity_score": sensitivity_scores.get(path, float("nan"))
                if sensitivity_scores else float("nan"),
            "selection_method": selection_method,
        })

    df = pd.DataFrame(rows)
    df = df.sort_values(["cluster", "rank_in_cluster"])
    return df
