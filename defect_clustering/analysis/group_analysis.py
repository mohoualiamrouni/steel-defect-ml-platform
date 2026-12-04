"""Compare proposed (data-driven) clustering against expert groupings.

This module is the core analytical output of the pipeline.  It quantifies
how well the proposed clusters align with existing expert groups, identifies
expert groups that are split across multiple clusters or that should be
merged, and flags individual defect types whose classification may need
revision.

All public functions are stateless and operate on plain numpy / pandas
objects so they can be reused across notebooks, scripts, and the automated
pipeline.
"""

from __future__ import annotations

import logging
from collections import Counter, OrderedDict, defaultdict
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    completeness_score,
    homogeneity_score,
    normalized_mutual_info_score,
    silhouette_score,
    v_measure_score,
)
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


# ========================================================================
# Low-level metrics
# ========================================================================


def _compute_purity(labels_proposed: np.ndarray, labels_true: np.ndarray) -> float:
    """Compute clustering purity.

    For each cluster, count how many samples belong to the most frequent
    true label, then sum and divide by the total number of samples.

    Parameters
    ----------
    labels_proposed : np.ndarray
        Predicted cluster labels, shape ``(N,)``.
    labels_true : np.ndarray
        Ground-truth labels (e.g. expert groups), shape ``(N,)``.

    Returns
    -------
    float
        Purity score in ``[0, 1]``.  Higher is better.
    """
    n = len(labels_proposed)
    if n == 0:
        return 0.0

    correct = 0
    for cluster_id in np.unique(labels_proposed):
        mask = labels_proposed == cluster_id
        cluster_true = labels_true[mask]
        if len(cluster_true) == 0:
            continue
        counts = Counter(cluster_true).most_common(1)
        if not counts:
            continue
        correct += counts[0][1]
    return correct / n


def compute_group_metrics(
    labels_proposed: np.ndarray,
    labels_expert: np.ndarray,
) -> Dict[str, float]:
    """Compute a comprehensive suite of clustering-vs-ground-truth metrics.

    Parameters
    ----------
    labels_proposed : np.ndarray
        Predicted cluster assignments, shape ``(N,)``.
    labels_expert : np.ndarray
        Expert-assigned group labels, shape ``(N,)``.

    Returns
    -------
    dict
        Keys: ``nmi``, ``ari``, ``purity``, ``v_measure``, ``homogeneity``,
        ``completeness``.
    """
    labels_proposed = np.asarray(labels_proposed)
    labels_expert = np.asarray(labels_expert)

    return {
        "nmi": float(normalized_mutual_info_score(labels_expert, labels_proposed)),
        "ari": float(adjusted_rand_score(labels_expert, labels_proposed)),
        "purity": float(_compute_purity(labels_proposed, labels_expert)),
        "v_measure": float(v_measure_score(labels_expert, labels_proposed)),
        "homogeneity": float(homogeneity_score(labels_expert, labels_proposed)),
        "completeness": float(completeness_score(labels_expert, labels_proposed)),
    }


# ========================================================================
# Cluster breakdown helpers
# ========================================================================


def _cluster_breakdown(
    labels_proposed: np.ndarray,
    metadata: pd.DataFrame,
    defect_type_col: str,
    expert_group_col: str,
) -> pd.DataFrame:
    """Build a per-cluster summary DataFrame.

    For each proposed cluster, compute:
      * ``cluster_id`` — cluster label.
      * ``size`` — number of samples.
      * ``dominant_type`` — most frequent defect type.
      * ``dominant_group`` — most frequent expert group.
      * ``purity`` — fraction of samples belonging to the dominant group.
      * ``n_types`` — number of distinct defect types.
      * ``n_groups`` — number of distinct expert groups.
    """
    records: List[Dict[str, Any]] = []
    for cid in sorted(np.unique(labels_proposed)):
        mask = labels_proposed == cid
        sub = metadata.loc[mask]
        size = int(mask.sum())

        type_counts = sub[defect_type_col].value_counts()
        group_counts = sub[expert_group_col].value_counts()

        records.append(
            {
                "cluster_id": cid,
                "size": size,
                "dominant_type": type_counts.index[0],
                "dominant_type_frac": float(type_counts.iloc[0]) / size,
                "dominant_group": group_counts.index[0],
                "dominant_group_frac": float(group_counts.iloc[0]) / size,
                "purity": float(group_counts.iloc[0]) / size,
                "n_types": int(type_counts.shape[0]),
                "n_groups": int(group_counts.shape[0]),
            }
        )
    return pd.DataFrame(records)


def _find_split_groups(
    labels_proposed: np.ndarray,
    expert_labels: np.ndarray,
    min_clusters: int = 2,
) -> List[Dict[str, Any]]:
    """Identify expert groups whose members are spread across many clusters.

    An expert group is *split* when its members appear in ``>= min_clusters``
    proposed clusters.

    Returns
    -------
    list of dict
        Each dict has keys: ``expert_group``, ``n_clusters``,
        ``cluster_distribution`` (Counter mapping cluster_id -> count).
    """
    group_to_clusters: Dict[Any, Counter] = defaultdict(Counter)
    for label, group in zip(labels_proposed, expert_labels):
        group_to_clusters[group][label] += 1

    splits: List[Dict[str, Any]] = []
    for group, distribution in sorted(group_to_clusters.items(), key=lambda x: x[0]):
        if len(distribution) >= min_clusters:
            splits.append(
                {
                    "expert_group": group,
                    "n_clusters": len(distribution),
                    "cluster_distribution": dict(distribution),
                }
            )
    return splits


def _find_merge_candidates(
    labels_proposed: np.ndarray,
    expert_labels: np.ndarray,
    overlap_threshold: float = 0.3,
) -> List[Dict[str, Any]]:
    """Find pairs of expert groups that overlap heavily in the same cluster.

    Two groups are *merge candidates* when a sizeable fraction of both groups
    lands in the same cluster.

    Parameters
    ----------
    overlap_threshold : float
        Minimum fraction of *either* group that must co-occur in a single
        cluster for the pair to be flagged.

    Returns
    -------
    list of dict
        Each dict has keys: ``group_a``, ``group_b``, ``shared_cluster``,
        ``frac_a_in_cluster``, ``frac_b_in_cluster``.
    """
    # Build: expert_group -> { cluster_id: count }
    group_to_clusters: Dict[Any, Counter] = defaultdict(Counter)
    group_sizes: Counter = Counter()
    for label, group in zip(labels_proposed, expert_labels):
        group_to_clusters[group][label] += 1
        group_sizes[group] += 1

    unique_groups = sorted(group_to_clusters.keys())
    candidates: List[Dict[str, Any]] = []
    seen_pairs: set = set()

    for i, ga in enumerate(unique_groups):
        for gb in unique_groups[i + 1 :]:
            shared_clusters = set(group_to_clusters[ga]) & set(
                group_to_clusters[gb]
            )
            for cid in shared_clusters:
                frac_a = group_to_clusters[ga][cid] / group_sizes[ga]
                frac_b = group_to_clusters[gb][cid] / group_sizes[gb]
                if frac_a >= overlap_threshold or frac_b >= overlap_threshold:
                    pair_key = (ga, gb, cid)
                    if pair_key not in seen_pairs:
                        seen_pairs.add(pair_key)
                        candidates.append(
                            {
                                "group_a": ga,
                                "group_b": gb,
                                "shared_cluster": cid,
                                "frac_a_in_cluster": round(frac_a, 4),
                                "frac_b_in_cluster": round(frac_b, 4),
                            }
                        )
    return candidates


def _find_reclassification_candidates(
    labels_proposed: np.ndarray,
    metadata: pd.DataFrame,
    defect_type_col: str,
    expert_group_col: str,
    purity_threshold: float = 0.6,
) -> List[Dict[str, Any]]:
    """Flag defect types whose dominant cluster suggests a different group.

    A defect type is a *reclassification candidate* when:

    1. Most of its samples land in a single cluster, AND
    2. That cluster's dominant expert group differs from the defect type's
       current expert group.

    Parameters
    ----------
    purity_threshold : float
        Minimum fraction of the defect type that must land in the dominant
        cluster for it to be flagged.

    Returns
    -------
    list of dict
        Each dict: ``defect_type``, ``current_group``, ``suggested_group``,
        ``frac_in_dominant_cluster``.
    """
    candidates: List[Dict[str, Any]] = []
    df = metadata.copy()
    df["_proposed"] = labels_proposed

    for dtype, sub in df.groupby(defect_type_col):
        current_mode = sub[expert_group_col].mode()
        if current_mode.empty:
            continue
        current_group = current_mode.iloc[0]
        cluster_counts = sub["_proposed"].value_counts()
        if cluster_counts.empty:
            continue
        dominant_cluster = cluster_counts.index[0]
        frac = cluster_counts.iloc[0] / len(sub)

        if frac < purity_threshold:
            continue

        # What is the dominant expert group in that cluster?
        cluster_mask = df["_proposed"] == dominant_cluster
        cluster_group_mode = df.loc[cluster_mask, expert_group_col].mode()
        if cluster_group_mode.empty:
            continue
        cluster_group = cluster_group_mode.iloc[0]

        if cluster_group != current_group:
            candidates.append(
                {
                    "defect_type": dtype,
                    "current_group": current_group,
                    "suggested_group": cluster_group,
                    "frac_in_dominant_cluster": round(frac, 4),
                }
            )

    return candidates


# ========================================================================
# Public functions
# ========================================================================


def analyze_grouping(
    labels_proposed: np.ndarray,
    metadata: pd.DataFrame,
    features: np.ndarray,
    defect_type_col: str = "defect_type",
    expert_group_col: str = "expert_group",
) -> Dict[str, Any]:
    """Full analysis of proposed clustering vs expert grouping.

    This is the main entry point for post-clustering analysis.  It computes
    a rich set of metrics, breakdowns, and actionable recommendations.

    Parameters
    ----------
    labels_proposed : np.ndarray
        Proposed cluster labels, shape ``(N,)``.
    metadata : pd.DataFrame
        Must contain ``defect_type_col`` and ``expert_group_col``.
    features : np.ndarray
        Feature matrix ``(N, D)`` used for the silhouette score.
    defect_type_col : str
        Column name for the fine-grained defect type.
    expert_group_col : str
        Column name for the expert-assigned group.

    Returns
    -------
    dict
        ``'comparison_metrics'``
            Dict with ``nmi``, ``ari``, ``purity``, ``v_measure``,
            ``homogeneity``, ``completeness``, and ``silhouette``.
        ``'cluster_breakdown'``
            Per-cluster DataFrame (dominant type/group, purity, size, ...).
        ``'split_groups'``
            List of expert groups split across multiple clusters.
        ``'merge_candidates'``
            List of expert group pairs that cluster together.
        ``'reclassification_candidates'``
            List of defect types whose clustering suggests re-grouping.
        ``'mapping_table'``
            Detailed per-defect-type mapping DataFrame with recommendations.
    """
    labels_proposed = np.asarray(labels_proposed)
    expert_labels = metadata[expert_group_col].values

    # -- Metrics -----------------------------------------------------------
    comparison_metrics = compute_group_metrics(labels_proposed, expert_labels)

    # Silhouette score (may be expensive for large N, sample if needed).
    n = len(labels_proposed)
    n_unique = len(np.unique(labels_proposed))
    if n_unique > 1:
        if n > 50_000:
            rng = np.random.default_rng(42)
            sample_idx = rng.choice(n, size=50_000, replace=False)
            sil = float(
                silhouette_score(features[sample_idx], labels_proposed[sample_idx])
            )
        else:
            sil = float(silhouette_score(features, labels_proposed))
    else:
        sil = 0.0
    comparison_metrics["silhouette"] = sil

    # -- Cluster breakdown -------------------------------------------------
    cluster_bkdn = _cluster_breakdown(
        labels_proposed, metadata, defect_type_col, expert_group_col
    )

    # -- Split / merge / reclassify ----------------------------------------
    split_groups = _find_split_groups(labels_proposed, expert_labels)
    merge_candidates = _find_merge_candidates(labels_proposed, expert_labels)
    reclass_candidates = _find_reclassification_candidates(
        labels_proposed, metadata, defect_type_col, expert_group_col
    )

    # -- Mapping table -----------------------------------------------------
    mapping_table = generate_mapping_table(
        labels_proposed, metadata, defect_type_col, expert_group_col
    )

    return {
        "comparison_metrics": comparison_metrics,
        "cluster_breakdown": cluster_bkdn,
        "split_groups": split_groups,
        "merge_candidates": merge_candidates,
        "reclassification_candidates": reclass_candidates,
        "mapping_table": mapping_table,
    }


def generate_mapping_table(
    labels_proposed: np.ndarray,
    metadata: pd.DataFrame,
    defect_type_col: str = "defect_type",
    expert_group_col: str = "expert_group",
) -> pd.DataFrame:
    """Create a detailed defect-type mapping table with recommendations.

    For every unique ``defect_type`` the table records:

    * ``defect_type`` — the type label.
    * ``count`` — number of samples of this type.
    * ``expert_group`` — the expert-assigned group.
    * ``dominant_cluster`` — the proposed cluster that contains most samples.
    * ``frac_in_dominant`` — fraction in the dominant cluster.
    * ``n_clusters`` — number of distinct proposed clusters the type spans.
    * ``recommendation`` — one of ``"keep"``, ``"merge"``, ``"split"``,
      or ``"reclassify"``.

    Decision logic for the recommendation:

    * **keep** — The defect type's expert group matches the dominant group
      in its dominant cluster, and most samples (>= 70 %) stay in one
      cluster.
    * **reclassify** — The dominant cluster's dominant expert group differs
      from the type's current group and >= 60 % of the type's samples are
      in that cluster.
    * **split** — The type's samples are scattered across >= 3 clusters
      with no single cluster holding >= 50 %.
    * **merge** — The type maps cleanly to one cluster but that cluster
      contains another expert group at >= 30 % representation.

    Parameters
    ----------
    labels_proposed : np.ndarray
        Proposed cluster labels, shape ``(N,)``.
    metadata : pd.DataFrame
        Must contain ``defect_type_col`` and ``expert_group_col``.
    defect_type_col : str
        Column for the defect type.
    expert_group_col : str
        Column for the expert group.

    Returns
    -------
    pd.DataFrame
        One row per defect type.
    """
    labels_proposed = np.asarray(labels_proposed)
    df = metadata.copy()
    df["_proposed"] = labels_proposed

    records: List[Dict[str, Any]] = []

    for dtype, sub in df.groupby(defect_type_col):
        count = len(sub)
        current_group = sub[expert_group_col].mode().iloc[0]

        cluster_counts = sub["_proposed"].value_counts()
        dominant_cluster = cluster_counts.index[0]
        frac_in_dominant = cluster_counts.iloc[0] / count
        n_clusters = len(cluster_counts)

        # Determine the dominant expert group in the dominant cluster.
        cluster_mask = df["_proposed"] == dominant_cluster
        cluster_group_counts = df.loc[cluster_mask, expert_group_col].value_counts()
        dominant_cluster_group = cluster_group_counts.index[0]

        # --- Recommendation logic -----------------------------------------
        if dominant_cluster_group != current_group and frac_in_dominant >= 0.6:
            recommendation = "reclassify"
        elif n_clusters >= 3 and frac_in_dominant < 0.5:
            recommendation = "split"
        elif frac_in_dominant >= 0.7 and dominant_cluster_group == current_group:
            # Check if another group is well-represented in the same cluster.
            if len(cluster_group_counts) > 1:
                second_group_frac = (
                    cluster_group_counts.iloc[1] / cluster_group_counts.sum()
                )
                if second_group_frac >= 0.3:
                    recommendation = "merge"
                else:
                    recommendation = "keep"
            else:
                recommendation = "keep"
        else:
            recommendation = "keep"

        records.append(
            {
                "defect_type": dtype,
                "count": count,
                "expert_group": current_group,
                "dominant_cluster": dominant_cluster,
                "frac_in_dominant": round(frac_in_dominant, 4),
                "n_clusters": n_clusters,
                "dominant_cluster_group": dominant_cluster_group,
                "recommendation": recommendation,
            }
        )

    return (
        pd.DataFrame(records)
        .sort_values(["recommendation", "defect_type"])
        .reset_index(drop=True)
    )


#: Restarts of one k-means run (``n_init``), as in the rest of the package.
_KMEANS_N_INIT = 10


def _kmeans_labels(X: np.ndarray, k: int, seed: int) -> np.ndarray:
    return KMeans(n_clusters=k, random_state=seed, n_init=_KMEANS_N_INIT).fit_predict(X)


def compare_representations(
    labels_true: np.ndarray,
    representations: Dict[str, np.ndarray],
    k: int,
    baseline: str,
    n_seeds: int = 20,
    n_bootstrap: int = 1000,
    alpha: float = 0.05,
    random_state: int = 42,
    silhouette_sample: int = 2000,
    compare: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Cluster each representation with k-means and compare its NMI with the baseline's.

    Each representation is clustered ``n_seeds`` times, by ``KMeans(k, n_init=10)``
    with the seeds ``random_state``, ``random_state + 1``, and so on, the same seeds for
    every representation. ``nmi`` and ``ari`` (against ``labels_true``) and
    ``silhouette`` are means over the seeds; ``nmi_seed_min`` and ``nmi_seed_max`` give
    the range of the NMI over them. The silhouette is computed on a random subsample of
    at most ``silhouette_sample`` items, the same for every clustering.

    ``delta_nmi`` is a representation's mean NMI minus the baseline's. The
    representations named in ``compare`` (all but the baseline by default) get an
    interval of level ``1 - alpha`` for it, from a bootstrap of the whole procedure:
    each of the ``n_bootstrap`` resamples draws the items with replacement and one
    k-means seed, the same for every representation, fits every clustering again on the
    drawn items and takes the difference of the NMIs. The refit matters: on NEU-DET, over
    200 resamples, the gain of the fused features over the CNN features has a standard
    deviation of 0.0113 when both clusterings are fitted again and of 0.0033 when they
    are kept fixed, so an interval with the clusterings fixed is far too narrow. One seed per
    resample, where the estimate averages ``n_seeds`` seeds, makes the interval slightly
    wider than it needs to be. The interval is the basic bootstrap interval, from
    2 * delta minus the upper quantile of the resampled gains to 2 * delta minus the
    lower one: the NMI of a resample is biased (repeated items add apparent
    dependence), and the basic interval removes such a bias to first order, where the
    percentile interval would carry it. Each resample costs one k-means fit per
    representation compared, plus one for the baseline.

    Returns one row per representation, in the order given, with the columns
    ``representation, nmi, nmi_seed_min, nmi_seed_max, ari, silhouette, n_features,
    delta_nmi, delta_ci_low, delta_ci_high, n_seeds, n_bootstrap``. The interval is NaN
    for the baseline, for a representation not compared, and for every representation
    when ``n_bootstrap`` is 0.
    """
    from sklearn.metrics import pairwise_distances  # local import: keeps module load light

    names = list(representations)
    if baseline not in representations:
        raise ValueError(f"the baseline {baseline!r} is not one of the representations {names}")
    compare = [r for r in names if r != baseline] if compare is None else list(compare)
    wrong = [r for r in compare if r not in representations or r == baseline]
    if wrong:
        raise ValueError(f"cannot compare {wrong} with the baseline {baseline!r}")
    if n_seeds < 1:
        raise ValueError(f"n_seeds must be at least 1, got {n_seeds}")
    if n_bootstrap < 0:
        raise ValueError(f"n_bootstrap must be at least 0, got {n_bootstrap}")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    y = np.unique(np.asarray(labels_true), return_inverse=True)[1].ravel()
    n = y.size
    subsample_seq, bootstrap_seq = np.random.SeedSequence(random_state).spawn(2)
    if n > silhouette_sample:
        sub = np.sort(np.random.default_rng(subsample_seq).choice(n, silhouette_sample, replace=False))
    else:
        sub = np.arange(n)

    # ---- Cluster every representation with every seed, on all the items ----
    data: Dict[str, np.ndarray] = {}
    rows: List[Dict[str, Any]] = []
    for name in names:
        X = np.ascontiguousarray(representations[name], dtype=np.float32)
        if X.ndim != 2 or X.shape[0] != n:
            raise ValueError(f"{name}: expected {n} rows of features, got the shape {X.shape}")
        data[name] = X
        distances = pairwise_distances(X[sub])
        nmi, ari, sil = [], [], []
        for s in range(n_seeds):
            pred = _kmeans_labels(X, k, random_state + s)
            nmi.append(normalized_mutual_info_score(y, pred))
            ari.append(adjusted_rand_score(y, pred))
            n_labels = np.unique(pred[sub]).size
            sil.append(silhouette_score(distances, pred[sub], metric="precomputed")
                       if 2 <= n_labels <= sub.size - 1 else np.nan)
        rows.append({"representation": name, "nmi": float(np.mean(nmi)),
                     "nmi_seed_min": float(np.min(nmi)), "nmi_seed_max": float(np.max(nmi)),
                     "ari": float(np.mean(ari)), "silhouette": float(np.mean(sil)),
                     "n_features": int(X.shape[1])})
    table = pd.DataFrame(rows)
    table["delta_nmi"] = table["nmi"] - table.loc[names.index(baseline), "nmi"]
    table["delta_ci_low"] = np.nan
    table["delta_ci_high"] = np.nan

    # ---- Bootstrap of the whole procedure: resample, refit, difference ----
    if n_bootstrap > 0 and compare:
        rng = np.random.default_rng(bootstrap_seq)
        gains = np.empty((n_bootstrap, len(compare)))
        for b in range(n_bootstrap):
            idx = rng.integers(0, n, n)
            seed = int(rng.integers(0, 2**31 - 1))
            y_b = y[idx]
            base_nmi = normalized_mutual_info_score(y_b, _kmeans_labels(data[baseline][idx], k, seed))
            for j, name in enumerate(compare):
                pred = _kmeans_labels(data[name][idx], k, seed)
                gains[b, j] = normalized_mutual_info_score(y_b, pred) - base_nmi
        # The quantiles at the (B + 1) p-th of the B gains ("weibull"), as Davison and
        # Hinkley (1997, ch. 5) take them. np.quantile's default puts them about one gain
        # inside: at B = 100, 3.4% instead of 2.5% in each tail, a 93% interval.
        q_low, q_high = np.quantile(gains, [alpha / 2.0, 1.0 - alpha / 2.0], axis=0,
                                    method="weibull")
        for j, name in enumerate(compare):
            i = names.index(name)
            delta = table.loc[i, "delta_nmi"]
            table.loc[i, "delta_ci_low"] = 2.0 * delta - q_high[j]
            table.loc[i, "delta_ci_high"] = 2.0 * delta - q_low[j]
    table["n_seeds"] = n_seeds
    table["n_bootstrap"] = n_bootstrap
    return table


def run_ablation(
    cnn_features: np.ndarray,
    seg_features: Optional[np.ndarray],
    labels_expert: np.ndarray,
    k: int,
    random_state: int = 42,
    n_bootstrap: int = 1000,
    fusion_pca_variance: float = 0.95,
    cnn_pca_components: int = 50,
    n_seeds: int = 20,
) -> pd.DataFrame:
    """Test hypothesis H2: do interpretable morphology descriptors add NMI?

    This is the **honest** ablation.  The previous version concatenated the
    z-scored 960-D CNN block with the 48-D segmentation block *without PCA*
    (``np.hstack``), so the 960 CNN dimensions swamped the 48 morphology
    dimensions and the "combined" row scored *below* CNN-only — the exact
    inverse of the report's claim.  That naïve path is kept here as the
    ``concat_naive`` row precisely to show *why* block-scaling + PCA matters;
    the ``fusion_block_pca`` row runs the production
    :func:`defect_clustering.features.feature_fusion.fuse_features`
    (``concat_scale`` + PCA) that the report actually describes, which is the
    only configuration in which H2 can be fairly tested.

    Rows produced (each clustered by the same ``n_seeds`` k-means runs,
    :func:`compare_representations`):

    * ``cnn_only``         — ``StandardScaler(cnn)`` → PCA(``cnn_pca_components``)
    * ``seg_only``         — ``StandardScaler(seg)`` (48-D, no PCA)
    * ``concat_naive``     — ``hstack(z(cnn), z(seg))``, **no PCA** (the wrong path)
    * ``fusion_block_pca`` — ``fuse_features(concat_scale, pca_variance)``  ← H2 test
    * ``weighted_08_02``   — ``fuse_features(cnn_w=0.8, seg_w=0.2, pca)``

    ``nmi``, ``ari`` and ``silhouette`` are means over the seeds, and
    ``delta_nmi_vs_cnn`` is the gain over ``cnn_only``. The ``fusion_block_pca``
    row, the one H2 tests, also gets the 95% interval of its gain from a bootstrap
    that resamples the images and fits the clusterings again (``delta_ci_low``,
    ``delta_ci_high``); the other rows do not, as each one would add a k-means
    fit per resample. H2 verdict: :func:`h2_verdict` applies the rule to this
    table, PASSED iff ``fusion_block_pca.delta_ci_low > 0`` **and**
    ``delta_nmi_vs_cnn >= 0.03``.

    Returns
    -------
    pd.DataFrame
        Columns: ``feature_set, nmi, nmi_seed_min, nmi_seed_max, ari,
        silhouette, n_features, delta_nmi_vs_cnn, delta_ci_low, delta_ci_high,
        n_seeds, n_bootstrap``, rounded to 4 decimals.  Numbers here are the
        single source of truth for the report's H2 table — never hand-edit.
    """
    from sklearn.decomposition import PCA  # local import: keeps module load light

    # ---- Build each feature representation ----
    reps: "OrderedDict[str, np.ndarray]" = OrderedDict()

    # cnn_only: standardise then PCA (comparable, dense representation)
    cnn_z = StandardScaler().fit_transform(cnn_features)
    n_comp = min(cnn_pca_components, cnn_z.shape[1], cnn_z.shape[0])
    reps["cnn_only"] = PCA(n_components=n_comp, random_state=random_state).fit_transform(cnn_z)

    if seg_features is not None:
        seg_z = StandardScaler().fit_transform(seg_features)
        reps["seg_only"] = seg_z

        # concat_naive: the WRONG path (no PCA) — proves block-scaling matters
        reps["concat_naive"] = np.hstack([cnn_z, seg_z])

        # fusion_block_pca: the production path the report describes (H2 test)
        from defect_clustering.features.feature_fusion import fuse_features

        fused, _ = fuse_features(
            cnn_features,
            seg_features,
            method="concat_scale",
            pca_variance=fusion_pca_variance,
            cnn_weight=1.0,
            seg_weight=1.0,
            random_state=random_state,
        )
        reps["fusion_block_pca"] = fused

        weighted, _ = fuse_features(
            cnn_features,
            seg_features,
            method="concat_scale",
            pca_variance=fusion_pca_variance,
            cnn_weight=0.8,
            seg_weight=0.2,
            random_state=random_state,
        )
        reps["weighted_08_02"] = weighted

    # ---- Cluster & score each, against cnn_only ----
    df = compare_representations(
        labels_expert, reps, k, baseline="cnn_only", n_seeds=n_seeds,
        n_bootstrap=n_bootstrap, random_state=random_state,
        compare=[r for r in ("fusion_block_pca",) if r in reps],
    ).rename(columns={"representation": "feature_set", "delta_nmi": "delta_nmi_vs_cnn"})
    for col in ("nmi", "nmi_seed_min", "nmi_seed_max", "ari", "silhouette",
                "delta_nmi_vs_cnn", "delta_ci_low", "delta_ci_high"):
        df[col] = df[col].round(4)
    return df


#: Minimum NMI gain of the fusion over CNN-only for H2 to pass.
H2_MIN_GAIN: float = 0.03


def h2_verdict(ablation: pd.DataFrame, min_gain: float = H2_MIN_GAIN) -> Dict[str, Any]:
    """Apply the H2 decision rule to a :func:`run_ablation` table.

    H2 passes iff the gain of ``fusion_block_pca`` over ``cnn_only``
    (``delta_nmi_vs_cnn``, a difference of NMIs averaged over the k-means seeds)
    is at least ``min_gain`` **and** the lower bound of its bootstrap interval
    (``delta_ci_low``, :func:`compare_representations`) is above 0. A missing
    interval (``n_bootstrap=0`` gives NaN) fails the rule. The rule this replaces
    compared a bootstrap interval of the fusion NMI, with one seed and the
    clustering fixed, with the CNN-only point estimate: it did not test the
    difference, and it left out the variation of the fit and of the seed.

    Returns the inputs of the decision, the two sub-criteria and ``passed``.
    Raises ``ValueError`` if the ``cnn_only`` or ``fusion_block_pca`` row is
    missing (a CNN-only ablation has no fusion row), and ``KeyError`` if a
    needed column is missing.
    """
    rows = ablation.set_index("feature_set") if "feature_set" in ablation.columns else ablation
    missing = [r for r in ("cnn_only", "fusion_block_pca") if r not in rows.index]
    if missing:
        raise ValueError(f"ablation table lacks the rows {missing}")
    fusion = rows.loc["fusion_block_pca"]
    gain = float(fusion["delta_nmi_vs_cnn"])
    ci = [float(fusion["delta_ci_low"]), float(fusion["delta_ci_high"])]
    ci_low_above_zero = bool(ci[0] > 0.0)
    gain_ok = bool(gain >= min_gain)
    return {
        "cnn_nmi": float(rows.loc["cnn_only", "nmi"]),
        "fusion_nmi": float(fusion["nmi"]),
        "delta_nmi": gain,
        "delta_ci": ci,
        "min_gain": min_gain,
        "ci_low_above_zero": ci_low_above_zero,
        "gain_ok": gain_ok,
        "passed": ci_low_above_zero and gain_ok,
    }
