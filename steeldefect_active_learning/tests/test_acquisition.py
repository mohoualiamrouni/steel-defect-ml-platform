"""Unit tests for AL acquisition strategies and dispatcher routing."""
from __future__ import annotations

import numpy as np
import pytest

from steeldefect_active_learning.active_learning.candidate_selector import (
    _auto_budget_strategy,
    select_candidates,
)


@pytest.fixture
def synthetic_pool(rng):
    n = 200
    paths = [f"img_{i:04d}.png" for i in range(n)]
    embeddings = {p: rng.normal(0.0, 1.0, size=16).astype(np.float32) for p in paths}
    uncertainty = {p: float(rng.uniform()) for p in paths}
    clusters = {p: int(rng.integers(0, 5)) for p in paths}
    label_probs = {p: rng.dirichlet(np.ones(11)).astype(np.float32) for p in paths}
    return paths, embeddings, uncertainty, clusters, label_probs


def _former_stratified(unc, clusters, budget):
    """The stratified selection before the shortfall was shared again (for comparison)."""
    import pandas as pd

    df = pd.DataFrame({"path": list(unc), "uncertainty": list(unc.values()),
                       "cluster": [clusters[p] for p in unc]})
    df = df.sort_values("uncertainty", ascending=False)
    ids = sorted(df["cluster"].unique())
    base, remainder = divmod(budget, len(ids))
    top = (df.groupby("cluster")["uncertainty"].mean().sort_values(ascending=False)
           .index[:remainder].tolist())
    out = []
    for c in ids:
        out.extend(df[df["cluster"] == c].head(base + (c in top))["path"].tolist())
    return out


class TestStratifiedSelect:
    def test_respects_budget(self, synthetic_pool):
        _, _, unc, clusters, _ = synthetic_pool
        out = select_candidates(unc, clusters, labeling_budget=20, method="stratified")
        assert len(out) == 20

    def test_no_duplicates(self, synthetic_pool):
        _, _, unc, clusters, _ = synthetic_pool
        out = select_candidates(unc, clusters, labeling_budget=20, method="stratified")
        assert len(set(out)) == len(out)

    def test_a_small_cluster_hands_its_shortfall_on(self):
        # A cluster of 1 image and one of 10, a budget of 6: the singleton gives its one
        # image and the other cluster the 5 most uncertain of its own. It returned 4.
        unc = {"lone": 0.2, **{f"b{i}": i / 10 for i in range(10)}}
        clusters = {"lone": 0, **{f"b{i}": 1 for i in range(10)}}
        out = select_candidates(unc, clusters, labeling_budget=6, method="stratified")
        assert out == ["lone", "b9", "b8", "b7", "b6", "b5"]

    def test_the_shortfall_goes_first_to_the_most_uncertain_clusters(self):
        # Budget 9 over clusters of 1, 10 and 10: 3 each, then the singleton's 2 are shared
        # again, one each to the two others.
        unc = {"lone": 0.5, **{f"a{i}": 0.1 + i / 100 for i in range(10)},
               **{f"b{i}": 0.6 + i / 100 for i in range(10)}}
        clusters = {"lone": 0, **{f"a{i}": 1 for i in range(10)},
                    **{f"b{i}": 2 for i in range(10)}}
        out = select_candidates(unc, clusters, labeling_budget=9, method="stratified")
        assert len(out) == 9 and "lone" in out
        assert sum(p.startswith("a") for p in out) == 4 and sum(p.startswith("b") for p in out) == 4

    def test_a_budget_above_the_pool_returns_every_image(self):
        unc = {f"x{i}": i / 5 for i in range(5)}
        out = select_candidates(unc, {p: i % 2 for i, p in enumerate(unc)},
                                labeling_budget=50, method="stratified")
        assert sorted(out) == sorted(unc)

    def test_the_selection_is_unchanged_when_no_cluster_falls_short(self, synthetic_pool):
        _, _, unc, clusters, _ = synthetic_pool
        for budget in (7, 20, 33):
            assert select_candidates(unc, clusters, labeling_budget=budget,
                                     method="stratified") == _former_stratified(unc, clusters, budget)


class TestSubmodularSimilar:
    def test_returns_unique_paths(self, synthetic_pool):
        _, embeddings, unc, clusters, _ = synthetic_pool
        out = select_candidates(
            unc, clusters,
            labeling_budget=15,
            method="similar_submodular",
            embeddings_dict=embeddings,
        )
        assert len(out) == 15
        assert len(set(out)) == 15

    def test_requires_embeddings(self, synthetic_pool):
        _, _, unc, clusters, _ = synthetic_pool
        with pytest.raises(ValueError):
            select_candidates(
                unc, clusters,
                labeling_budget=10,
                method="similar_submodular",
                embeddings_dict=None,
            )


class TestTypiClust:
    def test_a_cluster_of_one_image_gives_that_image(self, rng):
        # Two tight blobs and one far outlier: k-means with 3 clusters isolates the
        # outlier, and asking 2 neighbours of a one-image cluster used to raise.
        X = np.vstack([rng.normal(0.0, 0.1, size=(20, 4)),
                       rng.normal(0.0, 0.1, size=(20, 4)) + 5.0,
                       [[50.0, 50.0, 50.0, 50.0]]])
        embeddings = {f"p{i}": x for i, x in enumerate(X)}
        out = select_candidates({p: 0.0 for p in embeddings}, {}, labeling_budget=3,
                                method="typiclust", embeddings_dict=embeddings)
        assert len(set(out)) == 3
        assert "p40" in out
        assert sum(int(p[1:]) < 20 for p in out) == 1


class TestAutoBudgetStrategy:
    def test_phase_1_cold_start(self):
        method = _auto_budget_strategy(budget=10, n_labeled=5, n_classes=11)
        assert method == "typiclust"

    def test_phase_2_exploration(self):
        method = _auto_budget_strategy(budget=10, n_labeled=50, n_classes=11)
        assert method == "badge"

    def test_phase_3_imbalanced(self):
        # 10×11 = 110 → phase 3
        counts = {0: 100, 1: 5, 2: 5}
        method = _auto_budget_strategy(
            budget=10, n_labeled=200, class_counts=counts, n_classes=11,
        )
        assert method == "similar"

    def test_phase_3_balanced(self):
        counts = {c: 20 for c in range(11)}
        method = _auto_budget_strategy(
            budget=10, n_labeled=220, class_counts=counts, n_classes=11,
        )
        assert method == "stratified"

    def test_family_adaptive_routes_typiclust_when_a_class_is_starved(self):
        # Class 5 ("rare") has only seen 1 sample; target is 4. Phase 1 must
        # not exit until every class has ≥ 2 × target.
        counts = {c: 100 for c in range(11)}
        counts[5] = 1
        targets = [10] * 11
        targets[5] = 4   # rare class needs less to satisfy 2x but is still starved
        method = _auto_budget_strategy(
            budget=10,
            n_labeled=sum(counts.values()),
            class_counts=counts,
            n_classes=11,
            target_per_class=targets,
        )
        assert method == "typiclust"

    def test_family_adaptive_target_length_validated(self):
        with pytest.raises(ValueError):
            _auto_budget_strategy(
                budget=10,
                n_labeled=100,
                class_counts={c: 10 for c in range(11)},
                n_classes=11,
                target_per_class=[10, 10, 10],  # wrong length
            )
