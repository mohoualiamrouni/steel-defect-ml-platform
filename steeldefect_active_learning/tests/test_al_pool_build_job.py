"""The active-learning pool-build job's choices, without Spark: the strategy it runs, the
candidates it selects and the scores it reports.

The job used to call cluster_embeddings with a keyword it does not take (a TypeError on
every run), to resolve "auto" as if nothing were labeled, and to report diversity and
anomaly scores of 0.0 that it never computed. Its Spark write is tested in
test_al_pool_build_spark.py.
"""
import importlib

import numpy as np
import pandas as pd
import pytest

job = importlib.import_module("steeldefect_active_learning.databricks.01_al_pool_build")


def _pool(n=60, dim=16, seed=0):
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(4, dim)) * 4
    vectors = centres[np.arange(n) % 4] + rng.normal(size=(n, dim))
    return pd.DataFrame({
        "segmentation_id": [f"seg-{i:03d}" for i in range(n)],
        "image_id": [f"img-{i:03d}" for i in range(n)],
        "crop_uri": [f"crops/{i}.png" for i in range(n)],
        "cnn_vector": list(vectors.astype(np.float32)),
        "steeldefect_class_conf": rng.uniform(0.3, 0.99, n).astype(np.float32),
        "expert_group_id": np.arange(n) % 4,
        "defect_type": ["scratch"] * n,
    })


@pytest.mark.parametrize("strategy", job.JOB_METHODS)
def test_an_explicit_strategy_runs_as_given(strategy):
    assert job.resolve_strategy(strategy, budget=50, labeled={}) == strategy


@pytest.mark.parametrize("strategy", ["badge", "batchbald", "powerbald", "similar", "cal",
                                      "entropy"])
def test_a_strategy_that_needs_the_model_is_refused(strategy):
    with pytest.raises(ValueError, match="cannot run"):
        job.resolve_strategy(strategy, budget=50, labeled={})


@pytest.mark.parametrize("labeled, expected", [
    ({}, "typiclust"),                                      # cold start
    ({g: 1 for g in range(28)}, "typiclust"),               # 28 < 2 x 28
    ({g: 3 for g in range(28)}, "stratified"),              # BADGE's phase: it needs the model
    ({g: 20 for g in range(28)}, "stratified"),             # balanced exploitation
    ({**{g: 5 for g in range(27)}, 27: 400}, "stratified"),  # SIMILAR's phase, imbalanced
])
def test_auto_follows_the_labeled_counts(labeled, expected):
    # The job passed n_labeled=0: every run was a cold start, whatever had been labeled.
    assert job.resolve_strategy("auto", budget=50, labeled=labeled, n_classes=28) == expected


@pytest.mark.parametrize("strategy", job.JOB_METHODS)
def test_each_method_selects_the_budget_and_reports_only_what_it_computed(strategy):
    pool = _pool()
    out = job.score_and_select(pool, budget=12, strategy=strategy, n_classes=4)
    assert len(out) == 12 and out["segmentation_id"].is_unique
    assert set(out["strategy"]) == {strategy} and out["rank"].tolist() == list(range(12))
    by_id = pool.set_index("segmentation_id")
    assert (out["image_id"] == by_id.loc[out["segmentation_id"], "image_id"].to_numpy()).all()
    expected = 1.0 - by_id.loc[out["segmentation_id"], "steeldefect_class_conf"].to_numpy()
    np.testing.assert_allclose(out["score_uncertainty"].to_numpy(dtype=float), expected,
                               rtol=1e-6)
    assert out[["score_diversity", "score_anomaly", "score_total"]].isna().all().all()


def test_a_method_outside_the_job_is_refused_before_any_work():
    with pytest.raises(ValueError, match="not one of"):
        job.score_and_select(_pool(), budget=5, strategy="badge")


def test_a_pool_that_repeats_a_segmentation_is_refused():
    pool = _pool(n=10)
    pool.loc[3, "segmentation_id"] = pool.loc[2, "segmentation_id"]
    with pytest.raises(ValueError, match="repeats"):
        job.score_and_select(pool, budget=5, strategy="typiclust")


def test_numpy_values_become_python_values_and_nan_becomes_null():
    assert job._plain(np.bool_(True)) is True and type(job._plain(np.int64(3))) is int
    assert job._plain(np.float32(np.nan)) is None and job._plain(None) is None
    assert job._plain("seg-1") == "seg-1"
