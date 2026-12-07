"""The defect_clustering training, end to end, on a small synthetic set.

A subsampled run fits on part of the images, then assigns all of them: in CNN-only
and UMAP runs the assignments used to fall back to the subsample.
"""
import contextlib
import io

import numpy as np
import pandas as pd
import pytest

from defect_clustering.pipeline.train_pipeline import run_training
from defect_clustering.tests.synthetic_set import small_config


@pytest.mark.e2e
@pytest.mark.parametrize("mode", ["fused", "cnn_only", "umap"])
def test_a_subsampled_run_assigns_every_image(small_synthetic_set, tmp_path, mode):
    syn = small_synthetic_set
    n_images = len(pd.read_csv(syn / "metadata.csv"))
    config = small_config(syn, out=tmp_path / "out", subsample_n=n_images // 2,
                          use_segmentation_features=(mode != "cnn_only"),
                          umap_embed_for_clustering=(mode == "umap"), umap_n_components=5)
    with contextlib.redirect_stdout(io.StringIO()):
        summary = run_training(config=config)
    assert summary["failed_steps"] == []
    # Assigned like new images, the fitted ones land in their fitted clusters, except
    # under UMAP, whose transform does not reproduce its fit embedding.
    if mode == "umap":
        assert 0.0 <= summary["fitted_relabelled"] < 0.5
    else:
        assert summary["fitted_relabelled"] == 0.0

    out = tmp_path / "out"
    assignments = pd.read_csv(out / "cluster_assignments.csv")
    assert len(assignments) == n_images
    assert assignments["cluster_id"].notna().all()
    # The outlier flag exists for the fitted images only.
    fitted = set(np.load(out / "feature_matrix.npz")["image_ids"].astype(str))
    assert len(fitted) == n_images // 2
    has_flag = assignments["is_outlier"].notna()
    assert set(assignments.loc[has_flag, "image_id"].astype(str)) == fitted
