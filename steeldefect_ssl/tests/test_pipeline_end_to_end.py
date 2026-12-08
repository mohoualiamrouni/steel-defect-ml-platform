"""The P4 pipeline, end to end, on a tiny synthetic run: pools, pretraining, probes,
clustering uplift, open-set scoring, category discovery, continual learning, figures."""
import contextlib
import io
import json

import pytest

from steeldefect_ssl.config import from_dict
from steeldefect_ssl.data.pool_builder import PARAMS_FILE
from steeldefect_ssl.pipeline.run_pipeline import run_pipeline

FIGURES = ("ssl_loss_curve.png", "embedding_umap.png", "probe_bar.png",
           "clustering_uplift_bar.png", "openset_score_hist.png", "openset_roc_pr.png",
           "gcd_umap.png", "gcd_outliers.png", "continual_forgetting.png")


@pytest.mark.e2e
def test_a_tiny_run_goes_through_every_stage(tmp_path):
    out = tmp_path / "out"
    cfg = from_dict({
        # 48 px: the P1 generators need images of 42 px at least (MIN_IMAGE_SIZE).
        "data": {"image_dir": str(tmp_path / "pools"), "image_size": 48,
                 "n_total_unlabeled": 64, "n_labeled_per_class": 5, "n_eval_per_class": 4,
                 "stream_n": 40, "novel_frac_in_stream": 0.25, "seed": 0},
        "encoder": {"embed_dim": 32, "proj_dim": 32, "pred_dim": 16, "width": 8},
        "ssl": {"epochs": 1, "batch_size": 32, "checkpoint": str(out / "encoder.pt")},
        "discovery": {"k_range": [3, 8]},
        "eval": {"bootstrap_n": 10, "n_seeds": 2, "raw_pca_dim": 8, "knn_k": 3},
        "openset": {"knn_k": 3},
        "runtime": {"seed": 0, "fast_mode": False},
        "output": {"dir": str(out), "plots_dir": str(out / "plots"),
                   "reports_dir": str(out / "reports")},
    })
    with contextlib.redirect_stdout(io.StringIO()):
        metrics = run_pipeline(cfg)

    assert metrics["pools"]["unlabeled"] >= 64
    assert (tmp_path / "pools" / PARAMS_FILE).is_file()
    assert (out / "encoder.pt").stat().st_size > 0
    for name in ("pretrain_curve.csv", "probe_results.csv", "clustering_uplift.csv",
                 "openset_results.csv", "gcd_results.csv", "continual_results.csv"):
        assert (out / name).stat().st_size > 0, name
    saved = json.loads((out / "steeldefect_ssl_metrics.json").read_text(encoding="utf-8"))
    # Every stage reported; a one-epoch run need not pass the hypotheses.
    assert set(saved["h4_verdict"]) >= {
        "H4A_clustering_uplift", "H4A_probe_beats_baselines", "H4B_openset_auroc>=0.85",
        "H4B_openset_fpr95<=0.30", "H4_novel_recovered", "H4_no_forgetting"}
    assert {r["scorer"] for r in saved["openset_results"]} >= {
        "mahalanobis", "knn", "cos_proto", "energy", "random_init_features"}
    missing = [f for f in FIGURES if not (out / "plots" / f).is_file()]
    assert missing == []
