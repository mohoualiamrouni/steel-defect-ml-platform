"""The H2 decision rule, applied to run_ablation tables."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from defect_clustering.analysis.group_analysis import H2_MIN_GAIN, h2_verdict, run_ablation

REPO_ROOT = Path(__file__).resolve().parents[2]


def _table(cnn_nmi, fusion_nmi, ci_low, ci_high, delta=None):
    """Minimal run_ablation table: the two rows the rule reads.

    ``ci_low`` and ``ci_high`` bound the gain of the fusion over CNN-only. ``delta``
    defaults to the difference of the two NMIs. Pass the stored value when there is
    one: run_ablation rounds the unrounded difference, which can differ by 1e-4 from
    the difference of the rounded NMIs.
    """
    if delta is None:
        delta = round(fusion_nmi - cnn_nmi, 4)
    return pd.DataFrame([
        {"feature_set": "cnn_only", "nmi": cnn_nmi, "delta_nmi_vs_cnn": 0.0,
         "delta_ci_low": float("nan"), "delta_ci_high": float("nan")},
        {"feature_set": "fusion_block_pca", "nmi": fusion_nmi, "delta_nmi_vs_cnn": delta,
         "delta_ci_low": ci_low, "delta_ci_high": ci_high},
    ])


def test_passes_when_the_gain_is_large_and_its_ci_excludes_zero():
    v = h2_verdict(_table(0.6947, 0.7985, 0.0950, 0.1120))
    assert v["ci_low_above_zero"] and v["gain_ok"] and v["passed"]


def test_fails_on_the_neu_det_numbers():
    # 20 seeds, 1,000 refitted resamples: the gain is below 0.03 and its interval holds 0.
    v = h2_verdict(_table(0.8757, 0.8821, -0.0143, 0.0186))
    assert not v["ci_low_above_zero"] and not v["gain_ok"] and not v["passed"]


def test_needs_the_minimum_gain_even_when_the_ci_excludes_zero():
    v = h2_verdict(_table(0.70, 0.72, 0.005, 0.035))
    assert v["ci_low_above_zero"] and not v["gain_ok"] and not v["passed"]


def test_gain_threshold_is_inclusive():
    v = h2_verdict(_table(0.70, 0.73, 0.01, 0.05))
    assert v["delta_nmi"] == pytest.approx(H2_MIN_GAIN)
    assert v["passed"]


def test_the_ci_alone_can_fail_the_rule():
    v = h2_verdict(_table(0.70, 0.75, -0.01, 0.11))
    assert not v["ci_low_above_zero"] and v["gain_ok"] and not v["passed"]


def test_a_ci_bound_at_zero_fails():
    v = h2_verdict(_table(0.70, 0.75, 0.0, 0.10))
    assert not v["ci_low_above_zero"] and not v["passed"]


def test_a_missing_ci_fails_the_rule():
    v = h2_verdict(_table(0.70, 0.80, float("nan"), float("nan")))
    assert not v["passed"]


def test_missing_rows_raise():
    with pytest.raises(ValueError, match="fusion_block_pca"):
        h2_verdict(_table(0.70, 0.80, 0.09, 0.11).iloc[:1])


def test_a_table_without_the_gain_interval_raises():
    # Tables written before the gain had an interval held nmi_ci_low / nmi_ci_high instead.
    old = _table(0.70, 0.80, 0.09, 0.11).drop(columns=["delta_ci_low", "delta_ci_high"])
    with pytest.raises(KeyError):
        h2_verdict(old)


def test_tracked_neu_summary_matches_the_rule():
    """The verdict stored in the tracked NEU summary follows from its own numbers."""
    summary = REPO_ROOT / "results" / "neu" / "outputs_neu_p1p2_summary.json"
    p2 = json.loads(summary.read_text(encoding="utf-8"))["P2_H2"]
    lo, hi = p2["delta_ci"]
    # The stored gain is rounded from the unrounded difference: within 1e-4 of the rounded NMIs.
    assert abs(p2["delta_nmi"] - (p2["fusion_nmi"] - p2["cnn_only_nmi"])) <= 1.5e-4
    v = h2_verdict(_table(p2["cnn_only_nmi"], p2["fusion_nmi"], lo, hi, delta=p2["delta_nmi"]))
    assert v["passed"] == p2["H2_pass"]


def test_applies_to_a_real_run_ablation_table():
    rng = np.random.default_rng(0)
    labels = np.repeat(np.arange(3), 40)
    cnn = rng.normal(size=(120, 12)) + labels[:, None] * 2.0
    seg = rng.normal(size=(120, 6)) + labels[:, None] * 1.5
    table = run_ablation(cnn_features=cnn, seg_features=seg, labels_expert=labels,
                         k=3, random_state=0, n_bootstrap=50, n_seeds=3)
    assert list(table["feature_set"]) == ["cnn_only", "seg_only", "concat_naive",
                                          "fusion_block_pca", "weighted_08_02"]
    assert table.iloc[0][["delta_ci_low", "delta_ci_high"]].isna().all()  # the baseline
    assert ((table["nmi_seed_min"] <= table["nmi"]) & (table["nmi"] <= table["nmi_seed_max"])).all()
    v = h2_verdict(table)
    assert {"cnn_nmi", "fusion_nmi", "delta_nmi", "delta_ci", "passed"} <= set(v)
    assert isinstance(v["passed"], bool)
    assert v["delta_ci"][0] <= v["delta_ci"][1]
