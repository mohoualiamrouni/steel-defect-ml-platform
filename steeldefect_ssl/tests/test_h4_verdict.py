"""The H4-A clustering rule of _h4_verdict, on rows shaped as compare_representations gives them."""
import pytest

from steeldefect_ssl.pipeline.run_pipeline import _h4_verdict


def _metrics(gain, ci_low):
    return {"config": {"openset": {"scorer": "energy"}},
            "clustering_uplift": [
                {"repr": "ssl", "nmi": 0.6, "delta_nmi_vs_pca": gain, "delta_ci_low": ci_low},
                {"repr": "raw_pixel_pca", "nmi": 0.6 - gain, "delta_nmi_vs_pca": 0.0,
                 "delta_ci_low": None}]}


@pytest.mark.parametrize("gain, ci_low, passed", [
    (0.08, 0.02, True),    # a large gain whose interval lies above 0
    (0.05, 0.01, True),    # the 0.05 threshold is inclusive
    (0.04, 0.01, False),   # the gain is too small
    (0.08, -0.01, False),  # the interval reaches below 0
    (0.08, 0.0, False),    # a bound at 0 is not above it
    (0.08, None, False),   # no interval (bootstrap_n = 0)
])
def test_the_h4a_clustering_rule(gain, ci_low, passed):
    assert _h4_verdict(_metrics(gain, ci_low))["H4A_clustering_uplift"] is passed
