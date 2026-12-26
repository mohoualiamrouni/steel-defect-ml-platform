"""The README's results on NEU-DET are the tracked summaries': each result of its table, estimate
and 95% interval at the four decimals the protocols ask for, comes from its summary, and the
paragraph that reports the result gives the same interval."""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "neu"


def _summary(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def _primaries():
    """(name, estimate, low, high) of each result the README's table gives, from its summary."""
    p2 = _summary("outputs_neu_p1p2_summary.json")["P2_H2"]
    h5 = _summary("outputs_perception_neu_summary.json")["primary"]
    h5g = _summary("outputs_perception_neu_groups_summary.json")["primary"]
    h6 = _summary("outputs_loop_h6_neu_summary.json")["results"]["primary"]
    h8 = _summary("outputs_clustering_dinov2_neu_summary.json")["results"]["primary"]
    h7 = _summary("outputs_monitoring_neu_summary.json")["novelty"]["h7"]
    return [("P2 (H2)", p2["delta_nmi"], *p2["delta_ci"]),
            ("H5", h5["estimate"], h5["ci_low"], h5["ci_high"]),
            ("H5-G", h5g["estimate"], h5g["ci_low"], h5g["ci_high"]),
            ("H6", h6["estimate"], h6["ci_low"], h6["ci_high"]),
            ("H8", h8["estimate"], *h8["interval"]),
            ("H7", h7["estimate"], h7["ci_low"], h7["ci_high"])]


@pytest.mark.parametrize("name,estimate,low,high", _primaries())
def test_the_readme_gives_each_result_as_its_summary_does(name, estimate, low, high):
    readme = " ".join((ROOT / "README.md").read_text(encoding="utf-8").split())
    interval = f"{low:+.4f} to {high:+.4f}"
    assert f"{estimate:+.4f}, {interval}" in readme, f"the README's table does not give {name}"
    # once in the table, and at least once in the paragraph that reports the result
    assert readme.count(interval) >= 2, f"no paragraph of the README gives {name}'s interval"
