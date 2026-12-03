"""The headline decision card shows the gate's verdict and the numbers the gate judged."""
from __future__ import annotations

from pathlib import Path

import matplotlib.axes
import pandas as pd
import pytest
from PIL import Image

import make_headline_figures as figures
from steeldefect_active_learning.ab_testing.metrics import compute_all_metrics
from steeldefect_active_learning.ab_testing.promotion import decide_promotion
from steeldefect_active_learning.ab_testing.serialization import dumps
from steeldefect_active_learning.config import SHIPPED_CONFIG_PATH, load_config

DEMO = Path(__file__).resolve().parents[1] / "data" / "demo_ab_predictions.csv"


@pytest.fixture(scope="module")
def verdict():
    cfg = load_config(SHIPPED_CONFIG_PATH).ab_testing
    metrics = compute_all_metrics(pd.read_csv(DEMO), task="classification", bootstrap_n=0,
                                  bayesian=True)
    return decide_promotion(metrics, **cfg.gate_kwargs())


def test_the_decision_card_shows_the_gates_numbers(verdict, tmp_path, monkeypatch):
    # Its footer showed the confidence test's p and Cohen's d, which decide nothing, and
    # the per-class detail of the demo (over 300 characters) stretched it to 2,881 px.
    (tmp_path / "ab_decision.json").write_text(dumps(verdict), encoding="utf-8")
    texts = []
    draw = matplotlib.axes.Axes.text

    def record(self, x, y, s, *args, **kwargs):
        texts.append(s)
        return draw(self, x, y, s, *args, **kwargs)

    monkeypatch.setattr(matplotlib.axes.Axes, "text", record)
    figures.al_ab_figures(str(tmp_path))
    est = verdict["estimates"]
    assert texts[0].endswith(f"decision {verdict['decision'].upper()}")
    assert texts[-1] == figures._gate_footer(verdict)
    assert f"{est['mcnemar_p_one_sided']:.3g}" in texts[-1]
    assert f"{est['estimand']}: delta = {est['estimand_delta']:+.4f}" in texts[-1]
    assert f"lower bound = {est['estimand_lower']:+.4f}" in texts[-1]
    assert not any("Cohen" in t or "test=" in t for t in texts)
    width, _ = Image.open(tmp_path / "plots" / "ab_promotion_gate.png").size
    assert width <= 1300                     # 8.2 in at 150 dpi, within a tight bounding box


def test_the_card_states_when_there_is_no_estimate():
    invalid = {"decision": "keep_A", "conclusion": "invalid_input", "estimates": None,
               "n_images": None}
    assert figures._gate_footer(invalid) == "no estimate: invalid_input"
