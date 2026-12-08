"""A failure in P3's figures shows on the page or raises; it used to print a reason that
may not be the one, or to drop the page from the report."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pytest

optuna = pytest.importorskip("optuna")


def _texts(fig):
    return " ".join(t.get_text() for ax in fig.axes for t in ax.texts)


def test_the_importance_panel_gives_optunas_reason():
    # Any error printed "Not enough trials for importance", whatever the error was.
    from datamining.features.severity_model import plot_optuna_history

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize")
    study.optimize(lambda trial: trial.suggest_float("eta", 0.01, 0.3), n_trials=1)
    fig = plot_optuna_history(study)
    assert "Not computed" in _texts(fig) and "single trial" in _texts(fig)
    plt.close(fig)


def test_a_failed_interaction_computation_keeps_its_page_with_the_reason(monkeypatch):
    # The figure was None, and the report dropped the page; only a warning said why.
    import shap
    import xgboost as xgb

    from datamining.features.severity_model import compute_shap_explanations

    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 4)).astype(np.float32)
    model = xgb.XGBRegressor(n_estimators=10, max_depth=2).fit(X, X[:, 0] + 0.1 * X[:, 1])

    def fails(self, X):
        raise ValueError("could not convert string to float: '[5E-1]'")

    monkeypatch.setattr(shap.TreeExplainer, "shap_interaction_values", fails)
    with pytest.warns(UserWarning, match="SHAP interaction computation failed"):
        out = compute_shap_explanations(model, X, ["a", "b", "c", "d"], n_background=30)
    fig_interact = out[4]
    assert fig_interact is not None and "Not computed" in _texts(fig_interact)
    assert "could not convert string to float" in _texts(fig_interact)
    plt.close("all")


def test_a_shap_bar_page_that_cannot_be_drawn_raises(tmp_path):
    # It was wrapped in a try that dropped the page from the PDF.
    from matplotlib.backends.backend_pdf import PdfPages

    from datamining.report.report import _page_shap_bar

    with PdfPages(tmp_path / "r.pdf") as pdf:
        _page_shap_bar(pdf, np.ones((5, 3)), ["a", "b", "c"])          # drawn
        with pytest.raises(IndexError):
            _page_shap_bar(pdf, np.ones((5, 3)), ["a", "b"])           # names missing
    plt.close("all")
