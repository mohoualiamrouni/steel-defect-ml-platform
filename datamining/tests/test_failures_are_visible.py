"""A failure in P3's figures shows on the page or raises; it used to print a reason that
may not be the one, or to drop the page from the report."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pytest

optuna = pytest.importorskip("optuna")
# The module itself: until it is imported, optuna.importance is a lazy proxy, and a stand-in
# set on the proxy is lost when the proxy loads the module.
import optuna.importance as optuna_importance  # noqa: E402


def _texts(fig):
    return " ".join(t.get_text() for ax in fig.axes for t in ax.texts)


def _study(n_trials=2):
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize")
    study.optimize(lambda trial: trial.suggest_float("eta", 0.01, 0.3), n_trials=n_trials)
    return study


def test_the_importance_panel_gives_optunas_reason(monkeypatch):
    # Any error printed "Not enough trials for importance", whatever the error was. Optuna
    # 4 raises this one for a single trial, Optuna 5 no longer does: it is stood in for.
    from datamining.features.severity_model import plot_optuna_history

    def single(study, *args, **kwargs):
        raise RuntimeError("Cannot evaluate parameter importances with only a single trial.")

    monkeypatch.setattr(optuna_importance, "get_param_importances", single)
    fig = plot_optuna_history(_study())
    assert "Not computed" in _texts(fig) and "single trial" in _texts(fig)
    plt.close(fig)


def test_another_importance_error_raises(monkeypatch):
    from datamining.features.severity_model import plot_optuna_history

    def broken(study, *args, **kwargs):
        raise TypeError("unexpected keyword argument 'evaluator'")

    monkeypatch.setattr(optuna_importance, "get_param_importances", broken)
    with pytest.raises(TypeError):
        plot_optuna_history(_study())
    plt.close("all")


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
