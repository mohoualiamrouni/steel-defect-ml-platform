"""The H2 ablation figure draws the computed verdict and survives partial artifacts."""

import matplotlib.axes
import pandas as pd
import pytest

import make_headline_figures as figures

ROWS = ("cnn_only", "seg_only", "concat_naive", "fusion_block_pca", "weighted_08_02")


def _write_ablation(folder, cnn_nmi, fusion_nmi, delta_ci, rows=ROWS):
    """Write an ablation_results.csv with run_ablation's columns into ``folder``.

    As in run_ablation, only the fusion row has an interval for its gain.
    """
    delta = round(fusion_nmi - cnn_nmi, 4)
    none = (float("nan"), float("nan"))
    values = {"cnn_only": (cnn_nmi, 50, 0.0, none),
              "seg_only": (0.40, 48, round(0.40 - cnn_nmi, 4), none),
              "concat_naive": (cnn_nmi + 0.01, 1008, 0.01, none),
              "fusion_block_pca": (fusion_nmi, 864, delta, delta_ci),
              "weighted_08_02": (fusion_nmi - 0.01, 854, round(delta - 0.01, 4), none)}
    pd.DataFrame([{"feature_set": r, "nmi": values[r][0], "nmi_seed_min": values[r][0] - 0.004,
                   "nmi_seed_max": values[r][0] + 0.002, "ari": 0.5, "silhouette": 0.1,
                   "n_features": values[r][1], "delta_nmi_vs_cnn": values[r][2],
                   "delta_ci_low": values[r][3][0], "delta_ci_high": values[r][3][1],
                   "n_seeds": 20, "n_bootstrap": 1000} for r in rows]
                 ).to_csv(folder / "ablation_results.csv", index=False)


@pytest.fixture
def annotations(monkeypatch):
    """Collect the texts passed to Axes.annotate while the figure is drawn."""
    texts = []
    original = matplotlib.axes.Axes.annotate

    def spy(self, text, *args, **kwargs):
        texts.append(text)
        return original(self, text, *args, **kwargs)

    monkeypatch.setattr(matplotlib.axes.Axes, "annotate", spy)
    return texts


def test_not_met_comes_from_the_table(tmp_path, annotations):
    _write_ablation(tmp_path, 0.8756, 0.8821, (-0.0141, 0.0187))
    figures.defect_figures(base=str(tmp_path), data_label="NEU-DET")
    assert (tmp_path / "plots" / "h2_ablation.png").exists()
    assert any(t.endswith("H2 not met") for t in annotations)


def test_met_comes_from_the_table(tmp_path, annotations):
    _write_ablation(tmp_path, 0.6947, 0.7985, (0.0900, 0.1150))
    figures.defect_figures(base=str(tmp_path))
    assert any(t.endswith("H2 met") for t in annotations)


def test_a_missing_ci_is_shown_as_not_available(tmp_path, annotations):
    _write_ablation(tmp_path, 0.6947, 0.7985, (float("nan"), float("nan")))
    figures.defect_figures(base=str(tmp_path))
    assert any(t.endswith("H2 n/a") for t in annotations)


def test_a_cnn_only_table_skips_the_figure_without_failing(tmp_path, capsys):
    _write_ablation(tmp_path, 0.6947, 0.7985, (0.0900, 0.1150), rows=("cnn_only",))
    figures.defect_figures(base=str(tmp_path))
    assert not (tmp_path / "plots" / "h2_ablation.png").exists()
    assert "skip h2_ablation" in capsys.readouterr().out
