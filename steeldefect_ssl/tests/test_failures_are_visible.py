"""A failure in P4's optional steps reaches the run's result; it used to become a plausible
value (0 outliers), a missing baseline, or a figure that was simply absent."""
from __future__ import annotations

import json

import numpy as np
import pytest

from steeldefect_ssl.pipeline import run_pipeline as rp


def test_outlier_detection_reports_its_count():
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(c, 0.5, size=(30, 4)) for c in (0.0, 5.0)])
    n, info = rp._detect_outliers(X, np.repeat([0, 1], 30), 0.05, 0)
    assert n == info["total_outliers"] and n > 0


def test_a_failed_outlier_detection_raises_for_the_step_to_record():
    # It was caught inside and reported as 0 outliers.
    X = np.ones((30, 4))
    X[0, 0] = np.nan
    with pytest.raises(ValueError):
        rp._detect_outliers(X, np.zeros(30, int), 0.05, 0)


def test_the_figures_that_fail_in_the_subprocess_are_returned(monkeypatch, tmp_path):
    # The subprocess's status 2 used to trigger a second, in-process rendering of all
    # nine figures; whatever failed there was only printed.
    import subprocess

    failures = [{"figure": "gcd_umap.png", "error": "ValueError: empty embedding"}]

    def fake_run(cmd, cwd, timeout):
        (tmp_path / rp._FIGURE_FAILURES).write_text(json.dumps(failures))
        return subprocess.CompletedProcess(cmd, 2)

    def no_in_process(*args, **kwargs):
        raise AssertionError("drawn again in-process")

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr("steeldefect_ssl.eval.render_plots.render", no_in_process)
    assert rp._render_figures(str(tmp_path), str(tmp_path / "plots")) == failures


def test_a_stale_record_is_not_read_as_this_runs(monkeypatch, tmp_path):
    import subprocess

    (tmp_path / rp._FIGURE_FAILURES).write_text(json.dumps([{"figure": "old", "error": "x"}]))
    monkeypatch.setattr(subprocess, "run",
                        lambda cmd, cwd, timeout: subprocess.CompletedProcess(cmd, 0))
    in_process = []
    monkeypatch.setattr("steeldefect_ssl.eval.render_plots.render",
                        lambda out, plots: in_process.append(out) or [])
    # Status 0 without a record of its own: the subprocess did not write one, so the
    # figures are drawn here instead of trusting the old file.
    assert rp._render_figures(str(tmp_path), str(tmp_path / "plots")) == []
    assert in_process == [str(tmp_path)]


def test_a_subprocess_that_dies_falls_back_to_this_process(monkeypatch, tmp_path):
    import subprocess

    monkeypatch.setattr(subprocess, "run",
                        lambda cmd, cwd, timeout: subprocess.CompletedProcess(cmd, 3221226356))
    monkeypatch.setattr("steeldefect_ssl.eval.render_plots.render",
                        lambda out, plots: [{"figure": "probe_bar.png", "error": "E"}])
    assert rp._render_figures(str(tmp_path), str(tmp_path)) == [
        {"figure": "probe_bar.png", "error": "E"}]


def test_the_render_command_line_records_its_failures(monkeypatch, tmp_path):
    from steeldefect_ssl.eval import render_plots

    monkeypatch.setattr(render_plots, "render",
                        lambda out, plots: [{"figure": "x.png", "error": "E"}])
    assert render_plots.main([str(tmp_path), str(tmp_path / "plots")]) == 2
    assert json.loads((tmp_path / render_plots.FAILURES_FILE).read_text()) == [
        {"figure": "x.png", "error": "E"}]


def test_an_unavailable_baseline_leaves_its_verdict_open():
    metrics = {"config": {"openset": {"scorer": "energy"}},
               "openset_results": [{"scorer": "energy", "auroc": 0.9, "fpr95": 0.2}],
               "patchcore_baseline_unavailable": "OSError: weights download failed"}
    verdict = rp._h4_verdict(metrics)
    assert verdict["H4B_beats_patchcore"] is None        # neither a pass nor a fail


def test_the_baseline_reports_why_it_cannot_run(monkeypatch, tmp_path):
    # It returned None for any error; a weight download that fails is the expected case.
    from PIL import Image

    import steeldefect_active_learning.active_learning.anomaly as anomaly
    from steeldefect_ssl.openset import evaluate

    class Offline:
        def __init__(self, **kwargs):
            pass

        def fit(self, images):
            raise OSError("<urlopen error [Errno 11001] getaddrinfo failed>")

    monkeypatch.setattr(anomaly, "PatchCoreDetector", Offline)
    path = tmp_path / "clean.png"
    Image.fromarray(np.zeros((8, 8, 3), np.uint8)).save(path)
    with pytest.raises(evaluate.BaselineUnavailable, match="getaddrinfo"):
        evaluate.baseline_patchcore_score([str(path)], [str(path)])
