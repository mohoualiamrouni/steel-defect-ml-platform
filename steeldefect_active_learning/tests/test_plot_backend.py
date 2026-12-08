"""The A/B modules draw with the backend their caller chose."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def test_importing_the_ab_modules_leaves_the_backend_alone():
    # Both modules switched matplotlib to Agg at import, so a notebook that imported them
    # showed none of its later figures.
    code = ("import matplotlib; matplotlib.use('svg'); "
            "import steeldefect_active_learning.ab_testing.metrics; "
            "import steeldefect_active_learning.ab_testing.report; "
            "print(matplotlib.get_backend())")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True,
                         text=True, check=True)
    assert out.stdout.strip().lower() == "svg"


def test_the_command_line_draws_with_agg_and_the_python_api_leaves_the_backend(monkeypatch):
    # The command line writes its figures to files: it picks Agg itself, before it runs.
    # run_pipeline, the Python API, may run in a notebook: it picks no backend.
    import matplotlib
    from steeldefect_active_learning.pipeline import main_pipeline

    chosen, runs = [], []
    monkeypatch.setattr(matplotlib, "use", lambda name, *a, **k: chosen.append(name))
    monkeypatch.setattr(main_pipeline, "load_config", lambda path: f"config from {path}")
    # run_pipeline returns a summary, whose failed_steps main() checks.
    monkeypatch.setattr(main_pipeline, "run_pipeline",
                        lambda cfg: runs.append((list(chosen), cfg)) or {"failed_steps": []})
    main_pipeline.main(["--config", "c.yaml"])
    assert runs == [(["Agg"], "config from c.yaml")]

    chosen.clear()
    monkeypatch.undo()
    monkeypatch.setattr(matplotlib, "use", lambda name, *a, **k: chosen.append(name))
    with pytest.raises(AttributeError):          # a config with no fields stops it early
        main_pipeline.run_pipeline(object())
    assert chosen == []
