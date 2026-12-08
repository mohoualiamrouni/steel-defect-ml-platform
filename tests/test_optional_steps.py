"""An optional step of a pipeline run may fail without stopping it, but never silently."""
import json

import pytest

from defect_clustering.pipeline import optional_steps as defect_steps
from flatness_clustering.pipeline import optional_steps as flatness_steps
from steeldefect_platform import optional_steps as platform_steps


def test_a_failing_step_is_recorded_and_the_run_goes_on(tmp_path, capsys):
    steps, ran = platform_steps.OptionalSteps(), []
    with steps.run("Elbow plot"):
        raise ValueError("no data")
    with steps.run("Silhouette plot"):
        ran.append("Silhouette plot")
    assert ran == ["Silhouette plot"]                       # the run went on
    assert steps.failed == [{"step": "Elbow plot", "error": "ValueError: no data"}]
    captured = capsys.readouterr()
    assert "[train] Elbow plot failed: ValueError: no data" in captured.out
    assert "Traceback" in captured.err
    path = steps.write(tmp_path)
    assert json.loads(path.read_text()) == steps.failed


def test_an_explicit_record_counts_too():
    steps = platform_steps.OptionalSteps()
    try:
        raise RuntimeError("full-N predict")
    except RuntimeError as exc:
        steps.record("Full-N prediction", exc)
    assert steps.failed[0]["step"] == "Full-N prediction"


def test_a_failure_reported_as_text_counts_too(capsys):
    steps = platform_steps.OptionalSteps("[ssl]")
    steps.add("figure gcd_umap.png", "ValueError: empty embedding")
    assert steps.failed == [{"step": "figure gcd_umap.png",
                             "error": "ValueError: empty embedding"}]
    assert "[ssl] figure gcd_umap.png failed" in capsys.readouterr().out


def test_the_command_line_fails_when_a_step_failed():
    platform_steps.exit_on_failed_steps({"failed_steps": []})          # nothing failed
    with pytest.raises(SystemExit) as exit_:
        platform_steps.exit_on_failed_steps(
            {"failed_steps": [{"step": "PDF report", "error": "x"}]})
    assert exit_.value.code == 1


def test_every_pipeline_uses_the_one_helper():
    # P2 and flatness each shipped a copy, kept equal by a test; P1 and P4 use it too now.
    for module in (defect_steps, flatness_steps):
        assert module.OptionalSteps is platform_steps.OptionalSteps
        assert module.exit_on_failed_steps is platform_steps.exit_on_failed_steps
