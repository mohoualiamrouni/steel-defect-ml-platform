"""An optional step of a training run may fail without stopping it, but never silently."""
import json

import pytest

from defect_clustering.pipeline import optional_steps as defect_steps
from flatness_clustering.pipeline import optional_steps as flatness_steps

MODULES = pytest.mark.parametrize("module", [flatness_steps, defect_steps],
                                  ids=["flatness", "defect"])


@MODULES
def test_a_failing_step_is_recorded_and_the_run_goes_on(module, tmp_path, capsys):
    steps, ran = module.OptionalSteps(), []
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


@MODULES
def test_an_explicit_record_counts_too(module):
    steps = module.OptionalSteps()
    try:
        raise RuntimeError("full-N predict")
    except RuntimeError as exc:
        steps.record("Full-N prediction", exc)
    assert steps.failed[0]["step"] == "Full-N prediction"


@MODULES
def test_the_command_line_fails_when_a_step_failed(module):
    module.exit_on_failed_steps({"failed_steps": []})          # nothing failed: returns
    with pytest.raises(SystemExit) as exit_:
        module.exit_on_failed_steps({"failed_steps": [{"step": "PDF report", "error": "x"}]})
    assert exit_.value.code == 1


def test_both_packages_ship_the_same_helper():
    import inspect
    assert inspect.getsource(flatness_steps) == inspect.getsource(defect_steps)
