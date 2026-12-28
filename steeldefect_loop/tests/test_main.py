"""``python -m steeldefect_loop FOLDER`` runs the loop on the CI's world and prints its
summary; it refuses a folder that already holds something."""
import json

import pytest

pytest.importorskip("mlflow")

from steeldefect_loop.__main__ import main  # noqa: E402


@pytest.mark.e2e
def test_the_command_runs_the_loop_in_a_folder_of_its_own(tmp_path, capsys):
    folder = tmp_path / "run"
    assert main([str(folder), "--strategy", "random", "--seed", "3", "--cycles", "1",
                 "--batch", "5"]) == 0
    out = capsys.readouterr().out
    summary = json.loads(out[out.rindex("\n{\n") + 1:])      # the JSON after the job's lines
    assert (summary["strategy"], summary["seed"], summary["labels"]) == ("random", 3, 11)
    assert summary["model_name"] == "steeldefect_perception_ci"   # never the real head's name
    assert [c["cycle"] for c in summary["cycles"]] == [0, 1]
    assert "check" not in summary["cycles"][1]                    # no campaigns unless asked
    assert (folder / "store" / "steeldefect.sqlite").exists()
    assert (folder / "registry" / "mlflow.db").exists()
    with pytest.raises(SystemExit):
        main([str(folder)])
    assert "not empty" in capsys.readouterr().err


@pytest.mark.e2e
def test_the_command_splits_the_coils_at_random_when_asked(tmp_path, capsys):
    assert main([str(tmp_path / "run"), "--strategy", "random", "--cycles", "1", "--batch", "5",
                 "--campaigns", "alike"]) == 0
    out = capsys.readouterr().out
    check = json.loads(out[out.rindex("\n{\n") + 1:])["cycles"][1]["check"]
    assert (check["p_value"], check["alarm"]) == (0.287, False)
