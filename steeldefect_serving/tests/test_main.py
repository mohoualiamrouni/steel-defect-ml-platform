"""The command line."""
import csv
import json
import shutil

import pytest

from steeldefect_serving.__main__ import main
from steeldefect_serving.tests.helpers import encode, grey


def test_predict_command(tmp_path, ci_folder, capsys):
    images = tmp_path / "images"
    images.mkdir()
    for k in range(3):
        (images / f"{k}.png").write_bytes(encode(grey(seed=k), "L", "PNG"))
    output = tmp_path / "out.csv"
    assert main(["predict", "--model", str(ci_folder), "--input", str(images),
                 "--output", str(output), "--threads", "1"]) == 0
    assert json.loads(capsys.readouterr().out) == {"scored": 3, "refused": 0}
    with open(output, newline="", encoding="utf-8") as fh:
        assert len(list(csv.DictReader(fh))) == 3


def test_the_model_folder_comes_from_the_environment(tmp_path, ci_folder, monkeypatch, capsys):
    (tmp_path / "images").mkdir()
    monkeypatch.setenv("STEELDEFECT_MODEL_DIR", str(ci_folder))
    assert main(["predict", "--input", str(tmp_path / "images"),
                 "--output", str(tmp_path / "out.csv")]) == 0
    monkeypatch.delenv("STEELDEFECT_MODEL_DIR")
    with pytest.raises(SystemExit, match="no model folder"):
        main(["serve"])


def test_a_refused_model_stops_the_command(tmp_path, ci_folder):
    folder = tmp_path / "model"
    shutil.copytree(ci_folder, folder)
    (folder / "head.onnx").write_bytes(b"tampered")
    (tmp_path / "images").mkdir()
    with pytest.raises(SystemExit, match="refused"):
        main(["predict", "--model", str(folder), "--input", str(tmp_path / "images"),
              "--output", str(tmp_path / "out.csv")])


def test_check_freeze_command(tmp_path, capsys):
    lock = tmp_path / "lock.txt"
    lock.write_text("numpy==2.5.5\nuvicorn==0.56.0\n", encoding="utf-8")
    freeze = tmp_path / "freeze.txt"
    freeze.write_text("numpy==2.5.5\n", encoding="utf-8")
    assert main(["check-freeze", "--freeze", str(freeze), "--lock", str(lock)]) == 0
    freeze.write_text("numpy==2.5.5\nuvicorn==0.55.0\n", encoding="utf-8")
    assert main(["check-freeze", "--freeze", str(freeze), "--lock", str(lock)]) == 1
    assert "uvicorn==0.55.0" in capsys.readouterr().out
