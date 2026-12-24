"""The batch mode: one CSV row per image file, refused files with their reason."""
import csv

import numpy as np

from steeldefect_serving import images
from steeldefect_serving.batch import image_files, predict_folder
from steeldefect_serving.runtime import MAX_BATCH
from steeldefect_serving.tests.helpers import encode, grey


def test_predict_folder(tmp_path, ci_model_loaded):
    folder = tmp_path / "images"
    (folder / "sub").mkdir(parents=True)
    expected = {}
    for k in range(MAX_BATCH + 2):                 # two chunks
        name = f"img_{k:02d}.png" if k % 2 else f"img_{k:02d}.BMP"
        data = encode(grey(seed=k), "L", "PNG" if k % 2 else "BMP")
        (folder / name).write_bytes(data)
        expected[name] = data
    (folder / "broken.jpg").write_bytes(b"not a jpeg")
    (folder / "notes.txt").write_text("ignored")
    (folder / "sub" / "deeper.png").write_bytes(encode(grey(), "L", "PNG"))
    output = tmp_path / "predictions.csv"
    counts = predict_folder(ci_model_loaded, folder, output)
    assert counts == {"scored": MAX_BATCH + 2, "refused": 1}
    with open(output, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert [r["file"] for r in rows] == [p.name for p in image_files(folder)]
    assert "deeper.png" not in {r["file"] for r in rows}
    broken = next(r for r in rows if r["file"] == "broken.jpg")
    assert broken["error"].startswith("415") and broken["class"] == ""
    names = ci_model_loaded.class_names
    scored = [r for r in rows if not r["error"]]
    batch = np.stack([images.load(expected[r["file"]]) for r in scored])
    _, want = ci_model_loaded.predict_arrays(batch)
    got = np.array([[float(r[f"p_{n}"]) for n in names] for r in scored])
    assert np.abs(got - want).max() < 1e-6        # chunks of other images than here
    assert all(r["model_id"] == ci_model_loaded.model_id for r in rows)
    assert [r["class"] for r in scored] == [names[k] for k in want.argmax(1)]


def test_an_empty_folder_gives_a_header_only(tmp_path, ci_model_loaded):
    (tmp_path / "empty").mkdir()
    output = tmp_path / "out.csv"
    assert predict_folder(ci_model_loaded, tmp_path / "empty", output) == {"scored": 0,
                                                                           "refused": 0}
    assert output.read_text(encoding="utf-8").startswith("file,class,confidence,p_")
