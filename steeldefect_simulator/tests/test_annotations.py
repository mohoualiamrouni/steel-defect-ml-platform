"""NEU-DET's VOC annotation files: the boxes read, the union area, and the files refused."""
import pytest

from steeldefect_simulator import annotations


def _voc(path, boxes, width=200, height=200):
    objects = "".join(
        f"<object><name>{name}</name><bndbox><xmin>{x0}</xmin><ymin>{y0}</ymin>"
        f"<xmax>{x1}</xmax><ymax>{y1}</ymax></bndbox></object>"
        for name, x0, y0, x1, y1 in boxes)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"<annotation><size><width>{width}</width><height>{height}</height>"
                    f"<depth>1</depth></size>{objects}</annotation>", encoding="utf-8")
    return path


def test_the_area_is_the_union_of_the_boxes_ends_included(tmp_path):
    # 1..100 x 1..100 is 10,000 pixels; the second box adds 51..150 x 1..100 minus the overlap
    p = _voc(tmp_path / "crazing_1.xml", [("crazing", 1, 1, 100, 100),
                                         ("patches", 51, 1, 150, 100)])
    boxes = annotations.image_boxes(p, "crazing")
    assert boxes.n_boxes == 2 and boxes.n_other_class == 1
    assert boxes.area == pytest.approx(15_000 / 40_000)
    full = annotations.image_boxes(_voc(tmp_path / "x.xml", [("a", 1, 1, 200, 200)]), "a")
    assert full.area == 1.0
    one = annotations.image_boxes(_voc(tmp_path / "y.xml", [("a", 7, 9, 7, 9)]), "a")
    assert one.area == 1 / 40_000


@pytest.mark.parametrize("box", [(0, 1, 10, 10), (1, 1, 201, 10), (20, 1, 10, 10)])
def test_a_box_outside_the_image_or_inverted_is_refused(tmp_path, box):
    p = _voc(tmp_path / "a.xml", [("a", *box)])
    with pytest.raises(ValueError, match="not inside"):
        annotations.image_boxes(p, "a")


def test_an_image_without_box_is_refused(tmp_path):
    with pytest.raises(ValueError, match="no box"):
        annotations.image_boxes(_voc(tmp_path / "a.xml", []), "a")


def test_files_are_found_by_name_in_either_layout(tmp_path):
    _voc(tmp_path / "train" / "annotations" / "scratches_3.xml", [("scratches", 1, 1, 20, 20)])
    _voc(tmp_path / "validation" / "annotations" / "patches_9.xml", [("patches", 1, 1, 10, 40)])
    got = annotations.boxes_for(["x/scratches/scratches_3.jpg", "x/patches/patches_9.jpg"],
                                ["scratches", "patches"], tmp_path)
    assert [b.area for b in got] == [400 / 40_000, 400 / 40_000]
    with pytest.raises(FileNotFoundError, match="no annotation file"):
        annotations.boxes_for(["x/patches/patches_10.jpg"], ["patches"], tmp_path)
    _voc(tmp_path / "copy" / "patches_9.xml", [("patches", 1, 1, 10, 40)])
    with pytest.raises(ValueError, match="two annotation files"):
        annotations.annotation_index(tmp_path)


def test_the_folder_comes_from_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv(annotations.ANNOTATIONS_ENV, str(tmp_path))
    assert annotations.annotations_dir() == tmp_path
    monkeypatch.delenv(annotations.ANNOTATIONS_ENV)
    assert annotations.annotations_dir() == annotations.DEFAULT_DIR
    with pytest.raises(FileNotFoundError, match=annotations.ANNOTATIONS_ENV):
        annotations.annotation_index(tmp_path / "absent")
