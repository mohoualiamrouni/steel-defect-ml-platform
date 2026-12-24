"""The runtime: its session configuration, the model's id, and every refusal of a model folder."""
import json

import numpy as np
import pytest

from steeldefect_serving import images
from steeldefect_serving.runtime import (EMBEDDING_TOLERANCE, MAX_BATCH, ModelRefused,
                                         ServedModel, SessionConfig, available_cores, model_id,
                                         sha256_bytes, top_two_margin)
from steeldefect_serving.tests.helpers import copy_model, encode, grey

CONFIG = SessionConfig(intra_op_threads=2)


def test_session_config_defaults_and_validation():
    config = SessionConfig(intra_op_threads=3)
    assert config.as_dict() == {"intra_op_threads": 3, "inter_op_threads": 1,
                                "allow_spinning": False, "execution_mode": "sequential",
                                "graph_optimization": "all"}
    for bad in ({"intra_op_threads": 0}, {"intra_op_threads": 1, "inter_op_threads": 0},
                {"intra_op_threads": 1, "execution_mode": "fast"},
                {"intra_op_threads": 1, "graph_optimization": "max"}):
        with pytest.raises(ValueError):
            SessionConfig(**bad)


def test_session_options_turn_spinning_off():
    options = CONFIG.options()
    assert options.intra_op_num_threads == 2 and options.inter_op_num_threads == 1
    assert options.get_session_config_entry("session.intra_op.allow_spinning") == "0"
    assert options.get_session_config_entry("session.inter_op.allow_spinning") == "0"
    spinning = SessionConfig(intra_op_threads=2, allow_spinning=True).options()
    assert spinning.get_session_config_entry("session.intra_op.allow_spinning") == "1"


def test_threads_from_the_environment():
    assert SessionConfig.from_environment({"STEELDEFECT_SERVING_THREADS": "5"}).intra_op_threads == 5
    assert SessionConfig.from_environment({}).intra_op_threads == available_cores()
    for bad in ("0", "-2", "two", "1.5"):
        with pytest.raises(ValueError):
            SessionConfig.from_environment({"STEELDEFECT_SERVING_THREADS": bad})


def test_a_cgroup_quota_caps_the_cores(tmp_path):
    quota = tmp_path / "cpu.max"
    uncapped = available_cores(str(tmp_path / "absent"))
    quota.write_text("200000 100000\n")
    assert available_cores(str(quota)) == min(2, uncapped)
    quota.write_text("150000 100000\n")
    assert available_cores(str(quota)) == min(2, uncapped)       # 1.5 cores, rounded up
    quota.write_text("max 100000\n")
    assert available_cores(str(quota)) == uncapped
    quota.write_text("garbage\n")
    assert available_cores(str(quota)) == uncapped


def test_model_id_depends_on_every_input():
    base = model_id("a" * 64, "b" * 64, ["x", "y"])
    assert len(base) == 16 and base == model_id("a" * 64, "b" * 64, ["x", "y"])
    assert base != model_id("c" * 64, "b" * 64, ["x", "y"])
    assert base != model_id("a" * 64, "c" * 64, ["x", "y"])
    assert base != model_id("a" * 64, "b" * 64, ["y", "x"])
    assert base != model_id("a" * 64, "b" * 64, ["x", "y"], {**images.PREPROCESSING,
                                                             "resample": "bilinear"})


def test_top_two_margin():
    p = np.array([[0.7, 0.2, 0.1], [0.4, 0.4, 0.2], [0.0, 1.0, 0.0]])
    assert np.allclose(top_two_margin(p), [0.5, 0.0, 1.0])


def test_the_loaded_model_passes_its_reference_check(ci_model_loaded):
    check = ci_model_loaded.reference_check
    assert check["passed"] and check["classes_compared"] == 4 and check["same_classes"]
    assert check["max_abs_embedding"] < EMBEDDING_TOLERANCE
    assert ci_model_loaded.config == CONFIG


def test_embed_and_probabilities_split_long_inputs(ci_model_loaded):
    batch = np.stack([images.load(encode(grey(seed=k), "L", "PNG"))
                      for k in range(MAX_BATCH + 3)])
    embeddings, probabilities = ci_model_loaded.predict_arrays(batch)
    assert embeddings.shape == (MAX_BATCH + 3, 384) and embeddings.dtype == np.float32
    assert np.allclose(np.linalg.norm(embeddings, axis=1), 1, atol=1e-5)
    assert probabilities.shape == (MAX_BATCH + 3, 6) and probabilities.dtype == np.float64
    assert np.allclose(probabilities.sum(axis=1), 1)
    alone = np.concatenate([ci_model_loaded.embed(batch[k:k + 1]) for k in range(len(batch))])
    assert np.abs(alone - embeddings).max() < 1e-5
    empty_e, empty_p = ci_model_loaded.predict_arrays(np.zeros((0, 3, 224, 224), np.float32))
    assert empty_e.shape == (0, 384) and empty_p.shape == (0, 6)
    with pytest.raises(ValueError):
        ci_model_loaded.embed(np.zeros((1, 3, 200, 200), np.float32))


def test_predictions_name_the_classes(ci_model_loaded):
    p = np.array([[0.1, 0.6, 0.1, 0.1, 0.05, 0.05]])
    record = ci_model_loaded.predictions(p)[0]
    assert record["class"] == ci_model_loaded.class_names[1] and record["confidence"] == 0.6
    assert list(record["probabilities"]) == ci_model_loaded.class_names


def _copy(ci_folder, tmp_path, real=()):
    return copy_model(ci_folder, tmp_path / "model", real)


def _manifest(folder):
    return json.loads((folder / "model.json").read_text(encoding="utf-8"))


def _write_manifest(folder, manifest):
    (folder / "model.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_a_changed_byte_of_either_graph_is_refused(ci_folder, tmp_path):
    for name in ("backbone.onnx", "head.onnx"):
        folder = _copy(ci_folder, tmp_path / name, real=(name,))
        data = bytearray((folder / name).read_bytes())
        data[len(data) // 2] ^= 1
        (folder / name).write_bytes(bytes(data))
        with pytest.raises(ModelRefused, match="SHA-256"):
            ServedModel.load(folder, CONFIG)


def test_another_preprocessing_or_format_is_refused(ci_folder, tmp_path):
    folder = _copy(ci_folder, tmp_path)
    manifest = _manifest(folder)
    _write_manifest(folder, {**manifest, "preprocessing": {**manifest["preprocessing"],
                                                           "resample": "Pillow bilinear"}})
    with pytest.raises(ModelRefused, match="preprocessing"):
        ServedModel.load(folder, CONFIG)
    _write_manifest(folder, {**manifest, "format": 2})
    with pytest.raises(ModelRefused, match="format"):
        ServedModel.load(folder, CONFIG)
    (folder / "model.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(ModelRefused):
        ServedModel.load(folder, CONFIG)


def test_class_names_that_differ_from_the_head_are_refused(ci_folder, tmp_path):
    folder = _copy(ci_folder, tmp_path)
    manifest = _manifest(folder)
    names = manifest["class_names"]
    _write_manifest(folder, {**manifest, "class_names": [names[1], names[0], *names[2:]]})
    with pytest.raises(ModelRefused, match="class names"):
        ServedModel.load(folder, CONFIG)


def test_a_head_of_another_backbone_is_refused(ci_folder, tmp_path):
    import onnx

    folder = _copy(ci_folder, tmp_path)
    proto = onnx.load(str(folder / "head.onnx"))
    for prop in proto.metadata_props:
        if prop.key == "steeldefect.backbone_uri":
            prop.value = "ci-fake-backbone-384"
    data = proto.SerializeToString()
    (folder / "head.onnx").write_bytes(data)
    manifest = _manifest(folder)
    manifest["files"]["head"]["sha256"] = sha256_bytes(data)
    _write_manifest(folder, manifest)
    with pytest.raises(ModelRefused, match="reads"):
        ServedModel.load(folder, CONFIG)


def test_a_manifest_naming_another_backbone_is_refused(ci_folder, tmp_path):
    for part in ("backbone", "head"):
        folder = _copy(ci_folder, tmp_path / part)
        manifest = _manifest(folder)
        key = "uri" if part == "backbone" else "backbone_uri"
        manifest[part][key] = "dinov2_vits14:another"
        _write_manifest(folder, manifest)
        with pytest.raises(ModelRefused, match="names the backbone"):
            ServedModel.load(folder, CONFIG)


def test_a_wrong_model_id_is_refused(ci_folder, tmp_path):
    folder = _copy(ci_folder, tmp_path)
    _write_manifest(folder, {**_manifest(folder), "model_id": "0" * 16})
    with pytest.raises(ModelRefused, match="names the model"):
        ServedModel.load(folder, CONFIG)


def test_reference_values_that_are_not_reproduced_are_refused(ci_folder, tmp_path):
    folder = _copy(ci_folder, tmp_path)
    path = folder / "references" / "references.json"
    stored = json.loads(path.read_bytes())
    stored["images"][2]["embedding"][7] += 2 * EMBEDDING_TOLERANCE
    data = json.dumps(stored).encode("utf-8")
    path.write_bytes(data)
    manifest = _manifest(folder)
    manifest["references"]["sha256"] = sha256_bytes(data)
    _write_manifest(folder, manifest)
    with pytest.raises(ModelRefused, match="reference images"):
        ServedModel.load(folder, CONFIG)
    unchecked = ServedModel.load(folder, CONFIG, check_references=False)
    assert unchecked.reference_check is None


def test_copies_link_the_backbone_and_leave_the_original_alone(ci_folder, tmp_path):
    import os

    linked = _copy(ci_folder, tmp_path / "linked")
    real = _copy(ci_folder, tmp_path / "real", real=("backbone.onnx",))
    original = ci_folder / "backbone.onnx"
    assert os.path.samefile(linked / "backbone.onnx", original) or \
        (linked / "backbone.onnx").read_bytes() == original.read_bytes()
    assert not os.path.samefile(real / "backbone.onnx", original)
    assert not os.path.samefile(linked / "model.json", ci_folder / "model.json")
    ServedModel.load(ci_folder, CONFIG)                  # still intact


def test_a_changed_reference_image_is_refused(ci_folder, tmp_path):
    folder = _copy(ci_folder, tmp_path)
    path = folder / "references" / "grey_200x200.bmp"
    data = bytearray(path.read_bytes())
    data[-1] ^= 1
    path.write_bytes(bytes(data))
    with pytest.raises(ModelRefused, match="SHA-256"):
        ServedModel.load(folder, CONFIG)
