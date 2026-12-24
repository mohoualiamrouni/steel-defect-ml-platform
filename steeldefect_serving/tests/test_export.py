"""The export: the backbone's graph against PyTorch on the non-degenerate stand-in, the head's
graph against ``PerceptionHead.predict_proba`` (six classes seen, two, four), the package's
contents and its refusals."""
import json

import numpy as np
import pytest

from steeldefect_serving import ci_model, export, images
from steeldefect_serving.runtime import ServedModel, SessionConfig, top_two_margin
from steeldefect_serving.tests.helpers import textures_encoded

CONFIG = SessionConfig(intra_op_threads=2)


@pytest.fixture(scope="module")
def textures(stand_in):
    """Textures the heads were not fitted on (another seed), their labels, their preprocessed
    tensors and the stand-in's embeddings of them in PyTorch."""
    encoded = textures_encoded(seed=7, per_class=3)
    batch = np.stack([images.load(data) for data, _ in encoded])
    labels = np.asarray([label for _, label in encoded])
    return batch, labels, export.torch_embeddings(stand_in, batch)


@pytest.fixture(scope="module")
def heads(stand_in):
    pictures, labels = ci_model.textures()
    embeddings = export.torch_embeddings(stand_in, np.stack([images.preprocess(p)
                                                             for p in pictures]))
    uri = ci_model.stand_in_uri(0)
    return {name: ci_model.fit_head(embeddings, labels, uri, seen)
            for name, seen in ci_model.HEADS.items()}


def _run_head(proto, embeddings):
    import onnxruntime as ort

    session = ort.InferenceSession(proto.SerializeToString(), sess_options=CONFIG.options(1),
                                   providers=["CPUExecutionProvider"])
    return session.run(None, {"embedding": np.asarray(embeddings, np.float32)})[0]


def test_the_stand_in_depends_on_its_input(textures):
    _, labels, reference = textures
    assert ci_model.check_spread(reference, labels) >= ci_model.MIN_SPREAD


def test_timm_initialisation_is_refused_as_degenerate(textures):
    import timm
    import torch

    torch.manual_seed(0)
    degenerate = timm.create_model(ci_model.TIMM_NAME, pretrained=False, num_classes=0,
                                   img_size=224).eval()
    batch, labels, _ = textures
    with pytest.raises(ValueError, match="ignores its input"):
        ci_model.check_spread(export.torch_embeddings(degenerate, batch), labels)


def test_backbone_parity_with_pytorch(ci_model_loaded, textures):
    batch, _, reference = textures
    embeddings = ci_model_loaded.embed(batch)
    assert np.abs(embeddings - reference).max() < 1e-4
    assert np.allclose(np.linalg.norm(embeddings, axis=1), 1, atol=1e-5)


@pytest.mark.parametrize("name", sorted(ci_model.HEADS))
def test_head_graph_is_predict_proba(heads, textures, name):
    head = heads[name]
    _, _, reference = textures
    want = head.predict_proba(reference)
    got = _run_head(export.head_graph(head, ci_model.CLASS_NAMES), reference)
    assert got.dtype == np.float64 and got.shape == want.shape
    assert np.abs(got - want).max() < 1e-6                          # criterion 2a
    unseen = [k for k in range(6) if k not in ci_model.HEADS[name]]
    assert (got[:, unseen] == 0).all() and (want[:, unseen] == 0).all()
    decided = top_two_margin(want) > 1e-5
    assert (got.argmax(1) == want.argmax(1))[decided].all()
    assert (want.max(axis=1) < 0.99).any(), "a saturated head makes the comparison vacuous"


def test_end_to_end_classes_agree_where_decided(ci_model_loaded, heads, textures):
    batch, _, reference = textures
    _, served = ci_model_loaded.predict_arrays(batch)
    want = heads["six"].predict_proba(reference)
    decided = top_two_margin(want) > 1e-3
    assert decided.sum() >= len(want) // 2
    assert (served.argmax(1) == want.argmax(1))[decided].all()
    assert np.abs(served - want).max() < 1e-3


def test_head_arrays_of_the_binary_case(heads):
    arrays = export.head_arrays(heads["binary"])
    first, second = ci_model.HEADS["binary"]
    assert arrays["seen"] == [k in (first, second) for k in range(6)]
    assert (arrays["weights"][:, first] == 0).all() and arrays["bias"][first] == 0
    assert np.isfinite(arrays["bias"][second])
    assert np.isneginf(np.delete(arrays["bias"], [first, second])).all()


def test_the_package(ci_folder, ci_model_loaded):
    import onnx

    manifest = json.loads((ci_folder / "model.json").read_text(encoding="utf-8"))
    assert manifest["class_names"] == list(ci_model.CLASS_NAMES)
    assert manifest["backbone"]["uri"] == manifest["head"]["backbone_uri"] == \
        ci_model.stand_in_uri(0)
    assert manifest["head"]["temperature"] == ci_model.TEMPERATURE
    assert manifest["source_version"] == "synthetic-cal-v1"
    for part in ("backbone", "head"):
        proto = onnx.load(str(ci_folder / manifest["files"][part]["file"]),
                          load_external_data=False)
        assert proto.ir_version == export.IR_VERSION
        assert {o.domain or "ai.onnx": o.version for o in proto.opset_import}["ai.onnx"] == 18
        assert not any(t.data_location == onnx.TensorProto.EXTERNAL
                       for t in proto.graph.initializer)
    backbone = onnx.load(str(ci_folder / "backbone.onnx"))
    dims = backbone.graph.input[0].type.tensor_type.shape.dim
    assert dims[0].dim_param and [d.dim_value for d in dims[1:]] == [3, 224, 224]
    meta = {p.key: p.value for p in onnx.load(str(ci_folder / "head.onnx")).metadata_props}
    assert json.loads(meta["steeldefect.class_names"]) == list(ci_model.CLASS_NAMES)
    assert meta["steeldefect.backbone_uri"] == ci_model.stand_in_uri(0)
    assert ci_model_loaded.model_id == manifest["model_id"]


def test_no_local_path_in_the_package(ci_folder):
    markers = export._local_markers()
    assert b"site-packages" in markers
    for path in ci_folder.rglob("*"):
        if path.is_file():
            data = path.read_bytes()
            assert not [m for m in markers if m in data], path.name


def test_strip_local_metadata_removes_stack_traces():
    from onnx import helper

    node = helper.make_node("Relu", ["x"], ["y"], doc_string="trace")
    entry = node.metadata_props.add()
    entry.key, entry.value = "pkg.torch.onnx.stack_trace", "site-packages/x.py"
    graph = helper.make_graph([node], "g", [helper.make_tensor_value_info("x", 1, [1])],
                              [helper.make_tensor_value_info("y", 1, [1])])
    proto = helper.make_model(graph, doc_string="model")
    export.strip_local_metadata(proto)
    assert b"site-packages" not in proto.SerializeToString()
    assert proto.graph.node[0].doc_string == "" and proto.doc_string == ""


def test_package_refusals(tmp_path, stand_in, heads):
    head = heads["six"]
    with pytest.raises(export.PackagingRefused, match="trained on"):
        export.package(tmp_path / "a", stand_in, "another-backbone", head, ci_model.CLASS_NAMES,
                       {}, {}, "synthetic-cal-v1", config=CONFIG)
    occupied = tmp_path / "b"
    occupied.mkdir()
    (occupied / "x").write_text("x")
    with pytest.raises(export.PackagingRefused, match="not empty"):
        export.package(occupied, stand_in, head.backbone_uri, head, ci_model.CLASS_NAMES,
                       {}, {}, "synthetic-cal-v1", config=CONFIG)
    with pytest.raises(export.PackagingRefused, match="class names"):
        export.head_graph(head, ci_model.CLASS_NAMES[:5])


def test_a_package_built_twice_is_the_same_model(tmp_path, ci_folder):
    model = ServedModel.load(ci_folder, CONFIG)
    again = ci_model.package_ci(tmp_path / "again", config=CONFIG)
    assert again.model_id == model.model_id
