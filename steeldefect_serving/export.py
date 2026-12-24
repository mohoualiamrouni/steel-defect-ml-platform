"""Packaging a model folder for :class:`.runtime.ServedModel`: the backbone exported by torch's
dynamo exporter, the head's graph built from its fitted pipeline, reference images scored with
PyTorch, and ``model.json``. It needs torch, timm (for the models it is given), onnx and
onnxscript; the runtime needs none of them.

- ``backbone.onnx``: ``image`` (n x 3 x 224 x 224 float32, preprocessed) -> ``embedding``
  (n x dim float32, L2-normalised inside the graph as the store holds it), opset 18, one file,
  the batch dimension symbolic. The exporter writes each node's Python stack trace into the
  file, local paths included: they are removed, and the file is refused if a path remains.
- ``head.onnx``: ``embedding`` -> ``probabilities`` (n x classes float64): the embedding cast to
  float64, (x - mean) / scale, times the coefficients, plus the intercepts, divided by the
  temperature, softmax: ``PerceptionHead.predict_proba``. A class the labels never showed gets
  a zero column and an intercept of -inf (its probability is 0); with two classes seen the
  logistic regression has one row of coefficients, and the first class seen gets the logit 0,
  as ``protocol.class_logits`` gives it.
- ``references/``: four synthetic images, encoded (a grey BMP, an RGB PNG, an RGB JPEG, an RGBA
  PNG of other sizes), with their embeddings and probabilities computed with PyTorch and the
  head's own ``predict_proba``; the runtime checks them wherever it loads the model.
- ``model.json``: what the runtime checks, and where the model comes from; no local path.
"""
from __future__ import annotations

import contextlib
import io
import json
import platform
import sysconfig
from importlib import metadata
from pathlib import Path
from typing import Mapping, Optional, Sequence

import numpy as np

from steeldefect_serving import images
from steeldefect_serving.runtime import (FORMAT, MANIFEST, MAX_BATCH, META_PREFIX, ServedModel,
                                         SessionConfig, model_id, sha256_bytes)

OPSET = 18
#: ONNX Runtime 1.32 refuses the IR version (14) and opset that onnx 1.24 writes by default.
IR_VERSION = 10
BACKBONE_FILE, HEAD_FILE = "backbone.onnx", "head.onnx"
REFERENCES = "references"
#: The largest batch the exported backbone was traced for; the runtime's batch is MAX_BATCH.
TRACED_MAX_BATCH = 256
_EXPORT_ARGUMENTS = ("dynamo", "dynamic_shapes", "external_data", "opset_version")


class PackagingRefused(ValueError):
    """The model cannot be packaged as given."""


def versions() -> dict:
    """The versions the package was built with."""
    def version(name):
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            return None

    import onnxscript

    return {"python": platform.python_version(), "platform": sysconfig.get_platform(),
            "machine": platform.machine(), "onnxscript": onnxscript.__version__,
            **{name: version(name) for name in ("torch", "timm", "onnx", "onnxruntime",
                                                 "scikit-learn", "numpy", "pillow")}}


def _local_markers() -> list:
    home = Path.home()
    return [m.encode("utf-8") for m in {str(home), home.as_posix()} if len(m) > 3] + \
        [b"site-packages", b"dist-packages"]


def strip_local_metadata(proto) -> None:
    """Remove the documentation strings and metadata the exporter writes on the model, its
    graphs, nodes, values and functions (stack traces with local paths among them)."""
    def clear(item):
        fields = item.DESCRIPTOR.fields_by_name
        if "metadata_props" in fields:
            del item.metadata_props[:]
        if "doc_string" in fields:
            item.doc_string = ""

    def nodes(container):
        for node in container.node:
            clear(node)
            for attribute in node.attribute:
                if attribute.HasField("g"):
                    graph(attribute.g)
                for sub in attribute.graphs:
                    graph(sub)

    def graph(g):
        clear(g)
        for collection in (g.input, g.output, g.value_info, g.initializer):
            for item in collection:
                clear(item)
        nodes(g)

    graph(proto.graph)
    for function in proto.functions:
        clear(function)
        for item in function.value_info:
            clear(item)
        nodes(function)
    clear(proto)


def _set_metadata(proto, values: Mapping[str, str]) -> None:
    import onnx

    onnx.helper.set_model_props(proto, {META_PREFIX + k: str(v) for k, v in values.items()})


def embedder(model):
    """``model`` followed by the store's L2 normalisation (``backbones._l2``: the features
    divided by the larger of their norm and 1e-12), as one torch module."""
    import torch

    class Embedder(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, image):
            features = self.inner(image)
            norm = torch.linalg.vector_norm(features, dim=1, keepdim=True)
            return features / torch.clamp(norm, min=1e-12)

    return Embedder(model).eval()


def export_backbone(model, path, model_uri: str, details: Optional[Mapping] = None) -> dict:
    """``model`` (a torch module: images in, features out) and the L2 normalisation, exported to
    ``path``; its file entry for model.json."""
    import inspect

    import onnx
    import torch

    missing = [a for a in _EXPORT_ARGUMENTS
               if a not in inspect.signature(torch.onnx.export).parameters]
    if missing:
        raise PackagingRefused(f"torch {torch.__version__}'s exporter has no {missing}: the "
                               f"export needs a torch whose torch.onnx.export takes them")
    path = Path(path)
    wrapper = embedder(model)
    example = torch.zeros(2, 3, images.SIZE, images.SIZE)
    batch = torch.export.Dim("batch", min=1, max=TRACED_MAX_BATCH)
    chatter = io.StringIO()     # the exporter prints progress, in characters a console may lack
    try:
        with contextlib.redirect_stdout(chatter):
            torch.onnx.export(wrapper, (example,), str(path), dynamo=True, opset_version=OPSET,
                              input_names=["image"], output_names=["embedding"],
                              dynamic_shapes=({0: batch},), external_data=False)
    except Exception as exc:
        raise PackagingRefused(f"the export failed ({type(exc).__name__}: {exc}); the "
                               f"exporter said:\n{chatter.getvalue()[-2000:]}") from exc
    proto = onnx.load(str(path))
    dims = proto.graph.output[0].type.tensor_type.shape.dim
    if len(dims) != 2 or dims[1].dim_value < 1 or not dims[0].dim_param:
        raise PackagingRefused(f"the exported embedding has the shape {dims}: expected a "
                               f"symbolic batch and a fixed dimension")
    strip_local_metadata(proto)
    _set_metadata(proto, {"model_uri": model_uri, "embedding_dim": int(dims[1].dim_value),
                          "exported_with": json.dumps(versions(), sort_keys=True),
                          **(details or {})})
    onnx.save(proto, str(path))
    return _file_entry(path, onnx)


def _file_entry(path: Path, onnx) -> dict:
    data = path.read_bytes()
    found = [m.decode() for m in _local_markers() if m in data]
    if found:
        raise PackagingRefused(f"{path.name} still holds local paths ({found})")
    proto = onnx.load_from_string(data)
    onnx.checker.check_model(proto, full_check=True)
    opset = {o.domain or "ai.onnx": o.version for o in proto.opset_import}
    if proto.ir_version != IR_VERSION or opset.get("ai.onnx") != OPSET:
        raise PackagingRefused(f"{path.name}: IR {proto.ir_version}, opset {opset}; expected IR "
                               f"{IR_VERSION}, opset {OPSET}")
    return {"file": path.name, "sha256": sha256_bytes(data), "bytes": len(data),
            "opset": OPSET, "ir_version": IR_VERSION}


def head_arrays(head) -> dict:
    """The head's graph constants: the scaler's mean and scale, the coefficients and intercepts
    over every class (zero and -inf for a class not seen), the temperature."""
    pipeline = getattr(head, "pipeline", None)
    if pipeline is None:
        raise PackagingRefused("the head is not fitted")
    scaler, regression = pipeline.steps[0][1], pipeline.steps[-1][1]
    if len(pipeline.steps) != 2 or type(scaler).__name__ != "StandardScaler" or \
            type(regression).__name__ != "LogisticRegression":
        raise PackagingRefused(f"expected StandardScaler then LogisticRegression, got "
                               f"{[type(s).__name__ for _, s in pipeline.steps]}")
    coef = np.asarray(regression.coef_, np.float64)
    intercept = np.asarray(regression.intercept_, np.float64)
    seen = np.asarray(regression.classes_, dtype=int)
    dim, n = coef.shape[1], int(head.n_classes)
    mean = np.asarray(scaler.mean_, np.float64) if scaler.with_mean else np.zeros(dim)
    scale = np.asarray(scaler.scale_, np.float64) if scaler.with_std else np.ones(dim)
    if seen.min() < 0 or seen.max() >= n or len(set(seen)) != len(seen):
        raise PackagingRefused(f"classes seen {seen.tolist()} for {n} classes")
    weights, bias = np.zeros((dim, n)), np.full(n, -np.inf)
    if len(seen) == 2 and coef.shape[0] == 1:          # P(second) = sigmoid(raw): logits [0, raw]
        weights[:, seen[1]], bias[seen[0]], bias[seen[1]] = coef[0], 0.0, intercept[0]
    elif coef.shape[0] == len(seen) >= 3:
        weights[:, seen], bias[seen] = coef.T, intercept
    else:
        raise PackagingRefused(f"{coef.shape[0]} rows of coefficients for {len(seen)} classes")
    temperature = float(head.temperature)
    if not (np.isfinite(temperature) and temperature > 0):
        raise PackagingRefused(f"temperature {temperature}")
    return {"mean": mean, "scale": scale, "weights": weights, "bias": bias,
            "temperature": temperature, "seen": [bool(k in set(seen)) for k in range(n)]}


def head_graph(head, class_names: Sequence[str], details: Optional[Mapping] = None):
    """The head as an ONNX model (opset 18, IR 10), its class names and the backbone it reads
    in its metadata."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    if len(class_names) != int(head.n_classes):
        raise PackagingRefused(f"{len(class_names)} class names for {head.n_classes} classes")
    a = head_arrays(head)
    dim, n = a["weights"].shape
    constants = [numpy_helper.from_array(a["mean"], "mean"),
                 numpy_helper.from_array(a["scale"], "scale"),
                 numpy_helper.from_array(a["weights"], "weights"),
                 numpy_helper.from_array(a["bias"], "bias"),
                 numpy_helper.from_array(np.asarray(a["temperature"], np.float64), "temperature")]
    nodes = [helper.make_node("Cast", ["embedding"], ["x"], to=TensorProto.DOUBLE),
             helper.make_node("Sub", ["x", "mean"], ["centred"]),
             helper.make_node("Div", ["centred", "scale"], ["scaled"]),
             helper.make_node("MatMul", ["scaled", "weights"], ["products"]),
             helper.make_node("Add", ["products", "bias"], ["logits"]),
             helper.make_node("Div", ["logits", "temperature"], ["tempered"]),
             helper.make_node("Softmax", ["tempered"], ["probabilities"], axis=1)]
    graph = helper.make_graph(
        nodes, "steeldefect_head",
        [helper.make_tensor_value_info("embedding", TensorProto.FLOAT, ["batch", dim])],
        [helper.make_tensor_value_info("probabilities", TensorProto.DOUBLE, ["batch", n])],
        constants)
    proto = helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)],
                              ir_version=IR_VERSION, producer_name="steeldefect_serving")
    _set_metadata(proto, {"backbone_uri": head.backbone_uri,
                          "class_names": json.dumps(list(class_names)),
                          "classes_seen": json.dumps(a["seen"]),
                          "temperature": repr(a["temperature"]),
                          "n_labeled": int(head.n_labeled), "C": repr(float(head.C)),
                          "exported_with": json.dumps(versions(), sort_keys=True),
                          **(details or {})})
    onnx.checker.check_model(proto, full_check=True)
    return proto


def torch_embeddings(model, batch: np.ndarray) -> np.ndarray:
    """The reference embeddings: ``model`` in PyTorch, then ``backbones._l2``, as the store's
    embeddings were computed."""
    import torch

    from steeldefect_perception.backbones import _l2

    batch = np.ascontiguousarray(batch, np.float32)
    with torch.inference_mode():
        out = [model(torch.from_numpy(batch[k:k + MAX_BATCH])).numpy()
               for k in range(0, len(batch), MAX_BATCH)]
    return _l2(np.concatenate(out))


def reference_images(seed: int = 0) -> list:
    """Four synthetic images, encoded: (file name, bytes). Textures of sinusoids and noise,
    deterministic in ``seed``; the encoders' bytes are stored, not regenerated where the model
    is served."""
    from PIL import Image

    rng = np.random.default_rng(seed)

    def texture(height, width, channels):
        yy, xx = np.mgrid[0:height, 0:width] / max(height, width)
        out = []
        for _ in range(channels):
            fx, fy, phase = rng.uniform(2, 24), rng.uniform(2, 24), rng.uniform(0, 2 * np.pi)
            wave = np.sin(2 * np.pi * (fx * xx + fy * yy) + phase)
            out.append(127.5 + 70 * wave + rng.normal(0, 25, size=(height, width)))
        return np.clip(np.stack(out, axis=-1), 0, 255).astype(np.uint8)

    def encoded(array, mode, fmt, **options):
        buffer = io.BytesIO()
        image = Image.fromarray(array[..., 0] if mode == "L" else array)
        assert image.mode == mode, (image.mode, mode)
        image.save(buffer, format=fmt, **options)
        return buffer.getvalue()

    return [("grey_200x200.bmp", encoded(texture(200, 200, 1), "L", "BMP")),
            ("rgb_320x180.png", encoded(texture(180, 320, 3), "RGB", "PNG")),
            ("rgb_256x256.jpg", encoded(texture(256, 256, 3), "RGB", "JPEG", quality=90)),
            ("rgba_150x220.png", encoded(texture(220, 150, 4), "RGBA", "PNG"))]


def _json_bytes(value) -> bytes:
    return (json.dumps(value, indent=2, allow_nan=False) + "\n").encode("utf-8")


def package(folder, model, backbone_uri: str, head, class_names: Sequence[str],
            backbone_info: Mapping, head_info: Mapping, source_version: str,
            licence: Optional[Mapping[str, str]] = None, card: str = "",
            config: Optional[SessionConfig] = None):
    """Write the model folder and load it back (which checks it, the reference images
    included). Returns the :class:`ServedModel`.

    ``model`` is the backbone (a torch module) whose URI is ``backbone_uri``; ``head`` a fitted
    ``PerceptionHead`` that must read that backbone. ``licence`` maps file names to texts to
    write next to the model (the backbone's licence and the notice of its changes)."""
    folder = Path(folder)
    if head.backbone_uri != backbone_uri:
        raise PackagingRefused(f"the head was trained on {head.backbone_uri!r}, not on "
                               f"{backbone_uri!r}")
    if folder.exists() and any(folder.iterdir()):
        raise PackagingRefused(f"{folder} is not empty")
    (folder / REFERENCES).mkdir(parents=True, exist_ok=True)
    head_entry = folder / HEAD_FILE
    head_entry.write_bytes(head_graph(head, class_names).SerializeToString())
    import onnx

    files = {"backbone": export_backbone(model, folder / BACKBONE_FILE, backbone_uri),
             "head": _file_entry(head_entry, onnx)}
    refs, batch = [], []
    for name, data in reference_images():
        (folder / REFERENCES / name).write_bytes(data)
        batch.append(images.load(data))
        refs.append({"file": f"{REFERENCES}/{name}", "sha256": sha256_bytes(data)})
    embeddings = torch_embeddings(model, np.stack(batch))
    probabilities = head.predict_proba(embeddings)
    for item, e, p in zip(refs, embeddings, probabilities):
        item["embedding"] = [float(v) for v in e]
        item["probabilities"] = [float(v) for v in p]
    references = _json_bytes({"computed_with": "PyTorch (the backbone) and "
                                               "PerceptionHead.predict_proba (the head)",
                              "images": refs})
    (folder / REFERENCES / "references.json").write_bytes(references)
    seen = head_arrays(head)["seen"]
    manifest = {
        "format": FORMAT,
        "model_id": model_id(files["backbone"]["sha256"], files["head"]["sha256"], class_names),
        "class_names": list(class_names), "classes_seen": seen,
        "preprocessing": images.PREPROCESSING,
        "files": files,
        "backbone": {"uri": backbone_uri, "embedding_dim": int(embeddings.shape[1]),
                     "traced_max_batch": TRACED_MAX_BATCH, **dict(backbone_info)},
        "head": {"backbone_uri": head.backbone_uri, "n_classes": int(head.n_classes),
                 "n_labeled": int(head.n_labeled), "temperature": float(head.temperature),
                 "C": float(head.C), **dict(head_info)},
        "max_batch": MAX_BATCH,
        "references": {"file": f"{REFERENCES}/references.json",
                       "sha256": sha256_bytes(references)},
        "exported_with": versions(),
        "source_version": source_version,
    }
    for name, text in (licence or {}).items():
        (folder / name).write_bytes(text.encode("utf-8"))
    if card:
        (folder / "MODEL_CARD.md").write_bytes(card.encode("utf-8"))
    manifest_bytes = _json_bytes(manifest)
    found = [m.decode() for m in _local_markers() if m in manifest_bytes]
    if found:
        raise PackagingRefused(f"{MANIFEST} would hold local paths ({found})")
    (folder / MANIFEST).write_bytes(manifest_bytes)
    return ServedModel.load(folder, config)
