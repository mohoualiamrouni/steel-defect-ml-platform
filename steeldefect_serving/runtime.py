"""The served model: ``backbone.onnx`` (a preprocessed image in, its L2-normalised embedding out),
``head.onnx`` (an embedding in, the probability of each class out) and ``model.json``, checked
when they are loaded and run by ONNX Runtime with one explicit session configuration.

:meth:`ServedModel.load` refuses a model folder

- whose files do not have the SHA-256 that ``model.json`` records;
- whose head reads another backbone than the one in the folder (the URI in the head's
  metadata against the backbone's, and those ``model.json`` names), or whose class names differ
  between the head's metadata (which the head's SHA-256 covers) and ``model.json``;
- whose manifest describes another preprocessing than :data:`.images.PREPROCESSING`;
- whose reference images, scored here, are further from the values computed with PyTorch when
  the model was packaged than :data:`EMBEDDING_TOLERANCE` and :data:`PROBABILITY_TOLERANCE`.
  This checks the decoder, the preprocessing and the runtime's kernels where the model is
  served, not only where it was exported.

The session configuration (:class:`SessionConfig`) is the same for the API, the batch mode and
the measurements: a fixed number of intra-op threads, one inter-op thread, sequential
execution, and no spin-waiting. In the design review, ONNX Runtime's default spin-waiting made a
batch of one 4 to 6 times slower on the laptop the latency is measured on (866 ms against
150 ms), its threads spinning on cores that the work needed.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np

from steeldefect_serving import images

FORMAT = 1
MANIFEST = "model.json"
#: The largest batch one call of a session runs: longer inputs are split.
MAX_BATCH = 32
#: The reference images' tolerances: the design criterion on embeddings (largest absolute
#: difference), and on probabilities a bound that a head of temperature 0.05 at a decision
#: boundary respects under an embedding error of 1e-6.
EMBEDDING_TOLERANCE = 1e-4
PROBABILITY_TOLERANCE = 1e-3
#: Below this margin between its two highest probabilities, a reference image's class may
#: change under that error: its class is not compared.
MARGIN = 1e-3
THREADS_VARIABLE = "STEELDEFECT_SERVING_THREADS"
#: Metadata keys of the ONNX files (``metadata_props``).
META_PREFIX = "steeldefect."


class ModelRefused(RuntimeError):
    """The model folder fails a check: nothing is served."""


CGROUP_CPU_MAX = "/sys/fs/cgroup/cpu.max"


def available_cores(cpu_max: str = CGROUP_CPU_MAX) -> int:
    """The cores this process may use: its CPU affinity where the system tells it (Linux),
    else the machine's count, capped by a cgroup v2 quota (``cpu.max``, as ``docker run
    --cpus`` sets it), rounded up."""
    if hasattr(os, "sched_getaffinity"):
        cores = len(os.sched_getaffinity(0))
    else:
        cores = os.cpu_count() or 1
    try:
        with open(cpu_max, encoding="ascii") as fh:
            quota, period = fh.read().split()[:2]
        if quota != "max":
            cores = min(cores, max(1, math.ceil(int(quota) / int(period))))
    except (OSError, ValueError):
        pass
    return max(1, cores)


@dataclass(frozen=True)
class SessionConfig:
    """ONNX Runtime's session options, the same wherever the model runs."""
    intra_op_threads: int
    inter_op_threads: int = 1
    allow_spinning: bool = False
    execution_mode: str = "sequential"
    graph_optimization: str = "all"

    def __post_init__(self):
        if self.intra_op_threads < 1 or self.inter_op_threads < 1:
            raise ValueError("thread counts must be at least 1")
        if self.execution_mode not in ("sequential", "parallel"):
            raise ValueError(f"execution mode {self.execution_mode!r}")
        if self.graph_optimization not in ("disable", "basic", "extended", "all"):
            raise ValueError(f"graph optimisation {self.graph_optimization!r}")

    @classmethod
    def from_environment(cls, environ: Optional[Mapping[str, str]] = None) -> "SessionConfig":
        """``STEELDEFECT_SERVING_THREADS`` intra-op threads, else :func:`available_cores`."""
        value = (os.environ if environ is None else environ).get(THREADS_VARIABLE, "").strip()
        if value:
            if not value.isdigit() or int(value) < 1:
                raise ValueError(f"{THREADS_VARIABLE}={value!r}: a positive integer is needed")
            return cls(intra_op_threads=int(value))
        return cls(intra_op_threads=available_cores())

    def options(self, intra_op_threads: Optional[int] = None):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = intra_op_threads or self.intra_op_threads
        opts.inter_op_num_threads = self.inter_op_threads
        opts.execution_mode = (ort.ExecutionMode.ORT_SEQUENTIAL
                               if self.execution_mode == "sequential"
                               else ort.ExecutionMode.ORT_PARALLEL)
        opts.graph_optimization_level = {
            "disable": ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
            "basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
            "extended": ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
            "all": ort.GraphOptimizationLevel.ORT_ENABLE_ALL}[self.graph_optimization]
        spinning = "1" if self.allow_spinning else "0"
        opts.add_session_config_entry("session.intra_op.allow_spinning", spinning)
        opts.add_session_config_entry("session.inter_op.allow_spinning", spinning)
        opts.log_severity_level = 3
        return opts

    def as_dict(self) -> dict:
        return asdict(self)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def model_id(backbone_sha256: str, head_sha256: str, class_names: Sequence[str],
             preprocessing: Mapping = images.PREPROCESSING) -> str:
    """The model's identifier: the first 16 hexadecimal digits of the SHA-256 of both files'
    digests, the preprocessing and the class names. A registered name and version repeat
    across registries; this does not."""
    content = json.dumps({"backbone_sha256": backbone_sha256, "head_sha256": head_sha256,
                          "class_names": list(class_names), "preprocessing": dict(preprocessing)},
                         sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]


def _metadata(session) -> Dict[str, str]:
    found = session.get_modelmeta().custom_metadata_map
    return {key[len(META_PREFIX):]: value for key, value in found.items()
            if key.startswith(META_PREFIX)}


def top_two_margin(probabilities: np.ndarray) -> np.ndarray:
    """The difference between each row's two highest probabilities."""
    ordered = np.sort(np.asarray(probabilities, np.float64), axis=1)
    return ordered[:, -1] - ordered[:, -2]


class ServedModel:
    """A checked model folder and its two sessions. Build it with :meth:`load`."""

    def __init__(self, manifest: dict, backbone, head, config: SessionConfig):
        self.manifest, self._backbone, self._head, self.config = manifest, backbone, head, config
        self.class_names: List[str] = list(manifest["class_names"])
        self.classes_seen: List[bool] = [bool(v) for v in manifest["classes_seen"]]
        self.model_id: str = manifest["model_id"]
        self.reference_check: Optional[dict] = None

    @classmethod
    def load(cls, folder, config: Optional[SessionConfig] = None,
             check_references: bool = True) -> "ServedModel":
        import onnxruntime as ort

        folder = Path(folder)
        config = config or SessionConfig.from_environment()
        try:
            manifest = json.loads((folder / MANIFEST).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ModelRefused(f"{MANIFEST} cannot be read: {exc}") from None
        if manifest.get("format") != FORMAT:
            raise ModelRefused(f"{MANIFEST} has format {manifest.get('format')!r}, not {FORMAT}")
        if manifest.get("preprocessing") != images.PREPROCESSING:
            raise ModelRefused("the manifest describes another preprocessing than the runtime's")
        sessions = {}
        for part in ("backbone", "head"):
            entry = manifest["files"][part]
            data = (folder / entry["file"]).read_bytes()
            if sha256_bytes(data) != entry["sha256"]:
                raise ModelRefused(f"{entry['file']} does not have the SHA-256 {MANIFEST} records")
            # The session is built from the bytes that were hashed, not from the file again.
            threads = config.intra_op_threads if part == "backbone" else 1
            sessions[part] = ort.InferenceSession(data, sess_options=config.options(threads),
                                                  providers=["CPUExecutionProvider"])
        backbone_meta, head_meta = _metadata(sessions["backbone"]), _metadata(sessions["head"])
        if head_meta.get("backbone_uri") != backbone_meta.get("model_uri"):
            raise ModelRefused(f"the head reads {head_meta.get('backbone_uri')!r}, the backbone "
                               f"is {backbone_meta.get('model_uri')!r}")
        named = {manifest["backbone"].get("uri"), manifest["head"].get("backbone_uri")}
        if named != {backbone_meta.get("model_uri")}:
            raise ModelRefused(f"{MANIFEST} names the backbone {sorted(map(str, named))}, the "
                               f"graph is {backbone_meta.get('model_uri')!r}")
        if json.loads(head_meta.get("class_names", "null")) != manifest["class_names"] or \
                json.loads(head_meta.get("classes_seen", "null")) != manifest["classes_seen"]:
            raise ModelRefused("the class names or the classes seen differ between the head and "
                               f"{MANIFEST}")
        n_classes = sessions["head"].get_outputs()[0].shape[-1]
        if n_classes != len(manifest["class_names"]):
            raise ModelRefused(f"the head gives {n_classes} probabilities for "
                               f"{len(manifest['class_names'])} class names")
        expected = model_id(manifest["files"]["backbone"]["sha256"],
                            manifest["files"]["head"]["sha256"], manifest["class_names"])
        if manifest.get("model_id") != expected:
            raise ModelRefused(f"{MANIFEST} names the model {manifest.get('model_id')!r}, its "
                               f"files make it {expected!r}")
        model = cls(manifest, sessions["backbone"], sessions["head"], config)
        if check_references:
            model.reference_check = model.check_references(folder)
            if not model.reference_check["passed"]:
                raise ModelRefused(f"the reference images are not reproduced here: "
                                   f"{model.reference_check}")
        return model

    # The two graphs ------------------------------------------------------------------------

    def embed(self, batch: np.ndarray) -> np.ndarray:
        """(n, 3, 224, 224) float32 -> (n, dim) float32 of L2 norm 1."""
        batch = np.ascontiguousarray(batch, dtype=np.float32)
        if batch.ndim != 4 or batch.shape[1:] != (3, images.SIZE, images.SIZE):
            raise ValueError(f"expected (n, 3, {images.SIZE}, {images.SIZE}), got {batch.shape}")
        out = [self._backbone.run(None, {"image": batch[k:k + MAX_BATCH]})[0]
               for k in range(0, len(batch), MAX_BATCH)]
        return np.concatenate(out) if out else np.zeros((0, self.embedding_dim), np.float32)

    def probabilities(self, embeddings: np.ndarray) -> np.ndarray:
        """(n, dim) float32 -> (n, classes) float64."""
        embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
        out = [self._head.run(None, {"embedding": embeddings[k:k + MAX_BATCH]})[0]
               for k in range(0, len(embeddings), MAX_BATCH)]
        return (np.concatenate(out) if out
                else np.zeros((0, len(self.class_names)))).astype(np.float64)

    @property
    def embedding_dim(self) -> int:
        return int(self.manifest["backbone"]["embedding_dim"])

    def predict_arrays(self, batch: np.ndarray):
        """The embeddings and the probabilities of preprocessed images."""
        embeddings = self.embed(batch)
        return embeddings, self.probabilities(embeddings)

    def predictions(self, probabilities: np.ndarray) -> List[dict]:
        """One record per row: the class of highest probability, that probability, and every
        class's probability (0 for a class the head's labels never showed: it cannot be
        predicted, which is not a judgement on the image)."""
        out = []
        for row in np.asarray(probabilities, np.float64):
            k = int(np.argmax(row))
            out.append({"class": self.class_names[k], "confidence": float(row[k]),
                        "probabilities": {name: float(p)
                                          for name, p in zip(self.class_names, row)}})
        return out

    # Checks and description ----------------------------------------------------------------

    def check_references(self, folder) -> dict:
        """The reference images of the package, decoded and scored here, against the values
        computed with PyTorch when it was packaged."""
        folder = Path(folder)
        entry = self.manifest["references"]
        data = (folder / entry["file"]).read_bytes()
        if sha256_bytes(data) != entry["sha256"]:
            raise ModelRefused(f"{entry['file']} does not have the SHA-256 {MANIFEST} records")
        stored = json.loads(data)
        batch, names = [], []
        for item in stored["images"]:
            raw = (folder / item["file"]).read_bytes()
            if sha256_bytes(raw) != item["sha256"]:
                raise ModelRefused(f"{item['file']} does not have the SHA-256 recorded for it")
            batch.append(images.load(raw))
            names.append(item["file"])
        embeddings, probabilities = self.predict_arrays(np.stack(batch))
        want_e = np.asarray([item["embedding"] for item in stored["images"]], np.float32)
        want_p = np.asarray([item["probabilities"] for item in stored["images"]], np.float64)
        de = float(np.abs(embeddings - want_e).max())
        dp = float(np.abs(probabilities - want_p).max())
        decided = top_two_margin(want_p) > MARGIN
        same = bool((probabilities.argmax(1) == want_p.argmax(1))[decided].all())
        return {"images": names, "max_abs_embedding": de, "max_abs_probability": dp,
                "classes_compared": int(decided.sum()), "same_classes": same,
                "tolerances": {"embedding": EMBEDDING_TOLERANCE,
                               "probability": PROBABILITY_TOLERANCE, "margin": MARGIN},
                "passed": bool(de < EMBEDDING_TOLERANCE and dp < PROBABILITY_TOLERANCE
                               and same)}

    def describe(self) -> dict:
        """What ``GET /model`` shows: the manifest (which holds no local path), the session
        configuration and the reference check."""
        return {**self.manifest, "session": self.config.as_dict(),
                "reference_check": self.reference_check}
