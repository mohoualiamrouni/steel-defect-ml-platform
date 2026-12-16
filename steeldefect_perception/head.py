"""The perception head: a multinomial logistic regression on a frozen embedding, its
probabilities scaled by a temperature, registered in MLflow as ``steeldefect_perception``
with the backbone whose embedding it reads.

The head is what changes at each active-learning cycle; the backbone changes rarely. A row
of the OBT names both: ``cnn_model_uri`` the backbone, ``classifier_model_version`` the head.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from steeldefect_perception import protocol

REGISTERED_MODEL = "steeldefect_perception"


class PerceptionHead:
    """``fit(X, y)`` on L2-normalised embeddings; ``predict_proba`` gives every class of
    ``n_classes`` (0 for a class the labels never showed), scaled by the temperature that
    5-fold cross-validation within the labels finds."""

    def __init__(self, n_classes: int, backbone_uri: str, C: float = protocol.HEAD_C,
                 seed: int = 0):
        self.n_classes, self.backbone_uri, self.C, self.seed = n_classes, backbone_uri, C, seed
        self.temperature = 1.0
        self.pipeline = None
        self.n_labeled = 0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PerceptionHead":
        X, y = np.asarray(X, np.float64), np.asarray(y, int)
        if y.min() < 0 or y.max() >= self.n_classes:
            raise ValueError(f"labels outside 0..{self.n_classes - 1}")
        if len(np.unique(y)) < 2:
            raise ValueError("the head needs labels of at least two classes")
        self.pipeline = protocol.fit_head(X, y, self.C)
        self.temperature = protocol.cross_validated_temperature(X, y, self.n_classes,
                                                                seed=self.seed)
        self.n_labeled = len(y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.pipeline is None:
            raise RuntimeError("the head is not fitted")
        logits = protocol.class_logits(self.pipeline, np.asarray(X, np.float64), self.n_classes)
        return protocol.softmax(logits, self.temperature)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)


def register_head(head: PerceptionHead, embedding_example: np.ndarray,
                  registered_model_name: str = REGISTERED_MODEL,
                  weights_sha256: Optional[str] = None) -> Tuple[str, int]:
    """Log ``head`` in the active MLflow run, register it, and return (URI, version).

    The run records the backbone URI (and the SHA-256 of its weights, when given), the
    temperature and the number of labels; the model is serialised with cloudpickle, as the
    other registered models of the repository, with a signature (an embedding in, a class
    out). Registering does not move ``@champion``: the A/B gate does, through its job.
    """
    import inspect

    import mlflow
    from mlflow.models import infer_signature

    example = np.asarray(embedding_example, np.float64)
    mlflow.log_params({"backbone_uri": head.backbone_uri, "C": head.C,
                       "n_labeled": head.n_labeled, "n_classes": head.n_classes})
    mlflow.log_metric("temperature", float(head.temperature))
    if weights_sha256:
        mlflow.set_tag("backbone_weights_sha256", weights_sha256)
    signature = infer_signature(example, head.predict(example))
    parameters = inspect.signature(mlflow.sklearn.log_model).parameters
    where = {"name": "model"} if "name" in parameters else {"artifact_path": "model"}
    info = mlflow.sklearn.log_model(head, serialization_format="cloudpickle",
                                    signature=signature,
                                    registered_model_name=registered_model_name, **where)
    version = getattr(info, "registered_model_version", None)
    if version is None:   # MLflow versions whose ModelInfo does not carry it
        run_id = mlflow.active_run().info.run_id
        found = mlflow.tracking.MlflowClient().search_model_versions(
            f"name = '{registered_model_name}' and run_id = '{run_id}'")
        version = max(int(v.version) for v in found)
    return info.model_uri, int(version)
