"""The contract of the defect-regrouping jobs on Databricks: the OBT rows they read, the
table they write and the model they register.

* Input: rows of ``steeldefect.obt_segmentations`` with a ``defect_kind`` of 'local' or
  'group' and a CNN vector (:data:`ASSIGNABLE`). A row's features are its 960-d
  ``cnn_vector`` and its 24 morphology descriptors (``obt_schema.MORPHO_NAMES``). The model
  sees the descriptors twice, as the mean and the max over the regions of a segmentation,
  which has one region in the OBT: the 48-column ``mean_max`` layout of
  ``segmentation_features`` that the NEU run also uses.
* Model: a :class:`RegroupModel`, registered as a new version by script 2. It holds the
  fusion fitted on the training rows (block scalers and PCA), the clusterer, and the
  regrouping proposal of the training clustering, so that script 3 transforms a new row
  exactly as the training rows were. Script 3 serves the version that ``@champion`` points
  at; nothing in the jobs moves that alias.
* Output: ``steeldefect.defect_regrouping`` (columns in ``obt_schema``): one row per
  segmentation and model version, from training (``source = 'training'``, with the run's
  H2 measures) or from serving (``source = 'online'``). Cluster ids of two versions are
  unrelated, so every row names its version. A row whose features are missing or invalid
  keeps its row: no cluster, and ``error`` says why.

It imports no Spark: the scripts call these functions inside ``mapInPandas``, and the tests
call them directly.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional, Tuple

import numpy as np
import pandas as pd

from steeldefect_platform.obt_schema import CNN_DIM, MORPHO_NAMES, ddl_columns, ddl_schema

OBT_TABLE = "steeldefect.obt_segmentations"
REGROUP_TABLE = "steeldefect.defect_regrouping"

#: Columns of :data:`REGROUP_TABLE`, in order, with their Spark types, as obt_schema
#: declares them.
REGROUP_COLUMNS: List[Tuple[str, str]] = ddl_columns(REGROUP_TABLE)

SOURCES = ("training", "online")

#: The fusion the jobs fit: each block scaled on its own, then a PCA of the concatenation.
FUSION_METHOD = "concat_scale"

#: The OBT rows the jobs assign: defects with a CNN vector.
ASSIGNABLE = "defect_kind IN ('local', 'group') AND cnn_vector IS NOT NULL"

#: The OBT columns the jobs read.
INPUT_COLUMNS = ["segmentation_id", "expert_group", "defect_type", "cnn_vector",
                 *MORPHO_NAMES]

#: Names of the CNN values in the registered model's signature.
CNN_COLUMNS = [f"cnn_{i:03d}" for i in range(CNN_DIM)]


def regroup_schema() -> str:
    """The Spark DDL schema of :data:`REGROUP_TABLE`, for ``createDataFrame`` and
    ``mapInPandas``."""
    return ddl_schema(REGROUP_TABLE)


def as_int(value, name: str, minimum: Optional[int] = None) -> int:
    """An integer job parameter: an int, or a string of digits (job parameters arrive as
    strings), at least ``minimum``."""
    if isinstance(value, str) and value.strip().lstrip("-").isdigit():
        value = int(value.strip())
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {value}")
    return int(value)


def as_fraction(value, name: str) -> float:
    """A fraction job parameter in [0, 1], from a number or a string."""
    try:
        fraction = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number in [0, 1], got {value!r}") from None
    if not 0.0 <= fraction <= 1.0:
        raise ValueError(f"{name} must be in [0, 1], got {fraction}")
    return fraction


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------

def feature_blocks(rows: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, List[Optional[str]]]:
    """The CNN (n, 960) and morphology (n, 24) blocks of OBT rows, and each row's error.

    A row whose CNN vector is missing, of another length or not finite, or one of whose
    descriptors is missing or not finite, gets NaN values and its error; the others get
    None.
    """
    n = len(rows)
    cnn = np.full((n, CNN_DIM), np.nan)
    morpho = np.full((n, len(MORPHO_NAMES)), np.nan)
    errors: List[Optional[str]] = [None] * n
    descriptors = rows[MORPHO_NAMES].to_numpy(dtype=np.float64, na_value=np.nan)
    for i, vector in enumerate(rows["cnn_vector"].tolist()):
        try:
            if vector is None:
                raise ValueError("cnn_vector is null")
            values = np.asarray(vector, dtype=np.float64)
            if values.shape != (CNN_DIM,):
                raise ValueError(f"cnn_vector has {values.size} values, not {CNN_DIM}")
            if not np.isfinite(values).all():
                raise ValueError("cnn_vector holds NaN or infinite values")
            bad = [name for name, x in zip(MORPHO_NAMES, descriptors[i]) if not np.isfinite(x)]
            if bad:
                raise ValueError("morphology descriptors missing or not finite: "
                                 + ", ".join(bad[:3]) + (", ..." if len(bad) > 3 else ""))
            cnn[i] = values
            morpho[i] = descriptors[i]
        except (TypeError, ValueError) as exc:  # one bad row is marked, never a job failure
            errors[i] = f"{type(exc).__name__}: {exc}"
    return cnn, morpho, errors


def segmentation_block(morpho: np.ndarray) -> np.ndarray:
    """The 48 segmentation columns the fusion takes: the 24 descriptors as the mean, then
    as the max, over the regions of a segmentation, which has one region in the OBT."""
    morpho = np.asarray(morpho, dtype=np.float32)
    return np.hstack([morpho, morpho])


# ---------------------------------------------------------------------------
# The registered model
# ---------------------------------------------------------------------------

class RegroupModel:
    """What a registered version serves: the fusion fitted on its training rows, the
    clusterer, and the regrouping proposal of its training clustering.

    ``fusion_info`` is the info of ``fuse_features``; ``clusterer`` a fitted
    ``DefectClusterer``; ``group_map`` the proposal's map from expert group to proposed
    family, whose ids (:attr:`family_ids`) number the families in sorted order.
    """

    def __init__(self, fusion_info: dict, clusterer, group_map: Dict[str, str]):
        self.fusion_info = fusion_info
        self.clusterer = clusterer
        self.group_map = dict(group_map)
        self.family_ids = {family: i for i, family in
                           enumerate(sorted(set(self.group_map.values())))}
        self.cnn_dim = CNN_DIM
        self.morpho_names = list(MORPHO_NAMES)

    def features(self, cnn: np.ndarray, morpho: np.ndarray) -> np.ndarray:
        """The fused features of rows, with the transform fitted on the training rows."""
        from defect_clustering.features.feature_fusion import transform_features
        return transform_features(np.asarray(cnn, dtype=np.float32),
                                  segmentation_block(morpho), self.fusion_info)

    def assign_batch(self, cnn: np.ndarray, morpho: np.ndarray) -> Dict[str, np.ndarray]:
        """``DefectClusterer.assign_batch`` of the fused features of rows."""
        if len(cnn) == 0:
            return {"cluster_id": np.empty(0, np.int64), "confidence": np.empty(0),
                    "is_outlier": np.empty(0, bool)}
        return self.clusterer.assign_batch(self.features(cnn, morpho))

    def proposed_group_ids(self, expert_groups) -> pd.arrays.IntegerArray:
        """The id of the proposed family of each expert group; NA for a group the
        proposal does not know."""
        return pd.array([self.family_ids[self.group_map[g]] if g in self.group_map else pd.NA
                         for g in expert_groups], dtype="Int32")

    def predict(self, frame) -> np.ndarray:
        """The cluster ids of rows: a DataFrame with the signature's columns (``cnn_000``
        to ``cnn_959``, then the 24 descriptors), or an array of those 984 columns."""
        if isinstance(frame, pd.DataFrame):
            values = frame[CNN_COLUMNS + MORPHO_NAMES].to_numpy(np.float64)
        else:
            values = np.asarray(frame, dtype=np.float64)
        return self.assign_batch(values[:, :CNN_DIM], values[:, CNN_DIM:])["cluster_id"]


def example_frame(cnn: np.ndarray, morpho: np.ndarray) -> pd.DataFrame:
    """Rows in the registered model's input form, e.g. a few training rows for its
    signature."""
    return pd.DataFrame(np.hstack([np.asarray(cnn, np.float64), np.asarray(morpho, np.float64)]),
                        columns=CNN_COLUMNS + list(MORPHO_NAMES))


def log_regroup_model(model: RegroupModel, example: pd.DataFrame,
                      registered_model_name: str) -> Tuple[str, int]:
    """Log ``model`` in the active MLflow run, register it, and return (URI, version).

    Serialised with cloudpickle, MLflow's default on Databricks; elsewhere recent MLflow
    versions default to skops, which loads only the types it is told to trust, so naming
    the format keeps the model the same wherever the job runs. The signature (the 984 named
    inputs, a cluster id out) is required by Unity Catalog.
    """
    import inspect

    import mlflow
    from mlflow.models import infer_signature

    signature = infer_signature(example, model.predict(example))
    parameters = inspect.signature(mlflow.sklearn.log_model).parameters
    # MLflow 3 calls the artifact name `name`; `artifact_path` is its deprecated alias.
    where = {"name": "model"} if "name" in parameters else {"artifact_path": "model"}
    info = mlflow.sklearn.log_model(model, serialization_format="cloudpickle",
                                    signature=signature,
                                    registered_model_name=registered_model_name, **where)
    version = getattr(info, "registered_model_version", None)
    if version is None:   # MLflow versions whose ModelInfo does not carry it
        run_id = mlflow.active_run().info.run_id
        found = mlflow.tracking.MlflowClient().search_model_versions(
            f"name = '{registered_model_name}' and run_id = '{run_id}'")
        version = max(int(v.version) for v in found)
    return info.model_uri, int(version)


# ---------------------------------------------------------------------------
# Rows of the regrouping table
# ---------------------------------------------------------------------------

H2_COLUMNS = ("nmi_cnn_only", "nmi_fusion", "ari")


def assignment_frame(rows: pd.DataFrame, assigned: Dict[str, np.ndarray],
                     errors: List[Optional[str]], model: RegroupModel, model_name: str,
                     model_version: int, source: str, created_ts: pd.Timestamp,
                     run_id: str, h2: Optional[Dict[str, float]] = None) -> pd.DataFrame:
    """``defect_regrouping`` rows for the OBT rows of ``rows``.

    ``assigned`` holds :meth:`RegroupModel.assign_batch` arrays for the rows whose
    ``errors`` entry is None, in order; the other rows get no cluster and their error.
    ``h2`` holds the training run's ``nmi_cnn_only``, ``nmi_fusion`` and ``ari``, null on
    online rows.
    """
    if source not in SOURCES:
        raise ValueError(f"source must be one of {SOURCES}, got {source!r}")
    if created_ts.tzinfo is None:
        raise ValueError("created_ts must be timezone-aware (UTC)")
    ok = np.array([e is None for e in errors], dtype=bool)
    if len(assigned["cluster_id"]) != int(ok.sum()):
        raise ValueError(f"{len(assigned['cluster_id'])} assignments for {int(ok.sum())} "
                         f"assignable rows")
    n = len(rows)
    cluster = pd.array([pd.NA] * n, dtype="Int32")
    confidence = np.full(n, np.nan)
    outlier = pd.array([pd.NA] * n, dtype="boolean")
    cluster[ok] = assigned["cluster_id"].astype(np.int32)
    confidence[ok] = assigned["confidence"]
    outlier[ok] = assigned["is_outlier"]

    index = rows.index
    out = pd.DataFrame(index=index)
    out["run_id"] = pd.Series([str(run_id)] * n, index=index, dtype=object)
    out["segmentation_id"] = rows["segmentation_id"].astype(object)
    out["expert_group"] = rows["expert_group"].astype(object)
    out["cluster_id"] = pd.Series(cluster, index=index)
    out["proposed_group_id"] = pd.Series(model.proposed_group_ids(rows["expert_group"]),
                                         index=index)
    out["confidence"] = confidence
    out["is_outlier"] = pd.Series(outlier, index=index)
    out["error"] = pd.Series(list(errors), index=index, dtype=object)
    for name in H2_COLUMNS:
        out[name] = float((h2 or {}).get(name, np.nan))
    out["fusion_method"] = pd.Series([FUSION_METHOD] * n, index=index, dtype=object)
    out["model_name"] = pd.Series([model_name] * n, index=index, dtype=object)
    out["model_version"] = pd.Series([int(model_version)] * n, index=index, dtype="Int32")
    out["model_uri"] = pd.Series([f"models:/{model_name}/{int(model_version)}"] * n,
                                 index=index, dtype=object)
    out["source"] = pd.Series([source] * n, index=index, dtype=object)
    out["created_ts"] = pd.Series([created_ts.tz_convert("UTC")] * n, index=index)
    return out[[name for name, _ in REGROUP_COLUMNS]]


def assign_rows(rows: pd.DataFrame, model: RegroupModel, model_name: str, model_version: int,
                created_ts: pd.Timestamp, run_id: str, source: str = "online",
                h2: Optional[Dict[str, float]] = None) -> pd.DataFrame:
    """``defect_regrouping`` rows for OBT rows: the rows with valid features are assigned
    in one :meth:`RegroupModel.assign_batch` call; the others keep their error."""
    cnn, morpho, errors = feature_blocks(rows)
    ok = np.array([e is None for e in errors], dtype=bool)
    assigned = model.assign_batch(cnn[ok], morpho[ok])
    return assignment_frame(rows, assigned, errors, model, model_name, model_version, source,
                            created_ts, run_id, h2)


def _repository_root() -> str:
    return str(Path(__file__).resolve().parents[1])


def regroup_assigner(model: RegroupModel, model_name: str, model_version: int,
                     created_ts: pd.Timestamp, run_id: str, root: Optional[str] = None
                     ) -> Callable[[Iterator[pd.DataFrame]], Iterator[pd.DataFrame]]:
    """The function script 3 hands to ``mapInPandas``.

    The model travels inside the function, pickled on the driver; each task unpickles it
    once and assigns all its rows with it, batch by batch. The function carries the
    repository's path (``root``, default: the checkout this module comes from) and imports
    the package from there before it unpickles the model, whose classes the package
    defines: a worker without the package on its path still runs it.
    """
    root = root or _repository_root()
    payload = pickle.dumps(model)

    def assign(batches: Iterator[pd.DataFrame]) -> Iterator[pd.DataFrame]:
        import pickle
        import sys
        if root not in sys.path:
            sys.path.insert(0, root)
        from defect_clustering.serving import assign_rows
        served = pickle.loads(payload)
        for rows in batches:
            yield assign_rows(rows, served, model_name, model_version, created_ts, run_id)
    return assign
