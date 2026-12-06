"""The contract between the flatness jobs on Databricks: two tables and one model.

The three scripts of ``flatness_clustering/databricks/`` exchange two Delta tables and a
registered model. This module defines the tables (columns, Spark types, and the pandas
form the jobs produce) and does the per-coil work: decode a profile, extract its features,
assign coils to the clusters of a model, log a model. It imports no Spark: the scripts call
these functions inside ``mapInPandas``, and the tests call them directly.

* ``coil_features``: one row per coil, written by script 1 and read by script 2. A coil
  whose profile fails to decode, or whose extraction fails, keeps its row: its 1,105
  features are null and ``extraction_error`` says why. Script 2 leaves such rows out.
* ``cluster_assignments``: one row per coil and model version. Script 2 appends the
  training coils (``source = 'training'``), script 3 the new coils (``source = 'online'``).
  Cluster ids from two model versions are unrelated (k-means numbers its clusters in no
  particular order), so every row names the model and the version that assigned it. A coil
  that cannot be assigned keeps its row too: no cluster, and ``error`` says why.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

#: How a profile is stored in ``profile_blob``: raw little-endian float32, row-major,
#: ``profile_width`` x ``profile_length`` values, no header and no compression.
PROFILE_DTYPE = np.dtype("<f4")

#: The feature variant the jobs extract with; script 2 stores it on the model, and script 3
#: extracts with the variant of the model it serves.
FEATURE_VARIANT = "rocket"

META_COLUMNS: List[Tuple[str, str]] = [
    ("coil_id", "STRING"), ("grade", "STRING"), ("customer", "STRING"),
    ("timestamp", "TIMESTAMP"),
]

#: Columns of ``cluster_assignments``, in order, with their Spark types.
ASSIGNMENT_COLUMNS: List[Tuple[str, str]] = META_COLUMNS + [
    ("cluster_id", "INT"),          # null when the coil could not be assigned
    ("confidence", "DOUBLE"),       # DEC soft assignment of the cluster, in (0, 1]
    ("is_outlier", "BOOLEAN"),
    ("error", "STRING"),            # null when the coil was assigned
    ("model_name", "STRING"),
    ("model_version", "INT"),
    ("source", "STRING"),           # 'training' (script 2) or 'online' (script 3)
    ("assigned_at", "TIMESTAMP"),   # one UTC instant per run, or per micro-batch
]

SOURCES = ("training", "online")

#: Rows per Arrow batch handed to the jobs' Python workers. Every raw row carries a whole
#: profile (1.2 MB for 150 x 2,000 points), and Spark's default of 10,000 rows would hand a
#: worker 12 GB at once.
ARROW_BATCH_ROWS = 64


def limit_arrow_batches(spark, rows: int = ARROW_BATCH_ROWS) -> None:
    """Cap the rows per Arrow batch of ``spark``'s session, when the session allows it."""
    try:
        spark.conf.set("spark.sql.execution.arrow.maxRecordsPerBatch", str(int(rows)))
    except Exception as exc:  # some managed sessions refuse configuration changes
        print(f"[flatness] WARNING: the Arrow batches keep their size: {exc}")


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


def feature_columns() -> List[Tuple[str, str]]:
    """Columns of ``coil_features``, in order, with their Spark types."""
    from flatness_clustering.features.statistical_features import feature_names
    return META_COLUMNS + [("extraction_error", "STRING")] + [
        (name, "DOUBLE") for name in feature_names()]


def ddl(columns: Sequence[Tuple[str, str]]) -> str:
    """The Spark DDL of ``columns``, e.g. for ``mapInPandas(..., schema=ddl(...))``."""
    return ", ".join(f"`{name}` {kind}" for name, kind in columns)


# ---------------------------------------------------------------------------
# Profiles
# ---------------------------------------------------------------------------

def encode_profile(profile: np.ndarray) -> bytes:
    """The ``profile_blob`` of a (width, length) profile."""
    return np.ascontiguousarray(profile, dtype=PROFILE_DTYPE).tobytes()


def decode_profile(blob, width, length) -> np.ndarray:
    """The (width, length) float32 profile stored in ``blob``.

    Raises ValueError when the sizes are not positive or the blob does not hold exactly
    width x length float32 values.
    """
    width, length = int(width), int(length)
    if width <= 0 or length <= 0:
        raise ValueError(f"profile_width and profile_length must be positive, "
                         f"got {width} and {length}")
    expected = width * length * PROFILE_DTYPE.itemsize
    size = None if blob is None else len(blob)
    if size != expected:
        raise ValueError(f"profile_blob holds {size} bytes; {width} x {length} float32 "
                         f"values need {expected}")
    return np.frombuffer(blob, dtype=PROFILE_DTYPE).reshape(width, length)


def _error_text(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


def _meta_frame(rows: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=rows.index)
    for name, kind in META_COLUMNS:
        out[name] = (pd.to_datetime(rows[name]) if kind == "TIMESTAMP"
                     else rows[name].astype(object))
    return out


# ---------------------------------------------------------------------------
# Script 1: features
# ---------------------------------------------------------------------------

def extract_features_frame(raw: pd.DataFrame,
                           rocket_variant: str = FEATURE_VARIANT) -> pd.DataFrame:
    """The ``coil_features`` rows of the ``raw_profiles`` rows in ``raw``, in order.

    A row whose profile fails to decode or to extract gets null features and the error in
    ``extraction_error``; the other rows are not affected.
    """
    from flatness_clustering.features.statistical_features import (
        extract_statistical_features, feature_names,
    )
    names = feature_names()
    values = np.full((len(raw), len(names)), np.nan)
    errors: List[Optional[str]] = [None] * len(raw)
    columns = zip(raw["profile_blob"], raw["profile_width"], raw["profile_length"])
    for i, (blob, width, length) in enumerate(columns):
        try:
            values[i] = extract_statistical_features(decode_profile(blob, width, length),
                                                     rocket_variant=rocket_variant)
        except Exception as exc:  # one bad coil becomes a marked row, never a job failure
            errors[i] = _error_text(exc)
    out = _meta_frame(raw)
    out["extraction_error"] = pd.Series(errors, index=raw.index, dtype=object)
    return pd.concat([out, pd.DataFrame(values, columns=names, index=raw.index)], axis=1)


def _repository_root() -> str:
    return str(Path(__file__).resolve().parents[1])


def feature_extractor(rocket_variant: str = FEATURE_VARIANT, root: Optional[str] = None
                      ) -> Callable[[Iterator[pd.DataFrame]], Iterator[pd.DataFrame]]:
    """The function script 1 hands to ``mapInPandas``.

    Spark ships it to the workers by value. It carries the repository's path (``root``,
    default: the checkout this module comes from) and imports the package from there, so a
    worker that does not have the package on its path still runs it.
    """
    root = root or _repository_root()

    def extract(batches: Iterator[pd.DataFrame]) -> Iterator[pd.DataFrame]:
        import sys
        if root not in sys.path:
            sys.path.insert(0, root)
        from flatness_clustering.serving import extract_features_frame
        for raw in batches:
            yield extract_features_frame(raw, rocket_variant)
    return extract


# ---------------------------------------------------------------------------
# Scripts 2 and 3: assignments
# ---------------------------------------------------------------------------

def assignment_frame(meta: pd.DataFrame, assigned: Dict[str, np.ndarray],
                     errors: Sequence[Optional[str]], model_name: str, model_version: int,
                     source: str, assigned_at: pd.Timestamp) -> pd.DataFrame:
    """``cluster_assignments`` rows for the coils of ``meta``.

    ``assigned`` holds :meth:`CoilClusterer.assign_batch` arrays for the rows whose
    ``errors`` entry is None, in order; the other rows get no cluster and their error.
    """
    if source not in SOURCES:
        raise ValueError(f"source must be one of {SOURCES}, got {source!r}")
    if assigned_at.tzinfo is None:
        raise ValueError("assigned_at must be timezone-aware (UTC)")
    ok = np.array([e is None for e in errors], dtype=bool)
    if len(assigned["cluster_id"]) != int(ok.sum()):
        raise ValueError(f"{len(assigned['cluster_id'])} assignments for {int(ok.sum())} "
                         f"assignable coils")
    n = len(meta)
    cluster = pd.array([pd.NA] * n, dtype="Int32")
    confidence = np.full(n, np.nan)
    outlier = pd.array([pd.NA] * n, dtype="boolean")
    cluster[ok] = assigned["cluster_id"].astype(np.int32)
    confidence[ok] = assigned["confidence"]
    outlier[ok] = assigned["is_outlier"]

    out = _meta_frame(meta)
    out["cluster_id"] = pd.Series(cluster, index=meta.index)
    out["confidence"] = confidence
    out["is_outlier"] = pd.Series(outlier, index=meta.index)
    out["error"] = pd.Series(list(errors), index=meta.index, dtype=object)
    out["model_name"] = pd.Series([model_name] * n, index=meta.index, dtype=object)
    out["model_version"] = pd.Series([int(model_version)] * n, index=meta.index, dtype="Int32")
    out["source"] = pd.Series([source] * n, index=meta.index, dtype=object)
    out["assigned_at"] = pd.Series([assigned_at.tz_convert("UTC")] * n, index=meta.index)
    return out[[name for name, _ in ASSIGNMENT_COLUMNS]]


def assign_features(rows: pd.DataFrame, features: np.ndarray, clusterer, model_name: str,
                    model_version: int, assigned_at: pd.Timestamp,
                    source: str = "training") -> pd.DataFrame:
    """``cluster_assignments`` rows for coils whose features are known (script 2)."""
    features = np.asarray(features, dtype=np.float64)
    if not np.isfinite(features).all():
        raise ValueError("features hold NaN or infinite values: leave such coils out")
    assigned = clusterer.assign_batch(features)
    return assignment_frame(rows, assigned, [None] * len(rows), model_name, model_version,
                            source, assigned_at)


def assign_profiles(raw: pd.DataFrame, clusterer, model_name: str, model_version: int,
                    assigned_at: pd.Timestamp, source: str = "online") -> pd.DataFrame:
    """``cluster_assignments`` rows for ``raw_profiles``-shaped rows (script 3).

    Each profile is decoded and its features extracted with the variant the model was
    trained on; the coils that pass are assigned in one :meth:`assign_batch` call. A coil
    whose profile fails to decode or extract, or whose features do not have the model's
    dimension, gets no cluster and the error.
    """
    from flatness_clustering.features.statistical_features import extract_statistical_features
    variant = getattr(clusterer, "rocket_variant", None) or FEATURE_VARIANT
    expected = getattr(clusterer, "expected_n_features", None)
    vectors, errors = [], []
    columns = zip(raw["profile_blob"], raw["profile_width"], raw["profile_length"])
    for blob, width, length in columns:
        try:
            vector = extract_statistical_features(decode_profile(blob, width, length),
                                                  rocket_variant=variant)
            if expected is not None and vector.shape[0] != expected:
                raise ValueError(f"{vector.shape[0]} features with rocket_variant "
                                 f"'{variant}'; the model expects {expected}")
            vectors.append(vector)
            errors.append(None)
        except Exception as exc:  # one bad coil becomes a marked row, never a job failure
            errors.append(_error_text(exc))
    n_features = expected if expected is not None else 0
    features = np.stack(vectors) if vectors else np.empty((0, n_features))
    assigned = (clusterer.assign_batch(features) if vectors else
                {"cluster_id": np.empty(0, np.int64), "confidence": np.empty(0),
                 "is_outlier": np.empty(0, bool)})
    return assignment_frame(raw, assigned, errors, model_name, model_version, source,
                            assigned_at)


def profile_assigner(clusterer, model_name: str, model_version: int,
                     assigned_at: pd.Timestamp, root: Optional[str] = None
                     ) -> Callable[[Iterator[pd.DataFrame]], Iterator[pd.DataFrame]]:
    """The function script 3 hands to ``mapInPandas``.

    The model travels inside the function, pickled on the driver; each task unpickles it
    once and assigns all its rows with it, batch by batch. As for :func:`feature_extractor`,
    the function carries the repository's path and imports the package from there before it
    unpickles the model, whose classes the package defines.
    """
    root = root or _repository_root()
    model = pickle.dumps(clusterer)

    def assign(batches: Iterator[pd.DataFrame]) -> Iterator[pd.DataFrame]:
        import pickle
        import sys
        if root not in sys.path:
            sys.path.insert(0, root)
        from flatness_clustering.serving import assign_profiles
        clusterer = pickle.loads(model)
        for raw in batches:
            yield assign_profiles(raw, clusterer, model_name, model_version, assigned_at)
    return assign


# ---------------------------------------------------------------------------
# The registered model
# ---------------------------------------------------------------------------

def log_clusterer(clusterer, feature_example: pd.DataFrame,
                  registered_model_name: str) -> Tuple[str, int]:
    """Log ``clusterer`` in the active MLflow run, register it, and return (URI, version).

    The model is serialised with cloudpickle, MLflow's default on Databricks. Elsewhere,
    recent MLflow versions default to skops, which loads only the types it is told to
    trust; naming the format keeps the model the same wherever the job runs. The signature
    (the named features in, a cluster id out) is required by Unity Catalog.
    ``feature_example`` holds a few rows of features, with their column names.
    """
    import inspect

    import mlflow
    from mlflow.models import infer_signature

    signature = infer_signature(
        feature_example, clusterer.predict(feature_example.to_numpy(np.float64)))
    parameters = inspect.signature(mlflow.sklearn.log_model).parameters
    # MLflow 3 calls the artifact name `name`; `artifact_path` is its deprecated alias.
    where = {"name": "model"} if "name" in parameters else {"artifact_path": "model"}
    info = mlflow.sklearn.log_model(clusterer, serialization_format="cloudpickle",
                                    signature=signature,
                                    registered_model_name=registered_model_name, **where)
    version = getattr(info, "registered_model_version", None)
    if version is None:   # MLflow versions whose ModelInfo does not carry it
        run_id = mlflow.active_run().info.run_id
        found = mlflow.tracking.MlflowClient().search_model_versions(
            f"name = '{registered_model_name}' and run_id = '{run_id}'")
        version = max(int(v.version) for v in found)
    return info.model_uri, int(version)
