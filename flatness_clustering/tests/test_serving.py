"""The contract of the flatness Databricks jobs, without Spark: profiles, features,
assignments and the registered model."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from flatness_clustering import serving
from flatness_clustering.clustering.coil_clusterer import CoilClusterer
from flatness_clustering.data.generate_flatness_data import GENERATORS
from flatness_clustering.features.statistical_features import (
    extract_statistical_features, feature_names,
)

#: The pandas dtype each Spark type takes in the frames the jobs produce, and the Arrow type
#: PySpark converts it to.
PANDAS_KIND = {"STRING": "object", "DOUBLE": "float64", "INT": "Int32", "BOOLEAN": "boolean"}
ARROW = {"STRING": pa.string(), "DOUBLE": pa.float64(), "INT": pa.int32(),
         "BOOLEAN": pa.bool_(), "TIMESTAMP": pa.timestamp("us", tz="UTC")}
WHEN = pd.Timestamp("2026-12-06 10:00:00.123456", tz="UTC")


def _raw(n_per_class=3, seed=0, classes=("center_wave", "edge_wave", "flat")):
    rng = np.random.default_rng(seed)
    rows, profiles = [], []
    for name in classes:
        for _ in range(n_per_class):
            profile = GENERATORS[name](rng, width=150, length=2000)
            profiles.append(profile)
            rows.append({"coil_id": f"C{len(rows):03d}", "grade": "DC04", "customer": "OEM_A",
                         "timestamp": pd.Timestamp("2026-06-01") + pd.Timedelta(hours=len(rows)),
                         "profile_blob": serving.encode_profile(profile),
                         "profile_width": 150, "profile_length": 2000, "pattern": name})
    return pd.DataFrame(rows), profiles


@pytest.fixture(scope="module")
def data():
    raw, profiles = _raw()
    features = np.stack([extract_statistical_features(p) for p in profiles]).astype(np.float64)
    clusterer = CoilClusterer(n_clusters=3, random_state=0).fit(features)
    clusterer.rocket_variant = serving.FEATURE_VARIANT
    return raw, profiles, features, clusterer


def _check_types(frame: pd.DataFrame, columns) -> None:
    """The frame has the columns in order, in the pandas dtypes of their Spark types, and
    every column converts to its Arrow type as PySpark converts it."""
    assert list(frame.columns) == [name for name, _ in columns]
    for name, kind in columns:
        series = frame[name]
        if kind == "TIMESTAMP":
            assert pd.api.types.is_datetime64_any_dtype(series), name
            if series.dt.tz is None:          # PySpark reads a naive time in the session zone
                series = series.dt.tz_localize("UTC")
        else:
            assert str(series.dtype) == PANDAS_KIND[kind], (name, series.dtype)
        converted = pa.Array.from_pandas(series, type=ARROW[kind])
        assert converted.null_count == int(series.isna().sum()), name


# --- profiles ---------------------------------------------------------------------

def test_a_profile_round_trips_through_its_blob(data):
    _, profiles, _, _ = data
    blob = serving.encode_profile(profiles[0])
    assert len(blob) == 150 * 2000 * 4
    np.testing.assert_array_equal(serving.decode_profile(blob, 150, 2000), profiles[0])


@pytest.mark.parametrize("blob, width, length, message", [
    (b"\x00" * 12, 2, 2, "holds 12 bytes"),
    (None, 2, 2, "holds None bytes"),
    (b"\x00" * 16, 0, 4, "must be positive"),
])
def test_a_bad_blob_is_refused(blob, width, length, message):
    with pytest.raises(ValueError, match=message):
        serving.decode_profile(blob, width, length)


# --- features (script 1) --------------------------------------------------------------

def test_features_keep_a_failed_coil_as_a_marked_row(data):
    raw, profiles, features, _ = data
    raw = raw.copy()
    raw.loc[1, "profile_blob"] = raw.loc[1, "profile_blob"][:-4]      # one value short
    out = serving.extract_features_frame(raw.drop(columns="pattern"))
    _check_types(out, serving.feature_columns())
    names = feature_names()
    assert out["extraction_error"].isna().tolist() == [True, False] + [True] * (len(raw) - 2)
    assert out.loc[1, "extraction_error"].startswith("ValueError: profile_blob holds")
    assert out.loc[1, names].isna().all()                  # nulls, never zeros
    good = out["extraction_error"].isna().to_numpy()
    np.testing.assert_array_equal(out.loc[good, names].to_numpy(), features[good])


def test_the_extractor_handles_each_batch(data):
    raw, _, _, _ = data
    batches = [raw.iloc[:4].drop(columns="pattern"), raw.iloc[4:].drop(columns="pattern")]
    out = list(serving.feature_extractor()(iter(batches)))
    assert [len(frame) for frame in out] == [4, len(raw) - 4]


# --- assignments (scripts 2 and 3) ---------------------------------------------------------

def test_training_and_online_rows_share_one_schema(data):
    raw, _, features, clusterer = data
    training = serving.assign_features(raw, features, clusterer, "m", 3, WHEN)
    online = serving.assign_profiles(raw, clusterer, "m", 3, WHEN)
    for frame in (training, online):
        _check_types(frame, serving.ASSIGNMENT_COLUMNS)
    assert training["source"].unique().tolist() == ["training"]
    assert online["source"].unique().tolist() == ["online"]
    expected = clusterer.assign_batch(features)
    for frame in (training, online):
        np.testing.assert_array_equal(frame["cluster_id"].to_numpy(int), expected["cluster_id"])
        np.testing.assert_array_equal(frame["confidence"], expected["confidence"])
        np.testing.assert_array_equal(frame["is_outlier"].to_numpy(bool), expected["is_outlier"])
        assert frame["error"].isna().all()
        assert frame["model_version"].tolist() == [3] * len(raw)
        assert (frame["assigned_at"] == WHEN).all()


def test_a_coil_that_cannot_be_assigned_keeps_its_row(data):
    raw, _, features, clusterer = data
    raw = raw.copy()
    raw.loc[0, "profile_width"] = 149                     # the blob no longer matches
    out = serving.assign_profiles(raw, clusterer, "m", 1, WHEN)
    _check_types(out, serving.ASSIGNMENT_COLUMNS)
    assert out.loc[0, "error"].startswith("ValueError: profile_blob holds")
    assert pd.isna(out.loc[0, "cluster_id"]) and pd.isna(out.loc[0, "is_outlier"])
    assert np.isnan(out.loc[0, "confidence"])
    expected = clusterer.assign_batch(features[1:])
    np.testing.assert_array_equal(out.loc[1:, "cluster_id"].to_numpy(int), expected["cluster_id"])


def test_features_of_another_dimension_are_an_error(data):
    raw, _, _, _ = data
    narrow = CoilClusterer(n_clusters=2, random_state=0).fit(np.random.default_rng(0).normal(
        size=(20, 5)))
    out = serving.assign_profiles(raw.iloc[:2], narrow, "m", 1, WHEN)
    assert out["error"].str.contains("the model expects 5").all()
    assert out["cluster_id"].isna().all()


def test_the_assigner_handles_each_batch(data):
    raw, _, _, clusterer = data
    assign = serving.profile_assigner(clusterer, "m", 2, WHEN)
    out = list(assign(iter([raw.iloc[:2], raw.iloc[2:]])))
    assert [len(frame) for frame in out] == [2, len(raw) - 2]


PORTABLE_RUN = """
import pickle, sys
extract, assign, raw = pickle.load(open(sys.argv[1], "rb"))
try:
    import flatness_clustering
    sys.exit("the package was importable before the functions ran")
except ModuleNotFoundError:
    pass
features = next(extract(iter([raw])))
rows = next(assign(iter([raw])))
print(features.shape[1], rows["cluster_id"].tolist(), rows["error"].tolist())
"""


def test_the_spark_functions_run_where_the_package_is_not_on_the_path(data, tmp_path):
    # Spark ships the mapInPandas functions to its workers with cloudpickle, and a worker
    # imports nothing beforehand: the functions must bring the package themselves.
    import subprocess
    import sys

    cloudpickle = pytest.importorskip("cloudpickle")
    raw, _, features, clusterer = data
    batch = raw.iloc[:2].drop(columns="pattern")
    payload = tmp_path / "payload.pkl"
    payload.write_bytes(cloudpickle.dumps(
        (serving.feature_extractor(), serving.profile_assigner(clusterer, "m", 1, WHEN), batch)))
    script = tmp_path / "run.py"
    script.write_text(PORTABLE_RUN, encoding="utf-8")
    # -E: PYTHONPATH is ignored; -P: neither the script's folder nor the working directory
    # goes on the path. The installed packages (pandas, numpy, scikit-learn) stay.
    done = subprocess.run([sys.executable, "-E", "-P", str(script), str(payload)],
                          cwd=tmp_path, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr
    expected = clusterer.assign_batch(features[:2])["cluster_id"].tolist()
    assert done.stdout.split("\n")[0] == f"{4 + 1 + 1105} {expected} [None, None]"


@pytest.mark.parametrize("change, message", [
    ({"source": "batch"}, "source must be one of"),
    ({"assigned_at": pd.Timestamp("2026-12-06 10:00")}, "timezone-aware"),
    ({"errors": [None, "ValueError: x"]}, "3 assignments for 1 assignable coils"),
])
def test_assignment_rows_are_checked(data, change, message):
    raw, _, features, clusterer = data
    args = {"meta": raw.iloc[:2], "assigned": clusterer.assign_batch(features[:3]),
            "errors": [None, None], "model_name": "m", "model_version": 1,
            "source": "online", "assigned_at": WHEN}
    args.update(change)
    with pytest.raises(ValueError, match=message):
        serving.assignment_frame(**args)


def test_features_with_nan_are_refused_for_training(data):
    raw, _, features, clusterer = data
    bad = features.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN or infinite"):
        serving.assign_features(raw, bad, clusterer, "m", 1, WHEN)


# --- job parameters and session -----------------------------------------------------------

def test_job_parameters_are_parsed():
    assert serving.as_int("14", "k", minimum=2) == 14
    assert serving.as_int(np.int64(3), "k") == 3
    assert serving.as_fraction("0.05", "f") == 0.05
    for bad in ("1.5", True, None, "x"):
        with pytest.raises(ValueError):
            serving.as_int(bad, "k")
    with pytest.raises(ValueError, match="at least 2"):
        serving.as_int("1", "k", minimum=2)
    for bad in ("-0.1", "1.01", "nan", None):
        with pytest.raises(ValueError):
            serving.as_fraction(bad, "f")


class _Conf:
    def __init__(self, refuse=False):
        self.values, self.refuse = {}, refuse

    def set(self, key, value):
        if self.refuse:
            raise RuntimeError("configuration is read-only")
        self.values[key] = value


class _Session:
    def __init__(self, refuse=False):
        self.conf = _Conf(refuse)


def test_arrow_batches_are_capped_when_the_session_allows_it(capsys):
    session = _Session()
    serving.limit_arrow_batches(session)
    assert session.conf.values == {"spark.sql.execution.arrow.maxRecordsPerBatch": "64"}
    serving.limit_arrow_batches(_Session(refuse=True))       # warns, does not fail
    assert "keep their size" in capsys.readouterr().out


def test_ddl_quotes_every_column():
    assert serving.ddl([("a b", "INT"), ("c", "STRING")]) == "`a b` INT, `c` STRING"
    assert len(serving.feature_columns()) == 4 + 1 + 1105


# --- the registered model ------------------------------------------------------------------

def test_the_clusterer_is_logged_with_a_signature_and_cloudpickle(data, tmp_path):
    mlflow = pytest.importorskip("mlflow")
    import yaml

    _, _, features, clusterer = data
    original = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    try:
        experiment = mlflow.create_experiment("t", artifact_location=(tmp_path / "a").as_uri())
        example = pd.DataFrame(features[:2], columns=feature_names())
        with mlflow.start_run(experiment_id=experiment):
            uri, version = serving.log_clusterer(clusterer, example, "flatness_test")
        assert version == 1
        local = mlflow.artifacts.download_artifacts(f"models:/flatness_test/{version}",
                                                    dst_path=str(tmp_path / "dl"))
        spec = yaml.safe_load(open(f"{local}/MLmodel", encoding="utf-8"))
        assert spec["flavors"]["sklearn"]["serialization_format"] == "cloudpickle"
        assert len(mlflow.models.get_model_info(uri).signature.inputs.inputs) == 1105
        loaded = mlflow.sklearn.load_model(f"models:/flatness_test/{version}")
        assert isinstance(loaded, CoilClusterer)
        np.testing.assert_array_equal(loaded.assign_batch(features)["cluster_id"],
                                      clusterer.assign_batch(features)["cluster_id"])
    finally:
        mlflow.set_tracking_uri(original)
