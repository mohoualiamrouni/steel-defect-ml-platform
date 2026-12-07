"""The regrouping jobs' contract without Spark: features, the registered model, the rows."""
import numpy as np
import pandas as pd
import pytest

from defect_clustering import serving
from defect_clustering.clustering.clusterer import DefectClusterer
from defect_clustering.features.feature_fusion import fuse_features
from steeldefect_platform.obt_schema import CNN_DIM, MORPHO_NAMES

GROUPS = [f"G{g:02d}" for g in range(6)]


def obt_rows(n_per_group: int, seed: int) -> pd.DataFrame:
    """OBT-shaped rows: CNN vectors and descriptors around a centre per expert group."""
    rng = np.random.default_rng(seed)
    cnn_centres = rng.normal(0, 1.0, (len(GROUPS), CNN_DIM))
    morpho_centres = rng.normal(0, 1.0, (len(GROUPS), len(MORPHO_NAMES)))
    rows = []
    for g, group in enumerate(GROUPS):
        for i in range(n_per_group):
            row = {"segmentation_id": f"S{seed}-{g}-{i:03d}", "expert_group": group,
                   "defect_type": f"{group}_a" if i % 2 else f"{group}_b",
                   "cnn_vector": (cnn_centres[g] + rng.normal(0, 0.35, CNN_DIM)).astype(np.float32)}
            row.update(zip(MORPHO_NAMES, morpho_centres[g] + rng.normal(0, 0.4, len(MORPHO_NAMES))))
            rows.append(row)
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def fitted():
    rows = obt_rows(20, seed=0)
    cnn, morpho, errors = serving.feature_blocks(rows)
    assert errors == [None] * len(rows)
    fused, info = fuse_features(cnn.astype(np.float32), serving.segmentation_block(morpho),
                                method=serving.FUSION_METHOD, pca_components=10, random_state=0)
    clusterer = DefectClusterer(method="minibatch_kmeans", n_clusters=6, random_state=0,
                                distance_metric="cosine").fit(fused)
    group_map = {g: ("F_low" if g < "G03" else "F_high") for g in GROUPS}
    return rows, cnn, morpho, clusterer, serving.RegroupModel(info, clusterer, group_map)


def test_bad_rows_are_marked_and_the_others_kept():
    rows = obt_rows(2, seed=1)
    rows.at[0, "cnn_vector"] = None
    rows.at[1, "cnn_vector"] = np.zeros(CNN_DIM - 1, np.float32)
    rows.at[2, "cnn_vector"] = np.full(CNN_DIM, np.nan, np.float32)
    rows.at[3, MORPHO_NAMES[5]] = None
    cnn, morpho, errors = serving.feature_blocks(rows)
    assert errors[0] == "ValueError: cnn_vector is null"
    assert errors[1] == f"ValueError: cnn_vector has {CNN_DIM - 1} values, not {CNN_DIM}"
    assert errors[2] == "ValueError: cnn_vector holds NaN or infinite values"
    assert errors[3] == f"ValueError: morphology descriptors missing or not finite: {MORPHO_NAMES[5]}"
    assert errors[4:] == [None] * (len(rows) - 4)
    np.testing.assert_array_equal(cnn[4], np.asarray(rows.at[4, "cnn_vector"], np.float64))
    np.testing.assert_array_equal(morpho[4], rows.loc[4, MORPHO_NAMES].to_numpy(np.float64))
    assert np.isnan(cnn[0]).all() and np.isnan(morpho[3]).all()


def test_the_served_model_gives_the_training_rows_their_fitted_clusters(fitted):
    _, cnn, morpho, clusterer, model = fitted
    np.testing.assert_array_equal(model.assign_batch(cnn, morpho)["cluster_id"],
                                  clusterer.cluster_labels_)


def test_the_signature_form_predicts_the_same_clusters(fitted):
    _, cnn, morpho, _, model = fitted
    example = serving.example_frame(cnn, morpho)
    assert list(example.columns) == serving.CNN_COLUMNS + MORPHO_NAMES
    np.testing.assert_array_equal(model.predict(example),
                                  model.assign_batch(cnn, morpho)["cluster_id"])
    np.testing.assert_array_equal(model.predict(example.to_numpy()), model.predict(example))


def test_the_rows_follow_the_declared_columns(fitted):
    rows, _, _, _, model = fitted
    batch = rows.head(5).copy()
    batch.at[batch.index[1], "cnn_vector"] = None
    batch.at[batch.index[2], "expert_group"] = "G99"            # unknown to the proposal
    when = pd.Timestamp("2026-12-07 10:00:00.123456", tz="UTC")
    out = serving.assign_rows(batch, model, "m", 3, when, "online")
    assert list(out.columns) == [name for name, _ in serving.REGROUP_COLUMNS]
    assert pd.isna(out["cluster_id"].iloc[1]) and out["error"].iloc[1].startswith("ValueError")
    assert out["error"].drop(index=out.index[1]).isna().all()
    assert out["proposed_group_id"].tolist()[:2] == [model.family_ids["F_low"]] * 2
    assert pd.isna(out["proposed_group_id"].iloc[2])
    assert out[list(serving.H2_COLUMNS)].isna().all().all()     # online rows carry none
    assert set(out["source"]) == {"online"} and set(out["model_version"]) == {3}
    assert set(out["model_uri"]) == {"models:/m/3"} and (out["created_ts"] == when).all()

    training = serving.assignment_frame(
        rows.head(2), model.assign_batch(*serving.feature_blocks(rows.head(2))[:2]),
        [None, None], model, "m", 3, "training", when, "2026-05",
        {"nmi_cnn_only": 0.5, "nmi_fusion": 0.6, "ari": 0.4})
    assert training[list(serving.H2_COLUMNS)].iloc[0].tolist() == [0.5, 0.6, 0.4]
    assert set(training["run_id"]) == {"2026-05"}
    with pytest.raises(ValueError, match="timezone-aware"):
        serving.assign_rows(batch, model, "m", 3, pd.Timestamp("2026-12-07"), "online")


def test_the_assigner_carries_its_model(fitted):
    rows, _, _, _, model = fitted
    when = pd.Timestamp("2026-12-07 10:00", tz="UTC")
    assign = serving.regroup_assigner(model, "m", 1, when, "online")
    batches = [rows.iloc[:7], rows.iloc[7:20]]
    out = pd.concat(list(assign(iter(batches))), ignore_index=True)
    expected = serving.assign_rows(rows.iloc[:20], model, "m", 1, when, "online")
    np.testing.assert_array_equal(out["cluster_id"].to_numpy(int),
                                  expected["cluster_id"].to_numpy(int))


def test_job_parameters_are_checked():
    assert serving.as_int("28", "target_k", minimum=2) == 28
    with pytest.raises(ValueError):
        serving.as_int("1", "target_k", minimum=2)
    with pytest.raises(ValueError):
        serving.as_int(True, "target_k")
    assert serving.as_fraction("0.05", "max_failure_fraction") == 0.05
    with pytest.raises(ValueError):
        serving.as_fraction(1.5, "max_failure_fraction")


def test_the_registered_model_round_trips(fitted, tmp_path):
    mlflow = pytest.importorskip("mlflow")
    _, cnn, morpho, _, model = fitted
    original = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    try:
        experiment = mlflow.create_experiment("regroup",
                                              artifact_location=(tmp_path / "a").as_uri())
        with mlflow.start_run(experiment_id=experiment):
            uri, version = serving.log_regroup_model(
                model, serving.example_frame(cnn[:2], morpho[:2]), "regroup_test")
        loaded = mlflow.sklearn.load_model(f"models:/regroup_test/{version}")
    finally:
        mlflow.set_tracking_uri(original)
    assert version == 1
    np.testing.assert_array_equal(loaded.assign_batch(cnn, morpho)["cluster_id"],
                                  model.assign_batch(cnn, morpho)["cluster_id"])
