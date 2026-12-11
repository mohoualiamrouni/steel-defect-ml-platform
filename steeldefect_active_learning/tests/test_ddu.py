"""DDU's feature density (Mukhoti et al. 2023): the class mixture fitted on labeled
embeddings, checked against scipy's Gaussians."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.special import logsumexp
from scipy.stats import multivariate_normal

from steeldefect_active_learning.active_learning.uncertainty import (
    compute_ddu_uncertainty,
    fit_ddu_model,
)


def labeled_blobs(seed=0, counts=(40, 25, 10), dim=3):
    """One correlated Gaussian blob per class, with ``counts`` images each."""
    rng = np.random.default_rng(seed)
    embeddings, labels = {}, {}
    for c, n in enumerate(counts):
        mixing = rng.normal(size=(dim, dim)) * 0.5
        points = rng.normal(size=(n, dim)) @ mixing + rng.normal(size=dim) * 4
        for i, z in enumerate(points):
            embeddings[f"c{c}_{i}"], labels[f"c{c}_{i}"] = z, c
    return embeddings, labels


def test_the_score_is_the_negative_log_density_of_the_class_mixture():
    embeddings, labels = labeled_blobs()
    model = fit_ddu_model(embeddings, labels, jitter=1e-6)
    rng = np.random.default_rng(1)
    queries = {f"q{i}": rng.normal(size=3) * 5 for i in range(20)}
    scores = compute_ddu_uncertainty(queries, model)

    Z = np.stack(list(embeddings.values()))
    y = np.array(list(labels.values()))
    for name, z in queries.items():
        log_joint = []
        for c in np.unique(y):
            Z_c = Z[y == c]
            covariance = np.cov(Z_c, rowvar=False) + 1e-6 * np.eye(3)
            log_joint.append(np.log(len(Z_c) / len(Z))
                             + multivariate_normal(Z_c.mean(axis=0), covariance).logpdf(z))
        assert scores[name] == pytest.approx(-logsumexp(log_joint), rel=1e-9, abs=1e-9)


def test_the_class_frequencies_are_the_mixture_weights():
    embeddings, labels = labeled_blobs(counts=(60, 30, 10))
    model = fit_ddu_model(embeddings, labels)
    assert model["classes"] == [0, 1, 2]
    assert np.allclose(np.exp(model["log_priors"]), [0.6, 0.3, 0.1])
    assert model["left_out"] == [] and model["dim"] == 3


def test_a_point_far_from_every_class_is_more_uncertain_than_the_class_means():
    embeddings, labels = labeled_blobs()
    model = fit_ddu_model(embeddings, labels)
    queries = {f"mean{c}": mean for c, mean in zip(model["classes"], model["means"])}
    queries["far"] = np.full(3, 100.0)
    scores = compute_ddu_uncertainty(queries, model)
    assert scores["far"] > max(scores[f"mean{c}"] for c in model["classes"]) + 100


def test_a_class_with_one_image_is_left_out_and_said_so():
    embeddings, labels = labeled_blobs(counts=(20, 15))
    embeddings["alone"], labels["alone"] = np.array([50.0, 50.0, 50.0]), 7
    with pytest.warns(UserWarning, match=r"\[7\]"):
        model = fit_ddu_model(embeddings, labels)
    assert model["classes"] == [0, 1] and model["left_out"] == [7]
    # The frequencies stay those of the whole labeled set: 20/36 and 15/36.
    assert np.allclose(np.exp(model["log_priors"]), [20 / 36, 15 / 36])
    scores = compute_ddu_uncertainty({"alone": embeddings["alone"],
                                      "known": embeddings["c0_0"]}, model)
    assert scores["alone"] > scores["known"]          # no Gaussian was invented around it


def test_inputs_are_checked():
    embeddings, labels = labeled_blobs(counts=(5, 5))
    with pytest.raises(ValueError, match="none of the embeddings has a label"):
        fit_ddu_model(embeddings, {})
    with pytest.raises(ValueError, match="at least one class with 2"):
        fit_ddu_model({"a": np.zeros(3), "b": np.ones(3)}, {"a": 0, "b": 1})
    with pytest.raises(ValueError, match="not positive definite"):
        fit_ddu_model(embeddings, labels, jitter=-1.0)
    model = fit_ddu_model(embeddings, labels)
    with pytest.raises(ValueError, match="dimension"):
        compute_ddu_uncertainty({"q": np.zeros(4)}, model)
    assert compute_ddu_uncertainty({}, model) == {}


def test_fewer_images_than_dimensions_are_fitted_thanks_to_the_jitter():
    # 5 images in 10 dimensions: a sample covariance of rank 4, which only the jitter makes
    # positive definite. Off the span of the 5 images, the jitter alone sets the density.
    rng = np.random.default_rng(2)
    embeddings = {f"p{i}": rng.normal(size=10) for i in range(5)}
    labels = {p: 0 for p in embeddings}
    model = fit_ddu_model(embeddings, labels, jitter=1e-6)
    mean = model["means"][0]
    off_span = np.linalg.svd(np.stack(list(embeddings.values())) - mean)[2][-1]   # unit vector
    near, away = compute_ddu_uncertainty({"near": mean, "away": mean + 0.01 * off_span},
                                         model).values()
    assert away - near == pytest.approx(0.5 * 0.01 ** 2 / 1e-6, rel=1e-3)
