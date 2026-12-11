"""BADGE as Ash et al. (2020) define it.

The gradient embedding is checked against autograd and against their Proposition 1, the
batch against the k-means++ seeding of their Appendix A. The frequencies are compared with
their probabilities on fixed seeds, with tolerances of about six standard errors.
"""
from __future__ import annotations

from collections import Counter

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from steeldefect_active_learning.active_learning.candidate_selector import (
    _badge_select,
    select_candidates,
)
from steeldefect_active_learning.active_learning.uncertainty import compute_badge_embeddings


def loader(tensors, batch_size=4):
    return DataLoader([(t, f"img{i}") for i, t in enumerate(tensors)], batch_size=batch_size)


def small_classifier():
    """K = 4 classes on d = 5 penultimate features."""
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(6, 5), nn.ReLU(), nn.Linear(5, 4))


# ---------------------------------------------------------------------------
# The gradient embedding
# ---------------------------------------------------------------------------

def test_the_embedding_is_the_gradient_of_the_loss_at_the_predicted_label():
    model = small_classifier()
    torch.manual_seed(1)
    xs = [torch.randn(6) for _ in range(7)]
    embeddings = compute_badge_embeddings(model, loader(xs))
    for i, x in enumerate(xs):
        logits = model(x[None])
        loss = F.cross_entropy(logits, logits.argmax(dim=1))
        (gradient,) = torch.autograd.grad(loss, model[2].weight)        # (K, d)
        assert embeddings[f"img{i}"].shape == (4 * 5,)
        assert np.allclose(embeddings[f"img{i}"], gradient.flatten().numpy(), atol=1e-6)


def test_images_with_the_same_probabilities_and_other_features_get_other_embeddings():
    # The output layer ignores the third feature, so both images get the same logits. The
    # former embedding, (p - e_ŷ)ᵀ W, sees an image only through its probabilities: it was
    # the same for both.
    head = nn.Linear(3, 2, bias=False)
    with torch.no_grad():
        head.weight.copy_(torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]))
    model = nn.Sequential(head)
    xs = [torch.tensor([1.0, 2.0, 0.0]), torch.tensor([1.0, 2.0, 5.0])]
    with torch.no_grad():
        assert torch.equal(model(xs[0][None]), model(xs[1][None]))
    embeddings = compute_badge_embeddings(model, loader(xs))
    third_feature = [2, 5]                       # its entry in each of the K = 2 blocks
    assert np.allclose(embeddings["img0"][third_feature], 0.0)
    assert np.all(np.abs(embeddings["img1"][third_feature]) > 1.0)


def test_the_norm_is_the_one_of_their_proposition_1():
    # ||g_x||² = (Σ_i p_i² + 1 - 2 p_ŷ) ||z(x)||², Proposition 1 at the predicted label.
    model = small_classifier()
    torch.manual_seed(2)
    xs = [torch.randn(6) for _ in range(5)]
    embeddings = compute_badge_embeddings(model, loader(xs))
    with torch.no_grad():
        for i, x in enumerate(xs):
            z = model[1](model[0](x))
            p = F.softmax(model[2](z), dim=0)
            expected = (p.pow(2).sum() + 1 - 2 * p.max()) * z.pow(2).sum()
            assert float(np.sum(embeddings[f"img{i}"] ** 2)) == pytest.approx(expected.item(),
                                                                             rel=1e-5)


def test_a_model_whose_output_is_not_a_linear_layer_is_refused():
    convolutional = nn.Sequential(nn.Conv2d(1, 2, 3), nn.AdaptiveAvgPool2d(1), nn.Flatten())
    with pytest.raises(ValueError, match="no nn.Linear"):
        compute_badge_embeddings(convolutional, loader([torch.randn(1, 5, 5)]))
    probabilities = nn.Sequential(nn.Linear(4, 3), nn.Softmax(dim=1))
    with pytest.raises(ValueError, match="last nn.Linear"):
        compute_badge_embeddings(probabilities, loader([torch.randn(4)]))


# ---------------------------------------------------------------------------
# The k-means++ seeding
# ---------------------------------------------------------------------------

def test_the_first_centre_is_drawn_uniformly():
    # One embedding 100 times longer than the three others. Drawn in proportion to the
    # squared norms, as before, it came first in more than 99.9 % of the draws.
    embeddings = {f"img{i}": np.eye(4, dtype=np.float32)[i] * (100.0 if i == 3 else 1.0)
                  for i in range(4)}
    first = Counter(_badge_select(embeddings, 1, random_state=seed)[0] for seed in range(2000))
    for path in embeddings:
        assert abs(first[path] / 2000 - 0.25) < 0.06


def test_the_next_centres_follow_the_squared_distances():
    # Points at 0, 1 and 3 on a line. With the first centre at 0, the squared distances of
    # the two others are 1 and 9: the point at 3 comes second 9 times out of 10.
    embeddings = {"at0": np.array([0.0]), "at1": np.array([1.0]), "at3": np.array([3.0])}
    second = Counter()
    for seed in range(6000):
        picked = _badge_select(embeddings, 2, random_state=seed)
        if picked[0] == "at0":
            second[picked[1]] += 1
    n = sum(second.values())
    assert n > 1500
    assert abs(second["at3"] / n - 0.9) < 0.04


def test_identical_embeddings_still_fill_the_budget():
    embeddings = {f"img{i}": np.ones(3, dtype=np.float32) for i in range(6)}
    picked = _badge_select(embeddings, 4, random_state=0)
    assert len(picked) == 4 and len(set(picked)) == 4        # the loop used to stop at 2


def test_select_candidates_runs_badge_on_the_gradient_embeddings():
    model = small_classifier()
    torch.manual_seed(3)
    xs = [torch.randn(6) for _ in range(12)]
    embeddings = compute_badge_embeddings(model, loader(xs))
    picked = select_candidates({}, {}, labeling_budget=5, method="badge",
                               embeddings_dict=embeddings, random_state=1)
    assert len(picked) == 5 and len(set(picked)) == 5 and set(picked) <= set(embeddings)
