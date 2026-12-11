"""BatchBALD as Kirsch, van Amersfoort & Gal (2019) compute it.

The joint entropies are checked against a listing of every configuration of the labels,
the greedy selection against a brute-force greedy, the sampled estimator against the
exact value, and the MC passes for the consistent dropout masks BatchBALD needs.
"""
from __future__ import annotations

import itertools

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader

import steeldefect_active_learning.active_learning.uncertainty_batch as ub
from steeldefect_active_learning.active_learning.candidate_selector import select_candidates


# ---------------------------------------------------------------------------
# References: every configuration listed
# ---------------------------------------------------------------------------

def mutual_information(P, batch):
    """I(y_batch; ω), ω uniform over the K samples, by listing every configuration."""
    K = P.shape[1]
    joint = 0.0
    for config in itertools.product(range(P.shape[2]), repeat=len(batch)):
        p_k = np.ones(K)
        for i, c in zip(batch, config):
            p_k = p_k * P[i, :, c]
        p = p_k.mean()
        if p > 0:
            joint -= p * np.log(p)
    conditional = sum(-(P[i] * np.log(P[i])).sum(axis=1).mean() for i in batch)
    return joint - conditional


def brute_force_greedy(P, size):
    chosen = []
    for _ in range(size):
        rest = [i for i in range(len(P)) if i not in chosen]
        chosen.append(max(rest, key=lambda i: mutual_information(P, chosen + [i])))
    return chosen


def random_probs(seed, n, k, c):
    return np.random.default_rng(seed).dirichlet(np.full(c, 0.5), size=(n, k))


def copy_pool():
    """Image 1 is a copy of image 0, the one of highest BALD; image 2 is informative in
    another way; image 3 not at all (K = 8 samples, 2 classes)."""
    P = np.zeros((4, 8, 2))
    for k in range(8):
        a = 0.95 if k < 4 else 0.05
        b = 0.9 if k % 2 == 0 else 0.1
        P[0, k] = P[1, k] = [a, 1 - a]
        P[2, k] = [b, 1 - b]
        P[3, k] = [0.5, 0.5]
    return P


# ---------------------------------------------------------------------------
# The selection
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("seed", range(6))
def test_exact_greedy_is_the_brute_force_greedy(seed):
    P = random_probs(seed, 8, 6, 3)
    picked, scores = ub.batchbald_from_probs(P, 4)       # 3^3 = 27 configurations: exact
    assert picked == brute_force_greedy(P, 4)
    for n in range(4):
        assert scores[n] == pytest.approx(mutual_information(P, picked[:n + 1]), abs=1e-10)


def test_the_first_pick_is_the_image_of_highest_bald():
    P = random_probs(11, 12, 5, 4)
    bald = [mutual_information(P, [i]) for i in range(len(P))]
    picked, scores = ub.batchbald_from_probs(P, 1)
    assert picked == [int(np.argmax(bald))]
    assert scores[0] == pytest.approx(max(bald), abs=1e-12)


def test_a_copy_of_the_best_image_comes_after_another_informative_one():
    picked, scores = ub.batchbald_from_probs(copy_pool(), 3)
    assert picked == [0, 2, 1]                            # top-K BALD would take 0 then 1
    assert scores[1] == pytest.approx(mutual_information(copy_pool(), [0, 2]), abs=1e-12)
    assert mutual_information(copy_pool(), [0, 1]) < scores[1]


@pytest.mark.parametrize("seed", range(3))
def test_exact_scores_grow_and_stay_under_log_k_and_the_sum_of_bald(seed):
    P = random_probs(seed, 15, 4, 3)
    picked, scores = ub.batchbald_from_probs(P, 6)       # 3^5 = 243 configurations: exact
    bald = np.array([mutual_information(P, [i]) for i in range(len(P))])
    assert np.all(np.diff(scores) >= -1e-12)
    for n in range(6):
        assert scores[n] <= np.log(P.shape[1]) + 1e-12
        assert scores[n] <= bald[picked[:n + 1]].sum() + 1e-12     # their Appendix B.1


@pytest.mark.parametrize("seed", [0, 1])
def test_sampled_configurations_stay_close_to_the_exact_values(seed):
    # 5 classes and 2,000 configurations: exact while 5^|A| <= 2000, so picks 1-5 are
    # exact and pick 6 is sampled. Measured over 10 pools: errors up to 0.062 nats (sd
    # about 0.035), and the batch's information at least 0.998 of the exact greedy's.
    P = random_probs(seed, 20, 6, 5)
    exact_picked, _ = ub.batchbald_from_probs(P, 6, n_joint_samples=10**6)
    picked, scores = ub.batchbald_from_probs(P, 6, n_joint_samples=2_000, random_state=seed)
    for n in range(5):
        assert scores[n] == pytest.approx(mutual_information(P, picked[:n + 1]), abs=1e-10)
    assert scores[5] == pytest.approx(mutual_information(P, picked), abs=0.2)
    assert mutual_information(P, picked) >= 0.98 * mutual_information(P, exact_picked)


def test_the_sampled_joint_entropy_is_unbiased():
    P = random_probs(7, 5, 6, 4)
    batch, candidate = [0, 1, 2], 3
    exact = mutual_information(P, batch + [candidate]) + sum(
        -(P[i] * np.log(P[i])).sum(axis=1).mean() for i in batch + [candidate])
    estimates = np.array([
        ub._joint_entropies(ub._sample_configurations(P[batch], 1_000, np.random.default_rng(s)),
                            P[[candidate]], exact=False)[0]
        for s in range(40)
    ])
    standard_error = estimates.std(ddof=1) / np.sqrt(len(estimates))
    assert abs(estimates.mean() - exact) < 4 * standard_error
    assert estimates.std(ddof=1) < 0.05


def test_long_batches_do_not_underflow():
    # A long batch makes p(y_A = c_m | ω_k) smaller than any float64 (about 1e-430 at
    # log -1000). Shifting every log weight by -1000 multiplies p(c_m, c) by e^-1000,
    # leaves the importance ratios as they are, and so must add exactly 1000 to the
    # sampled entropy; exponentiating without the scaling would give 0 / 0.
    P = random_probs(3, 6, 5, 4)
    log_w = ub._sample_configurations(P[:3], 500, np.random.default_rng(0))
    shifted = ub._joint_entropies(log_w - 1000.0, P[3:], exact=False)
    assert np.isfinite(shifted).all()
    assert shifted == pytest.approx(ub._joint_entropies(log_w, P[3:], exact=False) + 1000.0,
                                    rel=1e-12)


class EdgeRng:
    """A generator whose random() is 0.5 everywhere, but for one draw at the largest
    float below 1."""

    def random(self, shape):
        u = np.full(shape, 0.5)
        u.flat[0] = 1.0 - 2.0 ** -53
        return u


def test_a_configuration_that_rounding_makes_impossible_is_dropped():
    # Ten classes of probability 0.1 and an eleventh of probability 0: in float64 the
    # cumulative sum of the first ten is 1 - 2^-53, which a uniform draw can equal. That
    # draw lands on the eleventh class, impossible under every sample.
    P_sel = np.zeros((1, 2, 11))
    P_sel[..., :10] = 0.1
    assert np.cumsum(P_sel[0, 0])[-1] == 1.0 - 2.0 ** -53
    log_w = ub._sample_configurations(P_sel, 10, EdgeRng())
    assert log_w.shape == (9, 2)                     # 10 drawn, the impossible one dropped
    assert np.isfinite(log_w).all()


def test_probabilities_are_checked():
    with pytest.raises(ValueError, match="shape"):
        ub.batchbald_from_probs(np.ones((3, 2)), 1)
    with pytest.raises(ValueError, match="2 posterior samples"):
        ub.batchbald_from_probs(np.full((3, 1, 2), 0.5), 1)
    with pytest.raises(ValueError, match="non-negative"):
        ub.batchbald_from_probs(np.array([[[1.5, -0.5], [0.5, 0.5]]]), 1)
    with pytest.raises(ValueError, match="sum to 1"):
        ub.batchbald_from_probs(np.full((2, 2, 2), 0.4), 1)
    assert ub.batchbald_from_probs(random_probs(0, 3, 2, 2), 0) == ([], [])


def test_select_candidates_runs_batchbald_on_mc_probs():
    P = copy_pool()
    mc_probs = {f"img{i}": P[i] for i in range(len(P))}
    assert select_candidates({}, {}, labeling_budget=2, method="batchbald",
                             mc_probs=mc_probs) == ["img0", "img2"]
    with pytest.raises(ValueError, match="mc_probs"):
        select_candidates({p: 1.0 for p in mc_probs}, {}, labeling_budget=2, method="batchbald")


# ---------------------------------------------------------------------------
# The MC passes
# ---------------------------------------------------------------------------

class Dense(nn.Module):
    def __init__(self, dropout: nn.Module):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(4, 32), nn.ReLU(), dropout, nn.Linear(32, 3))

    def forward(self, x):
        return self.body(x)


class Conv(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(1, 8, 3), nn.ReLU(), nn.Dropout2d(0.5),
                                  nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(8, 3))

    def forward(self, x):
        return self.body(x)


def loader(tensors, batch_size=1):
    return DataLoader([(t, f"img{i}") for i, t in enumerate(tensors)], batch_size=batch_size)


def pool_with_a_copy(shape):
    torch.manual_seed(0)
    x0, x1 = torch.randn(shape), torch.randn(shape)
    return [x0, x1, x0.clone()]


@pytest.mark.parametrize("model, shape", [(Dense(nn.Dropout(0.5)), (4,)),
                                          (Conv(), (1, 8, 8))], ids=["Dropout", "Dropout2d"])
def test_consistent_masks_give_a_copy_the_same_predictions_in_another_batch(model, shape):
    torch.manual_seed(1)
    pool = loader(pool_with_a_copy(shape), batch_size=1)          # each image its own batch
    probs, paths = ub.mc_probabilities(model, pool, n_mc_passes=6, consistent=True, seed=3)
    assert paths == ["img0", "img1", "img2"] and probs.shape == (3, 6, 3)
    assert np.array_equal(probs[0], probs[2])
    assert not np.allclose(probs[0, 0], probs[0, 1])              # the passes differ
    independent, _ = ub.mc_probabilities(model, pool, n_mc_passes=6, consistent=False)
    assert not np.allclose(independent[0], independent[2])


def test_masks_are_reproducible_and_scaled_as_torch_does():
    model = nn.Sequential(nn.Dropout(0.25))
    ones = torch.ones(2, 4000)
    with ub._ConsistentDropout(model, seed=5) as dropout:
        dropout.begin_pass(0)
        first = model(ones)
        dropout.begin_pass(1)
        second = model(ones)
        dropout.begin_pass(0)
        again = model(ones)
    assert torch.equal(first[0], first[1]) and torch.equal(first, again)
    assert not torch.equal(first, second)
    values = first.unique().tolist()
    assert len(values) == 2 and values[0] == 0.0 and values[1] == pytest.approx(1 / 0.75)
    assert abs((first[0] > 0).float().mean().item() - 0.75) < 0.03
    with ub._ConsistentDropout(model, seed=6) as dropout:
        dropout.begin_pass(0)
        assert not torch.equal(model(ones), first)


class Reused(nn.Module):
    """One dropout module applied after two layers of different widths."""

    def __init__(self):
        super().__init__()
        self.first, self.second, self.head = nn.Linear(4, 32), nn.Linear(32, 16), nn.Linear(16, 3)
        self.drop = nn.Dropout(0.5)

    def forward(self, x):
        x = self.drop(torch.relu(self.first(x)))
        x = self.drop(torch.relu(self.second(x)))
        return self.head(x)


def test_a_dropout_layer_used_twice_gets_one_mask_per_use():
    torch.manual_seed(1)
    probs, _ = ub.mc_probabilities(Reused(), loader(pool_with_a_copy((4,)), batch_size=1),
                                   n_mc_passes=6, consistent=True, seed=3)
    assert np.array_equal(probs[0], probs[2])                     # the copy, another batch
    assert not np.allclose(probs[0, 0], probs[0, 1])

    # Two uses of one layer in a forward draw two masks, the same two at the next forward.
    drop = nn.Dropout(0.5)
    ones = torch.ones(1, 2000)
    with ub._ConsistentDropout(nn.Sequential(drop), seed=5) as dropout:
        dropout.begin_pass(0)
        first_use, second_use = drop(ones), drop(ones)
        dropout.begin_pass(0)
        first_again, second_again = drop(ones), drop(ones)
    assert not torch.equal(first_use, second_use)
    assert torch.equal(first_use, first_again) and torch.equal(second_use, second_again)


def test_mask_shapes_follow_each_dropout_type():
    assert ub._mask_shape(nn.Dropout(), torch.zeros(5, 7)) == (7,)
    assert ub._mask_shape(nn.Dropout(), torch.zeros(5, 3, 4, 4)) == (3, 4, 4)
    assert ub._mask_shape(nn.Dropout1d(), torch.zeros(5, 3, 9)) == (3, 1)
    assert ub._mask_shape(nn.Dropout2d(), torch.zeros(5, 3, 4, 4)) == (3, 1, 1)
    assert ub._mask_shape(nn.Dropout3d(), torch.zeros(5, 3, 2, 4, 4)) == (3, 1, 1, 1)


def test_the_model_is_left_as_it_was():
    model = Dense(nn.Dropout(0.5))
    model.eval()
    ub.mc_probabilities(model, loader([torch.randn(4)]), n_mc_passes=3, consistent=True)
    layer = model.body[2]
    assert layer.training is False and not layer._forward_hooks
    assert not model.training


def test_a_model_without_dropout_is_refused():
    model = Dense(nn.Identity())
    with pytest.raises(ValueError, match="no dropout layer"):
        ub.mc_probabilities(model, loader([torch.randn(4)]), n_mc_passes=3)
    with pytest.raises(ValueError, match="no dropout layer"):
        ub.compute_powerbald_scores(model, loader([torch.randn(4)]), batch_size=1)
    with pytest.raises(ValueError, match="at least 2 passes"):
        ub.mc_probabilities(Dense(nn.Dropout(0.5)), loader([torch.randn(4)]), n_mc_passes=1)


def test_compute_batchbald_canonical_end_to_end():
    torch.manual_seed(2)
    model = Dense(nn.Dropout(0.5))
    pool = loader([torch.randn(4) for _ in range(6)], batch_size=4)
    first = ub.compute_batchbald_canonical(model, pool, batch_size=3, n_mc_passes=8,
                                           random_state=4)
    again = ub.compute_batchbald_canonical(model, pool, batch_size=3, n_mc_passes=8,
                                           random_state=4)
    assert first == again and len(set(first)) == 3
    probs, paths = ub.mc_probabilities(model, pool, n_mc_passes=8, consistent=True, seed=4)
    picked, _ = ub.batchbald_from_probs(probs, 3, random_state=4)
    assert first == [paths[i] for i in picked]
