"""The novelty scores and the separation measures."""
import numpy as np
import pytest

from steeldefect_monitoring import novelty


def test_auroc_matches_its_definition_and_scikit_learn():
    from sklearn.metrics import roc_auc_score

    assert novelty.auroc([3, 4], [1, 2]) == 1.0
    assert novelty.auroc([1, 2], [3, 4]) == 0.0
    assert novelty.auroc([1, 1], [1, 1]) == 0.5
    rng = np.random.default_rng(0)
    novel, known = rng.integers(0, 5, 40).astype(float), rng.integers(0, 5, 60).astype(float)
    y = np.r_[np.ones(40), np.zeros(60)]
    assert novelty.auroc(novel, known) == pytest.approx(roc_auc_score(y, np.r_[novel, known]))
    with pytest.raises(ValueError):
        novelty.auroc([], [1.0])


def test_fpr_at_tpr():
    known = np.arange(100) / 100            # 0.00 .. 0.99
    novel = np.full(20, 0.5)
    assert novelty.fpr_at_tpr(novel, known) == pytest.approx(0.5)
    assert novelty.fpr_at_tpr(np.r_[np.full(19, 2.0), [-1.0]], known) == pytest.approx(0.0)


def test_msp():
    p = np.array([[0.9, 0.1], [0.5, 0.5]])
    assert np.allclose(novelty.msp(p), [0.1, 0.5])


def test_knn_distances():
    rng = np.random.default_rng(1)
    train = rng.normal(size=(30, 6))
    d = novelty.knn(train, train, k=1)
    assert np.allclose(d, 0, atol=1e-6)
    far = -train[:3]                                            # antipodes on the sphere
    assert np.all(novelty.knn(train, far, k=1) > 0.1)
    d1, d5 = novelty.knn(train, far, 1), novelty.knn(train, far, 5)
    assert np.all(d5 >= d1)
    scaled = novelty.knn(train * 7.0, train[:5] * 0.1, k=2)     # L2-normalised: scale-free
    assert np.allclose(scaled, novelty.knn(train, train[:5], k=2))
    with pytest.raises(ValueError):
        novelty.knn(train, train, k=31)


def test_mahalanobis_flags_a_new_cluster():
    rng = np.random.default_rng(2)
    centres = rng.normal(size=(3, 10)) * 3
    labels = np.repeat(np.arange(3), 40)
    train = centres[labels] + rng.normal(size=(120, 10))
    known = centres[np.repeat(np.arange(3), 10)] + rng.normal(size=(30, 10))
    new = rng.normal(size=(10,)) * 3 + rng.normal(size=(30, 10))
    score_known = novelty.mahalanobis(train, labels, known)
    score_new = novelty.mahalanobis(train, labels, new)
    assert novelty.auroc(score_new, score_known) > 0.9


def test_msp_from_logits_ranks_as_msp_without_ties():
    from steeldefect_perception.protocol import softmax

    rng = np.random.default_rng(3)
    logits = rng.normal(scale=3, size=(200, 5))
    logits[:, 4] = -np.inf                                   # a class the head never saw
    score = novelty.msp_from_logits(logits, temperature=0.7)
    p = softmax(logits, 0.7)
    assert np.allclose(np.log1p(np.exp(score)), -np.log(p.max(axis=1)))
    order = np.argsort(score)
    assert np.all(np.diff((1 - p.max(axis=1))[order]) >= -1e-12)
    confident = np.array([[0.0, 60.0, -np.inf], [0.0, 80.0, -np.inf], [0.0, 900.0, -np.inf]])
    assert (novelty.msp(softmax(confident)) == 0).all()      # rounded: three ties at 0
    s = novelty.msp_from_logits(confident)
    assert s[0] > s[1] > s[2] and np.isfinite(s).all()       # from the logits: ordered
    with pytest.raises(ValueError):
        novelty.msp_from_logits(np.array([[1.0, -np.inf]]))
    with pytest.raises(ValueError):
        novelty.msp_from_logits(logits, temperature=0)


def test_weighted_auroc():
    novel, known = np.array([0.2, 0.9]), np.array([0.1, 0.5, 0.5])
    assert novelty.weighted_auroc(novel, known, np.ones(2), np.ones(3)) == pytest.approx(
        novelty.auroc(novel, known))
    # weight 0 on the second novel image: only 0.2 counts, above 0.1 only
    assert novelty.weighted_auroc(novel, known, [1, 0], [1, 1, 1]) == pytest.approx(1 / 3)
    # ties count half: 0.5 against 0.5
    assert novelty.weighted_auroc([0.5], [0.5], [2.0], [3.0]) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        novelty.weighted_auroc([], [1.0], [], [1.0])
