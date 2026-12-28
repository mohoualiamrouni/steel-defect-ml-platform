"""What the tests of a study and of H9's pilot share: three small pseudo-tests of the simulator's
pool, and invented heads that get better with labels."""
import numpy as np
import pytest

from steeldefect_decision import pilot, regret, study, truth
from steeldefect_simulator import manifest

K = len(truth.CLASSES)


@pytest.fixture(scope="session")
def frames():
    return manifest.read()


@pytest.fixture(scope="module")
def few_splits():
    """Severity models of three splits: what they are averaged over changes no test here."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(study, "SPLITS", (0, 1, 2))
        yield


def _heads(images, accuracy, rng):
    """(runs, images, classes): heads that put 0.7 on a class, the true one this often."""
    right = rng.random((pilot.RUNS, len(images))) < accuracy
    guess = np.where(right, images.classes, rng.integers(0, K, right.shape))
    return 0.05 + 0.7 * np.eye(K)[guess]


@pytest.fixture(scope="module")
def folds(frames, few_splits):
    """Three pseudo-tests of nine units of each class, and heads that get better with labels."""
    pool, rng = truth.images_of(frames, "pool"), np.random.default_rng(0)
    unit = regret.units_of(pool)
    small, of_unit = np.bincount(unit) <= 13, regret.class_of_units(unit, pool.classes)
    dealt = [rng.permutation(np.flatnonzero(small & (of_unit == k)))[:27].reshape(3, 9)
             for k in range(K)]
    out = []
    for f, mine in enumerate(np.concatenate(dealt, axis=1)):
        images = pool.take(np.isin(unit, mine))
        heads = np.stack([_heads(images, a, rng) for a in (0.5, 0.8, 0.9, 0.95, 1.0)], axis=1)
        out.append(pilot.fold(f, images, heads, rng.uniform(0.3, 0.9, heads.shape[:2]),
                              pool.take(~np.isin(unit, mine))))
    return out
