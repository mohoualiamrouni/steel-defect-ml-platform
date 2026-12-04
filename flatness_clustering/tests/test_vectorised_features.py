"""The vectorised DTW and PAA give the values of the loops they replace."""
from __future__ import annotations

import numpy as np
import pytest

from flatness_clustering.features.spatial_features import _paa_downsample
from flatness_clustering.features.statistical_features import _simple_dtw


def _dtw_double_loop(a, b):
    """The DTW this module computed before, cell by cell."""
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        return 0.0
    dtw = np.full((n + 1, m + 1), np.inf, dtype=np.float32)
    dtw[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = abs(float(a[i - 1]) - float(b[j - 1]))
            dtw[i, j] = cost + min(dtw[i - 1, j], dtw[i, j - 1], dtw[i - 1, j - 1])
    return float(dtw[n, m]) / (n + m)


def _paa_loop(profile, target_h, target_w):
    """The PAA this module computed before, block by block."""
    out = np.zeros((target_h, target_w), dtype=np.float32)
    for r, rows in enumerate(np.array_split(np.arange(profile.shape[0]), target_h)):
        for c, cols in enumerate(np.array_split(np.arange(profile.shape[1]), target_w)):
            out[r, c] = profile[np.ix_(rows, cols)].mean()
    return out


@pytest.mark.parametrize("n, m", [(1, 1), (1, 9), (9, 1), (2, 3), (40, 40), (37, 81), (120, 64)])
@pytest.mark.parametrize("scale", [1e-3, 1.0, 1e3])
def test_dtw_is_the_double_loop_to_the_last_bit(n, m, scale):
    rng = np.random.default_rng(n * 1000 + m)
    a = (rng.standard_normal(n) * scale).astype(np.float32)
    b = (rng.standard_normal(m) * scale).astype(np.float32)
    assert _simple_dtw(a, b) == _dtw_double_loop(a, b)


def test_dtw_of_an_empty_sequence_is_zero():
    assert _simple_dtw(np.zeros(0, np.float32), np.ones(5, np.float32)) == 0.0


@pytest.mark.parametrize("shape", [(32, 64), (33, 65), (40, 300), (150, 2000)])
def test_paa_is_the_mean_of_each_block(shape):
    profile = (np.random.default_rng(0).standard_normal(shape) * 3 + 10).astype(np.float32)
    np.testing.assert_allclose(_paa_downsample(profile, 32, 64), _paa_loop(profile, 32, 64),
                               rtol=1e-6)


def test_a_missing_value_still_spoils_only_its_block():
    profile = np.random.default_rng(1).standard_normal((40, 300)).astype(np.float32)
    profile[3, 5] = np.nan               # row block 1 (rows 2-3), column block 1 (cols 5-9)
    out = _paa_downsample(profile, 32, 64)
    assert np.isnan(out[1, 1]) and np.isnan(out).sum() == 1


def test_a_profile_smaller_than_the_grid_is_refused():
    # Its empty blocks had a NaN mean, which surfaced later as "Input X contains NaN".
    with pytest.raises(ValueError, match="smaller than the 32 x 64 PAA grid"):
        _paa_downsample(np.zeros((24, 240), np.float32), 32, 64)
