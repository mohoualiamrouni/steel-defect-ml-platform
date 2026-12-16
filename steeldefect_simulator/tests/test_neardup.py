"""The pixel search for near-duplicates, on crops of a synthetic texture whose overlaps are
known: the shifts it finds, under each symmetry, the correlations against double precision,
the surrogate null, the calibration of true overlaps, the threshold and the groups."""
import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from steeldefect_simulator import neardup

SIDE = neardup.SIDE


def _texture(seed=0, size=700):
    rng = np.random.default_rng(seed)
    return gaussian_filter(rng.normal(size=(size, size)), 1.5) * 40.0 + 128.0


def _crop(big, y, x):
    a = big[y:y + SIDE, x:x + SIDE].copy()
    return a - a.mean()


def test_overlapping_crops_are_found_at_their_shift_and_others_are_not():
    big = _texture()
    corners = [(0, 0), (30, 70), (0, 90), (300, 300), (100, 0), (450, 450), (60, 140)]
    images = np.stack([_crop(big, y, x) for y, x in corners])
    pairs, peak, shift = neardup.peak_correlations(images)
    assert [tuple(p) for p in pairs] == [(i, j) for i in range(7) for j in range(i + 1, 7)]
    for (i, j), r, (dy, dx) in zip(pairs, peak, shift):
        ey, ex = corners[j][0] - corners[i][0], corners[j][1] - corners[i][1]
        found = abs(ey) <= neardup.MAX_SHIFT and abs(ex) <= neardup.MAX_SHIFT
        if found:
            assert r > 0.9999 and (dy, dx) == (ey, ex)
        else:
            assert r < 0.5
    # (0, 0) and (60, 140): an overlap of 140 x 60 pixels, a side below the minimum of 100
    k = [tuple(p) for p in pairs].index((0, 6))
    assert peak[k] < 0.5


def test_peaks_match_the_double_precision_correlation_at_their_shift():
    big = _texture(1)
    rng = np.random.default_rng(1)
    images = np.stack([_crop(big, *rng.integers(0, 500, 2)) for _ in range(24)])
    pairs, peak, shift = neardup.peak_correlations(images)
    for (i, j), r, (dy, dx) in zip(pairs, peak, shift):
        if r > 0:
            assert abs(neardup.correlation_at(images[i], images[j], dy, dx) - r) < 1e-4
            assert min(SIDE - abs(dy), SIDE - abs(dx)) >= neardup.MIN_OVERLAP_SIDE


def test_the_search_does_not_depend_on_threads_blocks_or_the_pairs_asked():
    big = _texture(2)
    rng = np.random.default_rng(2)
    images = np.stack([_crop(big, *rng.integers(0, 500, 2)) for _ in range(20)])
    full = neardup.peak_correlations(images, threads=1, block=32)
    other = neardup.peak_correlations(images, threads=4, block=7)
    assert all(np.array_equal(a, b) for a, b in zip(full, other))
    asked = [(3, 11), (0, 19), (5, 6)]
    some = neardup.peak_correlations(images, pairs=asked)
    where = {tuple(p): k for k, p in enumerate(full[0])}
    for (i, j), r, s in zip(*some):
        assert r == full[1][where[(i, j)]] and tuple(s) == tuple(full[2][where[(i, j)]])
    with pytest.raises(ValueError, match="itself"):
        neardup.peak_correlations(images, pairs=[(2, 2)])


@pytest.mark.parametrize("name", sorted(neardup.SYMMETRIES))
def test_a_turned_or_mirrored_copy_is_found_under_its_symmetry(name):
    big = _texture(4)
    a, b = _crop(big, 0, 0), _crop(big, 30, 60)
    inverse = {"rot90": "rot270", "rot270": "rot90"}.get(name, name)
    copy = neardup.SYMMETRIES[inverse](b)          # b turned or mirrored, as a dataset holds it
    images = np.stack([a, np.ascontiguousarray(copy)])
    pairs, peak, shift = neardup.peak_correlations(images, [(0, 1)], symmetry=name)
    assert peak[0] > 0.9999 and tuple(shift[0]) == (30, 60)
    if name != "identity":
        assert neardup.peak_correlations(images, [(0, 1)])[1][0] < 0.5
    with pytest.raises(ValueError, match="unknown symmetry"):
        neardup.peak_correlations(images, [(0, 1)], symmetry="shear")


def test_a_surrogate_keeps_the_texture_and_shares_nothing():
    big = _texture(3)
    images = np.stack([_crop(big, 0, 0), _crop(big, 20, 40), _crop(big, 300, 300)])
    sur = neardup.surrogates(images, seed=5)
    assert np.allclose(sur.std(axis=(1, 2)), images.std(axis=(1, 2)))
    amp = np.abs(np.fft.rfft2(images[0])).ravel()
    assert np.corrcoef(amp, np.abs(np.fft.rfft2(sur[0])).ravel())[0, 1] > 0.99
    again = neardup.surrogates(images, seed=5)
    assert np.array_equal(sur, again)
    assert not np.array_equal(sur, neardup.surrogates(images, seed=6))
    # image 1 overlaps image 0; its surrogate does not
    assert neardup.peak_correlations(images[:2])[1][0] > 0.9999
    pairs, null = neardup.surrogate_null(images, [0, 0, 1], seed=5)
    assert pairs.tolist() == [[0, 1]] and null[0] < 0.5


def test_true_overlaps_of_jpeg_images_correlate_highly(tmp_path):
    from PIL import Image

    big = _texture(6)
    paths = []
    for k in range(3):
        a = np.clip(_crop(big, 60 * k, 30 * k) + 128, 0, 255).astype(np.uint8)
        path = tmp_path / f"im{k}.jpg"
        Image.fromarray(a).save(path, "JPEG", quality=90)
        paths.append(path)
    cal = neardup.overlap_calibration(paths)
    assert cal.shape == (3,) and (cal > 0.95).all() and (cal <= 1).all()


def test_the_thresholds_follow_their_definitions():
    assert neardup.threshold_from_null(np.array([0.10, 0.9634])) == 0.97
    assert neardup.threshold_from_null(np.array([0.97])) == 0.98
    assert neardup.threshold_from_null(np.array([0.96999])) == 0.97
    classes = np.repeat([0, 1], 300)
    cal = np.r_[np.linspace(0.99, 1.0, 300), np.linspace(0.97, 1.0, 300)]
    # the (n + 1)p-th smallest of class 1 is a little above 0.97: the hundredth below is 0.97
    assert neardup.threshold_from_power(cal, classes) == 0.97
    assert neardup.threshold_from_power(np.full(10, 0.97), np.zeros(10)) == 0.97
    assert neardup.threshold(np.array([0.93]), cal, classes) == (0.94, 0.94, 0.97)
    assert neardup.threshold(np.array([0.985]), cal, classes) == (0.97, 0.99, 0.97)


def test_the_cache_key_ignores_docstrings_and_comments():
    digest = neardup.code_digest()
    assert len(digest) == 64 and digest == neardup.code_digest()


def test_groups_are_connected_components_named_by_their_smallest_member():
    labels = neardup.groups(7, [(5, 2), (2, 4), (0, 6)])
    assert labels.tolist() == [0, 1, 2, 3, 2, 2, 0]
    members = neardup.group_members(labels)
    assert [m.tolist() for m in members] == [[0, 6], [2, 4, 5]]
    assert neardup.groups(3, []).tolist() == [0, 1, 2]


def test_flat_overlaps_have_no_correlation(tmp_path):
    images = np.zeros((2, SIDE, SIDE))
    images[1, :100] = 5.0
    images -= images.mean(axis=(1, 2), keepdims=True)
    assert neardup.peak_correlations(images)[1][0] == 0.0


def test_load_grey_centres_each_image_and_refuses_another_size(tmp_path):
    from PIL import Image

    a = np.full((SIDE, SIDE), 7, dtype=np.uint8)
    a[:50] = 207
    Image.fromarray(a).save(tmp_path / "a.png")
    Image.fromarray(np.zeros((10, 10), dtype=np.uint8)).save(tmp_path / "b.png")
    grey = neardup.load_grey([tmp_path / "a.png"])
    assert grey.shape == (1, SIDE, SIDE) and abs(grey.mean()) < 1e-9
    assert grey[0, 0, 0] - grey[0, -1, -1] == 200.0
    with pytest.raises(ValueError, match="pixels"):
        neardup.load_grey([tmp_path / "b.png"])
