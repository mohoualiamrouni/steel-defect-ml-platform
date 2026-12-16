"""Hu invariants that are zero up to floating-point round-off are exactly zero.

The seventh invariant, Hu's skew invariant, is zero for every shape with an axis of
symmetry. Computed from the moments, it comes out as a residue of the cancellation: for a
three-pixel L, symmetric about its diagonal, scikit-image's ``moments_hu`` gives -1.7e-22,
and the signed logarithm turned that into a feature of -21.8, its sign a matter of
round-off. On NEU-DET masks, the largest seventh invariant over an image's regions was such
a residue in 90 % of the images.
"""
import numpy as np
import pytest
from skimage.measure import label, moments_hu, regionprops

from defect_clustering.features.segmentation_features import (
    BASE_FEATURE_NAMES,
    _hu_invariants,
    _log_transform_hu,
    extract_region_features,
)

L_TROMINO = [[1, 0], [1, 1]]                          # mirror axis: the diagonal
STAIRCASE = [[1, 0, 0], [1, 1, 0], [1, 1, 1]]          # mirror axis: the anti-diagonal
F_PENTOMINO = [[0, 1, 1], [1, 1, 0], [0, 1, 0]]        # no symmetry
BLOB = [[0, 1, 1, 0, 0], [1, 1, 1, 1, 0], [0, 1, 1, 1, 1], [0, 0, 1, 0, 0]]
PLUS = [[0, 1, 0], [1, 1, 1], [0, 1, 0]]               # four axes and a centre


def _region(shape, k=0):
    mask = np.pad(np.rot90(np.array(shape, dtype=np.uint8), k), 2)
    (region,) = regionprops(label(mask))
    return region


def _hu_columns():
    names = list(BASE_FEATURE_NAMES)
    return [names.index(f"hu_moment_{i}") for i in range(7)]


@pytest.mark.parametrize("k", range(4))
@pytest.mark.parametrize("shape", [L_TROMINO, STAIRCASE], ids=["L", "staircase"])
def test_a_shape_with_a_mirror_axis_has_no_skew_invariant(shape, k):
    region = _region(shape, k)
    hu = _hu_invariants(region.moments_normalized)
    assert hu[6] == 0.0 and _log_transform_hu(hu)[6] == 0.0
    assert np.all(hu[:4] > 0)


def test_the_l_shows_the_residue_it_used_to_keep():
    raw = moments_hu(_region(L_TROMINO).moments_normalized)[6]
    assert raw != 0.0 and abs(raw) < 1e-18
    assert abs(_log_transform_hu(np.array([0, 0, 0, 0, 0, 0, raw]))[6]) > 15


@pytest.mark.parametrize("shape", [F_PENTOMINO, BLOB], ids=["F", "blob"])
def test_a_shape_without_symmetry_keeps_scikit_images_invariants(shape):
    nu = _region(shape).moments_normalized
    hu, reference = _hu_invariants(nu), moments_hu(nu)
    assert np.all(hu != 0.0)
    np.testing.assert_allclose(hu, reference, rtol=1e-12, atol=0.0)


def test_third_order_residues_are_zero_but_small_genuine_moments_are_kept():
    nu = np.zeros((4, 4))
    nu[2, 0], nu[0, 2], nu[1, 1] = 0.2, 0.1, 0.01
    nu[3, 0], nu[0, 3] = 3e-18, -2e-18                   # residues: 1e-16 of the scale
    assert np.all(moments_hu(nu)[2:4] > 0)               # scikit-image keeps them squared
    assert np.all(_hu_invariants(nu)[2:] == 0.0)
    nu[3, 0], nu[0, 3] = 3e-8, -2e-8                     # small, but 1e-7 of the scale
    np.testing.assert_allclose(_hu_invariants(nu), moments_hu(nu), rtol=1e-12, atol=0.0)


def test_a_shape_with_a_centre_of_symmetry_keeps_only_its_second_order_invariant():
    hu = _hu_invariants(_region(PLUS).moments_normalized)
    assert hu[0] > 0 and np.all(hu[1:] == 0.0)      # plus: nu20 = nu02 and nu11 = 0


@pytest.mark.parametrize("shape", [F_PENTOMINO, BLOB, L_TROMINO], ids=["F", "blob", "L"])
def test_rotation_keeps_the_features_and_a_mirror_flips_the_skew_invariant_only(shape):
    base = _log_transform_hu(_hu_invariants(_region(shape).moments_normalized))
    for k in (1, 2, 3):
        rotated = _log_transform_hu(_hu_invariants(_region(shape, k).moments_normalized))
        np.testing.assert_allclose(rotated, base, rtol=1e-9, atol=1e-12)
    mirror = np.pad(np.fliplr(np.array(shape, dtype=np.uint8)), 2)
    (region,) = regionprops(label(mirror))
    mirrored = _log_transform_hu(_hu_invariants(region.moments_normalized))
    np.testing.assert_allclose(mirrored[:6], base[:6], rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(mirrored[6], -base[6], rtol=1e-9, atol=1e-12)


def test_the_region_features_carry_the_exact_zero():
    mask = np.zeros((12, 12), dtype=np.uint8)
    mask[2:4, 2:4] = np.array(L_TROMINO, dtype=np.uint8)        # an L
    mask[6:9, 6:9] = np.array(F_PENTOMINO, dtype=np.uint8)      # an F
    features = extract_region_features(mask)
    hu = features[:, _hu_columns()]
    assert features.shape[0] == 2
    assert np.all(np.abs(hu) < 15)
    assert sorted(np.flatnonzero(hu[:, 6] == 0.0).tolist()) == [0]   # the L, labelled first
