"""The 48 features the synthetic dataset derives from each mask: the Hu moments."""

import numpy as np

from defect_clustering.data.defect_dataset import _SEG_FEATURE_NAMES, _extract_seg_features_from_mask

HU = [i for i, name in enumerate(_SEG_FEATURE_NAMES) if name.startswith("hu_")]


def _rectangle(height, width):
    mask = np.zeros((120, 120), dtype=np.uint8)
    mask[10:10 + height, 10:10 + width] = 255
    return mask


def test_hu_moments_do_not_change_with_the_region_s_size():
    # One 1:2 rectangle at two scales, 4 times apart. The first two Hu moments agree up
    # to the pixel grid; the other five are 0 for a rectangle, and stay 0: float32
    # moments of the whole image left rounding noise there, which the log turned into
    # values between 12 and 27 for the larger rectangle.
    small = _extract_seg_features_from_mask(_rectangle(10, 20))[HU]
    large = _extract_seg_features_from_mask(_rectangle(40, 80))[HU]
    assert len(HU) == 7
    np.testing.assert_allclose(small[:2], large[:2], atol=0.01)
    assert not small[2:].any() and not large[2:].any()
