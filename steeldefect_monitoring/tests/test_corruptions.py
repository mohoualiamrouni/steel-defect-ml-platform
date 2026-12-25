"""The corruptions: identities at amplitude 0 (or factor 1), the direction of each effect,
determinism, modes."""
import numpy as np
import pytest
from PIL import Image

from steeldefect_monitoring import corruptions


def _grey(seed=0, size=(64, 48)):
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 256, size=size, dtype=np.uint8))


def test_identities():
    image = _grey()
    assert np.array_equal(np.asarray(corruptions.contrast(image, 1.0)), np.asarray(image))
    assert np.array_equal(np.asarray(corruptions.blur(image, 0)), np.asarray(image))
    rng = np.random.default_rng(0)
    assert np.array_equal(np.asarray(corruptions.noise(image, 0, rng)), np.asarray(image))


def test_contrast_moves_pixels_toward_the_mean():
    image = _grey(1)
    x = np.asarray(image, np.float64)
    for factor in (0.9, 0.5, 0.0):
        y = np.asarray(corruptions.contrast(image, factor), np.float64)
        assert abs(y.mean() - x.mean()) <= 0.5
        assert y.std() == pytest.approx(factor * x.std(), abs=0.5)
    flat = np.asarray(corruptions.contrast(image, 0.0))
    assert flat.min() == flat.max()


def test_blur_and_noise_change_the_texture_as_expected():
    image = _grey(2)
    x = np.asarray(image, np.float64)
    blurred = np.asarray(corruptions.blur(image, 2.0), np.float64)
    assert blurred.std() < 0.5 * x.std()
    smooth = Image.fromarray(np.full((40, 40), 128, np.uint8))
    noisy = np.asarray(corruptions.noise(smooth, 8.0, np.random.default_rng(3)), np.float64)
    assert noisy.std() == pytest.approx(8.0, rel=0.1)
    again = np.asarray(corruptions.noise(smooth, 8.0, np.random.default_rng(3)))
    assert np.array_equal(again, noisy.astype(np.uint8))


def test_modes_and_sizes_are_kept():
    rgb = Image.fromarray(np.random.default_rng(4).integers(0, 256, (20, 30, 3), dtype=np.uint8))
    rng = np.random.default_rng(5)
    for image in (_grey(), rgb):
        for kind, amplitude in (("contrast", 0.7), ("blur", 1.0), ("noise", 4.0)):
            out = corruptions.apply(image, kind, amplitude, rng)
            assert out.mode == image.mode and out.size == image.size


def test_refusals():
    image = _grey()
    with pytest.raises(ValueError):
        corruptions.contrast(image, 1.5)
    with pytest.raises(ValueError):
        corruptions.blur(image, -1)
    with pytest.raises(ValueError):
        corruptions.apply(image, "noise", 2.0)
    with pytest.raises(ValueError):
        corruptions.apply(image, "rotate", 2.0)
    with pytest.raises(ValueError):
        corruptions.contrast(image.convert("RGBA"), 0.5)
