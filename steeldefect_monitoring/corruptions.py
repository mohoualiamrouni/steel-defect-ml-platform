"""Image corruptions that stand for acquisition drift, applied to the decoded 8-bit image before
the served preprocessing: lower contrast (lighting), blur (focus), sensor noise.

Each takes a PIL image in mode L or RGB and returns one in the same mode and size.
:func:`prepare` is the whole path of one image file, as the monitoring run embeds it: decoded as
the service decodes, converted to grey (NEU-DET's images decode as RGB with three equal
channels; a conversion that would lose information is refused), corrupted with noise seeded per
image and amplitude, preprocessed as the service does. It is here, with the corruptions, so that
the record of saved embeddings, which digests this file, covers it.
"""
from __future__ import annotations

import numpy as np

KINDS = ("contrast", "blur", "noise")


def _array(image) -> np.ndarray:
    if image.mode not in ("L", "RGB"):
        raise ValueError(f"mode {image.mode}: L or RGB expected")
    return np.asarray(image, dtype=np.float64)


def _image(array: np.ndarray, mode: str):
    from PIL import Image

    out = Image.fromarray(np.clip(np.rint(array), 0, 255).astype(np.uint8))
    if out.mode != mode:
        raise ValueError(f"{out.mode} from an image of mode {mode}")
    return out


def contrast(image, factor: float):
    """Each pixel moved toward the image's mean grey level: mean + factor (x - mean)."""
    if not 0 <= factor <= 1:
        raise ValueError(f"factor {factor}: in [0, 1]")
    x = _array(image)
    mean = x.mean()
    return _image(mean + factor * (x - mean), image.mode)


def blur(image, sigma: float):
    """Pillow's Gaussian blur of standard deviation ``sigma`` pixels."""
    from PIL import ImageFilter

    if sigma < 0:
        raise ValueError(f"sigma {sigma}")
    return image.copy() if sigma == 0 else image.filter(ImageFilter.GaussianBlur(radius=sigma))


def noise(image, sigma: float, rng: np.random.Generator):
    """Additive Gaussian noise of standard deviation ``sigma`` grey levels, clipped to [0, 255]."""
    if sigma < 0:
        raise ValueError(f"sigma {sigma}")
    x = _array(image)
    return _image(x + rng.normal(0.0, sigma, size=x.shape), image.mode)


def apply(image, kind: str, amplitude: float, rng: np.random.Generator = None):
    """``kind`` at ``amplitude``: contrast factor, blur sigma or noise sigma."""
    if kind == "contrast":
        return contrast(image, amplitude)
    if kind == "blur":
        return blur(image, amplitude)
    if kind == "noise":
        if rng is None:
            raise ValueError("noise needs a random generator")
        return noise(image, amplitude, rng)
    raise ValueError(f"unknown corruption {kind!r}: one of {KINDS}")


def grey(image):
    """The grey image of an RGB image with three equal channels (refused otherwise)."""
    if image.mode == "L":
        return image
    rgb = np.asarray(image.convert("RGB"))
    if not (np.array_equal(rgb[..., 0], rgb[..., 1]) and np.array_equal(rgb[..., 1],
                                                                          rgb[..., 2])):
        raise ValueError("an image's channels differ: converting it to grey would lose "
                         "information")
    return image.convert("L")


def prepare(data: bytes, kind=None, amplitude_index=None, amplitude=None, row: int = 0):
    """The backbone's input for the image file ``data``: decoded, grey, corrupted (``kind`` at
    ``amplitude``; the noise drawn from the seed (NOISE_SEED, row, amplitude_index)), then
    preprocessed. ``kind=None``: uncorrupted."""
    from steeldefect_monitoring.protocol import NOISE_SEED
    from steeldefect_serving import images

    image = grey(images.decode(data))
    if kind is not None:
        rng = np.random.default_rng([NOISE_SEED, int(row), int(amplitude_index)])
        image = apply(image, kind, amplitude, rng)
    return images.preprocess(image)
