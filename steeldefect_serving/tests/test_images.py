"""Decoding and preprocessing: the training path's arithmetic, bit for bit, and the refusals."""
import io
import struct
import zlib

import numpy as np
import pytest

from steeldefect_serving import images
from steeldefect_serving.tests.helpers import colour, encode, grey


class _Backbone:
    """What ``Dinov2Backbone.preprocess`` reads of its instance: no weights are loaded."""
    size = 224

    def __init__(self):
        import torch

        self._torch = torch


def _training_preprocess(image):
    from steeldefect_perception.backbones import Dinov2Backbone

    return Dinov2Backbone.preprocess(_Backbone(), image).numpy()


def _png_header(width, height) -> bytes:
    """A PNG that declares ``width`` x ``height`` 8-bit grey pixels and holds almost none."""
    def chunk(kind, data):
        return (struct.pack(">I", len(data)) + kind + data
                + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF))

    header = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
            + chunk(b"IDAT", zlib.compress(b"\0" * 16)) + chunk(b"IEND", b""))


def _variants():
    from PIL import Image

    g, c = grey(), colour()
    rgba = colour(220, 150, 4, seed=1)
    palette = io.BytesIO()
    Image.fromarray(c).quantize(64).save(palette, format="PNG")
    bilevel = io.BytesIO()
    Image.fromarray(g).convert("1").save(bilevel, format="BMP")
    cmyk = io.BytesIO()
    Image.fromarray(c).convert("CMYK").save(cmyk, format="JPEG", quality=92)
    grey_alpha = io.BytesIO()
    Image.fromarray(np.dstack([g, g[::-1]])).save(grey_alpha, format="PNG")
    return {"L bmp": encode(g, "L", "BMP"), "L jpeg": encode(g, "L", "JPEG", quality=90),
            "RGB png": encode(c, "RGB", "PNG"), "RGB jpeg": encode(c, "RGB", "JPEG"),
            "RGBA png": encode(rgba, "RGBA", "PNG"), "P png": palette.getvalue(),
            "1 bmp": bilevel.getvalue(), "CMYK jpeg": cmyk.getvalue(),
            "LA png": grey_alpha.getvalue()}


@pytest.mark.parametrize("name", sorted(_variants()))
def test_preprocess_is_the_training_path_bit_for_bit(name):
    data = _variants()[name]
    image = images.decode(data)
    x = images.preprocess(image)
    assert x.dtype == np.float32 and x.shape == (3, 224, 224) and x.flags["C_CONTIGUOUS"]
    assert np.array_equal(x, _training_preprocess(image))
    assert np.array_equal(images.load(data), x)


def test_a_grey_image_gives_three_equal_channels():
    x = images.load(encode(grey(), "L", "BMP"))
    std = np.asarray(images.IMAGENET_STD, np.float32)[:, None, None]
    mean = np.asarray(images.IMAGENET_MEAN, np.float32)[:, None, None]
    pixels = x * std + mean
    assert np.allclose(pixels[0], pixels[1], atol=1e-6) and np.allclose(pixels[1], pixels[2],
                                                                        atol=1e-6)


@pytest.mark.parametrize("label, data, status", [
    ("text", b"not an image, only text", 415),
    ("gif", encode(grey(), "L", "GIF"), 415),
    ("tiff", encode(grey(), "L", "TIFF"), 415),
    ("truncated jpeg", encode(colour(), "RGB", "JPEG")[:2000], 415),
    ("truncated bmp", encode(grey(), "L", "BMP")[:20000], 415),
    ("16-bit grey png", encode((grey().astype(np.uint16) * 257), "I;16", "PNG"), 415),
    ("9 megapixels", _png_header(3000, 3000), 413),
    ("400 megapixels", _png_header(20000, 20000), 413),
])
def test_refusals(label, data, status):
    with pytest.raises(images.ImageRefused) as refused:
        images.decode(data)
    assert refused.value.status == status, (label, refused.value.reason)


def test_an_animated_png_is_refused():
    from PIL import Image

    frames = [Image.fromarray(grey(seed=k)) for k in range(2)]
    buffer = io.BytesIO()
    frames[0].save(buffer, format="PNG", save_all=True, append_images=frames[1:])
    with pytest.raises(images.ImageRefused) as refused:
        images.decode(buffer.getvalue())
    assert refused.value.status == 415 and "frame" in refused.value.reason


def test_the_pixel_limit_is_inclusive():
    from PIL import Image

    side = int(np.sqrt(images.MAX_PIXELS))
    buffer = io.BytesIO()
    Image.new("L", (side, side), 128).save(buffer, format="PNG")
    assert images.decode(buffer.getvalue()).size == (side, side)
    buffer = io.BytesIO()
    Image.new("L", (side, side + 1), 128).save(buffer, format="PNG")
    with pytest.raises(images.ImageRefused):
        images.decode(buffer.getvalue())


def test_exif_orientation_is_not_applied_as_in_training():
    from PIL import Image, ImageOps

    image = Image.fromarray(colour(120, 200))
    exif = Image.Exif()
    exif[0x0112] = 6                                     # "rotate 90 degrees" for viewers
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", exif=exif, quality=95)
    decoded = images.decode(buffer.getvalue())
    assert decoded.size == (200, 120)
    assert ImageOps.exif_transpose(decoded).size == (120, 200)
    assert np.array_equal(images.preprocess(decoded), _training_preprocess(decoded))
