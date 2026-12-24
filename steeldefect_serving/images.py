"""An image as the service receives it (the bytes of a file), decoded with checks, and as the
backbone reads it.

:func:`preprocess` computes what ``steeldefect_perception.backbones.Dinov2Backbone.preprocess``
computes, without torch, and the tests hold the two equal bit for bit: RGB (a grey channel
repeated, an alpha channel dropped, a palette resolved), 224 x 224 by Pillow's bicubic filter,
scaled to [0, 1], normalised with the ImageNet mean and standard deviation, channels first. That
is how the embeddings the loop's heads were trained on were computed.

:func:`decode` refuses what that path took silently:

- another format than BMP, PNG or JPEG (Pillow tries some forty formats by default);
- more than :data:`MAX_PIXELS` pixels, from the header, before the pixels are decoded (a PNG of
  a few KB can declare a billion pixels; Pillow's own guard warns only above 89 million and
  raises only above twice that);
- more than one frame (an animated PNG would be scored on its first frame);
- 16-bit and 32-bit integer and floating-point modes, which ``convert("RGB")`` clips: a 16-bit
  grey PNG, common from industrial cameras, comes out almost all white;
- data that cannot be decoded (a truncated JPEG or BMP passes Pillow's ``verify()``).

EXIF orientation is not applied, and an alpha channel is dropped, not composited: as in
training.
"""
from __future__ import annotations

import io

import numpy as np

SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
FORMATS = ("BMP", "PNG", "JPEG")
#: 2048 x 2048: a NEU-DET image has 200 x 200, a 2-megapixel camera frame fits.
MAX_PIXELS = 2048 * 2048
#: Modes that ``convert("RGB")`` would clip, not scale ("I;16", "I;16B", ... start with "I;").
CLIPPED_MODES = ("I", "F")

#: What the preprocessing is, as model.json records it; the runtime refuses a model whose
#: manifest says otherwise.
PREPROCESSING = {
    "decode": "Pillow, BMP/PNG/JPEG, one frame, no EXIF orientation",
    "mode": "RGB (convert('RGB'): grey repeated, alpha dropped)",
    "resize": [SIZE, SIZE],
    "resample": "Pillow bicubic",
    "scale": "1/255",
    "mean": list(IMAGENET_MEAN),
    "std": list(IMAGENET_STD),
    "layout": "NCHW float32",
}


class ImageRefused(ValueError):
    """An input the service does not score, with the HTTP status that says why (413: too
    large; 415: not an image it reads)."""

    def __init__(self, status: int, reason: str):
        super().__init__(reason)
        self.status, self.reason = status, reason


def decode(data: bytes):
    """The image whose file is ``data``, its pixels loaded, or :class:`ImageRefused`."""
    from PIL import Image, UnidentifiedImageError

    try:
        image = Image.open(io.BytesIO(data), formats=list(FORMATS))
    except UnidentifiedImageError:
        raise ImageRefused(415, "not a BMP, PNG or JPEG image") from None
    except Image.DecompressionBombError:
        raise ImageRefused(413, f"more than {MAX_PIXELS} pixels") from None
    except (OSError, ValueError, SyntaxError, EOFError) as exc:
        raise ImageRefused(415, f"unreadable image header ({type(exc).__name__})") from None
    width, height = image.size
    if width * height > MAX_PIXELS:
        raise ImageRefused(413, f"{width} x {height} pixels: more than {MAX_PIXELS}")
    if width < 1 or height < 1:
        raise ImageRefused(415, "an image without pixels")
    if getattr(image, "n_frames", 1) != 1:
        raise ImageRefused(415, "more than one frame")
    if image.mode in CLIPPED_MODES or image.mode.startswith("I;"):
        raise ImageRefused(415, f"mode {image.mode}: the model reads 8-bit images")
    try:
        image.load()
    except (OSError, ValueError, SyntaxError, EOFError, Image.DecompressionBombError) as exc:
        raise ImageRefused(415, f"undecodable image data ({type(exc).__name__})") from None
    return image


def preprocess(image) -> np.ndarray:
    """The backbone's input for a PIL image: (3, 224, 224) float32."""
    from PIL import Image

    rgb = image.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BICUBIC)
    x = np.asarray(rgb, dtype=np.float32) / 255.0
    x = (x - np.asarray(IMAGENET_MEAN, np.float32)) / np.asarray(IMAGENET_STD, np.float32)
    return np.ascontiguousarray(x.transpose(2, 0, 1))


def load(data: bytes) -> np.ndarray:
    """:func:`decode` then :func:`preprocess`; the decoded image is released at once."""
    image = decode(data)
    try:
        return preprocess(image)
    finally:
        image.close()
