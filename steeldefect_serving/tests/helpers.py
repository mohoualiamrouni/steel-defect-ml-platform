"""Images encoded for the tests."""
import io

import numpy as np


def encode(array, mode, fmt, **options) -> bytes:
    """``array`` as an image of ``mode``, encoded in ``fmt``."""
    from PIL import Image

    buffer = io.BytesIO()
    image = Image.fromarray(array)          # the mode follows from the dtype and the shape
    assert image.mode == mode, (image.mode, mode)
    image.save(buffer, format=fmt, **options)
    return buffer.getvalue()


def grey(height=200, width=200, seed=0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, (height, width), dtype=np.uint8)


def colour(height=180, width=320, channels=3, seed=0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, (height, width, channels), dtype=np.uint8)


def textures_encoded(seed=7, per_class=2):
    """The stand-in's textures of every kind, encoded as PNG: (bytes, label) pairs."""
    from steeldefect_serving import ci_model

    pictures, labels = ci_model.textures(per_class=per_class, seed=seed)
    out = []
    for picture, label in zip(pictures, labels):
        buffer = io.BytesIO()
        picture.save(buffer, format="PNG")
        out.append((buffer.getvalue(), int(label)))
    return out


def copy_model(source, target, real=()):
    """A copy of the model folder ``source`` at ``target`` in which ``backbone.onnx`` (87 MB) is a
    hard link to the original, unless ``real`` names it: a test that writes into a file must
    have a real copy of it. Copying it every time filled pytest's temporary folders with 1.6 GB
    per session."""
    import os
    import shutil
    from pathlib import Path

    def copy(src, dst):
        if Path(src).name == "backbone.onnx" and "backbone.onnx" not in real:
            try:
                os.link(src, dst)
                return dst
            except OSError:                    # another volume, or no hard links
                pass
        return shutil.copy2(src, dst)

    shutil.copytree(source, target, copy_function=copy)
    return Path(target)
