"""The frozen backbones of the perception, behind one interface: ``name``, ``dim``,
``model_uri`` (the weights it computes with, as the data contract's ``cnn_model_uri``) and
``embed(images) -> (n, dim)`` float32 rows of L2 norm 1.

- :class:`Dinov2Backbone`: DINOv2 ViT-S/14, the loop's backbone. Its weights are timm's
  ``vit_small_patch14_dinov2.lvd142m`` at a fixed Hugging Face revision; the file is checked
  against its SHA-256 before it is loaded, and a file that differs is refused.
- :class:`EfficientNetB0Backbone`: torchvision's ImageNet EfficientNet-B0, the embedding
  ``run_neu_p1p2.py`` uses, for the comparison of ``PROTOCOL.md``.
- :class:`FakeBackbone`: 384 values from a fixed random projection of a 16 x 16 thumbnail,
  for the CI, which downloads no weights. It tests the plumbing, not perception.
"""
from __future__ import annotations

import hashlib
import os
import urllib.request
from pathlib import Path
from typing import Iterable, Optional, Sequence

import numpy as np

#: The pinned DINOv2 ViT-S/14 weights (Apache 2.0).
DINOV2 = {
    "timm_name": "vit_small_patch14_dinov2.lvd142m",
    "repo": "timm/vit_small_patch14_dinov2.lvd142m",
    "revision": "4610ca143709d58a633b6397a74412c2c3842454",
    "file": "model.safetensors",
    "size": 88240510,
    "sha256": "04d27f3400d059fc0cfd7d17dd1909a75bf3ea8fb3eeb48b97cb99e57ee20081",
}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def weights_dir() -> Path:
    """Where downloaded weights are kept: ``STEELDEFECT_WEIGHTS_DIR``, else
    ``~/.cache/steeldefect/weights``; never inside the repository."""
    return Path(os.environ.get("STEELDEFECT_WEIGHTS_DIR",
                               Path.home() / ".cache" / "steeldefect" / "weights"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_weights(path: Path, expected_sha256: str, expected_size: Optional[int] = None) -> None:
    """Raise unless ``path`` has the expected size and SHA-256."""
    size = Path(path).stat().st_size
    if expected_size is not None and size != expected_size:
        raise ValueError(f"{path} has {size} bytes, not {expected_size}: refused")
    found = sha256_file(path)
    if found != expected_sha256:
        raise ValueError(f"{path} has SHA-256 {found}, not {expected_sha256}: refused")


def fetch_dinov2_weights(directory: Optional[Path] = None, download: bool = True) -> Path:
    """The checked DINOv2 weights file, downloaded once from the pinned revision."""
    directory = Path(directory) if directory is not None else weights_dir()
    path = directory / f"dinov2_vits14-{DINOV2['revision'][:12]}-{DINOV2['file']}"
    if not path.exists():
        if not download:
            raise FileNotFoundError(f"{path} is missing and downloads are off")
        directory.mkdir(parents=True, exist_ok=True)
        url = (f"https://huggingface.co/{DINOV2['repo']}/resolve/{DINOV2['revision']}/"
               f"{DINOV2['file']}")
        partial = path.with_suffix(".part")
        with urllib.request.urlopen(url, timeout=60) as response, open(partial, "wb") as out:
            for chunk in iter(lambda: response.read(1 << 20), b""):
                out.write(chunk)
        try:
            check_weights(partial, DINOV2["sha256"], DINOV2["size"])
        except ValueError:
            partial.unlink()
            raise
        partial.replace(path)
    check_weights(path, DINOV2["sha256"], DINOV2["size"])
    return path


def official_position_embedding(pos_embed, grid: int, offset: float = 0.1):
    """DINOv2's position embedding for a ``grid`` x ``grid`` patch input, computed as the
    reference code does (``interpolate_pos_encoding`` of facebookresearch/dinov2, which
    Hugging Face transformers follows): the class token's embedding kept, the patches'
    resampled by bicubic interpolation without antialiasing, with the scale factor
    (grid + 0.1) / M of a historical fix for floating-point error."""
    import math

    import torch
    from torch.nn import functional as F

    cls, patches = pos_embed[:, :1], pos_embed[:, 1:]
    m = int(math.sqrt(patches.shape[1]))
    if m * m != patches.shape[1]:
        raise ValueError(f"{patches.shape[1]} position embeddings are not a square grid")
    if m == grid:
        return pos_embed
    scale = (grid + offset) / m
    resized = F.interpolate(patches.reshape(1, m, m, -1).permute(0, 3, 1, 2).float(),
                            scale_factor=(scale, scale), mode="bicubic", antialias=False)
    resized = resized.permute(0, 2, 3, 1).reshape(1, grid * grid, -1).to(pos_embed.dtype)
    return torch.cat([cls, resized], dim=1)


def _l2(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def _batches(items: Sequence, size: int) -> Iterable[Sequence]:
    for start in range(0, len(items), size):
        yield items[start:start + size]


class Dinov2Backbone:
    """DINOv2 ViT-S/14 at 224 x 224: the class token after the final norm, 384 values."""

    name, dim, size = "dinov2_vits14", 384, 224

    def __init__(self, weights: Optional[Path] = None):
        import timm
        import torch
        from timm.models import load_state_dict

        path = Path(weights) if weights is not None else fetch_dinov2_weights()
        check_weights(path, DINOV2["sha256"], DINOV2["size"])
        # The checked file, and only it, is loaded (pretrained=False: timm downloads
        # nothing), and strict loading refuses a key that does not match. The position
        # embedding of the 37 x 37 patches of 518 pixels is brought to the 16 x 16 patches of
        # 224 as DINOv2's own code does it (official_position_embedding), not as timm's
        # loader does (with antialiasing), which moved the class token by a cosine of 0.974
        # to 0.990 from the reference on NEU-DET images.
        state = load_state_dict(str(path))
        state["pos_embed"] = official_position_embedding(state["pos_embed"], self.size // 14)
        self.model = timm.create_model(DINOV2["timm_name"], pretrained=False, num_classes=0,
                                       img_size=self.size)
        self.model.load_state_dict(state, strict=True)
        self.model.eval()
        self._torch = torch

    @property
    def model_uri(self) -> str:
        return (f"{self.name}:{DINOV2['repo']}@{DINOV2['revision'][:12]}"
                f"#sha256={DINOV2['sha256'][:16]}")

    def preprocess(self, image):
        """A PIL image as the model's input: RGB (a grey channel repeated), 224 x 224 bicubic,
        normalised with the ImageNet mean and standard deviation."""
        from PIL import Image

        image = image.convert("RGB").resize((self.size, self.size), Image.BICUBIC)
        x = np.asarray(image, dtype=np.float32) / 255.0
        x = (x - np.asarray(IMAGENET_MEAN, np.float32)) / np.asarray(IMAGENET_STD, np.float32)
        return self._torch.from_numpy(x.transpose(2, 0, 1).copy())

    def embed(self, images: Sequence, batch_size: int = 32) -> np.ndarray:
        out = []
        with self._torch.inference_mode():
            for batch in _batches(list(images), batch_size):
                x = self._torch.stack([self.preprocess(im) for im in batch])
                out.append(self.model(x).numpy())
        return _l2(np.concatenate(out) if out else np.zeros((0, self.dim)))


class EfficientNetB0Backbone:
    """torchvision's ImageNet EfficientNet-B0: global average pooling, 1,280 values, with the
    weights' own transforms (``run_neu_p1p2.cnn_embeddings`` computes the same)."""

    name, dim = "efficientnet_b0", 1280

    def __init__(self):
        import torch
        import torchvision
        from torch import nn

        self._weights = torchvision.models.EfficientNet_B0_Weights.IMAGENET1K_V1
        self.model = torchvision.models.efficientnet_b0(weights=self._weights)
        self.model.classifier = nn.Identity()
        self.model.eval()
        self._transform = self._weights.transforms()
        self._torch = torch

    @property
    def model_uri(self) -> str:
        return f"{self.name}:torchvision/{os.path.basename(self._weights.url)}"

    def embed(self, images: Sequence, batch_size: int = 64) -> np.ndarray:
        out = []
        with self._torch.inference_mode():
            for batch in _batches(list(images), batch_size):
                x = self._torch.stack([self._transform(im.convert("RGB")) for im in batch])
                out.append(self.model(x).numpy())
        return _l2(np.concatenate(out) if out else np.zeros((0, self.dim)))


class FakeBackbone:
    """A stand-in with DINOv2's interface for the CI: a 16 x 16 grey thumbnail through a fixed
    random projection to 384 values. Images that differ get different embeddings; nothing
    more is claimed."""

    name, dim, model_uri = "ci_fake_backbone", 384, "ci-fake-backbone-384"

    def __init__(self, seed: int = 0):
        self._projection = np.random.default_rng(seed).normal(size=(256, self.dim))

    def embed(self, images: Sequence, batch_size: int = 64) -> np.ndarray:
        from PIL import Image

        rows = [np.asarray(im.convert("L").resize((16, 16), Image.BILINEAR), np.float64).ravel()
                / 255.0 for im in images]
        if not rows:
            return np.zeros((0, self.dim), np.float32)
        return _l2((np.vstack(rows) - 0.5) @ self._projection)
