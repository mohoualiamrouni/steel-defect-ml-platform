"""The CI's stand-in for the served model, which downloads no weights: DINOv2 ViT-S/14's
architecture (timm) with random weights, and heads fitted on its own embeddings of generated
textures. It tests the packaging, the runtime and the container, not perception.

timm initialises that architecture so that it ignores its input: each residual branch is scaled
by a LayerScale of 1e-5 and the class token is drawn with a standard deviation of 1e-6, so the
class token after the final norm is nearly the same for every image. In the design review, six
very different inputs gave embeddings within 3.5e-5 of each other, and exports with the
attention removed or ReLU in place of GELU passed a parity tolerance of 1e-4. The stand-in
redraws these parameters (LayerScale U(0.2, 1), class token N(0, 0.02), LayerNorm weights
U(0.5, 1.5) and biases N(0, 0.1)), and :func:`check_spread` holds every use of it to embeddings
that differ between images.

The heads have a fixed temperature (:data:`TEMPERATURE`), not the cross-validated one: a head
whose probabilities are all 0 or 1 would make the comparison of probabilities vacuous, and the
tests check that some are not.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence, Tuple

import numpy as np

from steeldefect_serving import images

TIMM_NAME = "vit_small_patch14_dinov2"
CLASS_NAMES = ("stripes", "checks", "blobs", "noise", "rings", "scratches")
#: The stand-in heads' temperature.
TEMPERATURE = 4.0
#: The smallest largest-difference between the embeddings of two different images.
MIN_SPREAD = 1e-2
IMAGES_PER_CLASS = 6
#: The classes each CI head sees (indices into CLASS_NAMES): all six, two (the binary case of
#: the logistic regression), four (two unseen classes).
HEADS = {"six": (0, 1, 2, 3, 4, 5), "binary": (1, 4), "four": (0, 2, 3, 5)}


def stand_in_uri(seed: int = 0) -> str:
    return f"ci-vits14-random-weights-s{seed}"


def stand_in_backbone(seed: int = 0):
    """timm's ViT-S/14 (DINOv2's architecture, 224 x 224, the class token after the final norm)
    with random weights, the LayerScales, class token and LayerNorms redrawn."""
    import timm
    import torch

    torch.manual_seed(seed)                       # timm's initialisation draws from it
    model = timm.create_model(TIMM_NAME, pretrained=False, num_classes=0,
                              img_size=images.SIZE)
    generator = torch.Generator().manual_seed(seed + 1)

    def draw(tensor, kind, a, b):
        fresh = torch.empty_like(tensor)
        (fresh.uniform_ if kind == "uniform" else fresh.normal_)(a, b, generator=generator)
        tensor.copy_(fresh)

    with torch.no_grad():
        for block in model.blocks:
            for scale in (block.ls1, block.ls2):
                draw(scale.gamma, "uniform", 0.2, 1.0)
        draw(model.cls_token, "normal", 0.0, 0.02)
        for module in model.modules():
            if isinstance(module, torch.nn.LayerNorm):
                draw(module.weight, "uniform", 0.5, 1.5)
                draw(module.bias, "normal", 0.0, 0.1)
    return model.eval()


def textures(per_class: int = IMAGES_PER_CLASS, seed: int = 0, size: int = 200) -> Tuple[list, np.ndarray]:
    """Grey textures of the six kinds of :data:`CLASS_NAMES`, ``per_class`` of each, as PIL
    images, and their labels."""
    from PIL import Image

    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size] / size
    out, labels = [], []
    for k in range(len(CLASS_NAMES)):
        for _ in range(per_class):
            angle, freq = rng.uniform(0, np.pi), rng.uniform(4, 14)
            u = np.cos(angle) * xx + np.sin(angle) * yy
            if k == 0:
                field = np.sin(2 * np.pi * freq * u)
            elif k == 1:
                v = -np.sin(angle) * xx + np.cos(angle) * yy
                field = np.sign(np.sin(2 * np.pi * freq * u) * np.sin(2 * np.pi * freq * v))
            elif k == 2:
                field = np.zeros((size, size))
                for _ in range(rng.integers(4, 9)):
                    cy, cx, r = rng.uniform(0, 1), rng.uniform(0, 1), rng.uniform(0.04, 0.15)
                    field += np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * r * r))
                field = 2 * field / max(field.max(), 1e-9) - 1
            elif k == 3:
                field = rng.normal(0, 1, (size, size))
            elif k == 4:
                cy, cx = rng.uniform(0.2, 0.8, 2)
                field = np.sin(2 * np.pi * freq * np.hypot(yy - cy, xx - cx))
            else:
                field = np.zeros((size, size))
                for _ in range(rng.integers(3, 7)):
                    a, c = rng.uniform(0, np.pi), rng.uniform(0.1, 0.9)
                    distance = np.abs(np.cos(a) * xx + np.sin(a) * yy - c)
                    field += np.exp(-(distance / 0.004) ** 2)
                field = 2 * np.clip(field, 0, 1) - 1
            noisy = 128 + 80 * field + rng.normal(0, 12, (size, size))
            out.append(Image.fromarray(np.clip(noisy, 0, 255).astype(np.uint8)))
            labels.append(k)
    return out, np.asarray(labels)


def check_spread(embeddings: np.ndarray, labels=None, minimum: float = MIN_SPREAD) -> float:
    """The smallest, over pairs of images of different kinds (of different ``labels``, or of
    different rows without labels), of the largest absolute difference of their embeddings;
    refused below ``minimum``: the backbone ignores its input.

    Two textures of one kind may be close (two scratch images were within 3e-3 of each other);
    textures of different kinds were at least 2.5e-2 apart and 0.19 at the median, where timm's
    own initialisation keeps every pair within 5e-5."""
    e = np.asarray(embeddings, np.float64)
    kinds = np.arange(len(e)) if labels is None else np.asarray(labels)
    pairs = [(i, j) for i in range(len(e)) for j in range(i + 1, len(e)) if kinds[i] != kinds[j]]
    if not pairs:
        raise ValueError("at least two images of different kinds are needed")
    spread = min(float(np.abs(e[i] - e[j]).max()) for i, j in pairs)
    if spread < minimum:
        raise ValueError(f"two images of different kinds have embeddings within {spread:.2e} "
                         f"of each other: the backbone ignores its input")
    return spread


def fit_head(embeddings: np.ndarray, labels: np.ndarray, backbone_uri: str,
             seen: Sequence[int] = HEADS["six"], temperature: float = TEMPERATURE):
    """A ``PerceptionHead`` over the six classes fitted on the rows whose label is in ``seen``,
    its temperature set to ``temperature``."""
    from steeldefect_perception.head import PerceptionHead

    keep = np.isin(labels, list(seen))
    head = PerceptionHead(len(CLASS_NAMES), backbone_uri).fit(embeddings[keep], labels[keep])
    head.temperature = float(temperature)
    return head


def package_ci(folder, seed: int = 0, heads: str = "six", config=None):
    """The stand-in and a CI head, packaged in ``folder``; returns the :class:`ServedModel`."""
    from steeldefect_platform.obt_schema import SOURCE_SYNTHETIC
    from steeldefect_serving import export

    model = stand_in_backbone(seed)
    pictures, labels = textures(seed=seed)
    batch = np.stack([images.preprocess(p) for p in pictures])
    embeddings = export.torch_embeddings(model, batch)
    check_spread(embeddings, labels)
    uri = stand_in_uri(seed)
    head = fit_head(embeddings, labels, uri, HEADS[heads])
    card = ("# CI stand-in model\n\nDINOv2 ViT-S/14's architecture with random weights (no "
            "pretrained weights), and a head fitted on its embeddings of generated textures. It "
            "tests the packaging, the runtime and the container; it recognises nothing.\n")
    return export.package(
        Path(folder), model, uri, head, CLASS_NAMES,
        backbone_info={"weights": None, "architecture": f"timm {TIMM_NAME}, random weights "
                       f"redrawn by steeldefect_serving.ci_model (seed {seed})"},
        head_info={"source": f"steeldefect_serving.ci_model, classes {list(HEADS[heads])} seen",
                   "registered_model": None, "version": None},
        source_version=SOURCE_SYNTHETIC, card=card, config=config)
