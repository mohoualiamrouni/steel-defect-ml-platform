"""H5 on the public NEU-DET dataset: frozen DINOv2 ViT-S/14 against frozen ImageNet
EfficientNet-B0, the same head, 50 labels: the protocol pre-registered in
``docs/protocols/h5-perception.md`` (committed before any result).

    python experiments/neu/run_perception_neu.py [--neu-root FOLDER] [--recompute-features]

Writes ``results/neu/outputs_perception_neu_summary.json`` (tracked): the primary comparison and its
interval, the McNemar counts, the calibration of each head, the extraction time, the
images' fingerprint, the weights' digests and the environment. The embeddings are cached
with their record, as ``experiments/neu/run_neu_p1p2.py`` caches its own (the EfficientNet-B0 cache is the
same file): ``steeldefect_perception/outputs/neu_dinov2_vits14.npy``.

The embeddings and the analysis run with the numerical libraries on one thread, as the
other NEU-DET numbers; the extraction is timed again with the machine's default number of
threads, which the 10-minute budget is about.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from importlib import metadata

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, HERE)

import run_neu_p1p2 as neu  # noqa: E402
from steeldefect_perception import protocol  # noqa: E402
from steeldefect_perception.backbones import DINOV2, Dinov2Backbone  # noqa: E402

OUT = os.path.join(HERE, "steeldefect_perception", "outputs")
SUMMARY = os.path.join(HERE, "results/neu/outputs_perception_neu_summary.json")
SRC = "neu-det-v1"
PRIMARY = ("dinov2_vits14", "efficientnet_b0")


def _images(paths):
    from PIL import Image

    out = []
    for p in paths:
        with Image.open(p) as im:
            out.append(im.copy())
    return out


def dinov2_embeddings(paths, backbone=None):
    backbone = backbone or Dinov2Backbone()
    return backbone.embed(_images(paths))


def timed_extraction(paths, reference: np.ndarray):
    """The extraction of all the images with the default number of threads: its wall-clock
    time, and how far its embeddings are from the one-thread ones."""
    import torch

    backbone = Dinov2Backbone()
    images = _images(paths)
    start = time.perf_counter()
    X = backbone.embed(images)
    seconds = time.perf_counter() - start
    return {"seconds": round(seconds, 1), "images": len(paths),
            "torch_threads": torch.get_num_threads(), "budget_seconds": 600,
            "within_budget": seconds < 600,
            "max_abs_difference_from_one_thread": float(np.max(np.abs(X - reference)))}


def main(argv=None):
    parser = argparse.ArgumentParser(description="H5: DINOv2 against EfficientNet-B0 on NEU-DET.")
    parser.add_argument("--neu-root", default=neu.NEU_ROOT,
                        help="folder that holds the six NEU-DET class folders")
    parser.add_argument("--recompute-features", action="store_true",
                        help="compute the embeddings again instead of reading their caches")
    args = parser.parse_args(argv)
    import torch

    os.makedirs(OUT, exist_ok=True)
    classes, paths, y = neu.list_data(args.neu_root)
    print(f"NEU-DET: {len(paths)} images, {len(classes)} classes {classes}")
    images = {"count": len(paths), "sha256": neu.images_fingerprint(args.neu_root, paths)}
    threads = torch.get_num_threads()
    with neu.one_thread():
        torch.set_num_threads(1)
        try:
            X_dino, dino_origin = neu.cached(
                os.path.join(OUT, "neu_dinov2_vits14.npy"), lambda: dinov2_embeddings(paths),
                images, args.recompute_features,
                lambda: {"weights": f"{DINOV2['repo']}@{DINOV2['revision']}/{DINOV2['file']}",
                         "weights_sha256": DINOV2["sha256"]})
            X_eff, eff_origin = neu.cached(
                os.path.join(neu.DC_OUT, "neu_cnn.npy"), lambda: neu.cnn_embeddings(paths),
                images, args.recompute_features, lambda: {"weights": neu.cnn_weights()})
            split = protocol.neu_split(y)
            draws = protocol.labeled_draws(split["pool"])
            result = protocol.evaluate({PRIMARY[0]: X_dino, PRIMARY[1]: X_eff}, y, split, draws,
                                       n_classes=len(classes), primary=PRIMARY)
            env = neu.environment()
        finally:
            torch.set_num_threads(threads)
    env["packages"]["timm"] = metadata.version("timm")
    timing = timed_extraction(paths, X_dino)

    primary = result["primary"]
    summary = {
        "source_version": SRC, "dataset": "NEU-DET (public)", "classes": classes,
        "protocol": "docs/protocols/h5-perception.md",
        "hypothesis": "H5: frozen DINOv2 ViT-S/14 beats frozen ImageNet EfficientNet-B0, "
                      "same head, 50 labels",
        "split": {name: len(idx) for name, idx in split.items()},
        "n_labeled": protocol.N_LABELED, "n_sets": len(draws),
        "primary": {k: v for k, v in primary.items() if k != "per_set"}
        | {"per_set": [round(v, 6) for v in primary["per_set"]]},
        "per_embedding": result["per_embedding"],
        "mcnemar": {k: v for k, v in result["mcnemar"].items() if k != "per_set"},
        "extraction": timing,
        "embeddings": {PRIMARY[0]: dino_origin, PRIMARY[1]: eff_origin},
        "images": images, "environment": env,
    }
    neu._write_json(SUMMARY, summary)
    verdict = "holds" if primary["passed"] else "does not hold"
    print(f"\nH5 {verdict}: mean macro-F1 difference {primary['estimate']:+.4f} "
          f"(95% interval {primary['ci_low']:+.4f} to {primary['ci_high']:+.4f}); "
          f"DINOv2 {result['per_embedding'][PRIMARY[0]]['macro_f1_mean']:.4f}, "
          f"EfficientNet-B0 {result['per_embedding'][PRIMARY[1]]['macro_f1_mean']:.4f}")
    print(f"extraction of {timing['images']} images: {timing['seconds']} s on "
          f"{timing['torch_threads']} threads")
    return summary


if __name__ == "__main__":
    main()
