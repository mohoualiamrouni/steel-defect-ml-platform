"""Serving: the loop's perception model (the frozen DINOv2 ViT-S/14 backbone and one registered
head) exported to ONNX, run by ONNX Runtime behind a local inference API and a batch mode.

The runtime (:mod:`.images`, :mod:`.runtime`, :mod:`.app`, :mod:`.batch`) needs ONNX Runtime,
NumPy, Pillow, FastAPI and uvicorn, and no torch: it is what the container holds. Packaging
(:mod:`.export`, :mod:`.ci_model`) needs torch, timm, onnx and onnxscript.
"""
