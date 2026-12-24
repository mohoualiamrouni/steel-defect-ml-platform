"""The local inference API (FastAPI).

    python -m steeldefect_serving serve --model DIR          # http://127.0.0.1:8000

- ``GET /health``: ``{"status": "ok", "model_id", "reference_check", "session", ...}``; the app
  exists only once the model folder passed its checks, the reference images included.
- ``GET /model``: ``model.json`` (no local path), the session configuration, the reference check.
- ``POST /predict``: multipart, field ``files``: 1 to :data:`MAX_FILES` BMP, PNG or JPEG images
  of at most :data:`MAX_FILE_BYTES` each. The answer holds the model's id, the class names and
  which classes the head's labels showed (``classes_seen``: a probability of 0 for an unseen
  class means that it cannot be predicted), and per image, in the order sent, the class of
  highest probability, that probability and every class's probability.

Status codes: 400 for more than :data:`MAX_FILES` files or for a field that is not a file (the
form parser); 413 for a body over :data:`MAX_BODY_BYTES` (refused while it streams), a file over
:data:`MAX_FILE_BYTES` or an image of too many pixels; 415 for a file that is not a one-frame
8-bit BMP, PNG or JPEG; 422 for a request without files; 503 when ``concurrency + queue``
requests are already being scored or waiting (``/health`` is never refused for that). A refused
image refuses the request, and the answer names its position.

Starlette keeps an uploaded file in memory up to 1 MiB (:data:`MAX_FILE_BYTES`) and spools a
larger one to a temporary file before the handler can refuse it; the temporary file is deleted
with the request. The container runs with ``--tmpfs /tmp``, in memory. No image or file name is
written to a log: each request logs one JSON line (its id, status, number of files, times and
the model's id).

Concurrency: one model per process and a semaphore of ``concurrency`` requests scored at a time
(decoding, preprocessing and inference), with at most ``queue`` more waiting; with the default of
1, a request has every intra-op thread. The endpoint runs in the server's thread pool, so
``/health`` answers while images are scored. The interactive documentation (``/docs``, which
loads its scripts from a CDN) is off.
"""
from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from typing import List

import numpy as np
import python_multipart
from fastapi import FastAPI, File, HTTPException, Request, UploadFile

from steeldefect_serving import images
from steeldefect_serving.runtime import ServedModel

MAX_FILES = 32
MAX_FILE_BYTES = 1 << 20
#: The files and the multipart overhead (boundaries and part headers).
MAX_BODY_BYTES = MAX_FILES * MAX_FILE_BYTES + (64 << 10)
#: A file name is echoed back truncated to this many characters, and never logged.
FILENAME_CHARS = 100
LOGGER = "steeldefect_serving"


def log_event(event: dict) -> None:
    """One JSON line on this package's logger."""
    logging.getLogger(LOGGER).info(json.dumps(event, sort_keys=True))


def create_app(model: ServedModel, concurrency: int = 1, queue: int = 8) -> FastAPI:
    """The API over a loaded :class:`ServedModel`: ``concurrency`` requests scored at a time,
    ``queue`` more waiting, a 503 beyond."""
    if concurrency < 1 or queue < 0:
        raise ValueError("concurrency must be at least 1 and queue at least 0")
    app = FastAPI(title="steeldefect serving", docs_url=None, redoc_url=None, openapi_url=None,
                  max_body_size=MAX_BODY_BYTES,
                  form_limits={"max_files": MAX_FILES, "max_fields": 0})
    gate = threading.BoundedSemaphore(concurrency)
    in_flight, counting = [0], threading.Lock()
    versions = {"python-multipart": python_multipart.__version__}

    @app.middleware("http")
    async def access_log(request: Request, call_next):
        request.state.request_id = uuid.uuid4().hex[:16]
        request.state.n_files, request.state.timing = None, {}
        started = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            response.headers["X-Request-ID"] = request.state.request_id
            return response
        finally:
            log_event({"request_id": request.state.request_id, "method": request.method,
                  "path": request.url.path, "status": status, "files": request.state.n_files,
                  "ms": round(1000 * (time.perf_counter() - started), 2),
                  **{f"{k}_ms": v for k, v in request.state.timing.items()},
                  "model_id": model.model_id})

    @app.get("/health")
    async def health():
        return {"status": "ok", "model_id": model.model_id,
                "reference_check": model.reference_check, "session": model.config.as_dict(),
                "concurrency": concurrency, "queue": queue}

    @app.get("/model")
    async def describe():
        return {**model.describe(), "concurrency": concurrency, "queue": queue, "api": {
            "max_files": MAX_FILES, "max_file_bytes": MAX_FILE_BYTES,
            "max_body_bytes": MAX_BODY_BYTES, "max_pixels": images.MAX_PIXELS,
            "formats": list(images.FORMATS), "versions": versions}}

    @app.post("/predict")
    def predict(request: Request, files: List[UploadFile] = File(...)):
        # More than MAX_FILES files, or a field that is not a file, never get here: the form
        # parser refuses them (400) before it reads further.
        request.state.n_files = len(files)
        with counting:
            if in_flight[0] >= concurrency + queue:
                raise HTTPException(503, f"{in_flight[0]} requests in flight: try again",
                                    headers={"Retry-After": "1"})
            in_flight[0] += 1
        try:
            return score(request, files)
        finally:
            with counting:
                in_flight[0] -= 1

    def score(request: Request, files: List[UploadFile]) -> dict:
        contents = []
        for index, upload in enumerate(files):
            data = upload.file.read(MAX_FILE_BYTES + 1)
            if len(data) > MAX_FILE_BYTES:
                raise HTTPException(413, {"file_index": index,
                                          "reason": f"more than {MAX_FILE_BYTES} bytes"})
            contents.append(data)
        with gate:
            started = time.perf_counter()
            batch = []
            for index, data in enumerate(contents):
                try:
                    batch.append(images.load(data))
                except images.ImageRefused as refused:
                    raise HTTPException(refused.status, {"file_index": index,
                                                         "reason": refused.reason}) from None
            decoded = time.perf_counter()
            _, probabilities = model.predict_arrays(np.stack(batch))
            scored = time.perf_counter()
        timing = {"decode": round(1000 * (decoded - started), 2),
                  "inference": round(1000 * (scored - decoded), 2)}
        request.state.timing = timing
        out = []
        for index, (upload, record) in enumerate(zip(files, model.predictions(probabilities))):
            out.append({"index": index, "filename": (upload.filename or "")[:FILENAME_CHARS],
                        **record})
        return {"model_id": model.model_id,
                "model": {"name": model.manifest["head"].get("registered_model"),
                          "version": model.manifest["head"].get("version"),
                          "backbone": model.manifest["backbone"]["uri"]},
                "classes": model.class_names, "classes_seen": model.classes_seen,
                "predictions": out, "timing_ms": timing}

    return app


def configure_logging(level: int = logging.INFO) -> None:
    """One JSON object per line on standard error, for this package's logger only."""
    logger = logging.getLogger(LOGGER)
    if not any(getattr(h, "_steeldefect", False) for h in logger.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(message)s"))
        handler._steeldefect = True
        logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
