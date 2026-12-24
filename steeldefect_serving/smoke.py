"""Checks of a running service, as the CI's job ``docker`` runs them against the container
(and the tests against a local server), with the standard library only:

- ``/health`` answers, with the model's id and a passed reference check (and, when asked, the
  number of intra-op threads, which a container started with ``--cpus 2`` must give as 2);
- ``/model`` holds no local path;
- the package's reference images, posted, get the probabilities stored when the model was
  packaged (computed with PyTorch), within the runtime's tolerance;
- the refusals: a text file (415), 33 files (400), a file over the limit (413), no file (422),
  and no interactive documentation (404).

:func:`check_freeze` compares an environment's ``pip freeze`` with requirements-lock.txt.
"""
from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

from steeldefect_serving.runtime import MANIFEST, MARGIN, PROBABILITY_TOLERANCE, top_two_margin

#: A home directory in text (the repository's hygiene test uses the same pattern).
HOME_PATH = re.compile(r"(?i:\b[a-z]:[\\/]+users[\\/]+)[^\\/\s\"'<>{}$%]+"
                       r"|(?<![\w.])/(?:home|Users)/[^/\s\"'<>{}$%]+/")


class SmokeFailed(AssertionError):
    """The service does not behave as it should."""


def _request(url: str, data: Optional[bytes] = None, headers: Optional[dict] = None,
             timeout: float = 60) -> Tuple[int, dict]:
    request = urllib.request.Request(url, data=data, headers=headers or {},
                                     method="POST" if data is not None else "GET")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            status, body = response.status, response.read()
    except urllib.error.HTTPError as error:
        status, body = error.code, error.read()
    try:
        return status, json.loads(body or b"null")
    except ValueError:
        return status, {"raw": body[:200].decode("utf-8", "replace")}


def multipart(files: Sequence[Tuple[str, bytes]], field: str = "files") -> Tuple[bytes, dict]:
    """A multipart/form-data body of ``files`` (name, content) in the field ``field``."""
    boundary = uuid.uuid4().hex
    parts = []
    for name, content in files:
        parts.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{field}\"; "
                     f"filename=\"{name}\"\r\nContent-Type: application/octet-stream\r\n\r\n"
                     .encode("utf-8") + content + b"\r\n")
    body = b"".join(parts) + f"--{boundary}--\r\n".encode("ascii")
    return body, {"Content-Type": f"multipart/form-data; boundary={boundary}"}


def post_files(base_url: str, files: Sequence[Tuple[str, bytes]], field: str = "files"):
    body, headers = multipart(files, field)
    return _request(base_url.rstrip("/") + "/predict", body, headers)


def wait_healthy(base_url: str, timeout: float = 180) -> dict:
    """``/health`` once it answers 200, polled every second up to ``timeout`` seconds."""
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        try:
            status, body = _request(base_url.rstrip("/") + "/health", timeout=5)
            if status == 200:
                return body
            last = f"status {status}"
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as exc:
            last = f"{type(exc).__name__}"
        time.sleep(1)
    raise SmokeFailed(f"{base_url}/health did not answer 200 within {timeout} s ({last})")


def _expect(condition: bool, message: str) -> None:
    if not condition:
        raise SmokeFailed(message)


def check_service(base_url: str, model_dir, threads: Optional[int] = None,
                  timeout: float = 180) -> dict:
    """Every check of the module docstring; a summary of what was measured."""
    model_dir = Path(model_dir)
    manifest = json.loads((model_dir / MANIFEST).read_text(encoding="utf-8"))
    base = base_url.rstrip("/")
    health = wait_healthy(base, timeout)
    _expect(health.get("model_id") == manifest["model_id"],
            f"/health serves {health.get('model_id')}, the folder holds {manifest['model_id']}")
    _expect(bool(health.get("reference_check", {}).get("passed")),
            f"reference check: {health.get('reference_check')}")
    if threads is not None:
        _expect(health["session"]["intra_op_threads"] == threads,
                f"{health['session']['intra_op_threads']} intra-op threads, not {threads}")
    status, described = _request(base + "/model")
    _expect(status == 200, f"/model answered {status}")
    found = HOME_PATH.findall(json.dumps(described))
    _expect(not found, f"/model shows local paths: {found[:3]}")

    stored = json.loads((model_dir / manifest["references"]["file"]).read_bytes())
    files = [(Path(item["file"]).name, (model_dir / item["file"]).read_bytes())
             for item in stored["images"]]
    status, answer = post_files(base, files)
    _expect(status == 200, f"/predict answered {status}: {answer}")
    _expect(answer["model_id"] == manifest["model_id"], "the answer names another model")
    _expect(answer["classes_seen"] == manifest["classes_seen"], "classes_seen differ")
    names = answer["classes"]
    got = np.asarray([[p["probabilities"][n] for n in names] for p in answer["predictions"]])
    want = np.asarray([item["probabilities"] for item in stored["images"]], np.float64)
    _expect([p["index"] for p in answer["predictions"]] == list(range(len(files))),
            "the predictions are not in the order of the files")
    difference = float(np.abs(got - want).max())
    _expect(difference < PROBABILITY_TOLERANCE,
            f"reference probabilities differ by {difference:.2e} from the packaged ones")
    decided = top_two_margin(want) > MARGIN
    _expect(bool((got.argmax(1) == want.argmax(1))[decided].all()),
            "a reference image changed class")

    refusals = {}
    for label, payload, expected in (
            ("text file", [("notes.txt", b"not an image at all")], 415),
            ("33 files", [(f"{k}.bmp", files[0][1]) for k in range(33)], 400),
            ("oversized file", [("big.png", b"\0" * ((1 << 20) + 1))], 413)):
        status, _ = post_files(base, payload)
        refusals[label] = status
        _expect(status == expected, f"{label}: status {status}, not {expected}")
    status, _ = _request(base + "/predict", b"{}", {"Content-Type": "application/json"})
    refusals["no file"] = status
    _expect(status == 422, f"no file: status {status}, not 422")
    status, _ = _request(base + "/docs")
    refusals["/docs"] = status
    _expect(status == 404, f"/docs: status {status}, not 404")
    return {"model_id": manifest["model_id"], "session": health["session"],
            "reference_check": health["reference_check"],
            "posted_references_max_abs_probability": difference, "refusals": refusals}


def _pins(text: str) -> dict:
    out = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, sep, version = line.partition("==")
        if not sep:
            raise ValueError(f"not a name==version line: {line!r}")
        out[re.sub(r"[-_.]+", "-", name).lower()] = version.split("+")[0]
    return out


def check_freeze(freeze_text: str, lock_text: str) -> List[str]:
    """The packages of ``pip freeze`` that requirements-lock.txt does not hold at the same
    version (an empty list: the environment is a subset of the lock)."""
    installed, locked = _pins(freeze_text), _pins(lock_text)
    return [f"{name}=={version} (lock: {locked.get(name)})"
            for name, version in sorted(installed.items()) if locked.get(name) != version]
