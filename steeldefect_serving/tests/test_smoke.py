"""The container's checks against a real uvicorn server on this machine, and the comparison of a
``pip freeze`` with the lock."""
import json
import socket
import threading
import time

import pytest

from steeldefect_serving import smoke
from steeldefect_serving.app import create_app
from steeldefect_serving.tests.helpers import copy_model


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def server(ci_model_loaded):
    import uvicorn

    port = _free_port()
    config = uvicorn.Config(create_app(ci_model_loaded), host="127.0.0.1", port=port,
                            log_level="warning", access_log=False, limit_concurrency=8)
    instance = uvicorn.Server(config)
    thread = threading.Thread(target=instance.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 30
    while not instance.started and time.monotonic() < deadline:
        time.sleep(0.05)
    assert instance.started, "uvicorn did not start"
    yield f"http://127.0.0.1:{port}"
    instance.should_exit = True
    thread.join(timeout=10)


def test_check_service_passes_on_the_right_model(server, ci_folder):
    summary = smoke.check_service(server, ci_folder, threads=2, timeout=30)
    assert summary["refusals"] == {"text file": 415, "33 files": 400, "oversized file": 413,
                                   "no file": 422, "/docs": 404}
    # The stored probabilities are PyTorch's; the server computes with ONNX Runtime.
    assert summary["posted_references_max_abs_probability"] < 1e-5


def test_check_service_fails_on_another_model_or_thread_count(server, ci_folder, tmp_path):
    with pytest.raises(smoke.SmokeFailed, match="intra-op threads"):
        smoke.check_service(server, ci_folder, threads=3, timeout=30)
    other = copy_model(ci_folder, tmp_path / "other")
    manifest = json.loads((other / "model.json").read_text(encoding="utf-8"))
    (other / "model.json").write_text(json.dumps({**manifest, "model_id": "f" * 16}),
                                      encoding="utf-8")
    with pytest.raises(smoke.SmokeFailed, match="serves"):
        smoke.check_service(server, other, timeout=30)


def test_check_service_compares_the_posted_probabilities(server, ci_folder, tmp_path):
    other = copy_model(ci_folder, tmp_path / "shifted")
    path = other / "references" / "references.json"
    stored = json.loads(path.read_bytes())
    first = stored["images"][0]["probabilities"]
    k = max(range(len(first)), key=first.__getitem__)
    first[k] -= 0.01
    path.write_text(json.dumps(stored), encoding="utf-8")
    with pytest.raises(smoke.SmokeFailed, match="reference probabilities"):
        smoke.check_service(server, other, timeout=30)


def test_wait_healthy_gives_up():
    with pytest.raises(smoke.SmokeFailed, match="did not answer"):
        smoke.wait_healthy(f"http://127.0.0.1:{_free_port()}", timeout=1.5)


def test_multipart_body():
    body, headers = smoke.multipart([("a.png", b"\x89PNG"), ("b.txt", b"text")])
    boundary = headers["Content-Type"].split("boundary=")[1]
    assert body.count(f"--{boundary}".encode()) == 3 and body.endswith(f"--{boundary}--\r\n"
                                                                         .encode())
    assert b'name="files"; filename="b.txt"' in body


def test_check_freeze():
    lock = "# header\nnumpy==2.5.5\nPillow==13.0.0\nonnxruntime==1.32.0\n"
    assert smoke.check_freeze("numpy==2.5.5\npillow==13.0.0\n", lock) == []
    assert smoke.check_freeze("numpy==2.5.4\n", lock) == ["numpy==2.5.4 (lock: 2.5.5)"]
    assert smoke.check_freeze("fastapi==0.168.0\n", lock) == ["fastapi==0.168.0 (lock: None)"]
    assert smoke.check_freeze("onnx_runtime==1.32.0\n", lock) == ["onnx-runtime==1.32.0 "
                                                                 "(lock: None)"]
    with pytest.raises(ValueError):
        smoke.check_freeze("numpy @ file:///tmp/numpy.whl\n", lock)
