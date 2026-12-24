"""The API through FastAPI's test client: answers, limits, status codes and the access log."""
import io
import json
import logging

import numpy as np
import pytest

from steeldefect_serving import app as app_module
from steeldefect_serving import images
from steeldefect_serving.tests.helpers import colour, encode, grey, textures_encoded


@pytest.fixture(scope="module")
def client(ci_model_loaded):
    from fastapi.testclient import TestClient

    return TestClient(app_module.create_app(ci_model_loaded))


def _files(items):
    return [("files", (name, data, "application/octet-stream")) for name, data in items]


def test_health_and_model(client, ci_model_loaded):
    health = client.get("/health")
    assert health.status_code == 200 and health.headers["X-Request-ID"]
    body = health.json()
    assert body["status"] == "ok" and body["model_id"] == ci_model_loaded.model_id
    assert body["reference_check"]["passed"] and body["concurrency"] == 1
    assert body["session"]["allow_spinning"] is False
    described = client.get("/model").json()
    assert described["model_id"] == ci_model_loaded.model_id
    assert described["api"]["max_files"] == app_module.MAX_FILES
    assert described["api"]["versions"]["python-multipart"]
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert client.get(path).status_code == 404


def test_predict_answers_in_the_order_sent(client, ci_model_loaded):
    encoded = textures_encoded(seed=11, per_class=1)[:3]
    long_name = "x" * 150 + ".png"
    names = ["a.png", long_name, "c.png"]
    response = client.post("/predict", files=_files(zip(names, [d for d, _ in encoded])))
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["model_id"] == ci_model_loaded.model_id
    assert body["classes"] == ci_model_loaded.class_names
    assert body["classes_seen"] == [True] * 6
    assert [p["index"] for p in body["predictions"]] == [0, 1, 2]
    assert body["predictions"][1]["filename"] == long_name[:app_module.FILENAME_CHARS]
    batch = np.stack([images.load(d) for d, _ in encoded])
    _, want = ci_model_loaded.predict_arrays(batch)
    for record, row in zip(body["predictions"], want):
        got = np.array([record["probabilities"][n] for n in body["classes"]])
        assert np.allclose(got, row, rtol=0, atol=1e-12)
        assert record["class"] == body["classes"][int(np.argmax(row))]
        assert abs(sum(record["probabilities"].values()) - 1) < 1e-9
    assert set(body["timing_ms"]) == {"decode", "inference"}


@pytest.mark.parametrize("label, files, status", [
    ("text file", [("notes.txt", b"no image here")], 415),
    ("16-bit png", [("deep.png", encode(grey().astype(np.uint16) * 257, "I;16", "PNG"))], 415),
    ("oversized file", [("big.png", b"\0" * (app_module.MAX_FILE_BYTES + 1))], 413),
    ("33 files", [(f"{k}.bmp", encode(grey(seed=k), "L", "BMP")) for k in range(33)], 400),
])
def test_refusals(client, label, files, status):
    response = client.post("/predict", files=_files(files))
    assert response.status_code == status, (label, response.text)


def test_a_refused_image_names_its_position(client):
    good = encode(grey(), "L", "PNG")
    response = client.post("/predict", files=_files([("a.png", good), ("b.png", good),
                                                     ("c.txt", b"text")]))
    assert response.status_code == 415
    assert response.json()["detail"]["file_index"] == 2


def test_too_many_pixels(client):
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("L", (2100, 2100), 0).save(buffer, format="PNG")
    assert len(buffer.getvalue()) < app_module.MAX_FILE_BYTES
    response = client.post("/predict", files=_files([("wide.png", buffer.getvalue())]))
    assert response.status_code == 413 and "pixels" in response.text


def test_a_request_without_files(client):
    assert client.post("/predict", json={}).status_code == 422
    assert client.post("/predict", data={"note": "x"}).status_code == 400   # max_fields 0


def test_the_body_limit(ci_model_loaded, monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.setattr(app_module, "MAX_BODY_BYTES", 50_000)
    small = TestClient(app_module.create_app(ci_model_loaded))
    data = encode(colour(200, 200), "RGB", "BMP")                       # 120 KB
    response = small.post("/predict", files=_files([("big.bmp", data)]))
    assert response.status_code == 413                        # from the Content-Length

    def chunks():                                             # no Content-Length: chunked
        yield b"--b\r\nContent-Disposition: form-data; name=\"files\"; filename=\"x.bmp\"\r\n"
        yield b"Content-Type: application/octet-stream\r\n\r\n"
        for _ in range(10):
            yield b"\0" * 10_000
        yield b"\r\n--b--\r\n"

    response = small.post("/predict", content=chunks(),
                          headers={"Content-Type": "multipart/form-data; boundary=b"})
    assert response.status_code == 413                        # while the body streams


def test_overload_gets_503_and_health_still_answers(ci_model_loaded):
    import threading

    from fastapi.testclient import TestClient

    class Slow:
        """The CI model, its inference held until released."""

        def __init__(self, inner):
            self.inner, self.entered, self.release = inner, threading.Event(), threading.Event()

        def __getattr__(self, name):
            return getattr(self.inner, name)

        def predict_arrays(self, batch):
            self.entered.set()
            self.release.wait(timeout=30)
            return self.inner.predict_arrays(batch)

    slow = Slow(ci_model_loaded)
    client = TestClient(app_module.create_app(slow, concurrency=1, queue=0))
    image = encode(grey(), "L", "PNG")
    first = {}
    worker = threading.Thread(target=lambda: first.setdefault(
        "response", client.post("/predict", files=_files([("a.png", image)]))))
    worker.start()
    assert slow.entered.wait(timeout=30)
    busy = client.post("/predict", files=_files([("b.png", image)]))
    assert busy.status_code == 503 and busy.headers["Retry-After"] == "1"
    assert client.get("/health").status_code == 200
    slow.release.set()
    worker.join(timeout=30)
    assert first["response"].status_code == 200
    assert client.post("/predict", files=_files([("c.png", image)])).status_code == 200


def test_every_request_logs_one_json_line_without_file_names(client, caplog):
    secret = "operator-name-in-file.png"
    with caplog.at_level(logging.INFO, logger=app_module.LOGGER):
        client.post("/predict", files=_files([(secret, encode(grey(), "L", "PNG"))]))
        client.post("/predict", files=_files([(secret, b"text")]))
    lines = [json.loads(r.getMessage()) for r in caplog.records if r.name == app_module.LOGGER]
    assert [line["status"] for line in lines] == [200, 415]
    assert all(line["files"] == 1 and line["path"] == "/predict" and line["model_id"]
               for line in lines)
    assert "decode_ms" in lines[0] and "inference_ms" in lines[0]
    assert secret not in caplog.text


def test_concurrency_must_be_positive(ci_model_loaded):
    with pytest.raises(ValueError):
        app_module.create_app(ci_model_loaded, concurrency=0)
    with pytest.raises(ValueError):
        app_module.create_app(ci_model_loaded, queue=-1)


def test_rgb_and_alpha_uploads_are_scored(client):
    files = [("rgb.jpg", encode(colour(), "RGB", "JPEG")),
             ("rgba.png", encode(colour(64, 96, 4), "RGBA", "PNG"))]
    response = client.post("/predict", files=_files(files))
    assert response.status_code == 200 and len(response.json()["predictions"]) == 2
