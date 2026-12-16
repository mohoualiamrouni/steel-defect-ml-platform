"""The perception's backbones and head without downloads: the fake backbone of the CI, the
refusal of weights whose digest differs, the head's probabilities and temperature, and its
round trip through a local MLflow registry.

The tests on the real weights run only where the files are already on the machine (the
CI downloads none): DINOv2 under STEELDEFECT_WEIGHTS_DIR, EfficientNet-B0 in torch's cache.
"""
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from steeldefect_perception import backbones
from steeldefect_perception.backbones import DINOV2, FakeBackbone
from steeldefect_perception.head import REGISTERED_MODEL, PerceptionHead, register_head

N_CLASSES = 6


def _images(n, seed=0):
    rng = np.random.default_rng(seed)
    return [Image.fromarray(rng.integers(0, 256, (200, 200), dtype=np.uint8), mode="L")
            for _ in range(n)]


def test_the_fake_backbone_has_dinov2s_interface():
    backbone = FakeBackbone()
    X = backbone.embed(_images(5))
    assert X.shape == (5, 384) and X.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(X, axis=1), 1.0, rtol=1e-6)
    np.testing.assert_array_equal(X, FakeBackbone().embed(_images(5)))   # deterministic
    assert len({tuple(np.round(x, 6)) for x in X}) == 5
    assert backbone.embed([]).shape == (0, 384)
    assert backbone.model_uri == "ci-fake-backbone-384"


def test_weights_of_another_size_or_digest_are_refused(tmp_path):
    path = tmp_path / "w.bin"
    path.write_bytes(b"not the weights")
    with pytest.raises(ValueError, match="bytes"):
        backbones.check_weights(path, DINOV2["sha256"], DINOV2["size"])
    with pytest.raises(ValueError, match="SHA-256"):
        backbones.check_weights(path, DINOV2["sha256"])
    backbones.check_weights(path, backbones.sha256_file(path), path.stat().st_size)


def test_missing_weights_are_not_downloaded_when_downloads_are_off(tmp_path):
    with pytest.raises(FileNotFoundError, match="downloads are off"):
        backbones.fetch_dinov2_weights(tmp_path, download=False)
    stale = tmp_path / f"dinov2_vits14-{DINOV2['revision'][:12]}-{DINOV2['file']}"
    stale.write_bytes(b"x" * 10)
    with pytest.raises(ValueError, match="refused"):
        backbones.fetch_dinov2_weights(tmp_path, download=False)


def test_the_weights_folder_is_outside_the_repository(monkeypatch, tmp_path):
    monkeypatch.delenv("STEELDEFECT_WEIGHTS_DIR", raising=False)
    repo = Path(__file__).resolve().parents[2]
    assert repo not in backbones.weights_dir().resolve().parents
    monkeypatch.setenv("STEELDEFECT_WEIGHTS_DIR", str(tmp_path))
    assert backbones.weights_dir() == tmp_path


def _embeddings(seed=0, n=300, dim=24, spread=1.0):
    rng = np.random.default_rng(seed)
    y = np.repeat(np.arange(N_CLASSES), n // N_CLASSES)
    X = rng.normal(size=(N_CLASSES, dim))[y] + rng.normal(scale=spread, size=(len(y), dim))
    return X / np.linalg.norm(X, axis=1, keepdims=True), y


def test_the_head_gives_every_class_a_probability():
    X, y = _embeddings()
    labeled = np.random.default_rng(0).choice(np.flatnonzero(y != 5), 50, replace=False)
    head = PerceptionHead(N_CLASSES, "ci-fake-backbone-384").fit(X[labeled], y[labeled])
    assert set(y[labeled]) == {0, 1, 2, 3, 4}               # class 5 never labeled
    probs = head.predict_proba(X[:10])
    assert probs.shape == (10, N_CLASSES) and (probs[:, 5] == 0).all()
    np.testing.assert_allclose(probs.sum(axis=1), 1.0)
    assert head.n_labeled == 50 and 0.05 <= head.temperature <= 20
    assert (head.predict(X[:10]) == probs.argmax(axis=1)).all()
    with pytest.raises(ValueError, match="outside"):
        PerceptionHead(3, "x").fit(X[:300], y[:300])
    with pytest.raises(ValueError, match="two classes"):
        PerceptionHead(N_CLASSES, "x").fit(X[:20], y[:20])           # class 0 only
    with pytest.raises(RuntimeError, match="not fitted"):
        PerceptionHead(N_CLASSES, "x").predict(X[:2])


def test_a_registered_head_comes_back_with_its_backbone(tmp_path):
    mlflow = pytest.importorskip("mlflow")
    X, y = _embeddings(1)
    head = PerceptionHead(N_CLASSES, "dinov2_vits14:test").fit(X[:60], y[:60])
    # Only the tracking URI is set, and restored after: the registry follows it. Setting
    # the registry URI, then None, left it on this test's database for the later tests.
    original = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    # An explicit artifact location: with an SQLite store, the default is ./mlruns, in the
    # working directory.
    mlflow.create_experiment("perception-test",
                             artifact_location=(tmp_path / "artifacts").as_uri())
    mlflow.set_experiment("perception-test")
    try:
        with mlflow.start_run() as run:
            uri, version = register_head(head, X[:3], weights_sha256=DINOV2["sha256"])
        assert version == 1
        loaded = mlflow.sklearn.load_model(uri)
        np.testing.assert_allclose(loaded.predict_proba(X[60:70]), head.predict_proba(X[60:70]))
        recorded = mlflow.get_run(run.info.run_id).data
        assert recorded.params["backbone_uri"] == "dinov2_vits14:test"
        assert recorded.tags["backbone_weights_sha256"] == DINOV2["sha256"]
        client = mlflow.tracking.MlflowClient()
        model = client.get_registered_model(REGISTERED_MODEL)
        assert model.aliases == {}                          # registering promotes nothing
    finally:
        mlflow.set_tracking_uri(original)


def _dinov2_file():
    path = backbones.weights_dir() / f"dinov2_vits14-{DINOV2['revision'][:12]}-{DINOV2['file']}"
    return path if path.exists() else None


@pytest.mark.skipif(_dinov2_file() is None, reason="the DINOv2 weights are not on this machine")
def test_the_real_dinov2_embeds_384_values_of_norm_one():
    backbone = backbones.Dinov2Backbone(_dinov2_file())
    X = backbone.embed(_images(3))
    assert X.shape == (3, 384) and np.isfinite(X).all()
    np.testing.assert_allclose(np.linalg.norm(X, axis=1), 1.0, rtol=1e-5)
    assert backbone.model_uri.endswith(DINOV2["sha256"][:16])
    x = backbone.preprocess(_images(1)[0])
    assert tuple(x.shape) == (3, 224, 224)


def _efficientnet_cached():
    try:
        import torch
        import torchvision
    except ImportError:
        return False
    url = torchvision.models.EfficientNet_B0_Weights.IMAGENET1K_V1.url
    return os.path.exists(os.path.join(torch.hub.get_dir(), "checkpoints", os.path.basename(url)))


@pytest.mark.skipif(not _efficientnet_cached(), reason="EfficientNet-B0 weights not cached")
def test_efficientnet_is_the_embedding_of_the_neu_script(tmp_path):
    import run_neu_p1p2 as neu

    images = _images(4, seed=3)
    paths = []
    for j, im in enumerate(images):
        paths.append(str(tmp_path / f"i{j}.png"))
        im.save(paths[-1])
    ours = backbones.EfficientNetB0Backbone().embed(images)
    np.testing.assert_allclose(ours, neu.cnn_embeddings(paths), atol=1e-6)


def test_the_position_embedding_is_resampled_as_dinov2s_own_code_does():
    import torch
    from torch.nn import functional as F

    pos = torch.randn(1, 1 + 37 * 37, 8)
    out = backbones.official_position_embedding(pos, 16)
    assert tuple(out.shape) == (1, 1 + 16 * 16, 8)
    assert torch.equal(out[:, :1], pos[:, :1])                     # the class token's, kept
    grid = pos[:, 1:].reshape(1, 37, 37, 8).permute(0, 3, 1, 2)
    expected = F.interpolate(grid, scale_factor=(16.1 / 37, 16.1 / 37), mode="bicubic",
                             antialias=False).permute(0, 2, 3, 1).reshape(1, 256, 8)
    assert torch.equal(out[:, 1:], expected)
    with_antialias = F.interpolate(grid, size=(16, 16), mode="bicubic",
                                   antialias=True).permute(0, 2, 3, 1).reshape(1, 256, 8)
    assert not torch.allclose(out[:, 1:], with_antialias)          # timm's loader differs
    assert backbones.official_position_embedding(pos, 37) is pos
    with pytest.raises(ValueError, match="square"):
        backbones.official_position_embedding(pos[:, :-1], 16)
