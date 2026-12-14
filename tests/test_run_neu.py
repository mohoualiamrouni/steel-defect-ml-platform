"""The NEU-DET script on generated images: its Otsu masks, its feature caches, the record
of the environment that it writes next to the numbers, and the protocol it runs.

The NEU-DET images are not redistributed, so nothing here reads them: the published
numbers themselves are checked by running the script on the real images.
"""
import functools
import hashlib
import inspect
import json
import os
import platform
import sysconfig

import cv2
import numpy as np
import pandas as pd
import pytest
from PIL import Image
from threadpoolctl import threadpool_info

import run_neu_p1p2 as neu
from defect_clustering.analysis import group_analysis
from defect_clustering.features.segmentation_features import feature_names
from steeldefect_active_learning.active_learning import budget_curve

IMAGES = {"count": 3, "sha256": "a" * 64}


def _blob(background, blob, height=10, width=16):
    """A 64 x 64 grey image: one rectangle of grey level ``blob`` on ``background``."""
    img = np.full((64, 64), background, dtype=np.uint8)
    img[20:20 + height, 24:24 + width] = blob
    return img


# ---- Otsu masks and morphology ------------------------------------------------------


@pytest.mark.parametrize("background, blob", [(40, 220), (220, 40)])
def test_the_otsu_mask_makes_a_small_rectangle_the_defect(background, blob):
    # Bright on dark or dark on bright: the rectangle is the defect either way.
    mask = neu.otsu_mask(_blob(background, blob))
    expected = np.zeros((64, 64), dtype=np.uint8)
    expected[20:30, 24:40] = 255
    assert mask.dtype == np.uint8
    assert np.array_equal(mask, expected)


@pytest.mark.parametrize("bright, foreground", [(2039, 2039), (2044, 2052), (2048, 2048)])
def test_the_otsu_mask_is_inverted_when_its_mean_exceeds_127(bright, foreground):
    # 4,096 pixels. With 2,039 bright ones the mean of the mask is 126.9 and the bright
    # side, the smaller, is the defect. With 2,044 it is 127.25: the mask is inverted
    # although the bright side is still the smaller one, and the 2,052 dark pixels are
    # the defect.
    img = np.full(4096, 40, dtype=np.uint8)
    img[:bright] = 220
    mask = neu.otsu_mask(img.reshape(64, 64))
    assert int((mask > 0).sum()) == foreground
    assert bool(mask.reshape(-1)[0]) == (bright == 2039)


def test_morphology_describes_the_region_of_each_image(tmp_path):
    paths = []
    for i, (background, blob, height) in enumerate([(40, 220, 10), (220, 40, 10), (30, 200, 4)]):
        paths.append(str(tmp_path / f"image_{i}.png"))
        Image.fromarray(_blob(background, blob, height=height)).save(paths[-1])
    X = neu.morphology(paths, n_jobs=1)
    assert X.shape == (3, 48) and X.dtype == np.float32
    assert np.isfinite(X).all()
    names = feature_names("mean_max")
    # One region per image, so its mean and its maximum over the regions are the region's.
    for column in ("mean_area", "max_area"):
        assert X[:, names.index(column)].tolist() == [160.0, 160.0, 64.0]


def test_an_image_that_opencv_cannot_read_is_an_error(tmp_path):
    path = tmp_path / "not_an_image.png"
    path.write_text("not an image", encoding="utf-8")
    with pytest.raises(OSError, match="could not read"):
        neu.morphology([str(path)], n_jobs=1)


# ---- Feature caches -----------------------------------------------------------------


def test_a_cache_is_read_until_asked_otherwise(tmp_path):
    calls = []

    def compute():
        calls.append(1)
        return np.full((3, 2), float(len(calls)), dtype=np.float32)

    def details():
        return {"weights": "weights.pth"}

    path = str(tmp_path / "features.npy")
    X, origin = neu.cached(path, compute, IMAGES, details=details)
    assert X[0, 0] == 1.0 and origin == {"origin": neu.COMPUTED, "weights": "weights.pth"}
    record = json.loads((tmp_path / "features.npy.json").read_text(encoding="utf-8"))
    assert record == {"images": IMAGES, "environment": neu.environment(),
                      "details": {"weights": "weights.pth"}}

    # Read again: the origin names the cache, and the versions that computed it.
    X, origin = neu.cached(path, compute, IMAGES, details=details)
    assert X[0, 0] == 1.0 and len(calls) == 1
    assert origin == {"origin": neu.FROM_CACHE, "weights": "weights.pth",
                      "computed_with": neu.environment()}

    X, origin = neu.cached(path, compute, IMAGES, recompute=True)
    assert X[0, 0] == 2.0 and origin == {"origin": neu.COMPUTED}
    assert np.load(path)[0, 0] == 2.0          # the cache now holds the new features,
    record = json.loads((tmp_path / "features.npy.json").read_text(encoding="utf-8"))
    assert record["details"] == {}             # and the record is theirs


def test_a_cache_computed_from_other_images_is_refused(tmp_path):
    # As many images, so as many rows: only the fingerprint tells the two sets apart.
    path = str(tmp_path / "features.npy")
    neu.cached(path, lambda: np.zeros((3, 2)), IMAGES)
    others = {"count": 3, "sha256": "b" * 64}
    with pytest.raises(ValueError, match="other images"):
        neu.cached(path, lambda: np.ones((3, 2)), others)
    assert not np.load(path).any()             # left as it was
    record = json.loads((tmp_path / "features.npy.json").read_text(encoding="utf-8"))
    assert record["images"] == IMAGES


def test_a_cache_without_one_row_per_image_is_refused(tmp_path):
    # An array replaced under its record: the record still names these images.
    path = str(tmp_path / "features.npy")
    neu.cached(path, lambda: np.zeros((3, 2)), IMAGES)
    np.save(path, np.zeros((5, 2)))
    with pytest.raises(ValueError, match="5 rows for 3 images"):
        neu.cached(path, lambda: np.ones((3, 2)), IMAGES)
    assert np.load(path).shape == (5, 2)       # left as it was


def test_features_without_one_row_per_image_are_not_saved(tmp_path):
    path = tmp_path / "features.npy"
    with pytest.raises(ValueError, match="5 rows of features for 3 images"):
        neu.cached(str(path), lambda: np.zeros((5, 2)), IMAGES)
    assert not path.exists() and not (tmp_path / "features.npy.json").exists()


def test_a_save_that_fails_leaves_no_record_beside_the_array(tmp_path, monkeypatch):
    path = str(tmp_path / "features.npy")
    neu.cached(path, lambda: np.zeros((3, 2)), IMAGES, details=lambda: {"weights": "old.pth"})

    def full_disk(*args, **kwargs):
        raise OSError("no space left on device")

    monkeypatch.setattr(np, "save", full_disk)
    with pytest.raises(OSError, match="no space"):
        neu.cached(path, lambda: np.ones((3, 2)), IMAGES, recompute=True)
    # Whatever array is on disk now, no record claims to describe it,
    assert not (tmp_path / "features.npy.json").exists()
    monkeypatch.undo()
    # and the next run does not read it.
    with pytest.raises(ValueError, match="no record"):
        neu.cached(path, lambda: np.ones((3, 2)), IMAGES)


def test_a_cache_without_a_record_is_refused(tmp_path):
    # The caches that the script wrote before the records existed: every copy of the
    # dataset has as many images, so nothing tells which one they were computed from.
    path = str(tmp_path / "features.npy")
    np.save(path, np.zeros((3, 2)))
    with pytest.raises(ValueError, match="no record"):
        neu.cached(path, lambda: np.ones((3, 2)), IMAGES)
    assert not np.load(path).any()             # left as it was
    X, origin = neu.cached(path, lambda: np.ones((3, 2)), IMAGES, recompute=True)
    assert X.all() and origin == {"origin": neu.COMPUTED}


# ---- Fingerprint of the images ------------------------------------------------------


def test_the_fingerprint_is_built_from_names_with_slashes_and_from_contents(tmp_path):
    # The same value on Windows and on Linux: names are relative and joined by "/".
    paths = []
    for relative, content in (("a/x.png", b"1"), ("b/y.png", b"2")):
        path = tmp_path / relative
        path.parent.mkdir(parents=True)
        path.write_bytes(content)
        paths.append(str(path))
    expected = hashlib.sha256(b"a/x.png" + bytes(1) + hashlib.sha256(b"1").digest()
                              + b"b/y.png" + bytes(1) + hashlib.sha256(b"2").digest())
    assert neu.images_fingerprint(str(tmp_path), paths) == expected.hexdigest()
    assert neu.images_fingerprint(str(tmp_path), paths[::-1]) != expected.hexdigest()


def test_the_fingerprint_follows_the_images_and_not_their_location(tmp_path):
    def folder(name, images):
        paths = []
        for relative, grey in images.items():
            path = tmp_path / name / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(_blob(40, grey)).save(path)
            paths.append(str(path))
        return str(tmp_path / name), paths

    images = {"a/image_1.png": 220, "b/image_1.png": 200}
    reference = neu.images_fingerprint(*folder("one", images))
    assert len(reference) == 64
    assert neu.images_fingerprint(*folder("elsewhere", images)) == reference
    # Another pixel value, another file name or another class folder: another fingerprint.
    assert neu.images_fingerprint(*folder("pixels", {**images, "b/image_1.png": 201})) != reference
    renamed = {"a/image_1.png": 220, "b/image_2.png": 200}
    assert neu.images_fingerprint(*folder("renamed", renamed)) != reference
    moved = {"a/image_1.png": 220, "c/image_1.png": 200}
    assert neu.images_fingerprint(*folder("moved", moved)) != reference


# ---- Record of the environment ------------------------------------------------------


def test_the_record_gives_the_version_of_each_package_and_of_the_cv2_module():
    env = neu.environment()
    assert env["python"] == platform.python_version()
    assert (env["platform"], env["machine"]) == (sysconfig.get_platform(), platform.machine())
    # Written out, not read from the script: taking a name off its list fails here.
    expected = {"numpy", "scipy", "scikit-learn", "scikit-image", "pandas", "torch", "torchvision",
                "pillow"}
    builds = set(env["packages"]) - expected
    assert expected <= set(env["packages"])
    assert builds and builds <= set(neu.OPENCV_BUILDS)
    # None would be a package that the script imports and requirements.txt leaves out, as
    # OpenCV was.
    assert [name for name, version in env["packages"].items() if not version] == []
    assert env["packages"]["numpy"] == np.__version__
    assert env["cv2"] == cv2.__version__
    # NumPy's BLAS at least, each pool with its number of threads and without its file path.
    assert env["thread_pools"]
    for pool in env["thread_pools"]:
        assert pool["num_threads"] >= 1 and set(pool) <= {"internal_api", "version",
                                                          "architecture", "num_threads"}


def test_one_thread_holds_inside_the_block_and_is_undone_after(monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    monkeypatch.delenv("OPENBLAS_NUM_THREADS", raising=False)
    before = [pool["num_threads"] for pool in threadpool_info()]
    with neu.one_thread():
        # The libraries loaded already, and through the variables those loaded later and
        # the processes started from here.
        assert {pool["num_threads"] for pool in threadpool_info()} == {1}
        assert {pool["num_threads"] for pool in neu.environment()["thread_pools"]} == {1}
        assert os.environ["OMP_NUM_THREADS"] == os.environ["OPENBLAS_NUM_THREADS"] == "1"
    assert [pool["num_threads"] for pool in threadpool_info()] == before
    assert os.environ["OMP_NUM_THREADS"] == "2" and "OPENBLAS_NUM_THREADS" not in os.environ


# ---- The protocol, end to end -------------------------------------------------------


def test_the_published_protocol_is_the_default_of_the_ablation():
    # The script passes random_state itself and none of the four others: another default
    # for one of them would change the published numbers at the next run.
    parameters = inspect.signature(group_analysis.run_ablation).parameters
    defaults = {name: parameter.default for name, parameter in parameters.items()
                if parameter.default is not inspect.Parameter.empty}
    assert defaults == {"random_state": 42, "n_bootstrap": 1000, "fusion_pca_variance": 0.95,
                        "cnn_pca_components": 50, "n_seeds": 20}


@pytest.fixture
def script(tmp_path, monkeypatch):
    """The script on 24 generated images of 3 classes, writing under ``tmp_path``."""
    root = tmp_path / "neu"
    for c, (background, blob, height) in enumerate([(40, 220, 10), (220, 40, 4), (30, 200, 16)]):
        (root / f"class_{c}").mkdir(parents=True)
        for i in range(8):
            img = _blob(background, blob, height=height, width=8 + i)
            Image.fromarray(img).save(root / f"class_{c}" / f"image_{i}.png")

    class Script:
        embedded, ablations, curves = [], [], []
        summary_path = tmp_path / "summary.json"

        def run(self, *options):
            neu.main(["--neu-root", str(root), *options])
            return json.loads(self.summary_path.read_text(encoding="utf-8"))

    def embeddings(paths):
        # Stands in for the EfficientNet-B0 embedding, whose weights are a download.
        Script.embedded.append(len(paths))
        rng = np.random.default_rng(0)
        labels = np.repeat(np.arange(3), 8)
        return (rng.normal(size=(len(paths), 16)) + 3.0 * np.eye(16)[labels]).astype("float32")

    run_ablation = group_analysis.run_ablation

    def ablation(**arguments):
        # The published protocol is 20 seeds and 1,000 resamples: minutes on 24 images. A
        # script that passed either number itself would fail here, on a duplicate keyword.
        Script.ablations.append(arguments)
        return run_ablation(**arguments, n_seeds=2, n_bootstrap=20)

    def curve(X, y, **arguments):
        # The budgets of the script exceed 24 images: a small frame stands in for the curve.
        Script.curves.append({"rows": len(X), **arguments})
        return pd.DataFrame([{"strategy": strategy, "budget": budget, "seed": seed,
                              "macro_f1": score, "rare_class_recall": score}
                             for strategy, score in (("random", 0.9), ("typiclust", 0.8))
                             for budget in (50, 100) for seed in (0, 1)])

    monkeypatch.setattr(neu, "cnn_embeddings", embeddings)
    monkeypatch.setattr(neu, "cnn_weights", lambda: "weights.pth")
    monkeypatch.setattr(neu, "morphology", functools.partial(neu.morphology, n_jobs=1))
    monkeypatch.setattr(neu, "DC_OUT", str(tmp_path / "p2_out"))
    monkeypatch.setattr(neu, "AL_OUT", str(tmp_path / "p1_out"))
    monkeypatch.setattr(neu, "SUMMARY", str(Script.summary_path))
    monkeypatch.setattr(group_analysis, "run_ablation", ablation)
    monkeypatch.setattr(budget_curve, "labeling_budget_curve", curve)
    script = Script()
    script.fingerprint = neu.images_fingerprint(str(root), neu.list_data(str(root))[1])
    return script


@pytest.mark.e2e
def test_a_full_run_records_both_parts_and_runs_the_published_protocol(script):
    summary = script.run()
    computed = {"origin": neu.COMPUTED}
    records = summary["environment"]
    assert records["P2"]["features"] == {"cnn_embedding": {**computed, "weights": "weights.pth"},
                                         "morphology": computed}
    assert records["P1"]["features"] == {"cnn_embedding": {**computed, "weights": "weights.pth"}}
    for record in records.values():
        assert record["images"] == {"count": 24, "sha256": script.fingerprint}
        assert record["packages"]["numpy"] == np.__version__ and record["cv2"] == cv2.__version__
        # The script ran on one thread, and its record shows it.
        assert {pool["num_threads"] for pool in record["thread_pools"]} == {1}

    # What the script asks of the two pipelines: the arguments behind the published numbers.
    assert len(script.ablations) == 1
    assert set(script.ablations[0]) == {"cnn_features", "seg_features", "labels_expert", "k",
                                        "random_state"}
    assert (script.ablations[0]["k"], script.ablations[0]["random_state"]) == (3, 42)
    assert script.curves == [{"rows": 24, "budgets": (20, 50, 100, 200, 400, 800), "n_seeds": 5,
                              "random_state": 42}]
    p1 = summary["P1_H1"]
    asked = (p1["reference_strategy"], p1["baseline"], p1["ref_budget"])
    assert asked == ("typiclust", "random", 100)
    found = (p1["target_macro_f1"], p1["baseline_budget_to_match"], p1["savings_ratio"])
    assert found == (0.8, 50, 0.5)
    assert summary["P1_curve"]["mean"] == {"random": [0.9, 0.9], "typiclust": [0.8, 0.8]}
    p2 = summary["P2_H2"]
    assert (p2["n_samples"], p2["n_clusters"], p2["n_seeds"], p2["n_bootstrap"]) == (24, 3, 2, 20)
    assert p2["delta_ci"][0] <= p2["delta_ci"][1] and isinstance(p2["H2_pass"], bool)


@pytest.mark.e2e
def test_only_p2_replaces_p2_and_its_record_and_keeps_p1(script):
    before = {"source_version": "neu-det-v1", "P2_H2": {"stale": True}, "P1_H1": {"kept": 1},
              "P1_curve": {"kept": 2}, "environment": {"P1": {"python": "0.0"}}}
    script.summary_path.write_text(json.dumps(before), encoding="utf-8")

    summary = script.run("--only", "p2")
    assert summary["P1_H1"] == {"kept": 1} and summary["P1_curve"] == {"kept": 2}
    assert summary["environment"]["P1"] == {"python": "0.0"}
    assert summary["P2_H2"]["n_samples"] == 24 and script.curves == []
    features = summary["environment"]["P2"]["features"]
    assert features["cnn_embedding"]["origin"] == features["morphology"]["origin"] == neu.COMPUTED

    # A second run reads both caches and gives the versions that computed them;
    # --recompute-features computes them again.
    features = script.run("--only", "p2")["environment"]["P2"]["features"]
    with neu.one_thread():
        computed_with = neu.environment()      # as the first run recorded it, on one thread
    assert features["cnn_embedding"] == {"origin": neu.FROM_CACHE, "weights": "weights.pth",
                                         "computed_with": computed_with}
    assert features["morphology"] == {"origin": neu.FROM_CACHE, "computed_with": computed_with}
    assert script.embedded == [24]
    features = script.run("--only", "p2", "--recompute-features")["environment"]["P2"]["features"]
    assert features["cnn_embedding"]["origin"] == features["morphology"]["origin"] == neu.COMPUTED
    assert script.embedded == [24, 24]


@pytest.mark.e2e
def test_only_p2_on_a_summary_without_records_says_that_p1_has_none(script):
    before = {"source_version": "neu-det-v1", "P2_H2": {}, "P1_H1": {"kept": 1}, "P1_curve": {}}
    script.summary_path.write_text(json.dumps(before), encoding="utf-8")
    records = script.run("--only", "p2")["environment"]
    assert records["P1"] is None and records["P2"]["images"]["count"] == 24
