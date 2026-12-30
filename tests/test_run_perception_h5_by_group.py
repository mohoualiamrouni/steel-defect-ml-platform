"""The exploratory resampling of H5's test images by near-duplicate group
(experiments/neu/run_perception_neu_h5_by_group.py): what it refuses, what it counts, and one run
from stored predictions to the summary on generated arrays. Nothing here reads NEU-DET or its
predictions."""
import ast
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import run_neu_p1p2 as neu
import run_perception_neu_groups as registered
import run_perception_neu_h5_by_group as runner
from steeldefect_perception import groups, protocol
from steeldefect_platform import provenance
from steeldefect_simulator import manifest

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]


def _predictions(y_test, seed=0, sets=20):
    """Two heads' predictions for ``sets`` labeled sets: the first is right on 95% of the
    images, the second on 90%."""
    rng = np.random.default_rng(seed)
    wrong = (y_test + rng.integers(1, 6, (sets, len(y_test)))) % 6
    a = np.where(rng.random((sets, len(y_test))) < 0.95, y_test, wrong)
    b = np.where(rng.random((sets, len(y_test))) < 0.90, y_test, wrong)
    return a, b


def _next(x):
    """The float just above ``x``: already another number."""
    return float(np.nextafter(x, np.inf))


# ---- the two intervals -------------------------------------------------------------------


def test_lone_images_give_h5_s_interval_again():
    y = np.repeat(np.arange(6), 20)
    a, b = _predictions(y)
    published = protocol.two_way_bootstrap(a, b, y, 6)
    out = runner.resample(a, b, y, np.arange(len(y)).astype(str), 6, published)
    assert out["test"] == {"images": 120, "groups": 120, "groups_of_several_images": 0,
                           "images_in_groups_of_several": 0, "largest_group": 1}
    for k in runner.BOUNDS:
        assert out["interval_by_group"][k] == published[k] == out["interval_by_image"][k]
    assert out["interval_by_image"]["equal_to_the_published_one"] is True
    assert out["interval_by_image"]["unit"] == "image"
    assert (out["summary"], out["split"]) == (
        "results/neu/outputs_perception_neu_summary.json", "by image")


def test_crops_of_one_region_are_resampled_together_and_widen_the_interval():
    # each class: two regions of ten crops; a head is right or wrong on a whole region
    y = np.repeat(np.arange(6), 20)
    group = np.repeat(np.arange(12), 10)
    rng = np.random.default_rng(1)
    right_a = np.repeat(rng.random((20, 12)) < 0.95, 10, axis=1)
    right_b = np.repeat(rng.random((20, 12)) < 0.75, 10, axis=1)
    a, b = np.where(right_a, y, (y + 1) % 6), np.where(right_b, y, (y + 1) % 6)
    published = protocol.two_way_bootstrap(a, b, y, 6)
    out = runner.resample(a, b, y, group.astype(str), 6, published)
    assert out["test"] == {"images": 120, "groups": 12, "groups_of_several_images": 12,
                           "images_in_groups_of_several": 120, "largest_group": 10}
    by_group = out["interval_by_group"]
    assert by_group == groups.two_way_bootstrap_by_group(a, b, y, 6, group.astype(str))
    assert (by_group["unit"], by_group["groups"]) == ("group", 12)
    assert (by_group["B"], by_group["seed"]) == (protocol.BOOTSTRAP_B, protocol.BOOTSTRAP_SEED)
    assert by_group["estimate"] == published["estimate"]           # the gain itself is H5's
    width = by_group["ci_high"] - by_group["ci_low"]
    assert width > 1.5 * (published["ci_high"] - published["ci_low"])


def test_groups_of_unequal_sizes_are_counted():
    y = np.repeat(np.arange(6), 20)
    a, b = _predictions(y)
    group = np.arange(len(y))
    group[0:5], group[20:23], group[40:42] = 0, 20, 40
    out = runner.resample(a, b, y, group.astype(str), 6,
                          protocol.two_way_bootstrap(a, b, y, 6))
    assert out["test"] == {"images": 120, "groups": 113, "groups_of_several_images": 3,
                           "images_in_groups_of_several": 10, "largest_group": 5}


def test_predictions_that_do_not_give_the_published_interval_are_refused():
    y = np.repeat(np.arange(6), 20)
    a, b = _predictions(y)
    names = np.arange(len(y)).astype(str)
    published = protocol.two_way_bootstrap(a, b, y, 6)
    for key in runner.BOUNDS:
        other = {**published, key: _next(published[key])}      # exactly: the next float differs
        with pytest.raises(registered.Stop, match="do not give H5's published interval"):
            runner.resample(a, b, y, names, 6, other)
    with pytest.raises(registered.Stop, match="do not give H5's published interval"):
        runner.resample(b, a, y, names, 6, published)              # the two heads swapped


# ---- the stored predictions ----------------------------------------------------------------


def test_the_stored_predictions_must_be_those_of_h5_s_test_images(tmp_path, monkeypatch):
    y = np.repeat(np.arange(6), 300)
    test = protocol.neu_split(y)["test"]
    a, b = _predictions(y[test])
    path = tmp_path / "scores.npz"
    monkeypatch.setattr(registered, "SCORES", str(path))
    with pytest.raises(registered.Stop,
                       match="absent: run experiments/neu/run_perception_neu_groups.py"):
        runner.stored_predictions(y)

    def store(positions):
        np.savez_compressed(path, h5_test=positions, h5_dinov2_vits14_predictions=a,
                            h5_efficientnet_b0_predictions=b)

    store(test)
    got, (got_a, got_b) = runner.stored_predictions(y)
    assert np.array_equal(got, test) and np.array_equal(got_a, a) and np.array_equal(got_b, b)
    for positions in (test[::-1], test + 1, protocol.neu_split(y)["validation"]):
        store(positions)
        with pytest.raises(registered.Stop, match="not for H5's test images"):
            runner.stored_predictions(y)
    # an archive that holds the predictions of H5-G only
    np.savez_compressed(path, test=test, dinov2_vits14_predictions=a,
                        efficientnet_b0_predictions=b)
    with pytest.raises(registered.Stop, match="hold no h5_test, h5_dinov2_vits14_predictions, "
                                              "h5_efficientnet_b0_predictions"):
        runner.stored_predictions(y)
    assert runner.ARRAYS == ("h5_test", "h5_dinov2_vits14_predictions",
                             "h5_efficientnet_b0_predictions")


@pytest.fixture(scope="module")
def h5_like():
    """An "H5" on 1,800 labels: its split, two heads' predictions for its 360 test images and
    its published interval."""
    y = np.repeat(np.arange(6), 300)
    test = protocol.neu_split(y)["test"]
    a, b = _predictions(y[test])
    return {"y": y, "test": test, "pool": protocol.neu_split(y)["pool"], "a": a, "b": b,
            "published": protocol.two_way_bootstrap(a, b, y[test], 6)}


@pytest.fixture
def stored(tmp_path, monkeypatch, h5_like):
    """1,800 images that exist only as names, their manifest, the stored predictions of an
    "H5" for its 360 test images, and that H5's published summary."""
    y, test, pool = h5_like["y"], h5_like["test"], h5_like["pool"]
    a, b, published = h5_like["a"], h5_like["b"], h5_like["published"]
    files = [f"{CLASSES[c]}/{CLASSES[c]}_{k}.jpg" for c in range(6) for k in range(300)]
    root = str(tmp_path / "raw")
    paths = [os.path.join(root, *f.split("/")) for f in files]
    images = {"count": len(paths), "sha256": "1" * 64}
    group = np.array([f"g{k:04d}" for k in range(len(y))], dtype="U32")
    group[test[:4]] = "four crops"                    # four test images of one region
    group[[test[10], test[11], pool[0]]] = "two crops and a pool image"
    order = np.random.default_rng(3).permutation(len(y))      # the manifest has its own order
    frames = {"record": {"images": images},
              "images": pd.DataFrame({
                  "image_id": [f"neu-{k:04d}" for k in order],
                  "file": [files[k] for k in order],
                  "class_name": [CLASSES[y[k]] for k in order],
                  "subset": ["pool"] * len(y), "group": group[order]})}
    scores = tmp_path / "scores.npz"
    np.savez_compressed(scores, h5_test=test, h5_dinov2_vits14_predictions=a,
                        h5_efficientnet_b0_predictions=b)
    h5_summary = tmp_path / "h5.json"
    h5_summary.write_text(json.dumps({"images": images, "primary": published}),
                          encoding="utf-8")
    folders = []

    def list_data(folder):
        assert folder == root, folder
        return CLASSES, paths, y

    def fingerprint(folder, listed):
        assert folder == root and list(listed) == paths       # every image of the folder given
        return "1" * 64

    def check_frozen(folder=None):
        folders.append(("frozen", folder))
        return {"checked": "stub"}

    def read_manifest(folder=None):
        folders.append(("manifest", folder))
        return frames

    monkeypatch.setattr(neu, "list_data", list_data)
    monkeypatch.setattr(neu, "images_fingerprint", fingerprint)
    monkeypatch.setattr(registered, "check_frozen", check_frozen)
    monkeypatch.setattr(registered, "read_manifest", read_manifest)
    monkeypatch.setattr(registered, "SCORES", str(scores))
    monkeypatch.setattr(registered, "H5_SUMMARY", str(h5_summary))
    monkeypatch.setattr(runner, "SUMMARY", str(tmp_path / "summary.json"))
    return {"root": root, "tmp": tmp_path, "y": y, "test": test, "group": group, "a": a, "b": b,
            "published": published, "frames": frames, "h5_summary": h5_summary,
            "scores": scores, "folders": folders}


@pytest.mark.e2e
def test_one_run_from_the_stored_predictions_to_the_summary(stored, capsys):
    summary = runner.main(["--neu-root", stored["root"], "--manifest", "a folder"])
    assert stored["folders"] == [("frozen", "a folder"), ("manifest", "a folder")]
    text = (stored["tmp"] / "summary.json").read_text(encoding="utf-8")
    assert json.loads(text) == summary
    assert str(stored["tmp"]) not in text and "\\\\" not in text and "NaN" not in text
    assert summary["source_version"] == registered.SRC and summary["exploratory"] is True
    assert summary["dataset"] == "NEU-DET (public)"
    assert "in no protocol" in summary["status"]
    assert summary["seeds"] == {"bootstrap": protocol.BOOTSTRAP_SEED}
    assert summary["images"] == {"count": 1800, "sha256": "1" * 64}
    y, test, group = stored["y"], stored["test"], stored["group"]
    h5 = summary["h5"]
    assert (h5["summary"], h5["split"]) == (
        "results/neu/outputs_perception_neu_summary.json", "by image")
    # the pool image of the second group is not a test image: that group counts two images
    assert h5["test"] == {"images": 360, "groups": 356, "groups_of_several_images": 2,
                          "images_in_groups_of_several": 6, "largest_group": 4}
    by_image, by_group = h5["interval_by_image"], h5["interval_by_group"]
    for k in runner.BOUNDS:
        assert by_image[k] == stored["published"][k]
    assert (by_image["B"], by_image["seed"], by_image["alpha"]) == (
        protocol.BOOTSTRAP_B, protocol.BOOTSTRAP_SEED, 0.05)
    assert by_group == json.loads(json.dumps(
        groups.two_way_bootstrap_by_group(stored["a"], stored["b"], y[test], 6, group[test])))
    assert summary["predictions"] == {
        "file": "steeldefect_perception/outputs/neu_groups_scores.npz", "tracked": False,
        "written_by": "experiments/neu/run_perception_neu_groups.py", "arrays": list(runner.ARRAYS),
        "sha256": registered.sha256_file(stored["scores"])}
    assert summary["frozen"] == {"checked": "stub"}
    assert runner.CODE == ("experiments/neu/run_perception_neu_h5_by_group.py",
                           "steeldefect_perception/groups.py",
                           "steeldefect_perception/protocol.py", "requirements-lock.txt")
    assert summary["code"]["files"] == {name: registered.sha256_file(ROOT / name)
                                        for name in runner.CODE}
    assert all(pool["num_threads"] == 1 for pool in summary["environment"]["thread_pools"])
    assert capsys.readouterr().out == (
        f"H5's gain {by_group['estimate']:+.4f}: 95% interval by image "
        f"{by_image['ci_low']:+.4f} to {by_image['ci_high']:+.4f}, by group (356 groups) "
        f"{by_group['ci_low']:+.4f} to {by_group['ci_high']:+.4f}\n")


@pytest.mark.parametrize("other", ["the folder", "the manifest", "H5's summary"])
def test_other_images_end_the_script_without_a_summary(stored, monkeypatch, other):
    if other == "the folder":
        monkeypatch.setattr(neu, "images_fingerprint", lambda folder, listed: "0" * 64)
    elif other == "the manifest":
        stored["frames"]["record"] = {"images": {"count": 1800, "sha256": "0" * 64}}
    else:
        stored["h5_summary"].write_text(json.dumps(
            {"images": {"count": 1800, "sha256": "0" * 64}, "primary": stored["published"]}),
            encoding="utf-8")
    with pytest.raises(SystemExit, match="stopped: the manifest or H5's summary"):
        runner.main(["--neu-root", stored["root"]])
    assert not (stored["tmp"] / "summary.json").exists()


@pytest.mark.parametrize("case, message", [
    ("no stored predictions", "the stored predictions are absent"),
    ("no predictions of H5", "the stored predictions hold no h5_test"),
    ("other test images", "not for H5's test images"),
    ("another published interval", "do not give H5's published interval in this environment")])
def test_predictions_that_are_refused_end_the_script_without_a_summary(stored, case, message):
    scores = stored["scores"]
    if case == "no stored predictions":
        scores.unlink()
    elif case == "no predictions of H5":
        np.savez_compressed(scores, test=stored["test"])
    elif case == "other test images":
        np.savez_compressed(scores, h5_test=stored["test"] + 1,
                            h5_dinov2_vits14_predictions=stored["a"],
                            h5_efficientnet_b0_predictions=stored["b"])
    else:
        primary = {**stored["published"], "ci_high": _next(stored["published"]["ci_high"])}
        stored["h5_summary"].write_text(json.dumps(
            {"images": {"count": 1800, "sha256": "1" * 64}, "primary": primary}),
            encoding="utf-8")
    with pytest.raises(SystemExit, match=f"stopped: .*{message}"):
        runner.main(["--neu-root", stored["root"]])
    assert not (stored["tmp"] / "summary.json").exists()


def test_a_frozen_file_that_differs_ends_the_script_without_a_summary(stored, monkeypatch):
    def differs(folder=None):
        raise registered.Stop("protocol.py is not the file the protocol was written for")

    monkeypatch.setattr(registered, "check_frozen", differs)
    with pytest.raises(SystemExit, match="stopped: .*not the file the protocol was written for"):
        runner.main(["--neu-root", stored["root"]])
    assert not (stored["tmp"] / "summary.json").exists()


def test_only_a_failed_check_is_reported_as_a_stop(stored, monkeypatch):
    def broken(folder=None):
        raise ValueError("neu_images.csv does not match the digest its manifest records")

    monkeypatch.setattr(registered, "read_manifest", broken)
    with pytest.raises(ValueError, match="does not match the digest"):
        runner.main(["--neu-root", stored["root"]])
    assert not (stored["tmp"] / "summary.json").exists()


def test_it_fits_nothing_and_only_reads_what_was_stored(stored, monkeypatch):
    def fitted(*a, **k):
        raise AssertionError("a head was fitted")

    monkeypatch.setattr(protocol, "fit_head", fitted)
    monkeypatch.setattr(protocol, "evaluate", fitted)
    monkeypatch.setattr(groups, "fit_and_score", fitted)
    before = {name: registered.sha256_file(ROOT / name) for name in (
        "results/neu/outputs_perception_neu_groups_summary.json",
        "results/neu/outputs_perception_neu_summary.json")}
    kept = registered.sha256_file(stored["scores"])
    runner.main(["--neu-root", stored["root"]])
    assert before == {name: registered.sha256_file(ROOT / name) for name in before}
    assert registered.sha256_file(stored["scores"]) == kept


def test_the_script_calls_nothing_that_fits_or_reads_an_embedding():
    tree = ast.parse((ROOT / "experiments" / "neu" / "run_perception_neu_h5_by_group.py")
                     .read_text(encoding="utf-8"))
    used = {f"{n.value.id}.{n.attr}" for n in ast.walk(tree)
            if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)
            and n.value.id in ("registered", "neu", "groups", "protocol")}
    assert used == {
        "registered.H5_SUMMARY", "registered.PRIMARY", "registered.SCORES", "registered.SRC",
        "registered.Stop", "registered.check_frozen", "registered.match_manifest",
        "registered.read_manifest", "registered.relative_names", "registered.sha256_file",
        "neu.NEU_ROOT", "neu._write_json", "neu.environment", "neu.images_fingerprint",
        "neu.list_data", "neu.one_thread", "groups.group_members",
        "groups.two_way_bootstrap_by_group", "protocol.BOOTSTRAP_SEED", "protocol.neu_split",
        "protocol.two_way_bootstrap"}


# ---- the published summary -----------------------------------------------------------------


def test_the_tracked_summary_is_tied_to_h5_and_to_the_run_of_h5_g():
    with open(runner.SUMMARY, encoding="utf-8") as fh:
        summary = json.load(fh)
    with open(registered.H5_SUMMARY, encoding="utf-8") as fh:
        h5 = json.load(fh)
    with open(registered.SUMMARY, encoding="utf-8") as fh:
        h5_g = json.load(fh)
    assert summary["exploratory"] is True and summary["source_version"] == registered.SRC
    assert summary["frozen"] == groups.FROZEN
    # the code in the repository is the code that gave these numbers; the lock is recorded
    # and not compared, so that it can be refreshed. A summary written before the migration
    # names the files where they were then
    assert set(provenance.translate_keys(summary["code"]["files"])) == set(runner.CODE)
    for name in ("experiments/neu/run_perception_neu_h5_by_group.py",
                 "steeldefect_perception/groups.py", "steeldefect_perception/protocol.py"):
        key, digest = provenance.lookup(summary["code"]["files"], name)
        assert digest == provenance.expected_digest(key), (
            f"{name} changed after the exploratory run: run "
            f"experiments/neu/run_perception_neu_h5_by_group.py "
            f"again on the stored predictions of the registered run, and commit its summary")
    assert summary["predictions"]["sha256"] == h5_g["scores"]["sha256"]
    assert summary["predictions"]["arrays"] == list(runner.ARRAYS)
    assert summary["images"] == h5["images"] == h5_g["images"]
    by_image = summary["h5"]["interval_by_image"]
    by_group = summary["h5"]["interval_by_group"]
    for k in runner.BOUNDS:
        assert by_image[k] == h5["primary"][k]
    assert by_group["estimate"] == h5["primary"]["estimate"]
    # the 20 differences are those of H5's 40 published macro-F1, to the last digit
    f1 = h5["per_embedding"]
    assert by_group["per_set"] == [a - b for a, b in zip(f1[registered.PRIMARY[0]]["macro_f1"],
                                                         f1[registered.PRIMARY[1]]["macro_f1"])]
    assert (by_group["B"], by_group["seed"], by_group["unit"]) == (2000, 2026, "group")
    assert by_group["ci_low"] < by_group["estimate"] < by_group["ci_high"]
    # the bounds as the page of the results and the protocol's notes quote them
    quoted = f"{by_group['ci_low']:+.4f} to {by_group['ci_high']:+.4f}"
    assert quoted == "+0.0129 to +0.0494"
    for name in ("docs/results-neu.md", "docs/protocols/h5g-perception-by-group.md"):
        assert quoted in " ".join((ROOT / name).read_text(encoding="utf-8").split()), name
    # the groups of H5's test images, counted again from the tracked manifest alone
    images = manifest.read()["images"]
    files = sorted(images["file"], key=lambda f: tuple(f.split("/")))
    names = [f.split("/")[0] for f in files]
    y = np.array([sorted(set(names)).index(c) for c in names])
    matched = registered.match_manifest(files, names, images)
    sizes = [len(m) for m in groups.group_members(
        matched["group"][protocol.neu_split(y)["test"]])]
    assert summary["h5"]["test"] == {
        "images": 360, "groups": len(sizes), "groups_of_several_images": sum(s > 1 for s in sizes),
        "images_in_groups_of_several": sum(s for s in sizes if s > 1),
        "largest_group": max(sizes)}
    assert by_group["groups"] == len(sizes)
    assert (summary["h5"]["test"]["groups"], summary["h5"]["test"]["groups_of_several_images"],
            summary["h5"]["test"]["images_in_groups_of_several"]) == (274, 39, 125)
