"""The H5-G runner (experiments/neu/run_perception_neu_groups.py): the files it is tied to, the
facts its protocol states about the tracked manifest, its checks before any fit, and one run from
end to end on generated images. Nothing here reads NEU-DET or its embeddings."""
import argparse
import copy
import hashlib
import json
import ntpath
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

import run_neu_p1p2 as neu
import run_perception_neu_groups as runner
from steeldefect_perception import groups, protocol
from steeldefect_platform import provenance
from steeldefect_simulator import manifest, split
from steeldefect_simulator.annotations import ImageBoxes

ROOT = Path(__file__).resolve().parents[1]


def _tracked():
    """The tracked manifest in the reading order of run_neu_p1p2.list_data (class folders,
    then file names, both sorted), as the runner matches it to the images."""
    frames = manifest.read()
    images = frames["images"]
    files = sorted(images["file"], key=lambda f: tuple(f.split("/")))
    classes = sorted(images["class_name"].unique())
    names = [f.split("/")[0] for f in files]
    matched = runner.match_manifest(files, names, images)
    y = np.array([classes.index(c) for c in names])
    position = {i: k for k, i in enumerate(matched["image_id"])}
    return frames, files, classes, y, matched, position


# ---- the frozen files, and what the protocol says of them ------------------------------


def test_the_frozen_files_are_the_tracked_ones():
    # groups.FROZEN names H5's summary where it was when H5-G was registered
    for name, digest in groups.FROZEN.items():
        assert runner.sha256_file(ROOT / provenance.current_path(name)) == digest, name
    assert runner.check_frozen() == groups.FROZEN
    assert runner.sha256_file(runner.PAIRS_BELOW) == runner.PAIRS_BELOW_SHA256


def test_a_frozen_file_that_differs_stops_the_run(tmp_path):
    for name in ("neu_images.csv", "neu_near_duplicates.csv"):
        (tmp_path / name).write_bytes((manifest.MANIFEST_DIR / name).read_bytes())
    assert runner.check_frozen(str(tmp_path)) == groups.FROZEN
    (tmp_path / "neu_images.csv").write_bytes(b"image_id,file\n")
    with pytest.raises(runner.Stop, match="neu_images.csv is not the file"):
        runner.check_frozen(str(tmp_path))


def test_the_frozen_split_is_the_protocol_s():
    frames, files, classes, y, matched, position = _tracked()
    pairs = runner.pair_positions(frames["pairs"], position)
    runner.check_split(matched, pairs)
    pool = np.flatnonzero(matched["subset"] == "pool")
    test = np.flatnonzero(matched["subset"] == "test")
    assert (len(pool), len(test)) == (1080, 360)
    assert np.bincount(y[pool]).tolist() == [180] * 6
    assert np.bincount(y[test]).tolist() == [60] * 6
    members = groups.group_members(matched["group"][test])
    assert len(members) == 208 and max(len(m) for m in members) == 13
    assert sum(len(m) > 1 for m in members) == 62
    assert all(len(set(y[test][m].tolist())) == 1 for m in members)
    per_class = np.bincount([y[test][m[0]] for m in members]).tolist()
    assert dict(zip(classes, per_class)) == {
        "crazing": 43, "inclusion": 22, "patches": 54, "pitted_surface": 34,
        "rolled-in_scale": 40, "scratches": 15}
    rep = groups.representatives(matched["image_id"][test], matched["group"][test])
    assert (matched["image_id"][test][rep] == matched["group"][test][rep]).all()


def shared_in_sets():
    """For each of the 20 labeled sets, the images that share a group with another image of
    the set, counted from the tracked manifest."""
    _, _, _, _, matched, _ = _tracked()
    pool = np.flatnonzero(matched["subset"] == "pool")
    return [int(sum(n for n in np.unique(matched["group"][d], return_counts=True)[1] if n > 1))
            for d in protocol.labeled_draws(pool)]


def test_the_labeled_sets_are_frozen():
    frames, files, classes, y, matched, position = _tracked()
    pool = np.flatnonzero(matched["subset"] == "pool")
    draws = protocol.labeled_draws(pool)
    assert runner.labeled_sets_digest(draws, files) == runner.LABELED_SETS_SHA256
    h5 = protocol.labeled_draws(protocol.neu_split(y)["pool"])
    for ours, theirs in zip(draws, h5):
        assert np.bincount(y[ours], minlength=6).tolist() == \
            np.bincount(y[theirs], minlength=6).tolist()
        assert len(set(ours.tolist()) & set(theirs.tolist())) <= 5
    held = [matched["group"][d] for d in draws]
    assert (min(len(set(g.tolist())) for g in held), max(len(set(g.tolist())) for g in held)) \
        == (37, 47)
    # the images of a set that share a group with another image of the set
    shared = shared_in_sets()
    assert (min(shared), max(shared)) == (6, 18)
    # the pool in the manifest's own order would give other sets
    by_id = np.array([position[i] for i in frames["images"]["image_id"]
                      if matched["subset"][position[i]] == "pool"])
    assert runner.labeled_sets_digest(protocol.labeled_draws(by_id), files) \
        != runner.LABELED_SETS_SHA256


def test_the_audit_counts_the_leaks_already_published():
    frames, files, classes, y, matched, position = _tracked()
    pairs = runner.pair_positions(frames["pairs"], position)
    h5 = protocol.neu_split(y)
    parts = groups.audit_parts(h5["test"], protocol.labeled_draws(h5["pool"]), pairs,
                               matched["group"])
    simulator = ROOT / "results" / "neu" / "outputs_simulator_neu_summary.json"
    with open(simulator, encoding="utf-8") as fh:
        published = json.load(fh)["h5_test_overlap"]
    assert (parts == "a").sum(axis=1).tolist() == \
        published["with_a_near_duplicate_among_the_50_labeled"]["per_set"]
    assert [int((parts == p).sum()) for p in "abc"] == [270, 701, 6229]
    assert ((parts == "b").sum(axis=1).min(), (parts == "b").sum(axis=1).max()) == (28, 50)
    assert ((parts == "c").sum(axis=1).min(), (parts == "c").sum(axis=1).max()) == (297, 322)
    y_test = y[h5["test"]]
    assert {c: int(((parts == "a") & (y_test[None, :] == k)).sum())
            for k, c in enumerate(classes)} == {
        "crazing": 24, "inclusion": 59, "patches": 6, "pitted_surface": 55,
        "rolled-in_scale": 46, "scratches": 80}
    # the reads the protocol declares
    subset = matched["subset"]
    assert [int((subset[h5["test"]] == s).sum()) for s in ("pool", "ab_slice", "test")] \
        == [225, 63, 72]
    test = np.flatnonzero(subset == "test")
    labeled_once = set(np.concatenate(protocol.labeled_draws(h5["pool"])).tolist())
    assert sum(int(i) in labeled_once for i in test) == 119


def test_the_pairs_below_the_thresholds_are_the_protocol_s():
    frames, files, classes, y, matched, position = _tracked()
    below = runner.read_pairs_below(position)
    assert len(below) == 2775
    assert all(matched["subset"][t] == "test" and matched["subset"][p] == "pool"
               for t, p in below)
    rows = pd.read_csv(runner.PAIRS_BELOW)
    assert (rows["peak_correlation"] >= runner.SENSITIVITY_FLOOR).all()
    as_they_are = rows[rows["symmetry"] == "identity"]
    assert (as_they_are["peak_correlation"] < 0.97).all() and len(as_they_are) == 1653
    assert (rows.loc[rows["symmetry"] != "identity", "peak_correlation"] < 0.98).all()
    assert as_they_are["image_id_test"].nunique() == 87 and rows["image_id_test"].nunique() == 91
    class_of = dict(zip(frames["images"]["image_id"], frames["images"]["class_name"]))
    assert (as_they_are["image_id_test"].map(class_of)
            == as_they_are["image_id_pool"].map(class_of)).sum() == 678
    test = np.flatnonzero(matched["subset"] == "test")
    draws = protocol.labeled_draws(np.flatnonzero(matched["subset"] == "pool"))
    partners = {}
    for t, p in below:
        partners.setdefault(t, set()).add(p)
    left = [sum(bool(partners.get(int(i), set()) & set(d.tolist())) for i in test)
            for d in draws]
    assert (min(left), max(left), round(float(np.mean(left)), 2)) == (29, 73, 53.95)


# ---- matching the manifest to the images ------------------------------------------------


def test_names_are_written_with_slashes_on_windows_too():
    paths = [r"C:\data\raw\crazing\crazing_1.jpg", r"C:\data\raw\patches\patches_9.jpg"]
    assert runner.relative_names(paths, r"C:\data\raw", ntpath) == \
        ["crazing/crazing_1.jpg", "patches/patches_9.jpg"]


def _frame(rows):
    return pd.DataFrame(rows, columns=["image_id", "file", "class_name", "subset", "group"])


def test_the_manifest_is_matched_by_file_in_reading_order():
    frame = _frame([("neu-0001", "b/b_2.jpg", "b", "test", "neu-0001"),
                    ("neu-0002", "a/a_1.jpg", "a", "pool", "neu-0002"),
                    ("neu-0003", "b/b_1.jpg", "b", "pool", "neu-0001")])
    files = ["a/a_1.jpg", "b/b_1.jpg", "b/b_2.jpg"]
    matched = runner.match_manifest(files, ["a", "b", "b"], frame)
    assert matched["image_id"].tolist() == ["neu-0002", "neu-0003", "neu-0001"]
    assert matched["subset"].tolist() == ["pool", "pool", "test"]
    assert matched["group"].tolist() == ["neu-0002", "neu-0001", "neu-0001"]
    with pytest.raises(runner.Stop, match="1 image.s. not in the manifest"):
        runner.match_manifest(files + ["b/b_3.jpg"], ["a", "b", "b", "b"], frame)
    with pytest.raises(runner.Stop, match="1 manifest file.s. without image"):
        runner.match_manifest(files[:2], ["a", "b"], frame)
    with pytest.raises(runner.Stop, match="do not match"):
        runner.match_manifest([f.replace("/", "\\") for f in files], ["a", "b", "b"], frame)
    with pytest.raises(runner.Stop, match="another class folder"):
        runner.match_manifest(files, ["a", "a", "b"], frame)
    with pytest.raises(runner.Stop, match="lists a file twice"):
        runner.match_manifest(files, ["a", "b", "b"], pd.concat([frame, frame.iloc[:1]]))


def test_a_split_that_leaks_is_refused():
    matched = {"subset": np.array(["pool", "pool", "test", "test", "ab_slice"]),
               "group": np.array(["g1", "g2", "g3", "g4", "g5"])}
    runner.check_split(matched, [(0, 1), (2, 3), (0, 4), (4, 2)])      # A/B slice: unused
    with pytest.raises(runner.Stop, match="1 near-duplicate pair"):
        runner.check_split(matched, [(3, 1)])
    matched["group"][2] = "g1"
    with pytest.raises(runner.Stop, match="1 group"):
        runner.check_split(matched, [])


# ---- H5 must be reproduced before anything else ------------------------------------------


def _h5_like():
    values = {"macro_f1": [0.9, 0.8], "ece": [0.1, 0.2], "ece_scaled": [0.05, 0.06],
              "brier": [0.1, 0.1], "brier_scaled": [0.1, 0.1], "temperature": [0.5, 0.6],
              "ece_scaled_interval": {"estimate": 0.05, "ci_low": 0.01, "ci_high": 0.07}}
    return {"per_embedding": {name: copy.deepcopy(values) for name in runner.PRIMARY},
            "primary": {"estimate": 0.03, "ci_low": 0.01, "ci_high": 0.05},
            "mcnemar": {"sets_favouring_a": 11, "sets_favouring_b": 0},
            "predictions": {name: np.zeros((2, 3), int) for name in runner.PRIMARY}}


@pytest.mark.parametrize("change, reproduced", [
    (None, True),
    (lambda p: p["per_embedding"]["dinov2_vits14"]["macro_f1"].__setitem__(1, 0.8000001), False),
    (lambda p: p["primary"].__setitem__("ci_low", 0.010000001), False),
    (lambda p: p["mcnemar"].__setitem__("sets_favouring_a", 10), False),
    (lambda p: p["per_embedding"]["efficientnet_b0"]["ece"].__setitem__(0, 0.1 + 1e-8), False),
    (lambda p: p["per_embedding"]["efficientnet_b0"]["ece"].__setitem__(0, 0.1 + 1e-11), True),
])
def test_the_run_stops_when_h5_is_not_reproduced(monkeypatch, change, reproduced):
    monkeypatch.setattr(protocol, "evaluate", lambda *a, **k: _h5_like())
    monkeypatch.setattr(protocol, "neu_split", lambda y: {"pool": np.arange(60), "test": [60]})
    published = _h5_like()
    if change:
        change(published)
    y = np.zeros(61, int)
    if reproduced:
        (_, _, result), report = runner.reproduce_h5({}, y, 6, published)
        assert report["macro_f1_equal"] and report["interval_equal"] and report["mcnemar_equal"]
        assert report["calibration_max_abs_difference"] <= 1e-9
    else:
        with pytest.raises(runner.Stop, match="H5 is not reproduced"):
            runner.reproduce_h5({}, y, 6, published)


# ---- one run from end to end, on generated images ----------------------------------------


@pytest.fixture
def generated(tmp_path, monkeypatch):
    """A folder of 180 small images in six classes, its manifest by group, two embeddings in
    caches with their records, and a published "H5" of the same images."""
    rng = np.random.default_rng(0)
    classes = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale",
               "scratches"]
    root = tmp_path / "raw"
    for c in classes:
        (root / c).mkdir(parents=True)
        for k in range(30):
            Image.fromarray(rng.integers(0, 255, (8, 8), dtype=np.uint8)).save(
                root / c / f"{c}_{k}.png")
    names, paths, y = neu.list_data(str(root))
    files = runner.relative_names(paths, str(root))
    images = {"count": len(paths), "sha256": neu.images_fingerprint(str(root), paths)}
    digests = [hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths]
    group = np.arange(len(paths))
    for c in range(6):                                  # groups of 4, 3 and 2 in each class
        base = 30 * c
        group[base:base + 4] = base
        group[base + 4:base + 7] = base + 4
        group[base + 7:base + 9] = base + 7
    subset, _ = split.group_split(y, group, {"pool": 18, "ab_slice": 6, "test": 6})
    boxes = [ImageBoxes(1, 0, 0.3)] * len(paths)
    frames = manifest.build(files, digests, [names[c] for c in y], boxes, group.tolist(),
                            subset.tolist())
    pair_rows = np.array([[0, 1], [4, 5]])
    frames["pairs"] = manifest.pairs_frame(files, digests, pair_rows, np.array([0.99, 0.98]),
                                           np.zeros((2, 2), int), ["identity", "identity"])
    folder = tmp_path / "manifest"
    manifest.write(frames, {"images": images, "source_version": "ci-fixture",
                            "near_duplicates": {"tau": {"identity": 0.97, "rotations": 0.98}},
                            "split": {"seed": 2026}}, folder)

    caches = {}
    for name, dim, sd in (("dinov2_vits14", 16, 0.7), ("efficientnet_b0", 24, 1.6)):
        centres = rng.normal(size=(6, dim))
        X = centres[y] + rng.normal(scale=sd, size=(len(y), dim))
        caches[name] = str(tmp_path / f"{name}.npy")
        neu.cached(caches[name], lambda X=X: X, images, details=lambda: {"weights": "fake"})

    matched = runner.match_manifest(files, [names[c] for c in y], frames["images"])
    pool = np.flatnonzero(matched["subset"] == "pool")
    test = np.flatnonzero(matched["subset"] == "test")
    pairs_file = tmp_path / "pairs_below.csv"
    pairs_file.write_text("image_id_test,image_id_pool,symmetry,peak_correlation\n"
                          f"{matched['image_id'][test[0]]},{matched['image_id'][pool[0]]},"
                          "identity,0.93\n", encoding="utf-8", newline="\n")
    h5_summary = tmp_path / "h5.json"
    h5_summary.write_text(json.dumps({
        "images": images,
        "per_embedding": {n: {"macro_f1_mean": 0.9} for n in runner.PRIMARY},
        "primary": {"estimate": 0.03, "ci_low": 0.01, "ci_high": 0.05}}), encoding="utf-8")

    h5_test = np.sort(rng.permutation(len(y))[:40])
    h5_pool = np.setdiff1d(np.arange(len(y)), h5_test)
    h5_draws = protocol.labeled_draws(h5_pool, n=50, n_draws=3)
    h5_predictions = {n: np.where(rng.random((3, 40)) < 0.9, y[h5_test], 0)
                      for n in runner.PRIMARY}
    fitted = []

    def reproduce(X, labels, n_classes, published):
        fitted.append("h5")
        return ({"test": h5_test, "pool": h5_pool}, h5_draws,
                {"predictions": h5_predictions}), {"macro_f1_equal": True}

    real_fit = groups.fit_and_score

    def fit(*a, **k):
        fitted.append("by group")
        return real_fit(*a, **k)

    monkeypatch.setattr(runner, "check_frozen", lambda folder=None: {"checked": "stub"})
    monkeypatch.setattr(runner, "reproduce_h5", reproduce)
    monkeypatch.setattr(groups, "fit_and_score", fit)
    monkeypatch.setattr(runner, "CACHES", caches)
    monkeypatch.setattr(runner, "PAIRS_BELOW", str(pairs_file))
    monkeypatch.setattr(runner, "PAIRS_BELOW_SHA256", runner.sha256_file(pairs_file))
    monkeypatch.setattr(runner, "H5_SUMMARY", str(h5_summary))
    monkeypatch.setattr(runner, "SUMMARY", str(tmp_path / "summary.json"))
    monkeypatch.setattr(runner, "SCORES", str(tmp_path / "scores" / "scores.npz"))
    monkeypatch.setattr(runner, "LABELED_SETS_SHA256",
                        runner.labeled_sets_digest(protocol.labeled_draws(pool), files))
    args = argparse.Namespace(neu_root=str(root), manifest=str(folder), check=False,
                              write_pairs=False)
    return {"args": args, "tmp": tmp_path, "fitted": fitted, "matched": matched, "y": y,
            "test": test, "pool": pool, "images": images}


@pytest.mark.e2e
def test_one_run_from_the_images_to_the_summary(generated):
    summary = runner.run(generated["args"])
    assert generated["fitted"] == ["h5", "by group"]              # H5 first, then the split
    text = (generated["tmp"] / "summary.json").read_text(encoding="utf-8")
    assert json.loads(text) == summary
    assert str(generated["tmp"]) not in text and "\\\\" not in text and "NaN" not in text
    assert summary["split"]["pool"] == 108 and summary["split"]["test"] == 36
    assert summary["split"]["ab_slice_unused"] == 36
    test, y, matched = generated["test"], generated["y"], generated["matched"]
    members = groups.group_members(matched["group"][test])
    assert summary["split"]["test_groups"] == len(members) == summary["primary"]["groups"]
    assert summary["split"]["test_per_class"] == {
        c: int((y[test] == k).sum()) for k, c in enumerate(summary["classes"])}
    assert summary["primary"]["unit"] == "group"
    assert summary["primary"]["passed"] == (summary["primary"]["ci_low"] > 0)
    assert summary["primary"]["estimate"] == pytest.approx(
        np.mean(summary["primary"]["per_set"]))
    assert summary["primary"]["reading"] in (groups.HOLDS, groups.NOT_SHOWN, groups.REVERSED)
    assert summary["one_image_per_group"]["images"] == len(members)
    assert summary["mcnemar"]["images"] == len(members)
    assert len(summary["labeled_sets"]["image_ids"]) == 20
    assert all(len(s) == 50 for s in summary["labeled_sets"]["image_ids"])
    pool_ids = set(matched["image_id"][generated["pool"]].tolist())
    assert all(set(s) <= pool_ids for s in summary["labeled_sets"]["image_ids"])
    assert summary["below_the_thresholds"]["pairs"] == 1
    # the one pair joins the first test image and the first pool image: left out of the
    # sets that hold that pool image, H5-G's own 20 sets
    held = [int(generated["pool"][0] in d) for d in protocol.labeled_draws(generated["pool"])]
    assert summary["below_the_thresholds"]["left_out_per_set"] == held and 0 < sum(held) < 20
    assert summary["audit_of_h5"]["exploratory"] is True
    assert sum(summary["audit_of_h5"]["counts"][p]["cases"] for p in "abc") == 3 * 40
    assert summary["h5_beside_h5_g"]["h5"]["estimate"] == 0.03
    assert summary["images"] == generated["images"]
    assert all(pool["num_threads"] == 1 for pool in summary["environment"]["thread_pools"])
    for name in runner.PRIMARY:
        assert summary["embeddings"][name]["origin"] == neu.FROM_CACHE
        assert len(summary["embeddings"][name]["array_sha256"]) == 64
        assert len(summary["per_embedding"][name]["macro_f1"]) == 20
    scores = np.load(generated["tmp"] / "scores" / "scores.npz")
    assert scores["dinov2_vits14_predictions"].shape == (20, 36)
    assert scores["dinov2_vits14_scaled_probs"].shape == (20, 36, 6)
    assert summary["scores"]["sha256"] == runner.sha256_file(
        generated["tmp"] / "scores" / "scores.npz")
    # the head on the better embedding should win on this easy case
    assert summary["per_embedding"]["dinov2_vits14"]["macro_f1_mean"] > \
        summary["per_embedding"]["efficientnet_b0"]["macro_f1_mean"]


def test_check_stops_after_h5_and_writes_nothing(generated):
    generated["args"].check = True
    out = runner.run(generated["args"])
    assert out["checked"] is True and generated["fitted"] == ["h5"]
    assert not (generated["tmp"] / "summary.json").exists()


def test_a_manifest_of_other_images_is_refused_before_any_fit(generated):
    folder = Path(generated["args"].manifest)
    record = json.loads((folder / manifest.MANIFEST_JSON).read_text(encoding="utf-8"))
    record["images"]["sha256"] = "0" * 64
    (folder / manifest.MANIFEST_JSON).write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(runner.Stop, match="other images"):
        runner.run(generated["args"])
    assert generated["fitted"] == [] and not (generated["tmp"] / "summary.json").exists()


def test_other_labeled_sets_or_other_pairs_are_refused_before_any_fit(generated, monkeypatch):
    digest = runner.LABELED_SETS_SHA256
    monkeypatch.setattr(runner, "LABELED_SETS_SHA256", "0" * 64)
    with pytest.raises(runner.Stop, match="labeled sets"):
        runner.run(generated["args"])
    monkeypatch.setattr(runner, "LABELED_SETS_SHA256", digest)
    monkeypatch.setattr(runner, "PAIRS_BELOW_SHA256", "0" * 64)
    with pytest.raises(runner.Stop, match="not the file fixed"):
        runner.run(generated["args"])
    assert generated["fitted"] == []


def test_a_failed_check_ends_the_script_without_a_summary(generated, monkeypatch):
    def not_reproduced(*a, **k):
        raise runner.Stop("H5 is not reproduced from these caches in this environment")

    monkeypatch.setattr(runner, "reproduce_h5", not_reproduced)
    with pytest.raises(SystemExit, match="stopped before any head was fitted"):
        runner.main(["--neu-root", generated["args"].neu_root,
                     "--manifest", generated["args"].manifest])
    assert generated["fitted"] == [] and not (generated["tmp"] / "summary.json").exists()


def test_the_analysis_modules_do_not_pull_the_simulator():
    code = ("import sys; import steeldefect_perception.groups; "
            "print(int('pandas' in sys.modules), "
            "int(any(m.startswith('steeldefect_simulator') for m in sys.modules)))")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True,
                         check=True)
    assert out.stdout.split() == ["0", "0"]
    for first in ("steeldefect_simulator.split", "steeldefect_perception.groups"):
        subprocess.run([sys.executable, "-c", f"import {first}; import "
                        "steeldefect_simulator.manifest; import steeldefect_perception.groups"],
                       cwd=ROOT, check=True, capture_output=True)


# ---- the published summary ---------------------------------------------------------------


def test_the_tracked_summary_follows_from_its_own_numbers():
    with open(runner.SUMMARY, encoding="utf-8") as fh:
        summary = json.load(fh)
    primary = summary["primary"]
    assert primary["passed"] == (primary["ci_low"] > 0)
    assert primary["reading"] == groups.reading(primary["ci_low"], primary["ci_high"])
    assert primary["estimate"] == pytest.approx(np.mean(primary["per_set"]), abs=1e-15)
    assert primary["ci_low"] <= primary["estimate"] <= primary["ci_high"]
    assert (primary["B"], primary["seed"], primary["groups"]) == (2000, 2026, 208)
    for name in runner.PRIMARY:
        per = summary["per_embedding"][name]
        assert per["macro_f1_mean"] == pytest.approx(np.mean(per["macro_f1"]), abs=1e-15)
    assert primary["per_set"] == pytest.approx(
        np.subtract(summary["per_embedding"][runner.PRIMARY[0]]["macro_f1"],
                    summary["per_embedding"][runner.PRIMARY[1]]["macro_f1"]), abs=1e-15)
    assert summary["frozen"] == groups.FROZEN
    assert summary["labeled_sets"]["sha256"] == runner.LABELED_SETS_SHA256
    assert all(summary["h5"]["reproduced"][k] for k in ("macro_f1_equal", "interval_equal",
                                                        "mcnemar_equal"))
    assert summary["code"]["files"]["steeldefect_perception/protocol.py"] == \
        groups.FROZEN["steeldefect_perception/protocol.py"]
    # the code of the registered run is unchanged. These three files are frozen from that run
    # on: its summary is not written again, so a later change goes to a new module. The
    # summary, written before the migration, names the files where they were then
    for name in ("steeldefect_perception/groups.py", "steeldefect_perception/protocol.py",
                 "experiments/neu/run_perception_neu_groups.py"):
        key, digest = provenance.lookup(summary["code"]["files"], name)
        assert digest == provenance.expected_digest(key), (
            f"{name} is not the file that ran H5-G: it is frozen, put the change in another "
            f"module")
    audit = summary["audit_of_h5"]
    assert [audit["counts"][p]["cases"] for p in "abc"] == [270, 701, 6229]
    assert summary["labeled_sets"]["images_sharing_a_group_per_set"] == shared_in_sets()
    # the protocol as it was when the run started: what stands above its notes after the run
    text = (ROOT / "docs" / "protocols" / "h5g-perception-by-group.md").read_bytes()
    registered = text.split(b"\n## Notes after the run\n")[0]
    assert hashlib.sha256(registered).hexdigest() == summary["protocol"]["sha256"]
    assert summary["code"]["tracked_files_unchanged"] is True
    assert summary["below_the_thresholds"]["left_out_min"] == 29
    assert summary["below_the_thresholds"]["left_out_max"] == 73
