"""The NEU-DET runner's checks and criteria, and the latency runner's pieces, on the CI's
stand-in and synthetic records (the runs themselves need NEU-DET and stay local)."""
import csv
import hashlib
import json
import os
import shutil

import numpy as np
import pytest

import run_serving_latency as latency
import run_serving_neu as runner
from steeldefect_serving import ci_model, export, images
from steeldefect_serving.tests.helpers import encode, grey, textures_encoded

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_the_protocol_is_hashed_above_its_notes(tmp_path):
    text = "# Protocol\n\ncriteria\n## Notes after the run\nlater notes\n"
    path = tmp_path / "p.md"
    path.write_bytes(text.encode("utf-8"))
    assert runner.protocol_sha256(str(path)) == hashlib.sha256(
        b"# Protocol\n\ncriteria").hexdigest()
    path.write_bytes(text.replace("## Notes after the run\n", "").encode("utf-8"))
    with pytest.raises(runner.Stop):
        runner.protocol_sha256(str(path))
    assert len(runner.protocol_sha256()) == 64          # the tracked protocol has its marker


def test_the_summary_records_the_protocol():
    if not os.path.exists(runner.SUMMARY):
        pytest.skip("the NEU-DET run has not been made in this checkout")
    with open(runner.SUMMARY, encoding="utf-8") as fh:
        summary = json.load(fh)
    assert summary["protocol"]["sha256"] == runner.protocol_sha256()


def test_check_environment(monkeypatch):
    locked = runner.locked_versions()
    installed = {**locked, "torch": locked["torch"] + "+cpu"}
    assert runner.check_environment(installed) == installed
    with pytest.raises(runner.Stop, match="not the lock"):
        runner.check_environment({**locked, "onnxruntime": "1.0.0"})
    monkeypatch.setenv("STEELDEFECT_WORKSPACE_ROOT", "elsewhere")
    with pytest.raises(runner.Stop, match="WORKSPACE"):
        runner.check_environment(installed)


def test_every_listed_file_exists():
    for name in (runner.PROTOCOL_FILE, *runner.CODE, *runner.ARTEFACTS):
        assert os.path.exists(os.path.join(ROOT, *name.split("/"))), name


def test_check_against_h6(tmp_path, monkeypatch):
    def digest(name):
        return runner.sha256_file(os.path.join(ROOT, *name.split("/")))

    h6_summary = {"modules": {"steeldefect_loop/h6.py": digest("steeldefect_loop/h6.py")},
                  "code": {"files": {"steeldefect_loop/loop.py": digest("steeldefect_loop/loop.py"),
                                     "requirements-lock.txt": "changed by this pull request"}},
                  "design": {"gate_config": {"sha256": digest("steeldefect_loop/gate_neu.yaml")}}}
    assert runner.check_against_h6(h6_summary)["files_compared"] == 2
    moved = {**h6_summary, "modules": {"steeldefect_loop/h6.py": "0" * 64}}
    with pytest.raises(runner.Stop, match="differs from what H6 ran"):
        runner.check_against_h6(moved)
    gate = {**h6_summary, "design": {"gate_config": {"sha256": "0" * 64}}}
    with pytest.raises(runner.Stop, match="gate"):
        runner.check_against_h6(gate)
    gone = {**h6_summary, "modules": {"steeldefect_loop/absent.py": "0" * 64}}
    with pytest.raises(runner.Stop):
        runner.check_against_h6(gone)


def test_compare_with_h6_registry(tmp_path, ci_data):
    import mlflow

    from steeldefect_loop import loop
    from steeldefect_perception.head import register_head

    head, embeddings, labels, _, _ = ci_data
    other = ci_model.fit_head(embeddings, labels, ci_model.stand_in_uri(0), temperature=2.0)
    registry = tmp_path / "registry"
    with loop.local_registry(registry) as experiment_id:
        for fitted in (other, head):                              # versions 1 and 2
            with mlflow.start_run(experiment_id=experiment_id):
                register_head(fitted, embeddings[:2],
                              registered_model_name=runner.h6run.MODEL_NAME)
    found = runner.compare_with_h6_registry(head, str(tmp_path / "a"), str(registry))
    assert found["present"] and found["identical"] and found["database_unchanged"]
    assert found["database_sha256"] == runner.sha256_file(str(registry / "mlflow.db"))
    with pytest.raises(runner.Stop, match="H6's registry"):
        runner.compare_with_h6_registry(other, str(tmp_path / "b"), str(registry))
    assert runner.compare_with_h6_registry(head, str(tmp_path / "c"),
                                           str(tmp_path / "none")) == {"present": False}


def test_check_folder(tmp_path):
    runner.check_folder(str(tmp_path / "absent"), str(tmp_path / "absent.json"))
    (tmp_path / "out").mkdir()
    with pytest.raises(runner.Stop, match="earlier run"):
        runner.check_folder(str(tmp_path / "out"), str(tmp_path / "absent.json"))


def _h6_record():
    cycles = [{"cycle": c, "labels": b, "challenger": c + 1,
               **({"decision": d} if d else {})}
              for c, (b, d) in enumerate(zip((6, 17, 28, 39, 50),
                                             (None, "promote_B", "keep_A", "keep_A", "keep_A")))]
    acquired = [[f"neu-{k:04d}" for k in range(b)] for b in (6, 17, 28, 39, 50)]
    return ({"cycles": cycles, "champion": 2},
            {"runs": {"typiclust": {"0": {"cycles": cycles, "champion": 2}}},
             "acquired": {"typiclust": {"0": acquired}}}, acquired)


def test_check_rebuild():
    summary, h6_summary, acquired = _h6_record()
    found = runner.check_rebuild(summary, acquired, h6_summary)
    assert found["training_images"] and found["decisions_by_cycle"][1] == "promote_B"
    changed = [list(a) for a in acquired]
    changed[1][0] = "neu-9999"
    with pytest.raises(runner.Stop, match="not H6's"):
        runner.check_rebuild(summary, changed, h6_summary)
    other = {**summary, "cycles": [dict(c) for c in summary["cycles"]]}
    other["cycles"][2]["decision"] = "promote_B"
    with pytest.raises(runner.Stop):
        runner.check_rebuild(other, acquired, h6_summary)
    with pytest.raises(runner.Stop):
        runner.check_rebuild({**summary, "champion": 3}, acquired, h6_summary)


@pytest.fixture(scope="module")
def ci_data(stand_in):
    pictures, labels = ci_model.textures()
    batch = np.stack([images.preprocess(p) for p in pictures])
    embeddings = export.torch_embeddings(stand_in, batch)
    head = ci_model.fit_head(embeddings, labels, ci_model.stand_in_uri(0))
    encoded = textures_encoded(seed=7, per_class=2)
    new = np.stack([images.load(d) for d, _ in encoded])
    return head, embeddings, labels, new, export.torch_embeddings(stand_in, new)


def test_same_head(ci_data):
    head, embeddings, labels, _, _ = ci_data
    again = ci_model.fit_head(embeddings, labels, ci_model.stand_in_uri(0))
    assert runner.same_head(head, again)
    again.temperature = head.temperature * 1.0001
    assert not runner.same_head(head, again)
    other = ci_model.fit_head(embeddings, labels, "another-backbone")
    assert not runner.same_head(head, other)


def test_parity_criteria(ci_model_loaded, ci_data):
    head, _, _, batch, e_torch = ci_data
    e_ort = ci_model_loaded.embed(batch)
    good = runner.parity(ci_model_loaded, head, e_ort, e_torch, e_torch.copy(), len(batch))
    assert good["passed"] and good["criterion_2a"]["max_abs"] < 1e-6
    assert good["provenance"]["torch_now_equals_cache"]
    assert good["criterion_2b"]["classes_agree"] == len(batch)
    off_cache = runner.parity(ci_model_loaded, head, e_ort, e_torch, e_torch + 2e-4, len(batch))
    assert not off_cache["criterion_3"]["passed"] and not off_cache["passed"]
    assert off_cache["criterion_1"]["passed"]
    preprocessing = runner.parity(ci_model_loaded, head, e_ort, e_torch, e_torch, len(batch) - 1)
    assert not preprocessing["criterion_1"]["passed"]
    shifted = runner.parity(ci_model_loaded, head, e_ort + 3e-4, e_torch, e_torch, len(batch))
    assert not shifted["criterion_1"]["passed"]


def test_criterion_2b_tolerates_only_near_ties(ci_model_loaded, ci_data):
    head, _, _, batch, e_torch = ci_data

    class Swapped:
        """A served model whose head answers another class on the first image."""

        def probabilities(self, e):
            p = ci_model_loaded.probabilities(e)
            if e is not e_torch:                        # end to end, not the head alone
                order = np.argsort(p[0])
                p[0, order[-1]], p[0, order[-2]] = p[0, order[-2]], p[0, order[-1]]
            return p

    e_ort = ci_model_loaded.embed(batch)
    found = runner.parity(Swapped(), head, e_ort, e_torch, e_torch, len(batch))
    assert found["criterion_2b"]["classes_agree"] == len(batch) - 1
    assert found["criterion_2b"]["disagreement_margins"][0] >= runner.MARGIN
    assert not found["criterion_2b"]["passed"]
    assert not found["criterion_3"]["passed"]           # a decided row changed class


class _Given:
    """A served model (``probabilities``) or a head (``predict_proba``) that answers given
    probabilities, chosen by the identity of the embeddings passed."""

    def __init__(self, *pairs):
        self.pairs = pairs

    def _answer(self, e):
        return next(p for array, p in self.pairs if array is e).copy()

    probabilities = predict_proba = _answer


def _rows(*margins):
    """Rows of six probabilities whose two highest differ by the given margins."""
    rows = []
    for m in margins:
        top = (0.9 + m) / 2
        rows.append([top, top - m, 0.1, 0, 0, 0])
    return np.asarray(rows)


def test_criteria_2b_and_3_tolerate_near_ties_and_only_them():
    e = np.full((3, 384), 1 / np.sqrt(384), np.float32)
    e_ort, e_torch, cache = e.copy(), e.copy(), e.copy()
    torch_p = _rows(5e-4, 0.2, 0.3)                    # row 0 is a near tie

    def run(ort_p, cache_p):
        served = _Given((e_torch, torch_p), (e_ort, ort_p))
        head = _Given((e_torch, torch_p), (cache, cache_p))
        return runner.parity(served, head, e_ort, e_torch, cache, 3)

    near = torch_p.copy()
    near[0, [0, 1]] = near[0, [1, 0]]                   # the near tie answered the other way
    found = run(near, torch_p)
    assert found["criterion_2b"]["classes_agree"] == 2 and found["criterion_2b"]["passed"]
    assert found["criterion_3"]["passed"] and found["passed"]
    decided = torch_p.copy()
    decided[1, [0, 1]] = decided[1, [1, 0]]             # a decided row answered otherwise
    found = run(decided, torch_p)
    assert not found["criterion_2b"]["passed"] and not found["criterion_3"]["passed"]
    cache_p = torch_p.copy()
    cache_p[2, [0, 1]] = cache_p[2, [1, 0]]             # the cache's row decides another class
    found = run(torch_p, cache_p)
    assert found["criterion_2b"]["passed"] and not found["criterion_3"]["passed"]
    assert found["criterion_3"]["undecided_rows"] == 1
    cache_p = _rows(5e-4, 0.2, 0.3)
    cache_p[0, [0, 1]] = cache_p[0, [1, 0]]             # ...but only a near tie: excepted
    found = run(torch_p, cache_p)
    assert found["criterion_3"]["passed"] and found["criterion_3"]["classes_agree"] == 2


def test_check_class_names(ci_data):
    from steeldefect_loop.world import NEU_CLASSES

    class Oracle:
        class_names = NEU_CLASSES

    head, embeddings, labels, _, _ = ci_data          # six classes, as many as NEU-DET's
    ids = [f"img-{k}" for k in range(len(labels))]
    vectors = dict(zip(ids, embeddings))
    class_of = {i: NEU_CLASSES[int(k)] for i, k in zip(ids, labels)}
    found = runner.check_class_names(Oracle(), list(NEU_CLASSES), head, vectors, ids, class_of)
    assert found["training_images_named_as_the_manifest"] == len(ids)
    permuted = {i: NEU_CLASSES[(int(k) + 1) % 6] for i, k in zip(ids, labels)}
    with pytest.raises(runner.Stop, match="otherwise than the manifest"):
        runner.check_class_names(Oracle(), list(NEU_CLASSES), head, vectors, ids, permuted)
    with pytest.raises(runner.Stop, match="class names"):
        runner.check_class_names(Oracle(), list(reversed(NEU_CLASSES)), head, vectors, ids,
                                 class_of)


def test_describe_champion(tmp_path):
    rng = np.random.default_rng(0)
    y = rng.integers(0, 6, 60)
    seeds = [5, 0] + [s for s in range(1, 20) if s != 5]    # seed 0 at the second position
    cycles = [p % 5 for p in range(20)]
    cycles[1] = 1                                           # seed 0's champion: cycle 1 (v2)
    errors = {(p, c): 10 + p + c for p in range(20) for c in range(5)}
    errors[1, 1] = 3                                        # seed 0's champion
    errors[4, cycles[4]] = 2                                # one run better
    errors[6, cycles[6]] = 3                                # one run tied
    pred = np.tile(y, (20, 5, 1))
    for (p, c), e in errors.items():
        pred[p, c, :e] = (y[:e] + 1) % 6
    path = tmp_path / "pred.npz"
    np.savez_compressed(path, typiclust_pred=pred, y=y, seeds=np.asarray(seeds))
    h6_summary = {"test_read": {"predictions": {"sha256": runner.sha256_file(str(path))}},
                  "results": {"last_champions": {"typiclust": {"cycles": cycles}}}}
    found = runner.describe_champion(h6_summary, str(path))
    assert found["available"] and found["of"] == 20
    assert found["rank"] == 2 and found["ties"] == 1
    assert set(found["challengers_kept_out"]) == {"v3", "v4", "v5"}
    assert all(v < found["macro_f1"] for v in found["challengers_kept_out"].values())
    bad = {**h6_summary, "results": {"last_champions": {"typiclust": {"cycles": [2] * 20}}}}
    with pytest.raises(runner.Stop, match="last champion"):
        runner.describe_champion(bad, str(path))
    with pytest.raises(runner.Stop, match="saved test predictions"):
        runner.describe_champion({**h6_summary, "test_read": {"predictions": {"sha256": "0"}}},
                                 str(path))
    assert runner.describe_champion(h6_summary, str(tmp_path / "absent.npz")) == {
        "available": False}


def test_notice_and_card():
    from steeldefect_perception.backbones import DINOV2

    text = runner.notice(DINOV2)
    assert "Apache License 2.0" in text and DINOV2["sha256"] in text and "16 x 16" in text
    card = runner.card({"version": 2, "n_labeled": 17, "temperature": 0.2},
                       {"available": True, "macro_f1": 0.97, "rank": 3})
    assert "rank 3 of 20" in card and "out-of-distribution" in card and "tied" not in card
    tied = runner.card({"version": 2, "n_labeled": 17, "temperature": 0.2},
                       {"available": True, "macro_f1": 0.97, "rank": 3, "ties": 2})
    assert "tied with 2 other runs" in tied
    assert "not available" in runner.card({"version": 2, "n_labeled": 17, "temperature": 0.2},
                                          {"available": False})


def test_latency_summary_statistics():
    found = latency.summary(list(range(1, 201)))
    assert found["n"] == 200 and found["min_ms"] == 1 and "p99_ms" in found
    assert found["p50_ms"] == pytest.approx(100.5)
    assert "p99_ms" not in latency.summary(list(range(1, 51)))


def test_latency_pool_images(tmp_path):
    root = tmp_path / "raw"
    (root / "crazing").mkdir(parents=True)
    rows = []
    for k in range(3):
        data = encode(grey(seed=k), "L", "JPEG")
        (root / "crazing" / f"c_{k}.jpg").write_bytes(data)
        rows.append({"image_id": f"neu-{k:04d}", "file": f"crazing/c_{k}.jpg",
                     "sha256": hashlib.sha256(data).hexdigest(),
                     "subset": "test" if k == 1 else "pool"})
    manifest = tmp_path / "images.csv"
    with open(manifest, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    found = latency.pool_images(2, str(manifest), str(root))
    assert found == [(root / "crazing" / "c_0.jpg").read_bytes(),
                     (root / "crazing" / "c_2.jpg").read_bytes()]
    with pytest.raises(latency.Stop, match="needed"):
        latency.pool_images(3, str(manifest), str(root))
    (root / "crazing" / "c_2.jpg").write_bytes(b"changed")
    with pytest.raises(latency.Stop, match="manifest"):
        latency.pool_images(2, str(manifest), str(root))


def test_two_megapixel_jpeg():
    data = latency.two_megapixel_jpeg()
    image = images.decode(data)
    assert image.size == (1632, 1224) and image.size[0] * image.size[1] >= 1_990_000
    assert latency.two_megapixel_jpeg() == data


def test_the_latency_run_refuses_battery_power():
    latency.check_power({"known": True, "on_mains": True})
    latency.check_power({"known": False})
    with pytest.raises(latency.Stop, match="battery"):
        latency.check_power({"known": True, "on_mains": False, "battery_percent": 80})
    latency.check_power({"known": True, "on_mains": False}, allow_battery=True)


def test_machine_state_helpers():
    import sys

    assert isinstance(latency.power_state(), dict)
    load = latency.system_load(0.05)
    assert load is None or (load >= 0 and (sys.platform != "win32" or load <= 1))
    peak = latency.peak_memory_bytes()
    assert isinstance(peak, int) and peak > 10_000_000
    assert latency.peak_memory_bytes(os.getpid()) >= 10_000_000
    assert latency.environment()["packages"]["onnxruntime"]


def test_check_versions():
    # The lock's versions, not the installed ones: the CI job `test` installs the newest.
    with open(os.path.join(ROOT, "requirements-lock.txt"), encoding="utf-8") as fh:
        pins = {line.split("==")[0].strip().lower(): line.split("==")[1].strip()
                for line in fh if "==" in line and not line.startswith("#")}
    locked = {name: pins[name] for name in latency.SERVED}
    assert latency.check_versions(locked) == locked
    with pytest.raises(latency.Stop, match="not the lock"):
        latency.check_versions({**locked, "onnxruntime": "1.31.0"})
    assert latency.check_versions({**locked, "numpy": locked["numpy"] + "+local"})


def test_latency_provenance():
    record = latency.provenance()
    assert record["protocol_sha256"] == runner.protocol_sha256()
    assert record["commit"] is None or len(record["commit"]) == 40


def test_the_latency_files_record_the_protocol_and_the_model():
    import glob

    files = glob.glob(os.path.join(ROOT, "outputs_serving_latency_*.json"))
    if not files:
        pytest.skip("no latency run in this checkout")
    with open(runner.SUMMARY, encoding="utf-8") as fh:
        model_id = json.load(fh)["package"]["model_id"]
    for name in files:
        with open(name, encoding="utf-8") as fh:
            found = json.load(fh)
        assert found["protocol"]["protocol_sha256"] == runner.protocol_sha256(), name
        assert found["protocol"]["clean"] is True and not found["any_model"], name
        assert found["model_id"] == model_id and not found["allow_battery"], name


def test_inference_and_cold_start_cells(ci_folder, ci_model_loaded):
    batch = np.stack([images.load(encode(grey(seed=k), "L", "PNG")) for k in range(2)])
    times = latency.inference(ci_model_loaded, batch, warmup=1, runs=3)
    assert len(times) == 3 and min(times) > 0
    starts = latency.cold_starts(str(ci_folder), ci_model_loaded.config, times=1)
    assert len(starts) == 1 and starts[0] > 0


def test_http_cell(ci_folder, tmp_path):
    folder = tmp_path / "model"
    shutil.copytree(ci_folder, folder)
    payloads = [encode(grey(seed=k), "L", "JPEG") for k in range(3)]
    found = latency.http_cell(str(folder), threads=1, concurrency=2, clients=2,
                              payloads=payloads, requests=6, warmup=1)
    assert found["requests"] == 6 and len(found["raw_ms"]) == 6
    assert found["images_per_second"] > 0 and found["summary"]["n"] == 6
    # The process that serves holds the 87 MB backbone: a venv's launcher on Windows holds 5 MB.
    assert found["server_peak_memory_bytes"] > 150_000_000
