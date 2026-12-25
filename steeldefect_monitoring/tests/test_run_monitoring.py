"""The NEU-DET runner's pieces and the pre-run check, without NEU-DET: the protocol's hash, the
environment, the test rows masked, the grey conversion, the embeddings saved and reused."""
import hashlib
import json
import os

import numpy as np
import pandas as pd
import pytest
from PIL import Image

import run_monitoring_neu as runner
from steeldefect_monitoring import check
from steeldefect_monitoring import protocol as P

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_the_protocol_is_hashed_above_its_notes(tmp_path):
    path = tmp_path / "p.md"
    path.write_bytes(b"# P\n\ntext\n## Notes after the run\nlater\n")
    assert runner.protocol_sha256(str(path)) == hashlib.sha256(b"# P\n\ntext").hexdigest()
    path.write_bytes(b"# P\n")
    with pytest.raises(runner.Stop):
        runner.protocol_sha256(str(path))
    assert len(runner.protocol_sha256()) == 64


#: The code whose results the tracked summary holds: changing it needs a new run.
FROZEN = ("run_monitoring_neu.py", "steeldefect_monitoring/drift.py",
          "steeldefect_monitoring/streams.py", "steeldefect_monitoring/corruptions.py",
          "steeldefect_monitoring/novelty.py", "steeldefect_monitoring/protocol.py",
          "steeldefect_monitoring/analysis.py")


@pytest.mark.skipif(not os.path.exists(runner.SUMMARY),
                    reason="the NEU-DET run has not been made in this checkout")
def test_the_tracked_summary_follows_the_protocol_and_the_frozen_code():
    with open(runner.SUMMARY, encoding="utf-8") as fh:
        summary = json.load(fh)
    assert summary["protocol"]["sha256"] == runner.protocol_sha256()
    assert "void" not in summary
    for name in FROZEN:
        with open(os.path.join(ROOT, *name.split("/")), "rb") as fh:
            digest = hashlib.sha256(fh.read()).hexdigest()
        assert summary["code"]["files"][name] == digest, f"{name} changed since the run"
    # Every count follows from the p-values recorded with it, and the readings from the counts.
    drift = summary["drift"]
    cells = [drift["d1_level"], *drift["d4_coil_power"].values()]
    cells += [c for part in drift["d2_power"].values() for c in part.values()]
    cells += [c for v in drift["d3_coil_nulls"].values() for c in v["monitors"].values()]
    for cell in cells:
        p = np.asarray(cell["p_values"])
        assert len(p) == cell["streams"] and cell["alarms"] == int((p <= P.ALPHA).sum())
        assert cell["rate"] == cell["alarms"] / cell["streams"]
    coils = [v["monitors"]["coils_permuted"] for v in drift["d3_coil_nulls"].values()]
    assert drift["d1_coil_level"]["alarms"] == sum(c["alarms"] for c in coils)
    for part, band in ((drift["d1_level"], P.D1_BAND), (drift["d1_coil_level"], P.D1_COIL_BAND)):
        assert part["band"] == list(band)
        assert part["passed"] == (band[0] <= part["rate"] <= band[1])
    assert set(drift["d3_coil_nulls"]) == {f"{alpha:g}" for alpha in P.LAYOUTS}
    for layout in drift["d3_coil_nulls"].values():
        low, high = layout["band"]
        assert layout["band"] == list(P.D3_BAND)
        rate = {name: cell["rate"] for name, cell in layout["monitors"].items()}
        assert layout["coils_permuted_in_band"] == (low <= rate["coils_permuted"] <= high)
        assert layout["images_above_band"] == (rate["images"] > high)
        assert layout["one_image_per_unit_above_band"] == (rate["one_image_per_unit"] > high)
    h7 = summary["novelty"]["h7"]
    deltas = [f["measures"]["knn"]["auroc"] - f["measures"]["msp"]["auroc"]
              for f in h7["per_fold"]]
    assert [f["delta"] for f in h7["per_fold"]] == pytest.approx(deltas, abs=1e-15)
    assert h7["estimate"] == pytest.approx(float(np.mean(deltas)), abs=1e-15)
    assert h7["folds_with_positive_delta"] == sum(d > 0 for d in deltas)
    assert h7["reading"] == ("holds" if h7["ci_low"] > 0 else
                             "MSP better" if h7["ci_high"] < 0 else "not shown")
    assert summary["novelty"]["pilot"]["k"] in P.K_GRID


def test_every_listed_file_exists():
    for name in (runner.PROTOCOL_FILE, *runner.CODE, *runner.ARTEFACTS,
                 *runner.EMBEDDING_CODE):
        assert os.path.exists(os.path.join(ROOT, *name.split("/"))), name


def test_check_environment():
    locked = runner.locked_versions()
    assert runner.check_environment(locked) == locked
    with pytest.raises(runner.Stop, match="not the lock"):
        runner.check_environment({**locked, "numpy": "1.0.0"})


def test_check_folder(tmp_path):
    runner.check_folder(str(tmp_path / "absent.json"))
    (tmp_path / "s.json").write_text("{}")
    with pytest.raises(runner.Stop, match="earlier run"):
        runner.check_folder(str(tmp_path / "s.json"))


def test_test_rows_are_masked_and_refused():
    x = np.arange(12, dtype=np.float32).reshape(4, 3)
    matched = {"subset": np.array(["pool", "test", "ab_slice", "test"]),
               "image_id": np.array(["a", "b", "c", "d"])}
    masked = runner.mask_test_rows(x, matched)
    assert np.isnan(masked[[1, 3]]).all() and np.array_equal(masked[[0, 2]], x[[0, 2]])
    assert np.array_equal(runner.cache_rows(masked, matched, ["c", "a"]), x[[2, 0]])
    with pytest.raises(runner.Stop, match="not finite"):
        runner.cache_rows(masked, matched, ["a", "b"])


def test_grey_is_lossless_or_refused():
    from steeldefect_monitoring import corruptions

    rgb = np.repeat(np.random.default_rng(0).integers(0, 256, (8, 8, 1), dtype=np.uint8), 3,
                    axis=2)
    image = corruptions.grey(Image.fromarray(rgb))
    assert image.mode == "L" and np.array_equal(np.asarray(image), rgb[..., 0])
    coloured = rgb.copy()
    coloured[0, 0, 1] ^= 1
    with pytest.raises(ValueError, match="channels differ"):
        corruptions.grey(Image.fromarray(coloured))


def test_prepare_seeds_the_noise_per_image_and_amplitude():
    import io

    from steeldefect_monitoring import corruptions
    from steeldefect_serving import images

    grey = np.full((40, 40), 120, np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(np.repeat(grey[..., None], 3, axis=2)).save(buffer, format="PNG")
    data = buffer.getvalue()
    clean = corruptions.prepare(data)
    assert np.array_equal(clean, images.load(data))           # uncorrupted: the served input
    a = corruptions.prepare(data, "noise", 1, 2.0, row=3)
    assert np.array_equal(a, corruptions.prepare(data, "noise", 1, 2.0, row=3))   # a rerun
    assert not np.array_equal(a, corruptions.prepare(data, "noise", 1, 2.0, row=4))  # image
    assert not np.array_equal(a, corruptions.prepare(data, "noise", 2, 2.0, row=3))  # amplitude
    assert np.array_equal(corruptions.prepare(data, "blur", 0, 1.0, row=3),
                          corruptions.prepare(data, "blur", 0, 1.0, row=9))   # no noise: same


def test_the_non_test_table():
    images = pd.DataFrame({
        "image_id": ["neu-0003", "neu-0001", "neu-0002", "neu-0000"],
        "file": ["c/3.jpg", "c/1.jpg", "c/2.jpg", "c/0.jpg"], "sha256": ["d", "b", "c", "a"],
        "subset": ["pool", "test", "ab_slice", "pool"], "group": ["g3", "g1", "g2", "g0"],
        "class_name": ["patches", "crazing", "inclusion", "scratches"]})
    layouts = pd.DataFrame([{"layout_alpha": a, "image_id": i, "coil_id": f"{a}-{i}"}
                            for a in P.LAYOUTS for i in images["image_id"]])
    table = runner.non_test_table({"images": images, "layouts": layouts})
    assert table["image_id"].tolist() == ["neu-0000", "neu-0002", "neu-0003"]
    assert "test" not in set(table["subset"])
    assert table["class_index"].tolist() == [5, 1, 2]
    assert table["coil_1"].tolist() == ["1.0-neu-0000", "1.0-neu-0002", "1.0-neu-0003"]
    missing = layouts[~((layouts["layout_alpha"] == 10.0) & (layouts["image_id"] == "neu-0002"))]
    with pytest.raises(runner.Stop, match="does not place"):
        runner.non_test_table({"images": images, "layouts": missing})


def test_conditions_cover_every_corruption():
    keys = [c[0] for c in runner.conditions()]
    assert keys[0] == "identity" and len(keys) == 1 + sum(len(a) for a in P.CORRUPTIONS.values())


class _FakeModel:
    """What embed_conditions reads of a ServedModel: ``model_id`` and ``embed``."""

    def __init__(self, model_id="m1"):
        self.model_id, self.calls = model_id, 0

    def embed(self, batch):
        self.calls += 1
        return np.stack([batch.mean(axis=(2, 3)), batch.std(axis=(2, 3))], axis=1).reshape(
            len(batch), -1).astype(np.float32)


def _neu_folder(tmp_path, n=5):
    rows = []
    root = tmp_path / "raw"
    (root / "crazing").mkdir(parents=True)
    rng = np.random.default_rng(1)
    for k in range(n):
        grey = rng.integers(0, 256, (32, 32), dtype=np.uint8)
        path = root / "crazing" / f"c_{k}.jpg"
        Image.fromarray(np.repeat(grey[..., None], 3, axis=2)).save(path, format="PNG")
        data = path.read_bytes()
        rows.append({"image_id": f"neu-{k:04d}", "file": f"crazing/c_{k}.jpg",
                     "sha256": hashlib.sha256(data).hexdigest()})
    return root, pd.DataFrame(rows)


def test_embeddings_are_saved_reused_and_recomputed_when_their_record_changes(tmp_path):
    root, table = _neu_folder(tmp_path)
    folder = tmp_path / "emb"
    model = _FakeModel()
    first, records = runner.embed_conditions(model, table, str(root), str(folder))
    assert set(first) == {c[0] for c in runner.conditions()}
    assert all(r["origin"] == "computed" for r in records.values())
    assert not np.array_equal(first["identity"], first["blur:3"])
    calls = model.calls
    again, records = runner.embed_conditions(model, table, str(root), str(folder))
    assert model.calls == calls and all(r["origin"] == "reused" for r in records.values())
    assert all(np.array_equal(first[k], again[k]) for k in first)
    other = _FakeModel("m2")
    _, records = runner.embed_conditions(other, table, str(root), str(folder))
    assert all(r["origin"] == "computed" for r in records.values())


def test_an_unreadable_record_is_recomputed_and_parity_stops_early(tmp_path):
    root, table = _neu_folder(tmp_path)
    folder = tmp_path / "emb"
    runner.embed_conditions(_FakeModel(), table, str(root), str(folder))
    (folder / "noise_6.npy.json").write_text("{truncated")
    _, records = runner.embed_conditions(_FakeModel(), table, str(root), str(folder))
    assert records["noise:6"]["origin"] == "computed" and records["blur:3"]["origin"] == "reused"

    def refuse(array):
        raise runner.Stop("parity")

    fresh = tmp_path / "fresh"
    with pytest.raises(runner.Stop, match="parity"):
        runner.embed_conditions(_FakeModel(), table, str(root), str(fresh),
                                check_identity=refuse)
    assert sorted(f.name for f in fresh.iterdir()) == ["identity.npy", "identity.npy.json"]


class _NaNModel(_FakeModel):
    def embed(self, batch):
        out = super().embed(batch)
        out[0, 0] = np.nan
        return out


def test_embeddings_must_be_finite(tmp_path):
    root, table = _neu_folder(tmp_path, n=2)
    with pytest.raises(runner.Stop, match="finite"):
        runner.embed_conditions(_NaNModel(), table, str(root), str(tmp_path / "emb"))


def test_a_changed_image_is_refused(tmp_path):
    root, table = _neu_folder(tmp_path, n=2)
    (root / "crazing" / "c_1.jpg").write_bytes(b"changed")
    with pytest.raises(runner.Stop, match="manifest"):
        runner.embed_conditions(_FakeModel(), table, str(root), str(tmp_path / "emb"))


def test_the_bands_fail_an_exact_test_about_one_time_in_a_hundred():
    out = check.d1_failure_probability()
    assert out["alarm_probability_per_stream"] == pytest.approx(25 / 501)
    assert out["band_alarms"] == [33, 67]
    for name, part in check.bands().items():
        assert 0.005 < part["failure_probability"] < 0.02, name
    assert check.bands()["d3_one_layout"]["band_alarms"] == [13, 37]
    assert check.bands()["d1_coils_pooled"]["band_alarms"] == [54, 96]


def test_the_bootstrap_calibration_check_runs():
    rng = np.random.default_rng(2)
    units = np.repeat(np.arange(60), 2)
    classes = np.repeat(rng.integers(0, 6, 60), 2)
    out = check.h7_calibration(units, classes, replicates=4, bootstrap=50, seed=3)
    assert out["replicates"] == 4 and 0 <= out["lower_bound_above_zero"] <= 1


def test_the_recorded_check_is_the_protocols():
    path = os.path.join(ROOT, "outputs_monitoring_check.json")
    if not os.path.exists(path):
        pytest.skip("the check has not been run in this checkout")
    with open(path, encoding="utf-8") as fh:
        recorded = json.load(fh)
    # Probabilities to 1e-12: SciPy's binomial distribution differs in the last digits between
    # the CI's Linux build and the Windows one the check ran on.
    def same(saved, now):
        assert set(saved) == set(now)
        for key, value in now.items():
            if isinstance(value, float):
                assert saved[key] == pytest.approx(value, rel=0, abs=1e-12), key
            elif isinstance(value, list):
                assert saved[key] == pytest.approx(value, rel=0, abs=1e-12), key
            else:
                assert saved[key] == value, key

    same(recorded["d1"], check.d1_failure_probability())
    assert set(recorded["bands"]) == set(check.bands())
    for name, part in check.bands().items():
        same(recorded["bands"][name], part)
    assert recorded["seed"] == check.CHECK_SEED
    assert recorded["code"] == check.code_digests(), "rerun the check: its code changed"


def test_the_parity_check_refuses_a_gap_and_a_nan():
    cache = np.zeros((3, 4), np.float32)
    assert runner.parity_check(cache + 5e-5, cache) == pytest.approx(5e-5)
    with pytest.raises(runner.Stop, match="from the cache"):
        runner.parity_check(cache + 2e-4, cache)
    broken = cache.copy()
    broken[1, 2] = np.nan
    with pytest.raises(runner.Stop, match="from the cache"):
        runner.parity_check(broken, cache)
