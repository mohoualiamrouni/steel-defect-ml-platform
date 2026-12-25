"""H8's runner (``run_clustering_dinov2_neu.py``) without NEU-DET: its checks, a whole run on
synthetic vectors laid on the manifest's images and units, and the tracked summary and
calibration, recomputed from the numbers they store."""
import argparse
import hashlib
import json
import os

import numpy as np
import pandas as pd
import pytest

import run_clustering_dinov2_neu as runner
from defect_clustering.analysis import h8, h8_check

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
#: The code whose results the tracked summary holds: changing it needs a new run.
FROZEN = ("run_clustering_dinov2_neu.py", "defect_clustering/analysis/h8.py")
#: H2's published numbers, as PROTOCOL_H8.md quotes them (outputs_neu_p1p2_summary.json, P2_H2).
H2_PUBLISHED = {"cnn_only_nmi": 0.8757, "fusion_nmi": 0.8805, "delta_nmi": 0.0048,
                "delta_ci": [-0.0167, 0.0144], "fusion_ari": 0.8628}


def _git_answers(answers, calls=None):
    """A stand-in for ``runner._git``: ``answers`` by git command; no untracked file."""
    def git(*args):
        if calls is not None:
            calls.append(args)
        if args[:2] == ("ls-files", "--others"):
            return answers.get("others", "")
        return answers[args[0]]

    return git


PUSHED = {"ls-files": "tracked\n", "status": "", "rev-parse": "abc\n",
          "branch": "  origin/feat/clustering-dinov2\n"}


def _reading_order(images):
    order = sorted(range(len(images)), key=lambda i: tuple(images["file"].iloc[i].split("/")))
    return images.iloc[order].reset_index(drop=True)


def _manifest_rows():
    """The manifest's images in NEU-DET's reading order (class folder, file name), their
    classes and the matched columns, as ``load_inputs`` gives them."""
    from steeldefect_simulator import manifest

    frames = manifest.read()
    images = _reading_order(frames["images"])
    names = sorted(images["class_name"].unique())
    y = images["class_name"].map({c: k for k, c in enumerate(names)}).to_numpy()
    matched = {"subset": images["subset"].to_numpy().astype(str),
               "group": images["group"].to_numpy().astype(str),
               "image_id": images["image_id"].to_numpy().astype(str)}
    return frames, images, names, y, matched


def _vectors(images, y, seed=0):
    """Three synthetic blocks with class and unit effects: an "embedding", a "CNN embedding"
    and a "morphology" block. The embedding's classes overlap and the morphology separates them,
    so that the fused arm's partitions differ from the embedding's, the seeds' inertias differ, and
    the percentile and basic intervals give different readings: a run whose summary used the wrong
    interval, seed or arm would not pass the checks."""
    rng = np.random.default_rng(seed)
    unit = pd.factorize(images["group"])[0]

    def block(dim, separation):
        centres = rng.standard_normal((6, dim)) * separation
        effects = rng.standard_normal((unit.max() + 1, dim))
        return (centres[y] + effects[unit] + rng.standard_normal((len(y), dim))).astype(np.float32)

    return block(64, 0.7), block(80, 1.0), block(8, 1.2)


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    """Synthetic inputs on the manifest's 1,800 images, their caches with records, H2's numbers
    computed from them (with 10 resamples) and a calibration record of the code as it is."""
    from defect_clustering.analysis.group_analysis import h2_verdict, run_ablation

    tmp = tmp_path_factory.mktemp("h8")
    frames, images, names, y, matched = _manifest_rows()
    dinov2, effnet, morph = _vectors(images, y)
    read = {"cache": {"file": "ci", "array_sha256": "ci", "origin": "ci"},
            "images": {"count": len(y), "sha256": "ci"}, "manifest_source_version": "ci"}
    caches, digests = {}, {}
    for name, array in (("efficientnet_b0", effnet), ("morphology_v4", morph)):
        path = tmp / f"{name}.npy"
        np.save(path, array)
        (tmp / f"{name}.npy.json").write_text(json.dumps(
            {"images": read["images"], "environment": {}, "details": {}}), encoding="utf-8")
        caches[name], digests[name] = str(path), hashlib.sha256(path.read_bytes()).hexdigest()
    with runner.neu.one_thread():                 # as the runner computes them
        table = run_ablation(effnet, morph, y, k=6, random_state=42, n_bootstrap=10)
        keep = np.flatnonzero(matched["subset"] != "test")
        reps = h8.build_representations(dinov2[keep], morph[keep], effnet[keep])
    verdict = h2_verdict(table)
    fusion = table.set_index("feature_set").loc["fusion_block_pca"]
    h2 = {"cnn_only_nmi": verdict["cnn_nmi"], "fusion_nmi": verdict["fusion_nmi"],
          "delta_nmi": verdict["delta_nmi"], "delta_ci": verdict["delta_ci"],
          "fusion_ari": float(fusion["ari"]), "n_seeds": 20, "n_bootstrap": 10}
    (tmp / "h2.json").write_text(json.dumps({"P2_H2": h2}), encoding="utf-8")
    calibration = {**runner.CHECK_DESIGN, "code": h8_check.code_digests(),
                   "decision": {"interval": runner.INTERVAL,
                                "passing": {m: m == runner.INTERVAL for m in h8.INTERVALS},
                                "largest_share": {m: 0.0 for m in h8.INTERVALS}}}
    (tmp / "check.json").write_text(json.dumps(calibration), encoding="utf-8")
    facts = {name: (r["n_components"], round(r["explained_variance"], 6), r["solver"])
             for name, r in reps.items()}
    return {"tmp": tmp, "frames": frames, "names": names, "y": y, "matched": matched,
            "dinov2": dinov2, "read": read, "caches": caches, "digests": digests,
            "facts": facts, "h2": h2, "table": table, "reps": reps, "keep": keep}


def _row_digests(images, matched):
    """The SHA-256 of the non-test files in the reading order, and of the image_ids of S4's
    images (the smallest image_id of each unit), as the summary records them."""
    from steeldefect_perception import groups

    keep = np.flatnonzero(matched["subset"] != "test")
    files = images["file"].to_numpy()[keep]
    ids = matched["image_id"][keep]
    picked = ids[groups.representatives(ids, matched["group"][keep])]
    return (hashlib.sha256("\n".join(files).encode("utf-8")).hexdigest(),
            hashlib.sha256("\n".join(picked).encode("utf-8")).hexdigest())


@pytest.fixture
def wired(synthetic, monkeypatch, tmp_path):
    """The runner reading the synthetic inputs, with a small design (3 seeds, 30 resamples, two
    spread seeds), git answering that everything is committed and pushed, and its summary in
    ``tmp_path``."""
    s = synthetic
    calls = {"git": [], "analysed": 0}
    monkeypatch.setattr(runner, "check_environment", lambda: runner.locked_versions())
    monkeypatch.setattr(runner.h6run, "load_inputs", lambda root, manifest_dir: (
        s["names"], s["y"], s["frames"], s["matched"], s["dinov2"].copy(), s["read"]))
    monkeypatch.setattr(runner, "CACHES", s["caches"])
    monkeypatch.setattr(runner, "CACHE_SHA256", s["digests"])
    monkeypatch.setattr(runner, "REPRESENTATIONS", s["facts"])
    monkeypatch.setattr(runner, "H2_SUMMARY", str(s["tmp"] / "h2.json"))
    monkeypatch.setattr(runner, "CHECK", str(s["tmp"] / "check.json"))
    monkeypatch.setattr(runner, "SUMMARY", str(tmp_path / "summary.json"))
    monkeypatch.setattr(runner, "SPREAD_STATES", (43, 44))
    monkeypatch.setattr(h8, "B", 30)
    monkeypatch.setattr(h8, "N_SEEDS", 3)
    monkeypatch.setattr(runner, "_git", _git_answers(PUSHED, calls["git"]))
    analyse = runner.analyse

    def counted(*a, **k):
        calls["analysed"] += 1
        return analyse(*a, **k)

    monkeypatch.setattr(runner, "analyse", counted)
    return {"calls": calls, "summary": tmp_path / "summary.json",
            "args": argparse.Namespace(neu_root=None, manifest=None, check=False)}


def check_summary(summary, units, class_counts):
    """Every number of a summary that follows from the numbers stored beside it: the estimates
    from the seeds' scores, the bounds from the resamples, the readings from the bounds, the
    resamples' sizes from the units."""
    design, results = summary["design"], summary["results"]
    B = design["bootstrap_B"]

    def nmi_of(record):
        return {arm: np.asarray(v, dtype=np.float64) for arm, v in record["nmi"].items()}

    def follows(entry, scores, nmi, compared, baseline, read):
        assert (entry["compared"], entry["baseline"]) == (compared, baseline)
        means = {arm: float(np.mean(scores[arm]["nmi_weighted"])) for arm in (compared, baseline)}
        assert entry["estimate"] == pytest.approx(means[compared] - means[baseline], abs=1e-15)
        assert entry["compared_nmi"] == pytest.approx(means[compared], abs=1e-15)
        assert entry["baseline_nmi"] == pytest.approx(means[baseline], abs=1e-15)
        gains = nmi[compared] - nmi[baseline]
        assert len(gains) == B
        for method in h8.INTERVALS:
            assert entry["intervals"][method] == pytest.approx(
                h8.interval(entry["estimate"], gains, method), abs=1e-15)
        assert entry["replicates_mean"] == pytest.approx(float(gains.mean()), abs=1e-15)
        assert entry["replicates_sd"] == pytest.approx(float(gains.std(ddof=1)), abs=1e-15)
        assert entry["read"] == read
        assert entry["p_value"] == pytest.approx(runner.p_value(entry["estimate"], gains, read),
                                                 abs=1e-12)
        low, high = entry["intervals"][read]
        assert entry["interval_side"] == ("above 0" if low > 0 else "below 0" if high < 0
                                          else "holds 0")
        assert entry["estimate_inside_interval"] == (low <= entry["estimate"] <= high)

    boot = summary["bootstrap"]
    assert boot["arms"] == list(runner.ARMS) and boot["B"] == B
    assert boot["random_state"] == design["random_state"] == h8.RANDOM_STATE
    nmi = nmi_of(boot)
    primary = results["primary"]
    follows(primary, summary["scores"], nmi, h8.COMPARED, h8.BASELINE, runner.INTERVAL)
    assert primary["interval_method"] == runner.INTERVAL == summary["calibration"]["interval"]
    assert primary["interval"] == primary["intervals"][runner.INTERVAL]
    assert primary["reading"] == h8.reading(primary["estimate"], *primary["interval"])
    low, high = primary["interval"]
    assert primary["estimate_inside_interval"] == (low <= primary["estimate"] <= high)
    assert set(results["secondary"]) == {*runner.SECONDARY_PAIRS, "s2_image_bootstrap",
                                         "s4_one_image_per_unit"}
    for name, (compared, baseline) in runner.SECONDARY_PAIRS.items():
        follows(results["secondary"][name], summary["scores"], nmi, compared, baseline,
                runner.INTERVAL)
    for name, part, read in (("s2_image_bootstrap", summary["s2"], runner.S2_INTERVAL),
                             ("s4_one_image_per_unit", summary["s4"], runner.INTERVAL)):
        assert part["bootstrap"]["random_state"] == h8.RANDOM_STATE
        assert part["bootstrap"]["B"] == B
        follows(results["secondary"][name], part["scores"], nmi_of(part["bootstrap"]),
                h8.COMPARED, h8.BASELINE, read)
        for arm in (h8.BASELINE, h8.COMPARED):       # weights of 1: one NMI
            assert part["scores"][arm]["nmi_weighted"] == pytest.approx(
                part["scores"][arm]["nmi_images"], abs=1e-12)
    # Holm's adjustment over the family, from the p-values beside it
    family = {name: results["secondary"][name]["p_value"] for name in runner.HOLM_FAMILY}
    for name, adjusted in runner.holm(family).items():
        assert results["secondary"][name]["holm_p_value"] == adjusted
        assert results["secondary"][name]["shows_a_difference"] == (adjusted < runner.HOLM_LEVEL)
    assert "holm_p_value" not in results["secondary"]["s2_image_bootstrap"]
    for record in (summary["scores"], summary["s2"]["scores"], summary["s4"]["scores"]):
        for scores in record.values():
            assert all(len(v) == len(design["seeds"]) for v in scores.values())
    # the resamples hold whole units, as the units and the registered draws say
    sizes = np.array([len(u) for u in units])
    counts = [int(sizes[p].sum()) for p, _ in h8.resample_units(len(units), B, h8.RANDOM_STATE)]
    assert boot["rows"] == {"min": min(counts), "mean": float(np.mean(counts)), "max": max(counts)}
    s2_rows, s4_rows = summary["s2"]["bootstrap"]["rows"], summary["s4"]["bootstrap"]["rows"]
    assert s2_rows["min"] == s2_rows["max"] == summary["data"]["images"] == int(sizes.sum())
    assert s4_rows["min"] == s4_rows["max"] == summary["s4"]["images"] == len(units)
    # the descriptive part follows from the scores and the partitions it describes
    described = results["descriptive"]
    assert described["refits_equal"] is True
    for arm in runner.ARMS:
        s = summary["scores"][arm]
        assert described[arm]["nmi_weighted"]["mean"] == pytest.approx(
            float(np.mean(s["nmi_weighted"])), abs=1e-15)
        assert described[arm]["lowest_inertia_seed"] == design["seeds"][int(np.argmin(s["inertia"]))]
        assert -1 <= described[arm]["silhouette_lowest_inertia_seed"] <= 1
    for arm in (h8.BASELINE, h8.COMPARED):
        table = described[arm]["contingency_lowest_inertia_seed"]
        assert np.asarray(table["images"]).sum(axis=1).tolist() == class_counts
        assert np.asarray(table["units"]).sum() == pytest.approx(len(units), abs=1e-9)
    # the spread
    spread = results["spread"]
    assert spread["states"] == design["spread_states"] and spread["interval"] == runner.INTERVAL
    lows = [b[runner.INTERVAL][0] for b in spread["bounds"].values()]
    highs = [b[runner.INTERVAL][1] for b in spread["bounds"].values()]
    assert spread["lower_range"] == [min(lows), max(lows)]
    assert spread["upper_range"] == [min(highs), max(highs)]
    readings = [h8.reading(primary["estimate"], *b[runner.INTERVAL])
                for b in spread["bounds"].values()]
    assert spread["readings"] == {r: readings.count(r) for r in h8.READINGS if r in readings}


def _class_counts(y, keep):
    return np.bincount(y[keep], minlength=6).tolist()


@pytest.mark.e2e
def test_a_whole_run_on_synthetic_vectors(synthetic, wired):
    summary = runner.run(wired["args"])
    written = json.loads(wired["summary"].read_text(encoding="utf-8"),
                         parse_constant=lambda c: pytest.fail(f"non-finite {c}"))
    assert written == json.loads(json.dumps(summary))
    keep, units, facts = runner.non_test_rows(synthetic["matched"])
    check_summary(written, units, _class_counts(synthetic["y"], keep))
    assert written["data"]["images"] == 1440 and facts == runner.UNITS
    assert written["design"]["seeds"] == [42, 43, 44] and written["design"]["bootstrap_B"] == 30
    assert written["h2_recomputed"]["recomputed"] == written["h2_recomputed"]["published"]
    assert [r["feature_set"] for r in written["h2_recomputed"]["table"]] == [
        "cnn_only", "seg_only", "concat_naive", "fusion_block_pca", "weighted_08_02"]
    assert set(written["code"]["files"]) == set(runner.CODE)
    record = synthetic["frames"]["record"]["files"]
    assert set(written["manifest_files"]) == {*record, "neu_manifest.json"}
    for name in ("run_clustering_dinov2_neu.py", "defect_clustering/analysis/h8.py",
                 "defect_clustering/analysis/group_analysis.py",
                 "defect_clustering/features/feature_fusion.py",
                 "steeldefect_perception/groups.py"):
        assert name in written["modules"] and name in runner.CODE, name
    assert "void" not in written and wired["calls"]["analysed"] == 1
    listed = [a[-1] for a in wired["calls"]["git"] if a[0] == "ls-files"]
    assert set(runner.CODE) | set(runner.ARTEFACTS) | {runner.PROTOCOL_FILE} <= set(listed)
    # the rows are the non-test images in the reading order; S4's, one per unit
    rows, picked = _row_digests(_reading_order(synthetic["frames"]["images"]), synthetic["matched"])
    assert written["data"]["rows_sha256"] == rows
    assert written["data"]["representatives_sha256"] == picked
    # a spread's bounds are those of its generator's draws
    from threadpoolctl import threadpool_limits

    from steeldefect_perception import groups

    X = {arm: synthetic["reps"][arm]["X"] for arm in (h8.BASELINE, h8.COMPARED)}
    with threadpool_limits(1):
        boot = h8.unit_bootstrap(X, synthetic["y"][keep], units, [h8.BASELINE, h8.COMPARED],
                                 30, 44)
        # the scores and the first resample of each bootstrap, computed here from the inputs
        y, seeds = synthetic["y"][keep], written["design"]["seeds"]
        w = h8.unit_weights(units, len(y))
        singles = [np.array([i]) for i in range(len(y))]
        ids = synthetic["matched"]["image_id"][keep]
        one = groups.representatives(ids, synthetic["matched"]["group"][keep])
        cases = (("scores", "bootstrap", X, y, w, units, True),
                 ("s2", "s2", X, y, None, singles, False),
                 ("s4", "s4", {a: x[one] for a, x in X.items()}, y[one],
                  np.ones(len(one)), [np.array([i]) for i in range(len(one))], True))
        for scores_key, boot_key, Xc, yc, wc, unitsc, weighted in cases:
            scores = written[scores_key] if scores_key == "scores" else written[scores_key]["scores"]
            record = written[boot_key] if boot_key == "bootstrap" else written[boot_key]["bootstrap"]
            assert scores[h8.BASELINE] == h8.seed_scores(Xc[h8.BASELINE], yc, wc, seeds)
            first = h8.unit_bootstrap(Xc, yc, unitsc, [h8.BASELINE, h8.COMPARED], 1,
                                      h8.RANDOM_STATE, weighted=weighted)["nmi"][0]
            assert [record["nmi"][h8.BASELINE][0], record["nmi"][h8.COMPARED][0]] == first.tolist()
    gains = boot["nmi"][:, 1] - boot["nmi"][:, 0]
    delta = written["results"]["primary"]["estimate"]
    assert written["results"]["spread"]["bounds"]["44"] == {
        m: h8.interval(delta, gains, m) for m in h8.INTERVALS}
    # a second run refuses to start
    with pytest.raises(runner.Stop, match="an earlier run left it"):
        runner.run(wired["args"])


@pytest.mark.e2e
def test_check_mode_computes_nothing_of_h8_and_writes_nothing(synthetic, wired):
    wired["args"].check = True
    out = runner.run(wired["args"])
    assert out["checked"] is True and wired["calls"]["analysed"] == 0
    assert out["h2_recomputed"]["recomputed"] == out["h2_recomputed"]["published"]
    assert not wired["summary"].exists() and wired["calls"]["git"] == []


@pytest.mark.e2e
def test_a_failed_check_ends_the_script_without_a_summary(synthetic, wired, monkeypatch):
    def not_reproduced(*a, **k):
        raise runner.Stop("H2 is not reproduced from these caches in this environment")

    monkeypatch.setattr(runner, "reproduce_h2", not_reproduced)
    with pytest.raises(SystemExit, match="stopped: H2 is not reproduced"):
        runner.main([])
    assert wired["calls"]["analysed"] == 0 and not wired["summary"].exists()


@pytest.mark.parametrize("change, refits, message", [
    (True, True, "changed during the run"),
    (False, False, "did not give the recorded inertias")])
def test_a_change_during_the_run_or_unequal_refits_void_it(synthetic, wired, monkeypatch,
                                                          change, refits, message):
    answers = iter([{"protocol": "a", "code": {}, "manifest": {}},
                    {"protocol": "b" if change else "a", "code": {}, "manifest": {}}])
    monkeypatch.setattr(runner, "digests", lambda frames, folder: next(answers))
    monkeypatch.setattr(runner, "reproduce_h2", lambda *a: {"h2": "skipped"})
    monkeypatch.setattr(runner, "check_representations", lambda reps: {})
    monkeypatch.setattr(runner, "analyse", lambda *a, **k: {"results": {
        "primary": {"reading": h8.HOLDS}, "descriptive": {"refits_equal": refits}}})
    with pytest.raises(runner.Stop, match="void"):
        runner.run(wired["args"])
    written = json.loads(wired["summary"].read_text(encoding="utf-8"))
    assert message in written["void"]
    assert written["results"]["primary"]["reading"] == runner.VOID_RUN


def test_the_description_refits_the_seeds_partitions_and_compares_their_inertia():
    from threadpoolctl import threadpool_limits

    rng = np.random.default_rng(5)
    y = np.repeat(np.arange(6), 12)
    X = {arm: (np.eye(6)[y] * 4 + rng.standard_normal((72, 6))).astype(np.float32)
         for arm in runner.ARMS}
    w = np.full(72, 0.5)
    with threadpool_limits(1):
        scores = {arm: h8.seed_scores(X[arm], y, w, [1, 2]) for arm in runner.ARMS}
        out = runner.describe(X, y, w, scores, [1, 2], [f"c{k}" for k in range(6)])
        assert out["refits_equal"] is True
        table = out[h8.BASELINE]["contingency_lowest_inertia_seed"]
        assert np.asarray(table["images"]).sum(axis=1).tolist() == [12] * 6
        assert np.asarray(table["units"]).sum() == pytest.approx(36.0)
        assert out[h8.COMPARED]["lowest_inertia_seed"] == [1, 2][
            int(np.argmin(scores[h8.COMPARED]["inertia"]))]
        scores["effnet_95"]["inertia"][1] += 1e-9          # a partition that differs
        assert runner.describe(X, y, w, scores, [1, 2], list("abcdef"))["refits_equal"] is False


def test_h2_must_be_reproduced_exactly(synthetic, monkeypatch):
    from defect_clustering.analysis import group_analysis

    s = synthetic
    X_cnn, X_morph = np.load(s["caches"]["efficientnet_b0"]), np.load(s["caches"]["morphology_v4"])
    with runner.neu.one_thread():
        out = runner.reproduce_h2(X_cnn, X_morph, s["y"], s["h2"])
    assert out["recomputed"] == out["published"] and out["n_bootstrap"] == 10
    assert json.loads(json.dumps(out["table"], allow_nan=False)) == out["table"]
    # the comparison, on the table just computed: any published number that differs stops
    asked = []
    monkeypatch.setattr(group_analysis, "run_ablation",
                        lambda **k: asked.append(k) or s["table"])
    for key, value in (("fusion_nmi", s["h2"]["fusion_nmi"] + 1e-4), ("n_seeds", 19),
                       ("delta_ci", [s["h2"]["delta_ci"][0], 1.0]),
                       ("fusion_ari", s["h2"]["fusion_ari"] - 1e-4)):
        with pytest.raises(runner.Stop, match="not reproduced"):
            runner.reproduce_h2(X_cnn, X_morph, s["y"], {**s["h2"], key: value})
    assert all(k["n_bootstrap"] == 10 and k["k"] == 6 and k["random_state"] == 42 for k in asked)


def test_the_caches_are_the_protocols_and_never_computed(synthetic, monkeypatch, tmp_path):
    s = synthetic
    monkeypatch.setattr(runner, "CACHES", s["caches"])
    monkeypatch.setattr(runner, "CACHE_SHA256", s["digests"])
    X, read = runner.load_caches(s["read"]["images"])
    assert X["morphology_v4"].shape == (1800, 8) and read["efficientnet_b0"]["shape"] == [1800, 80]
    assert read["morphology_v4"]["array_sha256"] == s["digests"]["morphology_v4"]
    with pytest.raises(runner.Stop, match="other images"):         # neu.cached's ValueError
        runner.load_caches({"count": 1800, "sha256": "other"})
    monkeypatch.setattr(runner, "CACHE_SHA256", {**s["digests"], "morphology_v4": "0" * 64})
    with pytest.raises(runner.Stop, match="not the cache the protocol names"):
        runner.load_caches(s["read"]["images"])
    monkeypatch.setattr(runner, "CACHES", {**s["caches"], "efficientnet_b0": str(tmp_path / "x.npy")})
    with pytest.raises(runner.Stop, match="absent"):
        runner.load_caches(s["read"]["images"])


def test_the_test_rows_of_the_dinov2_cache_are_set_to_nan(synthetic, monkeypatch):
    s = synthetic
    monkeypatch.setattr(runner.h6run, "load_inputs", lambda root, manifest_dir: (
        s["names"], s["y"], s["frames"], s["matched"], s["dinov2"].copy(), s["read"]))
    X = runner.load_inputs(None, None)[4]
    test = s["matched"]["subset"] == "test"
    assert np.isnan(X[test]).all() and np.array_equal(X[~test], s["dinov2"][~test])
    keep = np.flatnonzero(~test)
    assert np.array_equal(runner.non_test(X, keep), s["dinov2"][keep])
    with pytest.raises(runner.Stop, match="not finite"):
        runner.non_test(X, np.arange(len(X)))

    def refused(root, manifest_dir):
        raise ValueError("a cache record names other images")

    monkeypatch.setattr(runner.h6run, "load_inputs", refused)
    with pytest.raises(runner.Stop, match="other images"):
        runner.load_inputs(None, None)


def test_the_units_are_the_protocols_and_the_calibrations():
    _, _, _, y, matched = _manifest_rows()
    keep, units, facts = runner.non_test_rows(matched)
    assert facts == runner.UNITS
    # the calibration ran on these units and classes, in this order
    y_check, units_check = h8_check.manifest_units()
    assert np.array_equal(y_check, y[keep])
    assert len(units_check) == len(units)
    assert all(np.array_equal(a, b) for a, b in zip(units_check, units))
    shared = {**matched, "group": matched["group"].copy()}
    shared["group"][np.flatnonzero(matched["subset"] == "test")[0]] = matched["group"][keep[0]]
    with pytest.raises(runner.Stop, match="hold test and non-test"):
        runner.non_test_rows(shared)
    sizes = pd.Series(matched["group"]).value_counts()
    lone = next(k for k in keep if sizes[matched["group"][k]] == 1)
    other = {**matched, "subset": matched["subset"].copy()}
    other["subset"][lone] = "test"                    # a lone image moved: 1,439 images
    with pytest.raises(runner.Stop, match="not the protocol's"):
        runner.non_test_rows(other)


def test_the_representations_facts_are_pinned(monkeypatch):
    found = {name: {"n_components": n, "explained_variance": v + 4e-7, "solver": solver}
             for name, (n, v, solver) in runner.REPRESENTATIONS.items()}
    assert runner.check_representations(found)["fusion_95"]["n_components"] == 133
    for name, change in (("dinov2_95", {"n_components": 121}),
                         ("fusion_95", {"explained_variance": 0.950408 + 2e-6}),
                         ("dinov2_pca50_h2", {"solver": "full"}),
                         ("effnet_95", {"explained_variance": float("nan")})):
        with pytest.raises(runner.Stop, match="not the protocol's"):
            runner.check_representations({**found, name: {**found[name], **change}})
    with pytest.raises(runner.Stop, match="not the protocol's"):
        runner.check_representations({k: v for k, v in found.items() if k != "effnet_95"})


def test_the_calibration_record_must_be_the_codes_and_choose_the_interval(tmp_path):
    good = {**runner.CHECK_DESIGN, "code": h8_check.code_digests(),
            "decision": {"interval": runner.INTERVAL, "passing": {runner.INTERVAL: True},
                         "largest_share": {runner.INTERVAL: 0.01}}}
    path = tmp_path / "check.json"
    with pytest.raises(runner.Stop, match="absent"):
        runner.check_calibration(str(path))
    path.write_text(json.dumps(good), encoding="utf-8")
    assert runner.check_calibration(str(path))["interval"] == runner.INTERVAL
    other = [m for m in h8.INTERVALS if m != runner.INTERVAL][0]
    for change, message in (({"code": {"x": "y"}}, "other code"),
                            ({"resamples": 100}, "the protocol quotes"),
                            ({"decision": {"interval": None, "passing": {}}}, "no interval"),
                            ({"decision": {"interval": other, "passing": {}}},
                             "runner's INTERVAL")):
        path.write_text(json.dumps({**good, **change}), encoding="utf-8")
        with pytest.raises(runner.Stop, match=message):
            runner.check_calibration(str(path))


def test_the_runner_wants_the_whole_checkout_committed_and_pushed(monkeypatch):
    calls = []
    monkeypatch.setattr(runner, "_git", _git_answers(PUSHED, calls))
    out = runner.check_committed_and_pushed()
    assert out["remote_branches"] == ["origin/feat/clustering-dinov2"] and out["commit"] == "abc"
    listed = [args[-1] for args in calls if args[0] == "ls-files"]
    assert listed == [runner.PROTOCOL_FILE, *runner.CODE, *runner.ARTEFACTS, "defect_clustering"]
    assert ("ls-files", "--others", "--exclude-standard", "--", "defect_clustering") in calls
    assert ("status", "--porcelain", "--untracked-files=no") in calls
    for key, value, message in (("others", "defect_clustering/new.py\n", "commit the protocol"),
                                ("ls-files", "", "commit the protocol"),
                                ("status", " M defect_clustering/analysis/h8.py\n",
                                 "commit the protocol"),
                                ("branch", "", "push the commit")):
        monkeypatch.setattr(runner, "_git", _git_answers({**PUSHED, key: value}))
        with pytest.raises(runner.Stop, match=message):
            runner.check_committed_and_pushed()


def test_the_protocol_is_hashed_above_its_notes(tmp_path):
    path = tmp_path / "p.md"
    path.write_bytes(b"# P\n\ntext\n## Notes after the run\nlater\n")
    assert runner.protocol_sha256(str(path)) == hashlib.sha256(b"# P\n\ntext").hexdigest()
    path.write_bytes(b"# P\n")
    with pytest.raises(runner.Stop, match="exactly once"):
        runner.protocol_sha256(str(path))
    assert len(runner.protocol_sha256()) == 64


def test_every_listed_file_exists():
    for name in (runner.PROTOCOL_FILE, *runner.CODE, *runner.ARTEFACTS):
        assert os.path.exists(os.path.join(ROOT, *name.split("/"))), name
    # what the run must find committed besides its code: the calibration and the tests
    assert {runner.CHECK_FILE, "defect_clustering/analysis/h8_check.py",
            "defect_clustering/tests/test_h8.py",
            "defect_clustering/tests/test_run_h8.py"} <= set(runner.ARTEFACTS)
    assert {runner.H2_SUMMARY_FILE, "requirements-lock.txt"} <= set(runner.CODE)


def test_a_non_finite_number_is_written_as_null(tmp_path):
    summary = {"results": {"primary": {"estimate": float("nan"), "interval": [0.0, float("inf")],
                                       "reading": h8.reading(float("nan"), 0.0, 1.0)}},
               "n": 3, "name": "x", "nested": [{"v": -float("inf")}, 1.5]}
    path = tmp_path / "s.json"
    runner.write_summary(summary, str(path))
    written = json.loads(path.read_text(encoding="utf-8"))
    assert written == {"results": {"primary": {"estimate": None, "interval": [0.0, None],
                                               "reading": h8.VOID}},
                       "n": 3, "name": "x", "nested": [{"v": None}, 1.5]}
    assert summary["results"]["primary"]["estimate"] != summary["results"]["primary"]["estimate"]


def test_check_environment_and_folder(tmp_path):
    locked = runner.locked_versions()
    assert runner.check_environment(locked) == locked
    assert runner.check_environment({**locked, "numpy": locked["numpy"] + "+local"})
    with pytest.raises(runner.Stop, match="not the lock"):
        runner.check_environment({**locked, "scikit-learn": "1.0.0"})
    runner.check_folder(str(tmp_path / "absent.json"))
    (tmp_path / "s.json").write_text("{}")
    with pytest.raises(runner.Stop, match="earlier run"):
        runner.check_folder(str(tmp_path / "s.json"))


def test_the_recorded_calibration_is_the_codes():
    if not os.path.exists(runner.CHECK):
        pytest.skip("the calibration has not been run in this checkout")
    with open(runner.CHECK, encoding="utf-8") as fh:
        recorded = json.load(fh)
    now = h8_check.code_digests()
    if os.path.exists(runner.SUMMARY):
        # after the run, the shared modules may move on: the runner checked them before it
        # computed anything, and the summary records them; H8's own two files stay frozen
        frozen = ("defect_clustering/analysis/h8.py", "defect_clustering/analysis/h8_check.py")
        assert {k: recorded["code"][k] for k in frozen} == {k: now[k] for k in frozen}
    else:
        assert recorded["code"] == now, "rerun the check: its code changed"
    assert {key: recorded[key] for key in runner.CHECK_DESIGN} == runner.CHECK_DESIGN
    # its summary and decision follow from its rows
    summary = json.loads(json.dumps(h8_check.summarise(recorded["rows"])))
    _same(recorded["summary"], summary)
    assert h8_check.decide(recorded["summary"]) == recorded["decision"]
    assert recorded["decision"]["interval"] == runner.INTERVAL
    counts = {s: sum(r["setting"] == s for r in recorded["rows"]) for s in h8_check.SETTINGS}
    assert counts == {s: runner.CHECK_DESIGN["replicates"] for s in h8_check.SETTINGS}


def test_the_calibration_counts_misses_against_each_settings_truth():
    def row(setting, estimate, low, high):
        return {"setting": setting, "replicate": 0, "estimate": estimate,
                "intervals": {m: [low, high] for m in h8.INTERVALS}, "replicates_sd": 0.01,
                "nmi_a": 0.9, "nmi_b": 0.9 + estimate, "arm_ari": 0.8,
                "components": {"a": 10, "b": 12}}

    rows = [row("exact_null", 0.01, 0.002, 0.03), row("exact_null", 0.03, 0.025, 0.06),
            row("exact_null", 0.02, 0.0, 0.04), row("exact_null", -0.02, -0.05, 0.0),
            row("switch", 0.05, 0.04, 0.09), row("switch", 0.07, 0.01, 0.08)]
    out = h8_check.summarise(rows)
    assert set(out) == {"exact_null", "switch"}          # a setting without rows is left out
    null, switch = out["exact_null"], out["switch"]
    # the exact null's truth is 0, not its mean estimate (0.01); a bound at the truth is no miss
    assert null["truth"] == 0.0 and switch["truth"] == pytest.approx(0.06)
    stats = null["intervals"]["percentile"]
    assert (stats["lower_above_truth"], stats["upper_below_truth"]) == (0.5, 0.0)
    assert stats["lower_above_0"] == 0.5 and stats["holds"] == 0.25     # only 0.03 reaches it
    stats = switch["intervals"]["basic"]
    assert (stats["lower_above_truth"], stats["upper_below_truth"]) == (0.0, 0.0)
    assert stats["holds"] == 1.0 and stats["width_mean"] == pytest.approx(0.06)
    assert switch["arm_ari"] == {"mean": 0.8, "min": 0.8, "max": 0.8}
    assert switch["components_mean"] == {"a": 10.0, "b": 12.0}
    assert h8_check.clopper_pearson(0, 10)[0] == 0.0 and h8_check.clopper_pearson(10, 10)[1] == 1.0


def test_the_rule_chooses_the_interval_by_its_largest_miss_rate():
    def summary(shares):
        return {s: {"datasets": 200, "intervals": {
            m: {"lower_above_truth": shares[m][0], "upper_below_truth": shares[m][1]}
            for m in h8.INTERVALS}} for s in h8_check.SETTINGS}

    limit = 0.025 + 2 * (0.025 * 0.975 / 200) ** 0.5
    out = h8_check.decide(summary({"percentile": (0.01, 0.03), "basic": (0.02, 0.02),
                                   "bc": (0.025, 0.0)}))
    assert out["interval"] == "basic" and out["largest_share"]["percentile"] == 0.03
    out = h8_check.decide(summary({"percentile": (0.02, 0.02), "basic": (0.02, 0.02),
                                   "bc": (0.02, 0.02)}))
    assert out["interval"] == "basic"                                  # a tie: basic
    out = h8_check.decide(summary({"percentile": (0.02, 0.02), "basic": (limit + 1e-9, 0.0),
                                   "bc": (0.02, 0.02)}))
    assert out["interval"] == "percentile" and out["passing"]["basic"] is False
    out = h8_check.decide(summary({"percentile": (0.01, 0.01), "basic": (0.03, 0.0),
                                   "bc": (0.0, limit + 1e-9)}))
    assert out["interval"] == "percentile"               # the smaller largest share wins
    assert out["passing"] == {"percentile": True, "basic": True, "bc": False}   # either side
    out = h8_check.decide(summary({"percentile": (0.04, 0.04), "basic": (0.045, 0.0),
                                   "bc": (0.06, 0.0)}))
    assert out["passing"]["percentile"] and out["interval"] == "percentile"  # 2 SE, not 1
    out = h8_check.decide(summary({m: (0.06, 0.0) for m in h8.INTERVALS}))
    assert out["interval"] is None
    incomplete = summary({m: (0.0, 0.0) for m in h8.INTERVALS})
    incomplete.pop("switch")
    assert h8_check.decide(incomplete)["interval"] is None


def test_the_p_value_is_where_the_interval_stops_holding_zero_and_holm_adjusts():
    rng = np.random.default_rng(3)
    gains = rng.normal(0.01, 0.01, 1999)
    for method in h8.INTERVALS:
        p = runner.p_value(0.012, gains, method)
        assert 2 / 2000 <= p <= 1
        low, high = h8.interval(0.012, gains, method, alpha=p * (1 + 1e-6))
        assert low > 0 or high < 0                       # excluded just above p
        low, high = h8.interval(0.012, gains, method, alpha=p * (1 - 1e-4))
        assert low <= 0 <= high                          # held just below
    assert runner.p_value(0.5, np.full(99, 0.5), "percentile") == pytest.approx(2 / 100)
    assert runner.p_value(0.0, np.arange(-50, 51) / 100, "percentile") == 1.0
    assert runner.holm({"a": 0.01, "b": 0.04, "c": 0.03}) == pytest.approx(
        {"a": 0.03, "c": 0.06, "b": 0.06})
    assert runner.holm({"a": 0.6, "b": 0.5}) == {"b": 1.0, "a": 1.0}
    # the family: five p-values, the step-down values, and the level 0.05
    p = dict(zip(runner.HOLM_FAMILY, (0.004, 0.0124, 0.03, 0.2, 0.9)))
    secondary = {name: {"p_value": value} for name, value in p.items()}
    secondary["s2_image_bootstrap"] = {"p_value": 0.0001}
    runner.holm_family(secondary)
    adjusted = [secondary[name]["holm_p_value"] for name in runner.HOLM_FAMILY]
    assert adjusted == pytest.approx([0.02, 0.0496, 0.09, 0.4, 0.9])
    assert [secondary[name]["shows_a_difference"] for name in runner.HOLM_FAMILY] == [
        True, True, False, False, False]
    assert "holm_p_value" not in secondary["s2_image_bootstrap"]


def _same(saved, now):
    """Nested dictionaries equal, floats to 1e-12 (NumPy's sums may differ in the last digits
    between builds)."""
    if isinstance(now, dict):
        assert set(saved) == set(now)
        for key in now:
            _same(saved[key], now[key])
    elif isinstance(now, (list, tuple)):
        assert len(saved) == len(now)
        for a, b in zip(saved, now):
            _same(a, b)
    elif isinstance(now, float):
        assert saved == pytest.approx(now, rel=0, abs=1e-12)
    else:
        assert saved == now
    return True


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
    assert summary["design"] == runner.design()
    assert summary["data"]["images"] == runner.UNITS["images"]
    assert {k: summary["data"][k] for k in runner.UNITS} == runner.UNITS
    assert summary["calibration"]["sha256"] == runner.sha256_file(runner.CHECK)
    # H2's published numbers, as the protocol quotes them, came back
    assert summary["h2_recomputed"]["published"] == H2_PUBLISHED
    assert summary["h2_recomputed"]["recomputed"] == H2_PUBLISHED
    # the caches the protocol names, one thread, the lock's versions
    assert summary["cache"]["array_sha256"] == runner.h6run.CACHE_SHA256
    for name, digest in runner.CACHE_SHA256.items():
        assert summary["caches"][name]["array_sha256"] == digest
    assert {pool["num_threads"] for pool in summary["environment"]["thread_pools"]} == {1}
    for name in ("numpy", "scipy", "scikit-learn", "pandas"):
        assert summary["environment_locked"][name].split("+")[0] == \
            summary["environment"]["packages"][name].split("+")[0]
    for name, (n, v, solver) in runner.REPRESENTATIONS.items():
        found = summary["representations"][name]
        assert (found["n_components"], found["solver"]) == (n, solver)
        assert abs(found["explained_variance"] - v) <= runner.VARIANCE_TOLERANCE
    _, images, _, y, matched = _manifest_rows()
    keep = np.flatnonzero(matched["subset"] != "test")
    rows, picked = _row_digests(images, matched)
    assert summary["data"]["rows_sha256"] == rows
    assert summary["data"]["representatives_sha256"] == picked
    _, units = h8_check.manifest_units()
    check_summary(summary, units, _class_counts(y, keep))
