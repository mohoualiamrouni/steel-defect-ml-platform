"""H6's code (docs/protocols/h6-inspection-loop.md): the design's constants, the readings, the
analysis on predictions whose answer is known, the runner's checks, a run of the runner's ``run``
on the CI's world with its analysis-only path, and the tracked summary against the protocol and
the frozen code."""
import argparse
import hashlib
import json
import types
from pathlib import Path

import numpy as np
import pytest

from steeldefect_loop import h6, pilot, selection
from steeldefect_perception import groups as group_tools
from steeldefect_perception import protocol
from steeldefect_platform import provenance

ROOT = Path(__file__).resolve().parents[2]
SUMMARY = ROOT / "results" / "neu" / "outputs_loop_h6_neu_summary.json"
FROZEN = ("steeldefect_loop/h6.py", "experiments/neu/run_loop_h6_neu.py",
          "steeldefect_loop/gate_neu.yaml", "steeldefect_loop/selection.py",
          "steeldefect_loop/training.py")


def test_the_design_s_constants():
    assert h6.STRATEGIES == ("typiclust", "random") and h6.SEEDS == tuple(range(20))
    assert (h6.INITIAL_PER_CLASS, h6.BATCH, h6.CYCLES) == (1, 11, 4)
    assert h6.BUDGETS == (6, 17, 28, 39, 50)
    assert (h6.PRIMARY_BUDGET, h6.SECONDARY_BUDGETS) == (17, (28, 39, 50))
    assert (h6.FAMILY_ALPHA, h6.BOOTSTRAP_B, h6.BOOTSTRAP_SEED) == (0.025, 2000, 2026)
    assert (h6.BOOTSTRAP_B, h6.BOOTSTRAP_SEED) == (protocol.BOOTSTRAP_B, protocol.BOOTSTRAP_SEED)
    assert h6.SPREAD_SEEDS == tuple(range(2027, 2037))
    import run_loop_h6_neu as runner

    assert runner.MODEL_NAME == "steeldefect_perception"
    assert "mlflow" in runner.LOCKED and (runner.TEST_UNITS, runner.LARGEST_TEST_UNIT) == (208, 13)
    assert runner.CACHE_SHA256.startswith("414dae7b")
    assert set(FROZEN) <= set(runner.CODE)
    assert all((ROOT / f).exists() for f in runner.CODE + runner.ARTEFACTS)


def test_the_readings_of_the_interval():
    assert h6.reading(0.001, 0.05) == "holds"
    assert h6.reading(-0.01, 0.05) == "not_shown" and h6.reading(0.0, 0.05) == "not_shown"
    assert h6.reading(-0.05, -0.001) == "uniform_better" and h6.reading(-0.05, 0.0) == "not_shown"
    assert set(h6.READINGS) == {"holds", "not_shown", "uniform_better"}


def test_the_budgets_cycles():
    assert [h6.cycle_of(b) for b in h6.BUDGETS] == [0, 1, 2, 3, 4]
    with pytest.raises(ValueError, match="not a budget"):
        h6.cycle_of(20)


def test_the_one_sided_p_value_and_holm():
    assert h6.one_sided_p(np.array([0.1, 0.2, -0.1, 0.0])) == pytest.approx(3 / 5)
    assert h6.one_sided_p(np.full(99, 0.5)) == pytest.approx(1 / 100)
    adjusted = h6.holm({28: 0.01, 39: 0.04, 50: 0.03})
    assert adjusted == pytest.approx({28: 0.03, 50: 0.06, 39: 0.06})
    assert h6.holm({28: 0.6, 39: 0.5}) == pytest.approx({39: 1.0, 28: 1.0})
    assert h6.holm({}) == {}


def _predictions(rng, seeds, n, errors):
    """Predictions of ``seeds`` heads on ``n`` images of 6 classes, each image wrong with the
    probability ``errors``."""
    y = np.tile(np.arange(6), n // 6)
    pred = np.tile(y, (seeds, 1))
    wrong = rng.random(pred.shape) < errors
    pred[wrong] = (pred[wrong] + rng.integers(1, 6, wrong.sum())) % 6
    return y, pred.astype(np.int8)


def test_the_difference_is_the_registered_interval():
    rng = np.random.default_rng(1)
    y, pa = _predictions(rng, 4, 60, 0.1)
    _, pb = _predictions(rng, 4, 60, 0.3)
    groups = np.array([f"g{k // 3}" for k in range(60)])
    out = h6.difference(pa, pb, y, groups, B=300, seed=7)
    ci = group_tools.two_way_bootstrap_by_group(pa, pb, y, 6, groups, B=300, seed=7)
    assert (out["estimate"], out["ci_low"], out["ci_high"]) == (ci["estimate"], ci["ci_low"],
                                                                ci["ci_high"])
    reps = pilot.fold_replicates({0: (pa, pb)}, y, groups, 6, 300, 7)[:, 0]
    assert out["p_one_sided"] == pytest.approx((1 + np.sum(reps <= 0)) / 301)
    assert out["units"] == 20 and out["per_seed"] == ci["per_set"]
    assert out["estimate"] > 0


def test_the_labels_acquired():
    class_of = {f"i{k}": k % 6 for k in range(60)}
    group_of = {f"i{k}": f"g{k // 2}" for k in range(60)}
    ids = [f"i{k}" for k in range(60)]
    acquired = {s: {0: [ids[:b] for b in h6.BUDGETS]} for s in h6.STRATEGIES}
    out = h6.acquisition(acquired, class_of, group_of)
    first = out[0]["typiclust"]                            # i0..i5: one per class, 3 groups
    assert out[0]["budget"] == 6 and first["class_imbalance"] == 0.0
    assert first["units"] == 3 and first["labels_sharing_a_group"] == 1.0
    seventeen = out[1]["random"]                           # i0..i16: 9 groups, i16 alone
    assert seventeen["units"] == 9 and seventeen["labels_sharing_a_group"] == pytest.approx(16 / 17)
    shares = np.bincount([k % 6 for k in range(17)], minlength=6) / 17
    assert seventeen["class_imbalance"] == pytest.approx(0.5 * np.abs(shares - 1 / 6).sum())
    bad = {s: {0: [ids[:b] for b in (6, 16, 28, 39, 50)]} for s in h6.STRATEGIES}
    with pytest.raises(ValueError, match="holds 16 labels at cycle 1"):
        h6.acquisition(bad, class_of, group_of)


def _run(versions, promoted, champion, strategy="typiclust", seed=0):
    cycles = [{"cycle": 0, "labels": 6, "challenger": versions[0], "decision": None,
               "conclusion": None, "failing_criteria": None, "promoted": None}]
    for c in range(1, h6.CYCLES + 1):
        cycles.append({"cycle": c, "labels": h6.BUDGETS[c], "challenger": versions[c],
                       "decision": "promote_B" if promoted[c - 1] else "keep_A",
                       "conclusion": "shown" if promoted[c - 1] else "not_shown",
                       "failing_criteria": None if promoted[c - 1] else "gain,class_a",
                       "promoted": promoted[c - 1]})
    return {"cycles": cycles, "champion": champion, "strategy": strategy, "seed": seed}


def test_the_gate_s_decisions_and_the_last_champions():
    runs = {"typiclust": {0: _run([1, 2, 3, 4, 5], [True, False, False, False], 2),
                          1: _run([1, 2, 3, 4, 5], [False] * 4, 1)},
            "random": {0: _run([1, 2, 3, 4, 5], [True, True, False, False], 3),
                       1: _run([1, 2, 3, 4, 5], [False, False, False, True], 5)}}
    gate = h6.gate_decisions(runs)
    assert [row["budget"] for row in gate] == [17, 28, 39, 50]
    assert gate[0]["typiclust"] == {"promoted": 1, "decisions": {"promote_B": 1, "keep_A": 1},
                                    "conclusions": {"shown": 1, "not_shown": 1},
                                    "failing_criteria": {"gain": 1, "class_a": 1}}
    assert gate[3]["random"]["promoted"] == 1 and gate[3]["typiclust"]["promoted"] == 0
    y = np.tile(np.arange(6), 2)
    right, wrong = y.copy(), (y + 1) % 6
    pred = {s: np.stack([np.stack([right if (k, c) in {(0, 1), (1, 0), (0, 2), (1, 4)} else
                                   wrong for c in range(h6.CYCLES + 1)]) for k in range(2)])
            for s in h6.STRATEGIES}
    last = h6.last_champions(runs, pred, y, seeds=(0, 1))
    assert last["typiclust"]["cycles"] == [1, 0] and last["typiclust"]["budgets"] == [17, 6]
    assert last["typiclust"]["macro_f1_mean"] == 1.0
    assert last["random"]["cycles"] == [2, 4] and last["random"]["macro_f1_mean"] == 1.0


def _analysable(rng, seeds=(0, 1, 2), n=36):
    y = np.tile(np.arange(6), n // 6)
    groups = np.array([f"g{k // 2}" for k in range(n)])
    ids = [f"t{k:03d}" for k in range(n)]
    pred, probs = {}, {}
    for s, error in (("typiclust", 0.1), ("random", 0.3)):
        p = np.zeros((len(seeds), h6.CYCLES + 1, n), dtype=np.int8)
        for c in range(h6.CYCLES + 1):
            _, p[:, c] = _predictions(rng, len(seeds), n, error if c else 0.0)
        pred[s] = p
        onehot = np.eye(6)[p.astype(int)] * 0.9 + 0.1 / 6
        probs[s] = onehot
    pred["random"][:, 0] = pred["typiclust"][:, 0]
    probs["random"][:, 0] = probs["typiclust"][:, 0]
    # the strategies' runs differ: TypiClust's first challenger is promoted, uniform draws' not
    runs = {"typiclust": {seed: _run([1, 2, 3, 4, 5], [True, False, False, False], 2,
                                     "typiclust", seed) for seed in seeds},
            "random": {seed: _run([1, 2, 3, 4, 5], [False] * 4, 1, "random", seed)
                       for seed in seeds}}
    pool = [f"p{k}" for k in range(60)]
    acquired = {s: {seed: [pool[:b] for b in h6.BUDGETS] for seed in seeds}
                for s in h6.STRATEGIES}
    class_of = {i: k % 6 for k, i in enumerate(pool)}
    group_of = {i: f"q{k // 3}" for k, i in enumerate(pool)}
    return pred, probs, y, groups, ids, runs, acquired, class_of, group_of


def test_the_analysis_on_predictions_whose_answer_is_known(monkeypatch):
    monkeypatch.setattr(h6, "BOOTSTRAP_B", 200)
    monkeypatch.setattr(h6, "SPREAD_SEEDS", (5, 6))
    rng = np.random.default_rng(3)
    pred, probs, y, groups, ids, runs, acquired, class_of, group_of = _analysable(rng)
    out = h6.analyse(pred, probs, y, groups, ids, runs, acquired, class_of, group_of,
                     seeds=(0, 1, 2))
    f1 = {s: protocol.macro_f1_rows(pred[s][:, 1], y, 6) for s in h6.STRATEGIES}
    primary = out["primary"]
    assert primary["estimate"] == pytest.approx(float(np.mean(f1["typiclust"] - f1["random"])))
    ci = group_tools.two_way_bootstrap_by_group(pred["typiclust"][:, 1], pred["random"][:, 1],
                                                y, 6, groups, B=200, seed=2026)
    assert (primary["ci_low"], primary["ci_high"]) == (ci["ci_low"], ci["ci_high"])
    assert primary["reading"] == h6.reading(ci["ci_low"], ci["ci_high"])
    assert primary["reading_text"] == h6.READINGS[primary["reading"]]
    spread = [group_tools.two_way_bootstrap_by_group(pred["typiclust"][:, 1],
                                                     pred["random"][:, 1], y, 6, groups, B=200,
                                                     seed=s) for s in (5, 6)]
    assert primary["bounds_spread"]["seeds"] == [5, 6]
    assert primary["bounds_spread"]["ci_low"] == [min(r["ci_low"] for r in spread),
                                                  max(r["ci_low"] for r in spread)]
    assert out["same_heads_at_6_labels"] is True
    assert [r["budget"] for r in out["secondary_budgets"]] == [28, 39, 50]
    adjusted = h6.holm({r["budget"]: r["p_one_sided"] for r in out["secondary_budgets"]})
    for r in out["secondary_budgets"]:
        assert r["p_holm"] == pytest.approx(adjusted[r["budget"]])
        assert r["holds_after_holm"] == (primary["reading"] == "holds"
                                         and adjusted[r["budget"]] < 0.025)
        ci_b = group_tools.two_way_bootstrap_by_group(
            pred["typiclust"][:, h6.cycle_of(r["budget"])],
            pred["random"][:, h6.cycle_of(r["budget"])], y, 6, groups, B=200, seed=2026)
        assert (r["ci_low"], r["ci_high"]) == (ci_b["ci_low"], ci_b["ci_high"])
    assert [r["budget"] for r in out["learning_curves"]] == list(h6.BUDGETS)
    assert out["learning_curves"][1]["typiclust"]["macro_f1_mean"] == pytest.approx(
        f1["typiclust"].mean())
    assert out["learning_curves"][1]["random"]["macro_f1_sd"] == pytest.approx(
        f1["random"].std(ddof=1))
    first = group_tools.representatives(ids, groups)
    assert out["one_image_per_group"]["images"] == len(first) == 18
    one = protocol.two_way_bootstrap(pred["typiclust"][:, 1][:, first],
                                     pred["random"][:, 1][:, first], y[first], 6, B=200,
                                     seed=2026)
    assert out["one_image_per_group"]["ci_low"] == one["ci_low"]
    by_image = protocol.two_way_bootstrap(pred["typiclust"][:, 1], pred["random"][:, 1], y, 6,
                                          B=200, seed=2026)
    assert out["interval_by_image"]["ci_high"] == by_image["ci_high"]
    ece = np.mean([protocol.expected_calibration_error(p, y) for p in probs["random"][:, 1]])
    assert out["calibration_at_primary_budget"]["random"]["ece_mean"] == pytest.approx(ece)
    assert out["last_champions"]["typiclust"]["cycles"] == [1, 1, 1]
    assert out["last_champions"]["random"]["cycles"] == [0, 0, 0]
    assert out["gate"][0]["typiclust"]["promoted"] == 3 and out["gate"][0]["random"]["promoted"] == 0
    json.dumps(out, allow_nan=False)


def test_the_other_budgets_are_said_to_hold_only_after_h6(monkeypatch):
    monkeypatch.setattr(h6, "BOOTSTRAP_B", 200)
    monkeypatch.setattr(h6, "SPREAD_SEEDS", (5,))
    rng = np.random.default_rng(8)
    pred, probs, y, groups, ids, runs, acquired, class_of, group_of = _analysable(rng)
    # uniform draws' heads as good as TypiClust's at 17 labels, far worse after
    pred["random"][:, 1] = pred["typiclust"][:, 1]
    for c in range(2, h6.CYCLES + 1):
        pred["typiclust"][:, c] = y
        _, pred["random"][:, c] = _predictions(rng, 3, len(y), 0.5)
    out = h6.analyse(pred, probs, y, groups, ids, runs, acquired, class_of, group_of,
                     seeds=(0, 1, 2))
    assert out["primary"]["reading"] == "not_shown"
    assert any(r["p_holm"] < 0.025 for r in out["secondary_budgets"])
    assert not any(r["holds_after_holm"] for r in out["secondary_budgets"])


def test_the_analysis_refuses_inputs_of_another_shape(monkeypatch):
    monkeypatch.setattr(h6, "BOOTSTRAP_B", 50)
    rng = np.random.default_rng(4)
    pred, probs, y, groups, ids, runs, acquired, class_of, group_of = _analysable(rng)
    short = {**pred, "random": pred["random"][:, :3]}
    with pytest.raises(ValueError, match="random: predictions"):
        h6.analyse(short, probs, y, groups, ids, runs, acquired, class_of, group_of,
                   seeds=(0, 1, 2))
    with pytest.raises(ValueError, match="not those of the seeds"):
        h6.analyse(pred, probs, y, groups, ids, runs, acquired, class_of, group_of,
                   seeds=(0, 1, 5))
    with pytest.raises(ValueError, match="image ids"):
        h6.analyse(pred, probs, y, groups, ids[:-1], runs, acquired, class_of, group_of,
                   seeds=(0, 1, 2))


def test_the_runner_s_checks(tmp_path, monkeypatch):
    import run_loop_h6_neu as runner

    locked = runner.locked_versions()
    monkeypatch.delenv("STEELDEFECT_WORKSPACE_ROOT", raising=False)
    assert runner.check_environment(dict(locked)) == locked
    with pytest.raises(runner.Stop, match="not the lock's"):
        runner.check_environment({**locked, "mlflow": "3.10.1"})
    monkeypatch.setenv("STEELDEFECT_WORKSPACE_ROOT", str(tmp_path))
    with pytest.raises(runner.Stop, match="another checkout"):
        runner.check_environment(dict(locked))
    plan = tmp_path / "PROTOCOL_H6.md"
    plan.write_bytes(b"# H6\n\nthe protocol\n\n## Notes after the run\n\nnotes\n")
    digest = runner.protocol_sha256(str(plan))
    assert digest == hashlib.sha256(b"# H6\n\nthe protocol\n").hexdigest()
    plan.write_bytes(b"# H6\n\nthe protocol\n\n## Notes after the run\n\nother notes\n")
    assert runner.protocol_sha256(str(plan)) == digest
    for text in (b"# H6\n", b"# H6\n\n## Notes after the run\n\n## Notes after the run\n"):
        plan.write_bytes(text)
        with pytest.raises(runner.Stop, match="exactly once"):
            runner.protocol_sha256(str(plan))
    with pytest.raises(runner.Stop, match="GB free"):
        runner.check_disk(str(tmp_path), minimum=10 ** 18)


def test_nothing_of_an_earlier_run_may_exist(tmp_path, monkeypatch):
    import run_loop_h6_neu as runner

    paths = {name: tmp_path / name for name in ("RUNS", "RECORDS", "PREDICTIONS", "READ_RECORD",
                                                "SUMMARY")}
    for name, path in paths.items():
        monkeypatch.setattr(runner, name, str(path))
    runner.check_folder(str(paths["RUNS"]))
    for name, path in paths.items():
        path.mkdir() if name == "RUNS" else path.write_bytes(b"x")
        with pytest.raises(runner.Stop, match="an earlier run left it"):
            runner.check_folder(str(paths["RUNS"]))
        path.rmdir() if name == "RUNS" else path.unlink()


def test_the_runner_wants_the_whole_checkout_committed_and_pushed(monkeypatch):
    import run_loop_h6_neu as runner

    calls = []
    answers = {"ls-files": "tracked\n", "status": "", "rev-parse": "abc\n",
               "branch": "  origin/feat/h6-protocol\n"}

    def fake(*args, a=answers):
        calls.append(args)
        return a[args[0]]

    monkeypatch.setattr(runner, "_git", fake)
    assert runner.check_committed_and_pushed()["remote_branches"] == ["origin/feat/h6-protocol"]
    listed = [args[-1] for args in calls if args[0] == "ls-files"]
    assert listed == [runner.PROTOCOL_FILE, *runner.CODE, *runner.ARTEFACTS]
    assert ("status", "--porcelain", "--untracked-files=no") in calls
    for key, value, message in (("ls-files", "", "commit the protocol"),
                                ("status", " M steeldefect_loop/oracle.py\n", "commit the protocol"),
                                ("branch", "", "push the commit")):
        changed = {**answers, key: value}
        monkeypatch.setattr(runner, "_git", lambda *args, a=changed: a[args[0]])
        with pytest.raises(runner.Stop, match=message):
            runner.check_committed_and_pushed()


def test_the_runs_are_checked_whole_before_the_read():
    import run_loop_h6_neu as runner

    def runs_of(**change):
        runs = {s: {seed: _run([1, 2, 3, 4, 5], [False] * 4, 1, s, seed) for seed in (0, 1)}
                for s in h6.STRATEGIES}
        acquired = {s: {seed: [[f"p{k}" for k in range(b)] for b in h6.BUDGETS]
                        for seed in (0, 1)} for s in h6.STRATEGIES}
        for key, value in change.items():
            if key == "acquired":
                acquired["random"][1] = value
            else:
                runs["random"][1][key] = value
        return runs, acquired

    runner.check_runs(*runs_of(), seeds=(0, 1))
    bad = _run([1, 2, 3, 4, 5], [False] * 4, 1, "random", 1)["cycles"]
    for change, message in (({"strategy": "typiclust"}, "filed as random seed 1"),
                            ({"seed": 7}, "filed as random seed 1"),
                            ({"cycles": bad[:4]}, "not the schedule's"),
                            ({"cycles": [{**r, "labels": r["labels"] + (r["cycle"] == 1)}
                                         for r in bad]}, "not the schedule's"),
                            ({"cycles": [{**r, "challenger": 1} for r in bad]}, "versions"),
                            ({"acquired": [["p0"]] * 5}, "training images")):
        with pytest.raises(runner.Stop, match=message):
            runner.check_runs(*runs_of(**change), seeds=(0, 1))
    with pytest.raises(runner.Stop, match="not those of the seeds"):
        runner.check_runs(*runs_of(), seeds=(0, 1, 2))


def test_the_read_refuses_a_run_without_its_registry(tmp_path):
    import run_loop_h6_neu as runner

    runs = {s: {0: _run([1, 2, 3, 4, 5], [False] * 4, 1, s, 0)} for s in h6.STRATEGIES}
    with pytest.raises(RuntimeError, match="holds no registry"):
        runner.read_test(str(tmp_path), runs, np.zeros((3, 4), dtype=np.float32), (0,),
                         runner.MODEL_NAME)


def test_the_read_refuses_a_head_without_the_schedule_s_labels(tmp_path, monkeypatch):
    import contextlib

    import run_loop_h6_neu as runner
    from steeldefect_loop import loop

    # MLflow kept off the repository even if the patch below did not take
    for name in ("MLFLOW_TRACKING_URI", "MLFLOW_REGISTRY_URI"):
        monkeypatch.setenv(name, f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    runs = {s: {0: _run([1, 2, 3, 4, 5], [False] * 4, 1, s, 0)} for s in h6.STRATEGIES}
    for s in h6.STRATEGIES:
        (tmp_path / f"{s}-s00" / "registry").mkdir(parents=True)
        (tmp_path / f"{s}-s00" / "registry" / "mlflow.db").write_bytes(b"")
    head = types.SimpleNamespace(n_labeled=6, predict_proba=lambda X: np.full((len(X), 6), 1 / 6))
    monkeypatch.setattr(loop, "local_registry", lambda folder: contextlib.nullcontext())
    import mlflow.sklearn        # the real module, not the lazy loader that stands for it

    monkeypatch.setattr(mlflow.sklearn, "load_model", lambda uri: head)
    with pytest.raises(RuntimeError, match="holds 6 labels, not 17"):
        runner.read_test(str(tmp_path), runs, np.zeros((3, 4), dtype=np.float32), (0,),
                         runner.MODEL_NAME)


def test_the_run_stops_before_any_loop_on_classes_that_differ(tmp_path, monkeypatch):
    import run_loop_h6_neu as runner

    names, y, frames, matched, X, read = _folder_inputs()
    where = np.flatnonzero(matched["subset"] == "test")
    y = y.copy()
    y[where[0]] = (y[where[0]] + 1) % 6
    monkeypatch.setattr(runner, "check_environment", lambda: runner.locked_versions())
    monkeypatch.setattr(runner, "load_inputs",
                        lambda root, manifest_dir: (names, y, frames, matched, X, read))
    monkeypatch.setattr(runner, "run_loops", lambda *a, **k: pytest.fail("a loop ran"))
    with pytest.raises(runner.Stop, match="classes differ"):
        runner.run(argparse.Namespace(neu_root=None, manifest=None, check=False,
                                      analyse_only=False))


def test_the_runs_records_round_trip(tmp_path):
    import run_loop_h6_neu as runner

    runs = {s: {seed: _run([1, 2, 3, 4, 5], [False] * 4, 1, s, seed) for seed in (0, 3)}
            for s in h6.STRATEGIES}
    acquired = {s: {seed: [[f"p{k}" for k in range(b)] for b in h6.BUDGETS] for seed in (0, 3)}
                for s in h6.STRATEGIES}
    path = tmp_path / "records.json"
    digest = runner.save_records(runs, acquired, str(path))
    assert digest == hashlib.sha256(path.read_bytes()).hexdigest()
    assert runner.load_records(str(path)) == (runs, acquired)


def test_the_loop_s_configuration_is_the_protocol_s(monkeypatch, tmp_path):
    import run_loop_h6_neu as runner
    from steeldefect_loop import loop

    seen = []

    class Seen(Exception):
        pass

    def capture(store, world, oracle, config, experiment_id):
        seen.append(config)
        raise Seen

    monkeypatch.setattr(loop, "run", capture)
    frames, world, oracle, *_ = _ci_world()
    with pytest.raises(Seen):
        runner.run_loops(world, oracle, frames, str(tmp_path), h6.SEEDS, runner.MODEL_NAME,
                         runner.GATE)
    config = seen[0]
    assert (config.strategy, config.seed, config.initial_per_class, config.batch,
            config.cycles) == ("typiclust", 0, 1, 11, 4)
    assert config.model_name == "steeldefect_perception"
    assert Path(config.gate_config) == ROOT / "steeldefect_loop" / "gate_neu.yaml"


def test_the_loaded_modules_skip_relative_and_missing_files(monkeypatch):
    import sys

    import run_loop_h6_neu as runner

    monkeypatch.setitem(sys.modules, "h6_relative", types.SimpleNamespace(__file__="_ops.py"))
    monkeypatch.setitem(sys.modules, "h6_missing", types.SimpleNamespace(
        __file__=str(ROOT / "steeldefect_loop" / "no_such_module.py")))
    found = runner.loaded_modules()
    assert "steeldefect_loop/h6.py" in found and "experiments/neu/run_loop_h6_neu.py" in found
    assert not any(name.endswith(("_ops.py", "no_such_module.py")) for name in found)
    assert found["steeldefect_loop/h6.py"] == hashlib.sha256(
        (ROOT / "steeldefect_loop" / "h6.py").read_bytes()).hexdigest()


def test_the_backbone_s_uri_is_the_backbone_s_own():
    import run_loop_h6_neu as runner
    from steeldefect_perception.backbones import Dinov2Backbone

    own = Dinov2Backbone.model_uri.fget(types.SimpleNamespace(name=Dinov2Backbone.name))
    assert runner.dinov2_uri() == own and own.startswith("dinov2_vits14:")


def test_the_test_s_structure_and_classes_are_checked():
    import run_loop_h6_neu as runner
    from steeldefect_simulator import manifest

    subset = np.array(["pool", "test", "test", "test"])
    matched = {"subset": subset, "group": np.array(["a", "b", "b", "c"]),
               "image_id": np.array(["i0", "i1", "i2", "i3"])}
    with pytest.raises(runner.Stop, match="2 units"):
        runner.test_images(matched)
    frames = manifest.read()
    test = frames["images"][frames["images"]["subset"] == "test"].head(4)
    names = sorted(frames["images"]["class_name"].unique())
    y = [names.index(c) for c in test["class_name"]]
    runner.check_test_classes(frames, list(test["image_id"]), y)
    with pytest.raises(runner.Stop, match="classes differ"):
        runner.check_test_classes(frames, list(test["image_id"]), [(k + 1) % 6 for k in y])


def _ci_world():
    from steeldefect_loop import ci_embeddings
    from steeldefect_loop.oracle import Oracle
    from steeldefect_loop.world import from_manifest
    from steeldefect_simulator import manifest

    frames = manifest.read()
    world = from_manifest(frames, ci_embeddings.synthetic_vectors(frames),
                          ci_embeddings.CI_BACKBONE, ci_embeddings.CI_SOURCE)
    return frames, world, Oracle.from_manifest(frames)


def _folder_inputs():
    """``load_inputs``'s answer on the CI's world: the manifest's images in the folder's order
    (by file name, not by image_id), with their synthetic vectors."""
    from steeldefect_loop import ci_embeddings
    from steeldefect_simulator import manifest

    frames = manifest.read()
    vectors = ci_embeddings.synthetic_vectors(frames)
    images = frames["images"].sort_values("file", kind="mergesort")
    names = sorted(images["class_name"].unique())
    matched = {"subset": images["subset"].to_numpy().astype(str),
               "group": images["group"].to_numpy().astype(str),
               "image_id": images["image_id"].to_numpy().astype(str)}
    X = np.stack([vectors[i] for i in matched["image_id"]])
    y = images["class_name"].map({c: k for k, c in enumerate(names)}).to_numpy()
    read = {"cache": {"file": "ci", "array_sha256": "ci", "origin": "ci"},
            "images": {"count": len(y), "sha256": "ci"}, "manifest_source_version": "ci"}
    return names, y, frames, matched, X, read


@pytest.mark.e2e
def test_the_runner_s_run_and_its_analysis_only_path_on_the_ci_s_world(tmp_path, monkeypatch):
    import mlflow

    import run_loop_h6_neu as runner
    from steeldefect_loop import loop
    from steeldefect_platform.contract import DECISIONS_TABLE
    from steeldefect_platform.storage import SQLiteStore

    # the repository's own outputs must stay as they are: everything goes to tmp_path
    real = {name: getattr(runner, name) for name in ("RUNS", "RECORDS", "PREDICTIONS",
                                                       "READ_RECORD", "SUMMARY")}
    untouched = {name: (Path(path).exists(), Path(path).stat().st_mtime_ns
                        if Path(path).exists() else None) for name, path in real.items()}
    for name, value in (("SEEDS", (0, 1)), ("CYCLES", 1), ("BUDGETS", (6, 17)),
                        ("SECONDARY_BUDGETS", ()), ("BOOTSTRAP_B", 100), ("SPREAD_SEEDS", (2027,))):
        monkeypatch.setattr(h6, name, value)
    paths = {"RUNS": tmp_path / "h6", "RECORDS": tmp_path / "runs.json",
             "PREDICTIONS": tmp_path / "pred.npz", "READ_RECORD": tmp_path / "read.json",
             "SUMMARY": tmp_path / "summary.json"}
    for name, path in paths.items():
        monkeypatch.setattr(runner, name, str(path))
    monkeypatch.setattr(runner, "check_environment", lambda: runner.locked_versions())
    inputs = _folder_inputs()
    monkeypatch.setattr(runner, "load_inputs", lambda root, manifest_dir: inputs)
    calls = []
    answers = {"ls-files": "tracked\n", "status": "", "rev-parse": "abc\n",
               "branch": "  origin/feat/h6-protocol\n"}
    monkeypatch.setattr(runner, "_git", lambda *args: calls.append(args) or answers[args[0]])
    args = argparse.Namespace(neu_root=None, manifest=None, check=False, analyse_only=False)
    summary = runner.run(args)

    written = json.loads(paths["SUMMARY"].read_text(encoding="utf-8"),
                         parse_constant=lambda c: pytest.fail(f"non-finite {c}"))
    assert written["results"] == summary["results"]
    assert set(summary["code"]["files"]) == set(runner.CODE)
    assert "steeldefect_loop/h6.py" in summary["modules"]
    names, y_all, frames, matched, X, read = inputs
    where = np.flatnonzero(matched["subset"] == "test")
    with np.load(paths["PREDICTIONS"]) as saved:
        saved = {k: saved[k] for k in saved.files}
    assert list(saved["image_id"]) == list(matched["image_id"][where])      # the folder's order
    classes = frames["images"].set_index("image_id")["class_name"]
    assert list(saved["y"]) == [names.index(classes[i]) for i in saved["image_id"]]
    assert list(saved["seeds"]) == [0, 1] and saved["typiclust_pred"].shape == (2, 2, 360)
    assert saved["random_probs"].dtype == np.float64
    gate_sha = hashlib.sha256((ROOT / runner.GATE_FILE).read_bytes()).hexdigest()
    for s in h6.STRATEGIES:
        for k, seed in enumerate((0, 1)):
            run = summary["runs"][s][seed]
            assert (run["strategy"], run["seed"]) == (s, seed)
            assert [len(ids) for ids in summary["acquired"][s][seed]] == [6, 17]
            assert list(saved[f"{s}_versions"][k]) == [r["challenger"] for r in run["cycles"]]
            store = SQLiteStore(paths["RUNS"] / f"{s}-s{seed:02d}" / "store")
            try:
                jobs = store.query(f"SELECT job_json FROM {DECISIONS_TABLE} WHERE event = 'decision'")
            finally:
                store.close()
            assert [json.loads(j)["config_sha256"] for j in jobs["job_json"]] == [gate_sha]
    assert summary["acquired"]["typiclust"][0][0] == summary["acquired"]["random"][0][0]
    assert summary["test_read"]["heads"] == 8 and summary["test_read"]["units"] == 208
    assert summary["test_read"]["predictions"]["sha256"] == hashlib.sha256(
        paths["PREDICTIONS"].read_bytes()).hexdigest()
    assert summary["test_read"]["records"]["sha256"] == hashlib.sha256(
        paths["RECORDS"].read_bytes()).hexdigest()
    assert summary["results"]["same_heads_at_6_labels"] is True
    assert summary["results"]["primary"]["reading"] in h6.READINGS
    listed = [a[-1] for a in calls if a[0] == "ls-files"]
    assert set(listed) == {runner.PROTOCOL_FILE, *runner.CODE, *runner.ARTEFACTS}
    # the checkout was checked before the runs and again before the read
    assert calls.count(("status", "--porcelain", "--untracked-files=no")) == 2
    # the saved predictions are the heads': one head read again from its registry
    run = summary["runs"]["random"][1]
    with loop.local_registry(paths["RUNS"] / "random-s01" / "registry"):
        head = mlflow.sklearn.load_model(
            f"models:/{runner.MODEL_NAME}/{run['cycles'][1]['challenger']}")
    world = _ci_world()[1]
    again = head.predict_proba(world.vectors[world.rows_of(saved["image_id"])]).argmax(axis=1)
    np.testing.assert_array_equal(saved["random_pred"][1, 1], again)
    # a second run refuses to start, and the analysis-only path gives the same numbers
    with pytest.raises(runner.Stop, match="an earlier run left it"):
        runner.run(args)
    paths["SUMMARY"].unlink()
    again = runner.run(argparse.Namespace(neu_root=None, manifest=None, check=False,
                                          analyse_only=True))
    assert again["analysed_only"] is True and again["results"] == summary["results"]
    paths["RECORDS"].write_bytes(paths["RECORDS"].read_bytes() + b" ")
    paths["SUMMARY"].unlink()
    with pytest.raises(runner.Stop, match="not the ones the run wrote"):
        runner.run(argparse.Namespace(neu_root=None, manifest=None, check=False,
                                      analyse_only=True))
    for name, path in real.items():
        assert (Path(path).exists(), Path(path).stat().st_mtime_ns
                if Path(path).exists() else None) == untouched[name], f"{name} was written"


def test_the_published_initial_sets_and_uniform_arm_are_replayed():
    """The code of today asks for the images that the run asked for. TypiClust's picks need the
    embeddings, which are not in the repository: its module and the training node's are
    frozen, and ``test_loop.py`` checks what the loop hands to it."""
    from steeldefect_loop.oracle import Oracle
    from steeldefect_simulator import manifest

    frames = manifest.read()
    images, oracle = frames["images"], Oracle.from_manifest(frames)
    pool = sorted(images.loc[images["subset"] == "pool", "image_id"])
    acquired = json.loads(SUMMARY.read_text(encoding="utf-8"))["acquired"]
    for seed in h6.SEEDS:
        by_cycle = acquired["random"][str(seed)]
        labeled = set(oracle.initial_set(h6.INITIAL_PER_CLASS, seed))
        assert labeled == set(by_cycle[0]) == set(acquired["typiclust"][str(seed)][0])
        for cycle in range(1, h6.CYCLES + 1):
            mask = np.array([i in labeled for i in pool])
            labeled |= {pool[k] for k in selection.uniform(mask, h6.BATCH, seed)}
            assert labeled == set(by_cycle[cycle]), (seed, cycle)


def test_the_protocol_holds_no_placeholder():
    import run_loop_h6_neu as runner

    text = Path(runner.PROTOCOL).read_text(encoding="utf-8").split(runner.NOTES_MARK)[0]
    assert "⟦" not in text and "⟧" not in text


def test_the_tracked_summary_follows_the_protocol_and_the_frozen_code():
    import run_loop_h6_neu as runner

    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    assert summary["protocol"]["sha256"] == runner.protocol_sha256()
    # a summary written before the migration names the files where they were then
    for name in FROZEN:
        key, digest = provenance.lookup(summary["code"]["files"], name)
        assert digest == provenance.expected_digest(key), f"{name} changed since the run"
    assert summary["results"]["primary"]["reading"] in h6.READINGS
    assert summary["design"]["seeds"] == list(h6.SEEDS)
