"""The pilot's code (PILOT.md): folds built like the test, the loop's schedule, the analysis on
predictions whose answer is known, the pilot's own uncertainty against the registered analysis,
the power and the rule, and the runner's checks. The schedule runs on synthetic vectors drawn
for the manifest's pool."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from steeldefect_loop import ci_embeddings, pilot, selection
from steeldefect_loop.oracle import Oracle
from steeldefect_perception import groups as group_tools
from steeldefect_perception import protocol
from steeldefect_perception.head import PerceptionHead
from steeldefect_simulator import manifest

ROOT = Path(__file__).resolve().parents[2]
CLASSES = ("crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches")


@pytest.fixture(scope="module")
def pool():
    frames = manifest.read()
    vectors = ci_embeddings.synthetic_vectors(frames)
    images = frames["images"]
    images = images[images["subset"] == "pool"].sort_values("image_id")
    X = np.stack([vectors[i] for i in images["image_id"]])
    y = images["class_name"].map({c: k for k, c in enumerate(CLASSES)}).to_numpy()
    return X, y, images["group"].to_numpy(), images["image_id"].to_numpy()


def test_the_plan_s_constants():
    assert (pilot.N_FOLDS, pilot.FOLD_SEED, pilot.PILOT_SEEDS, pilot.CANDIDATE_BUDGETS,
            pilot.LARGEST_TEST_UNIT) == (3, 2026, tuple(range(1000, 1020)), (17, 28, 39, 50), 13)
    assert (pilot.INITIAL_PER_CLASS, pilot.BATCH, pilot.CYCLES) == (1, 11, 8)
    assert (pilot.POWER_SEEDS, pilot.RULE_SEEDS, pilot.EXPECTATION_FLOOR) == ((10, 20), 20, 0.5)
    assert (pilot.GROUP_BOOTSTRAP_B, pilot.PILOT_BOOTSTRAP_B, pilot.BOOTSTRAP_SEED) == (
        1000, 2000, 2026)


def test_folds_keep_each_group_whole_and_the_test_s_largest_unit_as_a_ceiling(pool):
    _, y, groups, _ = pool
    folds = pilot.group_folds(groups, y)
    assert set(folds) == set(range(-1, pilot.N_FOLDS))
    names, sizes = np.unique(groups, return_counts=True)
    for g, n in zip(names, sizes):
        assert len(set(folds[groups == g])) == 1
        assert (folds[groups == g][0] == -1) == (n > pilot.LARGEST_TEST_UNIT)
    assert sorted(sizes[sizes > 13].tolist()) == [14, 14, 22, 23, 23, 43, 107]
    np.testing.assert_array_equal(folds, pilot.group_folds(groups, y))
    structure = pilot.fold_structure(folds, y, groups, 6)
    assert sum(r["images"] for r in structure) == 1080
    assert structure[0]["fold"] == -1 and structure[0]["images"] == 246
    for r in structure[1:]:
        assert r["effective_units"] <= r["units"]
    # the plan's numbers: three pseudo-tests of 278 images and 194 units, pseudo-pools of 802
    assert [r["images"] for r in structure[1:]] == [278, 278, 278]
    assert [r["units"] for r in structure[1:]] == [194, 194, 194]
    assert [round(r["effective_units"], 1) for r in structure[1:]] == [124.7, 124.7, 121.1]
    assert [r["per_class"] for r in structure[1:]] == [[60, 54, 60, 23, 60, 21],
                                                       [60, 53, 60, 23, 60, 22],
                                                       [60, 54, 60, 23, 60, 21]]


def test_a_fold_counts_each_image_under_its_own_class():
    y = np.array([0] * 4 + [1] * 2 + [0, 1])
    groups = np.array(["g"] * 6 + ["a", "b"])        # g: 4 of class 0 and 2 of class 1
    folds = pilot.group_folds(groups, y, n_folds=2, largest=10)
    assert folds[6] != folds[0] and folds[7] != folds[0]   # the class-1 image joins the other


def test_effective_units():
    assert pilot.effective_units([1, 1, 1, 1]) == 4.0
    assert pilot.effective_units([2, 2]) == 2.0
    assert pilot.effective_units([3, 1]) == pytest.approx(16 / 10)


def test_the_initial_set_is_the_oracle_s_draw_for_draw(pool):
    _, y, _, image_id = pool
    oracle = Oracle(dict(zip(image_id, y.tolist())), CLASSES, image_id, [])
    for seed in (1000, 1007, 1019):
        drawn = pilot.initial_set(y, np.arange(len(y)), 1, seed, 6)
        assert image_id[drawn].tolist() == oracle.initial_set(1, seed)


def test_the_schedule_is_the_loop_s(pool):
    X, y, groups, _ = pool
    folds = pilot.group_folds(groups, y)
    train, test = np.flatnonzero(folds != 0), np.flatnonzero(folds == 0)
    runs = {s: pilot.run_schedule(X, y, train, test, s, seed=1000, n_classes=6, cycles=2)
            for s in pilot.STRATEGIES}
    for s, cycles in runs.items():
        assert [c["budget"] for c in cycles] == [6, 17, 28]
        for before, after in zip(cycles, cycles[1:]):
            assert set(before["labeled"]) < set(after["labeled"])
        assert set(cycles[-1]["labeled"]) <= set(train)
        for c in cycles:                       # each head: the loop's, on every label so far
            head = PerceptionHead(6, "pilot", seed=1000).fit(X[c["labeled"]], y[c["labeled"]])
            np.testing.assert_array_equal(c["pred"], head.predict(X[test]))
            np.testing.assert_array_equal(c["test"], test)
    assert runs["typiclust"][0]["labeled"].tolist() == runs["random"][0]["labeled"].tolist()
    labeled = np.isin(train, runs["random"][0]["labeled"])
    picks, _ = selection.typiclust(X[train], labeled, 11, 1000, 1)
    new = set(runs["typiclust"][1]["labeled"]) - set(runs["typiclust"][0]["labeled"])
    assert new == set(train[picks].tolist())
    new = set(runs["random"][1]["labeled"]) - set(runs["random"][0]["labeled"])
    assert new == set(train[selection.uniform(labeled, 11, 1000)].tolist())
    with pytest.raises(ValueError, match="share images"):
        pilot.run_schedule(X, y, train, train[:5], "random", 1000, 6, cycles=0)


#: The images uniform draws' heads get wrong, per seed: one image in common.
WRONG = {1: (0, 1), 2: (1, 2)}


def _known_runs():
    """Two folds of 12 lone images (2 of each class); TypiClust's heads right everywhere,
    uniform draws' wrong on two images, one of them shared by the two seeds."""
    y = np.tile(np.repeat(np.arange(6), 2), 2)
    groups = np.array([f"u{k}" for k in range(24)])
    folds = np.repeat([0, 1], 12)
    seeds = (1, 2)
    runs = {}
    for f in (0, 1):
        test = np.flatnonzero(folds == f)
        for seed in seeds:
            wrong = y[test].copy()
            for k in WRONG[seed]:
                wrong[k] = (wrong[k] + 1) % 6
            for s, pred in (("typiclust", y[test]), ("random", wrong)):
                runs[(f, seed, s)] = [{"cycle": c, "budget": b, "labeled": np.arange(b),
                                       "test": test, "pred": pred.astype(np.int8)}
                                      for c, b in enumerate((6, 17))]
    return runs, y, groups, folds, seeds


def test_the_analysis_on_predictions_whose_answer_is_known(monkeypatch):
    monkeypatch.setattr(pilot, "GROUP_BOOTSTRAP_B", 400)
    monkeypatch.setattr(pilot, "PILOT_BOOTSTRAP_B", 200)
    runs, y, groups, folds, seeds = _known_runs()
    out = pilot.analyse(runs, y, groups, folds, 6, test_unit_sizes=[1] * 24, seeds=seeds)
    test = np.flatnonzero(folds == 0)
    per_seed = []
    for seed in seeds:
        wrong = y[test].copy()
        for k in WRONG[seed]:
            wrong[k] = (wrong[k] + 1) % 6
        per_seed.append(1.0 - protocol.macro_f1_rows(wrong[None], y[test], 6)[0])
    expected = float(np.mean(per_seed))
    row = out["per_budget"][1]
    assert row["budget"] == 17 and row["delta"] == pytest.approx(expected) and expected > 0
    assert row["sigma_seed"] == pytest.approx(np.std(per_seed, ddof=1))
    assert row["seeds_ahead"] == 4 and row["seeds_behind"] == 0
    for r in row["folds"]:
        assert r["delta"] == pytest.approx(expected)
        assert r["units"] == 12 and r["effective_units"] == 12.0
        assert r["test_var_one_seed"] > r["test_cov_two_seeds"] > 0   # one image in common
    # the seeds' part over S, and the test's part, scaled from 12 units to 24
    for S in (10, 20):
        parts = [(r["test_cov_two_seeds"] + (r["test_var_one_seed"] - r["test_cov_two_seeds"])
                  / S) * 12 / 24 for r in row["folds"]]
        assert row[f"se_{S}_seeds"] == pytest.approx(
            np.sqrt(row["sigma_seed"] ** 2 / S + np.mean(parts)))
    assert row["se_10_seeds"] > row["se_20_seeds"]
    # as the seeds grow without limit, the covariance of two seeds' differences alone
    unlimited = np.mean([r["test_cov_two_seeds"] * 12 / 24 for r in row["folds"]])
    assert row["se_unlimited_seeds"] == pytest.approx(np.sqrt(unlimited))
    assert row["se_unlimited_seeds"] < row["se_20_seeds"]
    for interval in out["fold_intervals"][0]["folds"]:
        assert interval["estimate"] == pytest.approx(expected)
        assert interval["half_width_ratio"] > 0
    recommendation = out["recommendation"]
    assert recommendation["candidates"] == [17] and recommendation["budget"] == 17
    assert recommendation["share_first"] == 1.0 and row["share_first"] == 1.0
    assert recommendation["power"] == row["power_20_seeds"]
    assert recommendation["expected_to_hold"] == (
        row["power_20_seeds_at_delta_minus_pilot_se"] >= pilot.EXPECTATION_FLOOR)
    assert out["test_effective_units"] == 24.0
    gate = out["gate_planning"][0]["random"]
    assert gate == {"discordance_median": 0.0, "gain_median": 0.0}


def _random_runs(seed=0, ahead=17):
    """Two folds of 24 images in units of one or two, three seeds, the budgets 6, 17 and 28:
    each head errs at random, TypiClust's less often than uniform draws' at the budget
    ``ahead`` and as often at the other."""
    rng = np.random.default_rng(seed)
    y = np.tile(np.arange(6), 8)
    groups = np.array([f"g{k // 2}" if k % 4 < 2 else f"u{k}" for k in range(48)])
    folds = np.repeat([0, 1], 24)
    seeds = (1, 2, 3)
    error = {("typiclust", 6): 0.5, ("random", 6): 0.5}
    for b in (17, 28):
        error[("typiclust", b)], error[("random", b)] = (0.15, 0.35) if b == ahead else (0.2, 0.2)
    runs = {}
    for f in (0, 1):
        test = np.flatnonzero(folds == f)
        for s_ in seeds:
            for s in pilot.STRATEGIES:
                cycles = []
                for c, b in enumerate((6, 17, 28)):
                    pred = y[test].copy()
                    wrong = rng.random(len(test)) < error[(s, b)]
                    pred[wrong] = (pred[wrong] + rng.integers(1, 6, wrong.sum())) % 6
                    cycles.append({"cycle": c, "budget": b, "labeled": np.arange(b),
                                   "test": test, "pred": pred.astype(np.int8)})
                runs[(f, s_, s)] = cycles
    return runs, y, groups, folds, seeds


def test_the_pilot_s_own_uncertainty_is_the_registered_analysis_s_draws(monkeypatch):
    monkeypatch.setattr(pilot, "GROUP_BOOTSTRAP_B", 200)
    monkeypatch.setattr(pilot, "PILOT_BOOTSTRAP_B", 300)
    runs, y, groups, folds, seeds = _random_runs()
    out = pilot.analyse(runs, y, groups, folds, 6, test_unit_sizes=[1] * 30 + [2] * 9,
                        seeds=seeds)
    rows = {r["budget"]: r for r in out["per_budget"]}
    assert [r["budget"] for r in out["fold_intervals"]] == [17, 28]
    means = []
    for f in (0, 1):
        test = np.flatnonzero(folds == f)
        preds = {n: tuple(np.stack([runs[(f, s_, s)][c]["pred"] for s_ in seeds])
                          for s in pilot.STRATEGIES) for c, n in ((1, 17), (2, 28))}
        reps = pilot.fold_replicates(preds, y[test], groups[test], 6, 300, 2026 + f)
        means.append(reps)
        for j, n in enumerate((17, 28)):
            # each fold's interval is the registered analysis of the fold, drawn from 2026 + f
            ci = group_tools.two_way_bootstrap_by_group(*preds[n], y[test], 6, groups[test],
                                                        B=300, seed=2026 + f)
            interval = out["fold_intervals"][j]["folds"][f]
            assert (interval["ci_low"], interval["ci_high"]) == (ci["ci_low"], ci["ci_high"])
            assert interval["estimate"] == pytest.approx(ci["estimate"])
            assert np.mean(reps[:, j]) == pytest.approx(ci["replicates_mean"])
    mean = np.mean(means, axis=0)                  # the replicates of the mean over the folds
    correlation = np.corrcoef(mean[:, 0], mean[:, 1])[0, 1]
    assert out["pilot_replicates"]["correlation"][0][1] == pytest.approx(correlation)
    wins = {17: 0, 28: 0}
    for b in range(300):
        p = {n: pilot.power(mean[b, j], rows[n]["se_20_seeds"]) for j, n in enumerate((17, 28))}
        wins[pilot.recommend(p, [17, 28])] += 1
    for j, n in enumerate((17, 28)):
        assert rows[n]["replicates_sd"] == pytest.approx(np.std(mean[:, j], ddof=1))
        # the pilot's own SE: each fold's Δ̄ varies as σ_s² / S + c, the folds independent
        parts = [r["sigma_seed"] ** 2 / 3 + r["test_cov_two_seeds"] for r in rows[n]["folds"]]
        assert rows[n]["pilot_se"] == pytest.approx(np.sqrt(np.sum(parts)) / 2)
        assert rows[n]["power_20_seeds_at_delta_minus_pilot_se"] == pytest.approx(
            pilot.power(rows[n]["delta"] - rows[n]["pilot_se"], rows[n]["se_20_seeds"]))
        assert rows[n]["share_first"] == wins[n] / 300
    assert rows[17]["share_first"] + rows[28]["share_first"] == 1.0
    assert "pilot_se" not in rows[6]
    effective = pilot.effective_units([1] * 30 + [2] * 9)
    for n in (6, 17, 28):
        unlimited = np.mean([r["test_cov_two_seeds"] * r["effective_units"] / effective
                             for r in rows[n]["folds"]])
        assert rows[n]["se_unlimited_seeds"] == pytest.approx(np.sqrt(max(unlimited, 0.0)))
    for j, n in enumerate((17, 28)):
        for f, interval in enumerate(out["fold_intervals"][j]["folds"]):
            r = rows[n]["folds"][f]
            se_f = np.sqrt(r["sigma_seed"] ** 2 / 3 + r["test_cov_two_seeds"]
                           + (r["test_var_one_seed"] - r["test_cov_two_seeds"]) / 3)
            half = (interval["ci_high"] - interval["ci_low"]) / 2
            assert interval["half_width_ratio"] == pytest.approx(half / (pilot.Z_975 * se_f))
    assert rows[17]["delta"] > rows[28]["delta"]   # TypiClust's errors are fewer at 17 alone
    recommendation = out["recommendation"]
    assert recommendation["budget"] == max((17, 28), key=lambda n: rows[n]["power_20_seeds"])
    assert out["pilot_replicates"]["seeds"] == [2026, 2027]
    assert out["pilot_replicates"]["correlation"][0][0] == pytest.approx(1.0)


def test_the_test_s_part_is_the_registered_draws_of_units_with_the_seeds_kept(monkeypatch):
    monkeypatch.setattr(pilot, "GROUP_BOOTSTRAP_B", 150)
    monkeypatch.setattr(pilot, "PILOT_BOOTSTRAP_B", 50)
    runs, y, groups, folds, seeds = _random_runs()
    out = pilot.analyse(runs, y, groups, folds, 6, test_unit_sizes=[1] * 30 + [2] * 9,
                        seeds=seeds)
    for f in (0, 1):
        test = np.flatnonzero(folds == f)
        pred = {s: np.stack([runs[(f, s_, s)][1]["pred"] for s_ in seeds])
                for s in pilot.STRATEGIES}
        members = group_tools.group_members(groups[test])
        rng = np.random.default_rng(pilot.BOOTSTRAP_SEED)
        D = np.empty((150, len(seeds)))
        for b in range(150):
            cols = np.concatenate([members[g] for g in rng.integers(0, len(members),
                                                                    len(members))])
            D[b] = (protocol.macro_f1_rows(pred["typiclust"][:, cols], y[test][cols], 6)
                    - protocol.macro_f1_rows(pred["random"][:, cols], y[test][cols], 6))
        r = out["per_budget"][1]["folds"][f]
        assert r["test_var_one_seed"] == pytest.approx(D.var(axis=0, ddof=1).mean())
        S = len(seeds)
        assert r["test_cov_two_seeds"] + (r["test_var_one_seed"] - r["test_cov_two_seeds"]) / S \
            == pytest.approx(D.mean(axis=1).var(ddof=1))


def test_the_recommendation_carries_the_recommended_budget_s_numbers(monkeypatch):
    monkeypatch.setattr(pilot, "GROUP_BOOTSTRAP_B", 100)
    monkeypatch.setattr(pilot, "PILOT_BOOTSTRAP_B", 100)
    runs, y, groups, folds, seeds = _random_runs(ahead=28)
    out = pilot.analyse(runs, y, groups, folds, 6, test_unit_sizes=[1] * 30 + [2] * 9,
                        seeds=seeds)
    rows = {r["budget"]: r for r in out["per_budget"]}
    recommendation = out["recommendation"]
    assert rows[28]["power_20_seeds"] > rows[17]["power_20_seeds"]
    assert recommendation["budget"] == 28 and recommendation["candidates"] == [17, 28]
    best = rows[28]
    assert recommendation["power"] == best["power_20_seeds"]
    assert recommendation["power_at_delta_minus_pilot_se"] == \
        best["power_20_seeds_at_delta_minus_pilot_se"]
    assert recommendation["power_unlimited_seeds"] == best["power_unlimited_seeds"]
    assert recommendation["share_first"] == best["share_first"]
    assert recommendation["expected_to_hold"] == best["expected_to_hold"] == (
        best["power_20_seeds_at_delta_minus_pilot_se"] >= 0.5)
    for n in (17, 28):
        assert rows[n]["expected_to_hold"] == pilot.expected_to_hold(
            rows[n]["power_20_seeds_at_delta_minus_pilot_se"])
    # the flag reads the power at Δ̄ minus SE_p, not the power at Δ̄: a floor between the two
    point, adjusted = best["power_20_seeds"], best["power_20_seeds_at_delta_minus_pilot_se"]
    assert adjusted < point
    monkeypatch.setattr(pilot, "EXPECTATION_FLOOR", (adjusted + point) / 2)
    again = pilot.analyse(runs, y, groups, folds, 6, test_unit_sizes=[1] * 30 + [2] * 9,
                          seeds=seeds)
    assert again["recommendation"]["budget"] == 28
    assert not again["recommendation"]["expected_to_hold"]
    assert not {r["budget"]: r for r in again["per_budget"]}[28]["expected_to_hold"]


def test_the_expectation_s_floor():
    assert pilot.expected_to_hold(0.5) and pilot.expected_to_hold(0.93)
    assert not pilot.expected_to_hold(0.4999) and not pilot.expected_to_hold(0.0)


def test_the_analysis_refuses_a_run_of_another_fold():
    runs, y, groups, folds, seeds = _known_runs()
    runs[(1, 2, "random")][1] = {**runs[(1, 2, "random")][1], "test": np.arange(12)}
    with pytest.raises(ValueError, match="not fold 1's"):
        pilot.analyse(runs, y, groups, folds, 6, test_unit_sizes=[1] * 24, seeds=seeds)


def test_the_power_is_the_normal_chance_of_a_lower_bound_above_zero():
    assert pilot.power(0.0, 0.01) == pytest.approx(0.025, abs=1e-9)
    assert pilot.power(0.01 * (1.96 + 0.8416), 0.01) == pytest.approx(0.80, abs=1e-3)
    assert pilot.power(-0.02, 0.01) < 0.001 and pilot.power(0.1, 0.0) == 1.0


def test_the_rule_takes_the_most_powerful_candidate_the_smaller_on_a_tie():
    assert pilot.recommend({17: 0.3, 28: 0.7, 39: 0.7, 50: 0.6}) == 28
    assert pilot.recommend({17: 0.9, 28: 0.7, 39: 0.4, 50: 0.2}) == 17
    # no budget is imposed when every power is low: the choice cannot change H6's error rate
    assert pilot.recommend({17: 0.2, 28: 0.45, 39: 0.3, 50: 0.1}) == 28
    assert pilot.recommend({17: 0.02, 28: 0.01, 39: 0.03, 50: 0.03}) == 39


def test_the_runner_keeps_the_pool_alone_sorted_by_image_id():
    import run_loop_pilot_neu as runner

    rng = np.random.default_rng(0)                     # subsets and ids interleaved
    subset = np.array(["pool"] * 1080 + ["test"] * 360 + ["ab_slice"] * 360)[
        rng.permutation(1800)]
    image_id = np.array([f"i{k:04d}" for k in rng.permutation(1800)])
    pool_rows = np.flatnonzero(subset == "pool")
    y = np.zeros(1800, dtype=int)
    y[pool_rows] = np.repeat(np.arange(6), 180)
    matched = {"subset": subset, "group": np.array([f"g{k}" for k in range(1800)]),
               "image_id": image_id}
    X = np.arange(1800, dtype=float)[:, None] * np.ones((1, 2))
    kept = runner.keep_pool(matched, X, y, 6)
    assert sorted(kept["image_id"].tolist()) == kept["image_id"].tolist()
    assert set(kept["image_id"]) == set(image_id[pool_rows])
    rows = [int(np.flatnonzero(image_id == i)[0]) for i in kept["image_id"]]
    np.testing.assert_array_equal(kept["X"][:, 0], np.asarray(rows, dtype=float))
    np.testing.assert_array_equal(kept["y"], y[rows])
    short = subset.copy()
    short[pool_rows[:10]] = "test"
    with pytest.raises(runner.Stop, match="pool holds 1070"):
        runner.keep_pool({**matched, "subset": short}, X, y, 6)


def test_the_runner_wants_the_test_s_largest_unit_to_be_the_folds_ceiling():
    import run_loop_pilot_neu as runner

    runner.check_test_structure([1, 4, pilot.LARGEST_TEST_UNIT, 2])
    for sizes in ([1, 12], [1, 14]):
        with pytest.raises(runner.Stop, match="largest unit holds"):
            runner.check_test_structure(sizes)


def test_the_runner_wants_the_lock_s_libraries():
    import run_loop_pilot_neu as runner

    locked = runner.locked_versions()
    assert runner.check_environment(dict(locked)) == locked
    with pytest.raises(runner.Stop, match="not the lock's"):
        runner.check_environment({**locked, "scikit-learn": "1.8.0"})


def test_the_runner_wants_the_plan_committed_and_pushed(monkeypatch):
    import run_loop_pilot_neu as runner

    answers = {"ls-files": "tracked\n", "status": "", "rev-parse": "abc\n",
               "branch": "  origin/feat/loop-experiment\n"}
    monkeypatch.setattr(runner, "_git", lambda *args: answers[args[0]])
    assert runner.check_committed_and_pushed()["remote_branches"] == [
        "origin/feat/loop-experiment"]
    for key, value, message in (("ls-files", "", "commit the plan"),
                                ("status", " M steeldefect_loop/PILOT.md\n", "commit the plan"),
                                ("branch", "", "push the commit")):
        changed = {**answers, key: value}
        monkeypatch.setattr(runner, "_git", lambda *args, a=changed: a[args[0]])
        with pytest.raises(runner.Stop, match=message):
            runner.check_committed_and_pushed()


def test_the_runner_takes_the_manifest_s_digests_from_the_disk():
    import run_loop_pilot_neu as runner

    frames = manifest.read()
    found = runner.digests(frames, str(manifest.MANIFEST_DIR))["manifest"]
    assert set(found) == set(frames["record"]["files"]) | {manifest.MANIFEST_JSON}
    for name, digest in frames["record"]["files"].items():
        assert found[name] == digest


def test_the_plan_holds_no_placeholder():
    import run_loop_pilot_neu as runner

    plan = Path(runner.PLAN).read_text(encoding="utf-8").split(runner.RESULTS_MARK)[0]
    assert "\u27e6" not in plan and "\u27e7" not in plan


def test_the_plan_s_digest_leaves_out_its_results(tmp_path):
    import run_loop_pilot_neu as runner

    plan = tmp_path / "PILOT.md"
    plan.write_bytes(b"# plan\n\nthe design\n\n## Results\n\nnumbers\n")
    digest = runner.plan_sha256(str(plan))
    assert digest == hashlib.sha256(b"# plan\n\nthe design\n").hexdigest()
    plan.write_bytes(b"# plan\n\nthe design\n\n## Results\n\nother numbers\n")
    assert runner.plan_sha256(str(plan)) == digest
    for text in (b"# plan\n", b"# plan\n\n## Results\n\n## Results\n"):
        plan.write_bytes(text)
        with pytest.raises(runner.Stop, match="exactly once"):
            runner.plan_sha256(str(plan))


SUMMARY = ROOT / "outputs_loop_pilot_neu_summary.json"


@pytest.mark.skipif(not SUMMARY.exists(), reason="the pilot has not run yet")
def test_the_tracked_summary_follows_the_plan():
    import run_loop_pilot_neu as runner

    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    assert summary["plan"]["sha256"] == runner.plan_sha256()
    assert summary["design"]["seeds"] == list(pilot.PILOT_SEEDS)
    assert summary["recommendation"]["budget"] in pilot.CANDIDATE_BUDGETS
