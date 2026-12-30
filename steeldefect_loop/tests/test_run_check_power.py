"""The runner of the drift check's measure (experiments/neu/run_check_power_neu.py) without NEU-DET:
a small run on synthetic vectors laid on the manifest's pool. What a case computes is tested in
test_appearance.py."""
import argparse
import csv
import json
import os
import subprocess
import sys
from collections import Counter, defaultdict

import numpy as np
import pytest

import registered_run
import run_check_power_neu as runner
from steeldefect_loop import appearance, ci_embeddings
from steeldefect_simulator import manifest

CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]


def read_again(summary):
    """What the module's ``read`` makes of the cases that a summary keeps."""
    found = {tuple(int(part) if part.isdigit() else part for part in task.split("/")): cases
             for task, cases in summary["cases"].items()}
    return json.loads(json.dumps(appearance.read(found, summary["classes"])))


def near(a, b):
    """Equal, but for the last digits of the intervals' bounds, which follow SciPy's version."""
    if isinstance(a, dict):
        return list(a) == list(b) and all(near(a[k], b[k]) for k in a)
    return a == (pytest.approx(b, rel=0, abs=1e-12) if isinstance(b, float) else b)


def counted_places():
    """For each class, how many places of the pool hold mostly images of it, and how many of its
    images they hold: from the two lists, row by row."""
    of = {}
    for name in (runner.IMAGES, "steeldefect_simulator/manifest/neu_images.csv"):
        with open(registered_run.path_of(name), encoding="utf-8", newline="") as fh:
            of[name] = {r["file"]: r for r in csv.DictReader(fh)}
    places, split = of.values()
    holds = defaultdict(Counter)
    for file, r in split.items():
        if r["subset"] == "pool":
            holds[places[file]["place"]][r["class_name"]] += 1
    first = [max(sorted(its), key=its.get) for its in holds.values()]
    return (dict(Counter(first)),
            {c: sum(its[c] for k, its in zip(first, holds.values()) if k == c) for c in CLASSES})


@pytest.fixture(scope="module")
def rows():
    """The manifest's pool with synthetic vectors, as ``run_loop_pilot_neu.keep_pool`` gives it."""
    frames = manifest.read()
    images = frames["images"][frames["images"]["subset"] == "pool"].sort_values("image_id")
    vectors = ci_embeddings.synthetic_vectors(frames)
    return {"X": np.stack([vectors[i] for i in images["image_id"]]),
            "y": np.array([CLASSES.index(c) for c in images["class_name"]]),
            "image_id": images["image_id"].to_numpy()}


@pytest.fixture
def wired(rows, monkeypatch, tmp_path):
    """The runner reading these rows, for one case of each cell done in this process with 19
    permutations; the plan is said to be pushed, and what is written goes to ``tmp_path``."""
    path_of = registered_run.path_of
    monkeypatch.setattr(registered_run, "path_of", lambda name: (
        str(tmp_path / name) if name == "summary.json" else path_of(name)))
    monkeypatch.setattr(runner, "SUMMARY_FILE", "summary.json")
    monkeypatch.setattr(registered_run, "check_environment",
                        lambda names: {name: "locked" for name in names})
    monkeypatch.setattr(runner.h6pilot, "load_pool", lambda root, folder: (
        CLASSES, rows, None, manifest.read(), {"cache": "synthetic"}))
    monkeypatch.setattr(registered_run.Registration, "committed_and_pushed",
                        lambda self: {"commit": "abc"})
    monkeypatch.setattr(appearance, "CASES", 1)
    monkeypatch.setattr(appearance, "BLOCK", 1)
    monkeypatch.setattr(appearance, "SIZES", (6, 8))
    monkeypatch.setitem(appearance.JOB.DEFAULTS, "permutations", 19)
    asked = []

    def do_all(do, tasks, processes, give, pool, say):
        asked.append((tasks, processes, pool))
        give(pool)
        return {task: do(task) for task in tasks}

    monkeypatch.setattr(registered_run, "do_all", do_all)
    return {"asked": asked, "summary": tmp_path / "summary.json",
            "args": argparse.Namespace(neu_root=None, manifest=None, processes=2, check=False)}


def test_a_small_run_reports_every_cell_and_what_it_read(rows, wired):
    runner.run(wired["args"])
    ((tasks, processes, pool),) = wired["asked"]
    assert processes == 2 and len(tasks) == 6 * 2 + 6
    units, images = counted_places()
    assert pool.X is rows["X"] and [len(u) for u in pool.units] == [units[c] for c in CLASSES]
    written = json.loads(wired["summary"].read_text("utf-8"),
                         parse_constant=lambda c: pytest.fail(f"non-finite {c}"))
    assert set(written["alarms"]) == {"6", "8"}
    for of_size in written["alarms"].values():
        assert set(of_size) == {"none", "spread", "in a run"} and of_size["none"]["cases"] == 6
        assert list(of_size["spread"]) == ["0.05", "0.1", "0.2", "0.3"]
        assert list(of_size["none"]["by_class"]) == CLASSES
    assert set(written["next_labels"]) == {"the first labels", "one more batch"}
    # CI's vectors are six blobs far apart: at 20% of the images, TypiClust sees the new one
    assert written["next_labels"]["one more batch"]["0.2"]["typiclust"]["count"] == 6
    # every case is kept: what is reported can be computed again from the summary alone
    assert len(written["cases"]) == written["tasks"] == len(tasks)
    again = read_again(written)
    assert set(again) == {"alarms", "next_labels", "alarms_of_the_label_cases", "control"}
    assert again == {key: written[key] for key in again}
    assert written["pool"]["images"] == 1080
    assert written["manifest_files"] == manifest.read()["record"]["files"]
    assert set(written["environment_locked"]) == {"numpy", "scipy", "scikit-learn", "pandas",
                                                  "threadpoolctl"}
    assert written["pool"]["images_when_new"] == images and images["crazing"] == 180
    assert written["plan"] == {"file": runner.PLAN.protocol,
                               "sha256": runner.PLAN.protocol_sha256()}
    assert set(written["code"]["files"]) == set(runner.PLAN.code) and written["code"]["commit"]
    assert written["design"]["check"]["alpha"] == 0.05 and written["design"]["cases"] == 1
    assert {"steeldefect_loop/appearance.py", "steeldefect_monitoring/drift.py",
            "steeldefect_monitoring/databricks/01_drift_check.py"} <= set(written["modules"])
    with pytest.raises(registered_run.Stop, match="an earlier run left it"):
        runner.run(wired["args"])


def test_check_mode_computes_nothing_and_writes_nothing(wired, monkeypatch):
    monkeypatch.setattr(registered_run.Registration, "committed_and_pushed",
                        lambda self: pytest.fail("asked git"))
    wired["args"].check = True
    out = runner.run(wired["args"])
    assert out["checked"] is True and out["pool"]["units"] == counted_places()[0]
    assert wired["asked"] == [] and not wired["summary"].exists()


def test_a_change_during_the_run_voids_it(wired, monkeypatch):
    answers = iter([{"protocol": "a", "code": {}}, {"protocol": "b", "code": {}}])
    monkeypatch.setattr(registered_run.Registration, "digests", lambda self: next(answers))
    with pytest.raises(SystemExit, match="changed during the run: it is void"):
        runner.main([])
    assert len(wired["asked"]) == 1 and not wired["summary"].exists()


def test_the_plan_freezes_what_a_case_executes():
    assert len(set(runner.PLAN.code)) == len(runner.PLAN.code) == len(runner.PLAN.digests()["code"])
    assert runner.IMAGES in runner.PLAN.code                 # the units come from this list
    code = ("import sys; sys.path[:0] = ['.', 'experiments/neu']\n"
            "import registered_run\n"
            "import numpy as np\n"
            "from steeldefect_loop import appearance\n"
            "units = [[np.array([10 * k + j]) for j in range(10)] for k in range(4)]\n"
            "pool = appearance.Pool(np.random.default_rng(0).normal(size=(40, 3)),\n"
            "                       np.repeat(range(4), 10), units)\n"
            "appearance.SHARES = (0.05, 0.1)\n"
            "appearance.alarms_case(pool, 6, 0, 0)\n"
            "print(*registered_run.loaded_modules(), sep='\\n')")
    done = subprocess.run([sys.executable, "-c", code], cwd=registered_run.HERE, check=True,
                          capture_output=True, text=True,
                          env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    executed = {name for name in done.stdout.split() if not name.endswith("__init__.py")}
    assert "steeldefect_monitoring/databricks/01_drift_check.py" in executed
    assert executed <= set(runner.PLAN.code), sorted(executed - set(runner.PLAN.code))


@pytest.mark.skipif(not os.path.exists(registered_run.path_of(runner.SUMMARY_FILE)),
                    reason="the measure has not run yet")
def test_the_tracked_summary_follows_the_plan():
    with open(registered_run.path_of(runner.SUMMARY_FILE), encoding="utf-8") as fh:
        summary = json.load(fh)
    assert summary["plan"] == {"file": runner.PLAN.protocol,
                               "sha256": runner.PLAN.protocol_sha256()}
    again = read_again(summary)
    assert len(again) == 4 and near(again, {key: summary[key] for key in again})
    assert summary["design"] == json.loads(json.dumps(runner.design()))

def page(name):
    with open(registered_run.path_of(name), encoding="utf-8") as fh:
        return fh.read()


def flat(text):
    """A text without its line breaks."""
    return " ".join(text.split())


def rows_of(text):
    """The rows of a text's tables, their heads included, in order."""
    return [flat(line) for line in text.split("\n")
            if line.startswith("|") and not line.startswith("|---")]


def row(*cells):
    return flat(f"| {' | '.join(map(str, cells))} |")


def listed(items):
    *first, last = map(str, items)
    return f"{', '.join(first)} and {last}"


def extremes(c, to="–"):
    """The smallest and the largest of a cell's six counts by class."""
    least, most = min(c["by_class"].values()), max(c["by_class"].values())
    return f"{least}{to}{most}" if least < most else str(least)


def percent(c):
    """A cell's share, with a decimal where "0%" or "100%" would hide a case."""
    return f"{100 * c['share']:.{int(c['count'] in (1, c['cases'] - 1))}f}%"


def cell(c):
    return f"{percent(c)} [{100 * c['low']:.0f}, {100 * c['high']:.0f}] ({extremes(c)})"


def small(c):
    return (f"{c['count']}: {100 * c['share']:.1f}% [{100 * c['low']:.1f}, {100 * c['high']:.1f}] "
            f"({extremes(c)})")


def points(share):
    return f"{100 * float(share):.0f}%"


def put_off(summary, share, placement=None):
    """For each set of labels, how many cases of each class have the class in the loop's batch and
    not in the one picked in the new campaign; with a placement, those where the check alarms."""
    at = list(summary["next_labels"]["the first labels"]).index(share)
    of_a_class = [[case for task, block in summary["cases"].items()
                   if task.startswith(f"labels/{new}/") for case in block] for new in range(6)]
    return [[sum(case[held][at]["typiclust"] > 0 and case[held][at]["typiclust_new"] == 0
                 and (placement is None or case[placement][at] <= 0.05) for case in cases)
             for cases in of_a_class] for held in summary["next_labels"]]


PLACEMENTS = ("spread", "in a run")
WAYS = {"typiclust": "TypiClust, all the images", "uniform": "uniform draws, all the images",
        "typiclust_new": "TypiClust, the new campaign's",
        "uniform_new": "uniform draws, the new campaign's"}


@pytest.mark.skipif(not os.path.exists(registered_run.path_of(runner.SUMMARY_FILE)),
                    reason="the measure has not run yet")
def test_the_tables_of_the_results_give_every_cell():
    summary = json.loads(page(runner.SUMMARY_FILE))
    results = page(runner.PLAN.protocol).split("\n## Results\n")[1]
    text, alarms, labels, brings = results.split("\n### ")
    first, more = labels.split("\n**Eleven labels more**:\n")
    assert "\n**One label held for each known class**:\n" in first and rows_of(text) == []

    classes = summary["classes"]
    shares = [row("coils a side", "the new class", "0%", "5%", "10%", "20%", "30%")]
    by_class = [row("coils a side", "the new class", "share", *classes)]
    for size, of in summary["alarms"].items():
        shares += [row(size, p, cell(of["none"]) if p == "spread" else "",
                       *map(cell, of[p].values())) for p in PLACEMENTS]
        by_class += [row(size, p, points(x), *c["by_class"].values()) for p, x, c in [
            ("none", 0, of["none"]), *((p, x, c) for p in PLACEMENTS for x, c in of[p].items())]]
    assert rows_of(alarms) == shares + by_class

    last = [row("the new class", "5%", "10%", "20%"),
            *(row(p, *map(cell, summary["alarms_of_the_label_cases"][p].values()))
              for p in PLACEMENTS),
            row("the new class", "share", *classes),
            *(row(p, points(x), *c["by_class"].values()) for p in PLACEMENTS
              for x, c in summary["alarms_of_the_label_cases"][p].items()),
            row("labels held", "share", "the new class", "misses", "the check alarms", "5% of them",
                "misses found", "the check alarms", "5% of them")]
    names = "one label held for each known class", "eleven labels more"
    by_class = [row("labels held", "cases", *classes)]
    for part, name, of in zip((first, more), names, summary["next_labels"].values()):
        assert rows_of(part) == [
            row("share", *WAYS.values()),
            *(row(points(x), *(f"{cell(c[w])}, {c[w]['images']:.2f}" for w in WAYS))
              for x, c in of.items()),
            row("share", "batch", *classes),
            *(row(points(x), way, *c[w]["by_class"].values())
              for x, c in of.items() for w, way in WAYS.items())], name
        for x, c in of.items():
            misses = 300 - c["typiclust"]["count"]
            found = c["typiclust_misses_and_typiclust_new_holds_it"]["count"]
            last += [row(name, points(x), p, misses,
                         small(c["typiclust_misses_and_the_check_alarms"][p]), f"{misses / 20:g}",
                         found, small(c["and_typiclust_new_holds_it"][p]), f"{found / 20:g}")
                     for p in PLACEMENTS]
        least = of["0.05"]
        by_class += [
            row(name, "misses", *(50 - n for n in least["typiclust"]["by_class"].values())),
            row(name, "misses found",
                *least["typiclust_misses_and_typiclust_new_holds_it"]["by_class"].values()),
            *(row(name, f"misses found, the check alarms, {p}",
                  *least["and_typiclust_new_holds_it"][p]["by_class"].values())
              for p in PLACEMENTS)]
    assert rows_of(brings) == last + by_class
    # the misses at 10 and 20% are told in words
    others = [(name, x, k, 50 - n, c["typiclust_misses_and_typiclust_new_holds_it"]["by_class"][k])
              for name, of in zip(names, summary["next_labels"].values())
              for x, c in of.items() if x != "0.05"
              for k, n in c["typiclust"]["by_class"].items() if n < 50]
    assert others == [(names[0], "0.2", "inclusion", 1, 1),
                      (names[1], "0.1", "pitted_surface", 1, 1)]
    assert ("At 10 and 20% there are two misses in all, both found and both without an alarm: one "
            "of inclusion at 20% with one label held for each known class, and one of "
            "pitted_surface at 10% with eleven more.") in flat(brings)


@pytest.mark.skipif(not os.path.exists(registered_run.path_of(runner.SUMMARY_FILE)),
                    reason="the measure has not run yet")
def test_the_text_of_the_results_quotes_the_summary():
    summary = json.loads(page(runner.SUMMARY_FILE))
    text = flat(page(runner.PLAN.protocol).split("\n## Results\n")[1].split("\n### ")[0])
    alarms, held = summary["alarms"], list(summary["next_labels"].values())
    of = {(p, x): listed(f"{100 * a[p][x]['share']:.0f}" for a in alarms.values())
          for p in PLACEMENTS for x in ("0.1", "0.2")}
    far = alarms["100"]["spread"]["0.2"]["by_class"]
    typiclust, uniform = ([listed(c[w]["count"] for c in h.values()) for h in held]
                          for w in ("typiclust", "uniform"))
    sooner = [h["0.05"]["and_typiclust_new_holds_it"][p]["count"] for h in held for p in PLACEMENTS]
    at_most = [[c["typiclust_misses_and_typiclust_new_holds_it"]["count"] for c in h.values()]
               for h in held]
    off, off_and = put_off(summary, "0.05"), {p: put_off(summary, "0.05", p) for p in PLACEMENTS}
    assert sum(off[0]) == sum(off[1]) and all(sum(a) == sum(b) for a, b in off_and.values())
    assert not any(map(sum, put_off(summary, "0.1") + put_off(summary, "0.2")))
    fewer = [[held[1][x][w]["images"] for w in ("typiclust_new", "typiclust")]
             for x in ("0.1", "0.2")]
    assert summary["control"]["passed"] is True
    assert max(at_most[0][1:] + at_most[1][1:]) == 1
    assert not any(h[x]["and_typiclust_new_holds_it"][p]["count"]
                   for h in held for x in ("0.1", "0.2") for p in PLACEMENTS)
    for sentence in (
            f"at commit `{summary['code']['commit'][:7]}`, in {summary['seconds'] / 60:.0f} "
            f"minutes with {summary['processes']} processes.",
            f"Of 300 cases where nothing changes, {listed(summary['control']['alarms'].values())} "
            f"alarm with 20, 50 and 100 coils a side; between {appearance.SMALLEST_CONTROL} and "
            f"{appearance.LARGEST_CONTROL} were allowed.",
            "makes a tenth of the second campaign's images, the check alarms in "
            f"{of['spread', '0.1']}% of the cases with 20, 50 and 100 coils a side if the class "
            f"is spread over the coils, and in {of['in a run', '0.1']}% if it lies in a run of "
            "them.",
            f"it makes a fifth, the check alarms in {of['spread', '0.2']}%, and in "
            f"{of['in a run', '0.2']}%.",
            "with 100 coils a side and a fifth of the images, spread, all 50 cases of "
            f"{listed(k for k, n in far.items() if n == 50)} alarm, and {min(far.values())} of "
            f"{min(far, key=far.get)}.",
            f"holds an image of the new class in {typiclust[0]} of 300 cases at 5, 10 and 20% of "
            f"the images; with eleven labels more, in {typiclust[1]}. Uniform draws among the "
            f"same images hold one in {uniform[0]}, then in {uniform[1]}.",
            "At 5% of the images, with one label held for each known class, that is "
            f"{sooner[0]} case of 300 when the class is spread and {sooner[1]} when it lies in a "
            f"run; with eleven labels more, {sooner[2]} and {sooner[3]}. A check that sees nothing "
            f"would give {at_most[0][0] / 20:g} cases with one label held for each known class and "
            f"{at_most[1][0] / 20:g} with eleven more, whether the class is spread or not. At 10 "
            f"and 20% there is no such case. Had the check alarmed every time, there would be "
            f"{at_most[0][0]} and {at_most[1][0]} at 5%, and one at most at 10 and 20%.",
            "At 5% of the images, the loop's batch holds the class and the other does not in "
            f"{sum(off[0])} cases of 300, with one label held for each known class as with eleven "
            "more: there, an alarm would put the first label off. The check alarms in "
            f"{sum(off_and['spread'][0])} of these {sum(off[0])} when the class is spread, and in "
            f"{sum(off_and['in a run'][0])} when it lies in a run. At 10 and 20% there is no such "
            "case.",
            f"fewer images of the class on average: {fewer[0][0]:.2f} against {fewer[0][1]:.2f} at "
            f"10%, and {fewer[1][0]:.2f} against {fewer[1][1]:.2f} at 20%.",
            "each share of 300 cases comes with its 95% interval in square brackets, in per cent, "
            "and with the smallest and the largest of its six counts by class in round ones, of 50 "
            "each."):
        assert sentence in text, sentence


@pytest.mark.skipif(not os.path.exists(registered_run.path_of(runner.SUMMARY_FILE)),
                    reason="the measure has not run yet")
def test_the_other_pages_quote_the_summary():
    summary = json.loads(page(runner.SUMMARY_FILE))
    monitoring = page("docs/monitoring.md").split("\n**When a class appears.** ")[1]
    monitoring = monitoring.split("\nThe platform's task triggers nothing.")[0]
    assert rows_of(monitoring) == [
        row("Coils a side", "Spread, a tenth of the images", "Spread, a fifth",
            "In a run, a tenth", "In a run, a fifth"),
        *(row(size, *(f"{percent(of[p][x])} ({extremes(of[p][x], ' to ')})"
                      for p in PLACEMENTS for x in ("0.1", "0.2")))
          for size, of in summary["alarms"].items())]
    nothing = [of["none"] for of in summary["alarms"].values()]
    third = summary["alarms"]["100"]["spread"]["0.1"]
    least, most = (pick(third["by_class"], key=third["by_class"].get) for pick in (min, max))
    for sentence in (
            f"with {sum(summary['pool']['images_when_new'].values()):,} of the "
            f"{summary['pool']['images']:,} images of NEU-DET that the simulator keeps for its "
            "pool, in DINOv2's embedding",
            f"it alarmed in {listed(percent(c)[:-1] for c in nothing)}% of the cases with 20, 50 "
            f"and 100 coils a side ({listed(c['count'] for c in nothing)} of 300; by the class "
            f"that neither campaign holds, {listed(extremes(c, ' to ') for c in nothing)} of 50).",
            "gives the share of 300 cases in which the check alarmed and, in brackets, the "
            "smallest and the largest of its six counts by class, of 50 each: "
            f"{percent(third)} ({extremes(third, ' to ')}) is {third['count']} cases of 300, from "
            f"{third['by_class'][least]} of 50 for {least} to {third['by_class'][most]} for "
            f"{most}."):
        assert sentence in flat(monitoring), sentence
    assert ("alarmed in 253 of 1,200 cases when they made 18% of its images, and in 147 of 360 at "
            "25%") in flat(page("docs/monitoring.md"))                 # the plan's, not the run's
    assert "253 of 1,200 at 18% and 147 of 360 at 25%" in flat(page(runner.PLAN.protocol))

    loop = page("docs/inspection-loop.md").split("\nWhat an alarm could bring was measured ")[1]
    loop = loop.split("\n`--campaigns alike`")[0]
    first, more = summary["next_labels"].values()

    def both(read):
        """A line of the table: a count at each share, with 5 labels held, then with 16."""
        counts = [[read(of[x]) for of in (first, more)] for x in first]
        return [" / ".join(f"{c['count']} ({extremes(c, ' to ')})" if c["count"] else "0"
                           for c in pair) for pair in counts]

    brings = "The same, and the check alarms: "
    assert rows_of(loop) == [
        row("Cases of 300, with 5 labels held / with 16", "5% of the new campaign's images", "10%",
            "20%"),
        row("The batch picked without an alarm holds the class", *both(lambda c: c["typiclust"])),
        row("It does not, and the batch picked in the new campaign does",
            *both(lambda c: c["typiclust_misses_and_typiclust_new_holds_it"])),
        row(brings + "the class is spread over the coils",
            *both(lambda c: c["and_typiclust_new_holds_it"]["spread"])),
        row(brings + "it lies in a run of them",
            *both(lambda c: c["and_typiclust_new_holds_it"]["in a run"]))]
    off, off_and = put_off(summary, "0.05"), {p: put_off(summary, "0.05", p) for p in PLACEMENTS}
    assert {(sum(k), min(k), max(k)) for k in off} == {(sum(off[0]), min(off[0]), max(off[0]))}
    silent = [summary["alarms_of_the_label_cases"][p]["0.05"] for p in PLACEMENTS]
    for sentence in (
            "the smallest and the largest count by class, of 50:",
            "at 5%, the batch picked without an alarm holds the class and the other does not in "
            f"{sum(off[0])} cases of 300, with 5 labels held as with 16 "
            f"({min(off[0])} to {max(off[0])} by class). The check alarms in "
            f"{sum(off_and['spread'][0])} of them when the class is spread, and in "
            f"{sum(off_and['in a run'][0])} when it lies in a run.",
            f"at 5%, the check alarmed in {silent[0]['count']} of the 300 cases when the class is "
            f"spread and in {silent[1]['count']} when it lies in a run "
            f"({extremes(silent[0], ' to ')} and {extremes(silent[1], ' to ')} by class), where "
            "chance alone gives 15.",
            "With 16 labels held, its batch even holds fewer images of the class than the loop's "
            f"own: {more['0.2']['typiclust_new']['images']:.2f} on average against "
            f"{more['0.2']['typiclust']['images']:.2f} at 20%."):
        assert sentence in flat(loop), sentence


@pytest.mark.skipif(not os.path.exists(registered_run.path_of(runner.SUMMARY_FILE)),
                    reason="the measure has not run yet")
def test_the_words_of_the_readme_are_true_of_the_summary():
    """It gives no number of the measure, and says what was found."""
    summary, readme = json.loads(page(runner.SUMMARY_FILE)), flat(page("README.md"))
    assert "(it misses most of the cases where the class makes a tenth of the images)" in readme
    assert all(of[p]["0.1"]["share"] < 0.5 for of in summary["alarms"].values() for p in PLACEMENTS)
    assert ("TypiClust's own picks mostly held an image of it already and, where they did not, the "
            "check seldom alarmed.") in readme
    cells = [c for of in summary["next_labels"].values() for c in of.values()]
    assert min(c["typiclust"]["share"] for c in cells) > 0.8
    misses = 2 * sum(300 - c["typiclust"]["count"] for c in cells)              # spread, in a run
    assert 0 < sum(c["typiclust_misses_and_the_check_alarms"][p]["count"] for c in cells
                   for p in PLACEMENTS) < 0.1 * misses


def test_the_loop_s_page_says_how_the_campaigns_of_the_labels_are_made(rows):
    """On the known coils of every case, laid again without a p-value or a label."""
    pool = runner.make_pool(rows, manifest.read()["images"], CLASSES)
    coils, held, among = set(), set(), {share: [] for share in appearance.LABEL_SHARES}
    for new in range(6):
        for case in range(appearance.CASES):
            campaigns = appearance.once(pool.known(new), appearance._rng(2, new, case))
            coils |= set(map(len, campaigns))
            first, second = (sum(map(len, of)) for of in campaigns)
            held.add(len(set(pool.classes[np.concatenate(campaigns[0])])))
            for share, its in among.items():
                added = appearance.wanted_images(campaigns[1], share)
                its.append(added / (first + second + added))
    assert held == {5}
    assert all(0.5 < np.mean(its) / share < 0.6 for share, its in among.items())
    text = flat(page("docs/inspection-loop.md"))
    assert (f"two campaigns of {min(coils)} to {max(coils)} coils, and a class that makes 5, 10 or "
            "20% of the images of the second, about half as much of all those that the loop picks "
            "from") in text
    assert "The loop holds 5 labels, one for each known class, or 16, after one more batch" in text
