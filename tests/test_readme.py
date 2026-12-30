"""The README's figures are the tracked summaries'. Each row of its table of results is written
again from them and compared whole, and so are the figures of its text. Its commands are read by the
programs that they name, and each hypothesis links the part of the page that reports it."""
import argparse
import importlib
import inspect
import json
import re
import shlex
from pathlib import Path

import pandas as pd
import pytest
import yaml

from steeldefect_platform import run_task

ROOT = Path(__file__).resolve().parents[1]
RESULTS, STRIPS = "docs/results-neu.md", "docs/strip-sets.md"
#: Where each hypothesis is reported: the words that open its heading there.
REPORTED = {"P1": (RESULTS, "P1 and P2: "), "P2": (RESULTS, "P1 and P2: "),
            "H5": (RESULTS, "H5: DINOv2 "), "H5-G": (RESULTS, "H5-G: "), "H6": (RESULTS, "H6: "),
            "H7": ("docs/monitoring.md", "H7: "), "H8": (RESULTS, "H8: "), "H9": (RESULTS, "H9: "),
            "H10": (STRIPS, "H10: ")}


def _text(name):
    return (ROOT / name).read_text(encoding="utf-8")


def _flat(name):
    return " ".join(_text(name).split())


def _summary(name, folder="neu"):
    return json.loads(_text(f"results/{folder}/outputs_{name}_summary.json"))


def _gain(estimate, low, high, digits=3):
    return f"{estimate:+.{digits}f} [{low:+.{digits}f}, {high:+.{digits}f}]"


def _of(result, digits=3):
    low, high = ("ci_low", "ci_high") if "ci_low" in result else ("low", "high")
    return _gain(result["estimate" if "estimate" in result else "mean"], result[low], result[high],
                 digits)


def _table(heading):
    """The rows of the first table under a heading, its header and its bars left out."""
    lines = _text("README.md").split(f"\n## {heading}\n")[1].split("\n## ")[0].splitlines()
    rows = [[cell.strip() for cell in line.strip("|").split(" | ")]
            for line in lines if line.startswith("|")]
    return rows[2:]


def _bare(cell):
    """A cell with the words of its links in the place of the links."""
    return re.sub(r"\[([^]]*)\]\([^)]*\)", r"\1", cell)


def _word(passed, low, high):
    return "holds" if passed else "not shown" if low <= 0 <= high else "does not hold"


def _loop():
    record = _summary("loop_h6_neu")
    summary, design = record["results"], record["design"]
    p1 = _summary("neu_p1p2")["P1_curve"]
    chosen, drawn = (p1["mean"][arm][p1["budgets"].index(100)] for arm in ("typiclust", "random"))
    at_17 = next(c for c in summary["learning_curves"] if c["budget"] == 17)
    at_50 = next(c for c in summary["secondary_budgets"] if c["budget"] == 50)
    assert summary["primary_budget"] == 17 and chosen < drawn
    assert (design["initial_per_class"], 6 + design["batch"]) == (1, 17)
    return ("In the loop, on DINOv2, at 17 labels, one of each class and "
            f"{design['batch']} chosen: macro-F1 "
            f"{at_17['typiclust']['macro_f1_mean']:.3f} when TypiClust chooses, "
            f"{at_17['random']['macro_f1_mean']:.3f} when chance does, {_of(summary['primary'])}; "
            f"at 50 labels, {_of(at_50)}. In an earlier trial, on EfficientNet-B0, at 100 labels: "
            f"{chosen:.3f} against {drawn:.3f}, no interval",
            f"{summary['primary']['reading']} in the loop (H6), no gain at 100 labels (P1)")


def _cutting():
    summary = _summary("regret_neu")
    coil = summary["studies"]["cost 10, alpha 1"]
    missed = coil["failing_m2"]
    assert min(summary["design"]["last_labels"]) == 6        # in use at the end, not last trained
    return ("The worth of a simulated coil, in m² of quality A, the best, with each run's last "
            "classifier in use against its first, taught by 6 labels: "
            f"{_of(summary['h9']['gain'], 2)}, or {coil['relative_gain']['mean']:.2%}. Had every "
            "coil an unforeseen stretch where any defect means scrap: "
            f"{_of(coil['gain_with_band'], 2)}, described, not tested. More area is expected to "
            f"miss its promised quality: {missed['last']:.1f} m² against {missed['first']:.1f}, "
            f"and {missed['true']:.1f} with the true classes",
            f"{summary['h9']['reading']} (H9), as the simulator made likely")


def _backbone():
    by_image, by_group = (_summary(f"perception_neu{of}")["primary"] for of in ("", "_groups"))
    reads = [_word(of["passed"], of["ci_low"], of["ci_high"]) for of in (by_image, by_group)]
    return (f"In macro-F1, with split and interval by image: {_of(by_image)}; with both by group "
            f"of near-duplicates, as known then: {_of(by_group)}",
            f"{reads[0]} (H5), then {reads[1]} (H5-G)")


def _regrouping():
    h2 = _summary("neu_p1p2")["P2_H2"]
    results = _summary("clustering_dinov2_neu")["results"]
    primary, images = results["primary"], results["secondary"]["s2_image_bootstrap"]
    assert primary["reading"].endswith("the interval holds 0 and 0.03")
    return ("In NMI, each image counted: "
            f"{_gain(h2['delta_nmi'], *h2['delta_ci'])} with EfficientNet-B0, "
            f"{_gain(images['estimate'], *images['intervals']['basic'])} with DINOv2. Each group "
            "of near-duplicates counted once, with DINOv2: "
            f"{_gain(primary['estimate'], *primary['interval'])}",
            f"{'met' if h2['H2_pass'] else 'not met'} (P2), then "
            f"{primary['reading'].split(':')[0]} (H8)")


def _novelty():
    h7 = _summary("monitoring_neu")["novelty"]["h7"]
    distance, confidence = (sum(fold["measures"][score]["auroc"] for fold in h7["per_fold"])
                            / len(h7["per_fold"]) for score in ("knn", "msp"))
    return f"AUROC {distance:.3f} against {confidence:.3f}: {_of(h7)}", f"{h7['reading']} (H7)"


def _outside():
    summary = _summary("outside_names", "strips")
    cells, design = summary["cells"], summary["design"]
    named = {case: of["readings"]["named"] for case, of in cells.items()}
    share = {case: f"{of['estimate']:.0%}" for case, of in named.items()}
    scratch, scale = "surface scratch at x_sdd", "oxide scale of temperature system at x_sdd"
    linear = named["linear at cr7_det"]
    not_named = sorted((of["estimate"] for of in named.values() if of["reading"] == "below"))
    own = [case for case, of in cells.items() if of["readings"]["own 3"]["reading"] == "below"]
    mistaken = cells[scratch]["heads"]["outside"]["slag inclusion"]
    assert (design["mistakes"], design["bar"], len(cells), len(not_named)) == (0.1, 0.5, 6, 3)
    assert [case for case, of in cells.items() if of["load"]] == [scratch]
    assert [case for case, of in named.items() if of["reading"] == "above"] == [scale, scratch]
    others = cells[scale]["other_names_as_good"]
    assert len(others) == 2 and all(name.endswith(" of neu_det") for name in others)
    assert linear["reading"] == "not shown"
    assert not {"slag inclusion at x_sdd", "inclusions at cr7_det", "pits at cr7_det"} - {
        case for case, of in named.items() if of["reading"] == "below"}
    return (f"X-SDD's scratches: {share[scratch]} are named, while one usual defect in ten, on "
            f"average, takes the name by mistake (slag inclusions: {mistaken:.0%}). Its oxide "
            f"scale, {share[scale]}, but NEU-DET's images of two other defects name it as well. "
            f"CR7-DET's scratches, {linear['estimate']:.0%} [{linear['low']:.0%}, "
            f"{linear['high']:.0%}]: not shown to pass half, the bar. Its pits and both sets' "
            f"inclusions, {100 * not_named[0]:.0f} to {not_named[-1]:.0%}. In "
            f"{ {5: 'five'}[len(own)]} cases, three labels of the line's own do better",
            "worth using in one case of six, before a first coil shows the defect (H10)")


ROWS = {"Does it pay to choose the images to label?": _loop,
        "What do the loop's labels bring to the cutting plan?": _cutting,
        "Does DINOv2 beat EfficientNet-B0 at 50 labels?": _backbone,
        "Do shape and texture measures, added to the network's, group the images better by "
        "defect?": _regrouping,
        "Does the distance to known images tell an unknown defect better than the classifier's "
        "confidence?": _novelty,
        "Can other public sets' images of a defect name it on a line that never labeled it?":
            _outside}


def test_the_table_has_these_questions_and_no_other():
    assert [row[0] for row in _table("What was measured")] == list(ROWS)


@pytest.mark.parametrize("question", ROWS)
def test_a_row_is_what_the_summaries_give(question):
    row, = (row for row in _table("What was measured") if row[0] == question)
    answer, verdict = ROWS[question]()
    assert row[1] == answer
    assert _bare(row[2]) == verdict


def test_each_hypothesis_links_the_part_of_the_page_that_reports_it():
    text = _text("README.md")
    links = re.findall(r"\[([PH]\d+(?:-G)?)\]\(([^)#]*)#([^)]*)\)", text)
    assert sorted(code for code, _, _ in links) == sorted(REPORTED)
    for code, page, anchor in links:
        where, opening = REPORTED[code]
        heading, = (line for line in _text(where).splitlines()
                    if re.match(rf"#+ {re.escape(opening)}", line))
        words = re.sub(r"[^\w\- ]", "", heading.lstrip("#").strip().lower()).replace(" ", "-")
        assert (page, anchor) == (where, words), code
    with_a_protocol = [code for code in REPORTED
                       if f"| [{code}](" in _text("docs/protocols/README.md")]
    counts = {7: "Seven", 9: "nine"}
    assert (f"{counts[len(with_a_protocol)]} of the {counts[len(REPORTED)]} comparisons below had "
            "their criterion pushed before the run") in _flat("README.md")
    without = " and ".join(code for code in REPORTED if code not in with_a_protocol)
    assert f"with its criterion; {without} had none." in _flat("README.md")


def test_the_figures_of_the_text_are_the_tracked_ones():
    text, loop = _flat("README.md"), _summary("loop_h6_neu")
    at_17 = next(c for c in loop["results"]["learning_curves"] if c["budget"] == 17)
    images = _summary("neu_photographs")
    seen = images["images_seen_again_in_a_split_by_file"]["linked_to_a_training_image"]
    nulls = _summary("monitoring_neu")["drift"]["d3_coil_nulls"].values()
    rates = [of["monitors"]["coils_permuted"]["rate"] for of in nulls if "monitors" in of]
    assert {of["monitors"]["images"]["rate"] for of in nulls if "monitors" in of} == {1.0}
    timed = json.loads(_text("results/neu/outputs_serving_latency_win-arm64.json"))
    model, api = (of["summary"]["p50_ms"] for of in (timed["inference"]["cores_batch1"],
                                                     timed["http"]["default_clients1"]))
    level = _summary("outside_names", "strips")["design"]["primary"]
    asked = _summary("clustering_dinov2_neu")["design"]["min_gain"]
    names = pd.read_csv(ROOT / "steeldefect_simulator/manifest/neu_images.csv")["class_name"]
    assert names.nunique() == 6
    for said in (f"With 17 labels, a classifier reaches a macro-F1 of "
                 f"{at_17['typiclust']['macro_f1_mean']:.3f} when the loop chooses "
                 f"{loop['design']['batch']} of them, "
                 f"{at_17['random']['macro_f1_mean']:.3f} when chance does.",
                 f"On NEU-DET, {len(names):,} images of hot-rolled strip in six defect classes;",
                 f"Intervals are at 95%, at {level:.1%} for the last question.",
                 "*Holds*: the criterion set before the run is met. *Not shown*: the interval "
                 "covers the value to beat, which shows neither a gain nor an equality. "
                 f"*Inconclusive*: it also covers the {asked} that H8 asks for.",
                 f"**NEU-DET is {images['images']:,} crops of {images['photographs']['all']} "
                 "photographs at most.** Draw one image in five at random for a test, and "
                 f"{seen:.0%} of those drawn show steel that a training image shows too.",
                 "**A drift test must shuffle whole coils, not images.** On simulated coils where "
                 "nothing had changed, shuffling images raised an alarm every time, and shuffling "
                 "coils "
                 f"{100 * min(rates):.0f} to {max(rates):.0%} of the time, for 5% intended.",
                 f"on a laptop CPU, {model:.0f} ms an image, {api:.0f} ms through the API"):
        assert said in text, said


def test_the_words_of_the_findings_are_true_of_the_summaries():
    text = _flat("README.md")
    assert ("that test misses most of the cases where a new class of defect makes a tenth of the "
            "images") in text
    alarms = _summary("check_power_neu")["alarms"].values()
    assert max(of[placement]["0.1"]["share"] for of in alarms for placement in of
               if isinstance(of[placement], dict) and "0.1" in of[placement]) < 0.5
    images = pd.read_csv(ROOT / "steeldefect_simulator" / "manifest" / "neu_images.csv")
    judged = images[images["subset"] == "ab_slice"]["group"].nunique()
    tested = int((images["subset"] == "test").sum())
    assert ("**The gate is slower than the learning.** On its own "
            f"{judged} labeled images, it often keeps a classifier that the {tested} test images "
            "would have replaced") in text
    loop = _summary("loop_h6_neu")["results"]
    at_50 = next(c for c in loop["learning_curves"] if c["budget"] == 50)
    for strategy, last in loop["last_champions"].items():
        assert last["macro_f1_mean"] < at_50[strategy]["macro_f1_mean"]
        assert sum(budget < 50 for budget in last["budgets"]) > len(last["budgets"]) / 2


def test_the_reading_by_place_keeps_the_verdicts():
    assert ("This was found after the runs on NEU-DET: their scores may be too high, their "
            "intervals likely too narrow. H6 and H5-G, read again "
            "[by place of steel](docs/protocols/by-place.md) (exploratory), keep their verdicts, "
            "but at 50 labels H6's gain is not shown on steel that no label shows."
            ) in _flat("README.md")
    loop = _summary("loop_h6_neu")["results"]
    by_group = _summary("perception_neu_groups")["primary"]
    holds = {"h6_17": loop["primary"]["ci_low"] > 0, "h5g": by_group["passed"],
             **{f"h6_{of['budget']}": of["ci_low"] > 0 for of in loop["secondary_budgets"]}}
    again = _summary("by_place_neu")["readings"]
    assert {key: of["by_place"]["ci_low"] > 0 for key, of in again.items()} == holds
    assert {key for key, of in again.items()
            if of["on_places_that_no_label_shows"]["ci_low"] <= 0} == {"h5g", "h6_50"}


def test_the_tasks_of_the_bundle_are_counted():
    assert "for Databricks; the loop is not one of them yet." in _flat("README.md")
    assert "steeldefect_loop" not in _text("databricks.yml")
    jobs = yaml.safe_load(_text("databricks.yml"))["resources"]["jobs"].values()
    tasks = {task["task_key"]: task for job in jobs for task in job["tasks"]}
    notebooks = {key for key, task in tasks.items() if "notebook_task" in task}
    ours = {key for key, task in tasks.items()
            if task.get("spark_python_task", {}).get("python_file", "").endswith("run_task.py")}
    encoder = {"ssl_pretrain", "embedding_refresh", "openset_score"}
    steps = yaml.safe_load(_text(".github/workflows/ci.yml"))["jobs"]["spark"]["steps"]
    on_spark = " ".join(_text(name) for name in re.findall(r"\S+_spark\.py", steps[-1]["run"]))
    run = {key for key in ours if re.search(r'/(\w+)\.py"', inspect.getsource(
        run_task.TASKS[key]))[1] in on_spark}
    assert notebooks | ours == set(tasks) and not notebooks & ours and encoder < ours
    # Of openset_score, the CI runs only the write of its candidates.
    assert ours - run == encoder - {"openset_score"}
    assert (f"Of the {len(tasks)} tasks of the Databricks bundle, {len(notebooks)} are stand-in "
            f"notebooks; the CI runs {len(ours - encoder)} others on a local Spark, none deployed, "
            f"and not the {len(encoder)} of the self-supervised encoder.") in _flat("README.md")


def test_the_example_is_the_one_of_the_loop_s_page():
    page = _flat("docs/inspection-loop.md")
    loop, plan, case = _commands("python -m ")
    folder = loop.split()[-1]
    assert f"`{plan.replace(folder, 'FOLDER')}`" in page
    assert f"`{case.split(f'.case {folder} ')[1]}`" in page
    row, = re.findall(r"\| 17 \| (\w+) \| \d+ \| ([\d.]+) \| ([\d.]+) \| [\d.]+ \|", page)
    asked, = re.findall(r"The plan asks for a chance of ([\d.]+):", page)
    assert (f"piece 17 was sold as {row[0]}: its chance of A was {row[1]}, of B or better "
            f"{row[2]}, and the plan asks for {asked}.") in _flat("README.md")


def test_the_code_is_where_the_page_says():
    names = re.findall(r"`([\w./]+)`", " ".join(row[2] for row in _table("How it is built")))
    assert names and [name for name in names if not (ROOT / name).exists()] == []


def _commands(program):
    block = _text("README.md").split("\n## Try it\n")[1].split("```bash\n")[1].split("```")[0]
    return [line for line in block.splitlines() if line.startswith(program)]


def test_the_packages_are_installed_as_the_lock_says():
    lock, (first, second) = _text("requirements-lock.txt"), _commands("pip install ")
    assert f"#     {first}\n" in lock
    assert f"#     {second}\n".replace(".txt -c", ".txt pytest -c") in lock
    steps = yaml.safe_load(_text(".github/workflows/ci.yml"))["jobs"]["locked"]["steps"]
    python, = (step["with"]["python-version"] for step in steps
               if step.get("uses", "").startswith("actions/setup-python"))
    assert f"in a virtual environment of Python {python}:" in _flat("README.md")


@pytest.mark.parametrize("command", _commands("python -m "))
def test_the_programs_take_the_commands(command, monkeypatch):
    class Read(Exception):
        """The arguments were read."""

    parse = argparse.ArgumentParser.parse_args

    def read(self, args=None, namespace=None):
        parse(self, args, namespace)
        raise Read

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", read)
    name, *arguments = shlex.split(command)[2:]
    module = importlib.import_module(name)
    if hasattr(module, "__path__"):
        module = importlib.import_module(f"{name}.__main__")
    with pytest.raises(Read):
        module.main(arguments)


def test_the_suite_has_as_many_tests_as_the_readme_says(request):
    said, = re.findall(r"The CI runs more than ([\d,]+) tests", _flat("README.md"))
    if request.session.testscollected < 2000:
        pytest.skip("a part of the suite only")
    assert request.session.testscollected > int(said.replace(",", ""))
