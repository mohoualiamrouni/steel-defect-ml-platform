"""The bundle's dispatched tasks name real tasks, with parameters their entrypoints accept."""
from __future__ import annotations

import ast
import inspect
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from steeldefect_platform import run_task

ROOT = Path(__file__).resolve().parents[2]
BUNDLE = ROOT / "databricks.yml"


def _bundle() -> dict:
    return yaml.safe_load(BUNDLE.read_text(encoding="utf-8"))


def _dispatched():
    """(job name, task) for every task that runs steeldefect_platform/run_task.py."""
    for job_name, job in _bundle()["resources"]["jobs"].items():
        for task in job["tasks"]:
            spt = task.get("spark_python_task")
            if spt and spt["python_file"] == "steeldefect_platform/run_task.py":
                yield job_name, task


def _filled(argument: str) -> str:
    """A task argument with its job parameters, dynamic values and bundle variables filled
    in: Databricks splices their text into the argument."""
    argument = re.sub(r"\{\{job\.parameters\.\w+\}\}", "7", argument)
    argument = argument.replace("{{job.run_id}}", "1234567890")
    assert "{{" not in argument, argument
    return re.sub(r"\$\{var\.\w+\}", "x", argument)


def test_every_notebook_the_bundle_runs_is_a_tracked_databricks_notebook():
    # Six notebook paths are written by hand in databricks.yml; a typo would only show at
    # `databricks bundle validate`. Each %run in them must find its notebook beside it.
    tracked = set(subprocess.run(["git", "-C", str(ROOT), "ls-files"], capture_output=True,
                                 text=True, check=True).stdout.split())
    paths = [task["notebook_task"]["notebook_path"]
             for job in _bundle()["resources"]["jobs"].values() for task in job["tasks"]
             if "notebook_task" in task]
    assert len(paths) == 6
    for path in paths:
        notebook = (ROOT / path).resolve()
        assert notebook.is_file() and notebook.relative_to(ROOT).as_posix() in tracked, path
        text = notebook.read_text(encoding="utf-8")
        assert text.startswith("# Databricks notebook source"), path
        for target in re.findall(r"^# MAGIC %run (\S+)$", text, flags=re.M):
            assert (notebook.parent / (target + ".py")).resolve().is_file(), (path, target)


def test_the_notebook_folder_never_shadows_the_databricks_sdk():
    # databricks/ holds notebooks, not a package. With an __init__.py (or a databricks.py at
    # the root) it would shadow the databricks-sdk distribution wherever the repository comes
    # before site-packages on the path: under pytest, and on the cluster, where run_task.py and
    # the job scripts put the bundle root first.
    assert not (ROOT / "databricks" / "__init__.py").exists()
    assert not (ROOT / "databricks.py").exists()


def test_every_dispatched_task_names_its_task_and_passes_parameters_it_accepts():
    names = set()
    for job_name, task in _dispatched():
        argv = [_filled(argument) for argument in task["spark_python_task"]["parameters"]]
        name, kwargs = run_task.parse(argv)              # as the dispatcher reads them
        assert name == task["task_key"], job_name
        inspect.signature(run_task.TASKS[name]).bind(**kwargs)
        names.add(name)
    assert {"ab_decision", "drift_monitor"} <= names


def test_the_drift_check_runs_on_demand_once_at_a_time_and_the_daily_job_has_no_drift_task():
    # The daily job's drift_monitor task ran nb_drift.py, which split the OBT's first 600
    # vectors in halves and permuted single images, whatever the campaigns: it is gone.
    jobs = _bundle()["resources"]["jobs"]
    daily = jobs["steeldefect_obt_daily"]
    assert [t["task_key"] for t in daily["tasks"]] == [
        "ingest", "severity_score", "cutting_plan", "optimize_obt"]
    assert not (ROOT / "nb_drift.py").exists()
    assert not (ROOT / "databricks" / "notebooks" / "nb_drift.py").exists()
    job = jobs["steeldefect_drift_check"]
    assert "schedule" not in job and job["max_concurrent_runs"] == 1
    assert job["email_notifications"]["on_failure"] == ["${var.alert_email}"]
    assert {p["name"]: p["default"] for p in job["parameters"]} == {
        "reference_campaign": "", "current_campaign": "", "embedding_model_uri": "",
        "dry_run": "false"}
    [env] = job["environments"]
    assert env["spec"] == {"client": "2"}
    [task] = job["tasks"]
    assert task["task_key"] == "drift_monitor" and task["environment_key"] == env["environment_key"]
    # Each value is its own argument; the run id is the job run's, which a person running
    # the job cannot set.
    expected = ["drift_monitor"]
    for name in [p["name"] for p in job["parameters"]]:
        expected += ["--param", f"{name}={{{{job.parameters.{name}}}}}"]
    expected += ["--param", "run_id={{job.run_id}}"]
    assert task["spark_python_task"]["parameters"] == expected
    name, kwargs = run_task.parse([_filled(a) for a in expected])
    assert kwargs == {"reference_campaign": "7", "current_campaign": "7",
                      "embedding_model_uri": "7", "dry_run": "7", "run_id": "1234567890"}


def test_the_ab_decision_job_runs_the_gate_one_run_at_a_time():
    # The bundle's A/B task used to run nb_ab.py, which registers two versions and decides
    # nothing; that notebook is now a registry demo, under a name that says so.
    bundle = _bundle()
    jobs = bundle["resources"]["jobs"]
    job = jobs["steeldefect_ab_decision"]
    assert job["max_concurrent_runs"] == 1
    assert {p["name"]: p["default"] for p in job["parameters"]} == {
        "eval_dataset_id": "", "model_a_version": "", "model_b_version": "", "promote": "true"}
    # Each value is one argument of its own: spliced into a JSON template, a typed id
    # could close its string and add keys.
    [task] = job["tasks"]
    expected = ["ab_decision"]
    for name in [p["name"] for p in job["parameters"]] + ["model_name", "registry_uri"]:
        value = {"model_name": "${var.segmenter_model}",
                 "registry_uri": "databricks-uc"}.get(name, f"{{{{job.parameters.{name}}}}}")
        expected += ["--param", f"{name}={value}"]
    assert task["spark_python_task"]["parameters"] == expected
    # The decision promotes a Unity Catalog model, named in full; the registry demo writes
    # @champion of a model of its own.
    model = bundle["variables"]["segmenter_model"]["default"]
    assert model == "main.steeldefect.steeldefect_segmenter"
    demo = jobs["steeldefect_registry_demo"]["tasks"]
    assert [(t["task_key"], t["notebook_task"]["notebook_path"]) for t in demo] == [
        ("register_versions", "./databricks/notebooks/nb_ab.py")]
    [demo_model] = re.findall(r'^MODEL = "([^"]+)"$',
                              (ROOT / "databricks" / "notebooks" / "nb_ab.py").read_text(encoding="utf-8"), flags=re.M)
    assert demo_model == "main.steeldefect.steeldefect_segmenter_registry_demo" != model


def _arguments(task) -> dict:
    return run_task.parse([_filled(a) for a in task["spark_python_task"]["parameters"]])[1]


def test_the_flatness_jobs_train_on_demand_and_serve_the_champion_hourly():
    bundle = _bundle()
    jobs = bundle["resources"]["jobs"]
    # Unity Catalog names a model in full.
    assert bundle["variables"]["flatness_model"]["default"].count(".") == 2

    train = jobs["steeldefect_flatness_train"]
    assert "schedule" not in train and train["max_concurrent_runs"] == 1
    features, fit = train["tasks"]
    assert (features["task_key"], fit["task_key"]) == ("flatness_features", "flatness_train")
    assert fit["depends_on"] == [{"task_key": "flatness_features"}]
    raw = fit["spark_python_task"]["parameters"]
    assert "model_name=${var.flatness_model}" in raw and "registry_uri=databricks-uc" in raw
    # Training registers a version; nothing in the job names the alias it would serve.
    assert not any("alias" in str(a) for t in train["tasks"]
                   for a in t["spark_python_task"]["parameters"])

    assign = jobs["steeldefect_flatness_assign"]
    assert "quartz_cron_expression" in assign["schedule"] and assign["max_concurrent_runs"] == 1
    [task] = assign["tasks"]
    raw = task["spark_python_task"]["parameters"]
    assert "mode=incremental" in raw and "checkpoint_path=${var.flatness_checkpoint}" in raw
    assert _arguments(task)["registry_uri"] == "databricks-uc"


def test_the_regroup_jobs_train_on_release_and_serve_the_champion_hourly():
    bundle = _bundle()
    jobs = bundle["resources"]["jobs"]
    assert bundle["variables"]["regroup_model"]["default"] == (
        "main.steeldefect.steeldefect_defect_clusterer")

    train = jobs["steeldefect_regroup_release"]
    assert "schedule" not in train and train["max_concurrent_runs"] == 1
    [fit] = train["tasks"]
    assert fit["task_key"] == "defect_regroup_train"
    arguments = _arguments(fit)
    assert (arguments["model_name"], arguments["registry_uri"]) == ("x", "databricks-uc")
    # Training registers a version; nothing in the job names the alias it would serve.
    assert not any("alias" in str(a) for a in fit["spark_python_task"]["parameters"])

    assign = jobs["steeldefect_regroup_assign"]
    assert "quartz_cron_expression" in assign["schedule"] and assign["max_concurrent_runs"] == 1
    [task] = assign["tasks"]
    assert task["task_key"] == "online_regroup"
    raw = task["spark_python_task"]["parameters"]
    assert "mode=incremental" in raw and "checkpoint_path=${var.regroup_checkpoint}" in raw
    assert _arguments(task)["registry_uri"] == "databricks-uc"


@pytest.mark.parametrize("task, script", [
    ("flatness_features", "flatness_clustering/databricks/01_feature_extraction.py"),
    ("flatness_train", "flatness_clustering/databricks/02_clustering_training.py"),
    ("flatness_assign", "flatness_clustering/databricks/03_online_assignment.py"),
    ("defect_regroup_train", "defect_clustering/databricks/02_regroup_train.py"),
    ("online_regroup", "defect_clustering/databricks/03_online_regroup.py"),
    ("drift_monitor", "steeldefect_monitoring/databricks/01_drift_check.py"),
])
def test_the_entrypoints_take_their_scripts_parameters(task, script):
    # The entrypoints spell their scripts' parameters out, so that the bundle's arguments
    # are checked against them; they must not drift apart.
    from steeldefect_platform.jobs import _load_script

    main = inspect.signature(_load_script(script).main)
    params = [p for name, p in main.parameters.items() if name != "spark"]
    wrapper = inspect.signature(run_task.TASKS[task])
    assert [(p.name, p.default) for p in wrapper.parameters.values()] == [
        (p.name, p.default) for p in params]


#: Distributions of requirements.txt that the serverless environment version 2, which the
#: jobs select with ``client: "2"``, does not ship (Databricks release notes, "Serverless
#: environment version 2", installed Python libraries; read on 15 December 2026). It ships
#: numpy, pandas, scipy, scikit-learn, Pillow, PyYAML, joblib and statsmodels, and
#: mlflow-skinny, which provides the ``mlflow`` module.
NOT_IN_SERVERLESS_V2 = {"torch", "torchvision", "tqdm", "scikit-image", "umap-learn", "hdbscan",
                        "xgboost", "opencv-python-headless", "h5py", "optuna",
                        "imbalanced-learn", "boruta", "shap", "ruptures"}
FIRST_PARTY = ("steeldefect_ssl", "steeldefect_platform", "steeldefect_active_learning",
               "defect_clustering", "datamining", "flatness_clustering",
               "steeldefect_monitoring")


def _script_of(task_name: str) -> Path:
    match = re.search(r'_load_script\("([^"]+)"\)', inspect.getsource(run_task.TASKS[task_name]))
    return ROOT / match.group(1)


def _first_party_imports(script: Path) -> list:
    """The repository's modules that a job script imports, at any depth of its code."""
    found = set()
    for node in ast.walk(ast.parse(script.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            found.add(node.module)
        elif isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
    return sorted(m for m in found if m.split(".")[0] in FIRST_PARTY)


def _loaded_distributions(modules: list) -> set:
    """The distributions that importing *modules* loads, in a fresh interpreter: the tests
    run before this one have imported much more."""
    lines = [
        "import importlib, json, sys",
        f"sys.path.insert(0, {str(ROOT)!r})",
        *[f"importlib.import_module({m!r})" for m in modules],
        "from importlib import metadata",
        "owners = metadata.packages_distributions()",
        "print(json.dumps(sorted({d.lower() for m in list(sys.modules)",
        "                         for d in owners.get(m.split('.')[0], [])})))",
    ]
    out = subprocess.run([sys.executable, "-c", chr(10).join(lines)], capture_output=True,
                         text=True, check=True)
    return set(json.loads(out.stdout.strip().splitlines()[-1]))


@pytest.mark.parametrize("job_name", sorted({job for job, _ in _dispatched()}))
def test_a_job_environment_installs_what_its_tasks_import_beyond_the_base(job_name):
    # The SSL job's environment had neither torch nor torchvision, which its three tasks
    # import: they would have failed on their first line.
    job = _bundle()["resources"]["jobs"][job_name]
    declared = {d.lower() for env in job.get("environments", [])
                for d in env["spec"].get("dependencies", [])}
    modules = sorted({m for _, task in _dispatched() if _ == job_name
                      for m in _first_party_imports(_script_of(task["task_key"]))})
    needed = _loaded_distributions(modules) & NOT_IN_SERVERLESS_V2
    assert sorted(needed - declared) == [], f"{job_name} imports these, which it does not install"

