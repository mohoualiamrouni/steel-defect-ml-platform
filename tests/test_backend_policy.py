"""Library modules draw with the backend their caller chose; command lines pick Agg.

A module that switched matplotlib to Agg at import, or while one of its functions ran, left
a notebook that had imported it showing none of its later figures (one method switched to
TkAgg when it had no file to write). Only a command line, which writes its figures to
files and shows none, picks a backend, and it does so before it runs.
"""
import ast
import importlib
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

#: The only functions allowed to choose a backend: command lines.
BACKEND_CHOOSERS = {
    ("datamining/pipeline/run_pipeline.py", "main"),
    ("defect_clustering/pipeline/train_pipeline.py", "main"),
    ("defect_clustering/scripts/make_umap_plots.py", "main"),
    ("flatness_clustering/pipeline/train_pipeline.py", "main"),
    ("scripts/make_headline_figures.py", "main"),
    ("steeldefect_active_learning/pipeline/main_pipeline.py", "main"),
    ("steeldefect_ssl/eval/render_plots.py", "main"),
    ("steeldefect_ssl/pipeline/run_pipeline.py", "main"),
}

#: Modules that draw, or run code that draws, imported together under another backend.
PLOTTING_MODULES = [
    "datamining.report.report",
    "datamining.pipeline.run_pipeline",
    "defect_clustering.clustering.advanced_viz",
    "defect_clustering.clustering.metrics",
    "defect_clustering.clustering.outlier_detection",
    "defect_clustering.pipeline.train_pipeline",
    "flatness_clustering.clustering.advanced_viz",
    "flatness_clustering.clustering.metrics",
    "flatness_clustering.clustering.report",
    "flatness_clustering.pipeline.train_pipeline",
    "make_headline_figures",
    "steeldefect_active_learning.active_learning.budget_curve",
    "steeldefect_active_learning.active_learning.calibration",
    "steeldefect_active_learning.active_learning.pipeline_al",
    "steeldefect_active_learning.pipeline.main_pipeline",
    "steeldefect_ssl.eval.plots",
    "steeldefect_ssl.eval.render_plots",
]


def _library_sources():
    tracked = subprocess.run(["git", "ls-files", "*.py"], cwd=ROOT, capture_output=True,
                             text=True, check=True).stdout.split()
    return [p for p in tracked
            if not p.startswith("tests/") and "/tests/" not in p and p != "conftest.py"]


def _backend_calls(tree):
    """Yield (function name or None, line) for each matplotlib.use or switch_backend call."""
    aliases = {"matplotlib"} | {a.asname for node in ast.walk(tree) if isinstance(node, ast.Import)
                                for a in node.names if a.name == "matplotlib" and a.asname}

    def visit(node, function):
        for child in ast.iter_child_nodes(node):
            inner = child.name if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) else function
            if isinstance(child, ast.Call) and isinstance(child.func, ast.Attribute):
                owner = child.func.value
                if ((child.func.attr == "use" and isinstance(owner, ast.Name) and owner.id in aliases)
                        or child.func.attr == "switch_backend"):
                    yield function, child.lineno
            yield from visit(child, inner)

    yield from visit(tree, None)


def test_only_command_lines_choose_a_backend():
    offenders = []
    for path in _library_sources():
        tree = ast.parse((ROOT / path).read_text(encoding="utf-8"), filename=path)
        for function, line in _backend_calls(tree):
            if (path, function) not in BACKEND_CHOOSERS:
                offenders.append(f"{path}:{line} ({function or 'module level'})")
    assert offenders == []


def test_every_listed_command_line_still_chooses_one():
    found = set()
    for path, _ in BACKEND_CHOOSERS:
        tree = ast.parse((ROOT / path).read_text(encoding="utf-8"), filename=path)
        found |= {(path, function) for function, _ in _backend_calls(tree)}
    assert found == BACKEND_CHOOSERS


def test_importing_the_plotting_modules_leaves_the_backend_alone():
    # The subprocess runs from the root; scripts/ holds make_headline_figures, outside packages.
    code = ("import sys; sys.path.insert(0, 'scripts'); "
            "import matplotlib; matplotlib.use('svg'); import importlib; "
            f"[importlib.import_module(m) for m in {PLOTTING_MODULES!r}]; "
            "print(matplotlib.get_backend())")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip().splitlines()[-1].lower() == "svg"


@pytest.mark.parametrize("module, runner, needs_dirs, result", [
    ("datamining.pipeline.run_pipeline", "run_pipeline", False, None),
    # The P2, flatness and P4 runners return a summary, whose failed_steps main() checks.
    ("defect_clustering.pipeline.train_pipeline", "run_training", False, {"failed_steps": []}),
    ("flatness_clustering.pipeline.train_pipeline", "run_training", False, {"failed_steps": []}),
    ("steeldefect_ssl.pipeline.run_pipeline", "run_pipeline", False, {"failed_steps": []}),
    # The renderer returns the figures that failed, which main() records in <out_dir>.
    ("steeldefect_ssl.eval.render_plots", "render", True, []),
])
def test_a_command_line_picks_agg_before_it_runs(monkeypatch, tmp_path, module, runner,
                                                 needs_dirs, result):
    import matplotlib
    mod = importlib.import_module(module)
    chosen, runs = [], []
    argv = [str(tmp_path), str(tmp_path / "plots")] if needs_dirs else []
    monkeypatch.setattr(matplotlib, "use", lambda name, *a, **k: chosen.append(name))
    monkeypatch.setattr(mod, runner, lambda *a, **k: runs.append(list(chosen)) or result)
    mod.main(argv)
    assert runs == [["Agg"]]
