"""Only the modules the data contract allows read the labels table, and the coil
simulator's truth.

Labels are the answer key: a module that selected, scored or monitored with them would leak
the evaluation into the loop. The simulator's truth (what each coil is made of, the true
severities, the flatness profiles) is the answer key of the decisions downstream.
steeldefect_platform.contract.LABEL_READERS and TRUTH_READERS name the modules that may
name these tables and, for the truth, the classes, the severities and the scrap bands of the
manifest's coils, the simulator's rule, or the modules that hand them out; the schema declares
them, and tests may read them. This stops a mistake, not a module that would hide what it reads:
a name built at run time, or the package under an alias, is not seen.
"""
import ast
import re
import subprocess
from pathlib import Path

import pytest

from steeldefect_platform.contract import (
    LABEL_READERS, LABELS_TABLE, TRUTH_READERS, TRUTH_TABLES,
)

ROOT = Path(__file__).resolve().parents[1]
DECLARES = {"steeldefect_platform/obt_schema.py"}
#: What hands out the simulator's truth: the drawn severities, the coils they were placed on, what
#: the plans are worth, and the rule's base severity of each class.
GIVES_TRUTH = re.compile(r"^steeldefect_decision\.(truth|regret|evaluation)\b|\bBASE_SEVERITY$")


def _python_files():
    out = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard",
                          "*.py"], cwd=ROOT, capture_output=True, text=True, check=True)
    return [f for f in out.stdout.split() if (ROOT / f).is_file()]


def _naming(pattern):
    return {f for f in _python_files() if pattern.search((ROOT / f).read_text(encoding="utf-8"))}


def _reached(file, code):
    """The full names that the code of a module reaches: those it imports, the attributes it
    takes of a name, and the strings it calls a function with (``importlib.import_module``)."""
    package = file.split("/")[:-1]
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, ast.Import):
            yield from (name.name for name in node.names)
        elif isinstance(node, ast.ImportFrom):
            above = package[:len(package) - node.level + 1] if node.level else []
            base = ".".join([*above, *([node.module] if node.module else [])])
            yield from (base, *(f"{base}.{name.name}" for name in node.names))
        elif isinstance(node, ast.Attribute):
            yield f"{node.value.id if isinstance(node.value, ast.Name) else ''}.{node.attr}"
        elif isinstance(node, ast.Call):
            yield from (arg.value for arg in node.args
                        if isinstance(arg, ast.Constant) and isinstance(arg.value, str))


def _reaching(pattern):
    return {f for f in _python_files()
            if any(map(pattern.search, _reached(f, (ROOT / f).read_text(encoding="utf-8"))))}


def _outside(naming, allowed):
    return sorted(f for f in naming
                  if f not in allowed and f not in DECLARES and "/tests/" not in f
                  and not f.startswith("tests/"))


def test_only_the_allowed_modules_name_the_labels_table():
    naming = _naming(re.compile(re.escape(LABELS_TABLE) + r"\b|\bLABELS_TABLE\b"))
    assert _outside(naming, LABEL_READERS) == []
    assert set(LABEL_READERS) <= naming      # the list names no module that has left


def test_only_the_allowed_modules_name_the_simulator_truth():
    names = [re.escape(t) + r"\b" for t in TRUTH_TABLES]
    names += [r"\bSIM_COILS_TABLE\b", r"\bSIM_IMAGES_TABLE\b", r"\bSIM_FLATNESS_TABLE\b",
              r"\bSIM_PLAN_VALUES_TABLE\b", r"\bTRUTH_TABLES\b"]
    # what each coil is made of, by the columns or by the functions that give it
    names += [r"\bseverity_(?:true|rule|noise|outlier|draws)\b", r"\bin_scrap_band\b",
              r"\bhas_scrap_band\b", r"\bscrap_band_(?:start|end|length)_m\b",
              r"\bclass_mixture\b"]
    naming = _naming(re.compile("|".join(names))) | _reaching(GIVES_TRUTH)
    assert _outside(naming, TRUTH_READERS) == []
    assert set(TRUTH_READERS) <= naming


@pytest.mark.parametrize("code", [
    "from steeldefect_decision import truth",
    "import steeldefect_decision.truth as t",
    "from steeldefect_decision.truth import images_of",
    "from steeldefect_decision import evaluation, planning",
    "from steeldefect_decision import (\n    planning,\n    regret,\n)",
    "def plan():\n    from . import truth",
    "from .truth import images_of",
    "from ..steeldefect_decision import regret as r",
    "import steeldefect_decision\nsteeldefect_decision.truth.images_of(frames, 'pool')",
    "importlib.import_module('steeldefect_decision.truth').images_of(frames, 'pool')",
    "__import__('steeldefect_decision.regret')",
    "from steeldefect_simulator.coils import BASE_SEVERITY",
    "from steeldefect_simulator import coils as sim\nmean = sim.BASE_SEVERITY[name] * area",
    "import steeldefect_simulator.coils\nsteeldefect_simulator.coils.BASE_SEVERITY"])
def test_the_truth_is_seen_however_a_module_reaches_it(code):
    assert any(map(GIVES_TRUTH.search, _reached("steeldefect_decision/planning.py", code)))


@pytest.mark.parametrize("code", [
    "from steeldefect_decision import campaign, inference, planning, severity, step",
    "from . import severity\nseverity.fit(classes, area, measured, groups, names)",
    "import steeldefect_decision\nsteeldefect_decision.planning.plans(planner, believed)",
    "importlib.import_module('steeldefect_decision.severity')",
    "from steeldefect_simulator import coils as sim\nsim.SCRAP_BAND_P"])
def test_what_makes_a_plan_is_not_taken_for_the_truth(code):
    assert not any(map(GIVES_TRUTH.search, _reached("steeldefect_decision/planning.py", code)))
