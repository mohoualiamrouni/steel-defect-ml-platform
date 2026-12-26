"""Only the promotion gate decides, and only known code writes the model registry.

Every tracked module, script and notebook outside the tests is parsed (the code cells of a
.ipynb one by one), and its syntax tree is searched for a promotion decision written by
hand, an MLflow tag or parameter that records one, and a registry alias or stage write.
"""
import ast
import json
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GATE = "steeldefect_active_learning/ab_testing/promotion.py"
DECISIONS = {"promote_B", "keep_A"}
MLFLOW_RECORDERS = {"set_tag", "set_tags", "log_param", "log_params"}
#: Files allowed to write a registry alias, and why.
ALIAS_WRITERS = {
    "steeldefect_platform/mlflow_registry.py": "promote() and promote_if_champion()",
    "databricks/notebooks/nb_ab.py": "the registry demo, on a model of its own",
    "steeldefect_platform/seed_obt.py": "the seeder's A/B demo, on a model of its own",
    "steeldefect_platform/demo_industrialization.py": "a round trip on a local registry",
    "flatness_clustering/notebooks/03_databricks_demo.ipynb":
        "serves a flatness version by hand, as an operator would, on a temporary local registry",
}
#: Stages were replaced by aliases; promote() keeps a fallback for MLflow < 2.9.
STAGE_WRITERS = {"steeldefect_platform/mlflow_registry.py"}


def _is_decision(node) -> bool:
    return isinstance(node, ast.Constant) and node.value in DECISIONS


def _callee(node: ast.Call) -> str:
    func = node.func
    return func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")


def violations(rel: str, code: str):
    """(line, what) for each decision written by hand and each registry write in ``code``,
    a Python source, except those that ``rel``, its repository path, is allowed."""
    found = []
    for node in ast.walk(ast.parse(code)):
        if rel != GATE:
            if isinstance(node, ast.IfExp) and (_is_decision(node.body)
                                                or _is_decision(node.orelse)):
                found.append((node.lineno, "a conditional that yields a decision"))
            elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.Return)) and _is_decision(
                    node.value):
                found.append((node.lineno, "a decision assigned or returned as a literal"))
            elif isinstance(node, ast.Dict) and any(_is_decision(v) for v in node.values):
                found.append((node.lineno, "a decision stored as a literal"))
        if isinstance(node, ast.Call):
            name = _callee(node)
            parts = list(node.args) + [k.value for k in node.keywords]
            inner = [n for p in parts for n in ast.walk(p)]
            if name in MLFLOW_RECORDERS and any(_is_decision(n) for n in inner) and any(
                    isinstance(n, ast.Constant) and n.value == "decision" for n in inner):
                found.append((node.lineno, f"{name}() records a decision written by hand"))
            if name in ("set_registered_model_alias", "delete_registered_model_alias",
                        "promote") and rel not in ALIAS_WRITERS:
                found.append((node.lineno, f"{name}() writes a registry alias"))
            if name == "transition_model_version_stage" and rel not in STAGE_WRITERS:
                found.append((node.lineno, "a registry stage transition"))
    return sorted(set(found))


def notebook_code(text: str):
    """The code cells of a notebook, without IPython magics and shell lines."""
    for cell in json.loads(text)["cells"]:
        if cell["cell_type"] == "code":
            yield "\n".join(line for line in "".join(cell["source"]).split("\n")
                            if not line.lstrip().startswith(("%", "!")))


def _sources():
    """(path, Python source) of every tracked module, script and notebook outside the
    tests; a notebook gives one source per code cell."""
    try:
        out = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z", "*.py", "*.ipynb"],
                             capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    for rel in out.decode("utf-8").split("\0"):
        if rel and "/tests/" not in f"/{rel}":
            text = (ROOT / rel).read_text(encoding="utf-8", errors="replace")
            for code in (notebook_code(text) if rel.endswith(".ipynb") else [text]):
                yield rel, code


def test_no_decision_is_made_outside_the_gate():
    # The OBT seeder and three demo notebooks tagged promote_B when B's accuracy beat A's
    # by 0.02, and the seeder moved a version of the real segmenter to Production.
    found = [(rel, line, what) for rel, code in _sources()
             for line, what in violations(rel, code)]
    assert found == []


@pytest.mark.parametrize("code", [
    'mlflow.set_tag("decision", "promote_B" if delta > 0.02 else "keep_A")',
    'decision = "keep_A" if delta <= 0.02 else "promote_B"',
    'if delta > 0.02:\n    decision = "promote_B"',
    'def rule(delta):\n    return "promote_B"',
    'mlflow.set_tags({"decision": "promote_B"})',
    'client.set_tag(run_id, "decision", "keep_A")',
    'mlflow.set_tag(key="decision", value="promote_B")',
    'row = {"decision": "keep_A", "n": 3}',
    'client.set_registered_model_alias("m", "champion", 2)',
    'promote("steeldefect_segmenter", 7)',
    'client.transition_model_version_stage("m", 1, "Production")',
], ids=["ternary", "ternary, reversed", "if statement", "return", "set_tags", "client tag",
        "keyword tag", "dict", "alias", "promote", "stage"])
def test_each_way_of_writing_a_decision_is_found(code):
    assert violations("steeldefect_platform/notebooks/demo.py", code)


def test_a_notebook_cell_is_read_as_code():
    # In a .ipynb file a double quote is stored as \", which text patterns never matched.
    cell = {"cell_type": "code", "source": ['%pip install mlflow\n',
                                            'mlflow.set_tag("decision", "promote_B")']}
    [code] = notebook_code(json.dumps({"cells": [cell]}))
    assert violations("steeldefect_active_learning/notebooks/demo.ipynb", code)


@pytest.mark.parametrize("code", [
    'if verdict["decision"] == "promote_B":\n    colour = "green"',
    'ok = verdict.get("decision") != "promote_B"',
    'mlflow.set_tags({"decision": verdict["decision"]})',
    'print(f"decision {verdict[\'decision\']}")',
])
def test_reading_a_verdict_is_not_a_decision(code):
    assert violations("scripts/make_headline_figures.py", code) == []
