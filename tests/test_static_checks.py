"""pyflakes finds nothing in the tracked modules.

It reported 53 unused imports, 21 assignments never read (one of them a figure the P2
pipeline computed and never drew), 22 f-strings without a placeholder and 5 names that
only string annotations read. The Databricks runtime gives notebooks and jobs spark,
display and dbutils, so these count as builtins; the task notebooks that
`%run ./nb_common` read names nb_common defines, checked against its top level instead.
"""
import ast
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("pyflakes")  # the CI installs it

ROOT = Path(__file__).resolve().parents[1]
RUNTIME_GLOBALS = "spark,display,dbutils"


def _top_level_names(path):
    names = set()
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names |= {(alias.asname or alias.name).split(".")[0] for alias in node.names}
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            names |= {t.id for t in node.targets if isinstance(t, ast.Name)}
    return names


def test_pyflakes_finds_nothing():
    files = subprocess.run(["git", "ls-files", "*.py"], cwd=ROOT, capture_output=True,
                           text=True, check=True).stdout.split()
    out = subprocess.run([sys.executable, "-m", "pyflakes", *files], cwd=ROOT,
                         capture_output=True, text=True,
                         env={**os.environ, "PYFLAKES_BUILTINS": RUNTIME_GLOBALS})
    assert not out.stderr.strip(), out.stderr
    shared = _top_level_names(ROOT / "databricks" / "notebooks" / "nb_common.py")
    runs_common = {f for f in files
                   if "%run ./nb_common" in (ROOT / f).read_text(encoding="utf-8")}
    problems = []
    for line in out.stdout.splitlines():
        found = re.match(r"(.+?):\d+:(?:\d+:)? undefined name '(\w+)'", line)
        if found and found.group(1).replace("\\", "/") in runs_common and found.group(2) in shared:
            continue
        problems.append(line)
    assert problems == []
