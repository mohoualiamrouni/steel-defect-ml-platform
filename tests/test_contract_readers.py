"""Only the modules the data contract allows read the labels table, and the coil
simulator's truth.

Labels are the answer key: a module that selected, scored or monitored with them would leak
the evaluation into the loop. The simulator's truth (what each coil is made of, the true
severities, the flatness profiles) is the answer key of the decisions downstream.
steeldefect_platform.contract.LABEL_READERS and TRUTH_READERS name the modules that may
name these tables; the schema declares them, and tests may read them.
"""
import re
import subprocess
from pathlib import Path

from steeldefect_platform.contract import (
    LABEL_READERS, LABELS_TABLE, TRUTH_READERS, TRUTH_TABLES,
)

ROOT = Path(__file__).resolve().parents[1]
DECLARES = {"steeldefect_platform/obt_schema.py"}


def _python_files():
    out = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard",
                          "*.py"], cwd=ROOT, capture_output=True, text=True, check=True)
    return [f for f in out.stdout.split() if (ROOT / f).is_file()]


def _naming(pattern):
    return {f for f in _python_files() if pattern.search((ROOT / f).read_text(encoding="utf-8"))}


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
              r"\bTRUTH_TABLES\b"]
    naming = _naming(re.compile("|".join(names)))
    assert _outside(naming, TRUTH_READERS) == []
    assert set(TRUTH_READERS) <= naming
