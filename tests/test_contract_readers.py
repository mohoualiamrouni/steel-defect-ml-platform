"""Only the modules the data contract allows read the labels table.

Labels are the answer key: a module that selected, scored or monitored with them would leak
the evaluation into the loop. steeldefect_platform.contract.LABEL_READERS names the modules
that may name the table; the schema declares it, and tests may read it.
"""
import re
import subprocess
from pathlib import Path

from steeldefect_platform.contract import LABEL_READERS, LABELS_TABLE

ROOT = Path(__file__).resolve().parents[1]
DECLARES = {"steeldefect_platform/obt_schema.py"}


def _python_files():
    out = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard",
                          "*.py"], cwd=ROOT, capture_output=True, text=True, check=True)
    return [f for f in out.stdout.split() if (ROOT / f).is_file()]


def test_only_the_allowed_modules_name_the_labels_table():
    pattern = re.compile(re.escape(LABELS_TABLE) + r"\b|\bLABELS_TABLE\b")
    naming = {f for f in _python_files()
              if pattern.search((ROOT / f).read_text(encoding="utf-8"))}
    outside = sorted(f for f in naming
                     if f not in LABEL_READERS and f not in DECLARES and "/tests/" not in f
                     and not f.startswith("tests/"))
    assert outside == []
    assert set(LABEL_READERS) <= naming      # the list names no module that has left
