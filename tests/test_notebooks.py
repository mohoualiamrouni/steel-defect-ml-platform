"""Checks on the tracked notebooks: they are published with their outputs, so the
outputs must come from one clean run of the cells as they stand."""
import json
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MAX_BYTES = 1_500_000          # a notebook is text plus its figures; past this, shrink the figures
# Control characters other than the newline: a tab or a carriage return in a cell, or a
# backslash sequence such as \t or \r that a script interpreted while writing a cell.
CONTROL = re.compile(r"[\x00-\x09\x0b-\x1f\x7f]")


def tracked_notebooks():
    try:
        out = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z", "*.ipynb"],
                             capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    paths = [ROOT / p for p in out.decode("utf-8").split("\0") if p]
    return [p for p in paths if p.is_file()]


NOTEBOOKS = tracked_notebooks()
if NOTEBOOKS is None:
    pytest.skip("not a git checkout", allow_module_level=True)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def source(cell):
    text = cell.get("source", "")
    return "".join(text) if isinstance(text, list) else text


def test_notebooks_are_tracked():
    assert NOTEBOOKS, "no tracked notebook found"


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.relative_to(ROOT).as_posix())
def test_cells_have_unique_ids(path):
    nb = load(path)
    assert (nb["nbformat"], nb["nbformat_minor"]) >= (4, 5), "cell ids need nbformat 4.5"
    ids = [cell.get("id") for cell in nb["cells"]]
    assert all(ids), "a cell has no id"
    assert len(ids) == len(set(ids)), "duplicate cell ids"


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.relative_to(ROOT).as_posix())
def test_code_cells_ran_once_in_order(path):
    counts = [cell.get("execution_count") for cell in load(path)["cells"]
              if cell["cell_type"] == "code"]
    assert counts == list(range(1, len(counts) + 1)), (
        f"execution counts {counts}: run the notebook top to bottom in a fresh kernel")


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.relative_to(ROOT).as_posix())
def test_no_error_in_outputs(path):
    errors = [f"cell {i}: {out.get('ename')}: {out.get('evalue')}"
              for i, cell in enumerate(load(path)["cells"])
              for out in cell.get("outputs", []) if out.get("output_type") == "error"]
    assert not errors, "\n".join(errors)


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.relative_to(ROOT).as_posix())
def test_sources_are_clean(path):
    problems = []
    for i, cell in enumerate(load(path)["cells"]):
        text = source(cell)
        if CONTROL.search(text):
            problems.append(f"cell {i}: control character {CONTROL.search(text).group()!r}")
        if cell["cell_type"] == "code" and "matplotlib.use(" in text:
            problems.append(f"cell {i}: matplotlib.use() switches off the inline figures")
    assert not problems, "\n".join(problems)


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.relative_to(ROOT).as_posix())
def test_size(path):
    size = path.stat().st_size
    assert size <= MAX_BYTES, f"{size:,} bytes, more than {MAX_BYTES:,}"
