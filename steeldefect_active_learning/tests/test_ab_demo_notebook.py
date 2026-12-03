"""The A/B demo notebook runs the gate, and its stored outputs and prose agree.

The notebook is executed by hand (nbclient is not a dependency); these checks keep what it
stores honest: outputs from one top-to-bottom run, the decision from the gate, and the
numbers its prose quotes taken from those outputs.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

NOTEBOOK = (Path(__file__).resolve().parents[1] / "notebooks" / "02_ab_testing_demo.ipynb")


@pytest.fixture(scope="module")
def cells():
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]


def _text(cell) -> str:
    return "".join(cell["source"])


def _stdout(cell) -> str:
    return "".join("".join(o.get("text", "")) for o in cell.get("outputs", [])
                   if o.get("name") == "stdout")


def test_the_stored_outputs_come_from_one_run(cells):
    # Some cells held outputs of an older run, and the last one had never run.
    code = [c for c in cells if c["cell_type"] == "code"]
    assert [c["execution_count"] for c in code] == list(range(1, len(code) + 1))
    ids = [c.get("id") for c in cells]
    assert all(ids) and len(set(ids)) == len(ids)


def test_the_notebook_finds_the_repository_root(cells):
    # It put the parent of the working folder on sys.path, which holds the package only
    # when the notebook runs from steeldefect_active_learning/.
    assert not any('os.path.abspath("..")' in _text(c) for c in cells)
    assert "ROOT = next(" in _text(cells[1])


def test_the_gate_decides_and_the_prose_quotes_its_output(cells):
    [gate] = [c for c in cells if c["cell_type"] == "code" and "decide_promotion(" in _text(c)]
    out = _stdout(gate)
    accuracy = re.search(r"Accuracy on the 200 images: A ([\d.]+)%, B ([\d.]+)%", out)
    decision = re.search(r"Decision: (keep_A|promote_B) \((\w+)\)", out)
    assert accuracy and decision
    reading = cells[cells.index(gate) + 1]
    assert reading["cell_type"] == "markdown"
    a, b = accuracy.groups()
    assert f"({b} % against {a} %)" in _text(reading)
    assert ("keeps A" in _text(reading)) == (decision.group(1) == "keep_A")


def test_every_figure_is_drawn(cells):
    # The A/B modules switched matplotlib to Agg at import: no figure was stored.
    drawn = [c for c in cells if c["cell_type"] == "code" and "plt.show()" in _text(c)]
    assert drawn and all(any("image/png" in o.get("data", {}) for o in c["outputs"])
                         for c in drawn)
