"""The pages of the report that show a cutting plan."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from datamining.cutting.constraints import CuttingConstraints
from datamining.cutting.guillotine_optimizer import compute_cutting_plan
from datamining.report.report import _page_cover, _page_cutting_plan


class _Pages:
    """Keeps what a page draws instead of writing a PDF."""

    def __init__(self):
        self.lines, self.texts = [], []

    def savefig(self, fig):
        for ax in fig.axes:
            self.lines += [(line.get_color(), *map(tuple, line.get_data())) for line in ax.lines]
            self.texts += [text.get_text() for text in ax.texts]


@pytest.fixture()
def plan():
    # Two critical defects, each at the other's opposite corner: each sheet that holds one is
    # cut along its length, at another place of the width.
    defects = pd.DataFrame({"x": [105.0, 805.0], "y": [0.1, 1.4], "severity": [0.9, 0.9]})
    return compute_cutting_plan(defects, CuttingConstraints(cut_cost=0.5), 1000.0, 1.5)


def test_each_cut_is_drawn_where_the_plan_makes_it(plan):
    # A sheet's longitudinal cuts were drawn across the whole coil.
    assert len(plan.transversal_cuts) == 4
    assert sorted(len(c) for c in plan.longitudinal_cuts.values()) == [0, 0, 0, 1, 1]
    pages = _Pages()
    _page_cutting_plan(pages, np.zeros((200, 40)), plan, 1000.0, 1.5, CuttingConstraints())
    across = [tuple(x) for colour, x, _ in pages.lines if colour == "blue"]
    along = sorted((*x, *y) for colour, x, y in pages.lines if colour == "green")
    assert across == [(cut, cut) for cut in plan.transversal_cuts]
    sheets = sorted({(p.x_start, p.x_end) for p in plan.pieces if p.y_start > 0})
    assert len(sheets) == len(along) == 2
    for (x0, x1, y0, y1), sheet, defect in zip(along, sheets, (105.0, 805.0)):
        assert (x0, x1) == sheet and x0 <= defect < x1 and y0 == y1
        assert y0 in {p.y_start for p in plan.pieces if (p.x_start, p.x_end) == sheet}
    plt.close("all")


def test_the_cover_gives_the_cost_of_the_cuts(plan):
    pages = _Pages()
    _page_cover(pages, "coil-1", 1000.0, 1.5, plan, 2)
    assert plan.n_cuts == 6
    assert any("Cost of the cuts: 3.0 EUR (6 cuts)" in text for text in pages.texts)
    plt.close("all")
