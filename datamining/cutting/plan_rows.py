"""The rows of a cutting plan in ``steeldefect.cutting_plans`` and
``steeldefect.cutting_plan_pieces``: the one writer of their columns, for P3's job
(``datamining/databricks/02_cutting_plan.py``) and for the loop's decision step
(``steeldefect_decision/step.py``).

A plan's row holds all that the plan was made with (:func:`config_of`), and what its writer did not
compute stays NULL: P3 grades a piece by the severity of its worst defect, so the chance of a
grade, the severity's interval and the expected values are the decision step's.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd

from datamining.cutting.constraints import CuttingConstraints
from datamining.cutting.guillotine_optimizer import CuttingPlan
from steeldefect_platform.contract import (
    COILS_TABLE, PLAN_PIECES_TABLE, PLANS_TABLE, ensure_table,
)
from steeldefect_platform.obt_schema import OBT_TABLE

#: v2 counts the defects on the coil's far edges, which v1 left out of every piece, keeps the
#: plan with the fewest cuts among those of equal value, and leaves whole a coil smaller than
#: the smallest piece, which v1 cut anyhow.
SOLVER, FIRST_SOLVER = "guillotine_dp_v2", "guillotine_dp_v1"
#: The policy of P3's plans: each defect has the grade of its predicted severity, for certain.
POINT = "point"


def _spelt(value: Any) -> Any:
    """A number as a configuration holds it, whatever type its caller gave: with a cost of 20 or
    of 20.0 it is one configuration, and has one digest."""
    return value if value is None or isinstance(value, str) else float(value)


def config_of(constraints: CuttingConstraints, grid: Tuple[int, int], policy: str,
              promise: Optional[float] = None) -> Dict[str, Any]:
    """The columns that say what a plan was made with: its policy, the cost of a cut, and the whole
    configuration as JSON with its SHA-256. ``promise`` is the chance that a piece must have of
    holding the grade it is given (None: its worst predicted severity gives it)."""
    of_a_piece = {name: [_spelt(v) for v in value] if isinstance(value, (list, tuple))
                  else _spelt(value) for name, value in dataclasses.asdict(constraints).items()}
    config = json.dumps({"constraints": of_a_piece, "grid": [int(n) for n in grid],
                         "policy": policy, "promise": _spelt(promise)},
                        sort_keys=True, allow_nan=False)
    return {"policy": policy, "cut_cost": float(constraints.cut_cost), "config_json": config,
            "config_sha256": hashlib.sha256(config.encode("utf-8")).hexdigest()}


def settings_of(config_json: str) -> Tuple[CuttingConstraints, Tuple[int, int], str,
                                           Optional[float]]:
    """The constraints, the grid, the policy and the promise that :func:`config_of` wrote."""
    config = json.loads(config_json)
    constraints = {name: tuple(value) if isinstance(value, list) else value
                   for name, value in config["constraints"].items()}
    return (CuttingConstraints(**constraints), tuple(config["grid"]), config["policy"],
            config["promise"])


def coil_sources(store) -> Dict[str, str]:
    """The ``source_version`` of each coil's own row: where its size and the places of its defects
    come from. Nothing in a store without the table of the coils."""
    if not store.has_table(COILS_TABLE):
        return {}
    found = store.query(f"SELECT coil_id, source_version FROM {COILS_TABLE}"
                        f" WHERE source_version IS NOT NULL")
    return dict(zip(found["coil_id"], found["source_version"]))


def source_of(defects: Iterable[str], coil: Optional[str] = None) -> Optional[str]:
    """The ``source_version`` of a plan: that of the ``defects`` it was made for, or all of theirs,
    and that of their ``coil``. A simulated coil is so named beside the real images that it holds.
    None when no defect states its source: the coil's alone would not be the plan's."""
    versions = set(defects)
    return " + ".join(sorted(versions | ({coil} if coil else set()))) if versions else None


def plan_rows(plan: CuttingPlan, plan_id: str, coil_id: str,
              **known: Any) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """The plan's row and its pieces' rows. ``known`` holds the plan's other columns: those of
    :func:`config_of`, the versions of the models, the source, the run and the time."""
    share = plan.grade_area_fractions()
    row = {"plan_id": plan_id, "coil_id": coil_id, "n_pieces": int(plan.n_pieces),
           "total_value": float(plan.total_value),
           **{f"grade_{g}_frac": float(share.get(g, 0.0)) for g in "ABC"},
           "scrap_frac": float(share.get("scrap", 0.0)),
           "yield_frac": float(plan.yield_pct / 100.0), "n_uncertain_pieces": None,
           "cqr_coverage": None, "solver": SOLVER, "n_cuts": int(plan.n_cuts),
           "net_value": float(plan.net_value), "expected_value": None, **known}
    pieces = [{"plan_id": plan_id, "coil_id": coil_id, "piece_idx": i,
               "x0_m": float(p.x_start), "x1_m": float(p.x_end),
               "y0_m": float(p.y_start), "y1_m": float(p.y_end),
               "area_m2": float(p.area), "grade": p.grade_name, "piece_value": float(p.value),
               "max_severity": float(p.max_severity), "sev_lo": None, "sev_hi": None,
               "grade_uncertain": None, "grade_chance": None, "expected_value": None}
              for i, p in enumerate(plan.pieces)]
    return row, pieces


def bring_up_to_date(store, tables: Sequence[str] = (PLANS_TABLE, PLAN_PIECES_TABLE)) -> int:
    """Create the plans' ``tables``, or add to older ones the columns they lack, and write in the
    plans from before these columns what is known of them; how many there were.

    They were all planned at the predicted severities, each with one cut fewer than it has pieces.
    The first solver had no cost of a cut, and the cost that the second one was given is not on
    record: it stays NULL, and so does the net value. So does what follows from a number of pieces
    or a value that a plan does not state. Without a defect in the OBT, a plan's source stays NULL,
    which the contract reports. A plan that the table holds twice, or that has no ``plan_id``, is
    left as it is: no key names it, and the contract reports it too."""
    for table in tables:
        ensure_table(store, table)
    old = store.query(f"SELECT p.plan_id, p.coil_id, p.n_pieces, p.total_value, p.solver"
                      f" FROM {PLANS_TABLE} p JOIN (SELECT plan_id FROM {PLANS_TABLE}"
                      f" GROUP BY plan_id HAVING COUNT(*) = 1) k ON k.plan_id = p.plan_id"
                      f" WHERE p.policy IS NULL")
    if old.empty:
        return 0
    sources: Dict[str, List[str]] = {}
    if store.has_table(OBT_TABLE):
        found = store.query(f"SELECT DISTINCT o.coil_id, o.source_version FROM {OBT_TABLE} o"
                            f" JOIN {PLANS_TABLE} p ON p.coil_id = o.coil_id"
                            f" WHERE p.policy IS NULL AND o.source_version IS NOT NULL")
        for coil_id, version in zip(found["coil_id"], found["source_version"]):
            sources.setdefault(coil_id, []).append(version)
    of_coil = coil_sources(store)
    rows = []
    for plan in old.itertuples(index=False):
        free, uncounted = plan.solver == FIRST_SOLVER, pd.isna(plan.n_pieces)
        rows.append({"plan_id": plan.plan_id, "policy": POINT,
                     "n_cuts": None if uncounted else int(plan.n_pieces) - 1,
                     "cut_cost": 0.0 if free else None,
                     "net_value": float(plan.total_value) if free and pd.notna(plan.total_value)
                     else None,
                     "source_version": source_of(sources.get(plan.coil_id, []),
                                                 of_coil.get(plan.coil_id))})
    store.update(PLANS_TABLE, rows, keys=("plan_id",))
    return len(rows)
