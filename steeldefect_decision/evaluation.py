"""What the stored plans are worth under the coil simulator's rule, written to
``steeldefect.sim_plan_values``.

A plan's own row says what the models believe of it. This module makes each plan of a run again
from its rows (:mod:`steeldefect_decision.step` wrote them), checks that it is the plan whose
pieces the store holds, and values it as :mod:`steeldefect_decision.regret` does: on average over
the rule's noise and scrap band, beside the plan that knows the rule's own chances (the oracle),
and for the severities that were drawn, beside the best plan had they been known. The oracle knows
the chance of each grade without a band, not where a band may fall: with the band, a plan can be
worth a little more than it.

It reads the simulator's truth, and nothing that plans may read what it writes. The coils of the
pool hold the images that taught the heads and the severity model, and those of the A/B slice the
images on which the champion was chosen: what their plans are worth describes the run, and says
little of a head on new coils. That takes the test, which no store holds a plan of.
"""
from __future__ import annotations

import datetime as _dt
from typing import Any, Dict, List, Mapping, Optional

import numpy as np

from datamining.cutting.constraints import severity_grades
from datamining.cutting.guillotine_optimizer import describe
from datamining.cutting.plan_rows import settings_of
from steeldefect_decision import planning, regret, truth
from steeldefect_decision.step import CHANCES, coils_of
from steeldefect_platform.contract import (
    KEYS, PLAN_DEFECTS_TABLE, PLAN_PIECES_TABLE, PLANS_TABLE, SIM_IMAGES_TABLE,
    SIM_PLAN_VALUES_TABLE, ensure_table,
)
from steeldefect_platform.obt_schema import OBT_TABLE


def _believed(defects, policy: str, thresholds) -> np.ndarray:
    """What the policy believed of the defects' grades, from the rows of their plan."""
    if policy == planning.EXPECTED:
        return defects[list(CHANCES)].to_numpy(dtype=float)
    end = {planning.POINT: "severity", planning.UPPER: "severity_hi"}[policy]
    return severity_grades(defects[end], thresholds)


def _check_same(coils, plan_ids, believed, pieces, constraints, grid) -> None:
    """Each plan made again from its rows is the one whose pieces the store holds."""
    sides = ["x0_m", "x1_m", "y0_m", "y1_m"]
    held = {plan_id: mine[sides].to_numpy(dtype=float)
            for plan_id, mine in pieces.groupby("plan_id", sort=False)}
    for coil, plan_id in zip(coils, plan_ids):
        planner = coil.planner(constraints, grid)
        [plan] = planning.plans(planner, believed[None, coil.defects])
        again = [[p.x_start, p.x_end, p.y_start, p.y_end] for p in describe(
            planner, plan, np.zeros(len(plan), dtype=int), np.zeros(len(coil.x)),
            constraints).pieces]
        mine = held.get(plan_id, np.empty((0, 4)))
        if len(mine) != len(again) or not np.allclose(mine, again, rtol=0.0, atol=1e-9):
            raise ValueError(f"the pieces of the plan {plan_id} are not those that its rows make")


def value_plans(store, frames: Mapping, run_id: str,
                now: Optional[_dt.datetime] = None) -> Dict[str, Any]:
    """Value the plans that the decision step made in the run ``run_id``, on the layout that the
    store holds; ``frames`` is the simulator's manifest. Returns their means per coil, in m² of
    grade A, for each split, and the share of its defects whose severity by the rule lies in its
    interval."""
    plans = store.query(f"SELECT plan_id, coil_id, config_json, source_version FROM {PLANS_TABLE}"
                        f" WHERE run_id = :run_id AND classifier_model_version IS NOT NULL"
                        f" ORDER BY coil_id", {"run_id": run_id})
    if plans.empty:
        raise ValueError(f"the decision step has made no plan in the run {run_id!r}")
    [config] = set(plans["config_json"])                    # a run has one: the step's rule
    constraints, grid, policy, _ = settings_of(config)
    thresholds = constraints.quality_thresholds
    of_run = {"run_id": run_id}
    defects = store.query(
        f"SELECT d.*, o.image_id, o.coil_id, o.pos_x_m, o.pos_y_m, o.coil_length_m,"
        f" o.coil_width_m, s.severity_true, s.severity_rule FROM {PLAN_DEFECTS_TABLE} d"
        f" JOIN {PLANS_TABLE} p ON p.plan_id = d.plan_id"
        f" JOIN {OBT_TABLE} o ON o.segmentation_id = d.segmentation_id"
        f" JOIN {SIM_IMAGES_TABLE} s ON s.image_id = o.image_id WHERE p.run_id = :run_id"
        f" ORDER BY o.coil_id, d.segmentation_id", of_run)
    pieces = store.query(f"SELECT k.* FROM {PLAN_PIECES_TABLE} k JOIN {PLANS_TABLE} p"
                         f" ON p.plan_id = k.plan_id WHERE p.run_id = :run_id"
                         f" ORDER BY k.plan_id, k.piece_idx", of_run)
    believed = _believed(defects, policy, thresholds)
    severity = defects["severity_true"].to_numpy(dtype=float)
    coils: List[regret.Placed] = [
        regret.Placed(c.coil_id, c.length_m, c.width_m, c.defects, c.x, c.y,
                      unit=np.arange(len(c.x)), in_band=np.zeros(len(c.x), dtype=bool),
                      severity=severity[c.defects]) for c in coils_of(defects)]
    if [c.coil_id for c in coils] != plans["coil_id"].tolist():
        raise ValueError(f"the plans of the run {run_id!r} have lost their defects")
    _check_same(coils, plans["plan_id"], believed, pieces, constraints, grid)
    images = frames["images"].set_index("image_id").loc[defects["image_id"]]
    chances = truth.grade_chances(images["class_name"], images["defect_area"], thresholds)
    made, oracle = (regret.values(coils, b[None], chances, constraints, grid)
                    for b in (believed, chances))
    covered = ((defects["severity_lo"] <= defects["severity_rule"])
               & (defects["severity_rule"] <= defects["severity_hi"])).to_numpy()
    columns = {"value": made.expected[:, 0], "oracle_value": oracle.expected[:, 0],
               "value_without_band": made.without_band[:, 0],
               "oracle_value_without_band": oracle.without_band[:, 0],
               "drawn_value": made.drawn[:, 0], "best_drawn_value": made.best,
               "failing_area_m2": made.failing[:, 0],
               "severities_covered": np.array([covered[c.defects].mean() for c in coils])}
    created = now or _dt.datetime.now(_dt.timezone.utc)
    rows = [{"plan_id": plan.plan_id, "coil_id": plan.coil_id, "run_id": run_id,
             "source_version": plan.source_version, "created_ts": created,
             **{name: float(of[k]) for name, of in columns.items()}}
            for k, plan in enumerate(plans.itertuples(index=False))]
    ensure_table(store, SIM_PLAN_VALUES_TABLE)
    store.replace(SIM_PLAN_VALUES_TABLE, "plan_id", plans["plan_id"], rows,
                  KEYS[SIM_PLAN_VALUES_TABLE])
    subset = images["subset"].to_numpy()                                   # of each defect
    split = np.array([subset[c.defects[0]] for c in coils])
    return {name: {"plans": int((split == name).sum()),
                   **{column: float(of[split == name].mean()) for column, of in columns.items()},
                   "severities_covered": float(covered[subset == name].mean())}
            for name in sorted(set(split))}
