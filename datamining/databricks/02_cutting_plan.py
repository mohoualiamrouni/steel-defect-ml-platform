"""Databricks job (Subject 3) — per-coil cutting plan (postprocessing of the inspection output).

Second task of the datamining postprocessing Job: for each coil, read its local defects
(with the severity written back by ``01_severity_score``), solve the 2D guillotine cutting
plan, and write ``steeldefect.cutting_plans`` (one row per coil, with the area-weighted
grade fractions: the H3 evidence) and ``steeldefect.cutting_plan_pieces`` (one row per
piece), with the tables' DDL types.

A plan is identified by its coil and the start date of the run (``plan_id``); a run that
computes it again replaces its rows, plan and pieces. A coil with a local defect that has
no severity yet, or no position on the coil, gets no plan, and loses the one an earlier run
of that date wrote: a plan that ignores a defect is wrong. So does a coil whose severities do
not all come from one model, and a coil of the test, which only a registered evaluation reads.
Pieces are graded on the severity alone, so the columns of an interval-aware grading
(``sev_lo``, ``sev_hi``, ``grade_uncertain``, ``n_uncertain_pieces``), the chances and the
expected values, and ``cqr_coverage`` are NULL: the loop's decision step
(``steeldefect_decision``) computes them.

Spark injected by Databricks (a local store works too).   run:  main(spark, since="2026-05-01")
"""

from __future__ import annotations

import os
import sys

OBT_TABLE = "steeldefect.obt_segmentations"
PLANS_TABLE = "steeldefect.cutting_plans"
PIECES_TABLE = "steeldefect.cutting_plan_pieces"


def _bootstrap_path() -> None:
    root = os.environ.get("STEELDEFECT_WORKSPACE_ROOT", "/Workspace/Repos/steel-defect-ml-platform")
    if root not in sys.path:
        sys.path.insert(0, root)


def _obt_to_cutting_df(pdf, severity_col: str = "severity"):
    """Rename OBT position columns to what the optimiser expects (x, y)."""
    out = pdf.rename(columns={"pos_x_m": "x", "pos_y_m": "y"}).copy()
    if severity_col != "severity" and severity_col in out.columns:
        out["severity"] = out[severity_col]
    return out


def _plan_id(coil_id, since: str) -> str:
    return f"{coil_id}_{since}"


def run_id(since: str) -> str:
    """The run that the plans of this start date name."""
    return f"cutting-plan-{since}"


def _models_of(pdf) -> set:
    """The severity models that the rows of these defects name, None for a row that names none
    (an OBT from before the column names none at all)."""
    if "severity_model_version" not in pdf:
        return {None}
    return {name if isinstance(name, str) else None for name in pdf["severity_model_version"]}


def plan_coils(defects_pdf, since: str, model_uri: str, created_ts, coil_sources=None):
    """The plan and piece rows of every coil of *defects_pdf* whose defects all have a severity,
    of one model, and a position on it; and the coils left out because one lacks any of these.
    A plan names the model that its defects' rows name, or *model_uri* when they name none;
    *coil_sources* is where each coil's size and layout come from, if the store says it."""
    _bootstrap_path()
    from datamining.config import DataminingConfig
    from datamining.cutting.constraints import CuttingConstraints
    from datamining.cutting.guillotine_optimizer import compute_cutting_plan, on_coil
    from datamining.cutting.plan_rows import POINT, config_of, plan_rows, source_of

    cfg = DataminingConfig()
    constraints = CuttingConstraints(
        min_piece_length=cfg.min_piece_length, min_piece_width=cfg.min_piece_width,
        quality_thresholds=cfg.quality_thresholds, grade_values=cfg.grade_values,
        grade_names=cfg.grade_names, cut_cost=cfg.cut_cost,
    )
    n_length, n_width = cfg.quality_grid_shape
    known = {**config_of(constraints, (n_length, n_width), POINT), "run_id": run_id(since),
             "classifier_model_version": None, "created_ts": created_ts}
    plans, pieces, left_out = [], [], []
    for coil_id, pdf in defects_pdf.groupby("coil_id", sort=True):
        L = float(pdf["coil_length_m"].iloc[0]); W = float(pdf["coil_width_m"].iloc[0])
        placed = on_coil(pdf["pos_x_m"], L) & on_coil(pdf["pos_y_m"], W)
        models = _models_of(pdf)
        if pdf["severity"].isna().any() or not placed.all() or len(models) > 1:
            left_out.append(coil_id)
            continue
        [model] = models
        cdf = _obt_to_cutting_df(pdf)
        plan = compute_cutting_plan(cdf, constraints, coil_length=L, coil_width=W,
                                    n_length_bins=n_length, n_width_bins=n_width)
        row, its_pieces = plan_rows(
            plan, _plan_id(coil_id, since), coil_id, **known, severity_model_version=model,
            model_uri=model or model_uri,
            source_version=source_of(pdf["source_version"].dropna(),
                                     (coil_sources or {}).get(coil_id)))
        plans.append(row); pieces.extend(its_pieces)
    return plans, pieces, left_out


def write_plans(store, plan_rows, piece_rows, withdrawn=()) -> None:
    """Replace the rows of these plans, plan and pieces, and delete those of the plan ids
    *withdrawn*. The plans of an older schema get what is known of the columns they lack."""
    from datamining.cutting.plan_rows import bring_up_to_date
    from steeldefect_platform.contract import KEYS

    bring_up_to_date(store)
    plan_ids = {row["plan_id"] for row in plan_rows} | set(withdrawn)
    for table, rows in ((PLANS_TABLE, plan_rows), (PIECES_TABLE, piece_rows)):
        store.replace(table, "plan_id", plan_ids, rows, KEYS[table])


def main(spark, since: str = "2026-01-01",
         model_uri: str = "models:/steeldefect_severity_xgb@champion") -> int:
    """Plan every coil with a local defect since *since*. *model_uri* names the severity
    model of the defects whose rows name none, by its alias: registry stages are deprecated."""
    _bootstrap_path()
    import datetime as _dt

    from datamining.cutting.plan_rows import coil_sources
    from steeldefect_platform.contract import IMAGES_TABLE, TEST_SPLIT
    from steeldefect_platform.storage import as_store

    store = as_store(spark)
    # an OBT from before the decision step may lack the column that names the model
    model = ", o.severity_model_version" if "severity_model_version" in store.columns(
        OBT_TABLE) else ""
    # Every local defect of those coils, whatever its date.
    defects_pdf = store.query(
        f"SELECT o.coil_id, o.pos_x_m, o.pos_y_m, o.severity, o.coil_length_m, o.coil_width_m,"
        f" o.source_version{model} FROM {OBT_TABLE} o JOIN (SELECT DISTINCT coil_id FROM"
        f" {OBT_TABLE} WHERE defect_kind = 'local' AND date_key >= :since) c"
        f" ON c.coil_id = o.coil_id WHERE o.defect_kind = 'local'", {"since": since})
    held = []                                       # the coils of the test: none has a plan
    if store.has_table(IMAGES_TABLE):
        test = store.query(f"SELECT DISTINCT coil_id FROM {IMAGES_TABLE}"
                           f" WHERE split = '{TEST_SPLIT}'")["coil_id"]
        of_test = defects_pdf["coil_id"].isin(test)
        held = sorted(set(defects_pdf["coil_id"][of_test]))
        defects_pdf = defects_pdf[~of_test]
    plan_rows, piece_rows, left_out = plan_coils(defects_pdf, since, model_uri,
                                                 _dt.datetime.now(_dt.timezone.utc),
                                                 coil_sources(store))
    if left_out:
        print(f"[cutting_plan] {len(left_out)} coils have a local defect without a severity "
              f"or a position on it, or severities of several models, and get no plan, "
              f"e.g. {left_out[:3]}")
    if held:
        print(f"[cutting_plan] {len(held)} coils are the test's, and get no plan")
    if plan_rows or left_out or held:
        write_plans(store, plan_rows, piece_rows,
                    [_plan_id(coil, since) for coil in (*left_out, *held)])
    print(f"[cutting_plan] wrote {len(plan_rows)} plans / {len(piece_rows)} pieces")
    return len(plan_rows)
