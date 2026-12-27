"""Databricks job (Subject 3) — per-coil cutting plan (postprocessing of the inspection output).

Second task of the datamining postprocessing Job: for each coil, read its local defects
(with the severity written back by ``01_severity_score``), solve the 2D guillotine cutting
plan, and write ``steeldefect.cutting_plans`` (one row per coil, with the area-weighted
grade fractions: the H3 evidence) and ``steeldefect.cutting_plan_pieces`` (one row per
piece), with the tables' DDL types.

A plan is identified by its coil and the start date of the run (``plan_id``); a run that
computes it again replaces its rows, plan and pieces. A coil with a local defect that has
no severity yet, or no position on the coil, gets no plan, and loses the one an earlier run
of that date wrote: a plan that ignores a defect is wrong. Pieces are graded on the
severity alone, so the columns of an interval-aware grading (``sev_lo``, ``sev_hi``,
``grade_uncertain``, ``n_uncertain_pieces``) and ``cqr_coverage`` are NULL: no such grading
is implemented, here or in the local pipeline.

Spark injected by Databricks.   run:  main(spark, since="2026-05-01")
"""

from __future__ import annotations

import os
import sys

OBT_TABLE = "steeldefect.obt_segmentations"
PLANS_TABLE = "steeldefect.cutting_plans"
PIECES_TABLE = "steeldefect.cutting_plan_pieces"
#: v2 counts the defects on the coil's far edges, which v1 left out of every piece, keeps the
#: plan with the fewest cuts among those of equal value, and leaves whole a coil smaller than
#: the smallest piece, which v1 cut anyhow.
SOLVER = "guillotine_dp_v2"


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


def _plan_to_rows(plan, coil_id, plan_id, model_uri, created_ts):
    """Convert a CuttingPlan into (plan_row, [piece_rows]), keyed as the DDL names them."""
    fr = plan.grade_area_fractions()
    plan_row = {
        "plan_id": plan_id, "coil_id": coil_id, "n_pieces": int(plan.n_pieces),
        "total_value": float(plan.total_value),
        "grade_A_frac": float(fr.get("A", 0.0)),
        "grade_B_frac": float(fr.get("B", 0.0)),
        "grade_C_frac": float(fr.get("C", 0.0)),
        "scrap_frac": float(fr.get("scrap", 0.0)),
        "yield_frac": float(plan.yield_pct / 100.0),
        "n_uncertain_pieces": None, "cqr_coverage": None,
        "solver": SOLVER, "model_uri": model_uri, "created_ts": created_ts,
    }
    piece_rows = [{
        "plan_id": plan_id, "coil_id": coil_id, "piece_idx": i,
        "x0_m": float(p.x_start), "x1_m": float(p.x_end),
        "y0_m": float(p.y_start), "y1_m": float(p.y_end),
        "area_m2": float(p.area), "grade": p.grade_name,
        "piece_value": float(p.value), "max_severity": float(p.max_severity),
        "sev_lo": None, "sev_hi": None, "grade_uncertain": None,
    } for i, p in enumerate(plan.pieces)]
    return plan_row, piece_rows


def plan_coils(defects_pdf, since: str, model_uri: str, created_ts):
    """The plan and piece rows of every coil of *defects_pdf* whose defects all have a
    severity and a position on it, and the coils left out because one lacks either."""
    _bootstrap_path()
    from datamining.config import DataminingConfig
    from datamining.cutting.constraints import CuttingConstraints
    from datamining.cutting.guillotine_optimizer import compute_cutting_plan, on_coil

    cfg = DataminingConfig()
    constraints = CuttingConstraints(
        min_piece_length=cfg.min_piece_length, min_piece_width=cfg.min_piece_width,
        quality_thresholds=cfg.quality_thresholds, grade_values=cfg.grade_values,
        grade_names=cfg.grade_names, cut_cost=cfg.cut_cost,
    )
    plan_rows, piece_rows, left_out = [], [], []
    for coil_id, pdf in defects_pdf.groupby("coil_id", sort=True):
        L = float(pdf["coil_length_m"].iloc[0]); W = float(pdf["coil_width_m"].iloc[0])
        placed = on_coil(pdf["pos_x_m"], L) & on_coil(pdf["pos_y_m"], W)
        if pdf["severity"].isna().any() or not placed.all():
            left_out.append(coil_id)
            continue
        cdf = _obt_to_cutting_df(pdf)
        plan = compute_cutting_plan(cdf, constraints, coil_length=L, coil_width=W,
                                    n_length_bins=cfg.quality_grid_shape[0],
                                    n_width_bins=cfg.quality_grid_shape[1])
        pr, prs = _plan_to_rows(plan, coil_id, _plan_id(coil_id, since), model_uri, created_ts)
        plan_rows.append(pr); piece_rows.extend(prs)
    return plan_rows, piece_rows, left_out


def write_plans(spark, plan_rows, piece_rows, withdrawn=()) -> None:
    """Replace the rows of these plans, plan and pieces, with the DDL types, and delete those
    of the plan ids *withdrawn*."""
    from delta.tables import DeltaTable
    from pyspark.sql import functions as F

    from steeldefect_platform.obt_schema import ddl_frame

    plan_ids = sorted({row["plan_id"] for row in plan_rows} | set(withdrawn))
    for table, rows in ((PLANS_TABLE, plan_rows), (PIECES_TABLE, piece_rows)):
        if spark.catalog.tableExists(table):
            DeltaTable.forName(spark, table).delete(F.col("plan_id").isin(plan_ids))
        ddl_frame(spark, table, rows).write.format("delta").mode("append").saveAsTable(table)


def main(spark, since: str = "2026-01-01",
         model_uri: str = "models:/steeldefect_severity_xgb@champion") -> int:
    """Plan every coil with a local defect since *since*. *model_uri* names the severity
    model by its alias: registry stages are deprecated."""
    _bootstrap_path()
    import datetime as _dt

    coils = (spark.table(OBT_TABLE).where(f"defect_kind = 'local' AND date_key >= '{since}'")
             .select("coil_id").distinct())
    # Every local defect of those coils, whatever its date.
    defects_pdf = (spark.table(OBT_TABLE).where("defect_kind = 'local'").join(coils, "coil_id")
                   .select("coil_id", "pos_x_m", "pos_y_m", "severity", "coil_length_m",
                           "coil_width_m")
                   .toPandas())
    plan_rows, piece_rows, left_out = plan_coils(defects_pdf, since, model_uri,
                                                 _dt.datetime.now(_dt.timezone.utc))
    if left_out:
        print(f"[cutting_plan] {len(left_out)} coils have a local defect without a severity "
              f"or a position on it, and get no plan, e.g. {left_out[:3]}")
    if plan_rows or left_out:
        write_plans(spark, plan_rows, piece_rows, [_plan_id(coil, since) for coil in left_out])
    print(f"[cutting_plan] wrote {len(plan_rows)} plans / {len(piece_rows)} pieces")
    return len(plan_rows)
