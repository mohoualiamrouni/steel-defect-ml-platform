"""Seed the SteelDefect OBT with calibrated-synthetic data for a runnable demo.

Purpose: give a *real* Databricks deployment something to show, so the proof
screenshots (Delta history, MLflow A/B, Jobs run) have genuine content. The data
is synthetic but *structured*, not noise:

* CNN embeddings are drawn around a per-expert-group centroid, so the 960-D space
  actually clusters by group (P2 re-grouping becomes meaningful);
* morphology descriptors separate the groups and *drive* a latent severity, so
  the P3 severity regressor has real signal;
* ``local`` defects are written with severity left NULL on purpose, then filled
  by a real ``MERGE`` upsert — exactly the production path.

Every row carries ``source_version = synthetic-cal-v1`` (the honesty flag).

The write is split into several Delta operations so ``DESCRIBE HISTORY`` shows a
realistic lifecycle::

    CREATE TABLE  ->  WRITE (batch 1)  ->  WRITE (batch 2, later days)
                  ->  MERGE (severity upsert)  ->  OPTIMIZE (Z-ORDER)

Run on Databricks (notebook)::

    import sys; sys.path.insert(0, "/Workspace/Repos/<you>/steel-defect-ml-platform")
    from steeldefect_platform.seed_obt import seed
    summary = seed(spark, n_coils=40, with_mlflow=True)

or as a one-off task::

    python steeldefect_platform/seed_obt.py --coils 40 --with-mlflow
"""

from __future__ import annotations

import argparse
import datetime as _dt
import os
import sys
from typing import Any, Dict, List

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from steeldefect_platform.obt_schema import (  # noqa: E402
    CNN_DIM, MORPHO_NAMES, N_EXPERT_GROUPS, OBT_TABLE, SOURCE_SYNTHETIC,
    create_table, obt_struct_type, optimize_obt, validate_row,
)

# A small metallurgical taxonomy so expert_group names read realistically.
_GROUP_NAMES = [
    "inclusion", "sliver", "lamination", "shell", "scale", "scratch",
    "roll_mark", "edge_crack", "coil_break", "weld_defect", "buckle",
    "camber", "corrugation", "pinhole", "blister", "seam", "gouge",
    "dent", "stain", "oil_spot", "rust", "burr", "wave", "chatter",
    "hole", "crack", "pit", "contamination",
][:N_EXPERT_GROUPS]

_LINES = ["L1", "L2"]
_CUSTOMERS = ["AERO", "AUTO", "ENERGY"]
_GRADES = ["A", "B", "C"]


def _generate_rows(n_coils: int, seed_rng: int) -> List[Dict[str, Any]]:
    """Build OBT row dicts with structure (clustered embeddings, driven severity)."""
    import numpy as np

    rng = np.random.default_rng(seed_rng)
    cols = obt_struct_type().fieldNames()

    # per-group centroids: embeddings (960-D) and morphology (24-D) separate groups
    emb_centroids = rng.normal(0, 1.0, size=(N_EXPERT_GROUPS, CNN_DIM)).astype("float32")
    morph_centroids = rng.normal(0, 1.0, size=(N_EXPERT_GROUPS, len(MORPHO_NAMES)))
    # severity weights over a few morphology dims + a per-group base
    sev_w = rng.normal(0, 1.0, size=len(MORPHO_NAMES))
    sev_w[6:] = 0.0  # only the first shape descriptors drive severity (sparse, learnable)
    grp_sev_base = rng.uniform(-1.0, 1.0, size=N_EXPERT_GROUPS)

    base_day = _dt.date(2026, 5, 4)
    rows: List[Dict[str, Any]] = []

    for c in range(n_coils):
        coil_id = f"C{c:04d}"
        line_id = _LINES[c % len(_LINES)]
        day = base_day + _dt.timedelta(days=int(rng.integers(0, 12)))  # spread => partitions
        date_key = day.isoformat()
        customer = _CUSTOMERS[int(rng.integers(0, len(_CUSTOMERS)))]
        grade = _GRADES[int(rng.integers(0, len(_GRADES)))]
        campaign_id = f"campaign-2026-Q{1 + (day.month - 1) // 3}"
        coil_len = float(rng.uniform(500, 1500))
        coil_w = float(rng.uniform(1.0, 2.0))
        n_def = int(rng.integers(25, 70))

        for d in range(n_def):
            g = int(rng.integers(0, N_EXPERT_GROUPS))
            kind = "local" if rng.random() < 0.7 else "group"
            emb = (emb_centroids[g] + rng.normal(0, 0.35, CNN_DIM)).astype("float32")
            morph = morph_centroids[g] + rng.normal(0, 0.4, len(MORPHO_NAMES))
            seg_id = f"{coil_id}-{d:03d}"
            ts = _dt.datetime.combine(day, _dt.time(int(rng.integers(0, 24)),
                                                    int(rng.integers(0, 60))))

            row: Dict[str, Any] = {k: None for k in cols}
            row.update(
                segmentation_id=seg_id, coil_id=coil_id, line_id=line_id,
                defect_id=f"D{d:03d}", image_id=f"{coil_id}_{d:03d}.png",
                event_ts=ts, date_key=date_key, grade=grade, customer=customer,
                campaign_id=campaign_id, defect_kind=kind,
                defect_type=_GROUP_NAMES[g], expert_group=_GROUP_NAMES[g],
                expert_group_id=g, steeldefect_class_conf=float(rng.uniform(0.6, 0.99)),
                cnn_dim=CNN_DIM, cnn_vector=emb.tolist(),
                cnn_model_uri=None,   # no model drew these vectors: they are synthetic
                coil_length_m=coil_len, coil_width_m=coil_w,
                crop_uri=f"abfss://steeldefect@datalake/crops/{seg_id}.png",
                mask_uri=f"abfss://steeldefect@datalake/masks/{seg_id}.png",
                is_labeled=bool(rng.random() < 0.15), al_cycle=0,
                ingest_ts=_dt.datetime.now(), source_version=SOURCE_SYNTHETIC,
            )
            for name, val in zip(MORPHO_NAMES, morph):
                row[name] = float(val)

            if kind == "local":
                row.update(
                    pos_x_m=float(rng.uniform(0, coil_len)),
                    pos_y_m=float(rng.uniform(0, coil_w)),
                    bbox_row_min=int(rng.integers(0, 900)),
                    bbox_col_min=int(rng.integers(0, 900)),
                    bbox_row_max=int(rng.integers(900, 1024)),
                    bbox_col_max=int(rng.integers(900, 1024)),
                    # severity left NULL on purpose -> filled by the MERGE step
                )
            else:
                row.update(
                    cell_w_cm=int(rng.choice([10, 20, 50])),
                    cell_l_m=int(rng.choice([1, 2, 5])),
                    defect_count=int(rng.integers(5, 200)),
                    density_per_m2=float(rng.uniform(0.1, 8.0)),
                    coverage_frac=float(rng.uniform(0.01, 0.4)),
                )

            # latent severity (for the MERGE step) — driven by morphology + group
            row["_latent_sev"] = float(
                1.0 / (1.0 + np.exp(-(morph @ sev_w + grp_sev_base[g] + rng.normal(0, 0.3))))
            )
            validate_row(row)
            rows.append(row)

    return rows


def _to_obt_df(spark, rows: List[Dict[str, Any]]):
    """Build the OBT DataFrame (drops the helper column, casts date_key to DATE)."""
    from pyspark.sql import functions as F

    clean = [{k: v for k, v in r.items() if k != "_latent_sev"} for r in rows]
    df = spark.createDataFrame(clean, schema=obt_struct_type())
    return df.withColumn("date_key", F.to_date("date_key"))


def _severity_updates_df(spark, rows: List[Dict[str, Any]]):
    """severity (+ conformal-style band) for LOCAL defects, for the MERGE upsert."""
    import numpy as np
    from pyspark.sql.types import (FloatType, StringType, StructField,
                                   StructType)

    margin = 0.12  # CQR-style fixed half-width for the demo
    recs = [
        (r["segmentation_id"], float(r["_latent_sev"]),
         float(np.clip(r["_latent_sev"] - margin, 0, 1)),
         float(np.clip(r["_latent_sev"] + margin, 0, 1)))
        for r in rows if r["defect_kind"] == "local"
    ]
    schema = StructType([
        StructField("segmentation_id", StringType(), False),
        StructField("severity", FloatType(), True),
        StructField("severity_lo", FloatType(), True),
        StructField("severity_hi", FloatType(), True),
    ])
    return spark.createDataFrame(recs, schema=schema)


#: The registered model of the seeder's A/B demo: a model of its own, never the segmenter
#: that the A/B decision job promotes. (On Unity Catalog, a short name is completed with
#: the session's current catalog and schema.)
SEED_DEMO_MODEL = "steeldefect_segmenter_seed_demo"


def _coil_split(rows: List[Dict[str, Any]], train_frac: float = 0.7, seed: int = 0):
    """(training coils, held-out coils). The split is by coil, not by row: rows of one coil
    share its conditions, so a row split leaks them into the evaluation, and the gate
    counts coils, not rows, as independent."""
    import numpy as np

    coils = sorted({r["coil_id"] for r in rows})
    order = np.random.default_rng(seed).permutation(len(coils))
    n_train = int(round(train_frac * len(coils)))
    train = {coils[i] for i in order[:n_train]}
    return train, set(coils) - train


def _ab_slice(rows: List[Dict[str, Any]], held_out, model_a, model_b):
    """The paired evaluation slice: one row per held-out coil (its first defect, by
    segmentation_id), with the true group and the predictions and confidences of A and B
    on the same row."""
    import numpy as np
    import pandas as pd

    first: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        if r["coil_id"] in held_out:
            kept = first.get(r["coil_id"])
            if kept is None or r["segmentation_id"] < kept["segmentation_id"]:
                first[r["coil_id"]] = r
    picked = [first[c] for c in sorted(first)]
    X = np.array([r["cnn_vector"] for r in picked], dtype="float32")
    out = pd.DataFrame({
        "image_id": [r["segmentation_id"] for r in picked],
        "coil_id": [r["coil_id"] for r in picked],
        "label": [int(r["expert_group_id"]) for r in picked],
        "label_name": [r["expert_group"] for r in picked],
    })
    for tag, model in (("a", model_a), ("b", model_b)):
        out[f"pred_{tag}"] = model.predict(X).astype(int)
        out[f"confidence_{tag}"] = model.predict_proba(X).max(axis=1)
    return out


def _gate_verdict(slice_df) -> Dict[str, Any]:
    """The promotion gate's verdict on the slice: the cascade, then ``decide_promotion``
    with the shipped thresholds. The shipped taxonomy, prior and per-class margins describe
    P1's 11 classes; here the taxonomy is the OBT's 28 expert groups, the prior the slice's
    own class mix (no shipped prior describes these groups), and every class takes the
    default margins."""
    from steeldefect_active_learning.ab_testing.metrics import compute_all_metrics
    from steeldefect_active_learning.ab_testing.promotion import decide_promotion
    from steeldefect_active_learning.config import SHIPPED_CONFIG_PATH, load_config

    cfg = load_config(SHIPPED_CONFIG_PATH).ab_testing
    metrics = compute_all_metrics(
        slice_df, task="classification", alpha=cfg.alpha,
        correction=cfg.multiple_testing_correction, srm_threshold=cfg.srm_threshold,
        expected_ratio=cfg.expected_arm_ratio, bootstrap_n=cfg.bootstrap_n, bayesian=True,
        bayesian_decision_threshold=cfg.bayesian_decision_threshold,
        sequential=cfg.sequential, id_col="image_id", cluster_col="coil_id")
    gate = {**cfg.gate_kwargs(), "expected_classes": list(range(N_EXPERT_GROUPS)),
            "class_prior": "slice", "class_margins": {}, "class_false_alarm_margins": {}}
    return decide_promotion(metrics, **gate)


def _seed_ab_mlflow(spark, rows: List[Dict[str, Any]], model_name: str = SEED_DEMO_MODEL) -> bool:
    """Train A and B, let the promotion gate decide, log both to MLflow.

    A is trained on half the rows of the training coils, B on all of them. The decision is
    the gate's (:func:`_gate_verdict`), on one row per held-out coil: with the default 40
    coils, that slice is far below the size the gate plans for, so it keeps A and its
    verdict says why. As in the A/B decision job, the verdict is recorded before any
    registry write. Both models are then registered, with a signature (Unity Catalog
    requires one), as versions of ``model_name``, a demo model of the seeder's own.
    ``@champion`` is set to A, and only a ``promote_B`` moves it, through
    ``plan_promotion`` and ``apply_promotion``, the compare-and-set the job uses. Returns
    True: the verdict was logged.

    The step runs when asked for (``with_mlflow``), and up to the logged verdict any
    failure raises: a try printed it as "skipped", whatever failed, a bug of the gate
    included. The registry writes come after the verdict and may still fail without
    losing it, on a workspace whose registry refuses them: that failure is printed.
    """
    import mlflow
    import numpy as np
    from mlflow.models import infer_signature
    from sklearn.linear_model import LogisticRegression

    from steeldefect_active_learning.ab_testing.serialization import strict

    train_coils, held_out = _coil_split(rows)
    train = [r for r in rows if r["coil_id"] in train_coils]
    X = np.array([r["cnn_vector"] for r in train], dtype="float32")
    y = np.array([r["expert_group_id"] for r in train])
    half = np.random.default_rng(0).permutation(len(train))[: len(train) // 2]

    models, uris = {}, {}
    for tag, idx in (("A", half), ("B", np.arange(len(train)))):
        with mlflow.start_run(run_name=f"segmenter_{tag}"):
            models[tag] = LogisticRegression(max_iter=200).fit(X[idx], y[idx])
            mlflow.log_param("n_train_rows", int(len(idx)))
            mlflow.log_param("n_train_coils", len(train_coils))
            signature = infer_signature(X[:2], models[tag].predict(X[:2]))
            uris[tag] = mlflow.sklearn.log_model(models[tag], "model",
                                                 signature=signature).model_uri

    slice_df = _ab_slice(rows, held_out, models["A"], models["B"])
    verdict = _gate_verdict(slice_df)
    failing = [r["criterion"] for r in verdict["reasons"] if not r["passed"]]
    with mlflow.start_run(run_name="ab_decision") as run:
        mlflow.set_tags({"decision": verdict["decision"],
                         "conclusion": verdict["conclusion"],
                         "gate_version": verdict["schema"],
                         "failing_criteria": ",".join(failing) or "none",
                         "decided_by": "steeldefect_active_learning.ab_testing."
                                       "promotion.decide_promotion"})
        mlflow.log_metric("n_images", len(slice_df))
        for tag in ("a", "b"):    # descriptive: the gate judges the paired counts
            mlflow.log_metric(f"slice_accuracy_{tag}",
                              float((slice_df[f"pred_{tag}"] == slice_df["label"]).mean()))
        mlflow.log_dict(strict(verdict), "ab_decision.json")
    print(f"[seed] A/B: the gate says {verdict['decision']} ({verdict['conclusion']}) on "
          f"{len(slice_df)} held-out coils")

    try:
        from mlflow.tracking import MlflowClient

        from steeldefect_active_learning.ab_testing.promotion import (
            apply_promotion, plan_promotion, version_uri,
        )
        from steeldefect_platform.mlflow_registry import promote

        versions = {tag: int(mlflow.register_model(uris[tag], model_name).version)
                    for tag in ("A", "B")}
        # The demo model's champion is the incumbent just trained (an unconditional write
        # on the seeder's own model); the gate's verdict alone may move it to B.
        promote(model_name, versions["A"])
        plan = plan_promotion(verdict, model_name, version_uri(model_name, versions["B"]),
                              versions["B"], versions["A"])
        outcome = apply_promotion(plan, model_name, versions["B"], versions["A"])
        MlflowClient().set_tag(run.info.run_id, "promotion_status", outcome["status"])
        print(f"[seed] registry: {model_name} v{versions['A']} and v{versions['B']}; "
              f"promotion {outcome['status']}")
    except Exception as exc:  # noqa: BLE001 — a registry that refuses the writes keeps the verdict
        print(f"[seed] verdict logged; registry step failed: {type(exc).__name__}: {exc}")
    return True

def seed(spark, n_coils: int = 40, table: str = OBT_TABLE,
         with_mlflow: bool = False, rng_seed: int = 7) -> Dict[str, Any]:
    """Create the OBT and seed it across several Delta operations.

    Returns a small summary dict (row count, partitions, history depth).
    """
    print(f"[seed] creating {table} (+ companions) ...")
    create_table(spark)

    rows = _generate_rows(n_coils, rng_seed)
    cut = int(0.6 * len(rows))
    batch1, batch2 = rows[:cut], rows[cut:]

    print(f"[seed] WRITE batch 1: {len(batch1)} rows ...")
    _to_obt_df(spark, batch1).write.format("delta").mode("append").saveAsTable(table)
    print(f"[seed] WRITE batch 2 (later days): {len(batch2)} rows ...")
    _to_obt_df(spark, batch2).write.format("delta").mode("append").saveAsTable(table)

    print("[seed] MERGE: upsert severity into LOCAL defects ...")
    from steeldefect_platform.ingestion import upsert_severity
    n_merged = upsert_severity(spark, _severity_updates_df(spark, rows), table)
    print(f"[seed]   merged severity for {n_merged} local defects")

    print("[seed] OPTIMIZE ... ZORDER BY ...")
    from pyspark.errors import AnalysisException
    try:
        optimize_obt(spark, table)
    except AnalysisException as exc:     # a runtime whose SQL has no OPTIMIZE ... ZORDER BY
        print(f"[seed]   OPTIMIZE skipped on this runtime: {exc}")

    ml_ok = _seed_ab_mlflow(spark, rows) if with_mlflow else False

    # summary
    total = spark.table(table).count()
    parts = spark.table(table).select("date_key", "line_id").distinct().count()
    hist = spark.sql(f"DESCRIBE HISTORY {table}").count()
    summary = {"rows": total, "partitions": parts, "history_versions": hist,
               "mlflow_ab": ml_ok, "source_version": SOURCE_SYNTHETIC}
    print(f"[seed] DONE: {summary}")
    print("[seed] next: DESCRIBE HISTORY %s  (screenshot #3)" % table)
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Seed the SteelDefect OBT with synthetic data")
    parser.add_argument("--coils", type=int, default=40)
    parser.add_argument("--table", default=OBT_TABLE)
    parser.add_argument("--with-mlflow", action="store_true",
                        help="also train two models, log the promotion gate's verdict on "
                             "held-out coils, and register both under a demo model")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)

    from pyspark.sql import SparkSession
    spark = SparkSession.builder.getOrCreate()
    seed(spark, n_coils=args.coils, table=args.table,
         with_mlflow=args.with_mlflow, rng_seed=args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
