"""Inspection → OBT ingestion (batch + structured streaming).

In the target deployment, an on-prem edge job at the plant runs the inspection
segmenter and pushes only segmentation *summaries* (keys, label, 960-d vector, 24
morphology features, position/density, ADLS URIs) into a Delta landing table
``steeldefect_landing.segmentations``, so the raw images never leave the plant.
This repository has no plant feed: its demos and seed jobs use calibrated-synthetic
rows (``source_version = "synthetic-cal-v1"``).

This module lands those summaries into ``steeldefect.obt_segmentations`` using the
same ``applyInPandas`` UDF + ``sys.path``/``STEELDEFECT_WORKSPACE_ROOT`` idiom as
``flatness_clustering/databricks/01_feature_extraction.py``.  ``upsert_severity``
is the Delta ``MERGE`` used by the datamining severity job to write predictions
back into the OBT.

All Spark imports are lazy so the module loads in a plain-Python context.
"""

from __future__ import annotations

import os
import sys
from typing import Callable, Optional

from .obt_schema import (
    CNN_DIM, MORPHO_NAMES, OBT_TABLE, SOURCE_SYNTHETIC, validate_row,
)


def _ensure_workspace_on_path() -> None:
    root = os.environ.get("STEELDEFECT_WORKSPACE_ROOT", "/Workspace/Repos/steel-defect-ml-platform")
    if root not in sys.path:
        sys.path.insert(0, root)


#: Extra columns the UDF appends so the driver can route rows after validation.
_DQ_COLS = ("_dq_valid", "_dq_reason")


def _udf_struct_type():
    """OBT struct + two data-quality routing columns (``_dq_valid``, ``_dq_reason``)."""
    from pyspark.sql.types import BooleanType, StringType, StructField
    from .obt_schema import obt_struct_type
    return (obt_struct_type()
            .add(StructField("_dq_valid", BooleanType(), False))
            .add(StructField("_dq_reason", StringType(), True)))


def _backfill_morphology(d: dict, mask_loader: Callable[[str], bytes]) -> Optional[str]:
    """Fill the 24 morphology columns of row ``d`` from its mask; return None, or why not.

    The features come from the SAME extractor the rest of the stack uses, so the OBT
    columns match ``BASE_FEATURE_NAMES``. An empty mask has no morphology: its columns
    stay null. A mask that cannot be fetched, decoded or described returns the reason,
    and the row is dead-lettered with it.
    """
    import numpy as np

    from defect_clustering.features.segmentation_features import extract_segmentation_features

    from .io_utils import decode_mask_uri

    uri = d["mask_uri"]
    try:
        mask = decode_mask_uri(uri, mask_loader)
        if not np.count_nonzero(mask):
            return None
        feats = np.asarray(extract_segmentation_features(mask, aggregation="mean")).reshape(-1)
    except (OSError, ValueError) as exc:   # unreadable bytes, or not a 2-D mask
        return f"morphology backfill from {uri} failed: {type(exc).__name__}: {exc}"
    for name, val in zip(MORPHO_NAMES, feats):
        d[name] = float(val)
    return None


def _segmentation_to_obt_udf(pdf, source_version: str = SOURCE_SYNTHETIC,
                             mask_loader: Optional[Callable[[str], bytes]] = None):
    """applyInPandas inner fn: one landing partition → OBT rows TAGGED for quality.

    Each row is kept and tagged (``_dq_valid`` / ``_dq_reason``) rather than
    silently dropped, so the driver can dead-letter the rejects and enforce a
    batch-level data-quality gate.

    With a ``mask_loader`` (``uri -> bytes``, raising ``OSError`` when the bytes cannot
    be fetched), a row that has a ``mask_uri`` and no morphology gets its 24 features
    from the mask, or is dead-lettered with the reason it could not. Without one, no
    backfill is attempted and those columns stay null: the job used to call the decoder
    without a loader, which returned nothing for every mask, and a ``try`` around it
    hid any other failure too, so the backfill never ran.
    """
    import pandas as pd  # worker-side

    _ensure_workspace_on_path()
    cols = [f.name for f in _udf_struct_type().fields]
    rows = []
    for _, r in pdf.iterrows():
        d = r.to_dict()
        d.setdefault("cnn_dim", CNN_DIM)
        d.setdefault("source_version", source_version)
        reason = None
        if mask_loader is not None and pd.isna(d.get("area")) and d.get("mask_uri"):
            reason = _backfill_morphology(d, mask_loader)
        try:
            validate_row(d)
        except ValueError as exc:
            reason = str(exc) if reason is None else f"{reason}; {exc}"
        d["_dq_valid"], d["_dq_reason"] = reason is None, reason
        rows.append(d)
    # reindex to the exact schema order so the pandas→Spark mapping is by name
    return pd.DataFrame(rows).reindex(columns=cols)


def _write_obt(spark, valid_df, obt_table: str) -> None:
    """Idempotent insert into the OBT via Delta ``MERGE`` on ``segmentation_id``.

    Re-ingesting the same batch does NOT duplicate rows (the gap a plain
    ``append`` left). The first load, when the table does not exist yet, creates it
    with an append. A MERGE that fails raises: it used to fall through to that
    append, which wrote again every row the MERGE was there to skip.
    """
    from delta.tables import DeltaTable

    if spark.catalog.tableExists(obt_table):
        (DeltaTable.forName(spark, obt_table).alias("t")
            .merge(valid_df.alias("s"), "t.segmentation_id = s.segmentation_id")
            .whenNotMatchedInsertAll()
            .execute())
    else:
        valid_df.write.format("delta").mode("append").saveAsTable(obt_table)


def _handle_batch(spark, raw_df, obt_table: str, dlq_table: str,
                  source_version: str, max_bad_frac: float,
                  mask_loader: Optional[Callable[[str], bytes]] = None) -> int:
    """Validate → route → gate one (micro)batch; return rows written to the OBT."""
    from pyspark.sql import functions as F
    from .logging_utils import get_logger
    log = get_logger("steeldefect.ingestion")

    tagged = (raw_df.groupby("coil_id")
              .applyInPandas(lambda pdf: _segmentation_to_obt_udf(pdf, source_version,
                                                                  mask_loader),
                             schema=_udf_struct_type())).cache()
    total = tagged.count()
    if total == 0:
        return 0
    valid = tagged.filter(F.col("_dq_valid")).drop(*_DQ_COLS)
    invalid = tagged.filter(~F.col("_dq_valid"))
    n_bad = invalid.count()
    n_ok = total - n_bad

    if n_bad:  # dead-letter the rejects instead of dropping them
        (invalid.withColumn("dlq_ts", F.current_timestamp())
            .write.format("delta").mode("append")
            .option("mergeSchema", "true").saveAsTable(dlq_table))
    _write_obt(spark, valid, obt_table)

    bad_frac = n_bad / total
    log.info("ingest batch: %d ok, %d dead-lettered (%.2f%%)", n_ok, n_bad, 100 * bad_frac)
    if bad_frac > max_bad_frac:  # loud data-quality gate
        raise ValueError(
            f"data-quality gate failed: {bad_frac:.1%} invalid rows "
            f"(> {max_bad_frac:.1%}); rejects in dead-letter table {dlq_table}"
        )
    tagged.unpersist()
    return n_ok


def ingest_steeldefect_batch(spark, landing_table: str = "steeldefect_landing.segmentations",
                       obt_table: str = OBT_TABLE,
                       source_version: str = SOURCE_SYNTHETIC,
                       max_bad_frac: float = 0.02,
                       mask_loader: Optional[Callable[[str], bytes]] = None) -> int:
    """Batch-ingest the landing table into the OBT (idempotent MERGE + DQ gate).

    ``mask_loader`` (``uri -> bytes``) enables the morphology backfill; see
    :func:`_segmentation_to_obt_udf`. It runs on the workers, so it must pickle."""
    return _handle_batch(spark, spark.table(landing_table), obt_table,
                         f"{obt_table}_deadletter", source_version, max_bad_frac,
                         mask_loader)


def ingest_steeldefect_stream(spark, landing_table: str = "steeldefect_landing.segmentations",
                        obt_table: str = OBT_TABLE,
                        checkpoint_path: Optional[str] = None,
                        source_version: str = SOURCE_SYNTHETIC,
                        trigger: str = "availableNow",
                        max_bad_frac: float = 0.02,
                        mask_loader: Optional[Callable[[str], bytes]] = None) -> None:
    """Structured-streaming ingestion: per-microbatch idempotent MERGE + DQ gate.

    ``mask_loader``: as in :func:`ingest_steeldefect_batch`."""
    if checkpoint_path is None:
        root = os.environ.get("STEELDEFECT_DBFS_ROOT", "/dbfs/steeldefect/platform")
        checkpoint_path = f"{root}/checkpoints/obt_ingest"
    dlq = f"{obt_table}_deadletter"
    stream = spark.readStream.format("delta").table(landing_table)

    def _foreach_batch(batch_df, batch_id):
        _handle_batch(spark, batch_df, obt_table, dlq, source_version, max_bad_frac,
                      mask_loader)

    q = (
        stream.writeStream
        .option("checkpointLocation", checkpoint_path)
        .foreachBatch(_foreach_batch)
        .trigger(availableNow=(trigger == "availableNow"))
        .start()
    )
    q.awaitTermination()


def upsert_severity(spark, severity_df, obt_table: str = OBT_TABLE,
                    model_uri: Optional[str] = None) -> int:
    """MERGE predicted severity[,_lo,_hi] back into the OBT on segmentation_id, with the model
    that gave them.

    *severity_df* is a Spark DataFrame with columns
    ``segmentation_id, severity[, severity_lo, severity_hi]``, and *model_uri* the registry
    version of its model (``models:/name/3``). A row keeps nothing of the severity that it had:
    an interval that is not given is emptied, and so is the name of the former model. An OBT
    from before one of these columns is written without it.
    """
    from pyspark.sql import functions as F

    updates = severity_df.withColumn("severity_model_version", F.lit(model_uri).cast("string"))
    for end in ("severity_lo", "severity_hi"):
        if end not in severity_df.columns:
            updates = updates.withColumn(end, F.lit(None).cast("float"))
    updates.createOrReplaceTempView("_sev_updates")
    have = set(spark.table(obt_table).columns)
    set_clause = [f"t.{name} = s.{name}" for name in
                  ("severity", "severity_lo", "severity_hi", "severity_model_version")
                  if name in have]
    spark.sql(
        f"MERGE INTO {obt_table} t USING _sev_updates s "
        f"ON t.segmentation_id = s.segmentation_id "
        f"WHEN MATCHED THEN UPDATE SET {', '.join(set_clause)}"
    )
    return severity_df.count()
