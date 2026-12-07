"""
Databricks Script 1 — Read the training rows
============================================

Reads the rows the regrouping is trained on from the OBT (``steeldefect.obt_segmentations``):
the defects with a CNN vector (``serving.ASSIGNABLE``), with the columns of
``serving.INPUT_COLUMNS``. When there are more than ``subsample_n``, a sample stratified on
``strat_col`` is drawn in Spark, before the rows are collected on the driver.

The features themselves (the 960-d CNN block and the 24 morphology descriptors, which the
model sees as the mean and the max over a segmentation's one region) are built and checked
row by row by ``defect_clustering.serving.feature_blocks``.

Entry point: ``read_training_rows(spark, ...)``, called by ``02_regroup_train.py``.
"""

from __future__ import annotations

import os
import sys

OBT_TABLE = "steeldefect.obt_segmentations"


def _repo_root() -> str:
    """``STEELDEFECT_WORKSPACE_ROOT`` when set (as ``jobs._load_script`` reads it), else the
    checkout that holds this script."""
    return (os.environ.get("STEELDEFECT_WORKSPACE_ROOT")
            or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def _bootstrap_path() -> None:
    root = _repo_root()
    if root not in sys.path:
        sys.path.insert(0, root)


def read_training_rows(spark, obt_table: str = OBT_TABLE, subsample_n: int = 8000,
                       strat_col: str = "expert_group", random_state: int = 42):
    """The assignable OBT rows, as a pandas DataFrame, sampled down to about
    ``subsample_n`` (0: all of them) with the same fraction in every ``strat_col`` group.

    Spark's ``sampleBy`` draws each row with the probability of its group, so the sample
    size is ``subsample_n`` in expectation, not exactly.
    """
    _bootstrap_path()
    from defect_clustering.serving import ASSIGNABLE, INPUT_COLUMNS

    df = spark.table(obt_table).where(ASSIGNABLE).select(*INPUT_COLUMNS)
    n_total = df.count()
    if 0 < subsample_n < n_total:
        fraction = float(subsample_n) / n_total
        fractions = {r[strat_col]: fraction for r in df.select(strat_col).distinct().collect()}
        df = df.sampleBy(strat_col, fractions=fractions, seed=random_state)
    return df.toPandas()
