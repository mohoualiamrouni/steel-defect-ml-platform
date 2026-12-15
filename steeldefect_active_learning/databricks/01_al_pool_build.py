"""Databricks job 1 (Subject 1) — Active-Learning pool build.

Reads the unlabeled pool from the Delta OBT, selects a budget of candidates from what the
OBT already holds (the 960-d inspection embedding and the on-line classifier's
confidence: no CNN forward pass), and appends them to ``steeldefect.al_candidates`` for
the labeling UI. After the expert labels them, a MERGE flips ``is_labeled`` on the OBT
rows.

The job runs only the selection methods that need nothing but an embedding and a
per-row uncertainty, :data:`JOB_METHODS`. BADGE needs the model's gradient embeddings
and the BALD family its MC-dropout passes; CAL and SIMILAR need class probabilities.
``auto`` follows the phases of ``candidate_selector._auto_budget_strategy`` with the
labeled counts of the OBT, and runs uncertainty within clusters (``stratified``) where a
phase calls for a method that the job cannot run. The ``strategy`` column records the
method that ran.

Mirrors the structure of ``flatness_clustering/databricks/`` (sys.path /
STEELDEFECT_WORKSPACE_ROOT bootstrap, applyInPandas-free batch read). Spark is injected
by Databricks.

    run:  main(spark, cycle_start="2026-05-01", budget=200)
"""

from __future__ import annotations

import os
import sys
from typing import Dict, Optional

OBT_TABLE = "steeldefect.obt_segmentations"
CANDIDATES_TABLE = "steeldefect.al_candidates"

#: The selection methods that run on the OBT's embedding and on-line confidence alone.
JOB_METHODS = ("typiclust", "coreset", "stratified", "sensitivity", "similar_submodular")

#: The local defects that the pool is drawn from: not labeled yet, with an embedding and
#: an on-line confidence.
POOL_FILTER = ("is_labeled = false AND defect_kind = 'local' AND cnn_vector IS NOT NULL "
               "AND steeldefect_class_conf IS NOT NULL")


def _bootstrap_path() -> None:
    root = os.environ.get("STEELDEFECT_WORKSPACE_ROOT", "/Workspace/Repos/steel-defect-ml-platform")
    if root not in sys.path:
        sys.path.insert(0, root)


def read_unlabeled_pool(spark, cycle_start: str, limit: Optional[int] = None):
    """The unlabeled-pool rows (local defects) since *cycle_start*.

    A row without an on-line confidence has no uncertainty to rank it by: it is left out
    of the pool rather than given an invented one (:func:`unscored_count` counts them).
    """
    q = (
        spark.table(OBT_TABLE)
        .where(f"{POOL_FILTER} AND date_key >= '{cycle_start}'")
        .select("segmentation_id", "image_id", "crop_uri", "cnn_vector",
                "steeldefect_class_conf", "expert_group_id", "defect_type")
    )
    return q.limit(limit) if limit else q


def unscored_count(spark, cycle_start: str) -> int:
    """Unlabeled local defects since *cycle_start* with an embedding and no confidence."""
    return (spark.table(OBT_TABLE)
            .where("is_labeled = false AND defect_kind = 'local' AND cnn_vector IS NOT NULL "
                   f"AND steeldefect_class_conf IS NULL AND date_key >= '{cycle_start}'")
            .count())


def labeled_counts(spark) -> Dict[int, int]:
    """``{expert_group_id: n}`` of the local defects already labeled."""
    rows = (spark.table(OBT_TABLE)
            .where("is_labeled = true AND defect_kind = 'local'")
            .groupBy("expert_group_id").count().collect())
    return {int(r["expert_group_id"]): int(r["count"]) for r in rows
            if r["expert_group_id"] is not None}


def resolve_strategy(strategy: str, budget: int, labeled: Dict[int, int],
                     n_classes: int = 28) -> str:
    """The method to run: *strategy* itself, or the phase of ``auto`` for *labeled*.

    ``auto`` is ``_auto_budget_strategy`` given the labeled counts: TypiClust while fewer
    than 2 x *n_classes* defects are labeled; where it would then pick BADGE or SIMILAR,
    which need the model, ``stratified``. *n_classes* is the number of expert groups.
    """
    if strategy != "auto":
        if strategy not in JOB_METHODS:
            raise ValueError(f"the pool-build job cannot run {strategy!r}: it has only the "
                             f"OBT's embedding and on-line confidence; use one of "
                             f"{JOB_METHODS} or 'auto'")
        return strategy
    _bootstrap_path()
    from steeldefect_active_learning.active_learning.candidate_selector import (
        _auto_budget_strategy,
    )
    phase = _auto_budget_strategy(budget=budget, n_labeled=sum(labeled.values()),
                                  class_counts=labeled, n_classes=n_classes)
    return phase if phase in JOB_METHODS else "stratified"


def score_and_select(pool_pdf, budget: int, strategy: str, n_classes: int = 28,
                     random_state: int = 42):
    """Select *budget* candidates of *pool_pdf* with *strategy*, one of :data:`JOB_METHODS`.

    The uncertainty of a row is the least confidence of the on-line classifier,
    ``1 - steeldefect_class_conf``. ``score_diversity``, ``score_anomaly`` and
    ``score_total`` are NULL: the job computes none of them, and ``rank`` holds the order
    of selection. Returns a candidates DataFrame (pandas).
    """
    if strategy not in JOB_METHODS:
        raise ValueError(f"strategy {strategy!r} is not one of {JOB_METHODS}")
    _bootstrap_path()
    import numpy as np
    import pandas as pd
    from steeldefect_active_learning.active_learning.candidate_selector import select_candidates
    from steeldefect_active_learning.active_learning.clustering import cluster_embeddings

    ids = pool_pdf["segmentation_id"].tolist()
    if len(set(ids)) != len(ids):
        raise ValueError("the pool repeats a segmentation_id")
    embs = {i: np.asarray(v, dtype=np.float32) for i, v in zip(ids, pool_pdf["cnn_vector"])}
    unc = {i: float(1.0 - c) for i, c in zip(ids, pool_pdf["steeldefect_class_conf"])}
    clusters = cluster_embeddings(embs, n_clusters=min(n_classes, len(ids)), method="kmeans",
                                  random_state=random_state)
    selected = select_candidates(
        uncertainty_scores=unc,
        cluster_assignments=clusters,
        labeling_budget=budget,
        method=strategy,
        embeddings_dict=embs,
        random_state=random_state,
    )
    image_of = dict(zip(ids, pool_pdf["image_id"]))
    return pd.DataFrame([{
        "segmentation_id": i,
        "image_id": image_of[i],
        "strategy": strategy,
        "score_uncertainty": unc[i],
        "score_diversity": None,
        "score_anomaly": None,
        "score_total": None,
        "rank": rank,
        "selected": True,
    } for rank, i in enumerate(selected)])


def _plain(value):
    """A value Spark's schema check accepts: NumPy scalars as Python ones, NaN as None."""
    if hasattr(value, "item"):
        value = value.item()
    return None if isinstance(value, float) and value != value else value


def write_al_candidates(spark, scored_pdf, al_cycle: int, model_uri: str,
                        created_ts=None) -> None:
    """Append the scored candidates to ``steeldefect.al_candidates``, with its DDL types.

    ``created_ts`` defaults to now, in UTC: a timestamp, not its ISO text.
    """
    import datetime as _dt

    from steeldefect_platform.obt_schema import ddl_frame

    created_ts = created_ts or _dt.datetime.now(_dt.timezone.utc)
    rows = [{**{key: _plain(value) for key, value in row.items()},
             "al_cycle": int(al_cycle), "model_uri": model_uri, "created_ts": created_ts}
            for row in scored_pdf.to_dict("records")]
    (ddl_frame(spark, CANDIDATES_TABLE, rows)
     .write.format("delta").mode("append").saveAsTable(CANDIDATES_TABLE))


def main(spark, cycle_start: str, budget: int = 200, strategy: str = "auto",
         al_cycle: int = 0, model_uri: str = "models:/steeldefect_segmenter@champion",
         n_classes: int = 28) -> int:
    """Build one cycle's candidates. *model_uri* names the model whose embedding and
    confidence the OBT holds, by its alias: registry stages are deprecated."""
    _bootstrap_path()
    resolved = resolve_strategy(strategy, budget, labeled_counts(spark), n_classes)
    pool_pdf = read_unlabeled_pool(spark, cycle_start).toPandas()
    unscored = unscored_count(spark, cycle_start)
    if unscored:
        print(f"[al_pool_build] {unscored} unlabeled local defects have no on-line "
              f"confidence and are left out of the pool")
    if pool_pdf.empty:
        print(f"[al_pool_build] no unlabeled rows since {cycle_start}")
        return 0
    scored = score_and_select(pool_pdf, budget=budget, strategy=resolved, n_classes=n_classes)
    write_al_candidates(spark, scored, al_cycle=al_cycle, model_uri=model_uri)
    print(f"[al_pool_build] wrote {len(scored)} candidates to {CANDIDATES_TABLE} "
          f"(cycle {al_cycle}, strategy {resolved})")
    return len(scored)
