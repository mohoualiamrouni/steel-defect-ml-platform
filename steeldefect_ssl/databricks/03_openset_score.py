"""Databricks task: score the stream for novelty -> ``steeldefect.novelty_candidates``.

Loads the SSL encoder, fits the open-set scorer on the known labeled crops,
scores the stream (known + held-out novel family), and writes the novelty
candidates to the Delta companion table when a Spark session is supplied (the
computation itself is CPU-local). Returns the open-set summary (AUROC / FPR95 /
#flagged) — the H4-B evidence.

The write goes through the table's DDL, and a write that fails fails the task. It
was best-effort: the rows were typed by Spark's inference (a bigint
``proposed_family_id`` where the DDL declares INT, which Delta refuses), and the
refusal was printed as "skipped" in a task that ended as a success.
"""

from __future__ import annotations

import os
import sys

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

_DEFAULT_CFG = os.path.join(_REPO, "steeldefect_ssl", "config", "pipeline_config.yaml")

NOVELTY_TABLE = "steeldefect.novelty_candidates"


def candidate_frame(paths, scores, flagged, encoder_uri: str, scorer: str, run_id: str,
                    source_version: str, created_ts):
    """The rows of ``steeldefect.novelty_candidates``, one per scored image, typed as the
    DDL declares them. The job proposes no family: ``proposed_family_id`` is -1 on every
    row. ``created_ts`` is a timezone-aware timestamp."""
    import numpy as np
    import pandas as pd

    if created_ts.tzinfo is None:
        raise ValueError("created_ts must be timezone-aware (UTC)")
    ids = [str(p) for p in paths]
    n = len(ids)
    return pd.DataFrame({
        "segmentation_id": ids,
        "image_id": ids,
        "encoder_uri": [encoder_uri] * n,
        "scorer": [scorer] * n,
        "novelty_score": np.asarray(scores, dtype=np.float64),
        "is_novel_flag": np.asarray(flagged, dtype=bool),
        "proposed_family_id": np.full(n, -1, dtype=np.int32),
        "run_id": [run_id] * n,
        "source_version": [source_version] * n,
        "created_ts": pd.Series([created_ts.tz_convert("UTC")] * n, dtype="datetime64[ns, UTC]"),
    })


def write_candidates(spark, frame) -> None:
    """Append ``frame`` to the table, which is created from its DDL if absent."""
    from steeldefect_platform.obt_schema import COMPANION_DDL, ddl_schema

    spark.sql(COMPANION_DDL[NOVELTY_TABLE])
    (spark.createDataFrame(frame, schema=ddl_schema(NOVELTY_TABLE))
          .write.format("delta").mode("append").saveAsTable(NOVELTY_TABLE))


def main(spark=None, since: str = "2026-01-01", run_id: str = "ssl-dev",
         config: str = _DEFAULT_CFG, **kw) -> dict:
    import numpy as np

    from steeldefect_ssl import SOURCE_SYNTHETIC
    from steeldefect_ssl.config import load_config
    from steeldefect_ssl.data.pool_builder import build_pools
    from steeldefect_ssl.data.ssl_dataset import LabeledEvalDataset
    from steeldefect_ssl.models.encoder import embed_dataset
    from steeldefect_ssl.openset.evaluate import auroc_aupr_fpr95
    from steeldefect_ssl.openset.scorers import build_scorer
    from steeldefect_ssl.ssl.trainer import EncoderBundle

    cfg = load_config(config)
    pools = build_pools(cfg.data)
    encoder = EncoderBundle.load(cfg.ssl.checkpoint).build(cfg.runtime.device)

    def emb(df):
        X, y, _ = embed_dataset(
            encoder, LabeledEvalDataset(df, None, cfg.data.image_size), cfg.runtime.device)
        return X, y

    X_lab, y_lab = emb(pools["labeled"])
    X_stream, _ = emb(pools["stream"])
    is_novel = pools["stream"]["is_novel"].to_numpy().astype(bool)

    scorer = build_scorer(cfg.openset.scorer, cfg.openset.shrinkage,
                          cfg.openset.knn_k, cfg.runtime.seed)
    scorer.fit(X_lab, y_lab)
    scores = scorer.score(X_stream)
    metrics = auroc_aupr_fpr95(scores, is_novel)
    # flag the top novelty scores (one-sided threshold at the known 95th pct)
    thr = float(np.percentile(scores[~is_novel], 95)) if (~is_novel).any() else float(np.median(scores))
    flagged = scores >= thr
    n_flag = int(flagged.sum())
    print(f"[openset_score] AUROC={metrics['auroc']:.3f} FPR95={metrics['fpr95']:.3f} "
          f"flagged={n_flag}/{len(scores)}")

    if spark is not None:
        import pandas as pd

        frame = candidate_frame(pools["stream"]["path"], scores, flagged, cfg.ssl.checkpoint,
                                cfg.openset.scorer, run_id, SOURCE_SYNTHETIC,
                                pd.Timestamp.now(tz="UTC").floor("us"))
        write_candidates(spark, frame)
        print(f"[openset_score] wrote {len(frame)} rows -> {NOVELTY_TABLE}")

    return {"run_id": run_id, "n_scored": int(len(scores)), "n_flagged": n_flag, **metrics}


if __name__ == "__main__":
    main(None)
