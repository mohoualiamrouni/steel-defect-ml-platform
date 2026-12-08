"""Databricks task: pretrain the SSL foundation encoder on the unlabeled stream.

In production the unlabeled crops come from the OBT (``crop_uri``); here they are
the calibrated-synthetic pool (``source_version='synthetic-cal-v1'``). The
heavy lifting is the CPU ``steeldefect_ssl`` code; MLflow is used only to log the run
and register the encoder, which happens on Databricks (a Spark session is given) or
when ``register`` asks for it, so that the script also runs locally without it.

    python steeldefect_ssl/databricks/01_ssl_pretrain.py --run_id ssl-2026-06 --epochs 20
"""

from __future__ import annotations

import os
import sys
from typing import Optional

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

_DEFAULT_CFG = os.path.join(_REPO, "steeldefect_ssl", "config", "pipeline_config.yaml")


def main(spark=None, run_id: str = "ssl-dev", epochs: int = 20,
         config: str = _DEFAULT_CFG, register: Optional[bool] = None, **kw) -> dict:
    """Train the encoder, save its checkpoint and, when ``register`` is true (by default:
    when a Spark session is given), log the run and register the encoder as a new
    version of ``steeldefect_ssl_encoder``. A registration that fails fails the task: it
    was best-effort, printed as "skipped" in a task that ended as a success."""
    from steeldefect_ssl.config import load_config
    from steeldefect_ssl.data.pool_builder import build_pools
    from steeldefect_ssl.ssl.trainer import train_encoder

    cfg = load_config(config)
    cfg.ssl.epochs = int(epochs)
    cfg.ssl.compare = False                       # the comparison run is for the report, not prod
    pools = build_pools(cfg.data)
    bundle = train_encoder(cfg, pools["unlabeled"]["path"].tolist(),
                           device=cfg.runtime.device, log=print)
    bundle.save(cfg.ssl.checkpoint)
    final_loss = bundle.history.get("final_loss")
    print(f"[ssl_pretrain] encoder -> {cfg.ssl.checkpoint} (final_loss={final_loss})")

    if register is None:
        register = spark is not None
    if register:
        import mlflow
        import mlflow.pytorch

        from steeldefect_platform.mlflow_registry import SSL_ENCODER
        with mlflow.start_run(run_name=f"ssl_pretrain_{run_id}"):
            mlflow.log_params({"method": cfg.ssl.method, "epochs": cfg.ssl.epochs,
                               "embed_dim": cfg.encoder.embed_dim, "run_id": run_id})
            if final_loss is not None:      # a loss nothing computed was logged as 0.0
                mlflow.log_metric("final_loss", float(final_loss))
            mlflow.pytorch.log_model(bundle.build("cpu"), "model",
                                     registered_model_name=SSL_ENCODER)
        print(f"[ssl_pretrain] registered MLflow model '{SSL_ENCODER}'")

    return {"run_id": run_id, "checkpoint": cfg.ssl.checkpoint, "final_loss": final_loss,
            "registered": bool(register)}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_id", default="ssl-dev")
    ap.add_argument("--epochs", type=int, default=20)
    a = ap.parse_args()
    main(None, run_id=a.run_id, epochs=a.epochs)
