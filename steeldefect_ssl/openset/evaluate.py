"""Open-set evaluation metrics + the PatchCore baseline bridge (P1).

``auroc_aupr_fpr95`` is the standard OOD-detection scoreboard.
``baseline_patchcore_score`` reuses P1's ``PatchCoreDetector`` (fit on the
``clean`` family, score the stream) so the SSL-feature scorer can be compared
against the pixel-patch anomaly detector at *family-level* novelty.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def auroc_aupr_fpr95(scores: np.ndarray, is_novel: np.ndarray) -> Dict[str, float]:
    scores = np.asarray(scores, dtype=float)
    y = np.asarray(is_novel).astype(int)
    if y.min() == y.max():            # degenerate (all/none novel)
        return {"auroc": float("nan"), "aupr": float("nan"), "fpr95": float("nan")}
    auroc = float(roc_auc_score(y, scores))
    aupr = float(average_precision_score(y, scores))
    fpr, tpr, _ = roc_curve(y, scores)
    idx = np.searchsorted(tpr, 0.95, side="left")
    idx = min(idx, len(fpr) - 1)
    return {"auroc": auroc, "aupr": aupr, "fpr95": float(fpr[idx])}


class BaselineUnavailable(RuntimeError):
    """The PatchCore baseline cannot run here: P1's detector or torchvision is missing,
    or the ImageNet weights its backbone downloads, or the clean images, cannot be read."""


def baseline_patchcore_score(clean_paths: List[str], stream_paths: List[str],
                             device: str = "cpu",
                             image_size: int = 224) -> np.ndarray:
    """PatchCore novelty scores for the stream (fit on clean).

    Raises :class:`BaselineUnavailable` when the detector cannot be built and fitted
    (an ImportError or an OSError, a failed weight download included); any other error
    raises as it is. It returned None for any error, and the run reported no baseline
    without saying that it was asked for one."""
    from PIL import Image

    def _load_rgb(paths):
        return [Image.open(p).convert("RGB").resize((image_size, image_size))
                for p in paths]

    try:
        from steeldefect_active_learning.active_learning.anomaly import PatchCoreDetector
        det = PatchCoreDetector(backbone="resnet18", device=device, image_size=image_size)
        det.fit(_load_rgb(clean_paths))
    except (ImportError, OSError) as exc:
        raise BaselineUnavailable(f"{type(exc).__name__}: {exc}") from exc
    return np.asarray(det.score(_load_rgb(stream_paths)), dtype=float)
