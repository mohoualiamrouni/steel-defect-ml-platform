"""Two drift detectors on synthetic streams, as the industrialization demo uses them.

* **ADWIN** (Bifet & Gavaldà 2007) — an adaptive sliding window over a stream
  of scalar statistics (e.g. the per-batch mean inspection confidence) that flags a
  change when two sub-windows differ beyond a Hoeffding bound.
* **MMD** (Gretton et al.; "Failing Loudly", Rabanser 2019) — a kernel
  two-sample test between two embedding cohorts, which permutes single images.

Permuting single images is right only when the images are exchangeable, as the demo's
independent draws are. The OBT's campaigns are windows of whole coils, each coil with its
own mixture of defects: on such windows a test that permutes images alarmed on every window
of ``steeldefect_monitoring/PROTOCOL_MONITORING.md``'s D3 runs. The platform's drift check
(``jobs.job_drift_monitor``, ``steeldefect_monitoring/databricks/01_drift_check.py``)
therefore runs ``steeldefect_monitoring.drift.DriftMonitor``, which permutes whole coils.
Nothing turns an alarm into a retraining trigger.

Pure numpy; no Spark import.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# ADWIN (compact, exact-enough implementation for a scalar score stream)
# ---------------------------------------------------------------------------

@dataclass
class ADWINState:
    """Adaptive windowing change detector over a scalar stream.

    Not a full bucket-exponential ADWIN; a clear O(n) window-split detector
    sufficient for monitoring a per-batch confidence stream.  ``delta`` is the
    confidence parameter (smaller → fewer false alarms).
    """

    delta: float = 0.002
    window: List[float] = field(default_factory=list)
    drift_detected: bool = False
    last_change_index: int = -1
    _t: int = 0

    def update(self, value: float) -> bool:
        """Add a value; return True if a change point is detected this step."""
        self.window.append(float(value))
        self._t += 1
        self.drift_detected = False
        n = len(self.window)
        if n < 8:
            return False
        arr = np.asarray(self.window, dtype=float)
        # try every split; flag if the sub-window means differ beyond the bound
        for cut in range(2, n - 1):
            w0, w1 = arr[:cut], arr[cut:]
            n0, n1 = len(w0), len(w1)
            m = 1.0 / (1.0 / n0 + 1.0 / n1)
            var = float(arr.var()) + 1e-12
            eps = math.sqrt(2.0 / m * var * math.log(2.0 / self.delta))
            if abs(w0.mean() - w1.mean()) > eps:
                self.drift_detected = True
                self.last_change_index = self._t
                # drop the stale prefix (adaptive shrink)
                self.window = arr[cut:].tolist()
                return True
        return False


def adwin_monitor(stream_of_scores, delta: float = 0.002) -> ADWINState:
    """Run ADWIN over an iterable of scalar scores; return the final state."""
    state = ADWINState(delta=delta)
    for v in stream_of_scores:
        state.update(v)
    return state


# ---------------------------------------------------------------------------
# MMD (quadratic-time MMD^2: unbiased U-statistic diagonal terms + V-statistic
# cross term, RBF kernel) for embedding cohorts. Validity of the reported
# p-value comes from the permutation test, not from the estimator's bias.
# ---------------------------------------------------------------------------

def _rbf_gamma(x: np.ndarray, y: np.ndarray) -> float:
    """Median-heuristic bandwidth for the RBF kernel."""
    z = np.vstack([x, y])
    n = min(len(z), 512)
    idx = np.linspace(0, len(z) - 1, n).astype(int)
    zz = z[idx]
    d2 = np.sum((zz[:, None, :] - zz[None, :, :]) ** 2, axis=-1)
    med = np.median(d2[d2 > 0]) if np.any(d2 > 0) else 1.0
    return 1.0 / (med + 1e-12)


def mmd_drift(ref: np.ndarray, cur: np.ndarray,
              n_permutations: int = 200, random_state: int = 42
              ) -> Tuple[float, float]:
    """Kernel MMD² statistic + permutation p-value between two embedding sets.

    Returns ``(mmd2, p_value)``. The permutations move single images: the p-value is valid
    only if the rows of the two sets are exchangeable (independent draws, as in the demo).
    For windows of coils, use ``steeldefect_monitoring.drift.DriftMonitor`` (the platform's
    drift check does).
    """
    ref = np.asarray(ref, dtype=float)
    cur = np.asarray(cur, dtype=float)
    gamma = _rbf_gamma(ref, cur)

    def _k(a, b):
        d2 = np.sum(a * a, 1)[:, None] + np.sum(b * b, 1)[None, :] - 2 * a @ b.T
        return np.exp(-gamma * np.maximum(d2, 0.0))

    def _mmd2(a, b):
        m, n = len(a), len(b)
        kaa = (_k(a, a).sum() - m) / (m * (m - 1) + 1e-12)
        kbb = (_k(b, b).sum() - n) / (n * (n - 1) + 1e-12)
        kab = _k(a, b).mean()
        return kaa + kbb - 2 * kab

    obs = _mmd2(ref, cur)
    rng = np.random.default_rng(random_state)
    pooled = np.vstack([ref, cur])
    m = len(ref)
    count = 0
    for _ in range(n_permutations):
        rng.shuffle(pooled)
        if _mmd2(pooled[:m], pooled[m:]) >= obs:
            count += 1
    p = (count + 1) / (n_permutations + 1)
    return float(obs), float(p)
