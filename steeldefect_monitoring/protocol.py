"""The constants of ``steeldefect_monitoring/PROTOCOL_MONITORING.md``: the drift streams, the
corruptions and their amplitudes, the novelty folds, the seeds. The protocol's text gives the
reasons; this module is what the runner and the analysis read."""
from __future__ import annotations

import math
from typing import Dict, Tuple

from steeldefect_monitoring.drift import BANDWIDTHS

ALPHA = 0.05
PERMUTATIONS = 500
MONITOR_BANDWIDTHS: Tuple[float, ...] = BANDWIDTHS

# D1 and D2: exchangeable cohorts, one image per near-duplicate unit, units drawn at random.
REFERENCE_UNITS, CURRENT_UNITS = 200, 100
NULL_STREAMS = 1000
STREAMS_PER_CELL = 200
#: D1's band: the false-alarm rate of an exact test at ALPHA lies in it with probability about
#: 99% (normal approximation of the binomial): an implementation that alarms too often, or too
#: seldom (a test that never alarms), fails.
D1_Z = 2.5758293035489004
D1_BAND = (ALPHA - D1_Z * math.sqrt(ALPHA * (1 - ALPHA) / NULL_STREAMS),
           ALPHA + D1_Z * math.sqrt(ALPHA * (1 - ALPHA) / NULL_STREAMS))
CORRUPTIONS: Dict[str, Tuple[float, ...]] = {
    "contrast": (0.9, 0.8, 0.7, 0.6, 0.5),
    "blur": (0.5, 1.0, 1.5, 2.0, 3.0),
    "noise": (1.0, 2.0, 3.0, 4.0, 6.0),
}
PRIOR_CLASSES = ("patches", "crazing", "rolled-in_scale", "inclusion")
PRIOR_LAMBDAS = (0.1, 0.2, 0.3, 0.4, 0.5)
#: Exploratory: this share of the current cohort corrupted, at each kind's largest amplitude.
PARTIAL_SHARE = 0.25

# D3 and D4: windows of whole coils from the simulator's layouts.
LAYOUTS = (0.1, 1.0, 10.0)
POWER_LAYOUT = 1.0
REFERENCE_COILS, CURRENT_COILS = 20, 10
COIL_NULL_STREAMS = 500
COIL_STREAMS_PER_CELL = 200


def band(streams: int, z: float = D1_Z, alpha: float = ALPHA) -> Tuple[float, float]:
    """The rate band of an exact test over ``streams`` streams: alpha +/- z binomial SE."""
    half = z * math.sqrt(alpha * (1 - alpha) / streams)
    return alpha - half, alpha + half


#: D3's band per layout (500 streams): an exact monitor misses it with probability about 1%.
D3_BAND = band(COIL_NULL_STREAMS)
#: D1's second part: the coil-permuted monitor's alarms pooled over D3's three layouts.
D1_COIL_BAND = band(COIL_NULL_STREAMS * len(LAYOUTS))

# H7: novelty per held-out class.
K_GRID = (1, 2, 5, 10, 20, 50)
PILOT_SPLITS = 10
PILOT_TRAIN_SHARE = 0.8
BOOTSTRAP_B = 2000
EXPLORATORY_BUDGETS = (17, 50)
EXPLORATORY_DRAWS = 10
H7_ALPHA = 0.05                  # two-sided 95% interval: its lower bound

# Seeds.
STREAM_SEED = 2701
NOISE_SEED = 2702
PILOT_SEED = 2703
BOOTSTRAP_SEED = 2704
BUDGET_SEED = 2705
