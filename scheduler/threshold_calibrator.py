"""Dynamic Threshold Calibration for BACADAS adaptive scheduler.

Implements Section V-A of the BACADAS IEEE paper:
  Eq. 7 — θ_L = clip(percentile_50(all R scores), 0.15, 0.45)
  Eq. 8 — θ_H = clip(percentile_80(all R scores), 0.50, 0.85)

Thresholds are recalibrated every 15-minute tick to adapt to
the evolving risk distribution of the user population.
"""

from __future__ import annotations

import numpy as np
from typing import Tuple


# Eq. 7 — θ_L clamp bounds — Section V-A
THETA_L_MIN = 0.15
THETA_L_MAX = 0.45

# Eq. 8 — θ_H clamp bounds — Section V-A  
THETA_H_MIN = 0.50
THETA_H_MAX = 0.85


def calibrate_thresholds(composite_scores: np.ndarray) -> Tuple[float, float]:
    """Compute dynamic risk tier thresholds from current score distribution.

    Implements Eq. 7-8, Section V-A:
        θ_L = clip(percentile_50(R), 0.15, 0.45)
        θ_H = clip(percentile_80(R), 0.50, 0.85)

    This is the KEY innovation over hard-coded thresholds — thresholds
    adapt to the actual risk distribution each tick.

    Args:
        composite_scores: Array of composite risk scores R(u,t) for all users.

    Returns:
        (theta_L, theta_H) — calibrated LOW/HIGH tier boundaries.
    """
    if len(composite_scores) == 0:
        return THETA_L_MIN, THETA_H_MIN

    # Eq. 7 — θ_L from 50th percentile (median)
    p50 = float(np.percentile(composite_scores, 50))
    theta_L = float(np.clip(p50, THETA_L_MIN, THETA_L_MAX))

    # Eq. 8 — θ_H from 80th percentile
    p80 = float(np.percentile(composite_scores, 80))
    theta_H = float(np.clip(p80, THETA_H_MIN, THETA_H_MAX))

    return theta_L, theta_H
