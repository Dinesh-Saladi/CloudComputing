"""Tier Classification for BACADAS adaptive scheduler.

Implements Section V-B of the BACADAS IEEE paper:
  Eq. 9 — Risk tier assignment based on dynamic thresholds
  Table II — Tier intervals (LOW=1440 min, MEDIUM=360 min, HIGH=30 min)
"""

from __future__ import annotations

from typing import Dict


# Table II — Audit intervals per tier (in minutes) — Section V-B
TIER_INTERVALS: Dict[str, int] = {
    "LOW": 1440,    # 24 hours — monthly-scale monitoring
    "MEDIUM": 360,  # 6 hours — weekly-scale monitoring
    "HIGH": 30,     # 30 minutes — real-time monitoring
}


def classify_tier(composite_score: float, theta_L: float, theta_H: float) -> str:
    """Classify a user into a risk tier based on dynamic thresholds.

    Implements Eq. 9, Section V-B:
        if R < θ_L:     tier = LOW    → audit every 1440 min
        elif R < θ_H:   tier = MEDIUM → audit every 360 min
        else:            tier = HIGH   → audit every 30 min

    Args:
        composite_score: The composite risk score R(u,t) ∈ [0, 1].
        theta_L:         Dynamic low threshold from Eq. 7.
        theta_H:         Dynamic high threshold from Eq. 8.

    Returns:
        Risk tier string: 'LOW', 'MEDIUM', or 'HIGH'.
    """
    # Eq. 9 — tier assignment
    if composite_score < theta_L:
        return "LOW"
    elif composite_score < theta_H:
        return "MEDIUM"
    else:
        return "HIGH"


def get_interval(tier: str) -> int:
    """Return the audit interval in minutes for a given tier.

    Table II, Section V-B.

    Args:
        tier: 'LOW', 'MEDIUM', or 'HIGH'.

    Returns:
        Audit interval in minutes.
    """
    return TIER_INTERVALS.get(tier, 360)
