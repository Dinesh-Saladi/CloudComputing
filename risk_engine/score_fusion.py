"""Stage 4 — Composite Score Fusion for BACADAS risk pipeline.

Implements Section IV-E of the BACADAS IEEE paper:
  Eq. 6 — Composite risk score R(u,t)

Fuses the linear risk score r_lin (Stage 2) with the Isolation Forest
anomaly score r_anom (Stage 3) via weighted combination.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# Eq. 6 — Fusion parameters from Section IV-E
ALPHA = 0.70  # weight for linear risk score
BETA = 0.30   # weight for anomaly score


def compute_composite_score(r_lin: pd.Series, r_anom: pd.Series) -> pd.Series:
    """Compute the composite risk score via weighted fusion.

    Implements Eq. 6, Section IV-E:
        R = clip(α * r_lin + β * r_anom, 0, 1)

    where α = 0.70 and β = 0.30.

    Args:
        r_lin:  Series of linear risk scores from Stage 2 (Eq. 4).
        r_anom: Series of IF anomaly scores from Stage 3 (Eq. 5).

    Returns:
        Series of composite risk scores R(u,t) ∈ [0, 1].
    """
    # Eq. 6 — weighted fusion with clamping
    R = np.clip(ALPHA * r_lin.values + BETA * r_anom.values, 0.0, 1.0)

    return pd.Series(R, index=r_lin.index, name="composite_score")


def run_full_pipeline(df: pd.DataFrame, if_model=None, random_state: int = 42) -> pd.DataFrame:
    """Run the complete 4-stage risk pipeline on a user DataFrame.

    Orchestrates Stages 1-4 (Section IV-B through IV-E):
      Stage 1: Feature engineering (Eq. 1-3)
      Stage 2: Weighted linear scoring (Eq. 4)
      Stage 3: Isolation Forest anomaly overlay (Eq. 5)
      Stage 4: Composite score fusion (Eq. 6)

    Args:
        df:           Raw user DataFrame with feature columns.
        if_model:     Pre-trained IsolationForest. If None, trains a new one.
        random_state: Random seed. Default 42.

    Returns:
        DataFrame with added columns: phi_sm, phi_vel, phi_auth, mod_hat,
        acc_hat, fail_hat, sens_hat, recency_hat, role_hat, r_lin, r_anom,
        composite_score.
    """
    from risk_engine.feature_engineering import engineer_features
    from risk_engine.linear_scorer import compute_linear_score
    from risk_engine.isolation_forest import train_isolation_forest, compute_anomaly_score

    # Stage 1 — Feature engineering (Eq. 1-3, Section IV-B)
    result = engineer_features(df)

    # Stage 2 — Weighted linear scoring (Eq. 4, Section IV-C)
    result["r_lin"] = compute_linear_score(result)

    # Stage 3 — Isolation Forest anomaly overlay (Eq. 5, Section IV-D)
    if if_model is None:
        if_model = train_isolation_forest(result, random_state=random_state)
    result["r_anom"] = compute_anomaly_score(result, if_model)

    # Stage 4 — Composite score fusion (Eq. 6, Section IV-E)
    result["composite_score"] = compute_composite_score(result["r_lin"], result["r_anom"])

    return result, if_model
