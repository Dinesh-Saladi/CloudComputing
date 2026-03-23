"""Stage 2 — Weighted Linear Scoring for BACADAS risk pipeline.

Implements Section IV-C of the BACADAS IEEE paper:
  Eq. 4 — Weighted linear risk score r_lin

Combines normalized base features with interaction bonus terms
(φ_auth, φ_sm, φ_vel from Stage 1) into a single linear risk score.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# Eq. 4 — Base feature weights (sum to 1.0) — Section IV-C
# Order: modification, access, failed_logins, unusual_access, sensitivity, recency, role
W_BASE = np.array([0.22, 0.13, 0.20, 0.15, 0.15, 0.10, 0.05])

# Eq. 4 — Interaction bonus coefficients — Section IV-C
DELTA_AUTH = 0.08
DELTA_SM = 0.06
DELTA_VEL = 0.04


def compute_linear_score(df: pd.DataFrame) -> pd.Series:
    """Compute the weighted linear risk score for all users.

    Implements Eq. 4, Section IV-C:
        r_lin = w1*mod_hat + w2*acc_hat + w3*fail_hat + w4*unusual
              + w5*sens_hat + w6*recency_hat + w7*role_hat
              + δ_auth * φ_auth + δ_sm * φ_sm + δ_vel * φ_vel

    All weights from the paper:
        w = [0.22, 0.13, 0.20, 0.15, 0.15, 0.10, 0.05]
        δ_auth = 0.08, δ_sm = 0.06, δ_vel = 0.04

    Result is clamped to [0, 1].

    Args:
        df: DataFrame with columns produced by Stage 1 feature engineering:
            mod_hat, acc_hat, fail_hat, unusual_access, sens_hat,
            recency_hat, role_hat, phi_auth, phi_sm, phi_vel.

    Returns:
        Series of linear risk scores r_lin ∈ [0, 1].
    """
    # Eq. 4 — base weighted sum
    base_features = df[
        ["mod_hat", "acc_hat", "fail_hat", "unusual_access", "sens_hat", "recency_hat", "role_hat"]
    ].values  # shape (N, 7)

    r_base = base_features @ W_BASE  # (N,)

    # Eq. 4 — interaction bonus terms
    r_interaction = (
        DELTA_AUTH * df["phi_auth"].values
        + DELTA_SM * df["phi_sm"].values
        + DELTA_VEL * df["phi_vel"].values
    )

    # Eq. 4 — combined and clamped
    r_lin = np.clip(r_base + r_interaction, 0.0, 1.0)

    return pd.Series(r_lin, index=df.index, name="r_lin")
