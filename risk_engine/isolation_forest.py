"""Stage 3 — Isolation Forest Anomaly Overlay for BACADAS risk pipeline.

Implements Section IV-D of the BACADAS IEEE paper:
  Eq. 5 — Normalized Isolation Forest anomaly score r_anom

Trains an Isolation Forest on 5 continuous behavioral features
and normalizes the raw scores to [0, 1] where higher = more anomalous.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


# Section IV-D — Isolation Forest parameters from the paper
N_ESTIMATORS = 200   # T = 200 trees
CONTAMINATION = 0.10  # γ = 0.10

# Section IV-D — The five continuous features used for training
IF_FEATURES = [
    "modification_count",  # M
    "access_count",        # A
    "failed_logins",       # F
    "session_duration",    # D_s
    "geo_anomaly",         # G
]

# Small epsilon to prevent division by zero — Eq. 5
EPSILON = 1e-10


def train_isolation_forest(
    df: pd.DataFrame,
    random_state: int = 42,
) -> IsolationForest:
    """Train an Isolation Forest model on 5 continuous features.

    Section IV-D: "Train on 5 continuous features: {M, A, F, D_s, G}"
    with T=200 trees and γ=0.10 contamination.

    Args:
        df:           DataFrame containing the IF_FEATURES columns.
        random_state: Random seed for reproducibility. Default 42.

    Returns:
        Fitted IsolationForest model.
    """
    X = df[IF_FEATURES].values

    model = IsolationForest(
        n_estimators=N_ESTIMATORS,
        contamination=CONTAMINATION,
        random_state=random_state,
    )
    model.fit(X)
    return model


def compute_anomaly_score(
    df: pd.DataFrame,
    model: IsolationForest,
) -> pd.Series:
    """Compute normalized Isolation Forest anomaly score for all users.

    Implements Eq. 5, Section IV-D:
        r_anom = (-s_IF - min(-s_IF)) / (max(-s_IF) - min(-s_IF) + ε)

    where s_IF is the raw score_samples() output from sklearn (lower = more
    anomalous). Negating and normalizing maps to [0, 1] where higher = more
    anomalous.

    Args:
        df:    DataFrame containing the IF_FEATURES columns.
        model: Pre-trained IsolationForest from train_isolation_forest().

    Returns:
        Series of normalized anomaly scores r_anom ∈ [0, 1].
    """
    X = df[IF_FEATURES].values

    # Raw IF score — sklearn convention: lower = more anomalous
    s_if = model.score_samples(X)

    # Eq. 5 — negate so higher = more anomalous, then min-max normalize
    neg_s = -s_if
    r_anom = (neg_s - neg_s.min()) / (neg_s.max() - neg_s.min() + EPSILON)

    return pd.Series(r_anom, index=df.index, name="r_anom")
