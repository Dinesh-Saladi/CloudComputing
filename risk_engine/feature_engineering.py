"""Stage 1 — Feature Engineering for BACADAS risk pipeline.

Implements Section IV-B of the BACADAS IEEE paper:
  Eq. 1 — Sensitivity-Modification Interaction (φ_sm)
  Eq. 2 — Modification-Access Velocity Ratio (φ_vel)
  Eq. 3 — Authentication Risk Score (φ_auth)

Takes raw user feature vectors and produces engineered interaction
features that capture cross-signal dependencies.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Dict


# Sensitivity normalization mapping — Section IV-B (below Eq. 1)
SENSITIVITY_MAP: Dict[str, float] = {
    "Low": 0.2,
    "Medium": 0.5,
    "High": 1.0,
}


def min_max_normalize(series: pd.Series) -> pd.Series:
    """Min-max normalize a pandas Series to [0, 1].

    Used for normalizing raw feature values before interaction computation.
    Section IV-B — normalization step referenced in Eq. 1 and Eq. 3.

    Args:
        series: Raw numeric values.

    Returns:
        Normalized values in [0, 1].
    """
    smin = series.min()
    smax = series.max()
    if smax - smin < 1e-12:
        return pd.Series(np.zeros(len(series)), index=series.index)
    return (series - smin) / (smax - smin)


def compute_phi_sm(sensitivity: pd.Series, modification_count: pd.Series) -> pd.Series:
    """Compute Sensitivity-Modification Interaction feature.

    Implements Eq. 1, Section IV-B:
        φ_sm = S_norm * M_hat

    where S_norm maps categorical sensitivity to {0.2, 0.5, 1.0}
    and M_hat is the min-max normalized modification count.

    Args:
        sensitivity:        Categorical series — 'Low', 'Medium', 'High'.
        modification_count: Raw integer modification counts.

    Returns:
        Interaction feature φ_sm ∈ [0, 1].
    """
    # Eq. 1 — S_norm from sensitivity label
    s_norm = sensitivity.map(SENSITIVITY_MAP).fillna(0.2)

    # Eq. 1 — M_hat = min-max normalized modification count
    m_hat = min_max_normalize(modification_count)

    # Eq. 1 — φ_sm = S_norm * M_hat
    phi_sm = s_norm * m_hat
    return phi_sm


def compute_phi_vel(modification_count: pd.Series, access_count: pd.Series) -> pd.Series:
    """Compute Modification-Access Velocity Ratio feature.

    Implements Eq. 2, Section IV-B:
        φ_vel = M / max(A, 1)

    High values indicate a disproportionate number of modifications
    relative to access events — a potential exfiltration signal.

    Args:
        modification_count: Raw modification counts (M).
        access_count:       Raw access counts (A).

    Returns:
        Velocity ratio φ_vel (unbounded above, typically 0-1).
    """
    # Eq. 2 — φ_vel = M / max(A, 1)
    phi_vel = modification_count / np.maximum(access_count, 1)
    return phi_vel


def compute_phi_auth(
    failed_logins: pd.Series,
    unusual_access: pd.Series,
    geo_anomaly: pd.Series,
) -> pd.Series:
    """Compute Authentication Risk Score feature.

    Implements Eq. 3, Section IV-B:
        φ_auth = min(F_hat + 0.5 * U + G, 1.0)

    where F_hat = normalized failed logins, U = unusual access flag,
    G = geo-anomaly score.

    Args:
        failed_logins:  Raw failed login counts.
        unusual_access: Binary flag (0 or 1).
        geo_anomaly:    Continuous score in [0, 1].

    Returns:
        Authentication risk score φ_auth ∈ [0, 1].
    """
    # Eq. 3 — F_hat = min-max normalized failed logins
    f_hat = min_max_normalize(failed_logins)

    # Eq. 3 — φ_auth = min(F_hat + 0.5 * U + G, 1.0)
    phi_auth = np.minimum(f_hat + 0.5 * unusual_access + geo_anomaly, 1.0)
    return phi_auth


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Run the full Stage 1 feature engineering pipeline.

    Applies Eq. 1-3 from Section IV-B to produce three interaction features
    and all normalized base features needed for Stage 2.

    Args:
        df: DataFrame with columns matching the user feature vector
            (Section IV-A, Table I): 'data_sensitivity', 'modification_count',
            'access_count', 'failed_logins', 'unusual_access', 'geo_anomaly',
            'last_modified_days', 'session_duration', 'role'.

    Returns:
        DataFrame with added columns:
          - phi_sm, phi_vel, phi_auth   (Eq. 1-3 interaction features)
          - mod_hat, acc_hat, fail_hat, sens_hat, recency_hat, role_hat
            (normalized base features for Eq. 4)
    """
    result = df.copy()

    # Eq. 1 — Sensitivity-Modification Interaction
    result["phi_sm"] = compute_phi_sm(
        result["data_sensitivity"], result["modification_count"]
    )

    # Eq. 2 — Modification-Access Velocity Ratio
    result["phi_vel"] = compute_phi_vel(
        result["modification_count"], result["access_count"]
    )

    # Eq. 3 — Authentication Risk Score
    result["phi_auth"] = compute_phi_auth(
        result["failed_logins"], result["unusual_access"], result["geo_anomaly"]
    )

    # Normalize base features for Stage 2 (Eq. 4)
    result["mod_hat"] = min_max_normalize(result["modification_count"])
    result["acc_hat"] = min_max_normalize(result["access_count"])
    result["fail_hat"] = min_max_normalize(result["failed_logins"])
    result["sens_hat"] = result["data_sensitivity"].map(SENSITIVITY_MAP).fillna(0.2)

    # Recency: higher = modified more recently = more risk
    # last_modified_days: lower days = more recent, so invert
    result["recency_hat"] = 1.0 - min_max_normalize(result["last_modified_days"])

    # Role encoding: Admin=1.0, Employee=0.5, Guest=0.2
    role_map = {"Admin": 1.0, "Employee": 0.5, "Guest": 0.2}
    result["role_hat"] = result["role"].map(role_map).fillna(0.5)

    return result
