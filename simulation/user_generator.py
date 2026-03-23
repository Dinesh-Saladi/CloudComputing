"""User Generator — Role-conditioned Gaussian user population.

Implements Section IV-A, Table I of the BACADAS IEEE paper.
Generates simulated cloud users with 12-dimensional feature vectors
drawn from role-conditioned distributions.

Each user has:
  - User ID, User Role (Admin / Employee / Guest)
  - File ID, Data Sensitivity (Low / Medium / High)
  - File Size (MB) from Exp(40)
  - Modification Count: role-conditioned Gaussian
  - Access Count: role-conditioned Gaussian
  - Failed Logins: role-conditioned Gaussian
  - Unusual Access Flag: binary with P(1) depending on threat status
  - Last Modified (days): Uniform [1, 365]
  - Session Duration (min): N(30, 15), clipped at 1
  - Geo-Anomaly Score: [0, 1], elevated for insider threats
  - Insider threat flag: exactly 8% of users
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import List, Tuple


# Role distribution — Section IV-A
ROLE_DISTRIBUTION = {
    "Admin": 0.15,
    "Employee": 0.55,
    "Guest": 0.30,
}

# Role-conditioned Gaussian parameters — Section IV-A, Table I
# Modification Count
MOD_PARAMS = {
    "Admin": (14, 6),
    "Employee": (7, 3),
    "Guest": (2, 1),
}

# Access Count
ACC_PARAMS = {
    "Admin": (50, 20),
    "Employee": (25, 10),
    "Guest": (8, 4),
}

# Failed Logins
FAIL_PARAMS = {
    "Admin": (0.5, 0.5),
    "Employee": (0.5, 0.5),
    "Guest": (2.5, 1.8),  # Elevated for guests
}

# Sensitivity levels
SENSITIVITY_LEVELS = ["Low", "Medium", "High"]
SENSITIVITY_PROBS = [0.5, 0.35, 0.15]

# Insider threat proportion
INSIDER_THREAT_RATIO = 0.08


def generate_users(
    num_users: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a population of simulated cloud users.

    Implements Section IV-A, Table I of the BACADAS paper.
    Produces 12-dimensional feature vectors per user with
    role-conditioned Gaussian distributions.

    Exactly 8% of users are marked as insider threats with
    amplified anomaly signals across all features.

    Args:
        num_users: Number of users to generate (default 1000).
        seed:      Random seed for reproducibility (default 42).

    Returns:
        DataFrame with columns: user_id, role, file_id, data_sensitivity,
        file_size_mb, modification_count, access_count, failed_logins,
        unusual_access, last_modified_days, session_duration, geo_anomaly,
        is_insider_threat.
    """
    rng = np.random.default_rng(seed)

    # Assign roles according to distribution — Section IV-A
    roles_list = list(ROLE_DISTRIBUTION.keys())
    role_probs = list(ROLE_DISTRIBUTION.values())
    roles = rng.choice(roles_list, size=num_users, p=role_probs)

    # Mark exactly 8% as insider threats — Section IV-A
    num_threats = int(round(num_users * INSIDER_THREAT_RATIO))
    threat_indices = rng.choice(num_users, size=num_threats, replace=False)
    is_insider = np.zeros(num_users, dtype=bool)
    is_insider[threat_indices] = True

    # Generate features per user
    user_ids = [f"user_{i:04d}" for i in range(num_users)]
    file_ids = [f"file_{i:04d}" for i in range(num_users)]

    # Data Sensitivity — Section IV-A
    sensitivities = rng.choice(SENSITIVITY_LEVELS, size=num_users, p=SENSITIVITY_PROBS)

    # File Size (MB) — Exp(40) — Section IV-A
    file_sizes = rng.exponential(scale=40, size=num_users)
    file_sizes = np.maximum(file_sizes, 0.1)  # minimum 0.1 MB

    # Role-conditioned features
    modification_counts = np.zeros(num_users)
    access_counts = np.zeros(num_users)
    failed_logins = np.zeros(num_users)

    for role in roles_list:
        mask = roles == role

        # Modification Count — role-conditioned Gaussian
        mean_m, std_m = MOD_PARAMS[role]
        modification_counts[mask] = rng.normal(mean_m, std_m, size=mask.sum())

        # Access Count — role-conditioned Gaussian
        mean_a, std_a = ACC_PARAMS[role]
        access_counts[mask] = rng.normal(mean_a, std_a, size=mask.sum())

        # Failed Logins — role-conditioned Gaussian
        mean_f, std_f = FAIL_PARAMS[role]
        failed_logins[mask] = rng.normal(mean_f, std_f, size=mask.sum())

    # Clip to non-negative integers
    modification_counts = np.maximum(np.round(modification_counts), 0).astype(int)
    access_counts = np.maximum(np.round(access_counts), 1).astype(int)
    failed_logins = np.maximum(np.round(failed_logins), 0).astype(int)

    # Unusual Access Flag — binary — Section IV-A
    # P(1) = 0.05 for normal, P(1) = 0.60 for insider threats
    unusual_access = np.zeros(num_users, dtype=int)
    normal_mask = ~is_insider
    unusual_access[normal_mask] = rng.binomial(1, 0.05, size=normal_mask.sum())
    unusual_access[is_insider] = rng.binomial(1, 0.60, size=is_insider.sum())

    # Last Modified (days) — Uniform [1, 365] — Section IV-A
    last_modified = rng.uniform(1, 365, size=num_users)

    # Session Duration (min) — N(30, 15), clipped at 1 — Section IV-A
    session_duration = rng.normal(30, 15, size=num_users)
    session_duration = np.maximum(session_duration, 1.0)

    # Geo-Anomaly Score — [0, 1] — Section IV-A
    # Normal: low scores (Beta distribution skewed low)
    # Insider threats: elevated scores
    geo_anomaly = np.zeros(num_users)
    geo_anomaly[normal_mask] = rng.beta(2, 8, size=normal_mask.sum())  # mean ~0.2
    geo_anomaly[is_insider] = rng.beta(6, 3, size=is_insider.sum())    # mean ~0.67

    # Amplify anomaly signals for insider threats — Section IV-A
    # Increase modification count, access count, failed logins
    insider_mask = is_insider
    modification_counts[insider_mask] = np.maximum(
        modification_counts[insider_mask],
        rng.normal(25, 8, size=insider_mask.sum()).astype(int)
    )
    access_counts[insider_mask] = np.maximum(
        access_counts[insider_mask],
        rng.normal(60, 15, size=insider_mask.sum()).astype(int)
    )
    failed_logins[insider_mask] = np.maximum(
        failed_logins[insider_mask],
        rng.normal(5, 2, size=insider_mask.sum()).astype(int)
    )
    # Insider threats get shorter last_modified (more recent activity)
    last_modified[insider_mask] = rng.uniform(1, 30, size=insider_mask.sum())
    # Longer sessions for insiders
    session_duration[insider_mask] = np.maximum(
        session_duration[insider_mask],
        rng.normal(60, 20, size=insider_mask.sum())
    )

    # Assign higher sensitivity to insider threats more often
    for i in np.where(insider_mask)[0]:
        if rng.random() < 0.6:
            sensitivities[i] = "High"

    df = pd.DataFrame({
        "user_id": user_ids,
        "role": roles,
        "file_id": file_ids,
        "data_sensitivity": sensitivities,
        "file_size_mb": np.round(file_sizes, 2),
        "modification_count": modification_counts.astype(int),
        "access_count": access_counts.astype(int),
        "failed_logins": failed_logins.astype(int),
        "unusual_access": unusual_access.astype(int),
        "last_modified_days": np.round(last_modified, 1),
        "session_duration": np.round(session_duration, 1),
        "geo_anomaly": np.round(geo_anomaly, 4),
        "is_insider_threat": is_insider,
    })

    return df
