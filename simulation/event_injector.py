"""Event Injector — Anomaly injection for insider threat users.

Simulates dynamic anomalous events during the 72-hour simulation.
For each HIGH-risk insider threat user, injects a random anomalous
event at a random tick between tick 20 and tick 200, amplifying their
behavioral signals to simulate active data exfiltration or tampering.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Dict, List, Set, Tuple


class EventInjector:
    """Manages anomaly injection events during simulation.

    For each insider threat user, schedules a random anomaly event
    at a tick between 20 and 200. When the event fires, the user's
    behavioral signals are amplified to simulate active attack behavior.

    Attributes:
        injection_schedule: Dict mapping tick → list of user_ids to inject.
        injected_users:     Set of user_ids that have already been injected.
        injection_details:  Dict mapping user_id → (tick, sim_time) of injection.
    """

    def __init__(
        self,
        insider_user_ids: List[str],
        min_tick: int = 20,
        max_tick: int = 200,
        seed: int = 42,
    ) -> None:
        """Schedule anomaly injection events for all insider threat users.

        Args:
            insider_user_ids: List of user IDs flagged as insider threats.
            min_tick:         Earliest tick for injection (default 20).
            max_tick:         Latest tick for injection (default 200).
            seed:             Random seed for reproducibility.
        """
        rng = np.random.default_rng(seed + 500)
        self.injection_schedule: Dict[int, List[str]] = {}
        self.injected_users: Set[str] = set()
        self.injection_details: Dict[str, Tuple[int, float]] = {}

        for uid in insider_user_ids:
            tick = int(rng.integers(min_tick, min(max_tick + 1, max_tick + 1)))
            sim_time = tick * 15.0  # 15 min per tick
            self.injection_details[uid] = (tick, sim_time)
            if tick not in self.injection_schedule:
                self.injection_schedule[tick] = []
            self.injection_schedule[tick].append(uid)

    def inject_at_tick(
        self,
        tick: int,
        df: pd.DataFrame,
        rng: np.random.Generator,
    ) -> List[str]:
        """Apply anomaly amplification for any insider threats scheduled at this tick.

        Amplifies behavioral signals for scheduled users:
          - Increase modification count and access count
          - Increase failed logins
          - Set unusual access flag
          - Boost geo-anomaly score
          - Reduce last_modified_days (very recent activity)

        Args:
            tick: Current simulation tick.
            df:   User DataFrame (modified in-place).
            rng:  Random generator.

        Returns:
            List of user_ids that were injected at this tick.
        """
        if tick not in self.injection_schedule:
            return []

        injected: List[str] = []
        for uid in self.injection_schedule[tick]:
            if uid in self.injected_users:
                continue

            idx = df.index[df["user_id"] == uid]
            if len(idx) == 0:
                continue
            idx = idx[0]

            # Amplify anomaly signals to simulate active attack
            df.at[idx, "modification_count"] = max(
                int(df.at[idx, "modification_count"]),
                int(rng.normal(35, 10))
            )
            df.at[idx, "access_count"] = max(
                int(df.at[idx, "access_count"]),
                int(rng.normal(80, 20))
            )
            df.at[idx, "failed_logins"] = max(
                int(df.at[idx, "failed_logins"]),
                int(rng.normal(8, 3))
            )
            df.at[idx, "unusual_access"] = 1
            df.at[idx, "geo_anomaly"] = min(
                float(rng.beta(8, 2)), 1.0
            )
            df.at[idx, "last_modified_days"] = float(rng.uniform(1, 5))
            df.at[idx, "session_duration"] = max(
                float(df.at[idx, "session_duration"]),
                float(rng.normal(90, 25))
            )

            self.injected_users.add(uid)
            injected.append(uid)

        return injected

    def get_injection_tick(self, user_id: str) -> int:
        """Return the tick at which a user's anomaly was injected.

        Returns -1 if user has no scheduled injection.
        """
        if user_id in self.injection_details:
            return self.injection_details[user_id][0]
        return -1
