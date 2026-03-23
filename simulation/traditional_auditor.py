"""Traditional Uniform Auditor — Baseline comparison system.

Implements the uniform 6-hour auditing strategy used as baseline
for comparison against BACADAS adaptive auditing.

  - Audits ALL users every 360 minutes (6 hours), no exceptions
  - No risk scoring or tier differentiation
  - Uses the same PDP protocol for verification  
  - Logs results to a plain Python list (simulating central TPA)
  - Tracks: total audits, detection timestamps, tamper events caught
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from pdp.setup import UserFileData
from pdp.verifier import audit_user


# Traditional audit interval — 360 minutes (6 hours)
TRADITIONAL_INTERVAL = 360  # minutes


@dataclass
class TraditionalAuditRecord:
    """A single audit record from the traditional TPA-based system.

    Stored in a plain Python list — centralized, tamper-vulnerable.

    Attributes:
        user_id:      Audited user.
        timestamp:    Simulated time in minutes.
        audit_result: PASS or FAIL.
        data_hash:    SHA-256 of audited data blocks.
    """
    user_id: str
    timestamp: float
    audit_result: str
    data_hash: str


class TraditionalAuditor:
    """Uniform 6-hour auditing baseline for all users.

    Audits every user on a fixed 360-minute interval regardless of
    risk profile. Uses the same PDP protocol as BACADAS for fair
    comparison. Results stored in a centralized list (TPA simulation).

    Attributes:
        interval:          Fixed audit interval (360 min).
        records:           Centralized audit log (plain list).
        next_audit_time:   Next global audit timestamp.
        total_audits:      Counter of total audits performed.
        audits_per_user:   Dict tracking per-user audit count.
        fail_events:       List of (user_id, timestamp) for FAIL results.
        detection_times:   Dict mapping user_id → first FAIL detection time.
    """

    def __init__(self, interval: int = TRADITIONAL_INTERVAL) -> None:
        """Initialize the traditional auditor.

        Args:
            interval: Audit interval in minutes (default 360).
        """
        self.interval = interval
        self.records: List[TraditionalAuditRecord] = []
        self.next_audit_time: float = float(interval)
        self.total_audits: int = 0
        self.audits_per_user: Dict[str, int] = {}
        self.fail_events: List[Tuple[str, float]] = []
        self.detection_times: Dict[str, float] = {}

    def should_audit(self, current_time: float) -> bool:
        """Check if a global audit is due at the current time.

        Args:
            current_time: Current simulated time in minutes.

        Returns:
            True if current_time >= next scheduled audit.
        """
        return current_time >= self.next_audit_time

    def run_audit_cycle(
        self,
        user_ids: List[str],
        user_files: Dict[str, UserFileData],
        insider_threat_ids: Set[str],
        current_time: float,
        rng: np.random.Generator,
    ) -> List[TraditionalAuditRecord]:
        """Execute a full audit cycle on ALL users.

        Audits every user using the PDP protocol. Logs results to the
        centralized records list. Tracks detection of FAIL events.

        Args:
            user_ids:           All user IDs.
            user_files:         PDP file data for each user.
            insider_threat_ids: Set of insider threat user IDs.
            current_time:       Current simulated time in minutes.
            rng:                Random generator.

        Returns:
            List of audit records from this cycle.
        """
        cycle_records: List[TraditionalAuditRecord] = []

        for uid in user_ids:
            is_insider = uid in insider_threat_ids
            file_data = user_files[uid]

            # Use same PDP protocol as BACADAS — Algorithm 3
            passed, data_hash = audit_user(file_data, is_insider, rng)
            result = "PASS" if passed else "FAIL"

            record = TraditionalAuditRecord(
                user_id=uid,
                timestamp=current_time,
                audit_result=result,
                data_hash=data_hash,
            )
            cycle_records.append(record)
            self.records.append(record)
            self.total_audits += 1

            # Track per-user audit count
            self.audits_per_user[uid] = self.audits_per_user.get(uid, 0) + 1

            # Track FAIL detections
            if not passed:
                self.fail_events.append((uid, current_time))
                if uid not in self.detection_times:
                    self.detection_times[uid] = current_time

        # Schedule next audit cycle
        self.next_audit_time = current_time + self.interval

        return cycle_records

    def get_audits_for_tier(
        self,
        user_ids_in_tier: Set[str],
    ) -> int:
        """Count total audits performed on users in a specific tier.

        For the traditional system, all users get the same number of audits
        regardless of tier. This is used for comparison metrics.

        Args:
            user_ids_in_tier: Set of user IDs.

        Returns:
            Total audits on those users.
        """
        total = 0
        for uid in user_ids_in_tier:
            total += self.audits_per_user.get(uid, 0)
        return total
