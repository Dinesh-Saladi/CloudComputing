"""Priority Queue Scheduler for BACADAS adaptive auditing.

Implements Algorithm 2 (Adaptive Audit Frequency Assignment) from
Section V-C of the BACADAS IEEE paper.

Uses Python heapq as the min-heap priority queue where each entry is
(next_audit_time, user_id). On every 15-minute tick:
  1. Recalibrate thresholds via Eq. 7-8
  2. Recompute R(u,t) for all users via 4-stage pipeline
  3. Update tiers and re-insert users with changed intervals
  4. Log tier transitions to blockchain
  5. Pop and execute all due audits from the heap
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from scheduler.tier_classifier import classify_tier, get_interval


@dataclass
class UserScheduleEntry:
    """Scheduler state for a single user.

    Attributes:
        user_id:        Unique user identifier.
        current_tier:   Current risk tier (LOW / MEDIUM / HIGH).
        interval:       Audit interval in minutes for current tier.
        next_audit:     Next scheduled audit time in simulated minutes.
        in_heap:        Whether the user currently has an entry in the heap.
    """
    user_id: str
    current_tier: str = "LOW"
    interval: int = 1440
    next_audit: float = 0.0
    in_heap: bool = True


@dataclass
class TierTransition:
    """Record of a user's tier change for logging.

    Attributes:
        user_id:   User who changed tier.
        tick:      Simulation tick when the change occurred.
        sim_time:  Simulated time in minutes.
        old_tier:  Previous tier.
        new_tier:  New tier.
        old_score: Previous composite score.
        new_score: New composite score.
    """
    user_id: str
    tick: int
    sim_time: float
    old_tier: str
    new_tier: str
    old_score: float
    new_score: float


class AdaptiveScheduler:
    """Min-heap priority queue scheduler for BACADAS.

    Implements Algorithm 2, Section V-C of the BACADAS paper.

    The scheduler maintains a min-heap ordered by next_audit_time.
    Each 15-minute tick, it:
      1. Updates user tiers based on new risk scores and thresholds
      2. Re-inserts users with changed intervals
      3. Pops and returns all users whose audits are due

    Attributes:
        heap:          Min-heap of (next_audit_time, user_id) tuples.
        user_entries:  Dict mapping user_id → UserScheduleEntry.
        transitions:   List of all recorded TierTransition events.
        removed:       Set of user_ids that have been removed and need re-insertion.
    """

    def __init__(self) -> None:
        """Initialize empty scheduler."""
        self.heap: List[Tuple[float, str]] = []
        self.user_entries: Dict[str, UserScheduleEntry] = {}
        self.transitions: List[TierTransition] = []
        self._removed: Set[str] = set()
        self._counter: int = 0  # tie-breaker for heap

    def initialize_users(
        self,
        user_ids: List[str],
        composite_scores: Dict[str, float],
        theta_L: float,
        theta_H: float,
        start_time: float = 0.0,
    ) -> None:
        """Set up initial scheduler state for all users.

        Classifies each user, assigns initial interval, and inserts
        into the priority queue.

        Algorithm 2, initialization step.

        Args:
            user_ids:          List of all user IDs.
            composite_scores:  Dict of user_id → R(u,t).
            theta_L:           Initial low threshold (Eq. 7).
            theta_H:           Initial high threshold (Eq. 8).
            start_time:        Simulation start time in minutes (default 0).
        """
        for uid in user_ids:
            score = composite_scores.get(uid, 0.0)
            tier = classify_tier(score, theta_L, theta_H)
            interval = get_interval(tier)
            next_audit = start_time + interval

            entry = UserScheduleEntry(
                user_id=uid,
                current_tier=tier,
                interval=interval,
                next_audit=next_audit,
                in_heap=True,
            )
            self.user_entries[uid] = entry
            heapq.heappush(self.heap, (next_audit, uid))

    def update_user_tier(
        self,
        user_id: str,
        new_score: float,
        old_score: float,
        theta_L: float,
        theta_H: float,
        current_time: float,
        tick: int,
    ) -> Optional[TierTransition]:
        """Check and update a user's tier based on new risk score.

        Implements Algorithm 2, Steps 1-8, Section V-C:
          If tier changes:
            - Remove old heap entry (lazy deletion)
            - Assign new interval
            - Re-insert with updated next_audit
            - Record tier transition

        Args:
            user_id:      The user to check.
            new_score:    Updated composite score R(u,t).
            old_score:    Previous composite score.
            theta_L:      Current θ_L (Eq. 7).
            theta_H:      Current θ_H (Eq. 8).
            current_time: Current simulated time in minutes.
            tick:         Current simulation tick number.

        Returns:
            TierTransition if the tier changed, None otherwise.
        """
        entry = self.user_entries.get(user_id)
        if entry is None:
            return None

        # Algorithm 2, Step 1 — compute new tier via Eq. 9
        new_tier = classify_tier(new_score, theta_L, theta_H)
        old_tier = entry.current_tier

        # Algorithm 2, Step 2 — check for tier change
        if new_tier != old_tier:
            # Algorithm 2, Step 3 — lazy removal from heap
            self._removed.add(user_id)

            # Algorithm 2, Step 4 — assign new interval
            new_interval = get_interval(new_tier)
            entry.current_tier = new_tier
            entry.interval = new_interval

            # Algorithm 2, Step 5 — compute new next_audit
            entry.next_audit = current_time + new_interval

            # Algorithm 2, Step 6 — re-insert into heap
            heapq.heappush(self.heap, (entry.next_audit, user_id))
            self._removed.discard(user_id)
            entry.in_heap = True

            # Algorithm 2, Step 7-8 — record tier transition for blockchain logging
            transition = TierTransition(
                user_id=user_id,
                tick=tick,
                sim_time=current_time,
                old_tier=old_tier,
                new_tier=new_tier,
                old_score=old_score,
                new_score=new_score,
            )
            self.transitions.append(transition)
            return transition

        return None

    def pop_due_audits(self, current_time: float) -> List[str]:
        """Pop all users whose audits are due at or before current_time.

        Implements Algorithm 2, Steps 9-14, Section V-C:
          While heap.peek().next_audit ≤ current_time:
            Pop user, execute audit, re-insert with current interval.

        Args:
            current_time: Current simulated time in minutes.

        Returns:
            List of user_ids that should be audited now.
        """
        due_users: List[str] = []

        while self.heap:
            next_time, uid = self.heap[0]

            # Skip lazy-deleted entries
            if uid in self._removed:
                heapq.heappop(self.heap)
                self._removed.discard(uid)
                continue

            # Algorithm 2, Step 9 — check if audit is due
            if next_time > current_time:
                break

            # Algorithm 2, Step 10 — pop due user
            heapq.heappop(self.heap)
            due_users.append(uid)

            # Algorithm 2, Step 12-13 — reschedule with current interval
            entry = self.user_entries[uid]
            entry.next_audit = current_time + entry.interval
            heapq.heappush(self.heap, (entry.next_audit, uid))

        return due_users

    def get_tier_distribution(self) -> Dict[str, int]:
        """Count users per tier.

        Returns:
            Dict with keys 'LOW', 'MEDIUM', 'HIGH' and user counts.
        """
        dist = {"LOW": 0, "MEDIUM": 0, "HIGH": 0}
        for entry in self.user_entries.values():
            dist[entry.current_tier] = dist.get(entry.current_tier, 0) + 1
        return dist

    def total_transitions(self) -> int:
        """Return total number of tier transitions recorded."""
        return len(self.transitions)
