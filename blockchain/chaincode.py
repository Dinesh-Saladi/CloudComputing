"""Smart contract (chaincode) enforcement for BACADAS blockchain writes.

Implements Algorithm 5 (AuditChaincode: WriteAuditLog) from Section VI-D
of the BACADAS paper. Three invariants are enforced on every write:

  Rule 1: Caller must be in the authorized_schedulers set.
  Rule 2: entry.prev_hash must equal SHA-256(last_committed_entry).
  Rule 3: Recomputed entry_hash must match entry.entry_hash.

If any rule fails the entry is rejected with a specific error message.
If all pass the entry is committed and a LogWritten event is emitted.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import List, Optional, Set, Tuple

from blockchain.hash_chain import AuditEntry, GENESIS_PREV_HASH


@dataclass
class LogWrittenEvent:
    """Event emitted when an entry is successfully committed.

    Corresponds to the Emit(LogWritten, ℓ.id, ℓ.t) step in Algorithm 5.
    """
    log_id: str
    timestamp: float


class ChaincodeRejection(Exception):
    """Raised when the chaincode rejects a write operation."""
    pass


class AuditChaincode:
    """Smart contract enforcing write rules on the audit ledger.

    Implements Algorithm 5, Section VI-D of the BACADAS paper.

    Attributes:
        authorized_schedulers: Set of caller identities allowed to write.
        ledger:                Committed audit entries (append-only).
        events:                List of emitted LogWritten events.
    """

    def __init__(self, authorized_schedulers: Optional[Set[str]] = None) -> None:
        """Initialize chaincode with an authorized scheduler set.

        Args:
            authorized_schedulers: Identities permitted to write.
                                   Defaults to {"bacadas_scheduler"}.
        """
        self.authorized_schedulers: Set[str] = (
            authorized_schedulers if authorized_schedulers is not None
            else {"bacadas_scheduler"}
        )
        self.ledger: List[AuditEntry] = []
        self.events: List[LogWrittenEvent] = []

    def get_last_entry(self) -> Optional[AuditEntry]:
        """Return the most recently committed entry, or None for empty ledger.

        Corresponds to GetLastEntry() in Algorithm 5.
        """
        return self.ledger[-1] if self.ledger else None

    def _compute_last_entry_hash(self) -> str:
        """Compute SHA-256 of the last committed entry for chain linkage.

        Used in Rule 2 — Algorithm 5, Step 4.
        Returns GENESIS_PREV_HASH if the ledger is empty (Eq. 12).
        """
        last = self.get_last_entry()
        if last is None:
            return GENESIS_PREV_HASH
        return last.entry_hash

    def write_audit_log(self, caller: str, entry: AuditEntry) -> LogWrittenEvent:
        """Attempt to commit *entry* to the ledger, enforcing all three rules.

        Implements Algorithm 5 (AuditChaincode: WriteAuditLog), Section VI-D.

        Rule 1: caller ∈ authorized_schedulers
        Rule 2: entry.prev_hash == SHA-256(last_committed_entry)  [or genesis]
        Rule 3: Recomputed SHA-256(entry fields) == entry.entry_hash

        Args:
            caller: Identity string of the requesting scheduler.
            entry:  The AuditEntry to commit.

        Returns:
            LogWrittenEvent on success.

        Raises:
            ChaincodeRejection: If any rule fails.
        """
        # Rule 1 — Authorization check (Algorithm 5, Step 1-2)
        if caller not in self.authorized_schedulers:
            raise ChaincodeRejection(
                f"Unauthorized caller '{caller}'. "
                f"Allowed: {self.authorized_schedulers}"
            )

        # Rule 2 — Hash chain integrity (Algorithm 5, Step 4-5)
        expected_prev = self._compute_last_entry_hash()
        if entry.prev_hash != expected_prev:
            raise ChaincodeRejection(
                f"Hash chain integrity violation: "
                f"entry.prev_hash={entry.prev_hash[:16]}... "
                f"expected={expected_prev[:16]}..."
            )

        # Rule 3 — Entry hash verification (Algorithm 5, Step 7-8)
        recomputed = entry.compute_hash()
        if recomputed != entry.entry_hash:
            raise ChaincodeRejection(
                f"Entry hash mismatch: "
                f"provided={entry.entry_hash[:16]}... "
                f"recomputed={recomputed[:16]}..."
            )

        # All rules passed — commit to ledger (Algorithm 5, Step 10)
        self.ledger.append(entry)

        # Emit LogWritten event (Algorithm 5, Step 11)
        event = LogWrittenEvent(log_id=entry.log_id, timestamp=entry.timestamp)
        self.events.append(event)

        return event
