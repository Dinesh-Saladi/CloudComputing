"""Hash chain construction for the BACADAS blockchain audit log.

Implements Section VI-B of the BACADAS IEEE paper:
  - Eq. 10 — entry hash computation
  - Eq. 11 — hash chain linkage (prev_hash)
  - Eq. 12 — genesis entry initialization

Each AuditEntry is cryptographically linked to its predecessor via
SHA-256, forming an append-only tamper-evident chain.
"""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class AuditEntry:
    """A single audit log entry stored on the blockchain.

    Fields correspond to Eq. 9 (log entry structure) in Section VI-A
    of the BACADAS paper.

    Attributes:
        log_id:       Unique identifier (UUID) for this entry.
        user_id:      The audited user's identifier.
        timestamp:    Simulated time in minutes when the audit occurred.
        risk_score:   Composite risk score R(u,t) from the 4-stage pipeline.
        risk_tier:    Assigned tier — LOW / MEDIUM / HIGH.
        audit_result: PDP verification outcome — PASS / FAIL.
        data_hash:    SHA-256 digest of the audited data block set.
        prev_hash:    SHA-256 of the previous entry (Eq. 11).
        entry_hash:   SHA-256 of all above fields concatenated (Eq. 10).
    """

    log_id: str
    user_id: str
    timestamp: float
    risk_score: float
    risk_tier: str
    audit_result: str
    data_hash: str
    prev_hash: str  # Eq. 11 — h^p_k = h^e_{k-1}
    entry_hash: str = field(default="", init=True)

    def __post_init__(self) -> None:
        """Compute entry_hash if not already set (Eq. 10)."""
        if not self.entry_hash:
            self.entry_hash = self.compute_hash()

    def compute_hash(self) -> str:
        """Compute SHA-256 hash over all fields except entry_hash itself.

        Implements Eq. 10 — entry hash:
            h^e_k = SHA-256(id_k || u_k || t_k || R_k || tier_k || r_k || h^d_k || h^p_k)

        Section VI-B of the BACADAS paper.
        """
        payload = (
            f"{self.log_id}||"
            f"{self.user_id}||"
            f"{self.timestamp}||"
            f"{self.risk_score}||"
            f"{self.risk_tier}||"
            f"{self.audit_result}||"
            f"{self.data_hash}||"
            f"{self.prev_hash}"
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# Eq. 12 — genesis entry has prev_hash = 0^256
GENESIS_PREV_HASH: str = "0" * 64


def build_entry(
    user_id: str,
    timestamp: float,
    risk_score: float,
    risk_tier: str,
    audit_result: str,
    data_hash: str,
    prev_hash: str,
) -> AuditEntry:
    """Create a new AuditEntry with a fresh UUID and computed hashes.

    Implements Eq. 10-11, Section VI-B.

    Args:
        user_id:      User being audited.
        timestamp:    Simulated time in minutes.
        risk_score:   Composite R(u,t).
        risk_tier:    LOW / MEDIUM / HIGH.
        audit_result: PASS / FAIL.
        data_hash:    SHA-256 of audited data blocks.
        prev_hash:    Hash of the previous entry (Eq. 11), or GENESIS_PREV_HASH.

    Returns:
        A fully constructed AuditEntry with entry_hash computed.
    """
    log_id = str(uuid.uuid4())
    entry = AuditEntry(
        log_id=log_id,
        user_id=user_id,
        timestamp=timestamp,
        risk_score=risk_score,
        risk_tier=risk_tier,
        audit_result=audit_result,
        data_hash=data_hash,
        prev_hash=prev_hash,
    )
    return entry


def verify_chain_link(current: AuditEntry, previous: Optional[AuditEntry]) -> bool:
    """Verify that *current* correctly chains to *previous*.

    Checks two properties (Section VI-B):
      1. current.prev_hash == previous.entry_hash  (Eq. 11)
         For the genesis entry (previous is None), prev_hash must be GENESIS_PREV_HASH.
      2. current.entry_hash == SHA-256 recomputed over its fields  (Eq. 10)

    Returns:
        True if both checks pass, False otherwise.
    """
    # Check Eq. 11 — hash chain link
    expected_prev = previous.entry_hash if previous is not None else GENESIS_PREV_HASH
    if current.prev_hash != expected_prev:
        return False

    # Check Eq. 10 — recompute entry hash
    if current.entry_hash != current.compute_hash():
        return False

    return True


def verify_chain_integrity(chain: List[AuditEntry]) -> tuple[bool, int]:
    """Walk the entire chain and verify every link.

    Implements full hash chain verification per Section VI-B.

    Returns:
        (True, -1) if the entire chain is intact.
        (False, k) where k is the first index that fails verification.
    """
    for k, entry in enumerate(chain):
        prev_entry = chain[k - 1] if k > 0 else None
        if not verify_chain_link(entry, prev_entry):
            return False, k
    return True, -1
