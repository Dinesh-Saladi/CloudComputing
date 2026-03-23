"""In-memory append-only blockchain ledger for BACADAS.

Combines the hash chain (Eq. 10-12), Merkle tree (Algorithm 4, Eq. 13),
and chaincode (Algorithm 5) components into a unified blockchain that
stores audit entries in blocks of configurable size.

Section VI of the BACADAS paper.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from blockchain.hash_chain import (
    AuditEntry,
    GENESIS_PREV_HASH,
    build_entry,
    verify_chain_integrity,
)
from blockchain.merkle import MerkleTree
from blockchain.chaincode import AuditChaincode, ChaincodeRejection, LogWrittenEvent


@dataclass
class Block:
    """A block of audit entries with Merkle tree organization.

    Implements the block structure described in Section VI-C.

    Attributes:
        block_index:  Ordinal block number (0-based).
        entries:      List of AuditEntry objects in this block.
        merkle_tree:  Binary Merkle tree over entry hashes.
        merkle_root:  Root hash — Eq. 13: MRoot(B).
    """

    block_index: int
    entries: List[AuditEntry]
    merkle_tree: Optional[MerkleTree] = field(default=None, repr=False)
    merkle_root: str = ""

    def __post_init__(self) -> None:
        """Build the Merkle tree on creation."""
        if self.entries and self.merkle_tree is None:
            self._build_merkle()

    def _build_merkle(self) -> None:
        """Build Merkle tree from entry hashes — Algorithm 4, Section VI-C."""
        leaf_hashes = [e.entry_hash for e in self.entries]
        self.merkle_tree = MerkleTree(leaf_hashes)
        self.merkle_root = self.merkle_tree.root


class Blockchain:
    """In-memory append-only blockchain with hash chain and Merkle tree.

    Combines all three Section VI components:
      - Hash chain (Eq. 10-12)        — via blockchain.hash_chain
      - Merkle tree (Algorithm 4)      — via blockchain.merkle
      - Chaincode rules (Algorithm 5)  — via blockchain.chaincode

    Attributes:
        block_size:  Number of entries per block before a new block is started.
        blocks:      List of committed Block objects.
        chain:       Flat list of all committed AuditEntry objects (hash chain).
        chaincode:   Smart contract enforcing write rules.
        pending:     Buffer of entries awaiting block finalization.
    """

    def __init__(
        self,
        block_size: int = 10,
        authorized_schedulers: Optional[Set[str]] = None,
    ) -> None:
        """Initialize the blockchain.

        Args:
            block_size:             Entries per block (default 10, per paper).
            authorized_schedulers:  Scheduler IDs allowed to write (Rule 1).
        """
        self.block_size = block_size
        self.blocks: List[Block] = []
        self.chain: List[AuditEntry] = []
        self.chaincode = AuditChaincode(authorized_schedulers)
        self.pending: List[AuditEntry] = []

    @property
    def last_hash(self) -> str:
        """Return the entry_hash of the last committed entry, or genesis hash.

        Eq. 11-12, Section VI-B.
        """
        if self.chain:
            return self.chain[-1].entry_hash
        return GENESIS_PREV_HASH

    def add_audit_entry(
        self,
        caller: str,
        user_id: str,
        timestamp: float,
        risk_score: float,
        risk_tier: str,
        audit_result: str,
        data_hash: str,
    ) -> Tuple[AuditEntry, Optional[Block]]:
        """Create and commit a new audit entry to the chain.

        Builds the entry (Eq. 10-11), validates via chaincode (Algorithm 5),
        and adds to the pending buffer. When the buffer reaches block_size,
        a new Block with Merkle tree is finalized.

        Args:
            caller:       Scheduler identity for chaincode Rule 1.
            user_id:      User being audited.
            timestamp:    Simulated time in minutes.
            risk_score:   Composite R(u,t).
            risk_tier:    LOW / MEDIUM / HIGH.
            audit_result: PASS / FAIL.
            data_hash:    SHA-256 of audited data.

        Returns:
            (entry, block) — the committed entry and the new Block if one
            was finalized, otherwise None.

        Raises:
            ChaincodeRejection: If any chaincode rule fails.
        """
        # Build the entry with hash chain linkage — Eq. 10-11
        entry = build_entry(
            user_id=user_id,
            timestamp=timestamp,
            risk_score=risk_score,
            risk_tier=risk_tier,
            audit_result=audit_result,
            data_hash=data_hash,
            prev_hash=self.last_hash,
        )

        # Validate via chaincode — Algorithm 5
        event = self.chaincode.write_audit_log(caller, entry)

        # Commit to flat chain
        self.chain.append(entry)
        self.pending.append(entry)

        # Check if we should finalize a block
        new_block: Optional[Block] = None
        if len(self.pending) >= self.block_size:
            new_block = self._finalize_block()

        return entry, new_block

    def _finalize_block(self) -> Block:
        """Finalize pending entries into a new Block with Merkle tree.

        Algorithm 4, Section VI-C — MRoot(B) = MerkleRoot({h^e_1, ..., h^e_n}).
        """
        block = Block(
            block_index=len(self.blocks),
            entries=list(self.pending),
        )
        self.blocks.append(block)
        self.pending.clear()
        return block

    def finalize_remaining(self) -> Optional[Block]:
        """Finalize any remaining pending entries into a final block.

        Called at end of simulation to flush partial blocks.
        """
        if self.pending:
            return self._finalize_block()
        return None

    def verify_full_chain(self) -> Tuple[bool, int]:
        """Verify the integrity of the entire hash chain.

        Section VI-B — walks every entry checking Eq. 10-11.

        Returns:
            (True, -1) if intact, (False, k) if break at index k.
        """
        return verify_chain_integrity(self.chain)

    def verify_block_merkle(self, block_index: int) -> bool:
        """Verify all Merkle proofs within a block.

        Section VI-C — for every entry in the block, extract audit path
        and verify against the stored MerkleRoot.

        Returns:
            True if all proofs pass.
        """
        if block_index < 0 or block_index >= len(self.blocks):
            return False

        block = self.blocks[block_index]
        if block.merkle_tree is None:
            return False

        for i, entry in enumerate(block.entries):
            path = block.merkle_tree.get_audit_path(i)
            if not block.merkle_tree.verify_proof(entry.entry_hash, path, block.merkle_root):
                return False
        return True

    def verify_all_merkle(self) -> Tuple[int, int]:
        """Verify Merkle proofs across all blocks.

        Returns:
            (passed, total) block count.
        """
        passed = 0
        for i in range(len(self.blocks)):
            if self.verify_block_merkle(i):
                passed += 1
        return passed, len(self.blocks)

    def total_entries(self) -> int:
        """Total number of committed audit entries."""
        return len(self.chain)

    def total_blocks(self) -> int:
        """Total number of finalized blocks."""
        return len(self.blocks)
