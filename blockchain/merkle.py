"""Merkle tree block organization for the BACADAS blockchain.

Implements Algorithm 4 and Eq. 13 (Section VI-C) of the BACADAS paper:
  - Build a binary Merkle tree from entry hashes within a block.
  - Store the Merkle root per block.
  - Provide O(log n) audit path generation and verification.
"""

from __future__ import annotations

import hashlib
import math
from typing import List, Optional, Tuple


def _sha256(data: str) -> str:
    """Compute SHA-256 hex digest of a string."""
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _hash_pair(left: str, right: str) -> str:
    """Hash two child nodes to produce a parent node.

    Implements the internal node computation of Algorithm 4, Section VI-C.
    """
    return _sha256(left + right)


class MerkleTree:
    """Binary Merkle tree over a list of entry hashes.

    Implements Algorithm 4, Section VI-C of the BACADAS paper.
    Provides:
      - Construction of the full tree from leaf hashes.
      - O(log n) audit path extraction.
      - O(log n) membership verification via Eq. 13.

    Attributes:
        leaves:  Original leaf hashes (entry_hash values).
        layers:  List of layers from leaves (layer 0) to root (last layer).
        root:    The Merkle root — Eq. 13: MRoot(B) = MerkleRoot({h^e_1, ..., h^e_n}).
    """

    def __init__(self, leaf_hashes: List[str]) -> None:
        """Build the Merkle tree from a list of leaf hashes.

        Algorithm 4, Section VI-C.

        Args:
            leaf_hashes: List of SHA-256 hex digests (entry_hash values).
        """
        if not leaf_hashes:
            self.leaves: List[str] = []
            self.layers: List[List[str]] = [[]]
            self.root: str = _sha256("")
            return

        # Duplicate last leaf if odd number to make a complete binary tree
        leaves = list(leaf_hashes)
        if len(leaves) % 2 == 1:
            leaves.append(leaves[-1])

        self.leaves = list(leaf_hashes)  # store originals before padding
        self.layers = [leaves]

        # Build layers bottom-up — Algorithm 4
        current_layer = leaves
        while len(current_layer) > 1:
            next_layer: List[str] = []
            for i in range(0, len(current_layer), 2):
                left = current_layer[i]
                right = current_layer[i + 1] if i + 1 < len(current_layer) else left
                next_layer.append(_hash_pair(left, right))
            self.layers.append(next_layer)
            current_layer = next_layer

        # Eq. 13 — MRoot(B)
        self.root = current_layer[0]

    def get_audit_path(self, index: int) -> List[Tuple[str, str]]:
        """Return the audit (Merkle) path for a leaf at *index*.

        Implements the proof extraction step of Algorithm 4, Section VI-C.
        The audit path contains O(log n) sibling hashes needed to
        reconstruct the root from the leaf.

        Args:
            index: Zero-based index of the leaf in the original list.

        Returns:
            List of (sibling_hash, position) tuples where position is
            'left' or 'right', indicating which side the sibling sits on.
        """
        if index < 0 or index >= len(self.leaves):
            raise IndexError(f"Leaf index {index} out of range [0, {len(self.leaves)})")

        path: List[Tuple[str, str]] = []
        idx = index

        # Handle padding: if the original list was odd and we padded,
        # the working layer has one extra element.
        for layer in self.layers[:-1]:  # skip root layer
            # Sibling index
            if idx % 2 == 0:
                sibling_idx = idx + 1
                position = "right"
            else:
                sibling_idx = idx - 1
                position = "left"

            if sibling_idx < len(layer):
                path.append((layer[sibling_idx], position))
            else:
                # Odd layer — sibling is self (duplicate)
                path.append((layer[idx], position))

            # Move up
            idx = idx // 2

        return path

    def verify_proof(
        self,
        leaf_hash: str,
        audit_path: List[Tuple[str, str]],
        merkle_root: Optional[str] = None,
    ) -> bool:
        """Verify a Merkle proof for *leaf_hash* against *merkle_root*.

        Implements Eq. 13 verification — Verify(ℓ_k, π(ℓ_k), MRoot) ∈ {0, 1}.
        Section VI-C.

        Args:
            leaf_hash:   The hash of the entry to verify.
            audit_path:  List of (sibling_hash, position) from get_audit_path.
            merkle_root: Expected root. Defaults to self.root.

        Returns:
            True if recomputed root matches merkle_root.
        """
        if merkle_root is None:
            merkle_root = self.root

        current = leaf_hash
        for sibling_hash, position in audit_path:
            if position == "right":
                current = _hash_pair(current, sibling_hash)
            else:  # position == "left"
                current = _hash_pair(sibling_hash, current)

        return current == merkle_root


def verify_merkle_proof(
    entry_hash: str,
    audit_path: List[Tuple[str, str]],
    merkle_root: str,
) -> bool:
    """Standalone Merkle proof verification.

    Convenience wrapper implementing Eq. 13, Section VI-C.

    Args:
        entry_hash:  SHA-256 digest of the entry being verified.
        audit_path:  Audit path from MerkleTree.get_audit_path().
        merkle_root: Expected Merkle root of the block.

    Returns:
        True if proof is valid.
    """
    tree = MerkleTree([])  # empty tree just to use verify_proof logic
    return tree.verify_proof(entry_hash, audit_path, merkle_root)
