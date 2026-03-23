"""PDP Setup — Key generation and block authenticator computation.

Implements the SETUP phase of Algorithm 3 (Section V-D) of the BACADAS
IEEE paper:
  - Key generation: sk, pk ← KeyGen(1^λ)
  - For each block m_i, compute authenticator τ_i = HMAC-SHA256(sk, m_i || i)

Each user's "file" = 100 simulated blocks of 64 bytes each (random bytes).
Uses HMAC-SHA256 as the authenticator instead of full BLS/RSA for simulation.
"""

from __future__ import annotations

import hashlib
import hmac
import os
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np


# PDP parameters
NUM_BLOCKS = 100       # blocks per user file
BLOCK_SIZE = 64        # bytes per block
CHALLENGE_SIZE = 10    # c = 10 challenge blocks per audit


@dataclass
class UserFileData:
    """Simulated cloud-stored file for a single user.

    Attributes:
        user_id:         User identifier.
        secret_key:      HMAC secret key (32 bytes).
        blocks:          List of data blocks (each BLOCK_SIZE bytes).
        authenticators:  List of HMAC-SHA256 tags, one per block.
        tampered:        Set of block indices that have been tampered.
    """
    user_id: str
    secret_key: bytes = field(default_factory=lambda: b"", repr=False)
    blocks: List[bytes] = field(default_factory=list, repr=False)
    authenticators: List[bytes] = field(default_factory=list, repr=False)
    tampered: set = field(default_factory=set)


def generate_key() -> bytes:
    """Generate a 32-byte secret key for HMAC-SHA256.

    Algorithm 3, SETUP Step 2: sk, pk ← KeyGen(1^λ).
    For HMAC-based PDP simulation, we only need a symmetric key.

    Returns:
        32-byte random key.
    """
    return os.urandom(32)


def compute_authenticator(secret_key: bytes, block: bytes, index: int) -> bytes:
    """Compute the HMAC-SHA256 authenticator for a single block.

    Algorithm 3, SETUP Step 4:
        τ_i = Sign(sk, H(m_i || i))
    
    Simplified to: τ_i = HMAC-SHA256(sk, m_i || i.to_bytes(4, 'big'))

    Args:
        secret_key: The user's HMAC secret key.
        block:      The data block m_i.
        index:      Block index i.

    Returns:
        HMAC-SHA256 digest (32 bytes).
    """
    message = block + index.to_bytes(4, "big")
    return hmac.new(secret_key, message, hashlib.sha256).digest()


def setup_user_file(user_id: str, rng: np.random.Generator) -> UserFileData:
    """Generate a simulated file with blocks and authenticators for a user.

    Implements Algorithm 3, SETUP phase (Section V-D):
      1. Generate secret key
      2. Generate NUM_BLOCKS random blocks of BLOCK_SIZE bytes
      3. Compute HMAC-SHA256 authenticator for each block

    Args:
        user_id: The user identifier.
        rng:     NumPy random generator for reproducible block content.

    Returns:
        UserFileData with populated blocks and authenticators.
    """
    # Algorithm 3, Step 2 — key generation
    secret_key = generate_key()

    # Generate random data blocks
    blocks: List[bytes] = []
    for _ in range(NUM_BLOCKS):
        block = bytes(rng.integers(0, 256, size=BLOCK_SIZE, dtype=np.uint8))
        blocks.append(block)

    # Algorithm 3, Steps 3-4 — compute authenticators
    authenticators: List[bytes] = []
    for i, block in enumerate(blocks):
        tag = compute_authenticator(secret_key, block, i)
        authenticators.append(tag)

    return UserFileData(
        user_id=user_id,
        secret_key=secret_key,
        blocks=blocks,
        authenticators=authenticators,
    )


def setup_all_users(
    user_ids: List[str],
    seed: int = 42,
) -> Dict[str, UserFileData]:
    """Set up PDP file data for all users.

    Args:
        user_ids: List of user IDs.
        seed:     Random seed for reproducibility.

    Returns:
        Dict mapping user_id → UserFileData.
    """
    rng = np.random.default_rng(seed + 1000)
    user_files: Dict[str, UserFileData] = {}
    for uid in user_ids:
        user_files[uid] = setup_user_file(uid, rng)
    return user_files
