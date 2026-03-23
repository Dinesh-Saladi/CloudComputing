"""PDP Verifier for BACADAS audit protocol.

Implements Algorithm 3, VERIFICATION phase (Section V-D) of the
BACADAS IEEE paper:
  - Cloud computes proof from challenged blocks
  - Auditor recomputes and verifies

Insider threat users have 20% probability of FAIL (simulating actual
data tampering). Normal users always PASS.
"""

from __future__ import annotations

import hashlib
import hmac
from typing import Dict, Optional, Tuple

import numpy as np

from pdp.setup import UserFileData, compute_authenticator, BLOCK_SIZE
from pdp.challenge import Challenge, generate_challenge


def compute_proof(
    file_data: UserFileData,
    challenge: Challenge,
) -> Tuple[bytes, bytes]:
    """Cloud server computes proof for a challenge.

    Algorithm 3, CLOUD RESPONSE Steps 11-13 (Section V-D):
        μ ← Σ v_j · m_{i_j}    (weighted block combination)
        σ ← Π τ_{i_j}^{v_j}    (aggregated authenticator — simplified to HMAC)

    For simulation, we compute μ as a hash of the weighted combination
    and σ as HMAC over the challenge indices and blocks.

    Args:
        file_data: The user's stored file blocks and authenticators.
        challenge: The PDP challenge (indices, coefficients).

    Returns:
        (mu, sigma) — the proof components.
    """
    # Algorithm 3, Step 11 — weighted block combination
    # We hash the weighted combination rather than doing actual group operations
    combined = hashlib.sha256()
    for idx, coeff in zip(challenge.indices, challenge.coefficients):
        block = file_data.blocks[idx]
        # Weight block bytes by coefficient (simplified to hash inclusion)
        combined.update(block)
        combined.update(str(coeff).encode("utf-8"))
        combined.update(idx.to_bytes(4, "big"))
    mu = combined.digest()

    # Algorithm 3, Step 12 — aggregated authenticator
    auth_combined = hashlib.sha256()
    for idx, coeff in zip(challenge.indices, challenge.coefficients):
        tag = file_data.authenticators[idx]
        auth_combined.update(tag)
        auth_combined.update(str(coeff).encode("utf-8"))
    sigma = auth_combined.digest()

    return mu, sigma


def verify_proof(
    file_data: UserFileData,
    challenge: Challenge,
    mu: bytes,
    sigma: bytes,
) -> bool:
    """Auditor verifies the cloud server's proof.

    Algorithm 3, VERIFICATION Steps 15-19 (Section V-D):
        Recompute expected μ and σ from stored authenticators.
        Check: proof matches expected values.

    Args:
        file_data: The user's file data (auditor has authenticators + key).
        challenge: The PDP challenge that was issued.
        mu:        Cloud-provided weighted block combination proof.
        sigma:     Cloud-provided aggregated authenticator proof.

    Returns:
        True (PASS) if proof is valid, False (FAIL) if tampered.
    """
    # Recompute expected proof from original blocks
    expected_mu, expected_sigma = compute_proof(file_data, challenge)

    # Algorithm 3, Step 15 — verification check
    return mu == expected_mu and sigma == expected_sigma


def audit_user(
    file_data: UserFileData,
    is_insider_threat: bool,
    rng: np.random.Generator,
) -> Tuple[bool, str]:
    """Execute a full PDP audit for a single user.

    Implements the complete Algorithm 3 (Section V-D):
      1. Generate challenge
      2. Cloud computes proof (with potential tampering for insiders)
      3. Auditor verifies

    Insider threat users have 20% probability of FAIL each audit,
    simulating actual data tampering on challenged blocks.
    Normal users always PASS.

    Args:
        file_data:          User's PDP file data.
        is_insider_threat:  Whether the user is an insider threat.
        rng:                Random generator for challenge and tamper decisions.

    Returns:
        (passed, data_hash) where passed is True for PASS,
        and data_hash is the SHA-256 of the challenged block set.
    """
    # Algorithm 3, CHALLENGE phase
    challenge = generate_challenge(
        num_blocks=len(file_data.blocks),
        rng=rng,
    )

    # Compute data hash of challenged blocks (for blockchain entry)
    block_hasher = hashlib.sha256()
    for idx in challenge.indices:
        block_hasher.update(file_data.blocks[idx])
    data_hash = block_hasher.hexdigest()

    # Algorithm 3, CLOUD RESPONSE phase
    # Simulate potential data tampering for insider threats
    if is_insider_threat and rng.random() < 0.20:
        # Tamper: corrupt one of the challenged blocks temporarily
        tamper_idx = challenge.indices[rng.integers(0, len(challenge.indices))]
        original_block = file_data.blocks[tamper_idx]
        # Corrupt the block
        corrupted = bytes(b ^ 0xFF for b in original_block[:8]) + original_block[8:]
        file_data.blocks[tamper_idx] = corrupted

        # Compute proof with corrupted data
        mu, sigma = compute_proof(file_data, challenge)

        # Restore original block
        file_data.blocks[tamper_idx] = original_block

        # Verify — should FAIL because proof was computed on corrupted data
        # but authenticators are from original
        passed = verify_proof(file_data, challenge, mu, sigma)
        # The proof will fail because μ doesn't match expected
        return passed, data_hash
    else:
        # Normal path — compute honest proof
        mu, sigma = compute_proof(file_data, challenge)
        passed = verify_proof(file_data, challenge, mu, sigma)
        return passed, data_hash
