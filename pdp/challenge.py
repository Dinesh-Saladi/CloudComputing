"""PDP Challenge generation for BACADAS audit protocol.

Implements the CHALLENGE phase of Algorithm 3 (Section V-D):
  - Select random indices I = {i_1, ..., i_c} ⊆ [n]
  - Sample random coefficients v = {v_1, ..., v_c}
  - Send Chal = (I, v) to cloud server
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from pdp.setup import CHALLENGE_SIZE, NUM_BLOCKS


@dataclass
class Challenge:
    """A PDP challenge consisting of random indices and coefficients.

    Algorithm 3, CHALLENGE phase (Section V-D).

    Attributes:
        indices:      List of c randomly selected block indices.
        coefficients: List of c random float coefficients v_j.
    """
    indices: List[int]
    coefficients: List[float]


def generate_challenge(
    num_blocks: int = NUM_BLOCKS,
    challenge_size: int = CHALLENGE_SIZE,
    rng: np.random.Generator = None,
) -> Challenge:
    """Generate a random PDP challenge.

    Algorithm 3, CHALLENGE Steps 7-9 (Section V-D):
        Select random indices I = {i_1, ..., i_c} ⊆ [n]
        Sample random coefficients v = {v_1, ..., v_c}

    Args:
        num_blocks:     Total number of blocks n in the file.
        challenge_size: Number of challenged blocks c (default 10).
        rng:            NumPy random generator. Creates one if None.

    Returns:
        Challenge with randomly selected indices and coefficients.
    """
    if rng is None:
        rng = np.random.default_rng()

    # Algorithm 3, Step 7 — select random subset of block indices
    indices = sorted(rng.choice(num_blocks, size=challenge_size, replace=False).tolist())

    # Algorithm 3, Step 8 — random coefficients in (0, 1]
    coefficients = rng.uniform(0.01, 1.0, size=challenge_size).tolist()

    return Challenge(indices=indices, coefficients=coefficients)
