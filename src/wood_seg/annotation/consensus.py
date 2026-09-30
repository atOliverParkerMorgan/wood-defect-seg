"""Per-voxel voting over several models' labelmaps."""
from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np


def class_votes(voters: Sequence[np.ndarray], cls: int) -> np.ndarray:
    votes = np.zeros(voters[0].shape, dtype=np.uint8)
    for v in voters:
        votes += v == cls
    return votes


def inside_votes(voters: Sequence[np.ndarray]) -> np.ndarray:
    votes = np.zeros(voters[0].shape, dtype=np.uint8)
    for v in voters:
        votes += v > 0
    return votes


def majority_vote(voters: Sequence[np.ndarray], num_classes: int) -> Tuple[np.ndarray, np.ndarray]:
    """Plurality label per voxel and the percentage of voters that agree with it.

    Ties go to the lower class index, so a defect has to beat healthy wood outright.
    """
    shape = voters[0].shape
    best = np.zeros(shape, dtype=np.uint8)
    best_n = np.zeros(shape, dtype=np.uint8)
    for c in range(num_classes):
        n = class_votes(voters, c)
        better = n > best_n
        best[better] = c
        best_n[better] = n[better]
    agreement = (best_n.astype(np.uint16) * 100 // len(voters)).astype(np.uint8)
    return best, agreement
