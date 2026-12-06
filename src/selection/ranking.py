"""Rank a population and calculate its per-front crowding distances."""
from __future__ import annotations

import numpy as np

from .crowding_distance import crowding_distance
from .non_dominated_sort import fast_non_dominated_sort


def rank_and_crowding(F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return each row's front rank and crowding distance within that front."""
    F = np.asarray(F)
    fronts = fast_non_dominated_sort(F)
    rank = np.empty(len(F), dtype=np.int64)
    crowd = np.zeros(len(F), dtype=float)
    for level, front in enumerate(fronts):
        rank[front] = level
        crowd[front] = crowding_distance(F, front)
    return rank, crowd
