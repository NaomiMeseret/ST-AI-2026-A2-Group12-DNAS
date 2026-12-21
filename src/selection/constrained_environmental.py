"""Environmental survivor selection"""
from __future__ import annotations

from functools import cmp_to_key

import numpy as np

from .constrained_selection import (
    constrained_non_dominated_sort,
    crowded_compare,
    crowding_distance_by_front,
)


def constrained_environmental_selection(
    objectives: np.ndarray,
    violations: np.ndarray,
    mu: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select ``mu`` survivors by CDP rank, then per-front crowding.

    Return original row indices, ranks, and crowding values. Exact crowding ties
    in a truncated front use original row order, matching Phase 2 environmental
    selection's deterministic tie rule.
    """
    values = np.asarray(objectives, dtype=float)
    if values.ndim != 2 or values.shape[1] == 0 or not np.isfinite(values).all():
        raise ValueError("objectives must be a finite (N, M) matrix")
    if isinstance(mu, (bool, np.bool_)) or not isinstance(mu, (int, np.integer)):
        raise ValueError("mu must be an integer")
    if not 1 <= int(mu) <= len(values):
        raise ValueError("mu must be between 1 and the number of candidates")

    fronts, ranks = constrained_non_dominated_sort(values, violations)
    crowding = crowding_distance_by_front(values, fronts)
    survivors: list[int] = []
    for front in fronts:
        remaining = int(mu) - len(survivors)
        if remaining <= 0:
            break
        if len(front) <= remaining:
            survivors.extend(int(i) for i in front)
        else:
            def compare(left: int, right: int) -> int:
                preference = crowded_compare(0, crowding[left], 0, crowding[right])
                return preference if preference else left - right

            order = sorted((int(i) for i in front), key=cmp_to_key(compare))
            survivors.extend(order[:remaining])
            break
    return np.asarray(survivors, dtype=np.int64), ranks, crowding
