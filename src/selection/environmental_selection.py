"""Elitist environmental selection for NSGA-II."""
from __future__ import annotations

import numpy as np

from .crowding_distance import crowding_distance
from .non_dominated_sort import fast_non_dominated_sort


def environmental_selection(F: np.ndarray, mu: int) -> np.ndarray:
    """Select ``mu`` survivors and return their original row indices.

    Complete Pareto fronts are kept in the order returned by
    :func:`fast_non_dominated_sort`. If the population limit cuts through a
    front, candidates are ordered by descending crowding distance, then by
    ascending original row index.
    """
    F = np.asarray(F)
    if F.ndim != 2 or F.shape[1] != 2:
        raise ValueError("F must have shape (N, 2)")
    if not np.isfinite(F).all():
        bad_rows = np.flatnonzero(~np.isfinite(F).all(axis=1)).tolist()
        raise ValueError(
            f"F must contain only finite values; non-finite rows: {bad_rows}"
        )

    if isinstance(mu, (bool, np.bool_)) or not isinstance(mu, (int, np.integer)):
        raise ValueError("mu must be an integer")
    if mu < 1:
        raise ValueError("mu must be at least 1")
    if mu > len(F):
        raise ValueError("mu must not exceed the number of rows in F")

    mu = int(mu)
    if len(F) == mu:
        return np.arange(len(F), dtype=np.int64)

    selected: list[int] = []
    for front in fast_non_dominated_sort(F):
        remaining = mu - len(selected)
        if len(front) <= remaining:
            selected.extend(int(index) for index in front)
            if len(selected) == mu:
                break
            continue

        distances = crowding_distance(F, front)
        # Sort by descending distance, then ascending row index.
        order = np.lexsort((front, -distances))
        selected.extend(int(index) for index in front[order[:remaining]])
        break

    return np.asarray(selected, dtype=np.int64)
