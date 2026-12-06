"""Fast non-dominated sorting for two minimized objectives."""
from __future__ import annotations

import numpy as np


def fast_non_dominated_sort(F: np.ndarray) -> list[np.ndarray]:
    """Return Pareto fronts as arrays of row indices, best front first.

    A row dominates another when it is no worse in either objective and
    strictly better in at least one. All objectives are minimized.
    """
    F = np.asarray(F)
    if F.ndim != 2 or F.shape[1] != 2:
        raise ValueError("F must have shape (N, 2)")
    if not np.isfinite(F).all():
        bad_rows = np.flatnonzero(~np.isfinite(F).all(axis=1)).tolist()
        raise ValueError(
            f"F must contain only finite values; non-finite rows: {bad_rows}"
        )

    n_candidates = len(F)
    if n_candidates == 0:
        return []

    dominates: list[list[int]] = [[] for _ in range(n_candidates)]
    domination_count = np.zeros(n_candidates, dtype=np.int64)

    # Compare each unordered pair once, recording both the dominated rows and
    # each row's number of dominators.
    for i in range(n_candidates):
        for j in range(i + 1, n_candidates):
            i_dominates_j = np.all(F[i] <= F[j]) and np.any(F[i] < F[j])
            j_dominates_i = np.all(F[j] <= F[i]) and np.any(F[j] < F[i])

            if i_dominates_j:
                dominates[i].append(j)
                domination_count[j] += 1
            elif j_dominates_i:
                dominates[j].append(i)
                domination_count[i] += 1

    current_front = [i for i in range(n_candidates) if domination_count[i] == 0]
    fronts: list[np.ndarray] = []

    while current_front:
        fronts.append(np.asarray(current_front, dtype=np.int64))
        next_front: list[int] = []

        for i in current_front:
            for j in dominates[i]:
                domination_count[j] -= 1
                if domination_count[j] == 0:
                    next_front.append(j)

        current_front = next_front

    return fronts
