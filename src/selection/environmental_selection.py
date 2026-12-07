"""Elitist environmental selection for NSGA-II."""
from __future__ import annotations

import numpy as np

from .crowding_distance import crowding_distance
from .non_dominated_sort import fast_non_dominated_sort


def _normalized_hamming(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.count_nonzero(a != b) / 6.0)


def _hamming_count(a: np.ndarray, b: np.ndarray) -> int:
    return int(np.count_nonzero(a != b))


def _validate_architectures(X: np.ndarray, n_rows: int) -> np.ndarray:
    X = np.asarray(X)
    if X.shape != (n_rows, 6):
        raise ValueError("X must have shape (N, 6) aligned with F")
    if not np.issubdtype(X.dtype, np.integer) or np.issubdtype(X.dtype, np.bool_):
        raise ValueError("X must contain integer operation codes")
    if np.any((X < 0) | (X > 4)):
        raise ValueError("X operation codes must be in the range 0 to 4")
    return X


def _choose_from_truncated_front(
    front: np.ndarray,
    distances: np.ndarray,
    X: np.ndarray,
    selected: list[int],
    remaining: int,
) -> list[int]:
    """Choose by crowding distance, then max-min normalized Hamming distance."""
    chosen: list[int] = []
    unselected = set(int(index) for index in front)
    distance_by_index = {
        int(index): float(distance) for index, distance in zip(front, distances)
    }

    for crowding in sorted(set(distance_by_index.values()), reverse=True):
        tier = {index for index in unselected if distance_by_index[index] == crowding}
        while tier and len(chosen) < remaining:
            references = selected + chosen
            if references:
                novelty = {
                    index: min(
                        _normalized_hamming(X[index], X[other])
                        for other in references
                    )
                    for index in tier
                }
            else:
                novelty = {
                    index: (
                        sum(
                            _hamming_count(X[index], X[other])
                            for other in sorted(tier) if other != index
                        ) / (6.0 * (len(tier) - 1))
                        if len(tier) > 1 else 0.0
                    )
                    for index in tier
                }

            # Every compared distance uses the same divisor (six), so integer
            # Hamming counts preserve the exact ordering of normalized values.
            best_novelty = max(novelty.values())
            winner = min(index for index in tier if novelty[index] == best_novelty)
            chosen.append(winner)
            unselected.remove(winner)
            tier.remove(winner)
        if len(chosen) == remaining:
            break
    return chosen


def environmental_selection(
    F: np.ndarray,
    mu: int,
    *,
    X: np.ndarray | None = None,
    genotype_aware: bool = False,
    diagnostics: dict[str, int] | None = None,
) -> np.ndarray:
    """Select ``mu`` survivors and return their original row indices.

    Complete Pareto fronts are kept in the order returned by
    :func:`fast_non_dominated_sort`. If the population limit cuts through a
    front, candidates are ordered by descending crowding distance, then by
    ascending original row index. When ``genotype_aware`` is enabled,
    normalized Hamming distance breaks equal-crowding ties. ``diagnostics``
    receives the number of survivor choices changed from the baseline result.
    """
    F = np.asarray(F)
    if F.ndim != 2 or F.shape[1] != 2:
        raise ValueError("F must have shape (N, 2)")
    if not np.isfinite(F).all():
        bad_rows = np.flatnonzero(~np.isfinite(F).all(axis=1)).tolist()
        raise ValueError(
            f"F must contain only finite values; non-finite rows: {bad_rows}"
        )

    if not isinstance(genotype_aware, (bool, np.bool_)):
        raise ValueError("genotype_aware must be a boolean")
    if X is not None:
        X = _validate_architectures(X, len(F))
    if genotype_aware and X is None:
        raise ValueError("X is required when genotype_aware is enabled")
    if diagnostics is not None:
        diagnostics["genotype_selection_changes"] = 0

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
        baseline = [int(index) for index in front[order[:remaining]]]
        if genotype_aware:
            chosen = _choose_from_truncated_front(
                front, distances, X, selected, remaining
            )
            if diagnostics is not None:
                diagnostics["genotype_selection_changes"] = len(
                    set(chosen).difference(baseline)
                )
            chosen_set = set(chosen)
            selected.extend(
                int(index) for index in front[order] if int(index) in chosen_set
            )
        else:
            selected.extend(baseline)
        break

    return np.asarray(selected, dtype=np.int64)
