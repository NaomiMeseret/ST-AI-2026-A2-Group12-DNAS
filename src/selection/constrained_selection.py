"""Constraint-dominance and selection utilities for minimization problems."""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from numbers import Real

import numpy as np


def _objective_vector(value: object, name: str) -> np.ndarray:
    try:
        vector = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a numeric one-dimensional vector") from exc
    if vector.ndim != 1 or vector.size == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional vector")
    if not np.isfinite(vector).all():
        raise ValueError(f"{name} must contain only finite values")
    return vector


def _violation(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite non-negative number")
    result = float(value)
    if not np.isfinite(result) or result < 0:
        raise ValueError(f"{name} must be a finite non-negative number")
    return result


def _population(objectives: object, violations: object) -> tuple[np.ndarray, np.ndarray]:
    try:
        values = np.asarray(objectives, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("objectives must be a numeric matrix with shape (N, M)") from exc
    if values.ndim != 2 or values.shape[1] == 0:
        raise ValueError("objectives must have shape (N, M), with M >= 1")
    if not np.isfinite(values).all():
        bad_rows = np.flatnonzero(~np.isfinite(values).all(axis=1)).tolist()
        raise ValueError(f"objectives must contain only finite values; rows: {bad_rows}")

    try:
        violation_values = np.asarray(violations, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("violations must be a one-dimensional numeric array") from exc
    if violation_values.ndim != 1:
        raise ValueError("violations must be one-dimensional")
    if len(violation_values) != len(values):
        raise ValueError("objectives and violations must have the same length")
    if not np.isfinite(violation_values).all():
        raise ValueError("violations must contain only finite values")
    if np.any(violation_values < 0):
        raise ValueError("violations must be non-negative")
    return values, violation_values


def constrained_dominates(
    objectives_a: Sequence[float] | np.ndarray,
    violation_a: float,
    objectives_b: Sequence[float] | np.ndarray,
    violation_b: float,
) -> bool:
    """Return whether ``a`` CDP-dominates ``b`` for minimized objectives.

    Lower violation always wins. Objective Pareto dominance is considered only
    when both candidates are feasible (their violation is exactly zero).
    Equal positive violations therefore never dominate one another.
    """
    a = _objective_vector(objectives_a, "objectives_a")
    b = _objective_vector(objectives_b, "objectives_b")
    if len(a) != len(b):
        raise ValueError("objective vectors must have the same length")
    va = _violation(violation_a, "violation_a")
    vb = _violation(violation_b, "violation_b")

    if va < vb:
        return True
    if va > vb or va > 0:
        return False
    return bool(np.all(a <= b) and np.any(a < b))


def constrained_non_dominated_sort(
    objectives: Sequence[Sequence[float]] | np.ndarray,
    violations: Sequence[float] | np.ndarray,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Return CDP fronts and an int64 rank for each original population row."""
    values, violation_values = _population(objectives, violations)
    count = len(values)
    if count == 0:
        return [], np.empty(0, dtype=np.int64)

    dominated: list[list[int]] = [[] for _ in range(count)]
    dominator_count = np.zeros(count, dtype=np.int64)
    for i in range(count):
        for j in range(i + 1, count):
            i_dominates = constrained_dominates(
                values[i], violation_values[i], values[j], violation_values[j]
            )
            j_dominates = constrained_dominates(
                values[j], violation_values[j], values[i], violation_values[i]
            )
            if i_dominates:
                dominated[i].append(j)
                dominator_count[j] += 1
            elif j_dominates:
                dominated[j].append(i)
                dominator_count[i] += 1

    current = [i for i, n_dominators in enumerate(dominator_count) if n_dominators == 0]
    fronts: list[np.ndarray] = []
    ranks = np.full(count, -1, dtype=np.int64)
    rank = 0
    while current:
        front = np.asarray(current, dtype=np.int64)
        fronts.append(front)
        ranks[front] = rank
        next_front: list[int] = []
        for i in current:
            for j in dominated[i]:
                dominator_count[j] -= 1
                if dominator_count[j] == 0:
                    next_front.append(j)
        current = next_front
        rank += 1

    if np.any(ranks < 0):
        raise RuntimeError("constrained sorting failed to assign every candidate a rank")
    return fronts, ranks


def _constrained_fronts_ranks_and_crowding(
    objectives: Sequence[Sequence[float]] | np.ndarray,
    violations: Sequence[float] | np.ndarray,
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    fronts, ranks = constrained_non_dominated_sort(objectives, violations)
    crowding = crowding_distance_by_front(objectives, fronts)
    return fronts, ranks, crowding


def constrained_rank_and_crowding(
    objectives: Sequence[Sequence[float]] | np.ndarray,
    violations: Sequence[float] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return row-aligned constrained ranks and per-front crowding distances."""
    _, ranks, crowding = _constrained_fronts_ranks_and_crowding(objectives, violations)
    return ranks, crowding


def crowding_distance_by_front(
    objectives: Sequence[Sequence[float]] | np.ndarray,
    fronts: Iterable[Sequence[int] | np.ndarray],
) -> np.ndarray:
    """Calculate crowding within each front and return distances by row index.

    Every population row must appear in exactly one supplied front. All
    objective dimensions contribute independently; a zero-range dimension is
    skipped. All rows tied at a nonzero-range minimum or maximum are boundaries.
    """
    try:
        values = np.asarray(objectives, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("objectives must be a numeric matrix with shape (N, M)") from exc
    if values.ndim != 2 or values.shape[1] == 0:
        raise ValueError("objectives must have shape (N, M), with M >= 1")
    if not np.isfinite(values).all():
        raise ValueError("objectives must contain only finite values")

    try:
        front_values = list(fronts)
    except TypeError as exc:
        raise ValueError("fronts must be an iterable of index sequences") from exc

    distances = np.zeros(len(values), dtype=float)
    seen: set[int] = set()
    for front_number, raw_front in enumerate(front_values):
        front = np.asarray(raw_front)
        if front.ndim != 1:
            raise ValueError(f"front {front_number} must be one-dimensional")
        members: list[int] = []
        for item in front.tolist():
            if isinstance(item, (bool, np.bool_)) or not isinstance(item, (int, np.integer)):
                raise ValueError(f"front {front_number} indices must be integers")
            index = int(item)
            if index < 0 or index >= len(values):
                raise ValueError(f"front index {index} is out of range")
            if index in seen:
                raise ValueError(f"candidate index {index} occurs in more than one front")
            seen.add(index)
            members.append(index)

        if not members:
            continue
        for objective in range(values.shape[1]):
            ordered = sorted(members, key=lambda i: (values[i, objective], i))
            minimum = values[ordered[0], objective]
            maximum = values[ordered[-1], objective]
            objective_range = maximum - minimum
            if objective_range == 0:
                continue
            for index in ordered:
                if values[index, objective] == minimum or values[index, objective] == maximum:
                    distances[index] = np.inf
            for position in range(1, len(ordered) - 1):
                index = ordered[position]
                if not np.isinf(distances[index]):
                    distances[index] += (
                        values[ordered[position + 1], objective]
                        - values[ordered[position - 1], objective]
                    ) / objective_range

    if len(seen) != len(values):
        missing = sorted(set(range(len(values)))-seen)
        raise ValueError(f"fronts must cover every candidate exactly once; missing: {missing}")
    return distances


def constrained_tournament_select_many(
    ranks: Sequence[int] | np.ndarray,
    crowding: Sequence[float] | np.ndarray,
    n: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Select ``n`` winners by sampling distinct pairs with the supplied RNG."""
    rank_values = np.asarray(ranks)
    crowd_values = np.asarray(crowding, dtype=float)
    if rank_values.ndim != 1:
        raise ValueError("ranks must be one-dimensional")
    if crowd_values.ndim != 1:
        raise ValueError("crowding must be one-dimensional")
    if len(rank_values) != len(crowd_values):
        raise ValueError("ranks and crowding must have the same length")
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)):
        raise ValueError("n must be an integer")
    if n < 0:
        raise ValueError("n must be non-negative")
    if len(rank_values) < 2:
        raise ValueError("tournament selection requires at least two candidates")
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy.random.Generator")

    # Validate the values even for n == 0, when the pair loop does not run.
    if rank_values.dtype.kind not in "iu" or np.any(rank_values < 0):
        raise ValueError("ranks must contain non-negative integers")
    if np.isnan(crowd_values).any() or np.any(crowd_values < 0):
        raise ValueError("crowding must contain non-negative values or infinity")

    selected = np.empty(int(n), dtype=np.int64)
    for tournament in range(int(n)):
        pair = rng.choice(len(rank_values), size=2, replace=False)
        selected[tournament] = constrained_tournament_select(
            pair, rank_values, crowd_values, rng
        )
    return selected


def crowded_compare(rank_a: int, crowding_a: float, rank_b: int, crowding_b: float) -> int:
    """Compare two candidates: -1 prefers A, +1 prefers B, 0 is an exact tie."""
    for name, rank in (("rank_a", rank_a), ("rank_b", rank_b)):
        if isinstance(rank, (bool, np.bool_)) or not isinstance(rank, (int, np.integer)) or rank < 0:
            raise ValueError(f"{name} must be a non-negative integer")
    ca = _crowding_value(crowding_a, "crowding_a")
    cb = _crowding_value(crowding_b, "crowding_b")
    if rank_a < rank_b:
        return -1
    if rank_a > rank_b:
        return 1
    if ca > cb:
        return -1
    if ca < cb:
        return 1
    return 0


def _crowding_value(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a non-negative number or infinity")
    result = float(value)
    if np.isnan(result) or result < 0:
        raise ValueError(f"{name} must be a non-negative number or infinity")
    return result


def constrained_tournament_select(
    pair: Sequence[int] | np.ndarray,
    ranks: Sequence[int] | np.ndarray,
    crowding: Sequence[float] | np.ndarray,
    rng: np.random.Generator,
) -> int:
    """Select from an explicit pair of row indices using rank and crowding.

    The supplied RNG is used only for an exact rank-and-crowding tie. If both
    entries refer to the same row, that row wins without consuming randomness.
    """
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy.random.Generator")
    rank_values = np.asarray(ranks)
    crowd_values = np.asarray(crowding, dtype=float)
    if rank_values.ndim != 1 or crowd_values.ndim != 1:
        raise ValueError("ranks and crowding must be one-dimensional")
    if len(rank_values) != len(crowd_values):
        raise ValueError("ranks and crowding must have the same length")
    if rank_values.dtype.kind not in "iu" or np.any(rank_values < 0):
        raise ValueError("ranks must contain non-negative integers")
    if np.isnan(crowd_values).any() or np.any(crowd_values < 0):
        raise ValueError("crowding must contain non-negative values or infinity")
    pair_values = np.asarray(pair)
    if pair_values.shape != (2,):
        raise ValueError("pair must contain exactly two candidate indices")
    indices: list[int] = []
    for item in pair_values.tolist():
        if isinstance(item, (bool, np.bool_)) or not isinstance(item, (int, np.integer)):
            raise ValueError("candidate indices must be integers")
        index = int(item)
        if index < 0 or index >= len(rank_values):
            raise ValueError(f"candidate index {index} is out of range")
        indices.append(index)
    first, second = indices
    if first == second:
        return first
    comparison = crowded_compare(
        int(rank_values[first]), crowd_values[first],
        int(rank_values[second]), crowd_values[second],
    )
    if comparison < 0:
        return first
    if comparison > 0:
        return second
    return indices[int(rng.integers(2))]
