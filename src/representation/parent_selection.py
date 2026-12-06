"""Binary tournament parent selection for NSGA-II."""
from __future__ import annotations

import numpy as np


def tournament_select(
    rank: np.ndarray,
    crowd: np.ndarray,
    n: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Select parent indices by binary tournament.

    Each tournament samples two distinct candidates. Lower rank wins, then
    higher crowding distance; exact ties are resolved with ``rng``.
    Candidates may be selected again in later tournaments.
    """
    rank = np.asarray(rank)
    crowd = np.asarray(crowd)

    if rank.ndim != 1:
        raise ValueError("rank must be one-dimensional")
    if crowd.ndim != 1:
        raise ValueError("crowd must be one-dimensional")
    if len(rank) != len(crowd):
        raise ValueError("rank and crowd must have the same length")
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)):
        raise ValueError("n must be an integer")
    if n < 0:
        raise ValueError("n must be non-negative")
    if len(rank) < 2:
        raise ValueError("tournament selection requires at least two candidates")
    if not isinstance(rng, np.random.Generator):
        raise TypeError(f"rng must be a numpy.random.Generator, got {type(rng).__name__}")

    n = int(n)
    selected = np.empty(n, dtype=np.int64)
    for tournament in range(n):
        pair = rng.choice(len(rank), size=2, replace=False)
        first, second = int(pair[0]), int(pair[1])

        if rank[first] < rank[second]:
            winner = first
        elif rank[second] < rank[first]:
            winner = second
        elif crowd[first] > crowd[second]:
            winner = first
        elif crowd[second] > crowd[first]:
            winner = second
        else:
            winner = int(pair[rng.integers(2)])

        selected[tournament] = winner

    return selected
