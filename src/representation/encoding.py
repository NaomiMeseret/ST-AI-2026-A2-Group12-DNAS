"""Architecture encoding for NAS-Bench-201

An architecture is a tuple of six ints, each in {0, 1, 2, 3, 4}, one per edge
of the NAS-Bench-201 cell, in the benchmark edge order
"""
from __future__ import annotations

import hashlib
from typing import Any, Iterable

import numpy as np

N_EDGES = 6
N_OPS = 5
SPACE_SIZE = N_OPS ** N_EDGES  # 15625

# Coordinate i (0-based) is the operation on this directed edge
EDGE_ORDER = ((0, 1), (0, 2), (1, 2), (0, 3), (1, 3), (2, 3))

# Operation codes 
OP_LABELS = (
    "zero / no connection",  # 0
    "skip connection",       # 1
    "1x1 convolution",       # 2
    "3x3 convolution",       # 3
    "3x3 average pooling",   # 4
)

Arch = tuple  # tuple of six ints


def is_valid(x: Any) -> bool:
    """True iff x holds exactly six integers in {0..4}"""
    if not isinstance(x, (tuple, list, np.ndarray)):
        return False
    if isinstance(x, np.ndarray) and x.ndim != 1:
        return False
    try:
        if len(x) != N_EDGES:
            return False
    except TypeError:
        return False
    for v in x:
        if isinstance(v, (bool, np.bool_)):
            return False
        if not isinstance(v, (int, np.integer)):
            return False
        if not 0 <= int(v) < N_OPS:
            return False
    return True


def as_arch(x: Iterable[int]) -> Arch:
    """Convert a valid row or list to a hashable Arch tuple of Python ints."""
    if not is_valid(x):
        raise ValueError(f"invalid architecture: {x!r}")
    return tuple(int(v) for v in x)


def to_index(x: Iterable[int]) -> int:
    """Base-5 index in 0..15624. x1 is the most significant digit."""
    arch = as_arch(x)
    index = 0
    for v in arch:
        index = index * N_OPS + v
    return index


def from_index(i: int) -> Arch:
    """Inverse of to_index."""
    if isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer)):
        raise ValueError(f"index must be an integer, got {i!r}")
    i = int(i)
    if not 0 <= i < SPACE_SIZE:
        raise ValueError(f"index out of range 0..{SPACE_SIZE - 1}: {i}")
    digits = []
    for _ in range(N_EDGES):
        i, d = divmod(i, N_OPS)
        digits.append(d)
    return tuple(reversed(digits))


def indices_to_population(indices: Iterable[int]) -> np.ndarray:
    """Array of indices -> population array of shape (N, 6), dtype int64."""
    idx = np.asarray(list(indices), dtype=np.int64)
    if idx.ndim != 1:
        raise ValueError("indices must be one-dimensional")
    if idx.size and (idx.min() < 0 or idx.max() >= SPACE_SIZE):
        raise ValueError(f"index out of range 0..{SPACE_SIZE - 1}")
    pop = np.empty((idx.size, N_EDGES), dtype=np.int64)
    rest = idx.copy()
    for col in range(N_EDGES - 1, -1, -1):
        pop[:, col] = rest % N_OPS
        rest //= N_OPS
    return pop


def population_to_indices(pop: np.ndarray) -> np.ndarray:
    """Population array (N, 6) -> array of N indices."""
    pop = np.asarray(pop)
    if pop.ndim != 2 or pop.shape[1] != N_EDGES:
        raise ValueError(f"population must have shape (N, {N_EDGES})")
    if pop.size and (pop.min() < 0 or pop.max() >= N_OPS):
        raise ValueError("population contains codes outside 0..4")
    index = np.zeros(pop.shape[0], dtype=np.int64)
    for col in range(N_EDGES):
        index = index * N_OPS + pop[:, col].astype(np.int64)
    return index


def population_hash(pop: np.ndarray) -> str:
    """SHA-256 of the sorted list of indices (order independent).

    Stored in the run log header so that the main run and the mutation-off
    run of the same seed can be checked for identical initial populations.
    """
    idx = np.sort(population_to_indices(pop))
    return hashlib.sha256(",".join(str(int(i)) for i in idx).encode()).hexdigest()
