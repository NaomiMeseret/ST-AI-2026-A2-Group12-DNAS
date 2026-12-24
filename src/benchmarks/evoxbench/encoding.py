"""Internal categorical encoding for the five NATS size decisions.

Each internal gene is the ordinal index of one of the eight published channel
choices. [verify] the EvoXBench v1.0.5 problem accepts channel widths; the package
adapter converts indices to widths at the boundary.
"""
from __future__ import annotations

from typing import Any, Iterable

import numpy as np

from .config import ARCH_CHOICES, N_GENES

N_CHOICES = len(ARCH_CHOICES)
SPACE_SIZE = N_CHOICES ** N_GENES
Arch = tuple[int, int, int, int, int]


def _is_int(value: Any) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


def is_integer_sequence(x: Any) -> bool:
    return (isinstance(x, (tuple, list, np.ndarray))
            and not (isinstance(x, np.ndarray) and x.ndim != 1)
            and len(x) == N_GENES and all(_is_int(v) for v in x))


def as_arch(x: Iterable[int]) -> Arch:
    from .validity import is_valid
    if not is_valid(x):
        raise ValueError(f"invalid EvoXBench NATS-size encoding: {x!r}")
    return tuple(int(v) for v in x)  # type: ignore[return-value]


def to_index(x: Iterable[int]) -> int:
    index = 0
    for gene in as_arch(x):
        index = index * N_CHOICES + gene
    return index


def from_index(index: int) -> Arch:
    if isinstance(index, (bool, np.bool_)) or not isinstance(index, (int, np.integer)):
        raise ValueError("index must be an integer")
    rest = int(index)
    if not 0 <= rest < SPACE_SIZE:
        raise ValueError(f"index must be in 0..{SPACE_SIZE - 1}")
    genes = [0] * N_GENES
    for i in range(N_GENES - 1, -1, -1):
        rest, genes[i] = divmod(rest, N_CHOICES)
    return tuple(genes)  # type: ignore[return-value]
