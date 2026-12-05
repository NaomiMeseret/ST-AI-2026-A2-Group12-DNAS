"""Uniform categorical crossover"""
from __future__ import annotations

import numpy as np

from ..representation import N_EDGES, Arch, as_arch


def crossover(p1, p2, rng: np.random.Generator, pc: float = 0.9) -> tuple[Arch, Arch]:
    """With probability `pc`, swap each of the 6 positions between the two
    parents with probability 0.5; otherwise return copies of the parents.

    Random draws (variation stream): one uniform for the pc decision, then,
    only if crossover happens, six uniforms for the swap mask.
    Children are always valid Arch tuples because values are only exchanged.
    """
    if not isinstance(rng, np.random.Generator):
        raise TypeError(f"rng must be a numpy.random.Generator, got {type(rng).__name__}")
    if not 0.0 <= pc <= 1.0:
        raise ValueError(f"pc must be in [0, 1], got {pc!r}")
    a, b = as_arch(p1), as_arch(p2)  # raises ValueError for invalid parents
    if rng.random() >= pc:
        return a, b
    swap = rng.random(N_EDGES) < 0.5
    c1 = tuple(b[i] if swap[i] else a[i] for i in range(N_EDGES))
    c2 = tuple(a[i] if swap[i] else b[i] for i in range(N_EDGES))
    return c1, c2