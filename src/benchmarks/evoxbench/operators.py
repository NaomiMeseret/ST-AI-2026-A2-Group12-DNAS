"""Valid-by-construction operators for five NATS-size choice indices."""
from __future__ import annotations

import numpy as np

from .config import N_GENES
from .encoding import Arch, SPACE_SIZE, as_arch, from_index
from .validity import is_valid

N_CHOICES = 8


def random_architecture(rng: np.random.Generator) -> Arch:
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy.random.Generator")
    return tuple(int(v) for v in rng.integers(N_CHOICES, size=N_GENES))  # type: ignore[return-value]


def initial_population(rng: np.random.Generator, n: int = 40) -> np.ndarray:
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy.random.Generator")
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or not 1 <= n <= SPACE_SIZE:
        raise ValueError(f"n must be an integer in 1..{SPACE_SIZE}")
    indices = rng.choice(SPACE_SIZE, size=int(n), replace=False)
    return np.asarray([from_index(int(i)) for i in indices], dtype=np.int64)


def mutate(x, rng: np.random.Generator, pm: float = 1 / N_GENES, enabled: bool = True) -> Arch:
    if not enabled:
        return x
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy.random.Generator")
    if not 0.0 <= pm <= 1.0:
        raise ValueError("pm must be in [0, 1]")
    arch = as_arch(x)
    genes = list(arch)
    for i in np.flatnonzero(rng.random(N_GENES) < pm):
        old = genes[int(i)]
        new = int(rng.integers(N_CHOICES - 1))
        genes[int(i)] = new + (new >= old)
    return tuple(genes)  # type: ignore[return-value]


def crossover(p1, p2, rng: np.random.Generator, pc: float = 0.9) -> tuple[Arch, Arch]:
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy.random.Generator")
    if not 0.0 <= pc <= 1.0:
        raise ValueError("pc must be in [0, 1]")
    a, b = as_arch(p1), as_arch(p2)
    if rng.random() >= pc:
        return a, b
    swap = rng.random(N_GENES) < 0.5
    c1 = tuple(b[i] if swap[i] else a[i] for i in range(N_GENES))
    c2 = tuple(a[i] if swap[i] else b[i] for i in range(N_GENES))
    return c1, c2  # type: ignore[return-value]


def repair(x, rng: np.random.Generator) -> Arch | None:
    if is_valid(x):
        return tuple(int(v) for v in x)  # type: ignore[return-value]
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy.random.Generator")
    if not isinstance(x, (tuple, list, np.ndarray)) or (isinstance(x, np.ndarray) and x.ndim != 1):
        return None
    if len(x) != N_GENES:
        return None
    values = []
    for value in x:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer, float, np.floating)):
            return None
        if isinstance(value, (float, np.floating)) and not np.isfinite(value):
            return None
        values.append(min(max(int(round(float(value))), 0), N_CHOICES - 1))
    return tuple(values)  # type: ignore[return-value]
