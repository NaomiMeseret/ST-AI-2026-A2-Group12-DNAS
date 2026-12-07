"""Random-reset mutation with the mutation-off switch """
from __future__ import annotations

import numpy as np

from ..representation import N_EDGES, N_OPS, Arch, as_arch


def mutate(x, rng: np.random.Generator, pm: float = 1 / 6, enabled: bool = True) -> Arch:
    """Random reset: each position is selected with probability `pm`; a selected
    position gets a code drawn uniformly from the OTHER four codes, so the
    expected number of changed positions is N_EDGES * pm (= 1 for pm = 1/6).

    enabled=False returns `x` unchanged and draws NO random numbers. This is the
    mutation-off switch; it changes nothing else.
    Random draws when enabled: six uniforms for the selection mask, then one
    integer per selected position.
    """
    if not enabled:
        return x
    if not isinstance(rng, np.random.Generator):
        raise TypeError(f"rng must be a numpy.random.Generator, got {type(rng).__name__}")
    if not 0.0 <= pm <= 1.0:
        raise ValueError(f"pm must be in [0, 1], got {pm!r}")
    arch = list(as_arch(x))
    selected = rng.random(N_EDGES) < pm
    for i in np.flatnonzero(selected):
        new = int(rng.integers(0, N_OPS - 1))  # 0..3
        if new >= arch[i]:
            new += 1 
        arch[i] = new
    return tuple(arch)