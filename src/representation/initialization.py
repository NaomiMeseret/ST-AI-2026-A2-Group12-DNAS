"""Random streams and initial population"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .encoding import SPACE_SIZE, indices_to_population


@dataclass(frozen=True)
class Rngs:
    """Independent random streams derived from one run seed.

    init       used ONLY to draw the initial population.
    variation  used by crossover and mutation (and by Random Search to draw
               its architectures after the shared initial population).
    selection  used by tournament tie-breaks (and by REA's tournament sample).
    repair     used ONLY by the connectivity repair. Because it is its own
               stream, switching repair on or off never shifts the other three.
    """

    init: np.random.Generator
    variation: np.random.Generator
    selection: np.random.Generator
    repair: np.random.Generator | None = None


def make_rngs(seed: int) -> Rngs:
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}")
    # spawn(4) leaves the first three children identical to spawn(3), so the
    # init / variation / selection streams are unchanged by the repair stream.
    init_ss, var_ss, sel_ss, rep_ss = np.random.SeedSequence(int(seed)).spawn(4)
    return Rngs(
        init=np.random.default_rng(init_ss),
        variation=np.random.default_rng(var_ss),
        selection=np.random.default_rng(sel_ss),
        repair=np.random.default_rng(rep_ss),
    )


def initial_population(rng: np.random.Generator, n: int = 40) -> np.ndarray:
    """n distinct encodings sampled uniformly without replacement.

    Takes the INIT stream only. Because the mutation switch never touches
    this stream, a main run and a mutation-off run with the same seed start
    from the identical population.
    """
    if not isinstance(n, (int, np.integer)) or isinstance(n, (bool, np.bool_)):
        raise ValueError("n must be an integer")
    if not 1 <= n <= SPACE_SIZE:
        raise ValueError(f"n must be between 1 and {SPACE_SIZE}")
    indices = rng.choice(SPACE_SIZE, size=int(n), replace=False)
    return indices_to_population(indices)
