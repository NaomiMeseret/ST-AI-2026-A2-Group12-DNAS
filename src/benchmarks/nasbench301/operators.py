"""Initialisation, mutation, crossover and repair for the DARTS encoding (task C, NB301 part).

All operators return valid encodings by construction (or `repair` makes them valid).
Random draws use the numpy Generator that is passed in (the caller picks the stream:
init / variation / repair, as in the NB201 code).
"""
from __future__ import annotations

import numpy as np

from .encoding import (
    GENES_PER_CELL, GENES_PER_NODE, N_CELLS, N_GENES, N_NODES, N_OPS, Arch, n_inputs, node_slice,
)
from .validity import is_valid

N_BLOCKS = N_CELLS * N_NODES   # 8 node blocks


def _random_block(node: int, rng: np.random.Generator) -> tuple[int, int, int, int]:
    k = n_inputs(node)
    a, b = sorted(int(v) for v in rng.choice(k, size=2, replace=False))
    return a, int(rng.integers(N_OPS)), b, int(rng.integers(N_OPS))


def random_architecture(rng: np.random.Generator) -> Arch:
    genes: list[int] = []
    for _cell in range(N_CELLS):
        for node in range(N_NODES):
            genes.extend(_random_block(node, rng))
    return tuple(genes)


def initial_population(rng: np.random.Generator, n: int = 40) -> np.ndarray:
    """n DISTINCT random encodings, shape (n, 32). Uses the init stream only."""
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("n must be a positive integer")
    seen: dict[Arch, None] = {}
    while len(seen) < n:                    # collision probability ~ n^2 / 2e18: loop ends at once
        seen.setdefault(random_architecture(rng), None)
    return np.array(list(seen), dtype=np.int64)


def mutate(x, rng: np.random.Generator, pm: float = 1 / N_BLOCKS, enabled: bool = True) -> Arch:
    """Node-block mutation. Each of the 8 node blocks is selected with probability `pm`
    (default 1/8, one block per child on average). A selected block changes ONE of:
        an operation (probability 1/2): the new op differs from the old one;
        its input pair (probability 1/2): the new pair differs from the old one.
    Node 0 of each cell has only one possible input pair, so it always changes an operation.
    enabled=False returns x unchanged and draws no random numbers.
    """
    if not enabled:
        return x
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy.random.Generator")
    if not 0.0 <= pm <= 1.0:
        raise ValueError("pm must be in [0, 1]")
    if not is_valid(x):
        raise ValueError(f"invalid architecture: {x!r}")
    genes = [int(v) for v in x]
    selected = rng.random(N_BLOCKS) < pm
    for block in np.flatnonzero(selected):
        cell, node = divmod(int(block), N_NODES)
        s = node_slice(cell, node)
        a, op_a, b, op_b = genes[s]
        k = n_inputs(node)
        # node 0 has a single input pair (0, 1), so it can only change an operation
        can_rewire = k > 2
        if rng.random() < 0.5 or not can_rewire:                 # change one operation
            which = int(rng.integers(2))
            old = (op_a, op_b)[which]
            new = int(rng.integers(N_OPS - 1))
            new += new >= old
            if which == 0:
                op_a = new
            else:
                op_b = new
        else:                                                    # change the input pair
            pairs = [(i, j) for i in range(k) for j in range(i + 1, k) if (i, j) != (a, b)]
            a, b = pairs[int(rng.integers(len(pairs)))]
        genes[s] = [a, op_a, b, op_b]
    return tuple(genes)


def crossover(p1, p2, rng: np.random.Generator, pc: float = 0.9) -> tuple[Arch, Arch]:
    """Uniform crossover over the 8 node blocks (a block is never split, so children are
    valid). With probability pc swap each block with probability 0.5; otherwise copy.
    Draws: one uniform for pc, then (only if crossover happens) eight for the mask."""
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy.random.Generator")
    if not 0.0 <= pc <= 1.0:
        raise ValueError("pc must be in [0, 1]")
    for p in (p1, p2):
        if not is_valid(p):
            raise ValueError(f"invalid parent: {p!r}")
    a, b = tuple(int(v) for v in p1), tuple(int(v) for v in p2)
    if rng.random() >= pc:
        return a, b
    swap = rng.random(N_BLOCKS) < 0.5
    c1, c2 = list(a), list(b)
    for block in np.flatnonzero(swap):
        cell, node = divmod(int(block), N_NODES)
        s = node_slice(cell, node)
        c1[s], c2[s] = b[s], a[s]
    return tuple(c1), tuple(c2)


def repair(x, rng: np.random.Generator) -> Arch | None:
    """Make a malformed 32-vector valid, or return None if it cannot be read.

    Per node: round float genes, clip ops to 0..6, clip inputs to the node's range, sort
    the pair, and if the two inputs are equal move the second to a random other state.
    A vector that is not a tuple/list/1-D array of 32 finite numbers is not repairable.
    A valid vector is returned unchanged and no random number is drawn.
    """
    if is_valid(x):
        return tuple(int(v) for v in x)
    if not isinstance(x, (tuple, list, np.ndarray)) or (isinstance(x, np.ndarray) and x.ndim != 1):
        return None
    items = list(x)
    if len(items) != N_GENES:
        return None
    nums = []
    for v in items:
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer, float, np.floating)):
            return None
        if isinstance(v, (float, np.floating)) and not np.isfinite(v):
            return None
        nums.append(int(round(float(v))))
    out: list[int] = []
    for cell in range(N_CELLS):
        for node in range(N_NODES):
            base = cell * GENES_PER_CELL + node * GENES_PER_NODE
            a, op_a, b, op_b = nums[base:base + GENES_PER_NODE]
            k = n_inputs(node)
            a, b = sorted((min(max(a, 0), k - 1), min(max(b, 0), k - 1)))
            if a == b:
                others = [i for i in range(k) if i != a]
                b = others[int(rng.integers(len(others)))]
                a, b = sorted((a, b))
            out.extend((a, min(max(op_a, 0), N_OPS - 1), b, min(max(op_b, 0), N_OPS - 1)))
    return tuple(out)
