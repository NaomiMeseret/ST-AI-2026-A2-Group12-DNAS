"""DARTS cell encoding used for NAS-Bench-301 (task A.2).

An architecture is a flat tuple of 32 integers: two cells (0 = normal, 1 = reduction),
four intermediate nodes per cell, and per node four genes

    (input_a, op_a, input_b, op_b)        with input_a < input_b

Cell states are numbered 0 and 1 (the outputs of the two previous cells) and 2..5 (the
four intermediate nodes). Node n (n = 0..3) is state n + 2 and may read states 0..n+1.
Gene index = cell * 16 + node * 4 + position.

Operation codes (the NAS-Bench-301 / DARTS primitive set, `none` excluded):
    0 max_pool_3x3   1 avg_pool_3x3   2 skip_connect   3 sep_conv_3x3
    4 sep_conv_5x5   5 dil_conv_3x3   6 dil_conv_5x5

Normal form: the two inputs of a node are stored in increasing order and must differ.
This is a storage convention, NOT an equivalence claim about the surrogate. Two
encodings are the same architecture here iff they are the same tuple (see docs).
"""
from __future__ import annotations

from typing import Any, Iterable

import numpy as np

N_CELLS = 2
N_NODES = 4
GENES_PER_NODE = 4
GENES_PER_CELL = N_NODES * GENES_PER_NODE      # 16
N_GENES = N_CELLS * GENES_PER_CELL             # 32
N_OPS = 7
OPS = (
    "max_pool_3x3",
    "avg_pool_3x3",
    "skip_connect",
    "sep_conv_3x3",
    "sep_conv_5x5",
    "dil_conv_3x3",
    "dil_conv_5x5",
)
CELL_NAMES = ("normal", "reduce")
CONCAT = (2, 3, 4, 5)

Arch = tuple  # tuple of 32 ints


def n_inputs(node: int) -> int:
    """Number of states node `node` (0..3) may read: states 0 .. node+1."""
    return node + 2


def space_size() -> int:
    """Exact number of valid encodings: (prod_n C(n+2,2) * 7^8)^2 ~ 1.08e18."""
    per_cell = 1
    for node in range(N_NODES):
        k = n_inputs(node)
        per_cell *= k * (k - 1) // 2
    per_cell *= N_OPS ** (2 * N_NODES)
    return per_cell ** N_CELLS


SPACE_SIZE = space_size()


def _is_int(v: Any) -> bool:
    return isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_))


def node_slice(cell: int, node: int) -> slice:
    start = cell * GENES_PER_CELL + node * GENES_PER_NODE
    return slice(start, start + GENES_PER_NODE)


def as_arch(x: Iterable[int]) -> Arch:
    """Hashable tuple of Python ints. Raises ValueError if x is not valid."""
    from .validity import is_valid
    if not is_valid(x):
        raise ValueError(f"invalid NAS-Bench-301 architecture: {x!r}")
    return tuple(int(v) for v in x)
