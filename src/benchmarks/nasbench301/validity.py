"""Validity of a NAS-Bench-301 (DARTS) encoding (task A.5).

Valid = 32 integers; for every cell and node: both inputs in 0..node+1, input_a <
input_b (distinct, normal form), both operations in 0..6.

Every valid DARTS cell is a connected DAG whose four intermediate nodes all feed the
output concat, so there is NO "disconnected" class as in NAS-Bench-201: connectivity
repair is not needed and `n_infeasible` stays 0 for this benchmark.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .encoding import (
    GENES_PER_CELL, GENES_PER_NODE, N_CELLS, N_GENES, N_NODES, N_OPS, _is_int, n_inputs,
)


def validity_errors(x: Any) -> list[str]:
    """Human-readable reasons why x is invalid (empty list = valid)."""
    if not isinstance(x, (tuple, list, np.ndarray)):
        return [f"must be a tuple, list or 1-D array, got {type(x).__name__}"]
    if isinstance(x, np.ndarray) and x.ndim != 1:
        return ["array must be one-dimensional"]
    try:
        n = len(x)
    except TypeError:
        return ["has no length"]
    if n != N_GENES:
        return [f"length must be {N_GENES}, got {n}"]
    if not all(_is_int(v) for v in x):
        return ["all genes must be integers (bool and float are rejected)"]
    errors = []
    for cell in range(N_CELLS):
        for node in range(N_NODES):
            base = cell * GENES_PER_CELL + node * GENES_PER_NODE
            a, op_a, b, op_b = (int(v) for v in x[base:base + GENES_PER_NODE])
            k = n_inputs(node)
            where = f"cell {cell} node {node}"
            if not (0 <= a < k and 0 <= b < k):
                errors.append(f"{where}: inputs ({a}, {b}) outside 0..{k - 1}")
            elif not a < b:
                errors.append(f"{where}: inputs must satisfy input_a < input_b, got ({a}, {b})")
            if not (0 <= op_a < N_OPS and 0 <= op_b < N_OPS):
                errors.append(f"{where}: ops ({op_a}, {op_b}) outside 0..{N_OPS - 1}")
    return errors


def is_valid(x: Any) -> bool:
    return not validity_errors(x)
