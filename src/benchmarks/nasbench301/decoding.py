"""Encoding <-> DARTS genotype (task A.2).

The genotype has the layout the official `nasbench301` package expects:
    Genotype(normal=[(op_name, input), ...8 items], normal_concat=[2,3,4,5],
             reduce=[...],                          reduce_concat=[2,3,4,5])
Items are listed node by node, the two (op, input) pairs of a node in storage order.
`nasbench301` is not imported here, so this module has no heavy dependency.
"""
from __future__ import annotations

from collections import namedtuple

from .encoding import (
    CONCAT, GENES_PER_CELL, N_CELLS, N_GENES, N_NODES, N_OPS, OPS, as_arch, node_slice,
)
from .validity import validity_errors

Genotype = namedtuple("Genotype", "normal normal_concat reduce reduce_concat")


def decode(x) -> Genotype:
    """Valid encoding -> genotype."""
    arch = as_arch(x)
    cells = []
    for cell in range(N_CELLS):
        pairs = []
        for node in range(N_NODES):
            a, op_a, b, op_b = arch[node_slice(cell, node)]
            pairs.append((OPS[op_a], a))
            pairs.append((OPS[op_b], b))
        cells.append(pairs)
    return Genotype(cells[0], list(CONCAT), cells[1], list(CONCAT))


def encode(genotype) -> tuple:
    """Genotype -> encoding in normal form (the two inputs of a node are sorted).

    Raises ValueError for a genotype outside the DARTS space: wrong item count, unknown
    op, input out of range, repeated input on one node, or a concat other than 2..5.
    """
    if list(genotype.normal_concat) != list(CONCAT) or list(genotype.reduce_concat) != list(CONCAT):
        raise ValueError("concat must be [2, 3, 4, 5]")
    genes: list[int] = []
    for cell in (genotype.normal, genotype.reduce):
        if len(cell) != 2 * N_NODES:
            raise ValueError(f"a cell needs {2 * N_NODES} (op, input) items, got {len(cell)}")
        for node in range(N_NODES):
            pair = []
            for op_name, inp in cell[2 * node: 2 * node + 2]:
                if op_name not in OPS:
                    raise ValueError(f"unknown operation {op_name!r}")
                pair.append((int(inp), OPS.index(op_name)))
                pair.sort()
            (a, op_a), (b, op_b) = pair
            genes.extend((a, op_a, b, op_b))
    arch = tuple(genes)
    errors = validity_errors(arch)
    if errors:
        raise ValueError("genotype is outside the DARTS space: " + "; ".join(errors))
    assert len(arch) == N_GENES and GENES_PER_CELL * N_CELLS == N_GENES and N_OPS == len(OPS)
    return arch
