"""Structural checks and pruning for NAS-Bench-101."""
import numpy as np

from .encoding import Graph, OPS, encode


def validate(graph):
    if not isinstance(graph, Graph):
        raise ValueError("expected a Graph")
    n = len(graph.ops)
    if not 2 <= n <= 7 or len(graph.matrix) != n or any(len(r) != n for r in graph.matrix):
        raise ValueError("expected a square matrix with 2 to 7 vertices")
    a = np.asarray(graph.matrix)
    if not np.isin(a, [0, 1]).all() or np.tril(a).any():
        raise ValueError("adjacency must be binary and strictly upper triangular")
    if graph.ops[0] != "input" or graph.ops[-1] != "output" or any(op not in OPS for op in graph.ops[1:-1]):
        raise ValueError("invalid vertex operations")
    forward, backward = {0}, {n - 1}
    for i in range(n):
        if i in forward:
            forward.update(j for j in range(i + 1, n) if a[i, j])
    for j in reversed(range(n)):
        if j in backward:
            backward.update(i for i in range(j) if a[i, j])
    if n - 1 not in forward:
        raise ValueError("no input-to-output path")
    keep = sorted(forward & backward)
    if int(a[np.ix_(keep, keep)].sum()) > 9:
        raise ValueError("NAS-Bench-101 allows at most 9 edges after pruning")
    return keep


def prune(graph):
    keep = validate(graph)
    a = np.asarray(graph.matrix, dtype=np.int8)
    return encode(a[np.ix_(keep, keep)], [graph.ops[i] for i in keep])


def is_valid(graph):
    try:
        validate(graph)
        return True
    except (ValueError, TypeError):
        return False
