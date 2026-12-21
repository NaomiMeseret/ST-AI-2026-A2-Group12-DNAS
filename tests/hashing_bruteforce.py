"""Independent brute-force classifier used only to check src/hashing (task A1).

Different code path from src/hashing/canonical.py:
  * pruning by ENUMERATING every simple path 0 -> 3 and keeping the union of
    their edges (the fast code uses reachability sets);
  * relabelling by trying EVERY permutation of the two intermediate nodes and
    keeping those that leave all edges pointing forward (the fast code applies
    the rules directly).
"""
from itertools import permutations, product

EDGES = ((0, 1), (0, 2), (1, 2), (0, 3), (1, 3), (2, 3))
NO_PATH = "no-path"


def path_edges(x):
    """Set of (u, v, label) lying on at least one 0 -> 3 path, or None if no path."""
    labelled = {e: c for e, c in zip(EDGES, x) if c != 0}
    found = set()

    def dfs(node, used):
        if node == 3:
            found.update(used)
            return True
        ok = False
        for (u, v), c in labelled.items():
            if u == node and dfs(v, used + [(u, v, c)]):
                ok = True
        return ok

    return found if dfs(0, []) else None


def brute_key(x):
    edges = path_edges(x)
    if edges is None:
        return NO_PATH
    best = None
    for p in permutations((1, 2)):
        relabel = {0: 0, 3: 3, 1: p[0], 2: p[1]}
        moved = [(relabel[u], relabel[v], c) for u, v, c in edges]
        if any(u >= v for u, v, _ in moved):          # an edge would point backward
            continue
        key = tuple(sorted(moved))
        if best is None or key < best:
            best = key
    return best


def brute_partition():
    """encoding -> brute-force key for all 15,625 encodings."""
    return {x: brute_key(x) for x in product(range(5), repeat=6)}
