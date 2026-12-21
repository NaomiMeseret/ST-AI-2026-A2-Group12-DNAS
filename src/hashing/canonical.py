"""Canonical form, hash and representative of a NAS-Bench-201 cell (task A1).

Cell: 4 nodes (0 input, 1 and 2 intermediate, 3 output), 6 edges in the fixed
order 0->1, 0->2, 1->2, 0->3, 1->3, 2->3. Codes: 0 none, 1 skip_connect,
2 conv1x1, 3 conv3x3, 4 avg_pool3x3. Operations label EDGES, not nodes.

Rules (docs/hashing.md):
 1. The five labels stay distinct. An edge labelled none (0) is removed.
    skip_connect is an ordinary label (never contracted away).
 2. Pruning: an intermediate node is dead if it has no path from node 0 or no
    path to node 3 in the graph left after rule 1. A dead node and its edges
    are removed. (One pass is enough on a DAG; the loop is a safeguard.)
 3. Nodes 0 and 3 keep their identity and are never pruned or swapped.
 4. Surviving intermediate nodes may be relabelled by any permutation that
    keeps every edge pointing forward. If edge 1->2 survives the order is
    fixed. Otherwise the survivors are interchangeable (one survivor becomes
    node 1). The canonical form is the lexicographically smallest edge list.
 5. If node 3 is unreachable from node 0 the cell is in one constant class.
 6. Same class means same graph, NOT the same benchmark record.

No function here draws a random number.
"""
from __future__ import annotations

import hashlib
from functools import lru_cache
from itertools import product

from src.representation.encoding import as_arch

EDGES = ((0, 1), (0, 2), (1, 2), (0, 3), (1, 3), (2, 3))
NO_PATH_FORM = ("no-path",)           # constant canonical form of the no-path class


def _check(x) -> tuple[int, ...]:
    try:
        return as_arch(x)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"not a valid encoding: {x!r}") from exc


def canonical_form(x) -> tuple:
    """Hashable canonical form: a sorted tuple of (u, v, label), or NO_PATH_FORM."""
    x = _check(x)
    edges = [(u, v, c) for (u, v), c in zip(EDGES, x) if c != 0]          # rule 1
    alive = {0, 3, 1, 2}
    while True:                                                           # rule 2
        from_0, changed = {0}, True
        while changed:                                                    # forward reachability
            changed = False
            for u, v, _ in edges:
                if u in from_0 and v not in from_0 and u in alive and v in alive:
                    from_0.add(v)
                    changed = True
        to_3, changed = {3}, True
        while changed:                                                    # backward reachability
            changed = False
            for u, v, _ in edges:
                if v in to_3 and u not in to_3 and u in alive and v in alive:
                    to_3.add(u)
                    changed = True
        dead = {n for n in (1, 2) if n in alive and not (n in from_0 and n in to_3)}
        if not dead:
            break
        alive -= dead
    if 3 not in from_0:                                                   # rule 5
        return NO_PATH_FORM
    edges = [(u, v, c) for u, v, c in edges if u in alive and v in alive]
    survivors = [n for n in (1, 2) if n in alive]
    if len(survivors) == 2 and any((u, v) == (1, 2) for u, v, _ in edges):
        mappings = [{1: 1, 2: 2}]                                         # order fixed (rule 4)
    elif len(survivors) == 2:
        mappings = [{1: 1, 2: 2}, {1: 2, 2: 1}]                           # interchangeable
    elif len(survivors) == 1:
        mappings = [{survivors[0]: 1}]                                    # single survivor -> node 1
    else:
        mappings = [{}]
    best = None
    for m in mappings:
        form = tuple(sorted((m.get(u, u), m.get(v, v), c) for u, v, c in edges))
        if best is None or form < best:
            best = form
    return best


def canonical_hash(x) -> str:
    """Deterministic 16-hex-digit digest of the canonical form."""
    return hashlib.sha256(repr(canonical_form(x)).encode()).hexdigest()[:16]


@lru_cache(maxsize=1)
def _class_table() -> dict[tuple, tuple[int, ...]]:
    """canonical form -> smallest encoding (lexicographic) in that class."""
    table: dict[tuple, tuple[int, ...]] = {}
    for x in product(range(5), repeat=6):                                 # increasing lexicographic order
        table.setdefault(canonical_form(x), x)
    return table


def canonical_representative(x) -> tuple[int, ...]:
    """Smallest encoding in the class of x; independent of search order."""
    return _class_table()[canonical_form(x)]


def class_count() -> int:
    return len(_class_table())
