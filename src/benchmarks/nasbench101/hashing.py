"""Exact graph isomorphism key after official-style pruning.

The official API uses its own hash_spec for lookup. This key uses a complete
canonical form, avoiding dependence on TensorFlow and hash refinement collisions.
"""
from itertools import permutations
from hashlib import sha256
import json

from .validity import prune


def canonical_form(graph):
    """Return the lexicographically minimal pruned graph representation.

    The returned pair contains operation labels and the flattened adjacency
    matrix in canonical vertex order. It is independent of input ordering of
    intermediate vertices.
    """
    g = prune(graph)
    n = len(g.ops)
    return min(
        (tuple(g.ops[i] for i in (0, *middle, n - 1)),
         tuple(g.matrix[i][j] for i in (0, *middle, n - 1)
               for j in (0, *middle, n - 1)))
        for middle in permutations(range(1, n - 1))
    )


def canonical_hash(graph):
    """Hash the canonical pruned representation of a NAS-Bench-101 graph."""
    return canonical_hash_from_form(canonical_form(graph))


def canonical_hash_from_form(form):
    """Hash a representation returned by :func:`canonical_form`."""
    return sha256(json.dumps(form, separators=(",", ":")).encode()).hexdigest()
