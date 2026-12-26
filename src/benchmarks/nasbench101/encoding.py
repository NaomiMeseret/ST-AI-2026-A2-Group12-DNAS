"""Immutable, topologically ordered NAS-Bench-101 cell graphs."""
from dataclasses import dataclass

import numpy as np

OPS = ("conv3x3-bn-relu", "conv1x1-bn-relu", "maxpool3x3")


@dataclass(frozen=True)
class Graph:
    matrix: tuple[tuple[int, ...], ...]
    ops: tuple[str, ...]

    def __post_init__(self):
        object.__setattr__(self, "matrix", tuple(tuple(v.item() if isinstance(v, np.generic) else v for v in row) for row in self.matrix))
        object.__setattr__(self, "ops", tuple(self.ops))

    def as_dict(self):
        return {"matrix": [list(row) for row in self.matrix], "ops": list(self.ops)}


def encode(matrix, ops):
    """Convert an official adjacency matrix and operation list into a graph."""
    return Graph(tuple(map(tuple, matrix)), tuple(ops))


def decode(graph):
    """Return a fresh official-format matrix and operation list."""
    return np.asarray(graph.matrix, dtype=np.int8).copy(), list(graph.ops)
