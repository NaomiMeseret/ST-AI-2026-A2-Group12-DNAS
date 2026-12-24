"""Graph variation and repair for the shared NSGA-II loop."""
import numpy as np

from .encoding import Graph, OPS, encode
from .hashing import canonical_hash
from .validity import is_valid, prune


def _padded(graph):
    n = len(graph.ops)
    a = np.zeros((7, 7), dtype=np.int8)
    indices = [0, *range(1, n - 1), 6]
    a[np.ix_(indices, indices)] = graph.matrix
    ops = ["input", *graph.ops[1:-1], *([OPS[0]] * (7 - n)), "output"]
    return a, ops


def repair(graph, rng):
    n = len(graph.ops)
    if not 2 <= n <= 7 or len(graph.matrix) != n or any(len(r) != n for r in graph.matrix):
        return None
    if graph.ops[0] != "input" or graph.ops[-1] != "output" or any(op not in OPS for op in graph.ops[1:-1]):
        return None
    a = np.asarray(graph.matrix)
    if not np.isin(a, [0, 1]).all() or np.tril(a).any():
        return None
    a = a.copy()
    while a.sum() > 9:
        edges = list(zip(*np.nonzero(a)))
        i, j = edges[int(rng.integers(len(edges)))]
        a[i, j] = 0
    candidate = encode(a, graph.ops)
    if not is_valid(candidate):
        a[0, -1] = 1
        if a.sum() > 9:
            edges = [(i, j) for i, j in zip(*np.nonzero(a)) if (i, j) != (0, n - 1)]
            i, j = edges[int(rng.integers(len(edges)))]
            a[i, j] = 0
        candidate = encode(a, graph.ops)
    return prune(candidate) if is_valid(candidate) else None


def initialize(rng, n):
    population, keys = [], set()
    attempts = 0
    while len(population) < n:
        attempts += 1
        if attempts > 100000:
            raise RuntimeError("could not initialize distinct graphs")
        a = np.triu(rng.integers(0, 2, size=(7, 7)), 1)
        ops = ["input", *(OPS[int(rng.integers(3))] for _ in range(5)), "output"]
        graph = repair(encode(a, ops), rng)
        if graph is not None and canonical_hash(graph) not in keys:
            keys.add(canonical_hash(graph))
            population.append(graph)
    return population


def crossover(a, b, rng, pc=0.9):
    if rng.random() >= pc:
        return a, b
    ma, oa = _padded(a)
    mb, ob = _padded(b)
    mask = np.triu(rng.random((7, 7)) < 0.5, 1)
    opmask = rng.random(5) < 0.5
    ca = encode(np.where(mask, mb, ma), ["input", *(ob[i+1] if opmask[i] else oa[i+1] for i in range(5)), "output"])
    cb = encode(np.where(mask, ma, mb), ["input", *(oa[i+1] if opmask[i] else ob[i+1] for i in range(5)), "output"])
    return ca, cb


def mutate(graph, rng, pm=1/6, enabled=True):
    if not enabled:
        return graph
    a, ops = _padded(graph)
    for i in range(7):
        for j in range(i + 1, 7):
            if rng.random() < pm:
                a[i, j] = 1 - a[i, j]
    for i in range(1, 6):
        if rng.random() < pm:
            choices = [op for op in OPS if op != ops[i]]
            ops[i] = choices[int(rng.integers(len(choices)))]
    return encode(a, ops)


class Space:
    """Hooks used by the shared NSGA-II loop."""
    initialize = staticmethod(initialize)
    crossover = staticmethod(crossover)
    mutate = staticmethod(mutate)
    repair = staticmethod(repair)
    valid = staticmethod(is_valid)
    key = staticmethod(canonical_hash)
    normalize = staticmethod(prune)
    describe = staticmethod(lambda g: g.as_dict())

    @staticmethod
    def history():
        return GraphHistory()

    @staticmethod
    def record(population, objectives, evaluator, generation, n_proposals, counters,
               safeguard_hit, genotype_aware_selection, genotype_selection_changes):
        from src.selection.non_dominated_sort import fast_non_dominated_sort
        if genotype_aware_selection:
            raise ValueError("six-edge genotype selection is unavailable for graph spaces")
        fronts = fast_non_dominated_sort(objectives)
        front = fronts[0] if fronts else []
        return {
            "generation": generation, "n_unique": evaluator.n_unique(),
            "n_calls": evaluator.n_calls(), "n_proposals": n_proposals,
            **counters.as_dict(), "population": [g.as_dict() for g in population],
            "population_F": objectives.tolist(), "front": [int(i) for i in front],
            "front_F": objectives[front].tolist(), "safeguard_hit": safeguard_hit,
        }


class GraphHistory:
    def __init__(self):
        self.records = []

    def add(self, graph, objectives):
        self.records.append({
            "canonical_hash": canonical_hash(graph), "graph": graph.as_dict(),
            "f1": float(objectives[0]), "f2": float(objectives[1]),
        })

    def as_dict(self):
        return {"records": self.records}
