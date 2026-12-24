"""Adapter for the existing official NAS-Bench-101 evaluator."""
from __future__ import annotations

import numpy as np

from src.benchmarks.nasbench101.encoding import encode
from src.benchmarks.nasbench101.hashing import canonical_hash
from src.benchmarks.nasbench101.operators import initialize
from src.benchmarks.nasbench101.validity import is_valid, prune


class NASBench101Adapter:
    benchmark = "nasbench101"
    dataset = "cifar10"

    @property
    def run_metadata(self):
        return {"validation_accuracy_source": "official epoch-108 validation repeats; arithmetic mean",
                "flops_source": "project-calculated network FLOPs", "validation_split": "validation",
                "test_accuracy_used": False, "worker_environment": getattr(self.evaluator, "environment", {})}

    def __init__(self, evaluator):
        self.evaluator = evaluator

    def key(self, candidate):
        return canonical_hash(prune(candidate))

    def feature(self, candidate):
        graph = prune(candidate)
        matrix = np.zeros((7, 7), dtype=np.float64)
        n = len(graph.ops)
        matrix[:n, :n] = np.asarray(graph.matrix, dtype=float)
        op = np.zeros((5, 3), dtype=float)
        names = {"conv3x3-bn-relu": 0, "conv1x1-bn-relu": 1, "maxpool3x3": 2}
        for i, name in enumerate(graph.ops[1:-1]):
            op[i, names[name]] = 1.0
        return np.concatenate((matrix.reshape(-1), op.reshape(-1)))

    def serialize(self, candidate):
        return prune(candidate).as_dict()

    def deserialize(self, value):
        return encode(value["matrix"], value["ops"])

    def valid(self, candidate):
        return is_valid(candidate)

    def generate_candidates(self, rng, n):
        return initialize(rng, n)

    def evaluate(self, candidate):
        return self.evaluator.evaluate(candidate)

    def reset_run_state(self):
        metadata = getattr(self.evaluator, "metadata", None)
        if metadata is not None: metadata.clear()
        if hasattr(self.evaluator, "calls"): self.evaluator.calls = 0

